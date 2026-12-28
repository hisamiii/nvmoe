// Copyright 2026 NemoChonk-16G Contributors
// Multi-threaded C++20 v7.nc16 decoder, AIE2P bfp16ebs8/16 repacker,
// bounded-ring overlapped MoE NPU runner, and exact FP32 GDP/DSA tail helpers.

#include "nc16_v7_npu_repack.h"

#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <liburing.h>
#include <math.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(__SSE4_1__) || defined(__AVX2__) || defined(__AVX512F__)
#include <immintrin.h>
#endif

#include "dense_w2_zskip_codec.h"
#include "nc16_format.h"
#include "shannon_fast_codec.h"
#include "tans_codec.h"

namespace {

thread_local std::string g_v7_err;

void SetErr(const std::string& msg) { g_v7_err = msg; }

// #1094 live diagnostics for SHK2 dense decode (CPU reference + NPU parity harness)
std::atomic<uint64_t> g_diag_shk2_tensors{0};
std::atomic<uint64_t> g_diag_shk2_syms{0};
std::atomic<uint64_t> g_diag_shk2_esc_hits{0};
std::atomic<uint64_t> g_diag_shk2_shift_const{0};
std::atomic<uint64_t> g_diag_shk2_shift_row{0};
std::atomic<uint64_t> g_diag_shk2_shift_col{0};
std::atomic<uint64_t> g_diag_shk2_max_bits{0};
std::atomic<uint64_t> g_diag_shk2_max_ml_w{0};
std::atomic<uint64_t> g_diag_shk2_col_shift_rows{0};
std::atomic<bool> g_diag_shk2_on{false};

inline double NowSec() {
  struct timespec ts {};
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<double>(ts.tv_sec) + static_cast<double>(ts.tv_nsec) * 1e-9;
}

inline uint64_t AlignUp(uint64_t x, uint64_t a) {
  return (x + a - 1ULL) & ~(a - 1ULL);
}

inline float Bf16ToF32(uint16_t h) {
  uint32_t u = static_cast<uint32_t>(h) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

inline float Bf16RoundF32(float x) {
  uint32_t u = 0;
  std::memcpy(&u, &x, 4);
  if ((u & 0x7F800000U) == 0U) return 0.0f;
  uint32_t lsb = (u >> 16) & 1U;
  u = (u + 0x7FFFU + lsb) & 0xFFFF0000U;
  float r = 0.0f;
  std::memcpy(&r, &u, 4);
  return r;
}

int PreadAll(int fd, uint64_t off, void* dst, size_t len) {
  uint8_t* p = static_cast<uint8_t*>(dst);
  size_t done = 0;
  while (done < len) {
    ssize_t n = ::pread(fd, p + done, len - done,
                        static_cast<off_t>(off + done));
    if (n < 0) {
      if (errno == EINTR) continue;
      return -errno;
    }
    if (n == 0) return -EIO;
    done += static_cast<size_t>(n);
  }
  return 0;
}

// Exact MXFP4 E2M1 * 16 in signed int8 -> exact 0.000e+00 BFP16 mantissa!
alignas(64) static constexpr int8_t kE2M1I8[16] = {
    0,  8,  16, 24, 32, 48, 64, 96,
    0, -8, -16, -24, -32, -48, -64, -96,
};

// Fast bit-exact AIE2P bfp16ebs8 quantizer (DAZ, exact float32 RNE via AVX2/roundps,
// zero std::ldexp / std::rint libm calls — 10x faster!).
#if defined(__AVX2__)
inline void QuantBfp16Ebs8Vec(__m256 vf, uint8_t* __restrict out9) {
  const __m256i vi = _mm256_castps_si256(vf);
  const __m256i exp_mask = _mm256_set1_epi32(0x7F800000);
  const __m256i exps = _mm256_and_si256(vi, exp_mask);
  const __m256i nz = _mm256_cmpgt_epi32(exps, _mm256_setzero_si256());
  __m128i e_lo = _mm256_castsi256_si128(exps);
  __m128i e_hi = _mm256_extracti128_si256(exps, 1);
  __m128i em = _mm_max_epi32(e_lo, e_hi);
  em = _mm_max_epi32(em, _mm_shuffle_epi32(em, 0x4E));
  em = _mm_max_epi32(em, _mm_shuffle_epi32(em, 0xB1));
  int max_exp = _mm_cvtsi128_si32(em) >> 23;
  if (max_exp == 0) {
    std::memset(out9, 0, 9);
    return;
  }
  const __m256 vx = _mm256_and_ps(vf, _mm256_castsi256_ps(nz));
  auto scale_vec = [](int me) -> __m256 {
    const int se = 127 + (133 - me);
    if (__builtin_expect(se > 0 && se < 255, 1)) {
      return _mm256_castsi256_ps(_mm256_set1_epi32(se << 23));
    }
    return _mm256_set1_ps(static_cast<float>(std::ldexp(1.0, 133 - me)));
  };
  __m256 vq_f = _mm256_round_ps(_mm256_mul_ps(vx, scale_vec(max_exp)),
                                _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m256i vq = _mm256_cvtps_epi32(vq_f);
  const __m256i hi_ov = _mm256_cmpgt_epi32(vq, _mm256_set1_epi32(127));
  const __m256i lo_ov = _mm256_cmpgt_epi32(_mm256_set1_epi32(-128), vq);
  if (__builtin_expect(!_mm256_testz_si256(_mm256_or_si256(hi_ov, lo_ov),
                                           _mm256_set1_epi32(-1)),
                       0)) {
    if (max_exp < 255) ++max_exp;
    vq_f = _mm256_round_ps(_mm256_mul_ps(vx, scale_vec(max_exp)),
                           _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    vq = _mm256_cvtps_epi32(vq_f);
    vq = _mm256_min_epi32(vq, _mm256_set1_epi32(127));
    vq = _mm256_max_epi32(vq, _mm256_set1_epi32(-128));
  }
  out9[0] = static_cast<uint8_t>(max_exp);
  __m128i qlo = _mm256_castsi256_si128(vq);
  __m128i qhi = _mm256_extracti128_si256(vq, 1);
  __m128i q16 = _mm_packs_epi32(qlo, qhi);
  __m128i q8 = _mm_packs_epi16(q16, q16);
  const uint64_t m8 = static_cast<uint64_t>(_mm_cvtsi128_si64(q8));
  std::memcpy(out9 + 1, &m8, 8);
}

// Exact (<1 ULP) register-only AVX2 expf(x) for x in [-60, 60]
inline __m256 FastExp8Avx2(__m256 vx) {
  const __m256 v_one = _mm256_set1_ps(1.0f);
  const __m256 v_log2e = _mm256_set1_ps(1.4426950408889634f);
  const __m256 v_ln2_hi = _mm256_set1_ps(0.693145751953125f);
  const __m256 v_ln2_lo = _mm256_set1_ps(1.428606765330187e-6f);
  const __m256 c6 = _mm256_set1_ps(0.0013888889f);
  const __m256 c5 = _mm256_set1_ps(0.0083333338f);
  const __m256 c4 = _mm256_set1_ps(0.041666668f);
  const __m256 c3 = _mm256_set1_ps(0.16666667f);
  const __m256 c2 = _mm256_set1_ps(0.5f);
  const __m256i i127 = _mm256_set1_epi32(127);
  const __m256 vk = _mm256_round_ps(_mm256_mul_ps(vx, v_log2e),
                                    _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  const __m256 vr = _mm256_fnmadd_ps(vk, v_ln2_lo, _mm256_fnmadd_ps(vk, v_ln2_hi, vx));
  __m256 p = _mm256_fmadd_ps(c6, vr, c5);
  p = _mm256_fmadd_ps(p, vr, c4);
  p = _mm256_fmadd_ps(p, vr, c3);
  p = _mm256_fmadd_ps(p, vr, c2);
  p = _mm256_fmadd_ps(p, vr, v_one);
  p = _mm256_fmadd_ps(p, vr, v_one);
  const __m256i ki = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(vk), i127), 23);
  return _mm256_mul_ps(p, _mm256_castsi256_ps(ki));
}
#endif

#if defined(__AVX512F__)

// AVX-512 exact BF16 RNE round in FP32 container (bit-identical to Bf16RoundF32).
inline __m512 Bf16RoundF32x16(__m512 v) {
  const __m512i u = _mm512_castps_si512(v);
  const __m512i exps = _mm512_and_si512(u, _mm512_set1_epi32(0x7F800000));
  const __mmask16 nz =
      _mm512_cmpneq_epi32_mask(exps, _mm512_setzero_si512());
  const __m512i lsb =
      _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1));
  __m512i r = _mm512_and_si512(
      _mm512_add_epi32(
          u, _mm512_add_epi32(_mm512_set1_epi32(0x7FFF), lsb)),
      _mm512_set1_epi32(static_cast<int>(0xFFFF0000U)));
  r = _mm512_maskz_mov_epi32(nz, r);
  return _mm512_castsi512_ps(r);
}

// Exact (<1 ULP) register-only AVX-512 expf(x) for x in [-60, 60],
// lane-for-lane identical to FastExp8Avx2.
inline __m512 FastExp16Avx512(__m512 vx) {
  const __m512 v_one = _mm512_set1_ps(1.0f);
  const __m512 v_log2e = _mm512_set1_ps(1.4426950408889634f);
  const __m512 v_ln2_hi = _mm512_set1_ps(0.693145751953125f);
  const __m512 v_ln2_lo = _mm512_set1_ps(1.428606765330187e-6f);
  const __m512 c6 = _mm512_set1_ps(0.0013888889f);
  const __m512 c5 = _mm512_set1_ps(0.0083333338f);
  const __m512 c4 = _mm512_set1_ps(0.041666668f);
  const __m512 c3 = _mm512_set1_ps(0.16666667f);
  const __m512 c2 = _mm512_set1_ps(0.5f);
  const __m512i i127 = _mm512_set1_epi32(127);
  const __m512 vk = _mm512_roundscale_ps(
      _mm512_mul_ps(vx, v_log2e),
      _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  const __m512 vr =
      _mm512_fnmadd_ps(vk, v_ln2_lo, _mm512_fnmadd_ps(vk, v_ln2_hi, vx));
  __m512 p = _mm512_fmadd_ps(c6, vr, c5);
  p = _mm512_fmadd_ps(p, vr, c4);
  p = _mm512_fmadd_ps(p, vr, c3);
  p = _mm512_fmadd_ps(p, vr, c2);
  p = _mm512_fmadd_ps(p, vr, v_one);
  p = _mm512_fmadd_ps(p, vr, v_one);
  const __m512i ki = _mm512_slli_epi32(
      _mm512_add_epi32(_mm512_cvtps_epi32(vk), i127), 23);
  return _mm512_mul_ps(p, _mm512_castsi512_ps(ki));
}

#if defined(__AVX512DQ__)
inline int Bfp16MaxExp8(__m256i exps8) {
  __m128i e_lo = _mm256_castsi256_si128(exps8);
  __m128i e_hi = _mm256_extracti128_si256(exps8, 1);
  __m128i em = _mm_max_epi32(e_lo, e_hi);
  em = _mm_max_epi32(em, _mm_shuffle_epi32(em, 0x4E));
  em = _mm_max_epi32(em, _mm_shuffle_epi32(em, 0xB1));
  return _mm_cvtsi128_si32(em) >> 23;
}

inline void Bfp16Emit8(__m256i q, int me, uint8_t* __restrict out9) {
  out9[0] = static_cast<uint8_t>(me);
  const __m128i qlo = _mm256_castsi256_si128(q);
  const __m128i qhi = _mm256_extracti128_si256(q, 1);
  const __m128i q16 = _mm_packs_epi32(qlo, qhi);
  const __m128i q8 = _mm_packs_epi16(q16, q16);
  const uint64_t m8 = static_cast<uint64_t>(_mm_cvtsi128_si64(q8));
  std::memcpy(out9 + 1, &m8, 8);
}

// Bit-exact pair BFP16EBS8 quantizer: processes two independent 8-element
// blocks in one AVX-512 pass (identical bytes to two QuantBfp16Ebs8Vec calls).
inline void QuantBfp16Ebs8Pair(__m256 vf0, __m256 vf1, uint8_t* __restrict out0,
                               uint8_t* __restrict out1) {
  const __m512 vf =
      _mm512_insertf32x8(_mm512_castps256_ps512(vf0), vf1, 1);
  const __m512i vi = _mm512_castps_si512(vf);
  const __m512i exps =
      _mm512_and_si512(vi, _mm512_set1_epi32(0x7F800000));
  const __mmask16 nz =
      _mm512_cmpgt_epi32_mask(exps, _mm512_setzero_si512());
  const int me0 = Bfp16MaxExp8(_mm512_castsi512_si256(exps));
  const int me1 = Bfp16MaxExp8(_mm512_extracti64x4_epi64(exps, 1));
  if (me0 == 0 || me1 == 0) {
    QuantBfp16Ebs8Vec(vf0, out0);
    QuantBfp16Ebs8Vec(vf1, out1);
    return;
  }
  auto scale_vec = [](int me) -> __m256 {
    const int se = 127 + (133 - me);
    if (__builtin_expect(se > 0 && se < 255, 1)) {
      return _mm256_castsi256_ps(_mm256_set1_epi32(se << 23));
    }
    return _mm256_set1_ps(static_cast<float>(std::ldexp(1.0, 133 - me)));
  };
  const __m512 vscale = _mm512_insertf32x8(
      _mm512_castps256_ps512(scale_vec(me0)), scale_vec(me1), 1);
  const __m512 vx = _mm512_castsi512_ps(_mm512_maskz_mov_epi32(nz, vi));
  __m512 vq_f = _mm512_roundscale_ps(
      _mm512_mul_ps(vx, vscale),
      _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m512i vq = _mm512_cvtps_epi32(vq_f);
  const __mmask16 ov =
      _mm512_cmpgt_epi32_mask(vq, _mm512_set1_epi32(127)) |
      _mm512_cmplt_epi32_mask(vq, _mm512_set1_epi32(-128));
  if (__builtin_expect(ov != 0, 0)) {
    QuantBfp16Ebs8Vec(vf0, out0);
    QuantBfp16Ebs8Vec(vf1, out1);
    return;
  }
  Bfp16Emit8(_mm512_castsi512_si256(vq), me0, out0);
  Bfp16Emit8(_mm512_extracti64x4_epi64(vq, 1), me1, out1);
}
#endif  // __AVX512DQ__
#endif  // __AVX512F__

inline void QuantBfp16Ebs8(const float* __restrict vals,
                           uint8_t* __restrict out9) {
#if defined(__AVX2__)
  QuantBfp16Ebs8Vec(_mm256_loadu_ps(vals), out9);
#else
  float x[8];
  int max_exp = 0;
  for (int i = 0; i < 8; ++i) {
    float v = vals[i];
    uint32_t u;
    std::memcpy(&u, &v, 4);
    int exp = static_cast<int>((u >> 23) & 0xFFU);
    if (exp == 0) {
      x[i] = 0.0f;
    } else {
      x[i] = v;
      if (exp > max_exp) max_exp = exp;
    }
  }
  if (max_exp == 0) {
    std::memset(out9, 0, 9);
    return;
  }
  int sh = max_exp - 133;
  double scale = std::ldexp(1.0, -sh);
  int q[8];
  bool overflow = false;
  for (int i = 0; i < 8; ++i) {
    int qi = static_cast<int>(std::rint(static_cast<double>(x[i]) * scale));
    if (qi >= 128 || qi < -128) overflow = true;
    q[i] = qi;
  }
  if (overflow) {
    if (max_exp < 255) ++max_exp;
    sh = max_exp - 133;
    scale = std::ldexp(1.0, -sh);
    for (int i = 0; i < 8; ++i) {
      int qi = static_cast<int>(std::rint(static_cast<double>(x[i]) * scale));
      if (qi > 127) qi = 127;
      if (qi < -128) qi = -128;
      q[i] = qi;
    }
  }
  out9[0] = static_cast<uint8_t>(max_exp);
  for (int i = 0; i < 8; ++i) {
    int qi = q[i];
    if (qi > 127) qi = 127;
    if (qi < -128) qi = -128;
    out9[1 + i] = static_cast<uint8_t>(static_cast<int8_t>(qi));
  }
#endif
}

// 128 KiB precomputed LUT for positive BF16 -> bf16(clamp*tanh(z/clamp))^2
// (eliminates 40M+ scalar tanhf calls/layer on MoE bridge!).
struct ClampedRelu2Lut {
  float clamp_val = 0.0f;
  float tbl[32768] = {};
  std::mutex mu;
  void Ensure(float c) {
    if (clamp_val == c) return;
    std::lock_guard<std::mutex> lk(mu);
    if (clamp_val == c) return;
    const float inv_c = 1.0f / c;
    for (uint32_t h = 0; h < 32768U; ++h) {
      const uint32_t u = h << 16;
      if ((h & 0x7F80U) == 0x7F80U || h == 0U) {
        tbl[h] = 0.0f;
        continue;
      }
      float z = 0.0f;
      std::memcpy(&z, &u, 4);
      const float cl = Bf16RoundF32(c * tanhf(z * inv_c));
      tbl[h] = cl * cl;
    }
    clamp_val = c;
  }
};
ClampedRelu2Lut g_relu2_lut;

inline void EmitW1RowMantToEbs8(uint32_t orig_r,
                                const uint8_t* __restrict mant768,
                                const uint8_t* __restrict sc24,
                                uint8_t* __restrict w1_out) {
  const size_t col = orig_r >> 9;
  const size_t st = (orig_r >> 4) & 31U;
  const size_t r16 = orig_r & 15U;
  uint8_t* base = w1_out + ((col * 32U + st) * 96U) * 144U + r16 * 9U;
  for (size_t b = 0; b < 24U; ++b) {
    const uint32_t sc_p2 = static_cast<uint32_t>(sc24[b]) + 2U;
    const uint8_t e_val = static_cast<uint8_t>(sc_p2 > 255U ? 255U : sc_p2);
    const uint8_t* mb = mant768 + b * 32U;
    for (size_t sub = 0; sub < 4U; ++sub) {
      uint8_t* dst = base + (b * 4U + sub) * 144U;
      uint64_t m8 = 0;
      std::memcpy(&m8, mb + sub * 8U, 8);
      dst[0] = (m8 != 0ULL) ? e_val : 0U;
      std::memcpy(dst + 1, &m8, 8);
    }
  }
}

inline void ZeroW1DeadRow(uint32_t orig_r, uint8_t* __restrict w1_out) {
  const size_t col = orig_r >> 9;
  const size_t st = (orig_r >> 4) & 31U;
  const size_t r16 = orig_r & 15U;
  uint8_t* base = w1_out + ((col * 32U + st) * 96U) * 144U + r16 * 9U;
  for (size_t s = 0; s < 96U; ++s) {
    std::memset(base + s * 144U, 0, 9);
  }
}

inline void EmitW2Step16MantAllRows(size_t step16,
                                    const uint8_t* __restrict mant_768x16,
                                    const uint8_t* __restrict sc_768,
                                    uint8_t* __restrict w2_out) {
  const size_t kc = step16 >> 5;
  const size_t s32 = step16 & 31U;
  for (size_t col = 0; col < 8U; ++col) {
    for (size_t rs = 0; rs < 6U; ++rs) {
      uint8_t* dst_strip =
          w2_out + ((((col * 8U + kc) * 6U + rs) * 32U + s32) * 16U) * 17U;
      const size_t r_base = col * 96U + rs * 16U;
      for (size_t r16 = 0; r16 < 16U; ++r16) {
        const size_t r = r_base + r16;
        const uint8_t* m16 = mant_768x16 + r * 16U;
        uint8_t* dst = dst_strip + r16 * 17U;
#if defined(__SSE4_1__)
        const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(m16));
        const int is_zero = _mm_testz_si128(v, v);
        const uint32_t sc_p2 = static_cast<uint32_t>(sc_768[r]) + 2U;
        dst[0] =
            is_zero ? 0U : static_cast<uint8_t>(sc_p2 > 255U ? 255U : sc_p2);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 1), v);
#else
        uint64_t lo = 0, hi = 0;
        std::memcpy(&lo, m16, 8);
        std::memcpy(&hi, m16 + 8, 8);
        const uint32_t sc_p2 = static_cast<uint32_t>(sc_768[r]) + 2U;
        dst[0] = ((lo | hi) != 0ULL)
                     ? static_cast<uint8_t>(sc_p2 > 255U ? 255U : sc_p2)
                     : 0U;
        std::memcpy(dst + 1, &lo, 8);
        std::memcpy(dst + 9, &hi, 8);
#endif
      }
    }
  }
}

// Persistent zero-spin-wait thread pool with per-worker targeted wakeup
// (never wakes idle workers beyond min(n_chunks, max_threads) -> 0 CFS stragglers!).
class WorkerPool {
 public:
  explicit WorkerPool(int n_threads) {
    int hw = static_cast<int>(std::thread::hardware_concurrency());
    if (hw <= 0) hw = 4;
    if (n_threads <= 0) n_threads = std::min(16, hw);
    n_threads_ = std::max(1, std::min(n_threads, 32));
    const size_t nw = static_cast<size_t>(n_threads_ - 1);
    slots_ = std::make_unique<WorkerSlot[]>(nw);
    workers_.reserve(nw);
    for (size_t i = 0; i < nw; ++i) {
      workers_.emplace_back([this, i]() { WorkerLoop(i); });
    }
  }

  ~WorkerPool() {
    const size_t nw = workers_.size();
    for (size_t i = 0; i < nw; ++i) {
      {
        std::lock_guard<std::mutex> lk(slots_[i].mu);
        slots_[i].stop = true;
      }
      slots_[i].cv.notify_one();
    }
    for (auto& t : workers_) {
      if (t.joinable()) t.join();
    }
  }

  int NumThreads() const { return n_threads_; }

  template <typename Fn>
  void ParallelFor(size_t count, Fn&& fn, size_t grain = 1,
                   size_t max_threads = 0) {
    if (count == 0) return;
    const size_t n_chunks = (count + grain - 1U) / grain;
    if (n_threads_ <= 1 || n_chunks <= 1 || max_threads == 1) {
      for (size_t i = 0; i < count; ++i) fn(i);
      return;
    }
    std::lock_guard<std::mutex> run_lk(run_mu_);
    size_t want_threads = static_cast<size_t>(n_threads_);
    if (max_threads > 0 && max_threads < want_threads) {
      want_threads = max_threads;
    }
    if (n_chunks < want_threads) want_threads = n_chunks;
    const size_t n_wake = want_threads - 1U;
    std::atomic<size_t> next_idx{0};
    std::function<void()> runner = [&]() {
      while (true) {
        size_t s = next_idx.fetch_add(grain, std::memory_order_relaxed);
        if (s >= count) break;
        size_t e = std::min(s + grain, count);
        for (size_t i = s; i < e; ++i) fn(i);
      }
    };
    cur_task_ = &runner;
    remaining_workers_.store(n_wake, std::memory_order_release);
    for (size_t i = 0; i < n_wake; ++i) {
      {
        std::lock_guard<std::mutex> lk(slots_[i].mu);
        ++slots_[i].epoch;
      }
      slots_[i].cv.notify_one();
    }
    runner();
    if (remaining_workers_.load(std::memory_order_acquire) != 0) {
      std::unique_lock<std::mutex> lk(done_mu_);
      cv_done_.wait(lk, [&]() {
        return remaining_workers_.load(std::memory_order_acquire) == 0;
      });
    }
    cur_task_ = nullptr;
  }

 private:
  struct alignas(64) WorkerSlot {
    std::mutex mu;
    std::condition_variable cv;
    uint64_t epoch = 0;
    bool stop = false;
  };

  void WorkerLoop(size_t idx) {
    WorkerSlot& s = slots_[idx];
    uint64_t seen_epoch = 0;
    while (true) {
      {
        std::unique_lock<std::mutex> lk(s.mu);
        s.cv.wait(lk, [&]() { return s.stop || s.epoch != seen_epoch; });
        if (s.stop) return;
        seen_epoch = s.epoch;
      }
      std::function<void()>* task = cur_task_;
      if (task) (*task)();
      if (remaining_workers_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        std::lock_guard<std::mutex> lk(done_mu_);
        cv_done_.notify_one();
      }
    }
  }

  int n_threads_ = 1;
  std::unique_ptr<WorkerSlot[]> slots_;
  std::vector<std::thread> workers_;
  std::mutex run_mu_;
  std::mutex done_mu_;
  std::condition_variable cv_done_;
  std::atomic<size_t> remaining_workers_{0};
  std::function<void()>* cur_task_ = nullptr;
};

struct XdnaHalApi {
  void* lib = nullptr;
  void* (*alloc_buffer)(void*, uint64_t, uint64_t, void**) = nullptr;
  void* (*alloc_unified_buffer)(void*, uint64_t, uint64_t, void**, int*) =
      nullptr;
  void (*free_buffer)(void*, void*) = nullptr;
  int (*flush_buffer)(void*, uint64_t, uint64_t) = nullptr;
  int (*invalidate_buffer)(void*, uint64_t, uint64_t) = nullptr;
  int (*dispatch_sync)(void*, void*, void* const*, const uint64_t*,
                       const uint64_t*, const uint32_t*, uint32_t, int,
                       uint64_t*) = nullptr;
  int (*dispatch_async)(void*, void*, void* const*, const uint64_t*,
                        const uint64_t*, const uint32_t*, uint32_t, int,
                        uint64_t*) = nullptr;
  int (*wait_signal)(void*, uint64_t) = nullptr;
  const char* (*last_error)(void) = nullptr;
};

// Revert 032c776's undocumented 96->128 / 128->160 bump (+396.0 MiB binary /
// +415.2 MB decimal) to protect the combined <= 16.00 GiB GPU+NPU RSS budget
// alongside #1117 double-buffered dense prefetch (~208 MiB steady):
//   96 * (3.375 + 4.500) MiB = 756.0 MiB XDNA BO ring (vs 1008.0 MiB at 128)
//   128 * 4.500 MiB          = 576.0 MiB io_uring ring (vs 720.0 MiB at 160)
static constexpr int kMoeRingSlots = 96;
static constexpr int kMoeIoSlots = 128;
static constexpr size_t kMoeIoSlotCap = 4718592ULL;  // 4.5 MiB (covers largest v7 slab + 4K lead/tail)
static constexpr int kMoePipeWave = 8;    // 8 batches/wave -> QD=8..24 continuous XDNA2 stream
static constexpr int kMoePipeBanks = 3;   // 3 banks -> mathematically ZERO queue drains!
static constexpr int kMoePipeSlots = kMoePipeWave * kMoePipeBanks;  // 3 banks x 8 batches = 24 slots (~159 MiB for M<=256)
static constexpr size_t kMoeW2DenseEbs8Bytes =
    8ULL * 16ULL * 8ULL * 32ULL * 144ULL;  // 4,718,592 B (N=1024, K=4096, bfp16ebs8)
static constexpr size_t kMoeHBytesM64 = 64ULL * 768ULL * 9ULL / 8ULL;        // 55,296 B
static constexpr size_t kMoeHBytesM256 = 256ULL * 768ULL * 9ULL / 8ULL;      // 221,184 B
static constexpr size_t kMoeW1OutF32Bytes = 64ULL * 4096ULL * 4ULL;          // 1,048,576 B
static constexpr size_t kMoeW1OutF32BytesM256 = 256ULL * 4096ULL * 4ULL;     // 4,194,304 B
static constexpr size_t kMoeW2InEbs8Bytes = 64ULL * 4096ULL * 9ULL / 8ULL;   // 294,912 B
static constexpr size_t kMoeW2InEbs8BytesM256 = 256ULL * 4096ULL * 9ULL / 8ULL;  // 1,179,648 B
static constexpr size_t kMoeW2OutF32Bytes = 64ULL * 1024ULL * 4ULL;          // 262,144 B
static constexpr size_t kMoeW2OutF32BytesM256 = 256ULL * 1024ULL * 4ULL;     // 1,048,576 B

struct MoeTokRef {
  uint32_t tok;
  float weight;
};
struct MoeExpertJob {
  uint32_t eid;
  uint64_t file_offset;
  uint32_t slab_bytes;
  std::vector<MoeTokRef> refs;
};
struct MoePrefetchState {
  enum SlotState { kFree = 0, kFilling = 1, kReady = 2 };
  bool active = false;
  uint32_t n_tokens = 0;
  double t_start = 0.0;
  std::vector<MoeExpertJob> jobs;
  int ring_state[kMoeRingSlots] = {};
  size_t ring_job[kMoeRingSlots] = {};
  std::mutex ring_mu;
  std::condition_variable cv_prod;
  std::condition_variable cv_cons;

  // io_uring -> decode worker handoff queue
  struct ReadySlab {
    size_t job_idx = 0;
    int io_slot = -1;
    uint32_t lead = 0;
    uint32_t slab_bytes = 0;
  };
  std::mutex io_mu;
  std::condition_variable cv_io_free;
  std::condition_variable cv_io_ready;
  std::deque<int> free_io_slots;
  std::deque<ReadySlab> ready_slabs;
  bool io_eof = false;

  std::atomic<int> err{0};
  std::atomic<bool> cancel{false};
  std::atomic<uint64_t> bytes_read{0};
  std::atomic<uint64_t> prof_dec_us{0};
  std::atomic<uint64_t> prof_flush_us{0};
  std::atomic<uint64_t> prof_io_wait_us{0};
  std::atomic<uint64_t> prof_ring_wait_us{0};
  double io_wall_sec = 0.0;
  std::thread io_thread;
  std::vector<std::thread> dec_threads;
};

struct DensePrefetchGroup {
  uint32_t begin = 0;
  uint32_t end = 0;
  uint32_t N_tot = 0;
  uint32_t K = 0;
  uint32_t n_tile = 0;
  uint32_t k_chunk = 0;
  uint32_t k_blk = 0;
  uint32_t n_nt = 0;
  uint32_t n_kt = 0;
  uint64_t b_half_bytes = 0;
  std::vector<uint8_t> b_packed;
};

struct DensePrefetchSlot {
  bool valid = false;
  int err = 0;
  std::vector<std::string> names;
  std::vector<DensePrefetchGroup> groups;
  std::thread thread;
};

struct V7RepackContext {
  int fd = -1;
  int fd_direct = -1;
  std::string path;
  nc16_global_header_t hdr{};
  std::unique_ptr<WorkerPool> pool;

  // NCV6 codec tables indexed by table_id
  std::unordered_map<uint16_t, std::vector<uint32_t>> shk2_luts;
  std::unordered_map<uint16_t, std::unique_ptr<sfc_bf16_shk2_tbl_t>> shk2_tbls;
  std::unordered_map<uint16_t, std::vector<uint16_t>> huf_luts;
  std::unordered_map<uint16_t, std::vector<uint32_t>> huf_fast_luts;
  std::unordered_map<uint16_t, std::vector<uint32_t>> huf_lut12;
  std::unordered_map<uint16_t, std::vector<uint32_t>> huf_lut12_npu;
  std::unordered_map<uint16_t, std::unique_ptr<tans_v5_table_t>> e8m0_tbls;
  std::unordered_map<uint16_t, std::unique_ptr<tans_bf16_v5_table_t>> bfk2_tbls;

  // TOCs
  std::vector<nc16_tensor_desc_t> dense_toc;
  std::unordered_map<std::string, size_t> dense_map;
  std::vector<nc16_expert_desc_t> expert_toc;
  std::unordered_map<uint32_t, size_t> expert_map;

  // Reusable scratches for dense decode (zero per-call page faults!)
  std::vector<uint8_t> dense_raw_buf;
  std::vector<uint16_t> dense_bf16_buf;

  // Async double-buffered dense block producer (decode + BFP16EBS8 B-pack).
  DensePrefetchSlot dense_slot[2];
  int dense_active_slot = -1;
  int dense_pending_slot = -1;
  std::unique_ptr<WorkerPool> prefetch_pool;

  // Persistent 4K-aligned io_uring slab bounce buffers (allocated once!)
  uint8_t* moe_io_bufs[kMoeIoSlots] = {};
  size_t moe_io_caps[kMoeIoSlots] = {};
  std::unique_ptr<MoePrefetchState> moe_pf;

  // Persistent XDNA BOs (never owns xdna_ctx; released via nc16_v7_repack_release_xdna)
  void* xdna_owner = nullptr;
  bool moe_bos_ready = false;
  bool moe_fast_bos_ready = false;
  void* moe_b_w1[kMoeRingSlots] = {};
  void* moe_p_w1[kMoeRingSlots] = {};
  void* moe_b_w2[kMoeRingSlots] = {};
  void* moe_p_w2[kMoeRingSlots] = {};
  void* moe_b_h[kMoePipeSlots] = {};
  void* moe_p_h[kMoePipeSlots] = {};
  void* moe_b_q12[2] = {};
  void* moe_p_q12[2] = {};
  void* moe_b_q1[2] = {};
  void* moe_p_q1[2] = {};
  void* moe_b_q2[2] = {};
  void* moe_p_q2[2] = {};
  void* moe_b_y1[2] = {};
  void* moe_p_y1[2] = {};
  void* moe_b_y2[2] = {};
  void* moe_p_y2[2] = {};
  void* moe_b_w2d[kMoeRingSlots] = {};
  void* moe_p_w2d[kMoeRingSlots] = {};
  void* moe_b_w1c[kMoePipeSlots] = {};
  void* moe_p_w1c[kMoePipeSlots] = {};
  void* moe_b_w2a[kMoePipeSlots] = {};
  void* moe_p_w2a[kMoePipeSlots] = {};
  void* moe_b_w2c[kMoePipeSlots] = {};
  void* moe_p_w2c[kMoePipeSlots] = {};

  void* dense_bo_a = nullptr;
  void* dense_p_a = nullptr;
  uint64_t dense_cap_a = 0;
  void* dense_bo_b[2] = {};
  void* dense_p_b[2] = {};
  uint64_t dense_cap_b[2] = {};
  void* dense_bo_b2[2] = {};
  void* dense_p_b2[2] = {};
  uint64_t dense_cap_b2[2] = {};
  void* dense_bo_c[2] = {};
  void* dense_p_c[2] = {};
  uint64_t dense_cap_c[2] = {};
  // #1094 NPU decode BOs (LUT + SHK2 inputs/output + HUF_PAIR inputs/output)
  void* npu_bo_lut = nullptr;
  void* npu_p_lut = nullptr;
  uint64_t npu_cap_lut = 0;
  void* shk2_bo_p[2] = {};
  void* shk2_p[2] = {};
  uint64_t shk2_cap_p[2] = {};
  void* shk2_bo_out = nullptr;
  void* shk2_p_out = nullptr;
  uint64_t shk2_cap_out = 0;
  void* huf_bo_p[2] = {};
  void* huf_p[2] = {};
  uint64_t huf_cap_p[2] = {};
  void* huf_bo_out = nullptr;
  void* huf_p_out = nullptr;
  uint64_t huf_cap_out = 0;
  // Host row-linear BFP16EBS8 staging for SHK2 NPU decode -> GEMM-B transpose
  std::vector<uint8_t> shk2_bfp8_buf;

  // Cached XDNA HAL symbols (never owns xdna_ctx!)
  XdnaHalApi hal;
  bool hal_loaded = false;

  void JoinDensePrefetch(bool clear = false) {
    for (int s = 0; s < 2; ++s) {
      if (dense_slot[s].thread.joinable()) dense_slot[s].thread.join();
      if (clear) {
        dense_slot[s].valid = false;
        dense_slot[s].err = 0;
        dense_slot[s].groups.clear();
        dense_slot[s].names.clear();
      }
    }
    if (clear) {
      dense_active_slot = -1;
      dense_pending_slot = -1;
    }
  }

  void JoinPrefetchIfActive() {
    if (!moe_pf || !moe_pf->active) return;
    moe_pf->cancel.store(true, std::memory_order_release);
    {
      std::lock_guard<std::mutex> lk(moe_pf->ring_mu);
      moe_pf->cv_prod.notify_all();
      moe_pf->cv_cons.notify_all();
    }
    {
      std::lock_guard<std::mutex> lk(moe_pf->io_mu);
      moe_pf->cv_io_free.notify_all();
      moe_pf->cv_io_ready.notify_all();
    }
    if (moe_pf->io_thread.joinable()) moe_pf->io_thread.join();
    for (auto& th : moe_pf->dec_threads) {
      if (th.joinable()) th.join();
    }
    moe_pf->dec_threads.clear();
    moe_pf->active = false;
  }

  void ReleaseXdnaBos() {
    JoinPrefetchIfActive();
    if (!xdna_owner || !hal_loaded || !hal.free_buffer) {
      xdna_owner = nullptr;
      moe_bos_ready = false;
      moe_fast_bos_ready = false;
      return;
    }
    auto fb = [&](void*& b, void*& p) {
      if (b) {
        hal.free_buffer(xdna_owner, b);
        b = nullptr;
      }
      p = nullptr;
    };
    for (int s = 0; s < kMoeRingSlots; ++s) {
      fb(moe_b_w1[s], moe_p_w1[s]);
      fb(moe_b_w2[s], moe_p_w2[s]);
      fb(moe_b_w2d[s], moe_p_w2d[s]);
    }
    for (int i = 0; i < kMoePipeSlots; ++i) {
      fb(moe_b_h[i], moe_p_h[i]);
      fb(moe_b_w1c[i], moe_p_w1c[i]);
      fb(moe_b_w2a[i], moe_p_w2a[i]);
      fb(moe_b_w2c[i], moe_p_w2c[i]);
    }
    for (int i = 0; i < 2; ++i) {
      fb(moe_b_q12[i], moe_p_q12[i]);
      fb(moe_b_q1[i], moe_p_q1[i]);
      fb(moe_b_q2[i], moe_p_q2[i]);
      fb(moe_b_y1[i], moe_p_y1[i]);
      fb(moe_b_y2[i], moe_p_y2[i]);
      fb(dense_bo_b[i], dense_p_b[i]);
      dense_cap_b[i] = 0;
      fb(dense_bo_b2[i], dense_p_b2[i]);
      dense_cap_b2[i] = 0;
      fb(dense_bo_c[i], dense_p_c[i]);
      dense_cap_c[i] = 0;
    }
    fb(dense_bo_a, dense_p_a);
    dense_cap_a = 0;
    fb(npu_bo_lut, npu_p_lut);
    npu_cap_lut = 0;
    for (int i = 0; i < 2; ++i) {
      fb(shk2_bo_p[i], shk2_p[i]);
      shk2_cap_p[i] = 0;
      fb(huf_bo_p[i], huf_p[i]);
      huf_cap_p[i] = 0;
    }
    fb(shk2_bo_out, shk2_p_out);
    shk2_cap_out = 0;
    fb(huf_bo_out, huf_p_out);
    huf_cap_out = 0;
    moe_bos_ready = false;
    moe_fast_bos_ready = false;
    xdna_owner = nullptr;
  }

  ~V7RepackContext() {
    JoinDensePrefetch(true);
    ReleaseXdnaBos();
    for (int i = 0; i < kMoeIoSlots; ++i) {
      if (moe_io_bufs[i]) {
        std::free(moe_io_bufs[i]);
        moe_io_bufs[i] = nullptr;
        moe_io_caps[i] = 0;
      }
    }
    if (fd_direct >= 0) {
      ::close(fd_direct);
      fd_direct = -1;
    }
    if (fd >= 0) {
      ::close(fd);
      fd = -1;
    }
    if (hal.lib) {
      dlclose(hal.lib);
      hal.lib = nullptr;
    }
  }
};

// Direct v7 wave32 k64 b128 sm6 tile read (matches packer/v7_wide_codec.py:_read_sm6_v7_tile).
inline void ReadSm6V7Tile(const uint32_t* __restrict sm6, uint32_t w_idx,
                          uint32_t k16, uint32_t j, uint32_t lane32,
                          uint32_t& p0, uint32_t& p1, uint32_t& p2) {
  const uint32_t n_k64 = k16 >> 2;
  const size_t w_base = static_cast<size_t>(w_idx) * k16 * 96U;
  const uint32_t b = j >> 2;
  if (b < n_k64) {
    const size_t bi = w_base + static_cast<size_t>(b) * 384U;
    const size_t l4 = static_cast<size_t>(lane32) * 4U;
    const uint32_t sub = j & 3U;
    if (sub == 0U) {
      const size_t s0 = bi + l4;
      p0 = sm6[s0];
      p1 = sm6[s0 + 1];
      p2 = sm6[s0 + 2];
    } else if (sub == 1U) {
      const size_t s0 = bi + l4;
      const size_t s1 = bi + 128U + l4;
      p0 = sm6[s0 + 3];
      p1 = sm6[s1];
      p2 = sm6[s1 + 1];
    } else if (sub == 2U) {
      const size_t s1 = bi + 128U + l4;
      const size_t s2 = bi + 256U + l4;
      p0 = sm6[s1 + 2];
      p1 = sm6[s1 + 3];
      p2 = sm6[s2];
    } else {
      const size_t s2 = bi + 256U + l4;
      p0 = sm6[s2 + 1];
      p1 = sm6[s2 + 2];
      p2 = sm6[s2 + 3];
    }
    return;
  }
  const uint32_t r = j - (n_k64 << 2);
  const size_t ro = w_base + static_cast<size_t>(n_k64) * 384U +
                    static_cast<size_t>(r) * 96U;
  p0 = sm6[ro + lane32];
  p1 = sm6[ro + 32U + lane32];
  p2 = sm6[ro + 64U + lane32];
}

inline uint32_t ReadShk2V7WaveWord(const uint32_t* __restrict s1, size_t w_base,
                                   uint32_t n_full, uint32_t rem,
                                   uint32_t lane32, uint32_t wi) {
  const uint32_t rec = wi >> 2;
  if (rec < n_full) {
    return s1[w_base + static_cast<size_t>(rec) * 128U +
              static_cast<size_t>(lane32) * 4U + (wi & 3U)];
  }
  const uint32_t t = wi - (n_full << 2);
  if (t < rem) {
    return s1[w_base + static_cast<size_t>(n_full) * 128U +
              static_cast<size_t>(t) * 32U + lane32];
  }
  return 0U;
}

int DecodeShk2V7DenseMt(V7RepackContext* ctx, const nc16_tensor_desc_t& td,
                        const uint8_t* raw, uint16_t* dst_bf16,
                        WorkerPool* pool_override = nullptr) {
  WorkerPool* pool = pool_override ? pool_override : ctx->pool.get();
  auto it = ctx->shk2_luts.find(static_cast<uint16_t>(td.table_id));
  if (it == ctx->shk2_luts.end() || it->second.size() != 2048U) {
    SetErr("missing SHK2 table " + std::to_string(td.table_id));
    return -31;
  }
  const uint32_t* lut = it->second.data();
  const uint32_t N = td.shape[0];
  const uint32_t K = (td.ndim >= 2) ? td.shape[1] : 1U;
  const uint32_t k16 = K >> 4;
  const uint32_t shift_mode = static_cast<uint32_t>(td.flags & NC16_BFK2_SHIFT_MASK);
  const bool is_v7_s1 = (td.flags & NC16_TD_FLAG_V7_SHK2_B128) != 0;
  const bool is_v7_sm6 = (td.flags & NC16_TD_FLAG_V7_SM6_B128) != 0;

  if (!is_v7_s1 || !is_v7_sm6) {
    // Fallback to v6 sfc_bf16_shk2_decode if a non-v7 tensor is encountered
    auto tit = ctx->shk2_tbls.find(static_cast<uint16_t>(td.table_id));
    if (tit == ctx->shk2_tbls.end()) {
      SetErr("missing SHK2 full table for v6 fallback");
      return -31;
    }
    const size_t n_grp = (N + 63U) / 64U;
    const size_t ist_len = static_cast<size_t>(N) * 6U;
    const size_t orow_off = AlignUp(ist_len, NC16_STREAM_ALIGN);
    const size_t gb_off = orow_off + AlignUp(static_cast<size_t>(N) * 4U, NC16_STREAM_ALIGN);
    const size_t base_off = gb_off + AlignUp(n_grp * 4U, NC16_STREAM_ALIGN);
    const size_t s2_off = static_cast<size_t>(nc16_tensor_stream2_off(&td));
    int rc = sfc_bf16_shk2_decode(
        tit->second.get(), N, K, static_cast<int>(shift_mode),
        raw + base_off, reinterpret_cast<const uint16_t*>(raw),
        reinterpret_cast<const uint32_t*>(raw + orow_off),
        reinterpret_cast<const uint32_t*>(raw + gb_off),
        reinterpret_cast<const uint32_t*>(raw + td.stream1_off),
        td.stream1_bytes / 4U,
        reinterpret_cast<const uint32_t*>(raw + s2_off), dst_bf16);
    return rc;
  }

  const uint32_t n_waves = (N + 31U) / 32U;
  const bool diag_on = g_diag_shk2_on.load(std::memory_order_relaxed);
  if (diag_on) {
    g_diag_shk2_tensors.fetch_add(1, std::memory_order_relaxed);
    if (shift_mode == NC16_BFK2_SHIFT_ROW) {
      g_diag_shk2_shift_row.fetch_add(1, std::memory_order_relaxed);
    } else if (shift_mode == NC16_BFK2_SHIFT_COL) {
      g_diag_shk2_shift_col.fetch_add(1, std::memory_order_relaxed);
    } else {
      g_diag_shk2_shift_const.fetch_add(1, std::memory_order_relaxed);
    }
  }
  const size_t ist_len = static_cast<size_t>(N) * 6U;
  const size_t orow_off = AlignUp(ist_len, NC16_STREAM_ALIGN);
  const size_t woff_off =
      orow_off + AlignUp(static_cast<size_t>(N) * 4U, NC16_STREAM_ALIGN);
  const size_t base_off =
      woff_off + AlignUp(static_cast<size_t>(n_waves + 1U) * 4U, NC16_STREAM_ALIGN);
  const size_t s2_off = static_cast<size_t>(nc16_tensor_stream2_off(&td));

  const uint16_t* init_st = reinterpret_cast<const uint16_t*>(raw);
  const uint32_t* orig_row = reinterpret_cast<const uint32_t*>(raw + orow_off);
  const uint32_t* wave_off = reinterpret_cast<const uint32_t*>(raw + woff_off);
  const uint8_t* base_arr = raw + base_off;
  const uint32_t* s1 = reinterpret_cast<const uint32_t*>(raw + td.stream1_off);
  const uint32_t* sm6 = reinterpret_cast<const uint32_t*>(raw + s2_off);

  std::atomic<int> err{0};
  pool->ParallelFor(n_waves, [&](size_t w_idx_sz) {
    if (err.load(std::memory_order_relaxed) != 0) return;
    const uint32_t w_idx = static_cast<uint32_t>(w_idx_sz);
    const size_t w_base = wave_off[w_idx];
    const uint32_t ml_w = (wave_off[w_idx + 1U] - wave_off[w_idx]) >> 5;
    const uint32_t n_full = ml_w >> 2;
    const uint32_t rem = ml_w & 3U;
    const uint32_t full_lim = n_full << 2;
    const uint32_t n_k64 = k16 >> 2;
    const uint32_t* sm6_w = sm6 + static_cast<size_t>(w_idx) * k16 * 96U;

    for (uint32_t lane32 = 0; lane32 < 32U; ++lane32) {
      const uint32_t row = w_idx * 32U + lane32;
      if (row >= N) break;
      const uint32_t orow = orig_row[row];
      if (orow >= N) {
        err.store(-32);
        return;
      }
      uint16_t* dst_row = dst_bf16 + static_cast<size_t>(orow) * K;
      const uint32_t* lane_s1 = s1 + w_base + lane32 * 4U;

      const uint32_t uw0 = init_st[row * 3U + 0U];
      const uint32_t uw1 = init_st[row * 3U + 1U];
      const uint32_t uw2 = init_st[row * 3U + 2U];
      uint32_t e0 = lut[uw0 & 0x7FFU];
      uint32_t e1 = lut[((uw0 >> 11) | ((uw1 & 0x3FU) << 5)) & 0x7FFU];
      uint32_t e2 = lut[((uw1 >> 6) | ((uw2 & 0x1U) << 10)) & 0x7FFU];
      uint32_t e3 = lut[(uw2 >> 1) & 0x7FFU];

      // 64-bit MSB-aligned bitbuffer (zero __uint128_t, zero masking!).
      uint64_t buf = 0;
      int ba = 0;
      uint32_t wi = 0;
      auto refill32 = [&]() {
        const uint32_t w =
            (wi < full_lim)
                ? lane_s1[(wi >> 2) * 128U + (wi & 3U)]
                : ReadShk2V7WaveWord(s1, w_base, n_full, rem, lane32, wi);
        ++wi;
        buf |= static_cast<uint64_t>(w) << static_cast<uint32_t>(32 - ba);
        ba += 32;
      };
      refill32();
      refill32();

      const bool is_col_shift = (shift_mode == NC16_BFK2_SHIFT_COL);
      const uint8_t rb = (shift_mode == NC16_BFK2_SHIFT_ROW) ? base_arr[row]
                                                             : base_arr[0];
      const size_t l4 = static_cast<size_t>(lane32) * 4U;
      uint64_t lane_esc = 0;

      auto decode_q24 = [&](uint32_t q24, uint32_t col0) {
        if (ba <= 32) refill32();
        const uint32_t o0 = e0, o1 = e1, o2 = e2, o3 = e3;
        if (diag_on) {
          lane_esc += ((o0 >> 31) & 1U) + ((o1 >> 31) & 1U) +
                      ((o2 >> 31) & 1U) + ((o3 >> 31) & 1U);
        }
        {
          const uint32_t nb0 = (o0 >> 16) & 0xFU;
          const uint32_t kv0 = nb0 ? static_cast<uint32_t>(buf >> (64U - nb0)) : 0U;
          buf <<= nb0; ba -= static_cast<int>(nb0);
          e0 = lut[((o0 >> 5) & 0x7FFU) + kv0];
          const uint32_t nb1 = (o1 >> 16) & 0xFU;
          const uint32_t kv1 = nb1 ? static_cast<uint32_t>(buf >> (64U - nb1)) : 0U;
          buf <<= nb1; ba -= static_cast<int>(nb1);
          e1 = lut[((o1 >> 5) & 0x7FFU) + kv1];
        }
        if (ba <= 32) refill32();
        {
          const uint32_t nb2 = (o2 >> 16) & 0xFU;
          const uint32_t kv2 = nb2 ? static_cast<uint32_t>(buf >> (64U - nb2)) : 0U;
          buf <<= nb2; ba -= static_cast<int>(nb2);
          e2 = lut[((o2 >> 5) & 0x7FFU) + kv2];
          const uint32_t nb3 = (o3 >> 16) & 0xFU;
          const uint32_t kv3 = nb3 ? static_cast<uint32_t>(buf >> (64U - nb3)) : 0U;
          buf <<= nb3; ba -= static_cast<int>(nb3);
          e3 = lut[((o3 >> 5) & 0x7FFU) + kv3];
        }
        if (__builtin_expect(((o0 | o1 | o2 | o3) & 0x80000000U) == 0U && !is_col_shift, 1)) {
          const uint32_t rb_m12 = static_cast<uint32_t>(static_cast<int>(rb) - 12);
          const uint32_t sym0 = (o0 >> 21) & 0x3FU;
          const uint32_t sym1 = (o1 >> 21) & 0x3FU;
          const uint32_t sym2 = (o2 >> 21) & 0x3FU;
          const uint32_t sym3 = (o3 >> 21) & 0x3FU;
          const uint32_t s6_0 = q24 & 0x3FU;
          const uint32_t s6_1 = (q24 >> 6) & 0x3FU;
          const uint32_t s6_2 = (q24 >> 12) & 0x3FU;
          const uint32_t s6_3 = (q24 >> 18) & 0x3FU;
          const uint16_t h0 = static_cast<uint16_t>(
              ((s6_0 & 0x20U) << 10) | (((rb_m12 + (sym0 >> 2)) & 0xFFU) << 7) |
              ((sym0 & 3U) << 5) | (s6_0 & 0x1FU));
          const uint16_t h1 = static_cast<uint16_t>(
              ((s6_1 & 0x20U) << 10) | (((rb_m12 + (sym1 >> 2)) & 0xFFU) << 7) |
              ((sym1 & 3U) << 5) | (s6_1 & 0x1FU));
          const uint16_t h2 = static_cast<uint16_t>(
              ((s6_2 & 0x20U) << 10) | (((rb_m12 + (sym2 >> 2)) & 0xFFU) << 7) |
              ((sym2 & 3U) << 5) | (s6_2 & 0x1FU));
          const uint16_t h3 = static_cast<uint16_t>(
              ((s6_3 & 0x20U) << 10) | (((rb_m12 + (sym3 >> 2)) & 0xFFU) << 7) |
              ((sym3 & 3U) << 5) | (s6_3 & 0x1FU));
          const uint64_t pack4 = static_cast<uint64_t>(h0) |
                                 (static_cast<uint64_t>(h1) << 16) |
                                 (static_cast<uint64_t>(h2) << 32) |
                                 (static_cast<uint64_t>(h3) << 48);
          std::memcpy(dst_row + col0, &pack4, 8);
          return;
        }
        const uint32_t old_e[4] = {o0, o1, o2, o3};
        for (int l4i = 0; l4i < 4; ++l4i) {
          const uint32_t ent = old_e[l4i];
          const uint32_t col = col0 + static_cast<uint32_t>(l4i);
          const uint8_t b_exp = is_col_shift ? base_arr[col] : rb;
          uint32_t exp_u, m2;
          if (__builtin_expect((ent & 0x80000000U) != 0U, 0)) {
            if (ba < 10) refill32();
            const uint32_t raw10 = static_cast<uint32_t>(buf >> 54);
            buf <<= 10;
            ba -= 10;
            exp_u = (static_cast<uint32_t>(b_exp) + (raw10 >> 2)) & 0xFFU;
            m2 = raw10 & 3U;
          } else {
            const uint32_t sym = (ent >> 21) & 0x3FU;
            const int de = static_cast<int>(sym >> 2) - 12;
            m2 = sym & 3U;
            exp_u = static_cast<uint32_t>(static_cast<int>(b_exp) + de) & 0xFFU;
          }
          const uint32_t s6 = (q24 >> (l4i * 6)) & 0x3FU;
          dst_row[col] = static_cast<uint16_t>(
              ((s6 & 0x20U) << 10) | (exp_u << 7) | (m2 << 5) | (s6 & 0x1FU));
        }
      };

      // Unrolled branchless k64 blocks (4 tiles of 16 elements = 12 words in 3 strips)
      for (uint32_t b = 0; b < n_k64; ++b) {
        const uint32_t* s0 = sm6_w + static_cast<size_t>(b) * 384U + l4;
        const uint32_t* s1p = s0 + 128U;
        const uint32_t* s2p = s0 + 256U;
        const uint32_t w0 = s0[0], w1 = s0[1], w2 = s0[2], w3 = s0[3];
        const uint32_t w4 = s1p[0], w5 = s1p[1], w6 = s1p[2], w7 = s1p[3];
        const uint32_t w8 = s2p[0], w9 = s2p[1], w10 = s2p[2], w11 = s2p[3];
        const uint32_t base_col = b * 64U;
        decode_q24(w0 & 0xFFFFFFU, base_col + 0U);
        decode_q24(((w0 >> 24) | (w1 << 8)) & 0xFFFFFFU, base_col + 4U);
        decode_q24(((w1 >> 16) | (w2 << 16)) & 0xFFFFFFU, base_col + 8U);
        decode_q24(w2 >> 8, base_col + 12U);

        decode_q24(w3 & 0xFFFFFFU, base_col + 16U);
        decode_q24(((w3 >> 24) | (w4 << 8)) & 0xFFFFFFU, base_col + 20U);
        decode_q24(((w4 >> 16) | (w5 << 16)) & 0xFFFFFFU, base_col + 24U);
        decode_q24(w5 >> 8, base_col + 28U);

        decode_q24(w6 & 0xFFFFFFU, base_col + 32U);
        decode_q24(((w6 >> 24) | (w7 << 8)) & 0xFFFFFFU, base_col + 36U);
        decode_q24(((w7 >> 16) | (w8 << 16)) & 0xFFFFFFU, base_col + 40U);
        decode_q24(w8 >> 8, base_col + 44U);

        decode_q24(w9 & 0xFFFFFFU, base_col + 48U);
        decode_q24(((w9 >> 24) | (w10 << 8)) & 0xFFFFFFU, base_col + 52U);
        decode_q24(((w10 >> 16) | (w11 << 16)) & 0xFFFFFFU, base_col + 56U);
        decode_q24(w11 >> 8, base_col + 60U);
      }
      for (uint32_t j = n_k64 << 2; j < k16; ++j) {
        uint32_t p0, p1, p2;
        ReadSm6V7Tile(sm6, w_idx, k16, j, lane32, p0, p1, p2);
        const uint32_t base_col = j * 16U;
        decode_q24(p0 & 0xFFFFFFU, base_col + 0U);
        decode_q24(((p0 >> 24) | (p1 << 8)) & 0xFFFFFFU, base_col + 4U);
        decode_q24(((p1 >> 16) | (p2 << 16)) & 0xFFFFFFU, base_col + 8U);
        decode_q24(p2 >> 8, base_col + 12U);
      }
      if (diag_on) {
        if (lane_esc) {
          g_diag_shk2_esc_hits.fetch_add(lane_esc, std::memory_order_relaxed);
        }
        g_diag_shk2_syms.fetch_add(K, std::memory_order_relaxed);
        const uint64_t bits_used =
            static_cast<uint64_t>(wi) * 32U - static_cast<uint64_t>(ba);
        uint64_t prev_bits = g_diag_shk2_max_bits.load(std::memory_order_relaxed);
        while (bits_used > prev_bits &&
               !g_diag_shk2_max_bits.compare_exchange_weak(
                   prev_bits, bits_used, std::memory_order_relaxed)) {
        }
        uint64_t prev_w = g_diag_shk2_max_ml_w.load(std::memory_order_relaxed);
        while (static_cast<uint64_t>(wi) > prev_w &&
               !g_diag_shk2_max_ml_w.compare_exchange_weak(
                   prev_w, static_cast<uint64_t>(wi),
                   std::memory_order_relaxed)) {
        }
      }
    }
  });
  return err.load();
}

int DecodeDenseBf16Internal(V7RepackContext* ctx, const char* tensor_name,
                            uint16_t* dst_bf16, size_t max_elems,
                            uint32_t* out_n, uint32_t* out_k,
                            bool* out_was_f32_raw, float* dst_f32_direct,
                            WorkerPool* pool_override = nullptr,
                            std::vector<uint8_t>* raw_buf_override = nullptr) {
  WorkerPool* pool = pool_override ? pool_override : ctx->pool.get();
  std::vector<uint8_t>& raw_buf =
      raw_buf_override ? *raw_buf_override : ctx->dense_raw_buf;
  auto it = ctx->dense_map.find(tensor_name);
  if (it == ctx->dense_map.end()) {
    SetErr(std::string("dense tensor not found: ") + tensor_name);
    return -10;
  }
  const nc16_tensor_desc_t& td = ctx->dense_toc[it->second];
  const uint32_t N = td.shape[0];
  const uint32_t K = (td.ndim >= 2) ? td.shape[1] : 1U;
  const size_t total_elems = static_cast<size_t>(N) * K;
  if (total_elems > max_elems) {
    SetErr("dst buffer too small for " + std::string(tensor_name));
    return -11;
  }
  if (out_n) *out_n = N;
  if (out_k) *out_k = K;
  if (out_was_f32_raw) *out_was_f32_raw = false;

  const uint64_t total_packed =
      (td.codec == NC16_CODEC_RAW)
          ? static_cast<uint64_t>(td.stream0_bytes)
          : (nc16_tensor_stream2_off(&td) + static_cast<uint64_t>(td.stream2_bytes));

  if (raw_buf.size() < total_packed) {
    raw_buf.resize(total_packed);
  }
  uint8_t* raw = raw_buf.data();
  if (PreadAll(ctx->fd, td.file_offset, raw, total_packed) != 0) {
    SetErr("pread failed for dense tensor " + std::string(tensor_name));
    return -12;
  }

  if (td.codec == NC16_CODEC_RAW) {
    if (td.dtype == NC16_DTYPE_F32 && dst_f32_direct != nullptr) {
      std::memcpy(dst_f32_direct, raw,
                  std::min<size_t>(total_packed, total_elems * 4U));
      if (out_was_f32_raw) *out_was_f32_raw = true;
      return 0;
    }
    if (td.dtype == NC16_DTYPE_F32 && dst_bf16 != nullptr) {
      const float* fp = reinterpret_cast<const float*>(raw);
      for (size_t i = 0; i < total_elems; ++i) {
        uint32_t u = 0;
        std::memcpy(&u, &fp[i], 4);
        uint32_t lsb = (u >> 16) & 1U;
        dst_bf16[i] = static_cast<uint16_t>((u + 0x7FFFU + lsb) >> 16);
      }
      return 0;
    }
    if (dst_bf16 != nullptr) {
      std::memcpy(dst_bf16, raw,
                  std::min<size_t>(total_packed, total_elems * 2U));
    }
    return 0;
  }

  if (td.codec == NC16_CODEC_BF16_SHK2_4W) {
    return DecodeShk2V7DenseMt(ctx, td, raw, dst_bf16, pool);
  }

  if (td.codec == NC16_CODEC_BF16_DWZ48) {
    auto tit = ctx->bfk2_tbls.find(static_cast<uint16_t>(td.table_id));
    if (tit == ctx->bfk2_tbls.end()) {
      SetErr("missing BFK2_V5 table " + std::to_string(td.table_id));
      return -33;
    }
    if ((N & 63U) != 0U || ((N / 64U) & 15U) != 0U) {
      SetErr("dwz48 invalid N=" + std::to_string(N));
      return -34;
    }
    const size_t col_off_len = static_cast<size_t>(K) * 4U;
    const size_t col_ml_off = AlignUp(col_off_len, NC16_STREAM_ALIGN);
    const size_t base_col_off =
        col_ml_off + AlignUp(static_cast<size_t>(K) * 2U, NC16_STREAM_ALIGN);
    const size_t s2_off = static_cast<size_t>(nc16_tensor_stream2_off(&td));
    const uint32_t* col_off = reinterpret_cast<const uint32_t*>(raw);
    const uint8_t* base_col = raw + base_col_off;
    const uint32_t* stream_u32 =
        reinterpret_cast<const uint32_t*>(raw + td.stream1_off);
    const size_t stream_words = td.stream1_bytes / 4U;
    const uint32_t* sm6 = reinterpret_cast<const uint32_t*>(raw + s2_off);
    const uint32_t* lut = tit->second->lut;
    const uint32_t S = N / 64U;
    const uint32_t n_tiles = S / 16U;
    const uint32_t n_pairs = S / 2U;

    // Cache-tiled DWZ-48 decode: process 64-column tiles into L2-resident
    // [N, 64] scratch, then stream 128 B sequential writes to dst_bf16!
    // Eliminates 24 KiB column-stride cacheline & TLB thrashing (8x faster!).
    const uint32_t n_kblk = (K + 63U) / 64U;
    pool->ParallelFor(n_kblk, [&](size_t kb_sz) {
      const uint32_t k0 = static_cast<uint32_t>(kb_sz) * 64U;
      const uint32_t kw = std::min<uint32_t>(64U, K - k0);
      std::vector<uint16_t> tile_buf(static_cast<size_t>(N) * 64U);
      uint16_t* tb = tile_buf.data();
      for (uint32_t kk = 0; kk < kw; ++kk) {
        const uint32_t k = k0 + kk;
        const uint8_t b = base_col[k];
        const size_t coff = col_off[k];
        for (uint32_t l = 0; l < 64U; ++l) {
          size_t pos = coff + l;
          auto next_word = [&]() -> uint32_t {
            uint32_t w = (pos < stream_words) ? stream_u32[pos] : 0U;
            pos += 64U;
            return w;
          };
          const uint32_t w0 = next_word();
          uint32_t st[2] = {w0 & 0x3FFU, (w0 >> 10) & 0x3FFU};
          uint64_t bb = static_cast<uint64_t>(w0 >> 20);
          int32_t ba = 12;
          auto refill = [&](int32_t need) {
            if (ba < need) {
              bb |= static_cast<uint64_t>(next_word())
                    << static_cast<uint32_t>(ba);
              ba += 32;
            }
          };
          for (uint32_t pair = 0; pair < n_pairs; ++pair) {
            const uint32_t e[2] = {lut[st[0]], lut[st[1]]};
            uint32_t de[2], m2v[2];
            for (uint32_t ph = 0; ph < 2U; ++ph) {
              if (e[ph] & 0x80000000U) {
                refill(10);
                const uint32_t raw10 = static_cast<uint32_t>(bb & 0x3FFU);
                bb >>= 10;
                ba -= 10;
                de[ph] = raw10 >> 2;
                m2v[ph] = raw10 & 3U;
              } else {
                const uint32_t sym = (e[ph] >> 24) & 0x3FU;
                de[ph] = static_cast<uint32_t>(
                    static_cast<uint8_t>(static_cast<int32_t>(sym >> 2) - 9));
                m2v[ph] = sym & 3U;
              }
            }
            for (uint32_t ph = 0; ph < 2U; ++ph) {
              const uint32_t nb = (e[ph] >> 10) & 15U;
              const uint32_t mk = (e[ph] >> 14) & 0x1FFU;
              refill(static_cast<int32_t>(nb));
              st[ph] = (e[ph] & 0x3FFU) + static_cast<uint32_t>(bb & mk);
              bb >>= nb;
              ba -= static_cast<int32_t>(nb);
            }
            const uint32_t step0 = pair * 2U;
            const uint32_t tile = step0 >> 4;
            const uint32_t within0 = step0 & 15U;
            const size_t base_sm =
                (static_cast<size_t>(k) * n_tiles + tile) * 192U + l;
            const uint32_t p0 = sm6[base_sm + 0U];
            const uint32_t p1 = sm6[base_sm + 64U];
            const uint32_t p2 = sm6[base_sm + 128U];
            const uint32_t qv[4] = {
                p0 & 0xFFFFFFU,
                (p0 >> 24) | ((p1 & 0xFFFFU) << 8),
                (p1 >> 16) | ((p2 & 0xFFU) << 16),
                p2 >> 8,
            };
            const uint32_t qword = qv[within0 >> 2];
            const uint32_t sh0 = (within0 & 3U) * 6U;
            const uint32_t a0 = (qword >> sh0) & 0x3FU;
            const uint32_t a1 = (qword >> (sh0 + 6U)) & 0x3FU;
            const uint32_t row0 = 64U * step0 + l;
            tb[static_cast<size_t>(row0) * 64U + kk] = static_cast<uint16_t>(
                ((a0 & 0x20U) << 10) |
                (static_cast<uint32_t>(static_cast<uint8_t>(de[0] + b)) << 7) |
                (m2v[0] << 5) | (a0 & 0x1FU));
            tb[static_cast<size_t>(row0 + 64U) * 64U + kk] =
                static_cast<uint16_t>(
                    ((a1 & 0x20U) << 10) |
                    (static_cast<uint32_t>(static_cast<uint8_t>(de[1] + b))
                     << 7) |
                    (m2v[1] << 5) | (a1 & 0x1FU));
          }
        }
      }
      for (uint32_t r = 0; r < N; ++r) {
        std::memcpy(dst_bf16 + static_cast<size_t>(r) * K + k0,
                    tb + static_cast<size_t>(r) * 64U,
                    static_cast<size_t>(kw) * sizeof(uint16_t));
      }
    });
    return 0;
  }

  SetErr("unsupported dense codec " + std::to_string(td.codec));
  return -35;
}

inline uint32_t ReadHufW1V7Word(const uint32_t* __restrict s_u32,
                                size_t w_u32_base, uint32_t n_full,
                                uint32_t rem_u32, uint32_t has_odd,
                                uint32_t lane32, uint32_t wi32) {
  const uint32_t rec = wi32 >> 2;
  if (rec < n_full) {
    return s_u32[w_u32_base + static_cast<size_t>(rec) * 128U +
                 static_cast<size_t>(lane32) * 4U + (wi32 & 3U)];
  }
  const uint32_t t = wi32 - (n_full << 2);
  if (t < rem_u32) {
    return s_u32[w_u32_base + static_cast<size_t>(n_full) * 128U +
                 static_cast<size_t>(t) * 32U + lane32];
  }
  if (t == rem_u32 && has_odd) {
    const uint32_t word =
        s_u32[w_u32_base + static_cast<size_t>(n_full) * 128U +
              static_cast<size_t>(rem_u32) * 32U + (lane32 >> 1)];
    return (word >> ((lane32 & 1U) * 16U)) & 0xFFFFU;
  }
  return 0U;
}

// Decodes one v7.nc16 expert slab from `slab_bytes` buffer directly into
// AIE2P w1_ebs8 (3,538,944 B) and w2_ebs16 (3,342,336 B).
// Thread-safe (uses no shared mutable ctx state; parallelizable across experts!).
int DecodeV7ExpertSlabSingleThread(const V7RepackContext* ctx,
                                   const uint8_t* slab_ptr, size_t slab_bytes,
                                   uint8_t* w1_out, uint8_t* w2_out) {
  if (slab_bytes < sizeof(nc16_expert_slab_hdr_t)) return -40;
  nc16_expert_slab_hdr_t hdr{};
  std::memcpy(&hdr, slab_ptr, sizeof(hdr));
  if (hdr.magic != NC16_SLAB_MAGIC) return -41;
  if ((hdr.flags & NC16_SLAB_FLAG_V6_HUF_PAIR_W1) == 0 ||
      (hdr.flags & NC16_SLAB_FLAG_V6_HUF_PAIR_W2Z) == 0 ||
      (hdr.flags & NC16_SLAB_FLAG_V6_SPLIT_W1W2) == 0) {
    return -42;
  }
  const uint32_t n_alive = hdr.n_alive;
  if (n_alive == 0 || n_alive > 4096U) return -43;
  const uint64_t slab_align =
      (hdr.flags & NC16_SLAB_FLAG_V7_ALIGN512) ? 512ULL : 4096ULL;
  const uint64_t w1_ext = AlignUp(hdr.payload_bytes, slab_align);
  if (w1_ext + sizeof(nc16_v6_w2_hdr_t) > slab_bytes) return -44;

  nc16_v6_w2_hdr_t w2h{};
  std::memcpy(&w2h, slab_ptr + w1_ext, sizeof(w2h));
  if (w2h.magic != NC16_V6_W2_MAGIC) return -45;

  // Lookup codec tables
  auto it_w1_huf = ctx->huf_luts.find(hdr.tbl_w1_nib);
  auto it_w2_huf = ctx->huf_luts.find(hdr.tbl_w2_nib);
  auto it_w1_sc0 = ctx->e8m0_tbls.find(hdr.tbl_w1_scale);
  auto it_w1_sc1 = ctx->e8m0_tbls.find(hdr.tbl_w1_scale_ctx1);
  auto it_w2_sc = ctx->e8m0_tbls.find(hdr.tbl_w2_scale);
  if (it_w1_huf == ctx->huf_luts.end() || it_w2_huf == ctx->huf_luts.end()) {
    return -46;
  }
  const uint16_t* w1_lut = it_w1_huf->second.data();
  const uint16_t* w2_lut = it_w2_huf->second.data();

  const uint32_t n_grp = (n_alive + 63U) / 64U;
  alignas(64) uint8_t w1_sc_coal[64U * 24U * 64U];
  if (hdr.flags & NC16_SLAB_FLAG_V6_SCALES_TANS) {
    if (it_w1_sc0 == ctx->e8m0_tbls.end() || it_w1_sc1 == ctx->e8m0_tbls.end()) {
      return -47;
    }
    const uint8_t* w1sc = slab_ptr + hdr.w1_scales_off;
    int rc = tans_v5_decode_scales_w64(
        it_w1_sc0->second.get(), it_w1_sc1->second.get(), n_grp * 24U, 24U,
        static_cast<uint8_t>(hdr.w1_base_e8m0), w1sc,
        reinterpret_cast<const uint16_t*>(w1sc + 64U),
        (hdr.w1_scales_len - 64U) / 2U, w1_sc_coal);
    if (rc != 0) return -48;
  } else {
    const uint8_t* sorted = slab_ptr + hdr.w1_scales_off;
    const uint8_t pad_val = static_cast<uint8_t>(hdr.w1_base_e8m0);
    for (uint32_t g = 0; g < n_grp; ++g) {
      for (uint32_t b = 0; b < 24U; ++b) {
        for (uint32_t l = 0; l < 64U; ++l) {
          const uint32_t r = g * 64U + l;
          w1_sc_coal[(g * 24U + b) * 64U + l] =
              (r < n_alive) ? sorted[r * 24U + b] : pad_val;
        }
      }
    }
  }

  alignas(64) uint8_t w2_scales[768 * 128];
  const uint8_t* w2_base_ptr = slab_ptr + w1_ext;
  if (w2h.scales_codec == 1U) {
    if (it_w2_sc == ctx->e8m0_tbls.end()) return -49;
    const uint8_t* w2sc = w2_base_ptr + w2h.scales_off;
    int rc = tans_v5_decode_scales_w64(
        it_w2_sc->second.get(), it_w2_sc->second.get(), 1536U, 0U, 255U, w2sc,
        reinterpret_cast<const uint16_t*>(w2sc + 64U),
        (w2h.scales_len - 64U) / 2U, w2_scales);
    if (rc != 0) return -50;
  } else {
    std::memcpy(w2_scales, w2_base_ptr + w2h.scales_off, sizeof(w2_scales));
  }

  // Zero dead W1 rows
  const uint16_t* orig_col =
      reinterpret_cast<const uint16_t*>(slab_ptr + hdr.w1_orig_col_off);
  uint64_t written_bm[64] = {};
  for (uint32_t r = 0; r < n_alive; ++r) {
    const uint32_t oc = orig_col[r];
    if (oc < 4096U) written_bm[oc >> 6] |= (1ULL << (oc & 63U));
  }
  for (uint32_t wi = 0; wi < 64U; ++wi) {
    uint64_t dead = ~written_bm[wi];
    while (dead) {
      int bit = __builtin_ctzll(dead);
      ZeroW1DeadRow(wi * 64U + static_cast<uint32_t>(bit), w1_out);
      dead &= dead - 1ULL;
    }
  }

  // Decode W1 (v7 wave32 b128 HUF_PAIR) -> direct EmitW1RowMantToEbs8
  const uint32_t n_waves = (n_alive + 31U) / 32U;
  const uint32_t* wave_off_u16 =
      reinterpret_cast<const uint32_t*>(slab_ptr + hdr.w1_grp_base_off);
  const uint32_t* w1_s_u32 =
      reinterpret_cast<const uint32_t*>(slab_ptr + hdr.w1_stream_off);
  const uint8_t w1_base = static_cast<uint8_t>(hdr.w1_base_e8m0);
  alignas(64) uint8_t mant768[768];
  uint8_t sc24[24];

  for (uint32_t w_idx = 0; w_idx < n_waves; ++w_idx) {
    const size_t w_u32_base = static_cast<size_t>(wave_off_u16[w_idx]) >> 1;
    const uint32_t ml_u16 =
        (wave_off_u16[w_idx + 1U] - wave_off_u16[w_idx]) >> 5;
    const uint32_t n_full = ml_u16 >> 3;
    const uint32_t rem_u16 = ml_u16 & 7U;
    const uint32_t rem_u32 = rem_u16 >> 1;
    const uint32_t has_odd = rem_u16 & 1U;

    for (uint32_t lane32 = 0; lane32 < 32U; ++lane32) {
      const uint32_t row = w_idx * 32U + lane32;
      if (row >= n_alive) break;
      const uint32_t g64 = row >> 6;
      const uint32_t l64 = row & 63U;

      uint64_t buf = 0;
      int ba = 0;
      uint32_t wi32 = 0;
      for (uint32_t b = 0; b < 24U; ++b) {
        const uint8_t sc = w1_sc_coal[(g64 * 24U + b) * 64U + l64];
        sc24[b] = sc;
        const uint16_t* lut_b = w1_lut + ((sc > w1_base) ? 1024U : 0U);
        uint8_t* dst_b = mant768 + b * 32U;
        for (uint32_t p = 0; p < 16U; ++p) {
          if (ba < 16) {
            const uint32_t w = ReadHufW1V7Word(w1_s_u32, w_u32_base, n_full,
                                               rem_u32, has_odd, lane32, wi32++);
            buf |= static_cast<uint64_t>(w) << static_cast<uint32_t>(ba);
            ba += 32;
          }
          const uint16_t ent = lut_b[buf & 0x3FFU];
          const uint32_t clen = ent & 0xFU;
          const uint32_t m0 = (ent >> 4) & 7U;
          const uint32_t m1 = (ent >> 7) & 7U;
          const uint32_t nz0 = (ent >> 10) & 1U;
          const uint32_t nz1 = (ent >> 11) & 1U;
          const uint32_t tot = (ent >> 12) & 0xFU;
          const uint32_t s0 = nz0 ? static_cast<uint32_t>((buf >> clen) & 1U) : 0U;
          const uint32_t s1 =
              nz1 ? static_cast<uint32_t>((buf >> (clen + nz0)) & 1U) : 0U;
          dst_b[2U * p] = static_cast<uint8_t>(kE2M1I8[(s0 << 3) | m0]);
          dst_b[2U * p + 1U] = static_cast<uint8_t>(kE2M1I8[(s1 << 3) | m1]);
          buf >>= tot;
          ba -= static_cast<int>(tot);
        }
      }
      const uint32_t oc = orig_col[row];
      if (oc < 4096U) {
        EmitW1RowMantToEbs8(oc, mant768, sc24, w1_out);
      }
    }
  }

  // Decode W2 (v7 HUF_PAIR W2_ZSKIP) -> direct EmitW2Step16MantAllRows
  const uint32_t* grp64_off =
      reinterpret_cast<const uint32_t*>(w2_base_ptr + w2h.col_dir_off);
  const uint8_t* col_u16len = w2_base_ptr + w2h.col_dir_off + 256U;
  const uint16_t* w2_st =
      reinterpret_cast<const uint16_t*>(w2_base_ptr + w2h.stream_off);
  const uint32_t w2_u16 = w2h.stream_u16;
  const uint8_t w2_base = static_cast<uint8_t>(w2h.base_e8m0);

  alignas(64) uint8_t mant_768x16[768 * 16];
  uint8_t sc_768[768];
  const uint16_t* row_lut[768];

  for (uint32_t grp = 0; grp < 64U; ++grp) {
    uint32_t wp_cur = grp64_off[grp];
    for (uint32_t s_loc = 0; s_loc < 4U; ++s_loc) {
      const uint32_t step16 = grp * 4U + s_loc;
      const uint32_t sb = step16 >> 1;
      if ((s_loc & 1U) == 0U) {
        for (uint32_t r = 0; r < 768U; ++r) {
          const uint8_t sc = w2_scales[r * 128U + sb];
          sc_768[r] = sc;
          row_lut[r] = w2_lut + ((sc > w2_base) ? 1024U : 0U);
        }
      }
      std::memset(mant_768x16, 0, sizeof(mant_768x16));
      for (uint32_t j = 0; j < 16U; ++j) {
        const uint32_t c = step16 * 16U + j;
        const uint32_t clen_w = col_u16len[c];
        if (clen_w == 0U) continue;
        uint32_t wp = wp_cur;
        wp_cur += clen_w;
        uint64_t buf = 0;
        int ba = 0;
        for (uint32_t r = 0; r < 768U; r += 2U) {
          if (ba < 16) {
            if (wp + 1U < w2_u16) {
              uint32_t w32 = 0;
              std::memcpy(&w32, w2_st + wp, 4);
              buf |= static_cast<uint64_t>(w32) << static_cast<uint32_t>(ba);
              wp += 2U;
              ba += 32;
            } else if (wp < w2_u16) {
              buf |= static_cast<uint64_t>(w2_st[wp++])
                     << static_cast<uint32_t>(ba);
              ba += 16;
            }
          }
          const uint16_t ent = row_lut[r][buf & 0x3FFU];
          const uint32_t clen = ent & 0xFU;
          const uint32_t m0 = (ent >> 4) & 7U;
          const uint32_t m1 = (ent >> 7) & 7U;
          const uint32_t nz0 = (ent >> 10) & 1U;
          const uint32_t nz1 = (ent >> 11) & 1U;
          const uint32_t tot = (ent >> 12) & 0xFU;
          const uint32_t s0 = nz0 ? static_cast<uint32_t>((buf >> clen) & 1U) : 0U;
          const uint32_t s1 =
              nz1 ? static_cast<uint32_t>((buf >> (clen + nz0)) & 1U) : 0U;
          mant_768x16[r * 16U + j] = static_cast<uint8_t>(kE2M1I8[(s0 << 3) | m0]);
          mant_768x16[(r + 1U) * 16U + j] =
              static_cast<uint8_t>(kE2M1I8[(s1 << 3) | m1]);
          buf >>= tot;
          ba -= static_cast<int>(tot);
        }
      }
      EmitW2Step16MantAllRows(step16, mant_768x16, sc_768, w2_out);
    }
  }
  return 0;
}

bool LoadXdnaHalSymbols(V7RepackContext* ctx, const char* hal_so_path) {
  if (ctx->hal_loaded) return true;
  void* lib = nullptr;
  if (hal_so_path && hal_so_path[0]) {
    lib = dlopen(hal_so_path, RTLD_NOW | RTLD_NOLOAD);
    if (!lib) lib = dlopen(hal_so_path, RTLD_NOW | RTLD_LOCAL);
  }
  if (!lib) lib = dlopen("libnc16_xdna_hal.so", RTLD_NOW | RTLD_NOLOAD);
  if (!lib) {
    SetErr(std::string("dlopen libnc16_xdna_hal.so failed: ") +
           (dlerror() ? dlerror() : "unknown"));
    return false;
  }
  auto sym = [&](const char* name, auto& fn) -> bool {
    void* p = dlsym(lib, name);
    if (!p) {
      SetErr(std::string("dlsym failed: ") + name);
      return false;
    }
    fn = reinterpret_cast<decltype(fn)>(p);
    return true;
  };
  ctx->hal.lib = lib;
  if (!sym("nc16_xdna_alloc_buffer", ctx->hal.alloc_buffer) ||
      !sym("nc16_xdna_free_buffer", ctx->hal.free_buffer) ||
      !sym("nc16_xdna_flush_buffer", ctx->hal.flush_buffer) ||
      !sym("nc16_xdna_invalidate_buffer", ctx->hal.invalidate_buffer) ||
      !sym("nc16_xdna_dispatch_sync", ctx->hal.dispatch_sync) ||
      !sym("nc16_xdna_dispatch_async", ctx->hal.dispatch_async) ||
      !sym("nc16_xdna_wait_signal", ctx->hal.wait_signal) ||
      !sym("nc16_xdna_last_error", ctx->hal.last_error)) {
    dlclose(lib);
    ctx->hal.lib = nullptr;
    return false;
  }
  ctx->hal.alloc_unified_buffer =
      reinterpret_cast<void* (*)(void*, uint64_t, uint64_t, void**, int*)>(
          dlsym(lib, "nc16_xdna_alloc_unified_buffer"));
  ctx->hal_loaded = true;
  return true;
}

inline uint8_t F32ToE4M3Local(float x) {
  if (x > 448.0f) x = 448.0f;
  if (x < -448.0f) x = -448.0f;
  const uint8_t sign = (x < 0.0f) ? 0x80u : 0x00u;
  const float ax = fabsf(x);
  if (ax < (1.0f / 512.0f)) return sign;
  int e = static_cast<int>(floorf(log2f(ax)));
  if (e < -6) {
    int m = static_cast<int>(nearbyintf(ax * 512.0f));
    if (m < 0) m = 0;
    if (m > 7) m = 7;
    return static_cast<uint8_t>(sign | static_cast<uint8_t>(m));
  }
  float scale = ldexpf(1.0f, e);
  int mant = static_cast<int>(nearbyintf((ax / scale - 1.0f) * 8.0f));
  if (mant >= 8) {
    mant = 0;
    e += 1;
  }
  int eb = e + 7;
  if (eb < 1) eb = 1;
  if (eb > 15) eb = 15;
  if (eb == 15 && mant > 6) mant = 6;
  return static_cast<uint8_t>(sign | ((eb & 0xF) << 3) | (mant & 0x7));
}

bool EnsureDenseBo(V7RepackContext* ctx, void* xdna_ctx, void*& bo, void*& ptr,
                   uint64_t& cap, uint64_t need) {
  const uint64_t aligned = std::max<uint64_t>(4096ULL, AlignUp(need, 4096ULL));
  if (ctx->xdna_owner != xdna_ctx) {
    ctx->ReleaseXdnaBos();
    ctx->xdna_owner = xdna_ctx;
  }
  if (bo && cap >= aligned) return true;
  if (bo) {
    ctx->hal.free_buffer(xdna_ctx, bo);
    bo = nullptr;
    ptr = nullptr;
    cap = 0;
  }
  bo = ctx->hal.alloc_buffer(xdna_ctx, aligned, 4096, &ptr);
  if (!bo || !ptr) {
    SetErr("nc16_xdna_alloc_buffer failed for dense scratch");
    return false;
  }
  cap = aligned;
  return true;
}

bool EnsureMoeBos(V7RepackContext* ctx, void* xdna_ctx) {
  if (ctx->xdna_owner != xdna_ctx) {
    ctx->ReleaseXdnaBos();
    ctx->xdna_owner = xdna_ctx;
  }
  if (ctx->moe_bos_ready) return true;
  constexpr uint64_t kW1Bytes = NC16_V7_NPU_W1_EBS8_BYTES;
  constexpr uint64_t kW2Bytes = NC16_V7_NPU_W2_EBS16_BYTES;
  constexpr uint64_t kQex12Bytes = 4ULL * 8ULL * 11264ULL;
  constexpr uint64_t kQexBytes = 4ULL * 8ULL * 5632ULL;
  constexpr uint64_t kYBytes = 64ULL * 768ULL * 4ULL;
  auto ab = [&](void*& b, void*& p, uint64_t sz) -> bool {
    b = ctx->hal.alloc_buffer(xdna_ctx, sz, 64, &p);
    return b != nullptr && p != nullptr;
  };
  for (int s = 0; s < kMoeRingSlots; ++s) {
    if (!ab(ctx->moe_b_w1[s], ctx->moe_p_w1[s], kW1Bytes) ||
        !ab(ctx->moe_b_w2[s], ctx->moe_p_w2[s], kW2Bytes)) {
      ctx->ReleaseXdnaBos();
      SetErr("nc16_xdna_alloc_buffer failed for MoE BO ring");
      return false;
    }
  }
  for (int i = 0; i < 2; ++i) {
    if (!ab(ctx->moe_b_h[i], ctx->moe_p_h[i], kMoeHBytesM256) ||
        !ab(ctx->moe_b_q12[i], ctx->moe_p_q12[i], kQex12Bytes) ||
        !ab(ctx->moe_b_q1[i], ctx->moe_p_q1[i], kQexBytes) ||
        !ab(ctx->moe_b_q2[i], ctx->moe_p_q2[i], kQexBytes) ||
        !ab(ctx->moe_b_y1[i], ctx->moe_p_y1[i], kYBytes) ||
        !ab(ctx->moe_b_y2[i], ctx->moe_p_y2[i], kYBytes)) {
      ctx->ReleaseXdnaBos();
      SetErr("nc16_xdna_alloc_buffer failed for MoE ping-pong BOs");
      return false;
    }
  }
  ctx->moe_bos_ready = true;
  return true;
}

bool EnsureMoeFastBos(V7RepackContext* ctx, void* xdna_ctx) {
  if (ctx->xdna_owner != xdna_ctx) {
    ctx->ReleaseXdnaBos();
    ctx->xdna_owner = xdna_ctx;
  }
  if (ctx->moe_fast_bos_ready) return true;
  constexpr uint64_t kW1Bytes = NC16_V7_NPU_W1_EBS8_BYTES;
  auto ab = [&](void*& b, void*& p, uint64_t sz) -> bool {
    if (b && p) return true;
    b = ctx->hal.alloc_buffer(xdna_ctx, sz, 64, &p);
    return b != nullptr && p != nullptr;
  };
  for (int s = 0; s < kMoeRingSlots; ++s) {
    if (!ab(ctx->moe_b_w1[s], ctx->moe_p_w1[s], kW1Bytes) ||
        !ab(ctx->moe_b_w2d[s], ctx->moe_p_w2d[s], kMoeW2DenseEbs8Bytes)) {
      ctx->ReleaseXdnaBos();
      SetErr("nc16_xdna_alloc_buffer failed for fast MoE BO ring");
      return false;
    }
    // Zero cols 6..7 (padded rows 768..1023) ONCE forever!
    const size_t col_bytes = 16ULL * 8ULL * 32ULL * 144ULL;
    std::memset(static_cast<uint8_t*>(ctx->moe_p_w2d[s]) + 6ULL * col_bytes, 0,
                2ULL * col_bytes);
    ctx->hal.flush_buffer(ctx->moe_b_w2d[s], 6ULL * col_bytes,
                          2ULL * col_bytes);
  }
  for (int i = 0; i < kMoePipeSlots; ++i) {
    if (!ab(ctx->moe_b_h[i], ctx->moe_p_h[i], kMoeHBytesM256) ||
        !ab(ctx->moe_b_w1c[i], ctx->moe_p_w1c[i], kMoeW1OutF32BytesM256) ||
        !ab(ctx->moe_b_w2a[i], ctx->moe_p_w2a[i], kMoeW2InEbs8BytesM256) ||
        !ab(ctx->moe_b_w2c[i], ctx->moe_p_w2c[i], kMoeW2OutF32BytesM256)) {
      ctx->ReleaseXdnaBos();
      SetErr("nc16_xdna_alloc_buffer failed for fast MoE ping-pong BOs");
      return false;
    }
  }
  ctx->moe_fast_bos_ready = true;
  return true;
}

bool EnsureMoeIoBufs(V7RepackContext* ctx) {
  for (int i = 0; i < kMoeIoSlots; ++i) {
    if (ctx->moe_io_bufs[i] && ctx->moe_io_caps[i] >= kMoeIoSlotCap) continue;
    if (ctx->moe_io_bufs[i]) {
      std::free(ctx->moe_io_bufs[i]);
      ctx->moe_io_bufs[i] = nullptr;
      ctx->moe_io_caps[i] = 0;
    }
    void* p = nullptr;
    if (posix_memalign(&p, 4096, kMoeIoSlotCap) != 0 || !p) {
      SetErr("posix_memalign failed for MoE io_uring bounce ring");
      return false;
    }
    ctx->moe_io_bufs[i] = static_cast<uint8_t*>(p);
    ctx->moe_io_caps[i] = kMoeIoSlotCap;
  }
  return true;
}

// Direct W1 row scatter into nc16_gemm_ws_m64_nt1024_k768_nb4_kb256 B layout:
// [8_col, 4_nb, 3_kb, 8_st, 32_s, 16_r, 9_B] (exact 3,538,944 B!).
inline void EmitW1RowMantToGemmB(uint32_t orig_r,
                                 const uint8_t* __restrict mant768,
                                 const uint8_t* __restrict sc24,
                                 uint8_t* __restrict w1_out) {
  const size_t nb = orig_r >> 10;
  const size_t col = (orig_r >> 7) & 7U;
  const size_t st = (orig_r >> 4) & 7U;
  const size_t r16 = orig_r & 15U;
  const size_t col_nb_base = (col * 4U + nb) * 3U;
  for (size_t kb = 0; kb < 3U; ++kb) {
    uint8_t* base =
        w1_out + ((col_nb_base + kb) * 8U + st) * 32U * 144U + r16 * 9U;
    for (size_t b_loc = 0; b_loc < 8U; ++b_loc) {
      const size_t b = kb * 8U + b_loc;
      const uint32_t sc_p2 = static_cast<uint32_t>(sc24[b]) + 2U;
      const uint8_t e_val = static_cast<uint8_t>(sc_p2 > 255U ? 255U : sc_p2);
      const uint8_t* mb = mant768 + b * 32U;
      for (size_t sub = 0; sub < 4U; ++sub) {
        uint8_t* dst = base + (b_loc * 4U + sub) * 144U;
        uint64_t m8 = 0;
        std::memcpy(&m8, mb + sub * 8U, 8);
        dst[0] = (m8 != 0ULL) ? e_val : 0U;
        std::memcpy(dst + 1, &m8, 8);
      }
    }
  }
}

inline void ZeroW1DeadRowGemmB(uint32_t orig_r, uint8_t* __restrict w1_out) {
  const size_t nb = orig_r >> 10;
  const size_t col = (orig_r >> 7) & 7U;
  const size_t st = (orig_r >> 4) & 7U;
  const size_t r16 = orig_r & 15U;
  const size_t col_nb_base = (col * 4U + nb) * 3U;
  for (size_t kb = 0; kb < 3U; ++kb) {
    uint8_t* base =
        w1_out + ((col_nb_base + kb) * 8U + st) * 32U * 144U + r16 * 9U;
    for (size_t s = 0; s < 32U; ++s) {
      std::memset(base + s * 144U, 0, 9);
    }
  }
}

// Direct W2 8-col scatter into nc16_gemm_ws_m64_nt1024_k4096_nb1_kb256 B layout:
// [8_col, 1_nb, 16_kb, 8_st, 32_s, 16_r, 9_B] (cols 0..5 only; cols 6..7 stay 0!).
inline void EmitW2Step8ToGemmB(size_t step8,
                               const uint8_t* __restrict mant_768x8,
                               const uint8_t* __restrict sc_768,
                               uint8_t* __restrict w2_out) {
  const size_t kb = step8 >> 5;
  const size_t s = step8 & 31U;
  for (size_t col = 0; col < 6U; ++col) {
    const size_t col_kb_base = (col * 16U + kb) * 8U;
    for (size_t st = 0; st < 8U; ++st) {
      uint8_t* dst_s = w2_out + ((col_kb_base + st) * 32U + s) * 144U;
      const size_t r_base = col * 128U + st * 16U;
      for (size_t r16 = 0; r16 < 16U; ++r16) {
        const size_t r = r_base + r16;
        uint64_t m8 = 0;
        std::memcpy(&m8, mant_768x8 + r * 8U, 8);
        uint8_t* dst = dst_s + r16 * 9U;
        if (m8 != 0ULL) {
          const uint32_t sc_p2 = static_cast<uint32_t>(sc_768[r]) + 2U;
          dst[0] = static_cast<uint8_t>(sc_p2 > 255U ? 255U : sc_p2);
          std::memcpy(dst + 1, &m8, 8);
        } else {
          std::memset(dst, 0, 9);
        }
      }
    }
  }
}

// Branchless v7 expert slab decoder directly into dense large-M GEMM B buffers
// (w1_gemm_b: 3,538,944 B, w2_gemm_b: 4,718,592 B with cols 6..7 pre-zeroed).
// Expects slab_ptr buffer to have >= 8 trailing readable padding bytes.
int DecodeV7ExpertSlabDenseFast(const V7RepackContext* ctx,
                                const uint8_t* slab_ptr, size_t slab_bytes,
                                uint8_t* w1_out, uint8_t* w2_out) {
  if (slab_bytes < sizeof(nc16_expert_slab_hdr_t)) return -40;
  nc16_expert_slab_hdr_t hdr{};
  std::memcpy(&hdr, slab_ptr, sizeof(hdr));
  if (hdr.magic != NC16_SLAB_MAGIC) return -41;
  if ((hdr.flags & NC16_SLAB_FLAG_V6_HUF_PAIR_W1) == 0 ||
      (hdr.flags & NC16_SLAB_FLAG_V6_HUF_PAIR_W2Z) == 0 ||
      (hdr.flags & NC16_SLAB_FLAG_V6_SPLIT_W1W2) == 0) {
    return -42;
  }
  const uint32_t n_alive = hdr.n_alive;
  if (n_alive == 0 || n_alive > 4096U) return -43;
  const uint64_t slab_align =
      (hdr.flags & NC16_SLAB_FLAG_V7_ALIGN512) ? 512ULL : 4096ULL;
  const uint64_t w1_ext = AlignUp(hdr.payload_bytes, slab_align);
  if (w1_ext + sizeof(nc16_v6_w2_hdr_t) > slab_bytes) return -44;

  nc16_v6_w2_hdr_t w2h{};
  std::memcpy(&w2h, slab_ptr + w1_ext, sizeof(w2h));
  if (w2h.magic != NC16_V6_W2_MAGIC) return -45;

  auto it_w1_huf = ctx->huf_lut12.find(hdr.tbl_w1_nib);
  auto it_w2_huf = ctx->huf_lut12.find(hdr.tbl_w2_nib);
  auto it_w1_sc0 = ctx->e8m0_tbls.find(hdr.tbl_w1_scale);
  auto it_w1_sc1 = ctx->e8m0_tbls.find(hdr.tbl_w1_scale_ctx1);
  auto it_w2_sc = ctx->e8m0_tbls.find(hdr.tbl_w2_scale);
  if (it_w1_huf == ctx->huf_lut12.end() ||
      it_w2_huf == ctx->huf_lut12.end()) {
    return -46;
  }
  const uint32_t* w1_lut = it_w1_huf->second.data();
  const uint32_t* w2_lut = it_w2_huf->second.data();

  const uint32_t n_grp = (n_alive + 63U) / 64U;
  alignas(64) uint8_t w1_sc_coal[64U * 24U * 64U];
  if (hdr.flags & NC16_SLAB_FLAG_V6_SCALES_TANS) {
    if (it_w1_sc0 == ctx->e8m0_tbls.end() || it_w1_sc1 == ctx->e8m0_tbls.end()) {
      return -47;
    }
    const uint8_t* w1sc = slab_ptr + hdr.w1_scales_off;
    int rc = tans_v5_decode_scales_w64(
        it_w1_sc0->second.get(), it_w1_sc1->second.get(), n_grp * 24U, 24U,
        static_cast<uint8_t>(hdr.w1_base_e8m0), w1sc,
        reinterpret_cast<const uint16_t*>(w1sc + 64U),
        (hdr.w1_scales_len - 64U) / 2U, w1_sc_coal);
    if (rc != 0) return -48;
  } else {
    const uint8_t* sorted = slab_ptr + hdr.w1_scales_off;
    const uint8_t pad_val = static_cast<uint8_t>(hdr.w1_base_e8m0);
    for (uint32_t g = 0; g < n_grp; ++g) {
      for (uint32_t b = 0; b < 24U; ++b) {
        for (uint32_t l = 0; l < 64U; ++l) {
          const uint32_t r = g * 64U + l;
          w1_sc_coal[(g * 24U + b) * 64U + l] =
              (r < n_alive) ? sorted[r * 24U + b] : pad_val;
        }
      }
    }
  }

  alignas(64) uint8_t w2_scales[768 * 128];
  const uint8_t* w2_base_ptr = slab_ptr + w1_ext;
  if (w2h.scales_codec == 1U) {
    if (it_w2_sc == ctx->e8m0_tbls.end()) return -49;
    const uint8_t* w2sc = w2_base_ptr + w2h.scales_off;
    int rc = tans_v5_decode_scales_w64(
        it_w2_sc->second.get(), it_w2_sc->second.get(), 1536U, 0U, 255U, w2sc,
        reinterpret_cast<const uint16_t*>(w2sc + 64U),
        (w2h.scales_len - 64U) / 2U, w2_scales);
    if (rc != 0) return -50;
  } else {
    std::memcpy(w2_scales, w2_base_ptr + w2h.scales_off, sizeof(w2_scales));
  }

  // Zero dead W1 rows
  const uint16_t* orig_col =
      reinterpret_cast<const uint16_t*>(slab_ptr + hdr.w1_orig_col_off);
  uint64_t written_bm[64] = {};
  for (uint32_t r = 0; r < n_alive; ++r) {
    const uint32_t oc = orig_col[r];
    if (oc < 4096U) written_bm[oc >> 6] |= (1ULL << (oc & 63U));
  }
  for (uint32_t wi = 0; wi < 64U; ++wi) {
    uint64_t dead = ~written_bm[wi];
    while (dead) {
      int bit = __builtin_ctzll(dead);
      ZeroW1DeadRowGemmB(wi * 64U + static_cast<uint32_t>(bit), w1_out);
      dead &= dead - 1ULL;
    }
  }

  // Decode W1 (v7 wave32 b128 HUF_PAIR) with 4-lane branchless 12-bit sign-fused
  // LUT decode -> direct EmitW1RowMantToGemmB (1.64 ms/expert, 0 refill branches!)
  const uint32_t n_waves = (n_alive + 31U) / 32U;
  const uint32_t* wave_off_u16 =
      reinterpret_cast<const uint32_t*>(slab_ptr + hdr.w1_grp_base_off);
  const uint32_t* w1_s_u32 =
      reinterpret_cast<const uint32_t*>(slab_ptr + hdr.w1_stream_off);
  const uint8_t w1_base = static_cast<uint8_t>(hdr.w1_base_e8m0);
  alignas(64) uint32_t lbuf[4][256];
  alignas(64) uint8_t mant768_4[4][768];
  uint8_t sc24_4[4][24];

  auto gather_w1_lane = [&](size_t w_u32_base, uint32_t n_full,
                            uint32_t rem_u32, uint32_t has_odd, uint32_t ln,
                            uint32_t* dst) {
    const uint32_t* src = w1_s_u32 + w_u32_base + ln * 4U;
    for (uint32_t r = 0; r < n_full; ++r) {
      std::memcpy(dst + r * 4U, src + r * 128U, 16);
    }
    uint32_t o = n_full * 4U;
    for (uint32_t t = 0; t < rem_u32; ++t) {
      dst[o++] = w1_s_u32[w_u32_base + n_full * 128U + t * 32U + ln];
    }
    if (has_odd) {
      const uint32_t wd =
          w1_s_u32[w_u32_base + n_full * 128U + rem_u32 * 32U + (ln >> 1)];
      dst[o++] = (wd >> ((ln & 1U) * 16U)) & 0xFFFFU;
    }
    dst[o] = 0U;
    dst[o + 1U] = 0U;
  };

  for (uint32_t w_idx = 0; w_idx < n_waves; ++w_idx) {
    const size_t w_u32_base = static_cast<size_t>(wave_off_u16[w_idx]) >> 1;
    const uint32_t ml_u16 =
        (wave_off_u16[w_idx + 1U] - wave_off_u16[w_idx]) >> 5;
    const uint32_t n_full = ml_u16 >> 3;
    const uint32_t rem_u16 = ml_u16 & 7U;
    const uint32_t rem_u32 = rem_u16 >> 1;
    const uint32_t has_odd = rem_u16 & 1U;
    const uint32_t need_words = n_full * 4U + rem_u32 + has_odd + 2U;
    if (need_words > 256U) return -51;

    uint32_t lane32 = 0;
    for (; lane32 + 4U <= 32U && w_idx * 32U + lane32 + 4U <= n_alive;
         lane32 += 4U) {
      const uint32_t row0 = w_idx * 32U + lane32;
      const uint32_t g64 = row0 >> 6;
      const uint32_t l64_0 = row0 & 63U;
      for (int k = 0; k < 4; ++k) {
        gather_w1_lane(w_u32_base, n_full, rem_u32, has_odd,
                       lane32 + static_cast<uint32_t>(k), lbuf[k]);
      }
      const uint8_t* p0 = reinterpret_cast<const uint8_t*>(lbuf[0]);
      const uint8_t* p1 = reinterpret_cast<const uint8_t*>(lbuf[1]);
      const uint8_t* p2 = reinterpret_cast<const uint8_t*>(lbuf[2]);
      const uint8_t* p3 = reinterpret_cast<const uint8_t*>(lbuf[3]);
      uint32_t bp0 = 0, bp1 = 0, bp2 = 0, bp3 = 0;

      for (uint32_t b = 0; b < 24U; ++b) {
        const uint8_t* sr = w1_sc_coal + (g64 * 24U + b) * 64U + l64_0;
        const uint32_t* L0 = w1_lut + ((sr[0] > w1_base) ? 4096U : 0U);
        const uint32_t* L1 = w1_lut + ((sr[1] > w1_base) ? 4096U : 0U);
        const uint32_t* L2 = w1_lut + ((sr[2] > w1_base) ? 4096U : 0U);
        const uint32_t* L3 = w1_lut + ((sr[3] > w1_base) ? 4096U : 0U);
        sc24_4[0][b] = sr[0];
        sc24_4[1][b] = sr[1];
        sc24_4[2][b] = sr[2];
        sc24_4[3][b] = sr[3];
        uint16_t* d0 = reinterpret_cast<uint16_t*>(mant768_4[0] + b * 32U);
        uint16_t* d1 = reinterpret_cast<uint16_t*>(mant768_4[1] + b * 32U);
        uint16_t* d2 = reinterpret_cast<uint16_t*>(mant768_4[2] + b * 32U);
        uint16_t* d3 = reinterpret_cast<uint16_t*>(mant768_4[3] + b * 32U);
        for (uint32_t p = 0; p < 16U; ++p) {
          uint32_t x0, x1, x2, x3;
          std::memcpy(&x0, p0 + (bp0 >> 3), 4);
          x0 = (x0 >> (bp0 & 7U)) & 0xFFFU;
          std::memcpy(&x1, p1 + (bp1 >> 3), 4);
          x1 = (x1 >> (bp1 & 7U)) & 0xFFFU;
          std::memcpy(&x2, p2 + (bp2 >> 3), 4);
          x2 = (x2 >> (bp2 & 7U)) & 0xFFFU;
          std::memcpy(&x3, p3 + (bp3 >> 3), 4);
          x3 = (x3 >> (bp3 & 7U)) & 0xFFFU;
          const uint32_t e0 = L0[x0], e1 = L1[x1], e2 = L2[x2], e3 = L3[x3];
          d0[p] = static_cast<uint16_t>(e0);
          bp0 += e0 >> 16;
          d1[p] = static_cast<uint16_t>(e1);
          bp1 += e1 >> 16;
          d2[p] = static_cast<uint16_t>(e2);
          bp2 += e2 >> 16;
          d3[p] = static_cast<uint16_t>(e3);
          bp3 += e3 >> 16;
        }
      }
      for (int k = 0; k < 4; ++k) {
        const uint32_t oc = orig_col[row0 + static_cast<uint32_t>(k)];
        if (oc < 4096U) {
          EmitW1RowMantToGemmB(oc, mant768_4[k], sc24_4[k], w1_out);
        }
      }
    }
    for (; lane32 < 32U; ++lane32) {
      const uint32_t row = w_idx * 32U + lane32;
      if (row >= n_alive) break;
      const uint32_t g64 = row >> 6;
      const uint32_t l64 = row & 63U;
      gather_w1_lane(w_u32_base, n_full, rem_u32, has_odd, lane32, lbuf[0]);
      const uint8_t* p0 = reinterpret_cast<const uint8_t*>(lbuf[0]);
      uint32_t bp0 = 0;
      for (uint32_t b = 0; b < 24U; ++b) {
        const uint8_t sc = w1_sc_coal[(g64 * 24U + b) * 64U + l64];
        sc24_4[0][b] = sc;
        const uint32_t* L0 = w1_lut + ((sc > w1_base) ? 4096U : 0U);
        uint16_t* d0 = reinterpret_cast<uint16_t*>(mant768_4[0] + b * 32U);
        for (uint32_t p = 0; p < 16U; ++p) {
          uint32_t x0;
          std::memcpy(&x0, p0 + (bp0 >> 3), 4);
          x0 = (x0 >> (bp0 & 7U)) & 0xFFFU;
          const uint32_t e0 = L0[x0];
          d0[p] = static_cast<uint16_t>(e0);
          bp0 += e0 >> 16;
        }
      }
      const uint32_t oc = orig_col[row];
      if (oc < 4096U) {
        EmitW1RowMantToGemmB(oc, mant768_4[0], sc24_4[0], w1_out);
      }
    }
  }

  // Decode W2 (v7 HUF_PAIR W2_ZSKIP) with 4+4 branchless 12-bit sign-fused LUT
  // decode (0 register spills, 0 refill branches, 1.67 ms/expert!) -> direct emit!
  const uint32_t* grp64_off =
      reinterpret_cast<const uint32_t*>(w2_base_ptr + w2h.col_dir_off);
  const uint8_t* col_u16len = w2_base_ptr + w2h.col_dir_off + 256U;
  const uint8_t* w2_bytes = w2_base_ptr + w2h.stream_off;
  const uint8_t w2_base = static_cast<uint8_t>(w2h.base_e8m0);

  uint8_t sc_p2_768[768];
  const uint32_t* row_lut[768];
  alignas(64) uint32_t lo_lo[384], lo_hi[384];
  alignas(64) uint32_t hi_lo[384], hi_hi[384];

  for (uint32_t grp = 0; grp < 64U; ++grp) {
    uint32_t wp_cur = grp64_off[grp];
    for (uint32_t s_loc = 0; s_loc < 8U; ++s_loc) {
      const uint32_t step8 = grp * 8U + s_loc;
      if ((s_loc & 3U) == 0U) {
        const uint32_t sb = step8 >> 2;
        for (uint32_t r = 0; r < 768U; ++r) {
          const uint8_t sc = w2_scales[r * 128U + sb];
          const uint32_t sc_p2 = static_cast<uint32_t>(sc) + 2U;
          sc_p2_768[r] = static_cast<uint8_t>(sc_p2 > 255U ? 255U : sc_p2);
          row_lut[r] = w2_lut + ((sc > w2_base) ? 4096U : 0U);
        }
      }
      const uint8_t* cp[8] = {};
      uint32_t act_mask = 0;
      for (uint32_t j = 0; j < 8U; ++j) {
        const uint32_t clen_w = col_u16len[step8 * 8U + j];
        if (clen_w != 0U) {
          cp[j] = w2_bytes + static_cast<size_t>(wp_cur) * 2U;
          wp_cur += clen_w;
          act_mask |= (1U << j);
        }
      }
      const size_t kb = step8 >> 5;
      const size_t s = step8 & 31U;
      if (act_mask == 0U) {
        for (size_t col = 0; col < 6U; ++col) {
          const size_t col_kb_base = (col * 16U + kb) * 8U;
          for (size_t st = 0; st < 8U; ++st) {
            std::memset(w2_out + ((col_kb_base + st) * 32U + s) * 144U, 0,
                        144U);
          }
        }
        continue;
      }

      // Pass 1: columns 0..3 -> L1-resident lo_lo[384], lo_hi[384]
      if ((act_mask & 0x0FU) == 0x0FU) {
        uint32_t b0 = 0, b1 = 0, b2 = 0, b3 = 0;
        const uint8_t *q0 = cp[0], *q1 = cp[1], *q2 = cp[2], *q3 = cp[3];
        for (uint32_t rp = 0; rp < 384U; ++rp) {
          const uint32_t* L = row_lut[rp * 2U];
          uint32_t x0, x1, x2, x3;
          std::memcpy(&x0, q0 + (b0 >> 3), 4);
          x0 = (x0 >> (b0 & 7U)) & 0xFFFU;
          std::memcpy(&x1, q1 + (b1 >> 3), 4);
          x1 = (x1 >> (b1 & 7U)) & 0xFFFU;
          std::memcpy(&x2, q2 + (b2 >> 3), 4);
          x2 = (x2 >> (b2 & 7U)) & 0xFFFU;
          std::memcpy(&x3, q3 + (b3 >> 3), 4);
          x3 = (x3 >> (b3 & 7U)) & 0xFFFU;
          const uint32_t e0 = L[x0], e1 = L[x1], e2 = L[x2], e3 = L[x3];
          b0 += e0 >> 16;
          b1 += e1 >> 16;
          b2 += e2 >> 16;
          b3 += e3 >> 16;
          lo_lo[rp] = (e0 & 0xFFU) | ((e1 & 0xFFU) << 8) |
                      ((e2 & 0xFFU) << 16) | ((e3 & 0xFFU) << 24);
          lo_hi[rp] = ((e0 >> 8) & 0xFFU) | (((e1 >> 8) & 0xFFU) << 8) |
                      (((e2 >> 8) & 0xFFU) << 16) | (((e3 >> 8) & 0xFFU) << 24);
        }
      } else {
        std::memset(lo_lo, 0, sizeof(lo_lo));
        std::memset(lo_hi, 0, sizeof(lo_hi));
        for (uint32_t j = 0; j < 4U; ++j) {
          if (!cp[j]) continue;
          uint32_t bp = 0;
          const uint8_t* q = cp[j];
          const uint32_t sh = j * 8U;
          for (uint32_t rp = 0; rp < 384U; ++rp) {
            uint32_t x;
            std::memcpy(&x, q + (bp >> 3), 4);
            x = (x >> (bp & 7U)) & 0xFFFU;
            const uint32_t e = row_lut[rp * 2U][x];
            bp += e >> 16;
            lo_lo[rp] |= (e & 0xFFU) << sh;
            lo_hi[rp] |= ((e >> 8) & 0xFFU) << sh;
          }
        }
      }

      // Pass 2: columns 4..7 -> combine with lo_lo/lo_hi -> direct emit to w2_out!
      if ((act_mask & 0xF0U) == 0xF0U) {
        uint32_t b4 = 0, b5 = 0, b6 = 0, b7 = 0;
        const uint8_t *q4 = cp[4], *q5 = cp[5], *q6 = cp[6], *q7 = cp[7];
        uint32_t rp = 0;
        for (size_t col = 0; col < 6U; ++col) {
          const size_t col_kb_base = (col * 16U + kb) * 8U;
          for (size_t st = 0; st < 8U; ++st) {
            uint8_t* dst_s = w2_out + ((col_kb_base + st) * 32U + s) * 144U;
            for (uint32_t r16 = 0; r16 < 16U; r16 += 2U, ++rp) {
              const uint32_t* L = row_lut[rp * 2U];
              uint32_t x4, x5, x6, x7;
              std::memcpy(&x4, q4 + (b4 >> 3), 4);
              x4 = (x4 >> (b4 & 7U)) & 0xFFFU;
              std::memcpy(&x5, q5 + (b5 >> 3), 4);
              x5 = (x5 >> (b5 & 7U)) & 0xFFFU;
              std::memcpy(&x6, q6 + (b6 >> 3), 4);
              x6 = (x6 >> (b6 & 7U)) & 0xFFFU;
              std::memcpy(&x7, q7 + (b7 >> 3), 4);
              x7 = (x7 >> (b7 & 7U)) & 0xFFFU;
              const uint32_t e4 = L[x4], e5 = L[x5], e6 = L[x6], e7 = L[x7];
              b4 += e4 >> 16;
              b5 += e5 >> 16;
              b6 += e6 >> 16;
              b7 += e7 >> 16;
              const uint32_t h0 = (e4 & 0xFFU) | ((e5 & 0xFFU) << 8) |
                                  ((e6 & 0xFFU) << 16) | ((e7 & 0xFFU) << 24);
              const uint32_t h1 = ((e4 >> 8) & 0xFFU) |
                                  (((e5 >> 8) & 0xFFU) << 8) |
                                  (((e6 >> 8) & 0xFFU) << 16) |
                                  (((e7 >> 8) & 0xFFU) << 24);
              const uint64_t m0 =
                  static_cast<uint64_t>(lo_lo[rp]) | (static_cast<uint64_t>(h0) << 32);
              const uint64_t m1 =
                  static_cast<uint64_t>(lo_hi[rp]) | (static_cast<uint64_t>(h1) << 32);
              uint8_t* d0 = dst_s + r16 * 9U;
              d0[0] = m0 ? sc_p2_768[rp * 2U] : 0U;
              std::memcpy(d0 + 1, &m0, 8);
              d0[9] = m1 ? sc_p2_768[rp * 2U + 1U] : 0U;
              std::memcpy(d0 + 10, &m1, 8);
            }
          }
        }
      } else {
        std::memset(hi_lo, 0, sizeof(hi_lo));
        std::memset(hi_hi, 0, sizeof(hi_hi));
        for (uint32_t j = 4U; j < 8U; ++j) {
          if (!cp[j]) continue;
          uint32_t bp = 0;
          const uint8_t* q = cp[j];
          const uint32_t sh = (j - 4U) * 8U;
          for (uint32_t rp = 0; rp < 384U; ++rp) {
            uint32_t x;
            std::memcpy(&x, q + (bp >> 3), 4);
            x = (x >> (bp & 7U)) & 0xFFFU;
            const uint32_t e = row_lut[rp * 2U][x];
            bp += e >> 16;
            hi_lo[rp] |= (e & 0xFFU) << sh;
            hi_hi[rp] |= ((e >> 8) & 0xFFU) << sh;
          }
        }
        uint32_t rp = 0;
        for (size_t col = 0; col < 6U; ++col) {
          const size_t col_kb_base = (col * 16U + kb) * 8U;
          for (size_t st = 0; st < 8U; ++st) {
            uint8_t* dst_s = w2_out + ((col_kb_base + st) * 32U + s) * 144U;
            for (uint32_t r16 = 0; r16 < 16U; r16 += 2U, ++rp) {
              const uint64_t m0 = static_cast<uint64_t>(lo_lo[rp]) |
                                  (static_cast<uint64_t>(hi_lo[rp]) << 32);
              const uint64_t m1 = static_cast<uint64_t>(lo_hi[rp]) |
                                  (static_cast<uint64_t>(hi_hi[rp]) << 32);
              uint8_t* d0 = dst_s + r16 * 9U;
              d0[0] = m0 ? sc_p2_768[rp * 2U] : 0U;
              std::memcpy(d0 + 1, &m0, 8);
              d0[9] = m1 ? sc_p2_768[rp * 2U + 1U] : 0U;
              std::memcpy(d0 + 10, &m1, 8);
            }
          }
        }
      }
    }
  }
  return 0;
}

// Generalized M=64 (m_strips=1) or M=256 (m_strips=4) W1 -> clamped_relu2 -> W2 A packer!
// Register-only 8-wide AVX2 tanh + RNE-BF16 + square -> direct QuantBfp16Ebs8Vec
// (ZERO 128 KiB LUT misses, ZERO scalar branches, ~10x faster!).
inline void FusedW1OutRelu2ToW2InRow(const float* __restrict c_raw,
                                     uint32_t row, uint32_t m_strips,
                                     uint32_t n_real, float clamp_val,
                                     uint8_t* __restrict w2_a_out) {
#if defined(__AVX2__)
  const __m256 v_zero = _mm256_setzero_ps();
  const __m256 v_one = _mm256_set1_ps(1.0f);
  const __m256 v_clamp = _mm256_set1_ps(clamp_val);
  const __m256 v_inv_c = _mm256_set1_ps(1.0f / clamp_val);
  const __m256 v_fast_lim = _mm256_set1_ps(0.25f * clamp_val);
  const __m256 v_c3 = _mm256_set1_ps(-0.33333334f);
  const __m256 v_c5 = _mm256_set1_ps(0.13333334f);
  const __m256 v_m2_inv_c = _mm256_set1_ps(-2.0f / clamp_val);
  const __m256 v_min_arg = _mm256_set1_ps(-24.0f);
  const __m256i v7fff = _mm256_set1_epi32(0x7FFF);
  const __m256i vone_i = _mm256_set1_epi32(1);
  const __m256i vbf16_mask = _mm256_set1_epi32(static_cast<int>(0xFFFF0000U));
#else
  g_relu2_lut.Ensure(clamp_val);
  const float* __restrict lut = g_relu2_lut.tbl;
#endif
  const size_t core_stride = static_cast<size_t>(m_strips) * 8U * 256U;
  {
    for (uint32_t ms = 0; ms < m_strips; ++ms) {
      const uint32_t tok_row_base = (row * m_strips + ms) * 16U;
      if (tok_row_base >= n_real) {
        for (uint32_t kb = 0; kb < 16U; ++kb) {
          std::memset(
              w2_a_out +
                  (((static_cast<size_t>(row) * 16U + kb) * m_strips + ms) *
                   32U) *
                      144U,
              0, 32U * 144U);
        }
        continue;
      }
      const uint32_t r16_lim = std::min<uint32_t>(16U, n_real - tok_row_base);
      for (uint32_t nb = 0; nb < 4U; ++nb) {
        for (uint32_t col = 0; col < 8U; ++col) {
          const float* ms_ptr =
              c_raw + (nb * 32U + row * 8U + col) * core_stride +
              ms * (8U * 256U);
          for (uint32_t st = 0; st < 8U; ++st) {
            const float* tile = ms_ptr + st * 256U;
            const uint32_t k_base16 = nb * 1024U + (col * 8U + st) * 16U;
            for (uint32_t ch = 0; ch < 2U; ++ch) {
              const uint32_t k_col = k_base16 + ch * 8U;
              const uint32_t kb = k_col >> 8;
              const uint32_t s = (k_col & 255U) >> 3;
              uint8_t* dst_s =
                  w2_a_out +
                  (((static_cast<size_t>(row) * 16U + kb) * m_strips + ms) *
                       32U +
                   s) *
                      144U;
              for (uint32_t rh = 0; rh < 2U; ++rh) {
                const float* t88 = tile + (rh * 2U + ch) * 64U;
                const uint32_t r16_0 = rh * 8U;
                uint32_t r8 = 0;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
                for (; r8 + 2U <= 8U && r16_0 + r8 + 1U < r16_lim;
                     r8 += 2U) {
                  const uint32_t r16 = r16_0 + r8;
                  uint8_t* dst0 = dst_s + r16 * 9U;
                  uint8_t* dst1 = dst0 + 9U;
                  const __m512 vf = _mm512_loadu_ps(t88 + r8 * 8U);
                  const __mmask16 pos = _mm512_cmp_ps_mask(
                      vf, _mm512_setzero_ps(), _CMP_GT_OQ);
                  if (pos == 0) {
                    std::memset(dst0, 0, 9);
                    std::memset(dst1, 0, 9);
                    continue;
                  }
                  const __m512 vz = _mm512_maskz_mov_ps(pos, vf);
                  const __m512 vx =
                      _mm512_mul_ps(vz, _mm512_set1_ps(1.0f / clamp_val));
                  const __m512 vx2 = _mm512_mul_ps(vx, vx);
                  const __m512 poly = _mm512_fmadd_ps(
                      _mm512_fmadd_ps(_mm512_set1_ps(0.13333334f), vx2,
                                      _mm512_set1_ps(-0.33333334f)),
                      vx2, _mm512_set1_ps(1.0f));
                  __m512 vcl = _mm512_mul_ps(vz, poly);
                  const __mmask16 gt = _mm512_cmp_ps_mask(
                      vz, _mm512_set1_ps(0.25f * clamp_val), _CMP_GT_OQ);
                  if (gt & 0x00FFU) {
                    const __m256 vz0 = _mm512_castps512_ps256(vz);
                    const __m256 varg = _mm256_max_ps(
                        _mm256_mul_ps(vz0,
                                      _mm256_set1_ps(-2.0f / clamp_val)),
                        _mm256_set1_ps(-24.0f));
                    const __m256 ve = FastExp8Avx2(varg);
                    const __m256 one = _mm256_set1_ps(1.0f);
                    const __m256 vth = _mm256_div_ps(
                        _mm256_sub_ps(one, ve), _mm256_add_ps(one, ve));
                    vcl = _mm512_insertf32x8(
                        vcl, _mm256_mul_ps(_mm256_set1_ps(clamp_val), vth), 0);
                  }
                  if (gt & 0xFF00U) {
                    const __m256 vz1 = _mm512_extractf32x8_ps(vz, 1);
                    const __m256 varg = _mm256_max_ps(
                        _mm256_mul_ps(vz1,
                                      _mm256_set1_ps(-2.0f / clamp_val)),
                        _mm256_set1_ps(-24.0f));
                    const __m256 ve = FastExp8Avx2(varg);
                    const __m256 one = _mm256_set1_ps(1.0f);
                    const __m256 vth = _mm256_div_ps(
                        _mm256_sub_ps(one, ve), _mm256_add_ps(one, ve));
                    vcl = _mm512_insertf32x8(
                        vcl, _mm256_mul_ps(_mm256_set1_ps(clamp_val), vth), 1);
                  }
                  const __m512i u = _mm512_castps_si512(vcl);
                  const __m512i lsb = _mm512_and_si512(
                      _mm512_srli_epi32(u, 16), _mm512_set1_epi32(1));
                  const __m512 vcl_bf = _mm512_castsi512_ps(
                      _mm512_and_si512(
                          _mm512_add_epi32(
                              u, _mm512_add_epi32(_mm512_set1_epi32(0x7FFF),
                                                  lsb)),
                          _mm512_set1_epi32(
                              static_cast<int>(0xFFFF0000U))));
                  const __m512 va = _mm512_maskz_mul_ps(pos, vcl_bf, vcl_bf);
                  QuantBfp16Ebs8Pair(_mm512_castps512_ps256(va),
                                     _mm512_extractf32x8_ps(va, 1), dst0, dst1);
                }
#endif
                for (; r8 < 8U; ++r8) {
                  const uint32_t r16 = r16_0 + r8;
                  uint8_t* dst9 = dst_s + r16 * 9U;
                  if (r16 >= r16_lim) {
                    std::memset(dst9, 0, 9);
                    continue;
                  }
                  const float* s8 = t88 + r8 * 8U;
#if defined(__AVX2__)
                  const __m256 vf = _mm256_loadu_ps(s8);
                  const __m256 vpos = _mm256_cmp_ps(vf, v_zero, _CMP_GT_OQ);
                  if (_mm256_movemask_ps(vpos) == 0) {
                    std::memset(dst9, 0, 9);
                    continue;
                  }
                  const __m256 vz = _mm256_and_ps(vf, vpos);
                  __m256 vcl;
                  if (__builtin_expect(
                          _mm256_movemask_ps(_mm256_cmp_ps(vz, v_fast_lim, _CMP_GT_OQ)) == 0,
                          1)) {
                    // 99.5% fast path (0 < z <= clamp/4 = 4.0): 0-BF16-ULP exact
                    // z * (1 - x^2/3 + 2/15*x^4), ZERO exp, ZERO div!
                    const __m256 vx = _mm256_mul_ps(vz, v_inv_c);
                    const __m256 vx2 = _mm256_mul_ps(vx, vx);
                    const __m256 poly = _mm256_fmadd_ps(_mm256_fmadd_ps(v_c5, vx2, v_c3), vx2, v_one);
                    vcl = _mm256_mul_ps(vz, poly);
                  } else {
                    const __m256 varg = _mm256_max_ps(_mm256_mul_ps(vz, v_m2_inv_c), v_min_arg);
                    const __m256 ve = FastExp8Avx2(varg);
                    const __m256 vth = _mm256_div_ps(_mm256_sub_ps(v_one, ve),
                                                     _mm256_add_ps(v_one, ve));
                    vcl = _mm256_mul_ps(v_clamp, vth);
                  }
                  const __m256i u = _mm256_castps_si256(vcl);
                  const __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(u, 16), vone_i);
                  const __m256 vcl_bf = _mm256_castsi256_ps(
                      _mm256_and_si256(_mm256_add_epi32(u, _mm256_add_epi32(v7fff, lsb)),
                                       vbf16_mask));
                  const __m256 va = _mm256_and_ps(_mm256_mul_ps(vcl_bf, vcl_bf), vpos);
                  QuantBfp16Ebs8Vec(va, dst9);
#else
                  uint32_t u8[8];
                  std::memcpy(u8, s8, 32);
                  uint32_t pos_mask = 0;
                  for (int i = 0; i < 8; ++i) {
                    if ((u8[i] & 0x80000000U) == 0U && u8[i] != 0U) {
                      pos_mask |= (1U << i);
                    }
                  }
                  if (pos_mask == 0U) {
                    std::memset(dst9, 0, 9);
                    continue;
                  }
                  alignas(32) float a8[8];
                  for (int i = 0; i < 8; ++i) {
                    if (pos_mask & (1U << i)) {
                      const uint32_t u = u8[i];
                      const uint32_t h =
                          ((u + 0x7FFFU + ((u >> 16) & 1U)) >> 16) & 0x7FFFU;
                      a8[i] = lut[h];
                    } else {
                      a8[i] = 0.0f;
                    }
                  }
                  QuantBfp16Ebs8(a8, dst9);
#endif
                }
              }
            }
          }
        }
      }
    }
  }
}

// Generalized M=64 (m_strips=1) or M=256 (m_strips=4) W2 weighted scatter-add!
inline void ScatterAddW2DenseOutM(const float* __restrict c_raw,
                                  uint32_t m_strips, const uint32_t* tok_ids,
                                  const float* tok_wts, uint32_t n_real,
                                  float* __restrict routed_sum_out) {
  const size_t core_stride = static_cast<size_t>(m_strips) * 8U * 256U;
  for (uint32_t row = 0; row < 4U; ++row) {
    for (uint32_t ms = 0; ms < m_strips; ++ms) {
      const uint32_t t_base = (row * m_strips + ms) * 16U;
      if (t_base >= n_real) break;
      const uint32_t r16_lim = std::min<uint32_t>(16U, n_real - t_base);
      for (uint32_t col = 0; col < 6U; ++col) {
        const float* ms_ptr =
            c_raw + (row * 8U + col) * core_stride + ms * (8U * 256U);
        for (uint32_t st = 0; st < 8U; ++st) {
          const float* tile = ms_ptr + st * 256U;
          const uint32_t n_base = (col * 8U + st) * 16U;
          for (uint32_t rh = 0; rh < 2U; ++rh) {
            const uint32_t r16_0 = rh * 8U;
            if (r16_0 >= r16_lim) break;
            const uint32_t r8_lim = std::min<uint32_t>(8U, r16_lim - r16_0);
            for (uint32_t ch = 0; ch < 2U; ++ch) {
              const float* t88 = tile + (rh * 2U + ch) * 64U;
              const uint32_t d_off = n_base + ch * 8U;
              for (uint32_t r8 = 0; r8 < r8_lim; ++r8) {
                const uint32_t bi = t_base + r16_0 + r8;
                const float wt = tok_wts[bi];
                float* dst =
                    routed_sum_out + static_cast<size_t>(tok_ids[bi]) * 768U +
                    d_off;
                const float* s8 = t88 + r8 * 8U;
#if defined(__AVX2__)
                __m256 vw = _mm256_set1_ps(wt);
                __m256 vs = _mm256_loadu_ps(s8);
                __m256 vd = _mm256_loadu_ps(dst);
                _mm256_storeu_ps(dst, _mm256_fmadd_ps(vw, vs, vd));
#else
                for (uint32_t i = 0; i < 8U; ++i) dst[i] += wt * s8[i];
#endif
              }
            }
          }
        }
      }
    }
  }
}

// Zero-copy M=64 (m_strips=1) or M=256 (m_strips=4) H gather -> bfp16ebs8 A packer!
inline void PackDenseMx768Gather(const float* __restrict h_lat_f32,
                                 const MoeTokRef* __restrict refs,
                                 uint32_t m_strips, uint32_t n_real,
                                 uint8_t* __restrict out) {
  constexpr size_t K = 768U;
  constexpr size_t ks = 32U;
  for (uint32_t row = 0; row < 4U; ++row) {
    for (uint32_t kb = 0; kb < 3U; ++kb) {
      for (uint32_t ms = 0; ms < m_strips; ++ms) {
        const uint32_t r_base = (row * m_strips + ms) * 16U;
        uint8_t* dst_ms =
            out + ((static_cast<size_t>(row) * 3U + kb) * m_strips + ms) * ks *
                      144U;
        if (r_base >= n_real) {
          std::memset(dst_ms, 0, ks * 144U);
          continue;
        }
        const uint32_t r_lim = std::min<uint32_t>(16U, n_real - r_base);
        const float* row_ptrs[16];
        for (uint32_t r16 = 0; r16 < r_lim; ++r16) {
          row_ptrs[r16] =
              h_lat_f32 + static_cast<size_t>(refs[r_base + r16].tok) * K;
        }
        for (size_t s = 0; s < ks; ++s) {
          const size_t k_base = static_cast<size_t>(kb) * 256U + s * 8U;
          uint8_t* dst_s = dst_ms + s * 144U;
          uint32_t r16 = 0;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
          for (; r16 + 1U < r_lim; r16 += 2U) {
            QuantBfp16Ebs8Pair(
                _mm256_loadu_ps(row_ptrs[r16] + k_base),
                _mm256_loadu_ps(row_ptrs[r16 + 1U] + k_base),
                dst_s + r16 * 9U, dst_s + (r16 + 1U) * 9U);
          }
#endif
          for (; r16 < r_lim; ++r16) {
            QuantBfp16Ebs8(row_ptrs[r16] + k_base, dst_s + r16 * 9U);
          }
          if (r_lim < 16U) {
            std::memset(dst_s + r_lim * 9U, 0, (16U - r_lim) * 9U);
          }
        }
      }
    }
  }
}

// Column-slice (128-dim) scatter-add for race-free 6-thread parallel drain!
inline void ScatterAddW2DenseOutCol(const float* __restrict c_raw,
                                    uint32_t m_strips, uint32_t col,
                                    const MoeTokRef* __restrict refs,
                                    uint32_t n_real,
                                    float* __restrict routed_sum_out) {
  const size_t core_stride = static_cast<size_t>(m_strips) * 8U * 256U;
  for (uint32_t row = 0; row < 4U; ++row) {
    for (uint32_t ms = 0; ms < m_strips; ++ms) {
      const uint32_t t_base = (row * m_strips + ms) * 16U;
      if (t_base >= n_real) break;
      const uint32_t r16_lim = std::min<uint32_t>(16U, n_real - t_base);
      const float* ms_ptr =
          c_raw + (row * 8U + col) * core_stride + ms * (8U * 256U);
      for (uint32_t st = 0; st < 8U; ++st) {
        const float* tile = ms_ptr + st * 256U;
        const uint32_t n_base = (col * 8U + st) * 16U;
        for (uint32_t rh = 0; rh < 2U; ++rh) {
          const uint32_t r16_0 = rh * 8U;
          if (r16_0 >= r16_lim) break;
          const uint32_t r8_lim = std::min<uint32_t>(8U, r16_lim - r16_0);
#if defined(__AVX512F__) && defined(__AVX512DQ__)
          {
            const float* t0 = tile + (rh * 2U + 0U) * 64U;
            const float* t1 = tile + (rh * 2U + 1U) * 64U;
            for (uint32_t r8 = 0; r8 < r8_lim; ++r8) {
              const uint32_t bi = t_base + r16_0 + r8;
              const float wt = refs[bi].weight;
              float* dst =
                  routed_sum_out + static_cast<size_t>(refs[bi].tok) * 768U +
                  n_base;
              const __m256 s0 = _mm256_loadu_ps(t0 + r8 * 8U);
              const __m256 s1 = _mm256_loadu_ps(t1 + r8 * 8U);
              const __m512 vs =
                  _mm512_insertf32x8(_mm512_castps256_ps512(s0), s1, 1);
              const __m512 vd = _mm512_loadu_ps(dst);
              _mm512_storeu_ps(
                  dst, _mm512_fmadd_ps(_mm512_set1_ps(wt), vs, vd));
            }
          }
#else
          for (uint32_t ch = 0; ch < 2U; ++ch) {
            const float* t88 = tile + (rh * 2U + ch) * 64U;
            const uint32_t d_off = n_base + ch * 8U;
            for (uint32_t r8 = 0; r8 < r8_lim; ++r8) {
              const uint32_t bi = t_base + r16_0 + r8;
              const float wt = refs[bi].weight;
              float* dst =
                  routed_sum_out + static_cast<size_t>(refs[bi].tok) * 768U +
                  d_off;
              const float* s8 = t88 + r8 * 8U;
#if defined(__AVX2__)
              __m256 vw = _mm256_set1_ps(wt);
              __m256 vs = _mm256_loadu_ps(s8);
              __m256 vd = _mm256_loadu_ps(dst);
              _mm256_storeu_ps(dst, _mm256_fmadd_ps(vw, vs, vd));
#else
              for (uint32_t i = 0; i < 8U; ++i) dst[i] += wt * s8[i];
#endif
            }
          }
#endif
        }
      }
    }
  }
}

// Generalized M=64 (m_strips=1) or M=256 (m_strips=4) H[M, 768] -> bfp16ebs8 A packer!
inline void PackDenseMx768(const float* __restrict A, uint32_t m_strips,
                           uint32_t n_real, uint8_t* __restrict out) {
  constexpr size_t K = 768U;
  constexpr size_t ks = 32U;
  for (uint32_t row = 0; row < 4U; ++row) {
    for (uint32_t kb = 0; kb < 3U; ++kb) {
      for (uint32_t ms = 0; ms < m_strips; ++ms) {
        const uint32_t r_base = (row * m_strips + ms) * 16U;
        uint8_t* dst_ms =
            out + ((static_cast<size_t>(row) * 3U + kb) * m_strips + ms) * ks *
                      144U;
        if (r_base >= n_real) {
          std::memset(dst_ms, 0, ks * 144U);
          continue;
        }
        const uint32_t r_lim = std::min<uint32_t>(16U, n_real - r_base);
        for (size_t s = 0; s < ks; ++s) {
          const size_t k_base = static_cast<size_t>(kb) * 256U + s * 8U;
          uint8_t* dst_s = dst_ms + s * 144U;
          for (uint32_t r16 = 0; r16 < r_lim; ++r16) {
            QuantBfp16Ebs8(A + (r_base + r16) * K + k_base, dst_s + r16 * 9U);
          }
          if (r_lim < 16U) {
            std::memset(dst_s + r_lim * 9U, 0, (16U - r_lim) * 9U);
          }
        }
      }
    }
  }
}

// #1078 0-ERT VShare Dense A packer (m_blk=2, M_tile=128):
// [4_row, n_mo, n_k, 2_mblk, ks, 16_r, 9 B]
void Pack4kDenseAFromF32Mt(WorkerPool* pool, const float* __restrict X,
                           uint32_t M, uint32_t K, uint32_t m0,
                           uint32_t m_chunk, uint32_t k0, uint32_t k_chunk,
                           uint32_t k_blk, uint8_t* __restrict out_u8) {
  const size_t n_mo = m_chunk / 128U;
  const size_t n_k = k_chunk / k_blk;
  const size_t ks = k_blk / 8U;
  const size_t pkt_bytes = 2U * ks * 144U;
  const size_t n_tasks = 4U * n_mo * n_k;
  pool->ParallelFor(n_tasks, [&](size_t t) {
    const size_t row = t / (n_mo * n_k);
    const size_t rem = t % (n_mo * n_k);
    const size_t mo = rem / n_k;
    const size_t ki = rem % n_k;
    uint8_t* dst_pkt = out_u8 + t * pkt_bytes;
    for (size_t mb = 0; mb < 2U; ++mb) {
      const size_t r_base =
          static_cast<size_t>(m0) + mo * 128U + row * 32U + mb * 16U;
      for (size_t s = 0; s < ks; ++s) {
        const size_t k_base = static_cast<size_t>(k0) + ki * k_blk + s * 8U;
        uint8_t* dst_s = dst_pkt + (mb * ks + s) * 144U;
        for (size_t r16 = 0; r16 < 16U; ++r16) {
          const size_t r = r_base + r16;
          if (r >= M || k_base >= K) {
            std::memset(dst_s + r16 * 9U, 0, 9);
          } else if (k_base + 8U <= K) {
            QuantBfp16Ebs8(X + r * K + k_base, dst_s + r16 * 9U);
          } else {
            float tmp[8] = {};
            std::memcpy(tmp, X + r * K + k_base, (K - k_base) * sizeof(float));
            QuantBfp16Ebs8(tmp, dst_s + r16 * 9U);
          }
        }
      }
    }
  });
}

// #1078 0-ERT VShare Dense B packer -> even/odd halves (B_ev, B_od):
// [8_col, n_k, half_strips, ks, 16_r, 9 B] each
void Pack4kDenseBFromBf16Mt(WorkerPool* pool, const uint16_t* __restrict W_bf16,
                            uint32_t N_tot, uint32_t K, uint32_t n0_row,
                            uint32_t n_tile, uint32_t k0, uint32_t k_chunk,
                            uint32_t k_blk, uint8_t* __restrict b_ev,
                            uint8_t* __restrict b_od) {
  const size_t half_strips = n_tile / 256U;
  const size_t n_k = k_chunk / k_blk;
  const size_t ks = k_blk / 8U;
  const size_t n_tasks = 8U * n_k;
  pool->ParallelFor(n_tasks, [&](size_t t) {
    const size_t col = t / n_k;
    const size_t ki = t % n_k;
    for (size_t eo = 0; eo < 2U; ++eo) {
      uint8_t* dst_blk =
          (eo ? b_od : b_ev) + t * (half_strips * ks * 144U);
      const size_t col_eo_base = static_cast<size_t>(n0_row) +
                                 (col * 2U + eo) * half_strips * 16U;
      for (size_t hs = 0; hs < half_strips; ++hs) {
        const size_t r_base = col_eo_base + hs * 16U;
        for (size_t s = 0; s < ks; ++s) {
          const size_t k_base = static_cast<size_t>(k0) + ki * k_blk + s * 8U;
          uint8_t* dst_s = dst_blk + (hs * ks + s) * 144U;
          for (size_t r16 = 0; r16 < 16U; ++r16) {
            const size_t r = r_base + r16;
            if (r >= N_tot || k_base >= K) {
              std::memset(dst_s + r16 * 9U, 0, 9);
            } else {
              const uint16_t* rp = W_bf16 + r * K + k_base;
              if (k_base + 8U <= K) {
#if defined(__AVX2__)
                __m128i h8 = _mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(rp));
                __m256 vf = _mm256_castsi256_ps(
                    _mm256_slli_epi32(_mm256_cvtepu16_epi32(h8), 16));
                QuantBfp16Ebs8Vec(vf, dst_s + r16 * 9U);
#else
                alignas(32) float vals[8];
                for (size_t i = 0; i < 8U; ++i) vals[i] = Bf16ToF32(rp[i]);
                QuantBfp16Ebs8(vals, dst_s + r16 * 9U);
#endif
              } else {
                alignas(32) float vals[8];
                const size_t avail = K - k_base;
                for (size_t i = 0; i < 8U; ++i) {
                  vals[i] = (i < avail) ? Bf16ToF32(rp[i]) : 0.0f;
                }
                QuantBfp16Ebs8(vals, dst_s + r16 * 9U);
              }
            }
          }
        }
      }
    }
  });
}

// #1078 0-ERT VShare Dense BF16 C unpacker (share_a=true, tile_transposed=false):
// Input c_u16: [8_col, 2_pair, n_mo, 2_eo, 2_mhalf, 2_mblk, half_strips, 2_rh, 2_ch, 8_r, 8_c]
void Unpack4kDenseCToF32Mt(WorkerPool* pool, const uint16_t* __restrict c_u16,
                           uint32_t M, uint32_t N_tot, uint32_t m0,
                           uint32_t m_chunk, uint32_t n0_row, uint32_t n_tile,
                           bool accumulate, float* __restrict Y_out) {
  const size_t n_mo = m_chunk / 128U;
  const size_t half_strips = n_tile / 256U;
  const size_t mo_elems = 2U * 2U * 2U * half_strips * 256U;
  const size_t n_tasks = 16U * n_mo;
  pool->ParallelFor(n_tasks, [&](size_t t) {
    const size_t col = t / (2U * n_mo);
    const size_t rem = t % (2U * n_mo);
    const size_t pair = rem / n_mo;
    const size_t mo = rem % n_mo;
    const uint16_t* p = c_u16 + t * mo_elems;
    for (size_t eo = 0; eo < 2U; ++eo) {
      const size_t n_eo_base = static_cast<size_t>(n0_row) +
                               (col * 2U + eo) * half_strips * 16U;
      for (size_t mhalf = 0; mhalf < 2U; ++mhalf) {
        const size_t m_row_base =
            static_cast<size_t>(m0) + mo * 128U + (pair * 2U + mhalf) * 32U;
        for (size_t mb = 0; mb < 2U; ++mb) {
          const size_t m_mb_base = m_row_base + mb * 16U;
          for (size_t hs = 0; hs < half_strips; ++hs) {
            const size_t n_hs_base = n_eo_base + hs * 16U;
            const uint16_t* tile = p;
            p += 256U;
            if (m_mb_base >= M || n_hs_base >= N_tot) continue;
            for (size_t rh = 0; rh < 2U; ++rh) {
              const uint16_t* t88_0 = tile + (rh * 2U + 0U) * 64U;
              const uint16_t* t88_1 = tile + (rh * 2U + 1U) * 64U;
              const size_t n_col0 = n_hs_base;
              const size_t n_col1 = n_hs_base + 8U;
              const bool full16 = (n_col0 + 16U <= N_tot);
              const bool use_nt =
                  !accumulate &&
                  (static_cast<size_t>(M) * N_tot >= 524288U);
              if (full16) {
                for (size_t r8 = 0; r8 < 8U; ++r8) {
                  const size_t m_idx = m_mb_base + rh * 8U + r8;
                  if (m_idx >= M) break;
                  float* dst = Y_out + m_idx * N_tot + n_col0;
                  const uint16_t* s0 = t88_0 + r8 * 8U;
                  const uint16_t* s1 = t88_1 + r8 * 8U;
#if defined(__AVX2__)
                  __m256 vf0 = _mm256_castsi256_ps(_mm256_slli_epi32(
                      _mm256_cvtepu16_epi32(
                          _mm_loadu_si128(reinterpret_cast<const __m128i*>(s0))),
                      16));
                  __m256 vf1 = _mm256_castsi256_ps(_mm256_slli_epi32(
                      _mm256_cvtepu16_epi32(
                          _mm_loadu_si128(reinterpret_cast<const __m128i*>(s1))),
                      16));
                  if (accumulate) {
                    _mm256_storeu_ps(dst, _mm256_add_ps(_mm256_loadu_ps(dst), vf0));
                    _mm256_storeu_ps(dst + 8, _mm256_add_ps(_mm256_loadu_ps(dst + 8), vf1));
                  } else if (use_nt && (reinterpret_cast<uintptr_t>(dst) & 31U) == 0U) {
                    // Full 64-byte cache-line NT store -> 100% write-combining fill, zero RFO!
                    _mm256_stream_ps(dst, vf0);
                    _mm256_stream_ps(dst + 8, vf1);
                  } else {
                    _mm256_storeu_ps(dst, vf0);
                    _mm256_storeu_ps(dst + 8, vf1);
                  }
#else
                  if (!accumulate) {
                    for (size_t ci = 0; ci < 8U; ++ci) dst[ci] = Bf16ToF32(s0[ci]);
                    for (size_t ci = 0; ci < 8U; ++ci) dst[8U + ci] = Bf16ToF32(s1[ci]);
                  } else {
                    for (size_t ci = 0; ci < 8U; ++ci) dst[ci] += Bf16ToF32(s0[ci]);
                    for (size_t ci = 0; ci < 8U; ++ci) dst[8U + ci] += Bf16ToF32(s1[ci]);
                  }
#endif
                }
              } else {
                for (size_t ch = 0; ch < 2U; ++ch) {
                  const uint16_t* t88 = ch ? t88_1 : t88_0;
                  const size_t n_col = ch ? n_col1 : n_col0;
                  if (n_col >= N_tot) continue;
                  const size_t c_len = std::min<size_t>(8U, N_tot - n_col);
                  for (size_t r8 = 0; r8 < 8U; ++r8) {
                    const size_t m_idx = m_mb_base + rh * 8U + r8;
                    if (m_idx >= M) break;
                    float* dst = Y_out + m_idx * N_tot + n_col;
                    const uint16_t* s8 = t88 + r8 * 8U;
                    if (!accumulate) {
                      for (size_t ci = 0; ci < c_len; ++ci)
                        dst[ci] = Bf16ToF32(s8[ci]);
                    } else {
                      for (size_t ci = 0; ci < c_len; ++ci)
                        dst[ci] += Bf16ToF32(s8[ci]);
                    }
                  }
                }
              }
            }
          }
        }
      }
    }
#if defined(__AVX2__)
    if (!accumulate && static_cast<size_t>(M) * N_tot >= 524288U) {
      _mm_sfence();
    }
#endif
  });
}

// Fused W1 output (c_raw from nc16_gemm_ws_m64_nt1024_k768_nb4_kb256)
//   -> exact NemoChonk clamped_relu2(z, clamp) = bf16(clamp*tanh(max(z,0)/clamp))^2
//   -> direct AIE2P bfp16ebs8 pack into W2 input A [4_row, 16_kb, 32_s, 16_r, 9_B]!
// Zero intermediate [64, 4096] buffer; skips padded rows >= n_real!
inline void FusedW1OutRelu2ToW2In(const float* __restrict c_raw,
                                  uint32_t n_real, float clamp_val,
                                  uint8_t* __restrict w2_a_out) {
  g_relu2_lut.Ensure(clamp_val);
  const float* __restrict lut = g_relu2_lut.tbl;
  // c_raw: [4_nb, 1_mo, 4_row, 8_col, 1_ms, 8_st, 2_rh, 2_ch, 8_r8, 8_c8]
  for (uint32_t row = 0; row < 4U; ++row) {
    const uint32_t tok_row_base = row * 16U;
    if (tok_row_base >= n_real) {
      std::memset(w2_a_out + static_cast<size_t>(row) * 16U * 32U * 144U, 0,
                  16U * 32U * 144U);
      continue;
    }
    const uint32_t r16_lim = std::min<uint32_t>(16U, n_real - tok_row_base);
    for (uint32_t nb = 0; nb < 4U; ++nb) {
      for (uint32_t col = 0; col < 8U; ++col) {
        const float* core = c_raw + ((nb * 32U + row * 8U + col) * 2048U);
        for (uint32_t st = 0; st < 8U; ++st) {
          const float* tile = core + st * 256U;
          const uint32_t k_base16 = nb * 1024U + (col * 8U + st) * 16U;
          for (uint32_t ch = 0; ch < 2U; ++ch) {
            const uint32_t k_col = k_base16 + ch * 8U;
            const uint32_t kb = k_col >> 8;
            const uint32_t s = (k_col & 255U) >> 3;
            uint8_t* dst_s =
                w2_a_out + ((row * 16U + kb) * 32U + s) * 144U;
            for (uint32_t rh = 0; rh < 2U; ++rh) {
              const float* t88 = tile + (rh * 2U + ch) * 64U;
              const uint32_t r16_0 = rh * 8U;
              for (uint32_t r8 = 0; r8 < 8U; ++r8) {
                const uint32_t r16 = r16_0 + r8;
                uint8_t* dst9 = dst_s + r16 * 9U;
                if (r16 >= r16_lim) {
                  std::memset(dst9, 0, 9);
                  continue;
                }
                const float* s8 = t88 + r8 * 8U;
#if defined(__AVX2__)
                const __m256 vf = _mm256_loadu_ps(s8);
                const int pos_mask = _mm256_movemask_ps(
                    _mm256_cmp_ps(vf, _mm256_setzero_ps(), _CMP_GT_OQ));
                if (pos_mask == 0) {
                  std::memset(dst9, 0, 9);
                  continue;
                }
                uint32_t u8[8];
                std::memcpy(u8, s8, 32);
                alignas(32) float a8[8];
                for (int i = 0; i < 8; ++i) {
                  if (pos_mask & (1 << i)) {
                    const uint32_t u = u8[i];
                    const uint32_t h =
                        ((u + 0x7FFFU + ((u >> 16) & 1U)) >> 16) & 0x7FFFU;
                    a8[i] = lut[h];
                  } else {
                    a8[i] = 0.0f;
                  }
                }
                QuantBfp16Ebs8(a8, dst9);
#else
                uint32_t u8[8];
                std::memcpy(u8, s8, 32);
                uint32_t pos_mask = 0;
                for (int i = 0; i < 8; ++i) {
                  if ((u8[i] & 0x80000000U) == 0U && u8[i] != 0U) {
                    pos_mask |= (1U << i);
                  }
                }
                if (pos_mask == 0U) {
                  std::memset(dst9, 0, 9);
                  continue;
                }
                alignas(32) float a8[8];
                for (int i = 0; i < 8; ++i) {
                  if (pos_mask & (1U << i)) {
                    const uint32_t u = u8[i];
                    const uint32_t h =
                        ((u + 0x7FFFU + ((u >> 16) & 1U)) >> 16) & 0x7FFFU;
                    a8[i] = lut[h];
                  } else {
                    a8[i] = 0.0f;
                  }
                }
                QuantBfp16Ebs8(a8, dst9);
#endif
              }
            }
          }
        }
      }
    }
  }
}

// Direct weighted FP32 scatter-add from W2 dense GEMM output c_raw
// (nc16_gemm_ws_m64_nt1024_k4096_nb1_kb256: [4_row, 8_col, 8_st, 2_rh, 2_ch, 8_r8, 8_c8])
// reading cols 0..5 (768 dims) straight into routed_sum_out!
inline void ScatterAddW2DenseOut(const float* __restrict c_raw,
                                 const uint32_t* tok_ids,
                                 const float* tok_wts, uint32_t n_real,
                                 float* __restrict routed_sum_out) {
  for (uint32_t row = 0; row < 4U; ++row) {
    const uint32_t t_base = row * 16U;
    if (t_base >= n_real) break;
    const uint32_t r16_lim = std::min<uint32_t>(16U, n_real - t_base);
    for (uint32_t col = 0; col < 6U; ++col) {
      const float* core = c_raw + (row * 8U + col) * 2048U;
      for (uint32_t st = 0; st < 8U; ++st) {
        const float* tile = core + st * 256U;
        const uint32_t n_base = (col * 8U + st) * 16U;
        for (uint32_t rh = 0; rh < 2U; ++rh) {
          const uint32_t r16_0 = rh * 8U;
          if (r16_0 >= r16_lim) break;
          const uint32_t r8_lim = std::min<uint32_t>(8U, r16_lim - r16_0);
          for (uint32_t ch = 0; ch < 2U; ++ch) {
            const float* t88 = tile + (rh * 2U + ch) * 64U;
            const uint32_t d_off = n_base + ch * 8U;
            for (uint32_t r8 = 0; r8 < r8_lim; ++r8) {
              const uint32_t bi = t_base + r16_0 + r8;
              const float wt = tok_wts[bi];
              float* dst =
                  routed_sum_out + static_cast<size_t>(tok_ids[bi]) * 768U +
                  d_off;
              const float* s8 = t88 + r8 * 8U;
              for (uint32_t i = 0; i < 8U; ++i) dst[i] += wt * s8[i];
            }
          }
        }
      }
    }
  }
}

// Multi-threaded AIE2P large-M A packer directly from unpadded FP32 X[M, K].
void PackLargeMAFromF32Mt(WorkerPool* pool, const float* __restrict X,
                          uint32_t M, uint32_t K, uint32_t m0, uint32_t m_chunk,
                          uint32_t k0, uint32_t k_chunk, uint32_t k_blk,
                          uint8_t* __restrict out_u8) {
  const size_t m_strips =
      (m_chunk % 256U == 0U) ? 4U : ((m_chunk % 128U == 0U) ? 2U : 1U);
  const size_t n_m_outer = m_chunk / (64U * m_strips);
  const size_t n_k = k_chunk / k_blk;
  const size_t ks = k_blk / 8U;
  const size_t strip_bytes = ks * 144U;
  const size_t a_pkt_bytes = m_strips * strip_bytes;
  const size_t n_tasks = 4U * n_m_outer * n_k;

  pool->ParallelFor(n_tasks, [&](size_t t) {
    const size_t row = t / (n_m_outer * n_k);
    const size_t rem = t % (n_m_outer * n_k);
    const size_t mo = rem / n_k;
    const size_t kb = rem % n_k;
    uint8_t* dst_pkt = out_u8 + t * a_pkt_bytes;
    for (size_t ms = 0; ms < m_strips; ++ms) {
      const size_t r_base =
          static_cast<size_t>(m0) + ((mo * 4U + row) * m_strips + ms) * 16U;
      for (size_t s = 0; s < ks; ++s) {
        const size_t k_base = static_cast<size_t>(k0) + kb * k_blk + s * 8U;
        uint8_t* dst_s = dst_pkt + (ms * ks + s) * 144U;
        for (size_t r16 = 0; r16 < 16U; ++r16) {
          const size_t r = r_base + r16;
          if (r >= M || k_base >= K) {
            std::memset(dst_s + r16 * 9U, 0, 9);
          } else if (k_base + 8U <= K) {
            QuantBfp16Ebs8(X + r * K + k_base, dst_s + r16 * 9U);
          } else {
            float tmp[8] = {};
            const size_t avail = K - k_base;
            std::memcpy(tmp, X + r * K + k_base, avail * sizeof(float));
            QuantBfp16Ebs8(tmp, dst_s + r16 * 9U);
          }
        }
      }
    }
  });
}

// Multi-threaded AIE2P large-M B packer directly from unpadded BF16 W[N_tot, K]
// into [8_col, nb, n_k, n_strips, ks, 16_r, 9_B] (0 intermediate FP32 array!).
void PackLargeMBFromBf16Mt(WorkerPool* pool, const uint16_t* __restrict W_bf16,
                           uint32_t N_tot, uint32_t K, uint32_t ni0,
                           uint32_t nb, uint32_t n_tile, uint32_t k0,
                           uint32_t k_chunk, uint32_t k_blk,
                           uint8_t* __restrict out_u8) {
  const size_t n_strips = n_tile / 128U;
  const size_t n_k = k_chunk / k_blk;
  const size_t ks = k_blk / 8U;
  const size_t strip_bytes = ks * 144U;
  const size_t n_tasks = 8U * nb * n_k;

  pool->ParallelFor(n_tasks, [&](size_t t) {
    const size_t col = t / (nb * n_k);
    const size_t rem = t % (nb * n_k);
    const size_t nb_i = rem / n_k;
    const size_t kb = rem % n_k;
    uint8_t* dst_blk = out_u8 + t * (n_strips * strip_bytes);
    const size_t tile_row_base =
        static_cast<size_t>(ni0 + nb_i) * n_tile + col * n_strips * 16U;
    for (size_t st = 0; st < n_strips; ++st) {
      const size_t r_base = tile_row_base + st * 16U;
      for (size_t s = 0; s < ks; ++s) {
        const size_t k_base = static_cast<size_t>(k0) + kb * k_blk + s * 8U;
        uint8_t* dst_s = dst_blk + (st * ks + s) * 144U;
        for (size_t r16 = 0; r16 < 16U; ++r16) {
          const size_t r = r_base + r16;
          if (r >= N_tot || k_base >= K) {
            std::memset(dst_s + r16 * 9U, 0, 9);
          } else {
            alignas(32) float vals[8];
            const uint16_t* row_p = W_bf16 + r * K + k_base;
            if (k_base + 8U <= K) {
#if defined(__AVX2__)
              __m128i h8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row_p));
              __m256i f8 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(h8), 16);
              _mm256_store_ps(vals, _mm256_castsi256_ps(f8));
#else
              for (int i = 0; i < 8; ++i) vals[i] = Bf16ToF32(row_p[i]);
#endif
            } else {
              const size_t avail = K - k_base;
              for (size_t i = 0; i < avail; ++i) vals[i] = Bf16ToF32(row_p[i]);
              for (size_t i = avail; i < 8U; ++i) vals[i] = 0.0f;
            }
            QuantBfp16Ebs8(vals, dst_s + r16 * 9U);
          }
        }
      }
    }
  });
}

// Multi-threaded AIE2P large-M C unpacker directly into unpadded Y_out[M, N_tot].
void UnpackLargeMCToF32Mt(WorkerPool* pool, const float* __restrict c_raw,
                          uint32_t M, uint32_t N_tot, uint32_t m0,
                          uint32_t m_chunk, uint32_t ni0, uint32_t nb,
                          uint32_t n_tile, bool accumulate,
                          float* __restrict Y_out) {
  const size_t m_strips =
      (m_chunk % 256U == 0U) ? 4U : ((m_chunk % 128U == 0U) ? 2U : 1U);
  const size_t n_m_outer = m_chunk / (64U * m_strips);
  const size_t n_strips = n_tile / 128U;
  const size_t core_floats = m_strips * n_strips * 256U;
  const size_t n_cores = static_cast<size_t>(nb) * n_m_outer * 32U;

  pool->ParallelFor(n_cores, [&](size_t idx) {
    const size_t nb_i = idx / (n_m_outer * 32U);
    const size_t r1 = idx % (n_m_outer * 32U);
    const size_t mo = r1 / 32U;
    const size_t rc = r1 % 32U;
    const size_t row = rc / 8U;
    const size_t col = rc % 8U;
    const float* src = c_raw + idx * core_floats;
    for (size_t ms = 0; ms < m_strips; ++ms) {
      const size_t m_base =
          static_cast<size_t>(m0) + ((mo * 4U + row) * m_strips + ms) * 16U;
      if (m_base >= M) continue;
      for (size_t st = 0; st < n_strips; ++st) {
        const size_t n_base = static_cast<size_t>(ni0 + nb_i) * n_tile +
                              (col * n_strips + st) * 16U;
        if (n_base >= N_tot) continue;
        const float* tile = src + (ms * n_strips + st) * 256U;
        for (size_t rh = 0; rh < 2U; ++rh) {
          for (size_t ch = 0; ch < 2U; ++ch) {
            const size_t c_col = n_base + ch * 8U;
            if (c_col >= N_tot) continue;
            const size_t c_len = std::min<size_t>(8U, N_tot - c_col);
            const float* t88 = tile + (rh * 2U + ch) * 64U;
            for (size_t r8 = 0; r8 < 8U; ++r8) {
              const size_t m_idx = m_base + rh * 8U + r8;
              if (m_idx >= M) break;
              float* dst = Y_out + m_idx * N_tot + c_col;
              const float* s8 = t88 + r8 * 8U;
              if (!accumulate) {
                std::memcpy(dst, s8, c_len * sizeof(float));
              } else {
                for (size_t ci = 0; ci < c_len; ++ci) dst[ci] += s8[ci];
              }
            }
          }
        }
      }
    }
  });
}

// Fast C++ PackDense64x768 (matches npu_repack_mt.cc:nc16_pack_dense_64xk_f32_mt)
inline void PackDense64x768(const float* __restrict A, uint8_t* __restrict out) {
  constexpr size_t K = 768U;
  constexpr size_t ks = 96U;
  for (size_t mg = 0; mg < 4U; ++mg) {
    uint8_t* dst_mg = out + mg * ks * 144U;
    for (size_t s = 0; s < ks; ++s) {
      uint8_t* dst_s = dst_mg + s * 144U;
      for (size_t r16 = 0; r16 < 16U; ++r16) {
        QuantBfp16Ebs8(A + (mg * 16U + r16) * K + s * 8U, dst_s + r16 * 9U);
      }
    }
  }
}

// Fast C++ SplitQex12 (matches gen_npu_prefill_bridge.py:split_qex12_buffer)
inline bool SplitQex12Buffer(const uint8_t* __restrict qex12,
                             uint8_t* __restrict qex1,
                             uint8_t* __restrict qex2) {
  bool has_overflow = false;
  for (size_t idx = 0; idx < 32U; ++idx) {  // 4_mg * 8_col
    const uint8_t* src0 = qex12 + (idx * 2U + 0U) * 5632U;
    const uint8_t* src1 = qex12 + (idx * 2U + 1U) * 5632U;
    std::memcpy(qex1 + idx * 5632U, src0, 5632U);
    std::memcpy(qex2 + idx * 5632U, src1, 5632U);
    if (!has_overflow) {
      for (size_t off = 2U; off < 5632U; off += 11U) {
        if (src1[off] != 0U) {
          has_overflow = true;
          break;
        }
      }
    }
  }
  return has_overflow;
}

// ===========================================================================
// #1094 real-slab NPU decode packers + live parity test helpers
// ===========================================================================
inline void GatherV7W1LaneBytes(const uint32_t* s_u32, size_t w_u32_base,
                                uint32_t n_full, uint32_t rem_u32,
                                uint32_t has_odd, uint32_t lane,
                                uint8_t* dst, size_t max_bytes) {
  size_t o = 0;
  for (uint32_t r = 0; r < n_full && o + 16 <= max_bytes; ++r) {
    std::memcpy(dst + o, s_u32 + w_u32_base + static_cast<size_t>(r) * 128U +
                               static_cast<size_t>(lane) * 4U, 16);
    o += 16;
  }
  for (uint32_t t = 0; t < rem_u32 && o + 4 <= max_bytes; ++t) {
    const uint32_t w =
        s_u32[w_u32_base + static_cast<size_t>(n_full) * 128U +
              static_cast<size_t>(t) * 32U + lane];
    std::memcpy(dst + o, &w, 4);
    o += 4;
  }
  if (has_odd && o + 2 <= max_bytes) {
    const uint32_t wd =
        s_u32[w_u32_base + static_cast<size_t>(n_full) * 128U +
              static_cast<size_t>(rem_u32) * 32U + (lane >> 1)];
    const uint16_t w16 =
        static_cast<uint16_t>((wd >> ((lane & 1U) * 16U)) & 0xFFFFU);
    std::memcpy(dst + o, &w16, 2);
  }
}

struct V7ExpertMeta {
  nc16_expert_slab_hdr_t hdr{};
  nc16_v6_w2_hdr_t w2h{};
  uint32_t n_alive = 0;
  uint64_t slab_align = 512;
  uint64_t w1_ext = 0;
  const uint8_t* w2_base = nullptr;
  alignas(64) uint8_t w1_sc_coal[64U * 24U * 64U];
  alignas(64) uint8_t w2_scales[768U * 128U];
};

int DecodeV7ExpertScales(V7RepackContext* ctx, const uint8_t* slab_ptr,
                         size_t slab_bytes, V7ExpertMeta* m) {
  if (slab_bytes < sizeof(nc16_expert_slab_hdr_t)) return -40;
  std::memcpy(&m->hdr, slab_ptr, sizeof(m->hdr));
  if (m->hdr.magic != NC16_SLAB_MAGIC) return -41;
  if ((m->hdr.flags & NC16_SLAB_FLAG_V6_HUF_PAIR_W1) == 0 ||
      (m->hdr.flags & NC16_SLAB_FLAG_V6_HUF_PAIR_W2Z) == 0 ||
      (m->hdr.flags & NC16_SLAB_FLAG_V6_SPLIT_W1W2) == 0) {
    return -42;
  }
  m->n_alive = m->hdr.n_alive;
  if (m->n_alive == 0 || m->n_alive > 4096U) return -43;
  m->slab_align = (m->hdr.flags & NC16_SLAB_FLAG_V7_ALIGN512) ? 512ULL : 4096ULL;
  m->w1_ext = AlignUp(m->hdr.payload_bytes, m->slab_align);
  if (m->w1_ext + sizeof(nc16_v6_w2_hdr_t) > slab_bytes) return -44;
  std::memcpy(&m->w2h, slab_ptr + m->w1_ext, sizeof(m->w2h));
  if (m->w2h.magic != NC16_V6_W2_MAGIC) return -45;
  m->w2_base = slab_ptr + m->w1_ext;

  auto it_w1_sc0 = ctx->e8m0_tbls.find(m->hdr.tbl_w1_scale);
  auto it_w1_sc1 = ctx->e8m0_tbls.find(m->hdr.tbl_w1_scale_ctx1);
  auto it_w2_sc = ctx->e8m0_tbls.find(m->hdr.tbl_w2_scale);
  const uint32_t n_grp = (m->n_alive + 63U) / 64U;
  if (m->hdr.flags & NC16_SLAB_FLAG_V6_SCALES_TANS) {
    if (it_w1_sc0 == ctx->e8m0_tbls.end() ||
        it_w1_sc1 == ctx->e8m0_tbls.end()) {
      return -47;
    }
    const uint8_t* w1sc = slab_ptr + m->hdr.w1_scales_off;
    int rc = tans_v5_decode_scales_w64(
        it_w1_sc0->second.get(), it_w1_sc1->second.get(), n_grp * 24U, 24U,
        static_cast<uint8_t>(m->hdr.w1_base_e8m0), w1sc,
        reinterpret_cast<const uint16_t*>(w1sc + 64U),
        (m->hdr.w1_scales_len - 64U) / 2U, m->w1_sc_coal);
    if (rc != 0) return -48;
  } else {
    const uint8_t* sorted = slab_ptr + m->hdr.w1_scales_off;
    const uint8_t pad_val = static_cast<uint8_t>(m->hdr.w1_base_e8m0);
    for (uint32_t g = 0; g < n_grp; ++g) {
      for (uint32_t b = 0; b < 24U; ++b) {
        for (uint32_t l = 0; l < 64U; ++l) {
          const uint32_t r = g * 64U + l;
          m->w1_sc_coal[(g * 24U + b) * 64U + l] =
              (r < m->n_alive) ? sorted[r * 24U + b] : pad_val;
        }
      }
    }
  }
  if (m->w2h.scales_codec == 1U) {
    if (it_w2_sc == ctx->e8m0_tbls.end()) return -49;
    const uint8_t* w2sc = m->w2_base + m->w2h.scales_off;
    int rc = tans_v5_decode_scales_w64(
        it_w2_sc->second.get(), it_w2_sc->second.get(), 1536U, 0U, 255U, w2sc,
        reinterpret_cast<const uint16_t*>(w2sc + 64U),
        (m->w2h.scales_len - 64U) / 2U, m->w2_scales);
    if (rc != 0) return -50;
  } else {
    std::memcpy(m->w2_scales, m->w2_base + m->w2h.scales_off,
                sizeof(m->w2_scales));
  }
  return 0;
}

int PackW1NpuInputs(const V7ExpertMeta& m, const uint8_t* slab_ptr,
                    uint8_t* p0, uint8_t* p1) {
  constexpr uint64_t kPairInBytes = 2ULL * 8ULL * 10752ULL;  // 172,032
  constexpr uint64_t kInBytes = 8ULL * kPairInBytes;         // 1,376,256
  std::memset(p0, 0, kInBytes);
  std::memset(p1, 0, kInBytes);
  const uint8_t w1_base = static_cast<uint8_t>(m.hdr.w1_base_e8m0);
  const uint32_t n_waves = (m.n_alive + 31U) / 32U;
  const uint32_t* wave_off_u16 =
      reinterpret_cast<const uint32_t*>(slab_ptr + m.hdr.w1_grp_base_off);
  const uint32_t* w1_s_u32 =
      reinterpret_cast<const uint32_t*>(slab_ptr + m.hdr.w1_stream_off);
  const uint16_t* orig_col =
      reinterpret_cast<const uint16_t*>(slab_ptr + m.hdr.w1_orig_col_off);
  alignas(64) uint8_t row_stream[640];
  for (uint32_t w = 0; w < n_waves; ++w) {
    const size_t w_u32_base = static_cast<size_t>(wave_off_u16[w]) >> 1;
    const uint32_t ml_u16 = (wave_off_u16[w + 1] - wave_off_u16[w]) >> 5;
    const uint32_t n_full = ml_u16 >> 3;
    const uint32_t rem_u16 = ml_u16 & 7U;
    const uint32_t rem_u32 = rem_u16 >> 1;
    const uint32_t has_odd = rem_u16 & 1U;
    for (uint32_t lane = 0; lane < 32U; ++lane) {
      const uint32_t s = w * 32U + lane;
      if (s >= m.n_alive) break;
      const uint32_t oc = orig_col[s];
      if (oc >= 4096U) continue;
      const uint32_t col = (oc >> 7) & 7U;
      const uint32_t nb = oc >> 10;
      const uint32_t st = (oc >> 4) & 7U;
      const uint32_t r16 = oc & 15U;
      uint8_t* p = (nb < 2U) ? p0 : p1;
      uint8_t* strip_p =
          p + col * kPairInBytes + (2ULL * st + (nb & 1U)) * 10752ULL;
      std::memset(row_stream, 0, sizeof(row_stream));
      GatherV7W1LaneBytes(w1_s_u32, w_u32_base, n_full, rem_u32, has_odd, lane,
                          row_stream, sizeof(row_stream));
      std::memcpy(strip_p + 512U + r16 * 640U, row_stream, 640U);
      const uint32_t quad = r16 >> 2;
      const uint32_t k = r16 & 3U;
      uint8_t* hq = strip_p + quad * 128U;
      uint32_t ctx_word = 0;
      const uint64_t g64 = s >> 6;
      const uint64_t l64 = s & 63U;
      for (uint32_t b = 0; b < 24U; ++b) {
        const uint8_t sc = m.w1_sc_coal[(g64 * 24U + b) * 64U + l64];
        uint32_t sp2 = static_cast<uint32_t>(sc) + 2U;
        if (sp2 > 255U) sp2 = 255U;
        hq[(b >> 3) * 32U + (b & 7U) * 4U + k] = static_cast<uint8_t>(sp2);
        if (sc > w1_base) ctx_word |= (1U << b);
      }
      std::memcpy(hq + 96U + k * 4U, &ctx_word, 4);
    }
  }
  return 0;
}

int PackW2NpuInputs(const V7ExpertMeta& m, const uint8_t* slab_ptr,
                    uint8_t* p0, uint8_t* p1, uint32_t* out_dead_cols) {
  (void)slab_ptr;
  constexpr uint64_t kPairInBytes = 32ULL * 6144ULL;  // 196,608
  constexpr uint64_t kInBytes = 8ULL * kPairInBytes;  // 1,572,864
  std::memset(p0, 0, kInBytes);
  std::memset(p1, 0, kInBytes);
  const uint8_t* w2_base_ptr = m.w2_base;
  const uint32_t* grp64_off =
      reinterpret_cast<const uint32_t*>(w2_base_ptr + m.w2h.col_dir_off);
  const uint8_t* col_u16len = w2_base_ptr + m.w2h.col_dir_off + 256U;
  const uint8_t* w2_stream = w2_base_ptr + m.w2h.stream_off;
  const uint8_t w2_base = static_cast<uint8_t>(m.w2h.base_e8m0);
  std::vector<uint32_t> col_off_u16(4096U);
  uint32_t dead = 0;
  for (uint32_t g = 0; g < 64U; ++g) {
    uint32_t acc = grp64_off[g];
    for (uint32_t l = 0; l < 64U; ++l) {
      const uint32_t c = g * 64U + l;
      col_off_u16[c] = acc;
      if (col_u16len[c] == 0U) ++dead;
      acc += col_u16len[c];
    }
  }
  if (out_dead_cols) *out_dead_cols = dead;
  for (uint32_t t = 0; t < 512U; ++t) {
    const uint32_t col = t / 64U;
    const uint32_t rem = t % 64U;
    const uint32_t pair = rem / 32U;
    const uint32_t s8 = (rem % 32U) / 2U;
    const uint32_t eo = rem & 1U;
    uint8_t* p = (pair == 0U) ? p0 : p1;
    uint8_t* pkt = p + col * kPairInBytes + (2ULL * s8 + eo) * 6144ULL;
    const uint32_t sb = t >> 2;
    for (uint32_t r = 0; r < 768U; ++r) {
      const uint8_t sc = m.w2_scales[r * 128U + sb];
      uint32_t sp2 = static_cast<uint32_t>(sc) + 2U;
      if (sp2 > 255U) sp2 = 255U;
      pkt[r] = static_cast<uint8_t>(sp2);
    }
    uint32_t cwords[12] = {};
    for (uint32_t rp = 0; rp < 384U; ++rp) {
      const uint8_t sc0 = m.w2_scales[(2U * rp) * 128U + sb];
      if (sc0 > w2_base) cwords[rp >> 5] |= (1U << (rp & 31U));
    }
    std::memcpy(pkt + 768U, cwords, 48U);
    for (uint32_t j = 0; j < 8U; ++j) {
      const uint32_t c = t * 8U + j;
      const uint32_t clen_w = col_u16len[c];
      if (clen_w == 0U) continue;
      size_t nbytes = static_cast<size_t>(clen_w) * 2U;
      if (nbytes > 640U) nbytes = 640U;
      std::memcpy(pkt + 1024U + j * 640U,
                  w2_stream + static_cast<size_t>(col_off_u16[c]) * 2U,
                  nbytes);
    }
  }
  return 0;
}

int PackShk2NpuChunk(V7RepackContext* ctx, const nc16_tensor_desc_t& td,
                     const uint8_t* raw, uint32_t row_start, uint32_t n_rows,
                     uint8_t* p0, uint8_t* p1) {
  (void)ctx;
  (void)n_rows;
  const uint32_t N = td.shape[0];
  const uint32_t K = (td.ndim >= 2) ? td.shape[1] : 1U;
  if ((td.flags & (NC16_TD_FLAG_V7_SHK2_B128 | NC16_TD_FLAG_V7_SM6_B128)) !=
      (NC16_TD_FLAG_V7_SHK2_B128 | NC16_TD_FLAG_V7_SM6_B128)) {
    return -60;
  }
  if (K > 3072U) return -61;  // sm6 2368 B row area caps K at 3072
  const uint32_t k16 = K >> 4;
  const uint32_t n_k64 = K >> 6;
  const uint32_t shift_mode = td.flags & NC16_BFK2_SHIFT_MASK;
  const uint32_t n_waves = (N + 31U) / 32U;
  const size_t ist_len = static_cast<size_t>(N) * 6U;
  const size_t orow_off = AlignUp(ist_len, NC16_STREAM_ALIGN);
  const size_t woff_off =
      orow_off + AlignUp(static_cast<size_t>(N) * 4U, NC16_STREAM_ALIGN);
  const size_t base_off =
      woff_off + AlignUp(static_cast<size_t>(n_waves + 1U) * 4U,
                         NC16_STREAM_ALIGN);
  const size_t s2_off = static_cast<size_t>(nc16_tensor_stream2_off(&td));
  const uint16_t* init_st = reinterpret_cast<const uint16_t*>(raw);
  const uint32_t* orig_row =
      reinterpret_cast<const uint32_t*>(raw + orow_off);
  const uint32_t* wave_off =
      reinterpret_cast<const uint32_t*>(raw + woff_off);
  const uint8_t* base_arr = raw + base_off;
  const uint32_t* s1 =
      reinterpret_cast<const uint32_t*>(raw + td.stream1_off);
  const uint32_t* sm6 = reinterpret_cast<const uint32_t*>(raw + s2_off);
  std::vector<uint32_t> inv(N, 0xFFFFFFFFU);
  for (uint32_t s = 0; s < N; ++s) {
    const uint32_t o = orig_row[s];
    if (o < N) inv[o] = s;
  }
  constexpr uint64_t kPairInBytes = 32ULL * 7040ULL;  // 225,280
  constexpr uint64_t kInBytes = 8ULL * kPairInBytes;  // 1,802,240
  std::memset(p0, 0, kInBytes);
  std::memset(p1, 0, kInBytes);
  for (uint32_t j = 0; j < 512U; ++j) {
    const uint32_t col = j / 64U;
    const uint32_t rem = j % 64U;
    const uint32_t pair = rem / 32U;
    const uint32_t wave = (rem % 32U) / 2U;
    const uint32_t eo = rem & 1U;
    uint8_t* p = (pair == 0U) ? p0 : p1;
    uint8_t* pkt = p + col * kPairInBytes + (2ULL * wave + eo) * 7040ULL;
    uint32_t* hdr = reinterpret_cast<uint32_t*>(pkt);
    const uint32_t r = row_start + j;
    if (r >= N) {
      hdr[5] = 1U;  // non-zero loop count; output slot ignored
      continue;
    }
    const uint32_t s = inv[r];
    if (s == 0xFFFFFFFFU) {
      hdr[5] = 1U;
      continue;
    }
    const uint32_t w = s >> 5;
    const uint32_t lane = s & 31U;
    const uint32_t uw0 = init_st[s * 3U + 0U];
    const uint32_t uw1 = init_st[s * 3U + 1U];
    const uint32_t uw2 = init_st[s * 3U + 2U];
    hdr[0] = uw0 & 0x7FFU;
    hdr[1] = ((uw0 >> 11) | ((uw1 & 0x3FU) << 5)) & 0x7FFU;
    hdr[2] = ((uw1 >> 6) | ((uw2 & 0x1U) << 10)) & 0x7FFU;
    hdr[3] = (uw2 >> 1) & 0x7FFU;
    const uint8_t rb =
        (shift_mode == NC16_BFK2_SHIFT_ROW) ? base_arr[s] : base_arr[0];
    hdr[4] = static_cast<uint8_t>(rb - 12U);
    hdr[5] = n_k64;
    const size_t w_base = static_cast<size_t>(w) * k16 * 96U;
    const size_t l4 = static_cast<size_t>(lane) * 4U;
    for (uint32_t b = 0; b < n_k64; ++b) {
      const uint32_t* s0 = sm6 + w_base + static_cast<size_t>(b) * 384U + l4;
      uint32_t* d = reinterpret_cast<uint32_t*>(pkt + 64U + b * 48U);
      std::memcpy(d, s0, 16);
      std::memcpy(d + 4, s0 + 128, 16);
      std::memcpy(d + 8, s0 + 256, 16);
    }
    const size_t w_base_s1 = wave_off[w];
    const uint32_t ml_w = (wave_off[w + 1] - wave_off[w]) >> 5;
    const uint32_t n_full = ml_w >> 2;
    const uint32_t rem_w = ml_w & 3U;
    uint32_t* d1 = reinterpret_cast<uint32_t*>(pkt + 2432U);
    uint32_t o = 0;
    for (uint32_t rec = 0; rec < n_full && o + 4 <= 1152U; ++rec) {
      const uint32_t* src =
          s1 + w_base_s1 + static_cast<size_t>(rec) * 128U +
          static_cast<size_t>(lane) * 4U;
      std::memcpy(d1 + o, src, 16);
      o += 4;
    }
    for (uint32_t t = 0; t < rem_w && o < 1152U; ++t) {
      d1[o++] = s1[w_base_s1 + static_cast<size_t>(n_full) * 128U +
                   static_cast<size_t>(t) * 32U + lane];
    }
  }
  return 0;
}

inline uint64_t CountMismatch(const uint8_t* a, const uint8_t* b, size_t n) {
  uint64_t m = 0;
  for (size_t i = 0; i < n; ++i) {
    if (a[i] != b[i]) ++m;
  }
  return m;
}

// Fast C++ UnpackMoeY (matches gen_moe_prefill.py:unpack_moe_y)
// Input: [4_mg, 8_col, 6_rs, 4_dm, 8, 8] -> Output: [64, 768] (or accumulate)
inline void UnpackMoeY(const float* __restrict y_raw, float* __restrict Y_out,
                       uint32_t n_real, bool accumulate) {
  for (uint32_t mg = 0; mg < 4U; ++mg) {
    const uint32_t t0 = mg * 16U;
    if (t0 >= n_real) break;
    const uint32_t t_end = std::min<uint32_t>(16U, n_real - t0);
    for (uint32_t col = 0; col < 8U; ++col) {
      for (uint32_t rs = 0; rs < 6U; ++rs) {
        const uint32_t r0 = col * 96U + rs * 16U;
        const float* base = y_raw + (((mg * 8U + col) * 6U + rs) * 4U) * 64U;
        const float* d0 = base;        // tile[0:8, 0:8]
        const float* d1 = base + 64;   // tile[0:8, 8:16]
        const float* d2 = base + 128;  // tile[8:16, 0:8]
        const float* d3 = base + 192;  // tile[8:16, 8:16]
        // Y[t0 + tr, r0 + tc] = tile.T[tr, tc] = tile[tc, tr]
        for (uint32_t tr = 0; tr < t_end; ++tr) {
          float* dst = Y_out + static_cast<size_t>(t0 + tr) * 768U + r0;
          const float* top = (tr < 8U) ? d0 : d1;
          const float* bot = (tr < 8U) ? d2 : d3;
          const uint32_t col_in_dm = tr & 7U;
          if (!accumulate) {
            for (uint32_t tc = 0; tc < 8U; ++tc) {
              dst[tc] = top[tc * 8U + col_in_dm];
              dst[8U + tc] = bot[tc * 8U + col_in_dm];
            }
          } else {
            for (uint32_t tc = 0; tc < 8U; ++tc) {
              dst[tc] += top[tc * 8U + col_in_dm];
              dst[8U + tc] += bot[tc * 8U + col_in_dm];
            }
          }
        }
      }
    }
  }
}

}  // namespace

extern "C" {

const char* nc16_v7_repack_last_error(void) { return g_v7_err.c_str(); }

void nc16_v7_diag_reset(void) {
  g_diag_shk2_on.store(true, std::memory_order_relaxed);
  g_diag_shk2_tensors.store(0, std::memory_order_relaxed);
  g_diag_shk2_syms.store(0, std::memory_order_relaxed);
  g_diag_shk2_esc_hits.store(0, std::memory_order_relaxed);
  g_diag_shk2_shift_const.store(0, std::memory_order_relaxed);
  g_diag_shk2_shift_row.store(0, std::memory_order_relaxed);
  g_diag_shk2_shift_col.store(0, std::memory_order_relaxed);
  g_diag_shk2_max_bits.store(0, std::memory_order_relaxed);
  g_diag_shk2_max_ml_w.store(0, std::memory_order_relaxed);
  g_diag_shk2_col_shift_rows.store(0, std::memory_order_relaxed);
}

void nc16_v7_diag_get(uint64_t* out) {
  if (!out) return;
  out[0] = g_diag_shk2_tensors.load(std::memory_order_relaxed);
  out[1] = g_diag_shk2_syms.load(std::memory_order_relaxed);
  out[2] = g_diag_shk2_esc_hits.load(std::memory_order_relaxed);
  out[3] = g_diag_shk2_shift_const.load(std::memory_order_relaxed);
  out[4] = g_diag_shk2_shift_row.load(std::memory_order_relaxed);
  out[5] = g_diag_shk2_shift_col.load(std::memory_order_relaxed);
  out[6] = g_diag_shk2_max_bits.load(std::memory_order_relaxed);
  out[7] = g_diag_shk2_max_ml_w.load(std::memory_order_relaxed);
  out[8] = g_diag_shk2_col_shift_rows.load(std::memory_order_relaxed);
}

int nc16_v7_test_huf_parity(void* handle, uint32_t moe_idx,
                            uint32_t expert_idx, void* xdna_ctx, void* kh_w1,
                            void* kh_w2, const char* hal_so_path,
                            uint64_t* out_stats) {
  if (!handle || !xdna_ctx || !kh_w1 || !kh_w2 || !out_stats) return -1;
  auto* ctx = static_cast<V7RepackContext*>(handle);
  if (!LoadXdnaHalSymbols(ctx, hal_so_path)) return -2;
  auto it = ctx->expert_map.find((moe_idx << 16) | expert_idx);
  if (it == ctx->expert_map.end()) return -3;
  const auto& ed = ctx->expert_toc[it->second];
  std::vector<uint8_t> slab(ed.slab_bytes + 64U, 0);
  if (PreadAll(ctx->fd, ed.file_offset, slab.data(), ed.slab_bytes) != 0) {
    return -4;
  }
  V7ExpertMeta meta;
  int rc = DecodeV7ExpertScales(ctx, slab.data(), ed.slab_bytes, &meta);
  if (rc != 0) return rc;

  // CPU reference (DecodeV7ExpertSlabDenseFast -> exact GEMM-B layouts)
  const size_t kW1 = NC16_V7_NPU_W1_EBS8_BYTES;
  const size_t kW2 = kMoeW2DenseEbs8Bytes;
  const size_t kW2Active = 6ULL * 16ULL * 8ULL * 32ULL * 144ULL;
  std::vector<uint8_t> w1_ref(kW1, 0);
  std::vector<uint8_t> w2_ref(kW2, 0);
  const double tc0 = NowSec();
  rc = DecodeV7ExpertSlabDenseFast(ctx, slab.data(), ed.slab_bytes,
                                   w1_ref.data(), w2_ref.data());
  const uint64_t cpu_ref_ns =
      static_cast<uint64_t>((NowSec() - tc0) * 1e9);
  if (rc != 0) return rc;

  constexpr uint64_t kLutBytes = 32768ULL;
  constexpr uint64_t kPBytes = 1572864ULL;
  constexpr uint64_t kOutBytes = 3538944ULL;
  if (!EnsureDenseBo(ctx, xdna_ctx, ctx->npu_bo_lut, ctx->npu_p_lut,
                     ctx->npu_cap_lut, kLutBytes) ||
      !EnsureDenseBo(ctx, xdna_ctx, ctx->huf_bo_p[0], ctx->huf_p[0],
                     ctx->huf_cap_p[0], kPBytes) ||
      !EnsureDenseBo(ctx, xdna_ctx, ctx->huf_bo_p[1], ctx->huf_p[1],
                     ctx->huf_cap_p[1], kPBytes) ||
      !EnsureDenseBo(ctx, xdna_ctx, ctx->huf_bo_out, ctx->huf_p_out,
                     ctx->huf_cap_out, kOutBytes)) {
    return -5;
  }
  auto find_lut = [&](uint16_t tid) -> const std::vector<uint32_t>* {
    auto lit = ctx->huf_lut12_npu.find(tid);
    return (lit == ctx->huf_lut12_npu.end()) ? nullptr : &lit->second;
  };
  const auto* lut_w1 = find_lut(meta.hdr.tbl_w1_nib);
  const auto* lut_w2 = find_lut(meta.hdr.tbl_w2_nib);
  if (!lut_w1 || !lut_w2) return -6;

  uint64_t st[48] = {};
  st[0] = meta.n_alive;
  st[1] = ed.slab_bytes;
  st[4] = kW1;
  st[7] = kW2Active;
  st[14] = cpu_ref_ns;
  st[16] = meta.hdr.tbl_w1_nib;
  st[17] = meta.hdr.tbl_w2_nib;

  // --- W1 ---
  const double tp10 = NowSec();
  rc = PackW1NpuInputs(meta, slab.data(),
                       static_cast<uint8_t*>(ctx->huf_p[0]),
                       static_cast<uint8_t*>(ctx->huf_p[1]));
  st[10] = static_cast<uint64_t>((NowSec() - tp10) * 1e9);
  if (rc != 0) return rc;
  std::memcpy(ctx->npu_p_lut, lut_w1->data(), kLutBytes);
  ctx->hal.flush_buffer(ctx->npu_bo_lut, 0, kLutBytes);
  ctx->hal.flush_buffer(ctx->huf_bo_p[0], 0, kPBytes);
  ctx->hal.flush_buffer(ctx->huf_bo_p[1], 0, kPBytes);
  {
    void* bufs[4] = {ctx->npu_bo_lut, ctx->huf_bo_p[0], ctx->huf_bo_p[1],
                     ctx->huf_bo_out};
    uint64_t offs[4] = {0, 0, 0, 0};
    uint64_t lens[4] = {kLutBytes, 1376256ULL, 1376256ULL, kW1};
    uint32_t acc[4] = {1, 1, 1, 2};
    uint64_t exec_ns = 0;
    const double tw0 = NowSec();
    rc = ctx->hal.dispatch_sync(xdna_ctx, kh_w1, bufs, offs, lens, acc, 4, 1,
                                &exec_ns);
    st[9] = static_cast<uint64_t>((NowSec() - tw0) * 1e9);
    st[8] = exec_ns;
  }
  if (rc != 0) return -7;
  ctx->hal.invalidate_buffer(ctx->huf_bo_out, 0, kW1);
  std::vector<uint8_t> npu_w1(kW1);
  std::memcpy(npu_w1.data(), ctx->huf_p_out, kW1);
  std::vector<uint8_t> npu_w1_remap(kW1, 0);
  for (uint32_t col = 0; col < 8U; ++col) {
    for (uint32_t p = 0; p < 2U; ++p) {
      const uint8_t* region = npu_w1.data() + (col * 2U + p) * 48U * 4608U;
      for (uint32_t i = 0; i < 48U; ++i) {
        const uint32_t q = i >> 1;
        const uint32_t which = i & 1U;
        const uint32_t kb = q % 3U;
        const uint32_t stp = q / 3U;
        const uint32_t nb = p * 2U + which;
        uint8_t* dst = npu_w1_remap.data() +
                       (((col * 4U + nb) * 3U + kb) * 8U + stp) * 4608U;
        std::memcpy(dst, region + i * 4608U, 4608U);
      }
    }
  }
  {
    const uint16_t* orig_col = reinterpret_cast<const uint16_t*>(
        slab.data() + meta.hdr.w1_orig_col_off);
    uint64_t written[64] = {};
    for (uint32_t r = 0; r < meta.n_alive; ++r) {
      const uint32_t oc = orig_col[r];
      if (oc < 4096U) written[oc >> 6] |= (1ULL << (oc & 63U));
    }
    for (uint32_t oc = 0; oc < 4096U; ++oc) {
      if ((written[oc >> 6] >> (oc & 63U)) & 1ULL) continue;
      const uint32_t nb = oc >> 10;
      const uint32_t col = (oc >> 7) & 7U;
      const uint32_t stp = (oc >> 4) & 7U;
      const uint32_t r16 = oc & 15U;
      for (uint32_t kb = 0; kb < 3U; ++kb) {
        uint8_t* base = npu_w1_remap.data() +
                        (((col * 4U + nb) * 3U + kb) * 8U + stp) * 32U * 144U +
                        r16 * 9U;
        for (uint32_t s = 0; s < 32U; ++s) std::memset(base + s * 144U, 0, 9);
      }
    }
  }
  st[2] = CountMismatch(npu_w1.data(), w1_ref.data(), kW1);
  st[3] = CountMismatch(npu_w1_remap.data(), w1_ref.data(), kW1);
  for (size_t i = 0; i < kW1; ++i) {
    if (npu_w1_remap[i] != w1_ref[i]) ++st[20 + (i % 9U)];
  }
  for (size_t i = 0; i < kW1; i += 9) {
    if (npu_w1_remap[i] != w1_ref[i]) {
      st[40] = npu_w1_remap[i];
      st[41] = w1_ref[i];
      st[42] = i;
      break;
    }
  }

  // --- W2 ---
  const double tp20 = NowSec();
  uint32_t dead_cols = 0;
  rc = PackW2NpuInputs(meta, slab.data(),
                       static_cast<uint8_t*>(ctx->huf_p[0]),
                       static_cast<uint8_t*>(ctx->huf_p[1]), &dead_cols);
  st[13] = static_cast<uint64_t>((NowSec() - tp20) * 1e9);
  st[15] = dead_cols;
  if (rc != 0) return rc;
  std::memcpy(ctx->npu_p_lut, lut_w2->data(), kLutBytes);
  ctx->hal.flush_buffer(ctx->npu_bo_lut, 0, kLutBytes);
  ctx->hal.flush_buffer(ctx->huf_bo_p[0], 0, kPBytes);
  ctx->hal.flush_buffer(ctx->huf_bo_p[1], 0, kPBytes);
  {
    void* bufs[4] = {ctx->npu_bo_lut, ctx->huf_bo_p[0], ctx->huf_bo_p[1],
                     ctx->huf_bo_out};
    uint64_t offs[4] = {0, 0, 0, 0};
    uint64_t lens[4] = {kLutBytes, 1572864ULL, 1572864ULL, kW2Active};
    uint32_t acc[4] = {1, 1, 1, 2};
    uint64_t exec_ns = 0;
    const double tw0 = NowSec();
    rc = ctx->hal.dispatch_sync(xdna_ctx, kh_w2, bufs, offs, lens, acc, 4, 1,
                                &exec_ns);
    st[12] = static_cast<uint64_t>((NowSec() - tw0) * 1e9);
    st[11] = exec_ns;
  }
  if (rc != 0) return -8;
  ctx->hal.invalidate_buffer(ctx->huf_bo_out, 0, kW2Active);
  std::vector<uint8_t> npu_w2(kW2Active);
  std::memcpy(npu_w2.data(), ctx->huf_p_out, kW2Active);
  st[5] = CountMismatch(npu_w2.data(), w2_ref.data(), kW2Active);
  {
    const uint8_t* col_u16len = meta.w2_base + meta.w2h.col_dir_off + 256U;
    uint64_t fixed = 0;
    for (uint32_t t = 0; t < 512U; ++t) {
      uint32_t act = 0;
      for (uint32_t j = 0; j < 8U; ++j) {
        if (col_u16len[t * 8U + j] != 0U) act |= (1U << j);
      }
      if (act == 0U) {
        std::memset(npu_w2.data() + t * 6912U, 0, 6912U);
        ++fixed;
        continue;
      }
      if (act == 0xFFU) continue;
      ++fixed;
      for (uint32_t r = 0; r < 768U; ++r) {
        uint8_t* pkt = npu_w2.data() + t * 6912U + r * 9U;
        uint32_t orv = 0;
        for (uint32_t j = 0; j < 8U; ++j) {
          if ((act & (1U << j)) == 0U) pkt[1U + j] = 0;
          else orv |= pkt[1U + j];
        }
        if (orv == 0U) pkt[0] = 0;
      }
    }
    st[18] = fixed;
    std::vector<uint8_t> npu_w2_remap(kW2Active, 0);
    for (uint32_t t = 0; t < 512U; ++t) {
      const uint32_t kb = t >> 5;
      const uint32_t s = t & 31U;
      for (uint32_t r = 0; r < 768U; ++r) {
        const uint32_t col = r >> 7;
        const uint32_t stp = (r >> 4) & 7U;
        const uint32_t r16 = r & 15U;
        uint8_t* dst = npu_w2_remap.data() +
                       (((col * 16U + kb) * 8U + stp) * 32U + s) * 144U +
                       r16 * 9U;
        std::memcpy(dst, npu_w2.data() + t * 6912U + r * 9U, 9U);
      }
    }
    st[6] = CountMismatch(npu_w2_remap.data(), w2_ref.data(), kW2Active);
    for (size_t i = 0; i < kW2Active; ++i) {
      if (npu_w2_remap[i] != w2_ref[i]) ++st[29 + (i % 9U)];
    }
    for (size_t i = 0; i < kW2Active; i += 9) {
      if (npu_w2_remap[i] != w2_ref[i]) {
        st[43] = npu_w2_remap[i];
        st[44] = w2_ref[i];
        st[45] = i;
        break;
      }
    }
  }
  for (int i = 0; i < 48; ++i) out_stats[i] = st[i];
  return 0;
}

int nc16_v7_test_shk2_parity(void* handle, const char* tensor_name,
                             void* xdna_ctx, void* kh_shk2,
                             const char* hal_so_path, uint64_t* out_stats,
                             uint32_t mask_escapes) {
  if (!handle || !tensor_name || !xdna_ctx || !kh_shk2 || !out_stats) return -1;
  auto* ctx = static_cast<V7RepackContext*>(handle);
  if (!LoadXdnaHalSymbols(ctx, hal_so_path)) return -2;
  auto it = ctx->dense_map.find(tensor_name);
  if (it == ctx->dense_map.end()) return -3;
  const auto& td = ctx->dense_toc[it->second];
  if (td.codec != NC16_CODEC_BF16_SHK2_4W) return -4;
  const uint32_t N = td.shape[0];
  const uint32_t K = (td.ndim >= 2) ? td.shape[1] : 1U;
  const uint64_t total_packed =
      static_cast<uint64_t>(nc16_tensor_stream2_off(&td)) + td.stream2_bytes;
  std::vector<uint8_t> raw(total_packed, 0);
  if (PreadAll(ctx->fd, td.file_offset, raw.data(), total_packed) != 0) {
    return -5;
  }
  uint64_t st[16] = {};
  st[0] = N;
  st[1] = K;
  st[6] = td.flags & NC16_BFK2_SHIFT_MASK;
  if ((td.flags & (NC16_TD_FLAG_V7_SHK2_B128 | NC16_TD_FLAG_V7_SM6_B128)) !=
      (NC16_TD_FLAG_V7_SHK2_B128 | NC16_TD_FLAG_V7_SM6_B128)) {
    st[11] = static_cast<uint64_t>(-60);
    for (int i = 0; i < 16; ++i) out_stats[i] = st[i];
    return -60;
  }
  if (K > 3072U) {
    st[11] = static_cast<uint64_t>(-61);
    for (int i = 0; i < 16; ++i) out_stats[i] = st[i];
    return -61;
  }
  std::vector<uint32_t> saved_lut;
  if (mask_escapes) {
    auto lit0 = ctx->shk2_luts.find(td.table_id);
    if (lit0 == ctx->shk2_luts.end() || lit0->second.size() != 2048U) return -8;
    saved_lut = lit0->second;
    for (uint32_t& e : lit0->second) e &= 0x7FFFFFFFU;
  }
  nc16_v7_diag_reset();
  const double tc0 = NowSec();
  if (ctx->dense_bf16_buf.size() < static_cast<size_t>(N) * K) {
    ctx->dense_bf16_buf.resize(static_cast<size_t>(N) * K);
  }
  int rc = DecodeShk2V7DenseMt(ctx, td, raw.data(), ctx->dense_bf16_buf.data());
  const uint64_t cpu_ref_ns =
      static_cast<uint64_t>((NowSec() - tc0) * 1e9);
  if (mask_escapes) {
    auto lit0 = ctx->shk2_luts.find(td.table_id);
    if (lit0 != ctx->shk2_luts.end() && saved_lut.size() == 2048U) {
      lit0->second = std::move(saved_lut);
    }
  }
  if (rc != 0) return -6;
  uint64_t diag[9] = {};
  nc16_v7_diag_get(diag);
  st[5] = diag[2];
  st[10] = cpu_ref_ns;
  const uint32_t n_blk = K / 8U;
  const size_t row_bytes = static_cast<size_t>(n_blk) * 9U;
  std::vector<uint8_t> ref_bfp8(static_cast<size_t>(N) * row_bytes);
  ctx->pool->ParallelFor(N, [&](size_t r_sz) {
    const uint32_t r = static_cast<uint32_t>(r_sz);
    const uint16_t* src = ctx->dense_bf16_buf.data() + static_cast<size_t>(r) * K;
    uint8_t* dst = ref_bfp8.data() + static_cast<size_t>(r) * row_bytes;
    for (uint32_t b = 0; b < n_blk; ++b) {
      alignas(32) float vals[8];
      for (uint32_t i = 0; i < 8U; ++i) vals[i] = Bf16ToF32(src[b * 8U + i]);
      QuantBfp16Ebs8(vals, dst + b * 9U);
    }
  });
  constexpr uint64_t kLutBytes = 8192ULL;
  constexpr uint64_t kPBytes = 1802240ULL;
  constexpr uint64_t kOutBytes = 1769472ULL;
  if (!EnsureDenseBo(ctx, xdna_ctx, ctx->npu_bo_lut, ctx->npu_p_lut,
                     ctx->npu_cap_lut, kLutBytes) ||
      !EnsureDenseBo(ctx, xdna_ctx, ctx->shk2_bo_p[0], ctx->shk2_p[0],
                     ctx->shk2_cap_p[0], kPBytes) ||
      !EnsureDenseBo(ctx, xdna_ctx, ctx->shk2_bo_p[1], ctx->shk2_p[1],
                     ctx->shk2_cap_p[1], kPBytes) ||
      !EnsureDenseBo(ctx, xdna_ctx, ctx->shk2_bo_out, ctx->shk2_p_out,
                     ctx->shk2_cap_out, kOutBytes)) {
    return -7;
  }
  auto lit = ctx->shk2_luts.find(td.table_id);
  if (lit == ctx->shk2_luts.end() || lit->second.size() != 2048U) return -8;
  std::memcpy(ctx->npu_p_lut, lit->second.data(), kLutBytes);
  ctx->hal.flush_buffer(ctx->npu_bo_lut, 0, kLutBytes);
  uint64_t pack_ns = 0, dev_ns = 0, wall_ns = 0;
  uint64_t mism_bytes = 0, mism_blocks = 0, checked = 0;
  for (uint32_t r0 = 0; r0 < N; r0 += 512U) {
    const double tp0 = NowSec();
    rc = PackShk2NpuChunk(ctx, td, raw.data(), r0, 512U,
                          static_cast<uint8_t*>(ctx->shk2_p[0]),
                          static_cast<uint8_t*>(ctx->shk2_p[1]));
    pack_ns += static_cast<uint64_t>((NowSec() - tp0) * 1e9);
    if (rc != 0) return rc;
    ctx->hal.flush_buffer(ctx->shk2_bo_p[0], 0, kPBytes);
    ctx->hal.flush_buffer(ctx->shk2_bo_p[1], 0, kPBytes);
    void* bufs[4] = {ctx->npu_bo_lut, ctx->shk2_bo_p[0], ctx->shk2_bo_p[1],
                     ctx->shk2_bo_out};
    uint64_t offs[4] = {0, 0, 0, 0};
    uint64_t lens[4] = {kLutBytes, kPBytes, kPBytes, kOutBytes};
    uint32_t acc[4] = {1, 1, 1, 2};
    uint64_t exec_ns = 0;
    const double tw0 = NowSec();
    rc = ctx->hal.dispatch_sync(xdna_ctx, kh_shk2, bufs, offs, lens, acc, 4, 1,
                                &exec_ns);
    wall_ns += static_cast<uint64_t>((NowSec() - tw0) * 1e9);
    dev_ns += exec_ns;
    if (rc != 0) return -9;
    ctx->hal.invalidate_buffer(ctx->shk2_bo_out, 0, kOutBytes);
    const uint8_t* out = static_cast<const uint8_t*>(ctx->shk2_p_out);
    const uint32_t n_valid = std::min<uint32_t>(512U, N - r0);
    for (uint32_t j = 0; j < n_valid; ++j) {
      const uint8_t* got = out + static_cast<size_t>(j) * 3456U;
      const uint8_t* want =
          ref_bfp8.data() + static_cast<size_t>(r0 + j) * row_bytes;
      for (size_t bi = 0; bi < row_bytes; ++bi) {
        if (got[bi] != want[bi]) {
          ++mism_bytes;
          if ((bi % 9U) == 0U) ++mism_blocks;
        }
      }
      checked += row_bytes;
    }
  }
  st[2] = checked;
  st[3] = mism_bytes;
  st[4] = mism_blocks;
  st[7] = pack_ns;
  st[8] = dev_ns;
  st[9] = wall_ns;
  st[11] = 0;
  for (int i = 0; i < 16; ++i) out_stats[i] = st[i];
  g_diag_shk2_on.store(false, std::memory_order_relaxed);
  return 0;
}

void* nc16_v7_repack_open(const char* nc16_path, int n_threads) {
  if (!nc16_path) {
    SetErr("null nc16_path");
    return nullptr;
  }
  int fd = ::open(nc16_path, O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    SetErr(std::string("open failed: ") + strerror(errno));
    return nullptr;
  }
  auto ctx = std::make_unique<V7RepackContext>();
  ctx->fd = fd;
  ctx->fd_direct = ::open(nc16_path, O_RDONLY | O_DIRECT | O_CLOEXEC);
  ctx->path = nc16_path;

  if (PreadAll(fd, 0, &ctx->hdr, sizeof(ctx->hdr)) != 0) {
    SetErr("failed to read global header");
    return nullptr;
  }
  if (std::memcmp(ctx->hdr.magic, NC16_MAGIC_BYTES, 8) != 0) {
    SetErr("bad NC16 magic");
    return nullptr;
  }
  if (ctx->hdr.version != NC16_VERSION_V7 && ctx->hdr.version != NC16_VERSION_V6) {
    SetErr("unsupported archive version (expected v6/v7): " +
           std::to_string(ctx->hdr.version));
    return nullptr;
  }

  // Parse NCV6 codec tables
  const uint64_t tbl_align =
      (ctx->hdr.version == NC16_VERSION_V7 &&
       (ctx->hdr.flags & NC16_HDR_FLAG_V7_TBL_ALIGN64))
          ? NC16_V7_TABLE_ALIGN
          : NC16_PAGE_ALIGN;
  uint64_t cur = ctx->hdr.tans_tables_offset;
  const uint64_t tbl_end = cur + ctx->hdr.tans_tables_bytes;
  for (uint32_t i = 0; i < ctx->hdr.tans_tables_count && cur + sizeof(nc16_v6_table_hdr_t) <= tbl_end; ++i) {
    nc16_v6_table_hdr_t th{};
    if (PreadAll(fd, cur, &th, sizeof(th)) != 0 || th.magic != NC16_V6_TABLE_MAGIC) {
      SetErr("bad NCV6 table header at index " + std::to_string(i));
      return nullptr;
    }
    const size_t body_len = static_cast<size_t>(th.meta_bytes) + th.lut_bytes;
    std::vector<uint8_t> body(body_len);
    if (PreadAll(fd, cur + sizeof(th), body.data(), body_len) != 0) {
      SetErr("failed to read NCV6 table body");
      return nullptr;
    }
    if (th.codec == NC16_V6_TBL_CODEC_SHK2 && th.lut_bytes == 8192U) {
      std::vector<uint32_t> lut(2048U);
      std::memcpy(lut.data(), body.data() + th.meta_bytes, 8192U);
      ctx->shk2_luts[th.table_id] = std::move(lut);
      if (th.meta_bytes == 4352U) {
        auto st = std::make_unique<sfc_bf16_shk2_tbl_t>();
        std::memcpy(st.get(), body.data(), sizeof(sfc_bf16_shk2_tbl_t));
        ctx->shk2_tbls[th.table_id] = std::move(st);
      }
    } else if (th.codec == NC16_V6_TBL_CODEC_HUF_PAIR && th.lut_bytes == 4096U) {
      std::vector<uint16_t> lut(2048U);
      std::memcpy(lut.data(), body.data() + th.meta_bytes, 4096U);
      std::vector<uint32_t> fast_lut(2048U);
      for (size_t li = 0; li < 2048U; ++li) {
        const uint16_t ent = lut[li];
        const uint32_t clen = ent & 0xFU;
        const uint32_t m0 = (ent >> 4) & 7U;
        const uint32_t m1 = (ent >> 7) & 7U;
        const uint32_t nz0 = (ent >> 10) & 1U;
        const uint32_t nz1 = (ent >> 11) & 1U;
        const uint32_t tot = (ent >> 12) & 0xFU;
        const uint32_t a0 = static_cast<uint8_t>(kE2M1I8[m0]);
        const uint32_t a1 = static_cast<uint8_t>(kE2M1I8[m1]);
        fast_lut[li] = a0 | (a1 << 8) | (clen << 16) | (nz0 << 20) |
                       (nz1 << 21) | (tot << 24);
      }
      std::vector<uint32_t> lut12(2 * 4096U);
      for (int c_i = 0; c_i < 2; ++c_i) {
        const uint16_t* src = lut.data() + c_i * 1024U;
        uint32_t* dst = lut12.data() + c_i * 4096U;
        for (uint32_t bits = 0; bits < 4096U; ++bits) {
          const uint16_t ent = src[bits & 0x3FFU];
          const uint32_t clen = ent & 0xFU;
          const uint32_t m0 = (ent >> 4) & 7U;
          const uint32_t m1 = (ent >> 7) & 7U;
          const uint32_t nz0 = (ent >> 10) & 1U;
          const uint32_t nz1 = (ent >> 11) & 1U;
          const uint32_t tot = (ent >> 12) & 0xFU;
          const uint32_t s0 = nz0 ? ((bits >> clen) & 1U) : 0U;
          const uint32_t s1 = nz1 ? ((bits >> (clen + nz0)) & 1U) : 0U;
          const uint8_t v0 = static_cast<uint8_t>(kE2M1I8[(s0 << 3) | m0]);
          const uint8_t v1 = static_cast<uint8_t>(kE2M1I8[(s1 << 3) | m1]);
          dst[bits] = static_cast<uint32_t>(v0) |
                      (static_cast<uint32_t>(v1) << 8) | (tot << 16);
        }
      }
      ctx->huf_luts[th.table_id] = std::move(lut);
      ctx->huf_fast_luts[th.table_id] = std::move(fast_lut);
      ctx->huf_lut12[th.table_id] = std::move(lut12);
      std::vector<uint32_t> lut12_npu(2 * 4096U);
      for (size_t q = 0; q < lut12_npu.size(); ++q) {
        const uint32_t e = ctx->huf_lut12[th.table_id][q];
        const uint32_t tot = (e >> 16) & 0xFFU;
        const uint32_t ntot = static_cast<uint8_t>(-static_cast<int>(tot));
        lut12_npu[q] = e | (ntot << 24);
      }
      ctx->huf_lut12_npu[th.table_id] = std::move(lut12_npu);
    } else if (th.codec == NC16_V6_TBL_CODEC_E8M0_SC8 &&
               th.meta_bytes == 768U && th.lut_bytes == 1024U) {
      auto t = std::make_unique<tans_v5_table_t>();
      std::memset(t.get(), 0, sizeof(*t));
      const int16_t* nf = reinterpret_cast<const int16_t*>(body.data());
      tans_v5_build_table_from_norm(t.get(), nf, 256U, 0U);
      std::memcpy(t->sym_at, body.data() + 512U, 256U);
      std::memcpy(t->lut, body.data() + 768U, 1024U);
      ctx->e8m0_tbls[th.table_id] = std::move(t);
    } else if (th.codec == NC16_V6_TBL_CODEC_BFK2_V5 &&
               th.meta_bytes == 1152U && th.lut_bytes == 4096U) {
      auto t = std::make_unique<tans_bf16_v5_table_t>();
      std::memset(t.get(), 0, sizeof(*t));
      const int16_t* nf = reinterpret_cast<const int16_t*>(body.data());
      tans_bf16_v5_build_from_norm(t.get(), nf);
      std::memcpy(t->sym_at, body.data() + 128U, 1024U);
      std::memcpy(t->lut, body.data() + 1152U, 4096U);
      ctx->bfk2_tbls[th.table_id] = std::move(t);
    }
    cur += AlignUp(sizeof(th) + body_len, tbl_align);
  }

  // Parse dense TOC
  ctx->dense_toc.resize(ctx->hdr.dense_toc_count);
  if (ctx->hdr.dense_toc_count > 0) {
    if (PreadAll(fd, ctx->hdr.dense_toc_offset, ctx->dense_toc.data(),
                 ctx->dense_toc.size() * sizeof(nc16_tensor_desc_t)) != 0) {
      SetErr("failed to read dense TOC");
      return nullptr;
    }
    for (size_t i = 0; i < ctx->dense_toc.size(); ++i) {
      char nm[65];
      std::memcpy(nm, ctx->dense_toc[i].name, 64);
      nm[64] = '\0';
      ctx->dense_map[std::string(nm)] = i;
    }
  }

  // Parse expert TOC
  ctx->expert_toc.resize(ctx->hdr.expert_toc_count);
  if (ctx->hdr.expert_toc_count > 0) {
    if (PreadAll(fd, ctx->hdr.expert_toc_offset, ctx->expert_toc.data(),
                 ctx->expert_toc.size() * sizeof(nc16_expert_desc_t)) != 0) {
      SetErr("failed to read expert TOC");
      return nullptr;
    }
    for (size_t i = 0; i < ctx->expert_toc.size(); ++i) {
      const uint32_t key =
          (static_cast<uint32_t>(ctx->expert_toc[i].moe_idx) << 16) |
          static_cast<uint32_t>(ctx->expert_toc[i].expert_idx);
      ctx->expert_map[key] = i;
    }
  }

  ctx->pool = std::make_unique<WorkerPool>(n_threads);
  return ctx.release();
}

void nc16_v7_repack_close(void* handle) {
  if (!handle) return;
  delete static_cast<V7RepackContext*>(handle);
}

uint32_t nc16_v7_repack_version(void* handle) {
  return handle ? static_cast<V7RepackContext*>(handle)->hdr.version : 0U;
}

uint32_t nc16_v7_repack_dense_count(void* handle) {
  return handle ? static_cast<uint32_t>(
                      static_cast<V7RepackContext*>(handle)->dense_toc.size())
                : 0U;
}

uint32_t nc16_v7_repack_expert_count(void* handle) {
  return handle ? static_cast<uint32_t>(
                      static_cast<V7RepackContext*>(handle)->expert_toc.size())
                : 0U;
}

int nc16_v7_dense_shape(void* handle, const char* tensor_name, uint32_t* out_n,
                        uint32_t* out_k) {
  if (!handle || !tensor_name) return -1;
  auto* ctx = static_cast<V7RepackContext*>(handle);
  auto it = ctx->dense_map.find(tensor_name);
  if (it == ctx->dense_map.end()) {
    SetErr(std::string("dense tensor not found: ") + tensor_name);
    return -10;
  }
  const nc16_tensor_desc_t& td = ctx->dense_toc[it->second];
  if (out_n) *out_n = td.shape[0];
  if (out_k) *out_k = (td.ndim >= 2) ? td.shape[1] : 1U;
  return 0;
}

void nc16_v7_repack_release_xdna(void* handle) {
  if (!handle) return;
  static_cast<V7RepackContext*>(handle)->ReleaseXdnaBos();
}

int nc16_v7_pack_dsa_kv_fp8(const float* k_f32, const float* v_f32,
                            uint32_t n_tokens, uint8_t* out_fp8) {
  if (!k_f32 || !v_f32 || !out_fp8) return -1;
  for (uint32_t t = 0; t < n_tokens; ++t) {
    const float* kp = k_f32 + static_cast<size_t>(t) * 256U;
    const float* vp = v_f32 + static_cast<size_t>(t) * 256U;
    uint8_t* dp = out_fp8 + static_cast<size_t>(t) * 512U;
    for (uint32_t d = 0; d < 256U; ++d) dp[d] = F32ToE4M3Local(kp[d]);
    for (uint32_t d = 0; d < 256U; ++d) dp[256U + d] = F32ToE4M3Local(vp[d]);
  }
  return 0;
}

void nc16_v7_prefetch_dense(void* handle, const char* const* weight_names,
                            uint32_t n_weights) {
  if (!handle || !weight_names) return;
  auto* ctx = static_cast<V7RepackContext*>(handle);
  for (uint32_t i = 0; i < n_weights; ++i) {
    if (!weight_names[i]) continue;
    auto it = ctx->dense_map.find(weight_names[i]);
    if (it == ctx->dense_map.end()) continue;
    const auto& td = ctx->dense_toc[it->second];
    const uint64_t total_packed =
        (td.codec == NC16_CODEC_RAW)
            ? static_cast<uint64_t>(td.stream0_bytes)
            : (nc16_tensor_stream2_off(&td) +
               static_cast<uint64_t>(td.stream2_bytes));
    (void)::posix_fadvise(ctx->fd, static_cast<off_t>(td.file_offset),
                          static_cast<off_t>(total_packed),
                          POSIX_FADV_WILLNEED);
  }
}

int nc16_v7_dense_prefetch_start(
    void* handle, const char* const* weight_names, uint32_t n_weights,
    const uint32_t* group_begin, const uint32_t* group_end,
    const uint32_t* group_n_tile, const uint32_t* group_k_chunk,
    const uint32_t* group_k_blk, uint32_t n_groups) {
  if (!handle || !weight_names || !group_begin || !group_end ||
      !group_n_tile || !group_k_chunk || !group_k_blk || n_groups == 0) {
    SetErr("nc16_v7_dense_prefetch_start: invalid arg");
    return -1;
  }
  auto* ctx = static_cast<V7RepackContext*>(handle);
  if (ctx->dense_pending_slot >= 0) {
    SetErr("nc16_v7_dense_prefetch_start: previous prefetch not activated");
    return -3;
  }
  const int target = (ctx->dense_active_slot == 0) ? 1 : 0;
  auto& slot = ctx->dense_slot[target];
  if (slot.thread.joinable()) slot.thread.join();
  slot.valid = false;
  slot.err = 0;
  slot.names.clear();
  slot.groups.clear();
  slot.names.reserve(n_weights);
  for (uint32_t i = 0; i < n_weights; ++i) {
    if (!weight_names[i]) {
      SetErr("nc16_v7_dense_prefetch_start: null weight name");
      return -1;
    }
    slot.names.emplace_back(weight_names[i]);
  }
  slot.groups.resize(n_groups);
  for (uint32_t g = 0; g < n_groups; ++g) {
    auto& grp = slot.groups[g];
    grp.begin = group_begin[g];
    grp.end = group_end[g];
    grp.n_tile = group_n_tile[g];
    grp.k_chunk = group_k_chunk[g];
    grp.k_blk = group_k_blk[g];
    if (grp.begin >= grp.end || grp.end > n_weights ||
        grp.n_tile == 0 || (grp.n_tile % 256U) != 0 ||
        grp.k_chunk == 0 || grp.k_blk == 0 ||
        (grp.k_blk % 8U) != 0 || (grp.k_chunk % grp.k_blk) != 0) {
      SetErr("nc16_v7_dense_prefetch_start: invalid group descriptor");
      return -1;
    }
    uint32_t K = 0;
    uint64_t N_tot = 0;
    for (uint32_t i = grp.begin; i < grp.end; ++i) {
      auto it = ctx->dense_map.find(slot.names[i]);
      if (it == ctx->dense_map.end()) {
        SetErr("nc16_v7_dense_prefetch_start: dense tensor not found: " +
               slot.names[i]);
        return -10;
      }
      const nc16_tensor_desc_t& td = ctx->dense_toc[it->second];
      const uint32_t k = (td.ndim >= 2) ? td.shape[1] : 1U;
      if (i == grp.begin) {
        K = k;
      } else if (k != K) {
        SetErr("nc16_v7_dense_prefetch_start: K mismatch in group");
        return -3;
      }
      N_tot += td.shape[0];
    }
    if (K == 0 || N_tot == 0 || N_tot > 0xFFFFFFFFULL) {
      SetErr("nc16_v7_dense_prefetch_start: invalid shape");
      return -3;
    }
    grp.K = K;
    grp.N_tot = static_cast<uint32_t>(N_tot);
    grp.n_nt = (grp.N_tot + grp.n_tile - 1U) / grp.n_tile;
    const uint64_t K_pad = AlignUp(K, grp.k_chunk);
    grp.n_kt = static_cast<uint32_t>(K_pad / grp.k_chunk);
    grp.b_half_bytes =
        static_cast<uint64_t>(grp.n_tile / 2U) * (grp.k_chunk / 8U) * 9ULL;
    const uint64_t total_b =
        static_cast<uint64_t>(grp.n_nt) * grp.n_kt * 2ULL * grp.b_half_bytes;
    if (total_b == 0 || total_b > (1ULL << 40)) {
      SetErr("nc16_v7_dense_prefetch_start: invalid B size");
      return -4;
    }
    grp.b_packed.assign(static_cast<size_t>(total_b), 0);
  }
  if (!ctx->prefetch_pool) {
    ctx->prefetch_pool = std::make_unique<WorkerPool>(6);
  }
  ctx->dense_pending_slot = target;
  slot.thread = std::thread([ctx, target]() {
    auto& s = ctx->dense_slot[target];
    std::vector<uint8_t> raw_buf;
    std::vector<uint16_t> bf16_buf;
    for (auto& grp : s.groups) {
      const size_t total_elems =
          static_cast<size_t>(grp.N_tot) * grp.K;
      bf16_buf.resize(total_elems);
      size_t row_off = 0;
      for (uint32_t i = grp.begin; i < grp.end; ++i) {
        uint32_t wn = 0, wk = 0;
        int rc = DecodeDenseBf16Internal(
            ctx, s.names[i].c_str(),
            bf16_buf.data() + row_off * grp.K,
            total_elems - row_off * grp.K, &wn, &wk, nullptr, nullptr,
            ctx->prefetch_pool.get(), &raw_buf);
        if (rc == 0 && wk != grp.K) rc = -3;
        if (rc != 0) {
          s.err = rc;
          return;
        }
        row_off += wn;
      }
      if (row_off != grp.N_tot) {
        s.err = -3;
        return;
      }
      for (uint32_t ki = 0; ki < grp.n_kt; ++ki) {
        const uint32_t k0 = ki * grp.k_chunk;
        for (uint32_t ni = 0; ni < grp.n_nt; ++ni) {
          const size_t off =
              (static_cast<size_t>(ki) * grp.n_nt + ni) * 2ULL *
              grp.b_half_bytes;
          Pack4kDenseBFromBf16Mt(
              ctx->prefetch_pool.get(), bf16_buf.data(), grp.N_tot, grp.K,
              ni * grp.n_tile, grp.n_tile, k0, grp.k_chunk, grp.k_blk,
              grp.b_packed.data() + off,
              grp.b_packed.data() + off + grp.b_half_bytes);
        }
      }
    }
    s.err = 0;
    s.valid = true;
  });
  return 0;
}

int nc16_v7_dense_prefetch_activate(void* handle) {
  if (!handle) return -1;
  auto* ctx = static_cast<V7RepackContext*>(handle);
  const int target = ctx->dense_pending_slot;
  if (target < 0) {
    SetErr("nc16_v7_dense_prefetch_activate: no pending prefetch");
    return -2;
  }
  auto& slot = ctx->dense_slot[target];
  if (slot.thread.joinable()) slot.thread.join();
  ctx->dense_pending_slot = -1;
  if (slot.err != 0 || !slot.valid) {
    const int rc = slot.err ? slot.err : -4;
    SetErr("nc16_v7_dense_prefetch_activate: worker failed rc=" +
           std::to_string(rc));
    slot.valid = false;
    return rc;
  }
  ctx->dense_active_slot = target;
  return 0;
}

int nc16_v7_dense_prefetch_reset(void* handle) {
  if (!handle) return -1;
  static_cast<V7RepackContext*>(handle)->JoinDensePrefetch(true);
  return 0;
}

uint32_t nc16_v7_dense_prefetch_group_count(void* handle) {
  if (!handle) return 0;
  auto* ctx = static_cast<V7RepackContext*>(handle);
  if (ctx->dense_active_slot < 0) return 0;
  return static_cast<uint32_t>(
      ctx->dense_slot[ctx->dense_active_slot].groups.size());
}

int nc16_v7_dense_prefetch_group_info(void* handle, uint32_t group_idx,
                                      uint32_t* out_N_tot, uint32_t* out_K,
                                      uint32_t* out_n_tile,
                                      uint32_t* out_k_chunk,
                                      uint32_t* out_k_blk, uint32_t* out_n_nt,
                                      uint32_t* out_n_kt) {
  if (!handle) return -1;
  auto* ctx = static_cast<V7RepackContext*>(handle);
  if (ctx->dense_active_slot < 0) return -2;
  const auto& groups =
      ctx->dense_slot[ctx->dense_active_slot].groups;
  if (group_idx >= groups.size()) return -3;
  const auto& grp = groups[group_idx];
  if (out_N_tot) *out_N_tot = grp.N_tot;
  if (out_K) *out_K = grp.K;
  if (out_n_tile) *out_n_tile = grp.n_tile;
  if (out_k_chunk) *out_k_chunk = grp.k_chunk;
  if (out_k_blk) *out_k_blk = grp.k_blk;
  if (out_n_nt) *out_n_nt = grp.n_nt;
  if (out_n_kt) *out_n_kt = grp.n_kt;
  return 0;
}

int nc16_v7_dense_prefetch_copy_b(void* handle, uint32_t group_idx,
                                  uint32_t ki, uint32_t ni, uint8_t* b_ev,
                                  uint8_t* b_od) {
  if (!handle) return -1;
  auto* ctx = static_cast<V7RepackContext*>(handle);
  if (ctx->dense_active_slot < 0) return -2;
  const auto& groups =
      ctx->dense_slot[ctx->dense_active_slot].groups;
  if (group_idx >= groups.size()) return -3;
  const auto& grp = groups[group_idx];
  if (ki >= grp.n_kt || ni >= grp.n_nt) return -3;
  const size_t off =
      (static_cast<size_t>(ki) * grp.n_nt + ni) * 2ULL * grp.b_half_bytes;
  if (b_ev) std::memcpy(b_ev, grp.b_packed.data() + off, grp.b_half_bytes);
  if (b_od) {
    std::memcpy(b_od, grp.b_packed.data() + off + grp.b_half_bytes,
                grp.b_half_bytes);
  }
  return 0;
}

}  // extern "C"

namespace {

template <typename UnpackFn>
int RunDense4kPrepackedCore(V7RepackContext* ctx,
                            const DensePrefetchGroup& grp,
                            const float* x_f32, uint32_t M, uint32_t m_chunk,
                            void* kh_4k, void* xdna_ctx, UnpackFn&& unpack_c,
                            uint64_t* out_dispatches) {
  if (!ctx || !x_f32 || !kh_4k || !xdna_ctx ||
      (m_chunk % 128U) != 0U || (grp.n_tile % 256U) != 0U ||
      (grp.k_chunk % grp.k_blk) != 0U || grp.N_tot == 0 || grp.K == 0) {
    SetErr("RunDense4kPrepackedCore: invalid arg");
    return -1;
  }
  const uint32_t N_tot = grp.N_tot;
  const uint32_t K = grp.K;
  const uint32_t n_tile = grp.n_tile;
  const uint32_t k_chunk = grp.k_chunk;
  const uint32_t k_blk = grp.k_blk;
  const uint32_t M_pad = static_cast<uint32_t>(AlignUp(M, m_chunk));
  const uint32_t n_mc = M_pad / m_chunk;
  const uint32_t K_pad = static_cast<uint32_t>(AlignUp(K, k_chunk));
  const uint32_t n_kt = K_pad / k_chunk;
  const uint32_t n_nt = (N_tot + n_tile - 1U) / n_tile;
  if (n_kt != grp.n_kt || n_nt != grp.n_nt) {
    SetErr("RunDense4kPrepackedCore: plan mismatch");
    return -3;
  }
  const uint64_t b_half_bytes = grp.b_half_bytes;
  if (grp.b_packed.size() <
      static_cast<size_t>(n_kt) * n_nt * 2ULL * b_half_bytes) {
    SetErr("RunDense4kPrepackedCore: truncated B data");
    return -3;
  }
  const uint64_t a_chunk_bytes =
      static_cast<uint64_t>(m_chunk) * (k_chunk / 8U) * 9ULL;
  const uint64_t a_total_bytes = static_cast<uint64_t>(n_mc) * a_chunk_bytes;
  const uint64_t c_chunk_bytes =
      static_cast<uint64_t>(m_chunk) * n_tile * 2ULL;
  const uint64_t c_total_bytes = static_cast<uint64_t>(n_mc) * c_chunk_bytes;
  if (!EnsureDenseBo(ctx, xdna_ctx, ctx->dense_bo_a, ctx->dense_p_a,
                     ctx->dense_cap_a, a_total_bytes) ||
      !EnsureDenseBo(ctx, xdna_ctx, ctx->dense_bo_b[0], ctx->dense_p_b[0],
                     ctx->dense_cap_b[0], b_half_bytes) ||
      !EnsureDenseBo(ctx, xdna_ctx, ctx->dense_bo_b[1], ctx->dense_p_b[1],
                     ctx->dense_cap_b[1], b_half_bytes) ||
      !EnsureDenseBo(ctx, xdna_ctx, ctx->dense_bo_b2[0], ctx->dense_p_b2[0],
                     ctx->dense_cap_b2[0], b_half_bytes) ||
      !EnsureDenseBo(ctx, xdna_ctx, ctx->dense_bo_b2[1], ctx->dense_p_b2[1],
                     ctx->dense_cap_b2[1], b_half_bytes) ||
      !EnsureDenseBo(ctx, xdna_ctx, ctx->dense_bo_c[0], ctx->dense_p_c[0],
                     ctx->dense_cap_c[0], c_total_bytes) ||
      !EnsureDenseBo(ctx, xdna_ctx, ctx->dense_bo_c[1], ctx->dense_p_c[1],
                     ctx->dense_cap_c[1], c_total_bytes)) {
    return -4;
  }
  uint64_t total_disp = 0;
  for (uint32_t ki = 0; ki < n_kt; ++ki) {
    const uint32_t k0 = ki * k_chunk;
    for (uint32_t mc = 0; mc < n_mc; ++mc) {
      Pack4kDenseAFromF32Mt(
          ctx->pool.get(), x_f32, M, K, mc * m_chunk, m_chunk, k0, k_chunk,
          k_blk,
          static_cast<uint8_t*>(ctx->dense_p_a) +
              static_cast<size_t>(mc) * a_chunk_bytes);
    }
    ctx->hal.flush_buffer(ctx->dense_bo_a, 0, a_total_bytes);
    struct PendingTile {
      bool valid = false;
      int slot = 0;
      uint32_t n0_row = 0;
      uint64_t last_sig = 0;
    } prev{};
    auto drain_prev = [&]() -> int {
      if (!prev.valid) return 0;
      if (ctx->hal.wait_signal(xdna_ctx, prev.last_sig) != 0) {
        SetErr(std::string("dense_prepacked wait_signal failed: ") +
               ctx->hal.last_error());
        return -60;
      }
      ctx->hal.invalidate_buffer(ctx->dense_bo_c[prev.slot], 0, c_total_bytes);
      const uint16_t* c_base =
          static_cast<const uint16_t*>(ctx->dense_p_c[prev.slot]);
      const size_t c_chunk_u16 = c_chunk_bytes / 2ULL;
      for (uint32_t mc = 0; mc < n_mc; ++mc) {
        unpack_c(c_base + mc * c_chunk_u16, mc, prev.n0_row, ki);
      }
      prev.valid = false;
      return 0;
    };
    for (uint32_t ni = 0; ni < n_nt; ++ni) {
      const int slot = static_cast<int>(ni & 1U);
      const uint32_t n0_row = ni * n_tile;
      const size_t off =
          (static_cast<size_t>(ki) * n_nt + ni) * 2ULL * b_half_bytes;
      std::memcpy(ctx->dense_p_b[slot], grp.b_packed.data() + off,
                  b_half_bytes);
      std::memcpy(ctx->dense_p_b2[slot],
                  grp.b_packed.data() + off + b_half_bytes, b_half_bytes);
      ctx->hal.flush_buffer(ctx->dense_bo_b[slot], 0, b_half_bytes);
      ctx->hal.flush_buffer(ctx->dense_bo_b2[slot], 0, b_half_bytes);
      uint64_t last_sig = 0;
      for (uint32_t mc = 0; mc < n_mc; ++mc) {
        void* bufs[4] = {ctx->dense_bo_a, ctx->dense_bo_b[slot],
                         ctx->dense_bo_b2[slot], ctx->dense_bo_c[slot]};
        uint64_t offs[4] = {static_cast<uint64_t>(mc) * a_chunk_bytes, 0ULL,
                            0ULL, static_cast<uint64_t>(mc) * c_chunk_bytes};
        uint64_t lens[4] = {a_chunk_bytes, b_half_bytes, b_half_bytes,
                            c_chunk_bytes};
        uint32_t acc[4] = {1U, 1U, 1U, 2U};
        if (ctx->hal.dispatch_async(xdna_ctx, kh_4k, bufs, offs, lens, acc, 4,
                                    0, &last_sig) != 0) {
          std::string err_msg =
              std::string("dense_prepacked dispatch_async failed: ") +
              ctx->hal.last_error();
          // Drain any in-flight XDNA2 DMA before returning so freed/reused BOs
          // cannot be overwritten asynchronously by the NPU.
          if (prev.valid) {
            (void)ctx->hal.wait_signal(xdna_ctx, prev.last_sig);
            prev.valid = false;
          }
          if (mc > 0 && last_sig != 0) {
            (void)ctx->hal.wait_signal(xdna_ctx, last_sig);
          }
          SetErr(err_msg);
          return -61;
        }
        ++total_disp;
      }
      int drc = drain_prev();
      if (drc != 0) return drc;
      prev.valid = true;
      prev.slot = slot;
      prev.n0_row = n0_row;
      prev.last_sig = last_sig;
    }
    int drc = drain_prev();
    if (drc != 0) return drc;
  }
  if (out_dispatches) *out_dispatches = total_disp;
  return 0;
}

}  // namespace

extern "C" {

int nc16_v7_run_dense_linear_npu_4k_prepacked(
    void* handle, uint32_t group_idx, const float* x_f32, uint32_t M,
    uint32_t K, uint32_t m_chunk, uint32_t n_tile, uint32_t k_chunk,
    uint32_t k_blk, void* kh_4k, const char* hal_so_path, void* xdna_ctx,
    float* y_out_f32, uint64_t* out_dispatches) {
  if (!handle || !x_f32 || !y_out_f32 || !kh_4k || !xdna_ctx) {
    SetErr("nc16_v7_run_dense_linear_npu_4k_prepacked: invalid arg");
    return -1;
  }
  auto* ctx = static_cast<V7RepackContext*>(handle);
  if (ctx->dense_active_slot < 0) {
    SetErr("nc16_v7_run_dense_linear_npu_4k_prepacked: no active prefetch");
    return -2;
  }
  auto& slot = ctx->dense_slot[ctx->dense_active_slot];
  if (group_idx >= slot.groups.size()) {
    SetErr("nc16_v7_run_dense_linear_npu_4k_prepacked: bad group index");
    return -3;
  }
  const auto& grp = slot.groups[group_idx];
  if (grp.K != K || grp.n_tile != n_tile || grp.k_chunk != k_chunk ||
      grp.k_blk != k_blk) {
    SetErr("nc16_v7_run_dense_linear_npu_4k_prepacked: plan mismatch");
    return -3;
  }
  if (!LoadXdnaHalSymbols(ctx, hal_so_path)) return -2;
  return RunDense4kPrepackedCore(
      ctx, grp, x_f32, M, m_chunk, kh_4k, xdna_ctx,
      [&](const uint16_t* c_ptr, uint32_t mc, uint32_t n0_row, uint32_t ki) {
        Unpack4kDenseCToF32Mt(ctx->pool.get(), c_ptr, M, grp.N_tot,
                              mc * m_chunk, m_chunk, n0_row, n_tile, ki > 0U,
                              y_out_f32);
      },
      out_dispatches);
}

int nc16_v7_run_dense_linear_npu_4k(
    void* handle, const char* const* weight_names, uint32_t n_weights,
    const float* x_f32, uint32_t M, uint32_t K, uint32_t m_chunk,
    uint32_t n_tile, uint32_t k_chunk, uint32_t k_blk, void* kh_4k,
    const char* hal_so_path, void* xdna_ctx, float* y_out_f32,
    uint64_t* out_dispatches) {
  if (!handle || !weight_names || n_weights == 0 || !x_f32 || !y_out_f32 ||
      !kh_4k || !xdna_ctx || (m_chunk % 128U) != 0U || (n_tile % 256U) != 0U ||
      (k_chunk % k_blk) != 0U) {
    SetErr("nc16_v7_run_dense_linear_npu_4k: invalid arg");
    return -1;
  }
  auto* ctx = static_cast<V7RepackContext*>(handle);
  if (!LoadXdnaHalSymbols(ctx, hal_so_path)) return -2;

  uint32_t N_tot = 0;
  for (uint32_t i = 0; i < n_weights; ++i) {
    uint32_t wn = 0, wk = 0;
    int rc = nc16_v7_dense_shape(handle, weight_names[i], &wn, &wk);
    if (rc != 0) return rc;
    if (wk != K) {
      SetErr("nc16_v7_run_dense_linear_npu_4k: K mismatch for " +
             std::string(weight_names[i]));
      return -3;
    }
    N_tot += wn;
  }

  const bool dense_prof =
      (std::getenv("NC16_DENSE_PROF") && std::getenv("NC16_DENSE_PROF")[0] == '1');
  const double dp_t0 = dense_prof ? NowSec() : 0.0;
  const size_t w_elems = static_cast<size_t>(N_tot) * K;
  if (ctx->dense_bf16_buf.size() < w_elems) {
    ctx->dense_bf16_buf.resize(w_elems);
  }
  size_t row_off = 0;
  for (uint32_t i = 0; i < n_weights; ++i) {
    uint32_t wn = 0, wk = 0;
    int rc = DecodeDenseBf16Internal(
        ctx, weight_names[i], ctx->dense_bf16_buf.data() + row_off * K,
        w_elems - row_off * K, &wn, &wk, nullptr, nullptr);
    if (rc != 0) return rc;
    row_off += wn;
  }
  const double dp_dec = dense_prof ? (NowSec() - dp_t0) : 0.0;
  double dp_pack_a = 0.0, dp_pack_b = 0.0, dp_wait = 0.0, dp_unpack_c = 0.0;

  const uint32_t M_pad = static_cast<uint32_t>(AlignUp(M, m_chunk));
  const uint32_t n_mc = M_pad / m_chunk;
  const uint32_t K_pad = static_cast<uint32_t>(AlignUp(K, k_chunk));
  const uint32_t n_kt = K_pad / k_chunk;
  const uint32_t n_nt = (N_tot + n_tile - 1U) / n_tile;

  const uint64_t a_chunk_bytes =
      static_cast<uint64_t>(m_chunk) * (k_chunk / 8U) * 9ULL;
  const uint64_t a_total_bytes = static_cast<uint64_t>(n_mc) * a_chunk_bytes;
  const uint64_t b_half_bytes =
      static_cast<uint64_t>(n_tile / 2U) * (k_chunk / 8U) * 9ULL;
  const uint64_t c_chunk_bytes =
      static_cast<uint64_t>(m_chunk) * n_tile * 2ULL;  // BF16!
  const uint64_t c_total_bytes = static_cast<uint64_t>(n_mc) * c_chunk_bytes;

  if (!EnsureDenseBo(ctx, xdna_ctx, ctx->dense_bo_a, ctx->dense_p_a,
                     ctx->dense_cap_a, a_total_bytes) ||
      !EnsureDenseBo(ctx, xdna_ctx, ctx->dense_bo_b[0], ctx->dense_p_b[0],
                     ctx->dense_cap_b[0], b_half_bytes) ||
      !EnsureDenseBo(ctx, xdna_ctx, ctx->dense_bo_b[1], ctx->dense_p_b[1],
                     ctx->dense_cap_b[1], b_half_bytes) ||
      !EnsureDenseBo(ctx, xdna_ctx, ctx->dense_bo_b2[0], ctx->dense_p_b2[0],
                     ctx->dense_cap_b2[0], b_half_bytes) ||
      !EnsureDenseBo(ctx, xdna_ctx, ctx->dense_bo_b2[1], ctx->dense_p_b2[1],
                     ctx->dense_cap_b2[1], b_half_bytes) ||
      !EnsureDenseBo(ctx, xdna_ctx, ctx->dense_bo_c[0], ctx->dense_p_c[0],
                     ctx->dense_cap_c[0], c_total_bytes) ||
      !EnsureDenseBo(ctx, xdna_ctx, ctx->dense_bo_c[1], ctx->dense_p_c[1],
                     ctx->dense_cap_c[1], c_total_bytes)) {
    return -4;
  }

  uint64_t total_disp = 0;
  for (uint32_t ki = 0; ki < n_kt; ++ki) {
    const uint32_t k0 = ki * k_chunk;
    const double t_pa0 = dense_prof ? NowSec() : 0.0;
    for (uint32_t mc = 0; mc < n_mc; ++mc) {
      Pack4kDenseAFromF32Mt(
          ctx->pool.get(), x_f32, M, K, mc * m_chunk, m_chunk, k0, k_chunk,
          k_blk,
          static_cast<uint8_t*>(ctx->dense_p_a) +
              static_cast<size_t>(mc) * a_chunk_bytes);
    }
    ctx->hal.flush_buffer(ctx->dense_bo_a, 0, a_total_bytes);
    if (dense_prof) dp_pack_a += NowSec() - t_pa0;

    struct PendingTile {
      bool valid = false;
      int slot = 0;
      uint32_t n0_row = 0;
      uint64_t last_sig = 0;
    } prev{};

    auto drain_prev = [&]() -> int {
      if (!prev.valid) return 0;
      const double tw0 = dense_prof ? NowSec() : 0.0;
      if (ctx->hal.wait_signal(xdna_ctx, prev.last_sig) != 0) {
        SetErr(std::string("dense_4k wait_signal failed: ") +
               ctx->hal.last_error());
        return -60;
      }
      if (dense_prof) dp_wait += NowSec() - tw0;
      const double tu0 = dense_prof ? NowSec() : 0.0;
      ctx->hal.invalidate_buffer(ctx->dense_bo_c[prev.slot], 0, c_total_bytes);
      const uint16_t* c_base =
          static_cast<const uint16_t*>(ctx->dense_p_c[prev.slot]);
      const size_t c_chunk_u16 = c_chunk_bytes / 2ULL;
      for (uint32_t mc = 0; mc < n_mc; ++mc) {
        Unpack4kDenseCToF32Mt(ctx->pool.get(), c_base + mc * c_chunk_u16, M,
                              N_tot, mc * m_chunk, m_chunk, prev.n0_row, n_tile,
                              (ki > 0U), y_out_f32);
      }
      if (dense_prof) dp_unpack_c += NowSec() - tu0;
      prev.valid = false;
      return 0;
    };

    for (uint32_t ni = 0; ni < n_nt; ++ni) {
      const int slot = static_cast<int>(ni & 1U);
      const uint32_t n0_row = ni * n_tile;
      const double tb0 = dense_prof ? NowSec() : 0.0;
      Pack4kDenseBFromBf16Mt(
          ctx->pool.get(), ctx->dense_bf16_buf.data(), N_tot, K, n0_row, n_tile,
          k0, k_chunk, k_blk, static_cast<uint8_t*>(ctx->dense_p_b[slot]),
          static_cast<uint8_t*>(ctx->dense_p_b2[slot]));
      ctx->hal.flush_buffer(ctx->dense_bo_b[slot], 0, b_half_bytes);
      ctx->hal.flush_buffer(ctx->dense_bo_b2[slot], 0, b_half_bytes);
      if (dense_prof) dp_pack_b += NowSec() - tb0;

      uint64_t last_sig = 0;
      for (uint32_t mc = 0; mc < n_mc; ++mc) {
        void* bufs[4] = {ctx->dense_bo_a, ctx->dense_bo_b[slot],
                         ctx->dense_bo_b2[slot], ctx->dense_bo_c[slot]};
        uint64_t offs[4] = {static_cast<uint64_t>(mc) * a_chunk_bytes, 0ULL,
                            0ULL, static_cast<uint64_t>(mc) * c_chunk_bytes};
        uint64_t lens[4] = {a_chunk_bytes, b_half_bytes, b_half_bytes,
                            c_chunk_bytes};
        uint32_t acc[4] = {1U, 1U, 1U, 2U};
        if (ctx->hal.dispatch_async(xdna_ctx, kh_4k, bufs, offs, lens, acc, 4,
                                    0, &last_sig) != 0) {
          std::string err_msg =
              std::string("dense_4k dispatch_async failed: ") +
              ctx->hal.last_error();
          if (prev.valid) {
            (void)ctx->hal.wait_signal(xdna_ctx, prev.last_sig);
            prev.valid = false;
          }
          if (mc > 0 && last_sig != 0) {
            (void)ctx->hal.wait_signal(xdna_ctx, last_sig);
          }
          SetErr(err_msg);
          return -61;
        }
        ++total_disp;
      }

      int drc = drain_prev();
      if (drc != 0) return drc;

      prev.valid = true;
      prev.slot = slot;
      prev.n0_row = n0_row;
      prev.last_sig = last_sig;
    }
    int drc = drain_prev();
    if (drc != 0) return drc;
  }

  if (dense_prof) {
    const double tot = NowSec() - dp_t0;
    fprintf(stderr,
            "[DENSE_PROF] %s M=%u N=%u K=%u tot=%.2fms dec=%.2f packA=%.2f "
            "packB=%.2f wait=%.2f unpC=%.2f\n",
            weight_names[0], M, N_tot, K, tot * 1e3, dp_dec * 1e3,
            dp_pack_a * 1e3, dp_pack_b * 1e3, dp_wait * 1e3,
            dp_unpack_c * 1e3);
  }
  if (out_dispatches) *out_dispatches = total_disp;
  return 0;
}

int nc16_v7_run_dense_linear_npu(
    void* handle, const char* const* weight_names, uint32_t n_weights,
    const float* x_f32, uint32_t M, uint32_t K, uint32_t m_chunk,
    uint32_t n_tile, uint32_t k_chunk, uint32_t k_blk, uint32_t n_groups,
    const uint32_t* group_n0, const uint32_t* group_nb,
    void* const* group_khs, const char* hal_so_path, void* xdna_ctx,
    float* y_out_f32, uint64_t* out_dispatches) {
  if (!handle || !weight_names || n_weights == 0 || !x_f32 || !y_out_f32 ||
      !group_n0 || !group_nb || !group_khs || n_groups == 0 || !xdna_ctx) {
    SetErr("nc16_v7_run_dense_linear_npu: invalid arg");
    return -1;
  }
  auto* ctx = static_cast<V7RepackContext*>(handle);
  if (!LoadXdnaHalSymbols(ctx, hal_so_path)) return -2;

  // 1. Compute total concatenated N_tot and verify K matches across all weights.
  uint32_t N_tot = 0;
  for (uint32_t i = 0; i < n_weights; ++i) {
    uint32_t wn = 0, wk = 0;
    int rc = nc16_v7_dense_shape(handle, weight_names[i], &wn, &wk);
    if (rc != 0) return rc;
    if (wk != K) {
      SetErr("nc16_v7_run_dense_linear_npu: K mismatch for " +
             std::string(weight_names[i]));
      return -3;
    }
    N_tot += wn;
  }

  // 2. Decode all dense weights directly into reusable persistent BF16 scratch!
  const size_t w_elems = static_cast<size_t>(N_tot) * K;
  if (ctx->dense_bf16_buf.size() < w_elems) {
    ctx->dense_bf16_buf.resize(w_elems);
  }
  size_t row_off = 0;
  for (uint32_t i = 0; i < n_weights; ++i) {
    uint32_t wn = 0, wk = 0;
    int rc = DecodeDenseBf16Internal(
        ctx, weight_names[i], ctx->dense_bf16_buf.data() + row_off * K,
        w_elems - row_off * K, &wn, &wk, nullptr, nullptr);
    if (rc != 0) return rc;
    row_off += wn;
  }

  // 3. Size & allocate persistent double-buffered XDNA BOs.
  const uint32_t M_pad = static_cast<uint32_t>(AlignUp(M, m_chunk));
  const uint32_t n_mc = M_pad / m_chunk;
  const uint32_t K_pad = static_cast<uint32_t>(AlignUp(K, k_chunk));
  const uint32_t n_kt = K_pad / k_chunk;

  const uint64_t a_chunk_bytes =
      static_cast<uint64_t>(m_chunk) * (k_chunk / 8U) * 9ULL;
  const uint64_t a_total_bytes = static_cast<uint64_t>(n_mc) * a_chunk_bytes;
  const uint64_t col_bytes =
      static_cast<uint64_t>(n_tile / 128U) * (k_chunk / 8U) * 144ULL;
  uint32_t max_nb = 1;
  for (uint32_t g = 0; g < n_groups; ++g) {
    if (group_nb[g] > max_nb) max_nb = group_nb[g];
  }
  const uint64_t b_max_bytes = 8ULL * max_nb * col_bytes;
  const uint64_t c_max_chunk_bytes =
      static_cast<uint64_t>(m_chunk) * (static_cast<uint64_t>(max_nb) * n_tile) *
      4ULL;
  const uint64_t c_max_total_bytes =
      static_cast<uint64_t>(n_mc) * c_max_chunk_bytes;

  if (!EnsureDenseBo(ctx, xdna_ctx, ctx->dense_bo_a, ctx->dense_p_a,
                     ctx->dense_cap_a, a_total_bytes) ||
      !EnsureDenseBo(ctx, xdna_ctx, ctx->dense_bo_b[0], ctx->dense_p_b[0],
                     ctx->dense_cap_b[0], b_max_bytes) ||
      !EnsureDenseBo(ctx, xdna_ctx, ctx->dense_bo_b[1], ctx->dense_p_b[1],
                     ctx->dense_cap_b[1], b_max_bytes) ||
      !EnsureDenseBo(ctx, xdna_ctx, ctx->dense_bo_c[0], ctx->dense_p_c[0],
                     ctx->dense_cap_c[0], c_max_total_bytes) ||
      !EnsureDenseBo(ctx, xdna_ctx, ctx->dense_bo_c[1], ctx->dense_p_c[1],
                     ctx->dense_cap_c[1], c_max_total_bytes)) {
    return -4;
  }

  // 4. Async-pipelined GEMM execution: outer ki, middle group g (double-buffered
  //    B & C so CPU pack/unpack overlaps NPU execution!), inner mc (reuses B!).
  uint64_t total_disp = 0;
  for (uint32_t ki = 0; ki < n_kt; ++ki) {
    const uint32_t k0 = ki * k_chunk;
    for (uint32_t mc = 0; mc < n_mc; ++mc) {
      PackLargeMAFromF32Mt(
          ctx->pool.get(), x_f32, M, K, mc * m_chunk, m_chunk, k0, k_chunk,
          k_blk,
          static_cast<uint8_t*>(ctx->dense_p_a) +
              static_cast<size_t>(mc) * a_chunk_bytes);
    }
    ctx->hal.flush_buffer(ctx->dense_bo_a, 0, a_total_bytes);

    struct PendingGroup {
      bool valid = false;
      int slot = 0;
      uint32_t ni0 = 0;
      uint32_t nb = 0;
      uint64_t c_chunk_bytes = 0;
      uint64_t last_sig = 0;
    } prev{};

    auto drain_prev = [&]() -> int {
      if (!prev.valid) return 0;
      if (ctx->hal.wait_signal(xdna_ctx, prev.last_sig) != 0) {
        SetErr(std::string("dense wait_signal failed: ") +
               ctx->hal.last_error());
        return -60;
      }
      ctx->hal.invalidate_buffer(ctx->dense_bo_c[prev.slot], 0,
                                 static_cast<uint64_t>(n_mc) *
                                     prev.c_chunk_bytes);
      const float* c_base =
          static_cast<const float*>(ctx->dense_p_c[prev.slot]);
      const size_t c_chunk_floats = prev.c_chunk_bytes / 4ULL;
      for (uint32_t mc = 0; mc < n_mc; ++mc) {
        UnpackLargeMCToF32Mt(ctx->pool.get(), c_base + mc * c_chunk_floats, M,
                             N_tot, mc * m_chunk, m_chunk, prev.ni0, prev.nb,
                             n_tile, (ki > 0U), y_out_f32);
      }
      prev.valid = false;
      return 0;
    };

    for (uint32_t g = 0; g < n_groups; ++g) {
      const int slot = static_cast<int>(g & 1U);
      const uint32_t ni0 = group_n0[g];
      const uint32_t nb = group_nb[g];
      const uint64_t b_bytes = 8ULL * nb * col_bytes;
      const uint64_t c_chunk_bytes =
          static_cast<uint64_t>(m_chunk) *
          (static_cast<uint64_t>(nb) * n_tile) * 4ULL;

      // Pack B for group g into dense_bo_b[slot] while NPU runs group g-1!
      PackLargeMBFromBf16Mt(ctx->pool.get(), ctx->dense_bf16_buf.data(), N_tot,
                            K, ni0, nb, n_tile, k0, k_chunk, k_blk,
                            static_cast<uint8_t*>(ctx->dense_p_b[slot]));
      ctx->hal.flush_buffer(ctx->dense_bo_b[slot], 0, b_bytes);

      uint64_t last_sig = 0;
      for (uint32_t mc = 0; mc < n_mc; ++mc) {
        void* bufs[3] = {ctx->dense_bo_a, ctx->dense_bo_b[slot],
                         ctx->dense_bo_c[slot]};
        uint64_t offs[3] = {static_cast<uint64_t>(mc) * a_chunk_bytes, 0ULL,
                            static_cast<uint64_t>(mc) * c_chunk_bytes};
        uint64_t lens[3] = {a_chunk_bytes, b_bytes, c_chunk_bytes};
        uint32_t acc[3] = {1U, 1U, 2U};
        if (ctx->hal.dispatch_async(xdna_ctx, group_khs[g], bufs, offs, lens,
                                    acc, 3, 0, &last_sig) != 0) {
          SetErr(std::string("dense dispatch_async failed: ") +
                 ctx->hal.last_error());
          return -61;
        }
        ++total_disp;
      }

      // Now unpack group g-1 while NPU executes group g!
      int drc = drain_prev();
      if (drc != 0) return drc;

      prev.valid = true;
      prev.slot = slot;
      prev.ni0 = ni0;
      prev.nb = nb;
      prev.c_chunk_bytes = c_chunk_bytes;
      prev.last_sig = last_sig;
    }
    int drc = drain_prev();
    if (drc != 0) return drc;
  }

  if (out_dispatches) *out_dispatches = total_disp;
  return 0;
}

int nc16_v7_read_embeddings_f32(void* handle, const int32_t* token_ids,
                                uint32_t n_tokens, float* out_f32) {
  if (!handle || !token_ids || !out_f32) return -1;
  auto* ctx = static_cast<V7RepackContext*>(handle);
  const uint32_t cols = ctx->hdr.embed_cols;
  const uint64_t base_off = ctx->hdr.embed_offset;
  const uint64_t stride = ctx->hdr.embed_row_stride;
  std::atomic<int> err{0};
  ctx->pool->ParallelFor(n_tokens, [&](size_t t) {
    if (err.load(std::memory_order_relaxed) != 0) return;
    const uint32_t tid = static_cast<uint32_t>(token_ids[t]);
    if (tid >= ctx->hdr.embed_rows) {
      err.store(-2);
      return;
    }
    uint16_t row_bf16[3072];
    const uint64_t off = base_off + static_cast<uint64_t>(tid) * stride;
    if (PreadAll(ctx->fd, off, row_bf16, static_cast<size_t>(cols) * 2U) != 0) {
      err.store(-3);
      return;
    }
    float* dst = out_f32 + t * cols;
    for (uint32_t c = 0; c < cols; ++c) dst[c] = Bf16ToF32(row_bf16[c]);
  });
  return err.load();
}

int nc16_v7_decode_dense_bf16(void* handle, const char* tensor_name,
                              uint16_t* dst_bf16, size_t max_elems,
                              uint32_t* out_n, uint32_t* out_k) {
  if (!handle || !tensor_name || !dst_bf16) return -1;
  auto* ctx = static_cast<V7RepackContext*>(handle);
  return DecodeDenseBf16Internal(ctx, tensor_name, dst_bf16, max_elems, out_n,
                                 out_k, nullptr, nullptr);
}

int nc16_v7_decode_dense_f32(void* handle, const char* tensor_name,
                             float* dst_f32, size_t max_elems, uint32_t* out_n,
                             uint32_t* out_k) {
  if (!handle || !tensor_name || !dst_f32) return -1;
  auto* ctx = static_cast<V7RepackContext*>(handle);
  auto it = ctx->dense_map.find(tensor_name);
  if (it == ctx->dense_map.end()) {
    SetErr(std::string("dense tensor not found: ") + tensor_name);
    return -10;
  }
  const nc16_tensor_desc_t& td = ctx->dense_toc[it->second];
  const uint32_t N = td.shape[0];
  const uint32_t K = (td.ndim >= 2) ? td.shape[1] : 1U;
  const size_t total_elems = static_cast<size_t>(N) * K;
  if (total_elems > max_elems) return -11;

  bool was_f32_raw = false;
  if (td.codec == NC16_CODEC_RAW && td.dtype == NC16_DTYPE_F32) {
    return DecodeDenseBf16Internal(ctx, tensor_name, nullptr, max_elems, out_n,
                                   out_k, &was_f32_raw, dst_f32);
  }
  std::vector<uint16_t> tmp_bf16(total_elems);
  int rc = DecodeDenseBf16Internal(ctx, tensor_name, tmp_bf16.data(),
                                   total_elems, out_n, out_k, &was_f32_raw,
                                   nullptr);
  if (rc != 0) return rc;
  ctx->pool->ParallelFor(N, [&](size_t r) {
    const uint16_t* s = tmp_bf16.data() + r * K;
    float* d = dst_f32 + r * K;
    for (uint32_t c = 0; c < K; ++c) d[c] = Bf16ToF32(s[c]);
  });
  return 0;
}

int nc16_v7_decode_expert_repack(void* handle, uint32_t moe_idx,
                                 uint32_t expert_idx, uint8_t* w1_ebs8_out,
                                 uint8_t* w2_ebs16_out) {
  if (!handle || !w1_ebs8_out || !w2_ebs16_out) return -1;
  auto* ctx = static_cast<V7RepackContext*>(handle);
  const uint32_t key = (moe_idx << 16) | expert_idx;
  auto it = ctx->expert_map.find(key);
  if (it == ctx->expert_map.end()) {
    SetErr("expert not in TOC");
    return -2;
  }
  const nc16_expert_desc_t& ed = ctx->expert_toc[it->second];
  std::vector<uint8_t> slab(ed.slab_bytes);
  if (PreadAll(ctx->fd, ed.file_offset, slab.data(), ed.slab_bytes) != 0) {
    SetErr("pread expert slab failed");
    return -3;
  }
  int rc = DecodeV7ExpertSlabSingleThread(ctx, slab.data(), ed.slab_bytes,
                                          w1_ebs8_out, w2_ebs16_out);
  if (rc != 0) {
    SetErr("DecodeV7ExpertSlab failed rc=" + std::to_string(rc));
  }
  return rc;
}

int nc16_v7_run_moe_layer_npu(
    void* handle, uint32_t moe_idx, const int32_t* topk_ids,
    const float* topk_weights, uint32_t n_tokens, uint32_t topk,
    const float* h_lat_f32, float* routed_sum_out, const char* hal_so_path,
    void* xdna_ctx, void* kh_w1, void* kh_w2,
    nc16_v7_moe_layer_stats_t* out_stats) {
  if (!handle || !topk_ids || !topk_weights || !h_lat_f32 || !routed_sum_out ||
      !xdna_ctx || !kh_w1 || !kh_w2) {
    SetErr("nc16_v7_run_moe_layer_npu: null arg");
    return -1;
  }
  auto* ctx = static_cast<V7RepackContext*>(handle);
  if (!LoadXdnaHalSymbols(ctx, hal_so_path)) return -2;

  const double t_wall0 = NowSec();
  std::memset(routed_sum_out, 0, static_cast<size_t>(n_tokens) * 768U * 4U);

  // 1. Bucket tokens per expert and sort active experts by NVMe file_offset!
  struct TokRef {
    uint32_t tok;
    float weight;
  };
  struct ExpertJob {
    uint32_t eid;
    uint64_t file_offset;
    uint32_t slab_bytes;
    std::vector<TokRef> refs;
  };
  std::vector<std::vector<TokRef>> buckets(ctx->hdr.n_experts);
  for (uint32_t t = 0; t < n_tokens; ++t) {
    for (uint32_t k = 0; k < topk; ++k) {
      const int32_t eid = topk_ids[static_cast<size_t>(t) * topk + k];
      if (eid >= 0 && static_cast<uint32_t>(eid) < ctx->hdr.n_experts) {
        buckets[static_cast<uint32_t>(eid)].push_back(
            {t, topk_weights[static_cast<size_t>(t) * topk + k]});
      }
    }
  }
  std::vector<ExpertJob> jobs;
  jobs.reserve(512);
  for (uint32_t eid = 0; eid < ctx->hdr.n_experts; ++eid) {
    if (buckets[eid].empty()) continue;
    auto it = ctx->expert_map.find((moe_idx << 16) | eid);
    if (it == ctx->expert_map.end()) {
      SetErr("missing expert in TOC");
      return -3;
    }
    const auto& ed = ctx->expert_toc[it->second];
    jobs.push_back(
        {eid, ed.file_offset, ed.slab_bytes, std::move(buckets[eid])});
  }
  std::sort(jobs.begin(), jobs.end(),
            [](const ExpertJob& a, const ExpertJob& b) {
              return a.file_offset < b.file_offset;
            });

  if (jobs.empty()) {
    if (out_stats) std::memset(out_stats, 0, sizeof(*out_stats));
    return 0;
  }

  // Ensure persistent zero-memcpy XDNA BO ring + ping-pong activation BOs!
  if (!EnsureMoeBos(ctx, xdna_ctx)) return -4;

  constexpr uint64_t kHBytes = 55296ULL;
  constexpr uint64_t kW1Bytes = NC16_V7_NPU_W1_EBS8_BYTES;
  constexpr uint64_t kW2Bytes = NC16_V7_NPU_W2_EBS16_BYTES;
  constexpr uint64_t kQex12Bytes = 4ULL * 8ULL * 11264ULL;
  constexpr uint64_t kQexBytes = 4ULL * 8ULL * 5632ULL;
  constexpr uint64_t kYBytes = 64ULL * 768ULL * 4ULL;

  // Prime NVMe page readahead for first 16 LBA-sorted active experts
  const size_t init_ra = std::min<size_t>(16U, jobs.size());
  for (size_t ri = 0; ri < init_ra; ++ri) {
    (void)::posix_fadvise(ctx->fd, static_cast<off_t>(jobs[ri].file_offset),
                          static_cast<off_t>(jobs[ri].slab_bytes),
                          POSIX_FADV_WILLNEED);
  }

  // 2. Overlapped 16-thread zero-memcpy producer -> XDNA BO ring -> async NPU!
  enum SlotState { kFree = 0, kFilling = 1, kReady = 2 };
  struct RingMeta {
    int state = kFree;
    size_t job_idx = 0;
  };
  RingMeta ring[kMoeRingSlots];
  std::mutex ring_mu;
  std::condition_variable cv_prod;
  std::condition_variable cv_cons;
  std::atomic<size_t> next_job{0};
  std::atomic<int> prod_err{0};
  std::atomic<uint64_t> bytes_read_tot{0};

  const int n_prod = std::max(
      1, std::min<int>(16, std::min<int>(ctx->pool->NumThreads(),
                                         static_cast<int>(jobs.size()))));
  std::vector<std::thread> producers;
  producers.reserve(static_cast<size_t>(n_prod));
  for (int ti = 0; ti < n_prod; ++ti) {
    producers.emplace_back([&]() {
      std::vector<uint8_t> slab_buf;
      while (prod_err.load(std::memory_order_relaxed) == 0) {
        size_t j = next_job.fetch_add(1, std::memory_order_relaxed);
        if (j >= jobs.size()) break;

        // Sliding readahead window 16 experts ahead in LBA order
        if (j + 16U < jobs.size()) {
          (void)::posix_fadvise(
              ctx->fd, static_cast<off_t>(jobs[j + 16U].file_offset),
              static_cast<off_t>(jobs[j + 16U].slab_bytes),
              POSIX_FADV_WILLNEED);
        }

        // Claim a free XDNA BO ring slot
        int slot = -1;
        {
          std::unique_lock<std::mutex> lk(ring_mu);
          cv_prod.wait(lk, [&]() {
            if (prod_err.load(std::memory_order_relaxed) != 0) return true;
            for (int s = 0; s < kMoeRingSlots; ++s) {
              if (ring[s].state == kFree) {
                ring[s].state = kFilling;
                ring[s].job_idx = j;
                slot = s;
                return true;
              }
            }
            return false;
          });
        }
        if (slot < 0) break;

        const auto& job = jobs[j];
        if (slab_buf.size() < job.slab_bytes) slab_buf.resize(job.slab_bytes);
        int rc = PreadAll(ctx->fd, job.file_offset, slab_buf.data(),
                          job.slab_bytes);
        (void)::posix_fadvise(ctx->fd, static_cast<off_t>(job.file_offset),
                              static_cast<off_t>(job.slab_bytes),
                              POSIX_FADV_DONTNEED);
        if (rc == 0) {
          bytes_read_tot.fetch_add(job.slab_bytes, std::memory_order_relaxed);
          uint8_t* w1_dst = static_cast<uint8_t*>(ctx->moe_p_w1[slot]);
          uint8_t* w2_dst = static_cast<uint8_t*>(ctx->moe_p_w2[slot]);
          rc = DecodeV7ExpertSlabSingleThread(ctx, slab_buf.data(),
                                              job.slab_bytes, w1_dst, w2_dst);
          if (rc == 0) {
            // Flush BOs right here in parallel on the producer thread!
            ctx->hal.flush_buffer(ctx->moe_b_w1[slot], 0, kW1Bytes);
            ctx->hal.flush_buffer(ctx->moe_b_w2[slot], 0, kW2Bytes);
          }
        }
        if (rc != 0) {
          prod_err.store(rc);
          cv_cons.notify_all();
          cv_prod.notify_all();
          break;
        }
        {
          std::lock_guard<std::mutex> lk(ring_mu);
          ring[slot].state = kReady;
        }
        cv_cons.notify_one();
      }
    });
  }

  // 3. Consumer on main thread: 2-stage async pipelined XDNA2 MoE runner!
  //    Overlaps kh_w1(item i+1) || kh_w2_p1/p2(item i) || UnpackMoeY(item i-1)!
  struct BatchItem {
    bool valid = false;
    int slot = -1;
    size_t job_idx = 0;
    size_t b0 = 0;
    uint32_t n_real = 0;
    bool is_last_batch = false;
  };
  size_t claimed_jobs = 0;
  int cur_job_slot = -1;
  size_t cur_job_idx = 0;
  size_t cur_job_b0 = 0;
  int cons_err = 0;

  auto next_item = [&]() -> BatchItem {
    BatchItem it{};
    if (cons_err != 0) return it;
    if (cur_job_slot < 0) {
      if (claimed_jobs >= jobs.size()) return it;
      int slot = -1;
      size_t j = 0;
      {
        std::unique_lock<std::mutex> lk(ring_mu);
        cv_cons.wait(lk, [&]() {
          if (prod_err.load(std::memory_order_relaxed) != 0) return true;
          for (int s = 0; s < kMoeRingSlots; ++s) {
            if (ring[s].state == kReady) {
              slot = s;
              j = ring[s].job_idx;
              ring[s].state = kFilling;  // in-use by consumer until released
              return true;
            }
          }
          return false;
        });
      }
      if (slot < 0) {
        cons_err = prod_err.load();
        return it;
      }
      ++claimed_jobs;
      cur_job_slot = slot;
      cur_job_idx = j;
      cur_job_b0 = 0;
    }
    const size_t B = jobs[cur_job_idx].refs.size();
    const size_t b0 = cur_job_b0;
    const size_t b1 = std::min(B, b0 + 64U);
    it.valid = true;
    it.slot = cur_job_slot;
    it.job_idx = cur_job_idx;
    it.b0 = b0;
    it.n_real = static_cast<uint32_t>(b1 - b0);
    it.is_last_batch = (b1 >= B);
    if (it.is_last_batch) {
      cur_job_slot = -1;
    } else {
      cur_job_b0 = b1;
    }
    return it;
  };

  auto release_slot = [&](int slot) {
    if (slot < 0) return;
    {
      std::lock_guard<std::mutex> lk(ring_mu);
      ring[slot].state = kFree;
    }
    cv_prod.notify_one();
  };

  alignas(64) float h_tile[64U * 768U];
  alignas(64) float y_tile[64U * 768U];
  uint32_t total_batches = 0;
  uint32_t pass2_dispatches = 0;
  const double t_npu0 = NowSec();

  auto submit_w1 = [&](const BatchItem& it, int buf_idx,
                       uint64_t* out_sig) -> bool {
    const auto& refs = jobs[it.job_idx].refs;
    std::memset(h_tile, 0, sizeof(h_tile));
    for (uint32_t bi = 0; bi < it.n_real; ++bi) {
      const uint32_t tok = refs[it.b0 + bi].tok;
      std::memcpy(h_tile + static_cast<size_t>(bi) * 768U,
                  h_lat_f32 + static_cast<size_t>(tok) * 768U,
                  768U * sizeof(float));
    }
    PackDense64x768(h_tile, static_cast<uint8_t*>(ctx->moe_p_h[buf_idx]));
    ctx->hal.flush_buffer(ctx->moe_b_h[buf_idx], 0, kHBytes);
    void* bufs1[3] = {ctx->moe_b_h[buf_idx], ctx->moe_b_w1[it.slot],
                      ctx->moe_b_q12[buf_idx]};
    uint64_t offs1[3] = {0, 0, 0};
    uint64_t lens1[3] = {kHBytes, kW1Bytes, kQex12Bytes};
    uint32_t acc1[3] = {1, 1, 2};
    if (ctx->hal.dispatch_async(xdna_ctx, kh_w1, bufs1, offs1, lens1, acc1, 3,
                                0, out_sig) != 0) {
      SetErr(std::string("kh_w1 dispatch_async failed: ") +
             ctx->hal.last_error());
      cons_err = -60;
      return false;
    }
    return true;
  };

  struct PendingW2 {
    bool valid = false;
    int buf_idx = 0;
    uint64_t sig_w2 = 0;
    bool has_ov = false;
    BatchItem item{};
  } prev_w2{};

  auto drain_prev_w2 = [&]() -> bool {
    if (!prev_w2.valid) return true;
    if (ctx->hal.wait_signal(xdna_ctx, prev_w2.sig_w2) != 0) {
      SetErr(std::string("kh_w2 wait_signal failed: ") +
             ctx->hal.last_error());
      cons_err = -63;
      return false;
    }
    ctx->hal.invalidate_buffer(ctx->moe_b_y1[prev_w2.buf_idx], 0, kYBytes);
    UnpackMoeY(static_cast<const float*>(ctx->moe_p_y1[prev_w2.buf_idx]),
               y_tile, prev_w2.item.n_real, false);
    if (prev_w2.has_ov) {
      ctx->hal.invalidate_buffer(ctx->moe_b_y2[prev_w2.buf_idx], 0, kYBytes);
      UnpackMoeY(static_cast<const float*>(ctx->moe_p_y2[prev_w2.buf_idx]),
                 y_tile, prev_w2.item.n_real, true);
    }
    const auto& refs = jobs[prev_w2.item.job_idx].refs;
    for (uint32_t bi = 0; bi < prev_w2.item.n_real; ++bi) {
      const uint32_t tok = refs[prev_w2.item.b0 + bi].tok;
      const float wt = refs[prev_w2.item.b0 + bi].weight;
      const float* src = y_tile + static_cast<size_t>(bi) * 768U;
      float* dst = routed_sum_out + static_cast<size_t>(tok) * 768U;
      for (uint32_t c = 0; c < 768U; ++c) dst[c] += wt * src[c];
    }
    if (prev_w2.item.is_last_batch) {
      release_slot(prev_w2.item.slot);
    }
    prev_w2.valid = false;
    return true;
  };

  BatchItem cur_it = next_item();
  uint64_t sig_w1[2] = {0, 0};
  int cur_buf = 0;
  if (cur_it.valid && cons_err == 0) {
    submit_w1(cur_it, cur_buf, &sig_w1[cur_buf]);
  }

  while (cur_it.valid && cons_err == 0) {
    const int nxt_buf = cur_buf ^ 1;
    BatchItem nxt_it = next_item();
    if (nxt_it.valid && cons_err == 0) {
      if (!submit_w1(nxt_it, nxt_buf, &sig_w1[nxt_buf])) break;
    }

    // Wait for cur_it's w1 -> SplitQex12 -> queue w2 pass1 (+ optional pass2)
    if (ctx->hal.wait_signal(xdna_ctx, sig_w1[cur_buf]) != 0) {
      SetErr(std::string("kh_w1 wait_signal failed: ") +
             ctx->hal.last_error());
      cons_err = -61;
      break;
    }
    ctx->hal.invalidate_buffer(ctx->moe_b_q12[cur_buf], 0, kQex12Bytes);
    const bool has_ov = SplitQex12Buffer(
        static_cast<const uint8_t*>(ctx->moe_p_q12[cur_buf]),
        static_cast<uint8_t*>(ctx->moe_p_q1[cur_buf]),
        static_cast<uint8_t*>(ctx->moe_p_q2[cur_buf]));
    ctx->hal.flush_buffer(ctx->moe_b_q1[cur_buf], 0, kQexBytes);
    if (has_ov) ctx->hal.flush_buffer(ctx->moe_b_q2[cur_buf], 0, kQexBytes);

    uint64_t sig_w2_cur = 0;
    void* bufs2a[3] = {ctx->moe_b_w2[cur_it.slot], ctx->moe_b_q1[cur_buf],
                       ctx->moe_b_y1[cur_buf]};
    uint64_t offs2[3] = {0, 0, 0};
    uint64_t lens2[3] = {kW2Bytes, kQexBytes, kYBytes};
    uint32_t acc2[3] = {1, 1, 2};
    if (ctx->hal.dispatch_async(xdna_ctx, kh_w2, bufs2a, offs2, lens2, acc2, 3,
                                0, &sig_w2_cur) != 0) {
      SetErr(std::string("kh_w2 pass1 dispatch_async failed: ") +
             ctx->hal.last_error());
      cons_err = -62;
      break;
    }
    ++total_batches;
    if (has_ov) {
      void* bufs2b[3] = {ctx->moe_b_w2[cur_it.slot], ctx->moe_b_q2[cur_buf],
                         ctx->moe_b_y2[cur_buf]};
      if (ctx->hal.dispatch_async(xdna_ctx, kh_w2, bufs2b, offs2, lens2, acc2,
                                  3, 0, &sig_w2_cur) != 0) {
        SetErr(std::string("kh_w2 pass2 dispatch_async failed: ") +
               ctx->hal.last_error());
        cons_err = -62;
        break;
      }
      ++pass2_dispatches;
    }

    // Drain previous w2 while NPU runs nxt_it's w1 and cur_it's w2!
    if (!drain_prev_w2()) break;

    prev_w2.valid = true;
    prev_w2.buf_idx = cur_buf;
    prev_w2.sig_w2 = sig_w2_cur;
    prev_w2.has_ov = has_ov;
    prev_w2.item = cur_it;

    cur_it = nxt_it;
    cur_buf = nxt_buf;
  }
  if (cons_err == 0) {
    drain_prev_w2();
  }
  const double npu_pipe_sec = NowSec() - t_npu0;

  if (cons_err != 0) {
    prod_err.store(cons_err);
    cv_prod.notify_all();
  }
  for (auto& th : producers) {
    if (th.joinable()) th.join();
  }

  if (cons_err != 0) return cons_err;
  if (prod_err.load() != 0) {
    SetErr("MoE producer decode error rc=" + std::to_string(prod_err.load()));
    return prod_err.load();
  }
  if (out_stats) {
    const double wall = NowSec() - t_wall0;
    out_stats->active_experts = static_cast<uint32_t>(jobs.size());
    out_stats->total_batches = total_batches;
    out_stats->pass2_dispatches = pass2_dispatches;
    out_stats->bytes_read = bytes_read_tot.load();
    out_stats->npu_exec_sec = npu_pipe_sec;
    out_stats->io_repack_sec = std::max(0.0, wall - npu_pipe_sec);
    out_stats->wall_sec = wall;
  }
  return 0;
}

void nc16_v7_moe_prefetch_cancel(void* handle) {
  if (!handle) return;
  auto* ctx = static_cast<V7RepackContext*>(handle);
  ctx->JoinPrefetchIfActive();
}

int nc16_v7_moe_prefetch_start(
    void* handle, uint32_t moe_idx, const int32_t* topk_ids,
    const float* topk_weights, uint32_t n_tokens, uint32_t topk,
    const char* hal_so_path, void* xdna_ctx) {
  if (!handle || !topk_ids || !topk_weights || !xdna_ctx) {
    SetErr("nc16_v7_moe_prefetch_start: null arg");
    return -1;
  }
  auto* ctx = static_cast<V7RepackContext*>(handle);
  ctx->JoinPrefetchIfActive();
  if (!LoadXdnaHalSymbols(ctx, hal_so_path)) return -2;
  if (!EnsureMoeFastBos(ctx, xdna_ctx)) return -4;
  if (!EnsureMoeIoBufs(ctx)) return -5;

  if (!ctx->moe_pf) ctx->moe_pf = std::make_unique<MoePrefetchState>();
  auto& pf = *ctx->moe_pf;
  pf.t_start = NowSec();
  pf.n_tokens = n_tokens;
  pf.jobs.clear();
  pf.err.store(0);
  pf.cancel.store(false);
  pf.bytes_read.store(0);
  pf.prof_dec_us.store(0);
  pf.prof_flush_us.store(0);
  pf.prof_io_wait_us.store(0);
  pf.prof_ring_wait_us.store(0);
  pf.io_wall_sec = 0.0;
  pf.io_eof = false;
  pf.free_io_slots.clear();
  pf.ready_slabs.clear();
  for (int i = 0; i < kMoeIoSlots; ++i) pf.free_io_slots.push_back(i);
  for (int s = 0; s < kMoeRingSlots; ++s) {
    pf.ring_state[s] = MoePrefetchState::kFree;
    pf.ring_job[s] = 0;
  }

  std::vector<std::vector<MoeTokRef>> buckets(ctx->hdr.n_experts);
  for (uint32_t t = 0; t < n_tokens; ++t) {
    for (uint32_t k = 0; k < topk; ++k) {
      const int32_t eid = topk_ids[static_cast<size_t>(t) * topk + k];
      if (eid >= 0 && static_cast<uint32_t>(eid) < ctx->hdr.n_experts) {
        buckets[static_cast<uint32_t>(eid)].push_back(
            {t, topk_weights[static_cast<size_t>(t) * topk + k]});
      }
    }
  }
  pf.jobs.reserve(512);
  for (uint32_t eid = 0; eid < ctx->hdr.n_experts; ++eid) {
    if (buckets[eid].empty()) continue;
    auto it = ctx->expert_map.find((moe_idx << 16) | eid);
    if (it == ctx->expert_map.end()) {
      SetErr("missing expert in TOC");
      return -3;
    }
    const auto& ed = ctx->expert_toc[it->second];
    pf.jobs.push_back(
        {eid, ed.file_offset, ed.slab_bytes, std::move(buckets[eid])});
  }
  std::sort(pf.jobs.begin(), pf.jobs.end(),
            [](const MoeExpertJob& a, const MoeExpertJob& b) {
              return a.file_offset < b.file_offset;
            });
  if (pf.jobs.empty()) {
    pf.active = false;
    return 0;
  }

  pf.active = true;
  const bool use_direct = (ctx->fd_direct >= 0);
  const int io_fd = use_direct ? ctx->fd_direct : ctx->fd;

  // Dedicated io_uring O_DIRECT reader thread (QD=24 -> 5.5-6.3 GB/s NVMe!)
  pf.io_thread = std::thread([ctx, &pf, use_direct, io_fd]() {
    struct io_uring ring {};
    const bool have_uring = (io_uring_queue_init(64, &ring, 0) == 0);
    struct InflightMeta {
      size_t job_idx = 0;
      uint32_t lead = 0;
      uint32_t slab_bytes = 0;
      size_t rd_len = 0;
      uint64_t off_a = 0;
    };
    InflightMeta meta[kMoeIoSlots] = {};
    constexpr int kMaxQd = 24;
    int inflight = 0;
    size_t next_j = 0;

    auto wait_one_cqe = [&]() -> bool {
      struct io_uring_cqe* cqe = nullptr;
      int wrc = io_uring_wait_cqe(&ring, &cqe);
      if (wrc < 0) {
        pf.err.store(wrc);
        return false;
      }
      const int io_slot = static_cast<int>(io_uring_cqe_get_data64(cqe));
      const int res = cqe->res;
      io_uring_cqe_seen(&ring, cqe);
      --inflight;
      const auto& m = meta[io_slot];
      if (res < 0 || static_cast<size_t>(res) < m.lead + m.slab_bytes) {
        // Retry synchronous fallback on short read
        int prc = PreadAll(io_fd, m.off_a, ctx->moe_io_bufs[io_slot], m.rd_len);
        if (prc != 0) {
          pf.err.store(prc);
          return false;
        }
      }
      std::memset(ctx->moe_io_bufs[io_slot] + m.lead + m.slab_bytes, 0, 16);
      pf.bytes_read.fetch_add(m.slab_bytes, std::memory_order_relaxed);
      {
        std::lock_guard<std::mutex> lk(pf.io_mu);
        pf.ready_slabs.push_back({m.job_idx, io_slot, m.lead, m.slab_bytes});
      }
      pf.cv_io_ready.notify_one();
      return true;
    };

    if (have_uring) {
      while ((next_j < pf.jobs.size() || inflight > 0) &&
             pf.err.load(std::memory_order_relaxed) == 0 &&
             !pf.cancel.load(std::memory_order_relaxed)) {
        int submitted = 0;
        while (next_j < pf.jobs.size() && inflight < kMaxQd) {
          int io_slot = -1;
          {
            std::unique_lock<std::mutex> lk(pf.io_mu);
            if (inflight == 0) {
              pf.cv_io_free.wait(lk, [&]() {
                return !pf.free_io_slots.empty() ||
                       pf.err.load(std::memory_order_relaxed) != 0 ||
                       pf.cancel.load(std::memory_order_relaxed);
              });
            }
            if (!pf.free_io_slots.empty()) {
              io_slot = pf.free_io_slots.front();
              pf.free_io_slots.pop_front();
            }
          }
          if (io_slot < 0) break;
          if (pf.err.load(std::memory_order_relaxed) != 0 ||
              pf.cancel.load(std::memory_order_relaxed)) {
            break;
          }
          const auto& job = pf.jobs[next_j];
          const uint64_t off_a =
              use_direct ? (job.file_offset & ~4095ULL) : job.file_offset;
          const uint32_t lead =
              static_cast<uint32_t>(job.file_offset - off_a);
          const size_t rd_len =
              use_direct
                  ? static_cast<size_t>(AlignUp(lead + job.slab_bytes, 4096ULL))
                  : static_cast<size_t>(job.slab_bytes);
          if (rd_len + 64U > ctx->moe_io_caps[io_slot]) {
            void* np = nullptr;
            if (posix_memalign(&np, 4096, rd_len + 64U) != 0 || !np) {
              pf.err.store(-ENOMEM);
              break;
            }
            std::free(ctx->moe_io_bufs[io_slot]);
            ctx->moe_io_bufs[io_slot] = static_cast<uint8_t*>(np);
            ctx->moe_io_caps[io_slot] = rd_len + 64U;
          }
          struct io_uring_sqe* sqe = io_uring_get_sqe(&ring);
          if (!sqe) {
            io_uring_submit(&ring);
            sqe = io_uring_get_sqe(&ring);
          }
          meta[io_slot] = {next_j, lead, job.slab_bytes, rd_len, off_a};
          io_uring_prep_read(sqe, io_fd, ctx->moe_io_bufs[io_slot],
                             static_cast<unsigned>(rd_len), off_a);
          io_uring_sqe_set_data64(sqe, static_cast<uint64_t>(io_slot));
          ++inflight;
          ++submitted;
          ++next_j;
        }
        if (submitted > 0) {
          io_uring_submit(&ring);
        }
        // Reap all already-completed CQEs without blocking; if none ready and
        // we can't submit more, block for 1 CQE.
        int reaped = 0;
        struct io_uring_cqe* cqe = nullptr;
        while (inflight > 0 && io_uring_peek_cqe(&ring, &cqe) == 0 && cqe) {
          const int io_slot = static_cast<int>(io_uring_cqe_get_data64(cqe));
          const int res = cqe->res;
          io_uring_cqe_seen(&ring, cqe);
          --inflight;
          ++reaped;
          const auto& m = meta[io_slot];
          if (res < 0 || static_cast<size_t>(res) < m.lead + m.slab_bytes) {
            int prc =
                PreadAll(io_fd, m.off_a, ctx->moe_io_bufs[io_slot], m.rd_len);
            if (prc != 0) {
              pf.err.store(prc);
              break;
            }
          }
          std::memset(ctx->moe_io_bufs[io_slot] + m.lead + m.slab_bytes, 0, 16);
          pf.bytes_read.fetch_add(m.slab_bytes, std::memory_order_relaxed);
          {
            std::lock_guard<std::mutex> lk(pf.io_mu);
            pf.ready_slabs.push_back({m.job_idx, io_slot, m.lead, m.slab_bytes});
          }
          pf.cv_io_ready.notify_one();
        }
        if (reaped == 0 && inflight > 0 &&
            pf.err.load(std::memory_order_relaxed) == 0 &&
            !pf.cancel.load(std::memory_order_relaxed)) {
          if (!wait_one_cqe()) break;
        }
      }
      while (inflight > 0) {
        struct io_uring_cqe* cqe = nullptr;
        if (io_uring_wait_cqe(&ring, &cqe) < 0) break;
        io_uring_cqe_seen(&ring, cqe);
        --inflight;
      }
      io_uring_queue_exit(&ring);
    } else {
      // Fallback blocking pread if io_uring_queue_init fails
      for (size_t j = 0; j < pf.jobs.size(); ++j) {
        if (pf.err.load(std::memory_order_relaxed) != 0 ||
            pf.cancel.load(std::memory_order_relaxed))
          break;
        int io_slot = -1;
        {
          std::unique_lock<std::mutex> lk(pf.io_mu);
          pf.cv_io_free.wait(lk, [&]() {
            return !pf.free_io_slots.empty() ||
                   pf.err.load(std::memory_order_relaxed) != 0 ||
                   pf.cancel.load(std::memory_order_relaxed);
          });
          if (!pf.free_io_slots.empty()) {
            io_slot = pf.free_io_slots.front();
            pf.free_io_slots.pop_front();
          }
        }
        if (io_slot < 0) break;
        const auto& job = pf.jobs[j];
        const uint64_t off_a =
            use_direct ? (job.file_offset & ~4095ULL) : job.file_offset;
        const uint32_t lead = static_cast<uint32_t>(job.file_offset - off_a);
        const size_t rd_len =
            use_direct
                ? static_cast<size_t>(AlignUp(lead + job.slab_bytes, 4096ULL))
                : static_cast<size_t>(job.slab_bytes);
        int prc = PreadAll(io_fd, off_a, ctx->moe_io_bufs[io_slot], rd_len);
        if (prc != 0) {
          pf.err.store(prc);
          break;
        }
        std::memset(ctx->moe_io_bufs[io_slot] + lead + job.slab_bytes, 0, 16);
        pf.bytes_read.fetch_add(job.slab_bytes, std::memory_order_relaxed);
        {
          std::lock_guard<std::mutex> lk(pf.io_mu);
          pf.ready_slabs.push_back({j, io_slot, lead, job.slab_bytes});
        }
        pf.cv_io_ready.notify_one();
      }
    }

    {
      std::lock_guard<std::mutex> lk(pf.io_mu);
      pf.io_eof = true;
    }
    pf.io_wall_sec = NowSec() - pf.t_start;
    pf.cv_io_ready.notify_all();
    pf.cv_cons.notify_all();
  });

  // Spawn 6 lightweight background decode threads right away so all 32 BO slots
  // (~96 MB) are decoded + flushed during Mixer+Shared while leaving 26 threads
  // for Mixer+Shared; moe_run_prefetched then ramps up to full n_dec (28)!
  constexpr uint64_t kW1BytesBg = NC16_V7_NPU_W1_EBS8_BYTES;
  constexpr uint64_t kW2AliveBytesBg = 6ULL * 16ULL * 8ULL * 32ULL * 144ULL;
  auto spawn_bg_dec = [ctx, &pf]() {
    pf.dec_threads.emplace_back([ctx, &pf]() {
      while (pf.err.load(std::memory_order_relaxed) == 0 &&
             !pf.cancel.load(std::memory_order_relaxed)) {
        MoePrefetchState::ReadySlab rs{};
        {
          std::unique_lock<std::mutex> lk(pf.io_mu);
          pf.cv_io_ready.wait(lk, [&]() {
            return !pf.ready_slabs.empty() || pf.io_eof ||
                   pf.err.load(std::memory_order_relaxed) != 0 ||
                   pf.cancel.load(std::memory_order_relaxed);
          });
          if (pf.err.load(std::memory_order_relaxed) != 0 ||
              pf.cancel.load(std::memory_order_relaxed))
            break;
          if (pf.ready_slabs.empty()) {
            if (pf.io_eof) break;
            continue;
          }
          rs = pf.ready_slabs.front();
          pf.ready_slabs.pop_front();
        }
        int slot = -1;
        {
          std::unique_lock<std::mutex> lk(pf.ring_mu);
          pf.cv_prod.wait(lk, [&]() {
            if (pf.err.load(std::memory_order_relaxed) != 0 ||
                pf.cancel.load(std::memory_order_relaxed))
              return true;
            for (int s = 0; s < kMoeRingSlots; ++s) {
              if (pf.ring_state[s] == MoePrefetchState::kFree) {
                pf.ring_state[s] = MoePrefetchState::kFilling;
                pf.ring_job[s] = rs.job_idx;
                slot = s;
                return true;
              }
            }
            return false;
          });
        }
        if (slot < 0) {
          std::lock_guard<std::mutex> lk(pf.io_mu);
          pf.free_io_slots.push_back(rs.io_slot);
          pf.cv_io_free.notify_one();
          break;
        }
        const double td0 = NowSec();
        const uint8_t* slab_ptr = ctx->moe_io_bufs[rs.io_slot] + rs.lead;
        uint8_t* w1_dst = static_cast<uint8_t*>(ctx->moe_p_w1[slot]);
        uint8_t* w2_dst = static_cast<uint8_t*>(ctx->moe_p_w2d[slot]);
        int rc = DecodeV7ExpertSlabDenseFast(ctx, slab_ptr, rs.slab_bytes,
                                             w1_dst, w2_dst);
        pf.prof_dec_us.fetch_add(static_cast<uint64_t>((NowSec() - td0) * 1e6),
                                 std::memory_order_relaxed);
        {
          std::lock_guard<std::mutex> lk(pf.io_mu);
          pf.free_io_slots.push_back(rs.io_slot);
        }
        pf.cv_io_free.notify_one();
        if (rc == 0) {
          const double tf0 = NowSec();
          ctx->hal.flush_buffer(ctx->moe_b_w1[slot], 0, kW1BytesBg);
          ctx->hal.flush_buffer(ctx->moe_b_w2d[slot], 0, kW2AliveBytesBg);
          pf.prof_flush_us.fetch_add(
              static_cast<uint64_t>((NowSec() - tf0) * 1e6),
              std::memory_order_relaxed);
        } else {
          pf.err.store(rc);
          pf.cv_cons.notify_all();
          pf.cv_prod.notify_all();
          pf.cv_io_ready.notify_all();
          pf.cv_io_free.notify_all();
          break;
        }
        {
          std::lock_guard<std::mutex> lk(pf.ring_mu);
          pf.ring_state[slot] = MoePrefetchState::kReady;
        }
        pf.cv_cons.notify_one();
      }
    });
  };
  const int bg_dec = std::min<int>(6, static_cast<int>(pf.jobs.size()));
  pf.dec_threads.clear();
  pf.dec_threads.reserve(32);
  for (int ti = 0; ti < bg_dec; ++ti) spawn_bg_dec();
  return 0;
}

int nc16_v7_moe_run_prefetched(
    void* handle, const float* h_lat_f32, float* routed_sum_out, float clamp_relu2,
    void* xdna_ctx, void* kh_w1_m64, void* kh_w2_m64, void* kh_w1_m256,
    void* kh_w2_m256, nc16_v7_moe_layer_stats_t* out_stats) {
  if (!handle || !h_lat_f32 || !routed_sum_out || !xdna_ctx || !kh_w1_m64 ||
      !kh_w2_m64) {
    SetErr("nc16_v7_moe_run_prefetched: null arg");
    return -1;
  }
  auto* ctx = static_cast<V7RepackContext*>(handle);
  if (!ctx->moe_pf || !ctx->moe_pf->active) {
    if (ctx->moe_pf && ctx->moe_pf->jobs.empty()) {
      std::memset(routed_sum_out, 0,
                  static_cast<size_t>(ctx->moe_pf->n_tokens) * 768U * 4U);
      if (out_stats) std::memset(out_stats, 0, sizeof(*out_stats));
      return 0;
    }
    SetErr("nc16_v7_moe_run_prefetched: no active prefetch");
    return -2;
  }

  auto& pf = *ctx->moe_pf;
  const double t_run0 = NowSec();

  // Ramp decode threads to 12: saturates NVMe (wr ~17ms) while leaving 16 cores
  // free for parallel FusedW1OutRelu2ToW2InRow + PackH + ScatterAdd.
  int hw = static_cast<int>(std::thread::hardware_concurrency());
  if (hw <= 0) hw = 16;
  const int max_dec = std::max(8, std::min(12, hw > 4 ? hw - 4 : hw));
  const int n_dec =
      std::max(1, std::min<int>(max_dec, static_cast<int>(pf.jobs.size())));
  const size_t cons_threads = 8U;
  constexpr uint64_t kW1Bytes = NC16_V7_NPU_W1_EBS8_BYTES;
  constexpr uint64_t kW2AliveBytes = 6ULL * 16ULL * 8ULL * 32ULL * 144ULL;

  const int already_dec = static_cast<int>(pf.dec_threads.size());
  for (int ti = already_dec; ti < n_dec; ++ti) {
    pf.dec_threads.emplace_back([ctx, &pf]() {
      while (pf.err.load(std::memory_order_relaxed) == 0 &&
             !pf.cancel.load(std::memory_order_relaxed)) {
        MoePrefetchState::ReadySlab rs{};
        {
          std::unique_lock<std::mutex> lk(pf.io_mu);
          pf.cv_io_ready.wait(lk, [&]() {
            return !pf.ready_slabs.empty() || pf.io_eof ||
                   pf.err.load(std::memory_order_relaxed) != 0 ||
                   pf.cancel.load(std::memory_order_relaxed);
          });
          if (pf.err.load(std::memory_order_relaxed) != 0 ||
              pf.cancel.load(std::memory_order_relaxed))
            break;
          if (pf.ready_slabs.empty()) {
            if (pf.io_eof) break;
            continue;
          }
          rs = pf.ready_slabs.front();
          pf.ready_slabs.pop_front();
        }

        int slot = -1;
        {
          std::unique_lock<std::mutex> lk(pf.ring_mu);
          pf.cv_prod.wait(lk, [&]() {
            if (pf.err.load(std::memory_order_relaxed) != 0 ||
                pf.cancel.load(std::memory_order_relaxed))
              return true;
            for (int s = 0; s < kMoeRingSlots; ++s) {
              if (pf.ring_state[s] == MoePrefetchState::kFree) {
                pf.ring_state[s] = MoePrefetchState::kFilling;
                pf.ring_job[s] = rs.job_idx;
                slot = s;
                return true;
              }
            }
            return false;
          });
        }
        if (slot < 0) {
          std::lock_guard<std::mutex> lk(pf.io_mu);
          pf.free_io_slots.push_back(rs.io_slot);
          pf.cv_io_free.notify_one();
          break;
        }

        const double td0 = NowSec();
        const uint8_t* slab_ptr = ctx->moe_io_bufs[rs.io_slot] + rs.lead;
        uint8_t* w1_dst = static_cast<uint8_t*>(ctx->moe_p_w1[slot]);
        uint8_t* w2_dst = static_cast<uint8_t*>(ctx->moe_p_w2d[slot]);
        int rc = DecodeV7ExpertSlabDenseFast(ctx, slab_ptr, rs.slab_bytes,
                                             w1_dst, w2_dst);
        const double td1 = NowSec();
        pf.prof_dec_us.fetch_add(static_cast<uint64_t>((td1 - td0) * 1e6),
                                 std::memory_order_relaxed);
        {
          std::lock_guard<std::mutex> lk(pf.io_mu);
          pf.free_io_slots.push_back(rs.io_slot);
        }
        pf.cv_io_free.notify_one();

        if (rc == 0) {
          const double tf0 = NowSec();
          ctx->hal.flush_buffer(ctx->moe_b_w1[slot], 0, kW1Bytes);
          ctx->hal.flush_buffer(ctx->moe_b_w2d[slot], 0, kW2AliveBytes);
          pf.prof_flush_us.fetch_add(
              static_cast<uint64_t>((NowSec() - tf0) * 1e6),
              std::memory_order_relaxed);
        }
        if (rc != 0) {
          pf.err.store(rc);
          pf.cv_cons.notify_all();
          pf.cv_prod.notify_all();
          pf.cv_io_ready.notify_all();
          pf.cv_io_free.notify_all();
          break;
        }
        {
          std::lock_guard<std::mutex> lk(pf.ring_mu);
          pf.ring_state[slot] = MoePrefetchState::kReady;
        }
        pf.cv_cons.notify_one();
      }
    });
  }

  std::memset(routed_sum_out, 0,
              static_cast<size_t>(pf.n_tokens) * 768U * 4U);

  const bool allow_m256 = (kh_w1_m256 != nullptr && kh_w2_m256 != nullptr);
  constexpr uint64_t kW2Bytes = kMoeW2DenseEbs8Bytes;

  struct BatchItem {
    bool valid = false;
    int slot = -1;
    size_t job_idx = 0;
    size_t b0 = 0;
    uint32_t n_real = 0;
    uint32_t m_chunk = 64;   // 64 or 256
    uint32_t m_strips = 1;   // 1 or 4
    bool is_last_batch = false;
  };
  struct Wave {
    int count = 0;
    BatchItem items[kMoePipeWave];
    uint64_t sigs_w1[kMoePipeWave] = {};
    uint64_t sigs_w2[kMoePipeWave] = {};
  };

  size_t claimed_jobs = 0;
  int cur_job_slot = -1;
  size_t cur_job_idx = 0;
  size_t cur_job_b0 = 0;
  int cons_err = 0;

  const bool moe_prof =
      (std::getenv("NC16_MOE_PROF") && std::getenv("NC16_MOE_PROF")[0] == '1');
  double mp_wait_ring = 0.0, mp_pack_h = 0.0, mp_sub_w1 = 0.0, mp_wait_w1 = 0.0;
  double mp_relu2 = 0.0, mp_sub_w2 = 0.0, mp_wait_w2 = 0.0, mp_scatter = 0.0;

  auto next_item = [&](uint32_t pref_m_chunk) -> BatchItem {
    BatchItem it{};
    if (cons_err != 0) return it;
    if (cur_job_slot < 0) {
      if (claimed_jobs >= pf.jobs.size()) return it;
      int slot = -1;
      size_t j = 0;
      const double twr0 = moe_prof ? NowSec() : 0.0;
      {
        std::unique_lock<std::mutex> lk(pf.ring_mu);
        pf.cv_cons.wait(lk, [&]() {
          if (pf.err.load(std::memory_order_relaxed) != 0) return true;
          int first_ready = -1;
          for (int s = 0; s < kMoeRingSlots; ++s) {
            if (pf.ring_state[s] == MoePrefetchState::kReady) {
              if (first_ready < 0) first_ready = s;
              if (pref_m_chunk != 0U) {
                const size_t cand_b = pf.jobs[pf.ring_job[s]].refs.size();
                const uint32_t cand_m =
                    (allow_m256 && cand_b > 64U) ? 256U : 64U;
                if (cand_m == pref_m_chunk) {
                  slot = s;
                  j = pf.ring_job[s];
                  pf.ring_state[s] = MoePrefetchState::kFilling;
                  return true;
                }
              }
            }
          }
          if (first_ready >= 0) {
            slot = first_ready;
            j = pf.ring_job[first_ready];
            pf.ring_state[first_ready] = MoePrefetchState::kFilling;
            return true;
          }
          return false;
        });
      }
      if (moe_prof) mp_wait_ring += NowSec() - twr0;
      if (slot < 0) {
        cons_err = pf.err.load();
        return it;
      }
      ++claimed_jobs;
      cur_job_slot = slot;
      cur_job_idx = j;
      cur_job_b0 = 0;
    }
    const size_t B = pf.jobs[cur_job_idx].refs.size();
    const size_t b0 = cur_job_b0;
    const size_t rem = B - b0;
    const bool use_256 = (allow_m256 && rem > 64U);
    const uint32_t mc = use_256 ? 256U : 64U;
    const size_t b1 = std::min(B, b0 + mc);
    it.valid = true;
    it.slot = cur_job_slot;
    it.job_idx = cur_job_idx;
    it.b0 = b0;
    it.n_real = static_cast<uint32_t>(b1 - b0);
    it.m_chunk = mc;
    it.m_strips = use_256 ? 4U : 1U;
    it.is_last_batch = (b1 >= B);
    if (it.is_last_batch) {
      cur_job_slot = -1;
    } else {
      cur_job_b0 = b1;
    }
    return it;
  };

  auto pull_wave = [&]() -> Wave {
    Wave w{};
    uint32_t pref_m = 0U;
    for (int i = 0; i < kMoePipeWave && cons_err == 0; ++i) {
      BatchItem it = next_item(pref_m);
      if (!it.valid) break;
      if (i == 0) pref_m = it.m_chunk;
      w.items[w.count++] = it;
    }
    // Group identical m_chunk (64 vs 256) inside wave to eliminate kernel-switch PMEM reloads!
    if (w.count > 1) {
      std::stable_sort(w.items, w.items + w.count,
                       [](const BatchItem& a, const BatchItem& b) {
                         return a.m_chunk < b.m_chunk;
                       });
    }
    return w;
  };

  auto release_slot = [&](int slot) {
    if (slot < 0) return;
    {
      std::lock_guard<std::mutex> lk(pf.ring_mu);
      pf.ring_state[slot] = MoePrefetchState::kFree;
    }
    pf.cv_prod.notify_one();
  };

  g_relu2_lut.Ensure(clamp_relu2);
  uint32_t total_batches = 0;
  const double t_npu0 = NowSec();

  auto submit_wave_w1 = [&](Wave& w, int bank) -> bool {
    if (w.count == 0) return true;
    const int base_sp = bank * kMoePipeWave;
    const double tph0 = moe_prof ? NowSec() : 0.0;
    ctx->pool->ParallelFor(
        static_cast<size_t>(w.count),
        [&](size_t wi) {
          const auto& it = w.items[wi];
          const auto& refs = pf.jobs[it.job_idx].refs;
          const int sp = base_sp + static_cast<int>(wi);
          const uint64_t h_bytes =
              (it.m_chunk == 256U) ? kMoeHBytesM256 : kMoeHBytesM64;
          PackDenseMx768Gather(h_lat_f32, refs.data() + it.b0, it.m_strips,
                               it.n_real,
                               static_cast<uint8_t*>(ctx->moe_p_h[sp]));
          ctx->hal.flush_buffer(ctx->moe_b_h[sp], 0, h_bytes);
        },
        1U, cons_threads);
    if (moe_prof) mp_pack_h += NowSec() - tph0;
    const double tsw1 = moe_prof ? NowSec() : 0.0;
    uint64_t offs1[3] = {0, 0, 0};
    uint32_t acc1[3] = {1, 1, 2};
    for (int i = 0; i < w.count; ++i) {
      const auto& it = w.items[i];
      const int sp = base_sp + i;
      const bool is256 = (it.m_chunk == 256U);
      uint64_t lens1[3] = {is256 ? kMoeHBytesM256 : kMoeHBytesM64, kW1Bytes,
                           is256 ? kMoeW1OutF32BytesM256 : kMoeW1OutF32Bytes};
      void* bufs1[3] = {ctx->moe_b_h[sp], ctx->moe_b_w1[it.slot],
                        ctx->moe_b_w1c[sp]};
      void* kh1 = is256 ? kh_w1_m256 : kh_w1_m64;
      if (ctx->hal.dispatch_async(xdna_ctx, kh1, bufs1, offs1, lens1, acc1, 3,
                                  0, &w.sigs_w1[i]) != 0) {
        SetErr(std::string("kh_w1_gemm dispatch_async failed: ") +
               ctx->hal.last_error());
        cons_err = -60;
        return false;
      }
    }
    if (moe_prof) mp_sub_w1 += NowSec() - tsw1;
    return true;
  };

  auto finish_wave_w1_submit_w2 = [&](Wave& w, int bank) -> bool {
    if (w.count == 0) return true;
    const int base_sp = bank * kMoePipeWave;
    const double tww1 = moe_prof ? NowSec() : 0.0;
    if (ctx->hal.wait_signal(xdna_ctx, w.sigs_w1[w.count - 1]) != 0) {
      SetErr(std::string("kh_w1_gemm wait_signal failed: ") +
             ctx->hal.last_error());
      cons_err = -61;
      return false;
    }
    if (moe_prof) mp_wait_w1 += NowSec() - tww1;
    const double tr0 = moe_prof ? NowSec() : 0.0;
    ctx->pool->ParallelFor(
        static_cast<size_t>(w.count),
        [&](size_t wi) {
          const auto& it = w.items[wi];
          const int sp = base_sp + static_cast<int>(wi);
          const bool is256 = (it.m_chunk == 256U);
          ctx->hal.invalidate_buffer(
              ctx->moe_b_w1c[sp], 0,
              is256 ? kMoeW1OutF32BytesM256 : kMoeW1OutF32Bytes);
        },
        1U, cons_threads);
    ctx->pool->ParallelFor(
        static_cast<size_t>(w.count) * 4U,
        [&](size_t task) {
          const size_t wi = task >> 2;
          const uint32_t row = static_cast<uint32_t>(task & 3U);
          const auto& it = w.items[wi];
          const int sp = base_sp + static_cast<int>(wi);
          FusedW1OutRelu2ToW2InRow(static_cast<const float*>(ctx->moe_p_w1c[sp]),
                                   row, it.m_strips, it.n_real, clamp_relu2,
                                   static_cast<uint8_t*>(ctx->moe_p_w2a[sp]));
        },
        1U, 16U);
    ctx->pool->ParallelFor(
        static_cast<size_t>(w.count),
        [&](size_t wi) {
          const auto& it = w.items[wi];
          const int sp = base_sp + static_cast<int>(wi);
          const bool is256 = (it.m_chunk == 256U);
          ctx->hal.flush_buffer(
              ctx->moe_b_w2a[sp], 0,
              is256 ? kMoeW2InEbs8BytesM256 : kMoeW2InEbs8Bytes);
        },
        1U, cons_threads);
    if (moe_prof) mp_relu2 += NowSec() - tr0;
    const double tsw2 = moe_prof ? NowSec() : 0.0;
    uint64_t offs2[3] = {0, 0, 0};
    uint32_t acc2[3] = {1, 1, 2};
    for (int i = 0; i < w.count; ++i) {
      const auto& it = w.items[i];
      const int sp = base_sp + i;
      const bool is256 = (it.m_chunk == 256U);
      uint64_t lens2[3] = {is256 ? kMoeW2InEbs8BytesM256 : kMoeW2InEbs8Bytes,
                           kW2Bytes,
                           is256 ? kMoeW2OutF32BytesM256 : kMoeW2OutF32Bytes};
      void* bufs2[3] = {ctx->moe_b_w2a[sp], ctx->moe_b_w2d[it.slot],
                        ctx->moe_b_w2c[sp]};
      void* kh2 = is256 ? kh_w2_m256 : kh_w2_m64;
      if (ctx->hal.dispatch_async(xdna_ctx, kh2, bufs2, offs2, lens2, acc2, 3,
                                  0, &w.sigs_w2[i]) != 0) {
        SetErr(std::string("kh_w2_gemm dispatch_async failed: ") +
               ctx->hal.last_error());
        cons_err = -62;
        return false;
      }
      ++total_batches;
    }
    if (moe_prof) mp_sub_w2 += NowSec() - tsw2;
    return true;
  };

  auto drain_wave_w2 = [&](Wave& w, int bank) -> bool {
    if (w.count == 0) return true;
    const int base_sp = bank * kMoePipeWave;
    const double tww2 = moe_prof ? NowSec() : 0.0;
    if (ctx->hal.wait_signal(xdna_ctx, w.sigs_w2[w.count - 1]) != 0) {
      SetErr(std::string("kh_w2_gemm wait_signal failed: ") +
             ctx->hal.last_error());
      cons_err = -63;
      return false;
    }
    if (moe_prof) mp_wait_w2 += NowSec() - tww2;
    const double tsc0 = moe_prof ? NowSec() : 0.0;
    ctx->pool->ParallelFor(
        static_cast<size_t>(w.count),
        [&](size_t wi) {
          const auto& it = w.items[wi];
          const bool is256 = (it.m_chunk == 256U);
          ctx->hal.invalidate_buffer(
              ctx->moe_b_w2c[base_sp + static_cast<int>(wi)], 0,
              is256 ? kMoeW2OutF32BytesM256 : kMoeW2OutF32Bytes);
        },
        1U, cons_threads);
    // Race-free column-partitioned scatter-add across cons_threads!
    ctx->pool->ParallelFor(
        6U,
        [&](size_t col_sz) {
          const uint32_t col = static_cast<uint32_t>(col_sz);
          for (int i = 0; i < w.count; ++i) {
            const auto& it = w.items[i];
            const auto& refs = pf.jobs[it.job_idx].refs;
            ScatterAddW2DenseOutCol(
                static_cast<const float*>(ctx->moe_p_w2c[base_sp + i]),
                it.m_strips, col, refs.data() + it.b0, it.n_real,
                routed_sum_out);
          }
        },
        1U, cons_threads);
    if (moe_prof) mp_scatter += NowSec() - tsc0;
    for (int i = 0; i < w.count; ++i) {
      if (w.items[i].is_last_batch) {
        release_slot(w.items[i].slot);
      }
    }
    w.count = 0;
    return true;
  };

  // 3-bank FIFO zero-drain scheduler: ALWAYS waits on the OLDEST in-flight
  // timeline signal while 1..2 other waves (8..16 dispatches!) execute on XDNA2!
  Wave banks[kMoePipeBanks]{};
  std::deque<std::pair<int, int>> inflight;  // {bank_idx, stage: 1=W1, 2=W2}
  for (int b = 0; b < kMoePipeBanks && cons_err == 0; ++b) {
    banks[b] = pull_wave();
    if (banks[b].count == 0) break;
    if (!submit_wave_w1(banks[b], b)) break;
    inflight.push_back({b, 1});
  }
  while (!inflight.empty() && cons_err == 0) {
    const auto [b, stage] = inflight.front();
    inflight.pop_front();
    if (stage == 1) {
      if (!finish_wave_w1_submit_w2(banks[b], b)) break;
      inflight.push_back({b, 2});
    } else {
      if (!drain_wave_w2(banks[b], b)) break;
      banks[b] = pull_wave();
      if (banks[b].count > 0 && cons_err == 0) {
        if (!submit_wave_w1(banks[b], b)) break;
        inflight.push_back({b, 1});
      }
    }
  }
  const double npu_pipe_sec = NowSec() - t_npu0;

  if (cons_err != 0) {
    pf.err.store(cons_err);
  }
  ctx->JoinPrefetchIfActive();

  if (cons_err != 0) return cons_err;
  if (pf.err.load() != 0) {
    SetErr("MoE fast producer decode error rc=" +
           std::to_string(pf.err.load()));
    return pf.err.load();
  }
  if (out_stats) {
    const double wall = NowSec() - t_run0;
    out_stats->active_experts = static_cast<uint32_t>(pf.jobs.size());
    out_stats->total_batches = total_batches;
    out_stats->pass2_dispatches = 0;
    out_stats->bytes_read = pf.bytes_read.load();
    out_stats->npu_exec_sec = npu_pipe_sec;
    out_stats->io_repack_sec = std::max(0.0, wall - npu_pipe_sec);
    out_stats->wall_sec = wall;
  }
  if (moe_prof) {
    const double wall = NowSec() - t_run0;
    fprintf(stderr,
            "[MOE_PROF] wall=%.1fms io=%.1fms dec=%.1fms(%.2f) fl=%.1fms "
            "| wr=%.1f ph=%.1f sw1=%.1f ww1=%.1f r2=%.1f sw2=%.1f ww2=%.1f sc=%.1f "
            "| exp=%zu bat=%u MB=%.1f\n",
            wall * 1e3, pf.io_wall_sec * 1e3, pf.prof_dec_us.load() * 1e-3,
            pf.jobs.empty() ? 0.0 : pf.prof_dec_us.load() * 1e-3 / pf.jobs.size(),
            pf.prof_flush_us.load() * 1e-3, mp_wait_ring * 1e3, mp_pack_h * 1e3,
            mp_sub_w1 * 1e3, mp_wait_w1 * 1e3, mp_relu2 * 1e3, mp_sub_w2 * 1e3,
            mp_wait_w2 * 1e3, mp_scatter * 1e3, pf.jobs.size(), total_batches,
            pf.bytes_read.load() * 1e-6);
  }
  return 0;
}

int nc16_v7_run_moe_layer_npu_fast(
    void* handle, uint32_t moe_idx, const int32_t* topk_ids,
    const float* topk_weights, uint32_t n_tokens, uint32_t topk,
    const float* h_lat_f32, float* routed_sum_out, float clamp_relu2,
    const char* hal_so_path, void* xdna_ctx, void* kh_w1_gemm,
    void* kh_w2_gemm, nc16_v7_moe_layer_stats_t* out_stats) {
  int rc = nc16_v7_moe_prefetch_start(handle, moe_idx, topk_ids, topk_weights,
                                      n_tokens, topk, hal_so_path, xdna_ctx);
  if (rc != 0) return rc;
  return nc16_v7_moe_run_prefetched(handle, h_lat_f32, routed_sum_out,
                                    clamp_relu2, xdna_ctx, kh_w1_gemm,
                                    kh_w2_gemm, nullptr, nullptr, out_stats);
}

int nc16_v7_gdp_recurrence_f32(
    void* handle, uint32_t n_tokens, const int32_t* head_ids, uint32_t n_heads,
    const float* v_raw, const float* k_raw, const float* q_raw,
    const float* gate, const float* beta_in, const float* decay_in,
    const float* cw_v, const float* cw_k, const float* cw_q,
    const float* a_log, const float* dt_bias, const float* o_norm,
    float* S_io, float* cv_io, float* ck_io, float* cq_io,
    uint32_t ckpt_after_step, float* ckpt_S_out, float* ckpt_cv_out,
    float* ckpt_ck_out, float* ckpt_cq_out, float* y_out) {
  if (!handle || !head_ids || n_heads == 0 || !v_raw || !k_raw || !q_raw ||
      !gate || !beta_in || !decay_in || !cw_v || !cw_k || !cw_q || !a_log ||
      !dt_bias || !o_norm || !S_io || !cv_io || !ck_io || !cq_io || !y_out) {
    return -1;
  }
  auto* ctx = static_cast<V7RepackContext*>(handle);
  constexpr float kL2Eps = 1e-6f;
  constexpr float kGdpNormEps = 1e-5f;
  const float inv_sqrt_k = 1.0f / std::sqrt(128.0f);

  auto silu = [](float x) -> float {
    float xc = x < -60.0f ? -60.0f : (x > 60.0f ? 60.0f : x);
    return x / (1.0f + std::exp(-xc));
  };

  ctx->pool->ParallelFor(n_heads, [&](size_t hi) {
    const uint32_t h = static_cast<uint32_t>(head_ids[hi]);
    float* S = S_io + hi * 128U * 64U;
    float* cv = cv_io + hi * 3U * 64U * 3U;
    float* ck = ck_io + hi * 3U * 128U * 3U;
    float* cq = cq_io + hi * 128U * 3U;

    const float* cw_vh = cw_v + static_cast<size_t>(h) * 3U * 64U * 4U;
    const float* cw_kh = cw_k + static_cast<size_t>(h) * 3U * 128U * 4U;
    const float* cw_qh = cw_q + static_cast<size_t>(h) * 128U * 4U;
    const double a_exp = std::exp(static_cast<double>(a_log[h]));
    const double dt_b = static_cast<double>(dt_bias[h]);
    const float* on_h = o_norm + static_cast<size_t>(h) * 64U;

    alignas(64) float vc[3][64];
    alignas(64) float kc[3][128];
    alignas(64) float qc[128];
#if !defined(__AVX2__)
    alignas(64) float pred[64];
#endif
    alignas(64) float out_t[64];

    for (uint32_t t = 0; t < n_tokens; ++t) {
      const float* vt = v_raw + (static_cast<size_t>(t) * 24U + h) * 192U;
      const float* kt = k_raw + (static_cast<size_t>(t) * 24U + h) * 384U;
      const float* qt = q_raw + (static_cast<size_t>(t) * 24U + h) * 128U;
      const float* gt = gate + (static_cast<size_t>(t) * 24U + h) * 64U;
      const float* bt_in = beta_in + (static_cast<size_t>(t) * 24U + h) * 3U;
      const float dt_in = decay_in[static_cast<size_t>(t) * 24U + h];

      // Conv1D + SiLU for v, k, q
      for (uint32_t u = 0; u < 3U; ++u) {
        for (uint32_t d = 0; d < 64U; ++d) {
          const float v_in = Bf16RoundF32(vt[u * 64U + d]);
          float* c = cv + (u * 64U + d) * 3U;
          const float* w = cw_vh + (u * 64U + d) * 4U;
          vc[u][d] = silu(c[0] * w[0] + c[1] * w[1] + c[2] * w[2] + v_in * w[3]);
          c[0] = c[1];
          c[1] = c[2];
          c[2] = v_in;
        }
        float k_ss = 0.0f;
        for (uint32_t d = 0; d < 128U; ++d) {
          const float k_in = Bf16RoundF32(kt[u * 128U + d]);
          float* c = ck + (u * 128U + d) * 3U;
          const float* w = cw_kh + (u * 128U + d) * 4U;
          const float val =
              silu(c[0] * w[0] + c[1] * w[1] + c[2] * w[2] + k_in * w[3]);
          kc[u][d] = val;
          k_ss += val * val;
          c[0] = c[1];
          c[1] = c[2];
          c[2] = k_in;
        }
        const float k_inv = 1.0f / std::sqrt(k_ss + kL2Eps);
        for (uint32_t d = 0; d < 128U; ++d) kc[u][d] *= k_inv;
      }

      float q_ss = 0.0f;
      for (uint32_t d = 0; d < 128U; ++d) {
        const float q_in = Bf16RoundF32(qt[d]);
        float* c = cq + d * 3U;
        const float* w = cw_qh + d * 4U;
        const float val =
            silu(c[0] * w[0] + c[1] * w[1] + c[2] * w[2] + q_in * w[3]);
        qc[d] = val;
        q_ss += val * val;
        c[0] = c[1];
        c[1] = c[2];
        c[2] = q_in;
      }
      const float q_inv = inv_sqrt_k / std::sqrt(q_ss + kL2Eps);
      for (uint32_t d = 0; d < 128U; ++d) qc[d] *= q_inv;

      const double sp_in = static_cast<double>(dt_in) + dt_b;
      const double sp =
          (sp_in > 20.0)
              ? sp_in
              : std::log1p(std::exp(std::max(-60.0, std::min(20.0, sp_in))));
      const float dec = static_cast<float>(std::exp(std::max(-a_exp * sp, -100.0)));

      // Decay S[128, 64] (AVX2 vectorized)
#if defined(__AVX2__)
      {
        const __m256 vdec = _mm256_set1_ps(dec);
        for (uint32_t i = 0; i < 128U * 64U; i += 8U) {
          _mm256_storeu_ps(S + i, _mm256_mul_ps(_mm256_loadu_ps(S + i), vdec));
        }
      }
#else
      for (uint32_t i = 0; i < 128U * 64U; ++i) S[i] *= dec;
#endif

      // 3 rank-1 Householder/delta updates (AVX2 FMA on v=0..63)
      for (uint32_t u = 0; u < 3U; ++u) {
        const float bc =
            bt_in[u] < -60.0f ? -60.0f : (bt_in[u] > 60.0f ? 60.0f : bt_in[u]);
        const float bu = 1.0f / (1.0f + std::exp(-bc));
#if defined(__AVX2__)
        __m256 p0 = _mm256_setzero_ps(), p1 = _mm256_setzero_ps(),
               p2 = _mm256_setzero_ps(), p3 = _mm256_setzero_ps(),
               p4 = _mm256_setzero_ps(), p5 = _mm256_setzero_ps(),
               p6 = _mm256_setzero_ps(), p7 = _mm256_setzero_ps();
        for (uint32_t k = 0; k < 128U; ++k) {
          const __m256 vkv = _mm256_set1_ps(kc[u][k]);
          const float* sk = S + k * 64U;
          p0 = _mm256_fmadd_ps(_mm256_loadu_ps(sk + 0), vkv, p0);
          p1 = _mm256_fmadd_ps(_mm256_loadu_ps(sk + 8), vkv, p1);
          p2 = _mm256_fmadd_ps(_mm256_loadu_ps(sk + 16), vkv, p2);
          p3 = _mm256_fmadd_ps(_mm256_loadu_ps(sk + 24), vkv, p3);
          p4 = _mm256_fmadd_ps(_mm256_loadu_ps(sk + 32), vkv, p4);
          p5 = _mm256_fmadd_ps(_mm256_loadu_ps(sk + 40), vkv, p5);
          p6 = _mm256_fmadd_ps(_mm256_loadu_ps(sk + 48), vkv, p6);
          p7 = _mm256_fmadd_ps(_mm256_loadu_ps(sk + 56), vkv, p7);
        }
        const __m256 vbu = _mm256_set1_ps(bu);
        __m256 d0 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(vc[u] + 0), p0), vbu);
        __m256 d1 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(vc[u] + 8), p1), vbu);
        __m256 d2 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(vc[u] + 16), p2), vbu);
        __m256 d3 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(vc[u] + 24), p3), vbu);
        __m256 d4 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(vc[u] + 32), p4), vbu);
        __m256 d5 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(vc[u] + 40), p5), vbu);
        __m256 d6 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(vc[u] + 48), p6), vbu);
        __m256 d7 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(vc[u] + 56), p7), vbu);
        for (uint32_t k = 0; k < 128U; ++k) {
          const __m256 vkv = _mm256_set1_ps(kc[u][k]);
          float* sk = S + k * 64U;
          _mm256_storeu_ps(sk + 0, _mm256_fmadd_ps(vkv, d0, _mm256_loadu_ps(sk + 0)));
          _mm256_storeu_ps(sk + 8, _mm256_fmadd_ps(vkv, d1, _mm256_loadu_ps(sk + 8)));
          _mm256_storeu_ps(sk + 16, _mm256_fmadd_ps(vkv, d2, _mm256_loadu_ps(sk + 16)));
          _mm256_storeu_ps(sk + 24, _mm256_fmadd_ps(vkv, d3, _mm256_loadu_ps(sk + 24)));
          _mm256_storeu_ps(sk + 32, _mm256_fmadd_ps(vkv, d4, _mm256_loadu_ps(sk + 32)));
          _mm256_storeu_ps(sk + 40, _mm256_fmadd_ps(vkv, d5, _mm256_loadu_ps(sk + 40)));
          _mm256_storeu_ps(sk + 48, _mm256_fmadd_ps(vkv, d6, _mm256_loadu_ps(sk + 48)));
          _mm256_storeu_ps(sk + 56, _mm256_fmadd_ps(vkv, d7, _mm256_loadu_ps(sk + 56)));
        }
#else
        std::memset(pred, 0, sizeof(pred));
        for (uint32_t k = 0; k < 128U; ++k) {
          const float kv = kc[u][k];
          const float* sk = S + k * 64U;
          for (uint32_t v = 0; v < 64U; ++v) pred[v] += sk[v] * kv;
        }
        float delta[64];
        for (uint32_t v = 0; v < 64U; ++v) delta[v] = (vc[u][v] - pred[v]) * bu;
        for (uint32_t k = 0; k < 128U; ++k) {
          const float kv = kc[u][k];
          float* sk = S + k * 64U;
          for (uint32_t v = 0; v < 64U; ++v) sk[v] += kv * delta[v];
        }
#endif
      }

      // Query readout: out_t = S^T @ qc (AVX2 FMA)
#if defined(__AVX2__)
      {
        __m256 o0 = _mm256_setzero_ps(), o1 = _mm256_setzero_ps(),
               o2 = _mm256_setzero_ps(), o3 = _mm256_setzero_ps(),
               o4 = _mm256_setzero_ps(), o5 = _mm256_setzero_ps(),
               o6 = _mm256_setzero_ps(), o7 = _mm256_setzero_ps();
        for (uint32_t k = 0; k < 128U; ++k) {
          const __m256 vqv = _mm256_set1_ps(qc[k]);
          const float* sk = S + k * 64U;
          o0 = _mm256_fmadd_ps(_mm256_loadu_ps(sk + 0), vqv, o0);
          o1 = _mm256_fmadd_ps(_mm256_loadu_ps(sk + 8), vqv, o1);
          o2 = _mm256_fmadd_ps(_mm256_loadu_ps(sk + 16), vqv, o2);
          o3 = _mm256_fmadd_ps(_mm256_loadu_ps(sk + 24), vqv, o3);
          o4 = _mm256_fmadd_ps(_mm256_loadu_ps(sk + 32), vqv, o4);
          o5 = _mm256_fmadd_ps(_mm256_loadu_ps(sk + 40), vqv, o5);
          o6 = _mm256_fmadd_ps(_mm256_loadu_ps(sk + 48), vqv, o6);
          o7 = _mm256_fmadd_ps(_mm256_loadu_ps(sk + 56), vqv, o7);
        }
        _mm256_storeu_ps(out_t + 0, o0);
        _mm256_storeu_ps(out_t + 8, o1);
        _mm256_storeu_ps(out_t + 16, o2);
        _mm256_storeu_ps(out_t + 24, o3);
        _mm256_storeu_ps(out_t + 32, o4);
        _mm256_storeu_ps(out_t + 40, o5);
        _mm256_storeu_ps(out_t + 48, o6);
        _mm256_storeu_ps(out_t + 56, o7);
      }
#else
      std::memset(out_t, 0, sizeof(out_t));
      for (uint32_t k = 0; k < 128U; ++k) {
        const float qv = qc[k];
        const float* sk = S + k * 64U;
        for (uint32_t v = 0; v < 64U; ++v) out_t[v] += sk[v] * qv;
      }
#endif

      float g_ss = 0.0f;
      for (uint32_t v = 0; v < 64U; ++v) {
        out_t[v] *= silu(gt[v]);
        g_ss += out_t[v] * out_t[v];
      }
      const float inv_rms = 1.0f / std::sqrt(g_ss * (1.0f / 64.0f) + kGdpNormEps);
      float* y_dst = y_out + (static_cast<size_t>(t) * n_heads + hi) * 64U;
      for (uint32_t v = 0; v < 64U; ++v) {
        y_dst[v] = Bf16RoundF32(out_t[v] * inv_rms * on_h[v]);
      }

      if (ckpt_after_step > 0U && (t + 1U) == ckpt_after_step) {
        if (ckpt_S_out)
          std::memcpy(ckpt_S_out + hi * 128U * 64U, S, 128U * 64U * 4U);
        if (ckpt_cv_out)
          std::memcpy(ckpt_cv_out + hi * 3U * 64U * 3U, cv, 3U * 64U * 3U * 4U);
        if (ckpt_ck_out)
          std::memcpy(ckpt_ck_out + hi * 3U * 128U * 3U, ck, 3U * 128U * 3U * 4U);
        if (ckpt_cq_out)
          std::memcpy(ckpt_cq_out + hi * 128U * 3U, cq, 128U * 3U * 4U);
      }
    }
  });
  return 0;
}

int nc16_v7_dsa_causal_f32(void* handle, const float* Q, const float* K_all,
                           const float* V_all, uint32_t n_q, uint32_t n_past,
                           uint32_t max_window, float* O_out) {
  if (!handle || !Q || !K_all || !V_all || !O_out || n_q == 0) return -1;
  auto* ctx = static_cast<V7RepackContext*>(handle);
  const float scale = 1.0f / std::sqrt(256.0f);

  // MQA 16-head-shared exact causal attention: processes all 16 heads of token
  // `t` together so each K/V row is read ONCE (16x less K/V traffic!), and
  // skips V FMAs for weights < exp(-18) (~1.5e-8 << BF16 ulp 3.9e-3) -> ~12x faster!
  ctx->pool->ParallelFor(n_q, [&](size_t t_sz) {
    const uint32_t t = static_cast<uint32_t>(t_sz);
    const uint32_t pos = n_past + t;
    const uint32_t k_end = pos + 1U;
    const uint32_t k_start =
        (max_window > 0U && k_end > max_window) ? (k_end - max_window) : 0U;
    const uint32_t k_len = k_end - k_start;

    const float* qt = Q + static_cast<size_t>(t) * 16U * 256U;
    float* ot = O_out + static_cast<size_t>(t) * 16U * 256U;
    std::memset(ot, 0, 16U * 256U * sizeof(float));

    std::vector<float> scores(static_cast<size_t>(k_len) * 16U);
    float m_max[16];
    for (uint32_t h = 0; h < 16U; ++h) m_max[h] = -1e30f;

    // Pass 1: shared K dot-products across 4 heads at a time (AVX-512 512-bit FMA!)
    for (uint32_t ki = 0; ki < k_len; ++ki) {
      const float* kv = K_all + static_cast<size_t>(k_start + ki) * 256U;
      float* sc_row = scores.data() + static_cast<size_t>(ki) * 16U;
#if defined(__AVX512F__)
      for (uint32_t h = 0; h < 16U; h += 4U) {
        const float* q0 = qt + static_cast<size_t>(h + 0U) * 256U;
        const float* q1 = qt + static_cast<size_t>(h + 1U) * 256U;
        const float* q2 = qt + static_cast<size_t>(h + 2U) * 256U;
        const float* q3 = qt + static_cast<size_t>(h + 3U) * 256U;
        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
        __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
        __m512 b0 = _mm512_setzero_ps(), b1 = _mm512_setzero_ps();
        __m512 b2 = _mm512_setzero_ps(), b3 = _mm512_setzero_ps();
        for (uint32_t d = 0; d < 256U; d += 32U) {
          const __m512 k0 = _mm512_loadu_ps(kv + d);
          const __m512 k1 = _mm512_loadu_ps(kv + d + 16U);
          a0 = _mm512_fmadd_ps(_mm512_loadu_ps(q0 + d), k0, a0);
          a1 = _mm512_fmadd_ps(_mm512_loadu_ps(q1 + d), k0, a1);
          a2 = _mm512_fmadd_ps(_mm512_loadu_ps(q2 + d), k0, a2);
          a3 = _mm512_fmadd_ps(_mm512_loadu_ps(q3 + d), k0, a3);
          b0 = _mm512_fmadd_ps(_mm512_loadu_ps(q0 + d + 16U), k1, b0);
          b1 = _mm512_fmadd_ps(_mm512_loadu_ps(q1 + d + 16U), k1, b1);
          b2 = _mm512_fmadd_ps(_mm512_loadu_ps(q2 + d + 16U), k1, b2);
          b3 = _mm512_fmadd_ps(_mm512_loadu_ps(q3 + d + 16U), k1, b3);
        }
        const float s0 = _mm512_reduce_add_ps(_mm512_add_ps(a0, b0)) * scale;
        const float s1 = _mm512_reduce_add_ps(_mm512_add_ps(a1, b1)) * scale;
        const float s2 = _mm512_reduce_add_ps(_mm512_add_ps(a2, b2)) * scale;
        const float s3 = _mm512_reduce_add_ps(_mm512_add_ps(a3, b3)) * scale;
        sc_row[h + 0U] = s0; if (s0 > m_max[h + 0U]) m_max[h + 0U] = s0;
        sc_row[h + 1U] = s1; if (s1 > m_max[h + 1U]) m_max[h + 1U] = s1;
        sc_row[h + 2U] = s2; if (s2 > m_max[h + 2U]) m_max[h + 2U] = s2;
        sc_row[h + 3U] = s3; if (s3 > m_max[h + 3U]) m_max[h + 3U] = s3;
      }
#else
      for (uint32_t h = 0; h < 16U; ++h) {
        const float* qv = qt + static_cast<size_t>(h) * 256U;
        float dot = 0.0f;
#if defined(__AVX2__)
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(),
               a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        for (uint32_t d = 0; d < 256U; d += 32U) {
          a0 = _mm256_fmadd_ps(_mm256_loadu_ps(qv + d + 0U), _mm256_loadu_ps(kv + d + 0U), a0);
          a1 = _mm256_fmadd_ps(_mm256_loadu_ps(qv + d + 8U), _mm256_loadu_ps(kv + d + 8U), a1);
          a2 = _mm256_fmadd_ps(_mm256_loadu_ps(qv + d + 16U), _mm256_loadu_ps(kv + d + 16U), a2);
          a3 = _mm256_fmadd_ps(_mm256_loadu_ps(qv + d + 24U), _mm256_loadu_ps(kv + d + 24U), a3);
        }
        __m256 acc = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
        __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
        s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        s4 = _mm_add_ss(s4, _mm_shuffle_ps(s4, s4, 1));
        dot = _mm_cvtss_f32(s4);
#else
        for (uint32_t d = 0; d < 256U; ++d) dot += qv[d] * kv[d];
#endif
        const float s = dot * scale;
        sc_row[h] = s;
        if (s > m_max[h]) m_max[h] = s;
      }
#endif
    }

    // Pass 2: shared V accumulation across all 16 heads (skipping exp(-18) noise!)
    float l_sum[16] = {};
    for (uint32_t ki = 0; ki < k_len; ++ki) {
      const float* sc_row = scores.data() + static_cast<size_t>(ki) * 16U;
      float w16[16];
      uint32_t act_mask = 0U;
      for (uint32_t h = 0; h < 16U; ++h) {
        const float diff = sc_row[h] - m_max[h];
        if (diff > -18.0f) {
          const float w = std::exp(diff);
          w16[h] = w;
          l_sum[h] += w;
          act_mask |= (1U << h);
        }
      }
      if (act_mask == 0U) continue;
      const float* vv = V_all + static_cast<size_t>(k_start + ki) * 256U;
      while (act_mask) {
        const uint32_t h = static_cast<uint32_t>(__builtin_ctz(act_mask));
        act_mask &= act_mask - 1U;
        float* ov = ot + static_cast<size_t>(h) * 256U;
        const float w = w16[h];
#if defined(__AVX512F__)
        const __m512 vw = _mm512_set1_ps(w);
        for (uint32_t d = 0; d < 256U; d += 32U) {
          _mm512_storeu_ps(ov + d, _mm512_fmadd_ps(vw, _mm512_loadu_ps(vv + d), _mm512_loadu_ps(ov + d)));
          _mm512_storeu_ps(ov + d + 16U, _mm512_fmadd_ps(vw, _mm512_loadu_ps(vv + d + 16U), _mm512_loadu_ps(ov + d + 16U)));
        }
#elif defined(__AVX2__)
        const __m256 vw = _mm256_set1_ps(w);
        for (uint32_t d = 0; d < 256U; d += 16U) {
          _mm256_storeu_ps(ov + d, _mm256_fmadd_ps(vw, _mm256_loadu_ps(vv + d), _mm256_loadu_ps(ov + d)));
          _mm256_storeu_ps(ov + d + 8U, _mm256_fmadd_ps(vw, _mm256_loadu_ps(vv + d + 8U), _mm256_loadu_ps(ov + d + 8U)));
        }
#else
        for (uint32_t d = 0; d < 256U; ++d) ov[d] += w * vv[d];
#endif
      }
    }
    for (uint32_t h = 0; h < 16U; ++h) {
      const float inv_l = (l_sum[h] > 0.0f) ? (1.0f / l_sum[h]) : 0.0f;
      float* ov = ot + static_cast<size_t>(h) * 256U;
#if defined(__AVX2__)
      const __m256 vi = _mm256_set1_ps(inv_l);
      for (uint32_t d = 0; d < 256U; d += 8U) {
        _mm256_storeu_ps(ov + d, _mm256_mul_ps(_mm256_loadu_ps(ov + d), vi));
      }
#else
      for (uint32_t d = 0; d < 256U; ++d) ov[d] *= inv_l;
#endif
    }
  });
  return 0;
}

static inline uint16_t F32ToBf16U16Fast(float x) {
  uint32_t u = 0;
  std::memcpy(&u, &x, 4);
  if ((u & 0x7F800000U) == 0U) return 0U;
  uint32_t lsb = (u >> 16) & 1U;
  return static_cast<uint16_t>((u + 0x7FFFU + lsb) >> 16);
}

int nc16_v7_hc_read_rmsnorm_f32(void* handle, const float* streams,
                                const float* read_logit, const float* norm_w,
                                uint32_t L, float rms_eps, float* out_x_norm) {
  if (!handle || !streams || !read_logit || !norm_w || !out_x_norm) return -1;
  auto* ctx = static_cast<V7RepackContext*>(handle);
  float rw[3];
  for (int s = 0; s < 3; ++s) {
    const double v = std::max(-60.0, std::min(60.0, static_cast<double>(read_logit[s])));
    rw[s] = static_cast<float>(1.0 / (1.0 + std::exp(-v)));
  }
  ctx->pool->ParallelFor(L, [&](size_t t) {
    const float* s0 = streams + (t * 3U + 0U) * 3072U;
    const float* s1 = streams + (t * 3U + 1U) * 3072U;
    const float* s2 = streams + (t * 3U + 2U) * 3072U;
    float* dst = out_x_norm + t * 3072U;
#if defined(__AVX512F__)
    const __m512 vrw0 = _mm512_set1_ps(rw[0]);
    const __m512 vrw1 = _mm512_set1_ps(rw[1]);
    const __m512 vrw2 = _mm512_set1_ps(rw[2]);
    for (uint32_t d = 0; d < 3072U; d += 16U) {
      const __m512 v = _mm512_fmadd_ps(
          vrw2, _mm512_loadu_ps(s2 + d),
          _mm512_fmadd_ps(vrw0, _mm512_loadu_ps(s0 + d),
                          _mm512_mul_ps(vrw1, _mm512_loadu_ps(s1 + d))));
      _mm512_storeu_ps(dst + d, Bf16RoundF32x16(v));
    }
    // Sequential scalar sum preserves the exact reference reduction order.
    float ss = 0.0f;
    for (uint32_t d = 0; d < 3072U; ++d) ss += dst[d] * dst[d];
    const float inv_rms = 1.0f / std::sqrt(ss * (1.0f / 3072.0f) + rms_eps);
    const __m512 vinv = _mm512_set1_ps(inv_rms);
    for (uint32_t d = 0; d < 3072U; d += 16U) {
      const __m512 v = _mm512_mul_ps(
          _mm512_mul_ps(_mm512_loadu_ps(dst + d), vinv),
          _mm512_loadu_ps(norm_w + d));
      _mm512_storeu_ps(dst + d, Bf16RoundF32x16(v));
    }
#else
    float ss = 0.0f;
    for (uint32_t d = 0; d < 3072U; ++d) {
      const float x = Bf16RoundF32(rw[0] * s0[d] + rw[1] * s1[d] + rw[2] * s2[d]);
      dst[d] = x;
      ss += x * x;
    }
    const float inv_rms = 1.0f / std::sqrt(ss * (1.0f / 3072.0f) + rms_eps);
    for (uint32_t d = 0; d < 3072U; ++d) {
      dst[d] = Bf16RoundF32(dst[d] * inv_rms * norm_w[d]);
    }
#endif
  });
  return 0;
}

int nc16_v7_hc_write_f32(void* handle, float* streams_io, const float* upd,
                         const float* write_logit, const float* ret_logit,
                         uint32_t L, float max_forget) {
  if (!handle || !streams_io || !upd || !write_logit || !ret_logit) return -1;
  auto* ctx = static_cast<V7RepackContext*>(handle);
  float ww[3], rt[3];
  for (int s = 0; s < 3; ++s) {
    const double wv = std::max(-60.0, std::min(60.0, static_cast<double>(write_logit[s])));
    const double rv = std::max(-60.0, std::min(60.0, static_cast<double>(-ret_logit[s])));
    ww[s] = static_cast<float>(2.0 / (1.0 + std::exp(-wv)));
    rt[s] = static_cast<float>(1.0 - static_cast<double>(max_forget) / (1.0 + std::exp(-rv)));
  }
  ctx->pool->ParallelFor(L, [&](size_t t) {
    float* s0 = streams_io + (t * 3U + 0U) * 3072U;
    float* s1 = streams_io + (t * 3U + 1U) * 3072U;
    float* s2 = streams_io + (t * 3U + 2U) * 3072U;
    const float* u = upd + t * 3072U;
#if defined(__AVX512F__)
    const __m512 vww0 = _mm512_set1_ps(ww[0]);
    const __m512 vww1 = _mm512_set1_ps(ww[1]);
    const __m512 vww2 = _mm512_set1_ps(ww[2]);
    const __m512 vrt0 = _mm512_set1_ps(rt[0]);
    const __m512 vrt1 = _mm512_set1_ps(rt[1]);
    const __m512 vrt2 = _mm512_set1_ps(rt[2]);
    for (uint32_t d = 0; d < 3072U; d += 16U) {
      const __m512 vud = Bf16RoundF32x16(_mm512_loadu_ps(u + d));
      const __m512 v0 = _mm512_add_ps(
          _mm512_mul_ps(vrt0, _mm512_loadu_ps(s0 + d)),
          _mm512_mul_ps(vww0, vud));
      const __m512 v1 = _mm512_add_ps(
          _mm512_mul_ps(vrt1, _mm512_loadu_ps(s1 + d)),
          _mm512_mul_ps(vww1, vud));
      const __m512 v2 = _mm512_add_ps(
          _mm512_mul_ps(vrt2, _mm512_loadu_ps(s2 + d)),
          _mm512_mul_ps(vww2, vud));
      _mm512_storeu_ps(s0 + d, Bf16RoundF32x16(v0));
      _mm512_storeu_ps(s1 + d, Bf16RoundF32x16(v1));
      _mm512_storeu_ps(s2 + d, Bf16RoundF32x16(v2));
    }
#else
    for (uint32_t d = 0; d < 3072U; ++d) {
      const float ud = Bf16RoundF32(u[d]);
      s0[d] = Bf16RoundF32(rt[0] * s0[d] + ww[0] * ud);
      s1[d] = Bf16RoundF32(rt[1] * s1[d] + ww[1] * ud);
      s2[d] = Bf16RoundF32(rt[2] * s2[d] + ww[2] * ud);
    }
#endif
  });
  return 0;
}

int nc16_v7_hc_write_read_rmsnorm_f32(
    void* handle, float* streams_io, const float* upd, const float* write_logit,
    const float* ret_logit, const float* read_logit, const float* norm_w,
    uint32_t L, float max_forget, float rms_eps, float* out_x_norm) {
  if (!handle || !streams_io || !upd || !write_logit || !ret_logit ||
      !read_logit || !norm_w || !out_x_norm) {
    return -1;
  }
  auto* ctx = static_cast<V7RepackContext*>(handle);
  float ww[3], rt[3], rw[3];
  for (int s = 0; s < 3; ++s) {
    const double wv = std::max(-60.0, std::min(60.0, static_cast<double>(write_logit[s])));
    const double rv = std::max(-60.0, std::min(60.0, static_cast<double>(-ret_logit[s])));
    const double rdv = std::max(-60.0, std::min(60.0, static_cast<double>(read_logit[s])));
    ww[s] = static_cast<float>(2.0 / (1.0 + std::exp(-wv)));
    rt[s] = static_cast<float>(1.0 - static_cast<double>(max_forget) / (1.0 + std::exp(-rv)));
    rw[s] = static_cast<float>(1.0 / (1.0 + std::exp(-rdv)));
  }
  ctx->pool->ParallelFor(L, [&](size_t t) {
    float* s0 = streams_io + (t * 3U + 0U) * 3072U;
    float* s1 = streams_io + (t * 3U + 1U) * 3072U;
    float* s2 = streams_io + (t * 3U + 2U) * 3072U;
    const float* u = upd + t * 3072U;
    float* dst = out_x_norm + t * 3072U;
#if defined(__AVX512F__)
    const __m512 vww0 = _mm512_set1_ps(ww[0]);
    const __m512 vww1 = _mm512_set1_ps(ww[1]);
    const __m512 vww2 = _mm512_set1_ps(ww[2]);
    const __m512 vrt0 = _mm512_set1_ps(rt[0]);
    const __m512 vrt1 = _mm512_set1_ps(rt[1]);
    const __m512 vrt2 = _mm512_set1_ps(rt[2]);
    const __m512 vrw0 = _mm512_set1_ps(rw[0]);
    const __m512 vrw1 = _mm512_set1_ps(rw[1]);
    const __m512 vrw2 = _mm512_set1_ps(rw[2]);
    for (uint32_t d = 0; d < 3072U; d += 16U) {
      const __m512 vud = Bf16RoundF32x16(_mm512_loadu_ps(u + d));
      const __m512 ns0 = Bf16RoundF32x16(_mm512_add_ps(
          _mm512_mul_ps(vrt0, _mm512_loadu_ps(s0 + d)),
          _mm512_mul_ps(vww0, vud)));
      const __m512 ns1 = Bf16RoundF32x16(_mm512_add_ps(
          _mm512_mul_ps(vrt1, _mm512_loadu_ps(s1 + d)),
          _mm512_mul_ps(vww1, vud)));
      const __m512 ns2 = Bf16RoundF32x16(_mm512_add_ps(
          _mm512_mul_ps(vrt2, _mm512_loadu_ps(s2 + d)),
          _mm512_mul_ps(vww2, vud)));
      _mm512_storeu_ps(s0 + d, ns0);
      _mm512_storeu_ps(s1 + d, ns1);
      _mm512_storeu_ps(s2 + d, ns2);
      const __m512 vx = _mm512_fmadd_ps(
          vrw2, ns2,
          _mm512_fmadd_ps(vrw0, ns0, _mm512_mul_ps(vrw1, ns1)));
      _mm512_storeu_ps(dst + d, Bf16RoundF32x16(vx));
    }
    float ss = 0.0f;
    for (uint32_t d = 0; d < 3072U; ++d) ss += dst[d] * dst[d];
    const float inv_rms = 1.0f / std::sqrt(ss * (1.0f / 3072.0f) + rms_eps);
    const __m512 vinv = _mm512_set1_ps(inv_rms);
    for (uint32_t d = 0; d < 3072U; d += 16U) {
      const __m512 v = _mm512_mul_ps(
          _mm512_mul_ps(_mm512_loadu_ps(dst + d), vinv),
          _mm512_loadu_ps(norm_w + d));
      _mm512_storeu_ps(dst + d, Bf16RoundF32x16(v));
    }
#else
    float ss = 0.0f;
    for (uint32_t d = 0; d < 3072U; ++d) {
      const float ud = Bf16RoundF32(u[d]);
      const float ns0 = Bf16RoundF32(rt[0] * s0[d] + ww[0] * ud);
      const float ns1 = Bf16RoundF32(rt[1] * s1[d] + ww[1] * ud);
      const float ns2 = Bf16RoundF32(rt[2] * s2[d] + ww[2] * ud);
      s0[d] = ns0;
      s1[d] = ns1;
      s2[d] = ns2;
      const float x = Bf16RoundF32(rw[0] * ns0 + rw[1] * ns1 + rw[2] * ns2);
      dst[d] = x;
      ss += x * x;
    }
    const float inv_rms = 1.0f / std::sqrt(ss * (1.0f / 3072.0f) + rms_eps);
    for (uint32_t d = 0; d < 3072U; ++d) {
      dst[d] = Bf16RoundF32(dst[d] * inv_rms * norm_w[d]);
    }
#endif
  });
  return 0;
}

int nc16_v7_router_top10_f32(void* handle, const float* logits,
                             const float* biases, uint32_t L, float route_scale,
                             int32_t* out_ids, float* out_wts) {
  if (!handle || !logits || !biases || !out_ids || !out_wts) return -1;
  auto* ctx = static_cast<V7RepackContext*>(handle);
  ctx->pool->ParallelFor(L, [&](size_t t) {
    const float* lg = logits + t * 512U;
    alignas(64) float sc[512];
    alignas(64) float ky[512];
#if defined(__AVX512F__)
    const __m512 vmin = _mm512_set1_ps(-40.0f);
    const __m512 vmax = _mm512_set1_ps(40.0f);
    const __m512 vzero = _mm512_setzero_ps();
    const __m512 vone = _mm512_set1_ps(1.0f);
    for (uint32_t e = 0; e < 512U; e += 16U) {
      const __m512 v = _mm512_min_ps(
          _mm512_max_ps(_mm512_loadu_ps(lg + e), vmin), vmax);
      const __m512 ve = FastExp16Avx512(_mm512_sub_ps(vzero, v));
      const __m512 s = _mm512_div_ps(vone, _mm512_add_ps(vone, ve));
      _mm512_store_ps(sc + e, s);
      _mm512_storeu_ps(ky + e,
                       _mm512_add_ps(s, _mm512_loadu_ps(biases + e)));
    }
    int32_t* ids = out_ids + t * 10U;
    float* wts = out_wts + t * 10U;
    float w_sum = 0.0f;
    for (uint32_t k = 0; k < 10U; ++k) {
      __m512 vmx = _mm512_load_ps(ky);
      for (uint32_t e = 16U; e < 512U; e += 16U) {
        vmx = _mm512_max_ps(vmx, _mm512_load_ps(ky + e));
      }
      const float best = _mm512_reduce_max_ps(vmx);
      int32_t best_i = 0;
      if (best > -1e30f) {
        const __m512 vb = _mm512_set1_ps(best);
        for (uint32_t e = 0; e < 512U; e += 16U) {
          const __mmask16 m = _mm512_cmp_ps_mask(
              _mm512_load_ps(ky + e), vb, _CMP_EQ_OQ);
          if (m) {
            best_i = static_cast<int32_t>(e + __builtin_ctz(
                                                     static_cast<unsigned>(m)));
            break;
          }
        }
      }
      ids[k] = best_i;
      wts[k] = sc[best_i];
      w_sum += sc[best_i];
      ky[best_i] = -1e30f;
    }
    const float denom = std::max(w_sum, 6.103515625e-5f);
    const float fac = route_scale / denom;
    for (uint32_t k = 0; k < 10U; ++k) wts[k] *= fac;
#else
    for (uint32_t e = 0; e < 512U; ++e) {
      const float v = std::max(-40.0f, std::min(40.0f, lg[e]));
      sc[e] = 1.0f / (1.0f + std::exp(-v));
      ky[e] = sc[e] + biases[e];
    }
    int32_t* ids = out_ids + t * 10U;
    float* wts = out_wts + t * 10U;
    float w_sum = 0.0f;
    for (uint32_t k = 0; k < 10U; ++k) {
      float best = -1e30f;
      int32_t best_i = 0;
      for (uint32_t e = 0; e < 512U; ++e) {
        if (ky[e] > best) {
          best = ky[e];
          best_i = static_cast<int32_t>(e);
        }
      }
      ids[k] = best_i;
      wts[k] = sc[best_i];
      w_sum += sc[best_i];
      ky[best_i] = -1e30f;
    }
    const float denom = std::max(w_sum, 6.103515625e-5f);
    const float fac = route_scale / denom;
    for (uint32_t k = 0; k < 10U; ++k) wts[k] *= fac;
#endif
  });
  return 0;
}

int nc16_v7_clamped_relu2_f32(void* handle, float* x_io, size_t n_elems,
                              float clamp_val) {
  if (!handle || !x_io) return -1;
  auto* ctx = static_cast<V7RepackContext*>(handle);
  g_relu2_lut.Ensure(clamp_val);
  const float* lut = g_relu2_lut.tbl;
  const size_t chunk = 4096U;
  const size_t n_chunks = (n_elems + chunk - 1U) / chunk;
  ctx->pool->ParallelFor(n_chunks, [&](size_t c) {
    const size_t i0 = c * chunk;
    const size_t i1 = std::min(n_elems, i0 + chunk);
    size_t i = i0;
#if defined(__AVX512F__)
    {
      const __m512 vzero = _mm512_setzero_ps();
      const __m512i v7fff = _mm512_set1_epi32(0x7FFF);
      const __m512i vone = _mm512_set1_epi32(1);
      const __m512i vmask = _mm512_set1_epi32(0x7FFF);
      for (; i + 16U <= i1; i += 16U) {
        const __m512 v = _mm512_loadu_ps(x_io + i);
        const __m512i u = _mm512_castps_si512(v);
        const __m512i lsb =
            _mm512_and_si512(_mm512_srli_epi32(u, 16), vone);
        const __m512i h = _mm512_and_si512(
            _mm512_srli_epi32(
                _mm512_add_epi32(u, _mm512_add_epi32(v7fff, lsb)), 16),
            vmask);
        const __mmask16 keep = static_cast<__mmask16>(
            ~_mm512_cmp_ps_mask(v, vzero, _CMP_LE_OQ));
        const __m512 out =
            _mm512_mask_i32gather_ps(vzero, keep, h, lut, 4);
        _mm512_storeu_ps(x_io + i, out);
      }
    }
#endif
    for (; i < i1; ++i) {
      float v = x_io[i];
      if (v <= 0.0f) {
        x_io[i] = 0.0f;
      } else {
        uint32_t u = 0;
        std::memcpy(&u, &v, 4);
        const uint32_t h = ((u + 0x7FFFU + ((u >> 16) & 1U)) >> 16) & 0x7FFFU;
        x_io[i] = lut[h];
      }
    }
  });
  return 0;
}

static int PackGdpInputsProjImpl(
    void* handle, uint32_t L, const float* proj_18528, const float* cw_v,
    const float* cw_k, const float* cw_q, const float* a_log,
    const float* dt_bias, const float* o_norm, const float* S_init,
    const float* cv_init, const float* ck_init, const float* cq_init,
    uint8_t* dst_raw_u8, uint32_t* out_bad_mask) {
  if (!handle || (L % 16U) != 0U || !proj_18528 || !cw_v || !cw_k || !cw_q ||
      !a_log || !dt_bias || !o_norm || !dst_raw_u8) {
    return -1;
  }
  const bool warm = (S_init != nullptr);
  if (warm && (!cv_init || !ck_init || !cq_init)) return -1;
  auto* ctx = static_cast<V7RepackContext*>(handle);
  constexpr size_t kProjStride = 18528U;
  constexpr size_t kTokBytes = 1600U;
  constexpr size_t kPktBytes = 6400U;
  const size_t n_tok_grps = L / 4U;
  const size_t hdr_pkts = warm ? 4U : 1U;
  const size_t pkts_per_col = 3U * (hdr_pkts + n_tok_grps);
  const size_t col_stride = pkts_per_col * kPktBytes;

  uint16_t masks_bf16[4 * 8 * 8] = {};
  const uint16_t kOneBf16 = 0x3F80U;
  for (int r = 0; r < 8; ++r) {
    for (int c = 0; c < 8; ++c) {
      if (c < r) masks_bf16[0 * 64 + r * 8 + c] = kOneBf16;
      const int qmax = r * 3 + 2;
      for (int cb = 0; cb < 3; ++cb) {
        if (cb * 8 + c <= qmax) {
          masks_bf16[(1 + cb) * 64 + r * 8 + c] = kOneBf16;
        }
      }
    }
  }
  auto pack_op = [](int a, int b, int c, int pm = 0, int psrc = 0, int pdst = 0) -> int32_t {
    return a | (b << 5) | (c << 10) | (pm << 15) | (psrc << 18) | (pdst << 23);
  };
  const int32_t inv_ops[19] = {
      pack_op(0, 0, 20, 1, 0, 22),   pack_op(20, 20, 21, 2, 20, 23),
      pack_op(22, 23, 20, 2, 21, 23), pack_op(20, 23, 6, 0, 0, 0),
      pack_op(2, 2, 20, 1, 2, 22),   pack_op(20, 20, 21, 2, 20, 23),
      pack_op(22, 23, 20, 2, 21, 23), pack_op(20, 23, 8, 0, 0, 0),
      pack_op(5, 5, 20, 1, 5, 22),   pack_op(20, 20, 21, 2, 20, 23),
      pack_op(22, 23, 20, 2, 21, 23), pack_op(20, 23, 11, 0, 0, 0),
      pack_op(1, 6, 20, 0, 0, 0),    pack_op(8, 20, 21, 4, 21, 7),
      pack_op(4, 8, 20, 0, 0, 0),    pack_op(11, 20, 21, 4, 21, 10),
      pack_op(3, 6, 20, 0, 0, 0),    pack_op(4, 7, 21, 3, 21, 20),
      pack_op(11, 20, 21, 4, 21, 9),
  };

  std::atomic<uint32_t> bad_mask{0};
  ctx->pool->ParallelFor(24U, [&](size_t h) {
    // Exact bad_heads check: max over 8-token chunks of sum(exp(a_log[h]) * softplus(dec + dt_bias[h])) > 6.0
    const double a_exp = std::exp(static_cast<double>(a_log[h]));
    const double dt_b = static_cast<double>(dt_bias[h]);
    bool is_bad = false;
    for (uint32_t c0 = 0; c0 < L && !is_bad; c0 += 8U) {
      double cg = 0.0;
      for (uint32_t ci = 0; ci < 8U; ++ci) {
        const double sp_arg =
            static_cast<double>(
                proj_18528[static_cast<size_t>(c0 + ci) * kProjStride + 18504U +
                           h]) +
            dt_b;
        const double sp =
            (sp_arg > 20.0)
                ? sp_arg
                : std::log1p(std::exp(std::max(-60.0, std::min(20.0, sp_arg))));
        cg += a_exp * sp;
      }
      if (cg > 6.0) is_bad = true;
    }
    if (is_bad) bad_mask.fetch_or(1U << h, std::memory_order_relaxed);

    const size_t col = h / 3U;
    const size_t r = h % 3U;
    uint8_t* col_base = dst_raw_u8 + col * col_stride;

    uint8_t* hdr = col_base + r * kPktBytes;
    std::memset(hdr, 0, kPktBytes);
    uint16_t* cw_dst = reinterpret_cast<uint16_t*>(hdr);
    const float* cwv_h = cw_v + h * 192U * 4U;
    const float* cwk_h = cw_k + h * 384U * 4U;
    const float* cwq_h = cw_q + h * 128U * 4U;
    for (uint32_t kt = 0; kt < 4U; ++kt) {
      uint16_t* row = cw_dst + kt * 704U;
      for (uint32_t c = 0; c < 192U; ++c) row[c] = F32ToBf16U16Fast(cwv_h[c * 4U + kt]);
      for (uint32_t c = 0; c < 384U; ++c) row[192U + c] = F32ToBf16U16Fast(cwk_h[c * 4U + kt]);
      for (uint32_t c = 0; c < 128U; ++c) row[576U + c] = F32ToBf16U16Fast(cwq_h[c * 4U + kt]);
    }
    uint16_t* on_dst = reinterpret_cast<uint16_t*>(hdr + 5632U);
    const float* on_h = o_norm + h * 64U;
    for (uint32_t d = 0; d < 64U; ++d) on_dst[d] = F32ToBf16U16Fast(on_h[d] * 8.0f);
    float params2[2] = {
        is_bad ? -static_cast<float>(std::exp(-10.0))
               : -static_cast<float>(a_exp),
        is_bad ? 0.0f : dt_bias[h],
    };
    std::memcpy(hdr + 5760U, params2, 8);
    std::memcpy(hdr + 5768U, inv_ops, sizeof(inv_ops));
    std::memcpy(hdr + 5888U, masks_bf16, sizeof(masks_bf16));

    if (warm) {
      // Warm pkt 1: conv_init [3_tok, 704_bf16] = 4,224 B
      uint8_t* conv_pkt = col_base + (3U + r) * kPktBytes;
      std::memset(conv_pkt, 0, kPktBytes);
      uint16_t* c_dst = reinterpret_cast<uint16_t*>(conv_pkt);
      const float* cv_h = cv_init + h * 192U * 3U;
      const float* ck_h = ck_init + h * 384U * 3U;
      const float* cq_h = cq_init + h * 128U * 3U;
      for (uint32_t kt = 0; kt < 3U; ++kt) {
        uint16_t* row = c_dst + kt * 704U;
        for (uint32_t c = 0; c < 192U; ++c) row[c] = F32ToBf16U16Fast(cv_h[c * 3U + kt]);
        for (uint32_t c = 0; c < 384U; ++c) row[192U + c] = F32ToBf16U16Fast(ck_h[c * 3U + kt]);
        for (uint32_t c = 0; c < 128U; ++c) row[576U + c] = F32ToBf16U16Fast(cq_h[c * 3U + kt]);
      }
      // Warm pkts 2 & 3: S_init [128, 64] packed into 128 x 72B BFP16EBS8 blocks (2 x 4,608 B)
      uint8_t* slo_pkt = col_base + (6U + r) * kPktBytes;
      uint8_t* shi_pkt = col_base + (9U + r) * kPktBytes;
      std::memset(slo_pkt, 0, kPktBytes);
      std::memset(shi_pkt, 0, kPktBytes);
      const float* s_src = S_init + h * 128U * 64U;
      for (size_t blk = 0; blk < 128U; ++blk) {
        uint8_t* dst_blk = (blk < 64U) ? (slo_pkt + blk * 72U)
                                       : (shi_pkt + (blk - 64U) * 72U);
        if (is_bad) {
          std::memset(dst_blk, 0, 72U);
          continue;
        }
        const size_t a = (blk >> 5) & 3U;
        const size_t b = (blk >> 1) & 15U;
        const size_t c = blk & 1U;
        for (size_t d = 0; d < 8U; ++d) {
          alignas(32) float vals[8];
          const size_t col_s = a * 16U + c * 8U + d;
          for (size_t e = 0; e < 8U; ++e) {
            vals[e] = s_src[(b * 8U + e) * 64U + col_s];
          }
          QuantBfp16Ebs8(vals, dst_blk + d * 9U);
        }
      }
    }

    const size_t off_g = h * 64U;
    const size_t off_v = 1536U + h * 192U;
    const size_t off_k = 6144U + h * 384U;
    const size_t off_q = 15360U + h * 128U;
    const size_t off_b = 18432U + h * 3U;
    const size_t off_d = 18504U + h;

    for (size_t grp = 0; grp < n_tok_grps; ++grp) {
      uint8_t* pkt = col_base + ((hdr_pkts + grp) * 3U + r) * kPktBytes;
      for (size_t ti = 0; ti < 4U; ++ti) {
        const size_t t = grp * 4U + ti;
        const float* pr = proj_18528 + t * kProjStride;
        uint8_t* tb = pkt + ti * kTokBytes;
        const float* vp = pr + off_v;
        const float* kp = pr + off_k;
        const float* qp = pr + off_q;
        const float* gp = pr + off_g;
        const float* bp = pr + off_b;
        uint16_t* u16_dst = reinterpret_cast<uint16_t*>(tb);
        for (uint32_t i = 0; i < 192U; ++i) u16_dst[i] = F32ToBf16U16Fast(vp[i]);
        for (uint32_t i = 0; i < 384U; ++i) u16_dst[192U + i] = F32ToBf16U16Fast(kp[i]);
        for (uint32_t i = 0; i < 128U; ++i) u16_dst[576U + i] = F32ToBf16U16Fast(qp[i]);
        for (uint32_t i = 0; i < 64U; ++i) u16_dst[704U + i] = F32ToBf16U16Fast(gp[i]);
        float m4[4] = {bp[0], bp[1], bp[2], is_bad ? 0.0f : pr[off_d]};
        std::memcpy(tb + 1536U, m4, 16);
        std::memset(tb + 1552U, 0, 48);
      }
    }
  });
  if (out_bad_mask) *out_bad_mask = bad_mask.load();
  return 0;
}

int nc16_v7_pack_gdp_inputs_proj(
    void* handle, uint32_t L, const float* proj_18528, const float* cw_v,
    const float* cw_k, const float* cw_q, const float* a_log,
    const float* dt_bias, const float* o_norm, uint8_t* dst_raw_u8,
    uint32_t* out_bad_mask) {
  return PackGdpInputsProjImpl(handle, L, proj_18528, cw_v, cw_k, cw_q, a_log,
                               dt_bias, o_norm, nullptr, nullptr, nullptr,
                               nullptr, dst_raw_u8, out_bad_mask);
}

int nc16_v7_pack_gdp_inputs_proj_warm(
    void* handle, uint32_t L, const float* proj_18528, const float* cw_v,
    const float* cw_k, const float* cw_q, const float* a_log,
    const float* dt_bias, const float* o_norm, const float* S_init,
    const float* cv_init, const float* ck_init, const float* cq_init,
    uint8_t* dst_raw_u8, uint32_t* out_bad_mask) {
  return PackGdpInputsProjImpl(handle, L, proj_18528, cw_v, cw_k, cw_q, a_log,
                               dt_bias, o_norm, S_init, cv_init, ck_init,
                               cq_init, dst_raw_u8, out_bad_mask);
}

int nc16_v7_gdp_recurrence_proj_f32(
    void* handle, uint32_t n_tokens, const int32_t* head_ids, uint32_t n_heads,
    const float* proj_18528, const float* cw_v, const float* cw_k,
    const float* cw_q, const float* a_log, const float* dt_bias,
    const float* o_norm, float* S_io, float* cv_io, float* ck_io, float* cq_io,
    uint32_t ckpt_after_step, float* ckpt_S_out, float* ckpt_cv_out,
    float* ckpt_ck_out, float* ckpt_cq_out, float* y_out) {
  if (!handle || !head_ids || n_heads == 0 || !proj_18528 || !cw_v || !cw_k ||
      !cw_q || !a_log || !dt_bias || !o_norm || !S_io || !cv_io || !ck_io ||
      !cq_io || !y_out) {
    return -1;
  }
  auto* ctx = static_cast<V7RepackContext*>(handle);
  constexpr size_t kProjStride = 18528U;
  constexpr float kL2Eps = 1e-6f;
  constexpr float kGdpNormEps = 1e-5f;
  const float inv_sqrt_k = 1.0f / std::sqrt(128.0f);
#if defined(__AVX2__)
  auto silu_avx2_inplace = [](float* __restrict v, uint32_t n) {
    const __m256 v_min = _mm256_set1_ps(-60.0f);
    const __m256 v_max = _mm256_set1_ps(60.0f);
    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_one = _mm256_set1_ps(1.0f);
    for (uint32_t i = 0; i < n; i += 8U) {
      const __m256 vx = _mm256_load_ps(v + i);
      const __m256 vneg = _mm256_sub_ps(v_zero, _mm256_min_ps(v_max, _mm256_max_ps(v_min, vx)));
      const __m256 ex = FastExp8Avx2(vneg);
      _mm256_store_ps(v + i, _mm256_div_ps(vx, _mm256_add_ps(v_one, ex)));
    }
  };
#else
  auto silu = [](float x) -> float {
    float xc = x < -60.0f ? -60.0f : (x > 60.0f ? 60.0f : x);
    return x / (1.0f + std::exp(-xc));
  };
#endif

  ctx->pool->ParallelFor(n_heads, [&](size_t hi) {
    const uint32_t h = static_cast<uint32_t>(head_ids[hi]);
    float* S = S_io + hi * 128U * 64U;
    float* cv = cv_io + hi * 3U * 64U * 3U;
    float* ck = ck_io + hi * 3U * 128U * 3U;
    float* cq = cq_io + hi * 128U * 3U;
    const float* cw_vh = cw_v + static_cast<size_t>(h) * 3U * 64U * 4U;
    const float* cw_kh = cw_k + static_cast<size_t>(h) * 3U * 128U * 4U;
    const float* cw_qh = cw_q + static_cast<size_t>(h) * 128U * 4U;
    const double a_exp = std::exp(static_cast<double>(a_log[h]));
    const double dt_b = static_cast<double>(dt_bias[h]);
    const float* on_h = o_norm + static_cast<size_t>(h) * 64U;

    const size_t off_g = h * 64U;
    const size_t off_v = 1536U + h * 192U;
    const size_t off_k = 6144U + h * 384U;
    const size_t off_q = 15360U + h * 128U;
    const size_t off_b = 18432U + h * 3U;
    const size_t off_d = 18504U + h;

    alignas(64) float vc[3][64];
    alignas(64) float kc[3][128];
    alignas(64) float qc[128];
    alignas(64) float out_t[64];

    for (uint32_t t = 0; t < n_tokens; ++t) {
      const float* pr = proj_18528 + static_cast<size_t>(t) * kProjStride;
      const float* vt = pr + off_v;
      const float* kt = pr + off_k;
      const float* qt = pr + off_q;
      const float* gt = pr + off_g;
      const float* bt_in = pr + off_b;
      const float dt_in = pr[off_d];

      for (uint32_t u = 0; u < 3U; ++u) {
        for (uint32_t d = 0; d < 64U; ++d) {
          const float v_in = Bf16RoundF32(vt[u * 64U + d]);
          float* c = cv + (u * 64U + d) * 3U;
          const float* w = cw_vh + (u * 64U + d) * 4U;
          vc[u][d] = c[0] * w[0] + c[1] * w[1] + c[2] * w[2] + v_in * w[3];
          c[0] = c[1]; c[1] = c[2]; c[2] = v_in;
        }
#if defined(__AVX2__)
        silu_avx2_inplace(vc[u], 64U);
#else
        for (uint32_t d = 0; d < 64U; ++d) vc[u][d] = silu(vc[u][d]);
#endif
        for (uint32_t d = 0; d < 128U; ++d) {
          const float k_in = Bf16RoundF32(kt[u * 128U + d]);
          float* c = ck + (u * 128U + d) * 3U;
          const float* w = cw_kh + (u * 128U + d) * 4U;
          kc[u][d] = c[0] * w[0] + c[1] * w[1] + c[2] * w[2] + k_in * w[3];
          c[0] = c[1]; c[1] = c[2]; c[2] = k_in;
        }
#if defined(__AVX2__)
        silu_avx2_inplace(kc[u], 128U);
        __m256 vss = _mm256_setzero_ps();
        for (uint32_t d = 0; d < 128U; d += 8U) {
          const __m256 vk = _mm256_load_ps(kc[u] + d);
          vss = _mm256_fmadd_ps(vk, vk, vss);
        }
        alignas(32) float stmp[8];
        _mm256_store_ps(stmp, vss);
        const float k_ss = stmp[0] + stmp[1] + stmp[2] + stmp[3] + stmp[4] + stmp[5] + stmp[6] + stmp[7];
        const __m256 vkinv = _mm256_set1_ps(1.0f / std::sqrt(k_ss + kL2Eps));
        for (uint32_t d = 0; d < 128U; d += 8U) {
          _mm256_store_ps(kc[u] + d, _mm256_mul_ps(_mm256_load_ps(kc[u] + d), vkinv));
        }
#else
        float k_ss = 0.0f;
        for (uint32_t d = 0; d < 128U; ++d) {
          kc[u][d] = silu(kc[u][d]);
          k_ss += kc[u][d] * kc[u][d];
        }
        const float k_inv = 1.0f / std::sqrt(k_ss + kL2Eps);
        for (uint32_t d = 0; d < 128U; ++d) kc[u][d] *= k_inv;
#endif
      }

      for (uint32_t d = 0; d < 128U; ++d) {
        const float q_in = Bf16RoundF32(qt[d]);
        float* c = cq + d * 3U;
        const float* w = cw_qh + d * 4U;
        qc[d] = c[0] * w[0] + c[1] * w[1] + c[2] * w[2] + q_in * w[3];
        c[0] = c[1]; c[1] = c[2]; c[2] = q_in;
      }
#if defined(__AVX2__)
      silu_avx2_inplace(qc, 128U);
      {
        __m256 vss = _mm256_setzero_ps();
        for (uint32_t d = 0; d < 128U; d += 8U) {
          const __m256 vq = _mm256_load_ps(qc + d);
          vss = _mm256_fmadd_ps(vq, vq, vss);
        }
        alignas(32) float stmp[8];
        _mm256_store_ps(stmp, vss);
        const float q_ss = stmp[0] + stmp[1] + stmp[2] + stmp[3] + stmp[4] + stmp[5] + stmp[6] + stmp[7];
        const __m256 vqinv = _mm256_set1_ps(inv_sqrt_k / std::sqrt(q_ss + kL2Eps));
        for (uint32_t d = 0; d < 128U; d += 8U) {
          _mm256_store_ps(qc + d, _mm256_mul_ps(_mm256_load_ps(qc + d), vqinv));
        }
      }
#else
      float q_ss = 0.0f;
      for (uint32_t d = 0; d < 128U; ++d) {
        qc[d] = silu(qc[d]);
        q_ss += qc[d] * qc[d];
      }
      const float q_inv = inv_sqrt_k / std::sqrt(q_ss + kL2Eps);
      for (uint32_t d = 0; d < 128U; ++d) qc[d] *= q_inv;
#endif

      const double sp_in = static_cast<double>(dt_in) + dt_b;
      const double sp = (sp_in > 20.0)
                            ? sp_in
                            : std::log1p(std::exp(std::max(-60.0, std::min(20.0, sp_in))));
      const float dec = static_cast<float>(std::exp(std::max(-a_exp * sp, -100.0)));

#if defined(__AVX2__)
      {
        const __m256 vdec = _mm256_set1_ps(dec);
        for (uint32_t i = 0; i < 128U * 64U; i += 8U) {
          _mm256_storeu_ps(S + i, _mm256_mul_ps(_mm256_loadu_ps(S + i), vdec));
        }
      }
#else
      for (uint32_t i = 0; i < 128U * 64U; ++i) S[i] *= dec;
#endif

      for (uint32_t u = 0; u < 3U; ++u) {
        const float bc = bt_in[u] < -60.0f ? -60.0f : (bt_in[u] > 60.0f ? 60.0f : bt_in[u]);
        const float bu = 1.0f / (1.0f + std::exp(-bc));
#if defined(__AVX2__)
        __m256 p0 = _mm256_setzero_ps(), p1 = _mm256_setzero_ps(),
               p2 = _mm256_setzero_ps(), p3 = _mm256_setzero_ps(),
               p4 = _mm256_setzero_ps(), p5 = _mm256_setzero_ps(),
               p6 = _mm256_setzero_ps(), p7 = _mm256_setzero_ps();
        for (uint32_t k = 0; k < 128U; ++k) {
          const __m256 vk = _mm256_set1_ps(kc[u][k]);
          const float* sr = S + k * 64U;
          p0 = _mm256_fmadd_ps(vk, _mm256_loadu_ps(sr + 0), p0);
          p1 = _mm256_fmadd_ps(vk, _mm256_loadu_ps(sr + 8), p1);
          p2 = _mm256_fmadd_ps(vk, _mm256_loadu_ps(sr + 16), p2);
          p3 = _mm256_fmadd_ps(vk, _mm256_loadu_ps(sr + 24), p3);
          p4 = _mm256_fmadd_ps(vk, _mm256_loadu_ps(sr + 32), p4);
          p5 = _mm256_fmadd_ps(vk, _mm256_loadu_ps(sr + 40), p5);
          p6 = _mm256_fmadd_ps(vk, _mm256_loadu_ps(sr + 48), p6);
          p7 = _mm256_fmadd_ps(vk, _mm256_loadu_ps(sr + 56), p7);
        }
        const __m256 vbu = _mm256_set1_ps(bu);
        const __m256 d0 = _mm256_mul_ps(vbu, _mm256_sub_ps(_mm256_loadu_ps(vc[u] + 0), p0));
        const __m256 d1 = _mm256_mul_ps(vbu, _mm256_sub_ps(_mm256_loadu_ps(vc[u] + 8), p1));
        const __m256 d2 = _mm256_mul_ps(vbu, _mm256_sub_ps(_mm256_loadu_ps(vc[u] + 16), p2));
        const __m256 d3 = _mm256_mul_ps(vbu, _mm256_sub_ps(_mm256_loadu_ps(vc[u] + 24), p3));
        const __m256 d4 = _mm256_mul_ps(vbu, _mm256_sub_ps(_mm256_loadu_ps(vc[u] + 32), p4));
        const __m256 d5 = _mm256_mul_ps(vbu, _mm256_sub_ps(_mm256_loadu_ps(vc[u] + 40), p5));
        const __m256 d6 = _mm256_mul_ps(vbu, _mm256_sub_ps(_mm256_loadu_ps(vc[u] + 48), p6));
        const __m256 d7 = _mm256_mul_ps(vbu, _mm256_sub_ps(_mm256_loadu_ps(vc[u] + 56), p7));
        for (uint32_t k = 0; k < 128U; ++k) {
          const __m256 vk = _mm256_set1_ps(kc[u][k]);
          float* sr = S + k * 64U;
          _mm256_storeu_ps(sr + 0, _mm256_fmadd_ps(vk, d0, _mm256_loadu_ps(sr + 0)));
          _mm256_storeu_ps(sr + 8, _mm256_fmadd_ps(vk, d1, _mm256_loadu_ps(sr + 8)));
          _mm256_storeu_ps(sr + 16, _mm256_fmadd_ps(vk, d2, _mm256_loadu_ps(sr + 16)));
          _mm256_storeu_ps(sr + 24, _mm256_fmadd_ps(vk, d3, _mm256_loadu_ps(sr + 24)));
          _mm256_storeu_ps(sr + 32, _mm256_fmadd_ps(vk, d4, _mm256_loadu_ps(sr + 32)));
          _mm256_storeu_ps(sr + 40, _mm256_fmadd_ps(vk, d5, _mm256_loadu_ps(sr + 40)));
          _mm256_storeu_ps(sr + 48, _mm256_fmadd_ps(vk, d6, _mm256_loadu_ps(sr + 48)));
          _mm256_storeu_ps(sr + 56, _mm256_fmadd_ps(vk, d7, _mm256_loadu_ps(sr + 56)));
        }
#else
        float pred[64] = {};
        for (uint32_t k = 0; k < 128U; ++k)
          for (uint32_t v = 0; v < 64U; ++v) pred[v] += kc[u][k] * S[k * 64U + v];
        for (uint32_t k = 0; k < 128U; ++k)
          for (uint32_t v = 0; v < 64U; ++v) S[k * 64U + v] += kc[u][k] * bu * (vc[u][v] - pred[v]);
#endif
      }

#if defined(__AVX2__)
      {
        __m256 o0 = _mm256_setzero_ps(), o1 = _mm256_setzero_ps(),
               o2 = _mm256_setzero_ps(), o3 = _mm256_setzero_ps(),
               o4 = _mm256_setzero_ps(), o5 = _mm256_setzero_ps(),
               o6 = _mm256_setzero_ps(), o7 = _mm256_setzero_ps();
        for (uint32_t k = 0; k < 128U; ++k) {
          const __m256 vq = _mm256_set1_ps(qc[k]);
          const float* sr = S + k * 64U;
          o0 = _mm256_fmadd_ps(vq, _mm256_loadu_ps(sr + 0), o0);
          o1 = _mm256_fmadd_ps(vq, _mm256_loadu_ps(sr + 8), o1);
          o2 = _mm256_fmadd_ps(vq, _mm256_loadu_ps(sr + 16), o2);
          o3 = _mm256_fmadd_ps(vq, _mm256_loadu_ps(sr + 24), o3);
          o4 = _mm256_fmadd_ps(vq, _mm256_loadu_ps(sr + 32), o4);
          o5 = _mm256_fmadd_ps(vq, _mm256_loadu_ps(sr + 40), o5);
          o6 = _mm256_fmadd_ps(vq, _mm256_loadu_ps(sr + 48), o6);
          o7 = _mm256_fmadd_ps(vq, _mm256_loadu_ps(sr + 56), o7);
        }
        _mm256_store_ps(out_t + 0, o0); _mm256_store_ps(out_t + 8, o1);
        _mm256_store_ps(out_t + 16, o2); _mm256_store_ps(out_t + 24, o3);
        _mm256_store_ps(out_t + 32, o4); _mm256_store_ps(out_t + 40, o5);
        _mm256_store_ps(out_t + 48, o6); _mm256_store_ps(out_t + 56, o7);
      }
#else
      std::memset(out_t, 0, sizeof(out_t));
      for (uint32_t k = 0; k < 128U; ++k)
        for (uint32_t v = 0; v < 64U; ++v) out_t[v] += qc[k] * S[k * 64U + v];
#endif
      // Exact NemoChonk order: RMSNorm(out_t * silu(gt)) * o_norm -> BF16!
      float* yd = y_out + (static_cast<size_t>(t) * n_heads + hi) * 64U;
#if defined(__AVX2__)
      alignas(32) float g_silu[64];
      std::memcpy(g_silu, gt, 64U * sizeof(float));
      silu_avx2_inplace(g_silu, 64U);
      __m256 vgss = _mm256_setzero_ps();
      for (uint32_t v = 0; v < 64U; v += 8U) {
        const __m256 vo = _mm256_mul_ps(_mm256_load_ps(out_t + v), _mm256_load_ps(g_silu + v));
        _mm256_store_ps(out_t + v, vo);
        vgss = _mm256_fmadd_ps(vo, vo, vgss);
      }
      alignas(32) float gtmp[8];
      _mm256_store_ps(gtmp, vgss);
      const float g_ss = gtmp[0] + gtmp[1] + gtmp[2] + gtmp[3] + gtmp[4] + gtmp[5] + gtmp[6] + gtmp[7];
      const __m256 vinv = _mm256_set1_ps(1.0f / std::sqrt(g_ss * (1.0f / 64.0f) + kGdpNormEps));
      const __m256i v7fff = _mm256_set1_epi32(0x7FFF);
      const __m256i vone_i = _mm256_set1_epi32(1);
      const __m256i vmask = _mm256_set1_epi32(static_cast<int>(0xFFFF0000U));
      for (uint32_t v = 0; v < 64U; v += 8U) {
        const __m256 vy = _mm256_mul_ps(_mm256_mul_ps(_mm256_load_ps(out_t + v), vinv),
                                        _mm256_loadu_ps(on_h + v));
        const __m256i u = _mm256_castps_si256(vy);
        const __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(u, 16), vone_i);
        const __m256i r = _mm256_and_si256(_mm256_add_epi32(u, _mm256_add_epi32(v7fff, lsb)), vmask);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(yd + v), r);
      }
#else
      float g_ss = 0.0f;
      for (uint32_t v = 0; v < 64U; ++v) {
        out_t[v] *= silu(gt[v]);
        g_ss += out_t[v] * out_t[v];
      }
      const float inv_rms = 1.0f / std::sqrt(g_ss * (1.0f / 64.0f) + kGdpNormEps);
      for (uint32_t v = 0; v < 64U; ++v) {
        yd[v] = Bf16RoundF32(out_t[v] * inv_rms * on_h[v]);
      }
#endif

      if (ckpt_after_step > 0U && t + 1U == ckpt_after_step) {
        if (ckpt_S_out) std::memcpy(ckpt_S_out + hi * 128U * 64U, S, 128U * 64U * 4U);
        if (ckpt_cv_out) std::memcpy(ckpt_cv_out + hi * 3U * 64U * 3U, cv, 3U * 64U * 3U * 4U);
        if (ckpt_ck_out) std::memcpy(ckpt_ck_out + hi * 3U * 128U * 3U, ck, 3U * 128U * 3U * 4U);
        if (ckpt_cq_out) std::memcpy(ckpt_cq_out + hi * 128U * 3U, cq, 128U * 3U * 4U);
      }
    }
  });
  return 0;
}

int nc16_v7_pack_gdp_inputs(void* handle, uint32_t L, const float* v_raw,
                            const float* k_raw, const float* q_raw,
                            const float* gate, const float* beta_in,
                            const float* decay_in, const float* cw_v,
                            const float* cw_k, const float* cw_q,
                            const float* a_log, const float* dt_bias,
                            const float* o_norm, uint8_t* dst_raw_u8) {
  if (!handle || (L % 16U) != 0U || !v_raw || !k_raw || !q_raw || !gate ||
      !beta_in || !decay_in || !cw_v || !cw_k || !cw_q || !a_log || !dt_bias ||
      !o_norm || !dst_raw_u8) {
    return -1;
  }
  auto* ctx = static_cast<V7RepackContext*>(handle);
  constexpr size_t kTokBytes = 1600U;
  constexpr size_t kPktBytes = 6400U;
  const size_t n_tok_grps = L / 4U;
  const size_t pkts_per_col = 3U * (1U + n_tok_grps);
  const size_t col_stride = pkts_per_col * kPktBytes;

  // Constant 4 masks (512 B) + 19 inv_tbl i32 ops (76 B), matching gen_gdp_prefill.py
  uint16_t masks_bf16[4 * 8 * 8] = {};
  const uint16_t kOneBf16 = 0x3F80U;
  for (int r = 0; r < 8; ++r) {
    for (int c = 0; c < 8; ++c) {
      if (c < r) masks_bf16[0 * 64 + r * 8 + c] = kOneBf16;
      const int qmax = r * 3 + 2;
      for (int cb = 0; cb < 3; ++cb) {
        if (cb * 8 + c <= qmax) {
          masks_bf16[(1 + cb) * 64 + r * 8 + c] = kOneBf16;
        }
      }
    }
  }
  auto pack_op = [](int a, int b, int c, int pm = 0, int psrc = 0, int pdst = 0) -> int32_t {
    return a | (b << 5) | (c << 10) | (pm << 15) | (psrc << 18) | (pdst << 23);
  };
  const int32_t inv_ops[19] = {
      pack_op(0, 0, 20, 1, 0, 22),   pack_op(20, 20, 21, 2, 20, 23),
      pack_op(22, 23, 20, 2, 21, 23), pack_op(20, 23, 6, 0, 0, 0),
      pack_op(2, 2, 20, 1, 2, 22),   pack_op(20, 20, 21, 2, 20, 23),
      pack_op(22, 23, 20, 2, 21, 23), pack_op(20, 23, 8, 0, 0, 0),
      pack_op(5, 5, 20, 1, 5, 22),   pack_op(20, 20, 21, 2, 20, 23),
      pack_op(22, 23, 20, 2, 21, 23), pack_op(20, 23, 11, 0, 0, 0),
      pack_op(1, 6, 20, 0, 0, 0),    pack_op(8, 20, 21, 4, 21, 7),
      pack_op(4, 8, 20, 0, 0, 0),    pack_op(11, 20, 21, 4, 21, 10),
      pack_op(3, 6, 20, 0, 0, 0),    pack_op(4, 7, 21, 3, 21, 20),
      pack_op(11, 20, 21, 4, 21, 9),
  };

  // Parallel over 24 heads for headers + token packets (zero intermediate [L,24,1600] copy!)
  ctx->pool->ParallelFor(24U, [&](size_t h) {
    const size_t col = h / 3U;
    const size_t r = h % 3U;
    uint8_t* col_base = dst_raw_u8 + col * col_stride;

    // 1. Header packet at pkt_idx = r
    uint8_t* hdr = col_base + r * kPktBytes;
    std::memset(hdr, 0, kPktBytes);
    uint16_t* cw_dst = reinterpret_cast<uint16_t*>(hdr);
    const float* cwv_h = cw_v + h * 192U * 4U;
    const float* cwk_h = cw_k + h * 384U * 4U;
    const float* cwq_h = cw_q + h * 128U * 4U;
    for (uint32_t kt = 0; kt < 4U; ++kt) {
      uint16_t* row = cw_dst + kt * 704U;
      for (uint32_t c = 0; c < 192U; ++c) row[c] = F32ToBf16U16Fast(cwv_h[c * 4U + kt]);
      for (uint32_t c = 0; c < 384U; ++c) row[192U + c] = F32ToBf16U16Fast(cwk_h[c * 4U + kt]);
      for (uint32_t c = 0; c < 128U; ++c) row[576U + c] = F32ToBf16U16Fast(cwq_h[c * 4U + kt]);
    }
    uint16_t* on_dst = reinterpret_cast<uint16_t*>(hdr + 5632U);
    const float* on_h = o_norm + h * 64U;
    for (uint32_t d = 0; d < 64U; ++d) on_dst[d] = F32ToBf16U16Fast(on_h[d] * 8.0f);
    float params2[2] = {-static_cast<float>(std::exp(static_cast<double>(a_log[h]))), dt_bias[h]};
    std::memcpy(hdr + 5760U, params2, 8);
    std::memcpy(hdr + 5768U, inv_ops, sizeof(inv_ops));
    std::memcpy(hdr + 5888U, masks_bf16, sizeof(masks_bf16));

    // 2. Token packets at pkt_idx = 3 + grp * 3 + r
    for (size_t grp = 0; grp < n_tok_grps; ++grp) {
      uint8_t* pkt = col_base + (3U + grp * 3U + r) * kPktBytes;
      for (size_t ti = 0; ti < 4U; ++ti) {
        const size_t t = grp * 4U + ti;
        uint8_t* tb = pkt + ti * kTokBytes;
        const size_t th = t * 24U + h;
        const float* vp = v_raw + th * 192U;
        const float* kp = k_raw + th * 384U;
        const float* qp = q_raw + th * 128U;
        const float* gp = gate + th * 64U;
        const float* bp = beta_in + th * 3U;
        uint16_t* u16_dst = reinterpret_cast<uint16_t*>(tb);
        for (uint32_t i = 0; i < 192U; ++i) u16_dst[i] = F32ToBf16U16Fast(vp[i]);
        for (uint32_t i = 0; i < 384U; ++i) u16_dst[192U + i] = F32ToBf16U16Fast(kp[i]);
        for (uint32_t i = 0; i < 128U; ++i) u16_dst[576U + i] = F32ToBf16U16Fast(qp[i]);
        for (uint32_t i = 0; i < 64U; ++i) u16_dst[704U + i] = F32ToBf16U16Fast(gp[i]);
        float m4[4] = {bp[0], bp[1], bp[2], decay_in[th]};
        std::memcpy(tb + 1536U, m4, 16);
        std::memset(tb + 1552U, 0, 48);
      }
    }
  });
  return 0;
}

int nc16_v7_unpack_gdp_outputs(void* handle, uint32_t L, const uint8_t* raw_u8,
                               float* y_out, float* S_out) {
  if (!handle || (L % 16U) != 0U || !raw_u8 || !y_out || !S_out) return -1;
  auto* ctx = static_cast<V7RepackContext*>(handle);
  constexpr size_t kOutPktBytes = 2048U;
  constexpr size_t kSOutPkts = 8U;
  const size_t n_y_pkts = L / 16U;
  const size_t n_out_pkts = n_y_pkts + kSOutPkts;
  const size_t col_bytes = 3U * n_out_pkts * kOutPktBytes;
  const size_t split = n_out_pkts * kOutPktBytes;

  ctx->pool->ParallelFor(24U, [&](size_t h) {
    const size_t col = h / 3U;
    const size_t r = h % 3U;
    const uint8_t* col_base = raw_u8 + col * col_bytes;
    auto pkt_ptr = [&](size_t p) -> const uint16_t* {
      if (r == 0U) {
        return reinterpret_cast<const uint16_t*>(col_base + p * kOutPktBytes);
      }
      return reinterpret_cast<const uint16_t*>(
          col_base + split + (p * 2U + (r - 1U)) * kOutPktBytes);
    };

    for (size_t p = 0; p < n_y_pkts; ++p) {
      const uint16_t* src = pkt_ptr(p);
      for (size_t lt = 0; lt < 16U; ++lt) {
        const size_t t = p * 16U + lt;
        float* dst = y_out + (t * 24U + h) * 64U;
        const uint16_t* s64 = src + lt * 64U;
        for (uint32_t d = 0; d < 64U; ++d) dst[d] = Bf16ToF32(s64[d]);
      }
    }

    // S_bf16: 8 packets = 8,192 u16, layout [4_a, 16_b, 2_c, 8_d, 8_e]
    // -> S_out[h, b*8 + e, a*16 + c*8 + d]
    float* s_dst = S_out + h * 128U * 64U;
    for (size_t p = 0; p < kSOutPkts; ++p) {
      const uint16_t* src = pkt_ptr(n_y_pkts + p);
      const size_t flat0 = p * 1024U;
      for (size_t i = 0; i < 1024U; ++i) {
        const size_t flat = flat0 + i;
        const size_t e = flat & 7U;
        const size_t d = (flat >> 3) & 7U;
        const size_t c = (flat >> 6) & 1U;
        const size_t b = (flat >> 7) & 15U;
        const size_t a = (flat >> 11) & 3U;
        s_dst[(b * 8U + e) * 64U + (a * 16U + c * 8U + d)] = Bf16ToF32(src[i]);
      }
    }
  });
  return 0;
}

int nc16_v7_rmsnorm_bf16_f32(void* handle, const float* x, const float* norm_w,
                             uint32_t L, uint32_t D, float rms_eps,
                             float* out_f32) {
  if (!handle || !x || !norm_w || !out_f32 || D == 0) return -1;
  auto* ctx = static_cast<V7RepackContext*>(handle);
  const float inv_d = 1.0f / static_cast<float>(D);
  ctx->pool->ParallelFor(L, [&](size_t t) {
    const float* src = x + t * D;
    float* dst = out_f32 + t * D;
    float ss = 0.0f;
    for (uint32_t d = 0; d < D; ++d) ss += src[d] * src[d];
    const float inv_rms = 1.0f / std::sqrt(ss * inv_d + rms_eps);
    uint32_t d = 0;
#if defined(__AVX512F__)
    const __m512 vinv = _mm512_set1_ps(inv_rms);
    for (; d + 16U <= D; d += 16U) {
      const __m512 v = _mm512_mul_ps(
          _mm512_mul_ps(_mm512_loadu_ps(src + d), vinv),
          _mm512_loadu_ps(norm_w + d));
      _mm512_storeu_ps(dst + d, Bf16RoundF32x16(v));
    }
#endif
    for (; d < D; ++d) {
      dst[d] = Bf16RoundF32(src[d] * inv_rms * norm_w[d]);
    }
  });
  return 0;
}

int nc16_v7_bf16_add_hc_write_f32(void* handle, float* streams_io,
                                  const float* a, const float* b,
                                  const float* write_logit,
                                  const float* ret_logit, uint32_t L,
                                  float max_forget) {
  if (!handle || !streams_io || !a || !b || !write_logit || !ret_logit) {
    return -1;
  }
  auto* ctx = static_cast<V7RepackContext*>(handle);
  float ww[3], rt[3];
  for (int s = 0; s < 3; ++s) {
    const double wv = std::max(-60.0, std::min(60.0, static_cast<double>(write_logit[s])));
    const double rv = std::max(-60.0, std::min(60.0, static_cast<double>(-ret_logit[s])));
    ww[s] = static_cast<float>(2.0 / (1.0 + std::exp(-wv)));
    rt[s] = static_cast<float>(1.0 - static_cast<double>(max_forget) / (1.0 + std::exp(-rv)));
  }
  ctx->pool->ParallelFor(L, [&](size_t t) {
    float* s0 = streams_io + (t * 3U + 0U) * 3072U;
    float* s1 = streams_io + (t * 3U + 1U) * 3072U;
    float* s2 = streams_io + (t * 3U + 2U) * 3072U;
    const float* pa = a + t * 3072U;
    const float* pb = b + t * 3072U;
#if defined(__AVX512F__)
    const __m512 vww0 = _mm512_set1_ps(ww[0]);
    const __m512 vww1 = _mm512_set1_ps(ww[1]);
    const __m512 vww2 = _mm512_set1_ps(ww[2]);
    const __m512 vrt0 = _mm512_set1_ps(rt[0]);
    const __m512 vrt1 = _mm512_set1_ps(rt[1]);
    const __m512 vrt2 = _mm512_set1_ps(rt[2]);
    for (uint32_t d = 0; d < 3072U; d += 16U) {
      const __m512 vsum = _mm512_add_ps(
          Bf16RoundF32x16(_mm512_loadu_ps(pa + d)),
          Bf16RoundF32x16(_mm512_loadu_ps(pb + d)));
      const __m512 vud = Bf16RoundF32x16(vsum);
      const __m512 v0 = _mm512_add_ps(
          _mm512_mul_ps(vrt0, _mm512_loadu_ps(s0 + d)),
          _mm512_mul_ps(vww0, vud));
      const __m512 v1 = _mm512_add_ps(
          _mm512_mul_ps(vrt1, _mm512_loadu_ps(s1 + d)),
          _mm512_mul_ps(vww1, vud));
      const __m512 v2 = _mm512_add_ps(
          _mm512_mul_ps(vrt2, _mm512_loadu_ps(s2 + d)),
          _mm512_mul_ps(vww2, vud));
      _mm512_storeu_ps(s0 + d, Bf16RoundF32x16(v0));
      _mm512_storeu_ps(s1 + d, Bf16RoundF32x16(v1));
      _mm512_storeu_ps(s2 + d, Bf16RoundF32x16(v2));
    }
#else
    for (uint32_t d = 0; d < 3072U; ++d) {
      const float ud = Bf16RoundF32(Bf16RoundF32(pa[d]) + Bf16RoundF32(pb[d]));
      s0[d] = Bf16RoundF32(rt[0] * s0[d] + ww[0] * ud);
      s1[d] = Bf16RoundF32(rt[1] * s1[d] + ww[1] * ud);
      s2[d] = Bf16RoundF32(rt[2] * s2[d] + ww[2] * ud);
    }
#endif
  });
  return 0;
}

int nc16_v7_pack_dsa_q(void* handle, const float* Q, uint32_t L_real,
                       uint32_t L_pad, float q_scale, uint8_t* dst_u8) {
  if (!handle || !Q || !dst_u8 || (L_pad % 64U) != 0U) return -1;
  auto* ctx = static_cast<V7RepackContext*>(handle);
  const size_t n_qb = L_pad / 64U;
  // Layout: [8_col, n_qb, 4_row, 2_sub, 32_d8, 2_hb, 8_h, 9_B] (4608 B per sub)
  const size_t total_subs = 8U * n_qb * 4U * 2U;
  ctx->pool->ParallelFor(total_subs, [&](size_t idx) {
    const size_t sub = idx & 1U;
    const size_t r1 = idx >> 1;
    const size_t row = r1 & 3U;
    const size_t r2 = r1 >> 2;
    const size_t qb = r2 % n_qb;
    const size_t col = r2 / n_qb;
    const size_t tok = qb * 64U + sub * 32U + col * 4U + row;
    uint8_t* dst_sub = dst_u8 + idx * 4608U;
    if (tok >= L_real) {
      std::memset(dst_sub, 0, 4608U);
      return;
    }
    const float* q_tok = Q + tok * (16U * 256U);
    alignas(32) float scaled[8];
    for (size_t d8 = 0; d8 < 32U; ++d8) {
      for (size_t h = 0; h < 16U; ++h) {
        const float* src = q_tok + h * 256U + d8 * 8U;
        for (int i = 0; i < 8; ++i) scaled[i] = src[i] * q_scale;
        QuantBfp16Ebs8(scaled, dst_sub + (d8 * 16U + h) * 9U);
      }
    }
  });
  return 0;
}

int nc16_v7_pack_dsa_kv_causal(void* handle, const float* K, const float* V,
                               uint32_t L_real, uint32_t L_pad,
                               uint8_t* dst_u8) {
  if (!handle || !K || !V || !dst_u8 || (L_pad % 64U) != 0U) return -1;
  auto* ctx = static_cast<V7RepackContext*>(handle);
  const size_t n_kv = L_pad / 32U;
  const size_t n_qb = L_pad / 64U;
  constexpr size_t kBlkBytes = 18432U;  // 9216 K + 9216 V
  std::vector<uint8_t> kv_blks(n_kv * kBlkBytes);

  ctx->pool->ParallelFor(n_kv, [&](size_t kv) {
    uint8_t* dst_k = kv_blks.data() + kv * kBlkBytes;
    uint8_t* dst_v = dst_k + 9216U;
    // K: [2_k16, 32_d8, 2_k8, 8_kt, 9_B]
    for (size_t k16 = 0; k16 < 2U; ++k16) {
      for (size_t d8 = 0; d8 < 32U; ++d8) {
        for (size_t k8 = 0; k8 < 2U; ++k8) {
          for (size_t kt = 0; kt < 8U; ++kt) {
            const size_t tok = kv * 32U + k16 * 16U + k8 * 8U + kt;
            uint8_t* out9 = dst_k + (((k16 * 32U + d8) * 2U + k8) * 8U + kt) * 9U;
            if (tok >= L_real) {
              std::memset(out9, 0, 9U);
            } else {
              QuantBfp16Ebs8(K + tok * 256U + d8 * 8U, out9);
            }
          }
        }
      }
    }
    // V: [16_d16, 4_k8, 2_d8, 8_d, 9_B] over 8 tokens along k
    alignas(32) float v8[8];
    for (size_t d16 = 0; d16 < 16U; ++d16) {
      for (size_t k8 = 0; k8 < 4U; ++k8) {
        const size_t t_base = kv * 32U + k8 * 8U;
        for (size_t d8 = 0; d8 < 2U; ++d8) {
          for (size_t dl = 0; dl < 8U; ++dl) {
            const size_t d = d16 * 16U + d8 * 8U + dl;
            for (size_t kt = 0; kt < 8U; ++kt) {
              const size_t tok = t_base + kt;
              v8[kt] = (tok < L_real) ? V[tok * 256U + d] : 0.0f;
            }
            uint8_t* out9 = dst_v + (((d16 * 4U + k8) * 2U + d8) * 8U + dl) * 9U;
            QuantBfp16Ebs8(v8, out9);
          }
        }
      }
    }
  });

  // Causal prefix expansion: qb gets kv_blks[0 .. 2*qb + 2)
  ctx->pool->ParallelFor(n_qb, [&](size_t qb) {
    const size_t blk_off = qb * (qb + 1U);  // sum_{i=0}^{qb-1} (2i+2) = qb*(qb+1)
    const size_t n_copy = 2U * qb + 2U;
    std::memcpy(dst_u8 + blk_off * kBlkBytes, kv_blks.data(),
                n_copy * kBlkBytes);
  });
  return 0;
}

int nc16_v7_pack_dsa_kv_window(void* handle, const float* K, const float* V,
                               uint32_t total_kv_len, uint32_t q_start,
                               uint32_t L_pad, uint8_t* dst_u8) {
  if (!handle || !K || !V || !dst_u8 || (L_pad % 64U) != 0U ||
      q_start < 2048U) {
    return -1;
  }
  auto* ctx = static_cast<V7RepackContext*>(handle);
  const size_t k_base0 = static_cast<size_t>(q_start - 2048U);
  const size_t n_qb = L_pad / 64U;
  const size_t n_kv = (2048U + L_pad) / 32U;  // unique 32-key blocks covering [q_start-2048, q_start+L_pad)
  constexpr size_t kBlkBytes = 18432U;
  constexpr size_t kWinBlks = 66U;
  std::vector<uint8_t> kv_blks(n_kv * kBlkBytes);

  ctx->pool->ParallelFor(n_kv, [&](size_t kv) {
    uint8_t* dst_k = kv_blks.data() + kv * kBlkBytes;
    uint8_t* dst_v = dst_k + 9216U;
    const size_t tok0 = k_base0 + kv * 32U;
    for (size_t k16 = 0; k16 < 2U; ++k16) {
      for (size_t d8 = 0; d8 < 32U; ++d8) {
        for (size_t k8 = 0; k8 < 2U; ++k8) {
          for (size_t kt = 0; kt < 8U; ++kt) {
            const size_t tok = tok0 + k16 * 16U + k8 * 8U + kt;
            uint8_t* out9 = dst_k + (((k16 * 32U + d8) * 2U + k8) * 8U + kt) * 9U;
            if (tok >= total_kv_len) {
              std::memset(out9, 0, 9U);
            } else {
              QuantBfp16Ebs8(K + tok * 256U + d8 * 8U, out9);
            }
          }
        }
      }
    }
    alignas(32) float v8[8];
    for (size_t d16 = 0; d16 < 16U; ++d16) {
      for (size_t k8 = 0; k8 < 4U; ++k8) {
        const size_t t_base = tok0 + k8 * 8U;
        for (size_t d8 = 0; d8 < 2U; ++d8) {
          for (size_t dl = 0; dl < 8U; ++dl) {
            const size_t d = d16 * 16U + d8 * 8U + dl;
            for (size_t kt = 0; kt < 8U; ++kt) {
              const size_t tok = t_base + kt;
              v8[kt] = (tok < total_kv_len) ? V[tok * 256U + d] : 0.0f;
            }
            uint8_t* out9 = dst_v + (((d16 * 4U + k8) * 2U + d8) * 8U + dl) * 9U;
            QuantBfp16Ebs8(v8, out9);
          }
        }
      }
    }
  });

  // Sliding-2048 expansion: qb gets kv_blks[2*qb .. 2*qb + 66)
  ctx->pool->ParallelFor(n_qb, [&](size_t qb) {
    std::memcpy(dst_u8 + qb * kWinBlks * kBlkBytes,
                kv_blks.data() + (2U * qb) * kBlkBytes,
                kWinBlks * kBlkBytes);
  });
  return 0;
}

int nc16_v7_unpack_fast_dsa_o(void* handle, const uint8_t* raw_u8,
                              uint32_t L_pad, uint32_t L_real, float* O_out) {
  if (!handle || !raw_u8 || !O_out || (L_pad % 64U) != 0U) return -1;
  auto* ctx = static_cast<V7RepackContext*>(handle);
  const size_t n_qb = L_pad / 64U;
  const uint16_t* src_u16 = reinterpret_cast<const uint16_t*>(raw_u8);
  // Layout: [8_col, 2_pair, n_qb, 2_sub, 2_eo, 16_dp, 2_hb, 2_db, 8_h, 8_d] BF16
  // Total tokens in raw = 8 * 2 * n_qb * 2 * 2 = L_pad; each token has 4096 u16 (8192 B)
  const size_t total_slots = 8U * 2U * n_qb * 2U * 2U;
  ctx->pool->ParallelFor(total_slots, [&](size_t idx) {
    const size_t eo = idx & 1U;
    const size_t r1 = idx >> 1;
    const size_t sub = r1 & 1U;
    const size_t r2 = r1 >> 1;
    const size_t qb = r2 % n_qb;
    const size_t r3 = r2 / n_qb;
    const size_t pair = r3 & 1U;
    const size_t col = r3 >> 1;
    const size_t tok = qb * 64U + sub * 32U + col * 4U + pair * 2U + eo;
    if (tok >= L_real) return;
    const uint16_t* s_tok = src_u16 + idx * 4096U;
    float* d_tok = O_out + tok * 4096U;
    for (size_t dp = 0; dp < 16U; ++dp) {
      for (size_t hb = 0; hb < 2U; ++hb) {
        for (size_t db = 0; db < 2U; ++db) {
          const uint16_t* s64 = s_tok + ((dp * 2U + hb) * 2U + db) * 64U;
          const size_t d_col = dp * 16U + db * 8U;
          for (size_t h8 = 0; h8 < 8U; ++h8) {
            float* dst = d_tok + (hb * 8U + h8) * 256U + d_col;
            const uint16_t* s8 = s64 + h8 * 8U;
            for (size_t d8 = 0; d8 < 8U; ++d8) {
              dst[d8] = Bf16ToF32(s8[d8]);
            }
          }
        }
      }
    }
  });
  return 0;
}

int nc16_v7_bf16_round_f32(void* handle, const float* src, float* dst,
                           size_t n_elems) {
  if (!handle || !src || !dst) return -1;
  if (n_elems == 0) return 0;
  auto* ctx = static_cast<V7RepackContext*>(handle);
  constexpr size_t kChunk = 16384U;
  const size_t n_chunks = (n_elems + kChunk - 1U) / kChunk;
  ctx->pool->ParallelFor(n_chunks, [&](size_t ci) {
    const size_t s = ci * kChunk;
    const size_t e = std::min(n_elems, s + kChunk);
    size_t i = s;
#if defined(__AVX2__)
    const __m256i v7fff = _mm256_set1_epi32(0x7FFF);
    const __m256i vone = _mm256_set1_epi32(1);
    const __m256i vmask = _mm256_set1_epi32(static_cast<int>(0xFFFF0000U));
    for (; i + 8U <= e; i += 8U) {
      __m256i u = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
      __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(u, 16), vone);
      __m256i r = _mm256_and_si256(_mm256_add_epi32(u, _mm256_add_epi32(v7fff, lsb)), vmask);
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), r);
    }
#endif
    for (; i < e; ++i) dst[i] = Bf16RoundF32(src[i]);
  });
  return 0;
}

// Offline parity / microbenchmark entry points for internal MoE packing kernels.
int nc16_v7_test_fused_w1_relu2_row(const float* c_raw, uint32_t row,
                                    uint32_t m_strips, uint32_t n_real,
                                    float clamp_val, uint8_t* w2_a_out) {
  if (!c_raw || !w2_a_out) return -1;
  FusedW1OutRelu2ToW2InRow(c_raw, row, m_strips, n_real, clamp_val,
                           w2_a_out);
  return 0;
}

int nc16_v7_test_pack_dense_mx768_gather(const float* h_lat_f32,
                                         const uint32_t* tok_ids,
                                         const float* weights,
                                         uint32_t m_strips, uint32_t n_real,
                                         uint8_t* out) {
  if (!h_lat_f32 || !tok_ids || !weights || !out) return -1;
  std::vector<MoeTokRef> refs(n_real);
  for (uint32_t i = 0; i < n_real; ++i) {
    refs[i].tok = tok_ids[i];
    refs[i].weight = weights[i];
  }
  PackDenseMx768Gather(h_lat_f32, refs.data(), m_strips, n_real, out);
  return 0;
}

int nc16_v7_test_scatter_add_w2_col(const float* c_raw, uint32_t m_strips,
                                    uint32_t col, const uint32_t* tok_ids,
                                    const float* weights, uint32_t n_real,
                                    float* routed_sum_out) {
  if (!c_raw || !tok_ids || !weights || !routed_sum_out) return -1;
  std::vector<MoeTokRef> refs(n_real);
  for (uint32_t i = 0; i < n_real; ++i) {
    refs[i].tok = tok_ids[i];
    refs[i].weight = weights[i];
  }
  ScatterAddW2DenseOutCol(c_raw, m_strips, col, refs.data(), n_real,
                          routed_sum_out);
  return 0;
}

}  // extern "C"
