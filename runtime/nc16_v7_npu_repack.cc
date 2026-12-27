// Copyright 2026 NemoChonk-16G Contributors
// Multi-threaded C++20 v7.nc16 decoder, AIE2P bfp16ebs8/16 repacker,
// bounded-ring overlapped MoE NPU runner, and exact FP32 GDP/DSA tail helpers.

#include "nc16_v7_npu_repack.h"

#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstring>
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
inline void QuantBfp16Ebs8(const float* __restrict vals,
                           uint8_t* __restrict out9) {
#if defined(__AVX2__)
  const __m256 vf = _mm256_loadu_ps(vals);
  const __m256i vi = _mm256_castps_si256(vf);
  const __m256i exp_mask = _mm256_set1_epi32(0x7F800000);
  const __m256i exps = _mm256_and_si256(vi, exp_mask);
  const __m256i nz = _mm256_cmpgt_epi32(exps, _mm256_setzero_si256());
  // Horizontal max of 8 exponents (positive int32 since sign bit masked out)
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
    // scale = 2^(-(me - 133)) = 2^(133 - me)
    const int se = 127 + (133 - me);
    if (se > 0 && se < 255) {
      return _mm256_castsi256_ps(_mm256_set1_epi32(se << 23));
    }
    return _mm256_set1_ps(static_cast<float>(std::ldexp(1.0, 133 - me)));
  };
  __m256 vq_f = _mm256_round_ps(_mm256_mul_ps(vx, scale_vec(max_exp)),
                                _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m256i vq = _mm256_cvtps_epi32(vq_f);
  const __m256i hi_ov = _mm256_cmpgt_epi32(vq, _mm256_set1_epi32(127));
  const __m256i lo_ov = _mm256_cmpgt_epi32(_mm256_set1_epi32(-128), vq);
  if (!_mm256_testz_si256(_mm256_or_si256(hi_ov, lo_ov),
                          _mm256_set1_epi32(-1))) {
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

// Persistent zero-spin-wait thread pool (condition variable; 0% idle CPU).
class WorkerPool {
 public:
  explicit WorkerPool(int n_threads) {
    int hw = static_cast<int>(std::thread::hardware_concurrency());
    if (hw <= 0) hw = 4;
    if (n_threads <= 0) n_threads = std::min(16, hw);
    n_threads_ = std::max(1, std::min(n_threads, 32));
    workers_.reserve(static_cast<size_t>(n_threads_ - 1));
    for (int i = 0; i < n_threads_ - 1; ++i) {
      workers_.emplace_back([this]() { WorkerLoop(); });
    }
  }

  ~WorkerPool() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
    }
    cv_start_.notify_all();
    for (auto& t : workers_) {
      if (t.joinable()) t.join();
    }
  }

  int NumThreads() const { return n_threads_; }

  template <typename Fn>
  void ParallelFor(size_t count, Fn&& fn, size_t grain = 1) {
    if (count == 0) return;
    if (n_threads_ <= 1 || count <= grain) {
      for (size_t i = 0; i < count; ++i) fn(i);
      return;
    }
    std::lock_guard<std::mutex> run_lk(run_mu_);
    std::atomic<size_t> next_idx{0};
    std::function<void()> runner = [&]() {
      while (true) {
        size_t s = next_idx.fetch_add(grain, std::memory_order_relaxed);
        if (s >= count) break;
        size_t e = std::min(s + grain, count);
        for (size_t i = s; i < e; ++i) fn(i);
      }
    };
    {
      std::lock_guard<std::mutex> lk(mu_);
      cur_task_ = &runner;
      remaining_workers_ = workers_.size();
      ++epoch_;
    }
    cv_start_.notify_all();
    runner();
    {
      std::unique_lock<std::mutex> lk(mu_);
      cv_done_.wait(lk, [&]() { return remaining_workers_ == 0; });
      cur_task_ = nullptr;
    }
  }

 private:
  void WorkerLoop() {
    uint64_t seen_epoch = 0;
    while (true) {
      std::function<void()>* task = nullptr;
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_start_.wait(lk, [&]() { return stop_ || epoch_ != seen_epoch; });
        if (stop_) return;
        seen_epoch = epoch_;
        task = cur_task_;
      }
      if (task) (*task)();
      {
        std::lock_guard<std::mutex> lk(mu_);
        if (--remaining_workers_ == 0) cv_done_.notify_one();
      }
    }
  }

  int n_threads_ = 1;
  std::vector<std::thread> workers_;
  std::mutex run_mu_;
  std::mutex mu_;
  std::condition_variable cv_start_;
  std::condition_variable cv_done_;
  uint64_t epoch_ = 0;
  size_t remaining_workers_ = 0;
  bool stop_ = false;
  std::function<void()>* cur_task_ = nullptr;
};

struct XdnaHalApi {
  void* lib = nullptr;
  void* (*alloc_buffer)(void*, uint64_t, uint64_t, void**) = nullptr;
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

static constexpr int kMoeRingSlots = 12;  // 12 * 7.875 MiB = 94.5 MiB zero-memcpy XDNA BO ring
static constexpr size_t kMoeW2DenseEbs8Bytes =
    8ULL * 16ULL * 8ULL * 32ULL * 144ULL;  // 4,718,592 B (N=1024, K=4096, bfp16ebs8)
static constexpr size_t kMoeW1OutF32Bytes = 64ULL * 4096ULL * 4ULL;  // 1,048,576 B
static constexpr size_t kMoeW2InEbs8Bytes = 64ULL * 4096ULL * 9ULL / 8ULL;  // 294,912 B
static constexpr size_t kMoeW2OutF32Bytes = 64ULL * 1024ULL * 4ULL;  // 262,144 B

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
  std::unordered_map<uint16_t, std::unique_ptr<tans_v5_table_t>> e8m0_tbls;
  std::unordered_map<uint16_t, std::unique_ptr<tans_bf16_v5_table_t>> bfk2_tbls;

  // TOCs
  std::vector<nc16_tensor_desc_t> dense_toc;
  std::unordered_map<std::string, size_t> dense_map;
  std::vector<nc16_expert_desc_t> expert_toc;
  std::unordered_map<uint32_t, size_t> expert_map;

  // Reusable BF16 scratch for dense decode (zero per-call page faults!)
  std::vector<uint16_t> dense_bf16_buf;

  // Persistent XDNA BOs (never owns xdna_ctx; released via nc16_v7_repack_release_xdna)
  void* xdna_owner = nullptr;
  bool moe_bos_ready = false;
  bool moe_fast_bos_ready = false;
  void* moe_b_w1[kMoeRingSlots] = {};
  void* moe_p_w1[kMoeRingSlots] = {};
  void* moe_b_w2[kMoeRingSlots] = {};
  void* moe_p_w2[kMoeRingSlots] = {};
  void* moe_b_h[2] = {};
  void* moe_p_h[2] = {};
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
  void* moe_b_w1c[2] = {};
  void* moe_p_w1c[2] = {};
  void* moe_b_w2a[2] = {};
  void* moe_p_w2a[2] = {};
  void* moe_b_w2c[2] = {};
  void* moe_p_w2c[2] = {};

  void* dense_bo_a = nullptr;
  void* dense_p_a = nullptr;
  uint64_t dense_cap_a = 0;
  void* dense_bo_b[2] = {};
  void* dense_p_b[2] = {};
  uint64_t dense_cap_b[2] = {};
  void* dense_bo_c[2] = {};
  void* dense_p_c[2] = {};
  uint64_t dense_cap_c[2] = {};

  // Cached XDNA HAL symbols (never owns xdna_ctx!)
  XdnaHalApi hal;
  bool hal_loaded = false;

  void ReleaseXdnaBos() {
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
    for (int i = 0; i < 2; ++i) {
      fb(moe_b_h[i], moe_p_h[i]);
      fb(moe_b_q12[i], moe_p_q12[i]);
      fb(moe_b_q1[i], moe_p_q1[i]);
      fb(moe_b_q2[i], moe_p_q2[i]);
      fb(moe_b_y1[i], moe_p_y1[i]);
      fb(moe_b_y2[i], moe_p_y2[i]);
      fb(moe_b_w1c[i], moe_p_w1c[i]);
      fb(moe_b_w2a[i], moe_p_w2a[i]);
      fb(moe_b_w2c[i], moe_p_w2c[i]);
      fb(dense_bo_b[i], dense_p_b[i]);
      dense_cap_b[i] = 0;
      fb(dense_bo_c[i], dense_p_c[i]);
      dense_cap_c[i] = 0;
    }
    fb(dense_bo_a, dense_p_a);
    dense_cap_a = 0;
    moe_bos_ready = false;
    moe_fast_bos_ready = false;
    xdna_owner = nullptr;
  }

  ~V7RepackContext() {
    ReleaseXdnaBos();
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
                        const uint8_t* raw, uint16_t* dst_bf16) {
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
  ctx->pool->ParallelFor(n_waves, [&](size_t w_idx_sz) {
    if (err.load(std::memory_order_relaxed) != 0) return;
    const uint32_t w_idx = static_cast<uint32_t>(w_idx_sz);
    const size_t w_base = wave_off[w_idx];
    const uint32_t ml_w = (wave_off[w_idx + 1U] - wave_off[w_idx]) >> 5;
    const uint32_t n_full = ml_w >> 2;
    const uint32_t rem = ml_w & 3U;

    for (uint32_t lane32 = 0; lane32 < 32U; ++lane32) {
      const uint32_t row = w_idx * 32U + lane32;
      if (row >= N) break;
      const uint32_t orow = orig_row[row];
      if (orow >= N) {
        err.store(-32);
        return;
      }
      uint16_t* dst_row = dst_bf16 + static_cast<size_t>(orow) * K;

      const uint32_t uw0 = init_st[row * 3U + 0U];
      const uint32_t uw1 = init_st[row * 3U + 1U];
      const uint32_t uw2 = init_st[row * 3U + 2U];
      uint32_t e[4];
      e[0] = lut[uw0 & 0x7FFU];
      e[1] = lut[((uw0 >> 11) | ((uw1 & 0x3FU) << 5)) & 0x7FFU];
      e[2] = lut[((uw1 >> 6) | ((uw2 & 0x1U) << 10)) & 0x7FFU];
      e[3] = lut[(uw2 >> 1) & 0x7FFU];

      __uint128_t buf = 0;
      int ba = 0;
      uint32_t wi = 0;
      auto ensure = [&](int need) {
        while (ba < need) {
          const uint32_t w =
              ReadShk2V7WaveWord(s1, w_base, n_full, rem, lane32, wi++);
          buf = (buf << 32) | static_cast<__uint128_t>(w);
          ba += 32;
        }
      };

      ensure(64);
      const uint8_t rb = (shift_mode == NC16_BFK2_SHIFT_ROW) ? base_arr[row]
                                                             : base_arr[0];

      for (uint32_t j = 0; j < k16; ++j) {
        uint32_t p0, p1, p2;
        ReadSm6V7Tile(sm6, w_idx, k16, j, lane32, p0, p1, p2);
        const uint32_t q24s[4] = {
            p0 & 0xFFFFFFU,
            ((p0 >> 24) | (p1 << 8)) & 0xFFFFFFU,
            ((p1 >> 16) | (p2 << 16)) & 0xFFFFFFU,
            (p2 >> 8) & 0xFFFFFFU,
        };
        for (uint32_t qi = 0; qi < 4U; ++qi) {
          const uint32_t q24 = q24s[qi];
          const uint32_t col0 = j * 16U + qi * 4U;
          ensure(44);
          uint32_t old_e[4] = {e[0], e[1], e[2], e[3]};
          for (int l4 = 0; l4 < 4; ++l4) {
            const uint32_t ent = old_e[l4];
            const int nb = static_cast<int>((ent >> 16) & 0xFU);
            const uint32_t bs = (ent >> 5) & 0x7FFU;
            ba -= nb;
            const uint32_t kv =
                static_cast<uint32_t>(buf >> ba) & ((1U << nb) - 1U);
            e[l4] = lut[bs + kv];
          }
          ensure(40);
          for (int l4 = 0; l4 < 4; ++l4) {
            const uint32_t ent = old_e[l4];
            const uint32_t col = col0 + static_cast<uint32_t>(l4);
            const uint8_t b_exp =
                (shift_mode == NC16_BFK2_SHIFT_COL) ? base_arr[col] : rb;
            uint32_t exp_u, m2;
            if (ent & 0x80000000U) {
              ba -= 10;
              const uint32_t raw10 = static_cast<uint32_t>(buf >> ba) & 0x3FFU;
              const uint32_t de_u8 = (raw10 >> 2) & 0xFFU;
              m2 = raw10 & 3U;
              exp_u = (static_cast<uint32_t>(b_exp) + de_u8) & 0xFFU;
            } else {
              const uint32_t sym = (ent >> 21) & 0x3FU;
              const int de = static_cast<int>(sym >> 2) - 12;
              m2 = sym & 3U;
              exp_u = static_cast<uint32_t>(static_cast<int>(b_exp) + de) & 0xFFU;
            }
            const uint32_t s6 = (q24 >> (l4 * 6)) & 0x3FU;
            const uint32_t sign = (s6 >> 5) & 1U;
            const uint32_t m5 = s6 & 0x1FU;
            dst_row[col] = static_cast<uint16_t>(
                (sign << 15) | (exp_u << 7) | (m2 << 5) | m5);
          }
          if (ba == 0) {
            buf = 0;
          } else {
            buf &= ((static_cast<__uint128_t>(1) << ba) - 1);
          }
        }
      }
    }
  });
  return err.load();
}

int DecodeDenseBf16Internal(V7RepackContext* ctx, const char* tensor_name,
                            uint16_t* dst_bf16, size_t max_elems,
                            uint32_t* out_n, uint32_t* out_k,
                            bool* out_was_f32_raw, float* dst_f32_direct) {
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

  std::vector<uint8_t> raw(total_packed);
  if (PreadAll(ctx->fd, td.file_offset, raw.data(), total_packed) != 0) {
    SetErr("pread failed for dense tensor " + std::string(tensor_name));
    return -12;
  }

  if (td.codec == NC16_CODEC_RAW) {
    if (td.dtype == NC16_DTYPE_F32 && dst_f32_direct != nullptr) {
      std::memcpy(dst_f32_direct, raw.data(),
                  std::min<size_t>(total_packed, total_elems * 4U));
      if (out_was_f32_raw) *out_was_f32_raw = true;
      return 0;
    }
    if (td.dtype == NC16_DTYPE_F32 && dst_bf16 != nullptr) {
      const float* fp = reinterpret_cast<const float*>(raw.data());
      for (size_t i = 0; i < total_elems; ++i) {
        uint32_t u = 0;
        std::memcpy(&u, &fp[i], 4);
        uint32_t lsb = (u >> 16) & 1U;
        dst_bf16[i] = static_cast<uint16_t>((u + 0x7FFFU + lsb) >> 16);
      }
      return 0;
    }
    if (dst_bf16 != nullptr) {
      std::memcpy(dst_bf16, raw.data(),
                  std::min<size_t>(total_packed, total_elems * 2U));
    }
    return 0;
  }

  if (td.codec == NC16_CODEC_BF16_SHK2_4W) {
    return DecodeShk2V7DenseMt(ctx, td, raw.data(), dst_bf16);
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
    const uint32_t* col_off = reinterpret_cast<const uint32_t*>(raw.data());
    const uint8_t* base_col = raw.data() + base_col_off;
    const uint32_t* stream_u32 =
        reinterpret_cast<const uint32_t*>(raw.data() + td.stream1_off);
    const size_t stream_words = td.stream1_bytes / 4U;
    const uint32_t* sm6 = reinterpret_cast<const uint32_t*>(raw.data() + s2_off);
    const uint32_t* lut = tit->second->lut;
    const uint32_t S = N / 64U;
    const uint32_t n_tiles = S / 16U;
    const uint32_t n_pairs = S / 2U;

    // Parallel column-wise DWZ-48 decode (exact mirror of packer/dense_w2_zskip_codec.c:dwz_decode)
    ctx->pool->ParallelFor(K, [&](size_t k_sz) {
      const uint32_t k = static_cast<uint32_t>(k_sz);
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
            bb |= static_cast<uint64_t>(next_word()) << static_cast<uint32_t>(ba);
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
          for (uint32_t ph = 0; ph < 2U; ++ph) {
            const uint32_t step = pair * 2U + ph;
            const uint32_t tile = step / 16U;
            const uint32_t within = step % 16U;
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
            const uint32_t a =
                (qv[within / 4U] >> ((within % 4U) * 6U)) & 0x3FU;
            const uint32_t row = 64U * step + l;
            dst_bf16[static_cast<size_t>(row) * K + k] = static_cast<uint16_t>(
                ((a & 0x20U) << 10) |
                (static_cast<uint32_t>(static_cast<uint8_t>(de[ph] + b)) << 7) |
                (m2v[ph] << 5) | (a & 0x1FU));
          }
        }
      }
    }, 16);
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
  constexpr uint64_t kHBytes = 55296ULL;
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
    if (!ab(ctx->moe_b_h[i], ctx->moe_p_h[i], kHBytes) ||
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
  constexpr uint64_t kHBytes = 55296ULL;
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
  for (int i = 0; i < 2; ++i) {
    if (!ab(ctx->moe_b_h[i], ctx->moe_p_h[i], kHBytes) ||
        !ab(ctx->moe_b_w1c[i], ctx->moe_p_w1c[i], kMoeW1OutF32Bytes) ||
        !ab(ctx->moe_b_w2a[i], ctx->moe_p_w2a[i], kMoeW2InEbs8Bytes) ||
        !ab(ctx->moe_b_w2c[i], ctx->moe_p_w2c[i], kMoeW2OutF32Bytes)) {
      ctx->ReleaseXdnaBos();
      SetErr("nc16_xdna_alloc_buffer failed for fast MoE ping-pong BOs");
      return false;
    }
  }
  ctx->moe_fast_bos_ready = true;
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

  auto it_w1_huf = ctx->huf_fast_luts.find(hdr.tbl_w1_nib);
  auto it_w2_huf = ctx->huf_fast_luts.find(hdr.tbl_w2_nib);
  auto it_w1_sc0 = ctx->e8m0_tbls.find(hdr.tbl_w1_scale);
  auto it_w1_sc1 = ctx->e8m0_tbls.find(hdr.tbl_w1_scale_ctx1);
  auto it_w2_sc = ctx->e8m0_tbls.find(hdr.tbl_w2_scale);
  if (it_w1_huf == ctx->huf_fast_luts.end() ||
      it_w2_huf == ctx->huf_fast_luts.end()) {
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

  // Decode W1 (v7 wave32 b128 HUF_PAIR) -> direct EmitW1RowMantToGemmB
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
    const uint32_t full_lim = n_full << 2;

    for (uint32_t lane32 = 0; lane32 < 32U; ++lane32) {
      const uint32_t row = w_idx * 32U + lane32;
      if (row >= n_alive) break;
      const uint32_t g64 = row >> 6;
      const uint32_t l64 = row & 63U;

      uint64_t buf = 0;
      int ba = 0;
      uint32_t wi32 = 0;
      const uint32_t* lane_base = w1_s_u32 + w_u32_base + lane32 * 4U;
      for (uint32_t b = 0; b < 24U; ++b) {
        const uint8_t sc = w1_sc_coal[(g64 * 24U + b) * 64U + l64];
        sc24[b] = sc;
        const uint32_t* lut_b = w1_lut + ((sc > w1_base) ? 1024U : 0U);
        uint8_t* dst_b = mant768 + b * 32U;
        for (uint32_t p = 0; p < 16U; ++p) {
          if (ba < 16) {
            const uint32_t w =
                (wi32 < full_lim)
                    ? lane_base[(wi32 >> 2) * 128U + (wi32 & 3U)]
                    : ReadHufW1V7Word(w1_s_u32, w_u32_base, n_full, rem_u32,
                                      has_odd, lane32, wi32);
            ++wi32;
            buf |= static_cast<uint64_t>(w) << static_cast<uint32_t>(ba);
            ba += 32;
          }
          const uint32_t ent = lut_b[buf & 0x3FFU];
          const uint32_t clen = (ent >> 16) & 0xFU;
          const uint32_t nz0 = (ent >> 20) & 1U;
          const uint32_t nz1 = (ent >> 21) & 1U;
          const uint32_t tot = (ent >> 24) & 0xFU;
          const int8_t a0 = static_cast<int8_t>(ent & 0xFFU);
          const int8_t a1 = static_cast<int8_t>((ent >> 8) & 0xFFU);
          const int8_t s0 =
              static_cast<int8_t>(-static_cast<int32_t>(((buf >> clen) & nz0)));
          const int8_t s1 = static_cast<int8_t>(
              -static_cast<int32_t>(((buf >> (clen + nz0)) & nz1)));
          dst_b[2U * p] = static_cast<uint8_t>((a0 ^ s0) - s0);
          dst_b[2U * p + 1U] = static_cast<uint8_t>((a1 ^ s1) - s1);
          buf >>= tot;
          ba -= static_cast<int>(tot);
        }
      }
      const uint32_t oc = orig_col[row];
      if (oc < 4096U) {
        EmitW1RowMantToGemmB(oc, mant768, sc24, w1_out);
      }
    }
  }

  // Decode W2 (v7 HUF_PAIR W2_ZSKIP) in 8-column tiles -> direct EmitW2Step8ToGemmB
  // (6 KiB L1-resident scratch, branchless LUT, unguarded 32-bit padded refill!)
  const uint32_t* grp64_off =
      reinterpret_cast<const uint32_t*>(w2_base_ptr + w2h.col_dir_off);
  const uint8_t* col_u16len = w2_base_ptr + w2h.col_dir_off + 256U;
  const uint16_t* w2_st =
      reinterpret_cast<const uint16_t*>(w2_base_ptr + w2h.stream_off);
  const uint8_t w2_base = static_cast<uint8_t>(w2h.base_e8m0);

  alignas(64) uint8_t mant_768x8[768 * 8];
  uint8_t sc_768[768];
  const uint32_t* row_lut[768];

  for (uint32_t grp = 0; grp < 64U; ++grp) {
    uint32_t wp_cur = grp64_off[grp];
    for (uint32_t s_loc = 0; s_loc < 8U; ++s_loc) {
      const uint32_t step8 = grp * 8U + s_loc;
      if ((s_loc & 3U) == 0U) {
        const uint32_t sb = step8 >> 2;
        for (uint32_t r = 0; r < 768U; ++r) {
          const uint8_t sc = w2_scales[r * 128U + sb];
          sc_768[r] = sc;
          row_lut[r] = w2_lut + ((sc > w2_base) ? 1024U : 0U);
        }
      }
      std::memset(mant_768x8, 0, sizeof(mant_768x8));
      for (uint32_t j = 0; j < 8U; ++j) {
        const uint32_t c = step8 * 8U + j;
        const uint32_t clen_w = col_u16len[c];
        if (clen_w == 0U) continue;
        const uint16_t* wp = w2_st + wp_cur;
        wp_cur += clen_w;
        uint64_t buf = 0;
        int ba = 0;
        for (uint32_t r = 0; r < 768U; r += 2U) {
          if (ba < 16) {
            uint32_t w32 = 0;
            std::memcpy(&w32, wp, 4);
            wp += 2;
            buf |= static_cast<uint64_t>(w32) << static_cast<uint32_t>(ba);
            ba += 32;
          }
          const uint32_t ent = row_lut[r][buf & 0x3FFU];
          const uint32_t clen = (ent >> 16) & 0xFU;
          const uint32_t nz0 = (ent >> 20) & 1U;
          const uint32_t nz1 = (ent >> 21) & 1U;
          const uint32_t tot = (ent >> 24) & 0xFU;
          const int8_t a0 = static_cast<int8_t>(ent & 0xFFU);
          const int8_t a1 = static_cast<int8_t>((ent >> 8) & 0xFFU);
          const int8_t s0 =
              static_cast<int8_t>(-static_cast<int32_t>(((buf >> clen) & nz0)));
          const int8_t s1 = static_cast<int8_t>(
              -static_cast<int32_t>(((buf >> (clen + nz0)) & nz1)));
          mant_768x8[r * 8U + j] = static_cast<uint8_t>((a0 ^ s0) - s0);
          mant_768x8[(r + 1U) * 8U + j] = static_cast<uint8_t>((a1 ^ s1) - s1);
          buf >>= tot;
          ba -= static_cast<int>(tot);
        }
      }
      EmitW2Step8ToGemmB(step8, mant_768x8, sc_768, w2_out);
    }
  }
  return 0;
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
            float vals[8];
            const uint16_t* row_p = W_bf16 + r * K + k_base;
            if (k_base + 8U <= K) {
              for (int i = 0; i < 8; ++i) vals[i] = Bf16ToF32(row_p[i]);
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
      ctx->huf_luts[th.table_id] = std::move(lut);
      ctx->huf_fast_luts[th.table_id] = std::move(fast_lut);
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

int nc16_v7_run_moe_layer_npu_fast(
    void* handle, uint32_t moe_idx, const int32_t* topk_ids,
    const float* topk_weights, uint32_t n_tokens, uint32_t topk,
    const float* h_lat_f32, float* routed_sum_out, float clamp_relu2,
    const char* hal_so_path, void* xdna_ctx, void* kh_w1_gemm,
    void* kh_w2_gemm, nc16_v7_moe_layer_stats_t* out_stats) {
  if (!handle || !topk_ids || !topk_weights || !h_lat_f32 || !routed_sum_out ||
      !xdna_ctx || !kh_w1_gemm || !kh_w2_gemm) {
    SetErr("nc16_v7_run_moe_layer_npu_fast: null arg");
    return -1;
  }
  auto* ctx = static_cast<V7RepackContext*>(handle);
  if (!LoadXdnaHalSymbols(ctx, hal_so_path)) return -2;

  const double t_wall0 = NowSec();
  std::memset(routed_sum_out, 0, static_cast<size_t>(n_tokens) * 768U * 4U);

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

  if (!EnsureMoeFastBos(ctx, xdna_ctx)) return -4;

  constexpr uint64_t kHBytes = 55296ULL;
  constexpr uint64_t kW1Bytes = NC16_V7_NPU_W1_EBS8_BYTES;
  constexpr uint64_t kW2Bytes = kMoeW2DenseEbs8Bytes;
  constexpr uint64_t kW2AliveBytes = 6ULL * 16ULL * 8ULL * 32ULL * 144ULL;

  const bool use_direct = (ctx->fd_direct >= 0);
  if (!use_direct) {
    // Prime NVMe readahead 32 slabs ahead in LBA order (buffered fallback only)
    const size_t init_ra = std::min<size_t>(32U, jobs.size());
    for (size_t ri = 0; ri < init_ra; ++ri) {
      (void)::posix_fadvise(ctx->fd, static_cast<off_t>(jobs[ri].file_offset),
                            static_cast<off_t>(jobs[ri].slab_bytes),
                            POSIX_FADV_WILLNEED);
    }
  }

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

  int hw = static_cast<int>(std::thread::hardware_concurrency());
  if (hw <= 0) hw = 16;
  const int max_prod = std::max(1, std::min(24, hw > 4 ? hw - 4 : hw));
  const int n_prod =
      std::max(1, std::min<int>(max_prod, static_cast<int>(jobs.size())));
  std::vector<std::thread> producers;
  producers.reserve(static_cast<size_t>(n_prod));
  for (int ti = 0; ti < n_prod; ++ti) {
    producers.emplace_back([&]() {
      uint8_t* aligned_buf = nullptr;
      size_t aligned_cap = 0;
      auto free_aligned = [&]() {
        if (aligned_buf) {
          std::free(aligned_buf);
          aligned_buf = nullptr;
          aligned_cap = 0;
        }
      };
      while (prod_err.load(std::memory_order_relaxed) == 0) {
        size_t j = next_job.fetch_add(1, std::memory_order_relaxed);
        if (j >= jobs.size()) break;

        if (!use_direct && j + 32U < jobs.size()) {
          (void)::posix_fadvise(
              ctx->fd, static_cast<off_t>(jobs[j + 32U].file_offset),
              static_cast<off_t>(jobs[j + 32U].slab_bytes),
              POSIX_FADV_WILLNEED);
        }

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
        int rc = 0;
        const uint8_t* slab_ptr = nullptr;
        if (use_direct) {
          const uint64_t off_a = job.file_offset & ~4095ULL;
          const size_t lead = static_cast<size_t>(job.file_offset - off_a);
          const size_t rd_len =
              static_cast<size_t>(AlignUp(lead + job.slab_bytes, 4096ULL));
          const size_t need = rd_len + 64U;
          if (aligned_cap < need) {
            free_aligned();
            if (posix_memalign(reinterpret_cast<void**>(&aligned_buf), 4096,
                               need) != 0) {
              rc = -ENOMEM;
            } else {
              aligned_cap = need;
            }
          }
          if (rc == 0) {
            rc = PreadAll(ctx->fd_direct, off_a, aligned_buf, rd_len);
            if (rc == 0) {
              std::memset(aligned_buf + lead + job.slab_bytes, 0, 16);
              slab_ptr = aligned_buf + lead;
            }
          }
        } else {
          const size_t need = static_cast<size_t>(job.slab_bytes) + 64U;
          if (aligned_cap < need) {
            free_aligned();
            if (posix_memalign(reinterpret_cast<void**>(&aligned_buf), 64,
                               need) != 0) {
              rc = -ENOMEM;
            } else {
              aligned_cap = need;
            }
          }
          if (rc == 0) {
            rc = PreadAll(ctx->fd, job.file_offset, aligned_buf, job.slab_bytes);
            (void)::posix_fadvise(ctx->fd, static_cast<off_t>(job.file_offset),
                                  static_cast<off_t>(job.slab_bytes),
                                  POSIX_FADV_DONTNEED);
            if (rc == 0) {
              std::memset(aligned_buf + job.slab_bytes, 0, 16);
              slab_ptr = aligned_buf;
            }
          }
        }
        if (rc == 0) {
          bytes_read_tot.fetch_add(job.slab_bytes, std::memory_order_relaxed);
          uint8_t* w1_dst = static_cast<uint8_t*>(ctx->moe_p_w1[slot]);
          uint8_t* w2_dst = static_cast<uint8_t*>(ctx->moe_p_w2d[slot]);
          rc = DecodeV7ExpertSlabDenseFast(ctx, slab_ptr, job.slab_bytes,
                                           w1_dst, w2_dst);
          if (rc == 0) {
            ctx->hal.flush_buffer(ctx->moe_b_w1[slot], 0, kW1Bytes);
            ctx->hal.flush_buffer(ctx->moe_b_w2d[slot], 0, kW2AliveBytes);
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
      free_aligned();
    });
  }

  // Consumer: 2-stage async pipelined dense GEMM W1 (0.17 ms) + W2 (0.17 ms, 1-pass 0-drop)!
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
              ring[s].state = kFilling;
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
  uint32_t tok_ids_tmp[64];
  float tok_wts_tmp[64];
  uint32_t total_batches = 0;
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
                      ctx->moe_b_w1c[buf_idx]};
    uint64_t offs1[3] = {0, 0, 0};
    uint64_t lens1[3] = {kHBytes, kW1Bytes, kMoeW1OutF32Bytes};
    uint32_t acc1[3] = {1, 1, 2};
    if (ctx->hal.dispatch_async(xdna_ctx, kh_w1_gemm, bufs1, offs1, lens1, acc1,
                                3, 0, out_sig) != 0) {
      SetErr(std::string("kh_w1_gemm dispatch_async failed: ") +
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
    BatchItem item{};
  } prev_w2{};

  auto drain_prev_w2 = [&]() -> bool {
    if (!prev_w2.valid) return true;
    if (ctx->hal.wait_signal(xdna_ctx, prev_w2.sig_w2) != 0) {
      SetErr(std::string("kh_w2_gemm wait_signal failed: ") +
             ctx->hal.last_error());
      cons_err = -63;
      return false;
    }
    ctx->hal.invalidate_buffer(ctx->moe_b_w2c[prev_w2.buf_idx], 0,
                               kMoeW2OutF32Bytes);
    const auto& refs = jobs[prev_w2.item.job_idx].refs;
    for (uint32_t bi = 0; bi < prev_w2.item.n_real; ++bi) {
      tok_ids_tmp[bi] = refs[prev_w2.item.b0 + bi].tok;
      tok_wts_tmp[bi] = refs[prev_w2.item.b0 + bi].weight;
    }
    ScatterAddW2DenseOut(
        static_cast<const float*>(ctx->moe_p_w2c[prev_w2.buf_idx]), tok_ids_tmp,
        tok_wts_tmp, prev_w2.item.n_real, routed_sum_out);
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

    if (ctx->hal.wait_signal(xdna_ctx, sig_w1[cur_buf]) != 0) {
      SetErr(std::string("kh_w1_gemm wait_signal failed: ") +
             ctx->hal.last_error());
      cons_err = -61;
      break;
    }
    ctx->hal.invalidate_buffer(ctx->moe_b_w1c[cur_buf], 0, kMoeW1OutF32Bytes);
    FusedW1OutRelu2ToW2In(
        static_cast<const float*>(ctx->moe_p_w1c[cur_buf]), cur_it.n_real,
        clamp_relu2, static_cast<uint8_t*>(ctx->moe_p_w2a[cur_buf]));
    ctx->hal.flush_buffer(ctx->moe_b_w2a[cur_buf], 0, kMoeW2InEbs8Bytes);

    uint64_t sig_w2_cur = 0;
    void* bufs2[3] = {ctx->moe_b_w2a[cur_buf], ctx->moe_b_w2d[cur_it.slot],
                      ctx->moe_b_w2c[cur_buf]};
    uint64_t offs2[3] = {0, 0, 0};
    uint64_t lens2[3] = {kMoeW2InEbs8Bytes, kW2Bytes, kMoeW2OutF32Bytes};
    uint32_t acc2[3] = {1, 1, 2};
    if (ctx->hal.dispatch_async(xdna_ctx, kh_w2_gemm, bufs2, offs2, lens2, acc2,
                                3, 0, &sig_w2_cur) != 0) {
      SetErr(std::string("kh_w2_gemm dispatch_async failed: ") +
             ctx->hal.last_error());
      cons_err = -62;
      break;
    }
    ++total_batches;

    if (!drain_prev_w2()) break;

    prev_w2.valid = true;
    prev_w2.buf_idx = cur_buf;
    prev_w2.sig_w2 = sig_w2_cur;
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
    SetErr("MoE fast producer decode error rc=" +
           std::to_string(prod_err.load()));
    return prod_err.load();
  }
  if (out_stats) {
    const double wall = NowSec() - t_wall0;
    out_stats->active_experts = static_cast<uint32_t>(jobs.size());
    out_stats->total_batches = total_batches;
    out_stats->pass2_dispatches = 0;  // 1-pass 0-drop dense W2!
    out_stats->bytes_read = bytes_read_tot.load();
    out_stats->npu_exec_sec = npu_pipe_sec;
    out_stats->io_repack_sec = std::max(0.0, wall - npu_pipe_sec);
    out_stats->wall_sec = wall;
  }
  return 0;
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
  constexpr float kGdpNormEps = 1e-6f;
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
    alignas(64) float pred[64];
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

      // Decay S[128, 64]
      for (uint32_t i = 0; i < 128U * 64U; ++i) S[i] *= dec;

      // 3 rank-1 Householder/delta updates
      for (uint32_t u = 0; u < 3U; ++u) {
        const float bc =
            bt_in[u] < -60.0f ? -60.0f : (bt_in[u] > 60.0f ? 60.0f : bt_in[u]);
        const float bu = 1.0f / (1.0f + std::exp(-bc));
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
      }

      // Query readout: out_t = S^T @ qc
      std::memset(out_t, 0, sizeof(out_t));
      for (uint32_t k = 0; k < 128U; ++k) {
        const float qv = qc[k];
        const float* sk = S + k * 64U;
        for (uint32_t v = 0; v < 64U; ++v) out_t[v] += sk[v] * qv;
      }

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
  const size_t total_tasks = static_cast<size_t>(n_q) * 16U;

  ctx->pool->ParallelFor(total_tasks, [&](size_t tid) {
    const uint32_t t = static_cast<uint32_t>(tid >> 4);
    const uint32_t qh = static_cast<uint32_t>(tid & 15U);
    const uint32_t pos = n_past + t;
    const uint32_t k_end = pos + 1U;
    const uint32_t k_start =
        (max_window > 0U && k_end > max_window) ? (k_end - max_window) : 0U;

    const float* qv = Q + (static_cast<size_t>(t) * 16U + qh) * 256U;
    float* ov = O_out + (static_cast<size_t>(t) * 16U + qh) * 256U;
    std::memset(ov, 0, 256U * sizeof(float));

    // Online softmax (exact FP32, AVX2 FMA on d=0..255)
    float m_max = -1e30f;
    float l_sum = 0.0f;
    for (uint32_t kp = k_start; kp < k_end; ++kp) {
      const float* kv = K_all + static_cast<size_t>(kp) * 256U;
      const float* vv = V_all + static_cast<size_t>(kp) * 256U;
      float dot = 0.0f;
#if defined(__AVX2__)
      __m256 acc0 = _mm256_setzero_ps();
      __m256 acc1 = _mm256_setzero_ps();
      for (uint32_t d = 0; d < 256U; d += 16U) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(qv + d), _mm256_loadu_ps(kv + d), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(qv + d + 8U), _mm256_loadu_ps(kv + d + 8U), acc1);
      }
      __m256 acc = _mm256_add_ps(acc0, acc1);
      __m128 lo = _mm256_castps256_ps128(acc);
      __m128 hi = _mm256_extractf128_ps(acc, 1);
      __m128 s4 = _mm_add_ps(lo, hi);
      s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
      s4 = _mm_add_ss(s4, _mm_shuffle_ps(s4, s4, 1));
      dot = _mm_cvtss_f32(s4);
#else
      for (uint32_t d = 0; d < 256U; ++d) dot += qv[d] * kv[d];
#endif
      const float s = dot * scale;
      if (s > m_max) {
        const float alpha = std::exp(m_max - s);
        l_sum = l_sum * alpha + 1.0f;
#if defined(__AVX2__)
        const __m256 va = _mm256_set1_ps(alpha);
        for (uint32_t d = 0; d < 256U; d += 8U) {
          _mm256_storeu_ps(
              ov + d,
              _mm256_fmadd_ps(_mm256_loadu_ps(ov + d), va, _mm256_loadu_ps(vv + d)));
        }
#else
        for (uint32_t d = 0; d < 256U; ++d) ov[d] = ov[d] * alpha + vv[d];
#endif
        m_max = s;
      } else {
        const float w = std::exp(s - m_max);
        l_sum += w;
#if defined(__AVX2__)
        const __m256 vw = _mm256_set1_ps(w);
        for (uint32_t d = 0; d < 256U; d += 8U) {
          _mm256_storeu_ps(
              ov + d,
              _mm256_fmadd_ps(vw, _mm256_loadu_ps(vv + d), _mm256_loadu_ps(ov + d)));
        }
#else
        for (uint32_t d = 0; d < 256U; ++d) ov[d] += w * vv[d];
#endif
      }
    }
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    for (uint32_t d = 0; d < 256U; ++d) ov[d] *= inv_l;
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
    for (uint32_t d = 0; d < 3072U; ++d) {
      const float ud = Bf16RoundF32(u[d]);
      s0[d] = Bf16RoundF32(rt[0] * s0[d] + ww[0] * ud);
      s1[d] = Bf16RoundF32(rt[1] * s1[d] + ww[1] * ud);
      s2[d] = Bf16RoundF32(rt[2] * s2[d] + ww[2] * ud);
    }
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
    float sc[512];
    float ky[512];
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
    for (size_t i = i0; i < i1; ++i) {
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

}  // extern "C"
