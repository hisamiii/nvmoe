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

inline void QuantBfp16Ebs8(const float* __restrict vals,
                           uint8_t* __restrict out9) {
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
}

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
  const char* (*last_error)(void) = nullptr;
};

static constexpr int kMoeRingSlots = 6;  // 6 * 6.88 MiB = 41.3 MiB bounded ring

struct V7RepackContext {
  int fd = -1;
  std::string path;
  nc16_global_header_t hdr{};
  std::unique_ptr<WorkerPool> pool;

  // NCV6 codec tables indexed by table_id
  std::unordered_map<uint16_t, std::vector<uint32_t>> shk2_luts;
  std::unordered_map<uint16_t, std::unique_ptr<sfc_bf16_shk2_tbl_t>> shk2_tbls;
  std::unordered_map<uint16_t, std::vector<uint16_t>> huf_luts;
  std::unordered_map<uint16_t, std::unique_ptr<tans_v5_table_t>> e8m0_tbls;
  std::unordered_map<uint16_t, std::unique_ptr<tans_bf16_v5_table_t>> bfk2_tbls;

  // TOCs
  std::vector<nc16_tensor_desc_t> dense_toc;
  std::unordered_map<std::string, size_t> dense_map;
  std::vector<nc16_expert_desc_t> expert_toc;
  std::unordered_map<uint32_t, size_t> expert_map;

  // Reusable bounded ring for overlapped MoE layer execution (~41.3 MiB)
  std::vector<uint8_t> ring_w1;
  std::vector<uint8_t> ring_w2;

  // Cached XDNA HAL symbols (never owns xdna_ctx!)
  XdnaHalApi hal;
  bool hal_loaded = false;

  ~V7RepackContext() {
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
  std::vector<uint8_t> w1_sc_coal(static_cast<size_t>(n_grp) * 24U * 64U);
  if (hdr.flags & NC16_SLAB_FLAG_V6_SCALES_TANS) {
    if (it_w1_sc0 == ctx->e8m0_tbls.end() || it_w1_sc1 == ctx->e8m0_tbls.end()) {
      return -47;
    }
    const uint8_t* w1sc = slab_ptr + hdr.w1_scales_off;
    int rc = tans_v5_decode_scales_w64(
        it_w1_sc0->second.get(), it_w1_sc1->second.get(), n_grp * 24U, 24U,
        static_cast<uint8_t>(hdr.w1_base_e8m0), w1sc,
        reinterpret_cast<const uint16_t*>(w1sc + 64U),
        (hdr.w1_scales_len - 64U) / 2U, w1_sc_coal.data());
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
      !sym("nc16_xdna_last_error", ctx->hal.last_error)) {
    dlclose(lib);
    ctx->hal.lib = nullptr;
    return false;
  }
  ctx->hal_loaded = true;
  return true;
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
      ctx->huf_luts[th.table_id] = std::move(lut);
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

  // Ensure bounded ring (~41.3 MiB) allocated once in ctx
  if (ctx->ring_w1.size() != kMoeRingSlots * NC16_V7_NPU_W1_EBS8_BYTES) {
    ctx->ring_w1.resize(kMoeRingSlots * NC16_V7_NPU_W1_EBS8_BYTES);
    ctx->ring_w2.resize(kMoeRingSlots * NC16_V7_NPU_W2_EBS16_BYTES);
  }

  // Allocate XDNA scratch BOs for this layer (~7.7 MiB total)
  constexpr uint64_t kHBytes = 55296ULL;
  constexpr uint64_t kW1Bytes = NC16_V7_NPU_W1_EBS8_BYTES;
  constexpr uint64_t kW2Bytes = NC16_V7_NPU_W2_EBS16_BYTES;
  constexpr uint64_t kQex12Bytes = 4ULL * 8ULL * 11264ULL;
  constexpr uint64_t kQexBytes = 4ULL * 8ULL * 5632ULL;
  constexpr uint64_t kYBytes = 64ULL * 768ULL * 4ULL;

  void *p_h = nullptr, *p_w1 = nullptr, *p_q12 = nullptr;
  void *p_w2 = nullptr, *p_q = nullptr, *p_y = nullptr;
  void* b_h = ctx->hal.alloc_buffer(xdna_ctx, kHBytes, 64, &p_h);
  void* b_w1 = ctx->hal.alloc_buffer(xdna_ctx, kW1Bytes, 64, &p_w1);
  void* b_q12 = ctx->hal.alloc_buffer(xdna_ctx, kQex12Bytes, 64, &p_q12);
  void* b_w2 = ctx->hal.alloc_buffer(xdna_ctx, kW2Bytes, 64, &p_w2);
  void* b_q = ctx->hal.alloc_buffer(xdna_ctx, kQexBytes, 64, &p_q);
  void* b_y = ctx->hal.alloc_buffer(xdna_ctx, kYBytes, 64, &p_y);
  auto cleanup_bos = [&]() {
    if (b_h) ctx->hal.free_buffer(xdna_ctx, b_h);
    if (b_w1) ctx->hal.free_buffer(xdna_ctx, b_w1);
    if (b_q12) ctx->hal.free_buffer(xdna_ctx, b_q12);
    if (b_w2) ctx->hal.free_buffer(xdna_ctx, b_w2);
    if (b_q) ctx->hal.free_buffer(xdna_ctx, b_q);
    if (b_y) ctx->hal.free_buffer(xdna_ctx, b_y);
  };
  if (!b_h || !b_w1 || !b_q12 || !b_w2 || !b_q || !b_y) {
    cleanup_bos();
    SetErr("nc16_xdna_alloc_buffer failed for MoE scratch");
    return -4;
  }

  // 2. Overlapped multi-threaded producer -> bounded ring -> NPU consumer!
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

  const int n_prod =
      std::max(1, std::min<int>(8, std::min<int>(ctx->pool->NumThreads(),
                                                 static_cast<int>(jobs.size()))));
  std::vector<std::thread> producers;
  producers.reserve(static_cast<size_t>(n_prod));
  for (int ti = 0; ti < n_prod; ++ti) {
    producers.emplace_back([&]() {
      std::vector<uint8_t> slab_buf;
      while (prod_err.load(std::memory_order_relaxed) == 0) {
        size_t j = next_job.fetch_add(1, std::memory_order_relaxed);
        if (j >= jobs.size()) break;

        // Claim a free ring slot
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
        if (rc == 0) {
          bytes_read_tot.fetch_add(job.slab_bytes, std::memory_order_relaxed);
          uint8_t* w1_dst =
              ctx->ring_w1.data() + static_cast<size_t>(slot) * kW1Bytes;
          uint8_t* w2_dst =
              ctx->ring_w2.data() + static_cast<size_t>(slot) * kW2Bytes;
          rc = DecodeV7ExpertSlabSingleThread(ctx, slab_buf.data(),
                                              job.slab_bytes, w1_dst, w2_dst);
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

  // Consumer on main thread: runs /dev/accel/accel0 2-pass MoE kernels
  std::vector<float> h_tile(64U * 768U, 0.0f);
  std::vector<float> y_tile(64U * 768U, 0.0f);
  std::vector<uint8_t> qex1(kQexBytes);
  std::vector<uint8_t> qex2(kQexBytes);

  uint32_t total_batches = 0;
  uint32_t pass2_dispatches = 0;
  double npu_exec_sec = 0.0;
  int cons_err = 0;
  size_t done_jobs = 0;

  while (done_jobs < jobs.size() && cons_err == 0) {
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
            return true;
          }
        }
        return false;
      });
    }
    if (slot < 0) {
      cons_err = prod_err.load();
      break;
    }

    // Copy repacked weights to XDNA BOs and release ring slot immediately
    const uint8_t* w1_src =
        ctx->ring_w1.data() + static_cast<size_t>(slot) * kW1Bytes;
    const uint8_t* w2_src =
        ctx->ring_w2.data() + static_cast<size_t>(slot) * kW2Bytes;
    std::memcpy(p_w1, w1_src, kW1Bytes);
    std::memcpy(p_w2, w2_src, kW2Bytes);
    ctx->hal.flush_buffer(b_w1, 0, kW1Bytes);
    ctx->hal.flush_buffer(b_w2, 0, kW2Bytes);

    {
      std::lock_guard<std::mutex> lk(ring_mu);
      ring[slot].state = kFree;
    }
    cv_prod.notify_one();

    const auto& refs = jobs[j].refs;
    const size_t B = refs.size();
    for (size_t b0 = 0; b0 < B; b0 += 64U) {
      const size_t b1 = std::min(B, b0 + 64U);
      const uint32_t n_real = static_cast<uint32_t>(b1 - b0);
      std::memset(h_tile.data(), 0, 64U * 768U * sizeof(float));
      for (uint32_t bi = 0; bi < n_real; ++bi) {
        const uint32_t tok = refs[b0 + bi].tok;
        std::memcpy(h_tile.data() + static_cast<size_t>(bi) * 768U,
                    h_lat_f32 + static_cast<size_t>(tok) * 768U,
                    768U * sizeof(float));
      }
      PackDense64x768(h_tile.data(), static_cast<uint8_t*>(p_h));
      ctx->hal.flush_buffer(b_h, 0, kHBytes);

      void* bufs1[3] = {b_h, b_w1, b_q12};
      uint64_t offs1[3] = {0, 0, 0};
      uint64_t lens1[3] = {kHBytes, kW1Bytes, kQex12Bytes};
      uint32_t acc1[3] = {1, 1, 2};
      uint64_t ns1 = 0;
      if (ctx->hal.dispatch_sync(xdna_ctx, kh_w1, bufs1, offs1, lens1, acc1, 3,
                                 0, &ns1) != 0) {
        SetErr(std::string("kh_w1 dispatch failed: ") + ctx->hal.last_error());
        cons_err = -60;
        break;
      }
      npu_exec_sec += static_cast<double>(ns1) * 1e-9;
      ctx->hal.invalidate_buffer(b_q12, 0, kQex12Bytes);

      const bool has_overflow = SplitQex12Buffer(
          static_cast<const uint8_t*>(p_q12), qex1.data(), qex2.data());

      // Pass 1
      std::memcpy(p_q, qex1.data(), kQexBytes);
      ctx->hal.flush_buffer(b_q, 0, kQexBytes);
      void* bufs2[3] = {b_w2, b_q, b_y};
      uint64_t offs2[3] = {0, 0, 0};
      uint64_t lens2[3] = {kW2Bytes, kQexBytes, kYBytes};
      uint32_t acc2[3] = {1, 1, 2};
      uint64_t ns2 = 0;
      if (ctx->hal.dispatch_sync(xdna_ctx, kh_w2, bufs2, offs2, lens2, acc2, 3,
                                 0, &ns2) != 0) {
        SetErr(std::string("kh_w2 pass1 dispatch failed: ") +
               ctx->hal.last_error());
        cons_err = -61;
        break;
      }
      npu_exec_sec += static_cast<double>(ns2) * 1e-9;
      ctx->hal.invalidate_buffer(b_y, 0, kYBytes);
      UnpackMoeY(static_cast<const float*>(p_y), y_tile.data(), n_real, false);
      ++total_batches;

      // Conditional Pass 2 (0.0% dropped neurons!)
      if (has_overflow) {
        std::memcpy(p_q, qex2.data(), kQexBytes);
        ctx->hal.flush_buffer(b_q, 0, kQexBytes);
        uint64_t ns3 = 0;
        if (ctx->hal.dispatch_sync(xdna_ctx, kh_w2, bufs2, offs2, lens2, acc2,
                                   3, 0, &ns3) != 0) {
          SetErr(std::string("kh_w2 pass2 dispatch failed: ") +
                 ctx->hal.last_error());
          cons_err = -62;
          break;
        }
        npu_exec_sec += static_cast<double>(ns3) * 1e-9;
        ctx->hal.invalidate_buffer(b_y, 0, kYBytes);
        UnpackMoeY(static_cast<const float*>(p_y), y_tile.data(), n_real, true);
        ++pass2_dispatches;
      }

      // Weighted FP32 scatter-add into routed_sum_out
      for (uint32_t bi = 0; bi < n_real; ++bi) {
        const uint32_t tok = refs[b0 + bi].tok;
        const float wt = refs[b0 + bi].weight;
        const float* src = y_tile.data() + static_cast<size_t>(bi) * 768U;
        float* dst = routed_sum_out + static_cast<size_t>(tok) * 768U;
        for (uint32_t c = 0; c < 768U; ++c) {
          dst[c] += wt * src[c];
        }
      }
    }
    ++done_jobs;
  }

  if (cons_err != 0) {
    prod_err.store(cons_err);
    cv_prod.notify_all();
  }
  for (auto& th : producers) {
    if (th.joinable()) th.join();
  }
  cleanup_bos();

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
    out_stats->npu_exec_sec = npu_exec_sec;
    out_stats->io_repack_sec = std::max(0.0, wall - npu_exec_sec);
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

    // Online softmax (exact FP32, zero dynamic allocation)
    float m_max = -1e30f;
    float l_sum = 0.0f;
    for (uint32_t kp = k_start; kp < k_end; ++kp) {
      const float* kv = K_all + static_cast<size_t>(kp) * 256U;
      const float* vv = V_all + static_cast<size_t>(kp) * 256U;
      float dot = 0.0f;
      for (uint32_t d = 0; d < 256U; ++d) dot += qv[d] * kv[d];
      const float s = dot * scale;
      if (s > m_max) {
        const float alpha = std::exp(m_max - s);
        l_sum = l_sum * alpha + 1.0f;
        for (uint32_t d = 0; d < 256U; ++d) ov[d] = ov[d] * alpha + vv[d];
        m_max = s;
      } else {
        const float w = std::exp(s - m_max);
        l_sum += w;
        for (uint32_t d = 0; d < 256U; ++d) ov[d] += w * vv[d];
      }
    }
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    for (uint32_t d = 0; d < 256U; ++d) ov[d] *= inv_l;
  });
  return 0;
}

}  // extern "C"
