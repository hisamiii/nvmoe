// Copyright 2026 NemoChonk-16G Contributors
// Multi-threaded C++20 O_DIRECT v3 & v5 (MXFP4_QUAD8 + BF16_SHIFT_K2) ->
// AIE2P bfp16ebs8 / bfp16ebs16 host repacker.

#include "npu_repack_mt.h"

#include <fcntl.h>
#include <liburing.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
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

#include "nc16_format.h"
#include "tans_codec.h"
#include "uring_provider.h"

namespace {

thread_local std::string g_repack_err;

void SetErr(const std::string& msg) { g_repack_err = msg; }

uint64_t NowNs() {
  struct timespec ts {};
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL +
         static_cast<uint64_t>(ts.tv_nsec);
}

// Exact MXFP4 E2M1 * 16 in signed int8 -> exact 0.000e+00 BFP16 mantissa!
alignas(64) static constexpr int8_t kE2M1I8[16] = {
    0,  8,  16,  24,  32,  48,  64,  96,
    0, -8, -16, -24, -32, -48, -64, -96,
};

// Persistent zero-spin-wait thread pool (condition variable; 0% CPU when idle).
class WorkerPool {
 public:
  explicit WorkerPool(int n_threads) {
    int hw = static_cast<int>(std::thread::hardware_concurrency());
    if (hw <= 0) hw = 4;
    if (n_threads <= 0) {
      n_threads = std::min(16, hw);
    }
    n_threads_ = std::max(1, std::min(n_threads, 64));
    // Spawn (n_threads_ - 1) background workers; caller thread participates too.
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

  // Executes fn(i) for i in [0, count) using dynamic chunk stealing across pool + caller.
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

    // Caller thread executes work immediately alongside workers!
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
        if (--remaining_workers_ == 0) {
          cv_done_.notify_one();
        }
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

// Pre-baked 1 KiB/bucket v5 LUT combining tANS state transition + exact signed
// int8 kE2M1I8 mantissa in bits [31:24] (eliminates sym_at & kE2M1I8 lookups!).
//   bits [7:0]   = new_state_base
//   bits [11:8]  = nb_bits
//   bits [19:12] = mask
//   bit  [20]    = is_ge67
//   bits [31:24] = static_cast<uint8_t>(kE2M1I8[sym_at[s] & 15])
struct FastV5QuadLut {
  uint32_t bkt[4][256];
};

static void BuildFastV5QuadLut(const tans_v5_quad_table_t* qt,
                               FastV5QuadLut* out) {
  for (int b = 0; b < 4; ++b) {
    const tans_v5_table_t* t = &qt->bkt[b];
    for (int s = 0; s < 256; ++s) {
      const uint32_t e = t->lut[s];
      const uint32_t base = e & NC16_V5_TABLE_MASK;
      const uint32_t nb = (e >> 10) & 15U;
      const uint32_t mk = (e >> 14) & 255U;
      const uint32_t ge67 = (e & 256U) ? (1U << 20) : 0U;
      const uint8_t mant = static_cast<uint8_t>(kE2M1I8[t->sym_at[s] & 15U]);
      out->bkt[b][s] = base | (nb << 8) | (mk << 12) | ge67 |
                       (static_cast<uint32_t>(mant) << 24);
    }
  }
}

struct RepackContext {
  std::unique_ptr<WorkerPool> pool;
  bool has_archive = false;
  bool use_o_direct = false;
  std::string nc16_path;
  nc16_global_header_t hdr = {};
  std::unique_ptr<nc16::UringWeightProvider> uring;

  // Pre-built tANS tables indexed by table_id
  std::unordered_map<uint32_t, std::unique_ptr<tans_table_t>> v3_tables;
  std::unordered_map<uint32_t, std::unique_ptr<tans_v5_quad_table_t>> v5_quad_tables;
  std::unordered_map<uint32_t, std::unique_ptr<FastV5QuadLut>> v5_fast_quad_luts;
  std::unordered_map<uint32_t, std::unique_ptr<tans_v5_table_t>> v5_sc_tables;
  std::unordered_map<uint32_t, std::unique_ptr<tans_bf16_v5_table_t>> v5_bf16_tables;

  // TOCs
  std::vector<nc16_expert_desc_t> expert_toc;
  std::unordered_map<uint64_t, size_t> expert_map;  // (moe_idx << 16) | expert_idx -> toc idx
  std::vector<nc16_tensor_desc_t> dense_toc;
  std::unordered_map<std::string, size_t> dense_map;

  // Persistent <= 128 MiB bounded staging ring for 3-stage pipeline (eliminates
  // per-prompt mmap + 128 MiB page-fault + munmap overhead while respecting cap!)
  void* pipe_nvme_arena = nullptr;
  uint64_t pipe_nvme_arena_bytes = 0;
  void* pipe_npu_ring = nullptr;
  uint64_t pipe_npu_ring_bytes = 0;

  ~RepackContext() {
    if (pipe_nvme_arena && pipe_nvme_arena_bytes > 0) {
      ::munmap(pipe_nvme_arena, static_cast<size_t>(pipe_nvme_arena_bytes));
      pipe_nvme_arena = nullptr;
      pipe_nvme_arena_bytes = 0;
    }
    if (pipe_npu_ring && pipe_npu_ring_bytes > 0) {
      ::munmap(pipe_npu_ring, static_cast<size_t>(pipe_npu_ring_bytes));
      pipe_npu_ring = nullptr;
      pipe_npu_ring_bytes = 0;
    }
  }
};

// Exact AIE2P bfp16ebs8 quantizer for 8 float32 values -> 9 bytes [E, m0..m7].
// Bit-identical to gen_npu_prefill_bridge.py:quant_bfp16_ebs8_vec (float64 scale, DAZ, RNE).
inline void QuantBfp16Ebs8(const float* __restrict vals, uint8_t* __restrict out9) {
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
    double r = std::rint(static_cast<double>(x[i]) * scale);
    int qi = static_cast<int>(r);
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

inline float Bf16ToF32(uint16_t h) {
  uint32_t u = static_cast<uint32_t>(h) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

// Fast emit for ONE W1 row whose 768 bytes ALREADY hold pre-mapped signed int8
// kE2M1I8 mantissas (2 instructions per 8-element sub-block!).
inline void EmitW1RowMantToEbs8(uint32_t orig_r, const uint8_t* __restrict mant768,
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

// Fast zeroing of a single dead W1 row (only ~89 dead rows per slab = 77 KiB
// instead of zeroing the entire 3.54 MiB w1_out!).
inline void ZeroW1DeadRow(uint32_t orig_r, uint8_t* __restrict w1_out) {
  const size_t col = orig_r >> 9;
  const size_t st = (orig_r >> 4) & 31U;
  const size_t r16 = orig_r & 15U;
  uint8_t* base = w1_out + ((col * 32U + st) * 96U) * 144U + r16 * 9U;
  for (size_t s = 0; s < 96U; ++s) {
    std::memset(base + s * 144U, 0, 9);
  }
}

// Fast SIMD emit for ONE 16-col K-step where mant_768x16 ALREADY holds signed
// int8 kE2M1I8 mantissas (3 instructions per 16-element strip!).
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
        dst[0] = is_zero ? 0U : static_cast<uint8_t>(sc_p2 > 255U ? 255U : sc_p2);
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

// Fast SIMD emit for ONE full W2 row where mant4096 ALREADY holds signed int8 mantissas.
inline void EmitW2RowMantToEbs16(size_t r, const uint8_t* __restrict mant4096,
                                 const uint8_t* __restrict sc128,
                                 uint8_t* __restrict w2_out) {
  const size_t col = r / 96U;
  const size_t rem = r - col * 96U;
  const size_t rs = rem >> 4;
  const size_t r16 = rem & 15U;
  for (size_t kc = 0; kc < 8U; ++kc) {
    uint8_t* base = w2_out + (((col * 8U + kc) * 6U + rs) * 32U) * (16U * 17U) + r16 * 17U;
    for (size_t s32 = 0; s32 < 32U; ++s32) {
      const size_t step16 = kc * 32U + s32;
      const uint8_t* m16 = mant4096 + step16 * 16U;
      uint8_t* dst = base + s32 * (16U * 17U);
#if defined(__SSE4_1__)
      const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(m16));
      const int is_zero = _mm_testz_si128(v, v);
      const uint32_t sc_p2 = static_cast<uint32_t>(sc128[step16 >> 1]) + 2U;
      dst[0] = is_zero ? 0U : static_cast<uint8_t>(sc_p2 > 255U ? 255U : sc_p2);
      _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 1), v);
#else
      uint64_t lo = 0, hi = 0;
      std::memcpy(&lo, m16, 8);
      std::memcpy(&hi, m16 + 8, 8);
      const uint32_t sc_p2 = static_cast<uint32_t>(sc128[step16 >> 1]) + 2U;
      dst[0] = ((lo | hi) != 0ULL)
                   ? static_cast<uint8_t>(sc_p2 > 255U ? 255U : sc_p2)
                   : 0U;
      std::memcpy(dst + 1, &lo, 8);
      std::memcpy(dst + 9, &hi, 8);
#endif
    }
  }
}

// Helper: emit ONE W1 original row (768 nibbles + 24 E8M0 scales) directly into AIE2P bfp16ebs8
// layout: [8_col, 32_st, 96_s, 2_half, 8_r, 9_B].
inline void EmitW1RowToEbs8(uint32_t orig_r, const uint8_t* nib768,
                            const uint8_t* sc24, uint8_t* w1_out) {
  const size_t col = orig_r >> 9;
  const size_t st = (orig_r >> 4) & 31U;
  const size_t r16 = orig_r & 15U;  // half*8 + r8
  uint8_t* base = w1_out + ((col * 32U + st) * 96U) * 144U + r16 * 9U;
  for (size_t b = 0; b < 24U; ++b) {
    const uint32_t sc_p2 = static_cast<uint32_t>(sc24[b]) + 2U;
    const uint8_t e_val = static_cast<uint8_t>(sc_p2 > 255U ? 255U : sc_p2);
    const uint8_t* nb = nib768 + b * 32U;
    for (size_t sub = 0; sub < 4U; ++sub) {
      uint8_t* dst = base + (b * 4U + sub) * 144U;
      const uint8_t* s8 = nb + sub * 8U;
      uint8_t nz = 0;
      for (size_t k = 0; k < 8U; ++k) {
        int8_t m = kE2M1I8[s8[k] & 15U];
        dst[1 + k] = static_cast<uint8_t>(m);
        nz |= static_cast<uint8_t>(m);
      }
      dst[0] = nz ? e_val : 0U;
    }
  }
}

// Helper: emit ONE 16-col K-step (`step16 in 0..255`) across ALL 768 rows into AIE2P W2 bfp16ebs16
// layout: [8_col, 8_kc, 6_rs, 32_s, 16_r, 17_B].
// `nibs_768x16[r * 16 + j]` holds the 16 nibbles for row r; `sc_768[r]` is the E8M0 scale for block `step16 >> 1`.
inline void EmitW2Step16AllRows(size_t step16, const uint8_t* nibs_768x16,
                                const uint8_t* sc_768, uint8_t* w2_out) {
  const size_t kc = step16 >> 5;
  const size_t s32 = step16 & 31U;
  for (size_t col = 0; col < 8U; ++col) {
    for (size_t rs = 0; rs < 6U; ++rs) {
      uint8_t* dst_strip = w2_out +
                           ((((col * 8U + kc) * 6U + rs) * 32U + s32) * 16U) * 17U;
      const size_t r_base = col * 96U + rs * 16U;
      for (size_t r16 = 0; r16 < 16U; ++r16) {
        const size_t r = r_base + r16;
        const uint8_t* n16 = nibs_768x16 + r * 16U;
        uint8_t* dst = dst_strip + r16 * 17U;
        uint8_t nz = 0;
        for (size_t j = 0; j < 16U; ++j) {
          int8_t m = kE2M1I8[n16[j] & 15U];
          dst[1 + j] = static_cast<uint8_t>(m);
          nz |= static_cast<uint8_t>(m);
        }
        const uint32_t sc_p2 = static_cast<uint32_t>(sc_768[r]) + 2U;
        dst[0] = nz ? static_cast<uint8_t>(sc_p2 > 255U ? 255U : sc_p2) : 0U;
      }
    }
  }
}

// Helper: emit ONE full row r (4096 nibbles + 128 scales) into AIE2P W2 bfp16ebs16.
inline void EmitW2RowToEbs16(size_t r, const uint8_t* nib4096,
                             const uint8_t* sc128, uint8_t* w2_out) {
  const size_t col = r / 96U;
  const size_t rem = r - col * 96U;
  const size_t rs = rem >> 4;
  const size_t r16 = rem & 15U;
  for (size_t kc = 0; kc < 8U; ++kc) {
    uint8_t* base = w2_out + (((col * 8U + kc) * 6U + rs) * 32U) * (16U * 17U) + r16 * 17U;
    for (size_t s32 = 0; s32 < 32U; ++s32) {
      const size_t step16 = kc * 32U + s32;
      const uint8_t* n16 = nib4096 + step16 * 16U;
      uint8_t* dst = base + s32 * (16U * 17U);
      uint8_t nz = 0;
      for (size_t j = 0; j < 16U; ++j) {
        int8_t m = kE2M1I8[n16[j] & 15U];
        dst[1 + j] = static_cast<uint8_t>(m);
        nz |= static_cast<uint8_t>(m);
      }
      const uint32_t sc_p2 = static_cast<uint32_t>(sc128[step16 >> 1]) + 2U;
      dst[0] = nz ? static_cast<uint8_t>(sc_p2 > 255U ? 255U : sc_p2) : 0U;
    }
  }
}

int RepackV3SlabMt(RepackContext* ctx, const uint8_t* slab_ptr, size_t slab_bytes,
                   const nc16_expert_slab_hdr_t& hdr,
                   uint8_t* w1_out, uint8_t* w2_out) {
  auto it_w1 = ctx->v3_tables.find(hdr.tbl_w1_nib);
  if (it_w1 == ctx->v3_tables.end()) {
    SetErr("missing v3 w1 tANS table id " + std::to_string(hdr.tbl_w1_nib));
    return -10;
  }
  const tans_table_t* tbl_w1 = it_w1->second.get();
  if (!(hdr.flags & NC16_SLAB_FLAG_W2_RAW_KM)) {
    SetErr("legacy v2 tANS w2 not supported in fast repacker");
    return -11;
  }

  // Extract alive indices from 512-byte bitmap.
  uint16_t alive_idx[4096];
  size_t n_alive_bm = 0;
  for (size_t wi = 0; wi < 64U; ++wi) {
    uint64_t bm = hdr.alive_bitmap[wi];
    while (bm) {
      int bit = __builtin_ctzll(bm);
      alive_idx[n_alive_bm++] = static_cast<uint16_t>(wi * 64U + static_cast<size_t>(bit));
      bm &= bm - 1ULL;
    }
  }
  const size_t n_alive = std::min(static_cast<size_t>(hdr.n_alive), n_alive_bm);

  // Parallel zero w1_out (only needed for dead rows; fast 16-thread memset takes ~0.08 ms!).
  constexpr size_t kZeroChunks = 16;
  ctx->pool->ParallelFor(kZeroChunks, [&](size_t c) {
    size_t w1_s = (NC16_NPU_W1_EBS8_BYTES * c) / kZeroChunks;
    size_t w1_e = (NC16_NPU_W1_EBS8_BYTES * (c + 1)) / kZeroChunks;
    std::memset(w1_out + w1_s, 0, w1_e - w1_s);
  });

  const int32_t* w1_meta = reinterpret_cast<const int32_t*>(slab_ptr + hdr.w1_meta_off);
  const uint32_t* w1_stream = reinterpret_cast<const uint32_t*>(slab_ptr + hdr.w1_stream_off);
  const size_t w1_words = hdr.w1_stream_len / 4U;
  const uint8_t base_e8m0 = static_cast<uint8_t>(hdr.w1_base_e8m0);
  const uint32_t* lut = tbl_w1->lut_mxfp4;
  const uint8_t* sym_at = tbl_w1->sym_at;

  const int8_t* w2_scales_km = reinterpret_cast<const int8_t*>(slab_ptr + hdr.w2_scales_off);
  const uint16_t* w2_col_rank = reinterpret_cast<const uint16_t*>(slab_ptr + hdr.w2_col_off_off);
  const uint8_t* w2_raw = slab_ptr + hdr.w2_stream_off;
  const size_t w2_raw_bytes = hdr.w2_stream_len;
  if (hdr.w2_stream_off + w2_raw_bytes > slab_bytes) {
    SetErr("v3 slab truncated");
    return -12;
  }

  // Fuse W1 (64 chunks of rows) + W2 (64 chunks of 4 step16s) into ONE single ParallelFor barrier!
  constexpr size_t kW1Tasks = 64;
  constexpr size_t kW2Tasks = 64;  // 256 step16s / 4 = 64 tasks
  std::atomic<int> err_code{0};

  ctx->pool->ParallelFor(kW1Tasks + kW2Tasks, [&](size_t tid) {
    if (err_code.load(std::memory_order_relaxed) != 0) return;
    if (tid < kW1Tasks) {
      size_t r0 = (n_alive * tid) / kW1Tasks;
      size_t r1 = (n_alive * (tid + 1)) / kW1Tasks;
      uint8_t nib768[768];
      uint8_t sc24[24];
      for (size_t r = r0; r < r1; ++r) {
        uint32_t p01 = static_cast<uint32_t>(w1_meta[r * 3U + 0]);
        uint32_t p23 = static_cast<uint32_t>(w1_meta[r * 3U + 1]);
        size_t pos = static_cast<size_t>(static_cast<uint32_t>(w1_meta[r * 3U + 2]));
        uint32_t s0 = p01 & 1023U;
        uint32_t s1 = (p01 >> 16) & 1023U;
        uint32_t s2 = p23 & 1023U;
        uint32_t s3 = (p23 >> 16) & 1023U;
        uint64_t bb = 0;
        int32_t ba = 0;

        for (size_t b = 0; b < 24U; ++b) {
          if (ba < 32) {
            if (pos >= w1_words) { err_code.store(-13); return; }
            bb |= (static_cast<uint64_t>(w1_stream[pos])) << static_cast<uint32_t>(ba);
            ba += 32;
            pos += 64U;
          }
          uint32_t lo = static_cast<uint32_t>(bb);
          uint8_t e8;
          uint32_t nb_e;
          if ((lo & 1U) == 0U) {
            e8 = base_e8m0;
            nb_e = 1U;
          } else if (((lo >> 1) & 1U) == 0U) {
            e8 = static_cast<uint8_t>(base_e8m0 + 1U);
            nb_e = 2U;
          } else {
            e8 = static_cast<uint8_t>((lo >> 2) & 0xFFU);
            nb_e = 10U;
          }
          sc24[b] = e8;
          bb >>= nb_e;
          ba -= static_cast<int32_t>(nb_e);

          uint8_t* dst_b = nib768 + b * 32U;
          for (size_t q = 0; q < 8U; ++q) {
            if (ba < 32) {
              if (pos >= w1_words) { err_code.store(-14); return; }
              bb |= (static_cast<uint64_t>(w1_stream[pos])) << static_cast<uint32_t>(ba);
              ba += 32;
              pos += 64U;
            }
            uint32_t bb32 = static_cast<uint32_t>(bb);
            uint32_t tot = 0;

            dst_b[q * 4U + 0] = sym_at[s0];
            uint32_t e0 = lut[s0];
            uint32_t nb0 = (e0 >> 10) & 15U;
            s0 = (e0 & 1023U) + (bb32 & ((e0 >> 14) & 255U));
            bb32 >>= nb0; tot += nb0;

            dst_b[q * 4U + 1] = sym_at[s1];
            uint32_t e1 = lut[s1];
            uint32_t nb1 = (e1 >> 10) & 15U;
            s1 = (e1 & 1023U) + (bb32 & ((e1 >> 14) & 255U));
            bb32 >>= nb1; tot += nb1;

            dst_b[q * 4U + 2] = sym_at[s2];
            uint32_t e2 = lut[s2];
            uint32_t nb2 = (e2 >> 10) & 15U;
            s2 = (e2 & 1023U) + (bb32 & ((e2 >> 14) & 255U));
            bb32 >>= nb2; tot += nb2;

            dst_b[q * 4U + 3] = sym_at[s3];
            uint32_t e3 = lut[s3];
            uint32_t nb3 = (e3 >> 10) & 15U;
            s3 = (e3 & 1023U) + (bb32 & ((e3 >> 14) & 255U));
            tot += nb3;

            bb >>= tot;
            ba -= static_cast<int32_t>(tot);
          }
        }
        EmitW1RowToEbs8(alive_idx[r], nib768, sc24, w1_out);
      }
    } else {
      // W2 RAW_KM task: 4 consecutive step16s (64 columns) = 2 MXFP4 blocks!
      const size_t grp = tid - kW1Tasks;  // 0..63
      uint8_t nibs_768x16[768 * 16];
      uint8_t sc_768[768];
      for (size_t s_loc = 0; s_loc < 4U; ++s_loc) {
        const size_t step16 = grp * 4U + s_loc;
        const size_t blk = step16 >> 1;
        // Untranspose scales for this block [blk, 12, 64] -> sc_768[768]
        if ((s_loc & 1U) == 0U) {
          const int8_t* sk = w2_scales_km + blk * 768U;
          for (size_t r = 0; r < 768U; ++r) {
            sc_768[r] = static_cast<uint8_t>(sk[r]);
          }
        }
        std::memset(nibs_768x16, 0, sizeof(nibs_768x16));
        const size_t k_base = step16 * 16U;
        for (size_t j = 0; j < 16U; ++j) {
          const size_t k = k_base + j;
          if (((hdr.alive_bitmap[k >> 6] >> (k & 63U)) & 1ULL) == 0ULL) continue;
          const size_t rk = w2_col_rank[k];
          if ((rk + 1U) * 384U > w2_raw_bytes) { err_code.store(-15); return; }
          const uint8_t* src = w2_raw + rk * 384U;
          for (size_t p = 0; p < 384U; ++p) {
            uint8_t byte = src[p];
            nibs_768x16[(p * 2U) * 16U + j] = byte & 0x0FU;
            nibs_768x16[(p * 2U + 1U) * 16U + j] = byte >> 4;
          }
        }
        EmitW2Step16AllRows(step16, nibs_768x16, sc_768, w2_out);
      }
    }
  });

  int rc = err_code.load();
  if (rc != 0) SetErr("v3 slab decode error rc=" + std::to_string(rc));
  return rc;
}

// Shared zero-overhead per-task helpers for v5 W1/W2 (used by BOTH single-slab
// MT path and barrier-free slab-parallel / 3-stage pipeline path!).
inline uint32_t FastTakeBits(uint32_t bb, uint32_t nb) {
#if defined(__BMI2__)
  return _bzhi_u32(bb, nb);
#else
  return bb & ((1U << nb) - 1U);
#endif
}

inline void DecodeV5W1Group(size_t g, size_t n_alive, const uint32_t* w1_rst,
                            const uint16_t* w1_ocol, const uint32_t* w1_gb,
                            const uint16_t* w1_st, size_t w1_u16,
                            uint8_t w1_base, const uint8_t* w1_sc_coal,
                            const FastV5QuadLut* fl_w1, uint8_t* w1_out) {
  const size_t r0 = g * 64U;
  const size_t r1 = std::min(r0 + 64U, n_alive);
  const size_t gbase = w1_gb[g];
  alignas(64) uint8_t mant768[768];
  uint8_t sc24[24];
  for (size_t i = r0; i < r1; ++i) {
    const size_t l = i - r0;
    const uint32_t ps = w1_rst[i];
    uint32_t st0 = ps & 0xFFU;
    uint32_t st1 = (ps >> 8) & 0xFFU;
    uint32_t st2 = (ps >> 16) & 0xFFU;
    uint32_t st3 = (ps >> 24) & 0xFFU;
    uint64_t bb = 0;
    int32_t ba = 0;
    size_t pos = gbase + l;
    for (size_t b = 0; b < 24U; ++b) {
      const uint8_t sc = w1_sc_coal[(g * 24U + b) * 64U + l];
      sc24[b] = sc;
      const uint8_t eb = (sc > w1_base) ? 2U : 0U;
      uint8_t seen = 0U;
      uint8_t* dst_b = mant768 + b * 32U;
      for (size_t q = 0; q < 8U; ++q) {
        if (ba < 32) {
          uint16_t w0 = (pos < w1_u16) ? w1_st[pos] : 0U;
          pos += 64U;
          bb |= (static_cast<uint64_t>(w0)) << static_cast<uint32_t>(ba);
          ba += 16;
          if (ba < 32) {
            uint16_t w1 = (pos < w1_u16) ? w1_st[pos] : 0U;
            pos += 64U;
            bb |= (static_cast<uint64_t>(w1)) << static_cast<uint32_t>(ba);
            ba += 16;
          }
        }
        const uint32_t* fl = fl_w1->bkt[eb | seen];
        uint32_t bb32 = static_cast<uint32_t>(bb);
        uint32_t tot = 0U;
        uint32_t ge67_or = 0U;

        const uint32_t f0 = fl[st0];
        dst_b[q * 4U + 0] = static_cast<uint8_t>(f0 >> 24);
        ge67_or |= f0;
        const uint32_t nb0 = (f0 >> 8) & 15U;
        st0 = (f0 & 255U) + FastTakeBits(bb32, nb0);
        bb32 >>= nb0;
        tot += nb0;

        const uint32_t f1 = fl[st1];
        dst_b[q * 4U + 1] = static_cast<uint8_t>(f1 >> 24);
        ge67_or |= f1;
        const uint32_t nb1 = (f1 >> 8) & 15U;
        st1 = (f1 & 255U) + FastTakeBits(bb32, nb1);
        bb32 >>= nb1;
        tot += nb1;

        const uint32_t f2 = fl[st2];
        dst_b[q * 4U + 2] = static_cast<uint8_t>(f2 >> 24);
        ge67_or |= f2;
        const uint32_t nb2 = (f2 >> 8) & 15U;
        st2 = (f2 & 255U) + FastTakeBits(bb32, nb2);
        bb32 >>= nb2;
        tot += nb2;

        const uint32_t f3 = fl[st3];
        dst_b[q * 4U + 3] = static_cast<uint8_t>(f3 >> 24);
        ge67_or |= f3;
        const uint32_t nb3 = (f3 >> 8) & 15U;
        st3 = (f3 & 255U) + FastTakeBits(bb32, nb3);
        tot += nb3;

        bb >>= tot;
        ba -= static_cast<int32_t>(tot);
        if (ge67_or & (1U << 20)) seen = 1U;
      }
    }
    const uint32_t orig_r = w1_ocol[i];
    if (orig_r < 4096U) {
      EmitW1RowMantToEbs8(orig_r, mant768, sc24, w1_out);
    }
  }
}

inline int DecodeV5W2ZskipGroup(size_t grp, const uint8_t* slab_ptr,
                                const nc16_expert_slab_hdr_t& hdr,
                                const uint16_t* w2_st, size_t w2_u16,
                                uint8_t w2_base, const uint8_t* w2_scales,
                                const FastV5QuadLut* fl_w2, uint8_t* w2_out) {
  const uint32_t* grp64_off =
      reinterpret_cast<const uint32_t*>(slab_ptr + hdr.w2_col_off_off);
  const uint8_t* col_u16len = slab_ptr + hdr.w2_col_off_off + 256U;
  uint32_t wp_cur = grp64_off[grp];
  alignas(64) uint8_t mant_768x16[768 * 16];
  uint8_t sc_768[768];
  const uint32_t* row_lut[768];
  const uint32_t* fl0 = fl_w2->bkt[0];
  const uint32_t* fl2 = fl_w2->bkt[2];

  for (size_t s_loc = 0; s_loc < 4U; ++s_loc) {
    const size_t step16 = grp * 4U + s_loc;
    const size_t sb = step16 >> 1;
    if ((s_loc & 1U) == 0U) {
      for (size_t r = 0; r < 768U; ++r) {
        const uint8_t sc = w2_scales[r * 128U + sb];
        sc_768[r] = sc;
        row_lut[r] = (sc > w2_base) ? fl2 : fl0;
      }
    }
    std::memset(mant_768x16, 0, sizeof(mant_768x16));

    // Pre-collect live columns in this 16-col step so we can decode 2 columns
    // in lockstep (4 independent tANS chains -> 2x ILP on Zen 5!).
    uint32_t live_j[16];
    uint32_t live_wp[16];
    uint32_t live_end[16];
    uint32_t n_live = 0;
    for (size_t j = 0; j < 16U; ++j) {
      const uint32_t clen = col_u16len[step16 * 16U + j];
      if (clen == 0U) continue;
      const uint32_t end_wp = wp_cur + clen;
      if (end_wp > w2_u16) return -25;
      live_j[n_live] = static_cast<uint32_t>(j);
      live_wp[n_live] = wp_cur;
      live_end[n_live] = end_wp;
      n_live++;
      wp_cur = end_wp;
    }

    uint32_t li = 0;
    for (; li + 1U < n_live; li += 2U) {
      uint32_t wpA = live_wp[li], endA = live_end[li];
      uint32_t wpB = live_wp[li + 1U], endB = live_end[li + 1U];
      const uint16_t initA = w2_st[wpA++];
      const uint16_t initB = w2_st[wpB++];
      uint32_t st0A = initA & 0xFFU, st1A = (initA >> 8) & 0xFFU;
      uint32_t st0B = initB & 0xFFU, st1B = (initB >> 8) & 0xFFU;
      uint64_t bbA = 0, bbB = 0;
      int32_t baA = 0, baB = 0;
      uint8_t* dstA = mant_768x16 + live_j[li];
      uint8_t* dstB = mant_768x16 + live_j[li + 1U];

      for (int p = 0; p < 383; ++p) {
        const size_t r0 = static_cast<size_t>(p) * 2U;
        const uint32_t* l0 = row_lut[r0];
        const uint32_t* l1 = row_lut[r0 + 1U];

        const uint32_t f0A = l0[st0A];
        const uint32_t f1A = l1[st1A];
        const uint32_t f0B = l0[st0B];
        const uint32_t f1B = l1[st1B];

        dstA[r0 * 16U] = static_cast<uint8_t>(f0A >> 24);
        dstA[(r0 + 1U) * 16U] = static_cast<uint8_t>(f1A >> 24);
        dstB[r0 * 16U] = static_cast<uint8_t>(f0B >> 24);
        dstB[(r0 + 1U) * 16U] = static_cast<uint8_t>(f1B >> 24);

        if (baA < 16) {
          if (wpA + 1U < endA) {
            uint32_t w32 = 0;
            std::memcpy(&w32, w2_st + wpA, 4);
            bbA |= static_cast<uint64_t>(w32) << static_cast<uint32_t>(baA);
            wpA += 2U;
            baA += 32;
          } else if (wpA < endA) {
            bbA |= static_cast<uint64_t>(w2_st[wpA++]) << static_cast<uint32_t>(baA);
            baA += 16;
          }
        }
        if (baB < 16) {
          if (wpB + 1U < endB) {
            uint32_t w32 = 0;
            std::memcpy(&w32, w2_st + wpB, 4);
            bbB |= static_cast<uint64_t>(w32) << static_cast<uint32_t>(baB);
            wpB += 2U;
            baB += 32;
          } else if (wpB < endB) {
            bbB |= static_cast<uint64_t>(w2_st[wpB++]) << static_cast<uint32_t>(baB);
            baB += 16;
          }
        }

        const uint32_t nb0A = (f0A >> 8) & 15U;
        const uint32_t nb1A = (f1A >> 8) & 15U;
        uint32_t b32A = static_cast<uint32_t>(bbA);
        st0A = (f0A & 255U) + FastTakeBits(b32A, nb0A);
        b32A >>= nb0A;
        st1A = (f1A & 255U) + FastTakeBits(b32A, nb1A);
        bbA >>= (nb0A + nb1A);
        baA -= static_cast<int32_t>(nb0A + nb1A);

        const uint32_t nb0B = (f0B >> 8) & 15U;
        const uint32_t nb1B = (f1B >> 8) & 15U;
        uint32_t b32B = static_cast<uint32_t>(bbB);
        st0B = (f0B & 255U) + FastTakeBits(b32B, nb0B);
        b32B >>= nb0B;
        st1B = (f1B & 255U) + FastTakeBits(b32B, nb1B);
        bbB >>= (nb0B + nb1B);
        baB -= static_cast<int32_t>(nb0B + nb1B);
      }
      dstA[766U * 16U] = static_cast<uint8_t>(row_lut[766][st0A] >> 24);
      dstA[767U * 16U] = static_cast<uint8_t>(row_lut[767][st1A] >> 24);
      dstB[766U * 16U] = static_cast<uint8_t>(row_lut[766][st0B] >> 24);
      dstB[767U * 16U] = static_cast<uint8_t>(row_lut[767][st1B] >> 24);
    }
    for (; li < n_live; ++li) {
      uint32_t wp = live_wp[li], end_wp = live_end[li];
      const uint16_t init16 = w2_st[wp++];
      uint32_t st0 = init16 & 0xFFU, st1 = (init16 >> 8) & 0xFFU;
      uint64_t bb = 0;
      int32_t ba = 0;
      uint8_t* col_dst = mant_768x16 + live_j[li];
      for (int p = 0; p < 383; ++p) {
        const size_t r0 = static_cast<size_t>(p) * 2U;
        const uint32_t f0 = row_lut[r0][st0];
        const uint32_t f1 = row_lut[r0 + 1U][st1];
        col_dst[r0 * 16U] = static_cast<uint8_t>(f0 >> 24);
        col_dst[(r0 + 1U) * 16U] = static_cast<uint8_t>(f1 >> 24);
        if (ba < 16) {
          if (wp + 1U < end_wp) {
            uint32_t w32 = 0;
            std::memcpy(&w32, w2_st + wp, 4);
            bb |= static_cast<uint64_t>(w32) << static_cast<uint32_t>(ba);
            wp += 2U;
            ba += 32;
          } else if (wp < end_wp) {
            bb |= static_cast<uint64_t>(w2_st[wp++]) << static_cast<uint32_t>(ba);
            ba += 16;
          }
        }
        const uint32_t nb0 = (f0 >> 8) & 15U;
        const uint32_t nb1 = (f1 >> 8) & 15U;
        uint32_t b32 = static_cast<uint32_t>(bb);
        st0 = (f0 & 255U) + FastTakeBits(b32, nb0);
        b32 >>= nb0;
        st1 = (f1 & 255U) + FastTakeBits(b32, nb1);
        bb >>= (nb0 + nb1);
        ba -= static_cast<int32_t>(nb0 + nb1);
      }
      col_dst[766U * 16U] = static_cast<uint8_t>(row_lut[766][st0] >> 24);
      col_dst[767U * 16U] = static_cast<uint8_t>(row_lut[767][st1] >> 24);
    }
    EmitW2Step16MantAllRows(step16, mant_768x16, sc_768, w2_out);
  }
  return 0;
}

inline int DecodeV5W2RowMajorGroup(size_t g, size_t n_alive,
                                   const uint16_t* alive_idx,
                                   const uint8_t* slab_ptr,
                                   const nc16_expert_slab_hdr_t& hdr,
                                   const uint16_t* w2_st, size_t w2_u16,
                                   uint8_t w2_base, const uint8_t* w2_scales,
                                   const FastV5QuadLut* fl_w2, uint8_t* w2_out) {
  const uint32_t* w2_rst =
      reinterpret_cast<const uint32_t*>(slab_ptr + hdr.w2_col_off_off);
  const uint16_t* w2_orow =
      reinterpret_cast<const uint16_t*>(slab_ptr + hdr.w2_orig_row_off);
  const uint32_t* w2_gb =
      reinterpret_cast<const uint32_t*>(slab_ptr + hdr.w2_grp_base_off);
  const size_t pad_na = (n_alive + 3U) & ~3U;
  const size_t k4 = pad_na >> 2;
  const size_t gbase = w2_gb[g];
  alignas(64) uint8_t mant4096[4096];
  for (size_t l = 0; l < 64U; ++l) {
    const size_t sr = g * 64U + l;
    const uint32_t r = w2_orow[sr];
    if (r >= 768U) return -26;
    const uint32_t ps = w2_rst[sr];
    uint32_t st[4] = {ps & 0xFFU, (ps >> 8) & 0xFFU, (ps >> 16) & 0xFFU,
                      (ps >> 24) & 0xFFU};
    const uint8_t* rs = w2_scales + static_cast<size_t>(r) * 128U;
    std::memset(mant4096, 0, sizeof(mant4096));
    uint64_t bb = 0;
    int32_t ba = 0;
    size_t pos = gbase + l;
    uint8_t prev_sb = 255U;
    uint8_t prev_seen = 0U;
    for (size_t qi = 0; qi < k4; ++qi) {
      while (ba < 32) {
        uint16_t w = (pos < w2_u16) ? w2_st[pos] : 0U;
        pos += 64U;
        bb |= (static_cast<uint64_t>(w)) << static_cast<uint32_t>(ba);
        ba += 16;
      }
      uint8_t last_sb = prev_sb;
      uint8_t sb_q[4] = {255U, 255U, 255U, 255U};
      uint32_t f_q[4];
      for (int lane = 0; lane < 4; ++lane) {
        const size_t c = qi * 4U + static_cast<size_t>(lane);
        uint8_t bkt = 0U;
        if (c < n_alive) {
          const uint8_t sb = static_cast<uint8_t>(alive_idx[c] >> 5);
          sb_q[lane] = sb;
          last_sb = sb;
          const uint8_t eb = (rs[sb] > w2_base) ? 2U : 0U;
          const uint8_t sn = (sb == prev_sb) ? prev_seen : 0U;
          bkt = static_cast<uint8_t>(eb | sn);
        }
        const uint32_t f = fl_w2->bkt[bkt][st[lane]];
        f_q[lane] = f;
        if (c < n_alive) mant4096[alive_idx[c]] = static_cast<uint8_t>(f >> 24);
        const uint32_t nb = (f >> 8) & 15U;
        st[lane] = (f & 255U) + (static_cast<uint32_t>(bb) & ((f >> 12) & 255U));
        bb >>= nb;
        ba -= static_cast<int32_t>(nb);
      }
      uint8_t next_seen = (last_sb == prev_sb) ? prev_seen : 0U;
      for (int lane = 0; lane < 4; ++lane) {
        const size_t c = qi * 4U + static_cast<size_t>(lane);
        if (c < n_alive && sb_q[lane] == last_sb && (f_q[lane] & (1U << 20))) {
          next_seen = 1U;
        }
      }
      prev_sb = last_sb;
      prev_seen = next_seen;
    }
    EmitW2RowMantToEbs16(r, mant4096, rs, w2_out);
  }
  return 0;
}

// Barrier-free whole-slab single-thread v5 repacker (ZERO heap allocs, ZERO
// mutex/CV barriers, dead-row-only W1 zeroing, Fast-LUT + SSE4.1/AVX-512!).
int RepackV5SlabSingleThread(const RepackContext* ctx, const uint8_t* slab_ptr,
                             size_t slab_bytes,
                             const nc16_expert_slab_hdr_t& hdr, uint8_t* w1_out,
                             uint8_t* w2_out) {
  auto it_w1q = ctx->v5_fast_quad_luts.find(hdr.tbl_w1_nib);
  auto it_w2q = ctx->v5_fast_quad_luts.find(hdr.tbl_w2_nib);
  auto it_w1s0 = ctx->v5_sc_tables.find(hdr.tbl_w1_scale);
  auto it_w1s1 = ctx->v5_sc_tables.find(hdr.tbl_w1_scale_ctx1);
  auto it_w2s = ctx->v5_sc_tables.find(hdr.tbl_w2_scale);
  if (it_w1q == ctx->v5_fast_quad_luts.end() ||
      it_w2q == ctx->v5_fast_quad_luts.end() ||
      it_w1s0 == ctx->v5_sc_tables.end() || it_w2s == ctx->v5_sc_tables.end()) {
    return -20;
  }
  const FastV5QuadLut* fl_w1 = it_w1q->second.get();
  const FastV5QuadLut* fl_w2 = it_w2q->second.get();
  const tans_v5_table_t* sc_w1_0 = it_w1s0->second.get();
  const tans_v5_table_t* sc_w1_1 = (it_w1s1 != ctx->v5_sc_tables.end())
                                       ? it_w1s1->second.get()
                                       : sc_w1_0;
  const tans_v5_table_t* sc_w2 = it_w2s->second.get();

  const size_t n_alive = hdr.n_alive;
  const size_t n_grp = (n_alive + 63U) / 64U;
  if (n_grp > 64U) return -21;

  const uint8_t* w1sc_ptr = slab_ptr + hdr.w1_scales_off;
  const uint8_t* w2sc_ptr = slab_ptr + hdr.w2_scales_off;
  if (hdr.w1_scales_off + hdr.w1_scales_len > slab_bytes ||
      hdr.w2_scales_off + hdr.w2_scales_len > slab_bytes ||
      hdr.w1_scales_len < 64U || hdr.w2_scales_len < 64U) {
    return -21;
  }

  // Reusable thread-local scratch (zero malloc/free per slab!)
  thread_local uint8_t w1_sc_coal[64U * 24U * 64U];
  thread_local uint8_t w2_scales[768U * 128U];

  if (tans_v5_decode_scales_w64(
          sc_w1_0, sc_w1_1, n_grp * 24U, 24U, static_cast<uint8_t>(hdr.w1_base_e8m0),
          w1sc_ptr, reinterpret_cast<const uint16_t*>(w1sc_ptr + 64U),
          (hdr.w1_scales_len - 64U) / 2U, w1_sc_coal) != 0) {
    return -22;
  }
  if (tans_v5_decode_scales_w64(
          sc_w2, sc_w2, 1536U, 0U, 255U, w2sc_ptr,
          reinterpret_cast<const uint16_t*>(w2sc_ptr + 64U),
          (hdr.w2_scales_len - 64U) / 2U, w2_scales) != 0) {
    return -23;
  }

  const uint32_t* w1_rst =
      reinterpret_cast<const uint32_t*>(slab_ptr + hdr.w1_meta_off);
  const uint16_t* w1_ocol =
      reinterpret_cast<const uint16_t*>(slab_ptr + hdr.w1_orig_col_off);
  const uint32_t* w1_gb =
      reinterpret_cast<const uint32_t*>(slab_ptr + hdr.w1_grp_base_off);
  const uint16_t* w1_st =
      reinterpret_cast<const uint16_t*>(slab_ptr + hdr.w1_stream_off);
  const size_t w1_u16 = hdr.w1_stream_len / 2U;
  const uint8_t w1_base = static_cast<uint8_t>(hdr.w1_base_e8m0);

  // Dead-row-only zeroing for W1 (zeroes ~77 KiB instead of 3.54 MiB!)
  uint64_t written_bm[64] = {};
  for (size_t i = 0; i < n_alive; ++i) {
    const uint32_t r = w1_ocol[i];
    if (r < 4096U) written_bm[r >> 6] |= (1ULL << (r & 63U));
  }
  for (size_t wi = 0; wi < 64U; ++wi) {
    uint64_t dead = ~written_bm[wi];
    while (dead) {
      int bit = __builtin_ctzll(dead);
      ZeroW1DeadRow(static_cast<uint32_t>(wi * 64U + static_cast<size_t>(bit)),
                    w1_out);
      dead &= dead - 1ULL;
    }
  }

  for (size_t g = 0; g < n_grp; ++g) {
    DecodeV5W1Group(g, n_alive, w1_rst, w1_ocol, w1_gb, w1_st, w1_u16, w1_base,
                    w1_sc_coal, fl_w1, w1_out);
  }

  const bool is_w2_zskip = (hdr.flags & NC16_SLAB_FLAG_W2_V5_ZSKIP_1L) != 0;
  const bool is_w2_rm = (hdr.flags & NC16_SLAB_FLAG_W2_V5_ROWMAJOR) != 0;
  if (!is_w2_zskip && !is_w2_rm) return -24;

  const uint16_t* w2_st =
      reinterpret_cast<const uint16_t*>(slab_ptr + hdr.w2_stream_off);
  const size_t w2_u16 = hdr.w2_stream_len / 2U;
  const uint8_t w2_base = static_cast<uint8_t>(hdr.w2_base_e8m0);

  if (is_w2_zskip) {
    for (size_t grp = 0; grp < 64U; ++grp) {
      int rc = DecodeV5W2ZskipGroup(grp, slab_ptr, hdr, w2_st, w2_u16, w2_base,
                                    w2_scales, fl_w2, w2_out);
      if (rc != 0) return rc;
    }
  } else {
    uint16_t alive_idx[4096];
    size_t na_bm = 0;
    for (size_t wi = 0; wi < 64U; ++wi) {
      uint64_t bm = hdr.alive_bitmap[wi];
      while (bm) {
        int bit = __builtin_ctzll(bm);
        alive_idx[na_bm++] =
            static_cast<uint16_t>(wi * 64U + static_cast<size_t>(bit));
        bm &= bm - 1ULL;
      }
    }
    for (size_t g = 0; g < 12U; ++g) {
      int rc = DecodeV5W2RowMajorGroup(g, n_alive, alive_idx, slab_ptr, hdr,
                                       w2_st, w2_u16, w2_base, w2_scales, fl_w2,
                                       w2_out);
      if (rc != 0) return rc;
    }
  }
  return 0;
}

int RepackV5SlabMt(RepackContext* ctx, const uint8_t* slab_ptr, size_t slab_bytes,
                   const nc16_expert_slab_hdr_t& hdr,
                   uint8_t* w1_out, uint8_t* w2_out) {
  auto it_w1q = ctx->v5_fast_quad_luts.find(hdr.tbl_w1_nib);
  auto it_w2q = ctx->v5_fast_quad_luts.find(hdr.tbl_w2_nib);
  auto it_w1s0 = ctx->v5_sc_tables.find(hdr.tbl_w1_scale);
  auto it_w1s1 = ctx->v5_sc_tables.find(hdr.tbl_w1_scale_ctx1);
  auto it_w2s = ctx->v5_sc_tables.find(hdr.tbl_w2_scale);
  if (it_w1q == ctx->v5_fast_quad_luts.end() ||
      it_w2q == ctx->v5_fast_quad_luts.end() ||
      it_w1s0 == ctx->v5_sc_tables.end() || it_w2s == ctx->v5_sc_tables.end()) {
    SetErr("missing v5 tANS tables for slab");
    return -20;
  }
  const FastV5QuadLut* fl_w1 = it_w1q->second.get();
  const FastV5QuadLut* fl_w2 = it_w2q->second.get();
  const tans_v5_table_t* sc_w1_0 = it_w1s0->second.get();
  const tans_v5_table_t* sc_w1_1 = (it_w1s1 != ctx->v5_sc_tables.end()) ? it_w1s1->second.get() : sc_w1_0;
  const tans_v5_table_t* sc_w2 = it_w2s->second.get();

  const size_t n_alive = hdr.n_alive;
  const size_t n_grp = (n_alive + 63U) / 64U;
  if (n_grp > 64U) {
    SetErr("invalid v5 n_grp");
    return -21;
  }

  std::vector<uint8_t> w1_sc_coal(n_grp * 24U * 64U);
  std::vector<uint8_t> w2_scales(768U * 128U);

  const uint8_t* w1sc_ptr = slab_ptr + hdr.w1_scales_off;
  const uint8_t* w2sc_ptr = slab_ptr + hdr.w2_scales_off;
  if (hdr.w1_scales_off + hdr.w1_scales_len > slab_bytes ||
      hdr.w2_scales_off + hdr.w2_scales_len > slab_bytes ||
      hdr.w1_scales_len < 64U || hdr.w2_scales_len < 64U) {
    SetErr("v5 slab scales truncated");
    return -21;
  }

  const uint16_t* w1_ocol = reinterpret_cast<const uint16_t*>(slab_ptr + hdr.w1_orig_col_off);
  std::atomic<int> sc_err{0};
  // 3 tasks in parallel: decode w1_scales, decode w2_scales, dead-row-only zeroing!
  ctx->pool->ParallelFor(3U, [&](size_t t) {
    if (t == 0) {
      int rc = tans_v5_decode_scales_w64(
          sc_w1_0, sc_w1_1, n_grp * 24U, 24U, static_cast<uint8_t>(hdr.w1_base_e8m0),
          w1sc_ptr, reinterpret_cast<const uint16_t*>(w1sc_ptr + 64U),
          (hdr.w1_scales_len - 64U) / 2U, w1_sc_coal.data());
      if (rc != 0) sc_err.store(-22);
    } else if (t == 1) {
      int rc = tans_v5_decode_scales_w64(
          sc_w2, sc_w2, 1536U, 0U, 255U, w2sc_ptr,
          reinterpret_cast<const uint16_t*>(w2sc_ptr + 64U),
          (hdr.w2_scales_len - 64U) / 2U, w2_scales.data());
      if (rc != 0) sc_err.store(-23);
    } else {
      uint64_t written_bm[64] = {};
      for (size_t i = 0; i < n_alive; ++i) {
        const uint32_t r = w1_ocol[i];
        if (r < 4096U) written_bm[r >> 6] |= (1ULL << (r & 63U));
      }
      for (size_t wi = 0; wi < 64U; ++wi) {
        uint64_t dead = ~written_bm[wi];
        while (dead) {
          int bit = __builtin_ctzll(dead);
          ZeroW1DeadRow(static_cast<uint32_t>(wi * 64U + static_cast<size_t>(bit)), w1_out);
          dead &= dead - 1ULL;
        }
      }
    }
  });
  if (sc_err.load() != 0) {
    SetErr("v5 scale decode failed rc=" + std::to_string(sc_err.load()));
    return sc_err.load();
  }

  uint16_t alive_idx[4096];
  size_t na_bm = 0;
  for (size_t wi = 0; wi < 64U; ++wi) {
    uint64_t bm = hdr.alive_bitmap[wi];
    while (bm) {
      int bit = __builtin_ctzll(bm);
      alive_idx[na_bm++] = static_cast<uint16_t>(wi * 64U + static_cast<size_t>(bit));
      bm &= bm - 1ULL;
    }
  }

  const uint32_t* w1_rst = reinterpret_cast<const uint32_t*>(slab_ptr + hdr.w1_meta_off);
  const uint32_t* w1_gb = reinterpret_cast<const uint32_t*>(slab_ptr + hdr.w1_grp_base_off);
  const uint16_t* w1_st = reinterpret_cast<const uint16_t*>(slab_ptr + hdr.w1_stream_off);
  const size_t w1_u16 = hdr.w1_stream_len / 2U;
  const uint8_t w1_base = static_cast<uint8_t>(hdr.w1_base_e8m0);

  const bool is_w2_zskip = (hdr.flags & NC16_SLAB_FLAG_W2_V5_ZSKIP_1L) != 0;
  const bool is_w2_rm = (hdr.flags & NC16_SLAB_FLAG_W2_V5_ROWMAJOR) != 0;
  if (!is_w2_zskip && !is_w2_rm) {
    SetErr("unknown v5 w2 slab flag 0x" + std::to_string(hdr.flags));
    return -24;
  }

  const uint16_t* w2_st = reinterpret_cast<const uint16_t*>(slab_ptr + hdr.w2_stream_off);
  const size_t w2_u16 = hdr.w2_stream_len / 2U;
  const uint8_t w2_base = static_cast<uint8_t>(hdr.w2_base_e8m0);

  const size_t w2_tasks = is_w2_zskip ? 64U : 12U;
  std::atomic<int> err_code{0};

  ctx->pool->ParallelFor(n_grp + w2_tasks, [&](size_t tid) {
    if (err_code.load(std::memory_order_relaxed) != 0) return;
    if (tid < n_grp) {
      DecodeV5W1Group(tid, n_alive, w1_rst, w1_ocol, w1_gb, w1_st, w1_u16,
                      w1_base, w1_sc_coal.data(), fl_w1, w1_out);
    } else if (is_w2_zskip) {
      int rc = DecodeV5W2ZskipGroup(tid - n_grp, slab_ptr, hdr, w2_st, w2_u16,
                                    w2_base, w2_scales.data(), fl_w2, w2_out);
      if (rc != 0) err_code.store(rc);
    } else {
      int rc = DecodeV5W2RowMajorGroup(tid - n_grp, n_alive, alive_idx, slab_ptr,
                                       hdr, w2_st, w2_u16, w2_base,
                                       w2_scales.data(), fl_w2, w2_out);
      if (rc != 0) err_code.store(rc);
    }
  });

  int rc = err_code.load();
  if (rc != 0) SetErr("v5 slab decode error rc=" + std::to_string(rc));
  return rc;
}

// Parallel decode of a dense tensor (v5 BF16_SHIFT_K2, v3 BF16_TANS_W64, or RAW BF16) -> uint16_t[N, K].
int DecodeDenseTensorMt(RepackContext* ctx, const nc16_tensor_desc_t& td,
                        uint16_t* dst_bf16) {
  const uint32_t N = td.shape[0];
  const uint32_t K = (td.ndim >= 2) ? td.shape[1] : 1U;
  const uint64_t total_packed =
      (td.codec == NC16_CODEC_RAW)
          ? static_cast<uint64_t>(td.stream0_bytes)
          : (nc16_tensor_stream2_off(&td) + static_cast<uint64_t>(td.stream2_bytes));

  // Read packed tensor via UringWeightProvider (O_DIRECT aligned internally!)
  std::vector<uint8_t> raw(total_packed);
  if (ctx->uring->ReadAlignedToBuffer(td.file_offset, total_packed, raw.data()) != 0) {
    SetErr(std::string("ReadAlignedToBuffer failed for dense tensor ") + td.name);
    return -30;
  }

  if (td.codec == NC16_CODEC_RAW) {
    std::memcpy(dst_bf16, raw.data(), std::min<size_t>(total_packed, static_cast<size_t>(N) * K * 2U));
    return 0;
  }

  if (td.codec == NC16_CODEC_BF16_SHIFT_K2) {
    auto it = ctx->v5_bf16_tables.find(td.table_id);
    if (it == ctx->v5_bf16_tables.end()) {
      SetErr("missing v5 BF16_SHIFT_K2 table " + std::to_string(td.table_id));
      return -31;
    }
    const tans_bf16_v5_table_t* tbl = it->second.get();
    const int shift_mode = static_cast<int>(td.flags & NC16_BFK2_SHIFT_MASK);
    const size_t n_grp = (N + 63U) / 64U;
    const size_t k16 = K >> 4;
    const size_t meta2_len = static_cast<size_t>(N) * 8U;
    const size_t gb_off = static_cast<size_t>(nc16_align_up(meta2_len, NC16_STREAM_ALIGN));
    const size_t sh_off = static_cast<size_t>(nc16_align_up(gb_off + n_grp * 4U, NC16_STREAM_ALIGN));
    const size_t s2_off = static_cast<size_t>(nc16_tensor_stream2_off(&td));

    const uint32_t* row_meta2 = reinterpret_cast<const uint32_t*>(raw.data());
    const uint32_t* grp_base = reinterpret_cast<const uint32_t*>(raw.data() + gb_off);
    const uint8_t* base_sorted = raw.data() + sh_off;
    const uint32_t* stream = reinterpret_cast<const uint32_t*>(raw.data() + td.stream1_off);
    const size_t stream_words = td.stream1_bytes / 4U;
    const uint32_t* sm6 = reinterpret_cast<const uint32_t*>(raw.data() + s2_off);

    std::atomic<int> err{0};
    ctx->pool->ParallelFor(n_grp, [&](size_t g) {
      if (err.load(std::memory_order_relaxed) != 0) return;
      const size_t r0 = g * 64U;
      const size_t r1 = std::min(r0 + 64U, static_cast<size_t>(N));
      const size_t gbase = grp_base[g];
      for (size_t i = r0; i < r1; ++i) {
        const size_t l = i - r0;
        const uint32_t m0 = row_meta2[i * 2U + 0];
        const uint32_t m1 = row_meta2[i * 2U + 1];
        uint32_t st[4] = {
            m0 & 0x3FFU, (m0 >> 10) & 0x3FFU, (m0 >> 20) & 0x3FFU, m1 & 0x3FFU};
        const uint32_t orig_r = (m1 >> 10) & 0x3FFFFFU;
        if (orig_r >= N) { err.store(-32); return; }
        const uint8_t rb = (shift_mode == NC16_BFK2_SHIFT_CONST)
                               ? base_sorted[0]
                               : ((shift_mode == NC16_BFK2_SHIFT_ROW) ? base_sorted[i] : 0U);
        uint16_t* out_row = dst_bf16 + static_cast<size_t>(orig_r) * K;
        size_t pos = gbase + l;
        uint64_t bb = 0;
        int32_t ba = 0;

        for (size_t j = 0; j < k16; ++j) {
          const size_t base_sm = (g * k16 + j) * 3U * 64U + l;
          const uint32_t p0 = sm6[base_sm + 0U];
          const uint32_t p1 = sm6[base_sm + 64U];
          const uint32_t p2 = sm6[base_sm + 128U];
          const uint32_t qv[4] = {
              p0 & 0xFFFFFFU,
              (p0 >> 24) | ((p1 & 0xFFFFU) << 8),
              (p1 >> 16) | ((p2 & 0xFFU) << 16),
              p2 >> 8,
          };
          for (int q = 0; q < 4; ++q) {
            uint32_t e[4] = {tbl->lut[st[0]], tbl->lut[st[1]], tbl->lut[st[2]], tbl->lut[st[3]]};
            uint8_t de[4], m2[4];
            for (int lane = 0; lane < 4; ++lane) {
              if (e[lane] & 0x80000000U) {
                if (ba < 10) {
                  uint32_t w = (pos < stream_words) ? stream[pos] : 0U;
                  pos += 64U;
                  bb |= (static_cast<uint64_t>(w)) << static_cast<uint32_t>(ba);
                  ba += 32;
                }
                uint32_t raw10 = static_cast<uint32_t>(bb) & 0x3FFU;
                bb >>= 10; ba -= 10;
                de[lane] = static_cast<uint8_t>(raw10 >> 2);
                m2[lane] = static_cast<uint8_t>(raw10 & 3U);
              } else {
                uint32_t sym = (e[lane] >> 24) & 0x3FU;
                de[lane] = static_cast<uint8_t>(static_cast<int>(sym >> 2) + NC16_V5_BFK2_DMIN);
                m2[lane] = static_cast<uint8_t>(sym & 3U);
              }
            }
            for (int lane = 0; lane < 4; ++lane) {
              if (ba < 16) {
                uint32_t w = (pos < stream_words) ? stream[pos] : 0U;
                pos += 64U;
                bb |= (static_cast<uint64_t>(w)) << static_cast<uint32_t>(ba);
                ba += 32;
              }
              uint32_t nb = (e[lane] >> 10) & 15U;
              uint32_t mk = (e[lane] >> 14) & 0x1FFU;
              st[lane] = (e[lane] & 0x3FFU) + (static_cast<uint32_t>(bb) & mk);
              bb >>= nb; ba -= static_cast<int32_t>(nb);

              size_t c = (j << 4) + static_cast<size_t>(q) * 4U + static_cast<size_t>(lane);
              uint8_t b = (shift_mode == NC16_BFK2_SHIFT_COL) ? base_sorted[c] : rb;
              uint8_t exp = static_cast<uint8_t>(de[lane] + b);
              uint32_t a = (qv[q] >> (lane * 6)) & 0x3FU;
              uint16_t sign = static_cast<uint16_t>((a & 0x20U) << 10);
              uint16_t mant5 = static_cast<uint16_t>(a & 0x1FU);
              out_row[c] = static_cast<uint16_t>(
                  sign | (static_cast<uint16_t>(exp) << 7) | (static_cast<uint16_t>(m2[lane]) << 5) | mant5);
            }
          }
        }
      }
    });
    return err.load();
  }

  if (td.codec == NC16_CODEC_BF16_TANS_W64) {
    auto it = ctx->v3_tables.find(td.table_id);
    if (it == ctx->v3_tables.end()) {
      SetErr("missing v3 BF16 table " + std::to_string(td.table_id));
      return -33;
    }
    const tans_table_t* tbl = it->second.get();
    const int32_t* row_meta = reinterpret_cast<const int32_t*>(raw.data());
    const uint32_t* stream = reinterpret_cast<const uint32_t*>(raw.data() + td.stream1_off);
    const size_t stream_words = td.stream1_bytes / 4U;
    const uint8_t* sm = raw.data() + nc16_tensor_stream2_off(&td);
    const size_t n_grp = (N + 63U) / 64U;
    const size_t k16 = K >> 4;
    const uint32_t* lut = tbl->lut_bf16;
    const uint8_t* sym_at = tbl->sym_at;

    std::atomic<int> err{0};
    ctx->pool->ParallelFor(n_grp, [&](size_t g) {
      if (err.load(std::memory_order_relaxed) != 0) return;
      const size_t r0 = g * 64U;
      const size_t r1 = std::min(r0 + 64U, static_cast<size_t>(N));
      for (size_t r = r0; r < r1; ++r) {
        const size_t l = r - r0;
        const uint32_t p01 = static_cast<uint32_t>(row_meta[r * 3U + 0]);
        const uint32_t p23 = static_cast<uint32_t>(row_meta[r * 3U + 1]);
        size_t pos = static_cast<size_t>(static_cast<uint32_t>(row_meta[r * 3U + 2]));
        uint32_t s0 = p01 & 1023U, s1 = (p01 >> 16) & 1023U;
        uint32_t s2 = p23 & 1023U, s3 = (p23 >> 16) & 1023U;
        uint64_t bb = 0;
        int32_t ba = 0;
        uint16_t* out_row = dst_bf16 + r * K;
        for (size_t j = 0; j < k16; ++j) {
          const uint8_t* sm16 = sm + ((g * k16 + j) * 64U + l) * 16U;
          for (size_t q = 0; q < 4U; ++q) {
            if (ba < 32) {
              if (pos >= stream_words) { err.store(-34); return; }
              bb |= (static_cast<uint64_t>(stream[pos])) << static_cast<uint32_t>(ba);
              ba += 32;
              pos += 64U;
            }
            uint32_t bb32 = static_cast<uint32_t>(bb);
            uint32_t tot = 0;
            uint32_t stc[4] = {s0, s1, s2, s3};
            uint32_t stn[4];
            for (int lane = 0; lane < 4; ++lane) {
              uint32_t s = stc[lane];
              uint8_t exp = sym_at[s];
              uint8_t sm_b = sm16[q * 4U + static_cast<size_t>(lane)];
              out_row[j * 16U + q * 4U + static_cast<size_t>(lane)] =
                  static_cast<uint16_t>((static_cast<uint16_t>(sm_b & 0x80U) << 8) |
                                        (static_cast<uint16_t>(exp) << 7) |
                                        static_cast<uint16_t>(sm_b & 0x7FU));
              uint32_t e = lut[s];
              uint32_t nb = (e >> 10) & 15U;
              uint32_t mk = (e >> 14) & 255U;
              stn[lane] = (e & 1023U) + (bb32 & mk);
              bb32 >>= nb; tot += nb;
            }
            s0 = stn[0]; s1 = stn[1]; s2 = stn[2]; s3 = stn[3];
            bb >>= tot; ba -= static_cast<int32_t>(tot);
          }
        }
      }
    });
    return err.load();
  }

  SetErr("unsupported dense codec " + std::to_string(td.codec));
  return -35;
}

}  // namespace

extern "C" {

const char* nc16_repack_last_error(void) { return g_repack_err.c_str(); }

void* nc16_repack_create_pool(int n_threads) {
  g_repack_err.clear();
  auto ctx = std::make_unique<RepackContext>();
  ctx->pool = std::make_unique<WorkerPool>(n_threads);
  return ctx.release();
}

void* nc16_repack_open(const char* nc16_path, int n_threads, int use_o_direct) {
  g_repack_err.clear();
  if (!nc16_path || !nc16_path[0]) {
    SetErr("nc16_repack_open: empty path");
    return nullptr;
  }
  auto ctx = std::make_unique<RepackContext>();
  ctx->pool = std::make_unique<WorkerPool>(n_threads);
  ctx->uring = std::make_unique<nc16::UringWeightProvider>();

  nc16::UringProviderConfig ucfg{};
  ucfg.queue_depth = 32;
  ucfg.use_o_direct = (use_o_direct != 0);
  ucfg.register_fixed_buffers = false;
  ucfg.ring_slots = 1;
  ucfg.ring_slot_bytes = 4096;
  if (ctx->uring->Open(nc16_path, ucfg) != 0) {
    if (ucfg.use_o_direct) {
      ucfg.use_o_direct = false;
      if (ctx->uring->Open(nc16_path, ucfg) != 0) {
        SetErr(std::string("UringWeightProvider::Open failed: ") + nc16_path);
        return nullptr;
      }
    } else {
      SetErr(std::string("UringWeightProvider::Open failed: ") + nc16_path);
      return nullptr;
    }
  }
  ctx->use_o_direct = ucfg.use_o_direct;
  ctx->nc16_path = nc16_path;

  // Read 4096-byte global header.
  if (ctx->uring->ReadAlignedToBuffer(0, sizeof(ctx->hdr), &ctx->hdr) != 0) {
    SetErr("failed to read 4096-byte .nc16 global header");
    return nullptr;
  }
  if (std::memcmp(ctx->hdr.magic, NC16_MAGIC_BYTES, 8) != 0) {
    SetErr("bad .nc16 magic");
    return nullptr;
  }

  // Read and pre-build all tANS tables ONCE!
  if (ctx->hdr.tans_tables_bytes > 0 && ctx->hdr.tans_tables_count > 0) {
    std::vector<uint8_t> tblob(ctx->hdr.tans_tables_bytes);
    if (ctx->uring->ReadAlignedToBuffer(ctx->hdr.tans_tables_offset,
                                        ctx->hdr.tans_tables_bytes,
                                        tblob.data()) != 0) {
      SetErr("failed reading tANS tables section");
      return nullptr;
    }
    size_t pos = 0;
    const size_t th_sz = sizeof(nc16_tans_table_hdr_t);
    for (uint32_t i = 0; i < ctx->hdr.tans_tables_count; ++i) {
      if (pos + th_sz > tblob.size()) break;
      nc16_tans_table_hdr_t th{};
      std::memcpy(&th, tblob.data() + pos, th_sz);
      if (th.flags & (NC16_TANS_FLAG_MXFP4_NIB | NC16_TANS_FLAG_BF16_EXP)) {
        auto t = std::make_unique<tans_table_t>();
        if (tans_build_table(t.get(), th.norm_freq, th.alphabet_size, th.table_log) != 0) {
          SetErr("tans_build_table failed for id " + std::to_string(th.table_id));
          return nullptr;
        }
        ctx->v3_tables[th.table_id] = std::move(t);
      } else if (th.flags & NC16_TANS_FLAG_MXFP4_QUAD8) {
        auto qt = std::make_unique<tans_v5_quad_table_t>();
        if (tans_v5_build_quad_from_norm(qt.get(), th.norm_freq) != 0) {
          SetErr("tans_v5_build_quad_from_norm failed for id " + std::to_string(th.table_id));
          return nullptr;
        }
        auto fl = std::make_unique<FastV5QuadLut>();
        BuildFastV5QuadLut(qt.get(), fl.get());
        ctx->v5_quad_tables[th.table_id] = std::move(qt);
        ctx->v5_fast_quad_luts[th.table_id] = std::move(fl);
      } else if (th.flags & NC16_TANS_FLAG_E8M0_SC8) {
        auto st = std::make_unique<tans_v5_table_t>();
        if (tans_v5_build_table_from_norm(st.get(), th.norm_freq, th.alphabet_size, 0U) != 0) {
          SetErr("tans_v5_build_table_from_norm failed for id " + std::to_string(th.table_id));
          return nullptr;
        }
        ctx->v5_sc_tables[th.table_id] = std::move(st);
      } else if (th.flags & NC16_TANS_FLAG_BF16_SHIFT_K2) {
        auto bt = std::make_unique<tans_bf16_v5_table_t>();
        if (tans_bf16_v5_build_from_norm(bt.get(), th.norm_freq) != 0) {
          SetErr("tans_bf16_v5_build_from_norm failed for id " + std::to_string(th.table_id));
          return nullptr;
        }
        ctx->v5_bf16_tables[th.table_id] = std::move(bt);
      }
      pos += static_cast<size_t>(nc16_align_up(th_sz + th.dtable_bytes, NC16_STREAM_ALIGN));
    }
  }

  // Read expert TOC.
  if (ctx->hdr.expert_toc_count > 0) {
    ctx->expert_toc.resize(ctx->hdr.expert_toc_count);
    const size_t eb = ctx->expert_toc.size() * sizeof(nc16_expert_desc_t);
    if (ctx->uring->ReadAlignedToBuffer(ctx->hdr.expert_toc_offset, eb, ctx->expert_toc.data()) != 0) {
      SetErr("failed reading expert TOC");
      return nullptr;
    }
    ctx->expert_map.reserve(ctx->expert_toc.size() * 2U);
    for (size_t i = 0; i < ctx->expert_toc.size(); ++i) {
      const uint64_t key = (static_cast<uint64_t>(ctx->expert_toc[i].moe_idx) << 16) |
                           static_cast<uint64_t>(ctx->expert_toc[i].expert_idx);
      ctx->expert_map[key] = i;
    }
  }

  // Read dense TOC.
  if (ctx->hdr.dense_toc_count > 0) {
    ctx->dense_toc.resize(ctx->hdr.dense_toc_count);
    const size_t db = ctx->dense_toc.size() * sizeof(nc16_tensor_desc_t);
    if (ctx->uring->ReadAlignedToBuffer(ctx->hdr.dense_toc_offset, db, ctx->dense_toc.data()) != 0) {
      SetErr("failed reading dense TOC");
      return nullptr;
    }
    ctx->dense_map.reserve(ctx->dense_toc.size() * 2U);
    for (size_t i = 0; i < ctx->dense_toc.size(); ++i) {
      ctx->dense_map[std::string(ctx->dense_toc[i].name)] = i;
    }
  }

  ctx->has_archive = true;
  return ctx.release();
}

void nc16_repack_close(void* handle) {
  if (!handle) return;
  auto* ctx = static_cast<RepackContext*>(handle);
  if (ctx->uring) ctx->uring->Close();
  delete ctx;
}

uint32_t nc16_repack_archive_version(void* handle) {
  if (!handle) return 0;
  return static_cast<RepackContext*>(handle)->hdr.version;
}

int nc16_repack_num_threads(void* handle) {
  if (!handle) return 0;
  return static_cast<RepackContext*>(handle)->pool->NumThreads();
}

uint32_t nc16_repack_expert_count(void* handle) {
  if (!handle) return 0;
  return static_cast<uint32_t>(static_cast<RepackContext*>(handle)->expert_toc.size());
}

uint32_t nc16_repack_dense_count(void* handle) {
  if (!handle) return 0;
  return static_cast<uint32_t>(static_cast<RepackContext*>(handle)->dense_toc.size());
}

int nc16_repack_slab_mt(void* handle, const uint8_t* slab_ptr, size_t slab_bytes,
                        uint8_t* w1_ebs8_out, uint8_t* w2_ebs16_out) {
  if (!handle || !slab_ptr || slab_bytes < sizeof(nc16_expert_slab_hdr_t) ||
      !w1_ebs8_out || !w2_ebs16_out) {
    SetErr("nc16_repack_slab_mt: invalid args");
    return -1;
  }
  auto* ctx = static_cast<RepackContext*>(handle);
  nc16_expert_slab_hdr_t hdr{};
  std::memcpy(&hdr, slab_ptr, sizeof(hdr));
  if (hdr.magic != NC16_SLAB_MAGIC) {
    SetErr("bad expert slab magic");
    return -2;
  }
  if (hdr.flags & NC16_SLAB_FLAG_W1_V5_QUAD8) {
    return RepackV5SlabMt(ctx, slab_ptr, slab_bytes, hdr, w1_ebs8_out, w2_ebs16_out);
  }
  return RepackV3SlabMt(ctx, slab_ptr, slab_bytes, hdr, w1_ebs8_out, w2_ebs16_out);
}

int nc16_repack_slabs_batch_mt(void* handle, size_t n_slabs,
                               const uint8_t* const* slab_ptrs,
                               const size_t* slab_bytes_arr,
                               uint8_t* const* w1_ebs8_outs,
                               uint8_t* const* w2_ebs16_outs) {
  if (!handle || !slab_ptrs || !slab_bytes_arr || !w1_ebs8_outs || !w2_ebs16_outs) {
    SetErr("nc16_repack_slabs_batch_mt: invalid args");
    return -1;
  }
  auto* ctx = static_cast<RepackContext*>(handle);
  if (n_slabs >= 2U && ctx->hdr.version >= NC16_VERSION_V5) {
    // Barrier-free slab-parallel dispatch across all worker threads!
    std::atomic<int> err{0};
    ctx->pool->ParallelFor(n_slabs, [&](size_t i) {
      if (err.load(std::memory_order_relaxed) != 0) return;
      const uint8_t* sp = slab_ptrs[i];
      const size_t sb = slab_bytes_arr[i];
      if (!sp || sb < sizeof(nc16_expert_slab_hdr_t) ||
          !w1_ebs8_outs[i] || !w2_ebs16_outs[i]) {
        err.store(-1);
        return;
      }
      nc16_expert_slab_hdr_t hdr{};
      std::memcpy(&hdr, sp, sizeof(hdr));
      if (hdr.magic != NC16_SLAB_MAGIC) {
        err.store(-2);
        return;
      }
      int rc = (hdr.flags & NC16_SLAB_FLAG_W1_V5_QUAD8)
                   ? RepackV5SlabSingleThread(ctx, sp, sb, hdr,
                                              w1_ebs8_outs[i], w2_ebs16_outs[i])
                   : -3;
      if (rc != 0) err.store(rc);
    });
    if (err.load() == -3) {
      // Fallback for mixed/v3 slabs
      for (size_t i = 0; i < n_slabs; ++i) {
        int rc = nc16_repack_slab_mt(handle, slab_ptrs[i], slab_bytes_arr[i],
                                     w1_ebs8_outs[i], w2_ebs16_outs[i]);
        if (rc != 0) return rc;
      }
      return 0;
    }
    return err.load();
  }
  for (size_t i = 0; i < n_slabs; ++i) {
    int rc = nc16_repack_slab_mt(handle, slab_ptrs[i], slab_bytes_arr[i],
                                 w1_ebs8_outs[i], w2_ebs16_outs[i]);
    if (rc != 0) return rc;
  }
  return 0;
}

int nc16_repack_read_slabs_odirect_mt(void* handle, uint32_t moe_layer,
                                      size_t n_experts,
                                      const uint32_t* expert_ids,
                                      uint8_t* const* w1_ebs8_outs,
                                      uint8_t* const* w2_ebs16_outs,
                                      uint64_t* out_io_ns,
                                      uint64_t* out_repack_ns,
                                      uint64_t* out_bytes_read) {
  if (!handle || !expert_ids || !w1_ebs8_outs || !w2_ebs16_outs) {
    SetErr("nc16_repack_read_slabs_odirect_mt: invalid args");
    return -1;
  }
  auto* ctx = static_cast<RepackContext*>(handle);
  if (!ctx->has_archive || !ctx->uring) {
    SetErr("context has no opened archive");
    return -2;
  }
  if (n_experts == 0) {
    if (out_io_ns) *out_io_ns = 0;
    if (out_repack_ns) *out_repack_ns = 0;
    if (out_bytes_read) *out_bytes_read = 0;
    return 0;
  }

  struct Item {
    size_t orig_idx;
    uint64_t file_offset;
    size_t slab_bytes;
    size_t buf_offset;
  };
  std::vector<Item> items;
  items.reserve(n_experts);
  size_t total_aligned = 0;
  for (size_t i = 0; i < n_experts; ++i) {
    const uint64_t key = (static_cast<uint64_t>(moe_layer) << 16) |
                         static_cast<uint64_t>(expert_ids[i]);
    auto it = ctx->expert_map.find(key);
    if (it == ctx->expert_map.end()) {
      SetErr("expert not found in TOC");
      return -3;
    }
    const auto& ed = ctx->expert_toc[it->second];
    items.push_back({i, ed.file_offset, ed.slab_bytes, 0});
  }
  // Sort by ascending file offset for optimal sequential NVMe QD=16 throughput!
  std::sort(items.begin(), items.end(),
            [](const Item& a, const Item& b) { return a.file_offset < b.file_offset; });
  for (auto& it : items) {
    it.buf_offset = total_aligned;
    total_aligned += static_cast<size_t>(nc16_align_up(it.slab_bytes, NC16_PAGE_ALIGN));
  }

  void* staging_raw = nullptr;
  if (posix_memalign(&staging_raw, NC16_PAGE_ALIGN, total_aligned) != 0 || !staging_raw) {
    SetErr("posix_memalign failed for O_DIRECT staging");
    return -4;
  }
  struct FreeGuard {
    void* p;
    ~FreeGuard() { std::free(p); }
  } guard{staging_raw};
  uint8_t* staging = static_cast<uint8_t*>(staging_raw);

  // Batched O_DIRECT io_uring read (QD=16/32)
  std::vector<nc16::SlabReadRequest> reqs;
  reqs.reserve(items.size());
  for (const auto& it : items) {
    nc16::SlabReadRequest r{};
    r.file_offset = it.file_offset;
    r.length = nc16_align_up(it.slab_bytes, NC16_PAGE_ALIGN);
    r.dst = staging + it.buf_offset;
    r.buf_index = -1;
    r.user_tag = it.orig_idx;
    r.is_prefetch = false;
    reqs.push_back(r);
  }
  const uint64_t t_io0 = NowNs();
  int io_rc = ctx->uring->ReadBatchCoalescedBlocking(
      reqs, 8ULL * 1024ULL * 1024ULL, nullptr, nullptr);
  const uint64_t io_ns = NowNs() - t_io0;
  if (io_rc != 0) {
    SetErr("UringWeightProvider::ReadBatchBlocking failed rc=" + std::to_string(io_rc));
    return -5;
  }

  const uint64_t t_rp0 = NowNs();
  if (items.size() >= 2U && ctx->hdr.version >= NC16_VERSION_V5) {
    std::atomic<int> err{0};
    ctx->pool->ParallelFor(items.size(), [&](size_t idx) {
      if (err.load(std::memory_order_relaxed) != 0) return;
      const auto& it = items[idx];
      nc16_expert_slab_hdr_t hdr{};
      std::memcpy(&hdr, staging + it.buf_offset, sizeof(hdr));
      if (hdr.magic != NC16_SLAB_MAGIC) { err.store(-2); return; }
      int rc = RepackV5SlabSingleThread(ctx, staging + it.buf_offset,
                                        it.slab_bytes, hdr,
                                        w1_ebs8_outs[it.orig_idx],
                                        w2_ebs16_outs[it.orig_idx]);
      if (rc != 0) err.store(rc);
    });
    if (err.load() != 0) {
      SetErr("v5 batch slab repack failed rc=" + std::to_string(err.load()));
      return err.load();
    }
  } else {
    for (const auto& it : items) {
      int rc = nc16_repack_slab_mt(handle, staging + it.buf_offset, it.slab_bytes,
                                   w1_ebs8_outs[it.orig_idx], w2_ebs16_outs[it.orig_idx]);
      if (rc != 0) return rc;
    }
  }
  const uint64_t rp_ns = NowNs() - t_rp0;

  if (out_io_ns) *out_io_ns = io_ns;
  if (out_repack_ns) *out_repack_ns = rp_ns;
  if (out_bytes_read) *out_bytes_read = total_aligned;
  return 0;
}

int nc16_repack_decode_dense_bf16_mt(void* handle, const char* tensor_name,
                                     uint16_t* dst_bf16, size_t max_elems,
                                     uint32_t* out_n, uint32_t* out_k) {
  if (!handle || !tensor_name || !dst_bf16) {
    SetErr("nc16_repack_decode_dense_bf16_mt: invalid args");
    return -1;
  }
  auto* ctx = static_cast<RepackContext*>(handle);
  auto it = ctx->dense_map.find(tensor_name);
  if (it == ctx->dense_map.end()) {
    SetErr(std::string("dense tensor not found: ") + tensor_name);
    return -2;
  }
  const auto& td = ctx->dense_toc[it->second];
  const uint32_t N = td.shape[0];
  const uint32_t K = (td.ndim >= 2) ? td.shape[1] : 1U;
  if (static_cast<size_t>(N) * K > max_elems) {
    SetErr("dst_bf16 buffer too small");
    return -3;
  }
  int rc = DecodeDenseTensorMt(ctx, td, dst_bf16);
  if (rc == 0) {
    if (out_n) *out_n = N;
    if (out_k) *out_k = K;
  }
  return rc;
}

int nc16_repack_dense_to_gemm_ebs8_mt(void* handle, const char* tensor_name,
                                      uint32_t n_tile, uint32_t k_chunk,
                                      uint32_t k_blk, uint8_t* dst_packed,
                                      size_t dst_cap_bytes,
                                      uint32_t* out_n, uint32_t* out_k,
                                      size_t* out_packed_bytes) {
  if (!handle || !tensor_name || !dst_packed) {
    SetErr("nc16_repack_dense_to_gemm_ebs8_mt: invalid args");
    return -1;
  }
  auto* ctx = static_cast<RepackContext*>(handle);
  auto it = ctx->dense_map.find(tensor_name);
  if (it == ctx->dense_map.end()) {
    SetErr(std::string("dense tensor not found: ") + tensor_name);
    return -2;
  }
  const auto& td = ctx->dense_toc[it->second];
  const uint32_t N = td.shape[0];
  const uint32_t K = (td.ndim >= 2) ? td.shape[1] : 1U;
  if (n_tile == 0) n_tile = (N >= 1024U) ? 1024U : 512U;
  if (k_blk == 0) k_blk = 256U;
  const uint32_t N_pad = static_cast<uint32_t>(nc16_align_up(N, n_tile));
  uint32_t K_pad = static_cast<uint32_t>(nc16_align_up(K, k_blk));
  if (k_chunk == 0) k_chunk = (K_pad <= 4096U) ? K_pad : 4096U;
  if (K_pad % k_chunk != 0U) K_pad = static_cast<uint32_t>(nc16_align_up(K_pad, k_chunk));

  const size_t n_nt = N_pad / n_tile;
  const size_t n_kt = K_pad / k_chunk;
  const size_t n_strips = n_tile / 128U;
  const size_t n_k = k_chunk / k_blk;
  const size_t ks = k_blk / 8U;
  const size_t col_bytes = n_k * n_strips * ks * 144U;
  const size_t total_bytes = n_nt * n_kt * 8U * col_bytes;
  if (total_bytes > dst_cap_bytes) {
    SetErr("dst_packed too small");
    return -3;
  }

  std::vector<uint16_t> bf16(static_cast<size_t>(N) * K);
  int rc = DecodeDenseTensorMt(ctx, td, bf16.data());
  if (rc != 0) return rc;

  // Parallel quantize BF16 -> [n_nt, n_kt, 8_col, n_k, n_strips, ks, 2_half, 8_r, 9_B]!
  const size_t total_cols = n_nt * n_kt * 8U;
  ctx->pool->ParallelFor(total_cols, [&](size_t idx) {
    const size_t ni = idx / (n_kt * 8U);
    const size_t rem = idx % (n_kt * 8U);
    const size_t ki = rem / 8U;
    const size_t col = rem % 8U;
    uint8_t* dst_col = dst_packed + idx * col_bytes;
    float f8[8];
    for (size_t kb = 0; kb < n_k; ++kb) {
      for (size_t st = 0; st < n_strips; ++st) {
        const size_t r_base = ni * n_tile + (col * n_strips + st) * 16U;
        for (size_t s = 0; s < ks; ++s) {
          const size_t k_base = ki * k_chunk + kb * k_blk + s * 8U;
          uint8_t* dst_s = dst_col + ((kb * n_strips + st) * ks + s) * 144U;
          for (size_t r16 = 0; r16 < 16U; ++r16) {
            const size_t r = r_base + r16;
            uint8_t* dst9 = dst_s + r16 * 9U;
            if (r >= N || k_base >= K) {
              std::memset(dst9, 0, 9);
            } else {
              const uint16_t* row_p = bf16.data() + r * K + k_base;
              const size_t avail = std::min<size_t>(8U, K - k_base);
              for (size_t j = 0; j < avail; ++j) f8[j] = Bf16ToF32(row_p[j]);
              for (size_t j = avail; j < 8U; ++j) f8[j] = 0.0f;
              QuantBfp16Ebs8(f8, dst9);
            }
          }
        }
      }
    }
  });

  if (out_n) *out_n = N;
  if (out_k) *out_k = K;
  if (out_packed_bytes) *out_packed_bytes = total_bytes;
  return 0;
}

int nc16_pack_large_m_a_f32_mt(void* handle, const float* A, uint32_t M, uint32_t K,
                               uint32_t k_blk, uint8_t* out_u8) {
  if (!handle || !A || !out_u8 || M == 0 || (M % 64U) != 0 || (K % k_blk) != 0) {
    return -1;
  }
  auto* ctx = static_cast<RepackContext*>(handle);
  const size_t m_strips = (M % 256U == 0U) ? 4U : ((M % 128U == 0U) ? 2U : 1U);
  const size_t n_m_outer = M / (64U * m_strips);
  const size_t n_k = K / k_blk;
  const size_t ks = k_blk / 8U;
  const size_t strip_bytes = ks * 144U;
  const size_t a_pkt_bytes = m_strips * strip_bytes;

  // Layout: [4_row, n_m_outer, n_k, m_strips, ks, 16_r, 9_B]
  const size_t n_tasks = 4U * n_m_outer * n_k;
  ctx->pool->ParallelFor(n_tasks, [&](size_t t) {
    const size_t row = t / (n_m_outer * n_k);
    const size_t rem = t % (n_m_outer * n_k);
    const size_t mo = rem / n_k;
    const size_t kb = rem % n_k;
    uint8_t* dst_pkt = out_u8 + t * a_pkt_bytes;
    for (size_t ms = 0; ms < m_strips; ++ms) {
      const size_t r_base = ((mo * 4U + row) * m_strips + ms) * 16U;
      for (size_t s = 0; s < ks; ++s) {
        const size_t k_base = kb * k_blk + s * 8U;
        uint8_t* dst_s = dst_pkt + (ms * ks + s) * 144U;
        for (size_t r16 = 0; r16 < 16U; ++r16) {
          QuantBfp16Ebs8(A + (r_base + r16) * K + k_base, dst_s + r16 * 9U);
        }
      }
    }
  });
  return 0;
}

int nc16_pack_large_m_b_f32_mt(void* handle, const float* W, uint32_t N, uint32_t K,
                               uint32_t n_tile, uint32_t k_blk, uint8_t* out_u8) {
  if (!handle || !W || !out_u8 || N == 0 || (N % n_tile) != 0 || (K % k_blk) != 0) {
    return -1;
  }
  auto* ctx = static_cast<RepackContext*>(handle);
  const size_t n_nb = N / n_tile;
  const size_t n_strips = n_tile / 128U;
  const size_t n_k = K / k_blk;
  const size_t ks = k_blk / 8U;
  const size_t strip_bytes = ks * 144U;

  // Layout: [8_col, n_nb, n_k, n_strips, ks, 16_r, 9_B]
  const size_t n_tasks = 8U * n_nb * n_k;
  ctx->pool->ParallelFor(n_tasks, [&](size_t t) {
    const size_t col = t / (n_nb * n_k);
    const size_t rem = t % (n_nb * n_k);
    const size_t nb = rem / n_k;
    const size_t kb = rem % n_k;
    uint8_t* dst_blk = out_u8 + t * (n_strips * strip_bytes);
    for (size_t st = 0; st < n_strips; ++st) {
      const size_t r_base = nb * n_tile + (col * n_strips + st) * 16U;
      for (size_t s = 0; s < ks; ++s) {
        const size_t k_base = kb * k_blk + s * 8U;
        uint8_t* dst_s = dst_blk + (st * ks + s) * 144U;
        for (size_t r16 = 0; r16 < 16U; ++r16) {
          QuantBfp16Ebs8(W + (r_base + r16) * K + k_base, dst_s + r16 * 9U);
        }
      }
    }
  });
  return 0;
}

int nc16_unpack_large_m_c_f32_mt(void* handle, const float* c_raw, uint32_t M,
                                 uint32_t n_tile, uint32_t n_nb, float* c_out) {
  if (!handle || !c_raw || !c_out || M == 0 || (M % 64U) != 0) return -1;
  auto* ctx = static_cast<RepackContext*>(handle);
  const size_t m_strips = (M % 256U == 0U) ? 4U : ((M % 128U == 0U) ? 2U : 1U);
  const size_t n_m_outer = M / (64U * m_strips);
  const size_t n_strips = n_tile / 128U;
  const size_t N_tot = static_cast<size_t>(n_nb) * n_tile;
  const size_t core_floats = m_strips * n_strips * 256U;

  // c_raw: [n_nb, n_m_outer, 4_row, 8_col, m_strips, n_strips, 2_rh, 2_ch, 8_r8, 8_c8]
  const size_t n_cores = static_cast<size_t>(n_nb) * n_m_outer * 32U;
  ctx->pool->ParallelFor(n_cores, [&](size_t idx) {
    const size_t nb = idx / (n_m_outer * 32U);
    const size_t r1 = idx % (n_m_outer * 32U);
    const size_t mo = r1 / 32U;
    const size_t rc = r1 % 32U;
    const size_t row = rc / 8U;
    const size_t col = rc % 8U;
    const float* src = c_raw + idx * core_floats;
    for (size_t ms = 0; ms < m_strips; ++ms) {
      const size_t m_base = ((mo * 4U + row) * m_strips + ms) * 16U;
      for (size_t st = 0; st < n_strips; ++st) {
        const size_t n_base = nb * n_tile + (col * n_strips + st) * 16U;
        const float* tile = src + (ms * n_strips + st) * 256U;
        for (size_t rh = 0; rh < 2U; ++rh) {
          for (size_t ch = 0; ch < 2U; ++ch) {
            const float* t88 = tile + (rh * 2U + ch) * 64U;
            for (size_t r8 = 0; r8 < 8U; ++r8) {
              std::memcpy(c_out + (m_base + rh * 8U + r8) * N_tot + n_base + ch * 8U,
                          t88 + r8 * 8U, 8U * sizeof(float));
            }
          }
        }
      }
    }
  });
  return 0;
}

int nc16_pack_dense_64xk_f32_mt(void* handle, const float* A, uint32_t K,
                                uint8_t* out_u8) {
  if (!handle || !A || !out_u8 || (K % 32U) != 0) return -1;
  auto* ctx = static_cast<RepackContext*>(handle);
  const size_t ks = K / 8U;
  // Layout: [4_mg, ks, 16_r, 9_B]
  ctx->pool->ParallelFor(4U, [&](size_t mg) {
    uint8_t* dst_mg = out_u8 + mg * ks * 144U;
    for (size_t s = 0; s < ks; ++s) {
      uint8_t* dst_s = dst_mg + s * 144U;
      for (size_t r16 = 0; r16 < 16U; ++r16) {
        QuantBfp16Ebs8(A + (mg * 16U + r16) * K + s * 8U, dst_s + r16 * 9U);
      }
    }
  });
  return 0;
}

int nc16_repack_pipeline_stream_prompt(
    void* handle, const int32_t* topk_ids_all_layers, uint32_t n_layers,
    uint32_t batch_tokens, uint32_t topk,
    const uint8_t* resident_mask_all_layers, uint32_t queue_depth,
    uint64_t max_extent_bytes, uint64_t max_gap_bytes,
    uint64_t max_staging_bytes, int verify_slab_magic,
    nc16_repack_npu_cb_t consumer_cb, void* consumer_ctx,
    nc16_repack_pipeline_stats_t* out_stats) {
  if (!handle || !topk_ids_all_layers || n_layers == 0 || batch_tokens == 0 ||
      topk == 0) {
    SetErr("nc16_repack_pipeline_stream_prompt: invalid args");
    return -1;
  }
  auto* ctx = static_cast<RepackContext*>(handle);
  if (!ctx->has_archive || ctx->nc16_path.empty()) {
    SetErr("context has no opened archive");
    return -2;
  }

  const uint64_t t_wall0 = NowNs();
  nc16_repack_pipeline_stats_t stats{};
  const uint32_t E = ctx->hdr.n_experts;
  const uint32_t L = std::min(n_layers, ctx->hdr.n_moe_layers);
  const size_t ids_stride = static_cast<size_t>(batch_tokens) * topk;

  struct ColdSlabJob {
    uint32_t layer_id;
    uint32_t expert_id;
    uint32_t bucket_tokens;
    uint64_t file_offset;
    uint32_t slab_bytes;
  };
  struct CoalescedExtent {
    uint64_t file_offset;
    uint32_t read_bytes;
    uint32_t first_job;
    uint32_t job_count;
  };

  std::vector<ColdSlabJob> jobs;
  jobs.reserve(static_cast<size_t>(L) * E);
  std::vector<uint32_t> counts(E, 0U);
  std::vector<ColdSlabJob> layer_cold;
  layer_cold.reserve(E);
  uint32_t max_slab_b = 0;

  for (uint32_t l = 0; l < L; ++l) {
    std::fill(counts.begin(), counts.end(), 0U);
    const int32_t* lids = topk_ids_all_layers + static_cast<size_t>(l) * ids_stride;
    for (size_t i = 0; i < ids_stride; ++i) {
      const int32_t e = lids[i];
      if (e < 0 || static_cast<uint32_t>(e) >= E) return -3;
      counts[static_cast<uint32_t>(e)]++;
    }
    const uint8_t* rmask =
        resident_mask_all_layers
            ? (resident_mask_all_layers + static_cast<size_t>(l) * E)
            : nullptr;

    layer_cold.clear();
    for (uint32_t e = 0; e < E; ++e) {
      if (counts[e] == 0U) {
        stats.skipped_experts++;
        continue;
      }
      stats.active_experts++;
      if (rmask && rmask[e] != 0U) {
        stats.resident_experts++;
        continue;
      }
      const uint64_t key = (static_cast<uint64_t>(l) << 16) | e;
      auto it = ctx->expert_map.find(key);
      if (it == ctx->expert_map.end()) return -4;
      const auto& ed = ctx->expert_toc[it->second];
      max_slab_b = std::max(max_slab_b, ed.slab_bytes);
      layer_cold.push_back({l, e, counts[e], ed.file_offset, ed.slab_bytes});
    }
    std::sort(layer_cold.begin(), layer_cold.end(),
              [](const ColdSlabJob& a, const ColdSlabJob& b) {
                return a.file_offset < b.file_offset;
              });
    jobs.insert(jobs.end(), layer_cold.begin(), layer_cold.end());
  }

  stats.cold_experts = jobs.size();
  if (jobs.empty()) {
    stats.wall_sec = static_cast<double>(NowNs() - t_wall0) * 1e-9;
    if (out_stats) *out_stats = stats;
    return 0;
  }

  // Strictly enforce <= 128 MiB combined bounded staging ring (NVMe Arena + NPU Output Ring)!
  constexpr uint64_t kHardStagingCap = 128ULL * 1024ULL * 1024ULL;
  const uint64_t total_cap =
      (max_staging_bytes == 0 || max_staging_bytes > kHardStagingCap)
          ? kHardStagingCap
          : max_staging_bytes;
  const uint64_t npu_slot_bytes =
      nc16_align_up(NC16_NPU_W1_EBS8_BYTES + NC16_NPU_W2_EBS16_BYTES,
                    NC16_PAGE_ALIGN);  // 6,881,280 B = 6.5625 MiB
  // Split budget: ~55% NPU Output Ring (8-10 slots) + ~45% NVMe Raw Slab Arena (48-56 MiB)
  const uint32_t npu_slots = std::max<uint32_t>(
      2U, std::min<uint32_t>(
              10U, static_cast<uint32_t>((total_cap * 55ULL / 100ULL) /
                                         npu_slot_bytes)));
  const uint64_t npu_ring_bytes = static_cast<uint64_t>(npu_slots) * npu_slot_bytes;
  const uint64_t nvme_arena_bytes =
      ((total_cap - npu_ring_bytes) / NC16_PAGE_ALIGN) * NC16_PAGE_ALIGN;
  const uint64_t min_slab_4k = nc16_align_up(max_slab_b, NC16_PAGE_ALIGN);
  if (nvme_arena_bytes < min_slab_4k * 2ULL) {
    SetErr("staging budget too small for 3-stage ring");
    return -5;
  }
  const uint64_t eff_max_ext = std::clamp<uint64_t>(
      (max_extent_bytes == 0) ? (16ULL * 1024ULL * 1024ULL) : max_extent_bytes,
      min_slab_4k, nvme_arena_bytes / 2ULL);

  // Coalesce LBA-sorted cold jobs into extents (gap <= max_gap_bytes, len <= eff_max_ext)!
  std::vector<CoalescedExtent> extents;
  extents.reserve(jobs.size());
  {
    CoalescedExtent cur{jobs[0].file_offset, jobs[0].slab_bytes, 0U, 1U};
    for (uint32_t i = 1; i < static_cast<uint32_t>(jobs.size()); ++i) {
      const uint64_t cur_end = cur.file_offset + cur.read_bytes;
      const uint64_t gap = (jobs[i].file_offset >= cur_end)
                               ? (jobs[i].file_offset - cur_end)
                               : UINT64_MAX;
      const uint64_t new_len =
          (jobs[i].file_offset + jobs[i].slab_bytes) - cur.file_offset;
      if (gap <= max_gap_bytes && new_len <= eff_max_ext) {
        cur.read_bytes = static_cast<uint32_t>(new_len);
        cur.job_count++;
      } else {
        extents.push_back(cur);
        cur = {jobs[i].file_offset, jobs[i].slab_bytes, i, 1U};
      }
    }
    extents.push_back(cur);
  }
  stats.coalesced_extents = extents.size();
  stats.staging_ring_bytes = nvme_arena_bytes + npu_ring_bytes;

  // Reuse persistent <= 128 MiB bounded mmap for NVMe Arena + NPU Output Ring
  // (4K-aligned, THP, allocated once per RepackContext -> 0 per-prompt page faults!)
  if (ctx->pipe_nvme_arena_bytes != nvme_arena_bytes) {
    if (ctx->pipe_nvme_arena && ctx->pipe_nvme_arena_bytes > 0) {
      ::munmap(ctx->pipe_nvme_arena,
               static_cast<size_t>(ctx->pipe_nvme_arena_bytes));
      ctx->pipe_nvme_arena = nullptr;
      ctx->pipe_nvme_arena_bytes = 0;
    }
    void* raw = ::mmap(nullptr, nvme_arena_bytes, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED) {
      SetErr("mmap nvme_arena failed");
      return -6;
    }
#ifdef MADV_HUGEPAGE
    ::madvise(raw, nvme_arena_bytes, MADV_HUGEPAGE);
#endif
    std::memset(raw, 0, static_cast<size_t>(nvme_arena_bytes));
    ctx->pipe_nvme_arena = raw;
    ctx->pipe_nvme_arena_bytes = nvme_arena_bytes;
  }
  if (ctx->pipe_npu_ring_bytes != npu_ring_bytes) {
    if (ctx->pipe_npu_ring && ctx->pipe_npu_ring_bytes > 0) {
      ::munmap(ctx->pipe_npu_ring,
               static_cast<size_t>(ctx->pipe_npu_ring_bytes));
      ctx->pipe_npu_ring = nullptr;
      ctx->pipe_npu_ring_bytes = 0;
    }
    void* raw = ::mmap(nullptr, npu_ring_bytes, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED) {
      SetErr("mmap npu_ring failed");
      return -6;
    }
#ifdef MADV_HUGEPAGE
    ::madvise(raw, npu_ring_bytes, MADV_HUGEPAGE);
#endif
    std::memset(raw, 0, static_cast<size_t>(npu_ring_bytes));
    ctx->pipe_npu_ring = raw;
    ctx->pipe_npu_ring_bytes = npu_ring_bytes;
  }
  auto* nvme_arena = static_cast<uint8_t*>(ctx->pipe_nvme_arena);
  auto* npu_ring = static_cast<uint8_t*>(ctx->pipe_npu_ring);

  // Open dedicated O_DIRECT fd for Stage 1 Producer thread (io_uring initialized
  // INSIDE stage1_thread so IORING_SETUP_SINGLE_ISSUER matches its owning thread!).
  int pfd = ::open(ctx->nc16_path.c_str(),
                   O_RDONLY | O_CLOEXEC | (ctx->use_o_direct ? O_DIRECT : 0));
  if (pfd < 0) {
    SetErr("pipeline open .nc16 failed");
    return -7;
  }
  struct FdGuard {
    int fd;
    ~FdGuard() { if (fd >= 0) ::close(fd); }
  } fd_guard{pfd};
  const uint32_t qd = std::clamp(queue_depth == 0 ? 32U : queue_depth, 2U, 64U);

  // Shared pipeline queues & zero-HOL-blocking coalescing free-extent NVMe arena!
  struct ArenaExtentLease {
    uint64_t arena_off = 0;
    uint64_t arena_len = 0;
    uint32_t ext_idx = 0;
    std::atomic<uint32_t> remaining_slabs{0};
  };
  constexpr uint32_t kMaxLeases = 128U;
  std::vector<ArenaExtentLease> leases(kMaxLeases);

  std::mutex arena_mu;
  std::condition_variable arena_cv;
  std::vector<std::pair<uint64_t, uint64_t>> free_extents;
  free_extents.reserve(64);
  free_extents.emplace_back(0ULL, nvme_arena_bytes);
  std::deque<uint32_t> free_lease_ids;
  for (uint32_t i = 0; i < kMaxLeases; ++i) free_lease_ids.push_back(i);

  struct RawSlabMsg {
    uint32_t job_idx;
    uint32_t lease_id;
    const uint8_t* slab_ptr;
  };
  std::mutex q12_mu;
  std::condition_variable q12_cv;
  std::deque<RawSlabMsg> q12;
  bool stage1_done = false;

  // Per-NPU-slot decoded scale metadata enabling 4-way barrier-free W1/W2 task
  // fan-out (10 NPU slots * 4 tasks = 40 concurrent tasks saturating 30+ cores
  // strictly inside <= 128 MiB!).
  struct NpuSlotWork {
    uint32_t job_idx = 0;
    uint32_t lease_id = 0;
    const uint8_t* slab_ptr = nullptr;
    nc16_expert_slab_hdr_t shdr{};
    const FastV5QuadLut* fl_w1 = nullptr;
    const FastV5QuadLut* fl_w2 = nullptr;
    uint8_t w1_sc_coal[64U * 24U * 64U];
    uint8_t w2_scales[768U * 128U];
    uint16_t alive_idx[4096];
    std::atomic<uint32_t> remaining_parts{0};
  };
  std::vector<NpuSlotWork> slot_work(npu_slots);

  struct RepackPartTask {
    uint32_t npu_slot;
    uint8_t part_id;  // 0=W1_lo, 1=W1_hi, 2=W2_lo, 3=W2_hi, 4=legacy_whole
  };
  std::mutex task_mu;
  std::condition_variable task_cv;
  std::deque<RepackPartTask> part_queue;
  bool splitter_done = false;

  std::mutex npu_free_mu;
  std::condition_variable npu_free_cv;
  std::deque<uint32_t> free_npu_slots;
  for (uint32_t s = 0; s < npu_slots; ++s) free_npu_slots.push_back(s);

  struct ReadyNpuMsg {
    uint32_t job_idx;
    uint32_t npu_slot;
  };
  std::mutex q23_mu;
  std::condition_variable q23_cv;
  std::deque<ReadyNpuMsg> q23;

  std::atomic<int> pipe_err{0};
  std::atomic<uint64_t> magic_ok{0};
  std::atomic<uint64_t> repack_ns_sum{0};
  std::atomic<uint64_t> nvme_total_ns{0};
  std::atomic<uint64_t> raw_io_bytes_a{0};
  std::atomic<uint64_t> useful_cold_bytes_a{0};

  auto release_extent_slab = [&](uint32_t lease_id) {
    if (leases[lease_id].remaining_slabs.fetch_sub(
            1, std::memory_order_acq_rel) == 1) {
      std::lock_guard<std::mutex> lk(arena_mu);
      const uint64_t off = leases[lease_id].arena_off;
      const uint64_t len = leases[lease_id].arena_len;
      auto it = free_extents.begin();
      while (it != free_extents.end() && it->first < off) ++it;
      it = free_extents.insert(it, {off, len});
      if (it != free_extents.begin()) {
        auto prev = std::prev(it);
        if (prev->first + prev->second == it->first) {
          prev->second += it->second;
          it = free_extents.erase(it);
          it = prev;
        }
      }
      auto nxt = std::next(it);
      if (nxt != free_extents.end() && it->first + it->second == nxt->first) {
        it->second += nxt->second;
        free_extents.erase(nxt);
      }
      free_lease_ids.push_back(lease_id);
      arena_cv.notify_one();
    }
  };

  auto signal_error = [&](int rc) {
    pipe_err.store(rc);
    q12_cv.notify_all();
    task_cv.notify_all();
    q23_cv.notify_all();
    arena_cv.notify_all();
    npu_free_cv.notify_all();
  };

  // Stage 1 Producer Thread: LBA-sorted coalesced O_DIRECT io_uring!
  std::thread stage1_thread([&]() {
    io_uring pring{};
    io_uring_params pparams{};
    pparams.flags = IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_COOP_TASKRUN;
    if (io_uring_queue_init_params(std::max(64U, qd * 2U), &pring, &pparams) < 0) {
      std::memset(&pparams, 0, sizeof(pparams));
      if (io_uring_queue_init_params(std::max(64U, qd * 2U), &pring, &pparams) < 0) {
        signal_error(-8);
        return;
      }
    }
    struct LocalRingGuard {
      io_uring* r;
      ~LocalRingGuard() { io_uring_queue_exit(r); }
    } local_rg{&pring};

    const uint64_t t0 = NowNs();
    size_t next_ext = 0;
    uint32_t in_flight = 0;

    auto can_alloc_locked = [&](uint64_t need_4k) -> bool {
      if (free_lease_ids.empty()) return false;
      for (const auto& fe : free_extents) {
        if (fe.second >= need_4k) return true;
      }
      return false;
    };

    auto try_alloc_lease = [&](uint64_t need_4k, uint32_t* out_lid,
                               uint64_t* out_off) -> bool {
      std::unique_lock<std::mutex> lk(arena_mu);
      if (free_lease_ids.empty()) return false;
      for (size_t i = 0; i < free_extents.size(); ++i) {
        if (free_extents[i].second >= need_4k) {
          const uint64_t off = free_extents[i].first;
          if (free_extents[i].second == need_4k) {
            free_extents.erase(free_extents.begin() + static_cast<ptrdiff_t>(i));
          } else {
            free_extents[i].first += need_4k;
            free_extents[i].second -= need_4k;
          }
          const uint32_t lid = free_lease_ids.front();
          free_lease_ids.pop_front();
          leases[lid].arena_off = off;
          leases[lid].arena_len = need_4k;
          *out_lid = lid;
          *out_off = off;
          return true;
        }
      }
      return false;
    };

    while ((next_ext < extents.size() || in_flight > 0) &&
           pipe_err.load(std::memory_order_relaxed) == 0) {
      uint32_t sub = 0;
      while (next_ext < extents.size() && in_flight < qd) {
        const auto& ex = extents[next_ext];
        const uint64_t len4k = nc16_align_up(ex.read_bytes, NC16_PAGE_ALIGN);
        uint32_t lid = 0;
        uint64_t aoff = 0;
        if (!try_alloc_lease(len4k, &lid, &aoff)) {
          if (in_flight == 0) {
            std::unique_lock<std::mutex> lk(arena_mu);
            arena_cv.wait(lk, [&]() {
              if (pipe_err.load(std::memory_order_relaxed) != 0) return true;
              return can_alloc_locked(len4k);
            });
            if (pipe_err.load(std::memory_order_relaxed) != 0) break;
            continue;
          }
          break;
        }
        leases[lid].ext_idx = static_cast<uint32_t>(next_ext);
        leases[lid].remaining_slabs.store(ex.job_count, std::memory_order_relaxed);
        io_uring_sqe* sqe = io_uring_get_sqe(&pring);
        if (!sqe) {
          io_uring_submit(&pring);
          sqe = io_uring_get_sqe(&pring);
        }
        io_uring_prep_read(sqe, pfd, nvme_arena + aoff,
                           static_cast<unsigned>(len4k), ex.file_offset);
        io_uring_sqe_set_data64(sqe, lid);
        next_ext++;
        in_flight++;
        sub++;
      }

      if (in_flight == 0) continue;
      int rc = 0;
      if (sub > 0) {
        rc = io_uring_submit_and_wait(&pring, 1);
      } else {
        io_uring_cqe* dummy = nullptr;
        rc = io_uring_wait_cqe(&pring, &dummy);
      }
      if (rc < 0) {
        signal_error(rc);
        break;
      }

      unsigned head = 0, reaped = 0;
      io_uring_cqe* cqe = nullptr;
      std::vector<RawSlabMsg> batch_msgs;
      io_uring_for_each_cqe(&pring, head, cqe) {
        const uint32_t lid = static_cast<uint32_t>(io_uring_cqe_get_data64(cqe));
        const auto& ex = extents[leases[lid].ext_idx];
        const uint64_t expect_4k = nc16_align_up(ex.read_bytes, NC16_PAGE_ALIGN);
        if (cqe->res < static_cast<int32_t>(ex.read_bytes) ||
            static_cast<uint64_t>(cqe->res) > expect_4k) {
          signal_error(cqe->res < 0 ? cqe->res : -EIO);
        } else {
          raw_io_bytes_a.fetch_add(static_cast<uint64_t>(cqe->res),
                                   std::memory_order_relaxed);
          const uint8_t* ext_ptr = nvme_arena + leases[lid].arena_off;
          for (uint32_t k = 0; k < ex.job_count; ++k) {
            const uint32_t jidx = ex.first_job + k;
            const uint64_t rel = jobs[jidx].file_offset - ex.file_offset;
            useful_cold_bytes_a.fetch_add(jobs[jidx].slab_bytes,
                                          std::memory_order_relaxed);
            batch_msgs.push_back({jidx, lid, ext_ptr + rel});
          }
        }
        reaped++;
      }
      if (reaped > 0) {
        io_uring_cq_advance(&pring, reaped);
        in_flight -= reaped;
      }
      if (!batch_msgs.empty()) {
        {
          std::lock_guard<std::mutex> lk(q12_mu);
          for (const auto& m : batch_msgs) q12.push_back(m);
        }
        q12_cv.notify_all();
      }
    }

    // Drain any in-flight SQEs cleanly before exiting local ring
    while (in_flight > 0) {
      io_uring_cqe* cqe = nullptr;
      if (io_uring_wait_cqe(&pring, &cqe) < 0) break;
      io_uring_cqe_seen(&pring, cqe);
      in_flight--;
    }

    {
      std::lock_guard<std::mutex> lk(q12_mu);
      stage1_done = true;
    }
    q12_cv.notify_all();
    nvme_total_ns.store(NowNs() - t0, std::memory_order_relaxed);
  });

  // Stage 2A Lightweight Scale/Prep Dispatcher (2 threads): decodes tiny v5
  // scales + dead-row zeroing (< 0.25 ms/slab) and fans out 4 disjoint W1/W2
  // micro-tasks per NPU slot so ALL 28+ worker threads stay 100% saturated!
  std::atomic<uint32_t> active_splitters{2U};
  std::vector<std::thread> splitter_threads;
  for (int sp = 0; sp < 2; ++sp) {
    splitter_threads.emplace_back([&]() {
      while (true) {
        RawSlabMsg msg{};
        {
          std::unique_lock<std::mutex> lk(q12_mu);
          q12_cv.wait(lk, [&]() {
            return !q12.empty() || stage1_done ||
                   pipe_err.load(std::memory_order_relaxed) != 0;
          });
          if (pipe_err.load(std::memory_order_relaxed) != 0) break;
          if (q12.empty()) {
            if (stage1_done) break;
            continue;
          }
          msg = q12.front();
          q12.pop_front();
        }

        uint32_t npu_slot = 0;
        {
          std::unique_lock<std::mutex> lk(npu_free_mu);
          npu_free_cv.wait(lk, [&]() {
            return !free_npu_slots.empty() ||
                   pipe_err.load(std::memory_order_relaxed) != 0;
          });
          if (pipe_err.load(std::memory_order_relaxed) != 0) break;
          npu_slot = free_npu_slots.front();
          free_npu_slots.pop_front();
        }

        const auto& job = jobs[msg.job_idx];
        auto& sw = slot_work[npu_slot];
        sw.job_idx = msg.job_idx;
        sw.lease_id = msg.lease_id;
        sw.slab_ptr = msg.slab_ptr;
        std::memcpy(&sw.shdr, msg.slab_ptr, sizeof(sw.shdr));
        if (sw.shdr.magic != NC16_SLAB_MAGIC ||
            (verify_slab_magic &&
             (sw.shdr.moe_idx != job.layer_id ||
              sw.shdr.expert_idx != job.expert_id))) {
          signal_error(-EBADMSG);
          break;
        }
        if (verify_slab_magic) magic_ok.fetch_add(1, std::memory_order_relaxed);

        if (sw.shdr.flags & NC16_SLAB_FLAG_W1_V5_QUAD8) {
          const uint64_t ts0 = NowNs();
          auto it_w1q = ctx->v5_fast_quad_luts.find(sw.shdr.tbl_w1_nib);
          auto it_w2q = ctx->v5_fast_quad_luts.find(sw.shdr.tbl_w2_nib);
          auto it_w1s0 = ctx->v5_sc_tables.find(sw.shdr.tbl_w1_scale);
          auto it_w1s1 = ctx->v5_sc_tables.find(sw.shdr.tbl_w1_scale_ctx1);
          auto it_w2s = ctx->v5_sc_tables.find(sw.shdr.tbl_w2_scale);
          if (it_w1q == ctx->v5_fast_quad_luts.end() ||
              it_w2q == ctx->v5_fast_quad_luts.end() ||
              it_w1s0 == ctx->v5_sc_tables.end() ||
              it_w2s == ctx->v5_sc_tables.end()) {
            signal_error(-20);
            break;
          }
          sw.fl_w1 = it_w1q->second.get();
          sw.fl_w2 = it_w2q->second.get();
          const tans_v5_table_t* sc_w1_0 = it_w1s0->second.get();
          const tans_v5_table_t* sc_w1_1 = (it_w1s1 != ctx->v5_sc_tables.end())
                                               ? it_w1s1->second.get()
                                               : sc_w1_0;
          const tans_v5_table_t* sc_w2 = it_w2s->second.get();
          const size_t n_alive = sw.shdr.n_alive;
          const size_t n_grp = (n_alive + 63U) / 64U;
          const uint8_t* w1sc_ptr = msg.slab_ptr + sw.shdr.w1_scales_off;
          const uint8_t* w2sc_ptr = msg.slab_ptr + sw.shdr.w2_scales_off;
          if (n_grp > 64U ||
              sw.shdr.w1_scales_off + sw.shdr.w1_scales_len > job.slab_bytes ||
              sw.shdr.w2_scales_off + sw.shdr.w2_scales_len > job.slab_bytes ||
              sw.shdr.w1_scales_len < 64U || sw.shdr.w2_scales_len < 64U ||
              tans_v5_decode_scales_w64(
                  sc_w1_0, sc_w1_1, n_grp * 24U, 24U,
                  static_cast<uint8_t>(sw.shdr.w1_base_e8m0), w1sc_ptr,
                  reinterpret_cast<const uint16_t*>(w1sc_ptr + 64U),
                  (sw.shdr.w1_scales_len - 64U) / 2U, sw.w1_sc_coal) != 0 ||
              tans_v5_decode_scales_w64(
                  sc_w2, sc_w2, 1536U, 0U, 255U, w2sc_ptr,
                  reinterpret_cast<const uint16_t*>(w2sc_ptr + 64U),
                  (sw.shdr.w2_scales_len - 64U) / 2U, sw.w2_scales) != 0) {
            signal_error(-22);
            break;
          }
          // Dead-row-only zeroing for W1
          uint8_t* w1_dst =
              npu_ring + static_cast<size_t>(npu_slot) * npu_slot_bytes;
          const uint16_t* w1_ocol = reinterpret_cast<const uint16_t*>(
              msg.slab_ptr + sw.shdr.w1_orig_col_off);
          uint64_t written_bm[64] = {};
          for (size_t i = 0; i < n_alive; ++i) {
            const uint32_t r = w1_ocol[i];
            if (r < 4096U) written_bm[r >> 6] |= (1ULL << (r & 63U));
          }
          for (size_t wi = 0; wi < 64U; ++wi) {
            uint64_t dead = ~written_bm[wi];
            while (dead) {
              int bit = __builtin_ctzll(dead);
              ZeroW1DeadRow(
                  static_cast<uint32_t>(wi * 64U + static_cast<size_t>(bit)),
                  w1_dst);
              dead &= dead - 1ULL;
            }
          }
          if (sw.shdr.flags & NC16_SLAB_FLAG_W2_V5_ROWMAJOR) {
            size_t na_bm = 0;
            for (size_t wi = 0; wi < 64U; ++wi) {
              uint64_t bm = sw.shdr.alive_bitmap[wi];
              while (bm) {
                int bit = __builtin_ctzll(bm);
                sw.alive_idx[na_bm++] =
                    static_cast<uint16_t>(wi * 64U + static_cast<size_t>(bit));
                bm &= bm - 1ULL;
              }
            }
          }
          repack_ns_sum.fetch_add(NowNs() - ts0, std::memory_order_relaxed);
          sw.remaining_parts.store(4U, std::memory_order_release);
          {
            std::lock_guard<std::mutex> lk(task_mu);
            part_queue.push_back({npu_slot, 0U});
            part_queue.push_back({npu_slot, 1U});
            part_queue.push_back({npu_slot, 2U});
            part_queue.push_back({npu_slot, 3U});
          }
          task_cv.notify_all();
        } else {
          sw.remaining_parts.store(1U, std::memory_order_release);
          {
            std::lock_guard<std::mutex> lk(task_mu);
            part_queue.push_back({npu_slot, 4U});
          }
          task_cv.notify_one();
        }
      }
      if (active_splitters.fetch_sub(1U, std::memory_order_acq_rel) == 1U) {
        std::lock_guard<std::mutex> lk(task_mu);
        splitter_done = true;
        task_cv.notify_all();
      }
    });
  }

  // Stage 2B MT AVX-512 Repack Worker Threads (up to min(30, pool->NumThreads()))!
  const int n_repack_workers =
      std::max(1, std::min(ctx->pool->NumThreads(), 30));
  std::vector<std::thread> repack_workers;
  repack_workers.reserve(static_cast<size_t>(n_repack_workers));
  for (int w = 0; w < n_repack_workers; ++w) {
    repack_workers.emplace_back([&]() {
      while (true) {
        RepackPartTask task{};
        {
          std::unique_lock<std::mutex> lk(task_mu);
          task_cv.wait(lk, [&]() {
            return !part_queue.empty() || splitter_done ||
                   pipe_err.load(std::memory_order_relaxed) != 0;
          });
          if (pipe_err.load(std::memory_order_relaxed) != 0) return;
          if (part_queue.empty()) {
            if (splitter_done) return;
            continue;
          }
          task = part_queue.front();
          part_queue.pop_front();
        }

        auto& sw = slot_work[task.npu_slot];
        const auto& job = jobs[sw.job_idx];
        uint8_t* w1_dst =
            npu_ring + static_cast<size_t>(task.npu_slot) * npu_slot_bytes;
        uint8_t* w2_dst = w1_dst + NC16_NPU_W1_EBS8_BYTES;
        const uint64_t tr0 = NowNs();
        int rc = 0;

        if (task.part_id == 0U || task.part_id == 1U) {
          const size_t n_alive = sw.shdr.n_alive;
          const size_t n_grp = (n_alive + 63U) / 64U;
          const size_t mid = n_grp / 2U;
          const size_t g0 = (task.part_id == 0U) ? 0U : mid;
          const size_t g1 = (task.part_id == 0U) ? mid : n_grp;
          const uint32_t* w1_rst =
              reinterpret_cast<const uint32_t*>(sw.slab_ptr + sw.shdr.w1_meta_off);
          const uint16_t* w1_ocol = reinterpret_cast<const uint16_t*>(
              sw.slab_ptr + sw.shdr.w1_orig_col_off);
          const uint32_t* w1_gb = reinterpret_cast<const uint32_t*>(
              sw.slab_ptr + sw.shdr.w1_grp_base_off);
          const uint16_t* w1_st = reinterpret_cast<const uint16_t*>(
              sw.slab_ptr + sw.shdr.w1_stream_off);
          const size_t w1_u16 = sw.shdr.w1_stream_len / 2U;
          const uint8_t w1_base = static_cast<uint8_t>(sw.shdr.w1_base_e8m0);
          for (size_t g = g0; g < g1; ++g) {
            DecodeV5W1Group(g, n_alive, w1_rst, w1_ocol, w1_gb, w1_st, w1_u16,
                            w1_base, sw.w1_sc_coal, sw.fl_w1, w1_dst);
          }
        } else if (task.part_id == 2U || task.part_id == 3U) {
          const uint16_t* w2_st = reinterpret_cast<const uint16_t*>(
              sw.slab_ptr + sw.shdr.w2_stream_off);
          const size_t w2_u16 = sw.shdr.w2_stream_len / 2U;
          const uint8_t w2_base = static_cast<uint8_t>(sw.shdr.w2_base_e8m0);
          if (sw.shdr.flags & NC16_SLAB_FLAG_W2_V5_ZSKIP_1L) {
            const size_t g0 = (task.part_id == 2U) ? 0U : 32U;
            const size_t g1 = (task.part_id == 2U) ? 32U : 64U;
            for (size_t grp = g0; grp < g1 && rc == 0; ++grp) {
              rc = DecodeV5W2ZskipGroup(grp, sw.slab_ptr, sw.shdr, w2_st, w2_u16,
                                        w2_base, sw.w2_scales, sw.fl_w2, w2_dst);
            }
          } else {
            const size_t g0 = (task.part_id == 2U) ? 0U : 6U;
            const size_t g1 = (task.part_id == 2U) ? 6U : 12U;
            for (size_t g = g0; g < g1 && rc == 0; ++g) {
              rc = DecodeV5W2RowMajorGroup(g, sw.shdr.n_alive, sw.alive_idx,
                                           sw.slab_ptr, sw.shdr, w2_st, w2_u16,
                                           w2_base, sw.w2_scales, sw.fl_w2,
                                           w2_dst);
            }
          }
        } else {
          rc = nc16_repack_slab_mt(handle, sw.slab_ptr, job.slab_bytes, w1_dst,
                                   w2_dst);
        }
        repack_ns_sum.fetch_add(NowNs() - tr0, std::memory_order_relaxed);

        if (rc != 0) {
          signal_error(rc);
          return;
        }

        if (sw.remaining_parts.fetch_sub(1U, std::memory_order_acq_rel) == 1U) {
          release_extent_slab(sw.lease_id);
          {
            std::lock_guard<std::mutex> lk(q23_mu);
            q23.push_back({sw.job_idx, task.npu_slot});
          }
          q23_cv.notify_one();
        }
      }
    });
  }

  // Stage 3 Consumer (caller thread): consumes ready repacked NPU slots & recycles!
  size_t consumed = 0;
  uint64_t cons_ns = 0;
  while (consumed < jobs.size()) {
    ReadyNpuMsg rmsg{};
    {
      std::unique_lock<std::mutex> lk(q23_mu);
      q23_cv.wait(lk, [&]() {
        return !q23.empty() || pipe_err.load(std::memory_order_relaxed) != 0;
      });
      if (pipe_err.load(std::memory_order_relaxed) != 0) break;
      rmsg = q23.front();
      q23.pop_front();
    }
    const auto& job = jobs[rmsg.job_idx];
    const uint8_t* w1_ptr =
        npu_ring + static_cast<size_t>(rmsg.npu_slot) * npu_slot_bytes;
    const uint8_t* w2_ptr = w1_ptr + NC16_NPU_W1_EBS8_BYTES;
    if (consumer_cb) {
      const uint64_t tc0 = NowNs();
      consumer_cb(job.layer_id, job.expert_id, w1_ptr, w2_ptr,
                  job.bucket_tokens, consumer_ctx);
      cons_ns += (NowNs() - tc0);
    }
    {
      std::lock_guard<std::mutex> lk(npu_free_mu);
      free_npu_slots.push_back(rmsg.npu_slot);
    }
    npu_free_cv.notify_one();
    consumed++;
  }

  if (stage1_thread.joinable()) stage1_thread.join();
  for (auto& t : splitter_threads) {
    if (t.joinable()) t.join();
  }
  for (auto& t : repack_workers) {
    if (t.joinable()) t.join();
  }

  const int final_err = pipe_err.load();
  const double wall_sec = static_cast<double>(NowNs() - t_wall0) * 1e-9;
  stats.cold_bytes_read = useful_cold_bytes_a.load();
  stats.raw_io_bytes = raw_io_bytes_a.load();
  stats.slab_magic_verified = magic_ok.load();
  stats.io_errors = (final_err != 0) ? 1ULL : 0ULL;
  stats.decode_cache_evictions_delta = 0ULL;
  stats.wall_sec = wall_sec;
  stats.nvme_thread_sec = static_cast<double>(nvme_total_ns.load()) * 1e-9;
  stats.repack_cpu_sum_sec = static_cast<double>(repack_ns_sum.load()) * 1e-9;
  stats.consumer_sec = static_cast<double>(cons_ns) * 1e-9;
  if (wall_sec > 0.0) {
    stats.effective_gbps = (static_cast<double>(stats.cold_bytes_read) / 1e9) / wall_sec;
    stats.raw_io_gbps = (static_cast<double>(stats.raw_io_bytes) / 1e9) / wall_sec;
  }
  if (stats.cold_experts > 0) {
    stats.effective_repack_ms_per_slab =
        (wall_sec * 1e3) / static_cast<double>(stats.cold_experts);
  }
  if (out_stats) *out_stats = stats;
  if (final_err != 0) {
    SetErr("3-stage pipeline error rc=" + std::to_string(final_err));
    return final_err;
  }
  return 0;
}

}  // extern "C"
