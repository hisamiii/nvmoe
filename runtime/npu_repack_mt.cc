// Copyright 2026 NemoChonk-16G Contributors
// Multi-threaded C++20 O_DIRECT v3 & v5 (MXFP4_QUAD8 + BF16_SHIFT_K2) ->
// AIE2P bfp16ebs8 / bfp16ebs16 host repacker.

#include "npu_repack_mt.h"

#include <fcntl.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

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

struct RepackContext {
  std::unique_ptr<WorkerPool> pool;
  bool has_archive = false;
  bool use_o_direct = false;
  nc16_global_header_t hdr = {};
  std::unique_ptr<nc16::UringWeightProvider> uring;

  // Pre-built tANS tables indexed by table_id
  std::unordered_map<uint32_t, std::unique_ptr<tans_table_t>> v3_tables;
  std::unordered_map<uint32_t, std::unique_ptr<tans_v5_quad_table_t>> v5_quad_tables;
  std::unordered_map<uint32_t, std::unique_ptr<tans_v5_table_t>> v5_sc_tables;
  std::unordered_map<uint32_t, std::unique_ptr<tans_bf16_v5_table_t>> v5_bf16_tables;

  // TOCs
  std::vector<nc16_expert_desc_t> expert_toc;
  std::unordered_map<uint64_t, size_t> expert_map;  // (moe_idx << 16) | expert_idx -> toc idx
  std::vector<nc16_tensor_desc_t> dense_toc;
  std::unordered_map<std::string, size_t> dense_map;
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

int RepackV5SlabMt(RepackContext* ctx, const uint8_t* slab_ptr, size_t slab_bytes,
                   const nc16_expert_slab_hdr_t& hdr,
                   uint8_t* w1_out, uint8_t* w2_out) {
  auto it_w1q = ctx->v5_quad_tables.find(hdr.tbl_w1_nib);
  auto it_w2q = ctx->v5_quad_tables.find(hdr.tbl_w2_nib);
  auto it_w1s0 = ctx->v5_sc_tables.find(hdr.tbl_w1_scale);
  auto it_w1s1 = ctx->v5_sc_tables.find(hdr.tbl_w1_scale_ctx1);
  auto it_w2s = ctx->v5_sc_tables.find(hdr.tbl_w2_scale);
  if (it_w1q == ctx->v5_quad_tables.end() || it_w2q == ctx->v5_quad_tables.end() ||
      it_w1s0 == ctx->v5_sc_tables.end() || it_w2s == ctx->v5_sc_tables.end()) {
    SetErr("missing v5 tANS tables for slab");
    return -20;
  }
  const tans_v5_quad_table_t* qt_w1 = it_w1q->second.get();
  const tans_v5_quad_table_t* qt_w2 = it_w2q->second.get();
  const tans_v5_table_t* sc_w1_0 = it_w1s0->second.get();
  const tans_v5_table_t* sc_w1_1 = (it_w1s1 != ctx->v5_sc_tables.end()) ? it_w1s1->second.get() : sc_w1_0;
  const tans_v5_table_t* sc_w2 = it_w2s->second.get();

  const size_t n_alive = hdr.n_alive;
  const size_t n_grp = (n_alive + 63U) / 64U;

  // Step 1: Decode w1_scales (coalesced [n_grp*24, 64]) & w2_scales ([1536, 64] = [768, 128])
  // AND parallel-zero w1_out in one pass!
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

  std::atomic<int> sc_err{0};
  constexpr size_t kZeroChunks = 14;
  ctx->pool->ParallelFor(kZeroChunks + 2, [&](size_t t) {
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
      size_t c = t - 2;
      size_t s = (NC16_NPU_W1_EBS8_BYTES * c) / kZeroChunks;
      size_t e = (NC16_NPU_W1_EBS8_BYTES * (c + 1)) / kZeroChunks;
      std::memset(w1_out + s, 0, e - s);
    }
  });
  if (sc_err.load() != 0) {
    SetErr("v5 scale decode failed rc=" + std::to_string(sc_err.load()));
    return sc_err.load();
  }

  // Extract alive_idx from bitmap (needed for W2 ROWMAJOR).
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
  const uint16_t* w1_ocol = reinterpret_cast<const uint16_t*>(slab_ptr + hdr.w1_orig_col_off);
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

  // Fuse ALL W1 wave64 groups + ALL W2 64-col/row groups into ONE parallel dispatch!
  ctx->pool->ParallelFor(n_grp + w2_tasks, [&](size_t tid) {
    if (err_code.load(std::memory_order_relaxed) != 0) return;
    if (tid < n_grp) {
      const size_t g = tid;
      const size_t r0 = g * 64U;
      const size_t r1 = std::min(r0 + 64U, n_alive);
      const size_t gbase = w1_gb[g];
      uint8_t nib768[768];
      uint8_t sc24[24];
      for (size_t i = r0; i < r1; ++i) {
        const size_t l = i - r0;
        const uint32_t ps = w1_rst[i];
        uint32_t st[4] = {ps & 0xFFU, (ps >> 8) & 0xFFU, (ps >> 16) & 0xFFU, (ps >> 24) & 0xFFU};
        uint64_t bb = 0;
        int32_t ba = 0;
        size_t pos = gbase + l;
        for (size_t b = 0; b < 24U; ++b) {
          const uint8_t sc = w1_sc_coal[(g * 24U + b) * 64U + l];
          sc24[b] = sc;
          const uint8_t eb = (sc > w1_base) ? 2U : 0U;
          uint8_t seen = 0U;
          uint8_t* dst_b = nib768 + b * 32U;
          for (size_t q = 0; q < 8U; ++q) {
            while (ba < 32) {
              uint16_t w = (pos < w1_u16) ? w1_st[pos] : 0U;
              pos += 64U;
              bb |= (static_cast<uint64_t>(w)) << static_cast<uint32_t>(ba);
              ba += 16;
            }
            const tans_v5_table_t* t = &qt_w1->bkt[eb | seen];
            uint32_t ge67_or = 0U;
            for (int lane = 0; lane < 4; ++lane) {
              uint32_t s = st[lane];
              dst_b[q * 4U + static_cast<size_t>(lane)] = t->sym_at[s];
              uint32_t e = t->lut[s];
              ge67_or |= e;
              uint32_t nb = (e >> 10) & 15U;
              uint32_t mk = (e >> 14) & 255U;
              st[lane] = (e & NC16_V5_TABLE_MASK) + (static_cast<uint32_t>(bb) & mk);
              bb >>= nb;
              ba -= static_cast<int32_t>(nb);
            }
            if (ge67_or & 256U) seen = 1U;
          }
        }
        const uint32_t orig_r = w1_ocol[i];
        if (orig_r < 4096U) {
          EmitW1RowToEbs8(orig_r, nib768, sc24, w1_out);
        }
      }
    } else if (is_w2_zskip) {
      // W2 ZSKIP-1L: group grp in 0..63 owns 64 consecutive columns = 4 step16s!
      const size_t grp = tid - n_grp;
      const uint32_t* grp64_off = reinterpret_cast<const uint32_t*>(slab_ptr + hdr.w2_col_off_off);
      const uint8_t* col_u16len = slab_ptr + hdr.w2_col_off_off + 256U;
      uint32_t wp_cur = grp64_off[grp];
      uint8_t nibs_768x16[768 * 16];
      uint8_t sc_768[768];
      for (size_t s_loc = 0; s_loc < 4U; ++s_loc) {
        const size_t step16 = grp * 4U + s_loc;
        const size_t sb = step16 >> 1;
        if ((s_loc & 1U) == 0U) {
          for (size_t r = 0; r < 768U; ++r) {
            sc_768[r] = w2_scales[r * 128U + sb];
          }
        }
        std::memset(nibs_768x16, 0, sizeof(nibs_768x16));
        for (size_t j = 0; j < 16U; ++j) {
          const size_t orig_c = step16 * 16U + j;
          const uint32_t clen = col_u16len[orig_c];
          if (clen == 0U) continue;
          const uint32_t end_wp = wp_cur + clen;
          if (end_wp > w2_u16) { err_code.store(-25); return; }
          uint32_t wp = wp_cur;
          wp_cur = end_wp;
          const uint16_t init16 = w2_st[wp++];
          uint32_t st0 = init16 & 0xFFU;
          uint32_t st1 = (init16 >> 8) & 0xFFU;
          uint64_t bb = 0;
          int32_t ba = 0;
          for (int p = 0; p < 384; ++p) {
            const size_t r0 = static_cast<size_t>(p) * 2U;
            const size_t r1 = r0 + 1U;
            const tans_v5_table_t* t0 = &qt_w2->bkt[(sc_768[r0] > w2_base) ? 2U : 0U];
            const tans_v5_table_t* t1 = &qt_w2->bkt[(sc_768[r1] > w2_base) ? 2U : 0U];
            nibs_768x16[r0 * 16U + j] = t0->sym_at[st0];
            nibs_768x16[r1 * 16U + j] = t1->sym_at[st1];
            if (p < 383) {
              while (ba < 16 && wp < end_wp) {
                bb |= (static_cast<uint64_t>(w2_st[wp++])) << static_cast<uint32_t>(ba);
                ba += 16;
              }
              uint32_t e0 = t0->lut[st0];
              uint32_t nb0 = (e0 >> 10) & 15U;
              st0 = (e0 & NC16_V5_TABLE_MASK) + (static_cast<uint32_t>(bb) & ((e0 >> 14) & 255U));
              bb >>= nb0; ba -= static_cast<int32_t>(nb0);
              uint32_t e1 = t1->lut[st1];
              uint32_t nb1 = (e1 >> 10) & 15U;
              st1 = (e1 & NC16_V5_TABLE_MASK) + (static_cast<uint32_t>(bb) & ((e1 >> 14) & 255U));
              bb >>= nb1; ba -= static_cast<int32_t>(nb1);
            }
          }
        }
        EmitW2Step16AllRows(step16, nibs_768x16, sc_768, w2_out);
      }
    } else {
      // W2 ROWMAJOR: group g in 0..11 owns 64 rows!
      const size_t g = tid - n_grp;
      const uint32_t* w2_rst = reinterpret_cast<const uint32_t*>(slab_ptr + hdr.w2_col_off_off);
      const uint16_t* w2_orow = reinterpret_cast<const uint16_t*>(slab_ptr + hdr.w2_orig_row_off);
      const uint32_t* w2_gb = reinterpret_cast<const uint32_t*>(slab_ptr + hdr.w2_grp_base_off);
      const size_t pad_na = (n_alive + 3U) & ~3U;
      const size_t k4 = pad_na >> 2;
      const size_t gbase = w2_gb[g];
      uint8_t nib4096[4096];
      for (size_t l = 0; l < 64U; ++l) {
        const size_t sr = g * 64U + l;
        const uint32_t r = w2_orow[sr];
        if (r >= 768U) { err_code.store(-26); return; }
        const uint32_t ps = w2_rst[sr];
        uint32_t st[4] = {ps & 0xFFU, (ps >> 8) & 0xFFU, (ps >> 16) & 0xFFU, (ps >> 24) & 0xFFU};
        const uint8_t* rs = w2_scales.data() + static_cast<size_t>(r) * 128U;
        std::memset(nib4096, 0, sizeof(nib4096));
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
          uint32_t e_q[4];
          for (int lane = 0; lane < 4; ++lane) {
            size_t c = qi * 4U + static_cast<size_t>(lane);
            uint8_t bkt = 0U;
            if (c < n_alive) {
              uint8_t sb = static_cast<uint8_t>(alive_idx[c] >> 5);
              sb_q[lane] = sb;
              last_sb = sb;
              uint8_t eb = (rs[sb] > w2_base) ? 2U : 0U;
              uint8_t sn = (sb == prev_sb) ? prev_seen : 0U;
              bkt = static_cast<uint8_t>(eb | sn);
            }
            const tans_v5_table_t* t = &qt_w2->bkt[bkt];
            uint32_t s = st[lane];
            if (c < n_alive) nib4096[alive_idx[c]] = t->sym_at[s];
            uint32_t e = t->lut[s];
            e_q[lane] = e;
            uint32_t nb = (e >> 10) & 15U;
            uint32_t mk = (e >> 14) & 255U;
            st[lane] = (e & NC16_V5_TABLE_MASK) + (static_cast<uint32_t>(bb) & mk);
            bb >>= nb;
            ba -= static_cast<int32_t>(nb);
          }
          uint8_t next_seen = (last_sb == prev_sb) ? prev_seen : 0U;
          for (int lane = 0; lane < 4; ++lane) {
            size_t c = qi * 4U + static_cast<size_t>(lane);
            if (c < n_alive && sb_q[lane] == last_sb && (e_q[lane] & 256U)) {
              next_seen = 1U;
            }
          }
          prev_sb = last_sb;
          prev_seen = next_seen;
        }
        EmitW2RowToEbs16(r, nib4096, rs, w2_out);
      }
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
        ctx->v5_quad_tables[th.table_id] = std::move(qt);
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
  int io_rc = ctx->uring->ReadBatchBlocking(reqs, nullptr);
  const uint64_t io_ns = NowNs() - t_io0;
  if (io_rc != 0) {
    SetErr("UringWeightProvider::ReadBatchBlocking failed rc=" + std::to_string(io_rc));
    return -5;
  }

  const uint64_t t_rp0 = NowNs();
  for (const auto& it : items) {
    int rc = nc16_repack_slab_mt(handle, staging + it.buf_offset, it.slab_bytes,
                                 w1_ebs8_outs[it.orig_idx], w2_ebs16_outs[it.orig_idx]);
    if (rc != 0) return rc;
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

}  // extern "C"
