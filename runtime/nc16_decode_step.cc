// Copyright 2026 NemoChonk-16G Contributors
// Full C++20 72-sublayer decode token step for NemoChonk-Nano-95B-A7B (16 GiB).

#include "nc16_decode_step.h"

#include <errno.h>
#include <fcntl.h>
#include <immintrin.h>
#include <math.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "loom_gpu_hal.h"
#include "nc16_format.h"
#include "rls_cache.h"
#include "ssd_kv_pager.h"
#include "uring_provider.h"

namespace {

thread_local std::string g_decode_error;

void SetDecodeError(const std::string& msg) { g_decode_error = msg; }

inline uint64_t NowUs() {
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::microseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

inline uint64_t F32ToU64(float v) {
  uint32_t u = 0;
  std::memcpy(&u, &v, sizeof(u));
  return static_cast<uint64_t>(u);
}

inline uint64_t I32ToU64(int32_t v) {
  return static_cast<uint64_t>(static_cast<uint32_t>(v));
}

inline float Bf16RoundF32(float x) {
  uint32_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  uint32_t lsb = (u >> 16) & 1u;
  u = (u + 0x7FFFu + lsb) & 0xFFFF0000u;
  float r = 0.0f;
  std::memcpy(&r, &u, sizeof(r));
  return r;
}

inline uint16_t F32ToFp16(float x) {
#if defined(__F16C__)
  __m128 v = _mm_set_ss(x);
  __m128i h = _mm_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT);
  return static_cast<uint16_t>(_mm_extract_epi16(h, 0));
#else
  uint32_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  uint32_t sign = (u >> 16) & 0x8000u;
  int32_t exp = static_cast<int32_t>((u >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = u & 0x7FFFFFu;
  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    mant |= 0x800000u;
    uint32_t shift = static_cast<uint32_t>(14 - exp);
    uint32_t half = 1u << (shift - 1);
    uint32_t rem = mant & ((1u << shift) - 1);
    uint32_t m = mant >> shift;
    if (rem > half || (rem == half && (m & 1u))) m++;
    return static_cast<uint16_t>(sign | m);
  }
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
  uint32_t round_bit = (mant >> 12) & 1u;
  uint32_t sticky = (mant & 0xFFFu) != 0 ? 1u : 0u;
  uint32_t m = mant >> 13;
  if (round_bit && (sticky || (m & 1u))) {
    m++;
    if (m >= 1024u) {
      m = 0;
      exp++;
      if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    }
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | m);
#endif
}

inline float Fp16ToF32(uint16_t h) {
#if defined(__F16C__)
  __m128i v = _mm_cvtsi32_si128(static_cast<int>(h));
  return _mm_cvtss_f32(_mm_cvtph_ps(v));
#else
  uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
  uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
  uint32_t mant = static_cast<uint32_t>(h) & 0x3FFu;
  uint32_t u = 0;
  if (exp == 0) {
    if (mant == 0) {
      u = sign;
    } else {
      int e = -14;
      while ((mant & 0x400u) == 0) {
        mant <<= 1;
        e--;
      }
      mant &= 0x3FFu;
      u = sign | (static_cast<uint32_t>(e + 127) << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    u = sign | 0x7F800000u | (mant << 13);
  } else {
    u = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
#endif
}

// Exact IEEE-style E4M3FN byte pack/unpack matching engine/model_engine.py.
inline uint8_t F32ToE4M3(float x) {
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

void PackFp8E4M3Kv(const float* k256, const float* v256, uint8_t* out512) {
  for (int i = 0; i < 256; ++i) out512[i] = F32ToE4M3(k256[i]);
  for (int i = 0; i < 256; ++i) out512[256 + i] = F32ToE4M3(v256[i]);
}

void BuildE4M3Lut(float lut[256]) {
  for (int b = 0; b < 256; ++b) {
    float s = (b & 0x80) ? -1.0f : 1.0f;
    int e = (b >> 3) & 0xF;
    int m = b & 0x7;
    if (e == 0) {
      lut[b] = s * (static_cast<float>(m) / 512.0f);
    } else if (e == 15 && m == 7) {
      lut[b] = std::copysign(std::numeric_limits<float>::quiet_NaN(), s);
    } else {
      lut[b] = s * (1.0f + static_cast<float>(m) / 8.0f) * ldexpf(1.0f, e - 7);
    }
  }
}

struct CsCacheHeader {
  char magic[8];  // "NC16CS01"
  uint32_t vocab_size;
  uint32_t k_dim;
  uint32_t output_crc32;
  uint32_t reserved0;
  uint64_t q4_nib_bytes;
  uint64_t q4_scale_bytes;
  uint64_t rad_bytes;
  uint64_t reserved1[2];
};
static_assert(sizeof(CsCacheHeader) == 64, "CsCacheHeader must be 64 B");

struct SlotDispatchInfo {
  int32_t slot_k;
  int32_t slab_slot;
  int32_t item_id;
  nc16_expert_slab_hdr_t hdr;
};

struct MissReqInfo {
  int32_t slot_k;
  int32_t slab_slot;
  int32_t item_id;
  uint64_t file_offset;
  uint32_t slab_bytes;
};

struct PendingDsaKv {
  int32_t dsa_idx;
  int32_t token_pos;
  int32_t slot_pos;
};

struct DecodeContext {
  // Runtime handles
  void* hal = nullptr;
  nc16::UringWeightProvider* uring = nullptr;
  nc16::UnifiedExpertCache* cache = nullptr;
  nc16::OnlineGeometricRls* rls = nullptr;
  nc16::SsdKvPager* kv_pager = nullptr;

  // Buffers & host pointers
  void* dense_buf = nullptr;
  uint8_t* dense_host = nullptr;
  void* param_f32_buf = nullptr;
  uint8_t* param_f32_host = nullptr;
  void* slab_pool_buf = nullptr;
  uint8_t* slab_pool_host = nullptr;
  void* ws_buf = nullptr;
  uint8_t* ws_host = nullptr;
  void* gdp_state_buf = nullptr;
  void* dsa_hot_kv_buf = nullptr;
  float* dsa_hot_kv_host = nullptr;
  void* ablit_buf = nullptr;

  // Cauchy-Schwarz lm_head index buffer (397 MiB)
  void* cs_buf = nullptr;
  uint8_t* cs_host = nullptr;
  uint64_t cs_q4_nib_off = 0;
  uint64_t cs_q4_nib_len = 0;
  uint64_t cs_q4_scale_off = 0;
  uint64_t cs_q4_scale_len = 0;
  uint64_t cs_rad_off = 0;
  uint64_t cs_rad_len = 0;
  bool cs_ready = false;

  // Slab pool & fast O(1) slot allocator
  uint64_t slab_slot_bytes = 0;
  uint32_t slab_num_slots = 0;
  bool slab_direct_io_safe = false;
  std::vector<int32_t> free_slots;
  std::vector<int32_t> deferred_free_slots;
  std::vector<int32_t> item_to_slot;
  std::vector<nc16_expert_slab_hdr_t> item_hdrs;
  nc16::AlignedSlabPool fallback_bounce;
  int32_t global_cache_tok = 0;

  // Embedding & model geometry
  uint64_t embed_offset = 0;
  uint32_t embed_rows = 0;
  uint32_t embed_cols = 0;
  uint32_t embed_row_stride = 0;
  uint32_t dim = 3072;
  uint32_t vocab_size = 262144;
  uint32_t n_moe_layers = 28;
  uint32_t n_experts = 512;
  uint32_t topk = 10;
  uint32_t expert_latent_dim = 768;
  uint32_t shared_hidden_dim = 4096;
  uint32_t dense_ffn_dim = 12288;
  uint32_t n_dsa_layers = 8;
  uint32_t dsa_topk = 2048;
  uint32_t max_hot_kv_tokens = 4096;
  uint32_t cs_max_surv = 16384;
  uint32_t cs_n_shards = 256;
  float rms_eps = 1e-5f;
  float clamp_relu2 = 16.0f;
  float route_scale = 3.16f;

  nc16_buf_slice_t kvalues_mxfp4 = {};
  nc16_buf_slice_t slot_id_zero = {};
  float ablit_alpha = 1.0f;
  float ablit_tau = 0.0f;
  int32_t ablit_norm_preserve = 1;

  uint64_t lut_offs[128] = {};
  uint8_t lut_valid[128] = {};
  nc16_gdp_state_offs_t gdp_offs[32] = {};
  nc16_decode_kernels_t kernels = {};
  nc16_ws_layout_t ws = {};

  std::vector<nc16_block_desc_t> blocks;
  std::vector<nc16_expert_toc_entry_t> expert_toc;
  std::vector<int32_t> expert_map;  // [moe_idx * n_experts + expert_idx] -> item_id

  nc16_buf_slice_t final_read_logit = {};
  nc16_buf_slice_t final_norm_w = {};
  nc16_dense_lin_desc_t output_weight = {};
  uint32_t output_weight_crc32 = 0;

  // Scratch host vectors (allocated once at init, 0 per-token allocs!)
  std::vector<uint16_t> embed_bf16_scratch;
  std::vector<float> pred_all_buf;
  std::vector<int32_t> evicted_scratch;
  std::vector<nc16::SlabReadRequest> uring_reqs_scratch;
  std::vector<nc16::SlabReadCompletion> uring_comps_scratch;
  std::vector<PendingDsaKv> pending_dsa_kv;
  std::vector<uint8_t> dsa_page_tmp;
  float e4m3_lut[256] = {};

  // Performance counters
  nc16_decode_perf_stats_t perf = {};

  // Helpers
  inline float* WsF32(const nc16_buf_slice_t& s) {
    return reinterpret_cast<float*>(ws_host + s.off);
  }
  inline int32_t* WsI32(const nc16_buf_slice_t& s) {
    return reinterpret_cast<int32_t*>(ws_host + s.off);
  }
  inline uint64_t DsaLayerBytes() const {
    return static_cast<uint64_t>(max_hot_kv_tokens) * 256ULL * sizeof(float);
  }
  inline uint64_t DsaHotKOff(int32_t dsa_idx) const {
    return static_cast<uint64_t>(dsa_idx) * 2ULL * DsaLayerBytes();
  }
  inline uint64_t DsaHotVOff(int32_t dsa_idx) const {
    return (static_cast<uint64_t>(dsa_idx) * 2ULL + 1ULL) * DsaLayerBytes();
  }

  int Dispatch(void* kernel, uint32_t gx, uint32_t gy, uint32_t gz,
               const uint64_t* scalars, uint32_t n_scalars, void* const* bufs,
               const uint64_t* offs, const uint64_t* lens, uint32_t n_bufs,
               int barrier_after) {
    int rc = nc16_hal_batch_dispatch(hal, kernel, gx, gy, gz, scalars,
                                     n_scalars, bufs, offs, lens, n_bufs,
                                     barrier_after);
    if (rc != 0) {
      SetDecodeError(std::string("nc16_hal_batch_dispatch failed: ") +
                     nc16_hal_last_error());
    }
    return rc;
  }

  int SubmitAsync(uint64_t* out_sig, bool device_only = false) {
    perf.gpu_submits++;
    int rc = device_only ? nc16_hal_batch_submit_device_only(hal, out_sig)
                         : nc16_hal_batch_submit_async(hal, out_sig);
    if (rc != 0) {
      SetDecodeError(std::string("nc16_hal_batch_submit_async failed: ") +
                     nc16_hal_last_error());
    }
    return rc;
  }

  int WaitSignal(uint64_t sig) {
    if (sig == 0) return 0;
    const uint64_t t0 = NowUs();
    perf.gpu_waits++;
    int rc = nc16_hal_wait(hal, sig);
    perf.gpu_wait_us += (NowUs() - t0);
    if (rc != 0) {
      SetDecodeError(std::string("nc16_hal_wait failed: ") +
                     nc16_hal_last_error());
    }
    return rc;
  }

  void FlushPendingDsaKv() {
    if (!deferred_free_slots.empty()) {
      for (int32_t s : deferred_free_slots) free_slots.push_back(s);
      deferred_free_slots.clear();
    }
    if (pending_dsa_kv.empty() || !kv_pager || !dsa_hot_kv_host) return;
    uint8_t fp8[512];
    const uint64_t layer_floats =
        static_cast<uint64_t>(max_hot_kv_tokens) * 256ULL;
    for (const auto& p : pending_dsa_kv) {
      const float* k_ptr = dsa_hot_kv_host +
                           (static_cast<uint64_t>(p.dsa_idx) * 2ULL) * layer_floats +
                           static_cast<uint64_t>(p.slot_pos) * 256ULL;
      const float* v_ptr = dsa_hot_kv_host +
                           (static_cast<uint64_t>(p.dsa_idx) * 2ULL + 1ULL) * layer_floats +
                           static_cast<uint64_t>(p.slot_pos) * 256ULL;
      PackFp8E4M3Kv(k_ptr, v_ptr, fp8);
      kv_pager->AppendTokenKv(static_cast<uint32_t>(p.dsa_idx),
                              static_cast<uint32_t>(p.token_pos), fp8);
    }
    pending_dsa_kv.clear();
  }

  int DispatchDenseLinear(const nc16_dense_lin_desc_t& d,
                          const nc16_buf_slice_t& x_ws,
                          const nc16_buf_slice_t& y_ws, int32_t add_flag,
                          int barrier_after) {
    if (d.table_id >= 128 || !lut_valid[d.table_id]) {
      SetDecodeError("invalid table_id in dense linear");
      return -1;
    }
    const uint64_t lut_off = lut_offs[d.table_id];
    const uint64_t stream_words = d.s1_len / 4ULL;

    if (d.codec == NC16_CODEC_BF16_TANS_W64) {
      const uint32_t gx = (d.n_out + 63u) / 64u;
      const uint64_t sc[4] = {d.n_out, d.k_in, stream_words, I32ToU64(add_flag)};
      void* const bufs[6] = {ws_buf, dense_buf, dense_buf,
                             dense_buf, dense_buf, ws_buf};
      const uint64_t offs[6] = {x_ws.off, lut_off, d.s0_off,
                                d.s1_off, d.s2_off, y_ws.off};
      const uint64_t lens[6] = {x_ws.len, 4096ULL, d.s0_len,
                                d.s1_len, d.s2_len, y_ws.len};
      return Dispatch(kernels.tans_bf16_gemv, gx, 1, 1, sc, 4, bufs, offs, lens,
                      6, barrier_after);
    } else if (d.codec == NC16_CODEC_BF16_W2_ZSKIP) {
      const uint32_t n_tiles = d.n_out / 768u;
      const uint32_t k_split = 32u;
      const uint64_t sc1[2] = {d.k_in, stream_words};
      void* const b1[6] = {ws_buf, dense_buf, dense_buf,
                           dense_buf, dense_buf, ws_buf};
      const uint64_t o1[6] = {x_ws.off, lut_off, d.s0_off,
                              d.s1_off, d.s2_off, ws.zskip_partial.off};
      const uint64_t l1[6] = {x_ws.len, 4096ULL, d.s0_len,
                              d.s1_len, d.s2_len, ws.zskip_partial.len};
      int rc = Dispatch(kernels.tans_bf16_w2_zskip, n_tiles, k_split, 1, sc1, 2,
                        b1, o1, l1, 6, /*barrier_after=*/1);
      if (rc != 0) return rc;
      const uint32_t wg_c = (d.n_out + 255u) / 256u;
      const uint64_t sc2[3] = {d.n_out, k_split, I32ToU64(add_flag)};
      void* const b2[2] = {ws_buf, ws_buf};
      const uint64_t o2[2] = {ws.zskip_partial.off, y_ws.off};
      const uint64_t l2[2] = {ws.zskip_partial.len, y_ws.len};
      return Dispatch(kernels.tans_bf16_w2_zskip_combine, wg_c, 1, 1, sc2, 3,
                      b2, o2, l2, 2, barrier_after);
    }
    SetDecodeError("unsupported dense codec");
    return -1;
  }

  int DispatchReadStreamsRmsNorm(const nc16_buf_slice_t& read_logit,
                                 const nc16_buf_slice_t& norm_w,
                                 const nc16_buf_slice_t& out_ws,
                                 int barrier_after) {
    const uint64_t sc[2] = {dim, F32ToU64(rms_eps)};
    void* const bufs[4] = {ws_buf, param_f32_buf, dense_buf, ws_buf};
    const uint64_t offs[4] = {ws.streams.off, read_logit.off, norm_w.off,
                              out_ws.off};
    const uint64_t lens[4] = {ws.streams.len, read_logit.len, norm_w.len,
                              out_ws.len};
    return Dispatch(kernels.read_streams_rmsnorm, 1, 1, 1, sc, 2, bufs, offs,
                    lens, 4, barrier_after);
  }

  int DispatchWriteStreams(const nc16_buf_slice_t& write_logit,
                           const nc16_buf_slice_t& ret_logit,
                           int barrier_after) {
    const uint32_t gx = (dim + 255u) / 256u;
    const uint64_t sc[1] = {dim};
    void* const bufs[4] = {ws_buf, ws_buf, param_f32_buf, param_f32_buf};
    const uint64_t offs[4] = {ws.streams.off, ws.upd.off, write_logit.off,
                              ret_logit.off};
    const uint64_t lens[4] = {ws.streams.len, ws.upd.len, write_logit.len,
                              ret_logit.len};
    return Dispatch(kernels.write_streams, gx, 1, 1, sc, 1, bufs, offs, lens, 4,
                    barrier_after);
  }

  int DispatchMaybeAbliterate(const nc16_block_desc_t& b, int32_t abliterate) {
    if (!abliterate || !ablit_buf || b.ablit_rank <= 0 ||
        b.ablit_slice.len == 0) {
      return 0;
    }
    const uint64_t sc[6] = {dim,
                            static_cast<uint64_t>(b.ablit_rank),
                            I32ToU64(1),
                            I32ToU64(ablit_norm_preserve ? 1 : 0),
                            F32ToU64(ablit_alpha),
                            F32ToU64(ablit_tau)};
    void* const bufs[2] = {ws_buf, ablit_buf};
    const uint64_t offs[2] = {ws.streams.off, b.ablit_slice.off};
    const uint64_t lens[2] = {ws.streams.len, b.ablit_slice.len};
    return Dispatch(kernels.abliterate, 3, 1, 1, sc, 6, bufs, offs, lens, 2, 1);
  }

  int DispatchGdpMixer(const nc16_block_desc_t& b,
                       const nc16_buf_slice_t& x_ws,
                       const nc16_buf_slice_t& upd_ws) {
    if (DispatchDenseLinear(b.gdp_wo_gate, x_ws, ws.gdp_gate, 0, 0) != 0)
      return -1;
    if (DispatchDenseLinear(b.gdp_wv, x_ws, ws.gdp_v, 0, 0) != 0) return -1;
    if (DispatchDenseLinear(b.gdp_wk, x_ws, ws.gdp_k, 0, 0) != 0) return -1;
    if (DispatchDenseLinear(b.gdp_wq, x_ws, ws.gdp_q, 0, 0) != 0) return -1;
    if (DispatchDenseLinear(b.gdp_w_beta, x_ws, ws.gdp_beta, 0, 0) != 0)
      return -1;
    if (DispatchDenseLinear(b.gdp_w_decay, x_ws, ws.gdp_decay, 0, 1) != 0)
      return -1;

    const auto& go = gdp_offs[b.gdp_idx];
    void* const bufs[17] = {
        ws_buf,        ws_buf,        ws_buf,        ws_buf,
        ws_buf,        ws_buf,        dense_buf,     dense_buf,
        dense_buf,     gdp_state_buf, gdp_state_buf, gdp_state_buf,
        param_f32_buf, param_f32_buf, dense_buf,     gdp_state_buf,
        ws_buf};
    const uint64_t offs[17] = {
        ws.gdp_gate.off,   ws.gdp_v.off,      ws.gdp_k.off,
        ws.gdp_q.off,      ws.gdp_beta.off,   ws.gdp_decay.off,
        b.gdp_v_conv1d.off, b.gdp_k_conv1d.off, b.gdp_q_conv1d.off,
        go.cv.off,         go.ck.off,         go.cq.off,
        b.gdp_a_log.off,   b.gdp_dt_bias.off, b.gdp_o_norm.off,
        go.s.off,          ws.gdp_y.off};
    const uint64_t lens[17] = {
        ws.gdp_gate.len,   ws.gdp_v.len,      ws.gdp_k.len,
        ws.gdp_q.len,      ws.gdp_beta.len,   ws.gdp_decay.len,
        b.gdp_v_conv1d.len, b.gdp_k_conv1d.len, b.gdp_q_conv1d.len,
        go.cv.len,         go.ck.len,         go.cq.len,
        b.gdp_a_log.len,   b.gdp_dt_bias.len, b.gdp_o_norm.len,
        go.s.len,          ws.gdp_y.len};
    if (Dispatch(kernels.gdp_step, 24, 1, 1, nullptr, 0, bufs, offs, lens, 17,
                 1) != 0)
      return -1;
    return DispatchDenseLinear(b.gdp_wo, ws.gdp_y, upd_ws, 0, 1);
  }

  // Runs DSA mixer. Fast path (token_pos < dsa_topk) is 100% GPU with 0 waits!
  int DispatchDsaMixer(const nc16_block_desc_t& b, int32_t token_pos,
                       const nc16_buf_slice_t& x_ws,
                       const nc16_buf_slice_t& upd_ws) {
    if (DispatchDenseLinear(b.dsa_wq, x_ws, ws.dsa_q, 0, 0) != 0) return -1;
    if (DispatchDenseLinear(b.dsa_wk, x_ws, ws.dsa_k, 0, 0) != 0) return -1;
    if (DispatchDenseLinear(b.dsa_wv, x_ws, ws.dsa_v, 0, 1) != 0) return -1;

    const int32_t dsa_idx = b.dsa_idx;
    const uint32_t n_total = static_cast<uint32_t>(token_pos + 1);
    const uint64_t hk_off = DsaHotKOff(dsa_idx);
    const uint64_t hv_off = DsaHotVOff(dsa_idx);
    const uint64_t layer_bytes = DsaLayerBytes();

    if (n_total <= dsa_topk && n_total <= max_hot_kv_tokens &&
        kernels.dsa_kv_append_bf16 != nullptr) {
      // Zero-stall GPU hot-KV append + direct attention over unified hot ring!
      const uint64_t app_sc[2] = {static_cast<uint64_t>(token_pos),
                                  static_cast<uint64_t>(max_hot_kv_tokens)};
      void* const app_bufs[4] = {ws_buf, ws_buf, dsa_hot_kv_buf,
                                 dsa_hot_kv_buf};
      const uint64_t app_offs[4] = {ws.dsa_k.off, ws.dsa_v.off, hk_off, hv_off};
      const uint64_t app_lens[4] = {ws.dsa_k.len, ws.dsa_v.len, layer_bytes,
                                    layer_bytes};
      if (Dispatch(kernels.dsa_kv_append_bf16, 1, 1, 1, app_sc, 2, app_bufs,
                   app_offs, app_lens, 4, 1) != 0)
        return -1;

      const uint64_t n_ctx_bytes = static_cast<uint64_t>(n_total) * 256ULL * 4ULL;
      const uint64_t dec_sc[1] = {static_cast<uint64_t>(n_total)};
      void* const dec_bufs[4] = {ws_buf, dsa_hot_kv_buf, dsa_hot_kv_buf,
                                 ws_buf};
      const uint64_t dec_offs[4] = {ws.dsa_q.off, hk_off, hv_off, ws.dsa_o.off};
      const uint64_t dec_lens[4] = {ws.dsa_q.len, n_ctx_bytes, n_ctx_bytes,
                                    ws.dsa_o.len};
      if (Dispatch(kernels.dsa_decode, 16, 1, 1, dec_sc, 1, dec_bufs, dec_offs,
                   dec_lens, 4, 1) != 0)
        return -1;

      pending_dsa_kv.push_back({dsa_idx, token_pos, token_pos});
      return DispatchDenseLinear(b.dsa_wo, ws.dsa_o, upd_ws, 0, 1);
    }

    // Long-context path (> 2048 tokens): sync, update hot ring + SsdKvPager,
    // gather top-2048 window into ws.dsa_k_ctx/dsa_v_ctx, then dispatch decode.
    uint64_t sig = 0;
    if (SubmitAsync(&sig) != 0) return -1;
    if (WaitSignal(sig) != 0) return -1;
    FlushPendingDsaKv();

    const float* k_raw = WsF32(ws.dsa_k);
    const float* v_raw = WsF32(ws.dsa_v);
    float k_new[256], v_new[256];
    for (int i = 0; i < 256; ++i) {
      k_new[i] = Bf16RoundF32(k_raw[i]);
      v_new[i] = Bf16RoundF32(v_raw[i]);
    }
    if (kv_pager) {
      uint8_t fp8[512];
      PackFp8E4M3Kv(k_new, v_new, fp8);
      kv_pager->AppendTokenKv(static_cast<uint32_t>(dsa_idx),
                              static_cast<uint32_t>(token_pos), fp8);
    }
    const uint32_t slot_pos = static_cast<uint32_t>(token_pos) % max_hot_kv_tokens;
    const uint64_t layer_floats =
        static_cast<uint64_t>(max_hot_kv_tokens) * 256ULL;
    float* hot_k_layer =
        dsa_hot_kv_host + (static_cast<uint64_t>(dsa_idx) * 2ULL) * layer_floats;
    float* hot_v_layer =
        dsa_hot_kv_host + (static_cast<uint64_t>(dsa_idx) * 2ULL + 1ULL) * layer_floats;
    std::memcpy(hot_k_layer + static_cast<uint64_t>(slot_pos) * 256ULL, k_new,
                256 * sizeof(float));
    std::memcpy(hot_v_layer + static_cast<uint64_t>(slot_pos) * 256ULL, v_new,
                256 * sizeof(float));

    const uint32_t n_ctx = std::min(n_total, dsa_topk);
    const uint32_t start = n_total - n_ctx;
    float* k_ctx = WsF32(ws.dsa_k_ctx);
    float* v_ctx = WsF32(ws.dsa_v_ctx);
    std::vector<uint32_t> cold_tokens;
    std::vector<uint32_t> cold_slots;
    for (uint32_t j = 0; j < n_ctx; ++j) {
      const uint32_t tp = start + j;
      if (n_total - tp <= max_hot_kv_tokens) {
        const uint32_t sp = tp % max_hot_kv_tokens;
        std::memcpy(k_ctx + static_cast<uint64_t>(j) * 256ULL,
                    hot_k_layer + static_cast<uint64_t>(sp) * 256ULL,
                    256 * sizeof(float));
        std::memcpy(v_ctx + static_cast<uint64_t>(j) * 256ULL,
                    hot_v_layer + static_cast<uint64_t>(sp) * 256ULL,
                    256 * sizeof(float));
      } else if (kv_pager) {
        cold_tokens.push_back(tp);
        cold_slots.push_back(j);
      }
    }
    if (!cold_tokens.empty() && kv_pager) {
      const size_t n_cold = cold_tokens.size();
      if (dsa_page_tmp.size() < n_cold * 512ULL) {
        dsa_page_tmp.resize(n_cold * 512ULL);
      }
      // Single deduplicated, 4096B-aligned batched O_DIRECT GatherTopKTokens call!
      if (kv_pager->GatherTopKTokens(static_cast<uint32_t>(dsa_idx),
                                     cold_tokens.data(),
                                     static_cast<uint32_t>(n_cold),
                                     dsa_page_tmp.data()) != 0) {
        SetDecodeError("kv_pager->GatherTopKTokens failed");
        return -1;
      }
      for (size_t ci = 0; ci < n_cold; ++ci) {
        const uint8_t* src = dsa_page_tmp.data() + ci * 512ULL;
        const uint32_t j = cold_slots[ci];
        float* kd = k_ctx + static_cast<uint64_t>(j) * 256ULL;
        float* vd = v_ctx + static_cast<uint64_t>(j) * 256ULL;
        for (int c = 0; c < 256; ++c) {
          kd[c] = e4m3_lut[src[c]];
          vd[c] = e4m3_lut[src[256 + c]];
        }
      }
    }

    if (nc16_hal_batch_begin(hal) != 0) {
      SetDecodeError(std::string("batch_begin after dsa gather failed: ") +
                     nc16_hal_last_error());
      return -1;
    }
    const uint64_t n_ctx_bytes = static_cast<uint64_t>(n_ctx) * 256ULL * 4ULL;
    const uint64_t dec_sc[1] = {static_cast<uint64_t>(n_ctx)};
    void* const dec_bufs[4] = {ws_buf, ws_buf, ws_buf, ws_buf};
    const uint64_t dec_offs[4] = {ws.dsa_q.off, ws.dsa_k_ctx.off,
                                  ws.dsa_v_ctx.off, ws.dsa_o.off};
    const uint64_t dec_lens[4] = {ws.dsa_q.len, n_ctx_bytes, n_ctx_bytes,
                                  ws.dsa_o.len};
    if (Dispatch(kernels.dsa_decode, 16, 1, 1, dec_sc, 1, dec_bufs, dec_offs,
                 dec_lens, 4, 1) != 0)
      return -1;
    return DispatchDenseLinear(b.dsa_wo, ws.dsa_o, upd_ws, 0, 1);
  }

  inline bool UseCompactMoe(const nc16_expert_slab_hdr_t& hdr) const {
    return kernels.tans_mxfp4_w1_act_compact != nullptr &&
           kernels.tans_mxfp4_w2_raw_compact != nullptr &&
           ws.chunk_cnt.len > 0 && ws.chunk_col.len > 0 &&
           ws.chunk_val.len > 0 && (hdr.flags & NC16_SLAB_FLAG_W2_RAW_KM) != 0;
  }

  // Writes w1_desc and w2_desc (64B-strided per slot_k -> 0 false sharing!).
  // Dispatches w1_act_compact (or w1_act fallback) for all experts in `subset`.
  int DispatchMoeExpertsW1(const SlotDispatchInfo* subset, uint32_t count,
                           int barrier_after_last) {
    if (count == 0) return 0;
    const uint64_t desc_stride = (ws.w1_desc.len >= 10ULL * 64ULL) ? 64ULL : 32ULL;
    for (uint32_t idx = 0; idx < count; ++idx) {
      const auto& si = subset[idx];
      const uint64_t s_base = static_cast<uint64_t>(si.slab_slot) * slab_slot_bytes;
      const uint32_t na = si.hdr.n_alive;
      const uint16_t tbl = si.hdr.tbl_w1_nib;
      if (tbl >= 128 || !lut_valid[tbl]) {
        SetDecodeError("invalid expert tbl_w1_nib");
        return -1;
      }
      const uint64_t desc_off = ws.w1_desc.off + static_cast<uint64_t>(si.slot_k) * desc_stride;
      int32_t* dptr = reinterpret_cast<int32_t*>(ws_host + desc_off);
      dptr[0] = static_cast<int32_t>(na);
      dptr[1] = 0;
      dptr[2] = 0;
      dptr[3] = static_cast<int32_t>(si.hdr.w1_base_e8m0);
      dptr[4] = 0;
      dptr[5] = 0;
      dptr[6] = 0;
      dptr[7] = 1;

      const uint64_t sc[3] = {1ULL, static_cast<uint64_t>(na),
                              static_cast<uint64_t>(si.hdr.w1_stream_len / 4u)};
      const int bar = (idx + 1 == count) ? barrier_after_last : 0;
      if (UseCompactMoe(si.hdr)) {
        void* const bufs[9] = {ws_buf,        param_f32_buf, ws_buf,
                               dense_buf,     slab_pool_buf, slab_pool_buf,
                               ws_buf,        ws_buf,        ws_buf};
        const uint64_t offs[9] = {
            ws.h_lat.off,
            slot_id_zero.off,
            desc_off,
            lut_offs[tbl],
            s_base + si.hdr.w1_meta_off,
            s_base + si.hdr.w1_stream_off,
            ws.chunk_cnt.off + static_cast<uint64_t>(si.slot_k) * 32ULL * 4ULL,
            ws.chunk_col.off + static_cast<uint64_t>(si.slot_k) * 4096ULL * 4ULL,
            ws.chunk_val.off + static_cast<uint64_t>(si.slot_k) * 4096ULL * 4ULL};
        const uint64_t lens[9] = {ws.h_lat.len,
                                  slot_id_zero.len,
                                  32ULL,
                                  4096ULL,
                                  si.hdr.w1_meta_len,
                                  si.hdr.w1_stream_len,
                                  32ULL * 4ULL,
                                  4096ULL * 4ULL,
                                  4096ULL * 4ULL};
        if (Dispatch(kernels.tans_mxfp4_w1_act_compact, 32, 1, 1, sc, 3, bufs,
                     offs, lens, 9, bar) != 0)
          return -1;
      } else {
        // Fallback path requires h_act[slot_k] zeroed (dead rows skipped by w1_act).
        std::memset(ws_host + ws.h_act.off +
                        static_cast<uint64_t>(si.slot_k) * 4096ULL * 4ULL,
                    0, 4096ULL * 4ULL);
        void* const bufs[7] = {ws_buf, param_f32_buf, ws_buf, dense_buf,
                               slab_pool_buf, slab_pool_buf, ws_buf};
        const uint64_t offs[7] = {
            ws.h_lat.off,
            slot_id_zero.off,
            desc_off,
            lut_offs[tbl],
            s_base + si.hdr.w1_meta_off,
            s_base + si.hdr.w1_stream_off,
            ws.h_act.off + static_cast<uint64_t>(si.slot_k) * 4096ULL * 4ULL};
        const uint64_t lens[7] = {ws.h_lat.len,
                                  slot_id_zero.len,
                                  32ULL,
                                  4096ULL,
                                  si.hdr.w1_meta_len,
                                  si.hdr.w1_stream_len,
                                  4096ULL * 4ULL};
        if (Dispatch(kernels.tans_mxfp4_w1_act, 32, 1, 1, sc, 3, bufs, offs,
                     lens, 7, bar) != 0)
          return -1;
      }
    }
    return 0;
  }

  int DispatchMoeExpertsW2(const SlotDispatchInfo* subset, uint32_t count,
                           int barrier_after_last) {
    if (count == 0) return 0;
    const uint64_t desc_stride = (ws.w2_desc.len >= 10ULL * 64ULL) ? 64ULL : 32ULL;
    for (uint32_t idx = 0; idx < count; ++idx) {
      const auto& si = subset[idx];
      const uint64_t s_base = static_cast<uint64_t>(si.slab_slot) * slab_slot_bytes;
      const uint64_t desc_off = ws.w2_desc.off + static_cast<uint64_t>(si.slot_k) * desc_stride;
      int32_t* dptr = reinterpret_cast<int32_t*>(ws_host + desc_off);
      dptr[0] = 4096;
      dptr[1] = dptr[2] = dptr[3] = dptr[4] = dptr[5] = dptr[6] = dptr[7] = 0;
      const int bar = (idx + 1 == count) ? barrier_after_last : 0;

      if (UseCompactMoe(si.hdr)) {
        const uint64_t sc[3] = {1ULL, 4096ULL,
                                static_cast<uint64_t>(si.hdr.w2_stream_len)};
        void* const bufs[10] = {ws_buf,        ws_buf,        ws_buf,
                                param_f32_buf, ws_buf,        ws_buf,
                                param_f32_buf, slab_pool_buf, slab_pool_buf,
                                ws_buf};
        const uint64_t offs[10] = {
            ws.chunk_cnt.off + static_cast<uint64_t>(si.slot_k) * 32ULL * 4ULL,
            ws.chunk_col.off + static_cast<uint64_t>(si.slot_k) * 4096ULL * 4ULL,
            ws.chunk_val.off + static_cast<uint64_t>(si.slot_k) * 4096ULL * 4ULL,
            slot_id_zero.off,
            ws.top_w.off + static_cast<uint64_t>(si.slot_k) * 4ULL,
            desc_off,
            kvalues_mxfp4.off,
            s_base + si.hdr.w2_scales_off,
            s_base + si.hdr.w2_stream_off,
            ws.slot_out.off +
                static_cast<uint64_t>(si.slot_k) * 32ULL * 768ULL * 4ULL};
        const uint64_t lens[10] = {32ULL * 4ULL,
                                   4096ULL * 4ULL,
                                   4096ULL * 4ULL,
                                   slot_id_zero.len,
                                   4ULL,
                                   32ULL,
                                   kvalues_mxfp4.len,
                                   si.hdr.w2_scales_len,
                                   si.hdr.w2_stream_len,
                                   32ULL * 768ULL * 4ULL};
        if (Dispatch(kernels.tans_mxfp4_w2_raw_compact, 32, 1, 1, sc, 3, bufs,
                     offs, lens, 10, bar) != 0)
          return -1;
      } else if (si.hdr.flags & NC16_SLAB_FLAG_W2_RAW_KM) {
        const uint64_t sc[4] = {1ULL, 128ULL, 4096ULL,
                                static_cast<uint64_t>(si.hdr.w2_stream_len)};
        void* const bufs[9] = {ws_buf,        param_f32_buf, ws_buf,
                               ws_buf,        param_f32_buf, slab_pool_buf,
                               slab_pool_buf, slab_pool_buf, ws_buf};
        const uint64_t offs[9] = {
            ws.h_act.off + static_cast<uint64_t>(si.slot_k) * 4096ULL * 4ULL,
            slot_id_zero.off,
            ws.top_w.off + static_cast<uint64_t>(si.slot_k) * 4ULL,
            desc_off,
            kvalues_mxfp4.off,
            s_base + si.hdr.w2_scales_off,
            s_base + si.hdr.w2_col_off_off,
            s_base + si.hdr.w2_stream_off,
            ws.slot_out.off +
                static_cast<uint64_t>(si.slot_k) * 32ULL * 768ULL * 4ULL};
        const uint64_t lens[9] = {4096ULL * 4ULL,
                                  slot_id_zero.len,
                                  4ULL,
                                  32ULL,
                                  kvalues_mxfp4.len,
                                  si.hdr.w2_scales_len,
                                  si.hdr.w2_col_off_len,
                                  si.hdr.w2_stream_len,
                                  32ULL * 768ULL * 4ULL};
        if (Dispatch(kernels.tans_mxfp4_w2_raw_zskip, 32, 1, 1, sc, 4, bufs,
                     offs, lens, 9, bar) != 0)
          return -1;
      } else if (si.hdr.flags & NC16_SLAB_FLAG_W2_ZSKIP) {
        const uint16_t tbl = si.hdr.tbl_w2_nib;
        if (tbl >= 128 || !lut_valid[tbl]) {
          SetDecodeError("invalid expert tbl_w2_nib");
          return -1;
        }
        const uint64_t sc[4] = {1ULL, 128ULL, 4096ULL,
                                static_cast<uint64_t>(si.hdr.w2_stream_len / 4u)};
        void* const bufs[9] = {ws_buf,        param_f32_buf, ws_buf,
                               ws_buf,        dense_buf,     slab_pool_buf,
                               slab_pool_buf, slab_pool_buf, ws_buf};
        const uint64_t offs[9] = {
            ws.h_act.off + static_cast<uint64_t>(si.slot_k) * 4096ULL * 4ULL,
            slot_id_zero.off,
            ws.top_w.off + static_cast<uint64_t>(si.slot_k) * 4ULL,
            desc_off,
            lut_offs[tbl],
            s_base + si.hdr.w2_scales_off,
            s_base + si.hdr.w2_col_off_off,
            s_base + si.hdr.w2_stream_off,
            ws.slot_out.off +
                static_cast<uint64_t>(si.slot_k) * 32ULL * 768ULL * 4ULL};
        const uint64_t lens[9] = {4096ULL * 4ULL,
                                  slot_id_zero.len,
                                  4ULL,
                                  32ULL,
                                  4096ULL,
                                  si.hdr.w2_scales_len,
                                  si.hdr.w2_col_off_len,
                                  si.hdr.w2_stream_len,
                                  32ULL * 768ULL * 4ULL};
        if (Dispatch(kernels.tans_mxfp4_w2_zskip, 32, 1, 1, sc, 4, bufs, offs,
                     lens, 9, bar) != 0)
          return -1;
      } else {
        SetDecodeError("unsupported expert slab w2 flags");
        return -1;
      }
    }
    return 0;
  }

  int RecordNonMoeBlock(const nc16_block_desc_t& b, int32_t abliterate) {
    if (b.ltype == NC16_BLOCK_MLP) {
      if (DispatchReadStreamsRmsNorm(b.ffn_read_logit, b.ffn_norm_w, ws.x_norm,
                                     1) != 0)
        return -1;
      if (DispatchDenseLinear(b.mlp_w1, ws.x_norm, ws.mlp_z, 0, 1) != 0)
        return -1;
      const uint32_t gx = (dense_ffn_dim + 255u) / 256u;
      const uint64_t sc[2] = {dense_ffn_dim, F32ToU64(clamp_relu2)};
      void* const bufs[2] = {ws_buf, ws_buf};
      const uint64_t offs[2] = {ws.mlp_z.off, ws.mlp_a.off};
      const uint64_t lens[2] = {ws.mlp_z.len, ws.mlp_a.len};
      if (Dispatch(kernels.clamped_relu2, gx, 1, 1, sc, 2, bufs, offs, lens, 2,
                   1) != 0)
        return -1;
      if (DispatchDenseLinear(b.mlp_w2, ws.mlp_a, ws.upd, 0, 1) != 0) return -1;
      if (DispatchWriteStreams(b.ffn_write_logit, b.ffn_ret_logit, 1) != 0)
        return -1;
      return DispatchMaybeAbliterate(b, abliterate);
    } else if (b.ltype == NC16_BLOCK_LINEAR_ATTN) {
      if (DispatchReadStreamsRmsNorm(b.attn_read_logit, b.attn_norm_w,
                                     ws.x_norm, 1) != 0)
        return -1;
      if (DispatchGdpMixer(b, ws.x_norm, ws.upd) != 0) return -1;
      if (DispatchWriteStreams(b.attn_write_logit, b.attn_ret_logit, 1) != 0)
        return -1;
      return DispatchMaybeAbliterate(b, abliterate);
    }
    SetDecodeError("RecordNonMoeBlock called on MoE block");
    return -1;
  }

  int RecordMoeStepA(const nc16_block_desc_t& b) {
    if (DispatchReadStreamsRmsNorm(b.moe_read_logit, b.moe_pre_norm_w,
                                   ws.routed_in, 1) != 0)
      return -1;
    if (DispatchDenseLinear(b.moe_gate, ws.routed_in, ws.router_logits, 0, 0) !=
        0)
      return -1;
    return DispatchDenseLinear(b.moe_down_proj, ws.routed_in, ws.h_lat, 0, 1);
  }

  int RecordSharedExperts(const nc16_block_desc_t& b) {
    if (DispatchReadStreamsRmsNorm(b.ffn_read_logit, b.ffn_norm_w, ws.shared_in,
                                   1) != 0)
      return -1;
    if (DispatchDenseLinear(b.shared_w1, ws.shared_in, ws.shared_z, 0, 1) != 0)
      return -1;
    const uint32_t gx = (shared_hidden_dim + 255u) / 256u;
    const uint64_t sc[2] = {shared_hidden_dim, F32ToU64(clamp_relu2)};
    void* const bufs[2] = {ws_buf, ws_buf};
    const uint64_t offs[2] = {ws.shared_z.off, ws.shared_a.off};
    const uint64_t lens[2] = {ws.shared_z.len, ws.shared_a.len};
    if (Dispatch(kernels.clamped_relu2, gx, 1, 1, sc, 2, bufs, offs, lens, 2,
                 1) != 0)
      return -1;
    return DispatchDenseLinear(b.shared_w2, ws.shared_a, ws.shared_out, 0, 1);
  }

  int RecordMoeMergeAndWrite(const nc16_block_desc_t& b, int32_t abliterate) {
    // 1. Combine all 10 slots x 32 k-splits -> routed_sum[768]
    const uint64_t c_sc[1] = {static_cast<uint64_t>(topk * 32u)};
    void* const c_bufs[2] = {ws_buf, ws_buf};
    const uint64_t c_offs[2] = {ws.slot_out.off, ws.routed_sum.off};
    const uint64_t c_lens[2] = {ws.slot_out.len, ws.routed_sum.len};
    if (Dispatch(kernels.tans_mxfp4_w2_combine, 3, 1, 1, c_sc, 1, c_bufs,
                 c_offs, c_lens, 2, 1) != 0)
      return -1;

    // 2. latent_norm -> routed_norm[768]
    const uint64_t n_sc[3] = {expert_latent_dim, F32ToU64(rms_eps), I32ToU64(1)};
    void* const n_bufs[3] = {ws_buf, dense_buf, ws_buf};
    const uint64_t n_offs[3] = {ws.routed_sum.off, b.moe_latent_norm_w.off,
                                ws.routed_norm.off};
    const uint64_t n_lens[3] = {ws.routed_sum.len, b.moe_latent_norm_w.len,
                                ws.routed_norm.len};
    if (Dispatch(kernels.rmsnorm_f32, 1, 1, 1, n_sc, 3, n_bufs, n_offs, n_lens,
                 3, 1) != 0)
      return -1;

    // 3. routed_expert_up_proj -> routed_out[3072]
    if (DispatchDenseLinear(b.moe_up_proj, ws.routed_norm, ws.routed_out, 0,
                            1) != 0)
      return -1;

    // 4. vec_add(routed_out, shared_out -> upd)
    const uint32_t gx = (dim + 255u) / 256u;
    const uint64_t v_sc[1] = {dim};
    void* const v_bufs[3] = {ws_buf, ws_buf, ws_buf};
    const uint64_t v_offs[3] = {ws.routed_out.off, ws.shared_out.off,
                                ws.upd.off};
    const uint64_t v_lens[3] = {ws.routed_out.len, ws.shared_out.len,
                                ws.upd.len};
    if (Dispatch(kernels.vec_add_f32, gx, 1, 1, v_sc, 1, v_bufs, v_offs, v_lens,
                 3, 1) != 0)
      return -1;

    // 5. write_streams + optional abliterate
    if (DispatchWriteStreams(b.ffn_write_logit, b.ffn_ret_logit, 1) != 0)
      return -1;
    return DispatchMaybeAbliterate(b, abliterate);
  }

  int RecordFinalReadoutAndLmHead(int32_t mode, float cs_margin,
                                  bool* out_used_cs) {
    *out_used_cs = false;
    if (mode == NC16_DECODE_NO_LOGITS) return 0;

    if (DispatchReadStreamsRmsNorm(final_read_logit, final_norm_w, ws.x_norm,
                                   1) != 0)
      return -1;

    const bool want_cs =
        (mode == NC16_DECODE_GREEDY_CS || mode == NC16_DECODE_SHORTLIST_CS) &&
        cs_ready && kernels.lmh_cs_screen && kernels.lmh_cs_eval_tau &&
        kernels.lmh_cs_collect && kernels.lmh_cs_tans_eval_ids;

    if (!want_cs) {
      return DispatchDenseLinear(output_weight, ws.x_norm, ws.logits, 0, 1);
    }

    *out_used_cs = true;
    const uint32_t V = output_weight.n_out;
    const uint32_t K = output_weight.k_in;
    const uint64_t stream_words = output_weight.s1_len / 4ULL;
    const uint64_t lut_off = lut_offs[output_weight.table_id];

    // Stage 1: Fused prep + Q4_G128 Cauchy-Schwarz screen (ub shares ws.logits!)
    {
      const uint64_t sc[2] = {V, K};
      void* const bufs[9] = {ws_buf, cs_buf, cs_buf, cs_buf, ws_buf,
                             ws_buf, ws_buf, ws_buf, ws_buf};
      const uint64_t offs[9] = {
          ws.x_norm.off,     cs_q4_nib_off,     cs_q4_scale_off,
          cs_rad_off,        ws.logits.off,     ws.cs_shard_ids.off,
          ws.cs_shard_q.off, ws.cs_surv_cnt.off, ws.cs_overflow.off};
      const uint64_t lens[9] = {
          ws.x_norm.len,     cs_q4_nib_len,     cs_q4_scale_len,
          cs_rad_len,        ws.logits.len,     ws.cs_shard_ids.len,
          ws.cs_shard_q.len, ws.cs_surv_cnt.len, ws.cs_overflow.len};
      if (Dispatch(kernels.lmh_cs_screen, cs_n_shards, 1, 1, sc, 2, bufs, offs,
                   lens, 9, 1) != 0)
        return -1;
    }

    // Stage 2: 1-WG exact tANS-BF16 eval of <=64 shard winners + tau = max + margin
    {
      const uint64_t sc[5] = {V, K, stream_words, cs_n_shards,
                              F32ToU64(cs_margin)};
      void* const bufs[9] = {ws_buf,    dense_buf, dense_buf,
                             dense_buf, dense_buf, ws_buf,
                             ws_buf,    ws_buf,    ws_buf};
      const uint64_t offs[9] = {
          ws.x_norm.off,          lut_off,
          output_weight.s0_off,   output_weight.s1_off,
          output_weight.s2_off,   ws.cs_shard_ids.off,
          ws.cs_shard_q.off,      ws.cs_shard_logits.off,
          ws.cs_tau.off};
      const uint64_t lens[9] = {
          ws.x_norm.len,          4096ULL,
          output_weight.s0_len,   output_weight.s1_len,
          output_weight.s2_len,   ws.cs_shard_ids.len,
          ws.cs_shard_q.len,      ws.cs_shard_logits.len,
          ws.cs_tau.len};
      if (Dispatch(kernels.lmh_cs_eval_tau, 1, 1, 1, sc, 5, bufs, offs, lens, 9,
                   1) != 0)
        return -1;
    }

    // Stage 3: Collect certified survivors ub[r] >= tau
    {
      const uint64_t sc[2] = {V, cs_max_surv};
      void* const bufs[5] = {ws_buf, ws_buf, ws_buf, ws_buf, ws_buf};
      const uint64_t offs[5] = {ws.logits.off, ws.cs_tau.off,
                                ws.cs_surv_cnt.off, ws.cs_surv_ids.off,
                                ws.cs_overflow.off};
      const uint64_t lens[5] = {ws.logits.len, ws.cs_tau.len,
                                ws.cs_surv_cnt.len, ws.cs_surv_ids.len,
                                ws.cs_overflow.len};
      if (Dispatch(kernels.lmh_cs_collect, 64, 1, 1, sc, 2, bufs, offs, lens, 5,
                   1) != 0)
        return -1;
    }

    // Stage 4: Exact 4-way wave64 tANS-BF16 evaluation on surviving shortlist
    {
      const uint32_t gx = (cs_max_surv + 63u) / 64u;
      const uint64_t sc[4] = {V, K, stream_words, cs_max_surv};
      void* const bufs[8] = {ws_buf,    dense_buf, dense_buf, dense_buf,
                             dense_buf, ws_buf,    ws_buf,    ws_buf};
      const uint64_t offs[8] = {ws.x_norm.off,          lut_off,
                                output_weight.s0_off,   output_weight.s1_off,
                                output_weight.s2_off,   ws.cs_surv_ids.off,
                                ws.cs_surv_cnt.off,     ws.cs_surv_logits.off};
      const uint64_t lens[8] = {ws.x_norm.len,          4096ULL,
                                output_weight.s0_len,   output_weight.s1_len,
                                output_weight.s2_len,   ws.cs_surv_ids.len,
                                ws.cs_surv_cnt.len,     ws.cs_surv_logits.len};
      return Dispatch(kernels.lmh_cs_tans_eval_ids, gx, 1, 1, sc, 4, bufs, offs,
                      lens, 8, 1);
    }
  }

  // Executes the body of a Shortcut-MoE block assuming its Step A (router_logits
  // & h_lat) has ALREADY completed and is visible on CPU!
  // After finishing the MoE block, chains any subsequent non-MoE blocks + either
  // the next MoE block's Step A (if `next_idx < n_blocks`) or final readout +
  // lm_head (if `is_full_step`), then submits asynchronously and writes *out_sig.
  int RunMoeBodyAndChainTail(uint32_t b_idx, int32_t token_pos,
                             int32_t abliterate, bool chain_tail, int32_t mode,
                             float cs_margin, uint32_t* out_next_moe_idx,
                             bool* out_used_cs, uint64_t* out_sig) {
    const auto& b = blocks[b_idx];
    const uint64_t t_route0 = NowUs();

    // 1. Round h_lat[768] to exact BF16 & compute exact router top-10
    float* h_lat = WsF32(ws.h_lat);
    for (uint32_t i = 0; i < expert_latent_dim; ++i) {
      h_lat[i] = Bf16RoundF32(h_lat[i]);
    }
    const float* r_logits = WsF32(ws.router_logits);
    const float* r_bias =
        reinterpret_cast<const float*>(param_f32_host + b.moe_router_biases.off);

    float scores[512];
    float keys[512];
    int32_t order[512];
    for (uint32_t e = 0; e < n_experts; ++e) {
      float x = r_logits[e];
      if (x > 60.0f) x = 60.0f;
      if (x < -60.0f) x = -60.0f;
      const float s = 1.0f / (1.0f + expf(-x));
      scores[e] = s;
      keys[e] = s + r_bias[e];
      order[e] = static_cast<int32_t>(e);
    }
    // Exact top-10 with lower-index tie-break (matches np.argsort(-keys, kind="mergesort")[:10])
    std::partial_sort(order, order + topk, order + n_experts,
                      [&keys](int32_t a, int32_t b_id) {
                        if (keys[a] != keys[b_id]) return keys[a] > keys[b_id];
                        return a < b_id;
                      });

    int32_t top10[16];
    float sum_s = 0.0f;
    for (uint32_t k = 0; k < topk; ++k) {
      top10[k] = order[k];
      sum_s += scores[top10[k]];
    }
    float* top_w = WsF32(ws.top_w);
    const float inv_sum = (sum_s > 0.0f) ? (route_scale / sum_s) : 0.0f;
    for (uint32_t k = 0; k < topk; ++k) {
      top_w[k] = scores[top10[k]] * inv_sum;
    }

    // 2. RLS prediction + UnifiedExpertCache access + O(1) slot allocation
    //    Uses strictly monotonic global_cache_tok (NEVER resets to 0 on new
    //    prompt!) and pins all active layer slots against intra-layer eviction!
    const uint32_t moe_idx = static_cast<uint32_t>(b.moe_idx);
    rls->PredictLayer(moe_idx, h_lat,
                      pred_all_buf.data() + static_cast<size_t>(moe_idx) * n_experts);
    if (moe_idx == 0) {
      cache->BeginToken(global_cache_tok, pred_all_buf.data());
    } else {
      cache->UpdateLayerPreds(static_cast<int32_t>(moe_idx), pred_all_buf.data());
    }

    SlotDispatchInfo hit_slots[16];
    MissReqInfo miss_reqs[16];
    uint32_t n_hit = 0;
    uint32_t n_miss = 0;
    int32_t pinned_slots[16];
    uint32_t n_pinned = 0;
    auto is_pinned = [&](int32_t s) -> bool {
      for (uint32_t p = 0; p < n_pinned; ++p) {
        if (pinned_slots[p] == s) return true;
      }
      return false;
    };

    for (uint32_t sk = 0; sk < topk; ++sk) {
      const int32_t eid = top10[sk];
      const int32_t iid = expert_map[static_cast<size_t>(moe_idx) * n_experts +
                                     static_cast<size_t>(eid)];
      evicted_scratch.clear();
      const auto cres = cache->Access(iid, &evicted_scratch);
      for (int32_t ev_id : evicted_scratch) {
        if (ev_id >= 0 && static_cast<size_t>(ev_id) < item_to_slot.size()) {
          int32_t old_s = item_to_slot[ev_id];
          if (old_s >= 0) {
            item_to_slot[ev_id] = -1;
            if (is_pinned(old_s)) {
              deferred_free_slots.push_back(old_s);
            } else {
              free_slots.push_back(old_s);
            }
          }
        }
      }
      if (cres.hit && item_to_slot[iid] >= 0) {
        const int32_t ss = item_to_slot[iid];
        pinned_slots[n_pinned++] = ss;
        hit_slots[n_hit++] = {static_cast<int32_t>(sk), ss, iid, item_hdrs[iid]};
      } else {
        int32_t ss = item_to_slot[iid];
        if (ss < 0) {
          if (free_slots.empty()) {
            SetDecodeError("slab slot pool exhausted without eviction");
            return -1;
          }
          ss = free_slots.back();
          free_slots.pop_back();
          item_to_slot[iid] = ss;
        }
        pinned_slots[n_pinned++] = ss;
        const auto& ed = expert_toc[iid];
        miss_reqs[n_miss++] = {static_cast<int32_t>(sk), ss, iid,
                               ed.file_offset, ed.slab_bytes};
      }
    }

    perf.cpu_route_us += (NowUs() - t_route0);

    // 3. Fire batched QD<=16 O_DIRECT io_uring reads IMMEDIATELY (ahead of h_act zero!)
    if (n_miss > 0) {
      uring_reqs_scratch.clear();
      if (!slab_direct_io_safe) {
        if (fallback_bounce.NumSlots() < n_miss ||
            fallback_bounce.SlotBytes() < slab_slot_bytes) {
          if (!fallback_bounce.Allocate(std::max<uint32_t>(12u, n_miss),
                                        slab_slot_bytes)) {
            SetDecodeError("fallback bounce pool OOM");
            return -1;
          }
        }
      }
      for (uint32_t i = 0; i < n_miss; ++i) {
        const auto& mr = miss_reqs[i];
        nc16::SlabReadRequest req;
        req.file_offset = mr.file_offset;
        req.length = mr.slab_bytes;
        req.dst = slab_direct_io_safe
                      ? static_cast<void*>(
                            slab_pool_host +
                            static_cast<uint64_t>(mr.slab_slot) * slab_slot_bytes)
                      : fallback_bounce.SlotPtr(i);
        req.user_tag = i + 1;
        req.is_prefetch = false;
        uring_reqs_scratch.push_back(req);
      }
      const uint64_t t_sub0 = NowUs();
      int rc = uring->SubmitAsync(uring_reqs_scratch);
      perf.uring_wait_us += (NowUs() - t_sub0);
      if (rc != 0) {
        SetDecodeError("uring->SubmitAsync failed rc=" + std::to_string(rc));
        return -1;
      }
      if (slab_direct_io_safe) {
        perf.zero_copy_slab_reads += n_miss;
      } else {
        perf.bounce_slab_reads += n_miss;
      }
    }

    // 4. GPU Batch 1 (overlapped with NVMe DMA!):
    //    hit_slots (w1 + w2) + FULL Mixer (GDP or DSA) + FULL Shared Experts!
    //    (Zero CPU h_act memset when using w1_act_compact + w2_raw_compact!)
    if (nc16_hal_batch_begin(hal) != 0) {
      SetDecodeError(std::string("batch_begin (Batch 1) failed: ") +
                     nc16_hal_last_error());
      return -1;
    }

    // Launch hit_slots w1_act concurrently with mixer pre-norm (0 extra barrier!)
    if (n_hit > 0) {
      if (DispatchMoeExpertsW1(hit_slots, n_hit, /*barrier_after_last=*/0) != 0)
        return -1;
    }
    if (DispatchReadStreamsRmsNorm(b.attn_read_logit, b.attn_norm_w, ws.x_norm,
                                   1) != 0)
      return -1;

    // Launch hit_slots w2 concurrently with mixer input projections!
    if (n_hit > 0) {
      if (DispatchMoeExpertsW2(hit_slots, n_hit, /*barrier_after_last=*/0) != 0)
        return -1;
    }

    // Run full Mixer (GDP or DSA) + write_streams + Shared Experts!
    if (b.ltype == NC16_BLOCK_SHORTCUT_MOE_GDP) {
      if (DispatchGdpMixer(b, ws.x_norm, ws.upd) != 0) return -1;
    } else {
      if (DispatchDsaMixer(b, token_pos, ws.x_norm, ws.upd) != 0) return -1;
    }
    if (DispatchWriteStreams(b.attn_write_logit, b.attn_ret_logit, 1) != 0)
      return -1;
    if (RecordSharedExperts(b) != 0) return -1;

    if (n_miss > 0) {
      // Submit Batch 1 ASYNC (device-only barrier: skip HOST_READ L2 flush!)
      // so GPU runs hit_slots + Mixer + Shared while we observe RLS and wait on NVMe!
      uint64_t b1_sig = 0;
      if (SubmitAsync(&b1_sig, /*device_only=*/true) != 0) return -1;

      // Overlap RLS observation with BOTH GPU Batch 1 AND NVMe DMA!
      rls->ObserveLayer(moe_idx, h_lat, top10, topk);

      const uint64_t t_io0 = NowUs();
      uring_comps_scratch.clear();
      int rc = uring->WaitCompletions(n_miss, &uring_comps_scratch);
      perf.uring_wait_us += (NowUs() - t_io0);
      if (rc != 0) {
        SetDecodeError("uring->WaitCompletions failed rc=" +
                       std::to_string(rc));
        return -1;
      }

      // Parse freshly DMA'd slab headers (0-copy straight from imported BO!)
      SlotDispatchInfo miss_slots[16];
      for (uint32_t i = 0; i < n_miss; ++i) {
        const auto& mr = miss_reqs[i];
        uint8_t* dst_slot =
            slab_pool_host + static_cast<uint64_t>(mr.slab_slot) * slab_slot_bytes;
        if (!slab_direct_io_safe) {
          std::memcpy(dst_slot, fallback_bounce.SlotPtr(i), mr.slab_bytes);
        }
        nc16_expert_slab_hdr_t sh;
        std::memcpy(&sh, dst_slot, sizeof(sh));
        if (sh.magic != NC16_SLAB_MAGIC) {
          SetDecodeError("corrupt expert slab magic after O_DIRECT read");
          return -1;
        }
        item_hdrs[mr.item_id] = sh;
        miss_slots[i] = {mr.slot_k, mr.slab_slot, mr.item_id, sh};
      }

      // Begin Batch 2 (chains automatically behind b1_sig on GPU timeline!)
      if (nc16_hal_batch_begin(hal) != 0) {
        SetDecodeError(std::string("batch_begin (Batch 2) failed: ") +
                       nc16_hal_last_error());
        return -1;
      }
      if (DispatchMoeExpertsW1(miss_slots, n_miss, 1) != 0) return -1;
      if (DispatchMoeExpertsW2(miss_slots, n_miss, 1) != 0) return -1;
    }

    // 5. Merge routed + shared + write_streams + optional abliterate
    if (RecordMoeMergeAndWrite(b, abliterate) != 0) return -1;

    // 6. Pipeline subsequent non-MoE blocks + next MoE Step A (or lm_head)!
    uint32_t next_i = b_idx + 1;
    if (chain_tail) {
      while (next_i < blocks.size() &&
             (blocks[next_i].ltype == NC16_BLOCK_MLP ||
              blocks[next_i].ltype == NC16_BLOCK_LINEAR_ATTN)) {
        if (RecordNonMoeBlock(blocks[next_i], abliterate) != 0) return -1;
        next_i++;
      }
      if (next_i < blocks.size()) {
        if (RecordMoeStepA(blocks[next_i]) != 0) return -1;
      } else {
        if (RecordFinalReadoutAndLmHead(mode, cs_margin, out_used_cs) != 0)
          return -1;
      }
    }
    if (out_next_moe_idx) *out_next_moe_idx = next_i;
    int sub_rc = SubmitAsync(out_sig);
    // When n_miss == 0, overlap RLS observation right after GPU submit!
    if (n_miss == 0) {
      rls->ObserveLayer(moe_idx, h_lat, top10, topk);
    }
    return sub_rc;
  }
};

// ============================================================================
// Exact Multi-Threaded C++ Q4_G128 Cauchy-Schwarz Index Builder (output.weight)
// Matches kernels/gpu/tans_ref.py:pack_lm_head_cs_q4 bit-for-bit!
// ============================================================================

inline void DecodeOutputWeightRowBf16ToF32(
    uint32_t row, uint32_t k_dim, const uint32_t* lut, const int32_t* row_meta,
    const uint32_t* stream, const int32_t* sm_i32, float* out_f32) {
  const uint32_t grp = row >> 6;
  const uint32_t lane = row & 63u;
  const uint32_t k16 = k_dim >> 4;

  const uint32_t p01 = static_cast<uint32_t>(row_meta[static_cast<size_t>(row) * 3 + 0]);
  const uint32_t p23 = static_cast<uint32_t>(row_meta[static_cast<size_t>(row) * 3 + 1]);
  uint32_t pos = static_cast<uint32_t>(row_meta[static_cast<size_t>(row) * 3 + 2]);

  uint32_t s0 = p01 & 1023u;
  uint32_t s1 = (p01 >> 16) & 1023u;
  uint32_t s2 = p23 & 1023u;
  uint32_t s3 = (p23 >> 16) & 1023u;
  uint64_t bb = 0;
  int32_t ba = 0;

  const size_t sm_grp_base = static_cast<size_t>(grp) * k16 * 64u * 4u;
  for (uint32_t j = 0; j < k16; ++j) {
    const int32_t* sm4 = sm_i32 + sm_grp_base + (static_cast<size_t>(j) * 64u + lane) * 4u;
    for (uint32_t q = 0; q < 4u; ++q) {
      if (ba < 32) {
        bb |= static_cast<uint64_t>(stream[pos]) << ba;
        ba += 32;
        pos += 64u;
      }
      const uint32_t e0 = lut[s0];
      const uint32_t e1 = lut[s1];
      const uint32_t e2 = lut[s2];
      const uint32_t e3 = lut[s3];

      const uint32_t nb0 = (e0 >> 10) & 15u;
      const uint32_t nb1 = (e1 >> 10) & 15u;
      const uint32_t nb2 = (e2 >> 10) & 15u;
      const uint32_t nb3 = (e3 >> 10) & 15u;

      uint32_t bb32 = static_cast<uint32_t>(bb);
      s0 = (e0 & 1023u) + (bb32 & ((e0 >> 14) & 255u));
      bb32 >>= nb0;
      s1 = (e1 & 1023u) + (bb32 & ((e1 >> 14) & 255u));
      bb32 >>= nb1;
      s2 = (e2 & 1023u) + (bb32 & ((e2 >> 14) & 255u));
      bb32 >>= nb2;
      s3 = (e3 & 1023u) + (bb32 & ((e3 >> 14) & 255u));

      const uint32_t tot = nb0 + nb1 + nb2 + nb3;
      bb >>= tot;
      ba -= static_cast<int32_t>(tot);

      const int32_t sm32 = sm4[q];
      const uint32_t m_sm = 0x807F0000u;
      const uint32_t m_exp = 0x7F800000u;
      uint32_t w0 = (static_cast<uint32_t>((sm32 << 24) >> 8) & m_sm) | (e0 & m_exp);
      uint32_t w1 = (static_cast<uint32_t>((sm32 << 16) >> 8) & m_sm) | (e1 & m_exp);
      uint32_t w2 = (static_cast<uint32_t>((sm32 << 8) >> 8) & m_sm) | (e2 & m_exp);
      uint32_t w3 = (static_cast<uint32_t>(sm32 >> 8) & m_sm) | (e3 & m_exp);

      float* dst = out_f32 + j * 16u + q * 4u;
      std::memcpy(&dst[0], &w0, 4);
      std::memcpy(&dst[1], &w1, 4);
      std::memcpy(&dst[2], &w2, 4);
      std::memcpy(&dst[3], &w3, 4);
    }
  }
}

bool BuildLmHeadCsIndex(const DecodeContext* c, uint8_t* q4_nib_base,
                        uint16_t* q4_scale_base, float* rad_base) {
  const uint32_t V = c->output_weight.n_out;
  const uint32_t K = c->output_weight.k_in;
  if ((K % 128u) != 0) return false;
  const uint32_t n_blk = K / 128u;
  const uint32_t n_grp = (V + 63u) / 64u;

  const uint32_t* lut = reinterpret_cast<const uint32_t*>(
      c->dense_host + c->lut_offs[c->output_weight.table_id]);
  const int32_t* row_meta = reinterpret_cast<const int32_t*>(
      c->dense_host + c->output_weight.s0_off);
  const uint32_t* stream = reinterpret_cast<const uint32_t*>(
      c->dense_host + c->output_weight.s1_off);
  const int32_t* sm_i32 = reinterpret_cast<const int32_t*>(
      c->dense_host + c->output_weight.s2_off);

  // Zero-initialize padding rows beyond V
  const uint64_t nib_bytes = static_cast<uint64_t>(n_grp) * n_blk * 4ULL * 64ULL * 16ULL;
  const uint64_t scale_elems = static_cast<uint64_t>(n_grp) * n_blk * 64ULL;
  std::memset(q4_nib_base, 0, nib_bytes);
  std::memset(q4_scale_base, 0, scale_elems * sizeof(uint16_t));

  uint32_t n_threads = std::thread::hardware_concurrency();
  if (n_threads == 0) n_threads = 8;
  if (n_threads > 16) n_threads = 16;

  auto worker = [&](uint32_t tid) {
    std::vector<float> w_row(K);
    float ws[128];
    const float mults[3] = {0.72f, 0.86f, 1.00f};

    for (uint32_t g = tid; g < n_grp; g += n_threads) {
      for (uint32_t lane = 0; lane < 64u; ++lane) {
        const uint32_t row = g * 64u + lane;
        if (row >= V) break;

        DecodeOutputWeightRowBf16ToF32(row, K, lut, row_meta, stream, sm_i32,
                                       w_row.data());

        double rsq = 0.0;
        double wsq = 0.0;

        for (uint32_t b = 0; b < n_blk; ++b) {
          const float* wb = w_row.data() + b * 128u;
          float wmax = wb[0], wmin = wb[0];
          for (uint32_t i = 0; i < 128u; ++i) {
            if (wb[i] > wmax) wmax = wb[i];
            if (wb[i] < wmin) wmin = wb[i];
            wsq += static_cast<double>(wb[i]) * static_cast<double>(wb[i]);
          }
          const bool flip = wmax > (-wmin);
          const float sgn = flip ? -1.0f : 1.0f;
          for (uint32_t i = 0; i < 128u; ++i) {
            ws[i] = flip ? -wb[i] : wb[i];
          }
          const float s_hi = (flip ? -wmin : wmax) / 7.0f;
          const float s_lo = (flip ? wmax : -wmin) / 8.0f;
          float s0 = std::max(std::max(s_hi, s_lo), 1e-12f);

          float best_err = std::numeric_limits<float>::infinity();
          uint16_t best_sh = 0;

          for (int mi = 0; mi < 3; ++mi) {
            float s = s0 * mults[mi];
            for (int it = 0; it < 2; ++it) {
              const float inv_s = 1.0f / std::max(s, 1e-12f);
              float qq = 0.0f, wq = 0.0f;
              for (uint32_t i = 0; i < 128u; ++i) {
                float q = nearbyintf(ws[i] * inv_s);
                if (q < -8.0f) q = -8.0f;
                if (q > 7.0f) q = 7.0f;
                qq += q * q;
                wq += ws[i] * q;
              }
              if (qq > 0.0f && wq > 0.0f) {
                s = wq / std::max(qq, 1e-12f);
              }
            }
            const uint16_t sh_c = F32ToFp16(s * sgn);
            const float sf_c = Fp16ToF32(sh_c);
            const float inv_sa = 1.0f / std::max(fabsf(sf_c), 1e-12f);
            float err_c = 0.0f;
            for (uint32_t i = 0; i < 128u; ++i) {
              float q = nearbyintf(ws[i] * inv_sa);
              if (q < -8.0f) q = -8.0f;
              if (q > 7.0f) q = 7.0f;
              const float diff = wb[i] - q * sf_c;
              err_c += diff * diff;
            }
            if (err_c < best_err) {
              best_err = err_c;
              best_sh = sh_c;
            }
          }

          // Store q4_scale[g, b, lane]
          q4_scale_base[(static_cast<size_t>(g) * n_blk + b) * 64u + lane] = best_sh;

          // Final quantize + residual + split-half nibble pack into q4_nib[g, b, c, lane, 0..15]
          const float sf = Fp16ToF32(best_sh);
          const float inv_sa = 1.0f / std::max(fabsf(sf), 1e-12f);
          uint8_t u128[128];
          for (uint32_t i = 0; i < 128u; ++i) {
            float qf = nearbyintf(ws[i] * inv_sa);
            if (qf < -8.0f) qf = -8.0f;
            if (qf > 7.0f) qf = 7.0f;
            const int qi = static_cast<int>(qf);
            const double diff =
                static_cast<double>(wb[i]) - static_cast<double>(qi) * static_cast<double>(sf);
            rsq += diff * diff;
            u128[i] = static_cast<uint8_t>(qi + 8);
          }

          for (uint32_t ch = 0; ch < 4u; ++ch) {
            uint8_t* dst16 = q4_nib_base +
                             (((static_cast<size_t>(g) * n_blk + b) * 4u + ch) * 64u +
                              lane) *
                                 16u;
            const uint8_t* src32 = u128 + ch * 32u;
            for (uint32_t i = 0; i < 16u; ++i) {
              dst16[i] = static_cast<uint8_t>(src32[i] | (src32[16u + i] << 4));
            }
          }
        }

        rad_base[row] = static_cast<float>(
            1.0005 * std::sqrt(rsq) + 0.0005 * std::sqrt(wsq) + 1e-6);
      }
    }
  };

  std::vector<std::thread> threads;
  threads.reserve(n_threads);
  for (uint32_t t = 0; t < n_threads; ++t) {
    threads.emplace_back(worker, t);
  }
  for (auto& th : threads) th.join();
  return true;
}

bool ReadFullFd(int fd, void* dst, uint64_t len, uint64_t off) {
  uint8_t* p = static_cast<uint8_t*>(dst);
  uint64_t done = 0;
  while (done < len) {
    ssize_t n = pread(fd, p + done, static_cast<size_t>(len - done),
                      static_cast<off_t>(off + done));
    if (n <= 0) {
      if (n < 0 && errno == EINTR) continue;
      return false;
    }
    done += static_cast<uint64_t>(n);
  }
  return true;
}

bool WriteFullFd(int fd, const void* src, uint64_t len, uint64_t off) {
  const uint8_t* p = static_cast<const uint8_t*>(src);
  uint64_t done = 0;
  while (done < len) {
    ssize_t n = pwrite(fd, p + done, static_cast<size_t>(len - done),
                       static_cast<off_t>(off + done));
    if (n <= 0) {
      if (n < 0 && errno == EINTR) continue;
      return false;
    }
    done += static_cast<uint64_t>(n);
  }
  return true;
}

}  // namespace

extern "C" {

const char* nc16_decode_last_error(void) { return g_decode_error.c_str(); }

void* nc16_decode_ctx_create(const nc16_decode_init_t* init) {
  g_decode_error.clear();
  if (!init || !init->hal || !init->uring || !init->cache || !init->rls ||
      !init->blocks || init->n_blocks == 0) {
    SetDecodeError("nc16_decode_ctx_create: invalid null arguments");
    return nullptr;
  }

  auto ctx = std::make_unique<DecodeContext>();
  ctx->hal = init->hal;
  ctx->uring = static_cast<nc16::UringWeightProvider*>(init->uring);
  ctx->cache = static_cast<nc16::UnifiedExpertCache*>(init->cache);
  ctx->rls = static_cast<nc16::OnlineGeometricRls*>(init->rls);
  ctx->kv_pager = static_cast<nc16::SsdKvPager*>(init->kv_pager);

  ctx->dense_buf = init->dense_buf;
  ctx->dense_host = static_cast<uint8_t*>(init->dense_host_ptr);
  ctx->param_f32_buf = init->param_f32_buf;
  ctx->param_f32_host = static_cast<uint8_t*>(init->param_f32_host_ptr);
  ctx->slab_pool_buf = init->slab_pool_buf;
  ctx->slab_pool_host = static_cast<uint8_t*>(init->slab_pool_host_ptr);
  ctx->ws_buf = init->ws_buf;
  ctx->ws_host = static_cast<uint8_t*>(init->ws_host_ptr);
  ctx->gdp_state_buf = init->gdp_state_buf;
  ctx->dsa_hot_kv_buf = init->dsa_hot_kv_buf;
  ctx->dsa_hot_kv_host = static_cast<float*>(init->dsa_hot_kv_host_ptr);
  ctx->ablit_buf = init->ablit_buf;

  ctx->slab_slot_bytes = init->slab_slot_bytes;
  ctx->slab_num_slots = init->slab_num_slots;
  ctx->slab_direct_io_safe = (init->slab_direct_io_safe != 0);

  ctx->free_slots.resize(init->slab_num_slots);
  for (uint32_t i = 0; i < init->slab_num_slots; ++i) {
    ctx->free_slots[i] = static_cast<int32_t>(init->slab_num_slots - 1 - i);
  }
  ctx->item_to_slot.assign(init->n_expert_items, -1);
  ctx->item_hdrs.resize(init->n_expert_items);

  ctx->embed_offset = init->embed_offset;
  ctx->embed_rows = init->embed_rows;
  ctx->embed_cols = init->embed_cols;
  ctx->embed_row_stride = init->embed_row_stride;

  ctx->dim = init->dim;
  ctx->vocab_size = init->vocab_size;
  ctx->n_moe_layers = init->n_moe_layers;
  ctx->n_experts = init->n_experts;
  ctx->topk = init->topk;
  ctx->expert_latent_dim = init->expert_latent_dim;
  ctx->shared_hidden_dim = init->shared_hidden_dim;
  ctx->dense_ffn_dim = init->dense_ffn_dim;
  ctx->n_dsa_layers = init->n_dsa_layers;
  ctx->dsa_topk = init->dsa_topk;
  ctx->max_hot_kv_tokens = init->max_hot_kv_tokens;
  ctx->cs_max_surv = init->cs_max_surv > 0 ? init->cs_max_surv : 16384u;
  ctx->cs_n_shards = init->cs_n_shards > 0 ? init->cs_n_shards : 256u;
  ctx->rms_eps = init->rms_eps;
  ctx->clamp_relu2 = init->clamp_relu2;
  ctx->route_scale = init->route_scale;

  ctx->kvalues_mxfp4 = init->kvalues_mxfp4;
  ctx->slot_id_zero = init->slot_id_zero;
  ctx->ablit_alpha = init->ablit_alpha;
  ctx->ablit_tau = init->ablit_tau;
  ctx->ablit_norm_preserve = init->ablit_norm_preserve;

  std::memcpy(ctx->lut_offs, init->lut_offs, sizeof(ctx->lut_offs));
  std::memcpy(ctx->lut_valid, init->lut_valid, sizeof(ctx->lut_valid));
  std::memcpy(ctx->gdp_offs, init->gdp_offs, sizeof(ctx->gdp_offs));
  ctx->kernels = init->kernels;
  ctx->ws = init->ws;

  ctx->blocks.assign(init->blocks, init->blocks + init->n_blocks);
  ctx->expert_toc.assign(init->expert_toc,
                         init->expert_toc + init->n_expert_items);
  ctx->expert_map.assign(
      static_cast<size_t>(init->n_moe_layers) * init->n_experts, -1);
  for (uint32_t i = 0; i < init->n_expert_items; ++i) {
    const auto& ed = init->expert_toc[i];
    if (ed.moe_idx < init->n_moe_layers && ed.expert_idx < init->n_experts) {
      ctx->expert_map[static_cast<size_t>(ed.moe_idx) * init->n_experts +
                      ed.expert_idx] = static_cast<int32_t>(i);
    }
  }

  ctx->final_read_logit = init->final_read_logit;
  ctx->final_norm_w = init->final_norm_w;
  ctx->output_weight = init->output_weight;
  ctx->output_weight_crc32 = init->output_weight_crc32;

  ctx->embed_bf16_scratch.resize(init->embed_cols);
  ctx->pred_all_buf.assign(
      static_cast<size_t>(init->n_moe_layers) * init->n_experts, 0.0f);
  ctx->evicted_scratch.reserve(32);
  ctx->uring_reqs_scratch.reserve(16);
  ctx->uring_comps_scratch.reserve(16);
  ctx->pending_dsa_kv.reserve(16);
  BuildE4M3Lut(ctx->e4m3_lut);

  return ctx.release();
}

void nc16_decode_ctx_destroy(void* ctx) {
  delete static_cast<DecodeContext*>(ctx);
}

int nc16_decode_init_lm_head_cs(void* ctx, void* cs_buf_handle,
                                void* cs_host_ptr, uint64_t cs_bytes,
                                const char* cache_path) {
  if (!ctx || !cs_buf_handle || !cs_host_ptr) {
    SetDecodeError("nc16_decode_init_lm_head_cs: invalid args");
    return -1;
  }
  auto* c = static_cast<DecodeContext*>(ctx);
  const uint32_t V = c->output_weight.n_out;
  const uint32_t K = c->output_weight.k_in;
  if (V == 0 || K == 0 || (K % 128u) != 0) {
    SetDecodeError("invalid output_weight shape for lm_head_cs");
    return -1;
  }
  const uint32_t n_blk = K / 128u;
  const uint32_t n_grp = (V + 63u) / 64u;
  const uint64_t nib_bytes =
      static_cast<uint64_t>(n_grp) * n_blk * 4ULL * 64ULL * 16ULL;
  const uint64_t scale_bytes =
      static_cast<uint64_t>(n_grp) * n_blk * 64ULL * sizeof(uint16_t);
  const uint64_t rad_bytes = static_cast<uint64_t>(V) * sizeof(float);

  const uint64_t off_nib = 0;
  const uint64_t off_scale = nc16_align_up(off_nib + nib_bytes, NC16_PAGE_ALIGN);
  const uint64_t off_rad = nc16_align_up(off_scale + scale_bytes, NC16_PAGE_ALIGN);
  const uint64_t total_need = nc16_align_up(off_rad + rad_bytes, NC16_PAGE_ALIGN);
  if (cs_bytes < total_need) {
    SetDecodeError("cs_buf too small: need " + std::to_string(total_need) +
                   " B, got " + std::to_string(cs_bytes));
    return -1;
  }

  uint8_t* base = static_cast<uint8_t*>(cs_host_ptr);
  bool loaded = false;

  if (cache_path && cache_path[0]) {
    int fd = ::open(cache_path, O_RDONLY | O_CLOEXEC);
    if (fd >= 0) {
      CsCacheHeader hdr = {};
      if (ReadFullFd(fd, &hdr, sizeof(hdr), 0) &&
          std::memcmp(hdr.magic, "NC16CS01", 8) == 0 &&
          hdr.vocab_size == V && hdr.k_dim == K &&
          hdr.output_crc32 == c->output_weight_crc32 &&
          hdr.q4_nib_bytes == nib_bytes && hdr.q4_scale_bytes == scale_bytes &&
          hdr.rad_bytes == rad_bytes) {
        const uint64_t body_off = NC16_PAGE_ALIGN;
        if (ReadFullFd(fd, base + off_nib, nib_bytes, body_off + off_nib) &&
            ReadFullFd(fd, base + off_scale, scale_bytes,
                       body_off + off_scale) &&
            ReadFullFd(fd, base + off_rad, rad_bytes, body_off + off_rad)) {
          loaded = true;
        }
      }
      ::close(fd);
    }
  }

  if (!loaded) {
    if (!BuildLmHeadCsIndex(
            c, base + off_nib,
            reinterpret_cast<uint16_t*>(base + off_scale),
            reinterpret_cast<float*>(base + off_rad))) {
      SetDecodeError("BuildLmHeadCsIndex failed");
      return -1;
    }
    if (cache_path && cache_path[0]) {
      std::string tmp_path = std::string(cache_path) + ".tmp";
      int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC,
                      0644);
      if (fd >= 0) {
        CsCacheHeader hdr = {};
        std::memcpy(hdr.magic, "NC16CS01", 8);
        hdr.vocab_size = V;
        hdr.k_dim = K;
        hdr.output_crc32 = c->output_weight_crc32;
        hdr.q4_nib_bytes = nib_bytes;
        hdr.q4_scale_bytes = scale_bytes;
        hdr.rad_bytes = rad_bytes;
        const uint64_t body_off = NC16_PAGE_ALIGN;
        bool ok = WriteFullFd(fd, &hdr, sizeof(hdr), 0) &&
                  WriteFullFd(fd, base + off_nib, nib_bytes, body_off + off_nib) &&
                  WriteFullFd(fd, base + off_scale, scale_bytes,
                              body_off + off_scale) &&
                  WriteFullFd(fd, base + off_rad, rad_bytes, body_off + off_rad);
        ::close(fd);
        if (ok) {
          ::rename(tmp_path.c_str(), cache_path);
        } else {
          ::unlink(tmp_path.c_str());
        }
      }
    }
  }

  c->cs_buf = cs_buf_handle;
  c->cs_host = base;
  c->cs_q4_nib_off = off_nib;
  c->cs_q4_nib_len = nib_bytes;
  c->cs_q4_scale_off = off_scale;
  c->cs_q4_scale_len = scale_bytes;
  c->cs_rad_off = off_rad;
  c->cs_rad_len = rad_bytes;
  c->cs_ready = true;
  return 0;
}

void nc16_decode_reset_state(void* ctx) {
  if (!ctx) return;
  auto* c = static_cast<DecodeContext*>(ctx);
  c->pending_dsa_kv.clear();
  if (c->dsa_hot_kv_host) {
    const uint64_t total_bytes =
        static_cast<uint64_t>(c->n_dsa_layers) * 2ULL * c->DsaLayerBytes();
    std::memset(c->dsa_hot_kv_host, 0, total_bytes);
  }
}

int nc16_decode_run_block(void* ctx, int32_t block_idx, int32_t token_pos,
                          int32_t abliterate) {
  if (!ctx) return -1;
  auto* c = static_cast<DecodeContext*>(ctx);
  if (block_idx < 0 || static_cast<uint32_t>(block_idx) >= c->blocks.size()) {
    SetDecodeError("block_idx out of range");
    return -1;
  }
  const auto& b = c->blocks[block_idx];
  if (b.ltype == NC16_BLOCK_MLP || b.ltype == NC16_BLOCK_LINEAR_ATTN) {
    if (nc16_hal_batch_begin(c->hal) != 0) {
      SetDecodeError(nc16_hal_last_error());
      return -1;
    }
    if (c->RecordNonMoeBlock(b, abliterate) != 0) return -1;
    uint64_t sig = 0;
    if (c->SubmitAsync(&sig) != 0) return -1;
    return c->WaitSignal(sig);
  }

  // Shortcut-MoE block: run Step A, wait, then RunMoeBodyAndChainTail(chain_tail=false)
  c->global_cache_tok++;
  if (nc16_hal_batch_begin(c->hal) != 0) {
    SetDecodeError(nc16_hal_last_error());
    return -1;
  }
  if (c->RecordMoeStepA(b) != 0) return -1;
  uint64_t sig_a = 0;
  if (c->SubmitAsync(&sig_a) != 0) return -1;
  if (c->WaitSignal(sig_a) != 0) return -1;

  uint64_t sig_b = 0;
  bool used_cs = false;
  if (c->RunMoeBodyAndChainTail(static_cast<uint32_t>(block_idx), token_pos,
                                abliterate, /*chain_tail=*/false,
                                NC16_DECODE_NO_LOGITS, 0.0f, nullptr, &used_cs,
                                &sig_b) != 0) {
    return -1;
  }
  int rc = c->WaitSignal(sig_b);
  c->FlushPendingDsaKv();
  return rc;
}

int nc16_decode_step_token(void* ctx, int32_t token_id, int32_t token_pos,
                           int32_t abliterate, int32_t mode, float cs_margin,
                           int32_t* out_token_id,
                           int32_t* out_used_full_logits,
                           int32_t* out_surv_cnt, int32_t* out_surv_ids,
                           float* out_surv_logits, int32_t max_surv_out) {
  if (!ctx) return -1;
  auto* c = static_cast<DecodeContext*>(ctx);
  const uint64_t t_start = NowUs();
  c->global_cache_tok++;
  if (out_used_full_logits) *out_used_full_logits = 0;
  if (out_surv_cnt) *out_surv_cnt = 0;

  // 1. Zero-RAM O_DIRECT embedding lookup -> broadcast BF16->FP32 to 3 streams
  {
    const uint64_t t0 = NowUs();
    if (token_id < 0 || static_cast<uint32_t>(token_id) >= c->embed_rows) {
      SetDecodeError("token_id out of range");
      return -1;
    }
    int rc = c->uring->ReadEmbeddingRow(
        c->embed_offset, static_cast<uint64_t>(token_id), c->embed_row_stride,
        static_cast<uint64_t>(c->embed_cols) * 2ULL,
        c->embed_bf16_scratch.data());
    if (rc != 0) {
      SetDecodeError("ReadEmbeddingRow failed rc=" + std::to_string(rc));
      return -1;
    }
    float* st0 = c->WsF32(c->ws.streams);
    float* st1 = st0 + c->dim;
    float* st2 = st1 + c->dim;
    for (uint32_t i = 0; i < c->dim; ++i) {
      uint32_t u = static_cast<uint32_t>(c->embed_bf16_scratch[i]) << 16;
      float f = 0.0f;
      std::memcpy(&f, &u, sizeof(f));
      st0[i] = f;
      st1[i] = f;
      st2[i] = f;
    }
    c->perf.embed_us += (NowUs() - t0);
  }

  // 2. Coalesce leading non-MoE blocks (0..4) + first MoE block's Step A into ONE CB!
  if (nc16_hal_batch_begin(c->hal) != 0) {
    SetDecodeError(nc16_hal_last_error());
    return -1;
  }
  uint32_t cur_idx = 0;
  while (cur_idx < c->blocks.size() &&
         (c->blocks[cur_idx].ltype == NC16_BLOCK_MLP ||
          c->blocks[cur_idx].ltype == NC16_BLOCK_LINEAR_ATTN)) {
    if (c->RecordNonMoeBlock(c->blocks[cur_idx], abliterate) != 0) return -1;
    cur_idx++;
  }

  bool used_cs = false;
  if (cur_idx < c->blocks.size()) {
    if (c->RecordMoeStepA(c->blocks[cur_idx]) != 0) return -1;
  } else {
    if (c->RecordFinalReadoutAndLmHead(mode, cs_margin, &used_cs) != 0)
      return -1;
  }
  uint64_t pending_sig = 0;
  if (c->SubmitAsync(&pending_sig) != 0) return -1;

  // 3. Pipelined loop over all 28 Shortcut-MoE blocks (1 GPU wait per block!)
  while (cur_idx < c->blocks.size()) {
    if (c->WaitSignal(pending_sig) != 0) return -1;
    c->FlushPendingDsaKv();

    uint32_t next_idx = cur_idx + 1;
    if (c->RunMoeBodyAndChainTail(cur_idx, token_pos, abliterate,
                                  /*chain_tail=*/true, mode, cs_margin,
                                  &next_idx, &used_cs, &pending_sig) != 0) {
      return -1;
    }
    cur_idx = next_idx;
  }

  // 4. Final wait for trailing blocks (40..43) + readout + lm_head!
  const uint64_t t_lmh0 = NowUs();
  // Advance RLS mini-batch token counter (hands off async Cholesky at 128 tok,
  // running on background thread while GPU finishes trailing blocks + lm_head!)
  c->rls->EndToken();
  if (c->WaitSignal(pending_sig) != 0) return -1;
  c->FlushPendingDsaKv();

  if (mode == NC16_DECODE_NO_LOGITS) {
    c->perf.tokens_stepped++;
    c->perf.total_us += (NowUs() - t_start);
    return 0;
  }

  if (used_cs) {
    const int32_t ov = c->WsI32(c->ws.cs_overflow)[0];
    const int32_t ns = c->WsI32(c->ws.cs_surv_cnt)[0];
    if (ov == 0 && ns > 0 && static_cast<uint32_t>(ns) <= c->cs_max_surv) {
      c->perf.cs_lmh_hits++;
      c->perf.cs_total_survivors += static_cast<uint64_t>(ns);
      const int32_t* s_ids = c->WsI32(c->ws.cs_surv_ids);
      const float* s_lgs = c->WsF32(c->ws.cs_surv_logits);

      if (mode == NC16_DECODE_GREEDY_CS) {
        int32_t best_id = s_ids[0];
        float best_val = s_lgs[0];
        for (int32_t i = 1; i < ns; ++i) {
          if (s_lgs[i] > best_val ||
              (s_lgs[i] == best_val && s_ids[i] < best_id)) {
            best_val = s_lgs[i];
            best_id = s_ids[i];
          }
        }
        if (out_token_id) *out_token_id = best_id;
        if (out_surv_cnt) *out_surv_cnt = ns;
      } else {
        // NC16_DECODE_SHORTLIST_CS
        const int32_t copy_n = std::min(ns, max_surv_out);
        if (out_surv_ids && copy_n > 0) {
          std::memcpy(out_surv_ids, s_ids,
                      static_cast<size_t>(copy_n) * sizeof(int32_t));
        }
        if (out_surv_logits && copy_n > 0) {
          std::memcpy(out_surv_logits, s_lgs,
                      static_cast<size_t>(copy_n) * sizeof(float));
        }
        if (out_surv_cnt) *out_surv_cnt = copy_n;
      }
      c->perf.lmh_us += (NowUs() - t_lmh0);
      c->perf.tokens_stepped++;
      c->perf.total_us += (NowUs() - t_start);
      return 0;
    }

    // Overflow or empty shortlist -> 100% bit-exact full output.weight fallback!
    c->perf.cs_lmh_fallbacks++;
    if (nc16_hal_batch_begin(c->hal) != 0) {
      SetDecodeError(nc16_hal_last_error());
      return -1;
    }
    if (c->DispatchDenseLinear(c->output_weight, c->ws.x_norm, c->ws.logits, 0,
                               1) != 0)
      return -1;
    uint64_t fb_sig = 0;
    if (c->SubmitAsync(&fb_sig) != 0) return -1;
    if (c->WaitSignal(fb_sig) != 0) return -1;
  }

  // Full logits are in ws.logits
  if (out_used_full_logits) *out_used_full_logits = 1;
  if (mode == NC16_DECODE_GREEDY_CS && out_token_id) {
    const float* lg = c->WsF32(c->ws.logits);
    const uint32_t V = c->output_weight.n_out;
    int32_t best_id = 0;
    float best_val = lg[0];
    for (uint32_t i = 1; i < V; ++i) {
      if (lg[i] > best_val) {
        best_val = lg[i];
        best_id = static_cast<int32_t>(i);
      }
    }
    *out_token_id = best_id;
  }
  c->perf.lmh_us += (NowUs() - t_lmh0);
  c->perf.tokens_stepped++;
  c->perf.total_us += (NowUs() - t_start);
  return 0;
}

void nc16_decode_get_perf_stats(void* ctx,
                                nc16_decode_perf_stats_t* out_stats) {
  if (!ctx || !out_stats) return;
  *out_stats = static_cast<DecodeContext*>(ctx)->perf;
}

void nc16_decode_reset_perf_stats(void* ctx) {
  if (!ctx) return;
  static_cast<DecodeContext*>(ctx)->perf = {};
}

}  // extern "C"
