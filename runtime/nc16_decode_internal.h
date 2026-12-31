// Copyright 2026 NemoChonk-16G Contributors
// Internal shared header for the nc16 decode step modular split.
// Auto-generated from nc16_decode_step.cc; DecodeContext layout bit-exact.
#ifndef NC16_RUNTIME_DECODE_INTERNAL_H_
#define NC16_RUNTIME_DECODE_INTERNAL_H_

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
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "draft_minmax.h"
#include "gdp_ring.h"
#include "k1_repack.h"
#include "loom_gpu_hal.h"
#include "nc16_format.h"
#include "nc16_v7_wide.h"
#include "packed_slab_arena.h"
#include "omni_suffix.h"
#include "penumbra_lmhead.h"
#include "ram_budget.h"
#include "ready_first_moe.h"
#include "rls_cache.h"
#include "shannon_fast_codec.h"
#include "ssd_kv_pager.h"
#include "suffix_trie.h"
#include "tans_codec.h"
#include "uring_provider.h"


#pragma GCC visibility push(hidden)
namespace nc16_decode_internal {

inline thread_local std::string g_decode_error;

inline void SetDecodeError(const std::string& msg) { g_decode_error = msg; }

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

inline void PackFp8E4M3Kv(const float* k256, const float* v256, uint8_t* out512) {
  for (int i = 0; i < 256; ++i) out512[i] = F32ToE4M3(k256[i]);
  for (int i = 0; i < 256; ++i) out512[256 + i] = F32ToE4M3(v256[i]);
}

inline void BuildE4M3Lut(float lut[256]) {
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
  uint64_t io_tag;
  bool already_submitted;
};

struct K1ZskipDesc {
  uint32_t k_in = 0;
  uint32_t table_id = 0;
  uint64_t col_off_off = 0;
  uint64_t col_off_len = 0;
  uint64_t base_col_off = 0;
  uint64_t base_col_len = 0;
  uint64_t stream_off = 0;
  uint64_t stream_len = 0;
  uint64_t sm6_off = 0;
  uint64_t sm6_len = 0;
  bool valid = false;
};

struct K1MultiDesc {
  uint32_t n_tensors = 0;
  uint32_t k_in = 0;
  uint32_t tot_y = 0;
  uint32_t tot_grps = 0;
  uint32_t tot_rows = 0;
  uint32_t ks = 1;
  uint32_t table_id = 0;
  uint64_t tdesc_off = 0;
  uint64_t tdesc_len = 0;
  uint64_t chk_off = 0;
  uint64_t chk_len = 0;
  bool is_v6 = false;
  bool is_v7 = false;
  bool valid = false;
};

struct K1KsplitEntry {
  uint32_t ks = 0;
  uint64_t tdesc_off = 0;
  uint64_t chk_off = 0;
  uint64_t chk_len = 0;
  bool valid = false;
};

struct K1Shk2Desc {
  uint32_t n_out = 0;
  uint32_t k_in = 0;
  uint32_t stream_words = 0;
  uint32_t shift_mode = 1;
  uint64_t lut_off = 0;
  uint64_t ist_off = 0;
  uint64_t ist_len = 0;
  uint64_t orow_off = 0;
  uint64_t orow_len = 0;
  uint64_t gb_off = 0;
  uint64_t gb_len = 0;
  uint64_t base_off = 0;
  uint64_t base_len = 0;
  uint64_t stream_off = 0;
  uint64_t stream_len = 0;
  uint64_t sm6_off = 0;
  uint64_t sm6_len = 0;
  bool valid = false;
};

struct BlockK1Meta {
  K1MultiDesc gdp_multi;
  K1MultiDesc dsa_multi;
  K1KsplitEntry gdp_wo_ks;
  K1KsplitEntry dsa_wo_ks;
  K1KsplitEntry mlp_w1_ks;
  K1KsplitEntry mlp_w2_ks;
  K1KsplitEntry shared_w1_ks;
  K1KsplitEntry shared_w2_ks;
  K1KsplitEntry moe_gate_ks;
  K1KsplitEntry moe_down_ks;
  K1KsplitEntry moe_up_ks;
  K1ZskipDesc w2_zskip;
  K1Shk2Desc gdp_shk2;
  K1Shk2Desc w1_shk2;
};

struct PrefetchEntry {
  int32_t item_id = -1;
  int32_t slab_slot = -1;
  int32_t moe_layer = -1;
  uint64_t tag = 0;
  uint32_t slab_bytes = 0;
  uint8_t cls = 0;
  uint8_t priority = 1;    // 1=L+1, 2=L+2, 3=L+3/prologue/boundary, 4=draft
  float score = 0.0f;      // Descending confidence within same priority tier
  bool submitted = true;   // false while staged in userspace priority queue
  bool ready = false;
  bool abandoned = false;
  uint64_t draft_epoch = 0;  // Crystal-Ball draft epoch (0 = normal prefetch)
  bool draft_tier = false;   // true for kPrefetchDraft staged entries
};

// Compact online token_id -> M00..M05 expert frequency table (400 KiB RAM, 0% GPU).
// Predicts M00..M02 cold misses at 72-84% precision during the ~4 ms dense prologue!
struct TokenEarlyEntry {
  int32_t token_id = -1;
  uint16_t seen[6] = {};
  uint16_t exp_id[6][8] = {};
  uint16_t exp_cnt[6][8] = {};
};

// Compact online L-1 -> L co-activation Markov row (249 KiB across 27x512 experts).
struct CoActRow {
  uint16_t seen = 0;
  uint16_t dst[4] = {};
  uint16_t cnt[4] = {};
};

struct PendingDsaKv {
  int32_t dsa_idx;
  int32_t token_pos;
  int32_t slot_pos;
  uint32_t tok_idx;
};

struct VkWsLayout {
  nc16_buf_slice_t streams;
  nc16_buf_slice_t x_norm;
  nc16_buf_slice_t routed_in;
  nc16_buf_slice_t router_logits;
  nc16_buf_slice_t h_lat;
  nc16_buf_slice_t h_act;
  nc16_buf_slice_t top_w;
  nc16_buf_slice_t slot_out;
  nc16_buf_slice_t routed_sum;
  nc16_buf_slice_t routed_norm;
  nc16_buf_slice_t routed_out;
  nc16_buf_slice_t shared_in;
  nc16_buf_slice_t shared_z;
  nc16_buf_slice_t shared_a;
  nc16_buf_slice_t shared_out;
  nc16_buf_slice_t mlp_z;
  nc16_buf_slice_t mlp_a;
  nc16_buf_slice_t zskip_partial;
  nc16_buf_slice_t ks_partial2;
  nc16_buf_slice_t upd;
  // Per-layer GDP in-proj cache [32][K] so partial verify rollback replays
  // ONLY nc16_gdp_step (0 weight reads, < 0.5 ms, 0.0 ULP exact!).
  nc16_buf_slice_t gdp_gate[32];
  nc16_buf_slice_t gdp_v[32];
  nc16_buf_slice_t gdp_k[32];
  nc16_buf_slice_t gdp_q[32];
  nc16_buf_slice_t gdp_beta[32];
  nc16_buf_slice_t gdp_decay[32];
  nc16_buf_slice_t gdp_in_all[32];  // aliases gdp_gate..gdp_decay (token-major [K, 18624])
  nc16_buf_slice_t gdp_y;
  nc16_buf_slice_t dsa_q;
  nc16_buf_slice_t dsa_k;
  nc16_buf_slice_t dsa_v;
  nc16_buf_slice_t dsa_in_all;      // aliases dsa_q..dsa_v (token-major [K, 4608])
  nc16_buf_slice_t dsa_o;
  // Unique-expert MoE verify_k descriptors (max_u = max_k * 10 <= 160)
  nc16_buf_slice_t u_count_one;
  nc16_buf_slice_t u_tok_cnt;
  nc16_buf_slice_t u_tok_ids;
  nc16_buf_slice_t u_slot_ids;
  nc16_buf_slice_t u_weights;
  nc16_buf_slice_t u_desc;
  nc16_buf_slice_t u_w2_desc;
  nc16_buf_slice_t u_cnt;
  nc16_buf_slice_t u_col;
  nc16_buf_slice_t v5_alive_idx;
  // v6 HUF_PAIR verify-k per-token batch descriptors (k1 batch kernels).
  // Two banks each: bank 0 = hit call (desc_base==0), bank 1 = miss call
  // (desc_base>0), because the miss host staging runs while GPU batch 1 may
  // still be reading the hit descriptors. Per-token region strides:
  // e8 1024 B (<=20 entries x 40 B), w1/w2 512 B (<=10 entries x 48 B).
  nc16_buf_slice_t v6_vk_e8_desc;
  nc16_buf_slice_t v6_vk_w1_desc;
  nc16_buf_slice_t v6_vk_w2_desc;
  // Contiguous 128-slot v6 MoE decoded scale scratch (24 MiB -> 1 dispatch/layer!)
  nc16_buf_slice_t v6_w1_scales;
  nc16_buf_slice_t v6_w2_scales;
  // 1-CB warm verify-K router logs & abort flag
  nc16_buf_slice_t vk_abort;
  nc16_buf_slice_t vk_route_log;
  nc16_buf_slice_t vk_h_lat_log;
  nc16_buf_slice_t vk_u_cnt;
  // Cross-layer speculative router lookahead scratch (verify_k)
  nc16_buf_slice_t spec_routed_in;
  nc16_buf_slice_t spec_routed_in_xt;
  nc16_buf_slice_t spec_ks_partial;
  nc16_buf_slice_t spec_router_logits;
  // Batched K-token lm_head scratch (Penumbra or legacy CS)
  nc16_buf_slice_t lmh_ub;
  nc16_buf_slice_t lmh_shard_ids;
  nc16_buf_slice_t lmh_shard_q;
  nc16_buf_slice_t lmh_shard_logits;
  nc16_buf_slice_t lmh_tau;
  nc16_buf_slice_t lmh_surv_cnt;
  nc16_buf_slice_t lmh_overflow;
  nc16_buf_slice_t lmh_surv_ids;
  nc16_buf_slice_t lmh_surv_logits;
  nc16_buf_slice_t lmh_fb_ids;
  nc16_buf_slice_t lmh_fb_logits;
  nc16_buf_slice_t lmh_out_id;
  nc16_buf_slice_t lmh_out_logit;
  nc16_buf_slice_t lmh_dummy_uc;
  nc16_buf_slice_t lmh_dummy_ov;
  uint64_t total_bytes;
};

uint64_t ComputeVkWsLayout(uint32_t max_k, uint32_t vocab_size,
                           VkWsLayout* out, uint32_t archive_version = 0);

struct VkUniqueExpert {
  int32_t item_id = -1;
  int32_t slab_slot = -1;
  uint32_t u_idx = 0;
  uint32_t m_cnt = 0;
  int32_t tok_ids[NC16_VERIFY_MAX_K] = {};
  int32_t slot_ids[NC16_VERIFY_MAX_K] = {};
  float weights[NC16_VERIFY_MAX_K] = {};
  nc16_expert_slab_hdr_t hdr = {};
  uint64_t io_tag = 0;
  bool already_submitted = false;
};

uint32_t ExtractAliveColsFromBitmap(const uint64_t bitmap[64],
                                           uint16_t* out_cols,
                                           uint32_t max_cols);

// ---- v6 HUF_PAIR MoE wiring geometry (kernels/gpu/nc16_sfc_mxfp4.loom) ----
// All values derived from the kernel ABIs and packer/pack_v6.py; the python
// gate in tests/test_v6_file_parity.py re-derives them from the .loom sources
// and the real v6 archive so an OOB wedge like 2ecace42 is impossible.
// v6 slab flag bits live in their OWN namespace and overlap legacy bits;
// every v6 branch must be gated on Nc16IsV6Family(archive_version) first
// (v6 or v7; v7 is a strictly lossless repack of v6).
static constexpr uint32_t kV6MoeMaxSubset = 10;   // <= topk; physical slot cap
static constexpr uint32_t kV6MoeDescInts = 8;      // exp_desc row stride (i32)
static constexpr uint32_t kV6MoeW1GridX = 16;      // sfc_mx4_huf_pair_w1 grid.x
static constexpr uint32_t kV6MoeW2ZGridX = 4;      // sfc_mx4_huf_pair_w2_zskip grid.x
static constexpr uint32_t kV6MoeW2RmGridX = 3;     // sfc_mx4_huf_pair_w2_rm grid.x
static constexpr uint32_t kV6MoeXposeGridX = 6;    // nc16_v6_transpose_w2_scales grid.x (768 rows / 128-row tiles)
static constexpr uint32_t kV6MoeW1ScalesBytes = 64 * 24 * 64;   // 98304 / expert
static constexpr uint32_t kV6MoeW2ScalesBytes = 768 * 128;       // 98304 / expert
static constexpr uint32_t kV6MoeW1GroupBytes = 24 * 64;         // 1536 (sc_base unit)
static constexpr uint32_t kV6MoeW2RmScaleRowBytes = 128;        // rm sc_base unit
static constexpr uint32_t kV6MoeW2ZScaleBlkBytes = 768;         // zskip scb_base unit
static constexpr uint32_t kV6MoeW2V6HeaderBytes = 64;
static constexpr uint32_t kV6MoeW2V6Magic = 0x36563257u;        // "W2V6"
static constexpr uint32_t kV6MoeMaxKSplit = 16;
static constexpr uint32_t kV6MoeRmMetaBytesPerKs = 768 * 2 + 12 * 4;  // 1584
// alive_idx per-slot stride: 4096 u16 + 16 u16 pad so the w2_rm main loop's
// aligned u32 over-read (<= 2*na+4 bytes) stays inside the per-expert bind.
static constexpr uint32_t kV6MoeAliveStrideBytes = 4096 * 2 + 32;   // 8224
static constexpr uint64_t kV6MoeHActBytesPerSlot = 4096ULL * 4ULL;
static constexpr uint64_t kV6MoeSlotOutBytesPerSlot = 768ULL * 4ULL;

struct DecodeContext {
  // Runtime handles
  void* hal = nullptr;
  nc16::UringWeightProvider* uring = nullptr;
  nc16::UnifiedExpertCache* cache = nullptr;
  nc16::OnlineGeometricRls* rls = nullptr;
  nc16::SsdKvPager* kv_pager = nullptr;
  nc16::SuffixTrie* suffix_trie = nullptr;
  nc16::OmniSuffixEngine* omni_suffix = nullptr;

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
  uint8_t* gdp_state_host = nullptr;
  uint64_t gdp_state_bytes = 0;
  void* dsa_hot_kv_buf = nullptr;
  float* dsa_hot_kv_host = nullptr;
  void* ablit_buf = nullptr;
  void* vk_ws_buf = nullptr;
  uint8_t* vk_ws_host = nullptr;
  uint64_t vk_ws_bytes = 0;
  uint32_t vk_max_k = 0;
  uint32_t archive_version = 3;
  VkWsLayout vk = {};
  uint32_t vk_gdp_packed_mask = 0;

  // Legacy Cauchy-Schwarz lm_head index buffer (397 MiB, used if Penumbra disabled)
  void* cs_buf = nullptr;
  uint8_t* cs_host = nullptr;
  uint64_t cs_q4_nib_off = 0;
  uint64_t cs_q4_nib_len = 0;
  uint64_t cs_q4_scale_off = 0;
  uint64_t cs_q4_scale_len = 0;
  uint64_t cs_rad_off = 0;
  uint64_t cs_rad_len = 0;
  bool cs_ready = false;

  // Zero-duplicate progressive Penumbra lm_head buffer (#896, ~1,082 MiB, +366.3 MiB freed!)
  void* pen_buf = nullptr;
  uint8_t* pen_host = nullptr;
  uint32_t pen_vocab = 0;
  uint32_t pen_k = 0;
  uint32_t pen_n_chunks = 0;
  uint32_t pen_res_words_count = 0;
  uint64_t pen_q4_nib_off = 0;
  uint64_t pen_q4_nib_len = 0;
  uint64_t pen_q4_scale_off = 0;
  uint64_t pen_q4_scale_len = 0;
  uint64_t pen_rad_off = 0;
  uint64_t pen_rad_len = 0;
  uint64_t pen_row_off_off = 0;
  uint64_t pen_row_off_len = 0;
  uint64_t pen_chunk_len_off = 0;
  uint64_t pen_chunk_len_len = 0;
  uint64_t pen_res_words_off = 0;
  uint64_t pen_res_words_len = 0;
  uint64_t pen_wrad_off = 0;
  uint64_t pen_wrad_len = 0;
  uint64_t pen_inv_d_off = 0;
  uint64_t pen_inv_d_len = 0;
  bool pen_ready = false;
  bool pen_wrad_ready = false;

  // Track current MoE layer combine mode (v3=320 slots, v5 ZSKIP=160, v5 RM=10, K1=40)
  bool cur_moe_is_v5 = false;
  bool cur_moe_is_k1_batched = false;
  uint32_t cur_moe_combine_slots = 320;
  // v6 HUF_PAIR MoE: physical slot allocator for compacted staging. Each
  // dispatch call for a subset takes the next contiguous base so hit/miss
  // subsets never clobber each other; reset per MoE layer in
  // RunMoeBodyAndChainTail. v6_last_* lets the W2 (and predec e8m0) call for
  // the same subset reuse the base the W1 call assigned.
  bool cur_moe_is_v6 = false;
  uint32_t v6_next_slot = 0;
  uint32_t v6_last_base = 0;
  uint32_t v6_last_count = 0;
  int32_t v6_last_items[kV6MoeMaxSubset] = {};

  // NC16-v5 GPU load-time K-split checkpoints (~16 MiB total, saturates 40 CUs)
  struct V5KsEntry {
    uint64_t off;
    uint64_t len;
    uint32_t k_split;
  };
  void* v5_ks_buf = nullptr;
  uint64_t v5_ks_part_off = 0;
  uint64_t v5_ks_part_stride = 0;
  bool v5_ks_enabled = false;
  std::unordered_map<uint64_t, V5KsEntry> v5_ks_map;

  // Lossless async background RLS + cache LRU replay for 1-CB tokens (hides ~1.2 ms CPU!)
  std::thread rls_replay_thread;
  std::mutex rls_replay_mu;
  std::condition_variable rls_replay_cv;
  bool rls_replay_busy = false;
  bool rls_replay_stop = false;
  uint32_t rls_replay_commit_moes = 0;
  int64_t rls_replay_cache_tok = 0;
  int32_t rls_replay_rlog[28 * 16] = {};
  float rls_replay_hlog[28 * 768] = {};

  void RunRlsReplayBody(uint32_t commit_moes, int64_t cache_tok,
                        const int32_t* rlog, const float* hlog);

  void WaitAsyncRlsReplay();

  void StartAsyncRlsReplay(uint32_t commit_moes, int64_t cache_tok,
                           const int32_t* rlog, const float* hlog);

  void StopAsyncRlsReplay();

  ~DecodeContext();

  // K=1 megakernel static auxiliary & repacked ZSKIP buffers
  void* k1_aux_buf = nullptr;
  uint8_t* k1_aux_host = nullptr;
  uint64_t k1_aux_bytes = 0;
  void* k1_zskip_buf = nullptr;
  uint8_t* k1_zskip_host = nullptr;
  uint64_t k1_zskip_bytes = 0;
  void* k1_shk2_buf = nullptr;
  uint8_t* k1_shk2_host = nullptr;
  uint64_t k1_shk2_bytes = 0;
  uint64_t dense_buf_bytes = 0;
  uint64_t slab_pool_bytes = 0;
  bool enable_k1_megakernels = false;
  bool k1_aux_ready = false;
  bool k1_zskip_ready = false;
  bool k1_shk2_ready = false;
  bool disable_chained_1cb = false;
  std::vector<BlockK1Meta> k1_blocks;

  // Zero-sync 1-CB GPU router & resident descriptor table offsets inside k1_aux_buf
  // (all bounded ~5 us dispatches, ZERO GPU spin-waits!)
  static constexpr uint32_t kGpuSlotDescMaxSlots = 4096u;
  uint64_t gpu_item_to_slot_off = 0;   // [28][512] int32 (57,344 B)
  uint64_t gpu_slot_descs_off = 0;     // [4096][44] int32 (720,896 B)
  uint64_t gpu_abort_off = 0;          // [8] int32 (32 B: abort_flag, moe, dummy, snap, tok_pos, n_ctx)
  uint64_t gpu_abort_streams_off = 0;  // [9216] float (36,864 B)
  uint64_t gpu_route_log_off = 0;      // [28][16] int32 (1,792 B)
  uint64_t gpu_h_lat_log_off = 0;      // [28][768] float (86,016 B)
  uint64_t gpu_v7_ctrl0_off = 0;       // [256] i32 self-resetting atomic ctrl0 (1,024 B)
  uint64_t gpu_v7_ctrl1_off = 0;       // [256] i32 self-resetting atomic ctrl1 (1,024 B)
  // 0-FLOP tap capture (NC16_TAP_CAPTURE=1): persistent capture area at the
  // k1_aux_buf tail. x_norm slots: [5][3072] f32 (sublayers 5,21,39,57 + final
  // readout 72); meta: [8] int32; router mirror (normal path): [28][16] int32.
  bool tap_capture_enabled = false;
  uint32_t tap_valid_mask = 0;         // bit s set iff slot s was captured by the
                                       // most recent recording (meta[2] at readback)
  uint64_t gpu_tap_xnorm_off = 0;      // [5][3072] float (61,440 B)
  uint64_t gpu_tap_meta_off = 0;       // [8] int32 (32 B)
  uint64_t gpu_tap_router_off = 0;      // [28][16] int32 (1,792 B, host mirror)
  uint64_t gpu_vk_tap_xnorm_off = 0;   // [16][5][3072] float (983,040 B, verify_k per-pos)
  int32_t tap_router_host[28][16] = {};  // normal-path top-k mirror (host RAM)
  // Normal-path MoE latent mirror: the exact bf16-rounded h_lat[768] that the
  // router and the RLS predictor see, copied host-side (0 GPU dispatches).
  float tap_h_lat_host[28][768] = {};
  int32_t any_valid_v5_slot = -1;
  uint64_t chained_1cb_tokens = 0;
  uint64_t chained_1cb_aborts = 0;

  // Pre-recorded reusable 1-CB command buffer (eliminates ~1.0 ms/tok recording!)
  struct PendingDsa1Cb {
    int32_t dsa_idx;
    int32_t moe_idx;
  };
  void* cached_1cb = nullptr;
  int32_t cached_1cb_mode = -1;
  int32_t cached_1cb_ablit = -1;
  float cached_1cb_csm = -9999.0f;
  bool cached_1cb_used_cs = false;
  bool cached_1cb_used_pen = false;
  uint32_t cached_1cb_moe_blocks[28] = {};
  PendingDsa1Cb cached_1cb_dsa_log[16] = {};
  uint32_t cached_1cb_n_dsa_log = 0;
  uint32_t cached_1cb_tap_mask = 0;  // tap_valid_mask saved at reusable-CB record

  // Slab pool & fast O(1) slot allocator (supports uniform OR 3-class pool;
  // slot_hdrs indexed by slab_slot saves 6.7 MiB vs item_id-indexed array!)
  uint64_t slab_slot_bytes = 0;
  uint32_t slab_num_slots = 0;
  bool slab_direct_io_safe = false;
  bool use_multiclass_slabs = false;
  uint32_t slab_class_counts[3] = {};
  uint32_t slab_class_cache_caps[3] = {};
  uint64_t slab_class_slot_bytes[3] = {};
  std::vector<uint64_t> slot_byte_off;
  std::vector<uint8_t> slot_class;
  std::vector<uint8_t> item_class;
  std::vector<int32_t> free_slots;
  std::vector<int32_t> class_free_slots[3];
  std::vector<int32_t> deferred_free_slots;
  std::vector<int32_t> item_to_slot;
  std::vector<nc16_expert_slab_hdr_t> slot_hdrs;
  // #1035 packed slab arena (init.slab_packed_arena != 0): variable-size
  // page-granular span allocator over slab_pool_bytes. slot_byte_off[slot]
  // is assigned dynamically at AllocFreeSlot time; slot_alloc_bytes_ tracks
  // the rounded span size per slot for ReturnFreeSlot. Null in legacy mode.
  std::unique_ptr<nc16::PackedSlabArena> slab_arena_;
  std::vector<uint64_t> slot_alloc_bytes_;
  nc16::AlignedSlabPool fallback_bounce;
  int32_t global_cache_tok = 0;

  // Boot order_table preloader + prefill-histogram warm seeding (#1060 follow-up).
  // NC16_WARM_SEED (default 1): accumulate per-layer router top-k activation
  // counts host-side (zero GPU dispatches, 10 increments per MoE layer per
  // token) so the engine can seed the expert cache with the prompt's hottest
  // experts after prefill. Counts are read+reset through
  // nc16_decode_read_router_hist.
  bool warm_seed_hist_enabled = false;
  std::vector<uint32_t> warm_seed_counts;  // [n_moe_layers * n_experts] u32
  uint64_t warm_seed_tokens = 0;

  // H1c zero-admit rejected speculative tails (NC16_H1C, default 1). During a
  // sequential verify-K window every expert Access is polluted (no logical
  // admission, no EMA/reuse update, no eviction) and physical first-loads are
  // recorded per stepped token; RLS ObserveLayer/EndToken are deferred into a
  // per-token log. verify_commit then evicts rejected tokens' first-loaded
  // experts and replays accepted tokens causally (preds + Access + Observe),
  // so only accepted tokens update residency/RLS. Outside windows every flag
  // is false and behavior is bit-identical to baseline.
  bool h1c_enabled = false;
  bool h1c_window = false;
  uint32_t h1c_cur_tok = 0;
  int64_t h1c_cur_cache_tok = 0;
  // Per stepped token: accessed item ids (causal order) and first-loads.
  std::vector<std::vector<int32_t>> h1c_tok_access;
  std::vector<std::vector<std::pair<int32_t, int32_t>>> h1c_tok_newslots;
  // Per stepped token deferred RLS observation log entries.
  struct H1cRlsEntry {
    uint32_t moe_idx;
    float h_lat[768];
    int32_t top10[16];
  };
  std::vector<std::vector<H1cRlsEntry>> h1c_rls_log;
  std::vector<int64_t> h1c_tok_cache_tok;
  std::vector<int32_t> h1c_tok_input_id;
  bool h1c_batched = false;

  // #1018 Crystal-Ball live hot-loop staging (UringPriorityQueue draft tier).
  std::unique_ptr<nc16::UringPriorityQueue> cb_queue;
  uint32_t cb_active_epoch = 0;
  std::vector<int32_t> horizon_tokens;

  // Cross-layer async SpecPrefetch state (zero cache pollution!)
  static constexpr uint32_t kSpecMaxDepth = 4u;
  static constexpr uint32_t kTokenTableSlots = 2048u;
  static constexpr uint32_t kTokenEarlyLayers = 6u;
  bool enable_spec_prefetch = false;
  uint32_t spec_prefetch_max_per_layer = 6;
  float spec_prefetch_min_score = 0.0f;
  uint32_t spec_lookahead_depth = 4;
  uint32_t spec_max_active = 10;
  uint32_t spec_hw_qd = 4;        // Target kernel NVMe QD (WD PC SN5000S sweet spot)
  uint32_t spec_max_ready = 16;   // Max completed prefetches staged in RAM (0 NVMe load)
  float spec_depth_margin = 0.14f;
  bool spec_enable_boundary_prefetch = false;
  bool spec_enable_prologue_prefetch = true;  // TokenExpertTable M00..M02 during ~4ms prologue
  bool spec_defer_on_miss = true;
  bool spec_backfill_qd = true;   // Demand-first QD=4 backfill + userspace priority staging
  // Ready-first out-of-order MoE execution (NC16_READY_FIRST_MOE=1, default
  // off): tracks demand-miss completions incrementally so each miss slab
  // header is materialized the moment its own read completes instead of
  // stalling the whole layer on the slowest tag. See runtime/ready_first_moe.h
  // and results/READY_FIRST_MOE_REPORT.md.
  bool ready_first_moe = false;
  bool rf_gpu_dispatch = true;      // True Ready-First per-CQE GPU miss dispatch (0.0 ULP exact)
  bool k1_wave_fuse = true;         // Wave-fuse pipelined K1 MoE (hit w1||gdp_step, w2||gdp_wo, 0-miss 1-CB merge)
  bool k1_prelaunch_mixer = true;   // Prelaunch CB-Mixer behind Step A to hide cpu_route wakeup bubble
  bool hide_spec_cpu = true;        // Hide IssueRouterLookaheadPrefetches + prefetch submit behind GPU Batch 1 / 0-miss CB
  bool early_demand_submit = true;  // Fire O_DIRECT demand misses BEFORE rls->PredictLayer / cache->Access
  bool runway_qd_cap = true;        // Cap miss-layer prefetch backfill QD to 2 when next block is immediately MoE (nm==0)
  nc16::ReadyFirstMissTracker rf_tracker;
  int32_t spec_cand_b_idx[kSpecMaxDepth] = {-1, -1, -1, -1};
  uint32_t spec_cand_count = 0;
  uint32_t consec_zero_miss_layers = 0;
  uint64_t next_io_tag = 1;
  uint64_t spec_staged_cancelled_zero_io = 0;
  int32_t cur_step_token_id = -1;
  int32_t prev_moe_layer_idx = -1;
  int32_t prev_moe_top10[16] = {};
  uint32_t prev_moe_topk = 0;
  std::vector<PrefetchEntry> active_prefetches;
  std::vector<uint8_t> prefetch_item_mask;
  std::vector<TokenEarlyEntry> token_early_table;
  std::vector<CoActRow> coact_table;

  // Embedding & model geometry
  uint64_t embed_offset = 0;
  uint32_t embed_rows = 0;
  uint32_t embed_cols = 0;
  uint32_t embed_row_stride = 0;
  // Direct-mapped 256-entry BF16 embedding row cache (1.5 MiB -> ~0.002 ms hit vs 1.0 ms O_DIRECT!)
  static constexpr uint32_t kEmbedCacheSlots = 256u;
  std::vector<int32_t> embed_cache_tags;
  std::vector<uint16_t> embed_cache_bf16;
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

  uint64_t lut_offs[NC16_DECODE_MAX_TABLES] = {};
  uint8_t lut_valid[NC16_DECODE_MAX_TABLES] = {};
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
  std::vector<float> cached_router_biases;  // [n_moe_layers * n_experts] L1/L2 cached
  std::vector<float> pred_all_buf;
  // End-to-end eviction guidance (Crystal-Ball p_need) + per-item protect mask
  // for pinned / in-flight slabs. Guidance buffer is copied into the cache on
  // update; protect mask is zero-copy and updated in place by the hot loop.
  std::vector<float> eviction_guidance_buf;
  bool eviction_guidance_active = false;
  std::vector<uint8_t> cache_protect_mask;
  uint64_t eviction_guidance_updates = 0;
  std::vector<int32_t> evicted_scratch;
  std::vector<nc16::SlabReadRequest> uring_reqs_scratch;
  std::vector<nc16::SlabReadCompletion> uring_comps_scratch;
  std::vector<PendingDsaKv> pending_dsa_kv;
  std::vector<uint8_t> dsa_page_tmp;
  float e4m3_lut[256] = {};

  // Verify-K rollback & RLS commit scratch (allocated only when vk_max_k > 0)
  std::vector<uint8_t> gdp_state_backup;
  void* gdp_snap_buf = nullptr;          // GPU-side 30.19 MiB GDP anchor (0.15ms GPU copy vs 3.5ms CPU!)
  bool vk_gdp_snap_on_gpu = false;
  bool vk_gdp_snap_recorded = false;
  nc16::GdpSpecRing* gdp_spec_ring = nullptr;  // Optional Level-1 GDP spec ring hook
  nc16::DsaKvRollbackRing dsa_kv_rollback;     // 8-layer exact DSA hot-KV rollback (256 KiB)
  uint32_t vk_last_k_init = 0;
  uint32_t vk_last_k_executed = 0;
  int32_t vk_input_tokens[NC16_VERIFY_MAX_K] = {};
  // Sequential bit-exact verify-K (v6 default): K exact K=1 step_token calls
  // with per-step FP32 GDP snapshots; commit restores the accepted prefix.
  bool vk_seq_active = false;
  bool vk_seq_defer_kv = false;
  bool vk_seq_has_gdp = false;
  uint32_t vk_seq_k = 0;
  int32_t vk_seq_pos0 = 0;
  std::vector<uint8_t> vk_seq_gdp_snaps;   // (k+1) * gdp_state_bytes
  std::vector<uint8_t> vk_seq_ring_snaps;  // k * n_dsa_layers * 2 * 256 * 4
  uint32_t vk_cum_cold[NC16_VERIFY_MAX_K] = {};
  double vk_cum_cold_f64[NC16_VERIFY_MAX_K] = {};
  float vk_path_probs[NC16_VERIFY_MAX_K] = {};
  bool vk_has_path_probs = false;
  bool dflash_taps_enabled = false;
  uint32_t dflash_taps_count = 0;
  std::vector<float> dflash_tap_buf;  // [vk_max_k * 5 * dim] when enabled (<= 960 KiB)
  std::vector<PendingDsaKv> vk_pending_dsa_kv;
  std::vector<float> vk_rls_h_lat_cache;     // [n_moe_layers * vk_max_k * expert_latent_dim]
  std::vector<int32_t> vk_rls_top10_cache;   // [n_moe_layers * vk_max_k * topk]
  std::vector<uint8_t> vk_rls_layer_valid;   // [n_moe_layers]

  // Performance counters
  nc16_decode_perf_stats_t perf = {};

  // Optional per-stage live GPU profiler (enabled ONLY when NC16_PROFILE_STAGES=1 or NC16_PROFILE_K1=1)
  bool profile_stages = false;
  bool profile_k1 = false;
  uint32_t profile_warmup_tokens = 8;
  uint32_t profile_tokens_done = 0;

  // Optional 72-layer NVMe/GPU Gantt timeline tracer (NC16_GANTT_TRACE=1, 0 overhead when off)
  bool gantt_trace = false;
  struct GanttLayer {
    int32_t b_idx = -1;
    int32_t ltype = 0;
    uint32_t n_non_moe_after = 0;
    uint32_t n_hit = 0;
    uint32_t n_miss = 0;
    uint32_t miss_bytes = 0;
    uint32_t pf_rdy_hit = 0;
    uint32_t pf_inf_hit = 0;
    uint32_t inf_before_reap = 0;
    uint32_t reaped_start = 0;
    uint32_t inf_after_reap = 0;
    uint32_t dem_sub = 0;
    uint32_t pf_sub = 0;
    uint32_t inf_after_sub = 0;
    uint32_t refill_sub = 0;
    uint32_t inf_after_refill = 0;
    uint32_t staged_cnt = 0;
    uint32_t active_rdy_cnt = 0;
    uint32_t free_slots_cnt = 0;
    uint32_t spec_cands = 0;
    uint32_t t_wait_sig_0 = 0;
    uint32_t t_wait_sig_1 = 0;
    uint32_t t_route_1 = 0;
    uint32_t t_sub_1 = 0;
    uint32_t t_b1_1 = 0;
    uint32_t t_obs_1 = 0;
    uint32_t t_io_1 = 0;
    uint32_t t_refill_1 = 0;
    uint32_t t_b2_1 = 0;
    uint32_t n_cqe = 0;
    uint32_t cqe_ts[16] = {};
  };
  struct GanttToken {
    uint32_t seq = 0;
    int32_t token_id = -1;
    int32_t token_pos = -1;
    int32_t mode = 0;
    uint64_t t0_us = 0;
    uint32_t tot_us = 0;
    uint32_t embed_us = 0;
    uint32_t prolog_pf_sub = 0;
    uint32_t prolog_pf_us = 0;
    uint32_t prolog_gpu_us = 0;
    uint32_t lmh_wait_0 = 0;
    uint32_t lmh_wait_1 = 0;
    uint32_t lmh_end_inf = 0;
    GanttLayer layers[28];
  };
  std::vector<GanttToken> gantt_tokens;
  GanttToken* gantt_cur = nullptr;
  void PrintGanttTrace() const;
  struct StageBuckets {
    uint64_t tokens = 0;
    uint64_t flushes = 0;
    uint64_t mlp_w1 = 0, mlp_relu2 = 0, mlp_w2 = 0;
    uint64_t gdp_wo_gate = 0, gdp_wv = 0, gdp_wk = 0, gdp_wq = 0;
    uint64_t gdp_w_beta = 0, gdp_w_decay = 0, gdp_step = 0, gdp_wo = 0;
    uint64_t dsa_qkv = 0, dsa_attn = 0, dsa_wo = 0;
    uint64_t moe_step_a_norm = 0, moe_gate = 0, moe_down = 0;
    uint64_t moe_e8m0_w1 = 0, moe_w1 = 0, moe_e8m0_w2 = 0, moe_w2 = 0;
    uint64_t moe_combine = 0, moe_lnorm = 0, moe_up = 0, moe_add_write = 0;
    uint64_t shared_norm = 0, shared_w1 = 0, shared_relu2 = 0, shared_w2 = 0;
    uint64_t streams_rw = 0;
    uint64_t pen_readout = 0, pen_screen = 0, pen_eval_tau = 0;
    uint64_t pen_collect = 0, pen_eval_ids = 0, pen_fallback = 0, pen_argmax = 0;
    uint64_t h_act_nz = 0, h_act_tot = 0;
    uint64_t shared_a_nz = 0, shared_a_tot = 0;
    uint64_t mlp_a_nz = 0, mlp_a_tot = 0;
  } stg = {};

  bool ProfActive() const;
  bool ProfDisableK1() const;

  int ProfSyncFlush(uint64_t* bucket_us);

  void PrintStageProfile() const;

  // Helpers
  float* WsF32(const nc16_buf_slice_t& s);
  int32_t* WsI32(const nc16_buf_slice_t& s);
  uint64_t DsaLayerBytes() const;
  uint64_t DsaHotKOff(int32_t dsa_idx) const;
  uint64_t DsaHotVOff(int32_t dsa_idx) const;

  int Dispatch(void* kernel, uint32_t gx, uint32_t gy, uint32_t gz,
               const uint64_t* scalars, uint32_t n_scalars, void* const* bufs,
               const uint64_t* offs, const uint64_t* lens, uint32_t n_bufs,
               int barrier_after);

  int SubmitAsync(uint64_t* out_sig, bool device_only = false);

  int WaitSignal(uint64_t sig);

  uint64_t SlotBaseOff(int32_t slot) const;
  uint8_t ItemClass(int32_t iid) const;
  uint32_t FreeSlotCount(uint8_t cls) const;
  // need_bytes: requested slab bytes (expert_toc[iid].slab_bytes). Ignored in
  // legacy fixed-slot mode; in #1035 packed mode the arena span is allocated
  // for exactly this size (rounded to the arena granularity).
  int32_t AllocFreeSlot(uint8_t cls, uint64_t need_bytes = 0);
  int32_t EvictForArenaSlot(uint8_t cls, uint64_t need_bytes,
                            const int32_t* pinned, uint32_t n_pinned);
  void ReturnFreeSlot(int32_t slot);
  void FlushDeferredFreeSlots();

  // H1c/warm-seed helpers (boot preload + verify-window zero-admit).
  // Releases the physical slots of logically evicted items outside any
  // in-flight token (init-time preload, verify_commit replay): unpublishes the
  // item -> slot mapping and returns the slot to the free list.
  void ReleaseEvictedItems(const std::vector<int32_t>& evicted);

  // Records one expert access for the active H1c verify window token.
  void H1cRecordAccess(int32_t iid);
  void H1cRecordAccessForTok(uint32_t tok, int32_t iid);

  // Records a physical first-load (new slot allocation) for the active window
  // token; verify_commit evicts these for rejected tail tokens.
  void H1cRecordNewSlot(int32_t iid, int32_t slot);
  void H1cRecordNewSlotForTok(uint32_t tok, int32_t iid, int32_t slot);

  // Batched verify_k: append per-token/per-layer RLS log entries for causal
  // accepted-prefix replay at verify_commit.
  void H1cRecordBatchRls(uint32_t moe_idx, uint32_t k_cur,
                         const float* h_lat_all,
                         const int32_t top10[][16], uint32_t k_topk);

  // H1c exhaustion relief: evicts the OLDEST still-mapped physical first-load
  // recorded for an EARLIER token of the active window (strictly before
  // h1c_cur_tok, whose step fully completed, so no io is in flight), skipping
  // slots pinned by the caller's in-flight top-k loop. Window loads were never
  // logically admitted, so dropping them cannot pollute logical residency;
  // compute stays correct because every layer re-checks physical residency and
  // re-loads on miss. Returns false when no evictable window load remains.
  bool H1cEvictOldestWindowLoad(const int32_t* pinned, uint32_t n_pinned);

  // RLS observation with H1c deferral: inside a verify window the observation
  // is logged per stepped token and replayed at verify_commit for accepted
  // tokens only; outside windows it forwards immediately (baseline behavior).
  void ObserveLayerOrDefer(uint32_t moe_idx, const float* h_lat,
                           const int32_t* top10, uint32_t k);

  // Abandons an active H1c window without any commit processing (error paths).
  void H1cWindowAbort();

  // H1c window commit (called from nc16_decode_verify_commit): rejected tail
  // tokens' physical first-loads are evicted/unpublished, then accepted tokens
  // are replayed causally (preds + real Access + RLS observation) so ONLY
  // accepted tokens update cache residency and RLS predictor state.
  void H1cCommitWindow(uint32_t n_accepted, uint32_t k_exec);

  void ProcessCqeCompletions(
      const std::vector<nc16::SlabReadCompletion>& comps);

  // Materializes every demand miss whose own O_DIRECT read has completed (or
  // all of them when force_all). Ready-first path only. Returns 0, or -1
  // after SetDecodeError on corrupt slab magic.
  int MaterializeReadyMisses(const MissReqInfo* miss_reqs, uint32_t n_miss,
                             SlotDispatchInfo* miss_slots, bool* rf_done,
                             bool force_all = false);

  // Ready-first incremental demand wait (NC16_READY_FIRST_MOE=1, default
  // off). Reaps demand CQEs one at a time and materializes each miss slab
  // header the moment its own read completes, overlapping CPU
  // materialization with the remaining NVMe latency instead of stalling the
  // whole layer on the slowest tag via WaitForTags(ALL). GPU miss-compute
  // dispatch is unchanged (descriptor-bank layout constraint); per-miss
  // early GPU dispatch is the integration seam proven live in
  // tests/bench_ready_first_moe.cc. Falls back to the classic wait-all path
  // for any untracked straggler and force-materializes the rest: never
  // hangs (exits when in-flight drains) and never changes results vs the
  // default path. Returns 0 or -errno.
  int ReadyFirstWaitDemand(const uint64_t* demand_tags, uint32_t n_demand_tags,
                           const MissReqInfo* miss_reqs, uint32_t n_miss,
                           SlotDispatchInfo* miss_slots, bool* rf_done,
                           bool k1_early_dispatch = false,
                           bool* rf_dispatched = nullptr,
                           uint32_t* out_dispatched_cnt = nullptr,
                           uint32_t backfill_qd = 0u);

  // #1018 Crystal-Ball live path: stage candidates into UringPriorityQueue
  // (draft tier, byte-budgeted, epoch-tagged), activate pending entries into
  // the slab-aware userspace prefetch queue, cancel stale epochs zero-I/O or
  // as H1c polluted in-flight, and promote valid epochs.
  int StageCrystalBallPrefetch(const int32_t* layers, const int32_t* experts,
                               const float* probs, const int32_t* modes,
                               uint32_t n, uint32_t epoch);
  int PumpCrystalBallPrologue(uint32_t max_layer, uint32_t max_submit);
  int GetResidentBitmap(uint64_t* out_words, uint32_t n_words) const;
  void ActivatePendingCrystalBall();
  void DrainNonEpochPrefetches(uint32_t keep_epoch);
  uint32_t CancelCrystalBallEpoch(uint32_t min_epoch);
  uint32_t CommitCrystalBallEpoch(uint32_t valid_epoch);
  void IssueHorizonPrefetches(uint32_t cur_moe_idx);
  // End-to-end eviction guidance: copy n_moe_layers*n_experts scores in the
  // item_exp layout into the live UnifiedExpertCache (SetEvictionGuidance).
  int SetEvictionGuidance(const float* scores, uint32_t n_scores);
  // Hot-loop helpers: mark/unmark pinned/in-flight items in the cache protect
  // mask and keep prefetch_item_mask + protect mask in sync.
  void MarkCacheProtected(int32_t iid, uint8_t on);
  void SetPrefetchMask(int32_t iid, uint8_t on);
  void ClearCacheProtection(const int32_t* iids, uint32_t n);

  uint32_t InFlightPrefetchCount() const;

  uint32_t ReadyPrefetchCount() const;

  // Promotes highest-priority staged prefetches from userspace into kernel SQEs
  // up to `spec_hw_qd` (keeping SN5000S at peak QD=4 without letting L+2/L+3
  // starve L's demand misses or L+1's high-confidence prefetches!).
  void PumpStagedPrefetches(std::vector<nc16::SlabReadRequest>& out_reqs,
                            uint32_t pending_demand_reads,
                            uint32_t hw_qd_override = 0u,
                            uint32_t max_ready_override = 0u,
                            uint32_t min_res_override = 0u,
                            bool allow_draft_tier = true);

  // Reclaim up to `need` completed-but-unadopted prefetch slots for `cls`
  // so demand misses can never starve on slab pool pressure.
  uint32_t ReclaimReadyPrefetches(uint8_t cls, uint32_t need = 1u);

  void ObserveTokenEarlyAndCoAct(uint32_t moe_idx, const int32_t* top10,
                                 uint32_t k_cnt);

  // Zero-GPU dense prologue prefetcher: uses TokenExpertTable to prefetch
  // high-confidence (72-84% prec) M00..M02 cold experts during the ~4 ms
  // pre-MoE-0 dense window (4x MLP + 4x GDP) when NVMe is otherwise 100% idle!
  void IssuePrologueTokenPrefetches(int32_t token_id,
                                    std::vector<nc16::SlabReadRequest>& out_reqs);

  void DrainAllPrefetches();

  void ReleaseStalePrefetches(int32_t max_layer_done);

  // Multi-layer speculative router(L+1..L+D) lookahead prefetch: evaluates
  // upcoming MoE blocks' speculative router logits (computed concurrently inside
  // RecordMoeStepA(L) with 0 extra sync!), fuses L->L+1 CoAct Markov & early
  // TokenExpertTable priors, stages candidates in userspace priority order, and
  // promotes up to spec_hw_qd (QD=4) into NVMe!
  void IssueRouterLookaheadPrefetches(
      std::vector<nc16::SlabReadRequest>& out_reqs,
      uint32_t pending_demand_reads = 0u, bool stage_only = false,
      const float* spec_logits_override = nullptr);

  // Multi-token verify_k cross-layer speculative router(L+1..L+D) lookahead:
  // deduplicates top-10 cold experts across t=0..k_cur-1, weights by draft
  // path probability (or prefix decay), stages in userspace priority order,
  // and promotes into NVMe up to hw_qd_override.
  void VkIssueRouterLookaheadPrefetches(
      uint32_t k_cur, std::vector<nc16::SlabReadRequest>& out_reqs,
      uint32_t pending_demand_reads = 0u, bool stage_only = false,
      uint32_t hw_qd_override = 0u, uint32_t max_ready_override = 0u,
      uint32_t min_res_override = 0u, bool allow_draft_tier = true);

  void IssueSpecPrefetches(uint32_t start_moe_layer, uint32_t lookahead,
                           std::vector<nc16::SlabReadRequest>& out_reqs,
                           uint32_t per_layer_cap = 3u,
                           double min_rls_score = 0.08);

  bool UseK1FastPath() const;

  bool UseK1MoeBatched(const SlotDispatchInfo* subset,
                              uint32_t count) const;

  int DispatchK1Multi(const K1MultiDesc& md, const nc16_buf_slice_t& x_ws,
                      const nc16_buf_slice_t& y_ws, int barrier_after);

  bool UseV7FusedKsplit(const nc16_dense_lin_desc_t& d) const;
  int DispatchK1V7Fused(uint32_t n_tensors, uint32_t k_in, uint32_t tot_y,
                        uint32_t tot_rows, uint32_t n_gx, uint32_t ks,
                        int32_t mode, uint64_t tdesc_off, uint64_t chk_off,
                        uint64_t chk_len, const nc16_buf_slice_t& x_ws,
                        const nc16_buf_slice_t& part_ws, uint32_t ctrl_slot,
                        const nc16_buf_slice_t& wl, const nc16_buf_slice_t& rl,
                        const nc16_buf_slice_t& y_ws, int barrier_after);
  int DispatchK1KsplitOnly(const nc16_dense_lin_desc_t& d,
                           const K1KsplitEntry& ke,
                           const nc16_buf_slice_t& x_ws,
                           const nc16_buf_slice_t& part_ws, int barrier_after);

  uint32_t Dwz48Ks() const;

  uint32_t Dwz48Partials() const;

  int DispatchDwz48Only(const nc16_dense_lin_desc_t& d,
                        const nc16_buf_slice_t& x_ws, int barrier_after);

  int DispatchK1Combine(uint32_t n_out, uint32_t ks, int32_t mode,
                        const nc16_buf_slice_t& part_ws,
                        const nc16_buf_slice_t& add_ws,
                        const nc16_buf_slice_t& wl, const nc16_buf_slice_t& rl,
                        const nc16_buf_slice_t& y_ws, int barrier_after);

  int DispatchK1W2ZskipOnly(const K1ZskipDesc& zd,
                            const nc16_buf_slice_t& x_ws, int barrier_after);

  int DispatchK1W2ZskipAndCombine(const K1ZskipDesc& zd,
                                  const nc16_buf_slice_t& x_ws, int32_t mode,
                                  const nc16_buf_slice_t& wl,
                                  const nc16_buf_slice_t& rl,
                                  const nc16_buf_slice_t& y_ws,
                                  int barrier_after);

  int DispatchK1Shk2(const K1Shk2Desc& sd, const nc16_buf_slice_t& x_ws,
                     const nc16_buf_slice_t& y_ws, int32_t add_flag,
                     int barrier_after);

  // ---- v7 wave32 b128 wide-bitstream dispatch (nc16_v7_wide.cc) ----
  // Auto-selected when archive_version == NC16_VERSION_V7 with env override
  // NC16_V7_WIDE=0/1; exact launch ABIs per docs/V7_WIDE_BITSTREAM_ABI.md.
  bool v7_wide_active() const;
  inline uint64_t SlabW1ExtentBytes(const nc16_expert_slab_hdr_t& h) const {
    const uint64_t align = (h.flags & NC16_SLAB_FLAG_V7_ALIGN512)
                               ? static_cast<uint64_t>(NC16_V7_SLAB_ALIGN)
                               : static_cast<uint64_t>(NC16_PAGE_ALIGN);
    return nc16_align_up(h.payload_bytes, align);
  }
  inline uint32_t MinW1StreamBytes(const nc16_expert_slab_hdr_t& h) const {
    return (h.flags & NC16_SLAB_FLAG_V7_W1_B128) ? 64u : 512u;
  }
  inline uint64_t W2StreamAlignBytes(const nc16_expert_slab_hdr_t& h) const {
    return (h.flags & NC16_SLAB_FLAG_V7_ALIGN512)
               ? static_cast<uint64_t>(NC16_V7_W2_STREAM_ALIGN)
               : static_cast<uint64_t>(NC16_PAGE_ALIGN);
  }
  int DispatchV7Shk2Multi(const nc16::V7Shk2MultiArgs& a, int barrier_after);
  int DispatchV7Shk2Ksplit(const nc16::V7Shk2KsplitArgs& a, int barrier_after);
  int DispatchV7HufPairW1(const nc16::V7HufW1Args& a, int barrier_after);
  int DispatchV7HufPairW2Zskip(const nc16::V7HufW2Args& a, int barrier_after);
  int DispatchV7Shk2VerifyK(const nc16::V7VerifyKArgs& a, int barrier_after);

  int DispatchK1E8m0Batch(const SlotDispatchInfo* subset, uint32_t count,
                          uint64_t desc_rel_off, int barrier_after,
                          uint32_t mask = 3u);

  int DispatchK1MoeW1Batch(const SlotDispatchInfo* subset, uint32_t count,
                           uint64_t desc_rel_off, int barrier_after);

  int DispatchK1MoeW2Batch(const SlotDispatchInfo* subset, uint32_t count,
                           uint64_t desc_rel_off, int barrier_after);

  // Sync a single expert item's residency + 44-i32 descriptor row into k1_aux_buf
  // for the 1-CB GPU router (no-op if k1_aux_buf not yet initialized).
  void SyncGpuSlotEntry(int32_t iid, int32_t slab_slot,
                        const nc16_expert_slab_hdr_t* hdr);

  void RebuildGpuSlotTable();

  int DispatchK1GpuRouteTop10(const nc16_block_desc_t& b, int barrier_after);

  int DispatchK1E8m0BatchPrebuilt(uint32_t count, int barrier_after);

  int DispatchK1MoeW1BatchPrebuilt(uint32_t count, int barrier_after);

  int DispatchK1MoeW2BatchPrebuilt(uint32_t count, int barrier_after);

  void FlushPendingDsaKv();

  float* VkF32(const nc16_buf_slice_t& s);
  int32_t* VkI32(const nc16_buf_slice_t& s);

  // ---- NC16_VK_BISECT debug hook (env-gated; production no-op) ----
  // When NC16_VK_BISECT=<dir> is set, the batched verify_k path runs fully
  // synchronous per block (chain tail disabled) and dumps token-0 residual /
  // intermediate slices to <dir>/<tag>_<slice>.bin. tests/bisect_vk_k1.py
  // diffs them against the K=1 path (driven block-by-block via
  // nc16_decode_run_block + nc16_decode_debug_dump_ws) to pinpoint the first
  // diverging block / sub-op between step_token and batched verify_k.
  static const char* BisectDir();
  bool BisectActive() const;
  void BisectWriteFile(const char* tag, const char* slice, const void* data,
                       uint64_t bytes) const;
  // Dumps token-0 slices from the vk workspace (from_vk=true) or the K=1 ws
  // workspace. vk slices are token-major [K, ...], so token 0 starts at
  // s.off; ws slices are single-token already.
  void BisectDumpSlices(const char* tag, bool from_vk) const;

  const V5KsEntry* FindV5Ksplit(const nc16_dense_lin_desc_t& d) const;

  int InitV5Ksplit();

  int DispatchV5KsplitStage1Ex(const nc16_dense_lin_desc_t& d,
                               const V5KsEntry& ks, void* part_buf,
                               uint64_t part_off, uint64_t part_len,
                               void* x_buf, uint64_t x_off, uint64_t x_len,
                               uint32_t n_tokens, int barrier_after);

  int DispatchV5KsplitStage2Ex(const nc16_dense_lin_desc_t& d,
                               const V5KsEntry& ks, void* part_buf,
                               uint64_t part_off, uint64_t part_len,
                               void* y_buf, uint64_t y_off, uint64_t y_len,
                               uint32_t n_tokens, int32_t add_flag,
                               int barrier_after);

  bool HasVkV5KsplitKernel() const;

  int DispatchV5KsplitStage1(const nc16_dense_lin_desc_t& d,
                             const V5KsEntry& ks, uint32_t part_slot,
                             void* x_buf, uint64_t x_off, uint64_t x_len,
                             int barrier_after);

  int DispatchV5KsplitStage2(const nc16_dense_lin_desc_t& d,
                             const V5KsEntry& ks, uint32_t part_slot,
                             void* y_buf, uint64_t y_off, uint64_t y_len,
                             int32_t add_flag, int barrier_after);

  int DispatchDenseLinearEx(const nc16_dense_lin_desc_t& d, void* x_buf,
                            uint64_t x_off, uint64_t x_len, void* y_buf,
                            uint64_t y_off, uint64_t y_len, uint32_t n_tokens,
                            int32_t add_flag, int barrier_after,
                            const nc16_buf_slice_t* wl = nullptr,
                            const nc16_buf_slice_t* rl = nullptr,
                            int32_t combine_mode = 0);

  int DispatchDenseLinear(const nc16_dense_lin_desc_t& d,
                          const nc16_buf_slice_t& x_ws,
                          const nc16_buf_slice_t& y_ws, int32_t add_flag,
                          int barrier_after,
                          const nc16_buf_slice_t* wl = nullptr,
                          const nc16_buf_slice_t* rl = nullptr,
                          int32_t combine_mode = 0);

  int DispatchReadStreamsRmsNorm(const nc16_buf_slice_t& read_logit,
                                 const nc16_buf_slice_t& norm_w,
                                 const nc16_buf_slice_t& out_ws,
                                 int barrier_after);
  int DispatchReadStreamsRmsNormDual(
      const nc16_buf_slice_t& rl0, const nc16_buf_slice_t& nw0,
      const nc16_buf_slice_t& out0, const nc16_buf_slice_t& rl1,
      const nc16_buf_slice_t& nw1, const nc16_buf_slice_t& out1,
      int barrier_after);

  // 0-FLOP tap capture (NC16_TAP_CAPTURE=1): bit-exact f32 copy of ws.x_norm
  // into the persistent capture slot for this sublayer. tap_slot: 0..3 for
  // sublayers {5,21,39,57}, 4 for the final readout (72). No-op when capture
  // is disabled or the tap_copy kernel is missing -> zero extra dispatches,
  // bit-identical default behavior. The copy is chained into the same command
  // buffer as the norm dispatch that produced x_norm, so it observes the
  // exact pre-overwrite value in every execution path (normal, prelaunch,
  // warm reusable 1-CB).
  int MaybeCaptureTap(int32_t tap_slot, int barrier_after);
  int VkMaybeCaptureTap(uint32_t tok_idx, int32_t tap_slot, int barrier_after);
  int VkCaptureTapRows(uint32_t k_cur, int32_t tap_slot, int barrier_after);

  // Maps a block's sub_idx to its tap slot, or -1 when not a tap sublayer.
  static int32_t TapSlotForSubIdx(int32_t sub_idx);

  int DispatchWriteStreams(const nc16_buf_slice_t& write_logit,
                           const nc16_buf_slice_t& ret_logit,
                           int barrier_after);

  // `abliterate` is the per-request steer_mode: 0=OFF, 1=FALSE_REFUSAL_ONLY
  // (NCAB v2 decoupled 2-signal gate with harm guard), 2=FULL_SUPPRESS
  // (v2 gate without harm guard). Legacy 0/1 callers are unaffected; legacy
  // v1 vector blocks treat any nonzero value as "enabled".
  int DispatchMaybeAbliterate(const nc16_block_desc_t& b, int32_t abliterate);

  int DispatchGdpStepBuffers(const nc16_block_desc_t& b,
                             uint64_t gate_off, uint64_t v_off, uint64_t k_off,
                             uint64_t q_off, uint64_t beta_off,
                             uint64_t decay_off, int barrier_after,
                             bool gated_abort = false);

  int DispatchGdpMixer(const nc16_block_desc_t& b,
                       const nc16_buf_slice_t& x_ws,
                       const nc16_buf_slice_t& upd_ws);

  int DispatchDsaDecodeCore(uint32_t n_ctx, uint64_t q_off, void* kv_buf,
                            uint64_t k_off, uint64_t v_off, int barrier_after);

  int DispatchDsaDecodeCoreDyn(uint64_t q_off, void* kv_buf, uint64_t k_off,
                               uint64_t v_off, uint64_t layer_bytes,
                               int barrier_after);

  // Runs DSA mixer. Fast path (token_pos < dsa_topk) is 100% GPU with 0 waits!
  int DispatchDsaMixer(const nc16_block_desc_t& b, int32_t token_pos,
                       const nc16_buf_slice_t& x_ws,
                       const nc16_buf_slice_t& upd_ws);

  bool IsV5Slab(const nc16_expert_slab_hdr_t& hdr) const;

  bool UseCompactMoe(const nc16_expert_slab_hdr_t& hdr) const;

  // ---- v6/v7 HUF_PAIR MoE dispatch (Nc16IsV6Family(archive_version)) ----
  // Kernel ABIs: kernels/gpu/nc16_sfc_mxfp4.loom (sfc_mx4_huf_pair_w1 /
  // w2_zskip / w2_rm; all @sfc_mx4_w32 wave32, block (256,1,1), grid.z =
  // n_tokens = 1 in decode). Slab + W2V6 extent layout: packer/pack_v6.py and
  // include/nc16_format.h. Every buffer bind below is PER EXPERT with exact
  // byte bounds (pool-wide desc bases would overflow i32 on multi-GiB pools),
  // so the loom sanitizer can prove zero OOB. exp_desc is the one shared
  // bank: the kernels index it by the GLOBAL expert id loaded from top_ids,
  // so rows are staged at v6_huf_desc + 32*eid. Reference host staging:
  // tests/test_shannon_fast_gpu.py (test_gpu_mxfp4_parity, F3_HUF_PAIR).

  bool IsV6Slab(const nc16_expert_slab_hdr_t& hdr) const;

  // True when [off, off+len) lies inside [lo, hi) (pool byte offsets).
  static bool V6RangeOk(uint64_t off, uint64_t len, uint64_t lo, uint64_t hi);

  // Physical slot base for one subset dispatch call. hit/miss subsets get
  // disjoint contiguous bases so their compacted staging never clobbers each
  // other; the W2 (and predec e8m0) call for the same subset reuses the base
  // the first call assigned (item-id identity). Reset per MoE layer in
  // RunMoeBodyAndChainTail. Returns UINT32_MAX on capacity overflow.
  uint32_t V6SlotBase(const SlotDispatchInfo* subset, uint32_t count);

  // Validates a v6 split slab and reads its 64 B W2V6 extent header.
  // Returns the w2 extent base (pool byte offset) or UINT64_MAX on error.
  uint64_t V6W2ExtentBase(const SlotDispatchInfo& si, nc16_v6_w2_hdr_t* out,
                          uint64_t* out_slab_bytes) const;

  // Decodes v6 E8M0_SC8 w1 and/or w2 scales for one subset into the ws scale
  // slices at the subset's physical base. w1 uses the order-1 2-ctx wave64
  // tANS (n_blk_reset=24, base=hdr.w1_base_e8m0) whose payload decodes
  // DIRECTLY into the huf_pair [n_grp,24,64] i8 layout the w1 kernel reads
  // (packer/pack_v6.py pack_w1_scales_tans coalesces exactly that layout);
  // w2 uses order-0 (n_blk_reset=0, base=255) into raw [768,128]. LUT binds
  // rely on the merged [ctx0|ctx1|w2|zero] staging from engine/archive.py:
  // lut_offs[ctx0] with len 2048 is exactly [ctx0|ctx1], and lut_offs[w2]
  // with len 2048 reads [w2 lut | zero pad] (order-0 uses only 1024 B).
  int DispatchMoeV6E8m0Scales(const SlotDispatchInfo* subset, uint32_t count,
                              uint32_t base, bool do_w1, bool do_w2,
                              int barrier_after);

  // Stages one expert's compacted top_ids/top_w entry and validates the
  // router slot. `phys` is the compacted physical slot (base + subset index),
  // NOT the subset-local index: hit and miss subsets of one layer get disjoint
  // bases, and their dispatches are submitted separately while still in flight,
  // so subset-local staging lets the miss subset overwrite the top_ids rows the
  // hit w1/w2 dispatches read (the host stages the whole CB before submit).
  // Returns the global expert id or UINT32_MAX on error.
  uint32_t V6StageTopEntry(const SlotDispatchInfo& si, uint32_t phys);

  int DispatchMoeV6HufPairW1(const SlotDispatchInfo* subset, uint32_t count,
                             uint32_t base, int barrier_after_last);

  // CPU reference transpose of one expert's raw w2 scales [768][128] i8 into
  // the zskip kernel's transposed layout T[sb*768 + row] = raw[row*128 + sb]
  // (matches test_shannon_fast_gpu.py w2_sc_t and the kernel address formula
  // 768*scb_base + 768*sb + orig_row). production now runs the gpu kernel
  // nc16_v6_transpose_w2_scales instead (zero mid-token syncs); this stays as
  // the bit-exact cpu reference mirrored by tests/test_v6_file_parity.py.
  [[maybe_unused]] static void V6TransposeW2Scales(uint8_t* dst, const uint8_t* raw);

  int DispatchMoeV6HufPairW2(const SlotDispatchInfo* subset, uint32_t count,
                             uint32_t base, int barrier_after_last,
                             bool scales_already_decoded);

  // Decodes v5 E8M0 w1 and/or w2 scales concurrently (ZERO dep on w1 output!).)
  // Uses 1-dispatch batched kernel when all experts in `subset` share the same
  // E8M0 LUT (100% true in v5 layers -> cuts 560 1-WG dispatches/tok to 56!).
  // `desc_bank`: 0 for hit_slots, 16 for miss_slots (strictly disjoint slots!).
  int DispatchMoeV5E8m0Scales(const SlotDispatchInfo* subset, uint32_t count,
                              bool do_w1, bool do_w2, int barrier_after,
                              uint32_t desc_bank = 0u);

  // Writes w1_desc (64B-strided per slot_k -> 0 false sharing!).
  // Dispatches 1-dispatch batched v5 w1 OR legacy v5/v3 w1_act for `subset`.
  // When `scales_already_decoded` is true, caller already decoded v5 w1 (+w2) scales!
  int DispatchMoeExpertsW1(const SlotDispatchInfo* subset, uint32_t count,
                           int barrier_after_last,
                           bool scales_already_decoded = false,
                           uint32_t desc_bank = 0u);

  int DispatchMoeExpertsW2(const SlotDispatchInfo* subset, uint32_t count,
                           int barrier_after_last,
                           bool scales_already_decoded = false,
                           uint32_t desc_bank = 0u);

  int RecordNonMoeBlock(uint32_t b_idx, const nc16_block_desc_t& b,
                        int32_t abliterate, bool gated_abort = false);

  int RecordMoeStepA(uint32_t b_idx, const nc16_block_desc_t& b);

  int RecordSharedExperts(uint32_t b_idx, const nc16_block_desc_t& b,
                          const SlotDispatchInfo* overlap_hits = nullptr,
                          uint32_t n_overlap_hits = 0,
                          bool skip_w1_launch = false);

  int RecordMoeMergeAndWrite(uint32_t b_idx, const nc16_block_desc_t& b,
                             int32_t abliterate);

  // Exact 0.0-ULP full-vocab [V] logits computation via Penumbra Phase B
  // (used ONLY when output.weight is excluded from dense_buf and caller asks
  // for full logits or rare shortlist overflow!).
  int ComputePenumbraFullLogits(void* x_buf, uint64_t x_off, uint64_t x_len,
                                void* out_buf, uint64_t out_off);

  int RecordFinalReadoutAndLmHead(int32_t mode, float cs_margin,
                                  bool* out_used_cs, bool* out_used_pen);

  // Executes the body of a Shortcut-MoE block assuming its Step A (router_logits
  // & h_lat) has ALREADY completed and is visible on CPU!
  // After finishing the MoE block, chains any subsequent non-MoE blocks + either
  // the next MoE block's Step A (if `next_idx < n_blocks`) or final readout +
  // lm_head (if `is_full_step`), then submits asynchronously and writes *out_sig.
  bool CanPrelaunchMoeMixerShared(uint32_t b_idx, int32_t token_pos) const;

  // Submits device-only CB-MS (attn_norm -> Mixer -> write_streams -> Shared)
  // immediately AFTER CB-A (Step A) signals sig_A, BEFORE CPU waits on sig_A!
  // Zero workspace aliasing with CPU routing/io_uring/hit_slots -> eliminates
  // the GPU idle bubble during CPU routing AND maximizes NVMe DMA overlap!
  int PrelaunchMoeMixerShared(uint32_t b_idx, int32_t token_pos);

  int RunMoeBodyAndChainTail(uint32_t b_idx, int32_t token_pos,
                             int32_t abliterate, bool chain_tail, int32_t mode,
                             float cs_margin, uint32_t* out_next_moe_idx,
                             bool* out_used_cs, bool* out_used_pen,
                             uint64_t* out_sig,
                             bool ms_prelaunched = false,
                             bool* out_next_ms_prelaunched = nullptr);

  // ==========================================================================
  // Batched K-Token (K in 2..16) 100% Bit-Exact GPU Verify Path (--suffix-spec)
  // Uses #884 verify_k (v3) / #893 tans_v5 (v5) + #896 Penumbra lm_head +
  // #878 Stage-2 mid-layer causal prefix truncation + 0.0-ULP GDP rollback!
  // ==========================================================================

  int VkDispatchReadStreamsRmsNorm(uint32_t k_cur,
                                   const nc16_buf_slice_t& read_logit,
                                   const nc16_buf_slice_t& norm_w,
                                   const nc16_buf_slice_t& out_vk,
                                   int barrier_after);

  int VkDispatchWriteStreams(uint32_t k_cur,
                             const nc16_buf_slice_t& write_logit,
                             const nc16_buf_slice_t& ret_logit,
                             int barrier_after);

  // `abliterate` = steer_mode (0=OFF, 1=FALSE_REFUSAL_ONLY, 2=FULL_SUPPRESS).
  // NCAB v2 fix: ONE batched launch for all K verify tokens instead of k_cur
  // separate launches (v1 issued k_cur separate (3,1,1) dispatches).
  int VkDispatchMaybeAbliterate(uint32_t k_cur, const nc16_block_desc_t& b,
                                int32_t abliterate);

  int VkDispatchGdpStepSeq(int32_t gdp_idx, const nc16_block_desc_t& b,
                           uint32_t n_steps);

  bool UseVkV6FastPath() const;

  int VkDispatchV6Combine(uint32_t k_cur, uint32_t n_out, uint32_t ks,
                          int32_t mode, const nc16_buf_slice_t& part_vk,
                          const nc16_buf_slice_t& add_vk,
                          const nc16_buf_slice_t& wl,
                          const nc16_buf_slice_t& rl,
                          const nc16_buf_slice_t& y_vk, int barrier_after);

  int VkDispatchGdpSnapCopy(bool to_snap, int barrier_after);

  int VkDispatchV6TransposeX(uint32_t k_cur, uint32_t k_in,
                             const nc16_buf_slice_t& x_vk,
                             const nc16_buf_slice_t& xt_vk, int barrier_after);

  int VkDispatchV6Shk2Multi(uint32_t k_cur, const K1MultiDesc& md,
                            uint32_t tot_y_stride,
                            const nc16_buf_slice_t& x_vk,
                            const nc16_buf_slice_t& y_vk,
                            const nc16_buf_slice_t& part_vk,
                            int barrier_after,
                            bool x_already_transposed = false);

  int VkDispatchV6Shk2KsplitOnly(uint32_t k_cur,
                                 const nc16_dense_lin_desc_t& d,
                                 const K1KsplitEntry& ke,
                                 const nc16_buf_slice_t& x_vk,
                                 const nc16_buf_slice_t& part_vk,
                                 int barrier_after,
                                 bool x_already_transposed = false);

  int VkDispatchV6Dwz48Only(uint32_t k_cur, const nc16_dense_lin_desc_t& d,
                            const nc16_buf_slice_t& x_vk,
                            const nc16_buf_slice_t& part_vk,
                            int barrier_after);

  int VkDispatchV6GpuRouteBucket(uint32_t k_cur, uint32_t max_items,
                                 const nc16_block_desc_t& b,
                                 int barrier_after);

  bool UseVkMegakernel() const;

  int VkDispatchV7Shk2Fused(uint32_t k_cur, uint32_t n_tensors, uint32_t k_in,
                            uint32_t tot_y, uint32_t tot_rows,
                            uint32_t tot_waves, uint32_t ks, int32_t mode,
                            uint64_t tdesc_off, uint64_t chk_off,
                            uint64_t chk_len, const nc16_buf_slice_t& x_vk,
                            const nc16_buf_slice_t& part_vk, uint32_t ctrl_slot,
                            const nc16_buf_slice_t& wl,
                            const nc16_buf_slice_t& rl,
                            const nc16_buf_slice_t& y_vk, int barrier_after,
                            bool x_already_transposed = false);

  int VkDispatchReadStreamsRmsNormDual(uint32_t k_cur, uint32_t kt_pad,
                                       const nc16_buf_slice_t& rl0,
                                       const nc16_buf_slice_t& nw0,
                                       const nc16_buf_slice_t& rl1,
                                       const nc16_buf_slice_t& nw1,
                                       const nc16_buf_slice_t& out0,
                                       const nc16_buf_slice_t& out1,
                                       int barrier_after);

  int VkDispatchReadStreamsRmsNormXt(uint32_t k_cur, uint32_t kt_pad,
                                     const nc16_buf_slice_t& rl,
                                     const nc16_buf_slice_t& nw,
                                     const nc16_buf_slice_t& out_xt,
                                     int barrier_after);

  int VkDispatchGdpStepXt(int32_t gdp_idx, const nc16_block_desc_t& b,
                          uint32_t n_steps, uint32_t kt_pad);

  int VkDispatchDsaBatched(int32_t dsa_idx, uint32_t k_cur, uint32_t kt_pad,
                           int32_t token_pos_start,
                           const nc16_buf_slice_t& out_vk, int barrier_after);

  int VkTryRunV6Chained1Cb(uint32_t k_init, int32_t token_pos_start,
                           int32_t abliterate, int32_t mode, float cs_margin,
                           bool* out_completed, bool* out_used_pen);

  int VkDispatchGdpMixer(uint32_t k_cur, const nc16_block_desc_t& b,
                         const nc16_buf_slice_t& x_vk,
                         const nc16_buf_slice_t& upd_vk);

  int VkDispatchDsaMixer(uint32_t k_cur, const nc16_block_desc_t& b,
                         int32_t token_pos_start, const nc16_buf_slice_t& x_vk,
                         const nc16_buf_slice_t& upd_vk);

  int VkRecordNonMoeBlock(uint32_t k_cur, const nc16_block_desc_t& b,
                          int32_t abliterate);

  int VkRecordMoeStepA(uint32_t k_cur, const nc16_block_desc_t& b);

  int VkRecordSharedExperts(uint32_t k_cur, const nc16_block_desc_t& b);

  // Dispatches batched unique-expert w1 + w2 on v3 (zero-copy #884 verify_k!)
  // or v5 (#893 tans_v5!). Each shared expert is decompressed ONCE across all
  // tokens using it (v3) or scale-decoded ONCE (v5).
  int VkDispatchUniqueExpertsW1W2(uint32_t k_cur,
                                  const VkUniqueExpert* subset, uint32_t count,
                                  bool do_w1, bool do_w2,
                                  int barrier_after_last,
                                  uint32_t desc_base = 0u);

  int VkRecordMoeMergeAndWrite(uint32_t k_cur, const nc16_block_desc_t& b,
                               int32_t abliterate);

  int VkRecordLmHeadFromXNorm(uint32_t k_cur, int32_t mode,
                              float cs_margin, bool* out_used_pen);

  int VkRecordFinalReadoutAndLmHead(uint32_t k_cur, int32_t mode,
                                    float cs_margin, bool* out_used_pen);

  int VkRunMoeBodyAndChainTail(uint32_t b_idx, uint32_t* io_k_cur,
                               int32_t token_pos_start, int32_t abliterate,
                               int32_t mode, float cs_margin,
                               uint32_t match_len, uint32_t* out_next_moe_idx,
                               bool* out_used_pen, uint64_t* out_sig);

  int VkReplayGdpRollback(uint32_t n_accepted_inputs);

  int VkDispatchGpuReplaySteps(uint32_t n_accepted_inputs);
};

// Exact BF16 uint16 row decoders for building zero-duplicate Penumbra from .nc16 (v3 or v5).
void DecodeOutputWeightRowBf16V3ToU16(
    uint32_t row, uint32_t k_dim, const uint32_t* lut, const int32_t* row_meta,
    const uint32_t* stream, const int32_t* sm_i32, uint16_t* out_u16);

void DecodeOutputWeightGroupBf16V5ToU16(
    uint32_t g, uint32_t n_rows, uint32_t k_dim, uint32_t shift_mode,
    const uint32_t* lut, const uint32_t* row_meta2, const uint32_t* grp_base,
    const uint8_t* base_sorted, const uint32_t* stream, size_t stream_words,
    const uint32_t* sm6, uint16_t* dst_bf16);

struct PenumbraCrcSidecar {
  char magic[8];  // "NCPBCRC1"
  uint32_t output_crc32;
  uint32_t vocab_size;
  uint32_t hidden_dim;
  uint32_t reserved;
};

struct PenumbraWradSidecar {
  char magic[8];  // "NCPBWRD1"
  uint32_t vocab_size;
  uint32_t hidden_dim;
  uint64_t hash64;
};

uint64_t PenumbraHash64(const void* data, size_t len, uint64_t seed = 14695981039346656037ULL);

uint64_t ComputePenumbraHalLayout(const nc16::PenumbraFileHeader& hdr,
                                  uint64_t* o_nib, uint64_t* o_sc,
                                  uint64_t* o_rad, uint64_t* o_roff,
                                  uint64_t* o_clen, uint64_t* o_res,
                                  uint64_t* o_wrad = nullptr,
                                  uint64_t* o_invd = nullptr);

// ============================================================================
// Exact Multi-Threaded C++ Q4_G128 Cauchy-Schwarz Index Builder (output.weight)
// Matches kernels/gpu/tans_ref.py:pack_lm_head_cs_q4 bit-for-bit!
// ============================================================================

void DecodeOutputWeightRowBf16ToF32(
    uint32_t row, uint32_t k_dim, const uint32_t* lut, const int32_t* row_meta,
    const uint32_t* stream, const int32_t* sm_i32, float* out_f32);

bool BuildLmHeadCsIndex(const DecodeContext* c, uint8_t* q4_nib_base,
                        uint16_t* q4_scale_base, float* rad_base);

bool ReadFullFd(int fd, void* dst, uint64_t len, uint64_t off);

bool WriteFullFd(int fd, const void* src, uint64_t len, uint64_t off);

struct K1ZskipFileHeader {
  char magic[8];  // "NC16K1Z1"
  uint32_t version;
  uint32_t n_tensors;
  uint64_t combined_crc;
  uint64_t total_hal_bytes;
  uint64_t reserved[4];
};
static_assert(sizeof(K1ZskipFileHeader) == 64, "K1ZskipFileHeader must be 64 B");

struct K1ZskipTensorEntry {
  int32_t sub_idx;
  uint32_t k_in;
  uint32_t table_id;
  uint32_t orig_crc32;
  uint64_t col_off_off;
  uint64_t col_off_len;
  uint64_t base_col_off;
  uint64_t base_col_len;
  uint64_t stream_off;
  uint64_t stream_len;
  uint64_t sm6_off;
  uint64_t sm6_len;
};

bool ParseW2SubIdx(const char* name, int32_t* out_sub_idx);

uint64_t ComputeK1AuxLayout(const std::vector<nc16_block_desc_t>& blocks,
                            std::vector<BlockK1Meta>* out_meta,
                            bool tap_capture = false,
                            uint64_t* out_tail_start = nullptr);

bool FillMultiTdesc(const nc16_dense_lin_desc_t* const* descs,
                    const uint32_t* y_offs, uint32_t n_t, uint8_t* aux_host,
                    K1MultiDesc* md);

bool FillShk2Tdesc(const nc16_dense_lin_desc_t* const* descs,
                   const uint32_t* y_offs, uint32_t n_t,
                   const uint64_t* lut_offs, const uint8_t* lut_valid,
                   uint8_t* aux_host, uint64_t tdesc_off,
                   uint32_t* out_tot_grps, uint32_t* out_tot_rows);

struct K1Shk2FileHeader {
  char magic[8];  // "NC16SHK2"
  uint32_t version;
  uint32_t n_tensors;
  uint64_t combined_crc;
  uint64_t total_hal_bytes;
  uint64_t reserved[4];
};
static_assert(sizeof(K1Shk2FileHeader) == 64, "K1Shk2FileHeader must be 64 B");

struct K1Shk2TensorEntry {
  int32_t sub_idx;
  uint32_t kind;  // 0=gdp_in_proj_6way, 1=mlp_w1, 2=shared_w1
  uint32_t n_out;
  uint32_t k_in;
  uint32_t stream_words;
  uint32_t shift_mode;
  uint64_t lut_off;
  uint64_t ist_off;
  uint64_t ist_len;
  uint64_t orow_off;
  uint64_t orow_len;
  uint64_t gb_off;
  uint64_t gb_len;
  uint64_t base_off;
  uint64_t base_len;
  uint64_t stream_off;
  uint64_t stream_len;
  uint64_t sm6_off;
  uint64_t sm6_len;
};

bool DecodeV5Bf16TensorFromFd(int fd, const nc16_tensor_desc_t& td,
                              const std::vector<std::vector<uint32_t>>& luts,
                              uint16_t* dst_bf16);

void ComputeOptimalRowBase(const uint16_t* w_bf16, uint32_t N, uint32_t K,
                           uint8_t* base_out);

// NC16_VK_BISECT debug APIs (tests only, env-gated dumps): drive the K=1 path
// block-by-block so tests/bisect_vk_k1.py can diff it against the batched
// verify_k path residual-by-residual.

// Probe workspace geometry. Mirrors the production decode workspace slices
// (engine/model_engine.py: k1_ks_partial = 128*3072*4, streams = 3*3072*4,
// upd = 3072*4) so the production DispatchDenseLinearEx v6 branches see the
// same slice sizes they see in a real decode context, plus a caller-visible y
// staging region: the k-split combine binds its y output to ws_buf, so probe
// results must be read back from the workspace, not from a separate buffer.
constexpr uint64_t kV6ProbeKs = 128ULL;
constexpr uint64_t kV6ProbeNOut = 3072ULL;
constexpr uint64_t kV6ProbePartialLen = kV6ProbeKs * kV6ProbeNOut * 4ULL;
constexpr uint64_t kV6ProbeStreamsLen = 3ULL * kV6ProbeNOut * 4ULL;
constexpr uint64_t kV6ProbeUpdLen = kV6ProbeNOut * 4ULL;
constexpr uint64_t kV6ProbeYCap = 4ULL * 16384ULL * 4ULL;
constexpr uint64_t kV6ProbeYOff =
    kV6ProbePartialLen + kV6ProbeStreamsLen + kV6ProbeUpdLen;

// v6 dense codec probe context (tests only): a minimal DecodeContext that owns
// nothing but the caller's dense buffer plus one scratch workspace, so the
// production DispatchDenseLinearEx can be exercised without the full 72L init.
// `lut_offsets` holds NC16_DECODE_MAX_TABLES dense-pool byte offsets.

// v6 dense codec probe: runs ONE dense-linear dispatch through the real
// DispatchDenseLinearEx for the caller-supplied v6 descriptor (SHK2_4W codec 5
// or DWZ-48 codec 10) and copies the result back to host. Used by
// tests/test_v6_gpu_dense.py to prove the in-file v6 decode path bit-exactly
// against a CPU reference. Offsets in `d` are relative to the ctx dense buffer.
// `combine_mode` is forwarded to the DWZ-48 branch's k-split combine: use 0
// (raw sum written to y) for GEMV parity checks; production decode uses 2.
// y is staged inside the probe workspace (the combine binds y to ws_buf) and
// copied back to y_host after the batch completes.

// v6 MoE probe workspace geometry. Slice sizes mirror the production
// workspace (engine/model_engine.py _alloc_workspace) so the production
// dispatch functions see the same bounds they see in a real decode context.
constexpr uint64_t kV6MoeProbeSlots = kV6MoeMaxSubset;

// v6 HUF_PAIR MoE probe context (tests only): minimal DecodeContext over the
// caller's slab pool + dense LUT buffer + one scratch workspace, so the
// production DispatchMoeExpertsW1/W2 v6 branches can be exercised without the
// full 72-layer init. Probe item id == probe slot index; eids[i] is the
// global expert id staged into top_ids for slot i.

// v6 HUF_PAIR MoE probe: runs ONE token through the production
// DispatchMoeExpertsW1/W2 entries for probe slots [0, count) plus the
// deterministic combine kernel, then copies h_act (w1 output) and routed_sum
// (combined w2 output) back to the caller.

// Boot order_table preloader + prefill-histogram warm seeding entry point
// (#1060 follow-up). Sequentially loads the given expert item ids into free
// slab-pool slots (logical admission via the cache + synchronous O_DIRECT
// read straight into the slot + GPU descriptor publish). Fills EXISTING pool
// slots only: zero extra RAM above the already-allocated pool. Stops cleanly
// when the free list is exhausted. Returns 0 on success (out_loaded = number
// of items now resident), -1 on error.

// Reads (and optionally resets) the host-side router activation histogram
// accumulated under NC16_WARM_SEED. out_counts receives min(max_counts,
// n_moe_layers*n_experts) u32 counts; returns that count, or -1 when the
// histogram is disabled.

// Abandons a stale H1c verify window (python exception paths between
// verify_k and verify_commit). No-op when no window is active.


}  // namespace nc16_decode_internal
#pragma GCC visibility pop

#endif  // NC16_RUNTIME_DECODE_INTERNAL_H_
