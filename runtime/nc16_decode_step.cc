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
#include "omni_suffix.h"
#include "penumbra_lmhead.h"
#include "ready_first_moe.h"
#include "rls_cache.h"
#include "shannon_fast_codec.h"
#include "ssd_kv_pager.h"
#include "suffix_trie.h"
#include "tans_codec.h"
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
  uint8_t priority = 1;    // 1=L+1, 2=L+2, 3=L+3/prologue/boundary
  float score = 0.0f;      // Descending confidence within same priority tier
  bool submitted = true;   // false while staged in userspace priority queue
  bool ready = false;
  bool abandoned = false;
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
  nc16_buf_slice_t upd;
  // Per-layer GDP in-proj cache [32][K] so partial verify rollback replays
  // ONLY nc16_gdp_step (0 weight reads, < 0.5 ms, 0.0 ULP exact!).
  nc16_buf_slice_t gdp_gate[32];
  nc16_buf_slice_t gdp_v[32];
  nc16_buf_slice_t gdp_k[32];
  nc16_buf_slice_t gdp_q[32];
  nc16_buf_slice_t gdp_beta[32];
  nc16_buf_slice_t gdp_decay[32];
  nc16_buf_slice_t gdp_y;
  nc16_buf_slice_t dsa_q;
  nc16_buf_slice_t dsa_k;
  nc16_buf_slice_t dsa_v;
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
                           VkWsLayout* out) {
  VkWsLayout l = {};
  if (max_k == 0) {
    if (out) *out = l;
    return 0;
  }
  const uint64_t K = max_k;
  const uint64_t max_u = K * 10ULL;
  uint64_t cur = 0;
  auto alloc_sl = [&](uint64_t bytes) -> nc16_buf_slice_t {
    nc16_buf_slice_t s{cur, bytes};
    cur = nc16_align_up(cur + bytes, 256ULL);
    return s;
  };
  l.streams = alloc_sl(K * 3ULL * 3072ULL * 4ULL);
  l.x_norm = alloc_sl(K * 3072ULL * 4ULL);
  l.routed_in = alloc_sl(K * 3072ULL * 4ULL);
  l.router_logits = alloc_sl(K * 512ULL * 4ULL);
  l.h_lat = alloc_sl(K * 768ULL * 4ULL);
  l.h_act = alloc_sl(K * 10ULL * 4096ULL * 4ULL);
  l.top_w = alloc_sl(K * 10ULL * 4ULL);
  l.slot_out = alloc_sl(K * 10ULL * 32ULL * 768ULL * 4ULL);
  l.routed_sum = alloc_sl(K * 768ULL * 4ULL);
  l.routed_norm = alloc_sl(K * 768ULL * 4ULL);
  l.routed_out = alloc_sl(K * 3072ULL * 4ULL);
  l.shared_in = alloc_sl(K * 3072ULL * 4ULL);
  l.shared_z = alloc_sl(K * 4096ULL * 4ULL);
  l.shared_a = alloc_sl(K * 4096ULL * 4ULL);
  l.shared_out = alloc_sl(K * 3072ULL * 4ULL);
  l.mlp_z = alloc_sl(K * 12288ULL * 4ULL);
  l.mlp_a = alloc_sl(K * 12288ULL * 4ULL);
  l.zskip_partial = alloc_sl(K * 32ULL * 3072ULL * 4ULL);
  l.upd = alloc_sl(K * 3072ULL * 4ULL);
  for (uint32_t g = 0; g < 32u; ++g) {
    l.gdp_gate[g] = alloc_sl(K * 1536ULL * 4ULL);
    l.gdp_v[g] = alloc_sl(K * 4608ULL * 4ULL);
    l.gdp_k[g] = alloc_sl(K * 9216ULL * 4ULL);
    l.gdp_q[g] = alloc_sl(K * 3072ULL * 4ULL);
    l.gdp_beta[g] = alloc_sl(K * 72ULL * 4ULL);
    l.gdp_decay[g] = alloc_sl(K * 24ULL * 4ULL);
  }
  l.gdp_y = alloc_sl(K * 1536ULL * 4ULL);
  l.dsa_q = alloc_sl(K * 4096ULL * 4ULL);
  l.dsa_k = alloc_sl(K * 256ULL * 4ULL);
  l.dsa_v = alloc_sl(K * 256ULL * 4ULL);
  l.dsa_o = alloc_sl(K * 4096ULL * 4ULL);
  l.u_count_one = alloc_sl(64ULL);
  l.u_tok_cnt = alloc_sl(max_u * 64ULL);
  l.u_tok_ids = alloc_sl(max_u * 64ULL);
  l.u_slot_ids = alloc_sl(max_u * 64ULL);
  l.u_weights = alloc_sl(max_u * 64ULL);
  l.u_desc = alloc_sl(max_u * 64ULL);
  l.u_w2_desc = alloc_sl(max_u * 64ULL);
  l.u_cnt = alloc_sl(max_u * 32ULL * 4ULL);
  l.u_col = alloc_sl(max_u * 32ULL * 128ULL * 4ULL);
  l.v5_alive_idx = alloc_sl(max_u * 4096ULL * 2ULL);
  l.v6_vk_e8_desc = alloc_sl(2ULL * K * 1024ULL);
  l.v6_vk_w1_desc = alloc_sl(2ULL * K * 512ULL);
  l.v6_vk_w2_desc = alloc_sl(2ULL * K * 512ULL);
  l.lmh_ub = alloc_sl(K * static_cast<uint64_t>(vocab_size) * 4ULL);
  l.lmh_shard_ids = alloc_sl(K * 256ULL * 4ULL);
  l.lmh_shard_q = alloc_sl(K * 256ULL * 4ULL);
  l.lmh_shard_logits = alloc_sl(K * 64ULL * 4ULL);
  l.lmh_tau = alloc_sl(K * 4ULL);
  l.lmh_surv_cnt = alloc_sl(K * 4ULL);
  l.lmh_overflow = alloc_sl(K * 4ULL);
  l.lmh_surv_ids = alloc_sl(K * 8192ULL * 4ULL);
  l.lmh_surv_logits = alloc_sl(K * 8192ULL * 4ULL);
  l.lmh_fb_ids = alloc_sl(K * 256ULL * 4ULL);
  l.lmh_fb_logits = alloc_sl(K * 256ULL * 4ULL);
  l.lmh_out_id = alloc_sl(K * 4ULL);
  l.lmh_out_logit = alloc_sl(K * 4ULL);
  l.lmh_dummy_uc = alloc_sl(64ULL);
  l.lmh_dummy_ov = alloc_sl(64ULL);
  l.total_bytes = nc16_align_up(cur, NC16_PAGE_ALIGN);
  if (out) *out = l;
  return l.total_bytes;
}

struct VkUniqueExpert {
  int32_t item_id = -1;
  int32_t slab_slot = -1;
  uint32_t u_idx = 0;
  uint32_t m_cnt = 0;
  int32_t tok_ids[NC16_VERIFY_MAX_K] = {};
  int32_t slot_ids[NC16_VERIFY_MAX_K] = {};
  float weights[NC16_VERIFY_MAX_K] = {};
  nc16_expert_slab_hdr_t hdr = {};
};

inline uint32_t ExtractAliveColsFromBitmap(const uint64_t bitmap[64],
                                           uint16_t* out_cols,
                                           uint32_t max_cols) {
  uint32_t cnt = 0;
  for (uint32_t w = 0; w < 64u && cnt < max_cols; ++w) {
    uint64_t bits = bitmap[w];
    while (bits != 0ULL && cnt < max_cols) {
      const uint32_t b = static_cast<uint32_t>(__builtin_ctzll(bits));
      out_cols[cnt++] = static_cast<uint16_t>((w << 6) | b);
      bits &= (bits - 1ULL);
    }
  }
  return cnt;
}

// ---- v6 HUF_PAIR MoE wiring geometry (kernels/gpu/nc16_sfc_mxfp4.loom) ----
// All values derived from the kernel ABIs and packer/pack_v6.py; the python
// gate in tests/test_v6_file_parity.py re-derives them from the .loom sources
// and the real v6 archive so an OOB wedge like 2ecace42 is impossible.
// v6 slab flag bits live in their OWN namespace and overlap legacy bits;
// every v6 branch must be gated on archive_version == NC16_VERSION_V6 first.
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
                        const int32_t* rlog, const float* hlog) {
    for (uint32_t mi = 0; mi < commit_moes; ++mi) {
      const float* hl_m = hlog + static_cast<size_t>(mi) * 768u;
      const int32_t* t10_m = rlog + static_cast<size_t>(mi) * 16u;
      rls->PredictLayer(
          mi, hl_m,
          pred_all_buf.data() + static_cast<size_t>(mi) * n_experts);
      if (mi == 0) {
        cache->BeginToken(cache_tok, pred_all_buf.data());
      } else {
        cache->UpdateLayerPreds(static_cast<int32_t>(mi), pred_all_buf.data());
      }
      for (uint32_t sk = 0; sk < topk; ++sk) {
        const int32_t eid = t10_m[sk];
        const int32_t iid =
            expert_map[static_cast<size_t>(mi) * n_experts +
                       static_cast<size_t>(eid)];
        evicted_scratch.clear();
        (void)cache->Access(iid, &evicted_scratch);
      }
      rls->ObserveLayer(mi, hl_m, t10_m, topk);
    }
    rls->EndToken();
  }

  void WaitAsyncRlsReplay() {
    if (!rls_replay_thread.joinable()) return;
    std::unique_lock<std::mutex> lk(rls_replay_mu);
    rls_replay_cv.wait(lk, [this] { return !rls_replay_busy; });
  }

  void StartAsyncRlsReplay(uint32_t commit_moes, int64_t cache_tok,
                           const int32_t* rlog, const float* hlog) {
    if (!rls_replay_thread.joinable()) {
      rls_replay_stop = false;
      rls_replay_busy = false;
      rls_replay_thread = std::thread([this] {
        for (;;) {
          uint32_t cm = 0;
          int64_t ct = 0;
          {
            std::unique_lock<std::mutex> lk(rls_replay_mu);
            rls_replay_cv.wait(
                lk, [this] { return rls_replay_busy || rls_replay_stop; });
            if (rls_replay_stop && !rls_replay_busy) break;
            cm = rls_replay_commit_moes;
            ct = rls_replay_cache_tok;
          }
          RunRlsReplayBody(cm, ct, rls_replay_rlog, rls_replay_hlog);
          {
            std::lock_guard<std::mutex> lk(rls_replay_mu);
            rls_replay_busy = false;
          }
          rls_replay_cv.notify_all();
        }
      });
    }
    std::unique_lock<std::mutex> lk(rls_replay_mu);
    rls_replay_cv.wait(lk, [this] { return !rls_replay_busy; });
    rls_replay_commit_moes = commit_moes;
    rls_replay_cache_tok = cache_tok;
    std::memcpy(rls_replay_rlog, rlog,
                static_cast<size_t>(commit_moes) * 16u * sizeof(int32_t));
    std::memcpy(rls_replay_hlog, hlog,
                static_cast<size_t>(commit_moes) * 768u * sizeof(float));
    rls_replay_busy = true;
    lk.unlock();
    rls_replay_cv.notify_one();
  }

  void StopAsyncRlsReplay() {
    if (!rls_replay_thread.joinable()) return;
    {
      std::lock_guard<std::mutex> lk(rls_replay_mu);
      rls_replay_stop = true;
    }
    rls_replay_cv.notify_all();
    rls_replay_thread.join();
  }

  ~DecodeContext() {
    StopAsyncRlsReplay();
    if (cached_1cb && hal) {
      nc16_hal_reusable_release(hal, cached_1cb);
      cached_1cb = nullptr;
    }
    if (v5_ks_buf && hal) {
      nc16_hal_free_buffer(hal, v5_ks_buf);
      v5_ks_buf = nullptr;
    }
  }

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
  // 0-FLOP tap capture (NC16_TAP_CAPTURE=1): persistent capture area at the
  // k1_aux_buf tail. x_norm slots: [5][3072] f32 (sublayers 5,21,39,57 + final
  // readout 72); meta: [8] int32; router mirror (normal path): [28][16] int32.
  bool tap_capture_enabled = false;
  uint32_t tap_valid_mask = 0;         // bit s set iff slot s was captured by the
                                       // most recent recording (meta[2] at readback)
  uint64_t gpu_tap_xnorm_off = 0;      // [5][3072] float (61,440 B)
  uint64_t gpu_tap_meta_off = 0;       // [8] int32 (32 B)
  uint64_t gpu_tap_router_off = 0;      // [28][16] int32 (1,792 B, host mirror)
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

  // Cross-layer async SpecPrefetch state (zero cache pollution!)
  static constexpr uint32_t kSpecMaxDepth = 4u;
  static constexpr uint32_t kTokenTableSlots = 2048u;
  static constexpr uint32_t kTokenEarlyLayers = 6u;
  bool enable_spec_prefetch = false;
  uint32_t spec_prefetch_max_per_layer = 6;
  float spec_prefetch_min_score = 0.0f;
  uint32_t spec_lookahead_depth = 2;
  uint32_t spec_max_active = 6;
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
  // Direct-mapped 512-entry BF16 embedding row cache (3.0 MiB -> ~0.002 ms hit vs 1.0 ms O_DIRECT!)
  static constexpr uint32_t kEmbedCacheSlots = 512u;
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
  std::vector<int32_t> evicted_scratch;
  std::vector<nc16::SlabReadRequest> uring_reqs_scratch;
  std::vector<nc16::SlabReadCompletion> uring_comps_scratch;
  std::vector<PendingDsaKv> pending_dsa_kv;
  std::vector<uint8_t> dsa_page_tmp;
  float e4m3_lut[256] = {};

  // Verify-K rollback & RLS commit scratch (allocated only when vk_max_k > 0)
  std::vector<uint8_t> gdp_state_backup;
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

  inline bool ProfActive() const {
    return profile_stages && profile_tokens_done >= profile_warmup_tokens;
  }
  inline bool ProfDisableK1() const {
    return ProfActive() && !profile_k1;
  }

  int ProfSyncFlush(uint64_t* bucket_us) {
    if (!ProfActive()) return 0;
    const uint64_t t0 = NowUs();
    uint64_t sig = 0;
    int rc = nc16_hal_batch_submit_async(hal, &sig);
    if (rc != 0) {
      SetDecodeError(nc16_hal_last_error());
      return -1;
    }
    rc = nc16_hal_wait(hal, sig);
    if (rc != 0) {
      SetDecodeError(nc16_hal_last_error());
      return -1;
    }
    if (bucket_us) *bucket_us += (NowUs() - t0);
    stg.flushes++;
    rc = nc16_hal_batch_begin(hal);
    if (rc != 0) {
      SetDecodeError(nc16_hal_last_error());
      return -1;
    }
    return 0;
  }

  void PrintStageProfile() const {
    if (!profile_stages || stg.tokens == 0) return;
    const double inv = 1.0 / (static_cast<double>(stg.tokens) * 1000.0);
    const double gdp_in = (stg.gdp_wo_gate + stg.gdp_wv + stg.gdp_wk + stg.gdp_wq +
                           stg.gdp_w_beta + stg.gdp_w_decay) * inv;
    const double gdp_tot = gdp_in + (stg.gdp_step + stg.gdp_wo) * inv;
    const double dsa_tot = (stg.dsa_qkv + stg.dsa_attn + stg.dsa_wo) * inv;
    const double mlp_tot = (stg.mlp_w1 + stg.mlp_relu2 + stg.mlp_w2) * inv;
    const double sh_tot = (stg.shared_norm + stg.shared_w1 + stg.shared_relu2 + stg.shared_w2) * inv;
    const double moe_a = (stg.moe_step_a_norm + stg.moe_gate + stg.moe_down) * inv;
    const double moe_routed = (stg.moe_e8m0_w1 + stg.moe_w1 + stg.moe_e8m0_w2 + stg.moe_w2) * inv;
    const double moe_merge = (stg.moe_combine + stg.moe_lnorm + stg.moe_up + stg.moe_add_write) * inv;
    const double pen_tot = (stg.pen_readout + stg.pen_screen + stg.pen_eval_tau +
                            stg.pen_collect + stg.pen_eval_ids + stg.pen_fallback + stg.pen_argmax) * inv;
    const double sum_all = gdp_tot + dsa_tot + mlp_tot + sh_tot + moe_a + moe_routed +
                           moe_merge + pen_tot + stg.streams_rw * inv;
    std::fprintf(stderr,
        "\n=== NC16_PROFILE_STAGES (%llu timed tokens, %.1f flushes/tok) ===\n"
        "  32L GDP total         : %7.3f ms/tok (wo_gate=%.3f wv=%.3f wk=%.3f wq=%.3f beta=%.3f decay=%.3f | step=%.3f wo=%.3f)\n"
        "   8L DSA total         : %7.3f ms/tok (qkv=%.3f attn=%.3f wo=%.3f)\n"
        "   4L Dense MLP total   : %7.3f ms/tok (w1=%.3f relu2=%.3f w2=%.3f)\n"
        "  28L Shared FFN total  : %7.3f ms/tok (norm=%.3f w1=%.3f relu2=%.3f w2=%.3f)\n"
        "  28L MoE Step A total  : %7.3f ms/tok (norm=%.3f gate=%.3f down=%.3f)\n"
        "  28L MoE Routed total  : %7.3f ms/tok (e8m0_w1=%.3f w1=%.3f e8m0_w2=%.3f w2=%.3f)\n"
        "  28L MoE Merge total   : %7.3f ms/tok (combine=%.3f lnorm=%.3f up=%.3f add+wr=%.3f)\n"
        "  Stream RW misc        : %7.3f ms/tok\n"
        "   1L Penumbra lm_head  : %7.3f ms/tok (readout=%.3f screen=%.3f eval_tau=%.3f collect=%.3f eval_ids=%.3f fb=%.3f argmax=%.3f)\n"
        "  SUM ALL GPU STAGES    : %7.3f ms/tok\n"
        "  Sparsity (nonzero %%)  : h_act=%.2f%% (%llu/%llu) | shared_a=%.2f%% | mlp_a=%.2f%%\n",
        static_cast<unsigned long long>(stg.tokens),
        static_cast<double>(stg.flushes) / static_cast<double>(stg.tokens),
        gdp_tot, stg.gdp_wo_gate * inv, stg.gdp_wv * inv, stg.gdp_wk * inv,
        stg.gdp_wq * inv, stg.gdp_w_beta * inv, stg.gdp_w_decay * inv,
        stg.gdp_step * inv, stg.gdp_wo * inv,
        dsa_tot, stg.dsa_qkv * inv, stg.dsa_attn * inv, stg.dsa_wo * inv,
        mlp_tot, stg.mlp_w1 * inv, stg.mlp_relu2 * inv, stg.mlp_w2 * inv,
        sh_tot, stg.shared_norm * inv, stg.shared_w1 * inv, stg.shared_relu2 * inv, stg.shared_w2 * inv,
        moe_a, stg.moe_step_a_norm * inv, stg.moe_gate * inv, stg.moe_down * inv,
        moe_routed, stg.moe_e8m0_w1 * inv, stg.moe_w1 * inv, stg.moe_e8m0_w2 * inv, stg.moe_w2 * inv,
        moe_merge, stg.moe_combine * inv, stg.moe_lnorm * inv, stg.moe_up * inv, stg.moe_add_write * inv,
        stg.streams_rw * inv,
        pen_tot, stg.pen_readout * inv, stg.pen_screen * inv, stg.pen_eval_tau * inv,
        stg.pen_collect * inv, stg.pen_eval_ids * inv, stg.pen_fallback * inv, stg.pen_argmax * inv,
        sum_all,
        stg.h_act_tot ? 100.0 * static_cast<double>(stg.h_act_nz) / stg.h_act_tot : 0.0,
        static_cast<unsigned long long>(stg.h_act_nz), static_cast<unsigned long long>(stg.h_act_tot),
        stg.shared_a_tot ? 100.0 * static_cast<double>(stg.shared_a_nz) / stg.shared_a_tot : 0.0,
        stg.mlp_a_tot ? 100.0 * static_cast<double>(stg.mlp_a_nz) / stg.mlp_a_tot : 0.0);
  }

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

  inline uint64_t SlotBaseOff(int32_t slot) const {
    return slot_byte_off[static_cast<size_t>(slot)];
  }
  inline uint8_t ItemClass(int32_t iid) const {
    return use_multiclass_slabs ? item_class[static_cast<size_t>(iid)] : 0u;
  }
  inline uint32_t FreeSlotCount(uint8_t cls) const {
    return use_multiclass_slabs
               ? static_cast<uint32_t>(class_free_slots[cls].size())
               : static_cast<uint32_t>(free_slots.size());
  }
  inline int32_t AllocFreeSlot(uint8_t cls) {
    auto& fl = use_multiclass_slabs ? class_free_slots[cls] : free_slots;
    if (fl.empty()) return -1;
    int32_t s = fl.back();
    fl.pop_back();
    return s;
  }
  inline void ReturnFreeSlot(int32_t slot) {
    if (slot < 0) return;
    if (use_multiclass_slabs) {
      const uint8_t cls = slot_class[static_cast<size_t>(slot)];
      class_free_slots[cls].push_back(slot);
    } else {
      free_slots.push_back(slot);
    }
  }
  inline void FlushDeferredFreeSlots() {
    if (!deferred_free_slots.empty()) {
      for (int32_t s : deferred_free_slots) ReturnFreeSlot(s);
      deferred_free_slots.clear();
    }
  }

  // H1c/warm-seed helpers (boot preload + verify-window zero-admit).
  // Releases the physical slots of logically evicted items outside any
  // in-flight token (init-time preload, verify_commit replay): unpublishes the
  // item -> slot mapping and returns the slot to the free list.
  void ReleaseEvictedItems(const std::vector<int32_t>& evicted) {
    for (int32_t ev_id : evicted) {
      if (ev_id < 0 || static_cast<size_t>(ev_id) >= item_to_slot.size()) continue;
      const int32_t old_s = item_to_slot[static_cast<size_t>(ev_id)];
      if (old_s >= 0) {
        item_to_slot[static_cast<size_t>(ev_id)] = -1;
        SyncGpuSlotEntry(ev_id, -1, nullptr);
        ReturnFreeSlot(old_s);
      }
    }
  }

  // Records one expert access for the active H1c verify window token.
  inline void H1cRecordAccess(int32_t iid) {
    if (!h1c_window) return;
    if (h1c_cur_tok < h1c_tok_access.size()) {
      h1c_tok_access[h1c_cur_tok].push_back(iid);
    }
  }

  // Records a physical first-load (new slot allocation) for the active window
  // token; verify_commit evicts these for rejected tail tokens.
  inline void H1cRecordNewSlot(int32_t iid, int32_t slot) {
    if (!h1c_window) return;
    if (h1c_cur_tok < h1c_tok_newslots.size()) {
      h1c_tok_newslots[h1c_cur_tok].emplace_back(iid, slot);
    }
  }

  // H1c exhaustion relief: evicts the OLDEST still-mapped physical first-load
  // recorded for an EARLIER token of the active window (strictly before
  // h1c_cur_tok, whose step fully completed, so no io is in flight), skipping
  // slots pinned by the caller's in-flight top-k loop. Window loads were never
  // logically admitted, so dropping them cannot pollute logical residency;
  // compute stays correct because every layer re-checks physical residency and
  // re-loads on miss. Returns false when no evictable window load remains.
  bool H1cEvictOldestWindowLoad(const int32_t* pinned, uint32_t n_pinned) {
    const uint32_t n_tok = static_cast<uint32_t>(h1c_tok_newslots.size());
    const uint32_t t_lim = std::min(h1c_cur_tok, n_tok);
    for (uint32_t t = 0; t < t_lim; ++t) {
      auto& tok_slots = h1c_tok_newslots[t];
      for (size_t i = 0; i < tok_slots.size(); ++i) {
        const int32_t iid = tok_slots[i].first;
        const int32_t ss = tok_slots[i].second;
        if (iid < 0 || static_cast<size_t>(iid) >= item_to_slot.size()) continue;
        if (item_to_slot[static_cast<size_t>(iid)] != ss) continue;
        bool pin = false;
        for (uint32_t p = 0; p < n_pinned; ++p) {
          if (pinned[p] == ss) {
            pin = true;
            break;
          }
        }
        if (pin) continue;
        item_to_slot[static_cast<size_t>(iid)] = -1;
        SyncGpuSlotEntry(iid, -1, nullptr);
        ReturnFreeSlot(ss);
        tok_slots.erase(tok_slots.begin() + static_cast<std::ptrdiff_t>(i));
        return true;
      }
    }
    return false;
  }

  // RLS observation with H1c deferral: inside a verify window the observation
  // is logged per stepped token and replayed at verify_commit for accepted
  // tokens only; outside windows it forwards immediately (baseline behavior).
  void ObserveLayerOrDefer(uint32_t moe_idx, const float* h_lat,
                           const int32_t* top10, uint32_t k) {
    if (h1c_window) {
      if (h1c_cur_tok < h1c_rls_log.size() && moe_idx < 28u) {
        H1cRlsEntry e;
        e.moe_idx = moe_idx;
        std::memcpy(e.h_lat, h_lat, sizeof(e.h_lat));
        std::memcpy(e.top10, top10, sizeof(e.top10));
        h1c_rls_log[h1c_cur_tok].push_back(e);
      }
      return;
    }
    rls->ObserveLayer(moe_idx, h_lat, top10, k);
  }

  // Abandons an active H1c window without any commit processing (error paths).
  void H1cWindowAbort() {
    if (!h1c_window) return;
    h1c_window = false;
    h1c_tok_access.clear();
    h1c_tok_newslots.clear();
    h1c_rls_log.clear();
    h1c_tok_cache_tok.clear();
    h1c_cur_tok = 0;
  }

  // H1c window commit (called from nc16_decode_verify_commit): rejected tail
  // tokens' physical first-loads are evicted/unpublished, then accepted tokens
  // are replayed causally (preds + real Access + RLS observation) so ONLY
  // accepted tokens update cache residency and RLS predictor state.
  void H1cCommitWindow(uint32_t n_accepted, uint32_t k_exec) {
    if (!h1c_window) return;
    h1c_window = false;
    const uint32_t n_tok = static_cast<uint32_t>(h1c_tok_access.size());
    const uint32_t k_lim = std::min(k_exec, n_tok);
    // 1. Rejected tails: return first-loaded slots + unpublish (these items
    //    were never logically admitted inside the window).
    for (uint32_t t = n_accepted; t < k_lim; ++t) {
      for (const auto& pr : h1c_tok_newslots[t]) {
        const int32_t iid = pr.first;
        const int32_t ss = pr.second;
        if (iid >= 0 && static_cast<size_t>(iid) < item_to_slot.size() &&
            item_to_slot[static_cast<size_t>(iid)] == ss) {
          item_to_slot[static_cast<size_t>(iid)] = -1;
          SyncGpuSlotEntry(iid, -1, nullptr);
          ReturnFreeSlot(ss);
        }
      }
    }
    // 2. Accepted tokens: causal replay of logical admission + RLS observation.
    for (uint32_t t = 0; t < n_accepted && t < k_lim; ++t) {
      const int32_t ctok =
          (t < h1c_tok_cache_tok.size())
              ? static_cast<int32_t>(h1c_tok_cache_tok[t])
              : global_cache_tok;
      bool began = false;
      for (const auto& e : h1c_rls_log[t]) {
        if (e.moe_idx >= n_moe_layers) continue;
        rls->PredictLayer(e.moe_idx, e.h_lat,
                          pred_all_buf.data() +
                              static_cast<size_t>(e.moe_idx) * n_experts);
        if (!began) {
          cache->BeginToken(ctok, pred_all_buf.data());
          began = true;
        } else {
          cache->UpdateLayerPreds(static_cast<int32_t>(e.moe_idx),
                                  pred_all_buf.data() +
                                      static_cast<size_t>(e.moe_idx) * n_experts);
        }
        for (uint32_t sk = 0; sk < topk && sk < 16u; ++sk) {
          const int32_t eid = e.top10[sk];
          if (eid < 0 || static_cast<uint32_t>(eid) >= n_experts) continue;
          const int32_t iid =
              expert_map[static_cast<size_t>(e.moe_idx) * n_experts +
                         static_cast<uint32_t>(eid)];
          if (iid < 0 || static_cast<size_t>(iid) >= item_to_slot.size()) continue;
          evicted_scratch.clear();
          (void)cache->Access(iid, &evicted_scratch);
          ReleaseEvictedItems(evicted_scratch);
        }
        rls->ObserveLayer(e.moe_idx, e.h_lat, e.top10, topk);
      }
      if (began) rls->EndToken();
    }
    // 3. Clear window state.
    h1c_tok_access.clear();
    h1c_tok_newslots.clear();
    h1c_rls_log.clear();
    h1c_tok_cache_tok.clear();
    h1c_cur_tok = 0;
  }

  void ProcessCqeCompletions(
      const std::vector<nc16::SlabReadCompletion>& comps) {
    if (comps.empty()) return;
    if (ready_first_moe) {
      for (const auto& comp : comps) rf_tracker.MarkCompleted(comp.user_tag);
    }
    if (active_prefetches.empty()) return;
    for (const auto& comp : comps) {
      for (size_t i = 0; i < active_prefetches.size(); ++i) {
        if (active_prefetches[i].submitted &&
            active_prefetches[i].tag == comp.user_tag) {
          active_prefetches[i].ready = true;
          if (active_prefetches[i].abandoned) {
            ReturnFreeSlot(active_prefetches[i].slab_slot);
            active_prefetches[i] = active_prefetches.back();
            active_prefetches.pop_back();
          }
          break;
        }
      }
    }
  }

  // Materializes every demand miss whose own O_DIRECT read has completed (or
  // all of them when force_all). Ready-first path only. Returns 0, or -1
  // after SetDecodeError on corrupt slab magic.
  int MaterializeReadyMisses(const MissReqInfo* miss_reqs, uint32_t n_miss,
                             SlotDispatchInfo* miss_slots, bool* rf_done,
                             bool force_all = false) {
    for (uint32_t i = 0; i < n_miss; ++i) {
      if (rf_done[i]) continue;
      const auto& mr = miss_reqs[i];
      if (!force_all && !rf_tracker.IsCompleted(mr.slot_k)) continue;
      uint8_t* dst_slot = slab_pool_host + SlotBaseOff(mr.slab_slot);
      if (!slab_direct_io_safe) {
        std::memcpy(dst_slot, fallback_bounce.SlotPtr(i), mr.slab_bytes);
      }
      nc16_expert_slab_hdr_t sh;
      std::memcpy(&sh, dst_slot, sizeof(sh));
      if (sh.magic != NC16_SLAB_MAGIC) {
        SetDecodeError("corrupt expert slab magic after O_DIRECT read");
        return -1;
      }
      slot_hdrs[static_cast<size_t>(mr.slab_slot)] = sh;
      miss_slots[i] = {mr.slot_k, mr.slab_slot, mr.item_id, sh};
      rf_done[i] = true;
    }
    return 0;
  }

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
                           SlotDispatchInfo* miss_slots, bool* rf_done) {
    uint32_t guard = 0;
    while (!rf_tracker.AllCompleted() && uring->InFlight() > 0 &&
           guard++ < 65536u) {
      uring_comps_scratch.clear();
      int rc = uring->WaitCompletions(1, &uring_comps_scratch);
      if (rc != 0) return rc;
      ProcessCqeCompletions(uring_comps_scratch);
      if (MaterializeReadyMisses(miss_reqs, n_miss, miss_slots, rf_done) != 0) {
        return -1;
      }
    }
    if (!rf_tracker.AllCompleted()) {
      // Defensive fallback: classic wait-all for untracked stragglers.
      uring_comps_scratch.clear();
      int rc = enable_spec_prefetch
                   ? uring->WaitForTags(demand_tags, n_demand_tags,
                                        &uring_comps_scratch)
                   : uring->WaitCompletions(n_miss, &uring_comps_scratch);
      if (rc != 0) return rc;
      ProcessCqeCompletions(uring_comps_scratch);
    }
    return MaterializeReadyMisses(miss_reqs, n_miss, miss_slots, rf_done,
                                 /*force_all=*/true);
  }

  uint32_t InFlightPrefetchCount() const {
    uint32_t n = 0;
    for (const auto& pf : active_prefetches) {
      if (pf.submitted && !pf.ready) n++;
    }
    return n;
  }

  uint32_t ReadyPrefetchCount() const {
    uint32_t n = 0;
    for (const auto& pf : active_prefetches) {
      if (pf.submitted && pf.ready && !pf.abandoned) n++;
    }
    return n;
  }

  // Promotes highest-priority staged prefetches from userspace into kernel SQEs
  // up to `spec_hw_qd` (keeping SN5000S at peak QD=4 without letting L+2/L+3
  // starve L's demand misses or L+1's high-confidence prefetches!).
  void PumpStagedPrefetches(std::vector<nc16::SlabReadRequest>& out_reqs,
                            uint32_t pending_demand_reads) {
    if (!enable_spec_prefetch || !slab_direct_io_safe) return;
    const uint32_t cur_inflight =
        uring->InFlight() + pending_demand_reads;
    if (cur_inflight >= spec_hw_qd) return;
    uint32_t budget = spec_hw_qd - cur_inflight;
    uint32_t ready_and_inf = InFlightPrefetchCount() + ReadyPrefetchCount();
    if (ready_and_inf >= spec_max_ready + spec_hw_qd) return;
    uint32_t ram_budget = (spec_max_ready + spec_hw_qd) - ready_and_inf;
    if (budget > ram_budget) budget = ram_budget;

    while (budget > 0) {
      int32_t best_i = -1;
      for (size_t i = 0; i < active_prefetches.size(); ++i) {
        const auto& pf = active_prefetches[i];
        if (pf.submitted || pf.abandoned) continue;
        if (best_i < 0) {
          best_i = static_cast<int32_t>(i);
        } else {
          const auto& bp = active_prefetches[static_cast<size_t>(best_i)];
          if (pf.priority < bp.priority ||
              (pf.priority == bp.priority && pf.moe_layer < bp.moe_layer) ||
              (pf.priority == bp.priority && pf.moe_layer == bp.moe_layer &&
               pf.score > bp.score)) {
            best_i = static_cast<int32_t>(i);
          }
        }
      }
      if (best_i < 0) break;
      auto& pf = active_prefetches[static_cast<size_t>(best_i)];
      const uint8_t cls = pf.cls;
      const uint32_t min_res = (use_multiclass_slabs && cls == 2u) ? 2u : 10u;
      if (FreeSlotCount(cls) <= min_res) {
        // Cannot promote this class right now; cancel cleanly with 0 SSD bytes.
        if (pf.item_id >= 0 &&
            static_cast<size_t>(pf.item_id) < prefetch_item_mask.size()) {
          prefetch_item_mask[static_cast<size_t>(pf.item_id)] = 0u;
        }
        active_prefetches[static_cast<size_t>(best_i)] = active_prefetches.back();
        active_prefetches.pop_back();
        spec_staged_cancelled_zero_io++;
        continue;
      }
      const int32_t ss = AllocFreeSlot(cls);
      if (ss < 0) break;
      const auto& ed = expert_toc[static_cast<size_t>(pf.item_id)];
      const uint64_t tag = next_io_tag++;
      pf.slab_slot = ss;
      pf.tag = tag;
      pf.submitted = true;
      pf.ready = false;

      nc16::SlabReadRequest req;
      req.file_offset = ed.file_offset;
      req.length = ed.slab_bytes;
      req.dst = static_cast<void*>(slab_pool_host + SlotBaseOff(ss));
      req.user_tag = tag;
      req.is_prefetch = true;
      out_reqs.push_back(req);
      perf.spec_prefetch_issued++;
      budget--;
    }
  }

  void ObserveTokenEarlyAndCoAct(uint32_t moe_idx, const int32_t* top10,
                                 uint32_t k_cnt) {
    // 1. Update online TokenExpertTable for M00..M05 (< 50 ns)
    if (cur_step_token_id >= 0 && moe_idx < kTokenEarlyLayers &&
        !token_early_table.empty()) {
      const uint32_t slot =
          static_cast<uint32_t>(cur_step_token_id) & (kTokenTableSlots - 1u);
      auto& ent = token_early_table[slot];
      if (ent.token_id != cur_step_token_id) {
        ent = TokenEarlyEntry{};
        ent.token_id = cur_step_token_id;
      }
      if (ent.seen[moe_idx] < 60000u) ent.seen[moe_idx]++;
      for (uint32_t k = 0; k < k_cnt; ++k) {
        const uint16_t eid = static_cast<uint16_t>(top10[k]);
        int found = -1;
        int min_j = 0;
        for (int j = 0; j < 8; ++j) {
          if (ent.exp_cnt[moe_idx][j] > 0 && ent.exp_id[moe_idx][j] == eid) {
            found = j;
            break;
          }
          if (ent.exp_cnt[moe_idx][j] < ent.exp_cnt[moe_idx][min_j]) min_j = j;
        }
        if (found >= 0) {
          if (ent.exp_cnt[moe_idx][found] < 60000u) ent.exp_cnt[moe_idx][found]++;
        } else if (ent.exp_cnt[moe_idx][min_j] <= 1u) {
          ent.exp_id[moe_idx][min_j] = eid;
          ent.exp_cnt[moe_idx][min_j] = 1u;
        }
      }
    }
    // 2. Update online L-1 -> L CoActTable (< 2 us)
    if (moe_idx > 0 && prev_moe_layer_idx == static_cast<int32_t>(moe_idx - 1u) &&
        !coact_table.empty()) {
      const size_t base = static_cast<size_t>(moe_idx - 1u) * n_experts;
      for (uint32_t a = 0; a < prev_moe_topk; ++a) {
        const int32_t src_e = prev_moe_top10[a];
        if (src_e < 0 || static_cast<uint32_t>(src_e) >= n_experts) continue;
        auto& row = coact_table[base + static_cast<size_t>(src_e)];
        if (row.seen < 60000u) row.seen++;
        for (uint32_t b = 0; b < k_cnt; ++b) {
          const uint16_t dst_e = static_cast<uint16_t>(top10[b]);
          int found = -1;
          int min_j = 0;
          for (int j = 0; j < 4; ++j) {
            if (row.cnt[j] > 0 && row.dst[j] == dst_e) { found = j; break; }
            if (row.cnt[j] < row.cnt[min_j]) min_j = j;
          }
          if (found >= 0) {
            if (row.cnt[found] < 60000u) row.cnt[found]++;
          } else if (row.cnt[min_j] <= 1u) {
            row.dst[min_j] = dst_e;
            row.cnt[min_j] = 1u;
          }
        }
      }
    }
    prev_moe_layer_idx = static_cast<int32_t>(moe_idx);
    prev_moe_topk = std::min<uint32_t>(k_cnt, 16u);
    for (uint32_t k = 0; k < prev_moe_topk; ++k) prev_moe_top10[k] = top10[k];
  }

  // Zero-GPU dense prologue prefetcher: uses TokenExpertTable to prefetch
  // high-confidence (72-84% prec) M00..M02 cold experts during the ~4 ms
  // pre-MoE-0 dense window (4x MLP + 4x GDP) when NVMe is otherwise 100% idle!
  void IssuePrologueTokenPrefetches(int32_t token_id,
                                    std::vector<nc16::SlabReadRequest>& out_reqs) {
    if (!enable_spec_prefetch || !spec_enable_prologue_prefetch ||
        !slab_direct_io_safe || consec_zero_miss_layers >= 28u ||
        token_id < 0 || token_early_table.empty()) {
      return;
    }
    const uint32_t slot =
        static_cast<uint32_t>(token_id) & (kTokenTableSlots - 1u);
    const auto& ent = token_early_table[slot];
    if (ent.token_id != token_id) return;

    for (uint32_t L = 0; L < 3u && L < n_moe_layers; ++L) {
      if (ent.seen[L] < 2u) continue;
      const float inv_seen = 1.0f / static_cast<float>(ent.seen[L]);
      for (int j = 0; j < 8; ++j) {
        if (ent.exp_cnt[L][j] == 0u) continue;
        const float prob = static_cast<float>(ent.exp_cnt[L][j]) * inv_seen;
        if (prob < 0.50f) continue;
        const uint32_t eid = ent.exp_id[L][j];
        if (eid >= n_experts) continue;
        const int32_t iid =
            expert_map[static_cast<size_t>(L) * n_experts + eid];
        if (iid < 0 || cache->IsResident(iid) ||
            prefetch_item_mask[static_cast<size_t>(iid)] != 0u) {
          continue;
        }
        PrefetchEntry pe;
        pe.item_id = iid;
        pe.slab_slot = -1;
        pe.moe_layer = static_cast<int32_t>(L);
        pe.tag = 0;
        pe.slab_bytes = expert_toc[static_cast<size_t>(iid)].slab_bytes;
        pe.cls = ItemClass(iid);
        pe.priority = static_cast<uint8_t>(1u + L);
        pe.score = prob;
        pe.submitted = false;
        pe.ready = false;
        pe.abandoned = false;
        active_prefetches.push_back(pe);
        prefetch_item_mask[static_cast<size_t>(iid)] = 1u;
      }
    }
    PumpStagedPrefetches(out_reqs, /*pending_demand_reads=*/0u);
  }

  void DrainAllPrefetches() {
    if (active_prefetches.empty() && uring->InFlight() == 0) return;
    uring_comps_scratch.clear();
    if (uring->InFlight() > 0) {
      (void)uring->DrainCompletions(&uring_comps_scratch);
    }
    for (const auto& pf : active_prefetches) {
      if (!pf.abandoned && pf.item_id >= 0 &&
          static_cast<size_t>(pf.item_id) < prefetch_item_mask.size()) {
        prefetch_item_mask[static_cast<size_t>(pf.item_id)] = 0;
      }
      if (pf.submitted && pf.slab_slot >= 0) {
        ReturnFreeSlot(pf.slab_slot);
      }
    }
    active_prefetches.clear();
  }

  void ReleaseStalePrefetches(int32_t max_layer_done) {
    size_t i = 0;
    while (i < active_prefetches.size()) {
      auto& pf = active_prefetches[i];
      if (!pf.abandoned && pf.moe_layer <= max_layer_done) {
        if (pf.item_id >= 0 &&
            static_cast<size_t>(pf.item_id) < prefetch_item_mask.size()) {
          prefetch_item_mask[static_cast<size_t>(pf.item_id)] = 0;
        }
        if (!pf.submitted) {
          // Zero-I/O cancellation in userspace: 0 SSD bytes wasted!
          spec_staged_cancelled_zero_io++;
          active_prefetches[i] = active_prefetches.back();
          active_prefetches.pop_back();
          continue;
        }
        perf.spec_prefetch_wasted++;
        if (pf.ready) {
          ReturnFreeSlot(pf.slab_slot);
          active_prefetches[i] = active_prefetches.back();
          active_prefetches.pop_back();
          continue;
        }
        pf.abandoned = true;
      }
      ++i;
    }
  }

  // Multi-layer speculative router(L+1..L+D) lookahead prefetch: evaluates
  // upcoming MoE blocks' speculative router logits (computed concurrently inside
  // RecordMoeStepA(L) with 0 extra sync!), fuses L->L+1 CoAct Markov & early
  // TokenExpertTable priors, stages candidates in userspace priority order, and
  // promotes up to spec_hw_qd (QD=4) into NVMe!
  void IssueRouterLookaheadPrefetches(
      std::vector<nc16::SlabReadRequest>& out_reqs,
      uint32_t pending_demand_reads = 0u, bool stage_only = false) {
    if (!enable_spec_prefetch || !slab_direct_io_safe ||
        consec_zero_miss_layers >= 28u ||
        spec_prefetch_max_per_layer == 0 || spec_cand_count == 0 ||
        ws.k1_spec_router_logits.len == 0) {
      return;
    }
    const uint32_t max_ram_total = spec_max_ready + spec_hw_qd;
    if (InFlightPrefetchCount() + ReadyPrefetchCount() >= max_ram_total) return;

    for (uint32_t d = 0; d < spec_cand_count; ++d) {
      const int32_t next_b_idx = spec_cand_b_idx[d];
      if (next_b_idx < 0 || static_cast<size_t>(next_b_idx) >= blocks.size()) {
        continue;
      }
      const auto& nb = blocks[static_cast<size_t>(next_b_idx)];
      if (nb.moe_idx < 0 || static_cast<uint32_t>(nb.moe_idx) >= n_moe_layers) {
        continue;
      }
      const uint32_t next_moe = static_cast<uint32_t>(nb.moe_idx);
      const uint32_t depth_cap =
          (d == 0u)
              ? spec_prefetch_max_per_layer
              : std::max<uint32_t>(
                    1u, (spec_prefetch_max_per_layer > d)
                            ? (spec_prefetch_max_per_layer - d)
                            : 1u);
      uint32_t already_L = 0;
      for (const auto& pf : active_prefetches) {
        if (!pf.abandoned && pf.moe_layer == static_cast<int32_t>(next_moe)) {
          already_L++;
        }
      }
      if (already_L >= depth_cap) continue;

      float r_logits_loc[512];
      std::memcpy(r_logits_loc,
                  WsF32(ws.k1_spec_router_logits) +
                      static_cast<size_t>(d) * n_experts,
                  static_cast<size_t>(n_experts) * sizeof(float));
      const float* r_bias =
          (cached_router_biases.size() >=
           static_cast<size_t>(next_moe + 1u) * n_experts)
              ? (cached_router_biases.data() +
                 static_cast<size_t>(next_moe) * n_experts)
              : reinterpret_cast<const float*>(param_f32_host +
                                               nb.moe_router_biases.off);
      float keys[512];
      int32_t order[512];
      for (uint32_t e = 0; e < n_experts; ++e) {
        float x = r_logits_loc[e];
        if (x > 60.0f) x = 60.0f;
        if (x < -60.0f) x = -60.0f;
        keys[e] = (1.0f / (1.0f + expf(-x))) + r_bias[e];
        order[e] = static_cast<int32_t>(e);
      }

      // Fuse causal L -> L+1 CoAct Markov & early-layer TokenExpertTable priors
      // on immediate next layer (d == 0) to lift borderline true-positive recall!
      float aux_boost[512] = {};
      if (d == 0u && next_moe > 0u &&
          prev_moe_layer_idx == static_cast<int32_t>(next_moe - 1u) &&
          !coact_table.empty()) {
        const size_t base = static_cast<size_t>(next_moe - 1u) * n_experts;
        for (uint32_t a = 0; a < prev_moe_topk; ++a) {
          const int32_t src_e = prev_moe_top10[a];
          if (src_e < 0 || static_cast<uint32_t>(src_e) >= n_experts) continue;
          const auto& row = coact_table[base + static_cast<size_t>(src_e)];
          if (row.seen < 4u) continue;
          const float inv_s = 0.04f / static_cast<float>(row.seen);
          for (int j = 0; j < 4; ++j) {
            if (row.cnt[j] >= 2u && row.dst[j] < n_experts) {
              aux_boost[row.dst[j]] += static_cast<float>(row.cnt[j]) * inv_s;
            }
          }
        }
      }
      if (d == 0u && next_moe < kTokenEarlyLayers && cur_step_token_id >= 0 &&
          !token_early_table.empty()) {
        const auto& ent =
            token_early_table[static_cast<uint32_t>(cur_step_token_id) &
                              (kTokenTableSlots - 1u)];
        if (ent.token_id == cur_step_token_id && ent.seen[next_moe] >= 2u) {
          const float inv_s = 0.06f / static_cast<float>(ent.seen[next_moe]);
          for (int j = 0; j < 8; ++j) {
            if (ent.exp_cnt[next_moe][j] > 0u &&
                ent.exp_id[next_moe][j] < n_experts) {
              aux_boost[ent.exp_id[next_moe][j]] +=
                  static_cast<float>(ent.exp_cnt[next_moe][j]) * inv_s;
            }
          }
        }
      }

      const uint32_t k_chk = std::min<uint32_t>(topk + 2u, n_experts);
      std::partial_sort(order, order + k_chk, order + n_experts,
                        [&keys](int32_t a, int32_t b_id) {
                          if (keys[a] != keys[b_id]) return keys[a] > keys[b_id];
                          return a < b_id;
                        });
      const float eff_margin =
          std::max(spec_prefetch_min_score,
                   static_cast<float>(d) * spec_depth_margin);
      const float cutoff =
          (topk < n_experts) ? (keys[order[topk]] + eff_margin) : -1e9f;

      uint32_t queued = already_L;
      for (uint32_t sk = 0; sk < topk && queued < depth_cap; ++sk) {
        const int32_t eid = order[sk];
        const float fused_key = keys[eid] + aux_boost[eid];
        if (fused_key < cutoff) continue;
        const int32_t iid = expert_map[static_cast<size_t>(next_moe) * n_experts +
                                       static_cast<size_t>(eid)];
        if (iid < 0 || cache->IsResident(iid) ||
            prefetch_item_mask[static_cast<size_t>(iid)] != 0u) {
          continue;
        }
        PrefetchEntry pe;
        pe.item_id = iid;
        pe.slab_slot = -1;
        pe.moe_layer = static_cast<int32_t>(next_moe);
        pe.tag = 0;
        pe.slab_bytes = expert_toc[static_cast<size_t>(iid)].slab_bytes;
        pe.cls = ItemClass(iid);
        pe.priority = static_cast<uint8_t>(std::min<uint32_t>(3u, 1u + d));
        pe.score = fused_key - keys[order[topk]];
        pe.submitted = false;
        pe.ready = false;
        pe.abandoned = false;
        active_prefetches.push_back(pe);
        prefetch_item_mask[static_cast<size_t>(iid)] = 1u;
        queued++;
      }
    }
    if (!stage_only) {
      PumpStagedPrefetches(out_reqs, pending_demand_reads);
    }
  }

  void IssueSpecPrefetches(uint32_t start_moe_layer, uint32_t lookahead,
                           std::vector<nc16::SlabReadRequest>& out_reqs,
                           uint32_t per_layer_cap = 3u,
                           double min_rls_score = 0.08) {
    if (!enable_spec_prefetch || !slab_direct_io_safe ||
        consec_zero_miss_layers >= 28u ||
        spec_prefetch_max_per_layer == 0 || start_moe_layer >= n_moe_layers) {
      return;
    }
    const uint32_t max_active = std::min<uint32_t>(spec_max_active, 24u);
    if (active_prefetches.size() >= max_active) return;

    const uint32_t cap_l = std::min(per_layer_cap, spec_prefetch_max_per_layer);
    const uint32_t end_layer =
        std::min<uint32_t>(n_moe_layers, start_moe_layer + lookahead);
    for (uint32_t L = start_moe_layer;
         L < end_layer && active_prefetches.size() < max_active; ++L) {
      uint32_t already_L = 0;
      for (const auto& pf : active_prefetches) {
        if (!pf.abandoned && pf.moe_layer == static_cast<int32_t>(L)) {
          already_L++;
        }
      }
      if (already_L >= cap_l) continue;
      const uint32_t want = std::min<uint32_t>(
          cap_l - already_L,
          max_active - static_cast<uint32_t>(active_prefetches.size()));
      int32_t cands[16];
      float cscores[16];
      const uint32_t nc = cache->TopColdPrefetchCandidates(
          L, want, min_rls_score, prefetch_item_mask.data(), cands, cscores);
      for (uint32_t ci = 0; ci < nc; ++ci) {
        const int32_t iid = cands[ci];
        const uint8_t cls = ItemClass(iid);
        const uint32_t min_res = (use_multiclass_slabs && cls == 2u) ? 2u : 10u;
        if (FreeSlotCount(cls) <= min_res) continue;
        const int32_t ss = AllocFreeSlot(cls);
        if (ss < 0) continue;
        const auto& ed = expert_toc[static_cast<size_t>(iid)];
        const uint64_t tag = next_io_tag++;
        PrefetchEntry pe;
        pe.item_id = iid;
        pe.slab_slot = ss;
        pe.moe_layer = static_cast<int32_t>(L);
        pe.tag = tag;
        pe.slab_bytes = ed.slab_bytes;
        pe.cls = cls;
        pe.ready = false;
        pe.abandoned = false;
        active_prefetches.push_back(pe);
        prefetch_item_mask[static_cast<size_t>(iid)] = 1u;

        nc16::SlabReadRequest req;
        req.file_offset = ed.file_offset;
        req.length = ed.slab_bytes;
        req.dst = static_cast<void*>(slab_pool_host + SlotBaseOff(ss));
        req.user_tag = tag;
        req.is_prefetch = true;
        out_reqs.push_back(req);
        perf.spec_prefetch_issued++;
      }
    }
  }

  inline bool UseK1FastPath() const {
    if (!enable_k1_megakernels || !k1_aux_ready ||
        kernels.k1_ksplit_combine == nullptr ||
        kernels.k1_hc_read_norm == nullptr ||
        kernels.k1_gdp_step_fast == nullptr ||
        kernels.k1_dsa_decode_coop == nullptr ||
        ws.k1_ks_partial.len == 0 || ws.k1_gdp_multi_y.len == 0) {
      return false;
    }
    if (archive_version == NC16_VERSION_V5) {
      return kernels.k1_bf16_multi != nullptr &&
             kernels.k1_bf16_ksplit != nullptr;
    }
    if (archive_version == NC16_VERSION_V6) {
      return kernels.v6_shk2_multi != nullptr &&
             kernels.v6_shk2_ksplit != nullptr &&
             kernels.k1_e8m0_batch != nullptr &&
             kernels.k1_huf_pair_w1_batch != nullptr &&
             kernels.k1_huf_pair_w2_zskip_batch != nullptr &&
             kernels.k1_w2_combine_rmsnorm != nullptr &&
             kernels.nc16_dwz48_w2_zskip != nullptr;
    }
    return false;
  }

  inline bool UseK1MoeBatched(const SlotDispatchInfo* subset,
                              uint32_t count) const {
    if (!enable_k1_megakernels || !kernels.k1_e8m0_batch ||
        !kernels.k1_w2_combine_rmsnorm || ws.k1_e8_desc.len == 0 ||
        slab_pool_bytes == 0) {
      return false;
    }
    if (archive_version == NC16_VERSION_V6) {
      if (!kernels.k1_huf_pair_w1_batch ||
          !kernels.k1_huf_pair_w2_zskip_batch || !slab_pool_host) {
        return false;
      }
      constexpr uint16_t kV6Req =
          NC16_SLAB_FLAG_V6_HUF_PAIR_W1 | NC16_SLAB_FLAG_V6_HUF_PAIR_W2Z |
          NC16_SLAB_FLAG_V6_SCALES_TANS | NC16_SLAB_FLAG_V6_SPLIT_W1W2 |
          NC16_SLAB_FLAG_V6_W2_PAGED4K;
      for (uint32_t i = 0; i < count; ++i) {
        const auto& si = subset[i];
        const auto& h = si.hdr;
        if ((h.flags & kV6Req) != kV6Req || h.n_alive == 0 ||
            h.n_alive > 4096u || h.w1_scales_len < 64u ||
            h.w1_stream_len < 512u) {
          return false;
        }
        const uint64_t s_base = SlotBaseOff(si.slab_slot);
        const uint64_t w1_ext =
            nc16_align_up(h.payload_bytes, NC16_PAGE_ALIGN);
        const uint64_t w2_base = s_base + w1_ext;
        if (w2_base + kV6MoeW2V6HeaderBytes > slab_pool_bytes) return false;
        nc16_v6_w2_hdr_t w2h = {};
        std::memcpy(&w2h, slab_pool_host + w2_base, kV6MoeW2V6HeaderBytes);
        if (w2h.magic != NC16_V6_W2_MAGIC || w2h.scales_codec != 1u ||
            w2h.scales_len < 64u || w2h.col_dir_len != 4352u ||
            w2h.stream_u16 < 4u || w2h.n_alive != h.n_alive) {
          return false;
        }
        if ((s_base & 63ULL) || (h.w1_scales_off & 63ULL) ||
            (h.w1_orig_col_off & 63ULL) || (h.w1_grp_base_off & 63ULL) ||
            (h.w1_stream_off & 63ULL) || ((w2_base + w2h.scales_off) & 63ULL) ||
            ((w2_base + w2h.col_dir_off) & 63ULL) ||
            ((w2_base + w2h.stream_off) & 63ULL)) {
          return false;
        }
      }
      return true;
    }
    if (archive_version != NC16_VERSION_V5 || !kernels.k1_mxfp4_w1_batch ||
        !kernels.k1_mxfp4_w2_zskip_batch) {
      return false;
    }
    for (uint32_t i = 0; i < count; ++i) {
      const uint16_t fl = subset[i].hdr.flags;
      if ((fl & NC16_SLAB_FLAG_W1_V5_QUAD8) == 0 ||
          (fl & NC16_SLAB_FLAG_W2_V5_ZSKIP_1L) == 0) {
        return false;
      }
    }
    return true;
  }

  int DispatchK1Multi(const K1MultiDesc& md, const nc16_buf_slice_t& x_ws,
                      const nc16_buf_slice_t& y_ws, int barrier_after) {
    const uint64_t p_len =
        static_cast<uint64_t>(md.ks) * static_cast<uint64_t>(md.tot_y) * 4ULL;
    if (md.is_v6) {
      if (md.ks > 1u && md.chk_len > 0 && md.tot_rows > 0 &&
          kernels.v6_shk2_ksplit != nullptr && ws.k1_ks_partial.len >= p_len) {
        const uint32_t gx_ks = (md.tot_grps + 1u) / 2u;  // wg=128 (4 wave32/WG = 100% occ)
        const uint64_t sc[5] = {md.n_tensors, md.k_in, md.tot_y, md.tot_rows,
                                dense_buf_bytes};
        void* const bufs[5] = {ws_buf, k1_aux_buf, k1_aux_buf, dense_buf,
                               ws_buf};
        const uint64_t offs[5] = {x_ws.off, md.tdesc_off, md.chk_off, 0ULL,
                                  ws.k1_ks_partial.off};
        const uint64_t lens[5] = {x_ws.len, md.tdesc_len, md.chk_len,
                                  dense_buf_bytes, p_len};
        if (Dispatch(kernels.v6_shk2_ksplit, gx_ks, md.ks, 1, sc, 5, bufs,
                     offs, lens, 5, 1) != 0)
          return -1;
        return DispatchK1Combine(md.tot_y, md.ks, /*mode=0*/ 0, ws.k1_ks_partial,
                                 ws.upd, {}, {}, y_ws, barrier_after);
      }
      const uint32_t gx = (md.tot_grps + 1u) / 2u;  // wg=128 (4 wave32/WG = 100% occ!)
      const uint64_t sc[5] = {md.n_tensors, md.k_in, md.tot_y, md.tot_grps,
                              dense_buf_bytes};
      void* const bufs[4] = {ws_buf, k1_aux_buf, dense_buf, ws_buf};
      const uint64_t offs[4] = {x_ws.off, md.tdesc_off, 0ULL, y_ws.off};
      const uint64_t lens[4] = {x_ws.len, md.tdesc_len, dense_buf_bytes,
                                static_cast<uint64_t>(md.tot_y) * 4ULL};
      return Dispatch(kernels.v6_shk2_multi, gx, 1, 1, sc, 5, bufs, offs, lens,
                      4, barrier_after);
    }
    if (md.ks > 1u && md.chk_len > 0 && md.tot_rows > 0 &&
        kernels.k1_bf16_multi_ks != nullptr && ws.k1_ks_partial.len >= p_len) {
      const uint64_t sc[5] = {md.n_tensors, md.k_in, md.tot_y, md.tot_rows,
                              dense_buf_bytes};
      void* const bufs[6] = {ws_buf, dense_buf, k1_aux_buf,
                             k1_aux_buf, dense_buf, ws_buf};
      const uint64_t offs[6] = {x_ws.off, lut_offs[md.table_id], md.tdesc_off,
                                md.chk_off, 0ULL, ws.k1_ks_partial.off};
      const uint64_t lens[6] = {x_ws.len, 4096ULL, md.tdesc_len,
                                md.chk_len, dense_buf_bytes, p_len};
      if (Dispatch(kernels.k1_bf16_multi_ks, md.tot_grps, md.ks, 1, sc, 5, bufs,
                   offs, lens, 6, 1) != 0)
        return -1;
      return DispatchK1Combine(md.tot_y, md.ks, /*mode=0*/ 0, ws.k1_ks_partial,
                               ws.upd, {}, {}, y_ws, barrier_after);
    }
    const uint32_t gx = md.tot_grps;
    const uint64_t sc[5] = {md.n_tensors, md.k_in, md.tot_y, md.tot_grps,
                            dense_buf_bytes};
    void* const bufs[5] = {ws_buf, dense_buf, k1_aux_buf, dense_buf, ws_buf};
    const uint64_t offs[5] = {x_ws.off, lut_offs[md.table_id], md.tdesc_off,
                              0ULL, y_ws.off};
    const uint64_t lens[5] = {x_ws.len, 4096ULL, md.tdesc_len, dense_buf_bytes,
                              static_cast<uint64_t>(md.tot_y) * 4ULL};
    return Dispatch(kernels.k1_bf16_multi, gx, 1, 1, sc, 5, bufs, offs, lens, 5,
                    barrier_after);
  }

  int DispatchK1KsplitOnly(const nc16_dense_lin_desc_t& d,
                           const K1KsplitEntry& ke,
                           const nc16_buf_slice_t& x_ws,
                           const nc16_buf_slice_t& part_ws, int barrier_after) {
    const uint32_t gx = (d.n_out + 63u) / 64u;
    const uint64_t p_len = static_cast<uint64_t>(ke.ks) * d.n_out * 4ULL;
    if (d.codec == NC16_CODEC_BF16_SHK2_4W) {
      const uint32_t gx_v6 = (gx + 1u) / 2u;  // wg=128 (4 wave32/WG = 100% occ)
      const uint64_t sc[5] = {1ULL, d.k_in, d.n_out, d.n_out, dense_buf_bytes};
      void* const bufs[5] = {ws_buf, k1_aux_buf, k1_aux_buf, dense_buf, ws_buf};
      const uint64_t offs[5] = {x_ws.off, ke.tdesc_off, ke.chk_off, 0ULL,
                                part_ws.off};
      const uint64_t lens[5] = {x_ws.len, 64ULL, ke.chk_len, dense_buf_bytes,
                                p_len};
      return Dispatch(kernels.v6_shk2_ksplit, gx_v6, ke.ks, 1, sc, 5, bufs, offs,
                      lens, 5, barrier_after);
    }
    const uint32_t shift_mode = static_cast<uint32_t>(d.flags & NC16_BFK2_SHIFT_MASK);
    const uint64_t meta2_len = static_cast<uint64_t>(d.n_out) * 8ULL;
    const uint64_t n_grp = (static_cast<uint64_t>(d.n_out) + 63ULL) / 64ULL;
    const uint64_t gb_off = d.s0_off + nc16_align_up(meta2_len, NC16_STREAM_ALIGN);
    const uint64_t gb_len = n_grp * 4ULL;
    const uint64_t base_off =
        d.s0_off + nc16_align_up(nc16_align_up(meta2_len, NC16_STREAM_ALIGN) + gb_len,
                                 NC16_STREAM_ALIGN);
    const uint64_t base_len =
        (shift_mode == NC16_BFK2_SHIFT_CONST)
            ? 1ULL
            : ((shift_mode == NC16_BFK2_SHIFT_ROW) ? static_cast<uint64_t>(d.n_out)
                                                   : static_cast<uint64_t>(d.k_in));
    const uint64_t sc[5] = {d.n_out, d.k_in, d.s1_len / 4ULL,
                            I32ToU64(static_cast<int32_t>(shift_mode)),
                            base_len};
    void* const bufs[9] = {ws_buf,    dense_buf, dense_buf,
                           k1_aux_buf, dense_buf, dense_buf,
                           dense_buf, dense_buf, ws_buf};
    const uint64_t offs[9] = {x_ws.off, lut_offs[d.table_id], d.s0_off,
                              ke.chk_off, gb_off, base_off,
                              d.s1_off, d.s2_off, part_ws.off};
    const uint64_t lens[9] = {x_ws.len, 4096ULL, meta2_len, ke.chk_len, gb_len,
                              base_len, d.s1_len, d.s2_len, p_len};
    return Dispatch(kernels.k1_bf16_ksplit, gx, ke.ks, 1, sc, 5, bufs, offs,
                    lens, 9, barrier_after);
  }

  inline uint32_t Dwz48Ks() const {
    return (ws.k1_ks_partial.len >= 80ULL * 3072ULL * 4ULL) ? 320u : 128u;
  }

  inline uint32_t Dwz48Partials() const {
    return (Dwz48Ks() + 3u) / 4u;
  }

  int DispatchDwz48Only(const nc16_dense_lin_desc_t& d,
                        const nc16_buf_slice_t& x_ws, int barrier_after) {
    const uint32_t ks = Dwz48Ks();
    const uint32_t gx = (ks + 3u) / 4u;
    const uint64_t p_len = static_cast<uint64_t>(gx) * 3072ULL * 4ULL;
    const uint64_t k = static_cast<uint64_t>(d.k_in);
    const uint64_t col_off_len = k * 4ULL;
    const uint64_t base_col_off =
        d.s0_off + nc16_align_up(col_off_len, NC16_STREAM_ALIGN) +
        nc16_align_up(k * 2ULL, NC16_STREAM_ALIGN);
    const uint64_t sc[3] = {k, d.s1_len / 4ULL, ks};
    void* const bufs[7] = {ws_buf,    dense_buf, dense_buf, dense_buf,
                           dense_buf, dense_buf, ws_buf};
    const uint64_t offs[7] = {x_ws.off,           lut_offs[d.table_id],
                              d.s0_off,           base_col_off,
                              d.s1_off,           d.s2_off,
                              ws.k1_ks_partial.off};
    const uint64_t lens[7] = {x_ws.len, 4096ULL, col_off_len, k,
                              d.s1_len, d.s2_len, p_len};
    return Dispatch(kernels.nc16_dwz48_w2_zskip, gx, 1, 1, sc, 3, bufs, offs,
                    lens, 7, barrier_after);
  }

  int DispatchK1Combine(uint32_t n_out, uint32_t ks, int32_t mode,
                        const nc16_buf_slice_t& part_ws,
                        const nc16_buf_slice_t& add_ws,
                        const nc16_buf_slice_t& wl, const nc16_buf_slice_t& rl,
                        const nc16_buf_slice_t& y_ws, int barrier_after) {
    const uint32_t gx = (n_out + 63u) / 64u;
    const uint64_t sc[4] = {n_out, ks, I32ToU64(mode), F32ToU64(clamp_relu2)};
    const uint64_t p_len = static_cast<uint64_t>(ks) * n_out * 4ULL;
    const nc16_buf_slice_t safe_add = (add_ws.len > 0) ? add_ws : ws.upd;
    const nc16_buf_slice_t safe_wl = (wl.len > 0) ? wl : kvalues_mxfp4;
    const nc16_buf_slice_t safe_rl = (rl.len > 0) ? rl : kvalues_mxfp4;
    const nc16_buf_slice_t safe_y = (y_ws.len > 0) ? y_ws : ws.upd;
    void* const bufs[6] = {ws_buf,        ws_buf, param_f32_buf,
                           param_f32_buf, ws_buf, ws_buf};
    const uint64_t offs[6] = {part_ws.off, safe_add.off, safe_wl.off,
                              safe_rl.off, ws.streams.off, safe_y.off};
    const uint64_t lens[6] = {p_len, safe_add.len, safe_wl.len,
                              safe_rl.len, ws.streams.len, safe_y.len};
    return Dispatch(kernels.k1_ksplit_combine, gx, 1, 1, sc, 4, bufs, offs,
                    lens, 6, barrier_after);
  }

  int DispatchK1W2ZskipOnly(const K1ZskipDesc& zd,
                            const nc16_buf_slice_t& x_ws, int barrier_after) {
    const uint32_t ks = 128u;
    const uint32_t gx = (ks + 1u) / 2u;  // 64 WGs x 3 strips = 192 WGs (wg=128)
    const uint64_t sc[3] = {zd.k_in, zd.stream_len / 4ULL, ks};
    const uint64_t p_len = static_cast<uint64_t>(ks) * 3072ULL * 4ULL;
    void* const bufs[7] = {ws_buf,      dense_buf,    k1_zskip_buf,
                           k1_zskip_buf, k1_zskip_buf, k1_zskip_buf, ws_buf};
    const uint64_t offs[7] = {x_ws.off,        lut_offs[zd.table_id],
                              zd.col_off_off,  zd.base_col_off,
                              zd.stream_off,   zd.sm6_off,
                              ws.k1_ks_partial.off};
    const uint64_t lens[7] = {x_ws.len,       4096ULL,
                              zd.col_off_len, zd.base_col_len,
                              zd.stream_len,  zd.sm6_len,
                              p_len};
    return Dispatch(kernels.k1_bf16_w2_zskip, gx, 3, 1, sc, 3, bufs, offs, lens,
                    7, barrier_after);
  }

  int DispatchK1W2ZskipAndCombine(const K1ZskipDesc& zd,
                                  const nc16_buf_slice_t& x_ws, int32_t mode,
                                  const nc16_buf_slice_t& wl,
                                  const nc16_buf_slice_t& rl,
                                  const nc16_buf_slice_t& y_ws,
                                  int barrier_after) {
    if (DispatchK1W2ZskipOnly(zd, x_ws, 1) != 0) return -1;
    return DispatchK1Combine(3072u, 128u, mode, ws.k1_ks_partial, ws.upd, wl, rl,
                             y_ws, barrier_after);
  }

  int DispatchK1Shk2(const K1Shk2Desc& sd, const nc16_buf_slice_t& x_ws,
                     const nc16_buf_slice_t& y_ws, int32_t add_flag,
                     int barrier_after) {
    const uint32_t wg = (sd.n_out + 63u) / 64u;
    const uint64_t sc[6] = {static_cast<uint64_t>(sd.n_out),
                            static_cast<uint64_t>(sd.k_in),
                            static_cast<uint64_t>(sd.stream_words),
                            I32ToU64(add_flag),
                            I32ToU64(static_cast<int32_t>(sd.shift_mode)),
                            sd.base_len};
    void* const bufs[9] = {ws_buf,      k1_shk2_buf, k1_shk2_buf,
                           k1_shk2_buf, k1_shk2_buf, k1_shk2_buf,
                           k1_shk2_buf, k1_shk2_buf, ws_buf};
    const uint64_t offs[9] = {x_ws.off,    sd.lut_off,    sd.ist_off,
                              sd.orow_off, sd.gb_off,     sd.base_off,
                              sd.stream_off, sd.sm6_off,  y_ws.off};
    const uint64_t lens[9] = {x_ws.len,      8192ULL,       sd.ist_len,
                              sd.orow_len,   sd.gb_len,     sd.base_len,
                              sd.stream_len, sd.sm6_len,    y_ws.len};
    return Dispatch(kernels.sfc_bf16_shk2_gemv, wg, 1, 1, sc, 6, bufs, offs,
                    lens, 9, barrier_after);
  }

  int DispatchK1E8m0Batch(const SlotDispatchInfo* subset, uint32_t count,
                          uint64_t desc_rel_off, int barrier_after,
                          uint32_t mask = 3u) {
    if (count == 0 || (mask & 3u) == 0u) return 0;
    const uint64_t desc_off = ws.k1_e8_desc.off + desc_rel_off;
    int32_t* d = reinterpret_cast<int32_t*>(ws_host + desc_off);
    const uint64_t w2_rel_base = ws.v5_w2_scales.off - ws.v5_w1_scales.off;
    const uint64_t out_total = w2_rel_base + ws.v5_w2_scales.len;

    uint32_t n_it = 0;
    for (uint32_t i = 0; i < count; ++i) {
      const auto& si = subset[i];
      const uint64_t s_base = SlotBaseOff(si.slab_slot);
      // 1. w1_scales (order-1, reset every 24 rows)
      if (mask & 1u) {
        const uint32_t n_grp = (si.hdr.n_alive + 63u) / 64u;
        const uint32_t out_rows = n_grp * 24u;
        int32_t* e = d + static_cast<size_t>(n_it++) * 10u;
        e[0] = static_cast<int32_t>(out_rows);
        e[1] = static_cast<int32_t>((s_base + si.hdr.w1_scales_off) >> 6);
        e[2] = static_cast<int32_t>((s_base + si.hdr.w1_scales_off + 64ULL) >> 6);
        e[3] = static_cast<int32_t>((si.hdr.w1_scales_len - 64u) / 2u);
        e[4] = static_cast<int32_t>(lut_offs[si.hdr.tbl_w1_scale] >> 6);
        e[5] = static_cast<int32_t>(static_cast<uint64_t>(si.slot_k) * 64ULL * 24ULL * 64ULL);
        e[6] = 24;
        e[7] = static_cast<int32_t>(si.hdr.w1_base_e8m0);
        e[8] = 0;
        e[9] = 0;
      }
      // 2. w2_scales (order-0, 1536 rows; v6 adds e[8]=1 fused transpose!)
      if (mask & 2u) {
        int32_t* e = d + static_cast<size_t>(n_it++) * 10u;
        e[0] = 1536;
        if (archive_version == NC16_VERSION_V6) {
          const uint64_t w1_ext =
              nc16_align_up(si.hdr.payload_bytes, NC16_PAGE_ALIGN);
          const uint64_t w2_base = s_base + w1_ext;
          nc16_v6_w2_hdr_t w2h = {};
          std::memcpy(&w2h, slab_pool_host + w2_base, kV6MoeW2V6HeaderBytes);
          e[1] = static_cast<int32_t>((w2_base + w2h.scales_off) >> 6);
          e[2] = static_cast<int32_t>((w2_base + w2h.scales_off + 64ULL) >> 6);
          e[3] = static_cast<int32_t>((w2h.scales_len - 64u) / 2u);
          e[4] = static_cast<int32_t>(lut_offs[si.hdr.tbl_w2_scale] >> 6);
          e[5] = static_cast<int32_t>(w2_rel_base +
                                      static_cast<uint64_t>(si.slot_k) * 768ULL * 128ULL);
          e[6] = 0;
          e[7] = 255;
          e[8] = 1;
          e[9] = 0;
        } else {
          e[1] = static_cast<int32_t>((s_base + si.hdr.w2_scales_off) >> 6);
          e[2] = static_cast<int32_t>((s_base + si.hdr.w2_scales_off + 64ULL) >> 6);
          e[3] = static_cast<int32_t>((si.hdr.w2_scales_len - 64u) / 2u);
          e[4] = static_cast<int32_t>(lut_offs[si.hdr.tbl_w2_scale] >> 6);
          e[5] = static_cast<int32_t>(w2_rel_base +
                                      static_cast<uint64_t>(si.slot_k) * 768ULL * 128ULL);
          e[6] = 0;
          e[7] = 255;
          e[8] = 0;
          e[9] = 0;
        }
      }
    }
    const uint64_t sc[2] = {out_total, slab_pool_bytes};
    void* const bufs[4] = {ws_buf, dense_buf, slab_pool_buf, ws_buf};
    const uint64_t offs[4] = {desc_off, 0ULL, 0ULL, ws.v5_w1_scales.off};
    const uint64_t lens[4] = {static_cast<uint64_t>(n_it) * 40ULL,
                              dense_buf_bytes, slab_pool_bytes, out_total};
    return Dispatch(kernels.k1_e8m0_batch, n_it, 1, 1, sc, 2, bufs, offs, lens,
                    4, barrier_after);
  }

  int DispatchK1MoeW1Batch(const SlotDispatchInfo* subset, uint32_t count,
                           uint64_t desc_rel_off, int barrier_after) {
    if (count == 0) return 0;
    const uint64_t desc_off = ws.k1_w1_desc.off + desc_rel_off;
    int32_t* d = reinterpret_cast<int32_t*>(ws_host + desc_off);
    const bool is_v6 = (archive_version == NC16_VERSION_V6);
    for (uint32_t i = 0; i < count; ++i) {
      const auto& si = subset[i];
      const uint64_t s_base = SlotBaseOff(si.slab_slot);
      int32_t* e = d + static_cast<size_t>(i) * 12u;
      if (is_v6) {
        e[0] = si.slot_k;
        e[1] = static_cast<int32_t>(si.hdr.n_alive);
        e[2] = static_cast<int32_t>(si.hdr.w1_base_e8m0);
        e[3] = (si.hdr.w1_orig_col_off != 0) ? 1 : 0;
        e[4] = static_cast<int32_t>(lut_offs[si.hdr.tbl_w1_nib] >> 6);
        e[5] = static_cast<int32_t>((s_base + si.hdr.w1_orig_col_off) >> 6);
        e[6] = static_cast<int32_t>((s_base + si.hdr.w1_grp_base_off) >> 6);
        e[7] = static_cast<int32_t>((s_base + si.hdr.w1_stream_off) >> 6);
        e[8] = static_cast<int32_t>(si.hdr.w1_stream_len / 2u);
        e[9] = 0;
        e[10] = 0;
        e[11] = 0;
      } else {
        e[0] = si.slot_k;
        e[1] = static_cast<int32_t>(si.hdr.n_alive);
        e[2] = static_cast<int32_t>(si.hdr.w1_base_e8m0);
        e[3] = static_cast<int32_t>(si.hdr.flags & NC16_SLAB_FLAG_W1_SCATTER);
        e[4] = static_cast<int32_t>(lut_offs[si.hdr.tbl_w1_nib] >> 6);
        e[5] = static_cast<int32_t>((s_base + si.hdr.w1_meta_off) >> 6);
        e[6] = static_cast<int32_t>((s_base + si.hdr.w1_orig_col_off) >> 6);
        e[7] = static_cast<int32_t>((s_base + si.hdr.w1_grp_base_off) >> 6);
        e[8] = static_cast<int32_t>((s_base + si.hdr.w1_stream_off) >> 6);
        e[9] = static_cast<int32_t>(si.hdr.w1_stream_len / 2u);
        e[10] = 0;
        e[11] = 0;
      }
    }
    const uint64_t sc[2] = {topk, slab_pool_bytes};
    void* const bufs[6] = {ws_buf, ws_buf, dense_buf, slab_pool_buf, ws_buf,
                           ws_buf};
    const uint64_t offs[6] = {ws.h_lat.off, desc_off, 0ULL, 0ULL,
                              ws.v5_w1_scales.off, ws.h_act.off};
    const uint64_t lens[6] = {ws.h_lat.len, static_cast<uint64_t>(count) * 48ULL,
                              dense_buf_bytes, slab_pool_bytes,
                              ws.v5_w1_scales.len, ws.h_act.len};
    if (is_v6) {
      return Dispatch(kernels.k1_huf_pair_w1_batch, 16, count, 1, sc, 2, bufs,
                      offs, lens, 6, barrier_after);
    }
    return Dispatch(kernels.k1_mxfp4_w1_batch, 32, count, 1, sc, 2, bufs, offs,
                    lens, 6, barrier_after);
  }

  int DispatchK1MoeW2Batch(const SlotDispatchInfo* subset, uint32_t count,
                           uint64_t desc_rel_off, int barrier_after) {
    if (count == 0) return 0;
    const uint64_t desc_off = ws.k1_w2_desc.off + desc_rel_off;
    int32_t* d = reinterpret_cast<int32_t*>(ws_host + desc_off);
    const bool is_v6 = (archive_version == NC16_VERSION_V6);
    for (uint32_t i = 0; i < count; ++i) {
      const auto& si = subset[i];
      const uint64_t s_base = SlotBaseOff(si.slab_slot);
      int32_t* e = d + static_cast<size_t>(i) * 12u;
      if (is_v6) {
        const uint64_t w1_ext =
            nc16_align_up(si.hdr.payload_bytes, NC16_PAGE_ALIGN);
        const uint64_t w2_base = s_base + w1_ext;
        nc16_v6_w2_hdr_t w2h = {};
        std::memcpy(&w2h, slab_pool_host + w2_base, kV6MoeW2V6HeaderBytes);
        e[0] = si.slot_k;
        e[1] = static_cast<int32_t>(w2h.base_e8m0);
        e[2] = static_cast<int32_t>(lut_offs[si.hdr.tbl_w2_nib] >> 6);
        e[3] = static_cast<int32_t>((w2_base + w2h.col_dir_off) >> 6);
        e[4] = static_cast<int32_t>((w2_base + w2h.col_dir_off + 256ULL) >> 6);
        e[5] = static_cast<int32_t>((w2_base + w2h.stream_off) >> 6);
        e[6] = static_cast<int32_t>(w2h.stream_u16);
        e[7] = 0;
        e[8] = 0;
        e[9] = 0;
        e[10] = 0;
        e[11] = 0;
      } else {
        e[0] = si.slot_k;
        e[1] = static_cast<int32_t>(si.hdr.w2_base_e8m0);
        e[2] = static_cast<int32_t>(lut_offs[si.hdr.tbl_w2_nib] >> 6);
        e[3] = static_cast<int32_t>((s_base + si.hdr.w2_col_off_off) >> 6);
        e[4] = static_cast<int32_t>((s_base + si.hdr.w2_col_off_off + 256ULL) >> 6);
        e[5] = static_cast<int32_t>((s_base + si.hdr.w2_stream_off) >> 6);
        e[6] = static_cast<int32_t>(si.hdr.w2_stream_len / 2u);
        e[7] = 0;
        e[8] = 0;
        e[9] = 0;
        e[10] = 0;
        e[11] = 0;
      }
    }
    const uint64_t sc[2] = {topk, slab_pool_bytes};
    const uint64_t slot_out_len = static_cast<uint64_t>(topk) * 8ULL * 768ULL * 4ULL;
    if (is_v6) {
      void* const bufs[7] = {ws_buf, ws_buf, ws_buf, dense_buf, slab_pool_buf,
                             ws_buf, ws_buf};
      const uint64_t offs[7] = {ws.h_act.off, ws.top_w.off, desc_off, 0ULL,
                                0ULL, ws.v5_w2_scales.off, ws.slot_out.off};
      const uint64_t lens[7] = {ws.h_act.len, ws.top_w.len,
                                static_cast<uint64_t>(count) * 48ULL,
                                dense_buf_bytes, slab_pool_bytes,
                                ws.v5_w2_scales.len, slot_out_len};
      cur_moe_is_v6 = true;
      cur_moe_is_k1_batched = true;
      cur_moe_combine_slots = topk * 8u;
      return Dispatch(kernels.k1_huf_pair_w2_zskip_batch, 8, count, 1, sc, 2,
                      bufs, offs, lens, 7, barrier_after);
    }
    void* const bufs[7] = {ws_buf, ws_buf, ws_buf, dense_buf, ws_buf,
                           slab_pool_buf, ws_buf};
    const uint64_t offs[7] = {ws.h_act.off, ws.top_w.off, desc_off, 0ULL,
                              ws.v5_w2_scales.off, 0ULL, ws.slot_out.off};
    const uint64_t lens[7] = {ws.h_act.len, ws.top_w.len,
                              static_cast<uint64_t>(count) * 48ULL,
                              dense_buf_bytes, ws.v5_w2_scales.len,
                              slab_pool_bytes, slot_out_len};
    cur_moe_is_v5 = true;
    cur_moe_is_k1_batched = true;
    cur_moe_combine_slots = topk * 8u;
    return Dispatch(kernels.k1_mxfp4_w2_zskip_batch, 8, count, 1, sc, 2, bufs,
                    offs, lens, 7, barrier_after);
  }

  // Sync a single expert item's residency + 44-i32 descriptor row into k1_aux_buf
  // for the 1-CB GPU router (no-op if k1_aux_buf not yet initialized).
  void SyncGpuSlotEntry(int32_t iid, int32_t slab_slot,
                        const nc16_expert_slab_hdr_t* hdr) {
    if (!k1_aux_ready || !k1_aux_host || gpu_item_to_slot_off == 0) return;
    if (iid < 0 || static_cast<size_t>(iid) >= expert_toc.size()) return;
    const auto& ed = expert_toc[static_cast<size_t>(iid)];
    if (ed.moe_idx >= 28u || ed.expert_idx >= 512u) return;
    int32_t* g_i2s = reinterpret_cast<int32_t*>(k1_aux_host + gpu_item_to_slot_off);
    const size_t key = static_cast<size_t>(ed.moe_idx) * 512u + ed.expert_idx;
    if (slab_slot < 0 || static_cast<uint32_t>(slab_slot) >= kGpuSlotDescMaxSlots ||
        !hdr) {
      g_i2s[key] = -1;
      return;
    }
    const uint64_t s_base = SlotBaseOff(slab_slot);
    if (archive_version == NC16_VERSION_V6) {
      constexpr uint16_t kV6Req =
          NC16_SLAB_FLAG_V6_HUF_PAIR_W1 | NC16_SLAB_FLAG_V6_HUF_PAIR_W2Z |
          NC16_SLAB_FLAG_V6_SCALES_TANS | NC16_SLAB_FLAG_V6_SPLIT_W1W2 |
          NC16_SLAB_FLAG_V6_W2_PAGED4K;
      if ((hdr->flags & kV6Req) != kV6Req || hdr->n_alive == 0 ||
          hdr->n_alive > 4096u || hdr->w1_scales_len < 64u ||
          hdr->w1_stream_len < 512u) {
        g_i2s[key] = -1;
        return;
      }
      const uint64_t w1_ext =
          nc16_align_up(hdr->payload_bytes, NC16_PAGE_ALIGN);
      if (w1_ext + kV6MoeW2V6HeaderBytes > ed.slab_bytes ||
          s_base + ed.slab_bytes > slab_pool_bytes) {
        g_i2s[key] = -1;
        return;
      }
      const uint64_t w2_base = s_base + w1_ext;
      nc16_v6_w2_hdr_t w2h = {};
      std::memcpy(&w2h, slab_pool_host + w2_base, kV6MoeW2V6HeaderBytes);
      if (w2h.magic != NC16_V6_W2_MAGIC || w2h.scales_codec != 1u ||
          w2h.scales_len < 64u || w2h.col_dir_len != 4352u ||
          w2h.stream_u16 < 4u || w2h.n_alive != hdr->n_alive) {
        g_i2s[key] = -1;
        return;
      }
      if ((s_base & 63ULL) || (hdr->w1_scales_off & 63ULL) ||
          (hdr->w1_orig_col_off & 63ULL) || (hdr->w1_grp_base_off & 63ULL) ||
          (hdr->w1_stream_off & 63ULL) || ((w2_base + w2h.scales_off) & 63ULL) ||
          ((w2_base + w2h.col_dir_off) & 63ULL) ||
          ((w2_base + w2h.stream_off) & 63ULL)) {
        g_i2s[key] = -1;
        return;
      }
      int32_t* row =
          reinterpret_cast<int32_t*>(k1_aux_host + gpu_slot_descs_off) +
          static_cast<size_t>(slab_slot) * 44u;
      const uint32_t n_grp = (hdr->n_alive + 63u) / 64u;
      // [0..9] e8_w1 (order-1 2-ctx tANS, same as v5)
      row[0] = static_cast<int32_t>(n_grp * 24u);
      row[1] = static_cast<int32_t>((s_base + hdr->w1_scales_off) >> 6);
      row[2] = static_cast<int32_t>((s_base + hdr->w1_scales_off + 64ULL) >> 6);
      row[3] = static_cast<int32_t>((hdr->w1_scales_len - 64u) / 2u);
      row[4] = static_cast<int32_t>(lut_offs[hdr->tbl_w1_scale] >> 6);
      row[5] = 0;  // overwritten on GPU with k * 98304
      row[6] = 24;
      row[7] = static_cast<int32_t>(hdr->w1_base_e8m0);
      row[8] = 0;
      row[9] = 0;
      // [10..19] e8_w2 (order-0 tANS + row[18]=1 fused transpose -> v5_w2_scales!)
      row[10] = 1536;
      row[11] = static_cast<int32_t>((w2_base + w2h.scales_off) >> 6);
      row[12] = static_cast<int32_t>((w2_base + w2h.scales_off + 64ULL) >> 6);
      row[13] = static_cast<int32_t>((w2h.scales_len - 64u) / 2u);
      row[14] = static_cast<int32_t>(lut_offs[hdr->tbl_w2_scale] >> 6);
      row[15] = 0;  // overwritten on GPU with w2_rel_base + k * 98304
      row[16] = 0;
      row[17] = 255;
      row[18] = 1;  // fused transpose flag in nc16_k1_e8m0_v5_batch!
      row[19] = 0;
      // [20..31] w1_desc for nc16_k1_huf_pair_w1_batch
      row[20] = 0;  // overwritten on GPU with k
      row[21] = static_cast<int32_t>(hdr->n_alive);
      row[22] = static_cast<int32_t>(hdr->w1_base_e8m0);
      row[23] = (hdr->w1_orig_col_off != 0) ? 1 : 0;
      row[24] = static_cast<int32_t>(lut_offs[hdr->tbl_w1_nib] >> 6);
      row[25] = static_cast<int32_t>((s_base + hdr->w1_orig_col_off) >> 6);
      row[26] = static_cast<int32_t>((s_base + hdr->w1_grp_base_off) >> 6);
      row[27] = static_cast<int32_t>((s_base + hdr->w1_stream_off) >> 6);
      row[28] = static_cast<int32_t>(hdr->w1_stream_len / 2u);
      row[29] = 0;
      row[30] = 0;
      row[31] = 0;
      // [32..43] w2_desc for nc16_k1_huf_pair_w2_zskip_batch
      row[32] = 0;  // overwritten on GPU with k
      row[33] = static_cast<int32_t>(w2h.base_e8m0);
      row[34] = static_cast<int32_t>(lut_offs[hdr->tbl_w2_nib] >> 6);
      row[35] = static_cast<int32_t>((w2_base + w2h.col_dir_off) >> 6);
      row[36] = static_cast<int32_t>((w2_base + w2h.col_dir_off + 256ULL) >> 6);
      row[37] = static_cast<int32_t>((w2_base + w2h.stream_off) >> 6);
      row[38] = static_cast<int32_t>(w2h.stream_u16);
      row[39] = 0;
      row[40] = 0;
      row[41] = 0;
      row[42] = 0;
      row[43] = 0;
      g_i2s[key] = slab_slot;
      any_valid_v5_slot = slab_slot;
      return;
    }
    if ((hdr->flags & (NC16_SLAB_FLAG_W1_V5_QUAD8 | NC16_SLAB_FLAG_W2_V5_ZSKIP_1L)) !=
            (NC16_SLAB_FLAG_W1_V5_QUAD8 | NC16_SLAB_FLAG_W2_V5_ZSKIP_1L)) {
      g_i2s[key] = -1;
      return;
    }
    if ((s_base & 63ULL) || (hdr->w1_scales_off & 63ULL) ||
        (hdr->w2_scales_off & 63ULL) || (hdr->w1_meta_off & 63ULL) ||
        (hdr->w1_orig_col_off & 63ULL) || (hdr->w1_grp_base_off & 63ULL) ||
        (hdr->w1_stream_off & 63ULL) || (hdr->w2_col_off_off & 63ULL) ||
        (hdr->w2_stream_off & 63ULL)) {
      g_i2s[key] = -1;
      return;
    }
    int32_t* row = reinterpret_cast<int32_t*>(k1_aux_host + gpu_slot_descs_off) +
                   static_cast<size_t>(slab_slot) * 44u;
    const uint32_t n_grp = (hdr->n_alive + 63u) / 64u;
    // [0..9] e8_w1
    row[0] = static_cast<int32_t>(n_grp * 24u);
    row[1] = static_cast<int32_t>((s_base + hdr->w1_scales_off) >> 6);
    row[2] = static_cast<int32_t>((s_base + hdr->w1_scales_off + 64ULL) >> 6);
    row[3] = static_cast<int32_t>((hdr->w1_scales_len - 64u) / 2u);
    row[4] = static_cast<int32_t>(lut_offs[hdr->tbl_w1_scale] >> 6);
    row[5] = 0;  // overwritten on GPU with k * 98304
    row[6] = 24;
    row[7] = static_cast<int32_t>(hdr->w1_base_e8m0);
    row[8] = 0;
    row[9] = 0;
    // [10..19] e8_w2
    row[10] = 1536;
    row[11] = static_cast<int32_t>((s_base + hdr->w2_scales_off) >> 6);
    row[12] = static_cast<int32_t>((s_base + hdr->w2_scales_off + 64ULL) >> 6);
    row[13] = static_cast<int32_t>((hdr->w2_scales_len - 64u) / 2u);
    row[14] = static_cast<int32_t>(lut_offs[hdr->tbl_w2_scale] >> 6);
    row[15] = 0;  // overwritten on GPU with w2_rel_base + k * 98304
    row[16] = 0;
    row[17] = 255;
    row[18] = 0;
    row[19] = 0;
    // [20..31] w1_desc
    row[20] = 0;  // overwritten on GPU with k
    row[21] = static_cast<int32_t>(hdr->n_alive);
    row[22] = static_cast<int32_t>(hdr->w1_base_e8m0);
    row[23] = static_cast<int32_t>(hdr->flags & NC16_SLAB_FLAG_W1_SCATTER);
    row[24] = static_cast<int32_t>(lut_offs[hdr->tbl_w1_nib] >> 6);
    row[25] = static_cast<int32_t>((s_base + hdr->w1_meta_off) >> 6);
    row[26] = static_cast<int32_t>((s_base + hdr->w1_orig_col_off) >> 6);
    row[27] = static_cast<int32_t>((s_base + hdr->w1_grp_base_off) >> 6);
    row[28] = static_cast<int32_t>((s_base + hdr->w1_stream_off) >> 6);
    row[29] = static_cast<int32_t>(hdr->w1_stream_len / 2u);
    row[30] = 0;
    row[31] = 0;
    // [32..43] w2_desc
    row[32] = 0;  // overwritten on GPU with k
    row[33] = static_cast<int32_t>(hdr->w2_base_e8m0);
    row[34] = static_cast<int32_t>(lut_offs[hdr->tbl_w2_nib] >> 6);
    row[35] = static_cast<int32_t>((s_base + hdr->w2_col_off_off) >> 6);
    row[36] = static_cast<int32_t>((s_base + hdr->w2_col_off_off + 256ULL) >> 6);
    row[37] = static_cast<int32_t>((s_base + hdr->w2_stream_off) >> 6);
    row[38] = static_cast<int32_t>(hdr->w2_stream_len / 2u);
    row[39] = 0;
    row[40] = 0;
    row[41] = 0;
    row[42] = 0;
    row[43] = 0;

    g_i2s[key] = slab_slot;
    any_valid_v5_slot = slab_slot;
  }

  void RebuildGpuSlotTable() {
    if (!k1_aux_ready || !k1_aux_host || gpu_item_to_slot_off == 0) return;
    int32_t* g_i2s = reinterpret_cast<int32_t*>(k1_aux_host + gpu_item_to_slot_off);
    for (size_t i = 0; i < 28u * 512u; ++i) g_i2s[i] = -1;
    any_valid_v5_slot = -1;
    for (size_t iid = 0; iid < item_to_slot.size(); ++iid) {
      int32_t ss = item_to_slot[iid];
      if (ss >= 0 && static_cast<size_t>(ss) < slot_hdrs.size() &&
          slot_hdrs[static_cast<size_t>(ss)].magic == NC16_SLAB_MAGIC) {
        SyncGpuSlotEntry(static_cast<int32_t>(iid), ss,
                         &slot_hdrs[static_cast<size_t>(ss)]);
      }
    }
  }

  int DispatchK1GpuRouteTop10(const nc16_block_desc_t& b, int barrier_after) {
    const uint64_t w2_rel_base = ws.v5_w2_scales.off - ws.v5_w1_scales.off;
    const uint64_t sc[5] = {static_cast<uint64_t>(b.moe_idx),
                            static_cast<uint64_t>(n_experts),
                            static_cast<uint64_t>(topk), w2_rel_base,
                            F32ToU64(route_scale)};
    void* const bufs[15] = {ws_buf,        ws_buf,        param_f32_buf,
                            ws_buf,        ws_buf,        ws_buf,
                            ws_buf,        ws_buf,        ws_buf,
                            k1_aux_buf,    k1_aux_buf,    k1_aux_buf,
                            k1_aux_buf,    k1_aux_buf,    k1_aux_buf};
    const uint64_t offs[15] = {ws.h_lat.off,          ws.router_logits.off,
                               b.moe_router_biases.off, ws.streams.off,
                               ws.h_act.off,          ws.top_w.off,
                               ws.k1_e8_desc.off,     ws.k1_w1_desc.off,
                               ws.k1_w2_desc.off,     gpu_item_to_slot_off,
                               gpu_slot_descs_off,    gpu_abort_off,
                               gpu_abort_streams_off, gpu_route_log_off,
                               gpu_h_lat_log_off};
    const uint64_t lens[15] = {
        ws.h_lat.len, ws.router_logits.len, b.moe_router_biases.len,
        ws.streams.len, ws.h_act.len, ws.top_w.len,
        20ULL * 40ULL, 10ULL * 48ULL, 10ULL * 48ULL,
        28ULL * 512ULL * 4ULL,
        static_cast<uint64_t>(kGpuSlotDescMaxSlots) * 44ULL * 4ULL, 16ULL,
        9216ULL * 4ULL, 28ULL * 16ULL * 4ULL, 28ULL * 768ULL * 4ULL};
    const uint32_t gx = (topk * 2u > 1u) ? (topk * 2u) : 1u;
    return Dispatch(kernels.k1_gpu_route_top10, gx, 1, 1, sc, 5, bufs, offs,
                    lens, 15, barrier_after);
  }

  int DispatchK1E8m0BatchPrebuilt(uint32_t count, int barrier_after) {
    const uint64_t w2_rel_base = ws.v5_w2_scales.off - ws.v5_w1_scales.off;
    const uint64_t out_total = w2_rel_base + ws.v5_w2_scales.len;
    const uint32_t n_it = count * 2u;
    const uint64_t sc[2] = {out_total, slab_pool_bytes};
    void* const bufs[4] = {ws_buf, dense_buf, slab_pool_buf, ws_buf};
    const uint64_t offs[4] = {ws.k1_e8_desc.off, 0ULL, 0ULL,
                              ws.v5_w1_scales.off};
    const uint64_t lens[4] = {static_cast<uint64_t>(n_it) * 40ULL,
                              dense_buf_bytes, slab_pool_bytes, out_total};
    return Dispatch(kernels.k1_e8m0_batch, n_it, 1, 1, sc, 2, bufs, offs, lens,
                    4, barrier_after);
  }

  int DispatchK1MoeW1BatchPrebuilt(uint32_t count, int barrier_after) {
    const uint64_t sc[2] = {topk, slab_pool_bytes};
    void* const bufs[6] = {ws_buf, ws_buf, dense_buf, slab_pool_buf, ws_buf,
                           ws_buf};
    const uint64_t offs[6] = {ws.h_lat.off, ws.k1_w1_desc.off, 0ULL, 0ULL,
                              ws.v5_w1_scales.off, ws.h_act.off};
    const uint64_t lens[6] = {ws.h_lat.len, static_cast<uint64_t>(count) * 48ULL,
                              dense_buf_bytes, slab_pool_bytes,
                              ws.v5_w1_scales.len, ws.h_act.len};
    if (archive_version == NC16_VERSION_V6) {
      return Dispatch(kernels.k1_huf_pair_w1_batch, 16, count, 1, sc, 2, bufs,
                      offs, lens, 6, barrier_after);
    }
    return Dispatch(kernels.k1_mxfp4_w1_batch, 32, count, 1, sc, 2, bufs, offs,
                    lens, 6, barrier_after);
  }

  int DispatchK1MoeW2BatchPrebuilt(uint32_t count, int barrier_after) {
    const uint64_t sc[2] = {topk, slab_pool_bytes};
    const uint64_t slot_out_len =
        static_cast<uint64_t>(topk) * 8ULL * 768ULL * 4ULL;
    if (archive_version == NC16_VERSION_V6) {
      void* const bufs[7] = {ws_buf, ws_buf, ws_buf, dense_buf, slab_pool_buf,
                             ws_buf, ws_buf};
      const uint64_t offs[7] = {ws.h_act.off, ws.top_w.off, ws.k1_w2_desc.off,
                                0ULL, 0ULL, ws.v5_w2_scales.off,
                                ws.slot_out.off};
      const uint64_t lens[7] = {ws.h_act.len, ws.top_w.len,
                                static_cast<uint64_t>(count) * 48ULL,
                                dense_buf_bytes, slab_pool_bytes,
                                ws.v5_w2_scales.len, slot_out_len};
      cur_moe_is_v6 = true;
      cur_moe_is_k1_batched = true;
      cur_moe_combine_slots = topk * 8u;
      return Dispatch(kernels.k1_huf_pair_w2_zskip_batch, 8, count, 1, sc, 2,
                      bufs, offs, lens, 7, barrier_after);
    }
    void* const bufs[7] = {ws_buf, ws_buf, ws_buf, dense_buf, ws_buf,
                           slab_pool_buf, ws_buf};
    const uint64_t offs[7] = {ws.h_act.off, ws.top_w.off, ws.k1_w2_desc.off,
                              0ULL, ws.v5_w2_scales.off, 0ULL, ws.slot_out.off};
    const uint64_t lens[7] = {ws.h_act.len, ws.top_w.len,
                              static_cast<uint64_t>(count) * 48ULL,
                              dense_buf_bytes, ws.v5_w2_scales.len,
                              slab_pool_bytes, slot_out_len};
    cur_moe_is_v5 = true;
    cur_moe_is_k1_batched = true;
    cur_moe_combine_slots = topk * 8u;
    return Dispatch(kernels.k1_mxfp4_w2_zskip_batch, 8, count, 1, sc, 2, bufs,
                    offs, lens, 7, barrier_after);
  }

  void FlushPendingDsaKv() {
    FlushDeferredFreeSlots();
    if (pending_dsa_kv.empty() || !kv_pager || !dsa_hot_kv_host) return;
    if (vk_seq_defer_kv) {
      // Sequential verify-K: defer pager appends until verify_commit so
      // rejected tail positions never reach the pager (page canopy / indexer
      // state stays exact). tok_idx = position index inside the verify window.
      for (auto& p : pending_dsa_kv) {
        p.tok_idx = static_cast<uint32_t>(p.token_pos - vk_seq_pos0);
        vk_pending_dsa_kv.push_back(p);
      }
      pending_dsa_kv.clear();
      return;
    }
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

  inline float* VkF32(const nc16_buf_slice_t& s) {
    return reinterpret_cast<float*>(vk_ws_host + s.off);
  }
  inline int32_t* VkI32(const nc16_buf_slice_t& s) {
    return reinterpret_cast<int32_t*>(vk_ws_host + s.off);
  }

  // ---- NC16_VK_BISECT debug hook (env-gated; production no-op) ----
  // When NC16_VK_BISECT=<dir> is set, the batched verify_k path runs fully
  // synchronous per block (chain tail disabled) and dumps token-0 residual /
  // intermediate slices to <dir>/<tag>_<slice>.bin. tests/bisect_vk_k1.py
  // diffs them against the K=1 path (driven block-by-block via
  // nc16_decode_run_block + nc16_decode_debug_dump_ws) to pinpoint the first
  // diverging block / sub-op between step_token and batched verify_k.
  static const char* BisectDir() {
    static const char* dir = std::getenv("NC16_VK_BISECT");
    return dir;
  }
  bool BisectActive() const { return BisectDir() != nullptr; }
  void BisectWriteFile(const char* tag, const char* slice, const void* data,
                       uint64_t bytes) const {
    const char* dir = BisectDir();
    if (!dir || !data || bytes == 0) return;
    char path[640];
    std::snprintf(path, sizeof(path), "%s/%s_%s.bin", dir, tag, slice);
    if (FILE* f = std::fopen(path, "wb")) {
      std::fwrite(data, 1, static_cast<size_t>(bytes), f);
      std::fclose(f);
    }
  }
  // Dumps token-0 slices from the vk workspace (from_vk=true) or the K=1 ws
  // workspace. vk slices are token-major [K, ...], so token 0 starts at
  // s.off; ws slices are single-token already.
  void BisectDumpSlices(const char* tag, bool from_vk) const {
    if (!BisectActive()) return;
    const uint8_t* base = from_vk ? vk_ws_host : ws_host;
    if (!base) return;
    const nc16_ws_layout_t& w = ws;
    const VkWsLayout& v = vk;
    auto dump = [&](const char* name, const nc16_buf_slice_t& s,
                    uint64_t bytes) {
      if (s.len >= bytes) BisectWriteFile(tag, name, base + s.off, bytes);
    };
    const uint64_t d4 = static_cast<uint64_t>(dim) * 4ULL;
    if (from_vk) {
      dump("streams", v.streams, 3ULL * d4);
      dump("x_norm", v.x_norm, d4);
      dump("routed_in", v.routed_in, d4);
      dump("router_logits", v.router_logits,
           static_cast<uint64_t>(n_experts) * 4ULL);
      dump("h_lat", v.h_lat, static_cast<uint64_t>(expert_latent_dim) * 4ULL);
      dump("top_w", v.top_w, static_cast<uint64_t>(topk) * 4ULL);
      dump("upd", v.upd, d4);
      dump("mlp_a", v.mlp_a, static_cast<uint64_t>(dense_ffn_dim) * 4ULL);
      dump("shared_out", v.shared_out, d4);
      dump("routed_out", v.routed_out, d4);
      dump("routed_sum", v.routed_sum,
           static_cast<uint64_t>(expert_latent_dim) * 4ULL);
      dump("routed_norm", v.routed_norm,
           static_cast<uint64_t>(expert_latent_dim) * 4ULL);
      dump("shared_in", v.shared_in, d4);
      dump("gdp_y", v.gdp_y, 1536ULL * 4ULL);
      dump("dsa_o", v.dsa_o, 4096ULL * 4ULL);
    } else {
      dump("streams", w.streams, 3ULL * d4);
      dump("x_norm", w.x_norm, d4);
      dump("routed_in", w.routed_in, d4);
      dump("router_logits", w.router_logits,
           static_cast<uint64_t>(n_experts) * 4ULL);
      dump("h_lat", w.h_lat, static_cast<uint64_t>(expert_latent_dim) * 4ULL);
      dump("top_w", w.top_w, static_cast<uint64_t>(topk) * 4ULL);
      dump("upd", w.upd, d4);
      dump("mlp_a", w.mlp_a, static_cast<uint64_t>(dense_ffn_dim) * 4ULL);
      dump("shared_out", w.shared_out, d4);
      dump("routed_out", w.routed_out, d4);
      dump("routed_sum", w.routed_sum,
           static_cast<uint64_t>(expert_latent_dim) * 4ULL);
      dump("routed_norm", w.routed_norm,
           static_cast<uint64_t>(expert_latent_dim) * 4ULL);
      dump("shared_in", w.shared_in, d4);
      dump("gdp_y", w.gdp_y, 1536ULL * 4ULL);
      dump("dsa_o", w.dsa_o, 4096ULL * 4ULL);
    }
  }

  inline const V5KsEntry* FindV5Ksplit(const nc16_dense_lin_desc_t& d) const {
    if (!v5_ks_enabled || !v5_ks_buf || d.codec != NC16_CODEC_BF16_SHIFT_K2) {
      return nullptr;
    }
    auto it = v5_ks_map.find(d.s0_off);
    return (it != v5_ks_map.end()) ? &it->second : nullptr;
  }

  int InitV5Ksplit() {
    if (archive_version < 5u || !kernels.tans_bf16_v5_build_ksplit ||
        !kernels.tans_bf16_v5_ksplit || !kernels.tans_bf16_v5_ksplit_combine) {
      return 0;
    }
    if (enable_k1_megakernels && !profile_stages && !kernels.vk_bf16_v5_k4) {
      return 0;
    }
    if (const char* env = std::getenv("NC16_V5_KSPLIT")) {
      if (env[0] == '0' && env[1] == '\0') return 0;
    }

    struct PendingKs {
      nc16_dense_lin_desc_t d;
      uint32_t ks;
      uint64_t off;
      uint64_t len;
    };
    std::vector<PendingKs> list;
    list.reserve(256);
    std::unordered_map<uint64_t, bool> seen;
    uint64_t cur = 0;
    // 6 concurrent partial slots of 16 * 4096 * 4 B = 256 KiB each (1.5 MiB total)
    // Covers all 6 concurrent GDP projections + ks=4*12288 (192 KiB), ks=8*4096 (128 KiB), etc.!
    v5_ks_part_off = 0;
    v5_ks_part_stride = 16ULL * 4096ULL * 4ULL;
    cur = nc16_align_up(6ULL * v5_ks_part_stride, 256ULL);

    auto maybe_add = [&](const nc16_dense_lin_desc_t& d, uint32_t ks) {
      if (d.codec != NC16_CODEC_BF16_SHIFT_K2 || d.n_out == 0 || d.k_in < 256u ||
          d.s0_len == 0 || d.s1_len == 0 || ks <= 1u || d.n_out > 12288u ||
          ks > 16u) {
        return;
      }
      if (static_cast<uint64_t>(ks) * static_cast<uint64_t>(d.n_out) * 4ULL >
          v5_ks_part_stride) {
        return;
      }
      const uint32_t k16 = d.k_in / 16u;
      if (k16 < ks * 2u) return;
      if (seen.find(d.s0_off) != seen.end()) return;
      seen[d.s0_off] = true;
      const uint64_t bytes =
          static_cast<uint64_t>(ks) * static_cast<uint64_t>(d.n_out) * 8ULL;
      list.push_back({d, ks, cur, bytes});
      v5_ks_map[d.s0_off] = {cur, bytes, ks};
      cur = nc16_align_up(cur + bytes, 256ULL);
    };

    for (const auto& b : blocks) {
      if (b.ltype == NC16_BLOCK_MLP) {
        maybe_add(b.mlp_w1, 4u);
        maybe_add(b.mlp_w2, 8u);
      } else if (b.ltype == NC16_BLOCK_LINEAR_ATTN) {
        maybe_add(b.gdp_w_decay, 16u);
        maybe_add(b.gdp_w_beta, 16u);
        maybe_add(b.gdp_wo_gate, 8u);
        maybe_add(b.gdp_wq, 4u);
        maybe_add(b.gdp_wv, 4u);
        maybe_add(b.gdp_wk, 4u);
        maybe_add(b.gdp_wo, 8u);
      } else if (b.ltype == NC16_BLOCK_SHORTCUT_MOE_GDP) {
        maybe_add(b.moe_gate, 16u);
        maybe_add(b.moe_down_proj, 16u);
        maybe_add(b.moe_up_proj, 8u);
        maybe_add(b.shared_w1, 8u);
        maybe_add(b.shared_w2, 8u);
        maybe_add(b.gdp_w_decay, 16u);
        maybe_add(b.gdp_w_beta, 16u);
        maybe_add(b.gdp_wo_gate, 8u);
        maybe_add(b.gdp_wq, 4u);
        maybe_add(b.gdp_wv, 4u);
        maybe_add(b.gdp_wk, 4u);
        maybe_add(b.gdp_wo, 8u);
      } else if (b.ltype == NC16_BLOCK_SHORTCUT_MOE_ATTN) {
        maybe_add(b.moe_gate, 16u);
        maybe_add(b.moe_down_proj, 16u);
        maybe_add(b.moe_up_proj, 8u);
        maybe_add(b.shared_w1, 8u);
        maybe_add(b.shared_w2, 8u);
        maybe_add(b.dsa_wk, 8u);
        maybe_add(b.dsa_wv, 8u);
        maybe_add(b.dsa_wq, 4u);
        maybe_add(b.dsa_wo, 8u);
      }
    }
    if (list.empty()) return 0;

    if (std::getenv("NC16_V5_KSPLIT_TRACE")) {
      std::fprintf(stderr,
                   "[InitV5Ksplit] tensors=%zu total_bytes=%llu (%.3f MiB)\n",
                   list.size(), static_cast<unsigned long long>(cur),
                   static_cast<double>(cur) / (1024.0 * 1024.0));
    }

    const uint64_t total_bytes = nc16_align_up(cur, NC16_PAGE_ALIGN);
    void* dummy_host = nullptr;
    v5_ks_buf = nc16_hal_alloc_buffer(hal, total_bytes, 4096ULL, &dummy_host);
    if (!v5_ks_buf) {
      v5_ks_map.clear();
      return 0;  // Non-fatal fallback to non-ksplit v5_w64
    }

    if (nc16_hal_batch_begin(hal) != 0) {
      nc16_hal_free_buffer(hal, v5_ks_buf);
      v5_ks_buf = nullptr;
      v5_ks_map.clear();
      return -1;
    }
    for (size_t i = 0; i < list.size(); ++i) {
      const auto& p = list[i];
      const uint64_t lut_off = lut_offs[p.d.table_id];
      const uint64_t meta2_len = static_cast<uint64_t>(p.d.n_out) * 8ULL;
      const uint64_t n_grp = (static_cast<uint64_t>(p.d.n_out) + 63ULL) / 64ULL;
      const uint64_t gb_off =
          p.d.s0_off + nc16_align_up(meta2_len, NC16_STREAM_ALIGN);
      const uint64_t gb_len = n_grp * 4ULL;
      const uint64_t stream_words = p.d.s1_len / 4ULL;
      const uint64_t sc[4] = {p.d.n_out, p.d.k_in, stream_words, p.ks};
      void* const bufs[5] = {dense_buf, dense_buf, dense_buf, dense_buf,
                             v5_ks_buf};
      const uint64_t offs[5] = {lut_off, p.d.s0_off, gb_off, p.d.s1_off, p.off};
      const uint64_t lens[5] = {4096ULL, meta2_len, gb_len, p.d.s1_len, p.len};
      const int bar = (i + 1u == list.size()) ? 1 : 0;
      if (Dispatch(kernels.tans_bf16_v5_build_ksplit,
                   static_cast<uint32_t>(n_grp), 1, 1, sc, 4, bufs, offs, lens,
                   5, bar) != 0) {
        nc16_hal_free_buffer(hal, v5_ks_buf);
        v5_ks_buf = nullptr;
        v5_ks_map.clear();
        return -1;
      }
    }
    if (nc16_hal_batch_submit_and_wait(hal) != 0) {
      SetDecodeError(std::string("InitV5Ksplit submit_and_wait failed: ") +
                     nc16_hal_last_error());
      nc16_hal_free_buffer(hal, v5_ks_buf);
      v5_ks_buf = nullptr;
      v5_ks_map.clear();
      return -1;
    }
    v5_ks_enabled = true;
    return 0;
  }

  int DispatchV5KsplitStage1Ex(const nc16_dense_lin_desc_t& d,
                               const V5KsEntry& ks, void* part_buf,
                               uint64_t part_off, uint64_t part_len,
                               void* x_buf, uint64_t x_off, uint64_t x_len,
                               uint32_t n_tokens, int barrier_after) {
    const uint64_t lut_off = lut_offs[d.table_id];
    const uint64_t stream_words = d.s1_len / 4ULL;
    const uint32_t shift_mode =
        static_cast<uint32_t>(d.flags & NC16_BFK2_SHIFT_MASK);
    const uint64_t meta2_len = static_cast<uint64_t>(d.n_out) * 8ULL;
    const uint64_t n_grp = (static_cast<uint64_t>(d.n_out) + 63ULL) / 64ULL;
    const uint64_t gb_off =
        d.s0_off + nc16_align_up(meta2_len, NC16_STREAM_ALIGN);
    const uint64_t gb_len = n_grp * 4ULL;
    const uint64_t base_off =
        d.s0_off + nc16_align_up(
                       nc16_align_up(meta2_len, NC16_STREAM_ALIGN) + gb_len,
                       NC16_STREAM_ALIGN);
    const uint64_t base_len =
        (shift_mode == NC16_BFK2_SHIFT_CONST)
            ? 1ULL
            : ((shift_mode == NC16_BFK2_SHIFT_ROW)
                   ? static_cast<uint64_t>(d.n_out)
                   : static_cast<uint64_t>(d.k_in));
    void* const bufs[9] = {x_buf,     dense_buf, dense_buf,
                           v5_ks_buf, dense_buf, dense_buf,
                           dense_buf, dense_buf, part_buf};
    const uint64_t offs[9] = {x_off,  lut_off,  d.s0_off, ks.off,  gb_off,
                              base_off, d.s1_off, d.s2_off, part_off};
    const uint64_t lens[9] = {x_len,    4096ULL,  meta2_len, ks.len,   gb_len,
                              base_len, d.s1_len, d.s2_len,  part_len};
    if (n_tokens == 1u) {
      const uint64_t sc[5] = {d.n_out, d.k_in, stream_words,
                              I32ToU64(static_cast<int32_t>(shift_mode)),
                              base_len};
      return Dispatch(kernels.tans_bf16_v5_ksplit, static_cast<uint32_t>(n_grp),
                      ks.k_split, 1, sc, 5, bufs, offs, lens, 9, barrier_after);
    }
    void* vk_ks_k = nullptr;
    uint32_t kt = 4u;
    if (n_tokens <= 4u && kernels.vk_bf16_v5_ksplit_k4) {
      vk_ks_k = kernels.vk_bf16_v5_ksplit_k4;
      kt = 4u;
    } else if (n_tokens <= 8u && kernels.vk_bf16_v5_ksplit_k8) {
      vk_ks_k = kernels.vk_bf16_v5_ksplit_k8;
      kt = 8u;
    } else if (kernels.vk_bf16_v5_ksplit_k16) {
      vk_ks_k = kernels.vk_bf16_v5_ksplit_k16;
      kt = 16u;
    } else if (kernels.vk_bf16_v5_ksplit_k8) {
      vk_ks_k = kernels.vk_bf16_v5_ksplit_k8;
      kt = 8u;
    } else if (kernels.vk_bf16_v5_ksplit_k4) {
      vk_ks_k = kernels.vk_bf16_v5_ksplit_k4;
      kt = 4u;
    }
    if (!vk_ks_k) {
      SetDecodeError("missing vk_bf16_v5_ksplit_k* kernel");
      return -1;
    }
    const uint32_t gz = (n_tokens + kt - 1u) / kt;
    const uint64_t sc[6] = {d.n_out,
                            d.k_in,
                            n_tokens,
                            stream_words,
                            I32ToU64(static_cast<int32_t>(shift_mode)),
                            base_len};
    return Dispatch(vk_ks_k, static_cast<uint32_t>(n_grp), ks.k_split, gz, sc,
                    6, bufs, offs, lens, 9, barrier_after);
  }

  int DispatchV5KsplitStage2Ex(const nc16_dense_lin_desc_t& d,
                               const V5KsEntry& ks, void* part_buf,
                               uint64_t part_off, uint64_t part_len,
                               void* y_buf, uint64_t y_off, uint64_t y_len,
                               uint32_t n_tokens, int32_t add_flag,
                               int barrier_after) {
    const uint64_t n_grp = (static_cast<uint64_t>(d.n_out) + 63ULL) / 64ULL;
    const uint64_t sc[3] = {d.n_out, ks.k_split, I32ToU64(add_flag)};
    void* const bufs[2] = {part_buf, y_buf};
    const uint64_t offs[2] = {part_off, y_off};
    const uint64_t lens[2] = {part_len, y_len};
    return Dispatch(kernels.tans_bf16_v5_ksplit_combine,
                    static_cast<uint32_t>(n_grp), n_tokens, 1, sc, 3, bufs,
                    offs, lens, 2, barrier_after);
  }

  bool HasVkV5KsplitKernel() const {
    return kernels.vk_bf16_v5_ksplit_k4 != nullptr ||
           kernels.vk_bf16_v5_ksplit_k8 != nullptr ||
           kernels.vk_bf16_v5_ksplit_k16 != nullptr;
  }

  int DispatchV5KsplitStage1(const nc16_dense_lin_desc_t& d,
                             const V5KsEntry& ks, uint32_t part_slot,
                             void* x_buf, uint64_t x_off, uint64_t x_len,
                             int barrier_after) {
    const uint64_t part_off =
        v5_ks_part_off + static_cast<uint64_t>(part_slot) * v5_ks_part_stride;
    const uint64_t part_len =
        static_cast<uint64_t>(ks.k_split) * static_cast<uint64_t>(d.n_out) * 4ULL;
    return DispatchV5KsplitStage1Ex(d, ks, v5_ks_buf, part_off, part_len, x_buf,
                                    x_off, x_len, 1u, barrier_after);
  }

  int DispatchV5KsplitStage2(const nc16_dense_lin_desc_t& d,
                             const V5KsEntry& ks, uint32_t part_slot,
                             void* y_buf, uint64_t y_off, uint64_t y_len,
                             int32_t add_flag, int barrier_after) {
    const uint64_t part_off =
        v5_ks_part_off + static_cast<uint64_t>(part_slot) * v5_ks_part_stride;
    const uint64_t part_len =
        static_cast<uint64_t>(ks.k_split) * static_cast<uint64_t>(d.n_out) * 4ULL;
    return DispatchV5KsplitStage2Ex(d, ks, v5_ks_buf, part_off, part_len, y_buf,
                                    y_off, y_len, 1u, add_flag, barrier_after);
  }

  int DispatchDenseLinearEx(const nc16_dense_lin_desc_t& d, void* x_buf,
                            uint64_t x_off, uint64_t x_len, void* y_buf,
                            uint64_t y_off, uint64_t y_len, uint32_t n_tokens,
                            int32_t add_flag, int barrier_after,
                            const nc16_buf_slice_t* wl = nullptr,
                            const nc16_buf_slice_t* rl = nullptr,
                            int32_t combine_mode = 0) {
    if (d.table_id >= NC16_DECODE_MAX_TABLES || !lut_valid[d.table_id]) {
      SetDecodeError("invalid table_id in dense linear");
      return -1;
    }
    const uint64_t lut_off = lut_offs[d.table_id];
    const uint64_t stream_words = d.s1_len / 4ULL;

    if (d.codec == NC16_CODEC_BF16_SHIFT_K2) {
      if (n_tokens == 1u && (barrier_after != 0 || ProfActive())) {
        if (const V5KsEntry* ks = FindV5Ksplit(d)) {
          if (DispatchV5KsplitStage1(d, *ks, 0u, x_buf, x_off, x_len, 1) != 0)
            return -1;
          return DispatchV5KsplitStage2(d, *ks, 0u, y_buf, y_off, y_len,
                                        add_flag, barrier_after);
        }
      }
      if (n_tokens > 1u && barrier_after != 0 && vk_ws_buf &&
          HasVkV5KsplitKernel()) {
        if (const V5KsEntry* ks = FindV5Ksplit(d)) {
          const uint64_t part_len = static_cast<uint64_t>(n_tokens) *
                                    static_cast<uint64_t>(ks->k_split) *
                                    static_cast<uint64_t>(d.n_out) * 4ULL;
          if (part_len <= vk.zskip_partial.len) {
            if (DispatchV5KsplitStage1Ex(d, *ks, vk_ws_buf, vk.zskip_partial.off,
                                         part_len, x_buf, x_off, x_len,
                                         n_tokens, 1) != 0)
              return -1;
            return DispatchV5KsplitStage2Ex(d, *ks, vk_ws_buf,
                                            vk.zskip_partial.off, part_len,
                                            y_buf, y_off, y_len, n_tokens,
                                            add_flag, barrier_after);
          }
        }
      }
      const uint32_t shift_mode = static_cast<uint32_t>(d.flags & NC16_BFK2_SHIFT_MASK);
      const uint64_t meta2_len = static_cast<uint64_t>(d.n_out) * 8ULL;
      const uint64_t n_grp = (static_cast<uint64_t>(d.n_out) + 63ULL) / 64ULL;
      const uint64_t gb_off = d.s0_off + nc16_align_up(meta2_len, NC16_STREAM_ALIGN);
      const uint64_t gb_len = n_grp * 4ULL;
      const uint64_t base_off =
          d.s0_off + nc16_align_up(nc16_align_up(meta2_len, NC16_STREAM_ALIGN) + gb_len,
                                   NC16_STREAM_ALIGN);
      const uint64_t base_len =
          (shift_mode == NC16_BFK2_SHIFT_CONST)
              ? 1ULL
              : ((shift_mode == NC16_BFK2_SHIFT_ROW) ? static_cast<uint64_t>(d.n_out)
                                                     : static_cast<uint64_t>(d.k_in));
      void* const bufs[8] = {x_buf,     dense_buf, dense_buf, dense_buf,
                             dense_buf, dense_buf, dense_buf, y_buf};
      const uint64_t offs[8] = {x_off,   lut_off,  d.s0_off, gb_off,
                                base_off, d.s1_off, d.s2_off, y_off};
      const uint64_t lens[8] = {x_len,    4096ULL,  meta2_len, gb_len,
                                base_len, d.s1_len, d.s2_len,  y_len};

      if (n_tokens > 1u) {
        void* vk_k = nullptr;
        uint32_t kt = 4u;
        if (n_tokens <= 4u && kernels.vk_bf16_v5_k4) {
          vk_k = kernels.vk_bf16_v5_k4;
          kt = 4u;
        } else if (n_tokens <= 8u && kernels.vk_bf16_v5_k8) {
          vk_k = kernels.vk_bf16_v5_k8;
          kt = 8u;
        } else if (kernels.vk_bf16_v5_k16) {
          vk_k = kernels.vk_bf16_v5_k16;
          kt = 16u;
        } else if (kernels.vk_bf16_v5_k8) {
          vk_k = kernels.vk_bf16_v5_k8;
          kt = 8u;
        } else if (kernels.vk_bf16_v5_k4) {
          vk_k = kernels.vk_bf16_v5_k4;
          kt = 4u;
        }
        if (vk_k) {
          const uint32_t gx = static_cast<uint32_t>(n_grp);
          const uint32_t gy = (n_tokens + kt - 1u) / kt;
          const uint64_t sc[7] = {d.n_out,
                                  d.k_in,
                                  n_tokens,
                                  stream_words,
                                  I32ToU64(add_flag),
                                  I32ToU64(static_cast<int32_t>(shift_mode)),
                                  base_len};
          return Dispatch(vk_k, gx, gy, 1, sc, 7, bufs, offs, lens, 8,
                          barrier_after);
        }
      }

      void* v5_k = (n_tokens == 1u && kernels.tans_bf16_v5_w64)
                       ? kernels.tans_bf16_v5_w64
                       : kernels.tans_bf16_v5;
      if (!v5_k) {
        SetDecodeError("missing nc16_tans_bf16_v5 kernel for v5 SHIFT_K2 tensor");
        return -1;
      }
      const uint32_t gx = (v5_k == kernels.tans_bf16_v5_w64)
                              ? static_cast<uint32_t>(n_grp)
                              : ((d.n_out + 127u) / 128u);
      const uint64_t sc[6] = {d.n_out,
                              d.k_in,
                              stream_words,
                              I32ToU64(add_flag),
                              I32ToU64(static_cast<int32_t>(shift_mode)),
                              base_len};
      return Dispatch(v5_k, gx, n_tokens, 1, sc, 6, bufs, offs, lens, 8,
                      barrier_after);
    }

    if (d.codec == NC16_CODEC_BF16_TANS_W64) {
      if (n_tokens == 1u) {
        const uint32_t gx = (d.n_out + 63u) / 64u;
        const uint64_t sc[4] = {d.n_out, d.k_in, stream_words, I32ToU64(add_flag)};
        void* const bufs[6] = {x_buf,     dense_buf, dense_buf,
                               dense_buf, dense_buf, y_buf};
        const uint64_t offs[6] = {x_off, lut_off, d.s0_off,
                                  d.s1_off, d.s2_off, y_off};
        const uint64_t lens[6] = {x_len, 4096ULL, d.s0_len,
                                  d.s1_len, d.s2_len, y_len};
        return Dispatch(kernels.tans_bf16_gemv, gx, 1, 1, sc, 4, bufs, offs,
                        lens, 6, barrier_after);
      }
      // Token block for the verify GEMV. The 16-token kernel lands at 0.9-1.8
      // waves per SIMD slot on gfx1151 and measures 1.24-2.3x slower than the
      // 8-token block at 16 tokens: two 8-token blocks read the same weights,
      // and the duplicate stream is absorbed by L2/MALL while doubling the
      // memory-level parallelism. NC16_VK_TOKBLK=16 restores the old choice.
      static const uint32_t vk_tokblk = []() -> uint32_t {
        const char* ev = std::getenv("NC16_VK_TOKBLK");
        const int v = ev ? std::atoi(ev) : 0;
        return (v == 4 || v == 8 || v == 16) ? static_cast<uint32_t>(v) : 8u;
      }();
      void* vk_k = nullptr;
      uint32_t kt = 4u;
      if (n_tokens <= 4u && kernels.vk_bf16_k4) {
        vk_k = kernels.vk_bf16_k4;
        kt = 4u;
      } else if (n_tokens <= 8u && kernels.vk_bf16_k8) {
        vk_k = kernels.vk_bf16_k8;
        kt = 8u;
      } else if (vk_tokblk >= 16u && kernels.vk_bf16_k16) {
        vk_k = kernels.vk_bf16_k16;
        kt = 16u;
      } else if (kernels.vk_bf16_k8) {
        vk_k = kernels.vk_bf16_k8;
        kt = 8u;
      } else if (kernels.vk_bf16_k16) {
        vk_k = kernels.vk_bf16_k16;
        kt = 16u;
      }
      if (vk_k) {
        const uint32_t gx = (d.n_out + 127u) / 128u;
        const uint32_t gy = (n_tokens + kt - 1u) / kt;
        const int32_t act_mode = (add_flag == 1) ? 2 : 0;
        const uint64_t sc[5] = {d.n_out, d.k_in, n_tokens, stream_words,
                                I32ToU64(act_mode)};
        void* const bufs[6] = {x_buf,     dense_buf, dense_buf,
                               dense_buf, dense_buf, y_buf};
        const uint64_t offs[6] = {x_off, lut_off, d.s0_off,
                                  d.s1_off, d.s2_off, y_off};
        const uint64_t lens[6] = {x_len, 4096ULL, d.s0_len,
                                  d.s1_len, d.s2_len, y_len};
        return Dispatch(vk_k, gx, gy, 1, sc, 5, bufs, offs, lens, 6,
                        barrier_after);
      }
      // Fallback: loop K=1 gemv per token
      const uint64_t x_stride = static_cast<uint64_t>(d.k_in) * 4ULL;
      const uint64_t y_stride = static_cast<uint64_t>(d.n_out) * 4ULL;
      const uint32_t gx = (d.n_out + 63u) / 64u;
      for (uint32_t t = 0; t < n_tokens; ++t) {
        const uint64_t sc[4] = {d.n_out, d.k_in, stream_words, I32ToU64(add_flag)};
        void* const bufs[6] = {x_buf,     dense_buf, dense_buf,
                               dense_buf, dense_buf, y_buf};
        const uint64_t offs[6] = {x_off + t * x_stride, lut_off, d.s0_off,
                                  d.s1_off, d.s2_off, y_off + t * y_stride};
        const uint64_t lens[6] = {x_stride, 4096ULL, d.s0_len,
                                  d.s1_len, d.s2_len, y_stride};
        int bar = (t + 1u == n_tokens) ? barrier_after : 0;
        if (Dispatch(kernels.tans_bf16_gemv, gx, 1, 1, sc, 4, bufs, offs, lens,
                     6, bar) != 0)
          return -1;
      }
      return 0;
    }

    if (d.codec == NC16_CODEC_BF16_W2_ZSKIP) {
      const uint32_t n_tiles = d.n_out / 768u;
      const uint32_t k_split = 32u;
      if (n_tokens == 1u) {
        const uint64_t sc1[2] = {d.k_in, stream_words};
        void* const b1[6] = {x_buf,     dense_buf, dense_buf,
                             dense_buf, dense_buf, ws_buf};
        const uint64_t o1[6] = {x_off, lut_off, d.s0_off,
                                d.s1_off, d.s2_off, ws.zskip_partial.off};
        const uint64_t l1[6] = {x_len, 4096ULL, d.s0_len,
                                d.s1_len, d.s2_len, ws.zskip_partial.len};
        int rc = Dispatch(kernels.tans_bf16_w2_zskip, n_tiles, k_split, 1, sc1,
                          2, b1, o1, l1, 6, /*barrier_after=*/1);
        if (rc != 0) return rc;
        const uint32_t wg_c = (d.n_out + 255u) / 256u;
        const uint64_t sc2[3] = {d.n_out, k_split, I32ToU64(add_flag)};
        void* const b2[2] = {ws_buf, y_buf};
        const uint64_t o2[2] = {ws.zskip_partial.off, y_off};
        const uint64_t l2[2] = {ws.zskip_partial.len, y_len};
        return Dispatch(kernels.tans_bf16_w2_zskip_combine, wg_c, 1, 1, sc2, 3,
                        b2, o2, l2, 2, barrier_after);
      }
      void* z_k = nullptr;
      uint32_t kt = 4u;
      if (n_tokens <= 4u && kernels.vk_bf16_w2_zskip_k4) {
        z_k = kernels.vk_bf16_w2_zskip_k4;
        kt = 4u;
      } else if (kernels.vk_bf16_w2_zskip_k8) {
        z_k = kernels.vk_bf16_w2_zskip_k8;
        kt = 8u;
      }
      if (!z_k || !vk_ws_buf) {
        SetDecodeError("missing vk_bf16_w2_zskip_k4/k8 kernel for batched verify");
        return -1;
      }
      const uint32_t gz = (n_tokens + kt - 1u) / kt;
      const uint64_t part_per_tok =
          static_cast<uint64_t>(k_split) * static_cast<uint64_t>(d.n_out) * 4ULL;
      const uint64_t sc1[3] = {d.k_in, n_tokens, stream_words};
      void* const b1[6] = {x_buf,     dense_buf, dense_buf,
                           dense_buf, dense_buf, vk_ws_buf};
      const uint64_t o1[6] = {x_off, lut_off, d.s0_off,
                              d.s1_off, d.s2_off, vk.zskip_partial.off};
      const uint64_t l1[6] = {x_len, 4096ULL, d.s0_len,
                              d.s1_len, d.s2_len, n_tokens * part_per_tok};
      if (Dispatch(z_k, n_tiles, k_split, gz, sc1, 3, b1, o1, l1, 6, 1) != 0)
        return -1;
      const uint32_t wg_c = (d.n_out + 255u) / 256u;
      const uint64_t y_stride = static_cast<uint64_t>(d.n_out) * 4ULL;
      for (uint32_t t = 0; t < n_tokens; ++t) {
        const uint64_t sc2[3] = {d.n_out, k_split, I32ToU64(add_flag)};
        void* const b2[2] = {vk_ws_buf, y_buf};
        const uint64_t o2[2] = {vk.zskip_partial.off + t * part_per_tok,
                                y_off + t * y_stride};
        const uint64_t l2[2] = {part_per_tok, y_stride};
        int bar = (t + 1u == n_tokens) ? barrier_after : 0;
        if (Dispatch(kernels.tans_bf16_w2_zskip_combine, wg_c, 1, 1, sc2, 3, b2,
                     o2, l2, 2, bar) != 0)
          return -1;
      }
      return 0;
    }

    // v6 native dense BF16-SHK2-4W (codec 5): the .nc16 stores the whole SHK2
    // stream group in place, so no .k1shk2 sidecar is needed. stream0 =
    // init_st[n*3]u16 || orig_row[n]u32 || grp_base[n_grp]u32 || base[base_len]u8
    // (each part 64 B aligned), stream1 = u32 pack stream, stream2 = sm6.
    if (d.codec == NC16_CODEC_BF16_SHK2_4W) {
      if (!kernels.sfc_bf16_shk2_gemv) {
        SetDecodeError("v6 SHK2_4W dense: sfc_bf16_shk2_gemv not loaded");
        return -1;
      }
      const uint32_t shift_mode = static_cast<uint32_t>(d.flags & NC16_BFK2_SHIFT_MASK);
      const uint64_t n = static_cast<uint64_t>(d.n_out);
      const uint64_t k = static_cast<uint64_t>(d.k_in);
      const uint64_t n_grp = (n + 63ULL) / 64ULL;
      const uint64_t ist_off = d.s0_off;
      const uint64_t ist_len = n * 6ULL;  /* init_st[n*3] u16 */
      const uint64_t orow_off = ist_off + nc16_align_up(ist_len, NC16_STREAM_ALIGN);
      const uint64_t orow_len = n * 4ULL;
      const uint64_t gb_off = orow_off + nc16_align_up(orow_len, NC16_STREAM_ALIGN);
      const uint64_t gb_len = n_grp * 4ULL;
      const uint64_t base_off = gb_off + nc16_align_up(gb_len, NC16_STREAM_ALIGN);
      const uint64_t base_len =
          (shift_mode == NC16_BFK2_SHIFT_CONST)
              ? 1ULL
              : ((shift_mode == NC16_BFK2_SHIFT_ROW) ? n : k);
      const uint64_t stream_words = d.s1_len / 4ULL;
      const uint64_t sc[6] = {n, k, stream_words, I32ToU64(add_flag),
                              I32ToU64(static_cast<int32_t>(shift_mode)), base_len};
      const uint32_t wg = static_cast<uint32_t>((n + 63ULL) / 64ULL);
      void* const bufs[9] = {x_buf,     dense_buf, dense_buf, dense_buf, dense_buf,
                             dense_buf, dense_buf, dense_buf, y_buf};
      const uint64_t offs[9] = {x_off,   lut_off, ist_off,     orow_off, gb_off,
                                base_off, d.s1_off, d.s2_off,   y_off};
      const uint64_t lens[9] = {x_len,     8192ULL,    ist_len,    orow_len, gb_len,
                                base_len, d.s1_len,  d.s2_len,   y_len};
      return Dispatch(kernels.sfc_bf16_shk2_gemv, wg, n_tokens, 1, sc, 6, bufs,
                      offs, lens, 9, barrier_after);
    }

    // v6 native dense BF16-DWZ-48 (codec 10): column-wise zero-skip w2 read
    // straight out of the .nc16 (stream0 = col_off[K]u32 || col_ml[K]u16 ||
    // base_col[K]u8, stream1 = column tiles + sentinel, stream2 = sm6).
    // One fused wave32 dispatch, then the shared k-split combine. The DWZ-48
    // kernel structurally produces [k_split][12*4*64=3072] f32 partials and
    // reads x as a single [k_dim] token, so this path requires n_out == 3072
    // and n_tokens == 1. The combine writes y into ws_buf (its y binding is
    // hardwired to the decode workspace), so y_buf must be ws_buf; default
    // combine_mode 0 writes the raw sum to y_ws (matching every other dense
    // codec), while callers that omit a following DispatchWriteStreams (e.g.
    // dense mlp_w2) explicitly pass combine_mode 2 to fuse hc_write_streams.
    if (d.codec == NC16_CODEC_BF16_DWZ48) {
      if (!kernels.nc16_dwz48_w2_zskip || !kernels.k1_ksplit_combine) {
        SetDecodeError("v6 DWZ-48 dense w2: kernel not loaded");
        return -1;
      }
      if (d.n_out != 3072u) {
        SetDecodeError("v6 DWZ-48 dense w2: n_out must be 3072 (kernel partial layout)");
        return -1;
      }
      // K=1 fast path (normal decode) requires y in the decode workspace:
      // DispatchK1Combine hardwires ws_buf bindings. verify-K calls (any
      // k_cur, x/y in vk_ws_buf) take the per-token loop below, which runs
      // the same kernel with the same k_split and combine order, so each
      // token is bit-identical to a solo K=1 step on that token.
      const bool k1_fast_path = (n_tokens == 1u && y_buf == ws_buf);
      if (!k1_fast_path && !vk_ws_buf) {
        SetDecodeError("v6 DWZ-48 dense w2: y buffer must be the decode workspace");
        return -1;
      }
      const uint32_t ks = Dwz48Ks();
      const uint32_t gx = (ks + 3u) / 4u;
      const uint64_t p_len = static_cast<uint64_t>(gx) * 3072ULL * 4ULL;
      if (ws.k1_ks_partial.len < p_len) {
        SetDecodeError("v6 DWZ-48 dense w2: k1_ks_partial workspace too small");
        return -1;
      }
      const uint64_t k = static_cast<uint64_t>(d.k_in);
      const uint64_t col_off_len = k * 4ULL;
      const uint64_t base_col_off =
          d.s0_off + nc16_align_up(col_off_len, NC16_STREAM_ALIGN) +
          nc16_align_up(k * 2ULL, NC16_STREAM_ALIGN);
      const uint64_t sc[3] = {k, d.s1_len / 4ULL, ks};
      if (k1_fast_path) {
        void* const bufs[7] = {x_buf, dense_buf, dense_buf, dense_buf,
                               dense_buf, dense_buf, ws_buf};
        const uint64_t offs[7] = {x_off,          lut_off,     d.s0_off,
                                  base_col_off,   d.s1_off,    d.s2_off,
                                  ws.k1_ks_partial.off};
        const uint64_t lens[7] = {x_len,       4096ULL,    col_off_len,
                                  k,           d.s1_len,   d.s2_len,
                                  p_len};
        if (Dispatch(kernels.nc16_dwz48_w2_zskip, gx, 1, 1, sc, 3, bufs, offs,
                     lens, 7, 1) != 0)
          return -1;
        const nc16_buf_slice_t empty_wl{0, 0};
        const nc16_buf_slice_t y_slice{y_off, y_len};
        return DispatchK1Combine(3072u, gx, combine_mode, ws.k1_ks_partial,
                                  ws.upd, (wl && wl->len > 0) ? *wl : empty_wl,
                                  (rl && rl->len > 0) ? *rl : empty_wl, y_slice,
                                  barrier_after);
      }
      // verify-K path (any k_cur with x/y in vk_ws_buf, including k_cur==1):
      // per-token loop reusing the SAME kernel,
      // the SAME k_split (Dwz48Ks) and the SAME 4-split-LDS-reduction combine
      // order as K=1, so every token's y is bit-identical to a solo K=1 step
      // on that token. partials reuse ws.k1_ks_partial across tokens, ordered
      // by the barrier after each dispatch. x/y are token-major [K, dim].
      const uint64_t x_tok = k * 4ULL;
      const uint64_t y_tok = 3072ULL * 4ULL;
      if (x_len < static_cast<uint64_t>(n_tokens) * x_tok ||
          y_len < static_cast<uint64_t>(n_tokens) * y_tok) {
        SetDecodeError("v6 DWZ-48 dense w2: verify x/y slices too small");
        return -1;
      }
      // wl/rl fallback mirrors DispatchK1Combine exactly (kvalues_mxfp4 on
      // param_f32_buf) so the combine binding is byte-identical to K=1.
      const nc16_buf_slice_t safe_wl = (wl && wl->len > 0) ? *wl : kvalues_mxfp4;
      const nc16_buf_slice_t safe_rl = (rl && rl->len > 0) ? *rl : kvalues_mxfp4;
      const uint64_t c_sc[4] = {3072ULL, static_cast<uint64_t>(gx),
                                I32ToU64(combine_mode), F32ToU64(clamp_relu2)};
      for (uint32_t t = 0; t < n_tokens; ++t) {
        void* const z_bufs[7] = {x_buf, dense_buf, dense_buf, dense_buf,
                                 dense_buf, dense_buf, ws_buf};
        const uint64_t z_offs[7] = {
            x_off + static_cast<uint64_t>(t) * x_tok, lut_off, d.s0_off,
            base_col_off, d.s1_off, d.s2_off, ws.k1_ks_partial.off};
        const uint64_t z_lens[7] = {x_tok, 4096ULL, col_off_len,
                                    k, d.s1_len, d.s2_len, p_len};
        if (Dispatch(kernels.nc16_dwz48_w2_zskip, gx, 1, 1, sc, 3, z_bufs,
                     z_offs, z_lens, 7, 1) != 0)
          return -1;
        // combine straight into y_buf + t*3072*4; add/streams bind the
        // per-token vk slices (only read for combine_mode >= 2/3).
        void* const c_bufs[6] = {ws_buf,   vk_ws_buf ? vk_ws_buf : ws_buf,
                                 param_f32_buf, param_f32_buf,
                                 vk_ws_buf ? vk_ws_buf : ws_buf, y_buf};
        const uint64_t c_offs[6] = {
            ws.k1_ks_partial.off,
            vk_ws_buf ? vk.upd.off + static_cast<uint64_t>(t) * y_tok
                      : ws.upd.off,
            safe_wl.off,
            safe_rl.off,
            vk_ws_buf ? vk.streams.off + static_cast<uint64_t>(t) * 3ULL * y_tok
                      : ws.streams.off,
            y_off + static_cast<uint64_t>(t) * y_tok};
        const uint64_t c_lens[6] = {p_len,
                                    vk_ws_buf ? y_tok : ws.upd.len,
                                    safe_wl.len,
                                    safe_rl.len,
                                    vk_ws_buf ? 3ULL * y_tok : ws.streams.len,
                                    y_tok};
        const int bar = (t + 1u == n_tokens) ? barrier_after : 1;
        if (Dispatch(kernels.k1_ksplit_combine, (3072u + 63u) / 64u, 1, 1,
                     c_sc, 4, c_bufs, c_offs, c_lens, 6, bar) != 0)
          return -1;
      }
      return 0;
    }

    SetDecodeError("unsupported dense codec=" + std::to_string(d.codec));
    return -1;
  }

  int DispatchDenseLinear(const nc16_dense_lin_desc_t& d,
                          const nc16_buf_slice_t& x_ws,
                          const nc16_buf_slice_t& y_ws, int32_t add_flag,
                          int barrier_after,
                          const nc16_buf_slice_t* wl = nullptr,
                          const nc16_buf_slice_t* rl = nullptr,
                          int32_t combine_mode = 0) {
    return DispatchDenseLinearEx(d, ws_buf, x_ws.off, x_ws.len, ws_buf,
                                 y_ws.off, y_ws.len, 1u, add_flag,
                                 barrier_after, wl, rl, combine_mode);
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
    void* k = (enable_k1_megakernels && kernels.k1_hc_read_norm)
                  ? kernels.k1_hc_read_norm
                  : kernels.read_streams_rmsnorm;
    return Dispatch(k, 1, 1, 1, sc, 2, bufs, offs, lens, 4, barrier_after);
  }

  // 0-FLOP tap capture (NC16_TAP_CAPTURE=1): bit-exact f32 copy of ws.x_norm
  // into the persistent capture slot for this sublayer. tap_slot: 0..3 for
  // sublayers {5,21,39,57}, 4 for the final readout (72). No-op when capture
  // is disabled or the tap_copy kernel is missing -> zero extra dispatches,
  // bit-identical default behavior. The copy is chained into the same command
  // buffer as the norm dispatch that produced x_norm, so it observes the
  // exact pre-overwrite value in every execution path (normal, prelaunch,
  // warm reusable 1-CB).
  int MaybeCaptureTap(int32_t tap_slot, int barrier_after) {
    if (!tap_capture_enabled || tap_slot < 0 || tap_slot > 4) return 0;
    if (!kernels.tap_copy || gpu_tap_xnorm_off == 0) return 0;
    tap_valid_mask |= (1u << static_cast<uint32_t>(tap_slot));
    const uint64_t sc[1] = {static_cast<uint64_t>(dim)};
    void* const bufs[2] = {ws_buf, k1_aux_buf};
    const uint64_t offs[2] = {
        ws.x_norm.off,
        gpu_tap_xnorm_off + static_cast<uint64_t>(tap_slot) * 3072ULL * 4ULL};
    const uint64_t lens[2] = {ws.x_norm.len, 3072ULL * 4ULL};
    return Dispatch(kernels.tap_copy, (dim + 255u) / 256u, 1, 1, sc, 1, bufs,
                    offs, lens, 2, barrier_after);
  }

  // Maps a block's sub_idx to its tap slot, or -1 when not a tap sublayer.
  static int32_t TapSlotForSubIdx(int32_t sub_idx) {
    switch (sub_idx) {
      case 5: return 0;
      case 21: return 1;
      case 39: return 2;
      case 57: return 3;
      default: return -1;
    }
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

  // `abliterate` is the per-request steer_mode: 0=OFF, 1=FALSE_REFUSAL_ONLY
  // (NCAB v2 decoupled 2-signal gate with harm guard), 2=FULL_SUPPRESS
  // (v2 gate without harm guard). Legacy 0/1 callers are unaffected; legacy
  // v1 vector blocks treat any nonzero value as "enabled".
  int DispatchMaybeAbliterate(const nc16_block_desc_t& b, int32_t abliterate) {
    if (!abliterate || !ablit_buf) {
      return 0;
    }
    if (b.ablit_v2 && kernels.abliterate_v2 && b.ablit_det_slice.len != 0 &&
        b.ablit_basis_slice.len != 0 && b.ablit_anchor_slice.len != 0) {
      // NCAB v2 (CG-NPA-RMD): per-block/per-stream params, decoupled
      // 2-signal cosine gate -> 0-write early exit when closed.
      const uint64_t sc[11] = {
          dim,
          static_cast<uint64_t>(b.ablit_rank),
          I32ToU64(abliterate),
          I32ToU64(b.ablit_norm_preserve_v2 ? 1 : 0),
          F32ToU64(b.ablit_tau_ref),
          F32ToU64(b.ablit_tau_harm),
          F32ToU64(b.ablit_alpha_v2),
          F32ToU64(b.ablit_ramp),
          F32ToU64(b.ablit_read_w[0]),
          F32ToU64(b.ablit_read_w[1]),
          F32ToU64(b.ablit_read_w[2]),
      };
      void* const bufs[4] = {ws_buf, ablit_buf, ablit_buf, ablit_buf};
      const uint64_t offs[4] = {ws.streams.off, b.ablit_det_slice.off,
                                b.ablit_basis_slice.off,
                                b.ablit_anchor_slice.off};
      const uint64_t lens[4] = {ws.streams.len, b.ablit_det_slice.len,
                                b.ablit_basis_slice.len,
                                b.ablit_anchor_slice.len};
      return Dispatch(kernels.abliterate_v2, 1, 1, 1, sc, 11, bufs, offs, lens,
                      4, 1);
    }
    if (b.ablit_rank <= 0 || b.ablit_slice.len == 0) {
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

  int DispatchGdpStepBuffers(const nc16_block_desc_t& b,
                             uint64_t gate_off, uint64_t v_off, uint64_t k_off,
                             uint64_t q_off, uint64_t beta_off,
                             uint64_t decay_off, int barrier_after,
                             bool gated_abort = false) {
    const auto& go = gdp_offs[b.gdp_idx];
    if (gated_abort && enable_k1_megakernels && kernels.k1_gdp_step_fast_gated &&
        k1_aux_ready && gpu_abort_off != 0) {
      void* const bufs[18] = {
          ws_buf,        ws_buf,        ws_buf,        ws_buf,
          ws_buf,        ws_buf,        dense_buf,     dense_buf,
          dense_buf,     gdp_state_buf, gdp_state_buf, gdp_state_buf,
          param_f32_buf, param_f32_buf, dense_buf,     gdp_state_buf,
          ws_buf,        k1_aux_buf};
      const uint64_t offs[18] = {
          gate_off,           v_off,              k_off,
          q_off,              beta_off,           decay_off,
          b.gdp_v_conv1d.off, b.gdp_k_conv1d.off, b.gdp_q_conv1d.off,
          go.cv.off,          go.ck.off,          go.cq.off,
          b.gdp_a_log.off,    b.gdp_dt_bias.off,  b.gdp_o_norm.off,
          go.s.off,           ws.gdp_y.off,       gpu_abort_off};
      const uint64_t lens[18] = {
          ws.gdp_gate.len,    ws.gdp_v.len,       ws.gdp_k.len,
          ws.gdp_q.len,       ws.gdp_beta.len,    ws.gdp_decay.len,
          b.gdp_v_conv1d.len, b.gdp_k_conv1d.len, b.gdp_q_conv1d.len,
          go.cv.len,          go.ck.len,          go.cq.len,
          b.gdp_a_log.len,    b.gdp_dt_bias.len,  b.gdp_o_norm.len,
          go.s.len,           ws.gdp_y.len,       16ULL};
      return Dispatch(kernels.k1_gdp_step_fast_gated, 24, 1, 1, nullptr, 0,
                      bufs, offs, lens, 18, barrier_after);
    }
    void* const bufs[17] = {
        ws_buf,        ws_buf,        ws_buf,        ws_buf,
        ws_buf,        ws_buf,        dense_buf,     dense_buf,
        dense_buf,     gdp_state_buf, gdp_state_buf, gdp_state_buf,
        param_f32_buf, param_f32_buf, dense_buf,     gdp_state_buf,
        ws_buf};
    const uint64_t offs[17] = {
        gate_off,           v_off,              k_off,
        q_off,              beta_off,           decay_off,
        b.gdp_v_conv1d.off, b.gdp_k_conv1d.off, b.gdp_q_conv1d.off,
        go.cv.off,          go.ck.off,          go.cq.off,
        b.gdp_a_log.off,    b.gdp_dt_bias.off,  b.gdp_o_norm.off,
        go.s.off,           ws.gdp_y.off};
    const uint64_t lens[17] = {
        ws.gdp_gate.len,    ws.gdp_v.len,       ws.gdp_k.len,
        ws.gdp_q.len,       ws.gdp_beta.len,    ws.gdp_decay.len,
        b.gdp_v_conv1d.len, b.gdp_k_conv1d.len, b.gdp_q_conv1d.len,
        go.cv.len,          go.ck.len,          go.cq.len,
        b.gdp_a_log.len,    b.gdp_dt_bias.len,  b.gdp_o_norm.len,
        go.s.len,           ws.gdp_y.len};
    void* gk = (enable_k1_megakernels && kernels.k1_gdp_step_fast)
                   ? kernels.k1_gdp_step_fast
                   : kernels.gdp_step;
    return Dispatch(gk, 24, 1, 1, nullptr, 0, bufs, offs, lens, 17,
                    barrier_after);
  }

  int DispatchGdpMixer(const nc16_block_desc_t& b,
                       const nc16_buf_slice_t& x_ws,
                       const nc16_buf_slice_t& upd_ws) {
    if (ProfSyncFlush(nullptr) != 0) return -1;
    const V5KsEntry* ks_dec = (!ProfActive()) ? FindV5Ksplit(b.gdp_w_decay) : nullptr;
    const V5KsEntry* ks_bet = (!ProfActive()) ? FindV5Ksplit(b.gdp_w_beta) : nullptr;
    const V5KsEntry* ks_gat = (!ProfActive()) ? FindV5Ksplit(b.gdp_wo_gate) : nullptr;
    const V5KsEntry* ks_wq  = (!ProfActive()) ? FindV5Ksplit(b.gdp_wq) : nullptr;
    const V5KsEntry* ks_wv  = (!ProfActive()) ? FindV5Ksplit(b.gdp_wv) : nullptr;
    const V5KsEntry* ks_wk  = (!ProfActive()) ? FindV5Ksplit(b.gdp_wk) : nullptr;
    // Dispatch all 6 projections concurrently (narrowest first -> 1008 WGs across 40 CUs!)
    if (ks_dec) {
      if (DispatchV5KsplitStage1(b.gdp_w_decay, *ks_dec, 0u, ws_buf, x_ws.off,
                                 x_ws.len, 0) != 0)
        return -1;
    } else {
      if (DispatchDenseLinear(b.gdp_w_decay, x_ws, ws.gdp_decay, 0, 0) != 0)
        return -1;
      if (ProfSyncFlush(&stg.gdp_w_decay) != 0) return -1;
    }
    if (ks_bet) {
      if (DispatchV5KsplitStage1(b.gdp_w_beta, *ks_bet, 1u, ws_buf, x_ws.off,
                                 x_ws.len, 0) != 0)
        return -1;
    } else {
      if (DispatchDenseLinear(b.gdp_w_beta, x_ws, ws.gdp_beta, 0, 0) != 0)
        return -1;
      if (ProfSyncFlush(&stg.gdp_w_beta) != 0) return -1;
    }
    if (ks_gat) {
      if (DispatchV5KsplitStage1(b.gdp_wo_gate, *ks_gat, 2u, ws_buf, x_ws.off,
                                 x_ws.len, 0) != 0)
        return -1;
    } else {
      if (DispatchDenseLinear(b.gdp_wo_gate, x_ws, ws.gdp_gate, 0, 0) != 0)
        return -1;
      if (ProfSyncFlush(&stg.gdp_wo_gate) != 0) return -1;
    }
    if (ks_wq) {
      if (DispatchV5KsplitStage1(b.gdp_wq, *ks_wq, 3u, ws_buf, x_ws.off,
                                 x_ws.len, 0) != 0)
        return -1;
    } else {
      if (DispatchDenseLinear(b.gdp_wq, x_ws, ws.gdp_q, 0, 0) != 0) return -1;
      if (ProfSyncFlush(&stg.gdp_wq) != 0) return -1;
    }
    if (ks_wv) {
      if (DispatchV5KsplitStage1(b.gdp_wv, *ks_wv, 4u, ws_buf, x_ws.off,
                                 x_ws.len, 0) != 0)
        return -1;
    } else {
      if (DispatchDenseLinear(b.gdp_wv, x_ws, ws.gdp_v, 0, 0) != 0) return -1;
      if (ProfSyncFlush(&stg.gdp_wv) != 0) return -1;
    }
    if (ks_wk) {
      if (DispatchV5KsplitStage1(b.gdp_wk, *ks_wk, 5u, ws_buf, x_ws.off,
                                 x_ws.len, 1) != 0)
        return -1;
    } else {
      if (DispatchDenseLinear(b.gdp_wk, x_ws, ws.gdp_k, 0, 1) != 0) return -1;
      if (ProfSyncFlush(&stg.gdp_wk) != 0) return -1;
    }
    if (ks_dec || ks_bet || ks_gat || ks_wq || ks_wv || ks_wk) {
      const bool any_after_dec = (ks_bet || ks_gat || ks_wq || ks_wv || ks_wk);
      const bool any_after_bet = (ks_gat || ks_wq || ks_wv || ks_wk);
      const bool any_after_gat = (ks_wq || ks_wv || ks_wk);
      const bool any_after_wq  = (ks_wv || ks_wk);
      const bool any_after_wv  = (ks_wk != nullptr);
      if (ks_dec && DispatchV5KsplitStage2(b.gdp_w_decay, *ks_dec, 0u, ws_buf,
                                           ws.gdp_decay.off, ws.gdp_decay.len,
                                           0, any_after_dec ? 0 : 1) != 0)
        return -1;
      if (ks_bet && DispatchV5KsplitStage2(b.gdp_w_beta, *ks_bet, 1u, ws_buf,
                                           ws.gdp_beta.off, ws.gdp_beta.len, 0,
                                           any_after_bet ? 0 : 1) != 0)
        return -1;
      if (ks_gat && DispatchV5KsplitStage2(b.gdp_wo_gate, *ks_gat, 2u, ws_buf,
                                           ws.gdp_gate.off, ws.gdp_gate.len, 0,
                                           any_after_gat ? 0 : 1) != 0)
        return -1;
      if (ks_wq && DispatchV5KsplitStage2(b.gdp_wq, *ks_wq, 3u, ws_buf,
                                          ws.gdp_q.off, ws.gdp_q.len, 0,
                                          any_after_wq ? 0 : 1) != 0)
        return -1;
      if (ks_wv && DispatchV5KsplitStage2(b.gdp_wv, *ks_wv, 4u, ws_buf,
                                          ws.gdp_v.off, ws.gdp_v.len, 0,
                                          any_after_wv ? 0 : 1) != 0)
        return -1;
      if (ks_wk && DispatchV5KsplitStage2(b.gdp_wk, *ks_wk, 5u, ws_buf,
                                          ws.gdp_k.off, ws.gdp_k.len, 0, 1) != 0)
        return -1;
    }

    if (DispatchGdpStepBuffers(b, ws.gdp_gate.off, ws.gdp_v.off, ws.gdp_k.off,
                               ws.gdp_q.off, ws.gdp_beta.off, ws.gdp_decay.off,
                               1) != 0)
      return -1;
    if (ProfSyncFlush(&stg.gdp_step) != 0) return -1;
    if (DispatchDenseLinear(b.gdp_wo, ws.gdp_y, upd_ws, 0, 1) != 0) return -1;
    return ProfSyncFlush(&stg.gdp_wo);
  }

  int DispatchDsaDecodeCore(uint32_t n_ctx, uint64_t q_off, void* kv_buf,
                            uint64_t k_off, uint64_t v_off, int barrier_after) {
    const uint64_t n_ctx_bytes = static_cast<uint64_t>(n_ctx) * 256ULL * 4ULL;
    const uint64_t dec_sc[1] = {static_cast<uint64_t>(n_ctx)};
    if (enable_k1_megakernels && kernels.k1_dsa_decode_coop &&
        ws.k1_dsa_po.len > 0) {
      void* const bufs[7] = {ws_buf, kv_buf, kv_buf, ws_buf,
                             ws_buf, ws_buf, ws_buf};
      const uint64_t offs[7] = {q_off,          k_off,          v_off,
                                ws.k1_dsa_po.off, ws.k1_dsa_ml.off,
                                ws.k1_dsa_done.off, ws.dsa_o.off};
      const uint64_t lens[7] = {ws.dsa_q.len,    n_ctx_bytes,    n_ctx_bytes,
                                ws.k1_dsa_po.len, ws.k1_dsa_ml.len,
                                4ULL,             ws.dsa_o.len};
      return Dispatch(kernels.k1_dsa_decode_coop, 8, 1, 1, dec_sc, 1, bufs,
                      offs, lens, 7, barrier_after);
    }
    void* const dec_bufs[4] = {ws_buf, kv_buf, kv_buf, ws_buf};
    const uint64_t dec_offs[4] = {q_off, k_off, v_off, ws.dsa_o.off};
    const uint64_t dec_lens[4] = {ws.dsa_q.len, n_ctx_bytes, n_ctx_bytes,
                                  ws.dsa_o.len};
    return Dispatch(kernels.dsa_decode, 16, 1, 1, dec_sc, 1, dec_bufs, dec_offs,
                    dec_lens, 4, barrier_after);
  }

  int DispatchDsaDecodeCoreDyn(uint64_t q_off, void* kv_buf, uint64_t k_off,
                               uint64_t v_off, uint64_t layer_bytes,
                               int barrier_after) {
    void* const bufs[8] = {ws_buf, kv_buf, kv_buf, ws_buf,
                           ws_buf, ws_buf, ws_buf, k1_aux_buf};
    const uint64_t offs[8] = {q_off,             k_off,          v_off,
                              ws.k1_dsa_po.off,  ws.k1_dsa_ml.off,
                              ws.k1_dsa_done.off, ws.dsa_o.off,   gpu_abort_off};
    const uint64_t lens[8] = {ws.dsa_q.len,      layer_bytes,    layer_bytes,
                              ws.k1_dsa_po.len,  ws.k1_dsa_ml.len,
                              4ULL,              ws.dsa_o.len,   32ULL};
    return Dispatch(kernels.k1_dsa_decode_coop_dyn, 8, 1, 1, nullptr, 0, bufs,
                    offs, lens, 8, barrier_after);
  }

  // Runs DSA mixer. Fast path (token_pos < dsa_topk) is 100% GPU with 0 waits!
  int DispatchDsaMixer(const nc16_block_desc_t& b, int32_t token_pos,
                       const nc16_buf_slice_t& x_ws,
                       const nc16_buf_slice_t& upd_ws) {
    if (ProfSyncFlush(nullptr) != 0) return -1;
    const V5KsEntry* ks_wk = (!ProfActive()) ? FindV5Ksplit(b.dsa_wk) : nullptr;
    const V5KsEntry* ks_wv = (!ProfActive()) ? FindV5Ksplit(b.dsa_wv) : nullptr;
    const V5KsEntry* ks_wq = (!ProfActive()) ? FindV5Ksplit(b.dsa_wq) : nullptr;
    if (ks_wk) {
      if (DispatchV5KsplitStage1(b.dsa_wk, *ks_wk, 0u, ws_buf, x_ws.off,
                                 x_ws.len, 0) != 0)
        return -1;
    } else {
      if (DispatchDenseLinear(b.dsa_wk, x_ws, ws.dsa_k, 0, 0) != 0) return -1;
    }
    if (ks_wv) {
      if (DispatchV5KsplitStage1(b.dsa_wv, *ks_wv, 1u, ws_buf, x_ws.off,
                                 x_ws.len, 0) != 0)
        return -1;
    } else {
      if (DispatchDenseLinear(b.dsa_wv, x_ws, ws.dsa_v, 0, 0) != 0) return -1;
    }
    if (ks_wq) {
      if (DispatchV5KsplitStage1(b.dsa_wq, *ks_wq, 2u, ws_buf, x_ws.off,
                                 x_ws.len, 1) != 0)
        return -1;
    } else {
      if (DispatchDenseLinear(b.dsa_wq, x_ws, ws.dsa_q, 0, 1) != 0) return -1;
    }
    if (ks_wk || ks_wv || ks_wq) {
      if (ks_wk) {
        if (DispatchV5KsplitStage2(b.dsa_wk, *ks_wk, 0u, ws_buf, ws.dsa_k.off,
                                   ws.dsa_k.len, 0, (ks_wv || ks_wq) ? 0 : 1) != 0)
          return -1;
      }
      if (ks_wv) {
        if (DispatchV5KsplitStage2(b.dsa_wv, *ks_wv, 1u, ws_buf, ws.dsa_v.off,
                                   ws.dsa_v.len, 0, ks_wq ? 0 : 1) != 0)
          return -1;
      }
      if (ks_wq) {
        if (DispatchV5KsplitStage2(b.dsa_wq, *ks_wq, 2u, ws_buf, ws.dsa_q.off,
                                   ws.dsa_q.len, 0, 1) != 0)
          return -1;
      }
    }
    if (ProfSyncFlush(&stg.dsa_qkv) != 0) return -1;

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

      if (DispatchDsaDecodeCore(n_total, ws.dsa_q.off, dsa_hot_kv_buf, hk_off,
                                hv_off, 1) != 0)
        return -1;
      if (ProfSyncFlush(&stg.dsa_attn) != 0) return -1;

      pending_dsa_kv.push_back({dsa_idx, token_pos, token_pos, 0u});
      if (DispatchDenseLinear(b.dsa_wo, ws.dsa_o, upd_ws, 0, 1) != 0) return -1;
      return ProfSyncFlush(&stg.dsa_wo);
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
    if (DispatchDsaDecodeCore(n_ctx, ws.dsa_q.off, ws_buf, ws.dsa_k_ctx.off,
                              ws.dsa_v_ctx.off, 1) != 0)
      return -1;
    return DispatchDenseLinear(b.dsa_wo, ws.dsa_o, upd_ws, 0, 1);
  }

  inline bool IsV5Slab(const nc16_expert_slab_hdr_t& hdr) const {
    return (hdr.flags & NC16_SLAB_FLAG_W1_V5_QUAD8) != 0;
  }

  inline bool UseCompactMoe(const nc16_expert_slab_hdr_t& hdr) const {
    return !IsV5Slab(hdr) &&
           kernels.tans_mxfp4_w1_act_compact != nullptr &&
           kernels.tans_mxfp4_w2_raw_compact != nullptr &&
           ws.chunk_cnt.len > 0 && ws.chunk_col.len > 0 &&
           ws.chunk_val.len > 0 && (hdr.flags & NC16_SLAB_FLAG_W2_RAW_KM) != 0;
  }

  // ---- v6 HUF_PAIR MoE dispatch (archive_version == NC16_VERSION_V6 only) ----
  // Kernel ABIs: kernels/gpu/nc16_sfc_mxfp4.loom (sfc_mx4_huf_pair_w1 /
  // w2_zskip / w2_rm; all @sfc_mx4_w32 wave32, block (256,1,1), grid.z =
  // n_tokens = 1 in decode). Slab + W2V6 extent layout: packer/pack_v6.py and
  // include/nc16_format.h. Every buffer bind below is PER EXPERT with exact
  // byte bounds (pool-wide desc bases would overflow i32 on multi-GiB pools),
  // so the loom sanitizer can prove zero OOB. exp_desc is the one shared
  // bank: the kernels index it by the GLOBAL expert id loaded from top_ids,
  // so rows are staged at v6_huf_desc + 32*eid. Reference host staging:
  // tests/test_shannon_fast_gpu.py (test_gpu_mxfp4_parity, F3_HUF_PAIR).

  inline bool IsV6Slab(const nc16_expert_slab_hdr_t& hdr) const {
    return archive_version == NC16_VERSION_V6 &&
           (hdr.flags & NC16_SLAB_FLAG_V6_HUF_PAIR_W1) != 0;
  }

  // True when [off, off+len) lies inside [lo, hi) (pool byte offsets).
  static bool V6RangeOk(uint64_t off, uint64_t len, uint64_t lo, uint64_t hi) {
    return off >= lo && off <= hi && len <= hi - off;
  }

  // Physical slot base for one subset dispatch call. hit/miss subsets get
  // disjoint contiguous bases so their compacted staging never clobbers each
  // other; the W2 (and predec e8m0) call for the same subset reuses the base
  // the first call assigned (item-id identity). Reset per MoE layer in
  // RunMoeBodyAndChainTail. Returns UINT32_MAX on capacity overflow.
  uint32_t V6SlotBase(const SlotDispatchInfo* subset, uint32_t count) {
    if (count == 0) return 0;
    if (count == v6_last_count) {
      bool same = true;
      for (uint32_t i = 0; i < count; ++i) {
        if (subset[i].item_id != v6_last_items[i]) { same = false; break; }
      }
      if (same) return v6_last_base;
    }
    if (count > kV6MoeMaxSubset || v6_next_slot + count > kV6MoeMaxSubset) {
      SetDecodeError("v6 moe subset exceeds physical slot capacity");
      return UINT32_MAX;
    }
    const uint32_t base = v6_next_slot;
    v6_next_slot += count;
    v6_last_base = base;
    v6_last_count = count;
    for (uint32_t i = 0; i < count; ++i) v6_last_items[i] = subset[i].item_id;
    return base;
  }

  // Validates a v6 split slab and reads its 64 B W2V6 extent header.
  // Returns the w2 extent base (pool byte offset) or UINT64_MAX on error.
  uint64_t V6W2ExtentBase(const SlotDispatchInfo& si, nc16_v6_w2_hdr_t* out,
                          uint64_t* out_slab_bytes) const {
    const int32_t iid = si.item_id;
    if (iid < 0 || static_cast<size_t>(iid) >= expert_toc.size()) {
      SetDecodeError("v6 moe bad item_id");
      return UINT64_MAX;
    }
    const auto& ed = expert_toc[static_cast<size_t>(iid)];
    if ((si.hdr.flags & NC16_SLAB_FLAG_V6_SPLIT_W1W2) == 0 ||
        (si.hdr.flags & NC16_SLAB_FLAG_V6_W2_PAGED4K) == 0) {
      SetDecodeError("v6 moe slab missing SPLIT_W1W2/W2_PAGED4K flags");
      return UINT64_MAX;
    }
    const uint64_t s_base = SlotBaseOff(si.slab_slot);
    const uint64_t slab_bytes = ed.slab_bytes;
    const uint64_t w1_ext = nc16_align_up(si.hdr.payload_bytes, NC16_PAGE_ALIGN);
    if (w1_ext > slab_bytes || s_base + slab_bytes > slab_pool_bytes) {
      SetDecodeError("v6 moe slab extent outside slab pool");
      return UINT64_MAX;
    }
    const uint64_t w2_base = s_base + w1_ext;
    if (!V6RangeOk(w2_base, kV6MoeW2V6HeaderBytes, s_base, s_base + slab_bytes)) {
      SetDecodeError("v6 w2 extent header outside slab extent");
      return UINT64_MAX;
    }
    std::memcpy(out, slab_pool_host + w2_base, kV6MoeW2V6HeaderBytes);
    if (out->magic != NC16_V6_W2_MAGIC) {
      SetDecodeError("v6 w2 extent magic mismatch");
      return UINT64_MAX;
    }
    if (out->n_alive != si.hdr.n_alive) {
      SetDecodeError("v6 w2 header n_alive mismatch");
      return UINT64_MAX;
    }
    *out_slab_bytes = slab_bytes;
    return w2_base;
  }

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
                              int barrier_after) {
    if (count == 0 || (!do_w1 && !do_w2)) return 0;
    if (!kernels.tans_e8m0_v5_decode) {
      SetDecodeError("missing nc16_tans_e8m0_v5_decode kernel for v6 moe");
      return -1;
    }
    if ((do_w1 && ws.v5_w1_scales.len < (uint64_t)(base + count) * kV6MoeW1ScalesBytes) ||
        (do_w2 && ws.v5_w2_scales.len < (uint64_t)(base + count) * kV6MoeW2ScalesBytes) ||
        ws.v5_sc_desc.len < (184u + count) * 64ULL) {
      SetDecodeError("v6 moe e8m0 workspace slices too small");
      return -1;
    }
    for (uint32_t idx = 0; idx < count; ++idx) {
      const auto& si = subset[idx];
      const uint32_t phys = base + idx;
      const uint64_t s_base = SlotBaseOff(si.slab_slot);
      if (do_w1) {
        const uint16_t tbl = si.hdr.tbl_w1_scale;
        const uint16_t tbl1 = si.hdr.tbl_w1_scale_ctx1;
        if (tbl >= NC16_DECODE_MAX_TABLES || !lut_valid[tbl] ||
            tbl1 >= NC16_DECODE_MAX_TABLES || !lut_valid[tbl1] ||
            lut_offs[tbl1] != lut_offs[tbl] + 1024ULL ||
            lut_offs[tbl] + 2048ULL > dense_buf_bytes) {
          SetDecodeError("invalid v6 w1 e8m0 table triple staging");
          return -1;
        }
        const uint32_t na = si.hdr.n_alive;
        const uint32_t n_grp = (na + 63u) / 64u;
        const uint32_t out_rows = n_grp * 24u;
        const uint64_t w1_ext = nc16_align_up(si.hdr.payload_bytes, NC16_PAGE_ALIGN);
        if (na == 0 || na > 4096u || si.hdr.w1_scales_len < 64u ||
            !V6RangeOk(s_base + si.hdr.w1_scales_off, si.hdr.w1_scales_len,
                       s_base, s_base + w1_ext)) {
          SetDecodeError("v6 w1 scales payload out of w1 extent");
          return -1;
        }
        uint8_t* out_host = ws_host + ws.v5_w1_scales.off +
                            (uint64_t)phys * kV6MoeW1ScalesBytes;
        if ((si.hdr.flags & NC16_SLAB_FLAG_V6_SCALES_TANS) == 0) {
          // Raw scales: payload is sorted [na,24]; expand on CPU to the
          // [n_grp,24,64] kernel layout (mirror of pack_w1_scales_tans:
          // base-pad rows to n_grp*64, then coal[(g*24+b)*64+l] =
          // pad[(g*64+l)*24+b]).
          if (si.hdr.w1_scales_len != (uint64_t)na * 24u) {
            SetDecodeError("v6 raw w1 scales length mismatch");
            return -1;
          }
          const uint8_t* sorted = slab_pool_host + s_base + si.hdr.w1_scales_off;
          const uint8_t pad_val = static_cast<uint8_t>(si.hdr.w1_base_e8m0);
          for (uint32_t g = 0; g < n_grp; ++g) {
            for (uint32_t b = 0; b < 24u; ++b) {
              for (uint32_t l = 0; l < 64u; ++l) {
                const uint32_t row = g * 64u + l;
                out_host[(g * 24u + b) * 64u + l] =
                    row < na ? sorted[row * 24u + b] : pad_val;
              }
            }
          }
          continue;
        }
        const uint64_t init_off = s_base + si.hdr.w1_scales_off;
        const uint64_t sc_u16_len = (si.hdr.w1_scales_len - 64u) / 2u;
        if (sc_u16_len < 256u) {
          SetDecodeError("v6 w1 scales stream too short for e8m0 kernel");
          return -1;
        }
        const uint64_t sc_desc_off = ws.v5_sc_desc.off + (uint64_t)phys * 64ULL;
        int32_t* sd = reinterpret_cast<int32_t*>(ws_host + sc_desc_off);
        sd[0] = static_cast<int32_t>(out_rows);
        sd[1] = sd[2] = sd[3] = 0;
        sd[4] = 24;  // n_blk_reset: order-1 2-ctx (matches pack_w1_scales_tans)
        sd[5] = static_cast<int32_t>(si.hdr.w1_base_e8m0);
        const uint64_t sc[3] = {64ULL, sc_u16_len, static_cast<uint64_t>(out_rows)};
        void* const bufs[5] = {ws_buf, dense_buf, slab_pool_buf, slab_pool_buf, ws_buf};
        const uint64_t offs[5] = {sc_desc_off, lut_offs[tbl], init_off,
                                  init_off + 64ULL,
                                  ws.v5_w1_scales.off +
                                      (uint64_t)phys * kV6MoeW1ScalesBytes};
        const uint64_t lens[5] = {24ULL, 2048ULL, 64ULL,
                                  si.hdr.w1_scales_len - 64ULL,
                                  static_cast<uint64_t>(out_rows) * 64ULL};
        if (Dispatch(kernels.tans_e8m0_v5_decode, 1, 1, 1, sc, 3, bufs, offs,
                     lens, 5, /*barrier_after=*/0) != 0)
          return -1;
      }
      if (do_w2) {
        nc16_v6_w2_hdr_t w2h;
        uint64_t slab_bytes = 0;
        const uint64_t w2_base = V6W2ExtentBase(si, &w2h, &slab_bytes);
        if (w2_base == UINT64_MAX) return -1;
        const uint64_t w2_hi = s_base + slab_bytes;
        const uint16_t tbl = si.hdr.tbl_w2_scale;
        if (tbl >= NC16_DECODE_MAX_TABLES || !lut_valid[tbl] ||
            lut_offs[tbl] + 2048ULL > dense_buf_bytes) {
          SetDecodeError("invalid v6 w2 e8m0 table id");
          return -1;
        }
        if (!V6RangeOk(w2_base + w2h.scales_off, w2h.scales_len, w2_base, w2_hi) ||
            w2h.scales_off < kV6MoeW2V6HeaderBytes || w2h.scales_len < 64u) {
          SetDecodeError("v6 w2 scales payload out of w2 extent");
          return -1;
        }
        uint8_t* out_host = ws_host + ws.v5_w2_scales.off +
                            (uint64_t)phys * kV6MoeW2ScalesBytes;
        if (w2h.scales_codec == 0u) {
          if (w2h.scales_len != kV6MoeW2ScalesBytes) {
            SetDecodeError("v6 raw w2 scales length mismatch");
            return -1;
          }
          std::memcpy(out_host, slab_pool_host + w2_base + w2h.scales_off,
                      kV6MoeW2ScalesBytes);
          continue;
        }
        if (w2h.scales_codec != 1u) {
          SetDecodeError("v6 w2 scales unknown codec");
          return -1;
        }
        const uint64_t init_off = w2_base + w2h.scales_off;
        const uint64_t sc_u16_len = (w2h.scales_len - 64u) / 2u;
        if (sc_u16_len < 256u) {
          SetDecodeError("v6 w2 scales stream too short for e8m0 kernel");
          return -1;
        }
        const uint64_t sc_desc_off =
            ws.v5_sc_desc.off + (160u + phys) * 64ULL;
        int32_t* sd = reinterpret_cast<int32_t*>(ws_host + sc_desc_off);
        sd[0] = 1536;  // out_rows: 768*128 bytes / 64
        sd[1] = sd[2] = sd[3] = 0;
        sd[4] = 0;     // n_blk_reset: order-0
        sd[5] = 255;   // base_e8m0 (matches pack_w2_scales_tans)
        const uint64_t sc[3] = {64ULL, sc_u16_len, 1536ULL};
        void* const bufs[5] = {ws_buf, dense_buf, slab_pool_buf, slab_pool_buf, ws_buf};
        const uint64_t offs[5] = {sc_desc_off, lut_offs[tbl], init_off,
                                  init_off + 64ULL,
                                  ws.v5_w2_scales.off +
                                      (uint64_t)phys * kV6MoeW2ScalesBytes};
        const uint64_t lens[5] = {24ULL, 2048ULL, 64ULL,
                                  w2h.scales_len - 64ULL,
                                  static_cast<uint64_t>(kV6MoeW2ScalesBytes)};
        if (Dispatch(kernels.tans_e8m0_v5_decode, 1, 1, 1, sc, 3, bufs, offs,
                     lens, 5, /*barrier_after=*/0) != 0)
          return -1;
      }
    }
    if (barrier_after) {
      if (nc16_hal_batch_barrier(hal) != 0) {
        SetDecodeError(nc16_hal_last_error());
        return -1;
      }
    }
    return 0;
  }

  // Stages one expert's compacted top_ids/top_w entry and validates the
  // router slot. `phys` is the compacted physical slot (base + subset index),
  // NOT the subset-local index: hit and miss subsets of one layer get disjoint
  // bases, and their dispatches are submitted separately while still in flight,
  // so subset-local staging lets the miss subset overwrite the top_ids rows the
  // hit w1/w2 dispatches read (the host stages the whole CB before submit).
  // Returns the global expert id or UINT32_MAX on error.
  uint32_t V6StageTopEntry(const SlotDispatchInfo& si, uint32_t phys) {
    const int32_t iid = si.item_id;
    if (iid < 0 || static_cast<size_t>(iid) >= expert_toc.size() ||
        si.slot_k < 0 || static_cast<uint32_t>(si.slot_k) >= topk) {
      SetDecodeError("v6 moe bad item_id/slot_k");
      return UINT32_MAX;
    }
    const uint32_t eid = expert_toc[static_cast<size_t>(iid)].expert_idx;
    if (eid >= n_experts) {
      SetDecodeError("v6 moe expert id out of range");
      return UINT32_MAX;
    }
    *reinterpret_cast<int32_t*>(ws_host + ws.v6_top_ids.off + (uint64_t)phys * 4ULL) =
        static_cast<int32_t>(eid);
    *reinterpret_cast<float*>(ws_host + ws.v6_top_w.off + (uint64_t)phys * 4ULL) =
        WsF32(ws.top_w)[si.slot_k];
    return eid;
  }

  int DispatchMoeV6HufPairW1(const SlotDispatchInfo* subset, uint32_t count,
                             uint32_t base, int barrier_after_last) {
    if (count == 0) return 0;
    if (!kernels.sfc_mx4_huf_pair_w1) {
      SetDecodeError("missing sfc_mx4_huf_pair_w1 kernel");
      return -1;
    }
    if (ws.h_lat.len < 768ULL * 4ULL ||
        ws.h_act.len < (uint64_t)(base + count) * kV6MoeHActBytesPerSlot ||
        ws.v6_top_ids.len < (uint64_t)(base + count) * 4ULL ||
        ws.v6_top_w.len < (uint64_t)(base + count) * 4ULL ||
        ws.v6_huf_desc.len < (uint64_t)n_experts * 32ULL ||
        ws.v5_w1_scales.len < (uint64_t)(base + count) * kV6MoeW1ScalesBytes) {
      SetDecodeError("v6 moe w1 workspace slices too small");
      return -1;
    }
    // The w1 kernel stores only alive rows (row < n_alive, scattered through
    // orig_col when desc flags bit0 is set); w2_zskip later reads ALL 4096
    // h_in columns and tests hv != 0 (AND col_len != 0), so stale bytes must
    // never look alive. Zero only this subset's own compacted slots
    // [base, base+count): hit and miss subsets get disjoint bases, and the
    // previous layer's dispatches are complete before the host stages here
    // (RunMoeBodyAndChainTail runs only after WaitSignal(pending_sig)).
    std::memset(ws_host + ws.h_act.off + (uint64_t)base * kV6MoeHActBytesPerSlot,
                0, (uint64_t)count * kV6MoeHActBytesPerSlot);

    uint16_t tbl0 = 0;
    for (uint32_t idx = 0; idx < count; ++idx) {
      const auto& si = subset[idx];
      const uint32_t phys = base + idx;
      const uint32_t eid = V6StageTopEntry(si, phys);
      if (eid == UINT32_MAX) return -1;
      const uint16_t tbl = si.hdr.tbl_w1_nib;
      if (tbl >= NC16_DECODE_MAX_TABLES || !lut_valid[tbl] ||
          lut_offs[tbl] + 4096ULL > dense_buf_bytes) {
        SetDecodeError("invalid v6 tbl_w1_nib");
        return -1;
      }
      if (idx == 0) tbl0 = tbl;
      else if (tbl != tbl0) {
        SetDecodeError("v6 moe w1 subset mixes huf tables");
        return -1;
      }
      const uint64_t s_base = SlotBaseOff(si.slab_slot);
      const uint64_t w1_ext = nc16_align_up(si.hdr.payload_bytes, NC16_PAGE_ALIGN);
      const uint64_t w1_hi = s_base + w1_ext;
      const uint32_t na = si.hdr.n_alive;
      const uint32_t n_grp = (na + 63u) / 64u;
      if (na == 0 || na > 4096u || w1_ext > slab_pool_bytes ||
          s_base + w1_ext > slab_pool_bytes ||
          !V6RangeOk(s_base + si.hdr.w1_orig_col_off, (uint64_t)na * 2ULL, s_base, w1_hi) ||
          !V6RangeOk(s_base + si.hdr.w1_grp_base_off, (uint64_t)n_grp * 4ULL, s_base, w1_hi) ||
          !V6RangeOk(s_base + si.hdr.w1_stream_off, si.hdr.w1_stream_len, s_base, w1_hi) ||
          (si.hdr.w1_stream_off & 1u) || (si.hdr.w1_grp_base_off & 3u) ||
          (si.hdr.w1_orig_col_off & 1u) || si.hdr.w1_stream_len < 512u) {
        SetDecodeError("v6 moe w1 slab arrays out of w1 extent");
        return -1;
      }
      // CPU validation of kernel index.assume contracts on immutable slab
      // data (orig_col destinations < 4096, grp_base stream offsets within
      // the expert stream). Cheap per expert; catches corrupt slabs loudly
      // instead of wedging the GPU queue.
      const uint16_t* oc = reinterpret_cast<const uint16_t*>(slab_pool_host +
          s_base + si.hdr.w1_orig_col_off);
      for (uint32_t r = 0; r < na; ++r) {
        if (oc[r] >= 4096u) {
          SetDecodeError("v6 moe w1 orig_col value out of range");
          return -1;
        }
      }
      const uint32_t* gb = reinterpret_cast<const uint32_t*>(slab_pool_host +
          s_base + si.hdr.w1_grp_base_off);
      const uint32_t stream_u16 = si.hdr.w1_stream_len / 2u;
      for (uint32_t g = 0; g < n_grp; ++g) {
        if (gb[g] >= stream_u16) {
          SetDecodeError("v6 moe w1 grp_base offset outside stream");
          return -1;
        }
      }
      // exp_desc row indexed by GLOBAL expert id (kernel contract).
      int32_t* dp = reinterpret_cast<int32_t*>(ws_host + ws.v6_huf_desc.off +
                                               (uint64_t)eid * 32ULL);
      dp[0] = static_cast<int32_t>(na);
      dp[1] = 0;  // meta_base: per-expert orig_col bind -> i16 element 0
      dp[2] = 0;  // gb_base: per-expert grp_base bind -> i32 element 0
      dp[3] = 0;  // sb_i: per-expert stream bind -> u16 element 0
      dp[4] = static_cast<int32_t>(si.hdr.w1_base_e8m0);
      dp[5] = 0;  // sc_base: per-expert scales bind -> 1536-B group 0
      dp[6] = (si.hdr.w1_orig_col_off != 0) ? 1 : 0;  // bit0: scatter via orig_col
      dp[7] = 0;

      const uint32_t out_rows = n_grp * 24u;
      const uint64_t sc[4] = {static_cast<uint64_t>(n_experts),
                              static_cast<uint64_t>(na),   // meta_rows_arg
                              static_cast<uint64_t>(n_grp),  // total_grps_arg
                              static_cast<uint64_t>(stream_u16)};
      void* const bufs[9] = {ws_buf, ws_buf, ws_buf, dense_buf, slab_pool_buf,
                             slab_pool_buf, slab_pool_buf, ws_buf, ws_buf};
      const uint64_t offs[9] = {
          ws.h_lat.off,
          ws.v6_top_ids.off + (uint64_t)phys * 4ULL,
          ws.v6_huf_desc.off,
          lut_offs[tbl],
          s_base + si.hdr.w1_orig_col_off,
          s_base + si.hdr.w1_grp_base_off,
          s_base + si.hdr.w1_stream_off,
          ws.v5_w1_scales.off + (uint64_t)phys * kV6MoeW1ScalesBytes,
          ws.h_act.off + (uint64_t)phys * kV6MoeHActBytesPerSlot};
      const uint64_t lens[9] = {
          768ULL * 4ULL,
          4ULL,
          (uint64_t)n_experts * 32ULL,
          4096ULL,
          (uint64_t)na * 2ULL,
          (uint64_t)n_grp * 4ULL,
          si.hdr.w1_stream_len,
          static_cast<uint64_t>(out_rows) * 64ULL,
          kV6MoeHActBytesPerSlot};
      const int bar = (idx + 1 == count) ? barrier_after_last : 0;
      if (Dispatch(kernels.sfc_mx4_huf_pair_w1, kV6MoeW1GridX, 1, 1, sc, 4,
                   bufs, offs, lens, 9, bar) != 0)
        return -1;
    }
    return 0;
  }

  // CPU reference transpose of one expert's raw w2 scales [768][128] i8 into
  // the zskip kernel's transposed layout T[sb*768 + row] = raw[row*128 + sb]
  // (matches test_shannon_fast_gpu.py w2_sc_t and the kernel address formula
  // 768*scb_base + 768*sb + orig_row). production now runs the gpu kernel
  // nc16_v6_transpose_w2_scales instead (zero mid-token syncs); this stays as
  // the bit-exact cpu reference mirrored by tests/test_v6_file_parity.py.
  [[maybe_unused]] static void V6TransposeW2Scales(uint8_t* dst, const uint8_t* raw) {
    for (uint32_t row = 0; row < 768u; ++row) {
      for (uint32_t sb = 0; sb < 128u; ++sb) {
        dst[sb * 768u + row] = raw[row * 128u + sb];
      }
    }
  }

  int DispatchMoeV6HufPairW2(const SlotDispatchInfo* subset, uint32_t count,
                             uint32_t base, int barrier_after_last,
                             bool scales_already_decoded) {
    if (count == 0) return 0;
    const bool want_z = (subset[0].hdr.flags & NC16_SLAB_FLAG_V6_HUF_PAIR_W2Z) != 0;
    const bool want_rm = (subset[0].hdr.flags & NC16_SLAB_FLAG_V6_HUF_PAIR_W2RM) != 0;
    if (want_z == want_rm) {
      SetDecodeError("v6 moe w2 mode flags ambiguous");
      return -1;
    }
    for (uint32_t i = 1; i < count; ++i) {
      const bool z = (subset[i].hdr.flags & NC16_SLAB_FLAG_V6_HUF_PAIR_W2Z) != 0;
      const bool rm = (subset[i].hdr.flags & NC16_SLAB_FLAG_V6_HUF_PAIR_W2RM) != 0;
      if (z != want_z || rm != want_rm) {
        SetDecodeError("v6 moe w2 subset mixes zskip/rm modes");
        return -1;
      }
    }
    if (want_z && !kernels.sfc_mx4_huf_pair_w2_zskip) {
      SetDecodeError("missing sfc_mx4_huf_pair_w2_zskip kernel");
      return -1;
    }
    if (want_rm && !kernels.sfc_mx4_huf_pair_w2_rm) {
      SetDecodeError("missing sfc_mx4_huf_pair_w2_rm kernel");
      return -1;
    }
    if (ws.h_act.len < (uint64_t)(base + count) * kV6MoeHActBytesPerSlot ||
        ws.v6_top_ids.len < (uint64_t)(base + count) * 4ULL ||
        ws.v6_top_w.len < (uint64_t)(base + count) * 4ULL ||
        ws.v6_huf_desc_w2.len < (uint64_t)n_experts * 32ULL ||
        ws.v5_w2_scales.len < (uint64_t)(base + count) * kV6MoeW2ScalesBytes ||
        ws.slot_out.len < (uint64_t)(base + count) * kV6MoeMaxKSplit *
                              kV6MoeSlotOutBytesPerSlot ||
        (want_z && ws.v6_w2_xpose.len <
                       (uint64_t)(base + count) * kV6MoeW2ScalesBytes) ||
        (want_rm && ws.v6_alive_idx.len <
                        (uint64_t)(base + count) * kV6MoeAliveStrideBytes)) {
      SetDecodeError("v6 moe w2 workspace slices too small");
      return -1;
    }
    if (!scales_already_decoded) {
      if (DispatchMoeV6E8m0Scales(subset, count, base, /*do_w1=*/false,
                                  /*do_w2=*/true, /*barrier_after=*/0) != 0)
        return -1;
    }
    if (want_z) {
      // The zskip kernel reads TRANSPOSED scales T[sb*768 + row] =
      // raw[row*128 + sb]. nc16_v6_transpose_w2_scales does the whole subset
      // in ONE dispatch inside the current command buffer (grid
      // (kV6MoeXposeGridX, count, 1)): zero host syncs, zero cpu transpose,
      // so v6 MoE stays 100% single-CB (was: submit_and_wait + 96 KiB cpu
      // transpose per expert + batch_begin per moe layer per token). The
      // cb-internal barrier before it orders it after the e8m0 w2 decode and
      // the w1 dispatches (producers); barrier_after=1 orders the zskip
      // dispatches (consumers) after it. V6TransposeW2Scales stays only as
      // the cpu reference mirrored by tests/test_v6_file_parity.py.
      if (!kernels.nc16_v6_transpose_w2_scales) {
        SetDecodeError("missing nc16_v6_transpose_w2_scales kernel");
        return -1;
      }
      if (nc16_hal_batch_barrier(hal) != 0) {
        SetDecodeError(nc16_hal_last_error());
        return -1;
      }
      const uint64_t sc[1] = {static_cast<uint64_t>(count)};
      void* const bufs[2] = {ws_buf, ws_buf};
      const uint64_t offs[2] = {
          ws.v5_w2_scales.off + (uint64_t)base * kV6MoeW2ScalesBytes,
          ws.v6_w2_xpose.off + (uint64_t)base * kV6MoeW2ScalesBytes};
      const uint64_t lens[2] = {
          static_cast<uint64_t>(count) * kV6MoeW2ScalesBytes,
          static_cast<uint64_t>(count) * kV6MoeW2ScalesBytes};
      if (Dispatch(kernels.nc16_v6_transpose_w2_scales, kV6MoeXposeGridX, count, 1,
                   sc, 1, bufs, offs, lens, 2, /*barrier_after=*/1) != 0)
        return -1;
    }

    uint16_t tbl0 = 0;
    uint32_t max_k = 1;
    for (uint32_t idx = 0; idx < count; ++idx) {
      const auto& si = subset[idx];
      const uint32_t phys = base + idx;
      const uint32_t eid = V6StageTopEntry(si, phys);
      if (eid == UINT32_MAX) return -1;
      const uint16_t tbl = si.hdr.tbl_w2_nib;
      if (tbl >= NC16_DECODE_MAX_TABLES || !lut_valid[tbl] ||
          lut_offs[tbl] + 4096ULL > dense_buf_bytes) {
        SetDecodeError("invalid v6 tbl_w2_nib");
        return -1;
      }
      if (idx == 0) tbl0 = tbl;
      else if (tbl != tbl0) {
        SetDecodeError("v6 moe w2 subset mixes huf tables");
        return -1;
      }
      nc16_v6_w2_hdr_t w2h;
      uint64_t slab_bytes = 0;
      const uint64_t w2_base = V6W2ExtentBase(si, &w2h, &slab_bytes);
      if (w2_base == UINT64_MAX) return -1;
      const uint64_t s_base = SlotBaseOff(si.slab_slot);
      const uint64_t w2_hi = s_base + slab_bytes;
      const uint32_t na = si.hdr.n_alive;
      if (na == 0 || na > 4096u || w2h.n_alive != na ||
          w2h.stream_u16 != w2h.stream_len / 2u || w2h.stream_u16 < 256u ||
          (w2h.stream_off & (NC16_PAGE_ALIGN - 1u)) != 0 ||
          !V6RangeOk(w2_base + w2h.stream_off, w2h.stream_len, w2_base, w2_hi)) {
        SetDecodeError("v6 moe w2 stream header invalid");
        return -1;
      }
      // w2 rows live in the SECOND bank: the whole token command buffer is
      // host-staged before submit, so sharing the w1 rows would clobber the w1
      // desc (base_e8m0 + the scatter flag) before the w1 kernel reads it.
      int32_t* dp = reinterpret_cast<int32_t*>(ws_host + ws.v6_huf_desc_w2.off +
                                               (uint64_t)eid * 32ULL);
      const int bar = (idx + 1 == count) ? barrier_after_last : 0;

      if (want_z) {
        if (w2h.col_dir_len != 4352u ||
            !V6RangeOk(w2_base + w2h.col_dir_off, w2h.col_dir_len, w2_base, w2_hi)) {
          SetDecodeError("v6 zskip col_dir out of w2 extent");
          return -1;
        }
        const uint32_t* g64 = reinterpret_cast<const uint32_t*>(slab_pool_host +
            w2_base + w2h.col_dir_off);
        for (uint32_t g = 0; g < 64u; ++g) {
          if (g64[g] >= w2h.stream_u16) {
            SetDecodeError("v6 zskip grp64 offset outside stream");
            return -1;
          }
        }
        dp[0] = static_cast<int32_t>(na);
        dp[1] = 0;  // cl_base: per-expert col_len bind -> byte 0
        dp[2] = 0;
        dp[3] = 0;
        dp[4] = 0;  // g64_base: per-expert grp64 bind -> i32 element 0
        dp[5] = 0;  // st_i: per-expert stream bind -> u16 element 0
        dp[6] = 0;  // scb_base: per-expert xpose bind -> 768-B block 0
        dp[7] = static_cast<int32_t>(w2h.base_e8m0);
        const uint64_t sc[5] = {static_cast<uint64_t>(n_experts),
                                0ULL,  // total_sc_blk_arg (unused by kernel)
                                64ULL,   // total_grp64_arg
                                4096ULL,  // total_col_len_arg (i8 = bytes)
                                static_cast<uint64_t>(w2h.stream_u16)};
        void* const bufs[10] = {ws_buf, ws_buf, ws_buf, ws_buf, dense_buf,
                                ws_buf, slab_pool_buf, slab_pool_buf,
                                slab_pool_buf, ws_buf};
        const uint64_t offs[10] = {
            ws.h_act.off + (uint64_t)phys * kV6MoeHActBytesPerSlot,
            ws.v6_top_ids.off + (uint64_t)phys * 4ULL,
            ws.v6_top_w.off + (uint64_t)phys * 4ULL,
            ws.v6_huf_desc_w2.off,
            lut_offs[tbl],
            ws.v6_w2_xpose.off + (uint64_t)phys * kV6MoeW2ScalesBytes,
            w2_base + w2h.col_dir_off,
            w2_base + w2h.col_dir_off + 256ULL,
            w2_base + w2h.stream_off,
            ws.slot_out.off + (uint64_t)phys * 4ULL * kV6MoeSlotOutBytesPerSlot};
        const uint64_t lens[10] = {
            kV6MoeHActBytesPerSlot,
            4ULL,
            4ULL,
            (uint64_t)n_experts * 32ULL,
            4096ULL,
            static_cast<uint64_t>(kV6MoeW2ScalesBytes),
            256ULL,
            4096ULL,
            w2h.stream_len,
            4ULL * kV6MoeSlotOutBytesPerSlot};
        if (Dispatch(kernels.sfc_mx4_huf_pair_w2_zskip, kV6MoeW2ZGridX, 1, 1,
                     sc, 5, bufs, offs, lens, 10, bar) != 0)
          return -1;
        continue;
      }

      // ---- w2_rm ----
      if (w2h.col_dir_len % kV6MoeRmMetaBytesPerKs != 0u) {
        SetDecodeError("v6 rm col_dir_len not a multiple of 1584");
        return -1;
      }
      const uint32_t ksplit = w2h.col_dir_len / kV6MoeRmMetaBytesPerKs;
      if (ksplit == 0u || ksplit > kV6MoeMaxKSplit ||
          (ksplit & (ksplit - 1u)) != 0u) {
        SetDecodeError("v6 rm ksplit not a power of two in 1..16");
        return -1;
      }
      if (idx == 0) max_k = ksplit;
      else if (ksplit != max_k) {
        SetDecodeError("v6 moe rm subset mixes ksplit values");
        return -1;
      }
      if (!V6RangeOk(w2_base + w2h.col_dir_off, w2h.col_dir_len, w2_base, w2_hi)) {
        SetDecodeError("v6 rm col_dir out of w2 extent");
        return -1;
      }
      // orig_row[ksplit*768] u16 must be a permutation of 0..767 per ks
      // (the kernel stores slot_out[., sk, orig_row] with no zero-init;
      // duplicates would leave stale floats for the combine).
      const uint16_t* orow = reinterpret_cast<const uint16_t*>(slab_pool_host +
          w2_base + w2h.col_dir_off);
      for (uint32_t ks = 0; ks < ksplit; ++ks) {
        uint8_t seen[768] = {};
        for (uint32_t r = 0; r < 768u; ++r) {
          const uint16_t v = orow[ks * 768u + r];
          if (v >= 768u || seen[v]) {
            SetDecodeError("v6 rm orig_row not a permutation of 0..767");
            return -1;
          }
          seen[v] = 1u;
        }
      }
      const uint32_t* gb2 = reinterpret_cast<const uint32_t*>(slab_pool_host +
          w2_base + w2h.col_dir_off + (uint64_t)ksplit * 768u * 2u);
      for (uint32_t g = 0; g < ksplit * 12u; ++g) {
        if (gb2[g] >= w2h.stream_u16) {
          SetDecodeError("v6 rm grp_base offset outside stream");
          return -1;
        }
      }
      // alive column indices from the slab header bitmap (u16, values < 4096
      // by construction) into the per-slot padded staging stride.
      uint16_t* aidx = reinterpret_cast<uint16_t*>(ws_host +
          ws.v6_alive_idx.off + (uint64_t)phys * kV6MoeAliveStrideBytes);
      ExtractAliveColsFromBitmap(si.hdr.alive_bitmap, aidx, na);
      dp[0] = static_cast<int32_t>(na);
      dp[1] = 0;  // row_base: per-expert orig_row bind -> i16 element 0
      dp[2] = 0;  // gb_base: per-expert grp_base bind -> i32 element 0
      dp[3] = 0;  // st_i: per-expert stream bind -> u16 element 0
      dp[4] = static_cast<int32_t>(w2h.base_e8m0);
      dp[5] = 0;  // sc_base: per-expert raw scales bind -> 128-B row 0
      dp[6] = 0;  // aidx_base: per-expert alive_idx bind -> u16 element 0
      dp[7] = 0;
      const uint32_t total_alive = na + 16u;  // covers the main-loop over-read
      const uint64_t sc[7] = {static_cast<uint64_t>(n_experts),
                              static_cast<uint64_t>(ksplit),
                              static_cast<uint64_t>(ksplit) * 768ULL,  // meta_rows
                              static_cast<uint64_t>(ksplit) * 12ULL,   // total_grps
                              static_cast<uint64_t>(w2h.stream_u16),
                              0ULL,  // total_sc_rows_arg (unused by kernel)
                              static_cast<uint64_t>(total_alive)};
      void* const bufs[11] = {ws_buf, ws_buf, ws_buf, ws_buf, dense_buf,
                              slab_pool_buf, slab_pool_buf, slab_pool_buf,
                              ws_buf, ws_buf, ws_buf};
      const uint64_t offs[11] = {
          ws.h_act.off + (uint64_t)phys * kV6MoeHActBytesPerSlot,
          ws.v6_top_ids.off + (uint64_t)phys * 4ULL,
          ws.v6_top_w.off + (uint64_t)phys * 4ULL,
          ws.v6_huf_desc_w2.off,
          lut_offs[tbl],
          w2_base + w2h.col_dir_off,
          w2_base + w2h.col_dir_off + (uint64_t)ksplit * 768ULL * 2ULL,
          w2_base + w2h.stream_off,
          ws.v5_w2_scales.off + (uint64_t)phys * kV6MoeW2ScalesBytes,
          ws.v6_alive_idx.off + (uint64_t)phys * kV6MoeAliveStrideBytes,
          ws.slot_out.off + (uint64_t)phys * ksplit * kV6MoeSlotOutBytesPerSlot};
      const uint64_t lens[11] = {
          kV6MoeHActBytesPerSlot,
          4ULL,
          4ULL,
          (uint64_t)n_experts * 32ULL,
          4096ULL,
          (uint64_t)ksplit * 768ULL * 2ULL,
          (uint64_t)ksplit * 12ULL * 4ULL,
          w2h.stream_len,
          static_cast<uint64_t>(kV6MoeW2ScalesBytes),
          (uint64_t)total_alive * 2ULL,
          (uint64_t)ksplit * kV6MoeSlotOutBytesPerSlot};
      if (Dispatch(kernels.sfc_mx4_huf_pair_w2_rm, kV6MoeW2RmGridX, ksplit, 1,
                   sc, 7, bufs, offs, lens, 11, bar) != 0)
        return -1;
    }
    // Combine slot count for RecordMoeMergeAndWrite: every physical slot
    // used this layer is written by these dispatches (compacted bases are
    // contiguous from 0), so the deterministic combine can sum [0, n_comb).
    cur_moe_is_v6 = true;
    cur_moe_combine_slots =
        (want_z ? 4u : max_k) * v6_next_slot;
    return 0;
  }

  // Decodes v5 E8M0 w1 and/or w2 scales concurrently (ZERO dep on w1 output!).)
  // Uses 1-dispatch batched kernel when all experts in `subset` share the same
  // E8M0 LUT (100% true in v5 layers -> cuts 560 1-WG dispatches/tok to 56!).
  // `desc_bank`: 0 for hit_slots, 16 for miss_slots (strictly disjoint slots!).
  int DispatchMoeV5E8m0Scales(const SlotDispatchInfo* subset, uint32_t count,
                              bool do_w1, bool do_w2, int barrier_after,
                              uint32_t desc_bank = 0u) {
    if (count == 0 || (!do_w1 && !do_w2)) return 0;
    // v6 HUF_PAIR slabs route to the v6 e8m0 decode (merged-LUT staging);
    // gated on archive_version first because v6 flag bits overlap legacy ones.
    if (archive_version == NC16_VERSION_V6 && IsV6Slab(subset[0].hdr)) {
      for (uint32_t i = 1; i < count; ++i) {
        if (!IsV6Slab(subset[i].hdr)) {
          SetDecodeError("v6 moe e8m0 subset mixes slab versions");
          return -1;
        }
      }
      const uint32_t base = V6SlotBase(subset, count);
      if (base == UINT32_MAX) return -1;
      return DispatchMoeV6E8m0Scales(subset, count, base, do_w1, do_w2,
                                     barrier_after);
    }
    bool any_v5 = false;
    if (do_w1) {
      if (ProfSyncFlush(nullptr) != 0) return -1;
      bool can_batch = (kernels.tans_e8m0_v5_decode_batch != nullptr);
      uint16_t tbl0 = 0;
      for (uint32_t idx = 0; idx < count; ++idx) {
        if (!IsV5Slab(subset[idx].hdr)) {
          can_batch = false;
          break;
        }
        if (idx == 0) {
          tbl0 = subset[idx].hdr.tbl_w1_scale;
        } else if (subset[idx].hdr.tbl_w1_scale != tbl0) {
          can_batch = false;
          break;
        }
      }
      if (can_batch) {
        if (tbl0 >= NC16_DECODE_MAX_TABLES || !lut_valid[tbl0]) {
          SetDecodeError("invalid v5 tbl_w1_scale");
          return -1;
        }
        any_v5 = true;
        const uint64_t desc_base_off =
            ws.v5_sc_desc.off + static_cast<uint64_t>(desc_bank) * 64ULL;
        for (uint32_t idx = 0; idx < count; ++idx) {
          const auto& si = subset[idx];
          const uint32_t n_grp = (si.hdr.n_alive + 63u) / 64u;
          const uint32_t out_rows = n_grp * 24u;
          const uint64_t s_base = SlotBaseOff(si.slab_slot);
          const uint64_t init_off = s_base + si.hdr.w1_scales_off;
          const uint64_t st_off = init_off + 64ULL;
          int32_t* sd = reinterpret_cast<int32_t*>(
              ws_host + desc_base_off + static_cast<uint64_t>(idx) * 64ULL);
          sd[0] = static_cast<int32_t>(out_rows);
          sd[1] = static_cast<int32_t>(static_cast<uint32_t>(init_off & 0xFFFFFFFFULL));
          sd[2] = static_cast<int32_t>(static_cast<uint32_t>(init_off >> 32));
          sd[3] = static_cast<int32_t>(static_cast<uint32_t>(st_off & 0xFFFFFFFFULL));
          sd[4] = static_cast<int32_t>(static_cast<uint32_t>(st_off >> 32));
          sd[5] = static_cast<int32_t>((si.hdr.w1_scales_len - 64u) / 2u);
          sd[6] = static_cast<int32_t>(static_cast<uint32_t>(si.slot_k) * 64u * 24u);
          sd[7] = 24;
          sd[8] = static_cast<int32_t>(si.hdr.w1_base_e8m0);
        }
        const uint64_t total_rows = static_cast<uint64_t>(topk) * 64ULL * 24ULL;
        const uint64_t sc[1] = {total_rows};
        void* const bufs[4] = {ws_buf, dense_buf, slab_pool_buf, ws_buf};
        const uint64_t offs[4] = {desc_base_off, lut_offs[tbl0], 0ULL,
                                  ws.v5_w1_scales.off};
        const uint64_t lens[4] = {static_cast<uint64_t>(count) * 64ULL, 2048ULL,
                                  slab_pool_bytes, total_rows * 64ULL};
        if (Dispatch(kernels.tans_e8m0_v5_decode_batch, count, 1, 1, sc, 1,
                     bufs, offs, lens, 4, /*barrier_after=*/0) != 0)
          return -1;
      } else {
        for (uint32_t idx = 0; idx < count; ++idx) {
          const auto& si = subset[idx];
          if (!IsV5Slab(si.hdr)) continue;
          any_v5 = true;
          if (!kernels.tans_e8m0_v5_decode || !kernels.tans_mxfp4_v5_w1) {
            SetDecodeError("missing v5 MXFP4 w1/e8m0 kernels");
            return -1;
          }
          const uint16_t tbl_sc = si.hdr.tbl_w1_scale;
          if (tbl_sc >= NC16_DECODE_MAX_TABLES || !lut_valid[tbl_sc]) {
            SetDecodeError("invalid v5 tbl_w1_scale");
            return -1;
          }
          const uint32_t n_grp = (si.hdr.n_alive + 63u) / 64u;
          const uint32_t out_rows = n_grp * 24u;
          const uint64_t s_base = SlotBaseOff(si.slab_slot);
          const uint64_t sc_desc_off =
              ws.v5_sc_desc.off + static_cast<uint64_t>(si.slot_k) * 64ULL;
          int32_t* sd = reinterpret_cast<int32_t*>(ws_host + sc_desc_off);
          sd[0] = static_cast<int32_t>(out_rows);
          sd[1] = 0;
          sd[2] = 0;
          sd[3] = 0;
          sd[4] = 24;
          sd[5] = static_cast<int32_t>(si.hdr.w1_base_e8m0);

          const uint64_t sc_u16_len = (si.hdr.w1_scales_len - 64u) / 2u;
          const uint64_t sc[3] = {64ULL, sc_u16_len,
                                  static_cast<uint64_t>(out_rows)};
          const uint64_t w1_sc_slot_off =
              ws.v5_w1_scales.off +
              static_cast<uint64_t>(si.slot_k) * 64ULL * 24ULL * 64ULL;
          void* const bufs[5] = {ws_buf, dense_buf, slab_pool_buf, slab_pool_buf,
                                 ws_buf};
          const uint64_t offs[5] = {sc_desc_off, lut_offs[tbl_sc],
                                    s_base + si.hdr.w1_scales_off,
                                    s_base + si.hdr.w1_scales_off + 64ULL,
                                    w1_sc_slot_off};
          const uint64_t lens[5] = {24ULL, 2048ULL, 64ULL,
                                    si.hdr.w1_scales_len - 64ULL,
                                    static_cast<uint64_t>(out_rows) * 64ULL};
          if (Dispatch(kernels.tans_e8m0_v5_decode, 1, 1, 1, sc, 3, bufs, offs,
                       lens, 5, /*barrier_after=*/0) != 0)
            return -1;
        }
      }
      if (any_v5 && ProfActive()) {
        if (ProfSyncFlush(&stg.moe_e8m0_w1) != 0) return -1;
      }
    }
    if (do_w2) {
      if (ProfActive() && ProfSyncFlush(nullptr) != 0) return -1;
      bool any_v5_w2 = false;
      bool can_batch = (kernels.tans_e8m0_v5_decode_batch != nullptr);
      uint16_t tbl0 = 0;
      for (uint32_t idx = 0; idx < count; ++idx) {
        if (!IsV5Slab(subset[idx].hdr)) {
          can_batch = false;
          break;
        }
        if (idx == 0) {
          tbl0 = subset[idx].hdr.tbl_w2_scale;
        } else if (subset[idx].hdr.tbl_w2_scale != tbl0) {
          can_batch = false;
          break;
        }
      }
      if (can_batch) {
        if (tbl0 >= NC16_DECODE_MAX_TABLES || !lut_valid[tbl0]) {
          SetDecodeError("invalid v5 tbl_w2_scale");
          return -1;
        }
        any_v5 = true;
        any_v5_w2 = true;
        const uint64_t desc_base_off =
            ws.v5_sc_desc.off + static_cast<uint64_t>(160u + desc_bank) * 64ULL;
        for (uint32_t idx = 0; idx < count; ++idx) {
          const auto& si = subset[idx];
          const uint64_t s_base = SlotBaseOff(si.slab_slot);
          const uint64_t init_off = s_base + si.hdr.w2_scales_off;
          const uint64_t st_off = init_off + 64ULL;
          int32_t* sd = reinterpret_cast<int32_t*>(
              ws_host + desc_base_off + static_cast<uint64_t>(idx) * 64ULL);
          sd[0] = 1536;
          sd[1] = static_cast<int32_t>(static_cast<uint32_t>(init_off & 0xFFFFFFFFULL));
          sd[2] = static_cast<int32_t>(static_cast<uint32_t>(init_off >> 32));
          sd[3] = static_cast<int32_t>(static_cast<uint32_t>(st_off & 0xFFFFFFFFULL));
          sd[4] = static_cast<int32_t>(static_cast<uint32_t>(st_off >> 32));
          sd[5] = static_cast<int32_t>((si.hdr.w2_scales_len - 64u) / 2u);
          sd[6] = static_cast<int32_t>(static_cast<uint32_t>(si.slot_k) * 1536u);
          sd[7] = 0;
          sd[8] = 255;
        }
        const uint64_t total_rows = static_cast<uint64_t>(topk) * 1536ULL;
        const uint64_t sc[1] = {total_rows};
        void* const bufs[4] = {ws_buf, dense_buf, slab_pool_buf, ws_buf};
        const uint64_t offs[4] = {desc_base_off, lut_offs[tbl0], 0ULL,
                                  ws.v5_w2_scales.off};
        const uint64_t lens[4] = {static_cast<uint64_t>(count) * 64ULL, 2048ULL,
                                  slab_pool_bytes, total_rows * 64ULL};
        if (Dispatch(kernels.tans_e8m0_v5_decode_batch, count, 1, 1, sc, 1,
                     bufs, offs, lens, 4, /*barrier_after=*/0) != 0)
          return -1;
      } else {
        for (uint32_t idx = 0; idx < count; ++idx) {
          const auto& si = subset[idx];
          if (!IsV5Slab(si.hdr)) continue;
          any_v5 = true;
          any_v5_w2 = true;
          const uint16_t tbl_sc = si.hdr.tbl_w2_scale;
          if (tbl_sc >= NC16_DECODE_MAX_TABLES || !lut_valid[tbl_sc]) {
            SetDecodeError("invalid v5 tbl_w2_scale");
            return -1;
          }
          const uint64_t s_base = SlotBaseOff(si.slab_slot);
          const uint64_t sc_desc_off =
              ws.v5_sc_desc.off + static_cast<uint64_t>(160u + si.slot_k) * 64ULL;
          int32_t* sd = reinterpret_cast<int32_t*>(ws_host + sc_desc_off);
          sd[0] = 1536;
          sd[1] = 0;
          sd[2] = 0;
          sd[3] = 0;
          sd[4] = 0;
          sd[5] = 255;

          const uint64_t sc_u16_len = (si.hdr.w2_scales_len - 64u) / 2u;
          const uint64_t sc[3] = {64ULL, sc_u16_len, 1536ULL};
          const uint64_t w2_sc_slot_off =
              ws.v5_w2_scales.off +
              static_cast<uint64_t>(si.slot_k) * 768ULL * 128ULL;
          void* const bufs[5] = {ws_buf, dense_buf, slab_pool_buf, slab_pool_buf,
                                 ws_buf};
          const uint64_t offs[5] = {sc_desc_off, lut_offs[tbl_sc],
                                    s_base + si.hdr.w2_scales_off,
                                    s_base + si.hdr.w2_scales_off + 64ULL,
                                    w2_sc_slot_off};
          const uint64_t lens[5] = {24ULL, 2048ULL, 64ULL,
                                    si.hdr.w2_scales_len - 64ULL,
                                    768ULL * 128ULL};
          if (Dispatch(kernels.tans_e8m0_v5_decode, 1, 1, 1, sc, 3, bufs, offs,
                       lens, 5, /*barrier_after=*/0) != 0)
            return -1;
        }
      }
      if (any_v5_w2 && ProfActive()) {
        if (ProfSyncFlush(&stg.moe_e8m0_w2) != 0) return -1;
      }
    }
    if (any_v5 && barrier_after && !ProfActive()) {
      if (nc16_hal_batch_barrier(hal) != 0) {
        SetDecodeError(nc16_hal_last_error());
        return -1;
      }
    }
    return 0;
  }

  // Writes w1_desc (64B-strided per slot_k -> 0 false sharing!).
  // Dispatches 1-dispatch batched v5 w1 OR legacy v5/v3 w1_act for `subset`.
  // When `scales_already_decoded` is true, caller already decoded v5 w1 (+w2) scales!
  int DispatchMoeExpertsW1(const SlotDispatchInfo* subset, uint32_t count,
                           int barrier_after_last,
                           bool scales_already_decoded = false,
                           uint32_t desc_bank = 0u) {
    if (count == 0) return 0;
    // v6 HUF_PAIR slabs route to the v6 w1 dispatch (v5/v3 untouched: the
    // gate is false for them because IsV6Slab requires version 6).
    if (archive_version == NC16_VERSION_V6 && IsV6Slab(subset[0].hdr)) {
      for (uint32_t i = 1; i < count; ++i) {
        if (!IsV6Slab(subset[i].hdr)) {
          SetDecodeError("v6 moe w1 subset mixes slab versions");
          return -1;
        }
      }
      const uint32_t base = V6SlotBase(subset, count);
      if (base == UINT32_MAX) return -1;
      if (!scales_already_decoded) {
        if (DispatchMoeV6E8m0Scales(subset, count, base, /*do_w1=*/true,
                                    /*do_w2=*/false, /*barrier_after=*/1) != 0)
          return -1;
      }
      return DispatchMoeV6HufPairW1(subset, count, base, barrier_after_last);
    }
    const uint64_t desc_stride = (ws.w1_desc.len >= 10ULL * 64ULL) ? 64ULL : 32ULL;

    if (!scales_already_decoded) {
      if (DispatchMoeV5E8m0Scales(subset, count, /*do_w1=*/true, /*do_w2=*/false,
                                  /*barrier_after=*/1, desc_bank) != 0)
        return -1;
    }

    // Fast 1-dispatch batched path for homogeneous v5 experts (all 10 share tbl_w1_nib!)
    bool can_batch_v5 = (kernels.tans_mxfp4_v5_w1_batch != nullptr);
    uint16_t tbl0 = 0;
    for (uint32_t idx = 0; idx < count; ++idx) {
      if (!IsV5Slab(subset[idx].hdr)) {
        can_batch_v5 = false;
        break;
      }
      if (idx == 0) {
        tbl0 = subset[idx].hdr.tbl_w1_nib;
      } else if (subset[idx].hdr.tbl_w1_nib != tbl0) {
        can_batch_v5 = false;
        break;
      }
    }
    if (can_batch_v5) {
      if (tbl0 >= NC16_DECODE_MAX_TABLES || !lut_valid[tbl0]) {
        SetDecodeError("invalid expert tbl_w1_nib");
        return -1;
      }
      const uint64_t desc_base_off =
          ws.v5_sc_desc.off + static_cast<uint64_t>(32u + desc_bank) * 64ULL;
      for (uint32_t idx = 0; idx < count; ++idx) {
        const auto& si = subset[idx];
        const uint32_t na = si.hdr.n_alive;
        const uint32_t n_grp = (na + 63u) / 64u;
        const uint64_t s_base = SlotBaseOff(si.slab_slot);
        if (ProfActive()) {
          std::memset(ws_host + ws.h_act.off +
                          static_cast<uint64_t>(si.slot_k) * 4096ULL * 4ULL,
                      0, 4096ULL * 4ULL);
        }
        const uint64_t meta_off = s_base + si.hdr.w1_meta_off;
        const uint64_t oc_off = s_base + si.hdr.w1_orig_col_off;
        const uint64_t gb_off = s_base + si.hdr.w1_grp_base_off;
        const uint64_t st_off = s_base + si.hdr.w1_stream_off;
        int32_t* dp = reinterpret_cast<int32_t*>(
            ws_host + desc_base_off + static_cast<uint64_t>(idx) * 64ULL);
        dp[0] = static_cast<int32_t>(na);
        dp[1] = static_cast<int32_t>(n_grp);
        dp[2] = si.slot_k;
        dp[3] = static_cast<int32_t>(si.hdr.w1_base_e8m0);
        dp[4] = static_cast<int32_t>(si.hdr.flags & NC16_SLAB_FLAG_W1_SCATTER);
        dp[5] = static_cast<int32_t>(si.hdr.w1_stream_len / 2u);
        dp[6] = static_cast<int32_t>(static_cast<uint32_t>(meta_off & 0xFFFFFFFFULL));
        dp[7] = static_cast<int32_t>(static_cast<uint32_t>(meta_off >> 32));
        dp[8] = static_cast<int32_t>(static_cast<uint32_t>(oc_off & 0xFFFFFFFFULL));
        dp[9] = static_cast<int32_t>(static_cast<uint32_t>(oc_off >> 32));
        dp[10] = static_cast<int32_t>(static_cast<uint32_t>(gb_off & 0xFFFFFFFFULL));
        dp[11] = static_cast<int32_t>(static_cast<uint32_t>(gb_off >> 32));
        dp[12] = static_cast<int32_t>(static_cast<uint32_t>(st_off & 0xFFFFFFFFULL));
        dp[13] = static_cast<int32_t>(static_cast<uint32_t>(st_off >> 32));
        dp[14] = si.slot_k * 64;
        dp[15] = 0;
      }
      const uint64_t total_sc_grps = static_cast<uint64_t>(topk) * 64ULL;
      const uint64_t sc[2] = {static_cast<uint64_t>(topk), total_sc_grps};
      void* const bufs[6] = {ws_buf,        ws_buf, dense_buf,
                             slab_pool_buf, ws_buf, ws_buf};
      const uint64_t offs[6] = {ws.h_lat.off,        desc_base_off,
                                lut_offs[tbl0],      0ULL,
                                ws.v5_w1_scales.off, ws.h_act.off};
      const uint64_t lens[6] = {ws.h_lat.len,
                                static_cast<uint64_t>(count) * 64ULL,
                                4096ULL,
                                slab_pool_bytes,
                                total_sc_grps * 24ULL * 64ULL,
                                static_cast<uint64_t>(topk) * 4096ULL * 4ULL};
      if (Dispatch(kernels.tans_mxfp4_v5_w1_batch, 32, count, 1, sc, 2, bufs,
                   offs, lens, 6, barrier_after_last) != 0)
        return -1;
      if (ProfSyncFlush(&stg.moe_w1) != 0) return -1;
      if (ProfActive()) {
        for (uint32_t idx = 0; idx < count; ++idx) {
          const auto& si = subset[idx];
          const float* hp =
              WsF32(ws.h_act) + static_cast<size_t>(si.slot_k) * 4096u;
          for (uint32_t c = 0; c < 4096u; ++c) {
            if (hp[c] != 0.0f) stg.h_act_nz++;
          }
          stg.h_act_tot += 4096u;
        }
      }
      return 0;
    }

    for (uint32_t idx = 0; idx < count; ++idx) {
      const auto& si = subset[idx];
      const uint64_t s_base = SlotBaseOff(si.slab_slot);
      const uint32_t na = si.hdr.n_alive;
      const uint16_t tbl = si.hdr.tbl_w1_nib;
      if (tbl >= NC16_DECODE_MAX_TABLES || !lut_valid[tbl]) {
        SetDecodeError("invalid expert tbl_w1_nib");
        return -1;
      }
      const uint64_t desc_off = ws.w1_desc.off + static_cast<uint64_t>(si.slot_k) * desc_stride;
      int32_t* dptr = reinterpret_cast<int32_t*>(ws_host + desc_off);
      const int bar = (idx + 1 == count) ? barrier_after_last : 0;

      if (IsV5Slab(si.hdr)) {
        const uint32_t n_grp = (na + 63u) / 64u;
        // Zero CPU h_act memset NOT needed on v5: w1 writes every alive col,
        // w2_zskip skips dead cols via col_len > 0, and w2_rm iterates alive_idx!
        // Only zero when profiling h_act sparsity so dead slots don't skew stats.
        if (ProfActive()) {
          std::memset(ws_host + ws.h_act.off +
                          static_cast<uint64_t>(si.slot_k) * 4096ULL * 4ULL,
                      0, 4096ULL * 4ULL);
        }
        dptr[0] = static_cast<int32_t>(na);
        dptr[1] = 0;
        dptr[2] = 0;
        dptr[3] = 0;
        dptr[4] = static_cast<int32_t>(si.hdr.w1_base_e8m0);
        dptr[5] = 0;
        dptr[6] = static_cast<int32_t>(si.hdr.flags & NC16_SLAB_FLAG_W1_SCATTER);
        dptr[7] = 0;

        const uint64_t sc[4] = {1ULL, static_cast<uint64_t>(na),
                                static_cast<uint64_t>(n_grp),
                                static_cast<uint64_t>(si.hdr.w1_stream_len / 2u)};
        const uint64_t w1_sc_slot_off =
            ws.v5_w1_scales.off + static_cast<uint64_t>(si.slot_k) * 64ULL * 24ULL * 64ULL;
        void* const bufs[10] = {ws_buf,        param_f32_buf, ws_buf,
                                dense_buf,     slab_pool_buf, slab_pool_buf,
                                slab_pool_buf, slab_pool_buf, ws_buf,
                                ws_buf};
        const uint64_t offs[10] = {
            ws.h_lat.off,
            slot_id_zero.off,
            desc_off,
            lut_offs[tbl],
            s_base + si.hdr.w1_meta_off,
            s_base + si.hdr.w1_orig_col_off,
            s_base + si.hdr.w1_grp_base_off,
            s_base + si.hdr.w1_stream_off,
            w1_sc_slot_off,
            ws.h_act.off + static_cast<uint64_t>(si.slot_k) * 4096ULL * 4ULL};
        const uint64_t lens[10] = {ws.h_lat.len,
                                   slot_id_zero.len,
                                   32ULL,
                                   4096ULL,
                                   static_cast<uint64_t>(na) * 4ULL,
                                   static_cast<uint64_t>(na) * 2ULL,
                                   static_cast<uint64_t>(n_grp) * 4ULL,
                                   si.hdr.w1_stream_len,
                                   static_cast<uint64_t>(n_grp) * 24ULL * 64ULL,
                                   4096ULL * 4ULL};
        if (Dispatch(kernels.tans_mxfp4_v5_w1, 32, 1, 1, sc, 4, bufs, offs,
                     lens, 10, bar) != 0)
          return -1;
        continue;
      }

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
    if (ProfSyncFlush(&stg.moe_w1) != 0) return -1;
    if (ProfActive()) {
      for (uint32_t idx = 0; idx < count; ++idx) {
        const auto& si = subset[idx];
        const float* hp = WsF32(ws.h_act) + static_cast<size_t>(si.slot_k) * 4096u;
        for (uint32_t c = 0; c < 4096u; ++c) {
          if (hp[c] != 0.0f) stg.h_act_nz++;
        }
        stg.h_act_tot += 4096u;
      }
    }
    return 0;
  }

  int DispatchMoeExpertsW2(const SlotDispatchInfo* subset, uint32_t count,
                           int barrier_after_last,
                           bool scales_already_decoded = false,
                           uint32_t desc_bank = 0u) {
    if (count == 0) return 0;
    // v6 HUF_PAIR slabs route to the v6 w2 dispatch (zskip or rm).
    if (archive_version == NC16_VERSION_V6 && IsV6Slab(subset[0].hdr)) {
      for (uint32_t i = 1; i < count; ++i) {
        if (!IsV6Slab(subset[i].hdr)) {
          SetDecodeError("v6 moe w2 subset mixes slab versions");
          return -1;
        }
      }
      const uint32_t base = V6SlotBase(subset, count);
      if (base == UINT32_MAX) return -1;
      return DispatchMoeV6HufPairW2(subset, count, base, barrier_after_last,
                                    scales_already_decoded);
    }
    const uint64_t desc_stride = (ws.w2_desc.len >= 10ULL * 64ULL) ? 64ULL : 32ULL;

    if (!scales_already_decoded) {
      if (DispatchMoeV5E8m0Scales(subset, count, /*do_w1=*/false, /*do_w2=*/true,
                                  /*barrier_after=*/1, desc_bank) != 0)
        return -1;
    }

    // Fast 1-dispatch batched path for homogeneous v5 w2_zskip_1l experts!
    bool can_batch_v5 = (kernels.tans_mxfp4_v5_w2_zskip_batch != nullptr);
    uint16_t tbl0 = 0;
    for (uint32_t idx = 0; idx < count; ++idx) {
      if ((subset[idx].hdr.flags & NC16_SLAB_FLAG_W2_V5_ZSKIP_1L) == 0) {
        can_batch_v5 = false;
        break;
      }
      if (idx == 0) {
        tbl0 = subset[idx].hdr.tbl_w2_nib;
      } else if (subset[idx].hdr.tbl_w2_nib != tbl0) {
        can_batch_v5 = false;
        break;
      }
    }
    if (can_batch_v5) {
      if (tbl0 >= NC16_DECODE_MAX_TABLES || !lut_valid[tbl0]) {
        SetDecodeError("invalid v5 w2_zskip table");
        return -1;
      }
      cur_moe_is_v5 = true;
      cur_moe_combine_slots = topk * 16u;
      const uint64_t desc_base_off =
          ws.v5_sc_desc.off + static_cast<uint64_t>(64u + desc_bank) * 64ULL;
      for (uint32_t idx = 0; idx < count; ++idx) {
        const auto& si = subset[idx];
        const uint64_t s_base = SlotBaseOff(si.slab_slot);
        const uint64_t g64_off = s_base + si.hdr.w2_col_off_off;
        const uint64_t cl_off = g64_off + 256ULL;
        const uint64_t st_off = s_base + si.hdr.w2_stream_off;
        int32_t* dp = reinterpret_cast<int32_t*>(
            ws_host + desc_base_off + static_cast<uint64_t>(idx) * 64ULL);
        dp[0] = si.slot_k;
        dp[1] = static_cast<int32_t>(si.hdr.w2_base_e8m0);
        dp[2] = static_cast<int32_t>(si.hdr.w2_stream_len / 2u);
        dp[3] = si.slot_k * 768;
        dp[4] = static_cast<int32_t>(static_cast<uint32_t>(g64_off & 0xFFFFFFFFULL));
        dp[5] = static_cast<int32_t>(static_cast<uint32_t>(g64_off >> 32));
        dp[6] = static_cast<int32_t>(static_cast<uint32_t>(cl_off & 0xFFFFFFFFULL));
        dp[7] = static_cast<int32_t>(static_cast<uint32_t>(cl_off >> 32));
        dp[8] = static_cast<int32_t>(static_cast<uint32_t>(st_off & 0xFFFFFFFFULL));
        dp[9] = static_cast<int32_t>(static_cast<uint32_t>(st_off >> 32));
      }
      const uint64_t total_sc_rows = static_cast<uint64_t>(topk) * 768ULL;
      const uint64_t sc[2] = {static_cast<uint64_t>(topk), total_sc_rows};
      void* const bufs[7] = {ws_buf,        ws_buf, ws_buf, dense_buf,
                             ws_buf, slab_pool_buf, ws_buf};
      const uint64_t offs[7] = {ws.h_act.off,        ws.top_w.off,
                                desc_base_off,       lut_offs[tbl0],
                                ws.v5_w2_scales.off, 0ULL,
                                ws.slot_out.off};
      const uint64_t lens[7] = {static_cast<uint64_t>(topk) * 4096ULL * 4ULL,
                                static_cast<uint64_t>(topk) * 4ULL,
                                static_cast<uint64_t>(count) * 64ULL,
                                4096ULL,
                                total_sc_rows * 128ULL,
                                slab_pool_bytes,
                                static_cast<uint64_t>(topk) * 16ULL * 768ULL * 4ULL};
      if (Dispatch(kernels.tans_mxfp4_v5_w2_zskip_batch, 8, count, 1, sc, 2,
                   bufs, offs, lens, 7, barrier_after_last) != 0)
        return -1;
      return ProfSyncFlush(&stg.moe_w2);
    }

    for (uint32_t idx = 0; idx < count; ++idx) {
      const auto& si = subset[idx];
      const uint64_t s_base = SlotBaseOff(si.slab_slot);
      const uint64_t desc_off = ws.w2_desc.off + static_cast<uint64_t>(si.slot_k) * desc_stride;
      int32_t* dptr = reinterpret_cast<int32_t*>(ws_host + desc_off);
      const int bar = (idx + 1 == count) ? barrier_after_last : 0;

      if (si.hdr.flags & NC16_SLAB_FLAG_W2_V5_ZSKIP_1L) {
        const uint16_t tbl = si.hdr.tbl_w2_nib;
        if (tbl >= NC16_DECODE_MAX_TABLES || !lut_valid[tbl] ||
            !kernels.tans_mxfp4_v5_w2_zskip) {
          SetDecodeError("invalid v5 w2_zskip table or kernel");
          return -1;
        }
        cur_moe_is_v5 = true;
        cur_moe_combine_slots = topk * 16u;
        dptr[0] = static_cast<int32_t>(si.hdr.n_alive);
        dptr[1] = dptr[2] = dptr[3] = dptr[4] = dptr[5] = dptr[6] = 0;
        dptr[7] = static_cast<int32_t>(si.hdr.w2_base_e8m0);
        const uint64_t w2_sc_slot_off =
            ws.v5_w2_scales.off + static_cast<uint64_t>(si.slot_k) * 768ULL * 128ULL;
        const uint64_t sc[5] = {1ULL, 768ULL, 64ULL, 4096ULL,
                                static_cast<uint64_t>(si.hdr.w2_stream_len / 2u)};
        void* const bufs[10] = {ws_buf,        param_f32_buf, ws_buf,
                                ws_buf,        dense_buf,     ws_buf,
                                slab_pool_buf, slab_pool_buf, slab_pool_buf,
                                ws_buf};
        const uint64_t offs[10] = {
            ws.h_act.off + static_cast<uint64_t>(si.slot_k) * 4096ULL * 4ULL,
            slot_id_zero.off,
            ws.top_w.off + static_cast<uint64_t>(si.slot_k) * 4ULL,
            desc_off,
            lut_offs[tbl],
            w2_sc_slot_off,
            s_base + si.hdr.w2_col_off_off,
            s_base + si.hdr.w2_col_off_off + 256ULL,
            s_base + si.hdr.w2_stream_off,
            ws.slot_out.off +
                static_cast<uint64_t>(si.slot_k) * 16ULL * 768ULL * 4ULL};
        const uint64_t lens[10] = {4096ULL * 4ULL,
                                   slot_id_zero.len,
                                   4ULL,
                                   32ULL,
                                   4096ULL,
                                   768ULL * 128ULL,
                                   256ULL,
                                   4096ULL,
                                   si.hdr.w2_stream_len,
                                   16ULL * 768ULL * 4ULL};
        if (Dispatch(kernels.tans_mxfp4_v5_w2_zskip, 8, 1, 1, sc, 5, bufs, offs,
                     lens, 10, bar) != 0)
          return -1;
        continue;
      }

      if (si.hdr.flags & NC16_SLAB_FLAG_W2_V5_ROWMAJOR) {
        const uint16_t tbl = si.hdr.tbl_w2_nib;
        if (tbl >= NC16_DECODE_MAX_TABLES || !lut_valid[tbl] ||
            !kernels.tans_mxfp4_v5_w2_rm) {
          SetDecodeError("invalid v5 w2_rm table or kernel");
          return -1;
        }
        cur_moe_is_v5 = true;
        cur_moe_combine_slots = topk;
        const uint32_t na = si.hdr.n_alive;
        const uint64_t alive_off =
            ws.v5_alive_idx.off + static_cast<uint64_t>(si.slot_k) * 4096ULL * 2ULL;
        ExtractAliveColsFromBitmap(
            si.hdr.alive_bitmap, reinterpret_cast<uint16_t*>(ws_host + alive_off),
            na);
        dptr[0] = static_cast<int32_t>(na);
        dptr[1] = dptr[2] = dptr[3] = 0;
        dptr[4] = static_cast<int32_t>(si.hdr.w2_base_e8m0);
        dptr[5] = dptr[6] = dptr[7] = 0;
        const uint64_t w2_sc_slot_off =
            ws.v5_w2_scales.off + static_cast<uint64_t>(si.slot_k) * 768ULL * 128ULL;
        const uint64_t sc[6] = {1ULL, 768ULL, 12ULL,
                                static_cast<uint64_t>(si.hdr.w2_stream_len / 2u),
                                768ULL, static_cast<uint64_t>(na)};
        void* const bufs[12] = {ws_buf,        param_f32_buf, ws_buf,
                                ws_buf,        dense_buf,     slab_pool_buf,
                                slab_pool_buf, slab_pool_buf, slab_pool_buf,
                                ws_buf,        ws_buf,        ws_buf};
        const uint64_t offs[12] = {
            ws.h_act.off + static_cast<uint64_t>(si.slot_k) * 4096ULL * 4ULL,
            slot_id_zero.off,
            ws.top_w.off + static_cast<uint64_t>(si.slot_k) * 4ULL,
            desc_off,
            lut_offs[tbl],
            s_base + si.hdr.w2_col_off_off,
            s_base + si.hdr.w2_orig_row_off,
            s_base + si.hdr.w2_grp_base_off,
            s_base + si.hdr.w2_stream_off,
            w2_sc_slot_off,
            alive_off,
            ws.slot_out.off + static_cast<uint64_t>(si.slot_k) * 768ULL * 4ULL};
        const uint64_t lens[12] = {4096ULL * 4ULL,
                                   slot_id_zero.len,
                                   4ULL,
                                   32ULL,
                                   4096ULL,
                                   3072ULL,
                                   1536ULL,
                                   48ULL,
                                   si.hdr.w2_stream_len,
                                   768ULL * 128ULL,
                                   static_cast<uint64_t>(na) * 2ULL,
                                   768ULL * 4ULL};
        if (Dispatch(kernels.tans_mxfp4_v5_w2_rm, 12, 1, 1, sc, 6, bufs, offs,
                     lens, 12, bar) != 0)
          return -1;
        continue;
      }

      cur_moe_is_v5 = false;
      cur_moe_combine_slots = topk * 32u;
      dptr[0] = 4096;
      dptr[1] = dptr[2] = dptr[3] = dptr[4] = dptr[5] = dptr[6] = dptr[7] = 0;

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
        if (tbl >= NC16_DECODE_MAX_TABLES || !lut_valid[tbl]) {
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
    return ProfSyncFlush(&stg.moe_w2);
  }

  int RecordNonMoeBlock(uint32_t b_idx, const nc16_block_desc_t& b,
                        int32_t abliterate, bool gated_abort = false) {
    const bool k1 = UseK1FastPath() && b_idx < k1_blocks.size();
    if (b.ltype == NC16_BLOCK_MLP) {
      if (ProfSyncFlush(nullptr) != 0) return -1;
      if (DispatchReadStreamsRmsNorm(b.ffn_read_logit, b.ffn_norm_w, ws.x_norm,
                                     1) != 0)
        return -1;
      if (ProfSyncFlush(&stg.streams_rw) != 0) return -1;
      if (k1 && !ProfDisableK1() &&
          (k1_blocks[b_idx].mlp_w1_ks.valid ||
           (k1_shk2_ready && k1_blocks[b_idx].w1_shk2.valid &&
            kernels.sfc_bf16_shk2_gemv))) {
        const auto& k1b = k1_blocks[b_idx];
        if (k1_shk2_ready && k1b.w1_shk2.valid && kernels.sfc_bf16_shk2_gemv) {
          if (DispatchK1Shk2(k1b.w1_shk2, ws.x_norm, ws.mlp_a, /*add_flag=3*/ 3,
                             1) != 0)
            return -1;
        } else {
          if (DispatchK1KsplitOnly(b.mlp_w1, k1b.mlp_w1_ks, ws.x_norm,
                                   ws.k1_ks_partial, 1) != 0)
            return -1;
          if (DispatchK1Combine(b.mlp_w1.n_out, k1b.mlp_w1_ks.ks, /*mode=1*/ 1,
                                ws.k1_ks_partial, ws.upd, {}, {}, ws.mlp_a,
                                1) != 0)
            return -1;
        }
        if (ProfSyncFlush(&stg.mlp_w1) != 0) return -1;
        if (k1_zskip_ready && k1b.w2_zskip.valid && kernels.k1_bf16_w2_zskip) {
          if (DispatchK1W2ZskipAndCombine(k1b.w2_zskip, ws.mlp_a, /*mode=2*/ 2,
                                          b.ffn_write_logit, b.ffn_ret_logit,
                                          ws.upd, 1) != 0)
            return -1;
          if (ProfSyncFlush(&stg.mlp_w2) != 0) return -1;
          return DispatchMaybeAbliterate(b, abliterate);
        }
        if (k1b.mlp_w2_ks.valid && b.mlp_w2.s1_len > 0) {
          if (DispatchK1KsplitOnly(b.mlp_w2, k1b.mlp_w2_ks, ws.mlp_a,
                                   ws.k1_ks_partial, 1) != 0)
            return -1;
          if (DispatchK1Combine(b.mlp_w2.n_out, k1b.mlp_w2_ks.ks, /*mode=2*/ 2,
                                ws.k1_ks_partial, ws.upd, b.ffn_write_logit,
                                b.ffn_ret_logit, ws.upd, 1) != 0)
            return -1;
          return DispatchMaybeAbliterate(b, abliterate);
        }
        if (b.mlp_w2.codec == NC16_CODEC_BF16_DWZ48) {
          if (DispatchDenseLinear(b.mlp_w2, ws.mlp_a, ws.upd, 0, 1,
                                  &b.ffn_write_logit, &b.ffn_ret_logit,
                                  /*combine_mode=*/2) != 0)
            return -1;
          return DispatchMaybeAbliterate(b, abliterate);
        }
        if (DispatchDenseLinear(b.mlp_w2, ws.mlp_a, ws.upd, 0, 1) != 0)
          return -1;
        if (DispatchWriteStreams(b.ffn_write_logit, b.ffn_ret_logit, 1) != 0)
          return -1;
        return DispatchMaybeAbliterate(b, abliterate);
      }
      const bool fuse_relu = (b.mlp_w1.codec == NC16_CODEC_BF16_SHIFT_K2 &&
                              kernels.tans_bf16_v5_w64 != nullptr &&
                              fabsf(clamp_relu2 - 16.0f) < 1e-6f);
      if (fuse_relu) {
        if (DispatchDenseLinear(b.mlp_w1, ws.x_norm, ws.mlp_a, 3, 1) != 0)
          return -1;
        if (ProfSyncFlush(&stg.mlp_w1) != 0) return -1;
      } else {
        if (DispatchDenseLinear(b.mlp_w1, ws.x_norm, ws.mlp_z, 0, 1) != 0)
          return -1;
        if (ProfSyncFlush(&stg.mlp_w1) != 0) return -1;
        const uint32_t gx = (dense_ffn_dim + 255u) / 256u;
        const uint64_t sc[2] = {dense_ffn_dim, F32ToU64(clamp_relu2)};
        void* const bufs[2] = {ws_buf, ws_buf};
        const uint64_t offs[2] = {ws.mlp_z.off, ws.mlp_a.off};
        const uint64_t lens[2] = {ws.mlp_z.len, ws.mlp_a.len};
        if (Dispatch(kernels.clamped_relu2, gx, 1, 1, sc, 2, bufs, offs, lens,
                     2, 1) != 0)
          return -1;
        if (ProfSyncFlush(&stg.mlp_relu2) != 0) return -1;
      }
      if (ProfActive()) {
        const float* mp = WsF32(ws.mlp_a);
        for (uint32_t c = 0; c < dense_ffn_dim; ++c) {
          if (mp[c] != 0.0f) stg.mlp_a_nz++;
        }
        stg.mlp_a_tot += dense_ffn_dim;
      }
      if (b.mlp_w2.codec == NC16_CODEC_BF16_DWZ48) {
        if (DispatchDenseLinear(b.mlp_w2, ws.mlp_a, ws.upd, 0, 1,
                                &b.ffn_write_logit, &b.ffn_ret_logit,
                                /*combine_mode=*/2) != 0)
          return -1;
        if (ProfSyncFlush(&stg.mlp_w2) != 0) return -1;
        return DispatchMaybeAbliterate(b, abliterate);
      }
      if (DispatchDenseLinear(b.mlp_w2, ws.mlp_a, ws.upd, 0, 1) != 0)
        return -1;
      if (ProfSyncFlush(&stg.mlp_w2) != 0) return -1;
      if (DispatchWriteStreams(b.ffn_write_logit, b.ffn_ret_logit, 1) != 0)
        return -1;
      if (ProfSyncFlush(&stg.streams_rw) != 0) return -1;
      return DispatchMaybeAbliterate(b, abliterate);
    } else if (b.ltype == NC16_BLOCK_LINEAR_ATTN) {
      if (ProfSyncFlush(nullptr) != 0) return -1;
      if (DispatchReadStreamsRmsNorm(b.attn_read_logit, b.attn_norm_w,
                                     ws.x_norm, 1) != 0)
        return -1;
      if (ProfSyncFlush(&stg.streams_rw) != 0) return -1;
      if (k1 && !ProfDisableK1() &&
          (k1_blocks[b_idx].gdp_multi.valid ||
           (k1_shk2_ready && k1_blocks[b_idx].gdp_shk2.valid &&
            kernels.sfc_bf16_shk2_gemv)) &&
          k1_blocks[b_idx].gdp_wo_ks.valid) {
        const auto& k1b = k1_blocks[b_idx];
        if (k1_shk2_ready && k1b.gdp_shk2.valid && kernels.sfc_bf16_shk2_gemv) {
          if (DispatchK1Shk2(k1b.gdp_shk2, ws.x_norm, ws.k1_gdp_multi_y, 0,
                             1) != 0)
            return -1;
        } else {
          if (DispatchK1Multi(k1b.gdp_multi, ws.x_norm, ws.k1_gdp_multi_y, 1) !=
              0)
            return -1;
        }
        if (ProfSyncFlush(&stg.gdp_wq) != 0) return -1;
        const uint64_t mb = ws.k1_gdp_multi_y.off;
        if (DispatchGdpStepBuffers(b, mb + 0ULL, mb + 6144ULL, mb + 24576ULL,
                                   mb + 61440ULL, mb + 73728ULL, mb + 74240ULL,
                                   1, gated_abort) != 0)
          return -1;
        if (ProfSyncFlush(&stg.gdp_step) != 0) return -1;
        if (DispatchK1KsplitOnly(b.gdp_wo, k1b.gdp_wo_ks, ws.gdp_y,
                                 ws.k1_ks_partial, 1) != 0)
          return -1;
        if (DispatchK1Combine(b.gdp_wo.n_out, k1b.gdp_wo_ks.ks, /*mode=2*/ 2,
                              ws.k1_ks_partial, ws.upd, b.attn_write_logit,
                              b.attn_ret_logit, ws.upd, 1) != 0)
          return -1;
        if (ProfSyncFlush(&stg.gdp_wo) != 0) return -1;
        return DispatchMaybeAbliterate(b, abliterate);
      }
      if (DispatchGdpMixer(b, ws.x_norm, ws.upd) != 0) return -1;
      if (DispatchWriteStreams(b.attn_write_logit, b.attn_ret_logit, 1) != 0)
        return -1;
      if (ProfSyncFlush(&stg.streams_rw) != 0) return -1;
      return DispatchMaybeAbliterate(b, abliterate);
    }
    SetDecodeError("RecordNonMoeBlock called on MoE block");
    return -1;
  }

  int RecordMoeStepA(uint32_t b_idx, const nc16_block_desc_t& b) {
    spec_cand_count = 0;
    if (ProfSyncFlush(nullptr) != 0) return -1;
    // Collect up to spec_lookahead_depth (1..4) upcoming MoE blocks for
    // concurrent real-gate speculative prefetching (0.000 ms when GPU-only!).
    const uint32_t target_depth =
        std::min<uint32_t>(spec_lookahead_depth, kSpecMaxDepth);
    if (!ProfDisableK1() && enable_spec_prefetch && slab_direct_io_safe &&
        consec_zero_miss_layers < 28u && UseK1FastPath() && target_depth > 0 &&
        b_idx < k1_blocks.size() && k1_blocks[b_idx].moe_gate_ks.valid &&
        k1_blocks[b_idx].moe_down_ks.valid && ws.k1_ks_partial2.len > 0 &&
        ws.k1_spec_routed_in.len >=
            static_cast<uint64_t>(target_depth) * 3072ULL * 4ULL &&
        ws.k1_spec_router_logits.len >=
            static_cast<uint64_t>(target_depth) * 512ULL * 4ULL &&
        ws.k1_ks_partial3.len >=
            static_cast<uint64_t>(target_depth) * 16ULL * 512ULL * 4ULL) {
      for (uint32_t nb_i = b_idx + 1u;
           nb_i < blocks.size() && spec_cand_count < target_depth; ++nb_i) {
        if (blocks[nb_i].moe_idx >= 0 && nb_i < k1_blocks.size() &&
            k1_blocks[nb_i].moe_gate_ks.valid &&
            k1_blocks[nb_i].moe_gate_ks.ks <= 16u) {
          spec_cand_b_idx[spec_cand_count++] = static_cast<int32_t>(nb_i);
        }
      }
    }

    if (spec_cand_count > 0) {
      // Overlap cur_b and spec_cand[0..D-1] pre-norms (<=5 WGs on 40 CUs -> 0 extra us!)
      if (DispatchReadStreamsRmsNorm(b.moe_read_logit, b.moe_pre_norm_w,
                                     ws.routed_in, 0) != 0)
        return -1;
      for (uint32_t d = 0; d < spec_cand_count; ++d) {
        const auto& nb = blocks[static_cast<size_t>(spec_cand_b_idx[d])];
        const nc16_buf_slice_t sr_in = {
            ws.k1_spec_routed_in.off + static_cast<uint64_t>(d) * 3072ULL * 4ULL,
            3072ULL * 4ULL};
        if (DispatchReadStreamsRmsNorm(nb.moe_read_logit, nb.moe_pre_norm_w,
                                       sr_in,
                                       (d + 1u == spec_cand_count) ? 1 : 0) != 0)
          return -1;
      }
      if (ProfSyncFlush(&stg.moe_step_a_norm) != 0) return -1;
      const auto& k1b = k1_blocks[b_idx];
      if (DispatchK1KsplitOnly(b.moe_gate, k1b.moe_gate_ks, ws.routed_in,
                               ws.k1_ks_partial, 0) != 0)
        return -1;
      if (DispatchK1KsplitOnly(b.moe_down_proj, k1b.moe_down_ks, ws.routed_in,
                               ws.k1_ks_partial2, 0) != 0)
        return -1;
      for (uint32_t d = 0; d < spec_cand_count; ++d) {
        const uint32_t nbi = static_cast<uint32_t>(spec_cand_b_idx[d]);
        const auto& nb = blocks[nbi];
        const auto& k1n = k1_blocks[nbi];
        const nc16_buf_slice_t sr_in = {
            ws.k1_spec_routed_in.off + static_cast<uint64_t>(d) * 3072ULL * 4ULL,
            3072ULL * 4ULL};
        const nc16_buf_slice_t p3 = {
            ws.k1_ks_partial3.off +
                static_cast<uint64_t>(d) * 16ULL * 512ULL * 4ULL,
            16ULL * 512ULL * 4ULL};
        if (DispatchK1KsplitOnly(nb.moe_gate, k1n.moe_gate_ks, sr_in, p3,
                                 (d + 1u == spec_cand_count) ? 1 : 0) != 0)
          return -1;
      }
      if (DispatchK1Combine(b.moe_gate.n_out, k1b.moe_gate_ks.ks, /*mode=0*/ 0,
                            ws.k1_ks_partial, ws.upd, {}, {}, ws.router_logits,
                            0) != 0)
        return -1;
      if (DispatchK1Combine(b.moe_down_proj.n_out, k1b.moe_down_ks.ks,
                            /*mode=4 bf16_round*/ 4, ws.k1_ks_partial2, ws.upd,
                            {}, {}, ws.h_lat, 0) != 0)
        return -1;
      for (uint32_t d = 0; d < spec_cand_count; ++d) {
        const uint32_t nbi = static_cast<uint32_t>(spec_cand_b_idx[d]);
        const auto& nb = blocks[nbi];
        const auto& k1n = k1_blocks[nbi];
        const nc16_buf_slice_t p3 = {
            ws.k1_ks_partial3.off +
                static_cast<uint64_t>(d) * 16ULL * 512ULL * 4ULL,
            16ULL * 512ULL * 4ULL};
        const nc16_buf_slice_t slg = {
            ws.k1_spec_router_logits.off +
                static_cast<uint64_t>(d) * 512ULL * 4ULL,
            512ULL * 4ULL};
        if (DispatchK1Combine(nb.moe_gate.n_out, k1n.moe_gate_ks.ks,
                              /*mode=0*/ 0, p3, ws.upd, {}, {}, slg,
                              (d + 1u == spec_cand_count) ? 1 : 0) != 0)
          return -1;
      }
      return ProfSyncFlush(&stg.moe_gate);
    }

    if (DispatchReadStreamsRmsNorm(b.moe_read_logit, b.moe_pre_norm_w,
                                   ws.routed_in, 1) != 0)
      return -1;
    if (ProfSyncFlush(&stg.moe_step_a_norm) != 0) return -1;
    if (!ProfDisableK1() && UseK1FastPath() && b_idx < k1_blocks.size() &&
        k1_blocks[b_idx].moe_gate_ks.valid &&
        k1_blocks[b_idx].moe_down_ks.valid && ws.k1_ks_partial2.len > 0) {
      const auto& k1b = k1_blocks[b_idx];
      if (DispatchK1KsplitOnly(b.moe_gate, k1b.moe_gate_ks, ws.routed_in,
                               ws.k1_ks_partial, 0) != 0)
        return -1;
      if (DispatchK1KsplitOnly(b.moe_down_proj, k1b.moe_down_ks, ws.routed_in,
                               ws.k1_ks_partial2, 1) != 0)
        return -1;
      if (DispatchK1Combine(b.moe_gate.n_out, k1b.moe_gate_ks.ks, /*mode=0*/ 0,
                            ws.k1_ks_partial, ws.upd, {}, {}, ws.router_logits,
                            0) != 0)
        return -1;
      if (DispatchK1Combine(b.moe_down_proj.n_out, k1b.moe_down_ks.ks,
                            /*mode=4 bf16_round*/ 4, ws.k1_ks_partial2,
                            ws.upd, {}, {}, ws.h_lat, 1) != 0)
        return -1;
      return ProfSyncFlush(&stg.moe_gate);
    }
    const V5KsEntry* ks_g = (!ProfActive()) ? FindV5Ksplit(b.moe_gate) : nullptr;
    const V5KsEntry* ks_d =
        (!ProfActive()) ? FindV5Ksplit(b.moe_down_proj) : nullptr;
    if (ks_g && ks_d) {
      // Launch BOTH K-split stages concurrently across 40 CUs (112 WGs total!)
      if (DispatchV5KsplitStage1(b.moe_gate, *ks_g, 0u, ws_buf,
                                 ws.routed_in.off, ws.routed_in.len, 0) != 0)
        return -1;
      if (DispatchV5KsplitStage1(b.moe_down_proj, *ks_d, 1u, ws_buf,
                                 ws.routed_in.off, ws.routed_in.len, 1) != 0)
        return -1;
      if (DispatchV5KsplitStage2(b.moe_gate, *ks_g, 0u, ws_buf,
                                 ws.router_logits.off, ws.router_logits.len, 0,
                                 0) != 0)
        return -1;
      return DispatchV5KsplitStage2(b.moe_down_proj, *ks_d, 1u, ws_buf,
                                    ws.h_lat.off, ws.h_lat.len, 0, 1);
    }
    if (DispatchDenseLinear(b.moe_gate, ws.routed_in, ws.router_logits, 0, 0) !=
        0)
      return -1;
    if (ProfSyncFlush(&stg.moe_gate) != 0) return -1;
    if (DispatchDenseLinear(b.moe_down_proj, ws.routed_in, ws.h_lat, 0, 1) != 0)
      return -1;
    return ProfSyncFlush(&stg.moe_down);
  }

  int RecordSharedExperts(uint32_t b_idx, const nc16_block_desc_t& b,
                          const SlotDispatchInfo* overlap_hits = nullptr,
                          uint32_t n_overlap_hits = 0,
                          bool skip_w1_launch = false) {
    if (ProfSyncFlush(nullptr) != 0) return -1;
    if (DispatchReadStreamsRmsNorm(b.ffn_read_logit, b.ffn_norm_w, ws.shared_in,
                                   1) != 0)
      return -1;
    if (ProfSyncFlush(&stg.shared_norm) != 0) return -1;
    if (!ProfDisableK1() && UseK1FastPath() && b_idx < k1_blocks.size() &&
        (k1_blocks[b_idx].shared_w1_ks.valid ||
         (k1_shk2_ready && k1_blocks[b_idx].w1_shk2.valid &&
          kernels.sfc_bf16_shk2_gemv))) {
      const auto& k1b = k1_blocks[b_idx];
      // Overlap hit w1_batch (320 WGs) with shared_w1 -> 0 gdp_wo stall!
      if (!skip_w1_launch && n_overlap_hits > 0 && overlap_hits != nullptr) {
        if (DispatchK1MoeW1Batch(overlap_hits, n_overlap_hits, 0ULL,
                                 ProfActive() ? 1 : 0) != 0)
          return -1;
        if (ProfSyncFlush(&stg.moe_w1) != 0) return -1;
      }
      if (k1_shk2_ready && k1b.w1_shk2.valid && kernels.sfc_bf16_shk2_gemv) {
        if (DispatchK1Shk2(k1b.w1_shk2, ws.shared_in, ws.shared_a,
                           /*add_flag=3*/ 3, 1) != 0)
          return -1;
      } else {
        if (DispatchK1KsplitOnly(b.shared_w1, k1b.shared_w1_ks, ws.shared_in,
                                 ws.k1_ks_partial, 1) != 0)
          return -1;
        if (DispatchK1Combine(b.shared_w1.n_out, k1b.shared_w1_ks.ks,
                              /*mode=1 clamped_relu2*/ 1, ws.k1_ks_partial,
                              ws.upd, {}, {}, ws.shared_a, 1) != 0)
          return -1;
      }
      if (ProfSyncFlush(&stg.shared_w1) != 0) return -1;
      // Overlap hit w2_zskip_batch (80 WGs) with shared_w2!
      if (n_overlap_hits > 0 && overlap_hits != nullptr) {
        if (DispatchK1MoeW2Batch(overlap_hits, n_overlap_hits, 0ULL,
                                 ProfActive() ? 1 : 0) != 0)
          return -1;
        if (ProfSyncFlush(&stg.moe_w2) != 0) return -1;
      }
      if (k1_zskip_ready && k1b.w2_zskip.valid && kernels.k1_bf16_w2_zskip) {
        if (DispatchK1W2ZskipAndCombine(k1b.w2_zskip, ws.shared_a,
                                        /*mode=0*/ 0, {}, {}, ws.shared_out,
                                        1) != 0)
          return -1;
        return ProfSyncFlush(&stg.shared_w2);
      }
      if (k1b.shared_w2_ks.valid && b.shared_w2.s1_len > 0) {
        if (DispatchK1KsplitOnly(b.shared_w2, k1b.shared_w2_ks, ws.shared_a,
                                 ws.k1_ks_partial, 1) != 0)
          return -1;
        return DispatchK1Combine(b.shared_w2.n_out, k1b.shared_w2_ks.ks,
                                 /*mode=0*/ 0, ws.k1_ks_partial, ws.upd, {}, {},
                                 ws.shared_out, 1);
      }
      return DispatchDenseLinear(b.shared_w2, ws.shared_a, ws.shared_out, 0, 1);
    }
    if (n_overlap_hits > 0 && overlap_hits != nullptr) {
      if (DispatchK1MoeW1Batch(overlap_hits, n_overlap_hits, 0ULL, 1) != 0)
        return -1;
      if (DispatchK1MoeW2Batch(overlap_hits, n_overlap_hits, 0ULL, 0) != 0)
        return -1;
    }
    const bool fuse_relu = (b.shared_w1.codec == NC16_CODEC_BF16_SHIFT_K2 &&
                            kernels.tans_bf16_v5_w64 != nullptr &&
                            fabsf(clamp_relu2 - 16.0f) < 1e-6f);
    if (fuse_relu) {
      if (DispatchDenseLinear(b.shared_w1, ws.shared_in, ws.shared_a, 3, 1) !=
          0)
        return -1;
      if (ProfSyncFlush(&stg.shared_w1) != 0) return -1;
    } else {
      if (DispatchDenseLinear(b.shared_w1, ws.shared_in, ws.shared_z, 0, 1) !=
          0)
        return -1;
      if (ProfSyncFlush(&stg.shared_w1) != 0) return -1;
      const uint32_t gx = (shared_hidden_dim + 255u) / 256u;
      const uint64_t sc[2] = {shared_hidden_dim, F32ToU64(clamp_relu2)};
      void* const bufs[2] = {ws_buf, ws_buf};
      const uint64_t offs[2] = {ws.shared_z.off, ws.shared_a.off};
      const uint64_t lens[2] = {ws.shared_z.len, ws.shared_a.len};
      if (Dispatch(kernels.clamped_relu2, gx, 1, 1, sc, 2, bufs, offs, lens, 2,
                   1) != 0)
        return -1;
      if (ProfSyncFlush(&stg.shared_relu2) != 0) return -1;
    }
    if (ProfActive()) {
      const float* sp = WsF32(ws.shared_a);
      for (uint32_t c = 0; c < shared_hidden_dim; ++c) {
        if (sp[c] != 0.0f) stg.shared_a_nz++;
      }
      stg.shared_a_tot += shared_hidden_dim;
    }
    if (DispatchDenseLinear(b.shared_w2, ws.shared_a, ws.shared_out, 0, 1) != 0)
      return -1;
    return ProfSyncFlush(&stg.shared_w2);
  }

  int RecordMoeMergeAndWrite(uint32_t b_idx, const nc16_block_desc_t& b,
                             int32_t abliterate) {
    if (ProfSyncFlush(nullptr) != 0) return -1;
    if (!ProfDisableK1() && cur_moe_is_k1_batched && UseK1FastPath() &&
        b_idx < k1_blocks.size() && k1_blocks[b_idx].moe_up_ks.valid &&
        kernels.k1_w2_combine_rmsnorm) {
      // 1. Fused 40-slot b128 combine + RMSNorm -> routed_norm[768]
      const uint64_t n_comb = static_cast<uint64_t>(cur_moe_combine_slots);
      const uint64_t c_sc[2] = {n_comb, F32ToU64(rms_eps)};
      void* const c_bufs[3] = {ws_buf, dense_buf, ws_buf};
      const uint64_t c_offs[3] = {ws.slot_out.off, b.moe_latent_norm_w.off,
                                  ws.routed_norm.off};
      const uint64_t c_lens[3] = {n_comb * 768ULL * 4ULL,
                                  b.moe_latent_norm_w.len, ws.routed_norm.len};
      if (Dispatch(kernels.k1_w2_combine_rmsnorm, 1, 1, 1, c_sc, 2, c_bufs,
                   c_offs, c_lens, 3, 1) != 0)
        return -1;
      if (ProfSyncFlush(&stg.moe_combine) != 0) return -1;
      // 2. K-split moe_up_proj + fused vec_add(shared_out) + hc_write_streams!
      const auto& k1b = k1_blocks[b_idx];
      if (DispatchK1KsplitOnly(b.moe_up_proj, k1b.moe_up_ks, ws.routed_norm,
                               ws.k1_ks_partial, 1) != 0)
        return -1;
      if (DispatchK1Combine(b.moe_up_proj.n_out, k1b.moe_up_ks.ks,
                            /*mode=3 add+hc_write*/ 3, ws.k1_ks_partial,
                            ws.shared_out, b.ffn_write_logit, b.ffn_ret_logit,
                            ws.upd, 1) != 0)
        return -1;
      if (ProfSyncFlush(&stg.moe_up) != 0) return -1;
      return DispatchMaybeAbliterate(b, abliterate);
    }

    // 1+2. Fused 1-WG(256) combine + BF16-rounded RMSNorm(768) when available!
    // v6 HUF_PAIR uses the same deterministic slot_out sum with its own
    // compacted slot count (cur_moe_is_v6); v5 keeps the fused rmsnorm path.
    const uint64_t n_comb = (cur_moe_is_v5 || cur_moe_is_v6)
                                ? static_cast<uint64_t>(cur_moe_combine_slots)
                                : static_cast<uint64_t>(topk * 32u);
    if (cur_moe_is_v5 && kernels.tans_mxfp4_v5_w2_combine_rmsnorm &&
        expert_latent_dim == 768u) {
      const uint64_t sc[3] = {n_comb, F32ToU64(rms_eps), I32ToU64(1)};
      void* const bufs[3] = {ws_buf, dense_buf, ws_buf};
      const uint64_t offs[3] = {ws.slot_out.off, b.moe_latent_norm_w.off,
                                ws.routed_norm.off};
      const uint64_t lens[3] = {n_comb * 768ULL * 4ULL, b.moe_latent_norm_w.len,
                                ws.routed_norm.len};
      if (Dispatch(kernels.tans_mxfp4_v5_w2_combine_rmsnorm, 1, 1, 1, sc, 3,
                   bufs, offs, lens, 3, 1) != 0)
        return -1;
      if (ProfSyncFlush(&stg.moe_combine) != 0) return -1;
    } else {
      void* comb_k = (cur_moe_is_v5 && kernels.tans_mxfp4_v5_w2_combine)
                         ? kernels.tans_mxfp4_v5_w2_combine
                         : kernels.tans_mxfp4_w2_combine;
      const uint64_t c_sc[1] = {n_comb};
      void* const c_bufs[2] = {ws_buf, ws_buf};
      const uint64_t c_offs[2] = {ws.slot_out.off, ws.routed_sum.off};
      const uint64_t c_lens[2] = {n_comb * 768ULL * 4ULL, ws.routed_sum.len};
      if (Dispatch(comb_k, 3, 1, 1, c_sc, 1, c_bufs, c_offs, c_lens, 2, 1) != 0)
        return -1;
      if (ProfSyncFlush(&stg.moe_combine) != 0) return -1;

      const uint64_t n_sc[3] = {expert_latent_dim, F32ToU64(rms_eps),
                                I32ToU64(1)};
      void* const n_bufs[3] = {ws_buf, dense_buf, ws_buf};
      const uint64_t n_offs[3] = {ws.routed_sum.off, b.moe_latent_norm_w.off,
                                  ws.routed_norm.off};
      const uint64_t n_lens[3] = {ws.routed_sum.len, b.moe_latent_norm_w.len,
                                  ws.routed_norm.len};
      if (Dispatch(kernels.rmsnorm_f32, 1, 1, 1, n_sc, 3, n_bufs, n_offs,
                   n_lens, 3, 1) != 0)
        return -1;
      if (ProfSyncFlush(&stg.moe_lnorm) != 0) return -1;
    }

    // 3. routed_expert_up_proj -> routed_out[3072]
    if (DispatchDenseLinear(b.moe_up_proj, ws.routed_norm, ws.routed_out, 0,
                            1) != 0)
      return -1;
    if (ProfSyncFlush(&stg.moe_up) != 0) return -1;

    // 4+5. Fused BF16 vec_add(routed_out, shared_out) + write_streams!
    if (kernels.vec_add_write_streams) {
      const uint32_t gx = (dim + 255u) / 256u;
      const uint64_t f_sc[1] = {dim};
      void* const f_bufs[5] = {ws_buf, ws_buf, ws_buf, param_f32_buf,
                               param_f32_buf};
      const uint64_t f_offs[5] = {ws.routed_out.off, ws.shared_out.off,
                                  ws.streams.off, b.ffn_write_logit.off,
                                  b.ffn_ret_logit.off};
      const uint64_t f_lens[5] = {ws.routed_out.len, ws.shared_out.len,
                                  ws.streams.len, b.ffn_write_logit.len,
                                  b.ffn_ret_logit.len};
      if (Dispatch(kernels.vec_add_write_streams, gx, 1, 1, f_sc, 1, f_bufs,
                   f_offs, f_lens, 5, 1) != 0)
        return -1;
      if (ProfSyncFlush(&stg.moe_add_write) != 0) return -1;
      return DispatchMaybeAbliterate(b, abliterate);
    }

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

    if (DispatchWriteStreams(b.ffn_write_logit, b.ffn_ret_logit, 1) != 0)
      return -1;
    if (ProfSyncFlush(&stg.moe_add_write) != 0) return -1;
    return DispatchMaybeAbliterate(b, abliterate);
  }

  // Exact 0.0-ULP full-vocab [V] logits computation via Penumbra Phase B
  // (used ONLY when output.weight is excluded from dense_buf and caller asks
  // for full logits or rare shortlist overflow!).
  int ComputePenumbraFullLogits(void* x_buf, uint64_t x_off, uint64_t x_len,
                                void* out_buf, uint64_t out_off) {
    if (!pen_ready || !kernels.pen_eval_ids) {
      SetDecodeError("Penumbra full logits requested but Penumbra not ready");
      return -1;
    }
    const uint32_t V = pen_vocab;
    const uint32_t K = pen_k;
    const uint32_t chunk = 16384u;
    int32_t* ids_host = WsI32(ws.pen_full_ids);
    int32_t* cnt_host = WsI32(ws.pen_full_cnt);
    for (uint32_t start = 0; start < V; start += chunk) {
      const uint32_t n = std::min<uint32_t>(chunk, V - start);
      for (uint32_t i = 0; i < n; ++i) {
        ids_host[i] = static_cast<int32_t>(start + i);
      }
      cnt_host[0] = static_cast<int32_t>(n);
      if (nc16_hal_batch_begin(hal) != 0) {
        SetDecodeError(nc16_hal_last_error());
        return -1;
      }
      const uint64_t sc[4] = {V, K, pen_res_words_count, n};
      void* const bufs[9] = {x_buf,   pen_buf, pen_buf, pen_buf, pen_buf,
                             pen_buf, ws_buf,  ws_buf,  out_buf};
      const uint64_t offs[9] = {x_off,
                                pen_q4_nib_off,
                                pen_q4_scale_off,
                                pen_row_off_off,
                                pen_chunk_len_off,
                                pen_res_words_off,
                                ws.pen_full_ids.off,
                                ws.pen_full_cnt.off,
                                out_off + static_cast<uint64_t>(start) * 4ULL};
      const uint64_t lens[9] = {x_len,
                                pen_q4_nib_len,
                                pen_q4_scale_len,
                                pen_row_off_len,
                                pen_chunk_len_len,
                                pen_res_words_len,
                                static_cast<uint64_t>(n) * 4ULL,
                                4ULL,
                                static_cast<uint64_t>(n) * 4ULL};
      const uint32_t eval_wgs = (n + 3u) / 4u;
      if (Dispatch(kernels.pen_eval_ids, eval_wgs, 1, 1, sc, 4, bufs, offs,
                   lens, 9, 1) != 0)
        return -1;
      uint64_t sig = 0;
      if (SubmitAsync(&sig) != 0) return -1;
      if (WaitSignal(sig) != 0) return -1;
    }
    return 0;
  }

  int RecordFinalReadoutAndLmHead(int32_t mode, float cs_margin,
                                  bool* out_used_cs, bool* out_used_pen) {
    *out_used_cs = false;
    *out_used_pen = false;
    if (mode == NC16_DECODE_NO_LOGITS) return 0;

    if (ProfSyncFlush(nullptr) != 0) return -1;
    if (DispatchReadStreamsRmsNorm(final_read_logit, final_norm_w, ws.x_norm,
                                   1) != 0)
      return -1;
    // 0-FLOP tap capture: slot 4 = final readout (target layer 72).
    if (MaybeCaptureTap(4, 1) != 0) return -1;
    if (ProfSyncFlush(&stg.pen_readout) != 0) return -1;

    const bool want_pen =
        pen_ready &&
        (mode == NC16_DECODE_GREEDY_CS || mode == NC16_DECODE_SHORTLIST_CS) &&
        kernels.pen_screen && kernels.pen_eval_tau && kernels.pen_collect &&
        kernels.pen_eval_ids && kernels.pen_fallback_scan && kernels.pen_argmax;

    if (want_pen) {
      *out_used_pen = true;
      const uint32_t V = pen_vocab;
      const uint32_t K = pen_k;
      const uint32_t n_sh = (cs_n_shards == 256u) ? 200u : cs_n_shards;
      const uint32_t max_s =
          (mode == NC16_DECODE_GREEDY_CS) ? cs_max_surv : cs_max_surv;

      // 1. Phase A screen (ub aliases ws.logits; zeroes surv_cnt & overflow)
      //    Prefer exact Weighted Cauchy-Schwarz (d=|final_norm_w|, 0 extra RAM)
      //    when ready -> cuts survivors 22x-58x and eliminates overflow spikes!
      if (pen_wrad_ready && kernels.pen_screen_w) {
        const uint64_t sc[2] = {V, K};
        void* const bufs[10] = {ws_buf,  pen_buf, pen_buf, pen_buf, pen_buf,
                                ws_buf,  ws_buf,  ws_buf,  ws_buf,  ws_buf};
        const uint64_t offs[10] = {
            ws.x_norm.off,     pen_q4_nib_off,    pen_q4_scale_off,
            pen_wrad_off,      pen_inv_d_off,     ws.logits.off,
            ws.cs_shard_ids.off, ws.cs_shard_q.off, ws.cs_surv_cnt.off,
            ws.cs_overflow.off};
        const uint64_t lens[10] = {
            ws.x_norm.len,     pen_q4_nib_len,    pen_q4_scale_len,
            pen_wrad_len,      pen_inv_d_len,     ws.logits.len,
            ws.cs_shard_ids.len, ws.cs_shard_q.len, 4ULL,
            4ULL};
        if (Dispatch(kernels.pen_screen_w, n_sh, 1, 1, sc, 2, bufs, offs, lens,
                     10, 1) != 0)
          return -1;
        if (ProfSyncFlush(&stg.pen_screen) != 0) return -1;
      } else {
        const uint64_t sc[2] = {V, K};
        void* const bufs[9] = {ws_buf,  pen_buf, pen_buf, pen_buf, ws_buf,
                               ws_buf,  ws_buf,  ws_buf,  ws_buf};
        const uint64_t offs[9] = {
            ws.x_norm.off,     pen_q4_nib_off,    pen_q4_scale_off,
            pen_rad_off,       ws.logits.off,     ws.cs_shard_ids.off,
            ws.cs_shard_q.off, ws.cs_surv_cnt.off, ws.cs_overflow.off};
        const uint64_t lens[9] = {
            ws.x_norm.len,     pen_q4_nib_len,    pen_q4_scale_len,
            pen_rad_len,       ws.logits.len,     ws.cs_shard_ids.len,
            ws.cs_shard_q.len, 4ULL,              4ULL};
        if (Dispatch(kernels.pen_screen, n_sh, 1, 1, sc, 2, bufs, offs, lens,
                     9, 1) != 0)
          return -1;
        if (ProfSyncFlush(&stg.pen_screen) != 0) return -1;
      }

      // 2. Phase B 12-way chunk-parallel eval of 64 shard winners
      {
        const uint64_t sc[4] = {V, K, pen_res_words_count, n_sh};
        void* const bufs[9] = {ws_buf,  pen_buf, pen_buf, pen_buf, pen_buf,
                               pen_buf, ws_buf,  ws_buf,  ws_buf};
        const uint64_t offs[9] = {ws.x_norm.off,       pen_q4_nib_off,
                                  pen_q4_scale_off,    pen_row_off_off,
                                  pen_chunk_len_off,   pen_res_words_off,
                                  ws.cs_shard_ids.off, ws.cs_shard_q.off,
                                  ws.cs_shard_logits.off};
        const uint64_t lens[9] = {ws.x_norm.len,       pen_q4_nib_len,
                                  pen_q4_scale_len,    pen_row_off_len,
                                  pen_chunk_len_len,   pen_res_words_len,
                                  ws.cs_shard_ids.len, ws.cs_shard_q.len,
                                  ws.cs_shard_logits.len};
        if (Dispatch(kernels.pen_eval_tau, 64, 1, 1, sc, 4, bufs, offs, lens,
                     9, 1) != 0)
          return -1;
        if (ProfSyncFlush(&stg.pen_eval_tau) != 0) return -1;
      }

      // 3. Collect exact certified survivors ub >= max(shard_logits) + margin
      {
        const uint64_t sc[3] = {V, max_s, F32ToU64(cs_margin)};
        void* const bufs[6] = {ws_buf, ws_buf, ws_buf, ws_buf, ws_buf, ws_buf};
        const uint64_t offs[6] = {ws.logits.off,       ws.cs_shard_logits.off,
                                  ws.cs_tau.off,       ws.cs_surv_cnt.off,
                                  ws.cs_surv_ids.off,  ws.cs_overflow.off};
        const uint64_t lens[6] = {ws.logits.len,       ws.cs_shard_logits.len,
                                  4ULL,                4ULL,
                                  static_cast<uint64_t>(max_s) * 4ULL, 4ULL};
        if (Dispatch(kernels.pen_collect, 64, 1, 1, sc, 3, bufs, offs, lens,
                     6, 1) != 0)
          return -1;
        if (ProfSyncFlush(&stg.pen_collect) != 0) return -1;
      }

      // 4. Phase B 12-way exact dot on all collected survivors
      {
        const uint64_t sc[4] = {V, K, pen_res_words_count, max_s};
        void* const bufs[9] = {ws_buf,  pen_buf, pen_buf, pen_buf, pen_buf,
                               pen_buf, ws_buf,  ws_buf,  ws_buf};
        const uint64_t offs[9] = {ws.x_norm.off,     pen_q4_nib_off,
                                  pen_q4_scale_off,  pen_row_off_off,
                                  pen_chunk_len_off, pen_res_words_off,
                                  ws.cs_surv_ids.off, ws.cs_surv_cnt.off,
                                  ws.cs_surv_logits.off};
        const uint64_t lens[9] = {ws.x_norm.len,     pen_q4_nib_len,
                                  pen_q4_scale_len,  pen_row_off_len,
                                  pen_chunk_len_len, pen_res_words_len,
                                  static_cast<uint64_t>(max_s) * 4ULL, 4ULL,
                                  static_cast<uint64_t>(max_s) * 4ULL};
        const uint32_t eval_wgs = std::min<uint32_t>((max_s + 3u) / 4u, 1024u);
        if (Dispatch(kernels.pen_eval_ids, eval_wgs, 1, 1, sc, 4, bufs, offs,
                     lens, 9, 1) != 0)
          return -1;
        if (ProfSyncFlush(&stg.pen_eval_ids) != 0) return -1;
      }

      if (mode == NC16_DECODE_GREEDY_CS) {
        // 5. Overflow-safe Phase B scan (instant no-op when overflow == 0!)
        {
          const uint64_t sc[3] = {V, K, pen_res_words_count};
          void* const bufs[11] = {ws_buf,  pen_buf, pen_buf, pen_buf,
                                  pen_buf, pen_buf, ws_buf,  ws_buf,
                                  ws_buf,  ws_buf,  ws_buf};
          const uint64_t offs[11] = {
              ws.x_norm.off,     pen_q4_nib_off,    pen_q4_scale_off,
              pen_row_off_off,   pen_chunk_len_off, pen_res_words_off,
              ws.logits.off,     ws.cs_tau.off,     ws.cs_overflow.off,
              ws.pen_fb_ids.off, ws.pen_fb_logits.off};
          const uint64_t lens[11] = {
              ws.x_norm.len,     pen_q4_nib_len,    pen_q4_scale_len,
              pen_row_off_len,   pen_chunk_len_len, pen_res_words_len,
              ws.logits.len,     4ULL,              4ULL,
              static_cast<uint64_t>(n_sh) * 4ULL,
              static_cast<uint64_t>(n_sh) * 4ULL};
          if (Dispatch(kernels.pen_fallback_scan, n_sh, 1, 1, sc, 3, bufs, offs,
                       lens, 11, 1) != 0)
            return -1;
          if (ProfSyncFlush(&stg.pen_fallback) != 0) return -1;
        }
        // 6. Deterministic lowest-ID argmax -> pen_out_id[0], pen_out_logit[0]
        {
          const uint64_t sc[3] = {V, max_s, n_sh};
          void* const bufs[8] = {ws_buf, ws_buf, ws_buf, ws_buf,
                                 ws_buf, ws_buf, ws_buf, ws_buf};
          const uint64_t offs[8] = {ws.cs_surv_cnt.off,   ws.cs_overflow.off,
                                    ws.cs_surv_ids.off,   ws.cs_surv_logits.off,
                                    ws.pen_fb_ids.off,    ws.pen_fb_logits.off,
                                    ws.pen_out_id.off,    ws.pen_out_logit.off};
          const uint64_t lens[8] = {4ULL,
                                    4ULL,
                                    static_cast<uint64_t>(max_s) * 4ULL,
                                    static_cast<uint64_t>(max_s) * 4ULL,
                                    static_cast<uint64_t>(n_sh) * 4ULL,
                                    static_cast<uint64_t>(n_sh) * 4ULL,
                                    4ULL,
                                    4ULL};
          if (Dispatch(kernels.pen_argmax, 1, 1, 1, sc, 3, bufs, offs, lens,
                       8, 1) != 0)
            return -1;
          return ProfSyncFlush(&stg.pen_argmax);
        }
      }
      return 0;
    }

    const bool want_cs =
        (mode == NC16_DECODE_GREEDY_CS || mode == NC16_DECODE_SHORTLIST_CS) &&
        cs_ready && output_weight.s1_len > 0 && kernels.lmh_cs_screen &&
        kernels.lmh_cs_eval_tau && kernels.lmh_cs_collect &&
        kernels.lmh_cs_tans_eval_ids;

    if (!want_cs) {
      if (output_weight.s1_len > 0) {
        return DispatchDenseLinear(output_weight, ws.x_norm, ws.logits, 0, 1);
      }
      // output.weight excluded from dense_buf (Penumbra zero-dup mode):
      // full logits will be computed right after the batch wait!
      return 0;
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
  bool CanPrelaunchMoeMixerShared(uint32_t b_idx, int32_t token_pos) const {
    if (ProfActive() || UseK1FastPath() || b_idx >= blocks.size()) return false;
    const auto& b = blocks[b_idx];
    if (b.ltype == NC16_BLOCK_SHORTCUT_MOE_GDP) return true;
    if (b.ltype == NC16_BLOCK_SHORTCUT_MOE_ATTN &&
        token_pos < static_cast<int32_t>(dsa_topk)) {
      return true;
    }
    return false;
  }

  // Submits device-only CB-MS (attn_norm -> Mixer -> write_streams -> Shared)
  // immediately AFTER CB-A (Step A) signals sig_A, BEFORE CPU waits on sig_A!
  // Zero workspace aliasing with CPU routing/io_uring/hit_slots -> eliminates
  // the GPU idle bubble during CPU routing AND maximizes NVMe DMA overlap!
  int PrelaunchMoeMixerShared(uint32_t b_idx, int32_t token_pos) {
    const auto& b = blocks[b_idx];
    if (nc16_hal_batch_begin(hal) != 0) {
      SetDecodeError(std::string("batch_begin (CB-MS) failed: ") +
                     nc16_hal_last_error());
      return -1;
    }
    if (DispatchReadStreamsRmsNorm(b.attn_read_logit, b.attn_norm_w, ws.x_norm,
                                   1) != 0)
      return -1;
    if (MaybeCaptureTap(TapSlotForSubIdx(b.sub_idx), 1) != 0) return -1;
    if (!ProfDisableK1() && UseK1FastPath() && b_idx < k1_blocks.size()) {
      const auto& k1b = k1_blocks[b_idx];
      if (b.ltype == NC16_BLOCK_SHORTCUT_MOE_GDP) {
        if (k1_shk2_ready && k1b.gdp_shk2.valid && kernels.sfc_bf16_shk2_gemv) {
          if (DispatchK1Shk2(k1b.gdp_shk2, ws.x_norm, ws.k1_gdp_multi_y, 0,
                             1) != 0)
            return -1;
        } else {
          if (DispatchK1Multi(k1b.gdp_multi, ws.x_norm, ws.k1_gdp_multi_y, 1) !=
              0)
            return -1;
        }
        const uint64_t mb = ws.k1_gdp_multi_y.off;
        if (DispatchGdpStepBuffers(b, mb + 0ULL, mb + 6144ULL, mb + 24576ULL,
                                   mb + 61440ULL, mb + 73728ULL, mb + 74240ULL,
                                   1, false) != 0)
          return -1;
        if (DispatchK1KsplitOnly(b.gdp_wo, k1b.gdp_wo_ks, ws.gdp_y,
                                 ws.k1_ks_partial, 1) != 0)
          return -1;
        if (DispatchK1Combine(b.gdp_wo.n_out, k1b.gdp_wo_ks.ks, /*mode=2*/ 2,
                              ws.k1_ks_partial, ws.upd, b.attn_write_logit,
                              b.attn_ret_logit, ws.upd, 1) != 0)
          return -1;
      } else {
        if (DispatchK1Multi(k1b.dsa_multi, ws.x_norm, ws.k1_dsa_multi_y, 1) !=
            0)
          return -1;
        const uint64_t q_off = ws.k1_dsa_multi_y.off + 0ULL;
        const uint64_t k_off = ws.k1_dsa_multi_y.off + 4096ULL * 4ULL;
        const uint64_t v_off = ws.k1_dsa_multi_y.off + 4352ULL * 4ULL;
        const int32_t dsa_idx = b.dsa_idx;
        const uint32_t n_total = static_cast<uint32_t>(token_pos + 1);
        const uint64_t hk_off = DsaHotKOff(dsa_idx);
        const uint64_t hv_off = DsaHotVOff(dsa_idx);
        const uint64_t layer_bytes = DsaLayerBytes();
        const uint64_t app_sc[2] = {static_cast<uint64_t>(token_pos),
                                    static_cast<uint64_t>(max_hot_kv_tokens)};
        void* const app_bufs[4] = {ws_buf, ws_buf, dsa_hot_kv_buf,
                                   dsa_hot_kv_buf};
        const uint64_t app_offs[4] = {k_off, v_off, hk_off, hv_off};
        const uint64_t app_lens[4] = {ws.dsa_k.len, ws.dsa_v.len, layer_bytes,
                                      layer_bytes};
        if (Dispatch(kernels.dsa_kv_append_bf16, 1, 1, 1, app_sc, 2, app_bufs,
                     app_offs, app_lens, 4, 1) != 0)
          return -1;
        if (DispatchDsaDecodeCore(n_total, q_off, dsa_hot_kv_buf, hk_off,
                                  hv_off, 1) != 0)
          return -1;
        pending_dsa_kv.push_back({dsa_idx, token_pos, token_pos, 0u});
        if (DispatchK1KsplitOnly(b.dsa_wo, k1b.dsa_wo_ks, ws.dsa_o,
                                 ws.k1_ks_partial, 1) != 0)
          return -1;
        if (DispatchK1Combine(b.dsa_wo.n_out, k1b.dsa_wo_ks.ks, /*mode=2*/ 2,
                              ws.k1_ks_partial, ws.upd, b.attn_write_logit,
                              b.attn_ret_logit, ws.upd, 1) != 0)
          return -1;
      }
      if (RecordSharedExperts(b_idx, b) != 0) return -1;
      uint64_t ms_sig = 0;
      return SubmitAsync(&ms_sig, /*device_only=*/true);
    }
    if (b.ltype == NC16_BLOCK_SHORTCUT_MOE_GDP) {
      if (DispatchGdpMixer(b, ws.x_norm, ws.upd) != 0) return -1;
    } else {
      if (DispatchDsaMixer(b, token_pos, ws.x_norm, ws.upd) != 0) return -1;
    }
    if (DispatchWriteStreams(b.attn_write_logit, b.attn_ret_logit, 1) != 0)
      return -1;
    if (RecordSharedExperts(b_idx, b) != 0) return -1;
    uint64_t ms_sig = 0;
    return SubmitAsync(&ms_sig, /*device_only=*/true);
  }

  int RunMoeBodyAndChainTail(uint32_t b_idx, int32_t token_pos,
                             int32_t abliterate, bool chain_tail, int32_t mode,
                             float cs_margin, uint32_t* out_next_moe_idx,
                             bool* out_used_cs, bool* out_used_pen,
                             uint64_t* out_sig,
                             bool ms_prelaunched = false,
                             bool* out_next_ms_prelaunched = nullptr) {
    if (out_next_ms_prelaunched) *out_next_ms_prelaunched = false;
    if (ready_first_moe) rf_tracker.Reset();
    const auto& b = blocks[b_idx];
    // v6 HUF_PAIR MoE: reset the compacted physical-slot allocator per layer so
    // hit/miss subsets of this token get fresh disjoint staging regions.
    cur_moe_is_v6 = false;
    v6_next_slot = 0;
    v6_last_count = 0;
    const uint64_t t_route0 = NowUs();

    // 1. Round h_lat[768] to exact BF16 & compute exact router top-10 in L1-cached
    //    stack buffers (eliminates ~395k uncached WC GPU-BO reads in RLS Predict/Observe!).
    float h_lat_loc[768];
    float r_logits_loc[512];
    float* h_lat_gpu = WsF32(ws.h_lat);
    std::memcpy(h_lat_loc, h_lat_gpu,
                static_cast<size_t>(expert_latent_dim) * sizeof(float));
    for (uint32_t i = 0; i < expert_latent_dim; ++i) {
      h_lat_loc[i] = Bf16RoundF32(h_lat_loc[i]);
    }
    std::memcpy(h_lat_gpu, h_lat_loc,
                static_cast<size_t>(expert_latent_dim) * sizeof(float));
    std::memcpy(r_logits_loc, WsF32(ws.router_logits),
                static_cast<size_t>(n_experts) * sizeof(float));
    const uint32_t moe_idx = static_cast<uint32_t>(b.moe_idx);
    const float* r_bias =
        (cached_router_biases.size() >=
         static_cast<size_t>(moe_idx + 1u) * n_experts)
            ? (cached_router_biases.data() +
               static_cast<size_t>(moe_idx) * n_experts)
            : reinterpret_cast<const float*>(param_f32_host +
                                             b.moe_router_biases.off);

    float scores[512];
    float keys[512];
    int32_t order[512];
    for (uint32_t e = 0; e < n_experts; ++e) {
      float x = r_logits_loc[e];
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
    // 0-FLOP tap capture: mirror this layer's top-k expert IDs into the
    // persistent host router mirror (normal pipelined path; the warm 1-CB
    // path already logs them GPU-side at gpu_route_log_off).
    if (tap_capture_enabled && moe_idx < 28u) {
      for (uint32_t k = 0; k < topk && k < 16u; ++k) {
        tap_router_host[moe_idx][k] = top10[k];
      }
      // 0-FLOP latent mirror for the offline topic-horizon head: this is the
      // exact bf16-rounded h_lat the router just consumed and that PredictLayer
      // is about to receive, so a dump here is bit-identical to the latency the
      // bench's RLS preds are computed from.
      std::memcpy(tap_h_lat_host[moe_idx], h_lat_loc,
                  static_cast<size_t>(expert_latent_dim) * sizeof(float));
    }
    // Prefill-histogram warm seeding (NC16_WARM_SEED, default 1): accumulate
    // this layer's router top-k activation counts host-side (zero GPU
    // dispatches, topk increments per MoE layer per token). Read + reset via
    // nc16_decode_read_router_hist after prefill.
    if (warm_seed_hist_enabled && moe_idx < 28u &&
        warm_seed_counts.size() >=
            static_cast<size_t>(moe_idx + 1u) * n_experts) {
      for (uint32_t k = 0; k < topk && k < 16u; ++k) {
        const int32_t eid = top10[k];
        if (eid >= 0 && static_cast<uint32_t>(eid) < n_experts) {
          warm_seed_counts[static_cast<size_t>(moe_idx) * n_experts +
                           static_cast<uint32_t>(eid)]++;
        }
      }
      if (moe_idx == 0u) warm_seed_tokens++;
    }
    float* top_w = WsF32(ws.top_w);
    const float inv_sum = (sum_s > 0.0f) ? (route_scale / sum_s) : 0.0f;
    for (uint32_t k = 0; k < topk; ++k) {
      top_w[k] = scores[top10[k]] * inv_sum;
    }

    // 2. Reap any already-completed SpecPrefetch CQEs (0 syscalls!)
    if (enable_spec_prefetch && uring->InFlight() > 0) {
      uring_comps_scratch.clear();
      (void)uring->ReapReadyCompletions(&uring_comps_scratch);
      ProcessCqeCompletions(uring_comps_scratch);
    }

    // 3. RLS prediction + UnifiedExpertCache access + O(1) slot allocation
    //    Uses strictly monotonic global_cache_tok (NEVER resets to 0 on new
    //    prompt!) and pins all active layer slots against intra-layer eviction!
    rls->PredictLayer(moe_idx, h_lat_loc,
                      pred_all_buf.data() + static_cast<size_t>(moe_idx) * n_experts);
    // H1c: in-window the cache token/pred state is deferred to verify_commit
    // (polluted accesses never score against it); outside windows unchanged.
    if (!h1c_window) {
      if (moe_idx == 0) {
        cache->BeginToken(global_cache_tok, pred_all_buf.data());
      } else {
        cache->UpdateLayerPreds(static_cast<int32_t>(moe_idx), pred_all_buf.data());
      }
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
      // Check if SpecPrefetch already loaded (or started loading!) this expert!
      int32_t pf_idx = -1;
      if (enable_spec_prefetch && iid >= 0 &&
          static_cast<size_t>(iid) < prefetch_item_mask.size() &&
          prefetch_item_mask[static_cast<size_t>(iid)] != 0u) {
        for (size_t pi = 0; pi < active_prefetches.size(); ++pi) {
          if (!active_prefetches[pi].abandoned &&
              active_prefetches[pi].item_id == iid) {
            pf_idx = static_cast<int32_t>(pi);
            break;
          }
        }
      }

      evicted_scratch.clear();
      // H1c zero-admit: inside a verify window the access is polluted (no
      // logical admission / EMA / eviction); the hit decision then follows
      // PHYSICAL residency because logical admission is deferred to
      // verify_commit. Outside windows this is exactly the baseline call.
      const auto cres = cache->Access(iid, &evicted_scratch, h1c_window);
      H1cRecordAccess(iid);
      for (int32_t ev_id : evicted_scratch) {
        if (ev_id >= 0 && static_cast<size_t>(ev_id) < item_to_slot.size()) {
          int32_t old_s = item_to_slot[ev_id];
          if (old_s >= 0) {
            item_to_slot[ev_id] = -1;
            SyncGpuSlotEntry(ev_id, -1, nullptr);
            if (is_pinned(old_s)) {
              deferred_free_slots.push_back(old_s);
            } else {
              ReturnFreeSlot(old_s);
            }
          }
        }
      }
      // H1c: in-window the hit decision follows physical residency (logical
      // admission is deferred to verify_commit); outside windows unchanged.
      if ((cres.hit || h1c_window) && item_to_slot[iid] >= 0) {
        if (pf_idx >= 0) {
          // Item became resident already; release redundant prefetch entry cleanly
          auto& pf = active_prefetches[static_cast<size_t>(pf_idx)];
          prefetch_item_mask[static_cast<size_t>(iid)] = 0u;
          if (!pf.submitted) {
            spec_staged_cancelled_zero_io++;
            active_prefetches[static_cast<size_t>(pf_idx)] = active_prefetches.back();
            active_prefetches.pop_back();
          } else if (pf.ready) {
            ReturnFreeSlot(pf.slab_slot);
            active_prefetches[static_cast<size_t>(pf_idx)] = active_prefetches.back();
            active_prefetches.pop_back();
          } else {
            pf.abandoned = true;
          }
        }
        const int32_t ss = item_to_slot[iid];
        pinned_slots[n_pinned++] = ss;
        hit_slots[n_hit++] = {static_cast<int32_t>(sk), ss, iid,
                              slot_hdrs[static_cast<size_t>(ss)]};
      } else if (pf_idx >= 0 &&
                 active_prefetches[static_cast<size_t>(pf_idx)].submitted) {
        // SpecPrefetch HIT! Adopt its already-allocated slab_slot (0 copy!)
        const PrefetchEntry pf = active_prefetches[static_cast<size_t>(pf_idx)];
        active_prefetches[static_cast<size_t>(pf_idx)] = active_prefetches.back();
        active_prefetches.pop_back();
        prefetch_item_mask[static_cast<size_t>(iid)] = 0u;

        // If iid somehow still held an old slot, return it cleanly.
        if (item_to_slot[iid] >= 0 && item_to_slot[iid] != pf.slab_slot) {
          ReturnFreeSlot(item_to_slot[iid]);
        }
        item_to_slot[iid] = pf.slab_slot;
        pinned_slots[n_pinned++] = pf.slab_slot;

        if (pf.ready) {
          perf.spec_prefetch_hits_ready++;
          const uint8_t* dst_slot = slab_pool_host + SlotBaseOff(pf.slab_slot);
          nc16_expert_slab_hdr_t sh;
          std::memcpy(&sh, dst_slot, sizeof(sh));
          if (sh.magic != NC16_SLAB_MAGIC) {
            SetDecodeError("corrupt prefetched expert slab magic");
            return -1;
          }
          slot_hdrs[static_cast<size_t>(pf.slab_slot)] = sh;
          SyncGpuSlotEntry(iid, pf.slab_slot, &sh);
          hit_slots[n_hit++] = {static_cast<int32_t>(sk), pf.slab_slot, iid, sh};
        } else {
          SyncGpuSlotEntry(iid, -1, nullptr);
          perf.spec_prefetch_hits_inflight++;
          const auto& ed = expert_toc[static_cast<size_t>(iid)];
          miss_reqs[n_miss++] = {static_cast<int32_t>(sk), pf.slab_slot, iid,
                                 ed.file_offset, ed.slab_bytes, pf.tag, true};
        }
      } else {
        // If item was staged in userspace queue (not yet submitted), drop staged entry!
        if (pf_idx >= 0 &&
            !active_prefetches[static_cast<size_t>(pf_idx)].submitted) {
          prefetch_item_mask[static_cast<size_t>(iid)] = 0u;
          active_prefetches[static_cast<size_t>(pf_idx)] = active_prefetches.back();
          active_prefetches.pop_back();
          spec_staged_cancelled_zero_io++;
        }
        int32_t ss = item_to_slot[iid];
        if (ss < 0) {
          ss = AllocFreeSlot(ItemClass(iid));
          if (ss < 0 && h1c_window) {
            // H1c exhaustion relief, strict zero-admit preserved: the window
            // runs with zero logical admissions, so a long window can drain
            // the free list with orphan physical loads the eviction policy
            // cannot see. Evict the oldest orphan first-load from an earlier
            // token of this window (never logically admitted; compute-safe:
            // every layer re-checks residency and re-loads on miss). Only when
            // no earlier-token orphan remains do we force one real (admitting)
            // access as the last resort; strict zero-admit is degraded only on
            // that rare sub-path.
            while (ss < 0 && H1cEvictOldestWindowLoad(pinned_slots, n_pinned)) {
              ss = AllocFreeSlot(ItemClass(iid));
            }
            if (ss < 0) {
              evicted_scratch.clear();
              (void)cache->Access(iid, &evicted_scratch);
              ReleaseEvictedItems(evicted_scratch);
              ss = AllocFreeSlot(ItemClass(iid));
            }
          }
          if (ss < 0) {
            SetDecodeError("slab slot pool exhausted without eviction");
            return -1;
          }
          item_to_slot[iid] = ss;
          H1cRecordNewSlot(iid, ss);
        }
        pinned_slots[n_pinned++] = ss;
        const auto& ed = expert_toc[static_cast<size_t>(iid)];
        miss_reqs[n_miss++] = {static_cast<int32_t>(sk), ss, iid,
                               ed.file_offset, ed.slab_bytes, next_io_tag++,
                               false};
      }
    }

    // Update online TokenExpertTable + L-1 -> L CoActTable causally!
    // H1c: suppressed inside verify windows (speculative state pollution).
    if (enable_spec_prefetch && !h1c_window) {
      ObserveTokenEarlyAndCoAct(moe_idx, top10, topk);
      // Release any unused prefetches for layers <= moe_idx (0-I/O cancel if staged!)
      ReleaseStalePrefetches(static_cast<int32_t>(moe_idx));
    }

    perf.cpu_route_us += (NowUs() - t_route0);

    // 4. Fire batched O_DIRECT io_uring reads for demand misses PLUS L+1/L+2 SpecPrefetch!
    uint64_t demand_tags[16];
    uint32_t n_demand_tags = 0;
    uring_reqs_scratch.clear();
    if (n_miss > 0) {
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
      uint32_t new_reads = 0;
      for (uint32_t i = 0; i < n_miss; ++i) {
        const auto& mr = miss_reqs[i];
        demand_tags[n_demand_tags++] = mr.io_tag;
        if (ready_first_moe) {
          rf_tracker.RegisterMiss(mr.io_tag, static_cast<uint32_t>(mr.slot_k),
                                  static_cast<uint32_t>(mr.slab_slot));
        }
        if (mr.already_submitted) continue;
        nc16::SlabReadRequest req;
        req.file_offset = mr.file_offset;
        req.length = mr.slab_bytes;
        req.dst = slab_direct_io_safe
                      ? static_cast<void*>(slab_pool_host +
                                           SlotBaseOff(mr.slab_slot))
                      : fallback_bounce.SlotPtr(i);
        req.user_tag = mr.io_tag;
        req.is_prefetch = false;
        uring_reqs_scratch.push_back(req);
        new_reads++;
      }
      if (slab_direct_io_safe) {
        perf.zero_copy_slab_reads += new_reads;
      } else {
        perf.bounce_slab_reads += new_reads;
      }
    }
    if (n_miss > 0) {
      consec_zero_miss_layers = 0;
    } else if (consec_zero_miss_layers < 1000000u) {
      consec_zero_miss_layers++;
    }
    // Append high-precision multi-layer speculative router(L+1..L+D) lookahead prefetches!
    // Priority-aware QD=4 backfill: demand misses are ALREADY first in uring_reqs_scratch;
    // when spec_backfill_qd is enabled, immediately backfill remaining NVMe slots up to
    // spec_hw_qd (4) so SN5000S never starves at QD=1..2 on 1-2 miss layers, while keeping
    // lower-priority L+2/L+3 candidates staged in userspace until WaitForTags completes!
    const uint32_t pending_dem_new = static_cast<uint32_t>(uring_reqs_scratch.size());
    const bool defer_spec = (n_miss > 0 && spec_defer_on_miss && !spec_backfill_qd);
    if (enable_spec_prefetch && !h1c_window && chain_tail && spec_cand_count > 0) {
      IssueRouterLookaheadPrefetches(uring_reqs_scratch, pending_dem_new,
                                     /*stage_only=*/defer_spec);
    } else if (enable_spec_prefetch && !h1c_window && !defer_spec) {
      PumpStagedPrefetches(uring_reqs_scratch, pending_dem_new);
    }
    if (!uring_reqs_scratch.empty()) {
      const uint64_t t_sub0 = NowUs();
      uring_comps_scratch.clear();
      int rc = uring->SubmitAsync(uring_reqs_scratch, &uring_comps_scratch);
      perf.uring_wait_us += (NowUs() - t_sub0);
      if (rc != 0) {
        SetDecodeError("uring->SubmitAsync failed rc=" + std::to_string(rc));
        return -1;
      }
      ProcessCqeCompletions(uring_comps_scratch);
    }

    // 5. GPU Batch 1 (overlapped with NVMe DMA!):
    //    When UseK1FastPath(), overlap hit e8m0 + w1 + w2 with K1 Mixer + Shared!
    //    Otherwise preserve #909 CB-MS prelaunch or v5/v3 fallback.
    const bool use_k1 = !ProfDisableK1() && UseK1FastPath() && b_idx < k1_blocks.size();
    const bool use_k1_hit_moe =
        use_k1 && !ms_prelaunched &&
        (n_hit == 0 || UseK1MoeBatched(hit_slots, n_hit));
    cur_moe_is_k1_batched = false;

    if (use_k1_hit_moe) {
      // Zero h_act ONCE on host (~3 us for 160 KiB) so dead cols are 0.0 for both hits & misses!
      std::memset(ws_host + ws.h_act.off, 0,
                  static_cast<size_t>(topk) * 4096ULL * sizeof(float));

      if (nc16_hal_batch_begin(hal) != 0) {
        SetDecodeError(std::string("batch_begin (Batch 1 K1) failed: ") +
                       nc16_hal_last_error());
        return -1;
      }
      const auto& k1b = k1_blocks[b_idx];
      // Stage 1: Mixer pre-norm
      if (DispatchReadStreamsRmsNorm(b.attn_read_logit, b.attn_norm_w,
                                     ws.x_norm, 1) != 0)
        return -1;
      if (MaybeCaptureTap(TapSlotForSubIdx(b.sub_idx), 1) != 0) return -1;
      if (ProfSyncFlush(&stg.streams_rw) != 0) return -1;
      // Stage 2: Overlap hit e8m0_batch (w1+w2 scales!) with 6-way GDP / 3-way DSA in_proj!
      if (n_hit > 0) {
        if (DispatchK1E8m0Batch(hit_slots, n_hit, /*desc_rel_off=*/0ULL,
                                ProfActive() ? 1 : 0) != 0)
          return -1;
        if (ProfSyncFlush(&stg.moe_e8m0_w1) != 0) return -1;
      }
      if (b.ltype == NC16_BLOCK_SHORTCUT_MOE_GDP) {
        if (k1_shk2_ready && k1b.gdp_shk2.valid && kernels.sfc_bf16_shk2_gemv) {
          if (DispatchK1Shk2(k1b.gdp_shk2, ws.x_norm, ws.k1_gdp_multi_y, 0,
                             1) != 0)
            return -1;
        } else {
          if (DispatchK1Multi(k1b.gdp_multi, ws.x_norm, ws.k1_gdp_multi_y, 1) !=
              0)
            return -1;
        }
        if (ProfSyncFlush(&stg.gdp_wq) != 0) return -1;
        // Stage 3: gdp_step_fast -> gdp_wo -> hc_write (ZERO stall on w1_batch!)
        const uint64_t mb = ws.k1_gdp_multi_y.off;
        if (DispatchGdpStepBuffers(b, mb + 0ULL, mb + 6144ULL, mb + 24576ULL,
                                   mb + 61440ULL, mb + 73728ULL, mb + 74240ULL,
                                   1, false) != 0)
          return -1;
        if (ProfSyncFlush(&stg.gdp_step) != 0) return -1;
        // Stage 4: gdp_wo (ks=8) + fused hc_write_streams!
        if (DispatchK1KsplitOnly(b.gdp_wo, k1b.gdp_wo_ks, ws.gdp_y,
                                 ws.k1_ks_partial, 1) != 0)
          return -1;
        if (DispatchK1Combine(b.gdp_wo.n_out, k1b.gdp_wo_ks.ks, /*mode=2*/ 2,
                              ws.k1_ks_partial, ws.upd, b.attn_write_logit,
                              b.attn_ret_logit, ws.upd, 1) != 0)
          return -1;
        if (ProfSyncFlush(&stg.gdp_wo) != 0) return -1;
      } else {
        // DSA Mixer with 3-way multi QKV + coop attention + ks=4 wo+hc_write!
        if (DispatchK1Multi(k1b.dsa_multi, ws.x_norm, ws.k1_dsa_multi_y, 1) !=
            0)
          return -1;
        if (ProfSyncFlush(&stg.dsa_qkv) != 0) return -1;
        const uint64_t q_off = ws.k1_dsa_multi_y.off + 0ULL;
        const uint64_t k_off = ws.k1_dsa_multi_y.off + 4096ULL * 4ULL;
        const uint64_t v_off = ws.k1_dsa_multi_y.off + 4352ULL * 4ULL;
        const int32_t dsa_idx = b.dsa_idx;
        const uint32_t n_total = static_cast<uint32_t>(token_pos + 1);
        const uint64_t hk_off = DsaHotKOff(dsa_idx);
        const uint64_t hv_off = DsaHotVOff(dsa_idx);
        const uint64_t layer_bytes = DsaLayerBytes();

        if (n_total <= dsa_topk && n_total <= max_hot_kv_tokens &&
            kernels.dsa_kv_append_bf16 != nullptr) {
          const uint64_t app_sc[2] = {static_cast<uint64_t>(token_pos),
                                      static_cast<uint64_t>(max_hot_kv_tokens)};
          void* const app_bufs[4] = {ws_buf, ws_buf, dsa_hot_kv_buf,
                                     dsa_hot_kv_buf};
          const uint64_t app_offs[4] = {k_off, v_off, hk_off, hv_off};
          const uint64_t app_lens[4] = {ws.dsa_k.len, ws.dsa_v.len, layer_bytes,
                                        layer_bytes};
          if (Dispatch(kernels.dsa_kv_append_bf16, 1, 1, 1, app_sc, 2, app_bufs,
                       app_offs, app_lens, 4, 1) != 0)
            return -1;
          if (DispatchDsaDecodeCore(n_total, q_off, dsa_hot_kv_buf, hk_off,
                                    hv_off, 1) != 0)
            return -1;
          pending_dsa_kv.push_back({dsa_idx, token_pos, token_pos, 0u});
        } else {
          // Long-context DSA (> dsa_topk): sync & gather KV (hit w1/w2 run in Stage 5!)
          uint64_t sig = 0;
          if (SubmitAsync(&sig) != 0) return -1;
          if (WaitSignal(sig) != 0) return -1;
          FlushPendingDsaKv();
          const float* k_raw = reinterpret_cast<const float*>(ws_host + k_off);
          const float* v_raw = reinterpret_cast<const float*>(ws_host + v_off);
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
          const uint32_t slot_pos =
              static_cast<uint32_t>(token_pos) % max_hot_kv_tokens;
          const uint64_t layer_floats =
              static_cast<uint64_t>(max_hot_kv_tokens) * 256ULL;
          float* hot_k_layer =
              dsa_hot_kv_host + (static_cast<uint64_t>(dsa_idx) * 2ULL) * layer_floats;
          float* hot_v_layer =
              dsa_hot_kv_host + (static_cast<uint64_t>(dsa_idx) * 2ULL + 1ULL) * layer_floats;
          std::memcpy(hot_k_layer + static_cast<uint64_t>(slot_pos) * 256ULL,
                      k_new, 256 * sizeof(float));
          std::memcpy(hot_v_layer + static_cast<uint64_t>(slot_pos) * 256ULL,
                      v_new, 256 * sizeof(float));
          const uint32_t n_ctx = std::min(n_total, dsa_topk);
          const uint32_t start = n_total - n_ctx;
          float* k_ctx = WsF32(ws.dsa_k_ctx);
          float* v_ctx = WsF32(ws.dsa_v_ctx);
          std::vector<uint32_t> cold_tokens, cold_slots;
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
            if (dsa_page_tmp.size() < n_cold * 512ULL)
              dsa_page_tmp.resize(n_cold * 512ULL);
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
            SetDecodeError(nc16_hal_last_error());
            return -1;
          }
          if (DispatchDsaDecodeCore(n_ctx, q_off, ws_buf, ws.dsa_k_ctx.off,
                                    ws.dsa_v_ctx.off, 1) != 0)
            return -1;
        }
        // dsa_wo (ks=4) + fused hc_write_streams!
        if (DispatchK1KsplitOnly(b.dsa_wo, k1b.dsa_wo_ks, ws.dsa_o,
                                 ws.k1_ks_partial, 1) != 0)
          return -1;
        if (DispatchK1Combine(b.dsa_wo.n_out, k1b.dsa_wo_ks.ks, /*mode=2*/ 2,
                              ws.k1_ks_partial, ws.upd, b.attn_write_logit,
                              b.attn_ret_logit, ws.upd, 1) != 0)
          return -1;
      }

      // Stage 5: Shared Experts with OVERLAPPED hit w1+w2_zskip_batch!
      if (RecordSharedExperts(b_idx, b, (n_hit > 0) ? hit_slots : nullptr,
                              n_hit) != 0)
        return -1;

      if (n_miss > 0) {
        uint64_t b1_sig = 0;
        if (SubmitAsync(&b1_sig, /*device_only=*/true) != 0) return -1;

        ObserveLayerOrDefer(moe_idx, h_lat_loc, top10, topk);

        const uint64_t t_io0 = NowUs();
        SlotDispatchInfo miss_slots[16];
        bool rf_done[16] = {};
        int rc = 0;
        if (ready_first_moe) {
          rc = ReadyFirstWaitDemand(demand_tags, n_demand_tags, miss_reqs,
                                    n_miss, miss_slots, rf_done);
        } else {
          uring_comps_scratch.clear();
          rc = enable_spec_prefetch
                   ? uring->WaitForTags(demand_tags, n_demand_tags,
                                        &uring_comps_scratch)
                   : uring->WaitCompletions(n_miss, &uring_comps_scratch);
          if (rc == 0) ProcessCqeCompletions(uring_comps_scratch);
        }
        perf.uring_wait_us += (NowUs() - t_io0);
        if (rc != 0) {
          SetDecodeError("uring wait failed rc=" + std::to_string(rc));
          return -1;
        }

        // Immediately promote staged L+1..L+D prefetches to refill NVMe to QD=4
        // during Batch 2 + Merge + L+1 Step A!
        if (enable_spec_prefetch && !h1c_window && chain_tail) {
          uring_reqs_scratch.clear();
          PumpStagedPrefetches(uring_reqs_scratch, /*pending_demand_reads=*/0u);
          if (!uring_reqs_scratch.empty()) {
            const uint64_t t_sub1 = NowUs();
            uring_comps_scratch.clear();
            int prc = uring->SubmitAsync(uring_reqs_scratch, &uring_comps_scratch);
            perf.uring_wait_us += (NowUs() - t_sub1);
            if (prc != 0) {
              SetDecodeError("uring->SubmitAsync (refill spec) failed rc=" +
                             std::to_string(prc));
              return -1;
            }
            ProcessCqeCompletions(uring_comps_scratch);
          }
        }

        for (uint32_t i = 0; i < n_miss; ++i) {
          if (ready_first_moe && rf_done[i]) continue;
          const auto& mr = miss_reqs[i];
          uint8_t* dst_slot = slab_pool_host + SlotBaseOff(mr.slab_slot);
          if (!slab_direct_io_safe) {
            std::memcpy(dst_slot, fallback_bounce.SlotPtr(i), mr.slab_bytes);
          }
          nc16_expert_slab_hdr_t sh;
          std::memcpy(&sh, dst_slot, sizeof(sh));
          if (sh.magic != NC16_SLAB_MAGIC) {
            SetDecodeError("corrupt expert slab magic after O_DIRECT read");
            return -1;
          }
          slot_hdrs[static_cast<size_t>(mr.slab_slot)] = sh;
          SyncGpuSlotEntry(mr.item_id, mr.slab_slot, &sh);
          miss_slots[i] = {mr.slot_k, mr.slab_slot, mr.item_id, sh};
        }

        if (nc16_hal_batch_begin(hal) != 0) {
          SetDecodeError(std::string("batch_begin (Batch 2 K1) failed: ") +
                         nc16_hal_last_error());
          return -1;
        }
        if (UseK1MoeBatched(miss_slots, n_miss)) {
          if (n_miss <= 4u) {
            if (DispatchK1E8m0Batch(miss_slots, n_miss, /*desc_rel_off=*/1024ULL,
                                    1, 3u) != 0)
              return -1;
            if (DispatchK1MoeW1Batch(miss_slots, n_miss, /*desc_rel_off=*/1024ULL,
                                     1) != 0)
              return -1;
            if (DispatchK1MoeW2Batch(miss_slots, n_miss, /*desc_rel_off=*/1024ULL,
                                     1) != 0)
              return -1;
          } else {
            if (DispatchK1E8m0Batch(miss_slots, n_miss, /*desc_rel_off=*/1024ULL,
                                    1, 1u) != 0)
              return -1;
            if (DispatchK1MoeW1Batch(miss_slots, n_miss, /*desc_rel_off=*/1024ULL,
                                     0) != 0)
              return -1;
            if (DispatchK1E8m0Batch(miss_slots, n_miss, /*desc_rel_off=*/1536ULL,
                                    1, 2u) != 0)
              return -1;
            if (DispatchK1MoeW2Batch(miss_slots, n_miss, /*desc_rel_off=*/1024ULL,
                                     1) != 0)
              return -1;
          }
        } else {
          if (DispatchMoeExpertsW1(miss_slots, n_miss, 1, false, 16u) != 0)
            return -1;
          if (DispatchMoeExpertsW2(miss_slots, n_miss, 1, false, 16u) != 0)
            return -1;
        }
      }
    } else {
      // Non-K1 / CB-MS prelaunch / v5 / v3 fallback path (100% preserved)
      const bool hit_v5_predec =
          (n_hit > 0 && IsV5Slab(hit_slots[0].hdr) && !ProfActive());
      if (ms_prelaunched) {
        if (n_miss > 0) {
          if (n_hit > 0) {
            if (nc16_hal_batch_begin(hal) != 0) {
              SetDecodeError(std::string("batch_begin (CB-Hit) failed: ") +
                             nc16_hal_last_error());
              return -1;
            }
            if (hit_v5_predec) {
              if (n_hit <= 4u) {
                if (DispatchMoeV5E8m0Scales(hit_slots, n_hit, /*do_w1=*/true,
                                            /*do_w2=*/true, /*barrier_after=*/1) != 0)
                  return -1;
                if (DispatchMoeExpertsW1(hit_slots, n_hit, /*barrier_after_last=*/1,
                                         /*scales_already_decoded=*/true) != 0)
                  return -1;
                if (DispatchMoeExpertsW2(hit_slots, n_hit, 1,
                                         /*scales_already_decoded=*/true) != 0)
                  return -1;
              } else {
                if (DispatchMoeV5E8m0Scales(hit_slots, n_hit, /*do_w1=*/true,
                                            /*do_w2=*/false, /*barrier_after=*/1) != 0)
                  return -1;
                if (DispatchMoeExpertsW1(hit_slots, n_hit, /*barrier_after_last=*/0,
                                         /*scales_already_decoded=*/true) != 0)
                  return -1;
                if (DispatchMoeV5E8m0Scales(hit_slots, n_hit, /*do_w1=*/false,
                                            /*do_w2=*/true, /*barrier_after=*/1) != 0)
                  return -1;
                if (DispatchMoeExpertsW2(hit_slots, n_hit, 1,
                                         /*scales_already_decoded=*/true) != 0)
                  return -1;
              }
            } else {
              if (DispatchMoeExpertsW1(hit_slots, n_hit, 1) != 0) return -1;
              if (DispatchMoeExpertsW2(hit_slots, n_hit, 1) != 0) return -1;
            }
            uint64_t hit_sig = 0;
            if (SubmitAsync(&hit_sig, /*device_only=*/true) != 0) return -1;
          }
          ObserveLayerOrDefer(moe_idx, h_lat_loc, top10, topk);

          const uint64_t t_io0 = NowUs();
          SlotDispatchInfo miss_slots[16];
          bool rf_done[16] = {};
          int rc = 0;
          if (ready_first_moe) {
            rc = ReadyFirstWaitDemand(demand_tags, n_demand_tags, miss_reqs,
                                      n_miss, miss_slots, rf_done);
          } else {
            uring_comps_scratch.clear();
            rc = enable_spec_prefetch
                     ? uring->WaitForTags(demand_tags, n_demand_tags,
                                          &uring_comps_scratch)
                     : uring->WaitCompletions(n_miss, &uring_comps_scratch);
            if (rc == 0) ProcessCqeCompletions(uring_comps_scratch);
          }
          perf.uring_wait_us += (NowUs() - t_io0);
          if (rc != 0) {
            SetDecodeError("uring wait failed rc=" + std::to_string(rc));
            return -1;
          }

          for (uint32_t i = 0; i < n_miss; ++i) {
            if (ready_first_moe && rf_done[i]) continue;
            const auto& mr = miss_reqs[i];
            uint8_t* dst_slot = slab_pool_host + SlotBaseOff(mr.slab_slot);
            if (!slab_direct_io_safe) {
              std::memcpy(dst_slot, fallback_bounce.SlotPtr(i), mr.slab_bytes);
            }
            nc16_expert_slab_hdr_t sh;
            std::memcpy(&sh, dst_slot, sizeof(sh));
            if (sh.magic != NC16_SLAB_MAGIC) {
              SetDecodeError("corrupt expert slab magic after O_DIRECT read");
              return -1;
            }
            slot_hdrs[static_cast<size_t>(mr.slab_slot)] = sh;
            SyncGpuSlotEntry(mr.item_id, mr.slab_slot, &sh);
            miss_slots[i] = {mr.slot_k, mr.slab_slot, mr.item_id, sh};
          }

          if (nc16_hal_batch_begin(hal) != 0) {
            SetDecodeError(std::string("batch_begin (Batch 2) failed: ") +
                           nc16_hal_last_error());
            return -1;
          }
          const bool miss_v5_predec = (IsV5Slab(miss_slots[0].hdr) && !ProfActive());
          if (miss_v5_predec) {
            if (n_miss <= 4u) {
              if (DispatchMoeV5E8m0Scales(miss_slots, n_miss, /*do_w1=*/true,
                                          /*do_w2=*/true, /*barrier_after=*/1,
                                          /*desc_bank=*/16u) != 0)
                return -1;
              if (DispatchMoeExpertsW1(miss_slots, n_miss, /*barrier_after_last=*/1,
                                       /*scales_already_decoded=*/true,
                                       /*desc_bank=*/16u) != 0)
                return -1;
              if (DispatchMoeExpertsW2(miss_slots, n_miss, 1,
                                       /*scales_already_decoded=*/true,
                                       /*desc_bank=*/16u) != 0)
                return -1;
            } else {
              if (DispatchMoeV5E8m0Scales(miss_slots, n_miss, /*do_w1=*/true,
                                          /*do_w2=*/false, /*barrier_after=*/1,
                                          /*desc_bank=*/16u) != 0)
                return -1;
              if (DispatchMoeExpertsW1(miss_slots, n_miss, /*barrier_after_last=*/0,
                                       /*scales_already_decoded=*/true,
                                       /*desc_bank=*/16u) != 0)
                return -1;
              if (DispatchMoeV5E8m0Scales(miss_slots, n_miss, /*do_w1=*/false,
                                          /*do_w2=*/true, /*barrier_after=*/1,
                                          /*desc_bank=*/16u) != 0)
                return -1;
              if (DispatchMoeExpertsW2(miss_slots, n_miss, 1,
                                       /*scales_already_decoded=*/true,
                                       /*desc_bank=*/16u) != 0)
                return -1;
            }
          } else {
            if (DispatchMoeExpertsW1(miss_slots, n_miss, 1, false, 16u) != 0)
              return -1;
            if (DispatchMoeExpertsW2(miss_slots, n_miss, 1, false, 16u) != 0)
              return -1;
          }
        } else {
          if (nc16_hal_batch_begin(hal) != 0) {
            SetDecodeError(std::string("batch_begin (CB-HitMerge) failed: ") +
                           nc16_hal_last_error());
            return -1;
          }
          if (n_hit > 0) {
            if (hit_v5_predec) {
              if (DispatchMoeV5E8m0Scales(hit_slots, n_hit, /*do_w1=*/true,
                                          /*do_w2=*/false, /*barrier_after=*/1) != 0)
                return -1;
              if (DispatchMoeExpertsW1(hit_slots, n_hit, /*barrier_after_last=*/0,
                                       /*scales_already_decoded=*/true) != 0)
                return -1;
              if (DispatchMoeV5E8m0Scales(hit_slots, n_hit, /*do_w1=*/false,
                                          /*do_w2=*/true, /*barrier_after=*/1) != 0)
                return -1;
              if (DispatchMoeExpertsW2(hit_slots, n_hit, 1,
                                       /*scales_already_decoded=*/true) != 0)
                return -1;
            } else {
              if (DispatchMoeExpertsW1(hit_slots, n_hit, 1) != 0) return -1;
              if (DispatchMoeExpertsW2(hit_slots, n_hit, 1) != 0) return -1;
            }
          }
        }
      } else {
        if (nc16_hal_batch_begin(hal) != 0) {
          SetDecodeError(std::string("batch_begin (Batch 1) failed: ") +
                         nc16_hal_last_error());
          return -1;
        }
        if (hit_v5_predec) {
          if (DispatchMoeV5E8m0Scales(hit_slots, n_hit, /*do_w1=*/true,
                                      /*do_w2=*/false, /*barrier_after=*/0) != 0)
            return -1;
          if (DispatchReadStreamsRmsNorm(b.attn_read_logit, b.attn_norm_w,
                                         ws.x_norm, 1) != 0)
            return -1;
          if (MaybeCaptureTap(TapSlotForSubIdx(b.sub_idx), 1) != 0) return -1;
          if (DispatchMoeExpertsW1(hit_slots, n_hit, /*barrier_after_last=*/0,
                                   /*scales_already_decoded=*/true) != 0)
            return -1;
          if (DispatchMoeV5E8m0Scales(hit_slots, n_hit, /*do_w1=*/false,
                                      /*do_w2=*/true, /*barrier_after=*/1) != 0)
            return -1;
          if (DispatchMoeExpertsW2(hit_slots, n_hit, /*barrier_after_last=*/0,
                                   /*scales_already_decoded=*/true) != 0)
            return -1;
        } else {
          if (n_hit > 0) {
            if (DispatchMoeExpertsW1(hit_slots, n_hit, /*barrier_after_last=*/0) != 0)
              return -1;
          }
          if (DispatchReadStreamsRmsNorm(b.attn_read_logit, b.attn_norm_w,
                                         ws.x_norm, 1) != 0)
            return -1;
          if (MaybeCaptureTap(TapSlotForSubIdx(b.sub_idx), 1) != 0) return -1;
          if (n_hit > 0) {
            if (DispatchMoeExpertsW2(hit_slots, n_hit, /*barrier_after_last=*/0) != 0)
              return -1;
          }
        }

        if (b.ltype == NC16_BLOCK_SHORTCUT_MOE_GDP) {
          if (DispatchGdpMixer(b, ws.x_norm, ws.upd) != 0) return -1;
        } else {
          if (DispatchDsaMixer(b, token_pos, ws.x_norm, ws.upd) != 0) return -1;
        }
        if (DispatchWriteStreams(b.attn_write_logit, b.attn_ret_logit, 1) != 0)
          return -1;
        if (RecordSharedExperts(b_idx, b) != 0) return -1;

        if (n_miss > 0) {
          uint64_t b1_sig = 0;
          if (SubmitAsync(&b1_sig, /*device_only=*/true) != 0) return -1;

          ObserveLayerOrDefer(moe_idx, h_lat_loc, top10, topk);

          const uint64_t t_io0 = NowUs();
          SlotDispatchInfo miss_slots[16];
          bool rf_done[16] = {};
          int rc = 0;
          if (ready_first_moe) {
            rc = ReadyFirstWaitDemand(demand_tags, n_demand_tags, miss_reqs,
                                      n_miss, miss_slots, rf_done);
          } else {
            uring_comps_scratch.clear();
            rc = enable_spec_prefetch
                     ? uring->WaitForTags(demand_tags, n_demand_tags,
                                          &uring_comps_scratch)
                     : uring->WaitCompletions(n_miss, &uring_comps_scratch);
            if (rc == 0) ProcessCqeCompletions(uring_comps_scratch);
          }
          perf.uring_wait_us += (NowUs() - t_io0);
          if (rc != 0) {
            SetDecodeError("uring wait failed rc=" + std::to_string(rc));
            return -1;
          }

          for (uint32_t i = 0; i < n_miss; ++i) {
            if (ready_first_moe && rf_done[i]) continue;
            const auto& mr = miss_reqs[i];
            uint8_t* dst_slot = slab_pool_host + SlotBaseOff(mr.slab_slot);
            if (!slab_direct_io_safe) {
              std::memcpy(dst_slot, fallback_bounce.SlotPtr(i), mr.slab_bytes);
            }
            nc16_expert_slab_hdr_t sh;
            std::memcpy(&sh, dst_slot, sizeof(sh));
            if (sh.magic != NC16_SLAB_MAGIC) {
              SetDecodeError("corrupt expert slab magic after O_DIRECT read");
              return -1;
            }
            slot_hdrs[static_cast<size_t>(mr.slab_slot)] = sh;
            SyncGpuSlotEntry(mr.item_id, mr.slab_slot, &sh);
            miss_slots[i] = {mr.slot_k, mr.slab_slot, mr.item_id, sh};
          }

          if (nc16_hal_batch_begin(hal) != 0) {
            SetDecodeError(std::string("batch_begin (Batch 2) failed: ") +
                           nc16_hal_last_error());
            return -1;
          }
          const bool miss_v5_predec = (IsV5Slab(miss_slots[0].hdr) && !ProfActive());
          if (miss_v5_predec) {
            if (n_miss <= 4u) {
              if (DispatchMoeV5E8m0Scales(miss_slots, n_miss, /*do_w1=*/true,
                                          /*do_w2=*/true, /*barrier_after=*/1,
                                          /*desc_bank=*/16u) != 0)
                return -1;
              if (DispatchMoeExpertsW1(miss_slots, n_miss, /*barrier_after_last=*/1,
                                       /*scales_already_decoded=*/true,
                                       /*desc_bank=*/16u) != 0)
                return -1;
              if (DispatchMoeExpertsW2(miss_slots, n_miss, 1,
                                       /*scales_already_decoded=*/true,
                                       /*desc_bank=*/16u) != 0)
                return -1;
            } else {
              if (DispatchMoeV5E8m0Scales(miss_slots, n_miss, /*do_w1=*/true,
                                          /*do_w2=*/false, /*barrier_after=*/1,
                                          /*desc_bank=*/16u) != 0)
                return -1;
              if (DispatchMoeExpertsW1(miss_slots, n_miss, /*barrier_after_last=*/0,
                                       /*scales_already_decoded=*/true,
                                       /*desc_bank=*/16u) != 0)
                return -1;
              if (DispatchMoeV5E8m0Scales(miss_slots, n_miss, /*do_w1=*/false,
                                          /*do_w2=*/true, /*barrier_after=*/1,
                                          /*desc_bank=*/16u) != 0)
                return -1;
              if (DispatchMoeExpertsW2(miss_slots, n_miss, 1,
                                       /*scales_already_decoded=*/true,
                                       /*desc_bank=*/16u) != 0)
                return -1;
            }
          } else {
            if (DispatchMoeExpertsW1(miss_slots, n_miss, 1, false, 16u) != 0)
              return -1;
            if (DispatchMoeExpertsW2(miss_slots, n_miss, 1, false, 16u) != 0)
              return -1;
          }
        }
      }
    }

    // 6. Merge routed + shared + write_streams + optional abliterate
    if (RecordMoeMergeAndWrite(b_idx, b, abliterate) != 0) return -1;

    // 7. Pipeline subsequent non-MoE blocks + next MoE Step A (or lm_head)!
    uint32_t next_i = b_idx + 1;
    if (chain_tail) {
      while (next_i < blocks.size() &&
             (blocks[next_i].ltype == NC16_BLOCK_MLP ||
              blocks[next_i].ltype == NC16_BLOCK_LINEAR_ATTN)) {
        if (RecordNonMoeBlock(next_i, blocks[next_i], abliterate) != 0)
          return -1;
        next_i++;
      }
      if (next_i < blocks.size()) {
        if (RecordMoeStepA(next_i, blocks[next_i]) != 0) return -1;
      } else {
        if (RecordFinalReadoutAndLmHead(mode, cs_margin, out_used_cs,
                                        out_used_pen) != 0)
          return -1;
      }
    }
    if (out_next_moe_idx) *out_next_moe_idx = next_i;
    int sub_rc = SubmitAsync(out_sig);
    if (sub_rc != 0) return sub_rc;

    // Immediately pre-launch CB-MS for next MoE block (chained behind out_sig!)
    // so GPU starts Mixer+Shared at t=0 when Step A finishes (ZERO GPU bubble!).
    if (chain_tail && next_i < blocks.size() &&
        CanPrelaunchMoeMixerShared(next_i, token_pos)) {
      if (PrelaunchMoeMixerShared(next_i, token_pos) != 0) return -1;
      if (out_next_ms_prelaunched) *out_next_ms_prelaunched = true;
    }

    // When n_miss == 0, overlap RLS observation right after GPU submit!
    if (n_miss == 0) {
      ObserveLayerOrDefer(moe_idx, h_lat_loc, top10, topk);
    }
    return 0;
  }

  // ==========================================================================
  // Batched K-Token (K in 2..16) 100% Bit-Exact GPU Verify Path (--suffix-spec)
  // Uses #884 verify_k (v3) / #893 tans_v5 (v5) + #896 Penumbra lm_head +
  // #878 Stage-2 mid-layer causal prefix truncation + 0.0-ULP GDP rollback!
  // ==========================================================================

  int VkDispatchReadStreamsRmsNorm(uint32_t k_cur,
                                   const nc16_buf_slice_t& read_logit,
                                   const nc16_buf_slice_t& norm_w,
                                   const nc16_buf_slice_t& out_vk,
                                   int barrier_after) {
    const uint64_t st_stride = 3ULL * static_cast<uint64_t>(dim) * 4ULL;
    const uint64_t out_stride = static_cast<uint64_t>(dim) * 4ULL;
    const uint64_t sc[2] = {dim, F32ToU64(rms_eps)};
    for (uint32_t t = 0; t < k_cur; ++t) {
      void* const bufs[4] = {vk_ws_buf, param_f32_buf, dense_buf, vk_ws_buf};
      const uint64_t offs[4] = {vk.streams.off + t * st_stride, read_logit.off,
                                norm_w.off, out_vk.off + t * out_stride};
      const uint64_t lens[4] = {st_stride, read_logit.len, norm_w.len,
                                out_stride};
      const int bar = (t + 1u == k_cur) ? barrier_after : 0;
      if (Dispatch(kernels.read_streams_rmsnorm, 1, 1, 1, sc, 2, bufs, offs,
                   lens, 4, bar) != 0)
        return -1;
    }
    return 0;
  }

  int VkDispatchWriteStreams(uint32_t k_cur,
                             const nc16_buf_slice_t& write_logit,
                             const nc16_buf_slice_t& ret_logit,
                             int barrier_after) {
    const uint32_t gx = (dim + 255u) / 256u;
    const uint64_t st_stride = 3ULL * static_cast<uint64_t>(dim) * 4ULL;
    const uint64_t upd_stride = static_cast<uint64_t>(dim) * 4ULL;
    const uint64_t sc[1] = {dim};
    for (uint32_t t = 0; t < k_cur; ++t) {
      void* const bufs[4] = {vk_ws_buf, vk_ws_buf, param_f32_buf, param_f32_buf};
      const uint64_t offs[4] = {vk.streams.off + t * st_stride,
                                vk.upd.off + t * upd_stride, write_logit.off,
                                ret_logit.off};
      const uint64_t lens[4] = {st_stride, upd_stride, write_logit.len,
                                ret_logit.len};
      const int bar = (t + 1u == k_cur) ? barrier_after : 0;
      if (Dispatch(kernels.write_streams, gx, 1, 1, sc, 1, bufs, offs, lens, 4,
                   bar) != 0)
        return -1;
    }
    return 0;
  }

  // `abliterate` = steer_mode (0=OFF, 1=FALSE_REFUSAL_ONLY, 2=FULL_SUPPRESS).
  // NCAB v2 fix: ONE batched launch for all K verify tokens instead of k_cur
  // separate launches (v1 issued k_cur separate (3,1,1) dispatches).
  int VkDispatchMaybeAbliterate(uint32_t k_cur, const nc16_block_desc_t& b,
                                int32_t abliterate) {
    if (!abliterate || !ablit_buf || k_cur == 0) {
      return 0;
    }
    const uint64_t st_stride = 3ULL * static_cast<uint64_t>(dim) * 4ULL;
    if (b.ablit_v2 && kernels.abliterate_v2 && b.ablit_det_slice.len != 0 &&
        b.ablit_basis_slice.len != 0 && b.ablit_anchor_slice.len != 0) {
      const uint64_t sc[11] = {
          dim,
          static_cast<uint64_t>(b.ablit_rank),
          I32ToU64(abliterate),
          I32ToU64(b.ablit_norm_preserve_v2 ? 1 : 0),
          F32ToU64(b.ablit_tau_ref),
          F32ToU64(b.ablit_tau_harm),
          F32ToU64(b.ablit_alpha_v2),
          F32ToU64(b.ablit_ramp),
          F32ToU64(b.ablit_read_w[0]),
          F32ToU64(b.ablit_read_w[1]),
          F32ToU64(b.ablit_read_w[2]),
      };
      void* const bufs[4] = {vk_ws_buf, ablit_buf, ablit_buf, ablit_buf};
      const uint64_t offs[4] = {vk.streams.off, b.ablit_det_slice.off,
                                b.ablit_basis_slice.off,
                                b.ablit_anchor_slice.off};
      const uint64_t lens[4] = {st_stride * k_cur, b.ablit_det_slice.len,
                                b.ablit_basis_slice.len,
                                b.ablit_anchor_slice.len};
      return Dispatch(kernels.abliterate_v2, 1, k_cur, 1, sc, 11, bufs, offs,
                      lens, 4, 1);
    }
    if (b.ablit_rank <= 0 || b.ablit_slice.len == 0) {
      return 0;
    }
    const uint64_t sc[6] = {dim,
                            static_cast<uint64_t>(b.ablit_rank),
                            I32ToU64(1),
                            I32ToU64(ablit_norm_preserve ? 1 : 0),
                            F32ToU64(ablit_alpha),
                            F32ToU64(ablit_tau)};
    void* const bufs[2] = {vk_ws_buf, ablit_buf};
    const uint64_t offs[2] = {vk.streams.off, b.ablit_slice.off};
    const uint64_t lens[2] = {st_stride * k_cur, b.ablit_slice.len};
    return Dispatch(kernels.abliterate, 3, k_cur, 1, sc, 6, bufs, offs, lens,
                    2, 1);
  }

  int VkDispatchGdpStepSeq(int32_t gdp_idx, const nc16_block_desc_t& b,
                           uint32_t n_steps) {
    const auto& go = gdp_offs[gdp_idx];
    const uint64_t gate_s = 1536ULL * 4ULL;
    const uint64_t v_s = 4608ULL * 4ULL;
    const uint64_t k_s = 9216ULL * 4ULL;
    const uint64_t q_s = 3072ULL * 4ULL;
    const uint64_t beta_s = 72ULL * 4ULL;
    const uint64_t dec_s = 24ULL * 4ULL;
    const uint64_t y_s = 1536ULL * 4ULL;
    for (uint32_t t = 0; t < n_steps; ++t) {
      void* const bufs[17] = {
          vk_ws_buf,     vk_ws_buf,     vk_ws_buf,     vk_ws_buf,
          vk_ws_buf,     vk_ws_buf,     dense_buf,     dense_buf,
          dense_buf,     gdp_state_buf, gdp_state_buf, gdp_state_buf,
          param_f32_buf, param_f32_buf, dense_buf,     gdp_state_buf,
          vk_ws_buf};
      const uint64_t offs[17] = {
          vk.gdp_gate[gdp_idx].off + t * gate_s,
          vk.gdp_v[gdp_idx].off + t * v_s,
          vk.gdp_k[gdp_idx].off + t * k_s,
          vk.gdp_q[gdp_idx].off + t * q_s,
          vk.gdp_beta[gdp_idx].off + t * beta_s,
          vk.gdp_decay[gdp_idx].off + t * dec_s,
          b.gdp_v_conv1d.off,
          b.gdp_k_conv1d.off,
          b.gdp_q_conv1d.off,
          go.cv.off,
          go.ck.off,
          go.cq.off,
          b.gdp_a_log.off,
          b.gdp_dt_bias.off,
          b.gdp_o_norm.off,
          go.s.off,
          vk.gdp_y.off + t * y_s};
      const uint64_t lens[17] = {
          gate_s,           v_s,              k_s,
          q_s,              beta_s,           dec_s,
          b.gdp_v_conv1d.len, b.gdp_k_conv1d.len, b.gdp_q_conv1d.len,
          go.cv.len,        go.ck.len,        go.cq.len,
          b.gdp_a_log.len,  b.gdp_dt_bias.len, b.gdp_o_norm.len,
          go.s.len,         y_s};
      if (Dispatch(kernels.gdp_step, 24, 1, 1, nullptr, 0, bufs, offs, lens, 17,
                   1) != 0)
        return -1;
    }
    return 0;
  }

  int VkDispatchGdpMixer(uint32_t k_cur, const nc16_block_desc_t& b,
                         const nc16_buf_slice_t& x_vk,
                         const nc16_buf_slice_t& upd_vk) {
    const int32_t gi = b.gdp_idx;
    const uint64_t x_len = static_cast<uint64_t>(k_cur) * dim * 4ULL;
    // Batched 6-way in-proj directly into per-layer vk.gdp_*[gi] (also serves
    // as zero-copy rollback replay cache if verification rejects early!).
    // When v5 unified K-split is enabled, pack all 6 partials inside existing
    // vk.zskip_partial (246 KiB*K <= 384 KiB*K) -> 0.0 ULP == K=1 + 1008 WGs!
    if (HasVkV5KsplitKernel() && vk_ws_buf && v5_ks_enabled) {
      const nc16_dense_lin_desc_t* ds[6] = {&b.gdp_w_decay, &b.gdp_w_beta,
                                            &b.gdp_wo_gate, &b.gdp_wq,
                                            &b.gdp_wv,      &b.gdp_wk};
      const nc16_buf_slice_t ys[6] = {vk.gdp_decay[gi], vk.gdp_beta[gi],
                                      vk.gdp_gate[gi],  vk.gdp_q[gi],
                                      vk.gdp_v[gi],     vk.gdp_k[gi]};
      const uint64_t y_lens[6] = {k_cur * 24ULL * 4ULL,   k_cur * 72ULL * 4ULL,
                                  k_cur * 1536ULL * 4ULL, k_cur * 3072ULL * 4ULL,
                                  k_cur * 4608ULL * 4ULL, k_cur * 9216ULL * 4ULL};
      const V5KsEntry* kss[6];
      uint64_t p_off[6] = {};
      uint64_t p_len[6] = {};
      uint64_t p_cur = vk.zskip_partial.off;
      const uint64_t p_end = vk.zskip_partial.off + vk.zskip_partial.len;
      bool all_fit = true;
      for (int i = 0; i < 6; ++i) {
        kss[i] = FindV5Ksplit(*ds[i]);
        if (kss[i]) {
          p_len[i] = static_cast<uint64_t>(k_cur) *
                     static_cast<uint64_t>(kss[i]->k_split) *
                     static_cast<uint64_t>(ds[i]->n_out) * 4ULL;
          p_off[i] = p_cur;
          p_cur = nc16_align_up(p_cur + p_len[i], 256ULL);
          if (p_cur > p_end) all_fit = false;
        }
      }
      if (all_fit && (kss[0] || kss[1] || kss[2] || kss[3] || kss[4] || kss[5])) {
        int last_ks = -1;
        for (int i = 0; i < 6; ++i) {
          if (kss[i]) last_ks = i;
        }
        for (int i = 0; i < 6; ++i) {
          const int bar = (i == 5) ? 1 : 0;
          if (kss[i]) {
            if (DispatchV5KsplitStage1Ex(*ds[i], *kss[i], vk_ws_buf, p_off[i],
                                         p_len[i], vk_ws_buf, x_vk.off, x_len,
                                         k_cur, bar) != 0)
              return -1;
          } else {
            if (DispatchDenseLinearEx(*ds[i], vk_ws_buf, x_vk.off, x_len,
                                      vk_ws_buf, ys[i].off, y_lens[i], k_cur, 0,
                                      bar) != 0)
              return -1;
          }
        }
        for (int i = 0; i < 6; ++i) {
          if (kss[i]) {
            if (DispatchV5KsplitStage2Ex(*ds[i], *kss[i], vk_ws_buf, p_off[i],
                                         p_len[i], vk_ws_buf, ys[i].off,
                                         y_lens[i], k_cur, 0,
                                         (i == last_ks) ? 1 : 0) != 0)
              return -1;
          }
        }
        if (VkDispatchGdpStepSeq(gi, b, k_cur) != 0) return -1;
        return DispatchDenseLinearEx(b.gdp_wo, vk_ws_buf, vk.gdp_y.off,
                                     k_cur * 1536ULL * 4ULL, vk_ws_buf,
                                     upd_vk.off,
                                     k_cur * static_cast<uint64_t>(dim) * 4ULL,
                                     k_cur, 0, 1);
      }
    }
    if (DispatchDenseLinearEx(b.gdp_wo_gate, vk_ws_buf, x_vk.off, x_len,
                              vk_ws_buf, vk.gdp_gate[gi].off,
                              k_cur * 1536ULL * 4ULL, k_cur, 0, 0) != 0)
      return -1;
    if (DispatchDenseLinearEx(b.gdp_wv, vk_ws_buf, x_vk.off, x_len, vk_ws_buf,
                              vk.gdp_v[gi].off, k_cur * 4608ULL * 4ULL, k_cur,
                              0, 0) != 0)
      return -1;
    if (DispatchDenseLinearEx(b.gdp_wk, vk_ws_buf, x_vk.off, x_len, vk_ws_buf,
                              vk.gdp_k[gi].off, k_cur * 9216ULL * 4ULL, k_cur,
                              0, 0) != 0)
      return -1;
    if (DispatchDenseLinearEx(b.gdp_wq, vk_ws_buf, x_vk.off, x_len, vk_ws_buf,
                              vk.gdp_q[gi].off, k_cur * 3072ULL * 4ULL, k_cur,
                              0, 0) != 0)
      return -1;
    if (DispatchDenseLinearEx(b.gdp_w_beta, vk_ws_buf, x_vk.off, x_len,
                              vk_ws_buf, vk.gdp_beta[gi].off,
                              k_cur * 72ULL * 4ULL, k_cur, 0, 0) != 0)
      return -1;
    if (DispatchDenseLinearEx(b.gdp_w_decay, vk_ws_buf, x_vk.off, x_len,
                              vk_ws_buf, vk.gdp_decay[gi].off,
                              k_cur * 24ULL * 4ULL, k_cur, 0, 1) != 0)
      return -1;

    if (VkDispatchGdpStepSeq(gi, b, k_cur) != 0) return -1;

    return DispatchDenseLinearEx(b.gdp_wo, vk_ws_buf, vk.gdp_y.off,
                                 k_cur * 1536ULL * 4ULL, vk_ws_buf, upd_vk.off,
                                 k_cur * static_cast<uint64_t>(dim) * 4ULL,
                                 k_cur, 0, 1);
  }

  int VkDispatchDsaMixer(uint32_t k_cur, const nc16_block_desc_t& b,
                         int32_t token_pos_start, const nc16_buf_slice_t& x_vk,
                         const nc16_buf_slice_t& upd_vk) {
    const uint64_t x_len = static_cast<uint64_t>(k_cur) * dim * 4ULL;
    bool dsa_ks_done = false;
    if (HasVkV5KsplitKernel() && vk_ws_buf && v5_ks_enabled) {
      const nc16_dense_lin_desc_t* ds[3] = {&b.dsa_wk, &b.dsa_wv, &b.dsa_wq};
      const nc16_buf_slice_t ys[3] = {vk.dsa_k, vk.dsa_v, vk.dsa_q};
      const uint64_t y_lens[3] = {k_cur * 256ULL * 4ULL, k_cur * 256ULL * 4ULL,
                                  k_cur * 4096ULL * 4ULL};
      const V5KsEntry* kss[3];
      uint64_t p_off[3] = {}, p_len[3] = {};
      uint64_t p_cur = vk.zskip_partial.off;
      const uint64_t p_end = vk.zskip_partial.off + vk.zskip_partial.len;
      bool all_fit = true;
      int last_ks = -1;
      for (int i = 0; i < 3; ++i) {
        kss[i] = FindV5Ksplit(*ds[i]);
        if (kss[i]) {
          last_ks = i;
          p_len[i] = static_cast<uint64_t>(k_cur) *
                     static_cast<uint64_t>(kss[i]->k_split) *
                     static_cast<uint64_t>(ds[i]->n_out) * 4ULL;
          p_off[i] = p_cur;
          p_cur = nc16_align_up(p_cur + p_len[i], 256ULL);
          if (p_cur > p_end) all_fit = false;
        }
      }
      if (all_fit && last_ks >= 0) {
        for (int i = 0; i < 3; ++i) {
          const int bar = (i == 2) ? 1 : 0;
          if (kss[i]) {
            if (DispatchV5KsplitStage1Ex(*ds[i], *kss[i], vk_ws_buf, p_off[i],
                                         p_len[i], vk_ws_buf, x_vk.off, x_len,
                                         k_cur, bar) != 0)
              return -1;
          } else {
            if (DispatchDenseLinearEx(*ds[i], vk_ws_buf, x_vk.off, x_len,
                                      vk_ws_buf, ys[i].off, y_lens[i], k_cur, 0,
                                      bar) != 0)
              return -1;
          }
        }
        for (int i = 0; i < 3; ++i) {
          if (kss[i]) {
            if (DispatchV5KsplitStage2Ex(*ds[i], *kss[i], vk_ws_buf, p_off[i],
                                         p_len[i], vk_ws_buf, ys[i].off,
                                         y_lens[i], k_cur, 0,
                                         (i == last_ks) ? 1 : 0) != 0)
              return -1;
          }
        }
        dsa_ks_done = true;
      }
    }
    if (!dsa_ks_done) {
      if (DispatchDenseLinearEx(b.dsa_wq, vk_ws_buf, x_vk.off, x_len, vk_ws_buf,
                                vk.dsa_q.off, k_cur * 4096ULL * 4ULL, k_cur, 0,
                                0) != 0)
        return -1;
      if (DispatchDenseLinearEx(b.dsa_wk, vk_ws_buf, x_vk.off, x_len, vk_ws_buf,
                                vk.dsa_k.off, k_cur * 256ULL * 4ULL, k_cur, 0,
                                0) != 0)
        return -1;
      if (DispatchDenseLinearEx(b.dsa_wv, vk_ws_buf, x_vk.off, x_len, vk_ws_buf,
                                vk.dsa_v.off, k_cur * 256ULL * 4ULL, k_cur, 0,
                                1) != 0)
        return -1;
    }

    const int32_t dsa_idx = b.dsa_idx;
    const uint32_t n_total_end =
        static_cast<uint32_t>(token_pos_start) + k_cur;
    const uint64_t hk_off = DsaHotKOff(dsa_idx);
    const uint64_t hv_off = DsaHotVOff(dsa_idx);
    const uint64_t layer_bytes = DsaLayerBytes();

    if (n_total_end <= dsa_topk && n_total_end <= max_hot_kv_tokens &&
        kernels.dsa_kv_append_bf16 != nullptr) {
      // Snapshot pre-write hot KV slots for 0-ULP 8-layer DSA rollback!
      if (dsa_hot_kv_host) {
        const uint64_t layer_floats =
            static_cast<uint64_t>(max_hot_kv_tokens) * 256ULL;
        const float* hot_k_l =
            dsa_hot_kv_host +
            (static_cast<uint64_t>(dsa_idx) * 2ULL) * layer_floats;
        const float* hot_v_l =
            dsa_hot_kv_host +
            (static_cast<uint64_t>(dsa_idx) * 2ULL + 1ULL) * layer_floats;
        for (uint32_t t = 0; t < k_cur; ++t) {
          const uint32_t tp_u = static_cast<uint32_t>(token_pos_start) + t;
          dsa_kv_rollback.SaveBeforeWrite(
              static_cast<uint32_t>(dsa_idx), t, tp_u,
              hot_k_l + static_cast<uint64_t>(tp_u) * 256ULL,
              hot_v_l + static_cast<uint64_t>(tp_u) * 256ULL);
        }
      }
      // Strictly causal GPU append + decode for t = 0..k_cur-1 (0 waits!)
      for (uint32_t t = 0; t < k_cur; ++t) {
        const int32_t tp = token_pos_start + static_cast<int32_t>(t);
        const uint32_t n_tot = static_cast<uint32_t>(tp + 1);
        const uint64_t app_sc[2] = {static_cast<uint64_t>(tp),
                                    static_cast<uint64_t>(max_hot_kv_tokens)};
        void* const app_bufs[4] = {vk_ws_buf, vk_ws_buf, dsa_hot_kv_buf,
                                   dsa_hot_kv_buf};
        const uint64_t app_offs[4] = {vk.dsa_k.off + t * 256ULL * 4ULL,
                                      vk.dsa_v.off + t * 256ULL * 4ULL, hk_off,
                                      hv_off};
        const uint64_t app_lens[4] = {256ULL * 4ULL, 256ULL * 4ULL, layer_bytes,
                                      layer_bytes};
        if (Dispatch(kernels.dsa_kv_append_bf16, 1, 1, 1, app_sc, 2, app_bufs,
                     app_offs, app_lens, 4, 1) != 0)
          return -1;

        const uint64_t n_ctx_bytes = static_cast<uint64_t>(n_tot) * 256ULL * 4ULL;
        const uint64_t dec_sc[1] = {static_cast<uint64_t>(n_tot)};
        void* const dec_bufs[4] = {vk_ws_buf, dsa_hot_kv_buf, dsa_hot_kv_buf,
                                   vk_ws_buf};
        const uint64_t dec_offs[4] = {vk.dsa_q.off + t * 4096ULL * 4ULL, hk_off,
                                      hv_off, vk.dsa_o.off + t * 4096ULL * 4ULL};
        const uint64_t dec_lens[4] = {4096ULL * 4ULL, n_ctx_bytes, n_ctx_bytes,
                                      4096ULL * 4ULL};
        if (Dispatch(kernels.dsa_decode, 16, 1, 1, dec_sc, 1, dec_bufs,
                     dec_offs, dec_lens, 4, 1) != 0)
          return -1;

        vk_pending_dsa_kv.push_back({dsa_idx, tp, tp, t});
      }
      return DispatchDenseLinearEx(b.dsa_wo, vk_ws_buf, vk.dsa_o.off,
                                   k_cur * 4096ULL * 4ULL, vk_ws_buf,
                                   upd_vk.off,
                                   k_cur * static_cast<uint64_t>(dim) * 4ULL,
                                   k_cur, 0, 1);
    }

    // Long-context causal path (> dsa_topk): sync, populate hot ring & gather
    // per token t without committing cold kv_pager until verify_commit!
    uint64_t sig = 0;
    if (SubmitAsync(&sig) != 0) return -1;
    if (WaitSignal(sig) != 0) return -1;

    const uint64_t layer_floats =
        static_cast<uint64_t>(max_hot_kv_tokens) * 256ULL;
    float* hot_k_layer =
        dsa_hot_kv_host + (static_cast<uint64_t>(dsa_idx) * 2ULL) * layer_floats;
    float* hot_v_layer = dsa_hot_kv_host +
                         (static_cast<uint64_t>(dsa_idx) * 2ULL + 1ULL) * layer_floats;
    const float* k_all = VkF32(vk.dsa_k);
    const float* v_all = VkF32(vk.dsa_v);

    for (uint32_t t = 0; t < k_cur; ++t) {
      const int32_t tp = token_pos_start + static_cast<int32_t>(t);
      const uint32_t n_total = static_cast<uint32_t>(tp + 1);
      const uint32_t sp = static_cast<uint32_t>(tp) % max_hot_kv_tokens;
      float* k_dst = hot_k_layer + static_cast<uint64_t>(sp) * 256ULL;
      float* v_dst = hot_v_layer + static_cast<uint64_t>(sp) * 256ULL;
      dsa_kv_rollback.SaveBeforeWrite(static_cast<uint32_t>(dsa_idx), t, sp,
                                      k_dst, v_dst);
      for (int i = 0; i < 256; ++i) {
        k_dst[i] = Bf16RoundF32(k_all[t * 256u + i]);
        v_dst[i] = Bf16RoundF32(v_all[t * 256u + i]);
      }
      vk_pending_dsa_kv.push_back({dsa_idx, tp, static_cast<int32_t>(sp), t});

      const uint32_t n_ctx = std::min(n_total, dsa_topk);
      const uint32_t start = n_total - n_ctx;
      float* k_ctx = WsF32(ws.dsa_k_ctx);
      float* v_ctx = WsF32(ws.dsa_v_ctx);
      std::vector<uint32_t> cold_tokens;
      std::vector<uint32_t> cold_slots;
      for (uint32_t j = 0; j < n_ctx; ++j) {
        const uint32_t pos_j = start + j;
        if (n_total - pos_j <= max_hot_kv_tokens) {
          const uint32_t sp_j = pos_j % max_hot_kv_tokens;
          std::memcpy(k_ctx + static_cast<uint64_t>(j) * 256ULL,
                      hot_k_layer + static_cast<uint64_t>(sp_j) * 256ULL,
                      256 * sizeof(float));
          std::memcpy(v_ctx + static_cast<uint64_t>(j) * 256ULL,
                      hot_v_layer + static_cast<uint64_t>(sp_j) * 256ULL,
                      256 * sizeof(float));
        } else if (kv_pager) {
          cold_tokens.push_back(pos_j);
          cold_slots.push_back(j);
        }
      }
      if (!cold_tokens.empty() && kv_pager) {
        const size_t n_cold = cold_tokens.size();
        if (dsa_page_tmp.size() < n_cold * 512ULL) {
          dsa_page_tmp.resize(n_cold * 512ULL);
        }
        if (kv_pager->GatherTopKTokens(static_cast<uint32_t>(dsa_idx),
                                       cold_tokens.data(),
                                       static_cast<uint32_t>(n_cold),
                                       dsa_page_tmp.data()) != 0) {
          SetDecodeError("vk kv_pager->GatherTopKTokens failed");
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
        SetDecodeError(nc16_hal_last_error());
        return -1;
      }
      const uint64_t n_ctx_bytes = static_cast<uint64_t>(n_ctx) * 256ULL * 4ULL;
      const uint64_t dec_sc[1] = {static_cast<uint64_t>(n_ctx)};
      void* const dec_bufs[4] = {vk_ws_buf, ws_buf, ws_buf, vk_ws_buf};
      const uint64_t dec_offs[4] = {vk.dsa_q.off + t * 4096ULL * 4ULL,
                                    ws.dsa_k_ctx.off, ws.dsa_v_ctx.off,
                                    vk.dsa_o.off + t * 4096ULL * 4ULL};
      const uint64_t dec_lens[4] = {4096ULL * 4ULL, n_ctx_bytes, n_ctx_bytes,
                                    4096ULL * 4ULL};
      if (Dispatch(kernels.dsa_decode, 16, 1, 1, dec_sc, 1, dec_bufs, dec_offs,
                   dec_lens, 4, 1) != 0)
        return -1;
      uint64_t s_t = 0;
      if (SubmitAsync(&s_t) != 0) return -1;
      if (WaitSignal(s_t) != 0) return -1;
    }

    if (nc16_hal_batch_begin(hal) != 0) {
      SetDecodeError(nc16_hal_last_error());
      return -1;
    }
    return DispatchDenseLinearEx(b.dsa_wo, vk_ws_buf, vk.dsa_o.off,
                                 k_cur * 4096ULL * 4ULL, vk_ws_buf, upd_vk.off,
                                 k_cur * static_cast<uint64_t>(dim) * 4ULL,
                                 k_cur, 0, 1);
  }

  int VkRecordNonMoeBlock(uint32_t k_cur, const nc16_block_desc_t& b,
                          int32_t abliterate) {
    if (b.ltype == NC16_BLOCK_MLP) {
      if (VkDispatchReadStreamsRmsNorm(k_cur, b.ffn_read_logit, b.ffn_norm_w,
                                       vk.x_norm, 1) != 0)
        return -1;
      const bool fuse_relu =
          (b.mlp_w1.codec == NC16_CODEC_BF16_SHIFT_K2 &&
           (kernels.vk_bf16_v5_k4 || kernels.vk_bf16_v5_k8 ||
            kernels.vk_bf16_v5_k16) &&
           fabsf(clamp_relu2 - 16.0f) < 1e-6f);
      if (fuse_relu) {
        if (DispatchDenseLinearEx(
                b.mlp_w1, vk_ws_buf, vk.x_norm.off,
                static_cast<uint64_t>(k_cur) * dim * 4ULL, vk_ws_buf,
                vk.mlp_a.off,
                static_cast<uint64_t>(k_cur) * dense_ffn_dim * 4ULL, k_cur, 3,
                1) != 0)
          return -1;
      } else {
        if (DispatchDenseLinearEx(
                b.mlp_w1, vk_ws_buf, vk.x_norm.off,
                static_cast<uint64_t>(k_cur) * dim * 4ULL, vk_ws_buf,
                vk.mlp_z.off,
                static_cast<uint64_t>(k_cur) * dense_ffn_dim * 4ULL, k_cur, 0,
                1) != 0)
          return -1;
        const uint32_t gx = (dense_ffn_dim + 255u) / 256u;
        const uint64_t sc[2] = {dense_ffn_dim, F32ToU64(clamp_relu2)};
        const uint64_t stride = static_cast<uint64_t>(dense_ffn_dim) * 4ULL;
        for (uint32_t t = 0; t < k_cur; ++t) {
          void* const bufs[2] = {vk_ws_buf, vk_ws_buf};
          const uint64_t offs[2] = {vk.mlp_z.off + t * stride,
                                    vk.mlp_a.off + t * stride};
          const uint64_t lens[2] = {stride, stride};
          const int bar = (t + 1u == k_cur) ? 1 : 0;
          if (Dispatch(kernels.clamped_relu2, gx, 1, 1, sc, 2, bufs, offs, lens,
                       2, bar) != 0)
            return -1;
        }
      }
      if (DispatchDenseLinearEx(
              b.mlp_w2, vk_ws_buf, vk.mlp_a.off,
              static_cast<uint64_t>(k_cur) * dense_ffn_dim * 4ULL, vk_ws_buf,
              vk.upd.off, static_cast<uint64_t>(k_cur) * dim * 4ULL, k_cur, 0,
              1) != 0)
        return -1;
      if (VkDispatchWriteStreams(k_cur, b.ffn_write_logit, b.ffn_ret_logit,
                                 1) != 0)
        return -1;
      return VkDispatchMaybeAbliterate(k_cur, b, abliterate);
    } else if (b.ltype == NC16_BLOCK_LINEAR_ATTN) {
      if (VkDispatchReadStreamsRmsNorm(k_cur, b.attn_read_logit, b.attn_norm_w,
                                       vk.x_norm, 1) != 0)
        return -1;
      if (VkDispatchGdpMixer(k_cur, b, vk.x_norm, vk.upd) != 0) return -1;
      if (VkDispatchWriteStreams(k_cur, b.attn_write_logit, b.attn_ret_logit,
                                 1) != 0)
        return -1;
      return VkDispatchMaybeAbliterate(k_cur, b, abliterate);
    }
    SetDecodeError("VkRecordNonMoeBlock called on MoE block");
    return -1;
  }

  int VkRecordMoeStepA(uint32_t k_cur, const nc16_block_desc_t& b) {
    if (VkDispatchReadStreamsRmsNorm(k_cur, b.moe_read_logit, b.moe_pre_norm_w,
                                     vk.routed_in, 1) != 0)
      return -1;
    const uint64_t rin_len = static_cast<uint64_t>(k_cur) * dim * 4ULL;
    if (HasVkV5KsplitKernel() && vk_ws_buf && v5_ks_enabled) {
      const V5KsEntry* ks_g = FindV5Ksplit(b.moe_gate);
      const V5KsEntry* ks_d = FindV5Ksplit(b.moe_down_proj);
      if (ks_g && ks_d) {
        const uint64_t pg_len = static_cast<uint64_t>(k_cur) * ks_g->k_split *
                                b.moe_gate.n_out * 4ULL;
        const uint64_t pd_off =
            nc16_align_up(vk.zskip_partial.off + pg_len, 256ULL);
        const uint64_t pd_len = static_cast<uint64_t>(k_cur) * ks_d->k_split *
                                b.moe_down_proj.n_out * 4ULL;
        if (pd_off + pd_len <= vk.zskip_partial.off + vk.zskip_partial.len) {
          if (DispatchV5KsplitStage1Ex(b.moe_gate, *ks_g, vk_ws_buf,
                                       vk.zskip_partial.off, pg_len, vk_ws_buf,
                                       vk.routed_in.off, rin_len, k_cur, 0) != 0)
            return -1;
          if (DispatchV5KsplitStage1Ex(b.moe_down_proj, *ks_d, vk_ws_buf,
                                       pd_off, pd_len, vk_ws_buf,
                                       vk.routed_in.off, rin_len, k_cur, 1) != 0)
            return -1;
          if (DispatchV5KsplitStage2Ex(
                  b.moe_gate, *ks_g, vk_ws_buf, vk.zskip_partial.off, pg_len,
                  vk_ws_buf, vk.router_logits.off,
                  static_cast<uint64_t>(k_cur) * n_experts * 4ULL, k_cur, 0,
                  0) != 0)
            return -1;
          return DispatchV5KsplitStage2Ex(
              b.moe_down_proj, *ks_d, vk_ws_buf, pd_off, pd_len, vk_ws_buf,
              vk.h_lat.off,
              static_cast<uint64_t>(k_cur) * expert_latent_dim * 4ULL, k_cur, 0,
              1);
        }
      }
    }
    if (DispatchDenseLinearEx(b.moe_gate, vk_ws_buf, vk.routed_in.off, rin_len,
                              vk_ws_buf, vk.router_logits.off,
                              static_cast<uint64_t>(k_cur) * n_experts * 4ULL,
                              k_cur, 0, 0) != 0)
      return -1;
    return DispatchDenseLinearEx(
        b.moe_down_proj, vk_ws_buf, vk.routed_in.off, rin_len, vk_ws_buf,
        vk.h_lat.off, static_cast<uint64_t>(k_cur) * expert_latent_dim * 4ULL,
        k_cur, 0, 1);
  }

  int VkRecordSharedExperts(uint32_t k_cur, const nc16_block_desc_t& b) {
    if (VkDispatchReadStreamsRmsNorm(k_cur, b.ffn_read_logit, b.ffn_norm_w,
                                     vk.shared_in, 1) != 0)
      return -1;
    const bool fuse_relu =
        (b.shared_w1.codec == NC16_CODEC_BF16_SHIFT_K2 &&
         (kernels.vk_bf16_v5_k4 || kernels.vk_bf16_v5_k8 ||
          kernels.vk_bf16_v5_k16) &&
         fabsf(clamp_relu2 - 16.0f) < 1e-6f);
    if (fuse_relu) {
      if (DispatchDenseLinearEx(
              b.shared_w1, vk_ws_buf, vk.shared_in.off,
              static_cast<uint64_t>(k_cur) * dim * 4ULL, vk_ws_buf,
              vk.shared_a.off,
              static_cast<uint64_t>(k_cur) * shared_hidden_dim * 4ULL, k_cur, 3,
              1) != 0)
        return -1;
    } else {
      if (DispatchDenseLinearEx(
              b.shared_w1, vk_ws_buf, vk.shared_in.off,
              static_cast<uint64_t>(k_cur) * dim * 4ULL, vk_ws_buf,
              vk.shared_z.off,
              static_cast<uint64_t>(k_cur) * shared_hidden_dim * 4ULL, k_cur, 0,
              1) != 0)
        return -1;
      const uint32_t gx = (shared_hidden_dim + 255u) / 256u;
      const uint64_t sc[2] = {shared_hidden_dim, F32ToU64(clamp_relu2)};
      const uint64_t stride = static_cast<uint64_t>(shared_hidden_dim) * 4ULL;
      for (uint32_t t = 0; t < k_cur; ++t) {
        void* const bufs[2] = {vk_ws_buf, vk_ws_buf};
        const uint64_t offs[2] = {vk.shared_z.off + t * stride,
                                  vk.shared_a.off + t * stride};
        const uint64_t lens[2] = {stride, stride};
        const int bar = (t + 1u == k_cur) ? 1 : 0;
        if (Dispatch(kernels.clamped_relu2, gx, 1, 1, sc, 2, bufs, offs, lens,
                     2, bar) != 0)
          return -1;
      }
    }
    return DispatchDenseLinearEx(
        b.shared_w2, vk_ws_buf, vk.shared_a.off,
        static_cast<uint64_t>(k_cur) * shared_hidden_dim * 4ULL, vk_ws_buf,
        vk.shared_out.off, static_cast<uint64_t>(k_cur) * dim * 4ULL, k_cur, 0,
        1);
  }

  // Dispatches batched unique-expert w1 + w2 on v3 (zero-copy #884 verify_k!)
  // or v5 (#893 tans_v5!). Each shared expert is decompressed ONCE across all
  // tokens using it (v3) or scale-decoded ONCE (v5).
  int VkDispatchUniqueExpertsW1W2(uint32_t k_cur,
                                  const VkUniqueExpert* subset, uint32_t count,
                                  bool do_w1, bool do_w2,
                                  int barrier_after_last,
                                  uint32_t desc_base = 0u) {
    if (count == 0) return 0;
    const uint64_t h_lat_len =
        static_cast<uint64_t>(k_cur) * expert_latent_dim * 4ULL;
    const uint64_t h_act_len =
        static_cast<uint64_t>(k_cur) * topk * 4096ULL * 4ULL;
    const uint64_t slot_out_v3_len =
        static_cast<uint64_t>(k_cur) * topk * 32ULL * 768ULL * 4ULL;

    // Check if v5 slabs
    if (IsV5Slab(subset[0].hdr)) {
      const uint64_t slot_out_v5_len =
          static_cast<uint64_t>(k_cur) * topk * 16ULL * 768ULL * 4ULL;
      const uint64_t max_u = vk.u_tok_ids.len / 64ULL;
      // Process v5 unique experts in chunks of up to 10 (reusing ws.v5_*_scales!)
      for (uint32_t base = 0; base < count; base += 10u) {
        const uint32_t chunk = std::min<uint32_t>(10u, count - base);
        const uint64_t chunk_desc_idx = static_cast<uint64_t>(desc_base + base);

        // 1. Decode e8m0_w1 (1 single batched dispatch for all `chunk` experts!)
        if (do_w1) {
          bool can_b_sc1 = (kernels.tans_e8m0_v5_decode_batch != nullptr);
          const uint16_t tbl0 = subset[base].hdr.tbl_w1_scale;
          for (uint32_t ci = 0; ci < chunk; ++ci) {
            if (subset[base + ci].hdr.tbl_w1_scale != tbl0) {
              can_b_sc1 = false;
              break;
            }
          }
          if (can_b_sc1) {
            const uint64_t d_off = ws.v5_sc_desc.off + chunk_desc_idx * 64ULL;
            for (uint32_t ci = 0; ci < chunk; ++ci) {
              const auto& ue = subset[base + ci];
              const uint32_t n_grp = (ue.hdr.n_alive + 63u) / 64u;
              const uint32_t out_rows = n_grp * 24u;
              const uint64_t s_base = SlotBaseOff(ue.slab_slot);
              const uint64_t init_off = s_base + ue.hdr.w1_scales_off;
              const uint64_t st_off = init_off + 64ULL;
              int32_t* sd = reinterpret_cast<int32_t*>(
                  ws_host + d_off + static_cast<uint64_t>(ci) * 64ULL);
              sd[0] = static_cast<int32_t>(out_rows);
              sd[1] = static_cast<int32_t>(static_cast<uint32_t>(init_off & 0xFFFFFFFFULL));
              sd[2] = static_cast<int32_t>(static_cast<uint32_t>(init_off >> 32));
              sd[3] = static_cast<int32_t>(static_cast<uint32_t>(st_off & 0xFFFFFFFFULL));
              sd[4] = static_cast<int32_t>(static_cast<uint32_t>(st_off >> 32));
              sd[5] = static_cast<int32_t>((ue.hdr.w1_scales_len - 64u) / 2u);
              sd[6] = static_cast<int32_t>(ci * 64u * 24u);
              sd[7] = 24;
              sd[8] = static_cast<int32_t>(ue.hdr.w1_base_e8m0);
            }
            const uint64_t total_rows = 10ULL * 64ULL * 24ULL;
            const uint64_t sc[1] = {total_rows};
            void* const bufs[4] = {ws_buf, dense_buf, slab_pool_buf, ws_buf};
            const uint64_t offs[4] = {d_off, lut_offs[tbl0], 0ULL,
                                      ws.v5_w1_scales.off};
            const uint64_t lens[4] = {static_cast<uint64_t>(chunk) * 64ULL,
                                      2048ULL, slab_pool_bytes,
                                      total_rows * 64ULL};
            if (Dispatch(kernels.tans_e8m0_v5_decode_batch, chunk, 1, 1, sc, 1,
                         bufs, offs, lens, 4, /*barrier_after=*/1) != 0)
              return -1;
          } else {
            for (uint32_t ci = 0; ci < chunk; ++ci) {
              const auto& ue = subset[base + ci];
              const uint32_t na = ue.hdr.n_alive;
              const uint32_t n_grp = (na + 63u) / 64u;
              const uint32_t out_rows = n_grp * 24u;
              const uint64_t s_base = SlotBaseOff(ue.slab_slot);
              const uint64_t sc_desc_off =
                  ws.v5_sc_desc.off + static_cast<uint64_t>(ue.u_idx) * 64ULL;
              int32_t* sd = reinterpret_cast<int32_t*>(ws_host + sc_desc_off);
              sd[0] = static_cast<int32_t>(out_rows);
              sd[1] = sd[2] = sd[3] = 0;
              sd[4] = 24;
              sd[5] = static_cast<int32_t>(ue.hdr.w1_base_e8m0);
              const uint64_t sc_u16_len = (ue.hdr.w1_scales_len - 64u) / 2u;
              const uint64_t sc[3] = {64ULL, sc_u16_len, out_rows};
              const uint64_t w1_sc_off =
                  ws.v5_w1_scales.off + static_cast<uint64_t>(ci) * 64ULL * 24ULL * 64ULL;
              void* const bufs[5] = {ws_buf, dense_buf, slab_pool_buf,
                                     slab_pool_buf, ws_buf};
              const uint64_t offs[5] = {sc_desc_off, lut_offs[ue.hdr.tbl_w1_scale],
                                        s_base + ue.hdr.w1_scales_off,
                                        s_base + ue.hdr.w1_scales_off + 64ULL,
                                        w1_sc_off};
              const uint64_t lens[5] = {24ULL, 2048ULL, 64ULL,
                                        ue.hdr.w1_scales_len - 64ULL,
                                        static_cast<uint64_t>(out_rows) * 64ULL};
              if (Dispatch(kernels.tans_e8m0_v5_decode, 1, 1, 1, sc, 3, bufs,
                           offs, lens, 5, (ci + 1u == chunk) ? 1 : 0) != 0)
                return -1;
            }
          }
        }
        // Populate per-unique-expert token/slot/weight metadata once per chunk
        for (uint32_t ci = 0; ci < chunk; ++ci) {
          const auto& ue = subset[base + ci];
          const uint64_t u64 = static_cast<uint64_t>(ue.u_idx);
          const uint64_t tc_off = vk.u_tok_cnt.off + u64 * 64ULL;
          const uint64_t ti_off = vk.u_tok_ids.off + u64 * 64ULL;
          const uint64_t si_off = vk.u_slot_ids.off + u64 * 64ULL;
          const uint64_t tw_off = vk.u_weights.off + u64 * 64ULL;
          *reinterpret_cast<int32_t*>(vk_ws_host + tc_off) =
              static_cast<int32_t>(ue.m_cnt);
          std::memcpy(vk_ws_host + ti_off, ue.tok_ids,
                      ue.m_cnt * sizeof(int32_t));
          std::memcpy(vk_ws_host + si_off, ue.slot_ids,
                      ue.m_cnt * sizeof(int32_t));
          std::memcpy(vk_ws_host + tw_off, ue.weights,
                      ue.m_cnt * sizeof(float));
        }
        // 2. Dispatch w1 (1 single batched dispatch, overlapped with e8m0_w2 when do_w2!)
        if (do_w1) {
          bool can_b_w1 = (kernels.vk_mxfp4_v5_w1_batch != nullptr);
          const uint16_t tbl0 = subset[base].hdr.tbl_w1_nib;
          for (uint32_t ci = 0; ci < chunk; ++ci) {
            if (subset[base + ci].hdr.tbl_w1_nib != tbl0) {
              can_b_w1 = false;
              break;
            }
          }
          if (can_b_w1) {
            const uint64_t d_off = vk.u_desc.off + chunk_desc_idx * 64ULL;
            for (uint32_t ci = 0; ci < chunk; ++ci) {
              const auto& ue = subset[base + ci];
              const uint32_t na = ue.hdr.n_alive;
              const uint32_t n_grp = (na + 63u) / 64u;
              const uint64_t s_base = SlotBaseOff(ue.slab_slot);
              const uint64_t meta_off = s_base + ue.hdr.w1_meta_off;
              const uint64_t oc_off = s_base + ue.hdr.w1_orig_col_off;
              const uint64_t gb_off = s_base + ue.hdr.w1_grp_base_off;
              const uint64_t st_off = s_base + ue.hdr.w1_stream_off;
              int32_t* dp = reinterpret_cast<int32_t*>(
                  vk_ws_host + d_off + static_cast<uint64_t>(ci) * 64ULL);
              dp[0] = static_cast<int32_t>(na);
              dp[1] = static_cast<int32_t>(n_grp);
              dp[2] = static_cast<int32_t>(ue.u_idx);
              dp[3] = static_cast<int32_t>(ue.hdr.w1_base_e8m0);
              dp[4] = static_cast<int32_t>(ue.hdr.flags & NC16_SLAB_FLAG_W1_SCATTER);
              dp[5] = static_cast<int32_t>(ue.hdr.w1_stream_len / 2u);
              dp[6] = static_cast<int32_t>(static_cast<uint32_t>(meta_off & 0xFFFFFFFFULL));
              dp[7] = static_cast<int32_t>(static_cast<uint32_t>(meta_off >> 32));
              dp[8] = static_cast<int32_t>(static_cast<uint32_t>(oc_off & 0xFFFFFFFFULL));
              dp[9] = static_cast<int32_t>(static_cast<uint32_t>(oc_off >> 32));
              dp[10] = static_cast<int32_t>(static_cast<uint32_t>(gb_off & 0xFFFFFFFFULL));
              dp[11] = static_cast<int32_t>(static_cast<uint32_t>(gb_off >> 32));
              dp[12] = static_cast<int32_t>(static_cast<uint32_t>(st_off & 0xFFFFFFFFULL));
              dp[13] = static_cast<int32_t>(static_cast<uint32_t>(st_off >> 32));
              dp[14] = static_cast<int32_t>(ci * 64u);
              dp[15] = static_cast<int32_t>(ue.m_cnt);
            }
            const uint64_t total_sc_grps = 10ULL * 64ULL;
            const uint64_t sc[4] = {k_cur, topk, max_u, total_sc_grps};
            void* const bufs[8] = {vk_ws_buf,     vk_ws_buf, vk_ws_buf,
                                   vk_ws_buf,     dense_buf, slab_pool_buf,
                                   ws_buf,        vk_ws_buf};
            const uint64_t offs[8] = {vk.h_lat.off,      vk.u_tok_ids.off,
                                      vk.u_slot_ids.off, d_off,
                                      lut_offs[tbl0],    0ULL,
                                      ws.v5_w1_scales.off, vk.h_act.off};
            const uint64_t lens[8] = {h_lat_len,
                                      vk.u_tok_ids.len,
                                      vk.u_slot_ids.len,
                                      static_cast<uint64_t>(chunk) * 64ULL,
                                      4096ULL,
                                      slab_pool_bytes,
                                      total_sc_grps * 24ULL * 64ULL,
                                      h_act_len};
            const int bar =
                (!do_w2) ? ((base + chunk < count) ? 1 : barrier_after_last) : 0;
            if (Dispatch(kernels.vk_mxfp4_v5_w1_batch, 32, chunk, 1, sc, 4,
                         bufs, offs, lens, 8, bar) != 0)
              return -1;
          } else {
            for (uint32_t ci = 0; ci < chunk; ++ci) {
              const auto& ue = subset[base + ci];
              const uint32_t na = ue.hdr.n_alive;
              const uint32_t n_grp = (na + 63u) / 64u;
              const uint64_t s_base = SlotBaseOff(ue.slab_slot);
              const uint64_t u64 = static_cast<uint64_t>(ue.u_idx);
              const uint64_t tc_off = vk.u_tok_cnt.off + u64 * 64ULL;
              const uint64_t ti_off = vk.u_tok_ids.off + u64 * 64ULL;
              const uint64_t si_off = vk.u_slot_ids.off + u64 * 64ULL;
              const uint64_t desc_off = vk.u_desc.off + u64 * 64ULL;
              int32_t* dptr = reinterpret_cast<int32_t*>(vk_ws_host + desc_off);
              dptr[0] = static_cast<int32_t>(na);
              dptr[1] = dptr[2] = dptr[3] = 0;
              dptr[4] = static_cast<int32_t>(ue.hdr.w1_base_e8m0);
              dptr[5] = 0;
              dptr[6] = static_cast<int32_t>(ue.hdr.flags & NC16_SLAB_FLAG_W1_SCATTER);
              dptr[7] = 0;
              const uint64_t w1_sc_off =
                  ws.v5_w1_scales.off + static_cast<uint64_t>(ci) * 64ULL * 24ULL * 64ULL;
              if (kernels.vk_mxfp4_v5_w1) {
                const uint64_t sc[6] = {
                    k_cur,
                    topk,
                    1ULL,
                    na,
                    n_grp,
                    static_cast<uint64_t>(ue.hdr.w1_stream_len / 2u)};
                void* const bufs[12] = {vk_ws_buf,     vk_ws_buf,     vk_ws_buf,
                                        vk_ws_buf,     vk_ws_buf,     dense_buf,
                                        slab_pool_buf, slab_pool_buf, slab_pool_buf,
                                        slab_pool_buf, ws_buf,        vk_ws_buf};
                const uint64_t offs[12] = {vk.h_lat.off,
                                           tc_off,
                                           ti_off,
                                           si_off,
                                           desc_off,
                                           lut_offs[ue.hdr.tbl_w1_nib],
                                           s_base + ue.hdr.w1_meta_off,
                                           s_base + ue.hdr.w1_orig_col_off,
                                           s_base + ue.hdr.w1_grp_base_off,
                                           s_base + ue.hdr.w1_stream_off,
                                           w1_sc_off,
                                           vk.h_act.off};
                const uint64_t lens[12] = {h_lat_len,
                                           4ULL,
                                           64ULL,
                                           64ULL,
                                           32ULL,
                                           4096ULL,
                                           static_cast<uint64_t>(na) * 4ULL,
                                           static_cast<uint64_t>(na) * 2ULL,
                                           static_cast<uint64_t>(n_grp) * 4ULL,
                                           ue.hdr.w1_stream_len,
                                           static_cast<uint64_t>(n_grp) * 24ULL * 64ULL,
                                           h_act_len};
                const int bar =
                    (!do_w2 && ci + 1u == chunk)
                        ? ((base + chunk < count) ? 1 : barrier_after_last)
                        : 0;
                if (Dispatch(kernels.vk_mxfp4_v5_w1, 32, 1, 1, sc, 6, bufs, offs,
                             lens, 12, bar) != 0)
                  return -1;
              } else {
                const uint64_t sc[4] = {1ULL, na, n_grp,
                                        static_cast<uint64_t>(ue.hdr.w1_stream_len / 2u)};
                for (uint32_t m = 0; m < ue.m_cnt; ++m) {
                  const uint64_t t_idx = static_cast<uint64_t>(ue.tok_ids[m]);
                  const uint64_t s_idx = static_cast<uint64_t>(ue.slot_ids[m]);
                  const uint64_t lat_off =
                      vk.h_lat.off + t_idx * expert_latent_dim * 4ULL;
                  const uint64_t h_off =
                      vk.h_act.off + (t_idx * topk + s_idx) * 4096ULL * 4ULL;
                  void* const bufs[10] = {vk_ws_buf,     param_f32_buf, vk_ws_buf,
                                          dense_buf,     slab_pool_buf, slab_pool_buf,
                                          slab_pool_buf, slab_pool_buf, ws_buf,
                                          vk_ws_buf};
                  const uint64_t offs[10] = {lat_off,
                                             slot_id_zero.off,
                                             desc_off,
                                             lut_offs[ue.hdr.tbl_w1_nib],
                                             s_base + ue.hdr.w1_meta_off,
                                             s_base + ue.hdr.w1_orig_col_off,
                                             s_base + ue.hdr.w1_grp_base_off,
                                             s_base + ue.hdr.w1_stream_off,
                                             w1_sc_off,
                                             h_off};
                  const uint64_t lens[10] = {expert_latent_dim * 4ULL,
                                             slot_id_zero.len,
                                             32ULL,
                                             4096ULL,
                                             static_cast<uint64_t>(na) * 4ULL,
                                             static_cast<uint64_t>(na) * 2ULL,
                                             static_cast<uint64_t>(n_grp) * 4ULL,
                                             ue.hdr.w1_stream_len,
                                             static_cast<uint64_t>(n_grp) * 24ULL * 64ULL,
                                             4096ULL * 4ULL};
                  const bool is_last =
                      (ci + 1u == chunk) && (m + 1u == ue.m_cnt);
                  const int bar = (!do_w2 && is_last) ? ((base + chunk < count) ? 1 : barrier_after_last) : 0;
                  if (Dispatch(kernels.tans_mxfp4_v5_w1, 32, 1, 1, sc, 4, bufs,
                               offs, lens, 10, bar) != 0)
                    return -1;
                }
              }
            }
          }
        }
        // 3. Decode e8m0_w2 (1 single batched dispatch, overlaps with w1!)
        if (do_w2) {
          bool can_b_sc2 = (kernels.tans_e8m0_v5_decode_batch != nullptr);
          const uint16_t tbl0 = subset[base].hdr.tbl_w2_scale;
          for (uint32_t ci = 0; ci < chunk; ++ci) {
            if (subset[base + ci].hdr.tbl_w2_scale != tbl0) {
              can_b_sc2 = false;
              break;
            }
          }
          if (can_b_sc2) {
            const uint64_t d_off =
                ws.v5_sc_desc.off + (160ULL + chunk_desc_idx) * 64ULL;
            for (uint32_t ci = 0; ci < chunk; ++ci) {
              const auto& ue = subset[base + ci];
              const uint64_t s_base = SlotBaseOff(ue.slab_slot);
              const uint64_t init_off = s_base + ue.hdr.w2_scales_off;
              const uint64_t st_off = init_off + 64ULL;
              int32_t* sd = reinterpret_cast<int32_t*>(
                  ws_host + d_off + static_cast<uint64_t>(ci) * 64ULL);
              sd[0] = 1536;
              sd[1] = static_cast<int32_t>(static_cast<uint32_t>(init_off & 0xFFFFFFFFULL));
              sd[2] = static_cast<int32_t>(static_cast<uint32_t>(init_off >> 32));
              sd[3] = static_cast<int32_t>(static_cast<uint32_t>(st_off & 0xFFFFFFFFULL));
              sd[4] = static_cast<int32_t>(static_cast<uint32_t>(st_off >> 32));
              sd[5] = static_cast<int32_t>((ue.hdr.w2_scales_len - 64u) / 2u);
              sd[6] = static_cast<int32_t>(ci * 1536u);
              sd[7] = 0;
              sd[8] = 255;
            }
            const uint64_t total_rows = 10ULL * 1536ULL;
            const uint64_t sc[1] = {total_rows};
            void* const bufs[4] = {ws_buf, dense_buf, slab_pool_buf, ws_buf};
            const uint64_t offs[4] = {d_off, lut_offs[tbl0], 0ULL,
                                      ws.v5_w2_scales.off};
            const uint64_t lens[4] = {static_cast<uint64_t>(chunk) * 64ULL,
                                      2048ULL, slab_pool_bytes,
                                      total_rows * 64ULL};
            if (Dispatch(kernels.tans_e8m0_v5_decode_batch, chunk, 1, 1, sc, 1,
                         bufs, offs, lens, 4, /*barrier_after=*/1) != 0)
              return -1;
          } else {
            for (uint32_t ci = 0; ci < chunk; ++ci) {
              const auto& ue = subset[base + ci];
              const uint64_t s_base = SlotBaseOff(ue.slab_slot);
              const uint64_t sc_desc_off =
                  ws.v5_sc_desc.off + static_cast<uint64_t>(160u + ue.u_idx) * 64ULL;
              int32_t* sd = reinterpret_cast<int32_t*>(ws_host + sc_desc_off);
              sd[0] = 1536;
              sd[1] = sd[2] = sd[3] = sd[4] = 0;
              sd[5] = 255;
              const uint64_t sc_u16_len = (ue.hdr.w2_scales_len - 64u) / 2u;
              const uint64_t sc[3] = {64ULL, sc_u16_len, 1536ULL};
              const uint64_t w2_sc_off =
                  ws.v5_w2_scales.off + static_cast<uint64_t>(ci) * 768ULL * 128ULL;
              void* const bufs[5] = {ws_buf, dense_buf, slab_pool_buf,
                                     slab_pool_buf, ws_buf};
              const uint64_t offs[5] = {sc_desc_off, lut_offs[ue.hdr.tbl_w2_scale],
                                        s_base + ue.hdr.w2_scales_off,
                                        s_base + ue.hdr.w2_scales_off + 64ULL,
                                        w2_sc_off};
              const uint64_t lens[5] = {24ULL, 2048ULL, 64ULL,
                                        ue.hdr.w2_scales_len - 64ULL,
                                        768ULL * 128ULL};
              if (Dispatch(kernels.tans_e8m0_v5_decode, 1, 1, 1, sc, 3, bufs,
                           offs, lens, 5, (ci + 1u == chunk) ? 1 : 0) != 0)
                return -1;
            }
          }
        }
        // 4. Dispatch w2 (1 single batched dispatch for all `chunk` zskip_1l experts!)
        if (do_w2) {
          bool can_b_w2 = (kernels.vk_mxfp4_v5_w2_zskip_batch != nullptr);
          const uint16_t tbl0 = subset[base].hdr.tbl_w2_nib;
          for (uint32_t ci = 0; ci < chunk; ++ci) {
            if ((subset[base + ci].hdr.flags & NC16_SLAB_FLAG_W2_V5_ZSKIP_1L) == 0 ||
                subset[base + ci].hdr.tbl_w2_nib != tbl0) {
              can_b_w2 = false;
              break;
            }
          }
          if (can_b_w2) {
            cur_moe_is_v5 = true;
            cur_moe_combine_slots = topk * 16u;
            const uint64_t d_off = vk.u_w2_desc.off + chunk_desc_idx * 64ULL;
            for (uint32_t ci = 0; ci < chunk; ++ci) {
              const auto& ue = subset[base + ci];
              const uint64_t s_base = SlotBaseOff(ue.slab_slot);
              const uint64_t g64_off = s_base + ue.hdr.w2_col_off_off;
              const uint64_t cl_off = g64_off + 256ULL;
              const uint64_t st_off = s_base + ue.hdr.w2_stream_off;
              int32_t* dp = reinterpret_cast<int32_t*>(
                  vk_ws_host + d_off + static_cast<uint64_t>(ci) * 64ULL);
              dp[0] = static_cast<int32_t>(ue.u_idx);
              dp[1] = static_cast<int32_t>(ue.hdr.w2_base_e8m0);
              dp[2] = static_cast<int32_t>(ue.hdr.w2_stream_len / 2u);
              dp[3] = static_cast<int32_t>(ci * 768u);
              dp[4] = static_cast<int32_t>(static_cast<uint32_t>(g64_off & 0xFFFFFFFFULL));
              dp[5] = static_cast<int32_t>(static_cast<uint32_t>(g64_off >> 32));
              dp[6] = static_cast<int32_t>(static_cast<uint32_t>(cl_off & 0xFFFFFFFFULL));
              dp[7] = static_cast<int32_t>(static_cast<uint32_t>(cl_off >> 32));
              dp[8] = static_cast<int32_t>(static_cast<uint32_t>(st_off & 0xFFFFFFFFULL));
              dp[9] = static_cast<int32_t>(static_cast<uint32_t>(st_off >> 32));
              dp[10] = static_cast<int32_t>(ue.m_cnt);
            }
            const uint64_t total_sc_rows = 10ULL * 768ULL;
            const uint64_t sc[4] = {k_cur, topk, max_u, total_sc_rows};
            void* const bufs[9] = {vk_ws_buf,     vk_ws_buf, vk_ws_buf,
                                   vk_ws_buf,     vk_ws_buf, dense_buf,
                                   ws_buf,        slab_pool_buf, vk_ws_buf};
            const uint64_t offs[9] = {vk.h_act.off,      vk.u_tok_ids.off,
                                      vk.u_slot_ids.off, vk.u_weights.off,
                                      d_off,             lut_offs[tbl0],
                                      ws.v5_w2_scales.off, 0ULL,
                                      vk.slot_out.off};
            const uint64_t lens[9] = {h_act_len,
                                      vk.u_tok_ids.len,
                                      vk.u_slot_ids.len,
                                      vk.u_weights.len,
                                      static_cast<uint64_t>(chunk) * 64ULL,
                                      4096ULL,
                                      total_sc_rows * 128ULL,
                                      slab_pool_bytes,
                                      slot_out_v5_len};
            const int bar = (base + chunk < count) ? 1 : barrier_after_last;
            if (Dispatch(kernels.vk_mxfp4_v5_w2_zskip_batch, 8, chunk, 1, sc, 4,
                         bufs, offs, lens, 9, bar) != 0)
              return -1;
          } else {
            for (uint32_t ci = 0; ci < chunk; ++ci) {
              const auto& ue = subset[base + ci];
              const uint64_t s_base = SlotBaseOff(ue.slab_slot);
              const uint64_t u64 = static_cast<uint64_t>(ue.u_idx);
              const uint64_t ti_off = vk.u_tok_ids.off + u64 * 64ULL;
              const uint64_t si_off = vk.u_slot_ids.off + u64 * 64ULL;
              const uint64_t tw_off = vk.u_weights.off + u64 * 64ULL;
              const uint64_t desc_off = vk.u_w2_desc.off + u64 * 64ULL;
              int32_t* dptr = reinterpret_cast<int32_t*>(vk_ws_host + desc_off);
              const uint64_t w2_sc_off =
                  ws.v5_w2_scales.off + static_cast<uint64_t>(ci) * 768ULL * 128ULL;
              const bool is_rm = (ue.hdr.flags & NC16_SLAB_FLAG_W2_V5_ROWMAJOR) != 0;
              cur_moe_is_v5 = true;
              cur_moe_combine_slots = is_rm ? topk : (topk * 16u);
              if (is_rm) {
                const uint32_t na = ue.hdr.n_alive;
                const uint64_t alive_off =
                    vk.v5_alive_idx.off + u64 * 4096ULL * 2ULL;
                ExtractAliveColsFromBitmap(
                    ue.hdr.alive_bitmap,
                    reinterpret_cast<uint16_t*>(vk_ws_host + alive_off), na);
                dptr[0] = static_cast<int32_t>(na);
                dptr[1] = dptr[2] = dptr[3] = 0;
                dptr[4] = static_cast<int32_t>(ue.hdr.w2_base_e8m0);
                dptr[5] = dptr[6] = dptr[7] = 0;
                const uint64_t sc[6] = {
                    1ULL, 768ULL, 12ULL,
                    static_cast<uint64_t>(ue.hdr.w2_stream_len / 2u), 768ULL, na};
                for (uint32_t m = 0; m < ue.m_cnt; ++m) {
                  const uint64_t t_idx = static_cast<uint64_t>(ue.tok_ids[m]);
                  const uint64_t s_idx = static_cast<uint64_t>(ue.slot_ids[m]);
                  const uint64_t h_off =
                      vk.h_act.off + (t_idx * topk + s_idx) * 4096ULL * 4ULL;
                  const uint64_t rw_off =
                      vk.top_w.off + (t_idx * topk + s_idx) * 4ULL;
                  const uint64_t so_off =
                      vk.slot_out.off + (t_idx * topk + s_idx) * 768ULL * 4ULL;
                  void* const bufs[12] = {vk_ws_buf,     param_f32_buf, vk_ws_buf,
                                          vk_ws_buf,     dense_buf,     slab_pool_buf,
                                          slab_pool_buf, slab_pool_buf, slab_pool_buf,
                                          ws_buf,        vk_ws_buf,     vk_ws_buf};
                  const uint64_t offs[12] = {h_off,
                                             slot_id_zero.off,
                                             rw_off,
                                             desc_off,
                                             lut_offs[ue.hdr.tbl_w2_nib],
                                             s_base + ue.hdr.w2_col_off_off,
                                             s_base + ue.hdr.w2_orig_row_off,
                                             s_base + ue.hdr.w2_grp_base_off,
                                             s_base + ue.hdr.w2_stream_off,
                                             w2_sc_off,
                                             alive_off,
                                             so_off};
                  const uint64_t lens[12] = {4096ULL * 4ULL,
                                             slot_id_zero.len,
                                             4ULL,
                                             32ULL,
                                             4096ULL,
                                             3072ULL,
                                             1536ULL,
                                             48ULL,
                                             ue.hdr.w2_stream_len,
                                             768ULL * 128ULL,
                                             static_cast<uint64_t>(na) * 2ULL,
                                             768ULL * 4ULL};
                  const bool is_last =
                      (ci + 1u == chunk) && (m + 1u == ue.m_cnt);
                  const int bar = is_last ? ((base + chunk < count) ? 1 : barrier_after_last) : 0;
                  if (Dispatch(kernels.tans_mxfp4_v5_w2_rm, 12, 1, 1, sc, 6, bufs,
                               offs, lens, 12, bar) != 0)
                    return -1;
                }
              } else if (kernels.vk_mxfp4_v5_w2_zskip) {
                const uint64_t sc[8] = {
                    k_cur,
                    topk,
                    ue.m_cnt,
                    768ULL,
                    64ULL,
                    4096ULL,
                    static_cast<uint64_t>(ue.hdr.w2_stream_len / 2u),
                    I32ToU64(static_cast<int32_t>(ue.hdr.w2_base_e8m0))};
                void* const bufs[10] = {vk_ws_buf,     vk_ws_buf,     vk_ws_buf,
                                        vk_ws_buf,     dense_buf,     ws_buf,
                                        slab_pool_buf, slab_pool_buf, slab_pool_buf,
                                        vk_ws_buf};
                const uint64_t offs[10] = {vk.h_act.off,
                                           ti_off,
                                           si_off,
                                           tw_off,
                                           lut_offs[ue.hdr.tbl_w2_nib],
                                           w2_sc_off,
                                           s_base + ue.hdr.w2_col_off_off,
                                           s_base + ue.hdr.w2_col_off_off + 256ULL,
                                           s_base + ue.hdr.w2_stream_off,
                                           vk.slot_out.off};
                const uint64_t lens[10] = {h_act_len,
                                           64ULL,
                                           64ULL,
                                           64ULL,
                                           4096ULL,
                                           768ULL * 128ULL,
                                           256ULL,
                                           4096ULL,
                                           ue.hdr.w2_stream_len,
                                           slot_out_v5_len};
                const int bar =
                    (ci + 1u == chunk)
                        ? ((base + chunk < count) ? 1 : barrier_after_last)
                        : 0;
                if (Dispatch(kernels.vk_mxfp4_v5_w2_zskip, 8, 1, 1, sc, 8, bufs,
                             offs, lens, 10, bar) != 0)
                  return -1;
              } else {
                dptr[0] = static_cast<int32_t>(ue.hdr.n_alive);
                dptr[1] = dptr[2] = dptr[3] = dptr[4] = dptr[5] = dptr[6] = 0;
                dptr[7] = static_cast<int32_t>(ue.hdr.w2_base_e8m0);
                const uint64_t sc[5] = {
                    1ULL, 768ULL, 64ULL, 4096ULL,
                    static_cast<uint64_t>(ue.hdr.w2_stream_len / 2u)};
                for (uint32_t m = 0; m < ue.m_cnt; ++m) {
                  const uint64_t t_idx = static_cast<uint64_t>(ue.tok_ids[m]);
                  const uint64_t s_idx = static_cast<uint64_t>(ue.slot_ids[m]);
                  const uint64_t h_off =
                      vk.h_act.off + (t_idx * topk + s_idx) * 4096ULL * 4ULL;
                  const uint64_t rw_off =
                      vk.top_w.off + (t_idx * topk + s_idx) * 4ULL;
                  const uint64_t so_off =
                      vk.slot_out.off +
                      (t_idx * topk + s_idx) * 16ULL * 768ULL * 4ULL;
                  void* const bufs[10] = {vk_ws_buf,     param_f32_buf, vk_ws_buf,
                                          vk_ws_buf,     dense_buf,     ws_buf,
                                          slab_pool_buf, slab_pool_buf, slab_pool_buf,
                                          vk_ws_buf};
                  const uint64_t offs[10] = {h_off,
                                             slot_id_zero.off,
                                             rw_off,
                                             desc_off,
                                             lut_offs[ue.hdr.tbl_w2_nib],
                                             w2_sc_off,
                                             s_base + ue.hdr.w2_col_off_off,
                                             s_base + ue.hdr.w2_col_off_off + 256ULL,
                                             s_base + ue.hdr.w2_stream_off,
                                             so_off};
                  const uint64_t lens[10] = {4096ULL * 4ULL,
                                             slot_id_zero.len,
                                             4ULL,
                                             32ULL,
                                             4096ULL,
                                             768ULL * 128ULL,
                                             256ULL,
                                             4096ULL,
                                             ue.hdr.w2_stream_len,
                                             16ULL * 768ULL * 4ULL};
                  const bool is_last =
                      (ci + 1u == chunk) && (m + 1u == ue.m_cnt);
                  const int bar = is_last ? ((base + chunk < count) ? 1 : barrier_after_last) : 0;
                  if (Dispatch(kernels.tans_mxfp4_v5_w2_zskip, 8, 1, 1, sc, 5,
                               bufs, offs, lens, 10, bar) != 0)
                    return -1;
                }
              }
            }
          }
        }
      }
      return 0;
    }

    // v6 HUF_PAIR verify-k (#1045): per-token batched k1 kernels. for each
    // token t this dispatches nc16_k1_e8m0_v5_batch (e8m0 scale decode) +
    // nc16_k1_huf_pair_w1_batch + nc16_k1_huf_pair_w2_zskip_batch over THIS
    // subset's experts routing at t. outputs are indexed by the routing
    // slot_k carried in each descriptor, so hit and miss calls write disjoint
    // (t, slot_k) cells and the batch-1/batch-2 pipeline needs no dummy
    // descriptors:
    //   h_act    [K, topk, 4096] f32        (vk.h_act band t)
    //   slot_out [K, topk*8, 768] f32 packed (vk.slot_out band t, n_comb=topk*8)
    // weight streams are re-read once per token (the k1 batch kernels have no
    // token axis); the 1x-weight-read token-bucketed v6 batch kernels remain
    // neon item C. bit-exact vs K=1 because K=1 uses these same kernels.
    if (IsV6Slab(subset[0].hdr)) {
      cur_moe_is_v5 = false;
      cur_moe_is_v6 = true;
      cur_moe_combine_slots = topk * 8u;
      if (topk != 10u) {
        SetDecodeError("v6 verify-k moe: topk must be 10 (vk workspace layout)");
        return -1;
      }
      if (!vk_ws_buf || !vk_ws_host || vk.v6_vk_e8_desc.len == 0 ||
          vk.h_act.len < static_cast<uint64_t>(k_cur) * topk * 4096ULL * 4ULL ||
          vk.slot_out.len < static_cast<uint64_t>(k_cur) * topk * 8ULL * 768ULL * 4ULL) {
        SetDecodeError("v6 verify-k moe: vk workspace / desc slices missing");
        return -1;
      }
      if (!kernels.k1_e8m0_batch || (do_w1 && !kernels.k1_huf_pair_w1_batch) ||
          (do_w2 && !kernels.k1_huf_pair_w2_zskip_batch)) {
        SetDecodeError("v6 verify-k moe: k1 batch kernels not loaded");
        return -1;
      }
      if (ws.v5_w1_scales.len < static_cast<uint64_t>(topk) * kV6MoeW1ScalesBytes ||
          ws.v5_w2_scales.len < static_cast<uint64_t>(topk) * kV6MoeW2ScalesBytes) {
        SetDecodeError("v6 verify-k moe: scale workspace slices too small");
        return -1;
      }
      // validate every slab once (mirrors UseK1MoeBatched + V6W2ExtentBase)
      constexpr uint32_t kV6Req =
          NC16_SLAB_FLAG_V6_HUF_PAIR_W1 | NC16_SLAB_FLAG_V6_HUF_PAIR_W2Z |
          NC16_SLAB_FLAG_V6_SCALES_TANS | NC16_SLAB_FLAG_V6_SPLIT_W1W2 |
          NC16_SLAB_FLAG_V6_W2_PAGED4K;
      for (uint32_t i = 0; i < count; ++i) {
        const auto& ue = subset[i];
        const auto& h = ue.hdr;
        if (!IsV6Slab(h)) {
          SetDecodeError("v6 verify-k moe: subset mixes slab versions");
          return -1;
        }
        if ((h.flags & kV6Req) != kV6Req || h.n_alive == 0 || h.n_alive > 4096u ||
            h.w1_scales_len < 64u || h.w1_stream_len < 512u) {
          SetDecodeError("v6 verify-k moe: slab fails k1 batch requirements");
          return -1;
        }
        if (ue.item_id < 0 ||
            static_cast<size_t>(ue.item_id) >= expert_toc.size() || ue.slab_slot < 0) {
          SetDecodeError("v6 verify-k moe: bad item_id/slab_slot");
          return -1;
        }
        const uint64_t s_base = SlotBaseOff(ue.slab_slot);
        const uint64_t w1_ext = nc16_align_up(h.payload_bytes, NC16_PAGE_ALIGN);
        const uint64_t w2_base = s_base + w1_ext;
        const uint64_t slab_bytes =
            expert_toc[static_cast<size_t>(ue.item_id)].slab_bytes;
        if (w1_ext > slab_bytes ||
            w2_base + kV6MoeW2V6HeaderBytes > slab_pool_bytes ||
            s_base + slab_bytes > slab_pool_bytes) {
          SetDecodeError("v6 verify-k moe: slab extent outside pool");
          return -1;
        }
        nc16_v6_w2_hdr_t w2h = {};
        std::memcpy(&w2h, slab_pool_host + w2_base, kV6MoeW2V6HeaderBytes);
        if (w2h.magic != NC16_V6_W2_MAGIC || w2h.scales_codec != 1u ||
            w2h.scales_len < 64u || w2h.col_dir_len != 4352u ||
            w2h.stream_u16 < 4u || w2h.n_alive != h.n_alive) {
          SetDecodeError("v6 verify-k moe: bad w2 extent header");
          return -1;
        }
        if ((s_base & 63ULL) || (h.w1_scales_off & 63ULL) ||
            (h.w1_orig_col_off & 63ULL) || (h.w1_grp_base_off & 63ULL) ||
            (h.w1_stream_off & 63ULL) || ((w2_base + w2h.scales_off) & 63ULL) ||
            ((w2_base + w2h.col_dir_off) & 63ULL) ||
            ((w2_base + w2h.stream_off) & 63ULL)) {
          SetDecodeError("v6 verify-k moe: slab arrays not 64 B aligned");
          return -1;
        }
        const uint16_t tbls[5] = {h.tbl_w1_scale, h.tbl_w1_scale_ctx1, h.tbl_w1_nib,
                                  h.tbl_w2_scale, h.tbl_w2_nib};
        for (uint16_t tbl : tbls) {
          if (tbl >= NC16_DECODE_MAX_TABLES || !lut_valid[tbl]) {
            SetDecodeError("v6 verify-k moe: invalid lut table id");
            return -1;
          }
        }
        if (lut_offs[h.tbl_w1_scale] + 2048ULL > dense_buf_bytes ||
            lut_offs[h.tbl_w1_scale_ctx1] != lut_offs[h.tbl_w1_scale] + 1024ULL ||
            lut_offs[h.tbl_w2_scale] + 2048ULL > dense_buf_bytes ||
            lut_offs[h.tbl_w1_nib] + 4096ULL > dense_buf_bytes ||
            lut_offs[h.tbl_w2_nib] + 4096ULL > dense_buf_bytes) {
          SetDecodeError("v6 verify-k moe: lut staging out of dense pool");
          return -1;
        }
      }
      // zero h_act once per layer before the first w1 call that owns bank 0
      // (dead cols must read 0.0 for the w2 zero-skip); the miss call owns
      // bank 1 when n_hit > 0 and must not clobber batch-1 h_act cells.
      if (do_w1 && desc_base == 0u) {
        std::memset(vk_ws_host + vk.h_act.off, 0,
                    static_cast<uint64_t>(k_cur) * topk * 4096ULL * 4ULL);
      }
      const uint64_t w2_rel_base = ws.v5_w2_scales.off - ws.v5_w1_scales.off;
      const uint64_t out_total = w2_rel_base + ws.v5_w2_scales.len;
      const uint64_t bank_sel = (desc_base > 0u) ? 1ULL : 0ULL;
      const uint64_t e8_bank =
          vk.v6_vk_e8_desc.off + bank_sel * (vk.v6_vk_e8_desc.len / 2ULL);
      const uint64_t w1_bank =
          vk.v6_vk_w1_desc.off + bank_sel * (vk.v6_vk_w1_desc.len / 2ULL);
      const uint64_t w2_bank =
          vk.v6_vk_w2_desc.off + bank_sel * (vk.v6_vk_w2_desc.len / 2ULL);
      const uint64_t hact_tok = static_cast<uint64_t>(topk) * 4096ULL * 4ULL;
      const uint64_t so_tok = static_cast<uint64_t>(topk) * 8ULL * 768ULL * 4ULL;
      for (uint32_t t = 0; t < k_cur; ++t) {
        int32_t* const e8d = reinterpret_cast<int32_t*>(
            vk_ws_host + e8_bank + static_cast<uint64_t>(t) * 1024ULL);
        int32_t* const w1d = reinterpret_cast<int32_t*>(
            vk_ws_host + w1_bank + static_cast<uint64_t>(t) * 512ULL);
        int32_t* const w2d = reinterpret_cast<int32_t*>(
            vk_ws_host + w2_bank + static_cast<uint64_t>(t) * 512ULL);
        uint32_t n_it = 0;
        uint32_t n_e8 = 0;
        for (uint32_t i = 0; i < count; ++i) {
          const auto& ue = subset[i];
          for (uint32_t m = 0; m < ue.m_cnt; ++m) {
            if (ue.tok_ids[m] != static_cast<int32_t>(t)) continue;
            const int32_t slot_k = ue.slot_ids[m];
            if (n_it >= kV6MoeMaxSubset) {
              // per-token desc regions are 512 B (10 x 48 B) / 1024 B
              // (25 x 40 B e8 entries); never stage past them.
              SetDecodeError("v6 verify-k moe: per-token desc region overflow");
              return -1;
            }
            if (slot_k < 0 || slot_k >= static_cast<int32_t>(topk)) {
              SetDecodeError("v6 verify-k moe: slot_k out of range");
              return -1;
            }
            const auto& h = ue.hdr;
            const uint64_t s_base = SlotBaseOff(ue.slab_slot);
            const uint64_t w2_base =
                s_base + nc16_align_up(h.payload_bytes, NC16_PAGE_ALIGN);
            nc16_v6_w2_hdr_t w2h = {};
            std::memcpy(&w2h, slab_pool_host + w2_base, kV6MoeW2V6HeaderBytes);
            if (do_w1) {
              int32_t* const e = w1d + static_cast<size_t>(n_it) * 12;
              e[0] = slot_k;
              e[1] = static_cast<int32_t>(h.n_alive);
              e[2] = static_cast<int32_t>(h.w1_base_e8m0);
              e[3] = (h.w1_orig_col_off != 0) ? 1 : 0;
              e[4] = static_cast<int32_t>(lut_offs[h.tbl_w1_nib] >> 6);
              e[5] = static_cast<int32_t>((s_base + h.w1_orig_col_off) >> 6);
              e[6] = static_cast<int32_t>((s_base + h.w1_grp_base_off) >> 6);
              e[7] = static_cast<int32_t>((s_base + h.w1_stream_off) >> 6);
              e[8] = static_cast<int32_t>(h.w1_stream_len / 2u);
              e[9] = e[10] = e[11] = 0;
              int32_t* const q = e8d + static_cast<size_t>(n_e8++) * 10;
              const uint32_t n_grp = (h.n_alive + 63u) / 64u;
              q[0] = static_cast<int32_t>(n_grp * 24u);
              q[1] = static_cast<int32_t>((s_base + h.w1_scales_off) >> 6);
              q[2] = static_cast<int32_t>((s_base + h.w1_scales_off + 64ULL) >> 6);
              q[3] = static_cast<int32_t>((h.w1_scales_len - 64u) / 2u);
              q[4] = static_cast<int32_t>(lut_offs[h.tbl_w1_scale] >> 6);
              q[5] = static_cast<int32_t>(static_cast<uint64_t>(slot_k) *
                                          kV6MoeW1ScalesBytes);
              q[6] = 24;
              q[7] = static_cast<int32_t>(h.w1_base_e8m0);
              q[8] = 0;
              q[9] = 0;
            }
            if (do_w2) {
              int32_t* const e = w2d + static_cast<size_t>(n_it) * 12;
              e[0] = slot_k;
              e[1] = static_cast<int32_t>(w2h.base_e8m0);
              e[2] = static_cast<int32_t>(lut_offs[h.tbl_w2_nib] >> 6);
              e[3] = static_cast<int32_t>((w2_base + w2h.col_dir_off) >> 6);
              e[4] = static_cast<int32_t>((w2_base + w2h.col_dir_off + 256ULL) >> 6);
              e[5] = static_cast<int32_t>((w2_base + w2h.stream_off) >> 6);
              e[6] = static_cast<int32_t>(w2h.stream_u16);
              e[7] = e[8] = e[9] = e[10] = e[11] = 0;
              int32_t* const q = e8d + static_cast<size_t>(n_e8++) * 10;
              q[0] = 1536;
              q[1] = static_cast<int32_t>((w2_base + w2h.scales_off) >> 6);
              q[2] = static_cast<int32_t>((w2_base + w2h.scales_off + 64ULL) >> 6);
              q[3] = static_cast<int32_t>((w2h.scales_len - 64u) / 2u);
              q[4] = static_cast<int32_t>(lut_offs[h.tbl_w2_scale] >> 6);
              q[5] = static_cast<int32_t>(w2_rel_base +
                                          static_cast<uint64_t>(slot_k) *
                                              kV6MoeW2ScalesBytes);
              q[6] = 0;
              q[7] = 255;
              q[8] = 1;  // fused transpose into the batch-w2 scale layout
              q[9] = 0;
            }
            ++n_it;
          }
        }
        if (n_it == 0) continue;
        if (n_e8 > 0) {
          const uint64_t sc[2] = {out_total, slab_pool_bytes};
          void* const bufs[4] = {vk_ws_buf, dense_buf, slab_pool_buf, ws_buf};
          const uint64_t offs[4] = {e8_bank + static_cast<uint64_t>(t) * 1024ULL,
                                    0ULL, 0ULL, ws.v5_w1_scales.off};
          const uint64_t lens[4] = {static_cast<uint64_t>(n_e8) * 40ULL,
                                    dense_buf_bytes, slab_pool_bytes, out_total};
          if (Dispatch(kernels.k1_e8m0_batch, n_e8, 1, 1, sc, 2, bufs, offs,
                       lens, 4, 1) != 0)
            return -1;
        }
        if (do_w1) {
          const uint64_t sc[2] = {topk, slab_pool_bytes};
          void* const bufs[6] = {vk_ws_buf, vk_ws_buf, dense_buf, slab_pool_buf,
                                 ws_buf, vk_ws_buf};
          const uint64_t offs[6] = {
              vk.h_lat.off + static_cast<uint64_t>(t) * 768ULL * 4ULL,
              w1_bank + static_cast<uint64_t>(t) * 512ULL, 0ULL, 0ULL,
              ws.v5_w1_scales.off,
              vk.h_act.off + static_cast<uint64_t>(t) * hact_tok};
          const uint64_t lens[6] = {768ULL * 4ULL,
                                    static_cast<uint64_t>(n_it) * 48ULL,
                                    dense_buf_bytes, slab_pool_bytes,
                                    ws.v5_w1_scales.len, hact_tok};
          if (Dispatch(kernels.k1_huf_pair_w1_batch, kV6MoeW1GridX, n_it, 1, sc,
                       2, bufs, offs, lens, 6, 1) != 0)
            return -1;
        }
        if (do_w2) {
          const uint64_t sc[2] = {topk, slab_pool_bytes};
          void* const bufs[7] = {vk_ws_buf, vk_ws_buf, vk_ws_buf, dense_buf,
                                 slab_pool_buf, ws_buf, vk_ws_buf};
          const uint64_t offs[7] = {
              vk.h_act.off + static_cast<uint64_t>(t) * hact_tok,
              vk.top_w.off + static_cast<uint64_t>(t) * topk * 4ULL,
              w2_bank + static_cast<uint64_t>(t) * 512ULL, 0ULL, 0ULL,
              ws.v5_w2_scales.off,
              vk.slot_out.off + static_cast<uint64_t>(t) * so_tok};
          const uint64_t lens[7] = {hact_tok, static_cast<uint64_t>(topk) * 4ULL,
                                    static_cast<uint64_t>(n_it) * 48ULL,
                                    dense_buf_bytes, slab_pool_bytes,
                                    ws.v5_w2_scales.len, so_tok};
          if (Dispatch(kernels.k1_huf_pair_w2_zskip_batch, 8, n_it, 1, sc, 2,
                       bufs, offs, lens, 7, 1) != 0)
            return -1;
        }
      }
      return 0;
    }

    // v3 W2_RAW_KM fast batched unique-expert #884 verify_k kernels!
    cur_moe_is_v5 = false;
    cur_moe_combine_slots = topk * 32u;
    if (!kernels.vk_mxfp4_w1 || !kernels.vk_mxfp4_w2_raw) {
      SetDecodeError("missing nc16_mxfp4_w1_verify_k / w2_raw_verify_k kernels");
      return -1;
    }

    if (do_w1) {
      for (uint32_t i = 0; i < count; ++i) {
        const auto& ue = subset[i];
        const uint32_t na = ue.hdr.n_alive;
        const uint16_t tbl = ue.hdr.tbl_w1_nib;
        if (tbl >= NC16_DECODE_MAX_TABLES || !lut_valid[tbl]) {
          SetDecodeError("invalid v3 verify_k tbl_w1_nib");
          return -1;
        }
        const uint64_t s_base = SlotBaseOff(ue.slab_slot);
        const uint64_t u64 = static_cast<uint64_t>(ue.u_idx);
        const uint64_t tc_off = vk.u_tok_cnt.off + u64 * 64ULL;
        const uint64_t ti_off = vk.u_tok_ids.off + u64 * 64ULL;
        const uint64_t si_off = vk.u_slot_ids.off + u64 * 64ULL;
        const uint64_t tw_off = vk.u_weights.off + u64 * 64ULL;
        const uint64_t desc_off = vk.u_desc.off + u64 * 64ULL;
        const uint64_t cnt_off = vk.u_cnt.off + u64 * 32ULL * 4ULL;
        const uint64_t col_off = vk.u_col.off + u64 * 32ULL * 128ULL * 4ULL;

        *reinterpret_cast<int32_t*>(vk_ws_host + tc_off) =
            static_cast<int32_t>(ue.m_cnt);
        std::memcpy(vk_ws_host + ti_off, ue.tok_ids,
                    ue.m_cnt * sizeof(int32_t));
        std::memcpy(vk_ws_host + si_off, ue.slot_ids,
                    ue.m_cnt * sizeof(int32_t));
        std::memcpy(vk_ws_host + tw_off, ue.weights, ue.m_cnt * sizeof(float));
        int32_t* dp = reinterpret_cast<int32_t*>(vk_ws_host + desc_off);
        dp[0] = static_cast<int32_t>(na);
        dp[1] = 0;
        dp[2] = 0;
        dp[3] = static_cast<int32_t>(ue.hdr.w1_base_e8m0);
        dp[4] = 0;
        dp[5] = 0;
        dp[6] = 0;
        dp[7] = static_cast<int32_t>(ue.hdr.flags & NC16_SLAB_FLAG_W1_SCATTER);

        const uint64_t sc[5] = {k_cur, topk, 1ULL, na,
                                static_cast<uint64_t>(ue.hdr.w1_stream_len / 4u)};
        void* const bufs[13] = {vk_ws_buf,     vk_ws_buf,     param_f32_buf,
                                vk_ws_buf,     vk_ws_buf,     vk_ws_buf,
                                vk_ws_buf,     dense_buf,     slab_pool_buf,
                                slab_pool_buf, vk_ws_buf,     vk_ws_buf,
                                vk_ws_buf};
        const uint64_t offs[13] = {vk.h_lat.off,
                                   vk.u_count_one.off,
                                   slot_id_zero.off,
                                   tc_off,
                                   ti_off,
                                   si_off,
                                   desc_off,
                                   lut_offs[tbl],
                                   s_base + ue.hdr.w1_meta_off,
                                   s_base + ue.hdr.w1_stream_off,
                                   vk.h_act.off,
                                   cnt_off,
                                   col_off};
        const uint64_t lens[13] = {h_lat_len,
                                   4ULL,
                                   slot_id_zero.len,
                                   4ULL,
                                   64ULL,
                                   64ULL,
                                   32ULL,
                                   4096ULL,
                                   ue.hdr.w1_meta_len,
                                   ue.hdr.w1_stream_len,
                                   h_act_len,
                                   32ULL * 4ULL,
                                   32ULL * 128ULL * 4ULL};
        const int bar = (i + 1u == count) ? (do_w2 ? 1 : barrier_after_last) : 0;
        if (Dispatch(kernels.vk_mxfp4_w1, 32, 1, 1, sc, 5, bufs, offs, lens,
                     13, bar) != 0)
          return -1;
      }
    }

    if (do_w2) {
      for (uint32_t i = 0; i < count; ++i) {
        const auto& ue = subset[i];
        const uint64_t s_base = SlotBaseOff(ue.slab_slot);
        const uint64_t u64 = static_cast<uint64_t>(ue.u_idx);
        const uint64_t tc_off = vk.u_tok_cnt.off + u64 * 64ULL;
        const uint64_t ti_off = vk.u_tok_ids.off + u64 * 64ULL;
        const uint64_t si_off = vk.u_slot_ids.off + u64 * 64ULL;
        const uint64_t tw_off = vk.u_weights.off + u64 * 64ULL;
        const uint64_t desc_off = vk.u_desc.off + u64 * 64ULL;
        const uint64_t cnt_off = vk.u_cnt.off + u64 * 32ULL * 4ULL;
        const uint64_t col_off = vk.u_col.off + u64 * 32ULL * 128ULL * 4ULL;

        const uint64_t sc[5] = {k_cur, topk, 1ULL, 128ULL,
                                static_cast<uint64_t>(ue.hdr.w2_stream_len)};
        void* const bufs[14] = {vk_ws_buf,     vk_ws_buf,     param_f32_buf,
                                vk_ws_buf,     vk_ws_buf,     vk_ws_buf,
                                vk_ws_buf,     vk_ws_buf,     vk_ws_buf,
                                vk_ws_buf,     param_f32_buf, slab_pool_buf,
                                slab_pool_buf, vk_ws_buf};
        const uint64_t offs[14] = {vk.h_act.off,
                                   vk.u_count_one.off,
                                   slot_id_zero.off,
                                   tc_off,
                                   ti_off,
                                   si_off,
                                   tw_off,
                                   cnt_off,
                                   col_off,
                                   desc_off,
                                   kvalues_mxfp4.off,
                                   s_base + ue.hdr.w2_scales_off,
                                   s_base + ue.hdr.w2_stream_off,
                                   vk.slot_out.off};
        const uint64_t lens[14] = {h_act_len,
                                   4ULL,
                                   slot_id_zero.len,
                                   4ULL,
                                   64ULL,
                                   64ULL,
                                   64ULL,
                                   32ULL * 4ULL,
                                   32ULL * 128ULL * 4ULL,
                                   32ULL,
                                   kvalues_mxfp4.len,
                                   ue.hdr.w2_scales_len,
                                   ue.hdr.w2_stream_len,
                                   slot_out_v3_len};
        const int bar = (i + 1u == count) ? barrier_after_last : 0;
        if (Dispatch(kernels.vk_mxfp4_w2_raw, 32, 1, 1, sc, 5, bufs, offs, lens,
                     14, bar) != 0)
          return -1;
      }
    }
    return 0;
  }

  int VkRecordMoeMergeAndWrite(uint32_t k_cur, const nc16_block_desc_t& b,
                               int32_t abliterate) {
    // 1+2. Combine slots + latent_norm per token -> vk.routed_norm[k_cur, 768]
    const uint64_t n_comb = (cur_moe_is_v5 || cur_moe_is_v6)
                                ? static_cast<uint64_t>(cur_moe_combine_slots)
                                : static_cast<uint64_t>(topk * 32u);
    const uint64_t lat_s = static_cast<uint64_t>(expert_latent_dim) * 4ULL;
    if (cur_moe_is_v5 && kernels.tans_mxfp4_v5_w2_combine_rmsnorm &&
        expert_latent_dim == 768u) {
      const uint64_t c_sc[3] = {n_comb, F32ToU64(rms_eps), I32ToU64(1)};
      void* const c_bufs[3] = {vk_ws_buf, dense_buf, vk_ws_buf};
      const uint64_t c_offs[3] = {vk.slot_out.off, b.moe_latent_norm_w.off,
                                  vk.routed_norm.off};
      const uint64_t c_lens[3] = {k_cur * n_comb * 768ULL * 4ULL,
                                  b.moe_latent_norm_w.len, k_cur * lat_s};
      if (Dispatch(kernels.tans_mxfp4_v5_w2_combine_rmsnorm, 1, k_cur, 1, c_sc,
                   3, c_bufs, c_offs, c_lens, 3, 1) != 0)
        return -1;
    } else {
      if (cur_moe_is_v5 && kernels.tans_mxfp4_v5_w2_combine) {
        const uint64_t c_sc[1] = {n_comb};
        void* const c_bufs[2] = {vk_ws_buf, vk_ws_buf};
        const uint64_t c_offs[2] = {vk.slot_out.off, vk.routed_sum.off};
        const uint64_t c_lens[2] = {k_cur * n_comb * 768ULL * 4ULL,
                                    k_cur * 768ULL * 4ULL};
        if (Dispatch(kernels.tans_mxfp4_v5_w2_combine, 3, k_cur, 1, c_sc, 1,
                     c_bufs, c_offs, c_lens, 2, 1) != 0)
          return -1;
      } else {
        const uint64_t slot_tok_bytes = n_comb * 768ULL * 4ULL;
        const uint64_t rsum_tok_bytes = 768ULL * 4ULL;
        const uint64_t c_sc[1] = {n_comb};
        for (uint32_t t = 0; t < k_cur; ++t) {
          void* const c_bufs[2] = {vk_ws_buf, vk_ws_buf};
          const uint64_t c_offs[2] = {vk.slot_out.off + t * slot_tok_bytes,
                                      vk.routed_sum.off + t * rsum_tok_bytes};
          const uint64_t c_lens[2] = {slot_tok_bytes, rsum_tok_bytes};
          const int bar = (t + 1u == k_cur) ? 1 : 0;
          if (Dispatch(kernels.tans_mxfp4_w2_combine, 3, 1, 1, c_sc, 1, c_bufs,
                       c_offs, c_lens, 2, bar) != 0)
            return -1;
        }
      }

      // 2. latent_norm per token -> vk.routed_norm[k_cur, 768]
      const uint64_t n_sc[3] = {expert_latent_dim, F32ToU64(rms_eps), I32ToU64(1)};
      for (uint32_t t = 0; t < k_cur; ++t) {
        void* const n_bufs[3] = {vk_ws_buf, dense_buf, vk_ws_buf};
        const uint64_t n_offs[3] = {vk.routed_sum.off + t * lat_s,
                                    b.moe_latent_norm_w.off,
                                    vk.routed_norm.off + t * lat_s};
        const uint64_t n_lens[3] = {lat_s, b.moe_latent_norm_w.len, lat_s};
        const int bar = (t + 1u == k_cur) ? 1 : 0;
        if (Dispatch(kernels.rmsnorm_f32, 1, 1, 1, n_sc, 3, n_bufs, n_offs,
                     n_lens, 3, bar) != 0)
          return -1;
      }
    }

    // 3. Batched routed_expert_up_proj -> vk.routed_out[k_cur, 3072]
    if (DispatchDenseLinearEx(b.moe_up_proj, vk_ws_buf, vk.routed_norm.off,
                              k_cur * lat_s, vk_ws_buf, vk.routed_out.off,
                              k_cur * static_cast<uint64_t>(dim) * 4ULL, k_cur,
                              0, 1) != 0)
      return -1;

    // 4. vec_add(routed_out, shared_out -> upd) per token
    const uint32_t gx = (dim + 255u) / 256u;
    const uint64_t v_sc[1] = {dim};
    const uint64_t d_s = static_cast<uint64_t>(dim) * 4ULL;
    for (uint32_t t = 0; t < k_cur; ++t) {
      void* const v_bufs[3] = {vk_ws_buf, vk_ws_buf, vk_ws_buf};
      const uint64_t v_offs[3] = {vk.routed_out.off + t * d_s,
                                  vk.shared_out.off + t * d_s,
                                  vk.upd.off + t * d_s};
      const uint64_t v_lens[3] = {d_s, d_s, d_s};
      const int bar = (t + 1u == k_cur) ? 1 : 0;
      if (Dispatch(kernels.vec_add_f32, gx, 1, 1, v_sc, 1, v_bufs, v_offs,
                   v_lens, 3, bar) != 0)
        return -1;
    }

    // 5. write_streams + optional abliterate
    if (VkDispatchWriteStreams(k_cur, b.ffn_write_logit, b.ffn_ret_logit, 1) !=
        0)
      return -1;
    return VkDispatchMaybeAbliterate(k_cur, b, abliterate);
  }

  int VkRecordFinalReadoutAndLmHead(uint32_t k_cur, int32_t mode,
                                    float cs_margin, bool* out_used_pen) {
    *out_used_pen = false;
    if (mode == NC16_DECODE_NO_LOGITS) return 0;

    if (VkDispatchReadStreamsRmsNorm(k_cur, final_read_logit, final_norm_w,
                                     vk.x_norm, 1) != 0)
      return -1;

    if (pen_ready && mode == NC16_DECODE_GREEDY_CS && kernels.pen_eval_tau &&
        kernels.pen_collect && kernels.pen_eval_ids &&
        kernels.pen_fallback_scan && kernels.pen_argmax) {
      *out_used_pen = true;
      const uint32_t V = pen_vocab;
      const uint32_t K = pen_k;
      const uint32_t n_sh = std::min<uint32_t>(cs_n_shards, 256u);
      const uint32_t max_s = 8192u;
      const uint64_t x_len = static_cast<uint64_t>(k_cur) * K * 4ULL;
      const uint64_t ub_len = static_cast<uint64_t>(k_cur) * V * 4ULL;
      const uint64_t sh_len = static_cast<uint64_t>(k_cur) * n_sh * 4ULL;
      const uint64_t sl_len = static_cast<uint64_t>(k_cur) * 64ULL * 4ULL;
      const uint64_t sv_len = static_cast<uint64_t>(k_cur) * max_s * 4ULL;
      const uint64_t k4_len = static_cast<uint64_t>(k_cur) * 4ULL;

      // Zero per-token surv_cnt[k_cur] & overflow[k_cur] on host!
      std::memset(vk_ws_host + vk.lmh_surv_cnt.off, 0, k4_len);
      std::memset(vk_ws_host + vk.lmh_overflow.off, 0, k4_len);

      // 1. Batched Phase A screen: use #884 vk_lmh_screen_k{4,8,16} so 397 MiB
      //    q4_nib is read ONCE across all k_cur tokens!
      void* scr_k = nullptr;
      uint32_t kt = 4u;
      if (k_cur <= 4u && kernels.vk_lmh_screen_k4) {
        scr_k = kernels.vk_lmh_screen_k4;
        kt = 4u;
      } else if (k_cur <= 8u && kernels.vk_lmh_screen_k8) {
        scr_k = kernels.vk_lmh_screen_k8;
        kt = 8u;
      } else if (kernels.vk_lmh_screen_k16) {
        scr_k = kernels.vk_lmh_screen_k16;
        kt = 16u;
      }
      if (scr_k) {
        const uint32_t gy = (k_cur + kt - 1u) / kt;
        const uint64_t sc[3] = {V, K, k_cur};
        void* const bufs[9] = {vk_ws_buf, pen_buf,   pen_buf,
                               pen_buf,   vk_ws_buf, vk_ws_buf,
                               vk_ws_buf, vk_ws_buf, vk_ws_buf};
        const uint64_t offs[9] = {vk.x_norm.off,       pen_q4_nib_off,
                                  pen_q4_scale_off,    pen_rad_off,
                                  vk.lmh_ub.off,       vk.lmh_shard_ids.off,
                                  vk.lmh_shard_q.off,  vk.lmh_dummy_uc.off,
                                  vk.lmh_dummy_ov.off};
        const uint64_t lens[9] = {x_len,          pen_q4_nib_len,
                                  pen_q4_scale_len, pen_rad_len,
                                  ub_len,         sh_len,
                                  sh_len,         4ULL,
                                  4ULL};
        if (Dispatch(scr_k, n_sh, gy, 1, sc, 3, bufs, offs, lens, 9, 1) != 0)
          return -1;
      } else {
        const uint64_t sc[2] = {V, K};
        void* const bufs[9] = {vk_ws_buf, pen_buf,   pen_buf,
                               pen_buf,   vk_ws_buf, vk_ws_buf,
                               vk_ws_buf, vk_ws_buf, vk_ws_buf};
        const uint64_t offs[9] = {vk.x_norm.off,        pen_q4_nib_off,
                                  pen_q4_scale_off,     pen_rad_off,
                                  vk.lmh_ub.off,        vk.lmh_shard_ids.off,
                                  vk.lmh_shard_q.off,   vk.lmh_surv_cnt.off,
                                  vk.lmh_overflow.off};
        const uint64_t lens[9] = {x_len,          pen_q4_nib_len,
                                  pen_q4_scale_len, pen_rad_len,
                                  ub_len,         sh_len,
                                  sh_len,         k4_len,
                                  k4_len};
        if (Dispatch(kernels.pen_screen, n_sh, k_cur, 1, sc, 2, bufs, offs,
                     lens, 9, 1) != 0)
          return -1;
      }

      // 2..6. Native batched T=k_cur Penumbra Phase B exact top-1!
      {
        const uint64_t sc[4] = {V, K, pen_res_words_count, n_sh};
        void* const bufs[9] = {vk_ws_buf, pen_buf,   pen_buf,
                               pen_buf,   pen_buf,   pen_buf,
                               vk_ws_buf, vk_ws_buf, vk_ws_buf};
        const uint64_t offs[9] = {vk.x_norm.off,         pen_q4_nib_off,
                                  pen_q4_scale_off,      pen_row_off_off,
                                  pen_chunk_len_off,     pen_res_words_off,
                                  vk.lmh_shard_ids.off,  vk.lmh_shard_q.off,
                                  vk.lmh_shard_logits.off};
        const uint64_t lens[9] = {x_len,             pen_q4_nib_len,
                                  pen_q4_scale_len,  pen_row_off_len,
                                  pen_chunk_len_len, pen_res_words_len,
                                  sh_len,            sh_len,
                                  sl_len};
        if (Dispatch(kernels.pen_eval_tau, 64, k_cur, 1, sc, 4, bufs, offs,
                     lens, 9, 1) != 0)
          return -1;
      }
      {
        const uint64_t sc[3] = {V, max_s, F32ToU64(cs_margin)};
        void* const bufs[6] = {vk_ws_buf, vk_ws_buf, vk_ws_buf,
                               vk_ws_buf, vk_ws_buf, vk_ws_buf};
        const uint64_t offs[6] = {vk.lmh_ub.off,          vk.lmh_shard_logits.off,
                                  vk.lmh_tau.off,         vk.lmh_surv_cnt.off,
                                  vk.lmh_surv_ids.off,    vk.lmh_overflow.off};
        const uint64_t lens[6] = {ub_len, sl_len, k4_len,
                                  k4_len, sv_len, k4_len};
        if (Dispatch(kernels.pen_collect, 64, k_cur, 1, sc, 3, bufs, offs, lens,
                     6, 1) != 0)
          return -1;
      }
      {
        const uint64_t sc[4] = {V, K, pen_res_words_count, max_s};
        void* const bufs[9] = {vk_ws_buf, pen_buf,   pen_buf,
                               pen_buf,   pen_buf,   pen_buf,
                               vk_ws_buf, vk_ws_buf, vk_ws_buf};
        const uint64_t offs[9] = {vk.x_norm.off,        pen_q4_nib_off,
                                  pen_q4_scale_off,     pen_row_off_off,
                                  pen_chunk_len_off,    pen_res_words_off,
                                  vk.lmh_surv_ids.off,  vk.lmh_surv_cnt.off,
                                  vk.lmh_surv_logits.off};
        const uint64_t lens[9] = {x_len,             pen_q4_nib_len,
                                  pen_q4_scale_len,  pen_row_off_len,
                                  pen_chunk_len_len, pen_res_words_len,
                                  sv_len,            k4_len,
                                  sv_len};
        const uint32_t vk_eval_wgs = std::min<uint32_t>((max_s + 3u) / 4u, 1024u);
        if (Dispatch(kernels.pen_eval_ids, vk_eval_wgs, k_cur, 1, sc, 4, bufs,
                     offs, lens, 9, 1) != 0)
          return -1;
      }
      {
        const uint64_t sc[3] = {V, K, pen_res_words_count};
        void* const bufs[11] = {vk_ws_buf, pen_buf,   pen_buf,   pen_buf,
                                pen_buf,   pen_buf,   vk_ws_buf, vk_ws_buf,
                                vk_ws_buf, vk_ws_buf, vk_ws_buf};
        const uint64_t offs[11] = {vk.x_norm.off,       pen_q4_nib_off,
                                   pen_q4_scale_off,    pen_row_off_off,
                                   pen_chunk_len_off,   pen_res_words_off,
                                   vk.lmh_ub.off,       vk.lmh_tau.off,
                                   vk.lmh_overflow.off, vk.lmh_fb_ids.off,
                                   vk.lmh_fb_logits.off};
        const uint64_t lens[11] = {x_len,             pen_q4_nib_len,
                                   pen_q4_scale_len,  pen_row_off_len,
                                   pen_chunk_len_len, pen_res_words_len,
                                   ub_len,            k4_len,
                                   k4_len,            sh_len,
                                   sh_len};
        if (Dispatch(kernels.pen_fallback_scan, n_sh, k_cur, 1, sc, 3, bufs,
                     offs, lens, 11, 1) != 0)
          return -1;
      }
      {
        const uint64_t sc[3] = {V, max_s, n_sh};
        void* const bufs[8] = {vk_ws_buf, vk_ws_buf, vk_ws_buf, vk_ws_buf,
                               vk_ws_buf, vk_ws_buf, vk_ws_buf, vk_ws_buf};
        const uint64_t offs[8] = {vk.lmh_surv_cnt.off,  vk.lmh_overflow.off,
                                  vk.lmh_surv_ids.off,  vk.lmh_surv_logits.off,
                                  vk.lmh_fb_ids.off,    vk.lmh_fb_logits.off,
                                  vk.lmh_out_id.off,    vk.lmh_out_logit.off};
        const uint64_t lens[8] = {k4_len, k4_len, sv_len, sv_len,
                                  sh_len, sh_len, k4_len, k4_len};
        return Dispatch(kernels.pen_argmax, k_cur, 1, 1, sc, 3, bufs, offs,
                        lens, 8, 1);
      }
    }

    // Full batched dense output.weight fallback (when Penumbra disabled)
    if (output_weight.s1_len > 0) {
      return DispatchDenseLinearEx(
          output_weight, vk_ws_buf, vk.x_norm.off,
          static_cast<uint64_t>(k_cur) * output_weight.k_in * 4ULL, vk_ws_buf,
          vk.lmh_ub.off,
          static_cast<uint64_t>(k_cur) * output_weight.n_out * 4ULL, k_cur, 0,
          1);
    }
    return 0;
  }

  int VkRunMoeBodyAndChainTail(uint32_t b_idx, uint32_t* io_k_cur,
                               int32_t token_pos_start, int32_t abliterate,
                               int32_t mode, float cs_margin,
                               uint32_t match_len, uint32_t* out_next_moe_idx,
                               bool* out_used_pen, uint64_t* out_sig) {
    const auto& b = blocks[b_idx];
    uint32_t k_cur = *io_k_cur;
    const uint32_t moe_idx = static_cast<uint32_t>(b.moe_idx);
    const uint64_t t_route0 = NowUs();

    // 1. Round h_lat[0..k_cur-1] to BF16 & compute exact router top-10 in L1-cached
    //    stack buffers (eliminates uncached WC reads inside RLS PredictLayer!).
    float h_lat_loc[NC16_VERIFY_MAX_K * 768];
    float r_logits_loc[NC16_VERIFY_MAX_K * 512];
    float* h_lat_all = VkF32(vk.h_lat);
    std::memcpy(h_lat_loc, h_lat_all,
                static_cast<size_t>(k_cur) * expert_latent_dim * sizeof(float));
    std::memcpy(r_logits_loc, VkF32(vk.router_logits),
                static_cast<size_t>(k_cur) * n_experts * sizeof(float));
    const float* r_bias =
        (cached_router_biases.size() >=
         static_cast<size_t>(moe_idx + 1u) * n_experts)
            ? (cached_router_biases.data() +
               static_cast<size_t>(moe_idx) * n_experts)
            : reinterpret_cast<const float*>(param_f32_host +
                                             b.moe_router_biases.off);
    float* top_w_all = VkF32(vk.top_w);

    int32_t top10_k[NC16_VERIFY_MAX_K][16];
    float topw_k[NC16_VERIFY_MAX_K][16];
    float scores[512];
    float keys[512];
    int32_t order[512];

    for (uint32_t t = 0; t < k_cur; ++t) {
      float* hl = h_lat_loc + static_cast<size_t>(t) * expert_latent_dim;
      for (uint32_t i = 0; i < expert_latent_dim; ++i) {
        hl[i] = Bf16RoundF32(hl[i]);
      }
      const float* rl = r_logits_loc + static_cast<size_t>(t) * n_experts;
      for (uint32_t e = 0; e < n_experts; ++e) {
        float x = rl[e];
        if (x > 60.0f) x = 60.0f;
        if (x < -60.0f) x = -60.0f;
        const float s = 1.0f / (1.0f + expf(-x));
        scores[e] = s;
        keys[e] = s + r_bias[e];
        order[e] = static_cast<int32_t>(e);
      }
      std::partial_sort(order, order + topk, order + n_experts,
                        [&keys](int32_t a, int32_t b_id) {
                          if (keys[a] != keys[b_id]) return keys[a] > keys[b_id];
                          return a < b_id;
                        });
      float sum_s = 0.0f;
      for (uint32_t sk = 0; sk < topk; ++sk) {
        top10_k[t][sk] = order[sk];
        sum_s += scores[order[sk]];
      }
      const float inv_sum = (sum_s > 0.0f) ? (route_scale / sum_s) : 0.0f;
      for (uint32_t sk = 0; sk < topk; ++sk) {
        const float w = scores[order[sk]] * inv_sum;
        topw_k[t][sk] = w;
        top_w_all[t * topk + sk] = w;
      }
    }
    std::memcpy(h_lat_all, h_lat_loc,
                static_cast<size_t>(k_cur) * expert_latent_dim * sizeof(float));

    // 2. Stage-2 Mid-Layer Exact Causal Prefix Truncation BEFORE cache/io_uring!
    // Prefer OmniSuffix-2026 Cumulative SpecFit + HybridSpec gate (+40.7% over
    // #878 blind cap!); fall back to legacy SuffixTrie if only suffix_trie is set.
    if (omni_suffix != nullptr && vk_has_path_probs && k_cur > 1u) {
      uint32_t marginal_cold[NC16_VERIFY_MAX_K] = {};
      uint8_t seen_exp[512] = {};
      for (uint32_t t = 0; t < k_cur; ++t) {
        uint32_t dm = 0;
        for (uint32_t sk = 0; sk < topk; ++sk) {
          const int32_t eid = top10_k[t][sk];
          if (seen_exp[eid]) continue;
          seen_exp[eid] = 1;
          const int32_t iid =
              expert_map[static_cast<size_t>(moe_idx) * n_experts +
                         static_cast<size_t>(eid)];
          if (!cache->IsResident(iid) || item_to_slot[iid] < 0) {
            dm++;
          }
        }
        marginal_cold[t] = dm;
      }
      const uint32_t k_new = omni_suffix->MidLayerTruncateSpecFit(
          moe_idx, n_moe_layers, k_cur, vk_path_probs + 1, marginal_cold,
          vk_cum_cold_f64);
      if (k_new >= 1u && k_new < k_cur) {
        k_cur = k_new;
        *io_k_cur = k_cur;
        perf.verify_k_mid_truncations++;
      }
    } else if (suffix_trie != nullptr && k_cur > 1u && match_len > 0u) {
      uint32_t avg_cold[NC16_VERIFY_MAX_K] = {};
      uint8_t seen_exp[512] = {};
      for (uint32_t t = 0; t < k_cur; ++t) {
        uint32_t dm = 0;
        for (uint32_t sk = 0; sk < topk; ++sk) {
          const int32_t eid = top10_k[t][sk];
          if (seen_exp[eid]) continue;
          seen_exp[eid] = 1;
          const int32_t iid = expert_map[static_cast<size_t>(moe_idx) * n_experts +
                                         static_cast<size_t>(eid)];
          if (!cache->IsResident(iid) || item_to_slot[iid] < 0) {
            dm++;
          }
        }
        vk_cum_cold[t] += dm;
        avg_cold[t] = vk_cum_cold[t] / (moe_idx + 1u);
      }
      if (moe_idx >= 3u) {
        const uint32_t k_new =
            suffix_trie->MidLayerTruncate(k_cur, match_len, avg_cold);
        if (k_new >= 1u && k_new < k_cur) {
          k_cur = k_new;
          *io_k_cur = k_cur;
          perf.verify_k_mid_truncations++;
        }
      }
    }

    // Cache h_lat & top10 for clean RLS observation on verify_commit!
    for (uint32_t t = 0; t < k_cur; ++t) {
      std::memcpy(
          vk_rls_h_lat_cache.data() +
              (static_cast<size_t>(moe_idx) * vk_max_k + t) * expert_latent_dim,
          h_lat_loc + static_cast<size_t>(t) * expert_latent_dim,
          expert_latent_dim * sizeof(float));
      std::memcpy(
          vk_rls_top10_cache.data() +
              (static_cast<size_t>(moe_idx) * vk_max_k + t) * topk,
          top10_k[t], topk * sizeof(int32_t));
    }
    vk_rls_layer_valid[moe_idx] = 1;

    // 3. Deduplicate unique experts across t = 0..k_cur-1
    int32_t exp_to_u[512];
    std::memset(exp_to_u, -1, sizeof(exp_to_u));
    VkUniqueExpert unique_exps[NC16_VERIFY_MAX_K * 10];
    uint32_t n_unique = 0;
    for (uint32_t t = 0; t < k_cur; ++t) {
      for (uint32_t sk = 0; sk < topk; ++sk) {
        const int32_t eid = top10_k[t][sk];
        int32_t u = exp_to_u[eid];
        if (u < 0) {
          u = static_cast<int32_t>(n_unique++);
          exp_to_u[eid] = u;
          unique_exps[u] = {};
          unique_exps[u].item_id =
              expert_map[static_cast<size_t>(moe_idx) * n_experts +
                         static_cast<size_t>(eid)];
          unique_exps[u].u_idx = static_cast<uint32_t>(u);
        }
        auto& ue = unique_exps[u];
        ue.tok_ids[ue.m_cnt] = static_cast<int32_t>(t);
        ue.slot_ids[ue.m_cnt] = static_cast<int32_t>(sk);
        ue.weights[ue.m_cnt] = topw_k[t][sk];
        ue.m_cnt++;
      }
    }

    // 4. RLS prediction + UnifiedExpertCache access + pin all unique slots
    rls->PredictLayer(
        moe_idx, h_lat_loc,
        pred_all_buf.data() + static_cast<size_t>(moe_idx) * n_experts);
    if (moe_idx == 0) {
      cache->BeginToken(global_cache_tok, pred_all_buf.data());
    } else {
      cache->UpdateLayerPreds(static_cast<int32_t>(moe_idx),
                              pred_all_buf.data());
    }

    VkUniqueExpert hit_exps[NC16_VERIFY_MAX_K * 10];
    VkUniqueExpert miss_exps[NC16_VERIFY_MAX_K * 10];
    uint32_t n_hit = 0;
    uint32_t n_miss = 0;
    int32_t pinned_slots[NC16_VERIFY_MAX_K * 10];
    uint32_t n_pinned = 0;
    auto is_pinned = [&](int32_t s) -> bool {
      for (uint32_t p = 0; p < n_pinned; ++p) {
        if (pinned_slots[p] == s) return true;
      }
      return false;
    };

    for (uint32_t u = 0; u < n_unique; ++u) {
      auto& ue = unique_exps[u];
      const int32_t iid = ue.item_id;
      evicted_scratch.clear();
      const auto cres = cache->Access(iid, &evicted_scratch);
      for (int32_t ev_id : evicted_scratch) {
        if (ev_id >= 0 && static_cast<size_t>(ev_id) < item_to_slot.size()) {
          int32_t old_s = item_to_slot[ev_id];
          if (old_s >= 0) {
            item_to_slot[ev_id] = -1;
            SyncGpuSlotEntry(ev_id, -1, nullptr);
            if (is_pinned(old_s)) {
              deferred_free_slots.push_back(old_s);
            } else {
              ReturnFreeSlot(old_s);
            }
          }
        }
      }
      if (cres.hit && item_to_slot[iid] >= 0) {
        ue.slab_slot = item_to_slot[iid];
        ue.hdr = slot_hdrs[static_cast<size_t>(ue.slab_slot)];
        pinned_slots[n_pinned++] = ue.slab_slot;
        hit_exps[n_hit++] = ue;
      } else {
        int32_t ss = item_to_slot[iid];
        if (ss < 0) {
          ss = AllocFreeSlot(ItemClass(iid));
          if (ss < 0) {
            SetDecodeError("verify_k slab slot pool exhausted without eviction");
            return -1;
          }
          item_to_slot[iid] = ss;
        }
        ue.slab_slot = ss;
        pinned_slots[n_pinned++] = ss;
        miss_exps[n_miss++] = ue;
      }
    }
    // Track exact MoE SSD expert-union amortization (unique vs unbatched misses).
    perf.verify_k_expert_requests += static_cast<uint64_t>(k_cur) * topk;
    perf.verify_k_unique_experts += n_unique;
    perf.verify_k_unique_cold_misses += n_miss;
    for (uint32_t i = 0; i < n_miss; ++i) {
      perf.verify_k_unbatched_cold_misses += miss_exps[i].m_cnt;
    }
    perf.cpu_route_us += (NowUs() - t_route0);

    // 5. Submit batched O_DIRECT io_uring reads for ALL unique cold misses!
    if (n_miss > 0) {
      uring_reqs_scratch.clear();
      if (!slab_direct_io_safe) {
        if (fallback_bounce.NumSlots() < n_miss ||
            fallback_bounce.SlotBytes() < slab_slot_bytes) {
          if (!fallback_bounce.Allocate(std::max<uint32_t>(16u, n_miss),
                                        slab_slot_bytes)) {
            SetDecodeError("verify_k fallback bounce OOM");
            return -1;
          }
        }
      }
      for (uint32_t i = 0; i < n_miss; ++i) {
        const auto& ed = expert_toc[miss_exps[i].item_id];
        nc16::SlabReadRequest req;
        req.file_offset = ed.file_offset;
        req.length = ed.slab_bytes;
        req.dst = slab_direct_io_safe
                      ? static_cast<void*>(
                            slab_pool_host + SlotBaseOff(miss_exps[i].slab_slot))
                      : fallback_bounce.SlotPtr(i);
        req.user_tag = i + 1;
        req.is_prefetch = false;
        uring_reqs_scratch.push_back(req);
      }
      const uint64_t t_sub0 = NowUs();
      int rc = uring->SubmitAsync(uring_reqs_scratch);
      perf.uring_wait_us += (NowUs() - t_sub0);
      if (rc != 0) {
        SetDecodeError("verify_k uring->SubmitAsync failed rc=" +
                       std::to_string(rc));
        return -1;
      }
      if (slab_direct_io_safe) {
        perf.zero_copy_slab_reads += n_miss;
      } else {
        perf.bounce_slab_reads += n_miss;
      }
    }

    // Zero vk.slot_out ONLY on v3 (v5 zskip/rm explicitly writes all 768 outputs
    // including zero-active chunks, and skips col_len==0 dead cols -> 0 CPU memset!).
    if (archive_version != NC16_VERSION_V5) {
      std::memset(vk_ws_host + vk.slot_out.off, 0,
                  static_cast<uint64_t>(k_cur) * topk * 32ULL * 768ULL * 4ULL);
    }

    // 6. GPU Batch 1 (overlapped with NVMe!): hit experts + Mixer + Shared!
    if (nc16_hal_batch_begin(hal) != 0) {
      SetDecodeError(nc16_hal_last_error());
      return -1;
    }
    if (n_hit > 0 && archive_version == NC16_VERSION_V5) {
      if (VkDispatchUniqueExpertsW1W2(k_cur, hit_exps, n_hit, /*do_w1=*/true,
                                      /*do_w2=*/true, 0) != 0)
        return -1;
      if (VkDispatchReadStreamsRmsNorm(k_cur, b.attn_read_logit, b.attn_norm_w,
                                       vk.x_norm, 1) != 0)
        return -1;
    } else {
      if (n_hit > 0) {
        if (VkDispatchUniqueExpertsW1W2(k_cur, hit_exps, n_hit, /*do_w1=*/true,
                                        /*do_w2=*/false, 0) != 0)
          return -1;
      }
      if (VkDispatchReadStreamsRmsNorm(k_cur, b.attn_read_logit, b.attn_norm_w,
                                       vk.x_norm, 1) != 0)
        return -1;
      if (n_hit > 0) {
        if (VkDispatchUniqueExpertsW1W2(k_cur, hit_exps, n_hit, /*do_w1=*/false,
                                        /*do_w2=*/true, 0) != 0)
          return -1;
      }
    }
    if (b.ltype == NC16_BLOCK_SHORTCUT_MOE_GDP) {
      if (VkDispatchGdpMixer(k_cur, b, vk.x_norm, vk.upd) != 0) return -1;
    } else {
      if (VkDispatchDsaMixer(k_cur, b, token_pos_start, vk.x_norm, vk.upd) != 0)
        return -1;
    }
    if (VkDispatchWriteStreams(k_cur, b.attn_write_logit, b.attn_ret_logit,
                               1) != 0)
      return -1;
    if (VkRecordSharedExperts(k_cur, b) != 0) return -1;

    if (n_miss > 0) {
      uint64_t b1_sig = 0;
      if (SubmitAsync(&b1_sig, /*device_only=*/true) != 0) return -1;

      const uint64_t t_io0 = NowUs();
      uring_comps_scratch.clear();
      int rc = uring->WaitCompletions(n_miss, &uring_comps_scratch);
      perf.uring_wait_us += (NowUs() - t_io0);
      if (rc != 0) {
        SetDecodeError("verify_k uring->WaitCompletions failed rc=" +
                       std::to_string(rc));
        return -1;
      }

      for (uint32_t i = 0; i < n_miss; ++i) {
        const auto& ed = expert_toc[miss_exps[i].item_id];
        uint8_t* dst_slot =
            slab_pool_host + SlotBaseOff(miss_exps[i].slab_slot);
        if (!slab_direct_io_safe) {
          std::memcpy(dst_slot, fallback_bounce.SlotPtr(i), ed.slab_bytes);
        }
        nc16_expert_slab_hdr_t sh;
        std::memcpy(&sh, dst_slot, sizeof(sh));
        if (sh.magic != NC16_SLAB_MAGIC) {
          SetDecodeError("verify_k corrupt expert slab magic after O_DIRECT read");
          return -1;
        }
        slot_hdrs[static_cast<size_t>(miss_exps[i].slab_slot)] = sh;
        SyncGpuSlotEntry(miss_exps[i].item_id, miss_exps[i].slab_slot, &sh);
        miss_exps[i].hdr = sh;
      }

      if (nc16_hal_batch_begin(hal) != 0) {
        SetDecodeError(nc16_hal_last_error());
        return -1;
      }
      if (VkDispatchUniqueExpertsW1W2(k_cur, miss_exps, n_miss, /*do_w1=*/true,
                                      /*do_w2=*/true, 1,
                                      /*desc_base=*/n_hit) != 0)
        return -1;
    }

    // 7. Merge routed + shared + chain tail non-MoE blocks + next Step A or lm_head
    if (VkRecordMoeMergeAndWrite(k_cur, b, abliterate) != 0) return -1;

    if (BisectActive()) {
      // NC16_VK_BISECT: skip the chain tail so the caller can sync + dump
      // after every single block; next block is always b_idx + 1.
      if (out_next_moe_idx) *out_next_moe_idx = b_idx + 1u;
      return SubmitAsync(out_sig);
    }

    uint32_t next_i = b_idx + 1u;
    while (next_i < blocks.size() &&
           (blocks[next_i].ltype == NC16_BLOCK_MLP ||
            blocks[next_i].ltype == NC16_BLOCK_LINEAR_ATTN)) {
      if (VkRecordNonMoeBlock(k_cur, blocks[next_i], abliterate) != 0)
        return -1;
      next_i++;
    }
    if (next_i < blocks.size()) {
      if (VkRecordMoeStepA(k_cur, blocks[next_i]) != 0) return -1;
    } else {
      if (VkRecordFinalReadoutAndLmHead(k_cur, mode, cs_margin,
                                        out_used_pen) != 0)
        return -1;
    }
    if (out_next_moe_idx) *out_next_moe_idx = next_i;
    return SubmitAsync(out_sig);
  }

  int VkReplayGdpRollback(uint32_t n_accepted_inputs) {
    if (!gdp_state_host || gdp_state_backup.size() != gdp_state_bytes) {
      SetDecodeError("missing gdp_state_host/backup for verify_k rollback");
      return -1;
    }
    std::memcpy(gdp_state_host, gdp_state_backup.data(), gdp_state_bytes);
    return VkDispatchGpuReplaySteps(n_accepted_inputs);
  }

  int VkDispatchGpuReplaySteps(uint32_t n_accepted_inputs) {
    if (n_accepted_inputs == 0) return 0;

    if (nc16_hal_batch_begin(hal) != 0) {
      SetDecodeError(nc16_hal_last_error());
      return -1;
    }
    for (const auto& b : blocks) {
      if (b.ltype == NC16_BLOCK_LINEAR_ATTN ||
          b.ltype == NC16_BLOCK_SHORTCUT_MOE_GDP) {
        if (VkDispatchGdpStepSeq(b.gdp_idx, b, n_accepted_inputs) != 0)
          return -1;
      }
    }
    uint64_t sig = 0;
    if (SubmitAsync(&sig) != 0) return -1;
    return WaitSignal(sig);
  }
};

// Exact BF16 uint16 row decoders for building zero-duplicate Penumbra from .nc16 (v3 or v5).
inline void DecodeOutputWeightRowBf16V3ToU16(
    uint32_t row, uint32_t k_dim, const uint32_t* lut, const int32_t* row_meta,
    const uint32_t* stream, const int32_t* sm_i32, uint16_t* out_u16) {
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
      const uint32_t w0 = (static_cast<uint32_t>((sm32 << 24) >> 8) & m_sm) | (e0 & m_exp);
      const uint32_t w1 = (static_cast<uint32_t>((sm32 << 16) >> 8) & m_sm) | (e1 & m_exp);
      const uint32_t w2 = (static_cast<uint32_t>((sm32 << 8) >> 8) & m_sm) | (e2 & m_exp);
      const uint32_t w3 = (static_cast<uint32_t>(sm32 >> 8) & m_sm) | (e3 & m_exp);
      uint16_t* dst = out_u16 + j * 16u + q * 4u;
      dst[0] = static_cast<uint16_t>(w0 >> 16);
      dst[1] = static_cast<uint16_t>(w1 >> 16);
      dst[2] = static_cast<uint16_t>(w2 >> 16);
      dst[3] = static_cast<uint16_t>(w3 >> 16);
    }
  }
}

inline void DecodeOutputWeightGroupBf16V5ToU16(
    uint32_t g, uint32_t n_rows, uint32_t k_dim, uint32_t shift_mode,
    const uint32_t* lut, const uint32_t* row_meta2, const uint32_t* grp_base,
    const uint8_t* base_sorted, const uint32_t* stream, size_t stream_words,
    const uint32_t* sm6, uint16_t* dst_bf16) {
  const size_t k16 = k_dim >> 4;
  const size_t r0 = static_cast<size_t>(g) * 64u;
  const size_t r1 = std::min<size_t>(r0 + 64u, n_rows);
  const size_t gbase = grp_base[g];
  for (size_t i = r0; i < r1; ++i) {
    const size_t l = i - r0;
    const uint32_t m0 = row_meta2[i * 2u + 0];
    const uint32_t m1 = row_meta2[i * 2u + 1];
    uint32_t st[4] = {m0 & 0x3FFu, (m0 >> 10) & 0x3FFu, (m0 >> 20) & 0x3FFu,
                      m1 & 0x3FFu};
    const uint32_t orig_r = (m1 >> 10) & 0x3FFFFFu;
    if (orig_r >= n_rows) continue;
    const uint8_t rb = (shift_mode == NC16_BFK2_SHIFT_CONST)
                           ? base_sorted[0]
                           : ((shift_mode == NC16_BFK2_SHIFT_ROW) ? base_sorted[i]
                                                                  : 0u);
    uint16_t* out_row = dst_bf16 + static_cast<size_t>(orig_r) * k_dim;
    size_t pos = gbase + l;
    uint64_t bb = 0;
    int32_t ba = 0;
    for (size_t j = 0; j < k16; ++j) {
      const size_t base_sm = (static_cast<size_t>(g) * k16 + j) * 3u * 64u + l;
      const uint32_t p0 = sm6[base_sm + 0u];
      const uint32_t p1 = sm6[base_sm + 64u];
      const uint32_t p2 = sm6[base_sm + 128u];
      const uint32_t qv[4] = {p0 & 0xFFFFFFu,
                              (p0 >> 24) | ((p1 & 0xFFFFu) << 8),
                              (p1 >> 16) | ((p2 & 0xFFu) << 16), p2 >> 8};
      for (int q = 0; q < 4; ++q) {
        const uint32_t e[4] = {lut[st[0]], lut[st[1]], lut[st[2]], lut[st[3]]};
        uint8_t de[4], m2[4];
        for (int lane = 0; lane < 4; ++lane) {
          if (e[lane] & 0x80000000u) {
            if (ba < 10) {
              const uint32_t w = (pos < stream_words) ? stream[pos] : 0u;
              pos += 64u;
              bb |= static_cast<uint64_t>(w) << static_cast<uint32_t>(ba);
              ba += 32;
            }
            const uint32_t raw10 = static_cast<uint32_t>(bb) & 0x3FFu;
            bb >>= 10;
            ba -= 10;
            de[lane] = static_cast<uint8_t>(raw10 >> 2);
            m2[lane] = static_cast<uint8_t>(raw10 & 3u);
          } else {
            const uint32_t sym = (e[lane] >> 24) & 0x3Fu;
            de[lane] = static_cast<uint8_t>(static_cast<int>(sym >> 2) +
                                            NC16_V5_BFK2_DMIN);
            m2[lane] = static_cast<uint8_t>(sym & 3u);
          }
        }
        for (int lane = 0; lane < 4; ++lane) {
          if (ba < 16) {
            const uint32_t w = (pos < stream_words) ? stream[pos] : 0u;
            pos += 64u;
            bb |= static_cast<uint64_t>(w) << static_cast<uint32_t>(ba);
            ba += 32;
          }
          const uint32_t nb = (e[lane] >> 10) & 15u;
          const uint32_t mk = (e[lane] >> 14) & 0x1FFu;
          st[lane] = (e[lane] & 0x3FFu) + (static_cast<uint32_t>(bb) & mk);
          bb >>= nb;
          ba -= static_cast<int32_t>(nb);
          const size_t c = (j << 4) + static_cast<size_t>(q) * 4u + static_cast<size_t>(lane);
          const uint8_t b = (shift_mode == NC16_BFK2_SHIFT_COL) ? base_sorted[c] : rb;
          const uint8_t exp = static_cast<uint8_t>(de[lane] + b);
          const uint32_t a = (qv[q] >> (lane * 6)) & 0x3Fu;
          const uint16_t sign = static_cast<uint16_t>((a & 0x20u) << 10);
          const uint16_t mant5 = static_cast<uint16_t>(a & 0x1Fu);
          out_row[c] = static_cast<uint16_t>(
              sign | (static_cast<uint16_t>(exp) << 7) |
              (static_cast<uint16_t>(m2[lane]) << 5) | mant5);
        }
      }
    }
  }
}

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

uint64_t PenumbraHash64(const void* data, size_t len, uint64_t seed = 14695981039346656037ULL) {
  const uint8_t* p = static_cast<const uint8_t*>(data);
  uint64_t h = seed;
  for (size_t i = 0; i < len; ++i) {
    h ^= static_cast<uint64_t>(p[i]);
    h *= 1099511628211ULL;
  }
  return h;
}

uint64_t ComputePenumbraHalLayout(const nc16::PenumbraFileHeader& hdr,
                                  uint64_t* o_nib, uint64_t* o_sc,
                                  uint64_t* o_rad, uint64_t* o_roff,
                                  uint64_t* o_clen, uint64_t* o_res,
                                  uint64_t* o_wrad = nullptr,
                                  uint64_t* o_invd = nullptr) {
  uint64_t cur = 0;
  const uint64_t nib = cur;
  cur = nc16_align_up(cur + hdr.q4_nib_bytes, NC16_PAGE_ALIGN);
  const uint64_t sc = cur;
  cur = nc16_align_up(cur + hdr.q4_scale_bytes, NC16_PAGE_ALIGN);
  const uint64_t rad = cur;
  cur = nc16_align_up(cur + hdr.rad_bytes, NC16_PAGE_ALIGN);
  const uint64_t roff = cur;
  cur = nc16_align_up(cur + hdr.row_off_bytes, NC16_STREAM_ALIGN);
  const uint64_t clen = cur;
  cur = nc16_align_up(cur + hdr.chunk_len_bytes, NC16_STREAM_ALIGN);
  const uint64_t res = cur;
  cur = nc16_align_up(cur + hdr.res_words_bytes, NC16_PAGE_ALIGN);
  const uint64_t wrad = cur;
  const uint64_t wrad_bytes = static_cast<uint64_t>(hdr.vocab_size) * sizeof(float);
  cur = nc16_align_up(cur + wrad_bytes, NC16_STREAM_ALIGN);
  const uint64_t invd = cur;
  const uint64_t invd_bytes = static_cast<uint64_t>(hdr.hidden_dim) * sizeof(float);
  cur = nc16_align_up(cur + invd_bytes, NC16_PAGE_ALIGN);
  if (o_nib) *o_nib = nib;
  if (o_sc) *o_sc = sc;
  if (o_rad) *o_rad = rad;
  if (o_roff) *o_roff = roff;
  if (o_clen) *o_clen = clen;
  if (o_res) *o_res = res;
  if (o_wrad) *o_wrad = wrad;
  if (o_invd) *o_invd = invd;
  return cur;
}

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

uint64_t nc16_decode_verify_k_ws_bytes(uint32_t max_k, uint32_t vocab_size) {
  if (max_k == 0 || max_k > NC16_VERIFY_MAX_K) return 0;
  return ComputeVkWsLayout(max_k, vocab_size, nullptr);
}

int nc16_penumbra_ensure_file_from_nc16(const char* nc16_path,
                                        const char* penumbra_path,
                                        uint32_t expected_crc32,
                                        uint64_t* out_total_hal_bytes) {
  g_decode_error.clear();
  if (!nc16_path || !penumbra_path || !penumbra_path[0]) {
    SetDecodeError("nc16_penumbra_ensure_file_from_nc16: invalid args");
    return -1;
  }
  const std::string crc_path = std::string(penumbra_path) + ".crc32";

  // 1. Fast path: valid cached .penumbra file already on disk!
  {
    int fd = ::open(penumbra_path, O_RDONLY | O_CLOEXEC);
    if (fd >= 0) {
      nc16::PenumbraFileHeader hdr = {};
      struct stat st = {};
      bool ok = (::fstat(fd, &st) == 0) &&
                ReadFullFd(fd, &hdr, sizeof(hdr), 0) &&
                hdr.magic == nc16::kPenumbraMagic &&
                hdr.version == nc16::kPenumbraVersion &&
                hdr.vocab_size > 0 && hdr.hidden_dim > 0;
      const uint64_t expect_file_sz =
          sizeof(hdr) + hdr.q4_nib_bytes + hdr.q4_scale_bytes + hdr.rad_bytes +
          hdr.row_off_bytes + hdr.chunk_len_bytes + hdr.res_words_bytes;
      ok = ok && (static_cast<uint64_t>(st.st_size) == expect_file_sz);
      ::close(fd);
      if (ok && expected_crc32 != 0) {
        int cfd = ::open(crc_path.c_str(), O_RDONLY | O_CLOEXEC);
        if (cfd >= 0) {
          PenumbraCrcSidecar sc = {};
          if (!ReadFullFd(cfd, &sc, sizeof(sc), 0) ||
              std::memcmp(sc.magic, "NCPBCRC1", 8) != 0 ||
              sc.output_crc32 != expected_crc32 ||
              sc.vocab_size != hdr.vocab_size ||
              sc.hidden_dim != hdr.hidden_dim) {
            ok = false;
          }
          ::close(cfd);
        }
      }
      if (ok) {
        if (out_total_hal_bytes) {
          *out_total_hal_bytes = ComputePenumbraHalLayout(
              hdr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
        }
        return 0;
      }
    }
  }

  // 2. Build from .nc16 output.weight (streaming decode -> PackFromBf16 -> save)
  int fd = ::open(nc16_path, O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    SetDecodeError(std::string("failed to open .nc16: ") + nc16_path);
    return -1;
  }

  nc16_global_header_t gh = {};
  if (!ReadFullFd(fd, &gh, sizeof(gh), 0) ||
      std::memcmp(gh.magic, NC16_MAGIC_BYTES, 8) != 0) {
    ::close(fd);
    SetDecodeError("bad .nc16 global header while building Penumbra");
    return -1;
  }

  // Find output.weight in dense_toc
  std::vector<nc16_tensor_desc_t> dtoc(gh.dense_toc_count);
  if (gh.dense_toc_count == 0 ||
      !ReadFullFd(fd, dtoc.data(),
                  static_cast<uint64_t>(gh.dense_toc_count) *
                      sizeof(nc16_tensor_desc_t),
                  gh.dense_toc_offset)) {
    ::close(fd);
    SetDecodeError("failed reading dense_toc for Penumbra build");
    return -1;
  }

  const nc16_tensor_desc_t* out_td = nullptr;
  for (const auto& td : dtoc) {
    if (std::strncmp(td.name, "output.weight", sizeof(td.name)) == 0) {
      out_td = &td;
      break;
    }
  }
  if (!out_td) {
    ::close(fd);
    SetDecodeError("output.weight not found in .nc16 dense_toc");
    return -1;
  }

  const uint32_t V = out_td->shape[0];
  const uint32_t K = out_td->shape[1];
  if (V == 0 || K == 0 || (K % 128u) != 0) {
    ::close(fd);
    SetDecodeError("invalid output.weight shape for Penumbra");
    return -1;
  }

  // Load the required tANS LUT if compressed
  std::vector<uint32_t> lut(1024u, 0u);
  if (out_td->codec != NC16_CODEC_RAW) {
    std::vector<uint8_t> tbl_blob(gh.tans_tables_bytes);
    if (!ReadFullFd(fd, tbl_blob.data(), gh.tans_tables_bytes,
                    gh.tans_tables_offset)) {
      ::close(fd);
      SetDecodeError("failed reading tans_tables for Penumbra build");
      return -1;
    }
    bool found_lut = false;
    uint64_t pos = 0;
    for (uint32_t i = 0; i < gh.tans_tables_count; ++i) {
      if (pos + sizeof(nc16_tans_table_hdr_t) > tbl_blob.size()) break;
      nc16_tans_table_hdr_t th = {};
      std::memcpy(&th, tbl_blob.data() + pos, sizeof(th));
      if (th.table_id == out_td->table_id && th.dtable_bytes == 4096u) {
        std::memcpy(lut.data(), tbl_blob.data() + pos + sizeof(th), 4096u);
        found_lut = true;
        break;
      }
      pos += nc16_align_up(sizeof(th) + th.dtable_bytes, NC16_STREAM_ALIGN);
    }
    if (!found_lut) {
      ::close(fd);
      SetDecodeError("output.weight LUT not found in .nc16");
      return -1;
    }
  }

  // Read ONLY output.weight packed payload bytes, decode to BF16, and free!
  const uint64_t s2_off =
      (out_td->codec == NC16_CODEC_RAW) ? 0ULL : nc16_tensor_stream2_off(out_td);
  const uint64_t packed_len = (out_td->codec == NC16_CODEC_RAW)
                                  ? static_cast<uint64_t>(out_td->stream0_bytes)
                                  : (s2_off + out_td->stream2_bytes);

  std::vector<uint16_t> w_bf16(static_cast<size_t>(V) * K);
  uint32_t n_threads = std::thread::hardware_concurrency();
  if (n_threads == 0) n_threads = 8;
  if (n_threads > 16) n_threads = 16;

  if (out_td->codec == NC16_CODEC_RAW) {
    if (!ReadFullFd(fd, w_bf16.data(), static_cast<uint64_t>(V) * K * 2ULL,
                    out_td->file_offset)) {
      ::close(fd);
      SetDecodeError("failed reading RAW output.weight");
      return -1;
    }
    ::close(fd);
  } else {
    std::vector<uint8_t> payload(packed_len);
    const bool r_ok = ReadFullFd(fd, payload.data(), packed_len, out_td->file_offset);
    ::close(fd);
    if (!r_ok) {
      SetDecodeError("failed reading compressed output.weight");
      return -1;
    }
    if (out_td->codec == NC16_CODEC_BF16_TANS_W64) {
      const int32_t* row_meta = reinterpret_cast<const int32_t*>(payload.data());
      const uint32_t* stream =
          reinterpret_cast<const uint32_t*>(payload.data() + out_td->stream1_off);
      const int32_t* sm_i32 =
          reinterpret_cast<const int32_t*>(payload.data() + s2_off);
      std::vector<std::thread> ths;
      ths.reserve(n_threads);
      for (uint32_t tid = 0; tid < n_threads; ++tid) {
        ths.emplace_back([&, tid]() {
          for (uint32_t r = tid; r < V; r += n_threads) {
            DecodeOutputWeightRowBf16V3ToU16(
                r, K, lut.data(), row_meta, stream, sm_i32,
                w_bf16.data() + static_cast<size_t>(r) * K);
          }
        });
      }
      for (auto& th : ths) th.join();
    } else if (out_td->codec == NC16_CODEC_BF16_SHIFT_K2) {
      const uint32_t shift_mode = out_td->flags & NC16_BFK2_SHIFT_MASK;
      const uint64_t meta2_len = static_cast<uint64_t>(V) * 8ULL;
      const uint32_t n_grp = (V + 63u) / 64u;
      const uint64_t gb_off = nc16_align_up(meta2_len, NC16_STREAM_ALIGN);
      const uint64_t sh_off =
          nc16_align_up(gb_off + static_cast<uint64_t>(n_grp) * 4ULL,
                        NC16_STREAM_ALIGN);
      const uint32_t* row_meta2 =
          reinterpret_cast<const uint32_t*>(payload.data());
      const uint32_t* grp_base =
          reinterpret_cast<const uint32_t*>(payload.data() + gb_off);
      const uint8_t* base_sorted = payload.data() + sh_off;
      const uint32_t* stream =
          reinterpret_cast<const uint32_t*>(payload.data() + out_td->stream1_off);
      const size_t stream_words = out_td->stream1_bytes / 4u;
      const uint32_t* sm6 =
          reinterpret_cast<const uint32_t*>(payload.data() + s2_off);
      std::vector<std::thread> ths;
      ths.reserve(n_threads);
      for (uint32_t tid = 0; tid < n_threads; ++tid) {
        ths.emplace_back([&, tid]() {
          for (uint32_t g = tid; g < n_grp; g += n_threads) {
            DecodeOutputWeightGroupBf16V5ToU16(
                g, V, K, shift_mode, lut.data(), row_meta2, grp_base,
                base_sorted, stream, stream_words, sm6, w_bf16.data());
          }
        });
      }
      for (auto& th : ths) th.join();
    } else {
      SetDecodeError("unsupported output.weight codec for Penumbra build");
      return -1;
    }
    // Release compressed payload immediately before packing Penumbra!
    std::vector<uint8_t>().swap(payload);
  }

  nc16::PenumbraLmHead pen;
  if (!pen.PackFromBf16(w_bf16.data(), V, K, n_threads)) {
    SetDecodeError("PenumbraLmHead::PackFromBf16 failed");
    return -1;
  }
  std::vector<uint16_t>().swap(w_bf16);

  const std::string tmp_path = std::string(penumbra_path) + ".tmp";
  if (!pen.SaveToFile(tmp_path.c_str())) {
    ::unlink(tmp_path.c_str());
    SetDecodeError(std::string("failed writing Penumbra file: ") + tmp_path);
    return -1;
  }
  if (::rename(tmp_path.c_str(), penumbra_path) != 0) {
    ::unlink(tmp_path.c_str());
    SetDecodeError("failed renaming .penumbra.tmp");
    return -1;
  }

  // Write CRC32 sidecar for instant validation on subsequent opens
  {
    PenumbraCrcSidecar sc = {};
    std::memcpy(sc.magic, "NCPBCRC1", 8);
    sc.output_crc32 = expected_crc32 ? expected_crc32 : out_td->crc32;
    sc.vocab_size = V;
    sc.hidden_dim = K;
    int cfd = ::open(crc_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC,
                     0644);
    if (cfd >= 0) {
      (void)WriteFullFd(cfd, &sc, sizeof(sc), 0);
      ::close(cfd);
    }
  }

  if (out_total_hal_bytes) {
    nc16::PenumbraFileHeader hdr = {};
    hdr.q4_nib_bytes = static_cast<uint64_t>(pen.q4_nib.size()) * sizeof(int32_t);
    hdr.q4_scale_bytes =
        static_cast<uint64_t>(pen.q4_scale.size()) * sizeof(uint16_t);
    hdr.rad_bytes = static_cast<uint64_t>(pen.rad.size()) * sizeof(float);
    hdr.row_off_bytes =
        static_cast<uint64_t>(pen.row_off.size()) * sizeof(uint32_t);
    hdr.chunk_len_bytes =
        static_cast<uint64_t>(pen.chunk_len.size()) * sizeof(uint8_t);
    hdr.res_words_bytes =
        static_cast<uint64_t>(pen.res_words.size()) * sizeof(uint32_t);
    *out_total_hal_bytes = ComputePenumbraHalLayout(
        hdr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
  }
  return 0;
}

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
  ctx->suffix_trie = static_cast<nc16::SuffixTrie*>(init->suffix_trie);

  ctx->dense_buf = init->dense_buf;
  ctx->dense_host = static_cast<uint8_t*>(init->dense_host_ptr);
  ctx->param_f32_buf = init->param_f32_buf;
  ctx->param_f32_host = static_cast<uint8_t*>(init->param_f32_host_ptr);
  ctx->slab_pool_buf = init->slab_pool_buf;
  ctx->slab_pool_host = static_cast<uint8_t*>(init->slab_pool_host_ptr);
  ctx->ws_buf = init->ws_buf;
  ctx->ws_host = static_cast<uint8_t*>(init->ws_host_ptr);
  ctx->gdp_state_buf = init->gdp_state_buf;
  ctx->gdp_state_host = static_cast<uint8_t*>(init->gdp_state_host_ptr);
  ctx->gdp_state_bytes = init->gdp_state_bytes;
  ctx->dsa_hot_kv_buf = init->dsa_hot_kv_buf;
  ctx->dsa_hot_kv_host = static_cast<float*>(init->dsa_hot_kv_host_ptr);
  ctx->ablit_buf = init->ablit_buf;
  ctx->vk_ws_buf = init->vk_ws_buf;
  ctx->vk_ws_host = static_cast<uint8_t*>(init->vk_ws_host_ptr);
  ctx->vk_ws_bytes = init->vk_ws_bytes;
  ctx->vk_max_k = std::min<uint32_t>(init->vk_max_k, NC16_VERIFY_MAX_K);
  ctx->archive_version = init->archive_version ? init->archive_version : 3u;
  if (ctx->vk_max_k > 0 && ctx->vk_ws_buf && ctx->vk_ws_host) {
    const uint64_t need =
        ComputeVkWsLayout(ctx->vk_max_k, init->vocab_size, &ctx->vk);
    if (ctx->vk_ws_bytes < need) {
      SetDecodeError("vk_ws_buf too small: need " + std::to_string(need));
      return nullptr;
    }
    *reinterpret_cast<int32_t*>(ctx->vk_ws_host + ctx->vk.u_count_one.off) = 1;
    if (ctx->gdp_state_bytes > 0) {
      ctx->gdp_state_backup.resize(ctx->gdp_state_bytes);
    }
    ctx->vk_rls_h_lat_cache.assign(
        static_cast<size_t>(init->n_moe_layers) * ctx->vk_max_k *
            init->expert_latent_dim,
        0.0f);
    ctx->vk_rls_top10_cache.assign(
        static_cast<size_t>(init->n_moe_layers) * ctx->vk_max_k * init->topk,
        0);
    ctx->vk_rls_layer_valid.assign(init->n_moe_layers, 0u);
    ctx->vk_pending_dsa_kv.reserve(128);
  }

  ctx->slab_slot_bytes = init->slab_slot_bytes;
  ctx->slab_num_slots = init->slab_num_slots;
  ctx->slab_direct_io_safe = (init->slab_direct_io_safe != 0);
  ctx->dense_buf_bytes = init->dense_buf_bytes;
  ctx->slab_pool_bytes = init->slab_pool_bytes;
  ctx->enable_k1_megakernels = (init->enable_k1_megakernels != 0);
  ctx->enable_spec_prefetch = (init->enable_spec_prefetch != 0);
  ctx->spec_prefetch_max_per_layer =
      init->spec_prefetch_max_per_layer > 0 ? init->spec_prefetch_max_per_layer : 3u;
  ctx->spec_prefetch_min_score = init->spec_prefetch_min_score;

  // Setup uniform OR 3-class slab pool slot table
  if (init->slab_class_counts[0] > 0 && init->slab_class_counts[1] > 0 &&
      init->slab_class_slot_bytes[0] > 0 && init->slab_class_slot_bytes[1] > 0) {
    ctx->use_multiclass_slabs = true;
    uint32_t tot_slots = 0;
    for (int c = 0; c < 3; ++c) {
      ctx->slab_class_counts[c] = init->slab_class_counts[c];
      ctx->slab_class_cache_caps[c] = init->slab_class_cache_caps[c];
      ctx->slab_class_slot_bytes[c] = init->slab_class_slot_bytes[c];
      tot_slots += init->slab_class_counts[c];
    }
    ctx->slab_num_slots = tot_slots;
    ctx->slot_byte_off.resize(tot_slots);
    ctx->slot_class.resize(tot_slots);
    uint64_t cur_off = 0;
    uint32_t s_idx = 0;
    for (int c = 0; c < 3; ++c) {
      const uint32_t cnt = ctx->slab_class_counts[c];
      const uint64_t sb = ctx->slab_class_slot_bytes[c];
      ctx->class_free_slots[c].resize(cnt);
      for (uint32_t k = 0; k < cnt; ++k) {
        const uint32_t id = s_idx + k;
        ctx->slot_byte_off[id] = cur_off;
        ctx->slot_class[id] = static_cast<uint8_t>(c);
        cur_off += sb;
        ctx->class_free_slots[c][cnt - 1u - k] = static_cast<int32_t>(id);
      }
      s_idx += cnt;
    }
    if (ctx->slab_pool_bytes == 0) ctx->slab_pool_bytes = cur_off;
  } else {
    ctx->use_multiclass_slabs = false;
    ctx->slot_byte_off.resize(init->slab_num_slots);
    ctx->slot_class.assign(init->slab_num_slots, 0u);
    ctx->free_slots.resize(init->slab_num_slots);
    for (uint32_t i = 0; i < init->slab_num_slots; ++i) {
      ctx->slot_byte_off[i] =
          static_cast<uint64_t>(i) * init->slab_slot_bytes;
      ctx->free_slots[i] = static_cast<int32_t>(init->slab_num_slots - 1 - i);
    }
    if (ctx->slab_pool_bytes == 0) {
      ctx->slab_pool_bytes =
          static_cast<uint64_t>(init->slab_num_slots) * init->slab_slot_bytes;
    }
  }
  ctx->item_to_slot.assign(init->n_expert_items, -1);
  ctx->slot_hdrs.resize(ctx->slab_num_slots);
  ctx->prefetch_item_mask.assign(init->n_expert_items, 0u);
  ctx->active_prefetches.reserve(64);
  ctx->token_early_table.resize(DecodeContext::kTokenTableSlots);
  if (init->n_moe_layers > 1u && init->n_experts > 0u) {
    ctx->coact_table.resize(
        static_cast<size_t>(init->n_moe_layers - 1u) * init->n_experts);
  }
  if (const char* ev = std::getenv("NC16_SPEC_DEPTH")) {
    const int d = std::atoi(ev);
    ctx->spec_lookahead_depth =
        static_cast<uint32_t>(std::clamp(d, 0, static_cast<int>(DecodeContext::kSpecMaxDepth)));
  }
  if (const char* ev = std::getenv("NC16_SPEC_MAX_ACTIVE")) {
    const int m = std::atoi(ev);
    ctx->spec_max_active = static_cast<uint32_t>(std::clamp(m, 4, 48));
  }
  if (const char* ev = std::getenv("NC16_SPEC_HW_QD")) {
    const int q = std::atoi(ev);
    ctx->spec_hw_qd = static_cast<uint32_t>(std::clamp(q, 1, 16));
  }
  if (const char* ev = std::getenv("NC16_SPEC_MAX_READY")) {
    const int r = std::atoi(ev);
    ctx->spec_max_ready = static_cast<uint32_t>(std::clamp(r, 4, 32));
  }
  if (const char* ev = std::getenv("NC16_SPEC_DEPTH_MARGIN")) {
    ctx->spec_depth_margin = std::max(0.0f, static_cast<float>(std::atof(ev)));
  }
  if (const char* ev = std::getenv("NC16_SPEC_BOUNDARY")) {
    ctx->spec_enable_boundary_prefetch = (std::atoi(ev) != 0);
  }
  if (const char* ev = std::getenv("NC16_SPEC_PROLOGUE")) {
    ctx->spec_enable_prologue_prefetch = (std::atoi(ev) != 0);
  }
  if (const char* ev = std::getenv("NC16_SPEC_DEFER_ON_MISS")) {
    ctx->spec_defer_on_miss = (std::atoi(ev) != 0);
  }
  if (const char* ev = std::getenv("NC16_SPEC_BACKFILL_QD")) {
    ctx->spec_backfill_qd = (std::atoi(ev) != 0);
  }
  if (const char* ev = std::getenv("NC16_READY_FIRST_MOE")) {
    ctx->ready_first_moe = (std::atoi(ev) != 0);
  }
  if (const char* ev = std::getenv("NC16_SPEC_MIN_SCORE")) {
    ctx->spec_prefetch_min_score = static_cast<float>(std::atof(ev));
  }
  if (const char* ev = std::getenv("NC16_SPEC_MAX_PER_LAYER")) {
    ctx->spec_prefetch_max_per_layer =
        static_cast<uint32_t>(std::clamp(std::atoi(ev), 0, 10));
  }
  if (const char* ev = std::getenv("NC16_DISABLE_CHAINED_1CB")) {
    ctx->disable_chained_1cb = (std::atoi(ev) != 0);
  }
  // 0-FLOP tap capture: init flag AND env gate (either enables; both must
  // agree with kernels.tap_copy availability, checked at first use).
  ctx->tap_capture_enabled =
      (init->tap_capture_enabled != 0) ||
      (std::getenv("NC16_TAP_CAPTURE") &&
       std::atoi(std::getenv("NC16_TAP_CAPTURE")) != 0);

  // H1c zero-admit rejected tails (default ON; NC16_H1C=0 disables) +
  // prefill-histogram warm seeding (default OFF; NC16_WARM_SEED=1 enables:
  // live A/B measured no miss reduction, only extra request-start reads).
  ctx->h1c_enabled =
      !(std::getenv("NC16_H1C") && std::atoi(std::getenv("NC16_H1C")) == 0);
  ctx->warm_seed_hist_enabled =
      (std::getenv("NC16_WARM_SEED") &&
       std::atoi(std::getenv("NC16_WARM_SEED")) != 0);
  if (ctx->warm_seed_hist_enabled && init->n_moe_layers > 0u &&
      init->n_experts > 0u) {
    ctx->warm_seed_counts.assign(
        static_cast<size_t>(init->n_moe_layers) * init->n_experts, 0u);
  } else {
    ctx->warm_seed_hist_enabled = false;
  }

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
  ctx->item_class.assign(init->n_expert_items, 0u);
  for (uint32_t i = 0; i < init->n_expert_items; ++i) {
    const auto& ed = init->expert_toc[i];
    if (ed.moe_idx < init->n_moe_layers && ed.expert_idx < init->n_experts) {
      ctx->expert_map[static_cast<size_t>(ed.moe_idx) * init->n_experts +
                      ed.expert_idx] = static_cast<int32_t>(i);
    }
    if (ctx->use_multiclass_slabs) {
      uint8_t cls = 2u;
      if (ed.slab_bytes <= ctx->slab_class_slot_bytes[0]) {
        cls = 0u;
      } else if (ed.slab_bytes <= ctx->slab_class_slot_bytes[1]) {
        cls = 1u;
      }
      ctx->item_class[i] = cls;
    }
  }
  if (ctx->use_multiclass_slabs) {
    std::vector<uint32_t> caps = {ctx->slab_class_cache_caps[0],
                                  ctx->slab_class_cache_caps[1],
                                  ctx->slab_class_cache_caps[2]};
    ctx->cache->SetItemClasses(ctx->item_class, caps);
  }
  ctx->k1_blocks.resize(init->n_blocks);

  ctx->final_read_logit = init->final_read_logit;
  ctx->final_norm_w = init->final_norm_w;
  ctx->output_weight = init->output_weight;
  ctx->output_weight_crc32 = init->output_weight_crc32;

  ctx->embed_bf16_scratch.resize(init->embed_cols);
  ctx->cached_router_biases.assign(
      static_cast<size_t>(init->n_moe_layers) * init->n_experts, 0.0f);
  if (ctx->param_f32_host) {
    for (const auto& b : ctx->blocks) {
      if ((b.ltype == NC16_BLOCK_SHORTCUT_MOE_GDP ||
           b.ltype == NC16_BLOCK_SHORTCUT_MOE_ATTN) &&
          b.moe_idx >= 0 &&
          static_cast<uint32_t>(b.moe_idx) < init->n_moe_layers &&
          b.moe_router_biases.len >=
              static_cast<uint64_t>(init->n_experts) * sizeof(float)) {
        std::memcpy(ctx->cached_router_biases.data() +
                        static_cast<size_t>(b.moe_idx) * init->n_experts,
                    ctx->param_f32_host + b.moe_router_biases.off,
                    static_cast<size_t>(init->n_experts) * sizeof(float));
      }
    }
  }
  ctx->pred_all_buf.assign(
      static_cast<size_t>(init->n_moe_layers) * init->n_experts, 0.0f);
  ctx->evicted_scratch.reserve(32);
  ctx->uring_reqs_scratch.reserve(16);
  ctx->uring_comps_scratch.reserve(16);
  ctx->pending_dsa_kv.reserve(16);
  BuildE4M3Lut(ctx->e4m3_lut);
  if (const char* ps = std::getenv("NC16_PROFILE_STAGES")) {
    ctx->profile_stages = (ps[0] != '\0' && ps[0] != '0');
  }
  if (const char* pk = std::getenv("NC16_PROFILE_K1")) {
    if (pk[0] != '\0' && pk[0] != '0') {
      ctx->profile_k1 = true;
      ctx->profile_stages = true;
    }
  }
  if (const char* pw = std::getenv("NC16_PROFILE_WARMUP")) {
    int w = std::atoi(pw);
    if (w >= 0) ctx->profile_warmup_tokens = static_cast<uint32_t>(w);
  }
  if (ctx->InitV5Ksplit() != 0) {
    return nullptr;
  }

  return ctx.release();
}

void nc16_decode_ctx_destroy(void* ctx) {
  if (ctx) {
    static_cast<DecodeContext*>(ctx)->DrainAllPrefetches();
    static_cast<DecodeContext*>(ctx)->PrintStageProfile();
  }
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

int nc16_decode_init_penumbra_lm_head(void* ctx, void* pen_buf_handle,
                                      void* pen_host_ptr, uint64_t pen_bytes,
                                      const char* penumbra_path) {
  g_decode_error.clear();
  if (!ctx || !pen_buf_handle || !pen_host_ptr || !penumbra_path ||
      !penumbra_path[0]) {
    SetDecodeError("nc16_decode_init_penumbra_lm_head: invalid args");
    return -1;
  }
  auto* c = static_cast<DecodeContext*>(ctx);
  int fd = ::open(penumbra_path, O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    SetDecodeError(std::string("failed to open Penumbra file: ") +
                   penumbra_path);
    return -1;
  }
  nc16::PenumbraFileHeader hdr = {};
  if (!ReadFullFd(fd, &hdr, sizeof(hdr), 0) ||
      hdr.magic != nc16::kPenumbraMagic ||
      hdr.version != nc16::kPenumbraVersion) {
    ::close(fd);
    SetDecodeError("bad Penumbra file header");
    return -1;
  }

  uint64_t o_nib = 0, o_sc = 0, o_rad = 0, o_roff = 0, o_clen = 0, o_res = 0;
  uint64_t o_wrad = 0, o_invd = 0;
  const uint64_t total_need = ComputePenumbraHalLayout(
      hdr, &o_nib, &o_sc, &o_rad, &o_roff, &o_clen, &o_res, &o_wrad, &o_invd);
  if (pen_bytes < total_need) {
    ::close(fd);
    SetDecodeError("pen_buf too small: need " + std::to_string(total_need) +
                   " B, got " + std::to_string(pen_bytes));
    return -1;
  }

  // Stream all 6 arrays directly from disk into unified HAL buffer (0 dup RAM!)
  uint8_t* base = static_cast<uint8_t*>(pen_host_ptr);
  uint64_t foff = sizeof(hdr);
  bool ok = true;
  ok = ok && ReadFullFd(fd, base + o_nib, hdr.q4_nib_bytes, foff);
  foff += hdr.q4_nib_bytes;
  ok = ok && ReadFullFd(fd, base + o_sc, hdr.q4_scale_bytes, foff);
  foff += hdr.q4_scale_bytes;
  ok = ok && ReadFullFd(fd, base + o_rad, hdr.rad_bytes, foff);
  foff += hdr.rad_bytes;
  ok = ok && ReadFullFd(fd, base + o_roff, hdr.row_off_bytes, foff);
  foff += hdr.row_off_bytes;
  ok = ok && ReadFullFd(fd, base + o_clen, hdr.chunk_len_bytes, foff);
  foff += hdr.chunk_len_bytes;
  ok = ok && ReadFullFd(fd, base + o_res, hdr.res_words_bytes, foff);
  ::close(fd);
  if (!ok) {
    SetDecodeError("short read streaming Penumbra arrays into HAL");
    return -1;
  }

  c->pen_buf = pen_buf_handle;
  c->pen_host = base;
  c->pen_vocab = hdr.vocab_size;
  c->pen_k = hdr.hidden_dim;
  c->pen_n_chunks = hdr.n_chunks;
  c->pen_res_words_count =
      static_cast<uint32_t>(hdr.res_words_bytes / sizeof(uint32_t));
  c->pen_q4_nib_off = o_nib;
  c->pen_q4_nib_len = hdr.q4_nib_bytes;
  c->pen_q4_scale_off = o_sc;
  c->pen_q4_scale_len = hdr.q4_scale_bytes;
  c->pen_rad_off = o_rad;
  c->pen_rad_len = hdr.rad_bytes;
  c->pen_row_off_off = o_roff;
  c->pen_row_off_len = hdr.row_off_bytes;
  c->pen_chunk_len_off = o_clen;
  c->pen_chunk_len_len = hdr.chunk_len_bytes;
  c->pen_res_words_off = o_res;
  c->pen_res_words_len = hdr.res_words_bytes;
  c->pen_wrad_off = o_wrad;
  c->pen_wrad_len = static_cast<uint64_t>(hdr.vocab_size) * sizeof(float);
  c->pen_inv_d_off = o_invd;
  c->pen_inv_d_len = static_cast<uint64_t>(hdr.hidden_dim) * sizeof(float);
  c->pen_ready = true;
  c->pen_wrad_ready = false;

  // Build or load exact Weighted Cauchy-Schwarz radius wrad[V] (d = |final_norm_w|).
  // Cancels final_norm_w outlier energy out of ||x / d||_2 with 0 calibration & 0 loss!
  if (c->dense_host &&
      c->final_norm_w.len >= static_cast<uint64_t>(hdr.hidden_dim) * sizeof(uint16_t)) {
    const uint16_t* fn_u16 = reinterpret_cast<const uint16_t*>(
        c->dense_host + c->final_norm_w.off);
    std::vector<float> d_vec(hdr.hidden_dim, 1.0f);
    float* inv_d_dst = reinterpret_cast<float*>(base + o_invd);
    for (uint32_t j = 0; j < hdr.hidden_dim; ++j) {
      float w = std::fabs(nc16::PenumbraBf16ToF32(fn_u16[j]));
      if (!std::isfinite(w) || w < 1.0e-3f) w = 1.0e-3f;
      d_vec[j] = w;
      inv_d_dst[j] = nc16::PenumbraBumpUp1Ulp(
          static_cast<float>(1.0 / static_cast<double>(w)));
    }

    uint64_t sig64 = PenumbraHash64(base + o_rad, hdr.rad_bytes);
    sig64 = PenumbraHash64(fn_u16, static_cast<size_t>(hdr.hidden_dim) * sizeof(uint16_t), sig64);

    float* wrad_dst = reinterpret_cast<float*>(base + o_wrad);
    const std::string wrad_path = std::string(penumbra_path) + ".wrad";
    bool loaded_wrad = false;
    {
      int wfd = ::open(wrad_path.c_str(), O_RDONLY | O_CLOEXEC);
      if (wfd >= 0) {
        PenumbraWradSidecar wh = {};
        if (ReadFullFd(wfd, &wh, sizeof(wh), 0) &&
            std::memcmp(wh.magic, "NCPBWRD1", 8) == 0 &&
            wh.vocab_size == hdr.vocab_size &&
            wh.hidden_dim == hdr.hidden_dim &&
            wh.hash64 == sig64 &&
            ReadFullFd(wfd, wrad_dst, c->pen_wrad_len, sizeof(wh))) {
          loaded_wrad = true;
        }
        ::close(wfd);
      }
    }
    if (!loaded_wrad) {
      if (nc16_penumbra_compute_weighted_rad_raw(
              hdr.vocab_size, hdr.hidden_dim, hdr.n_chunks,
              reinterpret_cast<const int32_t*>(base + o_nib),
              reinterpret_cast<const uint16_t*>(base + o_sc),
              reinterpret_cast<const uint32_t*>(base + o_roff),
              reinterpret_cast<const uint8_t*>(base + o_clen),
              reinterpret_cast<const uint32_t*>(base + o_res),
              d_vec.data(), wrad_dst, 0u) == 0) {
        loaded_wrad = true;
        const std::string tmp_path = wrad_path + ".tmp";
        int wfd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
        if (wfd >= 0) {
          PenumbraWradSidecar wh = {};
          std::memcpy(wh.magic, "NCPBWRD1", 8);
          wh.vocab_size = hdr.vocab_size;
          wh.hidden_dim = hdr.hidden_dim;
          wh.hash64 = sig64;
          if (WriteFullFd(wfd, &wh, sizeof(wh), 0) &&
              WriteFullFd(wfd, wrad_dst, c->pen_wrad_len, sizeof(wh))) {
            ::close(wfd);
            ::rename(tmp_path.c_str(), wrad_path.c_str());
          } else {
            ::close(wfd);
            ::unlink(tmp_path.c_str());
          }
        }
      }
    }
    c->pen_wrad_ready = loaded_wrad;
  }
  return 0;
}

namespace {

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

bool ParseW2SubIdx(const char* name, int32_t* out_sub_idx) {
  if (std::strncmp(name, "layers.", 7) != 0) return false;
  char* endp = nullptr;
  long sub = std::strtol(name + 7, &endp, 10);
  if (!endp || *endp != '.' || sub < 0 || sub >= 128) return false;
  const char* rest = endp + 1;
  if (std::strcmp(rest, "ffn.ffn.w2.weight") == 0 ||
      std::strcmp(rest, "shared_experts.w2.weight") == 0) {
    *out_sub_idx = static_cast<int32_t>(sub);
    return true;
  }
  return false;
}

uint64_t ComputeK1AuxLayout(const std::vector<nc16_block_desc_t>& blocks,
                            std::vector<BlockK1Meta>* out_meta,
                            bool tap_capture = false,
                            uint64_t* out_tail_start = nullptr) {
  uint64_t cur = 0;
  auto alloc_aux = [&](uint64_t len) -> uint64_t {
    uint64_t off = cur;
    cur = nc16_align_up(cur + len, 256ULL);
    return off;
  };
  if (out_meta) out_meta->assign(blocks.size(), BlockK1Meta{});

  auto add_ks = [&](const nc16_dense_lin_desc_t& d, uint32_t ks,
                    K1KsplitEntry* ke) {
    if ((d.codec != NC16_CODEC_BF16_SHIFT_K2 &&
         d.codec != NC16_CODEC_BF16_SHK2_4W) ||
        d.s1_len == 0 || ks == 0)
      return;
    uint64_t td_off = 0;
    if (d.codec == NC16_CODEC_BF16_SHK2_4W) {
      td_off = alloc_aux(64ULL);
    }
    const uint64_t len = static_cast<uint64_t>(ks) * d.n_out * 8ULL;
    const uint64_t off = alloc_aux(len);
    if (ke) {
      ke->ks = ks;
      ke->tdesc_off = td_off;
      ke->chk_off = off;
      ke->chk_len = len;
      ke->valid = true;
    }
  };

  for (size_t i = 0; i < blocks.size(); ++i) {
    const auto& b = blocks[i];
    BlockK1Meta* km = out_meta ? &(*out_meta)[i] : nullptr;
    if (b.ltype == NC16_BLOCK_MLP) {
      const uint32_t w1_ks =
          (b.mlp_w1.codec == NC16_CODEC_BF16_SHK2_4W) ? 2u : 4u;
      add_ks(b.mlp_w1, w1_ks, km ? &km->mlp_w1_ks : nullptr);
      add_ks(b.mlp_w2, 8u, km ? &km->mlp_w2_ks : nullptr);
    } else if (b.ltype == NC16_BLOCK_LINEAR_ATTN ||
               b.ltype == NC16_BLOCK_SHORTCUT_MOE_GDP) {
      const bool is_v5_g = (b.gdp_wo_gate.codec == NC16_CODEC_BF16_SHIFT_K2);
      const bool is_v6_g = (b.gdp_wo_gate.codec == NC16_CODEC_BF16_SHK2_4W);
      if ((is_v5_g || is_v6_g) && b.gdp_wo_gate.s1_len > 0) {
        const uint64_t td_len =
            6ULL * (is_v6_g ? 16ULL : 12ULL) * sizeof(int32_t);
        const uint64_t td_off = alloc_aux(td_len);
        const uint32_t tot_rows = b.gdp_wo_gate.n_out + b.gdp_wv.n_out +
                                  b.gdp_wk.n_out + b.gdp_wq.n_out +
                                  b.gdp_w_beta.n_out + b.gdp_w_decay.n_out;
        const uint32_t m_ks = 1u;
        const uint64_t c_len = 0ULL;
        const uint64_t c_off = 0ULL;
        if (km) {
          km->gdp_multi.n_tensors = 6u;
          km->gdp_multi.k_in = b.gdp_wo_gate.k_in;
          km->gdp_multi.tot_y = 18584u;  // padded beta (+128) -> all 6 256B-aligned
          km->gdp_multi.tot_rows = tot_rows;
          km->gdp_multi.ks = m_ks;
          km->gdp_multi.table_id = b.gdp_wo_gate.table_id;
          km->gdp_multi.tdesc_off = td_off;
          km->gdp_multi.tdesc_len = td_len;
          km->gdp_multi.chk_off = c_off;
          km->gdp_multi.chk_len = c_len;
          km->gdp_multi.is_v6 = is_v6_g;
          km->gdp_multi.valid = true;
        }
      }
      add_ks(b.gdp_wo, is_v6_g ? 5u : 8u, km ? &km->gdp_wo_ks : nullptr);
    } else if (b.ltype == NC16_BLOCK_SHORTCUT_MOE_ATTN) {
      const bool is_v5_d = (b.dsa_wq.codec == NC16_CODEC_BF16_SHIFT_K2);
      const bool is_v6_d = (b.dsa_wq.codec == NC16_CODEC_BF16_SHK2_4W);
      if ((is_v5_d || is_v6_d) && b.dsa_wq.s1_len > 0) {
        const uint64_t td_len =
            3ULL * (is_v6_d ? 16ULL : 12ULL) * sizeof(int32_t);
        const uint64_t td_off = alloc_aux(td_len);
        const uint32_t tot_rows =
            b.dsa_wq.n_out + b.dsa_wk.n_out + b.dsa_wv.n_out;
        const uint32_t m_ks = is_v6_d ? 5u : 8u;
        const uint64_t c_len =
            static_cast<uint64_t>(m_ks) * static_cast<uint64_t>(tot_rows) * 8ULL;
        const uint64_t c_off = alloc_aux(c_len);
        if (km) {
          km->dsa_multi.n_tensors = 3u;
          km->dsa_multi.k_in = b.dsa_wq.k_in;
          km->dsa_multi.tot_y = 4608u;  // 4096 + 256 + 256 -> all 3 256B-aligned
          km->dsa_multi.tot_rows = tot_rows;
          km->dsa_multi.ks = m_ks;
          km->dsa_multi.table_id = b.dsa_wq.table_id;
          km->dsa_multi.tdesc_off = td_off;
          km->dsa_multi.tdesc_len = td_len;
          km->dsa_multi.chk_off = c_off;
          km->dsa_multi.chk_len = c_len;
          km->dsa_multi.is_v6 = is_v6_d;
          km->dsa_multi.valid = true;
        }
      }
      add_ks(b.dsa_wo, is_v6_d ? 5u : 4u, km ? &km->dsa_wo_ks : nullptr);
    }

    if (b.ltype == NC16_BLOCK_SHORTCUT_MOE_GDP ||
        b.ltype == NC16_BLOCK_SHORTCUT_MOE_ATTN) {
      const bool is_v6_m = (b.shared_w1.codec == NC16_CODEC_BF16_SHK2_4W);
      add_ks(b.shared_w1, is_v6_m ? 5u : 4u, km ? &km->shared_w1_ks : nullptr);
      add_ks(b.shared_w2, 8u, km ? &km->shared_w2_ks : nullptr);
      add_ks(b.moe_gate, is_v6_m ? 20u : 16u, km ? &km->moe_gate_ks : nullptr);
      add_ks(b.moe_down_proj, is_v6_m ? 20u : 16u,
             km ? &km->moe_down_ks : nullptr);
      add_ks(b.moe_up_proj, 4u, km ? &km->moe_up_ks : nullptr);
    }
  }
  if (out_tail_start) *out_tail_start = cur;
  // Reserve ~0.86 MiB at end of k1_aux_buf for 1-CB GPU router & resident desc table
  // (exact offsets populated in nc16_decode_init_k1_fast_path!)
  (void)alloc_aux(28ULL * 512ULL * sizeof(int32_t));
  (void)alloc_aux(static_cast<uint64_t>(DecodeContext::kGpuSlotDescMaxSlots) *
                  44ULL * sizeof(int32_t));
  (void)alloc_aux(32ULL);
  (void)alloc_aux(9216ULL * sizeof(float));
  (void)alloc_aux(28ULL * 16ULL * sizeof(int32_t));
  (void)alloc_aux(28ULL * 768ULL * sizeof(float));
  if (tap_capture) {
    // 0-FLOP tap capture area: [5][3072] f32 x_norm slots + [8] i32 meta
    // + [28][16] i32 router mirror (normal-path host top-k copy target).
    (void)alloc_aux(5ULL * 3072ULL * sizeof(float));
    (void)alloc_aux(8ULL * sizeof(int32_t));
    (void)alloc_aux(28ULL * 16ULL * sizeof(int32_t));
  }
  return nc16_align_up(std::max<uint64_t>(cur, 4096ULL), NC16_PAGE_ALIGN);
}

bool FillMultiTdesc(const nc16_dense_lin_desc_t* const* descs,
                    const uint32_t* y_offs, uint32_t n_t, uint8_t* aux_host,
                    K1MultiDesc* md) {
  if (!md || !md->valid) return true;
  int32_t* td = reinterpret_cast<int32_t*>(aux_host + md->tdesc_off);
  uint32_t g_cur = 0;
  uint32_t r_cur = 0;
  const uint32_t tid0 = descs[0]->table_id;
  for (uint32_t t = 0; t < n_t; ++t) {
    const auto& d = *descs[t];
    if (d.codec != NC16_CODEC_BF16_SHIFT_K2 || d.table_id != tid0 ||
        d.s1_len == 0) {
      md->valid = false;
      return false;
    }
    const uint32_t ng = (d.n_out + 63u) / 64u;
    const uint32_t sm = static_cast<uint32_t>(d.flags & NC16_BFK2_SHIFT_MASK);
    const uint64_t m2_len = static_cast<uint64_t>(d.n_out) * 8ULL;
    const uint64_t gb_off = d.s0_off + nc16_align_up(m2_len, NC16_STREAM_ALIGN);
    const uint64_t gb_len = static_cast<uint64_t>(ng) * 4ULL;
    const uint64_t ba_off =
        d.s0_off + nc16_align_up(nc16_align_up(m2_len, NC16_STREAM_ALIGN) + gb_len,
                                 NC16_STREAM_ALIGN);
    if ((d.s0_off & 63ULL) || (gb_off & 63ULL) || (ba_off & 63ULL) ||
        (d.s1_off & 63ULL) || (d.s2_off & 63ULL)) {
      md->valid = false;
      return false;
    }
    int32_t* e = td + static_cast<size_t>(t) * 12u;
    e[0] = static_cast<int32_t>(g_cur);
    e[1] = static_cast<int32_t>(g_cur + ng);
    e[2] = static_cast<int32_t>(d.n_out);
    e[3] = static_cast<int32_t>(y_offs[t]);
    e[4] = static_cast<int32_t>(sm);
    e[5] = static_cast<int32_t>(d.s1_len / 4ULL);
    e[6] = static_cast<int32_t>(d.s0_off >> 6);
    e[7] = static_cast<int32_t>(gb_off >> 6);
    e[8] = static_cast<int32_t>(ba_off >> 6);
    e[9] = static_cast<int32_t>(d.s1_off >> 6);
    e[10] = static_cast<int32_t>(d.s2_off >> 6);
    e[11] = static_cast<int32_t>(r_cur);
    g_cur += ng;
    r_cur += d.n_out;
  }
  md->tot_grps = g_cur;
  md->tot_rows = r_cur;
  return true;
}

bool FillShk2Tdesc(const nc16_dense_lin_desc_t* const* descs,
                   const uint32_t* y_offs, uint32_t n_t,
                   const uint64_t* lut_offs, const uint8_t* lut_valid,
                   uint8_t* aux_host, uint64_t tdesc_off,
                   uint32_t* out_tot_grps, uint32_t* out_tot_rows) {
  int32_t* td = reinterpret_cast<int32_t*>(aux_host + tdesc_off);
  uint32_t g_cur = 0;
  uint32_t r_cur = 0;
  for (uint32_t t = 0; t < n_t; ++t) {
    const auto& d = *descs[t];
    if (d.codec != NC16_CODEC_BF16_SHK2_4W || d.s1_len == 0 ||
        d.table_id >= NC16_DECODE_MAX_TABLES || !lut_valid[d.table_id]) {
      return false;
    }
    const uint32_t ng = (d.n_out + 63u) / 64u;
    const uint32_t sm = static_cast<uint32_t>(d.flags & NC16_BFK2_SHIFT_MASK);
    const uint64_t ist_off = d.s0_off;
    const uint64_t ist_len = static_cast<uint64_t>(d.n_out) * 6ULL;
    const uint64_t orow_off = ist_off + nc16_align_up(ist_len, NC16_STREAM_ALIGN);
    const uint64_t orow_len = static_cast<uint64_t>(d.n_out) * 4ULL;
    const uint64_t gb_off = orow_off + nc16_align_up(orow_len, NC16_STREAM_ALIGN);
    const uint64_t gb_len = static_cast<uint64_t>(ng) * 4ULL;
    const uint64_t ba_off = gb_off + nc16_align_up(gb_len, NC16_STREAM_ALIGN);
    const uint64_t lo = lut_offs[d.table_id];
    if ((ist_off & 63ULL) || (orow_off & 63ULL) || (gb_off & 63ULL) ||
        (ba_off & 63ULL) || (d.s1_off & 63ULL) || (d.s2_off & 63ULL) ||
        (lo & 63ULL)) {
      return false;
    }
    int32_t* e = td + static_cast<size_t>(t) * 16u;
    e[0] = static_cast<int32_t>(g_cur);
    e[1] = static_cast<int32_t>(g_cur + ng);
    e[2] = static_cast<int32_t>(d.n_out);
    e[3] = static_cast<int32_t>(y_offs[t]);
    e[4] = static_cast<int32_t>(sm);
    e[5] = static_cast<int32_t>(d.s1_len / 4ULL);
    e[6] = static_cast<int32_t>(ist_off >> 6);
    e[7] = static_cast<int32_t>(orow_off >> 6);
    e[8] = static_cast<int32_t>(gb_off >> 6);
    e[9] = static_cast<int32_t>(ba_off >> 6);
    e[10] = static_cast<int32_t>(d.s1_off >> 6);
    e[11] = static_cast<int32_t>(d.s2_off >> 6);
    e[12] = static_cast<int32_t>(r_cur);
    e[13] = static_cast<int32_t>(lo >> 6);
    e[14] = 0;
    e[15] = 0;
    g_cur += ng;
    r_cur += d.n_out;
  }
  if (out_tot_grps) *out_tot_grps = g_cur;
  if (out_tot_rows) *out_tot_rows = r_cur;
  return true;
}

}  // namespace

int nc16_k1_ensure_zskip_file_from_nc16(const char* nc16_path,
                                        const char* zskip_cache_path,
                                        uint64_t* out_total_hal_bytes) {
  g_decode_error.clear();
  if (!nc16_path || !nc16_path[0] || !zskip_cache_path || !zskip_cache_path[0]) {
    SetDecodeError("nc16_k1_ensure_zskip_file_from_nc16: invalid args");
    return -1;
  }
  int fd = ::open(nc16_path, O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    SetDecodeError(std::string("failed to open .nc16: ") + nc16_path);
    return -1;
  }
  nc16_global_header_t gh = {};
  if (!ReadFullFd(fd, &gh, sizeof(gh), 0) ||
      std::memcmp(gh.magic, NC16_MAGIC_BYTES, 8) != 0) {
    ::close(fd);
    SetDecodeError("bad .nc16 global header while building k1zskip");
    return -1;
  }
  std::vector<nc16_tensor_desc_t> dtoc(gh.dense_toc_count);
  if (gh.dense_toc_count == 0 ||
      !ReadFullFd(fd, dtoc.data(),
                  static_cast<uint64_t>(gh.dense_toc_count) *
                      sizeof(nc16_tensor_desc_t),
                  gh.dense_toc_offset)) {
    ::close(fd);
    SetDecodeError("failed reading dense_toc for k1zskip");
    return -1;
  }

  struct W2Job {
    int32_t sub_idx;
    nc16_tensor_desc_t td;
  };
  std::vector<W2Job> jobs;
  for (const auto& td : dtoc) {
    int32_t sub = -1;
    if (!ParseW2SubIdx(td.name, &sub)) continue;
    if (td.codec != NC16_CODEC_BF16_SHIFT_K2) continue;
    if ((td.flags & NC16_BFK2_SHIFT_MASK) != NC16_BFK2_SHIFT_COL) continue;
    if (td.shape[0] != 3072u) continue;
    jobs.push_back({sub, td});
  }
  std::sort(jobs.begin(), jobs.end(), [](const W2Job& a, const W2Job& b) {
    return a.sub_idx < b.sub_idx;
  });
  if (jobs.empty()) {
    ::close(fd);
    if (out_total_hal_bytes) *out_total_hal_bytes = 0;
    return 0;
  }

  // Compute deterministic FNV-1a 64-bit fingerprint over all 32 w2 descriptors
  uint64_t crc_acc = 1469598103934665603ULL;
  auto mix64 = [&](uint64_t v) {
    crc_acc ^= v;
    crc_acc *= 1099511628211ULL;
  };
  for (const auto& j : jobs) {
    mix64(static_cast<uint64_t>(j.sub_idx));
    mix64(j.td.shape[0]);
    mix64(j.td.shape[1]);
    mix64(j.td.crc32);
    mix64(j.td.table_id);
  }

  // Fast path: reuse validated on-disk .k1zskip cache!
  {
    int cfd = ::open(zskip_cache_path, O_RDONLY | O_CLOEXEC);
    if (cfd >= 0) {
      K1ZskipFileHeader hdr = {};
      bool ok = ReadFullFd(cfd, &hdr, sizeof(hdr), 0) &&
                std::memcmp(hdr.magic, "NC16K1Z1", 8) == 0 &&
                hdr.version == 1u && hdr.n_tensors == jobs.size() &&
                hdr.combined_crc == crc_acc && hdr.total_hal_bytes > 0;
      ::close(cfd);
      if (ok) {
        ::close(fd);
        if (out_total_hal_bytes) *out_total_hal_bytes = hdr.total_hal_bytes;
        return 0;
      }
    }
  }

  // Load all tANS LUTs from .nc16
  std::vector<std::vector<uint32_t>> luts(NC16_DECODE_MAX_TABLES);
  {
    std::vector<uint8_t> tbl_blob(gh.tans_tables_bytes);
    if (!ReadFullFd(fd, tbl_blob.data(), gh.tans_tables_bytes,
                    gh.tans_tables_offset)) {
      ::close(fd);
      SetDecodeError("failed reading tans_tables for k1zskip");
      return -1;
    }
    uint64_t pos = 0;
    for (uint32_t i = 0; i < gh.tans_tables_count; ++i) {
      if (pos + sizeof(nc16_tans_table_hdr_t) > tbl_blob.size()) break;
      nc16_tans_table_hdr_t th = {};
      std::memcpy(&th, tbl_blob.data() + pos, sizeof(th));
      if (th.table_id < NC16_DECODE_MAX_TABLES && th.dtable_bytes == 4096u) {
        luts[th.table_id].resize(1024u);
        std::memcpy(luts[th.table_id].data(), tbl_blob.data() + pos + sizeof(th),
                    4096u);
      }
      pos += nc16_align_up(sizeof(th) + th.dtable_bytes, NC16_STREAM_ALIGN);
    }
  }

  // Repack each w2 tensor into compact memory buffers (parallel across CPU cores!)
  struct RepackedW2 {
    int32_t sub_idx = -1;
    uint32_t k_in = 0;
    uint32_t table_id = 0;
    uint32_t orig_crc32 = 0;
    std::vector<uint32_t> col_off;
    std::vector<uint8_t> base_col;
    std::vector<uint32_t> stream;
    std::vector<uint32_t> sm6;
    int rc = 0;
  };
  const size_t n_jobs = jobs.size();
  std::vector<RepackedW2> out(n_jobs);

  uint32_t n_threads = std::thread::hardware_concurrency();
  if (n_threads == 0) n_threads = 8;
  if (n_threads > 8) n_threads = 8;  // Bound peak tmp RAM (< 200 MiB)

  std::atomic<size_t> next_job{0};
  std::vector<std::thread> workers;
  workers.reserve(n_threads);
  for (uint32_t tid = 0; tid < n_threads; ++tid) {
    workers.emplace_back([&]() {
      for (;;) {
        const size_t ji = next_job.fetch_add(1);
        if (ji >= n_jobs) break;
        const auto& j = jobs[ji];
        auto& dst = out[ji];
        dst.sub_idx = j.sub_idx;
        dst.k_in = j.td.shape[1];
        dst.table_id = j.td.table_id;
        dst.orig_crc32 = j.td.crc32;
        if (j.td.table_id >= NC16_DECODE_MAX_TABLES ||
            luts[j.td.table_id].empty()) {
          dst.rc = -10;
          continue;
        }
        const uint64_t s2_off = nc16_tensor_stream2_off(&j.td);
        const uint64_t packed_len = s2_off + j.td.stream2_bytes;
        std::vector<uint8_t> payload(packed_len);
        if (!ReadFullFd(fd, payload.data(), packed_len, j.td.file_offset)) {
          dst.rc = -11;
          continue;
        }
        const uint32_t N = j.td.shape[0];
        const uint32_t K = j.td.shape[1];
        const uint64_t meta2_len = static_cast<uint64_t>(N) * 8ULL;
        const uint32_t n_grp = (N + 63u) / 64u;
        const uint64_t gb_off = nc16_align_up(meta2_len, NC16_STREAM_ALIGN);
        const uint64_t base_off =
            nc16_align_up(gb_off + static_cast<uint64_t>(n_grp) * 4ULL,
                          NC16_STREAM_ALIGN);
        const uint32_t* row_meta2 =
            reinterpret_cast<const uint32_t*>(payload.data());
        const uint32_t* grp_base =
            reinterpret_cast<const uint32_t*>(payload.data() + gb_off);
        const uint8_t* base_col_ptr = payload.data() + base_off;
        const uint32_t* src_stream =
            reinterpret_cast<const uint32_t*>(payload.data() + j.td.stream1_off);
        const size_t src_words = j.td.stream1_bytes / 4u;
        const uint32_t* src_sm6 =
            reinterpret_cast<const uint32_t*>(payload.data() + s2_off);

        dst.base_col.assign(base_col_ptr, base_col_ptr + K);
        dst.col_off.resize(static_cast<size_t>(3u) * K);
        const size_t cap_w = nc16_k1_zskip_stream_bound(K);
        dst.stream.resize(cap_w);
        dst.sm6.resize(static_cast<size_t>(K) * 3u * 3u * 64u);
        size_t actual_w = 0;
        dst.rc = nc16_k1_repack_shift_col_zskip(
            luts[j.td.table_id].data(), N, K, base_col_ptr, row_meta2, grp_base,
            src_stream, src_words, src_sm6, dst.col_off.data(),
            dst.stream.data(), cap_w, &actual_w, dst.sm6.data());
        if (dst.rc == 0) {
          dst.stream.resize(actual_w);
          dst.stream.shrink_to_fit();
        }
      }
    });
  }
  for (auto& w : workers) w.join();
  ::close(fd);

  for (size_t i = 0; i < n_jobs; ++i) {
    if (out[i].rc != 0) {
      SetDecodeError("nc16_k1_repack_shift_col_zskip failed sub=" +
                     std::to_string(out[i].sub_idx) + " rc=" +
                     std::to_string(out[i].rc));
      return -1;
    }
  }

  // Compute packed HAL buffer layout (64B-aligned arrays!)
  std::vector<K1ZskipTensorEntry> entries(n_jobs);
  uint64_t cur = 0;
  auto alloc_z = [&](uint64_t len) -> uint64_t {
    uint64_t off = cur;
    cur = nc16_align_up(cur + len, NC16_STREAM_ALIGN);
    return off;
  };
  for (size_t i = 0; i < n_jobs; ++i) {
    auto& e = entries[i];
    e.sub_idx = out[i].sub_idx;
    e.k_in = out[i].k_in;
    e.table_id = out[i].table_id;
    e.orig_crc32 = out[i].orig_crc32;
    e.col_off_len = out[i].col_off.size() * sizeof(uint32_t);
    e.col_off_off = alloc_z(e.col_off_len);
    e.base_col_len = out[i].base_col.size();
    e.base_col_off = alloc_z(e.base_col_len);
    e.stream_len = out[i].stream.size() * sizeof(uint32_t);
    e.stream_off = alloc_z(e.stream_len);
    e.sm6_len = out[i].sm6.size() * sizeof(uint32_t);
    e.sm6_off = alloc_z(e.sm6_len);
  }
  const uint64_t total_hal = nc16_align_up(cur, NC16_PAGE_ALIGN);

  // Save atomically: [64B header][entries][4K-aligned packed HAL image]
  const uint64_t data_base_off = nc16_align_up(
      sizeof(K1ZskipFileHeader) + n_jobs * sizeof(K1ZskipTensorEntry),
      NC16_PAGE_ALIGN);
  const std::string tmp_path = std::string(zskip_cache_path) + ".tmp";
  int ofd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC,
                   0644);
  if (ofd < 0) {
    SetDecodeError(std::string("failed creating k1zskip file: ") + tmp_path);
    return -1;
  }
  K1ZskipFileHeader hdr = {};
  std::memcpy(hdr.magic, "NC16K1Z1", 8);
  hdr.version = 1u;
  hdr.n_tensors = static_cast<uint32_t>(n_jobs);
  hdr.combined_crc = crc_acc;
  hdr.total_hal_bytes = total_hal;
  bool ok = WriteFullFd(ofd, &hdr, sizeof(hdr), 0) &&
            WriteFullFd(ofd, entries.data(),
                        n_jobs * sizeof(K1ZskipTensorEntry), sizeof(hdr));
  for (size_t i = 0; i < n_jobs && ok; ++i) {
    const auto& e = entries[i];
    ok = ok && WriteFullFd(ofd, out[i].col_off.data(), e.col_off_len,
                           data_base_off + e.col_off_off);
    ok = ok && WriteFullFd(ofd, out[i].base_col.data(), e.base_col_len,
                           data_base_off + e.base_col_off);
    ok = ok && WriteFullFd(ofd, out[i].stream.data(), e.stream_len,
                           data_base_off + e.stream_off);
    ok = ok && WriteFullFd(ofd, out[i].sm6.data(), e.sm6_len,
                           data_base_off + e.sm6_off);
  }
  if (ok) {
    // Ensure file extends to data_base_off + total_hal so sequential ReadFullFd works!
    ok = (::ftruncate(ofd, static_cast<off_t>(data_base_off + total_hal)) == 0);
  }
  ::close(ofd);
  if (!ok) {
    ::unlink(tmp_path.c_str());
    SetDecodeError("failed writing k1zskip cache file");
    return -1;
  }
  if (::rename(tmp_path.c_str(), zskip_cache_path) != 0) {
    ::unlink(tmp_path.c_str());
    SetDecodeError("failed renaming k1zskip.tmp");
    return -1;
  }
  if (out_total_hal_bytes) *out_total_hal_bytes = total_hal;
  return 0;
}

int nc16_decode_estimate_k1_bytes(void* ctx, const char* zskip_cache_path,
                                  uint64_t* out_aux_bytes,
                                  uint64_t* out_zskip_bytes) {
  g_decode_error.clear();
  if (!ctx) {
    SetDecodeError("nc16_decode_estimate_k1_bytes: null ctx");
    return -1;
  }
  auto* c = static_cast<DecodeContext*>(ctx);
  if (out_aux_bytes) {
    *out_aux_bytes = ComputeK1AuxLayout(c->blocks, nullptr,
                                        c->tap_capture_enabled);
  }
  if (out_zskip_bytes) {
    *out_zskip_bytes = 0;
    if (zskip_cache_path && zskip_cache_path[0]) {
      int fd = ::open(zskip_cache_path, O_RDONLY | O_CLOEXEC);
      if (fd >= 0) {
        K1ZskipFileHeader hdr = {};
        if (ReadFullFd(fd, &hdr, sizeof(hdr), 0) &&
            std::memcmp(hdr.magic, "NC16K1Z1", 8) == 0 && hdr.version == 1u) {
          *out_zskip_bytes = hdr.total_hal_bytes;
        }
        ::close(fd);
      }
    }
  }
  return 0;
}

int nc16_decode_init_k1_fast_path(void* ctx, void* k1_aux_buf,
                                  void* k1_aux_host, uint64_t k1_aux_bytes,
                                  void* k1_zskip_buf, void* k1_zskip_host,
                                  uint64_t k1_zskip_bytes,
                                  const char* zskip_cache_path) {
  g_decode_error.clear();
  if (!ctx || !k1_aux_buf || !k1_aux_host) {
    SetDecodeError("nc16_decode_init_k1_fast_path: invalid args");
    return -1;
  }
  auto* c = static_cast<DecodeContext*>(ctx);
  uint64_t tail = 0;
  const uint64_t need_aux = ComputeK1AuxLayout(
      c->blocks, &c->k1_blocks, c->tap_capture_enabled, &tail);
  if (k1_aux_bytes < need_aux) {
    SetDecodeError("k1_aux_buf too small: need " + std::to_string(need_aux) +
                   " B, got " + std::to_string(k1_aux_bytes));
    return -1;
  }
  uint8_t* aux = static_cast<uint8_t*>(k1_aux_host);
  std::memset(aux, 0, need_aux);

  // 1. Build multi-tensor tdesc tables & collect parallel K-split checkpoint jobs
  struct KsJob {
    nc16_dense_lin_desc_t desc;
    uint32_t ks;
    uint64_t chk_off;
    uint32_t row_off;
    uint32_t tot_rows;
  };
  std::vector<KsJob> ks_jobs;
  ks_jobs.reserve(450);

  auto push_single = [&](const nc16_dense_lin_desc_t& d,
                         K1KsplitEntry& ke) {
    if (!ke.valid) return;
    if (d.codec == NC16_CODEC_BF16_SHK2_4W) {
      const nc16_dense_lin_desc_t* dp[1] = {&d};
      const uint32_t y0[1] = {0u};
      if (!FillShk2Tdesc(dp, y0, 1u, c->lut_offs, c->lut_valid, aux,
                         ke.tdesc_off, nullptr, nullptr)) {
        ke.valid = false;
        return;
      }
    }
    ks_jobs.push_back({d, ke.ks, ke.chk_off, 0u, d.n_out});
  };
  auto push_multi = [&](const nc16_dense_lin_desc_t* const* ds, uint32_t n_t,
                        const K1MultiDesc& md) {
    if (!md.valid || md.ks <= 1u || md.chk_len == 0) return;
    uint32_t r_cur = 0;
    for (uint32_t t = 0; t < n_t; ++t) {
      ks_jobs.push_back({*ds[t], md.ks, md.chk_off, r_cur, md.tot_rows});
      r_cur += ds[t]->n_out;
    }
  };

  for (size_t i = 0; i < c->blocks.size(); ++i) {
    const auto& b = c->blocks[i];
    auto& km = c->k1_blocks[i];
    if (b.ltype == NC16_BLOCK_MLP) {
      push_single(b.mlp_w1, km.mlp_w1_ks);
      push_single(b.mlp_w2, km.mlp_w2_ks);
    } else if (b.ltype == NC16_BLOCK_LINEAR_ATTN ||
               b.ltype == NC16_BLOCK_SHORTCUT_MOE_GDP) {
      if (km.gdp_multi.valid) {
        const nc16_dense_lin_desc_t* ds[6] = {&b.gdp_wo_gate, &b.gdp_wv,
                                              &b.gdp_wk,      &b.gdp_wq,
                                              &b.gdp_w_beta,  &b.gdp_w_decay};
        const uint32_t yoffs[6] = {0u, 1536u, 6144u, 15360u, 18432u, 18560u};
        bool ok = km.gdp_multi.is_v6
                      ? FillShk2Tdesc(ds, yoffs, 6u, c->lut_offs, c->lut_valid,
                                      aux, km.gdp_multi.tdesc_off,
                                      &km.gdp_multi.tot_grps,
                                      &km.gdp_multi.tot_rows)
                      : FillMultiTdesc(ds, yoffs, 6u, aux, &km.gdp_multi);
        if (ok) {
          push_multi(ds, 6u, km.gdp_multi);
        } else {
          km.gdp_multi.valid = false;
        }
      }
      push_single(b.gdp_wo, km.gdp_wo_ks);
    } else if (b.ltype == NC16_BLOCK_SHORTCUT_MOE_ATTN) {
      if (km.dsa_multi.valid) {
        const nc16_dense_lin_desc_t* ds[3] = {&b.dsa_wq, &b.dsa_wk, &b.dsa_wv};
        const uint32_t yoffs[3] = {0u, 4096u, 4352u};
        bool ok = km.dsa_multi.is_v6
                      ? FillShk2Tdesc(ds, yoffs, 3u, c->lut_offs, c->lut_valid,
                                      aux, km.dsa_multi.tdesc_off,
                                      &km.dsa_multi.tot_grps,
                                      &km.dsa_multi.tot_rows)
                      : FillMultiTdesc(ds, yoffs, 3u, aux, &km.dsa_multi);
        if (ok) {
          push_multi(ds, 3u, km.dsa_multi);
        } else {
          km.dsa_multi.valid = false;
        }
      }
      push_single(b.dsa_wo, km.dsa_wo_ks);
    }
    if (b.ltype == NC16_BLOCK_SHORTCUT_MOE_GDP ||
        b.ltype == NC16_BLOCK_SHORTCUT_MOE_ATTN) {
      push_single(b.shared_w1, km.shared_w1_ks);
      push_single(b.shared_w2, km.shared_w2_ks);
      push_single(b.moe_gate, km.moe_gate_ks);
      push_single(b.moe_down_proj, km.moe_down_ks);
      push_single(b.moe_up_proj, km.moe_up_ks);
    }
  }

  // Build all K-split checkpoints (single + multi_ks!) in parallel across CPU cores (~0.1s!)
  std::atomic<int> ks_err{0};
  std::atomic<size_t> next_ks{0};
  uint32_t n_threads = std::thread::hardware_concurrency();
  if (n_threads == 0) n_threads = 8;
  if (n_threads > 16) n_threads = 16;
  std::vector<std::thread> workers;
  workers.reserve(n_threads);
  for (uint32_t tid = 0; tid < n_threads; ++tid) {
    workers.emplace_back([&]() {
      std::vector<uint32_t> tmp;
      for (;;) {
        const size_t ji = next_ks.fetch_add(1);
        if (ji >= ks_jobs.size()) break;
        const auto& job = ks_jobs[ji];
        const auto& d = job.desc;
        if (d.table_id >= NC16_DECODE_MAX_TABLES || !c->lut_valid[d.table_id]) {
          ks_err.store(-1);
          continue;
        }
        const uint32_t* lut =
            reinterpret_cast<const uint32_t*>(c->dense_host + c->lut_offs[d.table_id]);
        const uint32_t* stream =
            reinterpret_cast<const uint32_t*>(c->dense_host + d.s1_off);
        uint32_t* chk_base = reinterpret_cast<uint32_t*>(aux + job.chk_off);
        auto run_build = [&](uint32_t* out_ptr) -> int {
          if (d.codec == NC16_CODEC_BF16_SHK2_4W) {
            const uint64_t ist_len = static_cast<uint64_t>(d.n_out) * 6ULL;
            const uint64_t orow_off =
                d.s0_off + nc16_align_up(ist_len, NC16_STREAM_ALIGN);
            const uint64_t orow_len = static_cast<uint64_t>(d.n_out) * 4ULL;
            const uint64_t gb_off =
                orow_off + nc16_align_up(orow_len, NC16_STREAM_ALIGN);
            const uint16_t* ist =
                reinterpret_cast<const uint16_t*>(c->dense_host + d.s0_off);
            const uint32_t* gb =
                reinterpret_cast<const uint32_t*>(c->dense_host + gb_off);
            return nc16_v6_build_shk2_ksplit_chk(lut, d.n_out, d.k_in, job.ks,
                                                 ist, gb, stream, d.s1_len / 4u,
                                                 out_ptr);
          }
          const uint64_t m2_len = static_cast<uint64_t>(d.n_out) * 8ULL;
          const uint64_t gb_off =
              d.s0_off + nc16_align_up(m2_len, NC16_STREAM_ALIGN);
          const uint32_t* meta2 =
              reinterpret_cast<const uint32_t*>(c->dense_host + d.s0_off);
          const uint32_t* gb =
              reinterpret_cast<const uint32_t*>(c->dense_host + gb_off);
          return nc16_k1_build_ksplit_chk(lut, d.n_out, d.k_in, job.ks, meta2,
                                          gb, stream, d.s1_len / 4u, out_ptr);
        };
        if (job.tot_rows == d.n_out && job.row_off == 0u) {
          int rc = run_build(chk_base);
          if (rc != 0) ks_err.store(rc);
        } else {
          tmp.resize(static_cast<size_t>(job.ks) * d.n_out * 2u);
          int rc = run_build(tmp.data());
          if (rc != 0) {
            ks_err.store(rc);
            continue;
          }
          for (uint32_t s = 0; s < job.ks; ++s) {
            uint32_t* dst_s =
                chk_base +
                (static_cast<size_t>(s) * job.tot_rows + job.row_off) * 2u;
            const uint32_t* src_s =
                tmp.data() + static_cast<size_t>(s) * d.n_out * 2u;
            std::memcpy(dst_s, src_s, static_cast<size_t>(d.n_out) * 8u);
          }
        }
      }
    });
  }
  for (auto& w : workers) w.join();
  if (ks_err.load() != 0) {
    SetDecodeError("nc16_k1_build_ksplit_chk failed rc=" +
                   std::to_string(ks_err.load()));
    return -1;
  }

  c->k1_aux_buf = k1_aux_buf;
  c->k1_aux_host = aux;
  c->k1_aux_bytes = k1_aux_bytes;
  // Exact tail offsets for 1-CB GPU router buffers (from ComputeK1AuxLayout)
  {
    auto alloc_tail = [&](uint64_t len) -> uint64_t {
      uint64_t off = tail;
      tail = nc16_align_up(tail + len, 256ULL);
      return off;
    };
    c->gpu_item_to_slot_off = alloc_tail(28ULL * 512ULL * sizeof(int32_t));
    c->gpu_slot_descs_off =
        alloc_tail(static_cast<uint64_t>(DecodeContext::kGpuSlotDescMaxSlots) *
                   44ULL * sizeof(int32_t));
    c->gpu_abort_off = alloc_tail(32ULL);
    c->gpu_abort_streams_off = alloc_tail(9216ULL * sizeof(float));
    c->gpu_route_log_off = alloc_tail(28ULL * 16ULL * sizeof(int32_t));
    c->gpu_h_lat_log_off = alloc_tail(28ULL * 768ULL * sizeof(float));
    if (c->tap_capture_enabled) {
      c->gpu_tap_xnorm_off = alloc_tail(5ULL * 3072ULL * sizeof(float));
      c->gpu_tap_meta_off = alloc_tail(8ULL * sizeof(int32_t));
      c->gpu_tap_router_off = alloc_tail(28ULL * 16ULL * sizeof(int32_t));
    }
  }
  c->k1_aux_ready = true;
  c->RebuildGpuSlotTable();

  // 2. Optional: stream 32 repacked K-major ZSKIP w2 tensors straight into k1_zskip_buf!
  if (k1_zskip_buf && k1_zskip_host && zskip_cache_path && zskip_cache_path[0]) {
    int zfd = ::open(zskip_cache_path, O_RDONLY | O_CLOEXEC);
    if (zfd < 0) {
      SetDecodeError(std::string("failed to open k1zskip file: ") +
                     zskip_cache_path);
      return -1;
    }
    K1ZskipFileHeader hdr = {};
    if (!ReadFullFd(zfd, &hdr, sizeof(hdr), 0) ||
        std::memcmp(hdr.magic, "NC16K1Z1", 8) != 0 || hdr.version != 1u) {
      ::close(zfd);
      SetDecodeError("bad k1zskip header");
      return -1;
    }
    if (k1_zskip_bytes < hdr.total_hal_bytes) {
      ::close(zfd);
      SetDecodeError("k1_zskip_buf too small");
      return -1;
    }
    std::vector<K1ZskipTensorEntry> entries(hdr.n_tensors);
    if (!ReadFullFd(zfd, entries.data(),
                    static_cast<uint64_t>(hdr.n_tensors) *
                        sizeof(K1ZskipTensorEntry),
                    sizeof(hdr))) {
      ::close(zfd);
      SetDecodeError("failed reading k1zskip TOC");
      return -1;
    }
    const uint64_t data_base_off = nc16_align_up(
        sizeof(K1ZskipFileHeader) +
            static_cast<uint64_t>(hdr.n_tensors) * sizeof(K1ZskipTensorEntry),
        NC16_PAGE_ALIGN);
    if (!ReadFullFd(zfd, k1_zskip_host, hdr.total_hal_bytes, data_base_off)) {
      ::close(zfd);
      SetDecodeError("short read streaming k1zskip payload into HAL");
      return -1;
    }
    ::close(zfd);

    for (const auto& e : entries) {
      for (size_t bi = 0; bi < c->blocks.size(); ++bi) {
        if (c->blocks[bi].sub_idx == e.sub_idx) {
          auto& zd = c->k1_blocks[bi].w2_zskip;
          zd.k_in = e.k_in;
          zd.table_id = e.table_id;
          zd.col_off_off = e.col_off_off;
          zd.col_off_len = e.col_off_len;
          zd.base_col_off = e.base_col_off;
          zd.base_col_len = e.base_col_len;
          zd.stream_off = e.stream_off;
          zd.stream_len = e.stream_len;
          zd.sm6_off = e.sm6_off;
          zd.sm6_len = e.sm6_len;
          zd.valid = true;
          break;
        }
      }
    }
    c->k1_zskip_buf = k1_zskip_buf;
    c->k1_zskip_host = static_cast<uint8_t*>(k1_zskip_host);
    c->k1_zskip_bytes = k1_zskip_bytes;
    c->k1_zskip_ready = true;
  }
  return 0;
}

namespace {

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
                              uint16_t* dst_bf16) {
  if (td.codec != NC16_CODEC_BF16_SHIFT_K2 ||
      td.table_id >= NC16_DECODE_MAX_TABLES || luts[td.table_id].empty()) {
    return false;
  }
  const uint64_t s2_off = nc16_tensor_stream2_off(&td);
  const uint64_t packed_len = s2_off + td.stream2_bytes;
  std::vector<uint8_t> payload(packed_len);
  if (!ReadFullFd(fd, payload.data(), packed_len, td.file_offset)) return false;

  const uint32_t N = td.shape[0];
  const uint32_t K = td.shape[1];
  const uint32_t shift_mode = td.flags & NC16_BFK2_SHIFT_MASK;
  const uint64_t meta2_len = static_cast<uint64_t>(N) * 8ULL;
  const uint32_t n_grp = (N + 63u) / 64u;
  const uint64_t gb_off = nc16_align_up(meta2_len, NC16_STREAM_ALIGN);
  const uint64_t base_off = nc16_align_up(
      gb_off + static_cast<uint64_t>(n_grp) * 4ULL, NC16_STREAM_ALIGN);

  tans_bf16_v5_table_t tbl = {};
  std::memcpy(tbl.lut, luts[td.table_id].data(), 4096u);
  const uint32_t* row_meta2 = reinterpret_cast<const uint32_t*>(payload.data());
  const uint32_t* grp_base =
      reinterpret_cast<const uint32_t*>(payload.data() + gb_off);
  const uint8_t* base_sorted = payload.data() + base_off;
  const uint32_t* stream =
      reinterpret_cast<const uint32_t*>(payload.data() + td.stream1_off);
  const uint32_t* sm6 = reinterpret_cast<const uint32_t*>(payload.data() + s2_off);
  return tans_decode_bf16_v5(&tbl, N, K, static_cast<int>(shift_mode),
                             base_sorted, row_meta2, grp_base, stream,
                             td.stream1_bytes / 4u, sm6, dst_bf16) == 0;
}

void ComputeOptimalRowBase(const uint16_t* w_bf16, uint32_t N, uint32_t K,
                           uint8_t* base_out) {
  // Exact p65 per-row exponent base (matches pack_nc16.py compute_bfk2_base):
  // places ~99.98% of weights in de in [-12..+3] so SHK2_4W ESC rate < 0.02%!
  const uint32_t target_rank = (K * 65u) / 100u;
  for (uint32_t r = 0; r < N; ++r) {
    uint32_t hist[256] = {};
    const uint16_t* row = w_bf16 + static_cast<size_t>(r) * K;
    for (uint32_t c = 0; c < K; ++c) {
      hist[(row[c] >> 7) & 0xFFu]++;
    }
    uint32_t acc = 0;
    uint8_t b = 127;
    for (uint32_t e = 0; e < 256u; ++e) {
      acc += hist[e];
      if (acc > target_rank) {
        b = static_cast<uint8_t>(e);
        break;
      }
    }
    base_out[r] = b;
  }
}

}  // namespace

int nc16_k1_ensure_shk2_file_from_nc16(const char* nc16_path,
                                       const char* shk2_cache_path,
                                       uint64_t* out_total_hal_bytes) {
  g_decode_error.clear();
  if (!nc16_path || !nc16_path[0] || !shk2_cache_path || !shk2_cache_path[0]) {
    SetDecodeError("nc16_k1_ensure_shk2_file_from_nc16: invalid args");
    return -1;
  }
  int fd = ::open(nc16_path, O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    SetDecodeError(std::string("failed to open .nc16: ") + nc16_path);
    return -1;
  }
  nc16_global_header_t gh = {};
  if (!ReadFullFd(fd, &gh, sizeof(gh), 0) ||
      std::memcmp(gh.magic, NC16_MAGIC_BYTES, 8) != 0) {
    ::close(fd);
    SetDecodeError("bad .nc16 global header while building k1shk2");
    return -1;
  }
  std::vector<nc16_tensor_desc_t> dtoc(gh.dense_toc_count);
  if (gh.dense_toc_count == 0 ||
      !ReadFullFd(fd, dtoc.data(),
                  static_cast<uint64_t>(gh.dense_toc_count) *
                      sizeof(nc16_tensor_desc_t),
                  gh.dense_toc_offset)) {
    ::close(fd);
    SetDecodeError("failed reading dense_toc for k1shk2");
    return -1;
  }
  std::unordered_map<std::string, const nc16_tensor_desc_t*> tmap;
  tmap.reserve(dtoc.size() * 2u);
  for (const auto& td : dtoc) {
    tmap[std::string(td.name)] = &td;
  }

  struct Shk2Job {
    int32_t sub_idx = -1;
    uint32_t kind = 0;  // 0=gdp6, 1=mlp_w1, 2=shared_w1
    std::vector<const nc16_tensor_desc_t*> srcs;
  };
  std::vector<Shk2Job> jobs;
  for (int32_t sub = 0; sub < 96; ++sub) {
    const std::string p = "layers." + std::to_string(sub) + ".";
    // Kind 0: 6-way GDP in_proj stacked [18584 x 3072] (beta padded 24->128 -> exact offsets!)
    auto it_g = tmap.find(p + "attention.wo_gate.weight");
    if (it_g != tmap.end()) {
      const char* sfx[6] = {
          "attention.wo_gate.weight", "attention.wv.weight",
          "attention.wk.weight",      "attention.wq.weight",
          "attention.w_beta.weight",  "attention.w_decay.weight"};
      Shk2Job j;
      j.sub_idx = sub;
      j.kind = 0;
      bool ok = true;
      for (int s = 0; s < 6; ++s) {
        auto it = tmap.find(p + sfx[s]);
        if (it == tmap.end() || it->second->codec != NC16_CODEC_BF16_SHIFT_K2 ||
            it->second->shape[1] != 3072u) {
          ok = false;
          break;
        }
        j.srcs.push_back(it->second);
      }
      if (ok && j.srcs[0]->shape[0] == 1536u && j.srcs[1]->shape[0] == 4608u &&
          j.srcs[2]->shape[0] == 9216u && j.srcs[3]->shape[0] == 3072u &&
          j.srcs[4]->shape[0] == 72u && j.srcs[5]->shape[0] == 24u) {
        jobs.push_back(std::move(j));
      }
    }
    // Kind 1: dense MLP w1 [12288 x 3072]
    auto it_mw = tmap.find(p + "ffn.ffn.w1.weight");
    if (it_mw != tmap.end() &&
        it_mw->second->codec == NC16_CODEC_BF16_SHIFT_K2 &&
        it_mw->second->shape[1] == 3072u) {
      Shk2Job j;
      j.sub_idx = sub;
      j.kind = 1;
      j.srcs.push_back(it_mw->second);
      jobs.push_back(std::move(j));
    }
    // Kind 2: shared FFN w1 [4096 x 3072]
    auto it_sw = tmap.find(p + "shared_experts.w1.weight");
    if (it_sw != tmap.end() &&
        it_sw->second->codec == NC16_CODEC_BF16_SHIFT_K2 &&
        it_sw->second->shape[1] == 3072u) {
      Shk2Job j;
      j.sub_idx = sub;
      j.kind = 2;
      j.srcs.push_back(it_sw->second);
      jobs.push_back(std::move(j));
    }
  }
  if (jobs.empty()) {
    ::close(fd);
    if (out_total_hal_bytes) *out_total_hal_bytes = 0;
    return 0;
  }

  // Deterministic 64-bit fingerprint over all source descriptors
  uint64_t crc_acc = 1469598103934665603ULL;
  auto mix64 = [&](uint64_t v) {
    crc_acc ^= v;
    crc_acc *= 1099511628211ULL;
  };
  for (const auto& j : jobs) {
    mix64(static_cast<uint64_t>(j.sub_idx));
    mix64(j.kind);
    for (const auto* s : j.srcs) {
      mix64(s->shape[0]);
      mix64(s->shape[1]);
      mix64(s->crc32);
      mix64(s->table_id);
    }
  }

  // Fast path: reuse validated on-disk .k1shk2 cache!
  {
    int cfd = ::open(shk2_cache_path, O_RDONLY | O_CLOEXEC);
    if (cfd >= 0) {
      K1Shk2FileHeader hdr = {};
      bool ok = ReadFullFd(cfd, &hdr, sizeof(hdr), 0) &&
                std::memcmp(hdr.magic, "NC16SHK2", 8) == 0 &&
                hdr.version == 2u && hdr.n_tensors == jobs.size() &&
                hdr.combined_crc == crc_acc && hdr.total_hal_bytes > 0;
      ::close(cfd);
      if (ok) {
        ::close(fd);
        if (out_total_hal_bytes) *out_total_hal_bytes = hdr.total_hal_bytes;
        return 0;
      }
    }
  }

  // Load v5 tANS LUTs
  std::vector<std::vector<uint32_t>> luts(NC16_DECODE_MAX_TABLES);
  {
    std::vector<uint8_t> tbl_blob(gh.tans_tables_bytes);
    if (!ReadFullFd(fd, tbl_blob.data(), gh.tans_tables_bytes,
                    gh.tans_tables_offset)) {
      ::close(fd);
      SetDecodeError("failed reading tans_tables for k1shk2");
      return -1;
    }
    uint64_t pos = 0;
    for (uint32_t i = 0; i < gh.tans_tables_count; ++i) {
      if (pos + sizeof(nc16_tans_table_hdr_t) > tbl_blob.size()) break;
      nc16_tans_table_hdr_t th = {};
      std::memcpy(&th, tbl_blob.data() + pos, sizeof(th));
      if (th.table_id < NC16_DECODE_MAX_TABLES && th.dtable_bytes == 4096u) {
        luts[th.table_id].resize(1024u);
        std::memcpy(luts[th.table_id].data(), tbl_blob.data() + pos + sizeof(th),
                    4096u);
      }
      pos += nc16_align_up(sizeof(th) + th.dtable_bytes, NC16_STREAM_ALIGN);
    }
  }

  // Stream repacked SHK2 tensors in waves of 4 threads directly to temp file
  // so peak build RAM stays < 450 MiB!
  const size_t n_jobs = jobs.size();
  const uint64_t data_base_off = nc16_align_up(
      sizeof(K1Shk2FileHeader) + n_jobs * sizeof(K1Shk2TensorEntry),
      NC16_PAGE_ALIGN);
  const std::string tmp_path = std::string(shk2_cache_path) + ".tmp";
  int ofd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC,
                   0644);
  if (ofd < 0) {
    ::close(fd);
    SetDecodeError(std::string("failed creating k1shk2 file: ") + tmp_path);
    return -1;
  }

  std::vector<K1Shk2TensorEntry> entries(n_jobs);
  uint64_t cur = 0;
  auto alloc_s = [&](uint64_t len) -> uint64_t {
    uint64_t off = cur;
    cur = nc16_align_up(cur + len, NC16_STREAM_ALIGN);
    return off;
  };

  struct PackedOne {
    uint32_t n_out = 0;
    uint32_t k_in = 0;
    uint32_t stream_words = 0;
    sfc_bf16_shk2_tbl_t tbl = {};
    std::vector<uint16_t> ist;
    std::vector<uint32_t> orow;
    std::vector<uint32_t> gb;
    std::vector<uint8_t> base_s;
    std::vector<uint32_t> stream;
    std::vector<uint32_t> sm6;
    int rc = 0;
  };

  constexpr size_t kWave = 4u;
  bool write_ok = true;
  for (size_t base_i = 0; base_i < n_jobs && write_ok; base_i += kWave) {
    const size_t cnt = std::min(kWave, n_jobs - base_i);
    std::vector<PackedOne> wave(cnt);
    std::vector<std::thread> ths;
    ths.reserve(cnt);
    for (size_t wi = 0; wi < cnt; ++wi) {
      ths.emplace_back([&, wi]() {
        const auto& j = jobs[base_i + wi];
        auto& dst = wave[wi];
        const uint32_t K = 3072u;
        const uint32_t N = (j.kind == 0u) ? 18584u : j.srcs[0]->shape[0];
        dst.n_out = N;
        dst.k_in = K;
        std::vector<uint16_t> w_u16(static_cast<size_t>(N) * K, 0u);
        if (j.kind == 0u) {
          const uint32_t r_offs[6] = {0u, 1536u, 6144u, 15360u, 18432u, 18560u};
          for (int s = 0; s < 6; ++s) {
            if (!DecodeV5Bf16TensorFromFd(
                    fd, *j.srcs[s], luts,
                    w_u16.data() + static_cast<size_t>(r_offs[s]) * K)) {
              dst.rc = -10 - s;
              return;
            }
          }
        } else {
          if (!DecodeV5Bf16TensorFromFd(fd, *j.srcs[0], luts, w_u16.data())) {
            dst.rc = -20;
            return;
          }
        }
        std::vector<uint8_t> base_row(N);
        ComputeOptimalRowBase(w_u16.data(), N, K, base_row.data());
        uint64_t counts[64] = {};
        sfc_bf16_shk2_count(w_u16.data(), N, K, SFC_SHIFT_ROW, base_row.data(),
                            counts);
        if (sfc_bf16_shk2_build(&dst.tbl, counts) != 0) {
          dst.rc = -30;
          return;
        }
        const uint32_t n_grp = (N + 63u) / 64u;
        const size_t cap_w = sfc_bf16_shk2_stream_bound(N, K);
        dst.ist.resize(static_cast<size_t>(N) * 3u);
        dst.orow.resize(N);
        dst.gb.resize(n_grp);
        dst.base_s.resize(N);
        dst.stream.resize(cap_w);
        dst.sm6.resize(static_cast<size_t>(n_grp) * (K / 16u) * 3u * 64u);
        size_t actual_w = 0;
        if (sfc_bf16_shk2_pack(&dst.tbl, w_u16.data(), N, K, SFC_SHIFT_ROW,
                               base_row.data(), /*sort_rows=*/1, dst.ist.data(),
                               dst.orow.data(), dst.gb.data(), dst.stream.data(),
                               cap_w, &actual_w, dst.sm6.data(),
                               dst.base_s.data()) != 0) {
          dst.rc = -31;
          return;
        }
        dst.stream.resize(actual_w);
        dst.stream_words = static_cast<uint32_t>(actual_w);
      });
    }
    for (auto& t : ths) t.join();

    for (size_t wi = 0; wi < cnt; ++wi) {
      const size_t ji = base_i + wi;
      const auto& p = wave[wi];
      if (p.rc != 0) {
        ::close(fd);
        ::close(ofd);
        ::unlink(tmp_path.c_str());
        SetDecodeError("k1shk2 pack failed sub=" +
                       std::to_string(jobs[ji].sub_idx) +
                       " rc=" + std::to_string(p.rc));
        return -1;
      }
      auto& e = entries[ji];
      e.sub_idx = jobs[ji].sub_idx;
      e.kind = jobs[ji].kind;
      e.n_out = p.n_out;
      e.k_in = p.k_in;
      e.stream_words = p.stream_words;
      e.shift_mode = SFC_SHIFT_ROW;
      e.lut_off = alloc_s(8192ULL);
      e.ist_len = p.ist.size() * sizeof(uint16_t);
      e.ist_off = alloc_s(e.ist_len);
      e.orow_len = p.orow.size() * sizeof(uint32_t);
      e.orow_off = alloc_s(e.orow_len);
      e.gb_len = p.gb.size() * sizeof(uint32_t);
      e.gb_off = alloc_s(e.gb_len);
      e.base_len = p.base_s.size();
      e.base_off = alloc_s(e.base_len);
      e.stream_len = p.stream.size() * sizeof(uint32_t);
      e.stream_off = alloc_s(e.stream_len);
      e.sm6_len = p.sm6.size() * sizeof(uint32_t);
      e.sm6_off = alloc_s(e.sm6_len);

      write_ok = write_ok &&
                 WriteFullFd(ofd, p.tbl.lut, 8192ULL, data_base_off + e.lut_off) &&
                 WriteFullFd(ofd, p.ist.data(), e.ist_len, data_base_off + e.ist_off) &&
                 WriteFullFd(ofd, p.orow.data(), e.orow_len, data_base_off + e.orow_off) &&
                 WriteFullFd(ofd, p.gb.data(), e.gb_len, data_base_off + e.gb_off) &&
                 WriteFullFd(ofd, p.base_s.data(), e.base_len, data_base_off + e.base_off) &&
                 WriteFullFd(ofd, p.stream.data(), e.stream_len, data_base_off + e.stream_off) &&
                 WriteFullFd(ofd, p.sm6.data(), e.sm6_len, data_base_off + e.sm6_off);
    }
  }
  ::close(fd);

  const uint64_t total_hal = nc16_align_up(cur, NC16_PAGE_ALIGN);
  K1Shk2FileHeader hdr = {};
  std::memcpy(hdr.magic, "NC16SHK2", 8);
  hdr.version = 2u;
  hdr.n_tensors = static_cast<uint32_t>(n_jobs);
  hdr.combined_crc = crc_acc;
  hdr.total_hal_bytes = total_hal;
  write_ok = write_ok &&
             WriteFullFd(ofd, &hdr, sizeof(hdr), 0) &&
             WriteFullFd(ofd, entries.data(),
                         n_jobs * sizeof(K1Shk2TensorEntry), sizeof(hdr));
  if (write_ok && ::ftruncate(ofd, static_cast<off_t>(data_base_off + total_hal)) != 0) {
    write_ok = false;
  }
  ::close(ofd);
  if (!write_ok || ::rename(tmp_path.c_str(), shk2_cache_path) != 0) {
    ::unlink(tmp_path.c_str());
    SetDecodeError("failed writing/renaming k1shk2 file");
    return -1;
  }
  if (out_total_hal_bytes) *out_total_hal_bytes = total_hal;
  return 0;
}

int nc16_decode_init_k1_shk2(void* ctx, void* k1_shk2_buf, void* k1_shk2_host,
                             uint64_t k1_shk2_bytes,
                             const char* shk2_cache_path) {
  g_decode_error.clear();
  if (!ctx || !k1_shk2_buf || !k1_shk2_host || !shk2_cache_path ||
      !shk2_cache_path[0]) {
    SetDecodeError("nc16_decode_init_k1_shk2: invalid args");
    return -1;
  }
  auto* c = static_cast<DecodeContext*>(ctx);
  int sfd = ::open(shk2_cache_path, O_RDONLY | O_CLOEXEC);
  if (sfd < 0) {
    SetDecodeError(std::string("failed to open k1shk2 file: ") +
                   shk2_cache_path);
    return -1;
  }
  K1Shk2FileHeader hdr = {};
  if (!ReadFullFd(sfd, &hdr, sizeof(hdr), 0) ||
      std::memcmp(hdr.magic, "NC16SHK2", 8) != 0 || hdr.version != 2u) {
    ::close(sfd);
    SetDecodeError("bad k1shk2 header");
    return -1;
  }
  if (k1_shk2_bytes < hdr.total_hal_bytes) {
    ::close(sfd);
    SetDecodeError("k1_shk2_buf too small");
    return -1;
  }
  std::vector<K1Shk2TensorEntry> entries(hdr.n_tensors);
  if (!ReadFullFd(sfd, entries.data(),
                  static_cast<uint64_t>(hdr.n_tensors) *
                      sizeof(K1Shk2TensorEntry),
                  sizeof(hdr))) {
    ::close(sfd);
    SetDecodeError("failed reading k1shk2 TOC");
    return -1;
  }
  const uint64_t data_base_off = nc16_align_up(
      sizeof(K1Shk2FileHeader) +
          static_cast<uint64_t>(hdr.n_tensors) * sizeof(K1Shk2TensorEntry),
      NC16_PAGE_ALIGN);
  if (!ReadFullFd(sfd, k1_shk2_host, hdr.total_hal_bytes, data_base_off)) {
    ::close(sfd);
    SetDecodeError("short read streaming k1shk2 payload into HAL");
    return -1;
  }
  ::close(sfd);

  for (const auto& e : entries) {
    for (size_t bi = 0; bi < c->blocks.size(); ++bi) {
      if (c->blocks[bi].sub_idx == e.sub_idx) {
        K1Shk2Desc* dst = (e.kind == 0u) ? &c->k1_blocks[bi].gdp_shk2
                                         : &c->k1_blocks[bi].w1_shk2;
        dst->n_out = e.n_out;
        dst->k_in = e.k_in;
        dst->stream_words = e.stream_words;
        dst->shift_mode = e.shift_mode;
        dst->lut_off = e.lut_off;
        dst->ist_off = e.ist_off;
        dst->ist_len = e.ist_len;
        dst->orow_off = e.orow_off;
        dst->orow_len = e.orow_len;
        dst->gb_off = e.gb_off;
        dst->gb_len = e.gb_len;
        dst->base_off = e.base_off;
        dst->base_len = e.base_len;
        dst->stream_off = e.stream_off;
        dst->stream_len = e.stream_len;
        dst->sm6_off = e.sm6_off;
        dst->sm6_len = e.sm6_len;
        dst->valid = true;
        break;
      }
    }
  }
  c->k1_shk2_buf = k1_shk2_buf;
  c->k1_shk2_host = static_cast<uint8_t*>(k1_shk2_host);
  c->k1_shk2_bytes = k1_shk2_bytes;
  c->k1_shk2_ready = true;
  return 0;
}

void nc16_decode_reset_state(void* ctx) {
  if (!ctx) return;
  auto* c = static_cast<DecodeContext*>(ctx);
  c->WaitAsyncRlsReplay();
  c->DrainAllPrefetches();
  c->consec_zero_miss_layers = 0;
  c->pending_dsa_kv.clear();
  // Drop any uncommitted sequential-verify window state so the KV deferral
  // flag can never leak into normal decoding.
  if (c->vk_seq_active || c->vk_seq_defer_kv) {
    c->vk_seq_active = false;
    c->vk_seq_defer_kv = false;
    c->vk_seq_k = 0;
    c->vk_seq_has_gdp = false;
    c->vk_seq_gdp_snaps.clear();
    c->vk_seq_ring_snaps.clear();
    c->vk_pending_dsa_kv.clear();
  }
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
  c->WaitAsyncRlsReplay();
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
    if (c->RecordNonMoeBlock(static_cast<uint32_t>(block_idx), b, abliterate) !=
        0)
      return -1;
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
  if (c->RecordMoeStepA(static_cast<uint32_t>(block_idx), b) != 0) return -1;
  uint64_t sig_a = 0;
  if (c->SubmitAsync(&sig_a) != 0) return -1;
  if (c->WaitSignal(sig_a) != 0) return -1;

  uint64_t sig_b = 0;
  bool used_cs = false;
  bool used_pen = false;
  if (c->RunMoeBodyAndChainTail(static_cast<uint32_t>(block_idx), token_pos,
                                abliterate, /*chain_tail=*/false,
                                NC16_DECODE_NO_LOGITS, 0.0f, nullptr, &used_cs,
                                &used_pen, &sig_b) != 0) {
    return -1;
  }
  int rc = c->WaitSignal(sig_b);
  c->FlushPendingDsaKv();
  return rc;
}

// NC16_VK_BISECT debug APIs (tests only, env-gated dumps): drive the K=1 path
// block-by-block so tests/bisect_vk_k1.py can diff it against the batched
// verify_k path residual-by-residual.
int nc16_decode_debug_load_embed(void* ctx, int32_t token_id) {
  if (!ctx) return -1;
  auto* c = static_cast<DecodeContext*>(ctx);
  // Verbatim copy of nc16_decode_step_token step 1 (cached O_DIRECT embedding
  // lookup -> BF16->FP32 broadcast to the 3 residual streams), without running
  // any block.
  if (token_id < 0 || static_cast<uint32_t>(token_id) >= c->embed_rows) {
    SetDecodeError("token_id out of range");
    return -1;
  }
  if (c->embed_cache_tags.empty()) {
    c->embed_cache_tags.assign(DecodeContext::kEmbedCacheSlots, -1);
    c->embed_cache_bf16.resize(
        static_cast<size_t>(DecodeContext::kEmbedCacheSlots) * c->embed_cols);
  }
  const uint32_t e_slot =
      static_cast<uint32_t>(token_id) & (DecodeContext::kEmbedCacheSlots - 1u);
  uint16_t* row_ptr =
      c->embed_cache_bf16.data() + static_cast<size_t>(e_slot) * c->embed_cols;
  if (c->embed_cache_tags[e_slot] != token_id) {
    int rc = c->uring->ReadEmbeddingRow(
        c->embed_offset, static_cast<uint64_t>(token_id), c->embed_row_stride,
        static_cast<uint64_t>(c->embed_cols) * 2ULL, row_ptr);
    if (rc != 0) {
      SetDecodeError("ReadEmbeddingRow failed rc=" + std::to_string(rc));
      return -1;
    }
    c->embed_cache_tags[e_slot] = token_id;
  }
  float* st0 = c->WsF32(c->ws.streams);
  float* st1 = st0 + c->dim;
  float* st2 = st1 + c->dim;
  for (uint32_t i = 0; i < c->dim; ++i) {
    uint32_t u = static_cast<uint32_t>(row_ptr[i]) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    st0[i] = f;
    st1[i] = f;
    st2[i] = f;
  }
  return 0;
}

int nc16_decode_debug_dump_ws(void* ctx, const char* tag) {
  if (!ctx || !tag) return -1;
  auto* c = static_cast<DecodeContext*>(ctx);
  c->BisectDumpSlices(tag, /*from_vk=*/false);
  return 0;
}

int nc16_decode_debug_final_readout(void* ctx, int32_t mode, float cs_margin,
                                    int32_t* out_token_id) {
  if (!ctx) return -1;
  auto* c = static_cast<DecodeContext*>(ctx);
  bool used_cs = false;
  bool used_pen = false;
  if (nc16_hal_batch_begin(c->hal) != 0) {
    SetDecodeError(nc16_hal_last_error());
    return -1;
  }
  if (c->RecordFinalReadoutAndLmHead(mode, cs_margin, &used_cs, &used_pen) != 0)
    return -1;
  uint64_t sig = 0;
  if (c->SubmitAsync(&sig) != 0) return -1;
  if (c->WaitSignal(sig) != 0) return -1;
  c->BisectDumpSlices("ref_final", /*from_vk=*/false);
  if (out_token_id) {
    if (used_pen && mode == NC16_DECODE_GREEDY_CS) {
      *out_token_id = c->WsI32(c->ws.pen_out_id)[0];
    } else if (used_pen || used_cs) {
      SetDecodeError("debug_final_readout: unsupported mode/path combo");
      return -1;
    } else {
      const uint32_t V =
          c->pen_ready ? c->pen_vocab : c->output_weight.n_out;
      const float* lg = c->WsF32(c->ws.logits);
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
  }
  return 0;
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
  c->cur_step_token_id = token_id;
  c->prev_moe_layer_idx = -1;
  c->prev_moe_topk = 0;
  if (out_used_full_logits) *out_used_full_logits = 0;
  if (out_surv_cnt) *out_surv_cnt = 0;

  // 0-FLOP tap capture: reset per-token meta + host router mirror.
  if (c->tap_capture_enabled && c->k1_aux_host && c->gpu_tap_meta_off != 0) {
    c->tap_valid_mask = 0;
    int32_t* meta =
        reinterpret_cast<int32_t*>(c->k1_aux_host + c->gpu_tap_meta_off);
    meta[0] = token_id;   // input token id
    meta[1] = token_pos;  // position
    meta[2] = 0;          // valid mask (host-tracked in tap_valid_mask, returned
                          // by nc16_decode_read_taps as meta[2]; bit s = slot s)
    meta[3] = static_cast<int32_t>(c->topk);
    meta[4] = 0;
    meta[5] = 0;
    meta[6] = 0;
    meta[7] = 0;
    std::memset(c->tap_router_host, 0, sizeof(c->tap_router_host));
    std::memset(c->tap_h_lat_host, 0, sizeof(c->tap_h_lat_host));
  }

  // 1. Cached / O_DIRECT embedding lookup -> broadcast BF16->FP32 to 3 streams
  {
    const uint64_t t0 = NowUs();
    if (token_id < 0 || static_cast<uint32_t>(token_id) >= c->embed_rows) {
      SetDecodeError("token_id out of range");
      return -1;
    }
    if (c->embed_cache_tags.empty()) {
      c->embed_cache_tags.assign(DecodeContext::kEmbedCacheSlots, -1);
      c->embed_cache_bf16.resize(
          static_cast<size_t>(DecodeContext::kEmbedCacheSlots) * c->embed_cols);
    }
    const uint32_t e_slot =
        static_cast<uint32_t>(token_id) & (DecodeContext::kEmbedCacheSlots - 1u);
    uint16_t* row_ptr =
        c->embed_cache_bf16.data() + static_cast<size_t>(e_slot) * c->embed_cols;
    if (c->embed_cache_tags[e_slot] != token_id) {
      int rc = c->uring->ReadEmbeddingRow(
          c->embed_offset, static_cast<uint64_t>(token_id), c->embed_row_stride,
          static_cast<uint64_t>(c->embed_cols) * 2ULL, row_ptr);
      if (rc != 0) {
        SetDecodeError("ReadEmbeddingRow failed rc=" + std::to_string(rc));
        return -1;
      }
      c->embed_cache_tags[e_slot] = token_id;
    }
    float* st0 = c->WsF32(c->ws.streams);
    float* st1 = st0 + c->dim;
    float* st2 = st1 + c->dim;
    for (uint32_t i = 0; i < c->dim; ++i) {
      uint32_t u = static_cast<uint32_t>(row_ptr[i]) << 16;
      float f = 0.0f;
      std::memcpy(&f, &u, sizeof(f));
      st0[i] = f;
      st1[i] = f;
      st2[i] = f;
    }
    c->perf.embed_us += (NowUs() - t0);
  }

  // 2. Zero-Sync 1-CB Chained GPU-Only Fast Path (ZERO GPU spin-waits!)
  //    When cache has been 100% warm (consec_zero_miss_layers >= 28), record ALL
  //    72 sublayers + lm_head into ONE CB using exact GPU Top-10 routing + resident
  //    descriptor table (drops gpu_waits 29 -> 1!). On any rare surprise miss at
  //    layer M, GPU snapshots streams[9216], gates all GDP state updates for >= M,
  //    and host seamlessly resumes normal per-layer loop from layer M!
  bool used_cs = false;
  bool used_pen = false;
  uint64_t pending_sig = 0;
  uint32_t cur_idx = 0;
  bool cur_ms_prelaunched = false;
  bool completed_in_1cb = false;

  // Hide cold MoE 0..2 slabs behind the ~4 ms pre-MoE-0 dense window (4x MLP + 4x GDP)!
  // Uses zero-GPU TokenExpertTable (72-84% precision) first, plus optional RLS boundary!
  if (c->enable_spec_prefetch && c->slab_direct_io_safe &&
      c->consec_zero_miss_layers < 28u && cur_idx < c->blocks.size()) {
    c->uring_reqs_scratch.clear();
    if (c->spec_enable_prologue_prefetch) {
      c->IssuePrologueTokenPrefetches(token_id, c->uring_reqs_scratch);
    }
    if (c->spec_enable_boundary_prefetch) {
      c->IssueSpecPrefetches(0u, 3u, c->uring_reqs_scratch, 2u, 0.25);
    }
    if (!c->uring_reqs_scratch.empty()) {
      const uint64_t t_sub0 = NowUs();
      c->uring_comps_scratch.clear();
      int rc = c->uring->SubmitAsync(c->uring_reqs_scratch,
                                     &c->uring_comps_scratch);
      c->perf.uring_wait_us += (NowUs() - t_sub0);
      if (rc != 0) {
        SetDecodeError("uring->SubmitAsync (pre-MoE-0) failed rc=" +
                       std::to_string(rc));
        return -1;
      }
    }
  }

  const uint32_t n_total_kv = static_cast<uint32_t>(token_pos + 1);
  // H1c: the chained 1-CB path runs its own GPU-side router + async cache
  // replay, so it is disabled inside verify windows; stepped tokens then all
  // flow through the normal pipelined path where the tentative (polluted)
  // access semantics are enforced at a single choke point.
  const bool can_chained_1cb =
      !c->disable_chained_1cb && !c->h1c_window && !c->ProfActive() && c->UseK1FastPath() &&
      c->consec_zero_miss_layers >= 28u && c->kernels.k1_gpu_route_top10 &&
      c->kernels.k1_gdp_step_fast_gated && c->kernels.dsa_kv_append_bf16 &&
      c->gpu_item_to_slot_off != 0 && c->any_valid_v5_slot >= 0 &&
      c->n_moe_layers <= 28u && c->n_experts <= 512u && c->topk <= 10u &&
      n_total_kv <= c->dsa_topk && n_total_kv <= c->max_hot_kv_tokens;

  if (can_chained_1cb) {
    int32_t* ab_host =
        reinterpret_cast<int32_t*>(c->k1_aux_host + c->gpu_abort_off);
    ab_host[0] = 0;
    ab_host[1] = -1;
    ab_host[2] = c->any_valid_v5_slot;
    ab_host[3] = 0;
    ab_host[4] = token_pos;
    ab_host[5] = static_cast<int32_t>(n_total_kv);

    const bool use_reusable =
        (c->kernels.dsa_kv_append_bf16_dyn != nullptr &&
         c->kernels.k1_dsa_decode_coop_dyn != nullptr);
    const bool reuse_hit =
        use_reusable && c->cached_1cb != nullptr &&
        c->cached_1cb_mode == mode && c->cached_1cb_ablit == abliterate &&
        c->cached_1cb_csm == cs_margin;

    uint32_t moe_block_indices[28];
    DecodeContext::PendingDsa1Cb dsa_log[16];
    uint32_t n_dsa_log = 0;

    if (reuse_hit) {
      used_cs = c->cached_1cb_used_cs;
      used_pen = c->cached_1cb_used_pen;
      std::memcpy(moe_block_indices, c->cached_1cb_moe_blocks,
                  sizeof(moe_block_indices));
      n_dsa_log = c->cached_1cb_n_dsa_log;
      std::memcpy(dsa_log, c->cached_1cb_dsa_log,
                  n_dsa_log * sizeof(DecodeContext::PendingDsa1Cb));
      // Replay executes the tap_copy dispatches recorded into the cached CB, so
      // restore the slot mask saved at record time (token start cleared it).
      c->tap_valid_mask = c->cached_1cb_tap_mask;
      uint64_t sig_1cb = 0;
      if (nc16_hal_reusable_submit_async(c->hal, c->cached_1cb, &sig_1cb) != 0) {
        SetDecodeError(std::string("reusable_submit_async failed: ") +
                       nc16_hal_last_error());
        return -1;
      }
      c->perf.gpu_submits++;
      if (c->WaitSignal(sig_1cb) != 0) return -1;
    } else {
      if (use_reusable) {
        if (c->cached_1cb) {
          nc16_hal_reusable_release(c->hal, c->cached_1cb);
          c->cached_1cb = nullptr;
        }
        if (nc16_hal_batch_begin_reusable(c->hal) != 0) {
          SetDecodeError(nc16_hal_last_error());
          return -1;
        }
      } else {
        if (nc16_hal_batch_begin(c->hal) != 0) {
          SetDecodeError(nc16_hal_last_error());
          return -1;
        }
      }
      bool seen_moe = false;
      for (uint32_t m = 0; m < 28u; ++m) moe_block_indices[m] = 0u;

      for (uint32_t bi = 0; bi < c->blocks.size(); ++bi) {
        const auto& b = c->blocks[bi];
        if (b.ltype == NC16_BLOCK_MLP || b.ltype == NC16_BLOCK_LINEAR_ATTN) {
          if (c->RecordNonMoeBlock(bi, b, abliterate, /*gated_abort=*/seen_moe) !=
              0)
            return -1;
          continue;
        }
        seen_moe = true;
        const uint32_t mi = static_cast<uint32_t>(b.moe_idx);
        if (mi < 28u) moe_block_indices[mi] = bi;
        const auto& k1b = c->k1_blocks[bi];

        // Wave-Fused Zero-Bubble Shortcut-MoE Schedule (100% conflict-free & abort-safe!):
        // Wave 1: moe_pre_norm (1 WG) || attn_norm (1 WG)
        if (c->DispatchReadStreamsRmsNorm(b.moe_read_logit, b.moe_pre_norm_w,
                                          c->ws.routed_in, 0) != 0)
          return -1;
        if (c->DispatchReadStreamsRmsNorm(b.attn_read_logit, b.attn_norm_w,
                                          c->ws.x_norm, 1) != 0)
          return -1;
        if (c->MaybeCaptureTap(DecodeContext::TapSlotForSubIdx(b.sub_idx), 1) != 0)
          return -1;

        if (b.ltype == NC16_BLOCK_SHORTCUT_MOE_GDP) {
          // Wave 2-3: Step A (moe_gate || moe_down -> comb) -> Wave 4: GPU Top-10 router!
          // Keeping e8m0_batch (3.11 ms) 100% hidden inside gdp_in_proj (12.1 ms)!
          if (c->DispatchK1KsplitOnly(b.moe_gate, k1b.moe_gate_ks,
                                      c->ws.routed_in, c->ws.k1_ks_partial,
                                      0) != 0)
            return -1;
          if (c->DispatchK1KsplitOnly(b.moe_down_proj, k1b.moe_down_ks,
                                      c->ws.routed_in, c->ws.k1_ks_partial2,
                                      1) != 0)
            return -1;
          if (c->DispatchK1Combine(b.moe_gate.n_out, k1b.moe_gate_ks.ks, 0,
                                   c->ws.k1_ks_partial, c->ws.upd, {}, {},
                                   c->ws.router_logits, 0) != 0)
            return -1;
          if (c->DispatchK1Combine(b.moe_down_proj.n_out, k1b.moe_down_ks.ks, 4,
                                   c->ws.k1_ks_partial2, c->ws.upd, {}, {},
                                   c->ws.h_lat, 1) != 0)
            return -1;
          // Wave 4: GPU Top-10 router + desc copy (runs BEFORE GDP state & streams mutation!)
          if (c->DispatchK1GpuRouteTop10(b, 1) != 0) return -1;
          // Wave 5: e8m0_batch (20 WG, 3.11 ms) || gdp_in_proj (291 WG, 12.1 ms) -> 100% hidden!
          if (c->DispatchK1E8m0BatchPrebuilt(c->topk, 0) != 0) return -1;
          if (c->k1_shk2_ready && k1b.gdp_shk2.valid &&
              c->kernels.sfc_bf16_shk2_gemv) {
            if (c->DispatchK1Shk2(k1b.gdp_shk2, c->ws.x_norm,
                                  c->ws.k1_gdp_multi_y, 0, 1) != 0)
              return -1;
          } else {
            if (c->DispatchK1Multi(k1b.gdp_multi, c->ws.x_norm,
                                   c->ws.k1_gdp_multi_y, 1) != 0)
              return -1;
          }
          // Wave 6: gdp_step_fast_gated (24 WG, ~0.28 ms)
          const uint64_t mb = c->ws.k1_gdp_multi_y.off;
          if (c->DispatchGdpStepBuffers(b, mb + 0ULL, mb + 6144ULL,
                                        mb + 24576ULL, mb + 61440ULL,
                                        mb + 73728ULL, mb + 74240ULL, 1,
                                        /*gated_abort=*/true) != 0)
            return -1;
          // Wave 7: w1_batch (320 WG) || gdp_wo (ks=8 -> partial)!
          if (c->DispatchK1MoeW1BatchPrebuilt(c->topk, 0) != 0) return -1;
          if (c->DispatchK1KsplitOnly(b.gdp_wo, k1b.gdp_wo_ks, c->ws.gdp_y,
                                      c->ws.k1_ks_partial, 1) != 0)
            return -1;
          // Wave 8: comb(gdp_wo, mode=2 -> streams)
          if (c->DispatchK1Combine(b.gdp_wo.n_out, k1b.gdp_wo_ks.ks, 2,
                                   c->ws.k1_ks_partial, c->ws.upd,
                                   b.attn_write_logit, b.attn_ret_logit,
                                   c->ws.upd, 1) != 0)
            return -1;
        } else {
          // DSA+MoE block: Wave 2-3 Step A -> Wave 4 router -> Wave 5 e8m0 || dsa_multi
          if (c->DispatchK1KsplitOnly(b.moe_gate, k1b.moe_gate_ks,
                                      c->ws.routed_in, c->ws.k1_ks_partial,
                                      0) != 0)
            return -1;
          if (c->DispatchK1KsplitOnly(b.moe_down_proj, k1b.moe_down_ks,
                                      c->ws.routed_in, c->ws.k1_ks_partial2,
                                      1) != 0)
            return -1;
          if (c->DispatchK1Combine(b.moe_gate.n_out, k1b.moe_gate_ks.ks, 0,
                                   c->ws.k1_ks_partial, c->ws.upd, {}, {},
                                   c->ws.router_logits, 0) != 0)
            return -1;
          if (c->DispatchK1Combine(b.moe_down_proj.n_out, k1b.moe_down_ks.ks, 4,
                                   c->ws.k1_ks_partial2, c->ws.upd, {}, {},
                                   c->ws.h_lat, 1) != 0)
            return -1;
          if (c->DispatchK1GpuRouteTop10(b, 1) != 0) return -1;
          if (c->DispatchK1E8m0BatchPrebuilt(c->topk, 0) != 0) return -1;
          if (c->DispatchK1Multi(k1b.dsa_multi, c->ws.x_norm,
                                 c->ws.k1_dsa_multi_y, 1) != 0)
            return -1;
          const uint64_t q_off = c->ws.k1_dsa_multi_y.off + 0ULL;
          const uint64_t k_off = c->ws.k1_dsa_multi_y.off + 4096ULL * 4ULL;
          const uint64_t v_off = c->ws.k1_dsa_multi_y.off + 4352ULL * 4ULL;
          const int32_t dsa_idx = b.dsa_idx;
          const uint64_t hk_off = c->DsaHotKOff(dsa_idx);
          const uint64_t hv_off = c->DsaHotVOff(dsa_idx);
          const uint64_t layer_bytes = c->DsaLayerBytes();
          if (use_reusable) {
            const uint64_t app_sc[1] = {
                static_cast<uint64_t>(c->max_hot_kv_tokens)};
            void* const app_bufs[5] = {c->ws_buf, c->ws_buf, c->dsa_hot_kv_buf,
                                       c->dsa_hot_kv_buf, c->k1_aux_buf};
            const uint64_t app_offs[5] = {k_off, v_off, hk_off, hv_off,
                                          c->gpu_abort_off};
            const uint64_t app_lens[5] = {c->ws.dsa_k.len, c->ws.dsa_v.len,
                                          layer_bytes, layer_bytes, 32ULL};
            if (c->Dispatch(c->kernels.dsa_kv_append_bf16_dyn, 1, 1, 1, app_sc,
                            1, app_bufs, app_offs, app_lens, 5, 1) != 0)
              return -1;
            if (c->DispatchDsaDecodeCoreDyn(q_off, c->dsa_hot_kv_buf, hk_off,
                                            hv_off, layer_bytes, 1) != 0)
              return -1;
          } else {
            const uint64_t app_sc[2] = {
                static_cast<uint64_t>(token_pos),
                static_cast<uint64_t>(c->max_hot_kv_tokens)};
            void* const app_bufs[4] = {c->ws_buf, c->ws_buf, c->dsa_hot_kv_buf,
                                       c->dsa_hot_kv_buf};
            const uint64_t app_offs[4] = {k_off, v_off, hk_off, hv_off};
            const uint64_t app_lens[4] = {c->ws.dsa_k.len, c->ws.dsa_v.len,
                                          layer_bytes, layer_bytes};
            if (c->Dispatch(c->kernels.dsa_kv_append_bf16, 1, 1, 1, app_sc, 2,
                            app_bufs, app_offs, app_lens, 4, 1) != 0)
              return -1;
            if (c->DispatchDsaDecodeCore(n_total_kv, q_off, c->dsa_hot_kv_buf,
                                         hk_off, hv_off, 1) != 0)
              return -1;
          }
          if (n_dsa_log < 16u) {
            dsa_log[n_dsa_log++] = {dsa_idx, static_cast<int32_t>(mi)};
          }
          // Wave 6 (DSA): w1_batch (320 WG) || dsa_wo (ks=4 -> partial)!
          if (c->DispatchK1MoeW1BatchPrebuilt(c->topk, 0) != 0) return -1;
          if (c->DispatchK1KsplitOnly(b.dsa_wo, k1b.dsa_wo_ks, c->ws.dsa_o,
                                      c->ws.k1_ks_partial, 1) != 0)
            return -1;
          if (c->DispatchK1Combine(b.dsa_wo.n_out, k1b.dsa_wo_ks.ks, 2,
                                   c->ws.k1_ks_partial, c->ws.upd,
                                   b.attn_write_logit, b.attn_ret_logit,
                                   c->ws.upd, 1) != 0)
            return -1;
        }

        // Wave 8: shared_norm -> w2_zskip_batch (80 WG) || shared_w1 (256 WG)!
        if (c->DispatchReadStreamsRmsNorm(b.ffn_read_logit, b.ffn_norm_w,
                                          c->ws.shared_in, 1) != 0)
          return -1;
        if (c->DispatchK1MoeW2BatchPrebuilt(c->topk, 0) != 0) return -1;
        if (c->k1_shk2_ready && k1b.w1_shk2.valid &&
            c->kernels.sfc_bf16_shk2_gemv) {
          if (c->DispatchK1Shk2(k1b.w1_shk2, c->ws.shared_in, c->ws.shared_a,
                                /*add_flag=3*/ 3, 1) != 0)
            return -1;
          // Combine routed w2 -> routed_norm
          const uint64_t cr_sc[2] = {static_cast<uint64_t>(c->cur_moe_combine_slots),
                                     F32ToU64(c->rms_eps)};
          void* const cr_bufs[3] = {c->ws_buf, c->dense_buf, c->ws_buf};
          const uint64_t cr_offs[3] = {c->ws.slot_out.off,
                                       b.moe_latent_norm_w.off,
                                       c->ws.routed_norm.off};
          const uint64_t cr_lens[3] = {
              static_cast<uint64_t>(c->cur_moe_combine_slots) * 768ULL * 4ULL,
              b.moe_latent_norm_w.len, c->ws.routed_norm.len};
          if (c->Dispatch(c->kernels.k1_w2_combine_rmsnorm, 1, 1, 1, cr_sc, 2,
                          cr_bufs, cr_offs, cr_lens, 3, 1) != 0)
            return -1;
        } else {
          if (c->DispatchK1KsplitOnly(b.shared_w1, k1b.shared_w1_ks,
                                      c->ws.shared_in, c->ws.k1_ks_partial,
                                      1) != 0)
            return -1;
          // Wave 9: w2_combine_rmsnorm (1 WG -> routed_norm) || comb(shared_w1 -> shared_a)!
          const uint64_t cr_sc[2] = {static_cast<uint64_t>(c->cur_moe_combine_slots),
                                     F32ToU64(c->rms_eps)};
          void* const cr_bufs[3] = {c->ws_buf, c->dense_buf, c->ws_buf};
          const uint64_t cr_offs[3] = {c->ws.slot_out.off,
                                       b.moe_latent_norm_w.off,
                                       c->ws.routed_norm.off};
          const uint64_t cr_lens[3] = {
              static_cast<uint64_t>(c->cur_moe_combine_slots) * 768ULL * 4ULL,
              b.moe_latent_norm_w.len, c->ws.routed_norm.len};
          if (c->Dispatch(c->kernels.k1_w2_combine_rmsnorm, 1, 1, 1, cr_sc, 2,
                          cr_bufs, cr_offs, cr_lens, 3, 0) != 0)
            return -1;
          if (c->DispatchK1Combine(b.shared_w1.n_out, k1b.shared_w1_ks.ks,
                                   /*mode=1 clamped_relu2*/ 1,
                                   c->ws.k1_ks_partial, c->ws.upd, {}, {},
                                   c->ws.shared_a, 1) != 0)
            return -1;
        }

        // Wave 10: shared_w2_zskip (-> partial) || moe_up (ks=4 -> partial2)!
        // Wave 11: comb(shared_w2 -> shared_out) || comb(moe_up -> routed_out)!
        if (((c->k1_zskip_ready && k1b.w2_zskip.valid &&
              c->kernels.k1_bf16_w2_zskip) ||
             (b.shared_w2.codec == NC16_CODEC_BF16_DWZ48 &&
              c->kernels.nc16_dwz48_w2_zskip)) &&
            k1b.moe_up_ks.valid &&
            c->ws.k1_ks_partial2.len >=
                static_cast<uint64_t>(k1b.moe_up_ks.ks) * b.moe_up_proj.n_out *
                    4ULL) {
          if (b.shared_w2.codec == NC16_CODEC_BF16_DWZ48) {
            if (c->DispatchDwz48Only(b.shared_w2, c->ws.shared_a, 0) != 0)
              return -1;
          } else {
            if (c->DispatchK1W2ZskipOnly(k1b.w2_zskip, c->ws.shared_a, 0) != 0)
              return -1;
          }
          if (c->DispatchK1KsplitOnly(b.moe_up_proj, k1b.moe_up_ks,
                                      c->ws.routed_norm, c->ws.k1_ks_partial2,
                                      1) != 0)
            return -1;
          if (c->DispatchK1Combine(3072u,
                                   (b.shared_w2.codec == NC16_CODEC_BF16_DWZ48)
                                       ? c->Dwz48Partials()
                                       : 128u,
                                   0, c->ws.k1_ks_partial, c->ws.upd, {}, {},
                                   c->ws.shared_out, 0) != 0)
            return -1;
          if (c->DispatchK1Combine(b.moe_up_proj.n_out, k1b.moe_up_ks.ks, 0,
                                   c->ws.k1_ks_partial2, c->ws.upd, {}, {},
                                   c->ws.routed_out, 1) != 0)
            return -1;
          // Wave 12: fused vec_add(routed_out, shared_out) + write_streams + abliterate!
          const uint32_t gx = (c->dim + 255u) / 256u;
          const uint64_t f_sc[1] = {c->dim};
          void* const f_bufs[5] = {c->ws_buf, c->ws_buf, c->ws_buf,
                                   c->param_f32_buf, c->param_f32_buf};
          const uint64_t f_offs[5] = {c->ws.routed_out.off,
                                      c->ws.shared_out.off, c->ws.streams.off,
                                      b.ffn_write_logit.off,
                                      b.ffn_ret_logit.off};
          const uint64_t f_lens[5] = {c->ws.routed_out.len,
                                      c->ws.shared_out.len, c->ws.streams.len,
                                      b.ffn_write_logit.len,
                                      b.ffn_ret_logit.len};
          if (c->Dispatch(c->kernels.vec_add_write_streams, gx, 1, 1, f_sc, 1,
                          f_bufs, f_offs, f_lens, 5, 1) != 0)
            return -1;
          if (c->DispatchMaybeAbliterate(b, abliterate) != 0) return -1;
        } else {
          if (c->k1_zskip_ready && k1b.w2_zskip.valid &&
              c->kernels.k1_bf16_w2_zskip) {
            if (c->DispatchK1W2ZskipAndCombine(k1b.w2_zskip, c->ws.shared_a, 0,
                                               {}, {}, c->ws.shared_out,
                                               1) != 0)
              return -1;
          } else if (k1b.shared_w2_ks.valid && b.shared_w2.s1_len > 0) {
            if (c->DispatchK1KsplitOnly(b.shared_w2, k1b.shared_w2_ks,
                                        c->ws.shared_a, c->ws.k1_ks_partial,
                                        1) != 0)
              return -1;
            if (c->DispatchK1Combine(b.shared_w2.n_out, k1b.shared_w2_ks.ks, 0,
                                     c->ws.k1_ks_partial, c->ws.upd, {}, {},
                                     c->ws.shared_out, 1) != 0)
              return -1;
          } else {
            if (c->DispatchDenseLinear(b.shared_w2, c->ws.shared_a,
                                       c->ws.shared_out, 0, 1) != 0)
              return -1;
          }
          if (c->DispatchDenseLinear(b.moe_up_proj, c->ws.routed_norm,
                                     c->ws.routed_out, 0, 1) != 0)
            return -1;
          const uint32_t gx = (c->dim + 255u) / 256u;
          const uint64_t f_sc[1] = {c->dim};
          void* const f_bufs[5] = {c->ws_buf, c->ws_buf, c->ws_buf,
                                   c->param_f32_buf, c->param_f32_buf};
          const uint64_t f_offs[5] = {c->ws.routed_out.off,
                                      c->ws.shared_out.off, c->ws.streams.off,
                                      b.ffn_write_logit.off,
                                      b.ffn_ret_logit.off};
          const uint64_t f_lens[5] = {c->ws.routed_out.len,
                                      c->ws.shared_out.len, c->ws.streams.len,
                                      b.ffn_write_logit.len,
                                      b.ffn_ret_logit.len};
          if (c->Dispatch(c->kernels.vec_add_write_streams, gx, 1, 1, f_sc, 1,
                          f_bufs, f_offs, f_lens, 5, 1) != 0)
            return -1;
          if (c->DispatchMaybeAbliterate(b, abliterate) != 0) return -1;
        }
      }

      if (c->RecordFinalReadoutAndLmHead(mode, cs_margin, &used_cs, &used_pen) !=
          0)
        return -1;
      uint64_t sig_1cb = 0;
      if (use_reusable) {
        c->cached_1cb = nc16_hal_batch_finalize_reusable(c->hal);
        if (!c->cached_1cb) {
          SetDecodeError(std::string("finalize_reusable failed: ") +
                         nc16_hal_last_error());
          return -1;
        }
        c->cached_1cb_mode = mode;
        c->cached_1cb_ablit = abliterate;
        c->cached_1cb_csm = cs_margin;
        c->cached_1cb_used_cs = used_cs;
        c->cached_1cb_used_pen = used_pen;
        std::memcpy(c->cached_1cb_moe_blocks, moe_block_indices,
                    sizeof(moe_block_indices));
        c->cached_1cb_n_dsa_log = n_dsa_log;
        std::memcpy(c->cached_1cb_dsa_log, dsa_log,
                    n_dsa_log * sizeof(DecodeContext::PendingDsa1Cb));
        c->cached_1cb_tap_mask = c->tap_valid_mask;
        if (nc16_hal_reusable_submit_async(c->hal, c->cached_1cb, &sig_1cb) !=
            0) {
          SetDecodeError(std::string("reusable_submit_async failed: ") +
                         nc16_hal_last_error());
          return -1;
        }
        c->perf.gpu_submits++;
      } else {
        if (c->SubmitAsync(&sig_1cb) != 0) return -1;
      }
      if (c->WaitSignal(sig_1cb) != 0) return -1;
    }

    const int32_t ab_flag = ab_host[0];
    const int32_t ab_moe = ab_host[1];
    const uint32_t commit_moes =
        (ab_flag == 0)
            ? c->n_moe_layers
            : static_cast<uint32_t>(std::clamp(ab_moe, 0,
                                               static_cast<int32_t>(c->n_moe_layers)));

    // Replay DSA pending KV for committed layers (< ab_moe or all)
    for (uint32_t di = 0; di < n_dsa_log; ++di) {
      if (static_cast<uint32_t>(dsa_log[di].moe_idx) < commit_moes) {
        c->pending_dsa_kv.push_back(
            {dsa_log[di].dsa_idx, token_pos, token_pos, 0u});
      }
    }
    c->FlushPendingDsaKv();

    // Replay cache LRU hits + RLS updates on host for committed layers!
    const uint64_t t_rep0 = NowUs();
    const int32_t* rlog =
        reinterpret_cast<const int32_t*>(c->k1_aux_host + c->gpu_route_log_off);
    const float* hlog =
        reinterpret_cast<const float*>(c->k1_aux_host + c->gpu_h_lat_log_off);

    if (ab_flag == 0) {
      // Lossless background RLS+cache replay: overlaps 1.2 ms CPU with next 1-CB!
      c->StartAsyncRlsReplay(commit_moes, c->global_cache_tok, rlog, hlog);
      c->perf.cpu_route_us += (NowUs() - t_rep0);
      c->chained_1cb_tokens++;
      if (c->consec_zero_miss_layers < 1000000u) {
        c->consec_zero_miss_layers += c->n_moe_layers;
      }
      completed_in_1cb = true;
      if (c->tap_capture_enabled && c->k1_aux_host &&
          c->gpu_tap_meta_off != 0) {
        reinterpret_cast<int32_t*>(c->k1_aux_host + c->gpu_tap_meta_off)[4] = 1;
      }
    } else {
      c->WaitAsyncRlsReplay();
      for (uint32_t mi = 0; mi < commit_moes; ++mi) {
        const float* hl_m = hlog + static_cast<size_t>(mi) * 768u;
        const int32_t* t10_m = rlog + static_cast<size_t>(mi) * 16u;
        c->rls->PredictLayer(
            mi, hl_m,
            c->pred_all_buf.data() + static_cast<size_t>(mi) * c->n_experts);
        if (mi == 0) {
          c->cache->BeginToken(c->global_cache_tok, c->pred_all_buf.data());
        } else {
          c->cache->UpdateLayerPreds(static_cast<int32_t>(mi),
                                     c->pred_all_buf.data());
        }
        for (uint32_t sk = 0; sk < c->topk; ++sk) {
          const int32_t eid = t10_m[sk];
          const int32_t iid =
              c->expert_map[static_cast<size_t>(mi) * c->n_experts +
                            static_cast<size_t>(eid)];
          c->evicted_scratch.clear();
          (void)c->cache->Access(iid, &c->evicted_scratch);
        }
        c->rls->ObserveLayer(mi, hl_m, t10_m, c->topk);
      }
      c->perf.cpu_route_us += (NowUs() - t_rep0);
      // Rare mid-token surprise miss! Restore pre-miss streams and seamlessly
      // resume normal per-layer loop from miss_moe_block!
      c->chained_1cb_aborts++;
      c->consec_zero_miss_layers = 0;
      std::memcpy(c->ws_host + c->ws.streams.off,
                  c->k1_aux_host + c->gpu_abort_streams_off,
                  9216ULL * sizeof(float));
      cur_idx = (commit_moes < 28u) ? moe_block_indices[commit_moes]
                                    : static_cast<uint32_t>(c->blocks.size());
      if (nc16_hal_batch_begin(c->hal) != 0) {
        SetDecodeError(nc16_hal_last_error());
        return -1;
      }
      if (cur_idx < c->blocks.size()) {
        if (c->RecordMoeStepA(cur_idx, c->blocks[cur_idx]) != 0) return -1;
      } else {
        if (c->RecordFinalReadoutAndLmHead(mode, cs_margin, &used_cs,
                                           &used_pen) != 0)
          return -1;
      }
      if (c->SubmitAsync(&pending_sig) != 0) return -1;
    }
  }

  if (!can_chained_1cb) {
    c->WaitAsyncRlsReplay();
    // 2. Coalesce leading non-MoE blocks (0..4) + first MoE block's Step A into ONE CB!
    if (nc16_hal_batch_begin(c->hal) != 0) {
      SetDecodeError(nc16_hal_last_error());
      return -1;
    }
    while (cur_idx < c->blocks.size() &&
           (c->blocks[cur_idx].ltype == NC16_BLOCK_MLP ||
            c->blocks[cur_idx].ltype == NC16_BLOCK_LINEAR_ATTN)) {
      if (c->RecordNonMoeBlock(cur_idx, c->blocks[cur_idx], abliterate) != 0)
        return -1;
      cur_idx++;
    }

    if (cur_idx < c->blocks.size()) {
      if (c->RecordMoeStepA(cur_idx, c->blocks[cur_idx]) != 0) return -1;
    } else {
      if (c->RecordFinalReadoutAndLmHead(mode, cs_margin, &used_cs,
                                         &used_pen) != 0)
        return -1;
    }
    if (c->SubmitAsync(&pending_sig) != 0) return -1;

    // Immediately pre-launch CB-MS (Mixer + Shared) for first MoE block behind Step A!
    if (cur_idx < c->blocks.size() &&
        c->CanPrelaunchMoeMixerShared(cur_idx, token_pos)) {
      if (c->PrelaunchMoeMixerShared(cur_idx, token_pos) != 0) return -1;
      cur_ms_prelaunched = true;
    }

    // Hide cold MoE 0..3 slabs behind the ~4 ms pre-MoE-0 dense window (4x MLP + 4x GDP)!
    if (c->enable_spec_prefetch && c->spec_enable_boundary_prefetch &&
        c->slab_direct_io_safe && c->consec_zero_miss_layers < 28u &&
        cur_idx < c->blocks.size()) {
      c->uring_reqs_scratch.clear();
      c->IssueSpecPrefetches(0u, 3u, c->uring_reqs_scratch, 2u, 0.25);
      if (!c->uring_reqs_scratch.empty()) {
        const uint64_t t_sub0 = NowUs();
        c->uring_comps_scratch.clear();
        int rc = c->uring->SubmitAsync(c->uring_reqs_scratch,
                                       &c->uring_comps_scratch);
        c->perf.uring_wait_us += (NowUs() - t_sub0);
        if (rc != 0) {
          SetDecodeError("uring->SubmitAsync (pre-MoE-0) failed rc=" +
                         std::to_string(rc));
          return -1;
        }
        c->ProcessCqeCompletions(c->uring_comps_scratch);
      }
    }
  }

  // 3. Pipelined loop over all 28 Shortcut-MoE blocks (skipped if completed_in_1cb!)
  if (!completed_in_1cb) {
    while (cur_idx < c->blocks.size()) {
      if (c->WaitSignal(pending_sig) != 0) return -1;
      c->FlushPendingDsaKv();

      uint32_t next_idx = cur_idx + 1;
      bool next_ms_prelaunched = false;
      if (c->RunMoeBodyAndChainTail(cur_idx, token_pos, abliterate,
                                    /*chain_tail=*/true, mode, cs_margin,
                                    &next_idx, &used_cs, &used_pen, &pending_sig,
                                    cur_ms_prelaunched,
                                    &next_ms_prelaunched) != 0) {
        return -1;
      }
      cur_idx = next_idx;
      cur_ms_prelaunched = next_ms_prelaunched;
    }
  }

  // 4. Final wait for trailing blocks (40..43) + readout + lm_head!
  const uint64_t t_lmh0 = NowUs();
  if (!completed_in_1cb) {
    // Advance RLS mini-batch token counter (hands off async Cholesky at 128 tok,
    // running on background thread while GPU finishes trailing blocks + lm_head!)
    // H1c: inside a verify window the token-boundary RLS observation is
    // deferred to verify_commit (accepted tokens only).
    if (!c->h1c_window) c->rls->EndToken();
    // Hide next-token MoE 0..2 cold slabs behind the ~5-6 ms trailing + lm_head window!
    if (c->enable_spec_prefetch && !c->h1c_window && c->spec_enable_boundary_prefetch &&
        c->slab_direct_io_safe && c->consec_zero_miss_layers < 28u) {
      c->uring_reqs_scratch.clear();
      c->IssueSpecPrefetches(0u, 2u, c->uring_reqs_scratch, 2u, 0.25);
      if (!c->uring_reqs_scratch.empty()) {
        const uint64_t t_sub0 = NowUs();
        c->uring_comps_scratch.clear();
        int rc = c->uring->SubmitAsync(c->uring_reqs_scratch,
                                       &c->uring_comps_scratch);
        c->perf.uring_wait_us += (NowUs() - t_sub0);
        if (rc != 0) {
          SetDecodeError("uring->SubmitAsync (lm_head boundary) failed rc=" +
                         std::to_string(rc));
          return -1;
        }
        c->ProcessCqeCompletions(c->uring_comps_scratch);
      }
    }
    if (c->WaitSignal(pending_sig) != 0) return -1;
    c->FlushPendingDsaKv();
  }
  if (c->ProfActive()) {
    c->stg.tokens++;
  }
  c->profile_tokens_done++;

  if (mode == NC16_DECODE_NO_LOGITS) {
    c->perf.tokens_stepped++;
    c->perf.total_us += (NowUs() - t_start);
    return 0;
  }

  if (used_pen) {
    const int32_t ov = c->WsI32(c->ws.cs_overflow)[0];
    const int32_t ns = c->WsI32(c->ws.cs_surv_cnt)[0];
    if (mode == NC16_DECODE_GREEDY_CS) {
      // Penumbra greedy already ran fallback_scan + argmax in the SAME CB!
      if (ov == 0) {
        c->perf.penumbra_lmh_hits++;
        c->perf.cs_lmh_hits++;
        c->perf.cs_total_survivors += static_cast<uint64_t>(ns > 0 ? ns : 0);
      } else {
        c->perf.penumbra_lmh_fallbacks++;
        c->perf.cs_lmh_fallbacks++;
      }
      if (out_token_id) *out_token_id = c->WsI32(c->ws.pen_out_id)[0];
      if (out_surv_cnt) *out_surv_cnt = ns;
      c->perf.lmh_us += (NowUs() - t_lmh0);
      c->perf.tokens_stepped++;
      c->perf.total_us += (NowUs() - t_start);
      return 0;
    }
    // NC16_DECODE_SHORTLIST_CS with Penumbra
    if (ov == 0 && ns > 0 && static_cast<uint32_t>(ns) <= c->cs_max_surv) {
      c->perf.penumbra_lmh_hits++;
      c->perf.cs_lmh_hits++;
      c->perf.cs_total_survivors += static_cast<uint64_t>(ns);
      const int32_t* s_ids = c->WsI32(c->ws.cs_surv_ids);
      const float* s_lgs = c->WsF32(c->ws.cs_surv_logits);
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
      c->perf.lmh_us += (NowUs() - t_lmh0);
      c->perf.tokens_stepped++;
      c->perf.total_us += (NowUs() - t_start);
      return 0;
    }
    // Rare shortlist overflow -> compute exact full logits via Penumbra Phase B!
    c->perf.penumbra_lmh_fallbacks++;
    c->perf.cs_lmh_fallbacks++;
    if (c->ComputePenumbraFullLogits(c->ws_buf, c->ws.x_norm.off,
                                     c->ws.x_norm.len, c->ws_buf,
                                     c->ws.logits.off) != 0)
      return -1;
  } else if (used_cs) {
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
  } else if (c->output_weight.s1_len == 0 && c->pen_ready) {
    // Full logits requested while output.weight excluded from dense_buf!
    if (c->ComputePenumbraFullLogits(c->ws_buf, c->ws.x_norm.off,
                                     c->ws.x_norm.len, c->ws_buf,
                                     c->ws.logits.off) != 0)
      return -1;
  }

  // Full logits are in ws.logits
  if (out_used_full_logits) *out_used_full_logits = 1;
  if (mode == NC16_DECODE_GREEDY_CS && out_token_id) {
    const float* lg = c->WsF32(c->ws.logits);
    const uint32_t V = c->pen_ready ? c->pen_vocab : c->output_weight.n_out;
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

int nc16_decode_verify_k(void* ctx, const int32_t* token_ids, uint32_t k_tokens,
                         int32_t token_pos_start, int32_t abliterate,
                         int32_t mode, float cs_margin, uint32_t match_len,
                         uint32_t* out_k_executed, int32_t* out_argmax_ids,
                         float* out_argmax_logits,
                         int32_t* out_used_full_logits) {
  return nc16_decode_verify_k_ex(ctx, token_ids, k_tokens, token_pos_start,
                                 abliterate, mode, cs_margin, match_len,
                                 nullptr, out_k_executed, out_argmax_ids,
                                 out_argmax_logits, out_used_full_logits);
}

int nc16_decode_verify_k_ex(void* ctx, const int32_t* token_ids,
                            uint32_t k_tokens, int32_t token_pos_start,
                            int32_t abliterate, int32_t mode, float cs_margin,
                            uint32_t match_len, const float* path_probs,
                            uint32_t* out_k_executed, int32_t* out_argmax_ids,
                            float* out_argmax_logits,
                            int32_t* out_used_full_logits) {
  if (!ctx || !token_ids || k_tokens == 0) {
    SetDecodeError("nc16_decode_verify_k: invalid args");
    return -1;
  }
  auto* c = static_cast<DecodeContext*>(ctx);
  // Sequential bit-exact verify-K: default ON for v6 (the batched multi-token
  // pass is not bit-exact vs the K=1 path: dense/MoE/lm_head kernel choices
  // differ and the expert hit/miss split changes dispatch grouping, so token
  // ids drift with pool history). Seq mode runs the exact public K=1
  // step_token K times with per-step FP32 GDP snapshots, so every position is
  // bit-identical to a solo K=1 step by construction. NC16_VERIFY_SEQ=0
  // forces the batched pass (Neon A/B); =1 forces seq on any archive.
  bool seq_mode = (c->archive_version == NC16_VERSION_V6);
  if (const char* env = std::getenv("NC16_VERIFY_SEQ")) {
    seq_mode = (std::atoi(env) != 0);
  }
  if (seq_mode) {
    const uint64_t t_start = NowUs();
    const uint32_t k_req = std::min<uint32_t>(k_tokens, NC16_VERIFY_MAX_K);
    for (uint32_t t = 0; t < k_req; ++t) {
      if (token_ids[t] < 0 ||
          static_cast<uint32_t>(token_ids[t]) >= c->embed_rows) {
        SetDecodeError("verify_k token_id out of range");
        return -1;
      }
      c->vk_input_tokens[t] = token_ids[t];
    }
    c->WaitAsyncRlsReplay();
    c->DrainAllPrefetches();
    c->global_cache_tok++;
    c->vk_pending_dsa_kv.clear();
    c->vk_seq_pos0 = token_pos_start;
    c->vk_seq_defer_kv = true;

    // H1c zero-admit window (NC16_H1C, default 1): every stepped token runs
    // with polluted cache accesses (no logical admission / EMA / eviction),
    // physical first-loads are recorded per token, and RLS observations are
    // deferred. verify_commit evicts rejected tails' first-loads and replays
    // accepted tokens causally, so only accepted tokens update residency/RLS.
    if (c->h1c_enabled) {
      c->h1c_window = true;
      c->h1c_cur_tok = 0;
      c->h1c_tok_access.assign(k_req, {});
      c->h1c_tok_newslots.assign(k_req, {});
      c->h1c_rls_log.assign(k_req, {});
      c->h1c_tok_cache_tok.assign(k_req, 0);
    }

    // Prefix-acceptance early exit (default on): stop at the first draft
    // mismatch. With early exit the executed steps are exactly the accepted
    // prefix (commit n == ke), so no rollback snapshots are needed; disabling
    // it (NC16_VERIFY_SEQ_EARLY=0) evaluates all K drafts and exercises the
    // snapshot restore path at commit.
    bool early_exit = true;
    if (const char* env = std::getenv("NC16_VERIFY_SEQ_EARLY")) {
      early_exit = (std::atoi(env) != 0);
    }
    const bool logits_mode = (mode != NC16_DECODE_NO_LOGITS);
    const bool need_snaps = !(early_exit && logits_mode);
    // Per-step FP32 GDP snapshots (S_i = state after i steps) + pre-window
    // DSA hot-ring slot snapshot for the whole window (wrap-safe restore of
    // rejected tail slots at commit). Skipped when early exit makes the
    // executed prefix exactly the accepted prefix (commit n == ke always).
    const bool has_gdp = need_snaps && (c->gdp_state_host != nullptr &&
                                        c->gdp_state_bytes > 0);
    const uint64_t gdp_bytes = c->gdp_state_bytes;
    std::vector<uint8_t> gdp_snaps;
    if (has_gdp) {
      gdp_snaps.resize(static_cast<size_t>(k_req + 1u) * gdp_bytes);
      std::memcpy(gdp_snaps.data(), c->gdp_state_host, gdp_bytes);
    }
    std::vector<uint8_t> ring_snaps;
    const bool has_ring = need_snaps && (c->dsa_hot_kv_host != nullptr &&
                                         c->n_dsa_layers > 0 &&
                                         c->max_hot_kv_tokens > 0);
    const uint64_t ring_slot_bytes =
        static_cast<uint64_t>(c->n_dsa_layers) * 2ULL * 256ULL * 4ULL;
    if (has_ring) {
      ring_snaps.resize(static_cast<size_t>(k_req) * ring_slot_bytes);
      const uint64_t layer_floats =
          static_cast<uint64_t>(c->max_hot_kv_tokens) * 256ULL;
      for (uint32_t t = 0; t < k_req; ++t) {
        const uint64_t slot_pos =
            (static_cast<uint64_t>(token_pos_start) + t) % c->max_hot_kv_tokens;
        for (uint32_t m = 0; m < c->n_dsa_layers; ++m) {
          uint8_t* dst = ring_snaps.data() +
                         (static_cast<size_t>(t) * c->n_dsa_layers + m) * 2ULL *
                             256ULL * 4ULL;
          const uint8_t* src_k =
              reinterpret_cast<const uint8_t*>(c->dsa_hot_kv_host) +
              (static_cast<uint64_t>(m) * 2ULL) * layer_floats * 4ULL +
              slot_pos * 256ULL * 4ULL;
          std::memcpy(dst, src_k, 256ULL * 4ULL);
          std::memcpy(dst + 256ULL * 4ULL, src_k + layer_floats * 4ULL,
                      256ULL * 4ULL);
        }
      }
    }

    nc16_decode_perf_stats_t perf_save = c->perf;
    const uint64_t sub0 = c->perf.gpu_submits;
    const uint64_t wait0 = c->perf.gpu_waits;
    const uint64_t zc0 = c->perf.zero_copy_slab_reads;
    const uint64_t bc0 = c->perf.bounce_slab_reads;

    uint32_t ke = 0;
    int32_t any_full = 0;
    for (uint32_t t = 0; t < k_req; ++t) {
      int32_t out_id = -1;
      int32_t used_full = 0;
      int32_t surv_cnt = 0;
      c->h1c_cur_tok = t;
      if (nc16_decode_step_token(ctx, c->vk_input_tokens[t],
                                 token_pos_start + static_cast<int32_t>(t),
                                 abliterate, mode, cs_margin, &out_id,
                                 &used_full, &surv_cnt, nullptr, nullptr, 0) != 0) {
        c->vk_seq_defer_kv = false;
        c->H1cWindowAbort();
        return -1;
      }
      if (c->h1c_window && t < c->h1c_tok_cache_tok.size()) {
        c->h1c_tok_cache_tok[t] = c->global_cache_tok;
      }
      ke = t + 1u;
      any_full |= used_full;
      if (mode != NC16_DECODE_NO_LOGITS) {
        if (out_argmax_ids) out_argmax_ids[t] = out_id;
        if (out_argmax_logits) {
          float lg = 0.0f;
          if (used_full) {
            const float* lgv = c->WsF32(c->ws.logits);
            const uint32_t V =
                c->pen_ready ? c->pen_vocab : c->output_weight.n_out;
            float best = lgv[0];
            for (uint32_t i = 1; i < V; ++i) {
              if (lgv[i] > best) best = lgv[i];
            }
            lg = best;
          } else if (c->pen_ready) {
            lg = c->WsF32(c->ws.pen_out_logit)[0];
          }
          out_argmax_logits[t] = lg;
        }
      }
      if (has_gdp) {
        std::memcpy(gdp_snaps.data() + static_cast<size_t>(ke) * gdp_bytes,
                    c->gdp_state_host, gdp_bytes);
      }
      // Prefix-acceptance early exit: once a draft mismatches, later drafts
      // can never be accepted, so stop evaluating (batched path keeps going).
      if (early_exit && logits_mode && (t + 1u) < k_req &&
          out_id != c->vk_input_tokens[t + 1u]) {
        break;
      }
    }

    // Restore perf counters inflated by the inner step_token calls, keeping
    // honest GPU submit/wait and slab-read deltas.
    const uint64_t ds = c->perf.gpu_submits - sub0;
    const uint64_t dw = c->perf.gpu_waits - wait0;
    const uint64_t dzc = c->perf.zero_copy_slab_reads - zc0;
    const uint64_t dbc = c->perf.bounce_slab_reads - bc0;
    c->perf = perf_save;
    c->perf.gpu_submits += ds;
    c->perf.gpu_waits += dw;
    c->perf.zero_copy_slab_reads += dzc;
    c->perf.bounce_slab_reads += dbc;
    c->perf.verify_k_calls += 1;
    c->perf.verify_k_tokens_eval += ke;
    c->perf.total_us += (NowUs() - t_start);

    c->vk_seq_active = true;
    c->vk_seq_k = ke;
    c->vk_seq_has_gdp = has_gdp;
    c->vk_seq_gdp_snaps = std::move(gdp_snaps);
    c->vk_seq_ring_snaps = std::move(ring_snaps);
    c->vk_last_k_init = k_req;
    c->vk_last_k_executed = ke;
    if (out_k_executed) *out_k_executed = ke;
    if (out_used_full_logits) *out_used_full_logits = any_full;
    return 0;
  }
  if (!c->vk_ws_buf || !c->vk_ws_host || c->vk_max_k == 0) {
    SetDecodeError("nc16_decode_verify_k called without vk_ws_buf initialized");
    return -1;
  }
  const uint32_t k_init = std::min<uint32_t>(k_tokens, c->vk_max_k);
  const uint64_t t_start = NowUs();
  c->WaitAsyncRlsReplay();
  c->DrainAllPrefetches();
  c->global_cache_tok++;
  c->vk_pending_dsa_kv.clear();
  c->dsa_kv_rollback.BeginStep();
  std::memset(c->vk_cum_cold, 0, sizeof(c->vk_cum_cold));
  std::memset(c->vk_cum_cold_f64, 0, sizeof(c->vk_cum_cold_f64));
  std::fill(c->vk_rls_layer_valid.begin(), c->vk_rls_layer_valid.end(), 0u);
  for (uint32_t t = 0; t < k_init; ++t) c->vk_input_tokens[t] = token_ids[t];
  if (path_probs != nullptr) {
    c->vk_has_path_probs = true;
    for (uint32_t t = 0; t < k_init; ++t) c->vk_path_probs[t] = path_probs[t];
  } else {
    c->vk_has_path_probs = false;
  }
  c->dflash_taps_count = 0;
  if (out_used_full_logits) *out_used_full_logits = 0;

  // 0. Snapshot FP32 GDP state (30.19 MiB -> 0.15 ms) for exact 0.0-ULP rollback!
  if (c->gdp_state_host && c->gdp_state_bytes > 0) {
    if (c->gdp_spec_ring &&
        c->gdp_spec_ring->StateBytes() == c->gdp_state_bytes) {
      if (c->gdp_spec_ring->BeginSpecStep(c->gdp_state_host,
                                          c->gdp_state_bytes) != 0) {
        SetDecodeError("gdp_spec_ring BeginSpecStep failed");
        return -1;
      }
    } else {
      std::memcpy(c->gdp_state_backup.data(), c->gdp_state_host,
                  c->gdp_state_bytes);
    }
  }

  // 1. O_DIRECT embedding lookups for token_ids[0..k_init-1] -> vk.streams[t]
  {
    const uint64_t t0 = NowUs();
    for (uint32_t t = 0; t < k_init; ++t) {
      const int32_t tid = token_ids[t];
      if (tid < 0 || static_cast<uint32_t>(tid) >= c->embed_rows) {
        SetDecodeError("verify_k token_id out of range");
        return -1;
      }
      int rc = c->uring->ReadEmbeddingRow(
          c->embed_offset, static_cast<uint64_t>(tid), c->embed_row_stride,
          static_cast<uint64_t>(c->embed_cols) * 2ULL,
          c->embed_bf16_scratch.data());
      if (rc != 0) {
        SetDecodeError("verify_k ReadEmbeddingRow failed rc=" +
                       std::to_string(rc));
        return -1;
      }
      float* st0 =
          c->VkF32(c->vk.streams) + static_cast<size_t>(t) * 3u * c->dim;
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
    }
    c->perf.embed_us += (NowUs() - t0);
  }

  // 2. Leading non-MoE blocks (0..4) + first MoE block Step A
  uint32_t k_cur = k_init;
  uint32_t cur_idx = 0;
  bool used_pen = false;
  uint64_t pending_sig = 0;
  if (c->BisectActive()) {
    // NC16_VK_BISECT: fully synchronous per-block execution with residual
    // dumps after every block (chain tail disabled inside
    // VkRunMoeBodyAndChainTail). Same dispatches as the pipelined path, only
    // the sync granularity differs, so numerics are unchanged.
    while (cur_idx < c->blocks.size()) {
      const auto& bb = c->blocks[cur_idx];
      char tag[64];
      if (bb.ltype == NC16_BLOCK_MLP || bb.ltype == NC16_BLOCK_LINEAR_ATTN) {
        if (nc16_hal_batch_begin(c->hal) != 0) {
          SetDecodeError(nc16_hal_last_error());
          return -1;
        }
        if (c->VkRecordNonMoeBlock(k_cur, bb, abliterate) != 0) return -1;
        if (c->SubmitAsync(&pending_sig) != 0) return -1;
        if (c->WaitSignal(pending_sig) != 0) return -1;
        pending_sig = 0;
        std::snprintf(tag, sizeof(tag), "batch_b%u", cur_idx);
        c->BisectDumpSlices(tag, /*from_vk=*/true);
        cur_idx++;
        continue;
      }
      if (nc16_hal_batch_begin(c->hal) != 0) {
        SetDecodeError(nc16_hal_last_error());
        return -1;
      }
      if (c->VkRecordMoeStepA(k_cur, bb) != 0) return -1;
      if (c->SubmitAsync(&pending_sig) != 0) return -1;
      if (c->WaitSignal(pending_sig) != 0) return -1;
      pending_sig = 0;
      std::snprintf(tag, sizeof(tag), "batch_stepA_b%u", cur_idx);
      c->BisectDumpSlices(tag, /*from_vk=*/true);
      uint32_t next_idx = cur_idx + 1u;
      if (c->VkRunMoeBodyAndChainTail(cur_idx, &k_cur, token_pos_start,
                                      abliterate, mode, cs_margin, match_len,
                                      &next_idx, &used_pen, &pending_sig) != 0) {
        return -1;
      }
      if (c->WaitSignal(pending_sig) != 0) return -1;
      pending_sig = 0;
      std::snprintf(tag, sizeof(tag), "batch_b%u", cur_idx);
      c->BisectDumpSlices(tag, /*from_vk=*/true);
      cur_idx++;
    }
    if (nc16_hal_batch_begin(c->hal) != 0) {
      SetDecodeError(nc16_hal_last_error());
      return -1;
    }
    if (c->VkRecordFinalReadoutAndLmHead(k_cur, mode, cs_margin, &used_pen) !=
        0)
      return -1;
    if (c->SubmitAsync(&pending_sig) != 0) return -1;
    if (c->WaitSignal(pending_sig) != 0) return -1;
    pending_sig = 0;
    c->BisectDumpSlices("batch_final", /*from_vk=*/true);
  } else {
    if (nc16_hal_batch_begin(c->hal) != 0) {
      SetDecodeError(nc16_hal_last_error());
      return -1;
    }
    while (cur_idx < c->blocks.size() &&
           (c->blocks[cur_idx].ltype == NC16_BLOCK_MLP ||
            c->blocks[cur_idx].ltype == NC16_BLOCK_LINEAR_ATTN)) {
      if (c->VkRecordNonMoeBlock(k_cur, c->blocks[cur_idx], abliterate) != 0)
        return -1;
      cur_idx++;
    }

    if (cur_idx < c->blocks.size()) {
      if (c->VkRecordMoeStepA(k_cur, c->blocks[cur_idx]) != 0) return -1;
    } else {
      if (c->VkRecordFinalReadoutAndLmHead(k_cur, mode, cs_margin, &used_pen) !=
          0)
        return -1;
    }
    if (c->SubmitAsync(&pending_sig) != 0) return -1;

    // 3. Pipelined loop over all 28 Shortcut-MoE blocks
    while (cur_idx < c->blocks.size()) {
      if (c->WaitSignal(pending_sig) != 0) return -1;
      c->FlushDeferredFreeSlots();
      uint32_t next_idx = cur_idx + 1u;
      if (c->VkRunMoeBodyAndChainTail(cur_idx, &k_cur, token_pos_start,
                                      abliterate, mode, cs_margin, match_len,
                                      &next_idx, &used_pen, &pending_sig) != 0) {
        return -1;
      }
      cur_idx = next_idx;
    }
  }

  // 4. Final wait for trailing blocks + batched lm_head
  const uint64_t t_lmh0 = NowUs();
  if (c->WaitSignal(pending_sig) != 0) return -1;
  c->FlushDeferredFreeSlots();

  c->vk_last_k_init = k_init;
  c->vk_last_k_executed = k_cur;
  if (out_k_executed) *out_k_executed = k_cur;

  // Capture final readout tap (target_layer_id = 39) if DFlash2 taps enabled!
  if (c->dflash_taps_enabled &&
      c->dflash_tap_buf.size() >=
          static_cast<size_t>(k_cur) * nc16::kDraftMinmaxDFlashTaps * c->dim) {
    const float* final_xn = c->VkF32(c->vk.x_norm);
    for (uint32_t t = 0; t < k_cur; ++t) {
      std::memcpy(
          c->dflash_tap_buf.data() +
              (static_cast<size_t>(t) * nc16::kDraftMinmaxDFlashTaps + 4u) *
                  c->dim,
          final_xn + static_cast<size_t>(t) * c->dim,
          static_cast<size_t>(c->dim) * sizeof(float));
    }
    c->dflash_taps_count = k_cur;
  }

  if (mode != NC16_DECODE_NO_LOGITS) {
    if (used_pen) {
      const int32_t* oids = c->VkI32(c->vk.lmh_out_id);
      const float* olgs = c->VkF32(c->vk.lmh_out_logit);
      const int32_t* ovs = c->VkI32(c->vk.lmh_overflow);
      const int32_t* cnts = c->VkI32(c->vk.lmh_surv_cnt);
      for (uint32_t t = 0; t < k_cur; ++t) {
        if (out_argmax_ids) out_argmax_ids[t] = oids[t];
        if (out_argmax_logits) out_argmax_logits[t] = olgs[t];
        if (ovs[t] == 0) {
          c->perf.penumbra_lmh_hits++;
          c->perf.cs_lmh_hits++;
          c->perf.cs_total_survivors +=
              static_cast<uint64_t>(cnts[t] > 0 ? cnts[t] : 0);
        } else {
          c->perf.penumbra_lmh_fallbacks++;
          c->perf.cs_lmh_fallbacks++;
        }
      }
    } else {
      // Compute full logits via Penumbra if output_weight excluded from dense_buf
      const uint32_t V = c->pen_ready ? c->pen_vocab : c->output_weight.n_out;
      if (c->output_weight.s1_len == 0 && c->pen_ready) {
        for (uint32_t t = 0; t < k_cur; ++t) {
          if (c->ComputePenumbraFullLogits(
                  c->vk_ws_buf, c->vk.x_norm.off + t * c->dim * 4ULL,
                  c->dim * 4ULL, c->vk_ws_buf,
                  c->vk.lmh_ub.off +
                      static_cast<uint64_t>(t) * V * 4ULL) != 0)
            return -1;
        }
      }
      if (out_used_full_logits) *out_used_full_logits = 1;
      for (uint32_t t = 0; t < k_cur; ++t) {
        const float* lg = c->VkF32(c->vk.lmh_ub) + static_cast<size_t>(t) * V;
        int32_t best_id = 0;
        float best_val = lg[0];
        for (uint32_t i = 1; i < V; ++i) {
          if (lg[i] > best_val) {
            best_val = lg[i];
            best_id = static_cast<int32_t>(i);
          }
        }
        if (out_argmax_ids) out_argmax_ids[t] = best_id;
        if (out_argmax_logits) out_argmax_logits[t] = best_val;
      }
    }
  }

  c->perf.lmh_us += (NowUs() - t_lmh0);
  c->perf.verify_k_calls++;
  c->perf.verify_k_tokens_eval += k_cur;
  c->perf.total_us += (NowUs() - t_start);
  return 0;
}

int nc16_decode_verify_commit(void* ctx, uint32_t n_accepted_inputs,
                              int32_t token_pos_start) {
  (void)token_pos_start;
  if (!ctx) return -1;
  auto* c = static_cast<DecodeContext*>(ctx);
  // Sequential verify-K commit: state already advanced by all executed steps;
  // restore the accepted prefix from the per-step FP32 GDP snapshot, flush
  // only accepted DSA KV to the pager, and undo rejected tail ring slots.
  if (c->vk_seq_active) {
    const uint32_t k_exec = c->vk_seq_k;
    c->vk_seq_active = false;
    c->vk_seq_defer_kv = false;
    if (n_accepted_inputs == 0 || n_accepted_inputs > k_exec) {
      SetDecodeError("nc16_decode_verify_commit: invalid n_accepted_inputs");
      return -1;
    }
    const bool seq_rolling_state =
        (c->gdp_state_host != nullptr && c->gdp_state_bytes > 0) ||
        (c->dsa_hot_kv_host != nullptr && c->n_dsa_layers > 0);
    if (n_accepted_inputs < k_exec && !c->vk_seq_has_gdp &&
        c->vk_seq_ring_snaps.empty() && seq_rolling_state) {
      // Early-exit seq windows always commit n == ke; a smaller n without
      // snapshots would silently keep the over-advanced state.
      SetDecodeError(
          "nc16_decode_verify_commit: seq rollback requested without "
          "snapshots (early-exit window must commit n == ke)");
      return -1;
    }
    // 1. Flush ONLY accepted DSA KV positions to the pager (deferred during
    //    the seq window so rejected tails never touch pager/canopy state).
    if (!c->vk_pending_dsa_kv.empty() && c->kv_pager && c->dsa_hot_kv_host) {
      uint8_t fp8[512];
      const uint64_t layer_floats =
          static_cast<uint64_t>(c->max_hot_kv_tokens) * 256ULL;
      for (const auto& p : c->vk_pending_dsa_kv) {
        if (p.tok_idx >= n_accepted_inputs) continue;
        const float* k_ptr =
            c->dsa_hot_kv_host +
            (static_cast<uint64_t>(p.dsa_idx) * 2ULL) * layer_floats +
            static_cast<uint64_t>(p.slot_pos) * 256ULL;
        const float* v_ptr =
            c->dsa_hot_kv_host +
            (static_cast<uint64_t>(p.dsa_idx) * 2ULL + 1ULL) * layer_floats +
            static_cast<uint64_t>(p.slot_pos) * 256ULL;
        PackFp8E4M3Kv(k_ptr, v_ptr, fp8);
        c->kv_pager->AppendTokenKv(static_cast<uint32_t>(p.dsa_idx),
                                   static_cast<uint32_t>(p.token_pos), fp8);
      }
    }
    c->vk_pending_dsa_kv.clear();
    // 2. Restore rejected tail DSA hot-ring slots from the pre-window snapshot
    //    (wrap-safe: a tail step may have evicted an older position's slot).
    if (n_accepted_inputs < k_exec && !c->vk_seq_ring_snaps.empty() &&
        c->dsa_hot_kv_host) {
      const uint64_t layer_floats =
          static_cast<uint64_t>(c->max_hot_kv_tokens) * 256ULL;
      const uint64_t ring_slot_bytes =
          static_cast<uint64_t>(c->n_dsa_layers) * 2ULL * 256ULL * 4ULL;
      for (uint32_t t = n_accepted_inputs; t < k_exec; ++t) {
        const uint64_t slot_pos =
            (static_cast<uint64_t>(c->vk_seq_pos0) + t) % c->max_hot_kv_tokens;
        for (uint32_t m = 0; m < c->n_dsa_layers; ++m) {
          const uint8_t* src = c->vk_seq_ring_snaps.data() +
                               (static_cast<size_t>(t) * c->n_dsa_layers + m) *
                                   2ULL * 256ULL * 4ULL;
          uint8_t* dst_k =
              reinterpret_cast<uint8_t*>(c->dsa_hot_kv_host) +
              (static_cast<uint64_t>(m) * 2ULL) * layer_floats * 4ULL +
              slot_pos * 256ULL * 4ULL;
          std::memcpy(dst_k, src, 256ULL * 4ULL);
          std::memcpy(dst_k + layer_floats * 4ULL, src + 256ULL * 4ULL,
                      256ULL * 4ULL);
        }
      }
      (void)ring_slot_bytes;
      c->perf.verify_k_dsa_rollbacks++;
    }
    c->vk_seq_ring_snaps.clear();
    // 3. Exact FP32 GDP state restore for the accepted prefix.
    if (n_accepted_inputs < k_exec && c->vk_seq_has_gdp &&
        c->gdp_state_host && c->gdp_state_bytes > 0 &&
        c->vk_seq_gdp_snaps.size() >=
            static_cast<size_t>(n_accepted_inputs + 1u) * c->gdp_state_bytes) {
      std::memcpy(c->gdp_state_host,
                  c->vk_seq_gdp_snaps.data() +
                      static_cast<size_t>(n_accepted_inputs) * c->gdp_state_bytes,
                  c->gdp_state_bytes);
      c->perf.verify_k_gdp_rollbacks++;
    }
    c->vk_seq_gdp_snaps.clear();
    c->vk_seq_k = 0;
    c->vk_seq_has_gdp = false;
    // H1c window commit: evict rejected tails' first-loaded experts, then
    // replay accepted tokens causally (only accepted tokens update
    // residency/RLS). No-op when the window never opened (NC16_H1C=0).
    c->H1cCommitWindow(n_accepted_inputs, k_exec);
    c->perf.tokens_stepped += n_accepted_inputs;
    c->perf.verify_k_tokens_accepted += n_accepted_inputs;
    c->vk_last_k_init = 0;
    c->vk_last_k_executed = 0;
    return 0;
  }
  // Defensive: a stale window must never leak into the batched commit path.
  c->H1cWindowAbort();
  const uint32_t k_exec = c->vk_last_k_executed;
  if (k_exec == 0 || n_accepted_inputs == 0 || n_accepted_inputs > k_exec) {
    SetDecodeError("nc16_decode_verify_commit: invalid n_accepted_inputs");
    return -1;
  }

  // 1. Flush ONLY accepted DSA KV positions (0..n_accepted_inputs-1) to kv_pager!
  if (!c->vk_pending_dsa_kv.empty() && c->kv_pager && c->dsa_hot_kv_host) {
    uint8_t fp8[512];
    const uint64_t layer_floats =
        static_cast<uint64_t>(c->max_hot_kv_tokens) * 256ULL;
    for (const auto& p : c->vk_pending_dsa_kv) {
      if (p.tok_idx >= n_accepted_inputs) continue;
      const float* k_ptr =
          c->dsa_hot_kv_host +
          (static_cast<uint64_t>(p.dsa_idx) * 2ULL) * layer_floats +
          static_cast<uint64_t>(p.slot_pos) * 256ULL;
      const float* v_ptr =
          c->dsa_hot_kv_host +
          (static_cast<uint64_t>(p.dsa_idx) * 2ULL + 1ULL) * layer_floats +
          static_cast<uint64_t>(p.slot_pos) * 256ULL;
      PackFp8E4M3Kv(k_ptr, v_ptr, fp8);
      c->kv_pager->AppendTokenKv(static_cast<uint32_t>(p.dsa_idx),
                                 static_cast<uint32_t>(p.token_pos), fp8);
    }
  }
  c->vk_pending_dsa_kv.clear();

  // 1b. Exact 0.0-ULP 8-layer DSA hot-KV rollback (restores rejected ring slots
  //     in reverse write order so circular wrap-around never corrupts hot KV!).
  if (c->dsa_hot_kv_host && c->dsa_kv_rollback.SavedCount() > 0) {
    const uint32_t restored = c->dsa_kv_rollback.CommitOrRollback(
        n_accepted_inputs, c->dsa_hot_kv_host, c->max_hot_kv_tokens);
    if (restored > 0) {
      c->perf.verify_k_dsa_rollbacks++;
    }
  }

  // 2. Exact 0.0-ULP GDP state rollback (0.0 ms NO-OP when all k_init accepted
  //    with zero mid-layer truncation!). Must compare against vk_last_k_init
  //    because early GDP layers (blocks 0..4) ran at k_init before any
  //    Stage-2 MidLayerTruncate shrank k_cur!
  if (c->gdp_spec_ring && c->gdp_spec_ring->AnchorValid() &&
      c->gdp_spec_ring->StateBytes() == c->gdp_state_bytes) {
    if (n_accepted_inputs < c->vk_last_k_init) {
      c->perf.verify_k_gdp_rollbacks++;
    }
    auto gpu_replay = [](void* user, uint32_t n_acc) -> int {
      return static_cast<DecodeContext*>(user)->VkDispatchGpuReplaySteps(n_acc);
    };
    if (c->gdp_spec_ring->CommitOrRollback(c->gdp_state_host,
                                           c->gdp_state_bytes,
                                           n_accepted_inputs, c->vk_last_k_init,
                                           nullptr, gpu_replay, c) != 0) {
      return -1;
    }
  } else if (n_accepted_inputs < c->vk_last_k_init) {
    c->perf.verify_k_gdp_rollbacks++;
    if (c->VkReplayGdpRollback(n_accepted_inputs) != 0) return -1;
  }

  // 3. Cleanly observe RLS ONLY for accepted tokens!
  for (uint32_t t = 0; t < n_accepted_inputs; ++t) {
    for (uint32_t m = 0; m < c->n_moe_layers; ++m) {
      if (!c->vk_rls_layer_valid[m]) continue;
      const float* hl =
          c->vk_rls_h_lat_cache.data() +
          (static_cast<size_t>(m) * c->vk_max_k + t) * c->expert_latent_dim;
      const int32_t* t10 =
          c->vk_rls_top10_cache.data() +
          (static_cast<size_t>(m) * c->vk_max_k + t) * c->topk;
      c->rls->ObserveLayer(m, hl, t10, c->topk);
      // Feed live H-OPT M00..M05 routing prior strictly for accepted tokens!
      if (c->omni_suffix && m < nc16::kHoptPrefetchLayers) {
        c->omni_suffix->ObserveLayerRouting(c->vk_input_tokens[t], m, t10,
                                            c->topk);
      }
    }
    c->rls->EndToken();
  }

  c->perf.tokens_stepped += n_accepted_inputs;
  c->perf.verify_k_tokens_accepted += n_accepted_inputs;
  c->vk_last_k_init = 0;
  c->vk_last_k_executed = 0;
  return 0;
}

int nc16_decode_attach_gdp_spec_ring(void* ctx, void* gdp_spec_ring) {
  if (!ctx) return -1;
  static_cast<DecodeContext*>(ctx)->gdp_spec_ring =
      static_cast<nc16::GdpSpecRing*>(gdp_spec_ring);
  return 0;
}

int nc16_decode_attach_omni_suffix(void* ctx, void* omni_suffix) {
  if (!ctx) return -1;
  static_cast<DecodeContext*>(ctx)->omni_suffix =
      static_cast<nc16::OmniSuffixEngine*>(omni_suffix);
  return 0;
}

int nc16_decode_enable_dflash_taps(void* ctx, int enable) {
  if (!ctx) return -1;
  auto* c = static_cast<DecodeContext*>(ctx);
  c->dflash_taps_enabled = (enable != 0);
  c->dflash_taps_count = 0;
  if (c->dflash_taps_enabled) {
    const uint32_t cap_k = std::max<uint32_t>(1u, c->vk_max_k);
    c->dflash_tap_buf.assign(
        static_cast<size_t>(cap_k) * nc16::kDraftMinmaxDFlashTaps * c->dim,
        0.0f);
  } else {
    c->dflash_tap_buf.clear();
    c->dflash_tap_buf.shrink_to_fit();
  }
  return 0;
}

uint32_t nc16_decode_read_dflash_taps(void* ctx, float* out_taps,
                                      uint32_t max_tokens) {
  if (!ctx || !out_taps || max_tokens == 0) return 0;
  auto* c = static_cast<DecodeContext*>(ctx);
  if (!c->dflash_taps_enabled || c->dflash_taps_count == 0) return 0;
  const uint32_t n = std::min<uint32_t>(c->dflash_taps_count, max_tokens);
  std::memcpy(
      out_taps, c->dflash_tap_buf.data(),
      static_cast<size_t>(n) * nc16::kDraftMinmaxDFlashTaps * c->dim *
          sizeof(float));
  return n;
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

namespace {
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
}  // namespace

// v6 dense codec probe context (tests only): a minimal DecodeContext that owns
// nothing but the caller's dense buffer plus one scratch workspace, so the
// production DispatchDenseLinearEx can be exercised without the full 72L init.
// `lut_offsets` holds NC16_DECODE_MAX_TABLES dense-pool byte offsets.
void* nc16_decode_v6_probe_ctx(void* hal, void* dense_buf,
                               const uint64_t* lut_offsets, uint32_t n_luts,
                               const nc16_decode_kernels_t* kernels) {
  if (!hal || !dense_buf || !lut_offsets || !kernels) return nullptr;
  if (n_luts > NC16_DECODE_MAX_TABLES) return nullptr;
  DecodeContext* c = new DecodeContext();
  c->hal = hal;
  c->dense_buf = dense_buf;
  c->kernels = *kernels;
  for (uint32_t i = 0; i < n_luts; ++i) {
    c->lut_offs[i] = lut_offsets[i];
    c->lut_valid[i] = 1u;
  }
  const uint64_t ws_bytes =
      nc16_align_up(kV6ProbeYOff + kV6ProbeYCap, 4096ULL);
  void* ws_host = nullptr;
  c->ws_buf = nc16_hal_alloc_buffer(hal, ws_bytes, 4096ULL, &ws_host);
  if (!c->ws_buf || !ws_host) {
    delete c;
    return nullptr;
  }
  c->ws_host = static_cast<uint8_t*>(ws_host);
  std::memset(c->ws_host, 0, ws_bytes);
  c->ws.k1_ks_partial = nc16_buf_slice_t{0ULL, kV6ProbePartialLen};
  // Mode >= 2 of the k-split combine reads+writes streams[3][n_out] f32, so
  // this slice must be 3 strips like the production workspace, not one.
  c->ws.streams = nc16_buf_slice_t{kV6ProbePartialLen, kV6ProbeStreamsLen};
  c->ws.upd = nc16_buf_slice_t{kV6ProbePartialLen + kV6ProbeStreamsLen,
                               kV6ProbeUpdLen};
  // The k-split combine binds param_f32 for its write/return-logit slots even
  // when they are unused, so the probe ctx needs a valid (zeroed) buffer there.
  void* pf_host = nullptr;
  const uint64_t pf_bytes = 64ULL * 1024ULL;
  c->param_f32_buf = nc16_hal_alloc_buffer(hal, pf_bytes, 4096ULL, &pf_host);
  if (!c->param_f32_buf || !pf_host) {
    nc16_hal_free_buffer(hal, c->ws_buf);
    delete c;
    return nullptr;
  }
  c->param_f32_host = static_cast<uint8_t*>(pf_host);
  std::memset(c->param_f32_host, 0, pf_bytes);
  // Deterministic in-bounds fallback for the combine's wl/rl slots when the
  // caller passes empty slices (mode >= 2 reads 3 floats from each).
  c->kvalues_mxfp4 = nc16_buf_slice_t{0ULL, 64ULL};

  return c;
}

void nc16_decode_v6_probe_ctx_destroy(void* ctx) {
  if (!ctx) return;
  DecodeContext* c = static_cast<DecodeContext*>(ctx);
  if (c->ws_buf) nc16_hal_free_buffer(c->hal, c->ws_buf);
  if (c->param_f32_buf) nc16_hal_free_buffer(c->hal, c->param_f32_buf);
  delete c;
}

// v6 dense codec probe: runs ONE dense-linear dispatch through the real
// DispatchDenseLinearEx for the caller-supplied v6 descriptor (SHK2_4W codec 5
// or DWZ-48 codec 10) and copies the result back to host. Used by
// tests/test_v6_gpu_dense.py to prove the in-file v6 decode path bit-exactly
// against a CPU reference. Offsets in `d` are relative to the ctx dense buffer.
// `combine_mode` is forwarded to the DWZ-48 branch's k-split combine: use 0
// (raw sum written to y) for GEMV parity checks; production decode uses 2.
// y is staged inside the probe workspace (the combine binds y to ws_buf) and
// copied back to y_host after the batch completes.
int nc16_decode_v6_dense_probe(void* ctx, const nc16_dense_lin_desc_t* d,
                               const float* x_host, uint32_t n_tokens,
                               float* y_host, uint32_t y_elems,
                               int32_t combine_mode) {
  if (!ctx || !d || !x_host || !y_host) return -1;
  DecodeContext* c = static_cast<DecodeContext*>(ctx);
  const uint64_t x_bytes =
      static_cast<uint64_t>(n_tokens) * d->k_in * sizeof(float);
  const uint64_t y_bytes =
      static_cast<uint64_t>(n_tokens) * d->n_out * sizeof(float);
  if (y_bytes > static_cast<uint64_t>(y_elems) * sizeof(float)) {
    SetDecodeError("v6 probe: y_host too small");
    return -1;
  }
  if (y_bytes > kV6ProbeYCap) {
    SetDecodeError("v6 probe: y exceeds probe workspace capacity");
    return -1;
  }
  void* hp = nullptr;
  void* xb = nc16_hal_alloc_buffer(c->hal, x_bytes, 4096ULL, &hp);
  if (!xb || !hp) {
    SetDecodeError("v6 probe: x alloc failed");
    return -1;
  }
  std::memcpy(hp, x_host, x_bytes);
  std::memset(c->ws_host + kV6ProbeYOff, 0, y_bytes);
  if (nc16_hal_batch_begin(c->hal) != 0) {
    SetDecodeError(nc16_hal_last_error());
    nc16_hal_free_buffer(c->hal, xb);
    return -1;
  }
  const int rc = c->DispatchDenseLinearEx(*d, xb, 0ULL, x_bytes, c->ws_buf,
                                          kV6ProbeYOff, y_bytes, n_tokens,
                                          /*add_flag=*/0,
                                          /*barrier_after=*/1,
                                          /*wl=*/nullptr, /*rl=*/nullptr,
                                          combine_mode);
  if (rc != 0) {
    // Abandon the recording so the next probe call can start a fresh batch.
    nc16_hal_batch_submit_and_wait(c->hal);
    nc16_hal_free_buffer(c->hal, xb);
    return rc;
  }
  if (nc16_hal_batch_submit_and_wait(c->hal) != 0) {
    SetDecodeError(nc16_hal_last_error());
    nc16_hal_free_buffer(c->hal, xb);
    return -1;
  }
  std::memcpy(y_host, c->ws_host + kV6ProbeYOff, y_bytes);
  nc16_hal_free_buffer(c->hal, xb);
  return 0;
}

namespace {
// v6 MoE probe workspace geometry. Slice sizes mirror the production
// workspace (engine/model_engine.py _alloc_workspace) so the production
// dispatch functions see the same bounds they see in a real decode context.
constexpr uint64_t kV6MoeProbeSlots = kV6MoeMaxSubset;
}  // namespace

// v6 HUF_PAIR MoE probe context (tests only): minimal DecodeContext over the
// caller's slab pool + dense LUT buffer + one scratch workspace, so the
// production DispatchMoeExpertsW1/W2 v6 branches can be exercised without the
// full 72-layer init. Probe item id == probe slot index; eids[i] is the
// global expert id staged into top_ids for slot i.
void* nc16_decode_v6_moe_probe_ctx(void* hal, void* slab_pool_buf,
                                   uint64_t slab_pool_bytes,
                                   uint64_t slot_stride, void* dense_buf,
                                   const uint64_t* lut_offsets, uint32_t n_luts,
                                   const nc16_decode_kernels_t* kernels,
                                   const int32_t* eids, uint32_t n_probe_slots,
                                   uint32_t n_experts) {
  if (!hal || !slab_pool_buf || !dense_buf || !lut_offsets || !kernels ||
      !eids || n_probe_slots == 0 || n_probe_slots > kV6MoeMaxSubset ||
      n_experts == 0 || n_luts > NC16_DECODE_MAX_TABLES ||
      slot_stride < NC16_PAGE_ALIGN ||
      slab_pool_bytes < (uint64_t)n_probe_slots * slot_stride) {
    return nullptr;
  }
  for (uint32_t i = 0; i < n_probe_slots; ++i) {
    if (eids[i] < 0 || (uint32_t)eids[i] >= n_experts) return nullptr;
  }
  DecodeContext* c = new DecodeContext();
  c->hal = hal;
  c->archive_version = NC16_VERSION_V6;
  c->slab_pool_buf = slab_pool_buf;
  c->slab_pool_bytes = slab_pool_bytes;
  c->slab_pool_host =
      static_cast<uint8_t*>(nc16_hal_buffer_host_ptr(slab_pool_buf));
  c->dense_buf = dense_buf;
  c->dense_buf_bytes = nc16_hal_buffer_size(dense_buf);
  c->dense_host = static_cast<uint8_t*>(nc16_hal_buffer_host_ptr(dense_buf));
  c->kernels = *kernels;
  c->n_experts = n_experts;
  c->topk = kV6MoeMaxSubset;  // slot_k < topk for every probe slot
  c->expert_latent_dim = 768;
  if (!c->slab_pool_host || !c->dense_host) {
    delete c;
    return nullptr;
  }
  for (uint32_t i = 0; i < n_luts; ++i) {
    c->lut_offs[i] = lut_offsets[i];
    c->lut_valid[i] = 1u;
  }
  for (uint32_t i = 0; i < n_probe_slots; ++i) {
    c->slot_byte_off.push_back((uint64_t)i * slot_stride);
    nc16_expert_toc_entry_t e;
    e.file_offset = 0;
    e.slab_bytes = static_cast<uint32_t>(slot_stride);  // probe: slot == slab span
    e.moe_idx = 0;
    e.expert_idx = static_cast<uint16_t>(eids[i]);
    c->expert_toc.push_back(e);
  }
  c->slab_num_slots = n_probe_slots;

  // scratch workspace with production-sized slices
  uint64_t off = 0;
  auto next = [&off](uint64_t n) {
    const uint64_t o = off;
    off = nc16_align_up(off + n, 256ULL);
    return o;
  };
  const uint64_t o_h_lat = next(768ULL * 4ULL);
  const uint64_t o_h_act = next(kV6MoeProbeSlots * kV6MoeHActBytesPerSlot);
  const uint64_t o_top_w = next(kV6MoeProbeSlots * 4ULL);
  const uint64_t o_sc_desc = next(320ULL * 64ULL);
  const uint64_t o_w1_sc = next(kV6MoeProbeSlots * kV6MoeW1ScalesBytes);
  const uint64_t o_w2_sc = next(kV6MoeProbeSlots * kV6MoeW2ScalesBytes);
  const uint64_t o_slot_out =
      next(kV6MoeProbeSlots * kV6MoeMaxKSplit * kV6MoeSlotOutBytesPerSlot);
  const uint64_t o_routed_sum = next(768ULL * 4ULL);
  const uint64_t o_top_ids = next(kV6MoeProbeSlots * 4ULL);
  const uint64_t o_top_w6 = next(kV6MoeProbeSlots * 4ULL);
  const uint64_t o_desc = next((uint64_t)n_experts * 32ULL);
  const uint64_t o_desc_w2 = next((uint64_t)n_experts * 32ULL);
  const uint64_t o_xpose = next(kV6MoeProbeSlots * kV6MoeW2ScalesBytes);
  const uint64_t o_alive = next(kV6MoeProbeSlots * kV6MoeAliveStrideBytes);
  const uint64_t ws_bytes = nc16_align_up(off, NC16_PAGE_ALIGN);
  void* ws_host = nullptr;
  c->ws_buf = nc16_hal_alloc_buffer(hal, ws_bytes, NC16_PAGE_ALIGN, &ws_host);
  if (!c->ws_buf || !ws_host) {
    delete c;
    return nullptr;
  }
  c->ws_host = static_cast<uint8_t*>(ws_host);
  std::memset(c->ws_host, 0, ws_bytes);
  c->ws.h_lat = nc16_buf_slice_t{o_h_lat, 768ULL * 4ULL};
  c->ws.h_act = nc16_buf_slice_t{o_h_act, kV6MoeProbeSlots * kV6MoeHActBytesPerSlot};
  c->ws.top_w = nc16_buf_slice_t{o_top_w, kV6MoeProbeSlots * 4ULL};
  c->ws.v5_sc_desc = nc16_buf_slice_t{o_sc_desc, 320ULL * 64ULL};
  c->ws.v5_w1_scales = nc16_buf_slice_t{o_w1_sc, kV6MoeProbeSlots * kV6MoeW1ScalesBytes};
  c->ws.v5_w2_scales = nc16_buf_slice_t{o_w2_sc, kV6MoeProbeSlots * kV6MoeW2ScalesBytes};
  c->ws.slot_out = nc16_buf_slice_t{o_slot_out,
      kV6MoeProbeSlots * kV6MoeMaxKSplit * kV6MoeSlotOutBytesPerSlot};
  c->ws.routed_sum = nc16_buf_slice_t{o_routed_sum, 768ULL * 4ULL};
  c->ws.v6_top_ids = nc16_buf_slice_t{o_top_ids, kV6MoeProbeSlots * 4ULL};
  c->ws.v6_top_w = nc16_buf_slice_t{o_top_w6, kV6MoeProbeSlots * 4ULL};
  c->ws.v6_huf_desc = nc16_buf_slice_t{o_desc, (uint64_t)n_experts * 32ULL};
  c->ws.v6_huf_desc_w2 =
      nc16_buf_slice_t{o_desc_w2, (uint64_t)n_experts * 32ULL};
  c->ws.v6_w2_xpose = nc16_buf_slice_t{o_xpose, kV6MoeProbeSlots * kV6MoeW2ScalesBytes};
  c->ws.v6_alive_idx = nc16_buf_slice_t{o_alive, kV6MoeProbeSlots * kV6MoeAliveStrideBytes};
  return c;
}

void nc16_decode_v6_moe_probe_ctx_destroy(void* ctx) {
  if (!ctx) return;
  DecodeContext* c = static_cast<DecodeContext*>(ctx);
  if (c->ws_buf) nc16_hal_free_buffer(c->hal, c->ws_buf);
  delete c;
}

// v6 HUF_PAIR MoE probe: runs ONE token through the production
// DispatchMoeExpertsW1/W2 entries for probe slots [0, count) plus the
// deterministic combine kernel, then copies h_act (w1 output) and routed_sum
// (combined w2 output) back to the caller.
int nc16_decode_v6_moe_probe(void* ctx, uint32_t count,
                             const float* top_w_host, const float* lat_host,
                             float* h_host, float* out_host) {
  if (!ctx || !top_w_host || !lat_host || !h_host || !out_host) return -1;
  DecodeContext* c = static_cast<DecodeContext*>(ctx);
  if (count == 0 || count > c->slab_num_slots || count > kV6MoeMaxSubset) {
    SetDecodeError("v6 moe probe bad count");
    return -1;
  }
  SlotDispatchInfo subset[kV6MoeMaxSubset];
  for (uint32_t i = 0; i < count; ++i) {
    const uint64_t s_base = c->SlotBaseOff(static_cast<int32_t>(i));
    nc16_expert_slab_hdr_t sh;
    std::memcpy(&sh, c->slab_pool_host + s_base, sizeof(sh));
    if (sh.magic != NC16_SLAB_MAGIC) {
      SetDecodeError("v6 moe probe slab magic mismatch");
      return -1;
    }
    subset[i] = SlotDispatchInfo{static_cast<int32_t>(i), static_cast<int32_t>(i),
                                 static_cast<int32_t>(i), sh};
    c->WsF32(c->ws.top_w)[i] = top_w_host[i];
  }
  std::memcpy(c->ws_host + c->ws.h_lat.off, lat_host, 768ULL * 4ULL);
  c->cur_moe_is_v6 = false;
  c->v6_next_slot = 0;
  c->v6_last_count = 0;
  if (nc16_hal_batch_begin(c->hal) != 0) {
    SetDecodeError(nc16_hal_last_error());
    return -1;
  }
  if (c->DispatchMoeExpertsW1(subset, count, /*barrier_after_last=*/1,
                              /*scales_already_decoded=*/false) != 0)
    return -1;
  if (c->DispatchMoeExpertsW2(subset, count, /*barrier_after_last=*/1,
                              /*scales_already_decoded=*/false) != 0)
    return -1;
  const uint64_t n_comb = c->cur_moe_combine_slots;
  if (!c->cur_moe_is_v6 || n_comb == 0 || !c->kernels.tans_mxfp4_w2_combine) {
    SetDecodeError("v6 moe probe combine state invalid");
    return -1;
  }
  const uint64_t c_sc[1] = {n_comb};
  void* const c_bufs[2] = {c->ws_buf, c->ws_buf};
  const uint64_t c_offs[2] = {c->ws.slot_out.off, c->ws.routed_sum.off};
  const uint64_t c_lens[2] = {n_comb * 768ULL * 4ULL, c->ws.routed_sum.len};
  if (c->Dispatch(c->kernels.tans_mxfp4_w2_combine, 3, 1, 1, c_sc, 1, c_bufs,
                  c_offs, c_lens, 2, /*barrier_after=*/1) != 0)
    return -1;
  if (nc16_hal_batch_submit_and_wait(c->hal) != 0) {
    SetDecodeError(nc16_hal_last_error());
    return -1;
  }
  std::memcpy(h_host, c->ws_host + c->ws.h_act.off,
              (uint64_t)count * kV6MoeHActBytesPerSlot);
  std::memcpy(out_host, c->ws_host + c->ws.routed_sum.off, 768ULL * 4ULL);
  return 0;
}

int nc16_decode_v6_moe_probe_dump(void* ctx, int region, uint64_t off,
                                  uint64_t len, void* out) {
  if (!ctx || !out) return -1;
  auto* c = static_cast<DecodeContext*>(ctx);
  const nc16_buf_slice_t* s = nullptr;
  switch (region) {
    case 0: s = &c->ws.v5_w1_scales; break;
    case 1: s = &c->ws.v5_w2_scales; break;
    case 2: s = &c->ws.h_act; break;
    case 3: s = &c->ws.v5_sc_desc; break;
    case 4: s = &c->ws.v6_huf_desc; break;
    case 5: s = &c->ws.slot_out; break;
    case 6: s = &c->ws.routed_sum; break;
    case 7: s = &c->ws.v6_huf_desc_w2; break;
    case 8: s = &c->ws.v6_w2_xpose; break;
    default: return -1;
  }
  if (off > s->len || len > s->len - off) return -1;
  std::memcpy(out, c->ws_host + s->off + off, len);
  return 0;
}

uint64_t nc16_decode_tap_capture_bytes(void) {
  // [5][3072] f32 x_norm slots + [8] i32 meta + [28][16] i32 router mirror,
  // each 256-byte aligned (matches the ComputeK1AuxLayout tail reservation).
  uint64_t cur = 0;
  auto alloc = [&](uint64_t len) {
    cur = nc16_align_up(cur + len, 256ULL);
  };
  alloc(5ULL * 3072ULL * sizeof(float));
  alloc(8ULL * sizeof(int32_t));
  alloc(28ULL * 16ULL * sizeof(int32_t));
  return cur;
}

int nc16_decode_read_taps(void* ctx, float* out_xnorm, int32_t* out_router,
                          int32_t* out_meta) {
  if (!ctx || !out_xnorm || !out_router || !out_meta) return -1;
  auto* c = static_cast<DecodeContext*>(ctx);
  if (!c->tap_capture_enabled || !c->k1_aux_host ||
      c->gpu_tap_xnorm_off == 0) {
    SetDecodeError("nc16_decode_read_taps: tap capture not enabled");
    return -1;
  }
  // x_norm slots: straight from the host-mapped capture area (GPU wrote them
  // via nc16_tap_copy dispatches chained into the token's command buffer; the
  // caller must call after the token step's GPU work has completed).
  std::memcpy(out_xnorm, c->k1_aux_host + c->gpu_tap_xnorm_off,
              5ULL * 3072ULL * sizeof(float));
  // router IDs: warm 1-CB tokens logged GPU-side at gpu_route_log_off; the
  // normal pipelined path mirrored host-side into tap_router_host. meta[4]
  // records which path the last token took (1 = chained 1-CB).
  const int32_t* meta =
      reinterpret_cast<const int32_t*>(c->k1_aux_host + c->gpu_tap_meta_off);
  if (meta[4] == 1) {
    const int32_t* rlog = reinterpret_cast<const int32_t*>(
        c->k1_aux_host + c->gpu_route_log_off);
    std::memcpy(out_router, rlog, 28ULL * 16ULL * sizeof(int32_t));
  } else {
    std::memcpy(out_router, c->tap_router_host,
                28ULL * 16ULL * sizeof(int32_t));
  }
  // meta: token_id, token_pos, valid mask, topk, path flag. meta[2] is the
  // host-tracked bitmask of tap slots captured by this token's recording
  // (bit 4 = slot-4 final readout), restored from the cached-CB record on
  // reusable 1-CB replay tokens.
  out_meta[0] = meta[0];
  out_meta[1] = meta[1];
  out_meta[2] = static_cast<int32_t>(c->tap_valid_mask);
  out_meta[3] = meta[3];
  out_meta[4] = meta[4];
  out_meta[5] = meta[5];
  out_meta[6] = meta[6];
  out_meta[7] = meta[7];
  return 0;
}

int nc16_decode_read_taps_h(void* ctx, float* out_h_lat) {
  if (!ctx || !out_h_lat) return -1;
  auto* c = static_cast<DecodeContext*>(ctx);
  if (!c->tap_capture_enabled) {
    SetDecodeError("nc16_decode_read_taps_h: tap capture not enabled");
    return -1;
  }
  // Normal-path MoE latent mirror: the exact bf16-rounded h_lat[768] per MoE
  // layer that the router consumed and PredictLayer received this token.
  // Warm 1-CB tokens log latents GPU-side instead (meta[4] == 1) and are not
  // mirrored here, so callers must check meta[4] == 0 before trusting a row.
  std::memcpy(out_h_lat, c->tap_h_lat_host, sizeof(c->tap_h_lat_host));
  return 0;
}

// Boot order_table preloader + prefill-histogram warm seeding entry point
// (#1060 follow-up). Sequentially loads the given expert item ids into free
// slab-pool slots (logical admission via the cache + synchronous O_DIRECT
// read straight into the slot + GPU descriptor publish). Fills EXISTING pool
// slots only: zero extra RAM above the already-allocated pool. Stops cleanly
// when the free list is exhausted. Returns 0 on success (out_loaded = number
// of items now resident), -1 on error.
int nc16_decode_preload_experts(void* ctx, const int32_t* item_ids,
                                uint32_t n_ids, uint32_t* out_loaded) {
  if (!ctx || (!item_ids && n_ids > 0)) return -1;
  auto* c = static_cast<DecodeContext*>(ctx);
  if (c->h1c_window) {
    SetDecodeError("nc16_decode_preload_experts: inside a verify window");
    return -1;
  }
  uint32_t loaded = 0;
  for (uint32_t i = 0; i < n_ids; ++i) {
    const int32_t iid = item_ids[i];
    if (iid < 0 || static_cast<size_t>(iid) >= c->item_to_slot.size()) continue;
    // Already physically resident: ensure logical admission only (not counted
    // as a physical load; out_loaded counts actual slot reads only).
    if (c->item_to_slot[static_cast<size_t>(iid)] >= 0) {
      c->evicted_scratch.clear();
      (void)c->cache->Access(iid, &c->evicted_scratch);
      c->ReleaseEvictedItems(c->evicted_scratch);
      continue;
    }
    // Logical admission first (may evict residents to make byte room).
    c->evicted_scratch.clear();
    (void)c->cache->Access(iid, &c->evicted_scratch);
    c->ReleaseEvictedItems(c->evicted_scratch);
    if (c->item_to_slot[static_cast<size_t>(iid)] >= 0) {
      continue;
    }
    const int32_t ss = c->AllocFreeSlot(c->ItemClass(iid));
    if (ss < 0) break;  // free list exhausted: keep what we loaded
    c->item_to_slot[static_cast<size_t>(iid)] = ss;
    const auto& ed = c->expert_toc[static_cast<size_t>(iid)];
    // Synchronous sequential O_DIRECT read straight into the slot.
    nc16::SlabReadRequest req;
    req.file_offset = ed.file_offset;
    req.length = ed.slab_bytes;
    if (c->slab_direct_io_safe) {
      req.dst = static_cast<void*>(c->slab_pool_host + c->SlotBaseOff(ss));
    } else {
      if (c->fallback_bounce.NumSlots() < 1u ||
          c->fallback_bounce.SlotBytes() < ed.slab_bytes) {
        if (!c->fallback_bounce.Allocate(
                1u, std::max<uint64_t>(ed.slab_bytes, c->slab_slot_bytes))) {
          c->item_to_slot[static_cast<size_t>(iid)] = -1;
          SetDecodeError("nc16_decode_preload_experts: bounce pool OOM");
          return -1;
        }
      }
      req.dst = c->fallback_bounce.SlotPtr(0);
    }
    const uint64_t tag = c->next_io_tag++;
    req.user_tag = tag;
    req.is_prefetch = false;
    c->uring_reqs_scratch.clear();
    c->uring_reqs_scratch.push_back(req);
    c->uring_comps_scratch.clear();
    if (c->uring->SubmitAsync(c->uring_reqs_scratch, &c->uring_comps_scratch) != 0) {
      c->item_to_slot[static_cast<size_t>(iid)] = -1;
      c->ReturnFreeSlot(ss);
      SetDecodeError("nc16_decode_preload_experts: submit failed");
      return -1;
    }
    const uint64_t tags[1] = {tag};
    c->uring_comps_scratch.clear();
    if (c->uring->WaitForTags(tags, 1, &c->uring_comps_scratch) != 0) {
      c->item_to_slot[static_cast<size_t>(iid)] = -1;
      c->ReturnFreeSlot(ss);
      SetDecodeError("nc16_decode_preload_experts: wait failed");
      return -1;
    }
    for (const auto& comp : c->uring_comps_scratch) {
      if (comp.user_tag == tag && comp.res < 0) {
        c->item_to_slot[static_cast<size_t>(iid)] = -1;
        c->ReturnFreeSlot(ss);
        SetDecodeError("nc16_decode_preload_experts: read failed res=" +
                       std::to_string(comp.res));
        return -1;
      }
    }
    uint8_t* dst_slot = c->slab_pool_host + c->SlotBaseOff(ss);
    if (!c->slab_direct_io_safe) {
      std::memcpy(dst_slot, c->fallback_bounce.SlotPtr(0), ed.slab_bytes);
    }
    nc16_expert_slab_hdr_t sh;
    std::memcpy(&sh, dst_slot, sizeof(sh));
    if (sh.magic != NC16_SLAB_MAGIC) {
      c->item_to_slot[static_cast<size_t>(iid)] = -1;
      c->ReturnFreeSlot(ss);
      SetDecodeError("nc16_decode_preload_experts: corrupt slab magic");
      return -1;
    }
    c->slot_hdrs[static_cast<size_t>(ss)] = sh;
    c->SyncGpuSlotEntry(iid, ss, &sh);
    loaded++;
  }
  if (out_loaded) *out_loaded = loaded;
  return 0;
}

// Reads (and optionally resets) the host-side router activation histogram
// accumulated under NC16_WARM_SEED. out_counts receives min(max_counts,
// n_moe_layers*n_experts) u32 counts; returns that count, or -1 when the
// histogram is disabled.
int nc16_decode_read_router_hist(void* ctx, uint32_t* out_counts,
                                 uint32_t max_counts, uint64_t* out_tokens,
                                 int reset) {
  if (!ctx || !out_counts) return -1;
  auto* c = static_cast<DecodeContext*>(ctx);
  if (!c->warm_seed_hist_enabled) return -1;
  const uint32_t n = static_cast<uint32_t>(c->warm_seed_counts.size());
  const uint32_t m = std::min(n, max_counts);
  if (m > 0) {
    std::memcpy(out_counts, c->warm_seed_counts.data(),
                static_cast<size_t>(m) * sizeof(uint32_t));
  }
  if (out_tokens) *out_tokens = c->warm_seed_tokens;
  if (reset) {
    std::fill(c->warm_seed_counts.begin(), c->warm_seed_counts.end(), 0u);
    c->warm_seed_tokens = 0;
  }
  return static_cast<int>(m);
}

// Abandons a stale H1c verify window (python exception paths between
// verify_k and verify_commit). No-op when no window is active.
int nc16_decode_verify_abort(void* ctx) {
  if (!ctx) return -1;
  auto* c = static_cast<DecodeContext*>(ctx);
  c->H1cWindowAbort();
  return 0;
}

}  // extern "C"
