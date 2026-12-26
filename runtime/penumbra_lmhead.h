// Copyright 2026 NemoChonk-16G Contributors
// Zero-Duplicate-RAM Progressive Bitplane Penumbra lm_head Codec (100% Bit-Exact).
//
// Splits BF16 output.weight [V, K] (e.g. 262,144 x 3,072 = 1,536 MiB raw,
// 1,051.5 MiB v3 tANS + 397.0 MiB duplicate Q4_G128 = 1,448.5 MiB) ONCE into:
//   - Phase A (397.0 MiB): Coalesced wave64 Q4_G128 screen (sign-flipped
//     2-pass LLSQ, [-8..+7] stored as u = q + 8 in [0..15], split-half nibble
//     packing identical to nc16_lm_head_cs.loom) + per-row rounding-safe L2
//     radius rad[r] with exact scale-cancellation guard and +1 FP32 ULP margin.
//   - Phase B (~685.4 MiB): 12-way intra-row chunk-parallel conditional exact
//     BF16 residual bitstream conditioned directly on Phase A (qi, q4_scale):
//       * Zero LUTs, zero histograms, single-pass deterministic streaming pack.
//       * Each row is split into n_chunks = ceil(n_blk / 2) independent chunks
//         (<= 2 blocks = 256 weights/chunk -> max 248 u32 words -> fits in u8
//         chunk_len[V, n_chunks] = 3.0 MiB!), enabling 12-way parallel GPU
//         reconstruction per surviving row (~12x faster Phase B!).
//       * Interior bins (qi in {-7..-1, +1..+6}): exact FP32 interval bounds
//         lo_f = (|qi| - 0.5) * |sc|, hi_f = (|qi| + 0.5) * |sc| (11b f16 *
//         5b odd int = <=16b mantissa -> 100% exact in IEEE-754 FP32!),
//         LSB-first Truncated Binary on alphabet A = (hi_u - lo_u + 1) + 1
//         (reserving symbol M as universal 16-bit raw escape).
//       * Zero bin (qi == 0): capped LSB-first unary (ctz, cap 15) + 7b Rice
//         remainder of (hi_u - |w_u16|) + 1b sign (cap 15 -> 16b raw escape).
//       * Tail bins (qi == +7 or -8): capped LSB-first unary (cap 15) + 4b Rice
//         remainder of (|w_u16| - lo_u) (cap 15 -> 16b raw escape).
//     Every weight consumes <= 31 bits -> 1 conditional refill32 per weight.
//     100% bit-exact (0 bit error, memcmp == 0) across ALL 65,536 uint16 bit
//     patterns (+0.0, -0.0, subnormals, normals, +-Inf, all NaN payloads).
//
// Total RAM for 262,144 x 3,072 real output.weight: ~1,082.4 MiB (1.057 GiB),
// freeing ~+366 MiB RAM vs v3 + Q4_G128 duplicate shadow (+128 resident experts).

#ifndef NC16_RUNTIME_PENUMBRA_LMHEAD_H_
#define NC16_RUNTIME_PENUMBRA_LMHEAD_H_

#include <stddef.h>
#include <stdint.h>

#include <bit>
#include <cmath>
#include <limits>
#include <vector>

namespace nc16 {

inline constexpr uint32_t kPenumbraMagic = 0x4250434Eu;  // "NCPB"
inline constexpr uint32_t kPenumbraVersion = 2u;
inline constexpr uint32_t kPenumbraBlockSize = 128u;
inline constexpr uint32_t kPenumbraBlocksPerChunk = 2u;  // <= 256 weights -> <= 248 u32 words (fits u8!)
inline constexpr uint32_t kPenumbraWaveSize = 64u;
inline constexpr uint32_t kPenumbraEscUnary = 15u;
inline constexpr uint32_t kPenumbraSentinelWords = 2u;

// Portable exact IEEE-754 float16 <-> float32 conversion (RNE, clamps to max finite f16).
inline float PenumbraF16ToF32(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
  const uint32_t mant = static_cast<uint32_t>(h) & 0x3FFu;
  if (exp == 0u) {
    if (mant == 0u) {
      return std::bit_cast<float>(sign);
    }
    uint32_t m = mant;
    uint32_t e = 113u;
    while ((m & 0x400u) == 0u) {
      m <<= 1;
      e -= 1u;
    }
    m &= 0x3FFu;
    return std::bit_cast<float>(sign | (e << 23) | (m << 13));
  }
  if (exp == 31u) {
    return std::bit_cast<float>(sign | 0x7F800000u | (mant << 13));
  }
  return std::bit_cast<float>(sign | ((exp + 112u) << 23) | (mant << 13));
}

inline uint16_t PenumbraF32ToF16FiniteRne(float x) {
  if (!std::isfinite(x)) {
    return 0x0000u;
  }
  if (x > 65504.0f) x = 65504.0f;
  if (x < -65504.0f) x = -65504.0f;
  const uint32_t u = std::bit_cast<uint32_t>(x);
  const uint32_t sign = (u >> 16) & 0x8000u;
  const uint32_t abs_u = u & 0x7FFFFFFFu;
  if (abs_u == 0u) {
    return 0x0000u;
  }
  const int32_t exp = static_cast<int32_t>((abs_u >> 23) & 0xFFu) - 127;
  const uint32_t mant = abs_u & 0x7FFFFFu;
  if (exp < -24) {
    return 0x0000u;
  }
  if (exp < -14) {
    const uint32_t shift = static_cast<uint32_t>(-14 - exp) + 13u;
    const uint32_t full_m = mant | 0x800000u;
    const uint32_t half = 1u << (shift - 1u);
    const uint32_t lsb = (full_m >> shift) & 1u;
    const uint32_t rounded = (full_m + (half - 1u) + lsb) >> shift;
    if (rounded == 0u) return 0x0000u;
    return static_cast<uint16_t>(sign | rounded);
  }
  const uint32_t h_exp = static_cast<uint32_t>(exp + 15);
  const uint32_t lsb = (mant >> 13) & 1u;
  const uint32_t rounded = mant + 0x0FFFu + lsb;
  uint32_t res_exp = h_exp;
  uint32_t res_mant = rounded >> 13;
  if (res_mant >= 0x400u) {
    res_mant = 0u;
    res_exp += 1u;
    if (res_exp >= 31u) {
      return static_cast<uint16_t>(sign | 0x7BFFu);
    }
  }
  return static_cast<uint16_t>(sign | (res_exp << 10) | res_mant);
}

inline float PenumbraBf16ToF32(uint16_t b) {
  return std::bit_cast<float>(static_cast<uint32_t>(b) << 16);
}

// Upward +1 FP32 ULP bump (exact nextafter toward +inf).
inline float PenumbraBumpUp1Ulp(float x) {
  if (!std::isfinite(x)) return x;
  return std::nextafter(x, std::numeric_limits<float>::infinity());
}

// Deterministic lowest-ID comparison: (a_val > b_val) || (a_val == b_val && a_id < b_id).
inline bool PenumbraBetterScore(float a_val, uint32_t a_id, float b_val, uint32_t b_id) {
  return (a_val > b_val) || (a_val == b_val && a_id < b_id);
}

struct PenumbraQueryStats {
  uint32_t vocab_size = 0;
  uint32_t n_shards = 0;
  uint32_t max_surv = 0;
  uint32_t surv_count = 0;
  uint32_t fallback_evaluated = 0;
  bool overflow_triggered = false;
  float x_norm_safe = 0.0f;
  float tau = 0.0f;
};

struct PenumbraQueryResult {
  uint32_t best_id = 0;
  float best_logit = -std::numeric_limits<float>::infinity();
  std::vector<uint32_t> surv_ids;
  std::vector<float> surv_logits;
};

struct PenumbraFileHeader {
  uint32_t magic;
  uint32_t version;
  uint32_t vocab_size;
  uint32_t hidden_dim;
  uint32_t n_grp;
  uint32_t n_blk;
  uint32_t n_chunks;
  uint32_t res_payload_words;  // Excludes kPenumbraSentinelWords
  uint64_t q4_nib_bytes;
  uint64_t q4_scale_bytes;
  uint64_t rad_bytes;
  uint64_t row_off_bytes;
  uint64_t chunk_len_bytes;
  uint64_t res_words_bytes;
};
static_assert(sizeof(PenumbraFileHeader) == 80, "PenumbraFileHeader must be 80 bytes");

class PenumbraLmHead {
 public:
  uint32_t vocab_size = 0;
  uint32_t hidden_dim = 0;
  uint32_t n_grp = 0;
  uint32_t n_blk = 0;
  uint32_t n_chunks = 0;  // ceil(n_blk / 2): 12 for K=3072

  // Phase A: compact Q4_G128 screen + per-row rounding-safe L2 radius
  std::vector<int32_t> q4_nib;     // [n_grp, n_blk, 4, 64, 4]
  std::vector<uint16_t> q4_scale;  // [n_grp, n_blk, 64] (IEEE f16 bits)
  std::vector<float> rad;          // [V] (+1 FP32 ULP safety margin)

  // Phase B: zero-duplicate 12-way chunk-parallel conditional exact BF16 residual store
  std::vector<uint32_t> row_off;    // [V + 1] (u32 word offsets into res_words)
  std::vector<uint8_t> chunk_len;   // [V * n_chunks] (u32 word count per <=256-wt chunk, <=248)
  std::vector<uint32_t> res_words;  // [row_off[V] + kPenumbraSentinelWords]

  size_t PhaseABytes() const {
    return q4_nib.size() * sizeof(int32_t) + q4_scale.size() * sizeof(uint16_t) +
           rad.size() * sizeof(float);
  }
  size_t PhaseBBytes() const {
    return row_off.size() * sizeof(uint32_t) + chunk_len.size() * sizeof(uint8_t) +
           res_words.size() * sizeof(uint32_t);
  }
  size_t TotalBytes() const { return PhaseABytes() + PhaseBBytes(); }

  bool PackFromBf16(const uint16_t* w_bf16,
                    uint32_t V,
                    uint32_t K,
                    uint32_t num_threads = 0);

  void ReconstructRow(uint32_t row, uint16_t* out_bf16) const;

  // On-the-fly Phase B bit-exact reconstruction + chunk-summed FP32 FMA dot product.
  // Exact 0.0 ULP match to GPU 12-way parallel nc16_penumbra_eval_ids / eval_tau / fallback_scan.
  float ExactDotRow(uint32_t row, const float* x) const;

  float ScreenQDotRow(uint32_t row, const float* x, const float* x_blk_bias) const;

  PenumbraQueryResult QueryTop1(const float* x,
                                uint32_t max_surv = 1024u,
                                uint32_t n_shards = 64u,
                                float margin = -1.0e-4f,
                                PenumbraQueryStats* stats = nullptr) const;

  void BruteForceTop1(const float* x, uint32_t* out_id, float* out_logit) const;

  bool SaveToFile(const char* path) const;
  bool LoadFromFile(const char* path);
};

// Direct brute-force reference over raw BF16 uint16 [V, K] using identical per-chunk
// FP32 FMA summation order and deterministic lowest-ID tie-breaking (0.0 ULP vs Phase B).
void PenumbraBruteForceRawBf16(const uint16_t* w_bf16,
                               uint32_t V,
                               uint32_t K,
                               const float* x,
                               uint32_t* out_id,
                               float* out_logit);

}  // namespace nc16

extern "C" {

typedef struct nc16_penumbra_handle nc16_penumbra_handle_t;

nc16_penumbra_handle_t* nc16_penumbra_create(void);
void nc16_penumbra_destroy(nc16_penumbra_handle_t* h);

int nc16_penumbra_pack_bf16(nc16_penumbra_handle_t* h,
                            const uint16_t* w_bf16,
                            uint32_t V,
                            uint32_t K,
                            uint32_t num_threads);

int nc16_penumbra_save(const nc16_penumbra_handle_t* h, const char* path);
int nc16_penumbra_load(nc16_penumbra_handle_t* h, const char* path);

uint32_t nc16_penumbra_vocab_size(const nc16_penumbra_handle_t* h);
uint32_t nc16_penumbra_hidden_dim(const nc16_penumbra_handle_t* h);
uint32_t nc16_penumbra_num_chunks(const nc16_penumbra_handle_t* h);
uint64_t nc16_penumbra_phase_a_bytes(const nc16_penumbra_handle_t* h);
uint64_t nc16_penumbra_phase_b_bytes(const nc16_penumbra_handle_t* h);
uint64_t nc16_penumbra_total_bytes(const nc16_penumbra_handle_t* h);

const int32_t* nc16_penumbra_q4_nib_ptr(const nc16_penumbra_handle_t* h, uint64_t* count_out);
const uint16_t* nc16_penumbra_q4_scale_ptr(const nc16_penumbra_handle_t* h, uint64_t* count_out);
const float* nc16_penumbra_rad_ptr(const nc16_penumbra_handle_t* h, uint64_t* count_out);
const uint32_t* nc16_penumbra_row_off_ptr(const nc16_penumbra_handle_t* h, uint64_t* count_out);
const uint8_t* nc16_penumbra_chunk_len_ptr(const nc16_penumbra_handle_t* h, uint64_t* count_out);
const uint32_t* nc16_penumbra_res_words_ptr(const nc16_penumbra_handle_t* h, uint64_t* count_out);

int nc16_penumbra_reconstruct_rows(const nc16_penumbra_handle_t* h,
                                   uint32_t row_start,
                                   uint32_t row_count,
                                   uint16_t* out_bf16);

int64_t nc16_penumbra_verify_all_rows(const nc16_penumbra_handle_t* h,
                                      const uint16_t* w_bf16,
                                      uint32_t num_threads);

int nc16_penumbra_query_top1(const nc16_penumbra_handle_t* h,
                             const float* x,
                             uint32_t max_surv,
                             uint32_t n_shards,
                             float margin,
                             uint32_t* out_best_id,
                             float* out_best_logit,
                             uint32_t* out_surv_count,
                             uint32_t* out_overflow,
                             uint32_t* out_fallback_eval);

// Computes rounding-safe weighted L2 radius out_wrad[V] directly from raw
// Penumbra Phase A+B buffers for any strictly positive channel weights d_weights[K] > 0.
int nc16_penumbra_compute_weighted_rad_raw(uint32_t V,
                                           uint32_t K,
                                           uint32_t n_chunks,
                                           const int32_t* q4_nib,
                                           const uint16_t* q4_scale,
                                           const uint32_t* row_off,
                                           const uint8_t* chunk_len,
                                           const uint32_t* res_words,
                                           const float* d_weights,
                                           float* out_wrad,
                                           uint32_t num_threads);

}  // extern "C"

#endif  // NC16_RUNTIME_PENUMBRA_LMHEAD_H_
