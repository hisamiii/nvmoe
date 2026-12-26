// Copyright 2026 NemoChonk-16G Contributors
// Zero-Duplicate-RAM Progressive Bitplane Penumbra lm_head Implementation.

#include "penumbra_lmhead.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <thread>

namespace nc16 {

namespace {

inline uint32_t FloorLog2U32(uint32_t v) {
  return 31u - static_cast<uint32_t>(__builtin_clz(v));
}

inline uint32_t CtzU32(uint32_t v) {
  return static_cast<uint32_t>(__builtin_ctz(v));
}

struct BitWriter {
  uint64_t bb = 0ull;
  uint32_t ba = 0u;
  std::vector<uint32_t>* out = nullptr;

  void Put(uint32_t val, uint32_t nb) {
    if (nb == 0u) return;
    const uint64_t mask = (nb >= 32u) ? 0xFFFFFFFFull : ((1ull << nb) - 1ull);
    bb |= (static_cast<uint64_t>(val) & mask) << ba;
    ba += nb;
    while (ba >= 32u) {
      out->push_back(static_cast<uint32_t>(bb & 0xFFFFFFFFull));
      bb >>= 32;
      ba -= 32u;
    }
  }

  void Flush() {
    if (ba > 0u) {
      out->push_back(static_cast<uint32_t>(bb & 0xFFFFFFFFull));
      bb = 0ull;
      ba = 0u;
    }
  }
};

struct BitReader {
  const uint32_t* words = nullptr;
  size_t pos = 0;
  uint64_t bb = 0ull;
  uint32_t ba = 0u;

  inline void Refill32() {
    if (ba < 32u) {
      const uint64_t w = static_cast<uint64_t>(words[pos]);
      bb |= (w << ba);
      ba += 32u;
      pos += 1u;
    }
  }

  inline uint32_t ReadBits(uint32_t nb) {
    const uint32_t mask = (1u << nb) - 1u;
    const uint32_t v = static_cast<uint32_t>(bb) & mask;
    bb >>= nb;
    ba -= nb;
    return v;
  }
};

inline uint32_t F32NonNegFloorBf16Mag(float v) {
  return (std::bit_cast<uint32_t>(v) >> 16) & 0x7FFFu;
}

inline uint32_t F32NonNegCeilBf16Mag(float v) {
  return ((std::bit_cast<uint32_t>(v) + 0xFFFFu) >> 16) & 0x7FFFu;
}

inline void EncodeTruncBin(BitWriter* bw, uint32_t sym, uint32_t A) {
  const uint32_t k = FloorLog2U32(A);
  const uint32_t u = (2u << k) - A;
  if (sym < u) {
    bw->Put(sym, k);
  } else {
    const uint32_t x = sym + u;
    const uint32_t v = x >> 1;
    const uint32_t b = x & 1u;
    bw->Put(v | (b << k), k + 1u);
  }
}

inline uint32_t DecodeTruncBin(BitReader* br, uint32_t A) {
  const uint32_t k = FloorLog2U32(A);
  const uint32_t u = (2u << k) - A;
  const uint32_t lo32 = static_cast<uint32_t>(br->bb);
  const uint32_t v = lo32 & ((1u << k) - 1u);
  if (v < u) {
    br->bb >>= k;
    br->ba -= k;
    return v;
  }
  const uint32_t b = (lo32 >> k) & 1u;
  const uint32_t nb = k + 1u;
  br->bb >>= nb;
  br->ba -= nb;
  return ((v << 1) | b) - u;
}

inline void EncodeWeightResidual(BitWriter* bw,
                                 uint16_t w_u16,
                                 int32_t qi,
                                 uint32_t sf_sign_bit,
                                 float sa) {
  const uint32_t w_mag = static_cast<uint32_t>(w_u16 & 0x7FFFu);
  const uint32_t w_sgn = static_cast<uint32_t>((w_u16 >> 15) & 1u);

  if (qi == 0) {
    const uint32_t hi_u = F32NonNegCeilBf16Mag(0.5f * sa);
    const int32_t d0 = static_cast<int32_t>(hi_u) - static_cast<int32_t>(w_mag);
    const uint32_t q0 = (d0 >= 0) ? (static_cast<uint32_t>(d0) >> 7) : kPenumbraEscUnary;
    if (d0 >= 0 && q0 < kPenumbraEscUnary) {
      bw->Put(1u << q0, q0 + 1u);
      const uint32_t rem7 = static_cast<uint32_t>(d0) & 127u;
      bw->Put(rem7 | (w_sgn << 7), 8u);
    } else {
      bw->Put(0u, kPenumbraEscUnary);
      bw->Put(static_cast<uint32_t>(w_u16), 16u);
    }
    return;
  }

  const uint32_t q_sgn = ((qi < 0) ? 1u : 0u) ^ sf_sign_bit;
  const uint32_t aq = static_cast<uint32_t>(qi < 0 ? -qi : qi);

  if (qi == 7 || qi == -8) {
    const uint32_t lo_u = F32NonNegFloorBf16Mag((static_cast<float>(aq) - 0.5f) * sa);
    const int32_t dt = static_cast<int32_t>(w_mag) - static_cast<int32_t>(lo_u);
    const uint32_t qt = (dt >= 0) ? (static_cast<uint32_t>(dt) >> 4) : kPenumbraEscUnary;
    if (w_sgn == q_sgn && dt >= 0 && qt < kPenumbraEscUnary) {
      bw->Put(1u << qt, qt + 1u);
      bw->Put(static_cast<uint32_t>(dt) & 15u, 4u);
    } else {
      bw->Put(0u, kPenumbraEscUnary);
      bw->Put(static_cast<uint32_t>(w_u16), 16u);
    }
    return;
  }

  const float aqf = static_cast<float>(aq);
  const uint32_t lo_u = F32NonNegFloorBf16Mag((aqf - 0.5f) * sa);
  const uint32_t hi_u = F32NonNegCeilBf16Mag((aqf + 0.5f) * sa);
  const uint32_t M = (hi_u - lo_u) + 1u;
  const uint32_t A = M + 1u;
  if (w_sgn == q_sgn && w_mag >= lo_u && w_mag <= hi_u) {
    EncodeTruncBin(bw, w_mag - lo_u, A);
  } else {
    EncodeTruncBin(bw, M, A);
    bw->Put(static_cast<uint32_t>(w_u16), 16u);
  }
}

inline uint16_t DecodeWeightResidual(BitReader* br,
                                     int32_t qi,
                                     uint32_t sf_sign_bit,
                                     float sa) {
  br->Refill32();
  if (qi == 0) {
    const uint32_t hi_u = F32NonNegCeilBf16Mag(0.5f * sa);
    const uint32_t lo32 = static_cast<uint32_t>(br->bb);
    const uint32_t q0 = CtzU32(lo32 | (1u << kPenumbraEscUnary));
    if (q0 < kPenumbraEscUnary) {
      br->bb >>= (q0 + 1u);
      br->ba -= (q0 + 1u);
      const uint32_t rem_sgn = br->ReadBits(8u);
      const uint32_t rem7 = rem_sgn & 127u;
      const uint32_t sgn = (rem_sgn >> 7) & 1u;
      const uint32_t d0 = (q0 << 7) | rem7;
      const uint32_t w_mag = (hi_u - d0) & 0x7FFFu;
      return static_cast<uint16_t>((sgn << 15) | w_mag);
    }
    br->bb >>= kPenumbraEscUnary;
    br->ba -= kPenumbraEscUnary;
    return static_cast<uint16_t>(br->ReadBits(16u));
  }

  const uint32_t q_sgn = ((qi < 0) ? 1u : 0u) ^ sf_sign_bit;
  const uint32_t aq = static_cast<uint32_t>(qi < 0 ? -qi : qi);

  if (qi == 7 || qi == -8) {
    const uint32_t lo_u = F32NonNegFloorBf16Mag((static_cast<float>(aq) - 0.5f) * sa);
    const uint32_t lo32 = static_cast<uint32_t>(br->bb);
    const uint32_t qt = CtzU32(lo32 | (1u << kPenumbraEscUnary));
    if (qt < kPenumbraEscUnary) {
      br->bb >>= (qt + 1u);
      br->ba -= (qt + 1u);
      const uint32_t rem4 = br->ReadBits(4u);
      const uint32_t w_mag = (lo_u + ((qt << 4) | rem4)) & 0x7FFFu;
      return static_cast<uint16_t>((q_sgn << 15) | w_mag);
    }
    br->bb >>= kPenumbraEscUnary;
    br->ba -= kPenumbraEscUnary;
    return static_cast<uint16_t>(br->ReadBits(16u));
  }

  const float aqf = static_cast<float>(aq);
  const uint32_t lo_u = F32NonNegFloorBf16Mag((aqf - 0.5f) * sa);
  const uint32_t hi_u = F32NonNegCeilBf16Mag((aqf + 0.5f) * sa);
  const uint32_t M = (hi_u - lo_u) + 1u;
  const uint32_t sym = DecodeTruncBin(br, M + 1u);
  if (sym < M) {
    const uint32_t w_mag = (lo_u + sym) & 0x7FFFu;
    return static_cast<uint16_t>((q_sgn << 15) | w_mag);
  }
  return static_cast<uint16_t>(br->ReadBits(16u));
}

void QuantizeBlockQ4G128(const uint16_t* w_u16,
                         uint16_t* out_scale_f16,
                         int32_t out_qi[128],
                         double* out_rsq,
                         double* out_wsq,
                         double* out_ssq,
                         bool* out_has_nonfinite) {
  float wf[128];
  float wmax = -std::numeric_limits<float>::infinity();
  float wmin = std::numeric_limits<float>::infinity();
  bool nonfinite = false;

  for (uint32_t j = 0; j < 128u; ++j) {
    float v = PenumbraBf16ToF32(w_u16[j]);
    if (!std::isfinite(v)) {
      nonfinite = true;
      v = 0.0f;
    }
    wf[j] = v;
    if (v > wmax) wmax = v;
    if (v < wmin) wmin = v;
  }
  if (nonfinite) {
    *out_has_nonfinite = true;
  }

  const bool flip = wmax > (-wmin);
  const float sgn = flip ? -1.0f : 1.0f;
  float ws[128];
  for (uint32_t j = 0; j < 128u; ++j) {
    ws[j] = flip ? -wf[j] : wf[j];
  }
  const float s_hi = (flip ? -wmin : wmax) / 7.0f;
  const float s_lo = (flip ? wmax : -wmin) / 8.0f;
  const float s0 = std::max(std::max(s_hi, s_lo), 1.0e-12f);

  static constexpr float kMults[3] = {0.72f, 0.86f, 1.00f};
  float best_err = std::numeric_limits<float>::infinity();
  uint16_t best_sh = 0x0000u;

  for (float mult : kMults) {
    float s = s0 * mult;
    for (int pass = 0; pass < 2; ++pass) {
      const float inv_s = 1.0f / std::max(s, 1.0e-12f);
      float qq = 0.0f;
      float wq = 0.0f;
      for (uint32_t j = 0; j < 128u; ++j) {
        float q = std::nearbyint(ws[j] * inv_s);
        if (q < -8.0f) q = -8.0f;
        if (q > 7.0f) q = 7.0f;
        qq += q * q;
        wq += ws[j] * q;
      }
      if (qq > 0.0f && wq > 0.0f) {
        s = wq / std::max(qq, 1.0e-12f);
      }
    }
    const uint16_t sh_c = PenumbraF32ToF16FiniteRne(s * sgn);
    const float sf_c = PenumbraF16ToF32(sh_c);
    const float sa_c = std::fabs(sf_c);
    const float inv_sa_c = 1.0f / std::max(sa_c, 1.0e-12f);
    float err_c = 0.0f;
    for (uint32_t j = 0; j < 128u; ++j) {
      float q = std::nearbyint(ws[j] * inv_sa_c);
      if (q < -8.0f) q = -8.0f;
      if (q > 7.0f) q = 7.0f;
      const float diff = wf[j] - q * sf_c;
      err_c += diff * diff;
    }
    if (err_c < best_err) {
      best_err = err_c;
      best_sh = sh_c;
    }
  }

  *out_scale_f16 = best_sh;
  const float sf = PenumbraF16ToF32(best_sh);
  const float sa = std::fabs(sf);
  const float inv_sa = 1.0f / std::max(sa, 1.0e-12f);

  double rsq = 0.0;
  double wsq = 0.0;
  for (uint32_t j = 0; j < 128u; ++j) {
    float q = std::nearbyint(ws[j] * inv_sa);
    if (q < -8.0f) q = -8.0f;
    if (q > 7.0f) q = 7.0f;
    const int32_t qi = static_cast<int32_t>(q);
    out_qi[j] = qi;
    const double dq = static_cast<double>(qi) * static_cast<double>(sf);
    const double w = static_cast<double>(wf[j]);
    const double diff = w - dq;
    rsq += diff * diff;
    wsq += w * w;
  }
  *out_rsq += rsq;
  *out_wsq += wsq;
  *out_ssq += static_cast<double>(sf) * static_cast<double>(sf);
}

}  // namespace

bool PenumbraLmHead::PackFromBf16(const uint16_t* w_bf16,
                                  uint32_t V,
                                  uint32_t K,
                                  uint32_t num_threads) {
  if (!w_bf16 || V == 0u || K == 0u || (K % kPenumbraBlockSize) != 0u) {
    return false;
  }

  vocab_size = V;
  hidden_dim = K;
  n_blk = K / kPenumbraBlockSize;
  n_chunks = (n_blk + kPenumbraBlocksPerChunk - 1u) / kPenumbraBlocksPerChunk;
  n_grp = (V + kPenumbraWaveSize - 1u) / kPenumbraWaveSize;

  const size_t q4_nib_count =
      static_cast<size_t>(n_grp) * n_blk * 4u * kPenumbraWaveSize * 4u;
  const size_t q4_scale_count = static_cast<size_t>(n_grp) * n_blk * kPenumbraWaveSize;
  q4_nib.assign(q4_nib_count, 0);
  q4_scale.assign(q4_scale_count, 0u);
  rad.assign(V, 0.0f);
  chunk_len.assign(static_cast<size_t>(V) * n_chunks, 0u);

  if (num_threads == 0u) {
    uint32_t hw = std::thread::hardware_concurrency();
    if (hw == 0u) hw = 4u;
    num_threads = std::min<uint32_t>(hw, 12u);
  }
  if (n_grp < num_threads) {
    num_threads = std::max<uint32_t>(1u, n_grp);
  }

  std::vector<std::vector<uint32_t>> grp_res(n_grp);
  std::vector<uint32_t> row_word_lens(V, 0u);

  auto worker = [&](uint32_t tid) {
    const uint32_t grp_begin = (n_grp * tid) / num_threads;
    const uint32_t grp_end = (n_grp * (tid + 1u)) / num_threads;

    std::vector<uint32_t> row_buf;
    row_buf.reserve(K / 2u + 64u);

    for (uint32_t g = grp_begin; g < grp_end; ++g) {
      std::vector<uint32_t>& gbuf = grp_res[g];
      gbuf.reserve(static_cast<size_t>(kPenumbraWaveSize) * (K / 4u));

      const uint32_t row_base = g * kPenumbraWaveSize;
      const uint32_t lane_lim = std::min<uint32_t>(kPenumbraWaveSize, V - row_base);

      for (uint32_t lane = 0u; lane < lane_lim; ++lane) {
        const uint32_t r = row_base + lane;
        const uint16_t* w_row = w_bf16 + static_cast<size_t>(r) * K;
        row_buf.clear();

        double rsq = 0.0;
        double wsq = 0.0;
        double ssq = 0.0;
        bool has_nonfinite = false;

        for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
          const size_t ch_start = row_buf.size();
          BitWriter bw;
          bw.out = &row_buf;

          const uint32_t b0 = ch * kPenumbraBlocksPerChunk;
          const uint32_t b1 = std::min<uint32_t>(n_blk, b0 + kPenumbraBlocksPerChunk);

          for (uint32_t b = b0; b < b1; ++b) {
            const uint16_t* wb = w_row + static_cast<size_t>(b) * kPenumbraBlockSize;
            uint16_t sh = 0u;
            int32_t qi[128];
            QuantizeBlockQ4G128(wb, &sh, qi, &rsq, &wsq, &ssq, &has_nonfinite);

            const size_t sc_idx =
                (static_cast<size_t>(g) * n_blk + b) * kPenumbraWaveSize + lane;
            q4_scale[sc_idx] = sh;

            for (uint32_t c = 0u; c < 4u; ++c) {
              uint8_t pk[16];
              const uint32_t c_off = c * 32u;
              for (uint32_t j = 0u; j < 16u; ++j) {
                const uint8_t lo = static_cast<uint8_t>(qi[c_off + j] + 8);
                const uint8_t hi = static_cast<uint8_t>(qi[c_off + 16u + j] + 8);
                pk[j] = static_cast<uint8_t>(lo | (hi << 4));
              }
              const size_t nib_idx =
                  (((static_cast<size_t>(g) * n_blk + b) * 4u + c) * kPenumbraWaveSize +
                   lane) *
                  4u;
              std::memcpy(&q4_nib[nib_idx], pk, 16u);
            }

            const float sf = PenumbraF16ToF32(sh);
            const uint32_t sf_sign_bit = (std::bit_cast<uint32_t>(sf) >> 31) & 1u;
            const float sa = std::fabs(sf);
            for (uint32_t j = 0u; j < 128u; ++j) {
              EncodeWeightResidual(&bw, wb[j], qi[j], sf_sign_bit, sa);
            }
          }

          bw.Flush();
          const size_t ch_words = row_buf.size() - ch_start;
          // Guaranteed <= 248 <= 255 for <= 256 weights at <= 31 bits/weight
          chunk_len[static_cast<size_t>(r) * n_chunks + ch] = static_cast<uint8_t>(ch_words);
        }

        row_word_lens[r] = static_cast<uint32_t>(row_buf.size());
        gbuf.insert(gbuf.end(), row_buf.begin(), row_buf.end());

        if (has_nonfinite) {
          rad[r] = std::numeric_limits<float>::infinity();
        } else {
          const double rad_d = 1.0005 * std::sqrt(rsq) + 0.0005 * std::sqrt(wsq) +
                               0.0025 * std::sqrt(ssq) + 1.0e-6;
          rad[r] = PenumbraBumpUp1Ulp(static_cast<float>(rad_d));
        }
      }
    }
  };

  if (num_threads <= 1u) {
    worker(0u);
  } else {
    std::vector<std::thread> threads;
    threads.reserve(num_threads);
    for (uint32_t t = 0u; t < num_threads; ++t) {
      threads.emplace_back(worker, t);
    }
    for (auto& th : threads) {
      th.join();
    }
  }

  row_off.resize(static_cast<size_t>(V) + 1u);
  uint64_t total_words = 0ull;
  for (uint32_t r = 0u; r < V; ++r) {
    if (total_words > 0xFFFFFFFFull - static_cast<uint64_t>(row_word_lens[r])) {
      return false;
    }
    row_off[r] = static_cast<uint32_t>(total_words);
    total_words += row_word_lens[r];
  }
  row_off[V] = static_cast<uint32_t>(total_words);

  res_words.resize(static_cast<size_t>(total_words) + kPenumbraSentinelWords, 0u);
  size_t write_pos = 0u;
  for (uint32_t g = 0u; g < n_grp; ++g) {
    const auto& gbuf = grp_res[g];
    if (!gbuf.empty()) {
      std::memcpy(res_words.data() + write_pos, gbuf.data(),
                  gbuf.size() * sizeof(uint32_t));
      write_pos += gbuf.size();
    }
    std::vector<uint32_t>().swap(grp_res[g]);
  }
  return true;
}

void PenumbraLmHead::ReconstructRow(uint32_t row, uint16_t* out_bf16) const {
  const uint32_t g = row / kPenumbraWaveSize;
  const uint32_t lane = row % kPenumbraWaveSize;

  size_t ch_pos = static_cast<size_t>(row_off[row]);
  const uint8_t* clens = chunk_len.data() + static_cast<size_t>(row) * n_chunks;

  uint32_t col = 0u;
  for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
    BitReader br;
    br.words = res_words.data();
    br.pos = ch_pos;

    const uint32_t b0 = ch * kPenumbraBlocksPerChunk;
    const uint32_t b1 = std::min<uint32_t>(n_blk, b0 + kPenumbraBlocksPerChunk);
    for (uint32_t b = b0; b < b1; ++b) {
      const size_t sc_idx = (static_cast<size_t>(g) * n_blk + b) * kPenumbraWaveSize + lane;
      const float sf = PenumbraF16ToF32(q4_scale[sc_idx]);
      const uint32_t sf_sign_bit = (std::bit_cast<uint32_t>(sf) >> 31) & 1u;
      const float sa = std::fabs(sf);

      for (uint32_t c = 0u; c < 4u; ++c) {
        const size_t nib_idx =
            (((static_cast<size_t>(g) * n_blk + b) * 4u + c) * kPenumbraWaveSize + lane) *
            4u;
        uint8_t pk[16];
        std::memcpy(pk, &q4_nib[nib_idx], 16u);

        for (uint32_t j = 0u; j < 16u; ++j) {
          const int32_t qi = static_cast<int32_t>(pk[j] & 0x0Fu) - 8;
          out_bf16[col++] = DecodeWeightResidual(&br, qi, sf_sign_bit, sa);
        }
        for (uint32_t j = 0u; j < 16u; ++j) {
          const int32_t qi = static_cast<int32_t>((pk[j] >> 4) & 0x0Fu) - 8;
          out_bf16[col++] = DecodeWeightResidual(&br, qi, sf_sign_bit, sa);
        }
      }
    }
    ch_pos += static_cast<size_t>(clens[ch]);
  }
}

float PenumbraLmHead::ExactDotRow(uint32_t row, const float* x) const {
  const uint32_t g = row / kPenumbraWaveSize;
  const uint32_t lane = row % kPenumbraWaveSize;

  size_t ch_pos = static_cast<size_t>(row_off[row]);
  const uint8_t* clens = chunk_len.data() + static_cast<size_t>(row) * n_chunks;

  float total = 0.0f;
  for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
    BitReader br;
    br.words = res_words.data();
    br.pos = ch_pos;

    float ch_acc = 0.0f;
    const uint32_t b0 = ch * kPenumbraBlocksPerChunk;
    const uint32_t b1 = std::min<uint32_t>(n_blk, b0 + kPenumbraBlocksPerChunk);
    for (uint32_t b = b0; b < b1; ++b) {
      const size_t sc_idx = (static_cast<size_t>(g) * n_blk + b) * kPenumbraWaveSize + lane;
      const float sf = PenumbraF16ToF32(q4_scale[sc_idx]);
      const uint32_t sf_sign_bit = (std::bit_cast<uint32_t>(sf) >> 31) & 1u;
      const float sa = std::fabs(sf);
      uint32_t col = b * kPenumbraBlockSize;

      for (uint32_t c = 0u; c < 4u; ++c) {
        const size_t nib_idx =
            (((static_cast<size_t>(g) * n_blk + b) * 4u + c) * kPenumbraWaveSize + lane) *
            4u;
        uint8_t pk[16];
        std::memcpy(pk, &q4_nib[nib_idx], 16u);

        for (uint32_t j = 0u; j < 16u; ++j) {
          const int32_t qi = static_cast<int32_t>(pk[j] & 0x0Fu) - 8;
          const uint16_t w_u16 = DecodeWeightResidual(&br, qi, sf_sign_bit, sa);
          ch_acc = std::fmaf(PenumbraBf16ToF32(w_u16), x[col], ch_acc);
          ++col;
        }
        for (uint32_t j = 0u; j < 16u; ++j) {
          const int32_t qi = static_cast<int32_t>((pk[j] >> 4) & 0x0Fu) - 8;
          const uint16_t w_u16 = DecodeWeightResidual(&br, qi, sf_sign_bit, sa);
          ch_acc = std::fmaf(PenumbraBf16ToF32(w_u16), x[col], ch_acc);
          ++col;
        }
      }
    }
    total += ch_acc;
    ch_pos += static_cast<size_t>(clens[ch]);
  }
  return total;
}

float PenumbraLmHead::ScreenQDotRow(uint32_t row,
                                    const float* x,
                                    const float* x_blk_bias) const {
  const uint32_t g = row / kPenumbraWaveSize;
  const uint32_t lane = row % kPenumbraWaveSize;
  float acc = 0.0f;

  for (uint32_t b = 0u; b < n_blk; ++b) {
    const size_t sc_idx = (static_cast<size_t>(g) * n_blk + b) * kPenumbraWaveSize + lane;
    const float sc = PenumbraF16ToF32(q4_scale[sc_idx]);
    float d = x_blk_bias[b];

    for (uint32_t c = 0u; c < 4u; ++c) {
      const size_t nib_idx =
          (((static_cast<size_t>(g) * n_blk + b) * 4u + c) * kPenumbraWaveSize + lane) *
          4u;
      uint8_t pk[16];
      std::memcpy(pk, &q4_nib[nib_idx], 16u);
      const float* xc = x + static_cast<size_t>(b) * 128u + static_cast<size_t>(c) * 32u;
      for (uint32_t j = 0u; j < 16u; ++j) {
        d = std::fmaf(static_cast<float>(pk[j] & 0x0Fu), xc[j], d);
      }
      for (uint32_t j = 0u; j < 16u; ++j) {
        d = std::fmaf(static_cast<float>((pk[j] >> 4) & 0x0Fu), xc[16u + j], d);
      }
    }
    acc = std::fmaf(sc, d, acc);
  }
  return acc;
}

PenumbraQueryResult PenumbraLmHead::QueryTop1(const float* x,
                                              uint32_t max_surv,
                                              uint32_t n_shards,
                                              float margin,
                                              PenumbraQueryStats* stats) const {
  PenumbraQueryResult res;
  if (vocab_size == 0u || hidden_dim == 0u || !x) return res;
  if (max_surv == 0u) max_surv = 1u;
  if (n_shards == 0u) n_shards = 1u;

  std::vector<float> x_blk_bias(n_blk, 0.0f);
  float tot_sq = 0.0f;
  for (uint32_t b = 0u; b < n_blk; ++b) {
    float bsum = 0.0f;
    float bsq = 0.0f;
    const float* xb = x + static_cast<size_t>(b) * 128u;
    for (uint32_t j = 0u; j < 128u; ++j) {
      bsum += xb[j];
      bsq = std::fmaf(xb[j], xb[j], bsq);
    }
    x_blk_bias[b] = -8.0f * bsum;
    tot_sq += bsq;
  }
  const float nrm = std::sqrt(tot_sq);
  const float xn = PenumbraBumpUp1Ulp(std::fmaf(nrm, 1.0002f, 1.0e-6f));

  std::vector<float> ub(vocab_size);
  std::vector<float> shard_q(n_shards, -std::numeric_limits<float>::infinity());
  std::vector<uint32_t> shard_id(n_shards, vocab_size);

  for (uint32_t g = 0u; g < n_grp; ++g) {
    const uint32_t s = g % n_shards;
    const uint32_t r0 = g * kPenumbraWaveSize;
    const uint32_t r1 = std::min<uint32_t>(vocab_size, r0 + kPenumbraWaveSize);
    for (uint32_t r = r0; r < r1; ++r) {
      const float q_dot = ScreenQDotRow(r, x, x_blk_bias.data());
      ub[r] = PenumbraBumpUp1Ulp(std::fmaf(rad[r], xn, q_dot));
      if (PenumbraBetterScore(q_dot, r, shard_q[s], shard_id[s])) {
        shard_q[s] = q_dot;
        shard_id[s] = r;
      }
    }
  }

  float gmax = -std::numeric_limits<float>::infinity();
  const uint32_t n_eval_lanes = std::min<uint32_t>(n_shards, kPenumbraWaveSize);
  for (uint32_t l = 0u; l < n_eval_lanes; ++l) {
    float bq = -std::numeric_limits<float>::infinity();
    uint32_t bid = vocab_size;
    for (uint32_t s = l; s < n_shards; s += kPenumbraWaveSize) {
      if (shard_id[s] < vocab_size &&
          PenumbraBetterScore(shard_q[s], shard_id[s], bq, bid)) {
        bq = shard_q[s];
        bid = shard_id[s];
      }
    }
    if (bid < vocab_size) {
      const float lg = ExactDotRow(bid, x);
      if (lg > gmax) gmax = lg;
    }
  }
  const float tau = gmax + margin;

  uint32_t surv_cnt = 0u;
  bool overflow = false;
  res.surv_ids.clear();
  res.surv_ids.reserve(std::min<uint32_t>(max_surv, 256u));
  for (uint32_t r = 0u; r < vocab_size; ++r) {
    if (ub[r] >= tau || std::isnan(ub[r])) {
      if (surv_cnt < max_surv) {
        res.surv_ids.push_back(r);
      } else {
        overflow = true;
      }
      ++surv_cnt;
    }
  }

  float best_lg = -std::numeric_limits<float>::infinity();
  uint32_t best_id = vocab_size;
  uint32_t fallback_eval = 0u;

  if (!overflow) {
    res.surv_logits.resize(res.surv_ids.size());
    for (size_t i = 0; i < res.surv_ids.size(); ++i) {
      const uint32_t r = res.surv_ids[i];
      const float lg = ExactDotRow(r, x);
      res.surv_logits[i] = lg;
      if (PenumbraBetterScore(lg, r, best_lg, best_id)) {
        best_lg = lg;
        best_id = r;
      }
    }
  } else {
    res.surv_logits.clear();
    for (uint32_t r = 0u; r < vocab_size; ++r) {
      if (ub[r] >= tau || std::isnan(ub[r])) {
        const float lg = ExactDotRow(r, x);
        ++fallback_eval;
        if (PenumbraBetterScore(lg, r, best_lg, best_id)) {
          best_lg = lg;
          best_id = r;
        }
      }
    }
  }

  res.best_id = (best_id < vocab_size) ? best_id : 0u;
  res.best_logit = best_lg;

  if (stats) {
    stats->vocab_size = vocab_size;
    stats->n_shards = n_shards;
    stats->max_surv = max_surv;
    stats->surv_count = surv_cnt;
    stats->fallback_evaluated = fallback_eval;
    stats->overflow_triggered = overflow;
    stats->x_norm_safe = xn;
    stats->tau = tau;
  }
  return res;
}

void PenumbraLmHead::BruteForceTop1(const float* x,
                                    uint32_t* out_id,
                                    float* out_logit) const {
  float best_lg = -std::numeric_limits<float>::infinity();
  uint32_t best_id = vocab_size;
  for (uint32_t r = 0u; r < vocab_size; ++r) {
    const float lg = ExactDotRow(r, x);
    if (PenumbraBetterScore(lg, r, best_lg, best_id)) {
      best_lg = lg;
      best_id = r;
    }
  }
  if (out_id) *out_id = (best_id < vocab_size) ? best_id : 0u;
  if (out_logit) *out_logit = best_lg;
}

void PenumbraBruteForceRawBf16(const uint16_t* w_bf16,
                               uint32_t V,
                               uint32_t K,
                               const float* x,
                               uint32_t* out_id,
                               float* out_logit) {
  const uint32_t n_blk = K / kPenumbraBlockSize;
  const uint32_t n_chunks =
      (n_blk + kPenumbraBlocksPerChunk - 1u) / kPenumbraBlocksPerChunk;
  float best_lg = -std::numeric_limits<float>::infinity();
  uint32_t best_id = V;
  for (uint32_t r = 0u; r < V; ++r) {
    const uint16_t* row = w_bf16 + static_cast<size_t>(r) * K;
    float total = 0.0f;
    for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
      const uint32_t c0 = ch * kPenumbraBlocksPerChunk * kPenumbraBlockSize;
      const uint32_t c1 =
          std::min<uint32_t>(K, c0 + kPenumbraBlocksPerChunk * kPenumbraBlockSize);
      float ch_acc = 0.0f;
      for (uint32_t c = c0; c < c1; ++c) {
        ch_acc = std::fmaf(PenumbraBf16ToF32(row[c]), x[c], ch_acc);
      }
      total += ch_acc;
    }
    if (PenumbraBetterScore(total, r, best_lg, best_id)) {
      best_lg = total;
      best_id = r;
    }
  }
  if (out_id) *out_id = (best_id < V) ? best_id : 0u;
  if (out_logit) *out_logit = best_lg;
}

bool PenumbraLmHead::SaveToFile(const char* path) const {
  if (!path || vocab_size == 0u || hidden_dim == 0u) return false;
  FILE* f = std::fopen(path, "wb");
  if (!f) return false;

  PenumbraFileHeader hdr{};
  hdr.magic = kPenumbraMagic;
  hdr.version = kPenumbraVersion;
  hdr.vocab_size = vocab_size;
  hdr.hidden_dim = hidden_dim;
  hdr.n_grp = n_grp;
  hdr.n_blk = n_blk;
  hdr.n_chunks = n_chunks;
  hdr.res_payload_words = row_off.empty() ? 0u : row_off[vocab_size];
  hdr.q4_nib_bytes = static_cast<uint64_t>(q4_nib.size()) * sizeof(int32_t);
  hdr.q4_scale_bytes = static_cast<uint64_t>(q4_scale.size()) * sizeof(uint16_t);
  hdr.rad_bytes = static_cast<uint64_t>(rad.size()) * sizeof(float);
  hdr.row_off_bytes = static_cast<uint64_t>(row_off.size()) * sizeof(uint32_t);
  hdr.chunk_len_bytes = static_cast<uint64_t>(chunk_len.size()) * sizeof(uint8_t);
  hdr.res_words_bytes = static_cast<uint64_t>(res_words.size()) * sizeof(uint32_t);

  bool ok = true;
  ok = ok && (std::fwrite(&hdr, sizeof(hdr), 1u, f) == 1u);
  ok = ok && (std::fwrite(q4_nib.data(), 1u, hdr.q4_nib_bytes, f) == hdr.q4_nib_bytes);
  ok = ok &&
       (std::fwrite(q4_scale.data(), 1u, hdr.q4_scale_bytes, f) == hdr.q4_scale_bytes);
  ok = ok && (std::fwrite(rad.data(), 1u, hdr.rad_bytes, f) == hdr.rad_bytes);
  ok = ok && (std::fwrite(row_off.data(), 1u, hdr.row_off_bytes, f) == hdr.row_off_bytes);
  ok = ok &&
       (std::fwrite(chunk_len.data(), 1u, hdr.chunk_len_bytes, f) == hdr.chunk_len_bytes);
  ok = ok &&
       (std::fwrite(res_words.data(), 1u, hdr.res_words_bytes, f) == hdr.res_words_bytes);
  if (std::fclose(f) != 0) ok = false;
  return ok;
}

bool PenumbraLmHead::LoadFromFile(const char* path) {
  if (!path) return false;
  FILE* f = std::fopen(path, "rb");
  if (!f) return false;

  PenumbraFileHeader hdr{};
  if (std::fread(&hdr, sizeof(hdr), 1u, f) != 1u || hdr.magic != kPenumbraMagic ||
      hdr.version != kPenumbraVersion || hdr.vocab_size == 0u || hdr.hidden_dim == 0u ||
      (hdr.hidden_dim % kPenumbraBlockSize) != 0u) {
    std::fclose(f);
    return false;
  }

  const uint32_t exp_n_blk = hdr.hidden_dim / kPenumbraBlockSize;
  const uint32_t exp_n_chunks =
      (exp_n_blk + kPenumbraBlocksPerChunk - 1u) / kPenumbraBlocksPerChunk;
  const uint32_t exp_n_grp = (hdr.vocab_size + kPenumbraWaveSize - 1u) / kPenumbraWaveSize;
  if (hdr.n_blk != exp_n_blk || hdr.n_chunks != exp_n_chunks || hdr.n_grp != exp_n_grp) {
    std::fclose(f);
    return false;
  }

  const uint64_t exp_nib_bytes =
      static_cast<uint64_t>(exp_n_grp) * exp_n_blk * 4u * kPenumbraWaveSize * 4u * 4u;
  const uint64_t exp_sc_bytes =
      static_cast<uint64_t>(exp_n_grp) * exp_n_blk * kPenumbraWaveSize * 2u;
  const uint64_t exp_rad_bytes = static_cast<uint64_t>(hdr.vocab_size) * 4u;
  const uint64_t exp_off_bytes = (static_cast<uint64_t>(hdr.vocab_size) + 1u) * 4u;
  const uint64_t exp_clen_bytes = static_cast<uint64_t>(hdr.vocab_size) * exp_n_chunks;
  const uint64_t exp_res_bytes =
      (static_cast<uint64_t>(hdr.res_payload_words) + kPenumbraSentinelWords) * 4u;

  if (hdr.q4_nib_bytes != exp_nib_bytes || hdr.q4_scale_bytes != exp_sc_bytes ||
      hdr.rad_bytes != exp_rad_bytes || hdr.row_off_bytes != exp_off_bytes ||
      hdr.chunk_len_bytes != exp_clen_bytes || hdr.res_words_bytes != exp_res_bytes) {
    std::fclose(f);
    return false;
  }

  vocab_size = hdr.vocab_size;
  hidden_dim = hdr.hidden_dim;
  n_grp = hdr.n_grp;
  n_blk = hdr.n_blk;
  n_chunks = hdr.n_chunks;

  q4_nib.resize(static_cast<size_t>(exp_nib_bytes / sizeof(int32_t)));
  q4_scale.resize(static_cast<size_t>(exp_sc_bytes / sizeof(uint16_t)));
  rad.resize(vocab_size);
  row_off.resize(static_cast<size_t>(vocab_size) + 1u);
  chunk_len.resize(static_cast<size_t>(exp_clen_bytes));
  res_words.resize(static_cast<size_t>(exp_res_bytes / sizeof(uint32_t)));

  bool ok = true;
  ok = ok && (std::fread(q4_nib.data(), 1u, exp_nib_bytes, f) == exp_nib_bytes);
  ok = ok && (std::fread(q4_scale.data(), 1u, exp_sc_bytes, f) == exp_sc_bytes);
  ok = ok && (std::fread(rad.data(), 1u, exp_rad_bytes, f) == exp_rad_bytes);
  ok = ok && (std::fread(row_off.data(), 1u, exp_off_bytes, f) == exp_off_bytes);
  ok = ok && (std::fread(chunk_len.data(), 1u, exp_clen_bytes, f) == exp_clen_bytes);
  ok = ok && (std::fread(res_words.data(), 1u, exp_res_bytes, f) == exp_res_bytes);
  std::fclose(f);
  return ok;
}

}  // namespace nc16

struct nc16_penumbra_handle {
  nc16::PenumbraLmHead codec;
};

extern "C" {

nc16_penumbra_handle_t* nc16_penumbra_create(void) {
  return new nc16_penumbra_handle_t();
}

void nc16_penumbra_destroy(nc16_penumbra_handle_t* h) {
  delete h;
}

int nc16_penumbra_pack_bf16(nc16_penumbra_handle_t* h,
                            const uint16_t* w_bf16,
                            uint32_t V,
                            uint32_t K,
                            uint32_t num_threads) {
  if (!h) return -1;
  return h->codec.PackFromBf16(w_bf16, V, K, num_threads) ? 0 : -2;
}

int nc16_penumbra_save(const nc16_penumbra_handle_t* h, const char* path) {
  if (!h || !path) return -1;
  return h->codec.SaveToFile(path) ? 0 : -2;
}

int nc16_penumbra_load(nc16_penumbra_handle_t* h, const char* path) {
  if (!h || !path) return -1;
  return h->codec.LoadFromFile(path) ? 0 : -2;
}

uint32_t nc16_penumbra_vocab_size(const nc16_penumbra_handle_t* h) {
  return h ? h->codec.vocab_size : 0u;
}

uint32_t nc16_penumbra_hidden_dim(const nc16_penumbra_handle_t* h) {
  return h ? h->codec.hidden_dim : 0u;
}

uint32_t nc16_penumbra_num_chunks(const nc16_penumbra_handle_t* h) {
  return h ? h->codec.n_chunks : 0u;
}

uint64_t nc16_penumbra_phase_a_bytes(const nc16_penumbra_handle_t* h) {
  return h ? static_cast<uint64_t>(h->codec.PhaseABytes()) : 0ull;
}

uint64_t nc16_penumbra_phase_b_bytes(const nc16_penumbra_handle_t* h) {
  return h ? static_cast<uint64_t>(h->codec.PhaseBBytes()) : 0ull;
}

uint64_t nc16_penumbra_total_bytes(const nc16_penumbra_handle_t* h) {
  return h ? static_cast<uint64_t>(h->codec.TotalBytes()) : 0ull;
}

const int32_t* nc16_penumbra_q4_nib_ptr(const nc16_penumbra_handle_t* h,
                                        uint64_t* count_out) {
  if (!h) return nullptr;
  if (count_out) *count_out = static_cast<uint64_t>(h->codec.q4_nib.size());
  return h->codec.q4_nib.data();
}

const uint16_t* nc16_penumbra_q4_scale_ptr(const nc16_penumbra_handle_t* h,
                                           uint64_t* count_out) {
  if (!h) return nullptr;
  if (count_out) *count_out = static_cast<uint64_t>(h->codec.q4_scale.size());
  return h->codec.q4_scale.data();
}

const float* nc16_penumbra_rad_ptr(const nc16_penumbra_handle_t* h, uint64_t* count_out) {
  if (!h) return nullptr;
  if (count_out) *count_out = static_cast<uint64_t>(h->codec.rad.size());
  return h->codec.rad.data();
}

const uint32_t* nc16_penumbra_row_off_ptr(const nc16_penumbra_handle_t* h,
                                          uint64_t* count_out) {
  if (!h) return nullptr;
  if (count_out) *count_out = static_cast<uint64_t>(h->codec.row_off.size());
  return h->codec.row_off.data();
}

const uint8_t* nc16_penumbra_chunk_len_ptr(const nc16_penumbra_handle_t* h,
                                           uint64_t* count_out) {
  if (!h) return nullptr;
  if (count_out) *count_out = static_cast<uint64_t>(h->codec.chunk_len.size());
  return h->codec.chunk_len.data();
}

const uint32_t* nc16_penumbra_res_words_ptr(const nc16_penumbra_handle_t* h,
                                            uint64_t* count_out) {
  if (!h) return nullptr;
  if (count_out) *count_out = static_cast<uint64_t>(h->codec.res_words.size());
  return h->codec.res_words.data();
}

int nc16_penumbra_reconstruct_rows(const nc16_penumbra_handle_t* h,
                                   uint32_t row_start,
                                   uint32_t row_count,
                                   uint16_t* out_bf16) {
  if (!h || !out_bf16) return -1;
  if (row_start > h->codec.vocab_size || row_count > h->codec.vocab_size - row_start) {
    return -2;
  }
  const uint32_t K = h->codec.hidden_dim;
  for (uint32_t i = 0u; i < row_count; ++i) {
    h->codec.ReconstructRow(row_start + i, out_bf16 + static_cast<size_t>(i) * K);
  }
  return 0;
}

int64_t nc16_penumbra_verify_all_rows(const nc16_penumbra_handle_t* h,
                                      const uint16_t* w_bf16,
                                      uint32_t num_threads) {
  if (!h || !w_bf16 || h->codec.vocab_size == 0u || h->codec.hidden_dim == 0u) {
    return -1;
  }
  const uint32_t V = h->codec.vocab_size;
  const uint32_t K = h->codec.hidden_dim;
  if (num_threads == 0u) {
    uint32_t hw = std::thread::hardware_concurrency();
    if (hw == 0u) hw = 4u;
    num_threads = std::min<uint32_t>(hw, 12u);
  }
  num_threads = std::max<uint32_t>(1u, std::min<uint32_t>(num_threads, V));

  std::atomic<int64_t> total_diffs{0};
  auto worker = [&](uint32_t tid) {
    const uint32_t r0 = (V * tid) / num_threads;
    const uint32_t r1 = (V * (tid + 1u)) / num_threads;
    std::vector<uint16_t> buf(K);
    int64_t local_diffs = 0;
    for (uint32_t r = r0; r < r1; ++r) {
      h->codec.ReconstructRow(r, buf.data());
      const uint16_t* ref = w_bf16 + static_cast<size_t>(r) * K;
      if (std::memcmp(buf.data(), ref, static_cast<size_t>(K) * sizeof(uint16_t)) != 0) {
        for (uint32_t c = 0u; c < K; ++c) {
          if (buf[c] != ref[c]) ++local_diffs;
        }
      }
    }
    if (local_diffs != 0) {
      total_diffs.fetch_add(local_diffs, std::memory_order_relaxed);
    }
  };

  if (num_threads <= 1u) {
    worker(0u);
  } else {
    std::vector<std::thread> threads;
    threads.reserve(num_threads);
    for (uint32_t t = 0u; t < num_threads; ++t) {
      threads.emplace_back(worker, t);
    }
    for (auto& th : threads) {
      th.join();
    }
  }
  return total_diffs.load(std::memory_order_relaxed);
}

int nc16_penumbra_query_top1(const nc16_penumbra_handle_t* h,
                             const float* x,
                             uint32_t max_surv,
                             uint32_t n_shards,
                             float margin,
                             uint32_t* out_best_id,
                             float* out_best_logit,
                             uint32_t* out_surv_count,
                             uint32_t* out_overflow,
                             uint32_t* out_fallback_eval) {
  if (!h || !x) return -1;
  nc16::PenumbraQueryStats st;
  const nc16::PenumbraQueryResult r =
      h->codec.QueryTop1(x, max_surv, n_shards, margin, &st);
  if (out_best_id) *out_best_id = r.best_id;
  if (out_best_logit) *out_best_logit = r.best_logit;
  if (out_surv_count) *out_surv_count = st.surv_count;
  if (out_overflow) *out_overflow = st.overflow_triggered ? 1u : 0u;
  if (out_fallback_eval) *out_fallback_eval = st.fallback_evaluated;
  return 0;
}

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
                                           uint32_t num_threads) {
  if (!q4_nib || !q4_scale || !row_off || !chunk_len || !res_words ||
      !d_weights || !out_wrad || V == 0u || K == 0u ||
      (K % nc16::kPenumbraBlockSize) != 0u || n_chunks == 0u) {
    return -1;
  }
  const uint32_t n_blk = K / nc16::kPenumbraBlockSize;
  const uint32_t n_grp = (V + nc16::kPenumbraWaveSize - 1u) / nc16::kPenumbraWaveSize;

  // Precompute max d_weights per 128-element block for airtight scale-rounding guard
  std::vector<double> blk_max_d(n_blk, 0.0);
  for (uint32_t b = 0u; b < n_blk; ++b) {
    double md = 0.0;
    for (uint32_t j = 0u; j < nc16::kPenumbraBlockSize; ++j) {
      const double dj = static_cast<double>(d_weights[b * nc16::kPenumbraBlockSize + j]);
      if (!(dj > 0.0) || !std::isfinite(dj)) return -1;
      if (dj > md) md = dj;
    }
    blk_max_d[b] = md;
  }

  if (num_threads == 0u) {
    uint32_t hw = std::thread::hardware_concurrency();
    if (hw == 0u) hw = 4u;
    num_threads = std::min<uint32_t>(hw, 12u);
  }
  if (n_grp < num_threads) num_threads = std::max<uint32_t>(1u, n_grp);

  auto worker = [&](uint32_t tid) {
    const uint32_t g0 = (n_grp * tid) / num_threads;
    const uint32_t g1 = (n_grp * (tid + 1u)) / num_threads;
    for (uint32_t g = g0; g < g1; ++g) {
      const uint32_t row_base = g * nc16::kPenumbraWaveSize;
      const uint32_t lane_lim = std::min<uint32_t>(nc16::kPenumbraWaveSize, V - row_base);
      for (uint32_t lane = 0u; lane < lane_lim; ++lane) {
        const uint32_t r = row_base + lane;
        double rsq = 0.0;
        double wsq = 0.0;
        double ssq = 0.0;
        bool has_nonfinite = false;

        size_t pos = static_cast<size_t>(row_off[r]);
        for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
          nc16::BitReader br;
          br.words = res_words;
          br.pos = pos;
          const uint32_t b0 = ch * nc16::kPenumbraBlocksPerChunk;
          const uint32_t b1 = std::min<uint32_t>(n_blk, b0 + nc16::kPenumbraBlocksPerChunk);
          for (uint32_t b = b0; b < b1; ++b) {
            const size_t sc_idx =
                (static_cast<size_t>(g) * n_blk + b) * nc16::kPenumbraWaveSize + lane;
            const float sf = nc16::PenumbraF16ToF32(q4_scale[sc_idx]);
            const uint32_t sf_sgn = (std::bit_cast<uint32_t>(sf) >> 31) & 1u;
            const float sa = std::fabs(sf);
            const double sf_d = static_cast<double>(sf);
            const double s_md = sf_d * blk_max_d[b];
            ssq += s_md * s_md;

            for (uint32_t c = 0u; c < 4u; ++c) {
              const size_t nib_idx =
                  (((static_cast<size_t>(g) * n_blk + b) * 4u + c) *
                       nc16::kPenumbraWaveSize +
                   lane) *
                  4u;
              uint8_t pk[16];
              std::memcpy(pk, &q4_nib[nib_idx], 16u);
              const uint32_t col_base = b * 128u + c * 32u;
              for (uint32_t j = 0u; j < 16u; ++j) {
                const int32_t qi = static_cast<int32_t>(pk[j] & 0x0Fu) - 8;
                const uint16_t wu = nc16::DecodeWeightResidual(&br, qi, sf_sgn, sa);
                const float wf = nc16::PenumbraBf16ToF32(wu);
                if (!std::isfinite(wf)) {
                  has_nonfinite = true;
                } else {
                  const double dj = static_cast<double>(d_weights[col_base + j]);
                  const double wd = static_cast<double>(wf) * dj;
                  const double diff = (static_cast<double>(wf) - static_cast<double>(qi) * sf_d) * dj;
                  rsq += diff * diff;
                  wsq += wd * wd;
                }
              }
              for (uint32_t j = 0u; j < 16u; ++j) {
                const int32_t qi = static_cast<int32_t>((pk[j] >> 4) & 0x0Fu) - 8;
                const uint16_t wu = nc16::DecodeWeightResidual(&br, qi, sf_sgn, sa);
                const float wf = nc16::PenumbraBf16ToF32(wu);
                if (!std::isfinite(wf)) {
                  has_nonfinite = true;
                } else {
                  const double dj = static_cast<double>(d_weights[col_base + 16u + j]);
                  const double wd = static_cast<double>(wf) * dj;
                  const double diff = (static_cast<double>(wf) - static_cast<double>(qi) * sf_d) * dj;
                  rsq += diff * diff;
                  wsq += wd * wd;
                }
              }
            }
          }
          pos += static_cast<size_t>(chunk_len[static_cast<size_t>(r) * n_chunks + ch]);
        }

        if (has_nonfinite) {
          out_wrad[r] = std::numeric_limits<float>::infinity();
        } else {
          const double rad_d = 1.0005 * std::sqrt(rsq) + 0.0005 * std::sqrt(wsq) +
                               0.0025 * std::sqrt(ssq) + 1.0e-6;
          out_wrad[r] = nc16::PenumbraBumpUp1Ulp(static_cast<float>(rad_d));
        }
      }
    }
  };

  if (num_threads <= 1u) {
    worker(0u);
  } else {
    std::vector<std::thread> threads;
    threads.reserve(num_threads);
    for (uint32_t t = 0u; t < num_threads; ++t) {
      threads.emplace_back(worker, t);
    }
    for (auto& th : threads) {
      th.join();
    }
  }
  return 0;
}

}  // extern "C"
