// Copyright 2026 NemoChonk-16G Contributors
// Multi-threaded C++20 K-split checkpoint builder & K-major SHIFT_COL ZSKIP
// repacker for NC16-v5 BF16_SHIFT_K2 dense tensors (100% bit-exact).

#include "k1_repack.h"

#include <algorithm>
#include <cstring>
#include <thread>
#include <vector>

#include "nc16_format.h"

namespace {

constexpr uint32_t kTableLog = 10u;
constexpr uint32_t kTableSize = 1024u;
constexpr uint32_t kAlpha = 61u;
constexpr uint32_t kEscSym = 60u;
constexpr int kDMin = -9;

struct EncSym {
  uint16_t cum = 0;
  uint16_t freq = 0;
  uint8_t nb_base = 0;
};

struct Bfk2EncTable {
  EncSym esym[64] = {};
  uint16_t enc_state[kTableSize] = {};
  uint32_t lut[kTableSize] = {};
};

inline uint32_t HighBit(uint32_t x) {
  return 31u - static_cast<uint32_t>(__builtin_clz(x));
}

int RebuildEncTableFromLut(const uint32_t* lut1024, Bfk2EncTable* out) {
  if (!lut1024 || !out) return -1;
  uint16_t freq[64] = {};
  for (uint32_t s = 0; s < kTableSize; ++s) {
    uint32_t e = lut1024[s];
    uint32_t sym = (e & 0x80000000u) ? kEscSym : ((e >> 24) & 0x3Fu);
    if (sym >= kAlpha) return -2;
    freq[sym]++;
  }
  uint32_t sum = 0;
  uint16_t cum[64] = {};
  uint16_t occ[64] = {};
  for (uint32_t s = 0; s < kAlpha; ++s) {
    cum[s] = static_cast<uint16_t>(sum);
    occ[s] = freq[s];
    out->esym[s].cum = cum[s];
    out->esym[s].freq = freq[s];
    out->esym[s].nb_base =
        (freq[s] > 0) ? static_cast<uint8_t>(kTableLog - HighBit(freq[s])) : 0;
    sum += freq[s];
  }
  if (sum != kTableSize) return -3;

  // Rebuild canonical state spread (identical to tans_bf16_v5_build_from_norm).
  uint32_t pos = 0;
  uint8_t sym_at[kTableSize] = {};
  for (uint32_t s = 0; s < kAlpha; ++s) {
    for (uint32_t c = 0; c < freq[s]; ++c) {
      sym_at[pos] = static_cast<uint8_t>(s);
      pos = (pos + NC16_SPREAD_STEP) & (kTableSize - 1u);
    }
  }
  for (uint32_t s = 0; s < kTableSize; ++s) {
    uint32_t sym = sym_at[s];
    uint32_t y = occ[sym]++;
    out->enc_state[cum[sym] + (y - freq[sym])] = static_cast<uint16_t>(s);
    uint32_t nb = kTableLog - HighBit(y);
    uint32_t base = (y << nb) - kTableSize;
    uint32_t mask = (1u << nb) - 1u;
    uint32_t entry = (base & 0x3FFu) | ((nb & 0xFu) << 10) |
                     ((mask & 0x1FFu) << 14) | ((sym & 0x3Fu) << 24);
    if (sym == kEscSym) entry |= 0x80000000u;
    out->lut[s] = entry;
  }
  if (std::memcmp(out->lut, lut1024, kTableSize * sizeof(uint32_t)) != 0) {
    return -4;
  }
  return 0;
}

inline uint8_t MapSym(uint8_t de, uint8_t m2) {
  int sd = static_cast<int>(static_cast<int8_t>(de));
  if (sd >= kDMin && sd <= (kDMin + 14)) {
    return static_cast<uint8_t>(((sd - kDMin) << 2) | (m2 & 3u));
  }
  return static_cast<uint8_t>(kEscSym);
}

struct BitOp {
  uint16_t val;
  uint8_t nb;
};

inline void EncStep(const Bfk2EncTable& tbl, uint8_t sym, uint32_t* st,
                    BitOp* op) {
  const EncSym& es = tbl.esym[sym];
  uint32_t x = *st + kTableSize;
  uint32_t nb = es.nb_base;
  if ((x >> nb) < static_cast<uint32_t>(es.freq)) {
    nb--;
  }
  op->val = static_cast<uint16_t>(x & ((1u << nb) - 1u));
  op->nb = static_cast<uint8_t>(nb);
  uint32_t y = x >> nb;
  *st = tbl.enc_state[es.cum + (y - es.freq)];
}

struct U32BitWriter {
  uint32_t* out = nullptr;
  size_t cap = 0;
  size_t len = 0;
  uint64_t bb = 0;
  uint32_t ba = 0;

  void Init(uint32_t* buf, size_t c) {
    out = buf;
    cap = c;
    len = 0;
    bb = 0;
    ba = 0;
  }
  inline void Put(uint32_t val, uint32_t nb) {
    bb |= (static_cast<uint64_t>(val) << ba);
    ba += nb;
    while (ba >= 32u) {
      out[len++] = static_cast<uint32_t>(bb & 0xFFFFFFFFu);
      bb >>= 32;
      ba -= 32u;
    }
  }
  inline void Flush() {
    if (ba > 0u) {
      out[len++] = static_cast<uint32_t>(bb & 0xFFFFFFFFu);
      bb = 0;
      ba = 0;
    }
  }
};

}  // namespace

extern "C" {

int nc16_k1_build_ksplit_chk(const uint32_t* lut1024, uint32_t n_out,
                             uint32_t k_in, uint32_t k_split,
                             const uint32_t* row_meta2,
                             const uint32_t* grp_base,
                             const uint32_t* stream_u32, size_t stream_words,
                             uint32_t* ks_chk_out) {
  if (!lut1024 || !row_meta2 || !grp_base || !stream_u32 || !ks_chk_out)
    return -1;
  if (n_out == 0 || k_in == 0 || (k_in & 15u) != 0 || k_split == 0) return -2;

  const uint32_t k16 = k_in >> 4;
  const uint32_t k_per = (k16 + k_split - 1u) / k_split;
  const uint32_t n_grp = (n_out + 63u) / 64u;

  auto worker = [&](uint32_t g_start, uint32_t g_end) {
    for (uint32_t g = g_start; g < g_end; ++g) {
      const uint32_t r0 = g * 64u;
      const uint32_t r1 = std::min<uint32_t>(r0 + 64u, n_out);
      const size_t gbase = static_cast<size_t>(grp_base[g]);
      for (uint32_t i = r0; i < r1; ++i) {
        const uint32_t l = i - r0;
        const uint32_t m0 = row_meta2[static_cast<size_t>(i) * 2u + 0u];
        const uint32_t m1 = row_meta2[static_cast<size_t>(i) * 2u + 1u];
        uint32_t st[4] = {
            m0 & 0x3FFu,
            (m0 >> 10) & 0x3FFu,
            (m0 >> 20) & 0x3FFu,
            m1 & 0x3FFu,
        };
        size_t pos = gbase + l;
        uint64_t bb = 0;
        int32_t ba = 0;
        uint32_t total_bits = 0;
        uint32_t next_s = 0;
        uint32_t next_j = 0;

        for (uint32_t j = 0; j < k16; ++j) {
          while (next_s < k_split && j == next_j) {
            const uint32_t woff = total_bits >> 5;
            const uint32_t boff = total_bits & 31u;
            const size_t out_idx =
                (static_cast<size_t>(next_s) * n_out + i) * 2u;
            ks_chk_out[out_idx + 0u] = (st[0] & 0x3FFu) |
                                       ((st[1] & 0x3FFu) << 10) |
                                       ((st[2] & 0x3FFu) << 20);
            ks_chk_out[out_idx + 1u] = (st[3] & 0x3FFu) |
                                       ((woff & 0xFFFu) << 10) |
                                       ((boff & 0x1Fu) << 22);
            next_s++;
            next_j = std::min<uint32_t>(next_s * k_per, k16);
          }
          if (next_s >= k_split) break;

          for (int q = 0; q < 4; ++q) {
            const uint32_t e[4] = {lut1024[st[0]], lut1024[st[1]],
                                   lut1024[st[2]], lut1024[st[3]]};
            for (int lane = 0; lane < 4; ++lane) {
              if (e[lane] & 0x80000000u) {
                if (ba < 10) {
                  uint32_t w = (pos < stream_words) ? stream_u32[pos] : 0u;
                  pos += 64u;
                  bb |= static_cast<uint64_t>(w) << static_cast<uint32_t>(ba);
                  ba += 32;
                }
                bb >>= 10;
                ba -= 10;
                total_bits += 10u;
              }
            }
            for (int lane = 0; lane < 4; ++lane) {
              if (ba < 16) {
                uint32_t w = (pos < stream_words) ? stream_u32[pos] : 0u;
                pos += 64u;
                bb |= static_cast<uint64_t>(w) << static_cast<uint32_t>(ba);
                ba += 32;
              }
              const uint32_t nb = (e[lane] >> 10) & 15u;
              const uint32_t mk = (e[lane] >> 14) & 0x1FFu;
              st[lane] = (e[lane] & 0x3FFu) + (static_cast<uint32_t>(bb) & mk);
              bb >>= nb;
              ba -= static_cast<int32_t>(nb);
              total_bits += nb;
            }
          }
        }
        while (next_s < k_split) {
          const size_t out_idx =
              (static_cast<size_t>(next_s) * n_out + i) * 2u;
          ks_chk_out[out_idx + 0u] = 0u;
          ks_chk_out[out_idx + 1u] = 0u;
          next_s++;
        }
      }
    }
  };

  const uint32_t n_thr = std::min<uint32_t>(
      std::max<uint32_t>(1u, std::thread::hardware_concurrency()),
      std::max<uint32_t>(1u, n_grp));
  if (n_thr <= 1u || n_grp < 4u) {
    worker(0u, n_grp);
  } else {
    std::vector<std::thread> threads;
    threads.reserve(n_thr);
    const uint32_t chunk = (n_grp + n_thr - 1u) / n_thr;
    for (uint32_t t = 0; t < n_thr; ++t) {
      uint32_t gs = t * chunk;
      uint32_t ge = std::min<uint32_t>(gs + chunk, n_grp);
      if (gs < ge) threads.emplace_back(worker, gs, ge);
    }
    for (auto& th : threads) th.join();
  }
  return 0;
}

int nc16_v6_build_shk2_ksplit_chk(const uint32_t* lut2048, uint32_t n_out,
                                  uint32_t k_in, uint32_t k_split,
                                  const uint16_t* init_st,
                                  const uint32_t* grp_base,
                                  const uint32_t* stream_u32,
                                  size_t stream_words, uint32_t* ks_chk_out) {
  if (!lut2048 || !init_st || !grp_base || !stream_u32 || !ks_chk_out)
    return -1;
  if (n_out == 0 || k_in == 0 || (k_in & 15u) != 0 || k_split == 0) return -2;

  const uint32_t k16 = k_in >> 4;
  const uint32_t k_per = (k16 + k_split - 1u) / k_split;
  const uint32_t n_grp = (n_out + 63u) / 64u;

  auto worker = [&](uint32_t g_start, uint32_t g_end) {
    for (uint32_t g = g_start; g < g_end; ++g) {
      const uint32_t r0 = g * 64u;
      const uint32_t r1 = std::min<uint32_t>(r0 + 64u, n_out);
      const size_t gbase = static_cast<size_t>(grp_base[g]);
      for (uint32_t i = r0; i < r1; ++i) {
        const uint32_t l = i - r0;
        const uint32_t w0 = init_st[static_cast<size_t>(i) * 3u + 0u];
        const uint32_t w1 = init_st[static_cast<size_t>(i) * 3u + 1u];
        const uint32_t w2 = init_st[static_cast<size_t>(i) * 3u + 2u];
        uint32_t st[4] = {
            w0 & 2047u,
            (w0 >> 11) | ((w1 & 63u) << 5),
            (w1 >> 6) | ((w2 & 1u) << 10),
            (w2 >> 1) & 2047u,
        };
        size_t pos = gbase + l;
        uint64_t bb = 0;
        uint32_t ba = 0;
        uint32_t total_bits = 0;
        uint32_t next_s = 0;
        uint32_t next_j = 0;

        for (uint32_t j = 0; j < k16; ++j) {
          while (next_s < k_split && j == next_j) {
            const uint32_t woff = total_bits >> 5;
            const uint32_t boff = total_bits & 31u;
            const size_t out_idx =
                (static_cast<size_t>(next_s) * n_out + i) * 2u;
            ks_chk_out[out_idx + 0u] = (st[0] & 2047u) |
                                       ((st[1] & 2047u) << 11) |
                                       ((st[2] & 1023u) << 22);
            ks_chk_out[out_idx + 1u] = ((st[2] >> 10) & 1u) |
                                       ((st[3] & 2047u) << 1) |
                                       ((boff & 31u) << 12) |
                                       ((woff & 0x7FFFu) << 17);
            next_s++;
            next_j = std::min<uint32_t>(next_s * k_per, k16);
          }
          if (next_s >= k_split) break;

          for (int q = 0; q < 4; ++q) {
            const uint32_t e[4] = {lut2048[st[0]], lut2048[st[1]],
                                   lut2048[st[2]], lut2048[st[3]]};
            for (int lane = 0; lane < 4; ++lane) {
              while (ba < 32u) {
                uint32_t w32 = (pos < stream_words) ? stream_u32[pos] : 0u;
                pos += 64u;
                bb |= static_cast<uint64_t>(w32) << (32u - ba);
                ba += 32u;
              }
              const uint32_t el = e[lane];
              const uint32_t rsh = el & 31u;
              const uint32_t base = (el >> 5) & 2047u;
              const uint32_t nb = (el >> 16) & 15u;
              const uint32_t kbits = static_cast<uint32_t>(bb >> (32u + rsh));
              st[lane] = base + kbits;
              bb <<= nb;
              ba -= nb;
              total_bits += nb;
            }
            for (int lane = 0; lane < 4; ++lane) {
              if (e[lane] & 0x80000000u) {
                while (ba < 32u) {
                  uint32_t w32 = (pos < stream_words) ? stream_u32[pos] : 0u;
                  pos += 64u;
                  bb |= static_cast<uint64_t>(w32) << (32u - ba);
                  ba += 32u;
                }
                bb <<= 10u;
                ba -= 10u;
                total_bits += 10u;
              }
            }
          }
        }
        while (next_s < k_split) {
          const size_t out_idx =
              (static_cast<size_t>(next_s) * n_out + i) * 2u;
          ks_chk_out[out_idx + 0u] = 0u;
          ks_chk_out[out_idx + 1u] = 0u;
          next_s++;
        }
      }
    }
  };

  const uint32_t n_thr = std::min<uint32_t>(
      std::max<uint32_t>(1u, std::thread::hardware_concurrency()),
      std::max<uint32_t>(1u, n_grp));
  if (n_thr <= 1u || n_grp < 4u) {
    worker(0u, n_grp);
  } else {
    std::vector<std::thread> threads;
    threads.reserve(n_thr);
    const uint32_t chunk = (n_grp + n_thr - 1u) / n_thr;
    for (uint32_t t = 0; t < n_thr; ++t) {
      uint32_t gs = t * chunk;
      uint32_t ge = std::min<uint32_t>(gs + chunk, n_grp);
      if (gs < ge) threads.emplace_back(worker, gs, ge);
    }
    for (auto& th : threads) th.join();
  }
  return 0;
}

int nc16_v7_build_shk2_ksplit_chk(const uint32_t* lut2048, uint32_t n_out,
                                  uint32_t k_in, uint32_t k_split,
                                  const uint16_t* init_st,
                                  const uint32_t* wave_off,
                                  const uint32_t* stream_u32,
                                  size_t stream_words, uint32_t* ks_chk_out) {
  if (!lut2048 || !init_st || !wave_off || !stream_u32 || !ks_chk_out)
    return -1;
  if (n_out == 0 || k_in == 0 || (k_in & 63u) != 0 || k_split == 0) return -2;

  const uint32_t k16 = k_in >> 4;
  const uint32_t n_k64 = k16 >> 2;
  const uint32_t b_per = (n_k64 + k_split - 1u) / k_split;
  const uint32_t n_waves = (n_out + 31u) / 32u;

  auto worker = [&](uint32_t w_start, uint32_t w_end) {
    for (uint32_t w = w_start; w < w_end; ++w) {
      const uint32_t r0 = w * 32u;
      const uint32_t r1 = std::min<uint32_t>(r0 + 32u, n_out);
      const size_t wbase = static_cast<size_t>(wave_off[w]);
      const uint32_t ml_w = (wave_off[w + 1u] - wave_off[w]) >> 5;
      const uint32_t n_full = ml_w >> 2;
      const uint32_t rem = ml_w & 3u;
      for (uint32_t i = r0; i < r1; ++i) {
        const uint32_t lane32 = i - r0;
        const uint32_t w0 = init_st[static_cast<size_t>(i) * 3u + 0u];
        const uint32_t w1 = init_st[static_cast<size_t>(i) * 3u + 1u];
        const uint32_t w2 = init_st[static_cast<size_t>(i) * 3u + 2u];
        uint32_t st[4] = {
            w0 & 2047u,
            (w0 >> 11) | ((w1 & 63u) << 5),
            (w1 >> 6) | ((w2 & 1u) << 10),
            (w2 >> 1) & 2047u,
        };
        uint32_t wi = 0;
        auto read_word = [&]() -> uint32_t {
          const uint32_t cur_wi = wi++;
          const uint32_t rec = cur_wi >> 2;
          if (rec < n_full) {
            const size_t idx =
                wbase + static_cast<size_t>(rec) * 128u + lane32 * 4u + (cur_wi & 3u);
            return (idx < stream_words) ? stream_u32[idx] : 0u;
          }
          const uint32_t t = cur_wi - (n_full << 2);
          if (t < rem) {
            const size_t idx =
                wbase + static_cast<size_t>(n_full) * 128u + static_cast<size_t>(t) * 32u + lane32;
            return (idx < stream_words) ? stream_u32[idx] : 0u;
          }
          return 0u;
        };
        uint64_t bb = 0;
        uint32_t ba = 0;
        uint32_t total_bits = 0;
        uint32_t next_s = 0;
        uint32_t next_j = 0;

        for (uint32_t j = 0; j < k16; ++j) {
          while (next_s < k_split && j == next_j) {
            const uint32_t woff = total_bits >> 5;
            const uint32_t boff = total_bits & 31u;
            const size_t out_idx =
                (static_cast<size_t>(next_s) * n_out + i) * 2u;
            ks_chk_out[out_idx + 0u] = (st[0] & 2047u) |
                                       ((st[1] & 2047u) << 11) |
                                       ((st[2] & 1023u) << 22);
            ks_chk_out[out_idx + 1u] = ((st[2] >> 10) & 1u) |
                                       ((st[3] & 2047u) << 1) |
                                       ((boff & 31u) << 12) |
                                       ((woff & 0x7FFFu) << 17);
            next_s++;
            next_j = std::min<uint32_t>(next_s * b_per, n_k64) * 4u;
          }
          if (next_s >= k_split) break;

          for (int q = 0; q < 4; ++q) {
            const uint32_t e[4] = {lut2048[st[0]], lut2048[st[1]],
                                   lut2048[st[2]], lut2048[st[3]]};
            for (int lane = 0; lane < 4; ++lane) {
              while (ba < 32u) {
                uint32_t w32 = read_word();
                bb |= static_cast<uint64_t>(w32) << (32u - ba);
                ba += 32u;
              }
              const uint32_t el = e[lane];
              const uint32_t rsh = el & 31u;
              const uint32_t base = (el >> 5) & 2047u;
              const uint32_t nb = (el >> 16) & 15u;
              const uint32_t kbits = static_cast<uint32_t>(bb >> (32u + rsh));
              st[lane] = base + kbits;
              bb <<= nb;
              ba -= nb;
              total_bits += nb;
            }
            for (int lane = 0; lane < 4; ++lane) {
              if (e[lane] & 0x80000000u) {
                while (ba < 32u) {
                  uint32_t w32 = read_word();
                  bb |= static_cast<uint64_t>(w32) << (32u - ba);
                  ba += 32u;
                }
                bb <<= 10u;
                ba -= 10u;
                total_bits += 10u;
              }
            }
          }
        }
        while (next_s < k_split) {
          const size_t out_idx =
              (static_cast<size_t>(next_s) * n_out + i) * 2u;
          ks_chk_out[out_idx + 0u] = 0u;
          ks_chk_out[out_idx + 1u] = 0u;
          next_s++;
        }
      }
    }
  };

  const uint32_t n_thr = std::min<uint32_t>(
      std::max<uint32_t>(1u, std::thread::hardware_concurrency()),
      std::max<uint32_t>(1u, n_waves));
  if (n_thr <= 1u || n_waves < 8u) {
    worker(0u, n_waves);
  } else {
    std::vector<std::thread> threads;
    threads.reserve(n_thr);
    const uint32_t chunk = (n_waves + n_thr - 1u) / n_thr;
    for (uint32_t t = 0; t < n_thr; ++t) {
      uint32_t ws = t * chunk;
      uint32_t we = std::min<uint32_t>(ws + chunk, n_waves);
      if (ws < we) threads.emplace_back(worker, ws, we);
    }
    for (auto& th : threads) th.join();
  }
  return 0;
}

size_t nc16_k1_zskip_stream_bound(uint32_t k_in) {
  // 3 strips/col x max (20 + 16*19 = 324 bits <= 12 u32s/lane -> 768 u32s/strip) = 2304 u32s/col
  return static_cast<size_t>(k_in) * 2304ULL + 128ULL;
}

int nc16_k1_repack_shift_col_zskip(const uint32_t* lut1024, uint32_t n_out,
                                   uint32_t k_in, const uint8_t* base_col,
                                   const uint32_t* row_meta2,
                                   const uint32_t* grp_base,
                                   const uint32_t* src_stream_u32,
                                   size_t src_stream_words,
                                   const uint32_t* src_sm6,
                                   uint32_t* col_off_out,
                                   uint32_t* stream_out,
                                   size_t stream_cap_words,
                                   size_t* stream_words_out,
                                   uint32_t* sm6_out) {
  if (!lut1024 || !base_col || !row_meta2 || !grp_base || !src_stream_u32 ||
      !src_sm6 || !col_off_out || !stream_out || !stream_words_out || !sm6_out)
    return -1;
  if (n_out != 3072u || k_in == 0 || (k_in & 15u) != 0) return -2;

  Bfk2EncTable tbl;
  int rc = RebuildEncTableFromLut(lut1024, &tbl);
  if (rc != 0) return rc;

  // Step 1: Parallel decode row-major BF16_SHIFT_K2 -> BF16 [3072, k_in]
  std::vector<uint16_t> w_bf16(static_cast<size_t>(n_out) * k_in);
  const uint32_t k16 = k_in >> 4;
  const uint32_t n_grp = n_out / 64u;  // 48
  const uint32_t n_thr = std::min<uint32_t>(
      16u, std::max<uint32_t>(1u, std::thread::hardware_concurrency()));

  {
    auto dec_worker = [&](uint32_t gs, uint32_t ge) {
      for (uint32_t g = gs; g < ge; ++g) {
        const size_t gbase = static_cast<size_t>(grp_base[g]);
        for (uint32_t l = 0; l < 64u; ++l) {
          const uint32_t i = g * 64u + l;
          const uint32_t m0 = row_meta2[static_cast<size_t>(i) * 2u + 0u];
          const uint32_t m1 = row_meta2[static_cast<size_t>(i) * 2u + 1u];
          uint32_t st[4] = {m0 & 0x3FFu, (m0 >> 10) & 0x3FFu,
                            (m0 >> 20) & 0x3FFu, m1 & 0x3FFu};
          const uint32_t orig_r = (m1 >> 10) & 0x3FFFFFu;
          uint16_t* out_row = w_bf16.data() + static_cast<size_t>(orig_r) * k_in;
          size_t pos = gbase + l;
          uint64_t bb = 0;
          int32_t ba = 0;
          for (uint32_t j = 0; j < k16; ++j) {
            const size_t base_sm =
                (static_cast<size_t>(g) * k16 + j) * 192u + l;
            const uint32_t p0 = src_sm6[base_sm + 0u];
            const uint32_t p1 = src_sm6[base_sm + 64u];
            const uint32_t p2 = src_sm6[base_sm + 128u];
            const uint32_t qv[4] = {
                p0 & 0xFFFFFFu,
                (p0 >> 24) | ((p1 & 0xFFFFu) << 8),
                (p1 >> 16) | ((p2 & 0xFFu) << 16),
                p2 >> 8,
            };
            for (int q = 0; q < 4; ++q) {
              const uint32_t e[4] = {lut1024[st[0]], lut1024[st[1]],
                                     lut1024[st[2]], lut1024[st[3]]};
              uint8_t de[4], m2[4];
              for (int lane = 0; lane < 4; ++lane) {
                if (e[lane] & 0x80000000u) {
                  if (ba < 10) {
                    uint32_t w = (pos < src_stream_words) ? src_stream_u32[pos] : 0u;
                    pos += 64u;
                    bb |= static_cast<uint64_t>(w) << static_cast<uint32_t>(ba);
                    ba += 32;
                  }
                  uint32_t raw10 = static_cast<uint32_t>(bb) & 0x3FFu;
                  bb >>= 10;
                  ba -= 10;
                  de[lane] = static_cast<uint8_t>(raw10 >> 2);
                  m2[lane] = static_cast<uint8_t>(raw10 & 3u);
                } else {
                  uint32_t sym = (e[lane] >> 24) & 0x3Fu;
                  de[lane] = static_cast<uint8_t>(static_cast<int>(sym >> 2) + kDMin);
                  m2[lane] = static_cast<uint8_t>(sym & 3u);
                }
              }
              for (int lane = 0; lane < 4; ++lane) {
                if (ba < 16) {
                  uint32_t w = (pos < src_stream_words) ? src_stream_u32[pos] : 0u;
                  pos += 64u;
                  bb |= static_cast<uint64_t>(w) << static_cast<uint32_t>(ba);
                  ba += 32;
                }
                const uint32_t nb = (e[lane] >> 10) & 15u;
                const uint32_t mk = (e[lane] >> 14) & 0x1FFu;
                st[lane] = (e[lane] & 0x3FFu) + (static_cast<uint32_t>(bb) & mk);
                bb >>= nb;
                ba -= static_cast<int32_t>(nb);

                const uint32_t c = (j << 4) + static_cast<uint32_t>(q * 4 + lane);
                const uint8_t exp = static_cast<uint8_t>(de[lane] + base_col[c]);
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
    };
    std::vector<std::thread> ths;
    const uint32_t chunk = (n_grp + n_thr - 1u) / n_thr;
    for (uint32_t t = 0; t < n_thr; ++t) {
      uint32_t gs = t * chunk;
      uint32_t ge = std::min<uint32_t>(gs + chunk, n_grp);
      if (gs < ge) ths.emplace_back(dec_worker, gs, ge);
    }
    for (auto& th : ths) th.join();
  }

  // Step 2: Parallel 3-strip K-major 2-way SHIFT_COL encode per column k in 0..k_in-1!
  // Each strip (k, blk=0..2) owns 1024 rows (16 rows/lane = 1 K16 sm6 tile, 100% VGPR acc!).
  std::vector<std::vector<uint32_t>> strip_tiles(static_cast<size_t>(k_in) * 3u);

  {
    auto enc_worker = [&](uint32_t ks, uint32_t ke) {
      uint32_t lane_buf[64][16];
      uint32_t lane_len[64];
      uint16_t w16[16];
      BitOp ops[16];
      uint16_t esc_raw[16];
      uint8_t is_esc[16];

      for (uint32_t k = ks; k < ke; ++k) {
        const uint8_t b = base_col[k];
        for (uint32_t blk = 0; blk < 3u; ++blk) {
          uint32_t ml = 0;
          for (uint32_t l = 0; l < 64u; ++l) {
            for (uint32_t step = 0; step < 16u; ++step) {
              const uint32_t row = (blk * 16u + step) * 64u + l;
              w16[step] = w_bf16[static_cast<size_t>(row) * k_in + k];
            }

            // Pack 1 x K16 sm6 block (16 weights, identical 6-bit layout!)
            uint32_t qv[4];
            for (int q = 0; q < 4; ++q) {
              uint32_t a0 = ((w16[q * 4 + 0] >> 10) & 0x20u) | (w16[q * 4 + 0] & 0x1Fu);
              uint32_t a1 = ((w16[q * 4 + 1] >> 10) & 0x20u) | (w16[q * 4 + 1] & 0x1Fu);
              uint32_t a2 = ((w16[q * 4 + 2] >> 10) & 0x20u) | (w16[q * 4 + 2] & 0x1Fu);
              uint32_t a3 = ((w16[q * 4 + 3] >> 10) & 0x20u) | (w16[q * 4 + 3] & 0x1Fu);
              qv[q] = a0 | (a1 << 6) | (a2 << 12) | (a3 << 18);
            }
            const size_t base_sm = (static_cast<size_t>(k) * 3u + blk) * 192u + l;
            sm6_out[base_sm + 0u] = qv[0] | ((qv[1] & 0xFFu) << 24);
            sm6_out[base_sm + 64u] = (qv[1] >> 8) | ((qv[2] & 0xFFFFu) << 16);
            sm6_out[base_sm + 128u] = (qv[2] >> 16) | (qv[3] << 8);

            // 2-way tANS backward encode over 16 weights (8 pairs: st0 even, st1 odd)
            uint32_t st[2] = {0u, 0u};
            for (int lane = 0; lane < 2; ++lane) {
              for (int pair = 7; pair >= 0; --pair) {
                const uint32_t idx = static_cast<uint32_t>(pair * 2 + lane);
                const uint16_t v = w16[idx];
                const uint8_t e = static_cast<uint8_t>((v >> 7) & 0xFFu);
                const uint8_t m2 = static_cast<uint8_t>((v >> 5) & 3u);
                const uint8_t de = static_cast<uint8_t>(e - b);
                uint8_t sym = MapSym(de, m2);
                if (tbl.esym[sym].freq == 0) sym = static_cast<uint8_t>(kEscSym);
                is_esc[idx] = (sym == kEscSym) ? 1u : 0u;
                esc_raw[idx] = static_cast<uint16_t>((static_cast<uint16_t>(de) << 2) | m2);
                EncStep(tbl, sym, &st[lane], &ops[idx]);
              }
            }

            U32BitWriter bw;
            bw.Init(lane_buf[l], 16);
            bw.Put(st[0] & 0x3FFu, 10u);
            bw.Put(st[1] & 0x3FFu, 10u);
            for (uint32_t pair = 0; pair < 8u; ++pair) {
              const uint32_t i0 = pair * 2u;
              const uint32_t i1 = i0 + 1u;
              if (is_esc[i0]) bw.Put(esc_raw[i0], 10u);
              if (is_esc[i1]) bw.Put(esc_raw[i1], 10u);
              bw.Put(ops[i0].val, ops[i0].nb);
              bw.Put(ops[i1].val, ops[i1].nb);
            }
            bw.Flush();
            lane_len[l] = static_cast<uint32_t>(bw.len);
            if (lane_len[l] > ml) ml = lane_len[l];
          }

          auto& tile = strip_tiles[static_cast<size_t>(k) * 3u + blk];
          tile.assign(static_cast<size_t>(ml) * 64u, 0u);
          for (uint32_t l = 0; l < 64u; ++l) {
            for (uint32_t wi = 0; wi < lane_len[l]; ++wi) {
              tile[static_cast<size_t>(wi) * 64u + l] = lane_buf[l][wi];
            }
          }
        }
      }
    };

    std::vector<std::thread> ths;
    const uint32_t chunk = (k_in + n_thr - 1u) / n_thr;
    for (uint32_t t = 0; t < n_thr; ++t) {
      uint32_t ks = t * chunk;
      uint32_t ke = std::min<uint32_t>(ks + chunk, k_in);
      if (ks < ke) ths.emplace_back(enc_worker, ks, ke);
    }
    for (auto& th : ths) th.join();
  }

  size_t cur = 0;
  for (uint32_t k = 0; k < k_in; ++k) {
    for (uint32_t blk = 0; blk < 3u; ++blk) {
      const size_t sid = static_cast<size_t>(k) * 3u + blk;
      const size_t tw = strip_tiles[sid].size();
      if (cur + tw + 64u > stream_cap_words) return -10;
      col_off_out[sid] = static_cast<uint32_t>(cur);
      std::memcpy(stream_out + cur, strip_tiles[sid].data(), tw * sizeof(uint32_t));
      cur += tw;
    }
  }
  std::memset(stream_out + cur, 0, 64u * sizeof(uint32_t));
  cur += 64u;
  *stream_words_out = cur;
  return 0;
}

int nc16_k1_decode_shift_col_zskip(const uint32_t* lut1024, uint32_t k_in,
                                   const uint8_t* base_col,
                                   const uint32_t* col_off,
                                   const uint32_t* stream_u32,
                                   size_t stream_words, const uint32_t* sm6,
                                   uint16_t* dst_bf16) {
  if (!lut1024 || !base_col || !col_off || !stream_u32 || !sm6 || !dst_bf16)
    return -1;
  for (uint32_t k = 0; k < k_in; ++k) {
    const uint8_t b = base_col[k];
    for (uint32_t blk = 0; blk < 3u; ++blk) {
      const size_t coff = static_cast<size_t>(col_off[static_cast<size_t>(k) * 3u + blk]);
      for (uint32_t l = 0; l < 64u; ++l) {
        size_t pos = coff + l;
        const uint32_t w0 = (pos < stream_words) ? stream_u32[pos] : 0u;
        pos += 64u;
        uint32_t st0 = w0 & 0x3FFu;
        uint32_t st1 = (w0 >> 10) & 0x3FFu;
        uint64_t bb = static_cast<uint64_t>(w0 >> 20);
        int32_t ba = 12;

        const size_t base_sm = (static_cast<size_t>(k) * 3u + blk) * 192u + l;
        const uint32_t p0 = sm6[base_sm + 0u];
        const uint32_t p1 = sm6[base_sm + 64u];
        const uint32_t p2 = sm6[base_sm + 128u];
        const uint32_t qv[4] = {
            p0 & 0xFFFFFFu,
            (p0 >> 24) | ((p1 & 0xFFFFu) << 8),
            (p1 >> 16) | ((p2 & 0xFFu) << 16),
            p2 >> 8,
        };
        for (int q = 0; q < 4; ++q) {
          for (int ph = 0; ph < 2; ++ph) {
            const uint32_t e0 = lut1024[st0];
            const uint32_t e1 = lut1024[st1];
            if (ba < 32) {
              uint32_t w = (pos < stream_words) ? stream_u32[pos] : 0u;
              pos += 64u;
              bb |= static_cast<uint64_t>(w) << static_cast<uint32_t>(ba);
              ba += 32;
            }
            uint8_t de0, m20, de1, m21;
            if (e0 & 0x80000000u) {
              uint32_t raw = static_cast<uint32_t>(bb) & 0x3FFu;
              bb >>= 10;
              ba -= 10;
              de0 = static_cast<uint8_t>(raw >> 2);
              m20 = static_cast<uint8_t>(raw & 3u);
            } else {
              uint32_t sym = (e0 >> 24) & 0x3Fu;
              de0 = static_cast<uint8_t>(static_cast<int>(sym >> 2) + kDMin);
              m20 = static_cast<uint8_t>(sym & 3u);
            }
            if (e1 & 0x80000000u) {
              uint32_t raw = static_cast<uint32_t>(bb) & 0x3FFu;
              bb >>= 10;
              ba -= 10;
              de1 = static_cast<uint8_t>(raw >> 2);
              m21 = static_cast<uint8_t>(raw & 3u);
            } else {
              uint32_t sym = (e1 >> 24) & 0x3Fu;
              de1 = static_cast<uint8_t>(static_cast<int>(sym >> 2) + kDMin);
              m21 = static_cast<uint8_t>(sym & 3u);
            }
            if (ba < 20) {
              uint32_t w = (pos < stream_words) ? stream_u32[pos] : 0u;
              pos += 64u;
              bb |= static_cast<uint64_t>(w) << static_cast<uint32_t>(ba);
              ba += 32;
            }
            const uint32_t nb0 = (e0 >> 10) & 15u;
            const uint32_t mk0 = (e0 >> 14) & 0x1FFu;
            st0 = (e0 & 0x3FFu) + (static_cast<uint32_t>(bb) & mk0);
            bb >>= nb0;
            ba -= static_cast<int32_t>(nb0);
            const uint32_t nb1 = (e1 >> 10) & 15u;
            const uint32_t mk1 = (e1 >> 14) & 0x1FFu;
            st1 = (e1 & 0x3FFu) + (static_cast<uint32_t>(bb) & mk1);
            bb >>= nb1;
            ba -= static_cast<int32_t>(nb1);

            const uint32_t step0 = blk * 16u + static_cast<uint32_t>(q * 4 + ph * 2);
            const uint32_t step1 = step0 + 1u;
            const uint32_t a0 = (qv[q] >> ((ph * 2) * 6)) & 0x3Fu;
            const uint32_t a1 = (qv[q] >> ((ph * 2 + 1) * 6)) & 0x3Fu;
            dst_bf16[static_cast<size_t>(step0 * 64u + l) * k_in + k] =
                static_cast<uint16_t>(((a0 & 0x20u) << 10) |
                                      (static_cast<uint16_t>(static_cast<uint8_t>(de0 + b)) << 7) |
                                      (static_cast<uint16_t>(m20) << 5) | (a0 & 0x1Fu));
            dst_bf16[static_cast<size_t>(step1 * 64u + l) * k_in + k] =
                static_cast<uint16_t>(((a1 & 0x20u) << 10) |
                                      (static_cast<uint16_t>(static_cast<uint8_t>(de1 + b)) << 7) |
                                      (static_cast<uint16_t>(m21) << 5) | (a1 & 0x1Fu));
          }
        }
      }
    }
  }
  return 0;
}

}  // extern "C"
