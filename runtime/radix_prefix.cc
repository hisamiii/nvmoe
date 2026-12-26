// Copyright 2026 NemoChonk-16G Contributors
// C++20 Exact Multi-Branch Block-Granularity Radix Prefix Checkpoint Cache
// with Lossless Bit-Exact FP32/BF16 GDP Compression, Transparent O_DIRECT
// io_uring SSD Spill, Cost-Aware Utility Eviction, Zero-Copy Fork, and
// Copy-On-Write 8-Layer DSA KV Page Refcounting.

#include "radix_prefix.h"
#include "uring_issue_mode.h"

#include <errno.h>
#include <fcntl.h>
#include <liburing.h>
#include <lz4.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include <zstd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <thread>
#include <utility>

#if defined(__SSE4_2__) || defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace nc16 {

namespace {

using Clock = std::chrono::steady_clock;

constexpr uint64_t kAlign4K = 4096ULL;
constexpr uint32_t kGdpCodecMagic = 0x4347434EU;   // "NCGC"
constexpr uint32_t kSpillRecMagic = 0x50535852U;   // "RXSP"
constexpr uint32_t kSpillRecVersion = 1U;
constexpr uint64_t kSpillIoChunkBytes = 2ULL * 1024ULL * 1024ULL;  // 2 MiB
constexpr uint32_t kSpillIoQd = 16U;

inline uint64_t AlignUp4K(uint64_t v) {
  return (v + (kAlign4K - 1ULL)) & ~(kAlign4K - 1ULL);
}

inline uint64_t Mix64A(uint64_t x) {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}

inline uint64_t Mix64B(uint64_t x) {
  x += 0xD1B54A32D192ED03ULL;
  x = (x ^ (x >> 33)) * 0xFF51AFD7ED558CCDULL;
  x = (x ^ (x >> 33)) * 0xC4CEB9FE1A85EC53ULL;
  return x ^ (x >> 33);
}

inline uint64_t RotL(uint64_t x, int r) { return (x << r) | (x >> (64 - r)); }

// ---------------------------------------------------------------------------
// AVX-512 Exponent-Aligned Lossless Byte-Plane Split / Join (FP32 & BF16)
// ---------------------------------------------------------------------------
// FP32 u = [S:1 | E:8 | M_hi:7 | M_mid:8 | M_lo:8]
//   p3 = E[7:0]                   (sign-invariant exponent -> ZSTD level 1)
//   p2 = {S, M_hi[6:0]}           (top mantissa + sign -> AllZero / LZ4 / raw)
//   p1 = M_mid[7:0]               (0x00 on BF16-origin FP32!)
//   p0 = M_lo[7:0]                (0x00 on BF16-origin FP32!)
void SplitFp32Planes(const uint32_t* src, size_t n, uint8_t* p0, uint8_t* p1,
                     uint8_t* p2, uint8_t* p3) {
  size_t i = 0;
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VBMI__)
  alignas(64) uint8_t idx_bytes[64];
  for (int k = 0; k < 16; ++k) {
    idx_bytes[0 + k] = static_cast<uint8_t>(k * 4 + 0);
    idx_bytes[16 + k] = static_cast<uint8_t>(k * 4 + 1);
    idx_bytes[32 + k] = static_cast<uint8_t>(k * 4 + 2);
    idx_bytes[48 + k] = static_cast<uint8_t>(k * 4 + 3);
  }
  const __m512i vidx = _mm512_load_si512(idx_bytes);
  const __m512i mask_exp = _mm512_set1_epi32(0x7F800000);
  const __m512i mask_sgn = _mm512_set1_epi32(static_cast<int>(0x80000000U));
  const __m512i mask_low23 = _mm512_set1_epi32(0x007FFFFF);
  for (; i + 16 <= n; i += 16) {
    __m512i v = _mm512_loadu_si512(src + i);
    __m512i e_hi = _mm512_slli_epi32(_mm512_and_si512(v, mask_exp), 1);
    __m512i s_b23 = _mm512_srli_epi32(_mm512_and_si512(v, mask_sgn), 8);
    __m512i lo = _mm512_and_si512(v, mask_low23);
    __m512i t = _mm512_or_si512(_mm512_or_si512(e_hi, s_b23), lo);
    __m512i s = _mm512_permutexvar_epi8(vidx, t);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(p0 + i),
                     _mm512_extracti32x4_epi32(s, 0));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(p1 + i),
                     _mm512_extracti32x4_epi32(s, 1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(p2 + i),
                     _mm512_extracti32x4_epi32(s, 2));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(p3 + i),
                     _mm512_extracti32x4_epi32(s, 3));
  }
#endif
  for (; i < n; ++i) {
    const uint32_t u = src[i];
    p0[i] = static_cast<uint8_t>(u & 0xFFU);
    p1[i] = static_cast<uint8_t>((u >> 8) & 0xFFU);
    p2[i] = static_cast<uint8_t>(((u >> 16) & 0x7FU) | ((u >> 24) & 0x80U));
    p3[i] = static_cast<uint8_t>((u >> 23) & 0xFFU);
  }
}

void JoinFp32Planes(const uint8_t* p0, const uint8_t* p1, const uint8_t* p2,
                    const uint8_t* p3, size_t n, uint32_t* dst) {
  size_t i = 0;
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VBMI__)
  alignas(64) uint8_t idx_bytes[64];
  for (int k = 0; k < 16; ++k) {
    idx_bytes[k * 4 + 0] = static_cast<uint8_t>(0 + k);
    idx_bytes[k * 4 + 1] = static_cast<uint8_t>(16 + k);
    idx_bytes[k * 4 + 2] = static_cast<uint8_t>(32 + k);
    idx_bytes[k * 4 + 3] = static_cast<uint8_t>(48 + k);
  }
  const __m512i vidx = _mm512_load_si512(idx_bytes);
  const __m512i mask_exp_hi = _mm512_set1_epi32(static_cast<int>(0xFF000000U));
  const __m512i mask_s23 = _mm512_set1_epi32(0x00800000);
  const __m512i mask_low23 = _mm512_set1_epi32(0x007FFFFF);
  for (; i + 16 <= n; i += 16) {
    __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + i));
    __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p1 + i));
    __m128i a2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p2 + i));
    __m128i a3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p3 + i));
    __m512i v = _mm512_castsi128_si512(a0);
    v = _mm512_inserti32x4(v, a1, 1);
    v = _mm512_inserti32x4(v, a2, 2);
    v = _mm512_inserti32x4(v, a3, 3);
    v = _mm512_permutexvar_epi8(vidx, v);
    __m512i e = _mm512_srli_epi32(_mm512_and_si512(v, mask_exp_hi), 1);
    __m512i s = _mm512_slli_epi32(_mm512_and_si512(v, mask_s23), 8);
    __m512i lo = _mm512_and_si512(v, mask_low23);
    _mm512_storeu_si512(dst + i, _mm512_or_si512(_mm512_or_si512(e, s), lo));
  }
#endif
  for (; i < n; ++i) {
    dst[i] = static_cast<uint32_t>(p0[i]) |
             (static_cast<uint32_t>(p1[i]) << 8) |
             (static_cast<uint32_t>(p2[i] & 0x7FU) << 16) |
             (static_cast<uint32_t>(p3[i]) << 23) |
             (static_cast<uint32_t>(p2[i] & 0x80U) << 24);
  }
}

// BF16 u = [S:1 | E:8 | M:7] -> p1 = E[7:0], p0 = {S, M[6:0]}
void SplitBf16Planes(const uint16_t* src, size_t n, uint8_t* p0, uint8_t* p1) {
  size_t i = 0;
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VBMI__)
  alignas(64) uint8_t idx_bytes[64];
  for (int k = 0; k < 32; ++k) {
    idx_bytes[k] = static_cast<uint8_t>(k * 2 + 0);
    idx_bytes[32 + k] = static_cast<uint8_t>(k * 2 + 1);
  }
  const __m512i vidx = _mm512_load_si512(idx_bytes);
  const __m512i mask_exp = _mm512_set1_epi16(0x7F80);
  const __m512i mask_sgn = _mm512_set1_epi16(static_cast<short>(0x8000));
  const __m512i mask_m7 = _mm512_set1_epi16(0x007F);
  for (; i + 32 <= n; i += 32) {
    __m512i v = _mm512_loadu_si512(src + i);
    __m512i e_hi = _mm512_slli_epi16(_mm512_and_si512(v, mask_exp), 1);
    __m512i s_b7 = _mm512_srli_epi16(_mm512_and_si512(v, mask_sgn), 8);
    __m512i m7 = _mm512_and_si512(v, mask_m7);
    __m512i t = _mm512_or_si512(_mm512_or_si512(e_hi, s_b7), m7);
    __m512i s = _mm512_permutexvar_epi8(vidx, t);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + i),
                        _mm512_extracti64x4_epi64(s, 0));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + i),
                        _mm512_extracti64x4_epi64(s, 1));
  }
#endif
  for (; i < n; ++i) {
    const uint16_t u = src[i];
    p0[i] = static_cast<uint8_t>((u & 0x7FU) | ((u >> 8) & 0x80U));
    p1[i] = static_cast<uint8_t>((u >> 7) & 0xFFU);
  }
}

void JoinBf16Planes(const uint8_t* p0, const uint8_t* p1, size_t n,
                    uint16_t* dst) {
  size_t i = 0;
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VBMI__)
  alignas(64) uint8_t idx_bytes[64];
  for (int k = 0; k < 32; ++k) {
    idx_bytes[k * 2 + 0] = static_cast<uint8_t>(k);
    idx_bytes[k * 2 + 1] = static_cast<uint8_t>(32 + k);
  }
  const __m512i vidx = _mm512_load_si512(idx_bytes);
  const __m512i mask_exp_hi = _mm512_set1_epi16(static_cast<short>(0xFF00));
  const __m512i mask_s7 = _mm512_set1_epi16(0x0080);
  const __m512i mask_m7 = _mm512_set1_epi16(0x007F);
  for (; i + 32 <= n; i += 32) {
    __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + i));
    __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + i));
    __m512i v = _mm512_castsi256_si512(a0);
    v = _mm512_inserti64x4(v, a1, 1);
    v = _mm512_permutexvar_epi8(vidx, v);
    __m512i e = _mm512_srli_epi16(_mm512_and_si512(v, mask_exp_hi), 1);
    __m512i s = _mm512_slli_epi16(_mm512_and_si512(v, mask_s7), 8);
    __m512i m7 = _mm512_and_si512(v, mask_m7);
    _mm512_storeu_si512(dst + i, _mm512_or_si512(_mm512_or_si512(e, s), m7));
  }
#endif
  for (; i < n; ++i) {
    dst[i] = static_cast<uint16_t>((static_cast<uint16_t>(p0[i] & 0x80U) << 8) |
                                   (static_cast<uint16_t>(p1[i]) << 7) |
                                   static_cast<uint16_t>(p0[i] & 0x7FU));
  }
}

bool PlaneAllZero(const uint8_t* p, size_t n) {
  size_t i = 0;
#if defined(__AVX512F__)
  __m512i acc = _mm512_setzero_si512();
  for (; i + 64 <= n; i += 64) {
    acc = _mm512_or_si512(acc, _mm512_loadu_si512(p + i));
  }
  if (_mm512_test_epi64_mask(acc, acc) != 0) return false;
#endif
  for (; i < n; ++i) {
    if (p[i] != 0) return false;
  }
  return true;
}

// Plane compression modes stored in GdpCompressedHeader::plane_modes[k]:
//   0 = raw uncompressed
//   1 = LZ4 fast per-slice
//   2 = all-zero (0 stored bytes!)
//   3 = ZSTD level 1 per-slice (used for exponent plane)
struct GdpCompressedHeader {
  uint32_t magic;
  uint8_t codec;         // 1 = FP32 4-plane, 2 = BF16 2-plane
  uint8_t n_planes;
  uint8_t n_slices;
  uint8_t reserved0;
  uint8_t plane_modes[4];
  uint32_t raw_crc32c;
  uint64_t raw_bytes;
};
static_assert(sizeof(GdpCompressedHeader) == 24, "GdpCompressedHeader size");

struct SpillRecordHeader {
  uint32_t magic;
  uint32_t version;
  uint64_t node_id;
  uint64_t raw_gdp_bytes;
  uint64_t stored_gdp_bytes;
  uint32_t gdp_codec;
  uint32_t gdp_precision;
  uint32_t payload_crc32;
  uint32_t dsa_handle_count;
  uint64_t hot_tail_bytes;
  uint64_t idx_tail_bytes;
  uint32_t record_crc32;
  uint32_t reserved;
};
static_assert(sizeof(SpillRecordHeader) == 72, "SpillRecordHeader size");

template <typename Fn>
void RunSlices(uint32_t n_slices, Fn&& fn) {
  if (n_slices <= 1U) {
    fn(0U);
    return;
  }
  std::vector<std::thread> threads;
  threads.reserve(n_slices - 1U);
  for (uint32_t s = 1U; s < n_slices; ++s) {
    threads.emplace_back([&fn, s]() { fn(s); });
  }
  fn(0U);
  for (auto& t : threads) {
    if (t.joinable()) t.join();
  }
}

void SliceBounds(size_t total_elems, uint32_t n_slices, uint32_t s,
                 size_t align_elems, size_t* out_a, size_t* out_b) {
  const size_t mask = align_elems - 1U;
  size_t a = ((total_elems * s) / n_slices) & ~mask;
  size_t b = (s + 1U == n_slices)
                 ? total_elems
                 : (((total_elems * (s + 1U)) / n_slices) & ~mask);
  if (b < a) b = a;
  *out_a = a;
  *out_b = b;
}

}  // namespace

// ---------------------------------------------------------------------------
// Public Hash128, CRC32C, and Lossless GDP Codec Functions
// ---------------------------------------------------------------------------

Hash128 ComputeChunkHash128(Hash128 parent_hash, const int32_t* tokens,
                            uint32_t count) {
  uint64_t h0 = parent_hash.lo ^ 0x243F6A8885A308D3ULL;
  uint64_t h1 = parent_hash.hi ^ 0x13198A2E03707344ULL;
  h0 = Mix64A(h0 ^ static_cast<uint64_t>(count));
  h1 = Mix64B(h1 ^ (static_cast<uint64_t>(count) * 0x9E3779B97F4A7C15ULL));

  for (uint32_t i = 0; i < count; ++i) {
    const uint64_t v = static_cast<uint32_t>(tokens[i]);
    const uint64_t pos = static_cast<uint64_t>(i) + 1ULL;
    h0 = Mix64A(h0 ^ (v + pos * 0x9E3779B97F4A7C15ULL));
    h1 = Mix64B(RotL(h1, 19) ^ (v * 0xBF58476D1CE4E5B9ULL + pos));
    h0 ^= RotL(h1, 27);
    h1 ^= RotL(h0, 31);
  }
  return {h0, h1};
}

uint32_t ComputeRadixCrc32(const void* data, size_t len, uint32_t seed) {
  const auto* p = static_cast<const uint8_t*>(data);
  uint32_t crc = ~seed;
#if defined(__SSE4_2__)
  uint64_t crc64 = crc;
  size_t i = 0;
  for (; i + 8 <= len; i += 8) {
    uint64_t v = 0;
    std::memcpy(&v, p + i, sizeof(v));
    crc64 = _mm_crc32_u64(crc64, v);
  }
  crc = static_cast<uint32_t>(crc64);
  for (; i < len; ++i) {
    crc = _mm_crc32_u8(crc, p[i]);
  }
  return ~crc;
#else
  static uint32_t table[256];
  static bool initialized = false;
  if (!initialized) {
    for (uint32_t i = 0; i < 256; ++i) {
      uint32_t c = i;
      for (int k = 0; k < 8; ++k) {
        c = (c & 1U) ? (0x82F63B78U ^ (c >> 1)) : (c >> 1);
      }
      table[i] = c;
    }
    initialized = true;
  }
  for (size_t i = 0; i < len; ++i) {
    crc = table[(crc ^ p[i]) & 0xFFU] ^ (crc >> 8);
  }
  return ~crc;
#endif
}

int CompressGdpStateExact(const uint8_t* raw_data, uint64_t raw_bytes,
                          RadixCompressionMode mode, uint32_t gdp_precision,
                          uint32_t n_threads, std::vector<uint8_t>* out_blob,
                          uint8_t* out_codec_used, double* out_ms) {
  if (!out_blob || !out_codec_used) return -EINVAL;
  const auto t0 = Clock::now();
  *out_codec_used = 0;

  if (raw_bytes == 0 || !raw_data || mode == RadixCompressionMode::kNone) {
    out_blob->clear();
    if (raw_data && raw_bytes > 0) {
      out_blob->resize(static_cast<size_t>(raw_bytes));
      std::memcpy(out_blob->data(), raw_data, static_cast<size_t>(raw_bytes));
    }
    if (out_ms) {
      *out_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    }
    return 0;
  }

  uint8_t chosen = 0;
  if (mode == RadixCompressionMode::kFp32PlaneZstdLz4) {
    chosen = ((raw_bytes % 4ULL) == 0ULL && raw_bytes >= 256ULL) ? 1U : 0U;
  } else if (mode == RadixCompressionMode::kBf16PlaneZstdLz4) {
    chosen = ((raw_bytes % 2ULL) == 0ULL && raw_bytes >= 256ULL) ? 2U : 0U;
  } else if (mode == RadixCompressionMode::kAuto) {
    if (gdp_precision == 2U && (raw_bytes % 2ULL) == 0ULL && raw_bytes >= 256ULL) {
      chosen = 2U;
    } else if ((raw_bytes % 4ULL) == 0ULL && raw_bytes >= 256ULL) {
      chosen = 1U;
    } else if ((raw_bytes % 2ULL) == 0ULL && raw_bytes >= 256ULL) {
      chosen = 2U;
    }
  }

  if (chosen == 0U) {
    out_blob->resize(static_cast<size_t>(raw_bytes));
    std::memcpy(out_blob->data(), raw_data, static_cast<size_t>(raw_bytes));
    if (out_ms) {
      *out_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    }
    return 0;
  }

  const uint8_t n_planes = (chosen == 1U) ? 4U : 2U;
  const size_t elem_size = (chosen == 1U) ? 4U : 2U;
  const size_t n_elems = static_cast<size_t>(raw_bytes / elem_size);
  const size_t align_elems = (chosen == 1U) ? 16U : 32U;
  uint32_t n_slices = (raw_bytes >= 2ULL * 1024ULL * 1024ULL)
                          ? std::clamp(n_threads, 1U, 8U)
                          : 1U;
  if (n_elems < align_elems * n_slices * 2U) n_slices = 1U;

  std::vector<uint8_t> planes(static_cast<size_t>(raw_bytes));
  uint8_t* p[4] = {nullptr, nullptr, nullptr, nullptr};
  for (uint8_t k = 0; k < n_planes; ++k) {
    p[k] = planes.data() + static_cast<size_t>(k) * n_elems;
  }

  RunSlices(n_slices, [&](uint32_t s) {
    size_t a = 0, b = 0;
    SliceBounds(n_elems, n_slices, s, align_elems, &a, &b);
    if (chosen == 1U) {
      SplitFp32Planes(reinterpret_cast<const uint32_t*>(raw_data) + a, b - a,
                      p[0] + a, p[1] + a, p[2] + a, p[3] + a);
    } else {
      SplitBf16Planes(reinterpret_cast<const uint16_t*>(raw_data) + a, b - a,
                      p[0] + a, p[1] + a);
    }
  });

  uint8_t plane_modes[4] = {0, 0, 0, 0};
  const uint8_t exp_plane = n_planes - 1U;
  for (uint8_t k = 0; k < n_planes; ++k) {
    if (PlaneAllZero(p[k], n_elems)) {
      plane_modes[k] = 2U;  // all-zero
    } else if (k == exp_plane) {
      plane_modes[k] = 3U;  // exponent plane -> ZSTD level 1
    } else {
      // Quick 64 KiB probe with LZ4 to skip compressing incompressible mantissas!
      const size_t probe_len = std::min<size_t>(65536U, n_elems);
      const size_t probe_off =
          (n_elems > probe_len) ? (n_elems / 2U - probe_len / 2U) : 0U;
      std::vector<char> tmp(static_cast<size_t>(
          LZ4_compressBound(static_cast<int>(probe_len))));
      const int pr = LZ4_compress_fast(
          reinterpret_cast<const char*>(p[k] + probe_off), tmp.data(),
          static_cast<int>(probe_len), static_cast<int>(tmp.size()), 4);
      plane_modes[k] =
          (pr > 0 && static_cast<size_t>(pr) < (probe_len * 96U) / 100U) ? 1U
                                                                         : 0U;
    }
  }

  std::vector<std::vector<uint8_t>> slice_out(
      static_cast<size_t>(n_planes) * n_slices);

  RunSlices(n_slices, [&](uint32_t s) {
    size_t a = 0, b = 0;
    SliceBounds(n_elems, n_slices, s, align_elems, &a, &b);
    const size_t len = b - a;
    for (uint8_t k = 0; k < n_planes; ++k) {
      auto& dst = slice_out[static_cast<size_t>(k) * n_slices + s];
      if (plane_modes[k] == 2U || len == 0) {
        continue;
      } else if (plane_modes[k] == 0U) {
        dst.assign(p[k] + a, p[k] + b);
      } else if (plane_modes[k] == 1U) {
        const int cap = LZ4_compressBound(static_cast<int>(len));
        dst.resize(static_cast<size_t>(cap));
        const int r = LZ4_compress_fast(
            reinterpret_cast<const char*>(p[k] + a),
            reinterpret_cast<char*>(dst.data()), static_cast<int>(len), cap, 2);
        if (r > 0 && static_cast<size_t>(r) < len) {
          dst.resize(static_cast<size_t>(r));
        } else {
          dst.assign(p[k] + a, p[k] + b);
        }
      } else if (plane_modes[k] == 3U) {
        const size_t cap = ZSTD_compressBound(len);
        dst.resize(cap);
        const size_t r = ZSTD_compress(dst.data(), cap, p[k] + a, len, 1);
        if (!ZSTD_isError(r) && r < len) {
          dst.resize(r);
        } else {
          dst.assign(p[k] + a, p[k] + b);
        }
      }
    }
  });

  const size_t table_bytes =
      static_cast<size_t>(n_planes) * n_slices * sizeof(uint32_t);
  size_t total_out = sizeof(GdpCompressedHeader) + table_bytes;
  for (const auto& sv : slice_out) total_out += sv.size();

  // Zero-expansion guarantee: fall back to raw if compressed is not strictly smaller!
  if (total_out >= static_cast<size_t>(raw_bytes)) {
    out_blob->resize(static_cast<size_t>(raw_bytes));
    std::memcpy(out_blob->data(), raw_data, static_cast<size_t>(raw_bytes));
    *out_codec_used = 0U;
    if (out_ms) {
      *out_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    }
    return 0;
  }

  GdpCompressedHeader hdr{};
  hdr.magic = kGdpCodecMagic;
  hdr.codec = chosen;
  hdr.n_planes = n_planes;
  hdr.n_slices = static_cast<uint8_t>(n_slices);
  hdr.reserved0 = 0;
  for (int k = 0; k < 4; ++k) hdr.plane_modes[k] = plane_modes[k];
  hdr.raw_crc32c = ComputeRadixCrc32(raw_data, static_cast<size_t>(raw_bytes));
  hdr.raw_bytes = raw_bytes;

  out_blob->resize(total_out);
  uint8_t* wptr = out_blob->data();
  std::memcpy(wptr, &hdr, sizeof(hdr));
  wptr += sizeof(hdr);

  for (const auto& sv : slice_out) {
    const uint32_t sz = static_cast<uint32_t>(sv.size());
    std::memcpy(wptr, &sz, sizeof(sz));
    wptr += sizeof(sz);
  }
  for (const auto& sv : slice_out) {
    if (!sv.empty()) {
      std::memcpy(wptr, sv.data(), sv.size());
      wptr += sv.size();
    }
  }

  *out_codec_used = chosen;
  if (out_ms) {
    *out_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  }
  return 0;
}

int DecompressGdpStateExact(const uint8_t* blob_data, size_t blob_bytes,
                            uint8_t codec_used, uint32_t n_threads,
                            uint8_t* out_raw, uint64_t out_capacity,
                            uint64_t* out_raw_bytes, double* out_ms) {
  const auto t0 = Clock::now();
  if (codec_used == 0U) {
    if (out_raw_bytes) *out_raw_bytes = blob_bytes;
    if (blob_bytes > 0) {
      if (!blob_data || !out_raw || out_capacity < blob_bytes) return -ENOBUFS;
      std::memcpy(out_raw, blob_data, blob_bytes);
    }
    if (out_ms) {
      *out_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    }
    return 0;
  }

  if (!blob_data || blob_bytes < sizeof(GdpCompressedHeader)) return -EINVAL;
  GdpCompressedHeader hdr{};
  std::memcpy(&hdr, blob_data, sizeof(hdr));
  if (hdr.magic != kGdpCodecMagic || hdr.codec != codec_used ||
      (hdr.codec != 1U && hdr.codec != 2U) || hdr.n_slices == 0 ||
      hdr.n_slices > 8U) {
    return -EBADMSG;
  }
  const uint8_t expected_planes = (hdr.codec == 1U) ? 4U : 2U;
  if (hdr.n_planes != expected_planes) return -EBADMSG;
  if (out_raw_bytes) *out_raw_bytes = hdr.raw_bytes;
  if (out_capacity < hdr.raw_bytes || !out_raw) return -ENOBUFS;

  const size_t n_entries = static_cast<size_t>(hdr.n_planes) * hdr.n_slices;
  const size_t table_bytes = n_entries * sizeof(uint32_t);
  if (sizeof(hdr) + table_bytes > blob_bytes) return -EBADMSG;

  std::vector<uint32_t> slice_sizes(n_entries);
  std::memcpy(slice_sizes.data(), blob_data + sizeof(hdr), table_bytes);

  std::vector<size_t> slice_offs(n_entries);
  size_t cur_off = sizeof(hdr) + table_bytes;
  for (size_t i = 0; i < n_entries; ++i) {
    slice_offs[i] = cur_off;
    cur_off += slice_sizes[i];
  }
  if (cur_off != blob_bytes) return -EBADMSG;

  const size_t elem_size = (hdr.codec == 1U) ? 4U : 2U;
  const size_t n_elems = static_cast<size_t>(hdr.raw_bytes / elem_size);
  const size_t align_elems = (hdr.codec == 1U) ? 16U : 32U;
  const uint32_t run_slices =
      (n_threads <= 1U) ? 1U : static_cast<uint32_t>(hdr.n_slices);

  std::atomic<int> err{0};

  auto decode_one_slice = [&](uint32_t s) {
    if (err.load(std::memory_order_relaxed) != 0) return;
    size_t a = 0, b = 0;
    SliceBounds(n_elems, hdr.n_slices, s, align_elems, &a, &b);
    const size_t len = b - a;
    if (len == 0) return;

    // Decode directly into compact per-slice plane scratch (stays L2-cache hot!)
    // and avoid allocating a full 30 MiB intermediate plane buffer!
    std::vector<uint8_t> scratch[4];
    const uint8_t* ptrs[4] = {nullptr, nullptr, nullptr, nullptr};

    for (uint8_t k = 0; k < hdr.n_planes; ++k) {
      const size_t idx = static_cast<size_t>(k) * hdr.n_slices + s;
      const uint32_t csz = slice_sizes[idx];
      const uint8_t* cptr = blob_data + slice_offs[idx];
      const uint8_t pmode = hdr.plane_modes[k];

      if (pmode == 2U) {
        scratch[k].assign(len, 0U);
        ptrs[k] = scratch[k].data();
      } else if (csz == len) {
        // Zero-copy direct pointer into raw slice!
        ptrs[k] = cptr;
      } else if (pmode == 1U) {
        scratch[k].resize(len);
        const int r = LZ4_decompress_safe(
            reinterpret_cast<const char*>(cptr),
            reinterpret_cast<char*>(scratch[k].data()), static_cast<int>(csz),
            static_cast<int>(len));
        if (r != static_cast<int>(len)) {
          err.store(-EIO, std::memory_order_relaxed);
          return;
        }
        ptrs[k] = scratch[k].data();
      } else if (pmode == 3U) {
        scratch[k].resize(len);
        const size_t r = ZSTD_decompress(scratch[k].data(), len, cptr, csz);
        if (ZSTD_isError(r) || r != len) {
          err.store(-EIO, std::memory_order_relaxed);
          return;
        }
        ptrs[k] = scratch[k].data();
      } else {
        err.store(-EBADMSG, std::memory_order_relaxed);
        return;
      }
    }

    if (hdr.codec == 1U) {
      JoinFp32Planes(ptrs[0], ptrs[1], ptrs[2], ptrs[3], len,
                     reinterpret_cast<uint32_t*>(out_raw) + a);
    } else {
      JoinBf16Planes(ptrs[0], ptrs[1], len,
                     reinterpret_cast<uint16_t*>(out_raw) + a);
    }
  };

  if (run_slices <= 1U) {
    for (uint32_t s = 0; s < hdr.n_slices; ++s) decode_one_slice(s);
  } else {
    RunSlices(hdr.n_slices, decode_one_slice);
  }

  if (err.load() != 0) return err.load();
  if (out_ms) {
    *out_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  }
  return 0;
}

// ---------------------------------------------------------------------------
// Transparent O_DIRECT io_uring SSD Spill Store (4K-aligned + Free-List)
// ---------------------------------------------------------------------------
struct RadixPrefixCache::SpillStore {
  int fd = -1;
  std::unique_ptr<io_uring> ring;
  bool ring_init = false;
  bool use_o_direct = true;
  uint64_t max_bytes = 0;
  uint64_t tail_offset = 0;
  std::vector<std::pair<uint64_t, uint64_t>> free_extents;  // (offset, len)

  SpillStore() : ring(std::make_unique<io_uring>()) {}
  ~SpillStore() { Close(); }

  int Open(const std::string& path, uint64_t max_spill_bytes, bool o_direct) {
    Close();
    if (path.empty() || max_spill_bytes < kAlign4K) return -EINVAL;

    int flags = O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC;
    if (o_direct) flags |= O_DIRECT;
    fd = ::open(path.c_str(), flags, 0600);
    if (fd < 0 && o_direct && (errno == EINVAL || errno == EOPNOTSUPP)) {
      o_direct = false;
      fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    }
    if (fd < 0) return -errno;

    io_uring_params params{};
    params.flags = uring_setup_flags(IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_COOP_TASKRUN);
    int rc = io_uring_queue_init_params(32U, ring.get(), &params);
    if (rc < 0) {
      std::memset(&params, 0, sizeof(params));
      rc = io_uring_queue_init_params(32U, ring.get(), &params);
    }
    if (rc < 0) {
      ::close(fd);
      fd = -1;
      return rc;
    }
    ring_init = true;
    use_o_direct = o_direct;
    max_bytes = AlignUp4K(max_spill_bytes);
    tail_offset = 0;
    free_extents.clear();
    return 0;
  }

  void Close() {
    if (ring_init) {
      io_uring_queue_exit(ring.get());
      ring_init = false;
    }
    if (fd >= 0) {
      ::close(fd);
      fd = -1;
    }
    tail_offset = 0;
    free_extents.clear();
  }

  bool IsOpen() const { return fd >= 0 && ring_init; }

  void ResetAllocator() {
    tail_offset = 0;
    free_extents.clear();
  }

  bool AllocExtent(uint64_t len_4k, uint64_t* out_off) {
    const uint64_t need = AlignUp4K(len_4k);
    for (size_t i = 0; i < free_extents.size(); ++i) {
      if (free_extents[i].second >= need) {
        *out_off = free_extents[i].first;
        if (free_extents[i].second == need) {
          free_extents.erase(free_extents.begin() + static_cast<ptrdiff_t>(i));
        } else {
          free_extents[i].first += need;
          free_extents[i].second -= need;
        }
        return true;
      }
    }
    if (tail_offset + need > max_bytes) return false;
    *out_off = tail_offset;
    tail_offset += need;
    return true;
  }

  void FreeExtent(uint64_t off, uint64_t len_4k) {
    const uint64_t len = AlignUp4K(len_4k);
    if (len == 0) return;
    free_extents.emplace_back(off, len);
    std::sort(free_extents.begin(), free_extents.end());
    std::vector<std::pair<uint64_t, uint64_t>> merged;
    merged.reserve(free_extents.size());
    for (const auto& e : free_extents) {
      if (!merged.empty() && merged.back().first + merged.back().second == e.first) {
        merged.back().second += e.second;
      } else {
        merged.push_back(e);
      }
    }
    // Trim tail if freed extent touches end-of-file cursor!
    while (!merged.empty() &&
           merged.back().first + merged.back().second == tail_offset) {
      tail_offset = merged.back().first;
      merged.pop_back();
    }
    free_extents.swap(merged);
  }

  int IoChunkedAligned(bool is_write, uint64_t file_offset, void* aligned_buf,
                       uint64_t len_4k) {
    if (!IsOpen()) return -EBADF;
    auto* base = static_cast<uint8_t*>(aligned_buf);
    uint64_t done_sub = 0;
    uint32_t in_flight = 0;
    int first_err = 0;

    while (done_sub < len_4k || in_flight > 0) {
      uint32_t sub = 0;
      while (done_sub < len_4k && in_flight < kSpillIoQd) {
        io_uring_sqe* sqe = io_uring_get_sqe(ring.get());
        if (!sqe) break;
        const uint64_t chunk = std::min(len_4k - done_sub, kSpillIoChunkBytes);
        if (is_write) {
          io_uring_prep_write(sqe, fd, base + done_sub,
                              static_cast<unsigned>(chunk),
                              file_offset + done_sub);
        } else {
          io_uring_prep_read(sqe, fd, base + done_sub,
                             static_cast<unsigned>(chunk),
                             file_offset + done_sub);
        }
        io_uring_sqe_set_data64(sqe, chunk);
        done_sub += chunk;
        in_flight++;
        sub++;
      }
      int rc = 0;
      if (sub > 0) {
        rc = io_uring_submit_and_wait(ring.get(), 1);
      } else if (in_flight > 0) {
        io_uring_cqe* dummy = nullptr;
        rc = io_uring_wait_cqe(ring.get(), &dummy);
      }
      if (rc < 0) return rc;

      unsigned head = 0;
      unsigned reaped = 0;
      io_uring_cqe* cqe = nullptr;
      io_uring_for_each_cqe(ring.get(), head, cqe) {
        const uint64_t expected = io_uring_cqe_get_data64(cqe);
        if (cqe->res < 0 && first_err == 0) {
          first_err = cqe->res;
        } else if (static_cast<uint64_t>(cqe->res) != expected &&
                   first_err == 0) {
          first_err = -EIO;
        }
        reaped++;
      }
      if (reaped > 0) {
        io_uring_cq_advance(ring.get(), reaped);
        in_flight = (in_flight >= reaped) ? (in_flight - reaped) : 0;
      }
    }
    return first_err;
  }
};

// ---------------------------------------------------------------------------
// RadixPrefixCache Implementation
// ---------------------------------------------------------------------------

RadixPrefixCache::RadixPrefixCache(const RadixPrefixConfig& config)
    : cfg_(config), spill_store_(std::make_unique<SpillStore>()) {
  if (cfg_.chunk_tokens == 0) cfg_.chunk_tokens = 512;
  if (cfg_.codec_threads == 0) cfg_.codec_threads = 8;
  Clear();
  if (!cfg_.spill_path.empty()) {
    OpenSpillBacking(cfg_.spill_path, cfg_.max_spill_bytes,
                     cfg_.spill_use_o_direct);
  }
}

RadixPrefixCache::~RadixPrefixCache() { CloseSpillBacking(); }

int RadixPrefixCache::OpenSpillBacking(const std::string& path,
                                       uint64_t max_spill_bytes,
                                       bool use_o_direct) {
  cfg_.spill_path = path;
  cfg_.max_spill_bytes = max_spill_bytes;
  cfg_.spill_use_o_direct = use_o_direct;
  return spill_store_->Open(path, max_spill_bytes, use_o_direct);
}

void RadixPrefixCache::CloseSpillBacking() {
  if (spill_store_) spill_store_->Close();
}

bool RadixPrefixCache::HasSpillBacking() const {
  return spill_store_ && spill_store_->IsOpen();
}

void RadixPrefixCache::Clear() {
  // Release all KV page refcounts cleanly so callback observes zero leaks!
  if (!kv_refs_.empty()) {
    for (const auto& kv : kv_refs_) {
      if (kv.second.refcount > 0) {
        stats_.kv_pages_freed++;
        if (kv_free_cb_) kv_free_cb_(kv.second.sample);
      }
    }
    kv_refs_.clear();
  }
  total_kv_refs_ = 0;

  hot_nodes_.clear();
  spilled_nodes_.clear();
  id_index_.clear();
  if (spill_store_ && spill_store_->IsOpen()) {
    spill_store_->ResetAllocator();
  }

  root_ = std::make_unique<RadixNode>();
  root_->id = 0;
  root_->parent = nullptr;
  root_->prefix_tokens = 0;
  root_->num_blocks = 0;
  root_->prefix_hash = {0x6A09E667F3BCC908ULL, 0xBB67AE8584CAA73BULL};
  root_->accounted_node_bytes = sizeof(RadixNode);
  next_node_id_ = 1;
  access_clock_ = 0;

  stats_ = RadixPrefixStats{};
  stats_.total_nodes = 1;
  stats_.resident_bytes = root_->accounted_node_bytes;
  stats_.peak_resident_bytes = stats_.resident_bytes;
}

uint64_t RadixPrefixCache::ComputeNodeOverheadBytes(const RadixNode* n) const {
  return sizeof(RadixNode) + n->edge_tokens.capacity() * sizeof(int32_t) +
         n->block_hashes.capacity() * sizeof(Hash128);
}

uint64_t RadixPrefixCache::ComputeRamPayloadBytes(const RadixNode* n) const {
  uint64_t total = 0;
  if (n->gdp_blob) total += n->gdp_blob->data.capacity();
  total += n->dsa_handles.capacity() * sizeof(DsaPageHandle);
  total += n->dsa_hot_tail_kv.capacity();
  total += n->indexer_tail.capacity();
  return total;
}

uint32_t RadixPrefixCache::ComputeFullPayloadCrc(
    const uint8_t* raw_gdp, uint64_t raw_gdp_bytes,
    const DsaPageHandle* handles, uint32_t handle_count,
    const uint8_t* hot_tail, uint64_t hot_bytes, const uint8_t* idx_tail,
    uint64_t idx_bytes) const {
  uint32_t crc = 0;
  if (raw_gdp && raw_gdp_bytes > 0) {
    crc = ComputeRadixCrc32(raw_gdp, static_cast<size_t>(raw_gdp_bytes), crc);
  }
  if (handles && handle_count > 0) {
    crc = ComputeRadixCrc32(
        handles, static_cast<size_t>(handle_count) * sizeof(DsaPageHandle), crc);
  }
  if (hot_tail && hot_bytes > 0) {
    crc = ComputeRadixCrc32(hot_tail, static_cast<size_t>(hot_bytes), crc);
  }
  if (idx_tail && idx_bytes > 0) {
    crc = ComputeRadixCrc32(idx_tail, static_cast<size_t>(idx_bytes), crc);
  }
  return crc;
}

void RadixPrefixCache::IncKvRefs(const std::vector<DsaPageHandle>& handles) {
  for (const auto& h : handles) {
    const KvPageRefKey key{h.layer_id, h.ssd_offset};
    auto& entry = kv_refs_[key];
    if (entry.refcount == 0) entry.sample = h;
    entry.refcount++;
    total_kv_refs_++;
  }
}

void RadixPrefixCache::DecKvRefs(const std::vector<DsaPageHandle>& handles) {
  for (const auto& h : handles) {
    const KvPageRefKey key{h.layer_id, h.ssd_offset};
    auto it = kv_refs_.find(key);
    if (it == kv_refs_.end()) continue;
    if (it->second.refcount > 0) {
      it->second.refcount--;
      if (total_kv_refs_ > 0) total_kv_refs_--;
    }
    if (it->second.refcount == 0) {
      DsaPageHandle freed = it->second.sample;
      kv_refs_.erase(it);
      stats_.kv_pages_freed++;
      if (kv_free_cb_) kv_free_cb_(freed);
    }
  }
}

uint32_t RadixPrefixCache::GetKvPageRefCount(uint32_t layer_id,
                                             uint64_t ssd_offset) const {
  const KvPageRefKey key{layer_id, ssd_offset};
  auto it = kv_refs_.find(key);
  return (it != kv_refs_.end()) ? it->second.refcount : 0U;
}

void RadixPrefixCache::TouchNode(RadixNode* node, bool is_reuse_hit) {
  if (!node) return;
  ++access_clock_;
  if (is_reuse_hit) {
    const uint64_t age = (access_clock_ > node->last_access_clock)
                             ? (access_clock_ - node->last_access_clock)
                             : 0ULL;
    const double hl = std::max(4.0, static_cast<double>(hot_nodes_.size()) * 0.75);
    node->reuse_score =
        node->reuse_score * std::exp2(-static_cast<double>(age) / hl) + 1.0;
  }
  node->last_access_clock = access_clock_;
}

double RadixPrefixCache::ComputeNodeUtility(const RadixNode* node,
                                            uint32_t pool_size) const {
  if (!node) return 0.0;
  const uint64_t age = (access_clock_ > node->last_access_clock)
                           ? (access_clock_ - node->last_access_clock)
                           : 0ULL;
  const double hl = std::max(4.0, static_cast<double>(pool_size) * 0.75);
  const double eff_reuse =
      node->reuse_score * std::exp2(-static_cast<double>(age) / hl);
  const uint64_t bytes =
      node->has_ram_checkpoint
          ? std::max<uint64_t>(1ULL, node->accounted_payload_bytes)
          : std::max<uint64_t>(1ULL, node->spill_disk_bytes);
  const double ms_saved = (node->prefill_ms_saved > 0.0)
                              ? node->prefill_ms_saved
                              : static_cast<double>(node->prefix_tokens);
  return (ms_saved * eff_reuse) / static_cast<double>(bytes);
}

RadixPrefixCache::RadixNode* RadixPrefixCache::PickHotVictim(
    const RadixNode* exclude) const {
  RadixNode* best = nullptr;
  double best_util = 0.0;
  const uint32_t n = static_cast<uint32_t>(hot_nodes_.size());

  for (RadixNode* cand : hot_nodes_) {
    if (!cand || cand == exclude || cand->pinned || !cand->has_ram_checkpoint) {
      continue;
    }
    if (cfg_.eviction_policy == RadixEvictionPolicy::kLru) {
      if (!best || cand->last_access_clock < best->last_access_clock) {
        best = cand;
      }
    } else {
      const double u = ComputeNodeUtility(cand, n);
      if (!best || u < best_util - 1e-18 ||
          (std::fabs(u - best_util) <= 1e-18 &&
           cand->last_access_clock < best->last_access_clock)) {
        best = cand;
        best_util = u;
      }
    }
  }
  return best;
}

RadixPrefixCache::RadixNode* RadixPrefixCache::PickSpillVictim(
    const RadixNode* exclude) const {
  RadixNode* best = nullptr;
  double best_util = 0.0;
  const uint32_t n = static_cast<uint32_t>(spilled_nodes_.size());

  for (RadixNode* cand : spilled_nodes_) {
    if (!cand || cand == exclude || cand->pinned || !cand->has_ssd_spill) {
      continue;
    }
    if (cfg_.eviction_policy == RadixEvictionPolicy::kLru) {
      if (!best || cand->last_access_clock < best->last_access_clock) {
        best = cand;
      }
    } else {
      const double u = ComputeNodeUtility(cand, n);
      if (!best || u < best_util - 1e-18 ||
          (std::fabs(u - best_util) <= 1e-18 &&
           cand->last_access_clock < best->last_access_clock)) {
        best = cand;
        best_util = u;
      }
    }
  }
  return best;
}

void RadixPrefixCache::ReleaseRamPayload(RadixNode* node) {
  if (!node || !node->has_ram_checkpoint) return;
  auto it = std::find(hot_nodes_.begin(), hot_nodes_.end(), node);
  if (it != hot_nodes_.end()) hot_nodes_.erase(it);

  if (stats_.resident_bytes >= node->accounted_payload_bytes) {
    stats_.resident_bytes -= node->accounted_payload_bytes;
  } else {
    stats_.resident_bytes = 0;
  }
  if (stats_.raw_gdp_bytes_resident >= node->raw_gdp_bytes) {
    stats_.raw_gdp_bytes_resident -= node->raw_gdp_bytes;
  } else {
    stats_.raw_gdp_bytes_resident = 0;
  }
  if (stats_.stored_gdp_bytes_resident >= node->stored_gdp_bytes) {
    stats_.stored_gdp_bytes_resident -= node->stored_gdp_bytes;
  } else {
    stats_.stored_gdp_bytes_resident = 0;
  }

  node->gdp_blob.reset();
  std::vector<uint8_t>().swap(node->dsa_hot_tail_kv);
  std::vector<uint8_t>().swap(node->indexer_tail);
  // Note: if node is being spilled to SSD, keep compact dsa_handles accounted
  // in node metadata? No - free dsa_handles from RAM when permanently evicted,
  // or keep tiny handle list accounted accurately when spilled!
  if (node->has_ssd_spill) {
    node->accounted_payload_bytes =
        node->dsa_handles.capacity() * sizeof(DsaPageHandle);
    stats_.resident_bytes += node->accounted_payload_bytes;
  } else {
    std::vector<DsaPageHandle>().swap(node->dsa_handles);
    node->accounted_payload_bytes = 0;
  }
  node->has_ram_checkpoint = false;
  if (stats_.cached_checkpoints > 0) stats_.cached_checkpoints--;
}

void RadixPrefixCache::ReleaseSsdSpill(RadixNode* node) {
  if (!node || !node->has_ssd_spill) return;
  auto it = std::find(spilled_nodes_.begin(), spilled_nodes_.end(), node);
  if (it != spilled_nodes_.end()) spilled_nodes_.erase(it);

  if (spill_store_ && spill_store_->IsOpen()) {
    spill_store_->FreeExtent(node->spill_offset, node->spill_disk_bytes);
  }
  if (stats_.ssd_bytes_used >= node->spill_disk_bytes) {
    stats_.ssd_bytes_used -= node->spill_disk_bytes;
  } else {
    stats_.ssd_bytes_used = 0;
  }
  if (stats_.spilled_checkpoints > 0) stats_.spilled_checkpoints--;
  node->spill_offset = 0;
  node->spill_disk_bytes = 0;
  node->has_ssd_spill = false;
}

void RadixPrefixCache::PermanentEvictNode(RadixNode* node) {
  if (!node) return;
  if (node->kv_refs_held) {
    DecKvRefs(node->dsa_handles);
    node->kv_refs_held = false;
  }
  if (node->has_ssd_spill) {
    ReleaseSsdSpill(node);
  }
  if (node->has_ram_checkpoint) {
    ReleaseRamPayload(node);
  } else if (node->accounted_payload_bytes > 0) {
    if (stats_.resident_bytes >= node->accounted_payload_bytes) {
      stats_.resident_bytes -= node->accounted_payload_bytes;
    } else {
      stats_.resident_bytes = 0;
    }
    node->accounted_payload_bytes = 0;
  }
  std::vector<DsaPageHandle>().swap(node->dsa_handles);
  node->raw_gdp_bytes = 0;
  node->stored_gdp_bytes = 0;
  node->hot_tail_bytes = 0;
  node->idx_tail_bytes = 0;
  node->payload_crc32 = 0;
  node->pinned = false;
}

int RadixPrefixCache::SpillNodeToSsd(RadixNode* node) {
  if (!node || (!node->has_ram_checkpoint && !node->gdp_blob) ||
      !HasSpillBacking()) {
    return -EINVAL;
  }

  const uint64_t stored_gdp = node->gdp_blob ? node->gdp_blob->data.size() : 0ULL;
  const uint64_t handles_bytes =
      static_cast<uint64_t>(node->dsa_handles.size()) * sizeof(DsaPageHandle);
  const uint64_t hot_bytes = node->dsa_hot_tail_kv.size();
  const uint64_t idx_bytes = node->indexer_tail.size();
  const uint64_t body_bytes = stored_gdp + handles_bytes + hot_bytes + idx_bytes;
  const uint64_t disk_bytes = AlignUp4K(sizeof(SpillRecordHeader) + body_bytes);

  if (disk_bytes > spill_store_->max_bytes) return -ENOSPC;

  // Free SSD space if needed before allocating extent
  uint64_t spill_off = 0;
  while (!spill_store_->AllocExtent(disk_bytes, &spill_off)) {
    if (!EvictOneSpilled(node)) return -ENOSPC;
  }

  void* aligned_raw = nullptr;
  if (posix_memalign(&aligned_raw, kAlign4K, static_cast<size_t>(disk_bytes)) !=
          0 ||
      !aligned_raw) {
    spill_store_->FreeExtent(spill_off, disk_bytes);
    return -ENOMEM;
  }
  auto* buf = static_cast<uint8_t*>(aligned_raw);
  // Zero only tail padding bytes (fast, avoids touching full 30 MiB twice)
  const uint64_t used_bytes = sizeof(SpillRecordHeader) + body_bytes;
  if (disk_bytes > used_bytes) {
    std::memset(buf + used_bytes, 0, static_cast<size_t>(disk_bytes - used_bytes));
  }

  uint8_t* p = buf + sizeof(SpillRecordHeader);
  if (stored_gdp > 0) {
    std::memcpy(p, node->gdp_blob->data.data(), static_cast<size_t>(stored_gdp));
    p += stored_gdp;
  }
  if (handles_bytes > 0) {
    std::memcpy(p, node->dsa_handles.data(), static_cast<size_t>(handles_bytes));
    p += handles_bytes;
  }
  if (hot_bytes > 0) {
    std::memcpy(p, node->dsa_hot_tail_kv.data(), static_cast<size_t>(hot_bytes));
    p += hot_bytes;
  }
  if (idx_bytes > 0) {
    std::memcpy(p, node->indexer_tail.data(), static_cast<size_t>(idx_bytes));
  }

  SpillRecordHeader shdr{};
  shdr.magic = kSpillRecMagic;
  shdr.version = kSpillRecVersion;
  shdr.node_id = node->id;
  shdr.raw_gdp_bytes = node->raw_gdp_bytes;
  shdr.stored_gdp_bytes = stored_gdp;
  shdr.gdp_codec = node->gdp_codec;
  shdr.gdp_precision = node->gdp_precision;
  shdr.payload_crc32 = node->payload_crc32;
  shdr.dsa_handle_count = static_cast<uint32_t>(node->dsa_handles.size());
  shdr.hot_tail_bytes = hot_bytes;
  shdr.idx_tail_bytes = idx_bytes;
  shdr.record_crc32 = ComputeRadixCrc32(buf + sizeof(SpillRecordHeader),
                                        static_cast<size_t>(body_bytes));
  shdr.reserved = 0;
  std::memcpy(buf, &shdr, sizeof(shdr));

  const auto tw0 = Clock::now();
  const int rc = spill_store_->IoChunkedAligned(/*is_write=*/true, spill_off,
                                                buf, disk_bytes);
  const double write_ms =
      std::chrono::duration<double, std::milli>(Clock::now() - tw0).count();
  free(aligned_raw);

  if (rc != 0) {
    spill_store_->FreeExtent(spill_off, disk_bytes);
    return rc;
  }

  // Mark spilled BEFORE ReleaseRamPayload so dsa_handles & KV refs remain alive!
  node->has_ssd_spill = true;
  node->spill_offset = spill_off;
  node->spill_disk_bytes = disk_bytes;
  spilled_nodes_.push_back(node);

  stats_.spills_to_ssd++;
  stats_.spilled_checkpoints++;
  stats_.ssd_bytes_used += disk_bytes;
  if (stats_.ssd_bytes_used > stats_.peak_ssd_bytes) {
    stats_.peak_ssd_bytes = stats_.ssd_bytes_used;
  }
  stats_.spill_write_ms_total += write_ms;

  if (node->has_ram_checkpoint) {
    ReleaseRamPayload(node);
  } else {
    node->gdp_blob.reset();
    std::vector<uint8_t>().swap(node->dsa_hot_tail_kv);
    std::vector<uint8_t>().swap(node->indexer_tail);
    node->accounted_payload_bytes =
        node->dsa_handles.capacity() * sizeof(DsaPageHandle);
    stats_.resident_bytes += node->accounted_payload_bytes;
  }
  return 0;
}

bool RadixPrefixCache::EvictOneSpilled(const RadixNode* exclude) {
  RadixNode* victim = PickSpillVictim(exclude);
  if (!victim) return false;
  PermanentEvictNode(victim);
  stats_.ssd_evictions++;
  PruneEmptyAncestors(victim, exclude);
  return true;
}

bool RadixPrefixCache::EvictOrSpillOneHot(const RadixNode* exclude) {
  RadixNode* victim = PickHotVictim(exclude);
  if (!victim) return false;

  if (HasSpillBacking()) {
    if (SpillNodeToSsd(victim) == 0) {
      stats_.evictions++;
      return true;
    }
  }
  PermanentEvictNode(victim);
  stats_.evictions++;
  PruneEmptyAncestors(victim, exclude);
  return true;
}

void RadixPrefixCache::PruneEmptyAncestors(RadixNode* node,
                                           const RadixNode* protected_ancestor) {
  while (node && node != root_.get() && node != protected_ancestor) {
    if (node->has_ram_checkpoint || node->has_ssd_spill ||
        !node->children.empty()) {
      break;
    }
    RadixNode* parent = node->parent;
    const uint64_t id = node->id;
    const Hash128 key = node->block_hashes[0];
    const uint64_t node_bytes = node->accounted_node_bytes;

    id_index_.erase(id);
    if (stats_.resident_bytes >= node_bytes) {
      stats_.resident_bytes -= node_bytes;
    } else {
      stats_.resident_bytes = 0;
    }
    if (stats_.total_nodes > 0) stats_.total_nodes--;

    auto it = parent->children.find(key);
    if (it != parent->children.end()) {
      auto& vec = it->second;
      vec.erase(
          std::remove_if(vec.begin(), vec.end(),
                         [node](const std::unique_ptr<RadixNode>& ptr) {
                           return ptr.get() == node;
                         }),
          vec.end());
      if (vec.empty()) {
        parent->children.erase(it);
      }
    }
    node = parent;
  }
}

RadixPrefixCache::RadixNode* RadixPrefixCache::SplitEdge(RadixNode* child,
                                                         uint32_t keep_blocks) {
  RadixNode* parent = child->parent;
  const uint32_t C = cfg_.chunk_tokens;
  const Hash128 old_key = child->block_hashes[0];

  auto it = parent->children.find(old_key);
  if (it == parent->children.end()) return nullptr;
  auto& vec = it->second;
  size_t pos = vec.size();
  for (size_t i = 0; i < vec.size(); ++i) {
    if (vec[i].get() == child) {
      pos = i;
      break;
    }
  }
  if (pos == vec.size()) return nullptr;

  std::unique_ptr<RadixNode> owned_child = std::move(vec[pos]);

  auto mid = std::make_unique<RadixNode>();
  mid->id = next_node_id_++;
  mid->parent = parent;
  mid->num_blocks = keep_blocks;
  mid->prefix_tokens = parent->prefix_tokens + keep_blocks * C;
  mid->edge_tokens.assign(child->edge_tokens.begin(),
                          child->edge_tokens.begin() +
                              static_cast<ptrdiff_t>(keep_blocks * C));
  mid->edge_tokens.shrink_to_fit();
  mid->block_hashes.assign(child->block_hashes.begin(),
                           child->block_hashes.begin() +
                               static_cast<ptrdiff_t>(keep_blocks));
  mid->block_hashes.shrink_to_fit();
  mid->prefix_hash = mid->block_hashes.back();
  mid->accounted_node_bytes = ComputeNodeOverheadBytes(mid.get());

  // Shrink child in-place (preserving its id, payload, SSD spill, and children!)
  const uint64_t old_child_overhead = child->accounted_node_bytes;
  if (stats_.resident_bytes >= old_child_overhead) {
    stats_.resident_bytes -= old_child_overhead;
  } else {
    stats_.resident_bytes = 0;
  }

  child->parent = mid.get();
  child->num_blocks -= keep_blocks;
  std::vector<int32_t>(child->edge_tokens.begin() +
                           static_cast<ptrdiff_t>(keep_blocks * C),
                       child->edge_tokens.end())
      .swap(child->edge_tokens);
  std::vector<Hash128>(child->block_hashes.begin() +
                           static_cast<ptrdiff_t>(keep_blocks),
                       child->block_hashes.end())
      .swap(child->block_hashes);
  child->accounted_node_bytes = ComputeNodeOverheadBytes(child);

  stats_.resident_bytes += child->accounted_node_bytes + mid->accounted_node_bytes;
  if (stats_.resident_bytes > stats_.peak_resident_bytes) {
    stats_.peak_resident_bytes = stats_.resident_bytes;
  }
  stats_.total_nodes++;
  stats_.edge_splits++;

  RadixNode* mid_raw = mid.get();
  id_index_[mid_raw->id] = mid_raw;
  const Hash128 child_new_key = child->block_hashes[0];
  mid_raw->children[child_new_key].push_back(std::move(owned_child));
  vec[pos] = std::move(mid);
  return mid_raw;
}

uint32_t RadixPrefixCache::EvictToBudget(uint64_t target_bytes) {
  uint32_t count = 0;
  while (stats_.resident_bytes > target_bytes && !hot_nodes_.empty()) {
    if (!EvictOrSpillOneHot(nullptr)) break;
    count++;
  }
  return count;
}

int RadixPrefixCache::InsertCheckpoint(const int32_t* token_ids,
                                       uint32_t token_count,
                                       const uint8_t* gdp_state,
                                       uint64_t gdp_bytes,
                                       const DsaPageHandle* dsa_handles,
                                       uint32_t dsa_handle_count,
                                       uint64_t* out_node_id) {
  const uint32_t inferred_prec =
      (gdp_bytes == kDefaultGdpStateBytes) ? 2U : 1U;
  return InsertCheckpointEx(token_ids, token_count, gdp_state, gdp_bytes,
                            inferred_prec, dsa_handles, dsa_handle_count,
                            nullptr, 0, nullptr, 0, 0.0, out_node_id);
}

int RadixPrefixCache::InsertCheckpointEx(
    const int32_t* token_ids, uint32_t token_count, const uint8_t* gdp_state,
    uint64_t gdp_bytes, uint32_t gdp_precision,
    const DsaPageHandle* dsa_handles, uint32_t dsa_handle_count,
    const uint8_t* dsa_hot_tail_kv, uint64_t dsa_hot_tail_bytes,
    const uint8_t* indexer_tail, uint64_t indexer_tail_bytes,
    double prefill_ms_saved, uint64_t* out_node_id) {
  const uint32_t C = cfg_.chunk_tokens;
  if (!token_ids || token_count == 0 || (token_count % C) != 0) {
    return -EINVAL;
  }
  if (gdp_bytes > 0 && !gdp_state) return -EINVAL;
  if (dsa_handle_count > 0 && !dsa_handles) return -EINVAL;
  if (dsa_hot_tail_bytes > 0 && !dsa_hot_tail_kv) return -EINVAL;
  if (indexer_tail_bytes > 0 && !indexer_tail) return -EINVAL;

  const uint32_t n_blocks = token_count / C;

  // Compress GDP payload FIRST so RAM admission/eviction uses exact stored bytes!
  auto blob = std::make_shared<RadixPayloadBlob>();
  blob->raw_gdp_bytes = gdp_bytes;
  blob->gdp_precision = gdp_precision;
  blob->raw_crc32c =
      (gdp_state && gdp_bytes > 0)
          ? ComputeRadixCrc32(gdp_state, static_cast<size_t>(gdp_bytes))
          : 0U;

  double comp_ms = 0.0;
  int crc_rc = CompressGdpStateExact(gdp_state, gdp_bytes, cfg_.compression_mode,
                                     gdp_precision, cfg_.codec_threads,
                                     &blob->data, &blob->codec, &comp_ms);
  if (crc_rc != 0) return crc_rc;
  blob->data.shrink_to_fit();
  if (cfg_.compression_mode != RadixCompressionMode::kNone) {
    stats_.compress_ms_total += comp_ms;
  }

  const uint64_t new_payload_bytes =
      blob->data.capacity() +
      static_cast<uint64_t>(dsa_handle_count) * sizeof(DsaPageHandle) +
      dsa_hot_tail_bytes + indexer_tail_bytes;
  const uint64_t min_node_bytes =
      sizeof(RadixNode) + static_cast<uint64_t>(C) * sizeof(int32_t) +
      sizeof(Hash128);
  if (!HasSpillBacking() &&
      new_payload_bytes + sizeof(RadixNode) + min_node_bytes >
          cfg_.max_ram_bytes) {
    return -ENOSPC;
  }

  const uint32_t payload_crc = ComputeFullPayloadCrc(
      gdp_state, gdp_bytes, dsa_handles, dsa_handle_count, dsa_hot_tail_kv,
      dsa_hot_tail_bytes, indexer_tail, indexer_tail_bytes);

  // Single-pass walk with compressed-edge matching & splitting!
  RadixNode* cur = root_.get();
  uint32_t block_idx = 0;

  while (block_idx < n_blocks) {
    const int32_t* blk_ptr = token_ids + static_cast<size_t>(block_idx) * C;
    const Hash128 h0 = ComputeChunkHash128(cur->prefix_hash, blk_ptr, C);
    auto it = cur->children.find(h0);
    if (it == cur->children.end()) break;

    RadixNode* match_child = nullptr;
    for (const auto& cand : it->second) {
      if (cand->num_blocks > 0 &&
          std::memcmp(cand->edge_tokens.data(), blk_ptr,
                      static_cast<size_t>(C) * sizeof(int32_t)) == 0) {
        match_child = cand.get();
        break;
      }
    }
    if (!match_child) break;

    // Compare remaining blocks along match_child's compressed edge.
    const uint32_t max_cmp =
        std::min(match_child->num_blocks, n_blocks - block_idx);
    uint32_t matched_blks = 1;
    while (matched_blks < max_cmp) {
      const int32_t* qptr =
          token_ids + static_cast<size_t>(block_idx + matched_blks) * C;
      const int32_t* eptr =
          match_child->edge_tokens.data() + static_cast<size_t>(matched_blks) * C;
      if (std::memcmp(qptr, eptr, static_cast<size_t>(C) * sizeof(int32_t)) !=
          0) {
        break;
      }
      matched_blks++;
    }

    if (matched_blks == match_child->num_blocks) {
      cur = match_child;
      block_idx += matched_blks;
    } else {
      // Diverged partway along edge (or target checkpoint lies inside edge!)
      cur = SplitEdge(match_child, matched_blks);
      if (!cur) return -EIO;
      block_idx += matched_blks;
      break;
    }
  }

  // Compute exact new leaf node overhead if remaining blocks need a new node.
  const uint32_t rem_blocks = n_blocks - block_idx;
  const uint64_t new_leaf_overhead =
      (rem_blocks > 0)
          ? (sizeof(RadixNode) +
             static_cast<uint64_t>(rem_blocks) * C * sizeof(int32_t) +
             static_cast<uint64_t>(rem_blocks) * sizeof(Hash128))
          : 0ULL;

  const bool updating_existing_ram = (rem_blocks == 0 && cur->has_ram_checkpoint);
  const uint64_t cur_old_payload =
      (rem_blocks == 0) ? cur->accounted_payload_bytes : 0ULL;

  // Evict / spill hot victims BEFORE allocating/attaching new checkpoint!
  auto projected_ram = [&]() -> uint64_t {
    const uint64_t base = (stats_.resident_bytes >= cur_old_payload)
                              ? (stats_.resident_bytes - cur_old_payload)
                              : 0ULL;
    return base + new_leaf_overhead + new_payload_bytes;
  };

  bool spill_direct = false;
  while (projected_ram() > cfg_.max_ram_bytes ||
         (cfg_.max_slots > 0 && !updating_existing_ram &&
          stats_.cached_checkpoints >= cfg_.max_slots)) {
    if (!EvictOrSpillOneHot(cur)) {
      if (HasSpillBacking()) {
        spill_direct = true;
        break;
      }
      PruneEmptyAncestors(cur);
      return -ENOSPC;
    }
  }

  // Create compressed leaf node for remaining blocks (1 node for entire suffix!)
  if (rem_blocks > 0) {
    auto leaf = std::make_unique<RadixNode>();
    leaf->id = next_node_id_++;
    leaf->parent = cur;
    leaf->num_blocks = rem_blocks;
    leaf->prefix_tokens = token_count;
    leaf->edge_tokens.assign(
        token_ids + static_cast<size_t>(block_idx) * C,
        token_ids + static_cast<size_t>(n_blocks) * C);
    leaf->edge_tokens.shrink_to_fit();
    leaf->block_hashes.reserve(rem_blocks);
    Hash128 running = cur->prefix_hash;
    for (uint32_t b = 0; b < rem_blocks; ++b) {
      running = ComputeChunkHash128(
          running, leaf->edge_tokens.data() + static_cast<size_t>(b) * C, C);
      leaf->block_hashes.push_back(running);
    }
    leaf->block_hashes.shrink_to_fit();
    leaf->prefix_hash = running;
    leaf->accounted_node_bytes = ComputeNodeOverheadBytes(leaf.get());

    stats_.resident_bytes += leaf->accounted_node_bytes;
    stats_.total_nodes++;

    RadixNode* leaf_raw = leaf.get();
    id_index_[leaf_raw->id] = leaf_raw;
    cur->children[leaf_raw->block_hashes[0]].push_back(std::move(leaf));
    cur = leaf_raw;
  }

  // Final strict RAM guard (handles any minor capacity rounding cleanly)
  if (!spill_direct) {
    while (((stats_.resident_bytes >= cur->accounted_payload_bytes)
                ? (stats_.resident_bytes - cur->accounted_payload_bytes)
                : 0ULL) +
               new_payload_bytes >
           cfg_.max_ram_bytes) {
      if (!EvictOrSpillOneHot(cur)) {
        if (HasSpillBacking()) {
          spill_direct = true;
          break;
        }
        PruneEmptyAncestors(cur);
        return -ENOSPC;
      }
    }
  }

  // If this node previously had an SSD spill, release stale spill record!
  if (cur->has_ssd_spill) {
    ReleaseSsdSpill(cur);
  }

  // Account for replacing existing payload bytes & RAM stats.
  if (cur->has_ram_checkpoint) {
    if (spill_direct) {
      ReleaseRamPayload(cur);
      stats_.dedup_hits++;
    } else {
      stats_.dedup_hits++;
      if (stats_.resident_bytes >= cur->accounted_payload_bytes) {
        stats_.resident_bytes -= cur->accounted_payload_bytes;
      } else {
        stats_.resident_bytes = 0;
      }
      if (stats_.raw_gdp_bytes_resident >= cur->raw_gdp_bytes) {
        stats_.raw_gdp_bytes_resident -= cur->raw_gdp_bytes;
      } else {
        stats_.raw_gdp_bytes_resident = 0;
      }
      if (stats_.stored_gdp_bytes_resident >= cur->stored_gdp_bytes) {
        stats_.stored_gdp_bytes_resident -= cur->stored_gdp_bytes;
      } else {
        stats_.stored_gdp_bytes_resident = 0;
      }
    }
  } else {
    if (cur->accounted_payload_bytes > 0) {
      if (stats_.resident_bytes >= cur->accounted_payload_bytes) {
        stats_.resident_bytes -= cur->accounted_payload_bytes;
      } else {
        stats_.resident_bytes = 0;
      }
      cur->accounted_payload_bytes = 0;
    }
    if (!spill_direct) {
      stats_.cached_checkpoints++;
      hot_nodes_.push_back(cur);
    }
  }

  // Prepare new handles & update COW KV page refcounts (Inc BEFORE Dec!).
  std::vector<DsaPageHandle> new_handles;
  if (dsa_handle_count > 0) {
    new_handles.assign(dsa_handles, dsa_handles + dsa_handle_count);
    new_handles.shrink_to_fit();
  }
  IncKvRefs(new_handles);
  if (cur->kv_refs_held) {
    DecKvRefs(cur->dsa_handles);
  }
  cur->dsa_handles.swap(new_handles);
  cur->kv_refs_held = true;

  std::vector<uint8_t> new_hot_tail;
  if (dsa_hot_tail_bytes > 0) {
    new_hot_tail.assign(dsa_hot_tail_kv, dsa_hot_tail_kv + dsa_hot_tail_bytes);
    new_hot_tail.shrink_to_fit();
  }
  cur->dsa_hot_tail_kv.swap(new_hot_tail);

  std::vector<uint8_t> new_idx_tail;
  if (indexer_tail_bytes > 0) {
    new_idx_tail.assign(indexer_tail, indexer_tail + indexer_tail_bytes);
    new_idx_tail.shrink_to_fit();
  }
  cur->indexer_tail.swap(new_idx_tail);

  cur->gdp_blob = std::move(blob);
  cur->raw_gdp_bytes = gdp_bytes;
  cur->stored_gdp_bytes = cur->gdp_blob->data.size();
  cur->gdp_precision = gdp_precision;
  cur->gdp_codec = cur->gdp_blob->codec;
  cur->hot_tail_bytes = dsa_hot_tail_bytes;
  cur->idx_tail_bytes = indexer_tail_bytes;
  cur->payload_crc32 = payload_crc;
  cur->prefill_ms_saved = (prefill_ms_saved > 0.0)
                              ? prefill_ms_saved
                              : static_cast<double>(token_count);

  if (spill_direct) {
    cur->has_ram_checkpoint = false;
    cur->accounted_payload_bytes = 0;
    const int src = SpillNodeToSsd(cur);
    if (src != 0) {
      if (cur->kv_refs_held) {
        DecKvRefs(cur->dsa_handles);
        cur->kv_refs_held = false;
      }
      cur->gdp_blob.reset();
      std::vector<DsaPageHandle>().swap(cur->dsa_handles);
      std::vector<uint8_t>().swap(cur->dsa_hot_tail_kv);
      std::vector<uint8_t>().swap(cur->indexer_tail);
      PruneEmptyAncestors(cur);
      return src;
    }
    if (stats_.resident_bytes > stats_.peak_resident_bytes) {
      stats_.peak_resident_bytes = stats_.resident_bytes;
    }
  } else {
    cur->has_ram_checkpoint = true;
    cur->accounted_payload_bytes = ComputeRamPayloadBytes(cur);

    stats_.resident_bytes += cur->accounted_payload_bytes;
    stats_.raw_gdp_bytes_resident += cur->raw_gdp_bytes;
    stats_.stored_gdp_bytes_resident += cur->stored_gdp_bytes;
    if (stats_.resident_bytes > stats_.peak_resident_bytes) {
      stats_.peak_resident_bytes = stats_.resident_bytes;
    }
  }
  stats_.inserts++;

  TouchNode(cur, /*is_reuse_hit=*/false);
  if (out_node_id) *out_node_id = cur->id;
  return 0;
}

RadixMatchResult RadixPrefixCache::MatchLongestPrefix(const int32_t* token_ids,
                                                      uint32_t count) {
  stats_.lookup_calls++;
  RadixMatchResult res;
  const uint32_t C = cfg_.chunk_tokens;
  if (!token_ids || count < C) {
    stats_.prefix_misses++;
    return res;
  }

  const uint32_t n_blocks = count / C;
  RadixNode* cur = root_.get();
  RadixNode* deepest_cached = nullptr;
  std::vector<RadixNode*> cached_ancestors;
  uint32_t block_idx = 0;

  while (block_idx < n_blocks) {
    const int32_t* blk_ptr = token_ids + static_cast<size_t>(block_idx) * C;
    const Hash128 h0 = ComputeChunkHash128(cur->prefix_hash, blk_ptr, C);

    auto it = cur->children.find(h0);
    if (it == cur->children.end()) break;

    RadixNode* matched = nullptr;
    for (const auto& cand : it->second) {
      if (cand->num_blocks > 0 &&
          std::memcmp(cand->edge_tokens.data(), blk_ptr,
                      static_cast<size_t>(C) * sizeof(int32_t)) == 0) {
        matched = cand.get();
        break;
      }
    }
    if (!matched) break;

    // Must match the ENTIRE compressed edge to reach `matched`'s checkpoint!
    if (block_idx + matched->num_blocks > n_blocks) break;
    if (matched->num_blocks > 1U) {
      const size_t rem_bytes =
          static_cast<size_t>(matched->num_blocks - 1U) * C * sizeof(int32_t);
      if (std::memcmp(matched->edge_tokens.data() + C, blk_ptr + C,
                      rem_bytes) != 0) {
        break;
      }
    }

    cur = matched;
    block_idx += matched->num_blocks;
    if (cur->has_ram_checkpoint || cur->has_ssd_spill) {
      deepest_cached = cur;
      cached_ancestors.push_back(cur);
    }
  }

  if (!deepest_cached) {
    stats_.prefix_misses++;
    return res;
  }

  for (RadixNode* anc : cached_ancestors) {
    TouchNode(anc, /*is_reuse_hit=*/true);
  }

  res.found = true;
  res.node_id = deepest_cached->id;
  res.matched_tokens = deepest_cached->prefix_tokens;
  res.content_hash = deepest_cached->prefix_hash;
  res.gdp_bytes = deepest_cached->raw_gdp_bytes;
  res.stored_gdp_bytes = deepest_cached->stored_gdp_bytes;
  res.dsa_handle_count =
      static_cast<uint32_t>(deepest_cached->dsa_handles.size());
  res.dsa_hot_tail_bytes = deepest_cached->hot_tail_bytes;
  res.indexer_tail_bytes = deepest_cached->idx_tail_bytes;
  res.gdp_precision = deepest_cached->gdp_precision;
  res.on_ssd_spill =
      (!deepest_cached->has_ram_checkpoint && deepest_cached->has_ssd_spill);

  stats_.prefix_hits++;
  if (res.on_ssd_spill) {
    stats_.ssd_spill_hits++;
  } else {
    stats_.ram_hits++;
  }
  stats_.tokens_skipped_total += res.matched_tokens;
  return res;
}

int RadixPrefixCache::RestoreCheckpoint(uint64_t node_id,
                                        uint8_t* out_gdp_state,
                                        uint64_t gdp_capacity,
                                        DsaPageHandle* out_dsa_handles,
                                        uint32_t max_dsa_handles,
                                        uint64_t* out_gdp_bytes,
                                        uint32_t* out_dsa_count) {
  return RestoreCheckpointEx(node_id, out_gdp_state, gdp_capacity,
                             out_dsa_handles, max_dsa_handles, nullptr, 0,
                             nullptr, 0, nullptr, out_gdp_bytes, out_dsa_count,
                             nullptr, nullptr, nullptr, nullptr);
}

int RadixPrefixCache::RestoreCheckpointEx(
    uint64_t node_id, uint8_t* out_gdp_state, uint64_t gdp_capacity,
    DsaPageHandle* out_dsa_handles, uint32_t max_dsa_handles,
    uint8_t* out_dsa_hot_tail, uint64_t hot_tail_cap, uint8_t* out_indexer_tail,
    uint64_t idx_tail_cap, uint32_t* out_precision, uint64_t* out_gdp_bytes,
    uint32_t* out_dsa_count, uint64_t* out_hot_tail_bytes,
    uint64_t* out_idx_tail_bytes, double* out_restore_sec,
    bool* out_from_ssd) {
  const auto t0 = Clock::now();
  auto it = id_index_.find(node_id);
  if (it == id_index_.end() || !it->second ||
      (!it->second->has_ram_checkpoint && !it->second->has_ssd_spill)) {
    return -ENOENT;
  }
  RadixNode* node = it->second;

  if (out_precision) *out_precision = node->gdp_precision;
  if (out_gdp_bytes) *out_gdp_bytes = node->raw_gdp_bytes;
  if (out_dsa_count) {
    *out_dsa_count = static_cast<uint32_t>(node->dsa_handles.size());
  }
  if (out_hot_tail_bytes) *out_hot_tail_bytes = node->hot_tail_bytes;
  if (out_idx_tail_bytes) *out_idx_tail_bytes = node->idx_tail_bytes;

  if (node->raw_gdp_bytes > 0 &&
      (!out_gdp_state || gdp_capacity < node->raw_gdp_bytes)) {
    return -ENOBUFS;
  }
  if (!node->dsa_handles.empty() &&
      (!out_dsa_handles || max_dsa_handles < node->dsa_handles.size())) {
    return -ENOBUFS;
  }
  if (node->hot_tail_bytes > 0 && out_dsa_hot_tail &&
      hot_tail_cap < node->hot_tail_bytes) {
    return -ENOBUFS;
  }
  if (node->idx_tail_bytes > 0 && out_indexer_tail &&
      idx_tail_cap < node->idx_tail_bytes) {
    return -ENOBUFS;
  }

  if (node->has_ram_checkpoint) {
    if (out_from_ssd) *out_from_ssd = false;
    double dec_ms = 0.0;
    uint64_t got_raw = 0;
    if (node->raw_gdp_bytes > 0) {
      int drc = DecompressGdpStateExact(
          node->gdp_blob->data.data(), node->gdp_blob->data.size(),
          node->gdp_codec, cfg_.codec_threads, out_gdp_state, gdp_capacity,
          &got_raw, &dec_ms);
      if (drc != 0 || got_raw != node->raw_gdp_bytes) {
        stats_.crc_errors++;
        return drc != 0 ? drc : -EIO;
      }
      if (node->gdp_codec != 0U) stats_.decompress_ms_total += dec_ms;
    }

    if (cfg_.verify_crc_on_restore) {
      const uint32_t crc = ComputeFullPayloadCrc(
          out_gdp_state, node->raw_gdp_bytes, node->dsa_handles.data(),
          static_cast<uint32_t>(node->dsa_handles.size()),
          node->dsa_hot_tail_kv.data(), node->dsa_hot_tail_kv.size(),
          node->indexer_tail.data(), node->indexer_tail.size());
      if (crc != node->payload_crc32) {
        stats_.crc_errors++;
        return -EIO;
      }
    }

    if (!node->dsa_handles.empty()) {
      std::memcpy(out_dsa_handles, node->dsa_handles.data(),
                  node->dsa_handles.size() * sizeof(DsaPageHandle));
    }
    if (!node->dsa_hot_tail_kv.empty() && out_dsa_hot_tail) {
      std::memcpy(out_dsa_hot_tail, node->dsa_hot_tail_kv.data(),
                  node->dsa_hot_tail_kv.size());
    }
    if (!node->indexer_tail.empty() && out_indexer_tail) {
      std::memcpy(out_indexer_tail, node->indexer_tail.data(),
                  node->indexer_tail.size());
    }
  } else {
    // Transparent O_DIRECT io_uring SSD spill restore!
    if (!HasSpillBacking()) return -EBADF;
    if (out_from_ssd) *out_from_ssd = true;

    const uint64_t disk_bytes = node->spill_disk_bytes;
    void* aligned_raw = nullptr;
    if (posix_memalign(&aligned_raw, kAlign4K, static_cast<size_t>(disk_bytes)) !=
            0 ||
        !aligned_raw) {
      return -ENOMEM;
    }
    auto* buf = static_cast<uint8_t*>(aligned_raw);

    const auto tr0 = Clock::now();
    const int rc = spill_store_->IoChunkedAligned(/*is_write=*/false,
                                                  node->spill_offset, buf,
                                                  disk_bytes);
    const double read_ms =
        std::chrono::duration<double, std::milli>(Clock::now() - tr0).count();
    if (rc != 0) {
      free(aligned_raw);
      return rc;
    }
    stats_.spill_read_ms_total += read_ms;

    SpillRecordHeader shdr{};
    std::memcpy(&shdr, buf, sizeof(shdr));
    const uint64_t handles_bytes =
        static_cast<uint64_t>(shdr.dsa_handle_count) * sizeof(DsaPageHandle);
    const uint64_t body_bytes =
        shdr.stored_gdp_bytes + handles_bytes + shdr.hot_tail_bytes +
        shdr.idx_tail_bytes;
    if (shdr.magic != kSpillRecMagic || shdr.version != kSpillRecVersion ||
        shdr.node_id != node->id ||
        sizeof(SpillRecordHeader) + body_bytes > disk_bytes) {
      free(aligned_raw);
      stats_.crc_errors++;
      return -EIO;
    }

    const uint8_t* body = buf + sizeof(SpillRecordHeader);
    if (cfg_.verify_crc_on_restore) {
      const uint32_t rcrc =
          ComputeRadixCrc32(body, static_cast<size_t>(body_bytes));
      if (rcrc != shdr.record_crc32) {
        free(aligned_raw);
        stats_.crc_errors++;
        return -EIO;
      }
    }

    const uint8_t* gdp_ptr = body;
    const uint8_t* h_ptr = gdp_ptr + shdr.stored_gdp_bytes;
    const uint8_t* hot_ptr = h_ptr + handles_bytes;
    const uint8_t* idx_ptr = hot_ptr + shdr.hot_tail_bytes;

    double dec_ms = 0.0;
    uint64_t got_raw = 0;
    if (shdr.raw_gdp_bytes > 0) {
      int drc = DecompressGdpStateExact(
          gdp_ptr, static_cast<size_t>(shdr.stored_gdp_bytes),
          static_cast<uint8_t>(shdr.gdp_codec), cfg_.codec_threads,
          out_gdp_state, gdp_capacity, &got_raw, &dec_ms);
      if (drc != 0 || got_raw != shdr.raw_gdp_bytes) {
        free(aligned_raw);
        stats_.crc_errors++;
        return drc != 0 ? drc : -EIO;
      }
      if (shdr.gdp_codec != 0U) stats_.decompress_ms_total += dec_ms;
    }

    if (cfg_.verify_crc_on_restore) {
      const uint32_t pcrc = ComputeFullPayloadCrc(
          out_gdp_state, shdr.raw_gdp_bytes,
          reinterpret_cast<const DsaPageHandle*>(h_ptr), shdr.dsa_handle_count,
          hot_ptr, shdr.hot_tail_bytes, idx_ptr, shdr.idx_tail_bytes);
      if (pcrc != shdr.payload_crc32) {
        free(aligned_raw);
        stats_.crc_errors++;
        return -EIO;
      }
    }

    if (handles_bytes > 0 && out_dsa_handles) {
      std::memcpy(out_dsa_handles, h_ptr, static_cast<size_t>(handles_bytes));
    }
    if (shdr.hot_tail_bytes > 0 && out_dsa_hot_tail) {
      std::memcpy(out_dsa_hot_tail, hot_ptr,
                  static_cast<size_t>(shdr.hot_tail_bytes));
    }
    if (shdr.idx_tail_bytes > 0 && out_indexer_tail) {
      std::memcpy(out_indexer_tail, idx_ptr,
                  static_cast<size_t>(shdr.idx_tail_bytes));
    }

    // Optional promotion back to hot RAM if configured and fits budget!
    if (cfg_.promote_on_spill_restore &&
        shdr.stored_gdp_bytes + handles_bytes + shdr.hot_tail_bytes +
                shdr.idx_tail_bytes + node->accounted_node_bytes <=
            cfg_.max_ram_bytes) {
      const uint64_t add_bytes =
          shdr.stored_gdp_bytes + shdr.hot_tail_bytes + shdr.idx_tail_bytes;
      while (stats_.resident_bytes + add_bytes > cfg_.max_ram_bytes) {
        if (!EvictOrSpillOneHot(node)) break;
      }
      if (stats_.resident_bytes + add_bytes <= cfg_.max_ram_bytes) {
        auto blob = std::make_shared<RadixPayloadBlob>();
        blob->data.assign(gdp_ptr, gdp_ptr + shdr.stored_gdp_bytes);
        blob->data.shrink_to_fit();
        blob->raw_gdp_bytes = shdr.raw_gdp_bytes;
        blob->codec = static_cast<uint8_t>(shdr.gdp_codec);
        blob->gdp_precision = shdr.gdp_precision;
        node->gdp_blob = std::move(blob);
        if (shdr.hot_tail_bytes > 0) {
          node->dsa_hot_tail_kv.assign(hot_ptr, hot_ptr + shdr.hot_tail_bytes);
          node->dsa_hot_tail_kv.shrink_to_fit();
        }
        if (shdr.idx_tail_bytes > 0) {
          node->indexer_tail.assign(idx_ptr, idx_ptr + shdr.idx_tail_bytes);
          node->indexer_tail.shrink_to_fit();
        }
        if (stats_.resident_bytes >= node->accounted_payload_bytes) {
          stats_.resident_bytes -= node->accounted_payload_bytes;
        }
        node->accounted_payload_bytes = ComputeRamPayloadBytes(node);
        stats_.resident_bytes += node->accounted_payload_bytes;
        stats_.raw_gdp_bytes_resident += node->raw_gdp_bytes;
        stats_.stored_gdp_bytes_resident += node->stored_gdp_bytes;
        if (stats_.resident_bytes > stats_.peak_resident_bytes) {
          stats_.peak_resident_bytes = stats_.resident_bytes;
        }
        ReleaseSsdSpill(node);
        node->has_ram_checkpoint = true;
        stats_.cached_checkpoints++;
        hot_nodes_.push_back(node);
      }
    }

    free(aligned_raw);
    stats_.ssd_restores++;
  }

  TouchNode(node, /*is_reuse_hit=*/true);
  stats_.restores++;
  if (out_restore_sec) {
    *out_restore_sec = std::chrono::duration<double>(Clock::now() - t0).count();
  }
  return 0;
}

int RadixPrefixCache::ForkCheckpoint(uint64_t node_id,
                                     RadixBranchFork* out_fork) {
  if (!out_fork) return -EINVAL;
  auto it = id_index_.find(node_id);
  if (it == id_index_.end() || !it->second ||
      (!it->second->has_ram_checkpoint && !it->second->has_ssd_spill)) {
    return -ENOENT;
  }
  RadixNode* node = it->second;

  RadixBranchFork f{};
  f.source_node_id = node->id;
  f.prefix_tokens = node->prefix_tokens;
  f.gdp_precision = node->gdp_precision;
  f.raw_gdp_bytes = node->raw_gdp_bytes;
  f.dsa_handles = node->dsa_handles;

  if (node->has_ram_checkpoint) {
    // ZERO-COPY O(1) instant fork: shares immutable shared_ptr!
    f.from_ssd_spill = false;
    f.gdp_blob = node->gdp_blob;
    f.dsa_hot_tail_kv = node->dsa_hot_tail_kv;
    f.indexer_tail = node->indexer_tail;
  } else {
    // Spilled node: hydrate compressed blob directly from SSD (zero raw expand!)
    if (!HasSpillBacking()) return -EBADF;
    f.from_ssd_spill = true;
    const uint64_t disk_bytes = node->spill_disk_bytes;
    void* aligned_raw = nullptr;
    if (posix_memalign(&aligned_raw, kAlign4K, static_cast<size_t>(disk_bytes)) !=
            0 ||
        !aligned_raw) {
      return -ENOMEM;
    }
    auto* buf = static_cast<uint8_t*>(aligned_raw);
    int rc = spill_store_->IoChunkedAligned(/*is_write=*/false,
                                            node->spill_offset, buf, disk_bytes);
    if (rc != 0) {
      free(aligned_raw);
      return rc;
    }
    SpillRecordHeader shdr{};
    std::memcpy(&shdr, buf, sizeof(shdr));
    const uint64_t handles_bytes =
        static_cast<uint64_t>(shdr.dsa_handle_count) * sizeof(DsaPageHandle);
    const uint64_t body_bytes =
        shdr.stored_gdp_bytes + handles_bytes + shdr.hot_tail_bytes +
        shdr.idx_tail_bytes;
    if (shdr.magic != kSpillRecMagic || shdr.node_id != node->id ||
        sizeof(SpillRecordHeader) + body_bytes > disk_bytes) {
      free(aligned_raw);
      return -EIO;
    }
    const uint8_t* body = buf + sizeof(SpillRecordHeader);
    auto blob = std::make_shared<RadixPayloadBlob>();
    blob->data.assign(body, body + shdr.stored_gdp_bytes);
    blob->raw_gdp_bytes = shdr.raw_gdp_bytes;
    blob->codec = static_cast<uint8_t>(shdr.gdp_codec);
    blob->gdp_precision = shdr.gdp_precision;
    f.gdp_blob = std::move(blob);
    const uint8_t* hot_ptr = body + shdr.stored_gdp_bytes + handles_bytes;
    const uint8_t* idx_ptr = hot_ptr + shdr.hot_tail_bytes;
    if (shdr.hot_tail_bytes > 0) {
      f.dsa_hot_tail_kv.assign(hot_ptr, hot_ptr + shdr.hot_tail_bytes);
    }
    if (shdr.idx_tail_bytes > 0) {
      f.indexer_tail.assign(idx_ptr, idx_ptr + shdr.idx_tail_bytes);
    }
    free(aligned_raw);
    stats_.ssd_restores++;
  }

  IncKvRefs(f.dsa_handles);
  TouchNode(node, /*is_reuse_hit=*/true);
  stats_.zero_copy_forks++;
  *out_fork = std::move(f);
  return 0;
}

void RadixPrefixCache::ReleaseBranchFork(RadixBranchFork* fork) {
  if (!fork) return;
  if (!fork->dsa_handles.empty()) {
    DecKvRefs(fork->dsa_handles);
    fork->dsa_handles.clear();
  }
  fork->gdp_blob.reset();
  fork->dsa_hot_tail_kv.clear();
  fork->indexer_tail.clear();
  fork->source_node_id = 0;
}

int RadixPrefixCache::CowMutateKvHandle(DsaPageHandle* handle_in_out,
                                        uint64_t new_ssd_offset) {
  if (!handle_in_out) return -EINVAL;
  const uint32_t rc =
      GetKvPageRefCount(handle_in_out->layer_id, handle_in_out->ssd_offset);
  if (rc == 0) return -ENOENT;
  if (rc == 1U) {
    // Exclusive owner -> safe to mutate in place with zero copy!
    return 0;
  }
  // Shared page (refcount > 1) -> Copy-on-Write!
  DsaPageHandle old_h = *handle_in_out;
  DsaPageHandle new_h = old_h;
  new_h.ssd_offset = new_ssd_offset;
  IncKvRefs({new_h});
  DecKvRefs({old_h});
  handle_in_out->ssd_offset = new_ssd_offset;
  stats_.kv_cow_copies++;
  return 1;
}

int RadixPrefixCache::PinCheckpoint(uint64_t node_id, bool pinned) {
  auto it = id_index_.find(node_id);
  if (it == id_index_.end() || !it->second ||
      (!it->second->has_ram_checkpoint && !it->second->has_ssd_spill)) {
    return -ENOENT;
  }
  it->second->pinned = pinned;
  return 0;
}

int RadixPrefixCache::DeleteCheckpoint(uint64_t node_id) {
  auto it = id_index_.find(node_id);
  if (it == id_index_.end() || !it->second) return -ENOENT;
  RadixNode* node = it->second;
  if (!node->has_ram_checkpoint && !node->has_ssd_spill) return -ENOENT;
  PermanentEvictNode(node);
  PruneEmptyAncestors(node);
  return 0;
}

}  // namespace nc16

// ---------------------------------------------------------------------------
// C ABI wrappers (100% backward-compatible + extended v2 symbols)
// ---------------------------------------------------------------------------
extern "C" {

void* nc16_radix_create(uint32_t chunk_tokens, uint64_t max_ram_bytes,
                        uint32_t max_slots, int verify_crc_on_restore) {
  nc16::RadixPrefixConfig cfg;
  cfg.chunk_tokens = chunk_tokens;
  cfg.max_ram_bytes = max_ram_bytes;
  cfg.max_slots = max_slots;
  cfg.verify_crc_on_restore = (verify_crc_on_restore != 0);
  return new nc16::RadixPrefixCache(cfg);
}

void* nc16_radix_create_v2(uint32_t chunk_tokens, uint64_t max_ram_bytes,
                           uint32_t max_slots, int verify_crc_on_restore,
                           uint32_t compression_mode, uint32_t eviction_policy,
                           const char* spill_path, uint64_t max_spill_bytes,
                           int spill_use_o_direct,
                           int promote_on_spill_restore) {
  nc16::RadixPrefixConfig cfg;
  if (chunk_tokens > 0) cfg.chunk_tokens = chunk_tokens;
  if (max_ram_bytes > 0) cfg.max_ram_bytes = max_ram_bytes;
  cfg.max_slots = max_slots;
  cfg.verify_crc_on_restore = (verify_crc_on_restore != 0);
  cfg.compression_mode =
      static_cast<nc16::RadixCompressionMode>(compression_mode);
  cfg.eviction_policy = static_cast<nc16::RadixEvictionPolicy>(eviction_policy);
  if (spill_path && spill_path[0] != '\0') cfg.spill_path = spill_path;
  if (max_spill_bytes > 0) cfg.max_spill_bytes = max_spill_bytes;
  cfg.spill_use_o_direct = (spill_use_o_direct != 0);
  cfg.promote_on_spill_restore = (promote_on_spill_restore != 0);
  return new nc16::RadixPrefixCache(cfg);
}

void nc16_radix_destroy(void* handle) {
  delete static_cast<nc16::RadixPrefixCache*>(handle);
}

void nc16_radix_clear(void* handle) {
  if (!handle) return;
  static_cast<nc16::RadixPrefixCache*>(handle)->Clear();
}

int nc16_radix_insert(void* handle, const int32_t* token_ids,
                      uint32_t token_count, const uint8_t* gdp_state,
                      uint64_t gdp_bytes, const void* dsa_handles,
                      uint32_t dsa_handle_count, uint64_t* out_node_id) {
  if (!handle) return -EINVAL;
  return static_cast<nc16::RadixPrefixCache*>(handle)->InsertCheckpoint(
      token_ids, token_count, gdp_state, gdp_bytes,
      static_cast<const nc16::DsaPageHandle*>(dsa_handles), dsa_handle_count,
      out_node_id);
}

int nc16_radix_insert_ex(void* handle, const int32_t* token_ids,
                         uint32_t token_count, const uint8_t* gdp_state,
                         uint64_t gdp_bytes, uint32_t gdp_precision,
                         const void* dsa_handles, uint32_t dsa_handle_count,
                         const uint8_t* dsa_hot_tail_kv,
                         uint64_t dsa_hot_tail_bytes,
                         const uint8_t* indexer_tail,
                         uint64_t indexer_tail_bytes, double prefill_ms_saved,
                         uint64_t* out_node_id) {
  if (!handle) return -EINVAL;
  return static_cast<nc16::RadixPrefixCache*>(handle)->InsertCheckpointEx(
      token_ids, token_count, gdp_state, gdp_bytes, gdp_precision,
      static_cast<const nc16::DsaPageHandle*>(dsa_handles), dsa_handle_count,
      dsa_hot_tail_kv, dsa_hot_tail_bytes, indexer_tail, indexer_tail_bytes,
      prefill_ms_saved, out_node_id);
}

int nc16_radix_match(void* handle, const int32_t* token_ids, uint32_t count,
                     uint64_t* out_node_id, uint32_t* out_matched_tokens,
                     uint64_t* out_hash_lo, uint64_t* out_hash_hi,
                     uint64_t* out_gdp_bytes, uint32_t* out_dsa_handle_count) {
  if (!handle) return 0;
  nc16::RadixMatchResult r =
      static_cast<nc16::RadixPrefixCache*>(handle)->MatchLongestPrefix(
          token_ids, count);
  if (!r.found) return 0;
  if (out_node_id) *out_node_id = r.node_id;
  if (out_matched_tokens) *out_matched_tokens = r.matched_tokens;
  if (out_hash_lo) *out_hash_lo = r.content_hash.lo;
  if (out_hash_hi) *out_hash_hi = r.content_hash.hi;
  if (out_gdp_bytes) *out_gdp_bytes = r.gdp_bytes;
  if (out_dsa_handle_count) *out_dsa_handle_count = r.dsa_handle_count;
  return 1;
}

int nc16_radix_restore(void* handle, uint64_t node_id, uint8_t* out_gdp_state,
                       uint64_t gdp_capacity, void* out_dsa_handles,
                       uint32_t max_dsa_handles, uint64_t* out_gdp_bytes,
                       uint32_t* out_dsa_count) {
  if (!handle) return -EINVAL;
  return static_cast<nc16::RadixPrefixCache*>(handle)->RestoreCheckpoint(
      node_id, out_gdp_state, gdp_capacity,
      static_cast<nc16::DsaPageHandle*>(out_dsa_handles), max_dsa_handles,
      out_gdp_bytes, out_dsa_count);
}

int nc16_radix_pin(void* handle, uint64_t node_id, int pinned) {
  if (!handle) return -EINVAL;
  return static_cast<nc16::RadixPrefixCache*>(handle)->PinCheckpoint(
      node_id, pinned != 0);
}

int nc16_radix_delete(void* handle, uint64_t node_id) {
  if (!handle) return -EINVAL;
  return static_cast<nc16::RadixPrefixCache*>(handle)->DeleteCheckpoint(node_id);
}

uint32_t nc16_radix_get_kv_refcount(void* handle, uint32_t layer_id,
                                    uint64_t ssd_offset) {
  if (!handle) return 0;
  return static_cast<nc16::RadixPrefixCache*>(handle)->GetKvPageRefCount(
      layer_id, ssd_offset);
}

uint64_t nc16_radix_live_kv_pages(void* handle) {
  if (!handle) return 0;
  return static_cast<nc16::RadixPrefixCache*>(handle)->LiveKvPageCount();
}

uint32_t nc16_radix_evict_to_budget(void* handle, uint64_t target_bytes) {
  if (!handle) return 0;
  return static_cast<nc16::RadixPrefixCache*>(handle)->EvictToBudget(
      target_bytes);
}

void nc16_radix_stats(void* handle, uint64_t* out_inserts,
                      uint64_t* out_dedup_hits, uint64_t* out_lookup_calls,
                      uint64_t* out_prefix_hits, uint64_t* out_prefix_misses,
                      uint64_t* out_restores, uint64_t* out_evictions,
                      uint64_t* out_crc_errors, uint64_t* out_tokens_skipped,
                      uint64_t* out_resident_bytes,
                      uint64_t* out_peak_resident_bytes,
                      uint32_t* out_cached_checkpoints,
                      uint32_t* out_total_nodes) {
  if (!handle) return;
  const auto& s = static_cast<nc16::RadixPrefixCache*>(handle)->Stats();
  if (out_inserts) *out_inserts = s.inserts;
  if (out_dedup_hits) *out_dedup_hits = s.dedup_hits;
  if (out_lookup_calls) *out_lookup_calls = s.lookup_calls;
  if (out_prefix_hits) *out_prefix_hits = s.prefix_hits;
  if (out_prefix_misses) *out_prefix_misses = s.prefix_misses;
  if (out_restores) *out_restores = s.restores;
  if (out_evictions) *out_evictions = s.evictions;
  if (out_crc_errors) *out_crc_errors = s.crc_errors;
  if (out_tokens_skipped) *out_tokens_skipped = s.tokens_skipped_total;
  if (out_resident_bytes) *out_resident_bytes = s.resident_bytes;
  if (out_peak_resident_bytes) *out_peak_resident_bytes = s.peak_resident_bytes;
  if (out_cached_checkpoints) *out_cached_checkpoints = s.cached_checkpoints;
  if (out_total_nodes) *out_total_nodes = s.total_nodes;
}

void nc16_radix_stats_ext(void* handle, uint64_t* out_ram_hits,
                          uint64_t* out_ssd_spill_hits,
                          uint64_t* out_spills_to_ssd,
                          uint64_t* out_ssd_restores,
                          uint64_t* out_ssd_evictions,
                          uint64_t* out_ssd_bytes_used,
                          uint32_t* out_spilled_checkpoints,
                          uint64_t* out_raw_gdp_resident,
                          uint64_t* out_stored_gdp_resident,
                          uint64_t* out_edge_splits,
                          uint64_t* out_zero_copy_forks,
                          uint64_t* out_kv_cow_copies,
                          uint64_t* out_kv_pages_freed,
                          double* out_compress_ms, double* out_decompress_ms,
                          double* out_spill_write_ms,
                          double* out_spill_read_ms) {
  if (!handle) return;
  const auto& s = static_cast<nc16::RadixPrefixCache*>(handle)->Stats();
  if (out_ram_hits) *out_ram_hits = s.ram_hits;
  if (out_ssd_spill_hits) *out_ssd_spill_hits = s.ssd_spill_hits;
  if (out_spills_to_ssd) *out_spills_to_ssd = s.spills_to_ssd;
  if (out_ssd_restores) *out_ssd_restores = s.ssd_restores;
  if (out_ssd_evictions) *out_ssd_evictions = s.ssd_evictions;
  if (out_ssd_bytes_used) *out_ssd_bytes_used = s.ssd_bytes_used;
  if (out_spilled_checkpoints) *out_spilled_checkpoints = s.spilled_checkpoints;
  if (out_raw_gdp_resident) *out_raw_gdp_resident = s.raw_gdp_bytes_resident;
  if (out_stored_gdp_resident) *out_stored_gdp_resident = s.stored_gdp_bytes_resident;
  if (out_edge_splits) *out_edge_splits = s.edge_splits;
  if (out_zero_copy_forks) *out_zero_copy_forks = s.zero_copy_forks;
  if (out_kv_cow_copies) *out_kv_cow_copies = s.kv_cow_copies;
  if (out_kv_pages_freed) *out_kv_pages_freed = s.kv_pages_freed;
  if (out_compress_ms) *out_compress_ms = s.compress_ms_total;
  if (out_decompress_ms) *out_decompress_ms = s.decompress_ms_total;
  if (out_spill_write_ms) *out_spill_write_ms = s.spill_write_ms_total;
  if (out_spill_read_ms) *out_spill_read_ms = s.spill_read_ms_total;
}

}  // extern "C"
