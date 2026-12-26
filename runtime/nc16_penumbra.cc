// Copyright 2026 NemoChonk-16G Contributors
// nc16_penumbra.cc: modular split of nc16_decode_step.cc (behavior-identical).
#include "nc16_decode_internal.h"

#pragma GCC visibility push(hidden)
namespace nc16_decode_internal {

void DecodeOutputWeightRowBf16V3ToU16(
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

void DecodeOutputWeightGroupBf16V5ToU16(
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

uint64_t PenumbraHash64(const void* data, size_t len, uint64_t seed) {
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
                                  uint64_t* o_wrad,
                                  uint64_t* o_invd) {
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

void DecodeOutputWeightRowBf16ToF32(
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

}  // namespace nc16_decode_internal
#pragma GCC visibility pop

using namespace nc16_decode_internal;

extern "C" {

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

}  // extern "C"
