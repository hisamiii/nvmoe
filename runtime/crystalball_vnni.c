/* Copyright 2026 NemoChonk-16G Contributors
 * Ultra-fast 1-Thread AVX-512 VNNI (vpdpbusd) inference kernel for the #1018
 * Crystal-Ball factorized router-predictor head (r=256/512 INT8, <= 0.5 ms @ B=16).
 *
 * Pure C11 + AVX-512 VNNI intrinsics (zero PyTorch, zero GPU/NPU touches).
 * Computes exact bit-identical int32 dot products using unsigned u8 activations
 * (a_i8 + 128) against K4-interleaved 16-row int8 weight micro-panels with
 * precomputed column-sum bias correction (-128 * sum_k W[j, k]).
 */

#include <immintrin.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* -------------------------------------------------------------------------
 * Hardware-accelerated Castagnoli CRC32C (polynomial 0x82F63B78)
 * ------------------------------------------------------------------------- */
uint32_t cb_crc32c(const uint8_t* data, size_t len, uint32_t init) {
  uint32_t crc = ~init;
  size_t i = 0;
#if defined(__SSE4_2__)
  uint64_t crc64 = (uint64_t)crc;
  while (i + 8 <= len) {
    uint64_t v;
    memcpy(&v, data + i, 8);
    crc64 = _mm_crc32_u64(crc64, v);
    i += 8;
  }
  crc = (uint32_t)crc64;
  while (i < len) {
    crc = _mm_crc32_u8(crc, data[i]);
    i++;
  }
#else
  for (; i < len; ++i) {
    crc ^= data[i];
    for (int b = 0; b < 8; ++b) {
      crc = (crc >> 1) ^ (0x82F63B78u & (uint32_t)(-(int32_t)(crc & 1u)));
    }
  }
#endif
  return ~crc;
}

/* -------------------------------------------------------------------------
 * Pack row-major int8 [N, K] (N % 16 == 0, K % 4 == 0) into K4-interleaved
 * 16-row micro-panels: [N/16, K/4, 16, 4] and compute per-row int32 sums.
 * ------------------------------------------------------------------------- */
void cb_pack_i8_k4_panels(const int8_t* w_rowmajor, int N, int K,
                          int8_t* out_panels, int32_t* out_col_sums) {
  const int n_panels = N / 16;
  const int k4 = K / 4;
  for (int j = 0; j < N; ++j) {
    const int8_t* row = w_rowmajor + (size_t)j * (size_t)K;
    int32_t s = 0;
    for (int k = 0; k < K; ++k) s += (int32_t)row[k];
    out_col_sums[j] = s;
  }
  for (int np = 0; np < n_panels; ++np) {
    int8_t* dst_panel = out_panels + (size_t)np * (size_t)k4 * 64u;
    for (int kb = 0; kb < k4; ++kb) {
      int8_t* dst = dst_panel + (size_t)kb * 64u;
      for (int lane = 0; lane < 16; ++lane) {
        const int8_t* src =
            w_rowmajor + (size_t)(np * 16 + lane) * (size_t)K + (size_t)kb * 4u;
        dst[lane * 4 + 0] = src[0];
        dst[lane * 4 + 1] = src[1];
        dst[lane * 4 + 2] = src[2];
        dst[lane * 4 + 3] = src[3];
      }
    }
  }
}

/* Dynamic per-row float32 -> uint8 (round(clamp(x / s, -127, 127)) + 128). */
static inline void quantize_rows_f32_to_u8(const float* x, int B, int K,
                                           uint8_t* out_u8, float* out_scales) {
  for (int p = 0; p < B; ++p) {
    const float* row = x + (size_t)p * (size_t)K;
    uint8_t* dst = out_u8 + (size_t)p * (size_t)K;
#if defined(__AVX512F__)
    __m512 vmax = _mm512_setzero_ps();
    const __m512 sign_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    int k = 0;
    for (; k + 16 <= K; k += 16) {
      __m512 v = _mm512_and_ps(_mm512_loadu_ps(row + k), sign_mask);
      vmax = _mm512_max_ps(vmax, v);
    }
    float amax = _mm512_reduce_max_ps(vmax);
    for (; k < K; ++k) {
      float a = fabsf(row[k]);
      if (a > amax) amax = a;
    }
    float scale = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
    float inv_s = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    out_scales[p] = scale;

    const __m512 vinv = _mm512_set1_ps(inv_s);
    const __m512 vlo = _mm512_set1_ps(-127.0f);
    const __m512 vhi = _mm512_set1_ps(127.0f);
    const __m512i v128 = _mm512_set1_epi32(128);
    k = 0;
    for (; k + 16 <= K; k += 16) {
      __m512 qf = _mm512_mul_ps(_mm512_loadu_ps(row + k), vinv);
      qf = _mm512_min_ps(_mm512_max_ps(qf, vlo), vhi);
      __m512i qi = _mm512_add_epi32(_mm512_cvtps_epi32(qf), v128);
      __m128i qu8 = _mm512_cvtusepi32_epi8(qi);
      _mm_storeu_si128((__m128i*)(dst + k), qu8);
    }
    for (; k < K; ++k) {
      float qf = row[k] * inv_s;
      if (qf < -127.0f) qf = -127.0f;
      if (qf > 127.0f) qf = 127.0f;
      int qi = (int)nearbyintf(qf) + 128;
      dst[k] = (uint8_t)qi;
    }
#else
    float amax = 0.0f;
    for (int k = 0; k < K; ++k) {
      float a = fabsf(row[k]);
      if (a > amax) amax = a;
    }
    float scale = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
    float inv_s = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    out_scales[p] = scale;
    for (int k = 0; k < K; ++k) {
      float qf = row[k] * inv_s;
      if (qf < -127.0f) qf = -127.0f;
      if (qf > 127.0f) qf = 127.0f;
      dst[k] = (uint8_t)((int)nearbyintf(qf) + 128);
    }
#endif
  }
}

#if defined(__AVX512F__)
/* Fast AVX-512 vectorized sigmoid(x) accurate to < 3e-7 across all finite floats. */
static inline __m512 fast_sigmoid_avx512(__m512 x) {
  const __m512 v_lo = _mm512_set1_ps(-18.0f);
  const __m512 v_hi = _mm512_set1_ps(18.0f);
  const __m512 v_log2e = _mm512_set1_ps(1.4426950408889634f);
  const __m512 v_ln2 = _mm512_set1_ps(0.6931471805599453f);
  const __m512 c1 = _mm512_set1_ps(1.0f);
  const __m512 c2 = _mm512_set1_ps(0.5f);
  const __m512 c3 = _mm512_set1_ps(0.16666667f);
  const __m512 c4 = _mm512_set1_ps(0.041666668f);
  const __m512 c5 = _mm512_set1_ps(0.008333334f);

  /* y = clamp(-x, -18, 18) -> exp(y) = 2^k * exp(r) */
  __m512 y = _mm512_sub_ps(_mm512_setzero_ps(), x);
  y = _mm512_min_ps(_mm512_max_ps(y, v_lo), v_hi);

  __m512 kf = _mm512_roundscale_ps(_mm512_mul_ps(y, v_log2e), _MM_FROUND_TO_NEAREST_INT);
  __m512 r = _mm512_fnmadd_ps(kf, v_ln2, y);

  __m512 poly = _mm512_fmadd_ps(c5, r, c4);
  poly = _mm512_fmadd_ps(poly, r, c3);
  poly = _mm512_fmadd_ps(poly, r, c2);
  poly = _mm512_fmadd_ps(poly, r, c1);
  poly = _mm512_fmadd_ps(poly, r, c1);

  __m512i ki = _mm512_cvtps_epi32(kf);
  __m512i exp_bits = _mm512_slli_epi32(_mm512_add_epi32(ki, _mm512_set1_epi32(127)), 23);
  __m512 ex = _mm512_mul_ps(poly, _mm512_castsi512_ps(exp_bits));
  return _mm512_div_ps(c1, _mm512_add_ps(c1, ex));
}
#endif

/* -------------------------------------------------------------------------
 * Shared Stage 1: H_draft[B, D] -> z_u8[B, R], s_z[B]
 *   u = H_draft @ W_shared^T
 *   z = SiLU(RMSNorm(u, norm_weight, rms_eps))
 * ------------------------------------------------------------------------- */
static void run_stage1_bottleneck(const float* h_draft, int B, int D, int R,
                                  const int8_t* w_shared_panels,
                                  const int32_t* w_shared_col_sum,
                                  const float* w_shared_scale,
                                  const float* norm_weight, float rms_eps,
                                  uint8_t* z_u8_out, float* s_z_out,
                                  float* u_scratch) {
  /* Stack buffers for B <= 16, D <= 4096 (<= 64 KiB) */
  uint8_t h_u8_buf[16 * 4096];
  float s_h[16];
  uint8_t* h_u8 = (B <= 16 && D <= 4096) ? h_u8_buf : (uint8_t*)malloc((size_t)B * (size_t)D);
  float* s_h_ptr = (B <= 16) ? s_h : (float*)malloc((size_t)B * sizeof(float));

  quantize_rows_f32_to_u8(h_draft, B, D, h_u8, s_h_ptr);

  const int r_panels = R / 16;
  const int k4 = D / 4;

#if defined(__AVX512VNNI__) && defined(__AVX512F__)
  /* Tile over batch in chunks of up to 8 rows (8 ZMM accumulators in regs) */
  for (int b0 = 0; b0 < B; b0 += 8) {
    const int nb = (B - b0 < 8) ? (B - b0) : 8;
    for (int rp = 0; rp < r_panels; ++rp) {
      const int8_t* panel = w_shared_panels + (size_t)rp * (size_t)k4 * 64u;
      __m512i acc0 = _mm512_setzero_si512();
      __m512i acc1 = _mm512_setzero_si512();
      __m512i acc2 = _mm512_setzero_si512();
      __m512i acc3 = _mm512_setzero_si512();
      __m512i acc4 = _mm512_setzero_si512();
      __m512i acc5 = _mm512_setzero_si512();
      __m512i acc6 = _mm512_setzero_si512();
      __m512i acc7 = _mm512_setzero_si512();

      const uint32_t* h0 = (const uint32_t*)(h_u8 + (size_t)(b0 + 0) * (size_t)D);
      const uint32_t* h1 = (nb > 1) ? (const uint32_t*)(h_u8 + (size_t)(b0 + 1) * (size_t)D) : h0;
      const uint32_t* h2 = (nb > 2) ? (const uint32_t*)(h_u8 + (size_t)(b0 + 2) * (size_t)D) : h0;
      const uint32_t* h3 = (nb > 3) ? (const uint32_t*)(h_u8 + (size_t)(b0 + 3) * (size_t)D) : h0;
      const uint32_t* h4 = (nb > 4) ? (const uint32_t*)(h_u8 + (size_t)(b0 + 4) * (size_t)D) : h0;
      const uint32_t* h5 = (nb > 5) ? (const uint32_t*)(h_u8 + (size_t)(b0 + 5) * (size_t)D) : h0;
      const uint32_t* h6 = (nb > 6) ? (const uint32_t*)(h_u8 + (size_t)(b0 + 6) * (size_t)D) : h0;
      const uint32_t* h7 = (nb > 7) ? (const uint32_t*)(h_u8 + (size_t)(b0 + 7) * (size_t)D) : h0;

      for (int kb = 0; kb < k4; ++kb) {
        __m512i wv = _mm512_loadu_si512((const void*)(panel + (size_t)kb * 64u));
        acc0 = _mm512_dpbusd_epi32(acc0, _mm512_set1_epi32((int32_t)h0[kb]), wv);
        if (nb > 1) acc1 = _mm512_dpbusd_epi32(acc1, _mm512_set1_epi32((int32_t)h1[kb]), wv);
        if (nb > 2) acc2 = _mm512_dpbusd_epi32(acc2, _mm512_set1_epi32((int32_t)h2[kb]), wv);
        if (nb > 3) acc3 = _mm512_dpbusd_epi32(acc3, _mm512_set1_epi32((int32_t)h3[kb]), wv);
        if (nb > 4) acc4 = _mm512_dpbusd_epi32(acc4, _mm512_set1_epi32((int32_t)h4[kb]), wv);
        if (nb > 5) acc5 = _mm512_dpbusd_epi32(acc5, _mm512_set1_epi32((int32_t)h5[kb]), wv);
        if (nb > 6) acc6 = _mm512_dpbusd_epi32(acc6, _mm512_set1_epi32((int32_t)h6[kb]), wv);
        if (nb > 7) acc7 = _mm512_dpbusd_epi32(acc7, _mm512_set1_epi32((int32_t)h7[kb]), wv);
      }

      const __m512i csum128 = _mm512_slli_epi32(
          _mm512_loadu_si512((const void*)(w_shared_col_sum + rp * 16)), 7);
      const __m512 wsc = _mm512_loadu_ps(w_shared_scale + rp * 16);

      __m512i accs[8] = {acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7};
      for (int bi = 0; bi < nb; ++bi) {
        __m512i corr = _mm512_sub_epi32(accs[bi], csum128);
        __m512 uf = _mm512_mul_ps(
            _mm512_cvtepi32_ps(corr),
            _mm512_mul_ps(wsc, _mm512_set1_ps(s_h_ptr[b0 + bi])));
        _mm512_storeu_ps(u_scratch + (size_t)(b0 + bi) * (size_t)R + rp * 16, uf);
      }
    }
  }
#else
  for (int p = 0; p < B; ++p) {
    const uint8_t* hp = h_u8 + (size_t)p * (size_t)D;
    for (int rp = 0; rp < r_panels; ++rp) {
      const int8_t* panel = w_shared_panels + (size_t)rp * (size_t)k4 * 64u;
      int32_t acc[16] = {0};
      for (int kb = 0; kb < k4; ++kb) {
        const int8_t* wblk = panel + (size_t)kb * 64u;
        const uint8_t a0 = hp[kb * 4 + 0];
        const uint8_t a1 = hp[kb * 4 + 1];
        const uint8_t a2 = hp[kb * 4 + 2];
        const uint8_t a3 = hp[kb * 4 + 3];
        for (int lane = 0; lane < 16; ++lane) {
          acc[lane] += (int32_t)a0 * (int32_t)wblk[lane * 4 + 0] +
                       (int32_t)a1 * (int32_t)wblk[lane * 4 + 1] +
                       (int32_t)a2 * (int32_t)wblk[lane * 4 + 2] +
                       (int32_t)a3 * (int32_t)wblk[lane * 4 + 3];
        }
      }
      for (int lane = 0; lane < 16; ++lane) {
        int j = rp * 16 + lane;
        u_scratch[(size_t)p * (size_t)R + j] =
            (float)(acc[lane] - 128 * w_shared_col_sum[j]) * s_h_ptr[p] * w_shared_scale[j];
      }
    }
  }
#endif

  /* RMSNorm + SiLU in-place on u_scratch[B, R] */
  for (int p = 0; p < B; ++p) {
    float* row = u_scratch + (size_t)p * (size_t)R;
    float ss = 0.0f;
    for (int j = 0; j < R; ++j) ss += row[j] * row[j];
    float inv_rms = 1.0f / sqrtf(ss / (float)R + rms_eps);
#if defined(__AVX512F__)
    const __m512 vinv = _mm512_set1_ps(inv_rms);
    for (int j = 0; j < R; j += 16) {
      __m512 v = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(row + j), vinv),
                               _mm512_loadu_ps(norm_weight + j));
      __m512 sig = fast_sigmoid_avx512(v);
      _mm512_storeu_ps(row + j, _mm512_mul_ps(v, sig));
    }
#else
    for (int j = 0; j < R; ++j) {
      float v = row[j] * inv_rms * norm_weight[j];
      row[j] = v / (1.0f + expf(-v));
    }
#endif
  }

  quantize_rows_f32_to_u8(u_scratch, B, R, z_u8_out, s_z_out);

  if (h_u8 != h_u8_buf) free(h_u8);
  if (s_h_ptr != s_h) free(s_h_ptr);
}

/* -------------------------------------------------------------------------
 * Full logits forward: H_draft[B, D] -> logits[B, L, E] (float32)
 * ------------------------------------------------------------------------- */
void cb_forward_logits_vnni(const float* h_draft, int B, int D, int R, int L, int E,
                            const int8_t* w_shared_panels,
                            const int32_t* w_shared_col_sum,
                            const float* w_shared_scale,
                            const float* norm_weight, float rms_eps,
                            const int8_t* w_route_panels,
                            const int32_t* w_route_col_sum,
                            const float* w_route_scale, const float* b_route,
                            float* out_logits) {
  uint8_t z_u8_buf[16 * 512];
  float s_z_buf[16];
  float u_buf[16 * 512];
  uint8_t* z_u8 = (B <= 16 && R <= 512) ? z_u8_buf : (uint8_t*)malloc((size_t)B * (size_t)R);
  float* s_z = (B <= 16) ? s_z_buf : (float*)malloc((size_t)B * sizeof(float));
  float* u_scr = (B <= 16 && R <= 512) ? u_buf : (float*)malloc((size_t)B * (size_t)R * sizeof(float));

  run_stage1_bottleneck(h_draft, B, D, R, w_shared_panels, w_shared_col_sum,
                        w_shared_scale, norm_weight, rms_eps, z_u8, s_z, u_scr);

  const int total_panels = (L * E) / 16;
  const int r4 = R / 4;

#if defined(__AVX512VNNI__) && defined(__AVX512F__)
  for (int b0 = 0; b0 < B; b0 += 8) {
    const int nb = (B - b0 < 8) ? (B - b0) : 8;
    const uint32_t* z0 = (const uint32_t*)(z_u8 + (size_t)(b0 + 0) * (size_t)R);
    const uint32_t* z1 = (nb > 1) ? (const uint32_t*)(z_u8 + (size_t)(b0 + 1) * (size_t)R) : z0;
    const uint32_t* z2 = (nb > 2) ? (const uint32_t*)(z_u8 + (size_t)(b0 + 2) * (size_t)R) : z0;
    const uint32_t* z3 = (nb > 3) ? (const uint32_t*)(z_u8 + (size_t)(b0 + 3) * (size_t)R) : z0;
    const uint32_t* z4 = (nb > 4) ? (const uint32_t*)(z_u8 + (size_t)(b0 + 4) * (size_t)R) : z0;
    const uint32_t* z5 = (nb > 5) ? (const uint32_t*)(z_u8 + (size_t)(b0 + 5) * (size_t)R) : z0;
    const uint32_t* z6 = (nb > 6) ? (const uint32_t*)(z_u8 + (size_t)(b0 + 6) * (size_t)R) : z0;
    const uint32_t* z7 = (nb > 7) ? (const uint32_t*)(z_u8 + (size_t)(b0 + 7) * (size_t)R) : z0;

    for (int ep = 0; ep < total_panels; ++ep) {
      const int8_t* panel = w_route_panels + (size_t)ep * (size_t)r4 * 64u;
      __m512i acc0 = _mm512_setzero_si512();
      __m512i acc1 = _mm512_setzero_si512();
      __m512i acc2 = _mm512_setzero_si512();
      __m512i acc3 = _mm512_setzero_si512();
      __m512i acc4 = _mm512_setzero_si512();
      __m512i acc5 = _mm512_setzero_si512();
      __m512i acc6 = _mm512_setzero_si512();
      __m512i acc7 = _mm512_setzero_si512();

      for (int kb = 0; kb < r4; ++kb) {
        __m512i wv = _mm512_loadu_si512((const void*)(panel + (size_t)kb * 64u));
        acc0 = _mm512_dpbusd_epi32(acc0, _mm512_set1_epi32((int32_t)z0[kb]), wv);
        if (nb > 1) acc1 = _mm512_dpbusd_epi32(acc1, _mm512_set1_epi32((int32_t)z1[kb]), wv);
        if (nb > 2) acc2 = _mm512_dpbusd_epi32(acc2, _mm512_set1_epi32((int32_t)z2[kb]), wv);
        if (nb > 3) acc3 = _mm512_dpbusd_epi32(acc3, _mm512_set1_epi32((int32_t)z3[kb]), wv);
        if (nb > 4) acc4 = _mm512_dpbusd_epi32(acc4, _mm512_set1_epi32((int32_t)z4[kb]), wv);
        if (nb > 5) acc5 = _mm512_dpbusd_epi32(acc5, _mm512_set1_epi32((int32_t)z5[kb]), wv);
        if (nb > 6) acc6 = _mm512_dpbusd_epi32(acc6, _mm512_set1_epi32((int32_t)z6[kb]), wv);
        if (nb > 7) acc7 = _mm512_dpbusd_epi32(acc7, _mm512_set1_epi32((int32_t)z7[kb]), wv);
      }

      const int base_idx = ep * 16;
      const __m512i csum128 = _mm512_slli_epi32(
          _mm512_loadu_si512((const void*)(w_route_col_sum + base_idx)), 7);
      const __m512 wsc = _mm512_loadu_ps(w_route_scale + base_idx);
      const __m512 bias = _mm512_loadu_ps(b_route + base_idx);

      __m512i accs[8] = {acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7};
      const size_t stride_le = (size_t)L * (size_t)E;
      for (int bi = 0; bi < nb; ++bi) {
        __m512i corr = _mm512_sub_epi32(accs[bi], csum128);
        __m512 lg = _mm512_fmadd_ps(
            _mm512_cvtepi32_ps(corr),
            _mm512_mul_ps(wsc, _mm512_set1_ps(s_z[b0 + bi])), bias);
        _mm512_storeu_ps(out_logits + (size_t)(b0 + bi) * stride_le + base_idx, lg);
      }
    }
  }
#else
  const size_t stride_le = (size_t)L * (size_t)E;
  for (int p = 0; p < B; ++p) {
    const uint8_t* zp = z_u8 + (size_t)p * (size_t)R;
    for (int ep = 0; ep < total_panels; ++ep) {
      const int8_t* panel = w_route_panels + (size_t)ep * (size_t)r4 * 64u;
      int32_t acc[16] = {0};
      for (int kb = 0; kb < r4; ++kb) {
        const int8_t* wblk = panel + (size_t)kb * 64u;
        const uint8_t a0 = zp[kb * 4 + 0];
        const uint8_t a1 = zp[kb * 4 + 1];
        const uint8_t a2 = zp[kb * 4 + 2];
        const uint8_t a3 = zp[kb * 4 + 3];
        for (int lane = 0; lane < 16; ++lane) {
          acc[lane] += (int32_t)a0 * (int32_t)wblk[lane * 4 + 0] +
                       (int32_t)a1 * (int32_t)wblk[lane * 4 + 1] +
                       (int32_t)a2 * (int32_t)wblk[lane * 4 + 2] +
                       (int32_t)a3 * (int32_t)wblk[lane * 4 + 3];
        }
      }
      int base_idx = ep * 16;
      for (int lane = 0; lane < 16; ++lane) {
        int idx = base_idx + lane;
        out_logits[(size_t)p * stride_le + idx] =
            (float)(acc[lane] - 128 * w_route_col_sum[idx]) * s_z[p] * w_route_scale[idx] +
            b_route[idx];
      }
    }
  }
#endif

  if (z_u8 != z_u8_buf) free(z_u8);
  if (s_z != s_z_buf) free(s_z);
  if (u_scr != u_buf) free(u_scr);
}

/* -------------------------------------------------------------------------
 * Fused Cold-Union Scorer (zero [B, L, E] DRAM writeback!):
 *   P_need(l, e) = 1.0 - prod_{p=0}^{B-1} (1.0 - w_p * sigmoid(logits[p, l, e]))
 * Skips resident panels when `resident_bitmap` is non-NULL (bit=1 -> resident).
 * Writes `out_p_need[L, E]` (0.0 for resident experts) AND returns number of
 * candidates with `p_need >= theta_w1` written into `out_cand_{layer,exp,prob}`.
 * ------------------------------------------------------------------------- */
int cb_score_cold_union_vnni(const float* h_draft, const float* path_weights,
                             int B, int D, int R, int L, int E,
                             const int8_t* w_shared_panels,
                             const int32_t* w_shared_col_sum,
                             const float* w_shared_scale,
                             const float* norm_weight, float rms_eps,
                             const int8_t* w_route_panels,
                             const int32_t* w_route_col_sum,
                             const float* w_route_scale, const float* b_route,
                             const uint64_t* resident_bitmap, float theta_w1,
                             float* out_p_need, uint16_t* out_cand_layer,
                             uint16_t* out_cand_exp, float* out_cand_prob,
                             int max_cands) {
  uint8_t z_u8_buf[16 * 512];
  float s_z_buf[16];
  float u_buf[16 * 512];
  uint8_t* z_u8 = (B <= 16 && R <= 512) ? z_u8_buf : (uint8_t*)malloc((size_t)B * (size_t)R);
  float* s_z = (B <= 16) ? s_z_buf : (float*)malloc((size_t)B * sizeof(float));
  float* u_scr = (B <= 16 && R <= 512) ? u_buf : (float*)malloc((size_t)B * (size_t)R * sizeof(float));

  run_stage1_bottleneck(h_draft, B, D, R, w_shared_panels, w_shared_col_sum,
                        w_shared_scale, norm_weight, rms_eps, z_u8, s_z, u_scr);

  const int total_panels = (L * E) / 16;
  const int r4 = R / 4;
  int n_cands = 0;

#if defined(__AVX512VNNI__) && defined(__AVX512F__)
  const __m512 v_one = _mm512_set1_ps(1.0f);
  const __m512 v_zero = _mm512_setzero_ps();
  const __m512 v_th = _mm512_set1_ps(theta_w1);

  for (int ep = 0; ep < total_panels; ++ep) {
    const int base_idx = ep * 16;
    uint16_t res_mask16 = 0u;
    if (resident_bitmap != NULL) {
      const uint64_t word = resident_bitmap[base_idx >> 6];
      res_mask16 = (uint16_t)((word >> (base_idx & 63)) & 0xFFFFu);
      if (res_mask16 == 0xFFFFu) {
        if (out_p_need != NULL) _mm512_storeu_ps(out_p_need + base_idx, v_zero);
        continue;
      }
    }

    const int8_t* panel = w_route_panels + (size_t)ep * (size_t)r4 * 64u;
    const __m512i csum128 = _mm512_slli_epi32(
        _mm512_loadu_si512((const void*)(w_route_col_sum + base_idx)), 7);
    const __m512 wsc = _mm512_loadu_ps(w_route_scale + base_idx);
    const __m512 bias = _mm512_loadu_ps(b_route + base_idx);

    __m512 miss_prod = v_one;

    if (B == 16) {
      /* Fast specialized B=16 path: 16 ZMM accumulators, single streaming pass over W_route! */
      __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
      __m512i a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
      __m512i a4 = _mm512_setzero_si512(), a5 = _mm512_setzero_si512();
      __m512i a6 = _mm512_setzero_si512(), a7 = _mm512_setzero_si512();
      __m512i a8 = _mm512_setzero_si512(), a9 = _mm512_setzero_si512();
      __m512i a10 = _mm512_setzero_si512(), a11 = _mm512_setzero_si512();
      __m512i a12 = _mm512_setzero_si512(), a13 = _mm512_setzero_si512();
      __m512i a14 = _mm512_setzero_si512(), a15 = _mm512_setzero_si512();

      const uint32_t* z0 = (const uint32_t*)(z_u8 + (size_t)0 * (size_t)R);
      const uint32_t* z1 = (const uint32_t*)(z_u8 + (size_t)1 * (size_t)R);
      const uint32_t* z2 = (const uint32_t*)(z_u8 + (size_t)2 * (size_t)R);
      const uint32_t* z3 = (const uint32_t*)(z_u8 + (size_t)3 * (size_t)R);
      const uint32_t* z4 = (const uint32_t*)(z_u8 + (size_t)4 * (size_t)R);
      const uint32_t* z5 = (const uint32_t*)(z_u8 + (size_t)5 * (size_t)R);
      const uint32_t* z6 = (const uint32_t*)(z_u8 + (size_t)6 * (size_t)R);
      const uint32_t* z7 = (const uint32_t*)(z_u8 + (size_t)7 * (size_t)R);
      const uint32_t* z8 = (const uint32_t*)(z_u8 + (size_t)8 * (size_t)R);
      const uint32_t* z9 = (const uint32_t*)(z_u8 + (size_t)9 * (size_t)R);
      const uint32_t* z10 = (const uint32_t*)(z_u8 + (size_t)10 * (size_t)R);
      const uint32_t* z11 = (const uint32_t*)(z_u8 + (size_t)11 * (size_t)R);
      const uint32_t* z12 = (const uint32_t*)(z_u8 + (size_t)12 * (size_t)R);
      const uint32_t* z13 = (const uint32_t*)(z_u8 + (size_t)13 * (size_t)R);
      const uint32_t* z14 = (const uint32_t*)(z_u8 + (size_t)14 * (size_t)R);
      const uint32_t* z15 = (const uint32_t*)(z_u8 + (size_t)15 * (size_t)R);

      for (int kb = 0; kb < r4; ++kb) {
        __m512i wv = _mm512_loadu_si512((const void*)(panel + (size_t)kb * 64u));
        a0 = _mm512_dpbusd_epi32(a0, _mm512_set1_epi32((int32_t)z0[kb]), wv);
        a1 = _mm512_dpbusd_epi32(a1, _mm512_set1_epi32((int32_t)z1[kb]), wv);
        a2 = _mm512_dpbusd_epi32(a2, _mm512_set1_epi32((int32_t)z2[kb]), wv);
        a3 = _mm512_dpbusd_epi32(a3, _mm512_set1_epi32((int32_t)z3[kb]), wv);
        a4 = _mm512_dpbusd_epi32(a4, _mm512_set1_epi32((int32_t)z4[kb]), wv);
        a5 = _mm512_dpbusd_epi32(a5, _mm512_set1_epi32((int32_t)z5[kb]), wv);
        a6 = _mm512_dpbusd_epi32(a6, _mm512_set1_epi32((int32_t)z6[kb]), wv);
        a7 = _mm512_dpbusd_epi32(a7, _mm512_set1_epi32((int32_t)z7[kb]), wv);
        a8 = _mm512_dpbusd_epi32(a8, _mm512_set1_epi32((int32_t)z8[kb]), wv);
        a9 = _mm512_dpbusd_epi32(a9, _mm512_set1_epi32((int32_t)z9[kb]), wv);
        a10 = _mm512_dpbusd_epi32(a10, _mm512_set1_epi32((int32_t)z10[kb]), wv);
        a11 = _mm512_dpbusd_epi32(a11, _mm512_set1_epi32((int32_t)z11[kb]), wv);
        a12 = _mm512_dpbusd_epi32(a12, _mm512_set1_epi32((int32_t)z12[kb]), wv);
        a13 = _mm512_dpbusd_epi32(a13, _mm512_set1_epi32((int32_t)z13[kb]), wv);
        a14 = _mm512_dpbusd_epi32(a14, _mm512_set1_epi32((int32_t)z14[kb]), wv);
        a15 = _mm512_dpbusd_epi32(a15, _mm512_set1_epi32((int32_t)z15[kb]), wv);
      }

      __m512i accs[16] = {a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15};
      for (int p = 0; p < 16; ++p) {
        const float wp = path_weights[p];
        if (wp <= 0.0f) continue;
        __m512 lg = _mm512_fmadd_ps(
            _mm512_cvtepi32_ps(_mm512_sub_epi32(accs[p], csum128)),
            _mm512_mul_ps(wsc, _mm512_set1_ps(s_z[p])), bias);
        __m512 q = fast_sigmoid_avx512(lg);
        __m512 term = _mm512_fnmadd_ps(_mm512_set1_ps(wp), q, v_one);
        miss_prod = _mm512_mul_ps(miss_prod, term);
      }
    } else {
      for (int b0 = 0; b0 < B; b0 += 8) {
        const int nb = (B - b0 < 8) ? (B - b0) : 8;
        __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
        __m512i a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
        __m512i a4 = _mm512_setzero_si512(), a5 = _mm512_setzero_si512();
        __m512i a6 = _mm512_setzero_si512(), a7 = _mm512_setzero_si512();
        const uint32_t* z0 = (const uint32_t*)(z_u8 + (size_t)(b0 + 0) * (size_t)R);
        const uint32_t* z1 = (nb > 1) ? (const uint32_t*)(z_u8 + (size_t)(b0 + 1) * (size_t)R) : z0;
        const uint32_t* z2 = (nb > 2) ? (const uint32_t*)(z_u8 + (size_t)(b0 + 2) * (size_t)R) : z0;
        const uint32_t* z3 = (nb > 3) ? (const uint32_t*)(z_u8 + (size_t)(b0 + 3) * (size_t)R) : z0;
        const uint32_t* z4 = (nb > 4) ? (const uint32_t*)(z_u8 + (size_t)(b0 + 4) * (size_t)R) : z0;
        const uint32_t* z5 = (nb > 5) ? (const uint32_t*)(z_u8 + (size_t)(b0 + 5) * (size_t)R) : z0;
        const uint32_t* z6 = (nb > 6) ? (const uint32_t*)(z_u8 + (size_t)(b0 + 6) * (size_t)R) : z0;
        const uint32_t* z7 = (nb > 7) ? (const uint32_t*)(z_u8 + (size_t)(b0 + 7) * (size_t)R) : z0;
        for (int kb = 0; kb < r4; ++kb) {
          __m512i wv = _mm512_loadu_si512((const void*)(panel + (size_t)kb * 64u));
          a0 = _mm512_dpbusd_epi32(a0, _mm512_set1_epi32((int32_t)z0[kb]), wv);
          if (nb > 1) a1 = _mm512_dpbusd_epi32(a1, _mm512_set1_epi32((int32_t)z1[kb]), wv);
          if (nb > 2) a2 = _mm512_dpbusd_epi32(a2, _mm512_set1_epi32((int32_t)z2[kb]), wv);
          if (nb > 3) a3 = _mm512_dpbusd_epi32(a3, _mm512_set1_epi32((int32_t)z3[kb]), wv);
          if (nb > 4) a4 = _mm512_dpbusd_epi32(a4, _mm512_set1_epi32((int32_t)z4[kb]), wv);
          if (nb > 5) a5 = _mm512_dpbusd_epi32(a5, _mm512_set1_epi32((int32_t)z5[kb]), wv);
          if (nb > 6) a6 = _mm512_dpbusd_epi32(a6, _mm512_set1_epi32((int32_t)z6[kb]), wv);
          if (nb > 7) a7 = _mm512_dpbusd_epi32(a7, _mm512_set1_epi32((int32_t)z7[kb]), wv);
        }
        __m512i accs[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
        for (int bi = 0; bi < nb; ++bi) {
          const float wp = path_weights[b0 + bi];
          if (wp <= 0.0f) continue;
          __m512 lg = _mm512_fmadd_ps(
              _mm512_cvtepi32_ps(_mm512_sub_epi32(accs[bi], csum128)),
              _mm512_mul_ps(wsc, _mm512_set1_ps(s_z[b0 + bi])), bias);
          __m512 q = fast_sigmoid_avx512(lg);
          __m512 term = _mm512_fnmadd_ps(_mm512_set1_ps(wp), q, v_one);
          miss_prod = _mm512_mul_ps(miss_prod, term);
        }
      }
    }

    __m512 p_need = _mm512_sub_ps(v_one, miss_prod);
    if (res_mask16 != 0u) {
      p_need = _mm512_mask_mov_ps(p_need, (__mmask16)res_mask16, v_zero);
    }
    if (out_p_need != NULL) {
      _mm512_storeu_ps(out_p_need + base_idx, p_need);
    }

    __mmask16 hit_mask = _mm512_cmp_ps_mask(p_need, v_th, _CMP_GE_OQ);
    if (hit_mask && out_cand_layer != NULL) {
      float p_arr[16];
      _mm512_storeu_ps(p_arr, p_need);
      unsigned int m = (unsigned int)hit_mask;
      while (m && n_cands < max_cands) {
        int lane = __builtin_ctz(m);
        m &= (m - 1u);
        int idx = base_idx + lane;
        out_cand_layer[n_cands] = (uint16_t)(idx / E);
        out_cand_exp[n_cands] = (uint16_t)(idx % E);
        out_cand_prob[n_cands] = p_arr[lane];
        n_cands++;
      }
    }
  }
#else
  for (int ep = 0; ep < total_panels; ++ep) {
    const int base_idx = ep * 16;
    const int8_t* panel = w_route_panels + (size_t)ep * (size_t)r4 * 64u;
    float miss_prod[16];
    for (int lane = 0; lane < 16; ++lane) miss_prod[lane] = 1.0f;
    for (int p = 0; p < B; ++p) {
      const float wp = path_weights[p];
      if (wp <= 0.0f) continue;
      const uint8_t* zp = z_u8 + (size_t)p * (size_t)R;
      int32_t acc[16] = {0};
      for (int kb = 0; kb < r4; ++kb) {
        const int8_t* wblk = panel + (size_t)kb * 64u;
        const uint8_t a0 = zp[kb * 4 + 0], a1 = zp[kb * 4 + 1];
        const uint8_t a2 = zp[kb * 4 + 2], a3 = zp[kb * 4 + 3];
        for (int lane = 0; lane < 16; ++lane) {
          acc[lane] += (int32_t)a0 * (int32_t)wblk[lane * 4 + 0] +
                       (int32_t)a1 * (int32_t)wblk[lane * 4 + 1] +
                       (int32_t)a2 * (int32_t)wblk[lane * 4 + 2] +
                       (int32_t)a3 * (int32_t)wblk[lane * 4 + 3];
        }
      }
      for (int lane = 0; lane < 16; ++lane) {
        int idx = base_idx + lane;
        float lg = (float)(acc[lane] - 128 * w_route_col_sum[idx]) * s_z[p] *
                       w_route_scale[idx] +
                   b_route[idx];
        float q = 1.0f / (1.0f + expf(-lg));
        miss_prod[lane] *= (1.0f - wp * q);
      }
    }
    for (int lane = 0; lane < 16; ++lane) {
      int idx = base_idx + lane;
      int is_res = 0;
      if (resident_bitmap != NULL) {
        is_res = (int)((resident_bitmap[idx >> 6] >> (idx & 63)) & 1ULL);
      }
      float pn = is_res ? 0.0f : (1.0f - miss_prod[lane]);
      if (out_p_need != NULL) out_p_need[idx] = pn;
      if (pn >= theta_w1 && out_cand_layer != NULL && n_cands < max_cands) {
        out_cand_layer[n_cands] = (uint16_t)(idx / E);
        out_cand_exp[n_cands] = (uint16_t)(idx % E);
        out_cand_prob[n_cands] = pn;
        n_cands++;
      }
    }
  }
#endif

  if (z_u8 != z_u8_buf) free(z_u8);
  if (s_z != s_z_buf) free(s_z);
  if (u_scr != u_buf) free(u_scr);
  return n_cands;
}
