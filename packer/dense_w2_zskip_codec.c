/* Copyright 2026 NemoChonk-16G Contributors
 * NC16-DWZ codec implementation. See dense_w2_zskip_codec.h for the format.
 * All tANS mechanics (MapSym / EncStep / LSB-first writer / LUT entry layout)
 * are bit-identical to runtime/k1_repack.cc and packer/tans_codec.c. */

#include "dense_w2_zskip_codec.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define DWZ_TABLE_SIZE 1024U
#define DWZ_ESC_SYM 60U
#define DWZ_DMIN (-9)
#define DWZ_DMAX 5
#define DWZ_SENTINEL_WORDS 64U

typedef struct {
    uint16_t val;
    uint8_t nb;
} dwz_bit_op_t;

typedef struct {
    uint32_t* out;
    size_t cap;
    size_t len;
    uint64_t bb;
    uint32_t ba;
} dwz_bit_writer_t;

static inline void dwz_bw_init(dwz_bit_writer_t* b, uint32_t* buf, size_t cap) {
    b->out = buf;
    b->cap = cap;
    b->len = 0;
    b->bb = 0;
    b->ba = 0;
}

static inline void dwz_bw_put(dwz_bit_writer_t* b, uint32_t val, uint32_t nb) {
    b->bb |= ((uint64_t)val << b->ba);
    b->ba += nb;
    while (b->ba >= 32U) {
        b->out[b->len++] = (uint32_t)(b->bb & 0xFFFFFFFFULL);
        b->bb >>= 32;
        b->ba -= 32U;
    }
}

static inline void dwz_bw_flush(dwz_bit_writer_t* b) {
    if (b->ba > 0U) {
        b->out[b->len++] = (uint32_t)(b->bb & 0xFFFFFFFFULL);
        b->bb = 0;
        b->ba = 0;
    }
}

static inline uint8_t dwz_map_sym(uint8_t de, uint8_t m2) {
    const int sd = (int)(int8_t)de;
    if (sd >= DWZ_DMIN && sd <= DWZ_DMAX) {
        return (uint8_t)(((sd - DWZ_DMIN) << 2) | (m2 & 3U));
    }
    return (uint8_t)DWZ_ESC_SYM;
}

/* Bit-identical to k1_repack.cc EncStep. */
static inline void dwz_enc_step(const tans_bf16_v5_table_t* tbl, uint8_t sym,
                                uint32_t* st, dwz_bit_op_t* op) {
    const tans_enc_sym_t* es = &tbl->esym[sym];
    const uint32_t x = *st + DWZ_TABLE_SIZE;
    uint32_t nb = es->nb_base;
    if ((x >> nb) < (uint32_t)es->freq) {
        nb--;
    }
    op->val = (uint16_t)(x & ((1U << nb) - 1U));
    op->nb = (uint8_t)nb;
    const uint32_t y = x >> nb;
    *st = tbl->enc_state[es->cum + (y - (uint32_t)es->freq)];
}

/* Encode one chain (S weights in wchain) into lane_buf; returns word count. */
static uint32_t dwz_encode_chain(const tans_bf16_v5_table_t* tbl,
                                 const uint16_t* wchain, uint32_t S, uint8_t b,
                                 dwz_bit_op_t* ops, uint16_t* esc_raw, uint8_t* is_esc,
                                 uint32_t* lane_buf, size_t lane_cap) {
    const uint32_t n_pairs = S / 2U;
    uint32_t st[2] = {0U, 0U};
    for (uint32_t lane2 = 0; lane2 < 2U; ++lane2) {
        for (uint32_t pair = n_pairs; pair-- > 0U;) {
            const uint32_t idx = pair * 2U + lane2;
            const uint16_t v = wchain[idx];
            const uint8_t e = (uint8_t)((v >> 7) & 0xFFU);
            const uint8_t m2 = (uint8_t)((v >> 5) & 3U);
            const uint8_t de = (uint8_t)(e - b);
            uint8_t sym = dwz_map_sym(de, m2);
            if (tbl->esym[sym].freq == 0U) sym = (uint8_t)DWZ_ESC_SYM;
            is_esc[idx] = (sym == DWZ_ESC_SYM) ? 1U : 0U;
            esc_raw[idx] = (uint16_t)(((uint16_t)de << 2) | m2);
            dwz_enc_step(tbl, sym, &st[lane2], &ops[idx]);
        }
    }
    dwz_bit_writer_t bw;
    dwz_bw_init(&bw, lane_buf, lane_cap);
    dwz_bw_put(&bw, st[0] & 0x3FFU, 10U);
    dwz_bw_put(&bw, st[1] & 0x3FFU, 10U);
    for (uint32_t pair = 0; pair < n_pairs; ++pair) {
        const uint32_t i0 = pair * 2U;
        const uint32_t i1 = i0 + 1U;
        if (is_esc[i0]) dwz_bw_put(&bw, esc_raw[i0], 10U);
        if (is_esc[i1]) dwz_bw_put(&bw, esc_raw[i1], 10U);
        dwz_bw_put(&bw, ops[i0].val, ops[i0].nb);
        dwz_bw_put(&bw, ops[i1].val, ops[i1].nb);
    }
    dwz_bw_flush(&bw);
    return (uint32_t)bw.len;
}

size_t dwz_stream_bound(uint32_t n_rows, uint32_t k_in) {
    const uint32_t S = n_rows / 64U;
    const uint64_t per_chain_words = (20ULL + (uint64_t)S * 19ULL + 31ULL) / 32ULL + 2ULL;
    return (size_t)((uint64_t)k_in * 64ULL * per_chain_words + DWZ_SENTINEL_WORDS + 64ULL);
}

void dwz_compute_base_col(const uint16_t* w_bf16, uint32_t n_rows, uint32_t k_in,
                          uint8_t* base_col_out) {
    uint32_t* hist = (uint32_t*)calloc(256U, sizeof(uint32_t));
    if (!hist) return;
    for (uint32_t k = 0; k < k_in; ++k) {
        memset(hist, 0, 256U * sizeof(uint32_t));
        for (uint32_t r = 0; r < n_rows; ++r) {
            const uint16_t v = w_bf16[(size_t)r * k_in + k];
            hist[(v >> 7) & 0xFFU]++;
        }
        uint32_t best_b = 0;
        uint64_t best_esc = ~0ULL;
        for (uint32_t b = 0; b < 256U; ++b) {
            uint64_t esc = 0;
            for (uint32_t e = 0; e < 256U; ++e) {
                if (hist[e] == 0U) continue;
                const int sd = (int)(int8_t)(uint8_t)(e - b);
                if (sd < DWZ_DMIN || sd > DWZ_DMAX) esc += hist[e];
            }
            if (esc < best_esc) {
                best_esc = esc;
                best_b = b;
            }
        }
        base_col_out[k] = (uint8_t)best_b;
    }
    free(hist);
}

int dwz_encode(const tans_bf16_v5_table_t* tbl, const uint16_t* w_bf16,
               uint32_t n_rows, uint32_t k_in, const uint8_t* base_col,
               uint32_t* col_off_out, uint16_t* col_ml_out,
               uint32_t* stream_out, size_t stream_cap_words,
               size_t* stream_words_out, uint32_t* sm6_out, dwz_info_t* info_out) {
    if (!tbl || !w_bf16 || !base_col || !col_off_out || !col_ml_out || !stream_out ||
        !sm6_out || !stream_words_out) {
        return -1;
    }
    if (n_rows == 0U || (n_rows & 63U) != 0U || k_in == 0U) return -2;
    const uint32_t S = n_rows / 64U;
    if (S == 0U || (S & 15U) != 0U) return -3; /* need whole K16 sm6 tiles */
    const uint32_t n_tiles = S / 16U;

    const size_t lane_cap = (size_t)(S * 2U + 8U);
    uint16_t* wchain = (uint16_t*)malloc((size_t)S * sizeof(uint16_t));
    dwz_bit_op_t* ops = (dwz_bit_op_t*)malloc((size_t)S * sizeof(dwz_bit_op_t));
    uint16_t* esc_raw = (uint16_t*)malloc((size_t)S * sizeof(uint16_t));
    uint8_t* is_esc = (uint8_t*)malloc((size_t)S);
    uint32_t* lane_bufs = (uint32_t*)malloc(64U * lane_cap * sizeof(uint32_t));
    uint32_t* lane_len = (uint32_t*)malloc(64U * sizeof(uint32_t));
    uint32_t* tile = NULL;
    size_t tile_cap = 0;
    if (!wchain || !ops || !esc_raw || !is_esc || !lane_bufs || !lane_len) {
        free(wchain); free(ops); free(esc_raw); free(is_esc); free(lane_bufs);
        free(lane_len); free(tile);
        return -4;
    }

    size_t cur = 0;
    uint64_t sum_lane_words = 0;
    uint64_t tile_words_sum = 0;
    for (uint32_t k = 0; k < k_in; ++k) {
        const uint8_t b = base_col[k];
        uint32_t ml = 0;
        for (uint32_t l = 0; l < 64U; ++l) {
            for (uint32_t s = 0; s < S; ++s) {
                wchain[s] = w_bf16[(size_t)(64U * s + l) * k_in + k];
            }
            /* sm6: n_tiles K16 tiles in the exact k1zskip layout */
            for (uint32_t t = 0; t < n_tiles; ++t) {
                uint32_t qv[4];
                for (uint32_t q = 0; q < 4U; ++q) {
                    const uint32_t i0 = t * 16U + q * 4U;
                    const uint32_t a0 = ((wchain[i0 + 0U] >> 10) & 0x20U) | (wchain[i0 + 0U] & 0x1FU);
                    const uint32_t a1 = ((wchain[i0 + 1U] >> 10) & 0x20U) | (wchain[i0 + 1U] & 0x1FU);
                    const uint32_t a2 = ((wchain[i0 + 2U] >> 10) & 0x20U) | (wchain[i0 + 2U] & 0x1FU);
                    const uint32_t a3 = ((wchain[i0 + 3U] >> 10) & 0x20U) | (wchain[i0 + 3U] & 0x1FU);
                    qv[q] = a0 | (a1 << 6) | (a2 << 12) | (a3 << 18);
                }
                const size_t base_sm = ((size_t)k * n_tiles + t) * 192U + l;
                sm6_out[base_sm + 0U] = qv[0] | ((qv[1] & 0xFFU) << 24);
                sm6_out[base_sm + 64U] = (qv[1] >> 8) | ((qv[2] & 0xFFFFU) << 16);
                sm6_out[base_sm + 128U] = (qv[2] >> 16) | (qv[3] << 8);
            }
            lane_len[l] = dwz_encode_chain(tbl, wchain, S, b, ops, esc_raw, is_esc,
                                           lane_bufs + (size_t)l * lane_cap, lane_cap);
            sum_lane_words += lane_len[l];
            if (lane_len[l] > ml) ml = lane_len[l];
        }
        const size_t tile_words = (size_t)ml * 64U;
        if (cur + tile_words + DWZ_SENTINEL_WORDS > stream_cap_words) {
            free(wchain); free(ops); free(esc_raw); free(is_esc); free(lane_bufs);
            free(lane_len); free(tile);
            return -10;
        }
        if (tile_cap < tile_words) {
            uint32_t* nt = (uint32_t*)realloc(tile, tile_words * sizeof(uint32_t));
            if (!nt) {
                free(wchain); free(ops); free(esc_raw); free(is_esc); free(lane_bufs);
                free(lane_len); free(tile);
                return -11;
            }
            tile = nt;
            tile_cap = tile_words;
        }
        memset(tile, 0, tile_words * sizeof(uint32_t));
        for (uint32_t l = 0; l < 64U; ++l) {
            const uint32_t* lb = lane_bufs + (size_t)l * lane_cap;
            for (uint32_t wi = 0; wi < lane_len[l]; ++wi) {
                tile[(size_t)wi * 64U + l] = lb[wi];
            }
        }
        col_off_out[k] = (uint32_t)cur;
        col_ml_out[k] = (uint16_t)ml;
        tile_words_sum += tile_words;
        memcpy(stream_out + cur, tile, tile_words * sizeof(uint32_t));
        cur += tile_words;
    }
    memset(stream_out + cur, 0, DWZ_SENTINEL_WORDS * sizeof(uint32_t));
    cur += DWZ_SENTINEL_WORDS;
    *stream_words_out = cur;

    if (info_out) {
        const uint64_t sm6_words = (uint64_t)k_in * n_tiles * 192U;
        info_out->n_rows = n_rows;
        info_out->k_in = k_in;
        info_out->chain_steps = S;
        info_out->n_tiles = n_tiles;
        info_out->stream_words = cur;
        info_out->sm6_words = sm6_words;
        info_out->dir_bytes = (uint64_t)k_in * 7U;
        info_out->payload_bytes = cur * 4U + sm6_words * 4U;
        info_out->total_bytes = info_out->payload_bytes + info_out->dir_bytes;
        info_out->sum_lane_words = sum_lane_words;
        info_out->tile_words = tile_words_sum;
    }

    free(wchain); free(ops); free(esc_raw); free(is_esc); free(lane_bufs);
    free(lane_len); free(tile);
    return 0;
}

/* Clean bit reader over one chain's lane-interleaved stream words. */
typedef struct {
    const uint32_t* stream;
    size_t stream_words;
    size_t pos; /* word index; advances by 64 (lane-interleaved tile) */
    uint64_t bb;
    int32_t ba;
} dwz_bit_reader_t;

static inline uint32_t dwz_br_word(dwz_bit_reader_t* r) {
    if (r->pos >= r->stream_words) return 0U;
    const uint32_t w = r->stream[r->pos];
    r->pos += 64U;
    return w;
}

static inline void dwz_br_refill(dwz_bit_reader_t* r, int32_t need) {
    while (r->ba < need) {
        r->bb |= (uint64_t)dwz_br_word(r) << (uint32_t)r->ba;
        r->ba += 32;
    }
}

static inline uint32_t dwz_br_take(dwz_bit_reader_t* r, uint32_t nb) {
    const uint32_t v = (uint32_t)(r->bb & ((1ULL << nb) - 1ULL));
    r->bb >>= nb;
    r->ba -= (int32_t)nb;
    return v;
}

int dwz_decode(const tans_bf16_v5_table_t* tbl, uint32_t n_rows, uint32_t k_in,
               const uint8_t* base_col, const uint32_t* col_off,
               const uint16_t* col_ml, const uint32_t* stream_u32,
               size_t stream_words, const uint32_t* sm6, uint16_t* dst_bf16) {
    if (!tbl || !base_col || !col_off || !col_ml || !stream_u32 || !sm6 || !dst_bf16) {
        return -1;
    }
    if (n_rows == 0U || (n_rows & 63U) != 0U || k_in == 0U) return -2;
    const uint32_t S = n_rows / 64U;
    if (S == 0U || (S & 15U) != 0U) return -3;
    const uint32_t n_tiles = S / 16U;
    const uint32_t n_pairs = S / 2U;
    const uint32_t* lut = tbl->lut;

    for (uint32_t k = 0; k < k_in; ++k) {
        const uint8_t b = base_col[k];
        const size_t coff = col_off[k];
        for (uint32_t l = 0; l < 64U; ++l) {
            dwz_bit_reader_t r;
            r.stream = stream_u32;
            r.stream_words = stream_words;
            r.pos = coff + l;
            const uint32_t w0 = dwz_br_word(&r);
            uint32_t st[2];
            st[0] = w0 & 0x3FFU;
            st[1] = (w0 >> 10) & 0x3FFU;
            r.bb = (uint64_t)(w0 >> 20);
            r.ba = 12;

            for (uint32_t pair = 0; pair < n_pairs; ++pair) {
                const uint32_t e[2] = {lut[st[0]], lut[st[1]]};
                uint32_t de[2], m2v[2];
                /* stream order per pair: esc_even, esc_odd, op_even, op_odd */
                for (uint32_t ph = 0; ph < 2U; ++ph) {
                    if (e[ph] & 0x80000000U) {
                        dwz_br_refill(&r, 10);
                        const uint32_t raw = dwz_br_take(&r, 10U);
                        de[ph] = raw >> 2;
                        m2v[ph] = raw & 3U;
                    } else {
                        const uint32_t sym = (e[ph] >> 24) & 0x3FU;
                        de[ph] = (uint32_t)(uint8_t)((int32_t)(sym >> 2) + DWZ_DMIN);
                        m2v[ph] = sym & 3U;
                    }
                }
                for (uint32_t ph = 0; ph < 2U; ++ph) {
                    const uint32_t nb = (e[ph] >> 10) & 15U;
                    const uint32_t mk = (e[ph] >> 14) & 0x1FFU;
                    dwz_br_refill(&r, (int32_t)nb);
                    st[ph] = (e[ph] & 0x3FFU) + (uint32_t)(r.bb & mk);
                    r.bb >>= nb;
                    r.ba -= (int32_t)nb;
                }
                /* sm6 6-bit fields + BF16 reconstruction for the pair's steps */
                for (uint32_t ph = 0; ph < 2U; ++ph) {
                    const uint32_t step = pair * 2U + ph;
                    const uint32_t tile = step / 16U;
                    const uint32_t within = step % 16U;
                    const size_t base_sm = ((size_t)k * n_tiles + tile) * 192U + l;
                    const uint32_t p0 = sm6[base_sm + 0U];
                    const uint32_t p1 = sm6[base_sm + 64U];
                    const uint32_t p2 = sm6[base_sm + 128U];
                    const uint32_t qv[4] = {
                        p0 & 0xFFFFFFU,
                        (p0 >> 24) | ((p1 & 0xFFFFU) << 8),
                        (p1 >> 16) | ((p2 & 0xFFU) << 16),
                        p2 >> 8,
                    };
                    const uint32_t a = (qv[within / 4U] >> ((within % 4U) * 6U)) & 0x3FU;
                    const uint32_t row = 64U * step + l;
                    dst_bf16[(size_t)row * k_in + k] = (uint16_t)(
                        ((a & 0x20U) << 10) |
                        ((uint32_t)(uint8_t)(de[ph] + b) << 7) |
                        (m2v[ph] << 5) |
                        (a & 0x1FU));
                }
            }
        }
    }
    return 0;
}

int dwz_gemv_parity(const uint16_t* w_bf16, uint32_t n_rows, uint32_t k_in,
                    const float* a, float* y_full_out, float* y_zskip_out) {
    if (!w_bf16 || !a) return -1;
    float* yf = y_full_out ? y_full_out : (float*)malloc((size_t)n_rows * sizeof(float));
    float* yz = y_zskip_out ? y_zskip_out : (float*)malloc((size_t)n_rows * sizeof(float));
    if (!yf || !yz) {
        if (!y_full_out) free(yf);
        if (!y_zskip_out) free(yz);
        return -2;
    }
    for (uint32_t n = 0; n < n_rows; ++n) {
        const uint16_t* row = w_bf16 + (size_t)n * k_in;
        float acc_f = 0.0f;
        float acc_z = 0.0f;
        for (uint32_t k = 0; k < k_in; ++k) {
            const uint32_t wu = ((uint32_t)row[k]) << 16;
            float wf;
            memcpy(&wf, &wu, sizeof(float));
            acc_f = fmaf(wf, a[k], acc_f);
            if (a[k] != 0.0f) {
                acc_z = fmaf(wf, a[k], acc_z);
            }
        }
        yf[n] = acc_f;
        yz[n] = acc_z;
    }
    const int same = (memcmp(yf, yz, (size_t)n_rows * sizeof(float)) == 0) ? 0 : 1;
    if (!y_full_out) free(yf);
    if (!y_zskip_out) free(yz);
    return same;
}
