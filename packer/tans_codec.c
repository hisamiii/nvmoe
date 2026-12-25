#include "tans_codec.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* -------------------------------------------------------------------------- */
/* CRC32 (ISO 3309 / IEEE 802.3)                                              */
/* -------------------------------------------------------------------------- */

static uint32_t g_crc32_tab[256];
static int g_crc32_init = 0;

static void init_crc32_tab(void) {
    for (uint32_t i = 0; i < 256; i++) {
        uint32_t c = i;
        for (int j = 0; j < 8; j++) {
            c = (c & 1U) ? (0xEDB88320U ^ (c >> 1)) : (c >> 1);
        }
        g_crc32_tab[i] = c;
    }
    g_crc32_init = 1;
}

uint32_t nc16_crc32(const void *data, size_t len, uint32_t seed) {
    if (!g_crc32_init) init_crc32_tab();
    const uint8_t *p = (const uint8_t *)data;
    uint32_t c = ~seed;
    for (size_t i = 0; i < len; i++) {
        c = g_crc32_tab[(c ^ p[i]) & 0xFFU] ^ (c >> 8);
    }
    return ~c;
}

/* -------------------------------------------------------------------------- */
/* Constants & bit helpers                                                    */
/* -------------------------------------------------------------------------- */

static const int8_t kMxfp4Kvalues[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12,
};

static inline uint32_t tans_highbit(uint32_t v) {
    return 31U - (uint32_t)__builtin_clz(v);
}

/* -------------------------------------------------------------------------- */
/* Frequency normalization (bit-identical to tans_ref.normalize_frequencies)  */
/* -------------------------------------------------------------------------- */

int tans_normalize_counts(const uint64_t *counts, uint32_t alpha_size,
                          uint32_t table_log, uint32_t min_freq,
                          int16_t *norm_freq_out) {
    if (!counts || !norm_freq_out || alpha_size == 0 || alpha_size > NC16_MAX_ALPHA)
        return -1;
    if (table_log != NC16_TABLE_LOG) return -2;

    const uint32_t L = 1U << table_log;
    uint32_t active[NC16_MAX_ALPHA];
    uint32_t n_active = 0;
    uint64_t total = 0;

    memset(norm_freq_out, 0, alpha_size * sizeof(int16_t));
    for (uint32_t s = 0; s < alpha_size; s++) {
        if (counts[s] > 0) {
            active[n_active++] = s;
            total += counts[s];
        }
    }
    if (n_active == 0) {
        norm_freq_out[0] = (int16_t)L;
        return 0;
    }
    if (n_active > L) return -3;
    if (n_active * min_freq > L) min_freq = 1U;

    int64_t scaled[NC16_MAX_ALPHA];
    int64_t sum = 0;
    double scale = (double)L / (double)total;
    for (uint32_t i = 0; i < n_active; i++) {
        /* llrint matches numpy.round (round half to even) */
        int64_t v = (int64_t)llrint((double)counts[active[i]] * scale);
        if (v < (int64_t)min_freq) v = (int64_t)min_freq;
        scaled[i] = v;
        sum += v;
    }

    int64_t diff = (int64_t)L - sum;
    if (diff > 0) {
        /* Stable sort active indices by descending counts[active[i]] */
        uint32_t order[NC16_MAX_ALPHA];
        for (uint32_t i = 0; i < n_active; i++) order[i] = i;
        for (uint32_t i = 1; i < n_active; i++) {
            uint32_t key = order[i];
            uint64_t kc = counts[active[key]];
            uint32_t j = i;
            while (j > 0 && counts[active[order[j - 1]]] < kc) {
                order[j] = order[j - 1];
                j--;
            }
            order[j] = key;
        }
        for (int64_t k = 0; k < diff; k++) {
            scaled[order[(uint32_t)(k % (int64_t)n_active)]] += 1;
        }
    } else if (diff < 0) {
        /* Stable sort active indices by descending scaled[i] */
        uint32_t order[NC16_MAX_ALPHA];
        for (uint32_t i = 0; i < n_active; i++) order[i] = i;
        for (uint32_t i = 1; i < n_active; i++) {
            uint32_t key = order[i];
            int64_t ks = scaled[key];
            uint32_t j = i;
            while (j > 0 && scaled[order[j - 1]] < ks) {
                order[j] = order[j - 1];
                j--;
            }
            order[j] = key;
        }
        int64_t rem = -diff;
        uint32_t idx = 0;
        while (rem > 0) {
            uint32_t pos = order[idx % n_active];
            if (scaled[pos] > (int64_t)min_freq) {
                scaled[pos] -= 1;
                rem -= 1;
            }
            idx++;
        }
    }

    int64_t check = 0;
    for (uint32_t i = 0; i < n_active; i++) {
        norm_freq_out[active[i]] = (int16_t)scaled[i];
        check += scaled[i];
    }
    return (check == (int64_t)L) ? 0 : -4;
}

/* -------------------------------------------------------------------------- */
/* Table construction (bit-identical to tans_ref.TansTable)                   */
/* -------------------------------------------------------------------------- */

int tans_build_table(tans_table_t *tbl, const int16_t *norm_freq,
                     uint32_t alpha_size, uint32_t table_log) {
    if (!tbl || !norm_freq || alpha_size == 0 || alpha_size > NC16_MAX_ALPHA)
        return -1;
    if (table_log != NC16_TABLE_LOG) return -2;

    const uint32_t L = 1U << table_log;
    const uint32_t state_mask = L - 1U;
    const uint32_t step = NC16_SPREAD_STEP;

    memset(tbl, 0, sizeof(*tbl));
    tbl->table_log = (uint16_t)table_log;
    tbl->table_size = (uint16_t)L;
    tbl->alpha_size = (uint16_t)alpha_size;
    tbl->is_mxfp4 = (alpha_size <= 16U) ? 1U : 0U;

    int32_t sum = 0;
    uint16_t cum[NC16_MAX_ALPHA];
    uint16_t occ[NC16_MAX_ALPHA];
    for (uint32_t s = 0; s < alpha_size; s++) {
        int16_t f = norm_freq[s];
        if (f < 0) return -3;
        tbl->norm_freq[s] = f;
        cum[s] = (uint16_t)sum;
        occ[s] = (uint16_t)f;
        sum += f;
        if (f > 0) {
            tbl->esym[s].cum = cum[s];
            tbl->esym[s].freq = (uint16_t)f;
            tbl->esym[s].nb_base = (uint8_t)(table_log - tans_highbit((uint32_t)f));
        }
    }
    if (sum != (int32_t)L) return -4;

    /* Deterministic symbol spread matching tans_ref.py */
    uint32_t pos = 0;
    for (uint32_t s = 0; s < alpha_size; s++) {
        int32_t f = tbl->norm_freq[s];
        for (int32_t c = 0; c < f; c++) {
            tbl->sym_at[pos] = (uint8_t)s;
            pos = (pos + step) & state_mask;
        }
    }

    /* Populate GPU 4 KiB LUTs and exact inverse encode table */
    for (uint32_t x = 0; x < L; x++) {
        uint8_t s = tbl->sym_at[x];
        uint32_t f = (uint32_t)tbl->norm_freq[s];
        uint32_t y = (uint32_t)occ[s]++;
        uint32_t nb_bits = table_log - tans_highbit(y);
        if (nb_bits > 8U) return -5; /* requires min_freq >= 4 */
        uint32_t new_state_base = (y << nb_bits) - L;
        uint32_t mask = (1U << nb_bits) - 1U;

        uint32_t kval_u8 = (s < 16U) ? (uint32_t)(uint8_t)kMxfp4Kvalues[s] : (uint32_t)s;
        tbl->lut_mxfp4[x] = (kval_u8 << 24) | (mask << 14) | (nb_bits << 10) | new_state_base;
        tbl->lut_bf16[x]  = ((uint32_t)s << 23) | (mask << 14) | (nb_bits << 10) | new_state_base;
        tbl->enc_state[cum[s] + (y - f)] = (uint16_t)x;
    }
    return 0;
}

int tans_build_table_from_bytes(tans_table_t *tbl, const uint8_t *samples,
                                size_t n_samples, uint32_t alpha_size,
                                uint32_t table_log, uint32_t min_freq) {
    if (!tbl || (n_samples > 0 && !samples) || alpha_size == 0 || alpha_size > NC16_MAX_ALPHA)
        return -1;
    uint64_t counts[NC16_MAX_ALPHA];
    memset(counts, 0, sizeof(counts));
    for (size_t i = 0; i < n_samples; i++) {
        uint8_t s = samples[i];
        if (s >= alpha_size) return -2;
        counts[s]++;
    }
    int16_t norm_freq[NC16_MAX_ALPHA];
    int rc = tans_normalize_counts(counts, alpha_size, table_log, min_freq, norm_freq);
    if (rc != 0) return rc;
    return tans_build_table(tbl, norm_freq, alpha_size, table_log);
}

/* -------------------------------------------------------------------------- */
/* Internal bit-op encoder & LSB-first u32 packer (exact match to tans_ref)   */
/* -------------------------------------------------------------------------- */

typedef struct bit_op {
    uint16_t val;
    uint8_t  nb;
} bit_op_t;

/* Encode a single strided symbol sequence into forward-order ops[0..n_syms-1].
 * Matches TansTable.encode_row_ops() bit-for-bit (starts from state = 0). */
static inline int encode_strided_ops(const tans_table_t *tbl,
                                     const uint8_t *syms, size_t n_syms, size_t stride,
                                     uint16_t *init_state_out, bit_op_t *ops_out) {
    const uint32_t L = NC16_TABLE_SIZE;
    uint32_t state = 0;
    for (size_t idx = n_syms; idx > 0; idx--) {
        uint8_t s = syms[(idx - 1U) * stride];
        const tans_enc_sym_t es = tbl->esym[s];
        if (es.freq == 0) return -1;
        uint32_t f = (uint32_t)es.freq;
        uint32_t x_full = state + L;
        uint32_t nb = (uint32_t)es.nb_base;
        uint32_t y = x_full >> nb;
        if (y >= 2U * f) {
            nb += 1U;
            y = x_full >> nb;
        } else if (y < f) {
            nb -= 1U;
            y = x_full >> nb;
        }
        uint32_t bits = x_full & ((1U << nb) - 1U);
        state = tbl->enc_state[es.cum + (y - f)];
        ops_out[idx - 1U].val = (uint16_t)bits;
        ops_out[idx - 1U].nb  = (uint8_t)nb;
    }
    *init_state_out = (uint16_t)state;
    return 0;
}

typedef struct u32_bitwriter {
    uint64_t bitbuf;
    uint32_t bits_avail;
    uint32_t *words;
    size_t   len;
    size_t   cap;
} u32_bitwriter_t;

static inline void bw_init(u32_bitwriter_t *bw, uint32_t *buf, size_t cap) {
    bw->bitbuf = 0;
    bw->bits_avail = 0;
    bw->words = buf;
    bw->len = 0;
    bw->cap = cap;
}

static inline int bw_put(u32_bitwriter_t *bw, uint32_t val, uint32_t nb) {
    if (nb == 0U) return 0;
    uint32_t mask = (nb >= 32U) ? 0xFFFFFFFFU : ((1U << nb) - 1U);
    bw->bitbuf |= ((uint64_t)(val & mask)) << bw->bits_avail;
    bw->bits_avail += nb;
    while (bw->bits_avail >= 32U) {
        if (bw->len >= bw->cap) return -1;
        bw->words[bw->len++] = (uint32_t)(bw->bitbuf & 0xFFFFFFFFULL);
        bw->bitbuf >>= 32;
        bw->bits_avail -= 32U;
    }
    return 0;
}

static inline int bw_flush(u32_bitwriter_t *bw) {
    if (bw->bits_avail > 0U) {
        if (bw->len >= bw->cap) return -1;
        bw->words[bw->len++] = (uint32_t)(bw->bitbuf & 0xFFFFFFFFULL);
        bw->bitbuf = 0;
        bw->bits_avail = 0;
    }
    return 0;
}

/* -------------------------------------------------------------------------- */
/* Stream upper bounds                                                        */
/* -------------------------------------------------------------------------- */

size_t tans_w64_bf16_stream_bound(size_t n, size_t k) {
    size_t n_grp = (n + 63U) / 64U;
    size_t max_row_words = (k * 8U + 31U) / 32U + 2U;
    return n_grp * max_row_words * 64U + 128U;
}

size_t tans_w64_bf16_w2_zskip_stream_bound(size_t n, size_t k) {
    size_t n_tiles = n / 768U;
    /* Each (k, nt) tile has 12 symbols/lane * <= 8 bits + 20 init bits = <= 116 bits = 4 u32 */
    return k * n_tiles * 4U * 64U + 128U;
}

size_t tans_w64_mxfp4_rows_stream_bound(size_t n, size_t n_blocks) {
    size_t n_grp = (n + 63U) / 64U;
    /* Per block: <= 10 scale bits + 32 * 8 nibble bits = 266 bits */
    size_t max_row_words = (n_blocks * 266U + 31U) / 32U + 2U;
    return n_grp * max_row_words * 64U + 128U;
}

size_t tans_w64_mxfp4_w2_zskip_stream_bound(size_t n_cols) {
    /* Each column tile: <= 4 u32 rows x 64 lanes, plus 2 sentinel rows (128 u32) at end */
    return n_cols * 4U * 64U + 128U;
}

/* -------------------------------------------------------------------------- */
/* 1. BF16 Row-Major 4-Way Wave64 Pack & Decode                               */
/* -------------------------------------------------------------------------- */

int tans_pack_bf16_w64(const tans_table_t *tbl, const uint16_t *w_bf16,
                       size_t n, size_t k,
                       int32_t *row_meta_out,
                       uint32_t *stream_out, size_t stream_cap_words,
                       size_t *stream_words_out,
                       uint8_t *sm_out) {
    if (!tbl || !w_bf16 || !row_meta_out || !stream_out || !stream_words_out || !sm_out)
        return -1;
    if (n == 0 || k == 0 || (k & 15U) != 0) return -2;

    const size_t k4 = k / 4U;
    const size_t k16 = k / 16U;
    const size_t n_grp = (n + 63U) / 64U;
    const size_t max_w_per_row = (k * 8U + 31U) / 32U + 2U;

    uint8_t *row_exp = (uint8_t *)malloc(k);
    bit_op_t *ops0 = (bit_op_t *)malloc(k4 * sizeof(bit_op_t));
    bit_op_t *ops1 = (bit_op_t *)malloc(k4 * sizeof(bit_op_t));
    bit_op_t *ops2 = (bit_op_t *)malloc(k4 * sizeof(bit_op_t));
    bit_op_t *ops3 = (bit_op_t *)malloc(k4 * sizeof(bit_op_t));
    uint32_t *grp_words = (uint32_t *)malloc(64U * max_w_per_row * sizeof(uint32_t));
    size_t grp_lens[64];

    if (!row_exp || !ops0 || !ops1 || !ops2 || !ops3 || !grp_words) {
        free(row_exp); free(ops0); free(ops1); free(ops2); free(ops3); free(grp_words);
        return -3;
    }

    /* Zero sm_out so padded tail rows (r >= n) are exact 0 */
    memset(sm_out, 0, n_grp * k16 * 64U * 16U);

    size_t cur_base = 0;
    int rc = 0;

    for (size_t g = 0; g < n_grp && rc == 0; g++) {
        size_t r0 = g * 64U;
        size_t r1 = (r0 + 64U < n) ? (r0 + 64U) : n;
        size_t max_len = 0;

        for (size_t l = 0; l < 64U; l++) grp_lens[l] = 0;

        for (size_t r = r0; r < r1; r++) {
            size_t l = r - r0;
            const uint16_t *wrow = w_bf16 + r * k;
            for (size_t j = 0; j < k16; j++) {
                uint8_t *sm_dst = sm_out + ((g * k16 + j) * 64U + l) * 16U;
                size_t col0 = j * 16U;
                for (size_t c = 0; c < 16U; c++) {
                    uint16_t u = wrow[col0 + c];
                    row_exp[col0 + c] = (uint8_t)((u >> 7) & 0xFFU);
                    sm_dst[c] = (uint8_t)(((u >> 8) & 0x80U) | (u & 0x7FU));
                }
            }

            uint16_t st0 = 0, st1 = 0, st2 = 0, st3 = 0;
            if (encode_strided_ops(tbl, row_exp + 0, k4, 4U, &st0, ops0) != 0 ||
                encode_strided_ops(tbl, row_exp + 1, k4, 4U, &st1, ops1) != 0 ||
                encode_strided_ops(tbl, row_exp + 2, k4, 4U, &st2, ops2) != 0 ||
                encode_strided_ops(tbl, row_exp + 3, k4, 4U, &st3, ops3) != 0) {
                rc = -4;
                break;
            }
            row_meta_out[r * 3U + 0] = (int32_t)(((uint32_t)st1 << 16) | (uint32_t)st0);
            row_meta_out[r * 3U + 1] = (int32_t)(((uint32_t)st3 << 16) | (uint32_t)st2);

            u32_bitwriter_t bw;
            bw_init(&bw, grp_words + l * max_w_per_row, max_w_per_row);
            for (size_t j = 0; j < k4; j++) {
                bw_put(&bw, ops0[j].val, ops0[j].nb);
                bw_put(&bw, ops1[j].val, ops1[j].nb);
                bw_put(&bw, ops2[j].val, ops2[j].nb);
                bw_put(&bw, ops3[j].val, ops3[j].nb);
            }
            if (bw_flush(&bw) != 0) { rc = -5; break; }
            grp_lens[l] = bw.len;
            if (bw.len > max_len) max_len = bw.len;
        }
        if (rc != 0) break;

        size_t tile_rows = max_len + 2U; /* +2 sentinel rows */
        size_t tile_words = tile_rows * 64U;
        if (cur_base + tile_words > stream_cap_words) { rc = -6; break; }

        uint32_t *tile = stream_out + cur_base;
        memset(tile, 0, tile_words * sizeof(uint32_t));
        for (size_t r = r0; r < r1; r++) {
            size_t l = r - r0;
            row_meta_out[r * 3U + 2] = (int32_t)(cur_base + l);
            const uint32_t *src_w = grp_words + l * max_w_per_row;
            size_t len = grp_lens[l];
            for (size_t wi = 0; wi < len; wi++) {
                tile[wi * 64U + l] = src_w[wi];
            }
        }
        cur_base += tile_words;
    }

    free(row_exp); free(ops0); free(ops1); free(ops2); free(ops3); free(grp_words);
    if (rc == 0) *stream_words_out = cur_base;
    return rc;
}

int tans_decode_bf16_w64(const tans_table_t *tbl, size_t n, size_t k,
                         const int32_t *row_meta,
                         const uint32_t *stream, size_t stream_words,
                         const uint8_t *sm_coalesced,
                         uint16_t *dst_bf16) {
    if (!tbl || !row_meta || !stream || !sm_coalesced || !dst_bf16) return -1;
    if (n == 0 || k == 0 || (k & 15U) != 0) return -2;

    const size_t k16 = k / 16U;
    const uint32_t *lut = tbl->lut_bf16;

    for (size_t r = 0; r < n; r++) {
        size_t g = r / 64U;
        size_t l = r & 63U;
        uint32_t p01 = (uint32_t)row_meta[r * 3U + 0];
        uint32_t p23 = (uint32_t)row_meta[r * 3U + 1];
        size_t pos = (size_t)(uint32_t)row_meta[r * 3U + 2];

        uint32_t s0 = p01 & 1023U;
        uint32_t s1 = (p01 >> 16) & 1023U;
        uint32_t s2 = p23 & 1023U;
        uint32_t s3 = (p23 >> 16) & 1023U;
        uint64_t bb = 0;
        int32_t ba = 0;

        uint16_t *out_row = dst_bf16 + r * k;
        for (size_t j = 0; j < k16; j++) {
            const uint8_t *sm16 = sm_coalesced + ((g * k16 + j) * 64U + l) * 16U;
            for (size_t q = 0; q < 4U; q++) {
                if (ba < 32) {
                    if (pos >= stream_words) return -3;
                    bb |= ((uint64_t)stream[pos]) << (uint32_t)ba;
                    ba += 32;
                    pos += 64U;
                }
                uint32_t e0 = lut[s0], e1 = lut[s1], e2 = lut[s2], e3 = lut[s3];
                uint32_t ents[4] = { e0, e1, e2, e3 };
                uint32_t st[4];
                uint32_t tot = 0;
                uint32_t bb32 = (uint32_t)bb;
                for (int lane = 0; lane < 4; lane++) {
                    uint32_t e = ents[lane];
                    uint32_t nb = (e >> 10) & 15U;
                    uint32_t mk = (e >> 14) & 255U;
                    st[lane] = (e & 1023U) + (bb32 & mk);
                    bb32 >>= nb;
                    tot += nb;
                    uint8_t exp_u8 = (uint8_t)((e >> 23) & 0xFFU);
                    uint8_t sm = sm16[q * 4U + (size_t)lane];
                    out_row[j * 16U + q * 4U + (size_t)lane] =
                        (uint16_t)(((uint32_t)(sm & 0x80U) << 8) | ((uint32_t)exp_u8 << 7) | (sm & 0x7FU));
                }
                s0 = st[0]; s1 = st[1]; s2 = st[2]; s3 = st[3];
                bb >>= tot;
                ba -= (int32_t)tot;
            }
        }
    }
    return 0;
}

/* -------------------------------------------------------------------------- */
/* Helper: K-major column wave64 u32 tile packer (12 rows x 64 lanes)         */
/* Matches tans_ref._pack_kmajor_col_wave64_u32() bit-for-bit!                */
/* -------------------------------------------------------------------------- */

static int pack_kmajor_col_tile(const tans_table_t *tbl,
                                const uint8_t col_12x64[12 * 64],
                                uint32_t *dst, size_t dst_cap,
                                size_t *words_written_out) {
    uint32_t lane_words[64][6];
    size_t lane_lens[64];
    size_t max_len = 1;

    for (size_t l = 0; l < 64U; l++) {
        uint8_t even[6], odd[6];
        for (size_t p = 0; p < 6U; p++) {
            even[p] = col_12x64[(2U * p) * 64U + l];
            odd[p]  = col_12x64[(2U * p + 1U) * 64U + l];
        }
        uint16_t st0 = 0, st1 = 0;
        bit_op_t ops0[6], ops1[6];
        if (encode_strided_ops(tbl, even, 6U, 1U, &st0, ops0) != 0 ||
            encode_strided_ops(tbl, odd,  6U, 1U, &st1, ops1) != 0) {
            return -1;
        }
        u32_bitwriter_t bw;
        bw_init(&bw, lane_words[l], 6U);
        bw_put(&bw, st0, 10U);
        bw_put(&bw, st1, 10U);
        for (size_t p = 0; p < 6U; p++) {
            bw_put(&bw, ops0[p].val, ops0[p].nb);
            bw_put(&bw, ops1[p].val, ops1[p].nb);
        }
        if (bw_flush(&bw) != 0) return -2;
        lane_lens[l] = bw.len;
        if (bw.len > max_len) max_len = bw.len;
    }

    /* Stream-end carries +2 sentinel rows once, so each column tile needs only max(max_len, 2) rows! */
    size_t tile_rows = (max_len < 2U) ? 2U : max_len;
    size_t tile_words = tile_rows * 64U;
    if (tile_words > dst_cap) return -3;

    memset(dst, 0, tile_words * sizeof(uint32_t));
    for (size_t l = 0; l < 64U; l++) {
        for (size_t wi = 0; wi < lane_lens[l]; wi++) {
            dst[wi * 64U + l] = lane_words[l][wi];
        }
    }
    *words_written_out = tile_words;
    return 0;
}

static int decode_kmajor_col_tile(const uint32_t *lut,
                                  const uint32_t *stream, size_t stream_words,
                                  size_t col_off,
                                  uint8_t out_sym_12x64[12 * 64],
                                  int is_bf16) {
    for (size_t l = 0; l < 64U; l++) {
        size_t pos = col_off + l;
        if (pos + 64U >= stream_words) return -1;
        uint32_t w0 = stream[pos];
        uint32_t w1 = stream[pos + 64U];
        size_t next_pos = pos + 128U;

        uint32_t st0 = w0 & 1023U;
        uint32_t st1 = (w0 >> 10) & 1023U;
        uint64_t bb = ((uint64_t)(w0 >> 20)) | (((uint64_t)w1) << 12);
        int32_t ba = 44;

        for (size_t p = 0; p < 6U; p++) {
            if (ba < 32 && p > 0) {
                if (next_pos >= stream_words) return -2;
                bb |= ((uint64_t)stream[next_pos]) << (uint32_t)ba;
                ba += 32;
                next_pos += 64U;
            }
            uint32_t e0 = lut[st0];
            uint32_t e1 = lut[st1];
            if (is_bf16) {
                out_sym_12x64[(2U * p) * 64U + l]      = (uint8_t)((e0 >> 23) & 0xFFU);
                out_sym_12x64[(2U * p + 1U) * 64U + l] = (uint8_t)((e1 >> 23) & 0xFFU);
            } else {
                /* Recover nibble index from sym_at (or lut kval); caller can pass sym_at */
                out_sym_12x64[(2U * p) * 64U + l]      = (uint8_t)(st0 & 0xFFU); /* unused in bf16 */
                out_sym_12x64[(2U * p + 1U) * 64U + l] = (uint8_t)(st1 & 0xFFU);
            }
            if (p < 5U) {
                uint32_t nb0 = (e0 >> 10) & 15U;
                uint32_t mk0 = (e0 >> 14) & 255U;
                uint32_t nb1 = (e1 >> 10) & 15U;
                uint32_t mk1 = (e1 >> 14) & 255U;
                uint32_t bb32 = (uint32_t)bb;
                st0 = (e0 & 1023U) + (bb32 & mk0);
                st1 = (e1 & 1023U) + ((bb32 >> nb0) & mk1);
                uint32_t tot = nb0 + nb1;
                bb >>= tot;
                ba -= (int32_t)tot;
            }
        }
    }
    return 0;
}

/* -------------------------------------------------------------------------- */
/* 2. BF16 K-Major Zero-Skip w2 Pack & Decode                                 */
/* -------------------------------------------------------------------------- */

int tans_pack_bf16_w2_zskip(const tans_table_t *tbl, const uint16_t *w_bf16,
                            size_t n, size_t k,
                            int32_t *col_off_out,
                            uint32_t *stream_out, size_t stream_cap_words,
                            size_t *stream_words_out,
                            int32_t *sm_i32_out) {
    if (!tbl || !w_bf16 || !col_off_out || !stream_out || !stream_words_out || !sm_i32_out)
        return -1;
    if (n == 0 || k == 0 || (n % 768U) != 0) return -2;

    const size_t n_tiles = n / 768U;
    uint8_t *sm_u8 = (uint8_t *)sm_i32_out;
    uint8_t col_exp[12 * 64];
    size_t cur = 0;

    for (size_t ki = 0; ki < k; ki++) {
        for (size_t nt = 0; nt < n_tiles; nt++) {
            col_off_out[ki * n_tiles + nt] = (int32_t)cur;
            uint8_t *sm_tile = sm_u8 + (ki * n_tiles + nt) * 64U * 12U;
            for (size_t r = 0; r < 12U; r++) {
                for (size_t l = 0; l < 64U; l++) {
                    size_t row = nt * 768U + r * 64U + l;
                    uint16_t u = w_bf16[row * k + ki];
                    col_exp[r * 64U + l] = (uint8_t)((u >> 7) & 0xFFU);
                    sm_tile[l * 12U + r] = (uint8_t)(((u >> 8) & 0x80U) | (u & 0x7FU));
                }
            }
            size_t written = 0;
            if (cur + 128U > stream_cap_words) return -3;
            int rc = pack_kmajor_col_tile(tbl, col_exp, stream_out + cur,
                                          stream_cap_words - cur - 128U, &written);
            if (rc != 0) return rc;
            cur += written;
        }
    }

    /* Append +2 sentinel rows (128 zero u32s) ONCE at stream end */
    if (cur + 128U > stream_cap_words) return -4;
    memset(stream_out + cur, 0, 128U * sizeof(uint32_t));
    cur += 128U;
    *stream_words_out = cur;
    return 0;
}

int tans_decode_bf16_w2_zskip(const tans_table_t *tbl, size_t n, size_t k,
                              const int32_t *col_off,
                              const uint32_t *stream, size_t stream_words,
                              const int32_t *sm_i32,
                              uint16_t *dst_bf16) {
    if (!tbl || !col_off || !stream || !sm_i32 || !dst_bf16) return -1;
    if (n == 0 || k == 0 || (n % 768U) != 0) return -2;

    const size_t n_tiles = n / 768U;
    const uint8_t *sm_u8 = (const uint8_t *)sm_i32;
    uint8_t col_exp[12 * 64];

    for (size_t ki = 0; ki < k; ki++) {
        for (size_t nt = 0; nt < n_tiles; nt++) {
            size_t coff = (size_t)(uint32_t)col_off[ki * n_tiles + nt];
            int rc = decode_kmajor_col_tile(tbl->lut_bf16, stream, stream_words, coff, col_exp, 1);
            if (rc != 0) return rc;
            const uint8_t *sm_tile = sm_u8 + (ki * n_tiles + nt) * 64U * 12U;
            for (size_t r = 0; r < 12U; r++) {
                for (size_t l = 0; l < 64U; l++) {
                    size_t row = nt * 768U + r * 64U + l;
                    uint8_t exp_u8 = col_exp[r * 64U + l];
                    uint8_t sm = sm_tile[l * 12U + r];
                    dst_bf16[row * k + ki] =
                        (uint16_t)(((uint32_t)(sm & 0x80U) << 8) | ((uint32_t)exp_u8 << 7) | (sm & 0x7FU));
                }
            }
        }
    }
    return 0;
}

/* -------------------------------------------------------------------------- */
/* 3. MXFP4 Row-Major 4-Way Wave64 Pack & Decode (with 1-bit+escape E8M0)     */
/* -------------------------------------------------------------------------- */

static inline void bw_put_e8m0(u32_bitwriter_t *bw, uint8_t e, uint8_t base_e8m0) {
    if (e == base_e8m0) {
        bw_put(bw, 0U, 1U);
    } else if (e == (uint8_t)(base_e8m0 + 1U)) {
        bw_put(bw, 1U, 1U);
        bw_put(bw, 0U, 1U);
    } else {
        bw_put(bw, 1U, 1U);
        bw_put(bw, 1U, 1U);
        bw_put(bw, (uint32_t)e, 8U);
    }
}

int tans_pack_mxfp4_rows_w64(const tans_table_t *tbl,
                             const uint8_t *nibbles, const uint8_t *scales_e8m0,
                             size_t n, size_t n_blocks, uint8_t base_e8m0,
                             const uint16_t *orig_col_map,
                             int32_t *row_meta_out,
                             uint32_t *stream_out, size_t stream_cap_words,
                             size_t *stream_words_out) {
    if (!tbl || !nibbles || !scales_e8m0 || !row_meta_out || !stream_out || !stream_words_out)
        return -1;
    if (n == 0 || n_blocks == 0) return -2;

    const size_t k = n_blocks * 32U;
    const size_t k4 = n_blocks * 8U;
    const size_t n_grp = (n + 63U) / 64U;
    const size_t max_w_per_row = (n_blocks * 266U + 31U) / 32U + 2U;

    bit_op_t *ops0 = (bit_op_t *)malloc(k4 * sizeof(bit_op_t));
    bit_op_t *ops1 = (bit_op_t *)malloc(k4 * sizeof(bit_op_t));
    bit_op_t *ops2 = (bit_op_t *)malloc(k4 * sizeof(bit_op_t));
    bit_op_t *ops3 = (bit_op_t *)malloc(k4 * sizeof(bit_op_t));
    uint32_t *grp_words = (uint32_t *)malloc(64U * max_w_per_row * sizeof(uint32_t));
    size_t grp_lens[64];

    if (!ops0 || !ops1 || !ops2 || !ops3 || !grp_words) {
        free(ops0); free(ops1); free(ops2); free(ops3); free(grp_words);
        return -3;
    }

    size_t cur_base = 0;
    int rc = 0;

    for (size_t g = 0; g < n_grp && rc == 0; g++) {
        size_t r0 = g * 64U;
        size_t r1 = (r0 + 64U < n) ? (r0 + 64U) : n;
        size_t max_len = 0;
        for (size_t l = 0; l < 64U; l++) grp_lens[l] = 0;

        for (size_t r = r0; r < r1; r++) {
            size_t l = r - r0;
            const uint8_t *row_nibs = nibbles + r * k;
            const uint8_t *row_sc = scales_e8m0 + r * n_blocks;

            uint16_t st0 = 0, st1 = 0, st2 = 0, st3 = 0;
            if (encode_strided_ops(tbl, row_nibs + 0, k4, 4U, &st0, ops0) != 0 ||
                encode_strided_ops(tbl, row_nibs + 1, k4, 4U, &st1, ops1) != 0 ||
                encode_strided_ops(tbl, row_nibs + 2, k4, 4U, &st2, ops2) != 0 ||
                encode_strided_ops(tbl, row_nibs + 3, k4, 4U, &st3, ops3) != 0) {
                rc = -4;
                break;
            }
            uint32_t p01 = ((uint32_t)st1 << 16) | (uint32_t)st0;
            if (orig_col_map) {
                uint32_t oc = (uint32_t)orig_col_map[r] & 0x0FFFU;
                p01 |= ((oc & 0x3FU) << 10) | (((oc >> 6) & 0x3FU) << 26);
            }
            row_meta_out[r * 3U + 0] = (int32_t)p01;
            row_meta_out[r * 3U + 1] = (int32_t)(((uint32_t)st3 << 16) | (uint32_t)st2);

            u32_bitwriter_t bw;
            bw_init(&bw, grp_words + l * max_w_per_row, max_w_per_row);
            for (size_t b = 0; b < n_blocks; b++) {
                bw_put_e8m0(&bw, row_sc[b], base_e8m0);
                for (size_t q = 0; q < 8U; q++) {
                    size_t qi = b * 8U + q;
                    bw_put(&bw, ops0[qi].val, ops0[qi].nb);
                    bw_put(&bw, ops1[qi].val, ops1[qi].nb);
                    bw_put(&bw, ops2[qi].val, ops2[qi].nb);
                    bw_put(&bw, ops3[qi].val, ops3[qi].nb);
                }
            }
            if (bw_flush(&bw) != 0) { rc = -5; break; }
            grp_lens[l] = bw.len;
            if (bw.len > max_len) max_len = bw.len;
        }
        if (rc != 0) break;

        size_t tile_rows = max_len + 2U; /* +2 sentinel rows */
        size_t tile_words = tile_rows * 64U;
        if (cur_base + tile_words > stream_cap_words) { rc = -6; break; }

        uint32_t *tile = stream_out + cur_base;
        memset(tile, 0, tile_words * sizeof(uint32_t));
        for (size_t r = r0; r < r1; r++) {
            size_t l = r - r0;
            row_meta_out[r * 3U + 2] = (int32_t)(cur_base + l);
            const uint32_t *src_w = grp_words + l * max_w_per_row;
            size_t len = grp_lens[l];
            for (size_t wi = 0; wi < len; wi++) {
                tile[wi * 64U + l] = src_w[wi];
            }
        }
        cur_base += tile_words;
    }

    free(ops0); free(ops1); free(ops2); free(ops3); free(grp_words);
    if (rc == 0) *stream_words_out = cur_base;
    return rc;
}

int tans_decode_mxfp4_rows_w64(const tans_table_t *tbl,
                               size_t n, size_t n_blocks, uint8_t base_e8m0,
                               const int32_t *row_meta,
                               const uint32_t *stream, size_t stream_words,
                               uint8_t *nibbles_out, uint8_t *scales_out) {
    if (!tbl || !row_meta || !stream || !nibbles_out || !scales_out) return -1;
    const uint32_t *lut = tbl->lut_mxfp4;
    const uint8_t *sym_at = tbl->sym_at;

    for (size_t r = 0; r < n; r++) {
        uint32_t p01 = (uint32_t)row_meta[r * 3U + 0];
        uint32_t p23 = (uint32_t)row_meta[r * 3U + 1];
        size_t pos = (size_t)(uint32_t)row_meta[r * 3U + 2];

        uint32_t s0 = p01 & 1023U;
        uint32_t s1 = (p01 >> 16) & 1023U;
        uint32_t s2 = p23 & 1023U;
        uint32_t s3 = (p23 >> 16) & 1023U;
        uint64_t bb = 0;
        int32_t ba = 0;

        uint8_t *dst_n = nibbles_out + r * n_blocks * 32U;
        uint8_t *dst_s = scales_out + r * n_blocks;

        for (size_t b = 0; b < n_blocks; b++) {
            if (ba < 32) {
                if (pos >= stream_words) return -2;
                bb |= ((uint64_t)stream[pos]) << (uint32_t)ba;
                ba += 32;
                pos += 64U;
            }
            uint32_t lo = (uint32_t)bb;
            uint8_t e8;
            uint32_t nb_e;
            if ((lo & 1U) == 0U) {
                e8 = base_e8m0;
                nb_e = 1U;
            } else if (((lo >> 1) & 1U) == 0U) {
                e8 = (uint8_t)(base_e8m0 + 1U);
                nb_e = 2U;
            } else {
                e8 = (uint8_t)((lo >> 2) & 0xFFU);
                nb_e = 10U;
            }
            dst_s[b] = e8;
            bb >>= nb_e;
            ba -= (int32_t)nb_e;

            for (size_t q = 0; q < 8U; q++) {
                if (ba < 32) {
                    if (pos >= stream_words) return -3;
                    bb |= ((uint64_t)stream[pos]) << (uint32_t)ba;
                    ba += 32;
                    pos += 64U;
                }
                uint32_t st_cur[4] = { s0, s1, s2, s3 };
                uint32_t st_nxt[4];
                uint32_t bb32 = (uint32_t)bb;
                uint32_t tot = 0;
                for (int lane = 0; lane < 4; lane++) {
                    uint32_t st = st_cur[lane];
                    dst_n[b * 32U + q * 4U + (size_t)lane] = sym_at[st];
                    uint32_t e = lut[st];
                    uint32_t nb = (e >> 10) & 15U;
                    uint32_t mk = (e >> 14) & 255U;
                    st_nxt[lane] = (e & 1023U) + (bb32 & mk);
                    bb32 >>= nb;
                    tot += nb;
                }
                s0 = st_nxt[0]; s1 = st_nxt[1]; s2 = st_nxt[2]; s3 = st_nxt[3];
                bb >>= tot;
                ba -= (int32_t)tot;
            }
        }
    }
    return 0;
}

/* -------------------------------------------------------------------------- */
/* 4. MXFP4 K-Major Zero-Skip w2 Pack & Decode                                */
/* -------------------------------------------------------------------------- */

int tans_pack_mxfp4_w2_zskip(const tans_table_t *tbl,
                             const uint8_t *nibbles_in, const uint8_t *scales_e8m0,
                             size_t n_blocks,
                             const uint64_t *alive_bitmap, uint16_t n_alive,
                             int8_t *scales_km_out,
                             int32_t *col_off_out,
                             uint32_t *stream_out, size_t stream_cap_words,
                             size_t *stream_words_out) {
    if (!tbl || !nibbles_in || !scales_e8m0 || !scales_km_out ||
        !col_off_out || !stream_out || !stream_words_out)
        return -1;
    if (n_blocks == 0) return -2;

    const size_t n_cols = n_blocks * 32U;

    /* Transpose scales [768, n_blocks] -> [n_blocks, 12, 64] i8 */
    for (size_t b = 0; b < n_blocks; b++) {
        for (size_t r = 0; r < 12U; r++) {
            for (size_t l = 0; l < 64U; l++) {
                size_t row = r * 64U + l;
                scales_km_out[(b * 12U + r) * 64U + l] = (int8_t)scales_e8m0[row * n_blocks + b];
            }
        }
    }

    uint8_t col_nibs[12 * 64];
    size_t cur = 0;
    size_t alive_pos = 0;
    const size_t src_stride = alive_bitmap ? (size_t)n_alive : n_cols;

    for (size_t k = 0; k < n_cols; k++) {
        if (alive_bitmap) {
            if (((alive_bitmap[k >> 6] >> (k & 63U)) & 1ULL) == 0ULL) {
                col_off_out[k] = 0;
                continue;
            }
        }
        size_t src_col = alive_bitmap ? alive_pos++ : k;
        col_off_out[k] = (int32_t)cur;
        for (size_t r = 0; r < 12U; r++) {
            for (size_t l = 0; l < 64U; l++) {
                size_t row = r * 64U + l;
                col_nibs[r * 64U + l] = nibbles_in[row * src_stride + src_col];
            }
        }
        size_t written = 0;
        if (cur + 128U > stream_cap_words) return -3;
        int rc = pack_kmajor_col_tile(tbl, col_nibs, stream_out + cur,
                                      stream_cap_words - cur - 128U, &written);
        if (rc != 0) return rc;
        cur += written;
    }

    /* Append +2 sentinel rows (128 zero u32s) ONCE at stream end */
    if (cur + 128U > stream_cap_words) return -4;
    memset(stream_out + cur, 0, 128U * sizeof(uint32_t));
    cur += 128U;
    *stream_words_out = cur;
    return 0;
}

int tans_decode_mxfp4_w2_zskip(const tans_table_t *tbl,
                               size_t n_blocks,
                               const uint64_t *alive_bitmap,
                               const int8_t *scales_km,
                               const int32_t *col_off,
                               const uint32_t *stream, size_t stream_words,
                               uint8_t *nibbles_out, uint8_t *scales_out) {
    if (!tbl || !scales_km || !col_off || !stream || !nibbles_out || !scales_out)
        return -1;

    const size_t n_cols = n_blocks * 32U;
    const uint32_t *lut = tbl->lut_mxfp4;
    const uint8_t *sym_at = tbl->sym_at;

    /* Untranspose scales [n_blocks, 12, 64] -> [768, n_blocks] */
    for (size_t b = 0; b < n_blocks; b++) {
        for (size_t r = 0; r < 12U; r++) {
            for (size_t l = 0; l < 64U; l++) {
                size_t row = r * 64U + l;
                scales_out[row * n_blocks + b] = (uint8_t)scales_km[(b * 12U + r) * 64U + l];
            }
        }
    }

    memset(nibbles_out, 0, 768U * n_cols);

    for (size_t k = 0; k < n_cols; k++) {
        if (alive_bitmap && (((alive_bitmap[k >> 6] >> (k & 63U)) & 1ULL) == 0ULL)) {
            continue;
        }
        size_t coff = (size_t)(uint32_t)col_off[k];
        for (size_t l = 0; l < 64U; l++) {
            size_t pos = coff + l;
            if (pos + 64U >= stream_words) return -2;
            uint32_t w0 = stream[pos];
            uint32_t w1 = stream[pos + 64U];
            size_t next_pos = pos + 128U;

            uint32_t st0 = w0 & 1023U;
            uint32_t st1 = (w0 >> 10) & 1023U;
            uint64_t bb = ((uint64_t)(w0 >> 20)) | (((uint64_t)w1) << 12);
            int32_t ba = 44;

            for (size_t p = 0; p < 6U; p++) {
                if (ba < 32 && p > 0) {
                    if (next_pos >= stream_words) return -3;
                    bb |= ((uint64_t)stream[next_pos]) << (uint32_t)ba;
                    ba += 32;
                    next_pos += 64U;
                }
                nibbles_out[((2U * p) * 64U + l) * n_cols + k]      = sym_at[st0];
                nibbles_out[((2U * p + 1U) * 64U + l) * n_cols + k] = sym_at[st1];
                if (p < 5U) {
                    uint32_t e0 = lut[st0];
                    uint32_t e1 = lut[st1];
                    uint32_t nb0 = (e0 >> 10) & 15U;
                    uint32_t mk0 = (e0 >> 14) & 255U;
                    uint32_t nb1 = (e1 >> 10) & 15U;
                    uint32_t mk1 = (e1 >> 14) & 255U;
                    uint32_t bb32 = (uint32_t)bb;
                    st0 = (e0 & 1023U) + (bb32 & mk0);
                    st1 = (e1 & 1023U) + ((bb32 >> nb0) & mk1);
                    uint32_t tot = nb0 + nb1;
                    bb >>= tot;
                    ba -= (int32_t)tot;
                }
            }
        }
    }
    return 0;
}

/* -------------------------------------------------------------------------- */
/* 4b. RAW K-Major Column-Contiguous MXFP4 w2 Pack & Decode (v3 W2_RAW_KM)     */
/* -------------------------------------------------------------------------- */

int nc16_pack_mxfp4_w2_raw_km(const uint8_t *nibbles_in, const uint8_t *scales_e8m0,
                              size_t n_blocks,
                              const uint64_t *alive_bitmap, uint16_t n_alive,
                              int8_t *scales_km_out,
                              uint16_t *col_rank_out,
                              uint8_t *raw_out, size_t raw_cap_bytes,
                              size_t *raw_bytes_out) {
    if (!nibbles_in || !scales_e8m0 || !scales_km_out || !col_rank_out ||
        !raw_out || !raw_bytes_out)
        return -1;
    if (n_blocks == 0) return -2;

    const size_t n_cols = n_blocks * 32U;
    const size_t src_stride = alive_bitmap ? (size_t)n_alive : n_cols;

    /* Transpose scales [768, n_blocks] -> [n_blocks, 12, 64] i8 (same as tANS path) */
    for (size_t b = 0; b < n_blocks; b++) {
        for (size_t r = 0; r < 12U; r++) {
            for (size_t l = 0; l < 64U; l++) {
                size_t row = r * 64U + l;
                scales_km_out[(b * 12U + r) * 64U + l] = (int8_t)scales_e8m0[row * n_blocks + b];
            }
        }
    }

    size_t rank = 0;
    for (size_t k = 0; k < n_cols; k++) {
        if (alive_bitmap) {
            if (((alive_bitmap[k >> 6] >> (k & 63U)) & 1ULL) == 0ULL) {
                col_rank_out[k] = 0;
                continue;
            }
        }
        if ((rank + 1U) * 384U > raw_cap_bytes) return -3;
        col_rank_out[k] = (uint16_t)rank;
        const uint8_t *col = nibbles_in + rank; /* compacted column == alive rank */
        uint8_t *dst = raw_out + rank * 384U;
        for (size_t j = 0; j < 384U; j++) {
            dst[j] = (uint8_t)(col[(2U * j) * src_stride] |
                               (uint8_t)(col[(2U * j + 1U) * src_stride] << 4));
        }
        rank++;
    }
    *raw_bytes_out = rank * 384U;
    return 0;
}

int nc16_decode_mxfp4_w2_raw_km(size_t n_blocks,
                                const uint64_t *alive_bitmap,
                                const int8_t *scales_km,
                                const uint16_t *col_rank,
                                const uint8_t *raw, size_t raw_bytes,
                                uint8_t *nibbles_out, uint8_t *scales_out) {
    if (!scales_km || !col_rank || !raw || !nibbles_out || !scales_out) return -1;
    if (n_blocks == 0) return -2;

    const size_t n_cols = n_blocks * 32U;

    /* Untranspose scales [n_blocks, 12, 64] -> [768, n_blocks] */
    for (size_t b = 0; b < n_blocks; b++) {
        for (size_t r = 0; r < 12U; r++) {
            for (size_t l = 0; l < 64U; l++) {
                size_t row = r * 64U + l;
                scales_out[row * n_blocks + b] = (uint8_t)scales_km[(b * 12U + r) * 64U + l];
            }
        }
    }

    memset(nibbles_out, 0, 768U * n_cols);

    for (size_t k = 0; k < n_cols; k++) {
        if (alive_bitmap && (((alive_bitmap[k >> 6] >> (k & 63U)) & 1ULL) == 0ULL)) {
            continue;
        }
        size_t rk = (size_t)col_rank[k];
        if ((rk + 1U) * 384U > raw_bytes) return -3;
        const uint8_t *src = raw + rk * 384U;
        for (size_t row = 0; row < 768U; row++) {
            uint8_t byte = src[row >> 1];
            nibbles_out[row * n_cols + k] = (row & 1U) ? (uint8_t)(byte >> 4) : (uint8_t)(byte & 0x0FU);
        }
    }
    return 0;
}

/* -------------------------------------------------------------------------- */
/* Helpers: E8M0 base selection, MXFP4 unpack/pack, dead-neuron strip         */
/* -------------------------------------------------------------------------- */

uint8_t nc16_best_base_e8m0(const uint8_t *scales, size_t n) {
    uint64_t cnt[256];
    memset(cnt, 0, sizeof(cnt));
    for (size_t i = 0; i < n; i++) cnt[scales[i]]++;
    uint8_t best = 120U;
    uint64_t best_pair = 0;
    for (uint32_t b = 0; b < 255U; b++) {
        uint64_t pair = cnt[b] + cnt[b + 1U];
        if (pair > best_pair) {
            best_pair = pair;
            best = (uint8_t)b;
        }
    }
    return best;
}

uint32_t nc16_mxfp4_unpack_canon(const uint8_t *packed, uint8_t *nib_out, size_t n_bytes) {
    uint32_t neg0 = 0;
    for (size_t i = 0; i < n_bytes; i++) {
        uint8_t b = packed[i];
        uint8_t lo = b & 0x0FU;
        uint8_t hi = (uint8_t)(b >> 4);
        if (lo == 8U) { lo = 0U; neg0++; }
        if (hi == 8U) { hi = 0U; neg0++; }
        nib_out[2U * i]      = lo;
        nib_out[2U * i + 1U] = hi;
    }
    return neg0;
}

void nc16_mxfp4_pack_nibbles(const uint8_t *nib_in, uint8_t *packed_out, size_t n_nib) {
    size_t n_bytes = n_nib >> 1;
    for (size_t i = 0; i < n_bytes; i++) {
        packed_out[i] = (uint8_t)((nib_in[2U * i] & 0x0FU) | ((nib_in[2U * i + 1U] & 0x0FU) << 4));
    }
}

uint32_t nc16_strip_and_canon_expert(
    const uint8_t *w1_packed, const uint8_t *w1_scale,
    const uint8_t *w2_packed,
    uint64_t alive_bitmap[NC16_ALIVE_BITMAP_WORDS],
    uint16_t *n_alive_out,
    uint16_t *alive_idx_out,
    uint8_t *w1_nib_alive, uint8_t *w1s_alive, uint8_t *w2_nib_alive) {

    uint8_t is_alive[NC16_EXPERT_HIDDEN_DIM];
    memset(is_alive, 0, sizeof(is_alive));

    for (uint32_t r = 0; r < NC16_EXPERT_IN_DIM; r++) {
        const uint8_t *row = w2_packed + (size_t)r * (NC16_EXPERT_HIDDEN_DIM / 2U);
        for (uint32_t b = 0; b < (NC16_EXPERT_HIDDEN_DIM / 2U); b++) {
            uint8_t byte = row[b];
            if (byte & 0x77U) {
                if (byte & 0x07U) is_alive[2U * b] = 1U;
                if (byte & 0x70U) is_alive[2U * b + 1U] = 1U;
            }
        }
    }

    memset(alive_bitmap, 0, NC16_ALIVE_BITMAP_WORDS * sizeof(uint64_t));
    uint16_t alive_idx[NC16_EXPERT_HIDDEN_DIM];
    uint16_t n_alive = 0;
    for (uint32_t j = 0; j < NC16_EXPERT_HIDDEN_DIM; j++) {
        if (is_alive[j]) {
            alive_bitmap[j >> 6] |= (1ULL << (j & 63U));
            alive_idx[n_alive++] = (uint16_t)j;
        }
    }
    *n_alive_out = n_alive;
    if (alive_idx_out) {
        memcpy(alive_idx_out, alive_idx, (size_t)n_alive * sizeof(uint16_t));
    }

    uint32_t neg0 = 0;
    for (uint32_t k = 0; k < n_alive; k++) {
        uint32_t j = alive_idx[k];
        const uint8_t *src_w1 = w1_packed + (size_t)j * (NC16_EXPERT_IN_DIM / 2U);
        uint8_t *dst_w1 = w1_nib_alive + (size_t)k * NC16_EXPERT_IN_DIM;
        neg0 += nc16_mxfp4_unpack_canon(src_w1, dst_w1, NC16_EXPERT_IN_DIM / 2U);

        const uint8_t *src_s1 = w1_scale + (size_t)j * NC16_W1_SCALES_PER_ROW;
        uint8_t *dst_s1 = w1s_alive + (size_t)k * NC16_W1_SCALES_PER_ROW;
        memcpy(dst_s1, src_s1, NC16_W1_SCALES_PER_ROW);
    }

    for (uint32_t r = 0; r < NC16_EXPERT_IN_DIM; r++) {
        const uint8_t *src_w2 = w2_packed + (size_t)r * (NC16_EXPERT_HIDDEN_DIM / 2U);
        uint8_t *dst_w2 = w2_nib_alive + (size_t)r * n_alive;
        for (uint32_t k = 0; k < n_alive; k++) {
            uint32_t j = alive_idx[k];
            uint8_t byte = src_w2[j >> 1];
            uint8_t nib = (j & 1U) ? (uint8_t)(byte >> 4) : (uint8_t)(byte & 0x0FU);
            if (nib == 8U) { nib = 0U; neg0++; }
            dst_w2[k] = nib;
        }
    }

    return neg0;
}

/* ========================================================================== */
/* NC16-v4 Codec Implementation                                               */
/* ========================================================================== */

typedef struct v4_row_len {
    uint32_t row_idx;
    uint32_t n_words;
} v4_row_len_t;

static int cmp_v4_row_len(const void *a, const void *b) {
    const v4_row_len_t *ra = (const v4_row_len_t *)a;
    const v4_row_len_t *rb = (const v4_row_len_t *)b;
    if (ra->n_words != rb->n_words) return (ra->n_words < rb->n_words) ? -1 : 1;
    return (ra->row_idx < rb->row_idx) ? -1 : (ra->row_idx > rb->row_idx ? 1 : 0);
}

/* -------------------------------------------------------------------------- */
/* 5. Dense BF16 v4: escape-symbol table_log=10 + length-sorted wave64        */
/* -------------------------------------------------------------------------- */

static int bf16_v4_build_with_thresh(tans_bf16_v4_table_t *tbl, const uint64_t *counts,
                                     uint64_t total, double esc_thresh, uint32_t min_freq,
                                     double *exp_bits_out) {
    uint8_t is_kept[256];
    memset(is_kept, 0, sizeof(is_kept));

    uint32_t n_active = 0;
    uint32_t n_kept = 0;
    uint64_t esc_cnt = 0;
    for (uint32_t s = 0; s < 256U; s++) {
        if (counts[s] > 0) {
            n_active++;
            double p = (double)counts[s] / (double)total;
            if (p >= esc_thresh) {
                is_kept[s] = 1U;
                n_kept++;
            } else {
                esc_cnt += counts[s];
            }
        }
    }

    /* Guarantee (n_kept + (esc_cnt>0?1:0)) * min_freq <= 1024 */
    uint32_t max_syms = NC16_TABLE_SIZE / (min_freq > 0U ? min_freq : 1U);
    while (n_kept + ((esc_cnt > 0 || n_kept < n_active) ? 1U : 0U) > max_syms && n_kept > 1U) {
        uint32_t worst = 256U;
        for (uint32_t s = 0; s < 256U; s++) {
            if (is_kept[s]) {
                if (worst == 256U || counts[s] < counts[worst]) worst = s;
            }
        }
        if (worst >= 256U) break;
        is_kept[worst] = 0U;
        esc_cnt += counts[worst];
        n_kept--;
    }

    uint32_t esc_sym = NC16_ESC_SYM_NONE;
    uint64_t red_counts[256];
    memset(red_counts, 0, sizeof(red_counts));
    for (uint32_t s = 0; s < 256U; s++) {
        if (is_kept[s]) red_counts[s] = counts[s];
    }

    if (esc_cnt > 0 || n_kept < n_active) {
        /* Prefer an unused symbol (counts==0), else rarest escaped symbol */
        for (int s = 255; s >= 0; s--) {
            if (counts[s] == 0) { esc_sym = (uint32_t)s; break; }
        }
        if (esc_sym == NC16_ESC_SYM_NONE) {
            uint64_t best_c = UINT64_MAX;
            for (uint32_t s = 0; s < 256U; s++) {
                if (!is_kept[s] && counts[s] < best_c) {
                    best_c = counts[s];
                    esc_sym = s;
                }
            }
        }
        red_counts[esc_sym] = (esc_cnt > 0) ? esc_cnt : 1ULL;
    }

    int16_t norm[256];
    int rc = tans_normalize_counts(red_counts, 256U, NC16_TABLE_LOG, min_freq, norm);
    if (rc != 0) return rc;
    rc = tans_bf16_v4_build_from_norm(tbl, norm, esc_sym);
    if (rc != 0) return rc;

    if (exp_bits_out) {
        double sym_nb[256];
        uint32_t sym_cnt[256];
        memset(sym_nb, 0, sizeof(sym_nb));
        memset(sym_cnt, 0, sizeof(sym_cnt));
        for (uint32_t x = 0; x < NC16_TABLE_SIZE; x++) {
            uint8_t s = tbl->base.sym_at[x];
            uint32_t nb = (tbl->base.lut_bf16[x] >> 10) & 15U;
            sym_nb[s] += (double)nb;
            sym_cnt[s]++;
        }
        for (uint32_t s = 0; s < 256U; s++) {
            if (sym_cnt[s] > 0) sym_nb[s] /= (double)sym_cnt[s];
        }
        double bits = 0.0;
        for (uint32_t s = 0; s < 256U; s++) {
            if (counts[s] == 0) continue;
            if (tbl->is_kept[s]) {
                bits += (double)counts[s] * sym_nb[s];
            } else {
                bits += (double)counts[s] * (sym_nb[esc_sym] + 8.0);
            }
        }
        *exp_bits_out = bits;
    }
    return 0;
}

int tans_bf16_v4_build_table(tans_bf16_v4_table_t *tbl, const uint64_t *counts,
                             double esc_thresh, uint32_t min_freq) {
    if (!tbl || !counts) return -1;
    if (min_freq < NC16_MIN_FREQ) min_freq = NC16_MIN_FREQ;
    uint64_t total = 0;
    for (uint32_t s = 0; s < 256U; s++) total += counts[s];
    if (total == 0) {
        uint64_t dummy[256];
        memset(dummy, 0, sizeof(dummy));
        dummy[0] = 1;
        return bf16_v4_build_with_thresh(tbl, dummy, 1, 0.0, min_freq, NULL);
    }

    if (esc_thresh > 0.0) {
        return bf16_v4_build_with_thresh(tbl, counts, total, esc_thresh, min_freq, NULL);
    }

    /* Auto-select threshold minimizing exact expected stream bits */
    static const double kCands[] = {
        0.0, 2e-4, 5e-4, 1e-3, 1.5e-3, 2e-3, 3e-3, 4e-3
    };
    double best_bits = 1e300;
    tans_bf16_v4_table_t best_tbl;
    int have_best = 0;
    for (size_t i = 0; i < sizeof(kCands) / sizeof(kCands[0]); i++) {
        tans_bf16_v4_table_t cand;
        double bits = 0.0;
        if (bf16_v4_build_with_thresh(&cand, counts, total, kCands[i], min_freq, &bits) == 0) {
            if (!have_best || bits < best_bits) {
                best_bits = bits;
                best_tbl = cand;
                have_best = 1;
            }
        }
    }
    if (!have_best) return -2;
    *tbl = best_tbl;
    return 0;
}

int tans_bf16_v4_build_from_norm(tans_bf16_v4_table_t *tbl, const int16_t *norm_freq,
                                 uint32_t esc_sym) {
    if (!tbl || !norm_freq) return -1;
    memset(tbl, 0, sizeof(*tbl));
    int rc = tans_build_table(&tbl->base, norm_freq, 256U, NC16_TABLE_LOG);
    if (rc != 0) return rc;
    tbl->esc_sym = (esc_sym < 256U) ? (uint16_t)esc_sym : (uint16_t)NC16_ESC_SYM_NONE;
    uint16_t nk = 0;
    for (uint32_t s = 0; s < 256U; s++) {
        if (norm_freq[s] > 0 && s != esc_sym) {
            tbl->is_kept[s] = 1U;
            nk++;
        }
    }
    tbl->n_kept = nk;
    if (tbl->esc_sym < 256U) {
        for (uint32_t x = 0; x < NC16_TABLE_SIZE; x++) {
            if (tbl->base.sym_at[x] == (uint8_t)tbl->esc_sym) {
                tbl->base.lut_bf16[x] |= (1U << 31);
            }
        }
    }
    return 0;
}

size_t tans_bf16_v4_stream_bound(size_t n, size_t k) {
    size_t n_grp = (n + 63U) / 64U;
    /* Worst-case per weight: 8 tANS bits + 8 raw escape bits = 16 bits */
    size_t max_row_words = (k * 16U + 31U) / 32U + 2U;
    return n_grp * max_row_words * 64U + 128U;
}

int tans_pack_bf16_v4(const tans_bf16_v4_table_t *tbl, const uint16_t *w_bf16,
                      size_t n, size_t k,
                      uint32_t *row_meta2_out,
                      uint32_t *grp_base_out,
                      uint32_t *stream_out, size_t stream_cap_words,
                      size_t *stream_words_out,
                      uint8_t *sm_out) {
    if (!tbl || !w_bf16 || !row_meta2_out || !grp_base_out ||
        !stream_out || !stream_words_out || !sm_out)
        return -1;
    if (n == 0 || k == 0 || (k & 15U) != 0) return -2;
    if (n > (1U << 22)) return -3;

    const size_t k4 = k >> 2;
    const size_t k16 = k >> 4;
    const size_t n_grp = (n + 63U) / 64U;
    const size_t max_w = (k * 16U + 31U) / 32U + 2U;
    const uint8_t esc_u8 = (tbl->esc_sym < 256U) ? (uint8_t)tbl->esc_sym : 0U;

    uint8_t *raw_exp = (uint8_t *)malloc(k);
    uint8_t *map_sym = (uint8_t *)malloc(k);
    bit_op_t *ops0 = (bit_op_t *)malloc(k4 * sizeof(bit_op_t));
    bit_op_t *ops1 = (bit_op_t *)malloc(k4 * sizeof(bit_op_t));
    bit_op_t *ops2 = (bit_op_t *)malloc(k4 * sizeof(bit_op_t));
    bit_op_t *ops3 = (bit_op_t *)malloc(k4 * sizeof(bit_op_t));
    uint32_t *all_words = (uint32_t *)malloc(n * max_w * sizeof(uint32_t));
    uint32_t *all_m0 = (uint32_t *)malloc(n * sizeof(uint32_t));
    uint32_t *all_m1 = (uint32_t *)malloc(n * sizeof(uint32_t));
    v4_row_len_t *rlens = (v4_row_len_t *)malloc(n * sizeof(v4_row_len_t));

    if (!raw_exp || !map_sym || !ops0 || !ops1 || !ops2 || !ops3 ||
        !all_words || !all_m0 || !all_m1 || !rlens) {
        free(raw_exp); free(map_sym); free(ops0); free(ops1); free(ops2); free(ops3);
        free(all_words); free(all_m0); free(all_m1); free(rlens);
        return -4;
    }

    int rc = 0;
    for (size_t r = 0; r < n && rc == 0; r++) {
        const uint16_t *wrow = w_bf16 + r * k;
        for (size_t c = 0; c < k; c++) {
            uint8_t e = (uint8_t)((wrow[c] >> 7) & 0xFFU);
            raw_exp[c] = e;
            map_sym[c] = tbl->is_kept[e] ? e : esc_u8;
        }
        uint16_t st0 = 0, st1 = 0, st2 = 0, st3 = 0;
        if (encode_strided_ops(&tbl->base, map_sym + 0, k4, 4U, &st0, ops0) != 0 ||
            encode_strided_ops(&tbl->base, map_sym + 1, k4, 4U, &st1, ops1) != 0 ||
            encode_strided_ops(&tbl->base, map_sym + 2, k4, 4U, &st2, ops2) != 0 ||
            encode_strided_ops(&tbl->base, map_sym + 3, k4, 4U, &st3, ops3) != 0) {
            rc = -5;
            break;
        }
        /* Pack 4 x 10-bit states + 22-bit orig_row into 2 x u32 (8 B/row) */
        all_m0[r] = ((uint32_t)st0 & 1023U) |
                    (((uint32_t)st1 & 1023U) << 10) |
                    (((uint32_t)st2 & 1023U) << 20);
        all_m1[r] = ((uint32_t)st3 & 1023U) | (((uint32_t)r & 0x3FFFFFU) << 10);

        u32_bitwriter_t bw;
        bw_init(&bw, all_words + r * max_w, max_w);
        for (size_t j = 0; j < k4; j++) {
            size_t base_c = j << 2;
            /* Inline raw 8-bit escape exponents FIRST (0..4 bytes), then 4 tANS ops */
            for (size_t lane = 0; lane < 4U; lane++) {
                uint8_t e = raw_exp[base_c + lane];
                if (!tbl->is_kept[e]) {
                    if (bw_put(&bw, (uint32_t)e, 8U) != 0) { rc = -6; break; }
                }
            }
            if (rc != 0) break;
            if (bw_put(&bw, ops0[j].val, ops0[j].nb) != 0 ||
                bw_put(&bw, ops1[j].val, ops1[j].nb) != 0 ||
                bw_put(&bw, ops2[j].val, ops2[j].nb) != 0 ||
                bw_put(&bw, ops3[j].val, ops3[j].nb) != 0) {
                rc = -6;
                break;
            }
        }
        if (rc == 0 && bw_flush(&bw) != 0) rc = -7;
        rlens[r].row_idx = (uint32_t)r;
        rlens[r].n_words = (uint32_t)bw.len;
    }

    if (rc == 0) {
        qsort(rlens, n, sizeof(v4_row_len_t), cmp_v4_row_len);
        memset(sm_out, 0, n_grp * k16 * 64U * 16U);
        size_t cur = 0;
        for (size_t g = 0; g < n_grp; g++) {
            size_t r0 = g * 64U;
            size_t r1 = (r0 + 64U < n) ? (r0 + 64U) : n;
            uint32_t ml = 0;
            for (size_t i = r0; i < r1; i++) {
                if (rlens[i].n_words > ml) ml = rlens[i].n_words;
            }
            size_t tile_words = (size_t)ml * 64U;
            if (cur + tile_words + 128U > stream_cap_words) { rc = -8; break; }
            grp_base_out[g] = (uint32_t)cur;
            uint32_t *tile = stream_out + cur;
            memset(tile, 0, tile_words * sizeof(uint32_t));
            for (size_t i = r0; i < r1; i++) {
                size_t l = i - r0;
                uint32_t orig_r = rlens[i].row_idx;
                row_meta2_out[i * 2U + 0] = all_m0[orig_r];
                row_meta2_out[i * 2U + 1] = all_m1[orig_r];
                const uint32_t *sw = all_words + (size_t)orig_r * max_w;
                for (uint32_t wi = 0; wi < rlens[i].n_words; wi++) {
                    tile[(size_t)wi * 64U + l] = sw[wi];
                }
                const uint16_t *wrow = w_bf16 + (size_t)orig_r * k;
                for (size_t j = 0; j < k16; j++) {
                    uint8_t *sm_dst = sm_out + ((g * k16 + j) * 64U + l) * 16U;
                    size_t col0 = j << 4;
                    for (size_t c = 0; c < 16U; c++) {
                        uint16_t u = wrow[col0 + c];
                        sm_dst[c] = (uint8_t)(((u >> 8) & 0x80U) | (u & 0x7FU));
                    }
                }
            }
            cur += tile_words;
        }
        if (rc == 0) {
            /* Single +2 sentinel rows (128 zero u32) ONCE at stream end */
            memset(stream_out + cur, 0, 128U * sizeof(uint32_t));
            cur += 128U;
            *stream_words_out = cur;
        }
    }

    free(raw_exp); free(map_sym); free(ops0); free(ops1); free(ops2); free(ops3);
    free(all_words); free(all_m0); free(all_m1); free(rlens);
    return rc;
}

int tans_decode_bf16_v4(const tans_bf16_v4_table_t *tbl, size_t n, size_t k,
                        const uint32_t *row_meta2, const uint32_t *grp_base,
                        const uint32_t *stream, size_t stream_words,
                        const uint8_t *sm_coalesced,
                        uint16_t *dst_bf16) {
    if (!tbl || !row_meta2 || !grp_base || !stream || !sm_coalesced || !dst_bf16)
        return -1;
    if (n == 0 || k == 0 || (k & 15U) != 0) return -2;

    const size_t k16 = k >> 4;
    const uint32_t *lut = tbl->base.lut_bf16;

    for (size_t i = 0; i < n; i++) {
        size_t g = i >> 6;
        size_t l = i & 63U;
        uint32_t m0 = row_meta2[i * 2U + 0];
        uint32_t m1 = row_meta2[i * 2U + 1];
        uint32_t orig_r = m1 >> 10;
        if (orig_r >= n) return -3;

        uint32_t st[4] = {
            m0 & 1023U,
            (m0 >> 10) & 1023U,
            (m0 >> 20) & 1023U,
            m1 & 1023U
        };
        size_t pos = (size_t)grp_base[g] + l;
        uint64_t bb = 0;
        int32_t ba = 0;

        uint16_t *out_row = dst_bf16 + (size_t)orig_r * k;
        for (size_t j = 0; j < k16; j++) {
            const uint8_t *sm16 = sm_coalesced + ((g * k16 + j) * 64U + l) * 16U;
            for (size_t q = 0; q < 4U; q++) {
                uint32_t ents[4] = { lut[st[0]], lut[st[1]], lut[st[2]], lut[st[3]] };
                uint8_t exp_u8[4];

                /* Consume inline raw 8-bit escape exponents (bit 31 set in LUT entry) */
                if ((ents[0] | ents[1] | ents[2] | ents[3]) & (1U << 31)) {
                    if (ba < 32 && pos < stream_words) {
                        bb |= ((uint64_t)stream[pos]) << (uint32_t)ba;
                        ba += 32;
                        pos += 64U;
                    }
                    for (int lane = 0; lane < 4; lane++) {
                        if (ents[lane] & (1U << 31)) {
                            exp_u8[lane] = (uint8_t)(bb & 0xFFU);
                            bb >>= 8;
                            ba -= 8;
                        } else {
                            exp_u8[lane] = (uint8_t)((ents[lane] >> 23) & 0xFFU);
                        }
                    }
                } else {
                    for (int lane = 0; lane < 4; lane++) {
                        exp_u8[lane] = (uint8_t)((ents[lane] >> 23) & 0xFFU);
                    }
                }

                if (ba < 32 && pos < stream_words) {
                    bb |= ((uint64_t)stream[pos]) << (uint32_t)ba;
                    ba += 32;
                    pos += 64U;
                }
                uint32_t bb32 = (uint32_t)bb;
                uint32_t tot = 0;
                for (int lane = 0; lane < 4; lane++) {
                    uint32_t e = ents[lane];
                    uint32_t nb = (e >> 10) & 15U;
                    uint32_t mk = (e >> 14) & 255U;
                    st[lane] = (e & 1023U) + (bb32 & mk);
                    bb32 >>= nb;
                    tot += nb;
                    uint8_t sm = sm16[q * 4U + (size_t)lane];
                    out_row[j * 16U + q * 4U + (size_t)lane] =
                        (uint16_t)(((uint32_t)(sm & 0x80U) << 8) |
                                   ((uint32_t)exp_u8[lane] << 7) |
                                   (sm & 0x7FU));
                }
                bb >>= tot;
                ba -= (int32_t)tot;
            }
        }
    }
    return 0;
}

/* -------------------------------------------------------------------------- */
/* 6. NC16-v4 table_log=9 tables (dual-bucket MXFP4 + E8M0 scales)            */
/* -------------------------------------------------------------------------- */

int tans_v4_build_table_from_norm(tans_v4_table_t *tbl, const int16_t *norm_freq,
                                  uint32_t alpha_size, uint32_t is_mxfp4) {
    if (!tbl || !norm_freq || alpha_size == 0 || alpha_size > NC16_MAX_ALPHA)
        return -1;
    const uint32_t L = NC16_V4_TABLE_SIZE;
    memset(tbl, 0, sizeof(*tbl));
    tbl->alpha_size = (uint16_t)alpha_size;
    tbl->is_mxfp4 = (uint16_t)(is_mxfp4 ? 1U : 0U);

    int32_t sum = 0;
    uint16_t cum[NC16_MAX_ALPHA], occ[NC16_MAX_ALPHA];
    for (uint32_t s = 0; s < alpha_size; s++) {
        int16_t f = norm_freq[s];
        if (f < 0) return -2;
        tbl->norm_freq[s] = f;
        cum[s] = (uint16_t)sum;
        occ[s] = (uint16_t)f;
        sum += f;
        if (f > 0) {
            tbl->esym[s].cum = cum[s];
            tbl->esym[s].freq = (uint16_t)f;
            tbl->esym[s].nb_base = (uint8_t)(NC16_V4_TABLE_LOG - tans_highbit((uint32_t)f));
        }
    }
    if (sum != (int32_t)L) return -3;

    uint32_t pos = 0;
    for (uint32_t s = 0; s < alpha_size; s++) {
        for (int32_t c = 0; c < tbl->norm_freq[s]; c++) {
            tbl->sym_at[pos] = (uint8_t)s;
            pos = (pos + NC16_V4_SPREAD_STEP) & NC16_V4_TABLE_MASK;
        }
    }

    for (uint32_t x = 0; x < L; x++) {
        uint8_t s = tbl->sym_at[x];
        uint32_t f = (uint32_t)tbl->norm_freq[s];
        uint32_t y = (uint32_t)occ[s]++;
        uint32_t nb = NC16_V4_TABLE_LOG - tans_highbit(y);
        if (is_mxfp4 && nb > 8U) return -4;
        uint32_t base = (y << nb) - L;
        uint32_t mask = (1U << nb) - 1U;
        uint32_t hi_u8 = (is_mxfp4 && s < 16U) ? (uint32_t)(uint8_t)kMxfp4Kvalues[s] : (uint32_t)s;
        tbl->lut[x] = (hi_u8 << 24) | (mask << 14) | (nb << 10) | base;
        tbl->enc_state[cum[s] + (y - f)] = (uint16_t)x;
    }
    return 0;
}

int tans_v4_build_table(tans_v4_table_t *tbl, const uint64_t *counts,
                        uint32_t alpha_size, uint32_t min_freq, uint32_t is_mxfp4) {
    if (!tbl || !counts || alpha_size == 0 || alpha_size > NC16_MAX_ALPHA)
        return -1;
    const uint32_t L = NC16_V4_TABLE_SIZE;
    uint32_t active[NC16_MAX_ALPHA];
    uint32_t n_act = 0;
    uint64_t total = 0;
    int16_t norm_freq[NC16_MAX_ALPHA];
    memset(norm_freq, 0, sizeof(norm_freq));

    for (uint32_t s = 0; s < alpha_size; s++) {
        if (counts[s] > 0) {
            active[n_act++] = s;
            total += counts[s];
        }
    }
    if (n_act == 0) {
        norm_freq[0] = (int16_t)L;
    } else {
        if (n_act > L) return -2;
        if (n_act * min_freq > L) min_freq = 1U;
        int64_t scaled[NC16_MAX_ALPHA];
        int64_t sum = 0;
        double sc = (double)L / (double)total;
        for (uint32_t i = 0; i < n_act; i++) {
            int64_t v = (int64_t)llrint((double)counts[active[i]] * sc);
            if (v < (int64_t)min_freq) v = (int64_t)min_freq;
            scaled[i] = v;
            sum += v;
        }
        int64_t diff = (int64_t)L - sum;
        if (diff > 0) {
            uint32_t ord[NC16_MAX_ALPHA];
            for (uint32_t i = 0; i < n_act; i++) ord[i] = i;
            for (uint32_t i = 1; i < n_act; i++) {
                uint32_t key = ord[i]; uint64_t kc = counts[active[key]]; uint32_t j = i;
                while (j > 0 && counts[active[ord[j - 1]]] < kc) { ord[j] = ord[j - 1]; j--; }
                ord[j] = key;
            }
            for (int64_t k = 0; k < diff; k++) scaled[ord[(uint32_t)(k % (int64_t)n_act)]] += 1;
        } else if (diff < 0) {
            uint32_t ord[NC16_MAX_ALPHA];
            for (uint32_t i = 0; i < n_act; i++) ord[i] = i;
            for (uint32_t i = 1; i < n_act; i++) {
                uint32_t key = ord[i]; int64_t ks = scaled[key]; uint32_t j = i;
                while (j > 0 && scaled[ord[j - 1]] < ks) { ord[j] = ord[j - 1]; j--; }
                ord[j] = key;
            }
            int64_t rem = -diff;
            uint32_t idx = 0;
            while (rem > 0) {
                uint32_t pos = ord[idx % n_act];
                if (scaled[pos] > (int64_t)min_freq) { scaled[pos]--; rem--; }
                idx++;
            }
        }
        for (uint32_t i = 0; i < n_act; i++) norm_freq[active[i]] = (int16_t)scaled[i];
    }
    return tans_v4_build_table_from_norm(tbl, norm_freq, alpha_size, is_mxfp4);
}

int tans_v4_build_dual_table(tans_v4_dual_table_t *dtbl,
                             const uint64_t *counts0, const uint64_t *counts1,
                             uint32_t min_freq) {
    if (!dtbl || !counts0 || !counts1) return -1;
    if (min_freq < NC16_V4_MIN_FREQ) min_freq = NC16_V4_MIN_FREQ;
    int rc = tans_v4_build_table(&dtbl->bkt[0], counts0, 16U, min_freq, 1U);
    if (rc != 0) return rc;
    rc = tans_v4_build_table(&dtbl->bkt[1], counts1, 16U, min_freq, 1U);
    if (rc != 0) return rc;
    memcpy(dtbl->lut_combined, dtbl->bkt[0].lut, NC16_V4_TABLE_SIZE * sizeof(uint32_t));
    memcpy(dtbl->lut_combined + NC16_V4_TABLE_SIZE, dtbl->bkt[1].lut,
           NC16_V4_TABLE_SIZE * sizeof(uint32_t));
    return 0;
}

int tans_v4_build_dual_from_norm(tans_v4_dual_table_t *dtbl,
                                 const int16_t *norm_freq_32) {
    if (!dtbl || !norm_freq_32) return -1;
    int rc = tans_v4_build_table_from_norm(&dtbl->bkt[0], norm_freq_32, 16U, 1U);
    if (rc != 0) return rc;
    rc = tans_v4_build_table_from_norm(&dtbl->bkt[1], norm_freq_32 + 16U, 16U, 1U);
    if (rc != 0) return rc;
    memcpy(dtbl->lut_combined, dtbl->bkt[0].lut, NC16_V4_TABLE_SIZE * sizeof(uint32_t));
    memcpy(dtbl->lut_combined + NC16_V4_TABLE_SIZE, dtbl->bkt[1].lut,
           NC16_V4_TABLE_SIZE * sizeof(uint32_t));
    return 0;
}

static inline int v4_enc_step(const tans_v4_table_t *t, uint8_t s,
                              uint32_t *state, bit_op_t *op) {
    const tans_enc_sym_t es = t->esym[s];
    if (es.freq == 0) return -1;
    uint32_t f = (uint32_t)es.freq;
    uint32_t x_full = (*state) + NC16_V4_TABLE_SIZE;
    uint32_t nb = (uint32_t)es.nb_base;
    uint32_t y = x_full >> nb;
    if (y >= 2U * f) { nb++; y = x_full >> nb; }
    else if (y < f)  { nb--; y = x_full >> nb; }
    uint32_t bits = x_full & ((1U << nb) - 1U);
    *state = t->enc_state[es.cum + (y - f)];
    op->val = (uint16_t)bits;
    op->nb  = (uint8_t)nb;
    return 0;
}

/* -------------------------------------------------------------------------- */
/* 7. Wave64-interleaved E8M0 scale tANS (100% GPU & CPU decodable)           */
/* -------------------------------------------------------------------------- */

size_t tans_v4_scales_w64_bound(size_t n_per_lane) {
    size_t max_w = (n_per_lane * 9U + 31U) / 32U + 2U;
    return max_w * 64U + 128U;
}

int tans_v4_pack_scales_w64(const tans_v4_table_t *sc_tbl,
                            const uint8_t *scales_n_x_64, size_t n_per_lane,
                            uint16_t init_states_out[64],
                            uint32_t *stream_out, size_t cap_words,
                            size_t *words_out) {
    if (!sc_tbl || !scales_n_x_64 || !init_states_out || !stream_out || !words_out || n_per_lane == 0)
        return -1;
    size_t max_w = (n_per_lane * 9U + 31U) / 32U + 2U;
    bit_op_t *ops = (bit_op_t *)malloc(n_per_lane * sizeof(bit_op_t));
    uint32_t *lw = (uint32_t *)malloc(64U * max_w * sizeof(uint32_t));
    size_t ll[64];
    if (!ops || !lw) { free(ops); free(lw); return -2; }

    size_t ml = 0;
    int rc = 0;
    for (size_t l = 0; l < 64U && rc == 0; l++) {
        uint32_t st = 0;
        for (size_t i = n_per_lane; i > 0; i--) {
            size_t t = i - 1U;
            if (v4_enc_step(sc_tbl, scales_n_x_64[t * 64U + l], &st, &ops[t]) != 0) {
                rc = -3;
                break;
            }
        }
        if (rc != 0) break;
        init_states_out[l] = (uint16_t)st;
        u32_bitwriter_t bw;
        bw_init(&bw, lw + l * max_w, max_w);
        for (size_t t = 0; t + 1U < n_per_lane; t++) {
            if (bw_put(&bw, ops[t].val, ops[t].nb) != 0) { rc = -4; break; }
        }
        if (rc == 0 && bw_flush(&bw) != 0) rc = -5;
        ll[l] = bw.len;
        if (bw.len > ml) ml = bw.len;
    }

    if (rc == 0) {
        size_t total_w = ml * 64U + 128U;
        if (total_w > cap_words) {
            rc = -6;
        } else {
            memset(stream_out, 0, total_w * sizeof(uint32_t));
            for (size_t l = 0; l < 64U; l++) {
                const uint32_t *sw = lw + l * max_w;
                for (size_t wi = 0; wi < ll[l]; wi++) {
                    stream_out[wi * 64U + l] = sw[wi];
                }
            }
            *words_out = total_w;
        }
    }

    free(ops);
    free(lw);
    return rc;
}

int tans_v4_decode_scales_w64(const tans_v4_table_t *sc_tbl, size_t n_per_lane,
                              const uint16_t init_states[64],
                              const uint32_t *stream, size_t stream_words,
                              uint8_t *scales_out) {
    if (!sc_tbl || !init_states || !stream || !scales_out || n_per_lane == 0)
        return -1;
    const uint32_t *lut = sc_tbl->lut;
    for (size_t l = 0; l < 64U; l++) {
        uint32_t st = (uint32_t)init_states[l] & NC16_V4_TABLE_MASK;
        size_t pos = l;
        uint64_t bb = 0;
        int32_t ba = 0;
        for (size_t t = 0; t < n_per_lane; t++) {
            uint32_t e = lut[st];
            scales_out[t * 64U + l] = (uint8_t)(e >> 24);
            if (t + 1U < n_per_lane) {
                if (ba < 16) {
                    if (pos >= stream_words) return -2;
                    bb |= ((uint64_t)stream[pos]) << (uint32_t)ba;
                    ba += 32;
                    pos += 64U;
                }
                uint32_t nb = (e >> 10) & 15U;
                uint32_t mk = (e >> 14) & 511U;
                st = (e & NC16_V4_TABLE_MASK) + ((uint32_t)bb & mk);
                bb >>= nb;
                ba -= (int32_t)nb;
            }
        }
    }
    return 0;
}

/* -------------------------------------------------------------------------- */
/* 8. Routed MXFP4 v4 w1: dual-bucket table_log=9, length-sorted wave64       */
/* -------------------------------------------------------------------------- */

size_t tans_v4_w1_stream_bound(size_t n_rows, size_t n_blocks) {
    size_t n_grp = (n_rows + 63U) / 64U;
    size_t max_w = (n_blocks * 268U + 31U) / 32U + 2U;
    return n_grp * max_w * 64U + 128U;
}

int tans_v4_pack_w1_w64_sorted(const tans_v4_dual_table_t *dtbl,
                               const uint8_t *nibbles, const uint8_t *scales_e8m0,
                               size_t n_rows, size_t n_blocks, uint8_t base_e8m0,
                               const uint16_t *orig_col_map, int inline_scales,
                               uint32_t *row_meta2_out,
                               uint32_t *grp_base_out,
                               uint32_t *stream_out, size_t cap_words,
                               size_t *words_out,
                               uint32_t *sorted_order_out) {
    if (!dtbl || !nibbles || !scales_e8m0 || !row_meta2_out ||
        !grp_base_out || !stream_out || !words_out || n_rows == 0 || n_blocks == 0)
        return -1;

    const size_t k = n_blocks * 32U;
    const size_t k4 = n_blocks * 8U;
    const size_t n_grp = (n_rows + 63U) / 64U;
    const size_t max_w = (n_blocks * 268U + 31U) / 32U + 2U;

    uint32_t *all_words = (uint32_t *)malloc(n_rows * max_w * sizeof(uint32_t));
    uint32_t *all_m0 = (uint32_t *)malloc(n_rows * sizeof(uint32_t));
    uint32_t *all_m1 = (uint32_t *)malloc(n_rows * sizeof(uint32_t));
    v4_row_len_t *rlens = (v4_row_len_t *)malloc(n_rows * sizeof(v4_row_len_t));
    bit_op_t *ops0 = (bit_op_t *)malloc(k4 * sizeof(bit_op_t));
    bit_op_t *ops1 = (bit_op_t *)malloc(k4 * sizeof(bit_op_t));
    bit_op_t *ops2 = (bit_op_t *)malloc(k4 * sizeof(bit_op_t));
    bit_op_t *ops3 = (bit_op_t *)malloc(k4 * sizeof(bit_op_t));
    if (!all_words || !all_m0 || !all_m1 || !rlens || !ops0 || !ops1 || !ops2 || !ops3) {
        free(all_words); free(all_m0); free(all_m1); free(rlens);
        free(ops0); free(ops1); free(ops2); free(ops3);
        return -2;
    }

    int rc = 0;
    for (size_t r = 0; r < n_rows && rc == 0; r++) {
        const uint8_t *rn = nibbles + r * k;
        const uint8_t *rs = scales_e8m0 + r * n_blocks;
        uint32_t st[4] = {0, 0, 0, 0};

        for (size_t bi = n_blocks; bi > 0; bi--) {
            size_t b = bi - 1U;
            uint32_t bkt = (rs[b] > base_e8m0) ? 1U : 0U;
            const tans_v4_table_t *t = &dtbl->bkt[bkt];
            for (size_t qi = 8U; qi > 0; qi--) {
                size_t q = qi - 1U;
                size_t idx = b * 8U + q;
                size_t off = b * 32U + q * 4U;
                if (v4_enc_step(t, rn[off + 0], &st[0], &ops0[idx]) != 0 ||
                    v4_enc_step(t, rn[off + 1], &st[1], &ops1[idx]) != 0 ||
                    v4_enc_step(t, rn[off + 2], &st[2], &ops2[idx]) != 0 ||
                    v4_enc_step(t, rn[off + 3], &st[3], &ops3[idx]) != 0) {
                    rc = -3;
                    break;
                }
            }
            if (rc != 0) break;
        }
        if (rc != 0) break;

        uint32_t oc = orig_col_map ? ((uint32_t)orig_col_map[r] & 0x0FFFU) : (uint32_t)(r & 0x0FFFU);
        all_m0[r] = (st[0] & 511U) | ((st[1] & 511U) << 9) | (oc << 18);
        all_m1[r] = (st[2] & 511U) | ((st[3] & 511U) << 9);

        u32_bitwriter_t bw;
        bw_init(&bw, all_words + r * max_w, max_w);
        for (size_t b = 0; b < n_blocks; b++) {
            if (inline_scales) bw_put_e8m0(&bw, rs[b], base_e8m0);
            for (size_t q = 0; q < 8U; q++) {
                size_t idx = b * 8U + q;
                bw_put(&bw, ops0[idx].val, ops0[idx].nb);
                bw_put(&bw, ops1[idx].val, ops1[idx].nb);
                bw_put(&bw, ops2[idx].val, ops2[idx].nb);
                bw_put(&bw, ops3[idx].val, ops3[idx].nb);
            }
        }
        if (bw_flush(&bw) != 0) { rc = -4; break; }
        rlens[r].row_idx = (uint32_t)r;
        rlens[r].n_words = (uint32_t)bw.len;
    }

    if (rc == 0) {
        qsort(rlens, n_rows, sizeof(v4_row_len_t), cmp_v4_row_len);
        size_t cur = 0;
        for (size_t g = 0; g < n_grp; g++) {
            size_t r0 = g * 64U;
            size_t r1 = (r0 + 64U < n_rows) ? (r0 + 64U) : n_rows;
            uint32_t ml = 0;
            for (size_t i = r0; i < r1; i++) {
                if (rlens[i].n_words > ml) ml = rlens[i].n_words;
            }
            size_t tile_words = (size_t)ml * 64U;
            if (cur + tile_words + 128U > cap_words) { rc = -5; break; }
            grp_base_out[g] = (uint32_t)cur;
            uint32_t *tile = stream_out + cur;
            memset(tile, 0, tile_words * sizeof(uint32_t));
            for (size_t i = r0; i < r1; i++) {
                size_t l = i - r0;
                uint32_t orig_r = rlens[i].row_idx;
                if (sorted_order_out) sorted_order_out[i] = orig_r;
                row_meta2_out[i * 2U + 0] = all_m0[orig_r];
                row_meta2_out[i * 2U + 1] = all_m1[orig_r];
                const uint32_t *sw = all_words + (size_t)orig_r * max_w;
                for (uint32_t wi = 0; wi < rlens[i].n_words; wi++) {
                    tile[(size_t)wi * 64U + l] = sw[wi];
                }
            }
            cur += tile_words;
        }
        if (rc == 0) {
            memset(stream_out + cur, 0, 128U * sizeof(uint32_t));
            cur += 128U;
            *words_out = cur;
        }
    }

    free(all_words); free(all_m0); free(all_m1); free(rlens);
    free(ops0); free(ops1); free(ops2); free(ops3);
    return rc;
}

int tans_v4_decode_w1_w64_sorted(const tans_v4_dual_table_t *dtbl,
                                 size_t n_rows, size_t n_blocks, uint8_t base_e8m0,
                                 int inline_scales,
                                 const uint8_t *ext_scales_sorted,
                                 const uint32_t *row_meta2,
                                 const uint32_t *grp_base,
                                 const uint32_t *stream, size_t stream_words,
                                 uint8_t *nibbles_out,
                                 uint8_t *scales_out,
                                 uint16_t *orig_col_out) {
    if (!dtbl || !row_meta2 || !grp_base || !stream || !nibbles_out || !scales_out)
        return -1;
    if (!inline_scales && !ext_scales_sorted) return -2;

    const size_t k = n_blocks * 32U;
    for (size_t i = 0; i < n_rows; i++) {
        size_t g = i >> 6;
        size_t l = i & 63U;
        uint32_t m0 = row_meta2[i * 2U + 0];
        uint32_t m1 = row_meta2[i * 2U + 1];
        uint32_t st[4] = {
            m0 & 511U, (m0 >> 9) & 511U, m1 & 511U, (m1 >> 9) & 511U
        };
        if (orig_col_out) orig_col_out[i] = (uint16_t)((m0 >> 18) & 0x0FFFU);
        size_t pos = (size_t)grp_base[g] + l;
        uint64_t bb = 0;
        int32_t ba = 0;
        uint8_t *dn = nibbles_out + i * k;
        uint8_t *ds = scales_out + i * n_blocks;

        for (size_t b = 0; b < n_blocks; b++) {
            uint8_t e8;
            if (inline_scales) {
                if (ba < 32) {
                    if (pos >= stream_words) return -3;
                    bb |= ((uint64_t)stream[pos]) << (uint32_t)ba;
                    ba += 32; pos += 64U;
                }
                uint32_t lo = (uint32_t)bb;
                uint32_t nbe;
                if ((lo & 1U) == 0U) { e8 = base_e8m0; nbe = 1U; }
                else if (((lo >> 1) & 1U) == 0U) { e8 = (uint8_t)(base_e8m0 + 1U); nbe = 2U; }
                else { e8 = (uint8_t)((lo >> 2) & 0xFFU); nbe = 10U; }
                bb >>= nbe; ba -= (int32_t)nbe;
            } else {
                /* ext_scales_sorted is in [n_grp, n_blocks, 64] coalesced layout */
                e8 = ext_scales_sorted[(g * n_blocks + b) * 64U + l];
            }
            ds[b] = e8;
            const tans_v4_table_t *t = &dtbl->bkt[(e8 > base_e8m0) ? 1U : 0U];

            for (size_t q = 0; q < 8U; q++) {
                if (ba < 32) {
                    if (pos >= stream_words) return -4;
                    bb |= ((uint64_t)stream[pos]) << (uint32_t)ba;
                    ba += 32; pos += 64U;
                }
                uint32_t bb32 = (uint32_t)bb;
                uint32_t tot = 0;
                for (int lane = 0; lane < 4; lane++) {
                    uint32_t s = st[lane];
                    dn[b * 32U + q * 4U + (size_t)lane] = t->sym_at[s];
                    uint32_t e = t->lut[s];
                    uint32_t nb = (e >> 10) & 15U;
                    uint32_t mk = (e >> 14) & 255U;
                    st[lane] = (e & NC16_V4_TABLE_MASK) + (bb32 & mk);
                    bb32 >>= nb;
                    tot += nb;
                }
                bb >>= tot; ba -= (int32_t)tot;
            }
        }
    }
    return 0;
}

/* -------------------------------------------------------------------------- */
/* 9. Routed MXFP4 v4 w2: ZSKIP-1L & ROWMAJOR                                 */
/* -------------------------------------------------------------------------- */

size_t tans_v4_w2_zskip_1l_bound(uint16_t n_alive) {
    /* Each alive col <= 18 init bits + 766 * 8 bits = 6146 bits <= 193 u32 words */
    return (size_t)n_alive * 194U + 4U;
}

int tans_v4_pack_w2_zskip_1l(const tans_v4_dual_table_t *dtbl,
                             const uint8_t *w2_nib_alive,
                             const uint8_t *w2_scales,
                             const uint16_t *alive_idx, uint16_t n_alive,
                             uint8_t base_e8m0,
                             uint32_t *col_off_out,
                             uint32_t *stream_out, size_t cap_words,
                             size_t *words_out) {
    if (!dtbl || !w2_nib_alive || !w2_scales || !alive_idx ||
        !col_off_out || !stream_out || !words_out)
        return -1;
    memset(col_off_out, 0, NC16_EXPERT_HIDDEN_DIM * sizeof(uint32_t));
    bit_op_t ops0[384], ops1[384];
    size_t cur = 0;

    for (uint16_t a = 0; a < n_alive; a++) {
        uint16_t orig_k = alive_idx[a];
        uint32_t blk = (uint32_t)(orig_k >> 5);
        col_off_out[orig_k] = (uint32_t)cur;

        uint32_t st0 = 0, st1 = 0;
        for (int p = 383; p >= 0; p--) {
            uint32_t r0 = (uint32_t)(2 * p);
            uint32_t r1 = (uint32_t)(2 * p + 1);
            const tans_v4_table_t *t0 = &dtbl->bkt[(w2_scales[r0 * 128U + blk] > base_e8m0) ? 1U : 0U];
            const tans_v4_table_t *t1 = &dtbl->bkt[(w2_scales[r1 * 128U + blk] > base_e8m0) ? 1U : 0U];
            if (v4_enc_step(t0, w2_nib_alive[(size_t)r0 * n_alive + a], &st0, &ops0[p]) != 0 ||
                v4_enc_step(t1, w2_nib_alive[(size_t)r1 * n_alive + a], &st1, &ops1[p]) != 0) {
                return -2;
            }
        }

        u32_bitwriter_t bw;
        bw_init(&bw, stream_out + cur, cap_words - cur);
        if (bw_put(&bw, st0, NC16_V4_TABLE_LOG) != 0 ||
            bw_put(&bw, st1, NC16_V4_TABLE_LOG) != 0) return -3;
        for (int p = 0; p < 383; p++) {
            if (bw_put(&bw, ops0[p].val, ops0[p].nb) != 0 ||
                bw_put(&bw, ops1[p].val, ops1[p].nb) != 0) return -3;
        }
        if (bw_flush(&bw) != 0) return -4;
        cur += bw.len;
    }
    if (cur + 2U > cap_words) return -5;
    stream_out[cur++] = 0;
    stream_out[cur++] = 0;
    *words_out = cur;
    return 0;
}

int tans_v4_decode_w2_zskip_1l(const tans_v4_dual_table_t *dtbl,
                               const uint8_t *w2_scales,
                               const uint16_t *alive_idx, uint16_t n_alive,
                               uint8_t base_e8m0,
                               const uint32_t *col_off,
                               const uint32_t *stream, size_t stream_words,
                               uint8_t *w2_nib_alive_out) {
    if (!dtbl || !w2_scales || !alive_idx || !col_off || !stream || !w2_nib_alive_out)
        return -1;
    for (uint16_t a = 0; a < n_alive; a++) {
        uint16_t orig_k = alive_idx[a];
        uint32_t blk = (uint32_t)(orig_k >> 5);
        size_t pos = (size_t)col_off[orig_k];
        if (pos >= stream_words) return -2;
        uint64_t bb = (uint64_t)stream[pos++];
        int32_t ba = 32;
        uint32_t st0 = (uint32_t)(bb & NC16_V4_TABLE_MASK); bb >>= NC16_V4_TABLE_LOG; ba -= (int32_t)NC16_V4_TABLE_LOG;
        uint32_t st1 = (uint32_t)(bb & NC16_V4_TABLE_MASK); bb >>= NC16_V4_TABLE_LOG; ba -= (int32_t)NC16_V4_TABLE_LOG;

        for (int p = 0; p < 384; p++) {
            uint32_t r0 = (uint32_t)(2 * p);
            uint32_t r1 = (uint32_t)(2 * p + 1);
            const tans_v4_table_t *t0 = &dtbl->bkt[(w2_scales[r0 * 128U + blk] > base_e8m0) ? 1U : 0U];
            const tans_v4_table_t *t1 = &dtbl->bkt[(w2_scales[r1 * 128U + blk] > base_e8m0) ? 1U : 0U];
            w2_nib_alive_out[(size_t)r0 * n_alive + a] = t0->sym_at[st0];
            w2_nib_alive_out[(size_t)r1 * n_alive + a] = t1->sym_at[st1];
            if (p < 383) {
                if (ba < 16) {
                    if (pos >= stream_words) return -3;
                    bb |= ((uint64_t)stream[pos++]) << (uint32_t)ba;
                    ba += 32;
                }
                uint32_t e0 = t0->lut[st0];
                uint32_t nb0 = (e0 >> 10) & 15U;
                uint32_t mk0 = (e0 >> 14) & 255U;
                st0 = (e0 & NC16_V4_TABLE_MASK) + ((uint32_t)bb & mk0);
                bb >>= nb0; ba -= (int32_t)nb0;

                uint32_t e1 = t1->lut[st1];
                uint32_t nb1 = (e1 >> 10) & 15U;
                uint32_t mk1 = (e1 >> 14) & 255U;
                st1 = (e1 & NC16_V4_TABLE_MASK) + ((uint32_t)bb & mk1);
                bb >>= nb1; ba -= (int32_t)nb1;
            }
        }
    }
    return 0;
}

size_t tans_v4_w2_rm_bound(uint16_t n_alive) {
    uint32_t n_pad = ((uint32_t)n_alive + 3U) & ~3U;
    size_t max_w = (n_pad * 8U + 31U) / 32U + 2U;
    return 12U * max_w * 64U + 128U;
}

int tans_v4_pack_w2_rm_w64(const tans_v4_dual_table_t *dtbl,
                           const uint8_t *w2_nib_alive,
                           const uint8_t *w2_scales,
                           const uint16_t *alive_idx, uint16_t n_alive,
                           uint8_t base_e8m0,
                           uint32_t *row_meta2_out,
                           uint32_t *grp_base_out,
                           uint32_t *stream_out, size_t cap_words,
                           size_t *words_out) {
    if (!dtbl || !w2_nib_alive || !w2_scales || !alive_idx ||
        !row_meta2_out || !grp_base_out || !stream_out || !words_out || n_alive == 0)
        return -1;
    uint32_t n_pad = ((uint32_t)n_alive + 3U) & ~3U;
    uint32_t n_q = n_pad >> 2;
    size_t max_w = (n_pad * 8U + 31U) / 32U + 2U;

    uint32_t *all_words = (uint32_t *)malloc(768U * max_w * sizeof(uint32_t));
    uint32_t *all_m0 = (uint32_t *)malloc(768U * sizeof(uint32_t));
    uint32_t *all_m1 = (uint32_t *)malloc(768U * sizeof(uint32_t));
    v4_row_len_t rlens[768];
    bit_op_t *ops0 = (bit_op_t *)malloc(n_q * sizeof(bit_op_t));
    bit_op_t *ops1 = (bit_op_t *)malloc(n_q * sizeof(bit_op_t));
    bit_op_t *ops2 = (bit_op_t *)malloc(n_q * sizeof(bit_op_t));
    bit_op_t *ops3 = (bit_op_t *)malloc(n_q * sizeof(bit_op_t));
    if (!all_words || !all_m0 || !all_m1 || !ops0 || !ops1 || !ops2 || !ops3) {
        free(all_words); free(all_m0); free(all_m1);
        free(ops0); free(ops1); free(ops2); free(ops3);
        return -2;
    }

    int rc = 0;
    for (uint32_t r = 0; r < 768U && rc == 0; r++) {
        uint32_t st[4] = {0, 0, 0, 0};
        for (int qi = (int)n_q - 1; qi >= 0; qi--) {
            for (int w = 0; w < 4; w++) {
                uint32_t a = (uint32_t)qi * 4U + (uint32_t)w;
                uint8_t nib = 0, bkt = 0;
                if (a < n_alive) {
                    uint16_t ok = alive_idx[a];
                    nib = w2_nib_alive[(size_t)r * n_alive + a];
                    bkt = (w2_scales[r * 128U + (ok >> 5)] > base_e8m0) ? 1U : 0U;
                }
                bit_op_t *dst_op = (w == 0) ? &ops0[qi] : (w == 1 ? &ops1[qi] : (w == 2 ? &ops2[qi] : &ops3[qi]));
                if (v4_enc_step(&dtbl->bkt[bkt], nib, &st[w], dst_op) != 0) { rc = -3; break; }
            }
        }
        if (rc != 0) break;
        all_m0[r] = (st[0] & 511U) | ((st[1] & 511U) << 9) | ((r & 0x3FFU) << 18);
        all_m1[r] = (st[2] & 511U) | ((st[3] & 511U) << 9);

        u32_bitwriter_t bw;
        bw_init(&bw, all_words + (size_t)r * max_w, max_w);
        for (uint32_t qi = 0; qi + 1U < n_q; qi++) {
            bw_put(&bw, ops0[qi].val, ops0[qi].nb);
            bw_put(&bw, ops1[qi].val, ops1[qi].nb);
            bw_put(&bw, ops2[qi].val, ops2[qi].nb);
            bw_put(&bw, ops3[qi].val, ops3[qi].nb);
        }
        if (bw_flush(&bw) != 0) { rc = -4; break; }
        rlens[r].row_idx = r;
        rlens[r].n_words = (uint32_t)bw.len;
    }

    if (rc == 0) {
        qsort(rlens, 768U, sizeof(v4_row_len_t), cmp_v4_row_len);
        size_t cur = 0;
        for (uint32_t g = 0; g < 12U; g++) {
            uint32_t ml = 0;
            for (uint32_t l = 0; l < 64U; l++) {
                uint32_t nw = rlens[g * 64U + l].n_words;
                if (nw > ml) ml = nw;
            }
            size_t tw = (size_t)ml * 64U;
            if (cur + tw + 128U > cap_words) { rc = -5; break; }
            grp_base_out[g] = (uint32_t)cur;
            uint32_t *tile = stream_out + cur;
            memset(tile, 0, tw * sizeof(uint32_t));
            for (uint32_t l = 0; l < 64U; l++) {
                uint32_t idx = g * 64U + l;
                uint32_t orig_r = rlens[idx].row_idx;
                row_meta2_out[idx * 2U + 0] = all_m0[orig_r];
                row_meta2_out[idx * 2U + 1] = all_m1[orig_r];
                const uint32_t *sw = all_words + (size_t)orig_r * max_w;
                for (uint32_t wi = 0; wi < rlens[idx].n_words; wi++) {
                    tile[(size_t)wi * 64U + l] = sw[wi];
                }
            }
            cur += tw;
        }
        if (rc == 0) {
            memset(stream_out + cur, 0, 128U * sizeof(uint32_t));
            cur += 128U;
            *words_out = cur;
        }
    }

    free(all_words); free(all_m0); free(all_m1);
    free(ops0); free(ops1); free(ops2); free(ops3);
    return rc;
}

int tans_v4_decode_w2_rm_w64(const tans_v4_dual_table_t *dtbl,
                             const uint8_t *w2_scales,
                             const uint16_t *alive_idx, uint16_t n_alive,
                             uint8_t base_e8m0,
                             const uint32_t *row_meta2,
                             const uint32_t *grp_base,
                             const uint32_t *stream, size_t stream_words,
                             uint8_t *w2_nib_alive_out) {
    if (!dtbl || !w2_scales || !alive_idx || !row_meta2 || !grp_base ||
        !stream || !w2_nib_alive_out || n_alive == 0)
        return -1;
    uint32_t n_pad = ((uint32_t)n_alive + 3U) & ~3U;
    uint32_t n_q = n_pad >> 2;
    for (uint32_t i = 0; i < 768U; i++) {
        uint32_t g = i >> 6;
        uint32_t l = i & 63U;
        uint32_t m0 = row_meta2[i * 2U + 0];
        uint32_t m1 = row_meta2[i * 2U + 1];
        uint32_t st[4] = { m0 & 511U, (m0 >> 9) & 511U, m1 & 511U, (m1 >> 9) & 511U };
        uint32_t orig_r = (m0 >> 18) & 0x3FFU;
        if (orig_r >= 768U) return -2;
        size_t pos = (size_t)grp_base[g] + l;
        uint64_t bb = 0;
        int32_t ba = 0;
        for (uint32_t qi = 0; qi < n_q; qi++) {
            if (ba < 32 && qi + 1U < n_q) {
                if (pos >= stream_words) return -3;
                bb |= ((uint64_t)stream[pos]) << (uint32_t)ba;
                pos += 64U; ba += 32;
            }
            uint32_t bb32 = (uint32_t)bb;
            uint32_t tot = 0;
            for (int w = 0; w < 4; w++) {
                uint32_t a = qi * 4U + (uint32_t)w;
                uint8_t bkt = 0;
                if (a < n_alive) {
                    uint16_t ok = alive_idx[a];
                    bkt = (w2_scales[orig_r * 128U + (ok >> 5)] > base_e8m0) ? 1U : 0U;
                }
                const tans_v4_table_t *t = &dtbl->bkt[bkt];
                uint32_t s = st[w];
                if (a < n_alive) w2_nib_alive_out[(size_t)orig_r * n_alive + a] = t->sym_at[s];
                if (qi + 1U < n_q) {
                    uint32_t e = t->lut[s];
                    uint32_t nb = (e >> 10) & 15U;
                    uint32_t mk = (e >> 14) & 255U;
                    st[w] = (e & NC16_V4_TABLE_MASK) + (bb32 & mk);
                    bb32 >>= nb; tot += nb;
                }
            }
            if (qi + 1U < n_q) { bb >>= tot; ba -= (int32_t)tot; }
        }
    }
    return 0;
}
