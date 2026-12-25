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
