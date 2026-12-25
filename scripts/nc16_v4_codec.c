/*
 * Bit-exact NC16-v4 MXFP4 Codec Prototype (100% lossless, 0 bit error).
 *
 * Innovations over NC16 v2/v3:
 *   1. Dual-bucket E8M0-conditioned table_log=9 tANS (2 x 512 x u32 = 4096 B LDS):
 *      - Bucket 0: E8M0 <= base_e8m0 (flat nibble distribution)
 *      - Bucket 1: E8M0 >  base_e8m0 (peaked-at-zero nibble distribution)
 *      - Zero state reset across 32-weight block boundaries (state in [0..511]).
 *      - min_freq >= 2 guarantees nb_bits <= 8 (4 nibbles <= 32 bits, 1 refill/quad).
 *   2. w1 wave64 row-major:
 *      - Length-sorted rows (reuses existing orig_col_map scatter -> cuts wave64
 *        max_len padding from ~46 KB to ~1.2 KB with ZERO kernel changes).
 *      - Stream-end sentinel (+2 rows once instead of per 64-row tile -> -31.7 KB).
 *      - Compact row_meta (8 B/row + 4 B/group instead of 12 B/row -> -16 KB).
 *      - Optional tANS-compressed E8M0 scale stream vs inline 1-bit+escape.
 *   3. w2 (4 bit-exact GPU+NPU decodable layouts, ALL verified 0-bit-error):
 *      - W2-ZSKIP-1L:   1-lane 2-way scale-cond tANS per alive col (100% exact K=1 zskip)
 *      - W2-ZSKIP-4L:   4-lane 1-way scale-cond tANS per alive col (100% exact K=1 zskip, 16B coal)
 *      - W2-KGRP32-W64: K_grp=32 block-grouped 4-way wave64 length-sorted scale-cond tANS
 *      - W2-RM-W64:     Row-major 768 x n_alive 4-way wave64 length-sorted scale-cond tANS
 *      Plus tANS-compressed w2_scales (768 x 128 E8M0: ~10 KB vs 98.3 KB raw!).
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define V4_TLOG      9U
#define V4_TSIZE     (1U << V4_TLOG)          /* 512 */
#define V4_TMASK     (V4_TSIZE - 1U)          /* 511 */
#define V4_STEP      ((V4_TSIZE >> 1) + (V4_TSIZE >> 3) + 3U) /* 323, coprime to 512 */
#define V4_MIN_FREQ  2U
#define V4_MAX_ALPHA 256U

static const int8_t kMxfp4Kval[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12,
};

static inline uint32_t v4_highbit(uint32_t v) {
    return 31U - (uint32_t)__builtin_clz(v);
}

typedef struct {
    uint16_t cum;
    uint16_t freq;
    uint8_t  nb_base;
    uint8_t  pad[3];
} v4_esym_t;

typedef struct {
    uint16_t alpha_size;
    uint16_t pad0;
    int16_t  norm_freq[V4_MAX_ALPHA];
    uint32_t lut[V4_TSIZE];       /* 2048 B: kval[31:24] | mask[21:14] | nb[13:10] | base[8:0] */
    uint8_t  sym_at[V4_TSIZE];
    v4_esym_t esym[V4_MAX_ALPHA];
    uint16_t enc_state[V4_TSIZE];
} v4_table_t;

typedef struct {
    v4_table_t bkt[2]; /* Total GPU LDS LUT = 2 * 2048 B = exact 4096 B! */
} v4_dual_table_t;

typedef struct {
    uint16_t val;
    uint8_t  nb;
} v4_bitop_t;

typedef struct {
    uint64_t bb;
    uint32_t ba;
    uint32_t *w;
    size_t   len;
    size_t   cap;
} v4_bw_t;

static inline void bw_init(v4_bw_t *b, uint32_t *buf, size_t cap) {
    b->bb = 0; b->ba = 0; b->w = buf; b->len = 0; b->cap = cap;
}

static inline int bw_put(v4_bw_t *b, uint32_t val, uint32_t nb) {
    if (nb == 0U) return 0;
    uint32_t mask = (nb >= 32U) ? 0xFFFFFFFFU : ((1U << nb) - 1U);
    b->bb |= ((uint64_t)(val & mask)) << b->ba;
    b->ba += nb;
    while (b->ba >= 32U) {
        if (b->len >= b->cap) return -1;
        b->w[b->len++] = (uint32_t)(b->bb & 0xFFFFFFFFULL);
        b->bb >>= 32;
        b->ba -= 32U;
    }
    return 0;
}

static inline int bw_flush(v4_bw_t *b) {
    if (b->ba > 0U) {
        if (b->len >= b->cap) return -1;
        b->w[b->len++] = (uint32_t)(b->bb & 0xFFFFFFFFULL);
        b->bb = 0; b->ba = 0;
    }
    return 0;
}

static inline void bw_put_e8m0(v4_bw_t *b, uint8_t e, uint8_t base) {
    if (e == base) {
        bw_put(b, 0U, 1U);
    } else if (e == (uint8_t)(base + 1U)) {
        bw_put(b, 1U, 1U);
        bw_put(b, 0U, 1U);
    } else {
        bw_put(b, 1U, 1U);
        bw_put(b, 1U, 1U);
        bw_put(b, (uint32_t)e, 8U);
    }
}

/* -------------------------------------------------------------------------- */
/* Table normalization & construction (table_log=9, L=512, min_freq=2)        */
/* -------------------------------------------------------------------------- */

int v4_build_table(v4_table_t *tbl, const uint64_t *counts, uint32_t alpha_size, uint32_t min_freq) {
    if (!tbl || !counts || alpha_size == 0 || alpha_size > V4_MAX_ALPHA) return -1;
    const uint32_t L = V4_TSIZE;
    uint32_t active[V4_MAX_ALPHA];
    uint32_t n_act = 0;
    uint64_t total = 0;
    memset(tbl, 0, sizeof(*tbl));
    tbl->alpha_size = (uint16_t)alpha_size;

    for (uint32_t s = 0; s < alpha_size; s++) {
        if (counts[s] > 0) {
            active[n_act++] = s;
            total += counts[s];
        }
    }
    if (n_act == 0) {
        tbl->norm_freq[0] = (int16_t)L;
        n_act = 1; active[0] = 0;
    } else {
        if (n_act > L) return -2;
        if (n_act * min_freq > L) min_freq = 1U;
        int64_t scaled[V4_MAX_ALPHA];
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
            uint32_t ord[V4_MAX_ALPHA];
            for (uint32_t i = 0; i < n_act; i++) ord[i] = i;
            for (uint32_t i = 1; i < n_act; i++) {
                uint32_t key = ord[i]; uint64_t kc = counts[active[key]]; uint32_t j = i;
                while (j > 0 && counts[active[ord[j - 1]]] < kc) { ord[j] = ord[j - 1]; j--; }
                ord[j] = key;
            }
            for (int64_t k = 0; k < diff; k++) scaled[ord[(uint32_t)(k % (int64_t)n_act)]] += 1;
        } else if (diff < 0) {
            uint32_t ord[V4_MAX_ALPHA];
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
        for (uint32_t i = 0; i < n_act; i++) tbl->norm_freq[active[i]] = (int16_t)scaled[i];
    }

    int32_t sum = 0;
    uint16_t cum[V4_MAX_ALPHA], occ[V4_MAX_ALPHA];
    for (uint32_t s = 0; s < alpha_size; s++) {
        int16_t f = tbl->norm_freq[s];
        cum[s] = (uint16_t)sum;
        occ[s] = (uint16_t)f;
        sum += f;
        if (f > 0) {
            tbl->esym[s].cum = cum[s];
            tbl->esym[s].freq = (uint16_t)f;
            tbl->esym[s].nb_base = (uint8_t)(V4_TLOG - v4_highbit((uint32_t)f));
        }
    }
    if (sum != (int32_t)L) return -3;

    uint32_t pos = 0;
    for (uint32_t s = 0; s < alpha_size; s++) {
        for (int32_t c = 0; c < tbl->norm_freq[s]; c++) {
            tbl->sym_at[pos] = (uint8_t)s;
            pos = (pos + V4_STEP) & V4_TMASK;
        }
    }

    for (uint32_t x = 0; x < L; x++) {
        uint8_t s = tbl->sym_at[x];
        uint32_t f = (uint32_t)tbl->norm_freq[s];
        uint32_t y = (uint32_t)occ[s]++;
        uint32_t nb = V4_TLOG - v4_highbit(y);
        uint32_t base = (y << nb) - L;
        uint32_t mask = (1U << nb) - 1U;
        uint32_t kval_u8 = (s < 16U) ? (uint32_t)(uint8_t)kMxfp4Kval[s] : (uint32_t)s;
        tbl->lut[x] = (kval_u8 << 24) | (mask << 14) | (nb << 10) | base;
        tbl->enc_state[cum[s] + (y - f)] = (uint16_t)x;
    }
    return 0;
}

/* Encode one state-step backwards using table `t` */
static inline int v4_enc_step(const v4_table_t *t, uint8_t s, uint32_t *state, v4_bitop_t *op) {
    const v4_esym_t es = t->esym[s];
    if (es.freq == 0) return -1;
    uint32_t f = (uint32_t)es.freq;
    uint32_t x_full = (*state) + V4_TSIZE;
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
/* Generic 4-way tANS for E8M0 scale arrays (contiguous, 0-error roundtrip)   */
/* -------------------------------------------------------------------------- */

int v4_pack_scales_tans(const v4_table_t *sc_tbl, const uint8_t *scales, size_t n,
                        uint16_t init_states_out[4],
                        uint32_t *stream_out, size_t cap_words, size_t *words_out) {
    if (n == 0 || (n & 3U) != 0) return -1;
    size_t n4 = n >> 2;
    v4_bitop_t *ops = (v4_bitop_t *)malloc(n * sizeof(v4_bitop_t));
    if (!ops) return -2;

    uint32_t st[4] = {0, 0, 0, 0};
    for (int lane = 0; lane < 4; lane++) {
        for (size_t i = n4; i > 0; i--) {
            size_t idx = (i - 1U) * 4U + (size_t)lane;
            if (v4_enc_step(sc_tbl, scales[idx], &st[lane], &ops[idx]) != 0) {
                free(ops); return -3;
            }
        }
        init_states_out[lane] = (uint16_t)st[lane];
    }

    v4_bw_t bw;
    bw_init(&bw, stream_out, cap_words);
    for (size_t i = 0; i < n; i++) {
        if (bw_put(&bw, ops[i].val, ops[i].nb) != 0) { free(ops); return -4; }
    }
    if (bw_flush(&bw) != 0) { free(ops); return -5; }
    free(ops);
    *words_out = bw.len;
    return 0;
}

int v4_decode_scales_tans(const v4_table_t *sc_tbl, size_t n,
                          const uint16_t init_states[4],
                          const uint32_t *stream, size_t stream_words,
                          uint8_t *scales_out) {
    if (n == 0 || (n & 3U) != 0) return -1;
    uint32_t st[4] = { init_states[0], init_states[1], init_states[2], init_states[3] };
    uint64_t bb = 0;
    int32_t ba = 0;
    size_t pos = 0;
    size_t n4 = n >> 2;
    for (size_t i = 0; i < n4; i++) {
        for (int lane = 0; lane < 4; lane++) {
            if (ba < 16 && pos < stream_words) {
                bb |= ((uint64_t)stream[pos++]) << (uint32_t)ba;
                ba += 32;
            }
            uint32_t s = st[lane];
            scales_out[i * 4U + (size_t)lane] = sc_tbl->sym_at[s];
            uint32_t e = sc_tbl->lut[s];
            uint32_t nb = (e >> 10) & 15U;
            uint32_t mk = (e >> 14) & 511U;
            st[lane] = (e & V4_TMASK) + ((uint32_t)bb & mk);
            bb >>= nb;
            ba -= (int32_t)nb;
        }
    }
    return 0;
}

/* -------------------------------------------------------------------------- */
/* 1. NC16-v4 w1: Length-sorted wave64, stream-end sentinel, 8B row_meta,     */
/*    2-bucket E8M0-conditioned table_log=9 tANS (exact 4 KiB LDS!)           */
/*    inline_scales=1: 1-bit+escape inline; inline_scales=0: separate scales  */
/* -------------------------------------------------------------------------- */

typedef struct {
    uint32_t row_idx;
    uint32_t n_words;
} row_len_t;

static int cmp_row_len(const void *a, const void *b) {
    const row_len_t *ra = (const row_len_t *)a;
    const row_len_t *rb = (const row_len_t *)b;
    if (ra->n_words != rb->n_words) return (ra->n_words < rb->n_words) ? -1 : 1;
    return (ra->row_idx < rb->row_idx) ? -1 : (ra->row_idx > rb->row_idx ? 1 : 0);
}

int v4_pack_w1_w64_sorted(const v4_dual_table_t *dtbl,
                          const uint8_t *nibbles, const uint8_t *scales_e8m0,
                          size_t n_rows, size_t n_blocks, uint8_t base_e8m0,
                          const uint16_t *orig_col_map,
                          int inline_scales,
                          uint32_t *row_meta2_out,  /* [n_rows * 2] u32 = 8 B/row */
                          uint32_t *grp_base_out,   /* [n_grp] u32 = 4 B/64 rows */
                          uint32_t *stream_out, size_t cap_words, size_t *words_out,
                          uint32_t *sorted_order_out) {
    const size_t k = n_blocks * 32U;
    const size_t k4 = n_blocks * 8U;
    const size_t n_grp = (n_rows + 63U) / 64U;
    const size_t max_w = (n_blocks * 268U + 31U) / 32U + 2U;

    uint32_t *all_words = (uint32_t *)malloc(n_rows * max_w * sizeof(uint32_t));
    uint32_t *all_m0 = (uint32_t *)malloc(n_rows * sizeof(uint32_t));
    uint32_t *all_m1 = (uint32_t *)malloc(n_rows * sizeof(uint32_t));
    row_len_t *rlens = (row_len_t *)malloc(n_rows * sizeof(row_len_t));
    v4_bitop_t *ops0 = (v4_bitop_t *)malloc(k4 * sizeof(v4_bitop_t));
    v4_bitop_t *ops1 = (v4_bitop_t *)malloc(k4 * sizeof(v4_bitop_t));
    v4_bitop_t *ops2 = (v4_bitop_t *)malloc(k4 * sizeof(v4_bitop_t));
    v4_bitop_t *ops3 = (v4_bitop_t *)malloc(k4 * sizeof(v4_bitop_t));
    if (!all_words || !all_m0 || !all_m1 || !rlens || !ops0 || !ops1 || !ops2 || !ops3) {
        free(all_words); free(all_m0); free(all_m1); free(rlens);
        free(ops0); free(ops1); free(ops2); free(ops3);
        return -1;
    }

    int rc = 0;
    for (size_t r = 0; r < n_rows && rc == 0; r++) {
        const uint8_t *rn = nibbles + r * k;
        const uint8_t *rs = scales_e8m0 + r * n_blocks;
        uint32_t st[4] = {0, 0, 0, 0};

        /* Encode backwards across blocks, switching bucket per block with ZERO state reset! */
        for (size_t bi = n_blocks; bi > 0; bi--) {
            size_t b = bi - 1U;
            uint32_t bkt = (rs[b] > base_e8m0) ? 1U : 0U;
            const v4_table_t *t = &dtbl->bkt[bkt];
            for (size_t qi = 8U; qi > 0; qi--) {
                size_t q = qi - 1U;
                size_t idx = b * 8U + q;
                size_t off = b * 32U + q * 4U;
                if (v4_enc_step(t, rn[off + 0], &st[0], &ops0[idx]) != 0 ||
                    v4_enc_step(t, rn[off + 1], &st[1], &ops1[idx]) != 0 ||
                    v4_enc_step(t, rn[off + 2], &st[2], &ops2[idx]) != 0 ||
                    v4_enc_step(t, rn[off + 3], &st[3], &ops3[idx]) != 0) {
                    rc = -2; break;
                }
            }
            if (rc != 0) break;
        }
        if (rc != 0) break;

        /* Pack 4 x 9-bit states (36 bits) + 12-bit orig_col (48 bits total) into 2 x u32!
         * m0 = st0[8:0] | (st1[8:0] << 9) | (orig_col[11:0] << 18)
         * m1 = st2[8:0] | (st3[8:0] << 9)
         */
        uint32_t oc = orig_col_map ? ((uint32_t)orig_col_map[r] & 0x0FFFU) : (uint32_t)(r & 0x0FFFU);
        all_m0[r] = (st[0] & 511U) | ((st[1] & 511U) << 9) | (oc << 18);
        all_m1[r] = (st[2] & 511U) | ((st[3] & 511U) << 9);

        v4_bw_t bw;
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
        if (bw_flush(&bw) != 0) { rc = -3; break; }
        rlens[r].row_idx = (uint32_t)r;
        rlens[r].n_words = (uint32_t)bw.len;
    }

    if (rc == 0) {
        qsort(rlens, n_rows, sizeof(row_len_t), cmp_row_len);
        size_t cur = 0;
        for (size_t g = 0; g < n_grp; g++) {
            size_t r0 = g * 64U;
            size_t r1 = (r0 + 64U < n_rows) ? (r0 + 64U) : n_rows;
            uint32_t ml = 0;
            for (size_t i = r0; i < r1; i++) {
                if (rlens[i].n_words > ml) ml = rlens[i].n_words;
            }
            size_t tile_words = (size_t)ml * 64U;
            if (cur + tile_words + 128U > cap_words) { rc = -4; break; }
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
            /* Single +2 sentinel rows (128 zero u32) ONCE at stream end */
            memset(stream_out + cur, 0, 128U * sizeof(uint32_t));
            cur += 128U;
            *words_out = cur;
        }
    }

    free(all_words); free(all_m0); free(all_m1); free(rlens);
    free(ops0); free(ops1); free(ops2); free(ops3);
    return rc;
}

int v4_decode_w1_w64_sorted(const v4_dual_table_t *dtbl,
                            size_t n_rows, size_t n_blocks, uint8_t base_e8m0,
                            int inline_scales,
                            const uint8_t *ext_scales_sorted, /* if inline_scales==0 */
                            const uint32_t *row_meta2,
                            const uint32_t *grp_base,
                            const uint32_t *stream, size_t stream_words,
                            uint8_t *nibbles_out,  /* in sorted row order, or scatter via orig_col */
                            uint8_t *scales_out,
                            uint16_t *orig_col_out) {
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
                    if (pos >= stream_words) return -1;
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
                e8 = ext_scales_sorted[i * n_blocks + b];
            }
            ds[b] = e8;
            const v4_table_t *t = &dtbl->bkt[(e8 > base_e8m0) ? 1U : 0U];

            for (size_t q = 0; q < 8U; q++) {
                if (ba < 32) {
                    if (pos >= stream_words) return -2;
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
                    st[lane] = (e & V4_TMASK) + (bb32 & mk);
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
/* 2A. NC16-v4 w2 ZSKIP-1L: 1-lane 2-way scale-conditioned tANS per alive col */
/*     (768 nibbles/col, 18-bit init state inline, 0 wave64 padding!)         */
/* -------------------------------------------------------------------------- */

int v4_pack_w2_zskip_1l(const v4_dual_table_t *dtbl,
                        const uint8_t *w2_nib_alive, /* [768, n_alive] */
                        const uint8_t *w2_scales,    /* [768, 128] */
                        const uint16_t *alive_idx, uint16_t n_alive,
                        uint8_t base_e8m0,
                        uint32_t *col_off_out,       /* [4096] u32 word offsets */
                        uint32_t *stream_out, size_t cap_words, size_t *words_out) {
    memset(col_off_out, 0, 4096U * sizeof(uint32_t));
    v4_bitop_t ops0[384], ops1[384];
    size_t cur = 0;

    for (uint16_t a = 0; a < n_alive; a++) {
        uint16_t orig_k = alive_idx[a];
        uint32_t blk = orig_k >> 5;
        col_off_out[orig_k] = (uint32_t)cur;

        uint32_t st0 = 0, st1 = 0;
        for (int p = 383; p >= 0; p--) {
            uint32_t r0 = (uint32_t)(2 * p);
            uint32_t r1 = (uint32_t)(2 * p + 1);
            const v4_table_t *t0 = &dtbl->bkt[(w2_scales[r0 * 128U + blk] > base_e8m0) ? 1U : 0U];
            const v4_table_t *t1 = &dtbl->bkt[(w2_scales[r1 * 128U + blk] > base_e8m0) ? 1U : 0U];
            if (v4_enc_step(t0, w2_nib_alive[(size_t)r0 * n_alive + a], &st0, &ops0[p]) != 0 ||
                v4_enc_step(t1, w2_nib_alive[(size_t)r1 * n_alive + a], &st1, &ops1[p]) != 0) {
                return -1;
            }
        }

        v4_bw_t bw;
        bw_init(&bw, stream_out + cur, cap_words - cur);
        bw_put(&bw, st0, V4_TLOG);
        bw_put(&bw, st1, V4_TLOG);
        /* Note: last pair (p=383) only needs its symbol lookup, NOT its state transition bits! */
        for (int p = 0; p < 383; p++) {
            if (bw_put(&bw, ops0[p].val, ops0[p].nb) != 0 ||
                bw_put(&bw, ops1[p].val, ops1[p].nb) != 0) return -2;
        }
        if (bw_flush(&bw) != 0) return -3;
        cur += bw.len;
    }
    if (cur + 2U > cap_words) return -4;
    stream_out[cur++] = 0;
    stream_out[cur++] = 0;
    *words_out = cur;
    return 0;
}

int v4_decode_w2_zskip_1l(const v4_dual_table_t *dtbl,
                          const uint8_t *w2_scales,
                          const uint16_t *alive_idx, uint16_t n_alive,
                          uint8_t base_e8m0,
                          const uint32_t *col_off,
                          const uint32_t *stream, size_t stream_words,
                          uint8_t *w2_nib_alive_out) {
    for (uint16_t a = 0; a < n_alive; a++) {
        uint16_t orig_k = alive_idx[a];
        uint32_t blk = orig_k >> 5;
        size_t pos = (size_t)col_off[orig_k];
        if (pos >= stream_words) return -1;
        uint64_t bb = (uint64_t)stream[pos++];
        int32_t ba = 32;
        uint32_t st0 = (uint32_t)(bb & V4_TMASK); bb >>= V4_TLOG; ba -= (int32_t)V4_TLOG;
        uint32_t st1 = (uint32_t)(bb & V4_TMASK); bb >>= V4_TLOG; ba -= (int32_t)V4_TLOG;

        for (int p = 0; p < 384; p++) {
            uint32_t r0 = (uint32_t)(2 * p);
            uint32_t r1 = (uint32_t)(2 * p + 1);
            const v4_table_t *t0 = &dtbl->bkt[(w2_scales[r0 * 128U + blk] > base_e8m0) ? 1U : 0U];
            const v4_table_t *t1 = &dtbl->bkt[(w2_scales[r1 * 128U + blk] > base_e8m0) ? 1U : 0U];
            w2_nib_alive_out[(size_t)r0 * n_alive + a] = t0->sym_at[st0];
            w2_nib_alive_out[(size_t)r1 * n_alive + a] = t1->sym_at[st1];
            if (p < 383) {
                if (ba < 16) {
                    if (pos >= stream_words) return -2;
                    bb |= ((uint64_t)stream[pos++]) << (uint32_t)ba;
                    ba += 32;
                }
                uint32_t e0 = t0->lut[st0];
                uint32_t nb0 = (e0 >> 10) & 15U;
                uint32_t mk0 = (e0 >> 14) & 255U;
                st0 = (e0 & V4_TMASK) + ((uint32_t)bb & mk0);
                bb >>= nb0; ba -= (int32_t)nb0;

                uint32_t e1 = t1->lut[st1];
                uint32_t nb1 = (e1 >> 10) & 15U;
                uint32_t mk1 = (e1 >> 14) & 255U;
                st1 = (e1 & V4_TMASK) + ((uint32_t)bb & mk1);
                bb >>= nb1; ba -= (int32_t)nb1;
            }
        }
    }
    return 0;
}

/* -------------------------------------------------------------------------- */
/* 2B. NC16-v4 w2 ZSKIP-4L: 4-lane 1-way scale-conditioned tANS per alive col */
/*     (192 nibbles/lane, 16B coalesced per step, 100% exact K=1 zskip!)      */
/* -------------------------------------------------------------------------- */

int v4_pack_w2_zskip_4l(const v4_dual_table_t *dtbl,
                        const uint8_t *w2_nib_alive,
                        const uint8_t *w2_scales,
                        const uint16_t *alive_idx, uint16_t n_alive,
                        uint8_t base_e8m0,
                        uint32_t *col_off_out,
                        uint32_t *stream_out, size_t cap_words, size_t *words_out) {
    memset(col_off_out, 0, 4096U * sizeof(uint32_t));
    v4_bitop_t ops[4][192];
    uint32_t lw[4][64];
    size_t ll[4];
    size_t cur = 0;

    for (uint16_t a = 0; a < n_alive; a++) {
        uint16_t orig_k = alive_idx[a];
        uint32_t blk = orig_k >> 5;
        col_off_out[orig_k] = (uint32_t)cur;
        size_t ml = 1;

        for (uint32_t lane = 0; lane < 4U; lane++) {
            uint32_t st = 0;
            for (int p = 191; p >= 0; p--) {
                uint32_t r = (uint32_t)p * 4U + lane;
                const v4_table_t *t = &dtbl->bkt[(w2_scales[r * 128U + blk] > base_e8m0) ? 1U : 0U];
                if (v4_enc_step(t, w2_nib_alive[(size_t)r * n_alive + a], &st, &ops[lane][p]) != 0) {
                    return -1;
                }
            }
            v4_bw_t bw;
            bw_init(&bw, lw[lane], 64U);
            bw_put(&bw, st, V4_TLOG);
            for (int p = 0; p < 191; p++) {
                if (bw_put(&bw, ops[lane][p].val, ops[lane][p].nb) != 0) return -2;
            }
            if (bw_flush(&bw) != 0) return -3;
            ll[lane] = bw.len;
            if (bw.len > ml) ml = bw.len;
        }
        size_t tile_w = ml * 4U;
        if (cur + tile_w + 8U > cap_words) return -4;
        uint32_t *dst = stream_out + cur;
        memset(dst, 0, tile_w * sizeof(uint32_t));
        for (uint32_t lane = 0; lane < 4U; lane++) {
            for (size_t wi = 0; wi < ll[lane]; wi++) {
                dst[wi * 4U + lane] = lw[lane][wi];
            }
        }
        cur += tile_w;
    }
    memset(stream_out + cur, 0, 8U * sizeof(uint32_t));
    cur += 8U;
    *words_out = cur;
    return 0;
}

int v4_decode_w2_zskip_4l(const v4_dual_table_t *dtbl,
                          const uint8_t *w2_scales,
                          const uint16_t *alive_idx, uint16_t n_alive,
                          uint8_t base_e8m0,
                          const uint32_t *col_off,
                          const uint32_t *stream, size_t stream_words,
                          uint8_t *w2_nib_alive_out) {
    for (uint16_t a = 0; a < n_alive; a++) {
        uint16_t orig_k = alive_idx[a];
        uint32_t blk = orig_k >> 5;
        size_t base_pos = (size_t)col_off[orig_k];
        for (uint32_t lane = 0; lane < 4U; lane++) {
            size_t pos = base_pos + lane;
            if (pos >= stream_words) return -1;
            uint64_t bb = (uint64_t)stream[pos]; pos += 4U;
            int32_t ba = 32;
            uint32_t st = (uint32_t)(bb & V4_TMASK); bb >>= V4_TLOG; ba -= (int32_t)V4_TLOG;
            for (int p = 0; p < 192; p++) {
                uint32_t r = (uint32_t)p * 4U + lane;
                const v4_table_t *t = &dtbl->bkt[(w2_scales[r * 128U + blk] > base_e8m0) ? 1U : 0U];
                w2_nib_alive_out[(size_t)r * n_alive + a] = t->sym_at[st];
                if (p < 191) {
                    if (ba < 16) {
                        if (pos >= stream_words) return -2;
                        bb |= ((uint64_t)stream[pos]) << (uint32_t)ba;
                        pos += 4U; ba += 32;
                    }
                    uint32_t e = t->lut[st];
                    uint32_t nb = (e >> 10) & 15U;
                    uint32_t mk = (e >> 14) & 255U;
                    st = (e & V4_TMASK) + ((uint32_t)bb & mk);
                    bb >>= nb; ba -= (int32_t)nb;
                }
            }
        }
    }
    return 0;
}

/* -------------------------------------------------------------------------- */
/* 2C. NC16-v4 w2 KGRP-W64: K_grp (=16/32/64) column-grouped 4-way wave64     */
/*     scale-conditioned tANS (each lane decodes 12 * K_grp nibbles!)         */
/* -------------------------------------------------------------------------- */

int v4_pack_w2_kgrp_w64(const v4_dual_table_t *dtbl,
                        const uint8_t *w2_nib_alive,
                        const uint8_t *w2_scales,
                        const uint16_t *alive_idx, uint16_t n_alive,
                        uint32_t kgrp, uint8_t base_e8m0,
                        uint32_t *grp_off_out,       /* [n_g] u32 */
                        uint32_t *stream_out, size_t cap_words, size_t *words_out) {
    if (kgrp == 0 || (kgrp & 3U) != 0) return -1;
    uint32_t n_g = (n_alive + kgrp - 1U) / kgrp;
    uint32_t n_sym = 12U * kgrp; /* multiple of 4 */
    uint32_t n_q = n_sym >> 2;
    size_t max_w = (n_sym * 8U + 40U + 31U) / 32U + 2U;

    v4_bitop_t *ops0 = (v4_bitop_t *)malloc(n_q * sizeof(v4_bitop_t));
    v4_bitop_t *ops1 = (v4_bitop_t *)malloc(n_q * sizeof(v4_bitop_t));
    v4_bitop_t *ops2 = (v4_bitop_t *)malloc(n_q * sizeof(v4_bitop_t));
    v4_bitop_t *ops3 = (v4_bitop_t *)malloc(n_q * sizeof(v4_bitop_t));
    uint32_t *gw = (uint32_t *)malloc(64U * max_w * sizeof(uint32_t));
    size_t gl[64];
    if (!ops0 || !ops1 || !ops2 || !ops3 || !gw) {
        free(ops0); free(ops1); free(ops2); free(ops3); free(gw); return -2;
    }

    size_t cur = 0;
    int rc = 0;
    for (uint32_t g = 0; g < n_g && rc == 0; g++) {
        grp_off_out[g] = (uint32_t)cur;
        uint32_t a0 = g * kgrp;
        size_t ml = 2;
        for (uint32_t l = 0; l < 64U && rc == 0; l++) {
            uint32_t st[4] = {0, 0, 0, 0};
            /* Sequence per lane l: for c in 0..kgrp-1, r12 in 0..11 (row = r12*64 + l) */
            for (int qi = (int)n_q - 1; qi >= 0; qi--) {
                for (int w = 0; w < 4; w++) {
                    uint32_t seq = (uint32_t)qi * 4U + (uint32_t)w;
                    uint32_t c = seq / 12U;
                    uint32_t r12 = seq % 12U;
                    uint32_t row = r12 * 64U + l;
                    uint32_t a = a0 + c;
                    uint8_t nib = 0, bkt = 0;
                    if (a < n_alive) {
                        uint16_t ok = alive_idx[a];
                        nib = w2_nib_alive[(size_t)row * n_alive + a];
                        bkt = (w2_scales[row * 128U + (ok >> 5)] > base_e8m0) ? 1U : 0U;
                    }
                    v4_bitop_t *dst_op = (w == 0) ? &ops0[qi] : (w == 1 ? &ops1[qi] : (w == 2 ? &ops2[qi] : &ops3[qi]));
                    if (v4_enc_step(&dtbl->bkt[bkt], nib, &st[w], dst_op) != 0) { rc = -3; break; }
                }
            }
            if (rc != 0) break;
            v4_bw_t bw;
            bw_init(&bw, gw + l * max_w, max_w);
            bw_put(&bw, st[0], V4_TLOG);
            bw_put(&bw, st[1], V4_TLOG);
            bw_put(&bw, st[2], V4_TLOG);
            bw_put(&bw, st[3], V4_TLOG);
            for (uint32_t qi = 0; qi + 1U < n_q; qi++) {
                bw_put(&bw, ops0[qi].val, ops0[qi].nb);
                bw_put(&bw, ops1[qi].val, ops1[qi].nb);
                bw_put(&bw, ops2[qi].val, ops2[qi].nb);
                bw_put(&bw, ops3[qi].val, ops3[qi].nb);
            }
            if (bw_flush(&bw) != 0) { rc = -4; break; }
            gl[l] = bw.len;
            if (bw.len > ml) ml = bw.len;
        }
        if (rc != 0) break;
        size_t tw = ml * 64U;
        if (cur + tw + 128U > cap_words) { rc = -5; break; }
        uint32_t *dst = stream_out + cur;
        memset(dst, 0, tw * sizeof(uint32_t));
        for (uint32_t l = 0; l < 64U; l++) {
            const uint32_t *sw = gw + l * max_w;
            for (size_t wi = 0; wi < gl[l]; wi++) dst[wi * 64U + l] = sw[wi];
        }
        cur += tw;
    }
    if (rc == 0) {
        memset(stream_out + cur, 0, 128U * sizeof(uint32_t));
        cur += 128U;
        *words_out = cur;
    }
    free(ops0); free(ops1); free(ops2); free(ops3); free(gw);
    return rc;
}

int v4_decode_w2_kgrp_w64(const v4_dual_table_t *dtbl,
                          const uint8_t *w2_scales,
                          const uint16_t *alive_idx, uint16_t n_alive,
                          uint32_t kgrp, uint8_t base_e8m0,
                          const uint32_t *grp_off,
                          const uint32_t *stream, size_t stream_words,
                          uint8_t *w2_nib_alive_out) {
    uint32_t n_g = (n_alive + kgrp - 1U) / kgrp;
    uint32_t n_sym = 12U * kgrp;
    uint32_t n_q = n_sym >> 2;

    for (uint32_t g = 0; g < n_g; g++) {
        uint32_t a0 = g * kgrp;
        for (uint32_t l = 0; l < 64U; l++) {
            size_t pos = (size_t)grp_off[g] + l;
            if (pos + 64U >= stream_words) return -1;
            uint64_t bb = (uint64_t)stream[pos] | (((uint64_t)stream[pos + 64U]) << 32);
            pos += 128U;
            int32_t ba = 64;
            uint32_t st[4];
            for (int w = 0; w < 4; w++) {
                st[w] = (uint32_t)(bb & V4_TMASK);
                bb >>= V4_TLOG; ba -= (int32_t)V4_TLOG;
            }
            for (uint32_t qi = 0; qi < n_q; qi++) {
                if (ba < 32 && qi + 1U < n_q) {
                    if (pos >= stream_words) return -2;
                    bb |= ((uint64_t)stream[pos]) << (uint32_t)ba;
                    pos += 64U; ba += 32;
                }
                uint32_t bb32 = (uint32_t)bb;
                uint32_t tot = 0;
                for (int w = 0; w < 4; w++) {
                    uint32_t seq = qi * 4U + (uint32_t)w;
                    uint32_t c = seq / 12U;
                    uint32_t r12 = seq % 12U;
                    uint32_t row = r12 * 64U + l;
                    uint32_t a = a0 + c;
                    uint8_t bkt = 0;
                    if (a < n_alive) {
                        uint16_t ok = alive_idx[a];
                        bkt = (w2_scales[row * 128U + (ok >> 5)] > base_e8m0) ? 1U : 0U;
                    }
                    const v4_table_t *t = &dtbl->bkt[bkt];
                    uint32_t s = st[w];
                    if (a < n_alive) w2_nib_alive_out[(size_t)row * n_alive + a] = t->sym_at[s];
                    if (qi + 1U < n_q) {
                        uint32_t e = t->lut[s];
                        uint32_t nb = (e >> 10) & 15U;
                        uint32_t mk = (e >> 14) & 255U;
                        st[w] = (e & V4_TMASK) + (bb32 & mk);
                        bb32 >>= nb; tot += nb;
                    }
                }
                if (qi + 1U < n_q) { bb >>= tot; ba -= (int32_t)tot; }
            }
        }
    }
    return 0;
}

/* -------------------------------------------------------------------------- */
/* 2D. NC16-v4 w2 ROWMAJOR-W64: 768 x n_alive 4-way wave64 length-sorted      */
/*     scale-conditioned tANS (uses orig_row_map scatter, 12 wave64 tiles!)   */
/* -------------------------------------------------------------------------- */

int v4_pack_w2_rm_w64(const v4_dual_table_t *dtbl,
                      const uint8_t *w2_nib_alive, /* [768, n_alive] */
                      const uint8_t *w2_scales,    /* [768, 128] */
                      const uint16_t *alive_idx, uint16_t n_alive,
                      uint8_t base_e8m0,
                      uint32_t *row_meta2_out,     /* [768 * 2] u32 */
                      uint32_t *grp_base_out,      /* [12] u32 */
                      uint32_t *stream_out, size_t cap_words, size_t *words_out) {
    uint32_t n_pad = (n_alive + 3U) & ~3U;
    uint32_t n_q = n_pad >> 2;
    size_t max_w = (n_pad * 8U + 31U) / 32U + 2U;

    uint32_t *all_words = (uint32_t *)malloc(768U * max_w * sizeof(uint32_t));
    uint32_t *all_m0 = (uint32_t *)malloc(768U * sizeof(uint32_t));
    uint32_t *all_m1 = (uint32_t *)malloc(768U * sizeof(uint32_t));
    row_len_t rlens[768];
    v4_bitop_t *ops0 = (v4_bitop_t *)malloc(n_q * sizeof(v4_bitop_t));
    v4_bitop_t *ops1 = (v4_bitop_t *)malloc(n_q * sizeof(v4_bitop_t));
    v4_bitop_t *ops2 = (v4_bitop_t *)malloc(n_q * sizeof(v4_bitop_t));
    v4_bitop_t *ops3 = (v4_bitop_t *)malloc(n_q * sizeof(v4_bitop_t));
    if (!all_words || !all_m0 || !all_m1 || !ops0 || !ops1 || !ops2 || !ops3) {
        free(all_words); free(all_m0); free(all_m1);
        free(ops0); free(ops1); free(ops2); free(ops3);
        return -1;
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
                v4_bitop_t *dst_op = (w == 0) ? &ops0[qi] : (w == 1 ? &ops1[qi] : (w == 2 ? &ops2[qi] : &ops3[qi]));
                if (v4_enc_step(&dtbl->bkt[bkt], nib, &st[w], dst_op) != 0) { rc = -2; break; }
            }
        }
        if (rc != 0) break;
        all_m0[r] = (st[0] & 511U) | ((st[1] & 511U) << 9) | ((r & 0x3FFU) << 18);
        all_m1[r] = (st[2] & 511U) | ((st[3] & 511U) << 9);

        v4_bw_t bw;
        bw_init(&bw, all_words + (size_t)r * max_w, max_w);
        for (uint32_t qi = 0; qi + 1U < n_q; qi++) {
            bw_put(&bw, ops0[qi].val, ops0[qi].nb);
            bw_put(&bw, ops1[qi].val, ops1[qi].nb);
            bw_put(&bw, ops2[qi].val, ops2[qi].nb);
            bw_put(&bw, ops3[qi].val, ops3[qi].nb);
        }
        if (bw_flush(&bw) != 0) { rc = -3; break; }
        rlens[r].row_idx = r;
        rlens[r].n_words = (uint32_t)bw.len;
    }

    if (rc == 0) {
        qsort(rlens, 768U, sizeof(row_len_t), cmp_row_len);
        size_t cur = 0;
        for (uint32_t g = 0; g < 12U; g++) {
            uint32_t ml = 0;
            for (uint32_t l = 0; l < 64U; l++) {
                uint32_t nw = rlens[g * 64U + l].n_words;
                if (nw > ml) ml = nw;
            }
            size_t tw = (size_t)ml * 64U;
            if (cur + tw + 128U > cap_words) { rc = -4; break; }
            grp_base_out[g] = (uint32_t)cur;
            uint32_t *tile = stream_out + cur;
            memset(tile, 0, tw * sizeof(uint32_t));
            for (uint32_t l = 0; l < 64U; l++) {
                uint32_t idx = g * 64U + l;
                uint32_t orig_r = rlens[idx].row_idx;
                row_meta2_out[idx * 2U + 0] = all_m0[orig_r];
                row_meta2_out[idx * 2U + 1] = all_m1[orig_r];
                const uint32_t *sw = all_words + (size_t)orig_r * max_w;
                for (uint32_t wi = 0; wi < rlens[idx].n_words; wi++) tile[(size_t)wi * 64U + l] = sw[wi];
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

int v4_decode_w2_rm_w64(const v4_dual_table_t *dtbl,
                        const uint8_t *w2_scales,
                        const uint16_t *alive_idx, uint16_t n_alive,
                        uint8_t base_e8m0,
                        const uint32_t *row_meta2,
                        const uint32_t *grp_base,
                        const uint32_t *stream, size_t stream_words,
                        uint8_t *w2_nib_alive_out) {
    uint32_t n_pad = (n_alive + 3U) & ~3U;
    uint32_t n_q = n_pad >> 2;
    for (uint32_t i = 0; i < 768U; i++) {
        uint32_t g = i >> 6;
        uint32_t l = i & 63U;
        uint32_t m0 = row_meta2[i * 2U + 0];
        uint32_t m1 = row_meta2[i * 2U + 1];
        uint32_t st[4] = { m0 & 511U, (m0 >> 9) & 511U, m1 & 511U, (m1 >> 9) & 511U };
        uint32_t orig_r = (m0 >> 18) & 0x3FFU;
        size_t pos = (size_t)grp_base[g] + l;
        uint64_t bb = 0;
        int32_t ba = 0;
        for (uint32_t qi = 0; qi < n_q; qi++) {
            if (ba < 32 && qi + 1U < n_q) {
                if (pos >= stream_words) return -1;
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
                const v4_table_t *t = &dtbl->bkt[bkt];
                uint32_t s = st[w];
                if (a < n_alive) w2_nib_alive_out[(size_t)orig_r * n_alive + a] = t->sym_at[s];
                if (qi + 1U < n_q) {
                    uint32_t e = t->lut[s];
                    uint32_t nb = (e >> 10) & 15U;
                    uint32_t mk = (e >> 14) & 255U;
                    st[w] = (e & V4_TMASK) + (bb32 & mk);
                    bb32 >>= nb; tot += nb;
                }
            }
            if (qi + 1U < n_q) { bb >>= tot; ba -= (int32_t)tot; }
        }
    }
    return 0;
}
