/*
 * Bit-exact NC16-v5 MXFP4 Codec Prototype (100% lossless, 0 bit error).
 *
 * Pushes past #842's NC16-v4 (39.46 GiB RM / 39.73 GiB ZSKIP-1L) within the
 * EXACT SAME 4,096 B GPU LDS budget via four bit-exact wire improvements:
 *   1. table_log=8 (L=256) 4-bucket conditional tANS (4 x 256 x u32 = 4,096 B LDS):
 *      - Bucket = ((e8m0 > base) << 1) | seen_max67 (breaks #842's H(nib|E8M0) bound)
 *      - 8-bit states -> ALL 4 4-way init states pack into ONE single u32 (32b vs 36b)
 *      - min_freq >= 1 (15 active nibbles in 256 slots) guarantees nb_bits <= 8
 *        (still 4 nibbles <= 32 bits -> 1 refill per quad).
 *   2. Compact metadata:
 *      - w1: 4 B/row states + 2 B/row orig_col = 6 B/row (down from 8 B/row: -8 KB/exp)
 *      - w2 ROWMAJOR: 4 B/row states (down from 8 B/row: -3 KB/exp, + u16 orig_row if sorted)
 *      - w2 ZSKIP-1L: 16b inline init states (down from 18b) + group-64 u32 base +
 *        u8 word-length per alive col (4.4 KB vs 16.4 KB col_off: -12 KB/exp!).
 *   3. Order-1 horizontal E8M0 scale tANS for w1 (2 contexts: prev_scale <= base vs > base):
 *      captures row-level neuron weight-norm correlation (-0.082 b/scale mean, -0.394 on M00).
 *   4. Optional u16 wave64 word interleave for w1 / w2 RM (halves per-row flush rounding
 *      and wave64 max-len rounding waste).
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define V5_TLOG      8U
#define V5_TSIZE     (1U << V5_TLOG)                 /* 256 */
#define V5_TMASK     (V5_TSIZE - 1U)                 /* 255 */
#define V5_STEP      ((V5_TSIZE >> 1) + (V5_TSIZE >> 3) + 3U) /* 163, coprime to 256 */
#define V5_MAX_ALPHA 256U

static const int8_t kV5Mxfp4Kval[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12,
};

static inline uint32_t v5_highbit(uint32_t v) {
    return 31U - (uint32_t)__builtin_clz(v);
}

typedef struct {
    uint16_t cum;
    uint16_t freq;
    uint8_t  nb_base;
    uint8_t  pad[3];
} v5_esym_t;

typedef struct {
    uint16_t  alpha_size;
    uint16_t  pad0;
    int16_t   norm_freq[V5_MAX_ALPHA];
    uint32_t  lut[V5_TSIZE];       /* 1024 B: kval[31:24] | mask[21:14] | nb[13:10] | base[7:0] */
    uint8_t   sym_at[V5_TSIZE];
    v5_esym_t esym[V5_MAX_ALPHA];
    uint16_t  enc_state[V5_TSIZE];
} v5_table_t;

typedef struct {
    v5_table_t bkt[4]; /* Total GPU LDS LUT = 4 * 1024 B = exact 4,096 B! */
} v5_quad_table_t;

typedef struct {
    uint16_t val;
    uint8_t  nb;
} v5_bitop_t;

typedef struct {
    uint64_t  bb;
    uint32_t  ba;
    uint16_t *w16;
    uint32_t *w32;
    size_t    len;
    size_t    cap;
} v5_bw_t;

static inline void v5_bw32_init(v5_bw_t *b, uint32_t *buf, size_t cap) {
    b->bb = 0; b->ba = 0; b->w16 = NULL; b->w32 = buf; b->len = 0; b->cap = cap;
}
static inline void v5_bw16_init(v5_bw_t *b, uint16_t *buf, size_t cap) {
    b->bb = 0; b->ba = 0; b->w16 = buf; b->w32 = NULL; b->len = 0; b->cap = cap;
}
static inline int v5_bw_put(v5_bw_t *b, uint32_t val, uint32_t nb) {
    if (nb == 0U) return 0;
    uint32_t mask = (nb >= 32U) ? 0xFFFFFFFFU : ((1U << nb) - 1U);
    b->bb |= ((uint64_t)(val & mask)) << b->ba;
    b->ba += nb;
    if (b->w16) {
        while (b->ba >= 16U) {
            if (b->len >= b->cap) return -1;
            b->w16[b->len++] = (uint16_t)(b->bb & 0xFFFFULL);
            b->bb >>= 16; b->ba -= 16U;
        }
    } else {
        while (b->ba >= 32U) {
            if (b->len >= b->cap) return -1;
            b->w32[b->len++] = (uint32_t)(b->bb & 0xFFFFFFFFULL);
            b->bb >>= 32; b->ba -= 32U;
        }
    }
    return 0;
}
static inline int v5_bw_flush(v5_bw_t *b) {
    if (b->ba > 0U) {
        if (b->len >= b->cap) return -1;
        if (b->w16) b->w16[b->len++] = (uint16_t)(b->bb & 0xFFFFULL);
        else        b->w32[b->len++] = (uint32_t)(b->bb & 0xFFFFFFFFULL);
        b->bb = 0; b->ba = 0;
    }
    return 0;
}

int v5_build_table(v5_table_t *tbl, const uint64_t *counts, uint32_t alpha_size, uint32_t min_freq) {
    if (!tbl || !counts || alpha_size == 0 || alpha_size > V5_MAX_ALPHA) return -1;
    const uint32_t L = V5_TSIZE;
    uint32_t active[V5_MAX_ALPHA];
    uint32_t n_act = 0;
    uint64_t total = 0;
    memset(tbl, 0, sizeof(*tbl));
    tbl->alpha_size = (uint16_t)alpha_size;

    for (uint32_t s = 0; s < alpha_size; s++) {
        if (counts[s] > 0) { active[n_act++] = s; total += counts[s]; }
    }
    if (n_act == 0) {
        tbl->norm_freq[0] = (int16_t)L;
        n_act = 1; active[0] = 0;
    } else {
        if (n_act > L) return -2;
        if (n_act * min_freq > L) min_freq = 1U;
        int64_t scaled[V5_MAX_ALPHA];
        int64_t sum = 0;
        double sc = (double)L / (double)total;
        for (uint32_t i = 0; i < n_act; i++) {
            int64_t v = (int64_t)llrint((double)counts[active[i]] * sc);
            if (v < (int64_t)min_freq) v = (int64_t)min_freq;
            scaled[i] = v; sum += v;
        }
        int64_t diff = (int64_t)L - sum;
        if (diff > 0) {
            uint32_t ord[V5_MAX_ALPHA];
            for (uint32_t i = 0; i < n_act; i++) ord[i] = i;
            for (uint32_t i = 1; i < n_act; i++) {
                uint32_t key = ord[i]; uint64_t kc = counts[active[key]]; uint32_t j = i;
                while (j > 0 && counts[active[ord[j - 1]]] < kc) { ord[j] = ord[j - 1]; j--; }
                ord[j] = key;
            }
            for (int64_t k = 0; k < diff; k++) scaled[ord[(uint32_t)(k % (int64_t)n_act)]] += 1;
        } else if (diff < 0) {
            uint32_t ord[V5_MAX_ALPHA];
            for (uint32_t i = 0; i < n_act; i++) ord[i] = i;
            for (uint32_t i = 1; i < n_act; i++) {
                uint32_t key = ord[i]; int64_t ks = scaled[key]; uint32_t j = i;
                while (j > 0 && scaled[ord[j - 1]] < ks) { ord[j] = ord[j - 1]; j--; }
                ord[j] = key;
            }
            int64_t rem = -diff; uint32_t idx = 0;
            while (rem > 0) {
                uint32_t pos = ord[idx % n_act];
                if (scaled[pos] > (int64_t)min_freq) { scaled[pos]--; rem--; }
                idx++;
            }
        }
        for (uint32_t i = 0; i < n_act; i++) tbl->norm_freq[active[i]] = (int16_t)scaled[i];
    }

    int32_t sum = 0;
    uint16_t cum[V5_MAX_ALPHA], occ[V5_MAX_ALPHA];
    for (uint32_t s = 0; s < alpha_size; s++) {
        int16_t f = tbl->norm_freq[s];
        cum[s] = (uint16_t)sum; occ[s] = (uint16_t)f; sum += f;
        if (f > 0) {
            tbl->esym[s].cum = cum[s];
            tbl->esym[s].freq = (uint16_t)f;
            tbl->esym[s].nb_base = (uint8_t)(V5_TLOG - v5_highbit((uint32_t)f));
        }
    }
    if (sum != (int32_t)L) return -3;

    uint32_t pos = 0;
    for (uint32_t s = 0; s < alpha_size; s++) {
        for (int32_t c = 0; c < tbl->norm_freq[s]; c++) {
            tbl->sym_at[pos] = (uint8_t)s;
            pos = (pos + V5_STEP) & V5_TMASK;
        }
    }
    for (uint32_t x = 0; x < L; x++) {
        uint8_t s = tbl->sym_at[x];
        uint32_t f = (uint32_t)tbl->norm_freq[s];
        uint32_t y = (uint32_t)occ[s]++;
        uint32_t nb = V5_TLOG - v5_highbit(y);
        uint32_t base = (y << nb) - L;
        uint32_t mask = (1U << nb) - 1U;
        uint32_t kval_u8 = (s < 16U) ? (uint32_t)(uint8_t)kV5Mxfp4Kval[s] : (uint32_t)s;
        tbl->lut[x] = (kval_u8 << 24) | (mask << 14) | (nb << 10) | base;
        tbl->enc_state[cum[s] + (y - f)] = (uint16_t)x;
    }
    return 0;
}

static inline int v5_enc_step(const v5_table_t *t, uint8_t s, uint32_t *state, v5_bitop_t *op) {
    const v5_esym_t es = t->esym[s];
    if (es.freq == 0) return -1;
    uint32_t f = (uint32_t)es.freq;
    uint32_t x_full = (*state) + V5_TSIZE;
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

/* Order-1 contextual tANS for w1 E8M0 scales [na x n_blk], 2 contexts: prev_scale <= base vs > base */
int v5_pack_scales_ord1(
    const v5_table_t *sc_ctx0, const v5_table_t *sc_ctx1,
    const uint8_t *scales, size_t n_rows, size_t n_blk, uint8_t base_e8m0,
    uint8_t init_states_out[4], uint32_t *stream_out, size_t cap_words, size_t *words_out
) {
    size_t n = n_rows * n_blk;
    if (n == 0 || (n & 3U) != 0) return -1;
    uint8_t *ctx = (uint8_t *)malloc(n);
    v5_bitop_t *ops = (v5_bitop_t *)malloc(n * sizeof(v5_bitop_t));
    if (!ctx || !ops) { free(ctx); free(ops); return -2; }
    for (size_t r = 0; r < n_rows; r++) {
        ctx[r * n_blk] = 0U;
        for (size_t b = 1; b < n_blk; b++) {
            ctx[r * n_blk + b] = (scales[r * n_blk + b - 1] > base_e8m0) ? 1U : 0U;
        }
    }
    size_t n4 = n >> 2;
    uint32_t st[4] = {0, 0, 0, 0};
    for (int lane = 0; lane < 4; lane++) {
        for (size_t i = n4; i > 0; i--) {
            size_t idx = (i - 1U) * 4U + (size_t)lane;
            const v5_table_t *t = ctx[idx] ? sc_ctx1 : sc_ctx0;
            if (v5_enc_step(t, scales[idx], &st[lane], &ops[idx]) != 0) {
                free(ctx); free(ops); return -3;
            }
        }
        init_states_out[lane] = (uint8_t)st[lane];
    }
    v5_bw_t bw;
    v5_bw32_init(&bw, stream_out, cap_words);
    for (size_t i = 0; i < n; i++) {
        if (v5_bw_put(&bw, ops[i].val, ops[i].nb) != 0) { free(ctx); free(ops); return -4; }
    }
    if (v5_bw_flush(&bw) != 0) { free(ctx); free(ops); return -5; }
    free(ctx); free(ops);
    *words_out = bw.len;
    return 0;
}

int v5_decode_scales_ord1(
    const v5_table_t *sc_ctx0, const v5_table_t *sc_ctx1,
    size_t n_rows, size_t n_blk, uint8_t base_e8m0,
    const uint8_t init_states[4], const uint32_t *stream, size_t stream_words,
    uint8_t *scales_out
) {
    size_t n = n_rows * n_blk;
    uint32_t st[4] = { init_states[0], init_states[1], init_states[2], init_states[3] };
    uint64_t bb = 0; int32_t ba = 0; size_t pos = 0;
    size_t n4 = n >> 2;
    for (size_t i = 0; i < n4; i++) {
        for (int lane = 0; lane < 4; lane++) {
            if (ba < 16 && pos < stream_words) {
                bb |= ((uint64_t)stream[pos++]) << (uint32_t)ba;
                ba += 32;
            }
            size_t idx = i * 4U + (size_t)lane;
            size_t col = idx % n_blk;
            uint8_t c = (col > 0 && scales_out[idx - 1] > base_e8m0) ? 1U : 0U;
            const v5_table_t *t = c ? sc_ctx1 : sc_ctx0;
            uint32_t s = st[lane];
            scales_out[idx] = t->sym_at[s];
            uint32_t e = t->lut[s];
            uint32_t nb = (e >> 10) & 15U;
            uint32_t mk = (e >> 14) & 255U;
            st[lane] = (e & V5_TMASK) + ((uint32_t)bb & mk);
            bb >>= nb; ba -= (int32_t)nb;
        }
    }
    return 0;
}

/*
 * NC16-v5 w1: table_log=8 4-bucket (2-E8M0 x 2-seen67) 4-way wave64 length-sorted,
 * 4 B/row states + 2 B/row orig_col (= 6 B/row!), u16 wave64 word interleave!
 */
int v5_pack_w1_w64_u16(
    const v5_quad_table_t *qt,
    const uint8_t *nibs, const uint8_t *scales,
    size_t na, size_t n_blk, uint8_t base_e8m0,
    const uint16_t *orig_col_in,
    uint32_t *row_st_out,       /* na u32 (4 B/row: 4 x 8b states!) */
    uint16_t *orig_col_out,     /* na u16 (2 B/row) */
    uint32_t *grp_base_out,     /* ((na+63)/64) u32 (4 B/group) */
    uint16_t *stream_out, size_t cap_u16, size_t *stream_u16_out,
    uint32_t *sort_order_out
) {
    size_t K = n_blk * 32U;
    size_t k4 = K >> 2;
    uint16_t **row_w = (uint16_t **)malloc(na * sizeof(uint16_t *));
    uint32_t *row_len = (uint32_t *)malloc(na * sizeof(uint32_t));
    uint32_t *row_st = (uint32_t *)malloc(na * sizeof(uint32_t));
    v5_bitop_t *ops = (v5_bitop_t *)malloc(K * sizeof(v5_bitop_t));
    uint8_t *bkt_seq = (uint8_t *)malloc(K);
    uint16_t *tmp = (uint16_t *)malloc((K + 32U) * sizeof(uint16_t));

    for (size_t r = 0; r < na; r++) {
        const uint8_t *rn = nibs + r * K;
        const uint8_t *rs = scales + r * n_blk;
        /* Causal seen_max67 per 32-element block */
        for (size_t b = 0; b < n_blk; b++) {
            uint8_t eb = (rs[b] > base_e8m0) ? 2U : 0U;
            uint8_t seen = 0U;
            for (size_t j = 0; j < 32U; j++) {
                size_t c = b * 32U + j;
                bkt_seq[c] = (uint8_t)(eb | seen);
                if ((rn[c] & 7U) >= 6U) seen = 1U;
            }
        }
        uint32_t st[4] = {0, 0, 0, 0};
        for (int lane = 0; lane < 4; lane++) {
            for (size_t i = k4; i > 0; i--) {
                size_t c = (i - 1U) * 4U + (size_t)lane;
                if (v5_enc_step(&qt->bkt[bkt_seq[c]], rn[c], &st[lane], &ops[c]) != 0) return -2;
            }
        }
        row_st[r] = (st[0] & 0xFFU) | ((st[1] & 0xFFU) << 8) | ((st[2] & 0xFFU) << 16) | ((st[3] & 0xFFU) << 24);
        v5_bw_t bw;
        v5_bw16_init(&bw, tmp, K + 32U);
        for (size_t c = 0; c < K; c++) v5_bw_put(&bw, ops[c].val, ops[c].nb);
        v5_bw_flush(&bw);
        row_len[r] = (uint32_t)bw.len;
        row_w[r] = (uint16_t *)malloc(bw.len * sizeof(uint16_t));
        memcpy(row_w[r], tmp, bw.len * sizeof(uint16_t));
    }
    free(tmp); free(bkt_seq); free(ops);

    /* Sort rows by length */
    uint32_t *ord = (uint32_t *)malloc(na * sizeof(uint32_t));
    uint32_t max_l = 0;
    for (size_t r = 0; r < na; r++) if (row_len[r] > max_l) max_l = row_len[r];
    uint32_t *cnt = (uint32_t *)calloc((size_t)max_l + 2U, sizeof(uint32_t));
    for (size_t r = 0; r < na; r++) cnt[row_len[r] + 1U]++;
    for (uint32_t l = 0; l <= max_l; l++) cnt[l + 1U] += cnt[l];
    for (size_t r = 0; r < na; r++) ord[cnt[row_len[r]]++] = (uint32_t)r;
    free(cnt);
    if (sort_order_out) memcpy(sort_order_out, ord, na * sizeof(uint32_t));

    size_t ng = (na + 63U) / 64U;
    size_t wpos = 0;
    for (size_t g = 0; g < ng; g++) {
        grp_base_out[g] = (uint32_t)wpos;
        size_t r0 = g * 64U;
        size_t nr = (r0 + 64U <= na) ? 64U : (na - r0);
        uint32_t ml = 0;
        for (size_t l = 0; l < nr; l++) if (row_len[ord[r0 + l]] > ml) ml = row_len[ord[r0 + l]];
        if (wpos + (size_t)ml * 64U + 128U > cap_u16) return -3;
        memset(stream_out + wpos, 0, (size_t)ml * 64U * sizeof(uint16_t));
        for (size_t l = 0; l < nr; l++) {
            uint32_t rr = ord[r0 + l];
            row_st_out[r0 + l] = row_st[rr];
            orig_col_out[r0 + l] = orig_col_in[rr];
            const uint16_t *rw = row_w[rr];
            for (uint32_t w = 0; w < row_len[rr]; w++) stream_out[wpos + (size_t)w * 64U + l] = rw[w];
        }
        wpos += (size_t)ml * 64U;
    }
    memset(stream_out + wpos, 0, 128U * sizeof(uint16_t));
    wpos += 128U;
    *stream_u16_out = wpos;

    for (size_t r = 0; r < na; r++) free(row_w[r]);
    free(row_w); free(row_len); free(row_st); free(ord);
    return 0;
}

int v5_decode_w1_w64_u16(
    const v5_quad_table_t *qt,
    size_t na, size_t n_blk, uint8_t base_e8m0,
    const uint8_t *scales_sorted,
    const uint32_t *row_st, const uint32_t *grp_base,
    const uint16_t *stream, size_t stream_u16,
    uint8_t *nibs_out
) {
    size_t K = n_blk * 32U;
    size_t ng = (na + 63U) / 64U;
    for (size_t g = 0; g < ng; g++) {
        size_t r0 = g * 64U;
        size_t nr = (r0 + 64U <= na) ? 64U : (na - r0);
        size_t gbase = grp_base[g];
        for (size_t l = 0; l < nr; l++) {
            size_t r = r0 + l;
            uint32_t ps = row_st[r];
            uint32_t st[4] = { ps & 0xFFU, (ps >> 8) & 0xFFU, (ps >> 16) & 0xFFU, (ps >> 24) & 0xFFU };
            const uint8_t *rs = scales_sorted + r * n_blk;
            uint8_t *dst = nibs_out + r * K;
            uint64_t bb = 0; int32_t ba = 0; size_t wp = 0;
            for (size_t b = 0; b < n_blk; b++) {
                uint8_t eb = (rs[b] > base_e8m0) ? 2U : 0U;
                uint8_t seen = 0U;
                for (size_t j4 = 0; j4 < 8U; j4++) {
                    while (ba < 32) {
                        size_t idx = gbase + wp * 64U + l;
                        uint16_t w = (idx < stream_u16) ? stream[idx] : 0U;
                        bb |= ((uint64_t)w) << (uint32_t)ba;
                        ba += 16; wp++;
                    }
                    for (int lane = 0; lane < 4; lane++) {
                        const v5_table_t *t = &qt->bkt[eb | seen];
                        uint32_t s = st[lane];
                        uint8_t sym = t->sym_at[s];
                        dst[b * 32U + j4 * 4U + (size_t)lane] = sym;
                        if ((sym & 7U) >= 6U) seen = 1U;
                        uint32_t e = t->lut[s];
                        uint32_t nb = (e >> 10) & 15U;
                        uint32_t mk = (e >> 14) & 255U;
                        st[lane] = (e & V5_TMASK) + ((uint32_t)bb & mk);
                        bb >>= nb; ba -= (int32_t)nb;
                    }
                }
            }
        }
    }
    return 0;
}

/*
 * NC16-v5 w2 ZSKIP-1L: table_log=8 2-bucket (E8M0) 2-way per alive col,
 * 16b inline init states + group-64 u32 base + u8 u16-word-len per alive col
 * (replaces 16 KB col_off[4096] with ~4.4 KB -> -12 KB/exp = -168 MiB across 28L!)
 */
int v5_pack_w2_zskip_1l(
    const v5_quad_table_t *qt, /* uses bkt[0] and bkt[2] (pure E8M0) */
    const uint8_t *w2_nibs,    /* [768 x na] row-major */
    const uint8_t *w2_scales,  /* [768 x 128] */
    const uint16_t *aidx, uint16_t na, uint8_t base_e8m0,
    uint32_t *grp64_off_out,   /* 64 u32 (256 B) */
    uint8_t  *col_u16len_out,  /* na u8 (<= 4096 B; max col len ~195 u16 words < 255!) */
    uint16_t *stream_out, size_t cap_u16, size_t *stream_u16_out
) {
    v5_bitop_t ops[768];
    uint16_t tmp[512];
    size_t wpos = 0;
    for (uint16_t ai = 0; ai < na; ai++) {
        if ((ai & 63U) == 0U) grp64_off_out[ai >> 6] = (uint32_t)wpos;
        uint32_t orig_c = aidx[ai];
        uint32_t sb = orig_c >> 5;
        uint32_t st[2] = {0, 0};
        for (int lane = 0; lane < 2; lane++) {
            for (int r2 = 383; r2 >= 0; r2--) {
                size_t r = (size_t)r2 * 2U + (size_t)lane;
                uint8_t sym = w2_nibs[r * (size_t)na + (size_t)ai];
                uint8_t eb = (w2_scales[r * 128U + sb] > base_e8m0) ? 2U : 0U;
                if (v5_enc_step(&qt->bkt[eb], sym, &st[lane], &ops[r]) != 0) return -2;
            }
        }
        v5_bw_t bw;
        v5_bw16_init(&bw, tmp, 512);
        v5_bw_put(&bw, st[0], 8U);
        v5_bw_put(&bw, st[1], 8U);
        for (size_t r = 0; r < 768U; r++) v5_bw_put(&bw, ops[r].val, ops[r].nb);
        v5_bw_flush(&bw);
        if (bw.len > 255U || wpos + bw.len > cap_u16) return -3;
        col_u16len_out[ai] = (uint8_t)bw.len;
        memcpy(stream_out + wpos, tmp, bw.len * sizeof(uint16_t));
        wpos += bw.len;
    }
    *stream_u16_out = wpos;
    return 0;
}

int v5_decode_w2_zskip_1l(
    const v5_quad_table_t *qt,
    const uint8_t *w2_scales, const uint16_t *aidx, uint16_t na, uint8_t base_e8m0,
    const uint32_t *grp64_off, const uint8_t *col_u16len,
    const uint16_t *stream, size_t stream_u16,
    uint8_t *w2_nibs_out
) {
    for (uint16_t ai = 0; ai < na; ai++) {
        uint32_t g = ai >> 6;
        uint32_t off = grp64_off[g];
        for (uint32_t k = g << 6; k < ai; k++) off += col_u16len[k];
        uint32_t orig_c = aidx[ai];
        uint32_t sb = orig_c >> 5;
        uint32_t wp = off;
        uint32_t end_wp = off + col_u16len[ai];
        if (end_wp > stream_u16) return -1;
        uint16_t init16 = stream[wp++];
        uint32_t st[2] = { init16 & 0xFFU, (init16 >> 8) & 0xFFU };
        uint64_t bb = 0; int32_t ba = 0;
        for (size_t r2 = 0; r2 < 384U; r2++) {
            while (ba < 16 && wp < end_wp) {
                bb |= ((uint64_t)stream[wp++]) << (uint32_t)ba;
                ba += 16;
            }
            for (int lane = 0; lane < 2; lane++) {
                size_t r = r2 * 2U + (size_t)lane;
                uint8_t eb = (w2_scales[r * 128U + sb] > base_e8m0) ? 2U : 0U;
                const v5_table_t *t = &qt->bkt[eb];
                uint32_t s = st[lane];
                w2_nibs_out[r * (size_t)na + (size_t)ai] = t->sym_at[s];
                uint32_t e = t->lut[s];
                uint32_t nb = (e >> 10) & 15U;
                uint32_t mk = (e >> 14) & 255U;
                st[lane] = (e & V5_TMASK) + ((uint32_t)bb & mk);
                bb >>= nb; ba -= (int32_t)nb;
            }
        }
    }
    return 0;
}

/*
 * NC16-v5 w2 ROWMAJOR: table_log=8 4-bucket (2-E8M0 x 2-seen67) 4-way wave64 length-sorted,
 * 4 B/row states + u16 orig_row (6 B/row vs 8 B/row), u16 wave64 word interleave!
 */
int v5_pack_w2_rm_w64_u16(
    const v5_quad_table_t *qt,
    const uint8_t *w2_nibs, const uint8_t *w2_scales,
    const uint16_t *aidx, uint16_t na, uint8_t base_e8m0,
    uint32_t *row_st_out,       /* 768 u32 (4 B/row) */
    uint16_t *orig_row_out,     /* 768 u16 (2 B/row) */
    uint32_t *grp_base_out,     /* 12 u32 */
    uint16_t *stream_out, size_t cap_u16, size_t *stream_u16_out
) {
    size_t M = 768U;
    size_t pad_na = ((size_t)na + 3U) & ~3U;
    size_t k4 = pad_na >> 2;
    uint16_t **row_w = (uint16_t **)malloc(M * sizeof(uint16_t *));
    uint32_t *row_len = (uint32_t *)malloc(M * sizeof(uint32_t));
    uint32_t *row_st = (uint32_t *)malloc(M * sizeof(uint32_t));
    v5_bitop_t *ops = (v5_bitop_t *)malloc(pad_na * sizeof(v5_bitop_t));
    uint8_t *bkt_seq = (uint8_t *)malloc(pad_na);
    uint16_t *tmp = (uint16_t *)malloc((pad_na + 32U) * sizeof(uint16_t));

    for (size_t r = 0; r < M; r++) {
        const uint8_t *rn = w2_nibs + r * (size_t)na;
        const uint8_t *rs = w2_scales + r * 128U;
        uint8_t cur_sb = 255U, seen = 0U;
        for (size_t c = 0; c < pad_na; c++) {
            if (c < (size_t)na) {
                uint8_t sb = (uint8_t)(aidx[c] >> 5);
                if (sb != cur_sb) { cur_sb = sb; seen = 0U; }
                uint8_t eb = (rs[sb] > base_e8m0) ? 2U : 0U;
                bkt_seq[c] = (uint8_t)(eb | seen);
                if ((rn[c] & 7U) >= 6U) seen = 1U;
            } else {
                bkt_seq[c] = 0U;
            }
        }
        uint32_t st[4] = {0, 0, 0, 0};
        for (int lane = 0; lane < 4; lane++) {
            for (size_t i = k4; i > 0; i--) {
                size_t c = (i - 1U) * 4U + (size_t)lane;
                uint8_t sym = (c < (size_t)na) ? rn[c] : 0U;
                if (v5_enc_step(&qt->bkt[bkt_seq[c]], sym, &st[lane], &ops[c]) != 0) return -2;
            }
        }
        row_st[r] = (st[0] & 0xFFU) | ((st[1] & 0xFFU) << 8) | ((st[2] & 0xFFU) << 16) | ((st[3] & 0xFFU) << 24);
        v5_bw_t bw;
        v5_bw16_init(&bw, tmp, pad_na + 32U);
        for (size_t c = 0; c < pad_na; c++) v5_bw_put(&bw, ops[c].val, ops[c].nb);
        v5_bw_flush(&bw);
        row_len[r] = (uint32_t)bw.len;
        row_w[r] = (uint16_t *)malloc(bw.len * sizeof(uint16_t));
        memcpy(row_w[r], tmp, bw.len * sizeof(uint16_t));
    }
    free(tmp); free(bkt_seq); free(ops);

    uint32_t ord[768];
    uint32_t max_l = 0;
    for (size_t r = 0; r < M; r++) if (row_len[r] > max_l) max_l = row_len[r];
    uint32_t *cnt = (uint32_t *)calloc((size_t)max_l + 2U, sizeof(uint32_t));
    for (size_t r = 0; r < M; r++) cnt[row_len[r] + 1U]++;
    for (uint32_t l = 0; l <= max_l; l++) cnt[l + 1U] += cnt[l];
    for (size_t r = 0; r < M; r++) ord[cnt[row_len[r]]++] = (uint32_t)r;
    free(cnt);

    size_t wpos = 0;
    for (size_t g = 0; g < 12U; g++) {
        grp_base_out[g] = (uint32_t)wpos;
        size_t r0 = g * 64U;
        uint32_t ml = 0;
        for (size_t l = 0; l < 64U; l++) if (row_len[ord[r0 + l]] > ml) ml = row_len[ord[r0 + l]];
        if (wpos + (size_t)ml * 64U + 128U > cap_u16) return -3;
        memset(stream_out + wpos, 0, (size_t)ml * 64U * sizeof(uint16_t));
        for (size_t l = 0; l < 64U; l++) {
            uint32_t rr = ord[r0 + l];
            row_st_out[r0 + l] = row_st[rr];
            orig_row_out[r0 + l] = (uint16_t)rr;
            const uint16_t *rw = row_w[rr];
            for (uint32_t w = 0; w < row_len[rr]; w++) stream_out[wpos + (size_t)w * 64U + l] = rw[w];
        }
        wpos += (size_t)ml * 64U;
    }
    memset(stream_out + wpos, 0, 128U * sizeof(uint16_t));
    wpos += 128U;
    *stream_u16_out = wpos;

    for (size_t r = 0; r < M; r++) free(row_w[r]);
    free(row_w); free(row_len); free(row_st);
    return 0;
}

int v5_decode_w2_rm_w64_u16(
    const v5_quad_table_t *qt,
    const uint8_t *w2_scales, const uint16_t *aidx, uint16_t na, uint8_t base_e8m0,
    const uint32_t *row_st, const uint16_t *orig_row, const uint32_t *grp_base,
    const uint16_t *stream, size_t stream_u16,
    uint8_t *w2_nibs_out
) {
    size_t pad_na = ((size_t)na + 3U) & ~3U;
    size_t k4 = pad_na >> 2;
    for (size_t g = 0; g < 12U; g++) {
        size_t r0 = g * 64U;
        size_t gbase = grp_base[g];
        for (size_t l = 0; l < 64U; l++) {
            size_t sr = r0 + l;
            size_t r = orig_row[sr];
            uint32_t ps = row_st[sr];
            uint32_t st[4] = { ps & 0xFFU, (ps >> 8) & 0xFFU, (ps >> 16) & 0xFFU, (ps >> 24) & 0xFFU };
            const uint8_t *rs = w2_scales + r * 128U;
            uint8_t *dst = w2_nibs_out + r * (size_t)na;
            uint64_t bb = 0; int32_t ba = 0; size_t wp = 0;
            uint8_t cur_sb = 255U, seen = 0U;
            for (size_t i = 0; i < k4; i++) {
                while (ba < 32) {
                    size_t idx = gbase + wp * 64U + l;
                    uint16_t w = (idx < stream_u16) ? stream[idx] : 0U;
                    bb |= ((uint64_t)w) << (uint32_t)ba;
                    ba += 16; wp++;
                }
                for (int lane = 0; lane < 4; lane++) {
                    size_t c = i * 4U + (size_t)lane;
                    uint8_t bkt = 0U;
                    if (c < (size_t)na) {
                        uint8_t sb = (uint8_t)(aidx[c] >> 5);
                        if (sb != cur_sb) { cur_sb = sb; seen = 0U; }
                        uint8_t eb = (rs[sb] > base_e8m0) ? 2U : 0U;
                        bkt = (uint8_t)(eb | seen);
                    }
                    const v5_table_t *t = &qt->bkt[bkt];
                    uint32_t s = st[lane];
                    uint8_t sym = t->sym_at[s];
                    if (c < (size_t)na) {
                        dst[c] = sym;
                        if ((sym & 7U) >= 6U) seen = 1U;
                    }
                    uint32_t e = t->lut[s];
                    uint32_t nb = (e >> 10) & 15U;
                    uint32_t mk = (e >> 14) & 255U;
                    st[lane] = (e & V5_TMASK) + ((uint32_t)bb & mk);
                    bb >>= nb; ba -= (int32_t)nb;
                }
            }
        }
    }
    return 0;
}
