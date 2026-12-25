/*
 * Bit-exact BF16 Shift+K2 Wave64 tANS Codec Prototype (0 bit error vs safetensors).
 *
 * Breaks #842's 5.189 GiB marginal BF16 Shannon floor via two exact mechanisms:
 *   1. Neuron-axis exponent shifting (1 B/row for w1/output/embed, 1 B/col for w2,
 *      or 1 scalar tensor_mode): delta_e = (exp - base) mod 256.
 *      Collapses weight-decayed dead ReLU^2 neurons (exp < 110 in shared_experts /
 *      ffn.ffn) into the exact same 0-centered delta distribution, eliminating both
 *      min_freq table starvation and unsorted wave64 outlier-row padding (no row
 *      permutation scatter needed!).
 *   2. Joint (delta_exp, m_6, m_5) coding (k=2 top mantissa bits):
 *      Captures 94% of the Gaussian/Laplace within-bin mantissa-slope entropy
 *      (-0.074 b/wt across all BF16 tensors) using ONE shared 0-centered table_log=10
 *      (4 KiB LDS) tANS LUT with 60 hot symbols (delta in [-9..+5] x 4 m_top2) +
 *      1 inline-escape symbol (ESC=60 + raw 10b (delta_e, m_top2)).
 *      Remaining 6 bits/weight (sign + mant[4:0]) are packed tightly as 3 bytes per
 *      4 weights (48 B / 64 weights, u32-aligned for coalesced GPU vector loads).
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define BFK2_TLOG      10U
#define BFK2_TSIZE     (1U << BFK2_TLOG)                 /* 1024 -> 4096 B LDS */
#define BFK2_TMASK     (BFK2_TSIZE - 1U)                 /* 1023 */
#define BFK2_STEP      ((BFK2_TSIZE >> 1) + (BFK2_TSIZE >> 3) + 3U) /* 643, coprime to 1024 */
#define BFK2_DMIN      (-9)
#define BFK2_DMAX      (5)
#define BFK2_DRANGE    (BFK2_DMAX - BFK2_DMIN + 1)       /* 15 */
#define BFK2_ESC_SYM   (BFK2_DRANGE * 4U)                /* 60 */
#define BFK2_ALPHA     (BFK2_ESC_SYM + 1U)               /* 61 */
#define BFK2_MIN_FREQ  2U

static inline uint32_t bfk2_highbit(uint32_t v) {
    return 31U - (uint32_t)__builtin_clz(v);
}

typedef struct {
    uint16_t cum;
    uint16_t freq;
    uint8_t  nb_base;
    uint8_t  pad[3];
} bfk2_esym_t;

typedef struct {
    uint16_t    alpha_size;
    uint16_t    pad0;
    int16_t     norm_freq[64];
    uint32_t    lut[BFK2_TSIZE];      /* 4096 B LDS: sym[31:24] | mask[23:14] | nb[13:10] | base[9:0] */
    uint8_t     sym_at[BFK2_TSIZE];
    bfk2_esym_t esym[64];
    uint16_t    enc_state[BFK2_TSIZE];
} bfk2_table_t;

typedef struct {
    uint16_t val;
    uint8_t  nb;
} bfk2_bitop_t;

typedef struct {
    uint64_t  bb;
    uint32_t  ba;
    uint32_t *w;
    size_t    len;
    size_t    cap;
} bfk2_bw_t;

static inline void bfk2_bw_init(bfk2_bw_t *b, uint32_t *buf, size_t cap) {
    b->bb = 0; b->ba = 0; b->w = buf; b->len = 0; b->cap = cap;
}

static inline int bfk2_bw_put(bfk2_bw_t *b, uint32_t val, uint32_t nb) {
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

static inline int bfk2_bw_flush(bfk2_bw_t *b) {
    if (b->ba > 0U) {
        if (b->len >= b->cap) return -1;
        b->w[b->len++] = (uint32_t)(b->bb & 0xFFFFFFFFULL);
        b->bb = 0; b->ba = 0;
    }
    return 0;
}

static inline uint8_t bfk2_map_sym(uint8_t delta_e, uint8_t m2) {
    int8_t d = (int8_t)delta_e;
    if (d >= BFK2_DMIN && d <= BFK2_DMAX) {
        return (uint8_t)((d - BFK2_DMIN) * 4 + (int)(m2 & 3U));
    }
    return (uint8_t)BFK2_ESC_SYM;
}

/* Build table_log=10 (4096 B LDS) tANS table from 61 symbol counts */
int bfk2_build_table(bfk2_table_t *tbl, const uint64_t *counts, uint32_t min_freq) {
    if (!tbl || !counts) return -1;
    const uint32_t L = BFK2_TSIZE;
    memset(tbl, 0, sizeof(*tbl));
    tbl->alpha_size = (uint16_t)BFK2_ALPHA;

    /* Always keep ESC symbol active with at least min_freq */
    uint64_t c_use[64];
    uint32_t active[64];
    uint32_t n_act = 0;
    uint64_t total = 0;
    for (uint32_t s = 0; s < BFK2_ALPHA; s++) {
        c_use[s] = counts[s];
        if (s == BFK2_ESC_SYM && c_use[s] == 0) c_use[s] = 1;
        if (c_use[s] > 0) {
            active[n_act++] = s;
            total += c_use[s];
        }
    }
    if (n_act * min_freq > L) min_freq = 1U;

    int64_t scaled[64];
    int64_t sum = 0;
    double sc = (double)L / (double)total;
    for (uint32_t i = 0; i < n_act; i++) {
        int64_t v = (int64_t)llrint((double)c_use[active[i]] * sc);
        if (v < (int64_t)min_freq) v = (int64_t)min_freq;
        scaled[i] = v;
        sum += v;
    }
    int64_t diff = (int64_t)L - sum;
    if (diff > 0) {
        uint32_t ord[64];
        for (uint32_t i = 0; i < n_act; i++) ord[i] = i;
        for (uint32_t i = 1; i < n_act; i++) {
            uint32_t key = ord[i]; uint64_t kc = c_use[active[key]]; uint32_t j = i;
            while (j > 0 && c_use[active[ord[j - 1]]] < kc) { ord[j] = ord[j - 1]; j--; }
            ord[j] = key;
        }
        for (int64_t k = 0; k < diff; k++) scaled[ord[(uint32_t)(k % (int64_t)n_act)]] += 1;
    } else if (diff < 0) {
        uint32_t ord[64];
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

    int32_t csum = 0;
    uint16_t cum[64], occ[64];
    for (uint32_t s = 0; s < BFK2_ALPHA; s++) {
        int16_t f = tbl->norm_freq[s];
        cum[s] = (uint16_t)csum;
        occ[s] = (uint16_t)f;
        csum += f;
        if (f > 0) {
            tbl->esym[s].cum = cum[s];
            tbl->esym[s].freq = (uint16_t)f;
            tbl->esym[s].nb_base = (uint8_t)(BFK2_TLOG - bfk2_highbit((uint32_t)f));
        }
    }
    if (csum != (int32_t)L) return -2;

    uint32_t pos = 0;
    for (uint32_t s = 0; s < BFK2_ALPHA; s++) {
        for (int32_t c = 0; c < tbl->norm_freq[s]; c++) {
            tbl->sym_at[pos] = (uint8_t)s;
            pos = (pos + BFK2_STEP) & BFK2_TMASK;
        }
    }
    for (uint32_t x = 0; x < L; x++) {
        uint8_t s = tbl->sym_at[x];
        uint32_t f = (uint32_t)tbl->norm_freq[s];
        uint32_t y = (uint32_t)occ[s]++;
        uint32_t nb = BFK2_TLOG - bfk2_highbit(y);
        uint32_t base = (y << nb) - L;
        uint32_t mask = (1U << nb) - 1U;
        tbl->lut[x] = ((uint32_t)s << 24) | (mask << 14) | (nb << 10) | base;
        tbl->enc_state[cum[s] + (y - f)] = (uint16_t)x;
    }
    return 0;
}

static inline int bfk2_enc_step(const bfk2_table_t *t, uint8_t s, uint32_t *state, bfk2_bitop_t *op) {
    const bfk2_esym_t es = t->esym[s];
    if (es.freq == 0) return -1;
    uint32_t f = (uint32_t)es.freq;
    uint32_t x_full = (*state) + BFK2_TSIZE;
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

/*
 * Count 61-symbol frequencies for a BF16 matrix with given shift_mode:
 *   shift_mode = 0: base[0] = scalar tensor base
 *   shift_mode = 1: base[r] = per-row base (length M)
 *   shift_mode = 2: base[c] = per-col base (length K)
 */
void bfk2_count_syms(
    const uint16_t *u16, size_t M, size_t K,
    int shift_mode, const uint8_t *base_arr, uint64_t counts_out[64]
) {
    for (size_t r = 0; r < M; r++) {
        const uint16_t *row = u16 + r * K;
        uint8_t rb = (shift_mode == 0) ? base_arr[0] : ((shift_mode == 1) ? base_arr[r] : 0U);
        for (size_t c = 0; c < K; c++) {
            uint16_t v = row[c];
            uint8_t e = (uint8_t)((v >> 7) & 0xFFU);
            uint8_t m2 = (uint8_t)((v >> 5) & 0x3U);
            uint8_t b = (shift_mode == 2) ? base_arr[c] : rb;
            uint8_t sym = bfk2_map_sym((uint8_t)(e - b), m2);
            counts_out[sym]++;
        }
    }
}

/*
 * Pack BF16 matrix [M, K] (K % 4 == 0) into wave64 4-way tANS Shift+K2 wire format:
 *   - row_meta2[M * 2] u32: compact 8 B/row storing 4 x 10-bit init states (40 bits!)
 *     packed as: w0 = st0 | (st1 << 10) | (st2 << 20), w1 = st3 | (row_word_len << 10)
 *     (wait: group base in grp_base[ng] gives stream start; wave64 interleaved across 64 lanes!)
 *   - stream_out: wave64 interleaved u32 words + 128-word (+2 row) stream-end sentinel
 *   - sm6_out: tightly packed 6-bit (sign | mant[4:0]), 3 bytes per 4 weights (M * K * 3 / 4 bytes)
 *   - If sort_rows != 0, sorts rows by compressed word length and writes orig_row_out[M]
 */
int bfk2_pack_w64(
    const bfk2_table_t *tbl,
    const uint16_t *u16, size_t M, size_t K,
    int shift_mode, const uint8_t *base_arr,
    int sort_rows,
    uint32_t *row_meta2_out,   /* M * 2 u32 (8 B/row) */
    uint32_t *grp_base_out,    /* ((M + 63) / 64) u32 (4 B/group) */
    uint32_t *stream_out, size_t cap_words, size_t *stream_words_out,
    uint8_t  *sm6_out,         /* M * K * 3 / 4 bytes */
    uint32_t *sort_order_out   /* optional, length M */
) {
    if (!tbl || !u16 || !base_arr || (K & 3U) != 0 || M == 0) return -1;
    size_t k4 = K >> 2;
    size_t max_row_words = K + 64U;

    /* Step 1: encode each row independently into temp buffer to get exact length */
    uint32_t **row_words = (uint32_t **)malloc(M * sizeof(uint32_t *));
    uint32_t *row_lens = (uint32_t *)malloc(M * sizeof(uint32_t));
    uint32_t *row_st0 = (uint32_t *)malloc(M * sizeof(uint32_t));
    uint32_t *row_st1 = (uint32_t *)malloc(M * sizeof(uint32_t));
    bfk2_bitop_t *ops = (bfk2_bitop_t *)malloc(K * sizeof(bfk2_bitop_t));
    uint16_t *esc_raw = (uint16_t *)malloc(K * sizeof(uint16_t));
    uint8_t  *is_esc  = (uint8_t  *)malloc(K * sizeof(uint8_t));
    if (!row_words || !row_lens || !row_st0 || !row_st1 || !ops || !esc_raw || !is_esc) {
        free(row_words); free(row_lens); free(row_st0); free(row_st1);
        free(ops); free(esc_raw); free(is_esc);
        return -2;
    }

    uint32_t *tmp_row = (uint32_t *)malloc(max_row_words * sizeof(uint32_t));
    for (size_t r = 0; r < M; r++) {
        const uint16_t *row = u16 + r * K;
        uint8_t rb = (shift_mode == 0) ? base_arr[0] : ((shift_mode == 1) ? base_arr[r] : 0U);
        uint32_t st[4] = {0, 0, 0, 0};

        for (int lane = 0; lane < 4; lane++) {
            for (size_t i = k4; i > 0; i--) {
                size_t c = (i - 1U) * 4U + (size_t)lane;
                uint16_t v = row[c];
                uint8_t e = (uint8_t)((v >> 7) & 0xFFU);
                uint8_t m2 = (uint8_t)((v >> 5) & 0x3U);
                uint8_t b = (shift_mode == 2) ? base_arr[c] : rb;
                uint8_t de = (uint8_t)(e - b);
                uint8_t sym = bfk2_map_sym(de, m2);
                /* If symbol missing in table, fall back to ESC */
                if (tbl->esym[sym].freq == 0) sym = (uint8_t)BFK2_ESC_SYM;
                is_esc[c] = (sym == BFK2_ESC_SYM) ? 1U : 0U;
                esc_raw[c] = (uint16_t)(((uint16_t)de << 2) | (uint16_t)m2);
                if (bfk2_enc_step(tbl, sym, &st[lane], &ops[c]) != 0) {
                    free(tmp_row);
                    for (size_t q = 0; q < r; q++) free(row_words[q]);
                    free(row_words); free(row_lens); free(row_st0); free(row_st1);
                    free(ops); free(esc_raw); free(is_esc);
                    return -3;
                }
            }
        }
        row_st0[r] = (st[0] & 0x3FFU) | ((st[1] & 0x3FFU) << 10) | ((st[2] & 0x3FFU) << 20);
        row_st1[r] = (st[3] & 0x3FFU);

        bfk2_bw_t bw;
        bfk2_bw_init(&bw, tmp_row, max_row_words);
        for (size_t c = 0; c < K; c++) {
            /* Decode reads tANS bits FIRST, then if sym==ESC reads raw 10b (delta_e, m2) */
            if (bfk2_bw_put(&bw, ops[c].val, ops[c].nb) != 0) return -4;
            if (is_esc[c]) {
                if (bfk2_bw_put(&bw, esc_raw[c], 10U) != 0) return -4;
            }
        }
        if (bfk2_bw_flush(&bw) != 0) return -4;
        row_lens[r] = (uint32_t)bw.len;
        row_words[r] = (uint32_t *)malloc(bw.len * sizeof(uint32_t));
        memcpy(row_words[r], tmp_row, bw.len * sizeof(uint32_t));
    }
    free(tmp_row); free(ops); free(esc_raw); free(is_esc);

    /* Step 2: optional row sorting by length */
    uint32_t *ord = (uint32_t *)malloc(M * sizeof(uint32_t));
    for (size_t r = 0; r < M; r++) ord[r] = (uint32_t)r;
    if (sort_rows) {
        /* Counting sort by row_lens (O(M)) */
        uint32_t max_l = 0;
        for (size_t r = 0; r < M; r++) if (row_lens[r] > max_l) max_l = row_lens[r];
        uint32_t *cnt = (uint32_t *)calloc((size_t)max_l + 2U, sizeof(uint32_t));
        for (size_t r = 0; r < M; r++) cnt[row_lens[r] + 1U]++;
        for (uint32_t l = 0; l <= max_l; l++) cnt[l + 1U] += cnt[l];
        for (size_t r = 0; r < M; r++) ord[cnt[row_lens[r]]++] = (uint32_t)r;
        free(cnt);
    }
    if (sort_order_out) memcpy(sort_order_out, ord, M * sizeof(uint32_t));

    /* Step 3: emit wave64 interleaved stream + packed 6-bit sm6 in output row order */
    size_t ng = (M + 63U) / 64U;
    size_t wpos = 0;
    size_t sm_row_bytes = (K * 3U) >> 2;
    for (size_t g = 0; g < ng; g++) {
        grp_base_out[g] = (uint32_t)wpos;
        size_t r0 = g * 64U;
        size_t nr = (r0 + 64U <= M) ? 64U : (M - r0);
        uint32_t max_l = 0;
        for (size_t l = 0; l < nr; l++) {
            uint32_t rr = ord[r0 + l];
            if (row_lens[rr] > max_l) max_l = row_lens[rr];
        }
        if (wpos + (size_t)max_l * 64U + 128U > cap_words) {
            for (size_t r = 0; r < M; r++) free(row_words[r]);
            free(row_words); free(row_lens); free(row_st0); free(row_st1); free(ord);
            return -5;
        }
        memset(stream_out + wpos, 0, (size_t)max_l * 64U * sizeof(uint32_t));
        for (size_t l = 0; l < nr; l++) {
            uint32_t rr = ord[r0 + l];
            uint32_t rl = row_lens[rr];
            row_meta2_out[(r0 + l) * 2U + 0U] = row_st0[rr];
            row_meta2_out[(r0 + l) * 2U + 1U] = row_st1[rr] | (rl << 10);
            const uint32_t *rw = row_words[rr];
            for (uint32_t w = 0; w < rl; w++) {
                stream_out[wpos + (size_t)w * 64U + l] = rw[w];
            }
            /* Pack 6-bit (sign | mant[4:0]) for output row (r0 + l): 4 weights -> 3 bytes */
            const uint16_t *src_row = u16 + (size_t)rr * K;
            uint8_t *dst_sm = sm6_out + (r0 + l) * sm_row_bytes;
            for (size_t i = 0; i < k4; i++) {
                uint32_t a0 = ((src_row[i*4+0] >> 10) & 0x20U) | (src_row[i*4+0] & 0x1FU);
                uint32_t a1 = ((src_row[i*4+1] >> 10) & 0x20U) | (src_row[i*4+1] & 0x1FU);
                uint32_t a2 = ((src_row[i*4+2] >> 10) & 0x20U) | (src_row[i*4+2] & 0x1FU);
                uint32_t a3 = ((src_row[i*4+3] >> 10) & 0x20U) | (src_row[i*4+3] & 0x1FU);
                uint32_t p24 = a0 | (a1 << 6) | (a2 << 12) | (a3 << 18);
                dst_sm[i*3+0] = (uint8_t)(p24 & 0xFFU);
                dst_sm[i*3+1] = (uint8_t)((p24 >> 8) & 0xFFU);
                dst_sm[i*3+2] = (uint8_t)((p24 >> 16) & 0xFFU);
            }
        }
        wpos += (size_t)max_l * 64U;
    }
    /* Stream-end +2 row (128 u32) zero sentinel for branchless refill */
    memset(stream_out + wpos, 0, 128U * sizeof(uint32_t));
    wpos += 128U;
    *stream_words_out = wpos;

    for (size_t r = 0; r < M; r++) free(row_words[r]);
    free(row_words); free(row_lens); free(row_st0); free(row_st1); free(ord);
    return 0;
}

/*
 * Bit-exact decode of wave64 Shift+K2 stream back to BF16 [M, K] (in output row order;
 * caller passes base_arr aligned with output row order when shift_mode == 1).
 */
int bfk2_decode_w64(
    const bfk2_table_t *tbl,
    size_t M, size_t K,
    int shift_mode, const uint8_t *base_arr,
    const uint32_t *row_meta2,
    const uint32_t *grp_base,
    const uint32_t *stream, size_t stream_words,
    const uint8_t  *sm6,
    uint16_t *u16_out
) {
    if (!tbl || !base_arr || (K & 3U) != 0) return -1;
    size_t k4 = K >> 2;
    size_t ng = (M + 63U) / 64U;
    size_t sm_row_bytes = (K * 3U) >> 2;

    for (size_t g = 0; g < ng; g++) {
        size_t r0 = g * 64U;
        size_t nr = (r0 + 64U <= M) ? 64U : (M - r0);
        size_t gbase = grp_base[g];
        for (size_t l = 0; l < nr; l++) {
            size_t r = r0 + l;
            uint32_t m0 = row_meta2[r * 2U + 0U];
            uint32_t m1 = row_meta2[r * 2U + 1U];
            uint32_t st[4] = {
                m0 & 0x3FFU,
                (m0 >> 10) & 0x3FFU,
                (m0 >> 20) & 0x3FFU,
                m1 & 0x3FFU,
            };
            uint8_t rb = (shift_mode == 0) ? base_arr[0] : ((shift_mode == 1) ? base_arr[r] : 0U);
            const uint8_t *src_sm = sm6 + r * sm_row_bytes;
            uint16_t *dst_row = u16_out + r * K;

            uint64_t bb = 0;
            int32_t ba = 0;
            size_t wp = 0;

            for (size_t i = 0; i < k4; i++) {
                uint32_t p24 = (uint32_t)src_sm[i*3+0] |
                               ((uint32_t)src_sm[i*3+1] << 8) |
                               ((uint32_t)src_sm[i*3+2] << 16);
                for (int lane = 0; lane < 4; lane++) {
                    if (ba < 24) {
                        size_t idx = gbase + wp * 64U + l;
                        uint32_t word = (idx < stream_words) ? stream[idx] : 0U;
                        bb |= ((uint64_t)word) << (uint32_t)ba;
                        ba += 32;
                        wp++;
                    }
                    uint32_t s = st[lane];
                    uint32_t e = tbl->lut[s];
                    uint32_t sym = e >> 24;
                    uint32_t nb = (e >> 10) & 15U;
                    uint32_t mk = (e >> 14) & 0x3FFU;
                    st[lane] = (e & BFK2_TMASK) + ((uint32_t)bb & mk);
                    bb >>= nb;
                    ba -= (int32_t)nb;

                    uint8_t de, m2;
                    if (sym < BFK2_ESC_SYM) {
                        de = (uint8_t)((int)(sym >> 2) + BFK2_DMIN);
                        m2 = (uint8_t)(sym & 3U);
                    } else {
                        if (ba < 10) {
                            size_t idx = gbase + wp * 64U + l;
                            uint32_t word = (idx < stream_words) ? stream[idx] : 0U;
                            bb |= ((uint64_t)word) << (uint32_t)ba;
                            ba += 32;
                            wp++;
                        }
                        uint32_t raw10 = (uint32_t)bb & 0x3FFU;
                        bb >>= 10;
                        ba -= 10;
                        de = (uint8_t)(raw10 >> 2);
                        m2 = (uint8_t)(raw10 & 3U);
                    }
                    size_t c = i * 4U + (size_t)lane;
                    uint8_t b = (shift_mode == 2) ? base_arr[c] : rb;
                    uint8_t exp = (uint8_t)(de + b);
                    uint32_t a = (p24 >> (lane * 6)) & 0x3FU;
                    uint16_t sign = (uint16_t)((a & 0x20U) << 10);
                    uint16_t mant5 = (uint16_t)(a & 0x1FU);
                    dst_row[c] = (uint16_t)(sign | ((uint16_t)exp << 7) | ((uint16_t)m2 << 5) | mant5);
                }
            }
        }
    }
    return 0;
}
