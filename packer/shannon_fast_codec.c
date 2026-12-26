#include "shannon_fast_codec.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ==========================================================================
 * CRC32C (Castagnoli, reflected poly 0x82F63B78) — v6 wire integrity
 * ========================================================================== */

static uint32_t g_crc32c_tab[256];
static int g_crc32c_init = 0;

static void init_crc32c_tab(void) {
    for (uint32_t i = 0; i < 256; i++) {
        uint32_t c = i;
        for (int j = 0; j < 8; j++) {
            c = (c & 1U) ? (0x82F63B78U ^ (c >> 1)) : (c >> 1);
        }
        g_crc32c_tab[i] = c;
    }
    g_crc32c_init = 1;
}

uint32_t nc16_crc32c(const void *data, size_t len, uint32_t seed) {
    if (!g_crc32c_init) init_crc32c_tab();
    const uint8_t *p = (const uint8_t *)data;
    uint32_t c = ~seed;
    for (size_t i = 0; i < len; i++) {
        c = g_crc32c_tab[(c ^ p[i]) & 0xFFU] ^ (c >> 8);
    }
    return ~c;
}

/* ==========================================================================
 * Internal helpers: 16-bit renorm rANS primitives, bit writers, wave64 packer
 * ========================================================================== */

static const int8_t SFC_MX4_KVALS[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12
};

static inline uint8_t sfc_canon_nib(uint8_t n) {
    n &= 0x0FU;
    return (n == 8U) ? 0U : n;
}

/* Exact KL-minimizing integer frequency normalization summing to L */
int sfc_norm_freq_kl(const uint64_t *counts, uint32_t alpha, uint32_t L,
                     uint32_t min_freq, uint16_t *norm_out) {
    if (!counts || !norm_out || alpha == 0 || alpha > 256 || L == 0) return -1;
    memset(norm_out, 0, alpha * sizeof(uint16_t));
    uint32_t active[256];
    uint32_t n_act = 0;
    double tot = 0.0;
    for (uint32_t i = 0; i < alpha; i++) {
        if (counts[i] > 0) {
            active[n_act++] = i;
            tot += (double)counts[i];
        }
    }
    if (n_act == 0 || tot <= 0.0) return -2;
    if (min_freq < 1U) min_freq = 1U;
    if (n_act * min_freq > L) return -3;

    int32_t f[256];
    int32_t sum = 0;
    double scale = (double)L / tot;
    for (uint32_t i = 0; i < n_act; i++) {
        int32_t v = (int32_t)llrint((double)counts[active[i]] * scale);
        if (v < (int32_t)min_freq) v = (int32_t)min_freq;
        f[i] = v;
        sum += v;
    }
    int32_t diff = (int32_t)L - sum;
    if (diff > 0) {
        for (int32_t step = 0; step < diff; step++) {
            uint32_t best = 0;
            double best_g = -1.0;
            for (uint32_t i = 0; i < n_act; i++) {
                double g = (double)counts[active[i]] * log2(((double)f[i] + 1.0) / (double)f[i]);
                if (g > best_g) { best_g = g; best = i; }
            }
            f[best]++;
        }
    } else if (diff < 0) {
        for (int32_t step = 0; step < -diff; step++) {
            uint32_t best = 0;
            double best_l = 1e300;
            for (uint32_t i = 0; i < n_act; i++) {
                if (f[i] <= (int32_t)min_freq) continue;
                double l = (double)counts[active[i]] * log2((double)f[i] / (double)(f[i] - 1));
                if (l < best_l) { best_l = l; best = i; }
            }
            f[best]--;
        }
    }
    for (uint32_t i = 0; i < n_act; i++) {
        norm_out[active[i]] = (uint16_t)f[i];
    }
    return 0;
}

/* Package-Merge exact length-limited canonical Huffman (alpha <= 64, max_len <= 15) */
typedef struct pm_item {
    uint64_t weight;
    uint64_t mask; /* bit i set iff active symbol i is included (supports up to 64 syms!) */
    uint8_t  cnt[64];
} pm_item_t;

static int cmp_pm_item(const void *a, const void *b) {
    const pm_item_t *x = (const pm_item_t *)a;
    const pm_item_t *y = (const pm_item_t *)b;
    if (x->weight < y->weight) return -1;
    if (x->weight > y->weight) return 1;
    return 0;
}

int sfc_build_huff_lens(const uint64_t *counts, uint32_t alpha, uint32_t max_len,
                        uint8_t *lens_out) {
    if (!counts || !lens_out || alpha == 0 || alpha > 64 || max_len == 0 || max_len > 15)
        return -1;
    memset(lens_out, 0, alpha);
    uint32_t active[64];
    uint32_t n = 0;
    for (uint32_t i = 0; i < alpha; i++) {
        if (counts[i] > 0) active[n++] = i;
    }
    if (n == 0) return -2;
    if (n == 1) { lens_out[active[0]] = 1; return 0; }
    if ((1U << max_len) < n) return -3;

    pm_item_t base[64];
    pm_item_t cur[128];
    pm_item_t nxt[128];
    for (uint32_t i = 0; i < n; i++) {
        memset(&base[i], 0, sizeof(pm_item_t));
        base[i].weight = counts[active[i]];
        base[i].cnt[i] = 1;
    }
    qsort(base, n, sizeof(pm_item_t), cmp_pm_item);
    memcpy(cur, base, n * sizeof(pm_item_t));
    uint32_t cur_n = n;

    for (uint32_t lv = 1; lv < max_len; lv++) {
        uint32_t n_pkg = cur_n / 2U;
        uint32_t nxt_n = n + n_pkg;
        memcpy(nxt, base, n * sizeof(pm_item_t));
        for (uint32_t j = 0; j < n_pkg; j++) {
            pm_item_t p;
            p.weight = cur[2 * j].weight + cur[2 * j + 1].weight;
            p.mask = 0;
            for (uint32_t k = 0; k < n; k++) {
                p.cnt[k] = (uint8_t)(cur[2 * j].cnt[k] + cur[2 * j + 1].cnt[k]);
            }
            nxt[n + j] = p;
        }
        qsort(nxt, nxt_n, sizeof(pm_item_t), cmp_pm_item);
        memcpy(cur, nxt, nxt_n * sizeof(pm_item_t));
        cur_n = nxt_n;
    }

    uint32_t take = 2U * n - 2U;
    uint32_t acc[64];
    memset(acc, 0, sizeof(acc));
    for (uint32_t j = 0; j < take; j++) {
        for (uint32_t k = 0; k < n; k++) acc[k] += cur[j].cnt[k];
    }
    uint32_t kraft = 0;
    for (uint32_t i = 0; i < n; i++) {
        lens_out[active[i]] = (uint8_t)acc[i];
        kraft += 1U << (max_len - acc[i]);
    }
    if (kraft != (1U << max_len)) return -4;
    return 0;
}

static inline uint16_t bitrev_u16(uint16_t v, uint32_t nbits) {
    uint16_t r = 0;
    for (uint32_t i = 0; i < nbits; i++) {
        r = (uint16_t)((r << 1) | ((v >> i) & 1U));
    }
    return r;
}

static void build_canonical_rev_codes(const uint8_t *lens, uint32_t alpha, uint32_t max_len,
                                      uint16_t *code_rev_out) {
    memset(code_rev_out, 0, alpha * sizeof(uint16_t));
    uint32_t bl_count[16] = {0};
    for (uint32_t s = 0; s < alpha; s++) {
        if (lens[s] > 0) bl_count[lens[s]]++;
    }
    uint32_t next_code[16] = {0};
    uint32_t code = 0;
    for (uint32_t b = 1; b <= max_len; b++) {
        code = (code + bl_count[b - 1]) << 1;
        next_code[b] = code;
    }
    for (uint32_t s = 0; s < alpha; s++) {
        uint32_t l = lens[s];
        if (l > 0) {
            uint16_t c = (uint16_t)next_code[l]++;
            code_rev_out[s] = bitrev_u16(c, l);
        }
    }
}

/* --------------------------------------------------------------------------
 * 32-bit 16-bit-renorm rANS encoder / decoder primitives
 *   Invariant: x in [2^16, 2^32) at every symbol boundary.
 *   Encoder emits u16 words backwards into a temporary buffer, then reverses
 *   them into u32 words (low u16 consumed first, high u16 consumed second).
 * -------------------------------------------------------------------------- */

#define RANS_LMIN 65536U /* 2^16 */

typedef struct u16_revbuf {
    uint16_t *data;
    size_t    len;
    size_t    cap;
} u16_revbuf_t;

static inline int rans_put_sym(uint32_t *xp, uint32_t freq, uint32_t cum,
                               uint32_t tlog, u16_revbuf_t *out) {
    uint32_t x = *xp;
    /* x_max = ((RANS_LMIN >> tlog) << 16) * freq = (1ULL << (32 - tlog)) * freq */
    uint64_t x_max = ((uint64_t)freq) << (32U - tlog);
    if ((uint64_t)x >= x_max) {
        if (out->len >= out->cap) return -1;
        out->data[out->len++] = (uint16_t)(x & 0xFFFFU);
        x >>= 16;
    }
    *xp = ((x / freq) << tlog) + (x % freq) + cum;
    return 0;
}

static inline int rans_put_bits(uint32_t *xp, uint32_t val, uint32_t nbits,
                                u16_revbuf_t *out) {
    if (nbits == 0U) return 0;
    uint32_t x = *xp;
    uint64_t x_max = 1ULL << (32U - nbits);
    if ((uint64_t)x >= x_max) {
        if (out->len >= out->cap) return -1;
        out->data[out->len++] = (uint16_t)(x & 0xFFFFU);
        x >>= 16;
    }
    *xp = (x << nbits) | (val & ((1U << nbits) - 1U));
    return 0;
}

/* Pack reversed u16 list (last emitted -> first read!) into forward u32 words */
static inline size_t rev_u16_to_u32(const uint16_t *rev, size_t n_u16, uint32_t *dst_u32) {
    size_t n_u32 = (n_u16 + 1U) >> 1;
    for (size_t i = 0; i < n_u32; i++) {
        size_t i0 = n_u16 - 1U - (i * 2U);
        uint32_t lo = (uint32_t)rev[i0];
        uint32_t hi = (i * 2U + 1U < n_u16) ? (uint32_t)rev[i0 - 1U] : 0U;
        dst_u32[i] = lo | (hi << 16);
    }
    return n_u32;
}

/* Wave64 u16 reader from wave64-interleaved u32 stream (1 lane's view) */
typedef struct w64_u16_reader {
    const uint32_t *stream;
    size_t          slen_u32;
    size_t          pos;     /* u32 index in stream (advances by +64) */
    uint32_t        cur_w;
    int             has_hi;
} w64_u16_reader_t;

static inline void r16_init(w64_u16_reader_t *r, const uint32_t *stream,
                            size_t slen_u32, size_t init_pos) {
    r->stream = stream;
    r->slen_u32 = slen_u32;
    r->pos = init_pos;
    r->cur_w = 0;
    r->has_hi = 0;
}

static inline uint16_t r16_next(w64_u16_reader_t *r) {
    if (r->has_hi) {
        r->has_hi = 0;
        return (uint16_t)(r->cur_w >> 16);
    }
    uint32_t w = (r->pos < r->slen_u32) ? r->stream[r->pos] : 0U;
    r->pos += 64U;
    r->cur_w = w;
    r->has_hi = 1;
    return (uint16_t)(w & 0xFFFFU);
}

static inline void rans_renorm(uint32_t *xp, w64_u16_reader_t *r) {
    if (*xp < RANS_LMIN) {
        *xp = (*xp << 16) | (uint32_t)r16_next(r);
    }
}

/* LSB-first u32 bitwriter & wave64 reader for Huffman & sign plane */
typedef struct u32_bw {
    uint64_t  bb;
    uint32_t  ba;
    uint32_t *w;
    size_t    len;
    size_t    cap;
} u32_bw_t;

static inline void bw32_init(u32_bw_t *b, uint32_t *buf, size_t cap) {
    b->bb = 0; b->ba = 0; b->w = buf; b->len = 0; b->cap = cap;
}

static inline int bw32_put(u32_bw_t *b, uint32_t val, uint32_t nb) {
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

static inline int bw32_flush(u32_bw_t *b) {
    if (b->ba > 0U) {
        if (b->len >= b->cap) return -1;
        b->w[b->len++] = (uint32_t)(b->bb & 0xFFFFFFFFULL);
        b->bb = 0; b->ba = 0;
    }
    return 0;
}

typedef struct w64_br {
    const uint32_t *stream;
    size_t          slen;
    size_t          pos;
    uint64_t        bb;
    uint32_t        ba;
} w64_br_t;

static inline void br_init(w64_br_t *r, const uint32_t *stream, size_t slen, size_t pos) {
    r->stream = stream; r->slen = slen; r->pos = pos; r->bb = 0; r->ba = 0;
}

static inline void br_refill(w64_br_t *r) {
    if (r->ba <= 32U) {
        uint32_t w = (r->pos < r->slen) ? r->stream[r->pos] : 0U;
        r->pos += 64U;
        r->bb |= ((uint64_t)w) << r->ba;
        r->ba += 32U;
    }
}

/* Row length sorting struct */
typedef struct row_len_item {
    uint32_t row_idx;
    uint32_t n_words;
} row_len_item_t;

static int cmp_row_len_desc(const void *a, const void *b) {
    const row_len_item_t *x = (const row_len_item_t *)a;
    const row_len_item_t *y = (const row_len_item_t *)b;
    if (x->n_words > y->n_words) return -1;
    if (x->n_words < y->n_words) return 1;
    return (x->row_idx < y->row_idx) ? -1 : ((x->row_idx > y->row_idx) ? 1 : 0);
}

/* Pack 6-bit sm6 (sign<<5 | mant[4:0]) for one row in wave64 coalesced K16 tiles */
static void pack_row_sm6(const uint16_t *wrow, size_t k, size_t g, size_t l, uint32_t *sm6_out) {
    size_t k16 = k >> 4;
    for (size_t j = 0; j < k16; j++) {
        const uint16_t *wt = wrow + (j << 4);
        uint32_t qv[4];
        for (int q = 0; q < 4; q++) {
            uint32_t a0 = ((wt[q * 4 + 0] >> 10) & 0x20U) | (wt[q * 4 + 0] & 0x1FU);
            uint32_t a1 = ((wt[q * 4 + 1] >> 10) & 0x20U) | (wt[q * 4 + 1] & 0x1FU);
            uint32_t a2 = ((wt[q * 4 + 2] >> 10) & 0x20U) | (wt[q * 4 + 2] & 0x1FU);
            uint32_t a3 = ((wt[q * 4 + 3] >> 10) & 0x20U) | (wt[q * 4 + 3] & 0x1FU);
            qv[q] = a0 | (a1 << 6) | (a2 << 12) | (a3 << 18);
        }
        uint32_t p0 = qv[0] | ((qv[1] & 0xFFU) << 24);
        uint32_t p1 = (qv[1] >> 8) | ((qv[2] & 0xFFFFU) << 16);
        uint32_t p2 = (qv[2] >> 16) | (qv[3] << 8);
        size_t base_sm = (g * k16 + j) * 3U * 64U + l;
        sm6_out[base_sm + 0U]   = p0;
        sm6_out[base_sm + 64U]  = p1;
        sm6_out[base_sm + 128U] = p2;
    }
}

static inline uint32_t unpack_sm6_at(const uint32_t *sm6, size_t k16, size_t g, size_t l, size_t c) {
    size_t j = c >> 4;
    size_t sub = c & 15U;
    size_t base_sm = (g * k16 + j) * 3U * 64U + l;
    uint32_t p0 = sm6[base_sm + 0U];
    uint32_t p1 = sm6[base_sm + 64U];
    uint32_t p2 = sm6[base_sm + 128U];
    size_t bit = sub * 6U;
    uint32_t wi = (uint32_t)(bit >> 5);
    uint32_t sh = (uint32_t)(bit & 31U);
    uint32_t lo = (wi == 0U) ? p0 : ((wi == 1U) ? p1 : p2);
    uint32_t hi = (wi == 0U) ? p1 : ((wi == 1U) ? p2 : 0U);
    uint64_t comb = ((uint64_t)hi << 32) | (uint64_t)lo;
    return (uint32_t)((comb >> sh) & 0x3FU);
}

static inline uint16_t reconstruct_bf16_k2(uint8_t exp_u8, uint8_t m2, uint32_t a6) {
    uint16_t sign = (uint16_t)((a6 >> 5) & 1U);
    uint16_t m5 = (uint16_t)(a6 & 0x1FU);
    return (uint16_t)((sign << 15) | ((uint16_t)exp_u8 << 7) | ((uint16_t)(m2 & 3U) << 5) | m5);
}

/* Pack 5-bit sm5 (sign<<4 | mant[3:0]) for one row in wave64 coalesced K32 tiles (5 u32/lane) */
static void pack_row_sm5(const uint16_t *wrow, size_t k, size_t g, size_t l, uint32_t *sm5_out) {
    size_t k32 = k >> 5;
    for (size_t j = 0; j < k32; j++) {
        const uint16_t *wt = wrow + (j << 5);
        uint32_t p[5] = {0, 0, 0, 0, 0};
        for (size_t s = 0; s < 32U; s++) {
            uint32_t a5 = ((wt[s] >> 11) & 0x10U) | (wt[s] & 0x0FU);
            size_t bit = s * 5U;
            size_t wi = bit >> 5;
            size_t sh = bit & 31U;
            p[wi] |= (a5 << sh);
            if (sh > 27U && wi + 1U < 5U) {
                p[wi + 1U] |= (a5 >> (32U - sh));
            }
        }
        size_t base_sm = (g * k32 + j) * 5U * 64U + l;
        for (size_t wi = 0; wi < 5U; wi++) {
            sm5_out[base_sm + wi * 64U] = p[wi];
        }
    }
}

static inline uint32_t unpack_sm5_at(const uint32_t *sm5, size_t k32, size_t g, size_t l, size_t c) {
    size_t j = c >> 5;
    size_t sub = c & 31U;
    size_t base_sm = (g * k32 + j) * 5U * 64U + l;
    size_t bit = sub * 5U;
    size_t wi = bit >> 5;
    size_t sh = bit & 31U;
    uint32_t lo = sm5[base_sm + wi * 64U];
    uint32_t hi = (wi + 1U < 5U) ? sm5[base_sm + (wi + 1U) * 64U] : 0U;
    uint64_t comb = ((uint64_t)hi << 32) | (uint64_t)lo;
    return (uint32_t)((comb >> sh) & 0x1FU);
}

static inline uint16_t reconstruct_bf16_k3(uint8_t exp_u8, uint8_t m3, uint32_t a5) {
    uint16_t sign = (uint16_t)((a5 >> 4) & 1U);
    uint16_t m4 = (uint16_t)(a5 & 0x0FU);
    return (uint16_t)((sign << 15) | ((uint16_t)exp_u8 << 7) | ((uint16_t)(m3 & 7U) << 4) | m4);
}

/* ==========================================================================
 * FAMILY 1A: BF16-ZLD64 (Wave64 Zero-LDS tlog=6, 18-sym hybrid + unary tail)
 * ========================================================================== */

static inline uint8_t bf16_zld_classify(uint8_t de_u8, uint8_t m2, uint8_t *extra_nb, uint16_t *extra_val) {
    int8_t d = (int8_t)de_u8;
    if (d >= -1 && d <= 1) {
        *extra_nb = 0; *extra_val = 0;
        return (uint8_t)((d + 1) * 4 + (m2 & 3U)); /* 0..11 */
    }
    if (d == -2) {
        *extra_nb = 1; *extra_val = (uint16_t)(m2 & 1U);
        return (uint8_t)(12U + ((m2 >> 1) & 1U)); /* 12..13 */
    }
    if (d == 2) {
        *extra_nb = 1; *extra_val = (uint16_t)(m2 & 1U);
        return (uint8_t)(14U + ((m2 >> 1) & 1U)); /* 14..15 */
    }
    if (d <= -3 && d >= -17) {
        /* r in 0..14 -> unary(r) is (1U << r) in (r+1) bits (<= 15 bits), plus 2 raw m2 bits! */
        uint32_t r = (uint32_t)(-3 - (int)d);
        *extra_nb = (uint8_t)(r + 1U);
        *extra_val = (uint16_t)(1U << r);
        return 16U; /* TAIL (encodes m2 separately as 2 bits) */
    }
    *extra_nb = 10;
    *extra_val = (uint16_t)(((uint16_t)de_u8 << 2) | (m2 & 3U));
    return 17U; /* ESC */
}

void sfc_bf16_zld_count(const uint16_t *w, size_t n, size_t k,
                        int shift_mode, const uint8_t *base_arr,
                        uint64_t counts_out[32]) {
    memset(counts_out, 0, 32 * sizeof(uint64_t));
    for (size_t r = 0; r < n; r++) {
        const uint16_t *row = w + r * k;
        uint8_t rb = (shift_mode == SFC_SHIFT_CONST) ? base_arr[0]
                   : ((shift_mode == SFC_SHIFT_ROW) ? base_arr[r] : 0U);
        for (size_t c = 0; c < k; c++) {
            uint16_t v = row[c];
            uint8_t e = (uint8_t)((v >> 7) & 0xFFU);
            uint8_t m2 = (uint8_t)((v >> 5) & 3U);
            uint8_t b = (shift_mode == SFC_SHIFT_COL) ? base_arr[c] : rb;
            uint8_t enb; uint16_t ev;
            uint8_t sym = bf16_zld_classify((uint8_t)(e - b), m2, &enb, &ev);
            counts_out[sym]++;
        }
    }
    /* Ensure ESC and TAIL always have freq >= 1 so any unseen pattern is encodable! */
    if (counts_out[16] == 0) counts_out[16] = 1;
    if (counts_out[17] == 0) counts_out[17] = 1;
}

int sfc_bf16_zld_build(sfc_bf16_zld_tbl_t *tbl, const uint64_t counts[32]) {
    if (!tbl || !counts) return -1;
    memset(tbl, 0, sizeof(*tbl));
    uint64_t c_use[18];
    for (uint32_t s = 0; s < 18U; s++) {
        c_use[s] = counts[s];
        if (s >= 16U && c_use[s] == 0) c_use[s] = 1;
    }
    if (sfc_norm_freq_kl(c_use, 18U, 64U, 1U, tbl->freq) != 0) return -2;
    uint32_t cum = 0;
    for (uint32_t s = 0; s < 18U; s++) {
        tbl->cum[s] = (uint16_t)cum;
        for (uint32_t b = 0; b < tbl->freq[s]; b++) {
            uint32_t slot = cum + b;
            uint32_t spec = (s >= 12U) ? 0x80000000U : 0U;
            uint32_t em21 = (s < 12U) ? (s << 21) : 0U;
            tbl->lut[slot] = spec | em21 | (s << 12) | ((uint32_t)tbl->freq[s] << 6) | b;
        }
        cum += tbl->freq[s];
    }
    return (cum == 64U) ? 0 : -3;
}

size_t sfc_bf16_zld_stream_bound(size_t n, size_t k) {
    size_t n_grp = (n + 63U) / 64U;
    size_t max_w = (k * 22U + 31U) / 32U + 8U;
    return n_grp * 64U * max_w + 256U;
}

int sfc_bf16_zld_pack(const sfc_bf16_zld_tbl_t *tbl, const uint16_t *w,
                      size_t n, size_t k, int shift_mode, const uint8_t *base_arr,
                      int sort_rows,
                      uint32_t *init_st_out, uint32_t *orig_row_out,
                      uint32_t *grp_base_out,
                      uint32_t *stream_out, size_t cap_u32, size_t *words_out,
                      uint32_t *sm6_out, uint8_t *base_sorted_out) {
    if (!tbl || !w || !base_arr || !init_st_out || !orig_row_out ||
        !grp_base_out || !stream_out || !words_out || !sm6_out) return -1;
    if (n == 0 || k == 0 || (k & 15U) != 0) return -2;

    const size_t n_grp = (n + 63U) / 64U;
    const size_t max_u16 = k * 2U + 32U;
    const size_t max_u32 = (max_u16 + 1U) >> 1;

    size_t arena_cap = n * ((k >> 3) + 8U);
    if (arena_cap < max_u32) arena_cap = max_u32;
    size_t arena_len = 0;
    uint32_t *arena = (uint32_t *)malloc(arena_cap * sizeof(uint32_t));
    size_t *row_off = (size_t *)malloc(n * sizeof(size_t));
    uint32_t *all_st = (uint32_t *)malloc(n * 2U * sizeof(uint32_t));
    row_len_item_t *rlens = (row_len_item_t *)malloc(n * sizeof(row_len_item_t));
    uint16_t *tmp_rev = (uint16_t *)malloc(max_u16 * sizeof(uint16_t));
    uint32_t *tmp_u32 = (uint32_t *)malloc(max_u32 * sizeof(uint32_t));
    if (!arena || !row_off || !all_st || !rlens || !tmp_rev || !tmp_u32) {
        free(arena); free(row_off); free(all_st); free(rlens); free(tmp_rev); free(tmp_u32);
        return -3;
    }

    int rc = 0;
    for (size_t r = 0; r < n && rc == 0; r++) {
        const uint16_t *row = w + r * k;
        uint8_t rb = (shift_mode == SFC_SHIFT_CONST) ? base_arr[0]
                   : ((shift_mode == SFC_SHIFT_ROW) ? base_arr[r] : 0U);
        uint32_t x[2] = {RANS_LMIN, RANS_LMIN};
        u16_revbuf_t rb16 = {tmp_rev, 0, max_u16};

        /* Encode backwards pair-by-pair (c+1 on x[1], c on x[0]) so decoder reads x0 then x1! */
        for (size_t c = k; c > 0 && rc == 0; c -= 2U) {
            for (int lane = 1; lane >= 0 && rc == 0; lane--) {
                size_t col = c - 2U + (size_t)lane;
                uint16_t v = row[col];
                uint8_t e = (uint8_t)((v >> 7) & 0xFFU);
                uint8_t m2 = (uint8_t)((v >> 5) & 3U);
                uint8_t b = (shift_mode == SFC_SHIFT_COL) ? base_arr[col] : rb;
                uint8_t enb; uint16_t ev;
                uint8_t sym = bf16_zld_classify((uint8_t)(e - b), m2, &enb, &ev);
                if (tbl->freq[sym] == 0) {
                    sym = 17U;
                    enb = 10U;
                    ev = (uint16_t)(((uint16_t)(uint8_t)(e - b) << 2) | m2);
                }
                /* Reverse order of decode:
                 * Decoder does: (1) sym -> (2) if TAIL: unary(r), then m2(2b); else if extra: ev(enb)
                 * So encoder does: (2) extra bits FIRST, then (1) sym LAST! */
                if (sym == 16U) {
                    if (rans_put_bits(&x[lane], m2, 2U, &rb16) != 0) rc = -4;
                    if (rc == 0 && rans_put_bits(&x[lane], ev, enb, &rb16) != 0) rc = -4;
                } else if (enb > 0U) {
                    if (rans_put_bits(&x[lane], ev, enb, &rb16) != 0) rc = -4;
                }
                if (rc == 0 && rans_put_sym(&x[lane], tbl->freq[sym], tbl->cum[sym], 6U, &rb16) != 0)
                    rc = -4;
            }
        }
        if (rc != 0) break;
        all_st[r * 2U + 0] = x[0];
        all_st[r * 2U + 1] = x[1];
        size_t nw = rev_u16_to_u32(rb16.data, rb16.len, tmp_u32);
        if (arena_len + nw > arena_cap) {
            size_t nc = arena_cap * 2U;
            if (nc < arena_len + nw) nc = arena_len + nw;
            uint32_t *na = (uint32_t *)realloc(arena, nc * sizeof(uint32_t));
            if (!na) { rc = -5; break; }
            arena = na; arena_cap = nc;
        }
        row_off[r] = arena_len;
        memcpy(arena + arena_len, tmp_u32, nw * sizeof(uint32_t));
        arena_len += nw;
        rlens[r].row_idx = (uint32_t)r;
        rlens[r].n_words = (uint32_t)nw;
    }

    if (rc == 0) {
        if (sort_rows) qsort(rlens, n, sizeof(row_len_item_t), cmp_row_len_desc);
        if (base_sorted_out) {
            if (shift_mode == SFC_SHIFT_CONST) base_sorted_out[0] = base_arr[0];
            else if (shift_mode == SFC_SHIFT_COL) memcpy(base_sorted_out, base_arr, k);
            else for (size_t i = 0; i < n; i++) base_sorted_out[i] = base_arr[rlens[i].row_idx];
        }
        memset(sm6_out, 0, n_grp * (k >> 4) * 3U * 64U * sizeof(uint32_t));
        size_t cur = 0;
        for (size_t g = 0; g < n_grp && rc == 0; g++) {
            size_t r0 = g * 64U;
            size_t r1 = (r0 + 64U < n) ? (r0 + 64U) : n;
            uint32_t ml = 0;
            for (size_t i = r0; i < r1; i++) if (rlens[i].n_words > ml) ml = rlens[i].n_words;
            size_t tw = (size_t)ml * 64U;
            if (cur + tw + 128U > cap_u32) { rc = -6; break; }
            grp_base_out[g] = (uint32_t)cur;
            uint32_t *tile = stream_out + cur;
            memset(tile, 0, tw * sizeof(uint32_t));
            for (size_t i = r0; i < r1; i++) {
                size_t l = i - r0;
                uint32_t orig_r = rlens[i].row_idx;
                init_st_out[i * 2U + 0] = all_st[orig_r * 2U + 0];
                init_st_out[i * 2U + 1] = all_st[orig_r * 2U + 1];
                orig_row_out[i] = orig_r;
                const uint32_t *sw = arena + row_off[orig_r];
                for (uint32_t wi = 0; wi < rlens[i].n_words; wi++) tile[(size_t)wi * 64U + l] = sw[wi];
                pack_row_sm6(w + (size_t)orig_r * k, k, g, l, sm6_out);
            }
            cur += tw;
        }
        if (rc == 0) {
            memset(stream_out + cur, 0, 128U * sizeof(uint32_t));
            *words_out = cur + 128U;
        }
    }
    free(arena); free(row_off); free(all_st); free(rlens); free(tmp_rev); free(tmp_u32);
    return rc;
}

int sfc_bf16_zld_decode(const sfc_bf16_zld_tbl_t *tbl, size_t n, size_t k,
                        int shift_mode, const uint8_t *base_sorted,
                        const uint32_t *init_st, const uint32_t *orig_row,
                        const uint32_t *grp_base,
                        const uint32_t *stream, size_t stream_u32,
                        const uint32_t *sm6, uint16_t *dst_bf16) {
    if (!tbl || !base_sorted || !init_st || !orig_row || !grp_base ||
        !stream || !sm6 || !dst_bf16) return -1;
    const size_t k16 = k >> 4;
    for (size_t i = 0; i < n; i++) {
        size_t g = i >> 6;
        size_t l = i & 63U;
        uint32_t orig_r = orig_row[i];
        uint16_t *dst = dst_bf16 + (size_t)orig_r * k;
        uint8_t rb = (shift_mode == SFC_SHIFT_CONST) ? base_sorted[0]
                   : ((shift_mode == SFC_SHIFT_ROW) ? base_sorted[i] : 0U);
        uint32_t x[2] = {init_st[i * 2U + 0], init_st[i * 2U + 1]};
        w64_u16_reader_t rr;
        r16_init(&rr, stream, stream_u32, (size_t)grp_base[g] + l);

        for (size_t c = 0; c < k; c += 2U) {
            for (int lane = 0; lane < 2; lane++) {
                uint32_t slot = x[lane] & 63U;
                uint32_t e = tbl->lut[slot];
                uint32_t bias = e & 63U;
                uint32_t freq = (e >> 6) & 63U;
                uint32_t sym = (e >> 12) & 31U;
                x[lane] = freq * (x[lane] >> 6) + bias;
                rans_renorm(&x[lane], &rr);

                uint8_t de_u8, m2;
                if (sym < 12U) {
                    de_u8 = (uint8_t)((int)(sym >> 2) - 1);
                    m2 = (uint8_t)(sym & 3U);
                } else if (sym < 16U) {
                    int d = (sym < 14U) ? -2 : 2;
                    uint32_t b0 = x[lane] & 1U;
                    x[lane] >>= 1;
                    rans_renorm(&x[lane], &rr);
                    de_u8 = (uint8_t)d;
                    m2 = (uint8_t)(((sym & 1U) << 1) | b0);
                } else if (sym == 16U) {
                    uint32_t r = (uint32_t)__builtin_ctz(x[lane] | 0x10000U);
                    x[lane] >>= (r + 1U);
                    rans_renorm(&x[lane], &rr);
                    m2 = (uint8_t)(x[lane] & 3U);
                    x[lane] >>= 2;
                    rans_renorm(&x[lane], &rr);
                    de_u8 = (uint8_t)(-3 - (int)r);
                } else {
                    uint32_t raw10 = x[lane] & 0x3FFU;
                    x[lane] >>= 10;
                    rans_renorm(&x[lane], &rr);
                    de_u8 = (uint8_t)(raw10 >> 2);
                    m2 = (uint8_t)(raw10 & 3U);
                }
                uint8_t b = (shift_mode == SFC_SHIFT_COL) ? base_sorted[c + (size_t)lane] : rb;
                uint32_t a6 = unpack_sm6_at(sm6, k16, g, l, c + (size_t)lane);
                dst[c + (size_t)lane] = reconstruct_bf16_k2((uint8_t)(b + de_u8), m2, a6);
            }
        }
    }
    return 0;
}

/* ==========================================================================
 * FAMILY 1B: MX4-ZLD64 (Wave64 Zero-LDS tlog=6, 8 mags x 2 e8_hi + inline sign)
 * ========================================================================== */

void sfc_mx4_zld_count(const uint8_t *nib, const uint8_t *scales,
                       size_t n_rows, size_t n_blocks, uint8_t base_e8m0,
                       int is_w2, const uint16_t *alive_idx, size_t n_alive,
                       uint64_t counts_out[2][8]) {
    if (!is_w2) {
        for (size_t r = 0; r < n_rows; r++) {
            for (size_t b = 0; b < n_blocks; b++) {
                int eh = (scales[r * n_blocks + b] > base_e8m0) ? 1 : 0;
                const uint8_t *p = nib + (r * n_blocks + b) * 32U;
                for (size_t j = 0; j < 32U; j++) {
                    uint8_t m = sfc_canon_nib(p[j]) & 7U;
                    counts_out[eh][m]++;
                }
            }
        }
    } else {
        for (size_t r = 0; r < 768U; r++) {
            const uint8_t *nr = nib + r * n_alive;
            const uint8_t *sr = scales + r * 128U;
            for (size_t c = 0; c < n_alive; c++) {
                int eh = (sr[alive_idx[c] >> 5] > base_e8m0) ? 1 : 0;
                uint8_t m = sfc_canon_nib(nr[c]) & 7U;
                counts_out[eh][m]++;
            }
        }
    }
}

int sfc_mx4_zld_build(sfc_mx4_zld_tbl_t *tbl, const uint64_t counts[2][8]) {
    if (!tbl || !counts) return -1;
    memset(tbl, 0, sizeof(*tbl));
    for (int eh = 0; eh < 2; eh++) {
        uint64_t cu[8];
        for (int m = 0; m < 8; m++) cu[m] = counts[eh][m] ? counts[eh][m] : 1ULL;
        if (sfc_norm_freq_kl(cu, 8U, 64U, 1U, tbl->freq[eh]) != 0) return -2;
        uint32_t cum = 0;
        for (uint32_t m = 0; m < 8U; m++) {
            tbl->cum[eh][m] = (uint16_t)cum;
            for (uint32_t b = 0; b < tbl->freq[eh][m]; b++) {
                uint32_t slot = cum + b;
                uint32_t ak = (uint32_t)(uint8_t)SFC_MX4_KVALS[m];
                tbl->lut[eh][slot] = (ak << 16) | (m << 12) | ((uint32_t)tbl->freq[eh][m] << 6) | b;
            }
            cum += tbl->freq[eh][m];
        }
        if (cum != 64U) return -3;
    }
    return 0;
}

size_t sfc_mx4_zld_stream_bound(size_t n_rows, size_t n_cols) {
    size_t n_grp = (n_rows + 63U) / 64U;
    size_t max_u16 = (n_cols * 8U + 15U) / 16U + 16U;
    return n_grp * 64U * max_u16 + 512U;
}

int sfc_mx4_zld_pack_w1(const sfc_mx4_zld_tbl_t *tbl,
                        const uint8_t *nib, const uint8_t *scales,
                        size_t n_rows, size_t n_blocks, uint8_t base_e8m0,
                        const uint16_t *orig_col_map,
                        uint32_t *init_st_out, uint16_t *orig_col_out,
                        uint32_t *grp_base_out,
                        uint16_t *stream_out, size_t cap_u16, size_t *u16_out,
                        uint32_t *sort_order_out) {
    size_t n_cols = n_blocks * 32U;
    size_t n_grp = (n_rows + 63U) / 64U;
    size_t max_u16 = n_cols + 16U;
    uint16_t *arena = (uint16_t *)malloc(n_rows * max_u16 * sizeof(uint16_t));
    size_t *row_off = (size_t *)malloc(n_rows * sizeof(size_t));
    uint32_t *all_st = (uint32_t *)malloc(n_rows * sizeof(uint32_t));
    row_len_item_t *rlens = (row_len_item_t *)malloc(n_rows * sizeof(row_len_item_t));
    uint16_t *tmp_rev = (uint16_t *)malloc(max_u16 * sizeof(uint16_t));
    if (!arena || !row_off || !all_st || !rlens || !tmp_rev) {
        free(arena); free(row_off); free(all_st); free(rlens); free(tmp_rev); return -1;
    }
    size_t alen = 0;
    int rc = 0;
    for (size_t r = 0; r < n_rows && rc == 0; r++) {
        uint32_t x = RANS_LMIN;
        u16_revbuf_t rb = {tmp_rev, 0, max_u16};
        for (size_t b = n_blocks; b > 0 && rc == 0; b--) {
            size_t bi = b - 1U;
            int eh = (scales[r * n_blocks + bi] > base_e8m0) ? 1 : 0;
            const uint8_t *p = nib + (r * n_blocks + bi) * 32U;
            for (int j = 31; j >= 0 && rc == 0; j--) {
                uint8_t cn = sfc_canon_nib(p[j]);
                uint8_t m = cn & 7U;
                uint8_t sgn = (cn >> 3) & 1U;
                uint32_t nz = (m != 0U) ? 1U : 0U;
                uint32_t fr = tbl->freq[eh][m];
                uint32_t cm = tbl->cum[eh][m];
                if ((uint64_t)x >= (((uint64_t)fr) << (26U - nz))) {
                    if (rb.len >= rb.cap) { rc = -2; break; }
                    rb.data[rb.len++] = (uint16_t)(x & 0xFFFFU);
                    x >>= 16;
                }
                if (nz) x = (x << 1) | sgn;
                x = ((x / fr) << 6) + (x % fr) + cm;
            }
        }
        if (rc != 0) break;
        all_st[r] = x;
        row_off[r] = alen;
        for (size_t i = 0; i < rb.len; i++) arena[alen + i] = rb.data[rb.len - 1U - i];
        alen += rb.len;
        rlens[r].row_idx = (uint32_t)r;
        rlens[r].n_words = (uint32_t)rb.len;
    }

    if (rc == 0) {
        qsort(rlens, n_rows, sizeof(row_len_item_t), cmp_row_len_desc);
        size_t cur = 0;
        for (size_t g = 0; g < n_grp && rc == 0; g++) {
            size_t r0 = g * 64U;
            size_t r1 = (r0 + 64U < n_rows) ? (r0 + 64U) : n_rows;
            uint32_t ml = 0;
            for (size_t i = r0; i < r1; i++) if (rlens[i].n_words > ml) ml = rlens[i].n_words;
            size_t tw = (size_t)ml * 64U;
            if (cur + tw + 256U > cap_u16) { rc = -3; break; }
            grp_base_out[g] = (uint32_t)cur;
            uint16_t *tile = stream_out + cur;
            memset(tile, 0, tw * sizeof(uint16_t));
            for (size_t i = r0; i < r1; i++) {
                size_t l = i - r0;
                uint32_t orig_r = rlens[i].row_idx;
                init_st_out[i] = all_st[orig_r];
                orig_col_out[i] = orig_col_map ? orig_col_map[orig_r] : (uint16_t)orig_r;
                if (sort_order_out) sort_order_out[i] = orig_r;
                const uint16_t *sw = arena + row_off[orig_r];
                for (uint32_t wi = 0; wi < rlens[i].n_words; wi++) tile[(size_t)wi * 64U + l] = sw[wi];
            }
            cur += tw;
        }
        if (rc == 0) {
            memset(stream_out + cur, 0, 256U * sizeof(uint16_t));
            *u16_out = cur + 256U;
        }
    }
    free(arena); free(row_off); free(all_st); free(rlens); free(tmp_rev);
    return rc;
}

int sfc_mx4_zld_decode_w1(const sfc_mx4_zld_tbl_t *tbl,
                          size_t n_rows, size_t n_blocks, uint8_t base_e8m0,
                          const uint8_t *scales_sorted,
                          const uint32_t *init_st, const uint32_t *grp_base,
                          const uint16_t *stream, size_t stream_u16,
                          uint8_t *nib_out) {
    for (size_t i = 0; i < n_rows; i++) {
        size_t g = i >> 6;
        size_t l = i & 63U;
        uint32_t x = init_st[i];
        size_t pos = (size_t)grp_base[g] + l;
        for (size_t b = 0; b < n_blocks; b++) {
            int eh = (scales_sorted[i * n_blocks + b] > base_e8m0) ? 1 : 0;
            uint8_t *dst = nib_out + (i * n_blocks + b) * 32U;
            for (size_t j = 0; j < 32U; j++) {
                uint32_t e = tbl->lut[eh][x & 63U];
                uint32_t bias = e & 63U;
                uint32_t fr = (e >> 6) & 63U;
                uint32_t m = (e >> 12) & 7U;
                x = fr * (x >> 6) + bias;
                uint32_t nz = (m != 0U) ? 1U : 0U;
                uint32_t sgn = (x & 1U) & nz;
                x >>= nz;
                if (x < RANS_LMIN) {
                    uint16_t w16 = (pos < stream_u16) ? stream[pos] : 0U;
                    pos += 64U;
                    x = (x << 16) | (uint32_t)w16;
                }
                dst[j] = (uint8_t)((sgn << 3) | m);
            }
        }
    }
    return 0;
}

int sfc_mx4_zld_pack_w2_rm(const sfc_mx4_zld_tbl_t *tbl,
                           const uint8_t *w2_nib, const uint8_t *w2_scales,
                           const uint16_t *alive_idx, uint16_t n_alive,
                           uint8_t base_e8m0, uint32_t ksplit,
                           uint32_t *init_st_out, uint16_t *orig_row_out,
                           uint32_t *grp_base_out,
                           uint16_t *stream_out, size_t cap_u16, size_t *u16_out) {
    if (ksplit == 0) ksplit = 1;
    size_t chunk = (n_alive + ksplit - 1U) / ksplit;
    size_t max_u16 = chunk + 16U;
    uint16_t *arena = (uint16_t *)malloc(768U * max_u16 * sizeof(uint16_t));
    uint32_t *all_st = (uint32_t *)malloc(768U * sizeof(uint32_t));
    row_len_item_t rlens[768];
    uint16_t *tmp_rev = (uint16_t *)malloc(max_u16 * sizeof(uint16_t));
    if (!arena || !all_st || !tmp_rev) { free(arena); free(all_st); free(tmp_rev); return -1; }
    size_t cur = 0;
    int rc = 0;
    for (uint32_t ks = 0; ks < ksplit && rc == 0; ks++) {
        size_t c0 = (size_t)ks * chunk;
        size_t c1 = c0 + chunk;
        if (c0 > n_alive) c0 = n_alive;
        if (c1 > n_alive) c1 = n_alive;
        for (size_t r = 0; r < 768U && rc == 0; r++) {
            const uint8_t *nr = w2_nib + r * n_alive;
            const uint8_t *sr = w2_scales + r * 128U;
            uint32_t x = RANS_LMIN;
            u16_revbuf_t rb = {tmp_rev, 0, max_u16};
            for (size_t c = c1; c > c0 && rc == 0; c--) {
                size_t ci = c - 1U;
                int eh = (sr[alive_idx[ci] >> 5] > base_e8m0) ? 1 : 0;
                uint8_t cn = sfc_canon_nib(nr[ci]);
                uint8_t m = cn & 7U;
                uint8_t sgn = (cn >> 3) & 1U;
                uint32_t nz = (m != 0U) ? 1U : 0U;
                uint32_t fr = tbl->freq[eh][m];
                uint32_t cm = tbl->cum[eh][m];
                if ((uint64_t)x >= (((uint64_t)fr) << (26U - nz))) {
                    if (rb.len >= rb.cap) { rc = -2; break; }
                    rb.data[rb.len++] = (uint16_t)(x & 0xFFFFU);
                    x >>= 16;
                }
                if (nz) x = (x << 1) | sgn;
                x = ((x / fr) << 6) + (x % fr) + cm;
            }
            all_st[r] = x;
            uint16_t *dst_r = arena + r * max_u16;
            for (size_t i = 0; i < rb.len; i++) dst_r[i] = rb.data[rb.len - 1U - i];
            rlens[r].row_idx = (uint32_t)r;
            rlens[r].n_words = (uint32_t)rb.len;
        }
        qsort(rlens, 768U, sizeof(row_len_item_t), cmp_row_len_desc);
        for (size_t g = 0; g < 12U && rc == 0; g++) {
            uint32_t ml = 0;
            for (size_t l = 0; l < 64U; l++) if (rlens[g * 64U + l].n_words > ml) ml = rlens[g * 64U + l].n_words;
            size_t tw = (size_t)ml * 64U;
            if (cur + tw + 256U > cap_u16) { rc = -3; break; }
            grp_base_out[(size_t)ks * 12U + g] = (uint32_t)cur;
            uint16_t *tile = stream_out + cur;
            memset(tile, 0, tw * sizeof(uint16_t));
            for (size_t l = 0; l < 64U; l++) {
                size_t ri = g * 64U + l;
                uint32_t orig_r = rlens[ri].row_idx;
                orig_row_out[(size_t)ks * 768U + ri] = (uint16_t)orig_r;
                init_st_out[(size_t)ks * 768U + ri] = all_st[orig_r];
                const uint16_t *sw = arena + (size_t)orig_r * max_u16;
                for (uint32_t wi = 0; wi < rlens[ri].n_words; wi++) tile[(size_t)wi * 64U + l] = sw[wi];
            }
            cur += tw;
        }
    }
    if (rc == 0) {
        memset(stream_out + cur, 0, 256U * sizeof(uint16_t));
        *u16_out = cur + 256U;
    }
    free(arena); free(all_st); free(tmp_rev);
    return rc;
}

int sfc_mx4_zld_decode_w2_rm(const sfc_mx4_zld_tbl_t *tbl,
                             const uint8_t *w2_scales,
                             const uint16_t *alive_idx, uint16_t n_alive,
                             uint8_t base_e8m0, uint32_t ksplit,
                             const uint32_t *init_st, const uint16_t *orig_row,
                             const uint32_t *grp_base,
                             const uint16_t *stream, size_t stream_u16,
                             uint8_t *w2_nib_out) {
    if (ksplit == 0) ksplit = 1;
    size_t chunk = (n_alive + ksplit - 1U) / ksplit;
    for (uint32_t ks = 0; ks < ksplit; ks++) {
        size_t c0 = (size_t)ks * chunk;
        size_t c1 = c0 + chunk;
        if (c0 > n_alive) c0 = n_alive;
        if (c1 > n_alive) c1 = n_alive;
        for (size_t r = 0; r < 768U; r++) {
            size_t g = r >> 6;
            size_t l = r & 63U;
            size_t orow = orig_row[(size_t)ks * 768U + r];
            const uint8_t *sr = w2_scales + orow * 128U;
            uint8_t *dst = w2_nib_out + orow * n_alive;
            uint32_t x = init_st[(size_t)ks * 768U + r];
            size_t pos = (size_t)grp_base[(size_t)ks * 12U + g] + l;
            for (size_t c = c0; c < c1; c++) {
                int eh = (sr[alive_idx[c] >> 5] > base_e8m0) ? 1 : 0;
                uint32_t e = tbl->lut[eh][x & 63U];
                uint32_t bias = e & 63U;
                uint32_t fr = (e >> 6) & 63U;
                uint32_t m = (e >> 12) & 7U;
                x = fr * (x >> 6) + bias;
                uint32_t nz = (m != 0U) ? 1U : 0U;
                uint32_t sgn = (x & 1U) & nz;
                x >>= nz;
                if (x < RANS_LMIN) {
                    uint16_t w16 = (pos < stream_u16) ? stream[pos] : 0U;
                    pos += 64U;
                    x = (x << 16) | (uint32_t)w16;
                }
                dst[c] = (uint8_t)((sgn << 3) | m);
            }
        }
    }
    return 0;
}

/* ==========================================================================
 * FAMILY 2A: BF16-rANS11 (2-way interleaved 16b-renorm rANS, tlog=11 L=2048)
 * ========================================================================== */

static inline uint8_t bf16_rans_sym(uint8_t de_u8, uint8_t m2) {
    int8_t d = (int8_t)de_u8;
    if (d >= SFC_BF16_RANS_DMIN && d <= SFC_BF16_RANS_DMAX) {
        return (uint8_t)((d - SFC_BF16_RANS_DMIN) * 4 + (m2 & 3U));
    }
    return (uint8_t)SFC_BF16_RANS_ESC;
}

void sfc_bf16_rans_count(const uint16_t *w, size_t n, size_t k,
                         int shift_mode, const uint8_t *base_arr,
                         uint64_t counts_out[64]) {
    memset(counts_out, 0, 64 * sizeof(uint64_t));
    for (size_t r = 0; r < n; r++) {
        const uint16_t *row = w + r * k;
        uint8_t rb = (shift_mode == SFC_SHIFT_CONST) ? base_arr[0]
                   : ((shift_mode == SFC_SHIFT_ROW) ? base_arr[r] : 0U);
        for (size_t c = 0; c < k; c++) {
            uint16_t v = row[c];
            uint8_t e = (uint8_t)((v >> 7) & 0xFFU);
            uint8_t m2 = (uint8_t)((v >> 5) & 3U);
            uint8_t b = (shift_mode == SFC_SHIFT_COL) ? base_arr[c] : rb;
            counts_out[bf16_rans_sym((uint8_t)(e - b), m2)]++;
        }
    }
    if (counts_out[SFC_BF16_RANS_ESC] == 0) counts_out[SFC_BF16_RANS_ESC] = 1;
}

int sfc_bf16_rans_build(sfc_bf16_rans_tbl_t *tbl, const uint64_t counts[64]) {
    if (!tbl || !counts) return -1;
    memset(tbl, 0, sizeof(*tbl));
    uint64_t cu[61];
    for (uint32_t s = 0; s < 61U; s++) cu[s] = counts[s];
    if (cu[SFC_BF16_RANS_ESC] == 0) cu[SFC_BF16_RANS_ESC] = 1;
    if (sfc_norm_freq_kl(cu, 61U, 2048U, 1U, tbl->freq) != 0) return -2;
    uint32_t cum = 0;
    for (uint32_t s = 0; s < 61U; s++) {
        tbl->cum[s] = (uint16_t)cum;
        if (tbl->freq[s] >= 2048U) return -3; /* freq fits in 11 bits [21:11] */
        for (uint32_t b = 0; b < tbl->freq[s]; b++) {
            uint32_t slot = cum + b;
            uint32_t esc = (s == SFC_BF16_RANS_ESC) ? 0x80000000U : 0U;
            tbl->lut[slot] = esc | (s << 22) | ((uint32_t)tbl->freq[s] << 11) | b;
        }
        cum += tbl->freq[s];
    }
    return (cum == 2048U) ? 0 : -4;
}

size_t sfc_bf16_rans_stream_bound(size_t n, size_t k) {
    size_t n_grp = (n + 63U) / 64U;
    size_t max_w = (k * 22U + 31U) / 32U + 8U;
    return n_grp * 64U * max_w + 256U;
}

int sfc_bf16_rans_pack(const sfc_bf16_rans_tbl_t *tbl, const uint16_t *w,
                       size_t n, size_t k, int shift_mode, const uint8_t *base_arr,
                       int sort_rows,
                       uint32_t *init_st_out, uint32_t *orig_row_out,
                       uint32_t *grp_base_out,
                       uint32_t *stream_out, size_t cap_u32, size_t *words_out,
                       uint32_t *sm6_out, uint8_t *base_sorted_out) {
    if (!tbl || !w || !base_arr || !init_st_out || !orig_row_out ||
        !grp_base_out || !stream_out || !words_out || !sm6_out) return -1;
    if (n == 0 || k == 0 || (k & 15U) != 0) return -2;

    const size_t n_grp = (n + 63U) / 64U;
    const size_t max_u16 = k * 2U + 32U;
    const size_t max_u32 = (max_u16 + 1U) >> 1;

    size_t arena_cap = n * ((k >> 3) + 8U);
    if (arena_cap < max_u32) arena_cap = max_u32;
    size_t arena_len = 0;
    uint32_t *arena = (uint32_t *)malloc(arena_cap * sizeof(uint32_t));
    size_t *row_off = (size_t *)malloc(n * sizeof(size_t));
    uint32_t *all_st = (uint32_t *)malloc(n * 2U * sizeof(uint32_t));
    row_len_item_t *rlens = (row_len_item_t *)malloc(n * sizeof(row_len_item_t));
    uint16_t *tmp_rev = (uint16_t *)malloc(max_u16 * sizeof(uint16_t));
    uint32_t *tmp_u32 = (uint32_t *)malloc(max_u32 * sizeof(uint32_t));
    if (!arena || !row_off || !all_st || !rlens || !tmp_rev || !tmp_u32) {
        free(arena); free(row_off); free(all_st); free(rlens); free(tmp_rev); free(tmp_u32);
        return -3;
    }

    int rc = 0;
    for (size_t r = 0; r < n && rc == 0; r++) {
        const uint16_t *row = w + r * k;
        uint8_t rb = (shift_mode == SFC_SHIFT_CONST) ? base_arr[0]
                   : ((shift_mode == SFC_SHIFT_ROW) ? base_arr[r] : 0U);
        uint32_t x[2] = {RANS_LMIN, RANS_LMIN};
        u16_revbuf_t rb16 = {tmp_rev, 0, max_u16};

        for (size_t c = k; c > 0 && rc == 0; c -= 2U) {
            for (int lane = 1; lane >= 0 && rc == 0; lane--) {
                size_t col = c - 2U + (size_t)lane;
                uint16_t v = row[col];
                uint8_t e = (uint8_t)((v >> 7) & 0xFFU);
                uint8_t m2 = (uint8_t)((v >> 5) & 3U);
                uint8_t b = (shift_mode == SFC_SHIFT_COL) ? base_arr[col] : rb;
                uint8_t de = (uint8_t)(e - b);
                uint8_t sym = bf16_rans_sym(de, m2);
                if (tbl->freq[sym] == 0) sym = (uint8_t)SFC_BF16_RANS_ESC;
                if (sym == SFC_BF16_RANS_ESC) {
                    uint32_t raw10 = ((uint32_t)de << 2) | m2;
                    if (rans_put_bits(&x[lane], raw10, 10U, &rb16) != 0) rc = -4;
                }
                if (rc == 0 && rans_put_sym(&x[lane], tbl->freq[sym], tbl->cum[sym], 11U, &rb16) != 0)
                    rc = -4;
            }
        }
        if (rc != 0) break;
        all_st[r * 2U + 0] = x[0];
        all_st[r * 2U + 1] = x[1];
        size_t nw = rev_u16_to_u32(rb16.data, rb16.len, tmp_u32);
        if (arena_len + nw > arena_cap) {
            size_t nc = arena_cap * 2U;
            if (nc < arena_len + nw) nc = arena_len + nw;
            uint32_t *na = (uint32_t *)realloc(arena, nc * sizeof(uint32_t));
            if (!na) { rc = -5; break; }
            arena = na; arena_cap = nc;
        }
        row_off[r] = arena_len;
        memcpy(arena + arena_len, tmp_u32, nw * sizeof(uint32_t));
        arena_len += nw;
        rlens[r].row_idx = (uint32_t)r;
        rlens[r].n_words = (uint32_t)nw;
    }

    if (rc == 0) {
        if (sort_rows) qsort(rlens, n, sizeof(row_len_item_t), cmp_row_len_desc);
        if (base_sorted_out) {
            if (shift_mode == SFC_SHIFT_CONST) base_sorted_out[0] = base_arr[0];
            else if (shift_mode == SFC_SHIFT_COL) memcpy(base_sorted_out, base_arr, k);
            else for (size_t i = 0; i < n; i++) base_sorted_out[i] = base_arr[rlens[i].row_idx];
        }
        memset(sm6_out, 0, n_grp * (k >> 4) * 3U * 64U * sizeof(uint32_t));
        size_t cur = 0;
        for (size_t g = 0; g < n_grp && rc == 0; g++) {
            size_t r0 = g * 64U;
            size_t r1 = (r0 + 64U < n) ? (r0 + 64U) : n;
            uint32_t ml = 0;
            for (size_t i = r0; i < r1; i++) if (rlens[i].n_words > ml) ml = rlens[i].n_words;
            size_t tw = (size_t)ml * 64U;
            if (cur + tw + 128U > cap_u32) { rc = -6; break; }
            grp_base_out[g] = (uint32_t)cur;
            uint32_t *tile = stream_out + cur;
            memset(tile, 0, tw * sizeof(uint32_t));
            for (size_t i = r0; i < r1; i++) {
                size_t l = i - r0;
                uint32_t orig_r = rlens[i].row_idx;
                init_st_out[i * 2U + 0] = all_st[orig_r * 2U + 0];
                init_st_out[i * 2U + 1] = all_st[orig_r * 2U + 1];
                orig_row_out[i] = orig_r;
                const uint32_t *sw = arena + row_off[orig_r];
                for (uint32_t wi = 0; wi < rlens[i].n_words; wi++) tile[(size_t)wi * 64U + l] = sw[wi];
                pack_row_sm6(w + (size_t)orig_r * k, k, g, l, sm6_out);
            }
            cur += tw;
        }
        if (rc == 0) {
            memset(stream_out + cur, 0, 128U * sizeof(uint32_t));
            *words_out = cur + 128U;
        }
    }
    free(arena); free(row_off); free(all_st); free(rlens); free(tmp_rev); free(tmp_u32);
    return rc;
}

int sfc_bf16_rans_decode(const sfc_bf16_rans_tbl_t *tbl, size_t n, size_t k,
                         int shift_mode, const uint8_t *base_sorted,
                         const uint32_t *init_st, const uint32_t *orig_row,
                         const uint32_t *grp_base,
                         const uint32_t *stream, size_t stream_u32,
                         const uint32_t *sm6, uint16_t *dst_bf16) {
    const size_t k16 = k >> 4;
    for (size_t i = 0; i < n; i++) {
        size_t g = i >> 6;
        size_t l = i & 63U;
        uint32_t orig_r = orig_row[i];
        uint16_t *dst = dst_bf16 + (size_t)orig_r * k;
        uint8_t rb = (shift_mode == SFC_SHIFT_CONST) ? base_sorted[0]
                   : ((shift_mode == SFC_SHIFT_ROW) ? base_sorted[i] : 0U);
        uint32_t x[2] = {init_st[i * 2U + 0], init_st[i * 2U + 1]};
        w64_u16_reader_t rr;
        r16_init(&rr, stream, stream_u32, (size_t)grp_base[g] + l);

        for (size_t c = 0; c < k; c += 2U) {
            for (int lane = 0; lane < 2; lane++) {
                uint32_t e = tbl->lut[x[lane] & 2047U];
                uint32_t bias = e & 2047U;
                uint32_t freq = (e >> 11) & 2047U;
                uint32_t sym = (e >> 22) & 63U;
                x[lane] = freq * (x[lane] >> 11) + bias;
                rans_renorm(&x[lane], &rr);

                uint8_t de_u8, m2;
                if ((int32_t)e < 0) {
                    uint32_t raw10 = x[lane] & 0x3FFU;
                    x[lane] >>= 10;
                    rans_renorm(&x[lane], &rr);
                    de_u8 = (uint8_t)(raw10 >> 2);
                    m2 = (uint8_t)(raw10 & 3U);
                } else {
                    de_u8 = (uint8_t)((int)(sym >> 2) + SFC_BF16_RANS_DMIN);
                    m2 = (uint8_t)(sym & 3U);
                }
                uint8_t b = (shift_mode == SFC_SHIFT_COL) ? base_sorted[c + (size_t)lane] : rb;
                uint32_t a6 = unpack_sm6_at(sm6, k16, g, l, c + (size_t)lane);
                dst[c + (size_t)lane] = reconstruct_bf16_k2((uint8_t)(b + de_u8), m2, a6);
            }
        }
    }
    return 0;
}

/* ==========================================================================
 * FAMILY 2B: MX4-rANS10 (2 e8_hi buckets x tlog=10 L=1024 in 8 KiB LDS)
 * ========================================================================== */

void sfc_mx4_rans_count(const uint8_t *nib, const uint8_t *scales,
                        size_t n_rows, size_t n_blocks, uint8_t base_e8m0,
                        int is_w2, const uint16_t *alive_idx, size_t n_alive,
                        uint64_t counts_out[2][16]) {
    if (!is_w2) {
        for (size_t r = 0; r < n_rows; r++) {
            for (size_t b = 0; b < n_blocks; b++) {
                int eh = (scales[r * n_blocks + b] > base_e8m0) ? 1 : 0;
                const uint8_t *p = nib + (r * n_blocks + b) * 32U;
                for (size_t j = 0; j < 32U; j++) counts_out[eh][sfc_canon_nib(p[j])]++;
            }
        }
    } else {
        for (size_t r = 0; r < 768U; r++) {
            const uint8_t *nr = nib + r * n_alive;
            const uint8_t *sr = scales + r * 128U;
            for (size_t c = 0; c < n_alive; c++) {
                int eh = (sr[alive_idx[c] >> 5] > base_e8m0) ? 1 : 0;
                counts_out[eh][sfc_canon_nib(nr[c])]++;
            }
        }
    }
}

int sfc_mx4_rans_build(sfc_mx4_rans_tbl_t *tbl, const uint64_t counts[2][16]) {
    if (!tbl || !counts) return -1;
    memset(tbl, 0, sizeof(*tbl));
    for (int eh = 0; eh < 2; eh++) {
        uint64_t cu[16];
        for (int s = 0; s < 16; s++) cu[s] = (s == 8) ? 0ULL : (counts[eh][s] ? counts[eh][s] : 1ULL);
        if (sfc_norm_freq_kl(cu, 16U, 1024U, 1U, tbl->freq[eh]) != 0) return -2;
        uint32_t cum = 0;
        for (uint32_t s = 0; s < 16U; s++) {
            tbl->cum[eh][s] = (uint16_t)cum;
            uint32_t kv = ((uint32_t)(uint8_t)SFC_MX4_KVALS[s]) << 24;
            for (uint32_t b = 0; b < tbl->freq[eh][s]; b++) {
                uint32_t slot = cum + b;
                tbl->lut[(size_t)eh * 1024U + slot] = kv | ((uint32_t)tbl->freq[eh][s] << 10) | b;
            }
            cum += tbl->freq[eh][s];
        }
        if (cum != 1024U) return -3;
    }
    return 0;
}

size_t sfc_mx4_rans_stream_bound(size_t n_rows, size_t n_cols) {
    size_t n_grp = (n_rows + 63U) / 64U;
    size_t max_u16 = (n_cols * 8U + 15U) / 16U + 16U;
    return n_grp * 64U * max_u16 + 512U;
}

int sfc_mx4_rans_pack_w1(const sfc_mx4_rans_tbl_t *tbl,
                         const uint8_t *nib, const uint8_t *scales,
                         size_t n_rows, size_t n_blocks, uint8_t base_e8m0,
                         const uint16_t *orig_col_map,
                         uint32_t *init_st_out, uint16_t *orig_col_out,
                         uint32_t *grp_base_out,
                         uint16_t *stream_out, size_t cap_u16, size_t *u16_out,
                         uint32_t *sort_order_out) {
    size_t n_cols = n_blocks * 32U;
    size_t n_grp = (n_rows + 63U) / 64U;
    size_t max_u16 = n_cols + 16U;
    uint16_t *arena = (uint16_t *)malloc(n_rows * max_u16 * sizeof(uint16_t));
    size_t *row_off = (size_t *)malloc(n_rows * sizeof(size_t));
    uint32_t *all_st = (uint32_t *)malloc(n_rows * sizeof(uint32_t));
    row_len_item_t *rlens = (row_len_item_t *)malloc(n_rows * sizeof(row_len_item_t));
    uint16_t *tmp_rev = (uint16_t *)malloc(max_u16 * sizeof(uint16_t));
    if (!arena || !row_off || !all_st || !rlens || !tmp_rev) {
        free(arena); free(row_off); free(all_st); free(rlens); free(tmp_rev); return -1;
    }
    size_t alen = 0;
    int rc = 0;
    for (size_t r = 0; r < n_rows && rc == 0; r++) {
        uint32_t x = RANS_LMIN;
        u16_revbuf_t rb = {tmp_rev, 0, max_u16};
        for (size_t b = n_blocks; b > 0 && rc == 0; b--) {
            size_t bi = b - 1U;
            int eh = (scales[r * n_blocks + bi] > base_e8m0) ? 1 : 0;
            const uint8_t *p = nib + (r * n_blocks + bi) * 32U;
            for (int j = 31; j >= 0 && rc == 0; j--) {
                uint8_t s = sfc_canon_nib(p[j]);
                if (rans_put_sym(&x, tbl->freq[eh][s], tbl->cum[eh][s], 10U, &rb) != 0) rc = -2;
            }
        }
        all_st[r] = x;
        row_off[r] = alen;
        for (size_t i = 0; i < rb.len; i++) arena[alen + i] = rb.data[rb.len - 1U - i];
        alen += rb.len;
        rlens[r].row_idx = (uint32_t)r;
        rlens[r].n_words = (uint32_t)rb.len;
    }
    if (rc == 0) {
        qsort(rlens, n_rows, sizeof(row_len_item_t), cmp_row_len_desc);
        size_t cur = 0;
        for (size_t g = 0; g < n_grp && rc == 0; g++) {
            size_t r0 = g * 64U;
            size_t r1 = (r0 + 64U < n_rows) ? (r0 + 64U) : n_rows;
            uint32_t ml = 0;
            for (size_t i = r0; i < r1; i++) if (rlens[i].n_words > ml) ml = rlens[i].n_words;
            size_t tw = (size_t)ml * 64U;
            if (cur + tw + 256U > cap_u16) { rc = -3; break; }
            grp_base_out[g] = (uint32_t)cur;
            uint16_t *tile = stream_out + cur;
            memset(tile, 0, tw * sizeof(uint16_t));
            for (size_t i = r0; i < r1; i++) {
                size_t l = i - r0;
                uint32_t orig_r = rlens[i].row_idx;
                init_st_out[i] = all_st[orig_r];
                orig_col_out[i] = orig_col_map ? orig_col_map[orig_r] : (uint16_t)orig_r;
                if (sort_order_out) sort_order_out[i] = orig_r;
                const uint16_t *sw = arena + row_off[orig_r];
                for (uint32_t wi = 0; wi < rlens[i].n_words; wi++) tile[(size_t)wi * 64U + l] = sw[wi];
            }
            cur += tw;
        }
        if (rc == 0) {
            memset(stream_out + cur, 0, 256U * sizeof(uint16_t));
            *u16_out = cur + 256U;
        }
    }
    free(arena); free(row_off); free(all_st); free(rlens); free(tmp_rev);
    return rc;
}

static inline uint8_t kval_to_nib(int8_t kv) {
    for (uint8_t s = 0; s < 16U; s++) {
        if (s != 8U && SFC_MX4_KVALS[s] == kv) return s;
    }
    return 0U;
}

int sfc_mx4_rans_decode_w1(const sfc_mx4_rans_tbl_t *tbl,
                           size_t n_rows, size_t n_blocks, uint8_t base_e8m0,
                           const uint8_t *scales_sorted,
                           const uint32_t *init_st, const uint32_t *grp_base,
                           const uint16_t *stream, size_t stream_u16,
                           uint8_t *nib_out) {
    for (size_t i = 0; i < n_rows; i++) {
        size_t g = i >> 6;
        size_t l = i & 63U;
        uint32_t x = init_st[i];
        size_t pos = (size_t)grp_base[g] + l;
        for (size_t b = 0; b < n_blocks; b++) {
            size_t bkt = (scales_sorted[i * n_blocks + b] > base_e8m0) ? 1024U : 0U;
            uint8_t *dst = nib_out + (i * n_blocks + b) * 32U;
            for (size_t j = 0; j < 32U; j++) {
                uint32_t e = tbl->lut[bkt + (x & 1023U)];
                uint32_t bias = e & 1023U;
                uint32_t fr = (e >> 10) & 1023U;
                int8_t kv = (int8_t)((int32_t)e >> 24);
                x = fr * (x >> 10) + bias;
                if (x < RANS_LMIN) {
                    uint16_t w16 = (pos < stream_u16) ? stream[pos] : 0U;
                    pos += 64U;
                    x = (x << 16) | (uint32_t)w16;
                }
                dst[j] = kval_to_nib(kv);
            }
        }
    }
    return 0;
}

int sfc_mx4_rans_pack_w2_rm(const sfc_mx4_rans_tbl_t *tbl,
                            const uint8_t *w2_nib, const uint8_t *w2_scales,
                            const uint16_t *alive_idx, uint16_t n_alive,
                            uint8_t base_e8m0, uint32_t ksplit,
                            uint32_t *init_st_out, uint16_t *orig_row_out,
                            uint32_t *grp_base_out,
                            uint16_t *stream_out, size_t cap_u16, size_t *u16_out) {
    if (ksplit == 0) ksplit = 1;
    size_t chunk = (n_alive + ksplit - 1U) / ksplit;
    size_t max_u16 = chunk + 16U;
    uint16_t *arena = (uint16_t *)malloc(768U * max_u16 * sizeof(uint16_t));
    uint32_t *all_st = (uint32_t *)malloc(768U * sizeof(uint32_t));
    row_len_item_t rlens[768];
    uint16_t *tmp_rev = (uint16_t *)malloc(max_u16 * sizeof(uint16_t));
    if (!arena || !all_st || !tmp_rev) { free(arena); free(all_st); free(tmp_rev); return -1; }
    size_t cur = 0;
    int rc = 0;
    for (uint32_t ks = 0; ks < ksplit && rc == 0; ks++) {
        size_t c0 = (size_t)ks * chunk;
        size_t c1 = c0 + chunk;
        if (c0 > n_alive) c0 = n_alive;
        if (c1 > n_alive) c1 = n_alive;
        for (size_t r = 0; r < 768U && rc == 0; r++) {
            const uint8_t *nr = w2_nib + r * n_alive;
            const uint8_t *sr = w2_scales + r * 128U;
            uint32_t x = RANS_LMIN;
            u16_revbuf_t rb = {tmp_rev, 0, max_u16};
            for (size_t c = c1; c > c0 && rc == 0; c--) {
                size_t ci = c - 1U;
                int eh = (sr[alive_idx[ci] >> 5] > base_e8m0) ? 1 : 0;
                uint8_t s = sfc_canon_nib(nr[ci]);
                if (rans_put_sym(&x, tbl->freq[eh][s], tbl->cum[eh][s], 10U, &rb) != 0) rc = -2;
            }
            all_st[r] = x;
            uint16_t *dst_r = arena + r * max_u16;
            for (size_t i = 0; i < rb.len; i++) dst_r[i] = rb.data[rb.len - 1U - i];
            rlens[r].row_idx = (uint32_t)r;
            rlens[r].n_words = (uint32_t)rb.len;
        }
        qsort(rlens, 768U, sizeof(row_len_item_t), cmp_row_len_desc);
        for (size_t g = 0; g < 12U && rc == 0; g++) {
            uint32_t ml = 0;
            for (size_t l = 0; l < 64U; l++) if (rlens[g * 64U + l].n_words > ml) ml = rlens[g * 64U + l].n_words;
            size_t tw = (size_t)ml * 64U;
            if (cur + tw + 256U > cap_u16) { rc = -3; break; }
            grp_base_out[(size_t)ks * 12U + g] = (uint32_t)cur;
            uint16_t *tile = stream_out + cur;
            memset(tile, 0, tw * sizeof(uint16_t));
            for (size_t l = 0; l < 64U; l++) {
                size_t ri = g * 64U + l;
                uint32_t orig_r = rlens[ri].row_idx;
                orig_row_out[(size_t)ks * 768U + ri] = (uint16_t)orig_r;
                init_st_out[(size_t)ks * 768U + ri] = all_st[orig_r];
                const uint16_t *sw = arena + (size_t)orig_r * max_u16;
                for (uint32_t wi = 0; wi < rlens[ri].n_words; wi++) tile[(size_t)wi * 64U + l] = sw[wi];
            }
            cur += tw;
        }
    }
    if (rc == 0) {
        memset(stream_out + cur, 0, 256U * sizeof(uint16_t));
        *u16_out = cur + 256U;
    }
    free(arena); free(all_st); free(tmp_rev);
    return rc;
}

int sfc_mx4_rans_decode_w2_rm(const sfc_mx4_rans_tbl_t *tbl,
                              const uint8_t *w2_scales,
                              const uint16_t *alive_idx, uint16_t n_alive,
                              uint8_t base_e8m0, uint32_t ksplit,
                              const uint32_t *init_st, const uint16_t *orig_row,
                              const uint32_t *grp_base,
                              const uint16_t *stream, size_t stream_u16,
                              uint8_t *w2_nib_out) {
    if (ksplit == 0) ksplit = 1;
    size_t chunk = (n_alive + ksplit - 1U) / ksplit;
    for (uint32_t ks = 0; ks < ksplit; ks++) {
        size_t c0 = (size_t)ks * chunk;
        size_t c1 = c0 + chunk;
        if (c0 > n_alive) c0 = n_alive;
        if (c1 > n_alive) c1 = n_alive;
        for (size_t r = 0; r < 768U; r++) {
            size_t g = r >> 6;
            size_t l = r & 63U;
            size_t orow = orig_row[(size_t)ks * 768U + r];
            const uint8_t *sr = w2_scales + orow * 128U;
            uint8_t *dst = w2_nib_out + orow * n_alive;
            uint32_t x = init_st[(size_t)ks * 768U + r];
            size_t pos = (size_t)grp_base[(size_t)ks * 12U + g] + l;
            for (size_t c = c0; c < c1; c++) {
                size_t bkt = (sr[alive_idx[c] >> 5] > base_e8m0) ? 1024U : 0U;
                uint32_t e = tbl->lut[bkt + (x & 1023U)];
                uint32_t bias = e & 1023U;
                uint32_t fr = (e >> 10) & 1023U;
                int8_t kv = (int8_t)((int32_t)e >> 24);
                x = fr * (x >> 10) + bias;
                if (x < RANS_LMIN) {
                    uint16_t w16 = (pos < stream_u16) ? stream[pos] : 0U;
                    pos += 64U;
                    x = (x << 16) | (uint32_t)w16;
                }
                dst[c] = kval_to_nib(kv);
            }
        }
    }
    return 0;
}

/* ==========================================================================
 * FAMILY 3A: BF16-HUF2X (Zero-State-Chain Canonical Huffman + 2-Sym Super-LUT)
 * ========================================================================== */

int sfc_bf16_huf_build(sfc_bf16_huf_tbl_t *tbl, const uint64_t counts[64]) {
    if (!tbl || !counts) return -1;
    memset(tbl, 0, sizeof(*tbl));
    uint64_t cu[61];
    for (uint32_t s = 0; s < 61U; s++) cu[s] = counts[s];
    if (cu[SFC_BF16_RANS_ESC] == 0) cu[SFC_BF16_RANS_ESC] = 1;
    if (sfc_build_huff_lens(cu, 61U, SFC_BF16_HUF_MAXLEN, tbl->len) != 0) return -2;
    build_canonical_rev_codes(tbl->len, 61U, SFC_BF16_HUF_MAXLEN, tbl->code_rev);

    /* Populate single_lut[2048] first */
    for (uint32_t s = 0; s < 61U; s++) {
        uint32_t l = tbl->len[s];
        if (l == 0) continue;
        uint32_t rev = tbl->code_rev[s];
        uint32_t step = 1U << l;
        uint16_t entry = (uint16_t)((s << 5) | ((s == SFC_BF16_RANS_ESC ? 1U : 0U) << 4) | l);
        for (uint32_t p = rev; p < 2048U; p += step) {
            tbl->single_lut[p] = entry;
        }
    }
    /* Populate 2-symbol super_lut[2048] */
    for (uint32_t p = 0; p < 2048U; p++) {
        uint16_t e0 = tbl->single_lut[p];
        uint32_t l0 = e0 & 15U;
        uint32_t esc0 = (e0 >> 4) & 1U;
        uint32_t s0 = (e0 >> 5) & 63U;
        uint32_t is_pair = 0;
        uint32_t s1 = 0;
        uint32_t tot_l = l0;
        if (!esc0 && l0 < 11U) {
            uint32_t rem = p >> l0;
            uint16_t e1 = tbl->single_lut[rem];
            uint32_t l1 = e1 & 15U;
            uint32_t esc1 = (e1 >> 4) & 1U;
            if (!esc1 && (l0 + l1) <= 11U) {
                is_pair = 1;
                s1 = (e1 >> 5) & 63U;
                tot_l = l0 + l1;
            }
        }
        tbl->super_lut[p] = (l0 << 27) | (s0 << 21) | (s1 << 12) | (s0 << 6) | (esc0 << 5) | (is_pair << 4) | tot_l;
    }
    return 0;
}

size_t sfc_bf16_huf_stream_bound(size_t n, size_t k) {
    size_t n_grp = (n + 63U) / 64U;
    size_t max_w = (k * 22U + 31U) / 32U + 8U;
    return n_grp * 64U * max_w + 256U;
}

int sfc_bf16_huf_pack(const sfc_bf16_huf_tbl_t *tbl, const uint16_t *w,
                      size_t n, size_t k, int shift_mode, const uint8_t *base_arr,
                      int sort_rows,
                      uint32_t *orig_row_out, uint32_t *grp_base_out,
                      uint32_t *stream_out, size_t cap_u32, size_t *words_out,
                      uint32_t *sm6_out, uint8_t *base_sorted_out) {
    if (!tbl || !w || !base_arr || !orig_row_out || !grp_base_out ||
        !stream_out || !words_out || !sm6_out) return -1;
    if (n == 0 || k == 0 || (k & 15U) != 0) return -2;

    const size_t n_grp = (n + 63U) / 64U;
    const size_t max_u32 = (k * 22U + 31U) / 32U + 4U;

    size_t arena_cap = n * ((k >> 3) + 8U);
    if (arena_cap < max_u32) arena_cap = max_u32;
    size_t arena_len = 0;
    uint32_t *arena = (uint32_t *)malloc(arena_cap * sizeof(uint32_t));
    size_t *row_off = (size_t *)malloc(n * sizeof(size_t));
    row_len_item_t *rlens = (row_len_item_t *)malloc(n * sizeof(row_len_item_t));
    uint32_t *tmp_u32 = (uint32_t *)malloc(max_u32 * sizeof(uint32_t));
    if (!arena || !row_off || !rlens || !tmp_u32) {
        free(arena); free(row_off); free(rlens); free(tmp_u32); return -3;
    }

    int rc = 0;
    for (size_t r = 0; r < n && rc == 0; r++) {
        const uint16_t *row = w + r * k;
        uint8_t rb = (shift_mode == SFC_SHIFT_CONST) ? base_arr[0]
                   : ((shift_mode == SFC_SHIFT_ROW) ? base_arr[r] : 0U);
        u32_bw_t bw;
        bw32_init(&bw, tmp_u32, max_u32);
        for (size_t c = 0; c < k && rc == 0; c++) {
            uint16_t v = row[c];
            uint8_t e = (uint8_t)((v >> 7) & 0xFFU);
            uint8_t m2 = (uint8_t)((v >> 5) & 3U);
            uint8_t b = (shift_mode == SFC_SHIFT_COL) ? base_arr[c] : rb;
            uint8_t de = (uint8_t)(e - b);
            uint8_t sym = bf16_rans_sym(de, m2);
            if (tbl->len[sym] == 0) sym = (uint8_t)SFC_BF16_RANS_ESC;
            if (bw32_put(&bw, tbl->code_rev[sym], tbl->len[sym]) != 0) rc = -4;
            if (rc == 0 && sym == SFC_BF16_RANS_ESC) {
                uint32_t raw10 = ((uint32_t)de << 2) | m2;
                if (bw32_put(&bw, raw10, 10U) != 0) rc = -4;
            }
        }
        if (rc == 0 && bw32_flush(&bw) != 0) rc = -4;
        if (rc != 0) break;

        if (arena_len + bw.len > arena_cap) {
            size_t nc = arena_cap * 2U;
            if (nc < arena_len + bw.len) nc = arena_len + bw.len;
            uint32_t *na = (uint32_t *)realloc(arena, nc * sizeof(uint32_t));
            if (!na) { rc = -5; break; }
            arena = na; arena_cap = nc;
        }
        row_off[r] = arena_len;
        memcpy(arena + arena_len, tmp_u32, bw.len * sizeof(uint32_t));
        arena_len += bw.len;
        rlens[r].row_idx = (uint32_t)r;
        rlens[r].n_words = (uint32_t)bw.len;
    }

    if (rc == 0) {
        if (sort_rows) qsort(rlens, n, sizeof(row_len_item_t), cmp_row_len_desc);
        if (base_sorted_out) {
            if (shift_mode == SFC_SHIFT_CONST) base_sorted_out[0] = base_arr[0];
            else if (shift_mode == SFC_SHIFT_COL) memcpy(base_sorted_out, base_arr, k);
            else for (size_t i = 0; i < n; i++) base_sorted_out[i] = base_arr[rlens[i].row_idx];
        }
        memset(sm6_out, 0, n_grp * (k >> 4) * 3U * 64U * sizeof(uint32_t));
        size_t cur = 0;
        for (size_t g = 0; g < n_grp && rc == 0; g++) {
            size_t r0 = g * 64U;
            size_t r1 = (r0 + 64U < n) ? (r0 + 64U) : n;
            uint32_t ml = 0;
            for (size_t i = r0; i < r1; i++) if (rlens[i].n_words > ml) ml = rlens[i].n_words;
            size_t tw = (size_t)ml * 64U;
            if (cur + tw + 128U > cap_u32) { rc = -6; break; }
            grp_base_out[g] = (uint32_t)cur;
            uint32_t *tile = stream_out + cur;
            memset(tile, 0, tw * sizeof(uint32_t));
            for (size_t i = r0; i < r1; i++) {
                size_t l = i - r0;
                uint32_t orig_r = rlens[i].row_idx;
                orig_row_out[i] = orig_r;
                const uint32_t *sw = arena + row_off[orig_r];
                for (uint32_t wi = 0; wi < rlens[i].n_words; wi++) tile[(size_t)wi * 64U + l] = sw[wi];
                pack_row_sm6(w + (size_t)orig_r * k, k, g, l, sm6_out);
            }
            cur += tw;
        }
        if (rc == 0) {
            memset(stream_out + cur, 0, 128U * sizeof(uint32_t));
            *words_out = cur + 128U;
        }
    }
    free(arena); free(row_off); free(rlens); free(tmp_u32);
    return rc;
}

int sfc_bf16_huf_decode(const sfc_bf16_huf_tbl_t *tbl, size_t n, size_t k,
                        int shift_mode, const uint8_t *base_sorted,
                        const uint32_t *orig_row, const uint32_t *grp_base,
                        const uint32_t *stream, size_t stream_u32,
                        const uint32_t *sm6, uint16_t *dst_bf16) {
    const size_t k16 = k >> 4;
    for (size_t i = 0; i < n; i++) {
        size_t g = i >> 6;
        size_t l = i & 63U;
        uint32_t orig_r = orig_row[i];
        uint16_t *dst = dst_bf16 + (size_t)orig_r * k;
        uint8_t rb = (shift_mode == SFC_SHIFT_CONST) ? base_sorted[0]
                   : ((shift_mode == SFC_SHIFT_ROW) ? base_sorted[i] : 0U);
        w64_br_t br;
        br_init(&br, stream, stream_u32, (size_t)grp_base[g] + l);
        br_refill(&br);
        br_refill(&br);

        /* Lockstep pair decode using 2-symbol super_lut! */
        for (size_t c = 0; c < k; c += 2U) {
            br_refill(&br);
            uint32_t e0 = tbl->super_lut[br.bb & 2047U];
            uint32_t tot_l = e0 & 15U;
            uint32_t is_pair = (e0 >> 4) & 1U;
            uint32_t is_esc = (e0 >> 5) & 1U;
            uint32_t s0 = (e0 >> 6) & 63U;
            br.bb >>= tot_l;
            br.ba -= tot_l;

            uint8_t de0, m20, de1, m21;
            if (is_pair) {
                uint32_t s1 = (e0 >> 12) & 63U;
                de0 = (uint8_t)((int)(s0 >> 2) + SFC_BF16_RANS_DMIN);
                m20 = (uint8_t)(s0 & 3U);
                de1 = (uint8_t)((int)(s1 >> 2) + SFC_BF16_RANS_DMIN);
                m21 = (uint8_t)(s1 & 3U);
            } else {
                if (is_esc) {
                    br_refill(&br);
                    uint32_t raw10 = (uint32_t)(br.bb & 0x3FFU);
                    br.bb >>= 10; br.ba -= 10;
                    de0 = (uint8_t)(raw10 >> 2);
                    m20 = (uint8_t)(raw10 & 3U);
                } else {
                    de0 = (uint8_t)((int)(s0 >> 2) + SFC_BF16_RANS_DMIN);
                    m20 = (uint8_t)(s0 & 3U);
                }
                br_refill(&br);
                uint16_t e1 = tbl->single_lut[br.bb & 2047U];
                uint32_t l1 = e1 & 15U;
                uint32_t esc1 = (e1 >> 4) & 1U;
                uint32_t s1 = (e1 >> 5) & 63U;
                br.bb >>= l1; br.ba -= l1;
                if (esc1) {
                    br_refill(&br);
                    uint32_t raw10 = (uint32_t)(br.bb & 0x3FFU);
                    br.bb >>= 10; br.ba -= 10;
                    de1 = (uint8_t)(raw10 >> 2);
                    m21 = (uint8_t)(raw10 & 3U);
                } else {
                    de1 = (uint8_t)((int)(s1 >> 2) + SFC_BF16_RANS_DMIN);
                    m21 = (uint8_t)(s1 & 3U);
                }
            }
            uint8_t b0 = (shift_mode == SFC_SHIFT_COL) ? base_sorted[c + 0U] : rb;
            uint8_t b1 = (shift_mode == SFC_SHIFT_COL) ? base_sorted[c + 1U] : rb;
            uint32_t a60 = unpack_sm6_at(sm6, k16, g, l, c + 0U);
            uint32_t a61 = unpack_sm6_at(sm6, k16, g, l, c + 1U);
            dst[c + 0U] = reconstruct_bf16_k2((uint8_t)(b0 + de0), m20, a60);
            dst[c + 1U] = reconstruct_bf16_k2((uint8_t)(b1 + de1), m21, a61);
        }
    }
    return 0;
}

/* ==========================================================================
 * FAMILY 3B: MX4-HUF-PAIR (Zero-State-Chain Paired-Magnitude Huffman + Inline Signs)
 * ========================================================================== */

void sfc_mx4_huf_pair_count(const uint8_t *nib, const uint8_t *scales,
                            size_t n_rows, size_t n_blocks, uint8_t base_e8m0,
                            int is_w2, const uint16_t *alive_idx, size_t n_alive,
                            int pair_mode, uint64_t counts_out[2][64]) {
    if (!is_w2) {
        for (size_t r = 0; r < n_rows; r++) {
            for (size_t b = 0; b < n_blocks; b++) {
                int eh = (scales[r * n_blocks + b] > base_e8m0) ? 1 : 0;
                const uint8_t *p = nib + (r * n_blocks + b) * 32U;
                for (size_t j = 0; j < 32U; j += 2U) {
                    uint8_t m0 = sfc_canon_nib(p[j]) & 7U;
                    uint8_t m1 = sfc_canon_nib(p[j + 1U]) & 7U;
                    counts_out[eh][(m0 << 3) | m1]++;
                }
            }
        }
    } else if (pair_mode == 1) {
        /* vertical pairs (r, r+1) within each alive column, matching
         * sfc_mx4_huf_pair_pack_w2_zskip exactly (eh from the even row's
         * block scale). pair_mode 0 keeps the historical horizontal
         * (c, c+1) layout that matches sfc_mx4_huf_pair_pack_w2_rm. */
        for (size_t c = 0; c < n_alive; c++) {
            uint32_t sb = (uint32_t)alive_idx[c] >> 5;
            for (size_t r = 0; r + 1U < 768U; r += 2U) {
                int eh = (scales[r * 128U + sb] > base_e8m0) ? 1 : 0;
                uint8_t m0 = sfc_canon_nib(nib[r * n_alive + c]) & 7U;
                uint8_t m1 = sfc_canon_nib(nib[(r + 1U) * n_alive + c]) & 7U;
                counts_out[eh][(m0 << 3) | m1]++;
            }
        }
    } else {
        size_t na2 = n_alive & ~1U;
        for (size_t r = 0; r < 768U; r++) {
            const uint8_t *nr = nib + r * n_alive;
            const uint8_t *sr = scales + r * 128U;
            for (size_t c = 0; c < na2; c += 2U) {
                int eh = (sr[alive_idx[c] >> 5] > base_e8m0) ? 1 : 0;
                uint8_t m0 = sfc_canon_nib(nr[c]) & 7U;
                uint8_t m1 = sfc_canon_nib(nr[c + 1U]) & 7U;
                counts_out[eh][(m0 << 3) | m1]++;
            }
        }
    }
}

int sfc_mx4_huf_pair_build(sfc_mx4_huf_pair_tbl_t *tbl, const uint64_t counts[2][64]) {
    if (!tbl || !counts) return -1;
    memset(tbl, 0, sizeof(*tbl));
    for (int eh = 0; eh < 2; eh++) {
        uint64_t cu[64];
        for (uint32_t s = 0; s < 64U; s++) cu[s] = counts[eh][s] ? counts[eh][s] : 1ULL;
        if (sfc_build_huff_lens(cu, 64U, SFC_MX4_HUF_MAXLEN, tbl->len[eh]) != 0) return -2;
        build_canonical_rev_codes(tbl->len[eh], 64U, SFC_MX4_HUF_MAXLEN, tbl->code_rev[eh]);
        for (uint32_t s = 0; s < 64U; s++) {
            uint32_t l = tbl->len[eh][s];
            uint32_t m0 = (s >> 3) & 7U;
            uint32_t m1 = s & 7U;
            uint32_t nz0 = (m0 != 0U) ? 1U : 0U;
            uint32_t nz1 = (m1 != 0U) ? 1U : 0U;
            uint32_t tot = l + nz0 + nz1; /* 2..12 */
            uint16_t entry = (uint16_t)((tot << 12) | (nz1 << 11) | (nz0 << 10) | (m1 << 7) | (m0 << 4) | l);
            uint32_t step = 1U << l;
            for (uint32_t p = tbl->code_rev[eh][s]; p < 1024U; p += step) {
                tbl->lut[(size_t)eh * 1024U + p] = entry;
            }
        }
    }
    return 0;
}

size_t sfc_mx4_huf_pair_stream_bound(size_t n_rows, size_t n_cols) {
    size_t n_grp = (n_rows + 63U) / 64U;
    size_t max_u16 = (n_cols * 7U + 15U) / 16U + 16U;
    return n_grp * 64U * max_u16 + 512U;
}

static inline int huf_pair_put(const sfc_mx4_huf_pair_tbl_t *tbl, int eh,
                               uint8_t n0, uint8_t n1, u32_bw_t *bw) {
    n0 = sfc_canon_nib(n0);
    n1 = sfc_canon_nib(n1);
    uint8_t m0 = n0 & 7U, s0 = (n0 >> 3) & 1U;
    uint8_t m1 = n1 & 7U, s1 = (n1 >> 3) & 1U;
    uint32_t sym = ((uint32_t)m0 << 3) | m1;
    if (bw32_put(bw, tbl->code_rev[eh][sym], tbl->len[eh][sym]) != 0) return -1;
    if (m0 != 0U) { if (bw32_put(bw, s0, 1U) != 0) return -1; }
    if (m1 != 0U) { if (bw32_put(bw, s1, 1U) != 0) return -1; }
    return 0;
}

static inline void huf_pair_get(const sfc_mx4_huf_pair_tbl_t *tbl, int eh,
                                w64_br_t *br, uint8_t *n0_out, uint8_t *n1_out) {
    br_refill(br);
    uint16_t e = tbl->lut[(size_t)eh * 1024U + (size_t)(br->bb & 1023U)];
    uint32_t clen = e & 15U;
    uint32_t m0 = (e >> 4) & 7U;
    uint32_t m1 = (e >> 7) & 7U;
    uint32_t nz0 = (e >> 10) & 1U;
    uint32_t nz1 = (e >> 11) & 1U;
    uint32_t tot = (e >> 12) & 15U;
    uint32_t sraw = (uint32_t)(br->bb >> clen);
    uint32_t s0 = (sraw & 1U) & nz0;
    uint32_t s1 = ((sraw >> nz0) & 1U) & nz1;
    br->bb >>= tot;
    br->ba -= tot;
    *n0_out = (uint8_t)((s0 << 3) | m0);
    *n1_out = (uint8_t)((s1 << 3) | m1);
}

int sfc_mx4_huf_pair_pack_w1(const sfc_mx4_huf_pair_tbl_t *tbl,
                             const uint8_t *nib, const uint8_t *scales,
                             size_t n_rows, size_t n_blocks, uint8_t base_e8m0,
                             const uint16_t *orig_col_map,
                             uint16_t *orig_col_out, uint32_t *grp_base_out,
                             uint16_t *stream_out, size_t cap_u16, size_t *u16_out,
                             uint32_t *sort_order_out) {
    size_t n_cols = n_blocks * 32U;
    size_t n_grp = (n_rows + 63U) / 64U;
    size_t max_u16 = (n_cols * 7U + 15U) / 16U + 8U;
    size_t max_u32 = (max_u16 + 1U) >> 1;
    uint16_t *arena = (uint16_t *)malloc(n_rows * max_u16 * sizeof(uint16_t));
    size_t *row_off = (size_t *)malloc(n_rows * sizeof(size_t));
    row_len_item_t *rlens = (row_len_item_t *)malloc(n_rows * sizeof(row_len_item_t));
    uint32_t *tmp32 = (uint32_t *)malloc(max_u32 * sizeof(uint32_t));
    if (!arena || !row_off || !rlens || !tmp32) { free(arena); free(row_off); free(rlens); free(tmp32); return -1; }
    size_t alen = 0;
    int rc = 0;
    for (size_t r = 0; r < n_rows && rc == 0; r++) {
        u32_bw_t bw;
        bw32_init(&bw, tmp32, max_u32);
        for (size_t b = 0; b < n_blocks && rc == 0; b++) {
            int eh = (scales[r * n_blocks + b] > base_e8m0) ? 1 : 0;
            const uint8_t *p = nib + (r * n_blocks + b) * 32U;
            for (size_t j = 0; j < 32U && rc == 0; j += 2U) {
                if (huf_pair_put(tbl, eh, p[j], p[j + 1U], &bw) != 0) rc = -2;
            }
        }
        uint16_t *dst16 = arena + alen;
        size_t nu16 = bw.len * 2U;
        for (size_t wi = 0; wi < bw.len; wi++) {
            dst16[wi * 2U + 0] = (uint16_t)(tmp32[wi] & 0xFFFFU);
            dst16[wi * 2U + 1] = (uint16_t)(tmp32[wi] >> 16);
        }
        if (bw.ba > 0U) {
            dst16[nu16++] = (uint16_t)(bw.bb & 0xFFFFU);
            if (bw.ba > 16U) dst16[nu16++] = (uint16_t)((bw.bb >> 16) & 0xFFFFU);
        }
        row_off[r] = alen;
        alen += nu16;
        rlens[r].row_idx = (uint32_t)r;
        rlens[r].n_words = (uint32_t)nu16;
    }
    if (rc == 0) {
        qsort(rlens, n_rows, sizeof(row_len_item_t), cmp_row_len_desc);
        size_t cur = 0;
        for (size_t g = 0; g < n_grp && rc == 0; g++) {
            size_t r0 = g * 64U;
            size_t r1 = (r0 + 64U < n_rows) ? (r0 + 64U) : n_rows;
            uint32_t ml = 0;
            for (size_t i = r0; i < r1; i++) if (rlens[i].n_words > ml) ml = rlens[i].n_words;
            size_t tw = (size_t)ml * 64U;
            if (cur + tw + 256U > cap_u16) { rc = -3; break; }
            grp_base_out[g] = (uint32_t)cur;
            uint16_t *tile = stream_out + cur;
            memset(tile, 0, tw * sizeof(uint16_t));
            for (size_t i = r0; i < r1; i++) {
                size_t l = i - r0;
                uint32_t orig_r = rlens[i].row_idx;
                orig_col_out[i] = orig_col_map ? orig_col_map[orig_r] : (uint16_t)orig_r;
                if (sort_order_out) sort_order_out[i] = orig_r;
                const uint16_t *sw = arena + row_off[orig_r];
                for (uint32_t wi = 0; wi < rlens[i].n_words; wi++) tile[(size_t)wi * 64U + l] = sw[wi];
            }
            cur += tw;
        }
        if (rc == 0) {
            memset(stream_out + cur, 0, 256U * sizeof(uint16_t));
            *u16_out = cur + 256U;
        }
    }
    free(arena); free(row_off); free(rlens); free(tmp32);
    return rc;
}

int sfc_mx4_huf_pair_decode_w1(const sfc_mx4_huf_pair_tbl_t *tbl,
                               size_t n_rows, size_t n_blocks, uint8_t base_e8m0,
                               const uint8_t *scales_sorted,
                               const uint32_t *grp_base,
                               const uint16_t *stream, size_t stream_u16,
                               uint8_t *nib_out) {
    for (size_t i = 0; i < n_rows; i++) {
        size_t g = i >> 6;
        size_t l = i & 63U;
        size_t pos = (size_t)grp_base[g] + l;
        uint64_t bb = 0;
        uint32_t ba = 0;
        for (size_t b = 0; b < n_blocks; b++) {
            int eh = (scales_sorted[i * n_blocks + b] > base_e8m0) ? 1 : 0;
            uint8_t *dst = nib_out + (i * n_blocks + b) * 32U;
            for (size_t j = 0; j < 32U; j += 2U) {
                while (ba < 16U) {
                    uint16_t w16 = (pos < stream_u16) ? stream[pos] : 0U;
                    pos += 64U;
                    bb |= ((uint64_t)w16) << ba;
                    ba += 16U;
                }
                uint16_t e = tbl->lut[(size_t)eh * 1024U + (size_t)(bb & 1023U)];
                uint32_t clen = e & 15U;
                uint32_t m0 = (e >> 4) & 7U;
                uint32_t m1 = (e >> 7) & 7U;
                uint32_t nz0 = (e >> 10) & 1U;
                uint32_t nz1 = (e >> 11) & 1U;
                uint32_t tot = (e >> 12) & 15U;
                uint32_t sraw = (uint32_t)(bb >> clen);
                uint32_t s0 = (sraw & 1U) & nz0;
                uint32_t s1 = ((sraw >> nz0) & 1U) & nz1;
                bb >>= tot;
                ba -= tot;
                dst[j] = (uint8_t)((s0 << 3) | m0);
                dst[j + 1U] = (uint8_t)((s1 << 3) | m1);
            }
        }
    }
    return 0;
}

int sfc_mx4_huf_pair_pack_w2_rm(const sfc_mx4_huf_pair_tbl_t *tbl,
                                const uint8_t *w2_nib, const uint8_t *w2_scales,
                                const uint16_t *alive_idx, uint16_t n_alive,
                                uint8_t base_e8m0, uint32_t ksplit,
                                uint16_t *orig_row_out, uint32_t *grp_base_out,
                                uint16_t *stream_out, size_t cap_u16, size_t *u16_out) {
    if (ksplit == 0) ksplit = 1;
    size_t chunk = ((n_alive + ksplit - 1U) / ksplit + 1U) & ~1U;
    size_t max_u16 = (chunk * 7U + 15U) / 16U + 8U;
    size_t max_u32 = (max_u16 + 1U) >> 1;
    uint16_t *arena = (uint16_t *)malloc(768U * max_u16 * sizeof(uint16_t));
    uint32_t *tmp32 = (uint32_t *)malloc(max_u32 * sizeof(uint32_t));
    row_len_item_t rlens[768];
    if (!arena || !tmp32) { free(arena); free(tmp32); return -1; }
    size_t cur = 0;
    int rc = 0;
    for (uint32_t ks = 0; ks < ksplit && rc == 0; ks++) {
        size_t c0 = (size_t)ks * chunk;
        size_t c1 = c0 + chunk;
        if (c0 > n_alive) c0 = n_alive;
        if (c1 > n_alive) c1 = n_alive;
        for (size_t r = 0; r < 768U && rc == 0; r++) {
            const uint8_t *nr = w2_nib + r * n_alive;
            const uint8_t *sr = w2_scales + r * 128U;
            u32_bw_t bw;
            bw32_init(&bw, tmp32, max_u32);
            for (size_t c = c0; c < c1 && rc == 0; c += 2U) {
                int eh = (sr[alive_idx[c] >> 5] > base_e8m0) ? 1 : 0;
                uint8_t n0 = nr[c];
                uint8_t n1 = (c + 1U < c1) ? nr[c + 1U] : 0U;
                if (huf_pair_put(tbl, eh, n0, n1, &bw) != 0) rc = -2;
            }
            uint16_t *dst16 = arena + r * max_u16;
            size_t nu16 = bw.len * 2U;
            for (size_t wi = 0; wi < bw.len; wi++) {
                dst16[wi * 2U + 0] = (uint16_t)(tmp32[wi] & 0xFFFFU);
                dst16[wi * 2U + 1] = (uint16_t)(tmp32[wi] >> 16);
            }
            if (bw.ba > 0U) {
                dst16[nu16++] = (uint16_t)(bw.bb & 0xFFFFU);
                if (bw.ba > 16U) dst16[nu16++] = (uint16_t)((bw.bb >> 16) & 0xFFFFU);
            }
            rlens[r].row_idx = (uint32_t)r;
            rlens[r].n_words = (uint32_t)nu16;
        }
        qsort(rlens, 768U, sizeof(row_len_item_t), cmp_row_len_desc);
        for (size_t g = 0; g < 12U && rc == 0; g++) {
            uint32_t ml = 0;
            for (size_t l = 0; l < 64U; l++) if (rlens[g * 64U + l].n_words > ml) ml = rlens[g * 64U + l].n_words;
            /* Round ml to even u16 count so each lane stores contiguous u32 words (2 u16s) per 64-lane slab:
             * enables single 128B-coalesced global_load_b32 in wave32 (+1 B/row avg, same u16 API)! */
            if (ml & 1U) ml++;
            size_t tw = (size_t)ml * 64U;
            if (cur + tw + 256U > cap_u16) { rc = -3; break; }
            grp_base_out[(size_t)ks * 12U + g] = (uint32_t)cur;
            uint16_t *tile = stream_out + cur;
            memset(tile, 0, tw * sizeof(uint16_t));
            for (size_t l = 0; l < 64U; l++) {
                size_t ri = g * 64U + l;
                uint32_t orig_r = rlens[ri].row_idx;
                orig_row_out[(size_t)ks * 768U + ri] = (uint16_t)orig_r;
                const uint16_t *sw = arena + (size_t)orig_r * max_u16;
                uint32_t nw = rlens[ri].n_words;
                for (uint32_t wi = 0; wi < nw; wi++) {
                    size_t w32 = (size_t)(wi >> 1);
                    size_t half = (size_t)(wi & 1U);
                    tile[(w32 * 64U + l) * 2U + half] = sw[wi];
                }
            }
            cur += tw;
        }
    }
    if (rc == 0) {
        memset(stream_out + cur, 0, 256U * sizeof(uint16_t));
        *u16_out = cur + 256U;
    }
    free(arena); free(tmp32);
    return rc;
}

int sfc_mx4_huf_pair_decode_w2_rm(const sfc_mx4_huf_pair_tbl_t *tbl,
                                  const uint8_t *w2_scales,
                                  const uint16_t *alive_idx, uint16_t n_alive,
                                  uint8_t base_e8m0, uint32_t ksplit,
                                  const uint16_t *orig_row, const uint32_t *grp_base,
                                  const uint16_t *stream, size_t stream_u16,
                                  uint8_t *w2_nib_out) {
    if (ksplit == 0) ksplit = 1;
    size_t chunk = ((n_alive + ksplit - 1U) / ksplit + 1U) & ~1U;
    for (uint32_t ks = 0; ks < ksplit; ks++) {
        size_t c0 = (size_t)ks * chunk;
        size_t c1 = c0 + chunk;
        if (c0 > n_alive) c0 = n_alive;
        if (c1 > n_alive) c1 = n_alive;
        for (size_t r = 0; r < 768U; r++) {
            size_t g = r >> 6;
            size_t l = r & 63U;
            size_t orow = orig_row[(size_t)ks * 768U + r];
            const uint8_t *sr = w2_scales + orow * 128U;
            uint8_t *dst = w2_nib_out + orow * n_alive;
            size_t pos32 = ((size_t)grp_base[(size_t)ks * 12U + g] >> 1) + l;
            uint64_t bb = 0;
            uint32_t ba = 0;
            for (size_t c = c0; c < c1; c += 2U) {
                if (ba < 32U) {
                    size_t u16_i = pos32 * 2U;
                    uint32_t lo = (u16_i < stream_u16) ? (uint32_t)stream[u16_i] : 0U;
                    uint32_t hi = (u16_i + 1U < stream_u16) ? (uint32_t)stream[u16_i + 1U] : 0U;
                    pos32 += 64U;
                    bb |= ((uint64_t)(lo | (hi << 16))) << ba;
                    ba += 32U;
                }
                int eh = (sr[alive_idx[c] >> 5] > base_e8m0) ? 1 : 0;
                uint16_t e = tbl->lut[(size_t)eh * 1024U + (size_t)(bb & 1023U)];
                uint32_t clen = e & 15U;
                uint32_t m0 = (e >> 4) & 7U;
                uint32_t m1 = (e >> 7) & 7U;
                uint32_t nz0 = (e >> 10) & 1U;
                uint32_t nz1 = (e >> 11) & 1U;
                uint32_t tot = (e >> 12) & 15U;
                uint32_t sraw = (uint32_t)(bb >> clen);
                uint32_t s0 = (sraw & 1U) & nz0;
                uint32_t s1 = ((sraw >> nz0) & 1U) & nz1;
                bb >>= tot;
                ba -= tot;
                dst[c] = (uint8_t)((s0 << 3) | m0);
                if (c + 1U < c1) dst[c + 1U] = (uint8_t)((s1 << 3) | m1);
            }
        }
    }
    return 0;
}

/* Column-contiguous ZSKIP w2 pack/decode (zero init state, 384 pair lookups per active col!) */
int sfc_mx4_huf_pair_pack_w2_zskip(const sfc_mx4_huf_pair_tbl_t *tbl,
                                   const uint8_t *w2_nib, const uint8_t *w2_scales,
                                   const uint16_t *alive_idx, uint16_t n_alive,
                                   uint8_t base_e8m0,
                                   uint32_t grp64_off_out[64],
                                   uint8_t col_u16len_out[4096],
                                   uint16_t *stream_out, size_t cap_u16, size_t *u16_out) {
    memset(grp64_off_out, 0, 64 * sizeof(uint32_t));
    memset(col_u16len_out, 0, 4096);
    int16_t col_to_alive[4096];
    for (int i = 0; i < 4096; i++) col_to_alive[i] = -1;
    for (uint16_t a = 0; a < n_alive; a++) col_to_alive[alive_idx[a]] = (int16_t)a;

    size_t cur = 0;
    uint32_t tmp32[256];
    for (uint32_t g = 0; g < 64U; g++) {
        grp64_off_out[g] = (uint32_t)cur;
        for (uint32_t k = 0; k < 64U; k++) {
            uint32_t orig_c = g * 64U + k;
            int16_t ai = col_to_alive[orig_c];
            if (ai < 0) continue;
            uint32_t sb = orig_c >> 5;
            u32_bw_t bw;
            bw32_init(&bw, tmp32, 256);
            for (size_t r = 0; r < 768U; r += 2U) {
                int eh = (w2_scales[r * 128U + sb] > base_e8m0) ? 1 : 0;
                uint8_t n0 = w2_nib[r * n_alive + (size_t)ai];
                uint8_t n1 = w2_nib[(r + 1U) * n_alive + (size_t)ai];
                if (huf_pair_put(tbl, eh, n0, n1, &bw) != 0) return -1;
            }
            /* Flush to u16 granularity (half-word!) */
            size_t n_u16 = bw.len * 2U;
            uint16_t *dst16 = stream_out + cur;
            if (cur + n_u16 + 4U > cap_u16) return -2;
            for (size_t wi = 0; wi < bw.len; wi++) {
                dst16[wi * 2U + 0] = (uint16_t)(tmp32[wi] & 0xFFFFU);
                dst16[wi * 2U + 1] = (uint16_t)(tmp32[wi] >> 16);
            }
            if (bw.ba > 0U) {
                dst16[n_u16++] = (uint16_t)(bw.bb & 0xFFFFU);
                if (bw.ba > 16U) dst16[n_u16++] = (uint16_t)((bw.bb >> 16) & 0xFFFFU);
            }
            if (n_u16 > 255U) return -3;
            col_u16len_out[orig_c] = (uint8_t)n_u16;
            cur += n_u16;
        }
    }
    if (cur + 4U > cap_u16) return -2;
    for (int z = 0; z < 4; z++) stream_out[cur + z] = 0;
    *u16_out = cur + 4U;
    return 0;
}

int sfc_mx4_huf_pair_decode_w2_zskip(const sfc_mx4_huf_pair_tbl_t *tbl,
                                     const uint8_t *w2_scales,
                                     const uint16_t *alive_idx, uint16_t n_alive,
                                     uint8_t base_e8m0,
                                     const uint32_t grp64_off[64],
                                     const uint8_t col_u16len[4096],
                                     const uint16_t *stream, size_t stream_u16,
                                     uint8_t *w2_nib_out) {
    int16_t col_to_alive[4096];
    for (int i = 0; i < 4096; i++) col_to_alive[i] = -1;
    for (uint16_t a = 0; a < n_alive; a++) col_to_alive[alive_idx[a]] = (int16_t)a;

    for (uint32_t g = 0; g < 64U; g++) {
        size_t pos = grp64_off[g];
        for (uint32_t k = 0; k < 64U; k++) {
            uint32_t orig_c = g * 64U + k;
            uint32_t ulen = col_u16len[orig_c];
            if (ulen == 0U) continue;
            int16_t ai = col_to_alive[orig_c];
            if (ai < 0) { pos += ulen; continue; }
            uint32_t sb = orig_c >> 5;
            size_t wp = pos;
            uint64_t bb = 0;
            uint32_t ba = 0;
            for (size_t r = 0; r < 768U; r += 2U) {
                while (ba < 16U) {
                    uint16_t w16 = (wp < stream_u16) ? stream[wp++] : 0U;
                    bb |= ((uint64_t)w16) << ba;
                    ba += 16U;
                }
                int eh = (w2_scales[r * 128U + sb] > base_e8m0) ? 1 : 0;
                uint16_t e = tbl->lut[(size_t)eh * 1024U + (size_t)(bb & 1023U)];
                uint32_t clen = e & 15U;
                uint32_t m0 = (e >> 4) & 7U;
                uint32_t m1 = (e >> 7) & 7U;
                uint32_t nz0 = (e >> 10) & 1U;
                uint32_t nz1 = (e >> 11) & 1U;
                uint32_t tot = (e >> 12) & 15U;
                uint32_t sraw = (uint32_t)(bb >> clen);
                uint32_t s0 = (sraw & 1U) & nz0;
                uint32_t s1 = ((sraw >> nz0) & 1U) & nz1;
                bb >>= tot;
                ba -= tot;
                w2_nib_out[r * n_alive + (size_t)ai] = (uint8_t)((s0 << 3) | m0);
                w2_nib_out[(r + 1U) * n_alive + (size_t)ai] = (uint8_t)((s1 << 3) | m1);
            }
            pos += ulen;
        }
    }
    return 0;
}

/* ==========================================================================
 * FAMILY 4A: BF16-BPL-K3-4W (4-Way Pipelined tANS11 + Conditional k=3 +
 *            exp==0 Direct Symbol + 5-bit sm5, exact 8 KiB LDS!)
 *   52 symbols in tlog=11 (L=2048):
 *     0..31  : de in {-1, 0, +1, +2} x m3 (0..7)  -> 0 extra bits!
 *     32..48 : de in {-18..-2} (unsplit m3)       -> 3 raw m3 bits (branchless!)
 *     49     : de == +3 (unsplit m3)              -> 3 raw m3 bits (branchless!)
 *     50     : exp == 0 (0.0/-0.0/subnormals!)    -> 3 raw m3 bits, is_abs_zero=1
 *     51     : ESC (all other de, <0.0004%!)      -> 11 raw bits ((de8<<3)|m3)
 * ========================================================================== */

static inline uint8_t bf16_bpl_sym(uint8_t exp_u8, uint8_t de_u8, uint8_t m3) {
    int8_t d = (int8_t)de_u8;
    if (d >= -1 && d <= 2) return (uint8_t)((d + 1) * 8 + (m3 & 7U)); /* 0..31 */
    if (d >= -18 && d <= -2) return (uint8_t)(32 + (d + 18));          /* 32..48 */
    if (d == 3) return 49U;                                            /* 49 */
    if (exp_u8 == 0U) return (uint8_t)SFC_BF16_BPL_ZERO;               /* 50 */
    return (uint8_t)SFC_BF16_BPL_ESC;                                  /* 51 */
}

static inline uint32_t floor_log2_u32(uint32_t v) {
    return 31U - (uint32_t)__builtin_clz(v);
}

void sfc_bf16_bpl_count(const uint16_t *w, size_t n, size_t k,
                        int shift_mode, const uint8_t *base_arr,
                        uint64_t counts_out[64]) {
    memset(counts_out, 0, 64 * sizeof(uint64_t));
    for (size_t r = 0; r < n; r++) {
        const uint16_t *row = w + r * k;
        uint8_t rb = (shift_mode == SFC_SHIFT_CONST) ? base_arr[0]
                   : ((shift_mode == SFC_SHIFT_ROW) ? base_arr[r] : 0U);
        for (size_t c = 0; c < k; c++) {
            uint16_t v = row[c];
            uint8_t e = (uint8_t)((v >> 7) & 0xFFU);
            uint8_t m3 = (uint8_t)((v >> 4) & 7U);
            uint8_t b = (shift_mode == SFC_SHIFT_COL) ? base_arr[c] : rb;
            counts_out[bf16_bpl_sym(e, (uint8_t)(e - b), m3)]++;
        }
    }
    if (counts_out[SFC_BF16_BPL_ESC] == 0) counts_out[SFC_BF16_BPL_ESC] = 1;
}

int sfc_bf16_bpl_build(sfc_bf16_bpl_tbl_t *tbl, const uint64_t counts[64]) {
    if (!tbl || !counts) return -1;
    memset(tbl, 0, sizeof(*tbl));
    uint64_t cu[SFC_BF16_BPL_ALPHA];
    for (uint32_t s = 0; s < SFC_BF16_BPL_ALPHA; s++) cu[s] = counts[s];
    if (cu[SFC_BF16_BPL_ESC] == 0) cu[SFC_BF16_BPL_ESC] = 1;
    if (sfc_norm_freq_kl(cu, SFC_BF16_BPL_ALPHA, SFC_BF16_BPL_L, 1U, tbl->freq) != 0) return -2;

    uint32_t cum = 0;
    for (uint32_t s = 0; s < SFC_BF16_BPL_ALPHA; s++) {
        tbl->cum[s] = (uint16_t)cum;
        if (tbl->freq[s] >= SFC_BF16_BPL_L) return -3;
        cum += tbl->freq[s];
    }
    if (cum != SFC_BF16_BPL_L) return -4;

    /* Standard FSE/tANS spread (step = L/2 + L/8 + 3 = 1283, coprime with 2048) */
    uint8_t slot_sym[SFC_BF16_BPL_L];
    uint32_t pos = 0;
    const uint32_t step = (SFC_BF16_BPL_L >> 1) + (SFC_BF16_BPL_L >> 3) + 3U;
    for (uint32_t s = 0; s < SFC_BF16_BPL_ALPHA; s++) {
        for (uint32_t k = 0; k < tbl->freq[s]; k++) {
            slot_sym[pos] = (uint8_t)s;
            pos = (pos + step) & (SFC_BF16_BPL_L - 1U);
        }
    }

    uint16_t next_k[SFC_BF16_BPL_ALPHA];
    memset(next_k, 0, sizeof(next_k));
    for (uint32_t slot = 0; slot < SFC_BF16_BPL_L; slot++) {
        uint32_t s = slot_sym[slot];
        uint32_t k = next_k[s]++;
        uint32_t f = tbl->freq[s];
        uint32_t y = f + k; /* y in [f .. 2f-1] */
        tbl->sym_slots[tbl->cum[s] + k] = (uint16_t)slot;

        uint32_t nb = (y >= SFC_BF16_BPL_L) ? 0U : (SFC_BF16_BPL_TLOG - floor_log2_u32(y));
        uint32_t base = (y << nb) - SFC_BF16_BPL_L;

        uint32_t em8 = 0;
        uint32_t is_raw = 0;
        uint32_t is_zero = 0;
        uint32_t is_esc = 0;
        if (s < 32U) {
            /* de = (s>>3) - 1 -> de + 18 = (s>>3) + 17 */
            uint32_t d_off = (s >> 3) + 17U;
            em8 = (d_off << 3) | (s & 7U);
        } else if (s <= 48U) {
            /* de = (s - 32) - 18 -> de + 18 = s - 32 (0..16) */
            em8 = (s - 32U) << 3;
            is_raw = 1U;
        } else if (s == 49U) {
            /* de = +3 -> de + 18 = 21 */
            em8 = 21U << 3;
            is_raw = 1U;
        } else if (s == SFC_BF16_BPL_ZERO) {
            em8 = 0U;
            is_raw = 1U;
            is_zero = 1U;
        } else {
            is_esc = 1U;
        }
        uint32_t nb_tot = nb + (is_raw ? 3U : 0U);
        tbl->lut[slot] = (is_esc << 31)
                       | (is_zero << 28)
                       | (is_raw << 27)
                       | ((em8 & 0xFFU) << 19)
                       | ((nb_tot & 15U) << 15)
                       | ((nb & 15U) << 11)
                       | (base & 2047U);
    }
    return 0;
}

static inline void bf16_bpl_tans11_enc(const sfc_bf16_bpl_tbl_t *tbl, uint16_t *stp,
                                       uint8_t sym, uint16_t *bits_out, uint8_t *nb_out) {
    uint32_t f = tbl->freq[sym];
    uint32_t X = (uint32_t)(*stp) + SFC_BF16_BPL_L; /* [2048..4095] */
    uint32_t nb = SFC_BF16_BPL_TLOG - floor_log2_u32(f);
    uint32_t y = X >> nb;
    if (y < f) {
        nb--;
        y = X >> nb;
    }
    *bits_out = (uint16_t)(X & ((1U << nb) - 1U));
    *nb_out = (uint8_t)nb;
    *stp = tbl->sym_slots[tbl->cum[sym] + (y - f)];
}

size_t sfc_bf16_bpl_stream_bound(size_t n, size_t k) {
    size_t n_grp = (n + 63U) / 64U;
    size_t max_w = (k * 26U + 31U) / 32U + 8U;
    return n_grp * 64U * max_w + 256U;
}

size_t sfc_bf16_bpl_sm5_u32_count(size_t n, size_t k) {
    size_t n_grp = (n + 63U) / 64U;
    return n_grp * (k >> 5) * 5U * 64U;
}

typedef struct bpl_bchunk {
    uint16_t val;
    uint8_t  nb;
} bpl_bchunk_t;

int sfc_bf16_bpl_pack(const sfc_bf16_bpl_tbl_t *tbl, const uint16_t *w,
                      size_t n, size_t k, int shift_mode, const uint8_t *base_arr,
                      int sort_rows,
                      uint32_t *init_st_out, uint32_t *orig_row_out,
                      uint32_t *grp_base_out,
                      uint32_t *stream_out, size_t cap_u32, size_t *words_out,
                      uint32_t *sm5_out, uint8_t *base_sorted_out) {
    if (!tbl || !w || !base_arr || !init_st_out || !orig_row_out ||
        !grp_base_out || !stream_out || !words_out || !sm5_out) return -1;
    if (n == 0 || k == 0 || (k & 31U) != 0) return -2;

    const size_t n_grp = (n + 63U) / 64U;
    const size_t max_u32 = (k * 26U + 31U) / 32U + 16U;
    const size_t stk_cap = k * 3U + 32U;

    size_t arena_cap = n * ((k >> 3) + 8U);
    if (arena_cap < max_u32) arena_cap = max_u32;
    size_t arena_len = 0;
    uint32_t *arena = (uint32_t *)malloc(arena_cap * sizeof(uint32_t));
    size_t *row_off = (size_t *)malloc(n * sizeof(size_t));
    uint32_t *all_st = (uint32_t *)malloc(n * 2U * sizeof(uint32_t));
    row_len_item_t *rlens = (row_len_item_t *)malloc(n * sizeof(row_len_item_t));
    bpl_bchunk_t *stk = (bpl_bchunk_t *)malloc(stk_cap * sizeof(bpl_bchunk_t));
    uint32_t *tmp_u32 = (uint32_t *)malloc(max_u32 * sizeof(uint32_t));
    if (!arena || !row_off || !all_st || !rlens || !stk || !tmp_u32) {
        free(arena); free(row_off); free(all_st); free(rlens); free(stk); free(tmp_u32);
        return -3;
    }

    int rc = 0;
    for (size_t r = 0; r < n && rc == 0; r++) {
        const uint16_t *row = w + r * k;
        uint8_t rb = (shift_mode == SFC_SHIFT_CONST) ? base_arr[0]
                   : ((shift_mode == SFC_SHIFT_ROW) ? base_arr[r] : 0U);
        uint16_t st[4] = {0, 0, 0, 0};
        size_t slen = 0;

        for (size_t c = k; c > 0; c -= 4U) {
            uint8_t syms[4], m3s[4], des[4];
            for (int lane = 0; lane < 4; lane++) {
                size_t col = c - 4U + (size_t)lane;
                uint16_t v = row[col];
                uint8_t e = (uint8_t)((v >> 7) & 0xFFU);
                uint8_t m3 = (uint8_t)((v >> 4) & 7U);
                uint8_t b = (shift_mode == SFC_SHIFT_COL) ? base_arr[col] : rb;
                uint8_t de = (uint8_t)(e - b);
                uint8_t sym = bf16_bpl_sym(e, de, m3);
                if (tbl->freq[sym] == 0) sym = (uint8_t)SFC_BF16_BPL_ESC;
                syms[lane] = sym;
                m3s[lane] = m3;
                des[lane] = de;
            }
            /* Exact reverse of decoder:
             * Decoder reads: (A) esc0..3 (11b), then (B) for lane 0..3: tans(nb), raw_m3(3b).
             * So push (B) lane 3..0 FIRST, then (A) lane 3..0 SECOND! */
            for (int lane = 3; lane >= 0; lane--) {
                uint8_t sym = syms[lane];
                if (sym >= 32U && sym <= SFC_BF16_BPL_ZERO) {
                    stk[slen].val = m3s[lane];
                    stk[slen].nb = 3U;
                    slen++;
                }
                uint16_t eb; uint8_t enb;
                bf16_bpl_tans11_enc(tbl, &st[lane], sym, &eb, &enb);
                if (enb > 0U) {
                    stk[slen].val = eb;
                    stk[slen].nb = enb;
                    slen++;
                }
            }
            for (int lane = 3; lane >= 0; lane--) {
                if (syms[lane] == SFC_BF16_BPL_ESC) {
                    stk[slen].val = (uint16_t)(((uint16_t)des[lane] << 3) | m3s[lane]);
                    stk[slen].nb = 11U;
                    slen++;
                }
            }
        }

        all_st[r * 2U + 0] = ((uint32_t)st[1] << 16) | (uint32_t)st[0];
        all_st[r * 2U + 1] = ((uint32_t)st[3] << 16) | (uint32_t)st[2];

        u32_bw_t bw;
        bw32_init(&bw, tmp_u32, max_u32);
        for (size_t p = slen; p > 0 && rc == 0; p--) {
            if (bw32_put(&bw, stk[p - 1U].val, stk[p - 1U].nb) != 0) rc = -4;
        }
        if (rc == 0 && bw32_flush(&bw) != 0) rc = -4;
        if (rc != 0) break;

        size_t nw = bw.len;
        if (arena_len + nw > arena_cap) {
            size_t nc = arena_cap * 2U;
            if (nc < arena_len + nw) nc = arena_len + nw;
            uint32_t *na = (uint32_t *)realloc(arena, nc * sizeof(uint32_t));
            if (!na) { rc = -5; break; }
            arena = na; arena_cap = nc;
        }
        row_off[r] = arena_len;
        memcpy(arena + arena_len, tmp_u32, nw * sizeof(uint32_t));
        arena_len += nw;
        rlens[r].row_idx = (uint32_t)r;
        rlens[r].n_words = (uint32_t)nw;
    }

    if (rc == 0) {
        if (sort_rows) qsort(rlens, n, sizeof(row_len_item_t), cmp_row_len_desc);
        if (base_sorted_out) {
            if (shift_mode == SFC_SHIFT_CONST) base_sorted_out[0] = base_arr[0];
            else if (shift_mode == SFC_SHIFT_COL) memcpy(base_sorted_out, base_arr, k);
            else for (size_t i = 0; i < n; i++) base_sorted_out[i] = base_arr[rlens[i].row_idx];
        }
        memset(sm5_out, 0, n_grp * (k >> 5) * 5U * 64U * sizeof(uint32_t));
        size_t cur = 0;
        for (size_t g = 0; g < n_grp && rc == 0; g++) {
            size_t r0 = g * 64U;
            size_t r1 = (r0 + 64U < n) ? (r0 + 64U) : n;
            uint32_t ml = 0;
            for (size_t i = r0; i < r1; i++) if (rlens[i].n_words > ml) ml = rlens[i].n_words;
            size_t tw = (size_t)ml * 64U;
            if (cur + tw + 128U > cap_u32) { rc = -6; break; }
            grp_base_out[g] = (uint32_t)cur;
            uint32_t *tile = stream_out + cur;
            memset(tile, 0, tw * sizeof(uint32_t));
            for (size_t i = r0; i < r1; i++) {
                size_t l = i - r0;
                uint32_t orig_r = rlens[i].row_idx;
                init_st_out[i * 2U + 0] = all_st[orig_r * 2U + 0];
                init_st_out[i * 2U + 1] = all_st[orig_r * 2U + 1];
                orig_row_out[i] = orig_r;
                const uint32_t *sw = arena + row_off[orig_r];
                for (uint32_t wi = 0; wi < rlens[i].n_words; wi++) tile[(size_t)wi * 64U + l] = sw[wi];
                pack_row_sm5(w + (size_t)orig_r * k, k, g, l, sm5_out);
            }
            cur += tw;
        }
        if (rc == 0) {
            memset(stream_out + cur, 0, 128U * sizeof(uint32_t));
            *words_out = cur + 128U;
        }
    }
    free(arena); free(row_off); free(all_st); free(rlens); free(stk); free(tmp_u32);
    return rc;
}

int sfc_bf16_bpl_decode(const sfc_bf16_bpl_tbl_t *tbl, size_t n, size_t k,
                        int shift_mode, const uint8_t *base_sorted,
                        const uint32_t *init_st, const uint32_t *orig_row,
                        const uint32_t *grp_base,
                        const uint32_t *stream, size_t stream_u32,
                        const uint32_t *sm5, uint16_t *dst_bf16) {
    const size_t k32 = k >> 5;
    for (size_t i = 0; i < n; i++) {
        size_t g = i >> 6;
        size_t l = i & 63U;
        uint32_t orig_r = orig_row[i];
        uint16_t *dst = dst_bf16 + (size_t)orig_r * k;
        uint8_t rb = (shift_mode == SFC_SHIFT_CONST) ? base_sorted[0]
                   : ((shift_mode == SFC_SHIFT_ROW) ? base_sorted[i] : 0U);
        uint32_t p01 = init_st[i * 2U + 0];
        uint32_t p23 = init_st[i * 2U + 1];
        uint32_t st[4] = {p01 & 2047U, (p01 >> 16) & 2047U, p23 & 2047U, (p23 >> 16) & 2047U};
        size_t pos = (size_t)grp_base[g] + l;
        uint64_t bb = 0;
        uint32_t ba = 0;

        for (size_t c = 0; c < k; c += 4U) {
            uint32_t e[4] = {tbl->lut[st[0]], tbl->lut[st[1]], tbl->lut[st[2]], tbl->lut[st[3]]};
            uint32_t esc_raw[4] = {0, 0, 0, 0};
            for (int lane = 0; lane < 4; lane++) {
                if ((int32_t)e[lane] < 0) {
                    if (ba < 16U) {
                        uint32_t w32 = (pos < stream_u32) ? stream[pos] : 0U;
                        pos += 64U;
                        bb |= ((uint64_t)w32) << ba;
                        ba += 32U;
                    }
                    esc_raw[lane] = (uint32_t)(bb & 0x7FFU);
                    bb >>= 11;
                    ba -= 11U;
                }
            }
            for (int lane = 0; lane < 4; lane++) {
                if (ba < 16U) {
                    uint32_t w32 = (pos < stream_u32) ? stream[pos] : 0U;
                    pos += 64U;
                    bb |= ((uint64_t)w32) << ba;
                    ba += 32U;
                }
                uint32_t el = e[lane];
                uint32_t base = el & 2047U;
                uint32_t nb = (el >> 11) & 15U;
                uint32_t nb_tot = (el >> 15) & 15U;
                uint32_t em8 = (el >> 19) & 0xFFU;
                uint32_t is_raw = (el >> 27) & 1U;
                uint32_t is_zero = (el >> 28) & 1U;

                uint32_t k_t = (uint32_t)(bb & ((1ULL << nb) - 1ULL));
                st[lane] = base + k_t;
                uint32_t m3_raw = is_raw ? (uint32_t)((bb >> nb) & 7U) : 0U;
                bb >>= nb_tot;
                ba -= nb_tot;

                uint8_t b = (shift_mode == SFC_SHIFT_COL) ? base_sorted[c + (size_t)lane] : rb;
                uint8_t exp_u8, m3;
                if ((int32_t)el < 0) {
                    exp_u8 = (uint8_t)(b + (uint8_t)(esc_raw[lane] >> 3));
                    m3 = (uint8_t)(esc_raw[lane] & 7U);
                } else if (is_zero) {
                    exp_u8 = 0U;
                    m3 = (uint8_t)m3_raw;
                } else {
                    uint32_t em_full = em8 | m3_raw;
                    exp_u8 = (uint8_t)(b + (uint8_t)((int)(em_full >> 3) - 18));
                    m3 = (uint8_t)(em_full & 7U);
                }
                uint32_t a5 = unpack_sm5_at(sm5, k32, g, l, c + (size_t)lane);
                dst[c + (size_t)lane] = reconstruct_bf16_k3(exp_u8, m3, a5);
            }
        }
    }
    return 0;
}

/* ==========================================================================
 * FAMILY 4B (PRODUCTION CHAMPION): BF16-SHK2-4W
 *   4-Way Pipelined tANS11 + Precomputed 11-bit Mask + Bitplane-Split sm6
 *   63 direct symbols (de in [-12..+3] x m2, minus (+3,3)) + sym 63 = ESC!
 * ========================================================================== */

static inline uint8_t bf16_shk2_sym(uint8_t de_u8, uint8_t m2) {
    int8_t d = (int8_t)de_u8;
    if (d >= -12 && d <= 3) {
        uint8_t s = (uint8_t)((d + 12) * 4 + (m2 & 3U));
        return (s == 63U) ? (uint8_t)SFC_BF16_SHK2_ESC : s;
    }
    return (uint8_t)SFC_BF16_SHK2_ESC;
}

void sfc_bf16_shk2_count(const uint16_t *w, size_t n, size_t k,
                         int shift_mode, const uint8_t *base_arr,
                         uint64_t counts_out[64]) {
    memset(counts_out, 0, 64 * sizeof(uint64_t));
    for (size_t r = 0; r < n; r++) {
        const uint16_t *row = w + r * k;
        uint8_t rb = (shift_mode == SFC_SHIFT_CONST) ? base_arr[0]
                   : ((shift_mode == SFC_SHIFT_ROW) ? base_arr[r] : 0U);
        for (size_t c = 0; c < k; c++) {
            uint16_t v = row[c];
            uint8_t e = (uint8_t)((v >> 7) & 0xFFU);
            uint8_t m2 = (uint8_t)((v >> 5) & 3U);
            uint8_t b = (shift_mode == SFC_SHIFT_COL) ? base_arr[c] : rb;
            counts_out[bf16_shk2_sym((uint8_t)(e - b), m2)]++;
        }
    }
    if (counts_out[SFC_BF16_SHK2_ESC] == 0) counts_out[SFC_BF16_SHK2_ESC] = 1;
}

int sfc_bf16_shk2_build(sfc_bf16_shk2_tbl_t *tbl, const uint64_t counts[64]) {
    if (!tbl || !counts) return -1;
    memset(tbl, 0, sizeof(*tbl));
    uint64_t cu[SFC_BF16_SHK2_ALPHA];
    for (uint32_t s = 0; s < SFC_BF16_SHK2_ALPHA; s++) cu[s] = counts[s];
    if (cu[SFC_BF16_SHK2_ESC] == 0) cu[SFC_BF16_SHK2_ESC] = 1;
    if (sfc_norm_freq_kl(cu, SFC_BF16_SHK2_ALPHA, SFC_BF16_SHK2_L, 1U, tbl->freq) != 0) return -2;

    /* Clamp max freq <= L/2 (1024) so every slot has 1 <= nb <= 11 and 21 <= rsh=(32-nb) <= 31.
     * Real BF16 weight tensors have max freq < 400 (0.0000 b/wt impact). */
    for (uint32_t s = 0; s < SFC_BF16_SHK2_ALPHA; s++) {
        if (tbl->freq[s] > (SFC_BF16_SHK2_L >> 1)) {
            uint32_t excess = tbl->freq[s] - (SFC_BF16_SHK2_L >> 1);
            tbl->freq[s] = (SFC_BF16_SHK2_L >> 1);
            for (uint32_t t = 0; t < SFC_BF16_SHK2_ALPHA && excess > 0U; t++) {
                if (t != s && tbl->freq[t] < (SFC_BF16_SHK2_L >> 1)) {
                    uint32_t add = (SFC_BF16_SHK2_L >> 1) - tbl->freq[t];
                    if (add > excess) add = excess;
                    tbl->freq[t] += add;
                    excess -= add;
                }
            }
        }
    }

    uint32_t cum = 0;
    for (uint32_t s = 0; s < SFC_BF16_SHK2_ALPHA; s++) {
        tbl->cum[s] = (uint16_t)cum;
        if (tbl->freq[s] > (SFC_BF16_SHK2_L >> 1)) return -3;
        cum += tbl->freq[s];
    }
    if (cum != SFC_BF16_SHK2_L) return -4;

    uint8_t slot_sym[SFC_BF16_SHK2_L];
    uint32_t pos = 0;
    const uint32_t step = (SFC_BF16_SHK2_L >> 1) + (SFC_BF16_SHK2_L >> 3) + 3U;
    for (uint32_t s = 0; s < SFC_BF16_SHK2_ALPHA; s++) {
        for (uint32_t k = 0; k < tbl->freq[s]; k++) {
            slot_sym[pos] = (uint8_t)s;
            pos = (pos + step) & (SFC_BF16_SHK2_L - 1U);
        }
    }

    uint16_t next_k[SFC_BF16_SHK2_ALPHA];
    memset(next_k, 0, sizeof(next_k));
    for (uint32_t slot = 0; slot < SFC_BF16_SHK2_L; slot++) {
        uint32_t s = slot_sym[slot];
        uint32_t k = next_k[s]++;
        uint32_t f = tbl->freq[s];
        uint32_t y = f + k;
        tbl->sym_slots[tbl->cum[s] + k] = (uint16_t)slot;

        /* MSB-first 32-bit LUT packing:
         *   [4:0]   = rsh = 32 - nb (21..31 -> hardware v_lshrrev_b32(e, b0) extracts k in 1 op!)
         *   [15:5]  = base (0..2047)
         *   [19:16] = nb (1..11)
         *   [20]    = 0 (carry guard)
         *   [26:21] = sym (0..63 -> ALREADY aligned at bit 21, zero e>>5 shift!)
         *   [30:27] = 0 (headroom for rb_adj + sym<<21)
         *   [31]    = is_esc (1 iff sym == 63 -> sign-bit OR check!) */
        uint32_t nb = SFC_BF16_SHK2_TLOG - floor_log2_u32(y);
        uint32_t base = (y << nb) - SFC_BF16_SHK2_L;
        uint32_t rsh = 32U - nb;
        uint32_t is_esc = (s == SFC_BF16_SHK2_ESC) ? 1U : 0U;
        tbl->lut[slot] = (is_esc << 31)
                       | ((s & 63U) << 21)
                       | ((nb & 15U) << 16)
                       | ((base & 2047U) << 5)
                       | (rsh & 31U);
    }
    return 0;
}

static inline void bf16_shk2_tans11_enc(const sfc_bf16_shk2_tbl_t *tbl, uint16_t *stp,
                                        uint8_t sym, uint16_t *bits_out, uint8_t *nb_out) {
    uint32_t f = tbl->freq[sym];
    uint32_t X = (uint32_t)(*stp) + SFC_BF16_SHK2_L;
    uint32_t nb = SFC_BF16_SHK2_TLOG - floor_log2_u32(f);
    uint32_t y = X >> nb;
    if (y < f) {
        nb--;
        y = X >> nb;
    }
    *bits_out = (uint16_t)(X & ((1U << nb) - 1U));
    *nb_out = (uint8_t)nb;
    *stp = tbl->sym_slots[tbl->cum[sym] + (y - f)];
}

size_t sfc_bf16_shk2_stream_bound(size_t n, size_t k) {
    size_t n_grp = (n + 63U) / 64U;
    size_t max_w = (k * 22U + 31U) / 32U + 8U;
    return n_grp * 64U * max_w + 256U;
}

int sfc_bf16_shk2_pack(const sfc_bf16_shk2_tbl_t *tbl, const uint16_t *w,
                       size_t n, size_t k, int shift_mode, const uint8_t *base_arr,
                       int sort_rows,
                       uint16_t *init_st_out, uint32_t *orig_row_out,
                       uint32_t *grp_base_out,
                       uint32_t *stream_out, size_t cap_u32, size_t *words_out,
                       uint32_t *sm6_out, uint8_t *base_sorted_out) {
    if (!tbl || !w || !base_arr || !init_st_out || !orig_row_out ||
        !grp_base_out || !stream_out || !words_out || !sm6_out) return -1;
    if (n == 0 || k == 0 || (k & 15U) != 0) return -2;

    const size_t n_grp = (n + 63U) / 64U;
    const size_t max_u32 = (k * 22U + 31U) / 32U + 16U;
    const size_t stk_cap = k * 2U + 32U;

    size_t arena_cap = n * ((k >> 3) + 8U);
    if (arena_cap < max_u32) arena_cap = max_u32;
    size_t arena_len = 0;
    uint32_t *arena = (uint32_t *)malloc(arena_cap * sizeof(uint32_t));
    size_t *row_off = (size_t *)malloc(n * sizeof(size_t));
    uint16_t *all_st = (uint16_t *)malloc(n * 3U * sizeof(uint16_t));
    row_len_item_t *rlens = (row_len_item_t *)malloc(n * sizeof(row_len_item_t));
    bpl_bchunk_t *stk = (bpl_bchunk_t *)malloc(stk_cap * sizeof(bpl_bchunk_t));
    uint32_t *tmp_u32 = (uint32_t *)malloc(max_u32 * sizeof(uint32_t));
    if (!arena || !row_off || !all_st || !rlens || !stk || !tmp_u32) {
        free(arena); free(row_off); free(all_st); free(rlens); free(stk); free(tmp_u32);
        return -3;
    }

    int rc = 0;
    for (size_t r = 0; r < n && rc == 0; r++) {
        const uint16_t *row = w + r * k;
        uint8_t rb = (shift_mode == SFC_SHIFT_CONST) ? base_arr[0]
                   : ((shift_mode == SFC_SHIFT_ROW) ? base_arr[r] : 0U);
        uint16_t st[4] = {0, 0, 0, 0};
        size_t slen = 0;

        for (size_t c = k; c > 0; c -= 4U) {
            uint8_t syms[4], m2s[4], des[4];
            for (int lane = 0; lane < 4; lane++) {
                size_t col = c - 4U + (size_t)lane;
                uint16_t v = row[col];
                uint8_t e = (uint8_t)((v >> 7) & 0xFFU);
                uint8_t m2 = (uint8_t)((v >> 5) & 3U);
                uint8_t b = (shift_mode == SFC_SHIFT_COL) ? base_arr[col] : rb;
                uint8_t de = (uint8_t)(e - b);
                uint8_t sym = bf16_shk2_sym(de, m2);
                if (tbl->freq[sym] == 0) sym = (uint8_t)SFC_BF16_SHK2_ESC;
                syms[lane] = sym;
                m2s[lane] = m2;
                des[lane] = de;
            }
            /* Push escapes FIRST (lane 3..0), then tANS bits (lane 3..0), so in forward
             * decoder order (reverse pop) tANS bits (0..3) come FIRST, escapes (0..3) AFTER! */
            for (int lane = 3; lane >= 0; lane--) {
                if (syms[lane] == SFC_BF16_SHK2_ESC) {
                    stk[slen].val = (uint16_t)(((uint16_t)des[lane] << 2) | m2s[lane]);
                    stk[slen].nb = 10U;
                    slen++;
                }
            }
            for (int lane = 3; lane >= 0; lane--) {
                uint16_t eb; uint8_t enb;
                bf16_shk2_tans11_enc(tbl, &st[lane], syms[lane], &eb, &enb);
                if (enb > 0U) {
                    stk[slen].val = eb;
                    stk[slen].nb = enb;
                    slen++;
                }
            }
        }

        /* Pack 4 x 11-bit states (44 bits) into 3 x uint16_t (6 B/row!) */
        all_st[r * 3U + 0] = (uint16_t)(st[0] | ((st[1] & 0x1FU) << 11));
        all_st[r * 3U + 1] = (uint16_t)((st[1] >> 5) | ((st[2] & 0x3FFU) << 6));
        all_st[r * 3U + 2] = (uint16_t)((st[2] >> 10) | (st[3] << 1));

        /* Flush in forward MSB-first bit order into 32-bit words! */
        uint64_t mbb = 0;
        uint32_t mcnt = 0;
        size_t nw = 0;
        for (size_t p = slen; p > 0 && rc == 0; p--) {
            uint32_t val = stk[p - 1U].val;
            uint32_t nb = stk[p - 1U].nb;
            mbb |= ((uint64_t)val << (64U - mcnt - nb));
            mcnt += nb;
            if (mcnt >= 32U) {
                if (nw >= max_u32) { rc = -4; break; }
                tmp_u32[nw++] = (uint32_t)(mbb >> 32);
                mbb <<= 32;
                mcnt -= 32U;
            }
        }
        if (rc == 0 && mcnt > 0U) {
            if (nw >= max_u32) rc = -4;
            else tmp_u32[nw++] = (uint32_t)(mbb >> 32);
        }
        if (rc != 0) break;
        if (arena_len + nw > arena_cap) {
            size_t nc = arena_cap * 2U;
            if (nc < arena_len + nw) nc = arena_len + nw;
            uint32_t *na = (uint32_t *)realloc(arena, nc * sizeof(uint32_t));
            if (!na) { rc = -5; break; }
            arena = na; arena_cap = nc;
        }
        row_off[r] = arena_len;
        memcpy(arena + arena_len, tmp_u32, nw * sizeof(uint32_t));
        arena_len += nw;
        rlens[r].row_idx = (uint32_t)r;
        rlens[r].n_words = (uint32_t)nw;
    }

    if (rc == 0) {
        if (sort_rows) qsort(rlens, n, sizeof(row_len_item_t), cmp_row_len_desc);
        if (base_sorted_out) {
            if (shift_mode == SFC_SHIFT_CONST) base_sorted_out[0] = base_arr[0];
            else if (shift_mode == SFC_SHIFT_COL) memcpy(base_sorted_out, base_arr, k);
            else for (size_t i = 0; i < n; i++) base_sorted_out[i] = base_arr[rlens[i].row_idx];
        }
        memset(sm6_out, 0, n_grp * (k >> 4) * 3U * 64U * sizeof(uint32_t));
        size_t cur = 0;
        for (size_t g = 0; g < n_grp && rc == 0; g++) {
            size_t r0 = g * 64U;
            size_t r1 = (r0 + 64U < n) ? (r0 + 64U) : n;
            uint32_t ml = 0;
            for (size_t i = r0; i < r1; i++) if (rlens[i].n_words > ml) ml = rlens[i].n_words;
            size_t tw = (size_t)ml * 64U;
            if (cur + tw + 128U > cap_u32) { rc = -6; break; }
            grp_base_out[g] = (uint32_t)cur;
            uint32_t *tile = stream_out + cur;
            memset(tile, 0, tw * sizeof(uint32_t));
            for (size_t i = r0; i < r1; i++) {
                size_t l = i - r0;
                uint32_t orig_r = rlens[i].row_idx;
                init_st_out[i * 3U + 0] = all_st[(size_t)orig_r * 3U + 0];
                init_st_out[i * 3U + 1] = all_st[(size_t)orig_r * 3U + 1];
                init_st_out[i * 3U + 2] = all_st[(size_t)orig_r * 3U + 2];
                orig_row_out[i] = orig_r;
                const uint32_t *sw = arena + row_off[orig_r];
                for (uint32_t wi = 0; wi < rlens[i].n_words; wi++) tile[(size_t)wi * 64U + l] = sw[wi];
                pack_row_sm6(w + (size_t)orig_r * k, k, g, l, sm6_out);
            }
            cur += tw;
        }
        if (rc == 0) {
            memset(stream_out + cur, 0, 128U * sizeof(uint32_t));
            *words_out = cur + 128U;
        }
    }
    free(arena); free(row_off); free(all_st); free(rlens); free(stk); free(tmp_u32);
    return rc;
}

int sfc_bf16_shk2_decode(const sfc_bf16_shk2_tbl_t *tbl, size_t n, size_t k,
                         int shift_mode, const uint8_t *base_sorted,
                         const uint16_t *init_st, const uint32_t *orig_row,
                         const uint32_t *grp_base,
                         const uint32_t *stream, size_t stream_u32,
                         const uint32_t *sm6, uint16_t *dst_bf16) {
    const size_t k16 = k >> 4;
    for (size_t i = 0; i < n; i++) {
        size_t g = i >> 6;
        size_t l = i & 63U;
        uint32_t orig_r = orig_row[i];
        uint16_t *dst = dst_bf16 + (size_t)orig_r * k;
        uint8_t rb = (shift_mode == SFC_SHIFT_CONST) ? base_sorted[0]
                   : ((shift_mode == SFC_SHIFT_ROW) ? base_sorted[i] : 0U);
        uint32_t w0 = init_st[i * 3U + 0];
        uint32_t w1 = init_st[i * 3U + 1];
        uint32_t w2 = init_st[i * 3U + 2];
        uint32_t st[4] = {
            w0 & 2047U,
            (w0 >> 11) | ((w1 & 63U) << 5),
            (w1 >> 6) | ((w2 & 1U) << 10),
            (w2 >> 1) & 2047U
        };
        size_t pos = (size_t)grp_base[g] + l;
        uint64_t bb = 0;
        uint32_t ba = 0;

        for (size_t c = 0; c < k; c += 4U) {
            uint32_t e[4] = {tbl->lut[st[0]], tbl->lut[st[1]], tbl->lut[st[2]], tbl->lut[st[3]]};
            /* Step 1: 4-way tANS11 transitions (MSB-first, k = top nb bits of bb!) */
            for (int lane = 0; lane < 4; lane++) {
                while (ba < 32U) {
                    uint32_t w32 = (pos < stream_u32) ? stream[pos] : 0U;
                    pos += 64U;
                    bb |= ((uint64_t)w32) << (32U - ba);
                    ba += 32U;
                }
                uint32_t el = e[lane];
                uint32_t rsh = el & 31U;
                uint32_t base = (el >> 5) & 2047U;
                uint32_t nb = (el >> 16) & 15U;
                uint32_t kbits = (uint32_t)(bb >> (32U + rsh));
                st[lane] = base + kbits;
                bb <<= nb;
                ba -= nb;
            }
            /* Step 2: 10-bit escapes AFTER tANS bits */
            uint32_t esc_raw[4] = {0, 0, 0, 0};
            for (int lane = 0; lane < 4; lane++) {
                if (e[lane] & 0x80000000U) {
                    while (ba < 32U) {
                        uint32_t w32 = (pos < stream_u32) ? stream[pos] : 0U;
                        pos += 64U;
                        bb |= ((uint64_t)w32) << (32U - ba);
                        ba += 32U;
                    }
                    esc_raw[lane] = (uint32_t)(bb >> 54U);
                    bb <<= 10U;
                    ba -= 10U;
                }
            }
            /* Step 3: reconstruct 4 BF16 weights */
            for (int lane = 0; lane < 4; lane++) {
                uint32_t sym = (e[lane] >> 21) & 63U;
                uint8_t b = (shift_mode == SFC_SHIFT_COL) ? base_sorted[c + (size_t)lane] : rb;
                uint8_t de_u8, m2;
                if (sym == SFC_BF16_SHK2_ESC) {
                    de_u8 = (uint8_t)(esc_raw[lane] >> 2);
                    m2 = (uint8_t)(esc_raw[lane] & 3U);
                } else {
                    de_u8 = (uint8_t)((int)(sym >> 2) - 12);
                    m2 = (uint8_t)(sym & 3U);
                }
                uint32_t a6 = unpack_sm6_at(sm6, k16, g, l, c + (size_t)lane);
                dst[c + (size_t)lane] = reconstruct_bf16_k2((uint8_t)(b + de_u8), m2, a6);
            }
        }
    }
    return 0;
}

/* ==========================================================================
 * FAMILY 4B: MX4-BPL-RANS2 (Raw Sign Bitplane + Paired-Magnitude tlog=10 rANS)
 * ========================================================================== */

int sfc_mx4_bpl_rans2_build(sfc_mx4_bpl_rans2_tbl_t *tbl, const uint64_t counts[2][64]) {
    if (!tbl || !counts) return -1;
    memset(tbl, 0, sizeof(*tbl));
    for (int eh = 0; eh < 2; eh++) {
        uint64_t cu[64];
        for (uint32_t s = 0; s < 64U; s++) cu[s] = counts[eh][s] ? counts[eh][s] : 1ULL;
        if (sfc_norm_freq_kl(cu, 64U, 1024U, 1U, tbl->freq[eh]) != 0) return -2;
        uint32_t cum = 0;
        for (uint32_t s = 0; s < 64U; s++) {
            tbl->cum[eh][s] = (uint16_t)cum;
            uint32_t m0 = (s >> 3) & 7U;
            uint32_t m1 = s & 7U;
            uint32_t nz0 = (m0 != 0U) ? 1U : 0U;
            uint32_t nz1 = (m1 != 0U) ? 1U : 0U;
            uint32_t meta = (nz1 << 27) | (nz0 << 26) | (m1 << 23) | (m0 << 20);
            for (uint32_t b = 0; b < tbl->freq[eh][s]; b++) {
                uint32_t slot = cum + b;
                tbl->lut[(size_t)eh * 1024U + slot] = meta | ((uint32_t)tbl->freq[eh][s] << 10) | b;
            }
            cum += tbl->freq[eh][s];
        }
        if (cum != 1024U) return -3;
    }
    return 0;
}

size_t sfc_mx4_bpl_rans2_stream_bound(size_t n_rows, size_t n_cols) {
    size_t n_grp = (n_rows + 63U) / 64U;
    size_t max_u16 = (n_cols * 7U + 15U) / 16U + 16U;
    return n_grp * 64U * max_u16 + 512U;
}

static inline int bpl_rans2_put_pair(const sfc_mx4_bpl_rans2_tbl_t *tbl, int eh,
                                     uint8_t n0, uint8_t n1, uint32_t *xp, u16_revbuf_t *rb) {
    n0 = sfc_canon_nib(n0);
    n1 = sfc_canon_nib(n1);
    uint32_t m0 = n0 & 7U, s0 = (n0 >> 3) & 1U;
    uint32_t m1 = n1 & 7U, s1 = (n1 >> 3) & 1U;
    uint32_t nz0 = (m0 != 0U) ? 1U : 0U;
    uint32_t nz1 = (m1 != 0U) ? 1U : 0U;
    uint32_t ns = nz0 + nz1;
    uint32_t sym = (m0 << 3) | m1;
    uint32_t fr = tbl->freq[eh][sym];
    uint32_t cm = tbl->cum[eh][sym];
    uint32_t x = *xp;
    /* Single-renorm exact bijection: freq/(1024 * 2^ns), x_max = fr << (22 - ns) >= 2^20 > 2^16! */
    if ((uint64_t)x >= (((uint64_t)fr) << (22U - ns))) {
        if (rb->len >= rb->cap) return -1;
        rb->data[rb->len++] = (uint16_t)(x & 0xFFFFU);
        x >>= 16;
    }
    uint32_t sbits = (s0 & nz0) | ((s1 & nz1) << nz0);
    x = (x << ns) | sbits;
    *xp = ((x / fr) << 10) + (x % fr) + cm;
    return 0;
}

int sfc_mx4_bpl_rans2_pack_w1(const sfc_mx4_bpl_rans2_tbl_t *tbl,
                              const uint8_t *nib, const uint8_t *scales,
                              size_t n_rows, size_t n_blocks, uint8_t base_e8m0,
                              const uint16_t *orig_col_map,
                              uint32_t *init_st_out, uint16_t *orig_col_out,
                              uint32_t *grp_base_out,
                              uint16_t *stream_out, size_t cap_u16, size_t *u16_out,
                              uint32_t *sort_order_out) {
    size_t n_cols = n_blocks * 32U;
    size_t n_grp = (n_rows + 63U) / 64U;
    size_t max_u16 = n_cols + 16U;
    uint16_t *arena = (uint16_t *)malloc(n_rows * max_u16 * sizeof(uint16_t));
    size_t *row_off = (size_t *)malloc(n_rows * sizeof(size_t));
    uint32_t *all_st = (uint32_t *)malloc(n_rows * sizeof(uint32_t));
    row_len_item_t *rlens = (row_len_item_t *)malloc(n_rows * sizeof(row_len_item_t));
    uint16_t *tmp_rev = (uint16_t *)malloc(max_u16 * sizeof(uint16_t));
    if (!arena || !row_off || !all_st || !rlens || !tmp_rev) {
        free(arena); free(row_off); free(all_st); free(rlens); free(tmp_rev); return -1;
    }
    size_t alen = 0;
    int rc = 0;
    for (size_t r = 0; r < n_rows && rc == 0; r++) {
        uint32_t x = RANS_LMIN;
        u16_revbuf_t rb = {tmp_rev, 0, max_u16};
        for (size_t b = n_blocks; b > 0 && rc == 0; b--) {
            size_t bi = b - 1U;
            int eh = (scales[r * n_blocks + bi] > base_e8m0) ? 1 : 0;
            const uint8_t *p = nib + (r * n_blocks + bi) * 32U;
            for (int j = 30; j >= 0 && rc == 0; j -= 2) {
                if (bpl_rans2_put_pair(tbl, eh, p[j], p[j + 1], &x, &rb) != 0) rc = -2;
            }
        }
        all_st[r] = x;
        row_off[r] = alen;
        for (size_t i = 0; i < rb.len; i++) arena[alen + i] = rb.data[rb.len - 1U - i];
        alen += rb.len;
        rlens[r].row_idx = (uint32_t)r;
        rlens[r].n_words = (uint32_t)rb.len;
    }
    if (rc == 0) {
        qsort(rlens, n_rows, sizeof(row_len_item_t), cmp_row_len_desc);
        size_t cur = 0;
        for (size_t g = 0; g < n_grp && rc == 0; g++) {
            size_t r0 = g * 64U;
            size_t r1 = (r0 + 64U < n_rows) ? (r0 + 64U) : n_rows;
            uint32_t ml = 0;
            for (size_t i = r0; i < r1; i++) if (rlens[i].n_words > ml) ml = rlens[i].n_words;
            size_t tw = (size_t)ml * 64U;
            if (cur + tw + 256U > cap_u16) { rc = -3; break; }
            grp_base_out[g] = (uint32_t)cur;
            uint16_t *tile = stream_out + cur;
            memset(tile, 0, tw * sizeof(uint16_t));
            for (size_t i = r0; i < r1; i++) {
                size_t l = i - r0;
                uint32_t orig_r = rlens[i].row_idx;
                init_st_out[i] = all_st[orig_r];
                orig_col_out[i] = orig_col_map ? orig_col_map[orig_r] : (uint16_t)orig_r;
                if (sort_order_out) sort_order_out[i] = orig_r;
                const uint16_t *sw = arena + row_off[orig_r];
                for (uint32_t wi = 0; wi < rlens[i].n_words; wi++) tile[(size_t)wi * 64U + l] = sw[wi];
            }
            cur += tw;
        }
        if (rc == 0) {
            memset(stream_out + cur, 0, 256U * sizeof(uint16_t));
            *u16_out = cur + 256U;
        }
    }
    free(arena); free(row_off); free(all_st); free(rlens); free(tmp_rev);
    return rc;
}

int sfc_mx4_bpl_rans2_decode_w1(const sfc_mx4_bpl_rans2_tbl_t *tbl,
                                size_t n_rows, size_t n_blocks, uint8_t base_e8m0,
                                const uint8_t *scales_sorted,
                                const uint32_t *init_st, const uint32_t *grp_base,
                                const uint16_t *stream, size_t stream_u16,
                                uint8_t *nib_out) {
    for (size_t i = 0; i < n_rows; i++) {
        size_t g = i >> 6;
        size_t l = i & 63U;
        uint32_t x = init_st[i];
        size_t pos = (size_t)grp_base[g] + l;
        for (size_t b = 0; b < n_blocks; b++) {
            size_t bkt = (scales_sorted[i * n_blocks + b] > base_e8m0) ? 1024U : 0U;
            uint8_t *dst = nib_out + (i * n_blocks + b) * 32U;
            for (size_t j = 0; j < 32U; j += 2U) {
                uint32_t e = tbl->lut[bkt + (x & 1023U)];
                uint32_t bias = e & 1023U;
                uint32_t fr = (e >> 10) & 1023U;
                uint32_t m0 = (e >> 20) & 7U;
                uint32_t m1 = (e >> 23) & 7U;
                uint32_t nz0 = (e >> 26) & 1U;
                uint32_t nz1 = (e >> 27) & 1U;
                x = fr * (x >> 10) + bias;
                uint32_t s0 = (x & 1U) & nz0;
                uint32_t s1 = ((x >> nz0) & 1U) & nz1;
                x >>= (nz0 + nz1);
                if (x < RANS_LMIN) {
                    uint16_t w16 = (pos < stream_u16) ? stream[pos] : 0U;
                    pos += 64U;
                    x = (x << 16) | (uint32_t)w16;
                }
                dst[j]     = (uint8_t)((s0 << 3) | m0);
                dst[j + 1] = (uint8_t)((s1 << 3) | m1);
            }
        }
    }
    return 0;
}

int sfc_mx4_bpl_rans2_pack_w2_rm(const sfc_mx4_bpl_rans2_tbl_t *tbl,
                                 const uint8_t *w2_nib, const uint8_t *w2_scales,
                                 const uint16_t *alive_idx, uint16_t n_alive,
                                 uint8_t base_e8m0, uint32_t ksplit,
                                 uint32_t *init_st_out, uint16_t *orig_row_out,
                                 uint32_t *grp_base_out,
                                 uint16_t *stream_out, size_t cap_u16, size_t *u16_out) {
    if (ksplit == 0) ksplit = 1;
    size_t chunk = ((n_alive + ksplit - 1U) / ksplit + 1U) & ~1U;
    size_t max_u16 = chunk + 16U;
    uint16_t *arena = (uint16_t *)malloc(768U * max_u16 * sizeof(uint16_t));
    uint32_t *all_st = (uint32_t *)malloc(768U * sizeof(uint32_t));
    row_len_item_t rlens[768];
    uint16_t *tmp_rev = (uint16_t *)malloc(max_u16 * sizeof(uint16_t));
    if (!arena || !all_st || !tmp_rev) { free(arena); free(all_st); free(tmp_rev); return -1; }
    size_t cur = 0;
    int rc = 0;
    for (uint32_t ks = 0; ks < ksplit && rc == 0; ks++) {
        size_t c0 = (size_t)ks * chunk;
        size_t c1 = c0 + chunk;
        if (c0 > n_alive) c0 = n_alive;
        if (c1 > n_alive) c1 = n_alive;
        size_t npairs = (c1 - c0 + 1U) >> 1;
        for (size_t r = 0; r < 768U && rc == 0; r++) {
            const uint8_t *nr = w2_nib + r * n_alive;
            const uint8_t *sr = w2_scales + r * 128U;
            uint32_t x = RANS_LMIN;
            u16_revbuf_t rb = {tmp_rev, 0, max_u16};
            for (size_t p = npairs; p > 0 && rc == 0; p--) {
                size_t c = c0 + (p - 1U) * 2U;
                int eh = (sr[alive_idx[c] >> 5] > base_e8m0) ? 1 : 0;
                uint8_t n0 = nr[c];
                uint8_t n1 = (c + 1U < c1) ? nr[c + 1U] : 0U;
                if (bpl_rans2_put_pair(tbl, eh, n0, n1, &x, &rb) != 0) rc = -2;
            }
            all_st[r] = x;
            uint16_t *dst_r = arena + r * max_u16;
            for (size_t i = 0; i < rb.len; i++) dst_r[i] = rb.data[rb.len - 1U - i];
            rlens[r].row_idx = (uint32_t)r;
            rlens[r].n_words = (uint32_t)rb.len;
        }
        qsort(rlens, 768U, sizeof(row_len_item_t), cmp_row_len_desc);
        for (size_t g = 0; g < 12U && rc == 0; g++) {
            uint32_t ml = 0;
            for (size_t l = 0; l < 64U; l++) if (rlens[g * 64U + l].n_words > ml) ml = rlens[g * 64U + l].n_words;
            size_t tw = (size_t)ml * 64U;
            if (cur + tw + 256U > cap_u16) { rc = -3; break; }
            grp_base_out[(size_t)ks * 12U + g] = (uint32_t)cur;
            uint16_t *tile = stream_out + cur;
            memset(tile, 0, tw * sizeof(uint16_t));
            for (size_t l = 0; l < 64U; l++) {
                size_t ri = g * 64U + l;
                uint32_t orig_r = rlens[ri].row_idx;
                orig_row_out[(size_t)ks * 768U + ri] = (uint16_t)orig_r;
                init_st_out[(size_t)ks * 768U + ri] = all_st[orig_r];
                const uint16_t *sw = arena + (size_t)orig_r * max_u16;
                for (uint32_t wi = 0; wi < rlens[ri].n_words; wi++) tile[(size_t)wi * 64U + l] = sw[wi];
            }
            cur += tw;
        }
    }
    if (rc == 0) {
        memset(stream_out + cur, 0, 256U * sizeof(uint16_t));
        *u16_out = cur + 256U;
    }
    free(arena); free(all_st); free(tmp_rev);
    return rc;
}

int sfc_mx4_bpl_rans2_decode_w2_rm(const sfc_mx4_bpl_rans2_tbl_t *tbl,
                                   const uint8_t *w2_scales,
                                   const uint16_t *alive_idx, uint16_t n_alive,
                                   uint8_t base_e8m0, uint32_t ksplit,
                                   const uint32_t *init_st, const uint16_t *orig_row,
                                   const uint32_t *grp_base,
                                   const uint16_t *stream, size_t stream_u16,
                                   uint8_t *w2_nib_out) {
    if (ksplit == 0) ksplit = 1;
    size_t chunk = ((n_alive + ksplit - 1U) / ksplit + 1U) & ~1U;
    for (uint32_t ks = 0; ks < ksplit; ks++) {
        size_t c0 = (size_t)ks * chunk;
        size_t c1 = c0 + chunk;
        if (c0 > n_alive) c0 = n_alive;
        if (c1 > n_alive) c1 = n_alive;
        for (size_t r = 0; r < 768U; r++) {
            size_t g = r >> 6;
            size_t l = r & 63U;
            size_t orow = orig_row[(size_t)ks * 768U + r];
            const uint8_t *sr = w2_scales + orow * 128U;
            uint8_t *dst = w2_nib_out + orow * n_alive;
            uint32_t x = init_st[(size_t)ks * 768U + r];
            size_t pos = (size_t)grp_base[(size_t)ks * 12U + g] + l;
            for (size_t c = c0; c < c1; c += 2U) {
                size_t bkt = (sr[alive_idx[c] >> 5] > base_e8m0) ? 1024U : 0U;
                uint32_t e = tbl->lut[bkt + (x & 1023U)];
                uint32_t bias = e & 1023U;
                uint32_t fr = (e >> 10) & 1023U;
                uint32_t m0 = (e >> 20) & 7U;
                uint32_t m1 = (e >> 23) & 7U;
                uint32_t nz0 = (e >> 26) & 1U;
                uint32_t nz1 = (e >> 27) & 1U;
                x = fr * (x >> 10) + bias;
                uint32_t s0 = (x & 1U) & nz0;
                uint32_t s1 = ((x >> nz0) & 1U) & nz1;
                x >>= (nz0 + nz1);
                if (x < RANS_LMIN) {
                    uint16_t w16 = (pos < stream_u16) ? stream[pos] : 0U;
                    pos += 64U;
                    x = (x << 16) | (uint32_t)w16;
                }
                dst[c] = (uint8_t)((s0 << 3) | m0);
                if (c + 1U < c1) dst[c + 1U] = (uint8_t)((s1 << 3) | m1);
            }
        }
    }
    return 0;
}

int sfc_mx4_bpl_rans2_pack_w2_zskip(const sfc_mx4_bpl_rans2_tbl_t *tbl,
                                    const uint8_t *w2_nib, const uint8_t *w2_scales,
                                    const uint16_t *alive_idx, uint16_t n_alive,
                                    uint8_t base_e8m0,
                                    uint32_t grp64_off_out[64],
                                    uint8_t col_u16len_out[4096],
                                    uint16_t *stream_out, size_t cap_u16, size_t *u16_out) {
    memset(grp64_off_out, 0, 64 * sizeof(uint32_t));
    memset(col_u16len_out, 0, 4096);
    int16_t col_to_alive[4096];
    for (int i = 0; i < 4096; i++) col_to_alive[i] = -1;
    for (uint16_t a = 0; a < n_alive; a++) col_to_alive[alive_idx[a]] = (int16_t)a;

    size_t cur = 0;
    uint16_t tmp_rev[512];
    for (uint32_t g = 0; g < 64U; g++) {
        grp64_off_out[g] = (uint32_t)cur;
        for (uint32_t k = 0; k < 64U; k++) {
            uint32_t orig_c = g * 64U + k;
            int16_t ai = col_to_alive[orig_c];
            if (ai < 0) continue;
            uint32_t sb = orig_c >> 5;
            uint32_t x = RANS_LMIN;
            u16_revbuf_t rb = {tmp_rev, 0, 512};
            for (int r = 766; r >= 0; r -= 2) {
                int eh = (w2_scales[(size_t)r * 128U + sb] > base_e8m0) ? 1 : 0;
                uint8_t n0 = w2_nib[(size_t)r * n_alive + (size_t)ai];
                uint8_t n1 = w2_nib[(size_t)(r + 1) * n_alive + (size_t)ai];
                if (bpl_rans2_put_pair(tbl, eh, n0, n1, &x, &rb) != 0) return -1;
            }
            /* Emit 2 u16 init state (x_lo, x_hi) + reversed u16 stream */
            size_t tot_u16 = 2U + rb.len;
            if (tot_u16 > 255U || cur + tot_u16 + 4U > cap_u16) return -2;
            stream_out[cur + 0] = (uint16_t)(x & 0xFFFFU);
            stream_out[cur + 1] = (uint16_t)(x >> 16);
            for (size_t i = 0; i < rb.len; i++) stream_out[cur + 2U + i] = rb.data[rb.len - 1U - i];
            col_u16len_out[orig_c] = (uint8_t)tot_u16;
            cur += tot_u16;
        }
    }
    if (cur + 4U > cap_u16) return -2;
    for (int z = 0; z < 4; z++) stream_out[cur + z] = 0;
    *u16_out = cur + 4U;
    return 0;
}

int sfc_mx4_bpl_rans2_decode_w2_zskip(const sfc_mx4_bpl_rans2_tbl_t *tbl,
                                      const uint8_t *w2_scales,
                                      const uint16_t *alive_idx, uint16_t n_alive,
                                      uint8_t base_e8m0,
                                      const uint32_t grp64_off[64],
                                      const uint8_t col_u16len[4096],
                                      const uint16_t *stream, size_t stream_u16,
                                      uint8_t *w2_nib_out) {
    int16_t col_to_alive[4096];
    for (int i = 0; i < 4096; i++) col_to_alive[i] = -1;
    for (uint16_t a = 0; a < n_alive; a++) col_to_alive[alive_idx[a]] = (int16_t)a;

    for (uint32_t g = 0; g < 64U; g++) {
        size_t pos = grp64_off[g];
        for (uint32_t k = 0; k < 64U; k++) {
            uint32_t orig_c = g * 64U + k;
            uint32_t ulen = col_u16len[orig_c];
            if (ulen == 0U) continue;
            int16_t ai = col_to_alive[orig_c];
            if (ai < 0) { pos += ulen; continue; }
            uint32_t sb = orig_c >> 5;
            uint32_t x = (uint32_t)stream[pos] | ((uint32_t)stream[pos + 1] << 16);
            size_t wp = pos + 2U;
            for (size_t r = 0; r < 768U; r += 2U) {
                size_t bkt = (w2_scales[r * 128U + sb] > base_e8m0) ? 1024U : 0U;
                uint32_t e = tbl->lut[bkt + (x & 1023U)];
                uint32_t bias = e & 1023U;
                uint32_t fr = (e >> 10) & 1023U;
                uint32_t m0 = (e >> 20) & 7U;
                uint32_t m1 = (e >> 23) & 7U;
                uint32_t nz0 = (e >> 26) & 1U;
                uint32_t nz1 = (e >> 27) & 1U;
                x = fr * (x >> 10) + bias;
                uint32_t s0 = (x & 1U) & nz0;
                uint32_t s1 = ((x >> nz0) & 1U) & nz1;
                x >>= (nz0 + nz1);
                if (x < RANS_LMIN) {
                    uint16_t w16 = (wp < stream_u16) ? stream[wp++] : 0U;
                    x = (x << 16) | (uint32_t)w16;
                }
                w2_nib_out[r * n_alive + (size_t)ai] = (uint8_t)((s0 << 3) | m0);
                w2_nib_out[(r + 1U) * n_alive + (size_t)ai] = (uint8_t)((s1 << 3) | m1);
            }
            pos += ulen;
        }
    }
    return 0;
}

/* ==========================================================================
 * v6 pack helpers (additive; used by packer/pack_v6.py via ctypes)
 * ========================================================================== */

/* BF16 Shift+K2 base vector, mirroring pack_v6.py compute_bfk2_base exactly:
 *   shift_mode 0 (CONST): modal exponent over all weights, lowest exponent
 *                         wins ties (python max() first-max semantics)
 *   shift_mode 1 (ROW):   per row, value at 0-based rank (k*65)/100 of the
 *                         ascending-sorted row exponents
 *   shift_mode 2 (COL):   per column, value at 0-based rank (n*65)/100 of the
 *                         ascending-sorted column exponents
 * base_out must hold 1 (CONST), n (ROW) or k (COL) bytes. */
void sfc_compute_bfk2_base(const uint16_t *w, size_t n, size_t k,
                           int shift_mode, uint8_t *base_out) {
    if (shift_mode == 0) {
        uint32_t hist[256] = {0};
        for (size_t i = 0; i < n * k; i++) hist[(w[i] >> 7) & 0xFFU]++;
        uint32_t best = 0;
        for (uint32_t e = 1; e < 256U; e++) {
            if (hist[e] > hist[best]) best = e;
        }
        base_out[0] = (uint8_t)best;
        return;
    }
    uint32_t hist[256];
    if (shift_mode == 1) {
        const size_t idx = (k * 65U) / 100U;
        for (size_t r = 0; r < n; r++) {
            memset(hist, 0, sizeof(hist));
            const uint16_t *row = w + r * k;
            for (size_t c = 0; c < k; c++) hist[(row[c] >> 7) & 0xFFU]++;
            uint32_t cum = 0, e = 0;
            while (e < 255U && cum + hist[e] <= idx) { cum += hist[e]; e++; }
            base_out[r] = (uint8_t)e;
        }
        return;
    }
    const size_t idx = (n * 65U) / 100U;
    for (size_t c = 0; c < k; c++) {
        memset(hist, 0, sizeof(hist));
        for (size_t r = 0; r < n; r++) hist[(w[r * k + c] >> 7) & 0xFFU]++;
        uint32_t cum = 0, e = 0;
        while (e < 255U && cum + hist[e] <= idx) { cum += hist[e]; e++; }
        base_out[c] = (uint8_t)e;
    }
}

/* Flat u8 histogram, ACCUMULATED into counts_out[256] (caller zeroes). */
void sfc_hist_u8(const uint8_t *data, size_t n, uint64_t counts_out[256]) {
    for (size_t i = 0; i < n; i++) counts_out[data[i]]++;
}

/* v5 order-1 2-ctx E8M0 w1 scale histograms for one expert's raw scales
 * [n_rows, n_blk] row-major, ACCUMULATED into ctx0_out/ctx1_out (caller
 * zeroes). ctx0 counts scales whose in-row predecessor (block j-1; block 0
 * always ctx0) is <= base_e8m0; ctx1 counts the rest. Mirrors the context
 * rule of tans_v5_pack_scales_w64 with n_blk_reset=n_blk. */
void sfc_count_w1_scales_ctx(const uint8_t *scales, size_t n_rows, size_t n_blk,
                             uint8_t base_e8m0,
                             uint64_t ctx0_out[256], uint64_t ctx1_out[256]) {
    for (size_t r = 0; r < n_rows; r++) {
        const uint8_t *row = scales + r * n_blk;
        for (size_t j = 0; j < n_blk; j++) {
            int use_ctx1 = (j > 0U && row[j - 1U] > base_e8m0) ? 1 : 0;
            if (use_ctx1) ctx1_out[row[j]]++;
            else          ctx0_out[row[j]]++;
        }
    }
}

/* Build the 4 KiB page -> first-column table for a HUF_PAIR w2 zskip stream.
 * Stream layout: 64 groups x 64 orig cols; group g starts at u16 word
 * grp64_off[g]; within a group, alive columns (col_u16len[c] > 0) are
 * contiguous in ascending orig-col order. pg_out[p] = orig-col index of the
 * first alive column (in stream order) with at least one u16 word in 4 KiB
 * page p (page p = u16 words [p*2048, (p+1)*2048)), or 0xFFFF when page p
 * contains no column words (sentinel / tail padding only).
 * n_pages = ceil(stream_u16*2/4096). Columns intersecting page p are exactly
 * pg_out[p] .. pg_out[p+1] (exclusive) in stream order. */
void sfc_w2_page_table(const uint32_t grp64_off[64], const uint8_t col_u16len[4096],
                       uint32_t stream_u16, uint16_t *pg_out, uint32_t n_pages) {
    for (uint32_t p = 0; p < n_pages; p++) pg_out[p] = 0xFFFFU;
    for (uint32_t g = 0; g < 64U; g++) {
        uint32_t pos = grp64_off[g];
        for (uint32_t k = 0; k < 64U; k++) {
            uint32_t c = g * 64U + k;
            uint32_t ulen = col_u16len[c];
            if (ulen == 0U) continue;
            uint32_t first_page = pos >> 11;               /* pos / 2048 */
            uint32_t last_page = (pos + ulen - 1U) >> 11;
            for (uint32_t p = first_page; p <= last_page && p < n_pages; p++) {
                if (pg_out[p] == 0xFFFFU) pg_out[p] = (uint16_t)c;
            }
            pos += ulen;
        }
    }
    (void)stream_u16;
}
