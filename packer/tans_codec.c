#include "tans_codec.h"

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
/* Bit helpers                                                                */
/* -------------------------------------------------------------------------- */

static inline uint32_t tans_highbit(uint32_t v) {
    return 31U - (uint32_t)__builtin_clz(v);
}

static inline uint64_t load_le64_unaligned(const void *p) {
    uint64_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

/* -------------------------------------------------------------------------- */
/* Frequency normalization & table construction                               */
/* -------------------------------------------------------------------------- */

int tans_normalize_counts(const uint64_t *counts, uint32_t alpha_size,
                          uint32_t table_log, int16_t *norm_freq_out) {
    if (!counts || !norm_freq_out || alpha_size == 0 || alpha_size > NC16_MAX_ALPHA)
        return -1;
    if (table_log < 5 || table_log > NC16_TABLE_LOG)
        return -2;

    const uint32_t L = 1U << table_log;
    uint64_t total = 0;
    uint32_t active = 0;
    for (uint32_t s = 0; s < alpha_size; s++) {
        total += counts[s];
        if (counts[s] > 0) active++;
    }
    memset(norm_freq_out, 0, alpha_size * sizeof(int16_t));
    if (total == 0) {
        norm_freq_out[0] = (int16_t)L;
        return 0;
    }
    if (active > L) return -3;

    /* Initial proportional scaling; reserve at least 1 for every active symbol. */
    int32_t sum = 0;
    uint32_t max_sym = 0;
    int32_t max_norm = -1;
    double scale = (double)L / (double)total;
    for (uint32_t s = 0; s < alpha_size; s++) {
        if (counts[s] == 0) continue;
        int32_t n = (int32_t)(counts[s] * scale + 0.5);
        if (n < 1) n = 1;
        norm_freq_out[s] = (int16_t)n;
        sum += n;
        if (n > max_norm) {
            max_norm = n;
            max_sym = s;
        }
    }

    /* Fix rounding drift without dropping any active symbol below 1. */
    int32_t diff = (int32_t)L - sum;
    if (diff > 0) {
        norm_freq_out[max_sym] = (int16_t)(norm_freq_out[max_sym] + diff);
    } else if (diff < 0) {
        int32_t rem = -diff;
        while (rem > 0) {
            uint32_t best_s = 0;
            int32_t best_n = 1;
            for (uint32_t s = 0; s < alpha_size; s++) {
                if (norm_freq_out[s] > best_n) {
                    best_n = norm_freq_out[s];
                    best_s = s;
                }
            }
            if (best_n <= 1) return -4;
            int32_t take = best_n - 1;
            if (take > rem) take = rem;
            norm_freq_out[best_s] = (int16_t)(norm_freq_out[best_s] - take);
            rem -= take;
        }
    }

    /* Sanity check exact sum */
    int32_t check = 0;
    for (uint32_t s = 0; s < alpha_size; s++) {
        if (counts[s] > 0 && norm_freq_out[s] < 1) return -5;
        check += norm_freq_out[s];
    }
    return (check == (int32_t)L) ? 0 : -6;
}

int tans_build_table(tans_table_t *tbl, const int16_t *norm_freq,
                     uint32_t alpha_size, uint32_t table_log) {
    if (!tbl || !norm_freq || alpha_size == 0 || alpha_size > NC16_MAX_ALPHA)
        return -1;
    if (table_log < 5 || table_log > NC16_TABLE_LOG)
        return -2;

    const uint32_t L = 1U << table_log;
    const uint32_t mask = L - 1U;
    const uint32_t step = (L >> 1) + (L >> 3) + 3U;

    memset(tbl, 0, sizeof(*tbl));
    tbl->table_log  = (uint16_t)table_log;
    tbl->table_size = (uint16_t)L;
    tbl->alpha_size = (uint16_t)alpha_size;
    tbl->is_nibble16 = (alpha_size <= 16U) ? 1U : 0U;

    int32_t sum = 0;
    uint16_t cum[NC16_MAX_ALPHA];
    uint16_t next_occ[NC16_MAX_ALPHA];
    for (uint32_t s = 0; s < alpha_size; s++) {
        int16_t f = norm_freq[s];
        if (f < 0) return -3;
        tbl->norm_freq[s] = f;
        cum[s] = (uint16_t)sum;
        next_occ[s] = (uint16_t)f;
        sum += f;
        if (f > 0) {
            uint8_t k = (uint8_t)(table_log - tans_highbit((uint32_t)f));
            tbl->esym[s].freq   = (uint16_t)f;
            tbl->esym[s].cum    = cum[s];
            tbl->esym[s].k      = k;
            tbl->esym[s].thresh = (uint32_t)f << k;
        }
    }
    if (sum != (int32_t)L) return -4;

    /* Deterministic symbol spread (coprime step to 2^table_log) */
    uint8_t state_to_sym[NC16_TABLE_SIZE];
    uint32_t pos = 0;
    for (uint32_t s = 0; s < alpha_size; s++) {
        int32_t f = tbl->norm_freq[s];
        for (int32_t c = 0; c < f; c++) {
            state_to_sym[pos] = (uint8_t)s;
            pos = (pos + step) & mask;
        }
    }

    /* Populate decode tables (dtable16 + dtable32) and exact inverse encode table */
    for (uint32_t u = 0; u < L; u++) {
        uint8_t  s = state_to_sym[u];
        uint32_t f = (uint32_t)tbl->norm_freq[s];
        uint32_t y = (uint32_t)next_occ[s]++;
        uint32_t nb = table_log - tans_highbit(y);
        uint32_t base = (y << nb) - L;

        tbl->dtable32[u] = base | (nb << 16) | ((uint32_t)s << 24);
        if (tbl->is_nibble16) {
            tbl->dtable16[u] = (uint16_t)(((uint32_t)s << 12) | (y & 0x0FFFU));
        }
        tbl->enc_state[cum[s] + (y - f)] = (uint16_t)u;
    }

    return 0;
}

int tans_build_table_from_bytes(tans_table_t *tbl, const uint8_t *samples,
                                size_t n_samples, uint32_t alpha_size,
                                uint32_t table_log) {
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
    int rc = tans_normalize_counts(counts, alpha_size, table_log, norm_freq);
    if (rc != 0) return rc;
    return tans_build_table(tbl, norm_freq, alpha_size, table_log);
}

size_t tans_compress_bound(size_t n_syms, uint32_t table_log) {
    /* Worst case: every symbol emits table_log bits, plus header and 16-byte pad */
    uint64_t bits = (uint64_t)n_syms * (uint64_t)table_log + 64ULL;
    return sizeof(tans_stream_hdr_t) + (size_t)((bits + 7ULL) >> 3) + 16U;
}

/* -------------------------------------------------------------------------- */
/* 8-way interleaved tANS Encoder (forward-readable LSB-first output)         */
/* -------------------------------------------------------------------------- */

/* Encoder pushes bits in reverse order (symbol n_syms-1 down to 0) LSB-first,
 * then reverses the encoded byte buffer (and aligns final partial byte to bit 0)
 * so the decoder can read strictly FORWARD with a single 64-bit little-endian
 * sliding reservoir (hardware prefetcher friendly, zero reverse indexing).
 *
 * Better yet: push bits into the MSB-side of the reversed byte stream directly
 * by reversing bits? No! We don't even need bit reversal:
 *   Write each `nb`-bit value into a forward stream of bytes in `bit_out` starting
 *   from the END (`out_end`) going backward? Even simpler:
 *   In normal LSB-first backward reader: bit 0 of byte 0 is oldest, bit `bit_len-1`
 *   is newest. So reverse-ORDERING the bytes puts newest at byte 0 MSB!
 *   Reversing bits inside each byte OR simply using a single `bswap64` (1 cycle!)
 *   in the decoder keeps encoder trivial and makes decode strictly forward.
 *   Even better: reverse the byte array once in encode and use `bswap64`? Wait:
 *   if we put newest bit at bit 0 of byte 0? Then encode only needs to write
 *   `bits_to_write` reversed? No, `bswap64` is 1 cycle on x86-64 AND `bit_out`
 *   reads strictly forward at `ptr++`!
 */
size_t tans_encode_8way(const tans_table_t *tbl, const uint8_t *src, size_t n_syms,
                        uint8_t *dst, size_t dst_cap) {
    if (!tbl || (n_syms > 0 && !src) || !dst) return 0;
    if (dst_cap < sizeof(tans_stream_hdr_t)) return 0;
    if (n_syms > UINT32_MAX) return 0;

    const uint32_t L = (uint32_t)tbl->table_size;
    const uint32_t seed = L >> 1;

    uint16_t st[NC16_N_WAYS];
    for (uint32_t w = 0; w < NC16_N_WAYS; w++) st[w] = (uint16_t)seed;

    uint8_t *bit_out = dst + sizeof(tans_stream_hdr_t);
    const size_t max_bytes = dst_cap - sizeof(tans_stream_hdr_t);
    size_t out_pos = 0;

    uint64_t acc = 0;
    uint32_t acc_bits = 0;
    uint64_t total_bits = 0;

    /* Encode from n_syms - 1 down to 0 */
    size_t i = n_syms;
    while (i > 0 && (i & 7U) != 0) {
        i--;
        uint32_t lane = (uint32_t)(i & 7U);
        uint8_t s = src[i];
        const tans_enc_sym_t es = tbl->esym[s];
        if (es.freq == 0) return 0;
        uint32_t x = (uint32_t)st[lane] + L;
        uint32_t nb = (uint32_t)es.k - (x < es.thresh);
        uint32_t low = x & ((1U << nb) - 1U);
        uint32_t y = x >> nb;
        st[lane] = tbl->enc_state[es.cum + (y - es.freq)];
        acc |= ((uint64_t)low) << acc_bits;
        acc_bits += nb;
        total_bits += nb;
        if (acc_bits >= 32U) {
            if (out_pos + 4U > max_bytes) return 0;
            uint32_t w32 = (uint32_t)acc;
            memcpy(bit_out + out_pos, &w32, 4U);
            out_pos += 4U;
            acc >>= 32;
            acc_bits -= 32U;
        }
    }

    while (i >= 8U) {
        i -= 8U;
        for (int lane = 7; lane >= 0; lane--) {
            uint8_t s = src[i + (size_t)lane];
            const tans_enc_sym_t es = tbl->esym[s];
            if (es.freq == 0) return 0;
            uint32_t x = (uint32_t)st[lane] + L;
            uint32_t nb = (uint32_t)es.k - (x < es.thresh);
            uint32_t low = x & ((1U << nb) - 1U);
            uint32_t y = x >> nb;
            st[lane] = tbl->enc_state[es.cum + (y - es.freq)];
            acc |= ((uint64_t)low) << acc_bits;
            acc_bits += nb;
            total_bits += nb;
            if (acc_bits >= 32U) {
                if (out_pos + 4U > max_bytes) return 0;
                uint32_t w32 = (uint32_t)acc;
                memcpy(bit_out + out_pos, &w32, 4U);
                out_pos += 4U;
                acc >>= 32;
                acc_bits -= 32U;
            }
        }
    }

    while (acc_bits > 0) {
        if (out_pos >= max_bytes) return 0;
        bit_out[out_pos++] = (uint8_t)(acc & 0xFFU);
        acc >>= 8;
        acc_bits = (acc_bits > 8U) ? (acc_bits - 8U) : 0U;
    }

    if (total_bits > UINT32_MAX) return 0;

    tans_stream_hdr_t hdr;
    hdr.n_syms  = (uint32_t)n_syms;
    hdr.bit_len = (uint32_t)total_bits;
    for (uint32_t w = 0; w < NC16_N_WAYS; w++) hdr.init_state[w] = st[w];
    memcpy(dst, &hdr, sizeof(hdr));

    return sizeof(tans_stream_hdr_t) + out_pos;
}

/* -------------------------------------------------------------------------- */
/* Fast MSB-aligned parallel bit extraction (zero serial buf <<= nb chain)    */
/* -------------------------------------------------------------------------- */

/* Given bit_pos >= 64, load 64 bits with bit (bit_pos - 1) at MSB (bit 63). */
static inline uint64_t br_load_msb64(const uint8_t *bits, uint32_t bit_pos) {
    uint32_t top_bit = bit_pos - 1U;
    uint32_t byte_idx = top_bit >> 3;
    uint32_t skip = 7U - (top_bit & 7U);
    return load_le64_unaligned(bits + (byte_idx - 7U)) << skip;
}

/* Extract `nb` bits starting `off` bits below MSB (bit 63).
 * Precondition: off + nb <= 64, 0 <= nb <= 11. Completely branchless and UB-free.
 * Executes as 2 independent shifts (Zen 5 runs 4/cycle in parallel). */
static inline uint32_t br_ext_msb(uint64_t word, uint32_t off, uint32_t nb) {
    return (uint32_t)(((word << off) >> 1) >> (63U - nb));
}

/* Safe tail reader for any bit_pos (handles bit_pos < 64 without OOB read). */
static inline uint32_t br_read_safe(const uint8_t *bits, uint32_t *bit_pos, uint32_t nb) {
    if (nb == 0U) return 0U;
    uint32_t bp = *bit_pos;
    if (bp < nb) return 0U;
    uint32_t start = bp - nb;
    uint32_t byte_idx = start >> 3;
    uint32_t shift = start & 7U;
    uint32_t val = (uint32_t)bits[byte_idx] >> shift;
    uint32_t got = 8U - shift;
    if (got < nb) {
        val |= ((uint32_t)bits[byte_idx + 1U]) << got;
        got += 8U;
        if (got < nb) {
            val |= ((uint32_t)bits[byte_idx + 2U]) << got;
        }
    }
    *bit_pos = start;
    return val & ((1U << nb) - 1U);
}

/* -------------------------------------------------------------------------- */
/* Fast 8-way interleaved tANS Decoder (dtable32, 8 KiB L1-resident)          */
/* Uses balanced prefix sums + single 64-bit load per 4 symbols + 8 parallel  */
/* table lookups with persistent pointer/bit-offset (no reload stall).        */
/* -------------------------------------------------------------------------- */

size_t tans_decode_8way(const tans_table_t *tbl, const uint8_t *src, size_t src_len,
                        uint8_t *dst, size_t dst_cap) {
    if (!tbl || !src || src_len < sizeof(tans_stream_hdr_t)) return 0;

    tans_stream_hdr_t hdr;
    memcpy(&hdr, src, sizeof(hdr));
    const uint32_t n_syms = hdr.n_syms;
    uint32_t bit_pos = hdr.bit_len;
    if (n_syms > dst_cap || n_syms == 0) return 0;

    const size_t avail_bytes = src_len - sizeof(tans_stream_hdr_t);
    if ((size_t)((bit_pos + 7U) >> 3) > avail_bytes) return 0;

    const uint8_t *bits = src + sizeof(tans_stream_hdr_t);
    const uint32_t *__restrict dt = tbl->dtable32;
    const uint32_t mask = (uint32_t)(tbl->table_size - 1U);

    uint32_t s0 = hdr.init_state[0] & mask;
    uint32_t s1 = hdr.init_state[1] & mask;
    uint32_t s2 = hdr.init_state[2] & mask;
    uint32_t s3 = hdr.init_state[3] & mask;
    uint32_t s4 = hdr.init_state[4] & mask;
    uint32_t s5 = hdr.init_state[5] & mask;
    uint32_t s6 = hdr.init_state[6] & mask;
    uint32_t s7 = hdr.init_state[7] & mask;

    uint32_t i = 0;

    /* Fast path: when bit_pos >= 120, preload BOTH 4-lane windows with a single
     * 64-bit load each? Even better: maintain a sliding uint64_t reservoir!
     * Refill once per 8 symbols (if avg bits/sym <= 4.0, 8 syms <= 32 bits; worst
     * case for 4 syms = 44 bits). Use 2 parallel extractions per 4-lane half. */
    while (i + 8U <= n_syms && bit_pos >= 120U) {
        uint32_t e0 = dt[s0];
        uint32_t e1 = dt[s1];
        uint32_t e2 = dt[s2];
        uint32_t e3 = dt[s3];
        uint32_t e4 = dt[s4];
        uint32_t e5 = dt[s5];
        uint32_t e6 = dt[s6];
        uint32_t e7 = dt[s7];

        uint64_t out8 =
            ((uint64_t)(e0 >> 24))        | ((uint64_t)(e1 >> 24) << 8)  |
            ((uint64_t)(e2 >> 24) << 16)  | ((uint64_t)(e3 >> 24) << 24) |
            ((uint64_t)(e4 >> 24) << 32)  | ((uint64_t)(e5 >> 24) << 40) |
            ((uint64_t)(e6 >> 24) << 48)  | ((uint64_t)(e7 >> 24) << 56);
        memcpy(dst + i, &out8, 8U);

        uint32_t n0 = (e0 >> 16) & 0xFFU;
        uint32_t n1 = (e1 >> 16) & 0xFFU;
        uint32_t n2 = (e2 >> 16) & 0xFFU;
        uint32_t n3 = (e3 >> 16) & 0xFFU;
        uint32_t n4 = (e4 >> 16) & 0xFFU;
        uint32_t n5 = (e5 >> 16) & 0xFFU;
        uint32_t n6 = (e6 >> 16) & 0xFFU;
        uint32_t n7 = (e7 >> 16) & 0xFFU;

        /* First 4 lanes — parallel prefix shift offsets from constant word0 */
        uint64_t w0 = br_load_msb64(bits, bit_pos);
        uint32_t p01 = n0 + n1;
        uint32_t c0  = p01 + n2;
        uint32_t sum0 = c0 + n3;
        s0 = (e0 & 0xFFFFU) + br_ext_msb(w0, 0U,  n0);
        s1 = (e1 & 0xFFFFU) + br_ext_msb(w0, n0,  n1);
        s2 = (e2 & 0xFFFFU) + br_ext_msb(w0, p01, n2);
        s3 = (e3 & 0xFFFFU) + br_ext_msb(w0, c0,  n3);
        bit_pos -= sum0;

        /* Next 4 lanes — ALSO extracted directly from w0 if sum0 + sum1 <= 64!
         * Otherwise fallback to second load (almost never happens for H <= 4 bits!). */
        uint32_t p45 = n4 + n5;
        uint32_t c4  = p45 + n6;
        uint32_t sum1 = c4 + n7;
        uint64_t w1 = (sum0 + sum1 <= 56U) ? (w0 << sum0) : br_load_msb64(bits, bit_pos);
        s4 = (e4 & 0xFFFFU) + br_ext_msb(w1, 0U,  n4);
        s5 = (e5 & 0xFFFFU) + br_ext_msb(w1, n4,  n5);
        s6 = (e6 & 0xFFFFU) + br_ext_msb(w1, p45, n6);
        s7 = (e7 & 0xFFFFU) + br_ext_msb(w1, c4,  n7);
        bit_pos -= sum1;

        i += 8U;
    }

    uint32_t st[NC16_N_WAYS] = { s0, s1, s2, s3, s4, s5, s6, s7 };
    while (i < n_syms) {
        uint32_t w = i & 7U;
        uint32_t e = dt[st[w]];
        dst[i] = (uint8_t)(e >> 24);
        uint32_t nb = (e >> 16) & 0xFFU;
        uint32_t base = e & 0xFFFFU;
        if (nb > bit_pos) return 0;
        st[w] = (base + br_read_safe(bits, &bit_pos, nb)) & mask;
        i++;
    }

    if (bit_pos != 0U) return 0;
    return n_syms;
}

/* -------------------------------------------------------------------------- */
/* Canonical 4 KiB dtable16 Decoder (for 16-symbol MXFP4 nibbles)             */
/* -------------------------------------------------------------------------- */

size_t tans_decode_8way_nibble16(const tans_table_t *tbl, const uint8_t *src, size_t src_len,
                                 uint8_t *dst, size_t dst_cap) {
    if (!tbl || !tbl->is_nibble16 || !src || src_len < sizeof(tans_stream_hdr_t)) return 0;

    tans_stream_hdr_t hdr;
    memcpy(&hdr, src, sizeof(hdr));
    const uint32_t n_syms = hdr.n_syms;
    uint32_t bit_pos = hdr.bit_len;
    if (n_syms > dst_cap || n_syms == 0) return 0;

    const size_t avail_bytes = src_len - sizeof(tans_stream_hdr_t);
    if ((size_t)((bit_pos + 7U) >> 3) > avail_bytes) return 0;

    const uint8_t *bits = src + sizeof(tans_stream_hdr_t);
    const uint16_t *__restrict dt = tbl->dtable16;
    const uint32_t L = (uint32_t)tbl->table_size;
    const uint32_t mask = L - 1U;
    const uint32_t tlog = (uint32_t)tbl->table_log;

    uint32_t st[NC16_N_WAYS];
    for (uint32_t w = 0; w < NC16_N_WAYS; w++) st[w] = hdr.init_state[w] & mask;

    uint32_t i = 0;
    while (i + 8U <= n_syms && bit_pos >= 120U) {
        uint32_t nb[8], base[8];
        uint64_t out8 = 0;
        for (int w = 0; w < 8; w++) {
            uint16_t ent = dt[st[w]];
            uint32_t sym = (uint32_t)(ent >> 12);
            uint32_t y = (uint32_t)(ent & 0x0FFFU);
            uint32_t n = tlog - tans_highbit(y);
            nb[w] = n;
            base[w] = (y << n) - L;
            out8 |= ((uint64_t)sym) << (w * 8);
        }
        memcpy(dst + i, &out8, 8U);

        uint64_t w0 = br_load_msb64(bits, bit_pos);
        uint32_t p01 = nb[0] + nb[1];
        uint32_t c0  = p01 + nb[2];
        uint32_t sum0 = c0 + nb[3];
        st[0] = base[0] + br_ext_msb(w0, 0U,    nb[0]);
        st[1] = base[1] + br_ext_msb(w0, nb[0], nb[1]);
        st[2] = base[2] + br_ext_msb(w0, p01,   nb[2]);
        st[3] = base[3] + br_ext_msb(w0, c0,    nb[3]);
        bit_pos -= sum0;

        uint32_t p45 = nb[4] + nb[5];
        uint32_t c4  = p45 + nb[6];
        uint32_t sum1 = c4 + nb[7];
        uint64_t w1 = (sum0 + sum1 <= 56U) ? (w0 << sum0) : br_load_msb64(bits, bit_pos);
        st[4] = base[4] + br_ext_msb(w1, 0U,    nb[4]);
        st[5] = base[5] + br_ext_msb(w1, nb[4], nb[5]);
        st[6] = base[6] + br_ext_msb(w1, p45,   nb[6]);
        st[7] = base[7] + br_ext_msb(w1, c4,    nb[7]);
        bit_pos -= sum1;

        i += 8U;
    }

    while (i < n_syms) {
        uint32_t lane = i & 7U;
        uint16_t ent = dt[st[lane]];
        uint32_t sym = (uint32_t)(ent >> 12);
        uint32_t y = (uint32_t)(ent & 0x0FFFU);
        uint32_t n = tlog - tans_highbit(y);
        uint32_t base = (y << n) - L;
        dst[i] = (uint8_t)sym;
        if (n > bit_pos) return 0;
        st[lane] = (base + br_read_safe(bits, &bit_pos, n)) & mask;
        i++;
    }

    if (bit_pos != 0U) return 0;
    return n_syms;
}

/* -------------------------------------------------------------------------- */
/* Packed MXFP4 8-way Decoder (2 nibbles -> 1 byte directly)                  */
/* -------------------------------------------------------------------------- */

size_t tans_decode_8way_nibble_packed(const tans_table_t *tbl, const uint8_t *src, size_t src_len,
                                      uint8_t *dst, size_t dst_cap) {
    if (!tbl || !src || src_len < sizeof(tans_stream_hdr_t)) return 0;

    tans_stream_hdr_t hdr;
    memcpy(&hdr, src, sizeof(hdr));
    const uint32_t n_syms = hdr.n_syms;
    uint32_t bit_pos = hdr.bit_len;
    const size_t need_out_bytes = (size_t)((n_syms + 1U) >> 1);
    if (need_out_bytes > dst_cap || n_syms == 0) return 0;

    const size_t avail_bytes = src_len - sizeof(tans_stream_hdr_t);
    if ((size_t)((bit_pos + 7U) >> 3) > avail_bytes) return 0;

    const uint8_t *bits = src + sizeof(tans_stream_hdr_t);
    const uint32_t *__restrict dt = tbl->dtable32;
    const uint32_t mask = (uint32_t)(tbl->table_size - 1U);

    uint32_t s0 = hdr.init_state[0] & mask;
    uint32_t s1 = hdr.init_state[1] & mask;
    uint32_t s2 = hdr.init_state[2] & mask;
    uint32_t s3 = hdr.init_state[3] & mask;
    uint32_t s4 = hdr.init_state[4] & mask;
    uint32_t s5 = hdr.init_state[5] & mask;
    uint32_t s6 = hdr.init_state[6] & mask;
    uint32_t s7 = hdr.init_state[7] & mask;

    uint32_t i = 0;
    size_t o = 0;

    while (i + 8U <= n_syms && bit_pos >= 120U) {
        uint32_t e0 = dt[s0];
        uint32_t e1 = dt[s1];
        uint32_t e2 = dt[s2];
        uint32_t e3 = dt[s3];
        uint32_t e4 = dt[s4];
        uint32_t e5 = dt[s5];
        uint32_t e6 = dt[s6];
        uint32_t e7 = dt[s7];

        uint32_t out4 =
            (((e0 >> 24) & 0x0FU) | (((e1 >> 24) & 0x0FU) << 4))        |
            ((((e2 >> 24) & 0x0FU) | (((e3 >> 24) & 0x0FU) << 4)) << 8) |
            ((((e4 >> 24) & 0x0FU) | (((e5 >> 24) & 0x0FU) << 4)) << 16)|
            ((((e6 >> 24) & 0x0FU) | (((e7 >> 24) & 0x0FU) << 4)) << 24);
        memcpy(dst + o, &out4, 4U);

        uint32_t n0 = (e0 >> 16) & 0xFFU;
        uint32_t n1 = (e1 >> 16) & 0xFFU;
        uint32_t n2 = (e2 >> 16) & 0xFFU;
        uint32_t n3 = (e3 >> 16) & 0xFFU;
        uint32_t n4 = (e4 >> 16) & 0xFFU;
        uint32_t n5 = (e5 >> 16) & 0xFFU;
        uint32_t n6 = (e6 >> 16) & 0xFFU;
        uint32_t n7 = (e7 >> 16) & 0xFFU;

        uint64_t w0 = br_load_msb64(bits, bit_pos);
        uint32_t p01 = n0 + n1;
        uint32_t c0  = p01 + n2;
        uint32_t sum0 = c0 + n3;
        s0 = (e0 & 0xFFFFU) + br_ext_msb(w0, 0U,  n0);
        s1 = (e1 & 0xFFFFU) + br_ext_msb(w0, n0,  n1);
        s2 = (e2 & 0xFFFFU) + br_ext_msb(w0, p01, n2);
        s3 = (e3 & 0xFFFFU) + br_ext_msb(w0, c0,  n3);
        bit_pos -= sum0;

        uint32_t p45 = n4 + n5;
        uint32_t c4  = p45 + n6;
        uint32_t sum1 = c4 + n7;
        uint64_t w1 = (sum0 + sum1 <= 56U) ? (w0 << sum0) : br_load_msb64(bits, bit_pos);
        s4 = (e4 & 0xFFFFU) + br_ext_msb(w1, 0U,  n4);
        s5 = (e5 & 0xFFFFU) + br_ext_msb(w1, n4,  n5);
        s6 = (e6 & 0xFFFFU) + br_ext_msb(w1, p45, n6);
        s7 = (e7 & 0xFFFFU) + br_ext_msb(w1, c4,  n7);
        bit_pos -= sum1;

        i += 8U;
        o += 4U;
    }

    uint32_t st[NC16_N_WAYS] = { s0, s1, s2, s3, s4, s5, s6, s7 };
    while (i < n_syms) {
        uint32_t lane = i & 7U;
        uint32_t e = dt[st[lane]];
        uint8_t sym = (uint8_t)((e >> 24) & 0x0FU);
        uint32_t nb = (e >> 16) & 0xFFU;
        uint32_t base = e & 0xFFFFU;
        if (nb > bit_pos) return 0;
        st[lane] = (base + br_read_safe(bits, &bit_pos, nb)) & mask;
        if ((i & 1U) == 0U) dst[i >> 1] = sym;
        else dst[i >> 1] |= (uint8_t)(sym << 4);
        i++;
    }

    if (bit_pos != 0U) return 0;
    return n_syms;
}

/* -------------------------------------------------------------------------- */
/* BF16 / MXFP4 Helpers                                                       */
/* -------------------------------------------------------------------------- */

void nc16_bf16_split(const uint16_t *src, uint8_t *exp_out, uint8_t *sm_out, size_t n) {
    for (size_t i = 0; i < n; i++) {
        uint16_t v = src[i];
        exp_out[i] = (uint8_t)((v >> 7) & 0xFFU);
        sm_out[i]  = (uint8_t)(((v >> 8) & 0x80U) | (v & 0x7FU));
    }
}

void nc16_bf16_join(const uint8_t *exp_in, const uint8_t *sm_in, uint16_t *dst, size_t n) {
    for (size_t i = 0; i < n; i++) {
        uint16_t e  = (uint16_t)exp_in[i];
        uint16_t sm = (uint16_t)sm_in[i];
        dst[i] = (uint16_t)(((sm & 0x80U) << 8) | (e << 7) | (sm & 0x7FU));
    }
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
    uint8_t *w1_nib_alive, uint8_t *w1s_alive, uint8_t *w2_nib_alive) {

    /* Step 1: find dead columns j in w2 [768, 4096] where every row is 0x0 or 0x8. */
    uint8_t is_alive[NC16_EXPERT_HIDDEN_DIM];
    memset(is_alive, 0, sizeof(is_alive));

    for (uint32_t r = 0; r < NC16_EXPERT_IN_DIM; r++) {
        const uint8_t *row = w2_packed + (size_t)r * (NC16_EXPERT_HIDDEN_DIM / 2U);
        for (uint32_t b = 0; b < (NC16_EXPERT_HIDDEN_DIM / 2U); b++) {
            uint8_t byte = row[b];
            /* If (byte & 0x77) == 0, both nibbles are in {0x0, 0x8}. */
            if (byte & 0x77U) {
                if (byte & 0x07U) is_alive[2U * b] = 1U;
                if (byte & 0x70U) is_alive[2U * b + 1U] = 1U;
            }
        }
    }

    /* Step 2: build bitmap and dense alive column list */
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

    /* Step 3: extract canonicalized w1 rows and scales for alive neurons */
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

    /* Step 4: extract canonicalized w2 cols for alive neurons */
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

size_t nc16_decode_bf16_fused(const tans_table_t *tbl,
                              const uint8_t *exp_stream, size_t exp_stream_len,
                              const uint8_t *sm_raw, size_t n_elems,
                              uint16_t *dst_bf16) {
    if (!tbl || !exp_stream || !sm_raw || !dst_bf16) return 0;
    if (exp_stream_len < sizeof(tans_stream_hdr_t)) return 0;

    tans_stream_hdr_t hdr;
    memcpy(&hdr, exp_stream, sizeof(hdr));
    const uint32_t n_syms = hdr.n_syms;
    uint32_t bit_pos = hdr.bit_len;
    if ((size_t)n_syms != n_elems || n_syms == 0) return 0;

    const size_t avail_bytes = exp_stream_len - sizeof(tans_stream_hdr_t);
    if ((size_t)((bit_pos + 7U) >> 3) > avail_bytes) return 0;

    const uint8_t *bits = exp_stream + sizeof(tans_stream_hdr_t);
    const uint32_t *__restrict dt = tbl->dtable32;
    const uint32_t mask = (uint32_t)(tbl->table_size - 1U);

    uint32_t s0 = hdr.init_state[0] & mask;
    uint32_t s1 = hdr.init_state[1] & mask;
    uint32_t s2 = hdr.init_state[2] & mask;
    uint32_t s3 = hdr.init_state[3] & mask;
    uint32_t s4 = hdr.init_state[4] & mask;
    uint32_t s5 = hdr.init_state[5] & mask;
    uint32_t s6 = hdr.init_state[6] & mask;
    uint32_t s7 = hdr.init_state[7] & mask;

    uint32_t i = 0;
    while (i + 8U <= n_syms && bit_pos >= 120U) {
        uint32_t e0 = dt[s0]; uint32_t e1 = dt[s1];
        uint32_t e2 = dt[s2]; uint32_t e3 = dt[s3];
        uint32_t e4 = dt[s4]; uint32_t e5 = dt[s5];
        uint32_t e6 = dt[s6]; uint32_t e7 = dt[s7];

        uint64_t sm8;
        memcpy(&sm8, sm_raw + i, 8U);
        uint32_t m0 = (uint32_t)(sm8 & 0xFFU);
        uint32_t m1 = (uint32_t)((sm8 >> 8) & 0xFFU);
        uint32_t m2 = (uint32_t)((sm8 >> 16) & 0xFFU);
        uint32_t m3 = (uint32_t)((sm8 >> 24) & 0xFFU);
        uint32_t m4 = (uint32_t)((sm8 >> 32) & 0xFFU);
        uint32_t m5 = (uint32_t)((sm8 >> 40) & 0xFFU);
        uint32_t m6 = (uint32_t)((sm8 >> 48) & 0xFFU);
        uint32_t m7 = (uint32_t)((sm8 >> 56) & 0xFFU);

        dst_bf16[i + 0] = (uint16_t)(((m0 & 0x80U) << 8) | ((e0 >> 24) << 7) | (m0 & 0x7FU));
        dst_bf16[i + 1] = (uint16_t)(((m1 & 0x80U) << 8) | ((e1 >> 24) << 7) | (m1 & 0x7FU));
        dst_bf16[i + 2] = (uint16_t)(((m2 & 0x80U) << 8) | ((e2 >> 24) << 7) | (m2 & 0x7FU));
        dst_bf16[i + 3] = (uint16_t)(((m3 & 0x80U) << 8) | ((e3 >> 24) << 7) | (m3 & 0x7FU));
        dst_bf16[i + 4] = (uint16_t)(((m4 & 0x80U) << 8) | ((e4 >> 24) << 7) | (m4 & 0x7FU));
        dst_bf16[i + 5] = (uint16_t)(((m5 & 0x80U) << 8) | ((e5 >> 24) << 7) | (m5 & 0x7FU));
        dst_bf16[i + 6] = (uint16_t)(((m6 & 0x80U) << 8) | ((e6 >> 24) << 7) | (m6 & 0x7FU));
        dst_bf16[i + 7] = (uint16_t)(((m7 & 0x80U) << 8) | ((e7 >> 24) << 7) | (m7 & 0x7FU));

        uint32_t n0 = (e0 >> 16) & 0xFFU; uint32_t n1 = (e1 >> 16) & 0xFFU;
        uint32_t n2 = (e2 >> 16) & 0xFFU; uint32_t n3 = (e3 >> 16) & 0xFFU;
        uint32_t n4 = (e4 >> 16) & 0xFFU; uint32_t n5 = (e5 >> 16) & 0xFFU;
        uint32_t n6 = (e6 >> 16) & 0xFFU; uint32_t n7 = (e7 >> 16) & 0xFFU;

        uint64_t w0 = br_load_msb64(bits, bit_pos);
        uint32_t p01 = n0 + n1;
        uint32_t c0  = p01 + n2;
        uint32_t sum0 = c0 + n3;
        s0 = (e0 & 0xFFFFU) + br_ext_msb(w0, 0U,  n0);
        s1 = (e1 & 0xFFFFU) + br_ext_msb(w0, n0,  n1);
        s2 = (e2 & 0xFFFFU) + br_ext_msb(w0, p01, n2);
        s3 = (e3 & 0xFFFFU) + br_ext_msb(w0, c0,  n3);
        bit_pos -= sum0;

        uint32_t p45 = n4 + n5;
        uint32_t c4  = p45 + n6;
        uint32_t sum1 = c4 + n7;
        uint64_t w1 = (sum0 + sum1 <= 56U) ? (w0 << sum0) : br_load_msb64(bits, bit_pos);
        s4 = (e4 & 0xFFFFU) + br_ext_msb(w1, 0U,  n4);
        s5 = (e5 & 0xFFFFU) + br_ext_msb(w1, n4,  n5);
        s6 = (e6 & 0xFFFFU) + br_ext_msb(w1, p45, n6);
        s7 = (e7 & 0xFFFFU) + br_ext_msb(w1, c4,  n7);
        bit_pos -= sum1;

        i += 8U;
    }

    uint32_t st[NC16_N_WAYS] = { s0, s1, s2, s3, s4, s5, s6, s7 };
    while (i < n_syms) {
        uint32_t w = i & 7U;
        uint32_t e = dt[st[w]];
        uint32_t m = sm_raw[i];
        dst_bf16[i] = (uint16_t)(((m & 0x80U) << 8) | ((e >> 24) << 7) | (m & 0x7FU));
        uint32_t nb = (e >> 16) & 0xFFU;
        uint32_t base = e & 0xFFFFU;
        if (nb > bit_pos) return 0;
        st[w] = (base + br_read_safe(bits, &bit_pos, nb)) & mask;
        i++;
    }

    if (bit_pos != 0U) return 0;
    return n_syms;
}

size_t nc16_decode_bf16_tensor(const tans_table_t *tbl,
                               const uint8_t *exp_stream, size_t exp_stream_len,
                               const uint8_t *sm_raw, size_t n_elems,
                               uint16_t *dst_bf16, uint8_t *exp_scratch) {
    if (!exp_scratch) {
        return nc16_decode_bf16_fused(tbl, exp_stream, exp_stream_len, sm_raw, n_elems, dst_bf16);
    }
    if (!tbl || !exp_stream || !sm_raw || !dst_bf16) return 0;
    size_t got = tans_decode_8way(tbl, exp_stream, exp_stream_len, exp_scratch, n_elems);
    if (got != n_elems) return 0;
    nc16_bf16_join(exp_scratch, sm_raw, dst_bf16, n_elems);
    return n_elems;
}
