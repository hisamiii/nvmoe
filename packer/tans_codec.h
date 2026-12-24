#ifndef TANS_CODEC_H
#define TANS_CODEC_H

#include <stddef.h>
#include <stdint.h>
#include "nc16_format.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Canonical 4 KiB decode LUT entry for 16-symbol (4-bit MXFP4 nibble) tables:
 *   bits 15..12 : symbol (0..15)
 *   bits 11..0  : y in [norm_freq[sym], 2*norm_freq[sym] - 1]
 *   nbBits      = table_log - (31 - clz(y))
 *   newStateBase= (y << nbBits) - (1 << table_log)
 *   sizeof(dtable16) = 2048 * 2 = 4096 bytes (exact 4 KiB L1-resident LUT).
 */
typedef uint16_t tans_dentry16_t;

/* Fast decode LUT entry for up to 256-symbol tables:
 *   bits 31..24 : symbol (0..255)
 *   bits 23..16 : nbBits (0..11)
 *   bits 15..0  : newStateBase (0..2047)
 *   sizeof(dtable32) = 2048 * 4 = 8192 bytes (L1D-resident on Zen 5 / LDS on RDNA3.5).
 */
typedef uint32_t tans_dentry32_t;

/* Per-symbol encoder entry */
typedef struct tans_enc_sym {
    uint32_t thresh;      /* norm_freq[s] << k */
    uint16_t cum;         /* cumulative norm_freq before s */
    uint16_t freq;        /* norm_freq[s] */
    uint8_t  k;           /* max nbBits = table_log - highbit(freq) */
    uint8_t  pad[3];
} tans_enc_sym_t;

/* Compiled codec table (usable for both encode and decode) */
typedef struct tans_table {
    uint16_t        table_log;
    uint16_t        table_size;                       /* 1 << table_log */
    uint16_t        alpha_size;                       /* <= 256 */
    uint16_t        is_nibble16;                      /* 1 if alpha_size <= 16 */
    int16_t         norm_freq[NC16_MAX_ALPHA];        /* normalized frequencies */
    tans_dentry16_t dtable16[NC16_TABLE_SIZE];        /* 4096 B canonical LUT */
    tans_dentry32_t dtable32[NC16_TABLE_SIZE];        /* 8192 B fast LUT */
    tans_enc_sym_t  esym[NC16_MAX_ALPHA];
    uint16_t        enc_state[NC16_TABLE_SIZE];       /* inverse map -> state [0..L-1] */
} tans_table_t;

/* On-stream header preceding every 8-way interleaved tANS bitstream (24 bytes).
 * Single contiguous forward-readable bitstream shared across all 8 lanes so all
 * lanes hit the exact same sequential L1D cache line with zero DTLB pressure. */
typedef struct __attribute__((packed)) tans_stream_hdr {
    uint32_t n_syms;                                  /* number of decoded symbols */
    uint32_t bit_len;                                 /* exact bits in bitstream */
    uint16_t init_state[NC16_N_WAYS];                 /* initial states [0..2047] */
} tans_stream_hdr_t;

/* Standard CRC32 (ISO 3309 / zlib polynomial 0xEDB88320) */
uint32_t nc16_crc32(const void *data, size_t len, uint32_t seed);

/* Normalize raw histogram counts[0..alpha_size-1] so sum == (1 << table_log).
 * Guarantees every symbol with counts[s] > 0 gets norm_freq[s] >= 1.
 * Returns 0 on success, negative on error. */
int tans_normalize_counts(const uint64_t *counts, uint32_t alpha_size,
                          uint32_t table_log, int16_t *norm_freq_out);

/* Build full encode + decode tables from normalized frequencies.
 * Returns 0 on success, negative on error. */
int tans_build_table(tans_table_t *tbl, const int16_t *norm_freq,
                     uint32_t alpha_size, uint32_t table_log);

/* Convenience: build table directly from a raw sample byte buffer (each byte in 0..alpha_size-1). */
int tans_build_table_from_bytes(tans_table_t *tbl, const uint8_t *samples,
                                size_t n_samples, uint32_t alpha_size,
                                uint32_t table_log);

/* Upper bound on encoded byte size (header + worst-case bitstream + tail guard). */
size_t tans_compress_bound(size_t n_syms, uint32_t table_log);

/* Encode n_syms symbols (each byte in 0..alpha_size-1) using 8-way interleaved tANS.
 * Returns encoded byte count (> 0) on success, 0 on error (e.g. dst_cap too small). */
size_t tans_encode_8way(const tans_table_t *tbl, const uint8_t *src, size_t n_syms,
                        uint8_t *dst, size_t dst_cap);

/* Decode 8-way interleaved tANS stream using fast dtable32 (8 KiB L1-resident LUT).
 * Returns decoded symbol count on success, 0 on error. */
size_t tans_decode_8way(const tans_table_t *tbl, const uint8_t *src, size_t src_len,
                        uint8_t *dst, size_t dst_cap);

/* Decode 8-way interleaved tANS stream of 4-bit nibbles (alpha <= 16) directly using
 * the canonical 4 KiB dtable16 LUT, emitting unpacked nibble bytes (0..15).
 * Returns decoded symbol count on success, 0 on error. */
size_t tans_decode_8way_nibble16(const tans_table_t *tbl, const uint8_t *src, size_t src_len,
                                 uint8_t *dst, size_t dst_cap);

/* Decode 8-way interleaved tANS stream of 4-bit nibbles directly into PACKED MXFP4 bytes
 * (low nibble = even sym, high nibble = odd sym) using fast dtable32.
 * dst_cap is in BYTES (must be >= (n_syms + 1) / 2).
 * Returns decoded symbol count on success, 0 on error. */
size_t tans_decode_8way_nibble_packed(const tans_table_t *tbl, const uint8_t *src, size_t src_len,
                                      uint8_t *dst, size_t dst_cap);

/* Helper: split BF16 uint16 array into exp[n] and sign_mant[n] arrays. */
void nc16_bf16_split(const uint16_t *src, uint8_t *exp_out, uint8_t *sm_out, size_t n);

/* Helper: reconstruct BF16 uint16 array from exp[n] and sign_mant[n] arrays (bit-exact). */
void nc16_bf16_join(const uint8_t *exp_in, const uint8_t *sm_in, uint16_t *dst, size_t n);

/* Helper: unpack packed MXFP4 byte array [rows, cols/2] into nibbles [rows, cols],
 * canonicalizing -0.0 (0x8) -> +0.0 (0x0). Returns count of canonicalized -0.0 nibbles. */
uint32_t nc16_mxfp4_unpack_canon(const uint8_t *packed, uint8_t *nib_out, size_t n_bytes);

/* Helper: pack nibbles [n_nib] (even count) back into packed MXFP4 bytes [n_nib/2]. */
void nc16_mxfp4_pack_nibbles(const uint8_t *nib_in, uint8_t *packed_out, size_t n_nib);

/* Helper: fused expert pack step.
 * Given raw w1[4096, 384], w1s[4096, 24], w2[768, 2048], w2s[768, 128]:
 * - identifies dead w2 columns (all rows in {0x0, 0x8})
 * - fills alive_bitmap[64] (512 B) and *n_alive_out
 * - writes canonicalized w1_nib_alive [n_alive * 768], w1s_alive [n_alive * 24],
 *   and w2_nib_alive [768 * n_alive].
 * Returns count of canonicalized -0.0 nibbles in alive w1 + alive w2. */
uint32_t nc16_strip_and_canon_expert(
    const uint8_t *w1_packed, const uint8_t *w1_scale,
    const uint8_t *w2_packed,
    uint64_t alive_bitmap[NC16_ALIVE_BITMAP_WORDS],
    uint16_t *n_alive_out,
    uint8_t *w1_nib_alive, uint8_t *w1s_alive, uint8_t *w2_nib_alive);

/* Helper: decode BF16 tensor (exp tANS stream + raw sm u8) directly into BF16 uint16 output.
 * Fuses exponent tANS decode with BF16 sign|mantissa reconstruction in registers (single pass).
 * Returns number of BF16 elements decoded, or 0 on error. */
size_t nc16_decode_bf16_tensor(const tans_table_t *tbl,
                               const uint8_t *exp_stream, size_t exp_stream_len,
                               const uint8_t *sm_raw, size_t n_elems,
                               uint16_t *dst_bf16, uint8_t *exp_scratch);

/* Fused single-pass BF16 decode (zero scratch buffer needed). */
size_t nc16_decode_bf16_fused(const tans_table_t *tbl,
                              const uint8_t *exp_stream, size_t exp_stream_len,
                              const uint8_t *sm_raw, size_t n_elems,
                              uint16_t *dst_bf16);

#ifdef __cplusplus
}
#endif

#endif /* TANS_CODEC_H */
