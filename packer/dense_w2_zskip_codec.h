/* Copyright 2026 NemoChonk-16G Contributors
 * NC16-DWZ: column-wise ReLU^2 zero-skip codec for dense/shared BF16 w2
 * matrices [N, K] (N % 64 == 0, chain steps S = N/64 % 16 == 0).
 *
 * Format (per tensor):
 *   - Transposed K-major layout: for each input column k, the N weights
 *     W[0..N-1, k] are split into 64 independent chains; lane l's chain
 *     covers rows 64*s + l for s = 0..S-1 (S = 48 for N = 3072), serialized
 *     in ascending s. Each chain is an independent 2-way interleaved tANS
 *     (table_log=10, v5 BFK2 symbol set: 60 hot symbols + inline 10-bit
 *     escape) unit, so a column with a[k] == 0 is skipped in full: zero
 *     stream words, zero sm6 words, zero decode work for that column.
 *   - Chain bitstream (LSB-first u32 words, lane-fastest tile
 *     stream[col_off[k] + wi*64 + l]): word0 = st0[9:0] | st1[19:10] |
 *     payload[31:20]; then per pair j = 0..S/2-1 (decode order):
 *     [escape_even 10b if escaped][escape_odd 10b if escaped]
 *     [tANS op even][tANS op odd]. Escape raw = (de << 2) | m2 (10 bits).
 *   - sm6 side stream: exact existing k1zskip K16-tile layout, n_tiles = S/16
 *     tiles per column, tile t at sm6[(k*n_tiles + t)*192 + p*64 + l]
 *     (p = 0..2 planes, 64 lanes, lane-fastest => coalesced 256 B/plane).
 *   - O(1) column directory: col_off[K] u32 (stream word offset),
 *     col_ml[K] u16 (padded tile height in words), base_col[K] u8
 *     (per-column exponent base) = 7 B/column.
 *
 * Bit-exactness: decode reproduces the input BF16 words exactly (memcmp 0).
 * GEMV parity: summing fma(w, a[k], acc) over active k only (ascending)
 * is bit-identical to the full ascending sum because skipped terms are
 * exact +-0.0 products that never change an fp32 accumulator.
 */

#ifndef NC16_PACKER_DENSE_W2_ZSKIP_CODEC_H_
#define NC16_PACKER_DENSE_W2_ZSKIP_CODEC_H_

#include <stddef.h>
#include <stdint.h>

#include "tans_codec.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct dwz_info {
    uint32_t n_rows;        /* N (multiple of 64) */
    uint32_t k_in;          /* K */
    uint32_t chain_steps;   /* S = N/64 (48 for N=3072) */
    uint32_t n_tiles;       /* S/16 sm6 K16 tiles per column (3 for S=48) */
    uint64_t stream_words;  /* total u32 words in stream (incl. 64-word sentinel) */
    uint64_t sm6_words;     /* total u32 words in sm6 = K * n_tiles * 192 */
    uint64_t dir_bytes;     /* col_off 4B + col_ml 2B + base_col 1B per column */
    uint64_t payload_bytes; /* stream*4 + sm6*4 (excl. directory and LUT) */
    uint64_t total_bytes;   /* payload + directory (+ 4096 B LUT if embedded) */
    uint64_t sum_lane_words;/* sum of per-chain word counts (pre-padding) */
    uint64_t tile_words;    /* sum of padded column tile words (excl. sentinel) */
} dwz_info_t;

/* Upper bound in u32 words for the DWZ stream of an [N, K] tensor. */
size_t dwz_stream_bound(uint32_t n_rows, uint32_t k_in);

/* Deterministic per-column exponent base: exact optimum over all 256
 * candidates minimizing the number of escaped weights in that column
 * (ties broken toward the lower base). */
void dwz_compute_base_col(const uint16_t* w_bf16, uint32_t n_rows, uint32_t k_in,
                          uint8_t* base_col_out);

/* Encode raw BF16 w [N*K] row-major into DWZ form.
 *   tbl       : v5 BFK2 table for this tensor (tans_bf16_v5_build_table on the
 *               SHIFT_COL symbol histogram with the same base_col).
 *   base_col  : [K] u8 per-column exponent base (dwz_compute_base_col or the
 *               .nc16 v5 on-disk base vector).
 * Outputs: col_off_out[K] u32, col_ml_out[K] u16, stream_out (cap words),
 * sm6_out[K * n_tiles * 192] u32. Returns 0 on success, negative on error. */
int dwz_encode(const tans_bf16_v5_table_t* tbl, const uint16_t* w_bf16,
               uint32_t n_rows, uint32_t k_in, const uint8_t* base_col,
               uint32_t* col_off_out, uint16_t* col_ml_out,
               uint32_t* stream_out, size_t stream_cap_words,
               size_t* stream_words_out, uint32_t* sm6_out, dwz_info_t* info_out);

/* CPU reference decoder: DWZ -> BF16 [N*K] row-major, bit-exact (memcmp 0).
 * Mirrors the GPU kernel decode semantics exactly. */
int dwz_decode(const tans_bf16_v5_table_t* tbl, uint32_t n_rows, uint32_t k_in,
               const uint8_t* base_col, const uint32_t* col_off,
               const uint16_t* col_ml, const uint32_t* stream_u32,
               size_t stream_words, const uint32_t* sm6, uint16_t* dst_bf16);

/* CPU GEMV bit-exactness prover.
 *   y_full[n]  = ascending k=0..K-1   fma(w[n,k], a[k], acc)
 *   y_zskip[n] = ascending k, a[k]!=0 fma(w[n,k], a[k], acc)
 * Returns 0 when the two outputs are bit-identical (memcmp == 0), 1 otherwise.
 * Optionally fills y_full_out / y_zskip_out (each [N] f32). */
int dwz_gemv_parity(const uint16_t* w_bf16, uint32_t n_rows, uint32_t k_in,
                    const float* a, float* y_full_out, float* y_zskip_out);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif  /* NC16_PACKER_DENSE_W2_ZSKIP_CODEC_H_ */
