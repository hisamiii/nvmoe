#ifndef TANS_CODEC_H
#define TANS_CODEC_H

#include <stddef.h>
#include <stdint.h>
#include "nc16_format.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Per-symbol encoder entry (table_log=10, min_freq>=4 -> nb_bits in [0..8]) */
typedef struct tans_enc_sym {
    uint16_t cum;         /* cumulative norm_freq before s */
    uint16_t freq;        /* norm_freq[s] */
    uint8_t  nb_base;     /* table_log - highbit(freq) */
    uint8_t  pad[3];
} tans_enc_sym_t;

/* Compiled GPU-aligned tANS table (table_log=10, 1024 entries = exact 4096 B LUT).
 * Bit layout matches kernels/gpu/tans_ref.py and nc16_tans_{bf16,mxfp4}.loom bit-for-bit:
 *   bits [ 9: 0] = new_state_base (0..1023)
 *   bits [13:10] = nb_bits (0..8)
 *   bits [21:14] = mask = (1 << nb_bits) - 1 (0..255)
 *   lut_mxfp4: bits [31:24] = signed int8 kvalues_mxfp4[sym] (-12..+12)
 *   lut_bf16 : bits [30:23] = 8-bit BF16 exponent (pre-shifted to IEEE-754 FP32 exp)
 */
typedef struct tans_table {
    uint16_t       table_log;                       /* 10 */
    uint16_t       table_size;                      /* 1024 */
    uint16_t       alpha_size;                      /* 16 or 256 */
    uint16_t       is_mxfp4;                        /* 1 if MXFP4 nibble table */
    int16_t        norm_freq[NC16_MAX_ALPHA];       /* normalized frequencies summing to 1024 */
    uint32_t       lut_mxfp4[NC16_TABLE_SIZE];      /* 4096 B GPU LDS LUT (MXFP4) */
    uint32_t       lut_bf16[NC16_TABLE_SIZE];       /* 4096 B GPU LDS LUT (BF16 exp) */
    uint8_t        sym_at[NC16_TABLE_SIZE];         /* decoded symbol per state */
    tans_enc_sym_t esym[NC16_MAX_ALPHA];
    uint16_t       enc_state[NC16_TABLE_SIZE];      /* inverse map (s, y) -> state [0..1023] */
} tans_table_t;

/* Standard CRC32 (ISO 3309 / zlib polynomial 0xEDB88320) */
uint32_t nc16_crc32(const void *data, size_t len, uint32_t seed);

/* Normalize histogram counts[0..alpha_size-1] to sum strictly to (1 << table_log)
 * with every active symbol >= min_freq (falls back to 1 if active*min_freq > L).
 * Bit-identical to kernels/gpu/tans_ref.py:normalize_frequencies(). */
int tans_normalize_counts(const uint64_t *counts, uint32_t alpha_size,
                          uint32_t table_log, uint32_t min_freq,
                          int16_t *norm_freq_out);

/* Build full GPU-aligned encode + decode table from normalized frequencies.
 * Bit-identical LUTs & inverse encode states to kernels/gpu/tans_ref.py:TansTable. */
int tans_build_table(tans_table_t *tbl, const int16_t *norm_freq,
                     uint32_t alpha_size, uint32_t table_log);

/* Convenience: build table directly from a raw sample byte buffer. */
int tans_build_table_from_bytes(tans_table_t *tbl, const uint8_t *samples,
                                size_t n_samples, uint32_t alpha_size,
                                uint32_t table_log, uint32_t min_freq);

/* Upper bound (in uint32_t words) for wave64-interleaved u32 streams. */
size_t tans_w64_bf16_stream_bound(size_t n, size_t k);
size_t tans_w64_bf16_w2_zskip_stream_bound(size_t n, size_t k);
size_t tans_w64_mxfp4_rows_stream_bound(size_t n, size_t n_blocks);
size_t tans_w64_mxfp4_w2_zskip_stream_bound(size_t n_cols);

/* Pack BF16 matrix [n, k] (k % 16 == 0) into exact nc16_tans_bf16.loom GPU wire format.
 * Bit-identical to kernels/gpu/tans_ref.py:pack_tans_bf16_matrix().
 * Outputs:
 *   row_meta_out : [n * 3] int32
 *   stream_out   : up to stream_cap_words uint32_t (actual written in *stream_words_out)
 *   sm_out       : [ceil(n/64) * (k/16) * 64 * 16] uint8 (wave64 128-bit coalesced)
 * Returns 0 on success, negative on error. */
int tans_pack_bf16_w64(const tans_table_t *tbl, const uint16_t *w_bf16,
                       size_t n, size_t k,
                       int32_t *row_meta_out,
                       uint32_t *stream_out, size_t stream_cap_words,
                       size_t *stream_words_out,
                       uint8_t *sm_out);

/* Bit-exact CPU decoder for NC16_CODEC_BF16_TANS_W64 -> BF16 uint16 [n, k]. */
int tans_decode_bf16_w64(const tans_table_t *tbl, size_t n, size_t k,
                         const int32_t *row_meta,
                         const uint32_t *stream, size_t stream_words,
                         const uint8_t *sm_coalesced,
                         uint16_t *dst_bf16);

/* Pack BF16 w2 matrix [n, k] (n % 768 == 0) in K-major zero-skip GPU wire format.
 * Bit-identical to kernels/gpu/tans_ref.py:pack_tans_bf16_w2_zskip().
 * Outputs:
 *   col_off_out  : [k * (n/768)] int32
 *   stream_out   : up to stream_cap_words uint32_t (actual written in *stream_words_out)
 *   sm_i32_out   : [k * (n/768) * 64 * 3] int32 (12 B/lane)
 * Returns 0 on success, negative on error. */
int tans_pack_bf16_w2_zskip(const tans_table_t *tbl, const uint16_t *w_bf16,
                            size_t n, size_t k,
                            int32_t *col_off_out,
                            uint32_t *stream_out, size_t stream_cap_words,
                            size_t *stream_words_out,
                            int32_t *sm_i32_out);

/* Bit-exact CPU decoder for NC16_CODEC_BF16_W2_ZSKIP -> BF16 uint16 [n, k]. */
int tans_decode_bf16_w2_zskip(const tans_table_t *tbl, size_t n, size_t k,
                              const int32_t *col_off,
                              const uint32_t *stream, size_t stream_words,
                              const int32_t *sm_i32,
                              uint16_t *dst_bf16);

/* Pack MXFP4 rows [n, n_blocks, 32] nibbles + [n, n_blocks] E8M0 scales into exact
 * nc16_tans_mxfp4.loom GPU wire format (4-way tANS + interleaved 1-bit+escape E8M0).
 * If orig_col_map != NULL, packs orig_col_map[r] (0..4095) into p01 bits [15:10] & [31:26]
 * for dead-neuron-stripped w1 scatter; if NULL, bit-identical to tans_ref.pack_tans_mxfp4_rows(). */
int tans_pack_mxfp4_rows_w64(const tans_table_t *tbl,
                             const uint8_t *nibbles, const uint8_t *scales_e8m0,
                             size_t n, size_t n_blocks, uint8_t base_e8m0,
                             const uint16_t *orig_col_map,
                             int32_t *row_meta_out,
                             uint32_t *stream_out, size_t stream_cap_words,
                             size_t *stream_words_out);

/* Bit-exact CPU decoder for wave64 MXFP4 rows -> nibbles [n, n_blocks*32] & scales [n, n_blocks]. */
int tans_decode_mxfp4_rows_w64(const tans_table_t *tbl,
                               size_t n, size_t n_blocks, uint8_t base_e8m0,
                               const int32_t *row_meta,
                               const uint32_t *stream, size_t stream_words,
                               uint8_t *nibbles_out, uint8_t *scales_out);

/* Pack MXFP4 w2 [768, n_blocks*32] nibbles + [768, n_blocks] E8M0 scales in K-major
 * ReLU^2 zero-skip GPU wire format.
 * If alive_bitmap == NULL: packs all n_blocks*32 columns, bit-identical to
 *   kernels/gpu/tans_ref.py:pack_tans_mxfp4_w2_zskip().
 * If alive_bitmap != NULL: nibbles_in is compacted [768, n_alive] alive columns;
 *   only alive columns are encoded into stream_out, col_off_out[4096] maps each
 *   original column j (0 for dead cols), and scales_km_out is [128, 12, 64] i8. */
int tans_pack_mxfp4_w2_zskip(const tans_table_t *tbl,
                             const uint8_t *nibbles_in, const uint8_t *scales_e8m0,
                             size_t n_blocks,
                             const uint64_t *alive_bitmap, uint16_t n_alive,
                             int8_t *scales_km_out,
                             int32_t *col_off_out,
                             uint32_t *stream_out, size_t stream_cap_words,
                             size_t *stream_words_out);

/* Bit-exact CPU decoder for K-major zero-skip MXFP4 w2 -> nibbles [768, n_cols] & scales [768, n_blocks].
 * If alive_bitmap != NULL, dead columns in nibbles_out are filled with 0. */
int tans_decode_mxfp4_w2_zskip(const tans_table_t *tbl,
                               size_t n_blocks,
                               const uint64_t *alive_bitmap,
                               const int8_t *scales_km,
                               const int32_t *col_off,
                               const uint32_t *stream, size_t stream_words,
                               uint8_t *nibbles_out, uint8_t *scales_out);

/* Raw K-major column-contiguous MXFP4 w2 pack (v3 NC16_SLAB_FLAG_W2_RAW_KM).
 * Replaces the v2 per-column tANS tiles that expanded ~1.92x (20 bits of
 * (st0,st1) init state per lane + wave64 u32 row rounding = 765.4 B/col vs
 * 384 B/col raw). Stores each alive column as exactly 384 B of raw nibbles.
 *   nibbles_in   : [768, src_stride] canonicalized nibbles; src_stride = n_alive
 *                  when alive_bitmap != NULL (compacted alive order), else n_cols.
 *   scales_e8m0  : [768, n_blocks] E8M0 scales (original block layout).
 *   alive_bitmap : [NC16_ALIVE_BITMAP_WORDS] u64, bit j = 1 iff original column j
 *                  is alive; NULL packs all n_blocks*32 columns.
 *   n_alive      : live column count (only used when alive_bitmap != NULL).
 * Outputs:
 *   scales_km_out : [n_blocks, 12, 64] i8 (same K-major transpose as tANS path)
 *   col_rank_out  : [n_cols] u16 alive-rank per original column (0 for dead)
 *   raw_out       : n_alive * 384 B; alive column c at raw_out + c*384, byte j
 *                   holds nibbles of rows 2j (lo) and 2j+1 (hi).
 * Returns 0 on success, negative on error. */
int nc16_pack_mxfp4_w2_raw_km(const uint8_t *nibbles_in, const uint8_t *scales_e8m0,
                              size_t n_blocks,
                              const uint64_t *alive_bitmap, uint16_t n_alive,
                              int8_t *scales_km_out,
                              uint16_t *col_rank_out,
                              uint8_t *raw_out, size_t raw_cap_bytes,
                              size_t *raw_bytes_out);

/* Bit-exact CPU decoder for v3 raw K-major MXFP4 w2 -> nibbles [768, n_cols]
 * (original column order, dead columns filled with 0) & scales [768, n_blocks]. */
int nc16_decode_mxfp4_w2_raw_km(size_t n_blocks,
                                const uint64_t *alive_bitmap,
                                const int8_t *scales_km,
                                const uint16_t *col_rank,
                                const uint8_t *raw, size_t raw_bytes,
                                uint8_t *nibbles_out, uint8_t *scales_out);

/* Choose optimal base_e8m0 in 0..254 maximizing count[b] + count[b+1] for 1-bit E8M0 prefix code. */
uint8_t nc16_best_base_e8m0(const uint8_t *scales, size_t n);

/* Helper: unpack packed MXFP4 bytes -> canonicalized nibbles (-0.0 -> +0.0). */
uint32_t nc16_mxfp4_unpack_canon(const uint8_t *packed, uint8_t *nib_out, size_t n_bytes);

/* Helper: pack nibbles [n_nib] back into packed MXFP4 bytes [n_nib/2]. */
void nc16_mxfp4_pack_nibbles(const uint8_t *nib_in, uint8_t *packed_out, size_t n_nib);

/* Fused expert dead-neuron strip + canonicalization.
 * Also optionally writes alive_idx_out[0..*n_alive_out-1] (original 0..4095 indices). */
uint32_t nc16_strip_and_canon_expert(
    const uint8_t *w1_packed, const uint8_t *w1_scale,
    const uint8_t *w2_packed,
    uint64_t alive_bitmap[NC16_ALIVE_BITMAP_WORDS],
    uint16_t *n_alive_out,
    uint16_t *alive_idx_out,
    uint8_t *w1_nib_alive, uint8_t *w1s_alive, uint8_t *w2_nib_alive);

/* ========================================================================== */
/* NC16-v4 Codec API (100% bit-exact, 0 bit error)                            */
/*   1. Dense BF16 v4: escape-symbol table_log=10 + length-sorted wave64      */
/*   2. Routed MXFP4 v4: dual-bucket table_log=9 (4 KiB LDS) + wave64 E8M0    */
/*      scales + length-sorted w1 + W2-ZSKIP-1L & W2-ROWMAJOR                 */
/* ========================================================================== */

#define NC16_ESC_SYM_NONE 0xFFFFU

typedef struct tans_bf16_v4_table {
    uint16_t     esc_sym;        /* 0..255 or NC16_ESC_SYM_NONE */
    uint16_t     n_kept;         /* count of non-escaped symbols */
    uint8_t      is_kept[256];   /* 1 if symbol encoded directly, 0 if escaped */
    tans_table_t base;           /* table_log=10 LUT; bit[31]=1 on esc_sym states */
} tans_bf16_v4_table_t;

typedef struct tans_v4_table {
    uint16_t       alpha_size;
    uint16_t       is_mxfp4;
    int16_t        norm_freq[NC16_MAX_ALPHA];
    uint32_t       lut[NC16_V4_TABLE_SIZE];      /* 2048 B: [31:24]=kval/sym | [22:14]=mask | [13:10]=nb | [8:0]=base */
    uint8_t        sym_at[NC16_V4_TABLE_SIZE];
    tans_enc_sym_t esym[NC16_MAX_ALPHA];
    uint16_t       enc_state[NC16_V4_TABLE_SIZE];
} tans_v4_table_t;

typedef struct tans_v4_dual_table {
    tans_v4_table_t bkt[2];
    uint32_t        lut_combined[NC16_TABLE_SIZE]; /* exact 4096 B LDS LUT: [0..511]=bkt0, [512..1023]=bkt1 */
} tans_v4_dual_table_t;

/* Build Dense BF16 v4 escape-symbol table_log=10 table.
 * If esc_thresh <= 0.0, auto-selects threshold minimizing exact expected bits
 * (kept + escape overhead). Sets bit[31]=1 on all LUT entries for esc_sym. */
int tans_bf16_v4_build_table(tans_bf16_v4_table_t *tbl, const uint64_t *counts,
                             double esc_thresh, uint32_t min_freq);

/* Reconstruct Dense BF16 v4 table from on-disk norm_freq[256] + esc_sym. */
int tans_bf16_v4_build_from_norm(tans_bf16_v4_table_t *tbl, const int16_t *norm_freq,
                                 uint32_t esc_sym);

/* Stream upper bound (u32 words) for NC16_CODEC_BF16_TANS_V4. */
size_t tans_bf16_v4_stream_bound(size_t n, size_t k);

/* Pack BF16 matrix [n, k] (k % 16 == 0) into NC16-v4 escape-sym length-sorted wave64:
 *   row_meta2_out : [n * 2] u32 (m0 = st0|(st1<<10)|(st2<<20), m1 = st3|(orig_row<<10))
 *   grp_base_out  : [ceil(n/64)] u32
 *   stream_out    : wave64-interleaved u32 with inline 8-bit escapes + single +2 tail sentinel
 *   sm_out        : [ceil(n/64) * (k/16) * 64 * 16] u8 in sorted row order */
int tans_pack_bf16_v4(const tans_bf16_v4_table_t *tbl, const uint16_t *w_bf16,
                      size_t n, size_t k,
                      uint32_t *row_meta2_out,
                      uint32_t *grp_base_out,
                      uint32_t *stream_out, size_t stream_cap_words,
                      size_t *stream_words_out,
                      uint8_t *sm_out);

/* Bit-exact CPU decoder for NC16_CODEC_BF16_TANS_V4 -> BF16 [n, k]. */
int tans_decode_bf16_v4(const tans_bf16_v4_table_t *tbl, size_t n, size_t k,
                        const uint32_t *row_meta2, const uint32_t *grp_base,
                        const uint32_t *stream, size_t stream_words,
                        const uint8_t *sm_coalesced,
                        uint16_t *dst_bf16);

/* Build table_log=9 table (MXFP4 nibble bucket or E8M0 scale table). */
int tans_v4_build_table(tans_v4_table_t *tbl, const uint64_t *counts,
                        uint32_t alpha_size, uint32_t min_freq, uint32_t is_mxfp4);
int tans_v4_build_table_from_norm(tans_v4_table_t *tbl, const int16_t *norm_freq,
                                  uint32_t alpha_size, uint32_t is_mxfp4);

/* Build dual-bucket MXFP4 table_log=9 (2 x 512 x u32 = exact 4096 B LDS LUT). */
int tans_v4_build_dual_table(tans_v4_dual_table_t *dtbl,
                             const uint64_t *counts0, const uint64_t *counts1,
                             uint32_t min_freq);
int tans_v4_build_dual_from_norm(tans_v4_dual_table_t *dtbl,
                                 const int16_t *norm_freq_32);

/* Wave64-interleaved E8M0 scale tANS (100% GPU & CPU decodable, ~10 KB vs 98 KB raw).
 * Input/output layout: [n_per_lane, 64] u8 (lane l owns scales[t*64 + l]). */
size_t tans_v4_scales_w64_bound(size_t n_per_lane);
int tans_v4_pack_scales_w64(const tans_v4_table_t *sc_tbl,
                            const uint8_t *scales_n_x_64, size_t n_per_lane,
                            uint16_t init_states_out[64],
                            uint32_t *stream_out, size_t cap_words,
                            size_t *words_out);
int tans_v4_decode_scales_w64(const tans_v4_table_t *sc_tbl, size_t n_per_lane,
                              const uint16_t init_states[64],
                              const uint32_t *stream, size_t stream_words,
                              uint8_t *scales_out);

/* Routed MXFP4 v4 w1: dual-bucket table_log=9, length-sorted wave64, 8B row_meta2 + 4B grp_base.
 * If inline_scales == 0, scales are stored separately via tans_v4_pack_scales_w64 (sorted order). */
size_t tans_v4_w1_stream_bound(size_t n_rows, size_t n_blocks);
int tans_v4_pack_w1_w64_sorted(const tans_v4_dual_table_t *dtbl,
                               const uint8_t *nibbles, const uint8_t *scales_e8m0,
                               size_t n_rows, size_t n_blocks, uint8_t base_e8m0,
                               const uint16_t *orig_col_map, int inline_scales,
                               uint32_t *row_meta2_out,
                               uint32_t *grp_base_out,
                               uint32_t *stream_out, size_t cap_words,
                               size_t *words_out,
                               uint32_t *sorted_order_out);
int tans_v4_decode_w1_w64_sorted(const tans_v4_dual_table_t *dtbl,
                                 size_t n_rows, size_t n_blocks, uint8_t base_e8m0,
                                 int inline_scales,
                                 const uint8_t *ext_scales_sorted,
                                 const uint32_t *row_meta2,
                                 const uint32_t *grp_base,
                                 const uint32_t *stream, size_t stream_words,
                                 uint8_t *nibbles_out,
                                 uint8_t *scales_out,
                                 uint16_t *orig_col_out);

/* Routed MXFP4 v4 w2 ZSKIP-1L: 1-lane 2-way dual-bucket table_log=9 per alive col. */
size_t tans_v4_w2_zskip_1l_bound(uint16_t n_alive);
int tans_v4_pack_w2_zskip_1l(const tans_v4_dual_table_t *dtbl,
                             const uint8_t *w2_nib_alive,
                             const uint8_t *w2_scales,
                             const uint16_t *alive_idx, uint16_t n_alive,
                             uint8_t base_e8m0,
                             uint32_t *col_off_out,
                             uint32_t *stream_out, size_t cap_words,
                             size_t *words_out);
int tans_v4_decode_w2_zskip_1l(const tans_v4_dual_table_t *dtbl,
                               const uint8_t *w2_scales,
                               const uint16_t *alive_idx, uint16_t n_alive,
                               uint8_t base_e8m0,
                               const uint32_t *col_off,
                               const uint32_t *stream, size_t stream_words,
                               uint8_t *w2_nib_alive_out);

/* Routed MXFP4 v4 w2 ROWMAJOR: 768 x n_alive 4-way wave64 length-sorted dual-bucket. */
size_t tans_v4_w2_rm_bound(uint16_t n_alive);
int tans_v4_pack_w2_rm_w64(const tans_v4_dual_table_t *dtbl,
                           const uint8_t *w2_nib_alive,
                           const uint8_t *w2_scales,
                           const uint16_t *alive_idx, uint16_t n_alive,
                           uint8_t base_e8m0,
                           uint32_t *row_meta2_out,
                           uint32_t *grp_base_out,
                           uint32_t *stream_out, size_t cap_words,
                           size_t *words_out);
int tans_v4_decode_w2_rm_w64(const tans_v4_dual_table_t *dtbl,
                             const uint8_t *w2_scales,
                             const uint16_t *alive_idx, uint16_t n_alive,
                             uint8_t base_e8m0,
                             const uint32_t *row_meta2,
                             const uint32_t *grp_base,
                             const uint32_t *stream, size_t stream_words,
                             uint8_t *w2_nib_alive_out);

#ifdef __cplusplus
}
#endif

#endif /* TANS_CODEC_H */
