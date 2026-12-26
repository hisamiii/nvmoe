#ifndef SHANNON_FAST_CODEC_H
#define SHANNON_FAST_CODEC_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ==========================================================================
 * Frontier GPU-Native Bit-Exact Codec Suite (gfx1151 Wave64)
 *
 * 4 genuinely distinct codec families for BOTH Dense BF16 and Routed MXFP4:
 *   F1: ZLD-64   (Wave64 In-Register Zero-LDS, tlog=6 L=64 via ds_bpermute)
 *   F2: rANS-W64 (Multi-Stream 16b-renorm Register-rANS, tlog=11/10, v_mad_u24)
 *   F3: HUF-2X   (Zero-State-Chain Canonical Huffman + 2-Symbol Super-LUT / Pair)
 *   F4: BPL-SPLIT(Conditional k=3 Bitplane BF16 + Sign-Plane Paired-Mag MXFP4)
 *
 * All codecs are 100% bit-exact (memcmp == 0 on all 65,536 BF16 bit patterns
 * and all canonicalized MXFP4 nibbles) and match the .loom gfx1151 GPU kernels
 * bit-for-bit.
 * ========================================================================== */

#define SFC_SHIFT_CONST 0
#define SFC_SHIFT_ROW   1
#define SFC_SHIFT_COL   2

/* CRC32C (Castagnoli) for v6 wire integrity — declared in include/nc16_format.h too */
uint32_t nc16_crc32c(const void *data, size_t len, uint32_t seed);

/* ---- Common frequency normalization (exact KL-minimizing) ---- */
int sfc_norm_freq_kl(const uint64_t *counts, uint32_t alpha, uint32_t L,
                     uint32_t min_freq, uint16_t *norm_out);

/* ---- Common Package-Merge length-limited canonical Huffman ---- */
int sfc_build_huff_lens(const uint64_t *counts, uint32_t alpha, uint32_t max_len,
                        uint8_t *lens_out);

/* ==========================================================================
 * FAMILY 1: ZLD-64 (Wave64 In-Register Zero-LDS, tlog=6, L=64)
 * ========================================================================== */

#define SFC_BF16_ZLD_ALPHA 18U
#define SFC_ZLD_TLOG       6U
#define SFC_ZLD_L          64U

typedef struct sfc_bf16_zld_tbl {
    uint16_t freq[32];
    uint16_t cum[32];
    uint32_t lut[64]; /* [5:0]=bias | [11:6]=freq | [16:12]=sym | [26:21]=em_sh21 | [31]=special */
} sfc_bf16_zld_tbl_t;

void sfc_bf16_zld_count(const uint16_t *w, size_t n, size_t k,
                        int shift_mode, const uint8_t *base_arr,
                        uint64_t counts_out[32]);
int  sfc_bf16_zld_build(sfc_bf16_zld_tbl_t *tbl, const uint64_t counts[32]);
size_t sfc_bf16_zld_stream_bound(size_t n, size_t k);
int  sfc_bf16_zld_pack(const sfc_bf16_zld_tbl_t *tbl, const uint16_t *w,
                       size_t n, size_t k, int shift_mode, const uint8_t *base_arr,
                       int sort_rows,
                       uint32_t *init_st_out,   /* [n * 2] u32: x0, x1 */
                       uint32_t *orig_row_out,  /* [n] u32 */
                       uint32_t *grp_base_out,  /* [ceil(n/64)] u32 (u32 words) */
                       uint32_t *stream_out, size_t cap_u32, size_t *words_out,
                       uint32_t *sm6_out,       /* [ceil(n/64) * (k/16) * 3 * 64] u32 */
                       uint8_t  *base_sorted_out);
int  sfc_bf16_zld_decode(const sfc_bf16_zld_tbl_t *tbl, size_t n, size_t k,
                         int shift_mode, const uint8_t *base_sorted,
                         const uint32_t *init_st, const uint32_t *orig_row,
                         const uint32_t *grp_base,
                         const uint32_t *stream, size_t stream_u32,
                         const uint32_t *sm6, uint16_t *dst_bf16);

typedef struct sfc_mx4_zld_tbl {
    uint16_t freq[2][8];
    uint16_t cum[2][8];
    uint32_t lut[2][64]; /* [5:0]=bias | [11:6]=freq | [15:12]=mag | [23:16]=abs_kval */
} sfc_mx4_zld_tbl_t;

void sfc_mx4_zld_count(const uint8_t *nib, const uint8_t *scales,
                       size_t n_rows, size_t n_blocks, uint8_t base_e8m0,
                       int is_w2, const uint16_t *alive_idx, size_t n_alive,
                       uint64_t counts_out[2][8]);
int  sfc_mx4_zld_build(sfc_mx4_zld_tbl_t *tbl, const uint64_t counts[2][8]);
size_t sfc_mx4_zld_stream_bound(size_t n_rows, size_t n_cols);
int  sfc_mx4_zld_pack_w1(const sfc_mx4_zld_tbl_t *tbl,
                         const uint8_t *nib, const uint8_t *scales,
                         size_t n_rows, size_t n_blocks, uint8_t base_e8m0,
                         const uint16_t *orig_col_map,
                         uint32_t *init_st_out,   /* [n_rows] u32 (1 state/row!) */
                         uint16_t *orig_col_out,  /* [n_rows] u16 */
                         uint32_t *grp_base_out,  /* [ceil(n_rows/64)] u32 (u16 idx) */
                         uint16_t *stream_out, size_t cap_u16, size_t *u16_out,
                         uint32_t *sort_order_out);
int  sfc_mx4_zld_decode_w1(const sfc_mx4_zld_tbl_t *tbl,
                           size_t n_rows, size_t n_blocks, uint8_t base_e8m0,
                           const uint8_t *scales_sorted,
                           const uint32_t *init_st, const uint32_t *grp_base,
                           const uint16_t *stream, size_t stream_u16,
                           uint8_t *nib_out);
int  sfc_mx4_zld_pack_w2_rm(const sfc_mx4_zld_tbl_t *tbl,
                            const uint8_t *w2_nib, const uint8_t *w2_scales,
                            const uint16_t *alive_idx, uint16_t n_alive,
                            uint8_t base_e8m0, uint32_t ksplit,
                            uint32_t *init_st_out,  /* [ksplit * 768] u32 */
                            uint16_t *orig_row_out, /* [ksplit * 768] u16 */
                            uint32_t *grp_base_out, /* [ksplit * 12] u32 (u16 idx) */
                            uint16_t *stream_out, size_t cap_u16, size_t *u16_out);
int  sfc_mx4_zld_decode_w2_rm(const sfc_mx4_zld_tbl_t *tbl,
                              const uint8_t *w2_scales,
                              const uint16_t *alive_idx, uint16_t n_alive,
                              uint8_t base_e8m0, uint32_t ksplit,
                              const uint32_t *init_st, const uint16_t *orig_row,
                              const uint32_t *grp_base,
                              const uint16_t *stream, size_t stream_u16,
                              uint8_t *w2_nib_out);

/* ==========================================================================
 * FAMILY 2: rANS-W64 (Interleaved 16b-Renorm Register-rANS, tlog=11 / 10)
 * ========================================================================== */

#define SFC_BF16_RANS_ALPHA 61U
#define SFC_BF16_RANS_DMIN  (-11)
#define SFC_BF16_RANS_DMAX  3
#define SFC_BF16_RANS_ESC   60U
#define SFC_BF16_RANS_TLOG  11U
#define SFC_BF16_RANS_L     2048U

typedef struct sfc_bf16_rans_tbl {
    uint16_t freq[64];
    uint16_t cum[64];
    uint32_t lut[2048]; /* [10:0]=bias | [21:11]=freq | [27:22]=sym | [31]=is_esc */
} sfc_bf16_rans_tbl_t;

void sfc_bf16_rans_count(const uint16_t *w, size_t n, size_t k,
                         int shift_mode, const uint8_t *base_arr,
                         uint64_t counts_out[64]);
int  sfc_bf16_rans_build(sfc_bf16_rans_tbl_t *tbl, const uint64_t counts[64]);
size_t sfc_bf16_rans_stream_bound(size_t n, size_t k);
int  sfc_bf16_rans_pack(const sfc_bf16_rans_tbl_t *tbl, const uint16_t *w,
                        size_t n, size_t k, int shift_mode, const uint8_t *base_arr,
                        int sort_rows,
                        uint32_t *init_st_out,   /* [n * 2] u32: x0, x1 */
                        uint32_t *orig_row_out,  /* [n] u32 */
                        uint32_t *grp_base_out,  /* [ceil(n/64)] u32 */
                        uint32_t *stream_out, size_t cap_u32, size_t *words_out,
                        uint32_t *sm6_out,
                        uint8_t  *base_sorted_out);
int  sfc_bf16_rans_decode(const sfc_bf16_rans_tbl_t *tbl, size_t n, size_t k,
                          int shift_mode, const uint8_t *base_sorted,
                          const uint32_t *init_st, const uint32_t *orig_row,
                          const uint32_t *grp_base,
                          const uint32_t *stream, size_t stream_u32,
                          const uint32_t *sm6, uint16_t *dst_bf16);

#define SFC_MX4_RANS_TLOG 10U
#define SFC_MX4_RANS_L    1024U

typedef struct sfc_mx4_rans_tbl {
    uint16_t freq[2][16];
    uint16_t cum[2][16];
    uint32_t lut[2048]; /* [0..1023]=bkt0, [1024..2047]=bkt1: [9:0]=bias | [19:10]=freq | [31:24]=kval_i8 */
} sfc_mx4_rans_tbl_t;

void sfc_mx4_rans_count(const uint8_t *nib, const uint8_t *scales,
                        size_t n_rows, size_t n_blocks, uint8_t base_e8m0,
                        int is_w2, const uint16_t *alive_idx, size_t n_alive,
                        uint64_t counts_out[2][16]);
int  sfc_mx4_rans_build(sfc_mx4_rans_tbl_t *tbl, const uint64_t counts[2][16]);
size_t sfc_mx4_rans_stream_bound(size_t n_rows, size_t n_cols);
int  sfc_mx4_rans_pack_w1(const sfc_mx4_rans_tbl_t *tbl,
                          const uint8_t *nib, const uint8_t *scales,
                          size_t n_rows, size_t n_blocks, uint8_t base_e8m0,
                          const uint16_t *orig_col_map,
                          uint32_t *init_st_out,  /* [n_rows] u32 */
                          uint16_t *orig_col_out, /* [n_rows] u16 */
                          uint32_t *grp_base_out, /* [ceil(n_rows/64)] u32 (u16 idx) */
                          uint16_t *stream_out, size_t cap_u16, size_t *u16_out,
                          uint32_t *sort_order_out);
int  sfc_mx4_rans_decode_w1(const sfc_mx4_rans_tbl_t *tbl,
                            size_t n_rows, size_t n_blocks, uint8_t base_e8m0,
                            const uint8_t *scales_sorted,
                            const uint32_t *init_st, const uint32_t *grp_base,
                            const uint16_t *stream, size_t stream_u16,
                            uint8_t *nib_out);
int  sfc_mx4_rans_pack_w2_rm(const sfc_mx4_rans_tbl_t *tbl,
                             const uint8_t *w2_nib, const uint8_t *w2_scales,
                             const uint16_t *alive_idx, uint16_t n_alive,
                             uint8_t base_e8m0, uint32_t ksplit,
                             uint32_t *init_st_out,
                             uint16_t *orig_row_out, /* [ksplit * 768] u16 */
                             uint32_t *grp_base_out, /* [ksplit * 12] u32 (u16 idx) */
                             uint16_t *stream_out, size_t cap_u16, size_t *u16_out);
int  sfc_mx4_rans_decode_w2_rm(const sfc_mx4_rans_tbl_t *tbl,
                               const uint8_t *w2_scales,
                               const uint16_t *alive_idx, uint16_t n_alive,
                               uint8_t base_e8m0, uint32_t ksplit,
                               const uint32_t *init_st, const uint16_t *orig_row,
                               const uint32_t *grp_base,
                               const uint16_t *stream, size_t stream_u16,
                               uint8_t *w2_nib_out);

/* ==========================================================================
 * FAMILY 3: HUF-2X (Zero-State-Chain Canonical Huffman + 2-Sym Super-LUT / Pair)
 * ========================================================================== */

#define SFC_BF16_HUF_MAXLEN 11U
#define SFC_BF16_HUF_TABSZ  2048U

typedef struct sfc_bf16_huf_tbl {
    uint8_t  len[64];
    uint16_t code_rev[64];   /* bit-reversed canonical code for LSB-first stream */
    uint32_t super_lut[2048];
    /* super_lut entry (u32, exact 8 KiB LDS):
     *   [ 3: 0] = tot_bits (1..11: l0+l1 if is_pair else l0)
     *   [ 4]    = is_pair  (1 iff 2 non-ESC symbols fit in 11 bits!)
     *   [ 5]    = is_esc   (1 iff s0 == 60)
     *   [11: 6] = s0       (0..60)
     *   [17:12] = s1       (0..59 when is_pair==1, else 0)
     *   [26:21] = s0       (pre-aligned for em_sh21: e & 0x07E00000!)
     */
    uint16_t single_lut[2048]; /* [3:0]=len | [4]=is_esc | [10:5]=sym */
} sfc_bf16_huf_tbl_t;

int  sfc_bf16_huf_build(sfc_bf16_huf_tbl_t *tbl, const uint64_t counts[64]);
size_t sfc_bf16_huf_stream_bound(size_t n, size_t k);
int  sfc_bf16_huf_pack(const sfc_bf16_huf_tbl_t *tbl, const uint16_t *w,
                       size_t n, size_t k, int shift_mode, const uint8_t *base_arr,
                       int sort_rows,
                       uint32_t *orig_row_out,  /* [n] u32 (0 B init state!) */
                       uint32_t *grp_base_out,  /* [ceil(n/64)] u32 */
                       uint32_t *stream_out, size_t cap_u32, size_t *words_out,
                       uint32_t *sm6_out,
                       uint8_t  *base_sorted_out);
int  sfc_bf16_huf_decode(const sfc_bf16_huf_tbl_t *tbl, size_t n, size_t k,
                         int shift_mode, const uint8_t *base_sorted,
                         const uint32_t *orig_row, const uint32_t *grp_base,
                         const uint32_t *stream, size_t stream_u32,
                         const uint32_t *sm6, uint16_t *dst_bf16);

#define SFC_MX4_HUF_MAXLEN 10U
#define SFC_MX4_HUF_TABSZ  1024U

typedef struct sfc_mx4_huf_pair_tbl {
    uint8_t  len[2][64];
    uint16_t code_rev[2][64];
    uint16_t lut[2048]; /* exact 4096 B LDS: [0..1023]=bkt0, [1024..2047]=bkt1
                         * [3:0]=clen(2..10) | [6:4]=m0 | [9:7]=m1
                         * [10]=(m0!=0) | [11]=(m1!=0) | [15:12]=clen+n_signs(2..12) */
} sfc_mx4_huf_pair_tbl_t;

void sfc_mx4_huf_pair_count(const uint8_t *nib, const uint8_t *scales,
                            size_t n_rows, size_t n_blocks, uint8_t base_e8m0,
                            int is_w2, const uint16_t *alive_idx, size_t n_alive,
                            int pair_mode, /* 0 = horizontal (w2_rm), 1 = vertical (w2_zskip) */
                            uint64_t counts_out[2][64]);
int  sfc_mx4_huf_pair_build(sfc_mx4_huf_pair_tbl_t *tbl, const uint64_t counts[2][64]);
size_t sfc_mx4_huf_pair_stream_bound(size_t n_rows, size_t n_cols);
int  sfc_mx4_huf_pair_pack_w1(const sfc_mx4_huf_pair_tbl_t *tbl,
                              const uint8_t *nib, const uint8_t *scales,
                              size_t n_rows, size_t n_blocks, uint8_t base_e8m0,
                              const uint16_t *orig_col_map,
                              uint16_t *orig_col_out, /* [n_rows] u16 (0 B init state!) */
                              uint32_t *grp_base_out, /* [ceil(n_rows/64)] u32 (u16 idx) */
                              uint16_t *stream_out, size_t cap_u16, size_t *u16_out,
                              uint32_t *sort_order_out);
int  sfc_mx4_huf_pair_decode_w1(const sfc_mx4_huf_pair_tbl_t *tbl,
                                size_t n_rows, size_t n_blocks, uint8_t base_e8m0,
                                const uint8_t *scales_sorted,
                                const uint32_t *grp_base,
                                const uint16_t *stream, size_t stream_u16,
                                uint8_t *nib_out);
int  sfc_mx4_huf_pair_pack_w2_rm(const sfc_mx4_huf_pair_tbl_t *tbl,
                                 const uint8_t *w2_nib, const uint8_t *w2_scales,
                                 const uint16_t *alive_idx, uint16_t n_alive,
                                 uint8_t base_e8m0, uint32_t ksplit,
                                 uint16_t *orig_row_out, /* [ksplit * 768] u16 (0 B init state!) */
                                 uint32_t *grp_base_out, /* [ksplit * 12] u32 (u16 idx) */
                                 uint16_t *stream_out, size_t cap_u16, size_t *u16_out);
int  sfc_mx4_huf_pair_decode_w2_rm(const sfc_mx4_huf_pair_tbl_t *tbl,
                                   const uint8_t *w2_scales,
                                   const uint16_t *alive_idx, uint16_t n_alive,
                                   uint8_t base_e8m0, uint32_t ksplit,
                                   const uint16_t *orig_row, const uint32_t *grp_base,
                                   const uint16_t *stream, size_t stream_u16,
                                   uint8_t *w2_nib_out);
/* Column-contiguous ZSKIP w2 pack/decode (zero init state, 2 weights/lookup!) */
int  sfc_mx4_huf_pair_pack_w2_zskip(const sfc_mx4_huf_pair_tbl_t *tbl,
                                    const uint8_t *w2_nib, const uint8_t *w2_scales,
                                    const uint16_t *alive_idx, uint16_t n_alive,
                                    uint8_t base_e8m0,
                                    uint32_t grp64_off_out[64],
                                    uint8_t  col_u16len_out[4096],
                                    uint16_t *stream_out, size_t cap_u16, size_t *u16_out);
int  sfc_mx4_huf_pair_decode_w2_zskip(const sfc_mx4_huf_pair_tbl_t *tbl,
                                      const uint8_t *w2_scales,
                                      const uint16_t *alive_idx, uint16_t n_alive,
                                      uint8_t base_e8m0,
                                      const uint32_t grp64_off[64],
                                      const uint8_t  col_u16len[4096],
                                      const uint16_t *stream, size_t stream_u16,
                                      uint8_t *w2_nib_out);

/* ==========================================================================
 * FAMILY 4: BPL-SPLIT (Conditional k=3 Bitplane BF16 + Sign-Plane Paired MXFP4)
 * ========================================================================== */

#define SFC_BF16_BPL_ALPHA 52U
#define SFC_BF16_BPL_ZERO  50U
#define SFC_BF16_BPL_ESC   51U
#define SFC_BF16_BPL_TLOG  11U
#define SFC_BF16_BPL_L     2048U

typedef struct sfc_bf16_bpl_tbl {
    uint16_t freq[64];
    uint16_t cum[64];
    uint16_t sym_slots[2048];
    uint32_t lut[2048];
    /* 4-way tlog=11 tANS + conditional k=3 + exp==0 direct symbol (exact 8 KiB LDS):
     *   [10: 0] = base (0..2047)
     *   [14:11] = nb (0..11, tANS transition bits)
     *   [18:15] = nb_tot (0..14: nb if core/esc, nb+3 if is_raw_m3)
     *   [26:19] = em8 (((de+18)<<3)|m3 for core; (de+18)<<3 for tail/+3; 0 for zero/esc)
     *   [27]    = is_raw_m3 (1 iff de in [-18..-2], +3, or exp==0 -> 3 raw m3 bits!)
     *   [28]    = is_abs_zero (1 iff sym==50: exp==0 direct, bypasses base_adj!)
     *   [31]    = is_esc (1 iff sym==51, <0.0004% on real 95B weights!)
     */
} sfc_bf16_bpl_tbl_t;

void sfc_bf16_bpl_count(const uint16_t *w, size_t n, size_t k,
                        int shift_mode, const uint8_t *base_arr,
                        uint64_t counts_out[64]);
int  sfc_bf16_bpl_build(sfc_bf16_bpl_tbl_t *tbl, const uint64_t counts[64]);
size_t sfc_bf16_bpl_stream_bound(size_t n, size_t k);
size_t sfc_bf16_bpl_sm5_u32_count(size_t n, size_t k);
int  sfc_bf16_bpl_pack(const sfc_bf16_bpl_tbl_t *tbl, const uint16_t *w,
                       size_t n, size_t k, int shift_mode, const uint8_t *base_arr,
                       int sort_rows,
                       uint32_t *init_st_out,   /* [n * 2] u32 */
                       uint32_t *orig_row_out,  /* [n] u32 */
                       uint32_t *grp_base_out,  /* [ceil(n/64)] u32 */
                       uint32_t *stream_out, size_t cap_u32, size_t *words_out,
                       uint32_t *sm5_out,       /* [ceil(n/64) * (k/32) * 5 * 64] u32 */
                       uint8_t  *base_sorted_out);
int  sfc_bf16_bpl_decode(const sfc_bf16_bpl_tbl_t *tbl, size_t n, size_t k,
                         int shift_mode, const uint8_t *base_sorted,
                         const uint32_t *init_st, const uint32_t *orig_row,
                         const uint32_t *grp_base,
                         const uint32_t *stream, size_t stream_u32,
                         const uint32_t *sm5, uint16_t *dst_bf16);

/* FAMILY 4B (SPEED + SHANNON CHAMPION): BF16-SHK2-4W
 * 4-Way Pipelined tANS11 + Precomputed-Mask 8 KiB LUT + Bitplane-Split sm6
 *   64 symbols in tlog=11 (L=2048):
 *     0..62 : (de in [-12..+3] x m2 in 0..3) minus (+3, 3) -> 0 extra bits!
 *     63    : ESC (0xFC000000, <0.02% on real 95B!) -> 10 raw bits ((de8<<2)|m2)
 *   LUT[slot] (exact 8 KiB LDS, 11 VALU ops/wt!):
 *     [10: 0] = base (0..2047)
 *     [14:11] = nb (0..11)
 *     [25:15] = mask = (1 << nb) - 1 (precomputed!)
 *     [31:26] = sym (0..63; 63 == ESC; (e >> 5) + base_adj -> exact em21 in 2 ops!)
 */
#define SFC_BF16_SHK2_ALPHA 64U
#define SFC_BF16_SHK2_ESC   63U
#define SFC_BF16_SHK2_TLOG  11U
#define SFC_BF16_SHK2_L     2048U

typedef struct sfc_bf16_shk2_tbl {
    uint16_t freq[64];
    uint16_t cum[64];
    uint16_t sym_slots[2048];
    uint32_t lut[2048];
} sfc_bf16_shk2_tbl_t;

void sfc_bf16_shk2_count(const uint16_t *w, size_t n, size_t k,
                         int shift_mode, const uint8_t *base_arr,
                         uint64_t counts_out[64]);
int  sfc_bf16_shk2_build(sfc_bf16_shk2_tbl_t *tbl, const uint64_t counts[64]);
size_t sfc_bf16_shk2_stream_bound(size_t n, size_t k);
int  sfc_bf16_shk2_pack(const sfc_bf16_shk2_tbl_t *tbl, const uint16_t *w,
                        size_t n, size_t k, int shift_mode, const uint8_t *base_arr,
                        int sort_rows,
                        uint16_t *init_st_out,   /* [n * 3] u16 (6 B/row: 4 x 11b packed!) */
                        uint32_t *orig_row_out,  /* [n] u32 */
                        uint32_t *grp_base_out,  /* [ceil(n/64)] u32 */
                        uint32_t *stream_out, size_t cap_u32, size_t *words_out,
                        uint32_t *sm6_out,       /* [ceil(n/64) * (k/16) * 3 * 64] u32 */
                        uint8_t  *base_sorted_out);
int  sfc_bf16_shk2_decode(const sfc_bf16_shk2_tbl_t *tbl, size_t n, size_t k,
                          int shift_mode, const uint8_t *base_sorted,
                          const uint16_t *init_st, const uint32_t *orig_row,
                          const uint32_t *grp_base,
                          const uint32_t *stream, size_t stream_u32,
                          const uint32_t *sm6, uint16_t *dst_bf16);

typedef struct sfc_mx4_bpl_rans2_tbl {
    uint16_t freq[2][64];
    uint16_t cum[2][64];
    uint32_t lut[2048]; /* exact 8 KiB LDS: [0..1023]=bkt0, [1024..2047]=bkt1
                         * [9:0]=bias | [19:10]=freq | [22:20]=m0 | [25:23]=m1
                         * [26]=(m0!=0) | [27]=(m1!=0) */
} sfc_mx4_bpl_rans2_tbl_t;

int  sfc_mx4_bpl_rans2_build(sfc_mx4_bpl_rans2_tbl_t *tbl, const uint64_t counts[2][64]);
size_t sfc_mx4_bpl_rans2_stream_bound(size_t n_rows, size_t n_cols);
/* Unified single-renorm paired-magnitude + inline-sign tlog=10 rANS (u16 wave64!) */
int  sfc_mx4_bpl_rans2_pack_w1(const sfc_mx4_bpl_rans2_tbl_t *tbl,
                               const uint8_t *nib, const uint8_t *scales,
                               size_t n_rows, size_t n_blocks, uint8_t base_e8m0,
                               const uint16_t *orig_col_map,
                               uint32_t *init_st_out,    /* [n_rows] u32 */
                               uint16_t *orig_col_out,   /* [n_rows] u16 */
                               uint32_t *grp_base_out,   /* [ceil(n_rows/64)] u32 (u16 idx) */
                               uint16_t *stream_out, size_t cap_u16, size_t *u16_out,
                               uint32_t *sort_order_out);
int  sfc_mx4_bpl_rans2_decode_w1(const sfc_mx4_bpl_rans2_tbl_t *tbl,
                                 size_t n_rows, size_t n_blocks, uint8_t base_e8m0,
                                 const uint8_t *scales_sorted,
                                 const uint32_t *init_st, const uint32_t *grp_base,
                                 const uint16_t *stream, size_t stream_u16,
                                 uint8_t *nib_out);
int  sfc_mx4_bpl_rans2_pack_w2_rm(const sfc_mx4_bpl_rans2_tbl_t *tbl,
                                  const uint8_t *w2_nib, const uint8_t *w2_scales,
                                  const uint16_t *alive_idx, uint16_t n_alive,
                                  uint8_t base_e8m0, uint32_t ksplit,
                                  uint32_t *init_st_out,
                                  uint16_t *orig_row_out,  /* [ksplit * 768] u16 */
                                  uint32_t *grp_base_out,  /* [ksplit * 12] u32 (u16 idx) */
                                  uint16_t *stream_out, size_t cap_u16, size_t *u16_out);
int  sfc_mx4_bpl_rans2_decode_w2_rm(const sfc_mx4_bpl_rans2_tbl_t *tbl,
                                    const uint8_t *w2_scales,
                                    const uint16_t *alive_idx, uint16_t n_alive,
                                    uint8_t base_e8m0, uint32_t ksplit,
                                    const uint32_t *init_st, const uint16_t *orig_row,
                                    const uint32_t *grp_base,
                                    const uint16_t *stream, size_t stream_u16,
                                    uint8_t *w2_nib_out);
int  sfc_mx4_bpl_rans2_pack_w2_zskip(const sfc_mx4_bpl_rans2_tbl_t *tbl,
                                     const uint8_t *w2_nib, const uint8_t *w2_scales,
                                     const uint16_t *alive_idx, uint16_t n_alive,
                                     uint8_t base_e8m0,
                                     uint32_t grp64_off_out[64],
                                     uint8_t  col_u16len_out[4096],
                                     uint16_t *stream_out, size_t cap_u16, size_t *u16_out);
int  sfc_mx4_bpl_rans2_decode_w2_zskip(const sfc_mx4_bpl_rans2_tbl_t *tbl,
                                       const uint8_t *w2_scales,
                                       const uint16_t *alive_idx, uint16_t n_alive,
                                       uint8_t base_e8m0,
                                       const uint32_t grp64_off[64],
                                       const uint8_t  col_u16len[4096],
                                       const uint16_t *stream, size_t stream_u16,
                                       uint8_t *w2_nib_out);

#ifdef __cplusplus
}
#endif

/* ==========================================================================
 * v6 pack helpers (used by packer/pack_v6.py via ctypes)
 * ========================================================================== */
void sfc_hist_u8(const uint8_t *data, size_t n, uint64_t counts_out[256]); /* accumulates */
void sfc_compute_bfk2_base(const uint16_t *w, size_t n, size_t k,
                           int shift_mode, uint8_t *base_out);
void sfc_count_w1_scales_ctx(const uint8_t *scales, size_t n_rows, size_t n_blk,
                             uint8_t base_e8m0,
                             uint64_t ctx0_out[256], uint64_t ctx1_out[256]); /* accumulates */
void sfc_w2_page_table(const uint32_t grp64_off[64], const uint8_t col_u16len[4096],
                       uint32_t stream_u16, uint16_t *pg_out, uint32_t n_pages);

#endif /* SHANNON_FAST_CODEC_H */
