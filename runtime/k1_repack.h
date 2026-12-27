// Copyright 2026 NemoChonk-16G Contributors
// Fast multi-threaded C++20 K-split checkpoint builder & K-major SHIFT_COL
// ZSKIP repacker for NC16-v5 BF16_SHIFT_K2 dense tensors (100% bit-exact).

#ifndef NC16_RUNTIME_K1_REPACK_H_
#define NC16_RUNTIME_K1_REPACK_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Builds 8 B/row/slice K-split checkpoints ks_chk[k_split, n_out, 2] u32
// directly from an unmodified on-disk NC16-v5 BF16_SHIFT_K2 tensor (s0+s1).
// Exact slice partition matches nc16_k1_bf16_v5_ksplit:
//   k16 = k_in / 16, k_per = (k16 + k_split - 1) / k_split, j_start = min(s*k_per, k16).
// Returns 0 on success, negative on error.
int nc16_k1_build_ksplit_chk(const uint32_t* lut1024, uint32_t n_out,
                             uint32_t k_in, uint32_t k_split,
                             const uint32_t* row_meta2,
                             const uint32_t* grp_base,
                             const uint32_t* stream_u32, size_t stream_words,
                             uint32_t* ks_chk_out);

// Builds 8 B/row/slice K-split checkpoints ks_chk[k_split, n_out, 2] u32
// directly from an unmodified on-disk NC16-v6 BF16_SHK2_4W tensor (s0+s1).
// Packed MSB-first checkpoint format matching nc16_v6_shk2_ksplit:
//   chk0 = st0 | (st1<<11) | ((st2 & 0x3FF)<<22)
//   chk1 = (st2>>10) | (st3<<1) | (bit_rem<<12) | (word_idx<<17)
int nc16_v6_build_shk2_ksplit_chk(const uint32_t* lut2048, uint32_t n_out,
                                  uint32_t k_in, uint32_t k_split,
                                  const uint16_t* init_st,
                                  const uint32_t* grp_base,
                                  const uint32_t* stream_u32,
                                  size_t stream_words, uint32_t* ks_chk_out);

// Builds 8 B/row/slice K-split checkpoints ks_chk[k_split, n_out, 2] u32
// directly from an unmodified on-disk NC16-v7 wave32 b128 SHK2_4W tensor.
// Splits on k64 block boundaries matching nc16_v7_shk2_ksplit_b128:
//   n_k64 = k_in / 64, b_per = (n_k64 + k_split - 1) / k_split, j_s = min(s*b_per, n_k64) * 4.
int nc16_v7_build_shk2_ksplit_chk(const uint32_t* lut2048, uint32_t n_out,
                                  uint32_t k_in, uint32_t k_split,
                                  const uint16_t* init_st,
                                  const uint32_t* wave_off,
                                  const uint32_t* stream_u32,
                                  size_t stream_words, uint32_t* ks_chk_out);

// Upper bound in u32 words for 3-strip K-major 2-way SHIFT_COL ZSKIP stream (N=3072).
size_t nc16_k1_zskip_stream_bound(uint32_t k_in);

// Decodes a row-major NC16-v5 SHIFT_COL tensor (N=3072, K=k_in) and re-encodes
// it into 3-strip K-major 2-way SHIFT_COL ZSKIP for nc16_k1_bf16_v5_w2_zskip (0 bit err!).
// Outputs:
//   col_off_out  : [3 * k_in] u32 (word offset into stream_out for strip (k, blk=0..2))
//   stream_out   : up to stream_cap_words u32 (actual words in *stream_words_out)
//   sm6_out      : [k_in * 3 * 3 * 64] u32 (768 B/strip coalesced sm6)
// Returns 0 on success, negative on error.
int nc16_k1_repack_shift_col_zskip(const uint32_t* lut1024, uint32_t n_out,
                                   uint32_t k_in, const uint8_t* base_col,
                                   const uint32_t* row_meta2,
                                   const uint32_t* grp_base,
                                   const uint32_t* src_stream_u32,
                                   size_t src_stream_words,
                                   const uint32_t* src_sm6,
                                   uint32_t* col_off_out,
                                   uint32_t* stream_out,
                                   size_t stream_cap_words,
                                   size_t* stream_words_out,
                                   uint32_t* sm6_out);

// CPU bit-exact verifier decoder for K-major 2-way SHIFT_COL ZSKIP -> BF16 [3072, k_in].
int nc16_k1_decode_shift_col_zskip(const uint32_t* lut1024, uint32_t k_in,
                                   const uint8_t* base_col,
                                   const uint32_t* col_off,
                                   const uint32_t* stream_u32,
                                   size_t stream_words, const uint32_t* sm6,
                                   uint16_t* dst_bf16);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // NC16_RUNTIME_K1_REPACK_H_
