// Copyright 2026 NemoChonk-16G Contributors
// v7 wave32 b128 wide-bitstream host dispatch layer.
// Implements the exact launch ABIs of kernels/gpu/nc16_v7_wide_bitstream.loom
// per docs/V7_WIDE_BITSTREAM_ABI.md section 2 (7 exports). Pure host-side
// marshalling: descriptor builders are CPU-unit-testable through the extern "C"
// wrappers at the bottom of nc16_v7_wide.cc; the DecodeContext launch wrappers
// call DecodeContext::Dispatch exactly like the v6 helpers.
#ifndef NC16_RUNTIME_V7_WIDE_H_
#define NC16_RUNTIME_V7_WIDE_H_

#include <cstdint>

#include "../include/nc16_format.h"

namespace nc16 {

// One HAL buffer binding: base pointer + byte offset/length inside it.
// Mirrors how the v6 helpers pass (bufs[], offs[], lens[]) to Dispatch().
struct V7BufBinding {
  void* base = nullptr;
  uint64_t off = 0;
  uint64_t len = 0;
};

// 64 B tensor descriptor row [16] i32 (ABI doc kernels 1/2 tdesc table).
struct V7Shk2Tdesc {
  int32_t w[16];
};
// 48 B per-item descriptor rows [12] i32 (ABI doc kernels 3/4).
struct V7W1Desc {
  int32_t w[12];
};
struct V7W2Desc {
  int32_t w[12];
};

static_assert(sizeof(V7Shk2Tdesc) == 64, "v7 tdesc row must be 64 B");
static_assert(sizeof(V7W1Desc) == 48, "v7 w1 desc row must be 48 B");
static_assert(sizeof(V7W2Desc) == 48, "v7 w2 desc row must be 48 B");

// Host-side parameters for one fused tensor row of the shk2 tdesc array.
// All *_off64 fields are byte offsets >> 6 inside the dense arena and must
// come from 64 B-aligned byte offsets (validated by the builder).
struct V7Shk2TensorParams {
  int32_t wave_start = 0;    // [0] inclusive global wave32 index
  int32_t wave_end = 0;      // [1] exclusive global wave32 index
  int32_t n_out = 0;         // [2] output rows N
  int32_t y_off = 0;         // [3] element offset in y / partial[ks]
  int32_t shift_mode = 0;    // [4] 0=CONST 1=ROW 2=COL
  int32_t s1_words = 0;      // [5] informational s1 length in u32 words
  int32_t ist_off64 = 0;     // [6] init_st byte offset >> 6
  int32_t orow_off64 = 0;    // [7] orig_row byte offset >> 6
  int32_t wave_off_off64 = 0;  // [8] wave_off byte offset >> 6
  int32_t base_off64 = 0;    // [9] base_sorted byte offset >> 6
  int32_t s1_off64 = 0;      // [10] s1_v7 bitstream byte offset >> 6
  int32_t sm6_off64 = 0;     // [11] sm6_v7 blocks byte offset >> 6
  int32_t chk_row_off = 0;   // [12] row base in chk[ks, tot_rows, 2]
  int32_t lut_off64 = 0;     // [13] 8 KiB tlog=11 LUT byte offset >> 6
};

// Host-side parameters for one w1 item row (ABI doc kernel 3 table).
struct V7W1ItemParams {
  int32_t slot = 0;           // [0] active expert slot index
  int32_t n_alive = 0;        // [1] alive rows (0..4096)
  int32_t base_e8m0 = 0;      // [2] base E8M0 threshold
  int32_t sc_flag = 0;        // [3] bit0: 1 = scatter via oc[row]
  int32_t lut_off64 = 0;      // [4] expert [2048]u16 LUT byte offset >> 6 (dense arena)
  int32_t oc_off64 = 0;       // [5] orig_col byte offset >> 6 (slab pool)
  int32_t wo_off64 = 0;       // [6] wave_off byte offset >> 6 (slab pool)
  int32_t st_off64 = 0;       // [7] stream_v7 byte offset >> 6 (slab pool)
  int32_t stream_u16_len = 0; // [8] stream length in u16 elements
};

// Host-side parameters for one w2_zskip item row (ABI doc kernel 4 table).
struct V7W2ItemParams {
  int32_t slot = 0;           // [0] active expert slot index
  int32_t base_e8m0 = 0;      // [1] base E8M0 threshold
  int32_t lut_off64 = 0;      // [2] expert LUT byte offset >> 6 (dense arena)
  int32_t g64_off64 = 0;      // [3] g64[64]u32 byte offset >> 6 (slab pool)
  int32_t cl_off64 = 0;       // [4] col_len[4096]u8 byte offset >> 6 (slab pool)
  int32_t st_off64 = 0;       // [5] stream byte offset >> 6 (slab pool)
  int32_t stream_u16_len = 0; // [6] stream length in u16 (incl 8-u16 sentinel)
};

// Pure descriptor builders. Return 0 on success, negative on invalid input
// (misaligned offsets, out-of-range fields). Zero the reserved words.
int BuildV7Shk2TdescRow(V7Shk2Tdesc* row, const V7Shk2TensorParams& p);
int BuildV7W1DescRow(V7W1Desc* row, const V7W1ItemParams& p);
int BuildV7W2DescRow(V7W2Desc* row, const V7W2ItemParams& p);

// True when the NC16_V7_WIDE env var is set to exactly "0" (force the v6
// fallback path on v7 archives). Defined in nc16_v7_wide.cc.
bool EnvV7WideDisabled();

// Launch argument bundles for the DecodeContext wrappers (nc16_v7_wide.cc).
// Grid/wg computations follow the ABI doc exactly:
//   shk2_multi:   grid (ceil(tot_waves/4), 1, 1)        wg (128,1,1)
//   shk2_ksplit: grid (ceil(tot_waves/4), k_split, 1)   wg (128,1,1)
//   huf_w1:       grid (16, n_items, 1)                 wg (256,1,1)
//   huf_w2_zskip: grid (8, n_items, 1)                  wg (256,1,1)
//   verify_k{4,8,16}: grid (ceil(n/128), ceil(n_tokens/kt), 1) wg (128,1,1)
struct V7Shk2MultiArgs {
  uint64_t n_tensors = 0;
  uint64_t k = 0;
  uint64_t tot_y = 0;
  uint64_t tot_waves = 0;
  uint64_t dense_bytes = 0;
  V7BufBinding x;
  V7BufBinding tdesc;   // [n_tensors] V7Shk2Tdesc rows
  V7BufBinding dense;   // dense weight arena
  V7BufBinding y;       // [tot_y] f32
};

struct V7Shk2KsplitArgs {
  uint64_t n_tensors = 0;
  uint64_t k = 0;
  uint64_t tot_y = 0;
  uint64_t tot_rows = 0;
  uint64_t dense_bytes = 0;
  uint64_t k_split = 0;
  // Host-side only (not a kernel arg): total wave32 count across all fused
  // tensors, used for the grid x computation ceil(tot_waves / 4). Equals
  // tdesc[nt-1].wave_end per the ABI doc.
  uint64_t tot_waves = 0;
  V7BufBinding x;
  V7BufBinding tdesc;
  V7BufBinding chk;     // [k_split, tot_rows, 2] i32
  V7BufBinding dense;
  V7BufBinding partial; // [k_split, tot_y] f32
};

struct V7HufW1Args {
  uint64_t max_slots = 0;
  uint64_t slab_bytes = 0;
  uint32_t n_items = 0;
  V7BufBinding lat_in;     // [768] f32 shared latent input
  V7BufBinding w1_desc;    // [n_items] V7W1Desc rows
  V7BufBinding dense;      // LUT arena
  V7BufBinding slab;       // v7 expert slab pool
  V7BufBinding w1_scales;  // [max_slots, 4096, 6] i32
  V7BufBinding h_out;      // [max_slots, 4096] f32
};

struct V7HufW2Args {
  uint64_t max_slots = 0;
  uint64_t slab_bytes = 0;
  uint32_t n_items = 0;
  V7BufBinding h_in;        // [max_slots, 4096] f32
  V7BufBinding top_w;       // [max_slots] f32 router weights
  V7BufBinding w2_desc;     // [n_items] V7W2Desc rows
  V7BufBinding dense;       // LUT arena
  V7BufBinding slab;        // v7 expert slab pool
  V7BufBinding w2_scales_t; // [max_slots, 128, 24, 2, 4] i32
  V7BufBinding slot_out;    // [max_slots * 8, 768] f32
};

struct V7VerifyKArgs {
  uint64_t n = 0;           // output rows N
  uint64_t k = 0;           // input cols K (multiple of 64)
  uint64_t n_tokens = 0;    // active tokens (1..256); kt auto-selected 4/8/16
  uint64_t stream_len = 0;  // s1_v7 length in u32 words
  int32_t add_flag = 0;     // 0=store 1=add 2=clamped_relu2 3=bf16_round(relu2)
  int32_t shift_mode = 0;   // 0=CONST 1=ROW 2=COL
  uint64_t base_len = 0;    // byte length of base buffer
  V7BufBinding x;      // [n_tokens, K] f32
  V7BufBinding lut;    // tlog=11 SHK2 LUT [2048] u32 (8 KiB)
  V7BufBinding ist;    // init_st [N, 3] u16
  V7BufBinding orow;   // orig_row [N] u32
  V7BufBinding wo;     // wave_off [ceil(N/32)+1] u32
  V7BufBinding base;   // exponent shift base [base_len] u8
  V7BufBinding stream; // s1_v7 bitstream [stream_len] u32
  V7BufBinding sm6;    // sm6_v7 blocks
  V7BufBinding y;      // [n_tokens, N] f32
};

}  // namespace nc16

#endif  // NC16_RUNTIME_V7_WIDE_H_
