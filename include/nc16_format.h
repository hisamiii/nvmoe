/* Unified .nc16 binary wire format for NemoChonk-Nano-95B-A7B 16 GiB Engine.
 * Shared single source of truth across packer/ (C11), runtime/ (C++20), and
 * kernels/gpu/ (hrx-loom 0.3.0 gfx1151 wave64 .loom kernels).
 *
 * Wire format alignment (v3, GPU-verified table_log=10):
 *   - table_log = 10 (1024 entries x u32 = exact 4096 B LDS LUT)
 *   - min_freq  >= 4  (guarantees nb_bits <= 8 -> 4 symbols <= 32 bits)
 *   - spread_step = 643 ((1024 >> 1) + (1024 >> 3) + 3, coprime to 1024)
 *   - LUT entry bit layout:
 *       bits [ 9: 0] = new_state_base (0..1023)
 *       bits [13:10] = nb_bits (0..8)
 *       bits [21:14] = mask = (1 << nb_bits) - 1 (0..255)
 *       MXFP4 LUT: bits [31:24] = signed int8 kvalues_mxfp4[nibble] (-12..+12)
 *       BF16  LUT: bits [30:23] = 8-bit BF16 exponent (pre-shifted to FP32 exp)
 *   - Wave64-interleaved u32 streams with +2 sentinel rows for branchless refill.
 *   - K-major chunked w2 layout supporting exact ReLU^2 zero-skip for BOTH
 *     routed MXFP4 w2 and dense BF16 shared_experts.w2 / ffn.ffn.w2.
 *   - v3: routed MXFP4 w2 stored as RAW K-major column-contiguous nibbles
 *     (NC16_SLAB_FLAG_W2_RAW_KM): 384 B nibbles per alive column + u16 alive-rank
 *     table, replacing the v2 per-column tANS tiles that expanded 1.92x
 *     (20 bits of (st0,st1) init state per lane + wave64 row rounding).
 */

#ifndef NC16_FORMAT_H
#define NC16_FORMAT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Magic: "NC16\0\0\0\1" (little-endian uint64_t) */
#define NC16_MAGIC_BYTES   "NC16\0\0\0\1"
#define NC16_VERSION       3U
#define NC16_VERSION_V4    4U
#define NC16_VERSION_V5    5U
#define NC16_VERSION_V6    6U
#define NC16_VERSION_V7    7U
#define NC16_PAGE_ALIGN    4096U
#define NC16_STREAM_ALIGN  64U
#define NC16_V6_W2_CHUNK_ALIGN  (512U * 1024U)  /* 512 KiB NVMe-aligned w2 column chunks */
#define NC16_V6_W1_SPLIT_ALIGN  4096U           /* 4 KiB split w1 extent alignment */
/* NC16-v7 wide-bitstream b128 alignments (docs/V7_WIDE_BITSTREAM_ABI.md) */
#define NC16_V7_SLAB_ALIGN      512U   /* expert slabs & w1/w2 extents (vs v6 4096 B) */
#define NC16_V7_TABLE_ALIGN     64U    /* NCV6 table records (vs v6 4096 B) */
#define NC16_V7_W2_STREAM_ALIGN 64U    /* W2V6 stream_off (vs v6 4096 B) */
/* v7 EOF zero sentinels (guarantee in-bounds 4B-aligned b128 loads) */
#define NC16_V7_SHK2_SENTINEL_U32   32U  /* 128 B s1_v7 EOF sentinel (vs v6 512 B) */
#define NC16_V7_HUF_W1_SENTINEL_U16 32U  /* 64 B w1 stream EOF sentinel (vs v6 512 B) */
#define NC16_V7_HUF_W2Z_SENTINEL_U16 8U  /* 16 B w2_zskip EOF sentinel (vs v6 4 u16) */

#define NC16_TABLE_LOG     10U
#define NC16_TABLE_SIZE    (1U << NC16_TABLE_LOG) /* 1024 entries */
#define NC16_SPREAD_STEP   ((NC16_TABLE_SIZE >> 1) + (NC16_TABLE_SIZE >> 3) + 3U) /* 643 */
#define NC16_MIN_FREQ      4U
#define NC16_WAVE_SIZE     64U
#define NC16_N_WAYS        4U
#define NC16_LUT_BYTES     (NC16_TABLE_SIZE * 4U) /* exact 4096 B LDS LUT */
#define NC16_MAX_ALPHA     256U
#define NC16_MAX_TABLES    192U

/* NC16-v4 dual-bucket / E8M0 scale table_log=9 constants (2 x 512 x u32 = exact 4096 B LDS) */
#define NC16_V4_TABLE_LOG   9U
#define NC16_V4_TABLE_SIZE  (1U << NC16_V4_TABLE_LOG) /* 512 entries per bucket */
#define NC16_V4_TABLE_MASK  (NC16_V4_TABLE_SIZE - 1U) /* 511 */
#define NC16_V4_SPREAD_STEP ((NC16_V4_TABLE_SIZE >> 1) + (NC16_V4_TABLE_SIZE >> 3) + 3U) /* 323 */
#define NC16_V4_MIN_FREQ    2U

/* NC16-v5 BF16 Shift+K2 constants (single shared table_log=10, 4096 B LDS) */
#define NC16_V5_BFK2_DMIN     (-9)
#define NC16_V5_BFK2_DMAX     (5)
#define NC16_V5_BFK2_DRANGE   15U  /* delta_e in [-9..+5] */
#define NC16_V5_BFK2_ESC_SYM  60U  /* 15 * 4 hot symbols, 60 = inline 10-bit escape */
#define NC16_V5_BFK2_ALPHA    61U
#define NC16_V5_BFK2_MIN_FREQ 2U

/* NC16-v5 MXFP4 4-bucket / E8M0 scale table_log=8 constants (4 x 256 x u32 = exact 4096 B LDS) */
#define NC16_V5_TABLE_LOG   8U
#define NC16_V5_TABLE_SIZE  (1U << NC16_V5_TABLE_LOG) /* 256 entries per bucket */
#define NC16_V5_TABLE_MASK  (NC16_V5_TABLE_SIZE - 1U) /* 255 */
#define NC16_V5_SPREAD_STEP ((NC16_V5_TABLE_SIZE >> 1) + (NC16_V5_TABLE_SIZE >> 3) + 3U) /* 163 */
#define NC16_V5_MIN_FREQ    1U

/* Model geometry constants (NemoChonk-Nano-95B-A7B-MXFP4) */
#define NC16_N_LAYERS           72U
#define NC16_N_MOE_LAYERS       28U
#define NC16_N_EXPERTS          512U
#define NC16_EXPERT_IN_DIM      768U
#define NC16_EXPERT_HIDDEN_DIM  4096U
#define NC16_MXFP4_BLK          32U
#define NC16_W1_SCALES_PER_ROW  (NC16_EXPERT_IN_DIM / NC16_MXFP4_BLK)     /* 24 */
#define NC16_W2_SCALES_PER_ROW  (NC16_EXPERT_HIDDEN_DIM / NC16_MXFP4_BLK) /* 128 */
#define NC16_ALIVE_BITMAP_WORDS (NC16_EXPERT_HIDDEN_DIM / 64U)            /* 64 x u64 = 512 B */

/* tANS table flags (every table stores an exact 4096 B 1024 x u32 GPU LDS LUT) */
#define NC16_TANS_FLAG_MXFP4_NIB     1U   /* v2/v3: table_log=10, bits[31:24]=kval_i8 */
#define NC16_TANS_FLAG_BF16_EXP      2U   /* v2/v3: table_log=10, bits[30:23]=exp_u8 */
#define NC16_TANS_FLAG_BF16_EXP_ESC  4U   /* v4: table_log=10 BF16 exp + escape (bit[31]=1 on esc; reserved[0]=esc_sym) */
#define NC16_TANS_FLAG_MXFP4_DUAL9   8U   /* v4: table_log=9 dual-bucket (2x512x u32=4096 B; norm_freq[0..15]=bkt0, [16..31]=bkt1) */
#define NC16_TANS_FLAG_E8M0_SC9     16U   /* v4: table_log=9 E8M0 scale table (lut[0..511]: [31:24]=e8m0, [22:14]=mask, [13:10]=nb, [8:0]=base) */
#define NC16_TANS_FLAG_BF16_SHIFT_K2 32U  /* v5: table_log=10 shared Shift+K2 LUT (bit[31]=esc, [29:24]=sym, [22:14]=mask, [13:10]=nb, [9:0]=base) */
#define NC16_TANS_FLAG_MXFP4_QUAD8   64U  /* v5: table_log=8 4-bucket (4x256x u32=4096 B; [31:24]=kval_i8, [21:14]=mask, [13:10]=nb, [8]=is_ge67, [7:0]=base) */
#define NC16_TANS_FLAG_E8M0_SC8     128U  /* v5: table_log=8 E8M0 scale table (lut[0..255]=ctx0, [256..511]=ctx1 when paired) */

/* Tensor dtypes */
enum nc16_dtype {
    NC16_DTYPE_BF16 = 1,
    NC16_DTYPE_F32  = 2,
    NC16_DTYPE_U8   = 3,
};

/* Tensor codecs */
enum nc16_codec {
    NC16_CODEC_RAW           = 0, /* raw contiguous bytes (1D norms, biases, small tensors) */
    NC16_CODEC_BF16_TANS_W64 = 1, /* v2/v3: row-major 4-way wave64 tANS BF16: meta + stream + sm */
    NC16_CODEC_BF16_W2_ZSKIP = 2, /* v2/v3: K-major 2-way wave64 zskip BF16: col_off + stream + sm_i32 */
    NC16_CODEC_BF16_TANS_V4  = 3, /* v4: escape-sym table_log=10 + length-sorted wave64: (meta2+grp_base) + stream + sorted sm */
    NC16_CODEC_BF16_SHIFT_K2 = 4, /* v5: neuron-axis shift + joint (delta_e,m6,m5) wave64: (meta2+grp_base+shift) + stream + coalesced 6b sm6 */
    NC16_CODEC_BF16_SHK2_4W  = 5, /* v6: BF16-SHK2-4W 4-way pipelined tANS11 + precomputed-mask 8 KiB LUT + sm6 (5.1499 GiB dense) */
    NC16_CODEC_MXFP4_HUF_PAIR_W1   = 6, /* v6: routed MXFP4 w1 paired-magnitude canonical Huffman (zero init state) */
    NC16_CODEC_MXFP4_HUF_PAIR_W2Z  = 7, /* v6: routed MXFP4 w2 column-contiguous zskip HUF-PAIR (dead ReLU^2 col skip) */
    NC16_CODEC_MXFP4_HUF_PAIR_W2RM = 8, /* v6: routed MXFP4 w2 row-major ksplit HUF-PAIR (u32-coalesced) */
    NC16_CODEC_PENUMBRA_LMHEAD     = 9, /* v6: Penumbra progressive bitplane lm_head (Q4 screen + exact BF16 residual) */
    NC16_CODEC_BF16_DWZ48          = 10, /* v6: NC16-DWZ-48 column-wise zero-skip BF16 (dense/shared w2):
                                          *   stream0 = col_off[K]u32 | col_ml[K]u16 | base_col[K]u8 (7 B/col dir)
                                          *   stream1 = lane-fastest u32 column tiles + 64-word zero sentinel
                                          *   stream2 = sm6 [K * (N/64/16) * 192] u32 (k1zskip K16-tile layout)
                                          *   table_id -> NC16_V6_TBL_CODEC_BFK2_V5 table (tans_bf16_v5_table_t) */
};

/* NC16-v6 slab flags (extend NC16_SLAB_FLAG_* u16 space via v6_ext_flags in desc) */
#define NC16_SLAB_FLAG_V6_HUF_PAIR_W1   0x0001U  /* w1 payload is HUF_PAIR wave64 u16 stream */
#define NC16_SLAB_FLAG_V6_HUF_PAIR_W2Z  0x0002U  /* w2 payload is HUF_PAIR column-zskip u16 stream */
#define NC16_SLAB_FLAG_V6_HUF_PAIR_W2RM 0x0004U  /* w2 payload is HUF_PAIR row-major ksplit u16 stream */
#define NC16_SLAB_FLAG_V6_SPLIT_W1W2    0x0008U  /* w1 and w2 in separate 4 KiB-aligned extents */
#define NC16_SLAB_FLAG_V6_W2_CHUNKED    0x0010U  /* w2 stream split into 512 KiB column chunks */
#define NC16_SLAB_FLAG_V6_SCALES_RAW    0x0020U  /* E8M0 scales stored raw (not entropy-coded) */
#define NC16_SLAB_FLAG_V6_SCALES_TANS    0x0040U  /* E8M0 scales stored as v5 wave64 tANS: w1 order-1
                                                   * 2-ctx (tbl_w1_scale + tbl_w1_scale_ctx1, n_blk_reset=24,
                                                   * base=w1_base_e8m0), w2 order-0 (tbl_w2_scale,
                                                   * n_blk_reset=0, base=255); payload = init[64]u8 || u16 stream */
#define NC16_SLAB_FLAG_V6_W2_PAGED4K     0x0080U  /* w2 extent starts with nc16_v6_w2_hdr_t ("W2V6") and
                                                   * carries a 4 KiB page -> first-column table */

/* NC16-v7 slab flags (extend the u16 slab flags space; docs/V7_WIDE_BITSTREAM_ABI.md) */
#define NC16_SLAB_FLAG_V7_W1_B128   0x0100U  /* HUF_PAIR W1 uses wave32 b128 records + 64 B odd plane */
#define NC16_SLAB_FLAG_V7_W2Z_B128  0x0200U  /* HUF_PAIR W2_ZSKIP has 16 B EOF zero sentinel for 4B-aligned b128 */
#define NC16_SLAB_FLAG_V7_ALIGN512  0x0400U  /* slab / w1 / w2 aligned to 512 B, W2V6.stream_off aligned to 64 B */

/* NC16-v7 global header flags (hdr.flags upper bits) */
#define NC16_HDR_FLAG_V7_WIDE_B128      0x01000000U /* archive contains v7 wave32 b128 wide bitstreams */
#define NC16_HDR_FLAG_V7_SLAB_ALIGN512  0x02000000U /* expert slabs & w1/w2 extents aligned to 512 B (vs v6 4096 B) */
#define NC16_HDR_FLAG_V7_TBL_ALIGN64    0x04000000U /* NCV6 table records aligned to 64 B (vs v6 4096 B) */
#define NC16_HDR_FLAG_V7_PER_LAYER_SHK2 0x08000000U /* per-layer custom SHK2 tables built (--per-layer-shk2) */
#define NC16_HDR_FLAG_V7_ZIPF_ORDER     0x10000000U /* verified non-identity Zipf order_table present */

/* NC16-v6 global header flags (hdr.flags upper bits) */
#define NC16_HDR_FLAG_V6_PENUMBRA_INTEGRATED 0x00010000U /* lm_head Penumbra section inside .nc16 */
#define NC16_HDR_FLAG_V6_ORDER_TABLE         0x00020000U /* CoAct/Zipf expert ordering table present */
#define NC16_HDR_FLAG_V6_CRC32C              0x00040000U /* header/payload CRC is CRC32C (Castagnoli) */
#define NC16_HDR_FLAG_V6_SPLIT_W1W2          0x00080000U /* all expert slabs use split w1/w2 extents */
#define NC16_HDR_FLAG_V6_W2_CHUNKED          0x00100000U /* all expert slabs use 512 KiB w2 column chunks */
#define NC16_HDR_FLAG_V6_W2_PAGED4K          0x00200000U /* all expert slabs carry 4 KiB w2 page tables */
#define NC16_HDR_FLAG_V6_SCALES_TANS         0x00400000U /* all expert slabs use compressed E8M0 scales */
#define NC16_HDR_FLAG_V6_LMHEAD_EXTERNAL     0x00800000U /* output.weight NOT stored in this file; served
                                                           * bit-exactly by the Penumbra .penumbra sidecar
                                                           * named in nc16_v6_extension.lmhead_sidecar */

/* NC16-v6 table codec tags (nc16_v6_table_hdr.codec) */
#define NC16_V6_TBL_CODEC_SHK2     1U  /* BF16-SHK2-4W: 4352 B meta + 8192 B u32 LUT */
#define NC16_V6_TBL_CODEC_HUF_PAIR 2U  /* MXFP4-HUF-PAIR: 384 B meta + 4096 B u16 LUT */
#define NC16_V6_TBL_CODEC_E8M0_SC8 3U  /* v5 E8M0 scale table (tans_v5_table_t, table_log=8):
                                        *   meta = norm_freq[256]i16 (512 B) || sym_at[256]u8 (256 B) = 768 B
                                        *   lut  = 256 u32 = 1024 B ([31:24]=sym | [21:14]=mask | [13:10]=nb | [8]=ge67 | [7:0]=base) */
#define NC16_V6_TBL_CODEC_BFK2_V5  4U  /* v5 BF16 Shift+K2 table (tans_bf16_v5_table_t, table_log=10) for DWZ-48:
                                        *   meta = norm_freq[64]i16 (128 B) || sym_at[1024]u8 (1024 B) = 1152 B
                                        *   lut  = 1024 u32 = 4096 B ([31]=esc | [29:24]=sym | [22:14]=mask | [13:10]=nb | [9:0]=base) */

#define NC16_V6_TABLE_MAGIC 0x3656434EU /* "NCV6" */
#define NC16_V6_W2_MAGIC   0x36563257U /* "W2V6" */

/* V6 codec table record header (32 B), followed by meta[meta_bytes] + lut[lut_bytes].
 * SHK2:     meta = freq[64]u16 + cum[64]u16 + sym_slots[2048]u16 = 4352 B, lut = 2048 u32 = 8192 B
 * HUF_PAIR: meta = len[2][64]u8 + code_rev[2][64]u16 = 384 B,          lut = 2048 u16 = 4096 B */
typedef struct nc16_v6_table_hdr {
    uint32_t magic;        /* NC16_V6_TABLE_MAGIC */
    uint16_t codec;        /* NC16_V6_TBL_CODEC_* */
    uint16_t table_id;     /* index referenced by tensor_desc.table_id / slab hdr */
    uint32_t meta_bytes;   /* codec-specific encoder metadata byte size */
    uint32_t lut_bytes;    /* decode LUT byte size (8192 SHK2 / 4096 HUF_PAIR) */
    uint32_t crc32c;       /* CRC32C (Castagnoli) of meta||lut */
    uint32_t reserved[3];  /* pad to 32 B */
} nc16_v6_table_hdr_t;

/* V6 extension block carved from global header pad (offset 304, 256 B reserved).
 * Enabled when hdr.version == NC16_VERSION_V6. v7 does NOT reuse this layout
 * on disk (see nc16_v7_extension_t below); v7 flags live in hdr.flags. */
typedef struct nc16_v6_extension {
    uint64_t penumbra_offset;     /* integrated Penumbra lm_head section (0 if sidecar) */
    uint64_t penumbra_bytes;
    uint64_t order_table_offset;  /* CoAct/Zipf physical expert ordering table */
    uint64_t order_table_bytes;
    uint32_t order_table_count;   /* number of u16 expert-order entries */
    uint32_t v6_flags;            /* NC16_HDR_FLAG_V6_* mirror */
    uint32_t w2_chunk_bytes;      /* 512 KiB default column-chunk size */
    uint32_t w1_split_align;      /* 4096 default split w1 extent alignment */
    uint32_t header_crc32c;       /* CRC32C of 4096 B header (this field zeroed) */
    char     lmhead_sidecar[64];  /* NC16_HDR_FLAG_V6_LMHEAD_EXTERNAL: basename of the
                                   * Penumbra .penumbra sidecar (relative to the .nc16
                                   * directory) that serves output.weight bit-exactly */
    uint32_t reserved_v6[35];     /* pad to 256 B total */
} nc16_v6_extension_t;

/* V7 extension block AS ACTUALLY WRITTEN ON DISK by packer/pack_v7_repack.py
 * (#1066, f417c94) at the same offset 304. The words in [+24,+44) are
 * 4-byte-shifted vs nc16_v6_extension_t: order_table_bytes is a u32 @+24
 * (v6: u64 spanning +24..+31), order_table_count @+28 (v6: @+32), v6_flags
 * @+32 (v6: @+36), w2_stream_align @+36 (v6: w2_chunk_bytes @+40), slab_align
 * @+40 (v6: w1_split_align @+44); the @+44 word is a stale v6 copy and must be
 * ignored. header_crc32c @+48 and lmhead_sidecar @+52 match the v6 layout.
 * This is the on-disk truth for every v7 archive produced so far, including the
 * verified full repack models/nemochonk-nano-95b-mxfp4-v7.nc16.tmp (#1069).
 * Loaders must read version-dependently or normalize into the v6 view (see
 * Nc16V6Loader::open). TODO(#1066 follow-up): fix the writer to emit the
 * canonical nc16_v6_extension_t layout under a format rev + repack; until that
 * lands, parsers must keep accepting this shifted layout. */
typedef struct nc16_v7_extension {
    uint64_t penumbra_offset;     /* same as v6 */
    uint64_t penumbra_bytes;
    uint64_t order_table_offset;  /* same as v6 (@+16) */
    uint32_t order_table_bytes;   /* @+24 u32 (v6: u64 @+24) */
    uint32_t order_table_count;   /* @+28 (v6: @+32) */
    uint32_t v6_flags;            /* @+32 (v6: @+36); upper 16 bits of hdr.flags */
    uint32_t w2_stream_align;     /* @+36 = NC16_V7_W2_STREAM_ALIGN (64) */
    uint32_t slab_align;          /* @+40 = NC16_V7_SLAB_ALIGN (512) */
    uint32_t stale_v6_word;       /* @+44: stale v6 w1_split_align copy, ignore */
    uint32_t header_crc32c;       /* @+48, same offset as v6 */
    char     lmhead_sidecar[64];  /* @+52, same offset as v6 */
    uint32_t reserved_v7[35];     /* pad to 256 B total */
} nc16_v7_extension_t;

/* V6 per-expert split-extent descriptor (stored in expert TOC reserved[] when
 * NC16_SLAB_FLAG_V6_SPLIT_W1W2 is set). Allows GPU decode to fetch the w1
 * extent alone (4 KiB-aligned) and NPU prefill to fetch individual 512 KiB
 * w2 column chunks while skipping dead ReLU^2 columns bit-exactly. */
typedef struct nc16_v6_expert_extents {
    uint64_t w1_extent_off;    /* absolute file offset of 4 KiB-aligned w1 extent */
    uint32_t w1_extent_bytes;  /* padded byte size of w1 extent */
    uint32_t w1_payload_bytes; /* exact w1 payload bytes before tail pad */
    uint64_t w2_extent_off;    /* absolute file offset of 4 KiB-aligned w2 extent */
    uint32_t w2_extent_bytes;  /* padded byte size of w2 extent */
    uint32_t w2_payload_bytes; /* exact w2 payload bytes before tail pad */
    uint32_t w2_chunk_count;   /* number of 512 KiB column chunks in w2 extent */
    uint32_t w2_chunk_bytes;   /* byte size of each w2 column chunk (512 KiB) */
    uint32_t crc32c_w1;        /* CRC32C of w1 payload */
    uint32_t crc32c_w2;        /* CRC32C of w2 payload */
} nc16_v6_expert_extents_t;

/* NC16-v6 w2 extent header (64 B), present at offset 0 of every w2 extent when
 * NC16_SLAB_FLAG_V6_W2_PAGED4K is set. All offsets are relative to the w2
 * extent start. Layout:
 *   +0              : this header (64 B)
 *   +scales_off     : E8M0 w2 scales payload (raw 98304 B when scales_codec=0,
 *                     or init_states[64]u8 || u16 tANS stream when scales_codec=1)
 *   +col_dir_off    : grp64_off[64]u32 (256 B) || col_u16len[4096]u8 (4096 B) = 4352 B
 *   +pg_col_off     : pg_first_col[n_4k_pages]u16: orig-col index of the first
 *                     alive column (stream order) with >=1 u16 word in 4 KiB
 *                     page p (words [p*2048,(p+1)*2048)); 0xFFFF when page p
 *                     holds no column words (sentinel/padding only). Columns
 *                     intersecting page p are pg_first_col[p]..pg_first_col[p+1]
 *   +stream_off     : 4 KiB-aligned HUF_PAIR column-zskip u16 stream, padded to
 *                     n_4k_pages * 4096 B; stream_len is the exact byte count
 *                     (including the 4-u16 zero sentinel) */
typedef struct nc16_v6_w2_hdr {
    uint32_t magic;        /* NC16_V6_W2_MAGIC ("W2V6") */
    uint16_t n_alive;
    uint16_t n_4k_pages;
    uint32_t scales_off;
    uint32_t scales_len;
    uint32_t col_dir_off;
    uint32_t col_dir_len;  /* 4352 */
    uint32_t pg_col_off;
    uint32_t pg_col_len;   /* n_4k_pages * 2 */
    uint32_t stream_off;   /* 4 KiB-aligned, relative to extent start */
    uint32_t stream_len;   /* exact stream bytes incl 4-u16 sentinel */
    uint32_t stream_u16;   /* exact stream length in u16 words */
    uint8_t  perm_mode;    /* 0 = natural column order (fallback), 1 = cluC_allH (reserved) */
    uint8_t  scales_codec; /* 0 = raw, 1 = v5 wave64 tANS order-0 (tbl_w2_scale) */
    uint16_t base_e8m0;    /* w2 base E8M0 */
    uint32_t crc32c;       /* CRC32C of col_dir || pg_first_col (this header excluded) */
    uint32_t reserved[3];
} nc16_v6_w2_hdr_t;

/* NC16-v5 BF16 Shift+K2 tensor_desc.flags bits */
#define NC16_BFK2_SHIFT_MASK  3U  /* bits [1:0]: shift axis */
#define NC16_BFK2_SHIFT_CONST 0U  /* scalar base shift (also in td.reserved0) */
#define NC16_BFK2_SHIFT_ROW   1U  /* 1 B/row shift vector (sorted order when SORTED set) */
#define NC16_BFK2_SHIFT_COL   2U  /* 1 B/col shift vector (length K) */
#define NC16_BFK2_FLAG_SORTED 4U  /* bit [2]: length-sorted rows, orig_row in row_meta2[r*2+1]>>10 */

/* tensor_desc.flags bit for NC16_CODEC_PENUMBRA_LMHEAD descriptors:
 * the tensor payload is NOT in this file (file_offset == 0, all stream
 * sizes 0); raw_bytes and crc32 describe the original tensor and the
 * bit-exact payload lives in the Penumbra sidecar named by the v6 extension. */
#define NC16_TD_FLAG_V6_LMHEAD_EXTERNAL 0x0001U

/* NC16-v7 tensor_desc.flags bits (SHK2_4W wide-bitstream payloads) */
#define NC16_TD_FLAG_V7_SHK2_B128 0x0100U  /* SHK2_4W s1 bitstream uses wave32 b128 records + wave_off */
#define NC16_TD_FLAG_V7_SM6_B128  0x0200U  /* SHK2_4W sm6 uses wave32 k64 bank-staggered b128 blocks */

/* Header flags */
#define NC16_HDR_FLAG_PARTIAL_PACK  1U /* subset of layers/experts (e.g. unit test pack) */
#define NC16_HDR_FLAG_EMBED_PAD8K   2U /* tok_embeddings rows padded to 8192 B */

/* Expert slab flags */
#define NC16_SLAB_FLAG_W1_SCATTER     1U   /* w1_meta encodes orig_col scatter */
#define NC16_SLAB_FLAG_W2_ZSKIP       2U   /* w2 is K-major ReLU^2 zero-skip tANS (v2 legacy) */
#define NC16_SLAB_FLAG_W2_RAW_KM      4U   /* w2 is RAW K-major column-contiguous MXFP4 (v3) */
#define NC16_SLAB_FLAG_W1_V4_SORTED   8U   /* v4: w1 dual-bucket table_log=9, length-sorted wave64, 8B row_meta2 + 4B grp_base */
#define NC16_SLAB_FLAG_W1_SCALES_TANS 16U  /* v4: w1 E8M0 scales stored as wave64 tANS stream */
#define NC16_SLAB_FLAG_W2_V4_ZSKIP_1L 32U  /* v4: w2 ZSKIP-1L (1-lane 2-way dual-bucket table_log=9 per alive col) */
#define NC16_SLAB_FLAG_W2_V4_ROWMAJOR  64U   /* v4: w2 ROWMAJOR (768 x n_alive 4-way wave64 length-sorted dual-bucket) */
#define NC16_SLAB_FLAG_W2_SCALES_TANS  128U  /* v4: w2 E8M0 scales stored as wave64 tANS stream */
#define NC16_SLAB_FLAG_W1_V5_QUAD8     256U  /* v5: w1 table_log=8 4-bucket quad-seen67, u16 wave64, 4B states + 2B orig_col */
#define NC16_SLAB_FLAG_W1_SCALES_ORD1  512U  /* v5: w1 E8M0 scales wave64 order-1 2-ctx table_log=8 */
#define NC16_SLAB_FLAG_W2_V5_ZSKIP_1L  1024U /* v5: w2 table_log=8 2-bucket ZSKIP-1L, grp64_off[64] + col_u16len[4096] + u16 stream */
#define NC16_SLAB_FLAG_W2_V5_ROWMAJOR  2048U /* v5: w2 table_log=8 4-bucket quad-seen67 ROWMAJOR, u16 wave64, 4B states + 2B orig_row */
#define NC16_SLAB_FLAG_W2_SCALES_V5    4096U /* v5: w2 E8M0 scales wave64 order-0 table_log=8 */

#define NC16_SLAB_MAGIC 0x3253434EU    /* "NCS2" */

/* 4096-byte Global Header at offset 0 of .nc16 */
typedef struct nc16_global_header {
    char     magic[8];             /* "NC16\0\0\0\1" */
    uint32_t version;              /* NC16_VERSION (2) */
    uint32_t header_bytes;         /* 4096 */
    uint8_t  model_sha256[32];     /* SHA-256 of consolidated.safetensors.index.json */

    uint32_t n_layers;             /* 72 */
    uint32_t n_moe_layers;         /* 28 */
    uint32_t n_experts;            /* 512 */
    uint32_t expert_in_dim;        /* 768 */
    uint32_t expert_hidden_dim;    /* 4096 */
    uint32_t table_log;            /* 10 */
    uint32_t n_ways;               /* 4 */
    uint32_t page_align;           /* 4096 */

    /* Shared tANS decode LUTs section (4K-aligned) */
    uint64_t tans_tables_offset;
    uint64_t tans_tables_bytes;
    uint32_t tans_tables_count;
    uint32_t flags;

    /* Dense backbone TOC & data (4K-aligned) */
    uint64_t dense_toc_offset;
    uint64_t dense_data_offset;
    uint64_t dense_data_bytes;
    uint32_t dense_toc_count;
    uint32_t reserved0;

    /* Routed MXFP4 experts TOC & 4K-aligned contiguous slabs */
    uint64_t expert_toc_offset;
    uint64_t expert_data_offset;
    uint64_t expert_data_bytes;
    uint32_t expert_toc_count;
    uint32_t reserved1;

    /* Zero-RAM tok_embeddings section (4K-aligned, O_DIRECT row lookup) */
    uint64_t embed_offset;
    uint64_t embed_bytes;
    uint32_t embed_rows;           /* 262144 */
    uint32_t embed_cols;           /* 3072 */
    uint32_t embed_row_stride;     /* 6144 (raw BF16) or 8192 (8K-padded) */
    uint32_t reserved2;

    /* On-demand vision_mm section (4K-aligned, same BF16 tANS format) */
    uint64_t vision_toc_offset;
    uint64_t vision_data_offset;
    uint64_t vision_data_bytes;
    uint32_t vision_toc_count;
    uint32_t reserved3;

    /* Total file size and header CRC32 (computed with header_crc32 = 0) */
    uint64_t total_file_bytes;
    uint32_t header_crc32;
    uint32_t reserved4;

    /* Physical layer index for each logical MoE layer M00..M27 */
    uint16_t moe_layer_map[NC16_N_MOE_LAYERS];

    /* Pad to exact 4096 bytes */
    uint8_t  pad[4096 - 304];
} nc16_global_header_t;

/* On-disk tANS table header (followed immediately by exact 4096 B uint32_t lut[1024]). */
typedef struct nc16_tans_table_hdr {
    uint32_t table_id;
    uint16_t table_log;            /* 10 */
    uint16_t alphabet_size;        /* 16 for MXFP4 nibbles, 256 for BF16 exp */
    uint16_t n_ways;               /* 4 */
    uint16_t flags;                /* NC16_TANS_FLAG_* */
    uint32_t dtable_bytes;         /* exact 4096 B */
    int16_t  norm_freq[NC16_MAX_ALPHA]; /* 512 B; sums strictly to 1024 */
    uint32_t crc32;                /* CRC32 of norm_freq + lut[1024] */
    uint32_t reserved[3];
} nc16_tans_table_hdr_t;

/* 64-byte Expert Slab TOC Descriptor */
typedef struct nc16_expert_desc {
    uint64_t file_offset;          /* 4K-aligned start of slab in .nc16 */
    uint32_t slab_bytes;           /* 4K-aligned total read size (single O_DIRECT read) */
    uint32_t payload_bytes;        /* exact header + streams bytes before 4K tail pad */
    uint16_t layer_idx;            /* physical layer index (e.g. 5..66) */
    uint16_t moe_idx;              /* logical MoE index 0..27 */
    uint16_t expert_idx;           /* 0..511 */
    uint16_t n_alive;              /* live neuron count after joint dead_w2+w1 strip */
    uint16_t tbl_w1_nib;           /* tANS table index for w1 MXFP4 nibbles */
    uint16_t tbl_w2_nib;           /* tANS table index for w2 nibbles (v2); 0xFFFF when W2_RAW_KM */
    uint16_t w1_base_e8m0;         /* base E8M0 scale for w1 1-bit+escape prefix code */
    uint16_t flags;                /* NC16_SLAB_FLAG_* */
    uint32_t w1_stream_bytes;      /* w1 wave64-interleaved u32 stream bytes */
    uint32_t w2_stream_bytes;      /* w2 bytes: v2 tANS u32 stream / v3 raw nibble bytes */
    uint32_t neg0_canon_count;     /* audit count of -0.0 -> +0.0 canonicalized nibbles */
    uint32_t crc32;                /* CRC32 of slab payload bytes */
    uint32_t reserved[4];          /* pad to exact 64 bytes */
} nc16_expert_desc_t;

/* Per-slab header sitting at file_offset inside every 4K-aligned expert slab.
 * Total size: 640 bytes (64B-aligned). GPU-ready buffers follow contiguously
 * (each 64B-aligned, directly usable by nc16_tans_mxfp4.loom with 0 CPU unpack):
 *   1. w1_meta    : [n_alive, 3] i32 (p01 carries orig_col when NC16_SLAB_FLAG_W1_SCATTER)
 *   2. w1_stream  : wave64-interleaved u32 words (4-way tANS + 1-bit+escape E8M0)
 *   3. w2_scales  : [128, 12, 64] i8 (K-major raw E8M0 scales)
 *   4. w2_col_off : v2 tANS: [4096] i32 (u32 offset in w2_stream per original col; 0 for dead)
 *                   v3 RAW_KM: [4096] u16 (alive-rank per original col; 0 for dead)
 *   5. w2_stream  : v2 tANS: K-major wave64-interleaved u32 column tiles (+2 sentinel rows)
 *                   v3 RAW_KM: n_alive * 384 B raw column-contiguous MXFP4 nibbles
 *                              (alive order; column c at byte c*384; byte j of a column
 *                              holds nibbles of rows 2j (lo) and 2j+1 (hi))
 */
typedef struct nc16_expert_slab_hdr {
    uint32_t magic;                /* NC16_SLAB_MAGIC ("NCS2") */
    uint16_t layer_idx;
    uint16_t moe_idx;
    uint16_t expert_idx;
    uint16_t n_alive;
    uint16_t tbl_w1_nib;
    uint16_t tbl_w2_nib;
    uint16_t w1_base_e8m0;
    uint16_t flags;                /* NC16_SLAB_FLAG_* */
    uint32_t w1_meta_off;          /* offset from start of slab (64B-aligned) */
    uint32_t w1_meta_len;          /* bytes = n_alive * 12 */
    uint32_t w1_stream_off;        /* 64B-aligned */
    uint32_t w1_stream_len;        /* bytes = w1_stream_words * 4 */
    uint32_t w2_scales_off;        /* 64B-aligned */
    uint32_t w2_scales_len;        /* bytes = 128 * 12 * 64 = 98304 */
    uint32_t w2_col_off_off;       /* 64B-aligned */
    uint32_t w2_col_off_len;       /* v2: 4096*4 i32 / v3 RAW_KM: 4096*2 u16 = 8192 */
    uint32_t w2_stream_off;        /* 64B-aligned */
    uint32_t w2_stream_len;        /* v2: stream words*4 / v3 RAW_KM: n_alive*384 raw bytes */
    uint32_t neg0_canon_count;
    uint32_t payload_bytes;
    /* NC16-v4/v5 metadata fields (zero in v2/v3 slabs; preserves exact 640 B header size) */
    uint16_t w2_base_e8m0;         /* v4/v5: base E8M0 for w2 bucket */
    uint16_t tbl_w1_scale;         /* v4/v5: E8M0 scale table ID for w1 ctx0 (0xFFFF if inline/v3) */
    uint16_t tbl_w2_scale;         /* v4/v5: E8M0 scale table ID for w2 (0xFFFF if raw/v3) */
    uint16_t tbl_w1_scale_ctx1;    /* v5: ctx1 E8M0 scale table ID for order-1 w1 scales (0 in v2/v3/v4) */
    uint32_t w1_scales_off;        /* v4/v5: 64B-aligned offset of wave64 tANS w1_scales */
    uint32_t w1_scales_len;        /* v4/v5: byte length of wave64 tANS w1_scales */
    uint32_t w1_grp_base_off;      /* v4/v5: 64B-aligned offset of w1 grp_base[n_grp] u32 */
    uint32_t w2_grp_base_off;      /* v4/v5: 64B-aligned offset of w2 grp_base[12] u32 (ROWMAJOR) */
    uint32_t w1_orig_col_off;      /* v5: 64B-aligned offset of w1 orig_col[n_alive] u16 */
    uint32_t w2_orig_row_off;      /* v5: 64B-aligned offset of w2 orig_row[768] u16 (ROWMAJOR) */
    uint32_t reserved[7];          /* pad header fields to 128 B */
    uint64_t alive_bitmap[NC16_ALIVE_BITMAP_WORDS]; /* 512 B: bit j = 1 iff col j alive */
} nc16_expert_slab_hdr_t;

/* 128-byte Dense / Vision Tensor TOC Descriptor.
 * Payload layout starting at file_offset:
 *   NC16_CODEC_RAW:
 *     stream0_bytes = raw_bytes at offset 0 (stream1_bytes = stream2_bytes = 0)
 *   NC16_CODEC_BF16_TANS_W64:
 *     offset 0            : row_meta[N, 3] i32 (stream0_bytes)
 *     offset stream1_off  : exp_stream u32     (stream1_bytes)
 *     offset stream2_off  : sign_mant coalesced u8 (stream2_bytes)
 *   NC16_CODEC_BF16_W2_ZSKIP:
 *     offset 0            : col_off[K, N/768] i32 (stream0_bytes)
 *     offset stream1_off  : exp_stream u32        (stream1_bytes)
 *     offset stream2_off  : sm_i32[K, N/768, 64, 3] i32 (stream2_bytes)
 * where stream2_off = nc16_align_up(stream1_off + stream1_bytes, NC16_STREAM_ALIGN).
 */
typedef struct nc16_tensor_desc {
    char     name[64];             /* null-terminated safetensors key (max len 63) */
    uint64_t file_offset;          /* 64B-aligned (4K-aligned if >= 1 MiB) */
    uint64_t raw_bytes;            /* exact original byte size */
    uint32_t stream0_bytes;        /* row_meta / col_off (or raw bytes if RAW) */
    uint32_t stream1_bytes;        /* wave64-interleaved tANS u32 stream bytes */
    uint32_t shape[4];
    uint8_t  ndim;
    uint8_t  dtype;                /* enum nc16_dtype */
    uint8_t  codec;                /* enum nc16_codec */
    uint8_t  reserved0;
    uint16_t table_id;             /* tANS table index for stream1 */
    uint16_t flags;
    uint32_t crc32;                /* CRC32 of original raw tensor bytes */
    uint32_t stream1_off;          /* offset from file_offset to stream1 (64B-aligned) */
    uint32_t stream2_bytes;        /* coalesced sign|mant bytes (0 if RAW) */
} nc16_tensor_desc_t;

#ifdef __cplusplus
static_assert(sizeof(nc16_global_header_t) == 4096, "nc16_global_header_t must be 4096 B");
static_assert(sizeof(nc16_expert_desc_t) == 64, "nc16_expert_desc_t must be 64 B");
static_assert(sizeof(nc16_expert_slab_hdr_t) == 640, "nc16_expert_slab_hdr_t must be 640 B");
static_assert(sizeof(nc16_tensor_desc_t) == 128, "nc16_tensor_desc_t must be 128 B");
static_assert(sizeof(nc16_v6_table_hdr_t) == 32, "nc16_v6_table_hdr_t must be 32 B");
static_assert(sizeof(nc16_v6_extension_t) == 256, "nc16_v6_extension_t must be 256 B");
static_assert(sizeof(nc16_v7_extension_t) == 256, "nc16_v7_extension_t must be 256 B");
static_assert(sizeof(nc16_v6_expert_extents_t) == 48, "nc16_v6_expert_extents_t must be 48 B");
static_assert(sizeof(nc16_v6_w2_hdr_t) == 64, "nc16_v6_w2_hdr_t must be 64 B");
#else
_Static_assert(sizeof(nc16_global_header_t) == 4096, "nc16_global_header_t must be 4096 B");
_Static_assert(sizeof(nc16_expert_desc_t) == 64, "nc16_expert_desc_t must be 64 B");
_Static_assert(sizeof(nc16_expert_slab_hdr_t) == 640, "nc16_expert_slab_hdr_t must be 640 B");
_Static_assert(sizeof(nc16_tensor_desc_t) == 128, "nc16_tensor_desc_t must be 128 B");
_Static_assert(sizeof(nc16_v6_table_hdr_t) == 32, "nc16_v6_table_hdr_t must be 32 B");
_Static_assert(sizeof(nc16_v6_extension_t) == 256, "nc16_v6_extension_t must be 256 B");
_Static_assert(sizeof(nc16_v7_extension_t) == 256, "nc16_v7_extension_t must be 256 B");
_Static_assert(sizeof(nc16_v6_expert_extents_t) == 48, "nc16_v6_expert_extents_t must be 48 B");
_Static_assert(sizeof(nc16_v6_w2_hdr_t) == 64, "nc16_v6_w2_hdr_t must be 64 B");
#endif

static inline uint64_t nc16_align_up(uint64_t x, uint64_t align) {
    return (x + align - 1ULL) & ~(align - 1ULL);
}

static inline uint64_t nc16_tensor_stream2_off(const nc16_tensor_desc_t *td) {
    return nc16_align_up((uint64_t)td->stream1_off + (uint64_t)td->stream1_bytes,
                         NC16_STREAM_ALIGN);
}

/* Extension block lives at byte offset 304 inside the 4096 B global header pad.
 * Valid when hdr->version == NC16_VERSION_V6 (nc16_v6_extension_t layout) or
 * NC16_VERSION_V7 (nc16_v7_extension_t shifted layout). */
#define NC16_V6_EXT_OFFSET 304U
static inline const nc16_v6_extension_t *nc16_v6_ext(const nc16_global_header_t *hdr) {
    return (const nc16_v6_extension_t *)((const uint8_t *)hdr + NC16_V6_EXT_OFFSET);
}
static inline nc16_v6_extension_t *nc16_v6_ext_mut(nc16_global_header_t *hdr) {
    return (nc16_v6_extension_t *)((uint8_t *)hdr + NC16_V6_EXT_OFFSET);
}
/* v7 on-disk extension view (shifted word layout, see nc16_v7_extension_t). */
static inline const nc16_v7_extension_t *nc16_v7_ext(const nc16_global_header_t *hdr) {
    return (const nc16_v7_extension_t *)((const uint8_t *)hdr + NC16_V6_EXT_OFFSET);
}

/* CRC32C (Castagnoli, poly 0x1EDC6F41, reflected 0x82F63B78) — v6 integrity. */
uint32_t nc16_crc32c(const void *data, size_t len, uint32_t seed);

#ifdef __cplusplus
} /* extern "C" */

/* C++ runtime constants & type aliases (zero duplication with C header) */
static constexpr uint64_t kNc16Alignment = NC16_PAGE_ALIGN;
/* v7 is a strictly lossless repack of v6 (docs/V7_WIDE_BITSTREAM_ABI.md):
 * every archive_version == NC16_VERSION_V6 gate in the runtime also applies
 * to v7 archives. Use this helper instead of a bare == NC16_VERSION_V6. */
static constexpr bool Nc16IsV6Family(uint32_t version) {
    return version == NC16_VERSION_V6 || version == NC16_VERSION_V7;
}
static constexpr uint32_t kNc16DefaultMoeLayers = NC16_N_MOE_LAYERS;
static constexpr uint32_t kNc16DefaultExpertsPerLayer = NC16_N_EXPERTS;
static constexpr uint32_t kNc16DefaultTotalExperts =
    kNc16DefaultMoeLayers * kNc16DefaultExpertsPerLayer; /* 14,336 */
static constexpr uint32_t kNc16DefaultLatentDim = NC16_EXPERT_IN_DIM;
static constexpr uint32_t kNc16DefaultTopK = 10;
static constexpr uint32_t kNc16DefaultTansTableLog = NC16_TABLE_LOG; /* 10 */

using Nc16GlobalHeader = nc16_global_header_t;
using Nc16TansTableHeader = nc16_tans_table_hdr_t;
using Nc16ExpertDescriptor = nc16_expert_desc_t;
using Nc16ExpertSlabHeader = nc16_expert_slab_hdr_t;
using Nc16TensorDescriptor = nc16_tensor_desc_t;
using Nc16V6TableHeader = nc16_v6_table_hdr_t;
using Nc16V6Extension = nc16_v6_extension_t;
using Nc16V7Extension = nc16_v7_extension_t;
using Nc16V6ExpertExtents = nc16_v6_expert_extents_t;
using Nc16V6W2Header = nc16_v6_w2_hdr_t;
#endif

#endif /* NC16_FORMAT_H */
