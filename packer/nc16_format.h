#ifndef NC16_FORMAT_H
#define NC16_FORMAT_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Magic: "NC16\0\0\0\1" (little-endian uint64_t) */
#define NC16_MAGIC_BYTES   "NC16\0\0\0\1"
#define NC16_VERSION       1U
#define NC16_PAGE_ALIGN    4096U
#define NC16_STREAM_ALIGN  64U

#define NC16_TABLE_LOG     11U
#define NC16_TABLE_SIZE    (1U << NC16_TABLE_LOG) /* 2048 entries */
#define NC16_N_WAYS        8U
#define NC16_MAX_ALPHA     256U
#define NC16_MAX_TABLES    128U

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

/* tANS table flags */
#define NC16_TANS_FLAG_NIBBLE16 1U /* alphabet <= 16; stores 4 KiB dtable16 */
#define NC16_TANS_FLAG_BYTE256  2U /* alphabet <= 256; stores 8 KiB dtable32 */

/* Tensor dtypes */
enum nc16_dtype {
    NC16_DTYPE_BF16 = 1,
    NC16_DTYPE_F32  = 2,
    NC16_DTYPE_U8   = 3,
};

/* Tensor codecs */
enum nc16_codec {
    NC16_CODEC_RAW           = 0, /* raw contiguous bytes */
    NC16_CODEC_BF16_TANS_EXP = 1, /* stream0 = tANS BF16 exponents, stream1 = raw sign|mant u8 */
    NC16_CODEC_TANS_BYTE     = 2, /* stream0 = tANS raw bytes */
};

/* Header flags */
#define NC16_HDR_FLAG_PARTIAL_PACK  1U /* subset of layers/experts (e.g. unit test pack) */
#define NC16_HDR_FLAG_EMBED_PAD8K   2U /* tok_embeddings rows padded to 8192 B */

/* 4096-byte Global Header at offset 0 of .nc16 */
typedef struct nc16_global_header {
    char     magic[8];             /* "NC16\0\0\0\1" */
    uint32_t version;              /* NC16_VERSION */
    uint32_t header_bytes;         /* 4096 */
    uint8_t  model_sha256[32];     /* SHA-256 of consolidated.safetensors.index.json */

    uint32_t n_layers;             /* 72 */
    uint32_t n_moe_layers;         /* 28 */
    uint32_t n_experts;            /* 512 */
    uint32_t expert_in_dim;        /* 768 */
    uint32_t expert_hidden_dim;    /* 4096 */
    uint32_t table_log;            /* 11 */
    uint32_t n_ways;               /* 8 */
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

    /* Zero-RAM tok_embeddings section (4K-aligned, mmap / O_DIRECT row lookup) */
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

/* On-disk tANS table header (followed by norm_freq[256] and decode LUT).
 *   If flags & NC16_TANS_FLAG_NIBBLE16: followed by uint16_t dtable16[2048] (4096 B).
 *   If flags & NC16_TANS_FLAG_BYTE256:  followed by uint32_t dtable32[2048] (8192 B).
 */
typedef struct nc16_tans_table_hdr {
    uint32_t table_id;
    uint16_t table_log;            /* 11 */
    uint16_t alphabet_size;        /* <= 256 */
    uint16_t n_ways;               /* 8 */
    uint16_t flags;                /* NC16_TANS_FLAG_* */
    uint32_t dtable_bytes;         /* 4096 for dtable16, 8192 for dtable32 */
    int16_t  norm_freq[NC16_MAX_ALPHA]; /* 512 B; sums strictly to 1 << table_log */
    uint32_t crc32;                /* CRC32 of norm_freq + dtable */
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
    uint16_t tbl_w1_nib;           /* tANS table index for w1 canonical nibbles */
    uint16_t tbl_w1_scl;           /* tANS table index for w1 E8M0 scales */
    uint16_t tbl_w2_nib;           /* tANS table index for w2 canonical nibbles */
    uint16_t tbl_w2_scl;           /* tANS table index for w2 E8M0 scales */
    uint32_t w1_nib_stream_bytes;
    uint32_t w1_scl_stream_bytes;
    uint32_t w2_nib_stream_bytes;
    uint32_t w2_scl_stream_bytes;
    uint32_t neg0_canon_count;     /* audit count of -0.0 -> +0.0 canonicalized nibbles */
    uint32_t crc32;                /* CRC32 of slab payload bytes */
    uint32_t reserved[2];          /* pad to exact 64 bytes */
} nc16_expert_desc_t;

/* Per-slab header sitting at file_offset inside every 4K-aligned expert slab.
 * Total size: 640 bytes (64B-aligned). Streams follow contiguously (each 64B-aligned):
 *   1. w1_nib (n_alive * 768 nibbles, 8-way tANS)
 *   2. w1_scl (n_alive * 24 E8M0 bytes, 8-way tANS)
 *   3. w2_nib (768 * n_alive nibbles, 8-way tANS)
 *   4. w2_scl (768 * 128 E8M0 bytes, 8-way tANS)
 * Note: during matmul, w1[n_alive, 768] and w2[768, n_alive] share the exact same
 * dense neuron index space 0..n_alive-1 with zero mask overhead; alive_bitmap maps
 * alive columns back to original 0..4095 indices for w2 E8M0 block scale lookup and
 * bit-exact safetensors round-trip reconstruction.
 */
typedef struct nc16_expert_slab_hdr {
    uint32_t magic;                /* 0x3153434E ("NCS1") */
    uint16_t layer_idx;
    uint16_t moe_idx;
    uint16_t expert_idx;
    uint16_t n_alive;
    uint16_t tbl_w1_nib;
    uint16_t tbl_w1_scl;
    uint16_t tbl_w2_nib;
    uint16_t tbl_w2_scl;
    uint32_t w1_nib_off;           /* offset from start of slab (64B-aligned) */
    uint32_t w1_nib_len;
    uint32_t w1_scl_off;
    uint32_t w1_scl_len;
    uint32_t w2_nib_off;
    uint32_t w2_nib_len;
    uint32_t w2_scl_off;
    uint32_t w2_scl_len;
    uint32_t neg0_canon_count;
    uint32_t payload_bytes;
    uint32_t reserved[1];
    uint64_t alive_bitmap[NC16_ALIVE_BITMAP_WORDS]; /* 512 B: bit j = 1 iff col j alive */
    uint8_t  pad[64];                               /* pad 576 -> 640 B */
} nc16_expert_slab_hdr_t;

#define NC16_SLAB_MAGIC 0x3153434EU

/* 128-byte Dense / Vision Tensor TOC Descriptor */
typedef struct nc16_tensor_desc {
    char     name[64];             /* null-terminated safetensors key (max len 62) */
    uint64_t file_offset;          /* 64B-aligned (4K-aligned if >= 1 MiB) */
    uint64_t raw_bytes;            /* exact original byte size */
    uint32_t stream0_bytes;        /* tANS exp stream (BF16) or raw bytes (RAW) */
    uint32_t stream1_bytes;        /* raw sign|mant bytes (BF16) or 0 (RAW) */
    uint32_t shape[4];
    uint8_t  ndim;
    uint8_t  dtype;                /* enum nc16_dtype */
    uint8_t  codec;                /* enum nc16_codec */
    uint8_t  reserved0;
    uint16_t table_id;             /* tANS table index for stream0 */
    uint16_t flags;
    uint32_t crc32;                /* CRC32 of original raw tensor bytes */
    uint32_t stream1_off;          /* offset from file_offset to stream1 (64B-aligned) */
    uint32_t reserved1;
} nc16_tensor_desc_t;

#ifdef __cplusplus
static_assert(sizeof(nc16_global_header_t) == 4096, "nc16_global_header_t must be 4096 B");
static_assert(sizeof(nc16_expert_desc_t) == 64, "nc16_expert_desc_t must be 64 B");
static_assert(sizeof(nc16_expert_slab_hdr_t) == 640, "nc16_expert_slab_hdr_t must be 640 B");
static_assert(sizeof(nc16_tensor_desc_t) == 128, "nc16_tensor_desc_t must be 128 B");
#else
_Static_assert(sizeof(nc16_global_header_t) == 4096, "nc16_global_header_t must be 4096 B");
_Static_assert(sizeof(nc16_expert_desc_t) == 64, "nc16_expert_desc_t must be 64 B");
_Static_assert(sizeof(nc16_expert_slab_hdr_t) == 640, "nc16_expert_slab_hdr_t must be 640 B");
_Static_assert(sizeof(nc16_tensor_desc_t) == 128, "nc16_tensor_desc_t must be 128 B");
#endif

static inline uint64_t nc16_align_up(uint64_t x, uint64_t align) {
    return (x + align - 1ULL) & ~(align - 1ULL);
}

#ifdef __cplusplus
}
#endif

#endif /* NC16_FORMAT_H */
