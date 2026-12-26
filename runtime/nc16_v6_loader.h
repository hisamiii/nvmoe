/* NC16 v6 zero-copy loader: O_DIRECT + io_uring-friendly header/index parser.
 *
 * Parses the v6 .nc16 global header, codec tables, dense TOC, and expert TOC
 * with zero CPU decompression and zero bounce buffers. All returned offsets
 * and lengths are directly usable for O_DIRECT pread / io_uring submission:
 *   - every section offset is 4 KiB-aligned
 *   - every payload length is exact (caller rounds up to 4 KiB for O_DIRECT)
 *   - split w1/w2 extents expose independent (offset, bytes) pairs so GPU
 *     decode can fetch w1 alone and NPU prefill can fetch w2 column chunks
 *
 * Usage:
 *   Nc16V6Loader loader;
 *   loader.open("/path/to/model.v6.nc16");
 *   const Nc16TensorDescriptor* td = loader.find_tensor("layers.5.attention.wk.weight");
 *   // td->file_offset, td->stream1_off, td->stream1_bytes ... all O_DIRECT-ready
 */

#ifndef NC16_V6_LOADER_H_
#define NC16_V6_LOADER_H_

#include <cstdint>
#include <string>
#include <vector>
#include <unordered_map>

#include "../include/nc16_format.h"

namespace nc16 {

struct V6TableInfo {
    uint16_t table_id;
    uint16_t codec;          /* NC16_V6_TBL_CODEC_SHK2 / NC16_V6_TBL_CODEC_HUF_PAIR */
    uint64_t file_offset;    /* absolute offset of the 32 B table header */
    uint64_t meta_offset;    /* absolute offset of meta bytes */
    uint64_t lut_offset;     /* absolute offset of LUT bytes */
    uint32_t meta_bytes;
    uint32_t lut_bytes;
    uint32_t crc32c;
};

struct V6ExpertInfo {
    Nc16ExpertDescriptor desc;
    /* split extent offsets (valid when NC16_SLAB_FLAG_V6_SPLIT_W1W2) */
    uint64_t w1_extent_off;
    uint32_t w1_extent_bytes;
    uint64_t w2_extent_off;
    uint32_t w2_extent_bytes;
    /* slab header fields parsed from the w1 extent */
    uint16_t n_alive;
    uint16_t slab_flags;
    uint32_t w1_stream_off;   /* offset from w1_extent_off */
    uint32_t w1_stream_len;
    uint32_t w1_scales_off;
    uint32_t w1_scales_len;
    uint32_t w1_grp_base_off;   /* v6: grp_base[n_grp64] u32; v7 (V7_W1_B128): wave_off[n_waves+1] u32 in u16 elements */
    uint32_t w1_orig_col_off;
    uint16_t tbl_w1_scale;
    uint16_t tbl_w1_scale_ctx1;
    uint16_t tbl_w2_scale;
    /* "W2V6" w2 extent header (valid when NC16_SLAB_FLAG_V6_W2_PAGED4K);
     * all offsets relative to w2_extent_off. v7 (V7_W2Z_B128): stream_off is
     * 64 B-aligned and the stream carries a 16 B (8 u16) EOF zero sentinel. */
    bool     has_w2v6;
    uint16_t w2_n_4k_pages;
    uint32_t w2_scales_off;
    uint32_t w2_scales_len;
    uint32_t w2_col_dir_off;
    uint32_t w2_col_dir_len;
    uint32_t w2_pg_col_off;
    uint32_t w2_pg_col_len;
    uint32_t w2_stream_off;
    uint32_t w2_stream_len;
    uint32_t w2_stream_u16;
    uint8_t  w2_perm_mode;
    uint8_t  w2_scales_codec;
};

class Nc16V6Loader {
  public:
    Nc16V6Loader() = default;
    ~Nc16V6Loader();

    Nc16V6Loader(const Nc16V6Loader&) = delete;
    Nc16V6Loader& operator=(const Nc16V6Loader&) = delete;

    /* Opens the .nc16 v6/v7 file, reads + validates the 4096 B global header,
     * loads the v6 codec table directory, dense TOC, and expert TOC.
     * Returns 0 on success, negative errno-style code on failure. */
    int open(const std::string& path);

    void close();

    bool is_open() const { return fd_ >= 0; }

    const Nc16GlobalHeader& header() const { return hdr_; }
    const Nc16V6Extension& v6_ext() const { return v6_ext_; }

    /* Archive version (NC16_VERSION_V6 or NC16_VERSION_V7). */
    uint32_t version() const { return hdr_.version; }
    bool is_v7() const { return hdr_.version == NC16_VERSION_V7; }

    /* v7 wide-bitstream capabilities (docs/V7_WIDE_BITSTREAM_ABI.md). */
    bool v7_wide_b128() const { return (hdr_.flags & NC16_HDR_FLAG_V7_WIDE_B128) != 0; }
    bool v7_per_layer_shk2() const {
        return (hdr_.flags & NC16_HDR_FLAG_V7_PER_LAYER_SHK2) != 0;
    }
    bool v7_zipf_order() const { return (hdr_.flags & NC16_HDR_FLAG_V7_ZIPF_ORDER) != 0; }

    /* Section alignments. v7 (flags + extension fields written by
     * packer/pack_v7_repack.py): 64 B NCV6 table records, 512 B slab/extents,
     * 64 B W2V6 stream_off. v6: 4096 B everywhere. */
    uint64_t table_align() const;
    uint64_t slab_align() const;
    uint64_t w2_stream_align() const;

    /* EOF zero-sentinel sizes for bounds-checked b128 stream reads
     * (docs/V7_WIDE_BITSTREAM_ABI.md section 1): v7 shrinks every sentinel so
     * 4B-aligned global_load_b128 refills stay in-bounds. v6 values: W2V6
     * stream 4 u16 (8 B), SHK2 s1 128 u32 (512 B), HUF_PAIR W1 256 u16 (512 B). */
    uint32_t w2z_sentinel_u16() const {
        return is_v7() ? NC16_V7_HUF_W2Z_SENTINEL_U16 : 4u;
    }
    uint32_t shk2_sentinel_u32() const {
        return is_v7() ? NC16_V7_SHK2_SENTINEL_U32 : 128u;
    }
    uint32_t w1_sentinel_u16() const {
        return is_v7() ? NC16_V7_HUF_W1_SENTINEL_U16 : 256u;
    }

    /* Dense tensor lookup by safetensors name. nullptr if not found. */
    const Nc16TensorDescriptor* find_tensor(const std::string& name) const;

    /* All dense tensor descriptors (TOC order). */
    const std::vector<Nc16TensorDescriptor>& dense_tensors() const { return dense_toc_; }

    /* All expert slab descriptors (TOC order). */
    const std::vector<V6ExpertInfo>& experts() const { return experts_; }

    /* Expert lookup by (moe_idx, expert_idx). nullptr if not found. */
    const V6ExpertInfo* find_expert(uint16_t moe_idx, uint16_t expert_idx) const;

    /* Codec table lookup by table_id. nullptr if not found. */
    const V6TableInfo* find_table(uint16_t table_id) const;

    const std::vector<V6TableInfo>& tables() const { return tables_; }

    /* Raw pread helper: reads exactly `len` bytes from `off` into `dst`.
     * `dst` must be 4 KiB-aligned and `len` a multiple of 4 KiB for O_DIRECT.
     * Returns bytes read or negative on error. */
    ssize_t pread_exact(uint64_t off, void* dst, size_t len) const;

    /* Validates header CRC32C. Returns true if match. */
    bool verify_header_crc32c() const;

    /* True when NC16_HDR_FLAG_V6_LMHEAD_EXTERNAL is set: output.weight is NOT
     * stored in this file and is served bit-exactly by the Penumbra sidecar. */
    bool lmhead_external() const {
        return (hdr_.flags & NC16_HDR_FLAG_V6_LMHEAD_EXTERNAL) != 0;
    }

    /* Basename of the Penumbra .penumbra sidecar serving output.weight
     * (relative to the .nc16 directory). Empty when lmhead_external() is
     * false. Validated against the dense TOC at open() time. */
    const char* lmhead_sidecar() const { return v6_ext_.lmhead_sidecar; }

    /* Descriptor of the external lm_head tensor, or nullptr. When present it
     * has codec == NC16_CODEC_PENUMBRA_LMHEAD, flags &
     * NC16_TD_FLAG_V6_LMHEAD_EXTERNAL, file_offset == 0 and all stream sizes
     * 0; raw_bytes/crc32 describe the original output.weight so a runtime can
     * verify the sidecar reconstructs to the same bytes. */
    const Nc16TensorDescriptor* lmhead_desc() const { return lmhead_desc_; }

    /* File path and size. */
    const std::string& path() const { return path_; }
    uint64_t file_bytes() const { return file_bytes_; }

  private:
    int read_at(uint64_t off, void* dst, size_t len) const;
    int parse_tables();
    int parse_dense_toc();
    int parse_lmhead();
    int parse_expert_toc();
    int parse_expert_slab_header(V6ExpertInfo& info) const;

    int fd_ = -1;
    std::string path_;
    uint64_t file_bytes_ = 0;
    Nc16GlobalHeader hdr_{};
    Nc16V6Extension v6_ext_{};
    const Nc16TensorDescriptor* lmhead_desc_ = nullptr;
    std::vector<V6TableInfo> tables_;
    std::vector<Nc16TensorDescriptor> dense_toc_;
    std::unordered_map<std::string, size_t> dense_index_;
    std::vector<V6ExpertInfo> experts_;
    std::unordered_map<uint32_t, size_t> expert_index_;  /* (moe_idx << 16) | expert_idx */
};

}  // namespace nc16

#endif  // NC16_V6_LOADER_H_
