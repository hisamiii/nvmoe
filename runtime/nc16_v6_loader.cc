/* NC16 v6 zero-copy loader implementation. See nc16_v6_loader.h for docs. */

#include "nc16_v6_loader.h"

#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <unistd.h>

namespace nc16 {

/* CRC32C (Castagnoli, reflected poly 0x82F63B78) — matches packer/shannon_fast_codec.c */
static uint32_t crc32c_tab[256];
static bool crc32c_init = false;

static void init_crc32c() {
    for (uint32_t i = 0; i < 256; i++) {
        uint32_t c = i;
        for (int j = 0; j < 8; j++) {
            c = (c & 1U) ? (0x82F63B78U ^ (c >> 1)) : (c >> 1);
        }
        crc32c_tab[i] = c;
    }
    crc32c_init = true;
}

static uint32_t crc32c(const void* data, size_t len, uint32_t seed) {
    if (!crc32c_init) init_crc32c();
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint32_t c = ~seed;
    for (size_t i = 0; i < len; i++) {
        c = crc32c_tab[(c ^ p[i]) & 0xFFU] ^ (c >> 8);
    }
    return ~c;
}

Nc16V6Loader::~Nc16V6Loader() {
    close();
}

int Nc16V6Loader::open(const std::string& path) {
    close();
    fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd_ < 0) return -errno;
    path_ = path;

    struct stat st;
    if (fstat(fd_, &st) != 0) { close(); return -errno; }
    file_bytes_ = static_cast<uint64_t>(st.st_size);
    if (file_bytes_ < 4096) { close(); return -1; }

    /* read 4096 B global header */
    if (read_at(0, &hdr_, 4096) != 0) { close(); return -2; }

    if (memcmp(hdr_.magic, "NC16\0\0\0\1", 8) != 0) { close(); return -3; }
    if (hdr_.version != NC16_VERSION_V6 && hdr_.version != NC16_VERSION_V7) {
        close();
        return -4;
    }
    if (hdr_.header_bytes != 4096) { close(); return -5; }

    /* v6/v7 extension at offset 304 */
    memcpy(&v6_ext_, reinterpret_cast<const uint8_t*>(&hdr_) + NC16_V6_EXT_OFFSET,
           sizeof(v6_ext_));

    /* pack_v7_repack.py (#1066) writes the v7 extension with the shifted
     * nc16_v7_extension_t word layout (fields in [+24,+44) sit 4 bytes earlier
     * than in nc16_v6_extension_t; header_crc32c @+48 and lmhead_sidecar @+52
     * match). Normalize the shifted words into the canonical v6 struct view so
     * every consumer (slab_align/w2_stream_align/order_table/v6_flags) reads
     * correct values. v6 parsing is bit-identical to before. */
    if (hdr_.version == NC16_VERSION_V7) {
        const nc16_v7_extension_t* v7ext = nc16_v7_ext(&hdr_);
        v6_ext_.order_table_bytes = v7ext->order_table_bytes; /* u32 -> u64 */
        v6_ext_.order_table_count = v7ext->order_table_count;
        v6_ext_.v6_flags = v7ext->v6_flags;
        v6_ext_.w2_chunk_bytes = v7ext->w2_stream_align; /* slot repurposed */
        v6_ext_.w1_split_align = v7ext->slab_align;      /* slot repurposed */
    }

    /* v7 archives always carry a header CRC32C written by
     * packer/pack_v7_repack.py (CRC32C of the 4096 B header with the
     * header_crc32c field zeroed); enforce it at open. v6 keeps the legacy
     * opt-in verify_header_crc32c() path (backwards compatibility). */
    if (hdr_.version == NC16_VERSION_V7 && !verify_header_crc32c()) {
        close();
        return -10;
    }

    if (parse_tables() != 0) { close(); return -6; }
    if (parse_dense_toc() != 0) { close(); return -7; }
    if (parse_lmhead() != 0) { close(); return -9; }
    if (parse_expert_toc() != 0) { close(); return -8; }
    return 0;
}

void Nc16V6Loader::close() {
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    path_.clear();
    file_bytes_ = 0;
    tables_.clear();
    dense_toc_.clear();
    dense_index_.clear();
    experts_.clear();
    expert_index_.clear();
    lmhead_desc_ = nullptr;
}

int Nc16V6Loader::read_at(uint64_t off, void* dst, size_t len) const {
    size_t done = 0;
    while (done < len) {
        ssize_t r = pread(fd_, static_cast<char*>(dst) + done, len - done,
                          static_cast<off_t>(off + done));
        if (r <= 0) return -1;
        done += static_cast<size_t>(r);
    }
    return 0;
}

ssize_t Nc16V6Loader::pread_exact(uint64_t off, void* dst, size_t len) const {
    size_t done = 0;
    while (done < len) {
        ssize_t r = pread(fd_, static_cast<char*>(dst) + done, len - done,
                          static_cast<off_t>(off + done));
        if (r <= 0) return -1;
        done += static_cast<size_t>(r);
    }
    return static_cast<ssize_t>(done);
}

int Nc16V6Loader::parse_tables() {
    uint64_t off = hdr_.tans_tables_offset;
    uint64_t end = off + hdr_.tans_tables_bytes;
    uint32_t count = hdr_.tans_tables_count;
    const uint64_t tbl_align = table_align();  /* 64 B for v7, 4096 B for v6 */
    tables_.clear();
    tables_.reserve(count);

    for (uint32_t i = 0; i < count && off < end; i++) {
        Nc16V6TableHeader th;
        if (read_at(off, &th, sizeof(th)) != 0) return -1;
        if (th.magic != NC16_V6_TABLE_MAGIC) return -2;
        if (th.codec < NC16_V6_TBL_CODEC_SHK2 || th.codec > NC16_V6_TBL_CODEC_BFK2_V5) {
            return -3;
        }

        V6TableInfo info;
        info.table_id = th.table_id;
        info.codec = th.codec;
        info.file_offset = off;
        info.meta_offset = off + sizeof(th);
        info.lut_offset = info.meta_offset + th.meta_bytes;
        info.meta_bytes = th.meta_bytes;
        info.lut_bytes = th.lut_bytes;
        info.crc32c = th.crc32c;
        tables_.push_back(info);

        off = info.lut_offset + th.lut_bytes;
        off = nc16_align_up(off, tbl_align);
    }
    return 0;
}

int Nc16V6Loader::parse_dense_toc() {
    dense_toc_.clear();
    dense_index_.clear();
    uint32_t count = hdr_.dense_toc_count;
    if (count == 0) return 0;

    dense_toc_.resize(count);
    if (read_at(hdr_.dense_toc_offset, dense_toc_.data(),
                count * sizeof(Nc16TensorDescriptor)) != 0) {
        return -1;
    }
    for (size_t i = 0; i < count; i++) {
        /* name is null-terminated within 64 bytes */
        char name_buf[65];
        memcpy(name_buf, dense_toc_[i].name, 64);
        name_buf[64] = '\0';
        dense_index_[std::string(name_buf)] = i;
    }
    return 0;
}

int Nc16V6Loader::parse_lmhead() {
    lmhead_desc_ = nullptr;
    const bool flag = (hdr_.flags & NC16_HDR_FLAG_V6_LMHEAD_EXTERNAL) != 0;
    const Nc16TensorDescriptor* td = find_tensor("output.weight");
    if (!flag) {
        /* no external lm_head declared: an output.weight descriptor must not
         * claim the penumbra codec (which carries no in-file payload) */
        if (td && td->codec == NC16_CODEC_PENUMBRA_LMHEAD) return -1;
        return 0;
    }
    if (!td) return -2;
    if (td->codec != NC16_CODEC_PENUMBRA_LMHEAD) return -3;
    if (!(td->flags & NC16_TD_FLAG_V6_LMHEAD_EXTERNAL)) return -4;
    if (td->file_offset != 0) return -5;
    if (td->stream0_bytes != 0 || td->stream1_bytes != 0 || td->stream2_bytes != 0) return -6;
    if (td->raw_bytes == 0) return -7;
    if (v6_ext_.lmhead_sidecar[0] == '\0') return -8;
    /* sidecar must be a plain basename (no path separators, bounded scan) */
    for (size_t i = 0; i < sizeof(v6_ext_.lmhead_sidecar); ++i) {
        const char c = v6_ext_.lmhead_sidecar[i];
        if (c == '\0') break;
        if (c == '/' || c == '\\') return -9;
    }
    lmhead_desc_ = td;
    return 0;
}

int Nc16V6Loader::parse_expert_toc() {
    experts_.clear();
    expert_index_.clear();
    uint32_t count = hdr_.expert_toc_count;
    if (count == 0) return 0;

    std::vector<Nc16ExpertDescriptor> raw_descs(count);
    if (read_at(hdr_.expert_toc_offset, raw_descs.data(),
                count * sizeof(Nc16ExpertDescriptor)) != 0) {
        return -1;
    }

    experts_.resize(count);
    for (uint32_t i = 0; i < count; i++) {
        V6ExpertInfo& info = experts_[i];
        info.desc = raw_descs[i];
        info.w1_extent_off = raw_descs[i].file_offset;
        info.w1_extent_bytes = 0;
        info.w2_extent_off = 0;
        info.w2_extent_bytes = 0;
        info.n_alive = raw_descs[i].n_alive;
        info.slab_flags = raw_descs[i].flags;
        info.w1_stream_off = 0;
        info.w1_stream_len = 0;
        info.w1_scales_off = 0;
        info.w1_scales_len = 0;
        info.w1_grp_base_off = 0;
        info.w1_orig_col_off = 0;
        info.tbl_w1_scale = 0;
        info.tbl_w1_scale_ctx1 = 0;
        info.tbl_w2_scale = 0;
        info.has_w2v6 = false;
        info.w2_n_4k_pages = 0;
        info.w2_scales_off = 0;
        info.w2_scales_len = 0;
        info.w2_col_dir_off = 0;
        info.w2_col_dir_len = 0;
        info.w2_pg_col_off = 0;
        info.w2_pg_col_len = 0;
        info.w2_stream_off = 0;
        info.w2_stream_len = 0;
        info.w2_stream_u16 = 0;
        info.w2_perm_mode = 0;
        info.w2_scales_codec = 0;

        /* parse slab header from the w1 extent to get split offsets */
        if (parse_expert_slab_header(info) != 0) return -2;

        uint32_t key = (static_cast<uint32_t>(raw_descs[i].moe_idx) << 16)
                     | raw_descs[i].expert_idx;
        expert_index_[key] = i;
    }
    return 0;
}

int Nc16V6Loader::parse_expert_slab_header(V6ExpertInfo& info) const {
    Nc16ExpertSlabHeader sh;
    if (read_at(info.desc.file_offset, &sh, sizeof(sh)) != 0) return -1;
    if (sh.magic != NC16_SLAB_MAGIC) return -2;

    info.n_alive = sh.n_alive;
    info.slab_flags = sh.flags;
    info.w1_stream_off = sh.w1_stream_off;
    info.w1_stream_len = sh.w1_stream_len;
    info.w1_scales_off = sh.w1_scales_off;
    info.w1_scales_len = sh.w1_scales_len;
    info.w1_grp_base_off = sh.w1_grp_base_off;
    info.w1_orig_col_off = sh.w1_orig_col_off;
    info.tbl_w1_scale = sh.tbl_w1_scale;
    info.tbl_w1_scale_ctx1 = sh.tbl_w1_scale_ctx1;
    info.tbl_w2_scale = sh.tbl_w2_scale;

    /* when split, w2 extent follows the w1 extent at the archive slab
     * alignment (512 B for v7 V7_ALIGN512, 4 KiB for v6) */
    if (sh.flags & NC16_SLAB_FLAG_V6_SPLIT_W1W2) {
        /* w1 extent size = align_up(slab payload_bytes, slab_align) */
        uint64_t w1_extent_bytes = nc16_align_up(sh.payload_bytes, slab_align());
        info.w1_extent_bytes = static_cast<uint32_t>(w1_extent_bytes);
        info.w2_extent_off = info.desc.file_offset + w1_extent_bytes;
        /* w2 extent runs to the end of this slab's allocation */
        uint64_t slab_end = info.desc.file_offset + info.desc.slab_bytes;
        info.w2_extent_bytes = static_cast<uint32_t>(slab_end - info.w2_extent_off);
    } else {
        info.w1_extent_bytes = info.desc.slab_bytes;
        info.w2_extent_off = info.desc.file_offset;
        info.w2_extent_bytes = info.desc.slab_bytes;
    }

    /* "W2V6" w2 extent header (4 KiB page table + framed scales/stream) */
    if (sh.flags & NC16_SLAB_FLAG_V6_W2_PAGED4K) {
        Nc16V6W2Header w2h;
        if (read_at(info.w2_extent_off, &w2h, sizeof(w2h)) != 0) return -3;
        if (w2h.magic != NC16_V6_W2_MAGIC) return -4;
        /* v6: stream_off 4 KiB-aligned; v7: 64 B-aligned (NC16_V7_W2_STREAM_ALIGN) */
        if (w2h.stream_off % w2_stream_align() != 0) return -5;
        info.has_w2v6 = true;
        info.w2_n_4k_pages = w2h.n_4k_pages;
        info.w2_scales_off = w2h.scales_off;
        info.w2_scales_len = w2h.scales_len;
        info.w2_col_dir_off = w2h.col_dir_off;
        info.w2_col_dir_len = w2h.col_dir_len;
        info.w2_pg_col_off = w2h.pg_col_off;
        info.w2_pg_col_len = w2h.pg_col_len;
        info.w2_stream_off = w2h.stream_off;
        info.w2_stream_len = w2h.stream_len;
        info.w2_stream_u16 = w2h.stream_u16;
        info.w2_perm_mode = w2h.perm_mode;
        info.w2_scales_codec = w2h.scales_codec;
    }
    return 0;
}

const Nc16TensorDescriptor* Nc16V6Loader::find_tensor(const std::string& name) const {
    auto it = dense_index_.find(name);
    if (it == dense_index_.end()) return nullptr;
    return &dense_toc_[it->second];
}

const V6ExpertInfo* Nc16V6Loader::find_expert(uint16_t moe_idx, uint16_t expert_idx) const {
    uint32_t key = (static_cast<uint32_t>(moe_idx) << 16) | expert_idx;
    auto it = expert_index_.find(key);
    if (it == expert_index_.end()) return nullptr;
    return &experts_[it->second];
}

const V6TableInfo* Nc16V6Loader::find_table(uint16_t table_id) const {
    for (const auto& t : tables_) {
        if (t.table_id == table_id) return &t;
    }
    return nullptr;
}

uint64_t Nc16V6Loader::table_align() const {
    if (hdr_.version == NC16_VERSION_V7 &&
        (hdr_.flags & NC16_HDR_FLAG_V7_TBL_ALIGN64) != 0) {
        return NC16_V7_TABLE_ALIGN;
    }
    return NC16_PAGE_ALIGN;
}

uint64_t Nc16V6Loader::slab_align() const {
    if (hdr_.version == NC16_VERSION_V7) {
        /* open() normalized the on-disk v7 slab_align word (@+40) into the
         * w1_split_align slot; fall back to the header flag. */
        if (v6_ext_.w1_split_align != 0) return v6_ext_.w1_split_align;
        if ((hdr_.flags & NC16_HDR_FLAG_V7_SLAB_ALIGN512) != 0) return NC16_V7_SLAB_ALIGN;
    }
    return NC16_PAGE_ALIGN;
}

uint64_t Nc16V6Loader::w2_stream_align() const {
    if (hdr_.version == NC16_VERSION_V7) {
        /* open() normalized the on-disk v7 w2_stream_align word (@+36) into
         * the w2_chunk_bytes slot; fall back to the fixed default. */
        if (v6_ext_.w2_chunk_bytes != 0 && v6_ext_.w2_chunk_bytes <= NC16_PAGE_ALIGN) {
            return v6_ext_.w2_chunk_bytes;
        }
        return NC16_V7_W2_STREAM_ALIGN;
    }
    return NC16_PAGE_ALIGN;
}

bool Nc16V6Loader::verify_header_crc32c() const {
    Nc16GlobalHeader copy = hdr_;
    Nc16V6Extension* ext = nc16_v6_ext_mut(&copy);
    uint32_t expected = ext->header_crc32c;
    ext->header_crc32c = 0;
    uint32_t actual = crc32c(&copy, 4096, 0);
    return actual == expected;
}

}  // namespace nc16
