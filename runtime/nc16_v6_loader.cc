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
    if (hdr_.version != NC16_VERSION_V6) { close(); return -4; }
    if (hdr_.header_bytes != 4096) { close(); return -5; }

    /* v6 extension at offset 304 */
    memcpy(&v6_ext_, reinterpret_cast<const uint8_t*>(&hdr_) + NC16_V6_EXT_OFFSET,
           sizeof(v6_ext_));

    if (parse_tables() != 0) { close(); return -6; }
    if (parse_dense_toc() != 0) { close(); return -7; }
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
    tables_.clear();
    tables_.reserve(count);

    for (uint32_t i = 0; i < count && off < end; i++) {
        Nc16V6TableHeader th;
        if (read_at(off, &th, sizeof(th)) != 0) return -1;
        if (th.magic != NC16_V6_TABLE_MAGIC) return -2;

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
        off = nc16_align_up(off, NC16_PAGE_ALIGN);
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

    /* when split, w2 extent follows the w1 extent at a 4 KiB boundary */
    if (sh.flags & NC16_SLAB_FLAG_V6_SPLIT_W1W2) {
        /* w1 extent size = align_up(slab payload_bytes, 4096) */
        uint64_t w1_extent_bytes = nc16_align_up(sh.payload_bytes, NC16_PAGE_ALIGN);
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

bool Nc16V6Loader::verify_header_crc32c() const {
    Nc16GlobalHeader copy = hdr_;
    Nc16V6Extension* ext = nc16_v6_ext_mut(&copy);
    uint32_t expected = ext->header_crc32c;
    ext->header_crc32c = 0;
    uint32_t actual = crc32c(&copy, 4096, 0);
    return actual == expected;
}

}  // namespace nc16
