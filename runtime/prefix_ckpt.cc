// Copyright 2026 NemoChonk-16G Contributors
// 128-256-token GDP recurrent state + DSA KV page-table prefix checkpointing
// over event-driven O_DIRECT io_uring.

#include "prefix_ckpt.h"
#include "uring_issue_mode.h"

#include <errno.h>
#include <fcntl.h>
#include <liburing.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstring>

namespace nc16 {

namespace {

constexpr uint64_t kPrefixCkptMagic = 0x4E43313650434B32ULL;  // "NC16PCK2"
constexpr uint32_t kPrefixCkptVersion = 2;

struct alignas(64) PrefixCkptDiskHeader {
  uint64_t magic;
  uint64_t prefix_hash;
  uint32_t version;
  uint32_t token_count;
  uint32_t stride_tokens;
  uint32_t page_table_count;
  uint64_t gdp_bytes;
  uint64_t indexer_tail_bytes;
  uint64_t disk_bytes;
  uint32_t payload_crc32;
  uint32_t reserved;
};
static_assert(sizeof(PrefixCkptDiskHeader) == 64,
              "PrefixCkptDiskHeader must be 64B");

inline uint64_t SplitMix64(uint64_t x) {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}

uint32_t Crc32TableEntry(uint32_t i) {
  uint32_t c = i;
  for (int j = 0; j < 8; ++j) {
    c = (c & 1U) ? (0xEDB88320U ^ (c >> 1)) : (c >> 1);
  }
  return c;
}

}  // namespace

uint64_t ComputePrefixCkptHash(const int32_t* token_ids, size_t count,
                               uint64_t seed) {
  uint64_t h = seed;
  for (size_t i = 0; i < count; ++i) {
    h = SplitMix64(h ^ (static_cast<uint64_t>(static_cast<uint32_t>(token_ids[i])) +
                        (static_cast<uint64_t>(i) << 32)));
  }
  return h;
}

uint32_t ComputeCkptCrc32(const void* data, size_t len, uint32_t seed) {
  static uint32_t table[256];
  static bool inited = false;
  if (!inited) {
    for (uint32_t i = 0; i < 256; ++i) table[i] = Crc32TableEntry(i);
    inited = true;
  }
  const uint8_t* p = static_cast<const uint8_t*>(data);
  uint32_t c = ~seed;
  for (size_t i = 0; i < len; ++i) {
    c = table[(c ^ p[i]) & 0xFFU] ^ (c >> 8);
  }
  return ~c;
}

PrefixCheckpointStore::PrefixCheckpointStore()
    : ring_(std::make_unique<io_uring>()) {}

PrefixCheckpointStore::~PrefixCheckpointStore() { Close(); }

int PrefixCheckpointStore::Open(const std::string& path,
                                const PrefixCkptConfig& config) {
  Close();
  cfg_ = config;
  if (cfg_.stride_tokens == 0) cfg_.stride_tokens = 128;

  int flags = O_RDWR | O_CREAT | O_CLOEXEC;
  if (cfg_.truncate_on_open) flags |= O_TRUNC;
  if (cfg_.use_o_direct) flags |= O_DIRECT;

  fd_ = ::open(path.c_str(), flags, 0600);
  if (fd_ < 0) return -errno;

  io_uring_params params;
  std::memset(&params, 0, sizeof(params));
  params.flags = uring_setup_flags(IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_COOP_TASKRUN);
  uint32_t qd = std::clamp(cfg_.queue_depth, 4U, 128U);
  int rc = io_uring_queue_init_params(qd, ring_.get(), &params);
  if (rc < 0) {
    std::memset(&params, 0, sizeof(params));
    rc = io_uring_queue_init_params(qd, ring_.get(), &params);
  }
  if (rc < 0) {
    Close();
    return rc;
  }
  ring_initialized_ = true;
  index_.clear();
  next_offset_ = 0;
  stats_ = PrefixCkptStats{};

  if (!cfg_.truncate_on_open) {
    rc = ReloadIndexFromDisk();
    if (rc < 0) {
      Close();
      return rc;
    }
  }
  return 0;
}

void PrefixCheckpointStore::Close() {
  if (ring_initialized_) {
    io_uring_queue_exit(ring_.get());
    ring_initialized_ = false;
  }
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
  index_.clear();
  next_offset_ = 0;
}

int PrefixCheckpointStore::WriteAlignedBlocking(uint64_t offset,
                                                const void* buf, uint64_t len) {
  io_uring_sqe* sqe = io_uring_get_sqe(ring_.get());
  if (!sqe) return -EAGAIN;
  io_uring_prep_write(sqe, fd_, buf, static_cast<unsigned>(len), offset);
  int s = io_uring_submit(ring_.get());
  if (s < 0) return s;

  io_uring_cqe* cqe = nullptr;
  int rc = io_uring_wait_cqe(ring_.get(), &cqe);
  if (rc < 0) return rc;
  int32_t res = cqe->res;
  io_uring_cqe_seen(ring_.get(), cqe);
  if (res < 0) return res;
  if (static_cast<uint64_t>(res) != len) return -EIO;
  return 0;
}

int PrefixCheckpointStore::ReadAlignedBlocking(uint64_t offset, void* buf,
                                               uint64_t len) {
  io_uring_sqe* sqe = io_uring_get_sqe(ring_.get());
  if (!sqe) return -EAGAIN;
  io_uring_prep_read(sqe, fd_, buf, static_cast<unsigned>(len), offset);
  int s = io_uring_submit(ring_.get());
  if (s < 0) return s;

  io_uring_cqe* cqe = nullptr;
  int rc = io_uring_wait_cqe(ring_.get(), &cqe);
  if (rc < 0) return rc;
  int32_t res = cqe->res;
  io_uring_cqe_seen(ring_.get(), cqe);
  if (res < 0) return res;
  if (static_cast<uint64_t>(res) != len) return -EIO;
  return 0;
}

int PrefixCheckpointStore::ReloadIndexFromDisk() {
  if (!IsOpen()) return -EBADF;
  struct stat st {};
  if (::fstat(fd_, &st) != 0) return -errno;
  const uint64_t file_size = static_cast<uint64_t>(st.st_size);

  index_.clear();
  next_offset_ = 0;
  if (file_size < kNc16Alignment) return 0;

  void* page_buf = nullptr;
  if (posix_memalign(&page_buf, kNc16Alignment, kNc16Alignment) != 0 ||
      page_buf == nullptr) {
    return -ENOMEM;
  }

  uint64_t off = 0;
  while (off + kNc16Alignment <= file_size) {
    int rc = ReadAlignedBlocking(off, page_buf, kNc16Alignment);
    if (rc < 0) {
      free(page_buf);
      return rc;
    }
    PrefixCkptDiskHeader hdr{};
    std::memcpy(&hdr, page_buf, sizeof(hdr));
    if (hdr.magic != kPrefixCkptMagic || hdr.version != kPrefixCkptVersion ||
        hdr.disk_bytes < kNc16Alignment ||
        (hdr.disk_bytes % kNc16Alignment) != 0 ||
        off + hdr.disk_bytes > file_size) {
      break;
    }

    PrefixCkptMeta meta{};
    meta.prefix_hash = hdr.prefix_hash;
    meta.token_count = hdr.token_count;
    meta.file_offset = off;
    meta.disk_bytes = hdr.disk_bytes;
    meta.gdp_bytes = hdr.gdp_bytes;
    meta.page_table_count = hdr.page_table_count;
    meta.indexer_tail_bytes = hdr.indexer_tail_bytes;
    meta.payload_crc32 = hdr.payload_crc32;
    index_[meta.prefix_hash] = meta;
    off += hdr.disk_bytes;
  }
  next_offset_ = off;
  free(page_buf);
  return 0;
}

int PrefixCheckpointStore::SaveCheckpoint(
    const int32_t* token_ids, uint32_t token_count, const uint8_t* gdp_state,
    uint64_t gdp_bytes, const std::vector<DsaPageTableEntry>& dsa_page_table,
    const uint8_t* indexer_tail, uint64_t indexer_tail_bytes) {
  if (!IsOpen() || token_ids == nullptr || token_count == 0) return -EINVAL;
  if (gdp_bytes > 0 && gdp_state == nullptr) return -EINVAL;
  if (indexer_tail_bytes > 0 && indexer_tail == nullptr) return -EINVAL;

  const uint64_t p_hash = ComputePrefixCkptHash(token_ids, token_count);
  const uint64_t pt_bytes =
      static_cast<uint64_t>(dsa_page_table.size()) * sizeof(DsaPageTableEntry);
  const uint64_t payload_bytes = gdp_bytes + pt_bytes + indexer_tail_bytes;
  const uint64_t raw_bytes = sizeof(PrefixCkptDiskHeader) + payload_bytes;
  const uint64_t disk_bytes = nc16_align_up(raw_bytes, kNc16Alignment);

  void* aligned_buf = nullptr;
  if (posix_memalign(&aligned_buf, kNc16Alignment, disk_bytes) != 0 ||
      aligned_buf == nullptr) {
    return -ENOMEM;
  }
  std::memset(aligned_buf, 0, disk_bytes);

  uint8_t* base = static_cast<uint8_t*>(aligned_buf);
  uint8_t* payload_ptr = base + sizeof(PrefixCkptDiskHeader);
  uint64_t cur = 0;
  if (gdp_bytes > 0) {
    std::memcpy(payload_ptr + cur, gdp_state, gdp_bytes);
    cur += gdp_bytes;
  }
  if (pt_bytes > 0) {
    std::memcpy(payload_ptr + cur, dsa_page_table.data(), pt_bytes);
    cur += pt_bytes;
  }
  if (indexer_tail_bytes > 0) {
    std::memcpy(payload_ptr + cur, indexer_tail, indexer_tail_bytes);
    cur += indexer_tail_bytes;
  }
  const uint32_t crc = ComputeCkptCrc32(payload_ptr, payload_bytes);

  PrefixCkptDiskHeader hdr{};
  hdr.magic = kPrefixCkptMagic;
  hdr.prefix_hash = p_hash;
  hdr.version = kPrefixCkptVersion;
  hdr.token_count = token_count;
  hdr.stride_tokens = cfg_.stride_tokens;
  hdr.page_table_count = static_cast<uint32_t>(dsa_page_table.size());
  hdr.gdp_bytes = gdp_bytes;
  hdr.indexer_tail_bytes = indexer_tail_bytes;
  hdr.disk_bytes = disk_bytes;
  hdr.payload_crc32 = crc;
  std::memcpy(base, &hdr, sizeof(hdr));

  const uint64_t write_off = next_offset_;
  int rc = WriteAlignedBlocking(write_off, aligned_buf, disk_bytes);
  free(aligned_buf);
  if (rc < 0) return rc;

  next_offset_ += disk_bytes;
  PrefixCkptMeta meta{};
  meta.prefix_hash = p_hash;
  meta.token_count = token_count;
  meta.file_offset = write_off;
  meta.disk_bytes = disk_bytes;
  meta.gdp_bytes = gdp_bytes;
  meta.page_table_count = hdr.page_table_count;
  meta.indexer_tail_bytes = indexer_tail_bytes;
  meta.payload_crc32 = crc;
  index_[p_hash] = meta;

  stats_.saved_count++;
  stats_.bytes_written += disk_bytes;
  return 0;
}

bool PrefixCheckpointStore::MatchLongestPrefix(const int32_t* token_ids,
                                               uint32_t count,
                                               PrefixCkptMeta* out_meta) const {
  if (!token_ids || count == 0 || index_.empty()) return false;
  const uint32_t stride = std::max(cfg_.stride_tokens, 1U);
  bool found = false;
  PrefixCkptMeta best{};
  uint64_t h = 0x9E3779B97F4A7C15ULL;

  for (uint32_t i = 0; i < count; ++i) {
    h = SplitMix64(h ^ (static_cast<uint64_t>(static_cast<uint32_t>(token_ids[i])) +
                        (static_cast<uint64_t>(i) << 32)));
    const uint32_t len = i + 1;
    if ((len % stride) == 0 || len == count) {
      auto it = index_.find(h);
      if (it != index_.end() && it->second.token_count == len) {
        best = it->second;
        found = true;
      }
    }
  }
  if (found && out_meta) *out_meta = best;
  return found;
}

int PrefixCheckpointStore::RestoreCheckpoint(const PrefixCkptMeta& meta,
                                             PrefixCkptPayload* out_payload) {
  if (!IsOpen() || out_payload == nullptr || meta.disk_bytes < kNc16Alignment) {
    return -EINVAL;
  }

  void* aligned_buf = nullptr;
  if (posix_memalign(&aligned_buf, kNc16Alignment, meta.disk_bytes) != 0 ||
      aligned_buf == nullptr) {
    return -ENOMEM;
  }
  int rc = ReadAlignedBlocking(meta.file_offset, aligned_buf, meta.disk_bytes);
  if (rc < 0) {
    free(aligned_buf);
    return rc;
  }

  const uint8_t* base = static_cast<const uint8_t*>(aligned_buf);
  PrefixCkptDiskHeader hdr{};
  std::memcpy(&hdr, base, sizeof(hdr));
  if (hdr.magic != kPrefixCkptMagic || hdr.version != kPrefixCkptVersion ||
      hdr.prefix_hash != meta.prefix_hash ||
      hdr.token_count != meta.token_count) {
    free(aligned_buf);
    return -EIO;
  }

  const uint64_t pt_bytes =
      static_cast<uint64_t>(hdr.page_table_count) * sizeof(DsaPageTableEntry);
  const uint64_t payload_bytes =
      hdr.gdp_bytes + pt_bytes + hdr.indexer_tail_bytes;
  if (sizeof(PrefixCkptDiskHeader) + payload_bytes > meta.disk_bytes) {
    free(aligned_buf);
    return -EIO;
  }

  const uint8_t* payload_ptr = base + sizeof(PrefixCkptDiskHeader);
  const uint32_t calc_crc = ComputeCkptCrc32(payload_ptr, payload_bytes);
  if (calc_crc != hdr.payload_crc32) {
    stats_.crc_errors++;
    free(aligned_buf);
    return -EBADMSG;
  }

  out_payload->gdp_state.resize(hdr.gdp_bytes);
  out_payload->dsa_page_table.resize(hdr.page_table_count);
  out_payload->indexer_tail.resize(hdr.indexer_tail_bytes);

  uint64_t cur = 0;
  if (hdr.gdp_bytes > 0) {
    std::memcpy(out_payload->gdp_state.data(), payload_ptr + cur, hdr.gdp_bytes);
    cur += hdr.gdp_bytes;
  }
  if (pt_bytes > 0) {
    std::memcpy(out_payload->dsa_page_table.data(), payload_ptr + cur, pt_bytes);
    cur += pt_bytes;
  }
  if (hdr.indexer_tail_bytes > 0) {
    std::memcpy(out_payload->indexer_tail.data(), payload_ptr + cur,
                hdr.indexer_tail_bytes);
    cur += hdr.indexer_tail_bytes;
  }

  free(aligned_buf);
  stats_.restored_count++;
  stats_.bytes_read += meta.disk_bytes;
  return 0;
}

}  // namespace nc16
