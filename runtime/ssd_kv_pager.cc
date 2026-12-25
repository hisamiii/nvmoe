// Copyright 2026 NemoChonk-16G Contributors
// SSD-paged FP8 DSA KV ring + prefix-matched 128-256-token GDP+KV checkpoints.

#include "ssd_kv_pager.h"

#include <errno.h>
#include <fcntl.h>
#include <liburing.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <algorithm>
#include <cstring>
#include <tuple>

namespace nc16 {

namespace {

constexpr uint64_t kCkptMagic = 0x4E433136434B5054ULL;  // "NC16CKPT"

struct alignas(64) PrefixCheckpointDiskHeader {
  uint64_t magic;
  uint64_t prefix_hash;
  uint32_t token_count;
  uint32_t page_meta_count;
  uint64_t gdp_bytes;
  uint64_t kv_meta_bytes;
  uint64_t reserved[3];
};
static_assert(sizeof(PrefixCheckpointDiskHeader) == 64, "header must be 64B");

struct SerializedPageEntry {
  uint32_t layer_id;
  uint32_t page_index;
  uint64_t ssd_offset;
  uint32_t valid_tokens;
  uint32_t flags;
};

inline uint64_t SplitMix64(uint64_t x) {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}

}  // namespace

uint64_t ComputePrefixHash(const int32_t* token_ids, size_t count, uint64_t seed) {
  uint64_t h = seed;
  for (size_t i = 0; i < count; ++i) {
    h = SplitMix64(h ^ (static_cast<uint64_t>(static_cast<uint32_t>(token_ids[i])) +
                        (static_cast<uint64_t>(i) << 32)));
  }
  return h;
}

SsdKvPager::SsdKvPager() : ring_(std::make_unique<io_uring>()) {}

SsdKvPager::~SsdKvPager() { Close(); }

int SsdKvPager::Open(const std::string& kv_ring_path,
                     const std::string& checkpoint_path,
                     const SsdKvPagerConfig& config) {
  Close();
  cfg_ = config;

  const uint32_t page_bytes = PageBytes();
  if (page_bytes == 0 || (page_bytes % kNc16Alignment) != 0) {
    return -EINVAL;
  }
  if (cfg_.hot_ram_cap_bytes < page_bytes) {
    return -EINVAL;
  }

  int flags = O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC;
  if (cfg_.use_o_direct) {
    flags |= O_DIRECT;
  }
  kv_fd_ = ::open(kv_ring_path.c_str(), flags, 0600);
  if (kv_fd_ < 0) return -errno;

  if (!checkpoint_path.empty()) {
    ckpt_fd_ = ::open(checkpoint_path.c_str(), flags, 0600);
    if (ckpt_fd_ < 0) {
      int err = -errno;
      Close();
      return err;
    }
  }

  // Event-driven io_uring (zero busy-spin).
  io_uring_params params;
  std::memset(&params, 0, sizeof(params));
  params.flags = IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_COOP_TASKRUN;
  uint32_t qd = std::clamp(cfg_.queue_depth, 8U, 256U);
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

  max_hot_slots_ = static_cast<uint32_t>(cfg_.hot_ram_cap_bytes / page_bytes);
  hot_pool_bytes_ = static_cast<uint64_t>(max_hot_slots_) * page_bytes;
  void* ptr = nullptr;
  if (posix_memalign(&ptr, kNc16Alignment, hot_pool_bytes_) != 0 || ptr == nullptr) {
    Close();
    return -ENOMEM;
  }
  hot_pool_ = static_cast<uint8_t*>(ptr);
  std::memset(hot_pool_, 0, hot_pool_bytes_);

  free_hot_slots_.clear();
  free_hot_slots_.reserve(max_hot_slots_);
  for (uint32_t i = max_hot_slots_; i > 0; --i) {
    free_hot_slots_.push_back(i - 1);
  }

  hot_fifo_.clear();
  page_table_.clear();
  ckpt_index_.clear();
  next_ssd_offset_ = 0;
  next_ckpt_offset_ = 0;
  stats_ = SsdKvPagerStats{};
  return 0;
}

void SsdKvPager::Close() {
  if (ring_initialized_) {
    io_uring_queue_exit(ring_.get());
    ring_initialized_ = false;
  }
  if (kv_fd_ >= 0) {
    ::close(kv_fd_);
    kv_fd_ = -1;
  }
  if (ckpt_fd_ >= 0) {
    ::close(ckpt_fd_);
    ckpt_fd_ = -1;
  }
  if (hot_pool_ != nullptr) {
    free(hot_pool_);
    hot_pool_ = nullptr;
  }
  hot_pool_bytes_ = 0;
  max_hot_slots_ = 0;
  free_hot_slots_.clear();
  hot_fifo_.clear();
  page_table_.clear();
  ckpt_index_.clear();
}

int SsdKvPager::SubmitWriteBlocking(int fd, uint64_t offset, const void* buf,
                                    uint64_t len) {
  io_uring_sqe* sqe = io_uring_get_sqe(ring_.get());
  if (!sqe) return -EAGAIN;
  io_uring_prep_write(sqe, fd, buf, static_cast<unsigned>(len), offset);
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

int SsdKvPager::SubmitReadBatchBlocking(
    int fd, const std::vector<std::tuple<uint64_t, void*, uint64_t>>& ops) {
  if (ops.empty()) return 0;
  const uint32_t qd = cfg_.queue_depth;
  size_t next = 0;
  uint32_t in_flight = 0;
  int first_err = 0;

  while (next < ops.size() || in_flight > 0) {
    uint32_t sub = 0;
    while (next < ops.size() && in_flight < qd) {
      io_uring_sqe* sqe = io_uring_get_sqe(ring_.get());
      if (!sqe) break;
      const auto& [off, ptr, len] = ops[next];
      io_uring_prep_read(sqe, fd, ptr, static_cast<unsigned>(len), off);
      io_uring_sqe_set_data64(sqe, len);
      next++;
      in_flight++;
      sub++;
    }
    if (sub > 0) {
      int s = io_uring_submit(ring_.get());
      if (s < 0) return s;
    }
    if (in_flight > 0) {
      io_uring_cqe* cqe = nullptr;
      int rc = io_uring_wait_cqe(ring_.get(), &cqe);
      if (rc < 0) return rc;
      uint64_t expected = io_uring_cqe_get_data64(cqe);
      int32_t res = cqe->res;
      io_uring_cqe_seen(ring_.get(), cqe);
      in_flight--;
      if (res < 0 && first_err == 0) first_err = res;
      else if (static_cast<uint64_t>(res) != expected && first_err == 0)
        first_err = -EIO;

      while (in_flight > 0) {
        if (io_uring_peek_cqe(ring_.get(), &cqe) < 0) break;
        expected = io_uring_cqe_get_data64(cqe);
        res = cqe->res;
        io_uring_cqe_seen(ring_.get(), cqe);
        in_flight--;
        if (res < 0 && first_err == 0) first_err = res;
        else if (static_cast<uint64_t>(res) != expected && first_err == 0)
          first_err = -EIO;
      }
    }
  }
  return first_err;
}

int SsdKvPager::FlushPageToSsd(const KvPageKey& /*key*/, KvPageMeta* meta) {
  if (!meta || meta->hot_slot < 0) return -EINVAL;
  const uint32_t page_bytes = PageBytes();
  if (meta->ssd_offset == UINT64_MAX) {
    if (next_ssd_offset_ + page_bytes > cfg_.ssd_ring_capacity_bytes) {
      next_ssd_offset_ = 0;  // Ring wraparound
    }
    meta->ssd_offset = next_ssd_offset_;
    next_ssd_offset_ += page_bytes;
  }
  const uint8_t* src =
      hot_pool_ + static_cast<uint64_t>(meta->hot_slot) * page_bytes;
  int rc = SubmitWriteBlocking(kv_fd_, meta->ssd_offset, src, page_bytes);
  if (rc < 0) return rc;
  meta->dirty = false;
  meta->on_ssd = true;
  stats_.pages_flushed++;
  stats_.bytes_flushed += page_bytes;
  return 0;
}

int SsdKvPager::AllocateHotSlot(const KvPageKey& key) {
  if (!free_hot_slots_.empty()) {
    uint32_t slot = free_hot_slots_.back();
    free_hot_slots_.pop_back();
    hot_fifo_.push_back(key);
    stats_.hot_resident_bytes += PageBytes();
    return static_cast<int>(slot);
  }
  if (hot_fifo_.empty()) return -ENOMEM;

  // Evict oldest hot page (flushing sequentially to SSD via O_DIRECT if dirty).
  KvPageKey victim_key = hot_fifo_.front();
  hot_fifo_.pop_front();
  auto it = page_table_.find(victim_key);
  if (it == page_table_.end() || it->second.hot_slot < 0) {
    return -EIO;
  }
  if (it->second.dirty || !it->second.on_ssd) {
    int rc = FlushPageToSsd(victim_key, &it->second);
    if (rc < 0) return rc;
  }
  int slot = it->second.hot_slot;
  it->second.hot_slot = -1;
  hot_fifo_.push_back(key);
  return slot;
}

int SsdKvPager::AppendTokenKv(uint32_t layer_id, uint32_t token_pos,
                              const uint8_t* kv_bytes) {
  if (!IsOpen() || kv_bytes == nullptr || layer_id >= cfg_.n_dsa_layers) {
    return -EINVAL;
  }
  const uint32_t page_idx = token_pos / cfg_.tokens_per_page;
  const uint32_t tok_in_page = token_pos % cfg_.tokens_per_page;
  const KvPageKey key{layer_id, page_idx};

  auto& meta = page_table_[key];
  if (meta.hot_slot < 0) {
    int slot = AllocateHotSlot(key);
    if (slot < 0) return slot;
    meta.hot_slot = slot;
    uint8_t* dst_page = hot_pool_ + static_cast<uint64_t>(slot) * PageBytes();
    if (meta.on_ssd) {
      // Reload existing partial page from SSD before modifying.
      int rc = SubmitReadBatchBlocking(
          kv_fd_, {{meta.ssd_offset, dst_page, PageBytes()}});
      if (rc < 0) return rc;
    } else {
      std::memset(dst_page, 0, PageBytes());
    }
  }

  uint8_t* dst = hot_pool_ + static_cast<uint64_t>(meta.hot_slot) * PageBytes() +
                 static_cast<uint64_t>(tok_in_page) * cfg_.bytes_per_tok_per_layer;
  std::memcpy(dst, kv_bytes, cfg_.bytes_per_tok_per_layer);
  meta.dirty = true;
  if (tok_in_page + 1 > meta.valid_tokens) {
    meta.valid_tokens = tok_in_page + 1;
  }
  return 0;
}

int SsdKvPager::FlushDirtyPages() {
  if (!IsOpen()) return -EBADF;
  for (const auto& key : hot_fifo_) {
    auto it = page_table_.find(key);
    if (it != page_table_.end() && it->second.hot_slot >= 0 && it->second.dirty) {
      int rc = FlushPageToSsd(key, &it->second);
      if (rc < 0) return rc;
    }
  }
  return 0;
}

int SsdKvPager::GatherPages(const std::vector<KvPageKey>& keys,
                            const std::vector<uint8_t*>& out_buffers) {
  if (!IsOpen()) return -EBADF;
  if (keys.size() != out_buffers.size()) return -EINVAL;

  const uint32_t page_bytes = PageBytes();
  std::vector<std::tuple<uint64_t, void*, uint64_t>> cold_ops;
  cold_ops.reserve(keys.size());
  // F08 fix: O_DIRECT requires 4096B-aligned destination buffers. If any caller
  // (e.g., Python np.empty or std::vector<uint8_t>) passes an unaligned ptr,
  // bounce only those unaligned cold pages through a single 4K-aligned slab.
  std::vector<std::pair<uint8_t*, size_t>> unaligned_fixups;
  uint8_t* aligned_bounce = nullptr;
  size_t n_unaligned = 0;

  if (cfg_.use_o_direct) {
    for (size_t i = 0; i < keys.size(); ++i) {
      if (out_buffers[i] == nullptr) return -EINVAL;
      auto it = page_table_.find(keys[i]);
      if (it == page_table_.end()) return -ENOENT;
      if (it->second.hot_slot < 0 && it->second.on_ssd &&
          (reinterpret_cast<uintptr_t>(out_buffers[i]) & (kNc16Alignment - 1)) != 0) {
        n_unaligned++;
      }
    }
    if (n_unaligned > 0) {
      void* tmp = nullptr;
      if (posix_memalign(&tmp, kNc16Alignment, n_unaligned * page_bytes) != 0 ||
          tmp == nullptr) {
        return -ENOMEM;
      }
      aligned_bounce = static_cast<uint8_t*>(tmp);
    }
  }

  size_t bounce_idx = 0;
  for (size_t i = 0; i < keys.size(); ++i) {
    if (out_buffers[i] == nullptr) {
      if (aligned_bounce) free(aligned_bounce);
      return -EINVAL;
    }
    auto it = page_table_.find(keys[i]);
    if (it == page_table_.end()) {
      if (aligned_bounce) free(aligned_bounce);
      return -ENOENT;
    }
    const KvPageMeta& meta = it->second;
    if (meta.hot_slot >= 0) {
      const uint8_t* src =
          hot_pool_ + static_cast<uint64_t>(meta.hot_slot) * page_bytes;
      std::memcpy(out_buffers[i], src, page_bytes);
      stats_.hot_hits++;
    } else if (meta.on_ssd) {
      void* dst = out_buffers[i];
      if (aligned_bounce &&
          (reinterpret_cast<uintptr_t>(dst) & (kNc16Alignment - 1)) != 0) {
        dst = aligned_bounce + bounce_idx * page_bytes;
        unaligned_fixups.emplace_back(out_buffers[i], bounce_idx);
        bounce_idx++;
      }
      cold_ops.emplace_back(meta.ssd_offset, dst, page_bytes);
    } else {
      if (aligned_bounce) free(aligned_bounce);
      return -EIO;
    }
  }

  int rc = 0;
  if (!cold_ops.empty()) {
    rc = SubmitReadBatchBlocking(kv_fd_, cold_ops);
    if (rc == 0) {
      for (const auto& [dst_u8, b_idx] : unaligned_fixups) {
        std::memcpy(dst_u8, aligned_bounce + b_idx * page_bytes, page_bytes);
      }
      stats_.cold_fetches += cold_ops.size();
      stats_.bytes_fetched += cold_ops.size() * page_bytes;
    }
  }
  if (aligned_bounce) free(aligned_bounce);
  return rc;
}

int SsdKvPager::SavePrefixCheckpoint(const int32_t* token_ids,
                                     uint32_t token_count,
                                     const uint8_t* gdp_state,
                                     uint64_t gdp_bytes) {
  if (!IsOpen() || ckpt_fd_ < 0 || token_ids == nullptr || token_count == 0) {
    return -EINVAL;
  }
  // Ensure all dirty KV pages referenced by this checkpoint are durable on SSD.
  int rc = FlushDirtyPages();
  if (rc < 0) return rc;

  const uint64_t p_hash = ComputePrefixHash(token_ids, token_count);

  std::vector<SerializedPageEntry> metas;
  metas.reserve(page_table_.size());
  for (const auto& [k, m] : page_table_) {
    if (m.on_ssd) {
      metas.push_back(SerializedPageEntry{
          k.layer_id, k.page_index, m.ssd_offset, m.valid_tokens, 1U});
    }
  }

  const uint64_t kv_meta_bytes = metas.size() * sizeof(SerializedPageEntry);
  const uint64_t raw_bytes =
      sizeof(PrefixCheckpointDiskHeader) + gdp_bytes + kv_meta_bytes;
  const uint64_t disk_bytes = nc16_align_up(raw_bytes, kNc16Alignment);

  void* aligned_buf = nullptr;
  if (posix_memalign(&aligned_buf, kNc16Alignment, disk_bytes) != 0 ||
      aligned_buf == nullptr) {
    return -ENOMEM;
  }
  std::memset(aligned_buf, 0, disk_bytes);

  PrefixCheckpointDiskHeader hdr{};
  hdr.magic = kCkptMagic;
  hdr.prefix_hash = p_hash;
  hdr.token_count = token_count;
  hdr.page_meta_count = static_cast<uint32_t>(metas.size());
  hdr.gdp_bytes = gdp_bytes;
  hdr.kv_meta_bytes = kv_meta_bytes;

  uint8_t* dst = static_cast<uint8_t*>(aligned_buf);
  std::memcpy(dst, &hdr, sizeof(hdr));
  if (gdp_bytes > 0 && gdp_state != nullptr) {
    std::memcpy(dst + sizeof(hdr), gdp_state, gdp_bytes);
  }
  if (kv_meta_bytes > 0) {
    std::memcpy(dst + sizeof(hdr) + gdp_bytes, metas.data(), kv_meta_bytes);
  }

  const uint64_t write_off = next_ckpt_offset_;
  rc = SubmitWriteBlocking(ckpt_fd_, write_off, aligned_buf, disk_bytes);
  free(aligned_buf);
  if (rc < 0) return rc;

  next_ckpt_offset_ += disk_bytes;
  PrefixCheckpointEntry entry;
  entry.prefix_hash = p_hash;
  entry.token_count = token_count;
  entry.ssd_offset = write_off;
  entry.gdp_bytes = gdp_bytes;
  entry.kv_meta_bytes = kv_meta_bytes;
  entry.total_disk_bytes = disk_bytes;
  ckpt_index_[p_hash] = entry;
  stats_.checkpoints_saved++;
  return 0;
}

bool SsdKvPager::MatchLongestPrefix(const int32_t* token_ids, uint32_t count,
                                    PrefixCheckpointEntry* out_entry) const {
  if (!token_ids || count == 0 || ckpt_index_.empty()) return false;
  const uint32_t stride = std::max(cfg_.checkpoint_stride_tokens, 1U);
  bool found = false;
  PrefixCheckpointEntry best{};
  uint64_t h = 0x9E3779B97F4A7C15ULL;

  for (uint32_t i = 0; i < count; ++i) {
    h = SplitMix64(h ^ (static_cast<uint64_t>(static_cast<uint32_t>(token_ids[i])) +
                        (static_cast<uint64_t>(i) << 32)));
    const uint32_t len = i + 1;
    if ((len % stride) == 0 || len == count) {
      auto it = ckpt_index_.find(h);
      if (it != ckpt_index_.end() && it->second.token_count == len) {
        best = it->second;
        found = true;
      }
    }
  }
  if (found && out_entry) *out_entry = best;
  return found;
}

int SsdKvPager::RestorePrefixCheckpoint(const PrefixCheckpointEntry& entry,
                                        uint8_t* out_gdp_state,
                                        uint64_t gdp_capacity) {
  if (!IsOpen() || ckpt_fd_ < 0) return -EBADF;
  if (entry.gdp_bytes > gdp_capacity) return -ERANGE;

  void* aligned_buf = nullptr;
  if (posix_memalign(&aligned_buf, kNc16Alignment, entry.total_disk_bytes) != 0 ||
      aligned_buf == nullptr) {
    return -ENOMEM;
  }
  int rc = SubmitReadBatchBlocking(
      ckpt_fd_, {{entry.ssd_offset, aligned_buf, entry.total_disk_bytes}});
  if (rc < 0) {
    free(aligned_buf);
    return rc;
  }

  const uint8_t* src = static_cast<const uint8_t*>(aligned_buf);
  PrefixCheckpointDiskHeader hdr{};
  std::memcpy(&hdr, src, sizeof(hdr));
  if (hdr.magic != kCkptMagic || hdr.prefix_hash != entry.prefix_hash ||
      hdr.token_count != entry.token_count || hdr.gdp_bytes != entry.gdp_bytes) {
    free(aligned_buf);
    return -EILSEQ;
  }

  if (hdr.gdp_bytes > 0 && out_gdp_state != nullptr) {
    std::memcpy(out_gdp_state, src + sizeof(hdr), hdr.gdp_bytes);
  }
  free(aligned_buf);
  stats_.checkpoints_restored++;
  return 0;
}

}  // namespace nc16
