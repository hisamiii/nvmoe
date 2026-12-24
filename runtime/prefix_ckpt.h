// Copyright 2026 NemoChonk-16G Contributors
// 128-256-token GDP recurrent state + DSA KV page-table prefix checkpointing
// over event-driven O_DIRECT io_uring (zero busy-spin).
//
// Enables repeat coding-agent / multi-turn prompts to skip prefill by
// matching the longest saved rolling 64-bit prefix hash and restoring the
// compact ~15 MiB GDP state, full DSA KV page table, and optional FP8 indexer
// tail bit-exactly from NVMe.

#ifndef NC16_RUNTIME_PREFIX_CKPT_H_
#define NC16_RUNTIME_PREFIX_CKPT_H_

#include <stddef.h>
#include <stdint.h>

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "nc16_format.h"

struct io_uring;

namespace nc16 {

struct DsaPageTableEntry {
  uint32_t layer_id = 0;
  uint32_t page_index = 0;
  uint64_t ssd_offset = 0;
  uint32_t valid_tokens = 0;
  uint32_t flags = 0;

  bool operator==(const DsaPageTableEntry& o) const {
    return layer_id == o.layer_id && page_index == o.page_index &&
           ssd_offset == o.ssd_offset && valid_tokens == o.valid_tokens &&
           flags == o.flags;
  }
};

struct PrefixCkptConfig {
  uint32_t stride_tokens = 128;  // 128 or 256 token checkpoint stride
  uint32_t queue_depth = 32;
  bool use_o_direct = true;
  bool truncate_on_open = false;  // If false, reloads existing index from disk
};

struct PrefixCkptMeta {
  uint64_t prefix_hash = 0;
  uint32_t token_count = 0;
  uint64_t file_offset = 0;       // 4K-aligned offset in checkpoint file
  uint64_t disk_bytes = 0;        // 4K-aligned total record size on disk
  uint64_t gdp_bytes = 0;
  uint32_t page_table_count = 0;
  uint64_t indexer_tail_bytes = 0;
  uint32_t payload_crc32 = 0;
};

struct PrefixCkptPayload {
  std::vector<uint8_t> gdp_state;
  std::vector<DsaPageTableEntry> dsa_page_table;
  std::vector<uint8_t> indexer_tail;
};

struct PrefixCkptStats {
  uint64_t saved_count = 0;
  uint64_t restored_count = 0;
  uint64_t bytes_written = 0;
  uint64_t bytes_read = 0;
  uint64_t crc_errors = 0;
};

// Deterministic rolling 64-bit prefix hash (SplitMix64) for 128-256 tok checkpoints.
uint64_t ComputePrefixCkptHash(const int32_t* token_ids, size_t count,
                               uint64_t seed = 0x9E3779B97F4A7C15ULL);

// Standard ISO 3309 / IEEE 802.3 CRC32 for checkpoint payload integrity.
uint32_t ComputeCkptCrc32(const void* data, size_t len, uint32_t seed = 0);

class PrefixCheckpointStore {
 public:
  PrefixCheckpointStore();
  ~PrefixCheckpointStore();
  PrefixCheckpointStore(const PrefixCheckpointStore&) = delete;
  PrefixCheckpointStore& operator=(const PrefixCheckpointStore&) = delete;

  int Open(const std::string& path, const PrefixCkptConfig& config);
  void Close();
  bool IsOpen() const { return fd_ >= 0 && ring_initialized_; }

  // Reloads all valid 4K-aligned checkpoint records from the open file into
  // the in-memory prefix hash index (called automatically on Open when
  // truncate_on_open == false).
  int ReloadIndexFromDisk();

  // Persist a checkpoint at token_count (typically a multiple of 128 or 256).
  int SaveCheckpoint(const int32_t* token_ids, uint32_t token_count,
                     const uint8_t* gdp_state, uint64_t gdp_bytes,
                     const std::vector<DsaPageTableEntry>& dsa_page_table,
                     const uint8_t* indexer_tail = nullptr,
                     uint64_t indexer_tail_bytes = 0);

  // Match the longest saved prefix checkpoint for token_ids[0..count-1].
  bool MatchLongestPrefix(const int32_t* token_ids, uint32_t count,
                          PrefixCkptMeta* out_meta) const;

  // Bit-exact O_DIRECT restore of GDP state, DSA page table, and indexer tail.
  // Verifies magic, prefix_hash, token_count, and payload CRC32.
  int RestoreCheckpoint(const PrefixCkptMeta& meta,
                        PrefixCkptPayload* out_payload);

  size_t NumCheckpoints() const { return index_.size(); }
  const PrefixCkptStats& Stats() const { return stats_; }
  const PrefixCkptConfig& Config() const { return cfg_; }

 private:
  int WriteAlignedBlocking(uint64_t offset, const void* buf, uint64_t len);
  int ReadAlignedBlocking(uint64_t offset, void* buf, uint64_t len);

  PrefixCkptConfig cfg_;
  int fd_ = -1;
  std::unique_ptr<io_uring> ring_;
  bool ring_initialized_ = false;
  uint64_t next_offset_ = 0;

  std::unordered_map<uint64_t, PrefixCkptMeta> index_;
  PrefixCkptStats stats_;
};

}  // namespace nc16

#endif  // NC16_RUNTIME_PREFIX_CKPT_H_
