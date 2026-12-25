// Copyright 2026 NemoChonk-16G Contributors
// SSD-paged FP8 DSA KV ring + prefix-matched 128-256-token GDP+KV checkpoints.
//
// Geometry (NemoChonk-Nano-95B-A7B):
//   - 8 DSA sparse attention layers.
//   - 4 KiB/tok across 8 DSA layers (512 B/tok/layer) -> 16-32 KiB contiguous
//     per-layer page blocks hold 32-64 tokens/page (4K-aligned for O_DIRECT).
//   - RAM hot window strictly capped at 128 MiB (configurable) with sequential
//     O_DIRECT io_uring flush to the SSD KV ring file.
//   - Cold pages fetched in parallel via batched io_uring O_DIRECT reads.
//   - Prefix-matched 128-256-token GDP+KV checkpoint index (rolling 64-bit hash)
//     persisted via O_DIRECT so repeat coding-agent turns skip prefill.

#ifndef NC16_RUNTIME_SSD_KV_PAGER_H_
#define NC16_RUNTIME_SSD_KV_PAGER_H_

#include <stddef.h>
#include <stdint.h>

#include <deque>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "dsa_exact_prune.h"
#include "nc16_format.h"

struct io_uring;

namespace nc16 {

struct SsdKvPagerConfig {
  uint32_t n_dsa_layers = 8;
  uint32_t bytes_per_tok_per_layer = 512;  // 512 B * 8 layers = 4096 B/tok
  uint32_t tokens_per_page = 64;           // 32 -> 16 KiB/page, 64 -> 32 KiB/page
  uint64_t hot_ram_cap_bytes = 128ULL * 1024 * 1024;  // 128 MiB hot window
  uint64_t ssd_ring_capacity_bytes = 4ULL * 1024 * 1024 * 1024;  // 4 GiB (1M ctx)
  uint32_t queue_depth = 64;
  bool use_o_direct = true;

  // Prefix checkpoint settings (128-256 token stride)
  uint32_t checkpoint_stride_tokens = 128;
  uint64_t gdp_state_bytes = 15ULL * 1024 * 1024;  // ~15 MiB GDP state

  // 0-FN Canopy DSA Lightning Indexer pruning bounds (stored per closed 64-tok page)
  bool idx_quantize_centroid_bf16 = true;
  bool idx_quantize_centroid_fp8 = false;
  bool idx_use_aabb = true;
  uint32_t idx_hot_window_tokens = 2048;
  uint32_t idx_seed_pages = 64;
};

struct KvPageKey {
  uint32_t layer_id = 0;
  uint32_t page_index = 0;  // token_pos / tokens_per_page

  bool operator==(const KvPageKey& o) const {
    return layer_id == o.layer_id && page_index == o.page_index;
  }
};

struct KvPageKeyHash {
  size_t operator()(const KvPageKey& k) const {
    return (static_cast<size_t>(k.layer_id) << 32) ^ k.page_index;
  }
};

struct KvPageMeta {
  uint64_t ssd_offset = UINT64_MAX;  // 4K-aligned offset in KV ring file
  int32_t hot_slot = -1;             // Index in hot RAM ring, or -1 if cold-only
  uint32_t valid_tokens = 0;         // 0..tokens_per_page
  bool dirty = false;
  bool on_ssd = false;
  // Exact Canopy (mu_B, r_B) bounds populated whenever a 64-token page closes
  // (or is finalized before a pruned top-k query).
  bool has_canopy = false;
  bool canopy_dirty = false;
  DsaPageCanopyMeta canopy{};
};

struct PrefixCheckpointEntry {
  uint64_t prefix_hash = 0;
  uint32_t token_count = 0;          // Multiple of checkpoint_stride_tokens
  uint64_t ssd_offset = 0;           // 4K-aligned offset in checkpoint file
  uint64_t gdp_bytes = 0;
  uint64_t kv_meta_bytes = 0;
  uint64_t total_disk_bytes = 0;     // 4K-aligned
};

struct SsdKvPagerStats {
  uint64_t hot_hits = 0;
  uint64_t cold_fetches = 0;
  uint64_t pages_flushed = 0;
  uint64_t bytes_flushed = 0;
  uint64_t bytes_fetched = 0;
  uint64_t hot_resident_bytes = 0;
  uint64_t checkpoints_saved = 0;
  uint64_t checkpoints_restored = 0;
  uint64_t pages_canopy_closed = 0;
  uint64_t unaligned_gather_bounces = 0;
};

// Rolling 64-bit prefix hash (splitmix64-based) for 128-256 tok checkpoints.
uint64_t ComputePrefixHash(const int32_t* token_ids, size_t count,
                           uint64_t seed = 0x9E3779B97F4A7C15ULL);

class SsdKvPager {
 public:
  SsdKvPager();
  ~SsdKvPager();
  SsdKvPager(const SsdKvPager&) = delete;
  SsdKvPager& operator=(const SsdKvPager&) = delete;

  // Opens backing KV ring file + optional prefix checkpoint file with O_DIRECT
  // and initializes event-driven io_uring (zero busy-spin).
  int Open(const std::string& kv_ring_path,
           const std::string& checkpoint_path,
           const SsdKvPagerConfig& config);
  void Close();
  bool IsOpen() const { return kv_fd_ >= 0 && ring_initialized_; }

  uint32_t PageBytes() const {
    return cfg_.bytes_per_tok_per_layer * cfg_.tokens_per_page;
  }
  uint32_t TokensPerPage() const { return cfg_.tokens_per_page; }

  // Append one token's FP8 KV slice (bytes_per_tok_per_layer bytes) for layer.
  // Automatically flushes oldest dirty hot pages sequentially via O_DIRECT when
  // the 128 MiB hot RAM cap is reached.
  int AppendTokenKv(uint32_t layer_id, uint32_t token_pos,
                    const uint8_t* kv_bytes);

  // Append one token's FP8 KV slice AND 128-dim DSA indexer key.
  // Automatically computes & stores exact quantized (mu_B, r_B) Canopy bounds
  // on KvPageMeta and the per-layer DsaExactPruner whenever a 64-tok page closes.
  int AppendTokenKvAndIdx(uint32_t layer_id, uint32_t token_pos,
                          const uint8_t* kv_bytes, const float* ik_128);

  // Read stored Canopy (mu_B, r_B) bounds for a closed/finalized page.
  bool GetPageCanopyMeta(uint32_t layer_id, uint32_t page_index,
                         DsaPageCanopyMeta* out_meta) const;

  // Number of indexer tokens recorded for layer_id.
  uint32_t IndexedTokens(uint32_t layer_id) const {
    return layer_id < layer_idx_tokens_.size() ? layer_idx_tokens_[layer_id] : 0;
  }

  // Exact 0-FN Canopy top-k token selection over [0..num_tokens-1] using the
  // per-page (mu_B, r_B) bounds stored in SsdKvPager.
  int SelectTopKTokens(uint32_t layer_id,
                       const float iq[kDsaIdxHeads * kDsaIdxDim],
                       const float iw[kDsaIdxHeads],
                       uint32_t num_tokens,
                       uint32_t topk,
                       DsaTopKResult* out_result);

  // Deduplicated, strictly 4096B-aligned batched O_DIRECT gather of arbitrary
  // selected token positions into out_kv_tokens[count * bytes_per_tok_per_layer].
  // Zero -EINVAL, zero unaligned bounce copies, zero redundant page reads.
  int GatherTopKTokens(uint32_t layer_id,
                       const uint32_t* token_indices,
                       uint32_t count,
                       uint8_t* out_kv_tokens);

  // Reset per-layer indexer keys and Canopy page bounds (e.g., on reset_state).
  void ResetIndexerState();

  // Flush all dirty hot pages to SSD sequentially via batched O_DIRECT io_uring.
  int FlushDirtyPages();

  // Fetch a batch of pages (hot RAM hit or cold O_DIRECT io_uring gather).
  // out_buffers[i] must point to a 4K-aligned buffer of size >= PageBytes().
  int GatherPages(const std::vector<KvPageKey>& keys,
                  const std::vector<uint8_t*>& out_buffers);

  // Save a prefix checkpoint at token_count (typically a multiple of 128 or 256)
  // containing compact GDP state + current KV page table metadata.
  int SavePrefixCheckpoint(const int32_t* token_ids, uint32_t token_count,
                           const uint8_t* gdp_state, uint64_t gdp_bytes);

  // Find longest matching saved prefix checkpoint for token_ids[0..count-1].
  // Returns true if found and populates out_entry.
  bool MatchLongestPrefix(const int32_t* token_ids, uint32_t count,
                          PrefixCheckpointEntry* out_entry) const;

  // Restore GDP state (and verify page table metadata) for a matched checkpoint.
  int RestorePrefixCheckpoint(const PrefixCheckpointEntry& entry,
                              uint8_t* out_gdp_state, uint64_t gdp_capacity);

  uint64_t HotRamBytes() const { return hot_pool_bytes_; }
  const SsdKvPagerStats& Stats() const { return stats_; }
  const SsdKvPagerConfig& Config() const { return cfg_; }

 private:
  int AllocateHotSlot(const KvPageKey& key);
  int FlushPageToSsd(const KvPageKey& key, KvPageMeta* meta);
  void FinalizePageCanopy(uint32_t layer_id, uint32_t page_index, uint32_t valid_tokens);
  int EnsureGatherScratch(uint64_t required_bytes);
  int SubmitWriteBlocking(int fd, uint64_t offset, const void* buf, uint64_t len);
  int SubmitReadBatchBlocking(int fd,
                              const std::vector<std::tuple<uint64_t, void*, uint64_t>>& ops);

  SsdKvPagerConfig cfg_;
  int kv_fd_ = -1;
  int ckpt_fd_ = -1;
  std::unique_ptr<io_uring> ring_;
  bool ring_initialized_ = false;

  // 4K-aligned hot RAM pool (strictly <= hot_ram_cap_bytes).
  uint8_t* hot_pool_ = nullptr;
  uint64_t hot_pool_bytes_ = 0;
  uint32_t max_hot_slots_ = 0;
  std::vector<uint32_t> free_hot_slots_;
  std::deque<KvPageKey> hot_fifo_;  // Oldest hot pages evicted/flushed first

  // Reusable 4K-aligned staging slab for batched O_DIRECT GatherTopKTokens (0 -EINVAL).
  uint8_t* gather_scratch_ = nullptr;
  uint64_t gather_scratch_bytes_ = 0;

  uint64_t next_ssd_offset_ = 0;
  uint64_t next_ckpt_offset_ = 0;

  std::unordered_map<KvPageKey, KvPageMeta, KvPageKeyHash> page_table_;
  std::unordered_map<uint64_t, PrefixCheckpointEntry> ckpt_index_;

  // Per-layer exact DSA Lightning Indexer key buffers + Canopy pruners.
  std::vector<std::vector<float>> layer_idx_keys_;
  std::vector<uint32_t> layer_idx_tokens_;
  std::vector<DsaExactPruner> layer_pruners_;

  SsdKvPagerStats stats_;
};

}  // namespace nc16

#endif  // NC16_RUNTIME_SSD_KV_PAGER_H_
