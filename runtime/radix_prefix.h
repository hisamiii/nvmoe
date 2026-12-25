// Copyright 2026 NemoChonk-16G Contributors
// C++20 15.1 MiB Exact Radix Prefix Checkpoint Cache (Marconi / HiState style).
//
// Stores exact content-hashed checkpoints of:
//   - 32 GDP recurrent states (exact ModelConfig::gdp_ckpt_state_bytes =
//     15,826,944 B = 15.09375 MiB ~ 15.1 MiB, or configurable payload size)
//   - DSA SsdKvPager page handles (layer_id, page_index, ssd_offset,
//     valid_tokens, flags) at chunk boundaries (default 512 or 1024 tokens)
//
// Guarantees:
//   - 100% bit-exact prefix matching: chained 128-bit content hash PLUS exact
//     chunk token-ID comparison (zero hash-collision false hits).
//   - 100% bit-exact payload restore: IEEE 802.3 CRC32 verification on every
//     restore (0 drift vs full cold prefill).
//   - Strict LRU RAM cap (default <= 128 MiB, or configurable max_ram_bytes /
//     max_slots) with automatic leaf-skeleton pruning.

#ifndef NC16_RUNTIME_RADIX_PREFIX_H_
#define NC16_RUNTIME_RADIX_PREFIX_H_

#include <stddef.h>
#include <stdint.h>

#include <list>
#include <memory>
#include <unordered_map>
#include <vector>

namespace nc16 {

// Exact NemoChonk-Nano-95B-A7B 32-layer GDP recurrent + conv state bytes:
//   32 * (24*128*64 + (4608 + 9216 + 3072)*3) * 2 = 15,826,944 B = 15.09375 MiB
constexpr uint64_t kDefaultGdpStateBytes =
    32ULL * (24ULL * 128ULL * 64ULL + (4608ULL + 9216ULL + 3072ULL) * 3ULL) * 2ULL;

constexpr uint64_t kDefaultRadixMaxRamBytes = 128ULL * 1024 * 1024;  // 128 MiB

// Compatible with runtime/prefix_ckpt.h::DsaPageTableEntry & SsdKvPager.
struct DsaPageHandle {
  uint32_t layer_id = 0;
  uint32_t page_index = 0;
  uint64_t ssd_offset = 0;
  uint32_t valid_tokens = 0;
  uint32_t flags = 0;

  bool operator==(const DsaPageHandle& o) const {
    return layer_id == o.layer_id && page_index == o.page_index &&
           ssd_offset == o.ssd_offset && valid_tokens == o.valid_tokens &&
           flags == o.flags;
  }
};

struct RadixPrefixConfig {
  uint32_t chunk_tokens = 512;  // Chunk boundary (e.g. 128, 256, 512, 1024)
  uint64_t max_ram_bytes = kDefaultRadixMaxRamBytes;  // Strict <= 128 MiB cap
  uint32_t max_slots = 0;       // 0 => bounded purely by max_ram_bytes
  bool verify_crc_on_restore = true;
};

struct Hash128 {
  uint64_t lo = 0;
  uint64_t hi = 0;

  bool operator==(const Hash128& o) const { return lo == o.lo && hi == o.hi; }
  bool operator!=(const Hash128& o) const { return !(*this == o); }
};

struct RadixMatchResult {
  bool found = false;
  uint64_t node_id = 0;
  uint32_t matched_tokens = 0;
  Hash128 content_hash = {};
  uint64_t gdp_bytes = 0;
  uint32_t dsa_handle_count = 0;
};

struct RadixPrefixStats {
  uint64_t inserts = 0;
  uint64_t dedup_hits = 0;
  uint64_t lookup_calls = 0;
  uint64_t prefix_hits = 0;
  uint64_t prefix_misses = 0;
  uint64_t restores = 0;
  uint64_t evictions = 0;
  uint64_t crc_errors = 0;
  uint64_t tokens_skipped_total = 0;
  uint64_t resident_bytes = 0;
  uint64_t peak_resident_bytes = 0;
  uint32_t cached_checkpoints = 0;
  uint32_t total_nodes = 0;
};

// Deterministic chained 128-bit content hash over one token chunk.
Hash128 ComputeChunkHash128(Hash128 parent_hash, const int32_t* tokens,
                            uint32_t count);

// IEEE 802.3 CRC32 for bit-exact checkpoint verification.
uint32_t ComputeRadixCrc32(const void* data, size_t len, uint32_t seed = 0);

class RadixPrefixCache {
 public:
  explicit RadixPrefixCache(const RadixPrefixConfig& config = RadixPrefixConfig{});
  ~RadixPrefixCache() = default;
  RadixPrefixCache(const RadixPrefixCache&) = delete;
  RadixPrefixCache& operator=(const RadixPrefixCache&) = delete;

  void Clear();

  // Insert an exact checkpoint at a chunk boundary (token_count must be a
  // positive multiple of cfg_.chunk_tokens).
  // Returns 0 on success, -EINVAL on invalid args/unaligned token_count,
  // -ENOSPC if single checkpoint exceeds max_ram_bytes.
  int InsertCheckpoint(const int32_t* token_ids, uint32_t token_count,
                       const uint8_t* gdp_state, uint64_t gdp_bytes,
                       const DsaPageHandle* dsa_handles,
                       uint32_t dsa_handle_count, uint64_t* out_node_id = nullptr);

  // Find the deepest bit-exact cached prefix checkpoint matching token_ids[0..count-1].
  // Verifies BOTH chained 128-bit content hash AND exact token equality at every chunk.
  // Promotes matched node (and cached ancestors) to MRU.
  RadixMatchResult MatchLongestPrefix(const int32_t* token_ids, uint32_t count);

  // Restore exact GDP state bytes and DSA page handles for a matched node_id.
  // Verifies payload CRC32 integrity before returning 0.
  int RestoreCheckpoint(uint64_t node_id, uint8_t* out_gdp_state,
                        uint64_t gdp_capacity, DsaPageHandle* out_dsa_handles,
                        uint32_t max_dsa_handles,
                        uint64_t* out_gdp_bytes = nullptr,
                        uint32_t* out_dsa_count = nullptr);

  // Evict checkpoints until resident_bytes <= target_bytes.
  uint32_t EvictToBudget(uint64_t target_bytes);

  uint64_t ResidentBytes() const { return stats_.resident_bytes; }
  uint32_t CachedCheckpoints() const { return stats_.cached_checkpoints; }
  const RadixPrefixConfig& Config() const { return cfg_; }
  const RadixPrefixStats& Stats() const { return stats_; }

 private:
  struct Hash128Hasher {
    size_t operator()(const Hash128& h) const noexcept {
      return static_cast<size_t>(h.lo ^ (h.hi * 0x9E3779B97F4A7C15ULL));
    }
  };

  struct RadixNode {
    uint64_t id = 0;
    RadixNode* parent = nullptr;
    uint32_t prefix_tokens = 0;  // Depth in tokens (multiple of chunk_tokens)
    Hash128 prefix_hash = {};    // Chained 128-bit content hash up to this node
    std::vector<int32_t> chunk_tokens;  // Exact chunk token IDs for 0-collision check

    bool has_checkpoint = false;
    std::vector<uint8_t> gdp_state;
    std::vector<DsaPageHandle> dsa_handles;
    uint32_t payload_crc32 = 0;
    uint64_t accounted_payload_bytes = 0;
    uint64_t accounted_node_bytes = 0;

    std::list<RadixNode*>::iterator lru_it;
    bool in_lru = false;

    // Children keyed by child's chained 128-bit prefix_hash (collision-safe
    // vector bucket in the astronomically unlikely event of a 128-bit collision).
    std::unordered_map<Hash128, std::vector<std::unique_ptr<RadixNode>>,
                       Hash128Hasher>
        children;
  };

  uint64_t ComputeNodeOverheadBytes(const RadixNode* n) const;
  uint64_t ComputePayloadBytes(uint64_t gdp_bytes, uint32_t handle_count) const;
  uint32_t ComputePayloadCrc(const uint8_t* gdp, uint64_t gdp_bytes,
                             const DsaPageHandle* handles,
                             uint32_t handle_count) const;

  void TouchLru(RadixNode* node);
  void EvictNodePayload(RadixNode* node);
  void PruneEmptyAncestors(RadixNode* node);
  bool EvictOneLru();

  RadixPrefixConfig cfg_;
  std::unique_ptr<RadixNode> root_;
  std::unordered_map<uint64_t, RadixNode*> id_index_;
  std::list<RadixNode*> lru_list_;  // front = MRU, back = LRU
  uint64_t next_node_id_ = 1;
  RadixPrefixStats stats_;
};

}  // namespace nc16

// ---------------------------------------------------------------------------
// C ABI exports for Python ctypes (engine/radix_prefix.py)
// ---------------------------------------------------------------------------
extern "C" {

void* nc16_radix_create(uint32_t chunk_tokens, uint64_t max_ram_bytes,
                        uint32_t max_slots, int verify_crc_on_restore);
void nc16_radix_destroy(void* handle);
void nc16_radix_clear(void* handle);

int nc16_radix_insert(void* handle, const int32_t* token_ids,
                      uint32_t token_count, const uint8_t* gdp_state,
                      uint64_t gdp_bytes, const void* dsa_handles,
                      uint32_t dsa_handle_count, uint64_t* out_node_id);

int nc16_radix_match(void* handle, const int32_t* token_ids, uint32_t count,
                     uint64_t* out_node_id, uint32_t* out_matched_tokens,
                     uint64_t* out_hash_lo, uint64_t* out_hash_hi,
                     uint64_t* out_gdp_bytes, uint32_t* out_dsa_handle_count);

int nc16_radix_restore(void* handle, uint64_t node_id, uint8_t* out_gdp_state,
                       uint64_t gdp_capacity, void* out_dsa_handles,
                       uint32_t max_dsa_handles, uint64_t* out_gdp_bytes,
                       uint32_t* out_dsa_count);

uint32_t nc16_radix_evict_to_budget(void* handle, uint64_t target_bytes);

void nc16_radix_stats(void* handle, uint64_t* out_inserts,
                      uint64_t* out_dedup_hits, uint64_t* out_lookup_calls,
                      uint64_t* out_prefix_hits, uint64_t* out_prefix_misses,
                      uint64_t* out_restores, uint64_t* out_evictions,
                      uint64_t* out_crc_errors, uint64_t* out_tokens_skipped,
                      uint64_t* out_resident_bytes,
                      uint64_t* out_peak_resident_bytes,
                      uint32_t* out_cached_checkpoints,
                      uint32_t* out_total_nodes);

}  // extern "C"

#endif  // NC16_RUNTIME_RADIX_PREFIX_H_
