// Copyright 2026 NemoChonk-16G Contributors
// C++20 Exact Multi-Branch Block-Granularity Radix Prefix Checkpoint Cache
// with Lossless Bit-Exact FP32/BF16 GDP Compression, Transparent O_DIRECT
// io_uring SSD Spill, Cost-Aware Utility Eviction, Zero-Copy Fork, and
// Copy-On-Write 8-Layer DSA KV Page Refcounting.
//
// Stores exact content-hashed checkpoints of:
//   - 32 GDP recurrent + conv states (FP32-exact 30.1875 MiB = 31,653,888 B,
//     or BF16 15.09375 MiB = 15,826,944 B, or configurable payload size)
//   - 8-layer DSA SsdKvPager page handles (layer_id, page_index, ssd_offset,
//     valid_tokens, flags) with exact COW refcounting (zero KV leaks!)
//   - Optional unflushed DSA hot tail KV & FP8 indexer tail (strictly accounted
//     inside max_ram_bytes and spilled atomically to SSD - zero sidecar leaks!)
//
// Guarantees:
//   - 100% bit-exact prefix matching: chained 128-bit content hash PLUS exact
//     token-ID comparison at fine-grained block boundaries (64/128/256/512 tok).
//   - 100% bit-exact payload restore (0-ULP, memcmp == 0): hardware SSE4.2
//     Castagnoli CRC32C verification on every RAM & SSD spill restore.
//   - Strict hot RAM cap (e.g. <= 32-64 MiB or 128 MiB) with lossless
//     exponent-aligned AVX-512 byte-plane + ZSTD/LZ4 compression and
//     transparent O_DIRECT SSD spill (~2.5-4.0 ms restore at ~6 GB/s).
//   - Cost-aware eviction: utility = (prefill_ms_saved * reuse_freq) / bytes
//     (plus explicit pinning for high-reuse system/tool/repo prefixes).

#ifndef NC16_RUNTIME_RADIX_PREFIX_H_
#define NC16_RUNTIME_RADIX_PREFIX_H_

#include <stddef.h>
#include <stdint.h>

#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

struct io_uring;

namespace nc16 {

// Exact NemoChonk-Nano-95B-A7B 32-layer GDP recurrent + conv state bytes:
//   BF16: 32 * (24*128*64 + (4608 + 9216 + 3072)*3) * 2 = 15,826,944 B (15.09375 MiB)
//   FP32: 32 * (24*128*64 + (4608 + 9216 + 3072)*3) * 4 = 31,653,888 B (30.1875 MiB)
constexpr uint64_t kDefaultGdpStateBytes =
    32ULL * (24ULL * 128ULL * 64ULL + (4608ULL + 9216ULL + 3072ULL) * 3ULL) * 2ULL;
constexpr uint64_t kDefaultGdpFp32StateBytes = kDefaultGdpStateBytes * 2ULL;

constexpr uint64_t kDefaultRadixMaxRamBytes = 128ULL * 1024 * 1024;  // 128 MiB
constexpr uint64_t kDefaultRadixMaxSpillBytes = 512ULL * 1024 * 1024;  // 512 MiB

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

enum class RadixCompressionMode : uint8_t {
  kNone = 0,             // Raw uncompressed bytes (legacy default)
  kFp32PlaneZstdLz4 = 1, // AVX-512 exponent-aligned 4-plane split + ZSTD/LZ4 (0-ULP)
  kBf16PlaneZstdLz4 = 2, // AVX-512 exponent-aligned 2-plane split + ZSTD/LZ4 (0-ULP)
  kAuto = 3,             // Auto-select FP32/BF16 plane codec based on precision/size
};

enum class RadixEvictionPolicy : uint8_t {
  kCostAwareUtility = 0, // utility = (prefill_ms_saved * decayed_reuse) / bytes
  kLru = 1,              // Pure recency LRU
};

struct RadixPrefixConfig {
  uint32_t chunk_tokens = 512;  // Fine-grained block boundary (64, 128, 256, 512, 1024)
  uint64_t max_ram_bytes = kDefaultRadixMaxRamBytes;  // Strict hot RAM cap (e.g. 32-64 MiB)
  uint32_t max_slots = 0;       // 0 => bounded purely by max_ram_bytes
  bool verify_crc_on_restore = true;

  // Part 1 re-engineering knobs (opt-in / backward-compatible defaults):
  RadixCompressionMode compression_mode = RadixCompressionMode::kNone;
  RadixEvictionPolicy eviction_policy = RadixEvictionPolicy::kLru;
  std::string spill_path;       // Empty => RAM-only; non-empty => O_DIRECT SSD spill tier
  uint64_t max_spill_bytes = kDefaultRadixMaxSpillBytes;
  bool spill_use_o_direct = true;
  bool promote_on_spill_restore = false;  // If true, promotes SSD hit into hot RAM
  uint32_t codec_threads = 8;             // Parallel slice threads for GDP codec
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
  uint64_t gdp_bytes = 0;            // Raw (uncompressed) GDP bytes
  uint64_t stored_gdp_bytes = 0;     // Compressed or raw bytes in RAM/SSD
  uint32_t dsa_handle_count = 0;
  uint64_t dsa_hot_tail_bytes = 0;
  uint64_t indexer_tail_bytes = 0;
  uint32_t gdp_precision = 1;        // 1=FP32 exact, 2=BF16 native
  bool on_ssd_spill = false;
};

// Immutable shared GDP payload blob enabling O(1) zero-copy forks and views.
struct RadixPayloadBlob {
  std::vector<uint8_t> data;       // Raw or compressed bytes
  uint64_t raw_gdp_bytes = 0;
  uint32_t raw_crc32c = 0;
  uint8_t codec = 0;               // 0=raw, 1=fp32_plane, 2=bf16_plane
  uint32_t gdp_precision = 1;
};

// Zero-copy fork/view handle holding an immutable reference to a checkpoint's
// GDP payload and incremented refcounts on its 8-layer DSA KV page handles.
struct RadixBranchFork {
  uint64_t source_node_id = 0;
  uint32_t prefix_tokens = 0;
  uint32_t gdp_precision = 1;
  uint64_t raw_gdp_bytes = 0;
  bool from_ssd_spill = false;
  std::shared_ptr<const RadixPayloadBlob> gdp_blob;  // Non-null when hot/loaded
  std::vector<DsaPageHandle> dsa_handles;
  std::vector<uint8_t> dsa_hot_tail_kv;
  std::vector<uint8_t> indexer_tail;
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

  // Extended telemetry for tiered SSD spill, compression, forks, and COW KV refs
  uint64_t ram_hits = 0;
  uint64_t ssd_spill_hits = 0;
  uint64_t spills_to_ssd = 0;
  uint64_t ssd_restores = 0;
  uint64_t ssd_evictions = 0;
  uint64_t ssd_bytes_used = 0;
  uint64_t peak_ssd_bytes = 0;
  uint32_t spilled_checkpoints = 0;
  uint64_t raw_gdp_bytes_resident = 0;
  uint64_t stored_gdp_bytes_resident = 0;
  uint64_t edge_splits = 0;
  uint64_t zero_copy_forks = 0;
  uint64_t kv_cow_copies = 0;
  uint64_t kv_pages_freed = 0;
  double compress_ms_total = 0.0;
  double decompress_ms_total = 0.0;
  double spill_write_ms_total = 0.0;
  double spill_read_ms_total = 0.0;
};

// Deterministic chained 128-bit content hash over one token chunk.
Hash128 ComputeChunkHash128(Hash128 parent_hash, const int32_t* tokens,
                            uint32_t count);

// Hardware SSE4.2 Castagnoli CRC32C for bit-exact checkpoint verification.
uint32_t ComputeRadixCrc32(const void* data, size_t len, uint32_t seed = 0);

// Standalone lossless bit-exact FP32/BF16 GDP codec (0-ULP, memcmp == 0).
// Returns 0 on success; out_codec_used = 0 if raw was smaller/equal.
int CompressGdpStateExact(const uint8_t* raw_data, uint64_t raw_bytes,
                          RadixCompressionMode mode, uint32_t gdp_precision,
                          uint32_t n_threads, std::vector<uint8_t>* out_blob,
                          uint8_t* out_codec_used, double* out_ms = nullptr);

int DecompressGdpStateExact(const uint8_t* blob_data, size_t blob_bytes,
                            uint8_t codec_used, uint32_t n_threads,
                            uint8_t* out_raw, uint64_t out_capacity,
                            uint64_t* out_raw_bytes, double* out_ms = nullptr);

class RadixPrefixCache {
 public:
  using KvPageFreeCallback = std::function<void(const DsaPageHandle&)>;

  explicit RadixPrefixCache(const RadixPrefixConfig& config = RadixPrefixConfig{});
  ~RadixPrefixCache();
  RadixPrefixCache(const RadixPrefixCache&) = delete;
  RadixPrefixCache& operator=(const RadixPrefixCache&) = delete;

  void Clear();

  // Open or close the transparent O_DIRECT io_uring SSD spill backing file.
  int OpenSpillBacking(const std::string& path, uint64_t max_spill_bytes,
                       bool use_o_direct = true);
  void CloseSpillBacking();
  bool HasSpillBacking() const;

  void SetCompressionMode(RadixCompressionMode mode) { cfg_.compression_mode = mode; }
  void SetEvictionPolicy(RadixEvictionPolicy policy) { cfg_.eviction_policy = policy; }
  void SetKvPageFreeCallback(KvPageFreeCallback cb) { kv_free_cb_ = std::move(cb); }

  // Legacy insert (compatible with all existing callers and C ABI).
  int InsertCheckpoint(const int32_t* token_ids, uint32_t token_count,
                       const uint8_t* gdp_state, uint64_t gdp_bytes,
                       const DsaPageHandle* dsa_handles,
                       uint32_t dsa_handle_count, uint64_t* out_node_id = nullptr);

  // Extended insert storing exact precision tag, optional DSA hot tail KV &
  // indexer tail, and explicit prefill_ms_saved for cost-aware utility eviction.
  // All bytes are strictly accounted in max_ram_bytes and spilled atomically.
  int InsertCheckpointEx(const int32_t* token_ids, uint32_t token_count,
                         const uint8_t* gdp_state, uint64_t gdp_bytes,
                         uint32_t gdp_precision,
                         const DsaPageHandle* dsa_handles,
                         uint32_t dsa_handle_count,
                         const uint8_t* dsa_hot_tail_kv = nullptr,
                         uint64_t dsa_hot_tail_bytes = 0,
                         const uint8_t* indexer_tail = nullptr,
                         uint64_t indexer_tail_bytes = 0,
                         double prefill_ms_saved = 0.0,
                         uint64_t* out_node_id = nullptr);

  // Find the deepest bit-exact cached prefix checkpoint (RAM or SSD-spilled)
  // matching token_ids[0..count-1]. Verifies BOTH 128-bit hash AND memcmp.
  RadixMatchResult MatchLongestPrefix(const int32_t* token_ids, uint32_t count);

  // Legacy restore (compatible with all existing callers and C ABI).
  int RestoreCheckpoint(uint64_t node_id, uint8_t* out_gdp_state,
                        uint64_t gdp_capacity, DsaPageHandle* out_dsa_handles,
                        uint32_t max_dsa_handles,
                        uint64_t* out_gdp_bytes = nullptr,
                        uint32_t* out_dsa_count = nullptr);

  // Extended restore directly into caller pre-allocated buffers (zero extra
  // 30 MiB temp copy), supporting transparent O_DIRECT SSD spill restore and
  // lossless bit-exact decompression with hardware CRC32C verification.
  int RestoreCheckpointEx(uint64_t node_id, uint8_t* out_gdp_state,
                          uint64_t gdp_capacity, DsaPageHandle* out_dsa_handles,
                          uint32_t max_dsa_handles, uint8_t* out_dsa_hot_tail,
                          uint64_t hot_tail_cap, uint8_t* out_indexer_tail,
                          uint64_t idx_tail_cap, uint32_t* out_precision,
                          uint64_t* out_gdp_bytes, uint32_t* out_dsa_count,
                          uint64_t* out_hot_tail_bytes,
                          uint64_t* out_idx_tail_bytes,
                          double* out_restore_sec = nullptr,
                          bool* out_from_ssd = nullptr);

  // Zero-copy instant fork from an existing checkpoint (O(handles), 0 GDP
  // bytes copied when hot in RAM; increments 8L DSA KV page refcounts!).
  // Caller MUST call ReleaseBranchFork() when the forked branch finishes.
  int ForkCheckpoint(uint64_t node_id, RadixBranchFork* out_fork);
  void ReleaseBranchFork(RadixBranchFork* fork);

  // Copy-on-write check & mutation helper for a forked branch's DSA KV handle.
  // Returns 1 if COW was required (old refcount decremented, new_ssd_offset
  // registered with refcount 1, handle->ssd_offset updated); 0 if exclusive
  // owner (in-place mutation safe, zero copy); <0 on error.
  int CowMutateKvHandle(DsaPageHandle* handle_in_out, uint64_t new_ssd_offset);

  // Query exact 8L DSA KV page refcounts (zero-leak verification).
  uint32_t GetKvPageRefCount(uint32_t layer_id, uint64_t ssd_offset) const;
  uint64_t LiveKvPageCount() const { return kv_refs_.size(); }
  uint64_t TotalKvPageRefs() const { return total_kv_refs_; }

  // Pin / unpin a checkpoint against hot RAM eviction (e.g. system prompt).
  int PinCheckpoint(uint64_t node_id, bool pinned);

  // Permanently delete a checkpoint (RAM + SSD) and release its KV refs.
  int DeleteCheckpoint(uint64_t node_id);

  // Evict (or spill to SSD) hot checkpoints until resident_bytes <= target_bytes.
  uint32_t EvictToBudget(uint64_t target_bytes);

  uint64_t ResidentBytes() const { return stats_.resident_bytes; }
  uint32_t CachedCheckpoints() const { return stats_.cached_checkpoints; }
  uint32_t SpilledCheckpoints() const { return stats_.spilled_checkpoints; }
  uint64_t SsdBytesUsed() const { return stats_.ssd_bytes_used; }
  const RadixPrefixConfig& Config() const { return cfg_; }
  const RadixPrefixStats& Stats() const { return stats_; }

 private:
  struct SpillStore;

  struct Hash128Hasher {
    size_t operator()(const Hash128& h) const noexcept {
      return static_cast<size_t>(h.lo ^ (h.hi * 0x9E3779B97F4A7C15ULL));
    }
  };

  struct KvPageRefKey {
    uint32_t layer_id = 0;
    uint64_t ssd_offset = 0;
    bool operator==(const KvPageRefKey& o) const {
      return layer_id == o.layer_id && ssd_offset == o.ssd_offset;
    }
  };

  struct KvPageRefKeyHash {
    size_t operator()(const KvPageRefKey& k) const noexcept {
      return static_cast<size_t>(
          (static_cast<uint64_t>(k.layer_id) * 0x9E3779B97F4A7C15ULL) ^
          (k.ssd_offset * 0xBF58476D1CE4E5B9ULL));
    }
  };

  struct KvRefEntry {
    DsaPageHandle sample{};
    uint32_t refcount = 0;
  };

  struct RadixNode {
    uint64_t id = 0;
    RadixNode* parent = nullptr;
    uint32_t prefix_tokens = 0;  // Total depth in tokens (multiple of chunk_tokens)
    uint32_t num_blocks = 0;     // Number of chunk_tokens blocks on this edge
    Hash128 prefix_hash = {};    // Chained 128-bit content hash up to end of edge
    std::vector<int32_t> edge_tokens;    // Exact edge token IDs (num_blocks * chunk_tokens)
    std::vector<Hash128> block_hashes;   // Chained hash after each block on edge

    // Checkpoint residency state (RAM hot, SSD spilled, or empty internal node)
    bool has_ram_checkpoint = false;
    bool has_ssd_spill = false;
    bool pinned = false;
    bool kv_refs_held = false;

    std::shared_ptr<const RadixPayloadBlob> gdp_blob;
    std::vector<DsaPageHandle> dsa_handles;  // Held in metadata for fast match & COW refs
    std::vector<uint8_t> dsa_hot_tail_kv;
    std::vector<uint8_t> indexer_tail;

    // Metadata mirrored for both RAM & SSD-spilled nodes
    uint64_t raw_gdp_bytes = 0;
    uint64_t stored_gdp_bytes = 0;
    uint32_t gdp_precision = 1;
    uint8_t gdp_codec = 0;
    uint64_t hot_tail_bytes = 0;
    uint64_t idx_tail_bytes = 0;
    uint32_t payload_crc32 = 0;

    // SSD spill descriptor (when has_ssd_spill == true)
    uint64_t spill_offset = 0;
    uint64_t spill_disk_bytes = 0;

    // Cost-aware utility eviction tracking
    double prefill_ms_saved = 0.0;
    double reuse_score = 1.0;
    uint64_t last_access_clock = 0;

    // Exact RAM accounting
    uint64_t accounted_payload_bytes = 0;
    uint64_t accounted_node_bytes = 0;

    // Children keyed by child->block_hashes[0] (collision-safe bucket vector)
    std::unordered_map<Hash128, std::vector<std::unique_ptr<RadixNode>>,
                       Hash128Hasher>
        children;
  };

  uint64_t ComputeNodeOverheadBytes(const RadixNode* n) const;
  uint64_t ComputeRamPayloadBytes(const RadixNode* n) const;
  uint32_t ComputeFullPayloadCrc(const uint8_t* raw_gdp, uint64_t raw_gdp_bytes,
                                 const DsaPageHandle* handles,
                                 uint32_t handle_count,
                                 const uint8_t* hot_tail, uint64_t hot_bytes,
                                 const uint8_t* idx_tail,
                                 uint64_t idx_bytes) const;

  void IncKvRefs(const std::vector<DsaPageHandle>& handles);
  void DecKvRefs(const std::vector<DsaPageHandle>& handles);
  void TouchNode(RadixNode* node, bool is_reuse_hit);
  double ComputeNodeUtility(const RadixNode* node, uint32_t pool_size) const;

  RadixNode* PickHotVictim(const RadixNode* exclude) const;
  RadixNode* PickSpillVictim(const RadixNode* exclude) const;
  int SpillNodeToSsd(RadixNode* node);
  void ReleaseRamPayload(RadixNode* node);
  void ReleaseSsdSpill(RadixNode* node);
  void PermanentEvictNode(RadixNode* node);
  bool EvictOrSpillOneHot(const RadixNode* exclude);
  bool EvictOneSpilled(const RadixNode* exclude);
  void PruneEmptyAncestors(RadixNode* node,
                           const RadixNode* protected_ancestor = nullptr);
  RadixNode* SplitEdge(RadixNode* child, uint32_t keep_blocks);

  RadixPrefixConfig cfg_;
  std::unique_ptr<RadixNode> root_;
  std::unordered_map<uint64_t, RadixNode*> id_index_;
  std::vector<RadixNode*> hot_nodes_;
  std::vector<RadixNode*> spilled_nodes_;
  std::unordered_map<KvPageRefKey, KvRefEntry, KvPageRefKeyHash> kv_refs_;
  uint64_t total_kv_refs_ = 0;
  KvPageFreeCallback kv_free_cb_;
  std::unique_ptr<SpillStore> spill_store_;
  uint64_t next_node_id_ = 1;
  uint64_t access_clock_ = 0;
  RadixPrefixStats stats_;
};

}  // namespace nc16

// ---------------------------------------------------------------------------
// C ABI exports for Python ctypes (engine/radix_prefix.py)
// ---------------------------------------------------------------------------
extern "C" {

void* nc16_radix_create(uint32_t chunk_tokens, uint64_t max_ram_bytes,
                        uint32_t max_slots, int verify_crc_on_restore);
void* nc16_radix_create_v2(uint32_t chunk_tokens, uint64_t max_ram_bytes,
                           uint32_t max_slots, int verify_crc_on_restore,
                           uint32_t compression_mode, uint32_t eviction_policy,
                           const char* spill_path, uint64_t max_spill_bytes,
                           int spill_use_o_direct, int promote_on_spill_restore);
void nc16_radix_destroy(void* handle);
void nc16_radix_clear(void* handle);

int nc16_radix_insert(void* handle, const int32_t* token_ids,
                      uint32_t token_count, const uint8_t* gdp_state,
                      uint64_t gdp_bytes, const void* dsa_handles,
                      uint32_t dsa_handle_count, uint64_t* out_node_id);

int nc16_radix_insert_ex(void* handle, const int32_t* token_ids,
                         uint32_t token_count, const uint8_t* gdp_state,
                         uint64_t gdp_bytes, uint32_t gdp_precision,
                         const void* dsa_handles, uint32_t dsa_handle_count,
                         const uint8_t* dsa_hot_tail_kv,
                         uint64_t dsa_hot_tail_bytes,
                         const uint8_t* indexer_tail,
                         uint64_t indexer_tail_bytes, double prefill_ms_saved,
                         uint64_t* out_node_id);

int nc16_radix_match(void* handle, const int32_t* token_ids, uint32_t count,
                     uint64_t* out_node_id, uint32_t* out_matched_tokens,
                     uint64_t* out_hash_lo, uint64_t* out_hash_hi,
                     uint64_t* out_gdp_bytes, uint32_t* out_dsa_handle_count);

int nc16_radix_restore(void* handle, uint64_t node_id, uint8_t* out_gdp_state,
                       uint64_t gdp_capacity, void* out_dsa_handles,
                       uint32_t max_dsa_handles, uint64_t* out_gdp_bytes,
                       uint32_t* out_dsa_count);

int nc16_radix_pin(void* handle, uint64_t node_id, int pinned);
int nc16_radix_delete(void* handle, uint64_t node_id);
uint32_t nc16_radix_get_kv_refcount(void* handle, uint32_t layer_id,
                                    uint64_t ssd_offset);
uint64_t nc16_radix_live_kv_pages(void* handle);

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

void nc16_radix_stats_ext(void* handle, uint64_t* out_ram_hits,
                          uint64_t* out_ssd_spill_hits,
                          uint64_t* out_spills_to_ssd,
                          uint64_t* out_ssd_restores,
                          uint64_t* out_ssd_evictions,
                          uint64_t* out_ssd_bytes_used,
                          uint32_t* out_spilled_checkpoints,
                          uint64_t* out_raw_gdp_resident,
                          uint64_t* out_stored_gdp_resident,
                          uint64_t* out_edge_splits,
                          uint64_t* out_zero_copy_forks,
                          uint64_t* out_kv_cow_copies,
                          uint64_t* out_kv_pages_freed,
                          double* out_compress_ms, double* out_decompress_ms,
                          double* out_spill_write_ms,
                          double* out_spill_read_ms);

}  // extern "C"

#endif  // NC16_RUNTIME_RADIX_PREFIX_H_
