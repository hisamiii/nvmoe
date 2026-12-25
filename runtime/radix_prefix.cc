// Copyright 2026 NemoChonk-16G Contributors
// C++20 15.1 MiB Exact Radix Prefix Checkpoint Cache implementation.

#include "radix_prefix.h"

#include <errno.h>
#include <string.h>

#include <algorithm>
#include <cstring>
#if defined(__SSE4_2__)
#include <nmmintrin.h>
#endif

namespace nc16 {

namespace {

inline uint64_t Mix64A(uint64_t x) {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}

inline uint64_t Mix64B(uint64_t x) {
  x += 0xD1B54A32D192ED03ULL;
  x = (x ^ (x >> 33)) * 0xFF51AFD7ED558CCDULL;
  x = (x ^ (x >> 33)) * 0xC4CEB9FE1A85EC53ULL;
  return x ^ (x >> 33);
}

inline uint64_t RotL(uint64_t x, int r) { return (x << r) | (x >> (64 - r)); }

}  // namespace

Hash128 ComputeChunkHash128(Hash128 parent_hash, const int32_t* tokens,
                            uint32_t count) {
  uint64_t h0 = parent_hash.lo ^ 0x243F6A8885A308D3ULL;
  uint64_t h1 = parent_hash.hi ^ 0x13198A2E03707344ULL;
  h0 = Mix64A(h0 ^ static_cast<uint64_t>(count));
  h1 = Mix64B(h1 ^ (static_cast<uint64_t>(count) * 0x9E3779B97F4A7C15ULL));

  for (uint32_t i = 0; i < count; ++i) {
    const uint64_t v = static_cast<uint32_t>(tokens[i]);
    const uint64_t pos = static_cast<uint64_t>(i) + 1ULL;
    h0 = Mix64A(h0 ^ (v + pos * 0x9E3779B97F4A7C15ULL));
    h1 = Mix64B(RotL(h1, 19) ^ (v * 0xBF58476D1CE4E5B9ULL + pos));
    h0 ^= RotL(h1, 27);
    h1 ^= RotL(h0, 31);
  }
  return {h0, h1};
}

uint32_t ComputeRadixCrc32(const void* data, size_t len, uint32_t seed) {
  const auto* p = static_cast<const uint8_t*>(data);
  uint32_t crc = ~seed;
#if defined(__SSE4_2__)
  // Hardware Castagnoli CRC32C via 64-bit SSE4.2 instructions (> 25 GB/s on Zen 5).
  uint64_t crc64 = crc;
  size_t i = 0;
  for (; i + 8 <= len; i += 8) {
    uint64_t v = 0;
    std::memcpy(&v, p + i, sizeof(v));
    crc64 = _mm_crc32_u64(crc64, v);
  }
  crc = static_cast<uint32_t>(crc64);
  for (; i < len; ++i) {
    crc = _mm_crc32_u8(crc, p[i]);
  }
  return ~crc;
#else
  // Portable Castagnoli CRC32C fallback (matches hardware CRC32C bit-for-bit).
  static uint32_t table[256];
  static bool initialized = false;
  if (!initialized) {
    for (uint32_t i = 0; i < 256; ++i) {
      uint32_t c = i;
      for (int k = 0; k < 8; ++k) {
        c = (c & 1U) ? (0x82F63B78U ^ (c >> 1)) : (c >> 1);
      }
      table[i] = c;
    }
    initialized = true;
  }
  for (size_t i = 0; i < len; ++i) {
    crc = table[(crc ^ p[i]) & 0xFFU] ^ (crc >> 8);
  }
  return ~crc;
#endif
}

RadixPrefixCache::RadixPrefixCache(const RadixPrefixConfig& config)
    : cfg_(config) {
  if (cfg_.chunk_tokens == 0) cfg_.chunk_tokens = 512;
  Clear();
}

void RadixPrefixCache::Clear() {
  lru_list_.clear();
  id_index_.clear();
  root_ = std::make_unique<RadixNode>();
  root_->id = 0;
  root_->parent = nullptr;
  root_->prefix_tokens = 0;
  root_->prefix_hash = {0x6A09E667F3BCC908ULL, 0xBB67AE8584CAA73BULL};
  root_->accounted_node_bytes = sizeof(RadixNode);
  next_node_id_ = 1;

  stats_ = RadixPrefixStats{};
  stats_.total_nodes = 1;
  stats_.resident_bytes = root_->accounted_node_bytes;
  stats_.peak_resident_bytes = stats_.resident_bytes;
}

uint64_t RadixPrefixCache::ComputeNodeOverheadBytes(const RadixNode* n) const {
  return sizeof(RadixNode) + n->chunk_tokens.capacity() * sizeof(int32_t);
}

uint64_t RadixPrefixCache::ComputePayloadBytes(uint64_t gdp_bytes,
                                               uint32_t handle_count) const {
  return gdp_bytes + static_cast<uint64_t>(handle_count) * sizeof(DsaPageHandle);
}

uint32_t RadixPrefixCache::ComputePayloadCrc(const uint8_t* gdp,
                                             uint64_t gdp_bytes,
                                             const DsaPageHandle* handles,
                                             uint32_t handle_count) const {
  uint32_t crc = 0;
  if (gdp && gdp_bytes > 0) {
    crc = ComputeRadixCrc32(gdp, static_cast<size_t>(gdp_bytes), crc);
  }
  if (handles && handle_count > 0) {
    crc = ComputeRadixCrc32(
        handles, static_cast<size_t>(handle_count) * sizeof(DsaPageHandle), crc);
  }
  return crc;
}

void RadixPrefixCache::TouchLru(RadixNode* node) {
  if (!node || !node->has_checkpoint) return;
  if (node->in_lru) {
    lru_list_.erase(node->lru_it);
  }
  lru_list_.push_front(node);
  node->lru_it = lru_list_.begin();
  node->in_lru = true;
}

void RadixPrefixCache::EvictNodePayload(RadixNode* node) {
  if (!node || !node->has_checkpoint) return;
  if (node->in_lru) {
    lru_list_.erase(node->lru_it);
    node->in_lru = false;
  }
  if (stats_.resident_bytes >= node->accounted_payload_bytes) {
    stats_.resident_bytes -= node->accounted_payload_bytes;
  } else {
    stats_.resident_bytes = 0;
  }
  std::vector<uint8_t>().swap(node->gdp_state);
  std::vector<DsaPageHandle>().swap(node->dsa_handles);
  node->accounted_payload_bytes = 0;
  node->payload_crc32 = 0;
  node->has_checkpoint = false;
  if (stats_.cached_checkpoints > 0) stats_.cached_checkpoints--;
}

void RadixPrefixCache::PruneEmptyAncestors(RadixNode* node) {
  while (node && node != root_.get()) {
    if (node->has_checkpoint || !node->children.empty()) {
      break;
    }
    RadixNode* parent = node->parent;
    const uint64_t id = node->id;
    const Hash128 key = node->prefix_hash;
    const uint64_t node_bytes = node->accounted_node_bytes;

    id_index_.erase(id);
    if (stats_.resident_bytes >= node_bytes) {
      stats_.resident_bytes -= node_bytes;
    } else {
      stats_.resident_bytes = 0;
    }
    if (stats_.total_nodes > 0) stats_.total_nodes--;

    auto it = parent->children.find(key);
    if (it != parent->children.end()) {
      auto& vec = it->second;
      vec.erase(
          std::remove_if(vec.begin(), vec.end(),
                         [node](const std::unique_ptr<RadixNode>& ptr) {
                           return ptr.get() == node;
                         }),
          vec.end());
      if (vec.empty()) {
        parent->children.erase(it);
      }
    }
    node = parent;
  }
}

bool RadixPrefixCache::EvictOneLru() {
  if (lru_list_.empty()) return false;
  RadixNode* victim = lru_list_.back();
  EvictNodePayload(victim);
  stats_.evictions++;
  PruneEmptyAncestors(victim);
  return true;
}

uint32_t RadixPrefixCache::EvictToBudget(uint64_t target_bytes) {
  uint32_t count = 0;
  while (stats_.resident_bytes > target_bytes && !lru_list_.empty()) {
    if (!EvictOneLru()) break;
    count++;
  }
  return count;
}

int RadixPrefixCache::InsertCheckpoint(const int32_t* token_ids,
                                       uint32_t token_count,
                                       const uint8_t* gdp_state,
                                       uint64_t gdp_bytes,
                                       const DsaPageHandle* dsa_handles,
                                       uint32_t dsa_handle_count,
                                       uint64_t* out_node_id) {
  if (!token_ids || token_count == 0 ||
      (token_count % cfg_.chunk_tokens) != 0) {
    return -EINVAL;
  }
  if (gdp_bytes > 0 && !gdp_state) return -EINVAL;
  if (dsa_handle_count > 0 && !dsa_handles) return -EINVAL;

  const uint32_t n_chunks = token_count / cfg_.chunk_tokens;
  const uint64_t payload_bytes = ComputePayloadBytes(gdp_bytes, dsa_handle_count);
  const uint64_t max_new_node_overhead =
      static_cast<uint64_t>(n_chunks) *
      (sizeof(RadixNode) + static_cast<uint64_t>(cfg_.chunk_tokens) * sizeof(int32_t));

  // Verify single checkpoint can fit inside max_ram_bytes.
  if (payload_bytes + sizeof(RadixNode) * 2 +
          static_cast<uint64_t>(cfg_.chunk_tokens) * sizeof(int32_t) >
      cfg_.max_ram_bytes) {
    return -ENOSPC;
  }

  // First check whether the target prefix already exists so we don't evict it.
  RadixNode* cur = root_.get();
  for (uint32_t c = 0; c < n_chunks; ++c) {
    const int32_t* chunk_ptr = token_ids + static_cast<size_t>(c) * cfg_.chunk_tokens;
    const Hash128 h = ComputeChunkHash128(cur->prefix_hash, chunk_ptr, cfg_.chunk_tokens);
    RadixNode* next = nullptr;
    auto it = cur->children.find(h);
    if (it != cur->children.end()) {
      for (const auto& cand : it->second) {
        if (cand->chunk_tokens.size() == cfg_.chunk_tokens &&
            std::memcmp(cand->chunk_tokens.data(), chunk_ptr,
                        sizeof(int32_t) * cfg_.chunk_tokens) == 0) {
          next = cand.get();
          break;
        }
      }
    }
    if (!next) {
      cur = nullptr;
      break;
    }
    cur = next;
  }

  // If the node already has a checkpoint, touch it before eviction so we never
  // evict the node we are updating.
  uint64_t existing_payload_bytes = 0;
  bool was_cached = false;
  if (cur && cur->has_checkpoint) {
    TouchLru(cur);
    existing_payload_bytes = cur->accounted_payload_bytes;
    was_cached = true;
  }

  // Enforce strict RAM cap & optional slot cap BEFORE allocating new payload.
  const uint64_t projected_add =
      (payload_bytes > existing_payload_bytes
           ? (payload_bytes - existing_payload_bytes)
           : 0) +
      (cur ? 0 : max_new_node_overhead);

  while ((stats_.resident_bytes + projected_add > cfg_.max_ram_bytes) ||
         (cfg_.max_slots > 0 && !was_cached &&
          stats_.cached_checkpoints >= cfg_.max_slots)) {
    if (lru_list_.empty()) break;
    // Never evict `cur` itself if we are updating it.
    if (cur && lru_list_.back() == cur) {
      if (lru_list_.size() == 1) break;
      TouchLru(cur);
    }
    if (!EvictOneLru()) break;
  }

  if (stats_.resident_bytes + payload_bytes - existing_payload_bytes >
      cfg_.max_ram_bytes) {
    return -ENOSPC;
  }

  // Walk / materialize radix tree path chunk-by-chunk.
  cur = root_.get();
  for (uint32_t c = 0; c < n_chunks; ++c) {
    const int32_t* chunk_ptr = token_ids + static_cast<size_t>(c) * cfg_.chunk_tokens;
    const Hash128 h = ComputeChunkHash128(cur->prefix_hash, chunk_ptr, cfg_.chunk_tokens);
    RadixNode* next = nullptr;
    auto it = cur->children.find(h);
    if (it != cur->children.end()) {
      for (const auto& cand : it->second) {
        if (cand->chunk_tokens.size() == cfg_.chunk_tokens &&
            std::memcmp(cand->chunk_tokens.data(), chunk_ptr,
                        sizeof(int32_t) * cfg_.chunk_tokens) == 0) {
          next = cand.get();
          break;
        }
      }
    }
    if (!next) {
      auto node = std::make_unique<RadixNode>();
      node->id = next_node_id_++;
      node->parent = cur;
      node->prefix_tokens = (c + 1) * cfg_.chunk_tokens;
      node->prefix_hash = h;
      node->chunk_tokens.assign(chunk_ptr, chunk_ptr + cfg_.chunk_tokens);
      node->chunk_tokens.shrink_to_fit();
      node->accounted_node_bytes = ComputeNodeOverheadBytes(node.get());

      stats_.resident_bytes += node->accounted_node_bytes;
      stats_.total_nodes++;

      next = node.get();
      id_index_[next->id] = next;
      cur->children[h].push_back(std::move(node));
    }
    cur = next;
  }

  // Final strict RAM check after creating any missing skeleton nodes.
  const uint64_t cur_old_payload = cur->accounted_payload_bytes;
  while (stats_.resident_bytes - cur_old_payload + payload_bytes >
         cfg_.max_ram_bytes) {
    if (lru_list_.empty()) {
      PruneEmptyAncestors(cur);
      return -ENOSPC;
    }
    if (lru_list_.back() == cur) {
      if (lru_list_.size() == 1) {
        PruneEmptyAncestors(cur);
        return -ENOSPC;
      }
      TouchLru(cur);
    }
    if (!EvictOneLru()) {
      PruneEmptyAncestors(cur);
      return -ENOSPC;
    }
  }

  // Store exact GDP state + DSA page handles with exact capacity (shrink_to_fit).
  if (cur->has_checkpoint) {
    stats_.dedup_hits++;
    stats_.resident_bytes -= cur->accounted_payload_bytes;
  } else {
    stats_.cached_checkpoints++;
  }

  std::vector<uint8_t> new_gdp;
  if (gdp_bytes > 0) {
    new_gdp.resize(static_cast<size_t>(gdp_bytes));
    std::memcpy(new_gdp.data(), gdp_state, static_cast<size_t>(gdp_bytes));
  }
  cur->gdp_state.swap(new_gdp);

  std::vector<DsaPageHandle> new_handles;
  if (dsa_handle_count > 0) {
    new_handles.assign(dsa_handles, dsa_handles + dsa_handle_count);
    new_handles.shrink_to_fit();
  }
  cur->dsa_handles.swap(new_handles);

  cur->payload_crc32 =
      ComputePayloadCrc(cur->gdp_state.data(), cur->gdp_state.size(),
                        cur->dsa_handles.data(),
                        static_cast<uint32_t>(cur->dsa_handles.size()));
  cur->accounted_payload_bytes =
      cur->gdp_state.capacity() +
      cur->dsa_handles.capacity() * sizeof(DsaPageHandle);
  cur->has_checkpoint = true;

  stats_.resident_bytes += cur->accounted_payload_bytes;
  if (stats_.resident_bytes > stats_.peak_resident_bytes) {
    stats_.peak_resident_bytes = stats_.resident_bytes;
  }
  stats_.inserts++;

  TouchLru(cur);
  if (out_node_id) *out_node_id = cur->id;
  return 0;
}

RadixMatchResult RadixPrefixCache::MatchLongestPrefix(const int32_t* token_ids,
                                                      uint32_t count) {
  stats_.lookup_calls++;
  RadixMatchResult res;
  if (!token_ids || count < cfg_.chunk_tokens) {
    stats_.prefix_misses++;
    return res;
  }

  const uint32_t n_chunks = count / cfg_.chunk_tokens;
  RadixNode* cur = root_.get();
  RadixNode* deepest_cached = nullptr;
  std::vector<RadixNode*> cached_ancestors;

  for (uint32_t c = 0; c < n_chunks; ++c) {
    const int32_t* chunk_ptr =
        token_ids + static_cast<size_t>(c) * cfg_.chunk_tokens;
    const Hash128 h =
        ComputeChunkHash128(cur->prefix_hash, chunk_ptr, cfg_.chunk_tokens);

    auto it = cur->children.find(h);
    if (it == cur->children.end()) break;

    RadixNode* matched = nullptr;
    for (const auto& cand : it->second) {
      // 100% bit-exact chunk token-ID verification (zero collision risk!).
      if (cand->chunk_tokens.size() == cfg_.chunk_tokens &&
          std::memcmp(cand->chunk_tokens.data(), chunk_ptr,
                      sizeof(int32_t) * cfg_.chunk_tokens) == 0) {
        matched = cand.get();
        break;
      }
    }
    if (!matched) break;

    cur = matched;
    if (cur->has_checkpoint) {
      deepest_cached = cur;
      cached_ancestors.push_back(cur);
    }
  }

  if (!deepest_cached) {
    stats_.prefix_misses++;
    return res;
  }

  // Promote cached ancestors then deepest matched node to MRU so shared system
  // prompt roots stay hot while branch leaves evict first.
  for (RadixNode* anc : cached_ancestors) {
    TouchLru(anc);
  }

  res.found = true;
  res.node_id = deepest_cached->id;
  res.matched_tokens = deepest_cached->prefix_tokens;
  res.content_hash = deepest_cached->prefix_hash;
  res.gdp_bytes = deepest_cached->gdp_state.size();
  res.dsa_handle_count =
      static_cast<uint32_t>(deepest_cached->dsa_handles.size());

  stats_.prefix_hits++;
  stats_.tokens_skipped_total += res.matched_tokens;
  return res;
}

int RadixPrefixCache::RestoreCheckpoint(uint64_t node_id,
                                        uint8_t* out_gdp_state,
                                        uint64_t gdp_capacity,
                                        DsaPageHandle* out_dsa_handles,
                                        uint32_t max_dsa_handles,
                                        uint64_t* out_gdp_bytes,
                                        uint32_t* out_dsa_count) {
  auto it = id_index_.find(node_id);
  if (it == id_index_.end() || !it->second || !it->second->has_checkpoint) {
    return -ENOENT;
  }
  RadixNode* node = it->second;

  if (cfg_.verify_crc_on_restore) {
    const uint32_t crc = ComputePayloadCrc(
        node->gdp_state.data(), node->gdp_state.size(),
        node->dsa_handles.data(),
        static_cast<uint32_t>(node->dsa_handles.size()));
    if (crc != node->payload_crc32) {
      stats_.crc_errors++;
      return -EIO;
    }
  }

  if (out_gdp_bytes) *out_gdp_bytes = node->gdp_state.size();
  if (out_dsa_count) {
    *out_dsa_count = static_cast<uint32_t>(node->dsa_handles.size());
  }

  if (!node->gdp_state.empty()) {
    if (!out_gdp_state || gdp_capacity < node->gdp_state.size()) {
      return -ENOBUFS;
    }
    std::memcpy(out_gdp_state, node->gdp_state.data(), node->gdp_state.size());
  }

  if (!node->dsa_handles.empty()) {
    if (!out_dsa_handles || max_dsa_handles < node->dsa_handles.size()) {
      return -ENOBUFS;
    }
    std::memcpy(out_dsa_handles, node->dsa_handles.data(),
                node->dsa_handles.size() * sizeof(DsaPageHandle));
  }

  TouchLru(node);
  stats_.restores++;
  return 0;
}

}  // namespace nc16

// ---------------------------------------------------------------------------
// C ABI wrappers
// ---------------------------------------------------------------------------
extern "C" {

void* nc16_radix_create(uint32_t chunk_tokens, uint64_t max_ram_bytes,
                        uint32_t max_slots, int verify_crc_on_restore) {
  nc16::RadixPrefixConfig cfg;
  cfg.chunk_tokens = chunk_tokens;
  cfg.max_ram_bytes = max_ram_bytes;
  cfg.max_slots = max_slots;
  cfg.verify_crc_on_restore = (verify_crc_on_restore != 0);
  return new nc16::RadixPrefixCache(cfg);
}

void nc16_radix_destroy(void* handle) {
  delete static_cast<nc16::RadixPrefixCache*>(handle);
}

void nc16_radix_clear(void* handle) {
  if (!handle) return;
  static_cast<nc16::RadixPrefixCache*>(handle)->Clear();
}

int nc16_radix_insert(void* handle, const int32_t* token_ids,
                      uint32_t token_count, const uint8_t* gdp_state,
                      uint64_t gdp_bytes, const void* dsa_handles,
                      uint32_t dsa_handle_count, uint64_t* out_node_id) {
  if (!handle) return -EINVAL;
  return static_cast<nc16::RadixPrefixCache*>(handle)->InsertCheckpoint(
      token_ids, token_count, gdp_state, gdp_bytes,
      static_cast<const nc16::DsaPageHandle*>(dsa_handles), dsa_handle_count,
      out_node_id);
}

int nc16_radix_match(void* handle, const int32_t* token_ids, uint32_t count,
                     uint64_t* out_node_id, uint32_t* out_matched_tokens,
                     uint64_t* out_hash_lo, uint64_t* out_hash_hi,
                     uint64_t* out_gdp_bytes, uint32_t* out_dsa_handle_count) {
  if (!handle) return 0;
  nc16::RadixMatchResult r =
      static_cast<nc16::RadixPrefixCache*>(handle)->MatchLongestPrefix(
          token_ids, count);
  if (!r.found) return 0;
  if (out_node_id) *out_node_id = r.node_id;
  if (out_matched_tokens) *out_matched_tokens = r.matched_tokens;
  if (out_hash_lo) *out_hash_lo = r.content_hash.lo;
  if (out_hash_hi) *out_hash_hi = r.content_hash.hi;
  if (out_gdp_bytes) *out_gdp_bytes = r.gdp_bytes;
  if (out_dsa_handle_count) *out_dsa_handle_count = r.dsa_handle_count;
  return 1;
}

int nc16_radix_restore(void* handle, uint64_t node_id, uint8_t* out_gdp_state,
                       uint64_t gdp_capacity, void* out_dsa_handles,
                       uint32_t max_dsa_handles, uint64_t* out_gdp_bytes,
                       uint32_t* out_dsa_count) {
  if (!handle) return -EINVAL;
  return static_cast<nc16::RadixPrefixCache*>(handle)->RestoreCheckpoint(
      node_id, out_gdp_state, gdp_capacity,
      static_cast<nc16::DsaPageHandle*>(out_dsa_handles), max_dsa_handles,
      out_gdp_bytes, out_dsa_count);
}

uint32_t nc16_radix_evict_to_budget(void* handle, uint64_t target_bytes) {
  if (!handle) return 0;
  return static_cast<nc16::RadixPrefixCache*>(handle)->EvictToBudget(
      target_bytes);
}

void nc16_radix_stats(void* handle, uint64_t* out_inserts,
                      uint64_t* out_dedup_hits, uint64_t* out_lookup_calls,
                      uint64_t* out_prefix_hits, uint64_t* out_prefix_misses,
                      uint64_t* out_restores, uint64_t* out_evictions,
                      uint64_t* out_crc_errors, uint64_t* out_tokens_skipped,
                      uint64_t* out_resident_bytes,
                      uint64_t* out_peak_resident_bytes,
                      uint32_t* out_cached_checkpoints,
                      uint32_t* out_total_nodes) {
  if (!handle) return;
  const auto& s = static_cast<nc16::RadixPrefixCache*>(handle)->Stats();
  if (out_inserts) *out_inserts = s.inserts;
  if (out_dedup_hits) *out_dedup_hits = s.dedup_hits;
  if (out_lookup_calls) *out_lookup_calls = s.lookup_calls;
  if (out_prefix_hits) *out_prefix_hits = s.prefix_hits;
  if (out_prefix_misses) *out_prefix_misses = s.prefix_misses;
  if (out_restores) *out_restores = s.restores;
  if (out_evictions) *out_evictions = s.evictions;
  if (out_crc_errors) *out_crc_errors = s.crc_errors;
  if (out_tokens_skipped) *out_tokens_skipped = s.tokens_skipped_total;
  if (out_resident_bytes) *out_resident_bytes = s.resident_bytes;
  if (out_peak_resident_bytes) *out_peak_resident_bytes = s.peak_resident_bytes;
  if (out_cached_checkpoints) *out_cached_checkpoints = s.cached_checkpoints;
  if (out_total_nodes) *out_total_nodes = s.total_nodes;
}

}  // extern "C"
