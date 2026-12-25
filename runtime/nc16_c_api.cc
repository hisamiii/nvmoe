// Copyright 2026 NemoChonk-16G Contributors
// Unified C-ABI exports for C++ runtime components:
//   - UringWeightProvider (direct batched O_DIRECT slab reads)
//   - UnifiedExpertCache + OnlineGeometricRls (async background Cholesky RLS)
//   - SsdKvPager (SSD-paged FP8 DSA KV ring)
//   - PrefixCheckpointStore (15.1 MiB GDP prefix checkpoints)

#include <stdint.h>
#include <string.h>

#include <memory>
#include <string>
#include <vector>

#include "prefix_ckpt.h"
#include "rls_cache.h"
#include "ssd_kv_pager.h"
#include "uring_provider.h"

extern "C" {

// ---------------------------------------------------------------------------
// 1. UringWeightProvider direct & batched O_DIRECT reads
// ---------------------------------------------------------------------------
int nc16_uring_read_direct(void* handle, uint64_t file_offset, uint64_t length,
                           void* dst_aligned) {
  if (!handle || !dst_aligned || length == 0) return -1;
  auto* p = static_cast<nc16::UringWeightProvider*>(handle);
  nc16::SlabReadRequest req;
  req.file_offset = file_offset;
  req.length = length;
  req.dst = dst_aligned;
  req.user_tag = 1;
  std::vector<nc16::SlabReadRequest> batch = {req};
  return p->ReadBatchBlocking(batch);
}

int nc16_uring_read_batch_direct(void* handle, const uint64_t* file_offsets,
                                 const uint64_t* lengths,
                                 void* const* dst_ptrs, uint32_t count) {
  if (!handle) return -1;
  if (count == 0) return 0;
  auto* p = static_cast<nc16::UringWeightProvider*>(handle);

  // Use a reusable 4K-aligned host bounce pool for O_DIRECT io_uring so reads
  // targeting KFD/DRM-mapped unified GPU buffers never hit kernel -EFAULT on
  // VM_PFNMAP/VM_IO pages while preserving full batched O_DIRECT throughput.
  static thread_local nc16::AlignedSlabPool g_bounce;
  uint64_t max_len = 0;
  for (uint32_t i = 0; i < count; ++i) {
    if (lengths[i] > max_len) max_len = lengths[i];
  }
  const uint64_t slot_sz = nc16_align_up(max_len, kNc16Alignment);
  if (g_bounce.NumSlots() < count || g_bounce.SlotBytes() < slot_sz) {
    const uint32_t want_slots = count < 12 ? 12 : count;
    const uint64_t want_slot_sz =
        slot_sz < (3ULL * 1024 * 1024) ? (3ULL * 1024 * 1024) : slot_sz;
    if (!g_bounce.Allocate(want_slots, want_slot_sz)) {
      return -ENOMEM;
    }
  }

  std::vector<nc16::SlabReadRequest> batch;
  batch.reserve(count);
  for (uint32_t i = 0; i < count; ++i) {
    nc16::SlabReadRequest req;
    req.file_offset = file_offsets[i];
    req.length = lengths[i];
    req.dst = g_bounce.SlotPtr(i);
    req.user_tag = i + 1;
    batch.push_back(req);
  }
  int rc = p->ReadBatchBlocking(batch);
  if (rc != 0) return rc;
  for (uint32_t i = 0; i < count; ++i) {
    memcpy(dst_ptrs[i], g_bounce.SlotPtr(i), lengths[i]);
  }
  return 0;
}

// ---------------------------------------------------------------------------
// 2. UnifiedExpertCache
// ---------------------------------------------------------------------------
void* nc16_cache_create(uint64_t capacity_bytes, uint32_t n_layers,
                        uint32_t n_experts, const double* item_sizes,
                        const int32_t* item_exp, const int32_t* item_layer,
                        uint32_t n_items, int policy_ema_rls) {
  nc16::UnifiedCacheConfig cfg;
  cfg.policy = policy_ema_rls ? nc16::EvictionPolicy::kEmaRlsHazard
                              : nc16::EvictionPolicy::kUS3Fifo;
  cfg.capacity_bytes = capacity_bytes;
  cfg.n_layers = n_layers;
  cfg.n_experts = n_experts;
  cfg.n_items = n_items;

  std::vector<double> sz(item_sizes, item_sizes + n_items);
  std::vector<int32_t> ex(item_exp, item_exp + n_items);
  std::vector<int32_t> ly(item_layer, item_layer + n_items);
  return new nc16::UnifiedExpertCache(cfg, sz, ex, ly);
}

void* nc16_cache_create_v5(uint64_t capacity_bytes, uint32_t n_layers,
                           uint32_t n_experts, const double* item_sizes,
                           const int32_t* item_exp, const int32_t* item_layer,
                           uint32_t n_items, int64_t burst_guard_reqs) {
  nc16::UnifiedCacheConfig cfg =
      nc16::UnifiedCacheConfig::V5DualEmaRls(capacity_bytes, burst_guard_reqs);
  cfg.n_layers = n_layers;
  cfg.n_experts = n_experts;
  cfg.n_items = n_items;

  std::vector<double> sz(item_sizes, item_sizes + n_items);
  std::vector<int32_t> ex(item_exp, item_exp + n_items);
  std::vector<int32_t> ly(item_layer, item_layer + n_items);
  return new nc16::UnifiedExpertCache(cfg, sz, ex, ly);
}

void nc16_cache_destroy(void* handle) {
  delete static_cast<nc16::UnifiedExpertCache*>(handle);
}

void nc16_cache_begin_token(void* handle, int32_t tok,
                            const float* pred_scores) {
  if (!handle) return;
  static_cast<nc16::UnifiedExpertCache*>(handle)->BeginToken(tok, pred_scores);
}

void nc16_cache_update_layer_preds(void* handle, int32_t layer,
                                   const float* pred_scores) {
  if (!handle) return;
  static_cast<nc16::UnifiedExpertCache*>(handle)->UpdateLayerPreds(layer,
                                                                   pred_scores);
}

int nc16_cache_access(void* handle, int32_t item_id, int32_t* out_evicted,
                      uint32_t max_evicted, uint32_t* out_evicted_count) {
  if (!handle) return -1;
  auto* c = static_cast<nc16::UnifiedExpertCache*>(handle);
  std::vector<int32_t> ev;
  nc16::CacheAccessResult res = c->Access(item_id, &ev);
  if (out_evicted_count) {
    *out_evicted_count = static_cast<uint32_t>(ev.size());
  }
  if (out_evicted && max_evicted > 0) {
    const uint32_t n =
        static_cast<uint32_t>(ev.size() < max_evicted ? ev.size() : max_evicted);
    for (uint32_t i = 0; i < n; ++i) out_evicted[i] = ev[i];
  }
  return res.hit ? 1 : 0;
}

int nc16_cache_is_resident(void* handle, int32_t item_id) {
  if (!handle) return 0;
  return static_cast<nc16::UnifiedExpertCache*>(handle)->IsResident(item_id)
             ? 1
             : 0;
}

void nc16_cache_stats(void* handle, uint64_t* out_hits, uint64_t* out_misses,
                      uint64_t* out_miss_bytes, uint64_t* out_evictions,
                      uint64_t* out_resident_bytes,
                      uint32_t* out_resident_items) {
  if (!handle) return;
  const auto& s = static_cast<nc16::UnifiedExpertCache*>(handle)->Stats();
  if (out_hits) *out_hits = s.hits;
  if (out_misses) *out_misses = s.misses;
  if (out_miss_bytes) *out_miss_bytes = s.miss_bytes;
  if (out_evictions) *out_evictions = s.evictions;
  if (out_resident_bytes) *out_resident_bytes = s.resident_bytes;
  if (out_resident_items) *out_resident_items = s.resident_items;
}

// ---------------------------------------------------------------------------
// 3. OnlineGeometricRls (36.81 MiB compact fp16 + async background Cholesky)
// ---------------------------------------------------------------------------
void* nc16_rls_create(uint32_t n_layers, uint32_t n_experts,
                      uint32_t latent_dim, int async_bg) {
  nc16::RlsPredictorConfig cfg;
  cfg.n_layers = n_layers;
  cfg.n_experts = n_experts;
  cfg.latent_dim = latent_dim;
  cfg.async_background_solve = (async_bg != 0);
  cfg.compact_fp16_state = true;
  cfg.predict_threads = 4;
  cfg.bg_solve_threads = 2;
  return new nc16::OnlineGeometricRls(cfg);
}

void* nc16_rls_create_v5(uint32_t n_layers, uint32_t n_experts,
                         uint32_t latent_dim, int async_bg) {
  nc16::RlsPredictorConfig cfg = nc16::RlsPredictorConfig::V5Default();
  cfg.n_layers = n_layers;
  cfg.n_experts = n_experts;
  cfg.latent_dim = latent_dim;
  cfg.async_background_solve = (async_bg != 0);
  cfg.compact_fp16_state = true;
  cfg.predict_threads = 4;
  cfg.bg_solve_threads = 2;
  return new nc16::OnlineGeometricRls(cfg);
}

void nc16_rls_destroy(void* handle) {
  delete static_cast<nc16::OnlineGeometricRls*>(handle);
}

uint64_t nc16_rls_ram_bytes(void* handle) {
  if (!handle) return 0;
  return static_cast<nc16::OnlineGeometricRls*>(handle)->PersistentStateBytes();
}

uint64_t nc16_rls_working_set_bytes(void* handle) {
  if (!handle) return 0;
  return static_cast<nc16::OnlineGeometricRls*>(handle)->TotalWorkingSetBytes();
}

void nc16_rls_predict_layer(void* handle, uint32_t layer, const float* h_t,
                            float* out_scores) {
  if (!handle || !h_t || !out_scores) return;
  static_cast<nc16::OnlineGeometricRls*>(handle)->PredictLayer(layer, h_t,
                                                               out_scores);
}

void nc16_rls_observe_layer(void* handle, uint32_t layer, const float* h_t,
                            const int32_t* active_experts, uint32_t topk) {
  if (!handle || !h_t || !active_experts) return;
  static_cast<nc16::OnlineGeometricRls*>(handle)->ObserveLayer(
      layer, h_t, active_experts, topk);
}

void nc16_rls_observe_token(void* handle, const float* h_all,
                            const int32_t* active_experts_all, uint32_t topk) {
  if (!handle || !h_all || !active_experts_all) return;
  static_cast<nc16::OnlineGeometricRls*>(handle)->ObserveToken(
      h_all, active_experts_all, topk);
}

void nc16_rls_end_token(void* handle) {
  if (!handle) return;
  static_cast<nc16::OnlineGeometricRls*>(handle)->EndToken();
}

void nc16_rls_flush(void* handle) {
  if (!handle) return;
  static_cast<nc16::OnlineGeometricRls*>(handle)->FlushUpdates();
}

uint64_t nc16_rls_solve_count(void* handle) {
  if (!handle) return 0;
  return static_cast<nc16::OnlineGeometricRls*>(handle)->TotalSolveCount();
}

void nc16_rls_wait_bg(void* handle) {
  if (!handle) return;
  static_cast<nc16::OnlineGeometricRls*>(handle)->WaitForBackgroundSolve();
}

// ---------------------------------------------------------------------------
// 4. SsdKvPager (SSD-paged FP8 DSA KV ring)
// ---------------------------------------------------------------------------
void* nc16_kv_open(const char* kv_path, const char* ckpt_path,
                   uint32_t n_dsa_layers, uint32_t bytes_per_tok_per_layer,
                   uint32_t tokens_per_page, uint64_t hot_ram_cap_bytes,
                   uint64_t ssd_ring_cap_bytes, int use_o_direct) {
  if (!kv_path) return nullptr;
  auto* pager = new nc16::SsdKvPager();
  nc16::SsdKvPagerConfig cfg;
  cfg.n_dsa_layers = n_dsa_layers;
  cfg.bytes_per_tok_per_layer = bytes_per_tok_per_layer;
  cfg.tokens_per_page = tokens_per_page;
  cfg.hot_ram_cap_bytes = hot_ram_cap_bytes;
  cfg.ssd_ring_capacity_bytes = ssd_ring_cap_bytes;
  cfg.use_o_direct = (use_o_direct != 0);
  int rc = pager->Open(kv_path, ckpt_path ? std::string(ckpt_path) : "", cfg);
  if (rc != 0) {
    delete pager;
    return nullptr;
  }
  return pager;
}

void nc16_kv_close(void* handle) {
  if (!handle) return;
  auto* p = static_cast<nc16::SsdKvPager*>(handle);
  p->Close();
  delete p;
}

int nc16_kv_append(void* handle, uint32_t layer_id, uint32_t token_pos,
                   const uint8_t* kv_bytes) {
  if (!handle || !kv_bytes) return -1;
  return static_cast<nc16::SsdKvPager*>(handle)->AppendTokenKv(
      layer_id, token_pos, kv_bytes);
}

int nc16_kv_flush(void* handle) {
  if (!handle) return -1;
  return static_cast<nc16::SsdKvPager*>(handle)->FlushDirtyPages();
}

int nc16_kv_gather(void* handle, const uint32_t* layer_ids,
                   const uint32_t* page_indices, uint8_t* const* out_ptrs,
                   uint32_t count) {
  if (!handle) return -1;
  if (count == 0) return 0;
  std::vector<nc16::KvPageKey> keys;
  std::vector<uint8_t*> ptrs;
  keys.reserve(count);
  ptrs.reserve(count);
  for (uint32_t i = 0; i < count; ++i) {
    keys.push_back({layer_ids[i], page_indices[i]});
    ptrs.push_back(out_ptrs[i]);
  }
  return static_cast<nc16::SsdKvPager*>(handle)->GatherPages(keys, ptrs);
}

void nc16_kv_stats(void* handle, uint64_t* out_hot_hits,
                   uint64_t* out_cold_fetches, uint64_t* out_pages_flushed,
                   uint64_t* out_hot_resident_bytes) {
  if (!handle) return;
  const auto& s = static_cast<nc16::SsdKvPager*>(handle)->Stats();
  if (out_hot_hits) *out_hot_hits = s.hot_hits;
  if (out_cold_fetches) *out_cold_fetches = s.cold_fetches;
  if (out_pages_flushed) *out_pages_flushed = s.pages_flushed;
  if (out_hot_resident_bytes) *out_hot_resident_bytes = s.hot_resident_bytes;
}

// ---------------------------------------------------------------------------
// 5. PrefixCheckpointStore (15.1 MiB GDP prefix checkpoints)
// ---------------------------------------------------------------------------
void* nc16_ckpt_open(const char* path, uint32_t stride_tokens,
                     int use_o_direct, int truncate) {
  if (!path) return nullptr;
  auto* store = new nc16::PrefixCheckpointStore();
  nc16::PrefixCkptConfig cfg;
  cfg.stride_tokens = stride_tokens;
  cfg.use_o_direct = (use_o_direct != 0);
  cfg.truncate_on_open = (truncate != 0);
  int rc = store->Open(path, cfg);
  if (rc != 0) {
    delete store;
    return nullptr;
  }
  return store;
}

void nc16_ckpt_close(void* handle) {
  if (!handle) return;
  auto* s = static_cast<nc16::PrefixCheckpointStore*>(handle);
  s->Close();
  delete s;
}

int nc16_ckpt_save(void* handle, const int32_t* token_ids, uint32_t token_count,
                   const uint8_t* gdp_state, uint64_t gdp_bytes,
                   const uint8_t* idx_tail, uint64_t idx_bytes) {
  if (!handle || !token_ids || !gdp_state) return -1;
  std::vector<nc16::DsaPageTableEntry> empty_pages;
  return static_cast<nc16::PrefixCheckpointStore*>(handle)->SaveCheckpoint(
      token_ids, token_count, gdp_state, gdp_bytes, empty_pages, idx_tail,
      idx_bytes);
}

int nc16_ckpt_match(void* handle, const int32_t* token_ids, uint32_t count,
                    uint32_t* out_token_count, uint64_t* out_gdp_bytes,
                    uint64_t* out_idx_bytes, uint64_t* out_prefix_hash) {
  if (!handle || !token_ids) return 0;
  nc16::PrefixCkptMeta meta;
  if (!static_cast<nc16::PrefixCheckpointStore*>(handle)->MatchLongestPrefix(
          token_ids, count, &meta)) {
    return 0;
  }
  if (out_token_count) *out_token_count = meta.token_count;
  if (out_gdp_bytes) *out_gdp_bytes = meta.gdp_bytes;
  if (out_idx_bytes) *out_idx_bytes = meta.indexer_tail_bytes;
  if (out_prefix_hash) *out_prefix_hash = meta.prefix_hash;
  return 1;
}

int nc16_ckpt_restore(void* handle, const int32_t* token_ids, uint32_t count,
                      uint8_t* out_gdp_state, uint64_t gdp_cap,
                      uint8_t* out_idx_tail, uint64_t idx_cap) {
  if (!handle || !token_ids || !out_gdp_state) return -1;
  auto* s = static_cast<nc16::PrefixCheckpointStore*>(handle);
  nc16::PrefixCkptMeta meta;
  if (!s->MatchLongestPrefix(token_ids, count, &meta)) return -ENOENT;
  nc16::PrefixCkptPayload payload;
  int rc = s->RestoreCheckpoint(meta, &payload);
  if (rc != 0) return rc;
  if (payload.gdp_state.size() > gdp_cap) return -ENOSPC;
  if (!payload.gdp_state.empty()) {
    memcpy(out_gdp_state, payload.gdp_state.data(), payload.gdp_state.size());
  }
  if (out_idx_tail && !payload.indexer_tail.empty()) {
    if (payload.indexer_tail.size() > idx_cap) return -ENOSPC;
    memcpy(out_idx_tail, payload.indexer_tail.data(),
           payload.indexer_tail.size());
  }
  return 0;
}

void nc16_ckpt_stats(void* handle, uint64_t* out_num_ckpts,
                     uint64_t* out_saved, uint64_t* out_restored) {
  if (!handle) return;
  auto* s = static_cast<nc16::PrefixCheckpointStore*>(handle);
  if (out_num_ckpts) *out_num_ckpts = s->NumCheckpoints();
  if (out_saved) *out_saved = s->Stats().saved_count;
  if (out_restored) *out_restored = s->Stats().restored_count;
}

}  // extern "C"
