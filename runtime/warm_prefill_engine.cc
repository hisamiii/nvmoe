// Copyright 2026 NemoChonk-16G Contributors
// Unified Bit-Exact Warm-Prefill Orchestrator implementation.

#include "warm_prefill_engine.h"

#include <errno.h>
#include <fcntl.h>
#include <liburing.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <deque>
#include <numeric>

namespace nc16 {

namespace {

using Clock = std::chrono::steady_clock;

inline bool IsAligned4K(uint64_t v) { return (v & (kNc16Alignment - 1ULL)) == 0ULL; }
inline bool IsPtrAligned4K(const void* p) {
  return IsAligned4K(reinterpret_cast<uintptr_t>(p));
}

inline uint64_t PackSlotTag(uint32_t gen, uint32_t slot) {
  return (static_cast<uint64_t>(gen) << 32) | static_cast<uint64_t>(slot);
}

inline void UnpackSlotTag(uint64_t tag, uint32_t* gen, uint32_t* slot) {
  *gen = static_cast<uint32_t>(tag >> 32);
  *slot = static_cast<uint32_t>(tag & 0xFFFFFFFFULL);
}

// Deterministic synthetic expert kernel with FP contraction disabled for
// 0-ULP bit-identical parity verification across resident/cold/lookahead splits.
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
__attribute__((optimize("fp-contract=off")))
#endif
void WarmSyntheticExpertKernel(uint32_t layer_id, uint32_t expert_id,
                               const uint8_t* /*slab_ptr*/,
                               uint32_t /*slab_bytes*/, bool /*is_resident*/,
                               const float* x_bucket, uint32_t bucket_len,
                               uint32_t dim, float* y_bucket) {
  const uint32_t seed = (layer_id + 1U) * 2654435761U ^
                        (expert_id + 1U) * 2246822519U;
  const float alpha = 0.25f + static_cast<float>(seed & 0xFFU) * (1.0f / 512.0f);
  const float beta =
      -0.125f + static_cast<float>((seed >> 8) & 0xFFU) * (1.0f / 1024.0f);
  const uint32_t shift = (expert_id * 7U + layer_id * 3U) % (dim > 0 ? dim : 1U);

  for (uint32_t i = 0; i < bucket_len; ++i) {
    const float* x = x_bucket + static_cast<size_t>(i) * dim;
    float* y = y_bucket + static_cast<size_t>(i) * dim;
    for (uint32_t d = 0; d < dim; ++d) {
      const uint32_t d2 = (d + shift) % dim;
      const float h = alpha * x[d] + beta * x[d2];
      const float pos = h > 0.0f ? (h < 4.0f ? h : 4.0f) : 0.0f;
      const float r2 = pos * pos;
      y[d] = r2 + 0.0625f * x[d];
    }
  }
}

void CopyWarmStatsToC(const WarmPrefillStats& s, nc16_warm_prefill_stats_c_t* out) {
  if (!out) return;
  out->full_prompt_tokens = s.full_prompt_tokens;
  out->radix_matched_tokens = s.radix_matched_tokens;
  out->delta_tokens = s.delta_tokens;
  out->active_experts = s.active_experts;
  out->resident_experts = s.resident_experts;
  out->cold_experts = s.cold_experts;
  out->skipped_experts = s.skipped_experts;
  out->token_expert_touches = s.token_expert_touches;
  out->resident_token_touches = s.resident_token_touches;
  out->cold_bytes_read = s.cold_bytes_read;
  out->skipped_bytes = s.skipped_bytes;
  out->staging_ring_bytes = s.staging_ring_bytes;
  out->lookahead_submitted = s.lookahead_submitted;
  out->lookahead_hits = s.lookahead_hits;
  out->lookahead_misses = s.lookahead_misses;
  out->lookahead_hit_bytes = s.lookahead_hit_bytes;
  out->lookahead_wasted_bytes = s.lookahead_wasted_bytes;
  out->inter_layer_drains = s.inter_layer_drains;
  out->submit_and_wait_calls = s.submit_and_wait_calls;
  out->wait_cqe_calls = s.wait_cqe_calls;
  out->io_errors = s.io_errors;
  out->slab_magic_verified = s.slab_magic_verified;
  out->decode_cache_evictions_delta = s.decode_cache_evictions_delta;
  out->resident_first_ok = s.resident_first_ok;
  out->ascending_offset_ok = s.ascending_offset_ok;
  out->radix_restore_sec = s.radix_restore_sec;
  out->plan_sec = s.plan_sec;
  out->wall_sec = s.wall_sec;
  out->io_wait_sec = s.io_wait_sec;
  out->compute_sec = s.compute_sec;
  out->scatter_sec = s.scatter_sec;
  out->cold_gbps = s.cold_gbps;
  out->effective_gbps = s.effective_gbps;
}

}  // namespace

// ============================================================================
// 1. ExactRadixStateCache (#878 + #882 F08 fix)
// ============================================================================

ExactRadixStateCache::ExactRadixStateCache(const ExactRadixConfig& config)
    : cfg_(config),
      cache_(RadixPrefixConfig{config.chunk_tokens == 0 ? 128U : config.chunk_tokens,
                               config.max_ram_bytes == 0 ? kDefaultRadixMaxRamBytes
                                                         : config.max_ram_bytes,
                               config.max_slots, config.verify_crc_on_restore}),
      kv_ring_(std::make_unique<io_uring>()) {
  if (cfg_.chunk_tokens == 0) cfg_.chunk_tokens = 128;
  if (!cfg_.dsa_kv_backing_path.empty()) {
    OpenKvBacking(cfg_.dsa_kv_backing_path, cfg_.dsa_use_o_direct, true);
  }
}

ExactRadixStateCache::~ExactRadixStateCache() { CloseKvBacking(); }

void ExactRadixStateCache::Clear() {
  cache_.Clear();
  node_meta_.clear();
}

int ExactRadixStateCache::OpenKvBacking(const std::string& path,
                                        bool use_o_direct, bool truncate) {
  CloseKvBacking();
  if (path.empty()) return -EINVAL;

  const uint32_t pbytes = DsaPageBytes();
  if (pbytes == 0 || !IsAligned4K(pbytes)) return -EINVAL;

  int flags = O_RDWR | O_CREAT | O_CLOEXEC;
  if (truncate) flags |= O_TRUNC;
  if (use_o_direct) flags |= O_DIRECT;
  kv_fd_ = ::open(path.c_str(), flags, 0600);
  if (kv_fd_ < 0) return -errno;

  io_uring_params params;
  std::memset(&params, 0, sizeof(params));
  params.flags = IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_COOP_TASKRUN;
  int rc = io_uring_queue_init_params(32U, kv_ring_.get(), &params);
  if (rc < 0) {
    std::memset(&params, 0, sizeof(params));
    rc = io_uring_queue_init_params(32U, kv_ring_.get(), &params);
  }
  if (rc < 0) {
    ::close(kv_fd_);
    kv_fd_ = -1;
    return rc;
  }
  kv_ring_init_ = true;
  cfg_.dsa_use_o_direct = use_o_direct;
  kv_next_offset_ = 0;
  return 0;
}

void ExactRadixStateCache::CloseKvBacking() {
  if (kv_ring_init_) {
    io_uring_queue_exit(kv_ring_.get());
    kv_ring_init_ = false;
  }
  if (kv_fd_ >= 0) {
    ::close(kv_fd_);
    kv_fd_ = -1;
  }
  kv_next_offset_ = 0;
}

int ExactRadixStateCache::KvWriteAligned(uint64_t offset, const void* buf,
                                         uint64_t len) {
  if (!HasKvBacking()) return -EBADF;
  io_uring_sqe* sqe = io_uring_get_sqe(kv_ring_.get());
  if (!sqe) return -EAGAIN;
  io_uring_prep_write(sqe, kv_fd_, buf, static_cast<unsigned>(len), offset);
  int rc = io_uring_submit_and_wait(kv_ring_.get(), 1);
  if (rc < 0) return rc;
  io_uring_cqe* cqe = nullptr;
  rc = io_uring_peek_cqe(kv_ring_.get(), &cqe);
  if (rc < 0) rc = io_uring_wait_cqe(kv_ring_.get(), &cqe);
  if (rc < 0) return rc;
  int32_t res = cqe->res;
  io_uring_cqe_seen(kv_ring_.get(), cqe);
  if (res < 0) return res;
  if (static_cast<uint64_t>(res) != len) return -EIO;
  return 0;
}

int ExactRadixStateCache::KvReadBatchAligned(
    const std::vector<std::pair<uint64_t, uint8_t*>>& ops,
    uint32_t page_bytes) const {
  if (!HasKvBacking()) return -EBADF;
  if (ops.empty()) return 0;

  constexpr uint32_t kQd = 16U;
  size_t next = 0;
  uint32_t in_flight = 0;
  int first_err = 0;

  while (next < ops.size() || in_flight > 0) {
    uint32_t sub = 0;
    while (next < ops.size() && in_flight < kQd) {
      io_uring_sqe* sqe = io_uring_get_sqe(kv_ring_.get());
      if (!sqe) break;
      io_uring_prep_read(sqe, kv_fd_, ops[next].second, page_bytes,
                         ops[next].first);
      io_uring_sqe_set_data64(sqe, page_bytes);
      next++;
      in_flight++;
      sub++;
    }
    int rc = 0;
    if (sub > 0) {
      rc = io_uring_submit_and_wait(kv_ring_.get(), 1);
      if (rc < 0) return rc;
    } else if (in_flight > 0) {
      io_uring_cqe* cqe = nullptr;
      rc = io_uring_wait_cqe(kv_ring_.get(), &cqe);
      if (rc < 0) return rc;
    }

    unsigned head = 0;
    unsigned reaped = 0;
    io_uring_cqe* cqe = nullptr;
    io_uring_for_each_cqe(kv_ring_.get(), head, cqe) {
      const uint64_t expected = io_uring_cqe_get_data64(cqe);
      const int32_t res = cqe->res;
      if (res < 0 && first_err == 0) {
        first_err = res;
      } else if (static_cast<uint64_t>(res) != expected && first_err == 0) {
        first_err = -EIO;
      }
      reaped++;
    }
    if (reaped > 0) {
      io_uring_cq_advance(kv_ring_.get(), reaped);
      in_flight = (in_flight >= reaped) ? (in_flight - reaped) : 0;
    }
  }
  return first_err;
}

int ExactRadixStateCache::WriteDsaKvPage(uint32_t layer_id, uint32_t page_index,
                                         uint32_t valid_tokens,
                                         const uint8_t* page_data,
                                         uint32_t page_bytes,
                                         DsaPageHandle* out_handle) {
  if (!HasKvBacking() || !page_data || !out_handle) return -EINVAL;
  const uint32_t expected_pb = DsaPageBytes();
  if (page_bytes != expected_pb || !IsAligned4K(page_bytes)) return -EINVAL;

  const uint64_t off = kv_next_offset_;
  if (cfg_.dsa_use_o_direct && !IsPtrAligned4K(page_data)) {
    void* tmp = nullptr;
    if (posix_memalign(&tmp, kNc16Alignment, page_bytes) != 0 || !tmp) {
      return -ENOMEM;
    }
    std::memcpy(tmp, page_data, page_bytes);
    int rc = KvWriteAligned(off, tmp, page_bytes);
    free(tmp);
    if (rc < 0) return rc;
  } else {
    int rc = KvWriteAligned(off, page_data, page_bytes);
    if (rc < 0) return rc;
  }

  kv_next_offset_ += page_bytes;
  out_handle->layer_id = layer_id;
  out_handle->page_index = page_index;
  out_handle->ssd_offset = off;
  out_handle->valid_tokens = valid_tokens;
  out_handle->flags = 1U;  // durable on O_DIRECT KV backing
  return 0;
}

int ExactRadixStateCache::RehydrateDsaKvPages(
    const std::vector<DsaPageHandle>& handles,
    std::vector<uint8_t>* out_pages_contiguous) const {
  if (!HasKvBacking() || !out_pages_contiguous) return -EINVAL;
  const uint32_t pbytes = DsaPageBytes();
  const size_t n = handles.size();
  out_pages_contiguous->resize(n * pbytes);
  if (n == 0) return 0;

  // Sort reads by ascending ssd_offset for optimal sequential SN5000S O_DIRECT!
  std::vector<size_t> order(n);
  std::iota(order.begin(), order.end(), 0U);
  std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
    return handles[a].ssd_offset < handles[b].ssd_offset;
  });

  // Always read into a 4K-aligned slab to avoid O_DIRECT -EINVAL on std::vector.
  void* aligned_buf = nullptr;
  const size_t total_bytes = n * static_cast<size_t>(pbytes);
  if (posix_memalign(&aligned_buf, kNc16Alignment, total_bytes) != 0 ||
      !aligned_buf) {
    return -ENOMEM;
  }
  uint8_t* base = static_cast<uint8_t*>(aligned_buf);

  std::vector<std::pair<uint64_t, uint8_t*>> ops;
  ops.reserve(n);
  for (size_t idx : order) {
    ops.emplace_back(handles[idx].ssd_offset,
                     base + idx * static_cast<size_t>(pbytes));
  }
  int rc = KvReadBatchAligned(ops, pbytes);
  if (rc == 0) {
    std::memcpy(out_pages_contiguous->data(), base, total_bytes);
  }
  free(aligned_buf);
  return rc;
}

int ExactRadixStateCache::SaveCheckpoint(
    const int32_t* token_ids, uint32_t token_count, const uint8_t* gdp_state,
    uint64_t gdp_bytes, GdpStatePrecision gdp_precision,
    const DsaPageHandle* dsa_handles, uint32_t dsa_handle_count,
    const uint8_t* dsa_hot_tail_kv, uint64_t dsa_hot_tail_bytes,
    const uint8_t* indexer_tail, uint64_t indexer_tail_bytes,
    uint64_t* out_node_id) {
  if (!token_ids || token_count == 0) return -EINVAL;
  if (gdp_bytes > 0 && !gdp_state) return -EINVAL;
  if (dsa_handle_count > 0 && !dsa_handles) return -EINVAL;
  if (dsa_hot_tail_bytes > 0 && !dsa_hot_tail_kv) return -EINVAL;
  if (indexer_tail_bytes > 0 && !indexer_tail) return -EINVAL;

  // Enforce #882 F08 precision guard: FP32 states must be 4-byte aligned in length.
  if (gdp_precision == GdpStatePrecision::kFp32Exact && (gdp_bytes % 4ULL) != 0) {
    return -EINVAL;
  }

  // Store raw FP32 GDP state + DSA page handles directly in RadixPrefixCache
  // (zero extra 30 MiB envelope copy; hardware SSE4.2 CRC32C protects both!).
  // Sidecar metadata stores precision tag + compact hot tail KV + indexer tail
  // with its own hardware CRC32C.
  uint64_t nid = 0;
  int rc = cache_.InsertCheckpoint(token_ids, token_count, gdp_state, gdp_bytes,
                                   dsa_handles, dsa_handle_count, &nid);
  if (rc == 0) {
    NodeEnvelopeMeta meta{};
    meta.gdp_precision = gdp_precision;
    meta.matched_tokens = token_count;
    meta.gdp_bytes = gdp_bytes;
    meta.dsa_handle_count = dsa_handle_count;
    if (dsa_hot_tail_bytes > 0) {
      meta.dsa_hot_tail_kv.assign(dsa_hot_tail_kv,
                                  dsa_hot_tail_kv + dsa_hot_tail_bytes);
    }
    if (indexer_tail_bytes > 0) {
      meta.indexer_tail.assign(indexer_tail, indexer_tail + indexer_tail_bytes);
    }
    uint32_t tcrc = 0;
    if (!meta.dsa_hot_tail_kv.empty()) {
      tcrc = ComputeRadixCrc32(meta.dsa_hot_tail_kv.data(),
                               meta.dsa_hot_tail_kv.size(), tcrc);
    }
    if (!meta.indexer_tail.empty()) {
      tcrc = ComputeRadixCrc32(meta.indexer_tail.data(),
                               meta.indexer_tail.size(), tcrc);
    }
    meta.tail_crc32c = tcrc;
    node_meta_[nid] = std::move(meta);
    if (out_node_id) *out_node_id = nid;
  }
  return rc;
}

ExactRadixMatch ExactRadixStateCache::MatchPrefix(const int32_t* prompt_ids,
                                                  uint32_t count) {
  ExactRadixMatch out{};
  out.delta_tokens = count;
  if (!prompt_ids || count == 0) return out;

  RadixMatchResult r = cache_.MatchLongestPrefix(prompt_ids, count);
  if (!r.found) {
    return out;
  }

  out.found = true;
  out.node_id = r.node_id;
  out.matched_tokens = r.matched_tokens;
  out.delta_tokens =
      (count >= r.matched_tokens) ? (count - r.matched_tokens) : 0U;
  out.content_hash = r.content_hash;
  out.gdp_bytes = r.gdp_bytes;
  out.dsa_handle_count = r.dsa_handle_count;
  auto it = node_meta_.find(r.node_id);
  if (it != node_meta_.end()) {
    out.gdp_precision = it->second.gdp_precision;
    out.dsa_hot_tail_bytes = it->second.dsa_hot_tail_kv.size();
    out.indexer_tail_bytes = it->second.indexer_tail.size();
  }
  return out;
}

int ExactRadixStateCache::RestoreInto(
    uint64_t node_id, uint8_t* out_gdp_state, uint64_t gdp_cap,
    DsaPageHandle* out_dsa_handles, uint32_t max_dsa_handles,
    uint8_t* out_dsa_hot_tail, uint64_t hot_tail_cap,
    uint8_t* out_indexer_tail, uint64_t idx_tail_cap,
    GdpStatePrecision* out_precision, uint64_t* out_gdp_bytes,
    uint32_t* out_dsa_count, uint64_t* out_hot_tail_bytes,
    uint64_t* out_idx_tail_bytes, double* out_restore_sec) {
  const auto t0 = Clock::now();

  auto it = node_meta_.find(node_id);
  if (it == node_meta_.end()) return -ENOENT;
  const NodeEnvelopeMeta& meta = it->second;

  if (cfg_.verify_crc_on_restore) {
    uint32_t tcrc = 0;
    if (!meta.dsa_hot_tail_kv.empty()) {
      tcrc = ComputeRadixCrc32(meta.dsa_hot_tail_kv.data(),
                               meta.dsa_hot_tail_kv.size(), tcrc);
    }
    if (!meta.indexer_tail.empty()) {
      tcrc = ComputeRadixCrc32(meta.indexer_tail.data(),
                               meta.indexer_tail.size(), tcrc);
    }
    if (tcrc != meta.tail_crc32c) return -EIO;
  }

  uint64_t got_gdp = 0;
  uint32_t got_dsa = 0;
  int rc = cache_.RestoreCheckpoint(node_id, out_gdp_state, gdp_cap,
                                    out_dsa_handles, max_dsa_handles,
                                    &got_gdp, &got_dsa);
  if (rc != 0) return rc;

  if (meta.dsa_hot_tail_kv.size() > hot_tail_cap ||
      meta.indexer_tail.size() > idx_tail_cap) {
    return -ENOBUFS;
  }
  if (!meta.dsa_hot_tail_kv.empty() && out_dsa_hot_tail) {
    std::memcpy(out_dsa_hot_tail, meta.dsa_hot_tail_kv.data(),
                meta.dsa_hot_tail_kv.size());
  }
  if (!meta.indexer_tail.empty() && out_indexer_tail) {
    std::memcpy(out_indexer_tail, meta.indexer_tail.data(),
                meta.indexer_tail.size());
  }

  if (out_precision) *out_precision = meta.gdp_precision;
  if (out_gdp_bytes) *out_gdp_bytes = got_gdp;
  if (out_dsa_count) *out_dsa_count = got_dsa;
  if (out_hot_tail_bytes) *out_hot_tail_bytes = meta.dsa_hot_tail_kv.size();
  if (out_idx_tail_bytes) *out_idx_tail_bytes = meta.indexer_tail.size();

  const auto t1 = Clock::now();
  if (out_restore_sec) {
    *out_restore_sec = std::chrono::duration<double>(t1 - t0).count();
  }
  return 0;
}

int ExactRadixStateCache::RestoreCheckpoint(uint64_t node_id,
                                            ExactRadixPayload* out_payload) {
  if (!out_payload) return -EINVAL;
  auto it = node_meta_.find(node_id);
  if (it == node_meta_.end()) return -ENOENT;
  const NodeEnvelopeMeta& meta = it->second;

  out_payload->matched_tokens = meta.matched_tokens;
  out_payload->gdp_state.resize(static_cast<size_t>(meta.gdp_bytes));
  out_payload->dsa_handles.resize(meta.dsa_handle_count);
  out_payload->dsa_hot_tail_kv.resize(meta.dsa_hot_tail_kv.size());
  out_payload->indexer_tail.resize(meta.indexer_tail.size());

  return RestoreInto(
      node_id,
      out_payload->gdp_state.empty() ? nullptr : out_payload->gdp_state.data(),
      out_payload->gdp_state.size(),
      out_payload->dsa_handles.empty() ? nullptr : out_payload->dsa_handles.data(),
      static_cast<uint32_t>(out_payload->dsa_handles.size()),
      out_payload->dsa_hot_tail_kv.empty() ? nullptr
                                           : out_payload->dsa_hot_tail_kv.data(),
      out_payload->dsa_hot_tail_kv.size(),
      out_payload->indexer_tail.empty() ? nullptr : out_payload->indexer_tail.data(),
      out_payload->indexer_tail.size(), &out_payload->gdp_precision, nullptr,
      nullptr, nullptr, nullptr, &out_payload->restore_sec);
}

int ExactRadixStateCache::MatchAndRestore(const int32_t* prompt_ids,
                                          uint32_t count,
                                          ExactRadixMatch* out_match,
                                          ExactRadixPayload* out_payload) {
  ExactRadixMatch m = MatchPrefix(prompt_ids, count);
  if (!m.found) {
    if (out_match) *out_match = m;
    return -ENOENT;
  }
  ExactRadixPayload payload;
  int rc = RestoreCheckpoint(m.node_id, &payload);
  if (rc != 0) return rc;

  m.gdp_precision = payload.gdp_precision;
  m.gdp_bytes = payload.gdp_state.size();
  m.dsa_handle_count = static_cast<uint32_t>(payload.dsa_handles.size());
  m.dsa_hot_tail_bytes = payload.dsa_hot_tail_kv.size();
  m.indexer_tail_bytes = payload.indexer_tail.size();
  if (out_match) *out_match = m;
  if (out_payload) *out_payload = std::move(payload);
  return 0;
}

// ============================================================================
// 2. DualHorizonExpertPinner (#860 dual-ema+rls + Truthful <= 16.00 GiB Cap)
// ============================================================================

TruthfulBudgetResult ComputeTruthfulBudget(const TruthfulBudgetConfig& cfg) {
  TruthfulBudgetResult r{};
  const double non_pool_mib = cfg.live_gdp_fp32_mib + cfg.radix_cache_mib +
                              cfg.dsa_hot_kv_mib + cfg.rls_ema_real_mib +
                              cfg.staging_ring_mib + cfg.prefill_act_mib +
                              cfg.os_hal_overhead_mib;
  r.non_pool_gib = cfg.dense_ram_gib + (non_pool_mib / 1024.0);
  r.max_pool_gib = std::max(0.0, cfg.cap_gib - r.non_pool_gib);
  if (cfg.mean_expert_mib > 0.0) {
    r.max_resident_slots = static_cast<uint32_t>(
        std::floor((r.max_pool_gib * 1024.0) / cfg.mean_expert_mib));
  }
  const double actual_pool_gib =
      (static_cast<double>(r.max_resident_slots) * cfg.mean_expert_mib) / 1024.0;
  r.total_gib = r.non_pool_gib + actual_pool_gib;
  r.within_cap = (r.total_gib <= cfg.cap_gib + 1e-9 &&
                  cfg.staging_ring_mib <= 128.0 + 1e-9)
                     ? 1U
                     : 0U;
  return r;
}

double DualHorizonExpertPinner::LogAddExp2(double a, double b) {
  if (a <= -1.0e290) return b;
  if (b <= -1.0e290) return a;
  if (a < b) std::swap(a, b);
  const double d = b - a;
  if (d < -60.0) return a;
  return a + std::log2(1.0 + std::exp2(d));
}

DualHorizonExpertPinner::DualHorizonExpertPinner(const DualHorizonConfig& cfg)
    : cfg_(cfg), total_experts_(cfg.n_layers * cfg.n_experts) {
  inv_hf_ = (cfg_.hl_fast > 0.0) ? (1.0 / cfg_.hl_fast) : 0.25;
  inv_hm_ = (cfg_.hl_mid > 0.0) ? (1.0 / cfg_.hl_mid) : (1.0 / 24.0);
  inv_hs_ = (cfg_.hl_slow > 0.0) ? (1.0 / cfg_.hl_slow) : (1.0 / 256.0);

  slab_bytes_.assign(total_experts_, 3107U * 1024U);
  inv_sz_pow_.assign(total_experts_, 1.0);
  layer_mult_.assign(cfg_.n_layers, 1.0);
  for (uint32_t l = 0; l < cfg_.n_layers; ++l) {
    if (l <= 8) {
      layer_mult_[l] = cfg_.band0_mult;
    } else if (l <= 18) {
      layer_mult_[l] = cfg_.band1_mult;
    } else {
      layer_mult_[l] = cfg_.band2_mult;
    }
  }
  rls_pred_.assign(total_experts_, 0.0f);
  Reset();
}

void DualHorizonExpertPinner::Reset() {
  cur_tok_ = 0;
  weight_norm_f_ = 0.0;
  weight_norm_m_ = 0.0;
  weight_norm_s_ = 0.0;
  log_sf_.assign(total_experts_, -1.0e300);
  log_sm_.assign(total_experts_, -1.0e300);
  log_ss_.assign(total_experts_, -1.0e300);
  std::fill(rls_pred_.begin(), rls_pred_.end(), 0.0f);
}

void DualHorizonExpertPinner::SetSlabSizes(
    const std::vector<uint32_t>& slab_bytes_flat) {
  if (slab_bytes_flat.size() != total_experts_) return;
  slab_bytes_ = slab_bytes_flat;
  for (uint32_t i = 0; i < total_experts_; ++i) {
    const double sz_mib =
        (slab_bytes_[i] > 1U) ? (static_cast<double>(slab_bytes_[i]) / 1048576.0)
                              : 1.0;
    inv_sz_pow_[i] =
        (cfg_.sz_beta == 0.0) ? 1.0 : std::pow(sz_mib, -cfg_.sz_beta);
  }
}

void DualHorizonExpertPinner::SetRlsPredictions(const float* rls_pred_flat,
                                                uint32_t count) {
  if (!rls_pred_flat) {
    std::fill(rls_pred_.begin(), rls_pred_.end(), 0.0f);
    return;
  }
  const uint32_t n = std::min(count, total_experts_);
  std::memcpy(rls_pred_.data(), rls_pred_flat, static_cast<size_t>(n) * sizeof(float));
}

void DualHorizonExpertPinner::ObserveToken(const int32_t* topk_ids_all_layers,
                                           uint32_t topk) {
  if (!topk_ids_all_layers || topk == 0) return;
  const double td = static_cast<double>(cur_tok_);
  const double decay_f = std::exp2(-inv_hf_);
  const double decay_m = std::exp2(-inv_hm_);
  const double decay_s = std::exp2(-inv_hs_);

  weight_norm_f_ = weight_norm_f_ * decay_f + 1.0;
  weight_norm_m_ = weight_norm_m_ * decay_m + 1.0;
  weight_norm_s_ = weight_norm_s_ * decay_s + 1.0;

  for (uint32_t l = 0; l < cfg_.n_layers; ++l) {
    const uint32_t base = l * cfg_.n_experts;
    const int32_t* row = topk_ids_all_layers + static_cast<size_t>(l) * topk;
    for (uint32_t k = 0; k < topk; ++k) {
      const int32_t e = row[k];
      if (e < 0 || static_cast<uint32_t>(e) >= cfg_.n_experts) continue;
      const uint32_t idx = base + static_cast<uint32_t>(e);
      if (cfg_.w_fast > 0.0) log_sf_[idx] = LogAddExp2(log_sf_[idx], td * inv_hf_);
      if (cfg_.w_mid > 0.0) log_sm_[idx] = LogAddExp2(log_sm_[idx], td * inv_hm_);
      if (cfg_.w_slow > 0.0) log_ss_[idx] = LogAddExp2(log_ss_[idx], td * inv_hs_);
    }
  }
  cur_tok_++;
}

void DualHorizonExpertPinner::ObserveBatch(const int32_t* topk_ids_all_layers,
                                           uint32_t n_tokens, uint32_t topk) {
  if (!topk_ids_all_layers || n_tokens == 0 || topk == 0) return;
  // Layout of topk_ids_all_layers: [n_layers, n_tokens, topk]
  const double decay_f = std::exp2(-inv_hf_);
  const double decay_m = std::exp2(-inv_hm_);
  const double decay_s = std::exp2(-inv_hs_);
  const size_t layer_stride = static_cast<size_t>(n_tokens) * topk;

  for (uint32_t t = 0; t < n_tokens; ++t) {
    const double td = static_cast<double>(cur_tok_);
    weight_norm_f_ = weight_norm_f_ * decay_f + 1.0;
    weight_norm_m_ = weight_norm_m_ * decay_m + 1.0;
    weight_norm_s_ = weight_norm_s_ * decay_s + 1.0;

    for (uint32_t l = 0; l < cfg_.n_layers; ++l) {
      const uint32_t base = l * cfg_.n_experts;
      const int32_t* row = topk_ids_all_layers +
                           static_cast<size_t>(l) * layer_stride +
                           static_cast<size_t>(t) * topk;
      for (uint32_t k = 0; k < topk; ++k) {
        const int32_t e = row[k];
        if (e < 0 || static_cast<uint32_t>(e) >= cfg_.n_experts) continue;
        const uint32_t idx = base + static_cast<uint32_t>(e);
        if (cfg_.w_fast > 0.0) log_sf_[idx] = LogAddExp2(log_sf_[idx], td * inv_hf_);
        if (cfg_.w_mid > 0.0) log_sm_[idx] = LogAddExp2(log_sm_[idx], td * inv_hm_);
        if (cfg_.w_slow > 0.0) log_ss_[idx] = LogAddExp2(log_ss_[idx], td * inv_hs_);
      }
    }
    cur_tok_++;
  }
}

void DualHorizonExpertPinner::ComputeScores(
    std::vector<double>* out_scores, std::vector<double>* out_phat) const {
  if (!out_scores) return;
  out_scores->assign(total_experts_, 0.0);
  if (out_phat) out_phat->assign(total_experts_, 0.0);
  if (cur_tok_ <= 0) return;

  const double td = static_cast<double>(cur_tok_ - 1);
  const double total_norm =
      cfg_.w_fast * weight_norm_f_ + cfg_.w_mid * weight_norm_m_ +
      cfg_.w_slow * weight_norm_s_;
  const double inv_norm = (total_norm > 1e-12) ? (1.0 / total_norm) : 0.0;

  for (uint32_t l = 0; l < cfg_.n_layers; ++l) {
    const uint32_t base = l * cfg_.n_experts;
    const double lm = layer_mult_[l];
    for (uint32_t e = 0; e < cfg_.n_experts; ++e) {
      const uint32_t idx = base + e;
      double ema = 0.0;
      if (cfg_.w_fast > 0.0) {
        const double lf = log_sf_[idx] - td * inv_hf_;
        if (lf > -60.0) ema += cfg_.w_fast * std::exp2(lf);
      }
      if (cfg_.w_mid > 0.0) {
        const double lm_v = log_sm_[idx] - td * inv_hm_;
        if (lm_v > -60.0) ema += cfg_.w_mid * std::exp2(lm_v);
      }
      if (cfg_.w_slow > 0.0) {
        const double ls = log_ss_[idx] - td * inv_hs_;
        if (ls > -60.0) ema += cfg_.w_slow * std::exp2(ls);
      }

      if (out_phat) {
        // Estimated per-token activation rate p_hat in [0, 1].
        (*out_phat)[idx] = std::clamp(ema * inv_norm, 0.0, 1.0);
      }

      double s = ema;
      const double p_rls = static_cast<double>(rls_pred_[idx]);
      if (p_rls > 0.0 && cfg_.rls_alpha > 0.0) {
        s += cfg_.rls_alpha * p_rls;
      }
      (*out_scores)[idx] = s * lm * inv_sz_pow_[idx];
    }
  }
}

uint32_t DualHorizonExpertPinner::BuildResidentMask(
    uint64_t pool_budget_bytes, uint32_t max_slots,
    std::vector<uint8_t>* out_mask, uint64_t* out_pinned_bytes) const {
  if (!out_mask) return 0;
  out_mask->assign(total_experts_, 0U);
  if (out_pinned_bytes) *out_pinned_bytes = 0ULL;
  if (pool_budget_bytes == 0ULL && max_slots == 0U) return 0;

  std::vector<double> scores;
  ComputeScores(&scores, nullptr);

  std::vector<uint32_t> order(total_experts_);
  std::iota(order.begin(), order.end(), 0U);
  std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
    return scores[a] > scores[b];
  });

  uint64_t used_bytes = 0;
  uint32_t pinned = 0;
  for (uint32_t idx : order) {
    if (max_slots > 0 && pinned >= max_slots) break;
    const uint64_t sz = slab_bytes_[idx];
    if (pool_budget_bytes > 0 && used_bytes + sz > pool_budget_bytes) {
      continue;
    }
    (*out_mask)[idx] = 1U;
    used_bytes += sz;
    pinned++;
  }
  if (out_pinned_bytes) *out_pinned_bytes = used_bytes;
  return pinned;
}

std::vector<uint32_t> DualHorizonExpertPinner::SelectLookaheadColdExperts(
    uint32_t layer_id, uint32_t batch_tokens,
    const uint8_t* layer_resident_mask, uint32_t max_lookahead,
    double conf_thresh_override) const {
  std::vector<uint32_t> selected;
  if (layer_id >= cfg_.n_layers || max_lookahead == 0 || batch_tokens == 0 ||
      cur_tok_ <= 0) {
    return selected;
  }

  const double thresh = (conf_thresh_override >= 0.0)
                            ? conf_thresh_override
                            : cfg_.lookahead_conf_thresh;
  const double td = static_cast<double>(cur_tok_ - 1);
  const double total_norm =
      cfg_.w_fast * weight_norm_f_ + cfg_.w_mid * weight_norm_m_ +
      cfg_.w_slow * weight_norm_s_;
  const double inv_norm = (total_norm > 1e-12) ? (1.0 / total_norm) : 0.0;

  std::vector<std::pair<double, uint32_t>> cands;
  cands.reserve(cfg_.n_experts);

  const uint32_t base = layer_id * cfg_.n_experts;
  for (uint32_t e = 0; e < cfg_.n_experts; ++e) {
    if (layer_resident_mask && layer_resident_mask[e] != 0U) continue;
    const uint32_t idx = base + e;
    double ema = 0.0;
    if (cfg_.w_fast > 0.0) {
      const double lf = log_sf_[idx] - td * inv_hf_;
      if (lf > -60.0) ema += cfg_.w_fast * std::exp2(lf);
    }
    if (cfg_.w_mid > 0.0) {
      const double lm_v = log_sm_[idx] - td * inv_hm_;
      if (lm_v > -60.0) ema += cfg_.w_mid * std::exp2(lm_v);
    }
    if (cfg_.w_slow > 0.0) {
      const double ls = log_ss_[idx] - td * inv_hs_;
      if (ls > -60.0) ema += cfg_.w_slow * std::exp2(ls);
    }
    const double phat = std::clamp(ema * inv_norm, 0.0, 1.0);
    // Dispersion-calibrated union probability estimate accounting for
    // intra-turn topic burstiness (B_eff = B / burst_dispersion):
    //   P(e in U_{layer}^B) = 1 - exp(-B_eff * phat)
    const double b_eff = static_cast<double>(batch_tokens) /
                         std::max(1.0, cfg_.lookahead_burst_dispersion);
    const double p_union = 1.0 - std::exp(-b_eff * phat);
    if (p_union >= thresh) {
      cands.emplace_back(p_union, e);
    }
  }

  std::sort(cands.begin(), cands.end(),
            [](const auto& a, const auto& b) {
              if (a.first != b.first) return a.first > b.first;
              return a.second < b.second;
            });

  const size_t take = std::min<size_t>(cands.size(), max_lookahead);
  selected.reserve(take);
  for (size_t i = 0; i < take; ++i) {
    selected.push_back(cands[i].second);
  }
  return selected;
}

// ============================================================================
// 3. WarmPrefillEngine (Zero-Bubble Cross-Layer io_uring QD=16 Orchestrator)
// ============================================================================

WarmPrefillEngine::WarmPrefillEngine() : ring_(std::make_unique<io_uring>()) {}

WarmPrefillEngine::~WarmPrefillEngine() { Close(); }

int WarmPrefillEngine::InitIoUring(const std::string& path) {
  DestroyIoUring();
  if (path.empty()) return 0;

  int flags = O_RDONLY | O_CLOEXEC;
  if (cfg_.use_o_direct) flags |= O_DIRECT;
  fd_ = ::open(path.c_str(), flags);
  if (fd_ < 0) return -errno;

  const uint32_t qd = std::clamp(cfg_.queue_depth, 1U, 64U);
  const uint32_t ring_entries = std::max(32U, qd * 4U);

  io_uring_params params;
  std::memset(&params, 0, sizeof(params));
  int rc = -EINVAL;

#ifdef IORING_SETUP_DEFER_TASKRUN
  if (cfg_.use_defer_taskrun) {
    params.flags = IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN;
    rc = io_uring_queue_init_params(ring_entries, ring_.get(), &params);
    if (rc == 0) {
      defer_taskrun_enabled_ = true;
    }
  }
#endif
  if (rc < 0) {
    std::memset(&params, 0, sizeof(params));
    params.flags = IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_COOP_TASKRUN;
    rc = io_uring_queue_init_params(ring_entries, ring_.get(), &params);
  }
  if (rc < 0) {
    std::memset(&params, 0, sizeof(params));
    rc = io_uring_queue_init_params(ring_entries, ring_.get(), &params);
  }
  if (rc < 0) {
    ::close(fd_);
    fd_ = -1;
    return rc;
  }
  ring_initialized_ = true;

  if (cfg_.register_fixed_buffers && staging_.BasePtr() != nullptr &&
      staging_.TotalBytes() > 0) {
    iovec iv;
    iv.iov_base = staging_.BasePtr();
    iv.iov_len = static_cast<size_t>(staging_.TotalBytes());
    if (io_uring_register_buffers(ring_.get(), &iv, 1U) == 0) {
      fixed_buffers_registered_ = true;
    }
  }
  return 0;
}

void WarmPrefillEngine::DestroyIoUring() {
  if (ring_initialized_) {
    if (pending_sqes_ > 0) {
      io_uring_submit(ring_.get());
      pending_sqes_ = 0;
    }
    while (in_flight_ > 0) {
      io_uring_cqe* cqe = nullptr;
      if (io_uring_wait_cqe(ring_.get(), &cqe) < 0) break;
      io_uring_cqe_seen(ring_.get(), cqe);
      in_flight_--;
    }
    if (fixed_buffers_registered_) {
      io_uring_unregister_buffers(ring_.get());
      fixed_buffers_registered_ = false;
    }
    io_uring_queue_exit(ring_.get());
    ring_initialized_ = false;
    defer_taskrun_enabled_ = false;
  }
  in_flight_ = 0;
  pending_sqes_ = 0;
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
}

int WarmPrefillEngine::OpenNc16(const std::string& nc16_path,
                                const WarmPrefillConfig& config) {
  Close();
  int rfd = ::open(nc16_path.c_str(), O_RDONLY | O_CLOEXEC);
  if (rfd < 0) return -errno;

  nc16_global_header_t hdr{};
  ssize_t n = ::pread(rfd, &hdr, sizeof(hdr), 0);
  if (n != static_cast<ssize_t>(sizeof(hdr))) {
    int err = (n < 0) ? -errno : -EIO;
    ::close(rfd);
    return err;
  }
  if (std::memcmp(hdr.magic, NC16_MAGIC_BYTES, 8) != 0) {
    ::close(rfd);
    return -EINVAL;
  }

  std::vector<nc16_expert_desc_t> descs(hdr.expert_toc_count);
  const size_t toc_bytes = descs.size() * sizeof(nc16_expert_desc_t);
  size_t got = 0;
  uint8_t* dst = reinterpret_cast<uint8_t*>(descs.data());
  while (got < toc_bytes) {
    ssize_t r = ::pread(rfd, dst + got, toc_bytes - got,
                        static_cast<off_t>(hdr.expert_toc_offset + got));
    if (r <= 0) {
      int err = (r < 0) ? -errno : -EIO;
      ::close(rfd);
      return err;
    }
    got += static_cast<size_t>(r);
  }
  ::close(rfd);

  WarmPrefillConfig eff = config;
  eff.n_moe_layers = hdr.n_moe_layers;
  eff.n_experts = hdr.n_experts;
  return InitWithDescriptors(descs, nc16_path, eff);
}

int WarmPrefillEngine::InitWithDescriptors(
    const std::vector<nc16_expert_desc_t>& descs,
    const std::string& backing_path, const WarmPrefillConfig& config) {
  Close();
  if (config.n_moe_layers == 0 || config.n_experts == 0) return -EINVAL;

  cfg_ = config;
  cfg_.queue_depth = std::clamp(cfg_.queue_depth, 1U, 64U);
  cfg_.max_staging_bytes =
      std::min(cfg_.max_staging_bytes, kPrefillMaxStagingRingBytes);

  const size_t total_slots =
      static_cast<size_t>(cfg_.n_moe_layers) * cfg_.n_experts;
  expert_descs_.assign(total_slots, nc16_expert_desc_t{});
  expert_desc_valid_.assign(total_slots, 0U);
  slab_bytes_flat_.assign(total_slots, 0U);

  uint32_t max_slab = 0;
  for (const auto& d : descs) {
    if (d.moe_idx >= cfg_.n_moe_layers || d.expert_idx >= cfg_.n_experts) {
      continue;
    }
    const size_t idx =
        static_cast<size_t>(d.moe_idx) * cfg_.n_experts + d.expert_idx;
    expert_descs_[idx] = d;
    expert_desc_valid_[idx] = 1U;
    slab_bytes_flat_[idx] = d.slab_bytes;
    max_slab = std::max(max_slab, d.slab_bytes);
  }
  max_slab_bytes_ = max_slab;

  uint64_t slot_b = cfg_.slot_bytes;
  if (slot_b == 0) {
    slot_b = (max_slab > 0) ? nc16_align_up(max_slab, kNc16Alignment)
                            : (3584ULL * 1024ULL);
  } else {
    slot_b = nc16_align_up(std::max<uint64_t>(slot_b, max_slab), kNc16Alignment);
  }
  cfg_.slot_bytes = slot_b;

  if (!backing_path.empty() || max_slab > 0) {
    if (!staging_.Allocate(cfg_.staging_slots, slot_b, cfg_.max_staging_bytes)) {
      Close();
      return -ENOMEM;
    }
  }

  int rc = InitIoUring(backing_path);
  if (rc < 0) {
    Close();
    return rc;
  }

  initialized_ = true;
  return 0;
}

void WarmPrefillEngine::Close() {
  DestroyIoUring();
  staging_.Release();
  expert_descs_.clear();
  expert_desc_valid_.clear();
  slab_bytes_flat_.clear();
  max_slab_bytes_ = 0;
  initialized_ = false;
}

const nc16_expert_desc_t* WarmPrefillEngine::ExpertDesc(
    uint32_t layer_id, uint32_t expert_id) const {
  if (layer_id >= cfg_.n_moe_layers || expert_id >= cfg_.n_experts) {
    return nullptr;
  }
  const size_t idx = static_cast<size_t>(layer_id) * cfg_.n_experts + expert_id;
  if (idx >= expert_desc_valid_.size() || !expert_desc_valid_[idx]) {
    return nullptr;
  }
  return &expert_descs_[idx];
}

int WarmPrefillEngine::BuildLayerPlan(uint32_t layer_id, const int32_t* topk_ids,
                                      const float* topk_weights,
                                      uint32_t batch_tokens, uint32_t topk,
                                      const uint8_t* resident_mask,
                                      LayerPrefillPlan* out_plan) const {
  if (!initialized_ || !out_plan || !topk_ids) return -EINVAL;
  if (layer_id >= cfg_.n_moe_layers || topk == 0 || topk > 255) return -EINVAL;

  LayerPrefillPlan& plan = *out_plan;
  plan.layer_id = layer_id;
  plan.batch_tokens = batch_tokens;
  plan.topk = topk;
  plan.resident_experts.clear();
  plan.cold_experts.clear();

  const uint32_t E = cfg_.n_experts;
  const size_t total_pairs = static_cast<size_t>(batch_tokens) * topk;

  std::vector<uint32_t> counts(E, 0U);
  for (size_t i = 0; i < total_pairs; ++i) {
    const int32_t eid = topk_ids[i];
    if (eid < 0 || static_cast<uint32_t>(eid) >= E) return -EINVAL;
    counts[static_cast<uint32_t>(eid)]++;
  }

  std::vector<uint32_t> write_cursor(E, 0U);
  uint32_t cur_off = 0;
  uint64_t cold_bytes = 0;
  uint64_t skipped_bytes = 0;
  uint32_t active_union = 0;

  plan.resident_experts.reserve(E);
  plan.cold_experts.reserve(E);

  for (uint32_t e = 0; e < E; ++e) {
    const nc16_expert_desc_t* desc = ExpertDesc(layer_id, e);
    const uint64_t foff = desc ? desc->file_offset : 0ULL;
    const uint32_t sbytes = desc ? desc->slab_bytes : 0U;
    const bool is_res = (resident_mask != nullptr && resident_mask[e] != 0U);

    if (counts[e] == 0U) {
      if (!is_res) skipped_bytes += sbytes;
      continue;
    }

    active_union++;
    LayerActiveExpert ae;
    ae.expert_id = e;
    ae.bucket_offset = cur_off;
    ae.bucket_count = counts[e];
    ae.file_offset = foff;
    ae.slab_bytes = sbytes;
    ae.is_resident = is_res ? 1U : 0U;
    write_cursor[e] = cur_off;
    cur_off += counts[e];

    if (is_res) {
      plan.resident_experts.push_back(ae);
    } else {
      cold_bytes += sbytes;
      plan.cold_experts.push_back(ae);
    }
  }

  std::sort(plan.cold_experts.begin(), plan.cold_experts.end(),
            [](const LayerActiveExpert& a, const LayerActiveExpert& b) {
              if (a.file_offset != b.file_offset) {
                return a.file_offset < b.file_offset;
              }
              return a.expert_id < b.expert_id;
            });

  plan.bucket_tokens.resize(total_pairs);
  plan.bucket_slots.resize(total_pairs);
  plan.bucket_weights.resize(total_pairs);
  for (uint32_t t = 0; t < batch_tokens; ++t) {
    const size_t base = static_cast<size_t>(t) * topk;
    for (uint32_t k = 0; k < topk; ++k) {
      const uint32_t eid = static_cast<uint32_t>(topk_ids[base + k]);
      const uint32_t pos = write_cursor[eid]++;
      plan.bucket_tokens[pos] = static_cast<int32_t>(t);
      plan.bucket_slots[pos] = static_cast<uint8_t>(k);
      plan.bucket_weights[pos] =
          (topk_weights != nullptr) ? topk_weights[base + k] : 1.0f;
    }
  }

  plan.active_union_size = active_union;
  plan.resident_count = static_cast<uint32_t>(plan.resident_experts.size());
  plan.cold_count = static_cast<uint32_t>(plan.cold_experts.size());
  plan.skipped_count = E - active_union;
  plan.cold_bytes = cold_bytes;
  plan.skipped_bytes = skipped_bytes;
  return 0;
}

int WarmPrefillEngine::QueueSlotRead(uint32_t slot, uint64_t file_offset,
                                     uint32_t slab_bytes, uint32_t gen) {
  if (!ring_initialized_ || fd_ < 0) return -EINVAL;
  uint8_t* dst = staging_.SlotPtr(slot);
  if (!dst || slab_bytes == 0 || slab_bytes > staging_.SlotBytes()) {
    return -EINVAL;
  }
  if (cfg_.use_o_direct) {
    if (!IsAligned4K(file_offset) || !IsAligned4K(slab_bytes) ||
        !IsPtrAligned4K(dst)) {
      return -EINVAL;
    }
  }
  io_uring_sqe* sqe = io_uring_get_sqe(ring_.get());
  if (!sqe) {
    int s = SubmitPending();
    if (s < 0) return s;
    sqe = io_uring_get_sqe(ring_.get());
    if (!sqe) return -EAGAIN;
  }
  if (fixed_buffers_registered_) {
    io_uring_prep_read_fixed(sqe, fd_, dst, slab_bytes, file_offset, 0);
  } else {
    io_uring_prep_read(sqe, fd_, dst, slab_bytes, file_offset);
  }
  io_uring_sqe_set_data64(sqe, PackSlotTag(gen, slot));
  in_flight_++;
  pending_sqes_++;
  return 0;
}

int WarmPrefillEngine::SubmitPending() {
  if (pending_sqes_ == 0) return 0;
  int s = io_uring_submit(ring_.get());
  if (s < 0) return s;
  pending_sqes_ = 0;
  return s;
}

int WarmPrefillEngine::SubmitAndWaitAndReap(uint32_t* out_slots,
                                            int32_t* out_res, uint32_t max_out,
                                            uint32_t* out_count,
                                            WarmPrefillStats* stats) {
  *out_count = 0;
  if (in_flight_ == 0) return 0;

  const auto tw0 = Clock::now();
  if (pending_sqes_ > 0) {
    if (stats) {
      stats->submit_and_wait_calls++;
      stats->wait_cqe_calls++;
    }
    int rc = io_uring_submit_and_wait(ring_.get(), 1);
    pending_sqes_ = 0;
    if (rc < 0) return rc;
  } else {
    if (stats) stats->wait_cqe_calls++;
    io_uring_cqe* dummy = nullptr;
    int rc = io_uring_wait_cqe(ring_.get(), &dummy);
    if (rc < 0) return rc;
  }
  const auto tw1 = Clock::now();
  if (stats) {
    stats->io_wait_sec += std::chrono::duration<double>(tw1 - tw0).count();
  }

  unsigned head = 0;
  unsigned reaped = 0;
  io_uring_cqe* cqe = nullptr;
  io_uring_for_each_cqe(ring_.get(), head, cqe) {
    if (reaped >= max_out) break;
    uint32_t gen = 0, slot = 0;
    UnpackSlotTag(io_uring_cqe_get_data64(cqe), &gen, &slot);
    (void)gen;
    out_slots[reaped] = slot;
    out_res[reaped] = cqe->res;
    reaped++;
  }
  if (reaped > 0) {
    io_uring_cq_advance(ring_.get(), reaped);
    in_flight_ = (in_flight_ >= reaped) ? (in_flight_ - reaped) : 0;
  }
  *out_count = reaped;
  return 0;
}

bool WarmPrefillEngine::VerifySlabHeader(const uint8_t* slab_ptr,
                                         uint32_t layer_id,
                                         uint32_t expert_id) const {
  if (!slab_ptr) return false;
  nc16_expert_slab_hdr_t shdr{};
  std::memcpy(&shdr, slab_ptr, sizeof(shdr));
  return shdr.magic == NC16_SLAB_MAGIC && shdr.moe_idx == layer_id &&
         shdr.expert_idx == expert_id;
}

int WarmPrefillEngine::StreamPromptZeroBubble(
    const int32_t* topk_ids_all_layers, uint32_t n_layers,
    uint32_t batch_tokens, uint32_t topk,
    const uint8_t* resident_mask_all_layers, WarmPrefillStats* out_stats) {
  if (!initialized_ || !HasBackingFile() || !topk_ids_all_layers ||
      n_layers == 0 || n_layers > cfg_.n_moe_layers) {
    return -EINVAL;
  }

  const auto t_wall0 = Clock::now();
  WarmPrefillStats stats{};
  stats.delta_tokens = batch_tokens;
  stats.staging_ring_bytes = staging_.TotalBytes();
  stats.resident_first_ok = 1;
  stats.ascending_offset_ok = 1;
  stats.inter_layer_drains = 0;  // 0 inter-layer drains across all 28 layers!

  // Phase 1: Build exact active-expert union across all n_layers upfront
  // (< 1 ms CPU) and flatten into ONE continuous (layer, ascending file_offset)
  // cold schedule!
  struct FlatColdItem {
    uint32_t layer_id;
    uint32_t expert_id;
    uint64_t file_offset;
    uint32_t slab_bytes;
  };
  std::vector<FlatColdItem> schedule;
  schedule.reserve(static_cast<size_t>(n_layers) * cfg_.n_experts);

  const auto tp0 = Clock::now();
  const size_t ids_stride = static_cast<size_t>(batch_tokens) * topk;
  const uint32_t E = cfg_.n_experts;
  std::vector<uint32_t> counts(E, 0U);
  std::vector<FlatColdItem> layer_cold;
  layer_cold.reserve(E);

  for (uint32_t l = 0; l < n_layers; ++l) {
    std::fill(counts.begin(), counts.end(), 0U);
    const int32_t* lids = topk_ids_all_layers + static_cast<size_t>(l) * ids_stride;
    for (size_t i = 0; i < ids_stride; ++i) {
      const int32_t e = lids[i];
      if (e < 0 || static_cast<uint32_t>(e) >= E) return -EINVAL;
      counts[static_cast<uint32_t>(e)]++;
    }
    const uint8_t* rmask =
        resident_mask_all_layers
            ? (resident_mask_all_layers + static_cast<size_t>(l) * E)
            : nullptr;

    layer_cold.clear();
    for (uint32_t e = 0; e < E; ++e) {
      const nc16_expert_desc_t* desc = ExpertDesc(l, e);
      const uint64_t foff = desc ? desc->file_offset : 0ULL;
      const uint32_t sb = desc ? desc->slab_bytes : 0U;
      const bool is_res = (rmask != nullptr && rmask[e] != 0U);

      if (counts[e] == 0U) {
        stats.skipped_experts++;
        if (!is_res) stats.skipped_bytes += sb;
        continue;
      }

      stats.active_experts++;
      stats.token_expert_touches += counts[e];
      if (is_res) {
        stats.resident_experts++;
        stats.resident_token_touches += counts[e];
      } else {
        stats.cold_experts++;
        layer_cold.push_back(FlatColdItem{l, e, foff, sb});
      }
    }

    std::sort(layer_cold.begin(), layer_cold.end(),
              [](const FlatColdItem& a, const FlatColdItem& b) {
                if (a.file_offset != b.file_offset) {
                  return a.file_offset < b.file_offset;
                }
                return a.expert_id < b.expert_id;
              });
    for (size_t i = 1; i < layer_cold.size(); ++i) {
      if (layer_cold[i].file_offset < layer_cold[i - 1].file_offset) {
        stats.ascending_offset_ok = 0;
      }
    }
    schedule.insert(schedule.end(), layer_cold.begin(), layer_cold.end());
  }
  const auto tp1 = Clock::now();
  stats.plan_sec = std::chrono::duration<double>(tp1 - tp0).count();

  // Phase 2: Stream ALL cold experts across ALL layers through ONE continuous
  // QD=16 O_DIRECT io_uring pipeline with single-syscall submit_and_wait!
  const uint32_t n_slots = staging_.NumSlots();
  const uint32_t max_in_flight = std::min(cfg_.queue_depth, n_slots);
  std::deque<uint32_t> free_slots;
  for (uint32_t s = 0; s < n_slots; ++s) free_slots.push_back(s);

  std::vector<FlatColdItem> slot_item(n_slots);
  std::vector<uint32_t> reaped_slots(n_slots);
  std::vector<int32_t> reaped_res(n_slots);

  size_t next_idx = 0;
  const size_t total_cold = schedule.size();

  while (next_idx < total_cold || in_flight_ > 0) {
    while (next_idx < total_cold && in_flight_ < max_in_flight &&
           !free_slots.empty()) {
      const uint32_t s = free_slots.front();
      free_slots.pop_front();
      const FlatColdItem& item = schedule[next_idx++];
      slot_item[s] = item;
      int rc = QueueSlotRead(s, item.file_offset, item.slab_bytes, next_gen_++);
      if (rc < 0) {
        stats.io_errors++;
        return rc;
      }
    }

    uint32_t n_reaped = 0;
    int rc = SubmitAndWaitAndReap(reaped_slots.data(), reaped_res.data(),
                                  n_slots, &n_reaped, &stats);
    if (rc < 0) {
      stats.io_errors++;
      return rc;
    }

    for (uint32_t i = 0; i < n_reaped; ++i) {
      const uint32_t s = reaped_slots[i];
      const int32_t res = reaped_res[i];
      const FlatColdItem& item = slot_item[s];
      if (res != static_cast<int32_t>(item.slab_bytes)) {
        stats.io_errors++;
        return res < 0 ? res : -EIO;
      }
      if (cfg_.verify_slab_magic) {
        if (!VerifySlabHeader(staging_.SlotPtr(s), item.layer_id,
                              item.expert_id)) {
          stats.io_errors++;
          return -EBADMSG;
        }
        stats.slab_magic_verified++;
      }
      stats.cold_bytes_read += static_cast<uint64_t>(res);
      free_slots.push_back(s);
    }
  }

  const auto t_wall1 = Clock::now();
  stats.wall_sec = std::chrono::duration<double>(t_wall1 - t_wall0).count();
  if (stats.wall_sec > 0.0) {
    stats.cold_gbps =
        (static_cast<double>(stats.cold_bytes_read) / 1e9) / stats.wall_sec;
    stats.effective_gbps = stats.cold_gbps;
  }
  if (out_stats) *out_stats = stats;
  return 0;
}

int WarmPrefillEngine::ExecutePromptCausalLookahead(
    const int32_t* topk_ids_all_layers, const float* topk_weights_all_layers,
    uint32_t n_layers, uint32_t batch_tokens, uint32_t topk,
    const uint8_t* resident_mask_all_layers,
    const DualHorizonExpertPinner* pinner, const float* x_in_all_layers,
    uint32_t dim, const ExpertComputeFn& compute_fn, float* y_out_all_layers,
    WarmPrefillStats* out_stats) {
  if (!initialized_ || !topk_ids_all_layers || n_layers == 0 ||
      n_layers > cfg_.n_moe_layers) {
    return -EINVAL;
  }
  const bool do_compute = (x_in_all_layers != nullptr && compute_fn && dim > 0 &&
                           y_out_all_layers != nullptr);
  const bool do_nvme = HasBackingFile();

  const auto t_wall0 = Clock::now();
  WarmPrefillStats stats{};
  stats.delta_tokens = batch_tokens;
  stats.staging_ring_bytes = staging_.TotalBytes();
  stats.resident_first_ok = 1;
  stats.ascending_offset_ok = 1;

  const uint32_t E = cfg_.n_experts;
  const uint32_t n_slots = do_nvme ? staging_.NumSlots() : 0U;
  const uint32_t max_in_flight =
      do_nvme ? std::min(cfg_.queue_depth, n_slots) : 0U;
  // Cap held lookahead slots strictly <= min(max_lookahead, n_slots / 2) so
  // L+1 ALWAYS retains >= n_slots / 2 >= QD free slots (deadlock impossible!).
  const uint32_t max_la_slots =
      (do_nvme && n_slots >= 4U)
          ? std::min(cfg_.max_lookahead_per_layer, n_slots / 2U)
          : 0U;

  std::vector<StagingSlotMeta> slot_meta(n_slots);
  std::deque<uint32_t> free_slots;
  for (uint32_t s = 0; s < n_slots; ++s) free_slots.push_back(s);

  std::vector<uint32_t> reaped_slots(std::max(1U, n_slots));
  std::vector<int32_t> reaped_res(std::max(1U, n_slots));

  const size_t ids_stride = static_cast<size_t>(batch_tokens) * topk;
  const size_t x_stride = static_cast<size_t>(batch_tokens) * dim;

  // Reusable compute buffers across layers (avoid repeated heap thrash).
  std::vector<float> slot_outputs;
  std::vector<float> x_bucket;
  std::vector<float> y_bucket;
  std::vector<float> dense_weights;
  if (do_compute) {
    slot_outputs.resize(ids_stride * dim);
    dense_weights.resize(ids_stride);
  }

  std::vector<int32_t> cold_idx_of_exp(E, -1);
  LayerPrefillPlan plan;

  for (uint32_t l = 0; l < n_layers; ++l) {
    const auto tp0 = Clock::now();
    const int32_t* lids = topk_ids_all_layers + static_cast<size_t>(l) * ids_stride;
    const float* lw =
        topk_weights_all_layers
            ? (topk_weights_all_layers + static_cast<size_t>(l) * ids_stride)
            : nullptr;
    const uint8_t* rmask =
        resident_mask_all_layers
            ? (resident_mask_all_layers + static_cast<size_t>(l) * E)
            : nullptr;

    int rc = BuildLayerPlan(l, lids, lw, batch_tokens, topk, rmask, &plan);
    if (rc < 0) return rc;
    const auto tp1 = Clock::now();
    stats.plan_sec += std::chrono::duration<double>(tp1 - tp0).count();

    stats.active_experts += plan.active_union_size;
    stats.resident_experts += plan.resident_count;
    stats.cold_experts += plan.cold_count;
    stats.skipped_experts += plan.skipped_count;
    stats.skipped_bytes += plan.skipped_bytes;
    stats.token_expert_touches += ids_stride;
    for (const auto& re : plan.resident_experts) {
      stats.resident_token_touches += re.bucket_count;
    }

    for (size_t i = 1; i < plan.cold_experts.size(); ++i) {
      if (plan.cold_experts[i].file_offset <
          plan.cold_experts[i - 1].file_offset) {
        stats.ascending_offset_ok = 0;
        break;
      }
    }

    const uint32_t total_cold = static_cast<uint32_t>(plan.cold_experts.size());
    std::fill(cold_idx_of_exp.begin(), cold_idx_of_exp.end(), -1);
    for (uint32_t ci = 0; ci < total_cold; ++ci) {
      cold_idx_of_exp[plan.cold_experts[ci].expert_id] = static_cast<int32_t>(ci);
    }

    // Reconcile any cross-layer lookahead slabs already ready or in flight for L!
    std::vector<uint8_t> cold_covered(total_cold, 0U);
    std::vector<std::pair<uint32_t, uint32_t>> ready_from_lookahead;
    uint32_t current_in_flight = 0;

    if (do_nvme) {
      for (uint32_t s = 0; s < n_slots; ++s) {
        auto& m = slot_meta[s];
        if (m.state == SlotState::kReadyLookahead) {
          if (m.layer_id == l && m.expert_id < E &&
              cold_idx_of_exp[m.expert_id] >= 0) {
            const uint32_t ci =
                static_cast<uint32_t>(cold_idx_of_exp[m.expert_id]);
            cold_covered[ci] = 1U;
            stats.lookahead_hits++;
            stats.lookahead_hit_bytes += m.expected_bytes;
            stats.cold_bytes_read += m.expected_bytes;
            ready_from_lookahead.emplace_back(ci, s);
          } else {
            stats.lookahead_misses++;
            stats.lookahead_wasted_bytes += m.expected_bytes;
            m.state = SlotState::kFree;
            m.stale = 0;
            free_slots.push_back(s);
          }
        } else if (m.state == SlotState::kInFlightLookahead) {
          if (m.layer_id == l && m.expert_id < E &&
              cold_idx_of_exp[m.expert_id] >= 0) {
            const uint32_t ci =
                static_cast<uint32_t>(cold_idx_of_exp[m.expert_id]);
            m.state = SlotState::kInFlightCurrent;
            m.cold_idx = ci;
            m.stale = 0;
            cold_covered[ci] = 1U;
            current_in_flight++;
            stats.lookahead_hits++;
            stats.lookahead_hit_bytes += m.expected_bytes;
          } else {
            // In-flight lookahead miss: mark stale so CQE drops & recycles slot.
            m.stale = 1U;
          }
        }
      }
    }

    // Prepare strictly causal L+1 hot-union cold lookahead candidates from pinner
    // (NEVER reads L+1's topk_ids — strictly causal!).
    std::vector<uint32_t> next_la_experts;
    if (do_nvme && pinner != nullptr && max_la_slots > 0 &&
        (l + 1U) < n_layers) {
      const uint8_t* next_rmask =
          resident_mask_all_layers
              ? (resident_mask_all_layers + static_cast<size_t>(l + 1U) * E)
              : nullptr;
      next_la_experts = pinner->SelectLookaheadColdExperts(
          l + 1U, batch_tokens, next_rmask, max_la_slots,
          cfg_.lookahead_conf_thresh);
      // Sort L+1 lookahead candidates in strictly ascending file_offset order!
      std::sort(next_la_experts.begin(), next_la_experts.end(),
                [&](uint32_t a, uint32_t b) {
                  const auto* da = ExpertDesc(l + 1U, a);
                  const auto* db = ExpertDesc(l + 1U, b);
                  const uint64_t oa = da ? da->file_offset : 0ULL;
                  const uint64_t ob = db ? db->file_offset : 0ULL;
                  if (oa != ob) return oa < ob;
                  return a < b;
                });
    }
    size_t next_la_idx = 0;
    uint32_t la_slots_for_next = 0;

    // Prepare compute helper for layer L.
    const float* x_layer =
        do_compute ? (x_in_all_layers + static_cast<size_t>(l) * x_stride)
                   : nullptr;
    float* y_layer =
        do_compute ? (y_out_all_layers + static_cast<size_t>(l) * x_stride)
                   : nullptr;

    if (do_compute) {
      std::fill(slot_outputs.begin(), slot_outputs.end(), 0.0f);
      uint32_t max_bucket = 0;
      for (const auto& re : plan.resident_experts) {
        max_bucket = std::max(max_bucket, re.bucket_count);
      }
      for (const auto& ce : plan.cold_experts) {
        max_bucket = std::max(max_bucket, ce.bucket_count);
      }
      if (x_bucket.size() < static_cast<size_t>(max_bucket) * dim) {
        x_bucket.resize(static_cast<size_t>(max_bucket) * dim);
        y_bucket.resize(static_cast<size_t>(max_bucket) * dim);
      }
    }

    auto run_expert_bucket = [&](const LayerActiveExpert& ae,
                                 const uint8_t* slab_ptr, bool is_res) {
      if (!do_compute) return;
      const uint32_t m = ae.bucket_count;
      const uint32_t off = ae.bucket_offset;
      const auto tc0 = Clock::now();
      for (uint32_t i = 0; i < m; ++i) {
        const uint32_t tok = static_cast<uint32_t>(plan.bucket_tokens[off + i]);
        std::memcpy(x_bucket.data() + static_cast<size_t>(i) * dim,
                    x_layer + static_cast<size_t>(tok) * dim,
                    static_cast<size_t>(dim) * sizeof(float));
      }
      compute_fn(l, ae.expert_id, slab_ptr, ae.slab_bytes, is_res,
                 x_bucket.data(), m, dim, y_bucket.data());
      const auto tc1 = Clock::now();
      stats.compute_sec += std::chrono::duration<double>(tc1 - tc0).count();

      const auto ts0 = Clock::now();
      for (uint32_t i = 0; i < m; ++i) {
        const size_t tok = static_cast<size_t>(plan.bucket_tokens[off + i]);
        const size_t slot_k = static_cast<size_t>(plan.bucket_slots[off + i]);
        std::memcpy(slot_outputs.data() + (tok * topk + slot_k) * dim,
                    y_bucket.data() + static_cast<size_t>(i) * dim,
                    static_cast<size_t>(dim) * sizeof(float));
      }
      const auto ts1 = Clock::now();
      stats.scatter_sec += std::chrono::duration<double>(ts1 - ts0).count();
    };

    uint32_t next_cold = 0;
    auto advance_next_cold = [&]() {
      while (next_cold < total_cold && cold_covered[next_cold] != 0U) {
        next_cold++;
      }
    };
    advance_next_cold();

    // Helper: saturate QD=16 with remaining cold experts of L, then transition
    // seamlessly (ZERO BUBBLE!) into L+1 lookahead cold reads!
    auto queue_up = [&]() -> int {
      if (!do_nvme) return 0;
      while (in_flight_ < max_in_flight && !free_slots.empty()) {
        advance_next_cold();
        if (next_cold < total_cold) {
          const uint32_t s = free_slots.front();
          free_slots.pop_front();
          const auto& ce = plan.cold_experts[next_cold];
          auto& m = slot_meta[s];
          m.state = SlotState::kInFlightCurrent;
          m.layer_id = l;
          m.expert_id = ce.expert_id;
          m.cold_idx = next_cold;
          m.expected_bytes = ce.slab_bytes;
          m.gen = next_gen_++;
          m.stale = 0;
          int qrc = QueueSlotRead(s, ce.file_offset, ce.slab_bytes, m.gen);
          if (qrc < 0) return qrc;
          current_in_flight++;
          next_cold++;
        } else if (next_la_idx < next_la_experts.size() &&
                   la_slots_for_next < max_la_slots) {
          const uint32_t la_e = next_la_experts[next_la_idx++];
          const nc16_expert_desc_t* desc = ExpertDesc(l + 1U, la_e);
          if (!desc || desc->slab_bytes == 0) continue;
          const uint32_t s = free_slots.front();
          free_slots.pop_front();
          auto& m = slot_meta[s];
          m.state = SlotState::kInFlightLookahead;
          m.layer_id = l + 1U;
          m.expert_id = la_e;
          m.cold_idx = 0;
          m.expected_bytes = desc->slab_bytes;
          m.gen = next_gen_++;
          m.stale = 0;
          int qrc = QueueSlotRead(s, desc->file_offset, desc->slab_bytes, m.gen);
          if (qrc < 0) return qrc;
          la_slots_for_next++;
          stats.lookahead_submitted++;
        } else {
          break;
        }
      }
      return 0;
    };

    // Phase 1: Kick off QD=16 cold reads BEFORE resident compute!
    rc = queue_up();
    if (rc < 0) {
      stats.io_errors++;
      return rc;
    }
    if (do_nvme && pending_sqes_ > 0) {
      rc = SubmitPending();
      if (rc < 0) {
        stats.io_errors++;
        return rc;
      }
    }

    // Phase 2: Execute ALL resident experts of L FIRST while NVMe streams!
    bool any_cold_computed = false;
    for (const auto& re : plan.resident_experts) {
      if (any_cold_computed) stats.resident_first_ok = 0;
      run_expert_bucket(re, nullptr, true);
    }

    // Immediately consume any L slabs that were ALREADY ready from lookahead!
    for (const auto& [ci, s] : ready_from_lookahead) {
      const auto& ce = plan.cold_experts[ci];
      if (cfg_.verify_slab_magic) {
        if (!VerifySlabHeader(staging_.SlotPtr(s), l, ce.expert_id)) {
          stats.io_errors++;
          return -EBADMSG;
        }
        stats.slab_magic_verified++;
      }
      any_cold_computed = true;
      run_expert_bucket(ce, staging_.SlotPtr(s), false);
      slot_meta[s].state = SlotState::kFree;
      slot_meta[s].stale = 0;
      free_slots.push_back(s);
    }

    // Phase 3: Pipelined cold drain for L + zero-bubble L+1 lookahead refill!
    if (do_nvme) {
      while (current_in_flight > 0 || next_cold < total_cold) {
        rc = queue_up();
        if (rc < 0) {
          stats.io_errors++;
          return rc;
        }
        if (current_in_flight == 0 && next_cold >= total_cold) break;

        uint32_t n_reaped = 0;
        rc = SubmitAndWaitAndReap(reaped_slots.data(), reaped_res.data(),
                                  n_slots, &n_reaped, &stats);
        if (rc < 0) {
          stats.io_errors++;
          return rc;
        }

        for (uint32_t i = 0; i < n_reaped; ++i) {
          const uint32_t s = reaped_slots[i];
          const int32_t res = reaped_res[i];
          auto& m = slot_meta[s];
          if (m.state == SlotState::kInFlightCurrent) {
            if (current_in_flight > 0) current_in_flight--;
            const auto& ce = plan.cold_experts[m.cold_idx];
            if (res != static_cast<int32_t>(ce.slab_bytes)) {
              stats.io_errors++;
              return res < 0 ? res : -EIO;
            }
            if (cfg_.verify_slab_magic) {
              if (!VerifySlabHeader(staging_.SlotPtr(s), l, ce.expert_id)) {
                stats.io_errors++;
                return -EBADMSG;
              }
              stats.slab_magic_verified++;
            }
            stats.cold_bytes_read += static_cast<uint64_t>(res);
            any_cold_computed = true;
            run_expert_bucket(ce, staging_.SlotPtr(s), false);
            m.state = SlotState::kFree;
            m.stale = 0;
            free_slots.push_back(s);
          } else if (m.state == SlotState::kInFlightLookahead) {
            if (m.stale || m.layer_id != l + 1U) {
              stats.lookahead_misses++;
              if (res > 0) stats.lookahead_wasted_bytes += static_cast<uint64_t>(res);
              m.state = SlotState::kFree;
              m.stale = 0;
              free_slots.push_back(s);
            } else {
              if (res != static_cast<int32_t>(m.expected_bytes)) {
                stats.io_errors++;
                return res < 0 ? res : -EIO;
              }
              // Stays zero-copy in staging ring ready for L+1 (magic verified on consumption)!
              m.state = SlotState::kReadyLookahead;
            }
          }
        }
      }

      // Before moving to L+1, top up any remaining L+1 lookahead SQEs and
      // submit them immediately so NVMe stays busy during L's reduction / L+1
      // planning!
      if ((l + 1U) < n_layers) {
        rc = queue_up();
        if (rc < 0) {
          stats.io_errors++;
          return rc;
        }
        if (pending_sqes_ > 0) {
          rc = SubmitPending();
          if (rc < 0) {
            stats.io_errors++;
            return rc;
          }
        }
        if (in_flight_ == 0 && la_slots_for_next == 0) {
          stats.inter_layer_drains++;
        }
      }
    } else {
      // Compute-only / no-NVMe parity test mode
      for (const auto& ce : plan.cold_experts) {
        any_cold_computed = true;
        run_expert_bucket(ce, nullptr, false);
      }
    }

    // Phase 4: Exact deterministic FP32 router-slot reduction for layer L!
    if (do_compute) {
      const auto tr0 = Clock::now();
      for (size_t i = 0; i < ids_stride; ++i) {
        const size_t tok = static_cast<size_t>(plan.bucket_tokens[i]);
        const size_t slot_k = static_cast<size_t>(plan.bucket_slots[i]);
        dense_weights[tok * topk + slot_k] = plan.bucket_weights[i];
      }
      NpuPrefillStream::ReduceSlotsDeterministicFp32(
          slot_outputs.data(), dense_weights.data(), batch_tokens, topk, dim,
          y_layer);
      const auto tr1 = Clock::now();
      stats.scatter_sec += std::chrono::duration<double>(tr1 - tr0).count();
    }
  }

  // Drain any stale in-flight CQEs left over at end of final layer cleanly.
  if (do_nvme) {
    while (in_flight_ > 0) {
      uint32_t n_reaped = 0;
      int rc = SubmitAndWaitAndReap(reaped_slots.data(), reaped_res.data(),
                                    n_slots, &n_reaped, &stats);
      if (rc < 0) break;
      for (uint32_t i = 0; i < n_reaped; ++i) {
        const uint32_t s = reaped_slots[i];
        const int32_t res = reaped_res[i];
        auto& m = slot_meta[s];
        if (m.state == SlotState::kInFlightLookahead) {
          stats.lookahead_misses++;
          if (res > 0) stats.lookahead_wasted_bytes += static_cast<uint64_t>(res);
        }
        m.state = SlotState::kFree;
      }
    }
  }

  const auto t_wall1 = Clock::now();
  stats.wall_sec = std::chrono::duration<double>(t_wall1 - t_wall0).count();
  if (stats.wall_sec > 0.0) {
    const uint64_t total_io_bytes =
        stats.cold_bytes_read + stats.lookahead_wasted_bytes;
    stats.cold_gbps =
        (static_cast<double>(total_io_bytes) / 1e9) / stats.wall_sec;
    stats.effective_gbps =
        (static_cast<double>(stats.cold_bytes_read) / 1e9) / stats.wall_sec;
  }
  if (out_stats) *out_stats = stats;
  return 0;
}

int WarmPrefillEngine::VerifyMultiLayerParity(
    const int32_t* topk_ids_all_layers, const float* topk_weights_all_layers,
    uint32_t n_layers, uint32_t batch_tokens, uint32_t topk,
    const uint8_t* resident_mask_all_layers,
    const DualHorizonExpertPinner* pinner, const float* x_in_all_layers,
    uint32_t dim, uint64_t* out_bit_mismatches, double* out_max_abs_diff,
    WarmPrefillStats* out_stats) {
  if (!initialized_ || !topk_ids_all_layers || !topk_weights_all_layers ||
      !x_in_all_layers || dim == 0) {
    return -EINVAL;
  }

  const size_t x_stride = static_cast<size_t>(batch_tokens) * dim;
  const size_t ids_stride = static_cast<size_t>(batch_tokens) * topk;
  const size_t total_elems = static_cast<size_t>(n_layers) * x_stride;

  std::vector<float> y_warm(total_elems, 0.0f);
  std::vector<float> y_naive(total_elems, 0.0f);

  WarmPrefillStats stats{};
  int rc = ExecutePromptCausalLookahead(
      topk_ids_all_layers, topk_weights_all_layers, n_layers, batch_tokens,
      topk, resident_mask_all_layers, pinner, x_in_all_layers, dim,
      WarmSyntheticExpertKernel, y_warm.data(), &stats);
  if (rc != 0) return rc;

  for (uint32_t l = 0; l < n_layers; ++l) {
    NpuPrefillStream::NaiveTokenMajorReference(
        l, topk_ids_all_layers + static_cast<size_t>(l) * ids_stride,
        topk_weights_all_layers + static_cast<size_t>(l) * ids_stride,
        batch_tokens, topk, x_in_all_layers + static_cast<size_t>(l) * x_stride,
        dim, WarmSyntheticExpertKernel,
        y_naive.data() + static_cast<size_t>(l) * x_stride);
  }

  uint64_t bit_mm = 0;
  double max_abs = 0.0;
  for (size_t i = 0; i < total_elems; ++i) {
    uint32_t b0 = 0, b1 = 0;
    std::memcpy(&b0, &y_warm[i], sizeof(uint32_t));
    std::memcpy(&b1, &y_naive[i], sizeof(uint32_t));
    if (b0 != b1) bit_mm++;
    const double d = std::fabs(static_cast<double>(y_warm[i]) -
                               static_cast<double>(y_naive[i]));
    if (d > max_abs) max_abs = d;
  }

  if (out_bit_mismatches) *out_bit_mismatches = bit_mm;
  if (out_max_abs_diff) *out_max_abs_diff = max_abs;
  if (out_stats) *out_stats = stats;
  return 0;
}

}  // namespace nc16

// ============================================================================
// Pure C ABI Implementation
// ============================================================================

extern "C" {

void* nc16_wradix_create(uint32_t chunk_tokens, uint64_t max_ram_bytes,
                         uint32_t max_slots, int32_t verify_crc,
                         uint32_t dsa_n_layers, uint32_t dsa_bytes_per_tok,
                         uint32_t dsa_tokens_per_page) {
  nc16::ExactRadixConfig cfg;
  if (chunk_tokens > 0) cfg.chunk_tokens = chunk_tokens;
  if (max_ram_bytes > 0) cfg.max_ram_bytes = max_ram_bytes;
  cfg.max_slots = max_slots;
  cfg.verify_crc_on_restore = (verify_crc != 0);
  if (dsa_n_layers > 0) cfg.dsa_n_layers = dsa_n_layers;
  if (dsa_bytes_per_tok > 0) cfg.dsa_bytes_per_tok_per_layer = dsa_bytes_per_tok;
  if (dsa_tokens_per_page > 0) cfg.dsa_tokens_per_page = dsa_tokens_per_page;
  return new nc16::ExactRadixStateCache(cfg);
}

void nc16_wradix_destroy(void* handle) {
  delete static_cast<nc16::ExactRadixStateCache*>(handle);
}

void nc16_wradix_clear(void* handle) {
  if (handle) static_cast<nc16::ExactRadixStateCache*>(handle)->Clear();
}

int32_t nc16_wradix_open_kv_backing(void* handle, const char* path,
                                    int32_t use_o_direct, int32_t truncate) {
  if (!handle || !path) return -EINVAL;
  return static_cast<nc16::ExactRadixStateCache*>(handle)->OpenKvBacking(
      path, use_o_direct != 0, truncate != 0);
}

int32_t nc16_wradix_write_kv_page(void* handle, uint32_t layer_id,
                                  uint32_t page_index, uint32_t valid_tokens,
                                  const uint8_t* page_data, uint32_t page_bytes,
                                  void* out_handle) {
  if (!handle) return -EINVAL;
  return static_cast<nc16::ExactRadixStateCache*>(handle)->WriteDsaKvPage(
      layer_id, page_index, valid_tokens, page_data, page_bytes,
      static_cast<nc16::DsaPageHandle*>(out_handle));
}

int32_t nc16_wradix_rehydrate_kv_pages(void* handle, const void* handles,
                                       uint32_t handle_count,
                                       uint8_t* out_pages, uint64_t out_cap,
                                       uint64_t* out_bytes) {
  if (!handle) return -EINVAL;
  auto* c = static_cast<nc16::ExactRadixStateCache*>(handle);
  const auto* hptr = static_cast<const nc16::DsaPageHandle*>(handles);
  std::vector<nc16::DsaPageHandle> hvec;
  if (handle_count > 0 && hptr) {
    hvec.assign(hptr, hptr + handle_count);
  }
  std::vector<uint8_t> tmp;
  int rc = c->RehydrateDsaKvPages(hvec, &tmp);
  if (rc != 0) return rc;
  if (out_bytes) *out_bytes = tmp.size();
  if (tmp.size() > out_cap) return -ENOBUFS;
  if (!tmp.empty() && out_pages) {
    std::memcpy(out_pages, tmp.data(), tmp.size());
  }
  return 0;
}

int32_t nc16_wradix_save(void* handle, const int32_t* token_ids,
                         uint32_t token_count, const uint8_t* gdp_state,
                         uint64_t gdp_bytes, uint32_t gdp_precision,
                         const void* dsa_handles, uint32_t dsa_handle_count,
                         const uint8_t* dsa_hot_tail_kv,
                         uint64_t dsa_hot_tail_bytes,
                         const uint8_t* indexer_tail,
                         uint64_t indexer_tail_bytes, uint64_t* out_node_id) {
  if (!handle) return -EINVAL;
  return static_cast<nc16::ExactRadixStateCache*>(handle)->SaveCheckpoint(
      token_ids, token_count, gdp_state, gdp_bytes,
      static_cast<nc16::GdpStatePrecision>(gdp_precision),
      static_cast<const nc16::DsaPageHandle*>(dsa_handles), dsa_handle_count,
      dsa_hot_tail_kv, dsa_hot_tail_bytes, indexer_tail, indexer_tail_bytes,
      out_node_id);
}

int32_t nc16_wradix_match(void* handle, const int32_t* prompt_ids,
                          uint32_t count, uint64_t* out_node_id,
                          uint32_t* out_matched_tokens,
                          uint32_t* out_delta_tokens, uint32_t* out_precision,
                          uint64_t* out_gdp_bytes,
                          uint32_t* out_dsa_handle_count,
                          uint64_t* out_dsa_hot_tail_bytes,
                          uint64_t* out_indexer_tail_bytes) {
  if (!handle) return 0;
  auto* c = static_cast<nc16::ExactRadixStateCache*>(handle);
  nc16::ExactRadixMatch m = c->MatchPrefix(prompt_ids, count);
  if (!m.found) return 0;
  if (out_node_id) *out_node_id = m.node_id;
  if (out_matched_tokens) *out_matched_tokens = m.matched_tokens;
  if (out_delta_tokens) *out_delta_tokens = m.delta_tokens;
  if (out_precision) *out_precision = static_cast<uint32_t>(m.gdp_precision);
  if (out_gdp_bytes) *out_gdp_bytes = m.gdp_bytes;
  if (out_dsa_handle_count) *out_dsa_handle_count = m.dsa_handle_count;
  if (out_dsa_hot_tail_bytes) *out_dsa_hot_tail_bytes = m.dsa_hot_tail_bytes;
  if (out_indexer_tail_bytes) *out_indexer_tail_bytes = m.indexer_tail_bytes;
  return 1;
}

int32_t nc16_wradix_restore(void* handle, uint64_t node_id,
                            uint8_t* out_gdp_state, uint64_t gdp_cap,
                            void* out_dsa_handles, uint32_t max_dsa_handles,
                            uint8_t* out_dsa_hot_tail, uint64_t hot_tail_cap,
                            uint8_t* out_indexer_tail, uint64_t idx_tail_cap,
                            uint32_t* out_precision, uint64_t* out_gdp_bytes,
                            uint32_t* out_dsa_count,
                            uint64_t* out_hot_tail_bytes,
                            uint64_t* out_idx_tail_bytes,
                            double* out_restore_sec) {
  if (!handle) return -EINVAL;
  nc16::GdpStatePrecision prec = nc16::GdpStatePrecision::kFp32Exact;
  int rc = static_cast<nc16::ExactRadixStateCache*>(handle)->RestoreInto(
      node_id, out_gdp_state, gdp_cap,
      static_cast<nc16::DsaPageHandle*>(out_dsa_handles), max_dsa_handles,
      out_dsa_hot_tail, hot_tail_cap, out_indexer_tail, idx_tail_cap, &prec,
      out_gdp_bytes, out_dsa_count, out_hot_tail_bytes, out_idx_tail_bytes,
      out_restore_sec);
  if (rc == 0 && out_precision) {
    *out_precision = static_cast<uint32_t>(prec);
  }
  return rc;
}

void nc16_wradix_stats(void* handle, uint64_t* out_resident_bytes,
                       uint64_t* out_peak_bytes, uint32_t* out_checkpoints,
                       uint64_t* out_hits, uint64_t* out_misses,
                       uint64_t* out_crc_errors, uint64_t* out_tokens_skipped) {
  if (!handle) return;
  const auto& s = static_cast<nc16::ExactRadixStateCache*>(handle)->Stats();
  if (out_resident_bytes) *out_resident_bytes = s.resident_bytes;
  if (out_peak_bytes) *out_peak_bytes = s.peak_resident_bytes;
  if (out_checkpoints) *out_checkpoints = s.cached_checkpoints;
  if (out_hits) *out_hits = s.prefix_hits;
  if (out_misses) *out_misses = s.prefix_misses;
  if (out_crc_errors) *out_crc_errors = s.crc_errors;
  if (out_tokens_skipped) *out_tokens_skipped = s.tokens_skipped_total;
}

void* nc16_pinner_create(uint32_t n_layers, uint32_t n_experts, double hl_fast,
                         double w_fast, double hl_mid, double w_mid,
                         double hl_slow, double w_slow, double rls_alpha,
                         double sz_beta, double band0_mult, double band1_mult,
                         double band2_mult, double lookahead_conf_thresh) {
  nc16::DualHorizonConfig cfg;
  if (n_layers > 0) cfg.n_layers = n_layers;
  if (n_experts > 0) cfg.n_experts = n_experts;
  if (hl_fast > 0.0) cfg.hl_fast = hl_fast;
  cfg.w_fast = w_fast;
  if (hl_mid > 0.0) cfg.hl_mid = hl_mid;
  cfg.w_mid = w_mid;
  if (hl_slow > 0.0) cfg.hl_slow = hl_slow;
  cfg.w_slow = w_slow;
  cfg.rls_alpha = rls_alpha;
  cfg.sz_beta = sz_beta;
  cfg.band0_mult = band0_mult;
  cfg.band1_mult = band1_mult;
  cfg.band2_mult = band2_mult;
  cfg.lookahead_conf_thresh = lookahead_conf_thresh;
  return new nc16::DualHorizonExpertPinner(cfg);
}

void nc16_pinner_destroy(void* handle) {
  delete static_cast<nc16::DualHorizonExpertPinner*>(handle);
}

void nc16_pinner_reset(void* handle) {
  if (handle) static_cast<nc16::DualHorizonExpertPinner*>(handle)->Reset();
}

void nc16_pinner_set_slab_sizes(void* handle, const uint32_t* slab_bytes,
                                uint32_t count) {
  if (!handle || !slab_bytes || count == 0) return;
  std::vector<uint32_t> v(slab_bytes, slab_bytes + count);
  static_cast<nc16::DualHorizonExpertPinner*>(handle)->SetSlabSizes(v);
}

void nc16_pinner_set_rls_pred(void* handle, const float* rls_pred,
                              uint32_t count) {
  if (!handle) return;
  static_cast<nc16::DualHorizonExpertPinner*>(handle)->SetRlsPredictions(
      rls_pred, count);
}

void nc16_pinner_observe_batch(void* handle, const int32_t* topk_ids_all_layers,
                               uint32_t n_tokens, uint32_t topk) {
  if (!handle) return;
  static_cast<nc16::DualHorizonExpertPinner*>(handle)->ObserveBatch(
      topk_ids_all_layers, n_tokens, topk);
}

uint32_t nc16_pinner_build_resident_mask(void* handle,
                                         uint64_t pool_budget_bytes,
                                         uint32_t max_slots, uint8_t* out_mask,
                                         uint64_t* out_pinned_bytes) {
  if (!handle || !out_mask) return 0;
  auto* p = static_cast<nc16::DualHorizonExpertPinner*>(handle);
  std::vector<uint8_t> m;
  uint64_t pinned_b = 0;
  uint32_t n = p->BuildResidentMask(pool_budget_bytes, max_slots, &m, &pinned_b);
  if (!m.empty()) std::memcpy(out_mask, m.data(), m.size());
  if (out_pinned_bytes) *out_pinned_bytes = pinned_b;
  return n;
}

void* nc16_warm_engine_open_nc16(const char* nc16_path, uint32_t queue_depth,
                                 uint32_t staging_slots,
                                 uint64_t max_staging_bytes,
                                 uint32_t max_lookahead,
                                 double lookahead_conf_thresh,
                                 int32_t use_o_direct,
                                 int32_t verify_slab_magic) {
  if (!nc16_path) return nullptr;
  auto* eng = new nc16::WarmPrefillEngine();
  nc16::WarmPrefillConfig cfg;
  if (queue_depth > 0) cfg.queue_depth = queue_depth;
  if (staging_slots > 0) cfg.staging_slots = staging_slots;
  if (max_staging_bytes > 0) cfg.max_staging_bytes = max_staging_bytes;
  cfg.max_lookahead_per_layer = max_lookahead;
  cfg.lookahead_conf_thresh = lookahead_conf_thresh;
  cfg.use_o_direct = (use_o_direct != 0);
  cfg.verify_slab_magic = (verify_slab_magic != 0);
  if (eng->OpenNc16(nc16_path, cfg) != 0) {
    delete eng;
    return nullptr;
  }
  return eng;
}

void* nc16_warm_engine_create_synthetic(
    uint32_t n_layers, uint32_t n_experts, const uint64_t* file_offsets,
    const uint32_t* slab_bytes, const char* backing_path, uint32_t queue_depth,
    uint32_t staging_slots, uint64_t max_staging_bytes, uint32_t max_lookahead,
    double lookahead_conf_thresh, int32_t use_o_direct) {
  if (n_layers == 0 || n_experts == 0) return nullptr;
  const size_t total = static_cast<size_t>(n_layers) * n_experts;
  std::vector<nc16_expert_desc_t> descs(total);
  for (uint32_t l = 0; l < n_layers; ++l) {
    for (uint32_t e = 0; e < n_experts; ++e) {
      const size_t idx = static_cast<size_t>(l) * n_experts + e;
      nc16_expert_desc_t d{};
      d.moe_idx = static_cast<uint16_t>(l);
      d.expert_idx = static_cast<uint16_t>(e);
      d.file_offset = file_offsets ? file_offsets[idx] : 0ULL;
      d.slab_bytes = slab_bytes ? slab_bytes[idx] : 0U;
      descs[idx] = d;
    }
  }
  auto* eng = new nc16::WarmPrefillEngine();
  nc16::WarmPrefillConfig cfg;
  cfg.n_moe_layers = n_layers;
  cfg.n_experts = n_experts;
  if (queue_depth > 0) cfg.queue_depth = queue_depth;
  if (staging_slots > 0) cfg.staging_slots = staging_slots;
  if (max_staging_bytes > 0) cfg.max_staging_bytes = max_staging_bytes;
  cfg.max_lookahead_per_layer = max_lookahead;
  cfg.lookahead_conf_thresh = lookahead_conf_thresh;
  cfg.use_o_direct = (use_o_direct != 0);
  cfg.verify_slab_magic = false;
  std::string path = backing_path ? std::string(backing_path) : std::string();
  if (eng->InitWithDescriptors(descs, path, cfg) != 0) {
    delete eng;
    return nullptr;
  }
  return eng;
}

void nc16_warm_engine_close(void* handle) {
  delete static_cast<nc16::WarmPrefillEngine*>(handle);
}

int32_t nc16_warm_engine_info(void* handle, uint32_t* out_n_layers,
                              uint32_t* out_n_experts,
                              uint32_t* out_max_slab_bytes,
                              uint64_t* out_staging_bytes,
                              uint32_t* out_staging_slots,
                              int32_t* out_fixed_bufs,
                              int32_t* out_defer_taskrun) {
  auto* e = static_cast<nc16::WarmPrefillEngine*>(handle);
  if (!e || !e->IsOpen()) return -EINVAL;
  if (out_n_layers) *out_n_layers = e->Config().n_moe_layers;
  if (out_n_experts) *out_n_experts = e->Config().n_experts;
  if (out_max_slab_bytes) *out_max_slab_bytes = e->MaxSlabBytes();
  if (out_staging_bytes) *out_staging_bytes = e->StagingRing().TotalBytes();
  if (out_staging_slots) *out_staging_slots = e->StagingRing().NumSlots();
  if (out_fixed_bufs) *out_fixed_bufs = e->FixedBuffersRegistered() ? 1 : 0;
  if (out_defer_taskrun) *out_defer_taskrun = e->DeferTaskrunEnabled() ? 1 : 0;
  return 0;
}

int32_t nc16_warm_engine_get_all_slab_bytes(void* handle, uint32_t* out_slabs,
                                            uint32_t count) {
  auto* e = static_cast<nc16::WarmPrefillEngine*>(handle);
  if (!e || !e->IsOpen() || !out_slabs) return -EINVAL;
  const auto& v = e->AllSlabBytes();
  if (count < v.size()) return -ENOBUFS;
  std::memcpy(out_slabs, v.data(), v.size() * sizeof(uint32_t));
  return 0;
}

int32_t nc16_warm_engine_stream_zero_bubble(
    void* handle, const int32_t* topk_ids_all_layers, uint32_t n_layers,
    uint32_t batch_tokens, uint32_t topk,
    const uint8_t* resident_mask_all_layers,
    nc16_warm_prefill_stats_c_t* out_stats) {
  auto* e = static_cast<nc16::WarmPrefillEngine*>(handle);
  if (!e || !e->IsOpen()) return -EINVAL;
  nc16::WarmPrefillStats s{};
  int rc = e->StreamPromptZeroBubble(topk_ids_all_layers, n_layers, batch_tokens,
                                     topk, resident_mask_all_layers, &s);
  nc16::CopyWarmStatsToC(s, out_stats);
  return rc;
}

int32_t nc16_warm_engine_stream_causal_lookahead(
    void* handle, const int32_t* topk_ids_all_layers, uint32_t n_layers,
    uint32_t batch_tokens, uint32_t topk,
    const uint8_t* resident_mask_all_layers, void* pinner_handle,
    nc16_warm_prefill_stats_c_t* out_stats) {
  auto* e = static_cast<nc16::WarmPrefillEngine*>(handle);
  if (!e || !e->IsOpen()) return -EINVAL;
  auto* pinner = static_cast<nc16::DualHorizonExpertPinner*>(pinner_handle);
  nc16::WarmPrefillStats s{};
  int rc = e->ExecutePromptCausalLookahead(
      topk_ids_all_layers, nullptr, n_layers, batch_tokens, topk,
      resident_mask_all_layers, pinner, nullptr, 0U, {}, nullptr, &s);
  nc16::CopyWarmStatsToC(s, out_stats);
  return rc;
}

int32_t nc16_warm_engine_verify_multilayer_parity(
    void* handle, const int32_t* topk_ids_all_layers,
    const float* topk_weights_all_layers, uint32_t n_layers,
    uint32_t batch_tokens, uint32_t topk,
    const uint8_t* resident_mask_all_layers, void* pinner_handle,
    const float* x_in_all_layers, uint32_t dim, uint64_t* out_bit_mismatches,
    double* out_max_abs_diff, nc16_warm_prefill_stats_c_t* out_stats) {
  auto* e = static_cast<nc16::WarmPrefillEngine*>(handle);
  if (!e || !e->IsOpen()) return -EINVAL;
  auto* pinner = static_cast<nc16::DualHorizonExpertPinner*>(pinner_handle);
  nc16::WarmPrefillStats s{};
  int rc = e->VerifyMultiLayerParity(
      topk_ids_all_layers, topk_weights_all_layers, n_layers, batch_tokens, topk,
      resident_mask_all_layers, pinner, x_in_all_layers, dim, out_bit_mismatches,
      out_max_abs_diff, &s);
  nc16::CopyWarmStatsToC(s, out_stats);
  return rc;
}

}  // extern "C"
