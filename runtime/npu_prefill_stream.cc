// Copyright 2026 NemoChonk-16G Contributors
// Layer-By-Layer Expert-Major Full-Prompt Streaming + Exact Union Skipping +
// Decode-Cache-Protected O_DIRECT io_uring Prefill Orchestrator (Rank #3).

#include "npu_prefill_stream.h"
#include "uring_issue_mode.h"

#include <errno.h>
#include <fcntl.h>
#include <liburing.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <deque>
#include <limits>
#include <numeric>

#include "rls_cache.h"

namespace nc16 {

namespace {

using Clock = std::chrono::steady_clock;

inline bool IsAligned4K(uint64_t v) { return (v & (kNc16Alignment - 1ULL)) == 0ULL; }
inline bool IsPtrAligned4K(const void* p) {
  return IsAligned4K(reinterpret_cast<uintptr_t>(p));
}

// Encode (cold_idx, staging_slot) into io_uring SQE user_data.
inline uint64_t PackCqeTag(uint32_t cold_idx, uint32_t staging_slot) {
  return (static_cast<uint64_t>(cold_idx) << 32) |
         static_cast<uint64_t>(staging_slot);
}

inline void UnpackCqeTag(uint64_t tag, uint32_t* cold_idx,
                         uint32_t* staging_slot) {
  *cold_idx = static_cast<uint32_t>(tag >> 32);
  *staging_slot = static_cast<uint32_t>(tag & 0xFFFFFFFFULL);
}

// Disable FP contraction locally so mul + add is 100% bit-identical to naive
// IEEE-754 scalar FP32 loops across compilers and Python/NumPy.
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
__attribute__((optimize("fp-contract=off")))
#endif
inline void ReduceSlotsExactImpl(const float* slot_outputs,
                                 const float* topk_weights,
                                 uint32_t batch_tokens, uint32_t topk,
                                 uint32_t dim, float* y_out) {
  for (uint32_t t = 0; t < batch_tokens; ++t) {
    float* dst = y_out + static_cast<size_t>(t) * dim;
    std::memset(dst, 0, static_cast<size_t>(dim) * sizeof(float));
    const float* w_row = topk_weights + static_cast<size_t>(t) * topk;
    for (uint32_t k = 0; k < topk; ++k) {
      const float wk = w_row[k];
      const float* src =
          slot_outputs + (static_cast<size_t>(t) * topk + k) * dim;
      for (uint32_t d = 0; d < dim; ++d) {
        const float prod = wk * src[d];
        dst[d] = dst[d] + prod;
      }
    }
  }
}

// Deterministic synthetic expert kernel for C++ parity testing.
// Computes a non-trivial, expert-ID-dependent nonlinear transform per token
// (depends strictly on (layer_id, expert_id, x[t]), independent of batch layout).
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
__attribute__((optimize("fp-contract=off")))
#endif
void SyntheticExpertKernel(uint32_t layer_id, uint32_t expert_id,
                           const uint8_t* /*slab_ptr*/, uint32_t /*slab_bytes*/,
                           bool /*is_resident*/, const float* x_bucket,
                           uint32_t bucket_len, uint32_t dim, float* y_bucket) {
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
      // Clamped ReLU^2 nonlinearity matching NemoChonk MoE structure
      const float pos = h > 0.0f ? (h < 4.0f ? h : 4.0f) : 0.0f;
      const float r2 = pos * pos;
      y[d] = r2 + 0.0625f * x[d];
    }
  }
}

void CopyStatsToC(const PrefillRunStats& s, nc16_prefill_stats_c_t* out) {
  if (!out) return;
  out->active_experts = s.active_experts;
  out->resident_experts = s.resident_experts;
  out->cold_experts = s.cold_experts;
  out->skipped_experts = s.skipped_experts;
  out->cold_bytes_read = s.cold_bytes_read;
  out->skipped_bytes = s.skipped_bytes;
  out->staging_ring_bytes = s.staging_ring_bytes;
  out->wait_cqe_calls = s.wait_cqe_calls;
  out->io_errors = s.io_errors;
  out->slab_magic_verified = s.slab_magic_verified;
  out->decode_cache_evictions_delta = s.decode_cache_evictions_delta;
  out->resident_first_ok = s.resident_first_ok;
  out->ascending_offset_ok = s.ascending_offset_ok;
  out->wall_sec = s.wall_sec;
  out->io_wait_sec = s.io_wait_sec;
  out->compute_sec = s.compute_sec;
  out->scatter_sec = s.scatter_sec;
  out->cold_gbps = s.cold_gbps;
}

}  // namespace

// ============================================================================
// PrefillStagingRing (dedicated <= 128 MiB 4K-aligned double-buffered ring)
// ============================================================================

PrefillStagingRing::~PrefillStagingRing() { Release(); }

bool PrefillStagingRing::Allocate(uint32_t num_slots, uint64_t slot_bytes,
                                  uint64_t max_bytes) {
  Release();
  if (slot_bytes == 0) return false;
  const uint64_t hard_cap = std::min(max_bytes, kPrefillMaxStagingRingBytes);
  const uint64_t aligned_slot = nc16_align_up(slot_bytes, kNc16Alignment);
  if (aligned_slot == 0 || aligned_slot * kPrefillMinStagingSlots > hard_cap) {
    return false;
  }
  const uint32_t max_fit = static_cast<uint32_t>(hard_cap / aligned_slot);
  uint32_t actual_slots = std::clamp(num_slots, kPrefillMinStagingSlots, max_fit);
  const uint64_t total = static_cast<uint64_t>(actual_slots) * aligned_slot;
  if (total > hard_cap) return false;

  // Prefer mmap(MAP_PRIVATE | MAP_ANONYMOUS) + MADV_HUGEPAGE (struct page backed,
  // 4K-aligned, directly compatible with O_DIRECT + io_uring_register_buffers).
  void* ptr = ::mmap(nullptr, static_cast<size_t>(total),
                     PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (ptr != MAP_FAILED && ptr != nullptr) {
#ifdef MADV_HUGEPAGE
    ::madvise(ptr, static_cast<size_t>(total), MADV_HUGEPAGE);
#endif
    base_ = static_cast<uint8_t*>(ptr);
    used_mmap_ = true;
  } else {
    void* mem = nullptr;
    if (posix_memalign(&mem, kNc16Alignment, static_cast<size_t>(total)) != 0 ||
        mem == nullptr) {
      return false;
    }
    base_ = static_cast<uint8_t*>(mem);
    used_mmap_ = false;
  }

  // Fault pages once up front so O_DIRECT streaming latency is steady.
  std::memset(base_, 0, static_cast<size_t>(total));
  num_slots_ = actual_slots;
  slot_bytes_ = aligned_slot;
  total_bytes_ = total;
  return true;
}

void PrefillStagingRing::Release() {
  if (base_ != nullptr) {
    if (used_mmap_) {
      ::munmap(base_, static_cast<size_t>(total_bytes_));
    } else {
      ::free(base_);
    }
    base_ = nullptr;
  }
  num_slots_ = 0;
  slot_bytes_ = 0;
  total_bytes_ = 0;
  used_mmap_ = false;
}

uint8_t* PrefillStagingRing::SlotPtr(uint32_t slot) const {
  if (base_ == nullptr || slot >= num_slots_) return nullptr;
  return base_ + static_cast<uint64_t>(slot) * slot_bytes_;
}

// ============================================================================
// NpuPrefillStream
// ============================================================================

NpuPrefillStream::NpuPrefillStream() : ring_(std::make_unique<io_uring>()) {}

NpuPrefillStream::~NpuPrefillStream() { Close(); }

int NpuPrefillStream::InitIoUring(const std::string& path) {
  DestroyIoUring();
  if (path.empty()) return 0;

  int flags = O_RDONLY | O_CLOEXEC;
  if (cfg_.use_o_direct) {
    flags |= O_DIRECT;
  }
  fd_ = ::open(path.c_str(), flags);
  if (fd_ < 0) return -errno;

  const uint32_t qd = std::clamp(cfg_.queue_depth, 1U, 64U);
  // Size SQ/CQ generously to >= 2*qd (minimum 16) while strictly capping active
  // in-flight requests to cfg_.queue_depth.
  const uint32_t ring_entries = std::max(16U, qd * 2U);
  io_uring_params params;
  std::memset(&params, 0, sizeof(params));
  // Strictly event-driven: SINGLE_ISSUER + COOP_TASKRUN, ZERO SQPOLL/IOPOLL.
  // (issuer/taskrun bits stripped when NC16_URING_MULTI_ISSUER=1, see uring_issue_mode.h)
  params.flags = uring_setup_flags(IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_COOP_TASKRUN);
  int rc = io_uring_queue_init_params(ring_entries, ring_.get(), &params);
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

  // Optionally register the <= 128 MiB staging ring as a single fixed buffer
  // (gracefully falls back to unregistered O_DIRECT read if RLIMIT_MEMLOCK is low).
  if (cfg_.register_fixed_buffers && staging_.BasePtr() != nullptr &&
      staging_.TotalBytes() > 0) {
    iovec iv;
    iv.iov_base = staging_.BasePtr();
    iv.iov_len = static_cast<size_t>(staging_.TotalBytes());
    int rrc = io_uring_register_buffers(ring_.get(), &iv, 1U);
    if (rrc == 0) {
      fixed_buffers_registered_ = true;
    }
  }
  return 0;
}

void NpuPrefillStream::DestroyIoUring() {
  if (ring_initialized_) {
    // Drain any stray in-flight CQEs cleanly before teardown.
    while (in_flight_ > 0) {
      uint32_t ci = 0, ss = 0;
      int32_t res = 0;
      uint64_t waits = 0;
      if (ReapColdCqe(true, &ci, &ss, &res, &waits) < 0) break;
    }
    if (fixed_buffers_registered_) {
      io_uring_unregister_buffers(ring_.get());
      fixed_buffers_registered_ = false;
    }
    io_uring_queue_exit(ring_.get());
    ring_initialized_ = false;
  }
  in_flight_ = 0;
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
}

int NpuPrefillStream::OpenNc16(const std::string& nc16_path,
                               const PrefillStreamConfig& config) {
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
  if (toc_bytes > 0) {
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
  }
  ::close(rfd);

  PrefillStreamConfig eff = config;
  eff.n_moe_layers = hdr.n_moe_layers;
  eff.n_experts = hdr.n_experts;
  return InitWithDescriptors(descs, nc16_path, eff);
}

int NpuPrefillStream::InitWithDescriptors(
    const std::vector<nc16_expert_desc_t>& descs,
    const std::string& backing_path, const PrefillStreamConfig& config) {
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

  uint32_t max_slab = 0;
  for (const auto& d : descs) {
    if (d.moe_idx >= cfg_.n_moe_layers || d.expert_idx >= cfg_.n_experts) {
      continue;
    }
    const size_t idx =
        static_cast<size_t>(d.moe_idx) * cfg_.n_experts + d.expert_idx;
    expert_descs_[idx] = d;
    expert_desc_valid_[idx] = 1U;
    max_slab = std::max(max_slab, d.slab_bytes);
  }
  max_slab_bytes_ = max_slab;

  // Size the dedicated double-buffered staging ring strictly <= 128 MiB.
  uint64_t slot_b = cfg_.slot_bytes;
  if (slot_b == 0) {
    slot_b = (max_slab > 0) ? nc16_align_up(max_slab, kNc16Alignment)
                            : (3584ULL * 1024ULL);  // 3.5 MiB default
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

void NpuPrefillStream::Close() {
  DestroyIoUring();
  staging_.Release();
  expert_descs_.clear();
  expert_desc_valid_.clear();
  max_slab_bytes_ = 0;
  initialized_ = false;
}

const nc16_expert_desc_t* NpuPrefillStream::ExpertDesc(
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

int NpuPrefillStream::BuildLayerPlan(uint32_t layer_id, const int32_t* topk_ids,
                                     const float* topk_weights,
                                     uint32_t batch_tokens, uint32_t topk,
                                     const uint8_t* resident_mask,
                                     LayerPrefillPlan* out_plan) const {
  if (!initialized_ || out_plan == nullptr || topk_ids == nullptr) {
    return -EINVAL;
  }
  if (layer_id >= cfg_.n_moe_layers || topk == 0 || topk > 255) {
    return -EINVAL;
  }

  LayerPrefillPlan& plan = *out_plan;
  plan.layer_id = layer_id;
  plan.batch_tokens = batch_tokens;
  plan.topk = topk;
  plan.resident_experts.clear();
  plan.cold_experts.clear();

  const uint32_t E = cfg_.n_experts;
  const size_t total_pairs = static_cast<size_t>(batch_tokens) * topk;

  // Pass 1: exact per-expert bucket counts across all B prompt tokens.
  std::vector<uint32_t> counts(E, 0U);
  for (size_t i = 0; i < total_pairs; ++i) {
    const int32_t eid = topk_ids[i];
    if (eid < 0 || static_cast<uint32_t>(eid) >= E) return -EINVAL;
    counts[static_cast<uint32_t>(eid)]++;
  }

  // Pass 2: compute contiguous CSR offsets for active experts only (|U_l| <= E),
  // separating resident (scheduled first) from cold (sorted by ascending file_offset).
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

    if (counts[e] == 0U) {
      // Exact union skipping: untouched cold experts are NEVER read from NVMe!
      const bool is_res = (resident_mask != nullptr && resident_mask[e] != 0U);
      if (!is_res) {
        skipped_bytes += sbytes;
      }
      continue;
    }

    active_union++;
    LayerActiveExpert ae;
    ae.expert_id = e;
    ae.bucket_offset = cur_off;
    ae.bucket_count = counts[e];
    ae.file_offset = foff;
    ae.slab_bytes = sbytes;
    ae.is_resident =
        (resident_mask != nullptr && resident_mask[e] != 0U) ? 1U : 0U;
    write_cursor[e] = cur_off;
    cur_off += counts[e];

    if (ae.is_resident) {
      plan.resident_experts.push_back(ae);
    } else {
      cold_bytes += sbytes;
      plan.cold_experts.push_back(ae);
    }
  }

  // Sort cold active experts by strictly ascending file_offset (LBA order)
  // to maximize sequential SN5000S NVMe bandwidth. Tie-break by expert_id.
  std::sort(plan.cold_experts.begin(), plan.cold_experts.end(),
            [](const LayerActiveExpert& a, const LayerActiveExpert& b) {
              if (a.file_offset != b.file_offset) {
                return a.file_offset < b.file_offset;
              }
              return a.expert_id < b.expert_id;
            });

  // Pass 3: scatter (token_idx, router_slot, weight) into contiguous buckets
  // in ascending token order (and ascending slot order within each token).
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

int NpuPrefillStream::BuildLayerPlan(uint32_t layer_id, const int32_t* topk_ids,
                                     const float* topk_weights,
                                     uint32_t batch_tokens, uint32_t topk,
                                     const UnifiedExpertCache* decode_cache,
                                     LayerPrefillPlan* out_plan) const {
  if (decode_cache == nullptr) {
    return BuildLayerPlan(layer_id, topk_ids, topk_weights, batch_tokens, topk,
                          static_cast<const uint8_t*>(nullptr), out_plan);
  }
  // Strictly read-only query against the decode cache (IsResident only -> 0 evictions!).
  std::vector<uint8_t> mask(cfg_.n_experts, 0U);
  const int32_t base_item =
      static_cast<int32_t>(layer_id * cfg_.n_experts);
  for (uint32_t e = 0; e < cfg_.n_experts; ++e) {
    mask[e] = decode_cache->IsResident(base_item + static_cast<int32_t>(e)) ? 1U : 0U;
  }
  return BuildLayerPlan(layer_id, topk_ids, topk_weights, batch_tokens, topk,
                        mask.data(), out_plan);
}

int NpuPrefillStream::SubmitColdSqe(uint32_t cold_idx, uint32_t staging_slot,
                                    const LayerActiveExpert& exp) {
  if (!ring_initialized_ || fd_ < 0) return -EINVAL;
  uint8_t* dst = staging_.SlotPtr(staging_slot);
  if (dst == nullptr || exp.slab_bytes == 0 ||
      exp.slab_bytes > staging_.SlotBytes()) {
    return -EINVAL;
  }
  if (cfg_.use_o_direct) {
    if (!IsAligned4K(exp.file_offset) || !IsAligned4K(exp.slab_bytes) ||
        !IsPtrAligned4K(dst)) {
      return -EINVAL;
    }
  }

  io_uring_sqe* sqe = io_uring_get_sqe(ring_.get());
  if (sqe == nullptr) {
    int s = io_uring_submit(ring_.get());
    if (s < 0) return s;
    sqe = io_uring_get_sqe(ring_.get());
    if (sqe == nullptr) return -EAGAIN;
  }

  if (fixed_buffers_registered_) {
    io_uring_prep_read_fixed(sqe, fd_, dst, exp.slab_bytes, exp.file_offset, 0);
  } else {
    io_uring_prep_read(sqe, fd_, dst, exp.slab_bytes, exp.file_offset);
  }
  io_uring_sqe_set_data64(sqe, PackCqeTag(cold_idx, staging_slot));
  in_flight_++;
  return 0;
}

int NpuPrefillStream::ReapColdCqe(bool blocking, uint32_t* out_cold_idx,
                                  uint32_t* out_staging_slot, int32_t* out_res,
                                  uint64_t* wait_cqe_calls) {
  io_uring_cqe* cqe = nullptr;
  int rc = 0;
  if (blocking) {
    if (wait_cqe_calls) (*wait_cqe_calls)++;
    rc = io_uring_wait_cqe(ring_.get(), &cqe);
  } else {
    rc = io_uring_peek_cqe(ring_.get(), &cqe);
  }
  if (rc < 0) return rc;

  const uint64_t tag = io_uring_cqe_get_data64(cqe);
  const int32_t res = cqe->res;
  io_uring_cqe_seen(ring_.get(), cqe);
  if (in_flight_ > 0) in_flight_--;

  UnpackCqeTag(tag, out_cold_idx, out_staging_slot);
  *out_res = res;
  return 0;
}

bool NpuPrefillStream::VerifySlabHeader(const uint8_t* slab_ptr,
                                        uint32_t layer_id,
                                        uint32_t expert_id) const {
  if (slab_ptr == nullptr) return false;
  nc16_expert_slab_hdr_t shdr{};
  std::memcpy(&shdr, slab_ptr, sizeof(shdr));
  return shdr.magic == NC16_SLAB_MAGIC && shdr.moe_idx == layer_id &&
         shdr.expert_idx == expert_id;
}

int NpuPrefillStream::ExecuteLayer(const LayerPrefillPlan& plan,
                                   const float* x_in, uint32_t dim,
                                   const void* const* resident_slab_ptrs,
                                   const ExpertComputeFn& compute_fn,
                                   float* y_out, PrefillRunStats* out_stats) {
  if (!initialized_ || x_in == nullptr || y_out == nullptr || !compute_fn ||
      dim == 0) {
    return -EINVAL;
  }

  const auto t_wall0 = Clock::now();
  PrefillRunStats stats{};
  stats.active_experts = plan.active_union_size;
  stats.resident_experts = plan.resident_count;
  stats.cold_experts = plan.cold_count;
  stats.skipped_experts = plan.skipped_count;
  stats.skipped_bytes = plan.skipped_bytes;
  stats.staging_ring_bytes = staging_.TotalBytes();
  stats.resident_first_ok = 1;
  stats.ascending_offset_ok = 1;

  // Verify cold_experts are strictly non-decreasing in file_offset.
  for (size_t i = 1; i < plan.cold_experts.size(); ++i) {
    if (plan.cold_experts[i].file_offset < plan.cold_experts[i - 1].file_offset) {
      stats.ascending_offset_ok = 0;
      break;
    }
  }

  // Slot-ordered FP32 staging buffer [B, K, dim] guarantees 0-ULP bit-identical
  // deterministic reduction regardless of resident-first ordering or CQE arrival order.
  const size_t total_pairs =
      static_cast<size_t>(plan.batch_tokens) * plan.topk;
  std::vector<float> slot_outputs(total_pairs * dim, 0.0f);

  // Max bucket size for reusable contiguous gather/output scratch buffers.
  uint32_t max_bucket = 0;
  for (const auto& e : plan.resident_experts) {
    max_bucket = std::max(max_bucket, e.bucket_count);
  }
  for (const auto& e : plan.cold_experts) {
    max_bucket = std::max(max_bucket, e.bucket_count);
  }
  std::vector<float> x_bucket(static_cast<size_t>(max_bucket) * dim);
  std::vector<float> y_bucket(static_cast<size_t>(max_bucket) * dim);

  auto run_expert_bucket = [&](const LayerActiveExpert& ae,
                               const uint8_t* slab_ptr, bool is_res) {
    const uint32_t m = ae.bucket_count;
    const uint32_t off = ae.bucket_offset;
    const auto tc0 = Clock::now();
    // Contiguous gather X_bucket[0..m-1] from token activations.
    for (uint32_t i = 0; i < m; ++i) {
      const uint32_t tok = static_cast<uint32_t>(plan.bucket_tokens[off + i]);
      std::memcpy(x_bucket.data() + static_cast<size_t>(i) * dim,
                  x_in + static_cast<size_t>(tok) * dim,
                  static_cast<size_t>(dim) * sizeof(float));
    }
    compute_fn(plan.layer_id, ae.expert_id, slab_ptr, ae.slab_bytes, is_res,
               x_bucket.data(), m, dim, y_bucket.data());
    const auto tc1 = Clock::now();
    stats.compute_sec += std::chrono::duration<double>(tc1 - tc0).count();

    // Scatter into deterministic [tok, slot] lane (order-independent!).
    const auto ts0 = Clock::now();
    for (uint32_t i = 0; i < m; ++i) {
      const size_t tok = static_cast<size_t>(plan.bucket_tokens[off + i]);
      const size_t slot = static_cast<size_t>(plan.bucket_slots[off + i]);
      std::memcpy(slot_outputs.data() + (tok * plan.topk + slot) * dim,
                  y_bucket.data() + static_cast<size_t>(i) * dim,
                  static_cast<size_t>(dim) * sizeof(float));
    }
    const auto ts1 = Clock::now();
    stats.scatter_sec += std::chrono::duration<double>(ts1 - ts0).count();
  };

  // Phase 1: Immediately kick off QD=16 O_DIRECT io_uring reads for cold experts
  // in ascending file_offset order BEFORE running resident compute!
  const bool do_nvme = HasBackingFile() && !plan.cold_experts.empty();
  std::deque<uint32_t> free_slots;
  uint32_t next_cold = 0;
  const uint32_t total_cold = static_cast<uint32_t>(plan.cold_experts.size());
  uint32_t max_in_flight = 0;

  if (do_nvme) {
    const uint32_t n_slots = staging_.NumSlots();
    for (uint32_t s = 0; s < n_slots; ++s) free_slots.push_back(s);
    max_in_flight = std::min(cfg_.queue_depth, n_slots);

    uint32_t queued = 0;
    while (next_cold < total_cold && in_flight_ < max_in_flight &&
           !free_slots.empty()) {
      const uint32_t slot = free_slots.front();
      free_slots.pop_front();
      int rc = SubmitColdSqe(next_cold, slot, plan.cold_experts[next_cold]);
      if (rc < 0) {
        stats.io_errors++;
        return rc;
      }
      next_cold++;
      queued++;
    }
    if (queued > 0) {
      int s = io_uring_submit(ring_.get());
      if (s < 0) {
        stats.io_errors++;
        return s;
      }
    }
  }

  // Phase 2: Execute ALL resident experts FIRST while NVMe streams cold slabs behind them!
  bool any_cold_computed = false;
  for (const auto& re : plan.resident_experts) {
    if (any_cold_computed) stats.resident_first_ok = 0;
    const uint8_t* ptr = nullptr;
    if (resident_slab_ptrs != nullptr) {
      ptr = static_cast<const uint8_t*>(resident_slab_ptrs[re.expert_id]);
    }
    run_expert_bucket(re, ptr, true);
  }

  // Phase 3: Pipelined cold-expert drain + compute + staging-slot recycle.
  if (do_nvme) {
    std::vector<std::pair<uint32_t, uint32_t>> ready_batch;
    ready_batch.reserve(max_in_flight);

    while (in_flight_ > 0 || next_cold < total_cold) {
      ready_batch.clear();
      // Strictly event-driven blocking wait for at least 1 completion (0 busy-spin).
      uint32_t c_idx = 0, s_slot = 0;
      int32_t res = 0;
      const auto tw0 = Clock::now();
      int rc = ReapColdCqe(true, &c_idx, &s_slot, &res, &stats.wait_cqe_calls);
      const auto tw1 = Clock::now();
      stats.io_wait_sec += std::chrono::duration<double>(tw1 - tw0).count();
      if (rc < 0) {
        stats.io_errors++;
        return rc;
      }
      if (res != static_cast<int32_t>(plan.cold_experts[c_idx].slab_bytes)) {
        stats.io_errors++;
        return res < 0 ? res : -EIO;
      }
      stats.cold_bytes_read += static_cast<uint64_t>(res);
      ready_batch.emplace_back(c_idx, s_slot);

      // Non-blockingly drain any additional ready CQEs.
      while (in_flight_ > 0) {
        uint32_t c2 = 0, s2 = 0;
        int32_t r2 = 0;
        if (ReapColdCqe(false, &c2, &s2, &r2, &stats.wait_cqe_calls) != 0) {
          break;
        }
        if (r2 != static_cast<int32_t>(plan.cold_experts[c2].slab_bytes)) {
          stats.io_errors++;
          return r2 < 0 ? r2 : -EIO;
        }
        stats.cold_bytes_read += static_cast<uint64_t>(r2);
        ready_batch.emplace_back(c2, s2);
      }

      // Compute on each completed cold expert, immediately recycle its staging
      // slot, and top up io_uring to keep QD=16 saturated!
      for (const auto& [cold_i, slot] : ready_batch) {
        const LayerActiveExpert& ce = plan.cold_experts[cold_i];
        const uint8_t* slab_ptr = staging_.SlotPtr(slot);
        if (cfg_.verify_slab_magic) {
          if (!VerifySlabHeader(slab_ptr, plan.layer_id, ce.expert_id)) {
            stats.io_errors++;
            return -EBADMSG;
          }
          stats.slab_magic_verified++;
        }
        any_cold_computed = true;
        run_expert_bucket(ce, slab_ptr, false);
        free_slots.push_back(slot);

        // Immediately submit next cold read as soon as a staging slot frees!
        uint32_t newly_queued = 0;
        while (next_cold < total_cold && in_flight_ < max_in_flight &&
               !free_slots.empty()) {
          const uint32_t nslot = free_slots.front();
          free_slots.pop_front();
          int src = SubmitColdSqe(next_cold, nslot, plan.cold_experts[next_cold]);
          if (src < 0) {
            stats.io_errors++;
            return src;
          }
          next_cold++;
          newly_queued++;
        }
        if (newly_queued > 0) {
          int s = io_uring_submit(ring_.get());
          if (s < 0) {
            stats.io_errors++;
            return s;
          }
        }
      }
    }
  } else {
    // Compute-only / no-NVMe unit test mode: execute cold experts after resident experts.
    for (const auto& ce : plan.cold_experts) {
      any_cold_computed = true;
      run_expert_bucket(ce, nullptr, false);
    }
  }

  // Phase 4: Exact deterministic router-slot FP32 reduction (k = 0..K-1).
  const auto tr0 = Clock::now();
  std::vector<float> dense_weights(total_pairs, 0.0f);
  for (size_t i = 0; i < total_pairs; ++i) {
    const size_t tok = static_cast<size_t>(plan.bucket_tokens[i]);
    const size_t slot = static_cast<size_t>(plan.bucket_slots[i]);
    dense_weights[tok * plan.topk + slot] = plan.bucket_weights[i];
  }
  ReduceSlotsDeterministicFp32(slot_outputs.data(), dense_weights.data(),
                               plan.batch_tokens, plan.topk, dim, y_out);
  const auto tr1 = Clock::now();
  stats.scatter_sec += std::chrono::duration<double>(tr1 - tr0).count();

  const auto t_wall1 = Clock::now();
  stats.wall_sec = std::chrono::duration<double>(t_wall1 - t_wall0).count();
  if (stats.wall_sec > 0.0 && stats.cold_bytes_read > 0) {
    stats.cold_gbps =
        (static_cast<double>(stats.cold_bytes_read) / 1e9) / stats.wall_sec;
  }
  if (out_stats) *out_stats = stats;
  return 0;
}

int NpuPrefillStream::StreamColdLayer(const LayerPrefillPlan& plan,
                                      PrefillRunStats* out_stats) {
  if (!initialized_ || !HasBackingFile()) return -EINVAL;

  const auto t0 = Clock::now();
  PrefillRunStats stats{};
  stats.active_experts = plan.active_union_size;
  stats.resident_experts = plan.resident_count;
  stats.cold_experts = plan.cold_count;
  stats.skipped_experts = plan.skipped_count;
  stats.skipped_bytes = plan.skipped_bytes;
  stats.staging_ring_bytes = staging_.TotalBytes();
  stats.resident_first_ok = 1;
  stats.ascending_offset_ok = 1;

  for (size_t i = 1; i < plan.cold_experts.size(); ++i) {
    if (plan.cold_experts[i].file_offset < plan.cold_experts[i - 1].file_offset) {
      stats.ascending_offset_ok = 0;
      break;
    }
  }

  const uint32_t total_cold = static_cast<uint32_t>(plan.cold_experts.size());
  if (total_cold == 0) {
    stats.wall_sec =
        std::chrono::duration<double>(Clock::now() - t0).count();
    if (out_stats) *out_stats = stats;
    return 0;
  }

  const uint32_t n_slots = staging_.NumSlots();
  const uint32_t max_in_flight = std::min(cfg_.queue_depth, n_slots);
  std::deque<uint32_t> free_slots;
  for (uint32_t s = 0; s < n_slots; ++s) free_slots.push_back(s);

  uint32_t next_cold = 0;
  auto top_up = [&]() -> int {
    uint32_t queued = 0;
    while (next_cold < total_cold && in_flight_ < max_in_flight &&
           !free_slots.empty()) {
      const uint32_t slot = free_slots.front();
      free_slots.pop_front();
      int rc = SubmitColdSqe(next_cold, slot, plan.cold_experts[next_cold]);
      if (rc < 0) return rc;
      next_cold++;
      queued++;
    }
    if (queued > 0) {
      int s = io_uring_submit(ring_.get());
      if (s < 0) return s;
    }
    return 0;
  };

  int rc = top_up();
  if (rc < 0) {
    stats.io_errors++;
    return rc;
  }

  while (in_flight_ > 0 || next_cold < total_cold) {
    uint32_t c_idx = 0, s_slot = 0;
    int32_t res = 0;
    const auto tw0 = Clock::now();
    rc = ReapColdCqe(true, &c_idx, &s_slot, &res, &stats.wait_cqe_calls);
    const auto tw1 = Clock::now();
    stats.io_wait_sec += std::chrono::duration<double>(tw1 - tw0).count();
    if (rc < 0) {
      stats.io_errors++;
      return rc;
    }
    if (res != static_cast<int32_t>(plan.cold_experts[c_idx].slab_bytes)) {
      stats.io_errors++;
      return res < 0 ? res : -EIO;
    }
    if (cfg_.verify_slab_magic) {
      if (!VerifySlabHeader(staging_.SlotPtr(s_slot), plan.layer_id,
                            plan.cold_experts[c_idx].expert_id)) {
        stats.io_errors++;
        return -EBADMSG;
      }
      stats.slab_magic_verified++;
    }
    stats.cold_bytes_read += static_cast<uint64_t>(res);
    free_slots.push_back(s_slot);

    // Non-blockingly reap any additional completed CQEs before refilling SQ.
    while (in_flight_ > 0) {
      uint32_t c2 = 0, s2 = 0;
      int32_t r2 = 0;
      if (ReapColdCqe(false, &c2, &s2, &r2, &stats.wait_cqe_calls) != 0) {
        break;
      }
      if (r2 != static_cast<int32_t>(plan.cold_experts[c2].slab_bytes)) {
        stats.io_errors++;
        return r2 < 0 ? r2 : -EIO;
      }
      if (cfg_.verify_slab_magic) {
        if (!VerifySlabHeader(staging_.SlotPtr(s2), plan.layer_id,
                              plan.cold_experts[c2].expert_id)) {
          stats.io_errors++;
          return -EBADMSG;
        }
        stats.slab_magic_verified++;
      }
      stats.cold_bytes_read += static_cast<uint64_t>(r2);
      free_slots.push_back(s2);
    }

    rc = top_up();
    if (rc < 0) {
      stats.io_errors++;
      return rc;
    }
  }

  const auto t1 = Clock::now();
  stats.wall_sec = std::chrono::duration<double>(t1 - t0).count();
  if (stats.wall_sec > 0.0) {
    stats.cold_gbps =
        (static_cast<double>(stats.cold_bytes_read) / 1e9) / stats.wall_sec;
  }
  if (out_stats) *out_stats = stats;
  return 0;
}

int NpuPrefillStream::StreamColdPrompt(const int32_t* topk_ids_all_layers,
                                       uint32_t n_layers, uint32_t batch_tokens,
                                       uint32_t topk,
                                       const uint8_t* resident_mask_all_layers,
                                       PrefillRunStats* out_stats) {
  if (!initialized_ || !HasBackingFile() || topk_ids_all_layers == nullptr ||
      n_layers == 0 || n_layers > cfg_.n_moe_layers) {
    return -EINVAL;
  }

  const auto t0 = Clock::now();
  PrefillRunStats agg{};
  agg.staging_ring_bytes = staging_.TotalBytes();
  agg.resident_first_ok = 1;
  agg.ascending_offset_ok = 1;

  LayerPrefillPlan plan;
  const size_t ids_stride = static_cast<size_t>(batch_tokens) * topk;
  for (uint32_t l = 0; l < n_layers; ++l) {
    const uint8_t* rmask =
        (resident_mask_all_layers != nullptr)
            ? (resident_mask_all_layers + static_cast<size_t>(l) * cfg_.n_experts)
            : nullptr;
    int rc = BuildLayerPlan(l, topk_ids_all_layers + static_cast<size_t>(l) * ids_stride,
                            nullptr, batch_tokens, topk, rmask, &plan);
    if (rc < 0) return rc;

    PrefillRunStats ls{};
    rc = StreamColdLayer(plan, &ls);
    if (rc < 0) return rc;

    agg.active_experts += ls.active_experts;
    agg.resident_experts += ls.resident_experts;
    agg.cold_experts += ls.cold_experts;
    agg.skipped_experts += ls.skipped_experts;
    agg.cold_bytes_read += ls.cold_bytes_read;
    agg.skipped_bytes += ls.skipped_bytes;
    agg.wait_cqe_calls += ls.wait_cqe_calls;
    agg.io_errors += ls.io_errors;
    agg.slab_magic_verified += ls.slab_magic_verified;
    agg.io_wait_sec += ls.io_wait_sec;
    agg.resident_first_ok &= ls.resident_first_ok;
    agg.ascending_offset_ok &= ls.ascending_offset_ok;
  }

  const auto t1 = Clock::now();
  agg.wall_sec = std::chrono::duration<double>(t1 - t0).count();
  if (agg.wall_sec > 0.0) {
    agg.cold_gbps =
        (static_cast<double>(agg.cold_bytes_read) / 1e9) / agg.wall_sec;
  }
  if (out_stats) *out_stats = agg;
  return 0;
}

void NpuPrefillStream::ReduceSlotsDeterministicFp32(const float* slot_outputs,
                                                    const float* topk_weights,
                                                    uint32_t batch_tokens,
                                                    uint32_t topk, uint32_t dim,
                                                    float* y_out) {
  if (batch_tokens == 0 || topk == 0 || dim == 0 || slot_outputs == nullptr ||
      topk_weights == nullptr || y_out == nullptr) {
    return;
  }
  ReduceSlotsExactImpl(slot_outputs, topk_weights, batch_tokens, topk, dim,
                       y_out);
}

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
__attribute__((optimize("fp-contract=off")))
#endif
void NpuPrefillStream::NaiveTokenMajorReference(
    uint32_t layer_id, const int32_t* topk_ids, const float* topk_weights,
    uint32_t batch_tokens, uint32_t topk, const float* x_in, uint32_t dim,
    const ExpertComputeFn& compute_fn, float* y_out) {
  std::vector<float> y_tmp(dim, 0.0f);
  for (uint32_t t = 0; t < batch_tokens; ++t) {
    float* dst = y_out + static_cast<size_t>(t) * dim;
    std::memset(dst, 0, static_cast<size_t>(dim) * sizeof(float));
    const float* xt = x_in + static_cast<size_t>(t) * dim;
    for (uint32_t k = 0; k < topk; ++k) {
      const uint32_t eid =
          static_cast<uint32_t>(topk_ids[static_cast<size_t>(t) * topk + k]);
      const float wk = topk_weights[static_cast<size_t>(t) * topk + k];
      compute_fn(layer_id, eid, nullptr, 0U, false, xt, 1U, dim, y_tmp.data());
      for (uint32_t d = 0; d < dim; ++d) {
        const float prod = wk * y_tmp[d];
        dst[d] = dst[d] + prod;
      }
    }
  }
}

}  // namespace nc16

// ============================================================================
// Pure C ABI Implementation
// ============================================================================

extern "C" {

void* nc16_prefill_stream_open_nc16(const char* nc16_path, uint32_t queue_depth,
                                    uint32_t staging_slots,
                                    uint64_t max_staging_bytes,
                                    int32_t use_o_direct,
                                    int32_t verify_slab_magic) {
  if (!nc16_path) return nullptr;
  auto* stream = new nc16::NpuPrefillStream();
  nc16::PrefillStreamConfig cfg;
  if (queue_depth > 0) cfg.queue_depth = queue_depth;
  if (staging_slots > 0) cfg.staging_slots = staging_slots;
  if (max_staging_bytes > 0) cfg.max_staging_bytes = max_staging_bytes;
  cfg.use_o_direct = (use_o_direct != 0);
  cfg.verify_slab_magic = (verify_slab_magic != 0);
  if (stream->OpenNc16(nc16_path, cfg) != 0) {
    delete stream;
    return nullptr;
  }
  return stream;
}

void* nc16_prefill_stream_create_synthetic(
    uint32_t n_layers, uint32_t n_experts, const uint64_t* file_offsets,
    const uint32_t* slab_bytes, const char* backing_path, uint32_t queue_depth,
    uint32_t staging_slots, uint64_t max_staging_bytes, int32_t use_o_direct) {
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
  auto* stream = new nc16::NpuPrefillStream();
  nc16::PrefillStreamConfig cfg;
  cfg.n_moe_layers = n_layers;
  cfg.n_experts = n_experts;
  if (queue_depth > 0) cfg.queue_depth = queue_depth;
  if (staging_slots > 0) cfg.staging_slots = staging_slots;
  if (max_staging_bytes > 0) cfg.max_staging_bytes = max_staging_bytes;
  cfg.use_o_direct = (use_o_direct != 0);
  std::string path = backing_path ? std::string(backing_path) : std::string();
  if (stream->InitWithDescriptors(descs, path, cfg) != 0) {
    delete stream;
    return nullptr;
  }
  return stream;
}

void nc16_prefill_stream_close(void* handle) {
  delete static_cast<nc16::NpuPrefillStream*>(handle);
}

int32_t nc16_prefill_stream_info(void* handle, uint32_t* out_n_layers,
                                 uint32_t* out_n_experts,
                                 uint32_t* out_max_slab_bytes,
                                 uint64_t* out_staging_bytes,
                                 uint32_t* out_staging_slots,
                                 int32_t* out_fixed_bufs) {
  auto* s = static_cast<nc16::NpuPrefillStream*>(handle);
  if (!s || !s->IsOpen()) return -EINVAL;
  if (out_n_layers) *out_n_layers = s->Config().n_moe_layers;
  if (out_n_experts) *out_n_experts = s->Config().n_experts;
  if (out_max_slab_bytes) *out_max_slab_bytes = s->MaxSlabBytes();
  if (out_staging_bytes) *out_staging_bytes = s->StagingRing().TotalBytes();
  if (out_staging_slots) *out_staging_slots = s->StagingRing().NumSlots();
  if (out_fixed_bufs) *out_fixed_bufs = s->FixedBuffersRegistered() ? 1 : 0;
  return 0;
}

int32_t nc16_prefill_stream_get_desc(void* handle, uint32_t layer_id,
                                     uint32_t expert_id,
                                     uint64_t* out_file_offset,
                                     uint32_t* out_slab_bytes) {
  auto* s = static_cast<nc16::NpuPrefillStream*>(handle);
  if (!s || !s->IsOpen()) return -EINVAL;
  const nc16_expert_desc_t* d = s->ExpertDesc(layer_id, expert_id);
  if (!d) return -ENOENT;
  if (out_file_offset) *out_file_offset = d->file_offset;
  if (out_slab_bytes) *out_slab_bytes = d->slab_bytes;
  return 0;
}

int32_t nc16_prefill_stream_plan_layer(
    void* handle, uint32_t layer_id, const int32_t* topk_ids,
    const float* topk_weights, uint32_t batch_tokens, uint32_t topk,
    const uint8_t* resident_mask, uint32_t* out_resident_ids,
    uint32_t* out_resident_bucket_off, uint32_t* out_resident_bucket_cnt,
    uint32_t* out_resident_count, uint32_t* out_cold_ids,
    uint64_t* out_cold_offsets, uint32_t* out_cold_slab_bytes,
    uint32_t* out_cold_bucket_off, uint32_t* out_cold_bucket_cnt,
    uint32_t* out_cold_count, int32_t* out_bucket_tokens,
    uint8_t* out_bucket_slots, float* out_bucket_weights,
    uint64_t* out_cold_bytes, uint64_t* out_skipped_bytes) {
  auto* s = static_cast<nc16::NpuPrefillStream*>(handle);
  if (!s || !s->IsOpen()) return -EINVAL;

  nc16::LayerPrefillPlan plan;
  int rc = s->BuildLayerPlan(layer_id, topk_ids, topk_weights, batch_tokens,
                             topk, resident_mask, &plan);
  if (rc != 0) return rc;

  if (out_resident_count) *out_resident_count = plan.resident_count;
  if (out_cold_count) *out_cold_count = plan.cold_count;
  if (out_cold_bytes) *out_cold_bytes = plan.cold_bytes;
  if (out_skipped_bytes) *out_skipped_bytes = plan.skipped_bytes;

  for (uint32_t i = 0; i < plan.resident_count; ++i) {
    if (out_resident_ids) out_resident_ids[i] = plan.resident_experts[i].expert_id;
    if (out_resident_bucket_off)
      out_resident_bucket_off[i] = plan.resident_experts[i].bucket_offset;
    if (out_resident_bucket_cnt)
      out_resident_bucket_cnt[i] = plan.resident_experts[i].bucket_count;
  }
  for (uint32_t i = 0; i < plan.cold_count; ++i) {
    if (out_cold_ids) out_cold_ids[i] = plan.cold_experts[i].expert_id;
    if (out_cold_offsets) out_cold_offsets[i] = plan.cold_experts[i].file_offset;
    if (out_cold_slab_bytes)
      out_cold_slab_bytes[i] = plan.cold_experts[i].slab_bytes;
    if (out_cold_bucket_off)
      out_cold_bucket_off[i] = plan.cold_experts[i].bucket_offset;
    if (out_cold_bucket_cnt)
      out_cold_bucket_cnt[i] = plan.cold_experts[i].bucket_count;
  }
  const size_t pairs = plan.bucket_tokens.size();
  if (out_bucket_tokens && pairs > 0) {
    std::memcpy(out_bucket_tokens, plan.bucket_tokens.data(),
                pairs * sizeof(int32_t));
  }
  if (out_bucket_slots && pairs > 0) {
    std::memcpy(out_bucket_slots, plan.bucket_slots.data(),
                pairs * sizeof(uint8_t));
  }
  if (out_bucket_weights && pairs > 0) {
    std::memcpy(out_bucket_weights, plan.bucket_weights.data(),
                pairs * sizeof(float));
  }
  return 0;
}

int32_t nc16_prefill_stream_execute_layer_cb(
    void* handle, uint32_t layer_id, const int32_t* topk_ids,
    const float* topk_weights, uint32_t batch_tokens, uint32_t topk,
    const uint8_t* resident_mask, const float* x_in, uint32_t dim,
    nc16_prefill_expert_cb_t cb, void* user_ctx, float* y_out,
    nc16_prefill_stats_c_t* out_stats) {
  auto* s = static_cast<nc16::NpuPrefillStream*>(handle);
  if (!s || !s->IsOpen() || !cb) return -EINVAL;

  nc16::LayerPrefillPlan plan;
  int rc = s->BuildLayerPlan(layer_id, topk_ids, topk_weights, batch_tokens,
                             topk, resident_mask, &plan);
  if (rc != 0) return rc;

  nc16::PrefillRunStats stats{};
  auto fn = [cb, user_ctx](uint32_t lid, uint32_t eid, const uint8_t* slab_ptr,
                           uint32_t slab_bytes, bool is_res,
                           const float* x_bucket, uint32_t bucket_len,
                           uint32_t d, float* y_bucket) {
    cb(lid, eid, slab_ptr, slab_bytes, is_res ? 1 : 0, x_bucket, bucket_len, d,
       y_bucket, user_ctx);
  };
  rc = s->ExecuteLayer(plan, x_in, dim, nullptr, fn, y_out, &stats);
  nc16::CopyStatsToC(stats, out_stats);
  return rc;
}

int32_t nc16_prefill_stream_bench_cold_layer(
    void* handle, uint32_t layer_id, const int32_t* topk_ids,
    uint32_t batch_tokens, uint32_t topk, const uint8_t* resident_mask,
    nc16_prefill_stats_c_t* out_stats) {
  auto* s = static_cast<nc16::NpuPrefillStream*>(handle);
  if (!s || !s->IsOpen()) return -EINVAL;

  nc16::LayerPrefillPlan plan;
  int rc = s->BuildLayerPlan(layer_id, topk_ids, nullptr, batch_tokens, topk,
                             resident_mask, &plan);
  if (rc != 0) return rc;

  nc16::PrefillRunStats stats{};
  rc = s->StreamColdLayer(plan, &stats);
  nc16::CopyStatsToC(stats, out_stats);
  return rc;
}

int32_t nc16_prefill_stream_bench_cold_prompt(
    void* handle, const int32_t* topk_ids_all_layers, uint32_t n_layers,
    uint32_t batch_tokens, uint32_t topk,
    const uint8_t* resident_mask_all_layers, nc16_prefill_stats_c_t* out_stats) {
  auto* s = static_cast<nc16::NpuPrefillStream*>(handle);
  if (!s || !s->IsOpen()) return -EINVAL;

  nc16::PrefillRunStats stats{};
  int rc = s->StreamColdPrompt(topk_ids_all_layers, n_layers, batch_tokens,
                               topk, resident_mask_all_layers, &stats);
  nc16::CopyStatsToC(stats, out_stats);
  return rc;
}

void nc16_prefill_stream_reduce_slots_fp32(const float* slot_outputs,
                                           const float* topk_weights,
                                           uint32_t batch_tokens, uint32_t topk,
                                           uint32_t dim, float* y_out) {
  nc16::NpuPrefillStream::ReduceSlotsDeterministicFp32(
      slot_outputs, topk_weights, batch_tokens, topk, dim, y_out);
}

int32_t nc16_prefill_stream_verify_parity(
    void* handle, uint32_t layer_id, const int32_t* topk_ids,
    const float* topk_weights, uint32_t batch_tokens, uint32_t topk,
    const uint8_t* resident_mask, const float* x_in, uint32_t dim,
    uint64_t* out_bit_mismatches, double* out_max_abs_diff,
    nc16_prefill_stats_c_t* out_stats) {
  auto* s = static_cast<nc16::NpuPrefillStream*>(handle);
  if (!s || !s->IsOpen() || !topk_ids || !topk_weights || !x_in || dim == 0) {
    return -EINVAL;
  }

  nc16::LayerPrefillPlan plan;
  int rc = s->BuildLayerPlan(layer_id, topk_ids, topk_weights, batch_tokens,
                             topk, resident_mask, &plan);
  if (rc != 0) return rc;

  const size_t n_elems = static_cast<size_t>(batch_tokens) * dim;
  std::vector<float> y_stream(n_elems, 0.0f);
  std::vector<float> y_naive(n_elems, 0.0f);

  nc16::PrefillRunStats stats{};
  rc = s->ExecuteLayer(plan, x_in, dim, nullptr, nc16::SyntheticExpertKernel,
                       y_stream.data(), &stats);
  if (rc != 0) return rc;

  nc16::NpuPrefillStream::NaiveTokenMajorReference(
      layer_id, topk_ids, topk_weights, batch_tokens, topk, x_in, dim,
      nc16::SyntheticExpertKernel, y_naive.data());

  uint64_t bit_mismatches = 0;
  double max_abs = 0.0;
  for (size_t i = 0; i < n_elems; ++i) {
    uint32_t b0 = 0, b1 = 0;
    std::memcpy(&b0, &y_stream[i], sizeof(uint32_t));
    std::memcpy(&b1, &y_naive[i], sizeof(uint32_t));
    if (b0 != b1) bit_mismatches++;
    const double d =
        std::fabs(static_cast<double>(y_stream[i]) - static_cast<double>(y_naive[i]));
    if (d > max_abs) max_abs = d;
  }

  if (out_bit_mismatches) *out_bit_mismatches = bit_mismatches;
  if (out_max_abs_diff) *out_max_abs_diff = max_abs;
  nc16::CopyStatsToC(stats, out_stats);
  return 0;
}

}  // extern "C"
