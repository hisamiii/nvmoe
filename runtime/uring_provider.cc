// Copyright 2026 NemoChonk-16G Contributors
// Event-driven io_uring O_DIRECT weight streaming provider.

#include "uring_provider.h"
#include "uring_issue_mode.h"

#include <errno.h>
#include <fcntl.h>
#include <liburing.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>
#include <cstring>

namespace nc16 {

namespace {

constexpr uint64_t kMaxFixedBufChunk = 1ULL << 30;  // 1 GiB Linux iovec cap

// Tag encoding: bit 63 marks speculative prefetch; bits 0..62 carry user_tag.
constexpr uint64_t kPrefetchTagBit = (1ULL << 63);

inline uint64_t EncodeSqeData(uint64_t user_tag, bool is_prefetch) {
  return (user_tag & ~kPrefetchTagBit) | (is_prefetch ? kPrefetchTagBit : 0ULL);
}

inline bool IsAligned4K(uint64_t v) { return (v & (kNc16Alignment - 1)) == 0; }
inline bool IsPtrAligned4K(const void* p) {
  return IsAligned4K(reinterpret_cast<uintptr_t>(p));
}
inline bool IsAligned512(uint64_t v) { return (v & 511ULL) == 0ULL; }
inline bool IsPtrAligned512(const void* p) {
  return IsAligned512(reinterpret_cast<uintptr_t>(p));
}

}  // namespace

int UringWeightProvider::ValidateSlabRequests(
    const std::vector<SlabReadRequest>& requests, bool use_o_direct,
    uint64_t alignment) {
  if (alignment == 0 || (alignment & (alignment - 1)) != 0) return -EINVAL;
  for (const auto& req : requests) {
    if (req.dst == nullptr || req.length == 0) return -EINVAL;
    // Reject offset+length overflow (uint64 wraparound).
    if (req.file_offset > UINT64_MAX - req.length) return -EINVAL;
    if (use_o_direct) {
      const uint64_t a = alignment;
      if ((req.file_offset & (a - 1)) != 0 ||
          (req.length & (a - 1)) != 0 ||
          (reinterpret_cast<uintptr_t>(req.dst) & (a - 1)) != 0) {
        return -EINVAL;
      }
    }
  }
  return 0;
}

// ============================================================================
// AlignedSlabPool
// ============================================================================

AlignedSlabPool::~AlignedSlabPool() { Release(); }

bool AlignedSlabPool::Allocate(uint32_t num_slots, uint64_t slot_bytes) {
  Release();
  if (num_slots == 0 || slot_bytes == 0) return false;
  const uint64_t aligned_slot = nc16_align_up(slot_bytes, kNc16Alignment);
  const uint64_t total = static_cast<uint64_t>(num_slots) * aligned_slot;
  void* ptr = nullptr;
  if (posix_memalign(&ptr, kNc16Alignment, total) != 0 || ptr == nullptr) {
    return false;
  }
  base_ = ptr;
  num_slots_ = num_slots;
  slot_bytes_ = aligned_slot;
  total_bytes_ = total;
  return true;
}

void AlignedSlabPool::Release() {
  if (base_ != nullptr) {
    free(base_);
    base_ = nullptr;
  }
  num_slots_ = 0;
  slot_bytes_ = 0;
  total_bytes_ = 0;
}

void* AlignedSlabPool::SlotPtr(uint32_t slot) const {
  if (base_ == nullptr || slot >= num_slots_) return nullptr;
  return static_cast<uint8_t*>(base_) + static_cast<uint64_t>(slot) * slot_bytes_;
}

// ============================================================================
// UringWeightProvider
// ============================================================================

UringWeightProvider::UringWeightProvider() : ring_(std::make_unique<io_uring>()) {}

UringWeightProvider::~UringWeightProvider() { Close(); }

int UringWeightProvider::InitRing() {
  if (ring_initialized_) return 0;
  uint32_t qd = std::clamp(config_.queue_depth, 8U, 256U);
  io_uring_params params;
  int rc = -EINVAL;
  using_defer_taskrun_ = false;

  if (config_.use_sqpoll) {
    std::memset(&params, 0, sizeof(params));
    params.flags = IORING_SETUP_SQPOLL;
    params.sq_thread_idle = 2000;
    rc = io_uring_queue_init_params(qd, ring_.get(), &params);
  }
  if (rc < 0 && config_.use_defer_taskrun) {
    // Best on WD PC SN5000S: SINGLE_ISSUER + DEFER_TASKRUN (+2.8% BW, -8.9% p95,
    // strictly event-driven, zero busy-spin). IORING_SETUP_TASKRUN_FLAG makes the
    // kernel set IORING_SQ_TASKRUN in sq.kflags whenever completed IRQs have
    // task_work pending so ReapReadyCompletions / io_uring_peek_cqe can harvest
    // completed prefetches immediately instead of staying blind until wait_cqe!
    std::memset(&params, 0, sizeof(params));
    params.flags = uring_setup_flags(
        IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN |
        IORING_SETUP_TASKRUN_FLAG);
    rc = io_uring_queue_init_params(qd, ring_.get(), &params);
    if (rc == 0) {
      using_defer_taskrun_ = (params.flags & IORING_SETUP_DEFER_TASKRUN) != 0;
    }
  }
  if (rc < 0) {
    std::memset(&params, 0, sizeof(params));
    params.flags = uring_setup_flags(
        IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_COOP_TASKRUN |
        IORING_SETUP_TASKRUN_FLAG);
    rc = io_uring_queue_init_params(qd, ring_.get(), &params);
  }
  if (rc < 0) {
    std::memset(&params, 0, sizeof(params));
    rc = io_uring_queue_init_params(qd, ring_.get(), &params);
  }
  if (rc < 0) return rc;
  ring_initialized_ = true;
  return 0;
}

void UringWeightProvider::DestroyRing() {
  if (!ring_initialized_) return;
  UnregisterPoolBuffers();
  if (fixed_file_registered_) {
    io_uring_unregister_files(ring_.get());
    fixed_file_registered_ = false;
  }
  io_uring_queue_exit(ring_.get());
  ring_initialized_ = false;
  using_defer_taskrun_ = false;
  in_flight_ = 0;
}

int UringWeightProvider::Open(const std::string& path,
                              const UringProviderConfig& config) {
  Close();
  config_ = config;
  config_.max_prefetch_per_layer = std::min(config_.max_prefetch_per_layer, 4U);

  int flags = O_RDONLY | O_CLOEXEC;
  if (config_.use_o_direct) {
    flags |= O_DIRECT;
  }
  fd_ = ::open(path.c_str(), flags);
  if (fd_ < 0 && config_.use_o_direct && (errno == EINVAL || errno == EOPNOTSUPP)) {
    // Filesystem does not support O_DIRECT; fail explicitly rather than hiding it
    // unless caller disabled O_DIRECT.
    return -errno;
  }
  if (fd_ < 0) {
    return -errno;
  }

  int rc = InitRing();
  if (rc < 0) {
    ::close(fd_);
    fd_ = -1;
    return rc;
  }

  if (config_.register_fixed_file) {
    if (io_uring_register_files(ring_.get(), &fd_, 1) == 0) {
      fixed_file_registered_ = true;
    }
  }

  if (config_.ring_slots > 0 && config_.ring_slot_bytes > 0) {
    if (!ring_pool_.Allocate(config_.ring_slots, config_.ring_slot_bytes)) {
      Close();
      return -ENOMEM;
    }
  }
  // 16 KiB aligned bounce buffer for O_DIRECT tok_embeddings row lookup.
  if (!embed_bounce_.Allocate(1, 16384)) {
    Close();
    return -ENOMEM;
  }

  stats_ = UringProviderStats{};
  return 0;
}

void UringWeightProvider::Close() {
  if (ring_initialized_ && in_flight_ > 0) {
    DrainCompletions(nullptr);
  }
  DestroyRing();
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
  ring_pool_.Release();
  embed_bounce_.Release();
}

int UringWeightProvider::RegisterPoolBuffer(void* base, uint64_t total_bytes) {
  if (!ring_initialized_ || base == nullptr || total_bytes == 0) return -EINVAL;
  if (!IsPtrAligned4K(base) || !IsAligned4K(total_bytes)) return -EINVAL;
  UnregisterPoolBuffers();

  std::vector<iovec> iovs;
  uint64_t off = 0;
  while (off < total_bytes) {
    uint64_t chunk = std::min(total_bytes - off, kMaxFixedBufChunk);
    iovec iv;
    iv.iov_base = static_cast<uint8_t*>(base) + off;
    iv.iov_len = static_cast<size_t>(chunk);
    iovs.push_back(iv);
    registered_chunks_.emplace_back(reinterpret_cast<uintptr_t>(iv.iov_base), chunk);
    off += chunk;
  }

  int rc = io_uring_register_buffers(ring_.get(), iovs.data(),
                                     static_cast<unsigned>(iovs.size()));
  if (rc < 0) {
    registered_chunks_.clear();
    return rc;
  }
  fixed_buffers_registered_ = true;
  return 0;
}

void UringWeightProvider::UnregisterPoolBuffers() {
  if (ring_initialized_ && fixed_buffers_registered_) {
    io_uring_unregister_buffers(ring_.get());
  }
  fixed_buffers_registered_ = false;
  registered_chunks_.clear();
}

void UringWeightProvider::RegisterKey(const std::string& key,
                                      uint64_t file_offset,
                                      uint64_t slab_bytes) {
  key_toc_[key] = {file_offset, slab_bytes};
}

bool UringWeightProvider::LookupKey(const std::string& key,
                                    uint64_t* out_offset,
                                    uint64_t* out_bytes) const {
  auto it = key_toc_.find(key);
  if (it == key_toc_.end()) return false;
  if (out_offset) *out_offset = it->second.first;
  if (out_bytes) *out_bytes = it->second.second;
  return true;
}

bool UringWeightProvider::QuerySupport(const std::string& scope) const {
  return scope == config_.scope;
}

int UringWeightProvider::Notify(ProviderSignal signal) {
  if (signal == ProviderSignal::kSuspend || signal == ProviderSignal::kLowMemory) {
    if (ring_initialized_ && in_flight_ > 0) {
      DrainCompletions(nullptr);
    }
  }
  return 0;
}

int UringWeightProvider::SubmitOneSqe(const SlabReadRequest& req) {
  if (req.dst == nullptr || req.length == 0) return -EINVAL;
  if (config_.use_o_direct) {
    // v7.nc16 aligns expert slabs and packed-arena slots to 512 B (NVMe LBA).
    if (!IsAligned512(req.file_offset) || !IsAligned512(req.length) ||
        !IsPtrAligned512(req.dst)) {
      return -EINVAL;
    }
  }

  io_uring_sqe* sqe = io_uring_get_sqe(ring_.get());
  if (sqe == nullptr) {
    // Submit current SQ batch and retry once.
    int s = io_uring_submit(ring_.get());
    if (s < 0) return s;
    sqe = io_uring_get_sqe(ring_.get());
    if (sqe == nullptr) return -EAGAIN;
  }

  int32_t fixed_idx = req.buf_index;
  if (fixed_idx < 0 && fixed_buffers_registered_) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(req.dst);
    for (size_t i = 0; i < registered_chunks_.size(); ++i) {
      if (addr >= registered_chunks_[i].first &&
          addr + req.length <=
              registered_chunks_[i].first + registered_chunks_[i].second) {
        fixed_idx = static_cast<int32_t>(i);
        break;
      }
    }
  }

  const int use_fd = fixed_file_registered_ ? 0 : fd_;
  if (fixed_idx >= 0 && fixed_buffers_registered_) {
    io_uring_prep_read_fixed(sqe, use_fd, req.dst, static_cast<unsigned>(req.length),
                             req.file_offset, fixed_idx);
  } else {
    io_uring_prep_read(sqe, use_fd, req.dst, static_cast<unsigned>(req.length),
                       req.file_offset);
  }
  if (fixed_file_registered_) {
    sqe->flags |= IOSQE_FIXED_FILE;
  }
  io_uring_sqe_set_data64(sqe, EncodeSqeData(req.user_tag, req.is_prefetch));
  in_flight_++;
  return 0;
}

void UringWeightProvider::ConsumeCqe(io_uring_cqe* cqe,
                                     SlabReadCompletion* out_cqe) {
  const uint64_t data = io_uring_cqe_get_data64(cqe);
  const bool is_prefetch = (data & kPrefetchTagBit) != 0;
  const uint64_t tag = data & ~kPrefetchTagBit;
  const int32_t res = cqe->res;
  io_uring_cqe_seen(ring_.get(), cqe);

  if (in_flight_ > 0) in_flight_--;
  if (res < 0) {
    stats_.io_errors++;
  } else {
    if (is_prefetch) {
      stats_.prefetch_reads++;
      stats_.prefetch_bytes += static_cast<uint64_t>(res);
    } else {
      stats_.demand_reads++;
      stats_.demand_bytes += static_cast<uint64_t>(res);
    }
  }

  if (out_cqe) {
    out_cqe->user_tag = tag;
    out_cqe->res = res;
    out_cqe->is_prefetch = is_prefetch;
  }
}

int UringWeightProvider::ReapOneCqe(bool blocking, SlabReadCompletion* out_cqe) {
  io_uring_cqe* cqe = nullptr;
  int rc = 0;
  if (blocking) {
    stats_.wait_cqe_calls++;
    rc = io_uring_wait_cqe(ring_.get(), &cqe);
  } else {
    rc = io_uring_peek_cqe(ring_.get(), &cqe);
  }
  if (rc < 0) return rc;
  ConsumeCqe(cqe, out_cqe);
  return 0;
}

int UringWeightProvider::SubmitAsync(
    const std::vector<SlabReadRequest>& requests,
    std::vector<SlabReadCompletion>* out_reaped) {
  if (!IsOpen()) return -EBADF;
  if (requests.empty()) return 0;
  if (ValidateSlabRequests(requests, config_.use_o_direct) != 0) {
    stats_.misaligned_rejected++;
    return -EINVAL;
  }

  for (const auto& req : requests) {
    if (in_flight_ >= config_.queue_depth) {
      // Flush any prepared SQEs to the kernel before blocking on CQEs!
      int sub = io_uring_submit(ring_.get());
      if (sub < 0) return sub;
    }
    while (in_flight_ >= config_.queue_depth) {
      SlabReadCompletion comp;
      int rc = ReapOneCqe(/*blocking=*/true, &comp);
      if (rc < 0) return rc;
      if (out_reaped) out_reaped->push_back(comp);
    }
    int rc = SubmitOneSqe(req);
    if (rc < 0) return rc;
  }
  int submitted = 0;
  if (in_flight_ > 0 &&
      (IO_URING_READ_ONCE(*ring_->sq.kflags) &
       (IORING_SQ_TASKRUN | IORING_SQ_CQ_OVERFLOW))) {
    submitted = io_uring_submit_and_get_events(ring_.get());
  } else {
    submitted = io_uring_submit(ring_.get());
  }
  if (submitted < 0) return submitted;
  if (out_reaped && in_flight_ > 0) {
    (void)ReapReadyCompletions(out_reaped);
  }
  return 0;
}

int UringWeightProvider::SubmitAsyncNonBlocking(
    const std::vector<SlabReadRequest>& requests,
    std::vector<SlabReadCompletion>* out_reaped) {
  if (!IsOpen()) return -EBADF;
  if (requests.empty()) return 0;
  if (ValidateSlabRequests(requests, config_.use_o_direct) != 0) {
    stats_.misaligned_rejected++;
    return -EINVAL;
  }
  if (in_flight_ > 0) {
    int rrc = ReapReadyCompletions(out_reaped);
    if (rrc < 0) return rrc;
  }
  const uint32_t qd = std::clamp(config_.queue_depth, 1u, 256u);
  uint32_t submitted = 0;
  for (const auto& req : requests) {
    if (in_flight_ >= qd) break;
    int rc = SubmitOneSqe(req);
    if (rc < 0) {
      if (submitted > 0) io_uring_submit(ring_.get());
      return (submitted > 0) ? static_cast<int>(submitted) : rc;
    }
    submitted++;
  }
  if (submitted > 0) {
    int s = io_uring_submit(ring_.get());
    if (s < 0) return s;
  }
  return static_cast<int>(submitted);
}

int UringWeightProvider::ReapReadyCompletions(
    std::vector<SlabReadCompletion>* out_completions) {
  if (!IsOpen()) return -EBADF;
  // Under IORING_SETUP_DEFER_TASKRUN, completed NVMe IRQs queue kernel
  // task_work and set IORING_SQ_TASKRUN in sq.kflags, but do NOT post CQEs to
  // the CQ ring until IORING_ENTER_GETEVENTS runs. Checking sq.kflags is a
  // zero-syscall userspace load when nothing is pending, and flushes all
  // completed CQEs in one non-blocking enter when task_work is ready.
  if (in_flight_ > 0 &&
      (IO_URING_READ_ONCE(*ring_->sq.kflags) &
       (IORING_SQ_TASKRUN | IORING_SQ_CQ_OVERFLOW))) {
    (void)io_uring_get_events(ring_.get());
  }
  int first_err = 0;
  io_uring_cqe* cqes[64];
  while (in_flight_ > 0) {
    const unsigned want = static_cast<unsigned>(
        std::min<uint32_t>(in_flight_, 64u));
    const unsigned got = io_uring_peek_batch_cqe(ring_.get(), cqes, want);
    if (got == 0) break;
    stats_.batch_reap_calls++;
    if (got > stats_.max_batch_reaped) stats_.max_batch_reaped = got;
    for (unsigned i = 0; i < got; ++i) {
      SlabReadCompletion comp;
      ConsumeCqe(cqes[i], &comp);
      if (comp.res < 0 && first_err == 0) first_err = comp.res;
      if (out_completions) out_completions->push_back(comp);
    }
  }
  return first_err;
}

int UringWeightProvider::WaitForTags(
    const uint64_t* tags, uint32_t n_tags,
    std::vector<SlabReadCompletion>* out_completions) {
  if (!IsOpen()) return -EBADF;
  if (n_tags == 0 || tags == nullptr) return 0;

  uint32_t remaining = n_tags;
  // Stack bitmap for up to 64 demand tags (K=1 MoE has <= 10 demand misses).
  uint64_t done_mask = 0;
  std::vector<uint8_t> done_vec;
  if (n_tags > 64u) done_vec.assign(n_tags, 0u);

  auto mark_tag = [&](uint64_t t) {
    for (uint32_t i = 0; i < n_tags; ++i) {
      const bool already = (n_tags <= 64u) ? (((done_mask >> i) & 1ULL) != 0ULL)
                                           : (done_vec[i] != 0u);
      if (!already && tags[i] == t) {
        if (n_tags <= 64u) {
          done_mask |= (1ULL << i);
        } else {
          done_vec[i] = 1u;
        }
        remaining--;
        return;
      }
    }
  };

  int first_err = 0;
  while (remaining > 0 && in_flight_ > 0) {
    bool reaped_any = false;
    while (in_flight_ > 0 && remaining > 0) {
      SlabReadCompletion comp;
      if (ReapOneCqe(/*blocking=*/false, &comp) < 0) break;
      reaped_any = true;
      if (comp.res < 0 && first_err == 0) first_err = comp.res;
      if (out_completions) out_completions->push_back(comp);
      mark_tag(comp.user_tag);
    }
    if (remaining == 0 || in_flight_ == 0) break;
    if (!reaped_any) {
      // Wait for at least 1 CQE (or remaining if all inflight are demand reads).
      const uint32_t wait_nr = (in_flight_ == remaining) ? remaining : 1u;
      io_uring_cqe* cqe = nullptr;
      int rc = 0;
      do {
        stats_.wait_cqe_calls++;
        rc = io_uring_wait_cqe_nr(ring_.get(), &cqe, wait_nr);
      } while (rc == -EINTR);
      if (rc < 0) return rc;
    }
  }
  return first_err;
}

int UringWeightProvider::WaitCompletions(
    uint32_t min_complete, std::vector<SlabReadCompletion>* out_completions) {
  if (!IsOpen()) return -EBADF;
  uint32_t target = std::min(min_complete, in_flight_);
  uint32_t reaped = 0;
  int first_err = 0;
  while (reaped < target) {
    // Non-blocking batched harvest first (0 syscalls when CQEs are ready).
    if (in_flight_ > 0) {
      std::vector<SlabReadCompletion> batch;
      int rrc = ReapReadyCompletions(&batch);
      if (rrc < 0 && first_err == 0) first_err = rrc;
      for (const auto& comp : batch) {
        if (comp.res < 0 && first_err == 0) first_err = comp.res;
        if (out_completions) out_completions->push_back(comp);
        reaped++;
      }
    }
    if (reaped >= target) break;

    // Single event-driven syscall waiting for the remaining CQEs (zero busy-spin).
    const uint32_t wait_nr = target - reaped;
    io_uring_cqe* cqe = nullptr;
    int rc = 0;
    do {
      stats_.wait_cqe_calls++;
      rc = io_uring_wait_cqe_nr(ring_.get(), &cqe, wait_nr);
    } while (rc == -EINTR);
    if (rc < 0) return rc;
    // Harvest the batch that woke us (plus any extra already-ready CQEs).
    if (in_flight_ > 0) {
      std::vector<SlabReadCompletion> batch;
      int rrc = ReapReadyCompletions(&batch);
      if (rrc < 0 && first_err == 0) first_err = rrc;
      for (const auto& comp : batch) {
        if (comp.res < 0 && first_err == 0) first_err = comp.res;
        if (out_completions) out_completions->push_back(comp);
        reaped++;
      }
    }
  }
  return first_err;
}

int UringWeightProvider::DrainCompletions(
    std::vector<SlabReadCompletion>* out_completions) {
  return WaitCompletions(in_flight_, out_completions);
}

int UringWeightProvider::ReadBatchBlocking(
    const std::vector<SlabReadRequest>& requests,
    std::vector<SlabReadCompletion>* out_completions) {
  if (!IsOpen()) return -EBADF;
  if (requests.empty()) return 0;
  if (ValidateSlabRequests(requests, config_.use_o_direct) != 0) {
    stats_.misaligned_rejected++;
    return -EINVAL;
  }

  const uint32_t qd = config_.queue_depth;
  // Fast path: entire batch fits in queue_depth -> 1 submit + 1 wait_cqe_nr!
  if (requests.size() <= qd && in_flight_ == 0) {
    for (const auto& r : requests) {
      int rc = SubmitOneSqe(r);
      if (rc < 0) return rc;
    }
    int s = io_uring_submit(ring_.get());
    if (s < 0) return s;
    return WaitCompletions(in_flight_, out_completions);
  }

  size_t next_idx = 0;
  int first_err = 0;

  while (next_idx < requests.size() || in_flight_ > 0) {
    uint32_t submitted_this_round = 0;
    while (next_idx < requests.size() && in_flight_ < qd) {
      int rc = SubmitOneSqe(requests[next_idx]);
      if (rc < 0) return rc;
      next_idx++;
      submitted_this_round++;
    }
    if (submitted_this_round > 0) {
      int s = io_uring_submit(ring_.get());
      if (s < 0) return s;
    }

    if (in_flight_ > 0) {
      // Batch CQE reaping while more requests remain: waiting for a small
      // group (<= qd/8) cuts wait_cqe syscalls ~8x while keeping the NVMe
      // queue nearly full; drain everything once the tail is submitted.
      const uint32_t batch_want = std::max<uint32_t>(1u, qd / 8u);
      const uint32_t want = (next_idx >= requests.size())
                                ? in_flight_
                                : std::min<uint32_t>(batch_want, in_flight_);
      int rc = WaitCompletions(want, out_completions);
      if (rc < 0 && first_err == 0) first_err = rc;
    }
  }
  return first_err;
}

int UringWeightProvider::ReadBatchCoalescedBlocking(
    const std::vector<SlabReadRequest>& requests, uint64_t max_extent_bytes,
    uint32_t* out_coalesced_ops,
    std::vector<SlabReadCompletion>* out_completions) {
  if (!IsOpen()) return -EBADF;
  if (requests.empty()) {
    if (out_coalesced_ops) *out_coalesced_ops = 0;
    return 0;
  }
  const uint64_t max_ext =
      (max_extent_bytes == 0) ? (8ULL * 1024ULL * 1024ULL) : max_extent_bytes;

  // Sort indices by strictly ascending file_offset for sequential NVMe access.
  std::vector<size_t> order(requests.size());
  for (size_t i = 0; i < requests.size(); ++i) order[i] = i;
  std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
    return requests[a].file_offset < requests[b].file_offset;
  });

  std::vector<SlabReadRequest> merged;
  merged.reserve(requests.size());
  for (size_t idx : order) {
    const SlabReadRequest& r = requests[idx];
    if (!merged.empty()) {
      SlabReadRequest& prev = merged.back();
      const bool file_contig = (prev.file_offset + prev.length == r.file_offset);
      const bool dst_contig =
          (static_cast<uint8_t*>(prev.dst) + prev.length ==
           static_cast<uint8_t*>(r.dst));
      if (file_contig && dst_contig && prev.buf_index == r.buf_index &&
          prev.is_prefetch == r.is_prefetch &&
          prev.length + r.length <= max_ext) {
        prev.length += r.length;
        continue;
      }
    }
    merged.push_back(r);
  }
  if (out_coalesced_ops) *out_coalesced_ops = static_cast<uint32_t>(merged.size());
  return ReadBatchBlocking(merged, out_completions);
}

int UringWeightProvider::Gather(
    const std::string& scope, void* target_buffer, uint64_t target_buffer_bytes,
    const std::vector<std::pair<std::string, ParameterSpan>>& items) {
  if (!QuerySupport(scope)) return -ENOENT;
  if (!IsOpen()) return -EBADF;
  if (items.empty()) return 0;
  if (target_buffer == nullptr) return -EINVAL;

  std::vector<SlabReadRequest> reqs;
  reqs.reserve(items.size());
  for (size_t i = 0; i < items.size(); ++i) {
    uint64_t base_off = 0, slab_len = 0;
    if (!LookupKey(items[i].first, &base_off, &slab_len)) {
      return -ENOENT;
    }
    const ParameterSpan& sp = items[i].second;
    if (sp.parameter_offset + sp.length > slab_len ||
        sp.buffer_offset + sp.length > target_buffer_bytes) {
      return -ERANGE;
    }
    SlabReadRequest r;
    r.file_offset = base_off + sp.parameter_offset;
    r.length = sp.length;
    r.dst = static_cast<uint8_t*>(target_buffer) + sp.buffer_offset;
    r.user_tag = static_cast<uint64_t>(i);
    r.is_prefetch = false;
    reqs.push_back(r);
  }
  return ReadBatchBlocking(reqs, nullptr);
}

int UringWeightProvider::EnqueuePrefetch(
    uint32_t layer_id, const std::vector<PrefetchCandidate>& candidates,
    std::vector<uint32_t>* out_ring_slots) {
  if (!IsOpen() || ring_pool_.NumSlots() == 0) return -EINVAL;

  // Sort a copy by descending confidence so we prefetch the highest-value misses.
  std::vector<PrefetchCandidate> sorted = candidates;
  std::sort(sorted.begin(), sorted.end(),
            [](const PrefetchCandidate& a, const PrefetchCandidate& b) {
              return a.p_miss > b.p_miss;
            });

  const uint32_t cap = std::min(config_.max_prefetch_per_layer, 4U);
  uint32_t queued = 0;
  std::vector<SlabReadRequest> batch;
  batch.reserve(cap);

  for (const auto& c : sorted) {
    if (c.p_miss < config_.prefetch_confidence_theta) {
      stats_.prefetch_dropped_gate++;
      continue;
    }
    if (queued >= cap) {
      stats_.prefetch_dropped_cap++;
      continue;
    }
    if (c.slab_bytes > ring_pool_.SlotBytes()) {
      stats_.prefetch_dropped_cap++;
      continue;
    }
    // Never crowd out demand reads: keep headroom in the SQ/CQ ring.
    if (in_flight_ + batch.size() >= config_.queue_depth / 2) {
      stats_.prefetch_dropped_cap++;
      continue;
    }
    const uint32_t slot = next_ring_slot_ % ring_pool_.NumSlots();
    next_ring_slot_++;

    SlabReadRequest req;
    req.file_offset = c.file_offset;
    req.length = c.slab_bytes;
    req.dst = ring_pool_.SlotPtr(slot);
    req.user_tag =
        (static_cast<uint64_t>(layer_id) << 32) | static_cast<uint64_t>(c.expert_id);
    req.is_prefetch = true;
    batch.push_back(req);
    if (out_ring_slots) out_ring_slots->push_back(slot);
    queued++;
  }

  if (!batch.empty()) {
    int rc = SubmitAsync(batch);
    if (rc < 0) return rc;
  }
  return static_cast<int>(queued);
}

int UringWeightProvider::ReadEmbeddingRow(uint64_t table_base_offset,
                                          uint64_t row_index,
                                          uint64_t row_stride_bytes,
                                          uint64_t row_bytes, void* out_row) {
  if (!IsOpen() || out_row == nullptr || row_bytes == 0) return -EINVAL;
  const uint64_t exact_off = table_base_offset + row_index * row_stride_bytes;
  const uint64_t aligned_off = exact_off & ~(kNc16Alignment - 1);
  const uint64_t intra_off = exact_off - aligned_off;
  const uint64_t read_len = nc16_align_up(intra_off + row_bytes, kNc16Alignment);
  if (read_len > embed_bounce_.SlotBytes()) return -E2BIG;

  // Use O_DIRECT aligned pread() so 8 KiB embedding lookup NEVER steals or
  // collides with in-flight io_uring speculative prefetch CQEs across tokens!
  uint8_t* dst_buf = static_cast<uint8_t*>(embed_bounce_.SlotPtr(0));
  uint64_t done = 0;
  while (done < read_len) {
    ssize_t n = ::pread(fd_, dst_buf + done, static_cast<size_t>(read_len - done),
                        static_cast<off_t>(aligned_off + done));
    if (n < 0) {
      if (errno == EINTR) continue;
      stats_.io_errors++;
      return -errno;
    }
    if (n == 0) break;
    done += static_cast<uint64_t>(n);
  }
  if (done < intra_off + row_bytes) {
    stats_.io_errors++;
    return -EIO;
  }
  stats_.demand_reads++;
  stats_.demand_bytes += done;
  std::memcpy(out_row, dst_buf + intra_off, row_bytes);
  return 0;
}

int UringWeightProvider::ReadEmbeddingRowFromNc16(
    const nc16_global_header_t& hdr, uint32_t token_id, void* out_bf16_row) {
  if (token_id >= hdr.embed_rows || hdr.embed_cols == 0 ||
      hdr.embed_row_stride == 0) {
    return -ERANGE;
  }
  const uint64_t row_bytes = static_cast<uint64_t>(hdr.embed_cols) * 2ULL;
  return ReadEmbeddingRow(hdr.embed_offset, token_id, hdr.embed_row_stride,
                          row_bytes, out_bf16_row);
}

int UringWeightProvider::ReadAlignedToBuffer(uint64_t file_offset,
                                             uint64_t byte_len, void* out_buf) {
  if (!IsOpen() || out_buf == nullptr || byte_len == 0 ||
      byte_len > (1ULL << 34)) {
    return -EINVAL;
  }
  const uint64_t aligned_off = file_offset & ~(kNc16Alignment - 1);
  const uint64_t intra_off = file_offset - aligned_off;
  const uint64_t aligned_len = nc16_align_up(intra_off + byte_len, kNc16Alignment);

  void* tmp = nullptr;
  if (posix_memalign(&tmp, kNc16Alignment, aligned_len) != 0 || tmp == nullptr) {
    return -ENOMEM;
  }

  // Chunk into <= 64 MiB reads so large tensors (e.g. output.weight) stream cleanly
  constexpr uint64_t kChunkBytes = 64ULL * 1024 * 1024;
  std::vector<SlabReadRequest> reqs;
  uint64_t done = 0;
  uint64_t tag = 0;
  while (done < aligned_len) {
    uint64_t chunk = std::min(aligned_len - done, kChunkBytes);
    SlabReadRequest req;
    req.file_offset = aligned_off + done;
    req.length = chunk;
    req.dst = static_cast<uint8_t*>(tmp) + done;
    req.user_tag = tag++;
    req.is_prefetch = false;
    reqs.push_back(req);
    done += chunk;
  }

  std::vector<SlabReadCompletion> comps;
  int rc = ReadBatchBlocking(reqs, &comps);
  if (rc == 0) {
    for (const auto& c : comps) {
      if (c.res < 0) {
        rc = c.res;
        break;
      }
    }
  }
  if (rc == 0) {
    std::memcpy(out_buf, static_cast<const uint8_t*>(tmp) + intra_off, byte_len);
  }
  free(tmp);
  return rc;
}

uint32_t UringWeightProvider::BuildSparseW2Extents(
    uint64_t slab_file_offset, const nc16_expert_slab_hdr_t& sh,
    const uint32_t* grp64_off, const uint8_t* col_u8,
    const uint8_t* col_active, uint32_t merge_gap_bytes,
    std::vector<SparseW2Extent>* out_extents) {
  if (!out_extents || !grp64_off || !col_u8 || !col_active ||
      sh.w2_stream_len == 0) {
    return 0;
  }
  out_extents->clear();
  const uint32_t w2_al_off = sh.w2_stream_off & ~(kNc16Alignment - 1U);
  const uint32_t w2_al_end = static_cast<uint32_t>(
      nc16_align_up(static_cast<uint64_t>(sh.w2_stream_off) + sh.w2_stream_len,
                    kNc16Alignment));
  const uint32_t n_pages = (w2_al_end - w2_al_off) / kNc16Alignment;
  if (n_pages == 0) return 0;

  std::vector<uint8_t> pg(n_pages, 0u);
  for (uint32_t g = 0; g < 64u; ++g) {
    uint32_t woff_u16 = grp64_off[g];
    for (uint32_t c = 0; c < 64u; ++c) {
      const uint32_t col = g * 64u + c;
      const uint32_t clen_u16 = col_u8[col];
      if (clen_u16 > 0u && col_active[col] != 0u) {
        const uint32_t b0 = sh.w2_stream_off + woff_u16 * 2u;
        const uint32_t b1 = b0 + clen_u16 * 2u;
        const uint32_t p0 = (b0 - w2_al_off) / kNc16Alignment;
        uint32_t p1 = (b1 - 1u - w2_al_off) / kNc16Alignment;
        if (p1 >= n_pages) p1 = n_pages - 1u;
        for (uint32_t p = p0; p <= p1; ++p) pg[p] = 1u;
      }
      woff_u16 += clen_u16;
    }
  }

  uint32_t p = 0;
  while (p < n_pages) {
    while (p < n_pages && pg[p] == 0u) ++p;
    if (p >= n_pages) break;
    const uint32_t start = p;
    while (p < n_pages && pg[p] != 0u) ++p;
    const uint32_t end = p;
    const uint32_t rel = w2_al_off + start * kNc16Alignment;
    const uint32_t len = (end - start) * kNc16Alignment;
    if (!out_extents->empty()) {
      auto& prev = out_extents->back();
      const uint32_t prev_end = prev.slab_rel_off + prev.length;
      if (rel >= prev_end && (rel - prev_end) <= merge_gap_bytes) {
        prev.length = (rel + len) - prev.slab_rel_off;
        continue;
      }
    }
    SparseW2Extent ext;
    ext.file_offset = slab_file_offset + rel;
    ext.slab_rel_off = rel;
    ext.length = len;
    out_extents->push_back(ext);
  }
  return static_cast<uint32_t>(out_extents->size());
}

void UringWeightProvider::ComputeSlabSplitSpans(
    const nc16_expert_slab_hdr_t& sh, uint32_t slab_bytes,
    uint32_t* out_w1_len, uint32_t* out_w2_rel_off, uint32_t* out_w2_len) {
  const uint64_t w1_end =
      static_cast<uint64_t>(sh.w2_col_off_off) + sh.w2_col_off_len;
  uint32_t w1_len = static_cast<uint32_t>(nc16_align_up(w1_end, kNc16Alignment));
  if (w1_len > slab_bytes) w1_len = slab_bytes;
  const uint32_t w2_rel = sh.w2_stream_off & ~(kNc16Alignment - 1U);
  const uint32_t w2_end = static_cast<uint32_t>(
      nc16_align_up(static_cast<uint64_t>(sh.w2_stream_off) + sh.w2_stream_len,
                    kNc16Alignment));
  uint32_t w2_len = (w2_end > w2_rel) ? (w2_end - w2_rel) : 0u;
  if (w2_rel + w2_len > slab_bytes) {
    w2_len = (slab_bytes > w2_rel) ? (slab_bytes - w2_rel) : 0u;
  }
  if (out_w1_len) *out_w1_len = w1_len;
  if (out_w2_rel_off) *out_w2_rel_off = w2_rel;
  if (out_w2_len) *out_w2_len = w2_len;
}

SlabReadRequest UringWeightProvider::PrepareW1Read(uint64_t w1_extent_off,
                                                   uint32_t w1_extent_bytes,
                                                   void* dst, uint64_t user_tag,
                                                   bool is_prefetch) {
  SlabReadRequest req;
  req.file_offset = w1_extent_off;
  req.length = static_cast<uint64_t>(nc16_align_up(w1_extent_bytes, kNc16Alignment));
  req.dst = dst;
  req.user_tag = user_tag;
  req.is_prefetch = is_prefetch;
  return req;
}

SlabReadRequest UringWeightProvider::PrepareW2Read(uint64_t w2_extent_off,
                                                   uint32_t w2_extent_bytes,
                                                   void* dst, uint64_t user_tag,
                                                   bool is_prefetch) {
  SlabReadRequest req;
  req.file_offset = w2_extent_off;
  req.length = static_cast<uint64_t>(nc16_align_up(w2_extent_bytes, kNc16Alignment));
  req.dst = dst;
  req.user_tag = user_tag;
  req.is_prefetch = is_prefetch;
  return req;
}

uint32_t UringWeightProvider::PrepareSparseW2Reads(
    uint64_t slab_file_offset, const nc16_expert_slab_hdr_t& sh,
    const uint32_t* grp64_off, const uint8_t* col_u8,
    const uint8_t* col_active, uint32_t merge_gap_bytes, void* slab_dst_base,
    uint64_t base_tag, std::vector<SlabReadRequest>* out_reqs) {
  if (!out_reqs || !slab_dst_base) return 0u;
  out_reqs->clear();
  std::vector<SparseW2Extent> exts;
  BuildSparseW2Extents(slab_file_offset, sh, grp64_off, col_u8, col_active,
                       merge_gap_bytes, &exts);
  out_reqs->reserve(exts.size());
  for (size_t i = 0; i < exts.size(); ++i) {
    SlabReadRequest r;
    r.file_offset = exts[i].file_offset;
    r.length = exts[i].length;
    r.dst = static_cast<uint8_t*>(slab_dst_base) + exts[i].slab_rel_off;
    r.user_tag = base_tag + static_cast<uint64_t>(i);
    r.is_prefetch = false;
    out_reqs->push_back(r);
  }
  return static_cast<uint32_t>(out_reqs->size());
}

// ============================================================================
// UringPriorityQueue
// ============================================================================

UringPriorityQueue::UringPriorityQueue(UringWeightProvider* provider,
                                       uint32_t hw_qd_target)
    : prov_(provider), hw_qd_target_(std::clamp(hw_qd_target, 1u, 64u)) {
  staged_.reserve(32);
}

void UringPriorityQueue::SetHwQdTarget(uint32_t qd) {
  hw_qd_target_ = std::clamp(qd, 1u, 64u);
}

void UringPriorityQueue::StagePrefetch(const StagedIoRequest& item) {
  if (item.req.length == 0 ||
      item.req.file_offset > UINT64_MAX - item.req.length) {
    pstats_.rejected_misaligned++;
    return;
  }
  if (prov_ && prov_->Config().use_o_direct) {
    if ((item.req.file_offset & 511ULL) != 0 ||
        (item.req.length & 511ULL) != 0) {
      pstats_.rejected_misaligned++;
      return;
    }
  }
  if (item.priority == IoPriority::kPrefetchDraft) {
    // B3 budget gate: staged + in-flight draft bytes must fit the slack
    // budget; over-budget draft requests are dropped, never submitted.
    if (draft_staged_bytes_ + DraftInFlightBytes() + item.req.length >
        draft_byte_budget_) {
      pstats_.draft_dropped_budget++;
      return;
    }
    draft_staged_bytes_ += item.req.length;
  }
  staged_.push_back(item);
}

std::vector<StagedIoRequest> UringPriorityQueue::TakeStaged() {
  std::vector<StagedIoRequest> out;
  out.swap(staged_);
  draft_staged_bytes_ = 0;
  return out;
}

uint64_t UringPriorityQueue::DraftInFlightBytes() const {
  uint64_t sum = 0;
  for (const auto& e : draft_inflight_) sum += e.second;
  return sum;
}

void UringPriorityQueue::AccountDraftPromoted(const StagedIoRequest& item) {
  if (item.priority != IoPriority::kPrefetchDraft) return;
  draft_staged_bytes_ -= item.req.length;
  draft_inflight_.push_back({item.req.user_tag, item.req.length});
}

void UringPriorityQueue::ReleaseDraftReaped(
    const std::vector<SlabReadCompletion>* reaped) {
  if (!reaped) return;
  for (const auto& c : *reaped) {
    for (size_t i = 0; i < draft_inflight_.size(); ++i) {
      if (draft_inflight_[i].first == c.user_tag) {
        draft_inflight_[i] = draft_inflight_.back();
        draft_inflight_.pop_back();
        break;
      }
    }
  }
}

uint32_t UringPriorityQueue::CancelStaleEpoch(
    uint64_t min_epoch,
    const std::function<void(const StagedIoRequest&)>& on_cancel) {
  uint32_t cancelled = 0;
  size_t i = 0;
  while (i < staged_.size()) {
    if (staged_[i].priority == IoPriority::kPrefetchDraft &&
        staged_[i].draft_epoch < min_epoch) {
      if (on_cancel) on_cancel(staged_[i]);
      draft_staged_bytes_ -= staged_[i].req.length;
      staged_[i] = staged_.back();
      staged_.pop_back();
      cancelled++;
      pstats_.cancelled_zero_io++;
      continue;
    }
    ++i;
  }
  return cancelled;
}

int UringPriorityQueue::Pump(std::vector<SlabReadCompletion>* out_reaped,
                             std::vector<uint64_t>* out_promoted_tags) {
  if (!prov_ || !prov_->IsOpen() || staged_.empty()) return 0;
  // Non-blocking reap first so hw_in_flight reflects freed NVMe slots!
  if (prov_->InFlight() > 0) {
    int rrc = prov_->ReapReadyCompletions(out_reaped);
    if (rrc < 0) return rrc;
  }
  if (prov_->InFlight() >= hw_qd_target_) return 0;

  const uint32_t avail = hw_qd_target_ - prov_->InFlight();
  // Highest priority first: lowest IoPriority enum, then earliest moe_layer, then highest score.
  std::sort(staged_.begin(), staged_.end(),
            [](const StagedIoRequest& a, const StagedIoRequest& b) {
              if (a.priority != b.priority) {
                return static_cast<uint8_t>(a.priority) <
                       static_cast<uint8_t>(b.priority);
              }
              if (a.moe_layer != b.moe_layer) return a.moe_layer < b.moe_layer;
              return a.score > b.score;
            });

  const uint32_t n_take = std::min<uint32_t>(
      avail, static_cast<uint32_t>(staged_.size()));
  std::vector<SlabReadRequest> batch;
  batch.reserve(n_take);
  for (uint32_t i = 0; i < n_take; ++i) {
    batch.push_back(staged_[i].req);
    if (out_promoted_tags) out_promoted_tags->push_back(staged_[i].req.user_tag);
    AccountDraftPromoted(staged_[i]);
    pstats_.prefetch_submitted++;
    pstats_.backfill_promotions++;
  }
  staged_.erase(staged_.begin(), staged_.begin() + n_take);
  pstats_.pump_calls++;
  const int rc = prov_->SubmitAsync(batch, out_reaped);
  ReleaseDraftReaped(out_reaped);
  return rc;
}

int UringPriorityQueue::SubmitDemand(
    const std::vector<SlabReadRequest>& demand_reqs,
    std::vector<SlabReadCompletion>* out_reaped,
    std::vector<uint64_t>* out_promoted_tags) {
  if (!prov_ || !prov_->IsOpen()) return -EBADF;
  if (prov_->InFlight() > 0) {
    int rrc = prov_->ReapReadyCompletions(out_reaped);
    if (rrc < 0) return rrc;
  }
  std::vector<SlabReadRequest> batch;
  batch.reserve(demand_reqs.size() + hw_qd_target_);
  for (const auto& r : demand_reqs) {
    batch.push_back(r);
    pstats_.demand_submitted++;
  }
  // Backfill remaining slots up to hw_qd_target with highest-priority staged prefetches!
  const uint32_t cur_proj = prov_->InFlight() + static_cast<uint32_t>(batch.size());
  if (cur_proj < hw_qd_target_ && !staged_.empty()) {
    const uint32_t avail = hw_qd_target_ - cur_proj;
    std::sort(staged_.begin(), staged_.end(),
              [](const StagedIoRequest& a, const StagedIoRequest& b) {
                if (a.priority != b.priority) {
                  return static_cast<uint8_t>(a.priority) <
                         static_cast<uint8_t>(b.priority);
                }
                if (a.moe_layer != b.moe_layer) return a.moe_layer < b.moe_layer;
                return a.score > b.score;
              });
    const uint32_t n_take =
        std::min<uint32_t>(avail, static_cast<uint32_t>(staged_.size()));
    for (uint32_t i = 0; i < n_take; ++i) {
      batch.push_back(staged_[i].req);
      if (out_promoted_tags) out_promoted_tags->push_back(staged_[i].req.user_tag);
      AccountDraftPromoted(staged_[i]);
      pstats_.prefetch_submitted++;
      pstats_.backfill_promotions++;
    }
    staged_.erase(staged_.begin(), staged_.begin() + n_take);
  }
  if (batch.empty()) return 0;
  const int rc = prov_->SubmitAsync(batch, out_reaped);
  ReleaseDraftReaped(out_reaped);
  return rc;
}

uint32_t UringPriorityQueue::CancelStale(
    int32_t max_layer_done,
    const std::function<void(const StagedIoRequest&)>& on_cancel) {
  uint32_t cancelled = 0;
  size_t i = 0;
  while (i < staged_.size()) {
    if (staged_[i].moe_layer <= max_layer_done) {
      if (on_cancel) on_cancel(staged_[i]);
      if (staged_[i].priority == IoPriority::kPrefetchDraft) {
        draft_staged_bytes_ -= staged_[i].req.length;
      }
      staged_[i] = staged_.back();
      staged_.pop_back();
      cancelled++;
      pstats_.cancelled_zero_io++;
      continue;
    }
    ++i;
  }
  return cancelled;
}

bool UringPriorityQueue::CancelByTag(
    uint64_t user_tag,
    const std::function<void(const StagedIoRequest&)>& on_cancel) {
  for (size_t i = 0; i < staged_.size(); ++i) {
    if (staged_[i].req.user_tag == user_tag) {
      if (on_cancel) on_cancel(staged_[i]);
      if (staged_[i].priority == IoPriority::kPrefetchDraft) {
        draft_staged_bytes_ -= staged_[i].req.length;
      }
      staged_[i] = staged_.back();
      staged_.pop_back();
      pstats_.cancelled_zero_io++;
      return true;
    }
  }
  return false;
}

int UringPriorityQueue::WaitForDemandTags(
    const uint64_t* tags, uint32_t n_tags,
    std::vector<SlabReadCompletion>* out_completions,
    std::vector<uint64_t>* out_promoted_tags) {
  if (!prov_ || !prov_->IsOpen()) return -EBADF;
  int rc = prov_->WaitForTags(tags, n_tags, out_completions);
  ReleaseDraftReaped(out_completions);
  if (rc == 0 && !staged_.empty() && prov_->InFlight() < hw_qd_target_) {
    int prc = Pump(out_completions, out_promoted_tags);
    if (prc < 0) rc = prc;
  }
  return rc;
}

int UringPriorityQueue::ClearAndDrain(
    const std::function<void(const StagedIoRequest&)>& on_cancel,
    std::vector<SlabReadCompletion>* out_completions) {
  for (const auto& s : staged_) {
    if (on_cancel) on_cancel(s);
    if (s.priority == IoPriority::kPrefetchDraft) {
      draft_staged_bytes_ -= s.req.length;
    }
    pstats_.cancelled_zero_io++;
  }
  staged_.clear();
  draft_staged_bytes_ = 0;
  if (!prov_ || !prov_->IsOpen() || prov_->InFlight() == 0) return 0;
  return prov_->DrainCompletions(out_completions);
}

#ifdef NC16_WITH_LOOM_HEADERS
namespace {

struct Nc16LoomProvider {
  iree_io_parameter_provider_t base;
  iree_allocator_t host_allocator;
  UringWeightProvider* impl;  // Borrowed
};

void nc16_loom_provider_destroy(iree_io_parameter_provider_t* base_provider) {
  auto* provider = reinterpret_cast<Nc16LoomProvider*>(base_provider);
  iree_allocator_free(provider->host_allocator, provider);
}

iree_status_t nc16_loom_provider_notify(
    iree_io_parameter_provider_t* base_provider,
    iree_io_parameter_provider_signal_t signal) {
  auto* provider = reinterpret_cast<Nc16LoomProvider*>(base_provider);
  provider->impl->Notify(static_cast<ProviderSignal>(signal));
  return iree_ok_status();
}

bool nc16_loom_provider_query_support(
    iree_io_parameter_provider_t* base_provider, iree_string_view_t scope) {
  auto* provider = reinterpret_cast<Nc16LoomProvider*>(base_provider);
  return provider->impl->QuerySupport(std::string(scope.data, scope.size));
}

static const iree_io_parameter_provider_vtable_t kNc16LoomProviderVtable = {
    /*.destroy=*/nc16_loom_provider_destroy,
    /*.notify=*/nc16_loom_provider_notify,
    /*.query_support=*/nc16_loom_provider_query_support,
    /*.load=*/nullptr,
    /*.gather=*/nullptr,
    /*.gather_batch=*/nullptr,
    /*.scatter=*/nullptr,
    /*.scatter_batch=*/nullptr,
};

}  // namespace

iree_status_t nc16_uring_parameter_provider_create(
    UringWeightProvider* impl, iree_allocator_t host_allocator,
    iree_io_parameter_provider_t** out_provider) {
  if (!impl || !out_provider) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "null argument");
  }
  Nc16LoomProvider* provider = nullptr;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(
      host_allocator, sizeof(Nc16LoomProvider), reinterpret_cast<void**>(&provider)));
  iree_atomic_ref_count_init(&provider->base.ref_count);
  provider->base.vtable = &kNc16LoomProviderVtable;
  provider->host_allocator = host_allocator;
  provider->impl = impl;
  *out_provider = &provider->base;
  return iree_ok_status();
}
#endif  // NC16_WITH_LOOM_HEADERS

}  // namespace nc16

// ============================================================================
// C ABI exports for Python E2E verification (tests/test_e2e_real_weights.py)
// ============================================================================
extern "C" {

void* nc16_uring_open(const char* path, int use_o_direct, uint32_t queue_depth) {
  if (!path) return nullptr;
  auto* prov = new nc16::UringWeightProvider();
  nc16::UringProviderConfig cfg;
  cfg.use_o_direct = (use_o_direct != 0);
  cfg.queue_depth = (queue_depth > 0) ? queue_depth : 32;
  cfg.ring_slots = 0;  // Zero-copy direct_io_pool needs no 32 MiB ring_pool_ bloat!
  cfg.ring_slot_bytes = 4 * 1024 * 1024;
  if (prov->Open(path, cfg) != 0) {
    delete prov;
    return nullptr;
  }
  return prov;
}

void nc16_uring_close(void* handle) {
  if (!handle) return;
  auto* prov = static_cast<nc16::UringWeightProvider*>(handle);
  prov->Close();
  delete prov;
}

int nc16_uring_read_aligned(void* handle, uint64_t file_offset,
                            uint64_t byte_len, void* out_buf) {
  if (!handle) return -EINVAL;
  auto* prov = static_cast<nc16::UringWeightProvider*>(handle);
  return prov->ReadAlignedToBuffer(file_offset, byte_len, out_buf);
}

int nc16_uring_read_embed_row(void* handle, uint64_t table_base_offset,
                              uint64_t row_index, uint64_t row_stride_bytes,
                              uint64_t row_bytes, void* out_row) {
  if (!handle) return -EINVAL;
  auto* prov = static_cast<nc16::UringWeightProvider*>(handle);
  return prov->ReadEmbeddingRow(table_base_offset, row_index, row_stride_bytes,
                                row_bytes, out_row);
}

void nc16_uring_get_stats(void* handle, uint64_t* demand_reads,
                          uint64_t* demand_bytes, uint64_t* wait_cqe_calls,
                          uint64_t* io_errors) {
  if (!handle) return;
  const auto& st = static_cast<nc16::UringWeightProvider*>(handle)->Stats();
  if (demand_reads) *demand_reads = st.demand_reads;
  if (demand_bytes) *demand_bytes = st.demand_bytes;
  if (wait_cqe_calls) *wait_cqe_calls = st.wait_cqe_calls;
  if (io_errors) *io_errors = st.io_errors;
}

}  // extern "C"
