// Copyright 2026 NemoChonk-16G Contributors
// Composable hrx-loom 0.3.0 (iree_io_parameter_provider_t) compatible
// event-driven io_uring O_DIRECT weight streaming provider.
//
// Design invariants:
//   - Strictly event-driven io_uring_wait_cqe (ZERO busy-spin polling).
//   - 4K-aligned O_DIRECT slab ring buffer with optional fixed-buffer reg.
//   - Configurable QD (32..64), batched multi-expert submission.
//   - Confidence-gated cross-layer async prefetch queue (p_miss >= theta,
//     capped at <= 4 speculative reads/layer so demand reads are never starved).
//   - ABI-aligned with hrx-loom 0.3.0 iree/io/parameter_provider.h so Day 2
//     wires straight into loom-serve with zero rewrite.

#ifndef NC16_RUNTIME_URING_PROVIDER_H_
#define NC16_RUNTIME_URING_PROVIDER_H_

#include <stddef.h>
#include <stdint.h>

#include <atomic>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "nc16_format.h"

#ifdef NC16_WITH_LOOM_HEADERS
#include "iree/io/parameter_provider.h"
#endif

struct io_uring;

namespace nc16 {

// Lightweight ABI-compatible mirror of iree_io_parameter_provider_t signals and
// spans for standalone compilation without linking full IREE/Loom runtime.
enum class ProviderSignal : int32_t {
  kResume = 0,
  kSuspend = 1,
  kLowMemory = 2,
};

struct ParameterSpan {
  uint64_t parameter_offset = 0;  // Byte offset within source parameter/slab
  uint64_t buffer_offset = 0;     // Byte offset within target buffer
  uint64_t length = 0;            // Transfer length in bytes
};

struct SlabReadRequest {
  uint64_t file_offset = 0;   // Must be 4096-aligned for O_DIRECT
  uint64_t length = 0;        // Must be 4096-aligned for O_DIRECT
  void* dst = nullptr;        // Must be 4096-aligned for O_DIRECT
  int32_t buf_index = -1;     // Registered fixed buffer index, or -1
  uint64_t user_tag = 0;      // Caller tag echoed in completion
  bool is_prefetch = false;   // True for speculative cross-layer prefetch
};

struct SlabReadCompletion {
  uint64_t user_tag = 0;
  int32_t res = 0;            // Bytes read (>= 0) or -errno (< 0)
  bool is_prefetch = false;
};

struct PrefetchCandidate {
  uint32_t layer_id = 0;
  uint32_t expert_id = 0;
  uint64_t file_offset = 0;
  uint64_t slab_bytes = 0;
  float p_miss = 0.0f;        // Predicted probability of near-term miss/use
};

struct UringProviderConfig {
  uint32_t queue_depth = 64;             // 32..64
  bool use_o_direct = true;              // O_DIRECT on NVMe
  bool register_fixed_buffers = true;    // io_uring_register_buffers when pool set
  uint32_t ring_slots = 64;              // 4K-aligned slab ring buffer slots
  uint64_t ring_slot_bytes = 3 * 1024 * 1024;  // 3 MiB per slot (covers 2.88 MiB max slab)
  float prefetch_confidence_theta = 0.25f;     // Minimum p_miss to issue prefetch
  uint32_t max_prefetch_per_layer = 4;         // Hard cap <= 4 speculative reads/layer
  std::string scope = "nc16.experts";
};

struct UringProviderStats {
  uint64_t demand_reads = 0;
  uint64_t demand_bytes = 0;
  uint64_t prefetch_reads = 0;
  uint64_t prefetch_bytes = 0;
  uint64_t prefetch_dropped_gate = 0;
  uint64_t prefetch_dropped_cap = 0;
  uint64_t wait_cqe_calls = 0;
  uint64_t io_errors = 0;
};

// 4K-aligned RAII slab buffer for O_DIRECT I/O.
class AlignedSlabPool {
 public:
  AlignedSlabPool() = default;
  ~AlignedSlabPool();
  AlignedSlabPool(const AlignedSlabPool&) = delete;
  AlignedSlabPool& operator=(const AlignedSlabPool&) = delete;

  bool Allocate(uint32_t num_slots, uint64_t slot_bytes);
  void Release();

  void* SlotPtr(uint32_t slot) const;
  uint32_t NumSlots() const { return num_slots_; }
  uint64_t SlotBytes() const { return slot_bytes_; }
  uint64_t TotalBytes() const { return total_bytes_; }
  void* BasePtr() const { return base_; }

 private:
  void* base_ = nullptr;
  uint32_t num_slots_ = 0;
  uint64_t slot_bytes_ = 0;
  uint64_t total_bytes_ = 0;
};

// Composable event-driven io_uring O_DIRECT weight streaming provider.
class UringWeightProvider {
 public:
  UringWeightProvider();
  ~UringWeightProvider();
  UringWeightProvider(const UringWeightProvider&) = delete;
  UringWeightProvider& operator=(const UringWeightProvider&) = delete;

  // Opens backing file (with O_DIRECT when enabled) and initializes io_uring
  // with event-driven flags (IORING_SETUP_SINGLE_ISSUER | COOP_TASKRUN, NO SQPOLL).
  int Open(const std::string& path, const UringProviderConfig& config);
  void Close();
  bool IsOpen() const { return fd_ >= 0 && ring_initialized_; }

  // Register an external 4K-aligned expert pool (e.g. unified 10.3 GiB pool)
  // for zero-copy io_uring_read_fixed. Splits into chunks <= 1 GiB as required
  // by Linux io_uring_register_buffers.
  int RegisterPoolBuffer(void* base, uint64_t total_bytes);
  void UnregisterPoolBuffers();

  // Register parameter key -> (file_offset, slab_bytes) for iree_io_parameter_provider
  // gather/load lookup (e.g. "L00.E000" -> Nc16ExpertDescriptor).
  void RegisterKey(const std::string& key, uint64_t file_offset,
                   uint64_t slab_bytes);
  bool LookupKey(const std::string& key, uint64_t* out_offset,
                 uint64_t* out_bytes) const;

  // Composable provider interface (mirrors iree_io_parameter_provider_t vtable).
  bool QuerySupport(const std::string& scope) const;
  int Notify(ProviderSignal signal);

  // Synchronous/batched gather by parameter keys into target_buffer (4K-aligned).
  int Gather(const std::string& scope, void* target_buffer,
             uint64_t target_buffer_bytes,
             const std::vector<std::pair<std::string, ParameterSpan>>& items);

  // Low-level batched multi-expert submission + event-driven wait (io_uring_wait_cqe).
  // Submits all requests in batches up to QD, waits via io_uring_wait_cqe (0 busy-spin).
  int ReadBatchBlocking(const std::vector<SlabReadRequest>& requests,
                        std::vector<SlabReadCompletion>* out_completions = nullptr);

  // LBA-sorted contiguous extent coalescing batch read (merges requests whose
  // file offsets AND destination buffer addresses are contiguous up to
  // `max_extent_bytes`, cutting SQE/CQE IOPS with 0% extra bytes read).
  int ReadBatchCoalescedBlocking(
      const std::vector<SlabReadRequest>& requests, uint64_t max_extent_bytes,
      uint32_t* out_coalesced_ops = nullptr,
      std::vector<SlabReadCompletion>* out_completions = nullptr);

  // Async submission for overlapped demand + prefetch I/O.
  // If the ring is full and CQEs must be reaped before submitting, any reaped
  // completions are appended to out_reaped (if non-null) so callers tracking
  // speculative prefetches never miss a CQE.
  int SubmitAsync(const std::vector<SlabReadRequest>& requests,
                  std::vector<SlabReadCompletion>* out_reaped = nullptr);

  // Non-blocking drain of all already-ready CQEs (0 syscalls).
  int ReapReadyCompletions(std::vector<SlabReadCompletion>* out_completions = nullptr);

  // Event-driven wait (io_uring_wait_cqe, 0 busy-spin) until every tag in
  // tags[0..n_tags-1] has completed. Any other CQEs (e.g. speculative
  // prefetches) that arrive along the way are appended to out_completions
  // without blocking on remaining in-flight prefetches!
  int WaitForTags(const uint64_t* tags, uint32_t n_tags,
                  std::vector<SlabReadCompletion>* out_completions = nullptr);

  // Confidence-gated cross-layer async prefetch queue.
  // Filters candidates by p_miss >= theta and hard-caps at max_prefetch_per_layer
  // (<= 4), allocating destination slots from the internal 4K-aligned ring buffer.
  // Returns number of prefetches actually queued.
  int EnqueuePrefetch(uint32_t layer_id,
                      const std::vector<PrefetchCandidate>& candidates,
                      std::vector<uint32_t>* out_ring_slots = nullptr);

  // Drains all in-flight SQEs/CQEs using event-driven io_uring_wait_cqe.
  int DrainCompletions(std::vector<SlabReadCompletion>* out_completions = nullptr);

  // Wait for at least min_complete CQEs using io_uring_wait_cqe (zero busy-spin).
  int WaitCompletions(uint32_t min_complete,
                      std::vector<SlabReadCompletion>* out_completions = nullptr);

  // Zero-RAM O_DIRECT tok_embeddings row lookup (reads 8 KiB aligned window and
  // copies the exact row_bytes e.g. 6144 B into out_row).
  int ReadEmbeddingRow(uint64_t table_base_offset, uint64_t row_index,
                       uint64_t row_stride_bytes, uint64_t row_bytes,
                       void* out_row);

  // Convenience overload reading directly from a parsed .nc16 global header.
  int ReadEmbeddingRowFromNc16(const nc16_global_header_t& hdr,
                               uint32_t token_id, void* out_bf16_row);

  // Read an arbitrary 4K-aligned span from the open file via O_DIRECT io_uring
  // into a caller buffer (which need not be 4K-aligned; uses aligned bounce).
  int ReadAlignedToBuffer(uint64_t file_offset, uint64_t byte_len, void* out_buf);

  AlignedSlabPool& RingPool() { return ring_pool_; }
  const UringProviderConfig& Config() const { return config_; }
  const UringProviderStats& Stats() const { return stats_; }
  uint32_t InFlight() const { return in_flight_; }

 private:
  int InitRing();
  void DestroyRing();
  int SubmitOneSqe(const SlabReadRequest& req);
  int ReapOneCqe(bool blocking, SlabReadCompletion* out_cqe);

  UringProviderConfig config_;
  int fd_ = -1;
  std::unique_ptr<io_uring> ring_;
  bool ring_initialized_ = false;
  bool fixed_buffers_registered_ = false;
  uint32_t in_flight_ = 0;
  uint32_t next_ring_slot_ = 0;

  AlignedSlabPool ring_pool_;
  AlignedSlabPool embed_bounce_;
  std::vector<std::pair<uintptr_t, uint64_t>> registered_chunks_;
  std::unordered_map<std::string, std::pair<uint64_t, uint64_t>> key_toc_;
  UringProviderStats stats_;
};

#ifdef NC16_WITH_LOOM_HEADERS
// Thin C-ABI adapter exposing UringWeightProvider as iree_io_parameter_provider_t
// for direct Day 2 wiring into loom-serve.
iree_status_t nc16_uring_parameter_provider_create(
    UringWeightProvider* impl, iree_allocator_t host_allocator,
    iree_io_parameter_provider_t** out_provider);
#endif

}  // namespace nc16

#endif  // NC16_RUNTIME_URING_PROVIDER_H_
