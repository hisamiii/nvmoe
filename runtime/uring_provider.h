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
struct io_uring_cqe;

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
  uint32_t queue_depth = 64;             // 32..128
  bool use_o_direct = true;              // O_DIRECT on NVMe
  bool use_defer_taskrun = true;         // IORING_SETUP_DEFER_TASKRUN (+2.8% BW, -8.9% p95)
  bool use_sqpoll = false;               // Opt-in SQPOLL (off by default: slower on SN5000S)
  bool register_fixed_file = true;       // io_uring_register_files (IOSQE_FIXED_FILE, 0 memlock)
  bool register_fixed_buffers = true;    // io_uring_register_buffers when pool set
  uint32_t ring_slots = 64;              // 4K-aligned slab ring buffer slots
  uint64_t ring_slot_bytes = 3 * 1024 * 1024;  // 3 MiB per slot (covers 2.88 MiB max slab)
  float prefetch_confidence_theta = 0.25f;     // Minimum p_miss to issue prefetch
  uint32_t max_prefetch_per_layer = 4;         // Hard cap <= 4 speculative reads/layer
  std::string scope = "nc16.experts";
};

enum class IoPriority : uint8_t {
  kDemand = 0,      // Critical-path layer L demand misses (never starved)
  kPrefetchL1 = 1,  // High-confidence L+1 lookahead prefetch
  kPrefetchL2 = 2,  // Medium-priority L+2 lookahead prefetch
  kPrefetchL3 = 3,  // Low-priority L+3 / prologue / boundary prefetch
  kPrefetchDraft = 4,  // B3: draft-ahead t+1 forecast, strictly below all
                       // demand and router-lookahead tiers, byte-budgeted
};

struct StagedIoRequest {
  SlabReadRequest req;
  IoPriority priority = IoPriority::kPrefetchL1;
  int32_t moe_layer = 0;
  int32_t expert_id = -1;
  int32_t slab_mode = 0;       // 0=full slab, 1=w1-only (Crystal-Ball)
  float score = 0.0f;
  uint64_t draft_epoch = 0;  // B3: draft proposal epoch (stale cancellation)
};

struct UringPriorityStats {
  uint64_t demand_submitted = 0;
  uint64_t prefetch_submitted = 0;
  uint64_t backfill_promotions = 0;
  uint64_t cancelled_zero_io = 0;
  uint64_t draft_dropped_budget = 0;  // B3: draft prefetch dropped (over budget)
  uint64_t rejected_misaligned = 0;   // O_DIRECT alignment/overflow guard rejects
  uint64_t pump_calls = 0;
};

struct SparseW2Extent {
  uint64_t file_offset = 0;  // 4K-aligned file offset
  uint32_t slab_rel_off = 0; // 4K-aligned offset within slab buffer
  uint32_t length = 0;       // 4K-aligned byte length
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
  uint64_t misaligned_rejected = 0;
  uint64_t batch_reap_calls = 0;
  uint64_t max_batch_reaped = 0;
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

  // Non-blocking batched SQE submission: harvests already-ready CQEs first,
  // then submits as many requests as fit in the ring/SQ without blocking on
  // completions. Returns the number of requests submitted (>= 0), or -errno.
  // All requests are alignment-validated before any SQE is prepared.
  int SubmitAsyncNonBlocking(
      const std::vector<SlabReadRequest>& requests,
      std::vector<SlabReadCompletion>* out_reaped = nullptr);

  // O_DIRECT zero-copy alignment/overflow validation (512 B LBA alignment for
  // v7 slabs, non-null dst, no offset+length overflow). Returns 0 or -EINVAL.
  static int ValidateSlabRequests(
      const std::vector<SlabReadRequest>& requests, bool use_o_direct,
      uint64_t alignment = 512);

  // Non-blocking batched drain of all already-ready CQEs (0 syscalls, uses
  // io_uring_peek_batch_cqe to harvest the whole ready batch per call).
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
  bool FixedFileRegistered() const { return fixed_file_registered_; }
  bool FixedBuffersRegistered() const { return fixed_buffers_registered_; }
  bool UsingDeferTaskrun() const { return using_defer_taskrun_; }

  // Build coalesced 4K-aligned NVMe extents covering every active column of a
  // v5 ZSKIP-1L w2_stream (grp64_off[64] u32 + col_u8[4096] u8 in w2_col_off).
  static uint32_t BuildSparseW2Extents(uint64_t slab_file_offset,
                                       const nc16_expert_slab_hdr_t& sh,
                                       const uint32_t* grp64_off,
                                       const uint8_t* col_u8,
                                       const uint8_t* col_active,
                                       uint32_t merge_gap_bytes,
                                       std::vector<SparseW2Extent>* out_extents);

  // Computes exact 4K-aligned read span for the contiguous w1+w2_meta prefix
  // [0 .. align4K(w2_col_off_off + w2_col_off_len)] and the contiguous w2 tail.
  static void ComputeSlabSplitSpans(const nc16_expert_slab_hdr_t& sh,
                                    uint32_t slab_bytes,
                                    uint32_t* out_w1_len,
                                    uint32_t* out_w2_rel_off,
                                    uint32_t* out_w2_len);

  // V6-aligned zero-copy O_DIRECT request builders (interoperates directly with
  // feat/v6-packer V6ExpertInfo split 4K-aligned w1_extent / w2_extent offsets).
  static SlabReadRequest PrepareW1Read(uint64_t w1_extent_off,
                                       uint32_t w1_extent_bytes, void* dst,
                                       uint64_t user_tag,
                                       bool is_prefetch = false);
  static SlabReadRequest PrepareW2Read(uint64_t w2_extent_off,
                                       uint32_t w2_extent_bytes, void* dst,
                                       uint64_t user_tag,
                                       bool is_prefetch = false);
  static uint32_t PrepareSparseW2Reads(uint64_t slab_file_offset,
                                       const nc16_expert_slab_hdr_t& sh,
                                       const uint32_t* grp64_off,
                                       const uint8_t* col_u8,
                                       const uint8_t* col_active,
                                       uint32_t merge_gap_bytes,
                                       void* slab_dst_base,
                                       uint64_t base_tag,
                                       std::vector<SlabReadRequest>* out_reqs);

 private:
  int InitRing();
  void DestroyRing();
  int SubmitOneSqe(const SlabReadRequest& req);
  int ReapOneCqe(bool blocking, SlabReadCompletion* out_cqe);
  void ConsumeCqe(io_uring_cqe* cqe, SlabReadCompletion* out_cqe);

  UringProviderConfig config_;
  int fd_ = -1;
  std::unique_ptr<io_uring> ring_;
  bool ring_initialized_ = false;
  bool using_defer_taskrun_ = false;
  bool fixed_file_registered_ = false;
  bool fixed_buffers_registered_ = false;
  uint32_t in_flight_ = 0;
  uint32_t next_ring_slot_ = 0;

  AlignedSlabPool ring_pool_;
  AlignedSlabPool embed_bounce_;
  std::vector<std::pair<uintptr_t, uint64_t>> registered_chunks_;
  std::unordered_map<std::string, std::pair<uint64_t, uint64_t>> key_toc_;
  UringProviderStats stats_;
};

// Userspace priority NVMe staging queue capping kernel in-flight SQEs at
// `hw_qd_target` (default 4, the WD PC SN5000S bandwidth sweet spot) so:
//   1. Layer L demand misses NEVER sit behind L+2/L+3 speculative prefetches.
//   2. Under-utilized demand bursts (m=1..3) immediately backfill to QD=4 with
//      highest-confidence L+1 prefetches instead of starving at QD=1.
//   3. Stale/superseded speculative prefetches still staged in userspace are
//      cancelled with 0 NVMe bytes wasted!
class UringPriorityQueue {
 public:
  explicit UringPriorityQueue(UringWeightProvider* provider,
                              uint32_t hw_qd_target = 4u);

  void SetHwQdTarget(uint32_t qd);
  uint32_t HwQdTarget() const { return hw_qd_target_; }
  uint32_t StagedCount() const { return static_cast<uint32_t>(staged_.size()); }
  const UringPriorityStats& Stats() const { return pstats_; }

  // Submits ALL critical-path demand misses immediately (even if > hw_qd_target),
  // then backfills any remaining slots up to hw_qd_target with highest-priority
  // staged prefetches. Returns 0 or -errno.
  int SubmitDemand(const std::vector<SlabReadRequest>& demand_reqs,
                   std::vector<SlabReadCompletion>* out_reaped = nullptr,
                   std::vector<uint64_t>* out_promoted_tags = nullptr);

  // Stages a speculative prefetch in userspace; does NOT submit until Pump()
  // (or immediately if pump_now is true and hw in-flight < hw_qd_target).
  void StagePrefetch(const StagedIoRequest& item);

  // Extracts and clears all staged requests (used by DecodeContext to hand
  // Crystal-Ball draft-tier entries to its slab-slot-aware pump).
  std::vector<StagedIoRequest> TakeStaged();

  // Promotes highest-priority staged prefetches into kernel SQEs up to
  // hw_qd_target. Appends any promoted user_tags to out_promoted_tags.
  int Pump(std::vector<SlabReadCompletion>* out_reaped = nullptr,
           std::vector<uint64_t>* out_promoted_tags = nullptr);

  // Zero-I/O cancellation of all staged prefetches with moe_layer <= max_layer.
  // Invokes on_cancel(item) for each cancelled item so caller can free its slot.
  uint32_t CancelStale(int32_t max_layer_done,
                       const std::function<void(const StagedIoRequest&)>& on_cancel);

  // Zero-I/O cancellation of a specific staged item by user_tag (returns true if found).
  bool CancelByTag(uint64_t user_tag,
                   const std::function<void(const StagedIoRequest&)>& on_cancel);

  // Waits for all demand tags, pumping staged prefetches as CQEs arrive.
  int WaitForDemandTags(const uint64_t* tags, uint32_t n_tags,
                        std::vector<SlabReadCompletion>* out_completions = nullptr,
                        std::vector<uint64_t>* out_promoted_tags = nullptr);

  // Cancels all remaining staged items and drains in-flight kernel CQEs.
  int ClearAndDrain(const std::function<void(const StagedIoRequest&)>& on_cancel,
                    std::vector<SlabReadCompletion>* out_completions = nullptr);

  // Blueprint B3 (draft-ahead prefetch into the K=1 bus slack):
  // byte budget covering staged + in-flight draft-tier requests. Draft
  // requests staged beyond the budget are dropped (never submitted).
  void SetDraftByteBudget(uint64_t bytes) { draft_byte_budget_ = bytes; }
  uint64_t DraftByteBudget() const { return draft_byte_budget_; }
  uint64_t DraftStagedBytes() const { return draft_staged_bytes_; }
  uint64_t DraftInFlightBytes() const;
  // Zero-I/O cancellation of staged draft-tier requests whose epoch is
  // older than min_epoch (draft rejected -> stale forecast).
  uint32_t CancelStaleEpoch(
      uint64_t min_epoch,
      const std::function<void(const StagedIoRequest&)>& on_cancel);

 private:
  void AccountDraftPromoted(const StagedIoRequest& item);
  void ReleaseDraftReaped(const std::vector<SlabReadCompletion>* reaped);
  UringWeightProvider* prov_ = nullptr;
  uint32_t hw_qd_target_ = 4u;
  std::vector<StagedIoRequest> staged_;
  UringPriorityStats pstats_;
  uint64_t draft_byte_budget_ = 63ULL * 1024 * 1024;  // 10.94 ms at 5.786 GB/s
  uint64_t draft_staged_bytes_ = 0;
  std::vector<std::pair<uint64_t, uint64_t>> draft_inflight_;  // (tag, bytes)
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
