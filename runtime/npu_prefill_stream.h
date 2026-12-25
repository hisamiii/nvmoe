// Copyright 2026 NemoChonk-16G Contributors
// Layer-By-Layer Expert-Major Full-Prompt Streaming + Exact Union Skipping +
// Decode-Cache-Protected O_DIRECT io_uring Prefill Orchestrator (Rank #3).
//
// Design invariants (100% bit-exact, zero merge conflicts, <= 16.00 GiB cap):
//   1. Exact Active-Expert Union & Skipping: computes U_l = {e : |T_l[e]| > 0}
//      across all B prompt tokens; untouched cold experts are NEVER read from NVMe.
//   2. Ascending File-Offset Cold Ordering: sorts cold experts (U_l \ Pool) by
//      strictly ascending .nc16 file_offset (LBA order) to maximize sequential
//      SN5000S NVMe throughput at QD=16 O_DIRECT.
//   3. Zero Decode-Cache Thrash: cold prefill-only experts stream into a
//      dedicated 4K-aligned double-buffered staging ring (hard cap <= 128 MiB,
//      >= 2 slab slots), NEVER inserting into or evicting the decode expert pool.
//   4. Resident-First Overlap: kicks off QD=16 io_uring O_DIRECT reads for cold
//      experts immediately, then executes all resident experts (U_l ∩ Pool) FIRST
//      while NVMe streams cold slabs behind them; strictly event-driven
//      io_uring_wait_cqe (ZERO SQPOLL/IOPOLL/busy-spin).
//   5. Exact Bit-Identical FP32 Scatter/Gather: stages per-expert outputs by
//      exact original router slot k in [0..K-1] and reduces in strictly ascending
//      slot order with FP contraction disabled (0 ULP / memcmp == 0 vs naive
//      token-major routing regardless of resident/cold split or CQE arrival order).

#ifndef NC16_RUNTIME_NPU_PREFILL_STREAM_H_
#define NC16_RUNTIME_NPU_PREFILL_STREAM_H_

#include <stddef.h>
#include <stdint.h>

#include "nc16_format.h"

#ifdef __cplusplus
#include <functional>
#include <memory>
#include <string>
#include <vector>

struct io_uring;

namespace nc16 {

class UnifiedExpertCache;

// Hard upper bound on the dedicated prefill cold-slab staging ring (128 MiB).
static constexpr uint64_t kPrefillMaxStagingRingBytes = 128ULL * 1024ULL * 1024ULL;
static constexpr uint32_t kPrefillDefaultQueueDepth = 16U;
static constexpr uint32_t kPrefillMinStagingSlots = 2U;

struct PrefillStreamConfig {
  uint32_t n_moe_layers = kNc16DefaultMoeLayers;          // 28
  uint32_t n_experts = kNc16DefaultExpertsPerLayer;       // 512
  uint32_t queue_depth = kPrefillDefaultQueueDepth;       // 16 (SN5000S optimal)
  // Number of 4K-aligned slab slots in the dedicated double-buffered staging ring.
  // Default 32 = 2x QD=16 double-buffered (clamped to fit <= max_staging_bytes).
  // Set to 2 for minimal 2x slab double-buffering (~7 MiB).
  uint32_t staging_slots = 32U;
  // Per-slot bytes (0 = auto-size from loaded .nc16 TOC max slab_bytes, 4K-aligned).
  uint64_t slot_bytes = 0ULL;
  // Hard cap on staging ring memory (strictly clamped to <= 128 MiB).
  uint64_t max_staging_bytes = kPrefillMaxStagingRingBytes;
  bool use_o_direct = true;
  bool register_fixed_buffers = true;
  // When true, validates NC16_SLAB_MAGIC + (moe_idx, expert_idx) on every streamed cold slab.
  bool verify_slab_magic = false;
};

struct LayerActiveExpert {
  uint32_t expert_id = 0;
  uint32_t bucket_offset = 0;  // Start index into bucket_{tokens,slots,weights}
  uint32_t bucket_count = 0;   // Number of routed (token, slot) entries
  uint64_t file_offset = 0;    // 4K-aligned byte offset in .nc16
  uint32_t slab_bytes = 0;     // 4K-aligned O_DIRECT read size
  uint8_t is_resident = 0;     // 1 = resident in decode pool, 0 = cold NVMe
};

struct LayerPrefillPlan {
  uint32_t layer_id = 0;
  uint32_t batch_tokens = 0;       // B
  uint32_t topk = 0;               // K (10)
  uint32_t active_union_size = 0;  // |U_l| <= n_experts
  uint32_t resident_count = 0;     // |U_l ∩ Pool|
  uint32_t cold_count = 0;         // |U_l \ Pool|
  uint32_t skipped_count = 0;      // n_experts - |U_l|
  uint64_t cold_bytes = 0;         // Sum of slab_bytes for cold active experts
  uint64_t skipped_bytes = 0;      // Sum of slab_bytes avoided by union skipping

  // Resident active experts scheduled FIRST for NPU compute.
  std::vector<LayerActiveExpert> resident_experts;
  // Cold active experts sorted by strictly ascending file_offset (tie-break: expert_id).
  std::vector<LayerActiveExpert> cold_experts;

  // Contiguous CSR buckets across all active experts (total length = B * K).
  std::vector<int32_t> bucket_tokens;  // Original token index t in [0..B-1]
  std::vector<uint8_t> bucket_slots;   // Original router slot k in [0..K-1]
  std::vector<float> bucket_weights;   // Exact routing weight w_{t,k}
};

struct PrefillRunStats {
  uint64_t active_experts = 0;
  uint64_t resident_experts = 0;
  uint64_t cold_experts = 0;
  uint64_t skipped_experts = 0;
  uint64_t cold_bytes_read = 0;
  uint64_t skipped_bytes = 0;
  uint64_t staging_ring_bytes = 0;
  uint64_t wait_cqe_calls = 0;
  uint64_t io_errors = 0;
  uint64_t slab_magic_verified = 0;
  uint64_t decode_cache_evictions_delta = 0;
  uint8_t resident_first_ok = 1;
  uint8_t ascending_offset_ok = 1;
  double wall_sec = 0.0;
  double io_wait_sec = 0.0;
  double compute_sec = 0.0;
  double scatter_sec = 0.0;
  double cold_gbps = 0.0;
};

// Dedicated 4K-aligned double-buffered staging ring (<= 128 MiB hard cap).
// Completely isolated from the decode expert pool so prefill causes 0 evictions.
class PrefillStagingRing {
 public:
  PrefillStagingRing() = default;
  ~PrefillStagingRing();
  PrefillStagingRing(const PrefillStagingRing&) = delete;
  PrefillStagingRing& operator=(const PrefillStagingRing&) = delete;

  bool Allocate(uint32_t num_slots, uint64_t slot_bytes,
                uint64_t max_bytes = kPrefillMaxStagingRingBytes);
  void Release();

  uint8_t* SlotPtr(uint32_t slot) const;
  uint8_t* BasePtr() const { return base_; }
  uint32_t NumSlots() const { return num_slots_; }
  uint64_t SlotBytes() const { return slot_bytes_; }
  uint64_t TotalBytes() const { return total_bytes_; }

 private:
  uint8_t* base_ = nullptr;
  uint32_t num_slots_ = 0;
  uint64_t slot_bytes_ = 0;
  uint64_t total_bytes_ = 0;
  bool used_mmap_ = false;
};

// Per-expert compute callback invoked on a contiguous bucket of tokens [bucket_len, dim].
// slab_ptr points either to the resident pool slot (if is_resident) or the
// dedicated staging ring slot (if !is_resident).
using ExpertComputeFn = std::function<void(
    uint32_t layer_id, uint32_t expert_id, const uint8_t* slab_ptr,
    uint32_t slab_bytes, bool is_resident, const float* x_bucket,
    uint32_t bucket_len, uint32_t dim, float* y_bucket)>;

class NpuPrefillStream {
 public:
  NpuPrefillStream();
  ~NpuPrefillStream();
  NpuPrefillStream(const NpuPrefillStream&) = delete;
  NpuPrefillStream& operator=(const NpuPrefillStream&) = delete;

  // Opens a real .nc16 archive, parses its expert TOC, initializes QD=16
  // event-driven io_uring (O_DIRECT), and allocates the <= 128 MiB staging ring.
  int OpenNc16(const std::string& nc16_path, const PrefillStreamConfig& config);

  // Initializes with caller-supplied expert descriptors and an optional backing file
  // (if backing_path is empty, runs in compute-only / no-NVMe mode for unit tests).
  int InitWithDescriptors(const std::vector<nc16_expert_desc_t>& descs,
                          const std::string& backing_path,
                          const PrefillStreamConfig& config);

  void Close();
  bool IsOpen() const { return initialized_; }
  bool HasBackingFile() const { return fd_ >= 0 && ring_initialized_; }

  // Builds the exact active-expert union, contiguous token-index buckets,
  // resident-first partition, and ascending-offset cold schedule for layer `layer_id`.
  // `resident_mask`: optional array of length `n_experts` (non-zero => resident in decode pool).
  int BuildLayerPlan(uint32_t layer_id, const int32_t* topk_ids,
                     const float* topk_weights, uint32_t batch_tokens,
                     uint32_t topk, const uint8_t* resident_mask,
                     LayerPrefillPlan* out_plan) const;

  // Read-only overload querying a live UnifiedExpertCache WITHOUT mutating or evicting it.
  int BuildLayerPlan(uint32_t layer_id, const int32_t* topk_ids,
                     const float* topk_weights, uint32_t batch_tokens,
                     uint32_t topk, const UnifiedExpertCache* decode_cache,
                     LayerPrefillPlan* out_plan) const;

  // Executes one MoE layer with resident-first overlap + QD=16 O_DIRECT cold
  // streaming into the staging ring + bit-exact deterministic router-slot scatter/gather.
  // `resident_slab_ptrs`: optional array of length `n_experts` giving pointers to
  // resident slabs in the decode pool (may be nullptr in synthetic compute tests).
  int ExecuteLayer(const LayerPrefillPlan& plan, const float* x_in, uint32_t dim,
                   const void* const* resident_slab_ptrs,
                   const ExpertComputeFn& compute_fn, float* y_out,
                   PrefillRunStats* out_stats);

  // Streams all cold active experts in `plan` via QD=16 O_DIRECT io_uring in
  // ascending file_offset order into the <= 128 MiB staging ring (pure NVMe benchmark).
  int StreamColdLayer(const LayerPrefillPlan& plan, PrefillRunStats* out_stats);

  // Streams all cold active experts across `n_layers` sequentially layer-by-layer
  // (full-prompt exact union skipping benchmark across all 28 MoE layers).
  int StreamColdPrompt(const int32_t* topk_ids_all_layers, uint32_t n_layers,
                       uint32_t batch_tokens, uint32_t topk,
                       const uint8_t* resident_mask_all_layers,
                       PrefillRunStats* out_stats);

  // Exact bit-identical FP32 deterministic router-slot reduction:
  //   y_out[t, d] = sum_{k=0..K-1} (w[t, k] * slot_outputs[t, k, d])
  // Compiled with FP contraction disabled for 0-ULP parity with naive loops.
  static void ReduceSlotsDeterministicFp32(const float* slot_outputs,
                                           const float* topk_weights,
                                           uint32_t batch_tokens, uint32_t topk,
                                           uint32_t dim, float* y_out);

  // Naive token-major reference loop (for bit-exact parity testing).
  static void NaiveTokenMajorReference(uint32_t layer_id,
                                       const int32_t* topk_ids,
                                       const float* topk_weights,
                                       uint32_t batch_tokens, uint32_t topk,
                                       const float* x_in, uint32_t dim,
                                       const ExpertComputeFn& compute_fn,
                                       float* y_out);

  const nc16_expert_desc_t* ExpertDesc(uint32_t layer_id,
                                       uint32_t expert_id) const;
  const PrefillStreamConfig& Config() const { return cfg_; }
  const PrefillStagingRing& StagingRing() const { return staging_; }
  uint32_t MaxSlabBytes() const { return max_slab_bytes_; }
  bool FixedBuffersRegistered() const { return fixed_buffers_registered_; }

 private:
  int InitIoUring(const std::string& path);
  void DestroyIoUring();
  int SubmitColdSqe(uint32_t cold_idx, uint32_t staging_slot,
                    const LayerActiveExpert& exp);
  int ReapColdCqe(bool blocking, uint32_t* out_cold_idx,
                  uint32_t* out_staging_slot, int32_t* out_res,
                  uint64_t* wait_cqe_calls);
  bool VerifySlabHeader(const uint8_t* slab_ptr, uint32_t layer_id,
                        uint32_t expert_id) const;

  PrefillStreamConfig cfg_;
  bool initialized_ = false;
  int fd_ = -1;
  std::unique_ptr<io_uring> ring_;
  bool ring_initialized_ = false;
  bool fixed_buffers_registered_ = false;
  uint32_t in_flight_ = 0;
  uint32_t max_slab_bytes_ = 0;

  PrefillStagingRing staging_;
  // Indexed by [layer_id * n_experts + expert_id]
  std::vector<nc16_expert_desc_t> expert_descs_;
  std::vector<uint8_t> expert_desc_valid_;
};

}  // namespace nc16

extern "C" {
#endif  // __cplusplus

// ============================================================================
// Pure C ABI for Python ctypes wrapper (`engine/prefill_stream.py`)
// ============================================================================

typedef struct nc16_prefill_stats_c {
  uint64_t active_experts;
  uint64_t resident_experts;
  uint64_t cold_experts;
  uint64_t skipped_experts;
  uint64_t cold_bytes_read;
  uint64_t skipped_bytes;
  uint64_t staging_ring_bytes;
  uint64_t wait_cqe_calls;
  uint64_t io_errors;
  uint64_t slab_magic_verified;
  uint64_t decode_cache_evictions_delta;
  uint32_t resident_first_ok;
  uint32_t ascending_offset_ok;
  double wall_sec;
  double io_wait_sec;
  double compute_sec;
  double scatter_sec;
  double cold_gbps;
} nc16_prefill_stats_c_t;

typedef void (*nc16_prefill_expert_cb_t)(uint32_t layer_id, uint32_t expert_id,
                                         const uint8_t* slab_ptr,
                                         uint32_t slab_bytes, int32_t is_resident,
                                         const float* x_bucket,
                                         uint32_t bucket_len, uint32_t dim,
                                         float* y_bucket, void* user_ctx);

void* nc16_prefill_stream_open_nc16(const char* nc16_path, uint32_t queue_depth,
                                    uint32_t staging_slots,
                                    uint64_t max_staging_bytes,
                                    int32_t use_o_direct,
                                    int32_t verify_slab_magic);

void* nc16_prefill_stream_create_synthetic(
    uint32_t n_layers, uint32_t n_experts, const uint64_t* file_offsets,
    const uint32_t* slab_bytes, const char* backing_path, uint32_t queue_depth,
    uint32_t staging_slots, uint64_t max_staging_bytes, int32_t use_o_direct);

void nc16_prefill_stream_close(void* handle);

int32_t nc16_prefill_stream_info(void* handle, uint32_t* out_n_layers,
                                 uint32_t* out_n_experts,
                                 uint32_t* out_max_slab_bytes,
                                 uint64_t* out_staging_bytes,
                                 uint32_t* out_staging_slots,
                                 int32_t* out_fixed_bufs);

int32_t nc16_prefill_stream_get_desc(void* handle, uint32_t layer_id,
                                     uint32_t expert_id,
                                     uint64_t* out_file_offset,
                                     uint32_t* out_slab_bytes);

// Builds exact active-expert union, resident-first partition, ascending-offset
// cold schedule, and contiguous CSR token buckets into caller-supplied arrays.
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
    uint64_t* out_cold_bytes, uint64_t* out_skipped_bytes);

// Executes full resident-first overlapped layer with callback + deterministic FP32 scatter/gather.
int32_t nc16_prefill_stream_execute_layer_cb(
    void* handle, uint32_t layer_id, const int32_t* topk_ids,
    const float* topk_weights, uint32_t batch_tokens, uint32_t topk,
    const uint8_t* resident_mask, const float* x_in, uint32_t dim,
    nc16_prefill_expert_cb_t cb, void* user_ctx, float* y_out,
    nc16_prefill_stats_c_t* out_stats);

// Pure QD=16 O_DIRECT cold-streaming benchmark for one layer.
int32_t nc16_prefill_stream_bench_cold_layer(
    void* handle, uint32_t layer_id, const int32_t* topk_ids,
    uint32_t batch_tokens, uint32_t topk, const uint8_t* resident_mask,
    nc16_prefill_stats_c_t* out_stats);

// Pure QD=16 O_DIRECT cold-streaming benchmark across all n_layers (full prompt).
int32_t nc16_prefill_stream_bench_cold_prompt(
    void* handle, const int32_t* topk_ids_all_layers, uint32_t n_layers,
    uint32_t batch_tokens, uint32_t topk,
    const uint8_t* resident_mask_all_layers, nc16_prefill_stats_c_t* out_stats);

// Standalone exact deterministic router-slot FP32 reduction.
void nc16_prefill_stream_reduce_slots_fp32(const float* slot_outputs,
                                           const float* topk_weights,
                                           uint32_t batch_tokens, uint32_t topk,
                                           uint32_t dim, float* y_out);

// Fast C++ end-to-end bit-exact scatter/gather parity check (0-ULP memcmp == 0
// vs naive token-major reference, with deterministic synthetic expert transform).
int32_t nc16_prefill_stream_verify_parity(
    void* handle, uint32_t layer_id, const int32_t* topk_ids,
    const float* topk_weights, uint32_t batch_tokens, uint32_t topk,
    const uint8_t* resident_mask, const float* x_in, uint32_t dim,
    uint64_t* out_bit_mismatches, double* out_max_abs_diff,
    nc16_prefill_stats_c_t* out_stats);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // NC16_RUNTIME_NPU_PREFILL_STREAM_H_
