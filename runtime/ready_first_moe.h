// Copyright 2026 NemoChonk-16G Contributors
// Ready-first out-of-order MoE execution: partition each layer's top-k routed
// experts into ready_ram (RAM-resident) and pending_ssd (cold NVMe misses),
// dispatch ready experts immediately while io_uring completes the pending
// ones, then accumulate pending results in FIXED deterministic FP32
// slot/rank order (0-ULP bit-exact vs strict in-order execution).
//
// Design invariants:
//   - Completion order never influences accumulation order: the merge always
//     consumes per-expert partials sorted by (top-k rank, slab slot), so
//     out-of-order compute is bit-exact (0 ULP) vs in-order execution.
//   - Demand-miss readiness is tracked incrementally per io_tag so each miss
//     expert's compute can be dispatched the moment its own read completes
//     instead of stalling the whole layer on the slowest tag.
//   - Zero GPU/NPU dependency: the module is pure CPU logic, unit-testable
//     under HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="".

#ifndef NC16_RUNTIME_READY_FIRST_MOE_H_
#define NC16_RUNTIME_READY_FIRST_MOE_H_

#include <stddef.h>
#include <stdint.h>

#include <vector>

namespace nc16 {

// One MoE layer's top-k routed experts split by weight readiness.
// Ranks are indices into the layer's top-k list (0..topk-1); both vectors are
// sorted ascending by rank so the split itself is deterministic.
struct ReadyFirstPartition {
  std::vector<uint32_t> ready_rank;    // RAM-resident experts (dispatch now)
  std::vector<uint32_t> pending_rank;  // cold SSD misses (io_uring in flight)
};

// Splits top-k ranks by per-rank readiness. `is_ready[r]` must be true when
// expert at top-k rank r is already resident in RAM (cache hit or completed
// prefetch). Deterministic: ties impossible, output sorted by rank.
ReadyFirstPartition PartitionByReadiness(uint32_t topk, const bool* is_ready);

// Incremental demand-miss completion tracker for one MoE layer.
//
// The runtime currently waits for ALL demand tags (UringWeightProvider::
// WaitForTags) before materializing or dispatching any miss expert, so the
// slowest 1-2 cold SSD misses stall the whole layer. This tracker marks each
// miss ready the moment its own CQE arrives, enabling per-miss early dispatch
// while the remaining reads are still in flight.
class ReadyFirstMissTracker {
 public:
  void Reset();

  // Registers one demand miss. `rank` is the top-k rank (accumulation order
  // key), `slab_slot` the physical pool slot (tie-break key), `io_tag` the
  // io_uring user tag echoed in the CQE.
  void RegisterMiss(uint64_t io_tag, uint32_t rank, uint32_t slab_slot);

  // Marks the miss with this io_tag completed. Returns its top-k rank, or
  // -1 when the tag is not a tracked demand miss (e.g. a prefetch CQE).
  int32_t MarkCompleted(uint64_t io_tag);

  bool AllCompleted() const { return completed_ == n_miss_; }
  uint32_t MissCount() const { return n_miss_; }
  uint32_t CompletedCount() const { return completed_; }
  uint32_t PendingCount() const { return n_miss_ - completed_; }
  bool IsCompleted(uint32_t rank) const;

  // FIXED deterministic accumulation order for the merge: all miss ranks
  // sorted by (rank asc, slab_slot asc), independent of completion order.
  // Feeding per-expert FP32 partials through this order guarantees 0-ULP
  // bit-exactness vs strict in-order execution.
  void AccumulationOrder(std::vector<uint32_t>* out_ranks) const;

  // Completion order (arrival order) for early per-miss compute dispatch.
  void CompletionOrder(std::vector<uint32_t>* out_ranks) const;

 private:
  struct MissEnt {
    uint64_t io_tag = 0;
    uint32_t rank = 0;
    uint32_t slab_slot = 0;
    bool completed = false;
    uint64_t completion_seq = 0;
  };
  std::vector<MissEnt> misses_;
  uint32_t n_miss_ = 0;
  uint32_t completed_ = 0;
  uint64_t next_seq_ = 0;
};

// CPU reference for the deterministic merge: accumulates per-expert FP32
// partial sums in the fixed order given by `order` (ranks into `partials`).
// Used by unit tests to prove that out-of-order compute + fixed-order
// accumulate is bit-exact (0 ULP) vs strict in-order accumulation.
float DeterministicAccumulate(const float* partials, const uint32_t* order,
                              uint32_t n);

// Analytic critical-path model of one MoE layer under the runtime's real
// dispatch semantics (see runtime/nc16_decode_step.cc RunMoeBodyAndChainTail):
//   - cache-hit expert compute is dispatched BEFORE the demand wait and
//     overlaps the NVMe DMA,
//   - baseline: ALL miss compute is dispatched only after WaitForTags returns
//     for every demand tag (slowest miss stalls the layer),
//   - ready-first: each miss expert's compute is dispatched as soon as its own
//     read completes, overlapping the remaining reads.
// All times in microseconds. Used by unit tests (deterministic) and mirrors
// what tests/bench_ready_first_moe.cc measures with live NVMe.
struct ReadyFirstLayerModel {
  uint32_t n_hit = 0;
  uint32_t n_miss = 0;
  double hit_compute_us = 0.0;   // total GPU time of ready_ram experts
  double miss_compute_us = 0.0;  // PER-MISS GPU time (each miss expert)
  // Per-miss read completion times (us since layer I/O submit), in any order.
  std::vector<double> miss_ready_us;

  // Baseline: hit compute overlaps DMA; then GPU idles until the slowest read;
  // then all miss compute serializes. Returns (exposed_wait_us, layer_us).
  void Baseline(double* out_exposed_wait_us, double* out_layer_us) const;

  // Ready-first: hit compute overlaps DMA; each miss compute starts at
  // max(its read completion, GPU free time); GPU idles only when no compute
  // is ready and reads are still pending. Returns (exposed_wait_us, layer_us).
  void ReadyFirst(double* out_exposed_wait_us, double* out_layer_us) const;
};

}  // namespace nc16

#endif  // NC16_RUNTIME_READY_FIRST_MOE_H_
