// Copyright 2026 NemoChonk-16G Contributors
// Ready-first out-of-order MoE execution (see ready_first_moe.h).

#include "ready_first_moe.h"

#include <algorithm>
#include <cstring>

namespace nc16 {

ReadyFirstPartition PartitionByReadiness(uint32_t topk, const bool* is_ready) {
  ReadyFirstPartition out;
  out.ready_rank.reserve(topk);
  out.pending_rank.reserve(topk);
  for (uint32_t r = 0; r < topk; ++r) {
    if (is_ready[r]) {
      out.ready_rank.push_back(r);
    } else {
      out.pending_rank.push_back(r);
    }
  }
  return out;
}

void ReadyFirstMissTracker::Reset() {
  misses_.clear();
  n_miss_ = 0;
  completed_ = 0;
  next_seq_ = 0;
}

void ReadyFirstMissTracker::RegisterMiss(uint64_t io_tag, uint32_t rank,
                                         uint32_t slab_slot) {
  MissEnt e;
  e.io_tag = io_tag;
  e.rank = rank;
  e.slab_slot = slab_slot;
  misses_.push_back(e);
  ++n_miss_;
}

int32_t ReadyFirstMissTracker::MarkCompleted(uint64_t io_tag) {
  for (auto& m : misses_) {
    if (!m.completed && m.io_tag == io_tag) {
      m.completed = true;
      m.completion_seq = next_seq_++;
      ++completed_;
      return static_cast<int32_t>(m.rank);
    }
  }
  return -1;
}

bool ReadyFirstMissTracker::IsCompleted(uint32_t rank) const {
  for (const auto& m : misses_) {
    if (m.rank == rank) return m.completed;
  }
  return false;
}

void ReadyFirstMissTracker::AccumulationOrder(
    std::vector<uint32_t>* out_ranks) const {
  out_ranks->clear();
  out_ranks->reserve(misses_.size());
  std::vector<const MissEnt*> sorted;
  sorted.reserve(misses_.size());
  for (const auto& m : misses_) sorted.push_back(&m);
  std::sort(sorted.begin(), sorted.end(),
            [](const MissEnt* a, const MissEnt* b) {
              if (a->rank != b->rank) return a->rank < b->rank;
              return a->slab_slot < b->slab_slot;
            });
  for (const auto* m : sorted) out_ranks->push_back(m->rank);
}

void ReadyFirstMissTracker::CompletionOrder(
    std::vector<uint32_t>* out_ranks) const {
  out_ranks->clear();
  std::vector<const MissEnt*> done;
  for (const auto& m : misses_) {
    if (m.completed) done.push_back(&m);
  }
  std::sort(done.begin(), done.end(),
            [](const MissEnt* a, const MissEnt* b) {
              return a->completion_seq < b->completion_seq;
            });
  for (const auto* m : done) out_ranks->push_back(m->rank);
}

float DeterministicAccumulate(const float* partials, const uint32_t* order,
                              uint32_t n) {
  // Strict sequential FP32 adds in the fixed order: no reassociation, no
  // vectorization-friendly restructuring, so the result is bit-identical
  // across runs and independent of the order partials were COMPUTED in.
  float acc = 0.0f;
  for (uint32_t i = 0; i < n; ++i) {
    acc += partials[order[i]];
  }
  return acc;
}

void ReadyFirstLayerModel::Baseline(double* out_exposed_wait_us,
                                    double* out_layer_us) const {
  double slowest_read = 0.0;
  for (double t : miss_ready_us) slowest_read = std::max(slowest_read, t);
  // Hit compute overlaps the DMA; GPU then idles until the slowest read
  // completes, then ALL miss compute serializes on the critical path.
  const double idle = std::max(0.0, slowest_read - hit_compute_us);
  const double miss_total = miss_compute_us * static_cast<double>(n_miss);
  *out_exposed_wait_us = idle;
  *out_layer_us = hit_compute_us + idle + miss_total;
}

void ReadyFirstLayerModel::ReadyFirst(double* out_exposed_wait_us,
                                      double* out_layer_us) const {
  // Event simulation: GPU processes miss computes in read-completion order;
  // each starts at max(read completion, GPU free). GPU idle = exposed wait.
  std::vector<double> ready = miss_ready_us;
  std::sort(ready.begin(), ready.end());
  double gpu_free = hit_compute_us;  // hit compute occupies GPU first
  double idle = 0.0;
  for (double t : ready) {
    if (t > gpu_free) {
      idle += (t - gpu_free);  // GPU idle waiting for this read
      gpu_free = t;
    }
    gpu_free += miss_compute_us;
  }
  *out_exposed_wait_us = idle;
  *out_layer_us = gpu_free;
}

}  // namespace nc16
