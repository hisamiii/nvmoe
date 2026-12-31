// Copyright 2026 NemoChonk-16G Contributors
// #1035 Page-granular packed slab arena + zero-copy memfd import.
//
// Replaces the fixed worst-case slot wastes of the expert cache allocator
// (uniform slot_bytes = align_up(max_slab, 4096) charged for every resident
// expert) with a variable-size, page-granular packed arena:
//   - allocations are rounded up to the arena granularity (512 B for v7
//     archives, 4 KiB for v6) instead of a global worst-case slot size
//   - best-fit allocation from an address-ordered free list with coalescing
//     on free (fragmentation control)
//   - OOM-safe: Alloc never overruns the capacity; it returns -1 and the
//     caller maps that onto the existing "slot pool exhausted" eviction path
//   - zero-copy memfd import: the arena backing can be a memfd (mmap
//     MAP_SHARED) so another process can map the same slabs with zero copy;
//     clean fallback to an anonymous mapping when memfd_create is unavailable
//
// CPU-testable end to end (no GPU needed): see the extern "C" wrappers at the
// bottom of packed_slab_arena.cc and tests/test_packed_slab_arena.py.
#ifndef NC16_RUNTIME_PACKED_SLAB_ARENA_H_
#define NC16_RUNTIME_PACKED_SLAB_ARENA_H_

#include <cstdint>
#include <vector>

namespace nc16 {

class PackedSlabArena {
 public:
  // capacity_bytes: total arena size. granularity: allocation quantum
  // (NC16_V7_SLAB_ALIGN=512 for v7, NC16_PAGE_ALIGN=4096 for v6).
  PackedSlabArena(uint64_t capacity_bytes, uint32_t granularity);
  ~PackedSlabArena();

  PackedSlabArena(const PackedSlabArena&) = delete;
  PackedSlabArena& operator=(const PackedSlabArena&) = delete;

  // Backing store creation. CreateMemfdBacking() tries memfd_create +
  // ftruncate + mmap(MAP_SHARED); on any failure it falls back to an
  // anonymous private mapping and using_memfd() reports false. Both give a
  // stable data() pointer for the arena lifetime.
  bool CreateBacking(bool try_memfd);
  // Zero-copy import of an EXISTING memfd: mmaps the fd MAP_SHARED directly
  // (no copy). The fd must be at least capacity_bytes long. Returns false on
  // failure (caller falls back to CreateBacking).
  bool ImportMemfd(int fd);

  bool using_memfd() const { return using_memfd_; }
  int memfd() const { return memfd_; }
  void* data() const { return data_; }
  uint64_t capacity() const { return capacity_; }
  uint32_t granularity() const { return granularity_; }

  // Allocate `size` bytes (rounded up to granularity). Returns the byte
  // offset inside the arena, or -1 when no contiguous span fits (OOM-safe:
  // the arena is never overrun). Best-fit from the address-ordered free list.
  // If `out_alloc_bytes` is non-null, receives the exact span size carved out
  // (which may exceed RoundUp(size) when min_split_bytes_ absorbs an unusable
  // tail sliver).
  int64_t Alloc(uint64_t size, uint64_t* out_alloc_bytes = nullptr);
  // Free a span previously returned by Alloc (offset + exact allocated size).
  // Coalesces with adjacent free spans. Returns false on invalid input.
  bool Free(uint64_t off, uint64_t size);

  // Prevents creating unusable free-list slivers smaller than `min_split`:
  // when a chosen free span has remainder < min_split, the whole span is
  // handed to the allocation and returned intact on Free().
  void SetMinSplitBytes(uint64_t min_split) {
    min_split_bytes_ = min_split ? RoundUp(min_split) : 0;
  }
  uint64_t min_split_bytes() const { return min_split_bytes_; }

  // Size rounded up to the arena granularity (public for callers that need
  // to track the exact span size of an allocation).
  uint64_t RoundUpSize(uint64_t size) const { return RoundUp(size); }

  // Stats for capacity/fragmentation accounting.
  uint64_t free_bytes() const { return free_bytes_; }
  uint64_t used_bytes() const { return capacity_ - free_bytes_; }
  uint64_t largest_free_span() const;
  uint32_t free_span_count() const { return static_cast<uint32_t>(free_.size()); }
  uint64_t alloc_count() const { return alloc_count_; }
  uint64_t oom_count() const { return oom_count_; }
  // External fragmentation: 1 - largest_free_span / free_bytes (0 when full).
  double fragmentation() const;

  // Capacity planning helper (#1035 measurement): given per-item byte sizes,
  // returns how many items fit when packed at `granularity` inside
  // `budget_bytes`, vs the fixed worst-case slot scheme (each item charged
  // align_up(max_size, granularity)). Items are taken in list order until the
  // budget is exhausted (both schemes), so the delta is directly comparable.
  struct CapacityPlan {
    uint64_t packed_items = 0;
    uint64_t packed_bytes = 0;
    uint64_t fixed_items = 0;
    uint64_t fixed_bytes = 0;
    uint64_t saved_bytes = 0;  // fixed_bytes - packed_bytes for packed_items
  };
  static CapacityPlan PlanCapacity(const std::vector<uint64_t>& item_sizes,
                                   uint64_t budget_bytes, uint32_t granularity);

 private:
  struct Span {
    uint64_t off;
    uint64_t size;
  };
  // Address-ordered free list (sorted by off).
  std::vector<Span> free_;
  uint64_t capacity_ = 0;
  uint32_t granularity_ = 4096;
  uint64_t min_split_bytes_ = 0;
  uint64_t free_bytes_ = 0;
  uint64_t alloc_count_ = 0;
  uint64_t oom_count_ = 0;
  void* data_ = nullptr;
  uint64_t data_bytes_ = 0;
  int memfd_ = -1;
  bool using_memfd_ = false;

  void ReleaseBacking();
  uint64_t RoundUp(uint64_t size) const;
};

}  // namespace nc16

#endif  // NC16_RUNTIME_PACKED_SLAB_ARENA_H_
