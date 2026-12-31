// Copyright 2026 NemoChonk-16G Contributors
// #1035 Page-granular packed slab arena + zero-copy memfd import.
// See packed_slab_arena.h for the design notes.

#include "packed_slab_arena.h"

#include <cerrno>
#include <cstring>

#include <algorithm>

#if defined(__linux__)
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

#include "../include/nc16_format.h"

namespace nc16 {

PackedSlabArena::PackedSlabArena(uint64_t capacity_bytes, uint32_t granularity)
    : capacity_(capacity_bytes),
      granularity_(granularity == 0 ? NC16_PAGE_ALIGN : granularity) {
  free_.push_back({0, capacity_});
  free_bytes_ = capacity_;
}

PackedSlabArena::~PackedSlabArena() { ReleaseBacking(); }

void PackedSlabArena::ReleaseBacking() {
#if defined(__linux__)
  if (data_ != nullptr && data_ != MAP_FAILED) {
    munmap(data_, data_bytes_);
  }
  if (memfd_ >= 0) {
    close(memfd_);
  }
#endif
  data_ = nullptr;
  data_bytes_ = 0;
  memfd_ = -1;
  using_memfd_ = false;
}

uint64_t PackedSlabArena::RoundUp(uint64_t size) const {
  const uint64_t g = granularity_;
  return (size + g - 1) & ~(g - 1);
}

bool PackedSlabArena::CreateBacking(bool try_memfd) {
  ReleaseBacking();
#if defined(__linux__)
  if (try_memfd) {
#ifdef SYS_memfd_create
    const int fd = static_cast<int>(syscall(SYS_memfd_create, "nc16_slab_arena", 0));
#elif defined(__NR_memfd_create)
    const int fd = static_cast<int>(syscall(__NR_memfd_create, "nc16_slab_arena", 0));
#else
    const int fd = -1;
#endif
    if (fd >= 0) {
      if (ftruncate(fd, static_cast<off_t>(capacity_)) == 0) {
        void* p = mmap(nullptr, capacity_, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (p != MAP_FAILED) {
          data_ = p;
          data_bytes_ = capacity_;
          memfd_ = fd;
          using_memfd_ = true;
          return true;
        }
      }
      close(fd);
    }
    // fall through to the anonymous fallback
  }
  void* p = mmap(nullptr, capacity_, PROT_READ | PROT_WRITE,
                 MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (p == MAP_FAILED) return false;
  data_ = p;
  data_bytes_ = capacity_;
  using_memfd_ = false;
  return true;
#else
  (void)try_memfd;
  return false;
#endif
}

bool PackedSlabArena::ImportMemfd(int fd) {
#if defined(__linux__)
  if (fd < 0) return false;
  struct stat st;
  if (fstat(fd, &st) != 0) return false;
  if (static_cast<uint64_t>(st.st_size) < capacity_) return false;
  ReleaseBacking();
  void* p = mmap(nullptr, capacity_, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  if (p == MAP_FAILED) return false;
  data_ = p;
  data_bytes_ = capacity_;
  memfd_ = -1;  // borrowed fd: caller keeps ownership
  using_memfd_ = true;
  return true;
#else
  (void)fd;
  return false;
#endif
}

int64_t PackedSlabArena::Alloc(uint64_t size, uint64_t* out_alloc_bytes) {
  if (size == 0) return -1;
  const uint64_t need = RoundUp(size);
  if (need > capacity_) {
    oom_count_++;
    return -1;
  }
  // Best-fit: smallest sufficient span; ties broken by lowest offset.
  int64_t best = -1;
  uint64_t best_size = UINT64_MAX;
  for (size_t i = 0; i < free_.size(); ++i) {
    if (free_[i].size >= need && free_[i].size < best_size) {
      best = static_cast<int64_t>(i);
      best_size = free_[i].size;
    }
  }
  if (best < 0) {
    oom_count_++;
    return -1;
  }
  const uint64_t off = free_[static_cast<size_t>(best)].off;
  const uint64_t span = free_[static_cast<size_t>(best)].size;
  const uint64_t rem = span - need;
  const bool absorb_sliver = (rem > 0 && min_split_bytes_ > 0 && rem < min_split_bytes_);
  const uint64_t taken = absorb_sliver ? span : need;
  if (taken == span) {
    free_.erase(free_.begin() + best);
  } else {
    free_[static_cast<size_t>(best)].off += taken;
    free_[static_cast<size_t>(best)].size -= taken;
  }
  free_bytes_ -= taken;
  alloc_count_++;
  if (out_alloc_bytes) *out_alloc_bytes = taken;
  return static_cast<int64_t>(off);
}

bool PackedSlabArena::Free(uint64_t off, uint64_t size) {
  if (size == 0) return false;
  const uint64_t need = RoundUp(size);
  if (off > capacity_ || need > capacity_ - off) return false;
  // Reject double-free / overlap: the span must not intersect any free span.
  for (const Span& s : free_) {
    if (off < s.off + s.size && s.off < off + need) return false;
  }
  Span ins{off, need};
  // Insert address-ordered, then coalesce with neighbours.
  auto it = std::lower_bound(free_.begin(), free_.end(), off,
                             [](const Span& s, uint64_t o) { return s.off < o; });
  it = free_.insert(it, ins);
  if (it != free_.begin()) {
    auto prev = it - 1;
    if (prev->off + prev->size == it->off) {
      prev->size += it->size;
      it = free_.erase(it);
      it = prev;
    }
  }
  if (it + 1 != free_.end()) {
    auto next = it + 1;
    if (it->off + it->size == next->off) {
      it->size += next->size;
      free_.erase(next);
    }
  }
  free_bytes_ += need;
  return true;
}

uint64_t PackedSlabArena::largest_free_span() const {
  uint64_t best = 0;
  for (const Span& s : free_) {
    if (s.size > best) best = s.size;
  }
  return best;
}

double PackedSlabArena::fragmentation() const {
  if (free_bytes_ == 0) return 0.0;
  const uint64_t largest = largest_free_span();
  return 1.0 - (static_cast<double>(largest) / static_cast<double>(free_bytes_));
}

PackedSlabArena::CapacityPlan PackedSlabArena::PlanCapacity(
    const std::vector<uint64_t>& item_sizes, uint64_t budget_bytes,
    uint32_t granularity) {
  CapacityPlan plan;
  if (item_sizes.empty() || budget_bytes == 0) return plan;
  const uint64_t g = granularity == 0 ? NC16_PAGE_ALIGN : granularity;
  const auto round_up = [g](uint64_t x) { return (x + g - 1) & ~(g - 1); };
  uint64_t max_size = 0;
  for (uint64_t s : item_sizes) {
    if (s > max_size) max_size = s;
  }
  const uint64_t fixed_slot = round_up(max_size);
  uint64_t packed_used = 0;
  uint64_t fixed_used = 0;
  for (uint64_t s : item_sizes) {
    const uint64_t need = round_up(s);
    if (packed_used + need <= budget_bytes) {
      packed_used += need;
      plan.packed_items++;
    }
    if (fixed_used + fixed_slot <= budget_bytes) {
      fixed_used += fixed_slot;
      plan.fixed_items++;
    }
  }
  plan.packed_bytes = packed_used;
  plan.fixed_bytes = fixed_used;
  // Bytes the fixed scheme wastes on the items the packed scheme fits.
  uint64_t fixed_for_packed = 0;
  for (uint64_t i = 0; i < plan.packed_items && i < item_sizes.size(); ++i) {
    fixed_for_packed += fixed_slot;
  }
  plan.saved_bytes = fixed_for_packed > packed_used ? fixed_for_packed - packed_used : 0;
  return plan;
}

}  // namespace nc16

// ---------------------------------------------------------------------------
// extern "C" wrappers for CPU-only unit tests (ctypes against
// libnc16_runtime_c.so). Opaque handle = new/delete of PackedSlabArena.
// ---------------------------------------------------------------------------
extern "C" {

void* nc16_arena_create(uint64_t capacity_bytes, uint32_t granularity) {
  if (capacity_bytes == 0) return nullptr;
  return new nc16::PackedSlabArena(capacity_bytes, granularity);
}

void nc16_arena_destroy(void* handle) {
  delete static_cast<nc16::PackedSlabArena*>(handle);
}

int nc16_arena_create_backing(void* handle, int try_memfd) {
  if (!handle) return -1;
  return static_cast<nc16::PackedSlabArena*>(handle)->CreateBacking(try_memfd != 0) ? 0 : -1;
}

int nc16_arena_import_memfd(void* handle, int fd) {
  if (!handle) return -1;
  return static_cast<nc16::PackedSlabArena*>(handle)->ImportMemfd(fd) ? 0 : -1;
}

int nc16_arena_using_memfd(void* handle) {
  if (!handle) return -1;
  return static_cast<nc16::PackedSlabArena*>(handle)->using_memfd() ? 1 : 0;
}

int64_t nc16_arena_alloc(void* handle, uint64_t size) {
  if (!handle) return -1;
  return static_cast<nc16::PackedSlabArena*>(handle)->Alloc(size);
}

int nc16_arena_free(void* handle, uint64_t off, uint64_t size) {
  if (!handle) return -1;
  return static_cast<nc16::PackedSlabArena*>(handle)->Free(off, size) ? 0 : -1;
}

uint64_t nc16_arena_free_bytes(void* handle) {
  if (!handle) return 0;
  return static_cast<nc16::PackedSlabArena*>(handle)->free_bytes();
}

uint64_t nc16_arena_largest_free_span(void* handle) {
  if (!handle) return 0;
  return static_cast<nc16::PackedSlabArena*>(handle)->largest_free_span();
}

uint64_t nc16_arena_oom_count(void* handle) {
  if (!handle) return 0;
  return static_cast<nc16::PackedSlabArena*>(handle)->oom_count();
}

double nc16_arena_fragmentation(void* handle) {
  if (!handle) return 0.0;
  return static_cast<nc16::PackedSlabArena*>(handle)->fragmentation();
}

void* nc16_arena_data(void* handle) {
  if (!handle) return nullptr;
  return static_cast<nc16::PackedSlabArena*>(handle)->data();
}

}  // extern "C"
