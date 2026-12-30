// Copyright 2026 NemoChonk-16G Contributors
// Strict <= 16.00 GiB (0 swap) process RAM accounting for #1166.
//
// Every resident engine region (dense BOs, expert slab pool, RLS state, KV,
// workspace, eviction guidance, protect mask, io_uring pools) is named and
// byte-accounted. Adding or resizing a region that would push the truthful
// total above the hard cap fails atomically (no partial state change), so the
// runtime can enforce the budget at init/update time instead of discovering
// OOM after a swap-less kernel kill.
#ifndef NC16_RUNTIME_RAM_BUDGET_H_
#define NC16_RUNTIME_RAM_BUDGET_H_

#include <stdint.h>

#include <string>
#include <vector>

namespace nc16 {

// 16.00 GiB hard cap (binary GiB, matching engine/config.py max_rss_gib).
constexpr uint64_t kNc16HardRamCapBytes = 16ULL * 1024ULL * 1024ULL * 1024ULL;

class RamBudget {
 public:
  struct Region {
    std::string name;
    uint64_t bytes = 0;
  };

  explicit RamBudget(uint64_t cap_bytes = kNc16HardRamCapBytes)
      : cap_bytes_(cap_bytes) {}

  // Adds a new named region. Returns false (no state change) when the name
  // already exists, the addition overflows, or the total would exceed the cap.
  bool Add(const char* name, uint64_t bytes) {
    if (!name || name[0] == '\0') return false;
    if (bytes > cap_bytes_ || total_bytes_ > cap_bytes_ - bytes) return false;
    for (const auto& r : regions_) {
      if (r.name == name) return false;
    }
    regions_.push_back({std::string(name), bytes});
    total_bytes_ += bytes;
    return true;
  }

  // Atomically resizes an existing region. Returns false (no state change)
  // if the region is missing or the new total would exceed the cap.
  bool Set(const char* name, uint64_t bytes) {
    if (!name) return false;
    for (auto& r : regions_) {
      if (r.name != name) continue;
      const uint64_t other = total_bytes_ - r.bytes;
      if (bytes > cap_bytes_ || other > cap_bytes_ - bytes) return false;
      total_bytes_ = other + bytes;
      r.bytes = bytes;
      return true;
    }
    return false;
  }

  // Removes a named region (frees its accounted bytes). Returns false if absent.
  bool Remove(const char* name) {
    if (!name) return false;
    for (size_t i = 0; i < regions_.size(); ++i) {
      if (regions_[i].name == name) {
        total_bytes_ -= regions_[i].bytes;
        regions_.erase(regions_.begin() + static_cast<std::ptrdiff_t>(i));
        return true;
      }
    }
    return false;
  }

  uint64_t cap_bytes() const { return cap_bytes_; }
  uint64_t TotalBytes() const { return total_bytes_; }
  uint64_t HeadroomBytes() const {
    return (total_bytes_ <= cap_bytes_) ? (cap_bytes_ - total_bytes_) : 0ULL;
  }
  bool WithinCap() const { return total_bytes_ <= cap_bytes_; }
  const std::vector<Region>& regions() const { return regions_; }

 private:
  uint64_t cap_bytes_ = kNc16HardRamCapBytes;
  uint64_t total_bytes_ = 0;
  std::vector<Region> regions_;
};

}  // namespace nc16

#endif  // NC16_RUNTIME_RAM_BUDGET_H_
