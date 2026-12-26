// Copyright 2026 NemoChonk-16G Contributors
// Dynamic prefill-mode RAM reclamation (see mode_pool.h).

#include "mode_pool.h"

#include <numeric>

namespace nc16 {

ModeSwitchPoolManager::ModeSwitchPoolManager(uint64_t cap_bytes,
                                             uint64_t persistent_bytes)
    : cap_bytes_(cap_bytes), persistent_bytes_(persistent_bytes) {}

bool ModeSwitchPoolManager::AddRegion(const std::string& name, uint64_t bytes) {
  if (in_prefill_) return false;  // no topology changes while borrowed
  for (const auto& r : regions_) {
    if (r.name == name) return false;
  }
  ReclaimableRegion r;
  r.name = name;
  r.bytes = bytes;
  regions_.push_back(r);
  return DecodeTotalBytes() <= cap_bytes_;
}

bool ModeSwitchPoolManager::EnterPrefillMode() {
  if (in_prefill_) return false;
  // Truthful total is mode-independent (regions stay allocated, only their
  // USE changes), so the cap check is against DecodeTotalBytes().
  if (DecodeTotalBytes() > cap_bytes_) return false;
  for (auto& r : regions_) r.borrowed = true;
  in_prefill_ = true;
  return AuditZeroLeak();
}

bool ModeSwitchPoolManager::EnterDecodeMode() {
  if (!in_prefill_) return false;
  for (auto& r : regions_) {
    if (!r.borrowed) return false;  // unbalanced checkout
    r.borrowed = false;
  }
  in_prefill_ = false;
  return AuditZeroLeak();
}

uint64_t ModeSwitchPoolManager::ExtraPoolBytes() const {
  if (!in_prefill_) return 0;
  uint64_t total = 0;
  for (const auto& r : regions_) {
    if (r.borrowed) total += r.bytes;
  }
  return total;
}

uint64_t ModeSwitchPoolManager::TruthfulTotalBytes() const {
  // Regions remain allocated in both modes; borrowing changes only which
  // subsystem may use them, so the truthful total is constant.
  return DecodeTotalBytes();
}

uint64_t ModeSwitchPoolManager::DecodeTotalBytes() const {
  uint64_t total = persistent_bytes_;
  for (const auto& r : regions_) total += r.bytes;
  return total;
}

bool ModeSwitchPoolManager::AuditZeroLeak() const {
  for (const auto& r : regions_) {
    if (r.borrowed != in_prefill_) return false;
    if (r.bytes == 0) return false;
  }
  return TruthfulTotalBytes() <= cap_bytes_;
}

}  // namespace nc16
