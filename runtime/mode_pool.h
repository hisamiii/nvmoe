// Copyright 2026 NemoChonk-16G Contributors
// Dynamic prefill-mode RAM reclamation: clean mode-switch pool manager that
// lets prefill borrow decode-only RAM regions (Penumbra screen, DFlash2
// drafter, GDP spec ring) as extra expert-slab pool capacity, and restores
// them cleanly for decode, inside the hard <= 16.00 GiB truthful engine RAM
// cap with zero leaks.
//
// Design invariants:
//   - Every borrow is byte-accounted; EnterDecodeMode must restore exactly
//     what EnterPrefillMode lent (zero-leak checked on every transition).
//   - Truthful total (persistent + borrowed) never exceeds the 16.00 GiB cap;
//     transitions that would exceed it are rejected.
//   - Double-enter / double-exit / unbalanced transitions are hard errors.
//   - Pure CPU logic: unit-testable with 0% GPU / 0% NPU.

#ifndef NC16_RUNTIME_MODE_POOL_H_
#define NC16_RUNTIME_MODE_POOL_H_

#include <stddef.h>
#include <stdint.h>

#include <string>
#include <vector>

namespace nc16 {

// One decode-only RAM region that prefill may borrow while decode is idle.
struct ReclaimableRegion {
  std::string name;
  uint64_t bytes = 0;
  bool borrowed = false;
};

// Mode-switch pool manager for prefill <-> decode RAM borrowing.
//
// Usage:
//   ModeSwitchPoolManager m(/*cap_bytes=*/16.00 GiB, persistent_bytes);
//   m.AddRegion("penumbra_screen", 400 MiB);   // decode-only
//   m.AddRegion("dflash2_drafter", 232 MiB);   // decode-only
//   m.AddRegion("gdp_spec_ring",    29 MiB);   // decode-only
//   m.EnterPrefillMode();   // lends all regions to the expert slab pool
//   ... prefill runs with ExtraPoolBytes() more resident-expert capacity ...
//   m.EnterDecodeMode();    // restores every region, zero leaks

class ModeSwitchPoolManager {
 public:
  // `cap_bytes` is the hard truthful total-RAM cap (16.00 GiB engine budget);
  // `persistent_bytes` is RAM that is resident in BOTH modes (dense backbone,
  // base expert pool, RLS state, KV, workspace, OS overhead...).
  ModeSwitchPoolManager(uint64_t cap_bytes, uint64_t persistent_bytes);

  // Registers a decode-only region. Fails (returns false) when the region
  // would push the decode-mode truthful total over the cap.
  bool AddRegion(const std::string& name, uint64_t bytes);

  // Lends every registered region to the expert pool for prefill.
  // Returns false (no state change) on double-enter or cap violation.
  bool EnterPrefillMode();
  // Restores every borrowed region for decode. Returns false (no state
  // change) on double-exit or when regions are still checked out.
  bool EnterDecodeMode();

  bool in_prefill_mode() const { return in_prefill_; }
  uint64_t cap_bytes() const { return cap_bytes_; }
  uint64_t persistent_bytes() const { return persistent_bytes_; }

  // Bytes the expert slab pool may additionally use right now (0 in decode).
  uint64_t ExtraPoolBytes() const;
  // Extra resident expert slots at the given mean slab size.
  uint64_t ExtraSlots(uint64_t mean_slab_bytes) const {
    return mean_slab_bytes ? ExtraPoolBytes() / mean_slab_bytes : 0;
  }
  // Truthful total RAM in the current mode (persistent + non-borrowed
  // regions + borrowed regions, i.e. everything still allocated).
  uint64_t TruthfulTotalBytes() const;
  // Decode-mode truthful total (persistent + all regions resident).
  uint64_t DecodeTotalBytes() const;

  const std::vector<ReclaimableRegion>& regions() const { return regions_; }

  // Zero-leak audit: true when every region's borrowed flag matches the
  // current mode and no byte is accounted twice.
  bool AuditZeroLeak() const;

 private:
  uint64_t cap_bytes_;
  uint64_t persistent_bytes_;
  std::vector<ReclaimableRegion> regions_;
  bool in_prefill_ = false;
};

}  // namespace nc16

#endif  // NC16_RUNTIME_MODE_POOL_H_
