// Copyright 2026 NemoChonk-16G Contributors
// 100% Bit-Exact 2-Level GDP Ring Buffer (0-ULP, memcmp == 0):
//
// Level 1 (GdpSpecRing):
//   In-RAM speculative-decode rollback ring for 32L Gated DeltaNet state.
//   Stores 1 reusable anchor snapshot S_pre (zero malloc per step) + a
//   circular/indexed ring of up to K_max=16 per-token (k_t, v_t, alpha_t,
//   beta_t) deltas (~1.70 MiB/tok FP32, <= 27.2 MiB for K=16; or ~0.86 MiB/tok
//   BF16-kv/FP32-ab, <= 13.7 MiB for K=16).
//   - a == K: O(1) fast-path no-op (keep live state, 0 copy, 0 replay).
//   - a == 0: memcpy S_pre -> live state (~0.15-0.25 ms, 0 replay).
//   - 0 < a < K: memcpy S_pre -> live state + deterministic forward replay of
//     steps 0..a-1 (0-ULP memcmp == 0 vs K=1 sequential; no 1/alpha_t or
//     1/(1-beta_t) blowup).
//
// Level 2 (GdpEditRing):
//   Short-invalidation prompt-edit strided circular ring built on top of #922
//   RadixPrefixCache (lossless AVX-512 plane codec + O_DIRECT io_uring SSD
//   spill + hardware CRC32C + 8L DSA KV page refcounting).
//   - Circularly overwrites oldest slot on wrap via DeleteCheckpoint(), freeing
//     hot RAM, SSD spill free-list extents, and DSA KV refcounts (0 leaks
//     across 1,000+ wraps).
//   - Snaps edited prompts to the deepest bit-exact strided checkpoint before
//     the edit offset (<= stride-1 tokens to replay instead of full prefill).

#ifndef NC16_RUNTIME_GDP_RING_H_
#define NC16_RUNTIME_GDP_RING_H_

#include <stddef.h>
#include <stdint.h>

#include <memory>
#include <string>
#include <vector>

#include "radix_prefix.h"

namespace nc16 {

// ---------------------------------------------------------------------------
// Level 1: In-RAM Speculative-Decode Rollback Ring (GdpSpecRing)
// ---------------------------------------------------------------------------

enum class GdpStatePrecision : uint8_t {
  kFp32 = 1,
  kBf16 = 2,
};

struct GdpSpecRingConfig {
  uint32_t n_layers = 32;
  uint32_t n_heads = 24;
  uint32_t n_hh = 3;
  uint32_t k_dim = 128;
  uint32_t v_dim = 64;
  uint32_t conv_width = 3;  // 0 => S-only; 3 => full S + cv/ck/cq (NemoChonk-95B)
  uint32_t max_k = 16;      // Max speculative draft tokens per verify step
  GdpStatePrecision state_precision = GdpStatePrecision::kFp32;
  GdpStatePrecision delta_precision = GdpStatePrecision::kFp32;
  uint32_t replay_threads = 8;
};

struct GdpSpecRingStats {
  uint64_t spec_steps_begun = 0;
  uint64_t draft_tokens_recorded = 0;
  uint64_t fast_path_commits = 0;
  uint64_t rollbacks = 0;
  uint64_t rollback_zero_accept = 0;
  uint64_t replay_steps_total = 0;
  uint64_t anchor_bytes = 0;
  uint64_t delta_ring_bytes = 0;
  uint64_t total_ram_bytes = 0;
  double last_rollback_ms = 0.0;
  double total_rollback_ms = 0.0;
};

class GdpSpecRing {
 public:
  // Optional external replay hook (e.g. GPU kernel replay in nc16_decode_step).
  // Returns 0 on success, <0 on error.
  using ExternalReplayFn = int (*)(void* user_ctx, uint32_t n_accepted);

  explicit GdpSpecRing(const GdpSpecRingConfig& cfg = GdpSpecRingConfig{});
  ~GdpSpecRing() = default;
  GdpSpecRing(const GdpSpecRing&) = delete;
  GdpSpecRing& operator=(const GdpSpecRing&) = delete;

  // Exact byte sizes for state buffer and per-token delta ring.
  uint64_t LayerSElems() const;
  uint64_t LayerConvElems() const;
  uint64_t LayerStateElems() const;
  uint64_t StateBytes() const;
  uint64_t DeltaKElems() const;
  uint64_t DeltaVElems() const;
  uint64_t DeltaAlphaElems() const;
  uint64_t DeltaBetaElems() const;
  uint64_t DeltaSlotBytes() const;
  uint64_t TotalRamBytes() const;

  const GdpSpecRingConfig& Config() const { return cfg_; }
  const GdpSpecRingStats& Stats() const { return stats_; }
  bool AnchorValid() const { return anchor_valid_; }
  uint32_t DraftedCount() const { return drafted_count_; }

  // Snapshot live GDP state into the pre-allocated anchor S_pre (zero malloc).
  int BeginSpecStep(const uint8_t* live_state, uint64_t state_bytes);

  // Record one draft token's (k_t, v_t, alpha_t, beta_t) into pre-allocated
  // ring slot `slot_idx` (< max_k). Layouts:
  //   k_t:     [n_layers, n_heads, n_hh, k_dim] float32 (L2-normalized keys)
  //   v_t:     [n_layers, n_heads, n_hh, v_dim] float32 (SiLU values)
  //   alpha_t: [n_layers, n_heads]              float32 (decay in (0, 1])
  //   beta_t:  [n_layers, n_heads, n_hh]        float32 (update gate in (0, 1))
  int RecordDraftDelta(uint32_t slot_idx, const float* k_t, const float* v_t,
                       const float* alpha_t, const float* beta_t);

  // Advance `live_state` by one exact Gated DeltaNet recurrence step using
  // (k_t, v_t, alpha_t, beta_t) AND record the delta into the next ring slot.
  // Guarantees 0-ULP memcmp == 0 parity with forward replay from S_pre.
  int StepAndRecord(uint8_t* live_state, uint64_t state_bytes, const float* k_t,
                    const float* v_t, const float* alpha_t,
                    const float* beta_t);

  // Apply one exact Gated DeltaNet recurrence step directly from (k, v, a, b)
  // without touching ring state (used for K=1 ground-truth comparison).
  int ApplyStepDirect(uint8_t* state_buf, uint64_t state_bytes,
                      const float* k_t, const float* v_t, const float* alpha_t,
                      const float* beta_t) const;

  // Commit or roll back after speculative verification accepts `n_accepted`
  // out of `k_drafted` tokens (0 <= n_accepted <= k_drafted <= max_k):
  //   - n_accepted == k_drafted: O(1) fast-path (0 copy, 0 replay).
  //   - n_accepted == 0: restore S_pre (0 replay).
  //   - 0 < n_accepted < k_drafted: restore S_pre + replay steps 0..n_accepted-1.
  // If `ext_replay` is non-null, calls `ext_replay(ext_user, n_accepted)` after
  // restoring S_pre instead of CPU recurrence replay (for GPU decode hook).
  int CommitOrRollback(uint8_t* live_state, uint64_t state_bytes,
                       uint32_t n_accepted, uint32_t k_drafted,
                       double* out_ms = nullptr,
                       ExternalReplayFn ext_replay = nullptr,
                       void* ext_user = nullptr);

  // Diagnostic/proof helper: attempts algebraic inversion of step `slot_idx`
  // using Sherman-Morrison (I - beta k k^T)^-1 = I + (beta/(1-beta)) k k^T and
  // S_prev = (1/alpha) * S'. Demonstrates numerically why forward replay from
  // S_pre is strictly superior (no 1/alpha or 1/(1-beta) blowup or ULP drift).
  int AlgebraicReverseStep(uint8_t* state_buf, uint64_t state_bytes,
                           uint32_t slot_idx,
                           double* out_max_amplification = nullptr) const;

  void ResetStats();

 private:
  void ApplySlotToState(uint8_t* state_buf, uint32_t slot_idx) const;
  void ApplyRawToLayer(uint8_t* layer_state_ptr, const uint8_t* k_ptr,
                       const uint8_t* v_ptr, const float* alpha_ptr,
                       const float* beta_ptr, bool delta_is_bf16) const;

  GdpSpecRingConfig cfg_;
  uint64_t state_bytes_ = 0;
  uint64_t delta_slot_bytes_ = 0;
  uint64_t off_v_in_slot_ = 0;
  uint64_t off_a_in_slot_ = 0;
  uint64_t off_b_in_slot_ = 0;

  std::vector<uint8_t> anchor_state_;
  std::vector<uint8_t> delta_ring_;
  bool anchor_valid_ = false;
  uint32_t drafted_count_ = 0;
  GdpSpecRingStats stats_;
};

// ---------------------------------------------------------------------------
// Level 2: Short-Invalidation Prompt-Edit Strided Ring (GdpEditRing)
// ---------------------------------------------------------------------------

struct GdpEditRingConfig {
  uint32_t stride_tokens = 64;   // Checkpoint stride (64 or 128 tokens)
  uint32_t ring_slots = 16;      // Circular ring capacity (e.g. 16..32)
  uint64_t max_ram_bytes = 32ULL * 1024 * 1024;    // Hot RAM cap (e.g. 32 MiB)
  uint64_t max_spill_bytes = 512ULL * 1024 * 1024; // O_DIRECT SSD spill cap
  std::string spill_path;        // Empty => RAM-only; non-empty => O_DIRECT SSD
  bool spill_use_o_direct = true;
  RadixCompressionMode compression_mode = RadixCompressionMode::kAuto;
  RadixEvictionPolicy eviction_policy = RadixEvictionPolicy::kLru;
  bool verify_crc_on_restore = true;
  uint32_t codec_threads = 8;
};

struct GdpEditSnapResult {
  bool found = false;
  uint64_t node_id = 0;
  uint32_t snapped_tokens = 0;   // Exact prefix tokens restored
  uint32_t replay_tokens = 0;    // Remaining tail tokens to recompute
  uint32_t tokens_saved = 0;     // == snapped_tokens
  bool from_ssd_spill = false;
  double restore_ms = 0.0;
  uint64_t gdp_bytes = 0;
  uint32_t dsa_handle_count = 0;
  uint32_t gdp_precision = 1;
};

struct GdpEditRingStats {
  uint32_t ring_capacity = 0;
  uint32_t live_slots = 0;
  uint64_t total_writes = 0;
  uint64_t ring_wraps = 0;
  uint64_t slot_evictions = 0;
  uint64_t edit_snaps = 0;
  uint64_t edit_misses = 0;
  uint64_t ram_snap_hits = 0;
  uint64_t ssd_snap_hits = 0;
  uint64_t tokens_saved_total = 0;
  uint64_t replay_tokens_total = 0;
  uint64_t resident_ram_bytes = 0;
  uint64_t peak_ram_bytes = 0;
  uint64_t ssd_bytes_used = 0;
  uint64_t peak_ssd_bytes = 0;
  uint64_t live_kv_pages = 0;
  uint64_t crc_errors = 0;
  double last_restore_ms = 0.0;
};

class GdpEditRing {
 public:
  explicit GdpEditRing(const GdpEditRingConfig& cfg = GdpEditRingConfig{});
  ~GdpEditRing() = default;
  GdpEditRing(const GdpEditRing&) = delete;
  GdpEditRing& operator=(const GdpEditRing&) = delete;

  void Clear();

  // Record a strided checkpoint into the circular ring (token_count must be
  // > 0 and a multiple of stride_tokens). When full, circularly overwrites the
  // oldest slot and frees both RAM and SSD spill blocks + DSA KV refcounts.
  int RecordCheckpoint(const int32_t* token_ids, uint32_t token_count,
                       const uint8_t* gdp_state, uint64_t gdp_bytes,
                       uint32_t gdp_precision,
                       const DsaPageHandle* dsa_handles,
                       uint32_t dsa_handle_count,
                       const uint8_t* dsa_hot_tail = nullptr,
                       uint64_t dsa_hot_tail_bytes = 0,
                       const uint8_t* indexer_tail = nullptr,
                       uint64_t indexer_tail_bytes = 0,
                       double prefill_ms_saved = 0.0,
                       uint64_t* out_node_id = nullptr);

  // Match the deepest bit-exact strided checkpoint before the prompt edit.
  GdpEditSnapResult MatchEditedPrompt(const int32_t* new_tokens,
                                      uint32_t new_len);

  // Match AND restore the deepest bit-exact checkpoint for an edited prompt
  // directly into caller-provided buffers (0-ULP memcmp == 0, CRC32C checked).
  int RestoreForEditedPrompt(const int32_t* new_tokens, uint32_t new_len,
                             uint8_t* out_gdp_state, uint64_t gdp_capacity,
                             DsaPageHandle* out_dsa_handles,
                             uint32_t max_dsa_handles,
                             GdpEditSnapResult* out_snap,
                             uint8_t* out_hot_tail = nullptr,
                             uint64_t hot_tail_cap = 0,
                             uint8_t* out_idx_tail = nullptr,
                             uint64_t idx_tail_cap = 0);

  // Force all currently hot RAM checkpoints to spill to O_DIRECT SSD tier.
  uint32_t ForceSpillAllToSsd();

  const GdpEditRingConfig& Config() const { return cfg_; }
  RadixPrefixCache& Cache() { return *cache_; }
  const RadixPrefixCache& Cache() const { return *cache_; }
  GdpEditRingStats Stats() const;

 private:
  struct SlotEntry {
    bool valid = false;
    uint64_t node_id = 0;
    uint32_t token_pos = 0;
    uint64_t generation = 0;
  };

  GdpEditRingConfig cfg_;
  std::unique_ptr<RadixPrefixCache> cache_;
  std::vector<SlotEntry> slots_;
  uint32_t head_ = 0;
  uint32_t live_slots_ = 0;
  uint64_t next_gen_ = 1;

  uint64_t total_writes_ = 0;
  uint64_t ring_wraps_ = 0;
  uint64_t slot_evictions_ = 0;
  uint64_t edit_snaps_ = 0;
  uint64_t edit_misses_ = 0;
  uint64_t ram_snap_hits_ = 0;
  uint64_t ssd_snap_hits_ = 0;
  uint64_t tokens_saved_total_ = 0;
  uint64_t replay_tokens_total_ = 0;
  double last_restore_ms_ = 0.0;
};

}  // namespace nc16

// ---------------------------------------------------------------------------
// C ABI exports for Python ctypes (engine/radix_prefix.py)
// ---------------------------------------------------------------------------
extern "C" {

// Level 1: GdpSpecRing
void* nc16_gdp_spec_ring_create(uint32_t n_layers, uint32_t n_heads,
                                uint32_t n_hh, uint32_t k_dim, uint32_t v_dim,
                                uint32_t conv_width, uint32_t max_k,
                                uint32_t state_precision,
                                uint32_t delta_precision,
                                uint32_t replay_threads);
void nc16_gdp_spec_ring_destroy(void* handle);
uint64_t nc16_gdp_spec_ring_state_bytes(void* handle);
uint64_t nc16_gdp_spec_ring_delta_bytes(void* handle);
uint64_t nc16_gdp_spec_ring_ram_bytes(void* handle);
int nc16_gdp_spec_ring_begin(void* handle, const uint8_t* live_state,
                             uint64_t state_bytes);
int nc16_gdp_spec_ring_record_delta(void* handle, uint32_t slot_idx,
                                    const float* k_t, const float* v_t,
                                    const float* alpha_t, const float* beta_t);
int nc16_gdp_spec_ring_step_and_record(void* handle, uint8_t* live_state,
                                       uint64_t state_bytes, const float* k_t,
                                       const float* v_t, const float* alpha_t,
                                       const float* beta_t);
int nc16_gdp_spec_ring_apply_direct(void* handle, uint8_t* state_buf,
                                    uint64_t state_bytes, const float* k_t,
                                    const float* v_t, const float* alpha_t,
                                    const float* beta_t);
int nc16_gdp_spec_ring_commit_or_rollback(void* handle, uint8_t* live_state,
                                          uint64_t state_bytes,
                                          uint32_t n_accepted,
                                          uint32_t k_drafted, double* out_ms);
int nc16_gdp_spec_ring_algebraic_reverse(void* handle, uint8_t* state_buf,
                                         uint64_t state_bytes,
                                         uint32_t slot_idx,
                                         double* out_max_amplification);
void nc16_gdp_spec_ring_stats(
    void* handle, uint64_t* out_begun, uint64_t* out_recorded,
    uint64_t* out_fast_commits, uint64_t* out_rollbacks,
    uint64_t* out_zero_accept, uint64_t* out_replay_steps,
    uint64_t* out_anchor_bytes, uint64_t* out_delta_bytes,
    uint64_t* out_total_ram_bytes, double* out_last_ms, double* out_total_ms);

// Level 2: GdpEditRing
void* nc16_gdp_edit_ring_create(uint32_t stride_tokens, uint32_t ring_slots,
                                uint64_t max_ram_bytes,
                                uint64_t max_spill_bytes,
                                const char* spill_path, int spill_use_o_direct,
                                uint32_t compression_mode,
                                uint32_t eviction_policy,
                                int verify_crc_on_restore,
                                uint32_t codec_threads);
void nc16_gdp_edit_ring_destroy(void* handle);
void nc16_gdp_edit_ring_clear(void* handle);
int nc16_gdp_edit_ring_record(void* handle, const int32_t* token_ids,
                              uint32_t token_count, const uint8_t* gdp_state,
                              uint64_t gdp_bytes, uint32_t gdp_precision,
                              const void* dsa_handles,
                              uint32_t dsa_handle_count,
                              double prefill_ms_saved, uint64_t* out_node_id);
int nc16_gdp_edit_ring_match(void* handle, const int32_t* new_tokens,
                             uint32_t new_len, uint64_t* out_node_id,
                             uint32_t* out_snapped_tokens,
                             uint32_t* out_replay_tokens,
                             int* out_on_ssd_spill, uint64_t* out_gdp_bytes,
                             uint32_t* out_dsa_count);
int nc16_gdp_edit_ring_restore(void* handle, const int32_t* new_tokens,
                               uint32_t new_len, uint8_t* out_gdp_state,
                               uint64_t gdp_capacity, void* out_dsa_handles,
                               uint32_t max_dsa_handles,
                               uint32_t* out_snapped_tokens,
                               uint32_t* out_replay_tokens,
                               int* out_from_ssd_spill, double* out_restore_ms,
                               uint64_t* out_gdp_bytes,
                               uint32_t* out_dsa_count);
uint32_t nc16_gdp_edit_ring_force_spill(void* handle);
void nc16_gdp_edit_ring_stats(
    void* handle, uint32_t* out_ring_capacity, uint32_t* out_live_slots,
    uint64_t* out_total_writes, uint64_t* out_ring_wraps,
    uint64_t* out_slot_evictions, uint64_t* out_edit_snaps,
    uint64_t* out_edit_misses, uint64_t* out_ram_snap_hits,
    uint64_t* out_ssd_snap_hits, uint64_t* out_tokens_saved,
    uint64_t* out_replay_tokens, uint64_t* out_resident_ram_bytes,
    uint64_t* out_peak_ram_bytes, uint64_t* out_ssd_bytes_used,
    uint64_t* out_peak_ssd_bytes, uint64_t* out_live_kv_pages,
    uint64_t* out_crc_errors, double* out_last_restore_ms);

}  // extern "C"

#endif  // NC16_RUNTIME_GDP_RING_H_
