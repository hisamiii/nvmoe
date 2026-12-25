// Copyright 2026 NemoChonk-16G Contributors
// Unified Bit-Exact Warm-Prefill Orchestrator (`feat/warm-prefill-minmax`).
//
// Integrates three 100% bit-exact, <= 16.00 GiB acceleration pillars:
//   1. Exact Radix Prefix Skip (#878 + #882 F08 fix):
//      - 128-bit chained content hash + exact token-ID comparison (0 false hits)
//      - Full FP32-exact 32-layer GDP recurrent + conv state (31,653,888 B =
//        30.1875 MiB, memcmp == 0 — fixes #882 F08 BF16 truncation bug!)
//      - Full 8-layer DSA KV page table handles + hot tail KV + O_DIRECT KV
//        page rehydration (memcmp == 0 — fixes #882 F08 empty DSA KV bug!)
//      - Hardware SSE4.2 Castagnoli CRC32C verification + strict <= 128 MiB LRU
//   2. Dual-Horizon Prefill+Decode Hot Expert Pinning (#860 dual-ema+rls):
//      - Multi-horizon log_add_exp2 EMA (HL_fast=4, HL_mid=24, HL_slow=256) +
//        Online Geometric-Hazard RLS (gamma=0.60, H=16) + 3-band layer Lagrange
//        multipliers (1.15, 1.0, 1.0) + byte-size weighting (sz_beta=1.0).
//      - Strict truthful <= 16.00 GiB budget planner (accounting for all #882
//        F01 memory pools: dense RAM, real 98 MiB RLS/EMA, 30.19 MiB FP32 GDP,
//        Radix cache, DSA hot KV, <= 128 MiB staging ring, elastic activations,
//        and OS/HAL overhead) with 0 decode-cache evictions during prefill!
//   3. Zero-Bubble Cross-Layer io_uring (QD=16) Lookahead Pipeline:
//      - Strictly event-driven io_uring (SINGLE_ISSUER | DEFER_TASKRUN/COOP,
//        io_uring_submit_and_wait single-syscall batching, 0 SQPOLL/IOPOLL).
//      - Dedicated 4K-aligned <= 128 MiB staging ring with per-slot ownership:
//        while layer L computes resident experts and tail cold slabs,
//        asynchronously streams confidence-gated L+1 hot-union cold experts
//        (P_union(e) = 1 - exp(-B * p_hat) >= tau) or continuous exact-plan
//        multi-layer slabs without draining QD=16 between layers!
//      - Exact fp-contract=off deterministic router-slot FP32 scatter/gather
//        (0 ULP / memcmp == 0 vs naive token-major reference).

#ifndef NC16_RUNTIME_WARM_PREFILL_ENGINE_H_
#define NC16_RUNTIME_WARM_PREFILL_ENGINE_H_

#include <stddef.h>
#include <stdint.h>

#include "nc16_format.h"
#include "npu_prefill_stream.h"
#include "radix_prefix.h"

#ifdef __cplusplus
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

struct io_uring;

namespace nc16 {

// Exact 32-layer NemoChonk-Nano-95B-A7B GDP recurrent + conv element count:
//   32 * (24*128*64 + (4608 + 9216 + 3072)*3) = 7,913,472 elements
static constexpr uint64_t kGdpStateElements =
    32ULL * (24ULL * 128ULL * 64ULL + (4608ULL + 9216ULL + 3072ULL) * 3ULL);

// Full FP32-exact GDP state bytes (31,653,888 B = 30.1875 MiB, 0 truncation!).
static constexpr uint64_t kGdpStateFp32Bytes = kGdpStateElements * 4ULL;

// Native BF16 GDP state bytes (15,826,944 B = 15.09375 MiB; ONLY for natively
// BF16 callers — never used to truncate FP32 live states!).
static constexpr uint64_t kGdpStateBf16Bytes = kGdpStateElements * 2ULL;

// Explicit precision tag preventing accidental FP32->BF16 truncation (#882 F08).
enum class GdpStatePrecision : uint32_t {
  kFp32Exact = 1,
  kBf16Native = 2,
};

// ============================================================================
// 1. ExactRadixStateCache (#878 + #882 F08 FP32-exact GDP & DSA KV fix)
// ============================================================================

struct ExactRadixConfig {
  uint32_t chunk_tokens = 128;  // Fine-grained 64/128/256/512 chunk boundary
  uint64_t max_ram_bytes = kDefaultRadixMaxRamBytes;  // Strict hot RAM cap (e.g. 32-64 or 128 MiB)
  uint32_t max_slots = 0;       // 0 => bounded purely by max_ram_bytes
  bool verify_crc_on_restore = true;
  // Lossless FP32/BF16 compression + cost-aware eviction + O_DIRECT SSD spill
  RadixCompressionMode compression_mode = RadixCompressionMode::kNone;
  RadixEvictionPolicy eviction_policy = RadixEvictionPolicy::kCostAwareUtility;
  std::string radix_spill_path;
  uint64_t max_spill_bytes = kDefaultRadixMaxSpillBytes;
  bool spill_use_o_direct = true;
  bool promote_on_spill_restore = false;
  // Optional O_DIRECT backing file for full DSA KV page persistence/rehydration.
  std::string dsa_kv_backing_path;
  uint32_t dsa_n_layers = 8;
  uint32_t dsa_bytes_per_tok_per_layer = 512;  // 256 FP8 K + 256 FP8 V
  uint32_t dsa_tokens_per_page = 64;           // 32 KiB per page (4K-aligned)
  bool dsa_use_o_direct = true;
};

struct ExactRadixMatch {
  bool found = false;
  uint64_t node_id = 0;
  uint32_t matched_tokens = 0;
  uint32_t delta_tokens = 0;
  Hash128 content_hash = {};
  GdpStatePrecision gdp_precision = GdpStatePrecision::kFp32Exact;
  uint64_t gdp_bytes = 0;
  uint64_t stored_gdp_bytes = 0;
  uint32_t dsa_handle_count = 0;
  uint64_t dsa_hot_tail_bytes = 0;
  uint64_t indexer_tail_bytes = 0;
  bool on_ssd_spill = false;
};

struct ExactRadixPayload {
  GdpStatePrecision gdp_precision = GdpStatePrecision::kFp32Exact;
  uint32_t matched_tokens = 0;
  std::vector<uint8_t> gdp_state;          // Full FP32-exact (memcmp == 0)
  std::vector<DsaPageHandle> dsa_handles;  // Non-empty 8-layer DSA page table
  std::vector<uint8_t> dsa_hot_tail_kv;    // Unflushed partial/hot DSA KV tail
  std::vector<uint8_t> indexer_tail;       // Optional FP8 DSA indexer keys
  double restore_sec = 0.0;
};

// Exact Radix prefix state manager with FP32 GDP + full DSA KV page table and
// optional O_DIRECT io_uring DSA KV page backing/rehydration.
class ExactRadixStateCache {
 public:
  explicit ExactRadixStateCache(const ExactRadixConfig& config = ExactRadixConfig{});
  ~ExactRadixStateCache();
  ExactRadixStateCache(const ExactRadixStateCache&) = delete;
  ExactRadixStateCache& operator=(const ExactRadixStateCache&) = delete;

  void Clear();

  // Optional O_DIRECT KV ring page writer/reader so tests and runtime can
  // verify 100% bit-exact (memcmp == 0) cold+hot DSA KV page rehydration.
  int OpenKvBacking(const std::string& path, bool use_o_direct, bool truncate);
  void CloseKvBacking();
  bool HasKvBacking() const { return kv_fd_ >= 0 && kv_ring_init_; }
  uint32_t DsaPageBytes() const {
    return cfg_.dsa_bytes_per_tok_per_layer * cfg_.dsa_tokens_per_page;
  }

  // Writes a full 4K-aligned DSA KV page to the O_DIRECT KV backing file and
  // returns a populated DsaPageHandle with its exact ssd_offset.
  int WriteDsaKvPage(uint32_t layer_id, uint32_t page_index,
                     uint32_t valid_tokens, const uint8_t* page_data,
                     uint32_t page_bytes, DsaPageHandle* out_handle);

  // Rehydrates all DSA KV pages referenced by `handles` from the O_DIRECT KV
  // backing file via batched QD=16 io_uring into caller-supplied contiguous
  // buffer [handles.size() * DsaPageBytes()] (automatically 4K-aligned).
  int RehydrateDsaKvPages(const std::vector<DsaPageHandle>& handles,
                          std::vector<uint8_t>* out_pages_contiguous) const;

  // Transparent O_DIRECT SSD spill tier for cold Radix branches
  int OpenSpillBacking(const std::string& path, uint64_t max_spill_bytes,
                       bool use_o_direct = true);
  void CloseSpillBacking();
  bool HasSpillBacking() const { return cache_.HasSpillBacking(); }
  void SetCompressionMode(RadixCompressionMode mode) {
    cfg_.compression_mode = mode;
    cache_.SetCompressionMode(mode);
  }
  void SetEvictionPolicy(RadixEvictionPolicy policy) {
    cfg_.eviction_policy = policy;
    cache_.SetEvictionPolicy(policy);
  }

  // Zero-copy fork & COW 8-layer DSA KV page management
  int ForkBranch(uint64_t node_id, RadixBranchFork* out_fork) {
    return cache_.ForkCheckpoint(node_id, out_fork);
  }
  void ReleaseBranch(RadixBranchFork* fork) { cache_.ReleaseBranchFork(fork); }
  // Copy-on-write mutation of a DSA KV page in the backing file: if shared
  // (refcount > 1), writes updated `new_page_data` to a fresh 4K-aligned offset
  // and updates handle->ssd_offset; if exclusive (refcount == 1), updates in-place!
  int CowWriteDsaKvPage(DsaPageHandle* handle_in_out, uint32_t new_valid_tokens,
                        const uint8_t* new_page_data, uint32_t page_bytes);
  uint32_t GetKvPageRefCount(uint32_t layer_id, uint64_t ssd_offset) const {
    return cache_.GetKvPageRefCount(layer_id, ssd_offset);
  }
  uint64_t LiveKvPageCount() const { return cache_.LiveKvPageCount(); }
  int PinCheckpoint(uint64_t node_id, bool pinned) {
    return cache_.PinCheckpoint(node_id, pinned);
  }
  int DeleteCheckpoint(uint64_t node_id) {
    return cache_.DeleteCheckpoint(node_id);
  }

  // Insert an exact FP32 (or explicitly tagged BF16) GDP + DSA KV checkpoint.
  // Rejects silent FP32->BF16 truncation by storing exact raw bytes + precision tag
  // + hardware CRC32C over the entire envelope (all bytes accounted inside cache_).
  int SaveCheckpoint(const int32_t* token_ids, uint32_t token_count,
                     const uint8_t* gdp_state, uint64_t gdp_bytes,
                     GdpStatePrecision gdp_precision,
                     const DsaPageHandle* dsa_handles, uint32_t dsa_handle_count,
                     const uint8_t* dsa_hot_tail_kv = nullptr,
                     uint64_t dsa_hot_tail_bytes = 0,
                     const uint8_t* indexer_tail = nullptr,
                     uint64_t indexer_tail_bytes = 0,
                     uint64_t* out_node_id = nullptr,
                     double prefill_ms_saved = 0.0);

  // Match longest exact chunk-aligned prefix in prompt_ids[0..count-1].
  // Uses chained 128-bit hash + exact memcmp token verification.
  ExactRadixMatch MatchPrefix(const int32_t* prompt_ids, uint32_t count);

  // Restore full FP32 GDP state + DSA KV page table handles + hot tail KV +
  // indexer tail with hardware CRC32C verification (0 bit mismatches!).
  int RestoreCheckpoint(uint64_t node_id, ExactRadixPayload* out_payload);

  // Zero-intermediate-copy direct restore into caller-provided pre-allocated
  // FP32 GDP buffer + DSA handles buffer (avoids 30 MiB temp allocation/faults!).
  int RestoreInto(uint64_t node_id, uint8_t* out_gdp_state, uint64_t gdp_cap,
                  DsaPageHandle* out_dsa_handles, uint32_t max_dsa_handles,
                  uint8_t* out_dsa_hot_tail, uint64_t hot_tail_cap,
                  uint8_t* out_indexer_tail, uint64_t idx_tail_cap,
                  GdpStatePrecision* out_precision, uint64_t* out_gdp_bytes,
                  uint32_t* out_dsa_count, uint64_t* out_hot_tail_bytes,
                  uint64_t* out_idx_tail_bytes, double* out_restore_sec);

  // Combined match + restore helper returning delta_offset = matched_tokens.
  int MatchAndRestore(const int32_t* prompt_ids, uint32_t count,
                      ExactRadixMatch* out_match,
                      ExactRadixPayload* out_payload);

  const RadixPrefixStats& Stats() const { return cache_.Stats(); }
  uint64_t ResidentBytes() const { return cache_.ResidentBytes(); }
  uint32_t CachedCheckpoints() const { return cache_.CachedCheckpoints(); }
  uint32_t SpilledCheckpoints() const { return cache_.SpilledCheckpoints(); }
  const ExactRadixConfig& Config() const { return cfg_; }

 private:
  int KvWriteAligned(uint64_t offset, const void* buf, uint64_t len);
  int KvReadBatchAligned(
      const std::vector<std::pair<uint64_t, uint8_t*>>& ops,
      uint32_t page_bytes) const;

  ExactRadixConfig cfg_;
  RadixPrefixCache cache_;

  // Optional O_DIRECT io_uring KV ring backing for full page rehydration tests.
  int kv_fd_ = -1;
  std::unique_ptr<io_uring> kv_ring_;
  bool kv_ring_init_ = false;
  uint64_t kv_next_offset_ = 0;
};

// ============================================================================
// 2. DualHorizonExpertPinner (#860 dual-ema+rls + Truthful <= 16.00 GiB Cap)
// ============================================================================

struct DualHorizonConfig {
  uint32_t n_layers = kNc16DefaultMoeLayers;          // 28
  uint32_t n_experts = kNc16DefaultExpertsPerLayer;   // 512
  // #860 winning Dual-EMA + multi-turn session horizon:
  double hl_fast = 4.0;
  double w_fast = 1.0;
  double hl_mid = 24.0;
  double w_mid = 1.0;
  double hl_slow = 256.0;
  double w_slow = 0.5;
  // Online Geometric-Hazard RLS blend weight (#860: gamma=0.60, alpha=32.0)
  double rls_alpha = 32.0;
  // Byte-size efficiency exponent (#860: sz_beta = 1.0)
  double sz_beta = 1.0;
  // #860 3-band layer Lagrange multipliers: layers 0..8, 9..18, 19..27
  double band0_mult = 1.15;
  double band1_mult = 1.00;
  double band2_mult = 1.00;
  // Confidence threshold for causal L+1 hot-union lookahead:
  //   P_union(e in U_{L+1}^B) = 1 - exp(-(B / burst_dispersion) * p_hat) >= thresh
  // Empirically calibrated burst_dispersion = 3.0 accounts for intra-turn token
  // correlation so B=64 never wastes NVMe bandwidth on low-precision cold slabs
  // while B>=256 sustains >91-97% lookahead precision!
  double lookahead_conf_thresh = 0.80;
  double lookahead_burst_dispersion = 3.0;
};

// Truthful flowz13 <= 16.00 GiB RAM accounting (adhering strictly to #882 F01).
struct TruthfulBudgetConfig {
  double dense_ram_gib = 5.190;        // 5.881 (v3) | 5.250 (v4) | 5.190 (v5 Shift+K2)
  double live_gdp_fp32_mib = 30.1875;  // Exact FP32 live GDP state (not BF16!)
  double radix_cache_mib = 128.0;      // 4x FP32-exact Radix checkpoints <= 128 MiB
  double dsa_hot_kv_mib = 128.0;       // DSA hot KV + indexer cap
  double rls_ema_real_mib = 98.0;      // Real RLS total incl. batches/scratch (#882 F01!)
  double staging_ring_mib = 116.4;     // Dedicated prefill staging ring (<= 128 MiB)
  double prefill_act_mib = 72.0;       // 4K elastic [4096, 3, 3072] BF16 (288 MiB at 16K)
  double os_hal_overhead_mib = 244.0;  // Honest OS/Python/ROCr/HAL overhead (#882 F01!)
  double mean_expert_mib = 2.807;      // 3.107 (v3) | 2.838 (v4) | 2.807 (v5)
  double cap_gib = 16.00;
};

struct TruthfulBudgetResult {
  double non_pool_gib = 0.0;
  double max_pool_gib = 0.0;
  double total_gib = 0.0;
  uint32_t max_resident_slots = 0;
  uint8_t within_cap = 0;
};

TruthfulBudgetResult ComputeTruthfulBudget(const TruthfulBudgetConfig& cfg);

// Causal Dual-Horizon (Fast/Mid/Slow EMA + Online RLS) expert importance
// tracker & decode-protected resident mask builder.
class DualHorizonExpertPinner {
 public:
  explicit DualHorizonExpertPinner(const DualHorizonConfig& cfg = DualHorizonConfig{});

  void Reset();
  void SetSlabSizes(const std::vector<uint32_t>& slab_bytes_flat);
  void SetRlsPredictions(const float* rls_pred_flat, uint32_t count);

  // Observe one token's top-k routing across all layers [n_layers, topk] or a
  // batch of tokens [n_layers, n_tokens, topk] (strictly causal!).
  void ObserveToken(const int32_t* topk_ids_all_layers, uint32_t topk);
  void ObserveBatch(const int32_t* topk_ids_all_layers, uint32_t n_tokens,
                    uint32_t topk);

  // Compute current Dual-Horizon priority scores [n_layers * n_experts] and
  // estimated per-token activation probabilities p_hat [n_layers * n_experts].
  void ComputeScores(std::vector<double>* out_scores,
                     std::vector<double>* out_phat = nullptr) const;

  // Greedily build a resident mask [n_layers * n_experts] strictly respecting
  // `pool_budget_bytes` (and optional `max_slots`, 0 = byte-bounded only).
  // Returns number of pinned resident slots and exact pinned bytes.
  uint32_t BuildResidentMask(uint64_t pool_budget_bytes, uint32_t max_slots,
                             std::vector<uint8_t>* out_mask,
                             uint64_t* out_pinned_bytes = nullptr) const;

  // Select up to `max_lookahead` non-resident experts in `layer_id` whose
  // estimated union probability P_union = 1 - exp(-batch_tokens * p_hat) >=
  // lookahead_conf_thresh (causal L+1 hot-union lookahead!).
  std::vector<uint32_t> SelectLookaheadColdExperts(
      uint32_t layer_id, uint32_t batch_tokens,
      const uint8_t* layer_resident_mask, uint32_t max_lookahead,
      double conf_thresh_override = -1.0) const;

  int64_t ObservedTokens() const { return cur_tok_; }
  const DualHorizonConfig& Config() const { return cfg_; }

  // Per-layer per-token activation probability estimate p_hat[0..n_experts-1]
  // (used by HybridPrefillPredictor for Noisy-OR blending with H-OPT + CoAct).
  void ComputeLayerPhat(uint32_t layer_id, std::vector<double>* out_phat) const;

 private:
  static double LogAddExp2(double a, double b);

  DualHorizonConfig cfg_;
  uint32_t total_experts_ = 0;
  int64_t cur_tok_ = 0;

  double inv_hf_ = 0.0;
  double inv_hm_ = 0.0;
  double inv_hs_ = 0.0;
  // Running sum of decay weights for exact normalized p_hat estimation.
  double weight_norm_f_ = 0.0;
  double weight_norm_m_ = 0.0;
  double weight_norm_s_ = 0.0;

  std::vector<double> log_sf_;
  std::vector<double> log_sm_;
  std::vector<double> log_ss_;
  std::vector<uint32_t> slab_bytes_;
  std::vector<double> inv_sz_pow_;
  std::vector<double> layer_mult_;
  std::vector<float> rls_pred_;
};

// ============================================================================
// 2B. HybridPrefillPredictor (H-OPT M00..M05 + Cross-Layer CoAct + Dual-EMA+RLS)
// Strictly causal, < 5 MiB total RAM, unlocks 81-99% lookahead precision even
// at small B_delta = 16, 64, 128 where frequency-only EMA has 0% recall!
// ============================================================================

struct HybridPredictorConfig {
  uint32_t n_layers = kNc16DefaultMoeLayers;         // 28
  uint32_t n_experts = kNc16DefaultExpertsPerLayer;  // 512
  uint32_t hopt_layers = 6;                          // M00..M05
  uint64_t hopt_max_bytes = 3ULL * 1024 * 1024;      // <= 3.0 MiB
  double coact_dispersion = 20.0;
  double coact_weight = 0.85;
  double lookahead_conf_thresh = 0.75;
};

struct HybridLookaheadCandidate {
  uint32_t expert_id = 0;
  double prob = 0.0;
  uint8_t source_mask = 0;  // bit 0: EMA/RLS, bit 1: H-OPT, bit 2: CoAct
};

class HybridPrefillPredictor {
 public:
  explicit HybridPrefillPredictor(
      const HybridPredictorConfig& cfg = HybridPredictorConfig{},
      const DualHorizonConfig& ema_cfg = DualHorizonConfig{});

  void Reset();
  void SetSlabSizes(const std::vector<uint32_t>& slab_bytes_flat) {
    pinner_.SetSlabSizes(slab_bytes_flat);
  }
  void SetRlsPredictions(const float* rls_pred_flat, uint32_t count) {
    pinner_.SetRlsPredictions(rls_pred_flat, count);
  }

  // Causally observe a prompt/turn's token IDs [n_tokens] and 28-layer routing
  // [n_layers, n_tokens, topk]. Updates H-OPT (M00..M05), Cross-Layer
  // Co-Activation (L -> L+1), and Dual-Horizon EMA+RLS pinner.
  void ObservePrompt(const int32_t* token_ids,
                     const int32_t* topk_ids_all_layers, uint32_t n_tokens,
                     uint32_t topk);

  // Predict high-confidence non-resident cold experts for `target_layer`
  // strictly causally from:
  //   - `delta_token_ids[0..batch_tokens-1]` (known before Layer 0 -> H-OPT M00..M05)
  //   - `prev_layer_counts[0..n_experts-1]` (exact Layer L active multiset -> CoAct L+1)
  //   - `pinner_` Dual-EMA + RLS probabilities
  std::vector<HybridLookaheadCandidate> PredictColdUnion(
      uint32_t target_layer, uint32_t batch_tokens,
      const int32_t* delta_token_ids, const uint32_t* prev_layer_counts,
      const uint8_t* target_resident_mask, uint32_t max_candidates,
      double conf_thresh_override = -1.0) const;

  DualHorizonExpertPinner& Pinner() { return pinner_; }
  const DualHorizonExpertPinner& Pinner() const { return pinner_; }
  uint64_t MemoryBytes() const;

 private:
  static constexpr uint32_t kHoptTracked = 12;
  static constexpr uint32_t kCoactTopK = 16;

  struct HoptEntry {
    uint64_t key = 0;  // ((layer + 1) << 32) | uint32_t(tok_id), 0 = empty
    uint32_t tok_obs = 0;
    int16_t exps[kHoptTracked] = {-1, -1, -1, -1, -1, -1,
                                  -1, -1, -1, -1, -1, -1};
    uint16_t cnts[kHoptTracked] = {};
  };

  struct CoactPair {
    int16_t dst_exp = -1;
    uint16_t count = 0;
  };

  HybridPredictorConfig cfg_;
  DualHorizonExpertPinner pinner_;
  std::vector<HoptEntry> hopt_table_;
  uint32_t hopt_mask_ = 0;

  // Compact sparse co-activation table: [(n_layers-1) * n_experts * kCoactTopK]
  // 27 * 512 * 16 * 4 B = 884 KiB!
  std::vector<CoactPair> coact_table_;
  std::vector<uint32_t> coact_exp_obs_;  // [n_layers * n_experts]
};

// ============================================================================
// 3. WarmPrefillEngine (Coalesced Extent + Hybrid Lookahead io_uring Orchestrator)
// ============================================================================

struct WarmPrefillConfig {
  uint32_t n_moe_layers = kNc16DefaultMoeLayers;         // 28
  uint32_t n_experts = kNc16DefaultExpertsPerLayer;      // 512
  uint32_t queue_depth = 32U;                            // 16..64 (SN5000S coalesced opt)
  // Staging ring slots clamped strictly <= 128 MiB.
  // Default 36 slots * ~2.92 MiB = ~105 MiB (v5) / 116.4 MiB (v3) <= 128 MiB.
  uint32_t staging_slots = 36U;
  uint64_t slot_bytes = 0ULL;
  uint64_t max_staging_bytes = kPrefillMaxStagingRingBytes;  // <= 128 MiB
  uint32_t max_lookahead_per_layer = 16U;
  double lookahead_conf_thresh = 0.75;
  // LBA-sorted extent coalescing & gap-bridging knobs:
  //   max_extent_bytes: max contiguous O_DIRECT read size (default 16 MiB)
  //   max_gap_bytes   : 0 => lossless contiguous merge (0% wasted IO);
  //                     >0 => bridge resident/inactive gaps <= max_gap_bytes
  //   cqe_wait_nr     : batch CQE wait count (1..4) cutting submit_and_wait syscalls
  uint64_t max_extent_bytes = 8ULL * 1024ULL * 1024ULL;
  uint64_t max_gap_bytes = 0ULL;
  uint32_t cqe_wait_nr = 1U;
  bool enable_extent_coalescing = true;
  bool enable_l2_lookahead = true;
  bool use_o_direct = true;
  bool register_fixed_buffers = true;
  bool verify_slab_magic = true;
  bool use_defer_taskrun = false;  // COOP_TASKRUN avoids 1-CQE stall on SN5000S
};

struct WarmPrefillStats {
  uint64_t full_prompt_tokens = 0;
  uint64_t radix_matched_tokens = 0;
  uint64_t delta_tokens = 0;

  uint64_t active_experts = 0;
  uint64_t resident_experts = 0;
  uint64_t cold_experts = 0;
  uint64_t skipped_experts = 0;
  uint64_t token_expert_touches = 0;
  uint64_t resident_token_touches = 0;

  uint64_t cold_bytes_read = 0;
  uint64_t skipped_bytes = 0;
  uint64_t staging_ring_bytes = 0;

  // Coalescing & gap-bridging telemetry
  uint64_t coalesced_extents = 0;
  uint64_t gap_bridge_bytes = 0;
  uint64_t raw_io_bytes = 0;

  // Cross-layer lookahead telemetry
  uint64_t lookahead_submitted = 0;
  uint64_t lookahead_hits = 0;
  uint64_t lookahead_misses = 0;
  uint64_t lookahead_hit_bytes = 0;
  uint64_t lookahead_wasted_bytes = 0;
  uint64_t hopt_lookahead_submitted = 0;
  uint64_t coact_lookahead_submitted = 0;
  uint64_t l2_lookahead_submitted = 0;
  uint64_t inter_layer_drains = 0;

  uint64_t submit_and_wait_calls = 0;
  uint64_t wait_cqe_calls = 0;
  uint64_t io_errors = 0;
  uint64_t slab_magic_verified = 0;
  uint64_t decode_cache_evictions_delta = 0;
  uint8_t resident_first_ok = 1;
  uint8_t ascending_offset_ok = 1;

  double radix_restore_sec = 0.0;
  double plan_sec = 0.0;
  double wall_sec = 0.0;
  double io_wait_sec = 0.0;
  double compute_sec = 0.0;
  double scatter_sec = 0.0;
  double cold_gbps = 0.0;
  double effective_gbps = 0.0;  // useful cold_bytes_read / wall_sec
};

class WarmPrefillEngine {
 public:
  WarmPrefillEngine();
  ~WarmPrefillEngine();
  WarmPrefillEngine(const WarmPrefillEngine&) = delete;
  WarmPrefillEngine& operator=(const WarmPrefillEngine&) = delete;

  int OpenNc16(const std::string& nc16_path, const WarmPrefillConfig& config);
  int InitWithDescriptors(const std::vector<nc16_expert_desc_t>& descs,
                          const std::string& backing_path,
                          const WarmPrefillConfig& config);
  void Close();

  bool IsOpen() const { return initialized_; }
  bool HasBackingFile() const { return fd_ >= 0 && ring_initialized_; }

  // Build exact per-layer active union + resident-first + ascending-offset plan.
  int BuildLayerPlan(uint32_t layer_id, const int32_t* topk_ids,
                     const float* topk_weights, uint32_t batch_tokens,
                     uint32_t topk, const uint8_t* resident_mask,
                     LayerPrefillPlan* out_plan) const;

  // Mode A (Zero-Bubble Continuous Multi-Layer Streaming):
  // Streams cold experts across all `n_layers` through ONE continuous QD=16
  // O_DIRECT io_uring pipeline with ZERO inter-layer queue drains (0 bubbles,
  // 0 wasted lookahead bytes, single ascending LBA stream across .nc16!).
  int StreamPromptZeroBubble(const int32_t* topk_ids_all_layers,
                             uint32_t n_layers, uint32_t batch_tokens,
                             uint32_t topk,
                             const uint8_t* resident_mask_all_layers,
                             WarmPrefillStats* out_stats);

  // Mode B (Strictly Causal Cross-Layer Lookahead Streaming / Execution):
  // Executes layers L=0..n_layers-1 strictly sequentially (never inspecting
  // L+1's topk_ids until L finishes). While layer L computes resident experts
  // and tail cold slabs, asynchronously submits confidence-gated L+1 hot-union
  // cold experts (from `lookahead_lists[L+1]` or `pinner`) into the <= 128 MiB
  // staging ring!
  // If `compute_fn` is non-empty, executes full bit-exact FP32 compute +
  // deterministic slot-ordered reduction for all layers; otherwise runs pure
  // O_DIRECT NVMe streaming with magic verification.
  int ExecutePromptCausalLookahead(
      const int32_t* topk_ids_all_layers, const float* topk_weights_all_layers,
      uint32_t n_layers, uint32_t batch_tokens, uint32_t topk,
      const uint8_t* resident_mask_all_layers,
      const DualHorizonExpertPinner* pinner,
      const float* x_in_all_layers,  // nullptr => pure NVMe stream mode
      uint32_t dim, const ExpertComputeFn& compute_fn,
      float* y_out_all_layers, WarmPrefillStats* out_stats,
      const HybridPrefillPredictor* hybrid = nullptr,
      const int32_t* delta_token_ids = nullptr);

  // Fast C++ end-to-end multi-layer bit-exactness check (0 ULP, memcmp == 0 vs
  // naive token-major reference across all layers WITH active cross-layer
  // lookahead hits & misses enabled!).
  int VerifyMultiLayerParity(const int32_t* topk_ids_all_layers,
                             const float* topk_weights_all_layers,
                             uint32_t n_layers, uint32_t batch_tokens,
                             uint32_t topk,
                             const uint8_t* resident_mask_all_layers,
                             const DualHorizonExpertPinner* pinner,
                             const float* x_in_all_layers, uint32_t dim,
                             uint64_t* out_bit_mismatches,
                             double* out_max_abs_diff,
                             WarmPrefillStats* out_stats);

  const nc16_expert_desc_t* ExpertDesc(uint32_t layer_id,
                                       uint32_t expert_id) const;
  const std::vector<uint32_t>& AllSlabBytes() const { return slab_bytes_flat_; }
  const WarmPrefillConfig& Config() const { return cfg_; }
  const PrefillStagingRing& StagingRing() const { return staging_; }
  uint32_t MaxSlabBytes() const { return max_slab_bytes_; }
  bool FixedBuffersRegistered() const { return fixed_buffers_registered_; }
  bool DeferTaskrunEnabled() const { return defer_taskrun_enabled_; }

 private:
  enum class SlotState : uint8_t {
    kFree = 0,
    kInFlightCurrent = 1,
    kInFlightLookahead = 2,
    kReadyLookahead = 3,
  };

  struct StagingSlotMeta {
    SlotState state = SlotState::kFree;
    uint32_t layer_id = 0;
    uint32_t expert_id = 0;
    uint32_t cold_idx = 0;
    uint32_t expected_bytes = 0;
    uint32_t gen = 0;
    uint8_t stale = 0;  // 1 => in-flight lookahead miss, discard on completion
  };

  int InitIoUring(const std::string& path);
  void DestroyIoUring();
  int QueueSlotRead(uint32_t slot, uint64_t file_offset, uint32_t slab_bytes,
                    uint32_t gen);
  int SubmitPending();
  int SubmitAndWaitAndReap(uint32_t* out_slots, int32_t* out_res,
                           uint32_t max_out, uint32_t* out_count,
                           WarmPrefillStats* stats, uint32_t min_wait = 1U);
  int QueueExtentRead(uint32_t lease_id, uint64_t arena_off,
                      uint64_t file_offset, uint32_t read_bytes, uint32_t gen);
  bool VerifySlabHeader(const uint8_t* slab_ptr, uint32_t layer_id,
                        uint32_t expert_id) const;

  WarmPrefillConfig cfg_;
  bool initialized_ = false;
  int fd_ = -1;
  std::unique_ptr<io_uring> ring_;
  bool ring_initialized_ = false;
  bool fixed_buffers_registered_ = false;
  bool defer_taskrun_enabled_ = false;
  uint32_t in_flight_ = 0;
  uint32_t pending_sqes_ = 0;
  uint32_t next_gen_ = 1;
  uint32_t max_slab_bytes_ = 0;

  PrefillStagingRing staging_;
  std::vector<nc16_expert_desc_t> expert_descs_;
  std::vector<uint8_t> expert_desc_valid_;
  std::vector<uint32_t> slab_bytes_flat_;
};

}  // namespace nc16

extern "C" {
#endif  // __cplusplus

// ============================================================================
// Pure C ABI for Python ctypes (`engine/warm_prefill.py`)
// ============================================================================

typedef struct nc16_warm_prefill_stats_c {
  uint64_t full_prompt_tokens;
  uint64_t radix_matched_tokens;
  uint64_t delta_tokens;
  uint64_t active_experts;
  uint64_t resident_experts;
  uint64_t cold_experts;
  uint64_t skipped_experts;
  uint64_t token_expert_touches;
  uint64_t resident_token_touches;
  uint64_t cold_bytes_read;
  uint64_t skipped_bytes;
  uint64_t staging_ring_bytes;
  uint64_t lookahead_submitted;
  uint64_t lookahead_hits;
  uint64_t lookahead_misses;
  uint64_t lookahead_hit_bytes;
  uint64_t lookahead_wasted_bytes;
  uint64_t inter_layer_drains;
  uint64_t submit_and_wait_calls;
  uint64_t wait_cqe_calls;
  uint64_t io_errors;
  uint64_t slab_magic_verified;
  uint64_t decode_cache_evictions_delta;
  uint32_t resident_first_ok;
  uint32_t ascending_offset_ok;
  double radix_restore_sec;
  double plan_sec;
  double wall_sec;
  double io_wait_sec;
  double compute_sec;
  double scatter_sec;
  double cold_gbps;
  double effective_gbps;
} nc16_warm_prefill_stats_c_t;

// --- ExactRadixStateCache C ABI ---
void* nc16_wradix_create(uint32_t chunk_tokens, uint64_t max_ram_bytes,
                         uint32_t max_slots, int32_t verify_crc,
                         uint32_t dsa_n_layers, uint32_t dsa_bytes_per_tok,
                         uint32_t dsa_tokens_per_page);
void nc16_wradix_destroy(void* handle);
void nc16_wradix_clear(void* handle);
int32_t nc16_wradix_open_kv_backing(void* handle, const char* path,
                                    int32_t use_o_direct, int32_t truncate);
int32_t nc16_wradix_write_kv_page(void* handle, uint32_t layer_id,
                                  uint32_t page_index, uint32_t valid_tokens,
                                  const uint8_t* page_data, uint32_t page_bytes,
                                  void* out_handle);
int32_t nc16_wradix_rehydrate_kv_pages(void* handle, const void* handles,
                                       uint32_t handle_count,
                                       uint8_t* out_pages, uint64_t out_cap,
                                       uint64_t* out_bytes);
int32_t nc16_wradix_save(void* handle, const int32_t* token_ids,
                         uint32_t token_count, const uint8_t* gdp_state,
                         uint64_t gdp_bytes, uint32_t gdp_precision,
                         const void* dsa_handles, uint32_t dsa_handle_count,
                         const uint8_t* dsa_hot_tail_kv,
                         uint64_t dsa_hot_tail_bytes,
                         const uint8_t* indexer_tail,
                         uint64_t indexer_tail_bytes, uint64_t* out_node_id);
int32_t nc16_wradix_match(void* handle, const int32_t* prompt_ids,
                          uint32_t count, uint64_t* out_node_id,
                          uint32_t* out_matched_tokens,
                          uint32_t* out_delta_tokens, uint32_t* out_precision,
                          uint64_t* out_gdp_bytes,
                          uint32_t* out_dsa_handle_count,
                          uint64_t* out_dsa_hot_tail_bytes,
                          uint64_t* out_indexer_tail_bytes);
int32_t nc16_wradix_restore(void* handle, uint64_t node_id,
                            uint8_t* out_gdp_state, uint64_t gdp_cap,
                            void* out_dsa_handles, uint32_t max_dsa_handles,
                            uint8_t* out_dsa_hot_tail, uint64_t hot_tail_cap,
                            uint8_t* out_indexer_tail, uint64_t idx_tail_cap,
                            uint32_t* out_precision, uint64_t* out_gdp_bytes,
                            uint32_t* out_dsa_count,
                            uint64_t* out_hot_tail_bytes,
                            uint64_t* out_idx_tail_bytes,
                            double* out_restore_sec);
void nc16_wradix_stats(void* handle, uint64_t* out_resident_bytes,
                       uint64_t* out_peak_bytes, uint32_t* out_checkpoints,
                       uint64_t* out_hits, uint64_t* out_misses,
                       uint64_t* out_crc_errors, uint64_t* out_tokens_skipped);

// --- DualHorizonExpertPinner C ABI ---
void* nc16_pinner_create(uint32_t n_layers, uint32_t n_experts, double hl_fast,
                         double w_fast, double hl_mid, double w_mid,
                         double hl_slow, double w_slow, double rls_alpha,
                         double sz_beta, double band0_mult, double band1_mult,
                         double band2_mult, double lookahead_conf_thresh);
void nc16_pinner_destroy(void* handle);
void nc16_pinner_reset(void* handle);
void nc16_pinner_set_slab_sizes(void* handle, const uint32_t* slab_bytes,
                                uint32_t count);
void nc16_pinner_set_rls_pred(void* handle, const float* rls_pred,
                              uint32_t count);
void nc16_pinner_observe_batch(void* handle, const int32_t* topk_ids_all_layers,
                               uint32_t n_tokens, uint32_t topk);
uint32_t nc16_pinner_build_resident_mask(void* handle,
                                         uint64_t pool_budget_bytes,
                                         uint32_t max_slots, uint8_t* out_mask,
                                         uint64_t* out_pinned_bytes);

// --- WarmPrefillEngine C ABI ---
void* nc16_warm_engine_open_nc16(const char* nc16_path, uint32_t queue_depth,
                                 uint32_t staging_slots,
                                 uint64_t max_staging_bytes,
                                 uint32_t max_lookahead,
                                 double lookahead_conf_thresh,
                                 int32_t use_o_direct,
                                 int32_t verify_slab_magic);
void* nc16_warm_engine_create_synthetic(
    uint32_t n_layers, uint32_t n_experts, const uint64_t* file_offsets,
    const uint32_t* slab_bytes, const char* backing_path, uint32_t queue_depth,
    uint32_t staging_slots, uint64_t max_staging_bytes, uint32_t max_lookahead,
    double lookahead_conf_thresh, int32_t use_o_direct);
void nc16_warm_engine_close(void* handle);
int32_t nc16_warm_engine_info(void* handle, uint32_t* out_n_layers,
                              uint32_t* out_n_experts,
                              uint32_t* out_max_slab_bytes,
                              uint64_t* out_staging_bytes,
                              uint32_t* out_staging_slots,
                              int32_t* out_fixed_bufs,
                              int32_t* out_defer_taskrun);
int32_t nc16_warm_engine_get_all_slab_bytes(void* handle, uint32_t* out_slabs,
                                            uint32_t count);
int32_t nc16_warm_engine_stream_zero_bubble(
    void* handle, const int32_t* topk_ids_all_layers, uint32_t n_layers,
    uint32_t batch_tokens, uint32_t topk,
    const uint8_t* resident_mask_all_layers,
    nc16_warm_prefill_stats_c_t* out_stats);
int32_t nc16_warm_engine_stream_causal_lookahead(
    void* handle, const int32_t* topk_ids_all_layers, uint32_t n_layers,
    uint32_t batch_tokens, uint32_t topk,
    const uint8_t* resident_mask_all_layers, void* pinner_handle,
    nc16_warm_prefill_stats_c_t* out_stats);
int32_t nc16_warm_engine_verify_multilayer_parity(
    void* handle, const int32_t* topk_ids_all_layers,
    const float* topk_weights_all_layers, uint32_t n_layers,
    uint32_t batch_tokens, uint32_t topk,
    const uint8_t* resident_mask_all_layers, void* pinner_handle,
    const float* x_in_all_layers, uint32_t dim, uint64_t* out_bit_mismatches,
    double* out_max_abs_diff, nc16_warm_prefill_stats_c_t* out_stats);

// --- Extended Coalesced / Hybrid Prefill & Tiered Radix C ABI ---
int32_t nc16_wradix_configure_tiering(void* handle, uint32_t compression_mode,
                                      uint32_t eviction_policy,
                                      const char* spill_path,
                                      uint64_t max_spill_bytes,
                                      int32_t spill_use_o_direct);
int32_t nc16_wradix_pin(void* handle, uint64_t node_id, int32_t pinned);

void* nc16_hybrid_create(uint32_t n_layers, uint32_t n_experts,
                         double lookahead_conf_thresh);
void nc16_hybrid_destroy(void* handle);
void nc16_hybrid_set_slab_sizes(void* handle, const uint32_t* slab_bytes,
                                uint32_t count);
void nc16_hybrid_observe_prompt(void* handle, const int32_t* token_ids,
                                const int32_t* topk_ids_all_layers,
                                uint32_t n_tokens, uint32_t topk);
uint32_t nc16_hybrid_build_resident_mask(void* handle,
                                         uint64_t pool_budget_bytes,
                                         uint32_t max_slots, uint8_t* out_mask,
                                         uint64_t* out_pinned_bytes);

void* nc16_warm_engine_open_nc16_v2(const char* nc16_path, uint32_t queue_depth,
                                    uint32_t staging_slots,
                                    uint64_t max_staging_bytes,
                                    uint32_t max_lookahead,
                                    double lookahead_conf_thresh,
                                    uint64_t max_extent_bytes,
                                    uint64_t max_gap_bytes,
                                    uint32_t cqe_wait_nr,
                                    int32_t enable_coalescing,
                                    int32_t enable_l2_lookahead,
                                    int32_t use_o_direct,
                                    int32_t verify_slab_magic);

int32_t nc16_warm_engine_stream_zero_bubble_ext(
    void* handle, const int32_t* topk_ids_all_layers, uint32_t n_layers,
    uint32_t batch_tokens, uint32_t topk,
    const uint8_t* resident_mask_all_layers,
    nc16_warm_prefill_stats_c_t* out_stats, uint64_t* out_coalesced_extents,
    uint64_t* out_gap_bridge_bytes, uint64_t* out_raw_io_bytes);

int32_t nc16_warm_engine_stream_hybrid_lookahead(
    void* handle, const int32_t* topk_ids_all_layers,
    const int32_t* delta_token_ids, uint32_t n_layers, uint32_t batch_tokens,
    uint32_t topk, const uint8_t* resident_mask_all_layers,
    void* hybrid_handle, nc16_warm_prefill_stats_c_t* out_stats,
    uint64_t* out_coalesced_extents, uint64_t* out_hopt_sub,
    uint64_t* out_coact_sub, uint64_t* out_l2_sub);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // NC16_RUNTIME_WARM_PREFILL_ENGINE_H_
