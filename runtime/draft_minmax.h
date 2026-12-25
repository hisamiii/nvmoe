// Copyright 2026 NemoChonk-16G Contributors
// C++20 Unified Minmaxed Speculative Drafting & Verification Engine:
//   - Tier 1: OmniSuffix-2026 (< 15 us CPU, 0 MiB model weights: Dual Recency
//     Blumer SAM + Prompt-to-Reply Rename Bijection + Escape-Calibrated PPM-C /
//     RECAP + H-OPT D>V M00..M05 Cold-Expert Prior).
//   - Tier 2: Pruned Q3_G64 DFlash2 (232.12 MiB dflash2_pruned.bin, 0-RAM
//     shared Penumbra Q4_G128 lm_head) with PEARL async NPU-draft / GPU-verify
//     overlap (0.0 ms exposed draft latency on full accept).
//   - Throughput-Optimal Arbiter: compares projected E[tok/s] of OmniSuffix,
//     DFlash2 (adaptive K in 1..16), NVMe-Sequoia micro-tree (admitting ONLY
//     cache-friendly siblings whose marginal SSD union clears Dinkelbach bar),
//     and K=1 (strict zero-regression Cascade + entropy + break-even guard).
//   - 100% Bit-Exact Verification & Rollback:
//       * Exact greedy & Leviathan/Sequoia sampling-without-replacement tree
//         verification with exact Xoshiro256++ RNG checkpoint/rollback.
//       * Cumulative SpecFit + HybridSpec mid-layer causal prefix truncation.
//       * Exact 32-layer GdpSpecRing + Twig DeltaProduct (gdp_hh=3) Tree-WY +
//         8-layer DsaKvRollbackRing (0-ULP memcmp == 0 across wrap-around).
//       * Exact MoE SSD expert-union deduplication & amortization telemetry.

#ifndef NC16_RUNTIME_DRAFT_MINMAX_H_
#define NC16_RUNTIME_DRAFT_MINMAX_H_

#include <stddef.h>
#include <stdint.h>

#include <array>
#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "gdp_ring.h"
#include "omni_suffix.h"
#include "pearl_dflash.h"
#include "suffix_trie.h"

namespace nc16 {

constexpr uint32_t kDraftMinmaxMaxK = 16;
constexpr uint32_t kDraftMinmaxMaxDraft = 15;
constexpr uint32_t kDraftMinmaxDFlashTaps = 5;
constexpr uint32_t kDraftMinmaxDsaLayers = 8;
constexpr uint32_t kDraftMinmaxDsaKvDim = 256;
constexpr uint64_t kHardRssCapBytes = 16ULL * 1024 * 1024 * 1024;

// Selected drafting source for a speculative step.
enum class DraftBackendKind : uint8_t {
  kK1Fallback = 0,
  kOmniSuffixSam = 1,
  kOmniSuffixRename = 2,
  kOmniSuffixPpm = 3,
  kDFlash2Fresh = 4,
  kDFlash2PearlAsync = 5,
  kHybridMicroTree = 6,
};

// Parsed & validated DF2P0001 header from models/dflash2-nemochonk/dflash2_pruned.bin.
struct DFlash2PrunedHeader {
  bool valid = false;
  uint32_t version = 0;
  uint32_t hidden_size = 0;
  uint32_t ffn_dim = 0;
  uint32_t num_layers = 0;
  uint32_t block_size = 0;
  uint32_t n_tensors = 0;
  uint32_t mask_token_id = 999;
  uint64_t file_bytes = 0;
  uint64_t payload_bytes = 0;
  uint64_t kv_scratch_bytes = 8ULL * 1024 * 1024;
  uint32_t target_layer_ids[kDraftMinmaxDFlashTaps] = {0, 10, 19, 29, 39};
  uint32_t target_blk44_after[kDraftMinmaxDFlashTaps] = {1, 12, 21, 31, 43};
  char quant_scheme[32] = {};
};

// Parses and validates DF2P0001 binary manifest without loading 232 MiB weights.
bool ParseDFlash2PrunedHeader(const char* path, DFlash2PrunedHeader* out,
                              std::string* err = nullptr);

// Exact <= 16.000 GiB process RSS budget accounting (NC16-v5 + DFlash2 + OmniSuffix).
struct DraftMemoryBudget {
  uint64_t dense_bf16_bytes = 0;
  uint64_t penumbra_lmhead_bytes = 0;  // Shared 0-extra-RAM with DFlash2!
  uint64_t dsa_gdp_io_bytes = 0;
  uint64_t rls_omni_bytes = 0;
  uint64_t dflash2_weights_bytes = 0;
  uint64_t dflash2_kv_scratch_bytes = 0;
  uint64_t gdp_spec_ring_bytes = 0;
  uint64_t dsa_kv_rollback_bytes = 0;
  uint64_t expert_cache_bytes = 0;
  uint32_t expert_cache_slots = 0;
  uint32_t evicted_experts = 0;
  uint64_t total_bytes = 0;
  uint64_t cap_bytes = kHardRssCapBytes;
  bool within_cap = false;
};

DraftMemoryBudget ComputeDraftMemoryBudget(
    uint64_t dflash2_weights_bytes, uint64_t dflash2_kv_bytes,
    uint64_t omni_ram_bytes, uint64_t gdp_spec_ring_bytes,
    uint64_t dsa_rollback_bytes, uint64_t cap_bytes = kHardRssCapBytes);

// Real NC16-v5 hardware-calibrated break-even curves accounting for 232.12 MiB
// pruned DFlash2 + 8 MiB KV scratch (84 evicted experts -> +3.99 MiB/tok tax).
std::vector<BreakEvenPoint> DefaultNc16V5DFlash232Decode3566Curve();
std::vector<BreakEvenPoint> DefaultNc16V5DFlash232WarmRepo3566Curve();
std::vector<BreakEvenPoint> DefaultNc16V5DFlash232Decode3403Curve();

// Raw block output from DFlash2 (232 MiB pruned Q3_G64 on idle XDNA2 NPU or CPU ref).
struct DFlash2CandidateBlock {
  uint32_t count = 0;  // <= kDraftMinmaxMaxK
  int32_t tokens[kDraftMinmaxMaxK] = {};
  float probs[kDraftMinmaxMaxK] = {};
  // Optional runner-up candidate per position for NVMe-Sequoia micro-tree forks.
  int32_t sib_tokens[kDraftMinmaxMaxK] = {-1, -1, -1, -1, -1, -1, -1, -1,
                                          -1, -1, -1, -1, -1, -1, -1, -1};
  float sib_probs[kDraftMinmaxMaxK] = {};
  // Normalized Shannon entropy H_j in [0, 1], or < 0 if unset (estimated from probs).
  float entropies[kDraftMinmaxMaxK] = {-1.f, -1.f, -1.f, -1.f, -1.f, -1.f,
                                       -1.f, -1.f, -1.f, -1.f, -1.f, -1.f,
                                       -1.f, -1.f, -1.f, -1.f};
  // Optional full distributions [count, vocab_size] for exact non-Dirac stochastic verify.
  std::vector<float> full_dists;
  uint32_t vocab_size = 0;
  double draft_latency_us = 0.0;
};

using DFlash2BlockCallback = std::function<DFlash2CandidateBlock(
    const int32_t* context, uint32_t context_len, uint32_t max_block_len)>;

// Unified proposal: represents K=1 fallback (num_nodes=1), adaptive linear chain
// (parent[i] = i - 1), OR confidence/entropy-gated NVMe-Sequoia micro-tree (W <= 16).
// Node 0 is ALWAYS the anchor token (currently committed input token).
struct DraftTreeProposal {
  uint32_t num_nodes = 1;  // Total nodes W in [1..kDraftMinmaxMaxK] (including root 0)
  uint32_t draft_len = 0;  // W - 1 drafted nodes (0 => pure K=1 fallback)
  uint32_t spine_len = 0;  // Depth of primary spine (== draft_len for linear chain)
  bool is_tree = false;    // True iff >= 1 sibling fork was admitted by NVMe-Sequoia

  DraftBackendKind backend = DraftBackendKind::kK1Fallback;
  OmniDraftSource omni_source = OmniDraftSource::kNone;
  uint32_t omni_match_len = 0;

  // Flat topological tree arrays (0 <= parent[i] < i for all i >= 1; parent[0] = -1).
  int32_t tokens[kDraftMinmaxMaxK] = {};
  int32_t parent[kDraftMinmaxMaxK] = {-1, 0, 1, 2, 3, 4, 5, 6,
                                      7,  8, 9, 10, 11, 12, 13, 14};
  uint8_t depth[kDraftMinmaxMaxK] = {};
  float step_probs[kDraftMinmaxMaxK] = {};
  float path_probs[kDraftMinmaxMaxK] = {};  // Cumulative P_path(i) for SpecFit gate

  // Always-available H-OPT decoupled horizon D <= 8 (even when draft_len == 0!).
  uint32_t horizon_len = 0;
  int32_t horizon_tokens[kMaxOmniHorizonLen] = {};

  // Arbitration & telemetry metadata
  double expected_alpha = 1.0;
  double alpha_star_e2e = 1.0;
  double projected_tok_s = 0.0;
  double k1_tok_s = 0.0;
  double exposed_draft_ms = 0.0;
  double step0_entropy = 0.0;
  uint64_t prefix_hash = 0;

  // Optional full per-node draft distributions [num_nodes, vocab_size] for node >= 1.
  std::vector<float> full_dists;
  uint32_t vocab_size = 0;
};

// Exact verification result over a linear chain OR NVMe-Sequoia micro-tree.
struct TreeVerifyResult {
  uint32_t emitted_count = 0;         // In [1, max_depth + 1]
  uint32_t accepted_draft_count = 0;  // In [0, max_depth]
  uint32_t accepted_path_len = 1;     // accepted_draft_count + 1 (includes root 0)
  uint32_t accepted_nodes[kDraftMinmaxMaxK] = {};
  int32_t emitted_tokens[kDraftMinmaxMaxK] = {};
  bool all_spine_accepted = false;
  bool took_sibling_branch = false;
  bool pearl_post_verify_hit = false;
  bool gdp_rolled_back = false;
  bool dsa_rolled_back = false;
  RngState post_rng_state = {};
};

// 100% bit-exact greedy argmax verifier for arbitrary ancestor-closed draft tree
// (lowest-index tie-break, identical to pure K=1 greedy).
// target_logits_flat has shape [prop.num_nodes, vocab_size].
TreeVerifyResult VerifyTreeGreedyExact(const DraftTreeProposal& prop,
                                       const float* target_logits_flat,
                                       uint32_t vocab_size);

// 100% mathematically identical stochastic tree verifier (Sequoia / Leviathan
// sampling without replacement across sibling forks + exact Xoshiro256++ PRNG
// checkpoint/rollback so rejected nodes never perturb RNG state).
// target_probs_flat has shape [prop.num_nodes, vocab_size].
TreeVerifyResult VerifyTreeStochasticExact(const DraftTreeProposal& prop,
                                           const float* target_probs_flat,
                                           uint32_t vocab_size, ExactRng* rng);

// Exact Twig (arXiv:2608.01651) Tree-WY verification generalized to NemoChonk-Nano's
// Gated DeltaProduct (gdp_hh=3) recurrence against ONE immutable S_pre.
// Computes all W node outputs in parallel AND commits the exact accepted path
// `commit_path[0..commit_path_len-1]` into `out_s_commit` (0-ULP vs K=1).
// Layouts:
//   s_pre / out_s_commit: [heads, kdim, vdim]
//   q_all:     [W, heads, kdim]
//   k_all:     [W, heads, hh, kdim]
//   v_all:     [W, heads, hh, vdim]
//   beta_all:  [W, heads, hh]
//   alpha_all: [W, heads]
//   out_y_all: [W, heads, vdim]
void DeltaProductTreeVerifyExact(
    uint32_t heads, uint32_t kdim, uint32_t vdim, uint32_t hh,
    uint32_t num_nodes, const int32_t* parent, const float* s_pre,
    const float* q_all, const float* k_all, const float* v_all,
    const float* beta_all, const float* alpha_all, float* out_y_all,
    const uint32_t* commit_path, uint32_t commit_path_len,
    float* out_s_commit);

// ---------------------------------------------------------------------------
// Exact 8-Layer DSA Hot-KV Speculative Rollback Ring (<= 256 KiB, 0-ULP!)
// ---------------------------------------------------------------------------
// Snapshots overwritten (K[256], V[256]) hot-ring entries BEFORE verify_k writes
// them, and restores all rejected entries (tok_idx >= n_accepted_inputs) in
// reverse order on rollback -> memcmp == 0 even across circular wrap-around!
class DsaKvRollbackRing {
 public:
  explicit DsaKvRollbackRing(uint32_t n_layers = kDraftMinmaxDsaLayers,
                             uint32_t max_k = kDraftMinmaxMaxK,
                             uint32_t kv_dim = kDraftMinmaxDsaKvDim);

  void BeginStep();

  // Save the pre-write (K, V) slot contents before writing speculative token `tok_idx`.
  int SaveBeforeWrite(uint32_t dsa_layer, uint32_t tok_idx, uint32_t slot_pos,
                      const float* prev_k, const float* prev_v);

  // Restore all saved slots with tok_idx >= n_accepted_inputs in reverse order
  // directly into `dsa_hot_kv_host` ([n_layers][2][max_hot_kv_tokens][kv_dim]).
  // Returns number of slots restored (0 when n_accepted_inputs == k_exec).
  uint32_t CommitOrRollback(uint32_t n_accepted_inputs, float* dsa_hot_kv_host,
                            uint32_t max_hot_kv_tokens);

  // Restore all saved slots whose tok_idx is NOT in `accepted_nodes[0..path_len-1]`
  // (and compact accepted tree path into contiguous ring slots starting at base_pos).
  uint32_t CommitOrRollbackTree(const uint32_t* accepted_nodes,
                                uint32_t path_len, float* dsa_hot_kv_host,
                                uint32_t max_hot_kv_tokens,
                                uint32_t token_pos_start);

  uint64_t MemoryBytes() const;
  uint64_t RollbackCount() const { return rollback_count_; }
  uint32_t SavedCount() const { return saved_count_; }

 private:
  struct SavedSlot {
    uint16_t dsa_layer = 0;
    uint16_t tok_idx = 0;
    uint32_t slot_pos = 0;
  };

  uint32_t n_layers_ = kDraftMinmaxDsaLayers;
  uint32_t max_k_ = kDraftMinmaxMaxK;
  uint32_t kv_dim_ = kDraftMinmaxDsaKvDim;
  uint32_t capacity_ = 0;
  uint32_t saved_count_ = 0;
  uint64_t rollback_count_ = 0;

  std::vector<SavedSlot> meta_;
  std::vector<float> saved_k_;  // [capacity_ * kv_dim_]
  std::vector<float> saved_v_;  // [capacity_ * kv_dim_]
};

// ---------------------------------------------------------------------------
// SSD MoE Expert-Union Batching & Amortization Tracker
// ---------------------------------------------------------------------------
struct ExpertUnionLayerStats {
  uint32_t k_tokens = 0;
  uint32_t raw_requests = 0;         // k_tokens * topk
  uint32_t unique_experts = 0;       // |Union_t topk(t)|
  uint32_t raw_cold_misses = 0;      // sum_t |cold(t)|
  uint32_t union_cold_misses = 0;    // |Union_t cold(t)| (actual SSD reads!)
  uint32_t cold_reads_saved = 0;     // raw_cold_misses - union_cold_misses
  uint32_t marginal_cold[kDraftMinmaxMaxK] = {};  // For SpecFit mid-layer gate
  int32_t unique_expert_ids[kDraftMinmaxMaxK * 10] = {};
  uint8_t unique_is_cold[kDraftMinmaxMaxK * 10] = {};
};

struct ExpertUnionTotals {
  uint64_t layers_evaluated = 0;
  uint64_t total_raw_requests = 0;
  uint64_t total_unique_experts = 0;
  uint64_t total_raw_cold_misses = 0;
  uint64_t total_union_cold_misses = 0;
  uint64_t total_cold_reads_saved = 0;
  double slab_mean_mib = 2.8222;

  double ExpertDedupRatio() const {
    return total_unique_experts > 0
               ? static_cast<double>(total_raw_requests) /
                     static_cast<double>(total_unique_experts)
               : 1.0;
  }
  double ColdAmortizationFactor() const {
    return total_union_cold_misses > 0
               ? static_cast<double>(total_raw_cold_misses) /
                     static_cast<double>(total_union_cold_misses)
               : 1.0;
  }
  double SsdMiBSaved() const {
    return static_cast<double>(total_cold_reads_saved) * slab_mean_mib;
  }
};

// Deduplicates experts across K tokens in one MoE layer and computes exact
// marginal cold misses for SpecFit mid-layer truncation + SSD amortization.
ExpertUnionLayerStats BatchExpertUnionLayer(
    const int32_t* topk_ids_flat, uint32_t k_tokens, uint32_t topk,
    const uint8_t* resident_mask_512, uint32_t n_experts = 512);

// ---------------------------------------------------------------------------
// Async DFlash2 NPU Draft Worker (Event-Driven std::thread, Zero Busy-Spin)
// ---------------------------------------------------------------------------
class AsyncDFlash2Worker {
 public:
  AsyncDFlash2Worker();
  ~AsyncDFlash2Worker();
  AsyncDFlash2Worker(const AsyncDFlash2Worker&) = delete;
  AsyncDFlash2Worker& operator=(const AsyncDFlash2Worker&) = delete;

  void Start(DFlash2BlockCallback cb);
  void Stop();
  bool IsRunning() const { return running_.load(std::memory_order_acquire); }

  uint64_t Submit(const int32_t* context, uint32_t context_len,
                  uint32_t max_block_len, uint64_t prefix_hash);
  void Cancel(uint64_t job_id);
  bool WaitResult(uint64_t job_id, DFlash2CandidateBlock* out_block,
                  uint64_t* out_prefix_hash = nullptr);
  bool IsReady(uint64_t job_id) const;

  uint64_t CompletedJobs() const {
    return completed_jobs_.load(std::memory_order_relaxed);
  }

 private:
  void WorkerLoop();

  mutable std::mutex mu_;
  std::condition_variable cv_req_;
  std::condition_variable cv_done_;
  std::thread thread_;
  DFlash2BlockCallback cb_;

  std::atomic<bool> running_{false};
  bool stop_requested_ = false;
  uint64_t next_job_id_ = 1;
  uint64_t cancelled_up_to_ = 0;
  uint64_t last_finished_id_ = 0;

  bool has_pending_ = false;
  uint64_t pending_id_ = 0;
  uint64_t pending_hash_ = 0;
  uint32_t pending_block_len_ = 0;
  std::vector<int32_t> pending_ctx_;

  bool has_result_ = false;
  uint64_t result_id_ = 0;
  uint64_t result_hash_ = 0;
  DFlash2CandidateBlock result_block_;

  std::atomic<uint64_t> completed_jobs_{0};
};

// ---------------------------------------------------------------------------
// Unified Minmaxed Hybrid Drafting Engine (OmniSuffix-2026 + DFlash2 + PEARL)
// ---------------------------------------------------------------------------
struct DraftMinmaxConfig {
  OmniConfig omni_cfg = OmniConfig{};

  // Master & backend toggles
  bool enable_speculation = true;
  bool enable_omni_suffix = true;
  bool enable_dflash2 = true;
  bool enable_pearl_async = true;       // NPU drafts next K while GPU verifies K
  bool enable_micro_tree = true;        // Confidence/entropy-gated NVMe-Sequoia forks
  bool use_repo_curve = false;          // false=decode, true=warm_repo

  // Adaptive K & DFlash2 (232.12 MiB pruned Q3_G64) calibration
  uint32_t max_k = 16;                  // Total batch K in [1..16]
  uint32_t dflash2_block_len = 16;      // Parallel block len on XDNA2 NPU
  uint32_t strong_omni_match_len = 6;   // L>=6 exact/rename OmniSuffix bypasses NPU
  double dflash2_draft_ms = 5.064;      // Measured 1-disp fused XDNA2 slope (or <=1.5 ms overlap)
  double dflash2_cal_init = 0.90;       // Initial confidence calibration multiplier
  double dflash2_cal_ema = 0.92;        // Online EMA for calibration factor
  double min_step0_prob = 0.48;         // Auto K=1 drop below this step-0 prob
  double max_draft_entropy = 0.68;      // Auto K=1 drop above this normalized entropy
  double breakeven_margin = 1.015;      // Require projected tok/s > K=1 * margin

  // NVMe-Sequoia micro-tree admission bounds (prevents wide-tree M_cold blowup!)
  uint32_t max_tree_forks = 3;          // Max secondary sibling branches admitted
  double tree_min_sib_prob = 0.14;      // Minimum runner-up prob to even consider
  double tree_max_parent_p1 = 0.88;     // Skip fork when top-1 is already >= 0.88
  double ssd_bw_gb_s = 6.00;            // SN5000S defrag barrier bandwidth
  double dense_delta_ms = 1.65;         // Dense GPU marginal ms per extra tree node

  // Cascade online utility safety guard (0% regression on high-entropy streams!)
  bool enable_cascade_guard = true;
  double cascade_ema_decay = 0.85;
  double cascade_min_utility = 0.96;
  uint32_t cascade_warmup_steps = 6;
  uint32_t cascade_max_cooldown = 32;

  // Hard RAM budget cap
  uint64_t rss_cap_bytes = kHardRssCapBytes;
  uint64_t dflash2_weights_bytes = 243393039ULL;  // 232.12 MiB default
  uint64_t dflash2_kv_bytes = 8ULL * 1024 * 1024;
};

struct DraftMinmaxStats {
  uint64_t total_steps = 0;
  uint64_t k1_fallback_steps = 0;
  uint64_t omni_sam_steps = 0;
  uint64_t omni_rename_steps = 0;
  uint64_t omni_ppm_steps = 0;
  uint64_t dflash2_fresh_steps = 0;
  uint64_t dflash2_pearl_steps = 0;
  uint64_t micro_tree_steps = 0;
  uint64_t tree_sibling_accepts = 0;
  uint64_t entropy_drops = 0;
  uint64_t breakeven_drops = 0;
  uint64_t cascade_cooldown_drops = 0;
  uint64_t total_drafted_nodes = 0;
  uint64_t total_accepted_draft = 0;
  uint64_t total_emitted_tokens = 0;
  uint64_t pearl_post_launches = 0;
  uint64_t pearl_post_hits = 0;
  uint64_t pearl_post_discards = 0;
  uint64_t mid_layer_truncations = 0;
  uint64_t gdp_rollbacks = 0;
  uint64_t dsa_rollbacks = 0;
  uint64_t orchestrator_ram_bytes = 0;
  double rolling_dflash_utility = 1.0;
  double online_dflash_cal = 0.90;
  double mean_propose_us = 0.0;
  ExpertUnionTotals expert_union = {};
};

class DraftMinmaxEngine {
 public:
  explicit DraftMinmaxEngine(const DraftMinmaxConfig& cfg = DraftMinmaxConfig{});
  ~DraftMinmaxEngine();
  DraftMinmaxEngine(const DraftMinmaxEngine&) = delete;
  DraftMinmaxEngine& operator=(const DraftMinmaxEngine&) = delete;

  // Load & validate packed 232 MiB dflash2_pruned.bin header (updates RAM budget).
  bool LoadDFlash2Manifest(const char* path, std::string* err = nullptr);

  // Register DFlash2 draft backend callback (XDNA2 NPU runner or CPU/trace ref).
  void SetDFlash2Callback(DFlash2BlockCallback cb);

  void Reset(bool clear_corpus = false, bool clear_persistent_recap = false);
  void SetEnabled(bool enabled) { cfg_.enable_speculation = enabled; }
  void SetDFlash2Enabled(bool enabled) { cfg_.enable_dflash2 = enabled; }
  void SetMicroTreeEnabled(bool enabled) { cfg_.enable_micro_tree = enabled; }
  void SetBreakEvenCurve(const std::vector<BreakEvenPoint>& curve);

  // Calibrated hardware break-even accessors.
  double AlphaStarE2E(uint32_t k_total) const;
  double MColdMiB(uint32_t k_total) const;
  double StepTimeMs(uint32_t k_total) const;
  DraftMemoryBudget MemoryBudget(uint64_t gdp_spec_ring_bytes = 0) const;

  // Context & telemetry ingestion.
  uint64_t AddCorpus(const int32_t* tokens, uint32_t count);
  void AppendSessionTokens(const int32_t* tokens, uint32_t count,
                           bool is_prompt = false);
  void ObserveTargetTopK(const int32_t* context, uint32_t context_len,
                         const int32_t* topk_tokens, const float* topk_probs,
                         uint32_t k);
  void ObserveLayerRouting(int32_t tok_id, uint32_t layer_idx,
                           const int32_t* active_experts, uint32_t topk);
  uint32_t PredictHorizonColdExperts(const int32_t* horizon_tokens,
                                     uint32_t horizon_len, uint32_t layer_idx,
                                     const uint8_t* resident_mask,
                                     int32_t* out_experts,
                                     uint32_t max_out) const;

  // Unified throughput-optimal hybrid proposal:
  //   - Queries OmniSuffix-2026 (< 15 us)
  //   - Checks PEARL async pre-drafted DFlash2 block (0 ms exposed!) or fresh DFlash2
  //   - Selects adaptive K in [1..max_k] via Dinkelbach E[tok/s] maximization
  //   - Optionally admits NVMe-Sequoia cache-friendly sibling forks using
  //     `resident_mask_m0_m5` (optional [6 * 512] residency bitmap)
  //   - Drops to pure K=1 on high-entropy / low-confidence / Cascade cooldown
  DraftTreeProposal Propose(const uint8_t* resident_mask_m0_m5 = nullptr);

  // PEARL async overlap: launch next-block DFlash2 draft on idle NPU thread
  // conditioned on optimistic full spine acceptance BEFORE GPU verification starts!
  uint64_t LaunchPostVerifyAsync(const DraftTreeProposal& prop);

  // Cumulative SpecFit + HybridSpec mid-layer causal prefix truncation BEFORE io_uring!
  uint32_t MidLayerTruncateSpecFit(uint32_t layer_idx, uint32_t n_layers,
                                   uint32_t k_cur, const float* path_probs,
                                   const uint32_t* marginal_cold_misses,
                                   double* cum_cold_slabs);

  // Record expert-union batching stats from one verified MoE layer.
  void RecordExpertUnionLayer(const ExpertUnionLayerStats& st);

  // 100% bit-exact greedy verify + PEARL resolution + GdpSpecRing / DsaKvRollback.
  TreeVerifyResult VerifyGreedy(
      const DraftTreeProposal& prop, const float* target_logits_flat,
      uint32_t vocab_size, uint64_t post_verify_job_id = 0,
      GdpSpecRing* gdp_ring = nullptr, uint8_t* live_gdp_state = nullptr,
      uint64_t gdp_state_bytes = 0, DsaKvRollbackRing* dsa_ring = nullptr,
      float* dsa_hot_kv_host = nullptr, uint32_t max_hot_kv_tokens = 0,
      uint32_t token_pos_start = 0, bool auto_append = true);

  // 100% bit-exact stochastic Sequoia/Leviathan verify + exact Xoshiro256++
  // rollback + PEARL resolution + GdpSpecRing / DsaKvRollback.
  TreeVerifyResult VerifyStochastic(
      const DraftTreeProposal& prop, const float* target_probs_flat,
      uint32_t vocab_size, ExactRng* rng, uint64_t post_verify_job_id = 0,
      GdpSpecRing* gdp_ring = nullptr, uint8_t* live_gdp_state = nullptr,
      uint64_t gdp_state_bytes = 0, DsaKvRollbackRing* dsa_ring = nullptr,
      float* dsa_hot_kv_host = nullptr, uint32_t max_hot_kv_tokens = 0,
      uint32_t token_pos_start = 0, bool auto_append = true);

  // Direct observation hook when external runtime (e.g. nc16_decode_verify_k)
  // performs verification and reports accepted count + emitted tokens.
  void ObserveExternalVerification(const DraftTreeProposal& prop,
                                   uint32_t executed_draft_len,
                                   uint32_t accepted_draft_count,
                                   const int32_t* emitted_tokens,
                                   uint32_t emitted_count,
                                   uint64_t post_verify_job_id = 0,
                                   bool auto_append = true);

  void ClearPearlCache();
  bool HasPearlCachedDraft() const { return pearl_cache_valid_; }
  uint64_t CurrentPrefixHash() const;
  uint64_t OrchestratorRamBytes() const;

  OmniSuffixEngine& Omni() { return omni_; }
  const OmniSuffixEngine& Omni() const { return omni_; }
  DsaKvRollbackRing& DsaRollback() { return dsa_rollback_; }
  const DFlash2PrunedHeader& DFlash2Header() const { return dflash_hdr_; }
  const DraftMinmaxConfig& Config() const { return cfg_; }
  const DraftMinmaxStats& Stats() const { return stats_; }

 private:
  // Build optimal adaptive-K linear spine + optional NVMe-Sequoia sibling forks.
  DraftTreeProposal BuildDFlash2Proposal(
      const DFlash2CandidateBlock& blk, bool from_pearl_cache,
      const uint8_t* resident_mask_m0_m5, bool* out_entropy_drop,
      bool* out_breakeven_drop) const;

  // Estimate marginal cold-expert MiB for admitting sibling token `sib_tok`
  // alongside existing tree tokens using H-OPT M00..M05 routing prior.
  double EstimateSiblingMarginalColdMiB(
      int32_t sib_tok, const DraftTreeProposal& tree,
      const uint8_t* resident_mask_m0_m5) const;

  void ResolvePostVerify(const DraftTreeProposal& prop,
                         const int32_t* emitted_tokens, uint32_t emitted_count,
                         bool all_spine_accepted, uint64_t post_job_id,
                         TreeVerifyResult* out);
  void UpdateOnlineMetrics(const DraftTreeProposal& prop,
                           uint32_t executed_draft_len,
                           uint32_t accepted_draft_count,
                           uint32_t emitted_count);

  DraftMinmaxConfig cfg_;
  std::vector<BreakEvenPoint> curve_;
  OmniSuffixEngine omni_;
  DsaKvRollbackRing dsa_rollback_;
  DFlash2PrunedHeader dflash_hdr_;

  std::vector<int32_t> session_tokens_;
  DFlash2BlockCallback dflash_cb_;
  AsyncDFlash2Worker async_worker_;

  // PEARL post-verify pre-drafted block cache (0.0 ms exposed on exact hit).
  bool pearl_cache_valid_ = false;
  uint64_t pearl_cache_prefix_hash_ = 0;
  DFlash2CandidateBlock pearl_cached_block_;

  // Online calibration + Cascade utility safety guard.
  double online_cal_ = 0.90;
  double cascade_u_ema_ = 1.0;
  uint64_t cascade_obs_ = 0;
  uint32_t cascade_cooldown_remaining_ = 0;
  uint32_t cascade_backoff_len_ = 1;
  double ema_dflash_tok_s_ = 28.0;
  double total_propose_us_ = 0.0;

  DraftMinmaxStats stats_;
};

}  // namespace nc16

// ---------------------------------------------------------------------------
// C ABI exports for Python ctypes (engine/draft_minmax.py) & C callers
// ---------------------------------------------------------------------------
extern "C" {

typedef uint32_t (*nc16_draft_minmax_dflash2_cb_t)(
    void* user_data, const int32_t* context, uint32_t context_len,
    uint32_t max_block_len, int32_t* out_tokens, float* out_probs,
    int32_t* out_sib_tokens, float* out_sib_probs, float* out_entropies);

void* nc16_draft_minmax_create(uint32_t max_k, int enable_omni_suffix,
                               int enable_dflash2, int enable_pearl_async,
                               int enable_micro_tree, int use_repo_curve,
                               double dflash2_draft_ms, double max_entropy,
                               double breakeven_margin);
void nc16_draft_minmax_destroy(void* handle);
void nc16_draft_minmax_reset(void* handle, int clear_corpus,
                             int clear_persistent_recap);
void nc16_draft_minmax_set_enabled(void* handle, int enabled);
void nc16_draft_minmax_set_dflash2_callback(void* handle,
                                            nc16_draft_minmax_dflash2_cb_t cb,
                                            void* user_data);
int nc16_draft_minmax_load_dflash2_manifest(void* handle, const char* path,
                                            uint64_t* out_file_bytes,
                                            uint32_t* out_ffn_dim,
                                            uint32_t* out_n_tensors);

// Returns underlying OmniSuffixEngine* handle for direct attachment to nc16_decode_step.
void* nc16_draft_minmax_omni_handle(void* handle);

uint64_t nc16_draft_minmax_add_corpus(void* handle, const int32_t* tokens,
                                      uint32_t count);
void nc16_draft_minmax_append_session(void* handle, const int32_t* tokens,
                                      uint32_t count, int is_prompt);
void nc16_draft_minmax_observe_topk(void* handle, const int32_t* context,
                                    uint32_t context_len,
                                    const int32_t* topk_tokens,
                                    const float* topk_probs, uint32_t k);
void nc16_draft_minmax_observe_routing(void* handle, int32_t tok_id,
                                       uint32_t layer_idx,
                                       const int32_t* active_experts,
                                       uint32_t topk);

// Propose adaptive chain or NVMe-Sequoia micro-tree. Returns num_nodes in [1..16].
uint32_t nc16_draft_minmax_propose(
    void* handle, const uint8_t* resident_mask_m0_m5, int32_t* out_tokens_16,
    int32_t* out_parent_16, float* out_step_probs_16, float* out_path_probs_16,
    int32_t* out_horizon_8, uint32_t* out_horizon_len, uint8_t* out_backend,
    uint8_t* out_omni_source, uint32_t* out_omni_match_len, int* out_is_tree,
    double* out_expected_alpha, double* out_projected_tok_s,
    double* out_exposed_draft_ms, uint64_t* out_prefix_hash);

uint64_t nc16_draft_minmax_launch_post_verify(void* handle,
                                              const int32_t* tokens_16,
                                              const int32_t* parent_16,
                                              uint32_t num_nodes,
                                              uint8_t backend,
                                              uint64_t prefix_hash);

uint32_t nc16_draft_minmax_mid_layer_truncate(
    void* handle, uint32_t layer_idx, uint32_t n_layers, uint32_t k_cur,
    const float* path_probs, const uint32_t* marginal_cold_misses,
    double* cum_cold_slabs);

void nc16_draft_minmax_observe_external(
    void* handle, const int32_t* tokens_16, const int32_t* parent_16,
    uint32_t num_nodes, uint8_t backend, uint8_t omni_source,
    uint32_t omni_match_len, uint64_t prefix_hash, uint32_t executed_draft_len,
    uint32_t accepted_draft_count, const int32_t* emitted_tokens,
    uint32_t emitted_count, uint64_t post_verify_job_id, int auto_append);

uint32_t nc16_draft_minmax_verify_tree_greedy(
    const int32_t* tokens_16, const int32_t* parent_16, uint32_t num_nodes,
    const float* target_logits_flat, uint32_t vocab_size,
    int32_t* out_emitted_16, uint32_t* out_accepted_nodes_16,
    uint32_t* out_accepted_draft_count, int* out_took_sibling);

uint32_t nc16_draft_minmax_verify_tree_stochastic(
    const int32_t* tokens_16, const int32_t* parent_16,
    const float* step_probs_16, uint32_t num_nodes,
    const float* target_probs_flat, uint32_t vocab_size, void* rng_handle,
    int32_t* out_emitted_16, uint32_t* out_accepted_nodes_16,
    uint32_t* out_accepted_draft_count, int* out_took_sibling);

void nc16_draft_minmax_memory_budget(void* handle, uint64_t gdp_spec_ring_bytes,
                                     uint64_t out_u64[11], int* out_within_cap);

void nc16_draft_minmax_stats(void* handle, uint64_t out_u64[26],
                             double out_f64[5]);

}  // extern "C"

#endif  // NC16_RUNTIME_DRAFT_MINMAX_H_
