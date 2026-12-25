// Copyright 2026 NemoChonk-16G Contributors
// C++20 PEARL (arXiv:2408.11850) Async NPU-Draft / GPU-Verify Orchestrator &
// Hybrid Confidence-Adaptive SuffixDecoding + NVMe-DFlash-80M-NPU Router
// (arXiv:2602.06036 + results/frontier_spec_2026.md #887).
//
// Strict invariants (100% BIT-EXACT, <= 16.00 GiB cap, zero merge conflicts):
//   1. 2-Tier Confidence-Adaptive Draft Controller:
//        - Tier 1 (SuffixTrie, #878, ~4 us, 0 MiB model RAM): checked first;
//          fires when L_match >= min_match_len and E[alpha] > alpha*_E2E(K).
//        - Tier 2 (Async DFlash-80M-NPU, linear chain K=1..12, NO wide trees):
//          fires on novel unseen tokens using Dinkelbach path-probability
//          cutoff P_path(k) >= tau_d and hardware E2E break-even selection.
//        - Auto K=1 Fallback (0% slowdown on adversarial/random streams):
//          drops to K=1 whenever draft entropy exceeds threshold, step-0
//          confidence misses break-even, or Cascade online utility U_spec < 1
//          triggers exponential backoff cooldown.
//   2. Exact PEARL (arXiv:2408.11850) Pre-Verify + Post-Verify Pipelining:
//        - Event-driven std::thread async draft worker (zero busy-spin,
//          cleanly joined on destruction -> stray_procs = 0).
//        - Pre-verify checks head draft x_0 while NPU drafts tail [x_1..x_{d-1}]
//          in parallel; on head reject, cancels tail immediately (0 tail verify).
//        - Post-verify launches next-block NPU draft concurrently with current
//          GPU verification; on full accept + exact bonus match, consumes next
//          draft with 0.0 us exposed draft latency.
//   3. 100% Bit-Exact Greedy & Leviathan Stochastic Verification + Exact GDP
//      Recurrent-State Rollback (memcmp == 0 vs pure K=1 across full accept,
//      0 accept, partial accept, mid-layer truncation, and PEARL aborts).

#ifndef NC16_RUNTIME_PEARL_DFLASH_H_
#define NC16_RUNTIME_PEARL_DFLASH_H_

#include <stddef.h>
#include <stdint.h>

#include <atomic>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "suffix_trie.h"

namespace nc16 {

constexpr uint32_t kMaxDFlashBlockLen = 16;
constexpr uint32_t kDefaultDFlashMaxDraftLen = 11;  // K = 1 + 11 = 12 (linear chain!)
constexpr uint64_t kDFlash80MInt4BudgetBytes = 80ULL * 1024 * 1024;
constexpr uint64_t kDFlash150MBfp16BudgetBytes = 150ULL * 1024 * 1024;

// Operational pipelining mode for PEARL async NPU-draft / GPU-verify overlap.
enum class PearlPipelineMode : uint8_t {
  kSyncNoOverlap = 0,     // Synchronous draft then verify (baseline)
  kPostVerifyOnly = 1,    // #887 NVMe-MoE optimal: post-verify async overlap only
  kPreAndPostVerify = 2,  // Full PEARL (arXiv:2408.11850) pre-verify + post-verify
};

// Selected drafting tier for a decode step.
enum class DraftTier : uint8_t {
  kFallbackK1 = 0,       // Pure K=1 (entropy/break-even/Cascade/disabled fallback)
  kSuffixTrie = 1,       // Tier 1: zero-weight SuffixDecoding (#878)
  kDFlashNpu = 2,        // Tier 2: fresh DFlash-80M parallel block draft (linear chain)
  kPearlPreDrafted = 3,  // Tier 2 hit: PEARL post-verify pre-drafted block (0 ms exposed!)
};

// Calibrated NC16-v4 + Q3_G64 CS break-even curves from results/frontier_spec_2026.md
// (Table 1.1 + Sec 1.2 + Exp 5, including 80 MiB INT4 drafter cache tax).
std::vector<BreakEvenPoint> DefaultDFlash80MDecodeCurve();
std::vector<BreakEvenPoint> DefaultDFlash80MWarmRepoCurve();

// Deterministic 64-bit SplitMix rolling hash of a token prefix for PEARL
// post-verify cache validation (detects any prefix divergence in O(1)/O(tail)).
uint64_t HashTokenPrefix(const int32_t* tokens, uint32_t count);

// Normalized Shannon entropy in [0, 1] of a categorical probability row.
double ComputeNormalizedEntropy(const float* probs, uint32_t vocab_size);

// Conservative normalized binary-entropy proxy when only top-1 prob p is given.
double EstimateEntropyFromTop1(double top1_prob, uint32_t vocab_size = 262144);

// Configuration for the Hybrid SuffixDecoding + NVMe-DFlash-80M-NPU + PEARL router.
struct PearlDFlashConfig {
  SuffixConfig suffix_cfg = SuffixConfig{};

  // DFlash-80M linear-chain draft controls (NO wide trees!).
  uint32_t dflash_block_len = 12;          // Raw parallel block drafted per NPU pass (<= 16)
  uint32_t max_dflash_draft_len = 11;      // Max drafted tokens d (K = 1 + d <= 12)
  uint32_t min_dflash_draft_len = 1;       // Min drafted tokens when DFlash fires
  double dinkelbach_tau_d = 0.48;          // Path-prob cutoff P_path(k) >= tau_d (#887 Exp 5B)
  double min_first_token_prob = 0.50;      // Auto-drop to K=1 if p_0 < threshold
  double max_draft_entropy = 0.65;         // Auto-drop to K=1 if H_norm > threshold
  double breakeven_margin = 1.01;          // Require projected tok/s > K=1 * margin
  double dflash_draft_ms = 1.95;           // 80 MiB INT4 XDNA2 NPU pass (3.21 ms bfp16ebs8)
  uint32_t dflash_ram_mib = 80;            // 80 MiB INT4 or 150 MiB bfp16ebs8 (<= 150 MiB)

  // PEARL async pipelining settings.
  PearlPipelineMode pearl_mode = PearlPipelineMode::kPreAndPostVerify;
  bool enable_async_worker = true;         // True => real std::thread NPU worker overlap
  bool enable_dflash = true;               // Toggle Tier 2 DFlash independently
  bool enable_speculation = true;          // Master toggle; false => pure K=1 untouched
  bool use_repo_curve = false;             // false = novel decode_cot, true = warm_repo

  // Cascade (arXiv:2506.20675) online utility guard against adversarial streams.
  bool enable_cascade_guard = true;
  double cascade_ema_decay = 0.85;
  double cascade_min_utility = 0.96;       // Trigger backoff if rolling U_spec < threshold
  uint32_t cascade_warmup_steps = 6;       // Min DFlash steps before guard can trip
  uint32_t cascade_max_cooldown = 32;      // Max exponential backoff steps (1,2,4..32)

  // Mid-layer exact causal prefix truncation budgets for DFlash chains.
  uint32_t dflash_mid_cold_budget = 2;     // Max marginal cold misses/layer before trunc
};

// Raw output produced by a single parallel DFlash-80M block-diffusion pass.
struct DFlashBlockOutput {
  uint32_t count = 0;  // <= kMaxDFlashBlockLen
  int32_t tokens[kMaxDFlashBlockLen] = {};
  float token_probs[kMaxDFlashBlockLen] = {};      // Calibrated top-1 prob p_j in (0, 1]
  float token_entropies[kMaxDFlashBlockLen] = {};  // Normalized H_j in [0, 1], or < 0 if unset
  // Optional full draft probability distributions [count, vocab_size] for non-Dirac
  // exact Leviathan stochastic rejection sampling. Empty => Dirac q_j(x_j) = 1.0.
  std::vector<float> full_dists;
  uint32_t vocab_size = 0;
  double draft_latency_us = 0.0;
};

// Unified draft proposal returned by HybridPearlRouter::Propose().
struct HybridDraftProposal {
  DraftTier tier = DraftTier::kFallbackK1;
  uint32_t draft_len = 0;              // 0 => pure K=1 fallback
  uint32_t k_total = 1;                // 1 + draft_len
  uint32_t suffix_match_len = 0;       // Non-zero when tier == kSuffixTrie
  double confidence = 0.0;             // Step-0 confidence or path confidence
  double step0_entropy = 0.0;          // Normalized entropy at step 0
  double expected_alpha = 1.0;         // Predicted accepted tokens
  double alpha_star_e2e = 1.0;         // Hardware break-even alpha*_E2E(K)
  double exposed_draft_us = 0.0;       // Exposed draft latency (0.0 on PEARL post-verify hit!)
  uint64_t prefix_hash = 0;            // Hash of committed prefix this draft targets
  int32_t tokens[kMaxSuffixDraftLen] = {};
  float token_probs[kMaxSuffixDraftLen] = {};
  // Optional full draft distributions [draft_len, vocab_size] copied from DFlash block.
  std::vector<float> full_dists;
  uint32_t vocab_size = 0;
};

// Combined verification + PEARL pipeline outcome for one step.
struct PearlStepOutcome {
  DraftTier tier = DraftTier::kFallbackK1;
  uint32_t drafted_len = 0;
  uint32_t verified_draft_len = 0;     // May be < drafted_len on pre-verify reject or mid-trunc
  uint32_t accepted_draft_count = 0;
  uint32_t emitted_count = 0;          // In [1, drafted_len + 1]
  bool all_accepted = false;
  bool pre_verified_head = false;
  bool pre_verify_rejected = false;
  bool pearl_post_verify_hit = false;  // Next block already ready at 0 us exposed!
  bool gdp_rolled_back = false;
  int32_t emitted_tokens[kMaxSuffixDraftLen + 1] = {};
  RngState post_rng_state = {};
};

// Runtime telemetry counters.
struct PearlDFlashStats {
  uint64_t total_steps = 0;
  uint64_t suffix_steps = 0;
  uint64_t dflash_steps = 0;
  uint64_t pearl_pre_drafted_steps = 0;
  uint64_t k1_fallback_steps = 0;
  uint64_t entropy_drops = 0;
  uint64_t breakeven_drops = 0;
  uint64_t cascade_cooldown_drops = 0;
  uint64_t total_drafted_tokens = 0;
  uint64_t total_accepted_draft_tokens = 0;
  uint64_t total_emitted_tokens = 0;
  uint64_t pre_verify_accepts = 0;
  uint64_t pre_verify_rejects = 0;
  uint64_t post_verify_launches = 0;
  uint64_t post_verify_hits = 0;
  uint64_t post_verify_bonus_misses = 0;
  uint64_t post_verify_discards = 0;
  uint64_t mid_layer_truncations = 0;
  uint64_t gdp_rollbacks = 0;
  uint64_t async_jobs_completed = 0;
  uint64_t orchestrator_memory_bytes = 0;
  double rolling_dflash_utility = 1.0;
};

// ---------------------------------------------------------------------------
// Exact GDP Recurrent-State Rollback Buffer (0-bit drift / memcmp == 0 vs K=1)
// ---------------------------------------------------------------------------
// Stores one immutable committed state S_commit (e.g. 15.09 MiB for 32L
// NemoChonk-Nano or smaller test state) plus per-step snapshots S_0..S_K
// during speculative verification so any rejection (0 accept, partial accept,
// mid-layer truncation, PEARL pre-verify reject) rolls back bit-for-bit to
// exact S_{accepted_draft_count}.
class GdpStateRollbackBuffer {
 public:
  GdpStateRollbackBuffer(size_t state_bytes = 0,
                         uint32_t max_spec_steps = kMaxDFlashBlockLen + 1);

  void Resize(size_t state_bytes,
              uint32_t max_spec_steps = kMaxDFlashBlockLen + 1);

  // Initialize committed state from external buffer (e.g., after prefill/restore).
  void SetCommittedState(const uint8_t* state_ptr, size_t len,
                         uint64_t token_pos = 0);

  // Begin a speculative verification step: captures pre-step committed checkpoint
  // and exact PRNG state.
  void BeginVerifyStep(const RngState& rng_state);

  // Record exact recurrent state after advancing speculative position `step_idx`
  // (step_idx == 0 is after anchor token t_in; step_idx == i is after draft x_{i-1}).
  void RecordStepState(uint32_t step_idx, const uint8_t* state_ptr, size_t len);

  // Commit exact state at `accepted_draft_count` (S_{accepted_draft_count}) and
  // roll back all speculative states > accepted_draft_count. Returns true if
  // rollback discarded >= 1 speculative state.
  bool CommitAndRollback(uint32_t accepted_draft_count, uint32_t drafted_len,
                         uint8_t* out_live_state = nullptr);

  // Abort an entire speculative step before commit, restoring S_pre & rng_pre.
  void AbortStep(uint8_t* out_live_state, ExactRng* rng);

  const uint8_t* CommittedState() const {
    return committed_.empty() ? nullptr : committed_.data();
  }
  size_t StateBytes() const { return state_bytes_; }
  uint64_t CommittedPos() const { return committed_pos_; }
  uint64_t RollbackCount() const { return rollback_count_; }
  uint64_t MemoryBytes() const;

 private:
  size_t state_bytes_ = 0;
  uint32_t max_steps_ = 0;
  uint64_t committed_pos_ = 0;
  uint64_t rollback_count_ = 0;
  bool step_active_ = false;
  uint32_t recorded_steps_ = 0;
  RngState pre_step_rng_ = {};
  std::vector<uint8_t> committed_;
  std::vector<uint8_t> step_ring_;  // Flat [max_steps_ * state_bytes_]
};

// Exact single-token Gated DeltaProduct (gdp_hh=3) recurrence step in FP32
// for testing bit-exact recurrent-state rollback against pure K=1.
// State layout: S[heads, kdim, vdim] float32.
// Per-step inputs:
//   q[heads, kdim], k[heads, hh, kdim], v[heads, hh, vdim],
//   beta[heads, hh], alpha[heads] (decay in (0, 1]), out[heads, vdim].
void DeltaProductStepExact(uint32_t heads, uint32_t kdim, uint32_t vdim,
                           uint32_t hh, float* state_io, const float* q,
                           const float* k, const float* v, const float* beta,
                           const float* alpha, float* out_y);

// ---------------------------------------------------------------------------
// Async DFlash-80M NPU Draft Worker (Event-Driven std::thread, Zero Busy-Spin)
// ---------------------------------------------------------------------------
using DFlashDraftCallback = std::function<DFlashBlockOutput(
    const int32_t* context, uint32_t context_len, uint32_t max_block_len)>;

class PearlAsyncDraftWorker {
 public:
  PearlAsyncDraftWorker();
  ~PearlAsyncDraftWorker();
  PearlAsyncDraftWorker(const PearlAsyncDraftWorker&) = delete;
  PearlAsyncDraftWorker& operator=(const PearlAsyncDraftWorker&) = delete;

  void Start(DFlashDraftCallback cb);
  void Stop();
  bool IsRunning() const { return running_.load(std::memory_order_acquire); }

  // Enqueue a single async draft job (superseding any obsolete queued job).
  // Returns strictly monotonic job_id.
  uint64_t Submit(const int32_t* context, uint32_t context_len,
                  uint32_t max_block_len, uint64_t prefix_hash);

  // Cancel any in-flight/completed job with id <= job_id (non-blocking discard).
  void Cancel(uint64_t job_id);

  // Wait for `job_id` to complete and retrieve its output. Returns false if
  // cancelled/superseded or worker stopped.
  bool WaitResult(uint64_t job_id, DFlashBlockOutput* out_block,
                  uint64_t* out_prefix_hash = nullptr);

  // Non-blocking poll: true if `job_id` is already complete.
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
  DFlashDraftCallback cb_;

  std::atomic<bool> running_{false};
  bool stop_requested_ = false;
  uint64_t next_job_id_ = 1;
  uint64_t cancelled_up_to_ = 0;
  uint64_t last_finished_id_ = 0;

  // Pending request slot (single latest slot; PEARL only needs 1 in-flight job).
  bool has_pending_ = false;
  uint64_t pending_id_ = 0;
  uint64_t pending_hash_ = 0;
  uint32_t pending_block_len_ = 0;
  std::vector<int32_t> pending_ctx_;

  // Completed result slot.
  bool has_result_ = false;
  uint64_t result_id_ = 0;
  uint64_t result_hash_ = 0;
  DFlashBlockOutput result_block_;

  std::atomic<uint64_t> completed_jobs_{0};
};

// ---------------------------------------------------------------------------
// Hybrid SuffixDecoding + NVMe-DFlash-80M-NPU + PEARL Orchestrator
// ---------------------------------------------------------------------------
class HybridPearlRouter {
 public:
  explicit HybridPearlRouter(const PearlDFlashConfig& cfg = PearlDFlashConfig{});
  ~HybridPearlRouter();
  HybridPearlRouter(const HybridPearlRouter&) = delete;
  HybridPearlRouter& operator=(const HybridPearlRouter&) = delete;

  // Register DFlash-80M draft backend callback (NPU bridge or CPU ref/sim).
  void SetDFlashCallback(DFlashDraftCallback cb);

  // Reset live session, suffix trie (optionally keeping corpus), PEARL pending
  // buffers, and Cascade utility guard.
  void Reset(bool clear_corpus = false);

  void SetEnabled(bool enabled);
  void SetDFlashEnabled(bool enabled) { cfg_.enable_dflash = enabled; }
  void SetPearlMode(PearlPipelineMode mode);
  void SetBreakEvenCurve(const std::vector<BreakEvenPoint>& curve);

  // Calibrated hardware break-even curves.
  double AlphaStarE2E(uint32_t k_total) const;
  double MColdMiB(uint32_t k_total) const;
  double StepTimeMs(uint32_t k_total) const;

  // Feed corpus & live session tokens (keeps SuffixTrie + prefix hash in sync).
  uint64_t AddCorpus(const int32_t* tokens, uint32_t count);
  void AppendSessionTokens(const int32_t* tokens, uint32_t count);

  // Confidence-adaptive Dinkelbach cutoff on a raw DFlash block output.
  // Returns optimal linear-chain draft length d in [0..max_dflash_draft_len].
  uint32_t SelectAdaptiveDFlashDraftLen(const DFlashBlockOutput& raw,
                                        bool exposed_draft_cost,
                                        double* out_expected_alpha = nullptr,
                                        double* out_step0_entropy = nullptr,
                                        bool* out_entropy_dropped = nullptr,
                                        bool* out_breakeven_dropped = nullptr) const;

  // 2-tier confidence-adaptive draft selection:
  //   (1) SuffixTrie fast path (~4 us)
  //   (2) PEARL pre-drafted block (0 us exposed!) or fresh DFlash-80M pass
  //   (3) Auto K=1 fallback on high entropy / sub-break-even / Cascade guard.
  HybridDraftProposal Propose(const int32_t* context = nullptr,
                              uint32_t context_len = 0);

  // Stage 2: Mid-layer exact causal prefix truncation before io_uring reads.
  uint32_t MidLayerTruncate(const HybridDraftProposal& prop, uint32_t k_cur,
                            const uint32_t* marginal_cold_misses);

  // PEARL Post-Verify async overlap: launch next-block NPU draft conditioned on
  // optimistic full acceptance of `prop` BEFORE starting GPU verification.
  // Returns async job_id (0 if not launched).
  uint64_t LaunchPostVerifyAsync(const HybridDraftProposal& prop);

  // Full bit-exact Greedy verification with PEARL post-verify resolution &
  // optional GDP recurrent-state rollback!
  // target_logits_flat has shape [prop.draft_len + 1, vocab_size].
  PearlStepOutcome VerifyGreedyWithPearl(
      const HybridDraftProposal& prop, const float* target_logits_flat,
      uint32_t vocab_size, uint64_t post_verify_job_id = 0,
      GdpStateRollbackBuffer* gdp = nullptr, uint8_t* live_gdp_out = nullptr,
      bool auto_append = true);

  // Full bit-exact Stochastic Leviathan verification with PEARL post-verify
  // resolution, exact Xoshiro256++ RNG rollback, and optional GDP rollback!
  // target_probs_flat has shape [prop.draft_len + 1, vocab_size].
  PearlStepOutcome VerifyStochasticWithPearl(
      const HybridDraftProposal& prop, const float* target_probs_flat,
      uint32_t vocab_size, ExactRng* rng, uint64_t post_verify_job_id = 0,
      GdpStateRollbackBuffer* gdp = nullptr, uint8_t* live_gdp_out = nullptr,
      bool auto_append = true);

  // Exact PEARL Pre-Verify (arXiv:2408.11850 Sec 3.2):
  //   1. Launches async NPU tail draft for H + [head_token] IN PARALLEL with
  //      verifying head_token against row-0 target logits/probs.
  //   2. If head_token is REJECTED: immediately cancels async tail job, rolls
  //      back GDP state to S_0, emits [y_0] (1 token, 0 tail verify!).
  //   3. If head_token is ACCEPTED: joins async tail draft, applies adaptive
  //      Dinkelbach cutoff, calls `tail_verify_fn` to get target rows [1..d],
  //      and verifies tail bit-exactly (plus optional PEARL post-verify!).
  using TargetLogitsFn = std::function<void(
      const int32_t* draft_tokens, uint32_t draft_len,
      float* out_target_flat)>;

  PearlStepOutcome ExecutePearlPreVerifyStep(
      int32_t head_token, float head_prob, const float* head_target_row,
      uint32_t vocab_size, bool stochastic, ExactRng* rng,
      const TargetLogitsFn& tail_verify_fn,
      GdpStateRollbackBuffer* gdp = nullptr, uint8_t* live_gdp_out = nullptr,
      bool auto_append = true);

  // Clear any cached PEARL post-verify draft cleanly.
  void ClearPearlCache();

  // Direct accessors for diagnostics & stats.
  bool HasPearlCachedDraft() const { return pearl_cache_valid_; }
  uint64_t CurrentPrefixHash() const;
  uint64_t MemoryBytes() const;
  const PearlDFlashConfig& Config() const { return cfg_; }
  const PearlDFlashStats& Stats() const { return stats_; }
  const SuffixTrie& Trie() const { return suffix_trie_; }

 private:
  void RefreshStatsMemory();
  void ObserveStepUtility(const HybridDraftProposal& prop,
                          uint32_t accepted_draft, uint32_t emitted);
  void ResolvePostVerifyGreedy(const HybridDraftProposal& prop,
                               const float* bonus_logits_row,
                               uint32_t vocab_size, uint64_t post_job_id,
                               PearlStepOutcome* out);
  void ResolvePostVerifyStochastic(const HybridDraftProposal& prop,
                                   const float* bonus_probs_row,
                                   uint32_t vocab_size, ExactRng* rng,
                                   uint64_t post_job_id, PearlStepOutcome* out);
  void CacheRemainingPostDraft(const DFlashBlockOutput& next_block,
                               uint64_t expected_prefix_hash);

  PearlDFlashConfig cfg_;
  std::vector<BreakEvenPoint> curve_;
  SuffixTrie suffix_trie_;
  std::vector<int32_t> session_tokens_;

  DFlashDraftCallback dflash_cb_;
  PearlAsyncDraftWorker async_worker_;

  // PEARL post-verify cached draft for next step (0 us exposed on hit).
  bool pearl_cache_valid_ = false;
  uint64_t pearl_cache_prefix_hash_ = 0;
  DFlashBlockOutput pearl_cached_block_;

  // Cascade online utility guard state (arXiv:2506.20675).
  double cascade_u_ema_ = 1.0;
  uint64_t cascade_dflash_obs_ = 0;
  uint32_t cascade_cooldown_remaining_ = 0;
  uint32_t cascade_backoff_len_ = 1;

  PearlDFlashStats stats_;
};

}  // namespace nc16

// ---------------------------------------------------------------------------
// C ABI exports for Python ctypes (engine/pearl_dflash.py)
// ---------------------------------------------------------------------------
extern "C" {

// Callback signature for registering a Python/C DFlash draft generator:
//   returns count in [0..16] and writes out_tokens[0..count-1],
//   out_probs[0..count-1], out_entropies[0..count-1] (or <0 if unset).
typedef uint32_t (*nc16_dflash_draft_cb_t)(
    void* user_data, const int32_t* context, uint32_t context_len,
    uint32_t max_block_len, int32_t* out_tokens, float* out_probs,
    float* out_entropies);

void* nc16_pearl_create(uint32_t dflash_block_len, uint32_t max_dflash_draft_len,
                        double dinkelbach_tau_d, double min_first_token_prob,
                        double max_draft_entropy, double breakeven_margin,
                        double dflash_draft_ms, uint32_t dflash_ram_mib,
                        uint32_t pearl_mode, int enable_async_worker,
                        int enable_dflash, int enable_speculation,
                        int use_repo_curve, int enable_cascade_guard);
void nc16_pearl_destroy(void* handle);
void nc16_pearl_reset(void* handle, int clear_corpus);
void nc16_pearl_set_enabled(void* handle, int enabled);
void nc16_pearl_set_dflash_enabled(void* handle, int enabled);
void nc16_pearl_set_mode(void* handle, uint32_t pearl_mode);
void nc16_pearl_set_draft_callback(void* handle, nc16_dflash_draft_cb_t cb,
                                   void* user_data);

double nc16_pearl_alpha_star_e2e(void* handle, uint32_t k_total);
double nc16_pearl_m_cold_mib(void* handle, uint32_t k_total);
double nc16_pearl_step_time_ms(void* handle, uint32_t k_total);

uint64_t nc16_pearl_add_corpus(void* handle, const int32_t* tokens,
                               uint32_t count);
void nc16_pearl_append_session(void* handle, const int32_t* tokens,
                               uint32_t count);

// Evaluate adaptive Dinkelbach cutoff directly on a supplied DFlash block.
uint32_t nc16_pearl_select_adaptive_len(
    void* handle, const int32_t* tokens, const float* probs,
    const float* entropies, uint32_t count, int exposed_draft_cost,
    double* out_expected_alpha, double* out_step0_entropy,
    int* out_entropy_dropped, int* out_breakeven_dropped);

// 2-tier hybrid propose (returns draft_len in [0..32]).
uint32_t nc16_pearl_propose(
    void* handle, const int32_t* context, uint32_t context_len,
    int32_t* out_tokens, float* out_probs, uint32_t* out_tier,
    uint32_t* out_suffix_match_len, double* out_confidence,
    double* out_step0_entropy, double* out_expected_alpha,
    double* out_alpha_star_e2e, double* out_exposed_draft_us,
    uint64_t* out_prefix_hash);

// Launch async post-verify NPU draft for the given proposal.
uint64_t nc16_pearl_launch_post_verify(void* handle, const int32_t* draft_tokens,
                                       uint32_t draft_len, uint32_t tier,
                                       uint64_t prefix_hash);

// Bit-exact greedy verify + PEARL post-verify resolution.
uint32_t nc16_pearl_verify_greedy(
    void* handle, const int32_t* draft_tokens, const float* draft_probs,
    uint32_t draft_len, uint32_t tier, uint32_t suffix_match_len,
    uint64_t prefix_hash, const float* target_logits_flat, uint32_t vocab_size,
    uint64_t post_verify_job_id, void* gdp_handle, uint8_t* live_gdp_out,
    int auto_append, int32_t* out_emitted_tokens,
    uint32_t* out_accepted_draft_count, int* out_pearl_post_hit,
    int* out_gdp_rolled_back);

// Bit-exact Leviathan stochastic verify + PEARL post-verify resolution.
uint32_t nc16_pearl_verify_stochastic(
    void* handle, const int32_t* draft_tokens, const float* draft_probs,
    const float* draft_dist_flat, uint32_t draft_len, uint32_t tier,
    uint32_t suffix_match_len, uint64_t prefix_hash,
    const float* target_probs_flat, uint32_t vocab_size, void* rng_handle,
    uint64_t post_verify_job_id, void* gdp_handle, uint8_t* live_gdp_out,
    int auto_append, int32_t* out_emitted_tokens,
    uint32_t* out_accepted_draft_count, int* out_pearl_post_hit,
    int* out_gdp_rolled_back);

uint32_t nc16_pearl_mid_layer_truncate(void* handle, uint32_t tier,
                                       uint32_t suffix_match_len,
                                       uint32_t k_cur,
                                       const uint32_t* marginal_cold_misses);

void nc16_pearl_stats(void* handle, uint64_t out_u64[22],
                      double* out_rolling_utility);

// GDP recurrent-state rollback buffer C ABI
void* nc16_gdp_rollback_create(uint64_t state_bytes, uint32_t max_spec_steps);
void nc16_gdp_rollback_destroy(void* gdp);
void nc16_gdp_rollback_set_committed(void* gdp, const uint8_t* state_ptr,
                                     uint64_t len, uint64_t token_pos);
void nc16_gdp_rollback_begin_step(void* gdp, const uint64_t rng_state[4]);
void nc16_gdp_rollback_record_step(void* gdp, uint32_t step_idx,
                                   const uint8_t* state_ptr, uint64_t len);
int nc16_gdp_rollback_commit(void* gdp, uint32_t accepted_draft_count,
                             uint32_t drafted_len, uint8_t* out_live_state);
void nc16_gdp_rollback_get_committed(void* gdp, uint8_t* out_buf, uint64_t len);
uint64_t nc16_gdp_rollback_count(void* gdp);

// Exact DeltaProduct (gdp_hh=3) single-token recurrence step
void nc16_delta_product_step_exact(uint32_t heads, uint32_t kdim, uint32_t vdim,
                                   uint32_t hh, float* state_io, const float* q,
                                   const float* k, const float* v,
                                   const float* beta, const float* alpha,
                                   float* out_y);

}  // extern "C"

#endif  // NC16_RUNTIME_PEARL_DFLASH_H_
