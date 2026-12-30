// Copyright 2026 NemoChonk-16G Contributors
// Unified 28-layer tANS-in-RAM expert cache pool + 36.8 MiB online
// geometric-hazard RLS predictor + O(1) U-S3-FIFO fallback.
//
// Exact RAM budget of compact online RLS (d=768, 28 layers, 512 experts):
//   W_fp16     : 28 * 768 * 512 * 2          = 22,020,096 B (21.00 MiB)
//   G_fp16_tri : 28 * (768 * 769 / 2) * 2    = 16,536,576 B (15.77 MiB)
//   xbar_fp16  : 28 * 768 * 2                =     43,008 B ( 0.04 MiB)
//   Total      :                             = 38,599,680 B (36.81 MiB <= 37 MiB)

#ifndef NC16_RUNTIME_RLS_CACHE_H_
#define NC16_RUNTIME_RLS_CACHE_H_

#include <stddef.h>
#include <stdint.h>

#include <atomic>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "nc16_format.h"
#include "hopt_cache.h"

namespace nc16 {

enum class EvictionPolicy : uint8_t {
  kUS3Fifo = 0,       // O(1) byte-aware unified S3-FIFO fallback
  kEmaRlsHazard = 1,  // Winning EMA / Dual-EMA + online geometric-hazard RLS
  kSieveGuarded = 2,  // O(1) SIEVE with 4-token (2240-req) MoE burst guard
  kHoptNextUse = 3,   // B1: finite-horizon next-use (H-OPT 2612.35846)
  kHawkeyeReuseEma = 4,  // H3: causal Belady-imitation, per-item reuse-distance EMA
  kBeladyHazard = 5,     // Belady-MIN-style next-use hazard + eviction guidance, pin-safe
};

// H1 admission gate (opt-in; kNone preserves exact current behavior).
enum class AdmitGate : uint8_t {
  kNone = 0,
  kGhost2Hit = 1,  // bypass a miss unless the item was also missed within the ghost window
  kFreqEma = 2,    // bypass a miss while the decaying access frequency < threshold
};

// H3 eviction key shape for kHawkeyeReuseEma.
enum class HawkeyeKeyMode : uint8_t {
  kDueClamped = 0,  // v = max(0, last_req + pred_dist - cur_req); evict max v (belady-like)
  kDistOnly = 1,    // v = pred_dist; evict max v (ties broken by LRU recency)
};

enum class BlendMode : int32_t {
  kLinearAdd = 0,  // (ema_eff + alpha_l * max(p, 0)) / sz^beta
  kLogAdd = 1,     // (log_s_eff + alpha_l * p) - beta * log2(sz_mib)
  kMultBoost = 4,  // (ema_eff * (1 + alpha_l * max(p, 0))) / sz^beta
  kPurePred = 5,   // (max(p, 0) + 1e-6 * ema_eff) / sz^beta
};

struct RlsPredictorConfig {
  uint32_t n_layers = kNc16DefaultMoeLayers;         // 28
  uint32_t n_experts = kNc16DefaultExpertsPerLayer;  // 512
  uint32_t latent_dim = kNc16DefaultLatentDim;       // 768
  uint32_t horizon = 16;                             // H=16
  float gamma = 0.50f;                               // 0.50 (best eval) or 0.70 (best tune)
  float forget = 0.999f;                             // 0.999 or 0.9995
  float lambda = 10.0f;                              // Ridge regularization scale
  uint32_t update_every = 128;                       // Update cadence in tokens
  uint32_t num_threads = 16;                         // Worker threads for sync / causal-trace solve
  uint32_t predict_threads = 8;                      // Parallel threads for PredictAllLayers
  uint32_t bg_solve_threads = 4;                     // Threads for async background Cholesky solve
  // When true, offloads the 128-tok Cholesky solve to a background std::thread
  // with per-layer double-buffered W_fp16 pointer swaps (< 0.25 ms/tok critical path).
  bool async_background_solve = true;
  // When true, stores persistent state strictly in fp16 (W_fp16 + G_fp16_tri + xbar_fp16 = 36.81 MiB).
  // When false, keeps fp32 G/C accumulators for bit-exact parity check against numpy/f32 reference.
  bool compact_fp16_state = true;
  // Progressive warmup: triggers early Cholesky solves at cumulative tokens 16, 48, 96
  // before switching to steady-state `update_every` (128), eliminating the 128-token
  // blind-RLS window on short novel decode sessions (-3.9 MiB/tok at cold96+32).
  bool progressive_warmup = false;

  // #860 / NC16-v5 winning binary RLS preset (gamma=0.60, H=16, forget=0.999).
  static RlsPredictorConfig V5Default() {
    RlsPredictorConfig cfg;
    cfg.gamma = 0.60f;
    cfg.forget = 0.999f;
    cfg.horizon = 16;
    cfg.lambda = 10.0f;
    cfg.update_every = 128;
    cfg.progressive_warmup = true;
    return cfg;
  }
};

struct UnifiedCacheConfig {
  EvictionPolicy policy = EvictionPolicy::kEmaRlsHazard;
  uint64_t capacity_bytes = static_cast<uint64_t>(10.3 * 1024.0 * 1024.0 * 1024.0);
  uint32_t n_layers = kNc16DefaultMoeLayers;
  uint32_t n_experts = kNc16DefaultExpertsPerLayer;
  uint32_t n_items = kNc16DefaultTotalExperts;  // 14,336 (whole-cold-w2) or 28,672 (split w1/w2)

  // EMA + RLS parameters
  double default_half_life = 16.0;
  double default_alpha = 32.0;  // 32.0 for gamma=0.50, 48.0 for v5 dual-ema gamma=0.60
  double sz_beta = 0.5;
  double w_slow = 0.0;
  double slow_mult = 4.0;
  BlendMode blend_mode = BlendMode::kLinearAdd;
  int32_t pred_lag = 0;         // 0 (current h_t) or 1 (paranoid h_{t-1})
  int32_t start_pred_tok = 0;

  // NC16-v5 (#860) Dual-EMA+RLS 3-band Lagrange & 4-token MoE burst guard:
  //   - use_3band_lagrange: layers 0..4 get 1.15x priority multiplier, layers 5.. get 1.0x
  //   - burst_guard_reqs  : protects items inserted within last N requests (2240 = 4 tok x 560 req/tok)
  //                         from intra-token / burst eviction (0 = disabled, exact #842 parity).
  bool use_3band_lagrange = false;
  int64_t burst_guard_reqs = 0;

  // H2 static early-layer priority (opt-in, 0 = disabled): layers
  // [0, layer_mult_band) get a layer_mult_early x eviction-score multiplier
  // (starved-layer protection, generalizes the fixed 1.15x 3-band lagrange).
  double layer_mult_early = 0.0;
  uint32_t layer_mult_band = 5;

  // U-S3-FIFO parameters
  double s3_small_frac = 0.1;
  int32_t s3_promo_thresh = 1;
  double s3_ghost_mult = 1.0;
  bool s3_keep_freq = false;

  // #860 / NC16-v5 winning Dual-EMA (HL=4,24) + g=0.60 RLS + 3-band Lagrange + 4-tok burst guard.
  static UnifiedCacheConfig V5DualEmaRls(uint64_t cap_bytes,
                                         int64_t guard_reqs = 2240) {
    UnifiedCacheConfig cfg;
    cfg.policy = EvictionPolicy::kEmaRlsHazard;
    cfg.capacity_bytes = cap_bytes;
    cfg.default_half_life = 4.0;   // fast EMA HL=4
    cfg.w_slow = 1.0;              // mid EMA weight=1.0
    cfg.slow_mult = 6.0;           // mid EMA HL=24 (4 * 6)
    cfg.default_alpha = 48.0;      // paired with gamma=0.60 RLS
    cfg.sz_beta = 1.0;
    cfg.use_3band_lagrange = true;
    cfg.burst_guard_reqs = guard_reqs;
    return cfg;
  }

  // Blueprint B1 (H-OPT 2612.35846): finite-horizon next-use eviction
  // (EvictionPolicy::kHoptNextUse). Opt-in only; defaults preserve the
  // kEmaRlsHazard behavior byte-for-byte. See hopt_cache.h for the model.
  uint32_t hopt_horizon = 4;   // H tokens of lookahead (1..8; UINT32_MAX=inf)
  HoptForecastMode hopt_forecast = HoptForecastMode::kRlsGeometric;
  double hopt_gamma = 0.60;        // must match the RLS predictor gamma
  uint32_t hopt_rls_horizon = 16;  // must match the RLS predictor horizon
  double hopt_ema_blend = 0.5;     // RLS-distance weight in kEmaBlend
  bool hopt_allow_bypass = true;    // 1-hit bypass on admission
  uint32_t hopt_reqs_per_token = 280;  // 28 layers x top-10
  HoptKeyMode hopt_key_mode = HoptKeyMode::kDistanceSize;

  // H1 admission gate (feat/belady-cache-hacks; opt-in, kNone = exact
  // current behavior). Gate state: per-item decaying access frequency and
  // last-bypassed-miss request index.
  AdmitGate admit_gate = AdmitGate::kNone;
  uint32_t gate_ghost_window_tok = 128;  // kGhost2Hit window
  double gate_freq_thresh = 2.0;         // kFreqEma admission threshold
  double gate_freq_half_life_tok = 32.0; // kFreqEma frequency decay

  // H3 causal Belady-imitation (kHawkeyeReuseEma; opt-in). Per-item EMA of
  // observed reuse distances (past accesses only) predicts the next-use
  // distance; eviction victimizes the max key. Strictly causal.
  double hawkeye_alpha = 0.30;       // EMA weight on the newest reuse distance
  double hawkeye_default_tok = 32.0; // predicted distance for items w/o history
  double hawkeye_rls_blend = 1.0;    // 1=pure reuse-EMA dist, 0=pure RLS-hazard dist
  HawkeyeKeyMode hawkeye_key_mode = HawkeyeKeyMode::kDueClamped;
  bool hawkeye_size_aware = false;   // multiply key by slab size in MiB
  bool hawkeye_allow_bypass = true;  // stream-through when incoming key >= max resident key

  // H3xH4 overlay on kEmaRlsHazard (opt-in, 0 = off, exact current behavior):
  // items whose causal reuse-distance EMA predicts them due within
  // protect_due_tok tokens get an absolute eviction-score bonus (protected
  // from eviction while predicted imminent). Reuse-distance EMA state is
  // only tracked when this or the hawkeye policy is active.
  double protect_due_tok = 0.0;
  double protect_alpha = 0.30;       // reuse-distance EMA weight for the overlay

  // Topic-horizon head blend (board #984; opt-in, 0 = exact current behavior):
  // eviction score gains +topic_horizon_weight * phat[l][e], where phat is the
  // head's predicted probability that (l,e) is used in [t+17 .. t+256].
  // Higher score = kept, so the head protects medium-horizon residents that
  // the RLS hazard (horizon 16) and the dual EMA (HL 4/24) cannot see.
  double topic_horizon_weight = 0.0;
  // replace = the head's phat substitutes for the RLS next-use probability at
  // the calibrated alpha_l scale (score = (e_eff + a*th) * inv_sz) instead of
  // being added on top of it (score = (e_eff + a*p + th) * inv_sz).
  bool topic_horizon_replace = false;
  // rescue = the head only touches items the finite-horizon hazard calls dead
  // (p <= topic_horizon_rescue_cut): those get +w*(phat - pcut) when phat is
  // above pcut. Hot items keep their exact baseline ordering, so the overlay
  // cannot dilute the short-horizon signal the hit rate mostly depends on.
  double topic_horizon_rescue_cut = -1.0;
  double topic_horizon_pcut = 0.5;

  // Eviction guidance (Crystal-Ball p_need / topic occupancy, set through
  // SetEvictionGuidance). Unlike topic_horizon_* (opt-in, weight 0), calling
  // SetEvictionGuidance enables guidance with this weight; nullptr disables.
  // Higher guidance = kept. For kBeladyHazard it lowers the predicted
  // next-use distance (guidance is a causal future-use probability).
  double eviction_guidance_weight = 1.0;
  double eviction_guidance_rescue_cut = -1.0;
  double eviction_guidance_pcut = 0.5;

  // Belady-MIN / hazard-aware eviction (kBeladyHazard): invert the RLS
  // hazard (and guidance) to a predicted next-use token distance and evict
  // argmax(distance * slab_size). Strictly causal; optional 1-hit bypass.
  uint32_t belady_horizon = 16;
  bool belady_allow_bypass = true;
  bool belady_size_aware = true;

  // Opt-in preset: finite-horizon next-use eviction driven by the same
  // causal OnlineGeometricRls hazard scores as V5DualEmaRls.
  static UnifiedCacheConfig V5HoptNextUse(uint64_t cap_bytes,
                                          uint32_t horizon = 4,
                                          HoptForecastMode forecast =
                                              HoptForecastMode::kRlsGeometric) {
    UnifiedCacheConfig cfg = V5DualEmaRls(cap_bytes, 0);
    cfg.policy = EvictionPolicy::kHoptNextUse;
    cfg.hopt_horizon = horizon;
    cfg.hopt_forecast = forecast;
    cfg.burst_guard_reqs = 0;  // exact Belady ordering needs no guard
    cfg.use_3band_lagrange = false;
    return cfg;
  }

  // Opt-in preset: H3 causal Belady-imitation (per-item reuse-distance EMA
  // next-use prediction). Defaults: due-clamped key, 32-token default
  // distance for history-less items, stream-through bypass on.
  static UnifiedCacheConfig V5Hawkeye(uint64_t cap_bytes) {
    UnifiedCacheConfig cfg = V5DualEmaRls(cap_bytes, 0);
    cfg.policy = EvictionPolicy::kHawkeyeReuseEma;
    cfg.burst_guard_reqs = 0;
    cfg.use_3band_lagrange = false;
    return cfg;
  }

  // Opt-in preset: Belady-MIN-style next-use eviction from the causal RLS
  // hazard (+ SetEvictionGuidance). Evicts argmax(predicted_next_use *
  // slab_size); guidance lowers predicted next-use distance.
  static UnifiedCacheConfig V5BeladyHazard(uint64_t cap_bytes,
                                           uint32_t horizon = 16) {
    UnifiedCacheConfig cfg = V5DualEmaRls(cap_bytes, 0);
    cfg.policy = EvictionPolicy::kBeladyHazard;
    cfg.burst_guard_reqs = 0;
    cfg.use_3band_lagrange = false;
    cfg.hopt_gamma = 0.60;
    cfg.hopt_rls_horizon = 16;
    cfg.belady_horizon = horizon;
    return cfg;
  }
};

struct CacheAccessResult {
  bool hit = false;
  uint32_t evicted_count = 0;
  uint64_t evicted_bytes = 0;
};

struct UnifiedCacheStats {
  uint64_t total_requests = 0;
  uint64_t hits = 0;
  uint64_t misses = 0;
  uint64_t miss_bytes = 0;
  uint64_t evictions = 0;
  uint64_t resident_bytes = 0;
  uint32_t resident_items = 0;
  uint64_t peak_resident_bytes = 0;
  uint64_t hopt_bypasses = 0;  // kHoptNextUse 1-hit bypass admissions skipped
  uint64_t gate_bypasses = 0;   // H1 admission-gate bypasses (misses not admitted)
  uint64_t protected_skips = 0; // admissions skipped to preserve pinned/in-flight items
  uint64_t guidance_updates = 0;  // SetEvictionGuidance calls with non-null scores
};

// Exact byte formula for compact fp16 geometric-hazard RLS state.
inline uint64_t ComputeCompactRlsRamBytes(uint32_t n_layers, uint32_t d,
                                          uint32_t n_experts) {
  const uint64_t w_fp16 = static_cast<uint64_t>(n_layers) * d * n_experts * 2ULL;
  const uint64_t g_fp16_tri =
      static_cast<uint64_t>(n_layers) * (static_cast<uint64_t>(d) * (d + 1) / 2ULL) * 2ULL;
  const uint64_t xbar_fp16 = static_cast<uint64_t>(n_layers) * d * 2ULL;
  return w_fp16 + g_fp16_tri + xbar_fp16;
}

// Online geometric-hazard RLS predictor across all 28 MoE layers.
// Predicts y_t = sum_{k=1..H} gamma^k I(e in E_{t+k}) from hidden state h_t.
class OnlineGeometricRls {
 public:
  explicit OnlineGeometricRls(const RlsPredictorConfig& config);
  ~OnlineGeometricRls();

  // Exact persistent state RAM in bytes (36.81 MiB in compact_fp16_state mode).
  uint64_t PersistentStateBytes() const;
  // Honest total working-set RAM incl. mini-batch buffers & h_ring (#882 F01).
  uint64_t TotalWorkingSetBytes() const;

  // Predict near-term hazard scores for one layer: out_scores[0..n_experts-1].
  // h_t is float32[latent_dim].
  void PredictLayer(uint32_t layer, const float* h_t, float* out_scores) const;

  // Predict all layers for token t: h_all is [n_layers][latent_dim],
  // out_scores is [n_layers * n_experts].
  void PredictAllLayers(const float* h_all, float* out_scores) const;

  // Observe token t's hidden state h_t[latent_dim] and active top-k experts for
  // one layer. Buffers into the 128-token mini-batch and updates W/G when
  // update_every tokens accumulate.
  void ObserveLayer(uint32_t layer, const float* h_t,
                    const int32_t* active_experts, uint32_t topk);

  // Observe all layers for token t and trigger parallel Cholesky solve when
  // step reaches update_every.
  void ObserveToken(const float* h_all, const int32_t* active_experts_all,
                    uint32_t topk);

  // Advances mini-batch token counter after per-layer ObserveLayer calls and
  // hands off the 128-token Cholesky solve to the background thread.
  void EndToken();

  // Force a batched RLS solve across all layers on any buffered tokens.
  void FlushUpdates();

  // Wait for any in-flight asynchronous background Cholesky solve to finish.
  void WaitForBackgroundSolve();

  // Compute full offline-equivalent causal trace predictions for parity testing:
  // H_all: [n_layers][n_tok][latent_dim] float32,
  // Y_idx: [n_layers][n_tok][topk] int32,
  // out_pred: [n_tok][n_layers * n_experts] float32.
  void RunCausalTrace(uint32_t n_tok, uint32_t topk, const float* h_by_layer,
                      const int32_t* idx_by_layer, float* out_pred);

  const RlsPredictorConfig& Config() const { return cfg_; }
  uint64_t TotalSolveCount() const { return solve_count_.load(std::memory_order_acquire); }

 private:
  struct SolveBatch {
    uint32_t block_len = 0;
    // Compact mode: x stored in exact BF16 (h_t is already BF16!), xbar in FP16 (-22 MiB RAM!).
    // Non-compact parity mode (compact_fp16_state == false) uses x_f32/xbar_f32.
    std::vector<uint16_t> x_u16;
    std::vector<uint16_t> xbar_u16;
    std::vector<float> x_f32;
    std::vector<float> xbar_f32;
    std::vector<int32_t> idx;
    std::vector<uint8_t> topk;
  };

  void UpdateLayerBlockFromBatch(uint32_t layer, const SolveBatch& batch,
                                 uint32_t block_len);
  void ExecuteBatchSolve(const SolveBatch& batch, uint32_t n_threads);
  void EnqueueBackgroundBatch(SolveBatch&& batch);
  void BackgroundWorkerLoop();
  void PredictWorkerLoop(uint32_t tid);

  RlsPredictorConfig cfg_;
  uint64_t tri_elems_ = 0;  // d*(d+1)/2
  std::atomic<uint64_t> solve_count_{0};
  std::unique_ptr<std::atomic<uint32_t>[]> layer_solved_;

  // Persistent state (compact fp16: W_fp16 + G_fp16_tri + xbar_fp16 = 36.81 MiB).
  // W is stored per-layer as [n_experts][d] in uint16_t (IEEE fp16) behind
  // per-layer unique_ptr + mutex so background Cholesky updates perform an
  // O(1) tear-free double-buffered pointer swap without holding extra persistent RAM.
  std::vector<std::unique_ptr<uint16_t[]>> w_layer_ptrs_;
  mutable std::deque<std::mutex> w_layer_mu_;
  std::vector<uint16_t> g_fp16_tri_;
  std::vector<uint16_t> xbar_fp16_;
  std::vector<float> g_fp16_scale_;  // Per-layer dynamic scale (112 B total)

  // Optional fp32 accumulators used only when compact_fp16_state == false
  // (for bit-exact parity verification against numpy float32 reference).
  std::vector<float> g_fp32_;
  std::vector<float> c_fp32_;
  std::vector<double> xbar_cur_f64_;

  // Ring buffer of last H+1 hidden states per layer for exact finite-horizon
  // truncation (-gamma^(H+1) * H[s-1-H]). Stored in bf16 (exact for BF16 h_t).
  std::vector<uint16_t> h_ring_bf16_;
  std::vector<uint32_t> layer_step_;

  // Mini-batch buffer (update_every tokens) for batched GEMM + Cholesky solve.
  SolveBatch front_batch_;
  uint32_t batch_len_ = 0;
  uint64_t total_tokens_observed_ = 0;

  // Clean background Cholesky solve thread (double-buffered batch handoff).
  std::thread bg_thread_;
  std::mutex bg_mu_;
  std::condition_variable bg_cv_;
  std::condition_variable bg_done_cv_;
  std::deque<SolveBatch> bg_queue_;
  std::deque<SolveBatch> bg_free_batches_;
  bool bg_busy_ = false;
  bool bg_stop_ = false;

  // Event-driven persistent worker pool for PredictAllLayers (zero busy-spin).
  mutable std::mutex pred_mu_;
  mutable std::condition_variable pred_cv_;
  mutable std::condition_variable pred_done_cv_;
  std::vector<std::thread> pred_threads_;
  mutable uint64_t pred_gen_ = 0;
  mutable uint32_t pred_remaining_ = 0;
  mutable const float* pred_h_all_ = nullptr;
  mutable float* pred_out_ = nullptr;
  bool pred_stop_ = false;
};

// Unified 28-layer byte-budgeted expert cache supporting both U-S3-FIFO and
// EMA + online geometric-hazard RLS eviction.
class UnifiedExpertCache {
 public:
  UnifiedExpertCache(const UnifiedCacheConfig& config,
                     const std::vector<double>& item_sizes,
                     const std::vector<int32_t>& item_exp,
                     const std::vector<int32_t>& item_layer);
  ~UnifiedExpertCache();

  void SetPerLayerParams(const std::vector<double>& half_life_l,
                         const std::vector<double>& alpha_l);
  void SetLayerMultipliers(const std::vector<double>& layer_mult);

  // Optional per-item size class enforcement (e.g. 3-class slab pool):
  // guarantees resident count in class c <= class_caps[c] on every insertion.
  void SetItemClasses(const std::vector<uint8_t>& item_class,
                      const std::vector<uint32_t>& class_caps);
  // Live-update class caps (H2 per-layer budgeting controller). Enforcement
  // is lazy: over-cap classes shrink on subsequent insertions of that class.
  void SetClassCaps(const std::vector<uint32_t>& class_caps);
  // Current per-class resident counts (valid when SetItemClasses was called).
  const std::vector<uint32_t>& ClassCounts() const { return class_cnt_; }

  // Selects up to max_k non-resident (cold) experts in `layer` with highest
  // Dual-EMA + RLS urgency score >= min_score, skipping items where
  // exclude_item[iid] != 0. Uses cur_pred_ (k=1 geometric hazard from t-1!).
  uint32_t TopColdPrefetchCandidates(uint32_t layer, uint32_t max_k,
                                     double min_score,
                                     const uint8_t* exclude_item,
                                     int32_t* out_items,
                                     float* out_scores) const;

  // Current minimum eviction score in the resident heap (0.0 if empty/dirty).
  double EvictionFloorScore() const;

  // Advance token counter and attach current token's RLS predictions
  // (length = n_layers * n_experts, or nullptr to disable predictor).
  void BeginToken(int32_t tok, const float* pred_scores);

  // Topic-horizon head scores (board #984): per-(layer,expert) predicted
  // probability of use in the medium future window [t+17 .. t+256], length
  // n_layers * n_experts in the item_exp_ layout. Blended into the eviction
  // score with cfg.topic_horizon_weight (0 = exact current behavior). The
  // caller owns the buffer and must pass strictly causal scores (computed
  // from tokens <= t-1); pass nullptr to disable.
  void SetTopicScores(const float* topic_scores);

  // End-to-end eviction guidance (Crystal-Ball p_need / topic occupancy).
  // `guidance_scores` has n_layers * n_experts floats in the item_exp_ layout
  // (layer * n_experts + expert). The cache copies the buffer; passing nullptr
  // disables guidance and restores exact baseline behavior (zero parity diff).
  // For kEmaRlsHazard it adds eviction_guidance_weight * alpha_l * g to the
  // resident score; for kBeladyHazard it lowers predicted next-use distance.
  void SetEvictionGuidance(const float* guidance_scores);
  void SetEvictionGuidanceWeight(double weight);
  double EvictionGuidanceWeight() const { return cfg_.eviction_guidance_weight; }

  // Per-item protect mask (1 = pinned / in-flight; never evicted). The cache
  // copies the n_items-byte mask; nullptr clears protection. Admissions are
  // streamed through rather than evicting a protected item when no unprotected
  // victim remains, so pinned/in-flight slots can never be broken.
  void SetEvictionProtectMask(const uint8_t* protect_mask);
  // Zero-copy variant for the live decode hot path: the caller owns the mask
  // and must keep it alive until the next call / cache destruction.
  void SetEvictionProtectMaskPtr(const uint8_t* protect_mask);

  // Honest metadata RAM footprint of this cache's policy state (bytes).
  uint64_t MetadataBytes() const;

  // kHoptNextUse oracle mode only (trace replay): per-request-position
  // absolute next-use request indices over the flat request stream (large
  // sentinel = never again). The cache truncates visible distances at the
  // configured horizon. Not used by the causal forecast modes.
  void SetHoptOracleStream(const int64_t* next_use_by_req_pos,
                           int64_t n_positions);

  // Refresh eviction scores for resident items in a single MoE layer after
  // PredictLayer(layer, ...) updates pred_scores[layer * n_experts ..].
  void UpdateLayerPreds(int32_t layer, const float* pred_scores);

  // Access one item (expert slab or split w1/w2 item). Enforces strict
  // resident_bytes <= capacity_bytes invariant on every insertion.
  // polluted=true (H1c rejected-draft zero-pollution): the access leaves zero
  // cache-state trace (no EMA/frequency/reuse updates, never admitted); only
  // hit/miss accounting is recorded.
  CacheAccessResult Access(int32_t item_id,
                           std::vector<int32_t>* out_evicted = nullptr,
                           bool polluted = false);

  // Evicts a single lowest-priority resident item (e.g., to relieve variable-size
  // PackedSlabArena external fragmentation when total free bytes suffice but no
  // single contiguous span fits). Items for which skip_fn(item_id, user) returns
  // true are held back and restored to the heap. Returns evicted item_id or -1.
  int32_t EvictOne(bool (*skip_fn)(int32_t, void*) = nullptr,
                   void* user = nullptr);

  bool IsResident(int32_t item_id) const;
  const UnifiedCacheConfig& Config() const { return cfg_; }
  uint64_t ResidentBytes() const { return static_cast<uint64_t>(used_bytes_); }
  uint64_t CapacityBytes() const { return cfg_.capacity_bytes; }
  const UnifiedCacheStats& Stats() const { return stats_; }

  // Batch trace evaluation helper (exact parity with belady28_kernels.c
  // b28_ema_pred_adv and dyn28_kernels.c d28_s3fifo).
  void RunTrace(int64_t n_reqs, const int32_t* items, const int32_t* tok_of_req,
                int32_t n_tok, const float* pred_all, uint8_t* out_miss);

 private:
  CacheAccessResult AccessS3Fifo(int32_t x, std::vector<int32_t>* out_evicted);
  CacheAccessResult AccessSieveGuarded(int32_t x, std::vector<int32_t>* out_evicted);
  CacheAccessResult AccessEmaRls(int32_t x, std::vector<int32_t>* out_evicted);
  // H3 kHawkeyeReuseEma path: causal per-item reuse-distance EMA next-use
  // prediction; heap root (min cscore_ = max key) is the eviction victim.
  CacheAccessResult AccessHawkeye(int32_t x, std::vector<int32_t>* out_evicted);
  // Negated eviction key (min-heap root = max key = victim).
  double HawkeyeNegKey(int32_t x, int64_t cur_req) const;
  // H1 admission gate helpers.
  void GateFreqUpdate(int32_t x, int64_t req_id);
  bool GateReject(int32_t x, int64_t req_id) const;
  // kHoptNextUse helpers (Blueprint B1): predicted next-use token distance
  // from the causal RLS hazard scores, and the negated byte-aware eviction
  // key (min-heap root = max key = eviction victim).
  uint32_t HoptPredictDistTok(int32_t x, int64_t cur_req) const;
  double HoptKeyScore(int32_t x) const;
  void RebuildSizeWeights();
  double ComputeItemScore(int32_t x, double td) const;
  double ComputeGuidance(int32_t x) const;
  bool IsProtected(int32_t x) const;
  inline bool HeapLess(int32_t i, int32_t j) const {
    return (cscore_[i] < cscore_[j]) ||
           (cscore_[i] == cscore_[j] &&
            last_req_[clist_[i]] < last_req_[clist_[j]]);
  }
  inline void HeapSwap(int32_t i, int32_t j) {
    const int32_t ai = clist_[i], aj = clist_[j];
    clist_[i] = aj;
    clist_[j] = ai;
    const double si = cscore_[i];
    cscore_[i] = cscore_[j];
    cscore_[j] = si;
    pos_[aj] = i;
    pos_[ai] = j;
  }
  void HeapSiftUp(int32_t i);
  void HeapSiftDown(int32_t i);

  UnifiedCacheConfig cfg_;
  std::vector<double> item_size_;
  std::vector<int32_t> item_exp_;
  std::vector<int32_t> item_layer_;
  std::vector<double> inv_h_;
  std::vector<double> inv_h2_;
  std::vector<double> alpha_l_;
  std::vector<double> layer_mult_;
  std::vector<double> inv_sz_pow_;
  std::vector<double> log_sz_pen_;

  // Optional size-class caps for multi-class slab pools (0 = disabled)
  bool use_item_classes_ = false;
  std::vector<uint8_t> item_class_;
  std::vector<uint32_t> class_cap_;
  std::vector<uint32_t> class_cnt_;
  std::vector<int32_t> layer_items_off_;  // CSR start per layer for O(512) prefetch scan
  std::vector<int32_t> layer_items_;      // flat item_ids grouped by layer

  // EMA + RLS state
  std::vector<uint8_t> in_c_;
  std::vector<int32_t> pos_;
  std::vector<int32_t> clist_;
  std::vector<double> log_s_;
  std::vector<double> log_s2_;
  std::vector<int64_t> last_req_;
  std::vector<int64_t> ins_req_;
  std::vector<double> cscore_;
  std::vector<int32_t> layer_refresh_buf_;
  std::vector<int32_t> guard_hold_buf_;
  int32_t nc_ = 0;
  double used_bytes_ = 0.0;
  int64_t req_seq_ = 0;
  int32_t cur_tok_ = -1;
  const float* cur_pred_ = nullptr;
  const float* topic_ = nullptr;   // topic-horizon occupancy probabilities
  std::vector<float> guidance_buf_;     // copied SetEvictionGuidance scores
  bool has_guidance_ = false;
  std::vector<uint8_t> protect_buf_;    // copied per-item protect mask
  const uint8_t* protect_ptr_ = nullptr;  // zero-copy live protect mask
  bool has_protect_ = false;
  bool scores_dirty_ = true;
  bool use_slow_ = false;

  // Burst-guarded SIEVE state (O(1) array-backed doubly-linked list + hand)
  std::vector<uint8_t> sieve_in_;
  std::vector<uint8_t> sieve_vis_;
  std::vector<int32_t> sieve_prev_;
  std::vector<int32_t> sieve_next_;
  int32_t sieve_head_ = -1;
  int32_t sieve_tail_ = -1;
  int32_t sieve_hand_ = -1;
  int32_t sieve_count_ = 0;

  // U-S3-FIFO state (O(1) array-backed doubly-linked lists S, M, G)
  struct Dll {
    std::vector<int32_t> prev;
    std::vector<int32_t> next;
    int32_t head = -1;
    int32_t tail = -1;
    double used = 0.0;
    int32_t count = 0;
    void Init(int32_t n);
    void PushHead(int32_t x, double sz);
    void Remove(int32_t x, double sz);
  };
  std::vector<uint8_t> s3_loc_;   // 0=none, 1=S, 2=M, 3=G
  std::vector<uint8_t> s3_freq_;  // 0..3
  Dll s3_s_, s3_m_, s3_g_;
  double s3_s_cap_ = 0.0;
  double s3_m_cap_ = 0.0;
  double s3_g_cap_ = 0.0;

  // kHoptNextUse state (Blueprint B1)
  HoptDistanceLut hopt_lut_;
  std::vector<int64_t> hopt_next_req_;  // absolute next-use request index
  const int64_t* hopt_oracle_stream_ = nullptr;
  int64_t hopt_oracle_n_ = 0;
  int64_t hopt_cur_req_ = 0;   // request position of the in-flight Access
  int64_t hopt_cap_req_ = 0;   // horizon * reqs_per_token (huge = uncapped)

  // H1 admission-gate state (opt-in)
  std::vector<int64_t> gate_last_miss_req_;  // last bypassed-miss req (-1 = none)
  std::vector<double> gate_freq_;             // decaying access frequency
  std::vector<int64_t> gate_freq_req_;       // last freq update req

  // H3 kHawkeyeReuseEma state (opt-in)
  std::vector<double> hk_ema_dist_;   // EMA of observed reuse distance (reqs)
  std::vector<uint8_t> hk_has_hist_;  // item has >= 2 lifetime accesses

  UnifiedCacheStats stats_;
};

}  // namespace nc16

#endif  // NC16_RUNTIME_RLS_CACHE_H_
