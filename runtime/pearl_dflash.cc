// Copyright 2026 NemoChonk-16G Contributors
// Implementation of C++20 PEARL Async NPU-Draft / GPU-Verify Orchestrator &
// Hybrid Confidence-Adaptive SuffixDecoding + NVMe-DFlash-80M-NPU Router.

#include "pearl_dflash.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>

namespace nc16 {

namespace {

using SteadyClock = std::chrono::steady_clock;

inline uint64_t SplitMix64Step(uint64_t x) {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}

inline int32_t ArgmaxRowExact(const float* row, uint32_t vocab_size) {
  uint32_t best_idx = 0;
  float best_val = row[0];
  for (uint32_t v = 1; v < vocab_size; ++v) {
    if (row[v] > best_val) {
      best_val = row[v];
      best_idx = v;
    }
  }
  return static_cast<int32_t>(best_idx);
}

// Single-token exact Leviathan check for PEARL pre-verify head / post-verify bonus.
// Returns true if draft_tok was accepted, false if rejected (in which case
// *out_tok receives the exact residual sample).
inline bool VerifySingleStochasticLeviathan(
    int32_t draft_tok, double q_x_in, const float* p_row, uint32_t vocab_size,
    ExactRng* rng, const float* q_row, int32_t* out_tok) {
  if (draft_tok < 0 || static_cast<uint32_t>(draft_tok) >= vocab_size) {
    *out_tok = rng->SampleCategorical(p_row, vocab_size);
    return false;
  }
  const double p_x = static_cast<double>(p_row[draft_tok]);
  double q_x = q_row ? static_cast<double>(q_row[draft_tok]) : q_x_in;
  if (q_x <= 0.0) q_x = 1.0;

  const double accept_prob = (p_x >= q_x) ? 1.0 : (p_x / q_x);
  const double u = rng->NextUniform01();
  if (u < accept_prob) {
    *out_tok = draft_tok;
    return true;
  }

  std::vector<float> residual(vocab_size);
  double rem_sum = 0.0;
  if (q_row) {
    for (uint32_t v = 0; v < vocab_size; ++v) {
      const double d =
          static_cast<double>(p_row[v]) - static_cast<double>(q_row[v]);
      const double pos = (d > 0.0) ? d : 0.0;
      residual[v] = static_cast<float>(pos);
      rem_sum += pos;
    }
  } else {
    for (uint32_t v = 0; v < vocab_size; ++v) {
      double pos = static_cast<double>(p_row[v]);
      if (static_cast<int32_t>(v) == draft_tok) {
        pos = std::max(0.0, pos - q_x);
      }
      residual[v] = static_cast<float>(pos);
      rem_sum += pos;
    }
  }

  if (rem_sum > 0.0) {
    const double inv_rem = 1.0 / rem_sum;
    for (uint32_t v = 0; v < vocab_size; ++v) {
      residual[v] = static_cast<float>(residual[v] * inv_rem);
    }
    *out_tok = rng->SampleCategorical(residual.data(), vocab_size);
  } else {
    *out_tok = rng->SampleCategorical(p_row, vocab_size);
  }
  return false;
}

}  // namespace

// ---------------------------------------------------------------------------
// Calibrated #887 Break-Even Curves (results/frontier_spec_2026.md Table 1.1)
// ---------------------------------------------------------------------------
std::vector<BreakEvenPoint> DefaultDFlash80MDecodeCurve() {
  // Novel unseen decode_cot_code (NC16-v4 + Q3_G64 CS + 80 MiB DFlash cache tax:
  // +1.23 MiB/tok -> K=1 = 40.52 ms / 24.68 tok/s).
  return {
      {1, 124.09, 1.000, 1.000, 1.000, 40.52},
      {2, 249.26, 2.009, 1.912, 1.533, 62.12},
      {3, 374.95, 3.022, 2.783, 2.080, 84.28},
      {4, 500.99, 4.037, 3.633, 2.623, 106.28},
      {5, 629.43, 5.072, 4.490, 3.178, 128.77},
      {6, 756.31, 6.095, 5.319, 3.731, 151.18},
      {8, 1011.76, 8.154, 6.992, 4.847, 196.40},
      {10, 1260.28, 10.156, 8.630, 5.949, 241.05},
      {12, 1506.74, 12.143, 10.247, 7.062, 286.15},
      {16, 1991.90, 16.052, 13.478, 9.307, 377.12},
  };
}

std::vector<BreakEvenPoint> DefaultDFlash80MWarmRepoCurve() {
  // Warm multi-file repo code (NC16-v4 + Q3_G64 CS + 80 MiB DFlash cache tax).
  return {
      {1, 92.62, 1.000, 1.000, 1.000, 36.37},
      {2, 185.13, 1.999, 1.904, 1.442, 52.45},
      {3, 278.26, 3.004, 2.770, 1.901, 69.14},
      {4, 371.07, 4.006, 3.595, 2.351, 85.51},
      {5, 464.40, 5.014, 4.430, 2.809, 102.16},
      {6, 560.05, 6.047, 5.260, 3.278, 119.22},
      {8, 747.30, 8.068, 6.860, 4.207, 153.01},
      {10, 940.11, 10.150, 8.480, 5.165, 187.85},
      {12, 1122.72, 12.122, 10.040, 6.090, 221.49},
      {16, 1482.07, 16.002, 13.380, 7.952, 289.21},
  };
}

uint64_t HashTokenPrefix(const int32_t* tokens, uint32_t count) {
  uint64_t h = 0x243F6A8885A308D3ULL ^ (static_cast<uint64_t>(count) * 0x9E3779B97F4A7C15ULL);
  if (!tokens || count == 0) return SplitMix64Step(h);
  // Hash full prefix cleanly (or fast rolling mix over all tokens).
  // To stay O(1) amortized on long sessions while still capturing length + head + tail,
  // mix length, first 16 tokens, and last 64 tokens.
  const uint32_t head_n = std::min<uint32_t>(count, 16U);
  for (uint32_t i = 0; i < head_n; ++i) {
    h = SplitMix64Step(h ^ (static_cast<uint64_t>(static_cast<uint32_t>(tokens[i])) +
                            (static_cast<uint64_t>(i) << 32)));
  }
  const uint32_t tail_start = (count > 64U) ? (count - 64U) : head_n;
  for (uint32_t i = tail_start; i < count; ++i) {
    h = SplitMix64Step(h ^ (static_cast<uint64_t>(static_cast<uint32_t>(tokens[i])) +
                            (static_cast<uint64_t>(i) << 32)));
  }
  return h;
}

double ComputeNormalizedEntropy(const float* probs, uint32_t vocab_size) {
  if (!probs || vocab_size <= 1) return 0.0;
  double h = 0.0;
  for (uint32_t i = 0; i < vocab_size; ++i) {
    const double p = static_cast<double>(probs[i]);
    if (p > 1e-12) {
      h -= p * std::log(p);
    }
  }
  const double max_h = std::log(static_cast<double>(vocab_size));
  return (max_h > 0.0) ? std::clamp(h / max_h, 0.0, 1.0) : 0.0;
}

double EstimateEntropyFromTop1(double top1_prob, uint32_t vocab_size) {
  const double p = std::clamp(top1_prob, 1e-9, 1.0 - 1e-9);
  if (vocab_size <= 1) return 0.0;
  // Upper-bound entropy given top-1 mass p (uniform over remaining V-1 tokens)
  // normalized by log(V), blended smoothly with binary entropy so low p -> high H.
  const double q = 1.0 - p;
  const double h_bin = -(p * std::log(p) + q * std::log(q));
  const double max_h = std::log(static_cast<double>(vocab_size));
  // Maximum possible entropy given top-1 prob p is H_bin(p) + (1-p)*log(V-1).
  // Normalized by log(V), that is cleanly dominated by (1 - p) + H_bin(p)/log(V).
  const double h_max_given_p =
      h_bin + q * std::log(static_cast<double>(vocab_size - 1));
  return std::clamp(h_max_given_p / max_h, 0.0, 1.0);
}

// ---------------------------------------------------------------------------
// GdpStateRollbackBuffer
// ---------------------------------------------------------------------------
GdpStateRollbackBuffer::GdpStateRollbackBuffer(size_t state_bytes,
                                               uint32_t max_spec_steps) {
  Resize(state_bytes, max_spec_steps);
}

void GdpStateRollbackBuffer::Resize(size_t state_bytes,
                                    uint32_t max_spec_steps) {
  state_bytes_ = state_bytes;
  max_steps_ = std::max<uint32_t>(1, max_spec_steps);
  committed_.assign(state_bytes_, 0);
  step_ring_.assign(state_bytes_ * static_cast<size_t>(max_steps_), 0);
  committed_pos_ = 0;
  rollback_count_ = 0;
  step_active_ = false;
  recorded_steps_ = 0;
}

void GdpStateRollbackBuffer::SetCommittedState(const uint8_t* state_ptr,
                                               size_t len, uint64_t token_pos) {
  if (len != state_bytes_) {
    Resize(len, max_steps_ > 0 ? max_steps_ : (kMaxDFlashBlockLen + 1));
  }
  if (state_ptr && state_bytes_ > 0) {
    std::memcpy(committed_.data(), state_ptr, state_bytes_);
  }
  committed_pos_ = token_pos;
  step_active_ = false;
  recorded_steps_ = 0;
}

void GdpStateRollbackBuffer::BeginVerifyStep(const RngState& rng_state) {
  pre_step_rng_ = rng_state;
  step_active_ = true;
  recorded_steps_ = 0;
}

void GdpStateRollbackBuffer::RecordStepState(uint32_t step_idx,
                                             const uint8_t* state_ptr,
                                             size_t len) {
  if (!state_ptr || len != state_bytes_ || state_bytes_ == 0) return;
  if (step_idx >= max_steps_) return;
  std::memcpy(step_ring_.data() + static_cast<size_t>(step_idx) * state_bytes_,
              state_ptr, state_bytes_);
  if (step_idx + 1 > recorded_steps_) {
    recorded_steps_ = step_idx + 1;
  }
}

bool GdpStateRollbackBuffer::CommitAndRollback(uint32_t accepted_draft_count,
                                               uint32_t drafted_len,
                                               uint8_t* out_live_state) {
  const bool rolled_back = (accepted_draft_count < drafted_len);
  if (state_bytes_ > 0 && accepted_draft_count < recorded_steps_) {
    const uint8_t* exact_ptr =
        step_ring_.data() +
        static_cast<size_t>(accepted_draft_count) * state_bytes_;
    std::memcpy(committed_.data(), exact_ptr, state_bytes_);
    if (out_live_state) {
      std::memcpy(out_live_state, exact_ptr, state_bytes_);
    }
  } else if (state_bytes_ > 0 && out_live_state) {
    std::memcpy(out_live_state, committed_.data(), state_bytes_);
  }
  committed_pos_ += static_cast<uint64_t>(accepted_draft_count) + 1ULL;
  if (rolled_back) {
    rollback_count_++;
  }
  step_active_ = false;
  recorded_steps_ = 0;
  return rolled_back;
}

void GdpStateRollbackBuffer::AbortStep(uint8_t* out_live_state, ExactRng* rng) {
  if (state_bytes_ > 0 && out_live_state) {
    std::memcpy(out_live_state, committed_.data(), state_bytes_);
  }
  if (rng && step_active_) {
    rng->RestoreState(pre_step_rng_);
  }
  if (step_active_) {
    rollback_count_++;
  }
  step_active_ = false;
  recorded_steps_ = 0;
}

uint64_t GdpStateRollbackBuffer::MemoryBytes() const {
  return committed_.capacity() + step_ring_.capacity();
}

// ---------------------------------------------------------------------------
// Exact DeltaProduct (gdp_hh=3) single-token recurrence step
// ---------------------------------------------------------------------------
void DeltaProductStepExact(uint32_t heads, uint32_t kdim, uint32_t vdim,
                           uint32_t hh, float* state_io, const float* q,
                           const float* k, const float* v, const float* beta,
                           const float* alpha, float* out_y) {
  if (!state_io || !q || !k || !v || !beta || !alpha || !out_y) return;
  const size_t kv_stride = static_cast<size_t>(kdim) * vdim;
  std::vector<float> proj(vdim);

  for (uint32_t h = 0; h < heads; ++h) {
    float* S = state_io + static_cast<size_t>(h) * kv_stride;
    const float a_h = alpha[h];

    // Step 0: apply decay alpha_h once before the hh Householder updates.
    for (size_t idx = 0; idx < kv_stride; ++idx) {
      S[idx] *= a_h;
    }

    // Steps 1..hh: exact sequential Householder DeltaRule updates:
    //   S <- S + beta_{h,j} * k_{h,j} (v_{h,j} - k_{h,j}^T S)
    for (uint32_t j = 0; j < hh; ++j) {
      const float* kj =
          k + (static_cast<size_t>(h) * hh + j) * static_cast<size_t>(kdim);
      const float* vj =
          v + (static_cast<size_t>(h) * hh + j) * static_cast<size_t>(vdim);
      const float bj = beta[static_cast<size_t>(h) * hh + j];

      for (uint32_t dv = 0; dv < vdim; ++dv) {
        float dot = 0.0f;
        for (uint32_t dk = 0; dk < kdim; ++dk) {
          dot += kj[dk] * S[static_cast<size_t>(dk) * vdim + dv];
        }
        proj[dv] = bj * (vj[dv] - dot);
      }
      for (uint32_t dk = 0; dk < kdim; ++dk) {
        const float k_val = kj[dk];
        float* S_row = S + static_cast<size_t>(dk) * vdim;
        for (uint32_t dv = 0; dv < vdim; ++dv) {
          S_row[dv] += k_val * proj[dv];
        }
      }
    }

    // Output readout: y_h = q_h^T S
    const float* qh = q + static_cast<size_t>(h) * kdim;
    float* yh = out_y + static_cast<size_t>(h) * vdim;
    for (uint32_t dv = 0; dv < vdim; ++dv) {
      float acc = 0.0f;
      for (uint32_t dk = 0; dk < kdim; ++dk) {
        acc += qh[dk] * S[static_cast<size_t>(dk) * vdim + dv];
      }
      yh[dv] = acc;
    }
  }
}

// ---------------------------------------------------------------------------
// PearlAsyncDraftWorker (Event-Driven std::thread, Zero Busy-Spin)
// ---------------------------------------------------------------------------
PearlAsyncDraftWorker::PearlAsyncDraftWorker() = default;

PearlAsyncDraftWorker::~PearlAsyncDraftWorker() { Stop(); }

void PearlAsyncDraftWorker::Start(DFlashDraftCallback cb) {
  Stop();
  {
    std::lock_guard<std::mutex> lk(mu_);
    cb_ = std::move(cb);
    stop_requested_ = false;
    has_pending_ = false;
    has_result_ = false;
  }
  running_.store(true, std::memory_order_release);
  thread_ = std::thread(&PearlAsyncDraftWorker::WorkerLoop, this);
}

void PearlAsyncDraftWorker::Stop() {
  if (thread_.joinable()) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_requested_ = true;
      has_pending_ = false;
    }
    cv_req_.notify_all();
    cv_done_.notify_all();
    thread_.join();
  }
  running_.store(false, std::memory_order_release);
}

uint64_t PearlAsyncDraftWorker::Submit(const int32_t* context,
                                       uint32_t context_len,
                                       uint32_t max_block_len,
                                       uint64_t prefix_hash) {
  std::lock_guard<std::mutex> lk(mu_);
  if (!running_.load(std::memory_order_acquire) || !cb_) return 0;
  const uint64_t id = next_job_id_++;
  pending_id_ = id;
  pending_hash_ = prefix_hash;
  pending_block_len_ = std::min<uint32_t>(max_block_len, kMaxDFlashBlockLen);
  pending_ctx_.assign(context, context + context_len);
  has_pending_ = true;
  cv_req_.notify_one();
  return id;
}

void PearlAsyncDraftWorker::Cancel(uint64_t job_id) {
  std::lock_guard<std::mutex> lk(mu_);
  if (job_id > cancelled_up_to_) {
    cancelled_up_to_ = job_id;
  }
  if (has_pending_ && pending_id_ <= cancelled_up_to_) {
    has_pending_ = false;
  }
  if (has_result_ && result_id_ <= cancelled_up_to_) {
    has_result_ = false;
  }
  cv_done_.notify_all();
}

bool PearlAsyncDraftWorker::IsReady(uint64_t job_id) const {
  std::lock_guard<std::mutex> lk(mu_);
  return has_result_ && result_id_ == job_id && job_id > cancelled_up_to_;
}

bool PearlAsyncDraftWorker::WaitResult(uint64_t job_id,
                                       DFlashBlockOutput* out_block,
                                       uint64_t* out_prefix_hash) {
  if (job_id == 0) return false;
  std::unique_lock<std::mutex> lk(mu_);
  cv_done_.wait(lk, [&]() {
    if (stop_requested_) return true;
    if (job_id <= cancelled_up_to_) return true;
    if (last_finished_id_ >= job_id) return true;
    return false;
  });

  if (stop_requested_ || job_id <= cancelled_up_to_) return false;
  if (!has_result_ || result_id_ != job_id) return false;
  if (out_block) *out_block = std::move(result_block_);
  if (out_prefix_hash) *out_prefix_hash = result_hash_;
  has_result_ = false;
  return true;
}

void PearlAsyncDraftWorker::WorkerLoop() {
  while (true) {
    uint64_t job_id = 0;
    uint64_t job_hash = 0;
    uint32_t block_len = 0;
    std::vector<int32_t> ctx;
    DFlashDraftCallback cb;

    {
      std::unique_lock<std::mutex> lk(mu_);
      cv_req_.wait(lk, [&]() { return stop_requested_ || has_pending_; });
      if (stop_requested_) break;
      job_id = pending_id_;
      job_hash = pending_hash_;
      block_len = pending_block_len_;
      ctx.swap(pending_ctx_);
      has_pending_ = false;
      cb = cb_;
      if (job_id <= cancelled_up_to_ || !cb) {
        if (job_id > last_finished_id_) last_finished_id_ = job_id;
        cv_done_.notify_all();
        continue;
      }
    }

    const auto t0 = SteadyClock::now();
    DFlashBlockOutput out =
        cb(ctx.empty() ? nullptr : ctx.data(),
           static_cast<uint32_t>(ctx.size()), block_len);
    const auto t1 = SteadyClock::now();
    if (out.draft_latency_us <= 0.0) {
      out.draft_latency_us =
          std::chrono::duration<double, std::micro>(t1 - t0).count();
    }
    if (out.count > kMaxDFlashBlockLen) out.count = kMaxDFlashBlockLen;

    {
      std::lock_guard<std::mutex> lk(mu_);
      if (job_id > cancelled_up_to_) {
        result_id_ = job_id;
        result_hash_ = job_hash;
        result_block_ = std::move(out);
        has_result_ = true;
      }
      if (job_id > last_finished_id_) last_finished_id_ = job_id;
      completed_jobs_.fetch_add(1, std::memory_order_relaxed);
    }
    cv_done_.notify_all();
  }
}

// ---------------------------------------------------------------------------
// HybridPearlRouter
// ---------------------------------------------------------------------------
HybridPearlRouter::HybridPearlRouter(const PearlDFlashConfig& cfg)
    : cfg_(cfg), suffix_trie_(cfg.suffix_cfg) {
  if (cfg_.dflash_block_len == 0) cfg_.dflash_block_len = 1;
  if (cfg_.dflash_block_len > kMaxDFlashBlockLen) {
    cfg_.dflash_block_len = kMaxDFlashBlockLen;
  }
  if (cfg_.max_dflash_draft_len > kMaxDFlashBlockLen) {
    cfg_.max_dflash_draft_len = kMaxDFlashBlockLen;
  }
  cfg_.suffix_cfg.enable_speculation = cfg_.enable_speculation;
  cfg_.suffix_cfg.use_repo_curve = cfg_.use_repo_curve;
  suffix_trie_.SetEnabled(cfg_.enable_speculation);

  curve_ = cfg_.use_repo_curve ? DefaultDFlash80MWarmRepoCurve()
                               : DefaultDFlash80MDecodeCurve();
  suffix_trie_.SetBreakEvenCurve(curve_);
  RefreshStatsMemory();
}

HybridPearlRouter::~HybridPearlRouter() { async_worker_.Stop(); }

void HybridPearlRouter::SetDFlashCallback(DFlashDraftCallback cb) {
  async_worker_.Stop();
  dflash_cb_ = std::move(cb);
  if (cfg_.enable_async_worker && dflash_cb_) {
    async_worker_.Start(dflash_cb_);
  }
}

void HybridPearlRouter::Reset(bool clear_corpus) {
  ClearPearlCache();
  suffix_trie_.Reset(clear_corpus);
  session_tokens_.clear();
  cascade_u_ema_ = 1.0;
  cascade_dflash_obs_ = 0;
  cascade_cooldown_remaining_ = 0;
  cascade_backoff_len_ = 1;
  stats_.rolling_dflash_utility = 1.0;
  RefreshStatsMemory();
}

void HybridPearlRouter::SetEnabled(bool enabled) {
  cfg_.enable_speculation = enabled;
  suffix_trie_.SetEnabled(enabled);
  if (!enabled) ClearPearlCache();
}

void HybridPearlRouter::SetPearlMode(PearlPipelineMode mode) {
  cfg_.pearl_mode = mode;
  if (mode == PearlPipelineMode::kSyncNoOverlap) {
    ClearPearlCache();
  }
}

void HybridPearlRouter::SetBreakEvenCurve(
    const std::vector<BreakEvenPoint>& curve) {
  if (curve.empty()) return;
  curve_ = curve;
  std::sort(curve_.begin(), curve_.end(),
            [](const BreakEvenPoint& a, const BreakEvenPoint& b) {
              return a.k < b.k;
            });
  suffix_trie_.SetBreakEvenCurve(curve_);
}

double HybridPearlRouter::AlphaStarE2E(uint32_t k_total) const {
  return suffix_trie_.AlphaStarE2E(k_total);
}

double HybridPearlRouter::MColdMiB(uint32_t k_total) const {
  return suffix_trie_.MColdMiB(k_total);
}

double HybridPearlRouter::StepTimeMs(uint32_t k_total) const {
  if (curve_.empty()) return 40.52 * static_cast<double>(std::max<uint32_t>(1, k_total));
  if (k_total <= curve_.front().k) return curve_.front().t_step_ms;
  if (k_total >= curve_.back().k) {
    if (curve_.size() >= 2) {
      const auto& p0 = curve_[curve_.size() - 2];
      const auto& p1 = curve_.back();
      const double slope =
          (p1.t_step_ms - p0.t_step_ms) /
          static_cast<double>(std::max<uint32_t>(1, p1.k - p0.k));
      return p1.t_step_ms + slope * static_cast<double>(k_total - p1.k);
    }
    return curve_.back().t_step_ms;
  }
  for (size_t i = 1; i < curve_.size(); ++i) {
    if (k_total <= curve_[i].k) {
      const auto& p0 = curve_[i - 1];
      const auto& p1 = curve_[i];
      const double u = static_cast<double>(k_total - p0.k) /
                       static_cast<double>(std::max<uint32_t>(1, p1.k - p0.k));
      return p0.t_step_ms + u * (p1.t_step_ms - p0.t_step_ms);
    }
  }
  return curve_.back().t_step_ms;
}

uint64_t HybridPearlRouter::AddCorpus(const int32_t* tokens, uint32_t count) {
  const uint64_t added = suffix_trie_.AddCorpus(tokens, count);
  RefreshStatsMemory();
  return added;
}

void HybridPearlRouter::AppendSessionTokens(const int32_t* tokens,
                                            uint32_t count) {
  if (!tokens || count == 0) return;
  session_tokens_.insert(session_tokens_.end(), tokens, tokens + count);
  suffix_trie_.AppendSessionTokens(tokens, count);
  // Keep bounded session mirror matching suffix_trie token budget (<= 8 MiB -> 2M tokens).
  constexpr size_t kMaxSessionMirror = 1024 * 1024;
  if (session_tokens_.size() > kMaxSessionMirror) {
    session_tokens_.erase(
        session_tokens_.begin(),
        session_tokens_.begin() + (session_tokens_.size() - kMaxSessionMirror / 2));
  }
  RefreshStatsMemory();
}

uint64_t HybridPearlRouter::CurrentPrefixHash() const {
  return HashTokenPrefix(
      session_tokens_.empty() ? nullptr : session_tokens_.data(),
      static_cast<uint32_t>(session_tokens_.size()));
}

void HybridPearlRouter::ClearPearlCache() {
  pearl_cache_valid_ = false;
  pearl_cache_prefix_hash_ = 0;
  pearl_cached_block_ = DFlashBlockOutput{};
}

void HybridPearlRouter::RefreshStatsMemory() {
  stats_.orchestrator_memory_bytes = MemoryBytes();
  stats_.async_jobs_completed = async_worker_.CompletedJobs();
}

uint64_t HybridPearlRouter::MemoryBytes() const {
  return suffix_trie_.MemoryBytes() +
         session_tokens_.capacity() * sizeof(int32_t) +
         pearl_cached_block_.full_dists.capacity() * sizeof(float) +
         sizeof(HybridPearlRouter);
}

uint32_t HybridPearlRouter::SelectAdaptiveDFlashDraftLen(
    const DFlashBlockOutput& raw, bool exposed_draft_cost,
    double* out_expected_alpha, double* out_step0_entropy,
    bool* out_entropy_dropped, bool* out_breakeven_dropped) const {
  if (out_expected_alpha) *out_expected_alpha = 1.0;
  if (out_step0_entropy) *out_step0_entropy = 1.0;
  if (out_entropy_dropped) *out_entropy_dropped = false;
  if (out_breakeven_dropped) *out_breakeven_dropped = false;

  const uint32_t avail = std::min<uint32_t>(raw.count, cfg_.max_dflash_draft_len);
  if (avail == 0) return 0;

  // Step 0 entropy & confidence gate (0% slowdown on adversarial/random streams!)
  const double p0 = std::clamp(static_cast<double>(raw.token_probs[0]), 0.0, 1.0);
  const double h0 = (raw.token_entropies[0] >= 0.0f)
                        ? static_cast<double>(raw.token_entropies[0])
                        : EstimateEntropyFromTop1(p0);
  if (out_step0_entropy) *out_step0_entropy = h0;

  if (h0 > cfg_.max_draft_entropy || p0 < cfg_.min_first_token_prob) {
    if (out_entropy_dropped) *out_entropy_dropped = true;
    return 0;
  }

  // Confidence-adaptive Dinkelbach prefix cutoff + E2E throughput maximization
  // (results/frontier_spec_2026.md Exp 5B: linear chain ONLY, K in [1..12]).
  const double t_k1 = StepTimeMs(1);
  const double k1_tps = 1000.0 / std::max(t_k1, 1e-6);
  const double draft_ms = exposed_draft_cost ? cfg_.dflash_draft_ms : 0.0;

  double best_tps = k1_tps * cfg_.breakeven_margin;
  double best_alpha = 1.0;
  uint32_t best_d = 0;

  double cum_p = 1.0;
  double exp_alpha = 1.0;
  for (uint32_t j = 0; j < avail; ++j) {
    const double pj = std::clamp(static_cast<double>(raw.token_probs[j]), 0.0, 1.0);
    const double hj = (raw.token_entropies[j] >= 0.0f)
                          ? static_cast<double>(raw.token_entropies[j])
                          : EstimateEntropyFromTop1(pj);
    if (hj > cfg_.max_draft_entropy) break;
    cum_p *= pj;
    if (cum_p < cfg_.dinkelbach_tau_d) break;
    exp_alpha += cum_p;

    const uint32_t d = j + 1;
    if (d < cfg_.min_dflash_draft_len) continue;
    const uint32_t k_tot = d + 1;
    // Under PEARL post-verify, full-accept (prob cum_p) hides next draft latency!
    const double eff_draft_ms =
        (cfg_.pearl_mode == PearlPipelineMode::kSyncNoOverlap)
            ? draft_ms
            : (1.0 - cum_p) * draft_ms;
    const double step_ms = StepTimeMs(k_tot) + eff_draft_ms;
    const double tps = (exp_alpha * 1000.0) / std::max(step_ms, 1e-6);
    if (tps > best_tps) {
      best_tps = tps;
      best_alpha = exp_alpha;
      best_d = d;
    }
  }

  if (best_d == 0) {
    if (out_breakeven_dropped) *out_breakeven_dropped = true;
    return 0;
  }
  if (out_expected_alpha) *out_expected_alpha = best_alpha;
  return best_d;
}

HybridDraftProposal HybridPearlRouter::Propose(const int32_t* context,
                                               uint32_t context_len) {
  HybridDraftProposal prop;
  const int32_t* ctx_ptr =
      (context && context_len > 0)
          ? context
          : (session_tokens_.empty() ? nullptr : session_tokens_.data());
  const uint32_t ctx_len =
      (context && context_len > 0)
          ? context_len
          : static_cast<uint32_t>(session_tokens_.size());
  prop.prefix_hash = HashTokenPrefix(ctx_ptr, ctx_len);

  if (!cfg_.enable_speculation) {
    prop.tier = DraftTier::kFallbackK1;
    stats_.k1_fallback_steps++;
    return prop;
  }

  // -------------------------------------------------------------------------
  // Tier 1: Zero-Weight SuffixTrie (#878, ~4 us lookup, 0 MiB model RAM)
  // -------------------------------------------------------------------------
  const auto t_sfx0 = SteadyClock::now();
  const SuffixDraftProposal sfx = suffix_trie_.Propose(ctx_ptr, ctx_len);
  const auto t_sfx1 = SteadyClock::now();
  const double sfx_us =
      std::chrono::duration<double, std::micro>(t_sfx1 - t_sfx0).count();

  if (sfx.draft_len > 0) {
    // Check if an already-ready PEARL pre-drafted block offers strictly better
    // expected yield on the exact same prefix; otherwise SuffixTrie wins!
    bool use_suffix = true;
    if (pearl_cache_valid_ && pearl_cache_prefix_hash_ == prop.prefix_hash) {
      double p_alpha = 1.0;
      const uint32_t pd = SelectAdaptiveDFlashDraftLen(
          pearl_cached_block_, /*exposed_draft_cost=*/false, &p_alpha);
      if (pd > 0 && p_alpha > sfx.expected_alpha * 1.15) {
        use_suffix = false;
      }
    }

    if (use_suffix) {
      ClearPearlCache();
      prop.tier = DraftTier::kSuffixTrie;
      prop.draft_len = sfx.draft_len;
      prop.k_total = sfx.draft_len + 1;
      prop.suffix_match_len = sfx.match_len;
      prop.confidence = sfx.confidence;
      prop.step0_entropy = EstimateEntropyFromTop1(sfx.confidence);
      prop.expected_alpha = sfx.expected_alpha;
      prop.alpha_star_e2e = sfx.alpha_star_e2e;
      prop.exposed_draft_us = sfx_us;
      std::memcpy(prop.tokens, sfx.tokens, sizeof(int32_t) * sfx.draft_len);
      std::memcpy(prop.token_probs, sfx.token_probs,
                  sizeof(float) * sfx.draft_len);
      stats_.suffix_steps++;
      return prop;
    }
  }

  // -------------------------------------------------------------------------
  // Tier 2A: PEARL Post-Verify Pre-Drafted Block (0.0 us exposed draft time!)
  // -------------------------------------------------------------------------
  if (cfg_.enable_dflash && pearl_cache_valid_ &&
      pearl_cache_prefix_hash_ == prop.prefix_hash) {
    DFlashBlockOutput cached = std::move(pearl_cached_block_);
    ClearPearlCache();

    double exp_alpha = 1.0;
    double h0 = 0.0;
    bool ent_drop = false;
    bool be_drop = false;
    const uint32_t d = SelectAdaptiveDFlashDraftLen(
        cached, /*exposed_draft_cost=*/false, &exp_alpha, &h0, &ent_drop,
        &be_drop);
    if (d > 0) {
      prop.tier = DraftTier::kPearlPreDrafted;
      prop.draft_len = d;
      prop.k_total = d + 1;
      prop.confidence = static_cast<double>(cached.token_probs[0]);
      prop.step0_entropy = h0;
      prop.expected_alpha = exp_alpha;
      prop.alpha_star_e2e = AlphaStarE2E(d + 1);
      prop.exposed_draft_us = 0.0;
      std::memcpy(prop.tokens, cached.tokens, sizeof(int32_t) * d);
      std::memcpy(prop.token_probs, cached.token_probs, sizeof(float) * d);
      if (!cached.full_dists.empty() && cached.vocab_size > 0 &&
          cached.full_dists.size() >= static_cast<size_t>(d) * cached.vocab_size) {
        prop.vocab_size = cached.vocab_size;
        prop.full_dists.assign(
            cached.full_dists.begin(),
            cached.full_dists.begin() + static_cast<size_t>(d) * cached.vocab_size);
      }
      stats_.pearl_pre_drafted_steps++;
      return prop;
    }
    if (ent_drop) stats_.entropy_drops++;
    if (be_drop) stats_.breakeven_drops++;
    prop.tier = DraftTier::kFallbackK1;
    prop.step0_entropy = h0;
    stats_.k1_fallback_steps++;
    return prop;
  }

  ClearPearlCache();

  // -------------------------------------------------------------------------
  // Tier 2B: Fresh DFlash-80M Parallel Block Draft (with Cascade Utility Guard)
  // -------------------------------------------------------------------------
  if (!cfg_.enable_dflash || !dflash_cb_) {
    prop.tier = DraftTier::kFallbackK1;
    stats_.k1_fallback_steps++;
    return prop;
  }

  if (cfg_.enable_cascade_guard && cascade_cooldown_remaining_ > 0) {
    cascade_cooldown_remaining_--;
    stats_.cascade_cooldown_drops++;
    stats_.k1_fallback_steps++;
    prop.tier = DraftTier::kFallbackK1;
    return prop;
  }

  const auto t_df0 = SteadyClock::now();
  DFlashBlockOutput raw =
      dflash_cb_(ctx_ptr, ctx_len, cfg_.dflash_block_len);
  const auto t_df1 = SteadyClock::now();
  if (raw.draft_latency_us <= 0.0) {
    raw.draft_latency_us =
        std::chrono::duration<double, std::micro>(t_df1 - t_df0).count();
  }
  if (raw.count > kMaxDFlashBlockLen) raw.count = kMaxDFlashBlockLen;

  double exp_alpha = 1.0;
  double h0 = 1.0;
  bool ent_drop = false;
  bool be_drop = false;
  const uint32_t d = SelectAdaptiveDFlashDraftLen(
      raw, /*exposed_draft_cost=*/true, &exp_alpha, &h0, &ent_drop, &be_drop);

  if (d == 0) {
    if (ent_drop) stats_.entropy_drops++;
    if (be_drop) stats_.breakeven_drops++;
    stats_.k1_fallback_steps++;
    prop.tier = DraftTier::kFallbackK1;
    prop.step0_entropy = h0;
    prop.exposed_draft_us = raw.draft_latency_us;
    return prop;
  }

  prop.tier = DraftTier::kDFlashNpu;
  prop.draft_len = d;
  prop.k_total = d + 1;
  prop.confidence = static_cast<double>(raw.token_probs[0]);
  prop.step0_entropy = h0;
  prop.expected_alpha = exp_alpha;
  prop.alpha_star_e2e = AlphaStarE2E(d + 1);
  prop.exposed_draft_us = raw.draft_latency_us;
  std::memcpy(prop.tokens, raw.tokens, sizeof(int32_t) * d);
  std::memcpy(prop.token_probs, raw.token_probs, sizeof(float) * d);
  if (!raw.full_dists.empty() && raw.vocab_size > 0 &&
      raw.full_dists.size() >= static_cast<size_t>(d) * raw.vocab_size) {
    prop.vocab_size = raw.vocab_size;
    prop.full_dists.assign(
        raw.full_dists.begin(),
        raw.full_dists.begin() + static_cast<size_t>(d) * raw.vocab_size);
  }
  stats_.dflash_steps++;
  return prop;
}

uint32_t HybridPearlRouter::MidLayerTruncate(
    const HybridDraftProposal& prop, uint32_t k_cur,
    const uint32_t* marginal_cold_misses) {
  if (k_cur <= 1 || !marginal_cold_misses) return std::max<uint32_t>(1, k_cur);
  if (prop.tier == DraftTier::kSuffixTrie) {
    const uint32_t k_new = suffix_trie_.MidLayerTruncate(
        k_cur, prop.suffix_match_len, marginal_cold_misses);
    if (k_new < k_cur) stats_.mid_layer_truncations++;
    return k_new;
  }
  const uint32_t budget = cfg_.dflash_mid_cold_budget;
  for (uint32_t pos = 1; pos < k_cur; ++pos) {
    if (marginal_cold_misses[pos] > budget) {
      stats_.mid_layer_truncations++;
      return pos;
    }
  }
  return k_cur;
}

uint64_t HybridPearlRouter::LaunchPostVerifyAsync(
    const HybridDraftProposal& prop) {
  if (!cfg_.enable_speculation || !cfg_.enable_dflash) return 0;
  if (cfg_.pearl_mode == PearlPipelineMode::kSyncNoOverlap) return 0;
  if (prop.draft_len == 0 || !dflash_cb_) return 0;
  if (cfg_.enable_cascade_guard && cascade_cooldown_remaining_ > 0) return 0;

  // Build speculative context H_spec = H + [x_0 .. x_{d-1}] (assuming full accept).
  // The NPU drafts B_next = [x'_0, x'_1 .. x'_{B-1}] starting from H_spec, where
  // x'_0 predicts the target bonus token y_d!
  std::vector<int32_t> spec_ctx = session_tokens_;
  spec_ctx.insert(spec_ctx.end(), prop.tokens, prop.tokens + prop.draft_len);
  const uint64_t spec_hash = HashTokenPrefix(
      spec_ctx.data(), static_cast<uint32_t>(spec_ctx.size()));

  stats_.post_verify_launches++;
  if (cfg_.enable_async_worker && async_worker_.IsRunning()) {
    return async_worker_.Submit(
        spec_ctx.data(), static_cast<uint32_t>(spec_ctx.size()),
        cfg_.dflash_block_len, spec_hash);
  }
  return 0;
}

void HybridPearlRouter::ObserveStepUtility(const HybridDraftProposal& prop,
                                           uint32_t accepted_draft,
                                           uint32_t emitted) {
  stats_.total_steps++;
  stats_.total_drafted_tokens += prop.draft_len;
  stats_.total_accepted_draft_tokens += accepted_draft;
  stats_.total_emitted_tokens += emitted;

  if (prop.tier == DraftTier::kSuffixTrie) {
    suffix_trie_.ObserveVerification(prop.suffix_match_len, prop.draft_len,
                                     accepted_draft, emitted);
  } else if (prop.tier == DraftTier::kDFlashNpu ||
             prop.tier == DraftTier::kPearlPreDrafted) {
    const double a_star = AlphaStarE2E(prop.draft_len + 1);
    const double u_step = static_cast<double>(emitted) / std::max(a_star, 1e-6);
    if (cascade_dflash_obs_ == 0) {
      cascade_u_ema_ = u_step;
    } else {
      cascade_u_ema_ = cfg_.cascade_ema_decay * cascade_u_ema_ +
                       (1.0 - cfg_.cascade_ema_decay) * u_step;
    }
    cascade_dflash_obs_++;
    stats_.rolling_dflash_utility = cascade_u_ema_;

    if (cfg_.enable_cascade_guard &&
        cascade_dflash_obs_ >= cfg_.cascade_warmup_steps) {
      if (cascade_u_ema_ < cfg_.cascade_min_utility) {
        cascade_cooldown_remaining_ = cascade_backoff_len_;
        cascade_backoff_len_ =
            std::min<uint32_t>(cascade_backoff_len_ * 2U, cfg_.cascade_max_cooldown);
      } else if (cascade_u_ema_ >= 1.0) {
        cascade_backoff_len_ = 1;
        cascade_cooldown_remaining_ = 0;
      }
    }
  }
}

void HybridPearlRouter::CacheRemainingPostDraft(
    const DFlashBlockOutput& next_block, uint64_t expected_prefix_hash) {
  if (next_block.count <= 1) {
    ClearPearlCache();
    return;
  }
  DFlashBlockOutput rem;
  rem.count = next_block.count - 1;
  rem.vocab_size = next_block.vocab_size;
  rem.draft_latency_us = 0.0;
  for (uint32_t i = 0; i < rem.count; ++i) {
    rem.tokens[i] = next_block.tokens[i + 1];
    rem.token_probs[i] = next_block.token_probs[i + 1];
    rem.token_entropies[i] = next_block.token_entropies[i + 1];
  }
  if (!next_block.full_dists.empty() && next_block.vocab_size > 0 &&
      next_block.full_dists.size() >=
          static_cast<size_t>(next_block.count) * next_block.vocab_size) {
    rem.full_dists.assign(
        next_block.full_dists.begin() + next_block.vocab_size,
        next_block.full_dists.begin() +
            static_cast<size_t>(next_block.count) * next_block.vocab_size);
  }
  pearl_cached_block_ = std::move(rem);
  pearl_cache_prefix_hash_ = expected_prefix_hash;
  pearl_cache_valid_ = true;
}

void HybridPearlRouter::ResolvePostVerifyGreedy(
    const HybridDraftProposal& prop, const float* bonus_logits_row,
    uint32_t vocab_size, uint64_t post_job_id, PearlStepOutcome* out) {
  if (post_job_id == 0) return;

  if (!out->all_accepted) {
    async_worker_.Cancel(post_job_id);
    stats_.post_verify_discards++;
    ClearPearlCache();
    return;
  }

  DFlashBlockOutput next_block;
  if (!async_worker_.WaitResult(post_job_id, &next_block) ||
      next_block.count == 0) {
    stats_.post_verify_discards++;
    ClearPearlCache();
    return;
  }

  // Exact greedy bonus token is ALREADY out->emitted_tokens[prop.draft_len]
  // (which equals ArgmaxRowExact(bonus_logits_row, vocab_size)).
  const int32_t bonus_tok = ArgmaxRowExact(bonus_logits_row, vocab_size);
  out->emitted_tokens[prop.draft_len] = bonus_tok;

  if (next_block.tokens[0] == bonus_tok && next_block.count > 1) {
    // EXACT PEARL post-verify hit! Remaining draft tokens [1..count-1] were
    // conditioned on the exact committed prefix H + [x_0..x_{d-1}, bonus_tok].
    std::vector<int32_t> next_prefix = session_tokens_;
    next_prefix.insert(next_prefix.end(), out->emitted_tokens,
                       out->emitted_tokens + out->emitted_count);
    const uint64_t next_hash = HashTokenPrefix(
        next_prefix.data(), static_cast<uint32_t>(next_prefix.size()));
    CacheRemainingPostDraft(next_block, next_hash);
    out->pearl_post_verify_hit = true;
    stats_.post_verify_hits++;
  } else {
    stats_.post_verify_bonus_misses++;
    ClearPearlCache();
  }
}

void HybridPearlRouter::ResolvePostVerifyStochastic(
    const HybridDraftProposal& prop, const float* bonus_probs_row,
    uint32_t vocab_size, ExactRng* rng, uint64_t post_job_id,
    PearlStepOutcome* out) {
  if (post_job_id == 0) return;

  if (!out->all_accepted) {
    async_worker_.Cancel(post_job_id);
    stats_.post_verify_discards++;
    ClearPearlCache();
    return;
  }

  DFlashBlockOutput next_block;
  if (!async_worker_.WaitResult(post_job_id, &next_block) ||
      next_block.count == 0) {
    // Fallback to pure target bonus draw if worker was unavailable.
    out->emitted_tokens[prop.draft_len] =
        rng->SampleCategorical(bonus_probs_row, vocab_size);
    out->post_rng_state = rng->SaveState();
    stats_.post_verify_discards++;
    ClearPearlCache();
    return;
  }

  // Exact Leviathan verification of x'_0 against bonus distribution P_d!
  // By Leviathan et al. (arXiv:2211.17192), the emitted token y_d has EXACT
  // distribution P_d regardless of whether x'_0 is accepted or rejected.
  const float* q0_row =
      (!next_block.full_dists.empty() && next_block.vocab_size == vocab_size)
          ? next_block.full_dists.data()
          : nullptr;
  const double q0_scalar = q0_row ? static_cast<double>(q0_row[next_block.tokens[0]])
                                  : 1.0;  // Dirac exact when no full dist supplied
  int32_t bonus_tok = 0;
  const bool bonus_accepted = VerifySingleStochasticLeviathan(
      next_block.tokens[0], q0_scalar, bonus_probs_row, vocab_size, rng, q0_row,
      &bonus_tok);
  out->emitted_tokens[prop.draft_len] = bonus_tok;
  out->post_rng_state = rng->SaveState();

  if (bonus_accepted && next_block.count > 1) {
    std::vector<int32_t> next_prefix = session_tokens_;
    next_prefix.insert(next_prefix.end(), out->emitted_tokens,
                       out->emitted_tokens + out->emitted_count);
    const uint64_t next_hash = HashTokenPrefix(
        next_prefix.data(), static_cast<uint32_t>(next_prefix.size()));
    CacheRemainingPostDraft(next_block, next_hash);
    out->pearl_post_verify_hit = true;
    stats_.post_verify_hits++;
  } else {
    stats_.post_verify_bonus_misses++;
    ClearPearlCache();
  }
}

PearlStepOutcome HybridPearlRouter::VerifyGreedyWithPearl(
    const HybridDraftProposal& prop, const float* target_logits_flat,
    uint32_t vocab_size, uint64_t post_verify_job_id,
    GdpStateRollbackBuffer* gdp, uint8_t* live_gdp_out, bool auto_append) {
  PearlStepOutcome out;
  out.tier = prop.tier;
  out.drafted_len = prop.draft_len;
  out.verified_draft_len = prop.draft_len;

  const VerifyResult vr = VerifyGreedyExact(
      prop.draft_len > 0 ? prop.tokens : nullptr, prop.draft_len,
      target_logits_flat, vocab_size);

  out.emitted_count = vr.emitted_count;
  out.accepted_draft_count = vr.accepted_draft_count;
  out.all_accepted = vr.all_accepted;
  std::memcpy(out.emitted_tokens, vr.emitted_tokens,
              sizeof(int32_t) * vr.emitted_count);

  if (post_verify_job_id != 0) {
    const float* bonus_row =
        target_logits_flat + static_cast<size_t>(prop.draft_len) * vocab_size;
    ResolvePostVerifyGreedy(prop, bonus_row, vocab_size, post_verify_job_id,
                            &out);
  }

  if (gdp) {
    out.gdp_rolled_back = gdp->CommitAndRollback(
        out.accepted_draft_count, prop.draft_len, live_gdp_out);
    if (out.gdp_rolled_back) stats_.gdp_rollbacks++;
  }

  ObserveStepUtility(prop, out.accepted_draft_count, out.emitted_count);
  if (auto_append && out.emitted_count > 0) {
    AppendSessionTokens(out.emitted_tokens, out.emitted_count);
  }
  RefreshStatsMemory();
  return out;
}

PearlStepOutcome HybridPearlRouter::VerifyStochasticWithPearl(
    const HybridDraftProposal& prop, const float* target_probs_flat,
    uint32_t vocab_size, ExactRng* rng, uint64_t post_verify_job_id,
    GdpStateRollbackBuffer* gdp, uint8_t* live_gdp_out, bool auto_append) {
  PearlStepOutcome out;
  out.tier = prop.tier;
  out.drafted_len = prop.draft_len;
  out.verified_draft_len = prop.draft_len;
  if (!target_probs_flat || vocab_size == 0 || !rng) return out;

  const float* draft_dist_ptr =
      (!prop.full_dists.empty() && prop.vocab_size == vocab_size &&
       prop.full_dists.size() >= static_cast<size_t>(prop.draft_len) * vocab_size)
          ? prop.full_dists.data()
          : nullptr;

  if (post_verify_job_id == 0 || prop.draft_len == 0) {
    // Standard exact Leviathan verification (matches SuffixTrie bit-for-bit!).
    const VerifyResult vr = VerifyStochasticLeviathan(
        prop.draft_len > 0 ? prop.tokens : nullptr, nullptr, prop.draft_len,
        target_probs_flat, vocab_size, rng, draft_dist_ptr);
    out.emitted_count = vr.emitted_count;
    out.accepted_draft_count = vr.accepted_draft_count;
    out.all_accepted = vr.all_accepted;
    out.post_rng_state = vr.post_rng_state;
    std::memcpy(out.emitted_tokens, vr.emitted_tokens,
                sizeof(int32_t) * vr.emitted_count);
  } else {
    // Verify draft positions 0..d-1 first; if all d accepted, resolve bonus
    // position d directly against PEARL post-verify's x'_0 using exact Leviathan!
    bool rejected = false;
    for (uint32_t i = 0; i < prop.draft_len; ++i) {
      const float* p_row =
          target_probs_flat + static_cast<size_t>(i) * vocab_size;
      const float* q_row =
          draft_dist_ptr
              ? (draft_dist_ptr + static_cast<size_t>(i) * vocab_size)
              : nullptr;
      int32_t tok = 0;
      const bool acc = VerifySingleStochasticLeviathan(
          prop.tokens[i], 1.0, p_row, vocab_size, rng, q_row, &tok);
      out.emitted_tokens[out.emitted_count++] = tok;
      if (acc) {
        out.accepted_draft_count++;
      } else {
        rejected = true;
        break;
      }
    }
    out.all_accepted = !rejected;
    if (!rejected) {
      out.emitted_count = prop.draft_len + 1;
      const float* bonus_row =
          target_probs_flat + static_cast<size_t>(prop.draft_len) * vocab_size;
      ResolvePostVerifyStochastic(prop, bonus_row, vocab_size, rng,
                                  post_verify_job_id, &out);
    } else {
      out.post_rng_state = rng->SaveState();
      async_worker_.Cancel(post_verify_job_id);
      stats_.post_verify_discards++;
      ClearPearlCache();
    }
  }

  if (gdp) {
    out.gdp_rolled_back = gdp->CommitAndRollback(
        out.accepted_draft_count, prop.draft_len, live_gdp_out);
    if (out.gdp_rolled_back) stats_.gdp_rollbacks++;
  }

  ObserveStepUtility(prop, out.accepted_draft_count, out.emitted_count);
  if (auto_append && out.emitted_count > 0) {
    AppendSessionTokens(out.emitted_tokens, out.emitted_count);
  }
  RefreshStatsMemory();
  return out;
}

PearlStepOutcome HybridPearlRouter::ExecutePearlPreVerifyStep(
    int32_t head_token, float head_prob, const float* head_target_row,
    uint32_t vocab_size, bool stochastic, ExactRng* rng,
    const TargetLogitsFn& tail_verify_fn, GdpStateRollbackBuffer* gdp,
    uint8_t* live_gdp_out, bool auto_append) {
  PearlStepOutcome out;
  out.tier = DraftTier::kDFlashNpu;
  out.pre_verified_head = true;
  if (!head_target_row || vocab_size == 0) return out;
  if (stochastic && !rng) return out;

  // Step 1: Launch async NPU tail draft for H + [head_token] IN PARALLEL with
  // pre-verifying head_token against row-0 target distribution!
  uint64_t tail_job_id = 0;
  std::vector<int32_t> tail_ctx = session_tokens_;
  tail_ctx.push_back(head_token);
  const uint64_t tail_hash = HashTokenPrefix(
      tail_ctx.data(), static_cast<uint32_t>(tail_ctx.size()));

  if (cfg_.enable_dflash && dflash_cb_ && cfg_.enable_async_worker &&
      async_worker_.IsRunning()) {
    const uint32_t tail_max =
        cfg_.dflash_block_len > 1 ? (cfg_.dflash_block_len - 1) : 1;
    tail_job_id = async_worker_.Submit(
        tail_ctx.data(), static_cast<uint32_t>(tail_ctx.size()), tail_max,
        tail_hash);
  }

  // Step 2: Pre-Verify head_token against row-0 target logits/probs!
  int32_t head_emitted = 0;
  bool head_accepted = false;
  if (!stochastic) {
    head_emitted = ArgmaxRowExact(head_target_row, vocab_size);
    head_accepted = (head_emitted == head_token);
  } else {
    head_accepted = VerifySingleStochasticLeviathan(
        head_token, 1.0, head_target_row, vocab_size, rng, nullptr,
        &head_emitted);
    out.post_rng_state = rng->SaveState();
  }

  out.emitted_tokens[0] = head_emitted;
  out.emitted_count = 1;

  if (!head_accepted) {
    // PEARL Pre-Verify REJECT: cancel in-flight async tail draft immediately!
    // Zero tail tokens verified; exact rollback to S_0!
    if (tail_job_id != 0) {
      async_worker_.Cancel(tail_job_id);
    }
    ClearPearlCache();
    out.pre_verify_rejected = true;
    out.drafted_len = 1;
    out.verified_draft_len = 1;
    out.accepted_draft_count = 0;
    out.all_accepted = false;
    stats_.pre_verify_rejects++;

    if (gdp) {
      out.gdp_rolled_back = gdp->CommitAndRollback(0, 1, live_gdp_out);
      if (out.gdp_rolled_back) stats_.gdp_rollbacks++;
    }
    HybridDraftProposal dummy;
    dummy.tier = DraftTier::kDFlashNpu;
    dummy.draft_len = 1;
    dummy.token_probs[0] = head_prob;
    ObserveStepUtility(dummy, 0, 1);
    if (auto_append) {
      AppendSessionTokens(out.emitted_tokens, 1);
    }
    RefreshStatsMemory();
    return out;
  }

  // Step 3: Pre-Verify ACCEPT! Join async NPU tail draft (already overlapped!).
  stats_.pre_verify_accepts++;
  DFlashBlockOutput tail_raw;
  bool got_tail = false;
  if (tail_job_id != 0) {
    got_tail = async_worker_.WaitResult(tail_job_id, &tail_raw);
  } else if (cfg_.enable_dflash && dflash_cb_) {
    const uint32_t tail_max =
        cfg_.dflash_block_len > 1 ? (cfg_.dflash_block_len - 1) : 1;
    tail_raw = dflash_cb_(tail_ctx.data(), static_cast<uint32_t>(tail_ctx.size()),
                          tail_max);
    got_tail = (tail_raw.count > 0);
  }

  uint32_t tail_d = 0;
  if (got_tail && tail_raw.count > 0) {
    tail_d = SelectAdaptiveDFlashDraftLen(tail_raw, /*exposed_draft_cost=*/false);
    if (tail_d + 1 > cfg_.max_dflash_draft_len) {
      tail_d = cfg_.max_dflash_draft_len > 1 ? (cfg_.max_dflash_draft_len - 1) : 0;
    }
  }

  out.drafted_len = 1 + tail_d;
  out.verified_draft_len = 1 + tail_d;
  out.accepted_draft_count = 1;

  if (!tail_verify_fn) {
    // Caller did not supply a tail verifier; only 1 token (head_token) was
    // emitted, so the exact post-step recurrent state is S_0 (emitted_count - 1).
    out.all_accepted = (tail_d == 0);
    if (gdp) {
      out.gdp_rolled_back = gdp->CommitAndRollback(0, 0, live_gdp_out);
      if (out.gdp_rolled_back) stats_.gdp_rollbacks++;
    }
    if (auto_append) AppendSessionTokens(out.emitted_tokens, 1);
    RefreshStatsMemory();
    return out;
  }

  // Launch PEARL Post-Verify async next-block draft concurrently with tail verify!
  uint64_t post_job_id = 0;
  if (cfg_.pearl_mode == PearlPipelineMode::kPreAndPostVerify &&
      tail_d > 0 && dflash_cb_ && cfg_.enable_async_worker &&
      async_worker_.IsRunning()) {
    std::vector<int32_t> next_ctx = tail_ctx;
    next_ctx.insert(next_ctx.end(), tail_raw.tokens, tail_raw.tokens + tail_d);
    const uint64_t next_hash = HashTokenPrefix(
        next_ctx.data(), static_cast<uint32_t>(next_ctx.size()));
    stats_.post_verify_launches++;
    post_job_id = async_worker_.Submit(
        next_ctx.data(), static_cast<uint32_t>(next_ctx.size()),
        cfg_.dflash_block_len, next_hash);
  }

  // Run target verification on tail [0..tail_d] (produces tail_d + 1 rows:
  // rows 0..tail_d-1 verify tail_raw.tokens[0..tail_d-1], row tail_d is bonus!).
  std::vector<float> tail_target_flat(
      static_cast<size_t>(tail_d + 1) * vocab_size);
  tail_verify_fn(tail_d > 0 ? tail_raw.tokens : nullptr, tail_d,
                 tail_target_flat.data());

  if (!stochastic) {
    const VerifyResult tv = VerifyGreedyExact(
        tail_d > 0 ? tail_raw.tokens : nullptr, tail_d, tail_target_flat.data(),
        vocab_size);
    for (uint32_t i = 0; i < tv.emitted_count; ++i) {
      out.emitted_tokens[out.emitted_count++] = tv.emitted_tokens[i];
    }
    out.accepted_draft_count += tv.accepted_draft_count;
    out.all_accepted = tv.all_accepted;

    if (post_job_id != 0) {
      HybridDraftProposal full_prop;
      full_prop.draft_len = 1 + tail_d;
      const float* bonus_row =
          tail_target_flat.data() + static_cast<size_t>(tail_d) * vocab_size;
      ResolvePostVerifyGreedy(full_prop, bonus_row, vocab_size, post_job_id,
                              &out);
    }
  } else {
    const float* tail_dist_ptr =
        (!tail_raw.full_dists.empty() && tail_raw.vocab_size == vocab_size &&
         tail_raw.full_dists.size() >= static_cast<size_t>(tail_d) * vocab_size)
            ? tail_raw.full_dists.data()
            : nullptr;
    if (post_job_id == 0 || tail_d == 0) {
      const VerifyResult tv = VerifyStochasticLeviathan(
          tail_d > 0 ? tail_raw.tokens : nullptr, nullptr, tail_d,
          tail_target_flat.data(), vocab_size, rng, tail_dist_ptr);
      for (uint32_t i = 0; i < tv.emitted_count; ++i) {
        out.emitted_tokens[out.emitted_count++] = tv.emitted_tokens[i];
      }
      out.accepted_draft_count += tv.accepted_draft_count;
      out.all_accepted = tv.all_accepted;
      out.post_rng_state = tv.post_rng_state;
    } else {
      bool rejected = false;
      for (uint32_t i = 0; i < tail_d; ++i) {
        const float* p_row =
            tail_target_flat.data() + static_cast<size_t>(i) * vocab_size;
        const float* q_row =
            tail_dist_ptr ? (tail_dist_ptr + static_cast<size_t>(i) * vocab_size)
                          : nullptr;
        int32_t tok = 0;
        const bool acc = VerifySingleStochasticLeviathan(
            tail_raw.tokens[i], 1.0, p_row, vocab_size, rng, q_row, &tok);
        out.emitted_tokens[out.emitted_count++] = tok;
        if (acc) {
          out.accepted_draft_count++;
        } else {
          rejected = true;
          break;
        }
      }
      out.all_accepted = !rejected;
      if (!rejected) {
        out.emitted_count = 1 + tail_d + 1;
        HybridDraftProposal full_prop;
        full_prop.draft_len = 1 + tail_d;
        const float* bonus_row =
            tail_target_flat.data() + static_cast<size_t>(tail_d) * vocab_size;
        ResolvePostVerifyStochastic(full_prop, bonus_row, vocab_size, rng,
                                    post_job_id, &out);
      } else {
        out.post_rng_state = rng->SaveState();
        async_worker_.Cancel(post_job_id);
        stats_.post_verify_discards++;
        ClearPearlCache();
      }
    }
  }

  if (gdp) {
    out.gdp_rolled_back = gdp->CommitAndRollback(
        out.accepted_draft_count, out.drafted_len, live_gdp_out);
    if (out.gdp_rolled_back) stats_.gdp_rollbacks++;
  }

  HybridDraftProposal full_prop;
  full_prop.tier = DraftTier::kDFlashNpu;
  full_prop.draft_len = out.drafted_len;
  ObserveStepUtility(full_prop, out.accepted_draft_count, out.emitted_count);
  if (auto_append && out.emitted_count > 0) {
    AppendSessionTokens(out.emitted_tokens, out.emitted_count);
  }
  RefreshStatsMemory();
  return out;
}

}  // namespace nc16

// ---------------------------------------------------------------------------
// C ABI implementation
// ---------------------------------------------------------------------------
extern "C" {

void* nc16_pearl_create(uint32_t dflash_block_len, uint32_t max_dflash_draft_len,
                        double dinkelbach_tau_d, double min_first_token_prob,
                        double max_draft_entropy, double breakeven_margin,
                        double dflash_draft_ms, uint32_t dflash_ram_mib,
                        uint32_t pearl_mode, int enable_async_worker,
                        int enable_dflash, int enable_speculation,
                        int use_repo_curve, int enable_cascade_guard) {
  nc16::PearlDFlashConfig cfg;
  cfg.dflash_block_len = dflash_block_len;
  cfg.max_dflash_draft_len = max_dflash_draft_len;
  cfg.dinkelbach_tau_d = dinkelbach_tau_d;
  cfg.min_first_token_prob = min_first_token_prob;
  cfg.max_draft_entropy = max_draft_entropy;
  cfg.breakeven_margin = breakeven_margin;
  cfg.dflash_draft_ms = dflash_draft_ms;
  cfg.dflash_ram_mib = dflash_ram_mib;
  cfg.pearl_mode = static_cast<nc16::PearlPipelineMode>(
      pearl_mode <= 2U ? pearl_mode : 2U);
  cfg.enable_async_worker = (enable_async_worker != 0);
  cfg.enable_dflash = (enable_dflash != 0);
  cfg.enable_speculation = (enable_speculation != 0);
  cfg.use_repo_curve = (use_repo_curve != 0);
  cfg.enable_cascade_guard = (enable_cascade_guard != 0);
  cfg.suffix_cfg.enable_speculation = cfg.enable_speculation;
  cfg.suffix_cfg.use_repo_curve = cfg.use_repo_curve;
  return new nc16::HybridPearlRouter(cfg);
}

void nc16_pearl_destroy(void* handle) {
  delete static_cast<nc16::HybridPearlRouter*>(handle);
}

void nc16_pearl_reset(void* handle, int clear_corpus) {
  if (!handle) return;
  static_cast<nc16::HybridPearlRouter*>(handle)->Reset(clear_corpus != 0);
}

void nc16_pearl_set_enabled(void* handle, int enabled) {
  if (!handle) return;
  static_cast<nc16::HybridPearlRouter*>(handle)->SetEnabled(enabled != 0);
}

void nc16_pearl_set_dflash_enabled(void* handle, int enabled) {
  if (!handle) return;
  static_cast<nc16::HybridPearlRouter*>(handle)->SetDFlashEnabled(enabled != 0);
}

void nc16_pearl_set_mode(void* handle, uint32_t pearl_mode) {
  if (!handle) return;
  static_cast<nc16::HybridPearlRouter*>(handle)->SetPearlMode(
      static_cast<nc16::PearlPipelineMode>(pearl_mode <= 2U ? pearl_mode : 2U));
}

void nc16_pearl_set_draft_callback(void* handle, nc16_dflash_draft_cb_t cb,
                                   void* user_data) {
  if (!handle) return;
  auto* router = static_cast<nc16::HybridPearlRouter*>(handle);
  if (!cb) {
    router->SetDFlashCallback(nullptr);
    return;
  }
  router->SetDFlashCallback(
      [cb, user_data](const int32_t* ctx, uint32_t ctx_len,
                      uint32_t max_block) -> nc16::DFlashBlockOutput {
        nc16::DFlashBlockOutput out;
        for (uint32_t i = 0; i < nc16::kMaxDFlashBlockLen; ++i) {
          out.token_entropies[i] = -1.0f;
        }
        const uint32_t n = cb(user_data, ctx, ctx_len, max_block, out.tokens,
                              out.token_probs, out.token_entropies);
        out.count = std::min<uint32_t>(n, nc16::kMaxDFlashBlockLen);
        return out;
      });
}

double nc16_pearl_alpha_star_e2e(void* handle, uint32_t k_total) {
  if (!handle) return 1.0;
  return static_cast<nc16::HybridPearlRouter*>(handle)->AlphaStarE2E(k_total);
}

double nc16_pearl_m_cold_mib(void* handle, uint32_t k_total) {
  if (!handle) return 124.09;
  return static_cast<nc16::HybridPearlRouter*>(handle)->MColdMiB(k_total);
}

double nc16_pearl_step_time_ms(void* handle, uint32_t k_total) {
  if (!handle) return 40.52;
  return static_cast<nc16::HybridPearlRouter*>(handle)->StepTimeMs(k_total);
}

uint64_t nc16_pearl_add_corpus(void* handle, const int32_t* tokens,
                               uint32_t count) {
  if (!handle) return 0;
  return static_cast<nc16::HybridPearlRouter*>(handle)->AddCorpus(tokens, count);
}

void nc16_pearl_append_session(void* handle, const int32_t* tokens,
                               uint32_t count) {
  if (!handle) return;
  static_cast<nc16::HybridPearlRouter*>(handle)->AppendSessionTokens(tokens,
                                                                     count);
}

uint32_t nc16_pearl_select_adaptive_len(
    void* handle, const int32_t* tokens, const float* probs,
    const float* entropies, uint32_t count, int exposed_draft_cost,
    double* out_expected_alpha, double* out_step0_entropy,
    int* out_entropy_dropped, int* out_breakeven_dropped) {
  if (!handle || !probs || count == 0) return 0;
  nc16::DFlashBlockOutput raw;
  raw.count = std::min<uint32_t>(count, nc16::kMaxDFlashBlockLen);
  for (uint32_t i = 0; i < raw.count; ++i) {
    raw.tokens[i] = tokens ? tokens[i] : 0;
    raw.token_probs[i] = probs[i];
    raw.token_entropies[i] = entropies ? entropies[i] : -1.0f;
  }
  bool ent_d = false;
  bool be_d = false;
  const uint32_t d =
      static_cast<nc16::HybridPearlRouter*>(handle)
          ->SelectAdaptiveDFlashDraftLen(raw, exposed_draft_cost != 0,
                                         out_expected_alpha, out_step0_entropy,
                                         &ent_d, &be_d);
  if (out_entropy_dropped) *out_entropy_dropped = ent_d ? 1 : 0;
  if (out_breakeven_dropped) *out_breakeven_dropped = be_d ? 1 : 0;
  return d;
}

uint32_t nc16_pearl_propose(
    void* handle, const int32_t* context, uint32_t context_len,
    int32_t* out_tokens, float* out_probs, uint32_t* out_tier,
    uint32_t* out_suffix_match_len, double* out_confidence,
    double* out_step0_entropy, double* out_expected_alpha,
    double* out_alpha_star_e2e, double* out_exposed_draft_us,
    uint64_t* out_prefix_hash) {
  if (!handle) return 0;
  auto prop = static_cast<nc16::HybridPearlRouter*>(handle)->Propose(
      context, context_len);
  if (out_tokens && prop.draft_len > 0) {
    std::memcpy(out_tokens, prop.tokens, sizeof(int32_t) * prop.draft_len);
  }
  if (out_probs && prop.draft_len > 0) {
    std::memcpy(out_probs, prop.token_probs, sizeof(float) * prop.draft_len);
  }
  if (out_tier) *out_tier = static_cast<uint32_t>(prop.tier);
  if (out_suffix_match_len) *out_suffix_match_len = prop.suffix_match_len;
  if (out_confidence) *out_confidence = prop.confidence;
  if (out_step0_entropy) *out_step0_entropy = prop.step0_entropy;
  if (out_expected_alpha) *out_expected_alpha = prop.expected_alpha;
  if (out_alpha_star_e2e) *out_alpha_star_e2e = prop.alpha_star_e2e;
  if (out_exposed_draft_us) *out_exposed_draft_us = prop.exposed_draft_us;
  if (out_prefix_hash) *out_prefix_hash = prop.prefix_hash;
  return prop.draft_len;
}

uint64_t nc16_pearl_launch_post_verify(void* handle, const int32_t* draft_tokens,
                                       uint32_t draft_len, uint32_t tier,
                                       uint64_t prefix_hash) {
  if (!handle || draft_len == 0) return 0;
  nc16::HybridDraftProposal prop;
  prop.tier = static_cast<nc16::DraftTier>(tier <= 3U ? tier : 0U);
  prop.draft_len = std::min<uint32_t>(draft_len, nc16::kMaxSuffixDraftLen);
  prop.k_total = prop.draft_len + 1;
  prop.prefix_hash = prefix_hash;
  if (draft_tokens) {
    std::memcpy(prop.tokens, draft_tokens, sizeof(int32_t) * prop.draft_len);
  }
  return static_cast<nc16::HybridPearlRouter*>(handle)->LaunchPostVerifyAsync(
      prop);
}

uint32_t nc16_pearl_verify_greedy(
    void* handle, const int32_t* draft_tokens, const float* draft_probs,
    uint32_t draft_len, uint32_t tier, uint32_t suffix_match_len,
    uint64_t prefix_hash, const float* target_logits_flat, uint32_t vocab_size,
    uint64_t post_verify_job_id, void* gdp_handle, uint8_t* live_gdp_out,
    int auto_append, int32_t* out_emitted_tokens,
    uint32_t* out_accepted_draft_count, int* out_pearl_post_hit,
    int* out_gdp_rolled_back) {
  if (!handle) return 0;
  nc16::HybridDraftProposal prop;
  prop.tier = static_cast<nc16::DraftTier>(tier <= 3U ? tier : 0U);
  prop.draft_len = std::min<uint32_t>(draft_len, nc16::kMaxSuffixDraftLen);
  prop.k_total = prop.draft_len + 1;
  prop.suffix_match_len = suffix_match_len;
  prop.prefix_hash = prefix_hash;
  if (draft_tokens && prop.draft_len > 0) {
    std::memcpy(prop.tokens, draft_tokens, sizeof(int32_t) * prop.draft_len);
  }
  if (draft_probs && prop.draft_len > 0) {
    std::memcpy(prop.token_probs, draft_probs, sizeof(float) * prop.draft_len);
  }
  auto res = static_cast<nc16::HybridPearlRouter*>(handle)
                 ->VerifyGreedyWithPearl(
                     prop, target_logits_flat, vocab_size, post_verify_job_id,
                     static_cast<nc16::GdpStateRollbackBuffer*>(gdp_handle),
                     live_gdp_out, auto_append != 0);
  if (out_emitted_tokens && res.emitted_count > 0) {
    std::memcpy(out_emitted_tokens, res.emitted_tokens,
                sizeof(int32_t) * res.emitted_count);
  }
  if (out_accepted_draft_count) {
    *out_accepted_draft_count = res.accepted_draft_count;
  }
  if (out_pearl_post_hit) *out_pearl_post_hit = res.pearl_post_verify_hit ? 1 : 0;
  if (out_gdp_rolled_back) *out_gdp_rolled_back = res.gdp_rolled_back ? 1 : 0;
  return res.emitted_count;
}

uint32_t nc16_pearl_verify_stochastic(
    void* handle, const int32_t* draft_tokens, const float* draft_probs,
    const float* draft_dist_flat, uint32_t draft_len, uint32_t tier,
    uint32_t suffix_match_len, uint64_t prefix_hash,
    const float* target_probs_flat, uint32_t vocab_size, void* rng_handle,
    uint64_t post_verify_job_id, void* gdp_handle, uint8_t* live_gdp_out,
    int auto_append, int32_t* out_emitted_tokens,
    uint32_t* out_accepted_draft_count, int* out_pearl_post_hit,
    int* out_gdp_rolled_back) {
  if (!handle || !rng_handle) return 0;
  nc16::HybridDraftProposal prop;
  prop.tier = static_cast<nc16::DraftTier>(tier <= 3U ? tier : 0U);
  prop.draft_len = std::min<uint32_t>(draft_len, nc16::kMaxSuffixDraftLen);
  prop.k_total = prop.draft_len + 1;
  prop.suffix_match_len = suffix_match_len;
  prop.prefix_hash = prefix_hash;
  if (draft_tokens && prop.draft_len > 0) {
    std::memcpy(prop.tokens, draft_tokens, sizeof(int32_t) * prop.draft_len);
  }
  if (draft_probs && prop.draft_len > 0) {
    std::memcpy(prop.token_probs, draft_probs, sizeof(float) * prop.draft_len);
  }
  if (draft_dist_flat && prop.draft_len > 0 && vocab_size > 0) {
    prop.vocab_size = vocab_size;
    prop.full_dists.assign(
        draft_dist_flat,
        draft_dist_flat + static_cast<size_t>(prop.draft_len) * vocab_size);
  }
  auto res = static_cast<nc16::HybridPearlRouter*>(handle)
                 ->VerifyStochasticWithPearl(
                     prop, target_probs_flat, vocab_size,
                     static_cast<nc16::ExactRng*>(rng_handle),
                     post_verify_job_id,
                     static_cast<nc16::GdpStateRollbackBuffer*>(gdp_handle),
                     live_gdp_out, auto_append != 0);
  if (out_emitted_tokens && res.emitted_count > 0) {
    std::memcpy(out_emitted_tokens, res.emitted_tokens,
                sizeof(int32_t) * res.emitted_count);
  }
  if (out_accepted_draft_count) {
    *out_accepted_draft_count = res.accepted_draft_count;
  }
  if (out_pearl_post_hit) *out_pearl_post_hit = res.pearl_post_verify_hit ? 1 : 0;
  if (out_gdp_rolled_back) *out_gdp_rolled_back = res.gdp_rolled_back ? 1 : 0;
  return res.emitted_count;
}

uint32_t nc16_pearl_mid_layer_truncate(void* handle, uint32_t tier,
                                       uint32_t suffix_match_len,
                                       uint32_t k_cur,
                                       const uint32_t* marginal_cold_misses) {
  if (!handle) return k_cur;
  nc16::HybridDraftProposal prop;
  prop.tier = static_cast<nc16::DraftTier>(tier <= 3U ? tier : 0U);
  prop.suffix_match_len = suffix_match_len;
  return static_cast<nc16::HybridPearlRouter*>(handle)->MidLayerTruncate(
      prop, k_cur, marginal_cold_misses);
}

void nc16_pearl_stats(void* handle, uint64_t out_u64[22],
                      double* out_rolling_utility) {
  if (!handle) return;
  const auto& s = static_cast<nc16::HybridPearlRouter*>(handle)->Stats();
  if (out_u64) {
    out_u64[0] = s.total_steps;
    out_u64[1] = s.suffix_steps;
    out_u64[2] = s.dflash_steps;
    out_u64[3] = s.pearl_pre_drafted_steps;
    out_u64[4] = s.k1_fallback_steps;
    out_u64[5] = s.entropy_drops;
    out_u64[6] = s.breakeven_drops;
    out_u64[7] = s.cascade_cooldown_drops;
    out_u64[8] = s.total_drafted_tokens;
    out_u64[9] = s.total_accepted_draft_tokens;
    out_u64[10] = s.total_emitted_tokens;
    out_u64[11] = s.pre_verify_accepts;
    out_u64[12] = s.pre_verify_rejects;
    out_u64[13] = s.post_verify_launches;
    out_u64[14] = s.post_verify_hits;
    out_u64[15] = s.post_verify_bonus_misses;
    out_u64[16] = s.post_verify_discards;
    out_u64[17] = s.mid_layer_truncations;
    out_u64[18] = s.gdp_rollbacks;
    out_u64[19] = s.async_jobs_completed;
    out_u64[20] = s.orchestrator_memory_bytes;
    out_u64[21] = static_cast<nc16::HybridPearlRouter*>(handle)->Trie().Stats().trie_nodes;
  }
  if (out_rolling_utility) *out_rolling_utility = s.rolling_dflash_utility;
}

void* nc16_gdp_rollback_create(uint64_t state_bytes, uint32_t max_spec_steps) {
  return new nc16::GdpStateRollbackBuffer(static_cast<size_t>(state_bytes),
                                          max_spec_steps);
}

void nc16_gdp_rollback_destroy(void* gdp) {
  delete static_cast<nc16::GdpStateRollbackBuffer*>(gdp);
}

void nc16_gdp_rollback_set_committed(void* gdp, const uint8_t* state_ptr,
                                     uint64_t len, uint64_t token_pos) {
  if (!gdp) return;
  static_cast<nc16::GdpStateRollbackBuffer*>(gdp)->SetCommittedState(
      state_ptr, static_cast<size_t>(len), token_pos);
}

void nc16_gdp_rollback_begin_step(void* gdp, const uint64_t rng_state[4]) {
  if (!gdp) return;
  nc16::RngState st;
  if (rng_state) {
    for (int i = 0; i < 4; ++i) st.s[i] = rng_state[i];
  }
  static_cast<nc16::GdpStateRollbackBuffer*>(gdp)->BeginVerifyStep(st);
}

void nc16_gdp_rollback_record_step(void* gdp, uint32_t step_idx,
                                   const uint8_t* state_ptr, uint64_t len) {
  if (!gdp) return;
  static_cast<nc16::GdpStateRollbackBuffer*>(gdp)->RecordStepState(
      step_idx, state_ptr, static_cast<size_t>(len));
}

int nc16_gdp_rollback_commit(void* gdp, uint32_t accepted_draft_count,
                             uint32_t drafted_len, uint8_t* out_live_state) {
  if (!gdp) return 0;
  return static_cast<nc16::GdpStateRollbackBuffer*>(gdp)->CommitAndRollback(
             accepted_draft_count, drafted_len, out_live_state)
             ? 1
             : 0;
}

void nc16_gdp_rollback_get_committed(void* gdp, uint8_t* out_buf, uint64_t len) {
  if (!gdp || !out_buf) return;
  auto* buf = static_cast<nc16::GdpStateRollbackBuffer*>(gdp);
  const size_t n = std::min<size_t>(static_cast<size_t>(len), buf->StateBytes());
  if (n > 0 && buf->CommittedState()) {
    std::memcpy(out_buf, buf->CommittedState(), n);
  }
}

uint64_t nc16_gdp_rollback_count(void* gdp) {
  if (!gdp) return 0;
  return static_cast<nc16::GdpStateRollbackBuffer*>(gdp)->RollbackCount();
}

void nc16_delta_product_step_exact(uint32_t heads, uint32_t kdim, uint32_t vdim,
                                   uint32_t hh, float* state_io, const float* q,
                                   const float* k, const float* v,
                                   const float* beta, const float* alpha,
                                   float* out_y) {
  nc16::DeltaProductStepExact(heads, kdim, vdim, hh, state_io, q, k, v, beta,
                              alpha, out_y);
}

}  // extern "C"
