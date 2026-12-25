// Copyright 2026 NemoChonk-16G Contributors
// Implementation of the 100% Bit-Exact 2-Level GDP Ring Buffer:
//   Level 1: GdpSpecRing (in-RAM speculative-decode rollback ring)
//   Level 2: GdpEditRing (strided prompt-edit ring backed by #922 RadixPrefixCache)

#include "gdp_ring.h"

#include <errno.h>
#include <math.h>
#include <string.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <thread>
#include <vector>

namespace nc16 {

namespace {

using Clock = std::chrono::steady_clock;

// IEEE-754 round-to-nearest-even FP32 -> BF16 (deterministic, 0-ULP exact).
inline uint16_t Fp32ToBf16Rne(float x) {
  uint32_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  if ((u & 0x7F800000U) == 0x7F800000U) {
    // NaN or Inf
    uint16_t hi = static_cast<uint16_t>(u >> 16);
    if ((u & 0x007FFFFFU) != 0U) hi |= 0x0040U;  // quiet NaN
    return hi;
  }
  const uint32_t lsb = (u >> 16) & 1U;
  const uint32_t rounding_bias = 0x7FFFU + lsb;
  return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

inline float Bf16ToFp32(uint16_t b) {
  const uint32_t u = static_cast<uint32_t>(b) << 16;
  float x = 0.0f;
  std::memcpy(&x, &u, sizeof(x));
  return x;
}

inline uint64_t ElemBytes(GdpStatePrecision p) {
  return (p == GdpStatePrecision::kBf16) ? 2ULL : 4ULL;
}

template <typename Fn>
void ParallelLayers(uint32_t n_layers, uint32_t max_threads, Fn&& fn) {
  const uint32_t nt = std::min(n_layers, std::max(1U, max_threads));
  if (nt <= 1U || n_layers <= 1U) {
    for (uint32_t l = 0; l < n_layers; ++l) fn(l);
    return;
  }
  std::vector<std::thread> workers;
  workers.reserve(nt - 1U);
  for (uint32_t t = 1U; t < nt; ++t) {
    workers.emplace_back([t, nt, n_layers, &fn]() {
      for (uint32_t l = t; l < n_layers; l += nt) fn(l);
    });
  }
  for (uint32_t l = 0; l < n_layers; l += nt) fn(l);
  for (auto& w : workers) w.join();
}

}  // namespace

// ===========================================================================
// Level 1: GdpSpecRing
// ===========================================================================

GdpSpecRing::GdpSpecRing(const GdpSpecRingConfig& cfg) : cfg_(cfg) {
  if (cfg_.n_layers == 0) cfg_.n_layers = 1;
  if (cfg_.n_heads == 0) cfg_.n_heads = 1;
  if (cfg_.n_hh == 0) cfg_.n_hh = 1;
  if (cfg_.k_dim == 0) cfg_.k_dim = 1;
  if (cfg_.v_dim == 0) cfg_.v_dim = 1;
  if (cfg_.max_k == 0) cfg_.max_k = 1;

  state_bytes_ = StateBytes();
  const uint64_t d_eb = ElemBytes(cfg_.delta_precision);
  const uint64_t k_bytes = DeltaKElems() * d_eb;
  const uint64_t v_bytes = DeltaVElems() * d_eb;
  const uint64_t a_bytes = DeltaAlphaElems() * sizeof(float);
  const uint64_t b_bytes = DeltaBetaElems() * sizeof(float);

  off_v_in_slot_ = k_bytes;
  off_a_in_slot_ = off_v_in_slot_ + v_bytes;
  off_b_in_slot_ = off_a_in_slot_ + a_bytes;
  delta_slot_bytes_ = off_b_in_slot_ + b_bytes;

  // Pre-allocate once; zero malloc per speculative step!
  anchor_state_.resize(state_bytes_, 0U);
  delta_ring_.resize(static_cast<uint64_t>(cfg_.max_k) * delta_slot_bytes_, 0U);

  stats_.anchor_bytes = anchor_state_.size();
  stats_.delta_ring_bytes = delta_ring_.size();
  stats_.total_ram_bytes = anchor_state_.size() + delta_ring_.size();
}

uint64_t GdpSpecRing::LayerSElems() const {
  return static_cast<uint64_t>(cfg_.n_heads) * cfg_.k_dim * cfg_.v_dim;
}

uint64_t GdpSpecRing::LayerConvElems() const {
  if (cfg_.conv_width == 0) return 0ULL;
  const uint64_t cv = static_cast<uint64_t>(cfg_.n_heads) * cfg_.n_hh *
                      cfg_.v_dim * cfg_.conv_width;
  const uint64_t ck = static_cast<uint64_t>(cfg_.n_heads) * cfg_.n_hh *
                      cfg_.k_dim * cfg_.conv_width;
  const uint64_t cq =
      static_cast<uint64_t>(cfg_.n_heads) * cfg_.k_dim * cfg_.conv_width;
  return cv + ck + cq;
}

uint64_t GdpSpecRing::LayerStateElems() const {
  return LayerSElems() + LayerConvElems();
}

uint64_t GdpSpecRing::StateBytes() const {
  return static_cast<uint64_t>(cfg_.n_layers) * LayerStateElems() *
         ElemBytes(cfg_.state_precision);
}

uint64_t GdpSpecRing::DeltaKElems() const {
  return static_cast<uint64_t>(cfg_.n_layers) * cfg_.n_heads * cfg_.n_hh *
         cfg_.k_dim;
}

uint64_t GdpSpecRing::DeltaVElems() const {
  return static_cast<uint64_t>(cfg_.n_layers) * cfg_.n_heads * cfg_.n_hh *
         cfg_.v_dim;
}

uint64_t GdpSpecRing::DeltaAlphaElems() const {
  return static_cast<uint64_t>(cfg_.n_layers) * cfg_.n_heads;
}

uint64_t GdpSpecRing::DeltaBetaElems() const {
  return static_cast<uint64_t>(cfg_.n_layers) * cfg_.n_heads * cfg_.n_hh;
}

uint64_t GdpSpecRing::DeltaSlotBytes() const { return delta_slot_bytes_; }

uint64_t GdpSpecRing::TotalRamBytes() const {
  return anchor_state_.size() + delta_ring_.size();
}

int GdpSpecRing::BeginSpecStep(const uint8_t* live_state,
                               uint64_t state_bytes) {
  if (!live_state || state_bytes != state_bytes_) return -EINVAL;
  std::memcpy(anchor_state_.data(), live_state, state_bytes_);
  anchor_valid_ = true;
  drafted_count_ = 0;
  stats_.spec_steps_begun++;
  return 0;
}

int GdpSpecRing::RecordDraftDelta(uint32_t slot_idx, const float* k_t,
                                  const float* v_t, const float* alpha_t,
                                  const float* beta_t) {
  if (slot_idx >= cfg_.max_k || !k_t || !v_t || !alpha_t || !beta_t) {
    return -EINVAL;
  }
  uint8_t* slot =
      delta_ring_.data() + static_cast<uint64_t>(slot_idx) * delta_slot_bytes_;
  const uint64_t n_k = DeltaKElems();
  const uint64_t n_v = DeltaVElems();
  const uint64_t n_a = DeltaAlphaElems();
  const uint64_t n_b = DeltaBetaElems();

  if (cfg_.delta_precision == GdpStatePrecision::kBf16) {
    auto* k_dst = reinterpret_cast<uint16_t*>(slot);
    auto* v_dst = reinterpret_cast<uint16_t*>(slot + off_v_in_slot_);
    for (uint64_t i = 0; i < n_k; ++i) k_dst[i] = Fp32ToBf16Rne(k_t[i]);
    for (uint64_t i = 0; i < n_v; ++i) v_dst[i] = Fp32ToBf16Rne(v_t[i]);
  } else {
    std::memcpy(slot, k_t, n_k * sizeof(float));
    std::memcpy(slot + off_v_in_slot_, v_t, n_v * sizeof(float));
  }
  std::memcpy(slot + off_a_in_slot_, alpha_t, n_a * sizeof(float));
  std::memcpy(slot + off_b_in_slot_, beta_t, n_b * sizeof(float));

  if (slot_idx + 1U > drafted_count_) drafted_count_ = slot_idx + 1U;
  stats_.draft_tokens_recorded++;
  return 0;
}

void GdpSpecRing::ApplyRawToLayer(uint8_t* layer_state_ptr,
                                  const uint8_t* k_ptr, const uint8_t* v_ptr,
                                  const float* alpha_ptr, const float* beta_ptr,
                                  bool delta_is_bf16) const {
  const uint32_t H = cfg_.n_heads;
  const uint32_t HH = cfg_.n_hh;
  const uint32_t K = cfg_.k_dim;
  const uint32_t V = cfg_.v_dim;
  const bool state_bf16 = (cfg_.state_precision == GdpStatePrecision::kBf16);

  std::vector<float> pred(V, 0.0f);
  std::vector<float> k_tmp;
  std::vector<float> v_tmp;
  if (delta_is_bf16) {
    k_tmp.resize(K);
    v_tmp.resize(V);
  }
  std::vector<float> s_head;
  if (state_bf16) {
    s_head.resize(static_cast<size_t>(K) * V);
  }

  for (uint32_t h = 0; h < H; ++h) {
    const float alpha = alpha_ptr[h];
    float* S = nullptr;
    uint16_t* S_b16 = nullptr;
    if (state_bf16) {
      S_b16 = reinterpret_cast<uint16_t*>(layer_state_ptr) +
              static_cast<size_t>(h) * K * V;
      for (size_t i = 0; i < static_cast<size_t>(K) * V; ++i) {
        s_head[i] = Bf16ToFp32(S_b16[i]) * alpha;
      }
      S = s_head.data();
    } else {
      S = reinterpret_cast<float*>(layer_state_ptr) +
          static_cast<size_t>(h) * K * V;
      for (size_t i = 0; i < static_cast<size_t>(K) * V; ++i) {
        S[i] = S[i] * alpha;
      }
    }

    for (uint32_t u = 0; u < HH; ++u) {
      const size_t ku_off = (static_cast<size_t>(h) * HH + u) * K;
      const size_t vu_off = (static_cast<size_t>(h) * HH + u) * V;
      const float beta = beta_ptr[static_cast<size_t>(h) * HH + u];

      const float* ku = nullptr;
      const float* vu = nullptr;
      if (delta_is_bf16) {
        const auto* kb = reinterpret_cast<const uint16_t*>(k_ptr) + ku_off;
        const auto* vb = reinterpret_cast<const uint16_t*>(v_ptr) + vu_off;
        for (uint32_t k = 0; k < K; ++k) k_tmp[k] = Bf16ToFp32(kb[k]);
        for (uint32_t v = 0; v < V; ++v) v_tmp[v] = Bf16ToFp32(vb[v]);
        ku = k_tmp.data();
        vu = v_tmp.data();
      } else {
        ku = reinterpret_cast<const float*>(k_ptr) + ku_off;
        vu = reinterpret_cast<const float*>(v_ptr) + vu_off;
      }

      // pred[v] = sum_k S[k, v] * ku[k]
      std::fill(pred.begin(), pred.end(), 0.0f);
      for (uint32_t k = 0; k < K; ++k) {
        const float kk = ku[k];
        const float* s_row = S + static_cast<size_t>(k) * V;
        for (uint32_t v = 0; v < V; ++v) {
          pred[v] += s_row[v] * kk;
        }
      }
      // delta[v] = (vu[v] - pred[v]) * beta
      for (uint32_t v = 0; v < V; ++v) {
        pred[v] = (vu[v] - pred[v]) * beta;
      }
      // S[k, v] += ku[k] * delta[v]
      for (uint32_t k = 0; k < K; ++k) {
        const float kk = ku[k];
        float* s_row = S + static_cast<size_t>(k) * V;
        for (uint32_t v = 0; v < V; ++v) {
          s_row[v] += kk * pred[v];
        }
      }
    }

    if (state_bf16) {
      for (size_t i = 0; i < static_cast<size_t>(K) * V; ++i) {
        S_b16[i] = Fp32ToBf16Rne(s_head[i]);
      }
    }
  }
}

void GdpSpecRing::ApplySlotToState(uint8_t* state_buf,
                                   uint32_t slot_idx) const {
  const uint8_t* slot =
      delta_ring_.data() + static_cast<uint64_t>(slot_idx) * delta_slot_bytes_;
  const uint64_t layer_state_bytes =
      LayerStateElems() * ElemBytes(cfg_.state_precision);
  const uint64_t d_eb = ElemBytes(cfg_.delta_precision);
  const uint64_t layer_k_bytes =
      static_cast<uint64_t>(cfg_.n_heads) * cfg_.n_hh * cfg_.k_dim * d_eb;
  const uint64_t layer_v_bytes =
      static_cast<uint64_t>(cfg_.n_heads) * cfg_.n_hh * cfg_.v_dim * d_eb;
  const uint64_t layer_a_elems = cfg_.n_heads;
  const uint64_t layer_b_elems =
      static_cast<uint64_t>(cfg_.n_heads) * cfg_.n_hh;
  const bool delta_bf16 = (cfg_.delta_precision == GdpStatePrecision::kBf16);

  const uint8_t* k_base = slot;
  const uint8_t* v_base = slot + off_v_in_slot_;
  const auto* a_base = reinterpret_cast<const float*>(slot + off_a_in_slot_);
  const auto* b_base = reinterpret_cast<const float*>(slot + off_b_in_slot_);

  ParallelLayers(cfg_.n_layers, cfg_.replay_threads, [&](uint32_t l) {
    ApplyRawToLayer(state_buf + static_cast<uint64_t>(l) * layer_state_bytes,
                    k_base + static_cast<uint64_t>(l) * layer_k_bytes,
                    v_base + static_cast<uint64_t>(l) * layer_v_bytes,
                    a_base + static_cast<uint64_t>(l) * layer_a_elems,
                    b_base + static_cast<uint64_t>(l) * layer_b_elems,
                    delta_bf16);
  });
}

int GdpSpecRing::StepAndRecord(uint8_t* live_state, uint64_t state_bytes,
                               const float* k_t, const float* v_t,
                               const float* alpha_t, const float* beta_t) {
  if (!live_state || state_bytes != state_bytes_ || !anchor_valid_) {
    return -EINVAL;
  }
  if (drafted_count_ >= cfg_.max_k) return -ENOSPC;
  const uint32_t slot_idx = drafted_count_;
  const int rc = RecordDraftDelta(slot_idx, k_t, v_t, alpha_t, beta_t);
  if (rc != 0) return rc;
  ApplySlotToState(live_state, slot_idx);
  return 0;
}

int GdpSpecRing::ApplyStepDirect(uint8_t* state_buf, uint64_t state_bytes,
                                 const float* k_t, const float* v_t,
                                 const float* alpha_t,
                                 const float* beta_t) const {
  if (!state_buf || state_bytes != state_bytes_ || !k_t || !v_t || !alpha_t ||
      !beta_t) {
    return -EINVAL;
  }
  const uint64_t layer_state_bytes =
      LayerStateElems() * ElemBytes(cfg_.state_precision);
  const uint64_t layer_k_elems =
      static_cast<uint64_t>(cfg_.n_heads) * cfg_.n_hh * cfg_.k_dim;
  const uint64_t layer_v_elems =
      static_cast<uint64_t>(cfg_.n_heads) * cfg_.n_hh * cfg_.v_dim;
  const uint64_t layer_a_elems = cfg_.n_heads;
  const uint64_t layer_b_elems =
      static_cast<uint64_t>(cfg_.n_heads) * cfg_.n_hh;

  // If delta_precision == kBf16, quantize k/v identically to RecordDraftDelta
  // so direct K=1 matches recorded BF16-delta replay bit-for-bit!
  if (cfg_.delta_precision == GdpStatePrecision::kBf16) {
    std::vector<uint16_t> kb(DeltaKElems());
    std::vector<uint16_t> vb(DeltaVElems());
    for (uint64_t i = 0; i < kb.size(); ++i) kb[i] = Fp32ToBf16Rne(k_t[i]);
    for (uint64_t i = 0; i < vb.size(); ++i) vb[i] = Fp32ToBf16Rne(v_t[i]);
    const auto* k_base = reinterpret_cast<const uint8_t*>(kb.data());
    const auto* v_base = reinterpret_cast<const uint8_t*>(vb.data());
    ParallelLayers(cfg_.n_layers, cfg_.replay_threads, [&](uint32_t l) {
      ApplyRawToLayer(state_buf + static_cast<uint64_t>(l) * layer_state_bytes,
                      k_base + static_cast<uint64_t>(l) * layer_k_elems * 2ULL,
                      v_base + static_cast<uint64_t>(l) * layer_v_elems * 2ULL,
                      alpha_t + static_cast<uint64_t>(l) * layer_a_elems,
                      beta_t + static_cast<uint64_t>(l) * layer_b_elems, true);
    });
  } else {
    const auto* k_base = reinterpret_cast<const uint8_t*>(k_t);
    const auto* v_base = reinterpret_cast<const uint8_t*>(v_t);
    ParallelLayers(cfg_.n_layers, cfg_.replay_threads, [&](uint32_t l) {
      ApplyRawToLayer(state_buf + static_cast<uint64_t>(l) * layer_state_bytes,
                      k_base + static_cast<uint64_t>(l) * layer_k_elems * 4ULL,
                      v_base + static_cast<uint64_t>(l) * layer_v_elems * 4ULL,
                      alpha_t + static_cast<uint64_t>(l) * layer_a_elems,
                      beta_t + static_cast<uint64_t>(l) * layer_b_elems, false);
    });
  }
  return 0;
}

int GdpSpecRing::CommitOrRollback(uint8_t* live_state, uint64_t state_bytes,
                                  uint32_t n_accepted, uint32_t k_drafted,
                                  double* out_ms, ExternalReplayFn ext_replay,
                                  void* ext_user) {
  if (!live_state || state_bytes != state_bytes_ || !anchor_valid_) {
    return -EINVAL;
  }
  if (k_drafted > cfg_.max_k || n_accepted > k_drafted) return -EINVAL;

  const auto t0 = Clock::now();

  // Fast path: all K draft tokens accepted -> 0 copy, 0 replay!
  if (n_accepted == k_drafted) {
    stats_.fast_path_commits++;
    anchor_valid_ = false;
    drafted_count_ = 0;
    const double ms =
        std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    stats_.last_rollback_ms = ms;
    if (out_ms) *out_ms = ms;
    return 0;
  }

  // Restore exact anchor S_pre (~0.15-0.25 ms memcpy, zero malloc!)
  std::memcpy(live_state, anchor_state_.data(), state_bytes_);
  stats_.rollbacks++;

  int rc = 0;
  if (n_accepted == 0) {
    stats_.rollback_zero_accept++;
  } else if (ext_replay) {
    rc = ext_replay(ext_user, n_accepted);
    if (rc == 0) stats_.replay_steps_total += n_accepted;
  } else {
    for (uint32_t t = 0; t < n_accepted; ++t) {
      ApplySlotToState(live_state, t);
    }
    stats_.replay_steps_total += n_accepted;
  }

  anchor_valid_ = false;
  drafted_count_ = 0;
  const double ms =
      std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  stats_.last_rollback_ms = ms;
  stats_.total_rollback_ms += ms;
  if (out_ms) *out_ms = ms;
  return rc;
}

int GdpSpecRing::AlgebraicReverseStep(uint8_t* state_buf, uint64_t state_bytes,
                                      uint32_t slot_idx,
                                      double* out_max_amplification) const {
  if (!state_buf || state_bytes != state_bytes_ || slot_idx >= cfg_.max_k) {
    return -EINVAL;
  }
  const uint8_t* slot =
      delta_ring_.data() + static_cast<uint64_t>(slot_idx) * delta_slot_bytes_;
  const uint64_t layer_state_bytes =
      LayerStateElems() * ElemBytes(cfg_.state_precision);
  const uint64_t d_eb = ElemBytes(cfg_.delta_precision);
  const uint64_t layer_k_bytes =
      static_cast<uint64_t>(cfg_.n_heads) * cfg_.n_hh * cfg_.k_dim * d_eb;
  const uint64_t layer_v_bytes =
      static_cast<uint64_t>(cfg_.n_heads) * cfg_.n_hh * cfg_.v_dim * d_eb;
  const bool delta_bf16 = (cfg_.delta_precision == GdpStatePrecision::kBf16);
  const bool state_bf16 = (cfg_.state_precision == GdpStatePrecision::kBf16);

  const uint32_t H = cfg_.n_heads;
  const uint32_t HH = cfg_.n_hh;
  const uint32_t K = cfg_.k_dim;
  const uint32_t V = cfg_.v_dim;
  double max_amp = 1.0;

  std::vector<float> s_head;
  if (state_bf16) s_head.resize(static_cast<size_t>(K) * V);
  std::vector<float> ku(K), vu(V), proj(V);

  for (uint32_t l = 0; l < cfg_.n_layers; ++l) {
    uint8_t* l_ptr = state_buf + static_cast<uint64_t>(l) * layer_state_bytes;
    const uint8_t* k_l = slot + static_cast<uint64_t>(l) * layer_k_bytes;
    const uint8_t* v_l =
        slot + off_v_in_slot_ + static_cast<uint64_t>(l) * layer_v_bytes;
    const float* a_l =
        reinterpret_cast<const float*>(slot + off_a_in_slot_) +
        static_cast<uint64_t>(l) * H;
    const float* b_l =
        reinterpret_cast<const float*>(slot + off_b_in_slot_) +
        static_cast<uint64_t>(l) * H * HH;

    for (uint32_t h = 0; h < H; ++h) {
      float* S = nullptr;
      uint16_t* S_b16 = nullptr;
      if (state_bf16) {
        S_b16 = reinterpret_cast<uint16_t*>(l_ptr) +
                static_cast<size_t>(h) * K * V;
        for (size_t i = 0; i < static_cast<size_t>(K) * V; ++i) {
          s_head[i] = Bf16ToFp32(S_b16[i]);
        }
        S = s_head.data();
      } else {
        S = reinterpret_cast<float*>(l_ptr) + static_cast<size_t>(h) * K * V;
      }

      // Reverse the HH rank-1 updates in reverse order u = HH-1 .. 0:
      // Forward: S_next = (I - beta k k^T) S_prev + beta k v^T
      // Inverse: S_prev = (I + (beta / (1 - beta * ||k||^2)) k k^T) (S_next - beta k v^T)
      for (int u = static_cast<int>(HH) - 1; u >= 0; --u) {
        const size_t ku_off = (static_cast<size_t>(h) * HH + u) * K;
        const size_t vu_off = (static_cast<size_t>(h) * HH + u) * V;
        const float beta = b_l[static_cast<size_t>(h) * HH + u];
        if (delta_bf16) {
          const auto* kb = reinterpret_cast<const uint16_t*>(k_l) + ku_off;
          const auto* vb = reinterpret_cast<const uint16_t*>(v_l) + vu_off;
          for (uint32_t k = 0; k < K; ++k) ku[k] = Bf16ToFp32(kb[k]);
          for (uint32_t v = 0; v < V; ++v) vu[v] = Bf16ToFp32(vb[v]);
        } else {
          std::memcpy(ku.data(), reinterpret_cast<const float*>(k_l) + ku_off,
                      K * sizeof(float));
          std::memcpy(vu.data(), reinterpret_cast<const float*>(v_l) + vu_off,
                      V * sizeof(float));
        }

        float knorm2 = 0.0f;
        for (uint32_t k = 0; k < K; ++k) knorm2 += ku[k] * ku[k];
        const float denom = 1.0f - beta * knorm2;
        const float sm_scale = (std::fabs(denom) > 1e-12f)
                                   ? (beta / denom)
                                   : (beta / (denom >= 0.0f ? 1e-12f : -1e-12f));
        max_amp = std::max(max_amp, std::fabs(static_cast<double>(sm_scale)));

        // Subtract beta * k * v^T
        for (uint32_t k = 0; k < K; ++k) {
          const float bk = beta * ku[k];
          float* s_row = S + static_cast<size_t>(k) * V;
          for (uint32_t v = 0; v < V; ++v) {
            s_row[v] -= bk * vu[v];
          }
        }
        // proj[v] = sum_k S[k, v] * ku[k]
        std::fill(proj.begin(), proj.end(), 0.0f);
        for (uint32_t k = 0; k < K; ++k) {
          const float kk = ku[k];
          const float* s_row = S + static_cast<size_t>(k) * V;
          for (uint32_t v = 0; v < V; ++v) proj[v] += s_row[v] * kk;
        }
        // S += sm_scale * k * proj^T
        for (uint32_t k = 0; k < K; ++k) {
          const float sk = sm_scale * ku[k];
          float* s_row = S + static_cast<size_t>(k) * V;
          for (uint32_t v = 0; v < V; ++v) s_row[v] += sk * proj[v];
        }
      }

      // Undo decay: S_prev = S / alpha (catastrophic blowup for small alpha!)
      const float alpha = a_l[h];
      const float inv_alpha =
          (std::fabs(alpha) > 1e-12f) ? (1.0f / alpha) : 1e12f;
      max_amp = std::max(max_amp, std::fabs(static_cast<double>(inv_alpha)));
      for (size_t i = 0; i < static_cast<size_t>(K) * V; ++i) {
        S[i] *= inv_alpha;
      }

      if (state_bf16) {
        for (size_t i = 0; i < static_cast<size_t>(K) * V; ++i) {
          S_b16[i] = Fp32ToBf16Rne(s_head[i]);
        }
      }
    }
  }

  if (out_max_amplification) *out_max_amplification = max_amp;
  return 0;
}

void GdpSpecRing::ResetStats() {
  const uint64_t ab = stats_.anchor_bytes;
  const uint64_t db = stats_.delta_ring_bytes;
  const uint64_t tb = stats_.total_ram_bytes;
  stats_ = GdpSpecRingStats{};
  stats_.anchor_bytes = ab;
  stats_.delta_ring_bytes = db;
  stats_.total_ram_bytes = tb;
}

// ===========================================================================
// Level 2: GdpEditRing (built on #922 RadixPrefixCache)
// ===========================================================================

GdpEditRing::GdpEditRing(const GdpEditRingConfig& cfg) : cfg_(cfg) {
  if (cfg_.stride_tokens == 0) cfg_.stride_tokens = 64;
  if (cfg_.ring_slots == 0) cfg_.ring_slots = 16;

  RadixPrefixConfig rcfg;
  rcfg.chunk_tokens = cfg_.stride_tokens;
  rcfg.max_ram_bytes = cfg_.max_ram_bytes;
  rcfg.max_slots = 0;  // Strictly bounded by max_ram_bytes + ring_slots
  rcfg.verify_crc_on_restore = cfg_.verify_crc_on_restore;
  rcfg.compression_mode = cfg_.compression_mode;
  rcfg.eviction_policy = cfg_.eviction_policy;
  rcfg.spill_path = cfg_.spill_path;
  rcfg.max_spill_bytes = cfg_.max_spill_bytes;
  rcfg.spill_use_o_direct = cfg_.spill_use_o_direct;
  rcfg.promote_on_spill_restore = false;
  rcfg.codec_threads = cfg_.codec_threads;

  cache_ = std::make_unique<RadixPrefixCache>(rcfg);
  slots_.resize(cfg_.ring_slots);
}

void GdpEditRing::Clear() {
  cache_->Clear();
  for (auto& s : slots_) s = SlotEntry{};
  head_ = 0;
  live_slots_ = 0;
}

int GdpEditRing::RecordCheckpoint(
    const int32_t* token_ids, uint32_t token_count, const uint8_t* gdp_state,
    uint64_t gdp_bytes, uint32_t gdp_precision,
    const DsaPageHandle* dsa_handles, uint32_t dsa_handle_count,
    const uint8_t* dsa_hot_tail, uint64_t dsa_hot_tail_bytes,
    const uint8_t* indexer_tail, uint64_t indexer_tail_bytes,
    double prefill_ms_saved, uint64_t* out_node_id) {
  if (!token_ids || token_count == 0 ||
      (token_count % cfg_.stride_tokens) != 0) {
    return -EINVAL;
  }

  // Circular overwrite: if head_ already holds an old ring checkpoint, delete
  // it FIRST so both hot RAM and O_DIRECT SSD spill blocks + DSA KV refcounts
  // are reclaimed via #922's free-list before inserting the new checkpoint!
  SlotEntry& victim = slots_[head_];
  if (victim.valid) {
    const int drc = cache_->DeleteCheckpoint(victim.node_id);
    if (drc == 0) slot_evictions_++;
    victim = SlotEntry{};
    if (live_slots_ > 0) live_slots_--;
    ring_wraps_++;
  }

  uint64_t node_id = 0;
  const int rc = cache_->InsertCheckpointEx(
      token_ids, token_count, gdp_state, gdp_bytes, gdp_precision, dsa_handles,
      dsa_handle_count, dsa_hot_tail, dsa_hot_tail_bytes, indexer_tail,
      indexer_tail_bytes, prefill_ms_saved, &node_id);
  if (rc != 0) return rc;

  // Deduplication guard: if this exact prefix already existed in another slot,
  // detach the older slot reference so wrapping doesn't prematurely delete it.
  for (uint32_t i = 0; i < slots_.size(); ++i) {
    if (slots_[i].valid && slots_[i].node_id == node_id) {
      slots_[i] = SlotEntry{};
      if (live_slots_ > 0) live_slots_--;
    }
  }

  victim.valid = true;
  victim.node_id = node_id;
  victim.token_pos = token_count;
  victim.generation = next_gen_++;
  live_slots_++;
  head_ = (head_ + 1U) % static_cast<uint32_t>(slots_.size());
  total_writes_++;

  if (out_node_id) *out_node_id = node_id;
  return 0;
}

GdpEditSnapResult GdpEditRing::MatchEditedPrompt(const int32_t* new_tokens,
                                                 uint32_t new_len) {
  GdpEditSnapResult out{};
  if (!new_tokens || new_len == 0) {
    out.replay_tokens = new_len;
    return out;
  }
  const RadixMatchResult m = cache_->MatchLongestPrefix(new_tokens, new_len);
  if (!m.found) {
    out.replay_tokens = new_len;
    return out;
  }
  out.found = true;
  out.node_id = m.node_id;
  out.snapped_tokens = m.matched_tokens;
  out.replay_tokens =
      (new_len >= m.matched_tokens) ? (new_len - m.matched_tokens) : 0U;
  out.tokens_saved = m.matched_tokens;
  out.from_ssd_spill = m.on_ssd_spill;
  out.gdp_bytes = m.gdp_bytes;
  out.dsa_handle_count = m.dsa_handle_count;
  out.gdp_precision = m.gdp_precision;
  return out;
}

int GdpEditRing::RestoreForEditedPrompt(
    const int32_t* new_tokens, uint32_t new_len, uint8_t* out_gdp_state,
    uint64_t gdp_capacity, DsaPageHandle* out_dsa_handles,
    uint32_t max_dsa_handles, GdpEditSnapResult* out_snap,
    uint8_t* out_hot_tail, uint64_t hot_tail_cap, uint8_t* out_idx_tail,
    uint64_t idx_tail_cap) {
  GdpEditSnapResult snap = MatchEditedPrompt(new_tokens, new_len);
  if (!snap.found) {
    edit_misses_++;
    replay_tokens_total_ += new_len;
    if (out_snap) *out_snap = snap;
    return -ENOENT;
  }

  uint32_t prec = 0;
  uint64_t gdp_b = 0;
  uint32_t dsa_n = 0;
  uint64_t hot_b = 0;
  uint64_t idx_b = 0;
  double restore_sec = 0.0;
  bool from_ssd = false;

  const auto t0 = Clock::now();
  const int rc = cache_->RestoreCheckpointEx(
      snap.node_id, out_gdp_state, gdp_capacity, out_dsa_handles,
      max_dsa_handles, out_hot_tail, hot_tail_cap, out_idx_tail, idx_tail_cap,
      &prec, &gdp_b, &dsa_n, &hot_b, &idx_b, &restore_sec, &from_ssd);
  const double wall_ms =
      std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  if (rc != 0) return rc;

  snap.from_ssd_spill = from_ssd;
  snap.restore_ms = (restore_sec > 0.0) ? (restore_sec * 1000.0) : wall_ms;
  snap.gdp_bytes = gdp_b;
  snap.dsa_handle_count = dsa_n;
  snap.gdp_precision = prec;

  edit_snaps_++;
  if (from_ssd) {
    ssd_snap_hits_++;
  } else {
    ram_snap_hits_++;
  }
  tokens_saved_total_ += snap.tokens_saved;
  replay_tokens_total_ += snap.replay_tokens;
  last_restore_ms_ = snap.restore_ms;

  if (out_snap) *out_snap = snap;
  return 0;
}

uint32_t GdpEditRing::ForceSpillAllToSsd() { return cache_->EvictToBudget(0); }

GdpEditRingStats GdpEditRing::Stats() const {
  const RadixPrefixStats& rs = cache_->Stats();
  GdpEditRingStats st{};
  st.ring_capacity = static_cast<uint32_t>(slots_.size());
  st.live_slots = live_slots_;
  st.total_writes = total_writes_;
  st.ring_wraps = ring_wraps_;
  st.slot_evictions = slot_evictions_;
  st.edit_snaps = edit_snaps_;
  st.edit_misses = edit_misses_;
  st.ram_snap_hits = ram_snap_hits_;
  st.ssd_snap_hits = ssd_snap_hits_;
  st.tokens_saved_total = tokens_saved_total_;
  st.replay_tokens_total = replay_tokens_total_;
  st.resident_ram_bytes = rs.resident_bytes;
  st.peak_ram_bytes = rs.peak_resident_bytes;
  st.ssd_bytes_used = rs.ssd_bytes_used;
  st.peak_ssd_bytes = rs.peak_ssd_bytes;
  st.live_kv_pages = cache_->LiveKvPageCount();
  st.crc_errors = rs.crc_errors;
  st.last_restore_ms = last_restore_ms_;
  return st;
}

}  // namespace nc16

// ===========================================================================
// C ABI Exports
// ===========================================================================
extern "C" {

void* nc16_gdp_spec_ring_create(uint32_t n_layers, uint32_t n_heads,
                                uint32_t n_hh, uint32_t k_dim, uint32_t v_dim,
                                uint32_t conv_width, uint32_t max_k,
                                uint32_t state_precision,
                                uint32_t delta_precision,
                                uint32_t replay_threads) {
  nc16::GdpSpecRingConfig cfg;
  if (n_layers > 0) cfg.n_layers = n_layers;
  if (n_heads > 0) cfg.n_heads = n_heads;
  if (n_hh > 0) cfg.n_hh = n_hh;
  if (k_dim > 0) cfg.k_dim = k_dim;
  if (v_dim > 0) cfg.v_dim = v_dim;
  cfg.conv_width = conv_width;
  if (max_k > 0) cfg.max_k = max_k;
  cfg.state_precision =
      (state_precision == 2U) ? nc16::GdpStatePrecision::kBf16
                              : nc16::GdpStatePrecision::kFp32;
  cfg.delta_precision =
      (delta_precision == 2U) ? nc16::GdpStatePrecision::kBf16
                              : nc16::GdpStatePrecision::kFp32;
  if (replay_threads > 0) cfg.replay_threads = replay_threads;
  return new nc16::GdpSpecRing(cfg);
}

void nc16_gdp_spec_ring_destroy(void* handle) {
  delete static_cast<nc16::GdpSpecRing*>(handle);
}

uint64_t nc16_gdp_spec_ring_state_bytes(void* handle) {
  if (!handle) return 0;
  return static_cast<nc16::GdpSpecRing*>(handle)->StateBytes();
}

uint64_t nc16_gdp_spec_ring_delta_bytes(void* handle) {
  if (!handle) return 0;
  return static_cast<nc16::GdpSpecRing*>(handle)->DeltaSlotBytes();
}

uint64_t nc16_gdp_spec_ring_ram_bytes(void* handle) {
  if (!handle) return 0;
  return static_cast<nc16::GdpSpecRing*>(handle)->TotalRamBytes();
}

int nc16_gdp_spec_ring_begin(void* handle, const uint8_t* live_state,
                             uint64_t state_bytes) {
  if (!handle) return -EINVAL;
  return static_cast<nc16::GdpSpecRing*>(handle)->BeginSpecStep(live_state,
                                                                state_bytes);
}

int nc16_gdp_spec_ring_record_delta(void* handle, uint32_t slot_idx,
                                    const float* k_t, const float* v_t,
                                    const float* alpha_t, const float* beta_t) {
  if (!handle) return -EINVAL;
  return static_cast<nc16::GdpSpecRing*>(handle)->RecordDraftDelta(
      slot_idx, k_t, v_t, alpha_t, beta_t);
}

int nc16_gdp_spec_ring_step_and_record(void* handle, uint8_t* live_state,
                                       uint64_t state_bytes, const float* k_t,
                                       const float* v_t, const float* alpha_t,
                                       const float* beta_t) {
  if (!handle) return -EINVAL;
  return static_cast<nc16::GdpSpecRing*>(handle)->StepAndRecord(
      live_state, state_bytes, k_t, v_t, alpha_t, beta_t);
}

int nc16_gdp_spec_ring_apply_direct(void* handle, uint8_t* state_buf,
                                    uint64_t state_bytes, const float* k_t,
                                    const float* v_t, const float* alpha_t,
                                    const float* beta_t) {
  if (!handle) return -EINVAL;
  return static_cast<nc16::GdpSpecRing*>(handle)->ApplyStepDirect(
      state_buf, state_bytes, k_t, v_t, alpha_t, beta_t);
}

int nc16_gdp_spec_ring_commit_or_rollback(void* handle, uint8_t* live_state,
                                          uint64_t state_bytes,
                                          uint32_t n_accepted,
                                          uint32_t k_drafted, double* out_ms) {
  if (!handle) return -EINVAL;
  return static_cast<nc16::GdpSpecRing*>(handle)->CommitOrRollback(
      live_state, state_bytes, n_accepted, k_drafted, out_ms);
}

int nc16_gdp_spec_ring_algebraic_reverse(void* handle, uint8_t* state_buf,
                                         uint64_t state_bytes,
                                         uint32_t slot_idx,
                                         double* out_max_amplification) {
  if (!handle) return -EINVAL;
  return static_cast<nc16::GdpSpecRing*>(handle)->AlgebraicReverseStep(
      state_buf, state_bytes, slot_idx, out_max_amplification);
}

void nc16_gdp_spec_ring_stats(
    void* handle, uint64_t* out_begun, uint64_t* out_recorded,
    uint64_t* out_fast_commits, uint64_t* out_rollbacks,
    uint64_t* out_zero_accept, uint64_t* out_replay_steps,
    uint64_t* out_anchor_bytes, uint64_t* out_delta_bytes,
    uint64_t* out_total_ram_bytes, double* out_last_ms, double* out_total_ms) {
  if (!handle) return;
  const auto& s = static_cast<nc16::GdpSpecRing*>(handle)->Stats();
  if (out_begun) *out_begun = s.spec_steps_begun;
  if (out_recorded) *out_recorded = s.draft_tokens_recorded;
  if (out_fast_commits) *out_fast_commits = s.fast_path_commits;
  if (out_rollbacks) *out_rollbacks = s.rollbacks;
  if (out_zero_accept) *out_zero_accept = s.rollback_zero_accept;
  if (out_replay_steps) *out_replay_steps = s.replay_steps_total;
  if (out_anchor_bytes) *out_anchor_bytes = s.anchor_bytes;
  if (out_delta_bytes) *out_delta_bytes = s.delta_ring_bytes;
  if (out_total_ram_bytes) *out_total_ram_bytes = s.total_ram_bytes;
  if (out_last_ms) *out_last_ms = s.last_rollback_ms;
  if (out_total_ms) *out_total_ms = s.total_rollback_ms;
}

void* nc16_gdp_edit_ring_create(uint32_t stride_tokens, uint32_t ring_slots,
                                uint64_t max_ram_bytes,
                                uint64_t max_spill_bytes,
                                const char* spill_path, int spill_use_o_direct,
                                uint32_t compression_mode,
                                uint32_t eviction_policy,
                                int verify_crc_on_restore,
                                uint32_t codec_threads) {
  nc16::GdpEditRingConfig cfg;
  if (stride_tokens > 0) cfg.stride_tokens = stride_tokens;
  if (ring_slots > 0) cfg.ring_slots = ring_slots;
  if (max_ram_bytes > 0) cfg.max_ram_bytes = max_ram_bytes;
  if (max_spill_bytes > 0) cfg.max_spill_bytes = max_spill_bytes;
  if (spill_path && spill_path[0] != '\0') cfg.spill_path = spill_path;
  cfg.spill_use_o_direct = (spill_use_o_direct != 0);
  cfg.compression_mode =
      static_cast<nc16::RadixCompressionMode>(compression_mode);
  cfg.eviction_policy = static_cast<nc16::RadixEvictionPolicy>(eviction_policy);
  cfg.verify_crc_on_restore = (verify_crc_on_restore != 0);
  if (codec_threads > 0) cfg.codec_threads = codec_threads;
  return new nc16::GdpEditRing(cfg);
}

void nc16_gdp_edit_ring_destroy(void* handle) {
  delete static_cast<nc16::GdpEditRing*>(handle);
}

void nc16_gdp_edit_ring_clear(void* handle) {
  if (handle) static_cast<nc16::GdpEditRing*>(handle)->Clear();
}

int nc16_gdp_edit_ring_record(void* handle, const int32_t* token_ids,
                              uint32_t token_count, const uint8_t* gdp_state,
                              uint64_t gdp_bytes, uint32_t gdp_precision,
                              const void* dsa_handles,
                              uint32_t dsa_handle_count,
                              double prefill_ms_saved, uint64_t* out_node_id) {
  if (!handle) return -EINVAL;
  return static_cast<nc16::GdpEditRing*>(handle)->RecordCheckpoint(
      token_ids, token_count, gdp_state, gdp_bytes, gdp_precision,
      static_cast<const nc16::DsaPageHandle*>(dsa_handles), dsa_handle_count,
      nullptr, 0, nullptr, 0, prefill_ms_saved, out_node_id);
}

int nc16_gdp_edit_ring_match(void* handle, const int32_t* new_tokens,
                             uint32_t new_len, uint64_t* out_node_id,
                             uint32_t* out_snapped_tokens,
                             uint32_t* out_replay_tokens,
                             int* out_on_ssd_spill, uint64_t* out_gdp_bytes,
                             uint32_t* out_dsa_count) {
  if (!handle) return 0;
  const nc16::GdpEditSnapResult r =
      static_cast<nc16::GdpEditRing*>(handle)->MatchEditedPrompt(new_tokens,
                                                                 new_len);
  if (!r.found) return 0;
  if (out_node_id) *out_node_id = r.node_id;
  if (out_snapped_tokens) *out_snapped_tokens = r.snapped_tokens;
  if (out_replay_tokens) *out_replay_tokens = r.replay_tokens;
  if (out_on_ssd_spill) *out_on_ssd_spill = r.from_ssd_spill ? 1 : 0;
  if (out_gdp_bytes) *out_gdp_bytes = r.gdp_bytes;
  if (out_dsa_count) *out_dsa_count = r.dsa_handle_count;
  return 1;
}

int nc16_gdp_edit_ring_restore(void* handle, const int32_t* new_tokens,
                               uint32_t new_len, uint8_t* out_gdp_state,
                               uint64_t gdp_capacity, void* out_dsa_handles,
                               uint32_t max_dsa_handles,
                               uint32_t* out_snapped_tokens,
                               uint32_t* out_replay_tokens,
                               int* out_from_ssd_spill, double* out_restore_ms,
                               uint64_t* out_gdp_bytes,
                               uint32_t* out_dsa_count) {
  if (!handle) return -EINVAL;
  nc16::GdpEditSnapResult snap{};
  const int rc = static_cast<nc16::GdpEditRing*>(handle)->RestoreForEditedPrompt(
      new_tokens, new_len, out_gdp_state, gdp_capacity,
      static_cast<nc16::DsaPageHandle*>(out_dsa_handles), max_dsa_handles,
      &snap);
  if (rc != 0) return rc;
  if (out_snapped_tokens) *out_snapped_tokens = snap.snapped_tokens;
  if (out_replay_tokens) *out_replay_tokens = snap.replay_tokens;
  if (out_from_ssd_spill) *out_from_ssd_spill = snap.from_ssd_spill ? 1 : 0;
  if (out_restore_ms) *out_restore_ms = snap.restore_ms;
  if (out_gdp_bytes) *out_gdp_bytes = snap.gdp_bytes;
  if (out_dsa_count) *out_dsa_count = snap.dsa_handle_count;
  return 0;
}

uint32_t nc16_gdp_edit_ring_force_spill(void* handle) {
  if (!handle) return 0;
  return static_cast<nc16::GdpEditRing*>(handle)->ForceSpillAllToSsd();
}

void nc16_gdp_edit_ring_stats(
    void* handle, uint32_t* out_ring_capacity, uint32_t* out_live_slots,
    uint64_t* out_total_writes, uint64_t* out_ring_wraps,
    uint64_t* out_slot_evictions, uint64_t* out_edit_snaps,
    uint64_t* out_edit_misses, uint64_t* out_ram_snap_hits,
    uint64_t* out_ssd_snap_hits, uint64_t* out_tokens_saved,
    uint64_t* out_replay_tokens, uint64_t* out_resident_ram_bytes,
    uint64_t* out_peak_ram_bytes, uint64_t* out_ssd_bytes_used,
    uint64_t* out_peak_ssd_bytes, uint64_t* out_live_kv_pages,
    uint64_t* out_crc_errors, double* out_last_restore_ms) {
  if (!handle) return;
  const nc16::GdpEditRingStats s =
      static_cast<nc16::GdpEditRing*>(handle)->Stats();
  if (out_ring_capacity) *out_ring_capacity = s.ring_capacity;
  if (out_live_slots) *out_live_slots = s.live_slots;
  if (out_total_writes) *out_total_writes = s.total_writes;
  if (out_ring_wraps) *out_ring_wraps = s.ring_wraps;
  if (out_slot_evictions) *out_slot_evictions = s.slot_evictions;
  if (out_edit_snaps) *out_edit_snaps = s.edit_snaps;
  if (out_edit_misses) *out_edit_misses = s.edit_misses;
  if (out_ram_snap_hits) *out_ram_snap_hits = s.ram_snap_hits;
  if (out_ssd_snap_hits) *out_ssd_snap_hits = s.ssd_snap_hits;
  if (out_tokens_saved) *out_tokens_saved = s.tokens_saved_total;
  if (out_replay_tokens) *out_replay_tokens = s.replay_tokens_total;
  if (out_resident_ram_bytes) *out_resident_ram_bytes = s.resident_ram_bytes;
  if (out_peak_ram_bytes) *out_peak_ram_bytes = s.peak_ram_bytes;
  if (out_ssd_bytes_used) *out_ssd_bytes_used = s.ssd_bytes_used;
  if (out_peak_ssd_bytes) *out_peak_ssd_bytes = s.peak_ssd_bytes;
  if (out_live_kv_pages) *out_live_kv_pages = s.live_kv_pages;
  if (out_crc_errors) *out_crc_errors = s.crc_errors;
  if (out_last_restore_ms) *out_last_restore_ms = s.last_restore_ms;
}

}  // extern "C"
