// Copyright 2026 NemoChonk-16G Contributors
// Blueprint B4 (TreeWY arXiv 2608.20961 / spec e10d16e sec 7.2): tree-structured
// WY transform of the gated delta rule. See gdp_tree_wy.h for the math.
//
// IMPORTANT: compile this file with -ffp-contract=off (same as gdp_ring.cc)
// so the sequential path keeps GdpSpecRing::ApplyRawToLayer's exact FP op
// order (separate multiply and add, no FMA fusion).

#include "gdp_tree_wy.h"

#include <cerrno>
#include <cmath>
#include <cstring>
#include <algorithm>

namespace nc16 {

GdpTreeWy::GdpTreeWy(const GdpTreeWyConfig& cfg) : cfg_(cfg) {
  if (cfg_.n_layers == 0) cfg_.n_layers = 1;
  if (cfg_.n_heads == 0) cfg_.n_heads = 1;
  if (cfg_.n_hh == 0) cfg_.n_hh = 1;
  if (cfg_.k_dim == 0) cfg_.k_dim = 1;
  if (cfg_.v_dim == 0) cfg_.v_dim = 1;
  if (cfg_.max_nodes == 0) cfg_.max_nodes = 1;
  anchor_.resize(StateElems());
  nodes_.resize(cfg_.max_nodes);
  work_a_.resize(StateElems());
  work_b_.resize(StateElems());
  scratch_a_.resize(StateElems());
  scratch_b_.resize(StateElems());
}

uint64_t GdpTreeWy::StateElems() const {
  return static_cast<uint64_t>(cfg_.n_layers) * cfg_.n_heads * cfg_.k_dim *
         cfg_.v_dim;
}

uint64_t GdpTreeWy::StateBytes() const { return StateElems() * sizeof(float); }

uint64_t GdpTreeWy::PerNodeBytes() const {
  const uint64_t lh = static_cast<uint64_t>(cfg_.n_layers) * cfg_.n_heads;
  const uint64_t k_elems = lh * cfg_.n_hh * cfg_.k_dim;
  const uint64_t v_elems = lh * cfg_.n_hh * cfg_.v_dim;
  const uint64_t a_elems = lh;
  const uint64_t b_elems = lh * cfg_.n_hh;
  // k + v + alpha + beta + pseudo-values R + solved D (all fp32)
  return (k_elems + v_elems + a_elems + b_elems + 2 * v_elems) * sizeof(float);
}

uint64_t GdpTreeWy::TotalRamBytes() const {
  return AnchorBytes() + static_cast<uint64_t>(cfg_.max_nodes) * PerNodeBytes();
}

uint64_t GdpTreeWy::UsedRamBytes() const {
  return AnchorBytes() + static_cast<uint64_t>(n_nodes_) * PerNodeBytes();
}

int32_t GdpTreeWy::ParentOf(int32_t node) const {
  if (node < 0 || node >= n_nodes_) return -2;
  return nodes_[node].parent;
}

int GdpTreeWy::BeginTree(const float* live_state, uint64_t state_bytes) {
  if (!live_state || state_bytes != StateBytes()) return -EINVAL;
  std::memcpy(anchor_.data(), live_state, StateBytes());
  anchor_valid_ = true;
  n_nodes_ = 0;
  return 0;
}

int GdpTreeWy::AddNode(int32_t parent, const float* k_t, const float* v_t,
                       const float* alpha_t, const float* beta_t) {
  if (!anchor_valid_ || !k_t || !v_t || !alpha_t || !beta_t) return -EINVAL;
  if (parent < -1 || parent >= n_nodes_) return -EINVAL;
  if (n_nodes_ >= static_cast<int32_t>(cfg_.max_nodes)) return -ENOSPC;
  const uint64_t lh = static_cast<uint64_t>(cfg_.n_layers) * cfg_.n_heads;
  Node& nd = nodes_[n_nodes_];
  nd.parent = parent;
  nd.k.assign(k_t, k_t + lh * cfg_.n_hh * cfg_.k_dim);
  nd.v.assign(v_t, v_t + lh * cfg_.n_hh * cfg_.v_dim);
  nd.alpha.assign(alpha_t, alpha_t + lh);
  nd.beta.assign(beta_t, beta_t + lh * cfg_.n_hh);
  nd.r.resize(lh * cfg_.n_hh * cfg_.v_dim);
  nd.d.resize(lh * cfg_.n_hh * cfg_.v_dim);

  // Pseudo-values R and solved D need the parent state. Materialize it via
  // the WY path from the anchor (parent == -1 -> anchor itself).
  const float* parent_state = anchor_.data();
  if (parent >= 0) {
    if (ComputeNodeStateWy(parent, scratch_a_.data()) != 0) return -EINVAL;
    parent_state = scratch_a_.data();
  }
  std::vector<float> s0_head(static_cast<size_t>(cfg_.k_dim) * cfg_.v_dim);
  // R_u[v] = v_u[v] - sum_k S0[k][v] * k_u[k], with S0 = alpha * parent.
  // D_u[v] = beta_u * (R_u[v] - sum_{j<u} T_uj * D_j[v]), T_uj = dot(k_u,k_j).
  const uint32_t H = cfg_.n_heads, HH = cfg_.n_hh, K = cfg_.k_dim, V = cfg_.v_dim;
  for (uint32_t l = 0; l < cfg_.n_layers; ++l) {
    for (uint32_t h = 0; h < H; ++h) {
      const uint64_t head_state_off =
          (static_cast<uint64_t>(l) * H + h) * K * V;
      const float alpha = nd.alpha[static_cast<uint64_t>(l) * H + h];
      // S0 head slice (decayed parent state).
      float* S0 = s0_head.data();
      const float* P = parent_state + head_state_off;
      for (uint64_t i = 0; i < static_cast<uint64_t>(K) * V; ++i) {
        S0[i] = P[i] * alpha;
      }
      const uint64_t kh_off = (static_cast<uint64_t>(l) * H + h) * HH;
      // R_u and T row dots.
      float T[64];  // HH x HH lower-triangular (HH <= 64 guard below)
      if (HH > 64) return -EINVAL;
      for (uint32_t u = 0; u < HH; ++u) {
        const float* ku = nd.k.data() + (kh_off + u) * K;
        const float* vu = nd.v.data() + (kh_off + u) * V;
        float* Ru = nd.r.data() + (kh_off + u) * V;
        // R_u[v] = v_u[v] - sum_k S0[k][v]*ku[k]  (k ascending, same
        // accumulation order as the sequential pred loop on S0).
        for (uint32_t v = 0; v < V; ++v) Ru[v] = vu[v];
        for (uint32_t k = 0; k < K; ++k) {
          const float kk = ku[k];
          const float* s_row = S0 + static_cast<uint64_t>(k) * V;
          for (uint32_t v = 0; v < V; ++v) {
            Ru[v] -= s_row[v] * kk;
          }
        }
        for (uint32_t j = 0; j < u; ++j) {
          const float* kj = nd.k.data() + (kh_off + j) * K;
          float dot = 0.0f;
          for (uint32_t k = 0; k < K; ++k) dot += ku[k] * kj[k];
          T[u * HH + j] = dot;
        }
        T[u * HH + u] = 1.0f / nd.beta[(kh_off + u)];
      }
      // Forward substitution T D = R.
      for (uint32_t u = 0; u < HH; ++u) {
        const float beta_u = nd.beta[kh_off + u];
        const float* Ru = nd.r.data() + (kh_off + u) * V;
        float* Du = nd.d.data() + (kh_off + u) * V;
        for (uint32_t v = 0; v < V; ++v) {
          float acc = Ru[v];
          for (uint32_t j = 0; j < u; ++j) {
            acc -= T[u * HH + j] * nd.d[(kh_off + j) * V + v];
          }
          Du[v] = acc * beta_u;
        }
      }
    }
  }
  ++n_nodes_;
  ++stats_.nodes_added;
  return n_nodes_ - 1;
}

void GdpTreeWy::WyApplyNode(const float* parent_state, const Node& nd,
                            float* child_state) const {
  const uint32_t H = cfg_.n_heads, HH = cfg_.n_hh, K = cfg_.k_dim, V = cfg_.v_dim;
  for (uint32_t l = 0; l < cfg_.n_layers; ++l) {
    for (uint32_t h = 0; h < H; ++h) {
      const uint64_t off = (static_cast<uint64_t>(l) * H + h) * K * V;
      const float alpha = nd.alpha[static_cast<uint64_t>(l) * H + h];
      float* Sc = child_state + off;
      const float* P = parent_state + off;
      // S0 = alpha * P, then S_node = S0 + sum_u k_u * D_u^T (u ascending,
      // separate mul/add like the sequential path).
      for (uint64_t i = 0; i < static_cast<uint64_t>(K) * V; ++i) {
        Sc[i] = P[i] * alpha;
      }
      const uint64_t kh_off = (static_cast<uint64_t>(l) * H + h) * HH;
      for (uint32_t u = 0; u < HH; ++u) {
        const float* ku = nd.k.data() + (kh_off + u) * K;
        const float* Du = nd.d.data() + (kh_off + u) * V;
        for (uint32_t k = 0; k < K; ++k) {
          const float kk = ku[k];
          float* s_row = Sc + static_cast<uint64_t>(k) * V;
          for (uint32_t v = 0; v < V; ++v) {
            s_row[v] += kk * Du[v];
          }
        }
      }
    }
  }
}

void GdpTreeWy::SeqApplyNode(float* state, const Node& nd) const {
  // Exact GdpSpecRing::ApplyRawToLayer fp32/fp32 op order: per head,
  // S[i] = S[i]*alpha; then per u: pred[v] = sum_k S[k][v]*ku[k]
  // (k outer ascending, v inner), delta[v] = (vu[v]-pred[v])*beta,
  // S[k][v] += ku[k]*delta[v] (k outer, v inner).
  const uint32_t H = cfg_.n_heads, HH = cfg_.n_hh, K = cfg_.k_dim, V = cfg_.v_dim;
  std::vector<float> pred(V);
  for (uint32_t l = 0; l < cfg_.n_layers; ++l) {
    for (uint32_t h = 0; h < H; ++h) {
      const uint64_t off = (static_cast<uint64_t>(l) * H + h) * K * V;
      const float alpha = nd.alpha[static_cast<uint64_t>(l) * H + h];
      float* S = state + off;
      for (uint64_t i = 0; i < static_cast<uint64_t>(K) * V; ++i) {
        S[i] = S[i] * alpha;
      }
      const uint64_t kh_off = (static_cast<uint64_t>(l) * H + h) * HH;
      for (uint32_t u = 0; u < HH; ++u) {
        const float* ku = nd.k.data() + (kh_off + u) * K;
        const float* vu = nd.v.data() + (kh_off + u) * V;
        const float beta = nd.beta[kh_off + u];
        std::fill(pred.begin(), pred.end(), 0.0f);
        for (uint32_t k = 0; k < K; ++k) {
          const float kk = ku[k];
          const float* s_row = S + static_cast<uint64_t>(k) * V;
          for (uint32_t v = 0; v < V; ++v) {
            pred[v] += s_row[v] * kk;
          }
        }
        for (uint32_t v = 0; v < V; ++v) {
          pred[v] = (vu[v] - pred[v]) * beta;
        }
        for (uint32_t k = 0; k < K; ++k) {
          const float kk = ku[k];
          float* s_row = S + static_cast<uint64_t>(k) * V;
          for (uint32_t v = 0; v < V; ++v) {
            s_row[v] += kk * pred[v];
          }
        }
      }
    }
  }
}

uint32_t GdpTreeWy::BuildPath(int32_t node, int32_t* path,
                              uint32_t max_path) const {
  uint32_t n = 0;
  int32_t cur = node;
  while (cur >= 0 && n < max_path) {
    path[n++] = cur;
    cur = nodes_[cur].parent;
  }
  // reverse to root->leaf order
  for (uint32_t i = 0; i < n / 2; ++i) {
    std::swap(path[i], path[n - 1 - i]);
  }
  return n;
}

int GdpTreeWy::ComputeNodeStateWy(int32_t node, float* out) const {
  if (!anchor_valid_ || !out || node < 0 || node >= n_nodes_) return -EINVAL;
  int32_t path[1024];
  const uint32_t n = BuildPath(node, path, 1024);
  if (n == 0) return -EINVAL;
  // Walk root->leaf on the internal double buffer: state = anchor, then
  // state = WyApplyNode(state, node) per path node.
  std::memcpy(work_a_.data(), anchor_.data(), StateBytes());
  const float* cur = work_a_.data();
  float* dst = work_b_.data();
  for (uint32_t i = 0; i < n; ++i) {
    WyApplyNode(cur, nodes_[path[i]], dst);
    const float* tmp = cur;
    cur = dst;
    dst = const_cast<float*>(tmp);
  }
  std::memcpy(out, cur, StateBytes());
  ++stats_.wy_states_computed;
  return 0;
}

int GdpTreeWy::ComputeNodeStateSequential(int32_t node, float* out) const {
  if (!anchor_valid_ || !out || node < 0 || node >= n_nodes_) return -EINVAL;
  int32_t path[1024];
  const uint32_t n = BuildPath(node, path, 1024);
  if (n == 0) return -EINVAL;
  std::memcpy(out, anchor_.data(), StateBytes());
  for (uint32_t i = 0; i < n; ++i) {
    SeqApplyNode(out, nodes_[path[i]]);
  }
  ++stats_.sequential_states_computed;
  return 0;
}

namespace {
// Monotonic fp32 bit key for ULP distance (handles sign).
inline int64_t Fp32UlpKey(float f) {
  uint32_t b;
  std::memcpy(&b, &f, 4);
  const int64_t key = (b & 0x80000000u)
                          ? -static_cast<int64_t>(b & 0x7fffffffu)
                          : static_cast<int64_t>(b);
  return key;
}
}  // namespace

int GdpTreeWy::ComputeNodeStateVerified(int32_t node, float* out,
                                        double* out_max_abs_err,
                                        uint64_t* out_max_ulp) const {
  if (ComputeNodeStateWy(node, scratch_a_.data()) != 0) return -EINVAL;
  if (ComputeNodeStateSequential(node, scratch_b_.data()) != 0) return -EINVAL;
  const uint64_t n = StateElems();
  double max_err = 0.0;
  uint64_t max_ulp = 0;
  uint64_t n_diff = 0;
  for (uint64_t i = 0; i < n; ++i) {
    const float a = scratch_a_[i];
    const float b = scratch_b_[i];
    const double d = std::fabs(static_cast<double>(a) - static_cast<double>(b));
    if (d > max_err) max_err = d;
    if (a != b) {
      ++n_diff;
      const int64_t ka = Fp32UlpKey(a);
      const int64_t kb = Fp32UlpKey(b);
      const uint64_t ulp = static_cast<uint64_t>(ka > kb ? ka - kb : kb - ka);
      if (ulp > max_ulp) max_ulp = ulp;
    }
  }
  if (out_max_abs_err) *out_max_abs_err = max_err;
  if (out_max_ulp) *out_max_ulp = max_ulp;
  stats_.last_max_abs_err = max_err;
  stats_.last_max_ulp = max_ulp;
  if (n_diff != 0) {
    // 0-ULP gate failed: automatic fallback to the exact sequential result.
    ++stats_.fallback_count;
    std::memcpy(out, scratch_b_.data(), StateBytes());
  } else {
    std::memcpy(out, scratch_a_.data(), StateBytes());
  }
  return 0;
}

int GdpTreeWy::CommitPath(const int32_t* path, uint32_t n_path,
                          float* live_state, uint64_t state_bytes) const {
  if (!anchor_valid_ || !live_state || state_bytes != StateBytes() ||
      (n_path > 0 && !path)) {
    return -EINVAL;
  }
  std::memcpy(live_state, anchor_.data(), StateBytes());
  for (uint32_t i = 0; i < n_path; ++i) {
    if (path[i] < 0 || path[i] >= n_nodes_) return -EINVAL;
    SeqApplyNode(live_state, nodes_[path[i]]);
  }
  return 0;
}

void GdpTreeWy::ResetStats() { stats_ = GdpTreeWyStats{}; }

}  // namespace nc16
