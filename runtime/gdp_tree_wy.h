// Copyright 2026 NemoChonk-16G Contributors
// Blueprint B4 (results/SPEC_2026_MOE_NVME_FRONTIER.md sec 7.2, TreeWY
// arXiv 2608.20961): tree-structured WY transform of the gated delta rule
// for GDP speculative tree verification, extending GdpSpecRing from chains
// to trees.
//
// Recurrence (identical to GdpSpecRing::ApplyRawToLayer, fp32 state/deltas):
//   per layer l, head h, state S[K][V]:
//     S0 = alpha * S_parent                       (elementwise decay)
//     for u = 0..HH-1 (HH = n_hh = 3, sequential in-place):
//       pred[v]  = sum_k S[k][v] * k_u[k]          (k ascending)
//       delta[v] = (v_u[v] - pred[v]) * beta_u
//       S[k][v] += k_u[k] * delta[v]               (k outer, v inner)
//
// TreeWY reassociation for one draft node with parent state P:
//   S0        = alpha * P
//   R_u[v]    = v_u[v] - sum_k S0[k][v] * k_u[k]      (pseudo-values, vs S0)
//   T_uu      = 1 / beta_u ;  T_uj = dot(k_u, k_j)  (j < u, lower-triangular)
//   solve T D = R  (forward substitution, HH=3):
//   D_u[v]    = beta_u * (R_u[v] - sum_{j<u} T_uj * D_j[v])
//   S_node    = S0 + sum_u k_u * D_u^T
// Mathematically identical to the sequential recurrence; FP reduction order
// differs, so bit-exactness is NOT guaranteed (TreeWY itself claims none).
// This class therefore provides both paths plus a verified wrapper that
// falls back to the exact sequential result on any ULP mismatch, and a
// bit-exact commit (anchor restore + sequential replay of the accepted
// path, same op order as GdpSpecRing).
//
// Memory: per node stores k/v/alpha/beta (same payload as one GdpSpecRing
// delta slot) plus pseudo-values R and solved D (2 x L*H*HH*V fp32) instead
// of a full per-node state snapshot (L*H*K*V fp32 = 30.19 MiB at the full
// 32/24/3/128/64 config). See TotalRamBytes() for exact accounting.

#ifndef NC16_RUNTIME_GDP_TREE_WY_H_
#define NC16_RUNTIME_GDP_TREE_WY_H_

#include <stddef.h>
#include <stdint.h>

#include <vector>

namespace nc16 {

struct GdpTreeWyConfig {
  uint32_t n_layers = 32;
  uint32_t n_heads = 24;
  uint32_t n_hh = 3;   // gdp_hh=3
  uint32_t k_dim = 128;
  uint32_t v_dim = 64;
  uint32_t max_nodes = 64;
};

struct GdpTreeWyStats {
  uint64_t nodes_added = 0;
  uint64_t wy_states_computed = 0;
  uint64_t sequential_states_computed = 0;
  uint64_t fallback_count = 0;  // verified path fell back to sequential
  double last_max_abs_err = 0.0;
  uint64_t last_max_ulp = 0;
};

class GdpTreeWy {
 public:
  explicit GdpTreeWy(const GdpTreeWyConfig& cfg = GdpTreeWyConfig{});
  ~GdpTreeWy() = default;
  GdpTreeWy(const GdpTreeWy&) = delete;
  GdpTreeWy& operator=(const GdpTreeWy&) = delete;

  uint64_t StateElems() const;   // L*H*K*V
  uint64_t StateBytes() const;    // fp32
  uint64_t PerNodeBytes() const; // k+v+alpha+beta+R+D, fp32
  uint64_t AnchorBytes() const { return StateBytes(); }
  // Allocated (anchor + max_nodes slots) and used (anchor + n_nodes) RAM.
  uint64_t TotalRamBytes() const;
  uint64_t UsedRamBytes() const;

  const GdpTreeWyConfig& Config() const { return cfg_; }
  const GdpTreeWyStats& Stats() const { return stats_; }
  int32_t NodeCount() const { return n_nodes_; }
  int32_t ParentOf(int32_t node) const;
  bool AnchorValid() const { return anchor_valid_; }

  // Copy the live pre-draft state as the immutable tree anchor.
  int BeginTree(const float* live_state, uint64_t state_bytes);

  // Add a draft node under `parent` (-1 = anchor root). k_t/v_t/alpha_t/
  // beta_t use the GdpSpecRing delta layout: k [L][H][HH][K],
  // v [L][H][HH][V], alpha [L][H], beta [L][H][HH], all fp32.
  // Computes and stores the node's pseudo-values R and solved D.
  int AddNode(int32_t parent, const float* k_t, const float* v_t,
              const float* alpha_t, const float* beta_t);

  // WY path: materialize the node's state from the anchor via triangular
  // solves along the root->node path. out must hold StateElems() fp32.
  int ComputeNodeStateWy(int32_t node, float* out) const;

  // Exact sequential ground truth: GdpSpecRing-order in-place recurrence
  // along the root->node path (bit-identical op order to ApplyRawToLayer
  // fp32/fp32 when compiled with -ffp-contract=off).
  int ComputeNodeStateSequential(int32_t node, float* out) const;

  // Verified wrapper with automatic fallback: computes both paths, reports
  // max_abs_err and max ULP distance, and writes the SEQUENTIAL result to
  // out whenever any float differs (0-ULP gate), else the WY result.
  int ComputeNodeStateVerified(int32_t node, float* out,
                               double* out_max_abs_err,
                               uint64_t* out_max_ulp) const;

  // Bit-exact commit: restore the anchor into live_state, then replay the
  // accepted root->leaf path with the exact sequential recurrence.
  int CommitPath(const int32_t* path, uint32_t n_path, float* live_state,
                 uint64_t state_bytes) const;

  void ResetStats();

 private:
  struct Node {
    int32_t parent = -1;
    std::vector<float> k;      // [L][H][HH][K]
    std::vector<float> v;      // [L][H][HH][V]
    std::vector<float> alpha;  // [L][H]
    std::vector<float> beta;   // [L][H][HH]
    std::vector<float> r;      // pseudo-values [L][H][HH][V]
    std::vector<float> d;      // solved D [L][H][HH][V]
  };

  // One WY node application: child = WyApply(parent_state, node).
  void WyApplyNode(const float* parent_state, const Node& nd,
                   float* child_state) const;
  // One exact sequential node application (GdpSpecRing op order), in place.
  void SeqApplyNode(float* state, const Node& nd) const;
  // Root->node path (node indices, anchor excluded), out path[0]=root child.
  uint32_t BuildPath(int32_t node, int32_t* path, uint32_t max_path) const;

  GdpTreeWyConfig cfg_;
  std::vector<float> anchor_;
  bool anchor_valid_ = false;
  std::vector<Node> nodes_;
  int32_t n_nodes_ = 0;
  mutable GdpTreeWyStats stats_;
  // Scratch buffers (mutable for const compute methods; single-threaded use).
  // work_a_/work_b_ are the internal double-buffer walk; scratch_a_/scratch_b_
  // are caller-facing temporaries (Verified path, AddNode parent state).
  mutable std::vector<float> work_a_;
  mutable std::vector<float> work_b_;
  mutable std::vector<float> scratch_a_;
  mutable std::vector<float> scratch_b_;
};

}  // namespace nc16

#endif  // NC16_RUNTIME_GDP_TREE_WY_H_
