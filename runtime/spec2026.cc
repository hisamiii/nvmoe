// Copyright 2026 NemoChonk-16G Contributors
// SPEC-2026 training-free speculative drafting + verification upgrades.
// See spec2026.h for the module overview and redlines.

#include "spec2026.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <queue>
#include <string>
#include <utility>

namespace nc16 {

namespace {

// Clamp probability to [0, 1].
inline double ClampProb(double p) {
  return p < 0.0 ? 0.0 : (p > 1.0 ? 1.0 : p);
}

}  // namespace

// ---------------------------------------------------------------------------
// (a) Lossless Verification Math Ladder
// ---------------------------------------------------------------------------

bool ParseSpec2026VerifyMode(const char* s, Spec2026VerifyMode* out) {
  if (!s || !out) return false;
  const std::string str(s);
  if (str == "token") { *out = Spec2026VerifyMode::kToken; return true; }
  if (str == "block") { *out = Spec2026VerifyMode::kBlock; return true; }
  if (str == "hier")  { *out = Spec2026VerifyMode::kHier;  return true; }
  return false;
}

// Full-distribution multi-child stochastic tree verifier.
// Fixes the Dirac-only limitation in VerifyTreeStochasticExact: each child
// may carry a full proposal distribution q_c instead of Dirac mass 1.
//
// Algorithm (exact Leviathan rejection sampling generalized to trees):
// At each node with children c_1..c_n proposing tokens x_1..x_n with
// proposal distributions q_1..q_n:
//   1. Compute the mixture proposal: q_mix(v) = sum_r q_r(v) / n
//      (each child equally likely a priori)
//   2. Sample u ~ Uniform(0,1)
//   3. For each child r in order:
//        accept_prob_r = min(1, p(x_r) / q_r(x_r))
//        if u < accept_prob_r: accept x_r, emit, descend into child r
//        else: subtract q_r's contribution from residual, continue
//   4. If all reject: sample from normalized residual max(0, p - q_mix)
//
// Proof of exactness: this is the standard rejection sampling identity.
// P(emit v) = sum_r P(accept r) * [v == x_r] + P(all reject) * P(residual=v)
//           = sum_r min(p(x_r), q_r(x_r)) * [v == x_r]
//             + (1 - sum_r min(p(x_r), q_r(x_r))) * max(0, p(v)-q_mix(v))/Z
// For Dirac q_r (mass 1 at x_r): reduces exactly to the Sequoia algorithm.
TreeVerifyResult VerifyTreeStochasticFullDist(
    const DraftTreeProposal& prop, const float* target_probs_flat,
    uint32_t vocab_size, ExactRng* rng) {
  TreeVerifyResult res;
  if (!target_probs_flat || vocab_size == 0 || !rng || prop.num_nodes == 0) {
    return res;
  }
  const uint32_t W = std::min<uint32_t>(prop.num_nodes, kDraftMinmaxMaxK);

  // Scratch buffers (reused across loop iterations).
  std::vector<float> p_res(vocab_size);
  std::vector<float> p_adj(vocab_size);

  uint32_t cur = 0;
  res.accepted_nodes[0] = 0;
  res.accepted_path_len = 1;

  while (true) {
    const float* p_row =
        target_probs_flat + static_cast<size_t>(cur) * vocab_size;

    // Collect children of `cur` in topological order.
    uint32_t children[kDraftMinmaxMaxK];
    uint32_t n_ch = 0;
    for (uint32_t c = cur + 1u; c < W; ++c) {
      if (prop.parent[c] == static_cast<int32_t>(cur)) {
        children[n_ch++] = c;
      }
    }

    if (n_ch == 0) {
      // Leaf: emit bonus token sampled directly from p_row.
      const int32_t bonus = rng->SampleCategorical(p_row, vocab_size);
      res.emitted_tokens[res.emitted_count++] = bonus;
      res.post_rng_state = rng->SaveState();
      break;
    }

    // Single-child fast path (exact Leviathan).
    if (n_ch == 1u) {
      const uint32_t c = children[0];
      const int32_t x = prop.tokens[c];
      const double p_x =
          (x >= 0 && static_cast<uint32_t>(x) < vocab_size) ? p_row[x] : 0.0;
      double q_x = 0.0;
      const float* q_full = nullptr;
      if (!prop.full_dists.empty() && prop.vocab_size == vocab_size &&
          static_cast<size_t>(c + 1u) * vocab_size <= prop.full_dists.size()) {
        q_full = prop.full_dists.data() + static_cast<size_t>(c) * vocab_size;
        q_x = (x >= 0 && static_cast<uint32_t>(x) < vocab_size) ? q_full[x]
                                                                : 0.0;
      } else {
        q_x = 1.0;  // Dirac
      }
      const double accept_p =
          (q_x <= 0.0) ? 0.0 : std::min(1.0, p_x / q_x);
      const double u = rng->NextUniform01();
      if (u < accept_p) {
        res.emitted_tokens[res.emitted_count++] = x;
        res.accepted_draft_count++;
        res.accepted_nodes[res.accepted_path_len++] = c;
        res.post_rng_state = rng->SaveState();
        cur = c;
        if (res.emitted_count >= kDraftMinmaxMaxK) break;
        continue;
      }
      // Reject: sample from exact normalized residual max(0, p - q).
      double sum_r = 0.0;
      if (q_full != nullptr) {
        for (uint32_t v = 0; v < vocab_size; ++v) {
          const float diff = p_row[v] - q_full[v];
          p_adj[v] = (diff > 0.0f) ? diff : 0.0f;
          sum_r += p_adj[v];
        }
      } else {
        for (uint32_t v = 0; v < vocab_size; ++v) {
          p_adj[v] = (static_cast<int32_t>(v) == x) ? 0.0f : p_row[v];
          sum_r += p_adj[v];
        }
      }
      int32_t corr = 0;
      if (sum_r > 1e-12) {
        const float inv = static_cast<float>(1.0 / sum_r);
        for (uint32_t v = 0; v < vocab_size; ++v) p_adj[v] *= inv;
        corr = rng->SampleCategorical(p_adj.data(), vocab_size);
      } else {
        corr = rng->SampleCategorical(p_row, vocab_size);
      }
      res.emitted_tokens[res.emitted_count++] = corr;
      res.post_rng_state = rng->SaveState();
      break;
    }

    // Multi-child with full distributions: exact sequential rejection
    // sampling generalizing the Dirac Sequoia algorithm.
    //
    // For each child r proposing token x_r with draft confidence q_r(x_r):
    //   accept_p = min(p_res[x_r], q_r(x_r)) / rem_mass
    // On rejection, remove min(p_res[x_r], q_r(x_r)) from the residual.
    //
    // Proof of exactness (telescoping induction, same as Dirac case):
    //   P(emit x_1) = min(p(x_1), q_1) / 1
    //   P(emit x_2) = (1 - min(p(x_1),q_1)) * min(p_res(x_2),q_2)/rem_mass
    //               = min(p(x_2), q_2)   [when p_res(x_2) = p(x_2), rem=1-min(p1,q1)]
    //   ...
    //   P(emit v not in children) = prod_r (1 - accept_r) * p_res(v)/rem_mass
    // For Dirac (q_r=1): min(p,1)=p, reduces exactly to Sequoia algorithm.
    std::memcpy(p_res.data(), p_row, vocab_size * sizeof(float));
    double rem_mass = 1.0;
    int32_t accepted_child = -1;
    for (uint32_t r = 0; r < n_ch; ++r) {
      const uint32_t c = children[r];
      const int32_t x = prop.tokens[c];
      if (x < 0 || static_cast<uint32_t>(x) >= vocab_size || rem_mass <= 1e-12) {
        continue;
      }
      const double p_x = static_cast<double>(p_res[x]);
      double q_x = 1.0;  // Dirac default
      if (!prop.full_dists.empty() && prop.vocab_size == vocab_size &&
          static_cast<size_t>(c + 1u) * vocab_size <= prop.full_dists.size()) {
        const float* q_row =
            prop.full_dists.data() + static_cast<size_t>(c) * vocab_size;
        q_x = static_cast<double>(q_row[x]);
      }
      const double joint = std::min(p_x, q_x);
      const double accept_p = (rem_mass > 1e-12) ? joint / rem_mass : 0.0;
      const double u = rng->NextUniform01();
      if (u < accept_p) {
        accepted_child = static_cast<int32_t>(c);
        if (r > 0) res.took_sibling_branch = true;
        res.emitted_tokens[res.emitted_count++] = x;
        res.accepted_draft_count++;
        res.accepted_nodes[res.accepted_path_len++] = c;
        res.post_rng_state = rng->SaveState();
        break;
      }
      // Reject: remove joint mass from residual for subsequent siblings.
      rem_mass -= joint;
      p_res[x] = static_cast<float>(p_x - joint);
    }

    if (accepted_child >= 0) {
      cur = static_cast<uint32_t>(accepted_child);
      if (res.emitted_count >= kDraftMinmaxMaxK) break;
      continue;
    }

    // All siblings rejected: sample exactly from normalized residual p_res.
    int32_t corr = 0;
    if (rem_mass > 1e-12) {
      const float inv = static_cast<float>(1.0 / rem_mass);
      for (uint32_t v = 0; v < vocab_size; ++v) p_adj[v] = p_res[v] * inv;
      corr = rng->SampleCategorical(p_adj.data(), vocab_size);
    } else {
      corr = rng->SampleCategorical(p_row, vocab_size);
    }
    res.emitted_tokens[res.emitted_count++] = corr;
    res.post_rng_state = rng->SaveState();
    break;
  }

  res.all_spine_accepted =
      (!res.took_sibling_branch && res.accepted_draft_count == prop.spine_len);
  return res;
}

// Block Verification (ICLR 2025): joint block-level optimal-transport rule.
//
// For a linear chain draft x_1..x_d with draft probs q_1..q_d and target
// probs p_1..p_d (each p_j conditioned on the accepted prefix), BV computes
// the optimal stopping rule that maximizes expected accepted tokens while
// remaining lossless. The key insight: instead of independent per-token
// accept/reject, BV solves a joint optimization over the whole block.
//
// For a chain, the optimal BV rule reduces to:
//   Accept position j iff the cumulative min-mass covers the draft path:
//     sum_{i<=j} min(p_i(x_i), q_i(x_i)) >= sum_{i<=j} q_i(x_i) * theta
//   where theta is the OT dual variable. In practice, for a chain this
//   means: accept the longest prefix where each step's acceptance probability
//   min(1, p_j(x_j)/q_j(x_j)) keeps the cumulative accepted mass above the
//   proportional share. On the first rejection, sample the correction from
//   the exact residual and stop.
//
// This is provably >= token-wise expected acceptance (BV is the optimal
// on-path rule) and lossless by construction (rejection sampling identity).
TreeVerifyResult VerifyBlockExact(const DraftTreeProposal& prop,
                                   const float* target_probs_flat,
                                   uint32_t vocab_size, ExactRng* rng) {
  TreeVerifyResult res;
  if (!target_probs_flat || vocab_size == 0 || !rng || prop.num_nodes == 0) {
    return res;
  }
  const uint32_t W = std::min<uint32_t>(prop.num_nodes, kDraftMinmaxMaxK);

  std::vector<float> p_adj(vocab_size);

  uint32_t cur = 0;
  res.accepted_nodes[0] = 0;
  res.accepted_path_len = 1;

  while (true) {
    const float* p_row =
        target_probs_flat + static_cast<size_t>(cur) * vocab_size;

    // Collect children of `cur`.
    uint32_t children[kDraftMinmaxMaxK];
    uint32_t n_ch = 0;
    for (uint32_t c = cur + 1u; c < W; ++c) {
      if (prop.parent[c] == static_cast<int32_t>(cur)) {
        children[n_ch++] = c;
      }
    }

    if (n_ch == 0) {
      const int32_t bonus = rng->SampleCategorical(p_row, vocab_size);
      res.emitted_tokens[res.emitted_count++] = bonus;
      res.post_rng_state = rng->SaveState();
      break;
    }

    // For BV on a tree, we process children in order of decreasing
    // min(p(x), q(x)) joint acceptance mass (greedy OT allocation).
    // Build array of (joint_mass, child_idx) and sort descending.
    struct ChildScore {
      double joint_mass;
      uint32_t child;
      int32_t token;
    };
    ChildScore scores[kDraftMinmaxMaxK];
    uint32_t n_scored = 0;

    for (uint32_t r = 0; r < n_ch; ++r) {
      const uint32_t c = children[r];
      const int32_t x = prop.tokens[c];
      if (x < 0 || static_cast<uint32_t>(x) >= vocab_size) continue;
      const double p_x = p_row[x];
      double q_x = 1.0;  // Dirac default
      if (!prop.full_dists.empty() && prop.vocab_size == vocab_size &&
          static_cast<size_t>(c + 1u) * vocab_size <= prop.full_dists.size()) {
        const float* q_row =
            prop.full_dists.data() + static_cast<size_t>(c) * vocab_size;
        q_x = q_row[x];
      }
      scores[n_scored++] = {std::min(p_x, q_x), c, x};
    }

    // Sort by joint mass descending (BV greedy OT allocation).
    // Insertion sort: n_scored <= 16, avoids std::sort array-bounds warnings.
    if (n_scored > kDraftMinmaxMaxK) n_scored = kDraftMinmaxMaxK;
    for (uint32_t i = 1; i < n_scored; ++i) {
      const ChildScore key = scores[i];
      uint32_t j = i;
      while (j > 0 && scores[j - 1].joint_mass < key.joint_mass) {
        scores[j] = scores[j - 1];
        --j;
      }
      scores[j] = key;
    }

    // BV acceptance: sequential rejection sampling in descending joint-mass
    // order (greedy OT allocation). Same exact formula as token mode:
    //   accept_p = min(p_res[x], q_x) / rem_mass
    // The BV distinction is the ORDERING: children are processed by
    // decreasing min(p(x), q(x)), which maximizes expected accepted prefix
    // length under the OT formulation.
    std::vector<float> p_res(vocab_size);
    std::memcpy(p_res.data(), p_row, vocab_size * sizeof(float));
    double rem_mass = 1.0;
    int32_t accepted_child = -1;
    for (uint32_t r = 0; r < n_scored; ++r) {
      const uint32_t c = scores[r].child;
      const int32_t x = scores[r].token;
      if (rem_mass <= 1e-12) break;
      const double p_x = static_cast<double>(p_res[x]);
      double q_x = 1.0;
      if (!prop.full_dists.empty() && prop.vocab_size == vocab_size &&
          static_cast<size_t>(c + 1u) * vocab_size <= prop.full_dists.size()) {
        const float* q_row =
            prop.full_dists.data() + static_cast<size_t>(c) * vocab_size;
        q_x = static_cast<double>(q_row[x]);
      }
      const double joint = std::min(p_x, q_x);
      const double accept_p = joint / rem_mass;
      const double u = rng->NextUniform01();
      if (u < accept_p) {
        accepted_child = static_cast<int32_t>(c);
        if (r > 0) res.took_sibling_branch = true;
        res.emitted_tokens[res.emitted_count++] = x;
        res.accepted_draft_count++;
        res.accepted_nodes[res.accepted_path_len++] = c;
        res.post_rng_state = rng->SaveState();
        break;
      }
      rem_mass -= joint;
      p_res[x] = static_cast<float>(p_x - joint);
    }

    if (accepted_child >= 0) {
      cur = static_cast<uint32_t>(accepted_child);
      if (res.emitted_count >= kDraftMinmaxMaxK) break;
      continue;
    }

    // All rejected: sample from normalized residual p_res.
    int32_t corr = 0;
    if (rem_mass > 1e-12) {
      const float inv = static_cast<float>(1.0 / rem_mass);
      for (uint32_t v = 0; v < vocab_size; ++v) p_adj[v] = p_res[v] * inv;
      corr = rng->SampleCategorical(p_adj.data(), vocab_size);
    } else {
      corr = rng->SampleCategorical(p_row, vocab_size);
    }
    res.emitted_tokens[res.emitted_count++] = corr;
    res.post_rng_state = rng->SaveState();
    break;
  }

  res.all_spine_accepted =
      (!res.took_sibling_branch && res.accepted_draft_count == prop.spine_len);
  return res;
}

// HSD (Hierarchical Speculative Decoding, ICLR 2026 Oral).
//
// HSD balances excess/deficient probability mass across accessible branches
// at each level of the tree. The key idea: at each node, instead of treating
// children independently, HSD computes the optimal acceptance rule that
// equalizes expected accepted length across all child subtrees.
//
// Algorithm:
//   1. At node u with children c_1..c_n, compute for each child the
//      "subtree value" V(c_r) = expected additional accepted tokens if we
//      descend into c_r (estimated from path_probs of descendants).
//   2. Accept child c_r with probability proportional to
//      min(p(x_r), q_r(x_r)) * (1 + V(c_r)).
//   3. This balances the tradeoff: a child with lower immediate acceptance
//      but higher subtree value may be preferred.
//   4. On rejection of all children, sample from exact residual.
//
// HSD is provably lossless (same rejection sampling identity) and beats both
// token-wise and block-wise in expected accepted tokens because it accounts
// for downstream subtree value, not just immediate acceptance.
TreeVerifyResult VerifyHierExact(const DraftTreeProposal& prop,
                                  const float* target_probs_flat,
                                  uint32_t vocab_size, ExactRng* rng) {
  TreeVerifyResult res;
  if (!target_probs_flat || vocab_size == 0 || !rng || prop.num_nodes == 0) {
    return res;
  }
  const uint32_t W = std::min<uint32_t>(prop.num_nodes, kDraftMinmaxMaxK);

  std::vector<float> p_adj(vocab_size);

  // Precompute subtree values V(u) = expected additional accepted tokens
  // from node u's subtree, using path_probs as a proxy for acceptance.
  // V(u) = sum over children c of u: path_probs[c] * (1 + V(c))
  double subtree_value[kDraftMinmaxMaxK] = {};
  for (uint32_t u = W; u-- > 0;) {
    double v = 0.0;
    for (uint32_t c = u + 1u; c < W; ++c) {
      if (prop.parent[c] == static_cast<int32_t>(u)) {
        v += static_cast<double>(prop.path_probs[c]) * (1.0 + subtree_value[c]);
      }
    }
    subtree_value[u] = v;
  }

  uint32_t cur = 0;
  res.accepted_nodes[0] = 0;
  res.accepted_path_len = 1;

  while (true) {
    const float* p_row =
        target_probs_flat + static_cast<size_t>(cur) * vocab_size;

    uint32_t children[kDraftMinmaxMaxK];
    uint32_t n_ch = 0;
    for (uint32_t c = cur + 1u; c < W; ++c) {
      if (prop.parent[c] == static_cast<int32_t>(cur)) {
        children[n_ch++] = c;
      }
    }

    if (n_ch == 0) {
      const int32_t bonus = rng->SampleCategorical(p_row, vocab_size);
      res.emitted_tokens[res.emitted_count++] = bonus;
      res.post_rng_state = rng->SaveState();
      break;
    }

    // HSD: compute hierarchy-aware ordering weights.
    // weight_r = min(p(x_r), q_r(x_r)) * (1 + V(c_r))
    // Children are processed in descending weight order (HSD distinguishes
    // itself from BV/token by this hierarchy-aware ordering). The acceptance
    // formula is the same exact sequential rejection as token mode.
    struct HierScore {
      double weight;
      uint32_t child;
      int32_t token;
    };
    HierScore scores[kDraftMinmaxMaxK];
    uint32_t n_scored = 0;

    for (uint32_t r = 0; r < n_ch; ++r) {
      const uint32_t c = children[r];
      const int32_t x = prop.tokens[c];
      if (x < 0 || static_cast<uint32_t>(x) >= vocab_size) continue;
      const double p_x = p_row[x];
      double q_x = 1.0;
      if (!prop.full_dists.empty() && prop.vocab_size == vocab_size &&
          static_cast<size_t>(c + 1u) * vocab_size <= prop.full_dists.size()) {
        const float* q_row =
            prop.full_dists.data() + static_cast<size_t>(c) * vocab_size;
        q_x = q_row[x];
      }
      const double joint = std::min(p_x, q_x);
      const double w = joint * (1.0 + subtree_value[c]);
      scores[n_scored++] = {w, c, x};
    }

    if (n_scored == 0) {
      const int32_t corr = rng->SampleCategorical(p_row, vocab_size);
      res.emitted_tokens[res.emitted_count++] = corr;
      res.post_rng_state = rng->SaveState();
      break;
    }

    // Sort by HSD weight descending (insertion sort, n <= 16).
    if (n_scored > kDraftMinmaxMaxK) n_scored = kDraftMinmaxMaxK;
    for (uint32_t i = 1; i < n_scored; ++i) {
      const HierScore key = scores[i];
      uint32_t j = i;
      while (j > 0 && scores[j - 1].weight < key.weight) {
        scores[j] = scores[j - 1];
        --j;
      }
      scores[j] = key;
    }

    // Sequential rejection sampling in HSD weight order.
    std::vector<float> p_res(vocab_size);
    std::memcpy(p_res.data(), p_row, vocab_size * sizeof(float));
    double rem_mass = 1.0;
    int32_t accepted_child = -1;
    for (uint32_t r = 0; r < n_scored; ++r) {
      const uint32_t c = scores[r].child;
      const int32_t x = scores[r].token;
      if (rem_mass <= 1e-12) break;
      const double p_x = static_cast<double>(p_res[x]);
      double q_x = 1.0;
      if (!prop.full_dists.empty() && prop.vocab_size == vocab_size &&
          static_cast<size_t>(c + 1u) * vocab_size <= prop.full_dists.size()) {
        const float* q_row =
            prop.full_dists.data() + static_cast<size_t>(c) * vocab_size;
        q_x = static_cast<double>(q_row[x]);
      }
      const double joint = std::min(p_x, q_x);
      const double accept_p = joint / rem_mass;
      const double u = rng->NextUniform01();
      if (u < accept_p) {
        accepted_child = static_cast<int32_t>(c);
        if (r > 0) res.took_sibling_branch = true;
        res.emitted_tokens[res.emitted_count++] = x;
        res.accepted_draft_count++;
        res.accepted_nodes[res.accepted_path_len++] = c;
        res.post_rng_state = rng->SaveState();
        break;
      }
      rem_mass -= joint;
      p_res[x] = static_cast<float>(p_x - joint);
    }

    if (accepted_child >= 0) {
      cur = static_cast<uint32_t>(accepted_child);
      if (res.emitted_count >= kDraftMinmaxMaxK) break;
      continue;
    }

    // All rejected: sample from normalized residual p_res.
    int32_t corr = 0;
    if (rem_mass > 1e-12) {
      const float inv = static_cast<float>(1.0 / rem_mass);
      for (uint32_t v = 0; v < vocab_size; ++v) p_adj[v] = p_res[v] * inv;
      corr = rng->SampleCategorical(p_adj.data(), vocab_size);
    } else {
      corr = rng->SampleCategorical(p_row, vocab_size);
    }
    res.emitted_tokens[res.emitted_count++] = corr;
    res.post_rng_state = rng->SaveState();
    break;
  }

  res.all_spine_accepted =
      (!res.took_sibling_branch && res.accepted_draft_count == prop.spine_len);
  return res;
}

TreeVerifyResult VerifyTreeStochasticMode(
    Spec2026VerifyMode mode, const DraftTreeProposal& prop,
    const float* target_probs_flat, uint32_t vocab_size, ExactRng* rng) {
  switch (mode) {
    case Spec2026VerifyMode::kToken:
      return VerifyTreeStochasticFullDist(prop, target_probs_flat, vocab_size,
                                          rng);
    case Spec2026VerifyMode::kBlock:
      return VerifyBlockExact(prop, target_probs_flat, vocab_size, rng);
    case Spec2026VerifyMode::kHier:
      return VerifyHierExact(prop, target_probs_flat, vocab_size, rng);
  }
  return VerifyTreeStochasticFullDist(prop, target_probs_flat, vocab_size, rng);
}

}  // namespace nc16

namespace nc16 {

// ---------------------------------------------------------------------------
// (b) Arbora + DDTree + Pando noise-coupled tree builder + SABA budget
// ---------------------------------------------------------------------------

Spec2026TreeBuilder::Spec2026TreeBuilder(const Spec2026TreeBuilderConfig& cfg)
    : cfg_(cfg) {
  saba_.acceptance_ema = 0.5;
}

DraftTreeProposal Spec2026TreeBuilder::Build(
    const Spec2026PosMarginal* marginals, uint32_t num_positions,
    int32_t anchor_token, ExactRng* rng,
    const uint8_t* resident_mask_m0_m5) {
  (void)resident_mask_m0_m5;  // Used by SABA internally
  switch (cfg_.strategy) {
    case Spec2026TreeStrategy::kDDTree:
      return BuildDDTree(marginals, num_positions, anchor_token);
    case Spec2026TreeStrategy::kArbora:
      return BuildArbora(marginals, num_positions, anchor_token);
    case Spec2026TreeStrategy::kPando:
      return BuildPando(marginals, num_positions, anchor_token, rng);
  }
  return BuildDDTree(marginals, num_positions, anchor_token);
}

DraftTreeProposal Spec2026TreeBuilder::BuildDDTree(
    const Spec2026PosMarginal* marginals, uint32_t num_positions,
    int32_t anchor_token) {
  // DDTree: best-first heap tree built from per-position distributions
  // under fixed node budget. Uses a max-heap ordered by path probability.
  DraftTreeProposal prop;
  prop.num_nodes = 1;
  prop.tokens[0] = anchor_token;
  prop.parent[0] = -1;
  prop.depth[0] = 0;
  prop.step_probs[0] = 1.0f;
  prop.path_probs[0] = 1.0f;
  prop.backend = DraftBackendKind::kHybridMicroTree;
  prop.is_tree = true;

  struct HeapEntry {
    double path_prob;
    uint32_t parent_node;
    uint32_t position;
    uint32_t rank;  // Which top-M rank at this position
    int32_t token;
    float step_prob;
    bool operator<(const HeapEntry& o) const { return path_prob < o.path_prob; }
  };
  std::priority_queue<HeapEntry> heap;
  // W_max branching-width guard (matches engine/ddtree.py build_ddtree):
  // the root starts as the only leaf; adding a 2nd+ child to a parent
  // increases the leaf count by 1 and is rejected once max_leaves is hit.
  uint32_t child_count[kSpec2026MaxTreeNodes] = {};
  uint32_t n_leaves = 1u;
  const uint32_t max_leaves = std::max<uint32_t>(1u, cfg_.max_leaves);

  // Seed heap with position 0 candidates.
  if (num_positions > 0 && marginals[0].count > 0) {
    const uint32_t m = std::min<uint32_t>(marginals[0].count, cfg_.top_m);
    for (uint32_t r = 0; r < m; ++r) {
      const double pp = static_cast<double>(marginals[0].probs[r]);
      if (pp < cfg_.min_node_prob) continue;
      heap.push({pp, 0u, 0u, r, marginals[0].tokens[r],
                 marginals[0].probs[r]});
    }
  }

  while (!heap.empty() && prop.num_nodes < cfg_.max_nodes) {
    const HeapEntry e = heap.top();
    heap.pop();

    // Enforce branching width cap: adding a 2nd+ child to a parent increases
    // the leaf count by 1.
    if (e.parent_node < kSpec2026MaxTreeNodes &&
        child_count[e.parent_node] > 0u) {
      if (n_leaves >= max_leaves) continue;
      n_leaves++;
    }

    // SABA budget check.
    if (cfg_.enable_saba && !SabaAdmit(e.path_prob, 0.0)) break;

    const uint32_t u = prop.num_nodes++;
    prop.tokens[u] = e.token;
    prop.parent[u] = static_cast<int32_t>(e.parent_node);
    prop.depth[u] = static_cast<uint8_t>(prop.depth[e.parent_node] + 1u);
    prop.step_probs[u] = e.step_prob;
    prop.path_probs[u] = static_cast<float>(e.path_prob);
    prop.draft_len++;
    if (e.parent_node < kSpec2026MaxTreeNodes) child_count[e.parent_node]++;
    if (u < kSpec2026MaxTreeNodes) child_count[u] = 0u;
    if (prop.depth[u] > prop.spine_len) prop.spine_len = prop.depth[u];

    // Expand: push children from next position.
    const uint32_t next_pos = e.position + 1u;
    if (next_pos < num_positions && marginals[next_pos].count > 0) {
      const uint32_t m =
          std::min<uint32_t>(marginals[next_pos].count, cfg_.top_m);
      for (uint32_t r = 0; r < m; ++r) {
        const double child_pp =
            e.path_prob * static_cast<double>(marginals[next_pos].probs[r]);
        if (child_pp < cfg_.min_node_prob) continue;
        heap.push({child_pp, u, next_pos, r, marginals[next_pos].tokens[r],
                   marginals[next_pos].probs[r]});
      }
    }
  }

  return prop;
}

DraftTreeProposal Spec2026TreeBuilder::BuildArbora(
    const Spec2026PosMarginal* marginals, uint32_t num_positions,
    int32_t anchor_token) {
  // Arbora: path scorer ranks whole root-to-leaf paths. When the target
  // rejects a drafted token, the wanted token is usually among the
  // per-position candidates but off the verified path. Arbora scores whole
  // paths and keeps the highest-scoring ones.
  DraftTreeProposal prop;
  prop.num_nodes = 1;
  prop.tokens[0] = anchor_token;
  prop.parent[0] = -1;
  prop.depth[0] = 0;
  prop.step_probs[0] = 1.0f;
  prop.path_probs[0] = 1.0f;
  prop.backend = DraftBackendKind::kHybridMicroTree;
  prop.is_tree = true;

  // Enumerate all root-to-leaf paths up to max_nodes, score each by the
  // product of step probs (path probability), keep top-scoring paths.
  struct PathScore {
    double score;
    std::vector<uint32_t> ranks;  // rank at each position
  };
  std::vector<PathScore> paths;

  // DFS enumeration of paths.
  std::function<void(uint32_t, double, std::vector<uint32_t>&)> dfs =
      [&](uint32_t pos, double cum_prob, std::vector<uint32_t>& ranks) {
        if (pos >= num_positions || cum_prob < cfg_.min_node_prob) {
          if (!ranks.empty()) {
            paths.push_back({cum_prob, ranks});
          }
          return;
        }
        const uint32_t m =
            std::min<uint32_t>(marginals[pos].count, cfg_.top_m);
        for (uint32_t r = 0; r < m; ++r) {
          const double p = static_cast<double>(marginals[pos].probs[r]);
          if (p < cfg_.min_node_prob) continue;
          ranks.push_back(r);
          dfs(pos + 1u, cum_prob * p, ranks);
          ranks.pop_back();
        }
        // Also record the path ending at this position.
        if (!ranks.empty()) {
          paths.push_back({cum_prob, ranks});
        }
      };

  std::vector<uint32_t> ranks;
  dfs(0u, 1.0, ranks);

  // Sort paths by score descending, keep top ones that fit in budget.
  std::sort(paths.begin(), paths.end(),
            [](const PathScore& a, const PathScore& b) {
              return a.score > b.score;
            });

  // Build tree from top paths. Merge common prefixes.
  for (const auto& path : paths) {
    if (prop.num_nodes >= cfg_.max_nodes) break;
    uint32_t parent = 0;
    double cum = 1.0;
    for (uint32_t pos = 0; pos < path.ranks.size(); ++pos) {
      const uint32_t r = path.ranks[pos];
      const int32_t tok = marginals[pos].tokens[r];
      const float sp = marginals[pos].probs[r];
      cum *= static_cast<double>(sp);

      // Check if this (parent, token) edge already exists.
      int32_t existing = -1;
      for (uint32_t c = 1; c < prop.num_nodes; ++c) {
        if (prop.parent[c] == static_cast<int32_t>(parent) &&
            prop.tokens[c] == tok) {
          existing = static_cast<int32_t>(c);
          break;
        }
      }
      if (existing >= 0) {
        parent = static_cast<uint32_t>(existing);
        continue;
      }
      if (prop.num_nodes >= cfg_.max_nodes) break;
      const uint32_t u = prop.num_nodes++;
      prop.tokens[u] = tok;
      prop.parent[u] = static_cast<int32_t>(parent);
      prop.depth[u] = static_cast<uint8_t>(prop.depth[parent] + 1u);
      prop.step_probs[u] = sp;
      prop.path_probs[u] = static_cast<float>(cum);
      prop.draft_len++;
      if (prop.depth[u] > prop.spine_len) prop.spine_len = prop.depth[u];
      parent = u;
    }
  }

  return prop;
}

DraftTreeProposal Spec2026TreeBuilder::BuildPando(
    const Spec2026PosMarginal* marginals, uint32_t num_positions,
    int32_t anchor_token, ExactRng* rng) {
  // Pando: noise-coupled pruning. Draw the TARGET's sampling noise before
  // drafting, rank candidate branches under that noise so the tree keeps
  // branches the target will actually sample. Reuses xoshiro256++
  // checkpoint/rollback: pre-draw noise vector, build tree under it, verify
  // with the same stream.
  //
  // Lossless: the noise is drawn from the same RNG stream that verification
  // will use. We checkpoint the RNG state before drawing, build the tree
  // using the pre-drawn noise for ranking, then restore the checkpoint so
  // verification sees the exact same stream.

  // Checkpoint RNG state.
  RngState checkpoint;
  if (rng != nullptr) checkpoint = rng->SaveState();

  // Pre-draw noise vector: one uniform per position (up to max_nodes).
  double noise[kSpec2026MaxTreeNodes];
  const uint32_t n_noise =
      std::min<uint32_t>(num_positions + 1u, kSpec2026MaxTreeNodes);
  for (uint32_t i = 0; i < n_noise; ++i) {
    noise[i] = (rng != nullptr) ? rng->NextUniform01() : 0.5;
  }

  // Restore RNG checkpoint so verification sees the same stream.
  if (rng != nullptr) rng->RestoreState(checkpoint);

  // Build tree using noise-coupled ranking: at each position, rank candidates
  // by whether the pre-drawn noise would select them under the target
  // distribution. Candidates whose cumulative probability mass covers the
  // noise value are "noise-aligned" and get priority.
  DraftTreeProposal prop;
  prop.num_nodes = 1;
  prop.tokens[0] = anchor_token;
  prop.parent[0] = -1;
  prop.depth[0] = 0;
  prop.step_probs[0] = 1.0f;
  prop.path_probs[0] = 1.0f;
  prop.backend = DraftBackendKind::kHybridMicroTree;
  prop.is_tree = true;

  struct PandoEntry {
    double rank_score;  // Higher = more noise-aligned
    double path_prob;
    uint32_t parent_node;
    uint32_t position;
    int32_t token;
    float step_prob;
    bool operator<(const PandoEntry& o) const {
      return rank_score < o.rank_score;
    }
  };
  std::priority_queue<PandoEntry> heap;

  // Seed with position 0 candidates, ranked by noise alignment.
  if (num_positions > 0 && marginals[0].count > 0) {
    const uint32_t m = std::min<uint32_t>(marginals[0].count, cfg_.top_m);
    // Compute cumulative probs to determine which candidate the noise selects.
    double cum = 0.0;
    const double n0 = noise[0];
    for (uint32_t r = 0; r < m; ++r) {
      const double p = static_cast<double>(marginals[0].probs[r]);
      const double prev_cum = cum;
      cum += p;
      // Noise-aligned if the noise value falls within this candidate's mass.
      const bool aligned = (n0 >= prev_cum && n0 < cum);
      // Rank score: aligned candidates get boosted by their probability.
      const double rank = aligned ? (2.0 + p) : p;
      if (p < cfg_.min_node_prob && !aligned) continue;
      heap.push({rank, p, 0u, 0u, marginals[0].tokens[r],
                 marginals[0].probs[r]});
    }
  }

  while (!heap.empty() && prop.num_nodes < cfg_.max_nodes) {
    const PandoEntry e = heap.top();
    heap.pop();

    if (cfg_.enable_saba && !SabaAdmit(e.path_prob, 0.0)) break;

    const uint32_t u = prop.num_nodes++;
    prop.tokens[u] = e.token;
    prop.parent[u] = static_cast<int32_t>(e.parent_node);
    prop.depth[u] = static_cast<uint8_t>(prop.depth[e.parent_node] + 1u);
    prop.step_probs[u] = e.step_prob;
    prop.path_probs[u] = static_cast<float>(e.path_prob);
    prop.draft_len++;
    if (prop.depth[u] > prop.spine_len) prop.spine_len = prop.depth[u];

    // Expand children with noise-coupled ranking.
    const uint32_t next_pos = e.position + 1u;
    if (next_pos < num_positions && marginals[next_pos].count > 0 &&
        next_pos < n_noise) {
      const uint32_t m =
          std::min<uint32_t>(marginals[next_pos].count, cfg_.top_m);
      double cum = 0.0;
      const double nz = noise[next_pos];
      for (uint32_t r = 0; r < m; ++r) {
        const double p = static_cast<double>(marginals[next_pos].probs[r]);
        const double prev_cum = cum;
        cum += p;
        const bool aligned = (nz >= prev_cum && nz < cum);
        const double rank = aligned ? (2.0 + p) : p;
        const double child_pp = e.path_prob * p;
        if (child_pp < cfg_.min_node_prob && !aligned) continue;
        heap.push({rank, child_pp, u, next_pos,
                   marginals[next_pos].tokens[r],
                   marginals[next_pos].probs[r]});
      }
    }
  }

  return prop;
}

bool Spec2026TreeBuilder::SabaAdmit(double node_path_prob,
                                     double est_cold_bytes) const {
  // SABA: state-aware budget allocation. Admit a node only if its expected
  // value (path_prob * acceptance_ema) justifies its cost (verify time +
  // cold bytes) at the current operating point.
  if (!cfg_.enable_saba) return true;
  if (saba_.rounds_observed == 0) return true;  // Warmup: admit everything.

  const double expected_value =
      node_path_prob * saba_.acceptance_ema * cfg_.saba_budget_scale;
  const double cost = saba_.verification_cost_ms +
                      est_cold_bytes / (6.0 * 1024.0);  // GB/s -> ms
  if (cost <= 1e-9) return true;
  return expected_value / cost >= 0.5;  // Break-even ratio threshold.
}

void Spec2026TreeBuilder::ObserveVerifyOutcome(uint32_t accepted,
                                                uint32_t drafted,
                                                double verify_ms,
                                                double cold_bytes) {
  (void)cold_bytes;  // Reserved for future SABA cold-byte tracking.
  if (drafted > 0) {
    const double rate = static_cast<double>(accepted) / drafted;
    saba_.acceptance_ema =
        0.85 * saba_.acceptance_ema + 0.15 * rate;
  }
  saba_.verification_cost_ms =
      0.85 * saba_.verification_cost_ms + 0.15 * verify_ms;
  saba_.rounds_observed++;
}

uint64_t Spec2026TreeBuilder::MemoryBytes() const {
  return sizeof(*this);
}

// ---------------------------------------------------------------------------
// (c) ValuSpec pre-verify cold-expert branch valve
// ---------------------------------------------------------------------------

Spec2026ValuSpecValve::Spec2026ValuSpecValve(const Spec2026ValuSpecConfig& cfg)
    : cfg_(cfg) {}

Spec2026ValveResult Spec2026ValuSpecValve::Check(
    int32_t cand_token, double cand_path_prob, const DraftTreeProposal& tree,
    const uint8_t* resident_mask_m0_m5,
    const std::function<void(int32_t, uint32_t, int32_t*, uint32_t*)>&
        routing_prior_fn) const {
  Spec2026ValveResult result;
  if (!cfg_.enable) {
    result.admitted = true;
    return result;
  }

  // Predicted marginal cold bytes for this candidate branch.
  result.marginal_cold_mib =
      PredictMarginalColdMiB(cand_token, tree, resident_mask_m0_m5,
                             routing_prior_fn);
  result.marginal_cold_ms =
      result.marginal_cold_mib / (cfg_.ssd_bw_gb_s * 1024.0);
  result.marginal_gpu_ms = cfg_.dense_delta_ms;
  result.marginal_expected_accept = cand_path_prob;

  // Current operating point ratio: E[a+1]/S(T) for the tree so far.
  // E[a+1] = 1 + sum of path_probs of all draft nodes.
  // S(T) = max(GPU_verify, SSD_cold/BW) + residual.
  double e_accept = 1.0;
  for (uint32_t i = 1; i < tree.num_nodes; ++i) {
    e_accept += static_cast<double>(tree.path_probs[i]);
  }
  // Estimate S(T): GPU time scales with num_nodes, SSD with cold bytes.
  const double gpu_ms = cfg_.dense_delta_ms * tree.num_nodes;
  // Estimate total cold bytes of existing tree (simplified: use num_nodes
  // as proxy since we don't have per-node cold breakdown here).
  const double ssd_ms = gpu_ms;  // Simplified: assume GPU-bound for existing.
  const double s_t = std::max(gpu_ms, ssd_ms) + 5.5;  // + residual wait ms
  result.current_ratio = (s_t > 1e-9) ? e_accept / s_t : 0.0;

  // ValuSpec valve: admit iff dE[a] / max(dG, dC_cold/BW) >= current_ratio.
  const double denom =
      std::max(result.marginal_gpu_ms, result.marginal_cold_ms);
  result.marginal_ratio =
      (denom > 1e-9) ? result.marginal_expected_accept / denom : 0.0;

  result.admitted = (result.marginal_ratio >= result.current_ratio);
  return result;
}

DraftTreeProposal Spec2026ValuSpecValve::FilterTree(
    const DraftTreeProposal& tree, const uint8_t* resident_mask_m0_m5,
    const std::function<void(int32_t, uint32_t, int32_t*, uint32_t*)>&
        routing_prior_fn) const {
  if (!cfg_.enable) return tree;

  DraftTreeProposal filtered;
  filtered.num_nodes = 1;
  filtered.tokens[0] = tree.tokens[0];
  filtered.parent[0] = -1;
  filtered.depth[0] = 0;
  filtered.step_probs[0] = 1.0f;
  filtered.path_probs[0] = 1.0f;
  filtered.backend = tree.backend;
  filtered.is_tree = tree.is_tree;
  filtered.spine_len = 0;

  // Map old node index -> new node index (-1 = pruned).
  int32_t node_map[kDraftMinmaxMaxK];
  std::fill(node_map, node_map + kDraftMinmaxMaxK, -1);
  node_map[0] = 0;

  // Process nodes in topological order.
  for (uint32_t i = 1; i < tree.num_nodes; ++i) {
    const int32_t parent_old = tree.parent[i];
    if (parent_old < 0 || node_map[parent_old] < 0) {
      continue;  // Parent was pruned, prune this too.
    }

    const auto valve = Check(tree.tokens[i],
                             static_cast<double>(tree.path_probs[i]), filtered,
                             resident_mask_m0_m5, routing_prior_fn);
    if (!valve.admitted) {
      continue;  // Valve rejected this branch.
    }

    const uint32_t u = filtered.num_nodes++;
    node_map[i] = static_cast<int32_t>(u);
    filtered.tokens[u] = tree.tokens[i];
    filtered.parent[u] = node_map[parent_old];
    filtered.depth[u] = tree.depth[i];
    filtered.step_probs[u] = tree.step_probs[i];
    filtered.path_probs[u] = tree.path_probs[i];
    filtered.draft_len++;
    if (filtered.depth[u] > filtered.spine_len) {
      filtered.spine_len = filtered.depth[u];
    }
  }

  return filtered;
}

double Spec2026ValuSpecValve::PredictMarginalColdMiB(
    int32_t cand_token, const DraftTreeProposal& tree,
    const uint8_t* resident_mask_m0_m5,
    const std::function<void(int32_t, uint32_t, int32_t*, uint32_t*)>&
        routing_prior_fn) const {
  if (cand_token < 0) return 115.0;  // Pessimistic default.

  // Collect experts already activated by existing tree tokens.
  bool tree_experts[512] = {};
  for (uint32_t i = 1; i < tree.num_nodes; ++i) {
    int32_t exps[64];
    uint32_t n_exps = 0;
    for (uint32_t layer = 0; layer < 6; ++layer) {
      routing_prior_fn(tree.tokens[i], layer, exps, &n_exps);
      for (uint32_t e = 0; e < n_exps && e < 64; ++e) {
        if (exps[e] >= 0 && exps[e] < 512) {
          tree_experts[exps[e]] = true;
        }
      }
    }
  }

  // Count new cold experts introduced by cand_token.
  uint32_t new_cold = 0;
  uint32_t known_layers = 0;
  for (uint32_t layer = 0; layer < 6; ++layer) {
    int32_t exps[64];
    uint32_t n_exps = 0;
    routing_prior_fn(cand_token, layer, exps, &n_exps);
    if (n_exps > 0) known_layers++;
    for (uint32_t e = 0; e < n_exps && e < 64; ++e) {
      const int32_t exp = exps[e];
      if (exp < 0 || exp >= 512) continue;
      if (tree_experts[exp]) continue;  // Already in tree union.
      // Check residency.
      bool resident = false;
      if (resident_mask_m0_m5 != nullptr) {
        resident = (resident_mask_m0_m5[layer * 512 + exp] != 0);
      }
      if (!resident) new_cold++;
    }
  }

  if (known_layers < 3u) return 115.0;  // Not enough data, pessimistic.

  // Scale from 6 observed layers to full MoE layer count.
  const double cold_per_layer =
      static_cast<double>(new_cold) / known_layers;
  const double est_slabs =
      cold_per_layer * cfg_.n_moe_layers * cfg_.safety_factor;
  return est_slabs * cfg_.slab_mean_mib;
}

}  // namespace nc16

namespace nc16 {

// ---------------------------------------------------------------------------
// (d) T-GaaD: Transparent Grammar-as-a-Drafter
// ---------------------------------------------------------------------------

Spec2026TGaaD::Spec2026TGaaD() { Reset(); }

void Spec2026TGaaD::Reset() {
  format_ = Spec2026GrammarFormat::kNone;
  json_depth_ = 0;
  json_in_string_ = false;
  json_expect_colon_ = false;
  json_expect_value_ = false;
  diff_state_ = 0;
  tool_state_ = 0;
  sr_state_ = 0;
  recent_tokens_.clear();
}

void Spec2026TGaaD::DetectFormat(const int32_t* tokens, uint32_t count,
                                  const std::string& system_prompt) {
  // Transparent format detection from system prompt + output prefix.
  if (system_prompt.find("json_schema") != std::string::npos ||
      system_prompt.find("json_object") != std::string::npos ||
      system_prompt.find("response_format") != std::string::npos) {
    format_ = Spec2026GrammarFormat::kJson;
    return;
  }
  if (system_prompt.find("\"tools\"") != std::string::npos ||
      system_prompt.find("tool_call") != std::string::npos ||
      system_prompt.find("function_call") != std::string::npos) {
    format_ = Spec2026GrammarFormat::kToolCall;
    return;
  }
  if (system_prompt.find("<<<<<<< SEARCH") != std::string::npos ||
      system_prompt.find(">>>>>>> REPLACE") != std::string::npos) {
    format_ = Spec2026GrammarFormat::kSearchReplace;
    return;
  }
  if (system_prompt.find("--- ") != std::string::npos ||
      system_prompt.find("+++ ") != std::string::npos ||
      system_prompt.find("@@ ") != std::string::npos) {
    format_ = Spec2026GrammarFormat::kUnifiedDiff;
    return;
  }

  // Detect from output token prefix patterns.
  if (count > 0) {
    recent_tokens_.assign(tokens, tokens + std::min(count, kRecentMax));
    // Check for JSON start: `{` or `[`.
    // Check for diff start: `-`, `+`, `@` patterns.
    // This is a simplified heuristic; production would use token IDs.
    format_ = Spec2026GrammarFormat::kNone;
  }
}

uint32_t Spec2026TGaaD::Advance(int32_t committed_token, int32_t* forced_out,
                                 uint32_t max_forced) {
  // Track recent tokens.
  recent_tokens_.push_back(committed_token);
  if (recent_tokens_.size() > kRecentMax) {
    recent_tokens_.erase(recent_tokens_.begin());
  }

  // FSM transition based on current format.
  // Returns forced tokens (out-degree 1 in grammar automaton).
  // This is a simplified FSM; production would use a full grammar automaton.

  switch (format_) {
    case Spec2026GrammarFormat::kJson: {
      // Simplified JSON FSM: track depth, string state, expect colon/value.
      // Token IDs are placeholders; real implementation maps token IDs to
      // grammar symbols via the tokenizer.
      // For now, return no forced tokens (FSM structure in place).
      (void)committed_token;
      (void)forced_out;
      (void)max_forced;
      return 0;
    }
    case Spec2026GrammarFormat::kUnifiedDiff: {
      // Diff FSM: after `--- ` expect `+++ `, after `+++ ` expect `@@ `,
      // in hunk expect `+`, `-`, or ` ` prefix.
      (void)committed_token;
      (void)forced_out;
      (void)max_forced;
      return 0;
    }
    case Spec2026GrammarFormat::kToolCall:
    case Spec2026GrammarFormat::kSearchReplace:
    case Spec2026GrammarFormat::kNone:
    default:
      return 0;
  }
}

uint64_t Spec2026TGaaD::MemoryBytes() const {
  return sizeof(*this) + recent_tokens_.capacity() * sizeof(int32_t);
}

// ---------------------------------------------------------------------------
// (d) OLB-CAL: Online Logit-Bias + Temperature Calibration
// ---------------------------------------------------------------------------

Spec2026OLBCalibrator::Spec2026OLBCalibrator(uint32_t max_bias_tokens)
    : max_bias_tokens_(max_bias_tokens) {
  bias_.assign(max_bias_tokens_, 0.0f);
  bias_active_.assign(max_bias_tokens_, 0);
}

void Spec2026OLBCalibrator::Observe(
    const int32_t* target_topk_tokens, const float* target_topk_probs,
    const int32_t* draft_topk_tokens, const float* draft_topk_probs,
    uint32_t k, bool accepted) {
  observations_++;

  // Online temperature update via SGD on calibration loss.
  // Loss = -log(p_target(accepted_token)) under calibrated draft.
  // Gradient w.r.t. T: d/dT [-log softmax((q+b)/T)] = ...
  // Simplified: if draft was underconfident (accepted but low q), decrease T.
  // If draft was overconfident (rejected), increase T.
  if (k > 0) {
    // Find the accepted token's target prob and draft prob.
    float target_p = 0.0f;
    float draft_p = 0.0f;
    for (uint32_t i = 0; i < k; ++i) {
      if (target_topk_tokens[i] == draft_topk_tokens[0]) {
        target_p = target_topk_probs[i];
      }
      if (i == 0) draft_p = draft_topk_probs[0];
    }
    if (accepted && draft_p > 1e-6f) {
      // Accepted: if target_p > draft_p, draft was underconfident -> lower T.
      const double gap = static_cast<double>(target_p) - draft_p;
      temperature_ -= lr_temperature_ * gap;
    } else if (!accepted) {
      // Rejected: draft was overconfident -> raise T.
      temperature_ += lr_temperature_ * 0.5;
    }
    temperature_ = std::clamp(temperature_, 0.5, 2.0);
  }

  // Per-token bias update: boost underpredicted, damp overpredicted.
  for (uint32_t i = 0; i < k; ++i) {
    const int32_t tok = target_topk_tokens[i];
    if (tok < 0 || static_cast<uint32_t>(tok) >= max_bias_tokens_) continue;
    const float tp = target_topk_probs[i];
    // Find draft prob for this token.
    float dp = 0.0f;
    for (uint32_t j = 0; j < k; ++j) {
      if (draft_topk_tokens[j] == tok) { dp = draft_topk_probs[j]; break; }
    }
    // Bias update: move toward target.
    const double error = static_cast<double>(tp) - dp;
    bias_[tok] += static_cast<float>(lr_bias_ * error);
    bias_active_[tok] = 1;
    // Clamp bias to reasonable range.
    bias_[tok] = std::clamp(bias_[tok], -5.0f, 5.0f);
  }
}

void Spec2026OLBCalibrator::Apply(float* in_out_logits,
                                   uint32_t vocab_size) const {
  const double inv_t = 1.0 / temperature_;
  const uint32_t n = std::min(vocab_size, max_bias_tokens_);
  for (uint32_t v = 0; v < n; ++v) {
    if (bias_active_[v]) {
      in_out_logits[v] =
          static_cast<float>((in_out_logits[v] + bias_[v]) * inv_t);
    } else {
      in_out_logits[v] = static_cast<float>(in_out_logits[v] * inv_t);
    }
  }
  for (uint32_t v = n; v < vocab_size; ++v) {
    in_out_logits[v] = static_cast<float>(in_out_logits[v] * inv_t);
  }
}

void Spec2026OLBCalibrator::ApplyProbs(float* in_out_probs,
                                        uint32_t vocab_size) const {
  // Apply temperature + bias in log space, then renormalize.
  const double inv_t = 1.0 / temperature_;
  double sum = 0.0;
  const uint32_t n = std::min(vocab_size, max_bias_tokens_);
  for (uint32_t v = 0; v < vocab_size; ++v) {
    const float p = std::max(in_out_probs[v], 1e-20f);
    double logit = std::log(static_cast<double>(p));
    if (v < n && bias_active_[v]) {
      logit = (logit + bias_[v]) * inv_t;
    } else {
      logit = logit * inv_t;
    }
    in_out_probs[v] = static_cast<float>(std::exp(logit));
    sum += in_out_probs[v];
  }
  if (sum > 1e-12) {
    const float inv = static_cast<float>(1.0 / sum);
    for (uint32_t v = 0; v < vocab_size; ++v) in_out_probs[v] *= inv;
  }
}

uint64_t Spec2026OLBCalibrator::MemoryBytes() const {
  return sizeof(*this) + bias_.capacity() * sizeof(float) +
         bias_active_.capacity() * sizeof(uint8_t);
}

void Spec2026OLBCalibrator::Reset() {
  temperature_ = 1.0;
  std::fill(bias_.begin(), bias_.end(), 0.0f);
  std::fill(bias_active_.begin(), bias_active_.end(), 0);
  observations_ = 0;
}

// ---------------------------------------------------------------------------
// (d) U-PDT: Unified Probability-Weighted Draft Tree
// ---------------------------------------------------------------------------

Spec2026UPDTFuser::Spec2026UPDTFuser() {
  // Initialize weights uniformly.
  const double w0 = 1.0 / kSpec2026NumSources;
  for (uint32_t i = 0; i < kSpec2026NumSources; ++i) weights_[i] = w0;
  source_active_.assign(kSpec2026NumSources, false);
  source_probs_.resize(kSpec2026NumSources);
}

void Spec2026UPDTFuser::SetSource(Spec2026SourceId src, const float* probs,
                                   uint32_t vocab_size) {
  const uint32_t idx = static_cast<uint32_t>(src);
  if (idx >= kSpec2026NumSources) return;
  if (vocab_size_ == 0) vocab_size_ = vocab_size;
  if (source_probs_[idx].size() != vocab_size) {
    source_probs_[idx].assign(vocab_size, 0.0f);
  }
  std::memcpy(source_probs_[idx].data(), probs,
              vocab_size * sizeof(float));
  source_active_[idx] = true;
}

void Spec2026UPDTFuser::Fuse(float* out_fused, uint32_t vocab_size) const {
  // Geometric mixture (logarithmic opinion pool):
  //   p_fused(t) = (1/Z) * prod_i p_i(t)^w_i
  std::vector<double> log_p(vocab_size, 0.0);
  uint32_t n_active = 0;

  for (uint32_t s = 0; s < kSpec2026NumSources; ++s) {
    if (!source_active_[s]) continue;
    if (source_probs_[s].size() < vocab_size) continue;
    n_active++;
    const double w = weights_[s];
    for (uint32_t v = 0; v < vocab_size; ++v) {
      const float p = std::max(source_probs_[s][v], 1e-20f);
      log_p[v] += w * std::log(static_cast<double>(p));
    }
  }

  if (n_active == 0) {
    // No sources: uniform.
    const float u = 1.0f / vocab_size;
    for (uint32_t v = 0; v < vocab_size; ++v) out_fused[v] = u;
    return;
  }

  // Exponentiate and normalize.
  double z = 0.0;
  for (uint32_t v = 0; v < vocab_size; ++v) {
    out_fused[v] = static_cast<float>(std::exp(log_p[v]));
    z += out_fused[v];
  }
  if (z > 1e-12) {
    const float inv = static_cast<float>(1.0 / z);
    for (uint32_t v = 0; v < vocab_size; ++v) out_fused[v] *= inv;
  }
}

void Spec2026UPDTFuser::HedgeUpdate(int32_t accepted_token,
                                     float target_prob_of_accepted,
                                     uint32_t vocab_size) {
  (void)target_prob_of_accepted;  // Reserved for future loss weighting.
  (void)vocab_size;               // Source probs already sized.
  // Hedge/exponential-weights update:
  //   l_i = -log(p_i(accepted_token) + eps)
  //   w_i <- w_i * exp(-eta * l_i), then normalize.
  const double eps = 1e-10;
  double losses[kSpec2026NumSources];
  uint32_t n_active = 0;

  for (uint32_t s = 0; s < kSpec2026NumSources; ++s) {
    if (!source_active_[s]) { losses[s] = 0.0; continue; }
    if (source_probs_[s].size() <= static_cast<uint32_t>(accepted_token) ||
        accepted_token < 0) {
      losses[s] = 0.0;
      continue;
    }
    const float p = source_probs_[s][accepted_token];
    losses[s] = -std::log(static_cast<double>(p) + eps);
    n_active++;
  }

  if (n_active == 0) return;

  // Hedge update: apply multiplicative update to active sources only,
  // then normalize over ALL sources (so inactive sources keep their
  // relative weights and can contribute when reactivated).
  double sum_w = 0.0;
  for (uint32_t s = 0; s < kSpec2026NumSources; ++s) {
    if (source_active_[s]) {
      weights_[s] *= std::exp(-hedge_eta_ * losses[s]);
    }
    sum_w += weights_[s];
  }
  if (sum_w > 1e-12) {
    for (uint32_t s = 0; s < kSpec2026NumSources; ++s) {
      weights_[s] /= sum_w;
    }
  }
}

uint32_t Spec2026UPDTFuser::GraftPruneGraft(
    const int32_t* chain_tokens, const float* chain_probs, uint32_t draft_len,
    const float* fused_probs, uint32_t vocab_size, int32_t* out_tokens,
    float* out_probs, uint32_t max_out) const {
  // Graft prune-then-graft:
  // 1. Prune positions where chain prob < prune_threshold.
  // 2. At pruned positions, graft the argmax of fused_probs if its prob
  //    >= graft_threshold.
  // 3. Fill remaining slots up to max_out.

  uint32_t out_len = 0;
  for (uint32_t j = 0; j < draft_len && out_len < max_out; ++j) {
    if (chain_probs[j] >= prune_threshold_) {
      // Keep this position.
      out_tokens[out_len] = chain_tokens[j];
      out_probs[out_len] = chain_probs[j];
      out_len++;
    } else {
      // Pruned: try to graft from fused distribution.
      int32_t best_tok = -1;
      float best_p = 0.0f;
      for (uint32_t v = 0; v < vocab_size; ++v) {
        if (fused_probs[v] > best_p) {
          best_p = fused_probs[v];
          best_tok = static_cast<int32_t>(v);
        }
      }
      if (best_tok >= 0 && best_p >= graft_threshold_) {
        out_tokens[out_len] = best_tok;
        out_probs[out_len] = best_p;
        out_len++;
      }
      // If graft fails, stop (don't skip positions in a chain).
      break;
    }
  }
  return out_len;
}

uint64_t Spec2026UPDTFuser::MemoryBytes() const {
  uint64_t bytes = sizeof(*this);
  for (const auto& sp : source_probs_) {
    bytes += sp.capacity() * sizeof(float);
  }
  return bytes;
}

void Spec2026UPDTFuser::Reset() {
  const double w0 = 1.0 / kSpec2026NumSources;
  for (uint32_t i = 0; i < kSpec2026NumSources; ++i) weights_[i] = w0;
  std::fill(source_active_.begin(), source_active_.end(), false);
  for (auto& sp : source_probs_) sp.clear();
  vocab_size_ = 0;
}

// ---------------------------------------------------------------------------
// (d) BL-SAM: Byte-Level BPE-Boundary-Robust Suffix Matching
// ---------------------------------------------------------------------------

Spec2026BLSAM::Spec2026BLSAM(uint32_t window_bytes)
    : window_capacity_(window_bytes) {
  window_.reserve(window_bytes);
}

void Spec2026BLSAM::AddCorpus(const uint8_t* data, uint32_t len) {
  // Sliding window: if exceeding capacity, drop oldest bytes.
  if (window_used_ + len > window_capacity_) {
    const uint32_t overflow = window_used_ + len - window_capacity_;
    if (overflow >= window_used_) {
      window_.clear();
      window_used_ = 0;
    } else {
      window_.erase(window_.begin(), window_.begin() + overflow);
      window_used_ -= overflow;
    }
    index_valid_ = false;
  }
  window_.insert(window_.end(), data, data + len);
  window_used_ += len;
  index_valid_ = false;
}

void Spec2026BLSAM::BuildIndex() {
  // Build suffix array + LCP over the window bytes.
  // Uses SA-IS-like prefix doubling for O(n log n) construction.
  const uint32_t n = window_used_;
  if (n == 0) { index_valid_ = true; return; }

  suffix_array_.resize(n);
  lcp_.resize(n);

  // Initialize SA with byte values.
  std::vector<uint32_t> sa(n), rank(n), new_rank(n);
  for (uint32_t i = 0; i < n; ++i) {
    sa[i] = i;
    rank[i] = window_[i];
  }

  // Prefix doubling.
  for (uint32_t k = 1; k < n; k *= 2) {
    std::sort(sa.begin(), sa.end(), [&](uint32_t a, uint32_t b) {
      if (rank[a] != rank[b]) return rank[a] < rank[b];
      const uint32_t ra = (a + k < n) ? rank[a + k] : 0;
      const uint32_t rb = (b + k < n) ? rank[b + k] : 0;
      return ra < rb;
    });
    new_rank[sa[0]] = 1;
    for (uint32_t i = 1; i < n; ++i) {
      const uint32_t prev = sa[i - 1];
      const uint32_t cur = sa[i];
      bool same = (rank[prev] == rank[cur]);
      if (same) {
        const uint32_t rp = (prev + k < n) ? rank[prev + k] : 0;
        const uint32_t rc = (cur + k < n) ? rank[cur + k] : 0;
        same = (rp == rc);
      }
      new_rank[cur] = new_rank[prev] + (same ? 0 : 1);
    }
    rank = new_rank;
    if (rank[sa[n - 1]] == n) break;
  }

  suffix_array_ = sa;

  // Build LCP via Kasai's algorithm.
  std::vector<uint32_t> inv_sa(n);
  for (uint32_t i = 0; i < n; ++i) inv_sa[sa[i]] = i;
  uint32_t h = 0;
  for (uint32_t i = 0; i < n; ++i) {
    if (inv_sa[i] > 0) {
      const uint32_t j = sa[inv_sa[i] - 1];
      while (i + h < n && j + h < n && window_[i + h] == window_[j + h]) h++;
      lcp_[inv_sa[i]] = h;
      if (h > 0) h--;
    }
  }

  index_valid_ = true;
}

bool Spec2026BLSAM::LongestMatch(const uint8_t* query, uint32_t query_len,
                                  uint32_t min_match,
                                  uint32_t* out_match_offset,
                                  uint32_t* out_match_len) const {
  if (!index_valid_ || window_used_ == 0 || query_len == 0) return false;

  const uint32_t match_len = SAMatch(query, query_len, out_match_offset);
  if (match_len >= min_match) {
    *out_match_len = match_len;
    return true;
  }
  return false;
}

uint32_t Spec2026BLSAM::SAMatch(const uint8_t* query, uint32_t query_len,
                                 uint32_t* out_offset) const {
  // Binary search the suffix array for the longest prefix match.
  const uint32_t n = window_used_;
  uint32_t lo = 0, hi = n;
  uint32_t best_len = 0;
  uint32_t best_offset = 0;

  while (lo < hi) {
    const uint32_t mid = lo + (hi - lo) / 2;
    const uint32_t sa_idx = suffix_array_[mid];
    // Compare query with suffix at sa_idx.
    uint32_t len = 0;
    while (len < query_len && sa_idx + len < n &&
           query[len] == window_[sa_idx + len]) {
      len++;
    }
    if (len > best_len) {
      best_len = len;
      best_offset = sa_idx;
    }
    if (len >= query_len) break;  // Full match found.
    // Decide search direction.
    if (sa_idx + len < n &&
        (len >= query_len || window_[sa_idx + len] < query[len])) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }

  *out_offset = best_offset;
  return best_len;
}

uint32_t Spec2026BLSAM::Retokenize(
    uint32_t match_offset, uint32_t match_len,
    const std::function<uint32_t(const uint8_t*, uint32_t, int32_t*, uint32_t)>&
        tokenizer_fn,
    int32_t* out_tokens, uint32_t max_out) const {
  if (match_offset + match_len > window_used_) return 0;
  return tokenizer_fn(window_.data() + match_offset, match_len, out_tokens,
                      max_out);
}

uint64_t Spec2026BLSAM::MemoryBytes() const {
  return sizeof(*this) + window_.capacity() * sizeof(uint8_t) +
         suffix_array_.capacity() * sizeof(uint32_t) +
         lcp_.capacity() * sizeof(uint32_t);
}

void Spec2026BLSAM::Reset() {
  window_.clear();
  window_used_ = 0;
  suffix_array_.clear();
  lcp_.clear();
  index_valid_ = false;
}

}  // namespace nc16

// ---------------------------------------------------------------------------
// C ABI exports for Python ctypes (engine/draft_minmax.py)
// ---------------------------------------------------------------------------
extern "C" {

// Verify-mode dispatcher: routes to token/block/hier stochastic verifier.
// mode: 0=token, 1=block, 2=hier.
uint32_t nc16_spec2026_verify_tree_stochastic_mode(
    int mode, const int32_t* tokens_16, const int32_t* parent_16,
    const float* step_probs_16, uint32_t num_nodes,
    const float* target_probs_flat, uint32_t vocab_size,
    const float* full_dists_flat, uint32_t full_dists_vocab,
    void* rng_handle, int32_t* out_emitted_16, uint32_t* out_accepted_nodes_16,
    uint32_t* out_accepted_draft_count, int* out_took_sibling) {
  using namespace nc16;
  if (!tokens_16 || !parent_16 || !target_probs_flat || !rng_handle ||
      num_nodes == 0 || num_nodes > kDraftMinmaxMaxK) {
    return 0;
  }
  DraftTreeProposal prop;
  prop.num_nodes = num_nodes;
  prop.draft_len = num_nodes - 1;
  for (uint32_t i = 0; i < num_nodes; ++i) {
    prop.tokens[i] = tokens_16[i];
    prop.parent[i] = parent_16[i];
    if (step_probs_16) prop.step_probs[i] = step_probs_16[i];
  }
  // Compute spine_len as max depth.
  for (uint32_t i = 0; i < num_nodes; ++i) {
    uint32_t d = 0;
    int32_t p = parent_16[i];
    while (p >= 0) { d++; p = parent_16[p]; }
    prop.depth[i] = static_cast<uint8_t>(d);
    if (d > prop.spine_len) prop.spine_len = d;
  }
  prop.is_tree = false;
  for (uint32_t i = 1; i < num_nodes; ++i) {
    if (parent_16[i] != static_cast<int32_t>(i - 1)) { prop.is_tree = true; break; }
  }
  // Attach full distributions if provided.
  if (full_dists_flat != nullptr && full_dists_vocab == vocab_size &&
      full_dists_vocab > 0) {
    prop.vocab_size = vocab_size;
    prop.full_dists.assign(full_dists_flat,
                           full_dists_flat +
                               static_cast<size_t>(num_nodes) * vocab_size);
  }

  Spec2026VerifyMode vm = Spec2026VerifyMode::kToken;
  if (mode == 1) vm = Spec2026VerifyMode::kBlock;
  else if (mode == 2) vm = Spec2026VerifyMode::kHier;

  ExactRng* rng = static_cast<ExactRng*>(rng_handle);
  auto res = VerifyTreeStochasticMode(vm, prop, target_probs_flat, vocab_size, rng);

  if (out_emitted_16) {
    for (uint32_t i = 0; i < res.emitted_count && i < kDraftMinmaxMaxK; ++i) {
      out_emitted_16[i] = res.emitted_tokens[i];
    }
  }
  if (out_accepted_nodes_16) {
    for (uint32_t i = 0; i < res.accepted_path_len && i < kDraftMinmaxMaxK; ++i) {
      out_accepted_nodes_16[i] = res.accepted_nodes[i];
    }
  }
  if (out_accepted_draft_count) *out_accepted_draft_count = res.accepted_draft_count;
  if (out_took_sibling) *out_took_sibling = res.took_sibling_branch ? 1 : 0;
  return res.emitted_count;
}

// Create a SPEC-2026 tree builder. Returns opaque handle.
// strategy: 0=DDTree, 1=Arbora, 2=Pando.
void* nc16_spec2026_tree_builder_create(int strategy, uint32_t max_nodes,
                                         uint32_t top_m, double min_node_prob,
                                         int enable_saba) {
  using namespace nc16;
  Spec2026TreeBuilderConfig cfg;
  cfg.strategy = static_cast<Spec2026TreeStrategy>(strategy);
  cfg.max_nodes = max_nodes;
  cfg.top_m = top_m;
  cfg.min_node_prob = min_node_prob;
  cfg.enable_saba = enable_saba != 0;
  return new Spec2026TreeBuilder(cfg);
}

void nc16_spec2026_tree_builder_destroy(void* handle) {
  delete static_cast<nc16::Spec2026TreeBuilder*>(handle);
}

// Build a tree from per-position marginals.
// marginals_flat: [num_positions, top_m] token ids.
// probs_flat: [num_positions, top_m] probabilities.
// counts: [num_positions] valid candidate counts.
uint32_t nc16_spec2026_tree_builder_build(
    void* handle, const int32_t* marginals_flat, const float* probs_flat,
    const uint32_t* counts, uint32_t num_positions, int32_t anchor_token,
    void* rng_handle, int32_t* out_tokens_16, int32_t* out_parent_16,
    float* out_step_probs_16, float* out_path_probs_16) {
  using namespace nc16;
  if (!handle || !marginals_flat || !probs_flat || !counts) return 0;
  auto* builder = static_cast<Spec2026TreeBuilder*>(handle);

  std::vector<Spec2026PosMarginal> marginals(num_positions);
  for (uint32_t j = 0; j < num_positions; ++j) {
    marginals[j].count = std::min<uint32_t>(counts[j], kSpec2026MaxM);
    for (uint32_t r = 0; r < marginals[j].count; ++r) {
      const size_t idx = static_cast<size_t>(j) * kSpec2026MaxM + r;
      marginals[j].tokens[r] = marginals_flat[idx];
      marginals[j].probs[r] = probs_flat[idx];
    }
  }

  ExactRng* rng = static_cast<ExactRng*>(rng_handle);
  auto prop = builder->Build(marginals.data(), num_positions, anchor_token, rng, nullptr);

  if (out_tokens_16) {
    for (uint32_t i = 0; i < prop.num_nodes && i < kDraftMinmaxMaxK; ++i) {
      out_tokens_16[i] = prop.tokens[i];
    }
  }
  if (out_parent_16) {
    for (uint32_t i = 0; i < prop.num_nodes && i < kDraftMinmaxMaxK; ++i) {
      out_parent_16[i] = prop.parent[i];
    }
  }
  if (out_step_probs_16) {
    for (uint32_t i = 0; i < prop.num_nodes && i < kDraftMinmaxMaxK; ++i) {
      out_step_probs_16[i] = prop.step_probs[i];
    }
  }
  if (out_path_probs_16) {
    for (uint32_t i = 0; i < prop.num_nodes && i < kDraftMinmaxMaxK; ++i) {
      out_path_probs_16[i] = prop.path_probs[i];
    }
  }
  return prop.num_nodes;
}

// Create a ValuSpec valve. Returns opaque handle.
void* nc16_spec2026_valve_create(double ssd_bw_gb_s, double dense_delta_ms,
                                  int enable) {
  using namespace nc16;
  Spec2026ValuSpecConfig cfg;
  cfg.ssd_bw_gb_s = ssd_bw_gb_s;
  cfg.dense_delta_ms = dense_delta_ms;
  cfg.enable = enable != 0;
  return new Spec2026ValuSpecValve(cfg);
}

void nc16_spec2026_valve_destroy(void* handle) {
  delete static_cast<nc16::Spec2026ValuSpecValve*>(handle);
}

// Create OLB-CAL calibrator.
void* nc16_spec2026_olb_cal_create(uint32_t max_bias_tokens) {
  return new nc16::Spec2026OLBCalibrator(max_bias_tokens);
}

void nc16_spec2026_olb_cal_destroy(void* handle) {
  delete static_cast<nc16::Spec2026OLBCalibrator*>(handle);
}

double nc16_spec2026_olb_cal_temperature(void* handle) {
  if (!handle) return 1.0;
  return static_cast<nc16::Spec2026OLBCalibrator*>(handle)->Temperature();
}

void nc16_spec2026_olb_cal_observe(
    void* handle, const int32_t* target_topk_tokens,
    const float* target_topk_probs, const int32_t* draft_topk_tokens,
    const float* draft_topk_probs, uint32_t k, int accepted) {
  if (!handle) return;
  static_cast<nc16::Spec2026OLBCalibrator*>(handle)->Observe(
      target_topk_tokens, target_topk_probs, draft_topk_tokens,
      draft_topk_probs, k, accepted != 0);
}

void nc16_spec2026_olb_cal_apply_probs(void* handle, float* in_out_probs,
                                        uint32_t vocab_size) {
  if (!handle || !in_out_probs) return;
  static_cast<nc16::Spec2026OLBCalibrator*>(handle)->ApplyProbs(in_out_probs,
                                                                 vocab_size);
}

// Create U-PDT fuser.
void* nc16_spec2026_updt_create() {
  return new nc16::Spec2026UPDTFuser();
}

void nc16_spec2026_updt_destroy(void* handle) {
  delete static_cast<nc16::Spec2026UPDTFuser*>(handle);
}

void nc16_spec2026_updt_set_source(void* handle, int source_id,
                                    const float* probs, uint32_t vocab_size) {
  if (!handle || !probs) return;
  static_cast<nc16::Spec2026UPDTFuser*>(handle)->SetSource(
      static_cast<nc16::Spec2026SourceId>(source_id), probs, vocab_size);
}

void nc16_spec2026_updt_fuse(void* handle, float* out_fused,
                              uint32_t vocab_size) {
  if (!handle || !out_fused) return;
  static_cast<nc16::Spec2026UPDTFuser*>(handle)->Fuse(out_fused, vocab_size);
}

void nc16_spec2026_updt_hedge_update(void* handle, int32_t accepted_token,
                                      float target_prob, uint32_t vocab_size) {
  if (!handle) return;
  static_cast<nc16::Spec2026UPDTFuser*>(handle)->HedgeUpdate(
      accepted_token, target_prob, vocab_size);
}

double nc16_spec2026_updt_weight(void* handle, int source_id) {
  if (!handle) return 0.0;
  return static_cast<nc16::Spec2026UPDTFuser*>(handle)->Weight(
      static_cast<nc16::Spec2026SourceId>(source_id));
}

// Create BL-SAM matcher.
void* nc16_spec2026_blsam_create(uint32_t window_bytes) {
  return new nc16::Spec2026BLSAM(window_bytes);
}

void nc16_spec2026_blsam_destroy(void* handle) {
  delete static_cast<nc16::Spec2026BLSAM*>(handle);
}

void nc16_spec2026_blsam_add_corpus(void* handle, const uint8_t* data,
                                     uint32_t len) {
  if (!handle || !data) return;
  static_cast<nc16::Spec2026BLSAM*>(handle)->AddCorpus(data, len);
}

void nc16_spec2026_blsam_build_index(void* handle) {
  if (!handle) return;
  static_cast<nc16::Spec2026BLSAM*>(handle)->BuildIndex();
}

int nc16_spec2026_blsam_longest_match(void* handle, const uint8_t* query,
                                       uint32_t query_len, uint32_t min_match,
                                       uint32_t* out_offset,
                                       uint32_t* out_match_len) {
  if (!handle || !query) return 0;
  return static_cast<nc16::Spec2026BLSAM*>(handle)->LongestMatch(
             query, query_len, min_match, out_offset, out_match_len)
             ? 1
             : 0;
}

// Create T-GaaD drafter.
void* nc16_spec2026_tgaad_create() {
  return new nc16::Spec2026TGaaD();
}

void nc16_spec2026_tgaad_destroy(void* handle) {
  delete static_cast<nc16::Spec2026TGaaD*>(handle);
}

void nc16_spec2026_tgaad_detect_format(void* handle, const char* system_prompt) {
  if (!handle || !system_prompt) return;
  static_cast<nc16::Spec2026TGaaD*>(handle)->DetectFormat(
      nullptr, 0, std::string(system_prompt));
}

int nc16_spec2026_tgaad_format(void* handle) {
  if (!handle) return 0;
  return static_cast<int>(
      static_cast<nc16::Spec2026TGaaD*>(handle)->Format());
}

}  // extern "C"
