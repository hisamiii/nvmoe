// Blueprint B4 unit test (TreeWY arXiv 2608.20961 / spec e10d16e sec 7.2):
// tree-structured WY transform of the gdp_hh=3 gated delta recurrence vs
// exact sequential GdpSpecRing-order replay across >= 1,000 random trees.
// Measures max_abs_err, ULP distance, greedy decision parity, bit-exact
// commit on accepted paths, and RAM accounting vs the 28.78 MiB GdpSpecRing
// (bf16 anchor + bf16-k/v 16-slot ring) and vs per-node state snapshots.
//
// Honest expectation (prior Twig probe on this recurrence: 1.79e-7 FP32 max
// err, greedy-exact): the WY triangular solve reorders FP reductions, so
// 0-ULP is NOT expected; the verified wrapper's automatic fallback to the
// sequential path must engage, and commit stays bit-exact by construction.

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "gdp_ring.h"
#include "gdp_tree_wy.h"

namespace {

struct TreeStats {
  uint64_t trees = 0;
  uint64_t nodes = 0;
  double max_abs_err = 0.0;
  uint64_t max_ulp = 0;
  uint64_t nodes_with_any_diff = 0;
  uint64_t fallback_count = 0;
  uint64_t greedy_decisions = 0;
  uint64_t greedy_mismatches = 0;
  uint64_t commit_checks = 0;
  uint64_t commit_mismatches = 0;
};

// Random draft tree: nodes 0..n-1, node i has parent < i (or -1 root child
// chain), depth-limited. Returns parent list.
std::vector<int32_t> MakeRandomTree(std::mt19937& rng, int n_nodes,
                                    int max_depth) {
  std::vector<int32_t> parent(n_nodes, -1);
  std::vector<int> depth(n_nodes, 0);
  std::uniform_int_distribution<int> branch(1, 3);
  for (int i = 1; i < n_nodes; ++i) {
    // pick a parent among earlier nodes with depth < max_depth
    int p = -1;
    for (int tries = 0; tries < 64; ++tries) {
      std::uniform_int_distribution<int> pick(0, i - 1);
      const int c = pick(rng);
      if (depth[c] < max_depth) { p = c; break; }
    }
    if (p < 0) p = 0;
    parent[i] = p;
    depth[i] = depth[p] + 1;
  }
  return parent;
}

void GenNodeInputs(std::mt19937& rng, uint32_t L, uint32_t H, uint32_t HH,
                   uint32_t K, uint32_t V, std::vector<float>* k,
                   std::vector<float>* v, std::vector<float>* alpha,
                   std::vector<float>* beta) {
  std::normal_distribution<float> norm(0.0f, 0.5f);
  std::uniform_real_distribution<float> uni01(0.0f, 1.0f);
  const uint64_t lh = static_cast<uint64_t>(L) * H;
  k->resize(lh * HH * K);
  v->resize(lh * HH * V);
  alpha->resize(lh);
  beta->resize(lh * HH);
  for (uint64_t l = 0; l < L; ++l) {
    for (uint64_t h = 0; h < H; ++h) {
      const uint64_t hh = l * H + h;
      (*alpha)[hh] = 0.01f + 0.98f * uni01(rng);
      for (uint32_t u = 0; u < HH; ++u) {
        (*beta)[hh * HH + u] = 0.05f + 0.90f * uni01(rng);
        float* ku = k->data() + (hh * HH + u) * K;
        float sq = 0.0f;
        for (uint32_t i = 0; i < K; ++i) {
          ku[i] = norm(rng);
          sq += ku[i] * ku[i];
        }
        // same normalization convention as tests/test_gdp_ring.cc
        const float inv = 1.0f / std::sqrt(1e-6f + sq);
        for (uint32_t i = 0; i < K; ++i) ku[i] *= inv;
        float* vu = v->data() + (hh * HH + u) * V;
        for (uint32_t i = 0; i < V; ++i) vu[i] = norm(rng);
      }
    }
  }
}

void RunTreeSuite(const nc16::GdpTreeWyConfig& cfg, int n_trees,
                  int max_nodes_per_tree, int max_depth, uint32_t seed,
                  const char* label, TreeStats* st) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> norm(0.0f, 0.25f);
  const uint64_t state_elems = cfg.n_layers * cfg.n_heads * cfg.k_dim * cfg.v_dim;
  nc16::GdpTreeWy tree(cfg);
  std::vector<float> anchor(state_elems);
  std::vector<float> wy(state_elems), seq(state_elems), verified(state_elems);
  std::vector<float> live(state_elems), gt(state_elems);
  // random projection for greedy scores (subsampled at large configs)
  const uint64_t proj_n = std::min<uint64_t>(state_elems, 8192);
  std::vector<float> proj(proj_n);
  std::vector<float> k, v, alpha, beta;

  for (int t = 0; t < n_trees; ++t) {
    for (uint64_t i = 0; i < state_elems; ++i) {
      anchor[i] = ((i % 4) == 3) ? 0.0f : norm(rng);
    }
    for (uint64_t i = 0; i < proj_n; ++i) proj[i] = norm(rng);
    std::uniform_int_distribution<int> nnode_dist(4, max_nodes_per_tree);
    const int n_nodes = nnode_dist(rng);
    const std::vector<int32_t> parents =
        MakeRandomTree(rng, n_nodes, max_depth);
    assert(tree.BeginTree(anchor.data(), tree.StateBytes()) == 0);
    for (int i = 0; i < n_nodes; ++i) {
      GenNodeInputs(rng, cfg.n_layers, cfg.n_heads, cfg.n_hh, cfg.k_dim,
                    cfg.v_dim, &k, &v, &alpha, &beta);
      const int rc = tree.AddNode(parents[i], k.data(), v.data(),
                                  alpha.data(), beta.data());
      assert(rc == i);
    }
    ++st->trees;
    const uint64_t fb_before = tree.Stats().fallback_count;
    // Per-node WY vs sequential accuracy + greedy decision parity.
    std::vector<double> score_wy(n_nodes), score_seq(n_nodes);
    for (int i = 0; i < n_nodes; ++i) {
      double max_err = 0.0;
      uint64_t max_ulp = 0;
      assert(tree.ComputeNodeStateVerified(i, verified.data(), &max_err,
                                           &max_ulp) == 0);
      assert(tree.ComputeNodeStateWy(i, wy.data()) == 0);
      assert(tree.ComputeNodeStateSequential(i, seq.data()) == 0);
      bool any_diff = false;
      for (uint64_t e = 0; e < state_elems; ++e) {
        if (wy[e] != seq[e]) { any_diff = true; break; }
      }
      if (any_diff) ++st->nodes_with_any_diff;
      if (max_err > st->max_abs_err) st->max_abs_err = max_err;
      if (max_ulp > st->max_ulp) st->max_ulp = max_ulp;
      ++st->nodes;
      // greedy score: dot(state, proj) over the (subsampled) projection
      double sw = 0.0, ss = 0.0;
      for (uint64_t e = 0; e < proj_n; ++e) {
        sw += static_cast<double>(wy[e]) * proj[e];
        ss += static_cast<double>(seq[e]) * proj[e];
      }
      score_wy[i] = sw;
      score_seq[i] = ss;
    }
    st->fallback_count += tree.Stats().fallback_count - fb_before;
    // greedy parity: accept/reject decision per node at threshold 0, and
    // greedy child choice (argmax score among siblings) must agree.
    for (int i = 0; i < n_nodes; ++i) {
      ++st->greedy_decisions;
      if ((score_wy[i] > 0.0) != (score_seq[i] > 0.0)) {
        ++st->greedy_mismatches;
      }
    }
    for (int i = 1; i < n_nodes; ++i) {
      const int32_t p = parents[i];
      if (p < 0) continue;
      // argmax among siblings of p seen so far (i is a sibling candidate)
      int best_w = -1, best_s = -1;
      for (int j = 0; j < n_nodes; ++j) {
        if (parents[j] != p) continue;
        if (best_w < 0 || score_wy[j] > score_wy[best_w]) best_w = j;
        if (best_s < 0 || score_seq[j] > score_seq[best_s]) best_s = j;
      }
      ++st->greedy_decisions;
      if (best_w != best_s) ++st->greedy_mismatches;
    }
    // Bit-exact commit on a random root->leaf path.
    std::uniform_int_distribution<int> leaf_dist(0, n_nodes - 1);
    const int leaf = leaf_dist(rng);
    std::vector<int32_t> path;
    for (int c = leaf; c >= 0; c = parents[c]) path.push_back(c);
    std::reverse(path.begin(), path.end());
    assert(tree.CommitPath(path.data(), static_cast<uint32_t>(path.size()),
                           live.data(), tree.StateBytes()) == 0);
    // ground truth: the tree's own exact sequential path to the same leaf
    // (CommitPath replays SeqApplyNode from the anchor; both must agree
    // bit-for-bit).
    assert(tree.ComputeNodeStateSequential(leaf, gt.data()) == 0);
    ++st->commit_checks;
    if (std::memcmp(live.data(), gt.data(), tree.StateBytes()) != 0) {
      ++st->commit_mismatches;
    }
  }
  std::printf("  [%s] trees=%llu nodes=%llu max_abs_err=%.3e max_ulp=%llu "
              "nodes_with_diff=%llu fallbacks=%llu greedy=%llu/%llu mismatches "
              "commit=%llu/%llu mismatches\n",
              label, (unsigned long long)st->trees,
              (unsigned long long)st->nodes, st->max_abs_err,
              (unsigned long long)st->max_ulp,
              (unsigned long long)st->nodes_with_any_diff,
              (unsigned long long)st->fallback_count,
              (unsigned long long)(st->greedy_decisions - st->greedy_mismatches),
              (unsigned long long)st->greedy_decisions,
              (unsigned long long)(st->commit_checks - st->commit_mismatches),
              (unsigned long long)st->commit_checks);
}

}  // namespace

int main() {
  std::printf("=== [B4 TreeWY gdp_hh=3 tree verification vs sequential ring replay] ===\n");

  // 1. Small config: 1,200 random trees, full per-node verification.
  {
    nc16::GdpTreeWyConfig cfg;
    cfg.n_layers = 2;
    cfg.n_heads = 3;
    cfg.n_hh = 3;
    cfg.k_dim = 16;
    cfg.v_dim = 8;
    cfg.max_nodes = 64;
    TreeStats st{};
    RunTreeSuite(cfg, 1200, 16, 6, 12345u, "small L2/H3/K16/V8", &st);
    // Sanity gates: FP reassociation error must stay tiny; commit must be
    // bit-exact; greedy parity is reported honestly (near-threshold flips
    // are possible and counted, not hidden).
    assert(st.max_abs_err < 1e-4 && "WY vs sequential error too large");
    assert(st.commit_mismatches == 0 && "commit must be bit-exact");
    std::printf("  [PASS] small-config suite: err bounded, commit bit-exact\n");
  }

  // 2. Full NemoChonk config (32L/24H/hh3/K128/V64): 24 random trees.
  {
    nc16::GdpTreeWyConfig cfg;  // defaults: 32/24/3/128/64
    cfg.max_nodes = 32;
    TreeStats st{};
    RunTreeSuite(cfg, 24, 12, 5, 777u, "full 32/24/3/128/64", &st);
    assert(st.max_abs_err < 1e-3 && "WY vs sequential error too large");
    assert(st.commit_mismatches == 0 && "commit must be bit-exact");
    std::printf("  [PASS] full-config suite: err bounded, commit bit-exact\n");
  }

  // 3. RAM accounting vs GdpSpecRing (28.78 MiB bf16 anchor + bf16-k/v ring)
  //    and vs per-node state snapshots.
  {
    nc16::GdpSpecRingConfig rcfg;
    rcfg.state_precision = nc16::GdpStatePrecision::kBf16;
    rcfg.delta_precision = nc16::GdpStatePrecision::kBf16;
    rcfg.max_k = 16;
    nc16::GdpSpecRing ring(rcfg);
    const double ring_mib = ring.TotalRamBytes() / 1048576.0;

    nc16::GdpTreeWyConfig tcfg;  // full config
    tcfg.max_nodes = 16;
    nc16::GdpTreeWy tree(tcfg);
    const double anchor_mib = tree.AnchorBytes() / 1048576.0;
    const double per_node_mib = tree.PerNodeBytes() / 1048576.0;
    const double used16_mib = (tree.AnchorBytes() + 16 * tree.PerNodeBytes()) / 1048576.0;
    const double snapshot16_mib = (tree.AnchorBytes() + 16 * tree.StateBytes()) / 1048576.0;
    std::printf("  [RAM] GdpSpecRing bf16 anchor+16-slot ring : %.2f MiB (expect 28.78)\n", ring_mib);
    std::printf("  [RAM] TreeWY fp32 anchor                   : %.2f MiB\n", anchor_mib);
    std::printf("  [RAM] TreeWY per-node (k/v/a/b + R + D)    : %.3f MiB\n", per_node_mib);
    std::printf("  [RAM] TreeWY anchor + 16 nodes             : %.2f MiB\n", used16_mib);
    std::printf("  [RAM] per-node state snapshots + 16 nodes : %.2f MiB (the blowup TreeWY avoids)\n",
                snapshot16_mib);
    std::printf("  [RAM] TreeWY vs snapshots at 16 nodes      : %.1fx less\n",
                snapshot16_mib / used16_mib);
    assert(std::fabs(ring_mib - 28.78125) < 0.01 && "ring RAM formula drift");
    std::printf("  [PASS] RAM accounting\n");
  }

  std::printf("ALL B4 TESTS PASSED\n");
  return 0;
}
