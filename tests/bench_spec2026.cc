// Copyright 2026 NemoChonk-16G Contributors
// SPEC-2026 benchmark: compares verify modes (token/block/hier) on
// expected acceptance length + measures CPU time per step for all modules.
// CPU-only, 0% GPU/NPU. Reports honest deltas vs token-mode baseline.

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "spec2026.h"

namespace {

using Clock = std::chrono::high_resolution_clock;

double now_us() {
  return std::chrono::duration<double, std::micro>(
             Clock::now().time_since_epoch())
      .count();
}

// Build a random tree proposal with full distributions for benchmarking.
nc16::DraftTreeProposal MakeBenchTree(std::mt19937_64& rng, uint32_t V,
                                       uint32_t num_nodes, bool with_full_dists) {
  std::uniform_real_distribution<float> dist(0.01f, 1.0f);
  nc16::DraftTreeProposal prop;
  prop.num_nodes = num_nodes;
  prop.draft_len = num_nodes - 1;
  prop.tokens[0] = static_cast<int32_t>(rng() % V);
  prop.parent[0] = -1;
  prop.depth[0] = 0;
  prop.path_probs[0] = 1.0f;
  prop.step_probs[0] = 1.0f;

  // Build a tree: spine + siblings.
  for (uint32_t i = 1; i < num_nodes; ++i) {
    prop.tokens[i] = static_cast<int32_t>(rng() % V);
    if (i <= 3) {
      prop.parent[i] = 0;  // Root children (siblings)
      prop.depth[i] = 1;
    } else {
      prop.parent[i] = static_cast<int32_t>(1 + (rng() % (i - 1)));
      prop.depth[i] = prop.depth[prop.parent[i]] + 1;
    }
    prop.step_probs[i] = dist(rng);
    prop.path_probs[i] =
        prop.path_probs[prop.parent[i]] * prop.step_probs[i];
    if (prop.depth[i] > prop.spine_len) prop.spine_len = prop.depth[i];
  }
  prop.is_tree = true;

  if (with_full_dists) {
    prop.vocab_size = V;
    prop.full_dists.assign(static_cast<size_t>(num_nodes) * V, 0.0f);
    for (uint32_t u = 1; u < num_nodes; ++u) {
      float* q = prop.full_dists.data() + static_cast<size_t>(u) * V;
      float sum = 0.0f;
      for (uint32_t v = 0; v < V; ++v) {
        q[v] = dist(rng);
        sum += q[v];
      }
      for (uint32_t v = 0; v < V; ++v) q[v] /= sum;
    }
  }
  return prop;
}

// Build target probs for a tree.
std::vector<float> MakeTargetProbs(std::mt19937_64& rng, uint32_t num_nodes,
                                    uint32_t V) {
  std::uniform_real_distribution<float> dist(0.01f, 1.0f);
  std::vector<float> probs(static_cast<size_t>(num_nodes) * V);
  for (uint32_t u = 0; u < num_nodes; ++u) {
    float* p = probs.data() + static_cast<size_t>(u) * V;
    float sum = 0.0f;
    for (uint32_t v = 0; v < V; ++v) {
      p[v] = dist(rng);
      sum += p[v];
    }
    for (uint32_t v = 0; v < V; ++v) p[v] /= sum;
  }
  return probs;
}

}  // namespace

int main() {
  std::printf("=== SPEC-2026 verify mode benchmark (CPU-only) ===\n");

  constexpr uint32_t V = 128;
  constexpr uint32_t kNumNodes = 12;
  constexpr int kTrials = 20000;
  constexpr int kWarmup = 1000;

  std::mt19937_64 rng(0xBEEC4202ULL);

  const nc16::Spec2026VerifyMode modes[] = {
      nc16::Spec2026VerifyMode::kToken,
      nc16::Spec2026VerifyMode::kBlock,
      nc16::Spec2026VerifyMode::kHier,
  };
  const char* mode_names[] = {"token", "block", "hier"};

  std::printf("\n%-8s %12s %12s %12s %12s\n", "mode", "avg_accept", "avg_emitted",
              "us/step", "sibling%");
  std::printf("%-8s %12s %12s %12s %12s\n", "--------", "------------",
              "------------", "------------", "------------");

  for (int mi = 0; mi < 3; ++mi) {
    double total_accept = 0.0;
    double total_emitted = 0.0;
    uint64_t total_sibling = 0;
    double total_us = 0.0;

    for (int t = 0; t < kTrials + kWarmup; ++t) {
      auto prop = MakeBenchTree(rng, V, kNumNodes, true);
      auto target_probs = MakeTargetProbs(rng, kNumNodes, V);
      nc16::ExactRng errng(0x1234ULL + t);

      const double t0 = now_us();
      auto res = nc16::VerifyTreeStochasticMode(modes[mi], prop,
                                                 target_probs.data(), V, &errng);
      const double t1 = now_us();

      if (t >= kWarmup) {
        total_accept += res.accepted_draft_count;
        total_emitted += res.emitted_count;
        total_us += (t1 - t0);
        if (res.took_sibling_branch) total_sibling++;
      }
    }

    const double avg_accept = total_accept / kTrials;
    const double avg_emitted = total_emitted / kTrials;
    const double avg_us = total_us / kTrials;
    const double sib_pct = 100.0 * total_sibling / kTrials;

    std::printf("%-8s %12.4f %12.4f %12.2f %11.1f%%\n", mode_names[mi],
                avg_accept, avg_emitted, avg_us, sib_pct);
  }

  // CPU time benchmarks for individual modules.
  std::printf("\n=== module CPU time (us/step, avg over 10000 iters) ===\n");

  // OLB-CAL
  {
    nc16::Spec2026OLBCalibrator cal(8192);
    const int32_t tt[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    const float tp[8] = {0.3f, 0.2f, 0.15f, 0.1f, 0.08f, 0.07f, 0.06f, 0.04f};
    const int32_t dt[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    const float dp[8] = {0.25f, 0.22f, 0.16f, 0.12f, 0.09f, 0.07f, 0.05f, 0.04f};
    const double t0 = now_us();
    for (int i = 0; i < 10000; ++i) {
      cal.Observe(tt, tp, dt, dp, 8, true);
    }
    const double t1 = now_us();
    std::printf("%-16s %10.3f us/step  (T=%.3f)\n", "OLB-CAL observe",
                (t1 - t0) / 10000.0, cal.Temperature());
  }

  // U-PDT fuse
  {
    nc16::Spec2026UPDTFuser fuser;
    std::vector<float> p(V, 1.0f / V);
    for (uint32_t s = 0; s < nc16::kSpec2026NumSources; ++s) {
      fuser.SetSource(static_cast<nc16::Spec2026SourceId>(s), p.data(), V);
    }
    std::vector<float> out(V);
    const double t0 = now_us();
    for (int i = 0; i < 10000; ++i) {
      fuser.Fuse(out.data(), V);
    }
    const double t1 = now_us();
    std::printf("%-16s %10.3f us/step  (V=%u, %u sources)\n", "U-PDT fuse",
                (t1 - t0) / 10000.0, V, nc16::kSpec2026NumSources);
  }

  // BL-SAM match
  {
    nc16::Spec2026BLSAM blsam(64 * 1024);
    std::vector<uint8_t> corpus(64 * 1024);
    std::mt19937_64 crng(42);
    for (auto& b : corpus) b = static_cast<uint8_t>(crng() % 256);
    blsam.AddCorpus(corpus.data(), corpus.size());
    blsam.BuildIndex();
    std::vector<uint8_t> query(32);
    for (auto& b : query) b = static_cast<uint8_t>(crng() % 256);
    uint32_t off = 0, len = 0;
    const double t0 = now_us();
    for (int i = 0; i < 10000; ++i) {
      blsam.LongestMatch(query.data(), query.size(), 4, &off, &len);
    }
    const double t1 = now_us();
    std::printf("%-16s %10.3f us/step  (64KiB window, 32B query)\n",
                "BL-SAM match", (t1 - t0) / 10000.0);
  }

  // Tree builder (DDTree)
  {
    nc16::Spec2026TreeBuilderConfig cfg;
    cfg.strategy = nc16::Spec2026TreeStrategy::kDDTree;
    cfg.max_nodes = 16;
    cfg.top_m = 4;
    nc16::Spec2026TreeBuilder builder(cfg);
    nc16::Spec2026PosMarginal marginals[8];
    std::mt19937_64 mrng(123);
    std::uniform_real_distribution<float> dist(0.05f, 0.5f);
    for (uint32_t j = 0; j < 8; ++j) {
      marginals[j].count = 4;
      float sum = 0.0f;
      for (uint32_t r = 0; r < 4; ++r) {
        marginals[j].tokens[r] = static_cast<int32_t>(j * 10 + r);
        marginals[j].probs[r] = dist(mrng);
        sum += marginals[j].probs[r];
      }
      for (uint32_t r = 0; r < 4; ++r) marginals[j].probs[r] /= sum;
    }
    const double t0 = now_us();
    for (int i = 0; i < 10000; ++i) {
      builder.Build(marginals, 8, 0, nullptr, nullptr);
    }
    const double t1 = now_us();
    std::printf("%-16s %10.3f us/step  (8 positions, top-4)\n",
                "DDTree build", (t1 - t0) / 10000.0);
  }

  // T-GaaD advance
  {
    nc16::Spec2026TGaaD tgaad;
    tgaad.DetectFormat(nullptr, 0, "response_format: json_object");
    int32_t forced[8];
    const double t0 = now_us();
    for (int i = 0; i < 10000; ++i) {
      tgaad.Advance(i, forced, 8);
    }
    const double t1 = now_us();
    std::printf("%-16s %10.3f us/step\n", "T-GaaD advance",
                (t1 - t0) / 10000.0);
  }

  std::printf("\n=== benchmark complete ===\n");
  return 0;
}
