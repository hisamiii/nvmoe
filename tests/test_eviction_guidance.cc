// Deterministic C++ unit test for UnifiedExpertCache eviction guidance.
//
// Covers:
//   1. TopColdPrefetchCandidates ranking, exclusion, max_k and min_score.
//   2. SetTopicScores eviction guidance reduces misses on a deterministic
//      synthetic trace (protects an imminent resident item).
//   3. Zero parity impact: topic_horizon_weight=0 with SetTopicScores called
//      produces the exact same hit/miss pattern as the baseline.
//   4. Capacity invariant and deterministic replay.

#include <cassert>
#include <cmath>
#include <cstdio>
#include <vector>

#include "rls_cache.h"

namespace {

using nc16::CacheAccessResult;
using nc16::UnifiedCacheConfig;
using nc16::UnifiedExpertCache;

constexpr uint32_t kLayers = 2;
constexpr uint32_t kExperts = 4;
constexpr uint32_t kItems = kLayers * kExperts;
constexpr double kSlotBytes = 1024.0 * 1024.0;  // 1 MiB uniform slot

UnifiedCacheConfig MakeConfig(double topic_weight) {
  UnifiedCacheConfig cfg = UnifiedCacheConfig::V5DualEmaRls(
      static_cast<uint64_t>(2.0 * kSlotBytes), /*guard_reqs=*/0);
  cfg.n_layers = kLayers;
  cfg.n_experts = kExperts;
  cfg.n_items = kItems;
  cfg.use_3band_lagrange = false;
  cfg.topic_horizon_weight = topic_weight;
  return cfg;
}

void BuildItems(std::vector<double>& sizes, std::vector<int32_t>& item_exp,
                std::vector<int32_t>& item_layer) {
  sizes.assign(kItems, kSlotBytes);
  item_exp.resize(kItems);
  item_layer.resize(kItems);
  for (uint32_t l = 0; l < kLayers; ++l) {
    for (uint32_t e = 0; e < kExperts; ++e) {
      const uint32_t i = l * kExperts + e;
      item_exp[i] = static_cast<int32_t>(l * kExperts + e);
      item_layer[i] = static_cast<int32_t>(l);
    }
  }
}

void TestTopColdPrefetchCandidates() {
  std::vector<double> sizes;
  std::vector<int32_t> item_exp, item_layer;
  BuildItems(sizes, item_exp, item_layer);
  UnifiedExpertCache cache(MakeConfig(0.0), sizes, item_exp, item_layer);

  // Layer 0 experts 0..3 have hazards 0.1, 0.9, 0.2, 0.8.
  std::vector<float> pred(kItems, 0.0f);
  pred[0] = 0.1f;
  pred[1] = 0.9f;
  pred[2] = 0.2f;
  pred[3] = 0.8f;
  pred[4] = 0.3f;
  pred[5] = 0.7f;
  pred[6] = 0.4f;
  pred[7] = 0.6f;
  cache.BeginToken(0, pred.data());

  int32_t out_items[4] = {-1, -1, -1, -1};
  float out_scores[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  uint32_t n = cache.TopColdPrefetchCandidates(0, 2, 0.0, nullptr, out_items,
                                               out_scores);
  assert(n == 2);
  assert(out_items[0] == 1 && out_items[1] == 3);
  assert(out_scores[0] > out_scores[1]);

  // Exclude the top candidate -> next best two.
  std::vector<uint8_t> exclude(kItems, 0);
  exclude[1] = 1;
  n = cache.TopColdPrefetchCandidates(0, 2, 0.0, exclude.data(), out_items,
                                      out_scores);
  assert(n == 2);
  assert(out_items[0] == 3 && out_items[1] == 2);

  // High min_score filters everything out.
  n = cache.TopColdPrefetchCandidates(0, 2, 1.0e9, nullptr, out_items,
                                      out_scores);
  assert(n == 0);

  // max_k == 0 returns nothing.
  n = cache.TopColdPrefetchCandidates(0, 0, 0.0, nullptr, out_items,
                                      out_scores);
  assert(n == 0);

  // Layer 1 ranking uses its own predictions.
  n = cache.TopColdPrefetchCandidates(1, 2, 0.0, nullptr, out_items,
                                      out_scores);
  assert(n == 2);
  assert(out_items[0] == 5 && out_items[1] == 7);
  std::printf("[PASS] TopColdPrefetchCandidates ranking/exclude/threshold\n");
}

struct TraceResult {
  int misses = 0;
  int hits = 0;
  std::vector<uint8_t> pattern;
};

TraceResult RunGuidanceTrace(double topic_weight, bool set_topic) {
  std::vector<double> sizes;
  std::vector<int32_t> item_exp, item_layer;
  BuildItems(sizes, item_exp, item_layer);
  UnifiedExpertCache cache(MakeConfig(topic_weight), sizes, item_exp, item_layer);

  std::vector<float> pred(kItems, 0.0f);
  for (uint32_t i = 0; i < kItems; ++i) {
    pred[i] = 0.1f * static_cast<float>(i + 1);
  }
  std::vector<float> topic(kItems, 0.0f);
  topic[0] = 100.0f;  // protect layer0/expert0 (item 0)
  if (set_topic) {
    cache.SetTopicScores(topic.data());
  }

  TraceResult res;
  auto access = [&](int32_t tok, int32_t item) {
    cache.BeginToken(tok, pred.data());
    CacheAccessResult r = cache.Access(item);
    res.pattern.push_back(r.hit ? 0 : 1);
    if (r.hit) {
      res.hits++;
    } else {
      res.misses++;
    }
    assert(cache.ResidentBytes() <= cache.CapacityBytes());
  };

  // Token 0: fill the 2-slot cache with items 0 and 4.
  access(0, 0);
  access(0, 4);
  // Token 1: miss on item 1 forces an eviction. Baseline tie-break evicts
  // item 0 (older last_req); topic guidance protects item 0 and evicts item 4.
  access(1, 1);
  // Token 2: item 0 is a hit under guidance, a miss under baseline.
  access(2, 0);
  return res;
}

void TestTopicGuidanceMissReductionAndParity() {
  TraceResult base = RunGuidanceTrace(0.0, false);
  TraceResult guided = RunGuidanceTrace(1.0, true);
  TraceResult parity = RunGuidanceTrace(0.0, true);

  assert(base.misses == 4 && base.hits == 0);
  assert(guided.misses == 3 && guided.hits == 1);
  assert(guided.misses < base.misses);
  assert(parity.pattern == base.pattern);
  assert(parity.misses == base.misses && parity.hits == base.hits);
  std::printf(
      "[PASS] topic guidance miss reduction: baseline=%d guided=%d "
      "(zero-parity weight=0 exact)\n",
      base.misses, guided.misses);
}

void TestDeterministicReplay() {
  TraceResult a = RunGuidanceTrace(1.0, true);
  TraceResult b = RunGuidanceTrace(1.0, true);
  assert(a.pattern == b.pattern);
  assert(a.misses == b.misses && a.hits == b.hits);
  std::printf("[PASS] deterministic replay\n");
}

}  // namespace

int main() {
  TestTopColdPrefetchCandidates();
  TestTopicGuidanceMissReductionAndParity();
  TestDeterministicReplay();
  std::printf("ALL EVICTION GUIDANCE TESTS PASS\n");
  return 0;
}
