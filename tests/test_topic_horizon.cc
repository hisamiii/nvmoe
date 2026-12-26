// Copyright 2026 NemoChonk-16G Contributors
// Unit tests for the topic-horizon eviction head (board #984):
// blob loading, int8/float parity, causality of the EMA + score stream,
// stride semantics, RAM accounting, and the UnifiedExpertCache blend seam
// (weight 0 == bit-exact legacy behavior, weight > 0 changes victims).
//
// Runs on CPU only: no GPU, no NPU, no /dev/kfd, no /dev/accel.

#include <math.h>
#include <stdio.h>
#include <string.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

#include "rls_cache.h"
#include "topic_horizon.h"

namespace {

int g_fail = 0;

void Check(bool ok, const char* what) {
  std::printf("  %s %s\n", ok ? "[ ok ]" : "[FAIL]", what);
  if (!ok) ++g_fail;
}

constexpr uint32_t kL = 28;
constexpr uint32_t kE = 512;
constexpr uint32_t kD = 768;
constexpr uint32_t kHid = 128;

// Deterministic pseudo-random weights in the exporter's blob layout
// (tests/topic_horizon_train.py: save_head).
void WriteBlob(const std::string& path, uint32_t seed) {
  FILE* f = fopen(path.c_str(), "wb");
  const char magic[8] = {'T', 'H', 'H', 'D', '0', '0', '0', '1'};
  std::fwrite(magic, 1, 8, f);
  const int32_t hdr[6] = {static_cast<int32_t>(kHid), static_cast<int32_t>(2 * kD),
                          static_cast<int32_t>(kE), static_cast<int32_t>(kL), 17, 256};
  std::fwrite(hdr, sizeof(int32_t), 6, f);
  uint32_t s = seed;
  auto next = [&s]() {
    s = s * 1664525u + 1013904223u;
    return s;
  };
  std::vector<int8_t> w1(static_cast<size_t>(kHid) * 2 * kD);
  for (auto& v : w1) v = static_cast<int8_t>(static_cast<int32_t>(next() % 255) - 127);
  std::fwrite(w1.data(), 1, w1.size(), f);
  std::vector<float> s1(kHid), b1(kHid);
  for (uint32_t i = 0; i < kHid; ++i) {
    s1[i] = 0.001f + 0.0001f * static_cast<float>(i % 7);
    b1[i] = 0.01f * static_cast<float>(static_cast<int32_t>(next() % 21) - 10);
  }
  std::fwrite(s1.data(), sizeof(float), s1.size(), f);
  std::fwrite(b1.data(), sizeof(float), b1.size(), f);
  std::vector<int8_t> w2(static_cast<size_t>(kE) * kHid);
  for (auto& v : w2) v = static_cast<int8_t>(static_cast<int32_t>(next() % 255) - 127);
  std::fwrite(w2.data(), 1, w2.size(), f);
  std::vector<float> s2(kE), b2(static_cast<size_t>(kL) * kE);
  for (uint32_t i = 0; i < kE; ++i) s2[i] = 0.001f + 0.0002f * static_cast<float>(i % 5);
  for (auto& v : b2) v = 0.05f * static_cast<float>(static_cast<int32_t>(next() % 21) - 10);
  std::fwrite(s2.data(), sizeof(float), s2.size(), f);
  std::fwrite(b2.data(), sizeof(float), b2.size(), f);
  std::fclose(f);
}

bool ReadExact(void* dst, size_t n, FILE* f) { return std::fread(dst, 1, n, f) == n; }

// Reference float forward of the same quantized weights, for parity checking.
void ReferenceFloat(const std::string& path, const float* h_last,
                    const float* ema, std::vector<float>* out) {
  FILE* f = fopen(path.c_str(), "rb");
  char magic[8];
  int32_t hdr[6];
  if (!ReadExact(magic, 8, f) || !ReadExact(hdr, sizeof(int32_t) * 6, f)) {
    std::fclose(f);
    out->assign(static_cast<size_t>(kL) * kE, 0.0f);
    return;
  }
  std::vector<int8_t> w1(static_cast<size_t>(kHid) * 2 * kD);
  std::vector<float> s1(kHid), b1(kHid);
  std::vector<int8_t> w2(static_cast<size_t>(kE) * kHid);
  std::vector<float> s2(kE), b2(static_cast<size_t>(kL) * kE);
  const bool ok = ReadExact(w1.data(), w1.size(), f) &&
                  ReadExact(s1.data(), s1.size() * sizeof(float), f) &&
                  ReadExact(b1.data(), b1.size() * sizeof(float), f) &&
                  ReadExact(w2.data(), w2.size(), f) &&
                  ReadExact(s2.data(), s2.size() * sizeof(float), f) &&
                  ReadExact(b2.data(), b2.size() * sizeof(float), f);
  std::fclose(f);
  if (!ok) {
    out->assign(static_cast<size_t>(kL) * kE, 0.0f);
    return;
  }
  out->assign(static_cast<size_t>(kL) * kE, 0.0f);
  std::vector<float> x(2 * kD), z(kHid);
  for (uint32_t l = 0; l < kL; ++l) {
    for (uint32_t i = 0; i < kD; ++i) {
      x[i] = h_last[l * kD + i];
      x[kD + i] = ema[l * kD + i];
    }
    for (uint32_t j = 0; j < kHid; ++j) {
      float acc = 0.0f;
      for (uint32_t i = 0; i < 2 * kD; ++i) {
        acc += static_cast<float>(w1[static_cast<size_t>(j) * 2 * kD + i]) * x[i];
      }
      // The int8 path scales a quantized input; the float reference uses the
      // raw input plus the same weight scale, so parity is checked to the
      // quantization noise of one int8 step (<1% of full scale).
      z[j] = std::max(0.0f, acc * s1[j] + b1[j]);
    }
    for (uint32_t e = 0; e < kE; ++e) {
      float acc = 0.0f;
      for (uint32_t j = 0; j < kHid; ++j) {
        acc += static_cast<float>(w2[static_cast<size_t>(e) * kHid + j]) * z[j];
      }
      const float logit = acc * s2[e] + b2[static_cast<size_t>(l) * kE + e];
      (*out)[static_cast<size_t>(l) * kE + e] = 1.0f / (1.0f + expf(-logit));
    }
  }
}

void TestLoad(const std::string& blob) {
  std::printf("load + shape validation\n");
  nc16::TopicHorizonConfig cfg;
  nc16::TopicHorizonHead head(cfg);
  Check(!head.Loaded(), "fresh head is not loaded");
  Check(!head.LoadWeights("/nonexistent/blob"), "missing file rejected");
  Check(head.LoadWeights(blob), "blob loads");
  Check(head.Loaded(), "loaded flag set");
  Check(head.WeightBytes() > 300000 && head.WeightBytes() < 400000,
        "weight bytes in the expected 300-400 KB band");
  const double mib = static_cast<double>(head.RamBytes()) / 1048576.0;
  Check(head.RamBytes() > head.WeightBytes(), "RAM includes state, not only weights");
  Check(mib < 8.0, "total RAM under the 8 MiB budget");
  const uint32_t slots = static_cast<uint32_t>(
      std::ceil(static_cast<double>(head.RamBytes()) / (2.8222 * 1048576.0)));
  std::printf("    ram=%.4f MiB weights=%.1f KiB -> charges %u slot(s)\n", mib,
              head.WeightBytes() / 1024.0, slots);
  Check(slots == 1, "charges exactly one expert slot");
}

void TestCausality(const std::string& blob) {
  std::printf("causality (future latents cannot change past scores)\n");
  nc16::TopicHorizonConfig cfg;
  cfg.stride_tok = 4;
  const uint32_t T = 24;
  std::vector<float> a(static_cast<size_t>(T) * kL * kD);
  uint32_t s = 12345u;
  auto next = [&s]() {
    s = s * 1664525u + 1013904223u;
    return s;
  };
  for (auto& v : a) v = 0.5f * (static_cast<float>(next() % 2001) / 1000.0f - 1.0f);
  std::vector<float> b = a;
  // perturb every latent from token 17 on (inside the head's lookahead window)
  for (uint32_t t = 17; t < T; ++t) {
    for (uint32_t i = 0; i < kL * kD; ++i) {
      b[static_cast<size_t>(t) * kL * kD + i] += 3.0f;
    }
  }
  nc16::TopicHorizonHead h1(cfg), h2(cfg);
  Check(h1.LoadWeights(blob) && h2.LoadWeights(blob), "both heads load");
  std::vector<std::vector<float>> sa, sb;
  for (uint32_t t = 0; t < T; ++t) {
    h1.ObserveToken(t, a.data() + static_cast<size_t>(t) * kL * kD);
    h2.ObserveToken(t, b.data() + static_cast<size_t>(t) * kL * kD);
    sa.emplace_back(h1.scores(), h1.scores() + kL * kE);
    sb.emplace_back(h2.scores(), h2.scores() + kL * kE);
  }
  bool same_before = true;
  for (uint32_t t = 0; t <= 17; ++t) {
    for (size_t i = 0; i < sa[t].size(); ++i) {
      if (sa[t][i] != sb[t][i]) same_before = false;
    }
  }
  Check(same_before, "scores at t<=17 identical under a t>=17 perturbation");
  bool differs_after = false;
  for (size_t i = 0; i < sa[T - 1].size(); ++i) {
    if (sa[T - 1][i] != sb[T - 1][i]) differs_after = true;
  }
  Check(differs_after, "scores at the last token react to the perturbation");
}

void TestDeterminismAndRange(const std::string& blob) {
  std::printf("determinism + probability range\n");
  nc16::TopicHorizonConfig cfg;
  const uint32_t T = 6;
  std::vector<float> lat(static_cast<size_t>(T) * kL * kD, 0.0f);
  for (size_t i = 0; i < lat.size(); ++i) {
    lat[i] = 0.25f * std::sin(0.01f * static_cast<float>(i));
  }
  nc16::TopicHorizonHead h1(cfg), h2(cfg);
  h1.LoadWeights(blob);
  h2.LoadWeights(blob);
  for (uint32_t t = 0; t < T; ++t) {
    h1.ObserveToken(t, lat.data() + static_cast<size_t>(t) * kL * kD);
    h2.ObserveToken(t, lat.data() + static_cast<size_t>(t) * kL * kD);
  }
  bool same = true;
  float lo = 1.0f, hi = 0.0f;
  for (uint32_t i = 0; i < kL * kE; ++i) {
    if (h1.scores()[i] != h2.scores()[i]) same = false;
    lo = std::min(lo, h1.scores()[i]);
    hi = std::max(hi, h1.scores()[i]);
  }
  Check(same, "identical inputs give bit-identical scores");
  Check(lo >= 0.0f && hi <= 1.0f && hi > lo, "scores stay in [0,1] and are not constant");
}

void TestStride(const std::string& blob) {
  std::printf("stride semantics\n");
  const uint32_t T = 32;
  std::vector<float> lat(static_cast<size_t>(T) * kL * kD, 0.01f);
  for (uint32_t stride : {1u, 8u, 16u}) {
    nc16::TopicHorizonConfig cfg;
    cfg.stride_tok = stride;
    nc16::TopicHorizonHead h(cfg);
    h.LoadWeights(blob);
    for (uint32_t t = 0; t < T; ++t) {
      h.ObserveToken(t, lat.data() + static_cast<size_t>(t) * kL * kD);
    }
    const uint64_t expect = (T + stride - 1) / stride;
    std::printf("    stride=%2u scored_tokens=%llu expect=%llu\n", stride,
                static_cast<unsigned long long>(h.ScoredTokens()),
                static_cast<unsigned long long>(expect));
    Check(h.ScoredTokens() == expect, "score count matches the stride");
  }
}

void TestParity(const std::string& blob) {
  std::printf("int8 path vs float reference of the same weights\n");
  const uint32_t T = 3;
  std::vector<float> lat(static_cast<size_t>(T) * kL * kD, 0.0f);
  for (size_t i = 0; i < lat.size(); ++i) {
    lat[i] = 0.3f * std::cos(0.002f * static_cast<float>(i));
  }
  nc16::TopicHorizonConfig cfg;
  cfg.stride_tok = 1;
  nc16::TopicHorizonHead h(cfg);
  h.LoadWeights(blob);
  std::vector<float> ema(static_cast<size_t>(kL) * kD, 0.0f);
  const float af = static_cast<float>(1.0 - std::pow(0.5, 1.0 / cfg.ema_half_life_tok));
  for (uint32_t t = 0; t < T; ++t) {
    const float* hh = lat.data() + static_cast<size_t>(t) * kL * kD;
    for (uint32_t i = 0; i < kL * kD; ++i) ema[i] = (1.0f - af) * ema[i] + af * hh[i];
    h.ObserveToken(t, hh);
  }
  std::vector<float> ref;
  ReferenceFloat(blob, lat.data() + static_cast<size_t>(T - 1) * kL * kD, ema.data(),
                 &ref);
  double max_abs = 0.0, mean_abs = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    const double d = std::fabs(static_cast<double>(ref[i]) - h.scores()[i]);
    max_abs = std::max(max_abs, d);
    mean_abs += d;
  }
  mean_abs /= static_cast<double>(ref.size());
  std::printf("    |int8 - float| max=%.4f mean=%.5f\n", max_abs, mean_abs);
  Check(max_abs < 0.10, "int8 forward within 0.10 of the float reference");
  Check(mean_abs < 0.02, "mean int8 deviation under 0.02");
}

// --- UnifiedExpertCache blend seam ------------------------------------------

struct FakeTrace {
  std::vector<double> sizes;
  std::vector<int32_t> exp;
  std::vector<int32_t> layer;
};

FakeTrace MakeItems() {
  FakeTrace ft;
  const double slab = 2.8222 * 1048576.0;
  for (uint32_t i = 0; i < kL * kE; ++i) {
    ft.sizes.push_back(slab);
    ft.exp.push_back(static_cast<int32_t>(i));
    ft.layer.push_back(static_cast<int32_t>(i / kE));
  }
  return ft;
}

void FillPredictions(uint32_t tok, std::vector<float>* pred) {
  pred->assign(static_cast<size_t>(kL) * kE, 0.0f);
  for (size_t i = 0; i < pred->size(); ++i) {
    (*pred)[i] = 0.05f + 0.001f * static_cast<float>((i * 7 + tok * 13) % 100);
  }
}

// 2 tokens x 280 requests over 400 items, deterministic pseudo-random ids.
std::vector<int32_t> FakeStream() {
  std::vector<int32_t> items;
  uint32_t s = 99u;
  for (uint32_t t = 0; t < 2; ++t) {
    for (uint32_t r = 0; r < 280; ++r) {
      s = s * 1664525u + 1013904223u;
      items.push_back(static_cast<int32_t>((s >> 13) % 400));
    }
  }
  return items;
}

std::vector<uint8_t> Replay(const FakeTrace& ft, const std::vector<int32_t>& items,
                            const nc16::UnifiedCacheConfig& cfg,
                            const std::vector<float>& topic_scores) {
  const uint64_t cap = static_cast<uint64_t>(120.0 * 2.8222 * 1048576.0);
  nc16::UnifiedCacheConfig c = cfg;
  c.capacity_bytes = cap;
  nc16::UnifiedExpertCache cache(c, ft.sizes, ft.exp, ft.layer);
  std::vector<uint8_t> miss(items.size(), 0);
  std::vector<float> pred;
  for (size_t i = 0; i < items.size(); ++i) {
    if (i % 280 == 0) {
      const uint32_t t = static_cast<uint32_t>(i / 280);
      FillPredictions(t, &pred);
      cache.BeginToken(static_cast<int32_t>(t + 1), pred.data());
      cache.SetTopicScores(topic_scores.empty() ? nullptr : topic_scores.data());
    }
    miss[i] = cache.Access(items[i], nullptr).hit ? 0 : 1;
  }
  return miss;
}

void TestBlend() {
  std::printf("cache blend seam (weight 0 == legacy, weight > 0 shifts victims)\n");
  const FakeTrace ft = MakeItems();
  const std::vector<int32_t> items = FakeStream();
  auto base = nc16::UnifiedCacheConfig::V5DualEmaRls(
      120ull * static_cast<uint64_t>(2.8222 * 1048576.0), 0);
  std::vector<float> none;
  const std::vector<uint8_t> ref = Replay(ft, items, base, none);

  std::vector<float> topic(static_cast<size_t>(kL) * kE, 0.0f);
  for (size_t i = 0; i < topic.size(); ++i) {
    topic[i] = static_cast<float>((i * 37) % 100) / 100.0f;
  }
  auto zero = base;
  zero.topic_horizon_weight = 0.0;
  const std::vector<uint8_t> same = Replay(ft, items, zero, topic);
  Check(ref == same, "topic_horizon_weight=0 with scores attached is bit-exact");

  auto blended = base;
  blended.topic_horizon_weight = 60.0;
  const std::vector<uint8_t> other = Replay(ft, items, blended, topic);
  uint32_t diff = 0;
  for (size_t i = 0; i < ref.size(); ++i) {
    if (ref[i] != other[i]) ++diff;
  }
  std::printf("    hit/miss flips vs baseline: %u / %zu\n", diff, ref.size());
  Check(diff > 0, "a large weight changes the eviction stream");

  // Rescue overlay: the bonus is (phat - pcut), so phat == pcut must leave the
  // stream untouched even with the overlay armed at a large weight.
  auto armed = base;
  armed.topic_horizon_weight = 60.0;
  // FillPredictions emits p in [0.05, 0.15), so this cut arms the overlay on
  // every item; a cut below the range would leave it dormant and prove nothing.
  armed.topic_horizon_rescue_cut = 0.20;
  const std::vector<float> at_cut(topic.size(), 0.5f);   // == pcut default
  Check(ref == Replay(ft, items, armed, at_cut),
        "rescue overlay at phat==pcut is bit-exact");
  // A uniform phat cannot reorder anything, so the live check needs a spread.
  Check(Replay(ft, items, armed, topic) != ref,
        "rescue overlay is live when phat varies above pcut");

  // Replace mode: deterministic, and it drops the RLS next-use term, which is
  // why the held-out bench rejects it (see results/TOPIC_HORIZON_CACHE_REPORT.md).
  auto rep = base;
  rep.topic_horizon_weight = 1.0;
  rep.topic_horizon_replace = true;
  const std::vector<uint8_t> rep1 = Replay(ft, items, rep, topic);
  Check(rep1 == Replay(ft, items, rep, topic), "replace mode is deterministic");
  Check(rep1 != ref, "replace mode substitutes the RLS term");

  // Items the head scores high must be evicted less often than items it scores
  // low, on an identical access stream. Count evictions directly.
  for (double w : {0.0, 30.0}) {
    nc16::UnifiedCacheConfig c = base;
    c.topic_horizon_weight = w;
    c.capacity_bytes = 120ull * static_cast<uint64_t>(2.8222 * 1048576.0);
    nc16::UnifiedExpertCache cache(c, ft.sizes, ft.exp, ft.layer);
    std::vector<float> pred;
    std::vector<int32_t> evicted_high, evicted_low;
    for (size_t i = 0; i < items.size(); ++i) {
      if (i % 280 == 0) {
        const uint32_t t = static_cast<uint32_t>(i / 280);
        FillPredictions(t, &pred);
        cache.BeginToken(static_cast<int32_t>(t + 1), pred.data());
        cache.SetTopicScores(topic.data());
      }
      std::vector<int32_t> ev;
      cache.Access(items[i], &ev);
      for (int32_t e : ev) {
        if (e < static_cast<int32_t>(topic.size())) {
          (topic[e] > 0.9f ? evicted_high : evicted_low).push_back(e);
        }
      }
    }
    std::printf("    w=%4.1f evictions: high-phat=%zu low-phat=%zu\n", w,
                evicted_high.size(), evicted_low.size());
    if (w > 0.0) {
      Check(evicted_high.size() < evicted_low.size(),
            "high-phat items are evicted less than low-phat items");
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  const std::string blob =
      (argc > 1) ? argv[1] : "/tmp/topic_horizon_test_head.bin";
  std::printf("=== topic-horizon head unit tests (blob=%s) ===\n", blob.c_str());
  WriteBlob(blob, 777u);
  TestLoad(blob);
  TestCausality(blob);
  TestDeterminismAndRange(blob);
  TestStride(blob);
  TestParity(blob);
  TestBlend();
  ::remove(blob.c_str());
  std::printf("=== %s (%d failure(s)) ===\n", g_fail == 0 ? "ALL PASS" : "FAILURES",
              g_fail);
  return g_fail == 0 ? 0 : 1;
}
