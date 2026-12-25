// Copyright 2026 NemoChonk-16G Contributors
// Comprehensive C++ verification binary for:
//   1. runtime/dsa_exact_prune.{h,cc} : 0-FN bit-exactness across 8K, 64K, 256K, 1M
//      synthetic & real-distribution keys + tie-breaking + incremental AppendPage.
//   2. runtime/dmabuf_bridge.{h,cc}   : RAII handles, ioctl wire correctness,
//      error/fallback paths, THP pool cap, and optional 1-page live smoke test.

#include "../runtime/dmabuf_bridge.h"
#include "../runtime/dsa_exact_prune.h"

#include <drm/amdxdna_accel.h>
#include <drm/drm.h>
#include <errno.h>
#include <linux/kfd_ioctl.h>
#include <sys/resource.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace {

using namespace nc16;

double GetPeakRssGib() {
  struct rusage ru{};
  if (::getrusage(RUSAGE_SELF, &ru) != 0) return 0.0;
  return static_cast<double>(ru.ru_maxrss) / (1024.0 * 1024.0);
}

// Fast per-token symmetric FP8-E4M3FN simulation matching NemoChonk-Nano's fp8_indexer.
void QuantDequantFp8E4M3Row(float* row) {
  float amax = 1.0e-12f;
  for (uint32_t d = 0; d < kDsaIdxDim; ++d) {
    const float a = std::abs(row[d]);
    if (a > amax) amax = a;
  }
  const float sc = amax / 448.0f;
  const float inv_sc = 1.0f / sc;
  constexpr float kTiny = 1.0f / 512.0f;  // 2^-9
  for (uint32_t d = 0; d < kDsaIdxDim; ++d) {
    const float y = row[d] * inv_sc;
    const float ay = std::abs(y);
    if (ay < kTiny) {
      row[d] = 0.0f;
      continue;
    }
    int exp = static_cast<int>(std::floor(std::log2(ay)));
    if (exp < -6) exp = -6;
    if (exp > 8) exp = 8;
    const float step = std::ldexp(1.0f, exp - 3);
    float q = std::nearbyint(ay / step) * step;
    if (q > 448.0f) q = 448.0f;
    row[d] = std::copysign(q, y) * sc;
  }
}

void NormalizeRow(float* row, float target_norm) {
  double sq = 0.0;
  for (uint32_t d = 0; d < kDsaIdxDim; ++d) {
    sq += static_cast<double>(row[d]) * static_cast<double>(row[d]);
  }
  const float scale = target_norm / static_cast<float>(std::max(std::sqrt(sq), 1.0e-6));
  for (uint32_t d = 0; d < kDsaIdxDim; ++d) {
    row[d] *= scale;
  }
}

enum class WorkloadRegime {
  kMultiDocRepo,
  kDeepSparseRelu,
  kRealL5Homog,
  kMassiveTies,
};

const char* RegimeName(WorkloadRegime r) {
  switch (r) {
    case WorkloadRegime::kMultiDocRepo:
      return "multi_doc_repo";
    case WorkloadRegime::kDeepSparseRelu:
      return "deep_sparse_relu";
    case WorkloadRegime::kRealL5Homog:
      return "real_l5_homog";
    case WorkloadRegime::kMassiveTies:
      return "massive_ties";
  }
  return "unknown";
}

void GenerateWorkload(WorkloadRegime regime, uint32_t L, uint32_t n_queries, uint64_t seed,
                      std::vector<float>* out_iq, std::vector<float>* out_iw,
                      std::vector<float>* out_ik) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<float> norm01(0.0f, 1.0f);
  std::uniform_real_distribution<float> uni01(0.0f, 1.0f);

  out_iq->resize(static_cast<size_t>(n_queries) * kDsaIdxHeads * kDsaIdxDim);
  out_iw->resize(static_cast<size_t>(n_queries) * kDsaIdxHeads);
  out_ik->resize(static_cast<size_t>(L) * kDsaIdxDim);

  if (regime == WorkloadRegime::kMassiveTies) {
    // Adversarial edge case: 4 distinct key prototypes repeated across L tokens,
    // creating thousands of exact score ties right at the tau_2048 boundary!
    float protos[4][kDsaIdxDim];
    for (int p = 0; p < 4; ++p) {
      for (uint32_t d = 0; d < kDsaIdxDim; ++d) protos[p][d] = norm01(rng);
      NormalizeRow(protos[p], 12.46f);
      QuantDequantFp8E4M3Row(protos[p]);
    }
    for (uint32_t s = 0; s < L; ++s) {
      const int pid = static_cast<int>((s / kDsaPageTokens) % 4);
      std::memcpy(out_ik->data() + static_cast<size_t>(s) * kDsaIdxDim, protos[pid],
                  kDsaIdxDim * sizeof(float));
    }
    for (uint32_t q = 0; q < n_queries; ++q) {
      for (uint32_t h = 0; h < kDsaIdxHeads; ++h) {
        (*out_iw)[q * kDsaIdxHeads + h] = (h < 2) ? (0.3f + 0.4f * uni01(rng))
                                                  : (-0.7f + 0.4f * uni01(rng));
        float* qh = out_iq->data() + (q * kDsaIdxHeads + h) * kDsaIdxDim;
        for (uint32_t d = 0; d < kDsaIdxDim; ++d) qh[d] = norm01(rng);
        NormalizeRow(qh, 18.0f);
      }
    }
    return;
  }

  const uint32_t P = (L + kDsaPageTokens - 1) / kDsaPageTokens;
  if (regime == WorkloadRegime::kRealL5Homog) {
    // Calibrated to real NemoChonk-Nano Layer-5 empirical moments:
    // ||mu_k||_2 = 8.656, power-law covariance spectrum, ||ik||_2 = 12.46, 56.5% negative iw.
    float mu_k[kDsaIdxDim];
    for (uint32_t d = 0; d < kDsaIdxDim; ++d) mu_k[d] = norm01(rng);
    NormalizeRow(mu_k, 8.656f);

    float std_d[kDsaIdxDim];
    double eig_sum = 0.0;
    for (uint32_t d = 0; d < kDsaIdxDim; ++d) {
      const double e = std::pow(static_cast<double>(d + 1), -0.95);
      std_d[d] = static_cast<float>(e);
      eig_sum += e;
    }
    for (uint32_t d = 0; d < kDsaIdxDim; ++d) {
      std_d[d] = static_cast<float>(std::sqrt(std_d[d] / eig_sum * (8.933 * 8.933)));
    }

    for (uint32_t s = 0; s < L; ++s) {
      float* ks = out_ik->data() + static_cast<size_t>(s) * kDsaIdxDim;
      for (uint32_t d = 0; d < kDsaIdxDim; ++d) {
        ks[d] = mu_k[d] + norm01(rng) * std_d[d];
      }
      NormalizeRow(ks, 12.46f);
      QuantDequantFp8E4M3Row(ks);
    }

    const float q_norms[4] = {13.08f, 26.04f, 19.12f, 17.65f};
    std::normal_distribution<float> iw_dist(-0.12f, 0.42f);
    for (uint32_t q = 0; q < n_queries; ++q) {
      for (uint32_t h = 0; h < kDsaIdxHeads; ++h) {
        (*out_iw)[q * kDsaIdxHeads + h] = iw_dist(rng);
        float* qh = out_iq->data() + (q * kDsaIdxHeads + h) * kDsaIdxDim;
        for (uint32_t d = 0; d < kDsaIdxDim; ++d) {
          qh[d] = 0.65f * mu_k[d] + 0.85f * norm01(rng);
        }
        NormalizeRow(qh, q_norms[h]);
      }
    }
    return;
  }

  // multi_doc_repo or deep_sparse_relu
  const bool is_repo = (regime == WorkloadRegime::kMultiDocRepo);
  const uint32_t n_topics = std::max<uint32_t>(4, L / 4096);
  float mu_g[kDsaIdxDim];
  for (uint32_t d = 0; d < kDsaIdxDim; ++d) mu_g[d] = norm01(rng);
  NormalizeRow(mu_g, is_repo ? 6.5f : 0.0f);

  std::vector<float> topics(static_cast<size_t>(n_topics) * kDsaIdxDim);
  for (uint32_t t = 0; t < n_topics; ++t) {
    float* tp = topics.data() + static_cast<size_t>(t) * kDsaIdxDim;
    for (uint32_t d = 0; d < kDsaIdxDim; ++d) tp[d] = norm01(rng);
    NormalizeRow(tp, is_repo ? 10.0f : 11.0f);
  }

  std::vector<uint32_t> page_topic(P);
  const uint32_t pages_per_topic = std::max<uint32_t>(1, P / n_topics);
  for (uint32_t p = 0; p < P; ++p) {
    page_topic[p] = std::min(n_topics - 1, p / pages_per_topic);
  }
  // Interleave in 8-page blocks across context
  const uint32_t n_blk8 = P / 8;
  std::vector<uint32_t> blk_perm(n_blk8);
  for (uint32_t b = 0; b < n_blk8; ++b) blk_perm[b] = b;
  std::shuffle(blk_perm.begin(), blk_perm.end(), rng);
  std::vector<uint32_t> shuffled = page_topic;
  for (uint32_t b = 0; b < n_blk8; ++b) {
    for (uint32_t j = 0; j < 8; ++j) {
      shuffled[b * 8 + j] = page_topic[blk_perm[b] * 8 + j];
    }
  }
  page_topic.swap(shuffled);

  for (uint32_t p = 0; p < P; ++p) {
    const float* tp = topics.data() + static_cast<size_t>(page_topic[p]) * kDsaIdxDim;
    float p_drift[kDsaIdxDim];
    for (uint32_t d = 0; d < kDsaIdxDim; ++d) p_drift[d] = norm01(rng);
    NormalizeRow(p_drift, is_repo ? 1.2f : 0.0f);

    float p_cent[kDsaIdxDim];
    for (uint32_t d = 0; d < kDsaIdxDim; ++d) {
      p_cent[d] = (is_repo ? (mu_g[d] + tp[d] + p_drift[d]) : tp[d]);
    }
    const float tok_sigma = is_repo ? 0.25f : 0.38f;
    const uint32_t s0 = p * kDsaPageTokens;
    const uint32_t s1 = std::min(L, s0 + kDsaPageTokens);
    for (uint32_t s = s0; s < s1; ++s) {
      float* ks = out_ik->data() + static_cast<size_t>(s) * kDsaIdxDim;
      for (uint32_t d = 0; d < kDsaIdxDim; ++d) {
        ks[d] = p_cent[d] + tok_sigma * norm01(rng);
      }
      NormalizeRow(ks, 12.46f);
      QuantDequantFp8E4M3Row(ks);
    }
  }

  const float q_norms_repo[4] = {14.0f, 24.0f, 19.0f, 17.5f};
  for (uint32_t q = 0; q < n_queries; ++q) {
    const uint32_t t_main = static_cast<uint32_t>(rng() % n_topics);
    const uint32_t t_aux = static_cast<uint32_t>(rng() % n_topics);
    if (is_repo) {
      (*out_iw)[q * 4 + 0] = 0.25f + 0.45f * uni01(rng);
      (*out_iw)[q * 4 + 1] = 0.15f + 0.40f * uni01(rng);
      (*out_iw)[q * 4 + 2] = -0.65f + 0.50f * uni01(rng);
      (*out_iw)[q * 4 + 3] = -0.85f + 0.65f * uni01(rng);
    } else {
      (*out_iw)[q * 4 + 0] = 0.35f + 0.50f * uni01(rng);
      for (uint32_t h = 1; h < 4; ++h) {
        (*out_iw)[q * 4 + h] = -0.6f + 1.4f * uni01(rng);
      }
    }
    for (uint32_t h = 0; h < kDsaIdxHeads; ++h) {
      const float w = (*out_iw)[q * 4 + h];
      float* qh = out_iq->data() + (q * kDsaIdxHeads + h) * kDsaIdxDim;
      const float* tm = topics.data() + static_cast<size_t>(t_main) * kDsaIdxDim;
      const float* ta = topics.data() + static_cast<size_t>(t_aux) * kDsaIdxDim;
      if (is_repo) {
        if (w > 0.0f) {
          for (uint32_t d = 0; d < kDsaIdxDim; ++d) {
            const float tgt = (h == 0) ? tm[d] : (0.7f * tm[d] + 0.5f * ta[d]);
            qh[d] = 0.35f * mu_g[d] + 1.4f * tgt + 1.5f * norm01(rng);
          }
        } else {
          const uint32_t t_bg = static_cast<uint32_t>(rng() % n_topics);
          const float* tb = topics.data() + static_cast<size_t>(t_bg) * kDsaIdxDim;
          for (uint32_t d = 0; d < kDsaIdxDim; ++d) {
            qh[d] = 0.85f * mu_g[d] + 0.5f * tb[d] + 1.5f * norm01(rng);
          }
        }
        NormalizeRow(qh, q_norms_repo[h]);
      } else {
        for (uint32_t d = 0; d < kDsaIdxDim; ++d) {
          qh[d] = (w > 0.0f) ? (1.2f * tm[d] + 3.0f * norm01(rng)) : (4.0f * norm01(rng));
        }
        NormalizeRow(qh, 18.0f);
      }
    }
  }
}

bool TestDsaExactPruner(const std::string& real_l5_bin_path) {
  std::printf("=== [1] C++ DsaExactPruner 0-FN Bit-Exactness Suite (8K..1M) ===\n");

  uint64_t total_trials = 0;
  uint64_t total_fn = 0;
  float global_max_diff = 0.0f;

  // Test 1a: Exact real Layer-5 NemoChonk-Nano tensors if provided by Python harness
  if (!real_l5_bin_path.empty()) {
    std::ifstream f(real_l5_bin_path, std::ios::binary);
    if (!f) {
      std::fprintf(stderr, "FAIL: cannot open real L5 bin: %s\n", real_l5_bin_path.c_str());
      return false;
    }
    uint32_t hdr[2] = {0, 0};  // [S, Q]
    f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    const uint32_t S = hdr[0];
    const uint32_t Q = hdr[1];
    std::vector<float> ik(static_cast<size_t>(S) * kDsaIdxDim);
    std::vector<float> iq(static_cast<size_t>(Q) * kDsaIdxHeads * kDsaIdxDim);
    std::vector<float> iw(static_cast<size_t>(Q) * kDsaIdxHeads);
    f.read(reinterpret_cast<char*>(ik.data()), static_cast<std::streamsize>(ik.size() * 4));
    f.read(reinterpret_cast<char*>(iq.data()), static_cast<std::streamsize>(iq.size() * 4));
    f.read(reinterpret_cast<char*>(iw.data()), static_cast<std::streamsize>(iw.size() * 4));

    const uint32_t test_ks[3] = {32, 8, 2};
    for (uint32_t tk : test_ks) {
      DsaPruneConfig cfg;
      cfg.topk = tk;
      cfg.hot_window_tokens = 128;
      cfg.seed_pages = 2;
      cfg.use_aabb = true;
      cfg.use_penumbra_4bit = true;
      DsaExactPruner pruner(cfg);
      pruner.BuildIndex(ik.data(), S);

      double prune_sum = 0.0;
      for (uint32_t q = 0; q < Q; ++q) {
        const auto res = pruner.QueryExactTopK(iq.data() + q * kDsaIdxHeads * kDsaIdxDim,
                                               iw.data() + q * kDsaIdxHeads, ik.data(), S);
        float diff = 0.0f;
        const uint32_t fn = DsaExactPruner::VerifyAgainstBruteForce(
            iq.data() + q * kDsaIdxHeads * kDsaIdxDim, iw.data() + q * kDsaIdxHeads, ik.data(), S,
            tk, res, &diff);
        ++total_trials;
        total_fn += fn;
        if (diff > global_max_diff) global_max_diff = diff;
        if (fn != 0 || diff != 0.0f) {
          std::fprintf(stderr, "FAIL real L5 topk=%u q=%u: fn=%u diff=%g\n", tk, q, fn, diff);
          return false;
        }
        prune_sum += res.stats.TokenPruneFrac();
      }
      std::printf("  [PASS] real_L5 (S=%u, topk=%2u, Q=%u, Canopy+Pen4): tok_pruned=%.2f%% FN=0 diff=0.0\n",
                  S, tk, Q, 100.0 * prune_sum / Q);
    }
  }

  // Test 1b: Incremental AppendPage & partial tail page (L = 8213, non-multiple of 64)
  {
    const uint32_t L_tail = 8213;
    std::vector<float> iq, iw, ik;
    GenerateWorkload(WorkloadRegime::kMultiDocRepo, L_tail, 2, 777, &iq, &iw, &ik);
    DsaPruneConfig cfg;
    cfg.topk = kDsaDefaultTopK;
    DsaExactPruner bulk(cfg);
    bulk.BuildIndex(ik.data(), L_tail);

    DsaExactPruner incr(cfg);
    for (uint32_t pos = 0; pos < L_tail; pos += kDsaPageTokens) {
      const uint32_t valid = std::min(kDsaPageTokens, L_tail - pos);
      incr.AppendPage(ik.data() + static_cast<size_t>(pos) * kDsaIdxDim, valid);
    }
    if (bulk.NumPages() != incr.NumPages() || bulk.NumTokens() != incr.NumTokens()) {
      std::fprintf(stderr, "FAIL: incremental AppendPage size mismatch\n");
      return false;
    }
    for (uint32_t q = 0; q < 2; ++q) {
      const auto r_bulk = bulk.QueryExactTopK(iq.data() + q * 512, iw.data() + q * 4, ik.data(), L_tail);
      const auto r_incr = incr.QueryExactTopK(iq.data() + q * 512, iw.data() + q * 4, ik.data(), L_tail);
      if (r_bulk.indices != r_incr.indices || r_bulk.scores != r_incr.scores) {
        std::fprintf(stderr, "FAIL: bulk vs incremental mismatch\n");
        return false;
      }
      float diff = 0.0f;
      const uint32_t fn = DsaExactPruner::VerifyAgainstBruteForce(
          iq.data() + q * 512, iw.data() + q * 4, ik.data(), L_tail, kDsaDefaultTopK, r_incr, &diff);
      ++total_trials;
      total_fn += fn;
      if (fn != 0 || diff != 0.0f) {
        std::fprintf(stderr, "FAIL: partial tail page L=%u fn=%u diff=%g\n", L_tail, fn, diff);
        return false;
      }
    }
    std::printf("  [PASS] incremental AppendPage + partial tail (L=%u): bit-identical, FN=0\n", L_tail);
  }

  // Test 1c: Massive tie-breaking edge case (L = 8192)
  {
    const uint32_t L = 8192;
    std::vector<float> iq, iw, ik;
    GenerateWorkload(WorkloadRegime::kMassiveTies, L, 3, 999, &iq, &iw, &ik);
    DsaPruneConfig cfg;
    cfg.topk = kDsaDefaultTopK;
    cfg.use_penumbra_4bit = true;
    DsaExactPruner pruner(cfg);
    pruner.BuildIndex(ik.data(), L);
    for (uint32_t q = 0; q < 3; ++q) {
      const auto res = pruner.QueryExactTopK(iq.data() + q * 512, iw.data() + q * 4, ik.data(), L);
      float diff = 0.0f;
      const uint32_t fn = DsaExactPruner::VerifyAgainstBruteForce(
          iq.data() + q * 512, iw.data() + q * 4, ik.data(), L, kDsaDefaultTopK, res, &diff);
      ++total_trials;
      total_fn += fn;
      if (fn != 0 || diff != 0.0f) {
        std::fprintf(stderr, "FAIL: massive_ties L=%u q=%u fn=%u diff=%g\n", L, q, fn, diff);
        return false;
      }
    }
    std::printf("  [PASS] massive_ties boundary tie-break (L=%u, Q=3): 100%% bit-identical, FN=0\n", L);
  }

  // Test 1d: Full scale sweep 8K, 64K, 256K, 1M across multi_doc_repo, deep_sparse_relu, real_l5_homog
  const uint32_t lengths[4] = {8192, 65536, 262144, 1048576};
  const WorkloadRegime regimes[3] = {
      WorkloadRegime::kMultiDocRepo,
      WorkloadRegime::kDeepSparseRelu,
      WorkloadRegime::kRealL5Homog,
  };

  for (uint32_t L : lengths) {
    const uint32_t nq = (L == 1048576) ? 2 : 3;
    for (WorkloadRegime reg : regimes) {
      std::vector<float> iq, iw, ik;
      GenerateWorkload(reg, L, nq, 2026ULL + L + static_cast<uint64_t>(reg) * 17ULL,
                       &iq, &iw, &ik);

      // Test Canopy-only AND Canopy+Penumbra-4b on 8K..256K; at 1M run Canopy+Penumbra-4b
      // on multi_doc_repo + Canopy-only on all regimes (keeps RSS well under 8 GiB!).
      for (int mode = 0; mode < 2; ++mode) {
        const bool use_pen = (mode == 1);
        if (L == 1048576 && use_pen && reg != WorkloadRegime::kMultiDocRepo) continue;

        DsaPruneConfig cfg;
        cfg.topk = kDsaDefaultTopK;
        cfg.hot_window_tokens = 2048;
        cfg.seed_pages = (L <= 8192) ? 16 : 64;
        cfg.quantize_centroid_bf16 = true;
        cfg.use_aabb = true;
        cfg.use_penumbra_4bit = use_pen;

        DsaExactPruner pruner(cfg);
        pruner.BuildIndex(ik.data(), L);

        double pg_prune_sum = 0.0;
        double tok_prune_sum = 0.0;
        const auto t0 = std::chrono::steady_clock::now();
        for (uint32_t q = 0; q < nq; ++q) {
          const auto res = pruner.QueryExactTopK(iq.data() + q * 512, iw.data() + q * 4, ik.data(), L);
          pg_prune_sum += res.stats.PagePruneFrac();
          tok_prune_sum += res.stats.TokenPruneFrac();
          float diff = 0.0f;
          const uint32_t fn = DsaExactPruner::VerifyAgainstBruteForce(
              iq.data() + q * 512, iw.data() + q * 4, ik.data(), L, kDsaDefaultTopK, res, &diff);
          ++total_trials;
          total_fn += fn;
          if (diff > global_max_diff) global_max_diff = diff;
          if (fn != 0 || diff != 0.0f) {
            std::fprintf(stderr, "FAIL %s L=%u pen=%d q=%u: fn=%u diff=%g\n",
                         RegimeName(reg), L, mode, q, fn, diff);
            return false;
          }
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const double mtok_s = (static_cast<double>(L) * nq) / (ms * 1.0e3);
        std::printf("  [PASS] %-16s L=%7u %-11s | pg_prune=%6.2f%% tok_prune=%6.2f%% | FN=0 diff=0.0 | %.2f Mtok/s (incl BF)\n",
                    RegimeName(reg), L, use_pen ? "Canopy+Pen4" : "Canopy-only",
                    100.0 * pg_prune_sum / nq, 100.0 * tok_prune_sum / nq, mtok_s);
      }
    }
  }

  std::printf("  SUMMARY: %llu/%llu trials PASSED, total_FN=%llu, max_score_diff=%.1e, peak_RSS=%.2f GiB\n",
              static_cast<unsigned long long>(total_trials),
              static_cast<unsigned long long>(total_trials),
              static_cast<unsigned long long>(total_fn),
              global_max_diff, GetPeakRssGib());
  return total_fn == 0 && global_max_diff == 0.0f;
}

// ---------------------------------------------------------------------------
// Mock kernel ioctl layer for exhaustive CPU testing of DmabufBridge
// ---------------------------------------------------------------------------
struct MockKernelState {
  int next_fd = 100;
  uint64_t next_kfd_handle = 0x1000;
  uint32_t next_xdna_gem = 1;

  std::set<int> open_fds;
  std::set<uint64_t> active_kfd_handles;
  std::set<uint64_t> mapped_kfd_handles;
  std::set<uint32_t> active_xdna_gems;

  bool fail_xdna_dmabuf_with_efault = false;
  bool fail_kfd_userptr = false;
  bool observed_userptr_coherent = false;
  uint32_t observed_va_tbl_entries = 0;
  int observed_va_tbl_dmabuf_fd = -99;
  uint64_t observed_va_entry_addr = 0;
  uint64_t observed_va_entry_len = 0;
};

int MockOpen(const char* path, int /*flags*/, void* ctx) {
  auto* st = static_cast<MockKernelState*>(ctx);
  if (std::strcmp(path, "/dev/nonexistent") == 0) {
    errno = ENOENT;
    return -1;
  }
  const int fd = st->next_fd++;
  st->open_fds.insert(fd);
  return fd;
}

int MockClose(int fd, void* ctx) {
  auto* st = static_cast<MockKernelState*>(ctx);
  st->open_fds.erase(fd);
  return 0;
}

int MockIoctl(int /*fd*/, unsigned long req, void* arg, void* ctx) {
  auto* st = static_cast<MockKernelState*>(ctx);

  if (req == AMDKFD_IOC_ACQUIRE_VM) {
    return 0;
  }
  if (req == AMDKFD_IOC_ALLOC_MEMORY_OF_GPU) {
    auto* a = static_cast<struct kfd_ioctl_alloc_memory_of_gpu_args*>(arg);
    if ((a->flags & KFD_IOC_ALLOC_MEM_FLAGS_USERPTR) && st->fail_kfd_userptr) {
      errno = ENOMEM;
      return -1;
    }
    if (a->flags & KFD_IOC_ALLOC_MEM_FLAGS_USERPTR) {
      st->observed_userptr_coherent = (a->flags & KFD_IOC_ALLOC_MEM_FLAGS_COHERENT) != 0;
    }
    a->handle = st->next_kfd_handle++;
    st->active_kfd_handles.insert(a->handle);
    return 0;
  }
  if (req == AMDKFD_IOC_MAP_MEMORY_TO_GPU) {
    auto* a = static_cast<struct kfd_ioctl_map_memory_to_gpu_args*>(arg);
    st->mapped_kfd_handles.insert(a->handle);
    a->n_success = a->n_devices;
    return 0;
  }
  if (req == AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU) {
    auto* a = static_cast<struct kfd_ioctl_unmap_memory_from_gpu_args*>(arg);
    st->mapped_kfd_handles.erase(a->handle);
    a->n_success = a->n_devices;
    return 0;
  }
  if (req == AMDKFD_IOC_FREE_MEMORY_OF_GPU) {
    auto* a = static_cast<struct kfd_ioctl_free_memory_of_gpu_args*>(arg);
    st->active_kfd_handles.erase(a->handle);
    return 0;
  }
  if (req == AMDKFD_IOC_EXPORT_DMABUF) {
    auto* a = static_cast<struct kfd_ioctl_export_dmabuf_args*>(arg);
    const int dfd = st->next_fd++;
    st->open_fds.insert(dfd);
    a->dmabuf_fd = static_cast<uint32_t>(dfd);
    return 0;
  }
  if (req == AMDKFD_IOC_GET_DMABUF_INFO) {
    auto* a = static_cast<struct kfd_ioctl_get_dmabuf_info_args*>(arg);
    a->size = 4096;
    a->gpu_id = 4242;
    a->flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT;
    return 0;
  }
  if (req == AMDKFD_IOC_IMPORT_DMABUF) {
    auto* a = static_cast<struct kfd_ioctl_import_dmabuf_args*>(arg);
    a->handle = st->next_kfd_handle++;
    st->active_kfd_handles.insert(a->handle);
    return 0;
  }
  if (req == DRM_IOCTL_AMDXDNA_CREATE_BO) {
    auto* a = static_cast<struct amdxdna_drm_create_bo*>(arg);
    if (a->vaddr != 0) {
      const auto* tbl = reinterpret_cast<const struct amdxdna_drm_va_tbl*>(a->vaddr);
      st->observed_va_tbl_entries = tbl->num_entries;
      st->observed_va_tbl_dmabuf_fd = tbl->dmabuf_fd;
      if (tbl->num_entries == 0 && st->fail_xdna_dmabuf_with_efault) {
        errno = EFAULT;
        return -1;
      }
      if (tbl->num_entries >= 1) {
        const auto* entry = reinterpret_cast<const struct amdxdna_drm_va_entry*>(
            a->vaddr + sizeof(struct amdxdna_drm_va_tbl));
        st->observed_va_entry_addr = entry->vaddr;
        st->observed_va_entry_len = entry->len;
      }
    }
    a->handle = st->next_xdna_gem++;
    st->active_xdna_gems.insert(a->handle);
    return 0;
  }
  if (req == DRM_IOCTL_AMDXDNA_GET_BO_INFO) {
    auto* a = static_cast<struct amdxdna_drm_get_bo_info*>(arg);
    a->xdna_addr = 0x80000000ULL + static_cast<uint64_t>(a->handle) * 0x10000ULL;
    a->map_offset = 0x100000ULL;
    a->vaddr = 0;
    return 0;
  }
  if (req == DRM_IOCTL_PRIME_HANDLE_TO_FD) {
    auto* a = static_cast<struct drm_prime_handle*>(arg);
    const int dfd = st->next_fd++;
    st->open_fds.insert(dfd);
    a->fd = dfd;
    return 0;
  }
  if (req == DRM_IOCTL_GEM_CLOSE) {
    auto* a = static_cast<struct drm_gem_close*>(arg);
    st->active_xdna_gems.erase(a->handle);
    return 0;
  }

  errno = ENOTTY;
  return -1;
}

bool TestDmabufBridgeUnit() {
  std::printf("=== [2] C++ DmabufBridge Unit, RAII & Fallback Suite ===\n");

  // 2a: Passive host capability probe (does NOT open /dev/kfd or /dev/accel/accel0)
  const auto caps = ProbeZeroCopyCapabilities(kDefaultStreamingRingBytes);
  std::printf("  host probe: kernel=%s kfd=%d xdna=%d memlock_soft=%llu B bug_00f877d561=%d mode=%d\n",
              caps.kernel_release.c_str(), caps.kfd_accessible ? 1 : 0,
              caps.xdna_accessible ? 1 : 0,
              static_cast<unsigned long long>(caps.memlock_soft_bytes),
              caps.has_booted_dmabuf_prefault_bug ? 1 : 0,
              static_cast<int>(caps.recommended_mode));

  // 2b: UnifiedThpPool + 16 GiB cap + CLFLUSH/MFENCE coherency helpers
  {
    UnifiedThpPool pool;
    auto bad_cap = pool.Allocate(kApuMaxPoolBytes + 4096ULL, false);
    if (bad_cap.code != BridgeErrorCode::kPoolCapExceeded) {
      std::fprintf(stderr, "FAIL: >16 GiB pool cap not enforced\n");
      return false;
    }
    auto bad_align = pool.Allocate(4097, false);
    if (bad_align.code != BridgeErrorCode::kInvalidArg) {
      std::fprintf(stderr, "FAIL: unaligned pool size not rejected\n");
      return false;
    }
    auto ok = pool.Allocate(2U * 1024U * 1024U, true);
    if (!ok.Ok() || !pool.Valid()) {
      std::fprintf(stderr, "FAIL: 2 MiB THP pool alloc failed: %s\n", ok.message.c_str());
      return false;
    }
    auto* p = static_cast<uint8_t*>(pool.Data());
    p[0] = 0xA5;
    p[4095] = 0x5A;
    FlushCpuCacheForNpu(p, 4096);
    InvalidateCpuCacheFromNpu(p, 4096);
    if (p[0] != 0xA5 || p[4095] != 0x5A) {
      std::fprintf(stderr, "FAIL: pool data corrupted across cache flush\n");
      return false;
    }
    UnifiedThpPool moved = std::move(pool);
    if (pool.Valid() || !moved.Valid()) {
      std::fprintf(stderr, "FAIL: UnifiedThpPool move semantics broken\n");
      return false;
    }
  }

  // 2c: Mock ioctl exhaustive verification (zero leaked handles/fds across every path!)
  MockKernelState mock;
  BridgeSyscalls ops{};
  ops.open_fn = &MockOpen;
  ops.close_fn = &MockClose;
  ops.ioctl_fn = &MockIoctl;
  ops.ctx = &mock;

  {
    KfdDevice kfd(ops);
    XdnaDevice xdna(ops);

    // Missing device error handling
    auto miss = kfd.Open("/dev/nonexistent", "/dev/dri/renderD128", 4242);
    if (miss.code != BridgeErrorCode::kDeviceUnavailable) {
      std::fprintf(stderr, "FAIL: expected kDeviceUnavailable\n");
      return false;
    }

    auto st1 = kfd.Open("/dev/kfd", "/dev/dri/renderD128", 4242);
    auto st2 = xdna.Open("/dev/accel/accel0");
    if (!st1.Ok() || !st2.Ok()) {
      std::fprintf(stderr, "FAIL: mock device open failed\n");
      return false;
    }

    DmabufBridge bridge(&kfd, &xdna);

    // Path 1: Unified THP host buffer -> XDNA ubuf + KFD USERPTR
    UnifiedThpPool pool;
    if (!pool.Allocate(4096 * 4, true).Ok()) return false;
    {
      BridgedApuBuffer buf;
      auto bst = bridge.BridgeUnifiedHostBuffer(pool.Data(), pool.Size(), true, true, &buf, true);
      if (!bst.Ok() || !buf.Valid() || !buf.used_unified_userptr) {
        std::fprintf(stderr, "FAIL: BridgeUnifiedHostBuffer failed: %s\n", bst.message.c_str());
        return false;
      }
      if (mock.observed_userptr_coherent) {
        std::fprintf(stderr, "FAIL: KFD USERPTR should default to MTYPE_NC (coherent=false)\n");
        return false;
      }
      if (mock.observed_va_tbl_entries != 1 ||
          mock.observed_va_entry_addr != reinterpret_cast<uint64_t>(pool.Data()) ||
          mock.observed_va_entry_len != pool.Size()) {
        std::fprintf(stderr, "FAIL: XDNA ubuf va_tbl wire mismatch\n");
        return false;
      }
      if (buf.xdna_bo.XdnaAddr() == 0) {
        std::fprintf(stderr, "FAIL: missing xdna_addr from GET_BO_INFO\n");
        return false;
      }
    }
    if (!mock.active_kfd_handles.empty() || !mock.mapped_kfd_handles.empty() ||
        !mock.active_xdna_gems.empty()) {
      std::fprintf(stderr, "FAIL: RAII leak after BridgeUnifiedHostBuffer\n");
      return false;
    }

    // Path 1 failure rollback: KFD fails after XDNA succeeds -> XDNA handle auto-closed!
    mock.fail_kfd_userptr = true;
    {
      BridgedApuBuffer buf;
      auto bst = bridge.BridgeUnifiedHostBuffer(pool.Data(), pool.Size(), true, true, &buf, true);
      if (bst.Ok() || !mock.active_xdna_gems.empty()) {
        std::fprintf(stderr, "FAIL: XDNA handle leaked on KFD failure rollback\n");
        return false;
      }
    }
    mock.fail_kfd_userptr = false;

    // Path 2: KFD GTT -> AMDKFD_IOC_EXPORT_DMABUF -> XDNA va_tbl(dmabuf_fd, 0)
    {
      KfdBoHandle gtt;
      if (!kfd.AllocGttBo(0x200000000ULL, 4096, true, &gtt).Ok()) return false;
      UniqueFd dmabuf;
      XdnaBoHandle xbo;
      auto bst = bridge.BridgeKfdBoToXdna(gtt, &dmabuf, &xbo);
      if (!bst.Ok() || !dmabuf.Valid() || !xbo.Valid()) {
        std::fprintf(stderr, "FAIL: BridgeKfdBoToXdna failed: %s\n", bst.message.c_str());
        return false;
      }
      if (mock.observed_va_tbl_entries != 0 || mock.observed_va_tbl_dmabuf_fd != dmabuf.Get()) {
        std::fprintf(stderr, "FAIL: XDNA dmabuf va_tbl wire mismatch\n");
        return false;
      }
      KfdDmabufInfo info{};
      if (!kfd.QueryDmabufInfo(dmabuf.Get(), &info).Ok() || info.size != 4096) {
        std::fprintf(stderr, "FAIL: QueryDmabufInfo failed\n");
        return false;
      }
    }

    // Path 2 booted 00f877d561 -EFAULT trap detection + zero leaks
    mock.fail_xdna_dmabuf_with_efault = true;
    {
      KfdBoHandle gtt;
      if (!kfd.AllocGttBo(0x200000000ULL, 4096, false, &gtt).Ok()) return false;
      UniqueFd dmabuf;
      XdnaBoHandle xbo;
      auto bst = bridge.BridgeKfdBoToXdna(gtt, &dmabuf, &xbo);
      if (bst.code != BridgeErrorCode::kKernelDmabufPrefaultBug) {
        std::fprintf(stderr, "FAIL: expected kKernelDmabufPrefaultBug on -EFAULT, got %d\n",
                     static_cast<int>(bst.code));
        return false;
      }
    }
    mock.fail_xdna_dmabuf_with_efault = false;

    // Path 3: XDNA SHMEM -> PRIME_HANDLE_TO_FD -> KFD IMPORT_DMABUF
    {
      XdnaBoHandle shmem;
      if (!xdna.CreateShmemBo(4096, &shmem).Ok()) return false;
      UniqueFd dmabuf;
      KfdBoHandle kbo;
      auto bst = bridge.BridgeXdnaBoToKfd(shmem, 0x300000000ULL, true, &dmabuf, &kbo);
      if (!bst.Ok() || !dmabuf.Valid() || !kbo.Valid()) {
        std::fprintf(stderr, "FAIL: BridgeXdnaBoToKfd failed: %s\n", bst.message.c_str());
        return false;
      }
    }

    // Proactive RLIMIT_MEMLOCK check (>16 GiB exceeds any finite memlock limit unless unlimited)
    if (caps.memlock_soft_bytes < kApuMaxPoolBytes) {
      XdnaBoHandle xbo;
      auto mst = xdna.ImportUserptrUbuf(pool.Data(),
                                        static_cast<size_t>(caps.memlock_soft_bytes + 4096ULL),
                                        &xbo, /*skip_memlock_check=*/false);
      if (mst.code != BridgeErrorCode::kMemlockExceeded) {
        std::fprintf(stderr, "FAIL: expected kMemlockExceeded\n");
        return false;
      }
    }
  }

  if (!mock.open_fds.empty() || !mock.active_kfd_handles.empty() ||
      !mock.mapped_kfd_handles.empty() || !mock.active_xdna_gems.empty()) {
    std::fprintf(stderr,
                 "FAIL: RAII resource leak! open_fds=%zu kfd=%zu mapped=%zu xdna=%zu\n",
                 mock.open_fds.size(), mock.active_kfd_handles.size(),
                 mock.mapped_kfd_handles.size(), mock.active_xdna_gems.size());
    return false;
  }

  std::printf("  [PASS] DmabufBridge unit + RAII + fallback checks: 0 leaked handles, 0 leaked fds\n");
  return true;
}

bool RunLiveOnePageSmoke() {
  std::printf("=== [3] Live 1-Page Hardware DMABUF/UBUF Smoke Test ===\n");
  KfdDevice kfd;
  XdnaDevice xdna;
  auto kst = kfd.Open();
  auto xst = xdna.Open();
  if (!kst.Ok() || !xst.Ok()) {
    std::printf("  [INFO] Live device open unavailable: kfd=(%s) xdna=(%s)\n",
                kst.message.c_str(), xst.message.c_str());
    return true;
  }

  UnifiedThpPool pool;
  auto pst = pool.Allocate(4096, true);
  if (!pst.Ok()) {
    std::fprintf(stderr, "FAIL: 4K pool alloc failed: %s\n", pst.message.c_str());
    return false;
  }

  DmabufBridge bridge(&kfd, &xdna);
  BridgedApuBuffer unified;
  auto ust = bridge.BridgeUnifiedHostBuffer(pool.Data(), 4096, true, true, &unified, false);
  std::printf("  live unified THP (4K USERPTR+ubuf): %s (user_vaddr=0x%llx, gem=%u, kfd_hdl=0x%llx)\n",
              ust.Ok() ? "PASS" : "FALLBACK",
              static_cast<unsigned long long>(unified.xdna_bo.UserVaddr()),
              unified.xdna_bo.GemHandle(),
              static_cast<unsigned long long>(unified.kfd_bo.Handle()));

  XdnaBoHandle shmem;
  auto sst = xdna.CreateShmemBo(4096, &shmem);
  if (sst.Ok()) {
    UniqueFd dfd;
    auto est = xdna.ExportDmabuf(shmem, &dfd);
    std::printf("  live XDNA SHMEM -> PRIME dmabuf fd: %s (fd=%d, msg=%s)\n",
                est.Ok() ? "PASS" : "FAIL", dfd.Get(), est.message.c_str());
    if (!est.Ok()) return false;
  }
  return ust.Ok();
}

}  // namespace

int main(int argc, char** argv) {
  std::string real_l5_bin;
  bool live_smoke = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--real-l5-bin") == 0 && i + 1 < argc) {
      real_l5_bin = argv[++i];
    } else if (std::strcmp(argv[i], "--live-dmabuf-smoke") == 0) {
      live_smoke = true;
    }
  }

  if (!TestDsaExactPruner(real_l5_bin)) return 1;
  if (!TestDmabufBridgeUnit()) return 2;
  if (live_smoke && !RunLiveOnePageSmoke()) return 3;

  const double peak_rss = GetPeakRssGib();
  std::printf("ALL C++ TESTS PASSED (peak_RSS=%.2f GiB <= 8.00 GiB)\n", peak_rss);
  if (peak_rss > 8.0) {
    std::fprintf(stderr, "FAIL: peak RSS %.2f GiB exceeded 8.0 GiB cap!\n", peak_rss);
    return 4;
  }
  return 0;
}
