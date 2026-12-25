// Copyright 2026 NemoChonk-16G Contributors
// Comprehensive C++20 verification & benchmark suite for DraftMinmaxEngine:
//   1. Real 232.12 MiB dflash2_pruned.bin manifest + <= 16.000 GiB budget gate
//   2. 100% bit-exact greedy verification across 2,000 sequences (chains + micro-trees)
//   3. 100% mathematically exact stochastic Sequoia/Leviathan tree rejection sampling
//      + exact Xoshiro256++ PRNG rollback (60,000 MC trials, chi2 & TVD gate)
//   4. 0-ULP memcmp == 0 rollback across ALL 32 GDP layers (GdpSpecRing) +
//      Twig DeltaProduct (gdp_hh=3) Tree-WY + ALL 8 DSA hot-KV layers (wrap-around!)
//   5. Zero-regression high-entropy / adversarial guard + throughput-optimal
//      hybrid arbitration (OmniSuffix <-> DFlash2 PEARL async <-> NVMe-Sequoia tree)
//   6. SSD MoE expert-union batching amortization + SpecFit mid-layer truncation

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

#include "draft_minmax.h"

namespace {

#define CHECK(cond, msg)                                                   \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, msg); \
      std::exit(1);                                                        \
    }                                                                      \
  } while (0)

void Test1_ManifestAndMemoryBudget() {
  nc16::DraftMinmaxConfig cfg;
  nc16::DraftMinmaxEngine eng(cfg);

  const char* paths[] = {
      "/home/q/Development/Projects/nemochonk-16g/models/dflash2-nemochonk/dflash2_pruned.bin",
      "models/dflash2-nemochonk/dflash2_pruned.bin",
  };
  bool loaded = false;
  std::string err;
  for (const char* p : paths) {
    if (std::filesystem::exists(p)) {
      CHECK(eng.LoadDFlash2Manifest(p, &err), err.c_str());
      loaded = true;
      break;
    }
  }
  if (loaded) {
    const auto& h = eng.DFlash2Header();
    CHECK(h.valid, "header must be valid");
    CHECK(h.hidden_size == 3072u, "hidden_size == 3072");
    CHECK(h.ffn_dim == 8192u, "ffn_dim == 8192");
    CHECK(h.num_layers == 5u, "num_layers == 5");
    CHECK(h.n_tensors == 78u, "n_tensors == 78");
    CHECK(std::strcmp(h.quant_scheme, "q3_g64") == 0, "quant_scheme == q3_g64");
    CHECK(h.file_bytes == 243393039ULL, "exact 232.118 MiB file size");
    std::printf("[PASS 1a] Real dflash2_pruned.bin parsed: %.3f MiB (%s, FFN=%u, %u tensors)\n",
                h.file_bytes / (1024.0 * 1024.0), h.quant_scheme, h.ffn_dim, h.n_tensors);
  } else {
    std::printf("[NOTE 1a] dflash2_pruned.bin not on disk; using default 232.12 MiB budget\n");
  }

  // Account for GdpSpecRing (32L BF16 S + K=16 deltas = ~28.8 MiB) + DsaKvRollback (256 KiB)
  const auto b = eng.MemoryBudget(29ULL * 1024 * 1024);
  CHECK(b.within_cap, "total RSS budget must stay strictly <= 16.000 GiB");
  CHECK(b.total_bytes <= nc16::kHardRssCapBytes, "total_bytes <= 16.000 GiB");
  CHECK(b.expert_cache_slots >= 3540u, "resident expert slots >= 3540");
  std::printf("[PASS 1b] Hard <= 16.00 GiB budget verified: %.4f GiB total (%u resident slots, %u evicted, DsaRollback=%.1f KiB)\n",
              b.total_bytes / (1024.0 * 1024.0 * 1024.0), b.expert_cache_slots,
              b.evicted_experts, b.dsa_kv_rollback_bytes / 1024.0);
}

void Test2_BitExactGreedyChainsAndTrees() {
  constexpr uint32_t V = 64;
  std::mt19937_64 rng(0xD8AF72026ULL);
  std::uniform_real_distribution<float> dist(-3.0f, 3.0f);

  uint64_t total_mismatches = 0;
  uint64_t sibling_accepts = 0;

  for (int seq = 0; seq < 2000; ++seq) {
    // Build a deterministic target sequence of length 24 driven by state hash.
    nc16::DraftTreeProposal prop;
    const bool make_tree = (seq % 2 == 1);
    const uint32_t spine = 1u + static_cast<uint32_t>(seq % 10);
    prop.num_nodes = spine + 1u;
    prop.draft_len = spine;
    prop.spine_len = spine;
    prop.tokens[0] = static_cast<int32_t>(rng() % V);
    prop.parent[0] = -1;
    prop.depth[0] = 0;
    for (uint32_t j = 1u; j <= spine; ++j) {
      prop.tokens[j] = static_cast<int32_t>(rng() % V);
      prop.parent[j] = static_cast<int32_t>(j - 1u);
      prop.depth[j] = static_cast<uint8_t>(j);
    }
    if (make_tree && prop.num_nodes + 3u <= nc16::kDraftMinmaxMaxK) {
      prop.is_tree = true;
      for (uint32_t f = 0; f < 3u && f < spine; ++f) {
        const uint32_t u = prop.num_nodes++;
        prop.draft_len++;
        int32_t sib = static_cast<int32_t>((prop.tokens[f + 1u] + 1 + (rng() % 5)) % V);
        prop.tokens[u] = sib;
        prop.parent[u] = static_cast<int32_t>(f);
        prop.depth[u] = static_cast<uint8_t>(f + 1u);
      }
    }

    // Generate deterministic logits per tree node (depending strictly on its path!).
    std::vector<float> logits(static_cast<size_t>(prop.num_nodes) * V);
    std::vector<int32_t> true_argmax(prop.num_nodes);
    for (uint32_t u = 0; u < prop.num_nodes; ++u) {
      for (uint32_t v = 0; v < V; ++v) logits[u * V + v] = dist(rng);
      // Force interesting acceptance rates: 60% match spine, 20% match sibling, 20% reject
      const uint32_t roll = static_cast<uint32_t>(rng() % 10);
      if (roll < 6 && u < spine) {
        logits[u * V + prop.tokens[u + 1u]] = 10.0f;
      } else if (roll < 8 && prop.is_tree) {
        for (uint32_t c = spine + 1u; c < prop.num_nodes; ++c) {
          if (prop.parent[c] == static_cast<int32_t>(u)) {
            logits[u * V + prop.tokens[c]] = 11.0f;
            break;
          }
        }
      }
      int32_t best = 0;
      float bv = logits[u * V];
      for (uint32_t v = 1; v < V; ++v) {
        if (logits[u * V + v] > bv) {
          bv = logits[u * V + v];
          best = static_cast<int32_t>(v);
        }
      }
      true_argmax[u] = best;
    }

    auto res = nc16::VerifyTreeGreedyExact(prop, logits.data(), V);
    if (res.took_sibling_branch) sibling_accepts++;

    // Reference K=1 greedy rollout along the exact same prefix!
    uint32_t cur = 0;
    for (uint32_t step = 0; step < res.emitted_count; ++step) {
      const int32_t ref_tok = true_argmax[cur];
      if (res.emitted_tokens[step] != ref_tok) total_mismatches++;
      CHECK(res.accepted_nodes[step] == cur, "accepted_nodes path mismatch");
      if (step + 1u < res.emitted_count) {
        const uint32_t next_u = res.accepted_nodes[step + 1u];
        CHECK(prop.parent[next_u] == static_cast<int32_t>(cur),
              "accepted child parent pointer mismatch");
        CHECK(prop.tokens[next_u] == ref_tok,
              "accepted child token must equal exact target argmax");
        cur = next_u;
      }
    }
  }
  CHECK(total_mismatches == 0ULL, "zero greedy mismatches across 2,000 sequences");
  CHECK(sibling_accepts > 100ULL, "sibling branch acceptance must be exercised");
  std::printf("[PASS 2] 2,000 greedy chain+micro-tree sequences: 0 mismatches (%llu sibling accepts)\n",
              static_cast<unsigned long long>(sibling_accepts));
}

void Test3_BitExactStochasticTreeAndRngRollback() {
  constexpr uint32_t V = 16;
  // Exact target probability distribution over V=16 tokens.
  const float p_target[V] = {
      0.24f, 0.18f, 0.14f, 0.10f, 0.08f, 0.06f, 0.05f, 0.04f,
      0.03f, 0.02f, 0.015f, 0.012f, 0.010f, 0.009f, 0.008f, 0.006f};

  // Multi-branch NVMe-Sequoia tree: root 0 has 3 children (tokens 0, 1, 2).
  nc16::DraftTreeProposal prop;
  prop.num_nodes = 4;
  prop.draft_len = 3;
  prop.spine_len = 1;
  prop.is_tree = true;
  prop.tokens[0] = 7;
  prop.parent[0] = -1;
  prop.tokens[1] = 0;
  prop.parent[1] = 0;
  prop.tokens[2] = 1;
  prop.parent[2] = 0;
  prop.tokens[3] = 2;
  prop.parent[3] = 0;

  // All nodes use p_target for the distribution test; inspect first emitted token!
  std::vector<float> probs_flat(prop.num_nodes * V);
  for (uint32_t u = 0; u < prop.num_nodes; ++u) {
    std::memcpy(probs_flat.data() + u * V, p_target, V * sizeof(float));
  }

  constexpr int kTrials = 60000;
  uint64_t counts[V] = {};
  uint64_t sib_hits = 0;
  nc16::ExactRng rng(0x123456789ABCDEF0ULL);

  for (int t = 0; t < kTrials; ++t) {
    auto res = nc16::VerifyTreeStochasticExact(prop, probs_flat.data(), V, &rng);
    CHECK(res.emitted_count >= 1u, "must emit >= 1 token");
    CHECK(res.emitted_tokens[0] >= 0 && res.emitted_tokens[0] < static_cast<int32_t>(V),
          "emitted token in vocab");
    counts[res.emitted_tokens[0]]++;
    if (res.took_sibling_branch) sib_hits++;
  }

  double chi2 = 0.0;
  double tvd = 0.0;
  for (uint32_t v = 0; v < V; ++v) {
    const double exp_c = static_cast<double>(kTrials) * p_target[v];
    const double obs_c = static_cast<double>(counts[v]);
    chi2 += (obs_c - exp_c) * (obs_c - exp_c) / exp_c;
    tvd += 0.5 * std::fabs(obs_c / kTrials - p_target[v]);
  }
  // df=15 -> p=0.001 critical value is 37.697; well-calibrated exact sampler stays < 28.
  CHECK(chi2 < 35.0, "Sequoia stochastic tree chi2 must pass exactness gate");
  CHECK(tvd < 0.008, "Sequoia stochastic tree TVD < 0.008");
  CHECK(sib_hits > 10000ULL, "multi-sibling stochastic accepts exercised");

  // Exact Xoshiro256++ PRNG checkpoint/rollback parity
  nc16::ExactRng r1(0xCAFEBABEULL), r2(0xCAFEBABEULL);
  const auto saved = r1.SaveState();
  auto tmp = nc16::VerifyTreeStochasticExact(prop, probs_flat.data(), V, &r1);
  (void)tmp;
  r1.RestoreState(saved);
  for (int i = 0; i < 64; ++i) {
    CHECK(r1.NextU64() == r2.NextU64(), "exact Xoshiro256++ rollback bit-for-bit");
  }
  std::printf("[PASS 3] 60,000 Sequoia/Leviathan tree trials: chi2=%.3f (<35), tvd=%.5f (<0.008), sib_hits=%llu, PRNG rollback=EXACT\n",
              chi2, tvd, static_cast<unsigned long long>(sib_hits));
}

void Test4_Exact32LGdpAndTwigAnd8LDsaWrapRollback() {
  // (a) Full 32-layer GdpSpecRing rollback (NemoChonk-Nano 32L x 24H x 128K x 64V -> memcmp == 0!)
  nc16::GdpSpecRingConfig gcfg;
  gcfg.n_layers = 32;
  gcfg.n_heads = 24;
  gcfg.n_hh = 3;
  gcfg.k_dim = 128;
  gcfg.v_dim = 64;
  gcfg.conv_width = 0;
  gcfg.max_k = 8;
  gcfg.state_precision = nc16::GdpStatePrecision::kFp32;
  gcfg.delta_precision = nc16::GdpStatePrecision::kFp32;
  gcfg.replay_threads = 4;

  nc16::GdpSpecRing ring(gcfg);
  const uint64_t sb = ring.StateBytes();
  CHECK(sb == 32ULL * 24 * 128 * 64 * 4, "exact 32L FP32 GDP state size = 24 MiB");
  std::vector<uint8_t> init_state(sb);
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> fdist(-0.5f, 0.5f);
  {
    auto* fp = reinterpret_cast<float*>(init_state.data());
    for (size_t i = 0; i < sb / 4; ++i) fp[i] = fdist(rng);
  }

  constexpr uint32_t K = 6;
  const size_t k_elems = static_cast<size_t>(ring.DeltaKElems());
  const size_t v_elems = static_cast<size_t>(ring.DeltaVElems());
  const size_t a_elems = static_cast<size_t>(ring.DeltaAlphaElems());
  const size_t b_elems = static_cast<size_t>(ring.DeltaBetaElems());
  std::vector<std::vector<float>> ks(K, std::vector<float>(k_elems));
  std::vector<std::vector<float>> vs(K, std::vector<float>(v_elems));
  std::vector<std::vector<float>> as(K, std::vector<float>(a_elems));
  std::vector<std::vector<float>> bs(K, std::vector<float>(b_elems));
  for (uint32_t t = 0; t < K; ++t) {
    for (auto& x : ks[t]) x = fdist(rng) * 0.1f;
    for (auto& x : vs[t]) x = fdist(rng) * 0.5f;
    for (auto& x : as[t]) x = 0.85f + 0.1f * std::fabs(fdist(rng));
    for (auto& x : bs[t]) x = 0.15f + 0.2f * std::fabs(fdist(rng));
  }

  const uint32_t test_acc[] = {0u, 1u, 3u, 5u, K};
  double max_rb_ms = 0.0;
  for (uint32_t a : test_acc) {
    std::vector<uint8_t> live = init_state;
    std::vector<uint8_t> ref = init_state;
    CHECK(ring.BeginSpecStep(live.data(), sb) == 0, "BeginSpecStep");
    for (uint32_t t = 0; t < K; ++t) {
      CHECK(ring.StepAndRecord(live.data(), sb, ks[t].data(), vs[t].data(),
                               as[t].data(), bs[t].data()) == 0,
            "StepAndRecord");
    }
    double rb_ms = 0.0;
    CHECK(ring.CommitOrRollback(live.data(), sb, a, K, &rb_ms) == 0,
          "CommitOrRollback");
    if (rb_ms > max_rb_ms) max_rb_ms = rb_ms;
    for (uint32_t t = 0; t < a; ++t) {
      CHECK(ring.ApplyStepDirect(ref.data(), sb, ks[t].data(), vs[t].data(),
                                 as[t].data(), bs[t].data()) == 0,
            "ApplyStepDirect");
    }
    CHECK(std::memcmp(live.data(), ref.data(), sb) == 0,
          "32L GDP rollback MUST be 0-ULP memcmp == 0 vs K=1!");
  }

  // (b) Twig DeltaProduct (gdp_hh=3) Tree-WY exactness on a 12-node branching tree!
  constexpr uint32_t H = 4, KD = 16, VD = 12, HH = 3, W = 12;
  const int32_t tree_parent[W] = {-1, 0, 1, 2, 3, 4, 0, 6, 1, 8, 2, 3};
  const uint32_t commit_path[4] = {0, 1, 8, 9};
  std::vector<float> s_pre(H * KD * VD);
  std::vector<float> q_all(W * H * KD), k_all(W * H * HH * KD),
      v_all(W * H * HH * VD), b_all(W * H * HH), a_all(W * H);
  for (auto& x : s_pre) x = fdist(rng);
  for (auto& x : q_all) x = fdist(rng);
  for (auto& x : k_all) x = fdist(rng) * 0.2f;
  for (auto& x : v_all) x = fdist(rng);
  for (auto& x : b_all) x = 0.1f + 0.3f * std::fabs(fdist(rng));
  for (auto& x : a_all) x = 0.85f + 0.1f * std::fabs(fdist(rng));

  std::vector<float> y_twig(W * H * VD, 0.0f), s_commit_twig(H * KD * VD, 0.0f);
  nc16::DeltaProductTreeVerifyExact(
      H, KD, VD, HH, W, tree_parent, s_pre.data(), q_all.data(), k_all.data(),
      v_all.data(), b_all.data(), a_all.data(), y_twig.data(), commit_path, 4u,
      s_commit_twig.data());

  // Sequential branch-cloning ground truth
  std::vector<std::vector<float>> s_node(W, s_pre);
  std::vector<float> y_ref(W * H * VD, 0.0f);
  for (uint32_t u = 0; u < W; ++u) {
    s_node[u] = (tree_parent[u] < 0) ? s_pre : s_node[tree_parent[u]];
    nc16::DeltaProductStepExact(
        H, KD, VD, HH, s_node[u].data(),
        q_all.data() + u * H * KD, k_all.data() + u * H * HH * KD,
        v_all.data() + u * H * HH * VD, b_all.data() + u * H * HH,
        a_all.data() + u * H, y_ref.data() + u * H * VD);
  }
  float max_y_err = 0.0f, max_s_err = 0.0f;
  for (size_t i = 0; i < y_ref.size(); ++i)
    max_y_err = std::max(max_y_err, std::fabs(y_twig[i] - y_ref[i]));
  for (size_t i = 0; i < s_commit_twig.size(); ++i)
    max_s_err = std::max(max_s_err, std::fabs(s_commit_twig[i] - s_node[9][i]));
  CHECK(max_y_err < 2e-6f, "Twig DeltaProduct (gdp_hh=3) output max_err < 2e-6");
  CHECK(max_s_err < 2e-6f, "Twig DeltaProduct commit state max_err < 2e-6");

  // (c) Full 8-layer DSA Hot-KV rollback across circular ring wrap-around (memcmp == 0!)
  constexpr uint32_t kDsaL = 8, kRingTok = 32, kDim = 256, kStartPos = 28, kSpec = 10;
  std::vector<float> hot_kv_init(kDsaL * 2 * kRingTok * kDim);
  for (size_t i = 0; i < hot_kv_init.size(); ++i) hot_kv_init[i] = fdist(rng);

  nc16::DsaKvRollbackRing dsa_ring(kDsaL, 16, kDim);
  CHECK(dsa_ring.MemoryBytes() <= 300ULL * 1024, "DsaKvRollbackRing <= 300 KiB");
  const uint64_t layer_f = static_cast<uint64_t>(kRingTok) * kDim;

  for (uint32_t a : {0u, 1u, 4u, 7u, kSpec}) {
    std::vector<float> live_kv = hot_kv_init;
    std::vector<float> ref_kv = hot_kv_init;
    dsa_ring.BeginStep();
    for (uint32_t l = 0; l < kDsaL; ++l) {
      for (uint32_t t = 0; t < kSpec; ++t) {
        const uint32_t sp = (kStartPos + t) % kRingTok;
        float* k_dst = live_kv.data() + (l * 2ULL) * layer_f + sp * kDim;
        float* v_dst = live_kv.data() + (l * 2ULL + 1ULL) * layer_f + sp * kDim;
        CHECK(dsa_ring.SaveBeforeWrite(l, t, sp, k_dst, v_dst) == 0, "SaveBeforeWrite");
        for (uint32_t d = 0; d < kDim; ++d) {
          k_dst[d] = static_cast<float>(l * 1000 + t * 10 + d);
          v_dst[d] = static_cast<float>(-(int)(l * 1000 + t * 10 + d));
        }
      }
    }
    dsa_ring.CommitOrRollback(a, live_kv.data(), kRingTok);

    // Reference: write ONLY accepted tokens 0..a-1!
    for (uint32_t l = 0; l < kDsaL; ++l) {
      for (uint32_t t = 0; t < a; ++t) {
        const uint32_t sp = (kStartPos + t) % kRingTok;
        float* k_dst = ref_kv.data() + (l * 2ULL) * layer_f + sp * kDim;
        float* v_dst = ref_kv.data() + (l * 2ULL + 1ULL) * layer_f + sp * kDim;
        for (uint32_t d = 0; d < kDim; ++d) {
          k_dst[d] = static_cast<float>(l * 1000 + t * 10 + d);
          v_dst[d] = static_cast<float>(-(int)(l * 1000 + t * 10 + d));
        }
      }
    }
    CHECK(std::memcmp(live_kv.data(), ref_kv.data(),
                      live_kv.size() * sizeof(float)) == 0,
          "8L DSA hot-KV wrap-around rollback MUST be 0-ULP memcmp == 0!");
  }
  std::printf("[PASS 4] 32L GdpSpecRing (memcmp==0, max_rb=%.2fms) + Twig gdp_hh=3 Tree-WY (y_err=%.2e, s_err=%.2e) + 8L DSA wrap rollback (memcmp==0, %.1f KiB)\n",
              max_rb_ms, max_y_err, max_s_err, dsa_ring.MemoryBytes() / 1024.0);
}

void Test5_HybridArbitrationZeroRegressionAndMicroTree() {
  nc16::DraftMinmaxConfig cfg;
  cfg.max_k = 12;
  cfg.dflash2_draft_ms = 5.064;
  cfg.enable_omni_suffix = true;
  cfg.enable_dflash2 = true;
  cfg.enable_pearl_async = true;
  cfg.enable_micro_tree = true;

  nc16::DraftMinmaxEngine eng(cfg);

  // (a) High-entropy / adversarial stream MUST drop cleanly to K=1 (0% regression!).
  eng.SetDFlash2Callback([](const int32_t*, uint32_t, uint32_t blen) {
    nc16::DFlash2CandidateBlock blk;
    blk.count = std::min<uint32_t>(blen, 8u);
    for (uint32_t i = 0; i < blk.count; ++i) {
      blk.tokens[i] = 100 + static_cast<int32_t>(i);
      blk.probs[i] = 0.22f;       // Low confidence
      blk.entropies[i] = 0.85f;   // High entropy!
    }
    return blk;
  });
  std::vector<int32_t> rand_prompt(128);
  for (int i = 0; i < 128; ++i) rand_prompt[i] = 5000 + i * 37;
  eng.AppendSessionTokens(rand_prompt.data(), 128, true);
  uint32_t k1_drops = 0;
  for (int s = 0; s < 50; ++s) {
    auto p = eng.Propose();
    if (p.draft_len == 0u) k1_drops++;
    int32_t next_t = 20000 + s * 53;
    eng.AppendSessionTokens(&next_t, 1, false);
  }
  CHECK(k1_drops == 50u, "high-entropy stream must drop 100% to K=1 (0% regression)");

  // (b) Strong repetitive/code span -> OmniSuffix-2026 preempts DFlash2 (< 0.1 ms, 0 NPU calls!)
  eng.Reset(true, true);
  std::atomic<uint32_t> npu_calls{0};
  eng.SetDFlash2Callback([&npu_calls](const int32_t*, uint32_t, uint32_t blen) {
    npu_calls.fetch_add(1);
    nc16::DFlash2CandidateBlock blk;
    blk.count = std::min<uint32_t>(blen, 8u);
    for (uint32_t i = 0; i < blk.count; ++i) {
      blk.tokens[i] = 900 + static_cast<int32_t>(i);
      blk.probs[i] = 0.78f;
      blk.entropies[i] = 0.25f;
    }
    return blk;
  });
  std::vector<int32_t> code_pat = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21};
  std::vector<int32_t> code_ctx;
  for (int r = 0; r < 3; ++r)
    code_ctx.insert(code_ctx.end(), code_pat.begin(), code_pat.end());
  // End right after {10..15} so exact L>=6 SAM match predicts {16..21}!
  code_ctx.insert(code_ctx.end(), code_pat.begin(), code_pat.begin() + 6);
  eng.AppendSessionTokens(code_ctx.data(), static_cast<uint32_t>(code_ctx.size()), true);
  auto p_omni = eng.Propose();
  CHECK(p_omni.backend == nc16::DraftBackendKind::kOmniSuffixSam,
        "strong L>=6 code span must select OmniSuffix-2026");
  CHECK(p_omni.draft_len >= 4u, "OmniSuffix-2026 must draft >= 4 tokens");
  CHECK(npu_calls.load() == 0u, "strong OmniSuffix match must skip NPU completely (0 NPU calls)");

  // (c) Novel reasoning span -> DFlash2 + PEARL async overlap (0.0 ms exposed on full accept!)
  eng.Reset(true, true);
  npu_calls.store(0);
  eng.SetDFlash2Callback([&npu_calls](const int32_t* ctx, uint32_t len, uint32_t blen) {
    npu_calls.fetch_add(1);
    int32_t last = (len > 0) ? ctx[len - 1] : 0;
    nc16::DFlash2CandidateBlock blk;
    blk.count = std::min<uint32_t>(blen, 8u);
    for (uint32_t i = 0; i < blk.count; ++i) {
      blk.tokens[i] = last + 1 + static_cast<int32_t>(i);
      blk.probs[i] = (i < 3) ? 0.97f : 0.35f;
      blk.entropies[i] = (i < 3) ? 0.08f : 0.78f;
    }
    return blk;
  });
  int32_t start_tok = 1000;
  eng.AppendSessionTokens(&start_tok, 1, true);
  auto p1 = eng.Propose();
  CHECK(p1.backend == nc16::DraftBackendKind::kDFlash2Fresh, "novel span selects DFlash2");
  CHECK(p1.draft_len == 3u, "adaptive K stops cleanly before high-entropy token 3");
  uint64_t jid = eng.LaunchPostVerifyAsync(p1);
  CHECK(jid > 0, "PEARL post-verify async job launched");

  // Target agrees with all 3 spine drafts AND bonus token matches next_blk[0]!
  std::vector<int32_t> emitted = {1001, 1002, 1003, 1004};
  eng.ObserveExternalVerification(p1, p1.draft_len, p1.draft_len, emitted.data(),
                                  static_cast<uint32_t>(emitted.size()), jid, true);
  CHECK(eng.HasPearlCachedDraft(), "PEARL post-verify must cache next block on full accept");
  auto p2 = eng.Propose();
  CHECK(p2.backend == nc16::DraftBackendKind::kDFlash2PearlAsync,
        "next step must hit PEARL async pre-drafted cache!");
  CHECK(p2.exposed_draft_ms == 0.0, "PEARL hit must have 0.0 ms exposed draft latency!");

  // (d) NVMe-Sequoia micro-tree: rejects cold sibling (~115 MiB), admits cache-resident sibling!
  eng.Reset(true, true);
  int32_t hot_sib = 4242;
  int32_t hot_exps[10] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
  // Teach H-OPT that token 4242 routes strictly to resident experts 0..9 across M00..M05!
  for (int rep = 0; rep < 3; ++rep) {
    for (uint32_t l = 0; l < 6; ++l) eng.ObserveLayerRouting(hot_sib, l, hot_exps, 10);
  }
  std::vector<uint8_t> res_mask(6 * 512, 0);
  for (uint32_t l = 0; l < 6; ++l) {
    for (int e = 0; e < 10; ++e) res_mask[l * 512 + e] = 1;  // 100% cache-resident!
  }
  eng.SetDFlash2Callback([hot_sib](const int32_t*, uint32_t, uint32_t) {
    nc16::DFlash2CandidateBlock blk;
    blk.count = 4;
    blk.tokens[0] = 3001; blk.probs[0] = 0.65f; blk.sib_tokens[0] = hot_sib; blk.sib_probs[0] = 0.30f; blk.entropies[0] = 0.25f;
    blk.tokens[1] = 3002; blk.probs[1] = 0.85f; blk.sib_tokens[1] = 9999;    blk.sib_probs[1] = 0.12f; blk.entropies[1] = 0.20f;
    blk.tokens[2] = 3003; blk.probs[2] = 0.80f; blk.entropies[2] = 0.22f;
    blk.tokens[3] = 3004; blk.probs[3] = 0.30f; blk.entropies[3] = 0.78f;
    return blk;
  });
  int32_t root_tok = 777;
  eng.AppendSessionTokens(&root_tok, 1, true);
  // Without resident mask -> cold sibling rejected (linear chain).
  auto p_cold = eng.Propose(nullptr);
  CHECK(!p_cold.is_tree, "generic cold sibling (~115 MiB) must be rejected -> linear chain");
  // With resident mask showing hot_sib has 0 cold misses -> admitted as NVMe-Sequoia micro-tree!
  auto p_hot = eng.Propose(res_mask.data());
  CHECK(p_hot.is_tree, "0-cold-miss resident sibling must be admitted as NVMe-Sequoia micro-tree");
  CHECK(p_hot.backend == nc16::DraftBackendKind::kHybridMicroTree, "backend == kHybridMicroTree");

  std::printf("[PASS 5] High-entropy K=1 drop=50/50 (0%% reg), OmniSuffix preempt (0 NPU calls), PEARL 0.0ms hit, NVMe-Sequoia cold-reject/hot-admit=OK\n");
}

void Test6_ExpertUnionAmortizationAndSpecFit() {
  uint8_t res_mask[512] = {};
  for (int e = 0; e < 128; ++e) res_mask[e] = 1;  // 25% hot resident experts

  // Simulate K=8 tokens sharing overlapping cold experts (realistic MoE burst).
  int32_t top10[8 * 10];
  for (int t = 0; t < 8; ++t) {
    for (int j = 0; j < 7; ++j) top10[t * 10 + j] = (t * 3 + j) % 128;  // hot hits
    top10[t * 10 + 7] = 200 + (t % 3);   // shared cold across tokens!
    top10[t * 10 + 8] = 250 + (t % 2);   // shared cold across tokens!
    top10[t * 10 + 9] = 300 + t;         // distinct cold per token
  }
  auto st = nc16::BatchExpertUnionLayer(top10, 8, 10, res_mask, 512);
  CHECK(st.raw_requests == 80u, "raw_requests == 80");
  CHECK(st.raw_cold_misses == 24u, "raw_cold_misses == 24");
  CHECK(st.union_cold_misses == 13u, "union_cold_misses == 13 (3+2+8)");
  CHECK(st.cold_reads_saved == 11u, "11 cold SSD reads amortized away");
  uint32_t sum_m = 0;
  for (uint32_t t = 0; t < 8; ++t) sum_m += st.marginal_cold[t];
  CHECK(sum_m == st.union_cold_misses, "marginal_cold sums strictly to union_cold_misses");

  // Verify SpecFit mid-layer truncation keeps high-confidence K=8 alive while pruning false K=4!
  nc16::DraftMinmaxEngine eng;
  float high_p[8] = {1.0f, 0.95f, 0.90f, 0.85f, 0.81f, 0.77f, 0.73f, 0.69f};
  double cum_high[8] = {};
  uint32_t k_hi = 8;
  for (uint32_t l = 0; l < 28; ++l) {
    k_hi = eng.MidLayerTruncateSpecFit(l, 28, k_hi, high_p, st.marginal_cold, cum_high);
  }
  CHECK(k_hi >= 4u, "SpecFit must NOT crash high-confidence K=8 down to K=1");

  float false_p[4] = {1.0f, 0.20f, 0.04f, 0.01f};
  uint32_t heavy_cold[4] = {2, 3, 3, 3};
  double cum_lo[4] = {};
  uint32_t k_lo = 4;
  for (uint32_t l = 0; l < 28; ++l) {
    k_lo = eng.MidLayerTruncateSpecFit(l, 28, k_lo, false_p, heavy_cold, cum_lo);
  }
  CHECK(k_lo == 1u, "SpecFit must prune false low-confidence K=4 down to K=1");

  std::printf("[PASS 6] SSD Expert-Union amortization: %u->%u cold misses (%.2fx, %u reads saved/layer); SpecFit high-conf K_fin=%u, false K_fin=%u\n",
              st.raw_cold_misses, st.union_cold_misses,
              static_cast<double>(st.raw_cold_misses) / st.union_cold_misses,
              st.cold_reads_saved, k_hi, k_lo);
}

}  // namespace

int main() {
  Test1_ManifestAndMemoryBudget();
  Test2_BitExactGreedyChainsAndTrees();
  Test3_BitExactStochasticTreeAndRngRollback();
  Test4_Exact32LGdpAndTwigAnd8LDsaWrapRollback();
  Test5_HybridArbitrationZeroRegressionAndMicroTree();
  Test6_ExpertUnionAmortizationAndSpecFit();
  std::printf("=== ALL 6 DRAFT_MINMAX C++20 VERIFICATION GATES PASSED ===\n");
  return 0;
}
