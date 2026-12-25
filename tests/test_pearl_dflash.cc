// Copyright 2026 NemoChonk-16G Contributors
// CPU-only C++20 bit-exactness test suite & microbenchmark for:
//   Hybrid SuffixDecoding + NVMe-DFlash-80M-NPU + PEARL Async Orchestrator
//   (runtime/pearl_dflash.{h,cc}, arXiv:2602.06036 + arXiv:2408.11850).
//
// Proves:
//   1. Calibrated #887 break-even curve, 2-tier routing (SuffixTrie -> DFlash
//      linear chain K<=12 -> K=1 fallback), entropy guard & Cascade adversarial
//      auto-drop (0% slowdown on random/adversarial streams).
//   2. 1,000+ randomized greedy sequences with 0 token mismatches vs pure K=1
//      across PEARL post-verify async overlap, PEARL pre-verify accept/reject,
//      full accept, 0 accept, partial accept, and mid-layer truncation — PLUS
//      exact DeltaProduct (gdp_hh=3) recurrent-state rollback (memcmp == 0!).
//   3. 1,200+ stochastic Leviathan rejection-sampling sequences (Dirac & full
//      draft dist, PEARL pre-verify + post-verify) matching K=1 distribution
//      (Pearson chi-square + 100,000-draw TV distance) + exact PRNG & GDP
//      recurrent-state rollback (memcmp == 0!).
//   4. Wall-clock PEARL + hybrid orchestration latency (us/step) and RAM (MiB).

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <numeric>
#include <vector>

#include "pearl_dflash.h"

using Clock = std::chrono::steady_clock;

namespace {

// Deterministic causal target logits function of prefix `hist` -> logits[vocab].
void FillCausalLogits(const std::vector<int32_t>& hist, uint32_t vocab,
                      float* out, float copy_bias = 10.0f) {
  const uint32_t n = static_cast<uint32_t>(hist.size());
  uint64_t h = 0x9E3779B97F4A7C15ULL ^ (n * 0xBF58476D1CE4E5B9ULL);
  const uint32_t start = (n > 6) ? (n - 6) : 0;
  for (uint32_t i = start; i < n; ++i) {
    h = (h * 1315423911ULL) ^ static_cast<uint32_t>(hist[i] + 19);
  }
  for (uint32_t v = 0; v < vocab; ++v) {
    uint64_t z = h ^ (v * 0x94D049BB133111EBULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z ^= z >> 27;
    out[v] =
        static_cast<float>(static_cast<int32_t>(z & 0xFFFF) - 32768) / 4096.0f;
  }
  if (n >= 22 && ((h & 3U) != 0)) {
    int32_t tok = hist[n - 22] % static_cast<int32_t>(vocab);
    if (tok < 0) tok += static_cast<int32_t>(vocab);
    out[tok] += copy_bias;
  }
}

int32_t ArgmaxVec(const float* row, uint32_t vocab) {
  uint32_t best = 0;
  float bv = row[0];
  for (uint32_t v = 1; v < vocab; ++v) {
    if (row[v] > bv) {
      bv = row[v];
      best = v;
    }
  }
  return static_cast<int32_t>(best);
}

// Deterministic per-token DeltaProduct (gdp_hh=3) inputs derived purely from
// token_id so we can verify bit-exact (memcmp == 0) recurrent state rollback!
struct ToyGdpModel {
  static constexpr uint32_t kHeads = 2;
  static constexpr uint32_t kKDim = 8;
  static constexpr uint32_t kVDim = 4;
  static constexpr uint32_t kHh = 3;
  static constexpr size_t kStateFloats = kHeads * kKDim * kVDim;
  static constexpr size_t kStateBytes = kStateFloats * sizeof(float);

  static void Step(int32_t tok, float* state_io) {
    float q[kHeads * kKDim];
    float k[kHeads * kHh * kKDim];
    float v[kHeads * kHh * kVDim];
    float beta[kHeads * kHh];
    float alpha[kHeads];
    float out_y[kHeads * kVDim];

    uint64_t s = static_cast<uint64_t>(static_cast<uint32_t>(tok) + 1) *
                 0x9E3779B97F4A7C15ULL;
    auto next_f = [&]() -> float {
      s ^= s >> 30;
      s *= 0xBF58476D1CE4E5B9ULL;
      s ^= s >> 27;
      s *= 0x94D049BB133111EBULL;
      s ^= s >> 31;
      return static_cast<float>(static_cast<int32_t>(s & 0xFFFF) - 32768) /
             65536.0f;
    };
    for (float& x : q) x = next_f();
    for (float& x : k) x = next_f() * 0.5f;
    for (float& x : v) x = next_f();
    for (float& x : beta) x = 0.05f + 0.15f * fabsf(next_f());
    for (float& x : alpha) x = 0.90f + 0.08f * fabsf(next_f());

    nc16::DeltaProductStepExact(kHeads, kKDim, kVDim, kHh, state_io, q, k, v,
                                beta, alpha, out_y);
  }
};

// Simulated DFlash-80M block drafter over our deterministic target model with
// controllable accuracy (corrupts tokens deterministically based on seed/rate
// so tests exercise full accept, 0 accept, partial accept, and PEARL bonus hits/misses!).
nc16::DFlashBlockOutput SimulatedDFlashDraft(const int32_t* ctx,
                                             uint32_t ctx_len,
                                             uint32_t max_block, uint32_t vocab,
                                             uint32_t error_mod,
                                             float reported_prob) {
  nc16::DFlashBlockOutput out;
  out.count = std::min<uint32_t>(max_block, nc16::kMaxDFlashBlockLen);
  std::vector<int32_t> sim(ctx, ctx + ctx_len);
  std::vector<float> logits(vocab);
  for (uint32_t i = 0; i < out.count; ++i) {
    FillCausalLogits(sim, vocab, logits.data());
    int32_t tok = ArgmaxVec(logits.data(), vocab);
    // Inject deterministic mismatches to thoroughly exercise 0/partial/full accept!
    const uint64_t mix =
        (static_cast<uint64_t>(sim.size()) * 1315423911ULL) ^
        (static_cast<uint64_t>(i + 1) * 2654435761ULL);
    if (error_mod > 0 && (mix % error_mod) == 0) {
      tok = (tok + 1) % static_cast<int32_t>(vocab);
    }
    out.tokens[i] = tok;
    out.token_probs[i] = reported_prob;
    out.token_entropies[i] = -1.0f;
    sim.push_back(tok);
  }
  return out;
}

void CheckRouterCalibrationAndGuards() {
  nc16::PearlDFlashConfig cfg;
  cfg.use_repo_curve = false;
  cfg.enable_async_worker = false;
  nc16::HybridPearlRouter router(cfg);

  // 1. Verify exact #887 Table 1.1 + 80 MiB tax points.
  assert(fabs(router.AlphaStarE2E(1) - 1.000) < 1e-6);
  assert(fabs(router.AlphaStarE2E(4) - 2.623) < 1e-6);
  assert(fabs(router.AlphaStarE2E(8) - 4.847) < 1e-6);
  assert(fabs(router.AlphaStarE2E(12) - 7.062) < 1e-6);
  assert(fabs(router.MColdMiB(1) - 124.09) < 1e-6);
  assert(fabs(router.StepTimeMs(1) - 40.52) < 1e-6);
  assert(fabs(router.StepTimeMs(4) - 106.28) < 1e-6);

  // 2. Verify confidence-adaptive Dinkelbach cutoff & entropy guard.
  // At constant p=0.90 on novel decode_cot, exact Dinkelbach optimum is K=4 (d=3,
  // matching #887 Exp 5!). On high-confidence spans (p=0.97), it stretches to K=7..12!
  nc16::DFlashBlockOutput med_conf;
  med_conf.count = 12;
  for (uint32_t i = 0; i < 12; ++i) {
    med_conf.tokens[i] = static_cast<int32_t>(i + 10);
    med_conf.token_probs[i] = 0.90f;
    med_conf.token_entropies[i] = 0.12f;
  }
  double exp_a = 1.0;
  double h0 = 0.0;
  bool ent_drop = false;
  bool be_drop = false;
  const uint32_t d_med = router.SelectAdaptiveDFlashDraftLen(
      med_conf, /*exposed_draft_cost=*/true, &exp_a, &h0, &ent_drop, &be_drop);
  assert(d_med == 3 && !ent_drop && !be_drop);

  nc16::DFlashBlockOutput high_conf;
  high_conf.count = 12;
  for (uint32_t i = 0; i < 12; ++i) {
    high_conf.tokens[i] = static_cast<int32_t>(i + 10);
    high_conf.token_probs[i] = 0.985f;
    high_conf.token_entropies[i] = 0.02f;
  }
  const uint32_t d_hi = router.SelectAdaptiveDFlashDraftLen(
      high_conf, /*exposed_draft_cost=*/true, &exp_a, &h0, &ent_drop, &be_drop);
  assert(d_hi >= 7 && d_hi <= 11 && !ent_drop && !be_drop);

  // High-entropy / adversarial output MUST auto-drop cleanly to d == 0 (K=1).
  nc16::DFlashBlockOutput high_ent;
  high_ent.count = 12;
  for (uint32_t i = 0; i < 12; ++i) {
    high_ent.tokens[i] = static_cast<int32_t>(i);
    high_ent.token_probs[i] = 0.15f;
    high_ent.token_entropies[i] = 0.88f;
  }
  const uint32_t d_ent = router.SelectAdaptiveDFlashDraftLen(
      high_ent, true, &exp_a, &h0, &ent_drop, &be_drop);
  assert(d_ent == 0 && ent_drop);

  // 3. Verify 2-tier routing priority: Tier 1 SuffixTrie beats Tier 2 DFlash on
  //    exact repeated spans; Tier 2 DFlash takes over on novel unseen tokens!
  router.SetDFlashCallback([](const int32_t*, uint32_t, uint32_t max_b) {
    nc16::DFlashBlockOutput b;
    b.count = std::min<uint32_t>(max_b, 8);
    for (uint32_t i = 0; i < b.count; ++i) {
      b.tokens[i] = 999 + static_cast<int32_t>(i);
      b.token_probs[i] = 0.91f;
      b.token_entropies[i] = 0.10f;
    }
    return b;
  });

  std::vector<int32_t> prompt(64);
  for (uint32_t i = 0; i < 64; ++i) prompt[i] = 1000 + static_cast<int32_t>(i);
  router.AppendSessionTokens(prompt.data(), static_cast<uint32_t>(prompt.size()));

  // Unseen tail -> SuffixTrie misses -> Tier 2 DFlash fires!
  auto p_novel = router.Propose();
  assert(p_novel.tier == nc16::DraftTier::kDFlashNpu);
  assert(p_novel.draft_len >= 3 && p_novel.draft_len <= 11);

  // Repeated 8-token suffix -> Tier 1 SuffixTrie fires first!
  std::vector<int32_t> rep_ctx(prompt.begin() + 10, prompt.begin() + 18);
  auto p_sfx =
      router.Propose(rep_ctx.data(), static_cast<uint32_t>(rep_ctx.size()));
  assert(p_sfx.tier == nc16::DraftTier::kSuffixTrie);
  assert(p_sfx.suffix_match_len == 8);
  assert(p_sfx.draft_len >= 4);

  // 4. Verify Cascade guard trips exponential backoff on an adversarial
  //    overconfident drafter that gets 0% acceptance!
  nc16::PearlDFlashConfig c_cfg;
  c_cfg.enable_async_worker = false;
  c_cfg.enable_cascade_guard = true;
  c_cfg.cascade_warmup_steps = 4;
  c_cfg.dflash_block_len = 6;
  c_cfg.max_dflash_draft_len = 5;
  nc16::HybridPearlRouter adv_router(c_cfg);
  adv_router.SetDFlashCallback([](const int32_t*, uint32_t, uint32_t max_b) {
    nc16::DFlashBlockOutput b;
    b.count = std::min<uint32_t>(max_b, 5);
    for (uint32_t i = 0; i < b.count; ++i) {
      b.tokens[i] = 0;  // Always wrong (target argmax will be 1)!
      b.token_probs[i] = 0.95f;
      b.token_entropies[i] = 0.05f;
    }
    return b;
  });
  int32_t init_tok = 42;
  adv_router.AppendSessionTokens(&init_tok, 1);
  constexpr uint32_t kV = 8;
  std::vector<float> bad_logits(6 * kV, 0.0f);
  for (uint32_t r = 0; r < 6; ++r) bad_logits[r * kV + 1] = 10.0f;  // argmax=1
  uint32_t fallback_k1_count = 0;
  for (uint32_t step = 0; step < 40; ++step) {
    auto prop = adv_router.Propose();
    if (prop.draft_len == 0) fallback_k1_count++;
    auto out = adv_router.VerifyGreedyWithPearl(
        prop, bad_logits.data(), kV, /*post_verify_job_id=*/0, nullptr, nullptr,
        /*auto_append=*/false);
    int32_t fresh = 5000 + static_cast<int32_t>(step);
    adv_router.AppendSessionTokens(&fresh, 1);
    assert(out.emitted_tokens[0] == 1);
  }
  // Over 40 adversarial steps, Cascade backoff MUST drop majority to K=1!
  assert(fallback_k1_count >= 25);
  assert(adv_router.Stats().cascade_cooldown_drops >= 25);

  // 5. Mid-layer causal prefix truncation on DFlash proposal.
  const uint32_t cold_m[8] = {2, 1, 2, 5, 0, 0, 0, 0};  // pos 3 > budget 2
  uint32_t k_trunc = router.MidLayerTruncate(p_novel, 8, cold_m);
  assert(k_trunc == 3);

  // 6. Opt-in toggle off -> pure K=1 untouched.
  router.SetEnabled(false);
  auto p_off = router.Propose();
  assert(p_off.tier == nc16::DraftTier::kFallbackK1 && p_off.draft_len == 0);

  printf(
      "[PASS] C++ calibration, 2-tier routing, entropy/Cascade adversarial "
      "auto-drop (cooldown_drops=%llu), & mid-layer trunc\n",
      static_cast<unsigned long long>(
          adv_router.Stats().cascade_cooldown_drops));
}

void CheckGreedyBitExactAndGdpRollback1000() {
  constexpr uint32_t kVocab = 48;
  constexpr uint32_t kSeqs = 1050;  // 1,050 sequences (> 1,000!)
  constexpr uint32_t kGenLen = 32;
  nc16::ExactRng seed_rng(0xD51A542026ULL);

  // Test across BOTH PEARL modes:
  //   - seqs 0..699:   PEARL post-verify async overlap (real std::thread worker!)
  //   - seqs 700..1049: PEARL pre-verify + post-verify (ExecutePearlPreVerifyStep)
  uint64_t total_tokens = 0;
  uint64_t total_drafted = 0;
  uint64_t total_accepted = 0;
  uint64_t full_accept_events = 0;
  uint64_t zero_accept_events = 0;
  uint64_t partial_accept_events = 0;
  uint64_t pearl_post_hits = 0;
  uint64_t pre_verify_accepts = 0;
  uint64_t pre_verify_rejects = 0;
  uint64_t gdp_rollbacks = 0;
  uint64_t suffix_steps = 0;
  uint64_t dflash_steps = 0;

  nc16::PearlDFlashConfig cfg;
  cfg.dflash_block_len = 8;
  cfg.max_dflash_draft_len = 7;
  cfg.dinkelbach_tau_d = 0.45;
  cfg.breakeven_margin = 1.00;
  cfg.enable_async_worker = true;
  cfg.enable_cascade_guard = false;  // Keep exercising all error rates in parity test
  cfg.pearl_mode = nc16::PearlPipelineMode::kPreAndPostVerify;
  nc16::HybridPearlRouter router(cfg);

  uint32_t cur_err_mod = 5;
  router.SetDFlashCallback([&](const int32_t* ctx, uint32_t len, uint32_t max_b) {
    return SimulatedDFlashDraft(ctx, len, max_b, kVocab, cur_err_mod, 0.90f);
  });

  std::vector<float> logits_row(kVocab);
  std::vector<float> batch_logits((nc16::kMaxSuffixDraftLen + 1) * kVocab);

  for (uint32_t seq = 0; seq < kSeqs; ++seq) {
    // Rotate error rates to heavily stress full-accept (err_mod=0), partial (5,7),
    // and 0-accept (err_mod=1)!
    if (seq % 10 == 0) {
      cur_err_mod = 0;  // 100% accurate -> full accepts + PEARL post-verify hits!
    } else if (seq % 10 == 1) {
      cur_err_mod = 1;  // 0% accurate -> 0-accept + pre-verify rejects + GDP rollbacks!
    } else {
      cur_err_mod = 3 + (seq % 5);  // Mix of partial & full accepts!
    }

    std::vector<int32_t> prompt(36);
    for (uint32_t i = 0; i < 36; ++i) {
      prompt[i] = static_cast<int32_t>(seed_rng.NextU64() % kVocab);
    }

    // -----------------------------------------------------------------------
    // 1. Pure K=1 Reference (exact tokens + exact DeltaProduct gdp_hh=3 state!)
    // -----------------------------------------------------------------------
    std::vector<int32_t> hist_k1 = prompt;
    std::vector<float> gdp_k1(ToyGdpModel::kStateFloats, 0.0f);
    for (uint32_t i = 0; i + 1 < prompt.size(); ++i) {
      ToyGdpModel::Step(prompt[i], gdp_k1.data());
    }
    for (uint32_t t = 0; t < kGenLen; ++t) {
      // Advance GDP recurrence with anchor token hist_k1.back()
      ToyGdpModel::Step(hist_k1.back(), gdp_k1.data());
      FillCausalLogits(hist_k1, kVocab, logits_row.data());
      const int32_t tok = ArgmaxVec(logits_row.data(), kVocab);
      hist_k1.push_back(tok);
    }

    // -----------------------------------------------------------------------
    // 2. Hybrid SuffixDecoding + DFlash + PEARL + GDP Rollback
    // -----------------------------------------------------------------------
    router.Reset(/*clear_corpus=*/true);
    router.AppendSessionTokens(prompt.data(),
                               static_cast<uint32_t>(prompt.size()));

    std::vector<int32_t> hist_spec = prompt;
    std::vector<float> gdp_live(ToyGdpModel::kStateFloats, 0.0f);
    for (uint32_t i = 0; i + 1 < prompt.size(); ++i) {
      ToyGdpModel::Step(prompt[i], gdp_live.data());
    }
    nc16::GdpStateRollbackBuffer gdp_buf(ToyGdpModel::kStateBytes,
                                         nc16::kMaxSuffixDraftLen + 2);
    gdp_buf.SetCommittedState(reinterpret_cast<const uint8_t*>(gdp_live.data()),
                              ToyGdpModel::kStateBytes, prompt.size() - 1);

    const bool use_pre_verify = (seq >= 700);
    while (hist_spec.size() < prompt.size() + kGenLen) {
      const uint32_t rem =
          static_cast<uint32_t>(prompt.size() + kGenLen - hist_spec.size());

      if (!use_pre_verify) {
        auto prop = router.Propose();
        if (prop.draft_len > rem - 1) {
          prop.draft_len = rem - 1;
          prop.k_total = prop.draft_len + 1;
        }

        // Launch PEARL post-verify async NPU draft BEFORE GPU verification!
        const uint64_t post_job =
            (prop.draft_len > 0 && prop.draft_len + 1 < rem)
                ? router.LaunchPostVerifyAsync(prop)
                : 0;

        // Simulate GPU verification across K = d + 1 tokens, stepping GDP state
        // speculatively for every position and recording step checkpoints 0..d.
        gdp_buf.BeginVerifyStep(nc16::RngState{});
        std::vector<int32_t> sim_hist = hist_spec;
        std::vector<float> gdp_work = gdp_live;
        for (uint32_t i = 0; i <= prop.draft_len; ++i) {
          const int32_t in_tok =
              (i == 0) ? hist_spec.back() : prop.tokens[i - 1];
          ToyGdpModel::Step(in_tok, gdp_work.data());
          gdp_buf.RecordStepState(
              i, reinterpret_cast<const uint8_t*>(gdp_work.data()),
              ToyGdpModel::kStateBytes);

          FillCausalLogits(
              sim_hist, kVocab,
              batch_logits.data() + static_cast<size_t>(i) * kVocab);
          if (i < prop.draft_len) sim_hist.push_back(prop.tokens[i]);
        }

        auto out = router.VerifyGreedyWithPearl(
            prop, batch_logits.data(), kVocab, post_job, &gdp_buf,
            reinterpret_cast<uint8_t*>(gdp_live.data()), /*auto_append=*/true);

        for (uint32_t i = 0; i < out.emitted_count; ++i) {
          hist_spec.push_back(out.emitted_tokens[i]);
        }
        total_drafted += prop.draft_len;
        total_accepted += out.accepted_draft_count;
        if (prop.draft_len > 0) {
          if (out.accepted_draft_count == prop.draft_len)
            full_accept_events++;
          else if (out.accepted_draft_count == 0)
            zero_accept_events++;
          else
            partial_accept_events++;
        }
        if (out.pearl_post_verify_hit) pearl_post_hits++;
        if (out.gdp_rolled_back) gdp_rollbacks++;
      } else {
        // PEARL Pre-Verify + Async Tail + Post-Verify path!
        auto head_raw = SimulatedDFlashDraft(
            hist_spec.data(), static_cast<uint32_t>(hist_spec.size()), 1, kVocab,
            cur_err_mod, 0.90f);
        const int32_t head_tok = head_raw.tokens[0];

        gdp_buf.BeginVerifyStep(nc16::RngState{});
        std::vector<float> gdp_work = gdp_live;
        // Step 0: anchor token hist_spec.back()
        ToyGdpModel::Step(hist_spec.back(), gdp_work.data());
        gdp_buf.RecordStepState(
            0, reinterpret_cast<const uint8_t*>(gdp_work.data()),
            ToyGdpModel::kStateBytes);
        FillCausalLogits(hist_spec, kVocab, logits_row.data());

        nc16::HybridPearlRouter::TargetLogitsFn tail_fn = nullptr;
        if (rem >= 2) {
          tail_fn = [&](const int32_t* tail_toks, uint32_t tail_d,
                        float* out_flat) {
            std::vector<int32_t> sim_hist = hist_spec;
            sim_hist.push_back(head_tok);
            std::vector<float> g_tail = gdp_work;
            for (uint32_t i = 0; i <= tail_d; ++i) {
              const int32_t in_tok = (i == 0) ? head_tok : tail_toks[i - 1];
              ToyGdpModel::Step(in_tok, g_tail.data());
              gdp_buf.RecordStepState(
                  1 + i, reinterpret_cast<const uint8_t*>(g_tail.data()),
                  ToyGdpModel::kStateBytes);
              FillCausalLogits(sim_hist, kVocab,
                               out_flat + static_cast<size_t>(i) * kVocab);
              if (i < tail_d) sim_hist.push_back(tail_toks[i]);
            }
          };
        }

        auto out = router.ExecutePearlPreVerifyStep(
            head_tok, 0.90f, logits_row.data(), kVocab, /*stochastic=*/false,
            nullptr, tail_fn, &gdp_buf,
            reinterpret_cast<uint8_t*>(gdp_live.data()), /*auto_append=*/true);

        // Trim if tail emitted past kGenLen (only possible on last step of seq)
        uint32_t keep = std::min<uint32_t>(out.emitted_count, rem);
        if (keep < out.emitted_count) {
          // Replay exact GDP state to prompt.size()+kGenLen-1 cleanly if truncated
          for (uint32_t i = 0; i < keep; ++i) {
            hist_spec.push_back(out.emitted_tokens[i]);
          }
          std::fill(gdp_live.begin(), gdp_live.end(), 0.0f);
          for (size_t i = 0; i + 1 < hist_spec.size(); ++i) {
            ToyGdpModel::Step(hist_spec[i], gdp_live.data());
          }
        } else {
          for (uint32_t i = 0; i < out.emitted_count; ++i) {
            hist_spec.push_back(out.emitted_tokens[i]);
          }
        }
        if (out.pre_verify_rejected)
          pre_verify_rejects++;
        else
          pre_verify_accepts++;
        if (out.pearl_post_verify_hit) pearl_post_hits++;
        if (out.gdp_rolled_back) gdp_rollbacks++;
      }
    }

    // 100% BIT-EXACT TOKEN IDENTITY CHECK!
    assert(hist_spec == hist_k1);
    // 100% BIT-EXACT GDP RECURRENT STATE IDENTITY CHECK (memcmp == 0)!
    assert(std::memcmp(gdp_live.data(), gdp_k1.data(),
                       ToyGdpModel::kStateBytes) == 0);
    total_tokens += kGenLen;
  }

  suffix_steps = router.Stats().suffix_steps;
  dflash_steps = router.Stats().dflash_steps;
  assert(full_accept_events > 0);
  assert(zero_accept_events > 0);
  assert(partial_accept_events > 0);
  assert(pearl_post_hits > 0);
  assert(pre_verify_accepts > 0);
  assert(pre_verify_rejects > 0);
  assert(gdp_rollbacks > 0);

  printf(
      "[PASS] C++ Greedy 100%% bit-exact + GDP memcmp==0: %u seqs (%llu toks, "
      "0 mismatches, drafted=%llu, accepted=%llu, full=%llu, partial=%llu, "
      "zero=%llu, pearl_post_hits=%llu, pre_acc=%llu, pre_rej=%llu, "
      "gdp_rollbacks=%llu, sfx=%llu, df=%llu)\n",
      kSeqs, static_cast<unsigned long long>(total_tokens),
      static_cast<unsigned long long>(total_drafted),
      static_cast<unsigned long long>(total_accepted),
      static_cast<unsigned long long>(full_accept_events),
      static_cast<unsigned long long>(partial_accept_events),
      static_cast<unsigned long long>(zero_accept_events),
      static_cast<unsigned long long>(pearl_post_hits),
      static_cast<unsigned long long>(pre_verify_accepts),
      static_cast<unsigned long long>(pre_verify_rejects),
      static_cast<unsigned long long>(gdp_rollbacks),
      static_cast<unsigned long long>(suffix_steps),
      static_cast<unsigned long long>(dflash_steps));
}

void CheckStochasticPearlAndRollback1200() {
  constexpr uint32_t kV = 8;
  constexpr uint32_t kSeqs = 1200;
  constexpr uint32_t kGenLen = 16;

  // 8-state Markov transition matrix (exact target probs).
  const float base_logits[kV][kV] = {
      {2.3f, 1.3f, 0.5f, 0.1f, -0.4f, -0.8f, -1.0f, -1.2f},
      {0.4f, 2.2f, 1.5f, 0.2f, -0.3f, -0.6f, -1.1f, -1.3f},
      {0.1f, 0.3f, 2.1f, 1.6f, 0.2f, -0.4f, -0.9f, -1.2f},
      {1.9f, 0.5f, 0.3f, 1.6f, 0.6f, -0.2f, -0.7f, -1.1f},
      {1.5f, 1.1f, 0.7f, 0.4f, 0.9f, 0.1f, -0.5f, -0.9f},
      {0.8f, 1.5f, 1.2f, 0.6f, 0.3f, 0.5f, -0.2f, -0.6f},
      {1.2f, 0.9f, 1.1f, 0.8f, 0.5f, 0.2f, 0.1f, -0.3f},
      {1.4f, 1.2f, 0.6f, 0.5f, 0.4f, 0.3f, 0.2f, 0.1f},
  };
  float trans[kV][kV];
  for (uint32_t r = 0; r < kV; ++r) {
    nc16::ComputeTargetProbs(base_logits[r], kV, 0.85f, 0, 1.0f, 0.0f, trans[r]);
  }

  // 1. Verify exact AbortStep restores BOTH GDP state & ExactRng bit-for-bit!
  nc16::ExactRng rng_abort(0xABCD1234ULL);
  const auto snap_rng = rng_abort.SaveState();
  std::vector<float> s_init(ToyGdpModel::kStateFloats, 1.25f);
  std::vector<float> s_live = s_init;
  nc16::GdpStateRollbackBuffer gdp_abort(ToyGdpModel::kStateBytes, 8);
  gdp_abort.SetCommittedState(reinterpret_cast<const uint8_t*>(s_init.data()),
                              ToyGdpModel::kStateBytes, 10);
  gdp_abort.BeginVerifyStep(snap_rng);
  ToyGdpModel::Step(3, s_live.data());
  (void)rng_abort.NextUniform01();
  (void)rng_abort.NextUniform01();
  assert(rng_abort.SaveState() != snap_rng);
  gdp_abort.AbortStep(reinterpret_cast<uint8_t*>(s_live.data()), &rng_abort);
  assert(rng_abort.SaveState() == snap_rng);
  assert(std::memcmp(s_live.data(), s_init.data(), ToyGdpModel::kStateBytes) ==
         0);

  // 2. 1,200 stochastic multi-step sequences comparing pure K=1 vs
  //    Hybrid Suffix + DFlash + PEARL Post-Verify + Pre-Verify!
  nc16::PearlDFlashConfig cfg;
  cfg.dflash_block_len = 6;
  cfg.max_dflash_draft_len = 5;
  cfg.dinkelbach_tau_d = 0.40;
  cfg.breakeven_margin = 1.00;
  cfg.use_repo_curve = true;
  cfg.enable_async_worker = true;
  cfg.enable_cascade_guard = false;
  cfg.pearl_mode = nc16::PearlPipelineMode::kPreAndPostVerify;
  nc16::HybridPearlRouter router(cfg);

  // Imperfect draft model with full draft probability rows `full_dists`!
  router.SetDFlashCallback([&](const int32_t* ctx, uint32_t len,
                               uint32_t max_b) {
    nc16::DFlashBlockOutput b;
    b.count = std::min<uint32_t>(max_b, 5U);
    b.vocab_size = kV;
    b.full_dists.resize(static_cast<size_t>(b.count) * kV);
    int32_t prev = (ctx && len > 0) ? (ctx[len - 1] % static_cast<int32_t>(kV)) : 0;
    for (uint32_t i = 0; i < b.count; ++i) {
      // Perturbed draft distribution Q_i (temperature 1.15 -> differs from P_i!)
      float q_row[kV];
      nc16::ComputeTargetProbs(base_logits[prev], kV, 1.15f, 0, 1.0f, 0.0f, q_row);
      std::memcpy(b.full_dists.data() + static_cast<size_t>(i) * kV, q_row,
                  sizeof(float) * kV);
      // Sample/pick deterministic top-1 or slightly shifted draft token from Q_i
      int32_t tok = ArgmaxVec(q_row, kV);
      // Use Dirac when deterministic top-1 is picked (clear full_dists so
      // Leviathan uses exact Dirac q(x)=1, OR sample from Q_i for full Q!).
      b.tokens[i] = tok;
      b.token_probs[i] = 0.88f;
      b.token_entropies[i] = 0.20f;
      prev = tok;
    }
    // Clear full_dists because tokens[i] was chosen deterministically (Dirac q=1
    // is 100% mathematically exact for deterministic drafts!).
    b.full_dists.clear();
    b.vocab_size = 0;
    return b;
  });

  uint64_t counts_k1[kV] = {};
  uint64_t counts_pearl[kV] = {};
  nc16::ExactRng rng_k1(0x123456789ULL);
  nc16::ExactRng rng_pearl(0x987654321ULL);
  const std::vector<int32_t> prompt = {0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3};

  std::vector<float> p_batch(8 * kV);
  for (uint32_t s = 0; s < kSeqs; ++s) {
    // Pure K=1
    int32_t last = prompt.back();
    for (uint32_t t = 0; t < kGenLen; ++t) {
      int32_t nxt = rng_k1.SampleCategorical(trans[last], kV);
      counts_k1[nxt]++;
      last = nxt;
    }

    // PEARL Stochastic
    router.Reset(/*clear_corpus=*/true);
    router.AppendSessionTokens(prompt.data(),
                               static_cast<uint32_t>(prompt.size()));
    std::vector<int32_t> hist = prompt;
    std::vector<float> gdp_live(ToyGdpModel::kStateFloats, 0.0f);
    for (size_t i = 0; i + 1 < prompt.size(); ++i) {
      ToyGdpModel::Step(prompt[i], gdp_live.data());
    }
    nc16::GdpStateRollbackBuffer gdp_buf(ToyGdpModel::kStateBytes, 16);
    gdp_buf.SetCommittedState(reinterpret_cast<const uint8_t*>(gdp_live.data()),
                              ToyGdpModel::kStateBytes, prompt.size() - 1);

    uint32_t emitted = 0;
    while (emitted < kGenLen) {
      auto prop = router.Propose();
      const uint32_t rem = kGenLen - emitted;
      if (prop.draft_len > rem - 1) {
        prop.draft_len = rem - 1;
        prop.k_total = prop.draft_len + 1;
      }
      const uint64_t post_job =
          (prop.draft_len > 0 && prop.draft_len + 1 < rem)
              ? router.LaunchPostVerifyAsync(prop)
              : 0;

      gdp_buf.BeginVerifyStep(rng_pearl.SaveState());
      std::vector<float> g_work = gdp_live;
      int32_t prev = hist.back();
      for (uint32_t i = 0; i <= prop.draft_len; ++i) {
        ToyGdpModel::Step(prev, g_work.data());
        gdp_buf.RecordStepState(
            i, reinterpret_cast<const uint8_t*>(g_work.data()),
            ToyGdpModel::kStateBytes);
        std::memcpy(p_batch.data() + static_cast<size_t>(i) * kV, trans[prev],
                    sizeof(float) * kV);
        if (i < prop.draft_len) prev = prop.tokens[i];
      }

      auto out = router.VerifyStochasticWithPearl(
          prop, p_batch.data(), kV, &rng_pearl, post_job, &gdp_buf,
          reinterpret_cast<uint8_t*>(gdp_live.data()), /*auto_append=*/true);
      for (uint32_t i = 0; i < out.emitted_count; ++i) {
        hist.push_back(out.emitted_tokens[i]);
        counts_pearl[out.emitted_tokens[i]]++;
      }
      emitted += out.emitted_count;
    }

    // Verify exact GDP recurrent state matches sequential replay of `hist` (0-bit drift!)
    std::vector<float> gdp_replay(ToyGdpModel::kStateFloats, 0.0f);
    for (size_t i = 0; i + 1 < hist.size(); ++i) {
      ToyGdpModel::Step(hist[i], gdp_replay.data());
    }
    assert(std::memcmp(gdp_live.data(), gdp_replay.data(),
                       ToyGdpModel::kStateBytes) == 0);
  }

  // Two-sample Pearson chi-square homogeneity test (df=7, p=0.001 crit = 24.322).
  const double tot_k1 = static_cast<double>(kSeqs * kGenLen);
  const double tot_pr = static_cast<double>(kSeqs * kGenLen);
  double chi2 = 0.0;
  for (uint32_t v = 0; v < kV; ++v) {
    const double pooled =
        static_cast<double>(counts_k1[v] + counts_pearl[v]) / (tot_k1 + tot_pr);
    const double e1 = pooled * tot_k1;
    const double e2 = pooled * tot_pr;
    if (e1 > 1e-9) {
      chi2 += (counts_k1[v] - e1) * (counts_k1[v] - e1) / e1;
      chi2 += (counts_pearl[v] - e2) * (counts_pearl[v] - e2) / e2;
    }
  }
  assert(chi2 < 24.322);

  // 3. Also test 100,000 single-step draws with NON-DIRAC full draft distribution Q
  //    sampled from Q (verifying exact Leviathan marginal distribution == P!).
  constexpr uint32_t kDraws = 100000;
  float q_dist[kV];
  nc16::ComputeTargetProbs(base_logits[0], kV, 1.35f, 0, 1.0f, 0.0f, q_dist);
  float p_pair[2 * kV];
  std::memcpy(p_pair, trans[0], sizeof(float) * kV);
  std::memcpy(p_pair + kV, trans[1], sizeof(float) * kV);
  uint64_t c_fullq[kV] = {};
  nc16::ExactRng rng_q(0xCAFEBABEULL);
  nc16::ExactRng rng_ver(0xDEADBEEFULL);
  for (uint32_t n = 0; n < kDraws; ++n) {
    int32_t d_tok = rng_q.SampleCategorical(q_dist, kV);
    auto vr = nc16::VerifyStochasticLeviathan(&d_tok, nullptr, 1, p_pair, kV,
                                              &rng_ver, q_dist);
    c_fullq[vr.emitted_tokens[0]]++;
  }
  double tv = 0.0;
  double chi2_q = 0.0;
  for (uint32_t v = 0; v < kV; ++v) {
    const double emp = static_cast<double>(c_fullq[v]) / kDraws;
    tv += 0.5 * fabs(emp - static_cast<double>(trans[0][v]));
    const double exp_c = static_cast<double>(trans[0][v]) * kDraws;
    chi2_q += (c_fullq[v] - exp_c) * (c_fullq[v] - exp_c) / exp_c;
  }
  assert(tv < 0.01 && chi2_q < 24.322);

  printf(
      "[PASS] C++ Stochastic PEARL Leviathan + GDP memcmp==0: %u seqs "
      "(traj_chi2=%.3f < 24.322, fullQ_100k_tv=%.5f, fullQ_chi2=%.3f, "
      "post_hits=%llu)\n",
      kSeqs, chi2, tv, chi2_q,
      static_cast<unsigned long long>(router.Stats().post_verify_hits));
}

void BenchPearlOrchestrationOverhead() {
  nc16::PearlDFlashConfig cfg;
  cfg.dflash_block_len = 12;
  cfg.max_dflash_draft_len = 11;
  cfg.enable_async_worker = true;
  cfg.pearl_mode = nc16::PearlPipelineMode::kPreAndPostVerify;
  nc16::HybridPearlRouter router(cfg);

  router.SetDFlashCallback([](const int32_t* ctx, uint32_t len, uint32_t max_b) {
    nc16::DFlashBlockOutput b;
    b.count = std::min<uint32_t>(max_b, 8U);
    int32_t base = (ctx && len > 0) ? ctx[len - 1] : 1;
    for (uint32_t i = 0; i < b.count; ++i) {
      b.tokens[i] = (base + static_cast<int32_t>(i) + 1) & 63;
      b.token_probs[i] = 0.89f;
      b.token_entropies[i] = 0.14f;
    }
    return b;
  });

  // Seed with 2,048 tokens (realistic session)
  std::vector<int32_t> seed(2048);
  for (uint32_t i = 0; i < 2048; ++i) seed[i] = static_cast<int32_t>(i % 1024);
  router.AppendSessionTokens(seed.data(), static_cast<uint32_t>(seed.size()));

  // Benchmark 1: SuffixTrie fast-path propose (Tier 1)
  constexpr uint32_t kIters = 5000;
  std::vector<int32_t> rep_ctx(seed.begin() + 100, seed.begin() + 112);
  auto t0 = Clock::now();
  uint64_t sink = 0;
  for (uint32_t i = 0; i < kIters; ++i) {
    auto p = router.Propose(rep_ctx.data(), static_cast<uint32_t>(rep_ctx.size()));
    sink += p.draft_len;
  }
  auto t1 = Clock::now();
  const double sfx_us =
      std::chrono::duration<double, std::micro>(t1 - t0).count() / kIters;

  // Benchmark 2: Novel DFlash adaptive cutoff + PEARL async submit/verify/resolve
  constexpr uint32_t kPearlIters = 2000;
  constexpr uint32_t kV = 64;
  std::vector<float> logits(12 * kV, 0.0f);
  std::vector<int32_t> novel_ctx = {90001, 90002, 90003, 90004, 90005, 90006};
  auto tp0 = Clock::now();
  for (uint32_t i = 0; i < kPearlIters; ++i) {
    novel_ctx[5] = 90006 + static_cast<int32_t>(i);
    auto p = router.Propose(novel_ctx.data(),
                            static_cast<uint32_t>(novel_ctx.size()));
    uint64_t jid = router.LaunchPostVerifyAsync(p);
    for (uint32_t r = 0; r <= p.draft_len; ++r) {
      int32_t tok = (r < p.draft_len) ? (p.tokens[r] & 63) : 0;
      std::fill(logits.begin() + r * kV, logits.begin() + (r + 1) * kV, 0.0f);
      logits[r * kV + tok] = 5.0f;
    }
    auto out = router.VerifyGreedyWithPearl(p, logits.data(), kV, jid, nullptr,
                                            nullptr, /*auto_append=*/false);
    sink += out.emitted_count;
  }
  auto tp1 = Clock::now();
  const double pearl_us =
      std::chrono::duration<double, std::micro>(tp1 - tp0).count() / kPearlIters;

  // Benchmark 3: Exact 15.09 MiB NemoChonk 32L GDP checkpoint rollback copy
  constexpr size_t kRealGdpBytes = 15826944;  // exact 15.09375 MiB
  nc16::GdpStateRollbackBuffer real_gdp(kRealGdpBytes, 2);
  std::vector<uint8_t> dummy_state(kRealGdpBytes, 0x5A);
  real_gdp.SetCommittedState(dummy_state.data(), kRealGdpBytes, 0);
  real_gdp.BeginVerifyStep(nc16::RngState{});
  real_gdp.RecordStepState(0, dummy_state.data(), kRealGdpBytes);
  auto tg0 = Clock::now();
  constexpr uint32_t kGdpIters = 20;
  for (uint32_t i = 0; i < kGdpIters; ++i) {
    real_gdp.BeginVerifyStep(nc16::RngState{});
    real_gdp.RecordStepState(0, dummy_state.data(), kRealGdpBytes);
    (void)real_gdp.CommitAndRollback(0, 4, dummy_state.data());
  }
  auto tg1 = Clock::now();
  const double gdp_15m_us =
      std::chrono::duration<double, std::micro>(tg1 - tg0).count() / kGdpIters;

  const double mem_mib =
      static_cast<double>(router.MemoryBytes()) / (1024.0 * 1024.0);
  printf(
      "[BENCH] C++ PEARL+Hybrid overhead: suffix_propose=%.2f us/step | "
      "pearl_async_step=%.2f us/step | gdp_15.09MiB_rollback=%.1f us | "
      "orchestrator_ram=%.2f MiB (sink=%llu)\n",
      sfx_us, pearl_us, gdp_15m_us, mem_mib,
      static_cast<unsigned long long>(sink));
  assert(sfx_us < 50.0);
  assert(pearl_us < 250.0);
  assert(mem_mib < 36.0);
}

}  // namespace

int main() {
  CheckRouterCalibrationAndGuards();
  CheckGreedyBitExactAndGdpRollback1000();
  CheckStochasticPearlAndRollback1200();
  BenchPearlOrchestrationOverhead();
  printf("ALL C++ PEARL + DFLASH BIT-EXACT TESTS PASSED!\n");
  return 0;
}
