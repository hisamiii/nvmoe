// Copyright 2026 NemoChonk-16G Contributors
// CPU-only C++20 unit tests & microbenchmarks for:
//   1. Cache-Aware Zero-Weight SuffixDecoding (runtime/suffix_trie.{h,cc})
//   2. 15.1 MiB Exact Radix Prefix Checkpoint Cache (runtime/radix_prefix.{h,cc})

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

#include "radix_prefix.h"
#include "suffix_trie.h"

using Clock = std::chrono::steady_clock;

static void CheckBreakEvenCurveAndFallback() {
  nc16::SuffixConfig cfg;
  cfg.max_depth = 32;
  cfg.max_draft_len = 16;
  cfg.min_match_len = 4;
  cfg.max_memory_bytes = 32ULL * 1024 * 1024;
  cfg.enable_speculation = true;
  cfg.use_repo_curve = false;

  nc16::SuffixTrie trie(cfg);

  // Verify exact frontier_synthesis_v5.md Table 1.1 calibration points.
  assert(fabs(trie.AlphaStarE2E(1) - 1.000) < 1e-6);
  assert(fabs(trie.AlphaStarE2E(4) - 2.513) < 1e-6);
  assert(fabs(trie.AlphaStarE2E(8) - 4.591) < 1e-6);
  assert(fabs(trie.AlphaStarE2E(16) - 8.760) < 1e-6);
  assert(fabs(trie.AlphaStarE2E(32) - 16.856) < 1e-6);
  assert(fabs(trie.MColdMiB(1) - 122.86) < 1e-6);
  assert(fabs(trie.MColdMiB(8) - 1001.74) < 1e-6);

  // Unseen novel tokens must auto-fall back to K=1 (draft_len = 0, 0% overhead).
  std::vector<int32_t> unseen(256);
  for (uint32_t i = 0; i < 256; ++i) unseen[i] = static_cast<int32_t>(10000 + i);
  trie.AppendSessionTokens(unseen.data(), static_cast<uint32_t>(unseen.size()));
  for (uint32_t step = 0; step < 64; ++step) {
    int32_t fresh = static_cast<int32_t>(50000 + step);
    auto prop = trie.Propose();
    assert(prop.draft_len == 0);
    trie.AppendSessionTokens(&fresh, 1);
  }
  assert(trie.Stats().spec_active_steps == 0);
  assert(trie.Stats().k1_fallback_steps == 64);

  // Now feed a repeated suffix of length 10 -> must propose draft_len >= 4.
  std::vector<int32_t> repeat_ctx(unseen.begin() + 20, unseen.begin() + 30);
  auto prop = trie.Propose(repeat_ctx.data(), static_cast<uint32_t>(repeat_ctx.size()));
  assert(prop.match_len == 10);
  assert(prop.draft_len >= 4);
  for (uint32_t i = 0; i < prop.draft_len; ++i) {
    assert(prop.tokens[i] == unseen[30 + i]);
  }

  // Toggle opt-in off -> must strictly return draft_len = 0 (K=1 untouched).
  trie.SetEnabled(false);
  auto prop_off = trie.Propose(repeat_ctx.data(), static_cast<uint32_t>(repeat_ctx.size()));
  assert(prop_off.draft_len == 0);
  trie.SetEnabled(true);

  // Mid-layer exact causal prefix truncation test.
  const uint32_t delta_m_low[8] = {2, 1, 1, 3, 0, 0, 0, 0};  // k=3 exceeds budget=1
  uint32_t trunc_k = trie.MidLayerTruncate(8, 5, delta_m_low);
  assert(trunc_k == 3);
  const uint32_t delta_m_hi[8] = {3, 2, 2, 1, 4, 0, 0, 0};   // k=4 exceeds budget=2
  uint32_t trunc_k2 = trie.MidLayerTruncate(8, 8, delta_m_hi);
  assert(trunc_k2 == 4);
  assert(trie.Stats().mid_layer_truncations == 2);

  printf("[PASS] C++ break-even curve, K=1 fallback, toggle & mid-layer truncation\n");
}

static void CheckGreedyBitExactness500() {
  constexpr uint32_t kVocab = 64;
  constexpr uint32_t kSeqs = 500;
  constexpr uint32_t kGenLen = 40;
  nc16::ExactRng gen_rng(0x1122334455667788ULL);

  // Deterministic causal target logits function of last 3 tokens + position.
  auto fill_logits = [](const std::vector<int32_t>& hist, float* out) {
    const uint32_t n = static_cast<uint32_t>(hist.size());
    uint64_t h = 0x9E3779B97F4A7C15ULL ^ (n * 0xBF58476D1CE4E5B9ULL);
    for (uint32_t i = (n > 6 ? n - 6 : 0); i < n; ++i) {
      h = (h * 1315423911ULL) ^ static_cast<uint32_t>(hist[i] + 17);
    }
    for (uint32_t v = 0; v < kVocab; ++v) {
      uint64_t z = h ^ (v * 0x94D049BB133111EBULL);
      z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
      z ^= z >> 27;
      out[v] = static_cast<float>(static_cast<int32_t>(z & 0xFFFF) - 32768) / 4096.0f;
    }
    // Encourage exact repeats from 24 tokens back ~75% of the time so suffix
    // drafting exercises partial acceptance, full acceptance, and rejection.
    if (n >= 24 && ((h & 3U) != 0)) {
      int32_t copy_tok = hist[n - 24] % static_cast<int32_t>(kVocab);
      if (copy_tok < 0) copy_tok += static_cast<int32_t>(kVocab);
      out[copy_tok] += 12.0f;
    }
  };

  uint64_t total_tokens = 0;
  uint64_t total_spec_steps = 0;
  uint64_t total_drafted = 0;
  uint64_t total_accepted = 0;

  for (uint32_t s = 0; s < kSeqs; ++s) {
    std::vector<int32_t> prompt(48);
    for (uint32_t i = 0; i < 48; ++i) {
      prompt[i] = static_cast<int32_t>(gen_rng.NextU64() % kVocab);
    }

    // Pure K=1 baseline
    std::vector<int32_t> hist_k1 = prompt;
    std::vector<float> logits_row(kVocab);
    for (uint32_t t = 0; t < kGenLen; ++t) {
      fill_logits(hist_k1, logits_row.data());
      auto vr = nc16::VerifyGreedyExact(nullptr, 0, logits_row.data(), kVocab);
      assert(vr.emitted_count == 1);
      hist_k1.push_back(vr.emitted_tokens[0]);
    }

    // Speculative SuffixTrie
    nc16::SuffixConfig cfg;
    cfg.max_depth = 32;
    cfg.max_draft_len = 16;
    cfg.min_match_len = 4;
    cfg.breakeven_margin = 1.00;
    nc16::SuffixTrie trie(cfg);
    trie.AppendSessionTokens(prompt.data(), static_cast<uint32_t>(prompt.size()));

    std::vector<int32_t> hist_spec = prompt;
    std::vector<float> batch_logits((cfg.max_draft_len + 1) * kVocab);
    while (hist_spec.size() < prompt.size() + kGenLen) {
      auto prop = trie.Propose();
      const uint32_t remain =
          static_cast<uint32_t>(prompt.size() + kGenLen - hist_spec.size());
      const uint32_t d = std::min<uint32_t>(prop.draft_len, remain - 1);

      std::vector<int32_t> sim_hist = hist_spec;
      for (uint32_t i = 0; i <= d; ++i) {
        fill_logits(sim_hist, batch_logits.data() + static_cast<size_t>(i) * kVocab);
        if (i < d) sim_hist.push_back(prop.tokens[i]);
      }

      auto vr = nc16::VerifyGreedyExact(prop.tokens, d, batch_logits.data(), kVocab);
      trie.ObserveVerification(prop.match_len, d, vr.accepted_draft_count,
                               vr.emitted_count);
      trie.AppendSessionTokens(vr.emitted_tokens, vr.emitted_count);
      for (uint32_t i = 0; i < vr.emitted_count; ++i) {
        hist_spec.push_back(vr.emitted_tokens[i]);
      }
      total_drafted += d;
      total_accepted += vr.accepted_draft_count;
      if (d > 0) total_spec_steps++;
    }

    assert(hist_spec.size() == hist_k1.size());
    for (size_t i = 0; i < hist_k1.size(); ++i) {
      assert(hist_spec[i] == hist_k1[i]);
    }
    total_tokens += kGenLen;
  }

  printf("[PASS] C++ greedy 100%% bit-exactness: %u seqs (%llu toks, 0 mismatches, "
         "spec_steps=%llu, draft_acc=%.1f%%)\n",
         kSeqs, static_cast<unsigned long long>(total_tokens),
         static_cast<unsigned long long>(total_spec_steps),
         total_drafted > 0 ? (100.0 * total_accepted / total_drafted) : 0.0);
}

static void CheckStochasticLeviathanAndRngRollback() {
  // 1. Exact RNG checkpoint & rollback test
  nc16::ExactRng rng1(0xABCDEF0123456789ULL);
  nc16::ExactRng rng2(0xABCDEF0123456789ULL);
  auto snap = rng1.SaveState();
  for (int i = 0; i < 17; ++i) (void)rng1.NextUniform01();
  assert(rng1.SaveState() != snap);
  rng1.RestoreState(snap);
  assert(rng1.SaveState() == rng2.SaveState());
  for (int i = 0; i < 32; ++i) {
    assert(rng1.NextU64() == rng2.NextU64());
  }

  // 2. Pure K=1 fallback (draft_len = 0) matches SampleCategorical bit-for-bit
  const float p0[6] = {0.05f, 0.15f, 0.30f, 0.25f, 0.15f, 0.10f};
  rng1.Seed(9999);
  rng2.Seed(9999);
  for (int i = 0; i < 200; ++i) {
    int32_t t_k1 = rng1.SampleCategorical(p0, 6);
    auto vr = nc16::VerifyStochasticLeviathan(nullptr, nullptr, 0, p0, 6, &rng2);
    assert(vr.emitted_count == 1);
    assert(vr.emitted_tokens[0] == t_k1);
    assert(rng1.SaveState() == rng2.SaveState());
  }

  // 3. Chi-square distribution identity for BOTH Dirac q(x)=1 AND general q(x)
  constexpr uint32_t kV = 8;
  const float p_target[2 * kV] = {
      0.04f, 0.08f, 0.28f, 0.22f, 0.16f, 0.10f, 0.07f, 0.05f,
      0.10f, 0.10f, 0.15f, 0.20f, 0.20f, 0.10f, 0.10f, 0.05f,
  };
  const float q_general[kV] = {
      0.12f, 0.12f, 0.15f, 0.10f, 0.25f, 0.14f, 0.07f, 0.05f,
  };
  constexpr uint32_t kDraws = 200000;

  // Test A: Dirac suffix draft at token 2
  {
    std::vector<uint64_t> counts(kV, 0);
    nc16::ExactRng rng(0x1234567ULL);
    int32_t draft[1] = {2};
    for (uint32_t n = 0; n < kDraws; ++n) {
      auto vr = nc16::VerifyStochasticLeviathan(draft, nullptr, 1, p_target, kV, &rng);
      counts[vr.emitted_tokens[0]]++;
    }
    double chi2 = 0.0;
    for (uint32_t v = 0; v < kV; ++v) {
      double exp_c = static_cast<double>(kDraws) * p_target[v];
      double diff = static_cast<double>(counts[v]) - exp_c;
      chi2 += (diff * diff) / exp_c;
    }
    // df=7, p=0.001 critical value = 24.322
    assert(chi2 < 24.322);
    printf("[PASS] C++ Leviathan Dirac chi2=%.3f (< 24.322, N=%u)\n", chi2, kDraws);
  }

  // Test B: General draft distribution q_general (draft token sampled from q)
  {
    std::vector<uint64_t> counts(kV, 0);
    nc16::ExactRng rng_d(0xCAFEBABEULL);
    nc16::ExactRng rng_v(0xDEADBEEFULL);
    for (uint32_t n = 0; n < kDraws; ++n) {
      int32_t dtok = rng_d.SampleCategorical(q_general, kV);
      auto vr = nc16::VerifyStochasticLeviathan(&dtok, nullptr, 1, p_target, kV,
                                                &rng_v, q_general);
      counts[vr.emitted_tokens[0]]++;
    }
    double chi2 = 0.0;
    for (uint32_t v = 0; v < kV; ++v) {
      double exp_c = static_cast<double>(kDraws) * p_target[v];
      double diff = static_cast<double>(counts[v]) - exp_c;
      chi2 += (diff * diff) / exp_c;
    }
    assert(chi2 < 24.322);
    printf("[PASS] C++ Leviathan general-q chi2=%.3f (< 24.322, N=%u)\n", chi2, kDraws);
  }
}

static void CheckSuffixMemoryCapAndLatency() {
  // 1. Tight 4 MiB memory cap under 80,000 token stream
  nc16::SuffixConfig tight_cfg;
  tight_cfg.max_memory_bytes = 4ULL * 1024 * 1024;
  tight_cfg.max_depth = 32;
  tight_cfg.max_draft_len = 16;
  nc16::SuffixTrie tight(tight_cfg);

  nc16::ExactRng rng(42);
  std::vector<int32_t> chunk(1024);
  for (int rep = 0; rep < 80; ++rep) {
    for (size_t i = 0; i < chunk.size(); ++i) {
      chunk[i] = static_cast<int32_t>(rng.NextU64() % 4096);
    }
    tight.AppendSessionTokens(chunk.data(), static_cast<uint32_t>(chunk.size()));
    assert(tight.MemoryBytes() <= tight_cfg.max_memory_bytes);
  }
  assert(tight.Stats().evictions > 0);

  // 2. Microsecond latency benchmark (< 50 us/step target)
  nc16::SuffixConfig bench_cfg;
  bench_cfg.max_memory_bytes = 32ULL * 1024 * 1024;
  bench_cfg.max_depth = 32;
  bench_cfg.max_draft_len = 16;
  bench_cfg.min_match_len = 4;
  nc16::SuffixTrie bench(bench_cfg);

  std::vector<int32_t> base(8192);
  for (size_t i = 0; i < base.size(); ++i) {
    base[i] = static_cast<int32_t>((i * 131 + (i / 64) * 17) % 1024);
  }
  bench.AddCorpus(base.data(), static_cast<uint32_t>(base.size()));
  bench.AppendSessionTokens(base.data(), 2048);

  constexpr uint32_t kSteps = 10000;
  uint64_t draft_sum = 0;
  auto t0 = Clock::now();
  for (uint32_t s = 0; s < kSteps; ++s) {
    auto prop = bench.Propose();
    draft_sum += prop.draft_len;
    int32_t nxt = base[(2048 + s) % base.size()];
    bench.AppendSessionTokens(&nxt, 1);
  }
  auto t1 = Clock::now();
  const double total_us =
      std::chrono::duration<double, std::micro>(t1 - t0).count();
  const double us_per_step = total_us / kSteps;
  const double mem_mib = static_cast<double>(bench.MemoryBytes()) / (1024.0 * 1024.0);
  assert(bench.MemoryBytes() <= bench_cfg.max_memory_bytes);
  assert(us_per_step < 50.0);

  printf("[PASS] C++ SuffixTrie cap & speed: %.2f us/step (< 50 us), "
         "mem=%.2f MiB (<= 32 MiB), tight_evictions=%llu, drafts=%llu\n",
         us_per_step, mem_mib,
         static_cast<unsigned long long>(tight.Stats().evictions),
         static_cast<unsigned long long>(draft_sum));
}

static void CheckRadixPrefix15MiBAndLru() {
  nc16::RadixPrefixConfig cfg;
  cfg.chunk_tokens = 512;
  cfg.max_ram_bytes = 128ULL * 1024 * 1024;  // Strict 128 MiB cap
  cfg.max_slots = 0;
  cfg.verify_crc_on_restore = true;
  nc16::RadixPrefixCache cache(cfg);

  // Full exact 32-layer GDP state = 15,826,944 B = 15.09375 MiB (~15.1 MiB)
  const uint64_t kGdpBytes = nc16::kDefaultGdpStateBytes;
  assert(kGdpBytes == 15826944ULL);

  auto make_gdp = [&](uint8_t tag) {
    std::vector<uint8_t> buf(kGdpBytes);
    for (uint64_t i = 0; i < kGdpBytes; ++i) {
      buf[i] = static_cast<uint8_t>((i * 31ULL + tag * 17ULL) & 0xFFU);
    }
    return buf;
  };
  auto make_handles = [&](uint32_t n_pages, uint64_t base_off) {
    std::vector<nc16::DsaPageHandle> hs;
    hs.reserve(n_pages * 8);
    for (uint32_t l = 0; l < 8; ++l) {
      for (uint32_t p = 0; p < n_pages; ++p) {
        hs.push_back({l, p, base_off + (l * 1024ULL + p) * 32768ULL, 64, 1});
      }
    }
    return hs;
  };

  // Shared 1024-token system prompt + Turn A (1536 toks) & Turn B (1536 toks)
  std::vector<int32_t> sys_prompt(1024);
  for (uint32_t i = 0; i < 1024; ++i) sys_prompt[i] = static_cast<int32_t>(100 + i);
  std::vector<int32_t> turn_a = sys_prompt;
  std::vector<int32_t> turn_b = sys_prompt;
  for (uint32_t i = 0; i < 512; ++i) {
    turn_a.push_back(static_cast<int32_t>(5000 + i));
    turn_b.push_back(static_cast<int32_t>(9000 + i));
  }

  auto gdp_sys = make_gdp(1);
  auto hs_sys = make_handles(16, 0x100000ULL);
  auto gdp_a = make_gdp(2);
  auto hs_a = make_handles(24, 0x200000ULL);

  uint64_t id_sys = 0, id_a = 0;
  assert(cache.InsertCheckpoint(sys_prompt.data(), 1024, gdp_sys.data(),
                                kGdpBytes, hs_sys.data(),
                                static_cast<uint32_t>(hs_sys.size()), &id_sys) == 0);
  assert(cache.InsertCheckpoint(turn_a.data(), 1536, gdp_a.data(), kGdpBytes,
                                hs_a.data(), static_cast<uint32_t>(hs_a.size()),
                                &id_a) == 0);

  // Turn B must match shared 1024-token system prompt bit-exactly!
  auto m_b = cache.MatchLongestPrefix(turn_b.data(),
                                      static_cast<uint32_t>(turn_b.size()));
  assert(m_b.found);
  assert(m_b.matched_tokens == 1024);
  assert(m_b.node_id == id_sys);
  assert(m_b.gdp_bytes == kGdpBytes);
  assert(m_b.dsa_handle_count == hs_sys.size());

  // Measure bit-exact restore of 15.1 MiB GDP + DSA handles
  std::vector<uint8_t> restored_gdp(kGdpBytes);
  std::vector<nc16::DsaPageHandle> restored_hs(hs_sys.size());
  uint64_t out_gb = 0;
  uint32_t out_hc = 0;
  auto t0 = Clock::now();
  int rc = cache.RestoreCheckpoint(m_b.node_id, restored_gdp.data(), kGdpBytes,
                                   restored_hs.data(),
                                   static_cast<uint32_t>(restored_hs.size()),
                                   &out_gb, &out_hc);
  auto t1 = Clock::now();
  assert(rc == 0);
  assert(out_gb == kGdpBytes);
  assert(out_hc == hs_sys.size());
  assert(std::memcmp(restored_gdp.data(), gdp_sys.data(), kGdpBytes) == 0);
  assert(restored_hs == hs_sys);
  const double restore_ms =
      std::chrono::duration<double, std::milli>(t1 - t0).count();

  // Single-token flip at index 511 must NOT match chunk 0 (0 false hits!)
  std::vector<int32_t> flipped = turn_b;
  flipped[511] ^= 1;
  auto m_flip = cache.MatchLongestPrefix(flipped.data(),
                                         static_cast<uint32_t>(flipped.size()));
  assert(!m_flip.found);

  // Strict 128 MiB LRU eviction stress: insert 12 distinct 15.1 MiB prefixes
  // (12 * 15.09375 MiB = 181.1 MiB > 128 MiB -> max 8 resident!)
  for (uint32_t k = 0; k < 12; ++k) {
    // Keep sys_prompt hot by touching it halfway through!
    if (k == 6) {
      auto touch = cache.MatchLongestPrefix(sys_prompt.data(), 1024);
      assert(touch.found && touch.node_id == id_sys);
    }
    std::vector<int32_t> p(512);
    for (uint32_t i = 0; i < 512; ++i) {
      p[i] = static_cast<int32_t>(100000 + k * 1000 + i);
    }
    auto g = make_gdp(static_cast<uint8_t>(10 + k));
    auto h = make_handles(8, 0x400000ULL + k * 0x100000ULL);
    assert(cache.InsertCheckpoint(p.data(), 512, g.data(), kGdpBytes, h.data(),
                                  static_cast<uint32_t>(h.size())) == 0);
    assert(cache.ResidentBytes() <= cfg.max_ram_bytes);
  }

  const auto& st = cache.Stats();
  assert(st.resident_bytes <= cfg.max_ram_bytes);
  assert(st.peak_resident_bytes <= cfg.max_ram_bytes);
  assert(st.cached_checkpoints <= 8);
  assert(st.evictions >= 6);
  assert(st.crc_errors == 0);
  // Shared sys_prompt touched at k=6 must still be resident (MRU protection!)
  auto still_hot = cache.MatchLongestPrefix(sys_prompt.data(), 1024);
  assert(still_hot.found && still_hot.node_id == id_sys);
  // Untouched turn_a (inserted first, never re-touched) must have been evicted!
  auto m_a_after = cache.MatchLongestPrefix(turn_a.data(), 1536);
  assert(m_a_after.found && m_a_after.matched_tokens == 1024);  // only sys_prompt remains

  printf("[PASS] C++ 15.1 MiB RadixPrefixCache: restore=%.2f ms (%.1f GB/s), "
         "peak=%.2f / 128.00 MiB, resident=%u ckpts, evictions=%llu, crc_err=0\n",
         restore_ms,
         (static_cast<double>(kGdpBytes) / (1024.0 * 1024.0 * 1024.0)) /
             std::max(restore_ms / 1000.0, 1e-6),
         static_cast<double>(st.peak_resident_bytes) / (1024.0 * 1024.0),
         st.cached_checkpoints,
         static_cast<unsigned long long>(st.evictions));
}

int main() {
  printf("=== C++20 SuffixDecoding + 15.1 MiB RadixPrefixCache Unit Tests ===\n");
  CheckBreakEvenCurveAndFallback();
  CheckGreedyBitExactness500();
  CheckStochasticLeviathanAndRngRollback();
  CheckSuffixMemoryCapAndLatency();
  CheckRadixPrefix15MiBAndLru();
  printf("[ALL PASS] C++20 suffix_trie + radix_prefix verified!\n");
  return 0;
}
