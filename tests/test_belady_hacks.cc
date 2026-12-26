// Belady-gap hack unit tests (feat/belady-cache-hacks): H1 admission gates,
// H1c polluted-access zero-trace, H2 class-cap live update, H3 hawkeye
// reuse-EMA policy, protect-due overlay. Synthetic determinism / invariant
// checks; real 28L trace numbers live in tests/bench_hopt_replay.cc
// --part hacks.

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "rls_cache.h"

namespace {

std::vector<double> MakeSizes(uint32_t n, double mib) {
  return std::vector<double>(n, mib * 1048576.0);
}
std::vector<int32_t> MakeExp(uint32_t n, uint32_t n_exp) {
  std::vector<int32_t> e(n);
  for (uint32_t i = 0; i < n; ++i) e[i] = static_cast<int32_t>(i % n_exp);
  return e;
}
std::vector<int32_t> MakeLayer(uint32_t n, uint32_t n_layers) {
  std::vector<int32_t> l(n);
  for (uint32_t i = 0; i < n; ++i) l[i] = static_cast<int32_t>(i % n_layers);
  return l;
}

}  // namespace

int main() {
  std::printf("=== [belady-cache-hacks unit tests] ===\n");
  const uint32_t N = 64;       // items
  const uint32_t NL = 4;       // layers
  const uint32_t NE = 16;      // experts per layer
  auto sizes = MakeSizes(N, 1.0);
  auto exps = MakeExp(N, NE);
  auto layers = MakeLayer(N, NL);

  // 1. default config parity: all new features off.
  {
    auto cfg = nc16::UnifiedCacheConfig::V5DualEmaRls(8 * 1048576, 1120);
    assert(cfg.admit_gate == nc16::AdmitGate::kNone);
    assert(cfg.protect_due_tok == 0.0);
    assert(cfg.layer_mult_early == 0.0);
    assert(cfg.policy == nc16::EvictionPolicy::kEmaRlsHazard);
    (void)cfg;
    std::printf("  [PASS] default config keeps all hacks off\n");
  }

  // 2. H3 hawkeye: capacity invariant + determinism over a random stream.
  {
    auto cfg = nc16::UnifiedCacheConfig::V5Hawkeye(16 * 1048576);
    cfg.hawkeye_default_tok = 16.0;
    nc16::UnifiedExpertCache c1(cfg, sizes, exps, layers);
    nc16::UnifiedExpertCache c2(cfg, sizes, exps, layers);
    uint64_t rng = 12345;
    uint64_t misses1 = 0;
    for (int i = 0; i < 20000; ++i) {
      rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
      const int32_t item = static_cast<int32_t>((rng >> 11) % N);
      if (i % 280 == 0) {
        c1.BeginToken(i / 280 + 1, nullptr);
        c2.BeginToken(i / 280 + 1, nullptr);
      }
      const bool h1 = c1.Access(item, nullptr).hit;
      const bool h2 = c2.Access(item, nullptr).hit;
      assert(h1 == h2);  // determinism
      misses1 += h1 ? 0 : 1;
      // capacity invariant on every insertion
      assert(c1.ResidentBytes() <= c1.CapacityBytes());
      assert(c1.Stats().resident_items <= N);
    }
    assert(misses1 > 0);
    std::printf("  [PASS] hawkeye capacity invariant + determinism (misses=%llu)\n",
                (unsigned long long)misses1);
  }

  // 3. H3 hawkeye: reuse-distance EMA protects periodically-reused items.
  //    item 0 is touched every 8 accesses; items 1..63 stream once each.
  //    with a 16-item cache, item 0 must survive (belady would keep it).
  {
    auto cfg = nc16::UnifiedCacheConfig::V5Hawkeye(16 * 1048576);
    cfg.hawkeye_default_tok = 4.0;
    cfg.hawkeye_alpha = 0.5;
    cfg.hawkeye_allow_bypass = false;
    nc16::UnifiedExpertCache c(cfg, sizes, exps, layers);
    for (int round = 0; round < 40; ++round) {
      for (int j = 0; j < 8; ++j) {
        c.BeginToken(round * 8 + j + 1, nullptr);
        c.Access(0, nullptr);                    // periodic hot item
        const int32_t streamer = 1 + (round * 8 + j) % 63;
        c.Access(streamer, nullptr);             // 1-hit wonder stream
      }
    }
    assert(c.IsResident(0));
    std::printf("  [PASS] hawkeye protects periodically-reused item under scan\n");
  }

  // 4. H1 freq gate: first miss of a cold item is bypassed (not admitted);
  //    repeated misses accumulate frequency and eventually admit. the gate
  //    counts the current access, so thresh 1.5 admits on the second touch.
  {
    auto cfg = nc16::UnifiedCacheConfig::V5DualEmaRls(16 * 1048576, 0);
    cfg.admit_gate = nc16::AdmitGate::kFreqEma;
    cfg.gate_freq_thresh = 1.5;
    cfg.gate_freq_half_life_tok = 1000.0;  // ~no decay within the test
    nc16::UnifiedExpertCache c(cfg, sizes, exps, layers);
    c.BeginToken(1, nullptr);
    assert(!c.Access(7, nullptr).hit);
    assert(!c.IsResident(7));               // bypassed: zero admission
    assert(c.Stats().gate_bypasses == 1);
    c.BeginToken(2, nullptr);
    assert(!c.Access(7, nullptr).hit);
    assert(c.IsResident(7));                // second touch admits (freq >= 1.5)
    std::printf("  [PASS] freq gate bypasses first miss, admits on repeat\n");
  }

  // 5. H1 ghost2hit: first miss bypassed, second miss within window admits.
  {
    auto cfg = nc16::UnifiedCacheConfig::V5DualEmaRls(16 * 1048576, 0);
    cfg.admit_gate = nc16::AdmitGate::kGhost2Hit;
    cfg.gate_ghost_window_tok = 4;
    nc16::UnifiedExpertCache c(cfg, sizes, exps, layers);
    c.BeginToken(1, nullptr);
    assert(!c.Access(9, nullptr).hit);
    assert(!c.IsResident(9));
    c.BeginToken(2, nullptr);
    assert(!c.Access(9, nullptr).hit);
    assert(c.IsResident(9));
    std::printf("  [PASS] ghost2hit admits on second miss within window\n");
  }

  // 6. H1c polluted access: zero cache-state trace.
  {
    auto cfg = nc16::UnifiedCacheConfig::V5DualEmaRls(16 * 1048576, 0);
    nc16::UnifiedExpertCache c(cfg, sizes, exps, layers);
    c.BeginToken(1, nullptr);
    const auto r = c.Access(11, nullptr, /*polluted=*/true);
    assert(!r.hit);
    assert(!c.IsResident(11));              // never admitted
    assert(c.Stats().misses == 1);
    assert(c.Stats().miss_bytes == 1048576);
    // a polluted access to a resident item is a hit but changes nothing
    c.Access(11, nullptr);                  // real miss -> admitted
    assert(c.IsResident(11));
    const auto r2 = c.Access(11, nullptr, /*polluted=*/true);
    assert(r2.hit);
    assert(c.IsResident(11));
    (void)r;
    (void)r2;
    std::printf("  [PASS] polluted access leaves zero trace\n");
  }

  // 7. H2 SetClassCaps: live cap update shrinks the over-cap class on
  //    subsequent insertions of that class (lazy enforcement).
  {
    auto cfg = nc16::UnifiedCacheConfig::V5DualEmaRls(16 * 1048576, 0);
    nc16::UnifiedExpertCache c(cfg, sizes, exps, layers);
    std::vector<uint8_t> cls(N);
    for (uint32_t i = 0; i < N; ++i) cls[i] = static_cast<uint8_t>(layers[i]);
    std::vector<uint32_t> caps(NL, 4);
    c.SetItemClasses(cls, caps);
    // fill: items 0..15 (4 per layer) exactly fill the 16 MiB pool
    for (uint32_t i = 0; i < 16; ++i) c.Access(static_cast<int32_t>(i), nullptr);
    for (uint32_t l = 0; l < NL; ++l) assert(c.ClassCounts()[l] == 4);
    // shrink layer 0 to 2 slots; insert fresh layer-0 items (16,20,24,28):
    // each insertion must evict layer-0 residents first, count falls to 2.
    std::vector<uint32_t> caps2(NL, 4);
    caps2[0] = 2;
    c.SetClassCaps(caps2);
    for (uint32_t i = 16; i < 32; ++i) {
      c.Access(static_cast<int32_t>(i), nullptr);
      if (layers[i] == 0) assert(c.ClassCounts()[0] <= 2);
      assert(c.ResidentBytes() <= c.CapacityBytes());
    }
    assert(c.ClassCounts()[0] <= 2);
    std::printf("  [PASS] SetClassCaps lazy enforcement (layer0=%u <= 2)\n",
                c.ClassCounts()[0]);
  }

  // 8. protect-due overlay: determinism + capacity invariant with the
  //    overlay active, and divergence from the unprotected baseline.
  {
    auto mk = [&](double pd) {
      auto cfg = nc16::UnifiedCacheConfig::V5DualEmaRls(16 * 1048576, 0);
      cfg.protect_due_tok = pd;
      cfg.protect_alpha = 0.3;
      return cfg;
    };
    nc16::UnifiedExpertCache c1(mk(0.0), sizes, exps, layers);
    nc16::UnifiedExpertCache c2(mk(16.0), sizes, exps, layers);
    uint64_t rng = 999;
    uint64_t diff = 0;
    for (int i = 0; i < 20000; ++i) {
      rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
      const int32_t item = static_cast<int32_t>((rng >> 11) % N);
      if (i % 280 == 0) {
        c1.BeginToken(i / 280 + 1, nullptr);
        c2.BeginToken(i / 280 + 1, nullptr);
      }
      const bool h1 = c1.Access(item, nullptr).hit;
      const bool h2 = c2.Access(item, nullptr).hit;
      diff += (h1 != h2) ? 1 : 0;
      assert(c2.ResidentBytes() <= c2.CapacityBytes());
    }
    assert(diff > 0);  // overlay actually changes eviction choices
    std::printf("  [PASS] protect-due overlay active + invariant (diff=%llu)\n",
                (unsigned long long)diff);
  }

  // 9. layer_mult_early: constructor applies the early-band multiplier.
  {
    auto cfg = nc16::UnifiedCacheConfig::V5DualEmaRls(16 * 1048576, 0);
    cfg.use_3band_lagrange = false;
    cfg.layer_mult_early = 1.5;
    cfg.layer_mult_band = 2;
    nc16::UnifiedExpertCache c(cfg, sizes, exps, layers);
    // behavioral smoke: runs, invariant holds, determinism
    nc16::UnifiedExpertCache c2(cfg, sizes, exps, layers);
    for (int i = 0; i < 5000; ++i) {
      const int32_t it = static_cast<int32_t>((i * 7 + 3) % N);
      if (i % 280 == 0) { c.BeginToken(i / 280 + 1, nullptr); c2.BeginToken(i / 280 + 1, nullptr); }
      assert(c.Access(it, nullptr).hit == c2.Access(it, nullptr).hit);
      assert(c.ResidentBytes() <= c.CapacityBytes());
    }
    std::printf("  [PASS] layer_mult_early construction + determinism\n");
  }

  std::printf("ALL PASS\n");
  return 0;
}
