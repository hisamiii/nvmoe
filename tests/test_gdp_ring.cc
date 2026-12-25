// Copyright 2026 NemoChonk-16G Contributors
// CPU-only C++20 verification & benchmark suite for the 2-level GDP Ring Buffer:
//   Test 1: Level-1 GdpSpecRing 0-ULP memcmp==0 parity for EVERY a in 0..K (K=1..16),
//           both FP32 and BF16 state/delta modes.
//   Test 2: Numerical proof: forward-replay from S_pre (0-ULP) vs algebraic
//           reverse-step (1/alpha & 1/(1-beta) blowup + rounding drift).
//   Test 3: Full 32L NemoChonk-Nano-95B live wall-clock rollback latency & RAM.
//   Test 4: Level-2 GdpEditRing short-invalidation prompt edits at offsets
//           -1, -17, -64, -129, -512 across 4,096-token histories (both hot
//           RAM ring AND forced O_DIRECT SSD spill, 0-ULP memcmp == 0).
//   Test 5: 1,050+ ring wrap stress test proving 0 RAM leaks, 0 SSD spill
//           block leaks, 0 DSA KV page leaks, and strict <= 64.0 MiB combined
//           RAM cap for Level 1 + Level 2 together!

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "gdp_ring.h"

namespace {

#define CHECK(cond, msg)                                                 \
  do {                                                                   \
    if (!(cond)) {                                                       \
      fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
      return 1;                                                          \
    }                                                                    \
  } while (0)

double PeakRssGib() {
  struct rusage ru {};
  if (getrusage(RUSAGE_SELF, &ru) != 0) return 0.0;
  return static_cast<double>(ru.ru_maxrss) / (1024.0 * 1024.0);
}

void FillNormalizedDeltas(uint32_t seed, const nc16::GdpSpecRingConfig& cfg,
                          float alpha_min, float alpha_max, float beta_min,
                          float beta_max, std::vector<float>* k,
                          std::vector<float>* v, std::vector<float>* alpha,
                          std::vector<float>* beta) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> nd(0.0f, 0.5f);
  std::uniform_real_distribution<float> ua(alpha_min, alpha_max);
  std::uniform_real_distribution<float> ub(beta_min, beta_max);

  const uint64_t n_k = static_cast<uint64_t>(cfg.n_layers) * cfg.n_heads *
                       cfg.n_hh * cfg.k_dim;
  const uint64_t n_v = static_cast<uint64_t>(cfg.n_layers) * cfg.n_heads *
                       cfg.n_hh * cfg.v_dim;
  const uint64_t n_a = static_cast<uint64_t>(cfg.n_layers) * cfg.n_heads;
  const uint64_t n_b =
      static_cast<uint64_t>(cfg.n_layers) * cfg.n_heads * cfg.n_hh;

  k->resize(n_k);
  v->resize(n_v);
  alpha->resize(n_a);
  beta->resize(n_b);

  for (uint64_t i = 0; i < n_k; ++i) (*k)[i] = nd(rng);
  // L2-normalize each key vector of length k_dim (matching NemoChonk GDP!)
  const uint64_t n_vecs =
      static_cast<uint64_t>(cfg.n_layers) * cfg.n_heads * cfg.n_hh;
  for (uint64_t vec = 0; vec < n_vecs; ++vec) {
    float* p = k->data() + vec * cfg.k_dim;
    float s = 1e-6f;
    for (uint32_t d = 0; d < cfg.k_dim; ++d) s += p[d] * p[d];
    const float inv = 1.0f / std::sqrt(s);
    for (uint32_t d = 0; d < cfg.k_dim; ++d) p[d] *= inv;
  }
  for (uint64_t i = 0; i < n_v; ++i) (*v)[i] = nd(rng);
  for (uint64_t i = 0; i < n_a; ++i) (*alpha)[i] = ua(rng);
  for (uint64_t i = 0; i < n_b; ++i) (*beta)[i] = ub(rng);
}

// Fill realistic compressible BF16 or FP32 GDP state payload (matches
// NemoChonk-95B state distribution with smooth activations + sparse zeros).
void FillRealisticGdpState(uint32_t seed, uint64_t bytes, bool is_bf16,
                           std::vector<uint8_t>* out) {
  out->resize(bytes);
  std::mt19937 rng(seed);
  std::normal_distribution<float> nd(0.0f, 0.25f);
  if (is_bf16) {
    auto* p = reinterpret_cast<uint16_t*>(out->data());
    const size_t n = bytes / 2;
    for (size_t i = 0; i < n; ++i) {
      if ((i & 3U) == 0U) {
        p[i] = 0U;
      } else {
        const float x = nd(rng);
        uint32_t u = 0;
        std::memcpy(&u, &x, sizeof(u));
        p[i] = static_cast<uint16_t>(u >> 16);
      }
    }
  } else {
    auto* p = reinterpret_cast<float*>(out->data());
    const size_t n = bytes / 4;
    for (size_t i = 0; i < n; ++i) {
      if ((i & 3U) == 0U) {
        p[i] = 0.0f;
      } else {
        // BF16-widened-to-FP32 / smooth FP32 mix
        const float x = nd(rng);
        uint32_t u = 0;
        std::memcpy(&u, &x, sizeof(u));
        if ((i & 1U) == 0U) u &= 0xFFFF0000U;
        std::memcpy(&p[i], &u, sizeof(u));
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Test 1: Exhaustive 0-ULP memcmp==0 parity for EVERY a in 0..K, K=1..16
// ---------------------------------------------------------------------------
int Test1_SpecRingParityAllK() {
  for (int mode = 0; mode < 2; ++mode) {
    nc16::GdpSpecRingConfig cfg;
    cfg.n_layers = 4;
    cfg.n_heads = 4;
    cfg.n_hh = 3;
    cfg.k_dim = 32;
    cfg.v_dim = 16;
    cfg.conv_width = 3;
    cfg.max_k = 16;
    cfg.state_precision =
        (mode == 0) ? nc16::GdpStatePrecision::kFp32 : nc16::GdpStatePrecision::kBf16;
    cfg.delta_precision = cfg.state_precision;
    cfg.replay_threads = 4;

    nc16::GdpSpecRing ring(cfg);
    const uint64_t sbytes = ring.StateBytes();

    std::vector<uint8_t> init_state;
    FillRealisticGdpState(100 + mode, sbytes, mode == 1, &init_state);

    // Pre-generate 16 draft token deltas (including small alpha & high beta!)
    std::vector<std::vector<float>> ks(16), vs(16), as(16), bs(16);
    for (uint32_t t = 0; t < 16; ++t) {
      FillNormalizedDeltas(1000 + mode * 100 + t, cfg, 0.01f, 0.99f, 0.05f,
                           0.95f, &ks[t], &vs[t], &as[t], &bs[t]);
    }

    // Precompute K=1 sequential ground-truth states after 0, 1, ..., 16 steps.
    std::vector<std::vector<uint8_t>> gt(17);
    gt[0] = init_state;
    for (uint32_t t = 0; t < 16; ++t) {
      gt[t + 1] = gt[t];
      CHECK(ring.ApplyStepDirect(gt[t + 1].data(), sbytes, ks[t].data(),
                                 vs[t].data(), as[t].data(), bs[t].data()) == 0,
            "ApplyStepDirect failed");
    }

    uint64_t cases_checked = 0;
    for (uint32_t K = 1; K <= 16; ++K) {
      for (uint32_t a = 0; a <= K; ++a) {
        std::vector<uint8_t> live = init_state;
        CHECK(ring.BeginSpecStep(live.data(), sbytes) == 0,
              "BeginSpecStep failed");
        for (uint32_t t = 0; t < K; ++t) {
          CHECK(ring.StepAndRecord(live.data(), sbytes, ks[t].data(),
                                   vs[t].data(), as[t].data(),
                                   bs[t].data()) == 0,
                "StepAndRecord failed");
        }
        double ms = 0.0;
        CHECK(ring.CommitOrRollback(live.data(), sbytes, a, K, &ms) == 0,
              "CommitOrRollback failed");
        CHECK(std::memcmp(live.data(), gt[a].data(), sbytes) == 0,
              "0-ULP memcmp parity mismatch between SpecRing and K=1 sequential!");
        cases_checked++;
      }
    }
    const auto& st = ring.Stats();
    CHECK(st.fast_path_commits == 16, "expected 16 fast-path commits (a==K)");
    CHECK(st.rollback_zero_accept == 16, "expected 16 zero-accept rollbacks");
    printf("[PASS] Test 1 (%s): %llu/152 (K=1..16, a=0..K) cases 0-ULP memcmp==0!\n",
           mode == 0 ? "FP32" : "BF16",
           static_cast<unsigned long long>(cases_checked));
  }
  return 0;
}

// ---------------------------------------------------------------------------
// Test 2: Forward-replay (0-ULP) vs Algebraic Reverse-Step (blowup proof)
// ---------------------------------------------------------------------------
int Test2_ForwardReplayVsAlgebraicReverse() {
  nc16::GdpSpecRingConfig cfg;
  cfg.n_layers = 2;
  cfg.n_heads = 4;
  cfg.n_hh = 3;
  cfg.k_dim = 32;
  cfg.v_dim = 16;
  cfg.conv_width = 0;
  cfg.max_k = 4;
  cfg.state_precision = nc16::GdpStatePrecision::kFp32;
  cfg.delta_precision = nc16::GdpStatePrecision::kFp32;
  cfg.replay_threads = 2;

  nc16::GdpSpecRing ring(cfg);
  const uint64_t sbytes = ring.StateBytes();
  std::vector<uint8_t> s0;
  FillRealisticGdpState(42, sbytes, false, &s0);

  // Use realistic fast-forgetting head alpha in [1e-3, 0.1] and beta in [0.85, 0.98]
  std::vector<float> k0, v0, a0, b0, k1, v1, a1, b1;
  FillNormalizedDeltas(77, cfg, 1e-3f, 0.1f, 0.85f, 0.98f, &k0, &v0, &a0, &b0);
  FillNormalizedDeltas(78, cfg, 1e-3f, 0.1f, 0.85f, 0.98f, &k1, &v1, &a1, &b1);

  // Ground truth after 1 step
  std::vector<uint8_t> gt1 = s0;
  CHECK(ring.ApplyStepDirect(gt1.data(), sbytes, k0.data(), v0.data(),
                             a0.data(), b0.data()) == 0,
        "gt1 failed");

  // Run K=2 speculative steps
  std::vector<uint8_t> live = s0;
  CHECK(ring.BeginSpecStep(live.data(), sbytes) == 0, "begin failed");
  CHECK(ring.StepAndRecord(live.data(), sbytes, k0.data(), v0.data(), a0.data(),
                           b0.data()) == 0,
        "step 0 failed");
  CHECK(ring.StepAndRecord(live.data(), sbytes, k1.data(), v1.data(), a1.data(),
                           b1.data()) == 0,
        "step 1 failed");

  // Method A: Algebraic reverse of step 1 from S_after_2
  std::vector<uint8_t> alg_rev = live;
  double max_amp = 0.0;
  CHECK(ring.AlgebraicReverseStep(alg_rev.data(), sbytes, 1, &max_amp) == 0,
        "AlgebraicReverseStep failed");

  // Method B: Forward replay from S_pre for a=1
  std::vector<uint8_t> fwd_rep = live;
  CHECK(ring.CommitOrRollback(fwd_rep.data(), sbytes, 1, 2) == 0,
        "CommitOrRollback failed");

  // Compare both against gt1
  CHECK(std::memcmp(fwd_rep.data(), gt1.data(), sbytes) == 0,
        "forward replay must be 0-ULP memcmp==0");

  const auto* p_gt = reinterpret_cast<const float*>(gt1.data());
  const auto* p_alg = reinterpret_cast<const float*>(alg_rev.data());
  const size_t n = sbytes / sizeof(float);
  double max_alg_err = 0.0;
  uint64_t diff_elems = 0;
  for (size_t i = 0; i < n; ++i) {
    const double e = std::fabs(static_cast<double>(p_alg[i]) - p_gt[i]);
    if (e > max_alg_err) max_alg_err = e;
    if (std::memcmp(&p_alg[i], &p_gt[i], sizeof(float)) != 0) diff_elems++;
  }

  CHECK(max_amp > 10.0, "expected algebraic reverse amplification > 10x");
  CHECK(diff_elems > 0 && max_alg_err > 1e-6,
        "expected algebraic reverse drift > 1e-6");
  printf(
      "[PASS] Test 2 (Replay vs Reverse): forward_replay err=0.0 (memcmp=0) vs "
      "algebraic_reverse max_err=%.3e (diff=%llu/%zu elems, max_amp=%.1fx)\n",
      max_alg_err, static_cast<unsigned long long>(diff_elems), n, max_amp);
  return 0;
}

// ---------------------------------------------------------------------------
// Test 3: Full 32L NemoChonk-Nano-95B SpecRing latency & RAM footprint
// ---------------------------------------------------------------------------
int Test3_Full32LSpecRingBench() {
  // Test full 32L BF16-state + BF16-delta (fits inside <= 64 MiB combined cap!)
  // AND measure full 32L FP32-state + FP32-delta latency.
  for (int prec = 0; prec < 2; ++prec) {
    nc16::GdpSpecRingConfig cfg;
    cfg.n_layers = 32;
    cfg.n_heads = 24;
    cfg.n_hh = 3;
    cfg.k_dim = 128;
    cfg.v_dim = 64;
    cfg.conv_width = 3;
    cfg.max_k = 16;
    cfg.state_precision = (prec == 0) ? nc16::GdpStatePrecision::kBf16
                                      : nc16::GdpStatePrecision::kFp32;
    cfg.delta_precision = cfg.state_precision;
    cfg.replay_threads = 16;

    nc16::GdpSpecRing ring(cfg);
    const uint64_t sbytes = ring.StateBytes();
    const double state_mib = static_cast<double>(sbytes) / (1024.0 * 1024.0);
    const double delta_mib =
        static_cast<double>(ring.DeltaSlotBytes()) / (1024.0 * 1024.0);
    const double ring_mib =
        static_cast<double>(ring.TotalRamBytes()) / (1024.0 * 1024.0);

    // Check delta ring <= 28.0 MiB for K_max = 16!
    const double delta_ring_mib =
        static_cast<double>(ring.Stats().delta_ring_bytes) / (1024.0 * 1024.0);
    CHECK(delta_ring_mib <= 28.0, "K_max=16 delta ring must be <= 28.0 MiB");

    std::vector<uint8_t> live(sbytes, 0U);
    FillRealisticGdpState(300 + prec, sbytes, prec == 0, &live);
    std::vector<uint8_t> init_copy = live;

    std::vector<float> k0, v0, a0, b0;
    FillNormalizedDeltas(310 + prec, cfg, 0.5f, 0.99f, 0.1f, 0.5f, &k0, &v0,
                         &a0, &b0);

    // Measure a=K fast path, a=0 restore, a=1, a=4 rollback
    double ms_fast = 0.0, ms_a0 = 0.0, ms_a1 = 0.0, ms_a4 = 0.0;
    CHECK(ring.BeginSpecStep(live.data(), sbytes) == 0, "begin failed");
    for (uint32_t t = 0; t < 8; ++t) {
      CHECK(ring.RecordDraftDelta(t, k0.data(), v0.data(), a0.data(),
                                  b0.data()) == 0,
            "record failed");
    }
    CHECK(ring.CommitOrRollback(live.data(), sbytes, 8, 8, &ms_fast) == 0,
          "fast commit failed");

    CHECK(ring.BeginSpecStep(init_copy.data(), sbytes) == 0, "begin a0 failed");
    CHECK(ring.CommitOrRollback(live.data(), sbytes, 0, 8, &ms_a0) == 0,
          "a0 rollback failed");
    CHECK(std::memcmp(live.data(), init_copy.data(), sbytes) == 0,
          "a0 memcmp mismatch");

    CHECK(ring.BeginSpecStep(init_copy.data(), sbytes) == 0, "begin a1 failed");
    CHECK(ring.CommitOrRollback(live.data(), sbytes, 1, 8, &ms_a1) == 0,
          "a1 rollback failed");
    std::vector<uint8_t> gt1 = init_copy;
    CHECK(ring.ApplyStepDirect(gt1.data(), sbytes, k0.data(), v0.data(),
                               a0.data(), b0.data()) == 0,
          "gt1 32L failed");
    CHECK(std::memcmp(live.data(), gt1.data(), sbytes) == 0,
          "32L a=1 memcmp mismatch");

    CHECK(ring.BeginSpecStep(init_copy.data(), sbytes) == 0, "begin a4 failed");
    CHECK(ring.CommitOrRollback(live.data(), sbytes, 4, 8, &ms_a4) == 0,
          "a4 rollback failed");

    printf(
        "[PASS] Test 3 (Full 32L %s): state=%.2f MiB, delta=%.2f MiB/tok "
        "(K=16 ring=%.2f MiB), total=%.2f MiB | a==K: %.4f ms, a=0: %.3f ms, "
        "a=1: %.3f ms, a=4: %.3f ms\n",
        prec == 0 ? "BF16" : "FP32", state_mib, delta_mib, delta_ring_mib,
        ring_mib, ms_fast, ms_a0, ms_a1, ms_a4);
  }
  return 0;
}

// ---------------------------------------------------------------------------
// Test 4: Level-2 GdpEditRing short-invalidation edits (-1, -17, -64, -129, -512)
//         across 4,096-token history (hot RAM + forced O_DIRECT SSD spill!)
// ---------------------------------------------------------------------------
int Test4_EditRingShortInvalidations() {
  const std::string spill_path =
      "/tmp/test_gdp_edit_ring_spill_" + std::to_string(getpid()) + ".bin";

  nc16::GdpEditRingConfig ecfg;
  ecfg.stride_tokens = 64;
  ecfg.ring_slots = 16;  // Covers last 16 * 64 = 1,024 tokens of 4,096-tok context!
  ecfg.max_ram_bytes = 32ULL * 1024 * 1024;  // Strict 32 MiB hot RAM cap
  ecfg.max_spill_bytes = 512ULL * 1024 * 1024;
  ecfg.spill_path = spill_path;
  ecfg.spill_use_o_direct = true;
  ecfg.compression_mode = nc16::RadixCompressionMode::kAuto;
  ecfg.verify_crc_on_restore = true;
  ecfg.codec_threads = 8;

  nc16::GdpEditRing edit_ring(ecfg);

  const uint32_t total_len = 4096;
  std::vector<int32_t> base_tokens(total_len);
  for (uint32_t i = 0; i < total_len; ++i) {
    base_tokens[i] = static_cast<int32_t>(1000 + ((i * 2654435761U) & 0x7FFFU));
  }

  // Build strided checkpoints across the 4,096-token prefill (64 checkpoints;
  // ring_slots=16 keeps the most recent 16 checkpoints: 3136..4096!).
  // Use full 32L NemoChonk-95B BF16 state (15.09 MiB) + 8-layer DSA KV handles!
  const uint64_t gdp_bytes = nc16::kDefaultGdpStateBytes;  // 15,826,944 B
  std::vector<std::vector<uint8_t>> expected_states(65);
  std::vector<std::vector<nc16::DsaPageHandle>> expected_handles(65);

  for (uint32_t step = 1; step <= 64; ++step) {
    const uint32_t tok_pos = step * 64;
    // Only retain reference states for the last 16 slots (steps 49..64) to keep test RSS tiny.
    std::vector<uint8_t> st;
    FillRealisticGdpState(5000 + step, gdp_bytes, true, &st);
    std::vector<nc16::DsaPageHandle> hs;
    for (uint32_t l = 0; l < 8; ++l) {
      nc16::DsaPageHandle h{};
      h.layer_id = l;
      h.page_index = step;
      h.ssd_offset = (static_cast<uint64_t>(step) * 8ULL + l) * 4096ULL;
      h.valid_tokens = 64;
      hs.push_back(h);
    }
    uint64_t nid = 0;
    CHECK(edit_ring.RecordCheckpoint(base_tokens.data(), tok_pos, st.data(),
                                     gdp_bytes, 2, hs.data(),
                                     static_cast<uint32_t>(hs.size()), nullptr,
                                     0, nullptr, 0, tok_pos * 0.2, &nid) == 0,
          "RecordCheckpoint failed");
    if (step >= 49) {
      expected_states[step] = std::move(st);
      expected_handles[step] = std::move(hs);
    }
  }

  const nc16::GdpEditRingStats st_after_fill = edit_ring.Stats();
  CHECK(st_after_fill.live_slots == 16, "expected 16 live ring slots");
  CHECK(st_after_fill.ring_wraps == 48, "expected 48 circular ring wraps");
  CHECK(st_after_fill.peak_ram_bytes <= ecfg.max_ram_bytes,
        "peak_ram_bytes exceeded max_ram_bytes!");

  const int32_t edit_offsets[5] = {-1, -17, -64, -129, -512};
  std::vector<uint8_t> restored(gdp_bytes);
  std::vector<nc16::DsaPageHandle> out_hs(16);

  // Pass A: Restore from current tier (hot RAM for recent + SSD for spilled)
  double hot_ram_ms = 0.0;
  uint32_t hot_ram_cnt = 0;
  for (int32_t off : edit_offsets) {
    std::vector<int32_t> edited = base_tokens;
    const uint32_t edit_idx = static_cast<uint32_t>(
        static_cast<int32_t>(total_len) + off);
    edited[edit_idx] ^= 0x12345;  // Mutate token at edit_idx

    // Deepest strided checkpoint strictly <= edit_idx
    const uint32_t expected_snap = (edit_idx / 64U) * 64U;
    const uint32_t expected_step = expected_snap / 64U;

    nc16::GdpEditSnapResult snap{};
    CHECK(edit_ring.RestoreForEditedPrompt(
              edited.data(), static_cast<uint32_t>(edited.size()),
              restored.data(), gdp_bytes, out_hs.data(),
              static_cast<uint32_t>(out_hs.size()), &snap) == 0,
          "RestoreForEditedPrompt (Pass A) failed");
    CHECK(snap.found && snap.snapped_tokens == expected_snap,
          "snapped_tokens mismatch");
    CHECK(snap.replay_tokens == total_len - expected_snap,
          "replay_tokens mismatch");
    CHECK(std::memcmp(restored.data(), expected_states[expected_step].data(),
                      gdp_bytes) == 0,
          "Pass A 0-ULP GDP memcmp mismatch!");
    CHECK(snap.dsa_handle_count == expected_handles[expected_step].size(),
          "Pass A DSA handle count mismatch");
    for (size_t i = 0; i < snap.dsa_handle_count; ++i) {
      CHECK(out_hs[i] == expected_handles[expected_step][i],
            "Pass A DSA handle mismatch");
    }
    if (!snap.from_ssd_spill) {
      hot_ram_ms += snap.restore_ms;
      hot_ram_cnt++;
    }
  }

  // Pass B: Force ALL hot checkpoints to O_DIRECT SSD spill and re-verify ALL 5!
  const uint32_t spilled = edit_ring.ForceSpillAllToSsd();
  CHECK(spilled > 0, "ForceSpillAllToSsd should spill >= 1 hot checkpoint");
  double ssd_ms_sum = 0.0;
  for (int32_t off : edit_offsets) {
    std::vector<int32_t> edited = base_tokens;
    const uint32_t edit_idx = static_cast<uint32_t>(
        static_cast<int32_t>(total_len) + off);
    edited[edit_idx] ^= 0x54321;

    const uint32_t expected_snap = (edit_idx / 64U) * 64U;
    const uint32_t expected_step = expected_snap / 64U;

    nc16::GdpEditSnapResult snap{};
    CHECK(edit_ring.RestoreForEditedPrompt(
              edited.data(), static_cast<uint32_t>(edited.size()),
              restored.data(), gdp_bytes, out_hs.data(),
              static_cast<uint32_t>(out_hs.size()), &snap) == 0,
          "RestoreForEditedPrompt (Pass B SSD) failed");
    CHECK(snap.found && snap.from_ssd_spill,
          "Pass B must restore from O_DIRECT SSD spill");
    CHECK(snap.snapped_tokens == expected_snap, "Pass B snapped_tokens mismatch");
    CHECK(std::memcmp(restored.data(), expected_states[expected_step].data(),
                      gdp_bytes) == 0,
          "Pass B 0-ULP SSD GDP memcmp mismatch!");
    ssd_ms_sum += snap.restore_ms;
  }

  const nc16::GdpEditRingStats st_end = edit_ring.Stats();
  CHECK(st_end.crc_errors == 0, "CRC errors must be 0");
  CHECK(st_end.peak_ram_bytes <= ecfg.max_ram_bytes,
        "peak_ram_bytes exceeded 32 MiB cap");

  printf(
      "[PASS] Test 4 (EditRing 4096-tok edits -1,-17,-64,-129,-512): "
      "hot_ram_avg=%.2f ms (%u hits), ssd_spill_avg=%.2f ms (5/5 0-ULP), "
      "peak_ram=%.2f MiB <= 32.0 MiB, crc_err=0\n",
      hot_ram_cnt > 0 ? (hot_ram_ms / hot_ram_cnt) : 0.0, hot_ram_cnt,
      ssd_ms_sum / 5.0,
      static_cast<double>(st_end.peak_ram_bytes) / (1024.0 * 1024.0));

  edit_ring.Clear();
  ::unlink(spill_path.c_str());
  return 0;
}

// ---------------------------------------------------------------------------
// Test 5: 1,050+ Ring Wrap Stress Test + Combined <= 64.0 MiB Cap Verification
// ---------------------------------------------------------------------------
int Test5_ThousandWrapStressAnd64MiBCap() {
  const std::string spill_path =
      "/tmp/test_gdp_ring_stress_" + std::to_string(getpid()) + ".bin";

  // Level 1: Full 32L NemoChonk-95B BF16 SpecRing (15.09 + 13.69 = 28.78 MiB!)
  nc16::GdpSpecRingConfig scfg;
  scfg.n_layers = 32;
  scfg.n_heads = 24;
  scfg.n_hh = 3;
  scfg.k_dim = 128;
  scfg.v_dim = 64;
  scfg.conv_width = 3;
  scfg.max_k = 16;
  scfg.state_precision = nc16::GdpStatePrecision::kBf16;
  scfg.delta_precision = nc16::GdpStatePrecision::kBf16;
  nc16::GdpSpecRing spec_ring(scfg);

  // Level 2: Strided EditRing with 32 MiB hot RAM cap + O_DIRECT SSD spill
  // Combined cap: 28.78 + 32.00 = 60.78 MiB <= 64.00 MiB!
  nc16::GdpEditRingConfig ecfg;
  ecfg.stride_tokens = 64;
  ecfg.ring_slots = 16;
  ecfg.max_ram_bytes = 32ULL * 1024 * 1024;
  ecfg.max_spill_bytes = 256ULL * 1024 * 1024;
  ecfg.spill_path = spill_path;
  ecfg.spill_use_o_direct = true;
  ecfg.compression_mode = nc16::RadixCompressionMode::kAuto;
  ecfg.verify_crc_on_restore = true;
  ecfg.codec_threads = 4;
  nc16::GdpEditRing edit_ring(ecfg);
  const uint64_t baseline_ram_bytes = edit_ring.Stats().resident_ram_bytes;

  // Use 512 KiB state payloads for 1,066 rapid writes (= 1,050 wraps!) while
  // still exercising full AVX-512 codec, O_DIRECT SSD spill, free-list reuse,
  // and 8L DSA KV page refcounting.
  const uint64_t stress_state_bytes = 512ULL * 1024ULL;
  std::vector<uint8_t> payload;
  FillRealisticGdpState(9001, stress_state_bytes, true, &payload);
  std::vector<int32_t> toks(64);
  std::vector<nc16::DsaPageHandle> hs(8);

  const uint32_t total_writes = 1066;  // 16 initial + 1,050 circular wraps!
  for (uint32_t w = 0; w < total_writes; ++w) {
    // Unique 64-tok prompt per write so every write is a distinct checkpoint
    for (uint32_t i = 0; i < 64; ++i) {
      toks[i] = static_cast<int32_t>(w * 1000U + i);
    }
    // Mutate a few bytes so CRC & content are unique
    payload[0] = static_cast<uint8_t>(w & 0xFFU);
    payload[1] = static_cast<uint8_t>((w >> 8) & 0xFFU);
    for (uint32_t l = 0; l < 8; ++l) {
      hs[l] = nc16::DsaPageHandle{
          l, w, (static_cast<uint64_t>(w) * 8ULL + l) * 4096ULL, 64, 0};
    }
    CHECK(edit_ring.RecordCheckpoint(toks.data(), 64, payload.data(),
                                     stress_state_bytes, 2, hs.data(), 8,
                                     nullptr, 0, nullptr, 0, 10.0) == 0,
          "stress RecordCheckpoint failed");

    // Periodically force spill to exercise SSD free-list alloc/free over 1,000+ wraps!
    if ((w % 32U) == 31U) {
      edit_ring.ForceSpillAllToSsd();
    }
  }

  const nc16::GdpEditRingStats st = edit_ring.Stats();
  const uint64_t combined_peak_bytes =
      spec_ring.TotalRamBytes() + st.peak_ram_bytes;
  const double combined_peak_mib =
      static_cast<double>(combined_peak_bytes) / (1024.0 * 1024.0);

  CHECK(st.ring_wraps == 1050, "expected exactly 1,050 circular wraps");
  CHECK(st.live_slots == 16, "expected 16 live slots after 1,050 wraps");
  CHECK(st.live_kv_pages <= 16ULL * 8ULL,
        "KV page leak detected across 1,050 wraps!");
  CHECK(st.ssd_bytes_used <= 16ULL * stress_state_bytes * 2ULL,
        "SSD spill block leak detected across 1,050 wraps!");
  CHECK(combined_peak_bytes <= 64ULL * 1024 * 1024,
        "Combined Level 1 + Level 2 RAM exceeded 64.0 MiB hard cap!");
  CHECK(st.crc_errors == 0, "CRC errors must be 0");

  // Clear and prove 0 residual RAM/SSD/KV leaks!
  edit_ring.Clear();
  const nc16::GdpEditRingStats st_clr = edit_ring.Stats();
  CHECK(st_clr.live_slots == 0, "live_slots must be 0 after Clear");
  CHECK(st_clr.live_kv_pages == 0, "live_kv_pages must be 0 after Clear (0 leaks!)");
  CHECK(st_clr.ssd_bytes_used == 0, "ssd_bytes_used must be 0 after Clear (0 leaks!)");
  CHECK(st_clr.resident_ram_bytes == baseline_ram_bytes,
        "resident_ram_bytes must return to exact empty-root baseline after Clear");

  printf(
      "[PASS] Test 5 (1,050-wrap stress + <=64 MiB cap): wraps=%llu, "
      "L1=%.2f MiB + L2_peak=%.2f MiB = %.2f MiB <= 64.0 MiB | "
      "post-clear: kv_pages=%llu, ssd_bytes=%llu, ram_delta=%llu B (0 leaks!)\n",
      static_cast<unsigned long long>(st.ring_wraps),
      static_cast<double>(spec_ring.TotalRamBytes()) / (1024.0 * 1024.0),
      static_cast<double>(st.peak_ram_bytes) / (1024.0 * 1024.0),
      combined_peak_mib,
      static_cast<unsigned long long>(st_clr.live_kv_pages),
      static_cast<unsigned long long>(st_clr.ssd_bytes_used),
      static_cast<unsigned long long>(st_clr.resident_ram_bytes - baseline_ram_bytes));

  ::unlink(spill_path.c_str());
  return 0;
}

}  // namespace

int main() {
  if (Test1_SpecRingParityAllK() != 0) return 1;
  if (Test2_ForwardReplayVsAlgebraicReverse() != 0) return 1;
  if (Test3_Full32LSpecRingBench() != 0) return 1;
  if (Test4_EditRingShortInvalidations() != 0) return 1;
  if (Test5_ThousandWrapStressAnd64MiBCap() != 0) return 1;
  printf("ALL 5 C++ GDP RING BUFFER TESTS PASSED! peak_rss=%.3f GiB\n",
         PeakRssGib());
  return 0;
}
