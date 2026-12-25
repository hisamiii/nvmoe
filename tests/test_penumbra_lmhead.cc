// Copyright 2026 NemoChonk-16G Contributors
// Comprehensive C++20 verification suite for Zero-Duplicate-RAM Progressive
// Bitplane Penumbra lm_head (100% Bit-Exact, 0 bit error, 0 dropped argmax).

#include "penumbra_lmhead.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

double PeakRssGiB() {
  struct rusage ru {};
  getrusage(RUSAGE_SELF, &ru);
  return static_cast<double>(ru.ru_maxrss) / (1024.0 * 1024.0);
}

// Test 1: Universal ALL-65,536 uint16 bit-pattern exactness (+0, -0, subnormals,
// normals, +-Inf, ALL NaN payloads) + all-zero block + adversarial scale edges.
void TestAll65536BitPatterns() {
  constexpr uint32_t kK = 256u;
  constexpr uint32_t kV = 256u + 4u;  // 256*256 = 65,536 + 4 extra edge rows
  std::vector<uint16_t> w(static_cast<size_t>(kV) * kK, 0u);

  // Fill first 256 rows with every single uint16 value 0x0000..0xFFFF
  for (uint32_t i = 0u; i < 65536u; ++i) {
    w[i] = static_cast<uint16_t>(i);
  }
  // Row 256: all +0.0
  // Row 257: all -0.0
  std::fill_n(w.data() + static_cast<size_t>(257u) * kK, kK, static_cast<uint16_t>(0x8000u));
  // Row 258: alternating +0.0 and -0.0
  for (uint32_t c = 0u; c < kK; ++c) {
    w[static_cast<size_t>(258u) * kK + c] = (c & 1u) ? 0x8000u : 0x0000u;
  }
  // Row 259: extreme subnormals, max finite BF16 (0x7F7F / 0xFF7F), and single outlier
  for (uint32_t c = 0u; c < kK; ++c) {
    if (c == 0u) w[static_cast<size_t>(259u) * kK + c] = 0x7F7Fu;
    else if (c == 1u) w[static_cast<size_t>(259u) * kK + c] = 0xFF7Fu;
    else if (c == 2u) w[static_cast<size_t>(259u) * kK + c] = 0x0001u;
    else if (c == 3u) w[static_cast<size_t>(259u) * kK + c] = 0x8001u;
    else w[static_cast<size_t>(259u) * kK + c] = 0x3F80u;  // +1.0
  }

  nc16::PenumbraLmHead codec;
  if (!codec.PackFromBf16(w.data(), kV, kK, 4u)) {
    std::fprintf(stderr, "[FAIL] PackFromBf16 failed on all-65536 test\n");
    std::exit(1);
  }

  std::vector<uint16_t> recon(kK);
  uint64_t bit_errs = 0ull;
  for (uint32_t r = 0u; r < kV; ++r) {
    codec.ReconstructRow(r, recon.data());
    const uint16_t* ref = w.data() + static_cast<size_t>(r) * kK;
    if (std::memcmp(recon.data(), ref, kK * sizeof(uint16_t)) != 0) {
      for (uint32_t c = 0u; c < kK; ++c) {
        if (recon[c] != ref[c]) {
          if (bit_errs < 8u) {
            std::fprintf(stderr, "  mismatch r=%u c=%u got=0x%04x exp=0x%04x\n",
                         r, c, recon[c], ref[c]);
          }
          ++bit_errs;
        }
      }
    }
  }
  if (bit_errs != 0ull) {
    std::fprintf(stderr, "[FAIL] TestAll65536BitPatterns: %llu mismatches!\n",
                 static_cast<unsigned long long>(bit_errs));
    std::exit(1);
  }

  // Verify Save/Load binary roundtrip
  const std::string tmp_path =
      "/tmp/nc16_penumbra_test_" + std::to_string(getpid()) + ".bin";
  if (!codec.SaveToFile(tmp_path.c_str())) {
    std::fprintf(stderr, "[FAIL] SaveToFile failed\n");
    std::exit(1);
  }
  nc16::PenumbraLmHead loaded;
  if (!loaded.LoadFromFile(tmp_path.c_str())) {
    ::unlink(tmp_path.c_str());
    std::fprintf(stderr, "[FAIL] LoadFromFile failed\n");
    std::exit(1);
  }
  ::unlink(tmp_path.c_str());

  if (loaded.q4_nib != codec.q4_nib || loaded.q4_scale != codec.q4_scale ||
      loaded.rad != codec.rad || loaded.row_off != codec.row_off ||
      loaded.chunk_len != codec.chunk_len || loaded.res_words != codec.res_words) {
    std::fprintf(stderr, "[FAIL] Save/Load roundtrip mismatch!\n");
    std::exit(1);
  }

  std::printf("[PASS] TestAll65536BitPatterns (all 65,536 u16 incl -0/sub/Inf/NaN + Save/Load: 0 bit errors)\n");
}

// Test 2: Adversarial tie-breaking (#882 F13), M4 outlier cancellation,
// forced overflow fallback (max_surv=1), and zero-vector query.
void TestAdversarialEdges() {
  constexpr uint32_t kV = 512u;
  constexpr uint32_t kK = 3072u;
  std::mt19937 rng(20261225u);
  std::normal_distribution<float> nd(0.0f, 0.02f);

  std::vector<uint16_t> w(static_cast<size_t>(kV) * kK);
  for (size_t i = 0; i < w.size(); ++i) {
    float v = nd(rng);
    uint32_t u = std::bit_cast<uint32_t>(v);
    uint32_t lsb = (u >> 16) & 1u;
    w[i] = static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
  }

  // Inject exact 4-way tie on rows 17, 131, 299, 480 (identical bit patterns!)
  const uint32_t tie_rows[4] = {17u, 131u, 299u, 480u};
  for (uint32_t c = 0u; c < kK; ++c) {
    // Give tie rows a strong recognizable pattern
    float v = (c % 3u == 0u) ? 0.25f : -0.125f;
    uint16_t b = static_cast<uint16_t>(std::bit_cast<uint32_t>(v) >> 16);
    for (uint32_t r : tie_rows) {
      w[static_cast<size_t>(r) * kK + c] = b;
    }
  }

  // Inject M4 outlier-cancellation row at row 42: 1.0 at j%128==0, 0.0 elsewhere
  // (exact on Q4 grid -> R_r == 0, tests scale-cancellation guard!)
  for (uint32_t c = 0u; c < kK; ++c) {
    w[static_cast<size_t>(42u) * kK + c] = (c % 128u == 0u) ? 0x3F80u : 0x0000u;
  }

  nc16::PenumbraLmHead codec;
  if (!codec.PackFromBf16(w.data(), kV, kK, 4u)) {
    std::fprintf(stderr, "[FAIL] PackFromBf16 failed on adversarial test\n");
    std::exit(1);
  }

  // 2a. Exact 4-way tie query -> MUST deterministically pick lowest ID = 17!
  std::vector<float> x_tie(kK);
  for (uint32_t c = 0u; c < kK; ++c) {
    x_tie[c] = (c % 3u == 0u) ? 1.0f : -0.5f;
  }
  uint32_t ref_id = 0u;
  float ref_lg = 0.0f;
  nc16::PenumbraBruteForceRawBf16(w.data(), kV, kK, x_tie.data(), &ref_id, &ref_lg);
  if (ref_id != 17u) {
    std::fprintf(stderr, "[FAIL] Expected tie ref_id=17, got %u\n", ref_id);
    std::exit(1);
  }

  nc16::PenumbraQueryStats st{};
  auto res = codec.QueryTop1(x_tie.data(), /*max_surv=*/64u, /*n_shards=*/8u, -1e-4f, &st);
  if (res.best_id != 17u ||
      std::bit_cast<uint32_t>(res.best_logit) != std::bit_cast<uint32_t>(ref_lg)) {
    std::fprintf(stderr, "[FAIL] Exact tie normal path: got (%u, %.6f) exp (17, %.6f)\n",
                 res.best_id, res.best_logit, ref_lg);
    std::exit(1);
  }

  // 2b. Forced overflow (max_surv = 1) on exact 4-way tie -> MUST trigger fallback & still pick 17!
  auto res_ovf = codec.QueryTop1(x_tie.data(), /*max_surv=*/1u, /*n_shards=*/8u, -1e-4f, &st);
  if (!st.overflow_triggered || st.fallback_evaluated < 4u || res_ovf.best_id != 17u ||
      std::bit_cast<uint32_t>(res_ovf.best_logit) != std::bit_cast<uint32_t>(ref_lg)) {
    std::fprintf(stderr, "[FAIL] Forced overflow tie path: ovf=%d fb=%u id=%u\n",
                 st.overflow_triggered ? 1 : 0, st.fallback_evaluated, res_ovf.best_id);
    std::exit(1);
  }

  // 2c. M4 outlier cancellation query: x = +1e4 on non-multiple-of-128, +1.0 on multiple-of-128
  // Also test pure cancellation x[0::128] = 0, x[rest] = 1e4
  std::vector<float> x_m4(kK, 1.0e4f);
  for (uint32_t c = 0u; c < kK; c += 128u) x_m4[c] = 0.0f;
  nc16::PenumbraBruteForceRawBf16(w.data(), kV, kK, x_m4.data(), &ref_id, &ref_lg);
  auto res_m4 = codec.QueryTop1(x_m4.data(), /*max_surv=*/512u, /*n_shards=*/8u, -1e-4f, &st);
  if (res_m4.best_id != ref_id ||
      std::bit_cast<uint32_t>(res_m4.best_logit) != std::bit_cast<uint32_t>(ref_lg)) {
    std::fprintf(stderr, "[FAIL] M4 cancellation query mismatch: got (%u, %.6f) exp (%u, %.6f)\n",
                 res_m4.best_id, res_m4.best_logit, ref_id, ref_lg);
    std::exit(1);
  }
  // Explicitly verify ub[42] >= exact_dot[42] (0.0f) under M4 cancellation!
  std::vector<float> x_bias(kK / 128u, 0.0f);
  float tot_sq = 0.0f;
  for (uint32_t b = 0u; b < kK / 128u; ++b) {
    float s = 0.0f;
    for (uint32_t j = 0u; j < 128u; ++j) {
      float xv = x_m4[b * 128u + j];
      s += xv;
      tot_sq = std::fmaf(xv, xv, tot_sq);
    }
    x_bias[b] = -8.0f * s;
  }
  float xn = nc16::PenumbraBumpUp1Ulp(std::fmaf(std::sqrt(tot_sq), 1.0002f, 1.0e-6f));
  float q42 = codec.ScreenQDotRow(42u, x_m4.data(), x_bias.data());
  float ub42 = nc16::PenumbraBumpUp1Ulp(std::fmaf(codec.rad[42u], xn, q42));
  float ex42 = codec.ExactDotRow(42u, x_m4.data());
  if (!(ub42 >= ex42)) {
    std::fprintf(stderr, "[FAIL] M4 soundness violation on row 42: ub=%.6f < exact=%.6f\n",
                 ub42, ex42);
    std::exit(1);
  }

  // 2d. Zero vector query x = 0 -> all 512 rows tie at 0.0 -> MUST pick lowest ID = 0!
  std::vector<float> x_zero(kK, 0.0f);
  auto res_z = codec.QueryTop1(x_zero.data(), /*max_surv=*/16u, /*n_shards=*/8u, -1e-4f, &st);
  if (!st.overflow_triggered || res_z.best_id != 0u || res_z.best_logit != 0.0f) {
    std::fprintf(stderr, "[FAIL] Zero query failed: ovf=%d id=%u lg=%.6f\n",
                 st.overflow_triggered ? 1 : 0, res_z.best_id, res_z.best_logit);
    std::exit(1);
  }

  std::printf("[PASS] TestAdversarialEdges (exact 4-way tie=17, forced overflow=17, M4 cancel ub=%.2f>=%.2f, x=0->id=0)\n",
              ub42, ex42);
}

// Test 3: Real 262,144 x 3,072 output.weight full pack, 0-bit-error verify, RAM budget,
// and 100 real-scale + adversarial queries (align=0.05..0.50, M4 cancel, forced overflow).
void TestReal262KOutputWeight(const std::string& shard_path,
                              uint64_t data_offset,
                              uint32_t V,
                              uint32_t K,
                              uint32_t num_threads) {
  int fd = open(shard_path.c_str(), O_RDONLY);
  if (fd < 0) {
    std::fprintf(stderr, "[FAIL] Cannot open %s\n", shard_path.c_str());
    std::exit(1);
  }
  struct stat st_buf {};
  if (fstat(fd, &st_buf) != 0) {
    close(fd);
    std::fprintf(stderr, "[FAIL] fstat failed\n");
    std::exit(1);
  }
  const uint64_t map_len = static_cast<uint64_t>(st_buf.st_size);
  const uint64_t raw_bytes = static_cast<uint64_t>(V) * K * sizeof(uint16_t);
  if (data_offset + raw_bytes > map_len) {
    close(fd);
    std::fprintf(stderr, "[FAIL] data_offset + raw_bytes out of file range\n");
    std::exit(1);
  }
  void* mapped = mmap(nullptr, map_len, PROT_READ, MAP_PRIVATE, fd, 0);
  close(fd);
  if (mapped == MAP_FAILED) {
    std::fprintf(stderr, "[FAIL] mmap failed\n");
    std::exit(1);
  }
  const uint16_t* w_bf16 =
      reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(mapped) + data_offset);

  // 3a. Pack ALL 262,144 x 3,072 weights
  nc16::PenumbraLmHead codec;
  auto t0 = std::chrono::steady_clock::now();
  if (!codec.PackFromBf16(w_bf16, V, K, num_threads)) {
    munmap(mapped, map_len);
    std::fprintf(stderr, "[FAIL] PackFromBf16 failed on real 262K output.weight\n");
    std::exit(1);
  }
  auto t1 = std::chrono::steady_clock::now();
  const double pack_s = std::chrono::duration<double>(t1 - t0).count();
  const double pack_mbs = (static_cast<double>(raw_bytes) / 1.0e6) / std::max(pack_s, 1e-9);

  // 3b. Exact RAM accounting
  const double phase_a_mib = static_cast<double>(codec.PhaseABytes()) / 1048576.0;
  const double phase_b_mib = static_cast<double>(codec.PhaseBBytes()) / 1048576.0;
  const double total_mib = static_cast<double>(codec.TotalBytes()) / 1048576.0;
  const double total_gib = static_cast<double>(codec.TotalBytes()) / 1073741824.0;
  // v3 output.weight (1,102,534,144 B = 1,051.458 MiB) + Q4_G128 shadow (416,288,768 B = 397.004 MiB)
  constexpr double kV3PlusDupMiB = (1102534144.0 + 416288768.0) / 1048576.0;
  const double freed_mib = kV3PlusDupMiB - total_mib;

  if (total_gib > 1.08) {
    munmap(mapped, map_len);
    std::fprintf(stderr, "[FAIL] Total RAM %.4f GiB exceeds 1.08 GiB target!\n", total_gib);
    std::exit(1);
  }

  // 3c. Verify 0 bit errors across ALL 262,144 x 3,072 = 805,306,368 weights (memcmp == 0!)
  auto tv0 = std::chrono::steady_clock::now();
  const uint32_t v_threads = std::max<uint32_t>(1u, std::min<uint32_t>(num_threads, 12u));
  std::vector<uint64_t> thr_errs(v_threads, 0ull);
  auto v_worker = [&](uint32_t tid) {
    const uint32_t r0 = (V * tid) / v_threads;
    const uint32_t r1 = (V * (tid + 1u)) / v_threads;
    std::vector<uint16_t> recon(K);
    uint64_t local_err = 0ull;
    for (uint32_t r = r0; r < r1; ++r) {
      codec.ReconstructRow(r, recon.data());
      const uint16_t* ref = w_bf16 + static_cast<size_t>(r) * K;
      if (std::memcmp(recon.data(), ref, static_cast<size_t>(K) * sizeof(uint16_t)) != 0) {
        for (uint32_t c = 0u; c < K; ++c) {
          if (recon[c] != ref[c]) ++local_err;
        }
      }
    }
    thr_errs[tid] = local_err;
  };
  {
    std::vector<std::thread> vth;
    for (uint32_t t = 0u; t < v_threads; ++t) vth.emplace_back(v_worker, t);
    for (auto& th : vth) th.join();
  }
  uint64_t total_bit_errors = 0ull;
  for (uint64_t e : thr_errs) total_bit_errors += e;
  auto tv1 = std::chrono::steady_clock::now();
  const double verify_s = std::chrono::duration<double>(tv1 - tv0).count();
  const double verify_mbs = (static_cast<double>(raw_bytes) / 1.0e6) / std::max(verify_s, 1e-9);
  if (total_bit_errors != 0ull) {
    munmap(mapped, map_len);
    std::fprintf(stderr, "[FAIL] Real 262K verification found %llu bit errors!\n",
                 static_cast<unsigned long long>(total_bit_errors));
    std::exit(1);
  }

  // 3d. 100 real-scale & adversarial queries on ALL 262,144 rows:
  //   - 84 queries across align = 0.05..0.50 (12 alignment levels x 7 seeds each)
  //   - 8 outlier-cancellation queries (M4: constant shift + real row alignment)
  //   - 4 forced-overflow queries (max_surv = 1 & max_surv = 4 on real align=0.10..0.30)
  //   - 4 near-tie / multi-row-mixture queries (equal blend of 2 real rows!)
  constexpr uint32_t kNumQueries = 100u;
  std::mt19937 rng(7772026u);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  const float aligns[12] = {0.05f, 0.08f, 0.10f, 0.12f, 0.15f, 0.20f,
                            0.25f, 0.30f, 0.35f, 0.40f, 0.45f, 0.50f};

  uint32_t fn_count = 0u;
  uint32_t argmax_mismatch = 0u;
  uint32_t logit_bit_diff = 0u;
  uint32_t overflow_count = 0u;
  std::vector<uint32_t> surv_normal_hi;   // align >= 0.25 (normal decode regime)
  std::vector<uint32_t> surv_ge_020;      // align >= 0.20
  std::vector<uint32_t> surv_all_align;   // all 84 align=0.05..0.50
  std::vector<uint32_t> surv_by_alpha[12];

  struct QuerySpec {
    std::vector<float> x;
    uint32_t max_surv = 1024u;
    bool is_hi_align = false;
    bool is_align_sweep = false;
  };
  std::vector<QuerySpec> qspecs(kNumQueries);
  std::vector<float> target_w(K);

  for (uint32_t q = 0u; q < kNumQueries; ++q) {
    auto& qs = qspecs[q];
    qs.x.resize(K);
    if (q < 84u) {
      qs.is_align_sweep = true;
      const float alpha = aligns[q % 12u];
      qs.is_hi_align = (alpha >= 0.20f);
      const uint32_t target_row = (1000u + q * 3089u) % V;
      const uint16_t* tw = w_bf16 + static_cast<size_t>(target_row) * K;
      double wn2 = 0.0;
      for (uint32_t c = 0u; c < K; ++c) {
        target_w[c] = nc16::PenumbraBf16ToF32(tw[c]);
        wn2 += static_cast<double>(target_w[c]) * static_cast<double>(target_w[c]);
      }
      const float inv_wn = 1.0f / static_cast<float>(std::sqrt(std::max(wn2, 1e-12)));
      double dot_gw = 0.0;
      for (uint32_t c = 0u; c < K; ++c) {
        qs.x[c] = nd(rng);
        dot_gw += static_cast<double>(qs.x[c]) * static_cast<double>(target_w[c] * inv_wn);
      }
      double gn2 = 0.0;
      for (uint32_t c = 0u; c < K; ++c) {
        qs.x[c] -= static_cast<float>(dot_gw) * (target_w[c] * inv_wn);
        gn2 += static_cast<double>(qs.x[c]) * static_cast<double>(qs.x[c]);
      }
      const float inv_gn = 1.0f / static_cast<float>(std::sqrt(std::max(gn2, 1e-12)));
      const float beta = std::sqrt(std::max(0.0f, 1.0f - alpha * alpha));
      for (uint32_t c = 0u; c < K; ++c) {
        qs.x[c] = 10.0f * (alpha * (target_w[c] * inv_wn) + beta * (qs.x[c] * inv_gn));
      }
    } else if (q < 92u) {
      const uint32_t target_row = (5000u + (q - 84u) * 29989u) % V;
      const uint16_t* tw = w_bf16 + static_cast<size_t>(target_row) * K;
      const float dc = ((q & 1u) ? 500.0f : -500.0f);
      for (uint32_t c = 0u; c < K; ++c) {
        qs.x[c] = dc + 40.0f * nc16::PenumbraBf16ToF32(tw[c]);
      }
    } else if (q < 96u) {
      qs.max_surv = (q % 2u == 0u) ? 1u : 4u;
      const uint32_t target_row = (12345u + (q - 92u) * 51001u) % V;
      const uint16_t* tw = w_bf16 + static_cast<size_t>(target_row) * K;
      for (uint32_t c = 0u; c < K; ++c) {
        qs.x[c] = 0.15f * nd(rng) + 3.0f * nc16::PenumbraBf16ToF32(tw[c]);
      }
    } else {
      const uint32_t rA = (2000u + (q - 96u) * 41117u) % V;
      const uint32_t rB = (rA + 77777u) % V;
      const uint16_t* twA = w_bf16 + static_cast<size_t>(rA) * K;
      const uint16_t* twB = w_bf16 + static_cast<size_t>(rB) * K;
      for (uint32_t c = 0u; c < K; ++c) {
        qs.x[c] = 5.0f * (nc16::PenumbraBf16ToF32(twA[c]) + nc16::PenumbraBf16ToF32(twB[c]));
      }
    }
  }

  struct QueryOutcome {
    uint32_t ref_id = 0u;
    float ref_lg = 0.0f;
    uint32_t got_id = 0u;
    float got_lg = 0.0f;
    uint32_t surv_count = 0u;
    float tau = 0.0f;
    bool overflow = false;
    bool fn = false;
  };
  std::vector<QueryOutcome> outcomes(kNumQueries);

  auto tq0 = std::chrono::steady_clock::now();
  const uint32_t q_threads = std::max<uint32_t>(1u, std::min<uint32_t>(num_threads, 8u));
  auto q_worker = [&](uint32_t tid) {
    for (uint32_t q = tid; q < kNumQueries; q += q_threads) {
      const auto& qs = qspecs[q];
      auto& oc = outcomes[q];
      nc16::PenumbraBruteForceRawBf16(w_bf16, V, K, qs.x.data(), &oc.ref_id, &oc.ref_lg);
      nc16::PenumbraQueryStats st{};
      auto res = codec.QueryTop1(qs.x.data(), qs.max_surv, /*n_shards=*/64u, -1.0e-4f, &st);
      oc.got_id = res.best_id;
      oc.got_lg = res.best_logit;
      oc.surv_count = st.surv_count;
      oc.tau = st.tau;
      oc.overflow = st.overflow_triggered;
      if (!st.overflow_triggered) {
        bool found = std::find(res.surv_ids.begin(), res.surv_ids.end(), oc.ref_id) !=
                     res.surv_ids.end();
        oc.fn = !found;
      }
    }
  };
  std::vector<std::thread> qth;
  for (uint32_t t = 0u; t < q_threads; ++t) qth.emplace_back(q_worker, t);
  for (auto& th : qth) th.join();
  auto tq1 = std::chrono::steady_clock::now();
  const double q_s = std::chrono::duration<double>(tq1 - tq0).count();

  for (uint32_t q = 0u; q < kNumQueries; ++q) {
    const auto& qs = qspecs[q];
    const auto& oc = outcomes[q];
    if (oc.overflow) ++overflow_count;
    if (qs.is_align_sweep) {
      surv_all_align.push_back(oc.surv_count);
      surv_by_alpha[q % 12u].push_back(oc.surv_count);
      if (qs.is_hi_align) surv_ge_020.push_back(oc.surv_count);
      if (aligns[q % 12u] >= 0.25f) surv_normal_hi.push_back(oc.surv_count);
    }
    if (oc.fn) {
      ++fn_count;
      std::fprintf(stderr, "  [FN] q=%u ref_id=%u ref_lg=%.6f tau=%.6f surv=%u\n",
                   q, oc.ref_id, oc.ref_lg, oc.tau, oc.surv_count);
    }
    if (oc.got_id != oc.ref_id) {
      ++argmax_mismatch;
      std::fprintf(stderr, "  [ARGMAX] q=%u got=(%u,%.6f) exp=(%u,%.6f) ovf=%d\n",
                   q, oc.got_id, oc.got_lg, oc.ref_id, oc.ref_lg, oc.overflow ? 1 : 0);
    }
    if (std::bit_cast<uint32_t>(oc.got_lg) != std::bit_cast<uint32_t>(oc.ref_lg)) {
      ++logit_bit_diff;
      std::fprintf(stderr, "  [LOGIT_BITS] q=%u got=0x%08x exp=0x%08x\n",
                   q, std::bit_cast<uint32_t>(oc.got_lg), std::bit_cast<uint32_t>(oc.ref_lg));
    }
  }

  munmap(mapped, map_len);

  if (fn_count != 0u || argmax_mismatch != 0u || logit_bit_diff != 0u) {
    std::fprintf(stderr,
                 "[FAIL] Real 262K 100-query exactness failed: fn=%u argmax_err=%u bit_diff=%u\n",
                 fn_count, argmax_mismatch, logit_bit_diff);
    std::exit(1);
  }

  std::sort(surv_normal_hi.begin(), surv_normal_hi.end());
  std::sort(surv_ge_020.begin(), surv_ge_020.end());
  std::sort(surv_all_align.begin(), surv_all_align.end());
  const uint32_t hi25_min = surv_normal_hi.front();
  const uint32_t hi25_med = surv_normal_hi[surv_normal_hi.size() / 2u];
  const uint32_t hi25_max = surv_normal_hi.back();
  const uint32_t hi20_min = surv_ge_020.front();
  const uint32_t hi20_med = surv_ge_020[surv_ge_020.size() / 2u];
  const uint32_t hi20_max = surv_ge_020.back();
  const uint32_t all_min = surv_all_align.front();
  const uint32_t all_med = surv_all_align[surv_all_align.size() / 2u];
  const uint32_t all_max = surv_all_align.back();

  std::printf("[PASS] TestReal262KOutputWeight (V=%u, K=%u, 805,306,368 weights):\n", V, K);
  std::printf("  RAM_PHASE_A_MIB=%.3f\n", phase_a_mib);
  std::printf("  RAM_PHASE_B_MIB=%.3f\n", phase_b_mib);
  std::printf("  RAM_TOTAL_MIB=%.3f\n", total_mib);
  std::printf("  RAM_TOTAL_GIB=%.4f\n", total_gib);
  std::printf("  RAM_V3_DUP_MIB=%.3f\n", kV3PlusDupMiB);
  std::printf("  RAM_FREED_MIB=%.3f\n", freed_mib);
  std::printf("  BIT_ERRORS=%llu\n", static_cast<unsigned long long>(total_bit_errors));
  std::printf("  PACK_SEC=%.3f PACK_MB_S=%.1f\n", pack_s, pack_mbs);
  std::printf("  VERIFY_SEC=%.3f VERIFY_MB_S=%.1f\n", verify_s, verify_mbs);
  std::printf("  QUERIES_100_SEC=%.3f FN=%u ARGMAX_ERR=%u LOGIT_BIT_DIFF=%u OVERFLOWS=%u\n",
              q_s, fn_count, argmax_mismatch, logit_bit_diff, overflow_count);
  std::printf("  SURV_ALIGN_GE_025_MIN_MED_MAX=%u/%u/%u\n", hi25_min, hi25_med, hi25_max);
  std::printf("  SURV_ALIGN_GE_020_MIN_MED_MAX=%u/%u/%u\n", hi20_min, hi20_med, hi20_max);
  std::printf("  SURV_ALIGN_ALL_005_050_MIN_MED_MAX=%u/%u/%u\n", all_min, all_med, all_max);
  std::printf("  SURV_MED_BY_ALIGN=");
  for (uint32_t a = 0u; a < 12u; ++a) {
    std::sort(surv_by_alpha[a].begin(), surv_by_alpha[a].end());
    uint32_t med = surv_by_alpha[a][surv_by_alpha[a].size() / 2u];
    std::printf("%s%.2f:%u", (a == 0u ? "" : ","), aligns[a], med);
  }
  std::printf("\n");
  std::printf("  PEAK_RSS_GIB=%.3f\n", PeakRssGiB());
}

}  // namespace

int main(int argc, char** argv) {
  std::string shard_path;
  uint64_t data_offset = 0ull;
  uint32_t V = 262144u;
  uint32_t K = 3072u;
  uint32_t threads = 8u;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--shard" && i + 1 < argc) shard_path = argv[++i];
    else if (a == "--offset" && i + 1 < argc) data_offset = std::stoull(argv[++i]);
    else if (a == "--vocab" && i + 1 < argc) V = static_cast<uint32_t>(std::stoul(argv[++i]));
    else if (a == "--hidden" && i + 1 < argc) K = static_cast<uint32_t>(std::stoul(argv[++i]));
    else if (a == "--threads" && i + 1 < argc) threads = static_cast<uint32_t>(std::stoul(argv[++i]));
  }

  TestAll65536BitPatterns();
  TestAdversarialEdges();

  if (!shard_path.empty()) {
    TestReal262KOutputWeight(shard_path, data_offset, V, K, threads);
  }
  const double peak_rss = PeakRssGiB();
  if (peak_rss > 8.0) {
    std::fprintf(stderr, "[FAIL] Peak RSS %.3f GiB exceeds 8.0 GiB limit!\n", peak_rss);
    return 1;
  }
  std::printf("ALL C++ PENUMBRA LM_HEAD TESTS PASSED (peak_rss=%.3f GiB <= 8.0 GiB)\n", peak_rss);
  return 0;
}
