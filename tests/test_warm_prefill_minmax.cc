// Copyright 2026 NemoChonk-16G Contributors
// C++ bit-exactness, F08 Radix FP32 GDP + DSA KV restore, Dual-Horizon pinning,
// Zero-Bubble Cross-Layer io_uring lookahead, and live SN5000S O_DIRECT test
// & micro-benchmark suite for `runtime/warm_prefill_engine.{h,cc}`.

#include <fcntl.h>
#include <sys/resource.h>
#include <unistd.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "nc16_format.h"
#include "npu_prefill_stream.h"
#include "warm_prefill_engine.h"

namespace {

constexpr const char* kDefaultNc16Path =
    "/home/q/Development/Projects/nemochonk-16g/models/"
    "nemochonk-nano-95b-mxfp4.nc16";

double PeakRssGib() {
  struct rusage ru {};
  getrusage(RUSAGE_SELF, &ru);
  return static_cast<double>(ru.ru_maxrss) / (1024.0 * 1024.0);
}

void GenerateZipfRoutingAllLayers(uint32_t L, uint32_t B, uint32_t K, uint32_t E,
                                  uint32_t seed, std::vector<int32_t>* out_ids,
                                  std::vector<float>* out_weights) {
  std::mt19937 rng(seed);
  std::vector<double> probs(E);
  for (uint32_t e = 0; e < E; ++e) {
    probs[e] = 1.0 / std::pow(static_cast<double>(e + 2), 0.78);
  }
  std::discrete_distribution<uint32_t> dist(probs.begin(), probs.end());
  std::uniform_real_distribution<float> wdist(0.05f, 1.0f);

  const size_t stride = static_cast<size_t>(B) * K;
  out_ids->resize(static_cast<size_t>(L) * stride);
  out_weights->resize(static_cast<size_t>(L) * stride);

  std::vector<uint8_t> seen(E, 0U);
  for (uint32_t l = 0; l < L; ++l) {
    for (uint32_t t = 0; t < B; ++t) {
      uint32_t got = 0;
      float wsum = 0.0f;
      const size_t base = static_cast<size_t>(l) * stride + static_cast<size_t>(t) * K;
      while (got < K) {
        uint32_t e = dist(rng);
        if (!seen[e]) {
          seen[e] = 1U;
          (*out_ids)[base + got] = static_cast<int32_t>(e);
          float w = wdist(rng);
          (*out_weights)[base + got] = w;
          wsum += w;
          got++;
        }
      }
      for (uint32_t k = 0; k < K; ++k) {
        (*out_weights)[base + k] /= wsum;
        seen[static_cast<size_t>((*out_ids)[base + k])] = 0U;
      }
    }
  }
}

void TestRadixFp32GdpAndDsaKvBitExact() {
  std::printf("[C++ TEST 1] Exact Radix Prefix Skip: 30.19 MiB FP32 GDP + "
              "8-layer O_DIRECT DSA KV page restore (memcmp == 0, F08 fix)\n");

  const std::string kv_path =
      "/tmp/nc16_warm_prefill_kv_test_" + std::to_string(::getpid()) + ".bin";

  nc16::ExactRadixConfig rcfg;
  rcfg.chunk_tokens = 128;
  rcfg.max_ram_bytes = 128ULL * 1024 * 1024;  // Fits 4x 30.19 MiB FP32 ckpts
  rcfg.verify_crc_on_restore = true;
  rcfg.dsa_n_layers = 8;
  rcfg.dsa_bytes_per_tok_per_layer = 512;
  rcfg.dsa_tokens_per_page = 64;  // 32 KiB per page (4K-aligned)
  rcfg.dsa_use_o_direct = true;

  nc16::ExactRadixStateCache radix(rcfg);
  assert(radix.OpenKvBacking(kv_path, /*use_o_direct=*/true, /*truncate=*/true) == 0);
  const uint32_t page_bytes = radix.DsaPageBytes();
  assert(page_bytes == 32768U);

  // Full 3,840-token prefix (30 chunks * 128) -> Turn 2 prompt = 4,096 tokens
  // (B_delta = 256) and 3,904 tokens (B_delta = 64)!
  constexpr uint32_t kPrefixTokens = 3840;
  std::vector<int32_t> prompt_4096(4096);
  for (uint32_t i = 0; i < 4096; ++i) {
    prompt_4096[i] = static_cast<int32_t>((i * 2654435761U) % 262144U);
  }

  // Construct exact 31,653,888 B (30.1875 MiB) FP32 GDP state with non-zero
  // low-16-bit mantissas that BF16 truncation (#882 F08) WOULD destroy!
  std::vector<float> gdp_fp32(nc16::kGdpStateElements);
  for (size_t i = 0; i < gdp_fp32.size(); ++i) {
    // Craft float with rich low 16-bit mantissa pattern.
    const uint32_t bits =
        0x3F800000U | static_cast<uint32_t>((i * 1103515245U + 12345U) & 0x007FFFFFU);
    std::memcpy(&gdp_fp32[i], &bits, sizeof(float));
  }
  const uint8_t* gdp_raw = reinterpret_cast<const uint8_t*>(gdp_fp32.data());
  assert(gdp_fp32.size() * sizeof(float) == nc16::kGdpStateFp32Bytes);

  // Write 8 layers * 60 pages = 480 DSA KV pages (15.0 MiB) via O_DIRECT!
  constexpr uint32_t kPagesPerLayer = kPrefixTokens / 64;  // 60
  std::vector<nc16::DsaPageHandle> dsa_handles;
  dsa_handles.reserve(8 * kPagesPerLayer);
  std::vector<uint8_t> gt_kv_pages(8 * kPagesPerLayer * page_bytes);
  std::vector<uint8_t> page_buf(page_bytes);

  for (uint32_t l = 0; l < 8; ++l) {
    for (uint32_t p = 0; p < kPagesPerLayer; ++p) {
      const size_t idx = static_cast<size_t>(l) * kPagesPerLayer + p;
      for (uint32_t b = 0; b < page_bytes; ++b) {
        page_buf[b] = static_cast<uint8_t>((l * 31U + p * 17U + b * 13U) & 0xFFU);
      }
      std::memcpy(gt_kv_pages.data() + idx * page_bytes, page_buf.data(), page_bytes);
      nc16::DsaPageHandle h{};
      assert(radix.WriteDsaKvPage(l, p, 64, page_buf.data(), page_bytes, &h) == 0);
      dsa_handles.push_back(h);
    }
  }

  // Also include hot unflushed DSA KV tail (4 KiB) + FP8 indexer tail (8 KiB).
  std::vector<uint8_t> hot_tail(4096);
  std::vector<uint8_t> idx_tail(8192);
  for (size_t i = 0; i < hot_tail.size(); ++i) hot_tail[i] = static_cast<uint8_t>((i * 7 + 3) & 0xFF);
  for (size_t i = 0; i < idx_tail.size(); ++i) idx_tail[i] = static_cast<uint8_t>((i * 11 + 5) & 0xFF);

  uint64_t node_id = 0;
  int rc = radix.SaveCheckpoint(
      prompt_4096.data(), kPrefixTokens, gdp_raw, nc16::kGdpStateFp32Bytes,
      nc16::GdpStatePrecision::kFp32Exact, dsa_handles.data(),
      static_cast<uint32_t>(dsa_handles.size()), hot_tail.data(),
      hot_tail.size(), idx_tail.data(), idx_tail.size(), &node_id);
  assert(rc == 0 && node_id > 0);
  assert(radix.ResidentBytes() <= 128ULL * 1024 * 1024);

  // Match Turn 2 full prompt (4096 tokens -> shrinks to B_delta = 256!)
  nc16::ExactRadixMatch match{};
  nc16::ExactRadixPayload restored{};
  assert(radix.MatchAndRestore(prompt_4096.data(), 4096, &match, &restored) == 0);
  assert(match.found);
  assert(match.matched_tokens == kPrefixTokens);
  assert(match.delta_tokens == 256U);
  assert(restored.gdp_precision == nc16::GdpStatePrecision::kFp32Exact);
  assert(restored.gdp_state.size() == nc16::kGdpStateFp32Bytes);
  assert(std::memcmp(restored.gdp_state.data(), gdp_raw, nc16::kGdpStateFp32Bytes) == 0);

  // Verify low-16-bit FP32 mantissas survived bit-for-bit (0 truncation!).
  const float* restored_f32 = reinterpret_cast<const float*>(restored.gdp_state.data());
  for (size_t i = 0; i < 1024; ++i) {
    uint32_t b0 = 0, b1 = 0;
    std::memcpy(&b0, &gdp_fp32[i], 4);
    std::memcpy(&b1, &restored_f32[i], 4);
    assert(b0 == b1);
    assert((b1 & 0xFFFFU) != 0U);  // Proves low 16 bits were NOT zeroed by BF16!
  }

  // Verify non-empty DSA page table handles + hot tail + indexer tail (memcmp == 0).
  assert(restored.dsa_handles.size() == dsa_handles.size());
  assert(std::memcmp(restored.dsa_handles.data(), dsa_handles.data(),
                     dsa_handles.size() * sizeof(nc16::DsaPageHandle)) == 0);
  assert(restored.dsa_hot_tail_kv == hot_tail);
  assert(restored.indexer_tail == idx_tail);

  // Verify full O_DIRECT DSA KV page rehydration (all 480 pages = 15.0 MiB, memcmp == 0!).
  std::vector<uint8_t> rehydrated_kv;
  assert(radix.RehydrateDsaKvPages(restored.dsa_handles, &rehydrated_kv) == 0);
  assert(rehydrated_kv.size() == gt_kv_pages.size());
  assert(std::memcmp(rehydrated_kv.data(), gt_kv_pages.data(), gt_kv_pages.size()) == 0);

  // Negative control: mutating 1 token in chunk 0 MUST cause a prefix miss!
  std::vector<int32_t> mutated = prompt_4096;
  mutated[42] ^= 1;
  nc16::ExactRadixMatch miss_m = radix.MatchPrefix(mutated.data(), 4096);
  assert(!miss_m.found && miss_m.delta_tokens == 4096U);

  // Verify strict <= 128 MiB LRU cap when inserting 5 full 30.19 MiB FP32 checkpoints!
  for (uint32_t k = 1; k <= 4; ++k) {
    std::vector<int32_t> p = prompt_4096;
    p[0] += static_cast<int32_t>(k * 997);
    assert(radix.SaveCheckpoint(
               p.data(), 256, gdp_raw, nc16::kGdpStateFp32Bytes,
               nc16::GdpStatePrecision::kFp32Exact, dsa_handles.data(), 16,
               nullptr, 0, nullptr, 0, nullptr) == 0);
    assert(radix.ResidentBytes() <= 128ULL * 1024 * 1024);
  }
  assert(radix.CachedCheckpoints() == 4U);  // 4 * 30.19 = 120.75 MiB <= 128 MiB!

  radix.CloseKvBacking();
  ::unlink(kv_path.c_str());

  std::printf("  PASS: 30.19 MiB FP32 GDP memcmp==0 (restore=%.2f ms), "
              "480 DSA KV pages (15.0 MiB O_DIRECT) memcmp==0, "
              "4-slot LRU cap=%.2f MiB <= 128 MiB\n",
              restored.restore_sec * 1e3,
              static_cast<double>(radix.ResidentBytes()) / 1048576.0);
}

void TestDualHorizonPinningAndTruthfulBudget() {
  std::printf("[C++ TEST 2] Dual-Horizon (dual-ema+rls) pinning & truthful "
              "<= 16.00 GiB budget (#882 F01)\n");

  // Verify truthful <= 16.00 GiB budget for live v3, v4, and v5!
  nc16::TruthfulBudgetConfig b_v3;
  b_v3.dense_ram_gib = 5.881;
  b_v3.mean_expert_mib = 3.107;
  auto r_v3 = nc16::ComputeTruthfulBudget(b_v3);
  assert(r_v3.within_cap == 1 && r_v3.total_gib <= 16.00);

  nc16::TruthfulBudgetConfig b_v5;
  b_v5.dense_ram_gib = 5.190;
  b_v5.staging_ring_mib = 106.5;
  b_v5.mean_expert_mib = 2.807;
  auto r_v5 = nc16::ComputeTruthfulBudget(b_v5);
  assert(r_v5.within_cap == 1 && r_v5.total_gib <= 16.00);
  assert(r_v5.max_resident_slots >= 3500U && r_v5.max_resident_slots <= 3720U);

  // Verify DualHorizonExpertPinner builds strict byte-capped mask and
  // confidence-gated lookahead cold candidates.
  nc16::DualHorizonExpertPinner pinner;
  std::vector<uint32_t> slabs(28 * 512, 3107U * 1024U);
  pinner.SetSlabSizes(slabs);

  std::vector<int32_t> ids;
  std::vector<float> weights;
  GenerateZipfRoutingAllLayers(28, 512, 10, 512, 77, &ids, &weights);
  pinner.ObserveBatch(ids.data(), 512, 10);

  std::vector<uint8_t> mask;
  uint64_t pinned_bytes = 0;
  const uint64_t budget_bytes = static_cast<uint64_t>(9.25 * 1024.0 * 1024.0 * 1024.0);
  const uint32_t n_pinned =
      pinner.BuildResidentMask(budget_bytes, 3072, &mask, &pinned_bytes);
  assert(n_pinned > 0 && n_pinned <= 3072U);
  assert(pinned_bytes <= budget_bytes);

  // Check lookahead cold candidates are strictly non-resident.
  auto la = pinner.SelectLookaheadColdExperts(1, 256, mask.data() + 512, 16);
  assert(!la.empty() && la.size() <= 16U);
  for (uint32_t e : la) {
    assert(mask[512 + e] == 0U);
  }

  std::printf("  PASS: truthful budget v3=%u slots (%.3f GiB), v5=%u slots "
              "(%.3f GiB <= 16.00 GiB), lookahead_cands=%zu\n",
              r_v3.max_resident_slots, r_v3.total_gib, r_v5.max_resident_slots,
              r_v5.total_gib, la.size());
}

void TestCrossLayerLookaheadBitExactParity() {
  std::printf("[C++ TEST 3] Zero-Bubble Cross-Layer Lookahead 0-ULP bit-exact "
              "parity (memcmp == 0) across B=64, 256, 4096, 16384 with live "
              "O_DIRECT backing file\n");

  constexpr uint32_t kL = 4;
  constexpr uint32_t kE = 512;
  constexpr uint32_t kK = 10;
  constexpr uint32_t kSlab = 4096U * 2U;  // 8 KiB synthetic slabs

  const std::string backing =
      "/tmp/nc16_warm_prefill_parity_" + std::to_string(::getpid()) + ".bin";
  {
    int fd = ::open(backing.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
    assert(fd >= 0);
    const size_t total_sz = static_cast<size_t>(kL) * kE * kSlab;
    assert(::ftruncate(fd, static_cast<off_t>(total_sz)) == 0);
    ::close(fd);
  }

  std::vector<nc16_expert_desc_t> descs(kL * kE);
  std::vector<uint32_t> slabs(kL * kE, kSlab);
  for (uint32_t l = 0; l < kL; ++l) {
    for (uint32_t e = 0; e < kE; ++e) {
      auto& d = descs[l * kE + e];
      d.moe_idx = static_cast<uint16_t>(l);
      d.expert_idx = static_cast<uint16_t>(e);
      d.slab_bytes = kSlab;
      uint32_t perm = (e * 197U + l * 31U + 17U) % kE;
      d.file_offset = static_cast<uint64_t>(l * kE + perm) * kSlab;
    }
  }

  nc16::WarmPrefillConfig cfg;
  cfg.n_moe_layers = kL;
  cfg.n_experts = kE;
  cfg.queue_depth = 16;
  cfg.staging_slots = 36;
  cfg.max_lookahead_per_layer = 16;
  cfg.lookahead_conf_thresh = 0.25;  // Force active lookahead hits AND misses!
  cfg.use_o_direct = true;
  cfg.verify_slab_magic = false;

  nc16::WarmPrefillEngine engine;
  assert(engine.InitWithDescriptors(descs, backing, cfg) == 0);
  assert(engine.StagingRing().TotalBytes() <= nc16::kPrefillMaxStagingRingBytes);

  // Train pinner on a history batch so L+1 lookahead fires actively!
  nc16::DualHorizonConfig pcfg;
  pcfg.n_layers = kL;
  pcfg.n_experts = kE;
  nc16::DualHorizonExpertPinner pinner(pcfg);
  pinner.SetSlabSizes(slabs);
  std::vector<int32_t> hist_ids;
  std::vector<float> hist_w;
  GenerateZipfRoutingAllLayers(kL, 256, kK, kE, 99, &hist_ids, &hist_w);
  pinner.ObserveBatch(hist_ids.data(), 256, kK);

  std::vector<uint8_t> res_mask;
  pinner.BuildResidentMask(0, kL * 110, &res_mask, nullptr);

  const std::vector<std::pair<uint32_t, uint32_t>> cases = {
      {64, 128}, {256, 128}, {4096, 64}, {16384, 32},
  };
  for (const auto& [B, D] : cases) {
    std::vector<int32_t> ids;
    std::vector<float> weights;
    GenerateZipfRoutingAllLayers(kL, B, kK, kE, 1000 + B, &ids, &weights);

    std::vector<float> x_in(static_cast<size_t>(kL) * B * D);
    std::mt19937 rng(2000 + B);
    std::uniform_real_distribution<float> xdist(-1.5f, 1.5f);
    for (auto& v : x_in) v = xdist(rng);

    uint64_t bit_mm = 999;
    double max_abs = 999.0;
    nc16::WarmPrefillStats stats{};
    assert(engine.VerifyMultiLayerParity(
               ids.data(), weights.data(), kL, B, kK, res_mask.data(), &pinner,
               x_in.data(), D, &bit_mm, &max_abs, &stats) == 0);
    assert(bit_mm == 0ULL);
    assert(max_abs == 0.0);
    assert(stats.io_errors == 0ULL);
    assert(stats.resident_first_ok == 1U);
    assert(stats.ascending_offset_ok == 1U);
    assert(stats.lookahead_submitted > 0ULL);
    assert(stats.lookahead_hits > 0ULL);

    std::printf("  PASS B=%5u D=%3u: bit_mismatches=0 max_abs=0.0 "
                "la_sub=%llu la_hits=%llu la_miss=%llu (resident_first=1)\n",
                B, D, static_cast<unsigned long long>(stats.lookahead_submitted),
                static_cast<unsigned long long>(stats.lookahead_hits),
                static_cast<unsigned long long>(stats.lookahead_misses));
  }

  engine.Close();
  ::unlink(backing.c_str());
}

void BenchLiveNc16ZeroBubbleVsBaseline(const std::string& nc16_path) {
  if (::access(nc16_path.c_str(), R_OK) != 0) {
    std::printf("[C++ BENCH] skipping live NVMe microbench (%s not found)\n",
                nc16_path.c_str());
    return;
  }
  std::printf("[C++ BENCH] Live SN5000S O_DIRECT QD=16: #883 per-layer drain "
              "vs WarmPrefillEngine Zero-Bubble on %s\n",
              nc16_path.c_str());

  // Build synthetic Zipf 28L routing for B=64 and B=256 to isolate pure
  // io_uring zero-bubble speedup in C++!
  std::vector<int32_t> ids64, ids256;
  std::vector<float> w64, w256;
  GenerateZipfRoutingAllLayers(28, 64, 10, 512, 31415, &ids64, &w64);
  GenerateZipfRoutingAllLayers(28, 256, 10, 512, 27182, &ids256, &w256);

  // Resident mask: top 110 experts per layer (3,080 total)
  std::vector<uint8_t> rmask(28 * 512, 0U);
  for (uint32_t l = 0; l < 28; ++l) {
    for (uint32_t e = 0; e < 110; ++e) rmask[l * 512 + e] = 1U;
  }

  nc16::PrefillStreamConfig bcfg;
  bcfg.queue_depth = 16;
  bcfg.staging_slots = 32;
  bcfg.use_o_direct = true;
  bcfg.verify_slab_magic = true;
  nc16::NpuPrefillStream base_stream;
  assert(base_stream.OpenNc16(nc16_path, bcfg) == 0);

  nc16::WarmPrefillConfig wcfg;
  wcfg.queue_depth = 16;
  wcfg.staging_slots = 36;
  wcfg.use_o_direct = true;
  wcfg.verify_slab_magic = true;
  nc16::WarmPrefillEngine warm_eng;
  assert(warm_eng.OpenNc16(nc16_path, wcfg) == 0);
  assert(warm_eng.StagingRing().TotalBytes() <= nc16::kPrefillMaxStagingRingBytes);

  for (const auto& [B, ids_ptr] :
       std::vector<std::pair<uint32_t, const int32_t*>>{{64, ids64.data()},
                                                        {256, ids256.data()}}) {
    nc16::PrefillRunStats bs{};
    assert(base_stream.StreamColdPrompt(ids_ptr, 28, B, 10, rmask.data(), &bs) == 0);
    assert(bs.io_errors == 0 && bs.slab_magic_verified == bs.cold_experts);

    nc16::WarmPrefillStats ws{};
    assert(warm_eng.StreamPromptZeroBubble(ids_ptr, 28, B, 10, rmask.data(), &ws) == 0);
    assert(ws.io_errors == 0 && ws.slab_magic_verified == ws.cold_experts);
    assert(ws.cold_bytes_read == bs.cold_bytes_read);

    std::printf("  B=%3u (%.3f GiB cold): #883=%.3fs (%.2f GB/s) vs "
                "ZeroBubble=%.3fs (%.2f GB/s, drains=0, submit_wait=%llu, "
                "defer_taskrun=%d)\n",
                B, static_cast<double>(ws.cold_bytes_read) / (1024.0 * 1024.0 * 1024.0),
                bs.wall_sec, bs.cold_gbps, ws.wall_sec, ws.cold_gbps,
                static_cast<unsigned long long>(ws.submit_and_wait_calls),
                warm_eng.DeferTaskrunEnabled() ? 1 : 0);
  }
}

}  // namespace

int main(int argc, char** argv) {
  std::string nc16_path = kDefaultNc16Path;
  bool skip_nvme = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--skip-nvme") == 0) {
      skip_nvme = true;
    } else if (std::strcmp(argv[i], "--nc16") == 0 && i + 1 < argc) {
      nc16_path = argv[++i];
    }
  }

  TestRadixFp32GdpAndDsaKvBitExact();
  TestDualHorizonPinningAndTruthfulBudget();
  TestCrossLayerLookaheadBitExactParity();
  if (!skip_nvme) {
    BenchLiveNc16ZeroBubbleVsBaseline(nc16_path);
  }

  const double peak_rss = PeakRssGib();
  assert(peak_rss <= 4.0);
  std::printf("[ALL C++ WARM PREFILL TESTS PASSED] peak_rss=%.3f GiB (<= 4.00 GiB)\n",
              peak_rss);
  return 0;
}
