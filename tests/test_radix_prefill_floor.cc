// Copyright 2026 NemoChonk-16G Contributors
// Comprehensive C++20 verification suite for:
//   Part 1: Re-engineered RadixPrefixCache & ExactRadixStateCache
//     - Fine-grained 64/128/256-tok multi-branch compressed radix tree + edge splits
//     - Lossless AVX-512 exponent-aligned FP32/BF16 GDP compression (0-ULP memcmp==0)
//     - Transparent O_DIRECT io_uring SSD spill under strict <= 32-64 MiB hot RAM cap
//     - Cost-aware utility eviction vs naive LRU + explicit pinning
//     - Zero-copy instant fork + 8-layer DSA KV page refcounting & COW (0 leaks)
//   Part 2: Coalesced Extent Zero-Bubble, Hybrid H-OPT + CoAct + Dual-EMA Lookahead,
//           and 3-Stage Bounded-Ring NVMe -> MT AVX-512 v5 Repack -> NPU Pipeline.

#include <fcntl.h>
#include <sys/resource.h>
#include <unistd.h>

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "nc16_format.h"
#include "npu_repack_mt.h"
#include "radix_prefix.h"
#include "warm_prefill_engine.h"

namespace {

using Clock = std::chrono::steady_clock;

constexpr const char* kV5Nc16Path =
    "/home/q/Development/Projects/nemochonk-16g/models/"
    "nemochonk-nano-95b-mxfp4-v5.nc16";
constexpr const char* kRealHPath =
    "/home/q/Development/Scratch/mxfp4-entropy-probe/H_28L_prefill.npy";

double PeakRssGib() {
  struct rusage ru {};
  getrusage(RUSAGE_SELF, &ru);
  return static_cast<double>(ru.ru_maxrss) / (1024.0 * 1024.0);
}

std::vector<uint8_t> MakeRealisticFp32Gdp(uint32_t seed, float zero_frac) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> dist(0.0f, 0.08f);
  std::vector<float> vals(nc16::kGdpStateElements, 0.0f);
  const uint32_t keep_mod =
      static_cast<uint32_t>(std::round((1.0f - zero_frac) * 256.0f));
  for (size_t i = 0; i < vals.size(); ++i) {
    if ((i & 255U) < keep_mod) {
      vals[i] = dist(rng);
    }
  }
  std::vector<uint8_t> out(vals.size() * sizeof(float));
  std::memcpy(out.data(), vals.data(), out.size());
  return out;
}

void Test1_LosslessGdpCodecAllDistributions() {
  std::printf("[TEST 1] Lossless AVX-512 FP32/BF16 GDP compression (0-ULP memcmp==0)\n");
  constexpr size_t kElems = nc16::kGdpStateElements;
  constexpr uint64_t kFp32Bytes = nc16::kGdpStateFp32Bytes;
  constexpr uint64_t kBf16Bytes = nc16::kGdpStateBf16Bytes;

  auto run_one = [](const char* label, const uint8_t* raw, uint64_t len,
                    nc16::RadixCompressionMode mode, uint32_t prec,
                    double min_expected_ratio) {
    std::vector<uint8_t> blob;
    uint8_t codec_used = 0;
    double comp_ms = 0.0, decomp_ms = 0.0;
    assert(nc16::CompressGdpStateExact(raw, len, mode, prec, 8, &blob,
                                       &codec_used, &comp_ms) == 0);
    assert(blob.size() <= len);  // Zero-expansion guarantee!
    std::vector<uint8_t> restored(len, 0xA5U);
    uint64_t got_len = 0;
    assert(nc16::DecompressGdpStateExact(blob.data(), blob.size(), codec_used, 8,
                                         restored.data(), restored.size(),
                                         &got_len, &decomp_ms) == 0);
    assert(got_len == len);
    assert(std::memcmp(restored.data(), raw, len) == 0);
    const double ratio =
        static_cast<double>(len) / std::max<size_t>(blob.size(), 1);
    assert(ratio >= min_expected_ratio);
    std::printf("  PASS %-24s | %5.2f -> %5.2f MiB (%.3fx, codec=%u) | "
                "comp=%5.2f ms decomp=%4.2f ms | memcmp=0\n",
                label, len / 1048576.0, blob.size() / 1048576.0, ratio,
                codec_used, comp_ms, decomp_ms);
  };

  // A. Full-23-bit Gaussian FP32
  auto g0 = MakeRealisticFp32Gdp(101, 0.0f);
  run_one("gauss_fp32_full23b", g0.data(), kFp32Bytes,
          nc16::RadixCompressionMode::kFp32PlaneZstdLz4, 1, 1.15);

  // B. 25%-sparse FP32 GDP
  auto g25 = MakeRealisticFp32Gdp(202, 0.25f);
  run_one("gdp_fp32_25pct_zero", g25.data(), kFp32Bytes,
          nc16::RadixCompressionMode::kFp32PlaneZstdLz4, 1, 1.45);

  // C. Real H_28L_prefill.npy BF16-widened FP32 AND native BF16
  if (FILE* f = std::fopen(kRealHPath, "rb")) {
    std::fseek(f, 128, SEEK_SET);
    std::vector<uint16_t> bf(kElems, 0U);
    size_t got = std::fread(bf.data(), sizeof(uint16_t), kElems, f);
    std::fclose(f);
    assert(got == kElems);
    std::vector<uint32_t> f32_bits(kElems);
    for (size_t i = 0; i < kElems; ++i) {
      f32_bits[i] = static_cast<uint32_t>(bf[i]) << 16;
    }
    run_one("real_H28L_bf16_as_f32",
            reinterpret_cast<const uint8_t*>(f32_bits.data()), kFp32Bytes,
            nc16::RadixCompressionMode::kFp32PlaneZstdLz4, 1, 2.50);
    run_one("real_H28L_bf16_native",
            reinterpret_cast<const uint8_t*>(bf.data()), kBf16Bytes,
            nc16::RadixCompressionMode::kBf16PlaneZstdLz4, 2, 1.40);
  }

  // D. Cryptographic-like random noise (proves 0% expansion + raw fallback!)
  std::mt19937_64 rng(0xDEADBEEFULL);
  std::vector<uint8_t> noise(kFp32Bytes);
  for (size_t i = 0; i < noise.size(); i += 8) {
    uint64_t r = rng();
    std::memcpy(noise.data() + i, &r, 8);
  }
  run_one("incompressible_noise", noise.data(), kFp32Bytes,
          nc16::RadixCompressionMode::kFp32PlaneZstdLz4, 1, 1.00);
}

void Test2_BlockGranularityEdgeSplitAndTieredSsdSpill() {
  std::printf("[TEST 2] 64-tok multi-branch edge splits + O_DIRECT SSD spill "
              "(<= 64 MiB & <= 32 MiB hot RAM caps)\n");

  const std::string spill_path =
      "/tmp/nc16_radix_spill_test_" + std::to_string(::getpid()) + ".bin";

  nc16::RadixPrefixConfig cfg;
  cfg.chunk_tokens = 64;  // Fine 64-tok block granularity!
  cfg.max_ram_bytes = 64ULL * 1024 * 1024;  // Strict 64 MiB hot RAM cap!
  cfg.compression_mode = nc16::RadixCompressionMode::kFp32PlaneZstdLz4;
  cfg.eviction_policy = nc16::RadixEvictionPolicy::kCostAwareUtility;
  cfg.spill_path = spill_path;
  cfg.max_spill_bytes = 512ULL * 1024 * 1024;
  cfg.spill_use_o_direct = true;
  cfg.promote_on_spill_restore = false;

  nc16::RadixPrefixCache cache(cfg);
  assert(cache.HasSpillBacking());

  // Base 3,840-token system+repo prefix (60 blocks of 64 tok)
  std::vector<int32_t> sys_prefix(3840);
  for (uint32_t i = 0; i < 3840; ++i) {
    sys_prefix[i] = static_cast<int32_t>(1000 + i * 3);
  }

  auto make_handles = [](uint32_t n_pages, uint64_t base_off) {
    std::vector<nc16::DsaPageHandle> hs;
    hs.reserve(n_pages * 8U);
    for (uint32_t l = 0; l < 8U; ++l) {
      for (uint32_t p = 0; p < n_pages; ++p) {
        hs.push_back({l, p, base_off + (l * 256ULL + p) * 32768ULL, 64, 1});
      }
    }
    return hs;
  };

  // Insert 3,840-tok checkpoint FIRST (creates 1 single compressed 60-block edge!)
  auto gdp_sys = MakeRealisticFp32Gdp(1, 0.25f);
  auto hs_sys = make_handles(60, 0x100000ULL);
  std::vector<uint8_t> hot_sys(4096, 0x5AU);
  std::vector<uint8_t> idx_sys(8192, 0x3CU);
  uint64_t id_sys = 0;
  assert(cache.InsertCheckpointEx(
             sys_prefix.data(), 3840, gdp_sys.data(), gdp_sys.size(), 1,
             hs_sys.data(), static_cast<uint32_t>(hs_sys.size()),
             hot_sys.data(), hot_sys.size(), idx_sys.data(), idx_sys.size(),
             /*prefill_ms_saved=*/4200.0, &id_sys) == 0);
  assert(cache.Stats().total_nodes == 2U);  // Root + ONE compressed 60-block node!

  // Now insert intermediate checkpoint at 1,024 tokens -> MUST trigger edge split!
  auto gdp_mid = MakeRealisticFp32Gdp(2, 0.25f);
  auto hs_mid = make_handles(16, 0x100000ULL);  // Shares first 16 pages/layer!
  uint64_t id_mid = 0;
  assert(cache.InsertCheckpointEx(
             sys_prefix.data(), 1024, gdp_mid.data(), gdp_mid.size(), 1,
             hs_mid.data(), static_cast<uint32_t>(hs_mid.size()), nullptr, 0,
             nullptr, 0, /*prefill_ms_saved=*/1200.0, &id_mid) == 0);
  assert(cache.Stats().edge_splits == 1ULL);
  // Shared first 16 pages/layer must have refcount == 2!
  assert(cache.GetKvPageRefCount(0, hs_sys[0].ssd_offset) == 2U);
  assert(cache.GetKvPageRefCount(0, hs_sys[59].ssd_offset) == 1U);

  // Touch sys_prefix 4 times so its cost-aware utility dominates short branches!
  for (int r = 0; r < 4; ++r) {
    auto m = cache.MatchLongestPrefix(sys_prefix.data(), 3840);
    assert(m.found && m.node_id == id_sys && !m.on_ssd_spill);
  }

  // Now insert 8 branching turns (diverging at 64/128/256-tok boundaries after 3840)
  // Total uncompressed GDP = 10 * 30.19 = 301.9 MiB >> 64 MiB hot RAM cap!
  std::vector<std::vector<int32_t>> branches;
  std::vector<std::vector<uint8_t>> branch_gdps;
  std::vector<uint64_t> branch_ids;
  for (uint32_t b = 0; b < 8; ++b) {
    std::vector<int32_t> toks = sys_prefix;
    const uint32_t extra = (b % 3 == 0) ? 64U : ((b % 3 == 1) ? 128U : 256U);
    for (uint32_t j = 0; j < extra; ++j) {
      toks.push_back(static_cast<int32_t>(900000 + b * 1000 + j));
    }
    auto g = MakeRealisticFp32Gdp(100 + b, 0.25f);
    auto h = make_handles(4, 0x1000000ULL + b * 0x400000ULL);
    uint64_t bid = 0;
    assert(cache.InsertCheckpointEx(
               toks.data(), static_cast<uint32_t>(toks.size()), g.data(),
               g.size(), 1, h.data(), static_cast<uint32_t>(h.size()),
               hot_sys.data(), hot_sys.size(), idx_sys.data(), idx_sys.size(),
               /*prefill_ms_saved=*/static_cast<double>(extra), &bid) == 0);
    assert(cache.ResidentBytes() <= cfg.max_ram_bytes);
    branches.push_back(std::move(toks));
    branch_gdps.push_back(std::move(g));
    branch_ids.push_back(bid);
  }

  // Verify:
  // 1. Hot RAM stayed STRICTLY <= 64 MiB!
  assert(cache.Stats().peak_resident_bytes <= cfg.max_ram_bytes);
  // 2. High-utility 3,840-tok sys_prefix STAYED HOT IN RAM (cost-aware eviction!)
  auto m_sys = cache.MatchLongestPrefix(sys_prefix.data(), 3840);
  assert(m_sys.found && m_sys.node_id == id_sys && !m_sys.on_ssd_spill);
  // 3. Cold branches spilled transparently to O_DIRECT SSD!
  assert(cache.Stats().spills_to_ssd >= 5ULL);
  assert(cache.SpilledCheckpoints() >= 5U);

  // 4. Restore EVERY SINGLE branch (both RAM-hot AND SSD-spilled) bit-exactly!
  std::vector<uint8_t> out_gdp(nc16::kGdpStateFp32Bytes);
  std::vector<nc16::DsaPageHandle> out_hs(512);
  std::vector<uint8_t> out_hot(4096);
  std::vector<uint8_t> out_idx(8192);
  double ssd_restore_ms_sum = 0.0;
  uint32_t ssd_restore_cnt = 0;
  for (uint32_t b = 0; b < 8; ++b) {
    auto m = cache.MatchLongestPrefix(
        branches[b].data(), static_cast<uint32_t>(branches[b].size()));
    assert(m.found && m.node_id == branch_ids[b]);
    assert(m.matched_tokens == branches[b].size());
    double rsec = 0.0;
    bool from_ssd = false;
    uint64_t got_gb = 0, got_hb = 0, got_ib = 0;
    uint32_t got_dn = 0, got_prec = 0;
    assert(cache.RestoreCheckpointEx(
               m.node_id, out_gdp.data(), out_gdp.size(), out_hs.data(),
               static_cast<uint32_t>(out_hs.size()), out_hot.data(),
               out_hot.size(), out_idx.data(), out_idx.size(), &got_prec,
               &got_gb, &got_dn, &got_hb, &got_ib, &rsec, &from_ssd) == 0);
    assert(got_gb == nc16::kGdpStateFp32Bytes && got_prec == 1U);
    assert(std::memcmp(out_gdp.data(), branch_gdps[b].data(), got_gb) == 0);
    assert(got_hb == hot_sys.size() &&
           std::memcmp(out_hot.data(), hot_sys.data(), got_hb) == 0);
    assert(got_ib == idx_sys.size() &&
           std::memcmp(out_idx.data(), idx_sys.data(), got_ib) == 0);
    if (from_ssd) {
      ssd_restore_ms_sum += rsec * 1e3;
      ssd_restore_cnt++;
    }
  }
  assert(ssd_restore_cnt >= 5U);
  assert(cache.Stats().crc_errors == 0ULL);

  // 5. Verify strict <= 32 MiB hot RAM cap as well!
  assert(cache.EvictToBudget(32ULL * 1024 * 1024) >= 1U);
  assert(cache.ResidentBytes() <= 32ULL * 1024 * 1024);

  const auto st = cache.Stats();
  std::printf("  PASS: 10 branches (301.9 MiB raw) under 64 MiB cap (peak=%.2f MiB, "
              "32 MiB evict=%.2f MiB) | sys_prefix hot=1 | spills=%llu | "
              "ssd_restore_avg=%.2f ms (N=%u) | splits=%llu | crc_err=0 | memcmp=0\n",
              st.peak_resident_bytes / 1048576.0,
              cache.ResidentBytes() / 1048576.0,
              static_cast<unsigned long long>(st.spills_to_ssd),
              ssd_restore_ms_sum / std::max(1U, ssd_restore_cnt),
              ssd_restore_cnt, static_cast<unsigned long long>(st.edge_splits));

  cache.CloseSpillBacking();
  ::unlink(spill_path.c_str());
}

void Test3_CostAwareVsLruAndZeroCopyForkCowKv() {
  std::printf("[TEST 3] Cost-aware eviction vs LRU + zero-copy fork + 8L DSA "
              "KV COW refcounting (0 leaks)\n");

  // Part A: Cost-aware vs Naive LRU head-to-head on identical workload
  auto run_policy = [](nc16::RadixEvictionPolicy pol) -> bool {
    nc16::RadixPrefixConfig cfg;
    cfg.chunk_tokens = 128;
    cfg.max_ram_bytes = 64ULL * 1024 * 1024;  // Fits 2x 30.19 MiB raw
    cfg.compression_mode = nc16::RadixCompressionMode::kNone;
    cfg.eviction_policy = pol;
    nc16::RadixPrefixCache c(cfg);

    std::vector<uint8_t> gdp(nc16::kGdpStateFp32Bytes, 0x42U);
    std::vector<int32_t> sys(3840);
    std::iota(sys.begin(), sys.end(), 100);
    uint64_t sys_id = 0;
    assert(c.InsertCheckpointEx(sys.data(), 3840, gdp.data(), gdp.size(), 1,
                                nullptr, 0, nullptr, 0, nullptr, 0, 4200.0,
                                &sys_id) == 0);
    // Reuse sys 5x (simulating shared system/tool prompt across turns)
    for (int i = 0; i < 5; ++i) {
      auto m = c.MatchLongestPrefix(sys.data(), 3840);
      assert(m.found && m.node_id == sys_id);
    }
    // Now burst 6 short one-off 128-tok leaf turns!
    for (int k = 0; k < 6; ++k) {
      std::vector<int32_t> leaf(128, 50000 + k * 200);
      assert(c.InsertCheckpointEx(leaf.data(), 128, gdp.data(), gdp.size(), 1,
                                  nullptr, 0, nullptr, 0, nullptr, 0, 128.0,
                                  nullptr) == 0);
    }
    auto m = c.MatchLongestPrefix(sys.data(), 3840);
    return m.found && m.node_id == sys_id;
  };

  const bool lru_kept_sys = run_policy(nc16::RadixEvictionPolicy::kLru);
  const bool cost_kept_sys = run_policy(nc16::RadixEvictionPolicy::kCostAwareUtility);
  assert(!lru_kept_sys);   // Naive LRU thrash-evicts shared 3840-tok sys prompt!
  assert(cost_kept_sys);   // Cost-aware utility keeps it pinned in hot RAM!

  // Part B: Zero-copy fork + 8-layer DSA KV COW + zero-leak refcounting
  const std::string kv_path =
      "/tmp/nc16_radix_cow_kv_" + std::to_string(::getpid()) + ".bin";
  nc16::ExactRadixConfig rcfg;
  rcfg.chunk_tokens = 64;
  rcfg.max_ram_bytes = 64ULL * 1024 * 1024;
  rcfg.compression_mode = nc16::RadixCompressionMode::kFp32PlaneZstdLz4;
  rcfg.dsa_n_layers = 8;
  rcfg.dsa_bytes_per_tok_per_layer = 512;
  rcfg.dsa_tokens_per_page = 64;  // 32 KiB
  nc16::ExactRadixStateCache radix(rcfg);
  assert(radix.OpenKvBacking(kv_path, true, true) == 0);

  const uint32_t pb = radix.DsaPageBytes();
  std::vector<nc16::DsaPageHandle> hs;
  std::vector<std::vector<uint8_t>> orig_pages;
  for (uint32_t l = 0; l < 8U; ++l) {
    for (uint32_t p = 0; p < 4U; ++p) {
      std::vector<uint8_t> page(pb, static_cast<uint8_t>(0x10 + l * 8 + p));
      nc16::DsaPageHandle h{};
      assert(radix.WriteDsaKvPage(l, p, 64, page.data(), pb, &h) == 0);
      hs.push_back(h);
      orig_pages.push_back(std::move(page));
    }
  }

  std::vector<int32_t> toks(256);
  std::iota(toks.begin(), toks.end(), 700);
  auto gdp = MakeRealisticFp32Gdp(777, 0.25f);
  uint64_t nid = 0;
  assert(radix.SaveCheckpoint(toks.data(), 256, gdp.data(), gdp.size(),
                              nc16::GdpStatePrecision::kFp32Exact, hs.data(),
                              static_cast<uint32_t>(hs.size()), nullptr, 0,
                              nullptr, 0, &nid, 400.0) == 0);
  assert(radix.LiveKvPageCount() == 32ULL);
  assert(radix.GetKvPageRefCount(0, hs[0].ssd_offset) == 1U);

  // Instant zero-copy fork of 4 branches!
  auto tf0 = Clock::now();
  nc16::RadixBranchFork forks[4];
  for (int i = 0; i < 4; ++i) {
    assert(radix.ForkBranch(nid, &forks[i]) == 0);
    assert(!forks[i].from_ssd_spill);
  }
  const double fork_us =
      std::chrono::duration<double, std::micro>(Clock::now() - tf0).count() / 4.0;
  // Verify ZERO memcpy: all 4 forks share the exact same underlying pointer!
  for (int i = 1; i < 4; ++i) {
    assert(forks[i].gdp_blob.get() == forks[0].gdp_blob.get());
  }
  assert(radix.GetKvPageRefCount(0, hs[0].ssd_offset) == 5U);

  // Branch 0 diverges on page 0 -> MUST perform COW, leaving parent untouched!
  const uint64_t old_off = forks[0].dsa_handles[0].ssd_offset;
  std::vector<uint8_t> mutated_page(pb, 0xEEU);
  int cow_rc = radix.CowWriteDsaKvPage(&forks[0].dsa_handles[0], 64,
                                       mutated_page.data(), pb);
  assert(cow_rc == 1);  // COW performed!
  assert(forks[0].dsa_handles[0].ssd_offset != old_off);
  assert(radix.GetKvPageRefCount(0, old_off) == 4U);
  assert(radix.GetKvPageRefCount(0, forks[0].dsa_handles[0].ssd_offset) == 1U);
  assert(radix.LiveKvPageCount() == 33ULL);

  // Verify parent's original O_DIRECT page is 100% untouched AND branch 0 has new bytes!
  std::vector<uint8_t> rehyd_parent, rehyd_child;
  assert(radix.RehydrateDsaKvPages({hs[0]}, &rehyd_parent) == 0);
  assert(radix.RehydrateDsaKvPages({forks[0].dsa_handles[0]}, &rehyd_child) == 0);
  assert(std::memcmp(rehyd_parent.data(), orig_pages[0].data(), pb) == 0);
  assert(std::memcmp(rehyd_child.data(), mutated_page.data(), pb) == 0);

  // Second write to branch 0's exclusive COW page -> in-place (0 extra copy!)
  std::vector<uint8_t> mutated_page2(pb, 0xDDU);
  const uint64_t cow_off = forks[0].dsa_handles[0].ssd_offset;
  assert(radix.CowWriteDsaKvPage(&forks[0].dsa_handles[0], 64,
                                 mutated_page2.data(), pb) == 0);
  assert(forks[0].dsa_handles[0].ssd_offset == cow_off);

  // Release all 4 forks & delete checkpoint -> ZERO KV leaks!
  for (int i = 0; i < 4; ++i) radix.ReleaseBranch(&forks[i]);
  assert(radix.GetKvPageRefCount(0, old_off) == 1U);
  assert(radix.GetKvPageRefCount(0, cow_off) == 0U);
  assert(radix.DeleteCheckpoint(nid) == 0);
  assert(radix.LiveKvPageCount() == 0ULL);

  radix.CloseKvBacking();
  ::unlink(kv_path.c_str());

  std::printf("  PASS: LRU_kept_sys=%d vs CostAware_kept_sys=%d | zero_copy_fork=%.2f us "
              "(0B GDP copied) | COW parent memcmp=0, child memcmp=0 | live_kv_after_cleanup=0 (0 leaks)\n",
              lru_kept_sys ? 1 : 0, cost_kept_sys ? 1 : 0, fork_us);
}

void Test4_HybridLookaheadBitExactParity() {
  std::printf("[TEST 4] HybridPrefillPredictor (H-OPT + CoAct + Dual-EMA + L+2) "
              "0-ULP multi-layer compute parity (memcmp==0)\n");

  constexpr uint32_t kL = 8;
  constexpr uint32_t kE = 512;
  constexpr uint32_t kK = 10;
  constexpr uint32_t kSlab = 8192U;

  const std::string backing =
      "/tmp/nc16_hybrid_parity_" + std::to_string(::getpid()) + ".bin";
  {
    int fd = ::open(backing.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
    assert(fd >= 0);
    assert(::ftruncate(fd, static_cast<off_t>(kL * kE * kSlab)) == 0);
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
      d.file_offset = static_cast<uint64_t>(l * kE + e) * kSlab;
    }
  }

  // Generate token-correlated & cross-layer-correlated routing so H-OPT + CoAct fire!
  auto gen_corr = [&](uint32_t B, uint32_t seed, std::vector<int32_t>* tids,
                      std::vector<int32_t>* ids, std::vector<float>* ws) {
    std::mt19937 rng(seed);
    tids->resize(B);
    ids->resize(static_cast<size_t>(kL) * B * kK);
    ws->resize(static_cast<size_t>(kL) * B * kK);
    for (uint32_t t = 0; t < B; ++t) {
      (*tids)[t] = static_cast<int32_t>(rng() % 64U);
    }
    std::uniform_real_distribution<float> wdist(0.1f, 1.0f);
    for (uint32_t l = 0; l < kL; ++l) {
      for (uint32_t t = 0; t < B; ++t) {
        const uint32_t tok = static_cast<uint32_t>((*tids)[t]);
        float wsum = 0.0f;
        for (uint32_t k = 0; k < kK; ++k) {
          uint32_t e = (k < 4U) ? (k * 10U + (tok % 10U))
                                : (120U + ((tok * 5U + l * 7U + k * 13U) % 200U));
          (*ids)[(l * B + t) * kK + k] = static_cast<int32_t>(e);
          float w = wdist(rng);
          (*ws)[(l * B + t) * kK + k] = w;
          wsum += w;
        }
        for (uint32_t k = 0; k < kK; ++k) {
          (*ws)[(l * B + t) * kK + k] /= wsum;
        }
      }
    }
  };

  nc16::HybridPredictorConfig hcfg;
  hcfg.n_layers = kL;
  hcfg.n_experts = kE;
  hcfg.lookahead_conf_thresh = 0.40;
  nc16::DualHorizonConfig ecfg;
  ecfg.n_layers = kL;
  ecfg.n_experts = kE;
  ecfg.lookahead_conf_thresh = 0.40;
  nc16::HybridPrefillPredictor hybrid(hcfg, ecfg);
  hybrid.SetSlabSizes(slabs);

  std::vector<int32_t> tr_tids, tr_ids;
  std::vector<float> tr_ws;
  gen_corr(512, 42, &tr_tids, &tr_ids, &tr_ws);
  hybrid.ObservePrompt(tr_tids.data(), tr_ids.data(), 512, kK);
  assert(hybrid.MemoryBytes() <= 5ULL * 1024 * 1024);

  std::vector<uint8_t> rmask;
  hybrid.Pinner().BuildResidentMask(0, kL * 100, &rmask, nullptr);

  nc16::WarmPrefillConfig wcfg;
  wcfg.n_moe_layers = kL;
  wcfg.n_experts = kE;
  wcfg.queue_depth = 16;
  wcfg.staging_slots = 36;
  wcfg.max_lookahead_per_layer = 16;
  wcfg.lookahead_conf_thresh = 0.40;
  wcfg.enable_l2_lookahead = true;
  wcfg.use_o_direct = true;
  wcfg.verify_slab_magic = false;

  nc16::WarmPrefillEngine engine;
  assert(engine.InitWithDescriptors(descs, backing, wcfg) == 0);

  auto synth_fn = [](uint32_t layer_id, uint32_t expert_id, const uint8_t*,
                     uint32_t, bool, const float* x_b, uint32_t blen,
                     uint32_t dim, float* y_b) {
    const float a = 0.25f + static_cast<float>((layer_id * 17U + expert_id) & 63U) / 256.0f;
    for (uint32_t i = 0; i < blen * dim; ++i) {
      float v = a * x_b[i];
      y_b[i] = (v > 0.0f) ? (v * v) : (0.125f * x_b[i]);
    }
  };

  for (uint32_t B : {16U, 64U, 256U}) {
    constexpr uint32_t D = 64;
    std::vector<int32_t> tids, ids;
    std::vector<float> ws;
    gen_corr(B, 1000 + B, &tids, &ids, &ws);
    std::vector<float> x_in(static_cast<size_t>(kL) * B * D);
    for (size_t i = 0; i < x_in.size(); ++i) {
      x_in[i] = static_cast<float>((static_cast<int>(i % 97) - 48)) * 0.03f;
    }

    std::vector<float> y_hyb(x_in.size(), 0.0f);
    std::vector<float> y_ref(x_in.size(), 0.0f);
    nc16::WarmPrefillStats st{};
    assert(engine.ExecutePromptCausalLookahead(
               ids.data(), ws.data(), kL, B, kK, rmask.data(), &hybrid.Pinner(),
               x_in.data(), D, synth_fn, y_hyb.data(), &st, &hybrid,
               tids.data()) == 0);

    for (uint32_t l = 0; l < kL; ++l) {
      nc16::NpuPrefillStream::NaiveTokenMajorReference(
          l, ids.data() + static_cast<size_t>(l) * B * kK,
          ws.data() + static_cast<size_t>(l) * B * kK, B, kK,
          x_in.data() + static_cast<size_t>(l) * B * D, D, synth_fn,
          y_ref.data() + static_cast<size_t>(l) * B * D);
    }
    assert(std::memcmp(y_hyb.data(), y_ref.data(), y_hyb.size() * sizeof(float)) == 0);
    assert(st.io_errors == 0 && st.lookahead_submitted > 0 && st.lookahead_hits > 0);
    std::printf("  PASS B=%3u: memcmp=0 | la_sub=%llu hits=%llu (%.1f%% prec) "
                "hopt=%llu coact=%llu l2=%llu\n",
                B, static_cast<unsigned long long>(st.lookahead_submitted),
                static_cast<unsigned long long>(st.lookahead_hits),
                100.0 * st.lookahead_hits /
                    std::max<uint64_t>(1, st.lookahead_hits + st.lookahead_misses),
                static_cast<unsigned long long>(st.hopt_lookahead_submitted),
                static_cast<unsigned long long>(st.coact_lookahead_submitted),
                static_cast<unsigned long long>(st.l2_lookahead_submitted));
  }

  engine.Close();
  ::unlink(backing.c_str());
}

void Test5_LiveV5RepackAnd3StagePipelineParity() {
  if (::access(kV5Nc16Path, R_OK) != 0) {
    std::printf("[TEST 5] SKIPPED (%s not present)\n", kV5Nc16Path);
    return;
  }
  std::printf("[TEST 5] Live NC16-v5 Fast-LUT BMI2 v5 repack & 3-stage bounded "
              "ring pipeline 0-byte parity\n");

  void* ctx = nc16_repack_open(kV5Nc16Path, 24, 1);
  assert(ctx != nullptr);
  assert(nc16_repack_archive_version(ctx) == 5U);

  // Reference single-slab MT decode on 4 real v5 slabs from layer 0
  constexpr uint32_t kCheck = 4;
  uint32_t eids[kCheck] = {0, 17, 128, 300};
  std::vector<std::vector<uint8_t>> ref_w1(kCheck, std::vector<uint8_t>(NC16_NPU_W1_EBS8_BYTES));
  std::vector<std::vector<uint8_t>> ref_w2(kCheck, std::vector<uint8_t>(NC16_NPU_W2_EBS16_BYTES));
  for (uint32_t i = 0; i < kCheck; ++i) {
    uint8_t* w1p = ref_w1[i].data();
    uint8_t* w2p = ref_w2[i].data();
    uint64_t io_ns = 0, rp_ns = 0, br = 0;
    assert(nc16_repack_read_slabs_odirect_mt(ctx, 0, 1, &eids[i], &w1p, &w2p,
                                             &io_ns, &rp_ns, &br) == 0);
  }

  // Run 3-stage bounded-ring pipeline on a synthetic layer-0 routing containing eids!
  std::vector<int32_t> topk_ids(16 * 10, 0);
  for (uint32_t t = 0; t < 16; ++t) {
    for (uint32_t k = 0; k < 10; ++k) {
      topk_ids[t * 10 + k] = static_cast<int32_t>(eids[(t + k) % kCheck]);
    }
  }
  std::vector<uint8_t> rmask(512, 0U);
  struct CbState {
    const uint32_t* eids;
    const std::vector<std::vector<uint8_t>>* ref_w1;
    const std::vector<std::vector<uint8_t>>* ref_w2;
    uint32_t matched = 0;
  } cbs{eids, &ref_w1, &ref_w2, 0};

  auto cb = [](uint32_t l, uint32_t eid, const uint8_t* w1, const uint8_t* w2,
               uint32_t /*btok*/, void* uctx) {
    auto* s = static_cast<CbState*>(uctx);
    assert(l == 0U);
    for (uint32_t i = 0; i < kCheck; ++i) {
      if (s->eids[i] == eid) {
        assert(std::memcmp(w1, (*s->ref_w1)[i].data(), NC16_NPU_W1_EBS8_BYTES) == 0);
        assert(std::memcmp(w2, (*s->ref_w2)[i].data(), NC16_NPU_W2_EBS16_BYTES) == 0);
        s->matched++;
      }
    }
  };

  nc16_repack_pipeline_stats_t pst{};
  assert(nc16_repack_pipeline_stream_prompt(
             ctx, topk_ids.data(), 1, 16, 10, rmask.data(), 16,
             8ULL * 1024 * 1024, 0, 128ULL * 1024 * 1024, 1, cb, &cbs,
             &pst) == 0);
  assert(cbs.matched == kCheck);
  assert(pst.io_errors == 0 && pst.slab_magic_verified == kCheck);
  assert(pst.staging_ring_bytes <= 128ULL * 1024 * 1024);
  assert(pst.decode_cache_evictions_delta == 0ULL);

  nc16_repack_close(ctx);
  std::printf("  PASS: 4 live NC16-v5 slabs verified 0-byte diff across 3-stage "
              "pipeline (ring=%.1f MiB <= 128 MiB, evict=0)\n",
              pst.staging_ring_bytes / 1048576.0);
}

}  // namespace

int main() {
  std::printf("=== C++20 RadixPrefixCache & Prefill Floor Comprehensive Suite ===\n");
  Test1_LosslessGdpCodecAllDistributions();
  Test2_BlockGranularityEdgeSplitAndTieredSsdSpill();
  Test3_CostAwareVsLruAndZeroCopyForkCowKv();
  Test4_HybridLookaheadBitExactParity();
  Test5_LiveV5RepackAnd3StagePipelineParity();
  const double rss = PeakRssGib();
  assert(rss <= 4.0);
  std::printf("[ALL RADIX & PREFILL FLOOR C++ TESTS PASSED] peak_rss=%.3f GiB (<= 4.00 GiB)\n",
              rss);
  return 0;
}
