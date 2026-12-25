// Copyright 2026 NemoChonk-16G Contributors
// C++ unit, bit-exact scatter/gather parity, zero decode-cache eviction,
// staging ring <= 128 MiB cap, and real SN5000S O_DIRECT io_uring benchmark
// suite for `runtime/npu_prefill_stream.{h,cc}`.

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
#include <set>
#include <string>
#include <vector>

#include "nc16_format.h"
#include "npu_prefill_stream.h"
#include "rls_cache.h"

namespace {

constexpr const char* kDefaultNc16Path =
    "/home/q/Development/Projects/nemochonk-16g/models/"
    "nemochonk-nano-95b-mxfp4.nc16";

double PeakRssGib() {
  struct rusage ru {};
  getrusage(RUSAGE_SELF, &ru);
  return static_cast<double>(ru.ru_maxrss) / (1024.0 * 1024.0);
}

// Deterministic expert transform matching SyntheticExpertKernel semantics
// with FP contraction disabled for 0-ULP bit-exact parity.
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
__attribute__((optimize("fp-contract=off")))
#endif
void TestExpertFn(uint32_t layer_id, uint32_t expert_id,
                  const uint8_t* /*slab_ptr*/, uint32_t /*slab_bytes*/,
                  bool /*is_resident*/, const float* x_bucket,
                  uint32_t bucket_len, uint32_t dim, float* y_bucket) {
  const uint32_t seed =
      (layer_id + 1U) * 1103515245U ^ (expert_id + 1U) * 12345U;
  const float a = 0.375f + static_cast<float>(seed & 0xFFU) * (1.0f / 512.0f);
  const float b =
      -0.25f + static_cast<float>((seed >> 8) & 0xFFU) * (1.0f / 1024.0f);
  const uint32_t sh = (expert_id * 11U + layer_id * 5U) % dim;
  for (uint32_t i = 0; i < bucket_len; ++i) {
    const float* x = x_bucket + static_cast<size_t>(i) * dim;
    float* y = y_bucket + static_cast<size_t>(i) * dim;
    for (uint32_t d = 0; d < dim; ++d) {
      const float z = a * x[d] + b * x[(d + sh) % dim];
      const float c = z > 0.0f ? (z < 4.0f ? z : 4.0f) : 0.0f;
      y[d] = (c * c) + 0.125f * x[d];
    }
  }
}

void GenerateZipfRouting(uint32_t B, uint32_t K, uint32_t E, uint32_t seed,
                         std::vector<int32_t>* out_ids,
                         std::vector<float>* out_weights) {
  std::mt19937 rng(seed);
  // Zipf-like weights over 512 experts (realistic MoE skew).
  std::vector<double> probs(E);
  for (uint32_t e = 0; e < E; ++e) {
    probs[e] = 1.0 / std::pow(static_cast<double>(e + 2), 0.75);
  }
  std::discrete_distribution<uint32_t> dist(probs.begin(), probs.end());
  std::uniform_real_distribution<float> wdist(0.05f, 1.0f);

  out_ids->resize(static_cast<size_t>(B) * K);
  out_weights->resize(static_cast<size_t>(B) * K);
  std::vector<uint8_t> seen(E, 0U);
  for (uint32_t t = 0; t < B; ++t) {
    uint32_t got = 0;
    float wsum = 0.0f;
    while (got < K) {
      uint32_t e = dist(rng);
      if (!seen[e]) {
        seen[e] = 1U;
        (*out_ids)[static_cast<size_t>(t) * K + got] = static_cast<int32_t>(e);
        float w = wdist(rng);
        (*out_weights)[static_cast<size_t>(t) * K + got] = w;
        wsum += w;
        got++;
      }
    }
    for (uint32_t k = 0; k < K; ++k) {
      (*out_weights)[static_cast<size_t>(t) * K + k] /= wsum;
      seen[static_cast<size_t>((*out_ids)[static_cast<size_t>(t) * K + k])] = 0U;
    }
  }
}

void TestUnionSkippingOffsetOrderAndResidentFirst() {
  std::printf("[C++ TEST 1] Exact union skipping, ascending offset order, "
              "resident-first overlap\n");

  constexpr uint32_t kL = 2;
  constexpr uint32_t kE = 512;
  constexpr uint32_t kB = 64;
  constexpr uint32_t kK = 10;
  constexpr uint32_t kDim = 64;
  constexpr uint32_t kSlab = 4096U * 8U;  // 32 KiB synthetic slab

  // Deliberately scramble file_offsets inversely to expert_id so ascending
  // file_offset order differs completely from ascending expert_id order!
  std::vector<nc16_expert_desc_t> descs(kL * kE);
  for (uint32_t l = 0; l < kL; ++l) {
    for (uint32_t e = 0; e < kE; ++e) {
      nc16_expert_desc_t d{};
      d.moe_idx = static_cast<uint16_t>(l);
      d.expert_idx = static_cast<uint16_t>(e);
      d.slab_bytes = kSlab;
      // Pseudo-scrambled unique 4K-aligned offsets
      uint32_t perm = (e * 197U + 73U) % kE;
      d.file_offset =
          static_cast<uint64_t>(l * kE + perm) * static_cast<uint64_t>(kSlab);
      descs[l * kE + e] = d;
    }
  }

  nc16::PrefillStreamConfig cfg;
  cfg.n_moe_layers = kL;
  cfg.n_experts = kE;
  cfg.queue_depth = 16;
  cfg.staging_slots = 32;
  nc16::NpuPrefillStream stream;
  assert(stream.InitWithDescriptors(descs, "", cfg) == 0);
  assert(stream.StagingRing().TotalBytes() <= nc16::kPrefillMaxStagingRingBytes);

  std::vector<int32_t> topk_ids;
  std::vector<float> topk_weights;
  GenerateZipfRouting(kB, kK, kE, 42, &topk_ids, &topk_weights);

  // Mark top 110 experts as resident in decode pool.
  std::vector<uint8_t> res_mask(kE, 0U);
  for (uint32_t e = 0; e < 110; ++e) res_mask[e] = 1U;

  nc16::LayerPrefillPlan plan;
  assert(stream.BuildLayerPlan(0, topk_ids.data(), topk_weights.data(), kB, kK,
                               res_mask.data(), &plan) == 0);

  // Ground-truth exact union via std::set
  std::set<int32_t> gt_union(topk_ids.begin(), topk_ids.end());
  assert(plan.active_union_size == gt_union.size());
  assert(plan.resident_count + plan.cold_count == plan.active_union_size);
  assert(plan.skipped_count == kE - plan.active_union_size);
  assert(plan.skipped_count > 0);
  assert(plan.bucket_tokens.size() == static_cast<size_t>(kB) * kK);

  // Verify cold_experts are strictly ascending in file_offset
  for (size_t i = 1; i < plan.cold_experts.size(); ++i) {
    assert(plan.cold_experts[i].file_offset >
           plan.cold_experts[i - 1].file_offset);
  }
  // Verify every skipped expert is truly absent from topk_ids
  std::vector<uint8_t> active_seen(kE, 0U);
  for (const auto& e : plan.resident_experts) active_seen[e.expert_id] = 1U;
  for (const auto& e : plan.cold_experts) active_seen[e.expert_id] = 1U;
  for (uint32_t e = 0; e < kE; ++e) {
    assert((active_seen[e] != 0) == (gt_union.count(static_cast<int32_t>(e)) > 0));
  }

  // Verify resident-first execution order via callback trace
  std::vector<float> x_in(kB * kDim);
  std::mt19937 rng(7);
  std::uniform_real_distribution<float> xdist(-1.5f, 1.5f);
  for (auto& v : x_in) v = xdist(rng);
  std::vector<float> y_out(kB * kDim, 0.0f);

  bool saw_cold = false;
  uint32_t res_exec = 0, cold_exec = 0;
  nc16::PrefillRunStats stats{};
  auto traced_fn = [&](uint32_t lid, uint32_t eid, const uint8_t* ptr,
                       uint32_t sb, bool is_res, const float* xb, uint32_t bl,
                       uint32_t d, float* yb) {
    if (is_res) {
      assert(!saw_cold && "resident expert executed AFTER a cold expert!");
      res_exec++;
    } else {
      saw_cold = true;
      cold_exec++;
    }
    TestExpertFn(lid, eid, ptr, sb, is_res, xb, bl, d, yb);
  };
  assert(stream.ExecuteLayer(plan, x_in.data(), kDim, nullptr, traced_fn,
                             y_out.data(), &stats) == 0);
  assert(res_exec == plan.resident_count);
  assert(cold_exec == plan.cold_count);
  assert(stats.resident_first_ok == 1);
  assert(stats.ascending_offset_ok == 1);

  std::printf("  PASS: |U|=%u (res=%u, cold=%u, skipped=%u), ascending_off=1, "
              "resident_first=1\n",
              plan.active_union_size, plan.resident_count, plan.cold_count,
              plan.skipped_count);
}

void TestBitExactScatterGatherAcrossBatches() {
  std::printf("[C++ TEST 2] Bit-exact (0-ULP memcmp==0) scatter/gather parity "
              "across B=64, 256, 4096, 16384\n");

  constexpr uint32_t kE = 512;
  constexpr uint32_t kK = 10;
  // Use dim=64 across all batches including B=16384 (B=16384*10*64*4 = 40 MiB),
  // plus dim=768 (exact NemoChonk expert latent dim) on B=64, 256, 4096!
  const std::vector<std::pair<uint32_t, uint32_t>> cases = {
      {64, 768}, {256, 768}, {4096, 768}, {16384, 64}, {16384, 768},
  };

  std::vector<nc16_expert_desc_t> descs(kE);
  for (uint32_t e = 0; e < kE; ++e) {
    descs[e].moe_idx = 0;
    descs[e].expert_idx = static_cast<uint16_t>(e);
    descs[e].slab_bytes = 32768U;
    descs[e].file_offset = static_cast<uint64_t>((e * 251U + 19U) % kE) * 32768ULL;
  }

  nc16::PrefillStreamConfig cfg;
  cfg.n_moe_layers = 1;
  cfg.n_experts = kE;
  nc16::NpuPrefillStream stream;
  assert(stream.InitWithDescriptors(descs, "", cfg) == 0);

  // Scramble resident mask (every 3rd expert resident) to maximize reordering vs naive loop.
  std::vector<uint8_t> res_mask(kE, 0U);
  for (uint32_t e = 0; e < kE; ++e) res_mask[e] = (e % 3U == 0U) ? 1U : 0U;

  for (const auto& [B, D] : cases) {
    std::vector<int32_t> topk_ids;
    std::vector<float> topk_weights;
    GenerateZipfRouting(B, kK, kE, 1000 + B + D, &topk_ids, &topk_weights);

    std::vector<float> x_in(static_cast<size_t>(B) * D);
    std::mt19937 rng(2000 + B);
    std::uniform_real_distribution<float> xdist(-2.0f, 2.0f);
    for (auto& v : x_in) v = xdist(rng);

    nc16::LayerPrefillPlan plan;
    assert(stream.BuildLayerPlan(0, topk_ids.data(), topk_weights.data(), B, kK,
                                 res_mask.data(), &plan) == 0);

    std::vector<float> y_stream(static_cast<size_t>(B) * D, 0.0f);
    std::vector<float> y_naive(static_cast<size_t>(B) * D, 0.0f);
    nc16::PrefillRunStats stats{};
    assert(stream.ExecuteLayer(plan, x_in.data(), D, nullptr, TestExpertFn,
                               y_stream.data(), &stats) == 0);
    nc16::NpuPrefillStream::NaiveTokenMajorReference(
        0, topk_ids.data(), topk_weights.data(), B, kK, x_in.data(), D,
        TestExpertFn, y_naive.data());

    const int cmp = std::memcmp(y_stream.data(), y_naive.data(),
                                y_stream.size() * sizeof(float));
    assert(cmp == 0 && "BIT-EXACT MISMATCH vs naive token-major reference!");
    std::printf("  PASS: B=%5u D=%3u | |U|=%3u/%u | bit_mismatches=0 | "
                "memcmp=0 | wall=%.3fs\n",
                B, D, plan.active_union_size, kE, stats.wall_sec);
  }
}

void TestStagingRingCapAndZeroDecodeCacheEvictions() {
  std::printf("[C++ TEST 3] <= 128 MiB staging ring cap & ZERO UnifiedExpertCache "
              "evictions across 28 layers\n");

  constexpr uint32_t kL = 28;
  constexpr uint32_t kE = 512;
  constexpr uint32_t kTot = kL * kE;
  constexpr uint32_t kSlab = 3407872U;  // 3.25 MiB (covers live max 3.234 MiB)

  // 1. Verify 2-slot minimal ring (~6.5 MiB) AND oversized request clamping (<= 128 MiB).
  {
    nc16::PrefillStagingRing ring2;
    assert(ring2.Allocate(2, kSlab));
    assert(ring2.NumSlots() == 2);
    assert(ring2.TotalBytes() == 2ULL * kSlab);
    assert(ring2.TotalBytes() <= nc16::kPrefillMaxStagingRingBytes);

    nc16::PrefillStagingRing ring_clamped;
    // Requesting 500 slots & 512 MiB cap MUST clamp strictly to <= 128 MiB!
    assert(ring_clamped.Allocate(500, kSlab, 512ULL * 1024ULL * 1024ULL));
    assert(ring_clamped.TotalBytes() <= nc16::kPrefillMaxStagingRingBytes);
    assert(ring_clamped.NumSlots() ==
           static_cast<uint32_t>(nc16::kPrefillMaxStagingRingBytes / kSlab));
    std::printf("  PASS: 2-slot ring=%.2f MiB, clamped-max ring=%u slots=%.2f MiB (<= 128.00 MiB)\n",
                ring2.TotalBytes() / 1048576.0, ring_clamped.NumSlots(),
                ring_clamped.TotalBytes() / 1048576.0);
  }

  // 2. Populate a live UnifiedExpertCache (9.21 GiB = ~3,000 resident experts),
  //    then build plans for B=64, 256, 4096, 16384 across all 28 layers using
  //    the const UnifiedExpertCache* overload and prove ZERO evictions!
  nc16::UnifiedCacheConfig ccfg;
  ccfg.policy = nc16::EvictionPolicy::kUS3Fifo;
  ccfg.capacity_bytes = static_cast<uint64_t>(9.21 * 1024.0 * 1024.0 * 1024.0);
  ccfg.n_layers = kL;
  ccfg.n_experts = kE;
  ccfg.n_items = kTot;

  std::vector<double> sizes(kTot, 3.107 * 1024.0 * 1024.0);
  std::vector<int32_t> iexp(kTot), ilay(kTot);
  for (uint32_t l = 0; l < kL; ++l) {
    for (uint32_t e = 0; e < kE; ++e) {
      iexp[l * kE + e] = static_cast<int32_t>(l * kE + e);
      ilay[l * kE + e] = static_cast<int32_t>(l);
    }
  }
  nc16::UnifiedExpertCache cache(ccfg, sizes, iexp, ilay);

  // Warm the decode pool with ~108 hot experts per layer (~3,024 total <= 9.21 GiB).
  std::vector<int32_t> warmed_ids;
  for (uint32_t l = 0; l < kL; ++l) {
    for (uint32_t e = 0; e < 105; ++e) {
      int32_t item = static_cast<int32_t>(l * kE + e);
      cache.Access(item);
      warmed_ids.push_back(item);
    }
  }
  const uint64_t evict_before = cache.Stats().evictions;
  const uint64_t bytes_before = cache.ResidentBytes();
  const uint32_t items_before = cache.Stats().resident_items;
  assert(items_before == 28U * 105U);

  std::vector<nc16_expert_desc_t> descs(kTot);
  for (uint32_t l = 0; l < kL; ++l) {
    for (uint32_t e = 0; e < kE; ++e) {
      auto& d = descs[l * kE + e];
      d.moe_idx = static_cast<uint16_t>(l);
      d.expert_idx = static_cast<uint16_t>(e);
      d.slab_bytes = kSlab;
      d.file_offset = static_cast<uint64_t>(l * kE + e) * kSlab;
    }
  }
  nc16::PrefillStreamConfig scfg;
  scfg.n_moe_layers = kL;
  scfg.n_experts = kE;
  nc16::NpuPrefillStream stream;
  assert(stream.InitWithDescriptors(descs, "", scfg) == 0);

  for (uint32_t B : {64U, 256U, 4096U, 16384U}) {
    std::vector<int32_t> ids;
    std::vector<float> w;
    GenerateZipfRouting(B, 10, kE, 500 + B, &ids, &w);
    for (uint32_t l = 0; l < kL; ++l) {
      nc16::LayerPrefillPlan plan;
      assert(stream.BuildLayerPlan(l, ids.data(), w.data(), B, 10, &cache,
                                   &plan) == 0);
      assert(plan.resident_count <= 105U);
    }
  }

  assert(cache.Stats().evictions == evict_before);
  assert(cache.ResidentBytes() == bytes_before);
  assert(cache.Stats().resident_items == items_before);
  for (int32_t item : warmed_ids) {
    assert(cache.IsResident(item));
  }
  std::printf("  PASS: UnifiedExpertCache resident_items=%u (%.2f GiB), "
              "evictions_delta=0 across B=64..16384 x 28L!\n",
              items_before, bytes_before / (1024.0 * 1024.0 * 1024.0));
}

void TestRealNc16ODirectIoUringAndParity(const std::string& nc16_path) {
  std::printf("[C++ TEST 4] Real SN5000S O_DIRECT io_uring (QD=16) on %s\n",
              nc16_path.c_str());
  if (::access(nc16_path.c_str(), R_OK) != 0) {
    std::printf("  SKIP: %s not readable\n", nc16_path.c_str());
    return;
  }

  nc16::PrefillStreamConfig cfg;
  cfg.queue_depth = 16;
  cfg.staging_slots = 32;  // 2x QD=16 double-buffered (strictly <= 128 MiB)
  cfg.use_o_direct = true;
  cfg.register_fixed_buffers = true;
  cfg.verify_slab_magic = true;

  nc16::NpuPrefillStream stream;
  int rc = stream.OpenNc16(nc16_path, cfg);
  assert(rc == 0 && "OpenNc16 failed");
  assert(stream.StagingRing().TotalBytes() <= nc16::kPrefillMaxStagingRingBytes);
  std::printf("  opened .nc16: layers=%u experts=%u max_slab=%.3f MiB "
              "staging=%u slots (%.2f MiB <= 128 MiB) fixed_bufs=%d\n",
              stream.Config().n_moe_layers, stream.Config().n_experts,
              stream.MaxSlabBytes() / 1048576.0, stream.StagingRing().NumSlots(),
              stream.StagingRing().TotalBytes() / 1048576.0,
              stream.FixedBuffersRegistered() ? 1 : 0);

  // Run full ExecuteLayer WITH real O_DIRECT io_uring streaming + slab magic
  // verification + bit-exact scatter/gather parity check on Layer 0 (B=256, D=768)!
  {
    constexpr uint32_t kB = 256;
    constexpr uint32_t kK = 10;
    constexpr uint32_t kD = 768;
    std::vector<int32_t> ids;
    std::vector<float> w;
    GenerateZipfRouting(kB, kK, 512, 999, &ids, &w);
    std::vector<uint8_t> res_mask(512, 0U);
    for (uint32_t e = 0; e < 108; ++e) res_mask[e] = 1U;  // ~21.1% resident
    std::vector<float> x_in(kB * kD, 0.0f);
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);
    for (auto& v : x_in) v = xdist(rng);

    nc16::LayerPrefillPlan plan;
    assert(stream.BuildLayerPlan(0, ids.data(), w.data(), kB, kK,
                                 res_mask.data(), &plan) == 0);
    std::vector<float> y_stream(kB * kD, 0.0f);
    std::vector<float> y_naive(kB * kD, 0.0f);
    nc16::PrefillRunStats stats{};
    bool saw_cold = false;
    auto cb = [&](uint32_t lid, uint32_t eid, const uint8_t* ptr, uint32_t sb,
                  bool is_res, const float* xb, uint32_t bl, uint32_t d,
                  float* yb) {
      if (is_res) {
        assert(!saw_cold);
      } else {
        saw_cold = true;
        assert(ptr != nullptr);
        assert(sb > 0);
        // Verify real NC16_SLAB_MAGIC directly inside the callback!
        nc16_expert_slab_hdr_t sh{};
        std::memcpy(&sh, ptr, sizeof(sh));
        assert(sh.magic == NC16_SLAB_MAGIC);
        assert(sh.moe_idx == lid && sh.expert_idx == eid);
      }
      TestExpertFn(lid, eid, ptr, sb, is_res, xb, bl, d, yb);
    };
    assert(stream.ExecuteLayer(plan, x_in.data(), kD, nullptr, cb,
                               y_stream.data(), &stats) == 0);
    nc16::NpuPrefillStream::NaiveTokenMajorReference(
        0, ids.data(), w.data(), kB, kK, x_in.data(), kD, TestExpertFn,
        y_naive.data());
    assert(std::memcmp(y_stream.data(), y_naive.data(),
                       y_stream.size() * sizeof(float)) == 0);
    assert(stats.io_errors == 0);
    assert(stats.slab_magic_verified == plan.cold_count);
    assert(stats.wait_cqe_calls > 0);
    assert(stats.resident_first_ok == 1);
    assert(stats.ascending_offset_ok == 1);
    std::printf("  PASS live O_DIRECT ExecuteLayer(L0, B=256): cold=%u (%.1f MiB) "
                "magic_ok=%llu wait_cqe=%llu wall=%.3fs (%.2f GB/s) memcmp=0\n",
                plan.cold_count, stats.cold_bytes_read / 1048576.0,
                static_cast<unsigned long long>(stats.slab_magic_verified),
                static_cast<unsigned long long>(stats.wait_cqe_calls),
                stats.wall_sec, stats.cold_gbps);
  }

  // Also test minimal 2-slot double-buffer (~6.5 MiB) on real O_DIRECT .nc16!
  {
    nc16::PrefillStreamConfig cfg2 = cfg;
    cfg2.staging_slots = 2;
    nc16::NpuPrefillStream stream2;
    assert(stream2.OpenNc16(nc16_path, cfg2) == 0);
    assert(stream2.StagingRing().NumSlots() == 2);
    assert(stream2.StagingRing().TotalBytes() < 8ULL * 1024ULL * 1024ULL);
    std::vector<int32_t> ids;
    std::vector<float> w;
    GenerateZipfRouting(64, 10, 512, 314, &ids, &w);
    nc16::LayerPrefillPlan plan;
    assert(stream2.BuildLayerPlan(1, ids.data(), w.data(), 64, 10,
                                  static_cast<const uint8_t*>(nullptr),
                                  &plan) == 0);
    nc16::PrefillRunStats st{};
    assert(stream2.StreamColdLayer(plan, &st) == 0);
    assert(st.io_errors == 0 && st.slab_magic_verified == plan.cold_count);
    std::printf("  PASS minimal 2-slot ring (%.2f MiB): L1 cold=%u (%.1f MiB) "
                "in %.3fs (%.2f GB/s), magic_ok=%llu\n",
                stream2.StagingRing().TotalBytes() / 1048576.0, plan.cold_count,
                st.cold_bytes_read / 1048576.0, st.wall_sec, st.cold_gbps,
                static_cast<unsigned long long>(st.slab_magic_verified));
  }
}

}  // namespace

int main(int argc, char** argv) {
  const std::string nc16_path = (argc > 1) ? argv[1] : kDefaultNc16Path;
  TestUnionSkippingOffsetOrderAndResidentFirst();
  TestBitExactScatterGatherAcrossBatches();
  TestStagingRingCapAndZeroDecodeCacheEvictions();
  TestRealNc16ODirectIoUringAndParity(nc16_path);

  const double rss = PeakRssGib();
  std::printf("[ALL C++ TESTS PASSED] peak_rss=%.3f GiB (cap <= 4.00 GiB)\n",
              rss);
  assert(rss <= 4.0);
  return 0;
}
