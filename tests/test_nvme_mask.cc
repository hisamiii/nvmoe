// Copyright 2026 NemoChonk-16G Contributors
// Unit + mock/offline io_uring tests for #1166 100% masked NVMe:
//   1. End-to-end SetEvictionGuidance (cold-tail protection, zero-parity off)
//   2. Belady-MIN / hazard-aware eviction (kBeladyHazard) + pin-safe mask
//   3. Zero-copy O_DIRECT alignment/overflow guards (no partial submits)
//   4. Batched SQE submission + non-blocking batch CQE harvest
//   5. Demand-first priority queue backfill + zero-I/O epoch cancellation
//   6. Strict <= 16.00 GiB RAM budget accounting
// Strictly CPU-only: no GPU/NPU device is opened.

#include <fcntl.h>
#include <sys/resource.h>
#include <unistd.h>

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "ram_budget.h"
#include "rls_cache.h"
#include "uring_provider.h"

namespace {

using nc16::CacheAccessResult;
using nc16::UnifiedCacheConfig;
using nc16::UnifiedExpertCache;

constexpr uint32_t kLayers = 2;
constexpr uint32_t kExperts = 4;
constexpr uint32_t kItems = kLayers * kExperts;
constexpr double kSlotBytes = 1024.0 * 1024.0;  // 1 MiB uniform slot

UnifiedCacheConfig MakeConfig(double guidance_weight) {
  UnifiedCacheConfig cfg = UnifiedCacheConfig::V5DualEmaRls(
      static_cast<uint64_t>(2.0 * kSlotBytes), /*guard_reqs=*/0);
  cfg.n_layers = kLayers;
  cfg.n_experts = kExperts;
  cfg.n_items = kItems;
  cfg.use_3band_lagrange = false;
  cfg.eviction_guidance_weight = guidance_weight;
  return cfg;
}

void BuildItems(std::vector<double>& sizes, std::vector<int32_t>& item_exp,
                std::vector<int32_t>& item_layer) {
  sizes.assign(kItems, kSlotBytes);
  item_exp.resize(kItems);
  item_layer.resize(kItems);
  for (uint32_t l = 0; l < kLayers; ++l) {
    for (uint32_t e = 0; e < kExperts; ++e) {
      const uint32_t i = l * kExperts + e;
      item_exp[i] = static_cast<int32_t>(i);
      item_layer[i] = static_cast<int32_t>(l);
    }
  }
}

struct TraceResult {
  int misses = 0;
  int hits = 0;
  std::vector<uint8_t> pattern;
};

TraceResult RunGuidanceTrace(const UnifiedCacheConfig& cfg,
                             bool set_guidance, bool clear_after_first) {
  std::vector<double> sizes;
  std::vector<int32_t> item_exp, item_layer;
  BuildItems(sizes, item_exp, item_layer);
  UnifiedExpertCache cache(cfg, sizes, item_exp, item_layer);
  std::vector<float> pred(kItems, 0.0f);
  for (uint32_t i = 0; i < kItems; ++i) {
    pred[i] = 0.1f * static_cast<float>(i + 1);
  }
  std::vector<float> guidance(kItems, 0.0f);
  guidance[0] = 1.0f;  // protect layer0/expert0 (item 0)
  if (set_guidance) cache.SetEvictionGuidance(guidance.data());
  TraceResult res;
  auto access = [&](int32_t tok, int32_t item) {
    cache.BeginToken(tok, pred.data());
    CacheAccessResult r = cache.Access(item);
    res.pattern.push_back(r.hit ? 0 : 1);
    if (r.hit) res.hits++;
    else res.misses++;
    assert(cache.ResidentBytes() <= cache.CapacityBytes());
  };
  access(0, 0);
  access(0, 4);
  if (clear_after_first) cache.SetEvictionGuidance(nullptr);
  access(1, 1);
  access(2, 0);
  return res;
}

void TestEvictionGuidanceEndToEnd() {
  UnifiedCacheConfig base_cfg = MakeConfig(1.0);
  TraceResult base = RunGuidanceTrace(base_cfg, false, false);
  TraceResult guided = RunGuidanceTrace(base_cfg, true, false);
  TraceResult cleared = RunGuidanceTrace(base_cfg, true, true);
  assert(base.misses == 4 && base.hits == 0);
  assert(guided.misses == 3 && guided.hits == 1);
  assert(guided.misses < base.misses);
  // Clearing guidance restores exact baseline miss pattern.
  assert(cleared.pattern == base.pattern);
  assert(cleared.misses == base.misses);

  // Weight 0 is exact parity even with guidance set.
  UnifiedCacheConfig w0 = MakeConfig(0.0);
  TraceResult zero = RunGuidanceTrace(w0, true, false);
  assert(zero.pattern == base.pattern);

  // Metadata accounting includes the copied guidance buffer.
  std::vector<double> sizes;
  std::vector<int32_t> item_exp, item_layer;
  BuildItems(sizes, item_exp, item_layer);
  UnifiedExpertCache c(base_cfg, sizes, item_exp, item_layer);
  const uint64_t meta0 = c.MetadataBytes();
  c.SetEvictionGuidance(std::vector<float>(kItems, 0.5f).data());
  const uint64_t meta1 = c.MetadataBytes();
  assert(meta1 >= meta0 + kItems * sizeof(float));
  assert(c.Stats().guidance_updates == 1);
  std::printf("[PASS] SetEvictionGuidance: miss reduction %d -> %d, zero-parity off/weight=0, metadata +%llu B\n",
              base.misses, guided.misses,
              static_cast<unsigned long long>(meta1 - meta0));
}

void TestBeladyHazardAndPinProtection() {
  // kBeladyHazard with guidance protects imminent item like Belady-MIN.
  UnifiedCacheConfig cfg = UnifiedCacheConfig::V5BeladyHazard(
      static_cast<uint64_t>(2.0 * kSlotBytes));
  cfg.n_layers = kLayers;
  cfg.n_experts = kExperts;
  cfg.n_items = kItems;
  std::vector<double> sizes;
  std::vector<int32_t> item_exp, item_layer;
  BuildItems(sizes, item_exp, item_layer);
  UnifiedExpertCache cache(cfg, sizes, item_exp, item_layer);
  std::vector<float> pred(kItems, 0.0f);
  // Item 0 has high RLS hazard -> short next-use distance -> kept.
  pred[0] = 0.9f;
  std::vector<float> guidance(kItems, 0.0f);
  guidance[0] = 1.0f;
  cache.SetEvictionGuidance(guidance.data());
  cache.BeginToken(0, pred.data());
  assert(!cache.Access(0).hit);
  assert(!cache.Access(4).hit);
  cache.BeginToken(1, pred.data());
  assert(!cache.Access(1).hit);  // evicts item 4 (lower hazard/guidance)
  cache.BeginToken(2, pred.data());
  CacheAccessResult r = cache.Access(0);
  assert(r.hit);  // protected by Belady hazard + guidance
  assert(cache.ResidentBytes() <= cache.CapacityBytes());

  // Protect mask: pinned/in-flight items must never be evicted.
  UnifiedCacheConfig pcfg = MakeConfig(1.0);
  UnifiedExpertCache pc(pcfg, sizes, item_exp, item_layer);
  std::vector<uint8_t> protect(kItems, 0);
  pc.SetEvictionProtectMaskPtr(protect.data());
  pc.BeginToken(0, pred.data());
  assert(!pc.Access(0).hit);
  assert(!pc.Access(4).hit);
  protect[0] = 1;
  protect[4] = 1;
  const uint64_t resident_before = pc.ResidentBytes();
  pc.BeginToken(1, pred.data());
  assert(!pc.Access(1).hit);  // no unprotected victim -> stream through
  assert(pc.IsResident(0) && pc.IsResident(4));
  assert(pc.ResidentBytes() == resident_before);
  assert(pc.Stats().protected_skips == 1);
  protect[0] = 0;
  protect[4] = 0;
  pc.BeginToken(2, pred.data());
  assert(!pc.Access(1).hit);  // now evicts and admits
  assert(pc.IsResident(1));
  assert(pc.ResidentBytes() <= pc.CapacityBytes());
  std::printf("[PASS] kBeladyHazard + guidance hit, protect mask pins/in-flight never evicted\n");
}

void TestAlignmentValidation() {
  std::vector<nc16::SlabReadRequest> bad;
  nc16::SlabReadRequest r;
  r.file_offset = 100;  // not 512-aligned
  r.length = 4096;
  void* p = nullptr;
  assert(posix_memalign(&p, 4096, 8192) == 0);
  r.dst = p;
  bad.push_back(r);
  assert(nc16::UringWeightProvider::ValidateSlabRequests(bad, true) == -EINVAL);
  r.file_offset = 0;
  r.length = 1000;  // not 512-aligned
  bad[0] = r;
  assert(nc16::UringWeightProvider::ValidateSlabRequests(bad, true) == -EINVAL);
  r.length = 4096;
  r.dst = static_cast<uint8_t*>(p) + 1;  // misaligned dst
  bad[0] = r;
  assert(nc16::UringWeightProvider::ValidateSlabRequests(bad, true) == -EINVAL);
  r.dst = p;
  r.file_offset = UINT64_MAX - 1024;  // overflow offset+length
  bad[0] = r;
  assert(nc16::UringWeightProvider::ValidateSlabRequests(bad, true) == -EINVAL);
  r.file_offset = 0;
  bad[0] = r;
  assert(nc16::UringWeightProvider::ValidateSlabRequests(bad, true) == 0);
  assert(nc16::UringWeightProvider::ValidateSlabRequests(bad, false) == 0);
  r.file_offset = 100;
  bad[0] = r;
  assert(nc16::UringWeightProvider::ValidateSlabRequests(bad, false) == 0);
  free(p);
  std::printf("[PASS] O_DIRECT alignment/overflow guards reject misaligned, accept 512B-aligned\n");
}

std::string CreatePatternFile(const std::string& path, uint64_t bytes) {
  int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
  assert(fd >= 0);
  std::vector<uint8_t> buf(1 << 20);
  uint64_t off = 0;
  uint64_t chunk = 0;
  while (off < bytes) {
    const uint64_t n = std::min<uint64_t>(buf.size(), bytes - off);
    for (uint64_t i = 0; i < n; ++i) {
      buf[i] = static_cast<uint8_t>((off + i + chunk) * 131u + 17u);
    }
    ssize_t w = ::write(fd, buf.data(), n);
    assert(w == static_cast<ssize_t>(n));
    off += n;
    chunk++;
  }
  ::fsync(fd);
  ::close(fd);
  return path;
}

void TestAsyncPipelineAndGuards(const std::string& scratch_dir) {
  std::filesystem::create_directories(scratch_dir);
  const std::string path = scratch_dir + "/_nc16_nvme_mask_test.bin";
  constexpr uint64_t kBytes = 4ULL * 1024 * 1024;
  CreatePatternFile(path, kBytes);

  nc16::UringProviderConfig cfg;
  cfg.queue_depth = 8;
  cfg.use_o_direct = true;
  cfg.ring_slots = 0;  // no ring pool allocation; caller supplies aligned dst
  cfg.register_fixed_buffers = false;
  nc16::UringWeightProvider prov;
  assert(prov.Open(path, cfg) == 0);

  void* buf = nullptr;
  assert(posix_memalign(&buf, 4096, 2ULL * 1024 * 1024) == 0);
  uint8_t* dst = static_cast<uint8_t*>(buf);

  // Misaligned batch must be rejected before any SQE is prepared.
  std::vector<nc16::SlabReadRequest> bad(1);
  bad[0].file_offset = 3;  // misaligned
  bad[0].length = 4096;
  bad[0].dst = dst;
  bad[0].user_tag = 1;
  const uint64_t rej0 = prov.Stats().misaligned_rejected;
  assert(prov.SubmitAsync(bad) == -EINVAL);
  assert(prov.InFlight() == 0);
  assert(prov.Stats().misaligned_rejected == rej0 + 1);
  assert(prov.SubmitAsyncNonBlocking(bad) == -EINVAL);
  assert(prov.InFlight() == 0);

  // Non-blocking batched submit: QD=8, 4 requests -> all submitted in 1 call.
  std::vector<nc16::SlabReadRequest> reqs(4);
  for (uint32_t i = 0; i < 4; ++i) {
    reqs[i].file_offset = static_cast<uint64_t>(i) * (512ULL * 1024ULL);
    reqs[i].length = 512ULL * 1024ULL;
    reqs[i].dst = dst + static_cast<size_t>(i) * (512ULL * 1024ULL);
    reqs[i].user_tag = 100 + i;
    reqs[i].is_prefetch = (i >= 2);
  }
  int sub = prov.SubmitAsyncNonBlocking(reqs);
  assert(sub == 4);
  std::vector<nc16::SlabReadCompletion> comps;
  // Wait for all via batched non-blocking reap + event wait.
  while (comps.size() < 4) {
    std::vector<nc16::SlabReadCompletion> batch;
    assert(prov.ReapReadyCompletions(&batch) == 0);
    for (const auto& c : batch) comps.push_back(c);
    if (comps.size() < 4) {
      std::vector<nc16::SlabReadCompletion> more;
      assert(prov.WaitCompletions(1, &more) == 0);
      for (const auto& c : more) comps.push_back(c);
    }
  }
  assert(prov.InFlight() == 0);
  for (uint32_t i = 0; i < 4; ++i) {
    // Verify exact bytes at chunk start/middle/end.
    const uint64_t base = static_cast<uint64_t>(i) * (512ULL * 1024ULL);
    for (uint64_t k : {0ULL, 12345ULL, 512ULL * 1024ULL - 1}) {
      const uint64_t pos = base + k;
      const uint8_t want =
          static_cast<uint8_t>((pos + pos / (1ULL << 20)) * 131u + 17u);
      assert(dst[static_cast<size_t>(i) * (512ULL * 1024ULL) + k] == want);
    }
  }
  assert(prov.Stats().prefetch_reads == 2);
  assert(prov.Stats().demand_reads == 2);
  assert(prov.Stats().io_errors == 0);

  // Priority queue: demand-first backfill + zero-I/O stale epoch cancel.
  nc16::UringPriorityQueue q(&prov, 4);
  q.SetDraftByteBudget(16ULL * 1024 * 1024);
  nc16::StagedIoRequest draft;
  draft.req.file_offset = 0;
  draft.req.length = 512ULL * 1024ULL;
  draft.req.dst = dst;
  draft.req.is_prefetch = true;
  draft.priority = nc16::IoPriority::kPrefetchDraft;
  draft.moe_layer = 1;
  draft.expert_id = 7;
  draft.score = 0.9f;
  draft.draft_epoch = 2;
  q.StagePrefetch(draft);
  assert(q.StagedCount() == 1);
  // Misaligned staged request rejected with 0 I/O.
  nc16::StagedIoRequest bad_stage = draft;
  bad_stage.req.file_offset = 7;
  q.StagePrefetch(bad_stage);
  assert(q.Stats().rejected_misaligned == 1);
  // Stale epoch cancel: zero syscalls, draft staged bytes released.
  uint32_t cancelled = q.CancelStaleEpoch(3, nullptr);
  assert(cancelled == 1 && q.StagedCount() == 0);
  assert(q.DraftStagedBytes() == 0);
  // Demand-first backfill: 1 demand + 3 staged prefetches -> 1 SubmitDemand
  // submits demand + backfills remaining QD=4 slots with the 3 prefetches.
  q.StagePrefetch(draft);
  nc16::StagedIoRequest draft2 = draft;
  draft2.moe_layer = 2;
  draft2.req.dst = dst + 512ULL * 1024ULL;
  q.StagePrefetch(draft2);
  nc16::SlabReadRequest demand;
  demand.file_offset = 2ULL * 512ULL * 1024ULL;
  demand.length = 512ULL * 1024ULL;
  demand.dst = dst + 1024ULL * 1024ULL;
  demand.user_tag = 900;
  std::vector<nc16::SlabReadCompletion> reaped;
  assert(q.SubmitDemand({demand}, &reaped) == 0);
  assert(q.Stats().demand_submitted == 1);
  assert(q.Stats().backfill_promotions == 2);
  assert(prov.InFlight() == 3);
  std::vector<nc16::SlabReadCompletion> drain;
  assert(prov.DrainCompletions(&drain) == 0);
  assert(prov.InFlight() == 0);
  assert(prov.Stats().batch_reap_calls >= 1);
  prov.Close();
  free(buf);
  ::unlink(path.c_str());
  std::printf("[PASS] batched SQE submit + non-blocking batch CQE harvest + QD=4 demand-first backfill + zero-I/O epoch cancel\n");
}

void TestRamBudget() {
  nc16::RamBudget b;
  assert(b.cap_bytes() == 16ULL * 1024 * 1024 * 1024);
  assert(b.Add("dense_buf", 4ULL * 1024 * 1024 * 1024));
  assert(b.Add("slab_pool", 10ULL * 1024 * 1024 * 1024));
  assert(b.TotalBytes() == 14ULL * 1024 * 1024 * 1024);
  assert(b.HeadroomBytes() == 2ULL * 1024 * 1024 * 1024);
  assert(!b.Add("dense_buf", 1));  // duplicate rejected
  assert(b.Add("rls", 1ULL * 1024 * 1024 * 1024));
  // Pushing over the cap fails atomically.
  const uint64_t before = b.TotalBytes();
  assert(!b.Add("too_big", 2ULL * 1024 * 1024 * 1024));
  assert(b.TotalBytes() == before);
  assert(!b.Set("slab_pool", 12ULL * 1024 * 1024 * 1024));
  assert(b.TotalBytes() == before);
  assert(b.Set("slab_pool", 9ULL * 1024 * 1024 * 1024));
  assert(b.WithinCap());
  assert(b.Remove("rls"));
  assert(b.TotalBytes() == 13ULL * 1024 * 1024 * 1024);
  assert(!b.Remove("missing"));

  // Live decode accounting: dense BO + slab pool + vk ws + gdp + dsa + meta
  // must fit inside 16.00 GiB.
  nc16::RamBudget live;
  assert(live.Add("dense_buf", static_cast<uint64_t>(4.2556 * 1024 * 1024 * 1024)));
  assert(live.Add("slab_pool", static_cast<uint64_t>(10.2069 * 1024 * 1024 * 1024)));
  assert(live.Add("vk_ws", 128ULL * 1024 * 1024));
  assert(live.Add("gdp_state", 32ULL * 1024 * 1024));
  assert(live.Add("dsa_hot_kv", 8ULL * 2 * 1024 * 256 * 4));
  assert(live.Add("pred_all", 28ULL * 512 * 4));
  assert(live.Add("eviction_guidance", 28ULL * 512 * 4));
  assert(live.Add("cache_protect_mask", 14336));
  assert(live.WithinCap());
  std::printf("[PASS] RamBudget: 16.00 GiB cap atomic enforcement, live accounting within cap\n");
}

}  // namespace

int main(int argc, char** argv) {
  const std::string scratch = (argc > 1) ? argv[1] : ".";
  TestEvictionGuidanceEndToEnd();
  TestBeladyHazardAndPinProtection();
  TestAlignmentValidation();
  TestAsyncPipelineAndGuards(scratch);
  TestRamBudget();
  struct rusage ru {};
  getrusage(RUSAGE_SELF, &ru);
  const double rss_gib = static_cast<double>(ru.ru_maxrss) / (1024.0 * 1024.0);
  assert(rss_gib <= 16.0);
  std::printf("ALL NVME MASK TESTS PASS | peak_rss=%.3f GiB\n", rss_gib);
  return 0;
}
