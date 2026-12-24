// Copyright 2026 NemoChonk-16G Contributors
// C++ unit, O_DIRECT NVMe throughput, RLS latency/RAM, SSD KV pager, and RSS
// verification suite for Day 1 Ticket T1.2.

#include <fcntl.h>
#include <sys/resource.h>
#include <unistd.h>

#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

#include "nc16_format.h"
#include "prefix_ckpt.h"
#include "rls_cache.h"
#include "ssd_kv_pager.h"
#include "uring_provider.h"

namespace {

using Clock = std::chrono::steady_clock;

struct ScopedUnlink {
  std::string path;
  ~ScopedUnlink() {
    if (!path.empty()) {
      ::unlink(path.c_str());
    }
  }
};

double PeakRssGib() {
  struct rusage ru {};
  getrusage(RUSAGE_SELF, &ru);
  return static_cast<double>(ru.ru_maxrss) / (1024.0 * 1024.0);
}

bool CreateAlignedTestFile(const std::string& path, uint64_t total_bytes,
                           uint64_t slab_bytes) {
  int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
  if (fd < 0) return false;

  std::vector<uint8_t> buf(slab_bytes);
  const uint64_t n_slabs = total_bytes / slab_bytes;
  for (uint64_t s = 0; s < n_slabs; ++s) {
    // Deterministic slab signature at start and end of each 4K-aligned slab.
    uint64_t* p64 = reinterpret_cast<uint64_t*>(buf.data());
    const uint64_t n64 = slab_bytes / sizeof(uint64_t);
    for (uint64_t i = 0; i < n64; i += 512) {
      p64[i] = 0xA5A5000000000000ULL ^ (s << 20) ^ i;
    }
    p64[n64 - 1] = 0x5A5A000000000000ULL ^ s;
    ssize_t written = ::write(fd, buf.data(), slab_bytes);
    if (written != static_cast<ssize_t>(slab_bytes)) {
      ::close(fd);
      return false;
    }
  }
  ::fsync(fd);
  ::close(fd);
  return true;
}

void TestUringDirectThroughputAndPrefetch(const std::string& scratch_dir) {
  std::printf("[TEST 1] io_uring O_DIRECT throughput, Gather, Prefetch, Embed\n");

  const std::string slab_file = scratch_dir + "/_nc16_test_slabs.bin";
  ScopedUnlink cleanup{slab_file};

  // 256 MiB file = 100 slabs of 2.56 MiB (realistic compressed expert slab size)
  // Actually use 2.5 MiB = 2,621,440 B (640 * 4096, exact 4K multiple).
  constexpr uint64_t kSlabBytes = 640ULL * 4096ULL;  // 2.50 MiB
  constexpr uint32_t kNumSlabs = 128;                // 320 MiB total
  const uint64_t kFileBytes = kSlabBytes * kNumSlabs;

  bool ok = CreateAlignedTestFile(slab_file, kFileBytes, kSlabBytes);
  assert(ok && "failed to create aligned test file");

  nc16::UringProviderConfig cfg;
  cfg.queue_depth = 64;
  cfg.use_o_direct = true;
  cfg.ring_slots = 64;
  cfg.ring_slot_bytes = kSlabBytes;
  cfg.prefetch_confidence_theta = 0.30f;
  cfg.max_prefetch_per_layer = 4;

  nc16::UringWeightProvider prov;
  int rc = prov.Open(slab_file, cfg);
  assert(rc == 0 && "UringWeightProvider::Open failed");
  assert(prov.QuerySupport("nc16.experts"));
  assert(!prov.QuerySupport("other.scope"));

  // Register fixed pool buffer (64 slots * 2.5 MiB = 160 MiB); gracefully
  // fall back to unregistered O_DIRECT io_uring_prep_read if RLIMIT_MEMLOCK is low.
  rc = prov.RegisterPoolBuffer(prov.RingPool().BasePtr(),
                               prov.RingPool().TotalBytes());
  if (rc == 0) {
    std::printf("  fixed buffers registered (%.1f MiB)\n",
                prov.RingPool().TotalBytes() / (1024.0 * 1024.0));
  } else {
    std::printf("  fixed buffers skipped (rc=%d, likely RLIMIT_MEMLOCK); using O_DIRECT read\n", rc);
  }

  // Register keys and test composable Gather()
  for (uint32_t s = 0; s < 16; ++s) {
    prov.RegisterKey("L00.E" + std::to_string(s), s * kSlabBytes, kSlabBytes);
  }
  nc16::AlignedSlabPool gather_dst;
  assert(gather_dst.Allocate(4, kSlabBytes));
  std::vector<std::pair<std::string, nc16::ParameterSpan>> gather_items = {
      {"L00.E3", {0, 0, kSlabBytes}},
      {"L00.E7", {0, kSlabBytes, kSlabBytes}},
      {"L00.E11", {0, 2 * kSlabBytes, kSlabBytes}},
  };
  rc = prov.Gather("nc16.experts", gather_dst.BasePtr(), gather_dst.TotalBytes(),
                   gather_items);
  assert(rc == 0 && "Gather failed");
  for (size_t i = 0; i < gather_items.size(); ++i) {
    uint64_t s = (i == 0) ? 3 : (i == 1 ? 7 : 11);
    const uint64_t* p64 =
        reinterpret_cast<const uint64_t*>(gather_dst.SlotPtr(static_cast<uint32_t>(i)));
    const uint64_t n64 = kSlabBytes / sizeof(uint64_t);
    assert(p64[0] == (0xA5A5000000000000ULL ^ (s << 20)));
    assert(p64[n64 - 1] == (0x5A5A000000000000ULL ^ s));
  }
  gather_dst.Release();

  // Test O_DIRECT tok_embeddings row lookup (both 6144 B unpadded & 8192 B padded stride)
  {
    std::vector<uint8_t> embed_row(6144, 0);
    // Test odd row_index=5 with 6144 B raw stride (offset = 30720 -> intra_off = 2048, exact 8 KiB O_DIRECT read!)
    rc = prov.ReadEmbeddingRow(0, 5, 6144, 6144, embed_row.data());
    assert(rc == 0 && "ReadEmbeddingRow(6144 stride) failed");
    // Verify exact bytes against direct pread reference
    std::vector<uint8_t> ref_row(6144, 0);
    int rfd = ::open(slab_file.c_str(), O_RDONLY | O_CLOEXEC);
    assert(rfd >= 0);
    assert(::pread(rfd, ref_row.data(), 6144, 5 * 6144) == 6144);
    ::close(rfd);
    assert(std::memcmp(embed_row.data(), ref_row.data(), 6144) == 0);

    // Test ReadEmbeddingRowFromNc16 convenience wrapper
    nc16_global_header_t fake_hdr{};
    fake_hdr.embed_offset = 4096;
    fake_hdr.embed_rows = 128;
    fake_hdr.embed_cols = 3072;
    fake_hdr.embed_row_stride = 6144;
    rc = prov.ReadEmbeddingRowFromNc16(fake_hdr, 3, embed_row.data());
    assert(rc == 0 && "ReadEmbeddingRowFromNc16 failed");
    rfd = ::open(slab_file.c_str(), O_RDONLY | O_CLOEXEC);
    assert(::pread(rfd, ref_row.data(), 6144, 4096 + 3 * 6144) == 6144);
    ::close(rfd);
    assert(std::memcmp(embed_row.data(), ref_row.data(), 6144) == 0);
  }

  // Test confidence-gated cross-layer async prefetch queue
  std::vector<nc16::PrefetchCandidate> cands;
  for (uint32_t i = 0; i < 10; ++i) {
    nc16::PrefetchCandidate c;
    c.layer_id = 1;
    c.expert_id = i;
    c.file_offset = i * kSlabBytes;
    c.slab_bytes = kSlabBytes;
    // 6 above threshold (0.30), 4 below -> cap=4 must queue exactly 4!
    c.p_miss = (i < 6) ? (0.40f + 0.05f * i) : 0.15f;
    cands.push_back(c);
  }
  std::vector<uint32_t> pf_slots;
  int queued = prov.EnqueuePrefetch(1, cands, &pf_slots);
  assert(queued == 4 && "confidence-gated prefetch must cap at 4");
  assert(pf_slots.size() == 4);
  std::vector<nc16::SlabReadCompletion> pf_comps;
  rc = prov.DrainCompletions(&pf_comps);
  assert(rc == 0 && pf_comps.size() == 4);
  for (const auto& c : pf_comps) {
    assert(c.is_prefetch);
    assert(c.res == static_cast<int32_t>(kSlabBytes));
  }
  assert(prov.Stats().prefetch_dropped_gate == 4);
  assert(prov.Stats().prefetch_dropped_cap == 2);

  // Real NVMe O_DIRECT throughput benchmark: read 640 slabs (1.60 GiB) at QD=64
  constexpr uint32_t kBenchSlabs = 640;
  std::vector<nc16::SlabReadRequest> reqs;
  reqs.reserve(kBenchSlabs);
  std::mt19937 rng(12345);
  for (uint32_t i = 0; i < kBenchSlabs; ++i) {
    uint32_t slab_id = rng() % kNumSlabs;
    uint32_t slot = i % cfg.ring_slots;
    nc16::SlabReadRequest r;
    r.file_offset = slab_id * kSlabBytes;
    r.length = kSlabBytes;
    r.dst = prov.RingPool().SlotPtr(slot);
    r.user_tag = slab_id;
    r.is_prefetch = false;
    reqs.push_back(r);
  }

  auto t0 = Clock::now();
  std::vector<nc16::SlabReadCompletion> comps;
  comps.reserve(kBenchSlabs);
  rc = prov.ReadBatchBlocking(reqs, &comps);
  auto t1 = Clock::now();
  assert(rc == 0 && comps.size() == kBenchSlabs);
  for (const auto& c : comps) {
    assert(c.res == static_cast<int32_t>(kSlabBytes));
  }

  double elapsed_s = std::chrono::duration<double>(t1 - t0).count();
  double total_gb = (static_cast<double>(kBenchSlabs) * kSlabBytes) / 1e9;
  double gbps = total_gb / elapsed_s;
  std::printf(
      "  O_DIRECT QD=64 read %.2f GB in %.3f s -> %.2f GB/s "
      "(wait_cqe=%llu, io_err=%llu)\n",
      total_gb, elapsed_s, gbps,
      static_cast<unsigned long long>(prov.Stats().wait_cqe_calls),
      static_cast<unsigned long long>(prov.Stats().io_errors));
  assert(prov.Stats().io_errors == 0);
  assert(prov.Stats().wait_cqe_calls > 0);
  // Sanity check that real NVMe O_DIRECT bandwidth is fast (> 2.0 GB/s floor;
  // SN5000S typically achieves 5.5-6.5 GB/s).
  assert(gbps > 2.0);

  prov.Notify(nc16::ProviderSignal::kLowMemory);
  prov.Close();
}

void TestRlsRamBudgetAndOverhead() {
  std::printf("[TEST 2] OnlineGeometricRls 36.8 MiB RAM + per-token CPU latency\n");

  const uint64_t expected_b = nc16::ComputeCompactRlsRamBytes(28, 768, 512);
  const double expected_mib = static_cast<double>(expected_b) / (1024.0 * 1024.0);
  assert(expected_b == 38599680ULL);
  assert(expected_mib <= 37.0);

  nc16::RlsPredictorConfig cfg;
  cfg.n_layers = 28;
  cfg.n_experts = 512;
  cfg.latent_dim = 768;
  cfg.horizon = 16;
  cfg.gamma = 0.50f;
  cfg.forget = 0.999f;
  cfg.lambda = 10.0f;
  cfg.update_every = 128;
  cfg.num_threads = 16;
  cfg.async_background_solve = true;
  cfg.compact_fp16_state = true;

  nc16::OnlineGeometricRls rls(cfg);
  assert(rls.PersistentStateBytes() == expected_b);

  // Measure real C++ critical-path per-token CPU overhead (PredictAllLayers +
  // ObserveToken with background std::thread Cholesky offload + UnifiedExpertCache).
  constexpr uint32_t kTokens = 256;
  constexpr uint32_t kTopK = 10;
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-0.25f, 0.25f);

  std::vector<float> h_tok(28 * 768);
  for (float& v : h_tok) v = dist(rng);
  std::vector<int32_t> active(28 * kTopK);
  for (uint32_t l = 0; l < 28; ++l) {
    for (uint32_t k = 0; k < kTopK; ++k) {
      active[l * kTopK + k] = static_cast<int32_t>((l * 17 + k * 31) % 512);
    }
  }
  std::vector<float> pred_buf(28 * 512);

  // Build unified 28-layer cache with strict 10.3 GiB budget
  std::vector<double> item_sizes(14336, 2.75 * 1024.0 * 1024.0);
  std::vector<int32_t> item_exp(14336);
  std::vector<int32_t> item_layer(14336);
  for (int32_t i = 0; i < 14336; ++i) {
    item_exp[i] = i;
    item_layer[i] = i / 512;
  }
  nc16::UnifiedCacheConfig ccfg;
  ccfg.policy = nc16::EvictionPolicy::kEmaRlsHazard;
  ccfg.capacity_bytes = static_cast<uint64_t>(10.3 * 1024.0 * 1024.0 * 1024.0) - expected_b;
  ccfg.default_half_life = 16.0;
  ccfg.default_alpha = 32.0;
  ccfg.sz_beta = 0.5;
  nc16::UnifiedExpertCache cache(ccfg, item_sizes, item_exp, item_layer);

  // Warm up 1 token
  rls.PredictAllLayers(h_tok.data(), pred_buf.data());

  auto t0 = Clock::now();
  double pred_ns = 0.0, cache_ns = 0.0, obs_ns = 0.0;
  for (uint32_t t = 0; t < kTokens; ++t) {
    auto tp0 = Clock::now();
    rls.PredictAllLayers(h_tok.data(), pred_buf.data());
    auto tp1 = Clock::now();
    cache.BeginToken(static_cast<int32_t>(t), pred_buf.data());
    for (uint32_t l = 0; l < 28; ++l) {
      for (uint32_t k = 0; k < kTopK; ++k) {
        int32_t item = static_cast<int32_t>(l * 512 + ((t * 13 + l * 7 + k * 37) % 512));
        active[l * kTopK + k] = item % 512;
        cache.Access(item);
      }
    }
    auto tp2 = Clock::now();
    rls.ObserveToken(h_tok.data(), active.data(), kTopK);
    auto tp3 = Clock::now();
    pred_ns += std::chrono::duration<double, std::nano>(tp1 - tp0).count();
    cache_ns += std::chrono::duration<double, std::nano>(tp2 - tp1).count();
    obs_ns += std::chrono::duration<double, std::nano>(tp3 - tp2).count();
  }
  auto t1 = Clock::now();
  rls.WaitForBackgroundSolve();
  auto t2 = Clock::now();

  double crit_ms_per_tok =
      std::chrono::duration<double, std::milli>(t1 - t0).count() / kTokens;
  double bg_drain_ms =
      std::chrono::duration<double, std::milli>(t2 - t1).count();

  std::printf(
      "  compact RLS state=%.2f MiB (<= 37 MiB) | async solves=%llu | "
      "critical-path=%.3f ms/tok (pred=%.3f + cache=%.3f + obs=%.3f) | "
      "bg_drain=%.1f ms | cache_peak=%.2f MiB\n",
      expected_mib, static_cast<unsigned long long>(rls.TotalSolveCount()),
      crit_ms_per_tok, (pred_ns / 1e6) / kTokens, (cache_ns / 1e6) / kTokens,
      (obs_ns / 1e6) / kTokens, bg_drain_ms,
      static_cast<double>(cache.Stats().peak_resident_bytes) / (1024.0 * 1024.0));

  assert(rls.TotalSolveCount() == 2);
  assert(cache.Stats().peak_resident_bytes <= ccfg.capacity_bytes);
  assert(crit_ms_per_tok < 0.25);
}

void TestSsdKvPagerAndCheckpoints(const std::string& scratch_dir) {
  std::printf("[TEST 3] SSD-paged FP8 DSA KV ring + 128-tok GDP+KV checkpoints\n");

  const std::string kv_file = scratch_dir + "/_nc16_test_kv.bin";
  const std::string ckpt_file = scratch_dir + "/_nc16_test_ckpt.bin";
  ScopedUnlink c1{kv_file};
  ScopedUnlink c2{ckpt_file};

  // Use 32 KiB pages (64 tok/page, 512 B/tok/layer = 4 KiB/tok across 8 layers)
  // and a small 1 MiB hot window so we force real O_DIRECT flushes + cold gathers.
  nc16::SsdKvPagerConfig cfg;
  cfg.n_dsa_layers = 8;
  cfg.bytes_per_tok_per_layer = 512;
  cfg.tokens_per_page = 64;             // 32 KiB per page
  cfg.hot_ram_cap_bytes = 1024 * 1024;  // 32 hot pages -> forces eviction/flush!
  cfg.ssd_ring_capacity_bytes = 64ULL * 1024 * 1024;
  cfg.checkpoint_stride_tokens = 128;
  cfg.use_o_direct = true;

  nc16::SsdKvPager pager;
  int rc = pager.Open(kv_file, ckpt_file, cfg);
  assert(rc == 0 && "SsdKvPager::Open failed");
  assert(pager.PageBytes() == 32768);
  assert(pager.HotRamBytes() <= cfg.hot_ram_cap_bytes);

  // Stream 512 tokens across 8 DSA layers = 64 pages total (2x hot window!)
  std::vector<int32_t> tokens(512);
  std::vector<uint8_t> tok_kv(512);
  std::vector<uint8_t> gdp_state_128(1024 * 64);
  std::vector<uint8_t> gdp_state_256(1024 * 64);
  for (size_t i = 0; i < gdp_state_128.size(); ++i) {
    gdp_state_128[i] = static_cast<uint8_t>((i * 3 + 7) & 0xFF);
    gdp_state_256[i] = static_cast<uint8_t>((i * 5 + 19) & 0xFF);
  }

  for (uint32_t t = 0; t < 512; ++t) {
    tokens[t] = static_cast<int32_t>(1000 + t);
    for (uint32_t l = 0; l < 8; ++l) {
      std::memset(tok_kv.data(), static_cast<int>((t + l * 31) & 0xFF), 512);
      tok_kv[0] = static_cast<uint8_t>(l);
      tok_kv[1] = static_cast<uint8_t>(t & 0xFF);
      tok_kv[2] = static_cast<uint8_t>((t >> 8) & 0xFF);
      rc = pager.AppendTokenKv(l, t, tok_kv.data());
      assert(rc == 0);
    }
    if (t + 1 == 128) {
      rc = pager.SavePrefixCheckpoint(tokens.data(), 128, gdp_state_128.data(),
                                      gdp_state_128.size());
      assert(rc == 0);
    } else if (t + 1 == 256) {
      rc = pager.SavePrefixCheckpoint(tokens.data(), 256, gdp_state_256.data(),
                                      gdp_state_256.size());
      assert(rc == 0);
    }
  }

  assert(pager.Stats().pages_flushed > 0 && "expected O_DIRECT flushes");

  // Gather both cold (page 0, flushed to SSD) and hot (page 7, in RAM) pages
  nc16::AlignedSlabPool out_bufs;
  assert(out_bufs.Allocate(4, pager.PageBytes()));
  std::vector<nc16::KvPageKey> keys = {{0, 0}, {3, 0}, {0, 7}, {7, 7}};
  std::vector<uint8_t*> ptrs = {
      static_cast<uint8_t*>(out_bufs.SlotPtr(0)),
      static_cast<uint8_t*>(out_bufs.SlotPtr(1)),
      static_cast<uint8_t*>(out_bufs.SlotPtr(2)),
      static_cast<uint8_t*>(out_bufs.SlotPtr(3)),
  };
  rc = pager.GatherPages(keys, ptrs);
  assert(rc == 0 && "GatherPages failed");
  assert(pager.Stats().cold_fetches >= 2);
  assert(pager.Stats().hot_hits >= 2);

  // Verify exact payload bytes on cold page {layer=3, page=0} token 17
  const uint8_t* p3_tok17 = ptrs[1] + 17 * 512;
  assert(p3_tok17[0] == 3 && p3_tok17[1] == 17 && p3_tok17[2] == 0);
  // Verify exact payload bytes on hot page {layer=7, page=7} token 63 (global 511)
  const uint8_t* p7_tok63 = ptrs[3] + 63 * 512;
  assert(p7_tok63[0] == 7 && p7_tok63[1] == (511 & 0xFF) &&
         p7_tok63[2] == ((511 >> 8) & 0xFF));

  // Verify prefix-matched checkpoint lookup & bit-exact GDP restore
  std::vector<int32_t> query = tokens;
  query[300] = 999999;  // Diverges after token 256 -> must match 256-tok ckpt!
  nc16::PrefixCheckpointEntry matched;
  assert(pager.MatchLongestPrefix(query.data(), 400, &matched));
  assert(matched.token_count == 256);

  std::vector<uint8_t> restored(gdp_state_256.size(), 0);
  rc = pager.RestorePrefixCheckpoint(matched, restored.data(), restored.size());
  assert(rc == 0);
  assert(std::memcmp(restored.data(), gdp_state_256.data(), restored.size()) == 0);

  std::printf(
      "  KV pager OK: page=%u B | flushed=%llu pages | cold_fetches=%llu | "
      "hot_hits=%llu | ckpt_matched=%u tok (bit-exact GDP restore)\n",
      pager.PageBytes(),
      static_cast<unsigned long long>(pager.Stats().pages_flushed),
      static_cast<unsigned long long>(pager.Stats().cold_fetches),
      static_cast<unsigned long long>(pager.Stats().hot_hits),
      matched.token_count);

  pager.Close();
}

void TestPrefixCkptStoreRoundTrip(const std::string& scratch_dir) {
  std::printf("[TEST 4] PrefixCheckpointStore (128/256-tok GDP + DSA page table + reload)\n");
  const std::string ckpt_path = scratch_dir + "/_nc16_prefix_ckpt_store.bin";
  ScopedUnlink cleanup{ckpt_path};

  std::vector<int32_t> tokens(384);
  for (uint32_t i = 0; i < 384; ++i) tokens[i] = static_cast<int32_t>(5000 + i * 7);

  // Realistic 1 MiB GDP state + 64 DSA page table entries + 8 KiB indexer tail
  std::vector<uint8_t> gdp_128(1024 * 1024);
  std::vector<uint8_t> gdp_256(1024 * 1024);
  for (size_t i = 0; i < gdp_128.size(); ++i) {
    gdp_128[i] = static_cast<uint8_t>((i * 13 + 3) & 0xFF);
    gdp_256[i] = static_cast<uint8_t>((i * 29 + 11) & 0xFF);
  }
  std::vector<nc16::DsaPageTableEntry> pt_128, pt_256;
  for (uint32_t l = 0; l < 8; ++l) {
    for (uint32_t p = 0; p < 4; ++p) {
      pt_128.push_back({l, p, (l * 4ULL + p) * 32768ULL, 64, 1});
      pt_256.push_back({l, p, (l * 4ULL + p) * 32768ULL, 64, 1});
      pt_256.push_back({l, p + 4, (32ULL + l * 4ULL + p) * 32768ULL, 64, 1});
    }
  }
  std::vector<uint8_t> idx_tail_256(8192);
  for (size_t i = 0; i < idx_tail_256.size(); ++i) {
    idx_tail_256[i] = static_cast<uint8_t>((i * 7 + 42) & 0xFF);
  }

  // Save checkpoints at 128 and 256 tokens, then close store
  {
    nc16::PrefixCkptConfig cfg;
    cfg.stride_tokens = 128;
    cfg.use_o_direct = true;
    cfg.truncate_on_open = true;
    nc16::PrefixCheckpointStore store;
    assert(store.Open(ckpt_path, cfg) == 0);
    assert(store.SaveCheckpoint(tokens.data(), 128, gdp_128.data(),
                                gdp_128.size(), pt_128) == 0);
    assert(store.SaveCheckpoint(tokens.data(), 256, gdp_256.data(),
                                gdp_256.size(), pt_256, idx_tail_256.data(),
                                idx_tail_256.size()) == 0);
    assert(store.NumCheckpoints() == 2);
    store.Close();
  }

  // Reopen without truncating -> must reload both checkpoints from NVMe!
  {
    nc16::PrefixCkptConfig cfg;
    cfg.stride_tokens = 128;
    cfg.use_o_direct = true;
    cfg.truncate_on_open = false;
    nc16::PrefixCheckpointStore store;
    assert(store.Open(ckpt_path, cfg) == 0);
    assert(store.NumCheckpoints() == 2);

    // Diverge at token 300 -> must match 256-tok checkpoint
    std::vector<int32_t> q256 = tokens;
    q256[300] = -1;
    nc16::PrefixCkptMeta meta{};
    assert(store.MatchLongestPrefix(q256.data(), 384, &meta));
    assert(meta.token_count == 256);

    nc16::PrefixCkptPayload payload{};
    assert(store.RestoreCheckpoint(meta, &payload) == 0);
    assert(payload.gdp_state == gdp_256);
    assert(payload.dsa_page_table == pt_256);
    assert(payload.indexer_tail == idx_tail_256);

    // Diverge at token 200 -> must match 128-tok checkpoint
    std::vector<int32_t> q128 = tokens;
    q128[200] = -1;
    assert(store.MatchLongestPrefix(q128.data(), 384, &meta));
    assert(meta.token_count == 128);
    assert(store.RestoreCheckpoint(meta, &payload) == 0);
    assert(payload.gdp_state == gdp_128);
    assert(payload.dsa_page_table == pt_128);
    assert(payload.indexer_tail.empty());

    std::printf(
        "  PrefixCheckpointStore OK: reloaded %zu ckpts | bit-exact 128 & 256-tok "
        "GDP + DSA page table (%zu entries) + indexer tail restore\n",
        store.NumCheckpoints(), pt_256.size());
    store.Close();
  }
}

}  // namespace

int main(int argc, char** argv) {
  std::string scratch_dir = (argc > 1) ? argv[1] : ".";
  std::filesystem::create_directories(scratch_dir);

  TestUringDirectThroughputAndPrefetch(scratch_dir);
  TestRlsRamBudgetAndOverhead();
  TestSsdKvPagerAndCheckpoints(scratch_dir);
  TestPrefixCkptStoreRoundTrip(scratch_dir);

  const double peak_rss = PeakRssGib();
  std::printf("[PASS] All C++ runtime tests passed | peak_rss=%.3f GiB (<= 16.00 GiB)\n",
              peak_rss);
  assert(peak_rss <= 16.0);
  return 0;
}
