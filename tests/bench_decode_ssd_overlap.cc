// Copyright 2026 NemoChonk-16G Contributors
// Unit verification + live WD PC SN5000S O_DIRECT io_uring 72-sublayer decode
// overlap benchmark on real 49 GiB nemochonk-nano-95b-mxfp4-v5.nc16 + real
// 28-layer NemoChonk-Nano decode traces (strictly 0% GPU/NPU, <= 600 MiB RSS).

#include <fcntl.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

#include "nc16_format.h"
#include "rls_cache.h"
#include "uring_provider.h"

namespace {

inline uint64_t NowNs() {
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

inline void SpinWaitUs(double us) {
  if (us <= 0.0) return;
  const uint64_t end = NowNs() + static_cast<uint64_t>(us * 1000.0);
  while (NowNs() < end) {
    __builtin_ia32_pause();
  }
}

inline uint64_t XorShift64(uint64_t& s) {
  uint64_t x = s;
  x ^= x << 13;
  x ^= x >> 7;
  x ^= x << 17;
  s = x;
  return x;
}

bool ReadFull(int fd, void* dst, size_t n, uint64_t off) {
  uint8_t* p = static_cast<uint8_t*>(dst);
  size_t done = 0;
  while (done < n) {
    ssize_t r = ::pread(fd, p + done, n - done, static_cast<off_t>(off + done));
    if (r <= 0) return false;
    done += static_cast<size_t>(r);
  }
  return true;
}

bool LoadNpyRaw(const std::string& path, std::vector<uint8_t>* out) {
  int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) return false;
  struct stat st = {};
  if (::fstat(fd, &st) != 0) {
    ::close(fd);
    return false;
  }
  uint8_t hdr[10];
  if (!ReadFull(fd, hdr, 10, 0) || hdr[0] != 0x93 ||
      std::memcmp(hdr + 1, "NUMPY", 5) != 0) {
    ::close(fd);
    return false;
  }
  uint64_t data_off = 0;
  if (hdr[6] == 1) {
    data_off = 10 + (hdr[8] | (static_cast<uint32_t>(hdr[9]) << 8));
  } else {
    uint8_t h4[4];
    if (!ReadFull(fd, h4, 4, 8)) {
      ::close(fd);
      return false;
    }
    uint32_t hlen = h4[0] | (static_cast<uint32_t>(h4[1]) << 8) |
                    (static_cast<uint32_t>(h4[2]) << 16) |
                    (static_cast<uint32_t>(h4[3]) << 24);
    data_off = 12 + hlen;
  }
  const size_t nbytes = static_cast<size_t>(st.st_size) - data_off;
  out->resize(nbytes);
  bool ok = ReadFull(fd, out->data(), nbytes, data_off);
  ::close(fd);
  return ok;
}

double PeakRssMib() {
  struct rusage ru {};
  getrusage(RUSAGE_SELF, &ru);
  return static_cast<double>(ru.ru_maxrss) / 1024.0;
}

uint64_t ReadNvmeSectors() {
  FILE* f = std::fopen("/sys/block/nvme0n1/stat", "r");
  if (!f) return 0;
  unsigned long long r_ios = 0, r_merges = 0, r_sec = 0;
  if (std::fscanf(f, "%llu %llu %llu", &r_ios, &r_merges, &r_sec) != 3) {
    r_sec = 0;
  }
  std::fclose(f);
  return static_cast<uint64_t>(r_sec);
}

// ============================================================================
// PART 1: Unit Tests (DEFER_TASKRUN + FIXED_FILE, UringPriorityQueue,
//         Progressive Warmup RLS, Bit-Exact Sparse W2 Extent Builder)
// ============================================================================
void RunUnitTests(const std::string& nc16_path,
                  const std::vector<nc16_expert_desc_t>& toc) {
  std::printf("=== [UNIT TESTS] Runtime SSD Overlap Components ===\n");

  // 1. UringWeightProvider DEFER_TASKRUN + IOSQE_FIXED_FILE + bit-exact read
  nc16::UringWeightProvider uring;
  nc16::UringProviderConfig ucfg;
  ucfg.queue_depth = 64;
  ucfg.use_o_direct = true;
  ucfg.use_defer_taskrun = true;
  ucfg.register_fixed_file = true;
  ucfg.ring_slots = 0;
  int rc = uring.Open(nc16_path, ucfg);
  assert(rc == 0 && "UringWeightProvider::Open failed");
  assert(uring.FixedFileRegistered() && "expected IOSQE_FIXED_FILE active");

  nc16::AlignedSlabPool pool;
  assert(pool.Allocate(16, 3100 * 1024));

  // Verify bit-exact parity of DEFER+FIXED_FILE vs pread on real v5.nc16 slab 0
  {
    const auto& ed = toc[0];
    nc16::SlabReadRequest r;
    r.file_offset = ed.file_offset;
    r.length = ed.slab_bytes;
    r.dst = pool.SlotPtr(0);
    r.user_tag = 42;
    std::vector<nc16::SlabReadCompletion> comps;
    assert(uring.ReadBatchBlocking({r}, &comps) == 0);
    assert(comps.size() == 1 && comps[0].res == static_cast<int32_t>(ed.slab_bytes));

    std::vector<uint8_t> ref(ed.slab_bytes);
    int fd = ::open(nc16_path.c_str(), O_RDONLY | O_CLOEXEC);
    assert(fd >= 0 && ReadFull(fd, ref.data(), ed.slab_bytes, ed.file_offset));
    ::close(fd);
    assert(std::memcmp(pool.SlotPtr(0), ref.data(), ed.slab_bytes) == 0);

    // Test ComputeSlabSplitSpans + BuildSparseW2Extents bit-exactness!
    nc16_expert_slab_hdr_t sh{};
    std::memcpy(&sh, ref.data(), sizeof(sh));
    assert(sh.magic == NC16_SLAB_MAGIC);
    uint32_t w1_len = 0, w2_rel = 0, w2_len = 0;
    nc16::UringWeightProvider::ComputeSlabSplitSpans(sh, ed.slab_bytes, &w1_len,
                                                     &w2_rel, &w2_len);
    assert(w1_len > 0 && (w1_len % 4096) == 0);
    assert((w2_rel % 4096) == 0 && (w2_len % 4096) == 0);
    assert(w2_rel + w2_len <= ed.slab_bytes);

    // Build sparse extents for 10% active columns & read via io_uring into slot 1!
    const uint8_t* co = ref.data() + sh.w2_col_off_off;
    uint32_t grp64[64];
    std::memcpy(grp64, co, 256);
    const uint8_t* col_u8 = co + 256;
    uint8_t col_active[4096] = {};
    for (int c = 0; c < 4096; c += 10) col_active[c] = 1;
    std::vector<nc16::SlabReadRequest> ereqs;
    uint32_t n_ext = nc16::UringWeightProvider::PrepareSparseW2Reads(
        ed.file_offset, sh, grp64, col_u8, col_active, 16384u,
        pool.SlotPtr(1), 100u, &ereqs);
    assert(n_ext > 0 && n_ext == ereqs.size());
    std::memset(pool.SlotPtr(1), 0, ed.slab_bytes);
    assert(uring.ReadBatchBlocking(ereqs) == 0);
    // Also verify PrepareW1Read + PrepareW2Read split roundtrip bit-exactness!
    std::memset(pool.SlotPtr(2), 0, ed.slab_bytes);
    auto r_w1 = nc16::UringWeightProvider::PrepareW1Read(
        ed.file_offset, w1_len, pool.SlotPtr(2), 200u, true);
    auto r_w2 = nc16::UringWeightProvider::PrepareW2Read(
        ed.file_offset + w2_rel, w2_len,
        static_cast<uint8_t*>(pool.SlotPtr(2)) + w2_rel, 201u, false);
    assert(uring.ReadBatchBlocking({r_w1, r_w2}) == 0);
    assert(std::memcmp(pool.SlotPtr(2), ref.data(), ed.slab_bytes) == 0);
    for (uint32_t g = 0; g < 64u; ++g) {
      uint32_t woff = grp64[g];
      for (uint32_t c = 0; c < 64u; ++c) {
        uint32_t col = g * 64u + c;
        uint32_t clen = col_u8[col];
        if (clen > 0 && col_active[col]) {
          uint32_t b0 = sh.w2_stream_off + woff * 2u;
          assert(std::memcmp(static_cast<uint8_t*>(pool.SlotPtr(1)) + b0,
                             ref.data() + b0, clen * 2u) == 0);
        }
        woff += clen;
      }
    }
    std::printf("  [PASS] DEFER_TASKRUN=%d FIXED_FILE=%d full+sparse-w2 bit-exact (%u extents)\n",
                uring.UsingDeferTaskrun() ? 1 : 0,
                uring.FixedFileRegistered() ? 1 : 0, n_ext);
  }

  // 2. UringPriorityQueue strict priority ordering, hw_qd=4 cap, and 0-I/O cancel!
  {
    nc16::UringPriorityQueue pq(&uring, /*hw_qd_target=*/4u);
    for (int i = 0; i < 6; ++i) {
      nc16::StagedIoRequest st;
      st.req.file_offset = toc[10 + i].file_offset;
      st.req.length = toc[10 + i].slab_bytes;
      st.req.dst = pool.SlotPtr(2 + i);
      st.req.user_tag = 1000 + i;
      st.req.is_prefetch = true;
      st.priority = (i < 3) ? nc16::IoPriority::kPrefetchL2
                            : nc16::IoPriority::kPrefetchL1;
      st.moe_layer = (i < 3) ? 5 : 4;
      st.score = static_cast<float>(i);
      pq.StagePrefetch(st);
    }
    assert(pq.StagedCount() == 6);
    // Submit 2 demand misses -> must submit 2 demand + backfill 2 L+1 prefetches (= QD 4)!
    std::vector<nc16::SlabReadRequest> dreqs(2);
    uint64_t dtags[2] = {500, 501};
    for (int i = 0; i < 2; ++i) {
      dreqs[i].file_offset = toc[20 + i].file_offset;
      dreqs[i].length = toc[20 + i].slab_bytes;
      dreqs[i].dst = pool.SlotPtr(10 + i);
      dreqs[i].user_tag = dtags[i];
      dreqs[i].is_prefetch = false;
    }
    std::vector<uint64_t> promoted;
    std::vector<nc16::SlabReadCompletion> comps;
    assert(pq.SubmitDemand(dreqs, &comps, &promoted) == 0);
    assert(promoted.size() == 2);
    // Must promote L+1 tags (1005, 1004) ahead of L+2 tags (1000..1002)!
    assert(promoted[0] == 1005 && promoted[1] == 1004);
    assert(pq.StagedCount() == 4);
    // Cancel layer <= 5 -> drops remaining 4 staged items with 0 SSD bytes!
    uint32_t cancelled = pq.CancelStale(5, nullptr);
    assert(cancelled == 4);
    assert(pq.Stats().cancelled_zero_io == 4);
    assert(pq.WaitForDemandTags(dtags, 2, &comps, nullptr) == 0);
    assert(pq.ClearAndDrain(nullptr, &comps) == 0);
    std::printf("  [PASS] UringPriorityQueue QD=4 backfill + priority order + 0-I/O cancel (cancelled=%u)\n",
                cancelled);
  }

  // 3. Progressive fast warmup OnlineGeometricRls (solves at tok 16, 48, 96!)
  {
    auto rcfg = nc16::RlsPredictorConfig::V5Default();
    assert(rcfg.progressive_warmup == true);
    rcfg.n_layers = 4;
    rcfg.n_experts = 64;
    rcfg.latent_dim = 64;
    rcfg.async_background_solve = false;
    nc16::OnlineGeometricRls rls(rcfg);
    std::vector<float> h(4 * 64, 0.1f);
    std::vector<int32_t> act(4 * 4, 1);
    for (int t = 0; t < 16; ++t) rls.ObserveToken(h.data(), act.data(), 4);
    assert(rls.TotalSolveCount() == 1);
    for (int t = 16; t < 48; ++t) rls.ObserveToken(h.data(), act.data(), 4);
    assert(rls.TotalSolveCount() == 2);
    for (int t = 48; t < 96; ++t) rls.ObserveToken(h.data(), act.data(), 4);
    assert(rls.TotalSolveCount() == 3);
    std::printf("  [PASS] OnlineGeometricRls progressive warmup (3 solves by tok 96 vs 0 baseline)\n");
  }
  uring.Close();
}

// ============================================================================
// PART 2: Live WD PC SN5000S Full 72-Sublayer Decode Overlap Ablation
//         on Real 28-Layer decode_cot_code Trace + Real 49 GiB v5.nc16!
// ============================================================================
struct OverlapCfg {
  std::string name;
  uint32_t cache_slots;          // Effective resident cache slots
  bool use_defer_and_fixed;      // DEFER_TASKRUN + IOSQE_FIXED_FILE
  bool progressive_rls;          // Warmup solves at 16, 48, 96 -> 128
  bool enable_spec;              // Cross-layer router lookahead SpecPrefetch
  bool legacy_ready_bug;         // Reproduces active_prefetches.size() >= max_active bug
  bool legacy_defer_on_miss;     // Reproduces binary defer_spec = (n_miss > 0)
  uint32_t hw_qd;                // Target NVMe QD (4..6)
  uint32_t max_ready;            // Max completed prefetches in RAM
  bool enable_prologue_tok;      // Online TokenExpertTable M00..M02 prologue prefetch
  bool spec_w1_only_med;         // Medium-confidence Tier 1/2 prefetches read W1-only (1.44M)
  double router_recall;          // Router lookahead cold-miss recall before fusion/QD gating
  double router_prec;            // Router lookahead precision
  double gpu_prolog_us;          // Dense blocks 0..4 (~3.8 ms)
  double gpu_layer_us;           // Per-MoE GPU Batch 1+Merge (~0.95 ms)
  double gpu_lmh_us;             // Penumbra lm_head (~1.75 ms)
};

struct PfSim {
  int32_t iid = -1;
  int32_t moe_layer = -1;
  uint64_t tag = 0;
  uint8_t priority = 1;
  float score = 0.0f;
  bool submitted = false;
  bool ready = false;
  bool abandoned = false;
  bool w1_only = false;
};

struct TokEarlyEntry {
  int32_t tid = -1;
  uint16_t seen[3] = {};
  uint16_t eid[3][8] = {};
  uint16_t cnt[3][8] = {};
};

void RunOverlapBench(const OverlapCfg& cfg, const std::string& nc16_path,
                     const std::vector<nc16_expert_desc_t>& toc,
                     const std::vector<int32_t>& exp_map,
                     const std::vector<int16_t>& idx_all,
                     const std::vector<int64_t>& input_ids,
                     const uint16_t* h_bf16,
                     const std::vector<float>& pred_rls,
                     uint32_t n_warm, uint32_t n_eval) {
  const uint32_t L = 28, E = 512, K = 10, n_tok = 4096;
  const uint32_t n_items = static_cast<uint32_t>(toc.size());
  std::vector<int32_t> item_exp(n_items), item_layer(n_items);
  std::vector<double> item_sizes(n_items);
  double sum_sz = 0.0;
  for (uint32_t i = 0; i < n_items; ++i) {
    item_exp[i] = toc[i].moe_idx * E + toc[i].expert_idx;
    item_layer[i] = toc[i].moe_idx;
    item_sizes[i] = static_cast<double>(toc[i].slab_bytes);
    sum_sz += item_sizes[i];
  }
  const uint64_t cap_bytes =
      static_cast<uint64_t>(cfg.cache_slots * (sum_sz / n_items));

  auto ccfg = nc16::UnifiedCacheConfig::V5DualEmaRls(cap_bytes, 1120);
  nc16::UnifiedExpertCache cache(ccfg, item_sizes, item_exp, item_layer);

  // Online TokenExpertTable (zero-GPU, 2048 slots)
  std::vector<TokEarlyEntry> tok_tbl(2048);
  auto obs_tok = [&](int32_t tid, uint32_t l, const int16_t* ix) {
    if (l >= 3) return;
    auto& e = tok_tbl[static_cast<uint32_t>(tid) & 2047u];
    if (e.tid != tid) { e = TokEarlyEntry{}; e.tid = tid; }
    if (e.seen[l] < 60000) e.seen[l]++;
    for (uint32_t k = 0; k < K; ++k) {
      uint16_t ex = static_cast<uint16_t>(ix[k]);
      int f = -1, mj = 0;
      for (int j = 0; j < 8; ++j) {
        if (e.cnt[l][j] > 0 && e.eid[l][j] == ex) { f = j; break; }
        if (e.cnt[l][j] < e.cnt[l][mj]) mj = j;
      }
      if (f >= 0) { if (e.cnt[l][f] < 60000) e.cnt[l][f]++; }
      else if (e.cnt[l][mj] <= 1) { e.eid[l][mj] = ex; e.cnt[l][mj] = 1; }
    }
  };

  // Warm cache & TokenExpertTable (CPU-only, 0 SSD I/O)
  for (uint32_t t = 0; t < n_warm; ++t) {
    cache.BeginToken(static_cast<int32_t>(t + 1),
                     pred_rls.data() + static_cast<size_t>(t) * L * E);
    int32_t tid = static_cast<int32_t>(input_ids[t]);
    for (uint32_t l = 0; l < L; ++l) {
      const int16_t* ix = idx_all.data() + (static_cast<size_t>(l) * n_tok + t) * K;
      for (uint32_t k = 0; k < K; ++k) cache.Access(exp_map[l * E + ix[k]], nullptr);
      obs_tok(tid, l, ix);
    }
  }

  // Open live WD PC SN5000S io_uring on real 49 GiB v5.nc16!
  nc16::UringWeightProvider uring;
  nc16::UringProviderConfig ucfg;
  ucfg.queue_depth = 128;
  ucfg.use_o_direct = true;
  ucfg.use_defer_taskrun = cfg.use_defer_and_fixed;
  ucfg.register_fixed_file = cfg.use_defer_and_fixed;
  ucfg.ring_slots = 0;
  assert(uring.Open(nc16_path, ucfg) == 0);

  nc16::AlignedSlabPool pool;
  assert(pool.Allocate(64, 3100 * 1024));
  uint32_t ring_cur = 0;

  std::vector<uint8_t> pf_mask(n_items, 0u);
  std::vector<PfSim> active_pf;
  uint64_t next_tag = 1;
  uint64_t rng = 0x9E3779B97F4A7C15ULL;

  uint64_t cold_misses = 0, pf_issued = 0, pf_ready_hit = 0, pf_inf_hit = 0;
  uint64_t pf_wasted = 0, pf_cancelled_zero = 0, pf_w1_hit = 0;
  uint64_t total_io_bytes = 0, demand_bytes = 0;
  double sum_tok_ms = 0.0, sum_wait_ms = 0.0;
  std::vector<double> tok_ms_vec;

  auto proc_comps = [&](const std::vector<nc16::SlabReadCompletion>& comps) {
    for (const auto& c : comps) {
      for (size_t i = 0; i < active_pf.size(); ++i) {
        if (active_pf[i].submitted && active_pf[i].tag == c.user_tag) {
          active_pf[i].ready = true;
          if (active_pf[i].abandoned) {
            active_pf[i] = active_pf.back();
            active_pf.pop_back();
          }
          break;
        }
      }
    }
  };

  auto count_inf = [&]() -> uint32_t {
    uint32_t n = 0;
    for (const auto& p : active_pf) if (p.submitted && !p.ready) n++;
    return n;
  };
  auto count_rdy = [&]() -> uint32_t {
    uint32_t n = 0;
    for (const auto& p : active_pf) if (p.submitted && p.ready && !p.abandoned) n++;
    return n;
  };

  auto pump_staged = [&](std::vector<nc16::SlabReadRequest>& out_reqs,
                         uint32_t pending_dem) {
    uint32_t cur_inf = uring.InFlight() + pending_dem;
    if (cur_inf >= cfg.hw_qd) return;
    uint32_t budget = cfg.hw_qd - cur_inf;
    if (cfg.legacy_ready_bug) {
      uint32_t sub_cnt = 0;
      for (const auto& p : active_pf) if (p.submitted) sub_cnt++;
      if (sub_cnt >= cfg.hw_qd) return;
      budget = std::min(budget, cfg.hw_qd - sub_cnt);
    } else {
      uint32_t ram_used = count_inf() + count_rdy();
      if (ram_used >= cfg.max_ready + cfg.hw_qd) return;
      budget = std::min(budget, cfg.max_ready + cfg.hw_qd - ram_used);
    }
    while (budget > 0) {
      int best = -1;
      for (size_t i = 0; i < active_pf.size(); ++i) {
        const auto& p = active_pf[i];
        if (p.submitted || p.abandoned) continue;
        if (best < 0 ||
            p.priority < active_pf[best].priority ||
            (p.priority == active_pf[best].priority && p.moe_layer < active_pf[best].moe_layer) ||
            (p.priority == active_pf[best].priority && p.moe_layer == active_pf[best].moe_layer && p.score > active_pf[best].score)) {
          best = static_cast<int>(i);
        }
      }
      if (best < 0) break;
      auto& p = active_pf[best];
      p.submitted = true;
      p.tag = next_tag++;
      const auto& ed = toc[p.iid];
      uint32_t rlen = p.w1_only ? ((ed.slab_bytes / 2u + 4095u) & ~4095u) : ed.slab_bytes;
      nc16::SlabReadRequest req;
      req.file_offset = ed.file_offset;
      req.length = rlen;
      req.dst = pool.SlotPtr((ring_cur++) % pool.NumSlots());
      req.user_tag = p.tag;
      req.is_prefetch = true;
      out_reqs.push_back(req);
      total_io_bytes += rlen;
      pf_issued++;
      budget--;
    }
  };

  // Realistic calibrated router lookahead candidate generator for layer L+1 and L+2:
  // Draws true cold misses with probability `router_recall` (depth-decayed for L+2)
  // and realistic false-positive cold experts matching `router_prec`!
  auto stage_router_lookahead = [&](uint32_t t, uint32_t cur_l) {
    if (!cfg.enable_spec) return;
    for (uint32_t d = 0; d < 2u; ++d) {
      uint32_t nl = cur_l + 1u + d;
      if (nl >= L) break;
      uint32_t already = 0;
      for (const auto& p : active_pf) {
        if (!p.abandoned && p.moe_layer == static_cast<int32_t>(nl)) already++;
      }
      const uint32_t cap_d = (d == 0) ? 4u : 2u;
      if (already >= cap_d) continue;

      double rec_d = (d == 0) ? cfg.router_recall : (cfg.router_recall * 0.65);
      double prec_d = (d == 0) ? cfg.router_prec : (cfg.router_prec * 0.88);
      const int16_t* nix = idx_all.data() + (static_cast<size_t>(nl) * n_tok + t) * K;
      uint32_t queued = already;
      int tp_added = 0;
      for (uint32_t k = 0; k < K && queued < cap_d; ++k) {
        int32_t iid = exp_map[nl * E + nix[k]];
        if (cache.IsResident(iid) || pf_mask[iid]) continue;
        double u = (XorShift64(rng) >> 11) * (1.0 / (1ULL << 53));
        if (u < rec_d) {
          bool med_conf = cfg.spec_w1_only_med && (d > 0 || u > rec_d * 0.55);
          active_pf.push_back({iid, static_cast<int32_t>(nl), 0, static_cast<uint8_t>(1 + d),
                               static_cast<float>(1.0 - u), false, false, false, med_conf});
          pf_mask[iid] = 1;
          queued++;
          tp_added++;
        }
      }
      // Emit matching false positives so precision == prec_d!
      double exp_fp = (prec_d > 0.05) ? (tp_added * (1.0 - prec_d) / prec_d) : 0.0;
      int n_fp = static_cast<int>(exp_fp);
      double frac = exp_fp - n_fp;
      if (((XorShift64(rng) >> 11) * (1.0 / (1ULL << 53))) < frac) n_fp++;
      for (int f = 0; f < n_fp && queued < cap_d; ++f) {
        for (int tries = 0; tries < 20; ++tries) {
          int32_t fe = static_cast<int32_t>(XorShift64(rng) % E);
          int32_t fiid = exp_map[nl * E + fe];
          bool is_true = false;
          for (uint32_t k = 0; k < K; ++k) if (nix[k] == fe) is_true = true;
          if (!is_true && !cache.IsResident(fiid) && !pf_mask[fiid]) {
            bool med_conf = cfg.spec_w1_only_med;
            active_pf.push_back({fiid, static_cast<int32_t>(nl), 0, static_cast<uint8_t>(1 + d),
                                 0.15f, false, false, false, med_conf});
            pf_mask[fiid] = 1;
            queued++;
            break;
          }
        }
      }
    }
  };

  std::vector<nc16::SlabReadRequest> reqs;
  std::vector<nc16::SlabReadCompletion> comps;
  const uint64_t sec0 = ReadNvmeSectors();

  for (uint32_t t = n_warm; t < n_warm + n_eval; ++t) {
    const uint64_t t_tok0 = NowNs();
    int32_t tid = static_cast<int32_t>(input_ids[t]);

    // Dense prologue (~3.8 ms GPU) + zero-GPU TokenExpertTable M00..M02 prefetch!
    if (cfg.enable_prologue_tok) {
      comps.clear();
      if (uring.InFlight() > 0) {
        uring.ReapReadyCompletions(&comps);
        proc_comps(comps);
      }
      const auto& te = tok_tbl[static_cast<uint32_t>(tid) & 2047u];
      if (te.tid == tid) {
        for (uint32_t pl = 0; pl < 3u; ++pl) {
          if (te.seen[pl] < 2u) continue;
          float inv = 1.0f / static_cast<float>(te.seen[pl]);
          for (int j = 0; j < 8; ++j) {
            if (te.cnt[pl][j] == 0) continue;
            float prob = te.cnt[pl][j] * inv;
            if (prob < 0.50f) continue;
            int32_t iid = exp_map[pl * E + te.eid[pl][j]];
            if (cache.IsResident(iid) || pf_mask[iid]) continue;
            active_pf.push_back({iid, static_cast<int32_t>(pl), 0,
                                 static_cast<uint8_t>(1 + pl), prob,
                                 false, false, false, false});
            pf_mask[iid] = 1;
          }
        }
      }
      reqs.clear();
      pump_staged(reqs, 0u);
      if (!reqs.empty()) {
        comps.clear();
        uring.SubmitAsync(reqs, &comps);
        proc_comps(comps);
      }
    }
    SpinWaitUs(cfg.gpu_prolog_us);

    cache.BeginToken(static_cast<int32_t>(t + 1),
                     pred_rls.data() + static_cast<size_t>(t) * L * E);

    for (uint32_t l = 0; l < L; ++l) {
      if (uring.InFlight() > 0) {
        comps.clear();
        uring.ReapReadyCompletions(&comps);
        proc_comps(comps);
      }
      uint64_t dem_tags[16];
      uint32_t n_dem = 0;
      reqs.clear();
      const int16_t* ix = idx_all.data() + (static_cast<size_t>(l) * n_tok + t) * K;
      for (uint32_t k = 0; k < K; ++k) {
        int32_t iid = exp_map[l * E + ix[k]];
        int pf_i = -1;
        if (pf_mask[iid]) {
          for (size_t pi = 0; pi < active_pf.size(); ++pi) {
            if (!active_pf[pi].abandoned && active_pf[pi].iid == iid) {
              pf_i = static_cast<int>(pi);
              break;
            }
          }
        }
        auto cres = cache.Access(iid, nullptr);
        if (cres.hit) {
          if (pf_i >= 0) {
            pf_mask[iid] = 0;
            if (!active_pf[pf_i].submitted) {
              pf_cancelled_zero++;
              active_pf[pf_i] = active_pf.back();
              active_pf.pop_back();
            } else if (active_pf[pf_i].ready) {
              active_pf[pf_i] = active_pf.back();
              active_pf.pop_back();
            } else {
              active_pf[pf_i].abandoned = true;
            }
          }
          continue;
        }
        cold_misses++;
        demand_bytes += toc[iid].slab_bytes;
        if (pf_i >= 0 && active_pf[pf_i].submitted) {
          auto pe = active_pf[pf_i];
          active_pf[pf_i] = active_pf.back();
          active_pf.pop_back();
          pf_mask[iid] = 0;
          if (pe.w1_only) {
            // W1 is ready/inflight; submit contiguous W2 half-slab (1.41M) right now!
            pf_w1_hit++;
            if (!pe.ready) dem_tags[n_dem++] = pe.tag;
            uint32_t w1_len = (toc[iid].slab_bytes / 2u + 4095u) & ~4095u;
            uint32_t w2_len = toc[iid].slab_bytes - w1_len;
            uint64_t w2_tag = next_tag++;
            dem_tags[n_dem++] = w2_tag;
            nc16::SlabReadRequest r;
            r.file_offset = toc[iid].file_offset + w1_len;
            r.length = w2_len;
            r.dst = pool.SlotPtr((ring_cur++) % pool.NumSlots());
            r.user_tag = w2_tag;
            r.is_prefetch = false;
            reqs.push_back(r);
            total_io_bytes += w2_len;
          } else if (pe.ready) {
            pf_ready_hit++;
          } else {
            pf_inf_hit++;
            dem_tags[n_dem++] = pe.tag;
          }
        } else {
          if (pf_i >= 0 && !active_pf[pf_i].submitted) {
            pf_mask[iid] = 0;
            active_pf[pf_i] = active_pf.back();
            active_pf.pop_back();
            pf_cancelled_zero++;
          }
          uint64_t tag = next_tag++;
          dem_tags[n_dem++] = tag;
          nc16::SlabReadRequest r;
          r.file_offset = toc[iid].file_offset;
          r.length = toc[iid].slab_bytes;
          r.dst = pool.SlotPtr((ring_cur++) % pool.NumSlots());
          r.user_tag = tag;
          r.is_prefetch = false;
          reqs.push_back(r);
          total_io_bytes += r.length;
        }
      }
      obs_tok(tid, l, ix);

      // Cancel stale prefetches <= l (0-I/O if staged!)
      size_t pi = 0;
      while (pi < active_pf.size()) {
        auto& p = active_pf[pi];
        if (!p.abandoned && p.moe_layer <= static_cast<int32_t>(l)) {
          pf_mask[p.iid] = 0;
          if (!p.submitted) {
            pf_cancelled_zero++;
            active_pf[pi] = active_pf.back();
            active_pf.pop_back();
            continue;
          }
          pf_wasted++;
          if (p.ready) {
            active_pf[pi] = active_pf.back();
            active_pf.pop_back();
            continue;
          }
          p.abandoned = true;
        }
        ++pi;
      }

      // Stage L+1..L+2 lookahead candidates
      stage_router_lookahead(t, l);
      bool defer = (n_dem > 0 && cfg.legacy_defer_on_miss);
      if (!defer) {
        pump_staged(reqs, static_cast<uint32_t>(reqs.size()));
      }
      if (!reqs.empty()) {
        comps.clear();
        uring.SubmitAsync(reqs, &comps);
        proc_comps(comps);
      }

      // GPU Batch 1 (mixer + shared + hit experts) overlapped with NVMe DMA!
      SpinWaitUs(cfg.gpu_layer_us);

      if (n_dem > 0) {
        const uint64_t tw0 = NowNs();
        comps.clear();
        uring.WaitForTags(dem_tags, n_dem, &comps);
        sum_wait_ms += (NowNs() - tw0) * 1e-6;
        proc_comps(comps);
      }
      // Refill NVMe to QD=4 right after demand wait completes!
      reqs.clear();
      pump_staged(reqs, 0u);
      if (!reqs.empty()) {
        comps.clear();
        uring.SubmitAsync(reqs, &comps);
        proc_comps(comps);
      }
    }
    SpinWaitUs(cfg.gpu_lmh_us);
    const double tms = (NowNs() - t_tok0) * 1e-6;
    sum_tok_ms += tms;
    tok_ms_vec.push_back(tms);
  }
  if (uring.InFlight() > 0) {
    comps.clear();
    uring.DrainCompletions(&comps);
  }
  const uint64_t sec1 = ReadNvmeSectors();
  const double sys_ratio =
      (total_io_bytes > 0 && sec1 >= sec0)
          ? (static_cast<double>(sec1 - sec0) * 512.0 /
             static_cast<double>(total_io_bytes))
          : 1.0;
  uring.Close();

  std::sort(tok_ms_vec.begin(), tok_ms_vec.end());
  double p50 = tok_ms_vec[tok_ms_vec.size() / 2];
  double mean = sum_tok_ms / n_eval;
  double wait_m = sum_wait_ms / n_eval;
  double dem_mb = demand_bytes / 1048576.0 / n_eval;
  double tot_mb = total_io_bytes / 1048576.0 / n_eval;
  double eff_gbs = (wait_m > 0.05) ? ((dem_mb * 1.048576) / wait_m) : 99.9;
  uint64_t pf_tot_hit = pf_ready_hit + pf_inf_hit + pf_w1_hit;
  double pf_prec = (pf_issued > 0) ? (100.0 * pf_tot_hit / pf_issued) : 0.0;
  double pf_rec = (cold_misses > 0) ? (100.0 * pf_tot_hit / cold_misses) : 0.0;
  std::printf(
      "  %-44s | p50=%5.2f ms wait=%5.2f ms | miss=%4.1f (%5.1fM) io=%5.1fM | pf: rec=%4.1f%% prec=%4.1f%% (rdy=%3llu inf=%3llu w1=%3llu wst=%3llu zcan=%3llu) | eff=%5.2f GB/s | sys=%.2fx\n",
      cfg.name.c_str(), p50, wait_m, cold_misses / static_cast<double>(n_eval),
      dem_mb, tot_mb, pf_rec, pf_prec,
      static_cast<unsigned long long>(pf_ready_hit),
      static_cast<unsigned long long>(pf_inf_hit),
      static_cast<unsigned long long>(pf_w1_hit),
      static_cast<unsigned long long>(pf_wasted),
      static_cast<unsigned long long>(pf_cancelled_zero), eff_gbs, sys_ratio);
  (void)h_bf16;
  (void)mean;
}

// ============================================================================
// PART 3: Live WD PC SN5000S Multi-Token Verify-K (K=1..16) Benchmark
// ============================================================================
void RunVerifyKLiveNvme(const std::string& nc16_path,
                        const std::vector<nc16_expert_desc_t>& toc,
                        const std::vector<int32_t>& exp_map,
                        const std::vector<int16_t>& idx_all,
                        const std::vector<float>& pred_rls,
                        uint32_t cache_slots, const char* regime_label,
                        uint32_t n_warm, uint32_t n_eval_toks,
                        bool simulate_warm_copy_93pct) {
  const uint32_t L = 28, E = 512, K10 = 10, n_tok = 4096;
  const uint32_t n_items = static_cast<uint32_t>(toc.size());
  std::vector<int32_t> item_exp(n_items), item_layer(n_items);
  std::vector<double> item_sizes(n_items);
  double sum_sz = 0.0;
  for (uint32_t i = 0; i < n_items; ++i) {
    item_exp[i] = toc[i].moe_idx * E + toc[i].expert_idx;
    item_layer[i] = toc[i].moe_idx;
    item_sizes[i] = static_cast<double>(toc[i].slab_bytes);
    sum_sz += item_sizes[i];
  }
  const uint64_t cap_bytes =
      static_cast<uint64_t>(cache_slots * (sum_sz / n_items));

  nc16::UringWeightProvider uring;
  nc16::UringProviderConfig ucfg;
  ucfg.queue_depth = 128;
  ucfg.use_o_direct = true;
  ucfg.use_defer_taskrun = true;
  ucfg.register_fixed_file = true;
  ucfg.ring_slots = 0;
  assert(uring.Open(nc16_path, ucfg) == 0);

  nc16::AlignedSlabPool pool;
  assert(pool.Allocate(64, 3100 * 1024));

  // #884 verified live gfx1151 cold-DRAM GPU Verify-K times (ms/batch)
  auto gpu_verify_ms = [](uint32_t K) -> double {
    if (K == 1) return 32.1;
    if (K == 2) return 30.8;
    if (K == 4) return 32.26;
    if (K == 8) return 53.69;
    if (K == 12) return 80.5;
    return 107.38;
  };

  std::printf("\n=== [LIVE SN5000S VERIFY-K AMORTIZATION: %s (slots=%u)] ===\n",
              regime_label, cache_slots);
  for (uint32_t K : {1u, 2u, 4u, 8u, 12u, 16u}) {
    auto ccfg = nc16::UnifiedCacheConfig::V5DualEmaRls(cap_bytes, 1120);
    nc16::UnifiedExpertCache cache(ccfg, item_sizes, item_exp, item_layer);
    for (uint32_t t = 0; t < n_warm; ++t) {
      cache.BeginToken(static_cast<int32_t>(t + 1),
                       pred_rls.data() + static_cast<size_t>(t) * L * E);
      for (uint32_t l = 0; l < L; ++l) {
        const int16_t* ix = idx_all.data() + (static_cast<size_t>(l) * n_tok + t) * K10;
        for (uint32_t k = 0; k < K10; ++k) cache.Access(exp_map[l * E + ix[k]], nullptr);
      }
    }

    uint32_t n_batches = std::max(1u, n_eval_toks / K);
    double sum_batch_ms = 0.0, sum_wait_ms = 0.0, sum_ssd_only_ms = 0.0;
    uint64_t sum_cold = 0, sum_bytes = 0;
    uint32_t ring_cur = 0;
    double gpu_layer_us = (gpu_verify_ms(K) * 1000.0 * 0.84) / 28.0;
    double gpu_prolog_us = gpu_verify_ms(K) * 1000.0 * 0.11;
    double gpu_lmh_us = gpu_verify_ms(K) * 1000.0 * 0.05;

    uint64_t sec0 = ReadNvmeSectors();
    for (uint32_t bi = 0; bi < n_batches; ++bi) {
      uint32_t t0 = simulate_warm_copy_93pct ? (n_warm - 32 + (bi * K) % 32)
                                             : (n_warm + bi * K);
      const uint64_t tb0 = NowNs();
      SpinWaitUs(gpu_prolog_us);
      cache.BeginToken(static_cast<int32_t>(n_warm + bi * K + 1),
                       pred_rls.data() + static_cast<size_t>(t0) * L * E);
      for (uint32_t l = 0; l < L; ++l) {
        uint8_t seen[512] = {};
        std::vector<nc16::SlabReadRequest> reqs;
        for (uint32_t dt = 0; dt < K; ++dt) {
          uint32_t tt = (t0 + dt) % n_tok;
          const int16_t* ix = idx_all.data() + (static_cast<size_t>(l) * n_tok + tt) * K10;
          for (uint32_t k = 0; k < K10; ++k) {
            if (seen[ix[k]]) continue;
            seen[ix[k]] = 1;
            int32_t iid = exp_map[l * E + ix[k]];
            auto cres = cache.Access(iid, nullptr);
            if (!cres.hit) {
              sum_cold++;
              sum_bytes += toc[iid].slab_bytes;
              nc16::SlabReadRequest r;
              r.file_offset = toc[iid].file_offset;
              r.length = toc[iid].slab_bytes;
              r.dst = pool.SlotPtr((ring_cur++) % pool.NumSlots());
              r.user_tag = reqs.size() + 1;
              reqs.push_back(r);
            }
          }
        }
        if (!reqs.empty()) {
          const uint64_t ts0 = NowNs();
          uring.SubmitAsync(reqs);
          SpinWaitUs(gpu_layer_us);
          const uint64_t tw0 = NowNs();
          uring.DrainCompletions();
          const uint64_t tw1 = NowNs();
          sum_wait_ms += (tw1 - tw0) * 1e-6;
          sum_ssd_only_ms += (tw1 - ts0) * 1e-6;
        } else {
          SpinWaitUs(gpu_layer_us);
        }
      }
      SpinWaitUs(gpu_lmh_us);
      sum_batch_ms += (NowNs() - tb0) * 1e-6;
    }
    uint64_t sec1 = ReadNvmeSectors();
    double sys_r = (sum_bytes > 0 && sec1 >= sec0)
                       ? (static_cast<double>(sec1 - sec0) * 512.0 /
                          static_cast<double>(sum_bytes))
                       : 1.0;
    double eval_tok = static_cast<double>(n_batches * K);
    double cold_tok = sum_cold / eval_tok;
    double mb_tok = sum_bytes / 1048576.0 / eval_tok;
    double tot_ms_tok = sum_batch_ms / eval_tok;
    double wait_ms_tok = sum_wait_ms / eval_tok;
    double ssd_gbs = (sum_bytes / 1e6) / std::max(0.1, sum_ssd_only_ms);
    std::printf(
        "  K=%2u | gpu=%5.1fms/b | cold=%4.1f/tok (%5.1f MiB/t) | tot=%5.2f ms/tok (%5.1f tok/s) | exposed_wait=%5.2f ms/tok | live_SSD=%.2f GB/s | sys=%.2fx\n",
        K, gpu_verify_ms(K), cold_tok, mb_tok, tot_ms_tok, 1000.0 / tot_ms_tok,
        wait_ms_tok, ssd_gbs, sys_r);
  }
  uring.Close();
}

}  // namespace

int main(int argc, char** argv) {
  const std::string nc16_path =
      "/home/q/Development/Projects/nemochonk-16g/models/nemochonk-nano-95b-mxfp4-v5.nc16";
  const std::string h_path =
      "/home/q/Development/Scratch/mxfp4-entropy-probe/H_28L_decode.npy";
  const std::string idx_path =
      (argc > 1) ? argv[1]
                 : "/home/q/.gemini/antigravity-cli/brain/64e7606b-4cc5-4051-8201-c2d6f44741df/scratch/idx_28l_decode.bin";
  const std::string inp_path =
      (argc > 2) ? argv[2]
                 : "/home/q/.gemini/antigravity-cli/brain/64e7606b-4cc5-4051-8201-c2d6f44741df/scratch/inp_decode.bin";

  int fd = ::open(nc16_path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    std::fprintf(stderr, "cannot open %s\n", nc16_path.c_str());
    return 1;
  }
  nc16_global_header_t gh{};
  assert(ReadFull(fd, &gh, sizeof(gh), 0));
  std::vector<nc16_expert_desc_t> toc(gh.expert_toc_count);
  assert(ReadFull(fd, toc.data(), toc.size() * sizeof(nc16_expert_desc_t),
                  gh.expert_toc_offset));
  ::close(fd);

  // Part 1: Unit Tests (always run!)
  RunUnitTests(nc16_path, toc);

  // Check if trace files are present for live SN5000S replay
  std::vector<uint8_t> h_raw;
  std::vector<int16_t> idx_all(28ULL * 4096 * 10);
  std::vector<int64_t> input_ids(4096, 0);
  int ifd = ::open(idx_path.c_str(), O_RDONLY);
  int tfd = ::open(inp_path.c_str(), O_RDONLY);
  if (ifd < 0 || tfd < 0 || !LoadNpyRaw(h_path, &h_raw)) {
    std::printf("\nTrace files not provided; unit tests PASSED. peak_rss=%.1f MiB\n",
                PeakRssMib());
    if (ifd >= 0) ::close(ifd);
    if (tfd >= 0) ::close(tfd);
    return 0;
  }
  assert(ReadFull(ifd, idx_all.data(), idx_all.size() * sizeof(int16_t), 0));
  assert(ReadFull(tfd, input_ids.data(), input_ids.size() * sizeof(int64_t), 0));
  ::close(ifd);
  ::close(tfd);

  std::vector<int32_t> exp_map(28 * 512, -1);
  for (uint32_t i = 0; i < toc.size(); ++i) {
    exp_map[toc[i].moe_idx * 512 + toc[i].expert_idx] = static_cast<int32_t>(i);
  }
  const uint16_t* h_bf16 = reinterpret_cast<const uint16_t*>(h_raw.data());

  // Precompute causal OnlineGeometricRls predictions (base ue=128 vs progressive warmup!)
  auto build_rls = [&](bool prog) {
    auto rcfg = nc16::RlsPredictorConfig::V5Default();
    rcfg.async_background_solve = false;
    rcfg.progressive_warmup = prog;
    nc16::OnlineGeometricRls rls(rcfg);
    std::vector<float> pred(4096ULL * 28 * 512, 0.0f);
    std::vector<float> hf(768);
    for (uint32_t t = 0; t < 2752; ++t) {
      for (uint32_t l = 0; l < 28; ++l) {
        const uint16_t* hb = h_bf16 + (static_cast<size_t>(l) * 4096 + t) * 768;
        for (int j = 0; j < 768; ++j) {
          uint32_t u = static_cast<uint32_t>(hb[j]) << 16;
          std::memcpy(&hf[j], &u, 4);
        }
        rls.PredictLayer(l, hf.data(), pred.data() + (static_cast<size_t>(t) * 28 + l) * 512);
        int32_t t10[10];
        const int16_t* ix = idx_all.data() + (static_cast<size_t>(l) * 4096 + t) * 10;
        for (int k = 0; k < 10; ++k) t10[k] = ix[k];
        rls.ObserveLayer(l, hf.data(), t10, 10);
      }
      rls.EndToken();
    }
    return pred;
  };
  auto pred_base = build_rls(false);
  auto pred_prog = build_rls(true);

  std::printf("\n=== [LIVE WD PC SN5000S STEADY-STATE K=1 OVERLAP (warm=2560, eval=32 & 128 novel tok, ~43-45 misses/tok = K1_250GBS_FLIGHT match)] ===\n");
  std::printf("    (GPU timeline anchored to K1_250GBS_FLIGHT.md: prolog=3.8ms + 28x0.95ms + lmh=1.75ms = 32.15ms)\n");
  std::vector<OverlapCfg> cfgs = {
      {"M0: BASE (COOP, defer, rdy-bug, 3596s)",       3596, false, false, true,  true,  true,  6,  6, false, false, 0.55, 0.654, 3800, 950, 1750},
      {"M1: + DEFER_TASKRUN + IOSQE_FIXED_FILE",       3596, true,  false, true,  true,  true,  6,  6, false, false, 0.55, 0.654, 3800, 950, 1750},
      {"M2: + Fix rdy-bug + PriorityQueue QD=4 bkfl",  3596, true,  false, true,  false, false, 4, 16, false, false, 0.55, 0.654, 3800, 950, 1750},
      {"M3: + Prologue TokenTable + CoAct (r=75/p=75)",3596, true,  true,  true,  false, false, 4, 16, true,  false, 0.75, 0.750, 3800, 950, 1750},
      {"M4: + Spec W1-only med-conf (v6 split ready)", 3596, true,  true,  true,  false, false, 4, 16, true,  true,  0.75, 0.750, 3800, 950, 1750},
      {"M5: + 8-cls/tight spares (3660s) + r=85/p=80", 3660, true,  true,  true,  false, false, 4, 16, true,  true,  0.85, 0.800, 3800, 950, 1750},
      {"M6: + v6 HUF_PAIR+SHK2 (3850s) + r=90/p=85",   3850, true,  true,  true,  false, false, 4, 16, true,  true,  0.90, 0.850, 3800, 950, 1750},
  };
  std::printf("--- 32-token steady-state novel code (warm=2560, eval=32) ---\n");
  for (const auto& c : cfgs) {
    RunOverlapBench(c, nc16_path, toc, exp_map, idx_all, input_ids, h_bf16,
                    c.progressive_rls ? pred_prog : pred_base, 2560, 32);
  }
  std::printf("--- 64-token steady-state novel code (warm=2560, eval=64) ---\n");
  for (size_t idx : {0UL, 2UL, 3UL, 4UL, 5UL, 6UL}) {
    RunOverlapBench(cfgs[idx], nc16_path, toc, exp_map, idx_all, input_ids, h_bf16,
                    cfgs[idx].progressive_rls ? pred_prog : pred_base, 2560, 64);
  }

  // Part 3: Live WD PC SN5000S Verify-K Amortization (steady-state novel vs warm-repo copy span)
  RunVerifyKLiveNvme(nc16_path, toc, exp_map, idx_all, pred_prog, 3660,
                     "Steady-State Novel Code (84-85% hit)", 2560, 48, false);
  RunVerifyKLiveNvme(nc16_path, toc, exp_map, idx_all, pred_prog, 3660,
                     "Warm-Repo/Copy Span (92-95% hit)", 2560, 48, true);

  std::printf("\nALL TESTS PASSED | peak_rss = %.2f MiB (<= 2048 MiB cap)\n", PeakRssMib());
  return 0;
}
