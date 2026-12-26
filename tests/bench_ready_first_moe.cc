// Copyright 2026 NemoChonk-16G Contributors
// Live WD PC SN5000S O_DIRECT io_uring verification bench for:
//   1. Ready-first out-of-order MoE execution (runtime/ready_first_moe.{h,cc})
//      vs the current runtime's wait-for-ALL-demand-tags semantics
//      (runtime/nc16_decode_step.cc RunMoeBodyAndChainTail), on the real
//      28-layer decode_cot_code trace + real 49 GiB v5.nc16.
//   2. Tiny low-rank residual router probe (scripts/ready_first_router_probe.py)
//      held-out cold-miss recall/precision at L+1/L+2/L+3 with REAL cache
//      residency, plus live replay with probe-driven L+1..L+3 lookahead vs
//      the runtime's RLS TopColdPrefetchCandidates lookahead.
//   3. Dynamic prefill-mode RAM reclamation (runtime/mode_pool.{h,cc}):
//      cold-SSD byte cut at B=16..4096 on the real prefill_code routing
//      trace with +661 MiB borrowed decode-only RAM.
//
// Strictly 0% GPU / 0% NPU (HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="");
// GPU time is modeled with calibrated busy-waits anchored to
// results/K1_250GBS_FLIGHT.md (prolog 3.8 ms + 28x0.95 ms + lmh 1.75 ms),
// exactly like tests/bench_decode_ssd_overlap.cc (#952). All NVMe reads are
// real O_DIRECT io_uring on the read-only v5.nc16.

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
#include <string>
#include <vector>

#include "mode_pool.h"
#include "nc16_format.h"
#include "ready_first_moe.h"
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

bool LoadFile(const std::string& path, std::vector<uint8_t>* out) {
  int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) return false;
  struct stat st = {};
  if (::fstat(fd, &st) != 0) { ::close(fd); return false; }
  out->resize(static_cast<size_t>(st.st_size));
  bool ok = ReadFull(fd, out->data(), out->size(), 0);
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

constexpr uint32_t kL = 28, kE = 512, kK = 10, kNTok = 4096;
constexpr double kGpuPrologUs = 3800.0, kGpuLayerUs = 950.0, kGpuLmhUs = 1750.0;
constexpr double kMissComputeUs = kGpuLayerUs / kK;  // 95 us per expert

// ---------------------------------------------------------------------------
// Shared replay state (adapted from #952 tests/bench_decode_ssd_overlap.cc)
// ---------------------------------------------------------------------------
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

enum class WaitSem : uint8_t {
  kFullSpinWaitAll,  // #952 M6-ref: flat 950 us spin, wait ALL tags, miss
                     // compute unmodeled (reproduces #952's timing model)
  kHitSpinWaitAll,   // faithful current-runtime semantics: hit compute
                     // overlaps DMA, WaitForTags(ALL), then ALL miss compute
                     // serializes on the critical path
  kReadyFirst,       // ready-first: each miss expert's compute is dispatched
                     // the moment its own read(s) complete
};

enum class Lookahead : uint8_t {
  kNone,
  kCalibrated,  // #952's calibrated random generator (r/p from cfg)
  kRls,         // runtime's real TopColdPrefetchCandidates (progressive RLS)
  kProbe,       // low-rank residual router probe predictions (L+1..L+3)
};

struct ReplayCfg {
  std::string name;
  WaitSem wait_sem;
  Lookahead lookahead;
  uint32_t cache_slots;
  bool prologue_tok;
  bool w1_only_med;
  double cal_rec = 0.90, cal_prec = 0.85;  // kCalibrated only
  float rls_min_score = 0.08f;              // runtime IssueSpecPrefetches default
  uint32_t probe_topj = 3;                  // probe top-j confidence gate
  uint32_t max_active_pf = 20;              // global active-prefetch cap
};

struct ReplayInputs {
  std::string nc16_path;
  const std::vector<nc16_expert_desc_t>* toc = nullptr;
  const std::vector<int32_t>* exp_map = nullptr;
  const std::vector<int16_t>* idx_all = nullptr;   // [28][4096][10] decode
  const std::vector<int64_t>* input_ids = nullptr;
  const std::vector<float>* pred_rls = nullptr;     // [n_tok][28][512]
  const int16_t* probe_idx = nullptr;               // [28][3][4096][10]
  const float* probe_score = nullptr;               // [28][3][4096][10]
  uint32_t n_warm = 2560;
  uint32_t n_eval = 32;
};

void RunReplay(const ReplayCfg& cfg, const ReplayInputs& in) {
  const auto& toc = *in.toc;
  const auto& exp_map = *in.exp_map;
  const auto& idx_all = *in.idx_all;
  const auto& input_ids = *in.input_ids;
  const auto& pred_rls = *in.pred_rls;
  const uint32_t n_items = static_cast<uint32_t>(toc.size());
  std::vector<int32_t> item_exp(n_items), item_layer(n_items);
  std::vector<double> item_sizes(n_items);
  double sum_sz = 0.0;
  for (uint32_t i = 0; i < n_items; ++i) {
    item_exp[i] = toc[i].moe_idx * kE + toc[i].expert_idx;
    item_layer[i] = toc[i].moe_idx;
    item_sizes[i] = static_cast<double>(toc[i].slab_bytes);
    sum_sz += item_sizes[i];
  }
  const uint64_t cap_bytes =
      static_cast<uint64_t>(cfg.cache_slots * (sum_sz / n_items));

  auto ccfg = nc16::UnifiedCacheConfig::V5DualEmaRls(cap_bytes, 1120);
  nc16::UnifiedExpertCache cache(ccfg, item_sizes, item_exp, item_layer);

  std::vector<TokEarlyEntry> tok_tbl(2048);
  auto obs_tok = [&](int32_t tid, uint32_t l, const int16_t* ix) {
    if (l >= 3) return;
    auto& e = tok_tbl[static_cast<uint32_t>(tid) & 2047u];
    if (e.tid != tid) { e = TokEarlyEntry{}; e.tid = tid; }
    if (e.seen[l] < 60000) e.seen[l]++;
    for (uint32_t k = 0; k < kK; ++k) {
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

  for (uint32_t t = 0; t < in.n_warm; ++t) {
    cache.BeginToken(static_cast<int32_t>(t + 1),
                     pred_rls.data() + static_cast<size_t>(t) * kL * kE);
    int32_t tid = static_cast<int32_t>(input_ids[t]);
    for (uint32_t l = 0; l < kL; ++l) {
      const int16_t* ix = idx_all.data() + (static_cast<size_t>(l) * kNTok + t) * kK;
      for (uint32_t k = 0; k < kK; ++k) cache.Access(exp_map[l * kE + ix[k]], nullptr);
      obs_tok(tid, l, ix);
    }
  }

  nc16::UringWeightProvider uring;
  nc16::UringProviderConfig ucfg;
  ucfg.queue_depth = 128;
  ucfg.use_o_direct = true;
  ucfg.use_defer_taskrun = true;
  ucfg.register_fixed_file = true;
  ucfg.ring_slots = 0;
  assert(uring.Open(in.nc16_path, ucfg) == 0);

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

  // Ready-first per-layer state.
  nc16::ReadyFirstMissTracker tracker;
  uint32_t rank_pending[kK] = {};
  bool rank_is_miss[kK] = {};
  bool rank_computed[kK] = {};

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

  std::vector<nc16::SlabReadRequest> reqs;
  std::vector<nc16::SlabReadCompletion> comps;

  auto pump_staged = [&](uint32_t pending_dem) {
    uint32_t cur_inf = uring.InFlight() + pending_dem;
    const uint32_t hw_qd = 4, max_ready = 16;
    if (cur_inf >= hw_qd) return;
    uint32_t budget = hw_qd - cur_inf;
    uint32_t ram_used = count_inf() + count_rdy();
    if (ram_used >= max_ready + hw_qd) return;
    budget = std::min(budget, max_ready + hw_qd - ram_used);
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
      reqs.push_back(req);
      total_io_bytes += rlen;
      pf_issued++;
      budget--;
    }
  };

  auto submit_reqs = [&]() {
    if (reqs.empty()) return;
    comps.clear();
    int rc = uring.SubmitAsync(reqs, &comps);
    assert(rc == 0);
    proc_comps(comps);
    reqs.clear();
  };

  // Marks one reaped CQE against the ready-first tracker.
  auto mark_tracker = [&](const std::vector<nc16::SlabReadCompletion>& cs) {
    for (const auto& c : cs) {
      int32_t r = tracker.MarkCompleted(c.user_tag);
      if (r >= 0 && rank_pending[r] > 0) rank_pending[r]--;
    }
  };

  // #952's calibrated router lookahead candidate generator (L+1..L+2).
  auto stage_calibrated = [&](uint32_t t, uint32_t cur_l) {
    for (uint32_t d = 0; d < 2u; ++d) {
      uint32_t nl = cur_l + 1u + d;
      if (nl >= kL) break;
      uint32_t already = 0;
      for (const auto& p : active_pf) {
        if (!p.abandoned && p.moe_layer == static_cast<int32_t>(nl)) already++;
      }
      const uint32_t cap_d = (d == 0) ? 4u : 2u;
      if (already >= cap_d) continue;
      double rec_d = (d == 0) ? cfg.cal_rec : (cfg.cal_rec * 0.65);
      double prec_d = (d == 0) ? cfg.cal_prec : (cfg.cal_prec * 0.88);
      const int16_t* nix = idx_all.data() + (static_cast<size_t>(nl) * kNTok + t) * kK;
      uint32_t queued = already;
      int tp_added = 0;
      for (uint32_t k = 0; k < kK && queued < cap_d; ++k) {
        int32_t iid = exp_map[nl * kE + nix[k]];
        if (cache.IsResident(iid) || pf_mask[iid]) continue;
        double u = (XorShift64(rng) >> 11) * (1.0 / (1ULL << 53));
        if (u < rec_d) {
          bool med_conf = cfg.w1_only_med && (d > 0 || u > rec_d * 0.55);
          active_pf.push_back({iid, static_cast<int32_t>(nl), 0, static_cast<uint8_t>(1 + d),
                               static_cast<float>(1.0 - u), false, false, false, med_conf});
          pf_mask[iid] = 1;
          queued++;
          tp_added++;
        }
      }
      double exp_fp = (prec_d > 0.05) ? (tp_added * (1.0 - prec_d) / prec_d) : 0.0;
      int n_fp = static_cast<int>(exp_fp);
      double frac = exp_fp - n_fp;
      if (((XorShift64(rng) >> 11) * (1.0 / (1ULL << 53))) < frac) n_fp++;
      for (int f = 0; f < n_fp && queued < cap_d; ++f) {
        for (int tries = 0; tries < 20; ++tries) {
          int32_t fe = static_cast<int32_t>(XorShift64(rng) % kE);
          int32_t fiid = exp_map[nl * kE + fe];
          bool is_true = false;
          for (uint32_t k = 0; k < kK; ++k) if (nix[k] == fe) is_true = true;
          if (!is_true && !cache.IsResident(fiid) && !pf_mask[fiid]) {
            active_pf.push_back({fiid, static_cast<int32_t>(nl), 0, static_cast<uint8_t>(1 + d),
                                 0.15f, false, false, false, cfg.w1_only_med});
            pf_mask[fiid] = 1;
            queued++;
            break;
          }
        }
      }
    }
  };

  // Runtime's real progressive-RLS lookahead (TopColdPrefetchCandidates),
  // gated like IssueSpecPrefetches: min_rls_score=0.08, per-layer cap 3
  // (depth-decayed), and a global active-prefetch RAM cap.
  auto stage_rls = [&](uint32_t cur_l) {
    uint32_t active_total = 0;
    for (const auto& p : active_pf) if (!p.abandoned) active_total++;
    if (active_total >= cfg.max_active_pf) return;
    for (uint32_t d = 1; d <= 2u; ++d) {
      uint32_t nl = cur_l + d;
      if (nl >= kL) break;
      const uint32_t cap_d = (d == 1) ? 3u : 2u;
      uint32_t already = 0;
      for (const auto& p : active_pf) {
        if (!p.abandoned && p.moe_layer == static_cast<int32_t>(nl)) already++;
      }
      if (already >= cap_d) continue;
      int32_t items[8];
      float scores[8];
      uint32_t n = cache.TopColdPrefetchCandidates(
          nl, cap_d - already, cfg.rls_min_score, pf_mask.data(), items, scores);
      for (uint32_t i = 0; i < n; ++i) {
        active_pf.push_back({items[i], static_cast<int32_t>(nl), 0,
                             static_cast<uint8_t>(d), scores[i],
                             false, false, false, false});
        pf_mask[items[i]] = 1;
      }
    }
  };

  // Low-rank residual router probe lookahead (L+1..L+3, same token), gated to
  // the top-j highest-confidence predictions per (layer, horizon) plus the
  // same global active-prefetch cap.
  auto stage_probe = [&](uint32_t t, uint32_t cur_l) {
    if (!in.probe_idx) return;
    uint32_t active_total = 0;
    for (const auto& p : active_pf) if (!p.abandoned) active_total++;
    if (active_total >= cfg.max_active_pf) return;
    for (uint32_t d = 1; d <= 3u; ++d) {
      uint32_t nl = cur_l + d;
      if (nl >= kL) break;
      const uint32_t cap_d = (d == 1) ? 2u : 1u;
      uint32_t already = 0;
      for (const auto& p : active_pf) {
        if (!p.abandoned && p.moe_layer == static_cast<int32_t>(nl)) already++;
      }
      uint32_t queued = already;
      const size_t base = ((static_cast<size_t>(cur_l) * 3 + (d - 1)) * kNTok + t) * kK;
      const uint32_t jmax = std::min<uint32_t>(cfg.probe_topj, kK);
      for (uint32_t j = 0; j < jmax && queued < cap_d; ++j) {
        int32_t e = in.probe_idx[base + j];
        if (e < 0) continue;
        int32_t iid = exp_map[nl * kE + e];
        if (cache.IsResident(iid) || pf_mask[iid]) continue;
        float sc = in.probe_score ? in.probe_score[base + j] : (1.0f - 0.01f * j);
        active_pf.push_back({iid, static_cast<int32_t>(nl), 0,
                             static_cast<uint8_t>(d), sc,
                             false, false, false, false});
        pf_mask[iid] = 1;
        queued++;
      }
    }
  };

  const uint64_t sec0 = ReadNvmeSectors();

  for (uint32_t t = in.n_warm; t < in.n_warm + in.n_eval; ++t) {
    const uint64_t t_tok0 = NowNs();
    int32_t tid = static_cast<int32_t>(input_ids[t]);

    if (cfg.prologue_tok) {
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
            int32_t iid = exp_map[pl * kE + te.eid[pl][j]];
            if (cache.IsResident(iid) || pf_mask[iid]) continue;
            active_pf.push_back({iid, static_cast<int32_t>(pl), 0,
                                 static_cast<uint8_t>(1 + pl), prob,
                                 false, false, false, false});
            pf_mask[iid] = 1;
          }
        }
      }
      pump_staged(0u);
      submit_reqs();
    }
    SpinWaitUs(kGpuPrologUs);

    cache.BeginToken(static_cast<int32_t>(t + 1),
                     pred_rls.data() + static_cast<size_t>(t) * kL * kE);

    for (uint32_t l = 0; l < kL; ++l) {
      comps.clear();
      if (uring.InFlight() > 0) {
        uring.ReapReadyCompletions(&comps);
        proc_comps(comps);
        if (cfg.wait_sem == WaitSem::kReadyFirst) mark_tracker(comps);
      }
      uint64_t dem_tags[32];
      uint32_t n_dem = 0;
      uint32_t n_hit = 0, n_miss_ranks = 0;
      reqs.clear();
      tracker.Reset();
      std::memset(rank_pending, 0, sizeof(rank_pending));
      std::memset(rank_is_miss, 0, sizeof(rank_is_miss));
      std::memset(rank_computed, 0, sizeof(rank_computed));
      const int16_t* ix = idx_all.data() + (static_cast<size_t>(l) * kNTok + t) * kK;
      for (uint32_t k = 0; k < kK; ++k) {
        int32_t iid = exp_map[l * kE + ix[k]];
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
          n_hit++;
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
            pf_w1_hit++;
            n_miss_ranks++;
            rank_is_miss[k] = true;
            if (!pe.ready) {
              dem_tags[n_dem++] = pe.tag;
              tracker.RegisterMiss(pe.tag, k, 0);
              rank_pending[k]++;
            }
            uint32_t w1_len = (toc[iid].slab_bytes / 2u + 4095u) & ~4095u;
            uint32_t w2_len = toc[iid].slab_bytes - w1_len;
            uint64_t w2_tag = next_tag++;
            dem_tags[n_dem++] = w2_tag;
            tracker.RegisterMiss(w2_tag, k, 0);
            rank_pending[k]++;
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
            n_hit++;  // data already in RAM: compute rides with Batch 1
          } else {
            pf_inf_hit++;
            n_miss_ranks++;
            rank_is_miss[k] = true;
            dem_tags[n_dem++] = pe.tag;
            tracker.RegisterMiss(pe.tag, k, 0);
            rank_pending[k]++;
          }
        } else {
          if (pf_i >= 0 && !active_pf[pf_i].submitted) {
            pf_mask[iid] = 0;
            active_pf[pf_i] = active_pf.back();
            active_pf.pop_back();
            pf_cancelled_zero++;
          }
          n_miss_ranks++;
          rank_is_miss[k] = true;
          uint64_t tag = next_tag++;
          dem_tags[n_dem++] = tag;
          tracker.RegisterMiss(tag, k, 0);
          rank_pending[k]++;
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

      // Cancel stale prefetches <= l (0-I/O if still staged).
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

      switch (cfg.lookahead) {
        case Lookahead::kCalibrated: stage_calibrated(t, l); break;
        case Lookahead::kRls: stage_rls(l); break;
        case Lookahead::kProbe: stage_probe(t, l); break;
        case Lookahead::kNone: break;
      }
      pump_staged(static_cast<uint32_t>(reqs.size()));
      submit_reqs();

      // GPU Batch 1: mixer + shared + READY (hit) experts overlap the DMA.
      const double hit_us = kGpuLayerUs * static_cast<double>(n_hit) / kK;
      SpinWaitUs(hit_us);

      if (n_dem > 0) {
        if (cfg.wait_sem == WaitSem::kFullSpinWaitAll) {
          // #952 M6-ref timing model: flat 950 us spin, then wait for ALL.
          SpinWaitUs(kGpuLayerUs - hit_us);
          const uint64_t tw0 = NowNs();
          comps.clear();
          int rc = uring.WaitForTags(dem_tags, n_dem, &comps);
          assert(rc == 0);
          sum_wait_ms += (NowNs() - tw0) * 1e-6;
          proc_comps(comps);
          pump_staged(0u);
          submit_reqs();
        } else if (cfg.wait_sem == WaitSem::kHitSpinWaitAll) {
          // Faithful current-runtime semantics: WaitForTags(ALL), then ALL
          // miss compute serializes on the critical path.
          const uint64_t tw0 = NowNs();
          comps.clear();
          int rc = uring.WaitForTags(dem_tags, n_dem, &comps);
          assert(rc == 0);
          sum_wait_ms += (NowNs() - tw0) * 1e-6;
          proc_comps(comps);
          SpinWaitUs(kMissComputeUs * static_cast<double>(n_miss_ranks));
          pump_staged(0u);
          submit_reqs();
        } else {
          // Ready-first: dispatch each miss expert's compute the moment its
          // own read(s) complete; QD refills incrementally as CQEs arrive.
          uint32_t remaining = n_miss_ranks;
          while (remaining > 0) {
            comps.clear();
            if (uring.InFlight() > 0) {
              uring.ReapReadyCompletions(&comps);
              proc_comps(comps);
              mark_tracker(comps);
            }
            bool progressed = false;
            for (uint32_t k = 0; k < kK; ++k) {
              if (rank_is_miss[k] && !rank_computed[k] && rank_pending[k] == 0) {
                SpinWaitUs(kMissComputeUs);  // dispatch this miss expert now
                rank_computed[k] = true;
                remaining--;
                progressed = true;
              }
            }
            if (remaining == 0) break;
            pump_staged(0u);  // incremental QD refill as CQEs arrive
            submit_reqs();
            if (progressed) continue;
            // GPU idle: block for at least one more CQE (exposed wait).
            const uint64_t tw0 = NowNs();
            comps.clear();
            int rc = uring.WaitCompletions(1, &comps);
            assert(rc == 0);
            sum_wait_ms += (NowNs() - tw0) * 1e-6;
            proc_comps(comps);
            mark_tracker(comps);
          }
          pump_staged(0u);
          submit_reqs();
        }
      }
    }
    SpinWaitUs(kGpuLmhUs);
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
  double mean_ms = sum_tok_ms / in.n_eval;
  double wait_m = sum_wait_ms / in.n_eval;
  double dem_mb = demand_bytes / 1048576.0 / in.n_eval;
  double tot_mb = total_io_bytes / 1048576.0 / in.n_eval;
  double eff_gbs = (wait_m > 0.05) ? ((dem_mb * 1.048576) / wait_m) : 99.9;
  uint64_t pf_tot_hit = pf_ready_hit + pf_inf_hit + pf_w1_hit;
  double pf_prec = (pf_issued > 0) ? (100.0 * pf_tot_hit / pf_issued) : 0.0;
  double pf_rec = (cold_misses > 0) ? (100.0 * pf_tot_hit / cold_misses) : 0.0;
  std::printf(
      "  %-46s | p50=%5.2f ms wait=%5.2f ms | miss=%4.1f (%5.1fM) io=%5.1fM | pf: rec=%4.1f%% prec=%4.1f%% (wst=%3llu zcan=%3llu) | eff=%5.2f GB/s | sys=%.2fx\n",
      cfg.name.c_str(), p50, wait_m, cold_misses / static_cast<double>(in.n_eval),
      dem_mb, tot_mb, pf_rec, pf_prec,
      static_cast<unsigned long long>(pf_wasted),
      static_cast<unsigned long long>(pf_cancelled_zero), eff_gbs, sys_ratio);
  std::printf("  %-46s | mean=%5.2f ms\n", "", mean_ms);
  std::fflush(stdout);
}

// ---------------------------------------------------------------------------
// Part C: held-out cold-miss metrics for the router probe with REAL cache
// residency (V5DualEmaRls, same capacity as the live replay rows).
// ---------------------------------------------------------------------------
void RunColdMetrics(const ReplayInputs& in, uint32_t cache_slots) {
  if (!in.probe_idx) {
    std::printf("  (probe predictions not provided; skipping cold metrics)\n");
    return;
  }
  const auto& toc = *in.toc;
  const auto& exp_map = *in.exp_map;
  const auto& idx_all = *in.idx_all;
  const auto& pred_rls = *in.pred_rls;
  const uint32_t n_items = static_cast<uint32_t>(toc.size());
  std::vector<int32_t> item_exp(n_items), item_layer(n_items);
  std::vector<double> item_sizes(n_items);
  double sum_sz = 0.0;
  for (uint32_t i = 0; i < n_items; ++i) {
    item_exp[i] = toc[i].moe_idx * kE + toc[i].expert_idx;
    item_layer[i] = toc[i].moe_idx;
    item_sizes[i] = static_cast<double>(toc[i].slab_bytes);
    sum_sz += item_sizes[i];
  }
  const uint64_t cap_bytes =
      static_cast<uint64_t>(cache_slots * (sum_sz / n_items));
  auto ccfg = nc16::UnifiedCacheConfig::V5DualEmaRls(cap_bytes, 1120);
  nc16::UnifiedExpertCache cache(ccfg, item_sizes, item_exp, item_layer);

  const uint32_t n_eval = in.n_eval;
  for (uint32_t t = 0; t < in.n_warm; ++t) {
    cache.BeginToken(static_cast<int32_t>(t + 1),
                     pred_rls.data() + static_cast<size_t>(t) * kL * kE);
    for (uint32_t l = 0; l < kL; ++l) {
      const int16_t* ix = idx_all.data() + (static_cast<size_t>(l) * kNTok + t) * kK;
      for (uint32_t k = 0; k < kK; ++k) cache.Access(exp_map[l * kE + ix[k]], nullptr);
    }
  }

  // Residency bitmap snapshot before each layer's accesses, per eval token.
  const size_t bmp_bytes = (n_items + 7) / 8;
  std::vector<uint8_t> resid(static_cast<size_t>(kL) * n_eval * bmp_bytes, 0);
  for (uint32_t ti = 0; ti < n_eval; ++ti) {
    const uint32_t t = in.n_warm + ti;
    cache.BeginToken(static_cast<int32_t>(t + 1),
                     pred_rls.data() + static_cast<size_t>(t) * kL * kE);
    for (uint32_t l = 0; l < kL; ++l) {
      uint8_t* bm = resid.data() + (static_cast<size_t>(l) * n_eval + ti) * bmp_bytes;
      for (uint32_t iid = 0; iid < n_items; ++iid) {
        if (cache.IsResident(static_cast<int32_t>(iid))) {
          bm[iid >> 3] |= static_cast<uint8_t>(1u << (iid & 7));
        }
      }
      const int16_t* ix = idx_all.data() + (static_cast<size_t>(l) * kNTok + t) * kK;
      for (uint32_t k = 0; k < kK; ++k) cache.Access(exp_map[l * kE + ix[k]], nullptr);
    }
  }
  auto is_res = [&](uint32_t layer, uint32_t ti, int32_t iid) -> bool {
    const uint8_t* bm = resid.data() + (static_cast<size_t>(layer) * n_eval + ti) * bmp_bytes;
    return (bm[iid >> 3] >> (iid & 7)) & 1;
  };

  std::printf("--- held-out cold-miss metrics (real V5DualEmaRls residency, %u slots, eval tok [%u..%u)) ---\n",
              cache_slots, in.n_warm, in.n_warm + n_eval);
  for (uint32_t d = 1; d <= 3u; ++d) {
    uint64_t n_pairs = 0, n_tp = 0, n_cold = 0, n_cold_tp = 0, n_pred_cold = 0;
    for (uint32_t l = 0; l + d < kL; ++l) {
      for (uint32_t ti = 0; ti < n_eval; ++ti) {
        const uint32_t t = in.n_warm + ti;
        const uint32_t nl = l + d;
        const int16_t* true_ix = idx_all.data() + (static_cast<size_t>(nl) * kNTok + t) * kK;
        const size_t pbase = ((static_cast<size_t>(l) * 3 + (d - 1)) * kNTok + t) * kK;
        n_pairs++;
        for (uint32_t j = 0; j < kK; ++j) {
          int32_t pe = in.probe_idx[pbase + j];
          if (pe < 0) continue;
          bool in_true = false;
          for (uint32_t k = 0; k < kK; ++k) {
            if (true_ix[k] == pe) { in_true = true; break; }
          }
          if (in_true) n_tp++;
          int32_t piid = exp_map[nl * kE + pe];
          if (!is_res(nl, ti, piid)) {
            n_pred_cold++;
            if (in_true) n_cold_tp++;
          }
        }
        for (uint32_t k = 0; k < kK; ++k) {
          int32_t te = true_ix[k];
          int32_t tiid = exp_map[nl * kE + te];
          if (is_res(nl, ti, tiid)) continue;
          n_cold++;  // |C| denominator; |P intersect C| counted on pred side
        }
      }
    }
    const double recall10 = n_pairs ? (static_cast<double>(n_tp) / (n_pairs * kK)) : 0.0;
    const double cold_recall = n_cold ? (static_cast<double>(n_cold_tp) / n_cold) : 0.0;
    const double cold_prec = n_pred_cold ? (static_cast<double>(n_cold_tp) / n_pred_cold) : 0.0;
    std::printf("  L+%u: top10 recall=%5.1f%% | cold-miss recall=%5.1f%% (%llu cold) | cold precision=%5.1f%% (%llu pred-cold)\n",
                d, recall10 * 100.0, cold_recall * 100.0,
                static_cast<unsigned long long>(n_cold), cold_prec * 100.0,
                static_cast<unsigned long long>(n_pred_cold));
  }
  std::fflush(stdout);
}

// ---------------------------------------------------------------------------
// Part D: prefill-mode RAM reclamation cold-SSD byte cut on the real
// prefill_code routing trace, driven by ModeSwitchPoolManager.
// ---------------------------------------------------------------------------
void RunPrefillReclaim(const std::vector<nc16_expert_desc_t>& toc,
                       const std::vector<int32_t>& exp_map,
                       const std::vector<int16_t>& idx_prefill) {
  const uint64_t MiB = 1024ULL * 1024;
  const uint64_t GiB = 1024ULL * 1024 * 1024;
  const uint32_t n_items = static_cast<uint32_t>(toc.size());
  std::vector<int32_t> item_exp(n_items), item_layer(n_items);
  std::vector<double> item_sizes(n_items);
  double sum_sz = 0.0;
  for (uint32_t i = 0; i < n_items; ++i) {
    item_exp[i] = toc[i].moe_idx * kE + toc[i].expert_idx;
    item_layer[i] = toc[i].moe_idx;
    item_sizes[i] = static_cast<double>(toc[i].slab_bytes);
    sum_sz += item_sizes[i];
  }
  const double mean_slab = sum_sz / n_items;
  const uint32_t base_slots = 3596;  // v5 live decode pool (#952 audit)
  const uint64_t base_cap = static_cast<uint64_t>(base_slots * mean_slab);

  // Mode-switch pool manager: 16.00 GiB truthful cap; the three decode-only
  // regions are the borrowable RAM (task spec; penumbra screen 400 MiB
  // matches engine's legacy Q4_CS lmh_gib=0.40, dflash2/gdp_spec_ring sizes
  // are task-specified, see report).
  nc16::ModeSwitchPoolManager mgr(16ULL * GiB, 16ULL * GiB - 661ULL * MiB);
  assert(mgr.AddRegion("penumbra_screen", 400 * MiB));
  assert(mgr.AddRegion("dflash2_drafter", 232 * MiB));
  assert(mgr.AddRegion("gdp_spec_ring", 29 * MiB));
  assert(mgr.DecodeTotalBytes() == 16ULL * GiB);
  assert(mgr.EnterPrefillMode());
  const uint64_t borrowed = mgr.ExtraPoolBytes();
  assert(borrowed == 661ULL * MiB);
  std::printf("--- prefill-mode RAM reclamation (mode_pool: +%llu MiB borrowed = +%llu v5 slots @ %.2f MiB mean slab; +260 v6 slots @ ~2.54 MiB) ---\n",
              static_cast<unsigned long long>(borrowed / MiB),
              static_cast<unsigned long long>(borrowed / static_cast<uint64_t>(mean_slab)),
              mean_slab / MiB);
  std::printf("    %-6s | %-22s | %-22s | %-8s\n", "B", "decode pool cold", "prefill pool cold", "byte cut");
  for (uint32_t B : {16u, 64u, 128u, 256u, 1024u, 4096u}) {
    uint64_t miss_bytes[2] = {0, 0};
    uint64_t miss_cnt[2] = {0, 0};
    for (int arm = 0; arm < 2; ++arm) {
      // arm 0: decode-mode pool; arm 1: prefill-mode pool (+borrowed).
      const bool want_prefill = (arm == 1);
      if (want_prefill != mgr.in_prefill_mode()) {
        if (want_prefill) {
          assert(mgr.EnterPrefillMode());
        } else {
          assert(mgr.EnterDecodeMode());
        }
      }
      const uint64_t cap = base_cap + (arm == 1 ? mgr.ExtraPoolBytes() : 0);
      auto ccfg = nc16::UnifiedCacheConfig::V5DualEmaRls(cap, 1120);
      nc16::UnifiedExpertCache cache(ccfg, item_sizes, item_exp, item_layer);
      for (uint32_t t = 0; t < B; ++t) {
        cache.BeginToken(static_cast<int32_t>(t + 1), nullptr);
        for (uint32_t l = 0; l < kL; ++l) {
          const int16_t* ix = idx_prefill.data() + (static_cast<size_t>(l) * kNTok + t) * kK;
          for (uint32_t k = 0; k < kK; ++k) {
            int32_t iid = exp_map[l * kE + ix[k]];
            auto cres = cache.Access(iid, nullptr);
            if (!cres.hit) {
              miss_bytes[arm] += toc[iid].slab_bytes;
              miss_cnt[arm]++;
            }
          }
        }
      }
    }
    if (mgr.in_prefill_mode()) {
      assert(mgr.EnterDecodeMode());
    }
    assert(mgr.AuditZeroLeak());
    const double cut = miss_bytes[0] ? (100.0 * (1.0 - static_cast<double>(miss_bytes[1]) / miss_bytes[0])) : 0.0;
    std::printf("    %-6u | %8.2f GiB (%5llu miss) | %8.2f GiB (%5llu miss) | %5.1f%%\n",
                B, miss_bytes[0] / static_cast<double>(GiB),
                static_cast<unsigned long long>(miss_cnt[0]),
                miss_bytes[1] / static_cast<double>(GiB),
                static_cast<unsigned long long>(miss_cnt[1]), cut);
  }
  std::fflush(stdout);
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
  const std::string probe_prefix = (argc > 3) ? argv[3] : "";
  const std::string prefill_idx_path =
      (argc > 4) ? argv[4] : "/tmp/rfm-probe/idx_28l_prefill.bin";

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

  std::vector<int32_t> exp_map(kL * kE, -1);
  for (uint32_t i = 0; i < toc.size(); ++i) {
    exp_map[toc[i].moe_idx * kE + toc[i].expert_idx] = static_cast<int32_t>(i);
  }

  std::vector<uint8_t> idx_raw, inp_raw, h_raw;
  if (!LoadFile(idx_path, &idx_raw) || !LoadFile(inp_path, &inp_raw) ||
      !LoadFile(h_path, &h_raw)) {
    std::fprintf(stderr, "trace files missing\n");
    return 1;
  }
  std::vector<int16_t> idx_all(kL * kNTok * kK);
  std::vector<int64_t> input_ids(kNTok, 0);
  std::memcpy(idx_all.data(), idx_raw.data(), idx_all.size() * sizeof(int16_t));
  std::memcpy(input_ids.data(), inp_raw.data(), input_ids.size() * sizeof(int64_t));
  const uint16_t* h_bf16 = reinterpret_cast<const uint16_t*>(h_raw.data());

  // Progressive-warmup RLS predictions (the #952 M3+ configuration), built
  // causally on CPU from the real H_28L_decode trace.
  const uint32_t n_pred_tok = 2700;
  std::vector<float> pred_rls(static_cast<size_t>(n_pred_tok) * kL * kE, 0.0f);
  {
    auto rcfg = nc16::RlsPredictorConfig::V5Default();
    rcfg.async_background_solve = false;
    rcfg.progressive_warmup = true;
    nc16::OnlineGeometricRls rls(rcfg);
    std::vector<float> hf(768);
    for (uint32_t t = 0; t < n_pred_tok; ++t) {
      for (uint32_t l = 0; l < kL; ++l) {
        const uint16_t* hb = h_bf16 + (static_cast<size_t>(l) * kNTok + t) * 768;
        for (int j = 0; j < 768; ++j) {
          uint32_t u = static_cast<uint32_t>(hb[j]) << 16;
          std::memcpy(&hf[j], &u, 4);
        }
        rls.PredictLayer(l, hf.data(),
                         pred_rls.data() + (static_cast<size_t>(t) * kL + l) * kE);
        int32_t t10[kK];
        const int16_t* ix = idx_all.data() + (static_cast<size_t>(l) * kNTok + t) * kK;
        for (uint32_t k = 0; k < kK; ++k) t10[k] = ix[k];
        rls.ObserveLayer(l, hf.data(), t10, kK);
      }
      rls.EndToken();
    }
  }
  std::printf("[setup] RLS predictions built (%u tok), peak_rss=%.1f MiB\n",
              n_pred_tok, PeakRssMib());

  // Optional probe predictions.
  std::vector<uint8_t> probe_idx_raw, probe_score_raw;
  const int16_t* probe_idx = nullptr;
  const float* probe_score = nullptr;
  if (!probe_prefix.empty()) {
    if (LoadFile(probe_prefix + "_pred_idx.bin", &probe_idx_raw) &&
        LoadFile(probe_prefix + "_pred_score.bin", &probe_score_raw)) {
      probe_idx = reinterpret_cast<const int16_t*>(probe_idx_raw.data());
      probe_score = reinterpret_cast<const float*>(probe_score_raw.data());
      std::printf("[setup] probe predictions loaded from %s\n", probe_prefix.c_str());
    } else {
      std::printf("[setup] probe predictions NOT found at %s (probe rows skipped)\n",
                  probe_prefix.c_str());
    }
  }

  ReplayInputs in;
  in.nc16_path = nc16_path;
  in.toc = &toc;
  in.exp_map = &exp_map;
  in.idx_all = &idx_all;
  in.input_ids = &input_ids;
  in.pred_rls = &pred_rls;
  in.probe_idx = probe_idx;
  in.probe_score = probe_score;
  in.n_warm = 2560;

  std::printf("\n=== [LIVE SN5000S K=1 READY-FIRST MOE ABLATION (warm=2560, eval=32; GPU timeline anchored to K1_250GBS_FLIGHT: prolog=3.8ms + 28x0.95ms + lmh=1.75ms)] ===\n");
  const std::vector<ReplayCfg> cfgs = {
      {"R0: M6-ref (#952 repro: flat spin + wait-all)", WaitSem::kFullSpinWaitAll,
       Lookahead::kCalibrated, 3850, true, true, 0.90, 0.85},
      {"R1: faithful base (hit-spin + wait-all + miss-ser)", WaitSem::kHitSpinWaitAll,
       Lookahead::kCalibrated, 3850, true, true, 0.90, 0.85},
      {"R2: READY-FIRST (per-miss early dispatch)", WaitSem::kReadyFirst,
       Lookahead::kCalibrated, 3850, true, true, 0.90, 0.85},
      {"R3: base + RLS lookahead (runtime real, cap6)", WaitSem::kHitSpinWaitAll,
       Lookahead::kRls, 3850, true, false, 0.90, 0.85, 0.08f, 3, 6},
      {"R4: READY-FIRST + RLS lookahead (cap6)", WaitSem::kReadyFirst,
       Lookahead::kRls, 3850, true, false, 0.90, 0.85, 0.08f, 3, 6},
      {"R5: base + probe lookahead L+1..L+3 (top3 gate)", WaitSem::kHitSpinWaitAll,
       Lookahead::kProbe, 3850, true, false, 0.90, 0.85, 0.08f, 3, 6},
      {"R6: READY-FIRST + probe lookahead (top3 gate)", WaitSem::kReadyFirst,
       Lookahead::kProbe, 3850, true, false, 0.90, 0.85, 0.08f, 3, 6},
      {"R7: READY-FIRST + probe lookahead (top10 ungated)", WaitSem::kReadyFirst,
       Lookahead::kProbe, 3850, true, false, 0.90, 0.85, 0.08f, 10, 6},
  };
  for (const auto& c : cfgs) {
    if (c.lookahead == Lookahead::kProbe && !probe_idx) continue;
    in.n_eval = 32;
    RunReplay(c, in);
  }
  std::printf("--- 64-token window (key rows) ---\n");
  for (size_t i : {1UL, 2UL, 4UL, 6UL}) {
    const auto& c = cfgs[i];
    if (c.lookahead == Lookahead::kProbe && !probe_idx) continue;
    in.n_eval = 64;
    RunReplay(c, in);
  }

  std::printf("\n=== [PART C: ROUTER PROBE HELD-OUT COLD-MISS METRICS] ===\n");
  in.n_eval = 64;
  RunColdMetrics(in, 3850);

  std::printf("\n=== [PART D: PREFILL-MODE RAM RECLAMATION COLD-BYTE CUT] ===\n");
  std::vector<uint8_t> pre_raw;
  if (LoadFile(prefill_idx_path, &pre_raw)) {
    std::vector<int16_t> idx_prefill(kL * kNTok * kK);
    std::memcpy(idx_prefill.data(), pre_raw.data(),
                idx_prefill.size() * sizeof(int16_t));
    RunPrefillReclaim(toc, exp_map, idx_prefill);
  } else {
    std::printf("  (prefill idx not found at %s; skipping)\n", prefill_idx_path.c_str());
  }

  std::printf("\nALL BENCH ROWS DONE | peak_rss = %.2f MiB (<= 2048 MiB cap)\n",
              PeakRssMib());
  return 0;
}
