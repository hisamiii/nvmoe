// Blueprint B1/B3/B5 trace-replay bench (spec e10d16e,
// results/SPEC_2026_MOE_NVME_FRONTIER.md secs 6.2, 6.3, 8):
// finite-horizon next-use eviction (H-OPT 2612.35846), draft-ahead NVMe
// prefetch into the K=1 bus slack, and n=2..4 continuous-batching scheduling,
// replayed on the REAL 28-layer NemoChonk-Nano-95B-A7B routing traces
// (routing_28L_decode.npz / routing_28L_prefill.npz) with the exact
// v5.nc16 slab TOC. Strictly CPU-only: 0% GPU, 0% NPU, no model-file writes.
//
// Part 0 calibrates the harness against the published baseline
// (results/DECODE_SSD_OVERLAP.md sec 3): Belady OPT 91.59% / 66.2 MiB/t and
// V5DualEmaRls 83.72% / 127.8 MiB/t at 3,596 slots on eval2k [2048..4096).
//
// usage:
//   bench_hopt_replay [--trace decode|prefill] [--slots 3596,3650,4000]
//                     [--part calib|hopt|all] [--pred-cache DIR]

#include <fcntl.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "hopt_cache.h"
#include "nc16_format.h"
#include "rls_cache.h"
#include "swarm_batch_sched.h"

namespace {

constexpr uint32_t kL = 28;
constexpr uint32_t kE = 512;
constexpr uint32_t kK = 10;
constexpr uint32_t kTok = 4096;
constexpr uint32_t kReqPerTok = kL * kK;  // 280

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
  if (::fstat(fd, &st) != 0) { ::close(fd); return false; }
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
    if (!ReadFull(fd, h4, 4, 8)) { ::close(fd); return false; }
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

bool LoadRawFile(const std::string& path, void* dst, size_t n) {
  int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) return false;
  bool ok = ReadFull(fd, dst, n, 0);
  ::close(fd);
  return ok;
}

double PeakRssMib() {
  struct rusage ru {};
  getrusage(RUSAGE_SELF, &ru);
  return static_cast<double>(ru.ru_maxrss) / 1024.0;
}

struct TraceData {
  std::vector<nc16_expert_desc_t> toc;
  std::vector<int32_t> exp_map;   // [layer*512+expert] -> item id
  std::vector<int32_t> item_exp;
  std::vector<int32_t> item_layer;
  std::vector<double> item_sizes;
  std::vector<int16_t> idx;        // [l][t][k]
  std::vector<int64_t> input_ids;
  std::vector<uint8_t> h_raw;     // bf16 [l][t][768]
  std::vector<float> pred_flat;   // causal RLS preds, flat ue=128 (published protocol)
  std::vector<float> pred_prog;   // causal RLS preds, current V5Default (prog warmup)
  double mean_sz = 0.0;
};

// Causal OnlineGeometricRls predictions over the full trace (V5Default,
// ue=128, async off), identical to the DECODE_SSD_OVERLAP.md baseline
// pipeline. prog=false reproduces the pre-c84813d flat ue=128 pipeline that
// produced the published 83.72% live-base row; prog=true is the current
// V5Default (progressive warmup solves at 16/48/96). Cached to disk (raw
// fp32) to avoid recompute across runs.
bool ComputeRlsPreds(const TraceData& tr, const std::string& cache_path,
                     bool prog, std::vector<float>* out) {
  const size_t n_pred = static_cast<size_t>(kTok) * kL * kE;
  out->assign(n_pred, 0.0f);
  if (!cache_path.empty()) {
    int fd = ::open(cache_path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd >= 0) {
      bool ok = ReadFull(fd, out->data(), n_pred * sizeof(float), 0);
      ::close(fd);
      if (ok) {
        std::printf("  [pred cache hit] %s\n", cache_path.c_str());
        return true;
      }
    }
  }
  auto rcfg = nc16::RlsPredictorConfig::V5Default();
  rcfg.async_background_solve = false;
  rcfg.progressive_warmup = prog;
  nc16::OnlineGeometricRls rls(rcfg);
  const uint16_t* h_bf16 = reinterpret_cast<const uint16_t*>(tr.h_raw.data());
  std::vector<float> h_f32(768);
  std::printf("  computing causal RLS preds (ue=128) over %u tokens...\n", kTok);
  for (uint32_t t = 0; t < kTok; ++t) {
    for (uint32_t l = 0; l < kL; ++l) {
      const uint16_t* hb = h_bf16 + (static_cast<size_t>(l) * kTok + t) * 768;
      for (int j = 0; j < 768; ++j) {
        uint32_t u = static_cast<uint32_t>(hb[j]) << 16;
        std::memcpy(&h_f32[j], &u, 4);
      }
      rls.PredictLayer(l, h_f32.data(),
                       out->data() + (static_cast<size_t>(t) * kL + l) * kE);
      int32_t t10[kK];
      const int16_t* ix = tr.idx.data() + (static_cast<size_t>(l) * kTok + t) * kK;
      for (uint32_t k = 0; k < kK; ++k) t10[k] = ix[k];
      rls.ObserveLayer(l, h_f32.data(), t10, kK);
    }
    rls.EndToken();
  }
  if (!cache_path.empty()) {
    int fd = ::open(cache_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd >= 0) {
      size_t done = 0;
      const uint8_t* p = reinterpret_cast<const uint8_t*>(out->data());
      while (done < n_pred * sizeof(float)) {
        ssize_t w = ::write(fd, p + done, n_pred * sizeof(float) - done);
        if (w <= 0) break;
        done += static_cast<size_t>(w);
      }
      ::close(fd);
    }
  }
  return true;
}

bool LoadTrace(const std::string& trace, const std::string& model_path,
               const std::string& bin_dir, const std::string& pred_dir,
               TraceData* tr) {
  int fd = ::open(model_path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) { std::fprintf(stderr, "cannot open %s\n", model_path.c_str()); return false; }
  nc16_global_header_t gh{};
  if (!ReadFull(fd, &gh, sizeof(gh), 0)) { ::close(fd); return false; }
  tr->toc.resize(gh.expert_toc_count);
  if (!ReadFull(fd, tr->toc.data(), tr->toc.size() * sizeof(nc16_expert_desc_t),
                gh.expert_toc_offset)) { ::close(fd); return false; }
  ::close(fd);

  const uint32_t n_items = static_cast<uint32_t>(tr->toc.size());
  tr->exp_map.assign(kL * kE, -1);
  tr->item_exp.resize(n_items);
  tr->item_layer.resize(n_items);
  tr->item_sizes.resize(n_items);
  double sum_sz = 0.0;
  for (uint32_t i = 0; i < n_items; ++i) {
    tr->exp_map[tr->toc[i].moe_idx * kE + tr->toc[i].expert_idx] = static_cast<int32_t>(i);
    tr->item_exp[i] = tr->toc[i].moe_idx * kE + tr->toc[i].expert_idx;
    tr->item_layer[i] = tr->toc[i].moe_idx;
    tr->item_sizes[i] = static_cast<double>(tr->toc[i].slab_bytes);
    sum_sz += tr->item_sizes[i];
  }
  tr->mean_sz = sum_sz / n_items;

  tr->idx.resize(static_cast<size_t>(kL) * kTok * kK);
  tr->input_ids.resize(kTok);
  const std::string idx_path = bin_dir + "/idx_28l_" + trace + ".bin";
  const std::string inp_path = bin_dir + "/inp_" + trace + ".bin";
  if (!LoadRawFile(idx_path, tr->idx.data(), tr->idx.size() * sizeof(int16_t)) ||
      !LoadRawFile(inp_path, tr->input_ids.data(), kTok * sizeof(int64_t))) {
    std::fprintf(stderr, "cannot load trace bins %s / %s\n", idx_path.c_str(), inp_path.c_str());
    return false;
  }
  const std::string h_path =
      "/home/q/Development/Scratch/mxfp4-entropy-probe/H_28L_" + trace + ".npy";
  if (!LoadNpyRaw(h_path, &tr->h_raw)) {
    std::fprintf(stderr, "cannot load %s\n", h_path.c_str());
    return false;
  }
  if (!ComputeRlsPreds(*tr, pred_dir + "/pred_" + trace + "_flat.f32", false,
                       &tr->pred_flat)) return false;
  if (!ComputeRlsPreds(*tr, pred_dir + "/pred_" + trace + "_prog.f32", true,
                       &tr->pred_prog)) return false;
  return true;
}

// Flat request stream: items[t*280 + l*10 + k] (exact DECODE_SSD_OVERLAP
// baseline layout).
void BuildItems(const TraceData& tr, std::vector<int32_t>* items) {
  items->resize(static_cast<size_t>(kTok) * kReqPerTok);
  for (uint32_t t = 0; t < kTok; ++t) {
    for (uint32_t l = 0; l < kL; ++l) {
      const int16_t* ix = tr.idx.data() + (static_cast<size_t>(l) * kTok + t) * kK;
      for (uint32_t k = 0; k < kK; ++k) {
        (*items)[static_cast<size_t>(t) * kReqPerTok + l * kK + k] =
            tr.exp_map[l * kE + ix[k]];
      }
    }
  }
}

// next_use[i] over the flat stream (exact repo Belady baseline preprocess).
void BuildNextUse(const std::vector<int32_t>& items, int32_t n_items,
                  std::vector<int64_t>* next_use) {
  const int64_t n = static_cast<int64_t>(items.size());
  next_use->resize(items.size());
  std::vector<int64_t> last_seen(n_items, n + 1000000);
  for (int64_t i = n - 1; i >= 0; --i) {
    const int32_t x = items[i];
    (*next_use)[i] = last_seen[x];
    last_seen[x] = i;
  }
}

struct WinStats {
  double hr = 0.0;      // hit rate %
  double miss_tok = 0.0;
  double mib_tok = 0.0;
};

WinStats WindowStats(const std::vector<uint8_t>& miss,
                     const std::vector<int32_t>& items,
                     const std::vector<double>& sizes, int t0, int t1) {
  WinStats st;
  double mb = 0.0;
  uint64_t mc = 0;
  for (int64_t i = static_cast<int64_t>(t0) * kReqPerTok;
       i < static_cast<int64_t>(t1) * kReqPerTok; ++i) {
    if (miss[i]) { mc++; mb += sizes[items[i]]; }
  }
  const int nt = t1 - t0;
  st.hr = (1.0 - static_cast<double>(mc) / (nt * kReqPerTok)) * 100.0;
  st.miss_tok = static_cast<double>(mc) / nt;
  st.mib_tok = mb / (1048576.0 * nt);
  return st;
}

void PrintWin(const char* name, const std::vector<uint8_t>& miss,
              const std::vector<int32_t>& items,
              const std::vector<double>& sizes) {
  const WinStats e2k = WindowStats(miss, items, sizes, 2048, 4096);
  const WinStats n128 = WindowStats(miss, items, sizes, 2048, 2176);
  const WinStats n32 = WindowStats(miss, items, sizes, 2048, 2080);
  const WinStats c32 = WindowStats(miss, items, sizes, 96, 128);
  // Projected SSD tok/s ceiling at peak 5.786 GB/s (spec sec 11 convention:
  // 5786 / MiB-per-tok; 83.72% -> 45.3, 91.59% -> 87.4) and sustained 5.2.
  std::printf("  %-46s | eval2k:%6.2f%% (%5.1fm %6.1fM) | nov128:%6.2f%% (%6.1fM) | nov32:%6.2f%% (%6.1fM) | cold96+32:%6.2f%% (%6.1fM) | cap %5.1f/%5.1f tok/s\n",
              name, e2k.hr, e2k.miss_tok, e2k.mib_tok, n128.hr, n128.mib_tok,
              n32.hr, n32.mib_tok, c32.hr, c32.mib_tok,
              5786.0 / std::max(0.01, e2k.mib_tok),
              5200.0 / std::max(0.01, e2k.mib_tok));
}

// Replay the flat stream through the standalone HoptCache (oracle modes).
void RunHoptStandalone(const char* name, const TraceData& tr,
                       const std::vector<int32_t>& items,
                       const std::vector<int64_t>& next_use, double cap_bytes,
                       nc16::HoptConfig cfg, const float* pred_base,
                       std::vector<uint8_t>* miss) {
  cfg.capacity_bytes = static_cast<uint64_t>(cap_bytes);
  nc16::HoptCache cache(cfg, tr.item_sizes, tr.item_exp, tr.item_layer);
  if (cfg.forecast == nc16::HoptForecastMode::kOracleTruncated) {
    cache.SetOracleStream(next_use.data(), static_cast<int64_t>(next_use.size()));
  }
  miss->assign(items.size(), 0);
  for (size_t i = 0; i < items.size(); ++i) {
    if (cfg.forecast != nc16::HoptForecastMode::kOracleTruncated) {
      const uint32_t t = static_cast<uint32_t>(i / kReqPerTok);
      if (i % kReqPerTok == 0) {
        cache.BeginToken(static_cast<int32_t>(t + 1),
                         pred_base + static_cast<size_t>(t) * kL * kE);
      }
    }
    const nc16::HoptAccessResult r = cache.Access(items[i]);
    (*miss)[i] = r.hit ? 0 : 1;
  }
  PrintWin(name, *miss, items, tr.item_sizes);
}

// Replay through the WIRED UnifiedExpertCache policy (production path).
void RunWired(const char* name, const TraceData& tr,
              const std::vector<int32_t>& items,
              const std::vector<int64_t>& next_use, double cap_bytes,
              nc16::UnifiedCacheConfig cfg, const float* pred_base,
              std::vector<uint8_t>* miss) {
  cfg.capacity_bytes = static_cast<uint64_t>(cap_bytes);
  nc16::UnifiedExpertCache cache(cfg, tr.item_sizes, tr.item_exp, tr.item_layer);
  if (cfg.policy == nc16::EvictionPolicy::kHoptNextUse &&
      cfg.hopt_forecast == nc16::HoptForecastMode::kOracleTruncated) {
    cache.SetHoptOracleStream(next_use.data(),
                              static_cast<int64_t>(next_use.size()));
  }
  miss->assign(items.size(), 0);
  for (size_t i = 0; i < items.size(); ++i) {
    const uint32_t t = static_cast<uint32_t>(i / kReqPerTok);
    if (i % kReqPerTok == 0) {
      cache.BeginToken(static_cast<int32_t>(t + 1),
                       pred_base + static_cast<size_t>(t) * kL * kE);
    }
    const nc16::CacheAccessResult r = cache.Access(items[i], nullptr);
    (*miss)[i] = r.hit ? 0 : 1;
  }
  PrintWin(name, *miss, items, tr.item_sizes);
  if (cfg.policy == nc16::EvictionPolicy::kHoptNextUse) {
    std::printf("      (wired hopt: bypasses=%llu evictions=%llu)\n",
                static_cast<unsigned long long>(cache.Stats().hopt_bypasses),
                static_cast<unsigned long long>(cache.Stats().evictions));
  }
}

struct SimSession {
  const TraceData* tr;
  uint32_t offset;
};

// B5 trace sim: n sessions round-robin over real 28L traces through one
// shared floor-protected pool. Union dedup: a missed item is counted once
// per round no matter how many sessions miss it (physical re-read after an
// intra-round eviction is not modeled; documented limitation).
void RunSwarmSim(const char* label, const std::vector<SimSession>& sessions,
                 uint32_t slots) {
  const uint32_t n = static_cast<uint32_t>(sessions.size());
  const TraceData& tr0 = *sessions[0].tr;
  const double cap = slots * tr0.mean_sz;
  nc16::SwarmConfig cfg;
  cfg.pool_capacity_bytes = static_cast<uint64_t>(cap);
  cfg.n_sessions = n;
  nc16::SwarmBatchScheduler sw(cfg, tr0.item_sizes, tr0.item_exp,
                               tr0.item_layer);
  const uint32_t WARM = 2048, EVAL = 2048;
  for (uint32_t t = 0; t < WARM; ++t) {
    for (uint32_t s = 0; s < n; ++s) {
      const TraceData& tr = *sessions[s].tr;
      const uint32_t tok = (sessions[s].offset + t) % kTok;
      for (uint32_t l = 0; l < kL; ++l) {
        const int16_t* ix = tr.idx.data() + (static_cast<size_t>(l) * kTok + tok) * kK;
        for (uint32_t k = 0; k < kK; ++k) {
          sw.Access(s, tr.exp_map[l * kE + ix[k]], t);
        }
      }
    }
  }
  std::vector<nc16::SwarmSessionStats> before(n);
  for (uint32_t s = 0; s < n; ++s) before[s] = sw.SessionStats(s);
  std::vector<uint8_t> round_seen(tr0.item_sizes.size(), 0);
  uint64_t union_bytes_total = 0;
  double total_time_s = 0.0;
  for (uint32_t t = WARM; t < WARM + EVAL; ++t) {
    uint64_t ub = 0;
    for (uint32_t s = 0; s < n; ++s) {
      const TraceData& tr = *sessions[s].tr;
      const uint32_t tok = (sessions[s].offset + t) % kTok;
      for (uint32_t l = 0; l < kL; ++l) {
        const int16_t* ix = tr.idx.data() + (static_cast<size_t>(l) * kTok + tok) * kK;
        for (uint32_t k = 0; k < kK; ++k) {
          const int32_t item = tr.exp_map[l * kE + ix[k]];
          if (!sw.Access(s, item, t) && !round_seen[item]) {
            round_seen[item] = 1;
            ub += static_cast<uint64_t>(tr.item_sizes[item]);
          }
        }
      }
    }
    for (size_t i = 0; i < round_seen.size(); ++i) round_seen[i] = 0;
    union_bytes_total += ub;
    const double gpu_s = n / cfg.gpu_tok_per_s;
    const double bus_s = static_cast<double>(ub) / cfg.bw_bytes_per_s;
    total_time_s += std::max(gpu_s, bus_s);
  }
  std::printf("  [B5 %-28s n=%u slots=%u] ", label, n, slots);
  double agg_mib_tok = static_cast<double>(union_bytes_total) /
                       (1048576.0 * EVAL * n);
  const double agg_tok_s = (EVAL * static_cast<double>(n)) / total_time_s;
  std::printf("agg_dedup=%6.1f MiB/tok agg=%6.1f tok/s | ", agg_mib_tok, agg_tok_s);
  for (uint32_t s = 0; s < n; ++s) {
    const nc16::SwarmSessionStats& a = sw.SessionStats(s);
    const uint64_t reqs = a.requests - before[s].requests;
    const uint64_t hits = a.hits - before[s].hits;
    const uint64_t mb = a.miss_bytes - before[s].miss_bytes;
    std::printf("s%u hit=%5.2f%% cold=%5.1fM ", s,
                100.0 * hits / std::max<uint64_t>(1, reqs),
                mb / (1048576.0 * EVAL));
  }
  std::printf("\n");
}


// ---------------------------------------------------------------------------
// Blueprint B3 sim: K=1 step timeline with a priority NVMe bus model.
// GPU anchors from results/K1_250GBS_FLIGHT.md via c84813d: prolog 3.8 ms,
// 28 MoE layers x 0.95 ms, lm_head 1.75 ms = 32.15 ms/step. Demand misses
// submit at layer start (tier 0); router-lookahead L+1 prefetch submits at
// layer l start for layer l+1 (tier 1, calibrated recall/precision sampling
// as in c84813d M6); B3 draft-ahead t+1 forecast submits at prolog start
// (tier 2, online TokenExpertTable, byte-budgeted, stale-cancelled when the
// draft is rejected). Bus: non-preemptive priority server on the measured
// QD-bandwidth curve; absolute timeline across tokens. Prefetch completions
// land in a 16-slot ready ring; demand for a ready or in-flight prefetched
// item is a hit (no duplicate bus bytes) and is then admitted to the cache.
// ---------------------------------------------------------------------------
struct BusReq {
  double submit_s = 0.0;
  int tier = 0;          // 0 demand, 1 router lookahead, 2 draft-ahead
  uint64_t bytes = 0;
  int layer = 0;
  int32_t item = -1;
  uint64_t epoch = 0;    // draft target token (tier 2)
  int orig_tier = 0;     // tier at submit (for useful-byte accounting)
};

struct ReadyEntry {
  int32_t item = -1;
  uint64_t bytes = 0;
  uint64_t epoch = 0;
  int tier = 1;
};

struct TokTblEntry {
  int32_t tid = -1;
  uint16_t cnt[kL][4] = {};
  uint16_t eid[kL][4] = {};
};

struct DraftSimStats {
  double exposed_wait_ms = 0.0;
  double step_ms = 0.0;
  uint64_t demand_bytes = 0;
  uint64_t tier1_bytes = 0;
  uint64_t tier2_bytes = 0;
  uint64_t tier2_useful_bytes = 0;
  uint64_t tier1_useful_bytes = 0;
  uint64_t wasted_bytes = 0;
  uint64_t zero_io_cancels = 0;
  uint64_t prefetch_hits = 0;
  uint64_t tokens = 0;
};

double BusBwForQ(size_t q) {
  if (q <= 1) return 3.45e9;
  if (q == 2) return 4.10e9;
  if (q <= 4) return 4.85e9;
  if (q <= 8) return 5.15e9;
  return 5.786e9;
}

void RunDraftSim(const char* label, const TraceData& tr, uint32_t slots,
                 uint32_t warm_toks, uint32_t eval_toks, double draft_accept,
                 double draft_budget_mib, bool enable_tier2, uint32_t seed,
                 DraftSimStats* st) {
  const double cap = slots * tr.mean_sz;
  auto ccfg = nc16::UnifiedCacheConfig::V5DualEmaRls(static_cast<uint64_t>(cap), 1120);
  nc16::UnifiedExpertCache cache(ccfg, tr.item_sizes, tr.item_exp, tr.item_layer);
  const float* pf = tr.pred_flat.data();

  std::vector<TokTblEntry> tok_tbl(4096);
  auto obs_tok = [&](int32_t tid, uint32_t l, const int16_t* ix) {
    auto& e = tok_tbl[static_cast<uint32_t>(tid) & 4095u];
    if (e.tid != tid) { e = TokTblEntry{}; e.tid = tid; }
    for (uint32_t k = 0; k < kK; ++k) {
      const uint16_t ex = static_cast<uint16_t>(ix[k]);
      int f = -1, mj = 0;
      for (int j = 0; j < 4; ++j) {
        if (e.cnt[l][j] > 0 && e.eid[l][j] == ex) { f = j; break; }
        if (e.cnt[l][j] < e.cnt[l][mj]) mj = j;
      }
      if (f >= 0) { if (e.cnt[l][f] < 60000) e.cnt[l][f]++; }
      else if (e.cnt[l][mj] <= 1) { e.eid[l][mj] = ex; e.cnt[l][mj] = 1; }
    }
  };

  for (uint32_t t = 0; t < warm_toks; ++t) {
    cache.BeginToken(static_cast<int32_t>(t + 1), pf + static_cast<size_t>(t) * kL * kE);
    const int32_t tid = static_cast<int32_t>(tr.input_ids[t]);
    for (uint32_t l = 0; l < kL; ++l) {
      const int16_t* ix = tr.idx.data() + (static_cast<size_t>(l) * kTok + t) * kK;
      for (uint32_t k = 0; k < kK; ++k) cache.Access(tr.exp_map[l * kE + ix[k]], nullptr);
      obs_tok(tid, l, ix);
    }
  }

  uint64_t rng = seed;
  auto draw01 = [&]() {
    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
    return (rng >> 11) * (1.0 / (1ULL << 53));
  };

  std::vector<BusReq> pending;
  std::vector<ReadyEntry> ring;
  double bus_free = 0.0;    // absolute seconds
  double tok_start = 0.0;   // absolute seconds
  const double kPrologS = 3.8e-3, kLayerS = 0.95e-3, kLmhS = 1.75e-3;
  const double kStepS = kPrologS + kL * kLayerS + kLmhS;  // 32.15 ms
  const uint64_t draft_budget = static_cast<uint64_t>(draft_budget_mib * 1048576.0);
  const double kRecall1 = 0.90, kPrec1 = 0.85;  // c84813d M6 calibration
  double demand_done[kL];   // per-token layer demand completion (absolute s)

  auto pick_best = [&]() -> int {
    int best = -1;
    for (size_t i = 0; i < pending.size(); ++i) {
      if (best < 0 || pending[i].tier < pending[best].tier ||
          (pending[i].tier == pending[best].tier &&
           pending[i].submit_s < pending[best].submit_s)) {
        best = static_cast<int>(i);
      }
    }
    return best;
  };
  auto run_one = [&]() -> bool {
    const int b = pick_best();
    if (b < 0) return false;
    const BusReq r = pending[b];
    pending.erase(pending.begin() + b);
    const double start = std::max(bus_free, r.submit_s);
    const double dur = static_cast<double>(r.bytes) / BusBwForQ(pending.size() + 1);
    bus_free = start + dur;
    if (r.tier == 0) {
      if (bus_free > demand_done[r.layer]) demand_done[r.layer] = bus_free;
    } else {
      if (ring.size() >= 16) {
        st->wasted_bytes += ring.front().bytes;  // never demanded
        ring.erase(ring.begin());
      }
      ring.push_back({r.item, r.bytes, r.epoch, r.orig_tier});
    }
    return true;
  };
  auto run_bus_until = [&](double T) {
    while (true) {
      int best = -1;
      for (size_t i = 0; i < pending.size(); ++i) {
        if (pending[i].submit_s > T) continue;
        if (best < 0 || pending[i].tier < pending[best].tier ||
            (pending[i].tier == pending[best].tier &&
             pending[i].submit_s < pending[best].submit_s)) {
          best = static_cast<int>(i);
        }
      }
      if (best < 0) break;
      if (std::max(bus_free, pending[best].submit_s) >= T) break;
      run_one();
    }
  };
  auto ring_find = [&](int32_t item) -> int {
    for (size_t i = 0; i < ring.size(); ++i)
      if (ring[i].item == item) return static_cast<int>(i);
    return -1;
  };
  auto pending_find = [&](int32_t item) -> int {
    for (size_t i = 0; i < pending.size(); ++i)
      if (pending[i].item == item) return static_cast<int>(i);
    return -1;
  };

  bool prev_rejected = false;
  uint64_t prev_epoch = 0;

  for (uint32_t t = warm_toks; t < warm_toks + eval_toks; ++t) {
    cache.BeginToken(static_cast<int32_t>(t + 1), pf + static_cast<size_t>(t) * kL * kE);
    for (uint32_t l = 0; l < kL; ++l) demand_done[l] = 0.0;
    const double step_t0 = tok_start;

    // --- prolog: discover previous draft fate, propose the next draft ---
    if (enable_tier2 && prev_rejected) {
      for (size_t i = 0; i < pending.size();) {
        if (pending[i].tier == 2 && pending[i].epoch == prev_epoch) {
          st->zero_io_cancels++;  // never submitted: 0 NVMe bytes
          pending.erase(pending.begin() + i);
        } else ++i;
      }
      for (size_t i = 0; i < ring.size();) {
        if (ring[i].tier == 2 && ring[i].epoch == prev_epoch) {
          st->wasted_bytes += ring[i].bytes;  // already read: wasted
          ring.erase(ring.begin() + i);
        } else ++i;
      }
    }
    for (size_t i = 0; i < ring.size();) {
      if (ring[i].epoch <= t) {  // targeted this or an earlier token, unused
        st->wasted_bytes += ring[i].bytes;
        ring.erase(ring.begin() + i);
      } else ++i;
    }
    bool cur_rejected = false;
    const uint64_t cur_epoch = t + 1;
    if (enable_tier2 && t + 1 < kTok) {
      cur_rejected = draw01() >= draft_accept;
      int32_t proposal_tid = static_cast<int32_t>(tr.input_ids[t + 1]);
      if (cur_rejected) proposal_tid = static_cast<int32_t>(draw01() * 100000.0);
      uint64_t staged_bytes = 0;
      const auto& te = tok_tbl[static_cast<uint32_t>(proposal_tid) & 4095u];
      if (te.tid == proposal_tid) {
        for (uint32_t l = 0; l < kL; ++l) {
          for (int j = 0; j < 4; ++j) {
            if (te.cnt[l][j] < 2) continue;
            const int32_t item = tr.exp_map[l * kE + te.eid[l][j]];
            if (item < 0 || cache.IsResident(item) || ring_find(item) >= 0 ||
                pending_find(item) >= 0) {
              continue;
            }
            const uint64_t b = static_cast<uint64_t>(tr.item_sizes[item]);
            if (staged_bytes + b > draft_budget) break;
            pending.push_back({tok_start, 2, b, static_cast<int>(l), item,
                               cur_epoch, 2});
            staged_bytes += b;
            st->tier2_bytes += b;
          }
        }
      }
    }
    run_bus_until(tok_start + kPrologS);
    double t_cur = tok_start + kPrologS;

    // --- 28 MoE layers ---
    for (uint32_t l = 0; l < kL; ++l) {
      const int16_t* ix = tr.idx.data() + (static_cast<size_t>(l) * kTok + t) * kK;
      for (uint32_t k = 0; k < kK; ++k) {
        const int32_t item = tr.exp_map[l * kE + ix[k]];
        if (cache.IsResident(item)) {
          cache.Access(item, nullptr);
          continue;
        }
        const int ri = ring_find(item);
        if (ri >= 0) {
          if (ring[ri].tier == 2) st->tier2_useful_bytes += ring[ri].bytes;
          else st->tier1_useful_bytes += ring[ri].bytes;
          st->prefetch_hits++;
          ring.erase(ring.begin() + ri);
          cache.Access(item, nullptr);
          continue;
        }
        const int pi = pending_find(item);
        if (pi >= 0 && pending[pi].tier > 0) {
          // in-flight prefetch: demand raises its priority (no duplicate I/O)
          if (pending[pi].orig_tier == 2) st->tier2_useful_bytes += pending[pi].bytes;
          else st->tier1_useful_bytes += pending[pi].bytes;
          st->prefetch_hits++;
          pending[pi].tier = 0;
          pending[pi].layer = static_cast<int>(l);
          cache.Access(item, nullptr);
          continue;
        }
        const uint64_t b = static_cast<uint64_t>(tr.item_sizes[item]);
        pending.push_back({t_cur, 0, b, static_cast<int>(l), item, 0, 0});
        st->demand_bytes += b;
        cache.Access(item, nullptr);
      }
      // tier-1 router lookahead for layer l+1 (calibrated sampling)
      if (l + 1 < kL) {
        const int16_t* nix = tr.idx.data() + (static_cast<size_t>(l + 1) * kTok + t) * kK;
        int staged_n = 0;
        for (uint32_t k = 0; k < kK && staged_n < 4; ++k) {
          const int32_t item = tr.exp_map[(l + 1) * kE + nix[k]];
          if (cache.IsResident(item) || ring_find(item) >= 0 ||
              pending_find(item) >= 0) {
            continue;
          }
          if (draw01() < kRecall1) {
            const uint64_t b = static_cast<uint64_t>(tr.item_sizes[item]);
            pending.push_back({t_cur, 1, b, static_cast<int>(l + 1), item, 0, 1});
            st->tier1_bytes += b;
            staged_n++;
          }
        }
        const int n_fp = static_cast<int>(staged_n * (1.0 - kPrec1) / kPrec1);
        for (int f = 0; f < n_fp && staged_n < 4; ++f) {
          for (int tries = 0; tries < 20; ++tries) {
            const uint32_t fe = static_cast<uint32_t>(draw01() * kE) % kE;
            const int32_t item = tr.exp_map[(l + 1) * kE + fe];
            bool is_true = false;
            for (uint32_t k = 0; k < kK; ++k)
              if (nix[k] == static_cast<int16_t>(fe)) is_true = true;
            if (!is_true && !cache.IsResident(item) && ring_find(item) < 0 &&
                pending_find(item) < 0) {
              const uint64_t b = static_cast<uint64_t>(tr.item_sizes[item]);
              pending.push_back({t_cur, 1, b, static_cast<int>(l + 1), item, 0, 1});
              st->tier1_bytes += b;
              staged_n++;
              break;
            }
          }
        }
      }
      // GPU layer l runs [t_cur, t_cur+0.95ms]; MoE barrier on demand[l]
      run_bus_until(t_cur + kLayerS);
      while (true) {
        int outstanding = 0;
        for (const auto& r : pending)
          if (r.tier == 0 && r.layer == static_cast<int>(l)) outstanding++;
        if (outstanding == 0) break;
        if (!run_one()) break;
      }
      t_cur = std::max(t_cur + kLayerS, demand_done[l]);
    }
    t_cur += kLmhS;
    tok_start = t_cur;
    st->step_ms += (tok_start - step_t0) * 1000.0;
    st->exposed_wait_ms += ((tok_start - step_t0) - kStepS) * 1000.0;
    st->tokens++;
    const int32_t tid = static_cast<int32_t>(tr.input_ids[t]);
    for (uint32_t l = 0; l < kL; ++l) {
      const int16_t* ix = tr.idx.data() + (static_cast<size_t>(l) * kTok + t) * kK;
      obs_tok(tid, l, ix);
    }
    prev_rejected = cur_rejected;
    prev_epoch = cur_epoch;
  }
  const uint64_t nt = std::max<uint64_t>(1, st->tokens);
  std::printf("  [B3 %-28s] wait=%6.2f ms/tok step=%6.2f ms/tok demand=%5.1fM t1=%5.1fM t2=%5.1fM (useful %5.1fM, %4.1f%%) wasted=%5.1fM cancels=%llu pf_hits=%llu\n",
              label, st->exposed_wait_ms / nt, st->step_ms / nt,
              st->demand_bytes / 1048576.0 / nt,
              st->tier1_bytes / 1048576.0 / nt,
              st->tier2_bytes / 1048576.0 / nt,
              st->tier2_useful_bytes / 1048576.0 / nt,
              st->tier2_bytes ? 100.0 * st->tier2_useful_bytes / st->tier2_bytes : 0.0,
              st->wasted_bytes / 1048576.0 / nt,
              (unsigned long long)st->zero_io_cancels,
              (unsigned long long)st->prefetch_hits);
}

}  // namespace

int main(int argc, char** argv) {
  std::string trace = "decode";
  std::string trace2;
  std::string slots_arg = "3596,3650,4000";
  std::string part = "all";
  std::string bin_dir = "/tmp/hopt_replay";
  std::string pred_dir = "/tmp/hopt_replay";
  std::string model_path =
      "/home/q/Development/Projects/nemochonk-16g/models/nemochonk-nano-95b-mxfp4-v5.nc16";
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--trace" && i + 1 < argc) trace = argv[++i];
    else if (a == "--trace2" && i + 1 < argc) trace2 = argv[++i];
    else if (a == "--slots" && i + 1 < argc) slots_arg = argv[++i];
    else if (a == "--part" && i + 1 < argc) part = argv[++i];
    else if (a == "--bin-dir" && i + 1 < argc) bin_dir = argv[++i];
    else if (a == "--pred-dir" && i + 1 < argc) pred_dir = argv[++i];
    else if (a == "--model" && i + 1 < argc) model_path = argv[++i];
  }
  std::vector<uint32_t> slots_list;
  {
    size_t pos = 0;
    while (pos <= slots_arg.size()) {
      const size_t comma = slots_arg.find(',', pos);
      slots_list.push_back(static_cast<uint32_t>(
          std::stoul(slots_arg.substr(pos, comma - pos))));
      if (comma == std::string::npos) break;
      pos = comma + 1;
    }
  }

  TraceData tr;
  std::printf("=== [load trace=%s model=%s] ===\n", trace.c_str(), model_path.c_str());
  if (!LoadTrace(trace, model_path, bin_dir, pred_dir, &tr)) return 1;
  std::printf("  toc items=%zu mean_slab=%.4f MiB peak_rss=%.1f MiB\n",
              tr.toc.size(), tr.mean_sz / 1048576.0, PeakRssMib());

  std::vector<int32_t> items;
  BuildItems(tr, &items);
  std::vector<int64_t> next_use;
  BuildNextUse(items, static_cast<int32_t>(tr.toc.size()), &next_use);
  std::vector<uint8_t> miss;

  const bool do_calib = (part == "all" || part == "calib");
  const bool do_hopt = (part == "all" || part == "hopt");
  const bool do_swarm = (part == "all" || part == "swarm");
  const bool do_draft = (part == "all" || part == "draft");

  TraceData tr2;
  bool have_tr2 = false;
  if (do_swarm && !trace2.empty()) {
    std::printf("=== [load trace2=%s] ===\n", trace2.c_str());
    have_tr2 = LoadTrace(trace2, model_path, bin_dir, pred_dir, &tr2);
    if (!have_tr2) std::printf("  [warn] trace2 load failed; cross-repo sims skipped\n");
  }

  if (do_calib && trace == "decode") {
    std::printf("\n=== [part 0: calibration vs DECODE_SSD_OVERLAP.md sec 3 (3596 slots)] ===\n");
    const double cap3596 = 3596.0 * tr.mean_sz;
    nc16::HoptConfig ocfg;
    ocfg.forecast = nc16::HoptForecastMode::kOracleTruncated;
    ocfg.horizon = UINT32_MAX;
    ocfg.allow_bypass = true;
    ocfg.lru_tie_break = false;
    const float* pf = tr.pred_flat.data();
    RunHoptStandalone("Belady OPT (standalone, bypass, inf)", tr, items, next_use,
                      cap3596, ocfg, pf, &miss);
    ocfg.allow_bypass = false;
    RunHoptStandalone("Belady OPT (standalone, no bypass, inf)", tr, items, next_use,
                      cap3596, ocfg, pf, &miss);
    auto v5 = nc16::UnifiedCacheConfig::V5DualEmaRls(static_cast<uint64_t>(cap3596), 1120);
    RunWired("V5DualEmaRls flat ue=128 (published base)", tr, items, next_use,
             cap3596, v5, pf, &miss);
    RunWired("V5DualEmaRls prog-warmup (current default)", tr, items, next_use,
             cap3596, v5, tr.pred_prog.data(), &miss);
    std::printf("  [expect] Belady 91.59%% (66.2M) | V5DualEmaRls flat 83.72%% (127.8M)\n");
  }

  if (do_hopt) {
    for (uint32_t slots : slots_list) {
      const double cap = slots * tr.mean_sz;
      std::printf("\n=== [part 1: B1 H-OPT sweep trace=%s slots=%u cap=%.2f GiB] ===\n",
                  trace.c_str(), slots, cap / 1073741824.0);
      // Upper-bound reference points at this capacity.
      nc16::HoptConfig ocfg;
      ocfg.forecast = nc16::HoptForecastMode::kOracleTruncated;
      ocfg.horizon = UINT32_MAX;
      ocfg.allow_bypass = true;
      ocfg.lru_tie_break = false;
      char name[128];
      std::snprintf(name, sizeof(name), "Belady OPT inf (oracle upper bound, %us)", slots);
      const float* pf = tr.pred_flat.data();
      RunHoptStandalone(name, tr, items, next_use, cap, ocfg, pf, &miss);
      auto v5 = nc16::UnifiedCacheConfig::V5DualEmaRls(static_cast<uint64_t>(cap), 1120);
      std::snprintf(name, sizeof(name), "V5DualEmaRls baseline (wired, %us)", slots);
      RunWired(name, tr, items, next_use, cap, v5, pf, &miss);

      // Oracle-truncated horizons H=1..8 (what a perfect H-token forecast
      // could capture; replay-only upper bound per horizon). Two key modes:
      // d*size (repo Belady rule) and d-only with LRU tie-break (fair
      // finite-H variant; horizon-capped distances tie en masse).
      for (uint32_t h = 1; h <= 8; ++h) {
        nc16::HoptConfig hc = ocfg;
        hc.horizon = h;
        std::snprintf(name, sizeof(name), "oracle-trunc H=%u d*size", h);
        RunHoptStandalone(name, tr, items, next_use, cap, hc, pf, &miss);
        hc.key_mode = nc16::HoptKeyMode::kDistanceOnly;
        std::snprintf(name, sizeof(name), "oracle-trunc H=%u d-only", h);
        RunHoptStandalone(name, tr, items, next_use, cap, hc, pf, &miss);
      }
      // Causal forecast modes through the WIRED production policy.
      for (uint32_t h = 1; h <= 8; ++h) {
        auto hc = nc16::UnifiedCacheConfig::V5HoptNextUse(
            static_cast<uint64_t>(cap), h, nc16::HoptForecastMode::kRlsGeometric);
        std::snprintf(name, sizeof(name), "wired kRlsGeom H=%u d*size", h);
        RunWired(name, tr, items, next_use, cap, hc, pf, &miss);
        hc.hopt_key_mode = nc16::HoptKeyMode::kDistanceOnly;
        std::snprintf(name, sizeof(name), "wired kRlsGeom H=%u d-only", h);
        RunWired(name, tr, items, next_use, cap, hc, pf, &miss);
      }
      for (uint32_t h : {4u, 8u}) {
        auto hc = nc16::UnifiedCacheConfig::V5HoptNextUse(
            static_cast<uint64_t>(cap), h, nc16::HoptForecastMode::kEmaBlend);
        hc.hopt_ema_blend = 0.5;
        std::snprintf(name, sizeof(name), "wired kEmaBlend w=0.5 H=%u d*size", h);
        RunWired(name, tr, items, next_use, cap, hc, pf, &miss);
        hc.hopt_key_mode = nc16::HoptKeyMode::kDistanceOnly;
        std::snprintf(name, sizeof(name), "wired kEmaBlend w=0.5 H=%u d-only", h);
        RunWired(name, tr, items, next_use, cap, hc, pf, &miss);
      }
      // Standalone cross-check of the causal forecast (tie-break differences
      // vs the wired heap are expected and reported honestly).
      for (uint32_t h : {4u}) {
        nc16::HoptConfig hc;
        hc.forecast = nc16::HoptForecastMode::kRlsGeometric;
        hc.horizon = h;
        hc.key_mode = nc16::HoptKeyMode::kDistanceOnly;
        std::snprintf(name, sizeof(name), "standalone kRlsGeom H=%u d-only", h);
        RunHoptStandalone(name, tr, items, next_use, cap, hc, pf, &miss);
      }
    }
  }

  if (do_swarm) {
    for (uint32_t slots : slots_list) {
      std::printf("\n=== [part 3: B5 n=1..4 continuous-batching sim trace=%s slots=%u] ===\n",
                  trace.c_str(), slots);
      const TraceData* A = &tr;
      const TraceData* B = have_tr2 ? &tr2 : nullptr;
      RunSwarmSim("single-session baseline", {{A, 0}}, slots);
      RunSwarmSim("same-stream x2 (dedup ub)", {{A, 0}, {A, 0}}, slots);
      RunSwarmSim("same-repo nearby x2", {{A, 0}, {A, 512}}, slots);
      RunSwarmSim("same-repo nearby x4",
                  {{A, 0}, {A, 512}, {A, 1024}, {A, 1536}}, slots);
      if (B) {
        RunSwarmSim("cross-repo x2", {{A, 0}, {B, 0}}, slots);
        RunSwarmSim("cross-repo x4",
                    {{A, 0}, {B, 0}, {A, 2048}, {B, 2048}}, slots);
      }
    }
  }

  if (do_draft) {
    for (uint32_t slots : slots_list) {
      std::printf("\n=== [part 4: B3 draft-ahead prefetch K=1 sim trace=%s slots=%u warm=2560 eval=64] ===\n",
                  trace.c_str(), slots);
      DraftSimStats base{}, d1{}, d2{};
      RunDraftSim("baseline t1-only (M6 r.90/p.85)", tr, slots, 2560, 64,
                  0.6564, 63.3, false, 42u, &base);
      RunDraftSim("b3 draft accept=0.656 (mtp-cal)", tr, slots, 2560, 64,
                  0.6564, 63.3, true, 42u, &d1);
      RunDraftSim("b3 draft perfect-accept ub", tr, slots, 2560, 64,
                  1.0, 63.3, true, 42u, &d2);
      std::printf("  [B3 delta] wait vs baseline: accept=0.656 %+6.2f ms/tok | perfect %+6.2f ms/tok\n",
                  d1.exposed_wait_ms / 64.0 - base.exposed_wait_ms / 64.0,
                  d2.exposed_wait_ms / 64.0 - base.exposed_wait_ms / 64.0);
    }
  }

  std::printf("\nDONE peak_rss=%.1f MiB (<= 2048 MiB cap)\n", PeakRssMib());
  return 0;
}
