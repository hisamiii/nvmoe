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
#include <chrono>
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
#include "topic_horizon.h"

namespace {

constexpr uint32_t kL = 28;
constexpr uint32_t kE = 512;
constexpr uint32_t kK = 10;
constexpr uint32_t kTok = 4096;
constexpr uint32_t kReqPerTok = kL * kK;  // 280
constexpr uint32_t kLatentDim = 768;

// Directory holding H_28L_<trace>.npy (bf16 [28][4096][768] MoE latents).
// Set from --h-dir; defaults to the probe tree the published traces live in.
std::string g_h_dir = "/home/q/Development/Scratch/mxfp4-entropy-probe";

double NowUsMain() {
  return std::chrono::duration<double, std::micro>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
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
  const std::string h_path = g_h_dir + "/H_28L_" + trace + ".npy";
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

// ---------------------------------------------------------------------------
// Forensic dissection of the Belady gap (feat/belady-cache-hacks step 2):
// replays Belady OPT (oracle, inf horizon) and the wired V5DualEmaRls
// baseline (flat ue=128 preds, published 83.72% protocol) over the full flat
// stream at a given slot count and measures, on the real trace:
//   (a) fraction of Dual-EMA+RLS evictions that are 1-hit wonders (no reuse
//       within 500 tokens) and how often the evicted item was Belady-resident
//       at eviction time (direct damage);
//   (b) reuse-distance CDF of false evictions (eval requests where
//       Dual-EMA+RLS misses but Belady hits), measured from Dual-EMA's last
//       eviction of that item;
//   (c) per-layer hit rate and mean resident slots, Dual-EMA vs Belady
//       (which layers waste slots, which are starved);
//   (d) eval-window miss decomposition (cold / both-miss / false-eviction)
//       and reuse-distance CDF of all eval requests vs gap requests.
// Residency is sampled at the START of every token (state carried over from
// the previous token); mid-token evictions are attributed to that token's
// start-of-token snapshot (documented approximation).
// ---------------------------------------------------------------------------
void RunForensics(const TraceData& tr, const std::vector<int32_t>& items,
                  const std::vector<int64_t>& next_use, uint32_t slots) {
  const double cap = slots * tr.mean_sz;
  const int64_t n_req = static_cast<int64_t>(items.size());
  const uint32_t n_items = static_cast<uint32_t>(tr.toc.size());
  const size_t n_bits = static_cast<size_t>(kTok) * n_items;
  std::vector<uint8_t> bel_res((n_bits + 7) / 8, 0), dual_res((n_bits + 7) / 8, 0);
  auto set_bit = [](std::vector<uint8_t>& b, size_t idx, bool v) {
    if (v) b[idx >> 3] |= static_cast<uint8_t>(1u << (idx & 7));
    else b[idx >> 3] &= static_cast<uint8_t>(~(1u << (idx & 7)));
  };
  auto get_bit = [](const std::vector<uint8_t>& b, size_t idx) -> int {
    return (b[idx >> 3] >> (idx & 7)) & 1;
  };

  std::vector<std::vector<int64_t>> acc_pos(n_items);
  for (int64_t i = 0; i < n_req; ++i) acc_pos[items[i]].push_back(i);

  // --- run A: belady opt (oracle inf, bypass) ---
  std::vector<uint8_t> miss_b(n_req, 0);
  {
    nc16::HoptConfig ocfg;
    ocfg.forecast = nc16::HoptForecastMode::kOracleTruncated;
    ocfg.horizon = UINT32_MAX;
    ocfg.allow_bypass = true;
    ocfg.lru_tie_break = false;
    ocfg.capacity_bytes = static_cast<uint64_t>(cap);
    nc16::HoptCache bc(ocfg, tr.item_sizes, tr.item_exp, tr.item_layer);
    bc.SetOracleStream(next_use.data(), n_req);
    for (int64_t i = 0; i < n_req; ++i) {
      if (i % kReqPerTok == 0) {
        const uint32_t t = static_cast<uint32_t>(i / kReqPerTok);
        for (uint32_t x = 0; x < n_items; ++x)
          set_bit(bel_res, static_cast<size_t>(t) * n_items + x, bc.IsResident(x));
      }
      miss_b[i] = bc.Access(items[i]).hit ? 0 : 1;
    }
  }
  // --- run B: wired V5DualEmaRls (flat ue=128, published baseline) ---
  std::vector<uint8_t> miss_d(n_req, 0);
  std::vector<std::pair<int64_t, int32_t>> d_ev;  // (req pos, item)
  {
    auto v5 = nc16::UnifiedCacheConfig::V5DualEmaRls(static_cast<uint64_t>(cap), 1120);
    nc16::UnifiedExpertCache dc(v5, tr.item_sizes, tr.item_exp, tr.item_layer);
    const float* pf = tr.pred_flat.data();
    std::vector<int32_t> ev_buf;
    for (int64_t i = 0; i < n_req; ++i) {
      if (i % kReqPerTok == 0) {
        const uint32_t t = static_cast<uint32_t>(i / kReqPerTok);
        dc.BeginToken(static_cast<int32_t>(t + 1),
                      pf + static_cast<size_t>(t) * kL * kE);
        for (uint32_t x = 0; x < n_items; ++x)
          set_bit(dual_res, static_cast<size_t>(t) * n_items + x, dc.IsResident(x));
      }
      ev_buf.clear();
      const nc16::CacheAccessResult r = dc.Access(items[i], &ev_buf);
      miss_d[i] = r.hit ? 0 : 1;
      for (int32_t x : ev_buf) d_ev.emplace_back(i, x);
    }
  }

  std::vector<std::vector<int64_t>> d_ev_pos(n_items);
  for (const auto& e : d_ev) d_ev_pos[e.second].push_back(e.first);

  const int64_t eval_b = 2048LL * kReqPerTok;
  const int64_t eval_e = n_req;
  const int64_t kWonderReq = 500LL * kReqPerTok;

  // (a) 1-hit wonders among dual evictions
  uint64_t ev_all = 0, ev_wonder = 0, ev_belres = 0,
           ev_belres_wonder = 0, ev_belres_rereq = 0, ev_belres_rereq_miss = 0;
  double ev_bytes = 0.0, ev_wonder_bytes = 0.0;
  for (const auto& e : d_ev) {
    const int64_t p = e.first;
    const int32_t x = e.second;
    ev_all++;
    ev_bytes += tr.item_sizes[x];
    const auto& ap = acc_pos[x];
    auto it = std::upper_bound(ap.begin(), ap.end(), p);
    const bool wonder = (it == ap.end()) || (*it - p > kWonderReq);
    const bool belres = get_bit(bel_res, static_cast<size_t>(p / kReqPerTok) * n_items + x);
    if (wonder) { ev_wonder++; ev_wonder_bytes += tr.item_sizes[x]; }
    if (belres) {
      ev_belres++;
      if (wonder) ev_belres_wonder++;
      // re-requested later inside the eval window?
      auto jt = std::upper_bound(ap.begin(), ap.end(), p);
      bool rereq = false, rereq_miss = false;
      for (; jt != ap.end() && *jt < eval_e; ++jt) {
        if (*jt >= eval_b) {
          rereq = true;
          if (miss_d[*jt]) rereq_miss = true;
        }
      }
      if (rereq) { ev_belres_rereq++; if (rereq_miss) ev_belres_rereq_miss++; }
    }
  }
  std::printf("  [a] dual evictions total=%llu (%.1f MiB)\n",
              (unsigned long long)ev_all, ev_bytes / 1048576.0);
  std::printf("      1-hit wonders (no reuse within 500 tok): %llu (%.1f%% of evictions, %.1f%% of evicted bytes)\n",
              (unsigned long long)ev_wonder, 100.0 * ev_wonder / std::max<uint64_t>(1, ev_all),
              100.0 * ev_wonder_bytes / std::max(1.0, ev_bytes));
  std::printf("      evicted while belady-resident (direct damage): %llu (%.1f%%); of those wonder=%llu re-requested in eval=%llu (%.1f%%) of which dual-missed=%llu\n",
              (unsigned long long)ev_belres, 100.0 * ev_belres / std::max<uint64_t>(1, ev_all),
              (unsigned long long)ev_belres_wonder,
              (unsigned long long)ev_belres_rereq,
              100.0 * ev_belres_rereq / std::max<uint64_t>(1, ev_belres),
              (unsigned long long)ev_belres_rereq_miss);

  // (d) miss decomposition + reuse-distance CDF over eval2k
  const char* bname[7] = {"cold(first-ever)", "1-4", "5-16", "17-64", "65-256", "257-1024", ">1024"};
  uint64_t cdf_all[7] = {}, cdf_gap[7] = {};
  uint64_t n_cold = 0, n_bothmiss = 0, n_falseev = 0, n_dualhit_belmiss = 0, n_eval = 0;
  auto bucket_of = [](double dtoks) -> int {
    if (dtoks <= 4) return 1;
    if (dtoks <= 16) return 2;
    if (dtoks <= 64) return 3;
    if (dtoks <= 256) return 4;
    if (dtoks <= 1024) return 5;
    return 6;
  };
  for (int64_t i = eval_b; i < eval_e; ++i) {
    n_eval++;
    const int32_t x = items[i];
    const auto& ap = acc_pos[x];
    auto it = std::lower_bound(ap.begin(), ap.end(), i);
    const bool cold = (it == ap.begin());
    double dtoks = 0.0;
    if (!cold) dtoks = static_cast<double>(i - *(it - 1)) / kReqPerTok;
    const int b = cold ? 0 : bucket_of(dtoks);
    cdf_all[b]++;
    if (miss_d[i] && cold) n_cold++;
    else if (miss_d[i] && miss_b[i]) n_bothmiss++;
    else if (miss_d[i] && !miss_b[i]) { n_falseev++; cdf_gap[b]++; }
    else if (!miss_d[i] && miss_b[i]) n_dualhit_belmiss++;
  }
  std::printf("  [d] eval2k requests=%llu | dual misses: cold=%llu (%.2f%%) both-miss=%llu (%.2f%%) false-evict(belady hit)=%llu (%.2f%%) | dual-hit+belady-miss=%llu\n",
              (unsigned long long)n_eval,
              (unsigned long long)n_cold, 100.0 * n_cold / n_eval,
              (unsigned long long)n_bothmiss, 100.0 * n_bothmiss / n_eval,
              (unsigned long long)n_falseev, 100.0 * n_falseev / n_eval,
              (unsigned long long)n_dualhit_belmiss);
  std::printf("      reuse-distance CDF (tokens since previous access of same item):\n");
  std::printf("      %-16s %10s %10s\n", "bucket", "all_req%", "gap_req%");
  for (int b = 0; b < 7; ++b) {
    std::printf("      %-16s %9.2f%% %9.2f%%\n", bname[b],
                100.0 * cdf_all[b] / n_eval,
                n_falseev ? 100.0 * cdf_gap[b] / n_falseev : 0.0);
  }

  // (b) false-eviction reuse-distance CDF (tokens since dual's last eviction)
  uint64_t fe_cdf[7] = {};
  uint64_t fe_noev = 0, fe_total = 0;
  for (int64_t i = eval_b; i < eval_e; ++i) {
    if (!miss_d[i] || miss_b[i]) continue;
    fe_total++;
    const int32_t x = items[i];
    const auto& ep = d_ev_pos[x];
    auto it = std::upper_bound(ep.begin(), ep.end(), i);
    if (it == ep.begin()) { fe_noev++; continue; }
    const double dtoks = static_cast<double>(i - *(it - 1)) / kReqPerTok;
    fe_cdf[bucket_of(dtoks)]++;
  }
  std::printf("  [b] false evictions=%llu | no prior dual eviction of item=%llu (%.1f%%)\n",
              (unsigned long long)fe_total, (unsigned long long)fe_noev,
              100.0 * fe_noev / std::max<uint64_t>(1, fe_total));
  std::printf("      tokens since dual's last eviction of the item (CDF over false evictions):\n");
  for (int b = 1; b < 7; ++b) {
    std::printf("      %-16s %9.2f%%\n", bname[b],
                100.0 * fe_cdf[b] / std::max<uint64_t>(1, fe_total - fe_noev));
  }

  // (c) per-layer hit rate + mean resident slots over eval2k
  std::vector<std::vector<int32_t>> layer_items(kL);
  for (uint32_t x = 0; x < n_items; ++x) layer_items[tr.item_layer[x]].push_back(x);
  std::printf("  [c] per-layer (eval2k): layer | dual_hit%% | belady_hit%% | gap_pp | dual_slots | belady_slots\n");
  double sum_gap = 0.0;
  for (uint32_t l = 0; l < kL; ++l) {
    uint64_t dh = 0, bh = 0, n = 0;
    for (int64_t i = eval_b; i < eval_e; ++i) {
      if (static_cast<uint32_t>((i % kReqPerTok) / kK) != l) continue;
      n++;
      if (!miss_d[i]) dh++;
      if (!miss_b[i]) bh++;
    }
    double dslots = 0.0, bslots = 0.0;
    for (uint32_t t = 2048; t < kTok; ++t) {
      for (int32_t x : layer_items[l]) {
        dslots += get_bit(dual_res, static_cast<size_t>(t) * n_items + x);
        bslots += get_bit(bel_res, static_cast<size_t>(t) * n_items + x);
      }
    }
    const double nt = static_cast<double>(kTok - 2048);
    dslots /= nt; bslots /= nt;
    const double dhr = 100.0 * dh / n, bhr = 100.0 * bh / n;
    sum_gap += (bhr - dhr);
    std::printf("      L%02u | %8.2f | %8.2f | %+6.2f | %7.1f | %7.1f\n",
                l, dhr, bhr, bhr - dhr, dslots, bslots);
  }
  std::printf("      mean per-layer gap = %.2f pp (x28 = %.2f pp total)\n",
              sum_gap / kL, sum_gap);
}

// ---------------------------------------------------------------------------
// Belady-gap hack shootout (feat/belady-cache-hacks step 3). All policies are
// strictly causal (past trace + causal RLS preds only), bit-exact by
// construction (cache policy never drops or alters expert compute), and run
// through the WIRED UnifiedExpertCache production path.
//   H1: admission gates on top of V5DualEmaRls (freq-EMA / 2-hit ghost)
//   H2: per-layer slot budgeting controller (hit-density / miss-byte signal)
//   H3: kHawkeyeReuseEma causal Belady-imitation sweep
//   H1c: rejected-draft pollution sim (zero-admit vs admit)
//   H4: hybrids of the above
// ---------------------------------------------------------------------------
struct HackRunOut {
  WinStats e2k;
  double us_per_tok = 0.0;
  uint64_t gate_byp = 0;
  uint64_t hopt_byp = 0;
  uint64_t evictions = 0;
};

// Generic wired replay. If caps_inout != nullptr, per-layer class caps are
// installed (item class = layer) and, when ctrl_eta > 0, a causal per-layer
// budgeting controller adjusts them every ctrl_w tokens using the per-layer
// hit density (ctrl_signal=0) or miss bytes (ctrl_signal=1) of the last
// window. Returns eval2k stats + CPU cost.
HackRunOut RunHackCfg(const char* name, nc16::UnifiedCacheConfig cfg,
                      const TraceData& tr, const std::vector<int32_t>& items,
                      uint32_t slots, std::vector<uint32_t>* caps_inout,
                      double ctrl_eta, uint32_t ctrl_w, int ctrl_signal,
                      bool verbose) {
  HackRunOut out;
  const double cap = slots * tr.mean_sz;
  cfg.capacity_bytes = static_cast<uint64_t>(cap);
  nc16::UnifiedExpertCache cache(cfg, tr.item_sizes, tr.item_exp, tr.item_layer);
  const uint32_t n_items = static_cast<uint32_t>(tr.toc.size());
  if (caps_inout != nullptr) {
    std::vector<uint8_t> cls(n_items);
    for (uint32_t i = 0; i < n_items; ++i) cls[i] = static_cast<uint8_t>(tr.item_layer[i]);
    cache.SetItemClasses(cls, *caps_inout);
  }
  const float* pf = tr.pred_flat.data();
  std::vector<uint8_t> miss(items.size(), 0);
  std::vector<uint64_t> win_hits(kL, 0), win_miss_bytes(kL, 0);
  const auto t0 = std::chrono::steady_clock::now();
  for (size_t i = 0; i < items.size(); ++i) {
    if (i % kReqPerTok == 0) {
      const uint32_t t = static_cast<uint32_t>(i / kReqPerTok);
      cache.BeginToken(static_cast<int32_t>(t + 1),
                       pf + static_cast<size_t>(t) * kL * kE);
      if (caps_inout != nullptr && ctrl_eta > 0.0 && t > 0 && t % ctrl_w == 0) {
        // causal controller: reallocate slots toward high-signal layers
        const std::vector<uint32_t>& cnt = cache.ClassCounts();
        std::vector<double> sig(kL, 0.0);
        double sum = 0.0;
        for (uint32_t l = 0; l < kL; ++l) {
          const double s = (ctrl_signal == 0)
              ? static_cast<double>(win_hits[l]) / std::max<uint32_t>(1, cnt[l])
              : static_cast<double>(win_miss_bytes[l]);
          sig[l] = std::pow(std::max(s, 1e-9), ctrl_eta);
          sum += sig[l];
        }
        std::vector<uint32_t> nc(kL, 0);
        uint32_t tot = 0;
        for (uint32_t l = 0; l < kL; ++l) {
          long c = std::lround(slots * sig[l] / sum);
          c = std::max<long>(8, std::min<long>(c, 2048));
          nc[l] = static_cast<uint32_t>(c);
          tot += nc[l];
        }
        // renormalize the clamp overflow/underflow onto the largest layers
        while (tot > slots) {
          uint32_t bi = 0;
          for (uint32_t l = 1; l < kL; ++l) if (nc[l] > nc[bi]) bi = l;
          if (nc[bi] <= 8) break;
          nc[bi]--; tot--;
        }
        while (tot < slots) {
          uint32_t bi = 0;
          for (uint32_t l = 1; l < kL; ++l) if (nc[l] > nc[bi]) bi = l;
          nc[bi]++; tot++;
        }
        *caps_inout = nc;
        cache.SetClassCaps(nc);
        std::fill(win_hits.begin(), win_hits.end(), 0);
        std::fill(win_miss_bytes.begin(), win_miss_bytes.end(), 0);
      }
    }
    const nc16::CacheAccessResult r = cache.Access(items[i], nullptr);
    miss[i] = r.hit ? 0 : 1;
    if (caps_inout != nullptr && ctrl_eta > 0.0) {
      const uint32_t l = tr.item_layer[items[i]];
      if (r.hit) win_hits[l]++;
      else win_miss_bytes[l] += static_cast<uint64_t>(tr.item_sizes[items[i]]);
    }
  }
  const auto t1 = std::chrono::steady_clock::now();
  out.us_per_tok = std::chrono::duration<double, std::micro>(t1 - t0).count() /
                   static_cast<double>(kTok);
  out.e2k = WindowStats(miss, items, tr.item_sizes, 2048, 4096);
  out.gate_byp = cache.Stats().gate_bypasses;
  out.hopt_byp = cache.Stats().hopt_bypasses;
  out.evictions = cache.Stats().evictions;
  if (verbose) {
    std::printf("  %-52s | eval2k:%6.2f%% (%5.1fM) | %6.1f us/tok | gate_byp=%llu hf_byp=%llu ev=%llu\n",
                name, out.e2k.hr, out.e2k.mib_tok, out.us_per_tok,
                (unsigned long long)out.gate_byp,
                (unsigned long long)out.hopt_byp,
                (unsigned long long)out.evictions);
  }
  return out;
}

// H1c rejected-draft pollution sim: real tokens interleaved with polluted
// "rejected draft" tokens (uniform-random experts per layer). Measures hit%
// over REAL requests in the eval window; polluted miss bytes reported as
// waste. zero_admit=true flags polluted accesses (H1c zero-pollution).
void RunPollutionSim(const char* name, nc16::UnifiedCacheConfig cfg,
                     const TraceData& tr, uint32_t slots, double p_rej,
                     uint64_t seed, bool zero_admit) {
  const double cap = slots * tr.mean_sz;
  cfg.capacity_bytes = static_cast<uint64_t>(cap);
  nc16::UnifiedExpertCache cache(cfg, tr.item_sizes, tr.item_exp, tr.item_layer);
  const float* pf = tr.pred_flat.data();
  uint64_t rng = seed;
  auto draw01 = [&]() {
    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
    return (rng >> 11) * (1.0 / (1ULL << 53));
  };
  const uint32_t WARM = 2048, EVAL = 2048;
  uint64_t real_req = 0, real_hit = 0, poll_req = 0, poll_miss_bytes = 0;
  double real_miss_bytes = 0.0;
  int64_t req_pos = 0;
  auto do_token = [&](uint32_t t, bool polluted) {
    cache.BeginToken(static_cast<int32_t>(req_pos / kReqPerTok + 1),
                     pf + static_cast<size_t>(t) * kL * kE);
    for (uint32_t l = 0; l < kL; ++l) {
      int16_t ix[kK];
      if (!polluted) {
        std::memcpy(ix, tr.idx.data() + (static_cast<size_t>(l) * kTok + t) * kK,
                    kK * sizeof(int16_t));
      } else {
        // uniform-random distinct experts (wrong-token router output model)
        uint32_t used = 0;
        for (uint32_t k = 0; k < kK; ++k) {
          uint32_t e;
          do { e = static_cast<uint32_t>(draw01() * kE) % kE; } while (used & (1u << (e >> 5)));
          used |= 1u << (e >> 5);
          ix[k] = static_cast<int16_t>(e);
        }
      }
      for (uint32_t k = 0; k < kK; ++k) {
        const int32_t item = tr.exp_map[l * kE + ix[k]];
        // zero_admit=true flags polluted accesses (H1c zero-pollution);
        // false lets them through the normal admission path (baseline).
        const nc16::CacheAccessResult r =
            cache.Access(item, nullptr, zero_admit && polluted);
        req_pos++;
        if (!polluted) {
          real_req++;
          if (r.hit) real_hit++;
          else real_miss_bytes += tr.item_sizes[item];
        } else {
          poll_req++;
          if (!r.hit) poll_miss_bytes += static_cast<uint64_t>(tr.item_sizes[item]);
        }
      }
    }
  };
  for (uint32_t t = 0; t < WARM; ++t) do_token(t, false);
  const uint64_t rr0 = real_req, rh0 = real_hit;
  const double rmb0 = real_miss_bytes;
  for (uint32_t t = WARM; t < WARM + EVAL; ++t) {
    do_token(t, false);
    if (draw01() < p_rej) do_token(t, true);  // rejected draft tail token
  }
  const uint64_t rr = real_req - rr0, rh = real_hit - rh0;
  const double rmb = real_miss_bytes - rmb0;
  std::printf("  %-52s | real hit:%6.2f%% (%5.1fM/tok) | polluted reqs=%llu miss=%5.1fM/tok%s\n",
              name, 100.0 * rh / std::max<uint64_t>(1, rr),
              rmb / 1048576.0 / EVAL,
              (unsigned long long)(poll_req / EVAL),
              poll_miss_bytes / 1048576.0 / EVAL,
              zero_admit ? " (zero-admit)" : "");
}

void RunHacks(const TraceData& tr, const std::vector<int32_t>& items,
              const std::vector<int64_t>& /*next_use*/, uint32_t slots) {
  const double cap = slots * tr.mean_sz;
  char name[160];
  std::printf("\n=== [part 6: belady-gap hack shootout trace slots=%u cap=%.2f GiB] ===\n",
              slots, cap / 1073741824.0);

  // reference points
  {
    auto v5 = nc16::UnifiedCacheConfig::V5DualEmaRls(static_cast<uint64_t>(cap), 1120);
    RunHackCfg("REF V5DualEmaRls baseline", v5, tr, items, slots, nullptr, 0, 0, 0, true);
  }

  // ---- H3 stage 1: hawkeye core sweep (alpha=0.3, no gate, no size) ----
  std::printf("  -- H3 stage 1: key_mode x default_tok x allow_bypass (alpha=0.3) --\n");
  double best_hr = -1.0;
  nc16::UnifiedCacheConfig best_cfg;
  std::string best_name;
  for (int km = 0; km < 2; ++km) {
    for (double dt : {8.0, 16.0, 32.0, 64.0, 128.0}) {
      for (bool bypass : {false, true}) {
        auto hc = nc16::UnifiedCacheConfig::V5Hawkeye(static_cast<uint64_t>(cap));
        hc.hawkeye_key_mode = km == 0 ? nc16::HawkeyeKeyMode::kDueClamped
                                      : nc16::HawkeyeKeyMode::kDistOnly;
        hc.hawkeye_default_tok = dt;
        hc.hawkeye_allow_bypass = bypass;
        hc.hawkeye_alpha = 0.30;
        std::snprintf(name, sizeof(name), "H3 hawkeye km=%d dt=%.0f bypass=%d",
                      km, dt, bypass ? 1 : 0);
        const HackRunOut o = RunHackCfg(name, hc, tr, items, slots, nullptr, 0, 0, 0, true);
        if (o.e2k.hr > best_hr) { best_hr = o.e2k.hr; best_cfg = hc; best_name = name; }
      }
    }
  }
  std::printf("  -- H3 stage1 best: %s -> %.2f%% --\n", best_name.c_str(), best_hr);

  // ---- H3 stage 2: alpha / size_aware / rls_blend around the best ----
  std::printf("  -- H3 stage 2: alpha x size_aware x rls_blend --\n");
  for (double a : {0.15, 0.30, 0.50, 0.70}) {
    for (bool sa : {false, true}) {
      for (double rb : {1.0, 0.5}) {
        auto hc = best_cfg;
        hc.hawkeye_alpha = a;
        hc.hawkeye_size_aware = sa;
        hc.hawkeye_rls_blend = rb;
        std::snprintf(name, sizeof(name), "H3 s2 a=%.2f size=%d rlsb=%.1f", a, sa ? 1 : 0, rb);
        const HackRunOut o = RunHackCfg(name, hc, tr, items, slots, nullptr, 0, 0, 0, true);
        if (o.e2k.hr > best_hr) { best_hr = o.e2k.hr; best_cfg = hc; best_name = name; }
      }
    }
  }
  std::printf("  -- H3 stage2 best: %s -> %.2f%% --\n", best_name.c_str(), best_hr);

  // ---- H1: admission gates on the dual-ema baseline ----
  std::printf("  -- H1: admission gates on V5DualEmaRls --\n");
  for (double th : {1.5, 2.0, 3.0}) {
    for (double hl : {16.0, 32.0, 64.0}) {
      auto gc = nc16::UnifiedCacheConfig::V5DualEmaRls(static_cast<uint64_t>(cap), 1120);
      gc.admit_gate = nc16::AdmitGate::kFreqEma;
      gc.gate_freq_thresh = th;
      gc.gate_freq_half_life_tok = hl;
      std::snprintf(name, sizeof(name), "H1 dual+freq th=%.1f hl=%.0f", th, hl);
      RunHackCfg(name, gc, tr, items, slots, nullptr, 0, 0, 0, true);
    }
  }
  for (uint32_t w : {64u, 128u, 256u}) {
    auto gc = nc16::UnifiedCacheConfig::V5DualEmaRls(static_cast<uint64_t>(cap), 1120);
    gc.admit_gate = nc16::AdmitGate::kGhost2Hit;
    gc.gate_ghost_window_tok = w;
    std::snprintf(name, sizeof(name), "H1 dual+ghost2hit w=%u", w);
    RunHackCfg(name, gc, tr, items, slots, nullptr, 0, 0, 0, true);
  }
  // gate on the best hawkeye too (H4 hybrid seed)
  for (double th : {1.5, 2.0, 3.0}) {
    auto gc = best_cfg;
    gc.admit_gate = nc16::AdmitGate::kFreqEma;
    gc.gate_freq_thresh = th;
    gc.gate_freq_half_life_tok = 32.0;
    std::snprintf(name, sizeof(name), "H4 hawkeye+freq th=%.1f", th);
    const HackRunOut o = RunHackCfg(name, gc, tr, items, slots, nullptr, 0, 0, 0, true);
    if (o.e2k.hr > best_hr) { best_hr = o.e2k.hr; best_cfg = gc; best_name = name; }
  }

  // ---- H2: per-layer budgeting controller ----
  std::printf("  -- H2: per-layer slot budgeting controller (w=128) --\n");
  for (int sig = 0; sig < 2; ++sig) {
    for (double eta : {0.5, 1.0}) {
      std::vector<uint32_t> caps(kL, slots / kL);
      auto cc = nc16::UnifiedCacheConfig::V5DualEmaRls(static_cast<uint64_t>(cap), 1120);
      std::snprintf(name, sizeof(name), "H2 dual+perlayer sig=%d eta=%.1f", sig, eta);
      RunHackCfg(name, cc, tr, items, slots, &caps, eta, 128, sig, true);
      std::vector<uint32_t> caps2(kL, slots / kL);
      auto hc2 = best_cfg;
      std::snprintf(name, sizeof(name), "H4 hawkeye+perlayer sig=%d eta=%.1f", sig, eta);
      const HackRunOut o = RunHackCfg(name, hc2, tr, items, slots, &caps2, eta, 128, sig, true);
      if (o.e2k.hr > best_hr) { best_hr = o.e2k.hr; best_cfg = hc2; best_name = name; }
    }
  }

  std::printf("  -- shootout best so far: %s -> %.2f%% (baseline 83.72%%, belady 91.59%%) --\n",
              best_name.c_str(), best_hr);

  // ---- stage 3: tune the winning dual-ema timescales to the measured gap
  // structure (forensics: false evictions reuse at 17-256 tokens; early
  // layers starved). One factor at a time from the baseline, then combine.
  std::printf("  -- stage 3: dual-ema timescale / guard / layer-mult tuning --\n");
  double s3_best_hr = -1.0;
  nc16::UnifiedCacheConfig s3_best;
  std::string s3_best_name;
  auto s3_try = [&](const char* nm, nc16::UnifiedCacheConfig c) {
    const HackRunOut o = RunHackCfg(nm, c, tr, items, slots, nullptr, 0, 0, 0, true);
    if (o.e2k.hr > s3_best_hr) { s3_best_hr = o.e2k.hr; s3_best = c; s3_best_name = nm; }
  };
  {
    auto b = nc16::UnifiedCacheConfig::V5DualEmaRls(static_cast<uint64_t>(cap), 1120);
    s3_try("s3 REF baseline", b);
    for (double sm : {12.0, 24.0, 32.0, 48.0}) {
      for (double ws : {1.0, 2.0, 4.0}) {
        auto c = b; c.slow_mult = sm; c.w_slow = ws;
        std::snprintf(name, sizeof(name), "s3 slow_mult=%.0f w_slow=%.0f", sm, ws);
        s3_try(name, c);
      }
    }
    for (double hl : {8.0, 16.0}) {
      auto c = b; c.default_half_life = hl;
      std::snprintf(name, sizeof(name), "s3 fast_hl=%.0f", hl);
      s3_try(name, c);
    }
    for (double al : {24.0, 32.0, 64.0, 96.0}) {
      auto c = b; c.default_alpha = al;
      std::snprintf(name, sizeof(name), "s3 alpha=%.0f", al);
      s3_try(name, c);
    }
    for (int64_t g : {0, 4480, 8960, 17920}) {
      auto c = b; c.burst_guard_reqs = g;
      std::snprintf(name, sizeof(name), "s3 guard=%lld", (long long)g);
      s3_try(name, c);
    }
    for (double sb : {0.5, 0.0}) {
      auto c = b; c.sz_beta = sb;
      std::snprintf(name, sizeof(name), "s3 sz_beta=%.1f", sb);
      s3_try(name, c);
    }
  }
  std::printf("  -- stage3 single-factor best: %s -> %.2f%% --\n",
              s3_best_name.c_str(), s3_best_hr);

  // layer multipliers (H2 static variant): stronger early-layer priority
  {
    auto b = nc16::UnifiedCacheConfig::V5DualEmaRls(static_cast<uint64_t>(cap), 1120);
    b.use_3band_lagrange = false;
    for (double m : {1.15, 1.3, 1.5, 2.0}) {
      for (uint32_t band : {5u, 8u, 12u}) {
        auto c = b;
        c.layer_mult_early = m;
        c.layer_mult_band = band;
        std::snprintf(name, sizeof(name), "s3 layermult m=%.2f band=%u", m, band);
        s3_try(name, c);
      }
    }
  }

  // protect-due overlay (H3xH4) on the baseline and on the s3 best
  std::printf("  -- stage 3b: protect-due overlay (reuse-EMA imminence shield) --\n");
  for (double pd : {8.0, 16.0, 32.0, 64.0}) {
    for (double pa : {0.15, 0.30, 0.50}) {
      auto c = nc16::UnifiedCacheConfig::V5DualEmaRls(static_cast<uint64_t>(cap), 1120);
      c.protect_due_tok = pd;
      c.protect_alpha = pa;
      std::snprintf(name, sizeof(name), "s3b protect_due=%.0f a=%.2f", pd, pa);
      const HackRunOut o = RunHackCfg(name, c, tr, items, slots, nullptr, 0, 0, 0, true);
      if (o.e2k.hr > s3_best_hr) { s3_best_hr = o.e2k.hr; s3_best = c; s3_best_name = name; }
    }
  }
  std::printf("  -- stage3 overall best: %s -> %.2f%% --\n",
              s3_best_name.c_str(), s3_best_hr);

  // ---- stage 4: remaining single factors + combos + classic references ----
  std::printf("  -- stage 4: guard 2240/3360, pred_lag, classic refs, combos --\n");
  {
    auto b = nc16::UnifiedCacheConfig::V5DualEmaRls(static_cast<uint64_t>(cap), 1120);
    for (int64_t g : {2240, 3360}) {
      auto c = b; c.burst_guard_reqs = g;
      std::snprintf(name, sizeof(name), "s4 guard=%lld", (long long)g);
      s3_try(name, c);
    }
    {
      auto c = b; c.pred_lag = 1;
      s3_try("s4 pred_lag=1", c);
    }
    // classic policy references on the same harness
    {
      auto c = b; c.policy = nc16::EvictionPolicy::kUS3Fifo;
      s3_try("s4 REF U-S3-FIFO", c);
    }
    {
      auto c = b; c.policy = nc16::EvictionPolicy::kSieveGuarded;
      s3_try("s4 REF SIEVE+guard", c);
    }
    // combos around the layermult win
    for (double m : {1.3, 1.5}) {
      for (int64_t g : {1120, 2240}) {
        auto c = b;
        c.use_3band_lagrange = false;
        c.layer_mult_early = m;
        c.layer_mult_band = 5;
        c.burst_guard_reqs = g;
        std::snprintf(name, sizeof(name), "s4 combo lm=%.1f/b5 guard=%lld", m, (long long)g);
        s3_try(name, c);
      }
    }
    // layermult + protect-due (both mildly targeted at the forensic gaps)
    for (double pd : {8.0, 16.0}) {
      auto c = b;
      c.use_3band_lagrange = false;
      c.layer_mult_early = 1.5;
      c.layer_mult_band = 5;
      c.protect_due_tok = pd;
      c.protect_alpha = 0.30;
      std::snprintf(name, sizeof(name), "s4 combo lm=1.5/b5 protect=%.0f", pd);
      s3_try(name, c);
    }
  }
  std::printf("  -- stage4 best: %s -> %.2f%% --\n", s3_best_name.c_str(), s3_best_hr);

  // ---- H1c: rejected-draft pollution sim ----
  std::printf("  -- H1c: rejected-draft pollution (p_rej=0.40, K-draft tail) --\n");
  {
    auto v5 = nc16::UnifiedCacheConfig::V5DualEmaRls(static_cast<uint64_t>(cap), 1120);
    RunPollutionSim("H1c dual baseline (polluted admitted)", v5, tr, slots, 0.40, 42u, false);
    RunPollutionSim("H1c dual + zero-admit polluted", v5, tr, slots, 0.40, 42u, true);
    auto hb = best_cfg;
    RunPollutionSim("H1c best-hack baseline (polluted admitted)", hb, tr, slots, 0.40, 42u, false);
    RunPollutionSim("H1c best-hack + zero-admit polluted", hb, tr, slots, 0.40, 42u, true);
  }
}

// Final validation: full 4-window stats (PrintWin) for the baseline, the
// best consistent hack (layermult 1.5/band5), the combo with alpha=96, and
// the belady oracle reference, plus the pollution sim for the winner.
void RunFinal(const TraceData& tr, const std::vector<int32_t>& items,
              const std::vector<int64_t>& next_use, uint32_t slots) {
  const double cap = slots * tr.mean_sz;
  const float* pf = tr.pred_flat.data();
  std::vector<uint8_t> miss;
  char name[128];
  std::printf("\n=== [part 7: final validation trace slots=%u] ===\n", slots);

  nc16::HoptConfig ocfg;
  ocfg.forecast = nc16::HoptForecastMode::kOracleTruncated;
  ocfg.horizon = UINT32_MAX;
  ocfg.allow_bypass = true;
  ocfg.lru_tie_break = false;
  std::snprintf(name, sizeof(name), "belady opt (oracle ub, %us)", slots);
  RunHoptStandalone(name, tr, items, next_use, cap, ocfg, pf, &miss);

  auto base = nc16::UnifiedCacheConfig::V5DualEmaRls(static_cast<uint64_t>(cap), 1120);
  std::snprintf(name, sizeof(name), "baseline V5DualEmaRls (%us)", slots);
  RunWired(name, tr, items, next_use, cap, base, pf, &miss);

  auto lm = base;
  lm.use_3band_lagrange = false;
  lm.layer_mult_early = 1.5;
  lm.layer_mult_band = 5;
  std::snprintf(name, sizeof(name), "winner layermult1.5/band5 (%us)", slots);
  RunWired(name, tr, items, next_use, cap, lm, pf, &miss);

  auto combo = lm;
  combo.default_alpha = 96.0;
  std::snprintf(name, sizeof(name), "combo lm1.5/b5+alpha96 (%us)", slots);
  RunWired(name, tr, items, next_use, cap, combo, pf, &miss);

  std::printf("  -- pollution sim (p_rej=0.40) for baseline vs winner --\n");
  RunPollutionSim("final baseline (polluted admitted)", base, tr, slots, 0.40, 42u, false);
  RunPollutionSim("final baseline + zero-admit", base, tr, slots, 0.40, 42u, true);
  RunPollutionSim("final winner (polluted admitted)", lm, tr, slots, 0.40, 42u, false);
  RunPollutionSim("final winner + zero-admit", lm, tr, slots, 0.40, 42u, true);
}


// ---------------------------------------------------------------------------
// Topic-horizon head (board #984): causal medium-horizon occupancy prediction
// blended into the wired eviction score. Strictly causal: the head only ever
// sees token t-1's latents before token t's evictions, and its own EMA state is
// advanced in stream order. RAM is charged honestly: the head's exact resident
// bytes are converted to expert slots and removed from the cache budget.
// ---------------------------------------------------------------------------

// bf16 [l][t][768] -> [t][l][768] float32 (per-token contiguous for ObserveToken)
std::vector<float> BuildLatentsPerToken(const TraceData& tr) {
  std::vector<float> out(static_cast<size_t>(kTok) * kL * kLatentDim);
  const uint16_t* hb = reinterpret_cast<const uint16_t*>(tr.h_raw.data());
  for (uint32_t t = 0; t < kTok; ++t) {
    for (uint32_t l = 0; l < kL; ++l) {
      const uint16_t* src = hb + (static_cast<size_t>(l) * kTok + t) * kLatentDim;
      float* dst = out.data() + (static_cast<size_t>(t) * kL + l) * kLatentDim;
      for (uint32_t j = 0; j < kLatentDim; ++j) {
        const uint32_t u = static_cast<uint32_t>(src[j]) << 16;
        std::memcpy(&dst[j], &u, 4);
      }
    }
  }
  return out;
}

// Hit rate restricted to the tokens right after a phase switch: for each
// segment boundary k*seg, count requests in tokens [k*seg + 17, (k+1)*seg).
// This isolates the medium-horizon regime the head is built for.
double PostSwitchHit(const std::vector<uint8_t>& miss,
                     const std::vector<int32_t>& items, uint32_t seg,
                     uint64_t* n_req) {
  if (seg == 0) {
    *n_req = 0;
    return 0.0;
  }
  uint64_t reqs = 0, hits = 0;
  for (uint32_t t0 = 0; t0 + 17 < kTok; t0 += seg) {
    const uint32_t ta = t0 + 17;
    const uint32_t tb = std::min<uint32_t>(t0 + seg, kTok);
    for (uint32_t t = ta; t < tb; ++t) {
      for (uint32_t r = 0; r < kReqPerTok; ++r) {
        const size_t i = static_cast<size_t>(t) * kReqPerTok + r;
        reqs++;
        if (!miss[i]) hits++;
      }
    }
  }
  (void)items;
  *n_req = reqs;
  return reqs ? 100.0 * static_cast<double>(hits) / static_cast<double>(reqs) : 0.0;
}

// Replay the wired policy with an optional topic-horizon head attached.
// head == nullptr reproduces RunWired exactly (used for the timing baseline).
void RunTopicWired(const char* name, const TraceData& tr,
                   const std::vector<int32_t>& items, double cap_bytes,
                   nc16::UnifiedCacheConfig cfg, const float* pred_base,
                   const std::vector<float>& lat, nc16::TopicHorizonHead* head,
                   std::vector<uint8_t>* miss, double* us_per_tok) {
  cfg.capacity_bytes = static_cast<uint64_t>(cap_bytes);
  nc16::UnifiedExpertCache cache(cfg, tr.item_sizes, tr.item_exp, tr.item_layer);
  miss->assign(items.size(), 0);
  const double t0 = NowUsMain();
  for (size_t i = 0; i < items.size(); ++i) {
    const uint32_t t = static_cast<uint32_t>(i / kReqPerTok);
    if (i % kReqPerTok == 0) {
      if (head != nullptr && t > 0) {
        head->ObserveToken(static_cast<int64_t>(t) - 1,
                           lat.data() + static_cast<size_t>(t - 1) * kL * kLatentDim);
        if (head->has_scores()) cache.SetTopicScores(head->scores());
      }
      cache.BeginToken(static_cast<int32_t>(t + 1),
                       pred_base + static_cast<size_t>(t) * kL * kE);
    }
    const nc16::CacheAccessResult r = cache.Access(items[i], nullptr);
    (*miss)[i] = r.hit ? 0 : 1;
  }
  const double dt = NowUsMain() - t0;
  if (us_per_tok != nullptr) *us_per_tok = dt / static_cast<double>(kTok);
  PrintWin(name, *miss, items, tr.item_sizes);
}

void RunTopic(const TraceData& tr, const std::vector<int32_t>& items,
              const std::vector<int64_t>& next_use, uint32_t slots,
              const std::string& head_path, const std::vector<double>& weights,
              const std::vector<uint32_t>& strides, uint32_t seg,
              const std::string& mode, const std::string& rescue) {
  const float* pf = tr.pred_flat.data();
  std::vector<uint8_t> miss;
  std::printf("\n=== [part 8: topic-horizon head trace slots=%u] ===\n", slots);

  // RAM accounting: the head's resident bytes cost expert slots.
  nc16::TopicHorizonConfig tcfg;
  tcfg.stride_tok = 8;
  nc16::TopicHorizonHead probe(tcfg);
  if (!probe.LoadWeights(head_path)) {
    std::printf("  [error] cannot load head weights %s; part skipped\n",
                head_path.c_str());
    return;
  }
  const double mean_sz = tr.mean_sz;
  const double head_mib = static_cast<double>(probe.RamBytes()) / 1048576.0;
  const uint32_t charged = static_cast<uint32_t>(
      std::ceil(static_cast<double>(probe.RamBytes()) / mean_sz));
  const uint32_t slots_net = (slots > charged) ? slots - charged : 1u;
  std::printf("  head: weights %.1f KiB, total RAM %.3f MiB (%.0f B) -> charges "
              "%u slot(s) of %.4f MiB; %u -> %u net slots (%.2f GiB)\n",
              static_cast<double>(probe.WeightBytes()) / 1024.0, head_mib,
              static_cast<double>(probe.RamBytes()), charged, mean_sz / 1048576.0,
              slots, slots_net, slots_net * mean_sz / 1073741824.0);
  const double cap_net = slots_net * mean_sz;

  char name[192];
  // 1. reference points at the same budget the head has to live in.
  nc16::HoptConfig ocfg;
  ocfg.forecast = nc16::HoptForecastMode::kOracleTruncated;
  ocfg.horizon = UINT32_MAX;
  ocfg.allow_bypass = true;
  ocfg.lru_tie_break = false;
  std::snprintf(name, sizeof(name), "belady opt (oracle ub, net %us)", slots_net);
  RunHoptStandalone(name, tr, items, next_use, cap_net, ocfg, pf, &miss);
  if (seg != 0) {
    uint64_t nq = 0;
    const double ps = PostSwitchHit(miss, items, seg, &nq);
    std::printf("      post-switch[%u] hit %.2f%% over %llu reqs\n", seg, ps,
                static_cast<unsigned long long>(nq));
  }

  auto base = nc16::UnifiedCacheConfig::V5DualEmaRls(
      static_cast<uint64_t>(cap_net), 1120);
  std::snprintf(name, sizeof(name), "Dual-EMA+RLS baseline (net %us)", slots_net);
  RunWired(name, tr, items, next_use, cap_net, base, pf, &miss);
  if (seg != 0) {
    uint64_t nq = 0;
    const double ps = PostSwitchHit(miss, items, seg, &nq);
    std::printf("      post-switch[%u] hit %.2f%% over %llu reqs\n", seg, ps,
                static_cast<unsigned long long>(nq));
  }

  const std::vector<float> lat = BuildLatentsPerToken(tr);
  std::vector<double> cuts;
  {
    size_t pos = 0;
    while (pos <= rescue.size()) {
      const size_t comma = rescue.find(',', pos);
      cuts.push_back(std::stod(rescue.substr(pos, comma - pos)));
      if (comma == std::string::npos) break;
      pos = comma + 1;
    }
  }
  for (double cut : cuts)
  for (double w : weights) {
    for (uint32_t stride : strides) {
      nc16::TopicHorizonConfig cfg;
      cfg.stride_tok = stride;
      nc16::TopicHorizonHead head(cfg);
      if (!head.LoadWeights(head_path)) return;
      auto cfg_cache = base;
      cfg_cache.topic_horizon_weight = w;
      cfg_cache.topic_horizon_replace = (mode == "replace");
      cfg_cache.topic_horizon_rescue_cut = cut;
      cfg_cache.capacity_bytes = static_cast<uint64_t>(cap_net);
      double us_tok = 0.0;
      // Back-to-back timing reference: the identical loop with head == nullptr,
      // so the delta is the head's marginal CPU cost (MLP + blend rescore), not
      // a fixed harness cost.
      double us_ref = 0.0;
      std::vector<uint8_t> miss_ref;
      RunTopicWired("(timing ref, same loop)", tr, items, cap_net, base, pf, lat,
                    nullptr, &miss_ref, &us_ref);
      std::snprintf(name, sizeof(name),
                    "  +topic-horizon %s cut=%.2f w=%.2f S=%u net %us",
                    mode.c_str(), cut, w, stride, slots_net);
      RunTopicWired(name, tr, items, cap_net, cfg_cache, pf, lat, &head, &miss,
                    &us_tok);
      if (seg != 0) {
        uint64_t nq = 0;
        const double ps = PostSwitchHit(miss, items, seg, &nq);
        std::printf("      post-switch[%u] hit %.2f%% over %llu reqs\n", seg, ps,
                    static_cast<unsigned long long>(nq));
      }
      std::printf("      (head scored_tokens=%llu, marginal CPU %+.1f us/tok "
                  "on a %.0f us/tok replay; head-only %.1f us/scored token)\n",
                  static_cast<unsigned long long>(head.ScoredTokens()),
                  us_tok - us_ref, us_ref,
                  (us_tok - us_ref) * kTok /
                      static_cast<double>(std::max<uint64_t>(head.ScoredTokens(), 1)));
    }
  }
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
  std::string head_path = "results/topic_horizon/head.bin";
  std::string topic_weight_arg = "16";
  std::string topic_mode_arg = "add";
  std::string topic_rescue_arg = "-1";
  std::string topic_stride_arg = "8";
  std::string segment_arg = "0";
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--trace" && i + 1 < argc) trace = argv[++i];
    else if (a == "--trace2" && i + 1 < argc) trace2 = argv[++i];
    else if (a == "--slots" && i + 1 < argc) slots_arg = argv[++i];
    else if (a == "--part" && i + 1 < argc) part = argv[++i];
    else if (a == "--bin-dir" && i + 1 < argc) bin_dir = argv[++i];
    else if (a == "--pred-dir" && i + 1 < argc) pred_dir = argv[++i];
    else if (a == "--model" && i + 1 < argc) model_path = argv[++i];
    else if (a == "--h-dir" && i + 1 < argc) g_h_dir = argv[++i];
    else if (a == "--head" && i + 1 < argc) head_path = argv[++i];
    else if (a == "--topic-weight" && i + 1 < argc) topic_weight_arg = argv[++i];
    else if (a == "--topic-mode" && i + 1 < argc) topic_mode_arg = argv[++i];
    else if (a == "--topic-rescue-cut" && i + 1 < argc) topic_rescue_arg = argv[++i];
    else if (a == "--topic-stride" && i + 1 < argc) topic_stride_arg = argv[++i];
    else if (a == "--segment" && i + 1 < argc) segment_arg = argv[++i];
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
  const bool do_forensics = (part == "all" || part == "forensics");
  const bool do_hacks = (part == "all" || part == "hacks");
  const bool do_final = (part == "all" || part == "final");
  const bool do_topic = (part == "all" || part == "topic");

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

  if (do_forensics) {
    for (uint32_t slots : slots_list) {
      std::printf("\n=== [part 5: belady-gap forensics trace=%s slots=%u] ===\n",
                  trace.c_str(), slots);
      RunForensics(tr, items, next_use, slots);
    }
  }

  if (do_hacks) {
    for (uint32_t slots : slots_list) {
      RunHacks(tr, items, next_use, slots);
    }
  }

  if (do_topic) {
    std::vector<double> weights;
    {
      size_t pos = 0;
      while (pos <= topic_weight_arg.size()) {
        const size_t comma = topic_weight_arg.find(',', pos);
        weights.push_back(std::stod(topic_weight_arg.substr(pos, comma - pos)));
        if (comma == std::string::npos) break;
        pos = comma + 1;
      }
    }
    std::vector<uint32_t> strides;
    {
      size_t pos = 0;
      while (pos <= topic_stride_arg.size()) {
        const size_t comma = topic_stride_arg.find(',', pos);
        strides.push_back(static_cast<uint32_t>(
            std::stoul(topic_stride_arg.substr(pos, comma - pos))));
        if (comma == std::string::npos) break;
        pos = comma + 1;
      }
    }
    for (uint32_t slots : slots_list) {
      RunTopic(tr, items, next_use, slots, head_path, weights, strides,
               static_cast<uint32_t>(std::stoul(segment_arg)), topic_mode_arg,
               topic_rescue_arg);
    }
  }

  if (do_final) {
    for (uint32_t slots : slots_list) {
      RunFinal(tr, items, next_use, slots);
    }
  }

  std::printf("\nDONE peak_rss=%.1f MiB (<= 2048 MiB cap)\n", PeakRssMib());
  return 0;
}
