// Copyright 2026 NemoChonk-16G Contributors
// Pure-CPU + Real 49 GiB NC16-v5 WD PC SN5000S io_uring O_DIRECT benchmark
// measuring the 28-layer NVMe barrier floor vs cross-layer async SpecPrefetch
// + 3-class RAM-reclaimed slab pool on real 28-layer decode traces.

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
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

inline void BusyWaitUs(double us) {
  if (us <= 0.0) return;
  const uint64_t end = NowNs() + static_cast<uint64_t>(us * 1000.0);
  while (NowNs() < end) {
    __builtin_ia32_pause();
  }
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
  uint32_t hlen = 0;
  uint64_t data_off = 0;
  if (hdr[6] == 1) {
    hlen = static_cast<uint32_t>(hdr[8]) | (static_cast<uint32_t>(hdr[9]) << 8);
    data_off = 10 + hlen;
  } else {
    uint8_t h4[4];
    if (!ReadFull(fd, h4, 4, 8)) {
      ::close(fd);
      return false;
    }
    hlen = static_cast<uint32_t>(h4[0]) | (static_cast<uint32_t>(h4[1]) << 8) |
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

struct PfEntry {
  int32_t item_id = -1;
  int32_t moe_layer = -1;
  uint64_t tag = 0;
  bool ready = false;
  bool abandoned = false;
};

struct BenchCfg {
  std::string name;
  uint32_t n_slots;
  bool multiclass;
  int64_t burst_guard;
  bool spec_prefetch;
  uint32_t pf_max_k;
  uint32_t pf_lookahead;
  double pf_floor_mult;  // min_score = eviction_floor * pf_floor_mult
  double gpu_layer_us;   // 0 = pure NVMe floor, >0 = overlapped GPU+NVMe!
  double gpu_prolog_us;  // dense prologue (blocks 0..4)
};

void RunConfig(const BenchCfg& cfg, nc16::UringWeightProvider& uring,
               nc16::AlignedSlabPool& pool,
               const std::vector<nc16_expert_desc_t>& toc,
               const std::vector<int32_t>& exp_map, const int16_t* idx_all,
               const uint16_t* h_bf16, uint32_t n_warm, uint32_t n_eval) {
  const uint32_t L = 28, E = 512, D = 768, K = 10;
  const uint32_t n_items = static_cast<uint32_t>(toc.size());
  std::vector<int32_t> item_exp(n_items), item_layer(n_items);
  std::vector<double> item_sizes(n_items);
  std::vector<uint8_t> item_cls(n_items, 0);
  uint64_t cap_bytes = 0;
  std::vector<uint32_t> class_caps;

  const uint64_t s0 = 2752ULL * 1024ULL;
  const uint64_t s1 = 2956ULL * 1024ULL;
  const uint64_t s2 = 2984ULL * 1024ULL;

  for (uint32_t i = 0; i < n_items; ++i) {
    item_exp[i] = static_cast<int32_t>(toc[i].moe_idx) * E + toc[i].expert_idx;
    item_layer[i] = toc[i].moe_idx;
    if (cfg.multiclass) {
      if (toc[i].slab_bytes <= s0) {
        item_cls[i] = 0;
        item_sizes[i] = static_cast<double>(s0);
      } else if (toc[i].slab_bytes <= s1) {
        item_cls[i] = 1;
        item_sizes[i] = static_cast<double>(s1);
      } else {
        item_cls[i] = 2;
        item_sizes[i] = static_cast<double>(s2);
      }
    } else {
      item_sizes[i] = static_cast<double>(s2);
    }
  }

  if (cfg.multiclass) {
    uint32_t n2 = 17u;
    uint32_t n0 = static_cast<uint32_t>(cfg.n_slots * 0.165);
    uint32_t n1 = cfg.n_slots - n0 - n2;
    class_caps = {n0, n1, n2};
    cap_bytes = n0 * s0 + n1 * s1 + n2 * s2;
  } else {
    cap_bytes = static_cast<uint64_t>(cfg.n_slots) * s2;
  }

  auto ccfg = nc16::UnifiedCacheConfig::V5DualEmaRls(cap_bytes, cfg.burst_guard);
  nc16::UnifiedExpertCache cache(ccfg, item_sizes, item_exp, item_layer);
  if (cfg.multiclass) cache.SetItemClasses(item_cls, class_caps);

  auto rcfg = nc16::RlsPredictorConfig::V5Default();
  rcfg.async_background_solve = false;
  nc16::OnlineGeometricRls rls(rcfg);

  std::vector<float> pred(L * E, 0.0f);
  std::vector<float> h_f32(D, 0.0f);
  std::vector<uint8_t> pf_mask(n_items, 0u);
  std::vector<PfEntry> active_pf;
  uint64_t next_tag = 1;
  uint32_t ring_cursor = 0;
  const uint32_t n_ring = pool.NumSlots();

  auto proc_comps = [&](const std::vector<nc16::SlabReadCompletion>& comps) {
    for (const auto& c : comps) {
      for (size_t i = 0; i < active_pf.size(); ++i) {
        if (active_pf[i].tag == c.user_tag) {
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

  auto issue_pf = [&](uint32_t start_l, uint32_t lookahead,
                      std::vector<nc16::SlabReadRequest>& reqs,
                      uint64_t& pf_issued_cnt) {
    if (!cfg.spec_prefetch || cfg.pf_max_k == 0) return;
    const uint32_t max_act = 16u;
    if (active_pf.size() >= max_act) return;
    const double min_sc = cache.EvictionFloorScore() * cfg.pf_floor_mult;
    const uint32_t end_l = std::min<uint32_t>(L, start_l + lookahead);
    for (uint32_t l = start_l; l < end_l && active_pf.size() < max_act; ++l) {
      uint32_t already = 0;
      for (const auto& p : active_pf) {
        if (!p.abandoned && p.moe_layer == static_cast<int32_t>(l)) already++;
      }
      if (already >= cfg.pf_max_k) continue;
      uint32_t want = std::min<uint32_t>(
          cfg.pf_max_k - already,
          max_act - static_cast<uint32_t>(active_pf.size()));
      int32_t cands[16];
      float csc[16];
      uint32_t nc = cache.TopColdPrefetchCandidates(l, want, min_sc,
                                                    pf_mask.data(), cands, csc);
      for (uint32_t ci = 0; ci < nc; ++ci) {
        const int32_t iid = cands[ci];
        const auto& ed = toc[iid];
        const uint64_t tag = next_tag++;
        active_pf.push_back({iid, static_cast<int32_t>(l), tag, false, false});
        pf_mask[iid] = 1u;
        nc16::SlabReadRequest r;
        r.file_offset = ed.file_offset;
        r.length = ed.slab_bytes;
        r.dst = pool.SlotPtr((ring_cursor++) % n_ring);
        r.user_tag = tag;
        r.is_prefetch = true;
        reqs.push_back(r);
        pf_issued_cnt++;
      }
    }
  };

  // Warmup cache & RLS (CPU-only, no disk I/O)
  for (uint32_t t = 0; t < n_warm; ++t) {
    for (uint32_t l = 0; l < L; ++l) {
      const uint16_t* hb = h_bf16 + (static_cast<size_t>(l) * 4096 + t) * D;
      for (uint32_t j = 0; j < D; ++j) {
        uint32_t u = static_cast<uint32_t>(hb[j]) << 16;
        std::memcpy(&h_f32[j], &u, 4);
      }
      rls.PredictLayer(l, h_f32.data(), pred.data() + l * E);
      if (l == 0)
        cache.BeginToken(static_cast<int32_t>(t + 1), pred.data());
      else
        cache.UpdateLayerPreds(static_cast<int32_t>(l), pred.data());
      int32_t t10[10];
      const int16_t* ix = idx_all + (static_cast<size_t>(l) * 4096 + t) * K;
      for (uint32_t k = 0; k < K; ++k) {
        t10[k] = ix[k];
        cache.Access(exp_map[l * E + ix[k]], nullptr);
      }
      rls.ObserveLayer(l, h_f32.data(), t10, K);
    }
    rls.EndToken();
  }

  // Real O_DIRECT io_uring evaluation!
  uint64_t demand_misses = 0, demand_bytes = 0;
  uint64_t pf_issued = 0, pf_hit_ready = 0, pf_hit_inflight = 0, pf_wasted = 0;
  uint64_t total_io_bytes = 0;
  double sum_tok_ms = 0.0, sum_wait_ms = 0.0;
  std::vector<double> tok_times;
  tok_times.reserve(n_eval);

  std::vector<nc16::SlabReadRequest> reqs;
  std::vector<nc16::SlabReadCompletion> comps;

  for (uint32_t t = n_warm; t < n_warm + n_eval; ++t) {
    const uint64_t t_tok0 = NowNs();
    // Simulate dense prologue (blocks 0..4) + issue M00/M01 SpecPrefetch!
    if (cfg.spec_prefetch) {
      comps.clear();
      if (uring.InFlight() > 0) {
        uring.ReapReadyCompletions(&comps);
        proc_comps(comps);
      }
      reqs.clear();
      issue_pf(0u, cfg.pf_lookahead, reqs, pf_issued);
      if (!reqs.empty()) {
        for (const auto& r : reqs) total_io_bytes += r.length;
        comps.clear();
        uring.SubmitAsync(reqs, &comps);
        proc_comps(comps);
      }
    }
    BusyWaitUs(cfg.gpu_prolog_us);

    for (uint32_t l = 0; l < L; ++l) {
      const uint16_t* hb = h_bf16 + (static_cast<size_t>(l) * 4096 + t) * D;
      for (uint32_t j = 0; j < D; ++j) {
        uint32_t u = static_cast<uint32_t>(hb[j]) << 16;
        std::memcpy(&h_f32[j], &u, 4);
      }
      rls.PredictLayer(l, h_f32.data(), pred.data() + l * E);
      if (l == 0)
        cache.BeginToken(static_cast<int32_t>(t + 1), pred.data());
      else
        cache.UpdateLayerPreds(static_cast<int32_t>(l), pred.data());

      if (cfg.spec_prefetch && uring.InFlight() > 0) {
        comps.clear();
        uring.ReapReadyCompletions(&comps);
        proc_comps(comps);
      }

      uint64_t demand_tags[16];
      uint32_t n_dem = 0;
      reqs.clear();
      int32_t t10[10];
      const int16_t* ix = idx_all + (static_cast<size_t>(l) * 4096 + t) * K;
      for (uint32_t k = 0; k < K; ++k) {
        t10[k] = ix[k];
        const int32_t iid = exp_map[l * E + ix[k]];
        int32_t pf_i = -1;
        if (cfg.spec_prefetch && pf_mask[iid]) {
          for (size_t pi = 0; pi < active_pf.size(); ++pi) {
            if (!active_pf[pi].abandoned && active_pf[pi].item_id == iid) {
              pf_i = static_cast<int32_t>(pi);
              break;
            }
          }
        }
        auto cres = cache.Access(iid, nullptr);
        if (!cres.hit) {
          demand_misses++;
          demand_bytes += toc[iid].slab_bytes;
          if (pf_i >= 0) {
            auto pe = active_pf[pf_i];
            active_pf[pf_i] = active_pf.back();
            active_pf.pop_back();
            pf_mask[iid] = 0;
            if (pe.ready) {
              pf_hit_ready++;
            } else {
              pf_hit_inflight++;
              demand_tags[n_dem++] = pe.tag;
            }
          } else {
            const uint64_t tag = next_tag++;
            demand_tags[n_dem++] = tag;
            nc16::SlabReadRequest r;
            r.file_offset = toc[iid].file_offset;
            r.length = toc[iid].slab_bytes;
            r.dst = pool.SlotPtr((ring_cursor++) % n_ring);
            r.user_tag = tag;
            r.is_prefetch = false;
            reqs.push_back(r);
            total_io_bytes += r.length;
          }
        }
      }

      // Release stale prefetches <= l and issue L+1..L+lookahead!
      if (cfg.spec_prefetch) {
        size_t i = 0;
        while (i < active_pf.size()) {
          if (!active_pf[i].abandoned &&
              active_pf[i].moe_layer <= static_cast<int32_t>(l)) {
            pf_mask[active_pf[i].item_id] = 0;
            pf_wasted++;
            if (active_pf[i].ready) {
              active_pf[i] = active_pf.back();
              active_pf.pop_back();
              continue;
            }
            active_pf[i].abandoned = true;
          }
          ++i;
        }
        if (l + 1 < L) {
          issue_pf(l + 1, cfg.pf_lookahead, reqs, pf_issued);
        }
      }

      if (!reqs.empty()) {
        for (const auto& r : reqs) {
          if (r.is_prefetch) total_io_bytes += r.length;
        }
        comps.clear();
        uring.SubmitAsync(reqs, &comps);
        proc_comps(comps);
      }

      // Simulate GPU Batch 1 (overlapped with NVMe DMA!)
      BusyWaitUs(cfg.gpu_layer_us);

      if (n_dem > 0) {
        const uint64_t tw0 = NowNs();
        comps.clear();
        if (cfg.spec_prefetch) {
          uring.WaitForTags(demand_tags, n_dem, &comps);
        } else {
          uring.WaitCompletions(n_dem, &comps);
        }
        sum_wait_ms += (NowNs() - tw0) * 1e-6;
        proc_comps(comps);
      }
      rls.ObserveLayer(l, h_f32.data(), t10, K);
    }
    rls.EndToken();
    const double tms = (NowNs() - t_tok0) * 1e-6;
    sum_tok_ms += tms;
    tok_times.push_back(tms);
  }

  // Drain any trailing prefetches cleanly
  if (uring.InFlight() > 0) {
    comps.clear();
    uring.DrainCompletions(&comps);
  }

  std::sort(tok_times.begin(), tok_times.end());
  const double p50 = tok_times[tok_times.size() / 2];
  const double mean = sum_tok_ms / n_eval;
  const double wait_mean = sum_wait_ms / n_eval;
  const double dem_mb = demand_bytes / 1e6 / n_eval;
  const double tot_mb = total_io_bytes / 1e6 / n_eval;
  const double eff_gbps = dem_mb / mean;
  const double phys_gbps = tot_mb / mean;
  const double pf_hit_pct =
      (pf_issued > 0) ? (100.0 * (pf_hit_ready + pf_hit_inflight) / pf_issued)
                      : 0.0;
  printf(
      "%-42s | p50=%5.2f ms mean=%5.2f ms wait=%5.2f ms | dem=%5.1f MB/t tot=%5.1f MB/t | phys=%4.2f GB/s | pf=%3llu (rdy=%llu inf=%llu hit=%.1f%%)\n",
      cfg.name.c_str(), p50, mean, wait_mean, dem_mb, tot_mb, phys_gbps,
      (unsigned long long)(pf_issued / n_eval),
      (unsigned long long)(pf_hit_ready / n_eval),
      (unsigned long long)(pf_hit_inflight / n_eval), pf_hit_pct);
  (void)eff_gbps;
}

}  // namespace

int main() {
  const std::string nc16_path =
      "/home/q/Development/Projects/nemochonk-16g/models/nemochonk-nano-95b-mxfp4-v5.nc16";
  const std::string idx_path = "/tmp/k1_idx_28l.npy";
  const std::string h_path =
      "/home/q/Development/Scratch/mxfp4-entropy-probe/H_28L_decode.npy";

  int fd = ::open(nc16_path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    std::fprintf(stderr, "cannot open %s\n", nc16_path.c_str());
    return 1;
  }
  nc16_global_header_t gh = {};
  if (!ReadFull(fd, &gh, sizeof(gh), 0)) return 1;
  std::vector<nc16_expert_desc_t> toc(gh.expert_toc_count);
  if (!ReadFull(fd, toc.data(), toc.size() * sizeof(nc16_expert_desc_t),
                gh.expert_toc_offset))
    return 1;
  ::close(fd);

  std::vector<int32_t> exp_map(28 * 512, -1);
  for (uint32_t i = 0; i < toc.size(); ++i) {
    exp_map[toc[i].moe_idx * 512 + toc[i].expert_idx] = static_cast<int32_t>(i);
  }

  std::vector<uint8_t> idx_raw, h_raw;
  if (!LoadNpyRaw(idx_path, &idx_raw) || !LoadNpyRaw(h_path, &h_raw)) {
    std::fprintf(stderr, "failed loading %s or %s\n", idx_path.c_str(),
                 h_path.c_str());
    return 1;
  }
  const int16_t* idx_all = reinterpret_cast<const int16_t*>(idx_raw.data());
  const uint16_t* h_bf16 = reinterpret_cast<const uint16_t*>(h_raw.data());

  nc16::UringWeightProvider uring;
  nc16::UringProviderConfig ucfg;
  ucfg.queue_depth = 64;
  ucfg.use_o_direct = true;
  ucfg.register_fixed_buffers = false;
  ucfg.ring_slots = 0;
  if (uring.Open(nc16_path, ucfg) != 0) {
    std::fprintf(stderr, "uring.Open failed\n");
    return 1;
  }
  nc16::AlignedSlabPool pool;
  if (!pool.Allocate(64, 3 * 1024 * 1024)) {
    std::fprintf(stderr, "pool.Allocate failed\n");
    return 1;
  }

  const uint32_t n_warm = 256, n_eval = 48;
  printf("=== REAL 49 GiB NC16-v5 WD PC SN5000S O_DIRECT io_uring BENCH (warm=%u, eval=%u tok) ===\n",
         n_warm, n_eval);
  printf("--- Part A: Pure NVMe Floor (gpu_layer_us = 0) ---\n");
  std::vector<BenchCfg> cfgs_pure = {
      {"BASE 3403s barrier (g=2240, pf=OFF)", 3403, false, 2240, false, 0, 0, 0.0, 0.0, 0.0},
      {"NEW  3620s 3-cls   (g=1120, pf=OFF)", 3620, true,  1120, false, 0, 0, 0.0, 0.0, 0.0},
      {"NEW  3620s 3-cls   (pf k=1 la=2 m=0.9)", 3620, true, 1120, true, 1, 2, 0.9, 0.0, 0.0},
      {"NEW  3620s 3-cls   (pf k=2 la=2 m=0.8)", 3620, true, 1120, true, 2, 2, 0.8, 0.0, 0.0},
      {"NEW  3620s 3-cls   (pf k=3 la=2 m=0.5)", 3620, true, 1120, true, 3, 2, 0.5, 0.0, 0.0},
      {"NEW  3620s 3-cls   (pf k=3 la=2 m=0.0)", 3620, true, 1120, true, 3, 2, 0.0, 0.0, 0.0},
  };
  for (const auto& c : cfgs_pure) {
    RunConfig(c, uring, pool, toc, exp_map, idx_all, h_bf16, n_warm, n_eval);
  }

  printf("\n--- Part B: Overlapped w/ 22ms GPU (prolog=2.2ms, 0.65ms/layer = 20.4ms GPU) ---\n");
  std::vector<BenchCfg> cfgs_ov = {
      {"BASE 3403s barrier + 20.4ms GPU",       3403, false, 2240, false, 0, 0, 0.0, 650.0, 2200.0},
      {"NEW  3620s 3-cls   + 20.4ms GPU (no pf)", 3620, true, 1120, false, 0, 0, 0.0, 650.0, 2200.0},
      {"NEW  3620s 3-cls   + pf k=1 la=2 m=0.9", 3620, true, 1120, true, 1, 2, 0.9, 650.0, 2200.0},
      {"NEW  3620s 3-cls   + pf k=2 la=2 m=0.8", 3620, true, 1120, true, 2, 2, 0.8, 650.0, 2200.0},
      {"NEW  3620s 3-cls   + pf k=2 la=3 m=0.5", 3620, true, 1120, true, 2, 3, 0.5, 650.0, 2200.0},
      {"NEW  3620s 3-cls   + pf k=3 la=2 m=0.5", 3620, true, 1120, true, 3, 2, 0.5, 650.0, 2200.0},
  };
  for (const auto& c : cfgs_ov) {
    RunConfig(c, uring, pool, toc, exp_map, idx_all, h_bf16, n_warm, n_eval);
  }

  uring.Close();
  return 0;
}
