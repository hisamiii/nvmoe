// Copyright 2026 NemoChonk-16G Contributors
// Offline CPU-only real-trace replay for #1166 100% masked NVMe:
//   - replays NCTRACE2 v7 expert routing through the production
//     UnifiedExpertCache (V5DualEmaRls baseline vs SetEvictionGuidance /
//     kBeladyHazard variants)
//   - reports hit rate, cold-tail misses (bottom-50% frequency experts), and
//     a calibrated per-layer NVMe/GPU overlap model for simulated uring_wait
//     at lookahead depth 2 (31d35e7 baseline) vs depth 4 (this work).
// No GPU/NPU device is opened; h_block is skipped so peak RSS stays small.

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "rls_cache.h"

namespace {

constexpr uint32_t kNMoE = 28;
constexpr uint32_t kTopK = 10;
constexpr uint32_t kNExperts = 512;
constexpr uint32_t kNItems = kNMoE * kNExperts;
constexpr uint32_t kReqsPerTok = kNMoE * kTopK;
constexpr double kMeanSlabBytes = 2958966.0;  // v7 manifest mean_full_slab_bytes

struct TraceData {
  std::vector<int32_t> req;      // flat token-major request stream (item ids)
  std::vector<uint8_t> domain;   // per token
  uint32_t n_tokens = 0;
  std::vector<uint32_t> item_freq;
};

uint32_t ReadU32(const uint8_t* p) {
  uint32_t v;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

bool LoadShard(const std::filesystem::path& path, uint32_t max_tokens,
               uint32_t tok_base, TraceData* out, bool* done) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) return false;
  uint8_t hdr[128];
  if (std::fread(hdr, 1, sizeof(hdr), f) != sizeof(hdr)) {
    std::fclose(f);
    return false;
  }
  if (std::memcmp(hdr, "NCTRACE2", 8) != 0) {
    std::fclose(f);
    return false;
  }
  const uint32_t version = ReadU32(hdr + 8);
  const uint32_t n_tokens = ReadU32(hdr + 12);
  const uint32_t h_dim = ReadU32(hdr + 16);
  const uint32_t h_dtype = ReadU32(hdr + 20);
  const uint32_t n_h_rows = ReadU32(hdr + 28);
  const uint32_t n_moe = ReadU32(hdr + 32);
  const uint32_t topk = ReadU32(hdr + 36);
  if (version != 1 || n_moe != kNMoE || topk != kTopK) {
    std::fclose(f);
    return false;
  }
  uint32_t use_tok = n_tokens;
  if (max_tokens > 0 && tok_base + use_tok > max_tokens) {
    use_tok = max_tokens - tok_base;
  }
  if (use_tok == 0) {
    *done = true;
    std::fclose(f);
    return true;
  }
  const uint64_t h_bytes = (h_dtype == 0)
                               ? (static_cast<uint64_t>(n_h_rows) * h_dim +
                                  static_cast<uint64_t>(n_h_rows) * 2)
                               : (static_cast<uint64_t>(n_h_rows) * h_dim * 2);
  const uint64_t e_len =
      static_cast<uint64_t>(use_tok) * kNMoE * kTopK * sizeof(uint16_t);
  const uint64_t tail_off = 128 + h_bytes;
  if (std::fseek(f, static_cast<long>(tail_off), SEEK_SET) != 0) {
    std::fclose(f);
    return false;
  }
  std::vector<uint16_t> experts(static_cast<size_t>(use_tok) * kReqsPerTok);
  if (std::fread(experts.data(), 1, static_cast<size_t>(e_len), f) != e_len) {
    std::fclose(f);
    return false;
  }
  std::vector<uint8_t> flags(use_tok);
  if (std::fread(flags.data(), 1, use_tok, f) != use_tok) {
    std::fclose(f);
    return false;
  }
  std::vector<uint8_t> domain(use_tok);
  if (std::fread(domain.data(), 1, use_tok, f) != use_tok) {
    std::fclose(f);
    return false;
  }
  std::fclose(f);

  out->req.reserve(out->req.size() + static_cast<size_t>(use_tok) * kReqsPerTok);
  out->domain.insert(out->domain.end(), domain.begin(), domain.end());
  for (uint32_t t = 0; t < use_tok; ++t) {
    for (uint32_t l = 0; l < kNMoE; ++l) {
      for (uint32_t k = 0; k < kTopK; ++k) {
        const uint32_t e = experts[static_cast<size_t>(t) * kReqsPerTok +
                                   l * kTopK + k];
        const int32_t item = static_cast<int32_t>(l * kNExperts + e);
        out->req.push_back(item);
        out->item_freq[static_cast<size_t>(item)]++;
      }
    }
  }
  out->n_tokens += use_tok;
  if (max_tokens > 0 && out->n_tokens >= max_tokens) *done = true;
  return true;
}

bool LoadTrace(const std::string& dir, const std::string& split,
               uint32_t max_tokens, TraceData* out) {
  out->item_freq.assign(kNItems, 0);
  std::vector<std::filesystem::path> shards;
  const std::string prefix = "shard_" + split + "_";
  for (const auto& e : std::filesystem::directory_iterator(dir)) {
    if (!e.is_regular_file()) continue;
    const std::string name = e.path().filename().string();
    if (name.rfind(prefix, 0) == 0 &&
        name.size() > 9 && name.substr(name.size() - 9) == ".nctrace2") {
      shards.push_back(e.path());
    }
  }
  std::sort(shards.begin(), shards.end());
  if (shards.empty()) return false;
  bool done = false;
  for (const auto& p : shards) {
    if (done) break;
    if (!LoadShard(p, max_tokens, out->n_tokens, out, &done)) return false;
  }
  return true;
}

struct PolicyResult {
  std::string name;
  double hit_rate = 0.0;
  double miss_rate = 0.0;
  double miss_per_tok = 0.0;
  double mib_per_tok = 0.0;
  uint64_t misses = 0;
  uint64_t cold_tail_misses = 0;
  double cold_tail_miss_rate = 0.0;
  uint64_t prefetch_items = 0;
  uint64_t prefetch_bytes = 0;
  std::vector<uint8_t> miss_layer;  // [n_tokens * 28]
};

enum GuidanceMode { kGuideNone = 0, kGuideEma = 1, kGuideOracle = 2, kGuideCb = 3 };

void ReplayCache(const TraceData& tr, const nc16::UnifiedCacheConfig& cfg,
                 const std::vector<uint8_t>& cold_tail_mask,
                 const std::string& name, GuidanceMode gmode,
                 uint32_t oracle_h, const std::vector<uint8_t>* cb_guidance,
                 bool simulate_prefetch, PolicyResult* out) {
  std::vector<double> sizes(kNItems, 0.0);
  std::vector<int32_t> item_exp(kNItems), item_layer(kNItems);
  const double slot_bytes =
      static_cast<double>(cfg.capacity_bytes) / 3392.0;
  for (uint32_t i = 0; i < kNItems; ++i) {
    sizes[i] = slot_bytes;
    item_exp[i] = static_cast<int32_t>(i);
    item_layer[i] = static_cast<int32_t>(i / kNExperts);
  }
  nc16::UnifiedExpertCache cache(cfg, sizes, item_exp, item_layer);
  out->name = name;
  out->miss_layer.assign(static_cast<size_t>(tr.n_tokens) * kNMoE, 0);
  std::vector<float> guidance(kNItems, 0.0f);
  std::vector<float> topic_ema(kNItems, 0.0f);
  const double decay = std::pow(0.5, 1.0 / 16.0);  // HL=16 tokens
  std::vector<int32_t> oracle_prev;
  const bool use_guidance = (gmode != kGuideNone) &&
                            (cfg.eviction_guidance_weight != 0.0);
  const bool oracle = (gmode == kGuideOracle);
  const bool topic = (gmode == kGuideEma);
  const bool cb = (gmode == kGuideCb);
  if (use_guidance && (topic || cb)) cache.SetEvictionGuidance(guidance.data());

  uint64_t misses = 0;
  uint64_t cold_misses = 0;
  uint64_t cold_reqs = 0;
  uint64_t prefetch_items = 0;
  uint64_t prefetch_bytes = 0;
  const size_t n_req = tr.req.size();
  for (uint32_t t = 0; t < tr.n_tokens; ++t) {
    if (use_guidance && oracle) {
      for (int32_t iid : oracle_prev) guidance[static_cast<size_t>(iid)] = 0.0f;
      oracle_prev.clear();
      const uint32_t h = oracle_h;
      const uint32_t t_end = std::min<uint32_t>(tr.n_tokens, t + 1 + h);
      for (uint32_t tt = t + 1; tt < t_end; ++tt) {
        const size_t base = static_cast<size_t>(tt) * kReqsPerTok;
        for (uint32_t r = 0; r < kReqsPerTok; ++r) {
          const int32_t iid = tr.req[base + r];
          if (guidance[static_cast<size_t>(iid)] == 0.0f) {
            guidance[static_cast<size_t>(iid)] = 1.0f;
            oracle_prev.push_back(iid);
          }
        }
      }
      cache.SetEvictionGuidance(guidance.data());
    } else if (use_guidance && topic) {
      for (uint32_t i = 0; i < kNItems; ++i) {
        topic_ema[i] = static_cast<float>(topic_ema[i] * decay);
        guidance[i] = topic_ema[i];
      }
      cache.SetEvictionGuidance(guidance.data());
    } else if (use_guidance && cb && cb_guidance != nullptr) {
      const uint8_t* src =
          cb_guidance->data() + static_cast<size_t>(t) * kNItems;
      for (uint32_t i = 0; i < kNItems; ++i) {
        guidance[i] = static_cast<float>(src[i]) * (1.0f / 255.0f);
      }
      cache.SetEvictionGuidance(guidance.data());
    }
    if (simulate_prefetch && use_guidance && cb && cb_guidance != nullptr) {
      // Cross-block CrystalBall prefetch: admit up to 24 predicted cold items
      // (p_need >= 0.35) from guidance row t BEFORE token t demand accesses.
      const uint8_t* src =
          cb_guidance->data() + static_cast<size_t>(t) * kNItems;
      int32_t best_i[24];
      float best_p[24];
      uint32_t cnt = 0;
      for (uint32_t i = 0; i < kNItems; ++i) {
        const float p = static_cast<float>(src[i]) * (1.0f / 255.0f);
        if (p < 0.35f) continue;
        if (cache.IsResident(static_cast<int32_t>(i))) continue;
        if (cnt < 24u || p > best_p[cnt - 1]) {
          uint32_t pos = (cnt < 24u) ? cnt++ : 23u;
          best_i[pos] = static_cast<int32_t>(i);
          best_p[pos] = p;
          while (pos > 0 && best_p[pos] > best_p[pos - 1]) {
            std::swap(best_p[pos], best_p[pos - 1]);
            std::swap(best_i[pos], best_i[pos - 1]);
            pos--;
          }
        }
      }
      for (uint32_t i = 0; i < cnt; ++i) {
        (void)cache.Access(best_i[i]);
        prefetch_items++;
        prefetch_bytes += (best_p[i] >= 0.60f)
                              ? static_cast<uint64_t>(kMeanSlabBytes)
                              : 1461751ULL;  // mean_w1_slab_bytes
      }
    }
    cache.BeginToken(static_cast<int32_t>(t), nullptr);
    const size_t base = static_cast<size_t>(t) * kReqsPerTok;
    for (uint32_t l = 0; l < kNMoE; ++l) {
      uint32_t lm = 0;
      for (uint32_t k = 0; k < kTopK; ++k) {
        const int32_t iid = tr.req[base + l * kTopK + k];
        const nc16::CacheAccessResult r = cache.Access(iid);
        if (!r.hit) {
          lm++;
          misses++;
          if (cold_tail_mask[static_cast<size_t>(iid)]) cold_misses++;
        }
        if (cold_tail_mask[static_cast<size_t>(iid)]) cold_reqs++;
      }
      out->miss_layer[static_cast<size_t>(t) * kNMoE + l] =
          static_cast<uint8_t>(lm);
    }
    if (use_guidance && topic) {
      for (uint32_t k = 0; k < kReqsPerTok; ++k) {
        const int32_t iid = tr.req[base + k];
        topic_ema[static_cast<size_t>(iid)] = 1.0f;
      }
    }
  }
  const uint64_t n_reqs = static_cast<uint64_t>(n_req);
  out->misses = misses;
  out->miss_rate = static_cast<double>(misses) / static_cast<double>(n_reqs);
  out->hit_rate = 1.0 - out->miss_rate;
  out->miss_per_tok = static_cast<double>(misses) / tr.n_tokens;
  out->mib_per_tok = out->miss_per_tok * kMeanSlabBytes / (1024.0 * 1024.0);
  out->cold_tail_misses = cold_misses;
  out->prefetch_items = prefetch_items;
  out->prefetch_bytes = prefetch_bytes;
  out->cold_tail_miss_rate =
      cold_reqs ? static_cast<double>(cold_misses) / static_cast<double>(cold_reqs)
                : 0.0;
  assert(cache.ResidentBytes() <= cache.CapacityBytes());
}

struct TimingCfg {
  double gpu_token_ms = 32.15;   // live K=1 GPU floor (DECODE_SSD_OVERLAP.md)
  double prologue_ms = 4.0;      // 4x MLP + 4x GDP before M00
  double bw_gbs = 5.2;           // SN5000S thermal-gated sustained BW
  double slab_bytes = kMeanSlabBytes;
  uint32_t lookahead_depth = 2;
  bool ready_first_early = false;
  double miss_compute_ms = 0.095;  // per miss expert (bench_ready_first_moe)
};

double SimulateWaitMs(const PolicyResult& pr, uint32_t n_tokens,
                      const TimingCfg& tc) {
  const double bw_bytes_per_ms = tc.bw_gbs * 1e6;  // GB/s -> bytes/ms
  const double gpu_layer_ms = (tc.gpu_token_ms - tc.prologue_ms) / kNMoE;
  const double pf_per_layer =
      static_cast<double>(pr.prefetch_bytes) / std::max<uint32_t>(n_tokens, 1) / kNMoE;
  const double pf_prologue =
      static_cast<double>(pr.prefetch_bytes) / std::max<uint32_t>(n_tokens, 1) *
      (tc.prologue_ms / tc.gpu_token_ms);
  double total_wait_ms = 0.0;
  for (uint32_t t = 0; t < n_tokens; ++t) {
    double credit_bytes =
        std::max(0.0, tc.prologue_ms * bw_bytes_per_ms - pf_prologue);
    const uint8_t* ml = &pr.miss_layer[static_cast<size_t>(t) * kNMoE];
    for (uint32_t l = 0; l < kNMoE; ++l) {
      const uint32_t m = ml[l];
      const double demand_bytes = m * tc.slab_bytes;
      // Credit can only cover misses within the lookahead depth window.
      double future_bytes = 0.0;
      for (uint32_t d = 1; d <= tc.lookahead_depth && l + d < kNMoE; ++d) {
        future_bytes += ml[l + d] * tc.slab_bytes;
      }
      if (credit_bytes > future_bytes) credit_bytes = future_bytes;
      const double hidden = std::min(demand_bytes, credit_bytes);
      credit_bytes -= hidden;
      const double remaining = demand_bytes - hidden;
      const double miss_compute_ms = m * tc.miss_compute_ms;
      const double hit_compute_ms =
          std::max(0.05, gpu_layer_ms - miss_compute_ms);
      const double service_bytes = gpu_layer_ms * bw_bytes_per_ms;
      double wait_ms = 0.0;
      if (remaining > service_bytes) {
        const double hit_only_service = hit_compute_ms * bw_bytes_per_ms;
        const double available_gpu_ms =
            tc.ready_first_early ? gpu_layer_ms : hit_compute_ms;
        const double gpu_service = available_gpu_ms * bw_bytes_per_ms;
        if (remaining > gpu_service) {
          wait_ms = (remaining - gpu_service) / bw_bytes_per_ms;
        }
        (void)hit_only_service;
      } else {
        // Prefetch is lower priority than demand and only consumes leftover
        // NVMe idle capacity; account its bus time so wait is not optimistic.
        const double leftover = service_bytes - remaining;
        credit_bytes += std::max(0.0, leftover - pf_per_layer);
      }
      total_wait_ms += wait_ms;
    }
  }
  return total_wait_ms / std::max<uint32_t>(n_tokens, 1);
}

void WritePolicyJson(FILE* f, const PolicyResult& p, const TimingCfg& tc,
                     uint32_t n_tokens, bool last) {
  const double wait = SimulateWaitMs(p, n_tokens, tc);
  TimingCfg tc_proj = tc;
  tc_proj.ready_first_early = true;
  const double wait_proj = SimulateWaitMs(p, n_tokens, tc_proj);
  std::fprintf(f,
               "    \"%s\": {\n"
               "      \"hit_rate\": %.8f,\n"
               "      \"miss_rate\": %.8f,\n"
               "      \"misses\": %llu,\n"
               "      \"miss_per_tok\": %.4f,\n"
               "      \"mib_per_tok\": %.4f,\n"
               "      \"cold_tail_misses\": %llu,\n"
               "      \"cold_tail_miss_rate\": %.8f,\n"
               "      \"prefetch_items\": %llu,\n"
               "      \"prefetch_mib_per_tok\": %.4f,\n"
               "      \"simulated_uring_wait_ms\": %.4f,\n"
               "      \"simulated_uring_wait_proj_early_ms\": %.4f\n"
               "    }%s\n",
               p.name.c_str(), p.hit_rate, p.miss_rate,
               static_cast<unsigned long long>(p.misses), p.miss_per_tok,
               p.mib_per_tok, static_cast<unsigned long long>(p.cold_tail_misses),
               p.cold_tail_miss_rate,
               static_cast<unsigned long long>(p.prefetch_items),
               static_cast<double>(p.prefetch_bytes) / n_tokens / (1024.0 * 1024.0),
               wait, wait_proj, last ? "" : ",");
}

}  // namespace

int main(int argc, char** argv) {
  std::string trace_dir = "/home/q/Development/Scratch/trace_v7_scaled";
  std::string split = "test";
  std::string json_out;
  uint32_t max_tokens = 0;
  uint64_t slots = 3392;
  double capacity_gib = 10.055;
  double guidance_weight = 1.0;
  double guidance_rescue_cut = -1.0;
  double guidance_pcut = 0.5;
  uint32_t oracle_h = 64;
  std::string guidance_file;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
    if (a == "--trace-dir") trace_dir = next();
    else if (a == "--split") split = next();
    else if (a == "--max-tokens") max_tokens = static_cast<uint32_t>(std::stoul(next()));
    else if (a == "--slots") slots = std::stoull(next());
    else if (a == "--capacity-gib") capacity_gib = std::stod(next());
    else if (a == "--guidance-weight") guidance_weight = std::stod(next());
    else if (a == "--guidance-rescue-cut") guidance_rescue_cut = std::stod(next());
    else if (a == "--guidance-pcut") guidance_pcut = std::stod(next());
    else if (a == "--oracle-h") oracle_h = static_cast<uint32_t>(std::stoul(next()));
    else if (a == "--guidance-file") guidance_file = next();
    else if (a == "--json-out") json_out = next();
  }
  TraceData tr;
  if (!LoadTrace(trace_dir, split, max_tokens, &tr)) {
    std::fprintf(stderr, "failed to load trace %s split %s\n", trace_dir.c_str(),
                 split.c_str());
    return 1;
  }
  // Cold-tail items: bottom 50% empirical frequency (matches
  // train_crystalball cold_tail_quantile=0.5).
  std::vector<uint32_t> freqs = tr.item_freq;
  std::sort(freqs.begin(), freqs.end());
  const uint32_t median_freq = freqs[freqs.size() / 2];
  std::vector<uint8_t> cold_tail(kNItems, 0);
  for (uint32_t i = 0; i < kNItems; ++i) {
    if (tr.item_freq[i] <= median_freq) cold_tail[i] = 1;
  }

  const uint64_t cap_bytes =
      static_cast<uint64_t>(capacity_gib * 1024.0 * 1024.0 * 1024.0);
  nc16::UnifiedCacheConfig base_cfg =
      nc16::UnifiedCacheConfig::V5DualEmaRls(cap_bytes, 1120);
  base_cfg.n_layers = kNMoE;
  base_cfg.n_experts = kNExperts;
  base_cfg.n_items = kNItems;

  nc16::UnifiedCacheConfig guided_cfg = base_cfg;
  guided_cfg.eviction_guidance_weight = guidance_weight;
  guided_cfg.eviction_guidance_rescue_cut = guidance_rescue_cut;
  guided_cfg.eviction_guidance_pcut = guidance_pcut;
  nc16::UnifiedCacheConfig belady_cfg =
      nc16::UnifiedCacheConfig::V5BeladyHazard(cap_bytes, 16);
  belady_cfg.n_layers = kNMoE;
  belady_cfg.n_experts = kNExperts;
  belady_cfg.n_items = kNItems;
  belady_cfg.eviction_guidance_weight = guidance_weight;
  belady_cfg.eviction_guidance_rescue_cut = guidance_rescue_cut;
  belady_cfg.eviction_guidance_pcut = guidance_pcut;
  std::vector<uint8_t> cb_guidance;
  if (!guidance_file.empty()) {
    FILE* gf = std::fopen(guidance_file.c_str(), "rb");
    if (!gf) {
      std::fprintf(stderr, "failed to open guidance file %s\n", guidance_file.c_str());
      return 1;
    }
    const size_t want = static_cast<size_t>(tr.n_tokens) * kNItems;
    cb_guidance.resize(want);
    if (std::fread(cb_guidance.data(), 1, want, gf) != want) {
      std::fprintf(stderr, "short guidance file %s\n", guidance_file.c_str());
      std::fclose(gf);
      return 1;
    }
    std::fclose(gf);
  }
  const std::vector<uint8_t>* cb_ptr =
      cb_guidance.empty() ? nullptr : &cb_guidance;
  PolicyResult r_base, r_ema, r_belady, r_oracle, r_belady_oracle, r_cb, r_belady_cb;
  PolicyResult r_base_pf, r_cb_pf;
  ReplayCache(tr, base_cfg, cold_tail, "baseline", kGuideNone, oracle_h, nullptr, false, &r_base);
  ReplayCache(tr, guided_cfg, cold_tail, "crystalball_guidance", kGuideCb, oracle_h, cb_ptr, false, &r_cb);
  ReplayCache(tr, base_cfg, cold_tail, "crystalball_prefetch", kGuideCb, oracle_h, cb_ptr, true, &r_base_pf);
  ReplayCache(tr, guided_cfg, cold_tail, "crystalball_prefetch_guidance", kGuideCb, oracle_h, cb_ptr, true, &r_cb_pf);
  ReplayCache(tr, guided_cfg, cold_tail, "ema_guidance", kGuideEma, oracle_h, nullptr, false, &r_ema);
  ReplayCache(tr, belady_cfg, cold_tail, "belady_hazard", kGuideNone, oracle_h, nullptr, false, &r_belady);
  ReplayCache(tr, belady_cfg, cold_tail, "belady_crystalball", kGuideCb, oracle_h, cb_ptr, false, &r_belady_cb);
  ReplayCache(tr, guided_cfg, cold_tail, "oracle_guidance", kGuideOracle, oracle_h, nullptr, false, &r_oracle);
  ReplayCache(tr, belady_cfg, cold_tail, "belady_oracle", kGuideOracle, oracle_h, nullptr, false, &r_belady_oracle);

  TimingCfg tc_base;
  tc_base.lookahead_depth = 2;
  tc_base.ready_first_early = false;
  TimingCfg tc_wired = tc_base;
  tc_wired.lookahead_depth = 4;
  tc_wired.ready_first_early = false;
  TimingCfg tc_proj = tc_wired;
  tc_proj.ready_first_early = true;

  const double wait_base = SimulateWaitMs(r_base, tr.n_tokens, tc_base);
  const double wait_base_depth4 = SimulateWaitMs(r_base, tr.n_tokens, tc_wired);
  const double wait_new_cb = SimulateWaitMs(r_cb, tr.n_tokens, tc_wired);
  const double wait_new_cb_proj = SimulateWaitMs(r_cb, tr.n_tokens, tc_proj);
  const double wait_new_cb_pf = SimulateWaitMs(r_cb_pf, tr.n_tokens, tc_wired);
  const double wait_new_cb_pf_proj = SimulateWaitMs(r_cb_pf, tr.n_tokens, tc_proj);
  const double wait_new_ema = SimulateWaitMs(r_ema, tr.n_tokens, tc_wired);
  const double wait_new_belady = SimulateWaitMs(r_belady, tr.n_tokens, tc_wired);
  const double wait_new_belady_cb = SimulateWaitMs(r_belady_cb, tr.n_tokens, tc_wired);
  const double wait_new_oracle = SimulateWaitMs(r_oracle, tr.n_tokens, tc_wired);
  const double wait_new_belady_oracle =
      SimulateWaitMs(r_belady_oracle, tr.n_tokens, tc_wired);

  std::printf(
      "[nvme_mask_replay] split=%s tokens=%u reqs=%zu\n"
      "  baseline     hit=%.3f%% miss=%.3f%% cold_tail=%.3f%% wait=%.3f ms (depth4 wait=%.3f ms)\n"
      "  cb_guidance  hit=%.3f%% miss=%.3f%% cold_tail=%.3f%% wait=%.3f ms (proj early=%.3f ms)\n"
      "  cb_prefetch  hit=%.3f%% miss=%.3f%% cold_tail=%.3f%% wait=%.3f ms (proj early=%.3f ms) pf=%.2f MB/tok\n"
      "  ema_guidance hit=%.3f%% miss=%.3f%% cold_tail=%.3f%% wait=%.3f ms\n"
      "  belady_haz   hit=%.3f%% miss=%.3f%% cold_tail=%.3f%% wait=%.3f ms\n"
      "  belady_cb    hit=%.3f%% miss=%.3f%% cold_tail=%.3f%% wait=%.3f ms\n"
      "  oracle_guid  hit=%.3f%% miss=%.3f%% cold_tail=%.3f%% wait=%.3f ms\n"
      "  belady_oracle hit=%.3f%% miss=%.3f%% cold_tail=%.3f%% wait=%.3f ms\n",
      split.c_str(), tr.n_tokens, tr.req.size(), r_base.hit_rate * 100.0,
      r_base.miss_rate * 100.0, r_base.cold_tail_miss_rate * 100.0, wait_base,
      wait_base_depth4,
      r_cb.hit_rate * 100.0, r_cb.miss_rate * 100.0,
      r_cb.cold_tail_miss_rate * 100.0, wait_new_cb, wait_new_cb_proj,
      r_cb_pf.hit_rate * 100.0, r_cb_pf.miss_rate * 100.0,
      r_cb_pf.cold_tail_miss_rate * 100.0, wait_new_cb_pf, wait_new_cb_pf_proj,
      static_cast<double>(r_cb_pf.prefetch_bytes) / tr.n_tokens / (1024.0 * 1024.0),
      r_ema.hit_rate * 100.0, r_ema.miss_rate * 100.0,
      r_ema.cold_tail_miss_rate * 100.0, wait_new_ema,
      r_belady.hit_rate * 100.0, r_belady.miss_rate * 100.0,
      r_belady.cold_tail_miss_rate * 100.0, wait_new_belady,
      r_belady_cb.hit_rate * 100.0, r_belady_cb.miss_rate * 100.0,
      r_belady_cb.cold_tail_miss_rate * 100.0, wait_new_belady_cb,
      r_oracle.hit_rate * 100.0, r_oracle.miss_rate * 100.0,
      r_oracle.cold_tail_miss_rate * 100.0, wait_new_oracle,
      r_belady_oracle.hit_rate * 100.0, r_belady_oracle.miss_rate * 100.0,
      r_belady_oracle.cold_tail_miss_rate * 100.0, wait_new_belady_oracle);

  if (!json_out.empty()) {
    FILE* f = std::fopen(json_out.c_str(), "wb");
    if (f) {
      std::fprintf(f,
                   "{\n"
                   "  \"schema\": \"nc16.nvme_mask_replay.v1\",\n"
                   "  \"trace_dir\": \"%s\",\n"
                   "  \"split\": \"%s\",\n"
                   "  \"n_tokens\": %u,\n"
                   "  \"n_requests\": %zu,\n"
                   "  \"slots\": %llu,\n"
                   "  \"capacity_gib\": %.3f,\n"
                   "  \"mean_slab_bytes\": %.1f,\n"
                   "  \"cold_tail_median_freq\": %u,\n"
                   "  \"guidance_weight\": %.3f,\n"
                   "  \"guidance_file\": \"%s\",\n"
                   "  \"oracle_horizon_tokens\": %u,\n"
                   "  \"timing_model\": {\n"
                   "    \"gpu_token_ms\": %.2f,\n"
                   "    \"prologue_ms\": %.2f,\n"
                   "    \"bw_gbs\": %.2f,\n"
                   "    \"baseline_lookahead_depth\": 2,\n"
                   "    \"new_lookahead_depth\": 4,\n"
                   "    \"baseline_ready_first_early\": false,\n"
                   "    \"new_ready_first_early\": true\n"
                   "  },\n"
                   "  \"policies\": {\n",
                   trace_dir.c_str(), split.c_str(), tr.n_tokens, tr.req.size(),
                   static_cast<unsigned long long>(slots), capacity_gib,
                   kMeanSlabBytes, median_freq, guidance_weight,
                   guidance_file.c_str(), oracle_h,
                   tc_base.gpu_token_ms,
                   tc_base.prologue_ms, tc_base.bw_gbs);
      WritePolicyJson(f, r_base, tc_base, tr.n_tokens, false);
      WritePolicyJson(f, r_cb, tc_wired, tr.n_tokens, false);
      WritePolicyJson(f, r_base_pf, tc_wired, tr.n_tokens, false);
      WritePolicyJson(f, r_cb_pf, tc_wired, tr.n_tokens, false);
      WritePolicyJson(f, r_ema, tc_wired, tr.n_tokens, false);
      WritePolicyJson(f, r_belady, tc_wired, tr.n_tokens, false);
      WritePolicyJson(f, r_belady_cb, tc_wired, tr.n_tokens, false);
      WritePolicyJson(f, r_oracle, tc_wired, tr.n_tokens, false);
      WritePolicyJson(f, r_belady_oracle, tc_wired, tr.n_tokens, true);
      std::fprintf(f,
                   "  },\n"
                   "  \"delta_crystalball_guidance\": {\n"
                   "    \"hit_rate_pp\": %.6f,\n"
                   "    \"miss_rate_pp\": %.6f,\n"
                   "    \"cold_tail_miss_rate_pp\": %.6f,\n"
                   "    \"simulated_uring_wait_ms\": %.4f,\n"
                   "    \"simulated_uring_wait_proj_early_ms\": %.4f\n"
                   "  },\n"
                   "  \"delta_ema_guidance\": {\n"
                   "    \"hit_rate_pp\": %.6f,\n"
                   "    \"miss_rate_pp\": %.6f,\n"
                   "    \"cold_tail_miss_rate_pp\": %.6f,\n"
                   "    \"simulated_uring_wait_ms\": %.4f\n"
                   "  },\n"
                   "  \"delta_belady_hazard\": {\n"
                   "    \"hit_rate_pp\": %.6f,\n"
                   "    \"miss_rate_pp\": %.6f,\n"
                   "    \"cold_tail_miss_rate_pp\": %.6f,\n"
                   "    \"simulated_uring_wait_ms\": %.4f\n"
                   "  },\n"
                   "  \"delta_crystalball_prefetch_guidance\": {\n"
                   "    \"hit_rate_pp\": %.6f,\n"
                   "    \"miss_rate_pp\": %.6f,\n"
                   "    \"cold_tail_miss_rate_pp\": %.6f,\n"
                   "    \"simulated_uring_wait_ms\": %.4f,\n"
                   "    \"simulated_uring_wait_proj_early_ms\": %.4f\n"
                   "  },\n"
                   "  \"delta_belady_crystalball\": {\n"
                   "    \"hit_rate_pp\": %.6f,\n"
                   "    \"miss_rate_pp\": %.6f,\n"
                   "    \"cold_tail_miss_rate_pp\": %.6f,\n"
                   "    \"simulated_uring_wait_ms\": %.4f\n"
                   "  },\n"
                   "  \"delta_oracle_guidance\": {\n"
                   "    \"hit_rate_pp\": %.6f,\n"
                   "    \"miss_rate_pp\": %.6f,\n"
                   "    \"cold_tail_miss_rate_pp\": %.6f,\n"
                   "    \"simulated_uring_wait_ms\": %.4f\n"
                   "  },\n"
                   "  \"delta_belady_oracle\": {\n"
                   "    \"hit_rate_pp\": %.6f,\n"
                   "    \"miss_rate_pp\": %.6f,\n"
                   "    \"cold_tail_miss_rate_pp\": %.6f,\n"
                   "    \"simulated_uring_wait_ms\": %.4f\n"
                   "  }\n"
                   "}\n",
                   (r_cb.hit_rate - r_base.hit_rate) * 100.0,
                   (r_cb.miss_rate - r_base.miss_rate) * 100.0,
                   (r_cb.cold_tail_miss_rate - r_base.cold_tail_miss_rate) * 100.0,
                   wait_new_cb - wait_base,
                   wait_new_cb_proj - wait_base,
                   (r_ema.hit_rate - r_base.hit_rate) * 100.0,
                   (r_ema.miss_rate - r_base.miss_rate) * 100.0,
                   (r_ema.cold_tail_miss_rate - r_base.cold_tail_miss_rate) * 100.0,
                   wait_new_ema - wait_base,
                   (r_belady.hit_rate - r_base.hit_rate) * 100.0,
                   (r_belady.miss_rate - r_base.miss_rate) * 100.0,
                   (r_belady.cold_tail_miss_rate - r_base.cold_tail_miss_rate) * 100.0,
                   wait_new_belady - wait_base,
                   (r_cb_pf.hit_rate - r_base.hit_rate) * 100.0,
                   (r_cb_pf.miss_rate - r_base.miss_rate) * 100.0,
                   (r_cb_pf.cold_tail_miss_rate - r_base.cold_tail_miss_rate) * 100.0,
                   wait_new_cb_pf - wait_base,
                   wait_new_cb_pf_proj - wait_base,
                   (r_belady_cb.hit_rate - r_base.hit_rate) * 100.0,
                   (r_belady_cb.miss_rate - r_base.miss_rate) * 100.0,
                   (r_belady_cb.cold_tail_miss_rate - r_base.cold_tail_miss_rate) * 100.0,
                   wait_new_belady_cb - wait_base,
                   (r_oracle.hit_rate - r_base.hit_rate) * 100.0,
                   (r_oracle.miss_rate - r_base.miss_rate) * 100.0,
                   (r_oracle.cold_tail_miss_rate - r_base.cold_tail_miss_rate) * 100.0,
                   wait_new_oracle - wait_base,
                   (r_belady_oracle.hit_rate - r_base.hit_rate) * 100.0,
                   (r_belady_oracle.miss_rate - r_base.miss_rate) * 100.0,
                   (r_belady_oracle.cold_tail_miss_rate - r_base.cold_tail_miss_rate) * 100.0,
                   wait_new_belady_oracle - wait_base);
      std::fclose(f);
      std::printf("[nvme_mask_replay] wrote %s\n", json_out.c_str());
    }
  }
  return 0;
}
