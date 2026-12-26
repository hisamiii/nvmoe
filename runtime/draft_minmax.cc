// Copyright 2026 NemoChonk-16G Contributors
// Implementation of C++20 Unified Minmaxed Speculative Drafting & Verification
// Engine (OmniSuffix-2026 + 232 MiB Pruned DFlash2 + PEARL Async + NVMe-Sequoia
// Micro-Tree + SpecFit Mid-Layer Truncation + Exact GDP/DSA Rollback).

#include "draft_minmax.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <utility>

namespace nc16 {

namespace {

inline double NowUsF64() {
  using clk = std::chrono::steady_clock;
  return static_cast<double>(
             std::chrono::duration_cast<std::chrono::nanoseconds>(
                 clk::now().time_since_epoch())
                 .count()) *
         1e-3;
}

inline uint64_t SplitMix64Step(uint64_t x) {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}

inline uint64_t HashPrefixTokens(const int32_t* toks, uint32_t n) {
  uint64_t h = 0x517CC1B727220A95ULL ^ static_cast<uint64_t>(n);
  const uint32_t start = (n > 256u) ? (n - 256u) : 0u;
  for (uint32_t i = start; i < n; ++i) {
    h = SplitMix64Step(h ^ static_cast<uint64_t>(static_cast<uint32_t>(toks[i])));
  }
  return h;
}

inline double ClampProb(double p) {
  if (!std::isfinite(p) || p < 0.0) return 0.0;
  if (p > 1.0) return 1.0;
  return p;
}

// Conservative normalized entropy proxy from (p1, p2) when full row entropy
// is not supplied by the draft callback.
double EstimateNormalizedEntropyTwoTop(double p1, double p2,
                                       uint32_t vocab_size = 262144) {
  p1 = std::clamp(p1, 1e-7, 1.0 - 1e-7);
  p2 = std::clamp(p2, 0.0, 1.0 - p1);
  double rem = std::max(0.0, 1.0 - p1 - p2);
  double h = -p1 * std::log(p1);
  if (p2 > 1e-9) h -= p2 * std::log(p2);
  if (rem > 1e-9) {
    // Spread residual mass across an effective short tail of K_eff = 64 tokens
    // (tighter than uniform over 262K which overestimates entropy on sharp LLMs).
    const double k_eff = std::min<double>(64.0, std::max<double>(2.0, vocab_size - 2.0));
    h += -rem * std::log(rem / k_eff);
  }
  const double max_h = std::log(std::max<double>(2.0, 64.0));
  return std::clamp(h / max_h, 0.0, 1.0);
}

// Minimal deterministic JSON scalar extractors for DF2P0001 header parsing
// (zero external JSON dependency).
bool ExtractJsonU64(const std::string& js, const char* key, uint64_t* out) {
  std::string pat = std::string("\"") + key + "\"";
  size_t pos = js.find(pat);
  if (pos == std::string::npos) return false;
  pos = js.find(':', pos + pat.size());
  if (pos == std::string::npos) return false;
  ++pos;
  while (pos < js.size() && (js[pos] == ' ' || js[pos] == '\t')) ++pos;
  if (pos >= js.size() || js[pos] < '0' || js[pos] > '9') return false;
  uint64_t val = 0;
  while (pos < js.size() && js[pos] >= '0' && js[pos] <= '9') {
    val = val * 10ULL + static_cast<uint64_t>(js[pos] - '0');
    ++pos;
  }
  *out = val;
  return true;
}

bool ExtractJsonString(const std::string& js, const char* key, char* out,
                       size_t out_cap) {
  std::string pat = std::string("\"") + key + "\"";
  size_t pos = js.find(pat);
  if (pos == std::string::npos) return false;
  pos = js.find(':', pos + pat.size());
  if (pos == std::string::npos) return false;
  pos = js.find('"', pos + 1);
  if (pos == std::string::npos) return false;
  size_t end = js.find('"', pos + 1);
  if (end == std::string::npos) return false;
  size_t len = std::min(out_cap - 1, end - (pos + 1));
  std::memcpy(out, js.data() + pos + 1, len);
  out[len] = '\0';
  return true;
}

uint32_t CountJsonTensorEntries(const std::string& js) {
  size_t pos = js.find("\"tensors\"");
  if (pos == std::string::npos) return 0;
  uint32_t cnt = 0;
  size_t cur = pos;
  while ((cur = js.find("\"data_off\"", cur)) != std::string::npos) {
    ++cnt;
    cur += 10;
  }
  return cnt;
}

double InterpolateCurveField(const std::vector<BreakEvenPoint>& curve,
                             uint32_t k_total, int field) {
  if (curve.empty()) return 1.0;
  if (k_total <= curve.front().k) {
    if (field == 0) return curve.front().alpha_star_e2e;
    if (field == 1) return curve.front().m_cold_mib;
    return curve.front().t_step_ms;
  }
  for (size_t i = 0; i + 1 < curve.size(); ++i) {
    const auto& a = curve[i];
    const auto& b = curve[i + 1];
    if (k_total >= a.k && k_total <= b.k) {
      double t = static_cast<double>(k_total - a.k) /
                 static_cast<double>(std::max<uint32_t>(1u, b.k - a.k));
      double va = (field == 0) ? a.alpha_star_e2e
                               : ((field == 1) ? a.m_cold_mib : a.t_step_ms);
      double vb = (field == 0) ? b.alpha_star_e2e
                               : ((field == 1) ? b.m_cold_mib : b.t_step_ms);
      return va + t * (vb - va);
    }
  }
  const auto& last = curve.back();
  const auto& prev = curve[curve.size() >= 2 ? curve.size() - 2 : 0];
  double dk = static_cast<double>(std::max<uint32_t>(1u, last.k - prev.k));
  double va = (field == 0) ? prev.alpha_star_e2e
                           : ((field == 1) ? prev.m_cold_mib : prev.t_step_ms);
  double vb = (field == 0) ? last.alpha_star_e2e
                           : ((field == 1) ? last.m_cold_mib : last.t_step_ms);
  return vb + ((vb - va) / dk) * static_cast<double>(k_total - last.k);
}

int32_t ArgmaxRow(const float* row, uint32_t vocab_size) {
  int32_t best = 0;
  float best_val = row[0];
  for (uint32_t v = 1; v < vocab_size; ++v) {
    if (row[v] > best_val) {
      best_val = row[v];
      best = static_cast<int32_t>(v);
    }
  }
  return best;
}

}  // namespace

// ---------------------------------------------------------------------------
// DFlash2 Pruned Binary Header Parser & <= 16.00 GiB Memory Budget
// ---------------------------------------------------------------------------

bool ParseDFlash2PrunedHeader(const char* path, DFlash2PrunedHeader* out,
                              std::string* err) {
  if (!path || !out) {
    if (err) *err = "null path or out pointer";
    return false;
  }
  *out = DFlash2PrunedHeader{};

  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f.is_open()) {
    if (err) *err = std::string("failed to open ") + path;
    return false;
  }
  const std::streamoff fsize = f.tellg();
  if (fsize < 20) {
    if (err) *err = "file smaller than 20-byte DF2P0001 prefix";
    return false;
  }
  f.seekg(0, std::ios::beg);
  char magic[8] = {};
  uint32_t ver = 0;
  uint64_t hlen = 0;
  f.read(magic, 8);
  f.read(reinterpret_cast<char*>(&ver), sizeof(ver));
  f.read(reinterpret_cast<char*>(&hlen), sizeof(hlen));
  if (std::memcmp(magic, "DF2P0001", 8) != 0) {
    if (err) *err = "invalid DF2P0001 magic";
    return false;
  }
  if (ver != 1u || hlen == 0 || 20ULL + hlen > static_cast<uint64_t>(fsize)) {
    if (err) *err = "invalid DF2P0001 version or header length";
    return false;
  }
  std::string js(static_cast<size_t>(hlen), '\0');
  f.read(js.data(), static_cast<std::streamsize>(hlen));
  if (!f.good()) {
    if (err) *err = "failed reading DF2P0001 JSON header";
    return false;
  }

  out->version = ver;
  out->file_bytes = static_cast<uint64_t>(fsize);
  out->payload_bytes = static_cast<uint64_t>(fsize) - (20ULL + hlen);
  ExtractJsonString(js, "quant_scheme", out->quant_scheme,
                    sizeof(out->quant_scheme));
  uint64_t tmp = 0;
  if (ExtractJsonU64(js, "hidden_size", &tmp))
    out->hidden_size = static_cast<uint32_t>(tmp);
  if (ExtractJsonU64(js, "ffn_dim", &tmp))
    out->ffn_dim = static_cast<uint32_t>(tmp);
  if (ExtractJsonU64(js, "num_hidden_layers", &tmp))
    out->num_layers = static_cast<uint32_t>(tmp);
  if (ExtractJsonU64(js, "block_size", &tmp))
    out->block_size = static_cast<uint32_t>(tmp);
  if (ExtractJsonU64(js, "mask_token_id", &tmp))
    out->mask_token_id = static_cast<uint32_t>(tmp);
  out->n_tensors = CountJsonTensorEntries(js);
  out->valid = (out->hidden_size == 3072u && out->num_layers == 5u &&
                out->ffn_dim > 0u && out->n_tensors >= 78u);
  if (!out->valid && err) {
    *err = "DF2P0001 header failed NemoChonk-Nano DFlash2 geometry validation";
  }
  return out->valid;
}

DraftMemoryBudget ComputeDraftMemoryBudget(uint64_t dflash2_weights_bytes,
                                           uint64_t dflash2_kv_bytes,
                                           uint64_t omni_ram_bytes,
                                           uint64_t gdp_spec_ring_bytes,
                                           uint64_t dsa_rollback_bytes,
                                           uint64_t cap_bytes) {
  DraftMemoryBudget b;
  b.cap_bytes = cap_bytes;
  // Exact NC16-v5 verified component footprints (results/DFLASH2_PRUNE_SHOOTOUT.md Sec 5).
  constexpr uint64_t kMiB = 1024ULL * 1024ULL;
  b.dense_bf16_bytes = 4321ULL * kMiB;      // 4.220 GiB resident 72-sublayer dense BF16
  b.penumbra_lmhead_bytes = 1106ULL * kMiB;  // 1.080 GiB Penumbra Q4_G128 (shared w/ DFlash2!)
  b.dsa_gdp_io_bytes = 417ULL * kMiB;        // 0.407 GiB DSA KV hot + 15.1 MiB GDP + io_uring + staging
  const uint64_t rls_bytes = 37ULL * kMiB;   // 36.8 MiB compact fp16 Dual-EMA+RLS
  b.rls_omni_bytes = rls_bytes + omni_ram_bytes;
  b.dflash2_weights_bytes = dflash2_weights_bytes;
  b.dflash2_kv_scratch_bytes = dflash2_kv_bytes;
  b.gdp_spec_ring_bytes = gdp_spec_ring_bytes;
  b.dsa_kv_rollback_bytes = dsa_rollback_bytes;

  const uint64_t non_cache = b.dense_bf16_bytes + b.penumbra_lmhead_bytes +
                             b.dsa_gdp_io_bytes + b.rls_omni_bytes +
                             b.dflash2_weights_bytes +
                             b.dflash2_kv_scratch_bytes +
                             b.gdp_spec_ring_bytes + b.dsa_kv_rollback_bytes;

  constexpr uint64_t kSlabMeanBytes = 2959298ULL;  // 2.8222 MiB live NC16-v5 mean slab
  constexpr uint32_t kBaselineSlots = 3650u;
  if (non_cache < cap_bytes) {
    const uint64_t avail = cap_bytes - non_cache;
    b.expert_cache_slots = static_cast<uint32_t>(avail / kSlabMeanBytes);
    b.expert_cache_bytes =
        static_cast<uint64_t>(b.expert_cache_slots) * kSlabMeanBytes;
  } else {
    b.expert_cache_slots = 0;
    b.expert_cache_bytes = 0;
  }
  b.evicted_experts = (b.expert_cache_slots < kBaselineSlots)
                          ? (kBaselineSlots - b.expert_cache_slots)
                          : 0u;
  b.total_bytes = non_cache + b.expert_cache_bytes;
  b.within_cap = (b.total_bytes <= cap_bytes && b.expert_cache_slots >= 3300u);
  return b;
}

// ---------------------------------------------------------------------------
// Calibrated NC16-v5 Break-Even Curves (232.12 MiB DFlash2, +3.99 MiB/tok tax)
// ---------------------------------------------------------------------------

std::vector<BreakEvenPoint> DefaultNc16V5DFlash232Decode3566Curve() {
  // Base NC16-v5 decode_3650 + measured +3.99 MiB/tok RAM eviction tax (84 slots).
  return {
      {1, 129.45, 1.000, 1.000, 1.000, 41.25},
      {2, 257.80, 1.991, 1.908, 1.522, 62.78},
      {3, 384.80, 2.973, 2.771, 2.065, 85.18},
      {4, 510.12, 3.941, 3.606, 2.598, 107.17},
      {6, 756.95, 5.847, 5.218, 3.562, 146.93},
      {8, 997.48, 7.706, 6.774, 4.492, 185.30},
      {12, 1462.40, 11.297, 9.775, 6.318, 260.62},
      {16, 1899.20, 14.671, 12.635, 8.155, 336.39},
  };
}

std::vector<BreakEvenPoint> DefaultNc16V5DFlash232WarmRepo3566Curve() {
  // Warm-repo prefill_3650 + measured +3.99 MiB/tok eviction tax (84 slots).
  return {
      {1, 98.27, 1.000, 1.000, 1.000, 35.98},
      {2, 195.92, 1.994, 1.911, 1.430, 51.45},
      {3, 293.26, 2.984, 2.781, 1.910, 68.72},
      {4, 389.15, 3.960, 3.623, 2.385, 85.81},
      {6, 579.48, 5.897, 5.262, 3.264, 117.44},
      {8, 766.15, 7.796, 6.854, 4.132, 148.67},
      {12, 1129.70, 11.496, 9.947, 5.768, 207.53},
      {16, 1481.90, 15.080, 12.987, 7.374, 265.32},
  };
}

std::vector<BreakEvenPoint> DefaultNc16V5DFlash232Decode3403Curve() {
  // Conservative wired 3,403-slot decode + 3.99 MiB/tok tax.
  return {
      {1, 141.11, 1.000, 1.000, 1.000, 43.16},
      {2, 280.95, 1.991, 1.908, 1.546, 66.73},
      {3, 419.05, 2.970, 2.768, 2.102, 90.72},
      {4, 555.44, 3.936, 3.602, 2.648, 114.29},
      {6, 823.14, 5.833, 5.206, 3.654, 157.71},
      {8, 1083.73, 7.680, 6.752, 4.616, 199.23},
      {12, 1585.82, 11.238, 9.724, 6.510, 280.97},
      {16, 2056.49, 14.574, 12.551, 8.418, 363.32},
  };
}

// ---------------------------------------------------------------------------
// 100% Bit-Exact Tree Verifiers (Greedy & Stochastic Sequoia/Leviathan)
// ---------------------------------------------------------------------------

TreeVerifyResult VerifyTreeGreedyExact(const DraftTreeProposal& prop,
                                       const float* target_logits_flat,
                                       uint32_t vocab_size) {
  TreeVerifyResult res;
  if (!target_logits_flat || vocab_size == 0 || prop.num_nodes == 0) {
    return res;
  }
  const uint32_t W = std::min<uint32_t>(prop.num_nodes, kDraftMinmaxMaxK);
  uint32_t cur = 0;
  res.accepted_nodes[0] = 0;
  res.accepted_path_len = 1;

  while (true) {
    const float* logits =
        target_logits_flat + static_cast<size_t>(cur) * vocab_size;
    const int32_t tgt_tok = ArgmaxRow(logits, vocab_size);

    // Search all children of `cur` for an exact token match.
    int32_t matched_child = -1;
    uint32_t child_rank = 0;
    for (uint32_t c = cur + 1u; c < W; ++c) {
      if (prop.parent[c] == static_cast<int32_t>(cur)) {
        if (prop.tokens[c] == tgt_tok) {
          matched_child = static_cast<int32_t>(c);
          if (child_rank > 0) res.took_sibling_branch = true;
          break;
        }
        ++child_rank;
      }
    }

    res.emitted_tokens[res.emitted_count++] = tgt_tok;
    if (matched_child >= 0 && res.accepted_path_len < kDraftMinmaxMaxK) {
      res.accepted_draft_count++;
      res.accepted_nodes[res.accepted_path_len++] =
          static_cast<uint32_t>(matched_child);
      cur = static_cast<uint32_t>(matched_child);
      if (res.emitted_count >= kDraftMinmaxMaxK) break;
    } else {
      break;
    }
  }
  res.all_spine_accepted =
      (!res.took_sibling_branch && res.accepted_draft_count == prop.spine_len);
  return res;
}

TreeVerifyResult VerifyTreeStochasticExact(const DraftTreeProposal& prop,
                                           const float* target_probs_flat,
                                           uint32_t vocab_size, ExactRng* rng) {
  TreeVerifyResult res;
  if (!target_probs_flat || vocab_size == 0 || !rng || prop.num_nodes == 0) {
    return res;
  }
  const uint32_t W = std::min<uint32_t>(prop.num_nodes, kDraftMinmaxMaxK);
  std::vector<float> p_res(vocab_size);
  std::vector<float> p_adj(vocab_size);

  uint32_t cur = 0;
  res.accepted_nodes[0] = 0;
  res.accepted_path_len = 1;

  while (true) {
    const float* p_row =
        target_probs_flat + static_cast<size_t>(cur) * vocab_size;

    // Collect children of `cur` in topological order.
    uint32_t children[kDraftMinmaxMaxK];
    uint32_t n_ch = 0;
    for (uint32_t c = cur + 1u; c < W; ++c) {
      if (prop.parent[c] == static_cast<int32_t>(cur)) {
        children[n_ch++] = c;
      }
    }

    if (n_ch == 0) {
      // Leaf node: emit bonus token sampled directly from p_row.
      const int32_t bonus = rng->SampleCategorical(p_row, vocab_size);
      res.emitted_tokens[res.emitted_count++] = bonus;
      res.post_rng_state = rng->SaveState();
      break;
    }

    // Fast exact single-child path (identical to Leviathan et al. 2023).
    if (n_ch == 1u) {
      const uint32_t c = children[0];
      const int32_t x = prop.tokens[c];
      const double p_x =
          (x >= 0 && static_cast<uint32_t>(x) < vocab_size) ? p_row[x] : 0.0;
      double q_x = 1.0;
      const float* q_full = nullptr;
      if (!prop.full_dists.empty() && prop.vocab_size == vocab_size &&
          static_cast<size_t>(c + 1u) * vocab_size <= prop.full_dists.size()) {
        q_full = prop.full_dists.data() + static_cast<size_t>(c) * vocab_size;
        q_x = (x >= 0 && static_cast<uint32_t>(x) < vocab_size) ? q_full[x]
                                                                : 0.0;
      } else if (prop.step_probs[c] > 0.0f && prop.step_probs[c] <= 1.0f) {
        // Single-point / Dirac proposal with mass 1.0 on x is always lossless
        // when residual adjusts only at x (q(x)=1 -> accept prob = p(x)).
        q_x = 1.0;
      }
      const double accept_p =
          (q_x <= 0.0) ? 0.0 : std::min(1.0, p_x / q_x);
      const double u = rng->NextUniform01();
      if (u < accept_p) {
        res.emitted_tokens[res.emitted_count++] = x;
        res.accepted_draft_count++;
        res.accepted_nodes[res.accepted_path_len++] = c;
        res.post_rng_state = rng->SaveState();
        cur = c;
        if (res.emitted_count >= kDraftMinmaxMaxK) break;
        continue;
      }
      // Reject: sample from exact normalized residual max(0, p - q).
      double sum_r = 0.0;
      if (q_full != nullptr) {
        for (uint32_t v = 0; v < vocab_size; ++v) {
          float diff = p_row[v] - q_full[v];
          p_adj[v] = (diff > 0.0f) ? diff : 0.0f;
          sum_r += p_adj[v];
        }
      } else {
        for (uint32_t v = 0; v < vocab_size; ++v) {
          p_adj[v] = (static_cast<int32_t>(v) == x) ? 0.0f : p_row[v];
          sum_r += p_adj[v];
        }
      }
      int32_t corr = 0;
      if (sum_r > 1e-12) {
        const float inv = static_cast<float>(1.0 / sum_r);
        for (uint32_t v = 0; v < vocab_size; ++v) p_adj[v] *= inv;
        corr = rng->SampleCategorical(p_adj.data(), vocab_size);
      } else {
        corr = rng->SampleCategorical(p_row, vocab_size);
      }
      res.emitted_tokens[res.emitted_count++] = corr;
      res.post_rng_state = rng->SaveState();
      break;
    }

    // Multi-child tree fork: exact Sequoia sampling-without-replacement!
    // Each child c_r proposes a distinct token x_r with Dirac mass 1 at x_r:
    //   Accept x_r with probability p_res[x_r];
    //   If rejected, zero p_res[x_r] and renormalize p_res (exact conditional
    //   distribution given X != x_r!).
    // Proof of exactness by telescoping induction:
    //   P(emit x_1) = p(x_1)
    //   P(emit x_2) = (1 - p(x_1)) * (p(x_2) / (1 - p(x_1))) = p(x_2)
    //   P(emit v not in children) = prod_r (1 - p_res_r(x_r)) * p(v) / (1 - sum p(x_r)) = p(v)!
    std::memcpy(p_res.data(), p_row, static_cast<size_t>(vocab_size) * sizeof(float));
    double rem_mass = 1.0;
    int32_t accepted_child = -1;
    for (uint32_t r = 0; r < n_ch; ++r) {
      const uint32_t c = children[r];
      const int32_t x = prop.tokens[c];
      if (x < 0 || static_cast<uint32_t>(x) >= vocab_size || rem_mass <= 1e-12) {
        continue;
      }
      const double p_x = static_cast<double>(p_res[x]);
      const double accept_p = std::clamp(p_x / rem_mass, 0.0, 1.0);
      const double u = rng->NextUniform01();
      if (u < accept_p) {
        accepted_child = static_cast<int32_t>(c);
        if (r > 0) res.took_sibling_branch = true;
        res.emitted_tokens[res.emitted_count++] = x;
        res.accepted_draft_count++;
        res.accepted_nodes[res.accepted_path_len++] = c;
        res.post_rng_state = rng->SaveState();
        break;
      }
      // Remove x's mass from residual distribution for subsequent siblings.
      rem_mass -= p_x;
      p_res[x] = 0.0f;
    }

    if (accepted_child >= 0) {
      cur = static_cast<uint32_t>(accepted_child);
      if (res.emitted_count >= kDraftMinmaxMaxK) break;
      continue;
    }

    // All siblings rejected: sample exactly from normalized residual p_res.
    int32_t corr = 0;
    if (rem_mass > 1e-12) {
      const float inv = static_cast<float>(1.0 / rem_mass);
      for (uint32_t v = 0; v < vocab_size; ++v) p_adj[v] = p_res[v] * inv;
      corr = rng->SampleCategorical(p_adj.data(), vocab_size);
    } else {
      corr = rng->SampleCategorical(p_row, vocab_size);
    }
    res.emitted_tokens[res.emitted_count++] = corr;
    res.post_rng_state = rng->SaveState();
    break;
  }

  res.all_spine_accepted =
      (!res.took_sibling_branch && res.accepted_draft_count == prop.spine_len);
  return res;
}

// ---------------------------------------------------------------------------
// Exact Twig Tree-WY for Gated DeltaProduct (gdp_hh=3) Against Immutable S_pre
// ---------------------------------------------------------------------------

void DeltaProductTreeVerifyExact(
    uint32_t heads, uint32_t kdim, uint32_t vdim, uint32_t hh,
    uint32_t num_nodes, const int32_t* parent, const float* s_pre,
    const float* q_all, const float* k_all, const float* v_all,
    const float* beta_all, const float* alpha_all, float* out_y_all,
    const uint32_t* commit_path, uint32_t commit_path_len,
    float* out_s_commit) {
  if (num_nodes == 0 || !s_pre || !q_all || !k_all || !v_all || !beta_all ||
      !alpha_all || !out_y_all) {
    return;
  }
  const uint32_t M = num_nodes * hh;  // Micro-nodes: (node v, step h) -> v*hh + h
  const size_t kv_stride = static_cast<size_t>(kdim) * vdim;

  // Build ancestor table for the 3W micro-tree:
  //   micro_parent(v, 0) = (parent[v] < 0) ? -1 : parent[v]*hh + (hh - 1)
  //   micro_parent(v, h) = v*hh + (h - 1) for h >= 1
  std::vector<int32_t> m_parent(M, -1);
  for (uint32_t v = 0; v < num_nodes; ++v) {
    m_parent[v * hh + 0u] =
        (parent && parent[v] >= 0)
            ? (parent[v] * static_cast<int32_t>(hh) + static_cast<int32_t>(hh - 1u))
            : -1;
    for (uint32_t h = 1u; h < hh; ++h) {
      m_parent[v * hh + h] = static_cast<int32_t>(v * hh + h - 1u);
    }
  }

  // Strictly-ancestor relation anc[a * M + b] = 1 iff micro-node a is a strict
  // ancestor of micro-node b, plus path decay product gamma_prod[a * M + b].
  std::vector<uint8_t> is_anc(static_cast<size_t>(M) * M, 0);
  std::vector<uint8_t> is_anc_eq(static_cast<size_t>(M) * M, 0);
  for (uint32_t b = 0; b < M; ++b) {
    is_anc_eq[static_cast<size_t>(b) * M + b] = 1;
    int32_t cur = m_parent[b];
    while (cur >= 0) {
      is_anc[static_cast<size_t>(cur) * M + b] = 1;
      is_anc_eq[static_cast<size_t>(cur) * M + b] = 1;
      cur = m_parent[static_cast<size_t>(cur)];
    }
  }

  // Per-head parallel Twig WY solve against ONE immutable S_pre[h]:
  //   For each micro-node m = (v, r):
  //     gamma_m = (r == 0) ? alpha[v, h] : 1.0
  //     P_m = prod_{a <= m along root..m} gamma_a
  //     (I + G) U = D_beta (V - P_m K S_pre), where
  //     G_{m, a} = beta_m * (P_m / P_a) * (k_m . k_a) for strict ancestor a < m.
  //   Then S_m = P_m S_pre + sum_{a <= m} (P_m / P_a) k_a u_a^T,
  //   and output at node v (after micro-step m = v*hh + hh - 1):
  //     y_v = q_v^T S_m = P_m (q_v^T S_pre) + sum_{a <= m} (P_m / P_a) (q_v . k_a) u_a.
  std::vector<double> P_m(M, 1.0);
  std::vector<double> u_mat(static_cast<size_t>(M) * vdim, 0.0);
  std::vector<double> q_s_pre(vdim, 0.0);

  for (uint32_t hd = 0; hd < heads; ++hd) {
    const float* S0 = s_pre + static_cast<size_t>(hd) * kv_stride;

    // 1. Cumulative root-to-node decay P_m
    for (uint32_t m = 0; m < M; ++m) {
      const uint32_t v = m / hh;
      const uint32_t r = m % hh;
      const double g = (r == 0u) ? static_cast<double>(alpha_all[v * heads + hd])
                                 : 1.0;
      const int32_t mp = m_parent[m];
      P_m[m] = (mp >= 0) ? (P_m[static_cast<size_t>(mp)] * g) : g;
    }

    // 2. Forward triangular solve (I + G) U = D_beta (V - D_P K S_pre)
    for (uint32_t m = 0; m < M; ++m) {
      const uint32_t v = m / hh;
      const uint32_t r = m % hh;
      const float* km =
          k_all + ((static_cast<size_t>(v) * heads + hd) * hh + r) * kdim;
      const float* vm =
          v_all + ((static_cast<size_t>(v) * heads + hd) * hh + r) * vdim;
      const double bm = static_cast<double>(
          beta_all[(static_cast<size_t>(v) * heads + hd) * hh + r]);
      double* um = u_mat.data() + static_cast<size_t>(m) * vdim;

      // rhs = vm - P_m * (km^T S_pre)
      for (uint32_t j = 0; j < vdim; ++j) {
        double dot = 0.0;
        for (uint32_t i = 0; i < kdim; ++i) {
          dot += static_cast<double>(km[i]) *
                 static_cast<double>(S0[static_cast<size_t>(i) * vdim + j]);
        }
        um[j] = static_cast<double>(vm[j]) - P_m[m] * dot;
      }

      // Subtract strict ancestors a < m along the tree path
      for (uint32_t a = 0; a < m; ++a) {
        if (!is_anc[static_cast<size_t>(a) * M + m]) continue;
        const uint32_t va = a / hh;
        const uint32_t ra = a % hh;
        const float* ka =
            k_all + ((static_cast<size_t>(va) * heads + hd) * hh + ra) * kdim;
        double kk = 0.0;
        for (uint32_t i = 0; i < kdim; ++i) {
          kk += static_cast<double>(km[i]) * static_cast<double>(ka[i]);
        }
        const double coef = (P_m[m] / P_m[a]) * kk;
        const double* ua = u_mat.data() + static_cast<size_t>(a) * vdim;
        for (uint32_t j = 0; j < vdim; ++j) {
          um[j] -= coef * ua[j];
        }
      }

      for (uint32_t j = 0; j < vdim; ++j) {
        um[j] *= bm;
      }
    }

    // 3. Emit exact node outputs y_v for all W tree nodes
    for (uint32_t v = 0; v < num_nodes; ++v) {
      const uint32_t m_end = v * hh + (hh - 1u);
      const float* qv =
          q_all + (static_cast<size_t>(v) * heads + hd) * kdim;
      float* yv =
          out_y_all + (static_cast<size_t>(v) * heads + hd) * vdim;

      for (uint32_t j = 0; j < vdim; ++j) {
        double dot = 0.0;
        for (uint32_t i = 0; i < kdim; ++i) {
          dot += static_cast<double>(qv[i]) *
                 static_cast<double>(S0[static_cast<size_t>(i) * vdim + j]);
        }
        q_s_pre[j] = P_m[m_end] * dot;
      }

      for (uint32_t a = 0; a <= m_end; ++a) {
        if (!is_anc_eq[static_cast<size_t>(a) * M + m_end]) continue;
        const uint32_t va = a / hh;
        const uint32_t ra = a % hh;
        const float* ka =
            k_all + ((static_cast<size_t>(va) * heads + hd) * hh + ra) * kdim;
        double qk = 0.0;
        for (uint32_t i = 0; i < kdim; ++i) {
          qk += static_cast<double>(qv[i]) * static_cast<double>(ka[i]);
        }
        const double coef = (P_m[m_end] / P_m[a]) * qk;
        const double* ua = u_mat.data() + static_cast<size_t>(a) * vdim;
        for (uint32_t j = 0; j < vdim; ++j) {
          q_s_pre[j] += coef * ua[j];
        }
      }

      for (uint32_t j = 0; j < vdim; ++j) {
        yv[j] = static_cast<float>(q_s_pre[j]);
      }
    }

    // 4. Single-pass exact accepted-path state commit into out_s_commit!
    if (out_s_commit && commit_path && commit_path_len > 0) {
      const uint32_t v_last = commit_path[commit_path_len - 1u];
      const uint32_t m_end = v_last * hh + (hh - 1u);
      float* S_out = out_s_commit + static_cast<size_t>(hd) * kv_stride;
      for (size_t idx = 0; idx < kv_stride; ++idx) {
        S_out[idx] = static_cast<float>(P_m[m_end] * static_cast<double>(S0[idx]));
      }
      for (uint32_t p = 0; p < commit_path_len; ++p) {
        const uint32_t vp = commit_path[p];
        for (uint32_t r = 0; r < hh; ++r) {
          const uint32_t a = vp * hh + r;
          const double dec = P_m[m_end] / P_m[a];
          const float* ka =
              k_all + ((static_cast<size_t>(vp) * heads + hd) * hh + r) * kdim;
          const double* ua = u_mat.data() + static_cast<size_t>(a) * vdim;
          for (uint32_t i = 0; i < kdim; ++i) {
            const double ki = dec * static_cast<double>(ka[i]);
            float* s_row = S_out + static_cast<size_t>(i) * vdim;
            for (uint32_t j = 0; j < vdim; ++j) {
              s_row[j] = static_cast<float>(static_cast<double>(s_row[j]) +
                                            ki * ua[j]);
            }
          }
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Exact 8-Layer DSA Hot-KV Speculative Rollback Ring
// ---------------------------------------------------------------------------

DsaKvRollbackRing::DsaKvRollbackRing(uint32_t n_layers, uint32_t max_k,
                                     uint32_t kv_dim)
    : n_layers_(n_layers),
      max_k_(max_k),
      kv_dim_(kv_dim),
      capacity_(n_layers * max_k) {
  meta_.resize(capacity_);
  saved_k_.resize(static_cast<size_t>(capacity_) * kv_dim_);
  saved_v_.resize(static_cast<size_t>(capacity_) * kv_dim_);
}

void DsaKvRollbackRing::BeginStep() { saved_count_ = 0; }

int DsaKvRollbackRing::SaveBeforeWrite(uint32_t dsa_layer, uint32_t tok_idx,
                                       uint32_t slot_pos, const float* prev_k,
                                       const float* prev_v) {
  if (saved_count_ >= capacity_ || !prev_k || !prev_v) return -1;
  const uint32_t idx = saved_count_++;
  meta_[idx] = {static_cast<uint16_t>(dsa_layer), static_cast<uint16_t>(tok_idx),
                slot_pos};
  std::memcpy(saved_k_.data() + static_cast<size_t>(idx) * kv_dim_, prev_k,
              static_cast<size_t>(kv_dim_) * sizeof(float));
  std::memcpy(saved_v_.data() + static_cast<size_t>(idx) * kv_dim_, prev_v,
              static_cast<size_t>(kv_dim_) * sizeof(float));
  return 0;
}

uint32_t DsaKvRollbackRing::CommitOrRollback(uint32_t n_accepted_inputs,
                                             float* dsa_hot_kv_host,
                                             uint32_t max_hot_kv_tokens) {
  if (!dsa_hot_kv_host || max_hot_kv_tokens == 0 || saved_count_ == 0) {
    saved_count_ = 0;
    return 0;
  }
  const uint64_t layer_floats =
      static_cast<uint64_t>(max_hot_kv_tokens) * kv_dim_;
  uint32_t restored = 0;
  // Walk strictly in REVERSE write order so multi-wrap writes restore exact pre-step bits!
  for (uint32_t i = saved_count_; i > 0; --i) {
    const auto& s = meta_[i - 1u];
    if (s.tok_idx < n_accepted_inputs) continue;
    float* k_dst =
        dsa_hot_kv_host +
        (static_cast<uint64_t>(s.dsa_layer) * 2ULL) * layer_floats +
        static_cast<uint64_t>(s.slot_pos) * kv_dim_;
    float* v_dst =
        dsa_hot_kv_host +
        (static_cast<uint64_t>(s.dsa_layer) * 2ULL + 1ULL) * layer_floats +
        static_cast<uint64_t>(s.slot_pos) * kv_dim_;
    std::memcpy(k_dst, saved_k_.data() + static_cast<size_t>(i - 1u) * kv_dim_,
                static_cast<size_t>(kv_dim_) * sizeof(float));
    std::memcpy(v_dst, saved_v_.data() + static_cast<size_t>(i - 1u) * kv_dim_,
                static_cast<size_t>(kv_dim_) * sizeof(float));
    ++restored;
  }
  if (restored > 0) rollback_count_++;
  saved_count_ = 0;
  return restored;
}

uint32_t DsaKvRollbackRing::CommitOrRollbackTree(const uint32_t* accepted_nodes,
                                                 uint32_t path_len,
                                                 float* dsa_hot_kv_host,
                                                 uint32_t max_hot_kv_tokens,
                                                 uint32_t token_pos_start) {
  if (!dsa_hot_kv_host || max_hot_kv_tokens == 0 || saved_count_ == 0 ||
      !accepted_nodes || path_len == 0) {
    saved_count_ = 0;
    return 0;
  }
  // 1. Copy accepted node KV vectors into temporary staging before full restore.
  const uint64_t layer_floats =
      static_cast<uint64_t>(max_hot_kv_tokens) * kv_dim_;
  std::vector<float> acc_k(static_cast<size_t>(n_layers_) * path_len * kv_dim_);
  std::vector<float> acc_v(static_cast<size_t>(n_layers_) * path_len * kv_dim_);
  std::vector<uint8_t> has_acc(static_cast<size_t>(n_layers_) * path_len, 0);

  for (uint32_t i = 0; i < saved_count_; ++i) {
    const auto& s = meta_[i];
    for (uint32_t p = 0; p < path_len; ++p) {
      if (s.tok_idx == accepted_nodes[p]) {
        const float* k_src =
            dsa_hot_kv_host +
            (static_cast<uint64_t>(s.dsa_layer) * 2ULL) * layer_floats +
            static_cast<uint64_t>(s.slot_pos) * kv_dim_;
        const float* v_src =
            dsa_hot_kv_host +
            (static_cast<uint64_t>(s.dsa_layer) * 2ULL + 1ULL) * layer_floats +
            static_cast<uint64_t>(s.slot_pos) * kv_dim_;
        const size_t off =
            (static_cast<size_t>(s.dsa_layer) * path_len + p) * kv_dim_;
        std::memcpy(acc_k.data() + off, k_src,
                    static_cast<size_t>(kv_dim_) * sizeof(float));
        std::memcpy(acc_v.data() + off, v_src,
                    static_cast<size_t>(kv_dim_) * sizeof(float));
        has_acc[static_cast<size_t>(s.dsa_layer) * path_len + p] = 1;
        break;
      }
    }
  }

  // 2. Restore ALL pre-step slots in reverse order (exact clean slate).
  uint32_t restored = CommitOrRollback(0u, dsa_hot_kv_host, max_hot_kv_tokens);

  // 3. Re-write ONLY the accepted path compactly into [token_pos_start + p].
  for (uint32_t l = 0; l < n_layers_; ++l) {
    for (uint32_t p = 0; p < path_len; ++p) {
      if (!has_acc[static_cast<size_t>(l) * path_len + p]) continue;
      const uint32_t sp = (token_pos_start + p) % max_hot_kv_tokens;
      float* k_dst = dsa_hot_kv_host +
                     (static_cast<uint64_t>(l) * 2ULL) * layer_floats +
                     static_cast<uint64_t>(sp) * kv_dim_;
      float* v_dst = dsa_hot_kv_host +
                     (static_cast<uint64_t>(l) * 2ULL + 1ULL) * layer_floats +
                     static_cast<uint64_t>(sp) * kv_dim_;
      const size_t off = (static_cast<size_t>(l) * path_len + p) * kv_dim_;
      std::memcpy(k_dst, acc_k.data() + off,
                  static_cast<size_t>(kv_dim_) * sizeof(float));
      std::memcpy(v_dst, acc_v.data() + off,
                  static_cast<size_t>(kv_dim_) * sizeof(float));
    }
  }
  return restored;
}

uint64_t DsaKvRollbackRing::MemoryBytes() const {
  return meta_.capacity() * sizeof(SavedSlot) +
         (saved_k_.capacity() + saved_v_.capacity()) * sizeof(float);
}

// ---------------------------------------------------------------------------
// SSD MoE Expert-Union Batching Helper
// ---------------------------------------------------------------------------

ExpertUnionLayerStats BatchExpertUnionLayer(const int32_t* topk_ids_flat,
                                            uint32_t k_tokens, uint32_t topk,
                                            const uint8_t* resident_mask_512,
                                            uint32_t n_experts) {
  ExpertUnionLayerStats st;
  if (!topk_ids_flat || k_tokens == 0 || topk == 0) return st;
  const uint32_t k = std::min<uint32_t>(k_tokens, kDraftMinmaxMaxK);
  st.k_tokens = k;
  st.raw_requests = k * topk;

  uint8_t seen[512] = {};
  for (uint32_t t = 0; t < k; ++t) {
    uint32_t dm = 0;
    for (uint32_t j = 0; j < topk; ++j) {
      const int32_t e = topk_ids_flat[t * topk + j];
      if (e < 0 || static_cast<uint32_t>(e) >= n_experts ||
          static_cast<uint32_t>(e) >= 512u) {
        continue;
      }
      const bool is_cold =
          (resident_mask_512 == nullptr) ? true : (resident_mask_512[e] == 0u);
      if (is_cold) st.raw_cold_misses++;
      if (!seen[e]) {
        seen[e] = 1;
        if (st.unique_experts < kDraftMinmaxMaxK * 10u) {
          st.unique_expert_ids[st.unique_experts] = e;
          st.unique_is_cold[st.unique_experts] = is_cold ? 1u : 0u;
          st.unique_experts++;
        }
        if (is_cold) {
          st.union_cold_misses++;
          dm++;
        }
      }
    }
    st.marginal_cold[t] = dm;
  }
  st.cold_reads_saved = (st.raw_cold_misses > st.union_cold_misses)
                            ? (st.raw_cold_misses - st.union_cold_misses)
                            : 0u;
  return st;
}

// ---------------------------------------------------------------------------
// Async DFlash2 NPU Draft Worker (Event-Driven, Zero Busy-Spin)
// ---------------------------------------------------------------------------

AsyncDFlash2Worker::AsyncDFlash2Worker() = default;
AsyncDFlash2Worker::~AsyncDFlash2Worker() { Stop(); }

void AsyncDFlash2Worker::Start(DFlash2BlockCallback cb) {
  Stop();
  {
    std::lock_guard<std::mutex> lk(mu_);
    cb_ = std::move(cb);
    stop_requested_ = false;
    has_pending_ = false;
    has_result_ = false;
    next_job_id_ = 1;
    cancelled_up_to_ = 0;
    last_finished_id_ = 0;
  }
  running_.store(true, std::memory_order_release);
  thread_ = std::thread(&AsyncDFlash2Worker::WorkerLoop, this);
}

void AsyncDFlash2Worker::Stop() {
  if (!running_.load(std::memory_order_acquire) && !thread_.joinable()) return;
  {
    std::lock_guard<std::mutex> lk(mu_);
    stop_requested_ = true;
    has_pending_ = false;
  }
  cv_req_.notify_all();
  cv_done_.notify_all();
  if (thread_.joinable()) thread_.join();
  running_.store(false, std::memory_order_release);
}

uint64_t AsyncDFlash2Worker::Submit(const int32_t* context,
                                    uint32_t context_len,
                                    uint32_t max_block_len,
                                    uint64_t prefix_hash) {
  if (!running_.load(std::memory_order_acquire)) return 0;
  uint64_t jid = 0;
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (stop_requested_ || !cb_) return 0;
    jid = next_job_id_++;
    pending_id_ = jid;
    pending_hash_ = prefix_hash;
    pending_block_len_ = std::min<uint32_t>(max_block_len, kDraftMinmaxMaxK);
    pending_ctx_.assign(context, context + context_len);
    has_pending_ = true;
    has_result_ = false;
  }
  cv_req_.notify_one();
  return jid;
}

void AsyncDFlash2Worker::Cancel(uint64_t job_id) {
  std::lock_guard<std::mutex> lk(mu_);
  if (job_id > cancelled_up_to_) cancelled_up_to_ = job_id;
  if (has_pending_ && pending_id_ <= cancelled_up_to_) has_pending_ = false;
  if (has_result_ && result_id_ <= cancelled_up_to_) has_result_ = false;
}

bool AsyncDFlash2Worker::IsReady(uint64_t job_id) const {
  std::lock_guard<std::mutex> lk(mu_);
  return has_result_ && result_id_ == job_id && job_id > cancelled_up_to_;
}

bool AsyncDFlash2Worker::WaitResult(uint64_t job_id,
                                    DFlash2CandidateBlock* out_block,
                                    uint64_t* out_prefix_hash) {
  if (job_id == 0) return false;
  std::unique_lock<std::mutex> lk(mu_);
  cv_done_.wait(lk, [&]() {
    return stop_requested_ || job_id <= cancelled_up_to_ ||
           (has_result_ && result_id_ == job_id) || last_finished_id_ >= job_id;
  });
  if (stop_requested_ || job_id <= cancelled_up_to_ || !has_result_ ||
      result_id_ != job_id) {
    return false;
  }
  if (out_block) *out_block = result_block_;
  if (out_prefix_hash) *out_prefix_hash = result_hash_;
  has_result_ = false;
  return true;
}

void AsyncDFlash2Worker::WorkerLoop() {
  while (true) {
    uint64_t jid = 0;
    uint64_t phash = 0;
    uint32_t blen = 0;
    std::vector<int32_t> ctx;
    DFlash2BlockCallback cb_local;
    {
      std::unique_lock<std::mutex> lk(mu_);
      cv_req_.wait(lk, [&]() { return stop_requested_ || has_pending_; });
      if (stop_requested_) break;
      jid = pending_id_;
      phash = pending_hash_;
      blen = pending_block_len_;
      ctx.swap(pending_ctx_);
      has_pending_ = false;
      if (jid <= cancelled_up_to_ || !cb_) {
        last_finished_id_ = std::max(last_finished_id_, jid);
        cv_done_.notify_all();
        continue;
      }
      cb_local = cb_;
    }

    const double t0 = NowUsF64();
    DFlash2CandidateBlock blk =
        cb_local(ctx.data(), static_cast<uint32_t>(ctx.size()), blen);
    const double dt = NowUsF64() - t0;
    if (blk.draft_latency_us <= 0.0) blk.draft_latency_us = dt;
    if (blk.count > kDraftMinmaxMaxK) blk.count = kDraftMinmaxMaxK;

    {
      std::lock_guard<std::mutex> lk(mu_);
      last_finished_id_ = std::max(last_finished_id_, jid);
      if (!stop_requested_ && jid > cancelled_up_to_ && !has_pending_) {
        result_id_ = jid;
        result_hash_ = phash;
        result_block_ = std::move(blk);
        has_result_ = true;
      }
    }
    completed_jobs_.fetch_add(1, std::memory_order_relaxed);
    cv_done_.notify_all();
  }
}

// ---------------------------------------------------------------------------
// Unified Minmaxed Hybrid Drafting Engine (DraftMinmaxEngine)
// ---------------------------------------------------------------------------

DraftMinmaxEngine::DraftMinmaxEngine(const DraftMinmaxConfig& cfg)
    : cfg_(cfg),
      omni_(cfg.omni_cfg),
      dsa_rollback_(kDraftMinmaxDsaLayers,
                    std::min<uint32_t>(cfg.max_k, kDraftMinmaxMaxK),
                    kDraftMinmaxDsaKvDim),
      online_cal_(cfg.dflash2_cal_init) {
  cfg_.max_k = std::clamp<uint32_t>(cfg_.max_k, 1u, kDraftMinmaxMaxK);
  cfg_.dflash2_block_len =
      std::clamp<uint32_t>(cfg_.dflash2_block_len, 1u, kDraftMinmaxMaxK);
  curve_ = cfg_.use_repo_curve ? DefaultNc16V5DFlash232WarmRepo3566Curve()
                               : DefaultNc16V5DFlash232Decode3566Curve();
  omni_.SetBreakEvenCurve(curve_);
  stats_.online_dflash_cal = online_cal_;
  stats_.orchestrator_ram_bytes = OrchestratorRamBytes();
}

DraftMinmaxEngine::~DraftMinmaxEngine() { async_worker_.Stop(); }

bool DraftMinmaxEngine::LoadDFlash2Manifest(const char* path,
                                            std::string* err) {
  DFlash2PrunedHeader h;
  if (!ParseDFlash2PrunedHeader(path, &h, err)) return false;
  dflash_hdr_ = h;
  cfg_.dflash2_weights_bytes = h.file_bytes;
  cfg_.dflash2_kv_bytes = h.kv_scratch_bytes;
  if (h.block_size >= 1u && h.block_size <= kDraftMinmaxMaxK) {
    cfg_.dflash2_block_len = h.block_size;
  }
  return true;
}

void DraftMinmaxEngine::SetDFlash2Callback(DFlash2BlockCallback cb) {
  ClearPearlCache();
  dflash_cb_ = std::move(cb);
  if (cfg_.enable_pearl_async && dflash_cb_) {
    async_worker_.Start(dflash_cb_);
  } else {
    async_worker_.Stop();
  }
}

void DraftMinmaxEngine::Reset(bool clear_corpus, bool clear_persistent_recap) {
  ClearPearlCache();
  omni_.Reset(clear_corpus, clear_persistent_recap);
  session_tokens_.clear();
  dsa_rollback_.BeginStep();
  online_cal_ = cfg_.dflash2_cal_init;
  cascade_u_ema_ = 1.0;
  cascade_obs_ = 0;
  cascade_cooldown_remaining_ = 0;
  cascade_backoff_len_ = 1;
  ema_dflash_tok_s_ = 1000.0 / StepTimeMs(1u) * 1.15;
  total_propose_us_ = 0.0;
  stats_ = DraftMinmaxStats{};
  stats_.online_dflash_cal = online_cal_;
  stats_.orchestrator_ram_bytes = OrchestratorRamBytes();
}

void DraftMinmaxEngine::SetBreakEvenCurve(
    const std::vector<BreakEvenPoint>& curve) {
  if (curve.empty()) return;
  curve_ = curve;
  omni_.SetBreakEvenCurve(curve_);
}

double DraftMinmaxEngine::AlphaStarE2E(uint32_t k_total) const {
  return InterpolateCurveField(curve_, k_total, 0);
}

double DraftMinmaxEngine::MColdMiB(uint32_t k_total) const {
  return InterpolateCurveField(curve_, k_total, 1);
}

double DraftMinmaxEngine::StepTimeMs(uint32_t k_total) const {
  return InterpolateCurveField(curve_, k_total, 2);
}

DraftMemoryBudget DraftMinmaxEngine::MemoryBudget(
    uint64_t gdp_spec_ring_bytes) const {
  const uint64_t df_w = cfg_.enable_dflash2 ? cfg_.dflash2_weights_bytes : 0ULL;
  const uint64_t df_kv = cfg_.enable_dflash2 ? cfg_.dflash2_kv_bytes : 0ULL;
  return ComputeDraftMemoryBudget(df_w, df_kv, omni_.MemoryBytes(),
                                  gdp_spec_ring_bytes,
                                  dsa_rollback_.MemoryBytes(),
                                  cfg_.rss_cap_bytes);
}

uint64_t DraftMinmaxEngine::AddCorpus(const int32_t* tokens, uint32_t count) {
  const uint64_t n = omni_.AddCorpus(tokens, count);
  stats_.orchestrator_ram_bytes = OrchestratorRamBytes();
  return n;
}

void DraftMinmaxEngine::AppendSessionTokens(const int32_t* tokens,
                                            uint32_t count, bool is_prompt) {
  if (!tokens || count == 0) return;
  session_tokens_.insert(session_tokens_.end(), tokens, tokens + count);
  if (session_tokens_.size() > 65536u) {
    session_tokens_.erase(session_tokens_.begin(),
                          session_tokens_.begin() + 32768u);
  }
  omni_.AppendSessionTokens(tokens, count, is_prompt);
  stats_.orchestrator_ram_bytes = OrchestratorRamBytes();
}

void DraftMinmaxEngine::ObserveTargetTopK(const int32_t* context,
                                          uint32_t context_len,
                                          const int32_t* topk_tokens,
                                          const float* topk_probs, uint32_t k) {
  omni_.ObserveTargetTopK(context, context_len, topk_tokens, topk_probs, k);
}

void DraftMinmaxEngine::ObserveLayerRouting(int32_t tok_id, uint32_t layer_idx,
                                            const int32_t* active_experts,
                                            uint32_t topk) {
  omni_.ObserveLayerRouting(tok_id, layer_idx, active_experts, topk);
}

uint32_t DraftMinmaxEngine::PredictHorizonColdExperts(
    const int32_t* horizon_tokens, uint32_t horizon_len, uint32_t layer_idx,
    const uint8_t* resident_mask, int32_t* out_experts,
    uint32_t max_out) const {
  return omni_.PredictHorizonColdExperts(horizon_tokens, horizon_len, layer_idx,
                                         resident_mask, out_experts, max_out);
}

void DraftMinmaxEngine::ClearPearlCache() {
  pearl_cache_valid_ = false;
  pearl_cache_prefix_hash_ = 0;
  pearl_cached_block_ = DFlash2CandidateBlock{};
}

uint64_t DraftMinmaxEngine::CurrentPrefixHash() const {
  return HashPrefixTokens(session_tokens_.data(),
                          static_cast<uint32_t>(session_tokens_.size()));
}

uint64_t DraftMinmaxEngine::OrchestratorRamBytes() const {
  return omni_.MemoryBytes() + dsa_rollback_.MemoryBytes() +
         session_tokens_.capacity() * sizeof(int32_t) + sizeof(*this);
}

double DraftMinmaxEngine::EstimateSiblingMarginalColdMiB(
    int32_t sib_tok, const DraftTreeProposal& tree,
    const uint8_t* resident_mask_m0_m5) const {
  // Default pessimistic cold cost if we have no routing prior for sib_tok:
  // matches Table 1.1 generic cold sibling (~115 MiB -> provably rejected!).
  constexpr double kGenericColdSiblingMiB = 115.0;
  if (sib_tok < 0 || !resident_mask_m0_m5) return kGenericColdSiblingMiB;

  uint32_t known_layers = 0;
  uint32_t new_cold_m0_m5 = 0;
  int32_t pred_exps[12];
  int32_t tree_exps[12];

  for (uint32_t l = 0; l < kHoptPrefetchLayers; ++l) {
    const uint8_t* lmask = resident_mask_m0_m5 + static_cast<size_t>(l) * 512u;
    const uint32_t n_sib = omni_.PredictHorizonColdExperts(
        &sib_tok, 1u, l, lmask, pred_exps, 10u);
    // Also check if the token has ANY observations by querying without mask.
    const uint32_t n_any = omni_.PredictHorizonColdExperts(
        &sib_tok, 1u, l, nullptr, tree_exps, 10u);
    if (n_any == 0u) continue;
    known_layers++;

    // Build set of cold experts already covered by existing tree nodes at layer l.
    uint8_t covered[512] = {};
    for (uint32_t u = 1u; u < tree.num_nodes; ++u) {
      int32_t tk = tree.tokens[u];
      const uint32_t nc = omni_.PredictHorizonColdExperts(&tk, 1u, l, lmask,
                                                          tree_exps, 10u);
      for (uint32_t j = 0; j < nc; ++j) {
        if (tree_exps[j] >= 0 && tree_exps[j] < 512) covered[tree_exps[j]] = 1;
      }
    }
    for (uint32_t j = 0; j < n_sib; ++j) {
      if (pred_exps[j] >= 0 && pred_exps[j] < 512 && !covered[pred_exps[j]]) {
        new_cold_m0_m5++;
      }
    }
  }

  if (known_layers < 3u) return kGenericColdSiblingMiB;
  // Scale M00..M05 observed cold misses to 28 MoE layers with conservative 1.15x buffer.
  const double cold_per_layer =
      static_cast<double>(new_cold_m0_m5) / static_cast<double>(known_layers);
  const double est_28l_slabs = cold_per_layer * 28.0 * 1.15;
  return est_28l_slabs * cfg_.omni_cfg.slab_mean_mib;
}

DraftTreeProposal DraftMinmaxEngine::BuildDFlash2Proposal(
    const DFlash2CandidateBlock& blk, bool from_pearl_cache,
    const uint8_t* resident_mask_m0_m5, bool* out_entropy_drop,
    bool* out_breakeven_drop) const {
  DraftTreeProposal prop;
  const double t_k1 = StepTimeMs(1u);
  prop.k1_tok_s = 1000.0 / t_k1;
  prop.projected_tok_s = prop.k1_tok_s;
  prop.alpha_star_e2e = 1.0;
  prop.expected_alpha = 1.0;
  prop.exposed_draft_ms = from_pearl_cache ? 0.0 : cfg_.dflash2_draft_ms;
  if (out_entropy_drop) *out_entropy_drop = false;
  if (out_breakeven_drop) *out_breakeven_drop = false;

  const uint32_t max_d =
      std::min<uint32_t>({blk.count, cfg_.max_k - 1u, kDraftMinmaxMaxDraft});
  if (max_d == 0u) return prop;

  // Step-0 confidence & entropy zero-regression gate!
  const double p0_raw = ClampProb(blk.probs[0]);
  const double p0_sib = ClampProb(blk.sib_probs[0]);
  const double h0 = (blk.entropies[0] >= 0.0f)
                        ? std::clamp<double>(blk.entropies[0], 0.0, 1.0)
                        : EstimateNormalizedEntropyTwoTop(p0_raw, p0_sib);
  prop.step0_entropy = h0;
  if (h0 > cfg_.max_draft_entropy || (p0_raw * online_cal_) < cfg_.min_step0_prob) {
    if (out_entropy_drop) *out_entropy_drop = true;
    return prop;
  }

  // Exact Dinkelbach adaptive-K linear spine selection over d in [1..max_d].
  double best_tok_s = prop.k1_tok_s * cfg_.breakeven_margin;
  uint32_t best_d = 0;
  double best_alpha = 1.0;
  double best_astar = 1.0;
  float spine_step_p[kDraftMinmaxMaxK] = {};
  float spine_path_p[kDraftMinmaxMaxK] = {};

  double cum_p = 1.0;
  double sum_p = 0.0;
  for (uint32_t j = 0; j < max_d; ++j) {
    const double pj = std::clamp(ClampProb(blk.probs[j]) * online_cal_, 0.0, 1.0);
    // Stop extending spine if a step hits high entropy (saves wasted SSD reads!).
    const double hj = (blk.entropies[j] >= 0.0f)
                          ? std::clamp<double>(blk.entropies[j], 0.0, 1.0)
                          : EstimateNormalizedEntropyTwoTop(
                                ClampProb(blk.probs[j]),
                                ClampProb(blk.sib_probs[j]));
    if (j > 0u && hj > cfg_.max_draft_entropy) break;
    cum_p *= pj;
    sum_p += cum_p;
    spine_step_p[j] = static_cast<float>(pj);
    spine_path_p[j] = static_cast<float>(cum_p);

    const uint32_t k_tot = j + 2u;
    const double e_alpha = 1.0 + sum_p;
    const double t_tot = StepTimeMs(k_tot) + prop.exposed_draft_ms;
    const double tok_s = 1000.0 * e_alpha / t_tot;
    if (tok_s > best_tok_s) {
      best_tok_s = tok_s;
      best_d = j + 1u;
      best_alpha = e_alpha;
      best_astar = AlphaStarE2E(k_tot);
    }
  }

  if (best_d == 0u) {
    // NVMe-Sequoia split-root micro-tree recovery: when linear top-1 alone
    // (e.g. p1=0.65) misses K=1 break-even, check whether adding a cache-resident
    // sibling fork (p2=0.30, low marginal cold MiB) beats K=1!
    if (cfg_.enable_micro_tree && cfg_.max_k >= 3u && blk.sib_tokens[0] >= 0 &&
        blk.sib_tokens[0] != blk.tokens[0] &&
        ClampProb(blk.sib_probs[0]) >= cfg_.tree_min_sib_prob) {
      DraftTreeProposal probe = prop;
      probe.num_nodes = 2u;
      probe.tokens[0] = session_tokens_.empty() ? 0 : session_tokens_.back();
      probe.tokens[1] = blk.tokens[0];
      const double p1c = std::clamp(ClampProb(blk.probs[0]) * online_cal_, 0.0, 1.0);
      const double p2c = std::clamp(ClampProb(blk.sib_probs[0]) * online_cal_, 0.0, 1.0);
      const double delta_mib = EstimateSiblingMarginalColdMiB(
          blk.sib_tokens[0], probe, resident_mask_m0_m5);
      const double delta_ms =
          cfg_.dense_delta_ms + (delta_mib / (cfg_.ssd_bw_gb_s * 1.024));
      const double t_tree = StepTimeMs(2u) + prop.exposed_draft_ms + delta_ms;
      const double e_tree = 1.0 + p1c + p2c;
      const double tok_s_tree = 1000.0 * e_tree / t_tree;
      if (tok_s_tree > prop.k1_tok_s * cfg_.breakeven_margin) {
        prop.num_nodes = 3u;
        prop.draft_len = 2u;
        prop.spine_len = 1u;
        prop.is_tree = true;
        prop.backend = DraftBackendKind::kHybridMicroTree;
        prop.tokens[0] = probe.tokens[0];
        prop.parent[0] = -1;
        prop.depth[0] = 0;
        prop.step_probs[0] = 1.0f;
        prop.path_probs[0] = 1.0f;
        prop.tokens[1] = blk.tokens[0];
        prop.parent[1] = 0;
        prop.depth[1] = 1;
        prop.step_probs[1] = static_cast<float>(p1c);
        prop.path_probs[1] = static_cast<float>(p1c);
        prop.tokens[2] = blk.sib_tokens[0];
        prop.parent[2] = 0;
        prop.depth[2] = 1;
        prop.step_probs[2] = static_cast<float>(p2c);
        prop.path_probs[2] = static_cast<float>(p2c);
        prop.expected_alpha = e_tree;
        prop.alpha_star_e2e = t_tree / StepTimeMs(1u);
        prop.projected_tok_s = tok_s_tree;
        return prop;
      }
    }
    if (out_breakeven_drop) *out_breakeven_drop = true;
    return prop;
  }

  // Populate linear spine: node 0 is anchor, nodes 1..best_d are draft tokens.
  prop.num_nodes = best_d + 1u;
  prop.draft_len = best_d;
  prop.spine_len = best_d;
  prop.backend = from_pearl_cache ? DraftBackendKind::kDFlash2PearlAsync
                                  : DraftBackendKind::kDFlash2Fresh;
  prop.tokens[0] = session_tokens_.empty() ? 0 : session_tokens_.back();
  prop.parent[0] = -1;
  prop.depth[0] = 0;
  prop.step_probs[0] = 1.0f;
  prop.path_probs[0] = 1.0f;
  for (uint32_t j = 0; j < best_d; ++j) {
    const uint32_t u = j + 1u;
    prop.tokens[u] = blk.tokens[j];
    prop.parent[u] = static_cast<int32_t>(j);
    prop.depth[u] = static_cast<uint8_t>(u);
    prop.step_probs[u] = spine_step_p[j];
    prop.path_probs[u] = spine_path_p[j];
  }
  prop.expected_alpha = best_alpha;
  prop.alpha_star_e2e = best_astar;
  prop.projected_tok_s = best_tok_s;

  // Optional NVMe-Sequoia fractional-knapsack micro-tree sibling admission:
  // Admits sibling fork ONLY when its marginal SSD expert-union utility strictly
  // beats current tree tok/s (cold siblings ~115 MiB are automatically rejected;
  // cache-friendly/shared-expert siblings <= 20 MiB are admitted!).
  if (cfg_.enable_micro_tree && prop.num_nodes < cfg_.max_k) {
    double cur_alpha = best_alpha;
    double cur_t_ms = StepTimeMs(prop.num_nodes) + prop.exposed_draft_ms;
    uint32_t forks_added = 0;

    for (uint32_t j = 0;
         j < best_d && forks_added < cfg_.max_tree_forks &&
         prop.num_nodes < cfg_.max_k;
         ++j) {
      const int32_t sib = blk.sib_tokens[j];
      const double p1 = ClampProb(blk.probs[j]);
      const double p2 = ClampProb(blk.sib_probs[j]);
      if (sib < 0 || sib == blk.tokens[j]) continue;
      if (p1 > cfg_.tree_max_parent_p1 || p2 < cfg_.tree_min_sib_prob) continue;

      const double parent_path_p = (j == 0u) ? 1.0 : spine_path_p[j - 1u];
      const double sib_path_p =
          std::clamp(parent_path_p * p2 * online_cal_, 0.0, 1.0);
      const double delta_mib =
          EstimateSiblingMarginalColdMiB(sib, prop, resident_mask_m0_m5);
      const double delta_ms =
          cfg_.dense_delta_ms + (delta_mib / (cfg_.ssd_bw_gb_s * 1.024));
      const double cur_rate_per_ms = cur_alpha / cur_t_ms;
      const double sib_utility = sib_path_p / std::max(0.1, delta_ms);

      if (sib_utility > cur_rate_per_ms * cfg_.breakeven_margin) {
        const uint32_t u = prop.num_nodes++;
        prop.draft_len++;
        prop.tokens[u] = sib;
        prop.parent[u] = static_cast<int32_t>(j);  // Same parent as spine node j+1
        prop.depth[u] = static_cast<uint8_t>(j + 1u);
        prop.step_probs[u] = static_cast<float>(p2 * online_cal_);
        prop.path_probs[u] = static_cast<float>(sib_path_p);
        prop.is_tree = true;
        prop.backend = DraftBackendKind::kHybridMicroTree;
        cur_alpha += sib_path_p;
        cur_t_ms += delta_ms;
        forks_added++;
      }
    }
    if (prop.is_tree) {
      prop.expected_alpha = cur_alpha;
      prop.projected_tok_s = 1000.0 * cur_alpha / cur_t_ms;
    }
  }

  // Copy full distributions if supplied by callback (for non-Dirac stochastic).
  if (!blk.full_dists.empty() && blk.vocab_size > 0 && !prop.is_tree) {
    prop.vocab_size = blk.vocab_size;
    prop.full_dists.assign(static_cast<size_t>(prop.num_nodes) * blk.vocab_size,
                           0.0f);
    for (uint32_t j = 0; j < best_d; ++j) {
      if (static_cast<size_t>(j + 1u) * blk.vocab_size <= blk.full_dists.size()) {
        std::memcpy(
            prop.full_dists.data() + static_cast<size_t>(j + 1u) * blk.vocab_size,
            blk.full_dists.data() + static_cast<size_t>(j) * blk.vocab_size,
            static_cast<size_t>(blk.vocab_size) * sizeof(float));
      }
    }
  }
  return prop;
}

DraftTreeProposal DraftMinmaxEngine::Propose(
    const uint8_t* resident_mask_m0_m5) {
  const double t0 = NowUsF64();
  stats_.total_steps++;

  DraftTreeProposal k1_prop;
  k1_prop.num_nodes = 1;
  k1_prop.draft_len = 0;
  k1_prop.spine_len = 0;
  k1_prop.backend = DraftBackendKind::kK1Fallback;
  k1_prop.tokens[0] = session_tokens_.empty() ? 0 : session_tokens_.back();
  k1_prop.parent[0] = -1;
  k1_prop.step_probs[0] = 1.0f;
  k1_prop.path_probs[0] = 1.0f;
  k1_prop.k1_tok_s = 1000.0 / StepTimeMs(1u);
  k1_prop.projected_tok_s = k1_prop.k1_tok_s;
  k1_prop.prefix_hash = CurrentPrefixHash();

  if (!cfg_.enable_speculation || cfg_.max_k <= 1u) {
    stats_.k1_fallback_steps++;
    total_propose_us_ += (NowUsF64() - t0);
    stats_.mean_propose_us = total_propose_us_ / static_cast<double>(stats_.total_steps);
    return k1_prop;
  }

  // 1. Tier 1: Ultra-low-latency OmniSuffix-2026 (< 15 us CPU, 0 MiB weights).
  DraftTreeProposal omni_cand = k1_prop;
  bool has_omni = false;
  bool strong_omni = false;
  if (cfg_.enable_omni_suffix) {
    OmniDraftProposal op = omni_.Propose();
    k1_prop.horizon_len = op.horizon_len;
    std::memcpy(k1_prop.horizon_tokens, op.horizon_tokens,
                sizeof(op.horizon_tokens));
    omni_cand.horizon_len = op.horizon_len;
    std::memcpy(omni_cand.horizon_tokens, op.horizon_tokens,
                sizeof(op.horizon_tokens));

    const uint32_t d = std::min<uint32_t>(op.draft_len, cfg_.max_k - 1u);
    if (d >= 1u) {
      const uint32_t k_tot = d + 1u;
      const double omni_tok_s = 1000.0 * op.expected_alpha / StepTimeMs(k_tot);
      if (omni_tok_s > k1_prop.k1_tok_s * cfg_.breakeven_margin) {
        has_omni = true;
        omni_cand.num_nodes = k_tot;
        omni_cand.draft_len = d;
        omni_cand.spine_len = d;
        omni_cand.omni_source = op.source;
        omni_cand.omni_match_len = op.match_len;
        omni_cand.expected_alpha = op.expected_alpha;
        omni_cand.alpha_star_e2e = AlphaStarE2E(k_tot);
        omni_cand.projected_tok_s = omni_tok_s;
        omni_cand.exposed_draft_ms = 0.015;  // ~15 us CPU
        if (op.source == OmniDraftSource::kRenameCanonicalSam) {
          omni_cand.backend = DraftBackendKind::kOmniSuffixRename;
        } else if (op.source == OmniDraftSource::kPpmRecap) {
          omni_cand.backend = DraftBackendKind::kOmniSuffixPpm;
        } else {
          omni_cand.backend = DraftBackendKind::kOmniSuffixSam;
        }
        for (uint32_t j = 0; j < d; ++j) {
          omni_cand.tokens[j + 1u] = op.tokens[j];
          omni_cand.parent[j + 1u] = static_cast<int32_t>(j);
          omni_cand.depth[j + 1u] = static_cast<uint8_t>(j + 1u);
          omni_cand.step_probs[j + 1u] = op.step_probs[j];
          omni_cand.path_probs[j + 1u] = op.path_probs[j];
        }
        // Strong exact/rename match (L >= 6 or strictly beating DFlash2 EMA)
        // skips NPU dispatch entirely (< 15 us total!).
        const bool is_sam_or_ren =
            (op.source == OmniDraftSource::kExactSessionSam ||
             op.source == OmniDraftSource::kExactCorpusSam ||
             op.source == OmniDraftSource::kRenameCanonicalSam);
        if (is_sam_or_ren &&
            (op.match_len >= cfg_.strong_omni_match_len ||
             omni_tok_s >= ema_dflash_tok_s_ * 1.02)) {
          strong_omni = true;
        }
      }
    }
  }

  if (strong_omni) {
    if (omni_cand.backend == DraftBackendKind::kOmniSuffixRename) {
      stats_.omni_rename_steps++;
    } else {
      stats_.omni_sam_steps++;
    }
    stats_.total_drafted_nodes += omni_cand.draft_len;
    total_propose_us_ += (NowUsF64() - t0);
    stats_.mean_propose_us = total_propose_us_ / static_cast<double>(stats_.total_steps);
    return omni_cand;
  }

  // 2. Tier 2: Pruned 232 MiB DFlash2 (PEARL async cache OR fresh NPU pass).
  DraftTreeProposal df_cand = k1_prop;
  bool has_df = false;
  if (cfg_.enable_dflash2 && dflash_cb_) {
    if (cfg_.enable_cascade_guard && cascade_cooldown_remaining_ > 0u) {
      cascade_cooldown_remaining_--;
      stats_.cascade_cooldown_drops++;
    } else {
      DFlash2CandidateBlock blk;
      bool from_pearl = false;
      const uint64_t cur_hash = k1_prop.prefix_hash;
      if (pearl_cache_valid_ && pearl_cache_prefix_hash_ == cur_hash &&
          pearl_cached_block_.count > 0u) {
        blk = pearl_cached_block_;
        from_pearl = true;
        ClearPearlCache();
      } else {
        ClearPearlCache();
        blk = dflash_cb_(session_tokens_.data(),
                         static_cast<uint32_t>(session_tokens_.size()),
                         cfg_.dflash2_block_len);
      }

      bool ent_drop = false;
      bool be_drop = false;
      df_cand = BuildDFlash2Proposal(blk, from_pearl, resident_mask_m0_m5,
                                     &ent_drop, &be_drop);
      df_cand.prefix_hash = cur_hash;
      df_cand.horizon_len = k1_prop.horizon_len;
      std::memcpy(df_cand.horizon_tokens, k1_prop.horizon_tokens,
                  sizeof(k1_prop.horizon_tokens));
      // If OmniSuffix had no horizon, seed H-OPT horizon from DFlash2's top tokens!
      if (df_cand.horizon_len == 0u && blk.count > 0u) {
        const uint32_t hl = std::min<uint32_t>(blk.count, kMaxOmniHorizonLen);
        df_cand.horizon_len = hl;
        for (uint32_t j = 0; j < hl; ++j) df_cand.horizon_tokens[j] = blk.tokens[j];
        k1_prop.horizon_len = hl;
        std::memcpy(k1_prop.horizon_tokens, df_cand.horizon_tokens,
                    sizeof(df_cand.horizon_tokens));
      }
      if (df_cand.draft_len >= 1u) {
        has_df = true;
      } else {
        if (ent_drop) stats_.entropy_drops++;
        if (be_drop) stats_.breakeven_drops++;
      }
    }
  }

  // 3. Throughput-optimal arbiter: pick argmax projected E[tok/s] across
  //    {OmniSuffix, DFlash2/MicroTree, K=1}! Fixes the -0.59 tok/s weak-L4 handoff bug!
  DraftTreeProposal winner = k1_prop;
  if (has_omni && (!has_df || omni_cand.projected_tok_s >= df_cand.projected_tok_s)) {
    winner = omni_cand;
  } else if (has_df) {
    winner = df_cand;
  }

  switch (winner.backend) {
    case DraftBackendKind::kK1Fallback:
      stats_.k1_fallback_steps++;
      break;
    case DraftBackendKind::kOmniSuffixSam:
      stats_.omni_sam_steps++;
      break;
    case DraftBackendKind::kOmniSuffixRename:
      stats_.omni_rename_steps++;
      break;
    case DraftBackendKind::kOmniSuffixPpm:
      stats_.omni_ppm_steps++;
      break;
    case DraftBackendKind::kDFlash2Fresh:
      stats_.dflash2_fresh_steps++;
      break;
    case DraftBackendKind::kDFlash2PearlAsync:
      stats_.dflash2_pearl_steps++;
      break;
    case DraftBackendKind::kHybridMicroTree:
      stats_.micro_tree_steps++;
      break;
  }
  stats_.total_drafted_nodes += winner.draft_len;
  total_propose_us_ += (NowUsF64() - t0);
  stats_.mean_propose_us = total_propose_us_ / static_cast<double>(stats_.total_steps);
  return winner;
}

uint64_t DraftMinmaxEngine::LaunchPostVerifyAsync(const DraftTreeProposal& prop) {
  if (!cfg_.enable_pearl_async || !cfg_.enable_dflash2 || !dflash_cb_ ||
      prop.spine_len == 0u || !async_worker_.IsRunning()) {
    return 0;
  }
  // Build optimistic prefix assuming all spine tokens [1..spine_len] are accepted.
  std::vector<int32_t> opt_ctx = session_tokens_;
  opt_ctx.reserve(opt_ctx.size() + prop.spine_len);
  for (uint32_t j = 1u; j <= prop.spine_len; ++j) {
    opt_ctx.push_back(prop.tokens[j]);
  }
  const uint64_t opt_hash =
      HashPrefixTokens(opt_ctx.data(), static_cast<uint32_t>(opt_ctx.size()));
  const uint64_t jid = async_worker_.Submit(
      opt_ctx.data(), static_cast<uint32_t>(opt_ctx.size()),
      cfg_.dflash2_block_len, opt_hash);
  if (jid != 0) stats_.pearl_post_launches++;
  return jid;
}

uint32_t DraftMinmaxEngine::MidLayerTruncateSpecFit(
    uint32_t layer_idx, uint32_t n_layers, uint32_t k_cur,
    const float* path_probs, const uint32_t* marginal_cold_misses,
    double* cum_cold_slabs) {
  if (!path_probs || k_cur <= 1u) return k_cur;
  // path_probs[0] is anchor (1.0), path_probs[1..k_cur-1] are draft path probs.
  const uint32_t k_new = omni_.MidLayerTruncateSpecFit(
      layer_idx, n_layers, k_cur, path_probs + 1, marginal_cold_misses,
      cum_cold_slabs);
  if (k_new < k_cur) stats_.mid_layer_truncations++;
  return k_new;
}

void DraftMinmaxEngine::RecordExpertUnionLayer(const ExpertUnionLayerStats& st) {
  stats_.expert_union.layers_evaluated++;
  stats_.expert_union.total_raw_requests += st.raw_requests;
  stats_.expert_union.total_unique_experts += st.unique_experts;
  stats_.expert_union.total_raw_cold_misses += st.raw_cold_misses;
  stats_.expert_union.total_union_cold_misses += st.union_cold_misses;
  stats_.expert_union.total_cold_reads_saved += st.cold_reads_saved;
}

void DraftMinmaxEngine::ResolvePostVerify(const DraftTreeProposal& prop,
                                          const int32_t* emitted_tokens,
                                          uint32_t emitted_count,
                                          bool all_spine_accepted,
                                          uint64_t post_job_id,
                                          TreeVerifyResult* out) {
  if (post_job_id == 0) return;
  if (!all_spine_accepted || emitted_count != prop.spine_len + 1u) {
    async_worker_.Cancel(post_job_id);
    stats_.pearl_post_discards++;
    ClearPearlCache();
    return;
  }

  DFlash2CandidateBlock next_blk;
  uint64_t next_hash = 0;
  if (!async_worker_.WaitResult(post_job_id, &next_blk, &next_hash) ||
      next_blk.count == 0u) {
    stats_.pearl_post_discards++;
    ClearPearlCache();
    return;
  }

  // Exact bonus-token validation: post-verify drafted [x'_0, x'_1, ...] conditioned
  // on H + [spine]. If x'_0 == emitted bonus token y_d, shift left by 1 so
  // next step's proposal starts at x'_1 with 0.0 ms exposed NPU latency!
  const int32_t bonus_tok = emitted_tokens[emitted_count - 1u];
  if (next_blk.tokens[0] == bonus_tok && next_blk.count >= 2u) {
    DFlash2CandidateBlock shifted;
    shifted.count = next_blk.count - 1u;
    for (uint32_t i = 0; i < shifted.count; ++i) {
      shifted.tokens[i] = next_blk.tokens[i + 1u];
      shifted.probs[i] = next_blk.probs[i + 1u];
      shifted.sib_tokens[i] = next_blk.sib_tokens[i + 1u];
      shifted.sib_probs[i] = next_blk.sib_probs[i + 1u];
      shifted.entropies[i] = next_blk.entropies[i + 1u];
    }
    std::vector<int32_t> post_ctx = session_tokens_;
    post_ctx.insert(post_ctx.end(), emitted_tokens,
                    emitted_tokens + emitted_count);
    pearl_cache_prefix_hash_ =
        HashPrefixTokens(post_ctx.data(), static_cast<uint32_t>(post_ctx.size()));
    pearl_cached_block_ = std::move(shifted);
    pearl_cache_valid_ = true;
    stats_.pearl_post_hits++;
    if (out) out->pearl_post_verify_hit = true;
  } else {
    stats_.pearl_post_discards++;
    ClearPearlCache();
  }
}

void DraftMinmaxEngine::UpdateOnlineMetrics(const DraftTreeProposal& prop,
                                            uint32_t executed_draft_len,
                                            uint32_t accepted_draft_count,
                                            uint32_t emitted_count) {
  stats_.total_accepted_draft += accepted_draft_count;
  stats_.total_emitted_tokens += emitted_count;

  if (prop.backend == DraftBackendKind::kOmniSuffixSam ||
      prop.backend == DraftBackendKind::kOmniSuffixRename ||
      prop.backend == DraftBackendKind::kOmniSuffixPpm) {
    omni_.ObserveVerification(prop.omni_source, prop.omni_match_len,
                              executed_draft_len, accepted_draft_count,
                              emitted_count);
    return;
  }

  if (prop.backend == DraftBackendKind::kDFlash2Fresh ||
      prop.backend == DraftBackendKind::kDFlash2PearlAsync ||
      prop.backend == DraftBackendKind::kHybridMicroTree) {
    const uint32_t k_exec = executed_draft_len + 1u;
    const double t_k1 = StepTimeMs(1u);
    const double t_step = StepTimeMs(k_exec) + prop.exposed_draft_ms;
    const double step_tok_s = 1000.0 * static_cast<double>(emitted_count) / t_step;
    ema_dflash_tok_s_ = 0.88 * ema_dflash_tok_s_ + 0.12 * step_tok_s;

    // Online calibration of DFlash2 predicted vs actual acceptance probability.
    if (prop.spine_len >= 1u && prop.step_probs[1] > 0.05f) {
      const double pred_p0 =
          std::clamp<double>(prop.step_probs[1] / std::max(0.25, online_cal_),
                             0.05, 1.0);
      const double obs_0 = (accepted_draft_count >= 1u) ? 1.0 : 0.0;
      const double target_cal = std::clamp(obs_0 / pred_p0, 0.45, 1.05);
      online_cal_ = cfg_.dflash2_cal_ema * online_cal_ +
                    (1.0 - cfg_.dflash2_cal_ema) * target_cal;
      online_cal_ = std::clamp(online_cal_, 0.50, 1.02);
      stats_.online_dflash_cal = online_cal_;
    }

    // Cascade online utility guard: U_spec = emitted / (t_step / t_k1).
    if (cfg_.enable_cascade_guard) {
      const double u_step =
          static_cast<double>(emitted_count) / (t_step / t_k1);
      cascade_u_ema_ = cfg_.cascade_ema_decay * cascade_u_ema_ +
                       (1.0 - cfg_.cascade_ema_decay) * u_step;
      cascade_obs_++;
      stats_.rolling_dflash_utility = cascade_u_ema_;
      if (cascade_obs_ >= cfg_.cascade_warmup_steps &&
          cascade_u_ema_ < cfg_.cascade_min_utility) {
        cascade_cooldown_remaining_ = cascade_backoff_len_;
        cascade_backoff_len_ =
            std::min<uint32_t>(cascade_backoff_len_ * 2u, cfg_.cascade_max_cooldown);
        cascade_u_ema_ = 1.0;  // Reset after tripping so next probe starts clean
      } else if (u_step >= 1.05 && cascade_backoff_len_ > 1u) {
        cascade_backoff_len_ = std::max<uint32_t>(1u, cascade_backoff_len_ / 2u);
      }
    }
  }
}

TreeVerifyResult DraftMinmaxEngine::VerifyGreedy(
    const DraftTreeProposal& prop, const float* target_logits_flat,
    uint32_t vocab_size, uint64_t post_verify_job_id, GdpSpecRing* gdp_ring,
    uint8_t* live_gdp_state, uint64_t gdp_state_bytes,
    DsaKvRollbackRing* dsa_ring, float* dsa_hot_kv_host,
    uint32_t max_hot_kv_tokens, uint32_t token_pos_start, bool auto_append) {
  TreeVerifyResult res =
      VerifyTreeGreedyExact(prop, target_logits_flat, vocab_size);
  if (res.took_sibling_branch) stats_.tree_sibling_accepts++;

  // Exact 32-layer GDP state rollback via GdpSpecRing (0-ULP memcmp == 0!).
  if (gdp_ring && live_gdp_state && gdp_state_bytes > 0 &&
      gdp_ring->AnchorValid()) {
    const uint32_t n_acc_inputs = res.accepted_draft_count + 1u;
    const uint32_t k_drafted = prop.num_nodes;
    if (n_acc_inputs < k_drafted || res.took_sibling_branch) {
      res.gdp_rolled_back = true;
      stats_.gdp_rollbacks++;
    }
    gdp_ring->CommitOrRollback(live_gdp_state, gdp_state_bytes, n_acc_inputs,
                               k_drafted);
  }

  // Exact 8-layer DSA hot-KV rollback (0-ULP memcmp == 0 even across wrap!).
  DsaKvRollbackRing* dr = dsa_ring ? dsa_ring : &dsa_rollback_;
  if (dsa_hot_kv_host && max_hot_kv_tokens > 0 && dr->SavedCount() > 0) {
    uint32_t restored = 0;
    if (prop.is_tree) {
      restored = dr->CommitOrRollbackTree(res.accepted_nodes,
                                          res.accepted_path_len, dsa_hot_kv_host,
                                          max_hot_kv_tokens, token_pos_start);
    } else {
      restored = dr->CommitOrRollback(res.accepted_draft_count + 1u,
                                      dsa_hot_kv_host, max_hot_kv_tokens);
    }
    if (restored > 0) {
      res.dsa_rolled_back = true;
      stats_.dsa_rollbacks++;
    }
  }

  ResolvePostVerify(prop, res.emitted_tokens, res.emitted_count,
                    res.all_spine_accepted, post_verify_job_id, &res);
  UpdateOnlineMetrics(prop, prop.draft_len, res.accepted_draft_count,
                      res.emitted_count);
  if (auto_append && res.emitted_count > 0) {
    AppendSessionTokens(res.emitted_tokens, res.emitted_count, false);
  }
  return res;
}

TreeVerifyResult DraftMinmaxEngine::VerifyStochastic(
    const DraftTreeProposal& prop, const float* target_probs_flat,
    uint32_t vocab_size, ExactRng* rng, uint64_t post_verify_job_id,
    GdpSpecRing* gdp_ring, uint8_t* live_gdp_state, uint64_t gdp_state_bytes,
    DsaKvRollbackRing* dsa_ring, float* dsa_hot_kv_host,
    uint32_t max_hot_kv_tokens, uint32_t token_pos_start, bool auto_append) {
  TreeVerifyResult res =
      VerifyTreeStochasticExact(prop, target_probs_flat, vocab_size, rng);
  if (res.took_sibling_branch) stats_.tree_sibling_accepts++;

  if (gdp_ring && live_gdp_state && gdp_state_bytes > 0 &&
      gdp_ring->AnchorValid()) {
    const uint32_t n_acc_inputs = res.accepted_draft_count + 1u;
    const uint32_t k_drafted = prop.num_nodes;
    if (n_acc_inputs < k_drafted || res.took_sibling_branch) {
      res.gdp_rolled_back = true;
      stats_.gdp_rollbacks++;
    }
    gdp_ring->CommitOrRollback(live_gdp_state, gdp_state_bytes, n_acc_inputs,
                               k_drafted);
  }

  DsaKvRollbackRing* dr = dsa_ring ? dsa_ring : &dsa_rollback_;
  if (dsa_hot_kv_host && max_hot_kv_tokens > 0 && dr->SavedCount() > 0) {
    uint32_t restored = 0;
    if (prop.is_tree) {
      restored = dr->CommitOrRollbackTree(res.accepted_nodes,
                                          res.accepted_path_len, dsa_hot_kv_host,
                                          max_hot_kv_tokens, token_pos_start);
    } else {
      restored = dr->CommitOrRollback(res.accepted_draft_count + 1u,
                                      dsa_hot_kv_host, max_hot_kv_tokens);
    }
    if (restored > 0) {
      res.dsa_rolled_back = true;
      stats_.dsa_rollbacks++;
    }
  }

  ResolvePostVerify(prop, res.emitted_tokens, res.emitted_count,
                    res.all_spine_accepted, post_verify_job_id, &res);
  UpdateOnlineMetrics(prop, prop.draft_len, res.accepted_draft_count,
                      res.emitted_count);
  if (auto_append && res.emitted_count > 0) {
    AppendSessionTokens(res.emitted_tokens, res.emitted_count, false);
  }
  return res;
}

void DraftMinmaxEngine::ObserveExternalVerification(
    const DraftTreeProposal& prop, uint32_t executed_draft_len,
    uint32_t accepted_draft_count, const int32_t* emitted_tokens,
    uint32_t emitted_count, uint64_t post_verify_job_id, bool auto_append) {
  const bool all_acc =
      (!prop.is_tree && accepted_draft_count == prop.spine_len &&
       emitted_count == prop.spine_len + 1u);
  ResolvePostVerify(prop, emitted_tokens, emitted_count, all_acc,
                    post_verify_job_id, nullptr);
  UpdateOnlineMetrics(prop, executed_draft_len, accepted_draft_count,
                      emitted_count);
  if (auto_append && emitted_tokens && emitted_count > 0) {
    AppendSessionTokens(emitted_tokens, emitted_count, false);
  }
}

}  // namespace nc16

// ---------------------------------------------------------------------------
// C ABI Exports
// ---------------------------------------------------------------------------

extern "C" {

void* nc16_draft_minmax_create(uint32_t max_k, int enable_omni_suffix,
                               int enable_dflash2, int enable_pearl_async,
                               int enable_micro_tree, int use_repo_curve,
                               double dflash2_draft_ms, double max_entropy,
                               double breakeven_margin) {
  nc16::DraftMinmaxConfig cfg;
  cfg.max_k = (max_k >= 1u && max_k <= nc16::kDraftMinmaxMaxK)
                  ? max_k
                  : nc16::kDraftMinmaxMaxK;
  cfg.omni_cfg.max_draft_len = (cfg.max_k > 1u) ? (cfg.max_k - 1u) : 1u;
  cfg.omni_cfg.use_repo_curve = (use_repo_curve != 0);
  cfg.enable_omni_suffix = (enable_omni_suffix != 0);
  cfg.enable_dflash2 = (enable_dflash2 != 0);
  cfg.enable_pearl_async = (enable_pearl_async != 0);
  cfg.enable_micro_tree = (enable_micro_tree != 0);
  cfg.use_repo_curve = (use_repo_curve != 0);
  if (dflash2_draft_ms >= 0.0) cfg.dflash2_draft_ms = dflash2_draft_ms;
  if (max_entropy > 0.0 && max_entropy <= 1.0) cfg.max_draft_entropy = max_entropy;
  if (breakeven_margin >= 1.0) cfg.breakeven_margin = breakeven_margin;
  return new nc16::DraftMinmaxEngine(cfg);
}

void nc16_draft_minmax_destroy(void* handle) {
  delete static_cast<nc16::DraftMinmaxEngine*>(handle);
}

void nc16_draft_minmax_reset(void* handle, int clear_corpus,
                             int clear_persistent_recap) {
  if (!handle) return;
  static_cast<nc16::DraftMinmaxEngine*>(handle)->Reset(
      clear_corpus != 0, clear_persistent_recap != 0);
}

void nc16_draft_minmax_set_enabled(void* handle, int enabled) {
  if (!handle) return;
  static_cast<nc16::DraftMinmaxEngine*>(handle)->SetEnabled(enabled != 0);
}

void nc16_draft_minmax_set_dflash2_callback(void* handle,
                                            nc16_draft_minmax_dflash2_cb_t cb,
                                            void* user_data) {
  if (!handle) return;
  auto* eng = static_cast<nc16::DraftMinmaxEngine*>(handle);
  if (!cb) {
    eng->SetDFlash2Callback(nullptr);
    return;
  }
  eng->SetDFlash2Callback(
      [cb, user_data](const int32_t* ctx, uint32_t ctx_len,
                      uint32_t max_blen) -> nc16::DFlash2CandidateBlock {
        nc16::DFlash2CandidateBlock blk;
        const uint32_t n = cb(user_data, ctx, ctx_len, max_blen, blk.tokens,
                              blk.probs, blk.sib_tokens, blk.sib_probs,
                              blk.entropies);
        blk.count = std::min<uint32_t>(n, nc16::kDraftMinmaxMaxK);
        return blk;
      });
}

int nc16_draft_minmax_load_dflash2_manifest(void* handle, const char* path,
                                            uint64_t* out_file_bytes,
                                            uint32_t* out_ffn_dim,
                                            uint32_t* out_n_tensors) {
  if (!handle || !path) return -1;
  auto* eng = static_cast<nc16::DraftMinmaxEngine*>(handle);
  if (!eng->LoadDFlash2Manifest(path)) return -1;
  const auto& h = eng->DFlash2Header();
  if (out_file_bytes) *out_file_bytes = h.file_bytes;
  if (out_ffn_dim) *out_ffn_dim = h.ffn_dim;
  if (out_n_tensors) *out_n_tensors = h.n_tensors;
  return 0;
}

void* nc16_draft_minmax_omni_handle(void* handle) {
  if (!handle) return nullptr;
  return &static_cast<nc16::DraftMinmaxEngine*>(handle)->Omni();
}

uint64_t nc16_draft_minmax_add_corpus(void* handle, const int32_t* tokens,
                                      uint32_t count) {
  if (!handle) return 0;
  return static_cast<nc16::DraftMinmaxEngine*>(handle)->AddCorpus(tokens, count);
}

void nc16_draft_minmax_append_session(void* handle, const int32_t* tokens,
                                      uint32_t count, int is_prompt) {
  if (!handle) return;
  static_cast<nc16::DraftMinmaxEngine*>(handle)->AppendSessionTokens(
      tokens, count, is_prompt != 0);
}

void nc16_draft_minmax_observe_topk(void* handle, const int32_t* context,
                                    uint32_t context_len,
                                    const int32_t* topk_tokens,
                                    const float* topk_probs, uint32_t k) {
  if (!handle) return;
  static_cast<nc16::DraftMinmaxEngine*>(handle)->ObserveTargetTopK(
      context, context_len, topk_tokens, topk_probs, k);
}

void nc16_draft_minmax_observe_routing(void* handle, int32_t tok_id,
                                       uint32_t layer_idx,
                                       const int32_t* active_experts,
                                       uint32_t topk) {
  if (!handle) return;
  static_cast<nc16::DraftMinmaxEngine*>(handle)->ObserveLayerRouting(
      tok_id, layer_idx, active_experts, topk);
}

uint32_t nc16_draft_minmax_propose(
    void* handle, const uint8_t* resident_mask_m0_m5, int32_t* out_tokens_16,
    int32_t* out_parent_16, float* out_step_probs_16, float* out_path_probs_16,
    int32_t* out_horizon_8, uint32_t* out_horizon_len, uint8_t* out_backend,
    uint8_t* out_omni_source, uint32_t* out_omni_match_len, int* out_is_tree,
    double* out_expected_alpha, double* out_projected_tok_s,
    double* out_exposed_draft_ms, uint64_t* out_prefix_hash) {
  if (!handle) return 1;
  auto p = static_cast<nc16::DraftMinmaxEngine*>(handle)->Propose(
      resident_mask_m0_m5);
  if (out_tokens_16)
    std::memcpy(out_tokens_16, p.tokens, sizeof(p.tokens));
  if (out_parent_16)
    std::memcpy(out_parent_16, p.parent, sizeof(p.parent));
  if (out_step_probs_16)
    std::memcpy(out_step_probs_16, p.step_probs, sizeof(p.step_probs));
  if (out_path_probs_16)
    std::memcpy(out_path_probs_16, p.path_probs, sizeof(p.path_probs));
  if (out_horizon_8)
    std::memcpy(out_horizon_8, p.horizon_tokens, sizeof(p.horizon_tokens));
  if (out_horizon_len) *out_horizon_len = p.horizon_len;
  if (out_backend) *out_backend = static_cast<uint8_t>(p.backend);
  if (out_omni_source) *out_omni_source = static_cast<uint8_t>(p.omni_source);
  if (out_omni_match_len) *out_omni_match_len = p.omni_match_len;
  if (out_is_tree) *out_is_tree = p.is_tree ? 1 : 0;
  if (out_expected_alpha) *out_expected_alpha = p.expected_alpha;
  if (out_projected_tok_s) *out_projected_tok_s = p.projected_tok_s;
  if (out_exposed_draft_ms) *out_exposed_draft_ms = p.exposed_draft_ms;
  if (out_prefix_hash) *out_prefix_hash = p.prefix_hash;
  return p.num_nodes;
}

uint64_t nc16_draft_minmax_launch_post_verify(void* handle,
                                              const int32_t* tokens_16,
                                              const int32_t* parent_16,
                                              uint32_t num_nodes,
                                              uint8_t backend,
                                              uint64_t prefix_hash) {
  if (!handle || !tokens_16 || num_nodes <= 1u) return 0;
  nc16::DraftTreeProposal p;
  p.num_nodes = std::min<uint32_t>(num_nodes, nc16::kDraftMinmaxMaxK);
  p.draft_len = p.num_nodes - 1u;
  p.spine_len = p.draft_len;
  p.backend = static_cast<nc16::DraftBackendKind>(backend);
  p.prefix_hash = prefix_hash;
  for (uint32_t i = 0; i < p.num_nodes; ++i) {
    p.tokens[i] = tokens_16[i];
    p.parent[i] = parent_16 ? parent_16[i] : static_cast<int32_t>(i) - 1;
  }
  return static_cast<nc16::DraftMinmaxEngine*>(handle)->LaunchPostVerifyAsync(p);
}

uint32_t nc16_draft_minmax_mid_layer_truncate(
    void* handle, uint32_t layer_idx, uint32_t n_layers, uint32_t k_cur,
    const float* path_probs, const uint32_t* marginal_cold_misses,
    double* cum_cold_slabs) {
  if (!handle) return k_cur;
  return static_cast<nc16::DraftMinmaxEngine*>(handle)->MidLayerTruncateSpecFit(
      layer_idx, n_layers, k_cur, path_probs, marginal_cold_misses,
      cum_cold_slabs);
}

void nc16_draft_minmax_observe_external(
    void* handle, const int32_t* tokens_16, const int32_t* parent_16,
    uint32_t num_nodes, uint8_t backend, uint8_t omni_source,
    uint32_t omni_match_len, uint64_t prefix_hash, uint32_t executed_draft_len,
    uint32_t accepted_draft_count, const int32_t* emitted_tokens,
    uint32_t emitted_count, uint64_t post_verify_job_id, int auto_append) {
  if (!handle) return;
  nc16::DraftTreeProposal p;
  p.num_nodes = std::min<uint32_t>(std::max<uint32_t>(1u, num_nodes),
                                   nc16::kDraftMinmaxMaxK);
  p.draft_len = p.num_nodes - 1u;
  p.spine_len = p.draft_len;
  p.backend = static_cast<nc16::DraftBackendKind>(backend);
  p.omni_source = static_cast<nc16::OmniDraftSource>(omni_source);
  p.omni_match_len = omni_match_len;
  p.prefix_hash = prefix_hash;
  if (tokens_16) {
    for (uint32_t i = 0; i < p.num_nodes; ++i) p.tokens[i] = tokens_16[i];
  }
  if (parent_16) {
    for (uint32_t i = 0; i < p.num_nodes; ++i) p.parent[i] = parent_16[i];
  }
  static_cast<nc16::DraftMinmaxEngine*>(handle)->ObserveExternalVerification(
      p, executed_draft_len, accepted_draft_count, emitted_tokens, emitted_count,
      post_verify_job_id, auto_append != 0);
}

uint32_t nc16_draft_minmax_verify_tree_greedy(
    const int32_t* tokens_16, const int32_t* parent_16, uint32_t num_nodes,
    const float* target_logits_flat, uint32_t vocab_size,
    int32_t* out_emitted_16, uint32_t* out_accepted_nodes_16,
    uint32_t* out_accepted_draft_count, int* out_took_sibling) {
  nc16::DraftTreeProposal p;
  p.num_nodes = std::min<uint32_t>(num_nodes, nc16::kDraftMinmaxMaxK);
  p.draft_len = (p.num_nodes > 0) ? (p.num_nodes - 1u) : 0u;
  p.spine_len = p.draft_len;
  for (uint32_t i = 0; i < p.num_nodes; ++i) {
    p.tokens[i] = tokens_16[i];
    p.parent[i] = parent_16[i];
  }
  auto r = nc16::VerifyTreeGreedyExact(p, target_logits_flat, vocab_size);
  if (out_emitted_16)
    std::memcpy(out_emitted_16, r.emitted_tokens, sizeof(r.emitted_tokens));
  if (out_accepted_nodes_16)
    std::memcpy(out_accepted_nodes_16, r.accepted_nodes,
                sizeof(r.accepted_nodes));
  if (out_accepted_draft_count)
    *out_accepted_draft_count = r.accepted_draft_count;
  if (out_took_sibling) *out_took_sibling = r.took_sibling_branch ? 1 : 0;
  return r.emitted_count;
}

uint32_t nc16_draft_minmax_verify_tree_stochastic(
    const int32_t* tokens_16, const int32_t* parent_16,
    const float* step_probs_16, uint32_t num_nodes,
    const float* target_probs_flat, uint32_t vocab_size, void* rng_handle,
    int32_t* out_emitted_16, uint32_t* out_accepted_nodes_16,
    uint32_t* out_accepted_draft_count, int* out_took_sibling) {
  nc16::DraftTreeProposal p;
  p.num_nodes = std::min<uint32_t>(num_nodes, nc16::kDraftMinmaxMaxK);
  p.draft_len = (p.num_nodes > 0) ? (p.num_nodes - 1u) : 0u;
  p.spine_len = p.draft_len;
  for (uint32_t i = 0; i < p.num_nodes; ++i) {
    p.tokens[i] = tokens_16[i];
    p.parent[i] = parent_16[i];
    p.step_probs[i] = step_probs_16 ? step_probs_16[i] : 1.0f;
  }
  auto r = nc16::VerifyTreeStochasticExact(
      p, target_probs_flat, vocab_size,
      static_cast<nc16::ExactRng*>(rng_handle));
  if (out_emitted_16)
    std::memcpy(out_emitted_16, r.emitted_tokens, sizeof(r.emitted_tokens));
  if (out_accepted_nodes_16)
    std::memcpy(out_accepted_nodes_16, r.accepted_nodes,
                sizeof(r.accepted_nodes));
  if (out_accepted_draft_count)
    *out_accepted_draft_count = r.accepted_draft_count;
  if (out_took_sibling) *out_took_sibling = r.took_sibling_branch ? 1 : 0;
  return r.emitted_count;
}

void nc16_draft_minmax_memory_budget(void* handle, uint64_t gdp_spec_ring_bytes,
                                     uint64_t out_u64[11],
                                     int* out_within_cap) {
  if (!handle || !out_u64) return;
  auto b = static_cast<nc16::DraftMinmaxEngine*>(handle)->MemoryBudget(
      gdp_spec_ring_bytes);
  out_u64[0] = b.dense_bf16_bytes;
  out_u64[1] = b.penumbra_lmhead_bytes;
  out_u64[2] = b.dsa_gdp_io_bytes;
  out_u64[3] = b.rls_omni_bytes;
  out_u64[4] = b.dflash2_weights_bytes;
  out_u64[5] = b.dflash2_kv_scratch_bytes;
  out_u64[6] = b.gdp_spec_ring_bytes;
  out_u64[7] = b.dsa_kv_rollback_bytes;
  out_u64[8] = b.expert_cache_bytes;
  out_u64[9] = b.expert_cache_slots;
  out_u64[10] = b.total_bytes;
  if (out_within_cap) *out_within_cap = b.within_cap ? 1 : 0;
}

void nc16_draft_minmax_stats(void* handle, uint64_t out_u64[26],
                             double out_f64[5]) {
  if (!handle) return;
  const auto& s = static_cast<nc16::DraftMinmaxEngine*>(handle)->Stats();
  if (out_u64) {
    out_u64[0] = s.total_steps;
    out_u64[1] = s.k1_fallback_steps;
    out_u64[2] = s.omni_sam_steps;
    out_u64[3] = s.omni_rename_steps;
    out_u64[4] = s.omni_ppm_steps;
    out_u64[5] = s.dflash2_fresh_steps;
    out_u64[6] = s.dflash2_pearl_steps;
    out_u64[7] = s.micro_tree_steps;
    out_u64[8] = s.tree_sibling_accepts;
    out_u64[9] = s.entropy_drops;
    out_u64[10] = s.breakeven_drops;
    out_u64[11] = s.cascade_cooldown_drops;
    out_u64[12] = s.total_drafted_nodes;
    out_u64[13] = s.total_accepted_draft;
    out_u64[14] = s.total_emitted_tokens;
    out_u64[15] = s.pearl_post_launches;
    out_u64[16] = s.pearl_post_hits;
    out_u64[17] = s.pearl_post_discards;
    out_u64[18] = s.mid_layer_truncations;
    out_u64[19] = s.gdp_rollbacks;
    out_u64[20] = s.dsa_rollbacks;
    out_u64[21] = s.orchestrator_ram_bytes;
    out_u64[22] = s.expert_union.total_raw_requests;
    out_u64[23] = s.expert_union.total_unique_experts;
    out_u64[24] = s.expert_union.total_raw_cold_misses;
    out_u64[25] = s.expert_union.total_union_cold_misses;
  }
  if (out_f64) {
    out_f64[0] = s.rolling_dflash_utility;
    out_f64[1] = s.online_dflash_cal;
    out_f64[2] = s.mean_propose_us;
    out_f64[3] = s.expert_union.ColdAmortizationFactor();
    out_f64[4] = s.expert_union.SsdMiBSaved();
  }
}

}  // extern "C"
