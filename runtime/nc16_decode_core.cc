// Copyright 2026 NemoChonk-16G Contributors
// nc16_decode_core.cc: modular split of nc16_decode_step.cc (behavior-identical).
#include "nc16_decode_internal.h"

#pragma GCC visibility push(hidden)
namespace nc16_decode_internal {

DecodeContext::~DecodeContext() {
  StopAsyncRlsReplay();
  if (cached_1cb && hal) {
    nc16_hal_reusable_release(hal, cached_1cb);
    cached_1cb = nullptr;
  }
  if (v5_ks_buf && hal) {
    nc16_hal_free_buffer(hal, v5_ks_buf);
    v5_ks_buf = nullptr;
  }
  if (gdp_snap_buf && hal) {
    nc16_hal_free_buffer(hal, gdp_snap_buf);
    gdp_snap_buf = nullptr;
  }
}

bool DecodeContext::ProfActive() const {
  return profile_stages && profile_tokens_done >= profile_warmup_tokens;
}

bool DecodeContext::ProfDisableK1() const {
  return ProfActive() && !profile_k1;
}

int DecodeContext::ProfSyncFlush(uint64_t* bucket_us) {
  if (!ProfActive()) return 0;
  const uint64_t t0 = NowUs();
  uint64_t sig = 0;
  int rc = nc16_hal_batch_submit_async(hal, &sig);
  if (rc != 0) {
    SetDecodeError(nc16_hal_last_error());
    return -1;
  }
  rc = nc16_hal_wait(hal, sig);
  if (rc != 0) {
    SetDecodeError(nc16_hal_last_error());
    return -1;
  }
  if (bucket_us) *bucket_us += (NowUs() - t0);
  stg.flushes++;
  rc = nc16_hal_batch_begin(hal);
  if (rc != 0) {
    SetDecodeError(nc16_hal_last_error());
    return -1;
  }
  return 0;
}

void DecodeContext::PrintStageProfile() const {
  if (!profile_stages || stg.tokens == 0) return;
  const double inv = 1.0 / (static_cast<double>(stg.tokens) * 1000.0);
  const double gdp_in = (stg.gdp_wo_gate + stg.gdp_wv + stg.gdp_wk + stg.gdp_wq +
                         stg.gdp_w_beta + stg.gdp_w_decay) * inv;
  const double gdp_tot = gdp_in + (stg.gdp_step + stg.gdp_wo) * inv;
  const double dsa_tot = (stg.dsa_qkv + stg.dsa_attn + stg.dsa_wo) * inv;
  const double mlp_tot = (stg.mlp_w1 + stg.mlp_relu2 + stg.mlp_w2) * inv;
  const double sh_tot = (stg.shared_norm + stg.shared_w1 + stg.shared_relu2 + stg.shared_w2) * inv;
  const double moe_a = (stg.moe_step_a_norm + stg.moe_gate + stg.moe_down) * inv;
  const double moe_routed = (stg.moe_e8m0_w1 + stg.moe_w1 + stg.moe_e8m0_w2 + stg.moe_w2) * inv;
  const double moe_merge = (stg.moe_combine + stg.moe_lnorm + stg.moe_up + stg.moe_add_write) * inv;
  const double pen_tot = (stg.pen_readout + stg.pen_screen + stg.pen_eval_tau +
                          stg.pen_collect + stg.pen_eval_ids + stg.pen_fallback + stg.pen_argmax) * inv;
  const double sum_all = gdp_tot + dsa_tot + mlp_tot + sh_tot + moe_a + moe_routed +
                         moe_merge + pen_tot + stg.streams_rw * inv;
  std::fprintf(stderr,
      "\n=== NC16_PROFILE_STAGES (%llu timed tokens, %.1f flushes/tok) ===\n"
      "  32L GDP total         : %7.3f ms/tok (wo_gate=%.3f wv=%.3f wk=%.3f wq=%.3f beta=%.3f decay=%.3f | step=%.3f wo=%.3f)\n"
      "   8L DSA total         : %7.3f ms/tok (qkv=%.3f attn=%.3f wo=%.3f)\n"
      "   4L Dense MLP total   : %7.3f ms/tok (w1=%.3f relu2=%.3f w2=%.3f)\n"
      "  28L Shared FFN total  : %7.3f ms/tok (norm=%.3f w1=%.3f relu2=%.3f w2=%.3f)\n"
      "  28L MoE Step A total  : %7.3f ms/tok (norm=%.3f gate=%.3f down=%.3f)\n"
      "  28L MoE Routed total  : %7.3f ms/tok (e8m0_w1=%.3f w1=%.3f e8m0_w2=%.3f w2=%.3f)\n"
      "  28L MoE Merge total   : %7.3f ms/tok (combine=%.3f lnorm=%.3f up=%.3f add+wr=%.3f)\n"
      "  Stream RW misc        : %7.3f ms/tok\n"
      "   1L Penumbra lm_head  : %7.3f ms/tok (readout=%.3f screen=%.3f eval_tau=%.3f collect=%.3f eval_ids=%.3f fb=%.3f argmax=%.3f)\n"
      "  SUM ALL GPU STAGES    : %7.3f ms/tok\n"
      "  Sparsity (nonzero %%)  : h_act=%.2f%% (%llu/%llu) | shared_a=%.2f%% | mlp_a=%.2f%%\n",
      static_cast<unsigned long long>(stg.tokens),
      static_cast<double>(stg.flushes) / static_cast<double>(stg.tokens),
      gdp_tot, stg.gdp_wo_gate * inv, stg.gdp_wv * inv, stg.gdp_wk * inv,
      stg.gdp_wq * inv, stg.gdp_w_beta * inv, stg.gdp_w_decay * inv,
      stg.gdp_step * inv, stg.gdp_wo * inv,
      dsa_tot, stg.dsa_qkv * inv, stg.dsa_attn * inv, stg.dsa_wo * inv,
      mlp_tot, stg.mlp_w1 * inv, stg.mlp_relu2 * inv, stg.mlp_w2 * inv,
      sh_tot, stg.shared_norm * inv, stg.shared_w1 * inv, stg.shared_relu2 * inv, stg.shared_w2 * inv,
      moe_a, stg.moe_step_a_norm * inv, stg.moe_gate * inv, stg.moe_down * inv,
      moe_routed, stg.moe_e8m0_w1 * inv, stg.moe_w1 * inv, stg.moe_e8m0_w2 * inv, stg.moe_w2 * inv,
      moe_merge, stg.moe_combine * inv, stg.moe_lnorm * inv, stg.moe_up * inv, stg.moe_add_write * inv,
      stg.streams_rw * inv,
      pen_tot, stg.pen_readout * inv, stg.pen_screen * inv, stg.pen_eval_tau * inv,
      stg.pen_collect * inv, stg.pen_eval_ids * inv, stg.pen_fallback * inv, stg.pen_argmax * inv,
      sum_all,
      stg.h_act_tot ? 100.0 * static_cast<double>(stg.h_act_nz) / stg.h_act_tot : 0.0,
      static_cast<unsigned long long>(stg.h_act_nz), static_cast<unsigned long long>(stg.h_act_tot),
      stg.shared_a_tot ? 100.0 * static_cast<double>(stg.shared_a_nz) / stg.shared_a_tot : 0.0,
      stg.mlp_a_tot ? 100.0 * static_cast<double>(stg.mlp_a_nz) / stg.mlp_a_tot : 0.0);
}

void DecodeContext::PrintGanttTrace() const {
  if (!gantt_trace || gantt_tokens.empty()) return;
  const size_t n = gantt_tokens.size();
  const size_t start = (n > 32u) ? (n - 32u) : 0u;
  std::fprintf(stderr, "\n=== NC16_GANTT_TRACE (%zu total gen tokens, showing [%zu..%zu)) ===\n", n, start, n);
  std::fprintf(stderr, "seq pos   tot_ms  w_sig   route   b1_rec  io_wt  b2_rec  lmh_wt  miss  pf_sub rdy inf reap0 prolog\n");
  std::vector<std::pair<uint32_t, size_t>> order;
  for (size_t i = start; i < n; ++i) {
    const auto& t = gantt_tokens[i];
    uint64_t s_ws = 0, s_rt = 0, s_b1 = 0, s_io = 0, s_b2 = 0;
    uint32_t s_miss = 0, s_pf = 0, s_rdy = 0, s_inf = 0, s_reap0 = 0;
    for (int L = 0; L < 28; ++L) {
      const auto& g = t.layers[L];
      s_ws += (g.t_wait_sig_1 - g.t_wait_sig_0);
      s_rt += (g.t_route_1 - g.t_wait_sig_1);
      if (g.n_miss > 0) {
        s_b1 += (g.t_b1_1 - g.t_sub_1);
        s_io += (g.t_io_1 - g.t_obs_1);
        s_b2 += (g.t_b2_1 - g.t_refill_1);
      } else {
        s_b1 += (g.t_b2_1 - g.t_sub_1);
      }
      s_miss += g.n_miss;
      s_pf += g.pf_sub + g.refill_sub;
      s_rdy += g.pf_rdy_hit;
      s_inf += g.pf_inf_hit;
      s_reap0 += g.reaped_start;
    }
    const uint32_t lmh_w = t.lmh_wait_1 - t.lmh_wait_0;
    std::fprintf(stderr, "%3u %3d  %6.2f  %6.2f  %6.2f  %6.2f  %6.2f  %6.2f  %6.2f  %4u  %6u %3u %3u %5u  %u\n",
                 t.seq, t.token_pos, t.tot_us / 1000.0, s_ws / 1000.0, s_rt / 1000.0,
                 s_b1 / 1000.0, s_io / 1000.0, s_b2 / 1000.0, lmh_w / 1000.0,
                 s_miss, s_pf, s_rdy, s_inf, s_reap0, t.prolog_pf_sub);
    order.push_back({t.tot_us, i});
  }
  std::sort(order.begin(), order.end());
  size_t show_idxs[2] = {order[order.size() / 2].second, order.back().second};
  const char* labels[2] = {"MEDIAN TOKEN", "SLOWEST TOKEN"};
  for (int k = 0; k < 2; ++k) {
    const auto& t = gantt_tokens[show_idxs[k]];
    std::fprintf(stderr, "\n--- %s: seq=%u pos=%d tok=%d tot=%.2fms embed=%.2fms prolog_pf=%u(%.2fms) prolog_gpu_rec=%.2fms lmh=%.2fms end_inf=%u ---\n",
                 labels[k], t.seq, t.token_pos, t.token_id, t.tot_us / 1000.0,
                 t.embed_us / 1000.0, t.prolog_pf_sub, t.prolog_pf_us / 1000.0,
                 t.prolog_gpu_us / 1000.0, (t.lmh_wait_1 - t.lmh_wait_0) / 1000.0, t.lmh_end_inf);
    std::fprintf(stderr, " L  blk typ nm  t0_ms  w_sig   rt  sub  b1_r  obs  io_wt  ref  b2_r | hit mis  MiB | pfr pfi | inf0 rp0 inf1 -> dsub psub inf2 ref inf3 | stg rdy free | cqes(ms_from_sub)\n");
    for (int L = 0; L < 28; ++L) {
      const auto& g = t.layers[L];
      const char* typ = (g.ltype == NC16_BLOCK_SHORTCUT_MOE_ATTN) ? "DSA" : "GDP";
      const uint32_t ws = g.t_wait_sig_1 - g.t_wait_sig_0;
      const uint32_t rt = g.t_route_1 - g.t_wait_sig_1;
      const uint32_t sub = g.t_sub_1 - g.t_route_1;
      const uint32_t b1 = (g.n_miss > 0) ? (g.t_b1_1 - g.t_sub_1) : (g.t_b2_1 - g.t_sub_1);
      const uint32_t obs = (g.n_miss > 0) ? (g.t_obs_1 - g.t_b1_1) : 0u;
      const uint32_t iow = (g.n_miss > 0) ? (g.t_io_1 - g.t_obs_1) : 0u;
      const uint32_t ref = (g.n_miss > 0) ? (g.t_refill_1 - g.t_io_1) : 0u;
      const uint32_t b2 = (g.n_miss > 0) ? (g.t_b2_1 - g.t_refill_1) : 0u;
      std::fprintf(stderr, "%2d %4d %s %2u %6.2f %6.2f %4.2f %4.2f %5.2f %4.2f %6.2f %4.2f %5.2f | %3u %3u %4.1f | %3u %3u | %4u %3u %4u -> %4u %4u %4u %3u %4u | %3u %3u %4u |",
                   L, g.b_idx, typ, g.n_non_moe_after,
                   g.t_wait_sig_0 / 1000.0, ws / 1000.0, rt / 1000.0, sub / 1000.0,
                   b1 / 1000.0, obs / 1000.0, iow / 1000.0, ref / 1000.0, b2 / 1000.0,
                   g.n_hit, g.n_miss, g.miss_bytes / (1024.0 * 1024.0),
                   g.pf_rdy_hit, g.pf_inf_hit,
                   g.inf_before_reap, g.reaped_start, g.inf_after_reap,
                   g.dem_sub, g.pf_sub, g.inf_after_sub, g.refill_sub, g.inf_after_refill,
                   g.staged_cnt, g.active_rdy_cnt, g.free_slots_cnt);
      for (uint32_t ci = 0; ci < g.n_cqe; ++ci) {
        const double dt = (static_cast<double>(g.cqe_ts[ci]) - static_cast<double>(g.t_sub_1)) / 1000.0;
        std::fprintf(stderr, " %.2f", dt);
      }
      std::fprintf(stderr, "\n");
    }
    std::fprintf(stderr, "LMH wait: t0=%.2fms -> t1=%.2fms (dur=%.2fms) end_inf=%u\n",
                 t.lmh_wait_0 / 1000.0, t.lmh_wait_1 / 1000.0,
                 (t.lmh_wait_1 - t.lmh_wait_0) / 1000.0, t.lmh_end_inf);
  }
}

float* DecodeContext::WsF32(const nc16_buf_slice_t& s) {
  return reinterpret_cast<float*>(ws_host + s.off);
}

int32_t* DecodeContext::WsI32(const nc16_buf_slice_t& s) {
  return reinterpret_cast<int32_t*>(ws_host + s.off);
}

uint64_t DecodeContext::DsaLayerBytes() const {
  return static_cast<uint64_t>(max_hot_kv_tokens) * 256ULL * sizeof(float);
}

uint64_t DecodeContext::DsaHotKOff(int32_t dsa_idx) const {
  return static_cast<uint64_t>(dsa_idx) * 2ULL * DsaLayerBytes();
}

uint64_t DecodeContext::DsaHotVOff(int32_t dsa_idx) const {
  return (static_cast<uint64_t>(dsa_idx) * 2ULL + 1ULL) * DsaLayerBytes();
}

int DecodeContext::Dispatch(void* kernel, uint32_t gx, uint32_t gy, uint32_t gz,
             const uint64_t* scalars, uint32_t n_scalars, void* const* bufs,
             const uint64_t* offs, const uint64_t* lens, uint32_t n_bufs,
             int barrier_after) {
  // #1091: count recorded dispatches/barriers here (single choke point) so
  // intra-CB fusion is measurable; gpu_submits only counts CB submissions.
  // Note: reusable-CB replays (cached_1cb) submit without re-recording, so
  // replayed steps do not re-increment these counters.
  perf.gpu_dispatches++;
  if (barrier_after) perf.gpu_barriers++;
  int rc = nc16_hal_batch_dispatch(hal, kernel, gx, gy, gz, scalars,
                                   n_scalars, bufs, offs, lens, n_bufs,
                                   barrier_after);
  if (rc != 0) {
    SetDecodeError(std::string("nc16_hal_batch_dispatch failed: ") +
                   nc16_hal_last_error());
  }
  return rc;
}

int DecodeContext::SubmitAsync(uint64_t* out_sig, bool device_only) {
  perf.gpu_submits++;
  int rc = device_only ? nc16_hal_batch_submit_device_only(hal, out_sig)
                       : nc16_hal_batch_submit_async(hal, out_sig);
  if (rc != 0) {
    SetDecodeError(std::string("nc16_hal_batch_submit_async failed: ") +
                   nc16_hal_last_error());
  }
  return rc;
}

int DecodeContext::WaitSignal(uint64_t sig) {
  if (sig == 0) return 0;
  const uint64_t t0 = NowUs();
  perf.gpu_waits++;
  int rc = nc16_hal_wait(hal, sig);
  perf.gpu_wait_us += (NowUs() - t0);
  if (rc != 0) {
    SetDecodeError(std::string("nc16_hal_wait failed: ") +
                   nc16_hal_last_error());
  }
  return rc;
}

uint64_t DecodeContext::SlotBaseOff(int32_t slot) const {
  return slot_byte_off[static_cast<size_t>(slot)];
}

uint8_t DecodeContext::ItemClass(int32_t iid) const {
  return use_multiclass_slabs ? item_class[static_cast<size_t>(iid)] : 0u;
}

uint32_t DecodeContext::FreeSlotCount(uint8_t cls) const {
  return use_multiclass_slabs
             ? static_cast<uint32_t>(class_free_slots[cls].size())
             : static_cast<uint32_t>(free_slots.size());
}

int32_t DecodeContext::AllocFreeSlot(uint8_t cls, uint64_t need_bytes) {
  auto& fl = use_multiclass_slabs ? class_free_slots[cls] : free_slots;
  if (fl.empty()) return -1;
  if (slab_arena_) {
    // #1035 packed mode: bind a free slot id to a variable-size arena span.
    if (need_bytes == 0) return -1;
    uint64_t taken_bytes = 0;
    const int64_t off = slab_arena_->Alloc(need_bytes, &taken_bytes);
    if (off < 0) return -1;  // OOM-safe: caller maps to the eviction path
    int32_t s = fl.back();
    fl.pop_back();
    slot_byte_off[static_cast<size_t>(s)] = static_cast<uint64_t>(off);
    slot_alloc_bytes_[static_cast<size_t>(s)] = taken_bytes;
    return s;
  }
  int32_t s = fl.back();
  fl.pop_back();
  return s;
}

void DecodeContext::ReturnFreeSlot(int32_t slot) {
  if (slot < 0) return;
  if (slab_arena_) {
    // #1035 packed mode: release the arena span before recycling the id.
    const uint64_t off = slot_byte_off[static_cast<size_t>(slot)];
    const uint64_t bytes = slot_alloc_bytes_[static_cast<size_t>(slot)];
    if (bytes != 0) {
      slab_arena_->Free(off, bytes);
      slot_alloc_bytes_[static_cast<size_t>(slot)] = 0ULL;
      slot_byte_off[static_cast<size_t>(slot)] = 0ULL;
    }
  }
  if (use_multiclass_slabs) {
    const uint8_t cls = slot_class[static_cast<size_t>(slot)];
    class_free_slots[cls].push_back(slot);
  } else {
    free_slots.push_back(slot);
  }
}

void DecodeContext::FlushDeferredFreeSlots() {
  if (!deferred_free_slots.empty()) {
    for (int32_t s : deferred_free_slots) ReturnFreeSlot(s);
    deferred_free_slots.clear();
  }
}

int32_t DecodeContext::EvictForArenaSlot(uint8_t cls, uint64_t need_bytes,
                                         const int32_t* pinned,
                                         uint32_t n_pinned) {
  int32_t ss = AllocFreeSlot(cls, need_bytes);
  if (ss >= 0) return ss;
  if (h1c_window) {
    while (ss < 0 && H1cEvictOldestWindowLoad(pinned, n_pinned)) {
      ss = AllocFreeSlot(cls, need_bytes);
    }
    if (ss >= 0) return ss;
  }
  // Relief for PackedSlabArena external fragmentation (free_bytes_ sufficient
  // but largest contiguous span < need_bytes) or free-list pressure: evict the
  // lowest-score unpinned resident cache item(s) FIRST so completed ready
  // prefetches for L+1..L+3 are preserved!
  struct SkipCtx {
    const DecodeContext* self;
    const int32_t* pinned;
    uint32_t n_pinned;
    uint8_t cls;
  } sctx{this, pinned, n_pinned, cls};
  auto skip_fn = [](int32_t iid, void* u) -> bool {
    const auto* sc = static_cast<const SkipCtx*>(u);
    if (iid < 0 || static_cast<size_t>(iid) >= sc->self->item_to_slot.size()) {
      return true;
    }
    const int32_t s = sc->self->item_to_slot[static_cast<size_t>(iid)];
    if (s < 0) return true;
    if (sc->self->use_multiclass_slabs && sc->self->ItemClass(iid) != sc->cls) {
      return true;
    }
    for (uint32_t p = 0; p < sc->n_pinned; ++p) {
      if (sc->pinned[p] == s) return true;
    }
    return false;
  };
  for (uint32_t tries = 0; tries < 256u && ss < 0; ++tries) {
    const int32_t ev_id = cache->EvictOne(skip_fn, &sctx);
    if (ev_id < 0) break;
    const int32_t old_s = item_to_slot[static_cast<size_t>(ev_id)];
    if (old_s >= 0) {
      item_to_slot[static_cast<size_t>(ev_id)] = -1;
      SyncGpuSlotEntry(ev_id, -1, nullptr);
      ReturnFreeSlot(old_s);
    }
    ss = AllocFreeSlot(cls, need_bytes);
  }
  if (ss < 0 && enable_spec_prefetch) {
    (void)ReclaimReadyPrefetches(cls, UINT32_MAX);
    ss = AllocFreeSlot(cls, need_bytes);
  }
  return ss;
}

void DecodeContext::ProcessCqeCompletions(
    const std::vector<nc16::SlabReadCompletion>& comps) {
  if (comps.empty()) return;
  if (ready_first_moe) {
    for (const auto& comp : comps) rf_tracker.MarkCompleted(comp.user_tag);
  }
  if (active_prefetches.empty()) return;
  for (const auto& comp : comps) {
    for (size_t i = 0; i < active_prefetches.size(); ++i) {
      if (active_prefetches[i].submitted &&
          active_prefetches[i].tag == comp.user_tag) {
        active_prefetches[i].ready = true;
        if (active_prefetches[i].abandoned) {
          ReturnFreeSlot(active_prefetches[i].slab_slot);
          active_prefetches[i] = active_prefetches.back();
          active_prefetches.pop_back();
        }
        break;
      }
    }
  }
}

int DecodeContext::MaterializeReadyMisses(const MissReqInfo* miss_reqs, uint32_t n_miss,
                           SlotDispatchInfo* miss_slots, bool* rf_done,
                           bool force_all) {
  for (uint32_t i = 0; i < n_miss; ++i) {
    if (rf_done[i]) continue;
    const auto& mr = miss_reqs[i];
    if (!force_all && !rf_tracker.IsCompleted(mr.slot_k)) continue;
    uint8_t* dst_slot = slab_pool_host + SlotBaseOff(mr.slab_slot);
    if (!slab_direct_io_safe) {
      std::memcpy(dst_slot, fallback_bounce.SlotPtr(i), mr.slab_bytes);
    }
    nc16_expert_slab_hdr_t sh;
    std::memcpy(&sh, dst_slot, sizeof(sh));
    if (sh.magic != NC16_SLAB_MAGIC) {
      SetDecodeError("corrupt expert slab magic after O_DIRECT read");
      return -1;
    }
    slot_hdrs[static_cast<size_t>(mr.slab_slot)] = sh;
    SyncGpuSlotEntry(mr.item_id, mr.slab_slot, &sh);
    miss_slots[i] = {mr.slot_k, mr.slab_slot, mr.item_id, sh};
    rf_done[i] = true;
  }
  return 0;
}

int DecodeContext::ReadyFirstWaitDemand(const uint64_t* demand_tags, uint32_t n_demand_tags,
                         const MissReqInfo* miss_reqs, uint32_t n_miss,
                         SlotDispatchInfo* miss_slots, bool* rf_done,
                         bool k1_early_dispatch, bool* rf_dispatched,
                         uint32_t* out_dispatched_cnt, uint32_t backfill_qd) {
  auto try_early_gpu_dispatch = [&]() -> int {
    if (!k1_early_dispatch || !rf_gpu_dispatch || !rf_dispatched ||
        !out_dispatched_cnt || n_miss < 2u || rf_tracker.AllCompleted()) {
      return 0;
    }
    SlotDispatchInfo early[16];
    uint32_t early_idx[16];
    uint32_t n_early = 0;
    for (uint32_t i = 0; i < n_miss; ++i) {
      if (rf_done[i] && !rf_dispatched[i]) {
        early[n_early] = miss_slots[i];
        early_idx[n_early] = i;
        n_early++;
      }
    }
    const uint32_t base = *out_dispatched_cnt;
    // Keep at least the final straggler miss(es) for Batch 2 (fused with Merge + Tail).
    if (n_early == 0 || (base + n_early) >= n_miss) return 0;
    if (!UseK1MoeBatched(early, n_early)) return 0;
    const uint64_t e8_off = 1024ULL + static_cast<uint64_t>(base) * 80ULL;
    const uint64_t w1_off = 1024ULL + static_cast<uint64_t>(base) * 48ULL;
    const uint64_t w2_off = 1024ULL + static_cast<uint64_t>(base) * 48ULL;
    if (e8_off + static_cast<uint64_t>(n_early) * 80ULL > ws.k1_e8_desc.len ||
        w1_off + static_cast<uint64_t>(n_early) * 48ULL > ws.k1_w1_desc.len ||
        w2_off + static_cast<uint64_t>(n_early) * 48ULL > ws.k1_w2_desc.len) {
      return 0;
    }
    if (nc16_hal_batch_begin(hal) != 0) {
      SetDecodeError(std::string("batch_begin (RF-Miss) failed: ") +
                     nc16_hal_last_error());
      return -1;
    }
    if (DispatchK1E8m0Batch(early, n_early, e8_off, 1, 3u) != 0) return -1;
    if (DispatchK1MoeW1Batch(early, n_early, w1_off, 1) != 0) return -1;
    if (DispatchK1MoeW2Batch(early, n_early, w2_off, 1) != 0) return -1;
    uint64_t rf_sig = 0;
    if (SubmitAsync(&rf_sig, /*device_only=*/true) != 0) return -1;
    for (uint32_t j = 0; j < n_early; ++j) rf_dispatched[early_idx[j]] = true;
    *out_dispatched_cnt = base + n_early;
    return 0;
  };

  uint32_t guard = 0;
  while (!rf_tracker.AllCompleted() && uring->InFlight() > 0 &&
         guard++ < 65536u) {
    // Non-blocking batch CQE harvest first: all already-ready completions are
    // materialized before we ever block for a new CQE (0 syscalls when ready).
    uring_comps_scratch.clear();
    int hrc = uring->ReapReadyCompletions(&uring_comps_scratch);
    if (hrc != 0) return hrc;
    if (!uring_comps_scratch.empty()) {
      ProcessCqeCompletions(uring_comps_scratch);
      if (MaterializeReadyMisses(miss_reqs, n_miss, miss_slots, rf_done) != 0) {
        return -1;
      }
      if (gantt_cur && prev_moe_layer_idx >= 0 && prev_moe_layer_idx < 28) {
        auto& gl = gantt_cur->layers[prev_moe_layer_idx];
        const uint32_t now_rel = static_cast<uint32_t>(NowUs() - gantt_cur->t0_us);
        for (const auto& cqe : uring_comps_scratch) {
          if (!cqe.is_prefetch && gl.n_cqe < 16u) gl.cqe_ts[gl.n_cqe++] = now_rel;
        }
      }
      if (try_early_gpu_dispatch() != 0) return -1;
    }
    if (rf_tracker.AllCompleted() || uring->InFlight() == 0) break;
    // Wait for exactly one event-driven CQE (io_uring_wait_cqe_nr, no spin).
    uring_comps_scratch.clear();
    int rc = uring->WaitCompletions(1, &uring_comps_scratch);
    if (rc != 0) return rc;
    ProcessCqeCompletions(uring_comps_scratch);
    if (MaterializeReadyMisses(miss_reqs, n_miss, miss_slots, rf_done) != 0) {
      return -1;
    }
    if (gantt_cur && prev_moe_layer_idx >= 0 && prev_moe_layer_idx < 28) {
      auto& gl = gantt_cur->layers[prev_moe_layer_idx];
      const uint32_t now_rel = static_cast<uint32_t>(NowUs() - gantt_cur->t0_us);
      for (const auto& cqe : uring_comps_scratch) {
        if (!cqe.is_prefetch && gl.n_cqe < 16u) gl.cqe_ts[gl.n_cqe++] = now_rel;
      }
    }
    if (try_early_gpu_dispatch() != 0) return -1;
    // Backfill freed NVMe queue slots with staged router-lookahead prefetches
    // while demand misses drain, so the drive stays saturated instead of
    // idling at QD < spec_hw_qd between completions.
    const uint32_t eff_bf_qd = (backfill_qd > 0u) ? backfill_qd : spec_hw_qd;
    if (enable_spec_prefetch && slab_direct_io_safe && !BisectActive() &&
        uring->InFlight() < eff_bf_qd) {
      uring_reqs_scratch.clear();
      PumpStagedPrefetches(uring_reqs_scratch, /*pending_demand_reads=*/0u,
                           eff_bf_qd, spec_max_ready, /*min_res_override=*/0u);
      if (!uring_reqs_scratch.empty()) {
        uring_comps_scratch.clear();
        int prc = uring->SubmitAsync(uring_reqs_scratch, &uring_comps_scratch);
        if (prc != 0) return prc;
        ProcessCqeCompletions(uring_comps_scratch);
      }
    }
  }
  if (!rf_tracker.AllCompleted()) {
    // Defensive fallback: classic wait-all for untracked stragglers.
    uring_comps_scratch.clear();
    int rc = enable_spec_prefetch
                 ? uring->WaitForTags(demand_tags, n_demand_tags,
                                      &uring_comps_scratch)
                 : uring->WaitCompletions(n_miss, &uring_comps_scratch);
    if (rc != 0) return rc;
    ProcessCqeCompletions(uring_comps_scratch);
  }
  return MaterializeReadyMisses(miss_reqs, n_miss, miss_slots, rf_done,
                               /*force_all=*/true);
}

int DecodeContext::StageCrystalBallPrefetch(const int32_t* layers,
                                            const int32_t* experts,
                                            const float* probs,
                                            const int32_t* modes, uint32_t n,
                                            uint32_t epoch) {
  if (!cb_queue) return -1;
  if (n == 0 || !layers || !experts || !probs) return 0;
  uint32_t staged = 0;
  for (uint32_t i = 0; i < n; ++i) {
    const int32_t l = layers[i];
    const int32_t e = experts[i];
    if (l < 0 || static_cast<uint32_t>(l) >= n_moe_layers || e < 0 ||
        static_cast<uint32_t>(e) >= n_experts) {
      continue;
    }
    const int32_t iid =
        expert_map[static_cast<size_t>(l) * n_experts +
                   static_cast<uint32_t>(e)];
    if (iid < 0 || static_cast<size_t>(iid) >= item_to_slot.size()) continue;
    if (cache->IsResident(iid) || item_to_slot[static_cast<size_t>(iid)] >= 0)
      continue;
    if (static_cast<size_t>(iid) < prefetch_item_mask.size() &&
        prefetch_item_mask[static_cast<size_t>(iid)] != 0u)
      continue;
    const auto& ed = expert_toc[static_cast<size_t>(iid)];
    nc16::StagedIoRequest item;
    item.req.file_offset = ed.file_offset;
    item.req.length = ed.slab_bytes;
    item.req.dst = nullptr;
    item.req.user_tag = 0;
    item.req.is_prefetch = true;
    item.priority = nc16::IoPriority::kPrefetchDraft;
    item.moe_layer = l;
    item.expert_id = e;
    item.slab_mode = modes ? modes[i] : 0;
    item.score = probs[i];
    item.draft_epoch = epoch;
    const uint64_t before = cb_queue->DraftStagedBytes();
    cb_queue->StagePrefetch(item);
    if (cb_queue->DraftStagedBytes() > before) staged++;
  }
  return static_cast<int>(staged);
}

int DecodeContext::SetEvictionGuidance(const float* scores, uint32_t n_scores) {
  if (!cache) return -1;
  const size_t need =
      static_cast<size_t>(n_moe_layers) * static_cast<size_t>(n_experts);
  if (scores == nullptr || n_scores < need || need == 0) {
    cache->SetEvictionGuidance(nullptr);
    eviction_guidance_active = false;
    return 0;
  }
  if (eviction_guidance_buf.size() != need) eviction_guidance_buf.resize(need);
  std::memcpy(eviction_guidance_buf.data(), scores, need * sizeof(float));
  cache->SetEvictionGuidance(eviction_guidance_buf.data());
  eviction_guidance_active = true;
  eviction_guidance_updates++;
  return 0;
}

void DecodeContext::MarkCacheProtected(int32_t iid, uint8_t on) {
  if (iid < 0 || static_cast<size_t>(iid) >= cache_protect_mask.size()) return;
  cache_protect_mask[static_cast<size_t>(iid)] = on ? 1u : 0u;
}

void DecodeContext::SetPrefetchMask(int32_t iid, uint8_t on) {
  if (iid < 0) return;
  if (static_cast<size_t>(iid) < prefetch_item_mask.size()) {
    prefetch_item_mask[static_cast<size_t>(iid)] = on ? 1u : 0u;
  }
  MarkCacheProtected(iid, on);
}

void DecodeContext::ClearCacheProtection(const int32_t* iids, uint32_t n) {
  for (uint32_t i = 0; i < n; ++i) {
    const int32_t iid = iids[i];
    if (iid < 0 || static_cast<size_t>(iid) >= cache_protect_mask.size()) {
      continue;
    }
    // Keep protection while the item is still an active prefetch.
    const bool prefetch_active =
        static_cast<size_t>(iid) < prefetch_item_mask.size() &&
        prefetch_item_mask[static_cast<size_t>(iid)] != 0u;
    if (!prefetch_active) cache_protect_mask[static_cast<size_t>(iid)] = 0u;
  }
}

int DecodeContext::GetResidentBitmap(uint64_t* out_words,
                                     uint32_t n_words) const {
  if (!out_words || !cache || n_moe_layers == 0u || n_experts == 0u) return -1;
  const uint32_t total = n_moe_layers * n_experts;
  const uint32_t need_words = (total + 63u) / 64u;
  if (n_words < need_words || expert_map.size() < total) return -1;
  std::memset(out_words, 0,
              static_cast<size_t>(need_words) * sizeof(uint64_t));
  for (uint32_t idx = 0; idx < total; ++idx) {
    const int32_t iid = expert_map[idx];
    if (iid < 0 || static_cast<size_t>(iid) >= item_to_slot.size() ||
        cache->IsResident(iid) ||
        item_to_slot[static_cast<size_t>(iid)] >= 0 ||
        (static_cast<size_t>(iid) < prefetch_item_mask.size() &&
         prefetch_item_mask[static_cast<size_t>(iid)] != 0u)) {
      out_words[idx >> 6] |= (1ULL << (idx & 63u));
    }
  }
  return static_cast<int>(need_words);
}

int DecodeContext::PumpCrystalBallPrologue(uint32_t max_layer,
                                           uint32_t max_submit) {
  ActivatePendingCrystalBall();
  if (!enable_spec_prefetch || !slab_direct_io_safe || !uring ||
      consec_zero_miss_layers >= 28u || max_submit == 0u) {
    return 0;
  }
  uring_comps_scratch.clear();
  if (uring->InFlight() > 0) {
    (void)uring->ReapReadyCompletions(&uring_comps_scratch);
    ProcessCqeCompletions(uring_comps_scratch);
  }
  const uint32_t eff_qd = std::min<uint32_t>(max_submit, spec_hw_qd);
  const uint32_t cur_inf = uring->InFlight();
  if (cur_inf >= eff_qd) return 0;
  uint32_t budget = eff_qd - cur_inf;
  const uint32_t ready_and_inf = InFlightPrefetchCount() + ReadyPrefetchCount();
  if (ready_and_inf >= spec_max_ready + spec_hw_qd) return 0;
  budget = std::min<uint32_t>(budget, (spec_max_ready + spec_hw_qd) - ready_and_inf);

  uring_reqs_scratch.clear();
  while (budget > 0u) {
    int32_t best_i = -1;
    for (size_t i = 0; i < active_prefetches.size(); ++i) {
      const auto& pf = active_prefetches[i];
      if (pf.submitted || pf.abandoned || !pf.draft_tier) continue;
      if (pf.moe_layer < 0 || static_cast<uint32_t>(pf.moe_layer) > max_layer) {
        continue;
      }
      if (best_i < 0) {
        best_i = static_cast<int32_t>(i);
      } else {
        const auto& bp = active_prefetches[static_cast<size_t>(best_i)];
        if (pf.moe_layer < bp.moe_layer ||
            (pf.moe_layer == bp.moe_layer && pf.score > bp.score)) {
          best_i = static_cast<int32_t>(i);
        }
      }
    }
    if (best_i < 0) break;
    auto& pf = active_prefetches[static_cast<size_t>(best_i)];
    // Re-check residency at submission time: the item may have become
    // resident via a demand read since activation (entries are deliberately
    // unmasked until submission now, so classification cannot adopt them).
    if (cache->IsResident(pf.item_id) ||
        item_to_slot[static_cast<size_t>(pf.item_id)] >= 0) {
      active_prefetches[static_cast<size_t>(best_i)] = active_prefetches.back();
      active_prefetches.pop_back();
      continue;
    }
    const uint8_t cls = pf.cls;
    const uint32_t min_res = (use_multiclass_slabs && cls == 2u) ? 4u : 16u;
    if (FreeSlotCount(cls) <= min_res) break;
    const auto& ed = expert_toc[static_cast<size_t>(pf.item_id)];
    const int32_t ss = AllocFreeSlot(cls, ed.slab_bytes);
    if (ss < 0) break;
    const uint64_t tag = next_io_tag++;
    pf.slab_slot = ss;
    pf.tag = tag;
    pf.submitted = true;
    pf.ready = false;
    // Mask only now that the read is actually submitted: the mask suppresses
    // duplicate legacy prefetch candidates and marks the item in residency
    // bitmaps, which is only correct for in-flight/ready prefetches.
    SetPrefetchMask(pf.item_id, 1u);

    nc16::SlabReadRequest req;
    req.file_offset = ed.file_offset;
    req.length = ed.slab_bytes;
    req.dst = static_cast<void*>(slab_pool_host + SlotBaseOff(ss));
    req.user_tag = tag;
    req.is_prefetch = true;
    uring_reqs_scratch.push_back(req);
    perf.spec_prefetch_issued++;
    budget--;
  }
  if (uring_reqs_scratch.empty()) return 0;
  if (uring_reqs_scratch.size() > 1u) {
    std::sort(uring_reqs_scratch.begin(), uring_reqs_scratch.end(),
              [](const nc16::SlabReadRequest& a,
                 const nc16::SlabReadRequest& b) {
                return a.file_offset < b.file_offset;
              });
  }
  uring_comps_scratch.clear();
  const int rc = uring->SubmitAsync(uring_reqs_scratch, &uring_comps_scratch);
  ProcessCqeCompletions(uring_comps_scratch);
  return (rc == 0) ? static_cast<int>(uring_reqs_scratch.size()) : rc;
}

void DecodeContext::ActivatePendingCrystalBall() {
  if (!cb_queue) return;
  auto items = cb_queue->TakeStaged();
  if (items.empty()) return;
  std::sort(items.begin(), items.end(),
            [](const nc16::StagedIoRequest& a,
               const nc16::StagedIoRequest& b) {
              if (a.priority != b.priority)
                return static_cast<uint8_t>(a.priority) <
                       static_cast<uint8_t>(b.priority);
              if (a.moe_layer != b.moe_layer) return a.moe_layer < b.moe_layer;
              return a.score > b.score;
            });
  for (const auto& item : items) {
    if (item.priority != nc16::IoPriority::kPrefetchDraft) continue;
    if (item.draft_epoch > cb_active_epoch) {
      cb_active_epoch = item.draft_epoch;
    }
    const int32_t l = item.moe_layer;
    const int32_t e = item.expert_id;
    if (l < 0 || static_cast<uint32_t>(l) >= n_moe_layers || e < 0 ||
        static_cast<uint32_t>(e) >= n_experts)
      continue;
    const int32_t iid =
        expert_map[static_cast<size_t>(l) * n_experts +
                   static_cast<uint32_t>(e)];
    if (iid < 0 || static_cast<size_t>(iid) >= item_to_slot.size()) continue;
    if (cache->IsResident(iid) || item_to_slot[static_cast<size_t>(iid)] >= 0)
      continue;
    // Dedup against already-active entries by scanning active_prefetches.
    // The prefetch mask is intentionally NOT set here anymore: it now means
    // "submitted prefetch in flight/ready" and is set at submission time in
    // PumpCrystalBallPrologue. Masking at activation time suppressed legacy
    // router-lookahead candidates for entries that were never submitted,
    // which starved the proven spec prefetcher.
    bool already_active = false;
    for (const auto& ap : active_prefetches) {
      if (!ap.abandoned && ap.item_id == iid) {
        already_active = true;
        break;
      }
    }
    if (already_active) continue;
    PrefetchEntry pe;
    pe.item_id = iid;
    pe.slab_slot = -1;
    pe.moe_layer = l;
    pe.tag = 0;
    pe.slab_bytes = expert_toc[static_cast<size_t>(iid)].slab_bytes;
    pe.cls = ItemClass(iid);
    pe.priority = 4u;
    pe.score = item.score;
    pe.submitted = false;
    pe.ready = false;
    pe.abandoned = false;
    pe.draft_epoch = item.draft_epoch;
    pe.draft_tier = true;
    active_prefetches.push_back(pe);
  }
}

void DecodeContext::DrainNonEpochPrefetches(uint32_t keep_epoch) {
  if (keep_epoch == 0u) {
    DrainAllPrefetches();
    return;
  }
  bool has_keep = false;
  for (const auto& pf : active_prefetches) {
    if (pf.draft_tier && pf.draft_epoch == keep_epoch && !pf.abandoned) {
      has_keep = true;
      break;
    }
  }
  if (!has_keep) {
    DrainAllPrefetches();
    return;
  }
  if (uring && uring->InFlight() > 0) {
    uring_comps_scratch.clear();
    (void)uring->ReapReadyCompletions(&uring_comps_scratch);
    ProcessCqeCompletions(uring_comps_scratch);
  }
  size_t i = 0;
  while (i < active_prefetches.size()) {
    auto& pf = active_prefetches[i];
    if (pf.draft_tier && pf.draft_epoch == keep_epoch && !pf.abandoned) {
      ++i;
      continue;
    }
    if (!pf.abandoned && pf.item_id >= 0 &&
        static_cast<size_t>(pf.item_id) < prefetch_item_mask.size()) {
      SetPrefetchMask(pf.item_id, 0u);
    }
    if (!pf.submitted) {
      active_prefetches[i] = active_prefetches.back();
      active_prefetches.pop_back();
      continue;
    }
    if (pf.ready || pf.abandoned) {
      if (pf.slab_slot >= 0) ReturnFreeSlot(pf.slab_slot);
      active_prefetches[i] = active_prefetches.back();
      active_prefetches.pop_back();
      continue;
    }
    pf.abandoned = true;
    ++i;
  }
}

uint32_t DecodeContext::CancelCrystalBallEpoch(uint32_t min_epoch) {
  uint32_t cancelled = 0;
  if (cb_queue) cancelled += cb_queue->CancelStaleEpoch(min_epoch, nullptr);
  size_t i = 0;
  while (i < active_prefetches.size()) {
    auto& pf = active_prefetches[i];
    if (pf.draft_tier && pf.draft_epoch < min_epoch) {
      if (pf.item_id >= 0 &&
          static_cast<size_t>(pf.item_id) < prefetch_item_mask.size()) {
        SetPrefetchMask(pf.item_id, 0u);
      }
      if (!pf.submitted) {
        cancelled++;
        active_prefetches[i] = active_prefetches.back();
        active_prefetches.pop_back();
        continue;
      }
      if (pf.ready || pf.abandoned) {
        if (pf.slab_slot >= 0) ReturnFreeSlot(pf.slab_slot);
        cancelled++;
        active_prefetches[i] = active_prefetches.back();
        active_prefetches.pop_back();
        continue;
      }
      // In-flight stale draft read: mark H1c-polluted/abandoned; completion
      // reclaims the slot and never admits the slab into the expert cache.
      pf.abandoned = true;
      cancelled++;
    }
    ++i;
  }
  return cancelled;
}

uint32_t DecodeContext::CommitCrystalBallEpoch(uint32_t valid_epoch) {
  uint32_t promoted = 0;
  for (auto& pf : active_prefetches) {
    if (pf.draft_tier && pf.draft_epoch == valid_epoch && pf.priority == 4u) {
      pf.priority = static_cast<uint8_t>(
          (pf.moe_layer >= 0 && pf.moe_layer < 4)
              ? 1u
              : ((pf.moe_layer < 12) ? 2u : 3u));
      promoted++;
    }
  }
  return promoted;
}

void DecodeContext::IssueHorizonPrefetches(uint32_t cur_moe_idx) {
  if (!enable_spec_prefetch || !slab_direct_io_safe || !omni_suffix ||
      horizon_tokens.empty() || n_experts > 512u || n_moe_layers == 0u) {
    return;
  }
  for (uint32_t d = 1u; d <= 2u; ++d) {
    const uint32_t L = cur_moe_idx + d;
    if (L >= n_moe_layers) break;
    uint8_t resident_mask[512] = {};
    for (uint32_t e = 0; e < n_experts; ++e) {
      const int32_t iid =
          expert_map[static_cast<size_t>(L) * n_experts + e];
      if (iid < 0 || cache->IsResident(iid) ||
          item_to_slot[static_cast<size_t>(iid)] >= 0 ||
          prefetch_item_mask[static_cast<size_t>(iid)] != 0u) {
        resident_mask[e] = 1u;
      }
    }
    int32_t pred[4] = {};
    const uint32_t npred = omni_suffix->PredictHorizonColdExperts(
        horizon_tokens.data(), static_cast<uint32_t>(horizon_tokens.size()), L,
        resident_mask, pred, std::min<uint32_t>(4u, n_experts));
    for (uint32_t j = 0; j < npred; ++j) {
      const int32_t eid = pred[j];
      if (eid < 0 || static_cast<uint32_t>(eid) >= n_experts) continue;
      const int32_t iid =
          expert_map[static_cast<size_t>(L) * n_experts +
                     static_cast<uint32_t>(eid)];
      if (iid < 0 || cache->IsResident(iid) ||
          item_to_slot[static_cast<size_t>(iid)] >= 0 ||
          prefetch_item_mask[static_cast<size_t>(iid)] != 0u) {
        continue;
      }
      PrefetchEntry pe;
      pe.item_id = iid;
      pe.slab_slot = -1;
      pe.moe_layer = static_cast<int32_t>(L);
      pe.tag = 0;
      pe.slab_bytes = expert_toc[static_cast<size_t>(iid)].slab_bytes;
      pe.cls = ItemClass(iid);
      pe.priority = static_cast<uint8_t>(d == 1u ? 1u : 2u);
      pe.score = 0.8f - 0.1f * static_cast<float>(d);
      pe.submitted = false;
      pe.ready = false;
      pe.abandoned = false;
      active_prefetches.push_back(pe);
      SetPrefetchMask(iid, 1u);
      perf.verify_k_hopt_prefetches++;
    }
  }
}

uint32_t DecodeContext::InFlightPrefetchCount() const {
  uint32_t n = 0;
  for (const auto& pf : active_prefetches) {
    if (pf.submitted && !pf.ready) n++;
  }
  return n;
}

uint32_t DecodeContext::ReadyPrefetchCount() const {
  uint32_t n = 0;
  for (const auto& pf : active_prefetches) {
    if (pf.submitted && pf.ready && !pf.abandoned) n++;
  }
  return n;
}

void DecodeContext::PumpStagedPrefetches(
    std::vector<nc16::SlabReadRequest>& out_reqs,
    uint32_t pending_demand_reads, uint32_t hw_qd_override,
    uint32_t max_ready_override, uint32_t min_res_override,
    bool allow_draft_tier) {
  if (!enable_spec_prefetch || !slab_direct_io_safe) return;
  const uint32_t eff_hw_qd = (hw_qd_override > 0u) ? hw_qd_override : spec_hw_qd;
  const uint32_t eff_max_ready =
      (max_ready_override > 0u) ? max_ready_override : spec_max_ready;
  const uint32_t cur_inflight =
      uring->InFlight() + pending_demand_reads;
  if (cur_inflight >= eff_hw_qd) return;
  uint32_t budget = eff_hw_qd - cur_inflight;
  uint32_t ready_and_inf = InFlightPrefetchCount() + ReadyPrefetchCount();
  if (ready_and_inf >= eff_max_ready + eff_hw_qd) return;
  uint32_t ram_budget = (eff_max_ready + eff_hw_qd) - ready_and_inf;
  if (budget > ram_budget) budget = ram_budget;

  const size_t pref_begin = out_reqs.size();
  while (budget > 0) {
    int32_t best_i = -1;
    for (size_t i = 0; i < active_prefetches.size(); ++i) {
      const auto& pf = active_prefetches[i];
      if (pf.submitted || pf.abandoned) continue;
      if (pf.draft_tier && pf.priority >= 4u) {
        (void)allow_draft_tier;
        continue;
      }
      if (best_i < 0) {
        best_i = static_cast<int32_t>(i);
      } else {
        const auto& bp = active_prefetches[static_cast<size_t>(best_i)];
        if (pf.priority < bp.priority ||
            (pf.priority == bp.priority && pf.moe_layer < bp.moe_layer) ||
            (pf.priority == bp.priority && pf.moe_layer == bp.moe_layer &&
             pf.score > bp.score)) {
          best_i = static_cast<int32_t>(i);
        }
      }
    }
    if (best_i < 0) break;
    auto& pf = active_prefetches[static_cast<size_t>(best_i)];
    const uint8_t cls = pf.cls;
    const uint32_t min_res =
        (min_res_override > 0u)
            ? min_res_override
            : ((use_multiclass_slabs && cls == 2u) ? 2u : 10u);
    if (FreeSlotCount(cls) <= min_res) {
      // Cannot promote this class right now; cancel cleanly with 0 SSD bytes.
      if (pf.item_id >= 0 &&
          static_cast<size_t>(pf.item_id) < prefetch_item_mask.size()) {
        SetPrefetchMask(pf.item_id, 0u);
      }
      active_prefetches[static_cast<size_t>(best_i)] = active_prefetches.back();
      active_prefetches.pop_back();
      spec_staged_cancelled_zero_io++;
      continue;
    }
    const uint64_t sb = expert_toc[static_cast<size_t>(pf.item_id)].slab_bytes;
    int32_t ss = AllocFreeSlot(cls, sb);
    if (ss < 0 && slab_arena_ && cache && slab_arena_->free_bytes() >= sb) {
      // PackedSlabArena can hold plenty of free_bytes across slightly smaller
      // holes (e.g. 2.75 MiB free vs 2.95 MiB needed). Evict up to 4 lowest-
      // score unpinned cold items to open a contiguous span without starving
      // prefetching or touching any active/protected slots.
      struct PfSkipCtx {
        const DecodeContext* self;
      } sctx{this};
      auto skip_fn = [](int32_t iid, void* u) -> bool {
        const auto* sc = static_cast<const PfSkipCtx*>(u);
        if (iid < 0 || static_cast<size_t>(iid) >= sc->self->item_to_slot.size()) {
          return true;
        }
        if (sc->self->item_to_slot[static_cast<size_t>(iid)] < 0) return true;
        if (static_cast<size_t>(iid) < sc->self->cache_protect_mask.size() &&
            sc->self->cache_protect_mask[static_cast<size_t>(iid)] != 0u) {
          return true;
        }
        return false;
      };
      for (uint32_t tries = 0; tries < 4u && ss < 0; ++tries) {
        const int32_t ev_id = cache->EvictOne(skip_fn, &sctx);
        if (ev_id < 0) break;
        const int32_t old_s = item_to_slot[static_cast<size_t>(ev_id)];
        if (old_s >= 0) {
          item_to_slot[static_cast<size_t>(ev_id)] = -1;
          SyncGpuSlotEntry(ev_id, -1, nullptr);
          ReturnFreeSlot(old_s);
        }
        ss = AllocFreeSlot(cls, sb);
      }
    }
    if (ss < 0) break;
    const auto& ed = expert_toc[static_cast<size_t>(pf.item_id)];
    const uint64_t tag = next_io_tag++;
    pf.slab_slot = ss;
    pf.tag = tag;
    pf.submitted = true;
    pf.ready = false;

    nc16::SlabReadRequest req;
    req.file_offset = ed.file_offset;
    req.length = ed.slab_bytes;
    req.dst = static_cast<void*>(slab_pool_host + SlotBaseOff(ss));
    req.user_tag = tag;
    req.is_prefetch = true;
    out_reqs.push_back(req);
    perf.spec_prefetch_issued++;
    budget--;
  }
  // LBA-sort newly appended prefetch requests (keeps all demand misses ahead).
  if (out_reqs.size() - pref_begin > 1u) {
    std::sort(out_reqs.begin() + static_cast<std::ptrdiff_t>(pref_begin),
              out_reqs.end(),
              [](const nc16::SlabReadRequest& a,
                 const nc16::SlabReadRequest& b) {
                return a.file_offset < b.file_offset;
              });
  }
}

uint32_t DecodeContext::ReclaimReadyPrefetches(uint8_t cls, uint32_t need) {
  uint32_t reclaimed = 0;
  size_t i = 0;
  while (i < active_prefetches.size() && reclaimed < need) {
    const auto& pf = active_prefetches[i];
    if (pf.submitted && pf.ready && pf.cls == cls && pf.slab_slot >= 0) {
      if (!pf.abandoned && pf.item_id >= 0 &&
          static_cast<size_t>(pf.item_id) < prefetch_item_mask.size()) {
        SetPrefetchMask(pf.item_id, 0u);
      }
      ReturnFreeSlot(pf.slab_slot);
      active_prefetches[i] = active_prefetches.back();
      active_prefetches.pop_back();
      reclaimed++;
      continue;
    }
    ++i;
  }
  return reclaimed;
}

void DecodeContext::ObserveTokenEarlyAndCoAct(uint32_t moe_idx, const int32_t* top10,
                               uint32_t k_cnt) {
  // 1. Update online TokenExpertTable for M00..M05 (< 50 ns)
  if (cur_step_token_id >= 0 && moe_idx < kTokenEarlyLayers &&
      !token_early_table.empty()) {
    const uint32_t slot =
        static_cast<uint32_t>(cur_step_token_id) & (kTokenTableSlots - 1u);
    auto& ent = token_early_table[slot];
    if (ent.token_id != cur_step_token_id) {
      ent = TokenEarlyEntry{};
      ent.token_id = cur_step_token_id;
    }
    if (ent.seen[moe_idx] < 60000u) ent.seen[moe_idx]++;
    for (uint32_t k = 0; k < k_cnt; ++k) {
      const uint16_t eid = static_cast<uint16_t>(top10[k]);
      int found = -1;
      int min_j = 0;
      for (int j = 0; j < 8; ++j) {
        if (ent.exp_cnt[moe_idx][j] > 0 && ent.exp_id[moe_idx][j] == eid) {
          found = j;
          break;
        }
        if (ent.exp_cnt[moe_idx][j] < ent.exp_cnt[moe_idx][min_j]) min_j = j;
      }
      if (found >= 0) {
        if (ent.exp_cnt[moe_idx][found] < 60000u) ent.exp_cnt[moe_idx][found]++;
      } else if (ent.exp_cnt[moe_idx][min_j] <= 1u) {
        ent.exp_id[moe_idx][min_j] = eid;
        ent.exp_cnt[moe_idx][min_j] = 1u;
      }
    }
  }
  // 2. Update online L-1 -> L CoActTable (< 2 us)
  if (moe_idx > 0 && prev_moe_layer_idx == static_cast<int32_t>(moe_idx - 1u) &&
      !coact_table.empty()) {
    const size_t base = static_cast<size_t>(moe_idx - 1u) * n_experts;
    for (uint32_t a = 0; a < prev_moe_topk; ++a) {
      const int32_t src_e = prev_moe_top10[a];
      if (src_e < 0 || static_cast<uint32_t>(src_e) >= n_experts) continue;
      auto& row = coact_table[base + static_cast<size_t>(src_e)];
      if (row.seen < 60000u) row.seen++;
      for (uint32_t b = 0; b < k_cnt; ++b) {
        const uint16_t dst_e = static_cast<uint16_t>(top10[b]);
        int found = -1;
        int min_j = 0;
        for (int j = 0; j < 4; ++j) {
          if (row.cnt[j] > 0 && row.dst[j] == dst_e) { found = j; break; }
          if (row.cnt[j] < row.cnt[min_j]) min_j = j;
        }
        if (found >= 0) {
          if (row.cnt[found] < 60000u) row.cnt[found]++;
        } else if (row.cnt[min_j] <= 1u) {
          row.dst[min_j] = dst_e;
          row.cnt[min_j] = 1u;
        }
      }
    }
  }
  prev_moe_layer_idx = static_cast<int32_t>(moe_idx);
  prev_moe_topk = std::min<uint32_t>(k_cnt, 16u);
  for (uint32_t k = 0; k < prev_moe_topk; ++k) prev_moe_top10[k] = top10[k];
}

void DecodeContext::IssuePrologueTokenPrefetches(int32_t token_id,
                                  std::vector<nc16::SlabReadRequest>& out_reqs) {
  if (!enable_spec_prefetch || !spec_enable_prologue_prefetch ||
      !slab_direct_io_safe || consec_zero_miss_layers >= 28u ||
      token_id < 0 || token_early_table.empty()) {
    return;
  }
  const uint32_t slot =
      static_cast<uint32_t>(token_id) & (kTokenTableSlots - 1u);
  const auto& ent = token_early_table[slot];
  if (ent.token_id != token_id) return;

  for (uint32_t L = 0; L < 3u && L < n_moe_layers; ++L) {
    if (ent.seen[L] < 2u) continue;
    const float inv_seen = 1.0f / static_cast<float>(ent.seen[L]);
    for (int j = 0; j < 8; ++j) {
      if (ent.exp_cnt[L][j] == 0u) continue;
      const float prob = static_cast<float>(ent.exp_cnt[L][j]) * inv_seen;
      if (prob < 0.50f) continue;
      const uint32_t eid = ent.exp_id[L][j];
      if (eid >= n_experts) continue;
      const int32_t iid =
          expert_map[static_cast<size_t>(L) * n_experts + eid];
      if (iid < 0 || cache->IsResident(iid) ||
          prefetch_item_mask[static_cast<size_t>(iid)] != 0u) {
        continue;
      }
      PrefetchEntry pe;
      pe.item_id = iid;
      pe.slab_slot = -1;
      pe.moe_layer = static_cast<int32_t>(L);
      pe.tag = 0;
      pe.slab_bytes = expert_toc[static_cast<size_t>(iid)].slab_bytes;
      pe.cls = ItemClass(iid);
      pe.priority = static_cast<uint8_t>(1u + L);
      pe.score = prob;
      pe.submitted = false;
      pe.ready = false;
      pe.abandoned = false;
      active_prefetches.push_back(pe);
      SetPrefetchMask(iid, 1u);
    }
  }
  PumpStagedPrefetches(out_reqs, /*pending_demand_reads=*/0u);
}

void DecodeContext::DrainAllPrefetches() {
  if (active_prefetches.empty() && uring->InFlight() == 0) return;
  uring_comps_scratch.clear();
  if (uring->InFlight() > 0) {
    (void)uring->DrainCompletions(&uring_comps_scratch);
  }
  for (const auto& pf : active_prefetches) {
    if (!pf.abandoned && pf.item_id >= 0 &&
        static_cast<size_t>(pf.item_id) < prefetch_item_mask.size()) {
      SetPrefetchMask(pf.item_id, 0u);
    }
    if (pf.submitted && pf.slab_slot >= 0) {
      ReturnFreeSlot(pf.slab_slot);
    }
  }
  active_prefetches.clear();
}

void DecodeContext::ReleaseStalePrefetches(int32_t max_layer_done) {
  size_t i = 0;
  while (i < active_prefetches.size()) {
    auto& pf = active_prefetches[i];
    if (!pf.abandoned && pf.moe_layer <= max_layer_done) {
      if (pf.item_id >= 0 &&
          static_cast<size_t>(pf.item_id) < prefetch_item_mask.size()) {
        SetPrefetchMask(pf.item_id, 0u);
      }
      if (!pf.submitted) {
        // Zero-I/O cancellation in userspace: 0 SSD bytes wasted!
        spec_staged_cancelled_zero_io++;
        active_prefetches[i] = active_prefetches.back();
        active_prefetches.pop_back();
        continue;
      }
      perf.spec_prefetch_wasted++;
      if (pf.ready) {
        ReturnFreeSlot(pf.slab_slot);
        active_prefetches[i] = active_prefetches.back();
        active_prefetches.pop_back();
        continue;
      }
      pf.abandoned = true;
    }
    ++i;
  }
}

void DecodeContext::IssueRouterLookaheadPrefetches(
    std::vector<nc16::SlabReadRequest>& out_reqs,
    uint32_t pending_demand_reads, bool stage_only,
    const float* spec_logits_override) {
  if (!enable_spec_prefetch || !slab_direct_io_safe ||
      consec_zero_miss_layers >= 28u ||
      spec_prefetch_max_per_layer == 0 || spec_cand_count == 0 ||
      (!spec_logits_override && ws.k1_spec_router_logits.len == 0)) {
    return;
  }
  const uint32_t max_ram_total = spec_max_ready + spec_hw_qd;
  if (InFlightPrefetchCount() + ReadyPrefetchCount() >= max_ram_total) return;

  for (uint32_t d = 0; d < spec_cand_count; ++d) {
    const int32_t next_b_idx = spec_cand_b_idx[d];
    if (next_b_idx < 0 || static_cast<size_t>(next_b_idx) >= blocks.size()) {
      continue;
    }
    const auto& nb = blocks[static_cast<size_t>(next_b_idx)];
    if (nb.moe_idx < 0 || static_cast<uint32_t>(nb.moe_idx) >= n_moe_layers) {
      continue;
    }
    const uint32_t next_moe = static_cast<uint32_t>(nb.moe_idx);
    const uint32_t depth_cap =
        (d == 0u)
            ? spec_prefetch_max_per_layer
            : std::max<uint32_t>(
                  1u, (spec_prefetch_max_per_layer > d)
                          ? (spec_prefetch_max_per_layer - d)
                          : 1u);
    uint32_t already_L = 0;
    for (const auto& pf : active_prefetches) {
      if (!pf.abandoned && (!pf.draft_tier || pf.submitted) &&
          pf.moe_layer == static_cast<int32_t>(next_moe)) {
        already_L++;
      }
    }
    if (already_L >= depth_cap) continue;

    float r_logits_loc[512];
    const float* src_rl =
        spec_logits_override ? spec_logits_override
                             : WsF32(ws.k1_spec_router_logits);
    std::memcpy(r_logits_loc,
                src_rl + static_cast<size_t>(d) * n_experts,
                static_cast<size_t>(n_experts) * sizeof(float));
    const float* r_bias =
        (cached_router_biases.size() >=
         static_cast<size_t>(next_moe + 1u) * n_experts)
            ? (cached_router_biases.data() +
               static_cast<size_t>(next_moe) * n_experts)
            : reinterpret_cast<const float*>(param_f32_host +
                                             nb.moe_router_biases.off);
    float keys[512];
    int32_t order[512];
    for (uint32_t e = 0; e < n_experts; ++e) {
      float x = r_logits_loc[e];
      if (x > 60.0f) x = 60.0f;
      if (x < -60.0f) x = -60.0f;
      keys[e] = (1.0f / (1.0f + expf(-x))) + r_bias[e];
      order[e] = static_cast<int32_t>(e);
    }

    // Fuse causal L -> L+1 CoAct Markov & early-layer TokenExpertTable priors
    // on immediate next layer (d == 0) to lift borderline true-positive recall!
    float aux_boost[512] = {};
    if (d == 0u && next_moe > 0u &&
        prev_moe_layer_idx == static_cast<int32_t>(next_moe - 1u) &&
        !coact_table.empty()) {
      const size_t base = static_cast<size_t>(next_moe - 1u) * n_experts;
      for (uint32_t a = 0; a < prev_moe_topk; ++a) {
        const int32_t src_e = prev_moe_top10[a];
        if (src_e < 0 || static_cast<uint32_t>(src_e) >= n_experts) continue;
        const auto& row = coact_table[base + static_cast<size_t>(src_e)];
        if (row.seen < 4u) continue;
        const float inv_s = 0.04f / static_cast<float>(row.seen);
        for (int j = 0; j < 4; ++j) {
          if (row.cnt[j] >= 2u && row.dst[j] < n_experts) {
            aux_boost[row.dst[j]] += static_cast<float>(row.cnt[j]) * inv_s;
          }
        }
      }
    }
    if (d == 0u && next_moe < kTokenEarlyLayers && cur_step_token_id >= 0 &&
        !token_early_table.empty()) {
      const auto& ent =
          token_early_table[static_cast<uint32_t>(cur_step_token_id) &
                            (kTokenTableSlots - 1u)];
      if (ent.token_id == cur_step_token_id && ent.seen[next_moe] >= 2u) {
        const float inv_s = 0.06f / static_cast<float>(ent.seen[next_moe]);
        for (int j = 0; j < 8; ++j) {
          if (ent.exp_cnt[next_moe][j] > 0u &&
              ent.exp_id[next_moe][j] < n_experts) {
            aux_boost[ent.exp_id[next_moe][j]] +=
                static_cast<float>(ent.exp_cnt[next_moe][j]) * inv_s;
          }
        }
      }
    }

    const uint32_t k_chk = std::min<uint32_t>(topk + 2u, n_experts);
    std::partial_sort(order, order + k_chk, order + n_experts,
                      [&keys](int32_t a, int32_t b_id) {
                        if (keys[a] != keys[b_id]) return keys[a] > keys[b_id];
                        return a < b_id;
                      });
    const float eff_margin =
        std::max(spec_prefetch_min_score,
                 static_cast<float>(d) * spec_depth_margin);
    const float cutoff =
        (topk < n_experts) ? (keys[order[topk]] + eff_margin) : -1e9f;

    uint32_t queued = already_L;
    for (uint32_t sk = 0; sk < topk && queued < depth_cap; ++sk) {
      const int32_t eid = order[sk];
      const float fused_key = keys[eid] + aux_boost[eid];
      if (fused_key < cutoff) continue;
      const int32_t iid = expert_map[static_cast<size_t>(next_moe) * n_experts +
                                     static_cast<size_t>(eid)];
      if (iid < 0 || cache->IsResident(iid) ||
          prefetch_item_mask[static_cast<size_t>(iid)] != 0u) {
        continue;
      }
      PrefetchEntry pe;
      pe.item_id = iid;
      pe.slab_slot = -1;
      pe.moe_layer = static_cast<int32_t>(next_moe);
      pe.tag = 0;
      pe.slab_bytes = expert_toc[static_cast<size_t>(iid)].slab_bytes;
      pe.cls = ItemClass(iid);
      pe.priority = static_cast<uint8_t>(std::min<uint32_t>(3u, 1u + d));
      pe.score = fused_key - keys[order[topk]];
      pe.submitted = false;
      pe.ready = false;
      pe.abandoned = false;
      active_prefetches.push_back(pe);
      SetPrefetchMask(iid, 1u);
      queued++;
    }
  }
  if (!stage_only) {
    PumpStagedPrefetches(out_reqs, pending_demand_reads);
  }
}

void DecodeContext::VkIssueRouterLookaheadPrefetches(
    uint32_t k_cur, std::vector<nc16::SlabReadRequest>& out_reqs,
    uint32_t pending_demand_reads, bool stage_only, uint32_t hw_qd_override,
    uint32_t max_ready_override, uint32_t min_res_override,
    bool allow_draft_tier) {
  if (!enable_spec_prefetch || !slab_direct_io_safe ||
      consec_zero_miss_layers >= 28u ||
      spec_prefetch_max_per_layer == 0 || spec_cand_count == 0 ||
      k_cur == 0u || vk.spec_router_logits.len == 0) {
    return;
  }
  const uint32_t eff_hw_qd = (hw_qd_override > 0u) ? hw_qd_override : spec_hw_qd;
  const uint32_t eff_max_ready =
      (max_ready_override > 0u) ? max_ready_override : spec_max_ready;
  const uint32_t max_ram_total = eff_max_ready + eff_hw_qd;
  if (InFlightPrefetchCount() + ReadyPrefetchCount() >= max_ram_total) return;

  const uint32_t k_use = std::min<uint32_t>(k_cur, vk_max_k);
  float r_logits_loc[NC16_VERIFY_MAX_K * 512];
  for (uint32_t d = 0; d < spec_cand_count; ++d) {
    const int32_t next_b_idx = spec_cand_b_idx[d];
    if (next_b_idx < 0 || static_cast<size_t>(next_b_idx) >= blocks.size()) {
      continue;
    }
    const auto& nb = blocks[static_cast<size_t>(next_b_idx)];
    if (nb.moe_idx < 0 || static_cast<uint32_t>(nb.moe_idx) >= n_moe_layers) {
      continue;
    }
    const uint32_t next_moe = static_cast<uint32_t>(nb.moe_idx);
    // Scale per-layer prefetch cap with k_cur so multi-token cold unions at L+1
    // are covered, while keeping L+2 conservative to avoid wasted I/O.
    const uint32_t base_cap =
        (k_use <= 1u)
            ? spec_prefetch_max_per_layer
            : std::min<uint32_t>(16u, spec_prefetch_max_per_layer + k_use * 2u);
    const uint32_t depth_cap =
        (d == 0u) ? base_cap
                  : std::max<uint32_t>(2u, base_cap / (1u + d));
    uint32_t already_L = 0;
    for (const auto& pf : active_prefetches) {
      if (!pf.abandoned && (!pf.draft_tier || pf.submitted) &&
          pf.moe_layer == static_cast<int32_t>(next_moe)) {
        already_L++;
      }
    }
    if (already_L >= depth_cap) continue;

    // Fixed per-depth stride = vk_max_k * n_experts floats (safe across mid-layer truncation).
    const size_t depth_off_f =
        static_cast<size_t>(d) * static_cast<size_t>(vk_max_k) * n_experts;
    std::memcpy(r_logits_loc, VkF32(vk.spec_router_logits) + depth_off_f,
                static_cast<size_t>(k_use) * n_experts * sizeof(float));
    const float* r_bias =
        (cached_router_biases.size() >=
         static_cast<size_t>(next_moe + 1u) * n_experts)
            ? (cached_router_biases.data() +
               static_cast<size_t>(next_moe) * n_experts)
            : reinterpret_cast<const float*>(param_f32_host +
                                             nb.moe_router_biases.off);

    // Optional CoAct + TokenEarly boost for t=0 on immediate next layer (d==0).
    float aux_boost[512] = {};
    if (d == 0u && next_moe > 0u &&
        prev_moe_layer_idx == static_cast<int32_t>(next_moe - 1u) &&
        !coact_table.empty()) {
      const size_t base = static_cast<size_t>(next_moe - 1u) * n_experts;
      for (uint32_t a = 0; a < prev_moe_topk; ++a) {
        const int32_t src_e = prev_moe_top10[a];
        if (src_e < 0 || static_cast<uint32_t>(src_e) >= n_experts) continue;
        const auto& row = coact_table[base + static_cast<size_t>(src_e)];
        if (row.seen < 4u) continue;
        const float inv_s = 0.04f / static_cast<float>(row.seen);
        for (int j = 0; j < 4; ++j) {
          if (row.cnt[j] >= 2u && row.dst[j] < n_experts) {
            aux_boost[row.dst[j]] += static_cast<float>(row.cnt[j]) * inv_s;
          }
        }
      }
    }
    if (d == 0u && next_moe < kTokenEarlyLayers && cur_step_token_id >= 0 &&
        !token_early_table.empty()) {
      const auto& ent =
          token_early_table[static_cast<uint32_t>(cur_step_token_id) &
                            (kTokenTableSlots - 1u)];
      if (ent.token_id == cur_step_token_id && ent.seen[next_moe] >= 2u) {
        const float inv_s = 0.06f / static_cast<float>(ent.seen[next_moe]);
        for (int j = 0; j < 8; ++j) {
          if (ent.exp_cnt[next_moe][j] > 0u &&
              ent.exp_id[next_moe][j] < n_experts) {
            aux_boost[ent.exp_id[next_moe][j]] +=
                static_cast<float>(ent.exp_cnt[next_moe][j]) * inv_s;
          }
        }
      }
    }

    // Aggregate deduplicated cold candidates across t=0..k_use-1.
    float cand_score[512] = {};
    uint8_t cand_seen[512] = {};
    int32_t cand_eids[NC16_VERIFY_MAX_K * 10];
    uint32_t n_cands = 0;
    const float eff_margin =
        std::max(spec_prefetch_min_score,
                 static_cast<float>(d) * spec_depth_margin);
    const uint32_t k_chk = std::min<uint32_t>(topk + 2u, n_experts);

    float keys[512];
    int32_t order[512];
    for (uint32_t t = 0; t < k_use; ++t) {
      const float* rl = r_logits_loc + static_cast<size_t>(t) * n_experts;
      for (uint32_t e = 0; e < n_experts; ++e) {
        float x = rl[e];
        if (x > 60.0f) x = 60.0f;
        if (x < -60.0f) x = -60.0f;
        keys[e] = (1.0f / (1.0f + expf(-x))) + r_bias[e];
        order[e] = static_cast<int32_t>(e);
      }
      std::partial_sort(order, order + k_chk, order + n_experts,
                        [&keys](int32_t a, int32_t b_id) {
                          if (keys[a] != keys[b_id]) return keys[a] > keys[b_id];
                          return a < b_id;
                        });
      const float kth_key = (topk < n_experts) ? keys[order[topk]] : -1e9f;
      const float cutoff = kth_key + eff_margin;
      const float tok_w =
          vk_has_path_probs
              ? std::max(0.15f, vk_path_probs[t])
              : (1.0f / (1.0f + 0.12f * static_cast<float>(t)));
      for (uint32_t sk = 0; sk < topk; ++sk) {
        const int32_t eid = order[sk];
        const float boost = (t == 0u) ? aux_boost[eid] : 0.0f;
        const float fused_key = keys[eid] + boost;
        if (fused_key < cutoff) continue;
        const int32_t iid =
            expert_map[static_cast<size_t>(next_moe) * n_experts +
                       static_cast<size_t>(eid)];
        if (iid < 0 || cache->IsResident(iid)) {
          continue;
        }
        // If already staged as unsubmitted CrystalBall draft_tier, allow
        // router lookahead to upgrade its priority + boost its score below.
        if (prefetch_item_mask[static_cast<size_t>(iid)] != 0u) {
          bool is_staged_draft = false;
          for (const auto& pf : active_prefetches) {
            if (!pf.abandoned && !pf.submitted && pf.draft_tier &&
                pf.item_id == iid) {
              is_staged_draft = true;
              break;
            }
          }
          if (!is_staged_draft) continue;
        }
        const float margin_s = std::max(0.01f, fused_key - kth_key);
        if (!cand_seen[eid]) {
          cand_seen[eid] = 1u;
          cand_eids[n_cands++] = eid;
        }
        cand_score[eid] += tok_w * (1.0f + margin_s);
      }
    }

    if (n_cands > 1u) {
      std::sort(cand_eids, cand_eids + n_cands,
                [&cand_score](int32_t a, int32_t b) {
                  return cand_score[a] > cand_score[b];
                });
    }
    uint32_t queued = already_L;
    for (uint32_t ci = 0; ci < n_cands && queued < depth_cap; ++ci) {
      const int32_t eid = cand_eids[ci];
      const int32_t iid =
          expert_map[static_cast<size_t>(next_moe) * n_experts +
                     static_cast<size_t>(eid)];
      if (iid < 0 || cache->IsResident(iid)) {
        continue;
      }
      if (prefetch_item_mask[static_cast<size_t>(iid)] != 0u) {
        const uint8_t target_pri =
            static_cast<uint8_t>(std::min<uint32_t>(3u, 1u + d));
        for (auto& pf : active_prefetches) {
          if (!pf.abandoned && !pf.submitted && pf.draft_tier &&
              pf.item_id == iid) {
            if (target_pri < pf.priority) pf.priority = target_pri;
            pf.score += cand_score[eid];
            queued++;
            break;
          }
        }
        continue;
      }
      PrefetchEntry pe;
      pe.item_id = iid;
      pe.slab_slot = -1;
      pe.moe_layer = static_cast<int32_t>(next_moe);
      pe.tag = 0;
      pe.slab_bytes = expert_toc[static_cast<size_t>(iid)].slab_bytes;
      pe.cls = ItemClass(iid);
      pe.priority = static_cast<uint8_t>(std::min<uint32_t>(3u, 1u + d));
      pe.score = cand_score[eid];
      pe.submitted = false;
      pe.ready = false;
      pe.abandoned = false;
      active_prefetches.push_back(pe);
      SetPrefetchMask(iid, 1u);
      queued++;
    }
  }
  if (!stage_only) {
    PumpStagedPrefetches(out_reqs, pending_demand_reads, hw_qd_override,
                         max_ready_override, min_res_override,
                         allow_draft_tier);
  }
}

void DecodeContext::IssueSpecPrefetches(uint32_t start_moe_layer, uint32_t lookahead,
                         std::vector<nc16::SlabReadRequest>& out_reqs,
                         uint32_t per_layer_cap,
                         double min_rls_score) {
  if (!enable_spec_prefetch || !slab_direct_io_safe ||
      consec_zero_miss_layers >= 28u ||
      spec_prefetch_max_per_layer == 0 || start_moe_layer >= n_moe_layers) {
    return;
  }
  const uint32_t max_active = std::min<uint32_t>(spec_max_active, 24u);
  uint32_t non_draft_active = 0u;
  for (const auto& pf : active_prefetches) {
    if (!pf.abandoned && (!pf.draft_tier || pf.submitted)) non_draft_active++;
  }
  if (non_draft_active >= max_active) return;

  const uint32_t cap_l = std::min(per_layer_cap, spec_prefetch_max_per_layer);
  const uint32_t end_layer =
      std::min<uint32_t>(n_moe_layers, start_moe_layer + lookahead);
  for (uint32_t L = start_moe_layer;
       L < end_layer && non_draft_active < max_active; ++L) {
    uint32_t already_L = 0;
    for (const auto& pf : active_prefetches) {
      if (!pf.abandoned && (!pf.draft_tier || pf.submitted) &&
          pf.moe_layer == static_cast<int32_t>(L)) {
        already_L++;
      }
    }
    if (already_L >= cap_l) continue;
    const uint32_t want = std::min<uint32_t>(
        cap_l - already_L, max_active - non_draft_active);
    int32_t cands[16];
    float cscores[16];
    const uint32_t nc = cache->TopColdPrefetchCandidates(
        L, want, min_rls_score, prefetch_item_mask.data(), cands, cscores);
    for (uint32_t ci = 0; ci < nc; ++ci) {
      const int32_t iid = cands[ci];
      const uint8_t cls = ItemClass(iid);
      const uint32_t min_res = (use_multiclass_slabs && cls == 2u) ? 2u : 10u;
      if (FreeSlotCount(cls) <= min_res) continue;
      const int32_t ss = AllocFreeSlot(
          cls, expert_toc[static_cast<size_t>(iid)].slab_bytes);
      if (ss < 0) continue;
      const auto& ed = expert_toc[static_cast<size_t>(iid)];
      const uint64_t tag = next_io_tag++;
      PrefetchEntry pe;
      pe.item_id = iid;
      pe.slab_slot = ss;
      pe.moe_layer = static_cast<int32_t>(L);
      pe.tag = tag;
      pe.slab_bytes = ed.slab_bytes;
      pe.cls = cls;
      pe.ready = false;
      pe.abandoned = false;
      active_prefetches.push_back(pe);
      SetPrefetchMask(iid, 1u);
      non_draft_active++;

      nc16::SlabReadRequest req;
      req.file_offset = ed.file_offset;
      req.length = ed.slab_bytes;
      req.dst = static_cast<void*>(slab_pool_host + SlotBaseOff(ss));
      req.user_tag = tag;
      req.is_prefetch = true;
      out_reqs.push_back(req);
      perf.spec_prefetch_issued++;
    }
  }
}

bool DecodeContext::UseK1FastPath() const {
  if (!enable_k1_megakernels || !k1_aux_ready ||
      kernels.k1_ksplit_combine == nullptr ||
      kernels.k1_hc_read_norm == nullptr ||
      kernels.k1_gdp_step_fast == nullptr ||
      kernels.k1_dsa_decode_coop == nullptr ||
      ws.k1_ks_partial.len == 0 || ws.k1_gdp_multi_y.len == 0) {
    return false;
  }
  if (archive_version == NC16_VERSION_V5) {
    return kernels.k1_bf16_multi != nullptr &&
           kernels.k1_bf16_ksplit != nullptr;
  }
  if (Nc16IsV6Family(archive_version)) {
    const bool dense_ok =
        v7_wide_active()
            ? (kernels.v7_shk2_multi_b128 != nullptr &&
               kernels.v7_shk2_ksplit_b128 != nullptr &&
               kernels.v7_huf_pair_w1_b128 != nullptr &&
               kernels.v7_huf_pair_w2_zskip_b128 != nullptr)
            : (kernels.v6_shk2_multi != nullptr &&
               kernels.v6_shk2_ksplit != nullptr &&
               kernels.k1_huf_pair_w1_batch != nullptr &&
               kernels.k1_huf_pair_w2_zskip_batch != nullptr);
    return dense_ok &&
           kernels.k1_e8m0_batch != nullptr &&
           kernels.k1_w2_combine_rmsnorm != nullptr &&
           kernels.nc16_dwz48_w2_zskip != nullptr;
  }
  return false;
}

bool DecodeContext::UseK1MoeBatched(const SlotDispatchInfo* subset,
                            uint32_t count) const {
  if (!enable_k1_megakernels || !kernels.k1_e8m0_batch ||
      !kernels.k1_w2_combine_rmsnorm || ws.k1_e8_desc.len == 0 ||
      slab_pool_bytes == 0) {
    return false;
  }
  if (Nc16IsV6Family(archive_version)) {
    const bool have_w12 =
        v7_wide_active()
            ? (kernels.v7_huf_pair_w1_b128 != nullptr &&
               kernels.v7_huf_pair_w2_zskip_b128 != nullptr)
            : (kernels.k1_huf_pair_w1_batch != nullptr &&
               kernels.k1_huf_pair_w2_zskip_batch != nullptr);
    if (!have_w12 || !slab_pool_host) {
      return false;
    }
    constexpr uint16_t kV6Req =
        NC16_SLAB_FLAG_V6_HUF_PAIR_W1 | NC16_SLAB_FLAG_V6_HUF_PAIR_W2Z |
        NC16_SLAB_FLAG_V6_SCALES_TANS | NC16_SLAB_FLAG_V6_SPLIT_W1W2 |
        NC16_SLAB_FLAG_V6_W2_PAGED4K;
    for (uint32_t i = 0; i < count; ++i) {
      const auto& si = subset[i];
      const auto& h = si.hdr;
      if ((h.flags & kV6Req) != kV6Req || h.n_alive == 0 ||
          h.n_alive > 4096u || h.w1_scales_len < 64u ||
          h.w1_stream_len < MinW1StreamBytes(h)) {
        return false;
      }
      const uint64_t s_base = SlotBaseOff(si.slab_slot);
      const uint64_t w1_ext = SlabW1ExtentBytes(h);
      const uint64_t w2_base = s_base + w1_ext;
      if (w2_base + kV6MoeW2V6HeaderBytes > slab_pool_bytes) return false;
      nc16_v6_w2_hdr_t w2h = {};
      std::memcpy(&w2h, slab_pool_host + w2_base, kV6MoeW2V6HeaderBytes);
      if (w2h.magic != NC16_V6_W2_MAGIC || w2h.scales_codec != 1u ||
          w2h.scales_len < 64u || w2h.col_dir_len != 4352u ||
          w2h.stream_u16 < 4u || w2h.n_alive != h.n_alive) {
        return false;
      }
      if ((s_base & 63ULL) || (h.w1_scales_off & 63ULL) ||
          (h.w1_orig_col_off & 63ULL) || (h.w1_grp_base_off & 63ULL) ||
          (h.w1_stream_off & 63ULL) || ((w2_base + w2h.scales_off) & 63ULL) ||
          ((w2_base + w2h.col_dir_off) & 63ULL) ||
          ((w2_base + w2h.stream_off) & 63ULL)) {
        return false;
      }
    }
    return true;
  }
  if (archive_version != NC16_VERSION_V5 || !kernels.k1_mxfp4_w1_batch ||
      !kernels.k1_mxfp4_w2_zskip_batch) {
    return false;
  }
  for (uint32_t i = 0; i < count; ++i) {
    const uint16_t fl = subset[i].hdr.flags;
    if ((fl & NC16_SLAB_FLAG_W1_V5_QUAD8) == 0 ||
        (fl & NC16_SLAB_FLAG_W2_V5_ZSKIP_1L) == 0) {
      return false;
    }
  }
  return true;
}

uint64_t ComputeVkWsLayout(uint32_t max_k, uint32_t vocab_size,
                           VkWsLayout* out, uint32_t archive_version) {
  VkWsLayout l = {};
  if (max_k == 0) {
    if (out) *out = l;
    return 0;
  }
  const uint64_t K = max_k;
  const uint64_t max_u = K * 10ULL;
  uint64_t cur = 0;
  auto alloc_sl = [&](uint64_t bytes) -> nc16_buf_slice_t {
    nc16_buf_slice_t s{cur, bytes};
    cur = nc16_align_up(cur + bytes, 256ULL);
    return s;
  };
  l.streams = alloc_sl(K * 3ULL * 3072ULL * 4ULL);
  l.x_norm = alloc_sl(K * 3072ULL * 4ULL);
  l.routed_in = alloc_sl(K * 3072ULL * 4ULL);
  l.router_logits = alloc_sl(K * 512ULL * 4ULL);
  l.h_lat = alloc_sl(K * 768ULL * 4ULL);
  l.h_act = alloc_sl(K * 10ULL * 4096ULL * 4ULL);
  l.top_w = alloc_sl(K * 10ULL * 4ULL);
  l.slot_out = alloc_sl(K * 10ULL * 32ULL * 768ULL * 4ULL);
  l.routed_sum = alloc_sl(K * 768ULL * 4ULL);
  l.routed_norm = alloc_sl(K * 768ULL * 4ULL);
  l.routed_out = alloc_sl(K * 3072ULL * 4ULL);
  l.shared_in = alloc_sl(K * 3072ULL * 4ULL);
  l.shared_z = alloc_sl(K * 4096ULL * 4ULL);
  l.shared_a = alloc_sl(K * 4096ULL * 4ULL);
  l.shared_out = alloc_sl(K * 3072ULL * 4ULL);
  l.mlp_z = alloc_sl(K * 12288ULL * 4ULL);
  l.mlp_a = alloc_sl(K * 12288ULL * 4ULL);
  l.zskip_partial = alloc_sl(K * 80ULL * 3072ULL * 4ULL);
  l.ks_partial2 = alloc_sl(K * 20ULL * 3072ULL * 4ULL);
  l.upd = alloc_sl(K * 3072ULL * 4ULL);
  for (uint32_t g = 0; g < 32u; ++g) {
    const uint64_t g_start = cur;
    l.gdp_gate[g] = alloc_sl(K * 1536ULL * 4ULL);
    l.gdp_v[g] = alloc_sl(K * 4608ULL * 4ULL);
    l.gdp_k[g] = alloc_sl(K * 9216ULL * 4ULL);
    l.gdp_q[g] = alloc_sl(K * 3072ULL * 4ULL);
    l.gdp_beta[g] = alloc_sl(K * 72ULL * 4ULL);
    l.gdp_decay[g] = alloc_sl(K * 24ULL * 4ULL);
    const uint64_t g_packed = K * 18624ULL * 4ULL;
    if (cur - g_start < g_packed) {
      cur = nc16_align_up(g_start + g_packed, 256ULL);
    }
    l.gdp_in_all[g] = {g_start, g_packed};
  }
  l.gdp_y = alloc_sl(K * 1536ULL * 4ULL);
  {
    const uint64_t d_start = cur;
    l.dsa_q = alloc_sl(K * 4096ULL * 4ULL);
    l.dsa_k = alloc_sl(K * 256ULL * 4ULL);
    l.dsa_v = alloc_sl(K * 256ULL * 4ULL);
    const uint64_t d_packed = K * 4608ULL * 4ULL;
    if (cur - d_start < d_packed) {
      cur = nc16_align_up(d_start + d_packed, 256ULL);
    }
    l.dsa_in_all = {d_start, d_packed};
  }
  l.dsa_o = alloc_sl(K * 4096ULL * 4ULL);
  l.u_count_one = alloc_sl(64ULL);
  l.u_tok_cnt = alloc_sl(max_u * 64ULL);
  l.u_tok_ids = alloc_sl(max_u * 64ULL);
  l.u_slot_ids = alloc_sl(max_u * 64ULL);
  l.u_weights = alloc_sl(max_u * 64ULL);
  l.u_desc = alloc_sl(max_u * 64ULL);
  l.u_w2_desc = alloc_sl(max_u * 64ULL);
  l.u_cnt = alloc_sl(max_u * 32ULL * 4ULL);
  // v7 verify-K kernels use the persistent/wide b128 path and never touch the
  // legacy v3 u_col (2.50 MiB) or v5_alive_idx (1.25 MiB) scratch. Omit both
  // on v7 archives (3.75 MiB reclaimed per context / verify-K workspace).
  if (archive_version != 7u) {
    l.u_col = alloc_sl(max_u * 32ULL * 128ULL * 4ULL);
    l.v5_alive_idx = alloc_sl(max_u * 4096ULL * 2ULL);
  }
  l.v6_vk_e8_desc = alloc_sl(2ULL * K * 1024ULL);
  l.v6_vk_w1_desc = alloc_sl(2ULL * K * 512ULL);
  l.v6_vk_w2_desc = alloc_sl(2ULL * K * 512ULL);
  // Contiguous 160-slot v6 MoE scales (must stay adjacent so w2_rel_base is exact)
  l.v6_w1_scales = alloc_sl(160ULL * kV6MoeW1ScalesBytes);
  l.v6_w2_scales = alloc_sl(160ULL * kV6MoeW2ScalesBytes);
  l.vk_abort = alloc_sl(64ULL);
  l.vk_route_log = alloc_sl(28ULL * K * 16ULL * 4ULL);
  l.vk_h_lat_log = alloc_sl(28ULL * K * 768ULL * 4ULL);
  l.vk_u_cnt = alloc_sl(28ULL * 4ULL);
  l.spec_routed_in = alloc_sl(static_cast<uint64_t>(DecodeContext::kSpecMaxDepth) * K * 3072ULL * 4ULL);
  l.spec_routed_in_xt = alloc_sl(static_cast<uint64_t>(DecodeContext::kSpecMaxDepth) * std::max<uint64_t>(K, 16ULL) * 3072ULL * 4ULL);
  l.spec_ks_partial = alloc_sl(static_cast<uint64_t>(DecodeContext::kSpecMaxDepth) * K * 16ULL * 512ULL * 4ULL);
  l.spec_router_logits = alloc_sl(static_cast<uint64_t>(DecodeContext::kSpecMaxDepth) * K * 512ULL * 4ULL);
  l.lmh_ub = alloc_sl(K * static_cast<uint64_t>(vocab_size) * 4ULL);
  l.lmh_shard_ids = alloc_sl(K * 256ULL * 4ULL);
  l.lmh_shard_q = alloc_sl(K * 256ULL * 4ULL);
  l.lmh_shard_logits = alloc_sl(K * 64ULL * 4ULL);
  l.lmh_tau = alloc_sl(K * 4ULL);
  l.lmh_surv_cnt = alloc_sl(K * 4ULL);
  l.lmh_overflow = alloc_sl(K * 4ULL);
  l.lmh_surv_ids = alloc_sl(K * 8192ULL * 4ULL);
  l.lmh_surv_logits = alloc_sl(K * 8192ULL * 4ULL);
  l.lmh_fb_ids = alloc_sl(K * 256ULL * 4ULL);
  l.lmh_fb_logits = alloc_sl(K * 256ULL * 4ULL);
  l.lmh_out_id = alloc_sl(K * 4ULL);
  l.lmh_out_logit = alloc_sl(K * 4ULL);
  l.lmh_dummy_uc = alloc_sl(64ULL);
  l.lmh_dummy_ov = alloc_sl(64ULL);
  l.total_bytes = nc16_align_up(cur, NC16_PAGE_ALIGN);
  if (out) *out = l;
  return l.total_bytes;
}

uint32_t ExtractAliveColsFromBitmap(const uint64_t bitmap[64],
                                           uint16_t* out_cols,
                                           uint32_t max_cols) {
  uint32_t cnt = 0;
  for (uint32_t w = 0; w < 64u && cnt < max_cols; ++w) {
    uint64_t bits = bitmap[w];
    while (bits != 0ULL && cnt < max_cols) {
      const uint32_t b = static_cast<uint32_t>(__builtin_ctzll(bits));
      out_cols[cnt++] = static_cast<uint16_t>((w << 6) | b);
      bits &= (bits - 1ULL);
    }
  }
  return cnt;
}

bool ReadFullFd(int fd, void* dst, uint64_t len, uint64_t off) {
  uint8_t* p = static_cast<uint8_t*>(dst);
  uint64_t done = 0;
  while (done < len) {
    ssize_t n = pread(fd, p + done, static_cast<size_t>(len - done),
                      static_cast<off_t>(off + done));
    if (n <= 0) {
      if (n < 0 && errno == EINTR) continue;
      return false;
    }
    done += static_cast<uint64_t>(n);
  }
  return true;
}

bool WriteFullFd(int fd, const void* src, uint64_t len, uint64_t off) {
  const uint8_t* p = static_cast<const uint8_t*>(src);
  uint64_t done = 0;
  while (done < len) {
    ssize_t n = pwrite(fd, p + done, static_cast<size_t>(len - done),
                       static_cast<off_t>(off + done));
    if (n <= 0) {
      if (n < 0 && errno == EINTR) continue;
      return false;
    }
    done += static_cast<uint64_t>(n);
  }
  return true;
}

}  // namespace nc16_decode_internal
#pragma GCC visibility pop

using namespace nc16_decode_internal;

extern "C" {

const char* nc16_decode_last_error(void) { return g_decode_error.c_str(); }

uint64_t nc16_decode_verify_k_ws_bytes(uint32_t max_k, uint32_t vocab_size) {
  if (max_k == 0 || max_k > NC16_VERIFY_MAX_K) return 0;
  return ComputeVkWsLayout(max_k, vocab_size, nullptr, 0);
}

uint64_t nc16_decode_verify_k_ws_bytes_for_version(uint32_t archive_version,
                                                   uint32_t max_k,
                                                   uint32_t vocab_size) {
  if (max_k == 0 || max_k > NC16_VERIFY_MAX_K) return 0;
  return ComputeVkWsLayout(max_k, vocab_size, nullptr, archive_version);
}

void* nc16_decode_ctx_create(const nc16_decode_init_t* init) {
  g_decode_error.clear();
  if (!init || !init->hal || !init->uring || !init->cache || !init->rls ||
      !init->blocks || init->n_blocks == 0) {
    SetDecodeError("nc16_decode_ctx_create: invalid null arguments");
    return nullptr;
  }

  // Strict <= 16.00 GiB (0 swap) truthful RAM accounting: every major
  // resident region is named and checked before any allocation happens.
  {
    nc16::RamBudget budget;
    const uint64_t dsa_hot_bytes =
        static_cast<uint64_t>(init->n_dsa_layers) * 2ULL *
        static_cast<uint64_t>(init->max_hot_kv_tokens) * 256ULL * sizeof(float);
    const uint64_t pred_bytes =
        static_cast<uint64_t>(init->n_moe_layers) *
        static_cast<uint64_t>(init->n_experts) * sizeof(float);
    const bool ok =
        budget.Add("dense_buf", init->dense_buf_bytes) &&
        budget.Add("slab_pool", init->slab_pool_bytes) &&
        budget.Add("vk_ws", init->vk_ws_bytes) &&
        budget.Add("gdp_state", init->gdp_state_bytes) &&
        budget.Add("dsa_hot_kv", dsa_hot_bytes) &&
        budget.Add("pred_all", pred_bytes) &&
        budget.Add("eviction_guidance", pred_bytes) &&
        budget.Add("cache_protect_mask", init->n_expert_items);
    if (!ok || !budget.WithinCap()) {
      SetDecodeError("nc16_decode_ctx_create: strict 16.00 GiB RAM budget exceeded");
      return nullptr;
    }
  }

  auto ctx = std::make_unique<DecodeContext>();
  ctx->hal = init->hal;
  ctx->uring = static_cast<nc16::UringWeightProvider*>(init->uring);
  ctx->cache = static_cast<nc16::UnifiedExpertCache*>(init->cache);
  ctx->rls = static_cast<nc16::OnlineGeometricRls*>(init->rls);
  ctx->kv_pager = static_cast<nc16::SsdKvPager*>(init->kv_pager);
  ctx->suffix_trie = static_cast<nc16::SuffixTrie*>(init->suffix_trie);

  ctx->dense_buf = init->dense_buf;
  ctx->dense_host = static_cast<uint8_t*>(init->dense_host_ptr);
  ctx->param_f32_buf = init->param_f32_buf;
  ctx->param_f32_host = static_cast<uint8_t*>(init->param_f32_host_ptr);
  ctx->slab_pool_buf = init->slab_pool_buf;
  ctx->slab_pool_host = static_cast<uint8_t*>(init->slab_pool_host_ptr);
  ctx->ws_buf = init->ws_buf;
  ctx->ws_host = static_cast<uint8_t*>(init->ws_host_ptr);
  ctx->gdp_state_buf = init->gdp_state_buf;
  ctx->gdp_state_host = static_cast<uint8_t*>(init->gdp_state_host_ptr);
  ctx->gdp_state_bytes = init->gdp_state_bytes;
  ctx->dsa_hot_kv_buf = init->dsa_hot_kv_buf;
  ctx->dsa_hot_kv_host = static_cast<float*>(init->dsa_hot_kv_host_ptr);
  ctx->ablit_buf = init->ablit_buf;
  ctx->vk_ws_buf = init->vk_ws_buf;
  ctx->vk_ws_host = static_cast<uint8_t*>(init->vk_ws_host_ptr);
  ctx->vk_ws_bytes = init->vk_ws_bytes;
  ctx->vk_max_k = std::min<uint32_t>(init->vk_max_k, NC16_VERIFY_MAX_K);
  ctx->archive_version = init->archive_version ? init->archive_version : 3u;
  if (ctx->vk_max_k > 0 && ctx->vk_ws_buf && ctx->vk_ws_host) {
    const uint64_t need =
        ComputeVkWsLayout(ctx->vk_max_k, init->vocab_size, &ctx->vk,
                          ctx->archive_version);
    if (ctx->vk_ws_bytes < need) {
      SetDecodeError("vk_ws_buf too small: need " + std::to_string(need));
      return nullptr;
    }
    *reinterpret_cast<int32_t*>(ctx->vk_ws_host + ctx->vk.u_count_one.off) = 1;
    std::memset(ctx->vk_ws_host + ctx->vk.h_act.off, 0, ctx->vk.h_act.len);
    if (ctx->gdp_state_bytes > 0) {
      void* snap_host = nullptr;
      if (ctx->hal && ctx->gdp_state_buf) {
        ctx->gdp_snap_buf =
            nc16_hal_alloc_buffer(ctx->hal, ctx->gdp_state_bytes, 4096ULL,
                                  &snap_host);
      }
      if (!ctx->gdp_snap_buf) {
        ctx->gdp_state_backup.resize(ctx->gdp_state_bytes);
      }
    }
    ctx->vk_rls_h_lat_cache.assign(
        static_cast<size_t>(init->n_moe_layers) * ctx->vk_max_k *
            init->expert_latent_dim,
        0.0f);
    ctx->vk_rls_top10_cache.assign(
        static_cast<size_t>(init->n_moe_layers) * ctx->vk_max_k * init->topk,
        0);
    ctx->vk_rls_layer_valid.assign(init->n_moe_layers, 0u);
    ctx->vk_pending_dsa_kv.reserve(128);
  }

  ctx->slab_slot_bytes = init->slab_slot_bytes;
  ctx->slab_num_slots = init->slab_num_slots;
  ctx->slab_direct_io_safe = (init->slab_direct_io_safe != 0);
  ctx->dense_buf_bytes = init->dense_buf_bytes;
  ctx->slab_pool_bytes = init->slab_pool_bytes;
  ctx->enable_k1_megakernels = (init->enable_k1_megakernels != 0);
  ctx->enable_spec_prefetch = (init->enable_spec_prefetch != 0);
  ctx->spec_prefetch_max_per_layer =
      init->spec_prefetch_max_per_layer > 0 ? init->spec_prefetch_max_per_layer : 3u;
  ctx->spec_prefetch_min_score = init->spec_prefetch_min_score;

  // Setup uniform OR 3-class slab pool slot table
  if (init->slab_class_counts[0] > 0 && init->slab_class_counts[1] > 0 &&
      init->slab_class_slot_bytes[0] > 0 && init->slab_class_slot_bytes[1] > 0) {
    ctx->use_multiclass_slabs = true;
    uint32_t tot_slots = 0;
    for (int c = 0; c < 3; ++c) {
      ctx->slab_class_counts[c] = init->slab_class_counts[c];
      ctx->slab_class_cache_caps[c] = init->slab_class_cache_caps[c];
      ctx->slab_class_slot_bytes[c] = init->slab_class_slot_bytes[c];
      tot_slots += init->slab_class_counts[c];
    }
    ctx->slab_num_slots = tot_slots;
    ctx->slot_byte_off.resize(tot_slots);
    ctx->slot_class.resize(tot_slots);
    uint64_t cur_off = 0;
    uint32_t s_idx = 0;
    for (int c = 0; c < 3; ++c) {
      const uint32_t cnt = ctx->slab_class_counts[c];
      const uint64_t sb = ctx->slab_class_slot_bytes[c];
      ctx->class_free_slots[c].resize(cnt);
      for (uint32_t k = 0; k < cnt; ++k) {
        const uint32_t id = s_idx + k;
        ctx->slot_byte_off[id] = cur_off;
        ctx->slot_class[id] = static_cast<uint8_t>(c);
        cur_off += sb;
        ctx->class_free_slots[c][cnt - 1u - k] = static_cast<int32_t>(id);
      }
      s_idx += cnt;
    }
    if (ctx->slab_pool_bytes == 0) ctx->slab_pool_bytes = cur_off;
  } else {
    ctx->use_multiclass_slabs = false;
    ctx->slot_byte_off.resize(init->slab_num_slots);
    ctx->slot_class.assign(init->slab_num_slots, 0u);
    ctx->free_slots.resize(init->slab_num_slots);
    for (uint32_t i = 0; i < init->slab_num_slots; ++i) {
      ctx->slot_byte_off[i] =
          static_cast<uint64_t>(i) * init->slab_slot_bytes;
      ctx->free_slots[i] = static_cast<int32_t>(init->slab_num_slots - 1 - i);
    }
    if (ctx->slab_pool_bytes == 0) {
      ctx->slab_pool_bytes =
          static_cast<uint64_t>(init->slab_num_slots) * init->slab_slot_bytes;
    }
  }
  ctx->item_to_slot.assign(init->n_expert_items, -1);
  ctx->slot_hdrs.resize(ctx->slab_num_slots);
  // #1035 packed slab arena: when requested, replace the fixed worst-case
  // slot layout with a variable-size page-granular span allocator over the
  // same slab_pool_bytes. Slot *indices* stay dense (kernel desc arrays are
  // indexed by slot id); only the byte offsets become dynamic.
  if (init->slab_packed_arena != 0 && ctx->slab_pool_bytes > 0) {
    const uint32_t gran = init->slab_arena_granularity != 0
                              ? init->slab_arena_granularity
                              : NC16_PAGE_ALIGN;
    ctx->slab_arena_ =
        std::make_unique<nc16::PackedSlabArena>(ctx->slab_pool_bytes, gran);
    uint64_t min_sb = UINT64_MAX;
    for (uint32_t i = 0; i < init->n_expert_items; ++i) {
      const uint64_t sb = init->expert_toc[i].slab_bytes;
      if (sb > 0 && sb < min_sb) min_sb = sb;
    }
    if (min_sb != UINT64_MAX) {
      ctx->slab_arena_->SetMinSplitBytes(min_sb);
    }
    ctx->slot_alloc_bytes_.assign(ctx->slab_num_slots, 0ULL);
    // Offsets are assigned dynamically at AllocFreeSlot time; zero the table
    // so a slot that was never allocated can never alias a live span.
    std::fill(ctx->slot_byte_off.begin(), ctx->slot_byte_off.end(), 0ULL);
  }
  ctx->prefetch_item_mask.assign(init->n_expert_items, 0u);
  ctx->cache_protect_mask.assign(init->n_expert_items, 0u);
  if (ctx->cache && init->n_expert_items > 0) {
    ctx->cache->SetEvictionProtectMaskPtr(ctx->cache_protect_mask.data());
  }
  if (init->n_moe_layers > 0 && init->n_experts > 0) {
    ctx->eviction_guidance_buf.assign(
        static_cast<size_t>(init->n_moe_layers) * init->n_experts, 0.0f);
  }
  if (ctx->cache) {
    if (const char* ev = std::getenv("NC16_EVICTION_GUIDANCE_WEIGHT")) {
      ctx->cache->SetEvictionGuidanceWeight(std::atof(ev));
    }
    if (const char* ev = std::getenv("NC16_EVICTION_GUIDANCE")) {
      if (std::atoi(ev) == 0) {
        ctx->cache->SetEvictionGuidanceWeight(0.0);
      }
    }
  }
  ctx->active_prefetches.reserve(64);
  ctx->token_early_table.resize(DecodeContext::kTokenTableSlots);
  if (init->n_moe_layers > 1u && init->n_experts > 0u) {
    ctx->coact_table.resize(
        static_cast<size_t>(init->n_moe_layers - 1u) * init->n_experts);
  }
  if (const char* ev = std::getenv("NC16_SPEC_DEPTH")) {
    const int d = std::atoi(ev);
    ctx->spec_lookahead_depth =
        static_cast<uint32_t>(std::clamp(d, 0, static_cast<int>(DecodeContext::kSpecMaxDepth)));
  }
  if (const char* ev = std::getenv("NC16_SPEC_MAX_ACTIVE")) {
    const int m = std::atoi(ev);
    ctx->spec_max_active = static_cast<uint32_t>(std::clamp(m, 4, 48));
  }
  if (const char* ev = std::getenv("NC16_SPEC_HW_QD")) {
    const int q = std::atoi(ev);
    ctx->spec_hw_qd = static_cast<uint32_t>(std::clamp(q, 1, 16));
  }
  if (const char* ev = std::getenv("NC16_SPEC_MAX_READY")) {
    const int r = std::atoi(ev);
    ctx->spec_max_ready = static_cast<uint32_t>(std::clamp(r, 4, 32));
  }
  if (const char* ev = std::getenv("NC16_SPEC_DEPTH_MARGIN")) {
    ctx->spec_depth_margin = std::max(0.0f, static_cast<float>(std::atof(ev)));
  }
  if (const char* ev = std::getenv("NC16_SPEC_BOUNDARY")) {
    ctx->spec_enable_boundary_prefetch = (std::atoi(ev) != 0);
  }
  if (const char* ev = std::getenv("NC16_SPEC_PROLOGUE")) {
    ctx->spec_enable_prologue_prefetch = (std::atoi(ev) != 0);
  }
  if (const char* ev = std::getenv("NC16_SPEC_DEFER_ON_MISS")) {
    ctx->spec_defer_on_miss = (std::atoi(ev) != 0);
  }
  if (const char* ev = std::getenv("NC16_SPEC_BACKFILL_QD")) {
    ctx->spec_backfill_qd = (std::atoi(ev) != 0);
  }
  // Ready-first MoE out-of-order execution: default ON (0.0 ULP bit-exact;
  // set NC16_READY_FIRST_MOE=0 to opt out).
  ctx->ready_first_moe = true;
  if (const char* ev = std::getenv("NC16_READY_FIRST_MOE")) {
    ctx->ready_first_moe = (std::atoi(ev) != 0);
  }
  ctx->rf_gpu_dispatch = true;
  if (const char* ev = std::getenv("NC16_RF_GPU_DISPATCH")) {
    ctx->rf_gpu_dispatch = (std::atoi(ev) != 0);
  }
  ctx->k1_wave_fuse = true;
  if (const char* ev = std::getenv("NC16_K1_WAVE_FUSE")) {
    ctx->k1_wave_fuse = (std::atoi(ev) != 0);
  }
  ctx->k1_prelaunch_mixer = true;
  if (const char* ev = std::getenv("NC16_K1_PRELAUNCH_MIXER")) {
    ctx->k1_prelaunch_mixer = (std::atoi(ev) != 0);
  }
  ctx->hide_spec_cpu = true;
  if (const char* ev = std::getenv("NC16_HIDE_SPEC_CPU")) {
    ctx->hide_spec_cpu = (std::atoi(ev) != 0);
  }
  ctx->early_demand_submit = true;
  if (const char* ev = std::getenv("NC16_EARLY_DEMAND")) {
    ctx->early_demand_submit = (std::atoi(ev) != 0);
  }
  ctx->runway_qd_cap = true;
  if (const char* ev = std::getenv("NC16_RUNWAY_QD")) {
    ctx->runway_qd_cap = (std::atoi(ev) != 0);
  }
  if (const char* ev = std::getenv("NC16_SPEC_MIN_SCORE")) {
    ctx->spec_prefetch_min_score = static_cast<float>(std::atof(ev));
  }
  if (const char* ev = std::getenv("NC16_SPEC_MAX_PER_LAYER")) {
    ctx->spec_prefetch_max_per_layer =
        static_cast<uint32_t>(std::clamp(std::atoi(ev), 0, 10));
  }
  if (const char* ev = std::getenv("NC16_DISABLE_CHAINED_1CB")) {
    ctx->disable_chained_1cb = (std::atoi(ev) != 0);
  }
  // 0-FLOP tap capture: init flag AND env gate (either enables; both must
  // agree with kernels.tap_copy availability, checked at first use).
  ctx->tap_capture_enabled =
      (init->tap_capture_enabled != 0) ||
      (std::getenv("NC16_TAP_CAPTURE") &&
       std::atoi(std::getenv("NC16_TAP_CAPTURE")) != 0);

  // H1c zero-admit rejected tails (default ON; NC16_H1C=0 disables) +
  // prefill-histogram warm seeding (default OFF; NC16_WARM_SEED=1 enables:
  // live A/B measured no miss reduction, only extra request-start reads).
  ctx->h1c_enabled =
      !(std::getenv("NC16_H1C") && std::atoi(std::getenv("NC16_H1C")) == 0);
  ctx->warm_seed_hist_enabled =
      (std::getenv("NC16_WARM_SEED") &&
       std::atoi(std::getenv("NC16_WARM_SEED")) != 0);
  if (ctx->warm_seed_hist_enabled && init->n_moe_layers > 0u &&
      init->n_experts > 0u) {
    ctx->warm_seed_counts.assign(
        static_cast<size_t>(init->n_moe_layers) * init->n_experts, 0u);
  } else {
    ctx->warm_seed_hist_enabled = false;
  }

  ctx->embed_offset = init->embed_offset;
  ctx->embed_rows = init->embed_rows;
  ctx->embed_cols = init->embed_cols;
  ctx->embed_row_stride = init->embed_row_stride;

  ctx->dim = init->dim;
  ctx->vocab_size = init->vocab_size;
  ctx->n_moe_layers = init->n_moe_layers;
  ctx->n_experts = init->n_experts;
  ctx->topk = init->topk;
  ctx->expert_latent_dim = init->expert_latent_dim;
  ctx->shared_hidden_dim = init->shared_hidden_dim;
  ctx->dense_ffn_dim = init->dense_ffn_dim;
  ctx->n_dsa_layers = init->n_dsa_layers;
  ctx->dsa_topk = init->dsa_topk;
  ctx->max_hot_kv_tokens = init->max_hot_kv_tokens;
  ctx->cs_max_surv = init->cs_max_surv > 0 ? init->cs_max_surv : 16384u;
  ctx->cs_n_shards = init->cs_n_shards > 0 ? init->cs_n_shards : 256u;
  ctx->rms_eps = init->rms_eps;
  ctx->clamp_relu2 = init->clamp_relu2;
  ctx->route_scale = init->route_scale;

  ctx->kvalues_mxfp4 = init->kvalues_mxfp4;
  ctx->slot_id_zero = init->slot_id_zero;
  ctx->ablit_alpha = init->ablit_alpha;
  ctx->ablit_tau = init->ablit_tau;
  ctx->ablit_norm_preserve = init->ablit_norm_preserve;

  std::memcpy(ctx->lut_offs, init->lut_offs, sizeof(ctx->lut_offs));
  std::memcpy(ctx->lut_valid, init->lut_valid, sizeof(ctx->lut_valid));
  std::memcpy(ctx->gdp_offs, init->gdp_offs, sizeof(ctx->gdp_offs));
  ctx->kernels = init->kernels;
  ctx->ws = init->ws;

  ctx->blocks.assign(init->blocks, init->blocks + init->n_blocks);
  ctx->expert_toc.assign(init->expert_toc,
                         init->expert_toc + init->n_expert_items);
  ctx->expert_map.assign(
      static_cast<size_t>(init->n_moe_layers) * init->n_experts, -1);
  ctx->item_class.assign(init->n_expert_items, 0u);
  for (uint32_t i = 0; i < init->n_expert_items; ++i) {
    const auto& ed = init->expert_toc[i];
    if (ed.moe_idx < init->n_moe_layers && ed.expert_idx < init->n_experts) {
      ctx->expert_map[static_cast<size_t>(ed.moe_idx) * init->n_experts +
                      ed.expert_idx] = static_cast<int32_t>(i);
    }
    if (ctx->use_multiclass_slabs) {
      uint8_t cls = 2u;
      if (ed.slab_bytes <= ctx->slab_class_slot_bytes[0]) {
        cls = 0u;
      } else if (ed.slab_bytes <= ctx->slab_class_slot_bytes[1]) {
        cls = 1u;
      }
      ctx->item_class[i] = cls;
    }
  }
  if (ctx->use_multiclass_slabs) {
    std::vector<uint32_t> caps = {ctx->slab_class_cache_caps[0],
                                  ctx->slab_class_cache_caps[1],
                                  ctx->slab_class_cache_caps[2]};
    ctx->cache->SetItemClasses(ctx->item_class, caps);
  }
  ctx->k1_blocks.resize(init->n_blocks);

  ctx->final_read_logit = init->final_read_logit;
  ctx->final_norm_w = init->final_norm_w;
  ctx->output_weight = init->output_weight;
  ctx->output_weight_crc32 = init->output_weight_crc32;

  ctx->embed_bf16_scratch.resize(init->embed_cols);
  ctx->cached_router_biases.assign(
      static_cast<size_t>(init->n_moe_layers) * init->n_experts, 0.0f);
  if (ctx->param_f32_host) {
    for (const auto& b : ctx->blocks) {
      if ((b.ltype == NC16_BLOCK_SHORTCUT_MOE_GDP ||
           b.ltype == NC16_BLOCK_SHORTCUT_MOE_ATTN) &&
          b.moe_idx >= 0 &&
          static_cast<uint32_t>(b.moe_idx) < init->n_moe_layers &&
          b.moe_router_biases.len >=
              static_cast<uint64_t>(init->n_experts) * sizeof(float)) {
        std::memcpy(ctx->cached_router_biases.data() +
                        static_cast<size_t>(b.moe_idx) * init->n_experts,
                    ctx->param_f32_host + b.moe_router_biases.off,
                    static_cast<size_t>(init->n_experts) * sizeof(float));
      }
    }
  }
  ctx->pred_all_buf.assign(
      static_cast<size_t>(init->n_moe_layers) * init->n_experts, 0.0f);
  ctx->evicted_scratch.reserve(32);
  ctx->uring_reqs_scratch.reserve(16);
  ctx->uring_comps_scratch.reserve(16);
  ctx->pending_dsa_kv.reserve(16);
  BuildE4M3Lut(ctx->e4m3_lut);
  if (const char* ps = std::getenv("NC16_PROFILE_STAGES")) {
    ctx->profile_stages = (ps[0] != '\0' && ps[0] != '0');
  }
  if (const char* pk = std::getenv("NC16_PROFILE_K1")) {
    if (pk[0] != '\0' && pk[0] != '0') {
      ctx->profile_k1 = true;
      ctx->profile_stages = true;
    }
  }
  if (const char* pw = std::getenv("NC16_PROFILE_WARMUP")) {
    int w = std::atoi(pw);
    if (w >= 0) ctx->profile_warmup_tokens = static_cast<uint32_t>(w);
  }
  if (const char* gt = std::getenv("NC16_GANTT_TRACE")) {
    ctx->gantt_trace = (gt[0] != '\0' && gt[0] != '0');
    if (ctx->gantt_trace) ctx->gantt_tokens.reserve(128);
  }
  if (ctx->uring) {
    ctx->cb_queue = std::make_unique<nc16::UringPriorityQueue>(
        ctx->uring, ctx->spec_hw_qd);
    ctx->cb_queue->SetDraftByteBudget(160ULL * 1024 * 1024);
  }
  if (ctx->InitV5Ksplit() != 0) {
    return nullptr;
  }

  return ctx.release();
}

void nc16_decode_ctx_destroy(void* ctx) {
  if (ctx) {
    static_cast<DecodeContext*>(ctx)->DrainAllPrefetches();
    static_cast<DecodeContext*>(ctx)->PrintStageProfile();
    static_cast<DecodeContext*>(ctx)->PrintGanttTrace();
  }
  delete static_cast<DecodeContext*>(ctx);
}

void nc16_decode_reset_state(void* ctx) {
  if (!ctx) return;
  auto* c = static_cast<DecodeContext*>(ctx);
  c->WaitAsyncRlsReplay();
  c->DrainAllPrefetches();
  c->H1cWindowAbort();
  c->horizon_tokens.clear();
  if (c->cb_queue) (void)c->cb_queue->TakeStaged();
  c->consec_zero_miss_layers = 0;
  c->pending_dsa_kv.clear();
  // Drop any uncommitted sequential-verify window state so the KV deferral
  // flag can never leak into normal decoding.
  if (c->vk_seq_active || c->vk_seq_defer_kv) {
    c->vk_seq_active = false;
    c->vk_seq_defer_kv = false;
    c->vk_seq_k = 0;
    c->vk_seq_has_gdp = false;
    c->vk_seq_gdp_snaps.clear();
    c->vk_seq_ring_snaps.clear();
    c->vk_pending_dsa_kv.clear();
  }
  if (c->dsa_hot_kv_host) {
    const uint64_t total_bytes =
        static_cast<uint64_t>(c->n_dsa_layers) * 2ULL * c->DsaLayerBytes();
    std::memset(c->dsa_hot_kv_host, 0, total_bytes);
  }
}

void nc16_decode_get_perf_stats(void* ctx,
                                nc16_decode_perf_stats_t* out_stats) {
  if (!ctx || !out_stats) return;
  *out_stats = static_cast<DecodeContext*>(ctx)->perf;
}

void nc16_decode_reset_perf_stats(void* ctx) {
  if (!ctx) return;
  static_cast<DecodeContext*>(ctx)->perf = {};
}

int nc16_decode_preload_experts(void* ctx, const int32_t* item_ids,
                                uint32_t n_ids, uint32_t* out_loaded) {
  if (!ctx || (!item_ids && n_ids > 0)) return -1;
  auto* c = static_cast<DecodeContext*>(ctx);
  if (c->h1c_window) {
    SetDecodeError("nc16_decode_preload_experts: inside a verify window");
    return -1;
  }
  uint32_t loaded = 0;
  for (uint32_t i = 0; i < n_ids; ++i) {
    const int32_t iid = item_ids[i];
    if (iid < 0 || static_cast<size_t>(iid) >= c->item_to_slot.size()) continue;
    // Already physically resident: ensure logical admission only (not counted
    // as a physical load; out_loaded counts actual slot reads only).
    if (c->item_to_slot[static_cast<size_t>(iid)] >= 0) {
      c->evicted_scratch.clear();
      (void)c->cache->Access(iid, &c->evicted_scratch);
      c->ReleaseEvictedItems(c->evicted_scratch);
      continue;
    }
    // Logical admission first (may evict residents to make byte room).
    c->evicted_scratch.clear();
    (void)c->cache->Access(iid, &c->evicted_scratch);
    c->ReleaseEvictedItems(c->evicted_scratch);
    if (c->item_to_slot[static_cast<size_t>(iid)] >= 0) {
      continue;
    }
    const auto& ed = c->expert_toc[static_cast<size_t>(iid)];
    const int32_t ss = c->AllocFreeSlot(c->ItemClass(iid), ed.slab_bytes);
    if (ss < 0) break;  // free list exhausted: keep what we loaded
    c->item_to_slot[static_cast<size_t>(iid)] = ss;
    // Synchronous sequential O_DIRECT read straight into the slot.
    nc16::SlabReadRequest req;
    req.file_offset = ed.file_offset;
    req.length = ed.slab_bytes;
    if (c->slab_direct_io_safe) {
      req.dst = static_cast<void*>(c->slab_pool_host + c->SlotBaseOff(ss));
    } else {
      if (c->fallback_bounce.NumSlots() < 1u ||
          c->fallback_bounce.SlotBytes() < ed.slab_bytes) {
        if (!c->fallback_bounce.Allocate(
                1u, std::max<uint64_t>(ed.slab_bytes, c->slab_slot_bytes))) {
          c->item_to_slot[static_cast<size_t>(iid)] = -1;
          SetDecodeError("nc16_decode_preload_experts: bounce pool OOM");
          return -1;
        }
      }
      req.dst = c->fallback_bounce.SlotPtr(0);
    }
    const uint64_t tag = c->next_io_tag++;
    req.user_tag = tag;
    req.is_prefetch = false;
    c->uring_reqs_scratch.clear();
    c->uring_reqs_scratch.push_back(req);
    c->uring_comps_scratch.clear();
    if (c->uring->SubmitAsync(c->uring_reqs_scratch, &c->uring_comps_scratch) != 0) {
      c->item_to_slot[static_cast<size_t>(iid)] = -1;
      c->ReturnFreeSlot(ss);
      SetDecodeError("nc16_decode_preload_experts: submit failed");
      return -1;
    }
    const uint64_t tags[1] = {tag};
    c->uring_comps_scratch.clear();
    if (c->uring->WaitForTags(tags, 1, &c->uring_comps_scratch) != 0) {
      c->item_to_slot[static_cast<size_t>(iid)] = -1;
      c->ReturnFreeSlot(ss);
      SetDecodeError("nc16_decode_preload_experts: wait failed");
      return -1;
    }
    for (const auto& comp : c->uring_comps_scratch) {
      if (comp.user_tag == tag && comp.res < 0) {
        c->item_to_slot[static_cast<size_t>(iid)] = -1;
        c->ReturnFreeSlot(ss);
        SetDecodeError("nc16_decode_preload_experts: read failed res=" +
                       std::to_string(comp.res));
        return -1;
      }
    }
    uint8_t* dst_slot = c->slab_pool_host + c->SlotBaseOff(ss);
    if (!c->slab_direct_io_safe) {
      std::memcpy(dst_slot, c->fallback_bounce.SlotPtr(0), ed.slab_bytes);
    }
    nc16_expert_slab_hdr_t sh;
    std::memcpy(&sh, dst_slot, sizeof(sh));
    if (sh.magic != NC16_SLAB_MAGIC) {
      c->item_to_slot[static_cast<size_t>(iid)] = -1;
      c->ReturnFreeSlot(ss);
      SetDecodeError("nc16_decode_preload_experts: corrupt slab magic");
      return -1;
    }
    c->slot_hdrs[static_cast<size_t>(ss)] = sh;
    c->SyncGpuSlotEntry(iid, ss, &sh);
    loaded++;
  }
  if (out_loaded) *out_loaded = loaded;
  return 0;
}

int nc16_decode_read_router_hist(void* ctx, uint32_t* out_counts,
                                 uint32_t max_counts, uint64_t* out_tokens,
                                 int reset) {
  if (!ctx || !out_counts) return -1;
  auto* c = static_cast<DecodeContext*>(ctx);
  if (!c->warm_seed_hist_enabled) return -1;
  const uint32_t n = static_cast<uint32_t>(c->warm_seed_counts.size());
  const uint32_t m = std::min(n, max_counts);
  if (m > 0) {
    std::memcpy(out_counts, c->warm_seed_counts.data(),
                static_cast<size_t>(m) * sizeof(uint32_t));
  }
  if (out_tokens) *out_tokens = c->warm_seed_tokens;
  if (reset) {
    std::fill(c->warm_seed_counts.begin(), c->warm_seed_counts.end(), 0u);
    c->warm_seed_tokens = 0;
  }
  return static_cast<int>(m);
}

}  // extern "C"
