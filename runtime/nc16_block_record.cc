// Copyright 2026 NemoChonk-16G Contributors
// nc16_block_record.cc: modular split of nc16_decode_step.cc (behavior-identical).
#include "nc16_decode_internal.h"

#pragma GCC visibility push(hidden)
namespace nc16_decode_internal {

void DecodeContext::ReleaseEvictedItems(const std::vector<int32_t>& evicted) {
  for (int32_t ev_id : evicted) {
    if (ev_id < 0 || static_cast<size_t>(ev_id) >= item_to_slot.size()) continue;
    const int32_t old_s = item_to_slot[static_cast<size_t>(ev_id)];
    if (old_s >= 0) {
      item_to_slot[static_cast<size_t>(ev_id)] = -1;
      SyncGpuSlotEntry(ev_id, -1, nullptr);
      ReturnFreeSlot(old_s);
    }
  }
}

void DecodeContext::H1cRecordAccess(int32_t iid) {
  H1cRecordAccessForTok(h1c_cur_tok, iid);
}

void DecodeContext::H1cRecordAccessForTok(uint32_t tok, int32_t iid) {
  if (!h1c_window) return;
  if (tok < h1c_tok_access.size()) {
    h1c_tok_access[tok].push_back(iid);
  }
}

void DecodeContext::H1cRecordNewSlot(int32_t iid, int32_t slot) {
  H1cRecordNewSlotForTok(h1c_cur_tok, iid, slot);
}

void DecodeContext::H1cRecordNewSlotForTok(uint32_t tok, int32_t iid,
                                           int32_t slot) {
  if (!h1c_window) return;
  if (tok < h1c_tok_newslots.size()) {
    h1c_tok_newslots[tok].emplace_back(iid, slot);
  }
}

void DecodeContext::H1cRecordBatchRls(uint32_t moe_idx, uint32_t k_cur,
                                      const float* h_lat_all,
                                      const int32_t top10[][16],
                                      uint32_t k_topk) {
  if (!h1c_window) return;
  const uint32_t lim = std::min<uint32_t>(
      k_cur, static_cast<uint32_t>(h1c_rls_log.size()));
  for (uint32_t t = 0; t < lim; ++t) {
    H1cRlsEntry e{};
    e.moe_idx = moe_idx;
    std::memcpy(e.h_lat, h_lat_all + static_cast<size_t>(t) * 768u,
                sizeof(e.h_lat));
    std::memcpy(e.top10, top10[t],
                sizeof(int32_t) * std::min<uint32_t>(k_topk, 16u));
    h1c_rls_log[t].push_back(e);
  }
}

bool DecodeContext::H1cEvictOldestWindowLoad(const int32_t* pinned, uint32_t n_pinned) {
  const uint32_t n_tok = static_cast<uint32_t>(h1c_tok_newslots.size());
  const uint32_t t_lim = std::min(h1c_cur_tok, n_tok);
  for (uint32_t t = 0; t < t_lim; ++t) {
    auto& tok_slots = h1c_tok_newslots[t];
    for (size_t i = 0; i < tok_slots.size(); ++i) {
      const int32_t iid = tok_slots[i].first;
      const int32_t ss = tok_slots[i].second;
      if (iid < 0 || static_cast<size_t>(iid) >= item_to_slot.size()) continue;
      if (item_to_slot[static_cast<size_t>(iid)] != ss) continue;
      bool pin = false;
      for (uint32_t p = 0; p < n_pinned; ++p) {
        if (pinned[p] == ss) {
          pin = true;
          break;
        }
      }
      if (pin) continue;
      item_to_slot[static_cast<size_t>(iid)] = -1;
      SyncGpuSlotEntry(iid, -1, nullptr);
      ReturnFreeSlot(ss);
      tok_slots.erase(tok_slots.begin() + static_cast<std::ptrdiff_t>(i));
      return true;
    }
  }
  return false;
}

void DecodeContext::ObserveLayerOrDefer(uint32_t moe_idx, const float* h_lat,
                         const int32_t* top10, uint32_t k) {
  if (h1c_window) {
    if (h1c_cur_tok < h1c_rls_log.size() && moe_idx < 28u) {
      H1cRlsEntry e;
      e.moe_idx = moe_idx;
      std::memcpy(e.h_lat, h_lat, sizeof(e.h_lat));
      std::memcpy(e.top10, top10, sizeof(e.top10));
      h1c_rls_log[h1c_cur_tok].push_back(e);
    }
    return;
  }
  rls->ObserveLayer(moe_idx, h_lat, top10, k);
}

void DecodeContext::H1cWindowAbort() {
  if (!h1c_window) return;
  h1c_window = false;
  h1c_tok_access.clear();
  h1c_tok_newslots.clear();
  h1c_rls_log.clear();
  h1c_tok_cache_tok.clear();
  h1c_tok_input_id.clear();
  h1c_batched = false;
  h1c_cur_tok = 0;
}

void DecodeContext::H1cCommitWindow(uint32_t n_accepted, uint32_t k_exec) {
  if (!h1c_window) return;
  h1c_window = false;
  const uint32_t n_tok = static_cast<uint32_t>(h1c_tok_access.size());
  const uint32_t k_lim = std::min(k_exec, n_tok);
  std::vector<uint8_t> accepted_iid_mask;
  if (n_accepted > 0u && !item_to_slot.empty()) {
    accepted_iid_mask.assign(item_to_slot.size(), 0u);
    const uint32_t acc_lim = std::min(n_accepted, n_tok);
    for (uint32_t t = 0; t < acc_lim; ++t) {
      for (int32_t iid : h1c_tok_access[t]) {
        if (iid >= 0 && static_cast<size_t>(iid) < accepted_iid_mask.size()) {
          accepted_iid_mask[static_cast<size_t>(iid)] = 1u;
        }
      }
    }
  }
  // 1. Rejected tails: return first-loaded slots + unpublish (these items
  //    were never logically admitted inside the window).
  //    Iterate to n_tok (not k_lim): batched verify_k mid-layer truncation
  //    can shrink k_exec below k_init after early layers already first-loaded
  //    experts for the truncated tail tokens, which are also rejected.
  for (uint32_t t = n_accepted; t < n_tok; ++t) {
    for (const auto& pr : h1c_tok_newslots[t]) {
      const int32_t iid = pr.first;
      const int32_t ss = pr.second;
      if (iid >= 0 && static_cast<size_t>(iid) < accepted_iid_mask.size() &&
          accepted_iid_mask[static_cast<size_t>(iid)] != 0u) {
        continue;  // also used by an accepted token in another layer
      }
      if (iid >= 0 && static_cast<size_t>(iid) < item_to_slot.size() &&
          item_to_slot[static_cast<size_t>(iid)] == ss) {
        item_to_slot[static_cast<size_t>(iid)] = -1;
        SyncGpuSlotEntry(iid, -1, nullptr);
        ReturnFreeSlot(ss);
      }
    }
  }
  // 2. Accepted tokens: causal replay of logical admission + RLS observation.
  for (uint32_t t = 0; t < n_accepted && t < k_lim; ++t) {
    const int32_t ctok =
        (t < h1c_tok_cache_tok.size())
            ? static_cast<int32_t>(h1c_tok_cache_tok[t])
            : global_cache_tok;
    bool began = false;
    const int32_t input_tok =
        (t < h1c_tok_input_id.size()) ? h1c_tok_input_id[t] : -1;
    for (const auto& e : h1c_rls_log[t]) {
      if (e.moe_idx >= n_moe_layers) continue;
      rls->PredictLayer(e.moe_idx, e.h_lat,
                        pred_all_buf.data() +
                            static_cast<size_t>(e.moe_idx) * n_experts);
      if (!began) {
        cache->BeginToken(ctok, pred_all_buf.data());
        began = true;
      } else {
        cache->UpdateLayerPreds(static_cast<int32_t>(e.moe_idx),
                                pred_all_buf.data());
      }
      for (uint32_t sk = 0; sk < topk && sk < 16u; ++sk) {
        const int32_t eid = e.top10[sk];
        if (eid < 0 || static_cast<uint32_t>(eid) >= n_experts) continue;
        const int32_t iid =
            expert_map[static_cast<size_t>(e.moe_idx) * n_experts +
                       static_cast<uint32_t>(eid)];
        if (iid < 0 || static_cast<size_t>(iid) >= item_to_slot.size()) continue;
        evicted_scratch.clear();
        (void)cache->Access(iid, &evicted_scratch);
        ReleaseEvictedItems(evicted_scratch);
      }
      rls->ObserveLayer(e.moe_idx, e.h_lat, e.top10, topk);
      if (omni_suffix && input_tok >= 0 &&
          e.moe_idx < nc16::kHoptPrefetchLayers) {
        omni_suffix->ObserveLayerRouting(input_tok, e.moe_idx, e.top10, topk);
      }
    }
    if (began) rls->EndToken();
  }
  // 3. Clear window state.
  h1c_tok_access.clear();
  h1c_tok_newslots.clear();
  h1c_rls_log.clear();
  h1c_tok_cache_tok.clear();
  h1c_tok_input_id.clear();
  h1c_batched = false;
  h1c_cur_tok = 0;
}

int DecodeContext::RecordNonMoeBlock(uint32_t b_idx, const nc16_block_desc_t& b,
                      int32_t abliterate, bool gated_abort) {
  const bool k1 = UseK1FastPath() && b_idx < k1_blocks.size();
  if (b.ltype == NC16_BLOCK_MLP) {
    if (ProfSyncFlush(nullptr) != 0) return -1;
    if (DispatchReadStreamsRmsNorm(b.ffn_read_logit, b.ffn_norm_w, ws.x_norm,
                                   1) != 0)
      return -1;
    if (ProfSyncFlush(&stg.streams_rw) != 0) return -1;
    if (k1 && !ProfDisableK1() &&
        (k1_blocks[b_idx].mlp_w1_ks.valid ||
         (k1_shk2_ready && k1_blocks[b_idx].w1_shk2.valid &&
          kernels.sfc_bf16_shk2_gemv))) {
      const auto& k1b = k1_blocks[b_idx];
      if (k1_shk2_ready && k1b.w1_shk2.valid && kernels.sfc_bf16_shk2_gemv) {
        if (DispatchK1Shk2(k1b.w1_shk2, ws.x_norm, ws.mlp_a, /*add_flag=3*/ 3,
                           1) != 0)
          return -1;
      } else if (UseV7FusedKsplit(b.mlp_w1)) {
        const uint32_t n_w = (b.mlp_w1.n_out + 31u) / 32u;
        if (DispatchK1V7Fused(1u, b.mlp_w1.k_in, b.mlp_w1.n_out, b.mlp_w1.n_out,
                              n_w, k1b.mlp_w1_ks.ks, /*mode=1*/ 1,
                              k1b.mlp_w1_ks.tdesc_off, k1b.mlp_w1_ks.chk_off,
                              k1b.mlp_w1_ks.chk_len, ws.x_norm,
                              ws.k1_ks_partial, /*ctrl_slot=0*/ 0u, {}, {},
                              ws.mlp_a, 1) != 0)
          return -1;
      } else {
        if (DispatchK1KsplitOnly(b.mlp_w1, k1b.mlp_w1_ks, ws.x_norm,
                                 ws.k1_ks_partial, 1) != 0)
          return -1;
        if (DispatchK1Combine(b.mlp_w1.n_out, k1b.mlp_w1_ks.ks, /*mode=1*/ 1,
                              ws.k1_ks_partial, ws.upd, {}, {}, ws.mlp_a,
                              1) != 0)
          return -1;
      }
      if (ProfSyncFlush(&stg.mlp_w1) != 0) return -1;
      if (k1_zskip_ready && k1b.w2_zskip.valid && kernels.k1_bf16_w2_zskip) {
        if (DispatchK1W2ZskipAndCombine(k1b.w2_zskip, ws.mlp_a, /*mode=2*/ 2,
                                        b.ffn_write_logit, b.ffn_ret_logit,
                                        ws.upd, 1) != 0)
          return -1;
        if (ProfSyncFlush(&stg.mlp_w2) != 0) return -1;
        return DispatchMaybeAbliterate(b, abliterate);
      }
      if (k1b.mlp_w2_ks.valid && b.mlp_w2.s1_len > 0) {
        if (DispatchK1KsplitOnly(b.mlp_w2, k1b.mlp_w2_ks, ws.mlp_a,
                                 ws.k1_ks_partial, 1) != 0)
          return -1;
        if (DispatchK1Combine(b.mlp_w2.n_out, k1b.mlp_w2_ks.ks, /*mode=2*/ 2,
                              ws.k1_ks_partial, ws.upd, b.ffn_write_logit,
                              b.ffn_ret_logit, ws.upd, 1) != 0)
          return -1;
        return DispatchMaybeAbliterate(b, abliterate);
      }
      if (b.mlp_w2.codec == NC16_CODEC_BF16_DWZ48) {
        if (DispatchDenseLinear(b.mlp_w2, ws.mlp_a, ws.upd, 0, 1,
                                &b.ffn_write_logit, &b.ffn_ret_logit,
                                /*combine_mode=*/2) != 0)
          return -1;
        return DispatchMaybeAbliterate(b, abliterate);
      }
      if (DispatchDenseLinear(b.mlp_w2, ws.mlp_a, ws.upd, 0, 1) != 0)
        return -1;
      if (DispatchWriteStreams(b.ffn_write_logit, b.ffn_ret_logit, 1) != 0)
        return -1;
      return DispatchMaybeAbliterate(b, abliterate);
    }
    const bool fuse_relu = (b.mlp_w1.codec == NC16_CODEC_BF16_SHIFT_K2 &&
                            kernels.tans_bf16_v5_w64 != nullptr &&
                            fabsf(clamp_relu2 - 16.0f) < 1e-6f);
    if (fuse_relu) {
      if (DispatchDenseLinear(b.mlp_w1, ws.x_norm, ws.mlp_a, 3, 1) != 0)
        return -1;
      if (ProfSyncFlush(&stg.mlp_w1) != 0) return -1;
    } else {
      if (DispatchDenseLinear(b.mlp_w1, ws.x_norm, ws.mlp_z, 0, 1) != 0)
        return -1;
      if (ProfSyncFlush(&stg.mlp_w1) != 0) return -1;
      const uint32_t gx = (dense_ffn_dim + 255u) / 256u;
      const uint64_t sc[2] = {dense_ffn_dim, F32ToU64(clamp_relu2)};
      void* const bufs[2] = {ws_buf, ws_buf};
      const uint64_t offs[2] = {ws.mlp_z.off, ws.mlp_a.off};
      const uint64_t lens[2] = {ws.mlp_z.len, ws.mlp_a.len};
      if (Dispatch(kernels.clamped_relu2, gx, 1, 1, sc, 2, bufs, offs, lens,
                   2, 1) != 0)
        return -1;
      if (ProfSyncFlush(&stg.mlp_relu2) != 0) return -1;
    }
    if (ProfActive()) {
      const float* mp = WsF32(ws.mlp_a);
      for (uint32_t c = 0; c < dense_ffn_dim; ++c) {
        if (mp[c] != 0.0f) stg.mlp_a_nz++;
      }
      stg.mlp_a_tot += dense_ffn_dim;
    }
    if (b.mlp_w2.codec == NC16_CODEC_BF16_DWZ48) {
      if (DispatchDenseLinear(b.mlp_w2, ws.mlp_a, ws.upd, 0, 1,
                              &b.ffn_write_logit, &b.ffn_ret_logit,
                              /*combine_mode=*/2) != 0)
        return -1;
      if (ProfSyncFlush(&stg.mlp_w2) != 0) return -1;
      return DispatchMaybeAbliterate(b, abliterate);
    }
    if (DispatchDenseLinear(b.mlp_w2, ws.mlp_a, ws.upd, 0, 1) != 0)
      return -1;
    if (ProfSyncFlush(&stg.mlp_w2) != 0) return -1;
    if (DispatchWriteStreams(b.ffn_write_logit, b.ffn_ret_logit, 1) != 0)
      return -1;
    if (ProfSyncFlush(&stg.streams_rw) != 0) return -1;
    return DispatchMaybeAbliterate(b, abliterate);
  } else if (b.ltype == NC16_BLOCK_LINEAR_ATTN) {
    if (ProfSyncFlush(nullptr) != 0) return -1;
    if (DispatchReadStreamsRmsNorm(b.attn_read_logit, b.attn_norm_w,
                                   ws.x_norm, 1) != 0)
      return -1;
    if (ProfSyncFlush(&stg.streams_rw) != 0) return -1;
    if (k1 && !ProfDisableK1() &&
        (k1_blocks[b_idx].gdp_multi.valid ||
         (k1_shk2_ready && k1_blocks[b_idx].gdp_shk2.valid &&
          kernels.sfc_bf16_shk2_gemv)) &&
        k1_blocks[b_idx].gdp_wo_ks.valid) {
      const auto& k1b = k1_blocks[b_idx];
      if (k1_shk2_ready && k1b.gdp_shk2.valid && kernels.sfc_bf16_shk2_gemv) {
        if (DispatchK1Shk2(k1b.gdp_shk2, ws.x_norm, ws.k1_gdp_multi_y, 0,
                           1) != 0)
          return -1;
      } else {
        if (DispatchK1Multi(k1b.gdp_multi, ws.x_norm, ws.k1_gdp_multi_y, 1) !=
            0)
          return -1;
      }
      if (ProfSyncFlush(&stg.gdp_wq) != 0) return -1;
      const uint64_t mb = ws.k1_gdp_multi_y.off;
      if (DispatchGdpStepBuffers(b, mb + 0ULL, mb + 6144ULL, mb + 24576ULL,
                                 mb + 61440ULL, mb + 73728ULL, mb + 74240ULL,
                                 1, gated_abort) != 0)
        return -1;
      if (ProfSyncFlush(&stg.gdp_step) != 0) return -1;
      if (UseV7FusedKsplit(b.gdp_wo)) {
        const uint32_t n_w = (b.gdp_wo.n_out + 31u) / 32u;
        if (DispatchK1V7Fused(1u, b.gdp_wo.k_in, b.gdp_wo.n_out, b.gdp_wo.n_out,
                              n_w, k1b.gdp_wo_ks.ks, /*mode=2*/ 2,
                              k1b.gdp_wo_ks.tdesc_off, k1b.gdp_wo_ks.chk_off,
                              k1b.gdp_wo_ks.chk_len, ws.gdp_y, ws.k1_ks_partial,
                              /*ctrl_slot=0*/ 0u, b.attn_write_logit,
                              b.attn_ret_logit, ws.upd, 1) != 0)
          return -1;
      } else {
        if (DispatchK1KsplitOnly(b.gdp_wo, k1b.gdp_wo_ks, ws.gdp_y,
                                 ws.k1_ks_partial, 1) != 0)
          return -1;
        if (DispatchK1Combine(b.gdp_wo.n_out, k1b.gdp_wo_ks.ks, /*mode=2*/ 2,
                              ws.k1_ks_partial, ws.upd, b.attn_write_logit,
                              b.attn_ret_logit, ws.upd, 1) != 0)
          return -1;
      }
      if (ProfSyncFlush(&stg.gdp_wo) != 0) return -1;
      return DispatchMaybeAbliterate(b, abliterate);
    }
    if (DispatchGdpMixer(b, ws.x_norm, ws.upd) != 0) return -1;
    if (DispatchWriteStreams(b.attn_write_logit, b.attn_ret_logit, 1) != 0)
      return -1;
    if (ProfSyncFlush(&stg.streams_rw) != 0) return -1;
    return DispatchMaybeAbliterate(b, abliterate);
  }
  SetDecodeError("RecordNonMoeBlock called on MoE block");
  return -1;
}

int DecodeContext::RecordMoeStepA(uint32_t b_idx, const nc16_block_desc_t& b) {
  spec_cand_count = 0;
  if (ProfSyncFlush(nullptr) != 0) return -1;
  // Collect up to spec_lookahead_depth (1..4) upcoming MoE blocks for
  // concurrent real-gate speculative prefetching (0.000 ms when GPU-only!).
  const uint32_t target_depth =
      std::min<uint32_t>(spec_lookahead_depth, kSpecMaxDepth);
  if (!ProfDisableK1() && enable_spec_prefetch && slab_direct_io_safe &&
      consec_zero_miss_layers < 28u && UseK1FastPath() && target_depth > 0 &&
      b_idx < k1_blocks.size() && k1_blocks[b_idx].moe_gate_ks.valid &&
      k1_blocks[b_idx].moe_down_ks.valid && ws.k1_ks_partial2.len > 0 &&
      ws.k1_spec_routed_in.len >=
          static_cast<uint64_t>(target_depth) * 3072ULL * 4ULL &&
      ws.k1_spec_router_logits.len >=
          static_cast<uint64_t>(target_depth) * 512ULL * 4ULL &&
      ws.k1_ks_partial3.len >=
          static_cast<uint64_t>(target_depth) * 16ULL * 512ULL * 4ULL) {
    for (uint32_t nb_i = b_idx + 1u;
         nb_i < blocks.size() && spec_cand_count < target_depth; ++nb_i) {
      if (blocks[nb_i].moe_idx >= 0 && nb_i < k1_blocks.size() &&
          k1_blocks[nb_i].moe_gate_ks.valid &&
          k1_blocks[nb_i].moe_gate_ks.ks <= 16u) {
        spec_cand_b_idx[spec_cand_count++] = static_cast<int32_t>(nb_i);
      }
    }
  }

  if (spec_cand_count > 0) {
    // Overlap cur_b moe_pre_norm and spec_cand[0..D-1] pre-norms (<=5 WGs on 40 CUs -> 0 extra us!).
    if (DispatchReadStreamsRmsNorm(b.moe_read_logit, b.moe_pre_norm_w,
                                   ws.routed_in, 0) != 0)
      return -1;
    for (uint32_t d = 0; d < spec_cand_count; ++d) {
      const auto& nb = blocks[static_cast<size_t>(spec_cand_b_idx[d])];
      const nc16_buf_slice_t sr_in = {
          ws.k1_spec_routed_in.off + static_cast<uint64_t>(d) * 3072ULL * 4ULL,
          3072ULL * 4ULL};
      if (DispatchReadStreamsRmsNorm(nb.moe_read_logit, nb.moe_pre_norm_w,
                                     sr_in,
                                     (d + 1u == spec_cand_count) ? 1 : 0) != 0)
        return -1;
    }
    if (ProfSyncFlush(&stg.moe_step_a_norm) != 0) return -1;
    const auto& k1b = k1_blocks[b_idx];
    if (DispatchK1KsplitOnly(b.moe_gate, k1b.moe_gate_ks, ws.routed_in,
                             ws.k1_ks_partial, 0) != 0)
      return -1;
    if (DispatchK1KsplitOnly(b.moe_down_proj, k1b.moe_down_ks, ws.routed_in,
                             ws.k1_ks_partial2, 0) != 0)
      return -1;
    for (uint32_t d = 0; d < spec_cand_count; ++d) {
      const uint32_t nbi = static_cast<uint32_t>(spec_cand_b_idx[d]);
      const auto& nb = blocks[nbi];
      const auto& k1n = k1_blocks[nbi];
      const nc16_buf_slice_t sr_in = {
          ws.k1_spec_routed_in.off + static_cast<uint64_t>(d) * 3072ULL * 4ULL,
          3072ULL * 4ULL};
      const nc16_buf_slice_t p3 = {
          ws.k1_ks_partial3.off +
              static_cast<uint64_t>(d) * 16ULL * 512ULL * 4ULL,
          16ULL * 512ULL * 4ULL};
      if (DispatchK1KsplitOnly(nb.moe_gate, k1n.moe_gate_ks, sr_in, p3,
                               (d + 1u == spec_cand_count) ? 1 : 0) != 0)
        return -1;
    }
    if (DispatchK1Combine(b.moe_gate.n_out, k1b.moe_gate_ks.ks, /*mode=0*/ 0,
                          ws.k1_ks_partial, ws.upd, {}, {}, ws.router_logits,
                          0) != 0)
      return -1;
    if (DispatchK1Combine(b.moe_down_proj.n_out, k1b.moe_down_ks.ks,
                          /*mode=4 bf16_round*/ 4, ws.k1_ks_partial2, ws.upd,
                          {}, {}, ws.h_lat, 0) != 0)
      return -1;
    for (uint32_t d = 0; d < spec_cand_count; ++d) {
      const uint32_t nbi = static_cast<uint32_t>(spec_cand_b_idx[d]);
      const auto& nb = blocks[nbi];
      const auto& k1n = k1_blocks[nbi];
      const nc16_buf_slice_t p3 = {
          ws.k1_ks_partial3.off +
              static_cast<uint64_t>(d) * 16ULL * 512ULL * 4ULL,
          16ULL * 512ULL * 4ULL};
      const nc16_buf_slice_t slg = {
          ws.k1_spec_router_logits.off +
              static_cast<uint64_t>(d) * 512ULL * 4ULL,
          512ULL * 4ULL};
      if (DispatchK1Combine(nb.moe_gate.n_out, k1n.moe_gate_ks.ks,
                            /*mode=0*/ 0, p3, ws.upd, {}, {}, slg,
                            (d + 1u == spec_cand_count) ? 1 : 0) != 0)
        return -1;
    }
    return ProfSyncFlush(&stg.moe_gate);
  }

  if (DispatchReadStreamsRmsNorm(b.moe_read_logit, b.moe_pre_norm_w,
                                 ws.routed_in, 1) != 0)
    return -1;
  if (ProfSyncFlush(&stg.moe_step_a_norm) != 0) return -1;
  if (!ProfDisableK1() && UseK1FastPath() && b_idx < k1_blocks.size() &&
      k1_blocks[b_idx].moe_gate_ks.valid &&
      k1_blocks[b_idx].moe_down_ks.valid && ws.k1_ks_partial2.len > 0) {
    const auto& k1b = k1_blocks[b_idx];
    if (UseV7FusedKsplit(b.moe_gate) && UseV7FusedKsplit(b.moe_down_proj)) {
      const uint32_t g_w = (b.moe_gate.n_out + 31u) / 32u;
      const uint32_t d_w = (b.moe_down_proj.n_out + 31u) / 32u;
      if (DispatchK1V7Fused(1u, b.moe_gate.k_in, b.moe_gate.n_out,
                            b.moe_gate.n_out, g_w, k1b.moe_gate_ks.ks,
                            /*mode=0*/ 0, k1b.moe_gate_ks.tdesc_off,
                            k1b.moe_gate_ks.chk_off, k1b.moe_gate_ks.chk_len,
                            ws.routed_in, ws.k1_ks_partial, /*ctrl_slot=0*/ 0u,
                            {}, {}, ws.router_logits, 0) != 0)
        return -1;
      if (DispatchK1V7Fused(
              1u, b.moe_down_proj.k_in, b.moe_down_proj.n_out,
              b.moe_down_proj.n_out, d_w, k1b.moe_down_ks.ks,
              /*mode=4 bf16_round*/ 4, k1b.moe_down_ks.tdesc_off,
              k1b.moe_down_ks.chk_off, k1b.moe_down_ks.chk_len, ws.routed_in,
              ws.k1_ks_partial2, /*ctrl_slot=1*/ 1u, {}, {}, ws.h_lat, 1) != 0)
        return -1;
    } else {
      if (DispatchK1KsplitOnly(b.moe_gate, k1b.moe_gate_ks, ws.routed_in,
                               ws.k1_ks_partial, 0) != 0)
        return -1;
      if (DispatchK1KsplitOnly(b.moe_down_proj, k1b.moe_down_ks, ws.routed_in,
                               ws.k1_ks_partial2, 1) != 0)
        return -1;
      if (DispatchK1Combine(b.moe_gate.n_out, k1b.moe_gate_ks.ks, /*mode=0*/ 0,
                            ws.k1_ks_partial, ws.upd, {}, {}, ws.router_logits,
                            0) != 0)
        return -1;
      if (DispatchK1Combine(b.moe_down_proj.n_out, k1b.moe_down_ks.ks,
                            /*mode=4 bf16_round*/ 4, ws.k1_ks_partial2,
                            ws.upd, {}, {}, ws.h_lat, 1) != 0)
        return -1;
    }
    return ProfSyncFlush(&stg.moe_gate);
  }
  const V5KsEntry* ks_g = (!ProfActive()) ? FindV5Ksplit(b.moe_gate) : nullptr;
  const V5KsEntry* ks_d =
      (!ProfActive()) ? FindV5Ksplit(b.moe_down_proj) : nullptr;
  if (ks_g && ks_d) {
    // Launch BOTH K-split stages concurrently across 40 CUs (112 WGs total!)
    if (DispatchV5KsplitStage1(b.moe_gate, *ks_g, 0u, ws_buf,
                               ws.routed_in.off, ws.routed_in.len, 0) != 0)
      return -1;
    if (DispatchV5KsplitStage1(b.moe_down_proj, *ks_d, 1u, ws_buf,
                               ws.routed_in.off, ws.routed_in.len, 1) != 0)
      return -1;
    if (DispatchV5KsplitStage2(b.moe_gate, *ks_g, 0u, ws_buf,
                               ws.router_logits.off, ws.router_logits.len, 0,
                               0) != 0)
      return -1;
    return DispatchV5KsplitStage2(b.moe_down_proj, *ks_d, 1u, ws_buf,
                                  ws.h_lat.off, ws.h_lat.len, 0, 1);
  }
  if (DispatchDenseLinear(b.moe_gate, ws.routed_in, ws.router_logits, 0, 0) !=
      0)
    return -1;
  if (ProfSyncFlush(&stg.moe_gate) != 0) return -1;
  if (DispatchDenseLinear(b.moe_down_proj, ws.routed_in, ws.h_lat, 0, 1) != 0)
    return -1;
  return ProfSyncFlush(&stg.moe_down);
}

int DecodeContext::RecordSharedExperts(uint32_t b_idx, const nc16_block_desc_t& b,
                        const SlotDispatchInfo* overlap_hits,
                        uint32_t n_overlap_hits,
                        bool skip_w1_launch) {
  if (ProfSyncFlush(nullptr) != 0) return -1;
  if (DispatchReadStreamsRmsNorm(b.ffn_read_logit, b.ffn_norm_w, ws.shared_in,
                                 1) != 0)
    return -1;
  if (ProfSyncFlush(&stg.shared_norm) != 0) return -1;
  if (!ProfDisableK1() && UseK1FastPath() && b_idx < k1_blocks.size() &&
      (k1_blocks[b_idx].shared_w1_ks.valid ||
       (k1_shk2_ready && k1_blocks[b_idx].w1_shk2.valid &&
        kernels.sfc_bf16_shk2_gemv))) {
    const auto& k1b = k1_blocks[b_idx];
    // Overlap hit w1_batch (320 WGs) with shared_w1 -> 0 gdp_wo stall!
    if (!skip_w1_launch && n_overlap_hits > 0 && overlap_hits != nullptr) {
      if (DispatchK1MoeW1Batch(overlap_hits, n_overlap_hits, 0ULL,
                               ProfActive() ? 1 : 0) != 0)
        return -1;
      if (ProfSyncFlush(&stg.moe_w1) != 0) return -1;
    }
    if (k1_shk2_ready && k1b.w1_shk2.valid && kernels.sfc_bf16_shk2_gemv) {
      if (DispatchK1Shk2(k1b.w1_shk2, ws.shared_in, ws.shared_a,
                         /*add_flag=3*/ 3, 1) != 0)
        return -1;
    } else if (UseV7FusedKsplit(b.shared_w1)) {
      const uint32_t s_w = (b.shared_w1.n_out + 31u) / 32u;
      if (DispatchK1V7Fused(1u, b.shared_w1.k_in, b.shared_w1.n_out,
                            b.shared_w1.n_out, s_w, k1b.shared_w1_ks.ks,
                            /*mode=1 clamped_relu2*/ 1,
                            k1b.shared_w1_ks.tdesc_off,
                            k1b.shared_w1_ks.chk_off, k1b.shared_w1_ks.chk_len,
                            ws.shared_in, ws.k1_ks_partial, /*ctrl_slot=0*/ 0u,
                            {}, {}, ws.shared_a, 1) != 0)
        return -1;
    } else {
      if (DispatchK1KsplitOnly(b.shared_w1, k1b.shared_w1_ks, ws.shared_in,
                               ws.k1_ks_partial, 1) != 0)
        return -1;
      if (DispatchK1Combine(b.shared_w1.n_out, k1b.shared_w1_ks.ks,
                            /*mode=1 clamped_relu2*/ 1, ws.k1_ks_partial,
                            ws.upd, {}, {}, ws.shared_a, 1) != 0)
        return -1;
    }
    if (ProfSyncFlush(&stg.shared_w1) != 0) return -1;
    // Overlap hit w2_zskip_batch (80 WGs) with shared_w2!
    if (n_overlap_hits > 0 && overlap_hits != nullptr) {
      if (DispatchK1MoeW2Batch(overlap_hits, n_overlap_hits, 0ULL,
                               ProfActive() ? 1 : 0) != 0)
        return -1;
      if (ProfSyncFlush(&stg.moe_w2) != 0) return -1;
    }
    if (k1_zskip_ready && k1b.w2_zskip.valid && kernels.k1_bf16_w2_zskip) {
      if (DispatchK1W2ZskipAndCombine(k1b.w2_zskip, ws.shared_a,
                                      /*mode=0*/ 0, {}, {}, ws.shared_out,
                                      1) != 0)
        return -1;
      return ProfSyncFlush(&stg.shared_w2);
    }
    if (k1b.shared_w2_ks.valid && b.shared_w2.s1_len > 0) {
      if (DispatchK1KsplitOnly(b.shared_w2, k1b.shared_w2_ks, ws.shared_a,
                               ws.k1_ks_partial, 1) != 0)
        return -1;
      return DispatchK1Combine(b.shared_w2.n_out, k1b.shared_w2_ks.ks,
                               /*mode=0*/ 0, ws.k1_ks_partial, ws.upd, {}, {},
                               ws.shared_out, 1);
    }
    return DispatchDenseLinear(b.shared_w2, ws.shared_a, ws.shared_out, 0, 1);
  }
  if (n_overlap_hits > 0 && overlap_hits != nullptr) {
    if (DispatchK1MoeW1Batch(overlap_hits, n_overlap_hits, 0ULL, 1) != 0)
      return -1;
    if (DispatchK1MoeW2Batch(overlap_hits, n_overlap_hits, 0ULL, 0) != 0)
      return -1;
  }
  const bool fuse_relu = (b.shared_w1.codec == NC16_CODEC_BF16_SHIFT_K2 &&
                          kernels.tans_bf16_v5_w64 != nullptr &&
                          fabsf(clamp_relu2 - 16.0f) < 1e-6f);
  if (fuse_relu) {
    if (DispatchDenseLinear(b.shared_w1, ws.shared_in, ws.shared_a, 3, 1) !=
        0)
      return -1;
    if (ProfSyncFlush(&stg.shared_w1) != 0) return -1;
  } else {
    if (DispatchDenseLinear(b.shared_w1, ws.shared_in, ws.shared_z, 0, 1) !=
        0)
      return -1;
    if (ProfSyncFlush(&stg.shared_w1) != 0) return -1;
    const uint32_t gx = (shared_hidden_dim + 255u) / 256u;
    const uint64_t sc[2] = {shared_hidden_dim, F32ToU64(clamp_relu2)};
    void* const bufs[2] = {ws_buf, ws_buf};
    const uint64_t offs[2] = {ws.shared_z.off, ws.shared_a.off};
    const uint64_t lens[2] = {ws.shared_z.len, ws.shared_a.len};
    if (Dispatch(kernels.clamped_relu2, gx, 1, 1, sc, 2, bufs, offs, lens, 2,
                 1) != 0)
      return -1;
    if (ProfSyncFlush(&stg.shared_relu2) != 0) return -1;
  }
  if (ProfActive()) {
    const float* sp = WsF32(ws.shared_a);
    for (uint32_t c = 0; c < shared_hidden_dim; ++c) {
      if (sp[c] != 0.0f) stg.shared_a_nz++;
    }
    stg.shared_a_tot += shared_hidden_dim;
  }
  if (DispatchDenseLinear(b.shared_w2, ws.shared_a, ws.shared_out, 0, 1) != 0)
    return -1;
  return ProfSyncFlush(&stg.shared_w2);
}

int DecodeContext::RecordMoeMergeAndWrite(uint32_t b_idx, const nc16_block_desc_t& b,
                           int32_t abliterate) {
  if (ProfSyncFlush(nullptr) != 0) return -1;
  if (!ProfDisableK1() && cur_moe_is_k1_batched && UseK1FastPath() &&
      b_idx < k1_blocks.size() && k1_blocks[b_idx].moe_up_ks.valid &&
      kernels.k1_w2_combine_rmsnorm) {
    // 1. Fused 40-slot b128 combine + RMSNorm -> routed_norm[768]
    const uint64_t n_comb = static_cast<uint64_t>(cur_moe_combine_slots);
    const uint64_t c_sc[2] = {n_comb, F32ToU64(rms_eps)};
    void* const c_bufs[3] = {ws_buf, dense_buf, ws_buf};
    const uint64_t c_offs[3] = {ws.slot_out.off, b.moe_latent_norm_w.off,
                                ws.routed_norm.off};
    const uint64_t c_lens[3] = {n_comb * 768ULL * 4ULL,
                                b.moe_latent_norm_w.len, ws.routed_norm.len};
    if (Dispatch(kernels.k1_w2_combine_rmsnorm, 1, 1, 1, c_sc, 2, c_bufs,
                 c_offs, c_lens, 3, 1) != 0)
      return -1;
    if (ProfSyncFlush(&stg.moe_combine) != 0) return -1;
    // 2. K-split moe_up_proj + fused vec_add(shared_out) + hc_write_streams!
    const auto& k1b = k1_blocks[b_idx];
    if (DispatchK1KsplitOnly(b.moe_up_proj, k1b.moe_up_ks, ws.routed_norm,
                             ws.k1_ks_partial, 1) != 0)
      return -1;
    if (DispatchK1Combine(b.moe_up_proj.n_out, k1b.moe_up_ks.ks,
                          /*mode=3 add+hc_write*/ 3, ws.k1_ks_partial,
                          ws.shared_out, b.ffn_write_logit, b.ffn_ret_logit,
                          ws.upd, 1) != 0)
      return -1;
    if (ProfSyncFlush(&stg.moe_up) != 0) return -1;
    return DispatchMaybeAbliterate(b, abliterate);
  }

  // 1+2. Fused 1-WG(256) combine + BF16-rounded RMSNorm(768) when available!
  // v6 HUF_PAIR uses the same deterministic slot_out sum with its own
  // compacted slot count (cur_moe_is_v6); v5 keeps the fused rmsnorm path.
  const uint64_t n_comb = (cur_moe_is_v5 || cur_moe_is_v6)
                              ? static_cast<uint64_t>(cur_moe_combine_slots)
                              : static_cast<uint64_t>(topk * 32u);
  if (cur_moe_is_v5 && kernels.tans_mxfp4_v5_w2_combine_rmsnorm &&
      expert_latent_dim == 768u) {
    const uint64_t sc[3] = {n_comb, F32ToU64(rms_eps), I32ToU64(1)};
    void* const bufs[3] = {ws_buf, dense_buf, ws_buf};
    const uint64_t offs[3] = {ws.slot_out.off, b.moe_latent_norm_w.off,
                              ws.routed_norm.off};
    const uint64_t lens[3] = {n_comb * 768ULL * 4ULL, b.moe_latent_norm_w.len,
                              ws.routed_norm.len};
    if (Dispatch(kernels.tans_mxfp4_v5_w2_combine_rmsnorm, 1, 1, 1, sc, 3,
                 bufs, offs, lens, 3, 1) != 0)
      return -1;
    if (ProfSyncFlush(&stg.moe_combine) != 0) return -1;
  } else {
    void* comb_k = (cur_moe_is_v5 && kernels.tans_mxfp4_v5_w2_combine)
                       ? kernels.tans_mxfp4_v5_w2_combine
                       : kernels.tans_mxfp4_w2_combine;
    const uint64_t c_sc[1] = {n_comb};
    void* const c_bufs[2] = {ws_buf, ws_buf};
    const uint64_t c_offs[2] = {ws.slot_out.off, ws.routed_sum.off};
    const uint64_t c_lens[2] = {n_comb * 768ULL * 4ULL, ws.routed_sum.len};
    if (Dispatch(comb_k, 3, 1, 1, c_sc, 1, c_bufs, c_offs, c_lens, 2, 1) != 0)
      return -1;
    if (ProfSyncFlush(&stg.moe_combine) != 0) return -1;

    const uint64_t n_sc[3] = {expert_latent_dim, F32ToU64(rms_eps),
                              I32ToU64(1)};
    void* const n_bufs[3] = {ws_buf, dense_buf, ws_buf};
    const uint64_t n_offs[3] = {ws.routed_sum.off, b.moe_latent_norm_w.off,
                                ws.routed_norm.off};
    const uint64_t n_lens[3] = {ws.routed_sum.len, b.moe_latent_norm_w.len,
                                ws.routed_norm.len};
    if (Dispatch(kernels.rmsnorm_f32, 1, 1, 1, n_sc, 3, n_bufs, n_offs,
                 n_lens, 3, 1) != 0)
      return -1;
    if (ProfSyncFlush(&stg.moe_lnorm) != 0) return -1;
  }

  // 3. routed_expert_up_proj -> routed_out[3072]
  if (DispatchDenseLinear(b.moe_up_proj, ws.routed_norm, ws.routed_out, 0,
                          1) != 0)
    return -1;
  if (ProfSyncFlush(&stg.moe_up) != 0) return -1;

  // 4+5. Fused BF16 vec_add(routed_out, shared_out) + write_streams!
  if (kernels.vec_add_write_streams) {
    const uint32_t gx = (dim + 255u) / 256u;
    const uint64_t f_sc[1] = {dim};
    void* const f_bufs[5] = {ws_buf, ws_buf, ws_buf, param_f32_buf,
                             param_f32_buf};
    const uint64_t f_offs[5] = {ws.routed_out.off, ws.shared_out.off,
                                ws.streams.off, b.ffn_write_logit.off,
                                b.ffn_ret_logit.off};
    const uint64_t f_lens[5] = {ws.routed_out.len, ws.shared_out.len,
                                ws.streams.len, b.ffn_write_logit.len,
                                b.ffn_ret_logit.len};
    if (Dispatch(kernels.vec_add_write_streams, gx, 1, 1, f_sc, 1, f_bufs,
                 f_offs, f_lens, 5, 1) != 0)
      return -1;
    if (ProfSyncFlush(&stg.moe_add_write) != 0) return -1;
    return DispatchMaybeAbliterate(b, abliterate);
  }

  const uint32_t gx = (dim + 255u) / 256u;
  const uint64_t v_sc[1] = {dim};
  void* const v_bufs[3] = {ws_buf, ws_buf, ws_buf};
  const uint64_t v_offs[3] = {ws.routed_out.off, ws.shared_out.off,
                              ws.upd.off};
  const uint64_t v_lens[3] = {ws.routed_out.len, ws.shared_out.len,
                              ws.upd.len};
  if (Dispatch(kernels.vec_add_f32, gx, 1, 1, v_sc, 1, v_bufs, v_offs, v_lens,
               3, 1) != 0)
    return -1;

  if (DispatchWriteStreams(b.ffn_write_logit, b.ffn_ret_logit, 1) != 0)
    return -1;
  if (ProfSyncFlush(&stg.moe_add_write) != 0) return -1;
  return DispatchMaybeAbliterate(b, abliterate);
}

int DecodeContext::ComputePenumbraFullLogits(void* x_buf, uint64_t x_off, uint64_t x_len,
                              void* out_buf, uint64_t out_off) {
  if (!pen_ready || !kernels.pen_eval_ids) {
    SetDecodeError("Penumbra full logits requested but Penumbra not ready");
    return -1;
  }
  const uint32_t V = pen_vocab;
  const uint32_t K = pen_k;
  const uint32_t chunk = 16384u;
  int32_t* ids_host = WsI32(ws.pen_full_ids);
  int32_t* cnt_host = WsI32(ws.pen_full_cnt);
  for (uint32_t start = 0; start < V; start += chunk) {
    const uint32_t n = std::min<uint32_t>(chunk, V - start);
    for (uint32_t i = 0; i < n; ++i) {
      ids_host[i] = static_cast<int32_t>(start + i);
    }
    cnt_host[0] = static_cast<int32_t>(n);
    if (nc16_hal_batch_begin(hal) != 0) {
      SetDecodeError(nc16_hal_last_error());
      return -1;
    }
    const uint64_t sc[4] = {V, K, pen_res_words_count, n};
    void* const bufs[9] = {x_buf,   pen_buf, pen_buf, pen_buf, pen_buf,
                           pen_buf, ws_buf,  ws_buf,  out_buf};
    const uint64_t offs[9] = {x_off,
                              pen_q4_nib_off,
                              pen_q4_scale_off,
                              pen_row_off_off,
                              pen_chunk_len_off,
                              pen_res_words_off,
                              ws.pen_full_ids.off,
                              ws.pen_full_cnt.off,
                              out_off + static_cast<uint64_t>(start) * 4ULL};
    const uint64_t lens[9] = {x_len,
                              pen_q4_nib_len,
                              pen_q4_scale_len,
                              pen_row_off_len,
                              pen_chunk_len_len,
                              pen_res_words_len,
                              static_cast<uint64_t>(n) * 4ULL,
                              4ULL,
                              static_cast<uint64_t>(n) * 4ULL};
    const uint32_t eval_wgs = (n + 3u) / 4u;
    if (Dispatch(kernels.pen_eval_ids, eval_wgs, 1, 1, sc, 4, bufs, offs,
                 lens, 9, 1) != 0)
      return -1;
    uint64_t sig = 0;
    if (SubmitAsync(&sig) != 0) return -1;
    if (WaitSignal(sig) != 0) return -1;
  }
  return 0;
}

int DecodeContext::RecordFinalReadoutAndLmHead(int32_t mode, float cs_margin,
                                bool* out_used_cs, bool* out_used_pen) {
  *out_used_cs = false;
  *out_used_pen = false;
  if (mode == NC16_DECODE_NO_LOGITS) return 0;

  if (ProfSyncFlush(nullptr) != 0) return -1;
  if (DispatchReadStreamsRmsNorm(final_read_logit, final_norm_w, ws.x_norm,
                                 1) != 0)
    return -1;
  // 0-FLOP tap capture: slot 4 = final readout (target layer 72).
  if (MaybeCaptureTap(4, 1) != 0) return -1;
  if (ProfSyncFlush(&stg.pen_readout) != 0) return -1;

  const bool want_pen =
      pen_ready &&
      (mode == NC16_DECODE_GREEDY_CS || mode == NC16_DECODE_SHORTLIST_CS) &&
      kernels.pen_screen && kernels.pen_eval_tau && kernels.pen_collect &&
      kernels.pen_eval_ids && kernels.pen_fallback_scan && kernels.pen_argmax;

  if (want_pen) {
    *out_used_pen = true;
    const uint32_t V = pen_vocab;
    const uint32_t K = pen_k;
    const uint32_t n_sh = (cs_n_shards == 256u) ? 160u : cs_n_shards;
    const uint32_t max_s =
        (mode == NC16_DECODE_GREEDY_CS) ? cs_max_surv : cs_max_surv;

    // 1. Phase A screen (ub aliases ws.logits; zeroes surv_cnt & overflow)
    //    Prefer exact Weighted Cauchy-Schwarz (d=|final_norm_w|, 0 extra RAM)
    //    when ready -> cuts survivors 22x-58x and eliminates overflow spikes!
    if (pen_wrad_ready && kernels.pen_screen_w) {
      const uint64_t sc[2] = {V, K};
      void* const bufs[10] = {ws_buf,  pen_buf, pen_buf, pen_buf, pen_buf,
                              ws_buf,  ws_buf,  ws_buf,  ws_buf,  ws_buf};
      const uint64_t offs[10] = {
          ws.x_norm.off,     pen_q4_nib_off,    pen_q4_scale_off,
          pen_wrad_off,      pen_inv_d_off,     ws.logits.off,
          ws.cs_shard_ids.off, ws.cs_shard_q.off, ws.cs_surv_cnt.off,
          ws.cs_overflow.off};
      const uint64_t lens[10] = {
          ws.x_norm.len,     pen_q4_nib_len,    pen_q4_scale_len,
          pen_wrad_len,      pen_inv_d_len,     ws.logits.len,
          ws.cs_shard_ids.len, ws.cs_shard_q.len, 4ULL,
          4ULL};
      if (Dispatch(kernels.pen_screen_w, n_sh, 1, 1, sc, 2, bufs, offs, lens,
                   10, 1) != 0)
        return -1;
      if (ProfSyncFlush(&stg.pen_screen) != 0) return -1;
    } else {
      const uint64_t sc[2] = {V, K};
      void* const bufs[9] = {ws_buf,  pen_buf, pen_buf, pen_buf, ws_buf,
                             ws_buf,  ws_buf,  ws_buf,  ws_buf};
      const uint64_t offs[9] = {
          ws.x_norm.off,     pen_q4_nib_off,    pen_q4_scale_off,
          pen_rad_off,       ws.logits.off,     ws.cs_shard_ids.off,
          ws.cs_shard_q.off, ws.cs_surv_cnt.off, ws.cs_overflow.off};
      const uint64_t lens[9] = {
          ws.x_norm.len,     pen_q4_nib_len,    pen_q4_scale_len,
          pen_rad_len,       ws.logits.len,     ws.cs_shard_ids.len,
          ws.cs_shard_q.len, 4ULL,              4ULL};
      if (Dispatch(kernels.pen_screen, n_sh, 1, 1, sc, 2, bufs, offs, lens,
                   9, 1) != 0)
        return -1;
      if (ProfSyncFlush(&stg.pen_screen) != 0) return -1;
    }

    // 2. Phase B 12-way chunk-parallel eval of 64 shard winners
    {
      const uint64_t sc[4] = {V, K, pen_res_words_count, n_sh};
      void* const bufs[9] = {ws_buf,  pen_buf, pen_buf, pen_buf, pen_buf,
                             pen_buf, ws_buf,  ws_buf,  ws_buf};
      const uint64_t offs[9] = {ws.x_norm.off,       pen_q4_nib_off,
                                pen_q4_scale_off,    pen_row_off_off,
                                pen_chunk_len_off,   pen_res_words_off,
                                ws.cs_shard_ids.off, ws.cs_shard_q.off,
                                ws.cs_shard_logits.off};
      const uint64_t lens[9] = {ws.x_norm.len,       pen_q4_nib_len,
                                pen_q4_scale_len,    pen_row_off_len,
                                pen_chunk_len_len,   pen_res_words_len,
                                ws.cs_shard_ids.len, ws.cs_shard_q.len,
                                ws.cs_shard_logits.len};
      if (Dispatch(kernels.pen_eval_tau, 64, 1, 1, sc, 4, bufs, offs, lens,
                   9, 1) != 0)
        return -1;
      if (ProfSyncFlush(&stg.pen_eval_tau) != 0) return -1;
    }

    // 3. Collect exact certified survivors ub >= max(shard_logits) + margin
    {
      const uint64_t sc[3] = {V, max_s, F32ToU64(cs_margin)};
      void* const bufs[6] = {ws_buf, ws_buf, ws_buf, ws_buf, ws_buf, ws_buf};
      const uint64_t offs[6] = {ws.logits.off,       ws.cs_shard_logits.off,
                                ws.cs_tau.off,       ws.cs_surv_cnt.off,
                                ws.cs_surv_ids.off,  ws.cs_overflow.off};
      const uint64_t lens[6] = {ws.logits.len,       ws.cs_shard_logits.len,
                                4ULL,                4ULL,
                                static_cast<uint64_t>(max_s) * 4ULL, 4ULL};
      if (Dispatch(kernels.pen_collect, 64, 1, 1, sc, 3, bufs, offs, lens,
                   6, 1) != 0)
        return -1;
      if (ProfSyncFlush(&stg.pen_collect) != 0) return -1;
    }

    // 4. Phase B 12-way exact dot on all collected survivors
    {
      const uint64_t sc[4] = {V, K, pen_res_words_count, max_s};
      void* const bufs[9] = {ws_buf,  pen_buf, pen_buf, pen_buf, pen_buf,
                             pen_buf, ws_buf,  ws_buf,  ws_buf};
      const uint64_t offs[9] = {ws.x_norm.off,     pen_q4_nib_off,
                                pen_q4_scale_off,  pen_row_off_off,
                                pen_chunk_len_off, pen_res_words_off,
                                ws.cs_surv_ids.off, ws.cs_surv_cnt.off,
                                ws.cs_surv_logits.off};
      const uint64_t lens[9] = {ws.x_norm.len,     pen_q4_nib_len,
                                pen_q4_scale_len,  pen_row_off_len,
                                pen_chunk_len_len, pen_res_words_len,
                                static_cast<uint64_t>(max_s) * 4ULL, 4ULL,
                                static_cast<uint64_t>(max_s) * 4ULL};
      const uint32_t eval_wgs = std::min<uint32_t>((max_s + 3u) / 4u, 1024u);
      if (Dispatch(kernels.pen_eval_ids, eval_wgs, 1, 1, sc, 4, bufs, offs,
                   lens, 9, 1) != 0)
        return -1;
      if (ProfSyncFlush(&stg.pen_eval_ids) != 0) return -1;
    }

    if (mode == NC16_DECODE_GREEDY_CS) {
      // 5. Overflow-safe Phase B scan (instant no-op when overflow == 0!)
      {
        const uint64_t sc[3] = {V, K, pen_res_words_count};
        void* const bufs[11] = {ws_buf,  pen_buf, pen_buf, pen_buf,
                                pen_buf, pen_buf, ws_buf,  ws_buf,
                                ws_buf,  ws_buf,  ws_buf};
        const uint64_t offs[11] = {
            ws.x_norm.off,     pen_q4_nib_off,    pen_q4_scale_off,
            pen_row_off_off,   pen_chunk_len_off, pen_res_words_off,
            ws.logits.off,     ws.cs_tau.off,     ws.cs_overflow.off,
            ws.pen_fb_ids.off, ws.pen_fb_logits.off};
        const uint64_t lens[11] = {
            ws.x_norm.len,     pen_q4_nib_len,    pen_q4_scale_len,
            pen_row_off_len,   pen_chunk_len_len, pen_res_words_len,
            ws.logits.len,     4ULL,              4ULL,
            static_cast<uint64_t>(n_sh) * 4ULL,
            static_cast<uint64_t>(n_sh) * 4ULL};
        if (Dispatch(kernels.pen_fallback_scan, n_sh, 1, 1, sc, 3, bufs, offs,
                     lens, 11, 1) != 0)
          return -1;
        if (ProfSyncFlush(&stg.pen_fallback) != 0) return -1;
      }
      // 6. Deterministic lowest-ID argmax -> pen_out_id[0], pen_out_logit[0]
      {
        const uint64_t sc[3] = {V, max_s, n_sh};
        void* const bufs[8] = {ws_buf, ws_buf, ws_buf, ws_buf,
                               ws_buf, ws_buf, ws_buf, ws_buf};
        const uint64_t offs[8] = {ws.cs_surv_cnt.off,   ws.cs_overflow.off,
                                  ws.cs_surv_ids.off,   ws.cs_surv_logits.off,
                                  ws.pen_fb_ids.off,    ws.pen_fb_logits.off,
                                  ws.pen_out_id.off,    ws.pen_out_logit.off};
        const uint64_t lens[8] = {4ULL,
                                  4ULL,
                                  static_cast<uint64_t>(max_s) * 4ULL,
                                  static_cast<uint64_t>(max_s) * 4ULL,
                                  static_cast<uint64_t>(n_sh) * 4ULL,
                                  static_cast<uint64_t>(n_sh) * 4ULL,
                                  4ULL,
                                  4ULL};
        if (Dispatch(kernels.pen_argmax, 1, 1, 1, sc, 3, bufs, offs, lens,
                     8, 1) != 0)
          return -1;
        return ProfSyncFlush(&stg.pen_argmax);
      }
    }
    return 0;
  }

  const bool want_cs =
      (mode == NC16_DECODE_GREEDY_CS || mode == NC16_DECODE_SHORTLIST_CS) &&
      cs_ready && output_weight.s1_len > 0 && kernels.lmh_cs_screen &&
      kernels.lmh_cs_eval_tau && kernels.lmh_cs_collect &&
      kernels.lmh_cs_tans_eval_ids;

  if (!want_cs) {
    if (output_weight.s1_len > 0) {
      return DispatchDenseLinear(output_weight, ws.x_norm, ws.logits, 0, 1);
    }
    // output.weight excluded from dense_buf (Penumbra zero-dup mode):
    // full logits will be computed right after the batch wait!
    return 0;
  }

  *out_used_cs = true;
  const uint32_t V = output_weight.n_out;
  const uint32_t K = output_weight.k_in;
  const uint64_t stream_words = output_weight.s1_len / 4ULL;
  const uint64_t lut_off = lut_offs[output_weight.table_id];

  // Stage 1: Fused prep + Q4_G128 Cauchy-Schwarz screen (ub shares ws.logits!)
  {
    const uint64_t sc[2] = {V, K};
    void* const bufs[9] = {ws_buf, cs_buf, cs_buf, cs_buf, ws_buf,
                           ws_buf, ws_buf, ws_buf, ws_buf};
    const uint64_t offs[9] = {
        ws.x_norm.off,     cs_q4_nib_off,     cs_q4_scale_off,
        cs_rad_off,        ws.logits.off,     ws.cs_shard_ids.off,
        ws.cs_shard_q.off, ws.cs_surv_cnt.off, ws.cs_overflow.off};
    const uint64_t lens[9] = {
        ws.x_norm.len,     cs_q4_nib_len,     cs_q4_scale_len,
        cs_rad_len,        ws.logits.len,     ws.cs_shard_ids.len,
        ws.cs_shard_q.len, ws.cs_surv_cnt.len, ws.cs_overflow.len};
    if (Dispatch(kernels.lmh_cs_screen, cs_n_shards, 1, 1, sc, 2, bufs, offs,
                 lens, 9, 1) != 0)
      return -1;
  }

  // Stage 2: 1-WG exact tANS-BF16 eval of <=64 shard winners + tau = max + margin
  {
    const uint64_t sc[5] = {V, K, stream_words, cs_n_shards,
                            F32ToU64(cs_margin)};
    void* const bufs[9] = {ws_buf,    dense_buf, dense_buf,
                           dense_buf, dense_buf, ws_buf,
                           ws_buf,    ws_buf,    ws_buf};
    const uint64_t offs[9] = {
        ws.x_norm.off,          lut_off,
        output_weight.s0_off,   output_weight.s1_off,
        output_weight.s2_off,   ws.cs_shard_ids.off,
        ws.cs_shard_q.off,      ws.cs_shard_logits.off,
        ws.cs_tau.off};
    const uint64_t lens[9] = {
        ws.x_norm.len,          4096ULL,
        output_weight.s0_len,   output_weight.s1_len,
        output_weight.s2_len,   ws.cs_shard_ids.len,
        ws.cs_shard_q.len,      ws.cs_shard_logits.len,
        ws.cs_tau.len};
    if (Dispatch(kernels.lmh_cs_eval_tau, 1, 1, 1, sc, 5, bufs, offs, lens, 9,
                 1) != 0)
      return -1;
  }

  // Stage 3: Collect certified survivors ub[r] >= tau
  {
    const uint64_t sc[2] = {V, cs_max_surv};
    void* const bufs[5] = {ws_buf, ws_buf, ws_buf, ws_buf, ws_buf};
    const uint64_t offs[5] = {ws.logits.off, ws.cs_tau.off,
                              ws.cs_surv_cnt.off, ws.cs_surv_ids.off,
                              ws.cs_overflow.off};
    const uint64_t lens[5] = {ws.logits.len, ws.cs_tau.len,
                              ws.cs_surv_cnt.len, ws.cs_surv_ids.len,
                              ws.cs_overflow.len};
    if (Dispatch(kernels.lmh_cs_collect, 64, 1, 1, sc, 2, bufs, offs, lens, 5,
                 1) != 0)
      return -1;
  }

  // Stage 4: Exact 4-way wave64 tANS-BF16 evaluation on surviving shortlist
  {
    const uint32_t gx = (cs_max_surv + 63u) / 64u;
    const uint64_t sc[4] = {V, K, stream_words, cs_max_surv};
    void* const bufs[8] = {ws_buf,    dense_buf, dense_buf, dense_buf,
                           dense_buf, ws_buf,    ws_buf,    ws_buf};
    const uint64_t offs[8] = {ws.x_norm.off,          lut_off,
                              output_weight.s0_off,   output_weight.s1_off,
                              output_weight.s2_off,   ws.cs_surv_ids.off,
                              ws.cs_surv_cnt.off,     ws.cs_surv_logits.off};
    const uint64_t lens[8] = {ws.x_norm.len,          4096ULL,
                              output_weight.s0_len,   output_weight.s1_len,
                              output_weight.s2_len,   ws.cs_surv_ids.len,
                              ws.cs_surv_cnt.len,     ws.cs_surv_logits.len};
    return Dispatch(kernels.lmh_cs_tans_eval_ids, gx, 1, 1, sc, 4, bufs, offs,
                    lens, 8, 1);
  }
}

bool DecodeContext::CanPrelaunchMoeMixerShared(uint32_t b_idx, int32_t token_pos) const {
  if (ProfActive() || b_idx >= blocks.size()) return false;
  const auto& b = blocks[b_idx];
  if (UseK1FastPath()) {
    if (!k1_prelaunch_mixer || b_idx >= k1_blocks.size()) return false;
    if (b.ltype == NC16_BLOCK_SHORTCUT_MOE_GDP) return true;
    if (b.ltype == NC16_BLOCK_SHORTCUT_MOE_ATTN &&
        token_pos < static_cast<int32_t>(dsa_topk) &&
        token_pos < static_cast<int32_t>(max_hot_kv_tokens) &&
        kernels.dsa_kv_append_bf16 != nullptr) {
      return true;
    }
    return false;
  }
  if (b.ltype == NC16_BLOCK_SHORTCUT_MOE_GDP) return true;
  if (b.ltype == NC16_BLOCK_SHORTCUT_MOE_ATTN &&
      token_pos < static_cast<int32_t>(dsa_topk)) {
    return true;
  }
  return false;
}

int DecodeContext::PrelaunchMoeMixerShared(uint32_t b_idx, int32_t token_pos) {
  const auto& b = blocks[b_idx];
  if (nc16_hal_batch_begin(hal) != 0) {
    SetDecodeError(std::string("batch_begin (CB-MS) failed: ") +
                   nc16_hal_last_error());
    return -1;
  }
  if (DispatchReadStreamsRmsNorm(b.attn_read_logit, b.attn_norm_w, ws.x_norm,
                                 1) != 0)
    return -1;
  if (MaybeCaptureTap(TapSlotForSubIdx(b.sub_idx), 1) != 0) return -1;
  if (!ProfDisableK1() && UseK1FastPath() && b_idx < k1_blocks.size()) {
    const auto& k1b = k1_blocks[b_idx];
    if (b.ltype == NC16_BLOCK_SHORTCUT_MOE_GDP) {
      if (k1_shk2_ready && k1b.gdp_shk2.valid && kernels.sfc_bf16_shk2_gemv) {
        if (DispatchK1Shk2(k1b.gdp_shk2, ws.x_norm, ws.k1_gdp_multi_y, 0,
                           1) != 0)
          return -1;
      } else {
        if (DispatchK1Multi(k1b.gdp_multi, ws.x_norm, ws.k1_gdp_multi_y, 1) !=
            0)
          return -1;
      }
      const uint64_t mb = ws.k1_gdp_multi_y.off;
      if (DispatchGdpStepBuffers(b, mb + 0ULL, mb + 6144ULL, mb + 24576ULL,
                                 mb + 61440ULL, mb + 73728ULL, mb + 74240ULL,
                                 1, false) != 0)
        return -1;
      if (DispatchK1KsplitOnly(b.gdp_wo, k1b.gdp_wo_ks, ws.gdp_y,
                               ws.k1_ks_partial, 1) != 0)
        return -1;
      if (DispatchK1Combine(b.gdp_wo.n_out, k1b.gdp_wo_ks.ks, /*mode=2*/ 2,
                            ws.k1_ks_partial, ws.upd, b.attn_write_logit,
                            b.attn_ret_logit, ws.upd, 1) != 0)
        return -1;
    } else {
      if (DispatchK1Multi(k1b.dsa_multi, ws.x_norm, ws.k1_dsa_multi_y, 1) !=
          0)
        return -1;
      const uint64_t q_off = ws.k1_dsa_multi_y.off + 0ULL;
      const uint64_t k_off = ws.k1_dsa_multi_y.off + 4096ULL * 4ULL;
      const uint64_t v_off = ws.k1_dsa_multi_y.off + 4352ULL * 4ULL;
      const int32_t dsa_idx = b.dsa_idx;
      const uint32_t n_total = static_cast<uint32_t>(token_pos + 1);
      const uint64_t hk_off = DsaHotKOff(dsa_idx);
      const uint64_t hv_off = DsaHotVOff(dsa_idx);
      const uint64_t layer_bytes = DsaLayerBytes();
      const uint64_t app_sc[2] = {static_cast<uint64_t>(token_pos),
                                  static_cast<uint64_t>(max_hot_kv_tokens)};
      void* const app_bufs[4] = {ws_buf, ws_buf, dsa_hot_kv_buf,
                                 dsa_hot_kv_buf};
      const uint64_t app_offs[4] = {k_off, v_off, hk_off, hv_off};
      const uint64_t app_lens[4] = {ws.dsa_k.len, ws.dsa_v.len, layer_bytes,
                                    layer_bytes};
      if (Dispatch(kernels.dsa_kv_append_bf16, 1, 1, 1, app_sc, 2, app_bufs,
                   app_offs, app_lens, 4, 1) != 0)
        return -1;
      if (DispatchDsaDecodeCore(n_total, q_off, dsa_hot_kv_buf, hk_off,
                                hv_off, 1) != 0)
        return -1;
      pending_dsa_kv.push_back({dsa_idx, token_pos, token_pos, 0u});
      if (DispatchK1KsplitOnly(b.dsa_wo, k1b.dsa_wo_ks, ws.dsa_o,
                               ws.k1_ks_partial, 1) != 0)
        return -1;
      if (DispatchK1Combine(b.dsa_wo.n_out, k1b.dsa_wo_ks.ks, /*mode=2*/ 2,
                            ws.k1_ks_partial, ws.upd, b.attn_write_logit,
                            b.attn_ret_logit, ws.upd, 1) != 0)
        return -1;
    }
    // In K1 prelaunch-mixer mode, launch ONLY Mixer (NOT Shared) so GPU runs
    // Mixer with 0 bubble during WaitSignal + cpu_route + uring demand submit,
    // while Batch 1 still overlaps hit e8m0 + w1 + w2 with Shared Experts!
    if (!k1_prelaunch_mixer) {
      if (RecordSharedExperts(b_idx, b) != 0) return -1;
    }
    uint64_t ms_sig = 0;
    return SubmitAsync(&ms_sig, /*device_only=*/true);
  }
  if (b.ltype == NC16_BLOCK_SHORTCUT_MOE_GDP) {
    if (DispatchGdpMixer(b, ws.x_norm, ws.upd) != 0) return -1;
  } else {
    if (DispatchDsaMixer(b, token_pos, ws.x_norm, ws.upd) != 0) return -1;
  }
  if (DispatchWriteStreams(b.attn_write_logit, b.attn_ret_logit, 1) != 0)
    return -1;
  if (RecordSharedExperts(b_idx, b) != 0) return -1;
  uint64_t ms_sig = 0;
  return SubmitAsync(&ms_sig, /*device_only=*/true);
}

int DecodeContext::RunMoeBodyAndChainTail(uint32_t b_idx, int32_t token_pos,
                           int32_t abliterate, bool chain_tail, int32_t mode,
                           float cs_margin, uint32_t* out_next_moe_idx,
                           bool* out_used_cs, bool* out_used_pen,
                           uint64_t* out_sig,
                           bool ms_prelaunched,
                           bool* out_next_ms_prelaunched) {
  if (out_next_ms_prelaunched) *out_next_ms_prelaunched = false;
  if (ready_first_moe) rf_tracker.Reset();
  const auto& b = blocks[b_idx];
  // v6 HUF_PAIR MoE: reset the compacted physical-slot allocator per layer so
  // hit/miss subsets of this token get fresh disjoint staging regions.
  cur_moe_is_v6 = false;
  v6_next_slot = 0;
  v6_last_count = 0;
  const uint64_t t_route0 = NowUs();

  // 1. Compute exact router top-10 FIRST (2 KiB WC read) so we can launch
  //    O_DIRECT demand misses BEFORE copying h_lat or running rls->PredictLayer!
  float r_logits_loc[512];
  std::memcpy(r_logits_loc, WsF32(ws.router_logits),
              static_cast<size_t>(n_experts) * sizeof(float));
  const uint32_t moe_idx = static_cast<uint32_t>(b.moe_idx);
  const float* r_bias =
      (cached_router_biases.size() >=
       static_cast<size_t>(moe_idx + 1u) * n_experts)
          ? (cached_router_biases.data() +
             static_cast<size_t>(moe_idx) * n_experts)
          : reinterpret_cast<const float*>(param_f32_host +
                                           b.moe_router_biases.off);

  float scores[512];
  float keys[512];
  int32_t order[512];
  for (uint32_t e = 0; e < n_experts; ++e) {
    float x = r_logits_loc[e];
    if (x > 60.0f) x = 60.0f;
    if (x < -60.0f) x = -60.0f;
    const float s = 1.0f / (1.0f + expf(-x));
    scores[e] = s;
    keys[e] = s + r_bias[e];
    order[e] = static_cast<int32_t>(e);
  }
  // Exact top-10 with lower-index tie-break (matches np.argsort(-keys, kind="mergesort")[:10])
  std::partial_sort(order, order + topk, order + n_experts,
                    [&keys](int32_t a, int32_t b_id) {
                      if (keys[a] != keys[b_id]) return keys[a] > keys[b_id];
                      return a < b_id;
                    });

  int32_t top10[16];
  float sum_s = 0.0f;
  for (uint32_t k = 0; k < topk; ++k) {
    top10[k] = order[k];
    sum_s += scores[top10[k]];
  }
  float* top_w = WsF32(ws.top_w);
  const float inv_sum = (sum_s > 0.0f) ? (route_scale / sum_s) : 0.0f;
  for (uint32_t k = 0; k < topk; ++k) {
    top_w[k] = scores[top10[k]] * inv_sum;
  }

  // 2. Reap any already-completed SpecPrefetch CQEs (0 syscalls when none pending!)
  const uint32_t gantt_inf0 = uring->InFlight();
  uint32_t gantt_reaped0 = 0;
  if (enable_spec_prefetch && uring->InFlight() > 0) {
    uring_comps_scratch.clear();
    (void)uring->ReapReadyCompletions(&uring_comps_scratch);
    gantt_reaped0 = static_cast<uint32_t>(uring_comps_scratch.size());
    ProcessCqeCompletions(uring_comps_scratch);
  }
  const uint32_t gantt_inf1 = uring->InFlight();
  uint32_t gantt_pf_rdy = 0, gantt_pf_inf = 0;

  // 2b. Early Demand Launch: fire O_DIRECT reads for cold misses that can grab
  //     a free slot RIGHT NOW (~55 us earlier!) BEFORE h_lat copy, PredictLayer,
  //     and cache->Access run. 100% bit-exact & identical cache eviction order!
  int32_t early_slot[16];
  uint64_t early_tag[16];
  bool early_done[16];
  for (uint32_t k = 0; k < 16u; ++k) {
    early_slot[k] = -1;
    early_tag[k] = 0;
    early_done[k] = false;
  }
  uint32_t early_dem_sub = 0;
  if (early_demand_submit && slab_direct_io_safe && !h1c_window) {
    uring_reqs_scratch.clear();
    for (uint32_t sk = 0; sk < topk; ++sk) {
      const int32_t eid = top10[sk];
      const int32_t iid = expert_map[static_cast<size_t>(moe_idx) * n_experts +
                                     static_cast<size_t>(eid)];
      if (iid < 0 || item_to_slot[static_cast<size_t>(iid)] >= 0) continue;
      // Skip if already in active_prefetches (submitted); will adopt below!
      bool pf_sub_hit = false;
      if (enable_spec_prefetch &&
          static_cast<size_t>(iid) < prefetch_item_mask.size() &&
          prefetch_item_mask[static_cast<size_t>(iid)] != 0u) {
        for (const auto& ap : active_prefetches) {
          if (!ap.abandoned && ap.submitted && ap.item_id == iid) {
            pf_sub_hit = true;
            break;
          }
        }
      }
      if (pf_sub_hit) continue;
      const auto& ed = expert_toc[static_cast<size_t>(iid)];
      const int32_t ss = AllocFreeSlot(ItemClass(iid), ed.slab_bytes);
      if (ss < 0) continue;  // Will use normal EvictForArenaSlot path below.
      const uint64_t tag = next_io_tag++;
      early_slot[sk] = ss;
      early_tag[sk] = tag;
      nc16::SlabReadRequest req;
      req.file_offset = ed.file_offset;
      req.length = ed.slab_bytes;
      req.dst = static_cast<void*>(slab_pool_host + SlotBaseOff(ss));
      req.user_tag = tag;
      req.is_prefetch = false;
      uring_reqs_scratch.push_back(req);
    }
    if (!uring_reqs_scratch.empty()) {
      if (uring_reqs_scratch.size() > 1u) {
        std::sort(uring_reqs_scratch.begin(), uring_reqs_scratch.end(),
                  [](const nc16::SlabReadRequest& a,
                     const nc16::SlabReadRequest& b) {
                    return a.file_offset < b.file_offset;
                  });
      }
      early_dem_sub = static_cast<uint32_t>(uring_reqs_scratch.size());
      perf.zero_copy_slab_reads += early_dem_sub;
      uring_comps_scratch.clear();
      int rc = uring->SubmitAsync(uring_reqs_scratch, &uring_comps_scratch);
      if (rc != 0) {
        for (uint32_t sk = 0; sk < topk; ++sk) {
          if (early_slot[sk] >= 0) ReturnFreeSlot(early_slot[sk]);
        }
        SetDecodeError("uring->SubmitAsync (early demand) failed rc=" +
                       std::to_string(rc));
        return -1;
      }
      ProcessCqeCompletions(uring_comps_scratch);
      for (const auto& comp : uring_comps_scratch) {
        for (uint32_t sk = 0; sk < topk; ++sk) {
          if (early_slot[sk] >= 0 && early_tag[sk] == comp.user_tag) {
            early_done[sk] = true;
          }
        }
      }
    }
  }

  // Copy h_lat[768] (already BF16-rounded on GPU when K1 mode=4) into L1 stack!
  float h_lat_loc[768];
  float* h_lat_gpu = WsF32(ws.h_lat);
  std::memcpy(h_lat_loc, h_lat_gpu,
              static_cast<size_t>(expert_latent_dim) * sizeof(float));
  const bool k1_already_bf16 =
      !ProfDisableK1() && UseK1FastPath() && b_idx < k1_blocks.size() &&
      k1_blocks[b_idx].moe_down_ks.valid && ws.k1_ks_partial2.len > 0;
  if (!k1_already_bf16) {
    for (uint32_t i = 0; i < expert_latent_dim; ++i) {
      h_lat_loc[i] = Bf16RoundF32(h_lat_loc[i]);
    }
    std::memcpy(h_lat_gpu, h_lat_loc,
                static_cast<size_t>(expert_latent_dim) * sizeof(float));
  }
  // 0-FLOP tap capture: mirror this layer's top-k expert IDs into the
  // persistent host router mirror (normal pipelined path; the warm 1-CB
  // path already logs them GPU-side at gpu_route_log_off).
  if (tap_capture_enabled && moe_idx < 28u) {
    for (uint32_t k = 0; k < topk && k < 16u; ++k) {
      tap_router_host[moe_idx][k] = top10[k];
    }
    std::memcpy(tap_h_lat_host[moe_idx], h_lat_loc,
                static_cast<size_t>(expert_latent_dim) * sizeof(float));
  }
  // Prefill-histogram warm seeding (NC16_WARM_SEED, default 1): accumulate
  // this layer's router top-k activation counts host-side.
  if (warm_seed_hist_enabled && moe_idx < 28u &&
      warm_seed_counts.size() >=
          static_cast<size_t>(moe_idx + 1u) * n_experts) {
    for (uint32_t k = 0; k < topk && k < 16u; ++k) {
      const int32_t eid = top10[k];
      if (eid >= 0 && static_cast<uint32_t>(eid) < n_experts) {
        warm_seed_counts[static_cast<size_t>(moe_idx) * n_experts +
                         static_cast<uint32_t>(eid)]++;
      }
    }
    if (moe_idx == 0u) warm_seed_tokens++;
  }

  // 3. RLS prediction + UnifiedExpertCache access + O(1) slot allocation
  //    Uses strictly monotonic global_cache_tok (NEVER resets to 0 on new
  //    prompt!) and pins all active layer slots against intra-layer eviction!
  rls->PredictLayer(moe_idx, h_lat_loc,
                    pred_all_buf.data() + static_cast<size_t>(moe_idx) * n_experts);
  // H1c: in-window the cache token/pred state is deferred to verify_commit
  // (polluted accesses never score against it); outside windows unchanged.
  if (!h1c_window) {
    if (moe_idx == 0) {
      cache->BeginToken(global_cache_tok, pred_all_buf.data());
    } else {
      cache->UpdateLayerPreds(static_cast<int32_t>(moe_idx), pred_all_buf.data());
    }
  }

  SlotDispatchInfo hit_slots[16];
  MissReqInfo miss_reqs[16];
  uint32_t n_hit = 0;
  uint32_t n_miss = 0;
  int32_t pinned_slots[16];
  uint32_t n_pinned = 0;
  int32_t layer_prot_iids[16];
  uint32_t n_layer_prot = 0;
  auto is_pinned = [&](int32_t s) -> bool {
    for (uint32_t p = 0; p < n_pinned; ++p) {
      if (pinned_slots[p] == s) return true;
    }
    return false;
  };

  for (uint32_t sk = 0; sk < topk; ++sk) {
    const int32_t eid = top10[sk];
    const int32_t iid = expert_map[static_cast<size_t>(moe_idx) * n_experts +
                                   static_cast<size_t>(eid)];
    // Check if SpecPrefetch already loaded (or started loading!) this expert!
    int32_t pf_idx = -1;
    if (enable_spec_prefetch && iid >= 0 &&
        static_cast<size_t>(iid) < prefetch_item_mask.size() &&
        prefetch_item_mask[static_cast<size_t>(iid)] != 0u) {
      for (size_t pi = 0; pi < active_prefetches.size(); ++pi) {
        if (!active_prefetches[pi].abandoned &&
            active_prefetches[pi].item_id == iid) {
          pf_idx = static_cast<int32_t>(pi);
          break;
        }
      }
    }

    evicted_scratch.clear();
    // H1c zero-admit: inside a verify window the access is polluted (no
    // logical admission / EMA / eviction); the hit decision then follows
    // PHYSICAL residency because logical admission is deferred to
    // verify_commit. Outside windows this is exactly the baseline call.
    const auto cres = cache->Access(iid, &evicted_scratch, h1c_window);
    // Protect this layer's active/in-flight item from intra-layer eviction.
    MarkCacheProtected(iid, 1u);
    if (n_layer_prot < 16u) layer_prot_iids[n_layer_prot++] = iid;
    H1cRecordAccess(iid);
    for (int32_t ev_id : evicted_scratch) {
      if (ev_id >= 0 && static_cast<size_t>(ev_id) < item_to_slot.size()) {
        int32_t old_s = item_to_slot[ev_id];
        if (old_s >= 0) {
          item_to_slot[ev_id] = -1;
          SyncGpuSlotEntry(ev_id, -1, nullptr);
          if (is_pinned(old_s)) {
            deferred_free_slots.push_back(old_s);
          } else {
            ReturnFreeSlot(old_s);
          }
        }
      }
    }
    // H1c: in-window the hit decision follows physical residency (logical
    // admission is deferred to verify_commit); outside windows unchanged.
    if ((cres.hit || h1c_window) && item_to_slot[iid] >= 0) {
      if (pf_idx >= 0) {
        // Item became resident already; release redundant prefetch entry cleanly
        auto& pf = active_prefetches[static_cast<size_t>(pf_idx)];
        SetPrefetchMask(iid, 0u);
        if (!pf.submitted) {
          spec_staged_cancelled_zero_io++;
          active_prefetches[static_cast<size_t>(pf_idx)] = active_prefetches.back();
          active_prefetches.pop_back();
        } else if (pf.ready) {
          ReturnFreeSlot(pf.slab_slot);
          active_prefetches[static_cast<size_t>(pf_idx)] = active_prefetches.back();
          active_prefetches.pop_back();
        } else {
          pf.abandoned = true;
        }
      }
      const int32_t ss = item_to_slot[iid];
      pinned_slots[n_pinned++] = ss;
      hit_slots[n_hit++] = {static_cast<int32_t>(sk), ss, iid,
                            slot_hdrs[static_cast<size_t>(ss)]};
    } else if (pf_idx >= 0 &&
               active_prefetches[static_cast<size_t>(pf_idx)].submitted) {
      // SpecPrefetch HIT! Adopt its already-allocated slab_slot (0 copy!)
      const PrefetchEntry pf = active_prefetches[static_cast<size_t>(pf_idx)];
      active_prefetches[static_cast<size_t>(pf_idx)] = active_prefetches.back();
      active_prefetches.pop_back();
      SetPrefetchMask(iid, 0u);

      // If iid somehow still held an old slot, return it cleanly.
      if (item_to_slot[iid] >= 0 && item_to_slot[iid] != pf.slab_slot) {
        ReturnFreeSlot(item_to_slot[iid]);
      }
      item_to_slot[iid] = pf.slab_slot;
      pinned_slots[n_pinned++] = pf.slab_slot;

      if (pf.ready) {
        perf.spec_prefetch_hits_ready++;
        gantt_pf_rdy++;
        const uint8_t* dst_slot = slab_pool_host + SlotBaseOff(pf.slab_slot);
        nc16_expert_slab_hdr_t sh;
        std::memcpy(&sh, dst_slot, sizeof(sh));
        if (sh.magic != NC16_SLAB_MAGIC) {
          SetDecodeError("corrupt prefetched expert slab magic");
          return -1;
        }
        slot_hdrs[static_cast<size_t>(pf.slab_slot)] = sh;
        SyncGpuSlotEntry(iid, pf.slab_slot, &sh);
        hit_slots[n_hit++] = {static_cast<int32_t>(sk), pf.slab_slot, iid, sh};
      } else {
        SyncGpuSlotEntry(iid, -1, nullptr);
        perf.spec_prefetch_hits_inflight++;
        gantt_pf_inf++;
        const auto& ed = expert_toc[static_cast<size_t>(iid)];
        miss_reqs[n_miss++] = {static_cast<int32_t>(sk), pf.slab_slot, iid,
                               ed.file_offset, ed.slab_bytes, pf.tag, true};
      }
    } else {
      // If item was staged in userspace queue (not yet submitted), drop staged entry!
      if (pf_idx >= 0 &&
          !active_prefetches[static_cast<size_t>(pf_idx)].submitted) {
        SetPrefetchMask(iid, 0u);
        active_prefetches[static_cast<size_t>(pf_idx)] = active_prefetches.back();
        active_prefetches.pop_back();
        spec_staged_cancelled_zero_io++;
      }
      if (early_slot[sk] >= 0) {
        // Adopt the already-submitted early demand read (0 extra I/O!)
        const int32_t ss = early_slot[sk];
        if (item_to_slot[iid] >= 0 && item_to_slot[iid] != ss) {
          ReturnFreeSlot(item_to_slot[iid]);
        }
        item_to_slot[iid] = ss;
        pinned_slots[n_pinned++] = ss;
        const auto& ed = expert_toc[static_cast<size_t>(iid)];
        miss_reqs[n_miss++] = {static_cast<int32_t>(sk), ss, iid,
                               ed.file_offset, ed.slab_bytes, early_tag[sk],
                               /*already_submitted=*/true};
      } else {
        int32_t ss = item_to_slot[iid];
        if (ss < 0) {
          const uint8_t cls = ItemClass(iid);
          const uint64_t sb = expert_toc[static_cast<size_t>(iid)].slab_bytes;
          ss = EvictForArenaSlot(cls, sb, pinned_slots, n_pinned);
          if (ss < 0 && h1c_window) {
            evicted_scratch.clear();
            (void)cache->Access(iid, &evicted_scratch);
            ReleaseEvictedItems(evicted_scratch);
            ss = AllocFreeSlot(cls, sb);
          }
          if (ss < 0) {
            SetDecodeError("slab slot pool exhausted without eviction");
            return -1;
          }
          item_to_slot[iid] = ss;
          H1cRecordNewSlot(iid, ss);
        }
        pinned_slots[n_pinned++] = ss;
        const auto& ed = expert_toc[static_cast<size_t>(iid)];
        miss_reqs[n_miss++] = {static_cast<int32_t>(sk), ss, iid,
                               ed.file_offset, ed.slab_bytes, next_io_tag++,
                               false};
      }
    }
  }

  // Keep layer_prot_iids protected across all PumpStagedPrefetches calls in
  // this layer (initial submit, ReadyFirstWaitDemand backfill, post-wait refill)
  // so no active hit or in-flight miss slot can ever be evicted mid-layer.
  struct LayerProtGuard {
    DecodeContext* self;
    const int32_t* iids;
    uint32_t n;
    ~LayerProtGuard() { self->ClearCacheProtection(iids, n); }
  } layer_prot_guard{this, layer_prot_iids, n_layer_prot};

  // Update online TokenExpertTable + L-1 -> L CoActTable causally!
  // H1c: suppressed inside verify windows (speculative state pollution).
  if (enable_spec_prefetch && !h1c_window) {
    ObserveTokenEarlyAndCoAct(moe_idx, top10, topk);
    // Release any unused prefetches for layers <= moe_idx (0-I/O cancel if staged!)
    ReleaseStalePrefetches(static_cast<int32_t>(moe_idx));
  }

  const uint64_t t_route1 = NowUs();
  perf.cpu_route_us += (t_route1 - t_route0);

  // 4. Fire batched O_DIRECT io_uring reads for demand misses PLUS L+1/L+2 SpecPrefetch!
  uint64_t demand_tags[16];
  uint32_t n_demand_tags = 0;
  uring_reqs_scratch.clear();
  if (n_miss > 0) {
    if (!slab_direct_io_safe) {
      if (fallback_bounce.NumSlots() < n_miss ||
          fallback_bounce.SlotBytes() < slab_slot_bytes) {
        if (!fallback_bounce.Allocate(std::max<uint32_t>(12u, n_miss),
                                      slab_slot_bytes)) {
          SetDecodeError("fallback bounce pool OOM");
          return -1;
        }
      }
    }
    uint32_t new_reads = 0;
    for (uint32_t i = 0; i < n_miss; ++i) {
      const auto& mr = miss_reqs[i];
      demand_tags[n_demand_tags++] = mr.io_tag;
      if (ready_first_moe) {
        rf_tracker.RegisterMiss(mr.io_tag, static_cast<uint32_t>(mr.slot_k),
                                static_cast<uint32_t>(mr.slab_slot));
        if (mr.slot_k >= 0 && mr.slot_k < 16 && early_done[mr.slot_k]) {
          rf_tracker.MarkCompleted(mr.io_tag);
        }
      }
      if (mr.already_submitted) continue;
      nc16::SlabReadRequest req;
      req.file_offset = mr.file_offset;
      req.length = mr.slab_bytes;
      req.dst = slab_direct_io_safe
                    ? static_cast<void*>(slab_pool_host +
                                         SlotBaseOff(mr.slab_slot))
                    : fallback_bounce.SlotPtr(i);
      req.user_tag = mr.io_tag;
      req.is_prefetch = false;
      uring_reqs_scratch.push_back(req);
      new_reads++;
    }
    if (slab_direct_io_safe) {
      perf.zero_copy_slab_reads += new_reads;
    } else {
      perf.bounce_slab_reads += new_reads;
    }
  }
  if (n_miss > 0) {
    consec_zero_miss_layers = 0;
  } else if (consec_zero_miss_layers < 1000000u) {
    consec_zero_miss_layers++;
  }
  // Append high-precision multi-layer speculative router(L+1..L+D) lookahead prefetches!
  // Priority-aware QD=4 backfill: demand misses are ALREADY first in uring_reqs_scratch;
  // when spec_backfill_qd is enabled, immediately backfill remaining NVMe slots up to
  // spec_hw_qd (4) so SN5000S never starves at QD=1..2 on 1-2 miss layers, while keeping
  // lower-priority L+2/L+3 candidates staged in userspace until WaitForTags completes!
  const uint32_t pending_dem_new = static_cast<uint32_t>(uring_reqs_scratch.size());
  const bool defer_spec = (n_miss > 0 && spec_defer_on_miss && !spec_backfill_qd);
  const bool defer_spec_behind_gpu =
      hide_spec_cpu && !ProfDisableK1() && UseK1FastPath() &&
      b_idx < k1_blocks.size() &&
      (n_hit == 0 || UseK1MoeBatched(hit_slots, n_hit));
  float spec_logits_copy[kSpecMaxDepth * 512];
  int32_t saved_spec_b_idx[kSpecMaxDepth] = {-1, -1, -1, -1};
  uint32_t saved_spec_cnt = 0;
  const bool have_spec_logits_copy =
      defer_spec_behind_gpu && n_miss == 0 && enable_spec_prefetch &&
      !h1c_window && chain_tail && spec_cand_count > 0 &&
      ws.k1_spec_router_logits.len >=
          static_cast<uint64_t>(spec_cand_count) * n_experts * sizeof(float);
  if (have_spec_logits_copy) {
    saved_spec_cnt = spec_cand_count;
    std::memcpy(saved_spec_b_idx, spec_cand_b_idx, sizeof(saved_spec_b_idx));
    std::memcpy(spec_logits_copy, WsF32(ws.k1_spec_router_logits),
                static_cast<size_t>(spec_cand_count) * n_experts * sizeof(float));
  }
  if (!defer_spec_behind_gpu) {
    if (enable_spec_prefetch && !h1c_window && chain_tail && spec_cand_count > 0) {
      IssueRouterLookaheadPrefetches(uring_reqs_scratch, pending_dem_new,
                                     /*stage_only=*/defer_spec);
    } else if (enable_spec_prefetch && !h1c_window && !defer_spec) {
      PumpStagedPrefetches(uring_reqs_scratch, pending_dem_new);
    }
  }
  if (!uring_reqs_scratch.empty()) {
    const uint64_t t_sub0 = NowUs();
    uring_comps_scratch.clear();
    int rc = uring->SubmitAsync(uring_reqs_scratch, &uring_comps_scratch);
    perf.uring_wait_us += (NowUs() - t_sub0);
    if (rc != 0) {
      SetDecodeError("uring->SubmitAsync failed rc=" + std::to_string(rc));
      return -1;
    }
    ProcessCqeCompletions(uring_comps_scratch);
  }
  uint32_t gantt_pf_sub =
      static_cast<uint32_t>(uring_reqs_scratch.size()) - pending_dem_new;
  const uint32_t gantt_inf_after_sub = uring->InFlight();
  const uint64_t t_after_sub = NowUs();
  if (gantt_cur && moe_idx < 28u) {
    auto& gl = gantt_cur->layers[moe_idx];
    gl.b_idx = static_cast<int32_t>(b_idx);
    gl.ltype = b.ltype;
    gl.n_hit = n_hit;
    gl.n_miss = n_miss;
    uint32_t mb = 0;
    for (uint32_t i = 0; i < n_miss; ++i) mb += miss_reqs[i].slab_bytes;
    gl.miss_bytes = mb;
    gl.pf_rdy_hit = gantt_pf_rdy;
    gl.pf_inf_hit = gantt_pf_inf;
    gl.inf_before_reap = gantt_inf0;
    gl.reaped_start = gantt_reaped0;
    gl.inf_after_reap = gantt_inf1;
    gl.dem_sub = pending_dem_new;
    gl.pf_sub = gantt_pf_sub;
    gl.inf_after_sub = gantt_inf_after_sub;
    uint32_t st_cnt = 0;
    for (const auto& ap : active_prefetches) {
      if (!ap.abandoned && !ap.submitted) st_cnt++;
    }
    gl.staged_cnt = st_cnt;
    gl.active_rdy_cnt = ReadyPrefetchCount();
    gl.free_slots_cnt = FreeSlotCount(0);
    gl.spec_cands = spec_cand_count;
    gl.t_route_1 = static_cast<uint32_t>(t_route1 - gantt_cur->t0_us);
    gl.t_sub_1 = static_cast<uint32_t>(t_after_sub - gantt_cur->t0_us);
  }

  // 5. GPU Batch 1 (overlapped with NVMe DMA!):
  //    When UseK1FastPath(), wave-fuse hit e8m0 + w1 + w2 with K1 Mixer + Shared!
  //    When k1_prelaunch_mixer && ms_prelaunched, Mixer already launched behind
  //    Step A, so Batch 1 overlaps hit e8m0 + w1 + w2 with Shared Experts!
  const bool use_k1 = !ProfDisableK1() && UseK1FastPath() && b_idx < k1_blocks.size();
  const bool k1_mixer_prelaunched = use_k1 && ms_prelaunched && k1_prelaunch_mixer;
  const bool use_k1_hit_moe =
      use_k1 && (!ms_prelaunched || k1_mixer_prelaunched) &&
      (n_hit == 0 || UseK1MoeBatched(hit_slots, n_hit));
  cur_moe_is_k1_batched = false;
  bool merge_already_done = false;

  if (use_k1_hit_moe) {
    // Zero h_act ONCE on host (~3 us for 160 KiB) so dead cols are 0.0 for both hits & misses!
    std::memset(ws_host + ws.h_act.off, 0,
                static_cast<size_t>(topk) * 4096ULL * sizeof(float));

    if (nc16_hal_batch_begin(hal) != 0) {
      SetDecodeError(std::string("batch_begin (Batch 1 K1) failed: ") +
                     nc16_hal_last_error());
      return -1;
    }
    const auto& k1b = k1_blocks[b_idx];
    bool hits_done_in_mixer = false;

    if (k1_mixer_prelaunched) {
      // Mixer already queued behind Step A (0 GPU bubble during cpu_route!).
      // Overlap hit e8m0_batch (barrier=0) with shared_norm (barrier=1 inside
      // RecordSharedExperts), then overlap hit w1/w2 with shared_w1/shared_w2!
      if (n_hit > 0) {
        if (DispatchK1E8m0Batch(hit_slots, n_hit, /*desc_rel_off=*/0ULL,
                                0) != 0)
          return -1;
      }
      if (RecordSharedExperts(b_idx, b, (n_hit > 0) ? hit_slots : nullptr,
                              n_hit) != 0)
        return -1;
    } else {
      // Stage 1: Mixer pre-norm
      if (DispatchReadStreamsRmsNorm(b.attn_read_logit, b.attn_norm_w,
                                     ws.x_norm, 1) != 0)
        return -1;
      if (MaybeCaptureTap(TapSlotForSubIdx(b.sub_idx), 1) != 0) return -1;
      if (ProfSyncFlush(&stg.streams_rw) != 0) return -1;
      // Stage 2: Overlap hit e8m0_batch (w1+w2 scales!) with 6-way GDP / 3-way DSA in_proj!
      if (n_hit > 0) {
        if (DispatchK1E8m0Batch(hit_slots, n_hit, /*desc_rel_off=*/0ULL,
                                ProfActive() ? 1 : 0) != 0)
          return -1;
        if (ProfSyncFlush(&stg.moe_e8m0_w1) != 0) return -1;
      }
      const bool wave_hits_in_mixer =
          k1_wave_fuse && !ProfActive() && n_hit > 0;
      if (b.ltype == NC16_BLOCK_SHORTCUT_MOE_GDP) {
        if (k1_shk2_ready && k1b.gdp_shk2.valid && kernels.sfc_bf16_shk2_gemv) {
          if (DispatchK1Shk2(k1b.gdp_shk2, ws.x_norm, ws.k1_gdp_multi_y, 0,
                             1) != 0)
            return -1;
        } else {
          if (DispatchK1Multi(k1b.gdp_multi, ws.x_norm, ws.k1_gdp_multi_y, 1) !=
              0)
            return -1;
        }
        if (ProfSyncFlush(&stg.gdp_wq) != 0) return -1;
        // Stage 3: Wave-fused hit w1_batch || gdp_step_fast (hides gdp_step!)
        if (wave_hits_in_mixer) {
          if (DispatchK1MoeW1Batch(hit_slots, n_hit, 0ULL, 0) != 0) return -1;
        }
        const uint64_t mb = ws.k1_gdp_multi_y.off;
        if (DispatchGdpStepBuffers(b, mb + 0ULL, mb + 6144ULL, mb + 24576ULL,
                                   mb + 61440ULL, mb + 73728ULL, mb + 74240ULL,
                                   1, false) != 0)
          return -1;
        if (ProfSyncFlush(&stg.gdp_step) != 0) return -1;
        // Stage 4: Wave-fused hit w2_batch || gdp_wo + hc_write_streams!
        if (wave_hits_in_mixer) {
          if (DispatchK1MoeW2Batch(hit_slots, n_hit, 0ULL, 0) != 0) return -1;
          hits_done_in_mixer = true;
        }
        if (DispatchK1KsplitOnly(b.gdp_wo, k1b.gdp_wo_ks, ws.gdp_y,
                                 ws.k1_ks_partial, 1) != 0)
          return -1;
        if (DispatchK1Combine(b.gdp_wo.n_out, k1b.gdp_wo_ks.ks, /*mode=2*/ 2,
                              ws.k1_ks_partial, ws.upd, b.attn_write_logit,
                              b.attn_ret_logit, ws.upd, 1) != 0)
          return -1;
        if (ProfSyncFlush(&stg.gdp_wo) != 0) return -1;
      } else {
        // DSA Mixer with 3-way multi QKV + coop attention + ks=4 wo+hc_write!
        if (DispatchK1Multi(k1b.dsa_multi, ws.x_norm, ws.k1_dsa_multi_y, 1) !=
            0)
          return -1;
        if (ProfSyncFlush(&stg.dsa_qkv) != 0) return -1;
        const uint64_t q_off = ws.k1_dsa_multi_y.off + 0ULL;
        const uint64_t k_off = ws.k1_dsa_multi_y.off + 4096ULL * 4ULL;
        const uint64_t v_off = ws.k1_dsa_multi_y.off + 4352ULL * 4ULL;
        const int32_t dsa_idx = b.dsa_idx;
        const uint32_t n_total = static_cast<uint32_t>(token_pos + 1);
        const uint64_t hk_off = DsaHotKOff(dsa_idx);
        const uint64_t hv_off = DsaHotVOff(dsa_idx);
        const uint64_t layer_bytes = DsaLayerBytes();

        if (n_total <= dsa_topk && n_total <= max_hot_kv_tokens &&
            kernels.dsa_kv_append_bf16 != nullptr) {
          const uint64_t app_sc[2] = {static_cast<uint64_t>(token_pos),
                                      static_cast<uint64_t>(max_hot_kv_tokens)};
          void* const app_bufs[4] = {ws_buf, ws_buf, dsa_hot_kv_buf,
                                     dsa_hot_kv_buf};
          const uint64_t app_offs[4] = {k_off, v_off, hk_off, hv_off};
          const uint64_t app_lens[4] = {ws.dsa_k.len, ws.dsa_v.len, layer_bytes,
                                        layer_bytes};
          if (Dispatch(kernels.dsa_kv_append_bf16, 1, 1, 1, app_sc, 2, app_bufs,
                       app_offs, app_lens, 4, 1) != 0)
            return -1;
          if (wave_hits_in_mixer) {
            if (DispatchK1MoeW1Batch(hit_slots, n_hit, 0ULL, 0) != 0) return -1;
          }
          if (DispatchDsaDecodeCore(n_total, q_off, dsa_hot_kv_buf, hk_off,
                                    hv_off, 1) != 0)
            return -1;
          pending_dsa_kv.push_back({dsa_idx, token_pos, token_pos, 0u});
          if (wave_hits_in_mixer) {
            if (DispatchK1MoeW2Batch(hit_slots, n_hit, 0ULL, 0) != 0) return -1;
            hits_done_in_mixer = true;
          }
        } else {
          // Long-context DSA (> dsa_topk): sync & gather KV (hit w1/w2 run in Stage 5!)
          uint64_t sig = 0;
          if (SubmitAsync(&sig) != 0) return -1;
          if (WaitSignal(sig) != 0) return -1;
          FlushPendingDsaKv();
          const float* k_raw = reinterpret_cast<const float*>(ws_host + k_off);
          const float* v_raw = reinterpret_cast<const float*>(ws_host + v_off);
          float k_new[256], v_new[256];
          for (int i = 0; i < 256; ++i) {
            k_new[i] = Bf16RoundF32(k_raw[i]);
            v_new[i] = Bf16RoundF32(v_raw[i]);
          }
          if (kv_pager) {
            uint8_t fp8[512];
            PackFp8E4M3Kv(k_new, v_new, fp8);
            kv_pager->AppendTokenKv(static_cast<uint32_t>(dsa_idx),
                                    static_cast<uint32_t>(token_pos), fp8);
          }
          const uint32_t slot_pos =
              static_cast<uint32_t>(token_pos) % max_hot_kv_tokens;
          const uint64_t layer_floats =
              static_cast<uint64_t>(max_hot_kv_tokens) * 256ULL;
          float* hot_k_layer =
              dsa_hot_kv_host + (static_cast<uint64_t>(dsa_idx) * 2ULL) * layer_floats;
          float* hot_v_layer =
              dsa_hot_kv_host + (static_cast<uint64_t>(dsa_idx) * 2ULL + 1ULL) * layer_floats;
          std::memcpy(hot_k_layer + static_cast<uint64_t>(slot_pos) * 256ULL,
                      k_new, 256 * sizeof(float));
          std::memcpy(hot_v_layer + static_cast<uint64_t>(slot_pos) * 256ULL,
                      v_new, 256 * sizeof(float));
          const uint32_t n_ctx = std::min(n_total, dsa_topk);
          const uint32_t start = n_total - n_ctx;
          float* k_ctx = WsF32(ws.dsa_k_ctx);
          float* v_ctx = WsF32(ws.dsa_v_ctx);
          std::vector<uint32_t> cold_tokens, cold_slots;
          for (uint32_t j = 0; j < n_ctx; ++j) {
            const uint32_t tp = start + j;
            if (n_total - tp <= max_hot_kv_tokens) {
              const uint32_t sp = tp % max_hot_kv_tokens;
              std::memcpy(k_ctx + static_cast<uint64_t>(j) * 256ULL,
                          hot_k_layer + static_cast<uint64_t>(sp) * 256ULL,
                          256 * sizeof(float));
              std::memcpy(v_ctx + static_cast<uint64_t>(j) * 256ULL,
                          hot_v_layer + static_cast<uint64_t>(sp) * 256ULL,
                          256 * sizeof(float));
            } else if (kv_pager) {
              cold_tokens.push_back(tp);
              cold_slots.push_back(j);
            }
          }
          if (!cold_tokens.empty() && kv_pager) {
            const size_t n_cold = cold_tokens.size();
            if (dsa_page_tmp.size() < n_cold * 512ULL)
              dsa_page_tmp.resize(n_cold * 512ULL);
            if (kv_pager->GatherTopKTokens(static_cast<uint32_t>(dsa_idx),
                                           cold_tokens.data(),
                                           static_cast<uint32_t>(n_cold),
                                           dsa_page_tmp.data()) != 0) {
              SetDecodeError("kv_pager->GatherTopKTokens failed");
              return -1;
            }
            for (size_t ci = 0; ci < n_cold; ++ci) {
              const uint8_t* src = dsa_page_tmp.data() + ci * 512ULL;
              const uint32_t j = cold_slots[ci];
              float* kd = k_ctx + static_cast<uint64_t>(j) * 256ULL;
              float* vd = v_ctx + static_cast<uint64_t>(j) * 256ULL;
              for (int c = 0; c < 256; ++c) {
                kd[c] = e4m3_lut[src[c]];
                vd[c] = e4m3_lut[src[256 + c]];
              }
            }
          }
          if (nc16_hal_batch_begin(hal) != 0) {
            SetDecodeError(nc16_hal_last_error());
            return -1;
          }
          if (DispatchDsaDecodeCore(n_ctx, q_off, ws_buf, ws.dsa_k_ctx.off,
                                    ws.dsa_v_ctx.off, 1) != 0)
            return -1;
        }
        // dsa_wo (ks=4) + fused hc_write_streams!
        if (DispatchK1KsplitOnly(b.dsa_wo, k1b.dsa_wo_ks, ws.dsa_o,
                                 ws.k1_ks_partial, 1) != 0)
          return -1;
        if (DispatchK1Combine(b.dsa_wo.n_out, k1b.dsa_wo_ks.ks, /*mode=2*/ 2,
                              ws.k1_ks_partial, ws.upd, b.attn_write_logit,
                              b.attn_ret_logit, ws.upd, 1) != 0)
          return -1;
      }

      // Stage 5: On 0-miss layers where all 10 experts already finished in Waves 2-4,
      // run the exact 1-CB wave-fused Shared + MoE Merge schedule (overlaps
      // shared_norm||w2_combine_rmsnorm, shared_w1||moe_up_proj, and fuses
      // shared_w2_zskip + add(routed_out) + hc_write_streams into 1 combine)!
      const bool can_0miss_fuse =
          (n_miss == 0) && hits_done_in_mixer && cur_moe_is_k1_batched &&
          kernels.k1_w2_combine_rmsnorm && k1b.moe_up_ks.valid &&
          k1b.shared_w1_ks.valid &&
          ws.k1_ks_partial2.len >=
              static_cast<uint64_t>(k1b.moe_up_ks.ks) * b.moe_up_proj.n_out * 4ULL &&
          ((k1_zskip_ready && k1b.w2_zskip.valid && kernels.k1_bf16_w2_zskip) ||
           (b.shared_w2.codec == NC16_CODEC_BF16_DWZ48 &&
            kernels.nc16_dwz48_w2_zskip));
      if (can_0miss_fuse) {
        if (DispatchReadStreamsRmsNorm(b.ffn_read_logit, b.ffn_norm_w,
                                       ws.shared_in, 0) != 0)
          return -1;
        const uint64_t cr_sc[2] = {static_cast<uint64_t>(cur_moe_combine_slots),
                                   F32ToU64(rms_eps)};
        void* const cr_bufs[3] = {ws_buf, dense_buf, ws_buf};
        const uint64_t cr_offs[3] = {ws.slot_out.off, b.moe_latent_norm_w.off,
                                     ws.routed_norm.off};
        const uint64_t cr_lens[3] = {
            static_cast<uint64_t>(cur_moe_combine_slots) * 768ULL * 4ULL,
            b.moe_latent_norm_w.len, ws.routed_norm.len};
        if (Dispatch(kernels.k1_w2_combine_rmsnorm, 1, 1, 1, cr_sc, 2, cr_bufs,
                     cr_offs, cr_lens, 3, 1) != 0)
          return -1;
        if (DispatchK1KsplitOnly(b.shared_w1, k1b.shared_w1_ks, ws.shared_in,
                                 ws.k1_ks_partial, 0) != 0)
          return -1;
        if (DispatchK1KsplitOnly(b.moe_up_proj, k1b.moe_up_ks, ws.routed_norm,
                                 ws.k1_ks_partial2, 1) != 0)
          return -1;
        if (DispatchK1Combine(b.shared_w1.n_out, k1b.shared_w1_ks.ks,
                              /*mode=1 clamped_relu2*/ 1, ws.k1_ks_partial,
                              ws.upd, {}, {}, ws.shared_a, 0) != 0)
          return -1;
        if (DispatchK1Combine(b.moe_up_proj.n_out, k1b.moe_up_ks.ks, 0,
                              ws.k1_ks_partial2, ws.upd, {}, {}, ws.routed_out,
                              1) != 0)
          return -1;
        if (b.shared_w2.codec == NC16_CODEC_BF16_DWZ48) {
          if (DispatchDwz48Only(b.shared_w2, ws.shared_a, 1) != 0) return -1;
        } else {
          if (DispatchK1W2ZskipOnly(k1b.w2_zskip, ws.shared_a, 1) != 0)
            return -1;
        }
        if (DispatchK1Combine(
                3072u,
                (b.shared_w2.codec == NC16_CODEC_BF16_DWZ48) ? Dwz48Partials()
                                                             : 128u,
                /*mode=3 add+hc_write*/ 3, ws.k1_ks_partial, ws.routed_out,
                b.ffn_write_logit, b.ffn_ret_logit, ws.upd, 1) != 0)
          return -1;
        if (DispatchMaybeAbliterate(b, abliterate) != 0) return -1;
        merge_already_done = true;
      } else {
        // Shared Experts (overlap hit w1+w2 only if not already run in Mixer waves!)
        if (RecordSharedExperts(
                b_idx, b,
                (!hits_done_in_mixer && n_hit > 0) ? hit_slots : nullptr,
                hits_done_in_mixer ? 0u : n_hit) != 0)
          return -1;
      }
    }

    if (n_miss > 0) {
      uint64_t b1_sig = 0;
      if (SubmitAsync(&b1_sig, /*device_only=*/true) != 0) return -1;
      const uint64_t t_b1_end = NowUs();

      // Runway-aware prefetch QD: if next block is immediately MoE (nm==0,
      // only ~0.45ms runway before L+1 arrives), cap backfill to QD=2 so
      // in-flight prefetches never head-of-line block L+1's demand misses;
      // if followed by a non-MoE block (nm>=1, ~1.0-1.5ms runway), allow full QD!
      const bool next_is_non_moe =
          (b_idx + 1u < blocks.size()) &&
          (blocks[b_idx + 1u].ltype == NC16_BLOCK_MLP ||
           blocks[b_idx + 1u].ltype == NC16_BLOCK_LINEAR_ATTN);
      const uint32_t miss_pf_qd =
          (runway_qd_cap && !next_is_non_moe)
              ? std::min<uint32_t>(2u, spec_hw_qd)
              : spec_hw_qd;

      // Hide speculative lookahead scoring + prefetch backfill behind GPU Batch 1!
      if (defer_spec_behind_gpu && enable_spec_prefetch && !h1c_window) {
        uring_reqs_scratch.clear();
        if (chain_tail && spec_cand_count > 0) {
          IssueRouterLookaheadPrefetches(uring_reqs_scratch, 0u,
                                         /*stage_only=*/true);
          if (!defer_spec) {
            PumpStagedPrefetches(uring_reqs_scratch, 0u, miss_pf_qd);
          }
        } else if (!defer_spec) {
          PumpStagedPrefetches(uring_reqs_scratch, 0u, miss_pf_qd);
        }
        if (!uring_reqs_scratch.empty()) {
          gantt_pf_sub += static_cast<uint32_t>(uring_reqs_scratch.size());
          uring_comps_scratch.clear();
          int prc = uring->SubmitAsync(uring_reqs_scratch, &uring_comps_scratch);
          if (prc != 0) {
            SetDecodeError("uring->SubmitAsync (behind-b1 spec) failed rc=" +
                           std::to_string(prc));
            return -1;
          }
          ProcessCqeCompletions(uring_comps_scratch);
        }
      }

      ObserveLayerOrDefer(moe_idx, h_lat_loc, top10, topk);

      const uint64_t t_io0 = NowUs();
      SlotDispatchInfo miss_slots[16];
      bool rf_done[16] = {};
      bool rf_dispatched[16] = {};
      uint32_t rf_dispatched_cnt = 0;
      int rc = 0;
      if (ready_first_moe) {
        rc = ReadyFirstWaitDemand(demand_tags, n_demand_tags, miss_reqs,
                                  n_miss, miss_slots, rf_done,
                                  /*k1_early_dispatch=*/true, rf_dispatched,
                                  &rf_dispatched_cnt, miss_pf_qd);
      } else {
        uring_comps_scratch.clear();
        rc = enable_spec_prefetch
                 ? uring->WaitForTags(demand_tags, n_demand_tags,
                                      &uring_comps_scratch)
                 : uring->WaitCompletions(n_miss, &uring_comps_scratch);
        if (rc == 0) ProcessCqeCompletions(uring_comps_scratch);
      }
      const uint64_t t_io1 = NowUs();
      perf.uring_wait_us += (t_io1 - t_io0);
      if (rc != 0) {
        SetDecodeError("uring wait failed rc=" + std::to_string(rc));
        return -1;
      }

      // Immediately promote staged L+1..L+D prefetches up to runway-aware QD
      // during Batch 2 + Merge + Non-MoE + L+1 Step A!
      uint32_t gantt_refill = 0;
      if (enable_spec_prefetch && !h1c_window && chain_tail) {
        uring_reqs_scratch.clear();
        PumpStagedPrefetches(uring_reqs_scratch, /*pending_demand_reads=*/0u,
                             miss_pf_qd);
        gantt_refill = static_cast<uint32_t>(uring_reqs_scratch.size());
        if (!uring_reqs_scratch.empty()) {
          const uint64_t t_sub1 = NowUs();
          uring_comps_scratch.clear();
          int prc = uring->SubmitAsync(uring_reqs_scratch, &uring_comps_scratch);
          perf.uring_wait_us += (NowUs() - t_sub1);
          if (prc != 0) {
            SetDecodeError("uring->SubmitAsync (refill spec) failed rc=" +
                           std::to_string(prc));
            return -1;
          }
          ProcessCqeCompletions(uring_comps_scratch);
        }
      }
      if (gantt_cur && moe_idx < 28u) {
        auto& gl = gantt_cur->layers[moe_idx];
        gl.pf_sub = gantt_pf_sub;
        gl.t_b1_1 = static_cast<uint32_t>(t_b1_end - gantt_cur->t0_us);
        gl.t_obs_1 = static_cast<uint32_t>(t_io0 - gantt_cur->t0_us);
        gl.t_io_1 = static_cast<uint32_t>(t_io1 - gantt_cur->t0_us);
        gl.t_refill_1 = static_cast<uint32_t>(NowUs() - gantt_cur->t0_us);
        gl.refill_sub = gantt_refill;
        gl.inf_after_refill = uring->InFlight();
      }

      SlotDispatchInfo rem_slots[16];
      uint32_t n_rem = 0;
      for (uint32_t i = 0; i < n_miss; ++i) {
        if (!(ready_first_moe && rf_done[i])) {
          const auto& mr = miss_reqs[i];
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
        }
        if (!rf_dispatched[i]) {
          rem_slots[n_rem++] = miss_slots[i];
        }
      }

      if (nc16_hal_batch_begin(hal) != 0) {
        SetDecodeError(std::string("batch_begin (Batch 2 K1) failed: ") +
                       nc16_hal_last_error());
        return -1;
      }
      if (n_rem > 0) {
        if (UseK1MoeBatched(rem_slots, n_rem)) {
          const uint64_t e8_off =
              1024ULL + static_cast<uint64_t>(rf_dispatched_cnt) * 80ULL;
          const uint64_t w1_off =
              1024ULL + static_cast<uint64_t>(rf_dispatched_cnt) * 48ULL;
          const uint64_t w2_off =
              1024ULL + static_cast<uint64_t>(rf_dispatched_cnt) * 48ULL;
          if (rf_dispatched_cnt > 0u || n_rem <= 4u) {
            if (DispatchK1E8m0Batch(rem_slots, n_rem, e8_off, 1, 3u) != 0)
              return -1;
            if (DispatchK1MoeW1Batch(rem_slots, n_rem, w1_off, 1) != 0)
              return -1;
            if (DispatchK1MoeW2Batch(rem_slots, n_rem, w2_off, 1) != 0)
              return -1;
          } else {
            if (DispatchK1E8m0Batch(rem_slots, n_rem, /*desc_rel_off=*/1024ULL,
                                    1, 1u) != 0)
              return -1;
            if (DispatchK1MoeW1Batch(rem_slots, n_rem, /*desc_rel_off=*/1024ULL,
                                     0) != 0)
              return -1;
            if (DispatchK1E8m0Batch(rem_slots, n_rem, /*desc_rel_off=*/1536ULL,
                                    1, 2u) != 0)
              return -1;
            if (DispatchK1MoeW2Batch(rem_slots, n_rem, /*desc_rel_off=*/1024ULL,
                                     1) != 0)
              return -1;
          }
        } else {
          if (DispatchMoeExpertsW1(rem_slots, n_rem, 1, false, 16u) != 0)
            return -1;
          if (DispatchMoeExpertsW2(rem_slots, n_rem, 1, false, 16u) != 0)
            return -1;
        }
      }
    }
  } else {
    // Non-K1 / CB-MS prelaunch / v5 / v3 fallback path (100% preserved)
    const bool hit_v5_predec =
        (n_hit > 0 && IsV5Slab(hit_slots[0].hdr) && !ProfActive());
    if (ms_prelaunched) {
      if (n_miss > 0) {
        if (n_hit > 0) {
          if (nc16_hal_batch_begin(hal) != 0) {
            SetDecodeError(std::string("batch_begin (CB-Hit) failed: ") +
                           nc16_hal_last_error());
            return -1;
          }
          if (hit_v5_predec) {
            if (n_hit <= 4u) {
              if (DispatchMoeV5E8m0Scales(hit_slots, n_hit, /*do_w1=*/true,
                                          /*do_w2=*/true, /*barrier_after=*/1) != 0)
                return -1;
              if (DispatchMoeExpertsW1(hit_slots, n_hit, /*barrier_after_last=*/1,
                                       /*scales_already_decoded=*/true) != 0)
                return -1;
              if (DispatchMoeExpertsW2(hit_slots, n_hit, 1,
                                       /*scales_already_decoded=*/true) != 0)
                return -1;
            } else {
              if (DispatchMoeV5E8m0Scales(hit_slots, n_hit, /*do_w1=*/true,
                                          /*do_w2=*/false, /*barrier_after=*/1) != 0)
                return -1;
              if (DispatchMoeExpertsW1(hit_slots, n_hit, /*barrier_after_last=*/0,
                                       /*scales_already_decoded=*/true) != 0)
                return -1;
              if (DispatchMoeV5E8m0Scales(hit_slots, n_hit, /*do_w1=*/false,
                                          /*do_w2=*/true, /*barrier_after=*/1) != 0)
                return -1;
              if (DispatchMoeExpertsW2(hit_slots, n_hit, 1,
                                       /*scales_already_decoded=*/true) != 0)
                return -1;
            }
          } else {
            if (DispatchMoeExpertsW1(hit_slots, n_hit, 1) != 0) return -1;
            if (DispatchMoeExpertsW2(hit_slots, n_hit, 1) != 0) return -1;
          }
          uint64_t hit_sig = 0;
          if (SubmitAsync(&hit_sig, /*device_only=*/true) != 0) return -1;
        }
        ObserveLayerOrDefer(moe_idx, h_lat_loc, top10, topk);

        const uint64_t t_io0 = NowUs();
        SlotDispatchInfo miss_slots[16];
        bool rf_done[16] = {};
        int rc = 0;
        if (ready_first_moe) {
          rc = ReadyFirstWaitDemand(demand_tags, n_demand_tags, miss_reqs,
                                    n_miss, miss_slots, rf_done);
        } else {
          uring_comps_scratch.clear();
          rc = enable_spec_prefetch
                   ? uring->WaitForTags(demand_tags, n_demand_tags,
                                        &uring_comps_scratch)
                   : uring->WaitCompletions(n_miss, &uring_comps_scratch);
          if (rc == 0) ProcessCqeCompletions(uring_comps_scratch);
        }
        perf.uring_wait_us += (NowUs() - t_io0);
        if (rc != 0) {
          SetDecodeError("uring wait failed rc=" + std::to_string(rc));
          return -1;
        }

        for (uint32_t i = 0; i < n_miss; ++i) {
          if (ready_first_moe && rf_done[i]) continue;
          const auto& mr = miss_reqs[i];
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
        }

        if (nc16_hal_batch_begin(hal) != 0) {
          SetDecodeError(std::string("batch_begin (Batch 2) failed: ") +
                         nc16_hal_last_error());
          return -1;
        }
        const bool miss_v5_predec = (IsV5Slab(miss_slots[0].hdr) && !ProfActive());
        if (miss_v5_predec) {
          if (n_miss <= 4u) {
            if (DispatchMoeV5E8m0Scales(miss_slots, n_miss, /*do_w1=*/true,
                                        /*do_w2=*/true, /*barrier_after=*/1,
                                        /*desc_bank=*/16u) != 0)
              return -1;
            if (DispatchMoeExpertsW1(miss_slots, n_miss, /*barrier_after_last=*/1,
                                     /*scales_already_decoded=*/true,
                                     /*desc_bank=*/16u) != 0)
              return -1;
            if (DispatchMoeExpertsW2(miss_slots, n_miss, 1,
                                     /*scales_already_decoded=*/true,
                                     /*desc_bank=*/16u) != 0)
              return -1;
          } else {
            if (DispatchMoeV5E8m0Scales(miss_slots, n_miss, /*do_w1=*/true,
                                        /*do_w2=*/false, /*barrier_after=*/1,
                                        /*desc_bank=*/16u) != 0)
              return -1;
            if (DispatchMoeExpertsW1(miss_slots, n_miss, /*barrier_after_last=*/0,
                                     /*scales_already_decoded=*/true,
                                     /*desc_bank=*/16u) != 0)
              return -1;
            if (DispatchMoeV5E8m0Scales(miss_slots, n_miss, /*do_w1=*/false,
                                        /*do_w2=*/true, /*barrier_after=*/1,
                                        /*desc_bank=*/16u) != 0)
              return -1;
            if (DispatchMoeExpertsW2(miss_slots, n_miss, 1,
                                     /*scales_already_decoded=*/true,
                                     /*desc_bank=*/16u) != 0)
              return -1;
          }
        } else {
          if (DispatchMoeExpertsW1(miss_slots, n_miss, 1, false, 16u) != 0)
            return -1;
          if (DispatchMoeExpertsW2(miss_slots, n_miss, 1, false, 16u) != 0)
            return -1;
        }
      } else {
        if (nc16_hal_batch_begin(hal) != 0) {
          SetDecodeError(std::string("batch_begin (CB-HitMerge) failed: ") +
                         nc16_hal_last_error());
          return -1;
        }
        if (n_hit > 0) {
          if (hit_v5_predec) {
            if (DispatchMoeV5E8m0Scales(hit_slots, n_hit, /*do_w1=*/true,
                                        /*do_w2=*/false, /*barrier_after=*/1) != 0)
              return -1;
            if (DispatchMoeExpertsW1(hit_slots, n_hit, /*barrier_after_last=*/0,
                                     /*scales_already_decoded=*/true) != 0)
              return -1;
            if (DispatchMoeV5E8m0Scales(hit_slots, n_hit, /*do_w1=*/false,
                                        /*do_w2=*/true, /*barrier_after=*/1) != 0)
              return -1;
            if (DispatchMoeExpertsW2(hit_slots, n_hit, 1,
                                     /*scales_already_decoded=*/true) != 0)
              return -1;
          } else {
            if (DispatchMoeExpertsW1(hit_slots, n_hit, 1) != 0) return -1;
            if (DispatchMoeExpertsW2(hit_slots, n_hit, 1) != 0) return -1;
          }
        }
      }
    } else {
      if (nc16_hal_batch_begin(hal) != 0) {
        SetDecodeError(std::string("batch_begin (Batch 1) failed: ") +
                       nc16_hal_last_error());
        return -1;
      }
      if (hit_v5_predec) {
        if (DispatchMoeV5E8m0Scales(hit_slots, n_hit, /*do_w1=*/true,
                                    /*do_w2=*/false, /*barrier_after=*/0) != 0)
          return -1;
        if (DispatchReadStreamsRmsNorm(b.attn_read_logit, b.attn_norm_w,
                                       ws.x_norm, 1) != 0)
          return -1;
        if (MaybeCaptureTap(TapSlotForSubIdx(b.sub_idx), 1) != 0) return -1;
        if (DispatchMoeExpertsW1(hit_slots, n_hit, /*barrier_after_last=*/0,
                                 /*scales_already_decoded=*/true) != 0)
          return -1;
        if (DispatchMoeV5E8m0Scales(hit_slots, n_hit, /*do_w1=*/false,
                                    /*do_w2=*/true, /*barrier_after=*/1) != 0)
          return -1;
        if (DispatchMoeExpertsW2(hit_slots, n_hit, /*barrier_after_last=*/0,
                                 /*scales_already_decoded=*/true) != 0)
          return -1;
      } else {
        if (n_hit > 0) {
          if (DispatchMoeExpertsW1(hit_slots, n_hit, /*barrier_after_last=*/0) != 0)
            return -1;
        }
        if (DispatchReadStreamsRmsNorm(b.attn_read_logit, b.attn_norm_w,
                                       ws.x_norm, 1) != 0)
          return -1;
        if (MaybeCaptureTap(TapSlotForSubIdx(b.sub_idx), 1) != 0) return -1;
        if (n_hit > 0) {
          if (DispatchMoeExpertsW2(hit_slots, n_hit, /*barrier_after_last=*/0) != 0)
            return -1;
        }
      }

      if (b.ltype == NC16_BLOCK_SHORTCUT_MOE_GDP) {
        if (DispatchGdpMixer(b, ws.x_norm, ws.upd) != 0) return -1;
      } else {
        if (DispatchDsaMixer(b, token_pos, ws.x_norm, ws.upd) != 0) return -1;
      }
      if (DispatchWriteStreams(b.attn_write_logit, b.attn_ret_logit, 1) != 0)
        return -1;
      if (RecordSharedExperts(b_idx, b) != 0) return -1;

      if (n_miss > 0) {
        uint64_t b1_sig = 0;
        if (SubmitAsync(&b1_sig, /*device_only=*/true) != 0) return -1;

        ObserveLayerOrDefer(moe_idx, h_lat_loc, top10, topk);

        const uint64_t t_io0 = NowUs();
        SlotDispatchInfo miss_slots[16];
        bool rf_done[16] = {};
        int rc = 0;
        if (ready_first_moe) {
          rc = ReadyFirstWaitDemand(demand_tags, n_demand_tags, miss_reqs,
                                    n_miss, miss_slots, rf_done);
        } else {
          uring_comps_scratch.clear();
          rc = enable_spec_prefetch
                   ? uring->WaitForTags(demand_tags, n_demand_tags,
                                        &uring_comps_scratch)
                   : uring->WaitCompletions(n_miss, &uring_comps_scratch);
          if (rc == 0) ProcessCqeCompletions(uring_comps_scratch);
        }
        perf.uring_wait_us += (NowUs() - t_io0);
        if (rc != 0) {
          SetDecodeError("uring wait failed rc=" + std::to_string(rc));
          return -1;
        }

        for (uint32_t i = 0; i < n_miss; ++i) {
          if (ready_first_moe && rf_done[i]) continue;
          const auto& mr = miss_reqs[i];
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
        }

        if (nc16_hal_batch_begin(hal) != 0) {
          SetDecodeError(std::string("batch_begin (Batch 2) failed: ") +
                         nc16_hal_last_error());
          return -1;
        }
        const bool miss_v5_predec = (IsV5Slab(miss_slots[0].hdr) && !ProfActive());
        if (miss_v5_predec) {
          if (n_miss <= 4u) {
            if (DispatchMoeV5E8m0Scales(miss_slots, n_miss, /*do_w1=*/true,
                                        /*do_w2=*/true, /*barrier_after=*/1,
                                        /*desc_bank=*/16u) != 0)
              return -1;
            if (DispatchMoeExpertsW1(miss_slots, n_miss, /*barrier_after_last=*/1,
                                     /*scales_already_decoded=*/true,
                                     /*desc_bank=*/16u) != 0)
              return -1;
            if (DispatchMoeExpertsW2(miss_slots, n_miss, 1,
                                     /*scales_already_decoded=*/true,
                                     /*desc_bank=*/16u) != 0)
              return -1;
          } else {
            if (DispatchMoeV5E8m0Scales(miss_slots, n_miss, /*do_w1=*/true,
                                        /*do_w2=*/false, /*barrier_after=*/1,
                                        /*desc_bank=*/16u) != 0)
              return -1;
            if (DispatchMoeExpertsW1(miss_slots, n_miss, /*barrier_after_last=*/0,
                                     /*scales_already_decoded=*/true,
                                     /*desc_bank=*/16u) != 0)
              return -1;
            if (DispatchMoeV5E8m0Scales(miss_slots, n_miss, /*do_w1=*/false,
                                        /*do_w2=*/true, /*barrier_after=*/1,
                                        /*desc_bank=*/16u) != 0)
              return -1;
            if (DispatchMoeExpertsW2(miss_slots, n_miss, 1,
                                     /*scales_already_decoded=*/true,
                                     /*desc_bank=*/16u) != 0)
              return -1;
          }
        } else {
          if (DispatchMoeExpertsW1(miss_slots, n_miss, 1, false, 16u) != 0)
            return -1;
          if (DispatchMoeExpertsW2(miss_slots, n_miss, 1, false, 16u) != 0)
            return -1;
        }
      }
    }
  }

  // 6. Merge routed + shared + write_streams + optional abliterate
  if (!merge_already_done) {
    if (RecordMoeMergeAndWrite(b_idx, b, abliterate) != 0) return -1;
  }

  // 7. Pipeline subsequent non-MoE blocks + next MoE Step A (or lm_head)!
  uint32_t next_i = b_idx + 1;
  uint32_t n_non_moe = 0;
  if (chain_tail) {
    while (next_i < blocks.size() &&
           (blocks[next_i].ltype == NC16_BLOCK_MLP ||
            blocks[next_i].ltype == NC16_BLOCK_LINEAR_ATTN)) {
      if (RecordNonMoeBlock(next_i, blocks[next_i], abliterate) != 0)
        return -1;
      next_i++;
      n_non_moe++;
    }
    if (next_i < blocks.size()) {
      if (RecordMoeStepA(next_i, blocks[next_i]) != 0) return -1;
    } else {
      if (RecordFinalReadoutAndLmHead(mode, cs_margin, out_used_cs,
                                      out_used_pen) != 0)
        return -1;
    }
  }
  if (out_next_moe_idx) *out_next_moe_idx = next_i;
  int sub_rc = SubmitAsync(out_sig);
  if (sub_rc != 0) return sub_rc;
  if (gantt_cur && moe_idx < 28u) {
    auto& gl = gantt_cur->layers[moe_idx];
    gl.n_non_moe_after = n_non_moe;
    gl.t_b2_1 = static_cast<uint32_t>(NowUs() - gantt_cur->t0_us);
    if (n_miss == 0) {
      gl.t_b1_1 = gl.t_b2_1;
      gl.t_obs_1 = gl.t_b2_1;
      gl.t_io_1 = gl.t_b2_1;
      gl.t_refill_1 = gl.t_b2_1;
      gl.inf_after_refill = uring->InFlight();
    }
  }

  // Immediately pre-launch CB-MS for next MoE block (chained behind out_sig!)
  // so GPU starts Mixer+Shared at t=0 when Step A finishes (ZERO GPU bubble!).
  if (chain_tail && next_i < blocks.size() &&
      CanPrelaunchMoeMixerShared(next_i, token_pos)) {
    if (PrelaunchMoeMixerShared(next_i, token_pos) != 0) return -1;
    if (out_next_ms_prelaunched) *out_next_ms_prelaunched = true;
  }

  // When n_miss == 0, overlap lookahead prefetch scoring + submit + RLS observation
  // right after GPU submit (while GPU runs the entire 0-miss layer + tail + next Step A)!
  if (n_miss == 0) {
    if (defer_spec_behind_gpu && enable_spec_prefetch && !h1c_window) {
      uring_reqs_scratch.clear();
      if (have_spec_logits_copy) {
        int32_t next_spec_b_idx[kSpecMaxDepth];
        const uint32_t next_spec_cnt = spec_cand_count;
        std::memcpy(next_spec_b_idx, spec_cand_b_idx, sizeof(next_spec_b_idx));
        std::memcpy(spec_cand_b_idx, saved_spec_b_idx, sizeof(saved_spec_b_idx));
        spec_cand_count = saved_spec_cnt;
        IssueRouterLookaheadPrefetches(uring_reqs_scratch, 0u,
                                       /*stage_only=*/false, spec_logits_copy);
        std::memcpy(spec_cand_b_idx, next_spec_b_idx, sizeof(next_spec_b_idx));
        spec_cand_count = next_spec_cnt;
      } else if (!defer_spec) {
        PumpStagedPrefetches(uring_reqs_scratch, 0u);
      }
      if (!uring_reqs_scratch.empty()) {
        gantt_pf_sub += static_cast<uint32_t>(uring_reqs_scratch.size());
        uring_comps_scratch.clear();
        int prc = uring->SubmitAsync(uring_reqs_scratch, &uring_comps_scratch);
        if (prc != 0) {
          SetDecodeError("uring->SubmitAsync (0-miss behind-gpu spec) failed rc=" +
                         std::to_string(prc));
          return -1;
        }
        ProcessCqeCompletions(uring_comps_scratch);
      }
      if (gantt_cur && moe_idx < 28u) {
        gantt_cur->layers[moe_idx].pf_sub = gantt_pf_sub;
        gantt_cur->layers[moe_idx].inf_after_refill = uring->InFlight();
      }
    }
    ObserveLayerOrDefer(moe_idx, h_lat_loc, top10, topk);
  }
  return 0;
}

}  // namespace nc16_decode_internal
#pragma GCC visibility pop
