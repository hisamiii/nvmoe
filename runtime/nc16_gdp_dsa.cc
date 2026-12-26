// Copyright 2026 NemoChonk-16G Contributors
// nc16_gdp_dsa.cc: modular split of nc16_decode_step.cc (behavior-identical).
#include "nc16_decode_internal.h"

#pragma GCC visibility push(hidden)
namespace nc16_decode_internal {

int DecodeContext::DispatchGdpStepBuffers(const nc16_block_desc_t& b,
                           uint64_t gate_off, uint64_t v_off, uint64_t k_off,
                           uint64_t q_off, uint64_t beta_off,
                           uint64_t decay_off, int barrier_after,
                           bool gated_abort) {
  const auto& go = gdp_offs[b.gdp_idx];
  if (gated_abort && enable_k1_megakernels && kernels.k1_gdp_step_fast_gated &&
      k1_aux_ready && gpu_abort_off != 0) {
    void* const bufs[18] = {
        ws_buf,        ws_buf,        ws_buf,        ws_buf,
        ws_buf,        ws_buf,        dense_buf,     dense_buf,
        dense_buf,     gdp_state_buf, gdp_state_buf, gdp_state_buf,
        param_f32_buf, param_f32_buf, dense_buf,     gdp_state_buf,
        ws_buf,        k1_aux_buf};
    const uint64_t offs[18] = {
        gate_off,           v_off,              k_off,
        q_off,              beta_off,           decay_off,
        b.gdp_v_conv1d.off, b.gdp_k_conv1d.off, b.gdp_q_conv1d.off,
        go.cv.off,          go.ck.off,          go.cq.off,
        b.gdp_a_log.off,    b.gdp_dt_bias.off,  b.gdp_o_norm.off,
        go.s.off,           ws.gdp_y.off,       gpu_abort_off};
    const uint64_t lens[18] = {
        ws.gdp_gate.len,    ws.gdp_v.len,       ws.gdp_k.len,
        ws.gdp_q.len,       ws.gdp_beta.len,    ws.gdp_decay.len,
        b.gdp_v_conv1d.len, b.gdp_k_conv1d.len, b.gdp_q_conv1d.len,
        go.cv.len,          go.ck.len,          go.cq.len,
        b.gdp_a_log.len,    b.gdp_dt_bias.len,  b.gdp_o_norm.len,
        go.s.len,           ws.gdp_y.len,       16ULL};
    return Dispatch(kernels.k1_gdp_step_fast_gated, 24, 1, 1, nullptr, 0,
                    bufs, offs, lens, 18, barrier_after);
  }
  void* const bufs[17] = {
      ws_buf,        ws_buf,        ws_buf,        ws_buf,
      ws_buf,        ws_buf,        dense_buf,     dense_buf,
      dense_buf,     gdp_state_buf, gdp_state_buf, gdp_state_buf,
      param_f32_buf, param_f32_buf, dense_buf,     gdp_state_buf,
      ws_buf};
  const uint64_t offs[17] = {
      gate_off,           v_off,              k_off,
      q_off,              beta_off,           decay_off,
      b.gdp_v_conv1d.off, b.gdp_k_conv1d.off, b.gdp_q_conv1d.off,
      go.cv.off,          go.ck.off,          go.cq.off,
      b.gdp_a_log.off,    b.gdp_dt_bias.off,  b.gdp_o_norm.off,
      go.s.off,           ws.gdp_y.off};
  const uint64_t lens[17] = {
      ws.gdp_gate.len,    ws.gdp_v.len,       ws.gdp_k.len,
      ws.gdp_q.len,       ws.gdp_beta.len,    ws.gdp_decay.len,
      b.gdp_v_conv1d.len, b.gdp_k_conv1d.len, b.gdp_q_conv1d.len,
      go.cv.len,          go.ck.len,          go.cq.len,
      b.gdp_a_log.len,    b.gdp_dt_bias.len,  b.gdp_o_norm.len,
      go.s.len,           ws.gdp_y.len};
  void* gk = (enable_k1_megakernels && kernels.k1_gdp_step_fast)
                 ? kernels.k1_gdp_step_fast
                 : kernels.gdp_step;
  return Dispatch(gk, 24, 1, 1, nullptr, 0, bufs, offs, lens, 17,
                  barrier_after);
}

int DecodeContext::DispatchGdpMixer(const nc16_block_desc_t& b,
                     const nc16_buf_slice_t& x_ws,
                     const nc16_buf_slice_t& upd_ws) {
  if (ProfSyncFlush(nullptr) != 0) return -1;
  const V5KsEntry* ks_dec = (!ProfActive()) ? FindV5Ksplit(b.gdp_w_decay) : nullptr;
  const V5KsEntry* ks_bet = (!ProfActive()) ? FindV5Ksplit(b.gdp_w_beta) : nullptr;
  const V5KsEntry* ks_gat = (!ProfActive()) ? FindV5Ksplit(b.gdp_wo_gate) : nullptr;
  const V5KsEntry* ks_wq  = (!ProfActive()) ? FindV5Ksplit(b.gdp_wq) : nullptr;
  const V5KsEntry* ks_wv  = (!ProfActive()) ? FindV5Ksplit(b.gdp_wv) : nullptr;
  const V5KsEntry* ks_wk  = (!ProfActive()) ? FindV5Ksplit(b.gdp_wk) : nullptr;
  // Dispatch all 6 projections concurrently (narrowest first -> 1008 WGs across 40 CUs!)
  if (ks_dec) {
    if (DispatchV5KsplitStage1(b.gdp_w_decay, *ks_dec, 0u, ws_buf, x_ws.off,
                               x_ws.len, 0) != 0)
      return -1;
  } else {
    if (DispatchDenseLinear(b.gdp_w_decay, x_ws, ws.gdp_decay, 0, 0) != 0)
      return -1;
    if (ProfSyncFlush(&stg.gdp_w_decay) != 0) return -1;
  }
  if (ks_bet) {
    if (DispatchV5KsplitStage1(b.gdp_w_beta, *ks_bet, 1u, ws_buf, x_ws.off,
                               x_ws.len, 0) != 0)
      return -1;
  } else {
    if (DispatchDenseLinear(b.gdp_w_beta, x_ws, ws.gdp_beta, 0, 0) != 0)
      return -1;
    if (ProfSyncFlush(&stg.gdp_w_beta) != 0) return -1;
  }
  if (ks_gat) {
    if (DispatchV5KsplitStage1(b.gdp_wo_gate, *ks_gat, 2u, ws_buf, x_ws.off,
                               x_ws.len, 0) != 0)
      return -1;
  } else {
    if (DispatchDenseLinear(b.gdp_wo_gate, x_ws, ws.gdp_gate, 0, 0) != 0)
      return -1;
    if (ProfSyncFlush(&stg.gdp_wo_gate) != 0) return -1;
  }
  if (ks_wq) {
    if (DispatchV5KsplitStage1(b.gdp_wq, *ks_wq, 3u, ws_buf, x_ws.off,
                               x_ws.len, 0) != 0)
      return -1;
  } else {
    if (DispatchDenseLinear(b.gdp_wq, x_ws, ws.gdp_q, 0, 0) != 0) return -1;
    if (ProfSyncFlush(&stg.gdp_wq) != 0) return -1;
  }
  if (ks_wv) {
    if (DispatchV5KsplitStage1(b.gdp_wv, *ks_wv, 4u, ws_buf, x_ws.off,
                               x_ws.len, 0) != 0)
      return -1;
  } else {
    if (DispatchDenseLinear(b.gdp_wv, x_ws, ws.gdp_v, 0, 0) != 0) return -1;
    if (ProfSyncFlush(&stg.gdp_wv) != 0) return -1;
  }
  if (ks_wk) {
    if (DispatchV5KsplitStage1(b.gdp_wk, *ks_wk, 5u, ws_buf, x_ws.off,
                               x_ws.len, 1) != 0)
      return -1;
  } else {
    if (DispatchDenseLinear(b.gdp_wk, x_ws, ws.gdp_k, 0, 1) != 0) return -1;
    if (ProfSyncFlush(&stg.gdp_wk) != 0) return -1;
  }
  if (ks_dec || ks_bet || ks_gat || ks_wq || ks_wv || ks_wk) {
    const bool any_after_dec = (ks_bet || ks_gat || ks_wq || ks_wv || ks_wk);
    const bool any_after_bet = (ks_gat || ks_wq || ks_wv || ks_wk);
    const bool any_after_gat = (ks_wq || ks_wv || ks_wk);
    const bool any_after_wq  = (ks_wv || ks_wk);
    const bool any_after_wv  = (ks_wk != nullptr);
    if (ks_dec && DispatchV5KsplitStage2(b.gdp_w_decay, *ks_dec, 0u, ws_buf,
                                         ws.gdp_decay.off, ws.gdp_decay.len,
                                         0, any_after_dec ? 0 : 1) != 0)
      return -1;
    if (ks_bet && DispatchV5KsplitStage2(b.gdp_w_beta, *ks_bet, 1u, ws_buf,
                                         ws.gdp_beta.off, ws.gdp_beta.len, 0,
                                         any_after_bet ? 0 : 1) != 0)
      return -1;
    if (ks_gat && DispatchV5KsplitStage2(b.gdp_wo_gate, *ks_gat, 2u, ws_buf,
                                         ws.gdp_gate.off, ws.gdp_gate.len, 0,
                                         any_after_gat ? 0 : 1) != 0)
      return -1;
    if (ks_wq && DispatchV5KsplitStage2(b.gdp_wq, *ks_wq, 3u, ws_buf,
                                        ws.gdp_q.off, ws.gdp_q.len, 0,
                                        any_after_wq ? 0 : 1) != 0)
      return -1;
    if (ks_wv && DispatchV5KsplitStage2(b.gdp_wv, *ks_wv, 4u, ws_buf,
                                        ws.gdp_v.off, ws.gdp_v.len, 0,
                                        any_after_wv ? 0 : 1) != 0)
      return -1;
    if (ks_wk && DispatchV5KsplitStage2(b.gdp_wk, *ks_wk, 5u, ws_buf,
                                        ws.gdp_k.off, ws.gdp_k.len, 0, 1) != 0)
      return -1;
  }

  if (DispatchGdpStepBuffers(b, ws.gdp_gate.off, ws.gdp_v.off, ws.gdp_k.off,
                             ws.gdp_q.off, ws.gdp_beta.off, ws.gdp_decay.off,
                             1) != 0)
    return -1;
  if (ProfSyncFlush(&stg.gdp_step) != 0) return -1;
  if (DispatchDenseLinear(b.gdp_wo, ws.gdp_y, upd_ws, 0, 1) != 0) return -1;
  return ProfSyncFlush(&stg.gdp_wo);
}

int DecodeContext::DispatchDsaDecodeCore(uint32_t n_ctx, uint64_t q_off, void* kv_buf,
                          uint64_t k_off, uint64_t v_off, int barrier_after) {
  const uint64_t n_ctx_bytes = static_cast<uint64_t>(n_ctx) * 256ULL * 4ULL;
  const uint64_t dec_sc[1] = {static_cast<uint64_t>(n_ctx)};
  if (enable_k1_megakernels && kernels.k1_dsa_decode_coop &&
      ws.k1_dsa_po.len > 0) {
    void* const bufs[7] = {ws_buf, kv_buf, kv_buf, ws_buf,
                           ws_buf, ws_buf, ws_buf};
    const uint64_t offs[7] = {q_off,          k_off,          v_off,
                              ws.k1_dsa_po.off, ws.k1_dsa_ml.off,
                              ws.k1_dsa_done.off, ws.dsa_o.off};
    const uint64_t lens[7] = {ws.dsa_q.len,    n_ctx_bytes,    n_ctx_bytes,
                              ws.k1_dsa_po.len, ws.k1_dsa_ml.len,
                              4ULL,             ws.dsa_o.len};
    return Dispatch(kernels.k1_dsa_decode_coop, 8, 1, 1, dec_sc, 1, bufs,
                    offs, lens, 7, barrier_after);
  }
  void* const dec_bufs[4] = {ws_buf, kv_buf, kv_buf, ws_buf};
  const uint64_t dec_offs[4] = {q_off, k_off, v_off, ws.dsa_o.off};
  const uint64_t dec_lens[4] = {ws.dsa_q.len, n_ctx_bytes, n_ctx_bytes,
                                ws.dsa_o.len};
  return Dispatch(kernels.dsa_decode, 16, 1, 1, dec_sc, 1, dec_bufs, dec_offs,
                  dec_lens, 4, barrier_after);
}

int DecodeContext::DispatchDsaDecodeCoreDyn(uint64_t q_off, void* kv_buf, uint64_t k_off,
                             uint64_t v_off, uint64_t layer_bytes,
                             int barrier_after) {
  void* const bufs[8] = {ws_buf, kv_buf, kv_buf, ws_buf,
                         ws_buf, ws_buf, ws_buf, k1_aux_buf};
  const uint64_t offs[8] = {q_off,             k_off,          v_off,
                            ws.k1_dsa_po.off,  ws.k1_dsa_ml.off,
                            ws.k1_dsa_done.off, ws.dsa_o.off,   gpu_abort_off};
  const uint64_t lens[8] = {ws.dsa_q.len,      layer_bytes,    layer_bytes,
                            ws.k1_dsa_po.len,  ws.k1_dsa_ml.len,
                            4ULL,              ws.dsa_o.len,   32ULL};
  return Dispatch(kernels.k1_dsa_decode_coop_dyn, 8, 1, 1, nullptr, 0, bufs,
                  offs, lens, 8, barrier_after);
}

int DecodeContext::DispatchDsaMixer(const nc16_block_desc_t& b, int32_t token_pos,
                     const nc16_buf_slice_t& x_ws,
                     const nc16_buf_slice_t& upd_ws) {
  if (ProfSyncFlush(nullptr) != 0) return -1;
  const V5KsEntry* ks_wk = (!ProfActive()) ? FindV5Ksplit(b.dsa_wk) : nullptr;
  const V5KsEntry* ks_wv = (!ProfActive()) ? FindV5Ksplit(b.dsa_wv) : nullptr;
  const V5KsEntry* ks_wq = (!ProfActive()) ? FindV5Ksplit(b.dsa_wq) : nullptr;
  if (ks_wk) {
    if (DispatchV5KsplitStage1(b.dsa_wk, *ks_wk, 0u, ws_buf, x_ws.off,
                               x_ws.len, 0) != 0)
      return -1;
  } else {
    if (DispatchDenseLinear(b.dsa_wk, x_ws, ws.dsa_k, 0, 0) != 0) return -1;
  }
  if (ks_wv) {
    if (DispatchV5KsplitStage1(b.dsa_wv, *ks_wv, 1u, ws_buf, x_ws.off,
                               x_ws.len, 0) != 0)
      return -1;
  } else {
    if (DispatchDenseLinear(b.dsa_wv, x_ws, ws.dsa_v, 0, 0) != 0) return -1;
  }
  if (ks_wq) {
    if (DispatchV5KsplitStage1(b.dsa_wq, *ks_wq, 2u, ws_buf, x_ws.off,
                               x_ws.len, 1) != 0)
      return -1;
  } else {
    if (DispatchDenseLinear(b.dsa_wq, x_ws, ws.dsa_q, 0, 1) != 0) return -1;
  }
  if (ks_wk || ks_wv || ks_wq) {
    if (ks_wk) {
      if (DispatchV5KsplitStage2(b.dsa_wk, *ks_wk, 0u, ws_buf, ws.dsa_k.off,
                                 ws.dsa_k.len, 0, (ks_wv || ks_wq) ? 0 : 1) != 0)
        return -1;
    }
    if (ks_wv) {
      if (DispatchV5KsplitStage2(b.dsa_wv, *ks_wv, 1u, ws_buf, ws.dsa_v.off,
                                 ws.dsa_v.len, 0, ks_wq ? 0 : 1) != 0)
        return -1;
    }
    if (ks_wq) {
      if (DispatchV5KsplitStage2(b.dsa_wq, *ks_wq, 2u, ws_buf, ws.dsa_q.off,
                                 ws.dsa_q.len, 0, 1) != 0)
        return -1;
    }
  }
  if (ProfSyncFlush(&stg.dsa_qkv) != 0) return -1;

  const int32_t dsa_idx = b.dsa_idx;
  const uint32_t n_total = static_cast<uint32_t>(token_pos + 1);
  const uint64_t hk_off = DsaHotKOff(dsa_idx);
  const uint64_t hv_off = DsaHotVOff(dsa_idx);
  const uint64_t layer_bytes = DsaLayerBytes();

  if (n_total <= dsa_topk && n_total <= max_hot_kv_tokens &&
      kernels.dsa_kv_append_bf16 != nullptr) {
    // Zero-stall GPU hot-KV append + direct attention over unified hot ring!
    const uint64_t app_sc[2] = {static_cast<uint64_t>(token_pos),
                                static_cast<uint64_t>(max_hot_kv_tokens)};
    void* const app_bufs[4] = {ws_buf, ws_buf, dsa_hot_kv_buf,
                               dsa_hot_kv_buf};
    const uint64_t app_offs[4] = {ws.dsa_k.off, ws.dsa_v.off, hk_off, hv_off};
    const uint64_t app_lens[4] = {ws.dsa_k.len, ws.dsa_v.len, layer_bytes,
                                  layer_bytes};
    if (Dispatch(kernels.dsa_kv_append_bf16, 1, 1, 1, app_sc, 2, app_bufs,
                 app_offs, app_lens, 4, 1) != 0)
      return -1;

    if (DispatchDsaDecodeCore(n_total, ws.dsa_q.off, dsa_hot_kv_buf, hk_off,
                              hv_off, 1) != 0)
      return -1;
    if (ProfSyncFlush(&stg.dsa_attn) != 0) return -1;

    pending_dsa_kv.push_back({dsa_idx, token_pos, token_pos, 0u});
    if (DispatchDenseLinear(b.dsa_wo, ws.dsa_o, upd_ws, 0, 1) != 0) return -1;
    return ProfSyncFlush(&stg.dsa_wo);
  }

  // Long-context path (> 2048 tokens): sync, update hot ring + SsdKvPager,
  // gather top-2048 window into ws.dsa_k_ctx/dsa_v_ctx, then dispatch decode.
  uint64_t sig = 0;
  if (SubmitAsync(&sig) != 0) return -1;
  if (WaitSignal(sig) != 0) return -1;
  FlushPendingDsaKv();

  const float* k_raw = WsF32(ws.dsa_k);
  const float* v_raw = WsF32(ws.dsa_v);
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
  const uint32_t slot_pos = static_cast<uint32_t>(token_pos) % max_hot_kv_tokens;
  const uint64_t layer_floats =
      static_cast<uint64_t>(max_hot_kv_tokens) * 256ULL;
  float* hot_k_layer =
      dsa_hot_kv_host + (static_cast<uint64_t>(dsa_idx) * 2ULL) * layer_floats;
  float* hot_v_layer =
      dsa_hot_kv_host + (static_cast<uint64_t>(dsa_idx) * 2ULL + 1ULL) * layer_floats;
  std::memcpy(hot_k_layer + static_cast<uint64_t>(slot_pos) * 256ULL, k_new,
              256 * sizeof(float));
  std::memcpy(hot_v_layer + static_cast<uint64_t>(slot_pos) * 256ULL, v_new,
              256 * sizeof(float));

  const uint32_t n_ctx = std::min(n_total, dsa_topk);
  const uint32_t start = n_total - n_ctx;
  float* k_ctx = WsF32(ws.dsa_k_ctx);
  float* v_ctx = WsF32(ws.dsa_v_ctx);
  std::vector<uint32_t> cold_tokens;
  std::vector<uint32_t> cold_slots;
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
    if (dsa_page_tmp.size() < n_cold * 512ULL) {
      dsa_page_tmp.resize(n_cold * 512ULL);
    }
    // Single deduplicated, 4096B-aligned batched O_DIRECT GatherTopKTokens call!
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
    SetDecodeError(std::string("batch_begin after dsa gather failed: ") +
                   nc16_hal_last_error());
    return -1;
  }
  if (DispatchDsaDecodeCore(n_ctx, ws.dsa_q.off, ws_buf, ws.dsa_k_ctx.off,
                            ws.dsa_v_ctx.off, 1) != 0)
    return -1;
  return DispatchDenseLinear(b.dsa_wo, ws.dsa_o, upd_ws, 0, 1);
}

}  // namespace nc16_decode_internal
#pragma GCC visibility pop
