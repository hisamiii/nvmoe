// Copyright 2026 NemoChonk-16G Contributors
// nc16_probe.cc: modular split of nc16_decode_step.cc (behavior-identical).
#include "nc16_decode_internal.h"

#pragma GCC visibility push(hidden)
namespace nc16_decode_internal {

}  // namespace nc16_decode_internal
#pragma GCC visibility pop

using namespace nc16_decode_internal;

extern "C" {

int nc16_decode_debug_load_embed(void* ctx, int32_t token_id) {
  if (!ctx) return -1;
  auto* c = static_cast<DecodeContext*>(ctx);
  // Verbatim copy of nc16_decode_step_token step 1 (cached O_DIRECT embedding
  // lookup -> BF16->FP32 broadcast to the 3 residual streams), without running
  // any block.
  if (token_id < 0 || static_cast<uint32_t>(token_id) >= c->embed_rows) {
    SetDecodeError("token_id out of range");
    return -1;
  }
  if (c->embed_cache_tags.empty()) {
    c->embed_cache_tags.assign(DecodeContext::kEmbedCacheSlots, -1);
    c->embed_cache_bf16.resize(
        static_cast<size_t>(DecodeContext::kEmbedCacheSlots) * c->embed_cols);
  }
  const uint32_t e_slot =
      static_cast<uint32_t>(token_id) & (DecodeContext::kEmbedCacheSlots - 1u);
  uint16_t* row_ptr =
      c->embed_cache_bf16.data() + static_cast<size_t>(e_slot) * c->embed_cols;
  if (c->embed_cache_tags[e_slot] != token_id) {
    int rc = c->uring->ReadEmbeddingRow(
        c->embed_offset, static_cast<uint64_t>(token_id), c->embed_row_stride,
        static_cast<uint64_t>(c->embed_cols) * 2ULL, row_ptr);
    if (rc != 0) {
      SetDecodeError("ReadEmbeddingRow failed rc=" + std::to_string(rc));
      return -1;
    }
    c->embed_cache_tags[e_slot] = token_id;
  }
  float* st0 = c->WsF32(c->ws.streams);
  float* st1 = st0 + c->dim;
  float* st2 = st1 + c->dim;
  for (uint32_t i = 0; i < c->dim; ++i) {
    uint32_t u = static_cast<uint32_t>(row_ptr[i]) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    st0[i] = f;
    st1[i] = f;
    st2[i] = f;
  }
  return 0;
}

int nc16_decode_debug_dump_ws(void* ctx, const char* tag) {
  if (!ctx || !tag) return -1;
  auto* c = static_cast<DecodeContext*>(ctx);
  c->BisectDumpSlices(tag, /*from_vk=*/false);
  return 0;
}

int nc16_decode_debug_final_readout(void* ctx, int32_t mode, float cs_margin,
                                    int32_t* out_token_id) {
  if (!ctx) return -1;
  auto* c = static_cast<DecodeContext*>(ctx);
  bool used_cs = false;
  bool used_pen = false;
  if (nc16_hal_batch_begin(c->hal) != 0) {
    SetDecodeError(nc16_hal_last_error());
    return -1;
  }
  if (c->RecordFinalReadoutAndLmHead(mode, cs_margin, &used_cs, &used_pen) != 0)
    return -1;
  uint64_t sig = 0;
  if (c->SubmitAsync(&sig) != 0) return -1;
  if (c->WaitSignal(sig) != 0) return -1;
  c->BisectDumpSlices("ref_final", /*from_vk=*/false);
  if (out_token_id) {
    if (used_pen && mode == NC16_DECODE_GREEDY_CS) {
      *out_token_id = c->WsI32(c->ws.pen_out_id)[0];
    } else if (used_pen || used_cs) {
      SetDecodeError("debug_final_readout: unsupported mode/path combo");
      return -1;
    } else {
      const uint32_t V =
          c->pen_ready ? c->pen_vocab : c->output_weight.n_out;
      const float* lg = c->WsF32(c->ws.logits);
      int32_t best_id = 0;
      float best_val = lg[0];
      for (uint32_t i = 1; i < V; ++i) {
        if (lg[i] > best_val) {
          best_val = lg[i];
          best_id = static_cast<int32_t>(i);
        }
      }
      *out_token_id = best_id;
    }
  }
  return 0;
}

void* nc16_decode_v6_probe_ctx(void* hal, void* dense_buf,
                               const uint64_t* lut_offsets, uint32_t n_luts,
                               const nc16_decode_kernels_t* kernels) {
  if (!hal || !dense_buf || !lut_offsets || !kernels) return nullptr;
  if (n_luts > NC16_DECODE_MAX_TABLES) return nullptr;
  DecodeContext* c = new DecodeContext();
  c->hal = hal;
  c->dense_buf = dense_buf;
  c->kernels = *kernels;
  for (uint32_t i = 0; i < n_luts; ++i) {
    c->lut_offs[i] = lut_offsets[i];
    c->lut_valid[i] = 1u;
  }
  const uint64_t ws_bytes =
      nc16_align_up(kV6ProbeYOff + kV6ProbeYCap, 4096ULL);
  void* ws_host = nullptr;
  c->ws_buf = nc16_hal_alloc_buffer(hal, ws_bytes, 4096ULL, &ws_host);
  if (!c->ws_buf || !ws_host) {
    delete c;
    return nullptr;
  }
  c->ws_host = static_cast<uint8_t*>(ws_host);
  std::memset(c->ws_host, 0, ws_bytes);
  c->ws.k1_ks_partial = nc16_buf_slice_t{0ULL, kV6ProbePartialLen};
  // Mode >= 2 of the k-split combine reads+writes streams[3][n_out] f32, so
  // this slice must be 3 strips like the production workspace, not one.
  c->ws.streams = nc16_buf_slice_t{kV6ProbePartialLen, kV6ProbeStreamsLen};
  c->ws.upd = nc16_buf_slice_t{kV6ProbePartialLen + kV6ProbeStreamsLen,
                               kV6ProbeUpdLen};
  // The k-split combine binds param_f32 for its write/return-logit slots even
  // when they are unused, so the probe ctx needs a valid (zeroed) buffer there.
  void* pf_host = nullptr;
  const uint64_t pf_bytes = 64ULL * 1024ULL;
  c->param_f32_buf = nc16_hal_alloc_buffer(hal, pf_bytes, 4096ULL, &pf_host);
  if (!c->param_f32_buf || !pf_host) {
    nc16_hal_free_buffer(hal, c->ws_buf);
    delete c;
    return nullptr;
  }
  c->param_f32_host = static_cast<uint8_t*>(pf_host);
  std::memset(c->param_f32_host, 0, pf_bytes);
  // Deterministic in-bounds fallback for the combine's wl/rl slots when the
  // caller passes empty slices (mode >= 2 reads 3 floats from each).
  c->kvalues_mxfp4 = nc16_buf_slice_t{0ULL, 64ULL};

  return c;
}

void nc16_decode_v6_probe_ctx_destroy(void* ctx) {
  if (!ctx) return;
  DecodeContext* c = static_cast<DecodeContext*>(ctx);
  if (c->ws_buf) nc16_hal_free_buffer(c->hal, c->ws_buf);
  if (c->param_f32_buf) nc16_hal_free_buffer(c->hal, c->param_f32_buf);
  delete c;
}

int nc16_decode_v6_dense_probe(void* ctx, const nc16_dense_lin_desc_t* d,
                               const float* x_host, uint32_t n_tokens,
                               float* y_host, uint32_t y_elems,
                               int32_t combine_mode) {
  if (!ctx || !d || !x_host || !y_host) return -1;
  DecodeContext* c = static_cast<DecodeContext*>(ctx);
  const uint64_t x_bytes =
      static_cast<uint64_t>(n_tokens) * d->k_in * sizeof(float);
  const uint64_t y_bytes =
      static_cast<uint64_t>(n_tokens) * d->n_out * sizeof(float);
  if (y_bytes > static_cast<uint64_t>(y_elems) * sizeof(float)) {
    SetDecodeError("v6 probe: y_host too small");
    return -1;
  }
  if (y_bytes > kV6ProbeYCap) {
    SetDecodeError("v6 probe: y exceeds probe workspace capacity");
    return -1;
  }
  void* hp = nullptr;
  void* xb = nc16_hal_alloc_buffer(c->hal, x_bytes, 4096ULL, &hp);
  if (!xb || !hp) {
    SetDecodeError("v6 probe: x alloc failed");
    return -1;
  }
  std::memcpy(hp, x_host, x_bytes);
  std::memset(c->ws_host + kV6ProbeYOff, 0, y_bytes);
  if (nc16_hal_batch_begin(c->hal) != 0) {
    SetDecodeError(nc16_hal_last_error());
    nc16_hal_free_buffer(c->hal, xb);
    return -1;
  }
  const int rc = c->DispatchDenseLinearEx(*d, xb, 0ULL, x_bytes, c->ws_buf,
                                          kV6ProbeYOff, y_bytes, n_tokens,
                                          /*add_flag=*/0,
                                          /*barrier_after=*/1,
                                          /*wl=*/nullptr, /*rl=*/nullptr,
                                          combine_mode);
  if (rc != 0) {
    // Abandon the recording so the next probe call can start a fresh batch.
    nc16_hal_batch_submit_and_wait(c->hal);
    nc16_hal_free_buffer(c->hal, xb);
    return rc;
  }
  if (nc16_hal_batch_submit_and_wait(c->hal) != 0) {
    SetDecodeError(nc16_hal_last_error());
    nc16_hal_free_buffer(c->hal, xb);
    return -1;
  }
  std::memcpy(y_host, c->ws_host + kV6ProbeYOff, y_bytes);
  nc16_hal_free_buffer(c->hal, xb);
  return 0;
}

void* nc16_decode_v6_moe_probe_ctx(void* hal, void* slab_pool_buf,
                                   uint64_t slab_pool_bytes,
                                   uint64_t slot_stride, void* dense_buf,
                                   const uint64_t* lut_offsets, uint32_t n_luts,
                                   const nc16_decode_kernels_t* kernels,
                                   const int32_t* eids, uint32_t n_probe_slots,
                                   uint32_t n_experts) {
  if (!hal || !slab_pool_buf || !dense_buf || !lut_offsets || !kernels ||
      !eids || n_probe_slots == 0 || n_probe_slots > kV6MoeMaxSubset ||
      n_experts == 0 || n_luts > NC16_DECODE_MAX_TABLES ||
      slot_stride < NC16_PAGE_ALIGN ||
      slab_pool_bytes < (uint64_t)n_probe_slots * slot_stride) {
    return nullptr;
  }
  for (uint32_t i = 0; i < n_probe_slots; ++i) {
    if (eids[i] < 0 || (uint32_t)eids[i] >= n_experts) return nullptr;
  }
  DecodeContext* c = new DecodeContext();
  c->hal = hal;
  c->archive_version = NC16_VERSION_V6;
  c->slab_pool_buf = slab_pool_buf;
  c->slab_pool_bytes = slab_pool_bytes;
  c->slab_pool_host =
      static_cast<uint8_t*>(nc16_hal_buffer_host_ptr(slab_pool_buf));
  c->dense_buf = dense_buf;
  c->dense_buf_bytes = nc16_hal_buffer_size(dense_buf);
  c->dense_host = static_cast<uint8_t*>(nc16_hal_buffer_host_ptr(dense_buf));
  c->kernels = *kernels;
  c->n_experts = n_experts;
  c->topk = kV6MoeMaxSubset;  // slot_k < topk for every probe slot
  c->expert_latent_dim = 768;
  if (!c->slab_pool_host || !c->dense_host) {
    delete c;
    return nullptr;
  }
  for (uint32_t i = 0; i < n_luts; ++i) {
    c->lut_offs[i] = lut_offsets[i];
    c->lut_valid[i] = 1u;
  }
  for (uint32_t i = 0; i < n_probe_slots; ++i) {
    c->slot_byte_off.push_back((uint64_t)i * slot_stride);
    nc16_expert_toc_entry_t e;
    e.file_offset = 0;
    e.slab_bytes = static_cast<uint32_t>(slot_stride);  // probe: slot == slab span
    e.moe_idx = 0;
    e.expert_idx = static_cast<uint16_t>(eids[i]);
    c->expert_toc.push_back(e);
  }
  c->slab_num_slots = n_probe_slots;

  // scratch workspace with production-sized slices
  uint64_t off = 0;
  auto next = [&off](uint64_t n) {
    const uint64_t o = off;
    off = nc16_align_up(off + n, 256ULL);
    return o;
  };
  const uint64_t o_h_lat = next(768ULL * 4ULL);
  const uint64_t o_h_act = next(kV6MoeProbeSlots * kV6MoeHActBytesPerSlot);
  const uint64_t o_top_w = next(kV6MoeProbeSlots * 4ULL);
  const uint64_t o_sc_desc = next(320ULL * 64ULL);
  const uint64_t o_w1_sc = next(kV6MoeProbeSlots * kV6MoeW1ScalesBytes);
  const uint64_t o_w2_sc = next(kV6MoeProbeSlots * kV6MoeW2ScalesBytes);
  const uint64_t o_slot_out =
      next(kV6MoeProbeSlots * kV6MoeMaxKSplit * kV6MoeSlotOutBytesPerSlot);
  const uint64_t o_routed_sum = next(768ULL * 4ULL);
  const uint64_t o_top_ids = next(kV6MoeProbeSlots * 4ULL);
  const uint64_t o_top_w6 = next(kV6MoeProbeSlots * 4ULL);
  const uint64_t o_desc = next((uint64_t)n_experts * 32ULL);
  const uint64_t o_desc_w2 = next((uint64_t)n_experts * 32ULL);
  const uint64_t o_xpose = next(kV6MoeProbeSlots * kV6MoeW2ScalesBytes);
  const uint64_t o_alive = next(kV6MoeProbeSlots * kV6MoeAliveStrideBytes);
  const uint64_t ws_bytes = nc16_align_up(off, NC16_PAGE_ALIGN);
  void* ws_host = nullptr;
  c->ws_buf = nc16_hal_alloc_buffer(hal, ws_bytes, NC16_PAGE_ALIGN, &ws_host);
  if (!c->ws_buf || !ws_host) {
    delete c;
    return nullptr;
  }
  c->ws_host = static_cast<uint8_t*>(ws_host);
  std::memset(c->ws_host, 0, ws_bytes);
  c->ws.h_lat = nc16_buf_slice_t{o_h_lat, 768ULL * 4ULL};
  c->ws.h_act = nc16_buf_slice_t{o_h_act, kV6MoeProbeSlots * kV6MoeHActBytesPerSlot};
  c->ws.top_w = nc16_buf_slice_t{o_top_w, kV6MoeProbeSlots * 4ULL};
  c->ws.v5_sc_desc = nc16_buf_slice_t{o_sc_desc, 320ULL * 64ULL};
  c->ws.v5_w1_scales = nc16_buf_slice_t{o_w1_sc, kV6MoeProbeSlots * kV6MoeW1ScalesBytes};
  c->ws.v5_w2_scales = nc16_buf_slice_t{o_w2_sc, kV6MoeProbeSlots * kV6MoeW2ScalesBytes};
  c->ws.slot_out = nc16_buf_slice_t{o_slot_out,
      kV6MoeProbeSlots * kV6MoeMaxKSplit * kV6MoeSlotOutBytesPerSlot};
  c->ws.routed_sum = nc16_buf_slice_t{o_routed_sum, 768ULL * 4ULL};
  c->ws.v6_top_ids = nc16_buf_slice_t{o_top_ids, kV6MoeProbeSlots * 4ULL};
  c->ws.v6_top_w = nc16_buf_slice_t{o_top_w6, kV6MoeProbeSlots * 4ULL};
  c->ws.v6_huf_desc = nc16_buf_slice_t{o_desc, (uint64_t)n_experts * 32ULL};
  c->ws.v6_huf_desc_w2 =
      nc16_buf_slice_t{o_desc_w2, (uint64_t)n_experts * 32ULL};
  c->ws.v6_w2_xpose = nc16_buf_slice_t{o_xpose, kV6MoeProbeSlots * kV6MoeW2ScalesBytes};
  c->ws.v6_alive_idx = nc16_buf_slice_t{o_alive, kV6MoeProbeSlots * kV6MoeAliveStrideBytes};
  return c;
}

void nc16_decode_v6_moe_probe_ctx_destroy(void* ctx) {
  if (!ctx) return;
  DecodeContext* c = static_cast<DecodeContext*>(ctx);
  if (c->ws_buf) nc16_hal_free_buffer(c->hal, c->ws_buf);
  delete c;
}

int nc16_decode_v6_moe_probe(void* ctx, uint32_t count,
                             const float* top_w_host, const float* lat_host,
                             float* h_host, float* out_host) {
  if (!ctx || !top_w_host || !lat_host || !h_host || !out_host) return -1;
  DecodeContext* c = static_cast<DecodeContext*>(ctx);
  if (count == 0 || count > c->slab_num_slots || count > kV6MoeMaxSubset) {
    SetDecodeError("v6 moe probe bad count");
    return -1;
  }
  SlotDispatchInfo subset[kV6MoeMaxSubset];
  for (uint32_t i = 0; i < count; ++i) {
    const uint64_t s_base = c->SlotBaseOff(static_cast<int32_t>(i));
    nc16_expert_slab_hdr_t sh;
    std::memcpy(&sh, c->slab_pool_host + s_base, sizeof(sh));
    if (sh.magic != NC16_SLAB_MAGIC) {
      SetDecodeError("v6 moe probe slab magic mismatch");
      return -1;
    }
    subset[i] = SlotDispatchInfo{static_cast<int32_t>(i), static_cast<int32_t>(i),
                                 static_cast<int32_t>(i), sh};
    c->WsF32(c->ws.top_w)[i] = top_w_host[i];
  }
  std::memcpy(c->ws_host + c->ws.h_lat.off, lat_host, 768ULL * 4ULL);
  c->cur_moe_is_v6 = false;
  c->v6_next_slot = 0;
  c->v6_last_count = 0;
  if (nc16_hal_batch_begin(c->hal) != 0) {
    SetDecodeError(nc16_hal_last_error());
    return -1;
  }
  if (c->DispatchMoeExpertsW1(subset, count, /*barrier_after_last=*/1,
                              /*scales_already_decoded=*/false) != 0)
    return -1;
  if (c->DispatchMoeExpertsW2(subset, count, /*barrier_after_last=*/1,
                              /*scales_already_decoded=*/false) != 0)
    return -1;
  const uint64_t n_comb = c->cur_moe_combine_slots;
  if (!c->cur_moe_is_v6 || n_comb == 0 || !c->kernels.tans_mxfp4_w2_combine) {
    SetDecodeError("v6 moe probe combine state invalid");
    return -1;
  }
  const uint64_t c_sc[1] = {n_comb};
  void* const c_bufs[2] = {c->ws_buf, c->ws_buf};
  const uint64_t c_offs[2] = {c->ws.slot_out.off, c->ws.routed_sum.off};
  const uint64_t c_lens[2] = {n_comb * 768ULL * 4ULL, c->ws.routed_sum.len};
  if (c->Dispatch(c->kernels.tans_mxfp4_w2_combine, 3, 1, 1, c_sc, 1, c_bufs,
                  c_offs, c_lens, 2, /*barrier_after=*/1) != 0)
    return -1;
  if (nc16_hal_batch_submit_and_wait(c->hal) != 0) {
    SetDecodeError(nc16_hal_last_error());
    return -1;
  }
  std::memcpy(h_host, c->ws_host + c->ws.h_act.off,
              (uint64_t)count * kV6MoeHActBytesPerSlot);
  std::memcpy(out_host, c->ws_host + c->ws.routed_sum.off, 768ULL * 4ULL);
  return 0;
}

int nc16_decode_v6_moe_probe_dump(void* ctx, int region, uint64_t off,
                                  uint64_t len, void* out) {
  if (!ctx || !out) return -1;
  auto* c = static_cast<DecodeContext*>(ctx);
  const nc16_buf_slice_t* s = nullptr;
  switch (region) {
    case 0: s = &c->ws.v5_w1_scales; break;
    case 1: s = &c->ws.v5_w2_scales; break;
    case 2: s = &c->ws.h_act; break;
    case 3: s = &c->ws.v5_sc_desc; break;
    case 4: s = &c->ws.v6_huf_desc; break;
    case 5: s = &c->ws.slot_out; break;
    case 6: s = &c->ws.routed_sum; break;
    case 7: s = &c->ws.v6_huf_desc_w2; break;
    case 8: s = &c->ws.v6_w2_xpose; break;
    default: return -1;
  }
  if (off > s->len || len > s->len - off) return -1;
  std::memcpy(out, c->ws_host + s->off + off, len);
  return 0;
}

uint64_t nc16_decode_tap_capture_bytes(void) {
  // [5][3072] f32 x_norm slots + [8] i32 meta + [28][16] i32 router mirror,
  // each 256-byte aligned (matches the ComputeK1AuxLayout tail reservation).
  uint64_t cur = 0;
  auto alloc = [&](uint64_t len) {
    cur = nc16_align_up(cur + len, 256ULL);
  };
  alloc(5ULL * 3072ULL * sizeof(float));
  alloc(8ULL * sizeof(int32_t));
  alloc(28ULL * 16ULL * sizeof(int32_t));
  alloc(16ULL * 5ULL * 3072ULL * sizeof(float));
  return cur;
}

int nc16_decode_read_taps(void* ctx, float* out_xnorm, int32_t* out_router,
                          int32_t* out_meta) {
  if (!ctx || !out_xnorm || !out_router || !out_meta) return -1;
  auto* c = static_cast<DecodeContext*>(ctx);
  if (!c->tap_capture_enabled || !c->k1_aux_host ||
      c->gpu_tap_xnorm_off == 0) {
    SetDecodeError("nc16_decode_read_taps: tap capture not enabled");
    return -1;
  }
  // x_norm slots: straight from the host-mapped capture area (GPU wrote them
  // via nc16_tap_copy dispatches chained into the token's command buffer; the
  // caller must call after the token step's GPU work has completed).
  std::memcpy(out_xnorm, c->k1_aux_host + c->gpu_tap_xnorm_off,
              5ULL * 3072ULL * sizeof(float));
  // router IDs: warm 1-CB tokens logged GPU-side at gpu_route_log_off; the
  // normal pipelined path mirrored host-side into tap_router_host. meta[4]
  // records which path the last token took (1 = chained 1-CB).
  const int32_t* meta =
      reinterpret_cast<const int32_t*>(c->k1_aux_host + c->gpu_tap_meta_off);
  if (meta[4] == 1) {
    const int32_t* rlog = reinterpret_cast<const int32_t*>(
        c->k1_aux_host + c->gpu_route_log_off);
    std::memcpy(out_router, rlog, 28ULL * 16ULL * sizeof(int32_t));
  } else {
    std::memcpy(out_router, c->tap_router_host,
                28ULL * 16ULL * sizeof(int32_t));
  }
  // meta: token_id, token_pos, valid mask, topk, path flag. meta[2] is the
  // host-tracked bitmask of tap slots captured by this token's recording
  // (bit 4 = slot-4 final readout), restored from the cached-CB record on
  // reusable 1-CB replay tokens.
  out_meta[0] = meta[0];
  out_meta[1] = meta[1];
  out_meta[2] = static_cast<int32_t>(c->tap_valid_mask);
  out_meta[3] = meta[3];
  out_meta[4] = meta[4];
  out_meta[5] = meta[5];
  out_meta[6] = meta[6];
  out_meta[7] = meta[7];
  return 0;
}

int nc16_decode_read_taps_h(void* ctx, float* out_h_lat) {
  if (!ctx || !out_h_lat) return -1;
  auto* c = static_cast<DecodeContext*>(ctx);
  if (!c->tap_capture_enabled) {
    SetDecodeError("nc16_decode_read_taps_h: tap capture not enabled");
    return -1;
  }
  // Normal-path MoE latent mirror: the exact bf16-rounded h_lat[768] per MoE
  // layer that the router consumed and PredictLayer received this token.
  // Warm 1-CB tokens log latents GPU-side instead (meta[4] == 1) and are not
  // mirrored here, so callers must check meta[4] == 0 before trusting a row.
  std::memcpy(out_h_lat, c->tap_h_lat_host, sizeof(c->tap_h_lat_host));
  return 0;
}

}  // extern "C"
