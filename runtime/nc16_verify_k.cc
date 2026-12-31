// Copyright 2026 NemoChonk-16G Contributors
// nc16_verify_k.cc: modular split of nc16_decode_step.cc (behavior-identical).
#include "nc16_decode_internal.h"

#pragma GCC visibility push(hidden)
namespace nc16_decode_internal {

void DecodeContext::RunRlsReplayBody(uint32_t commit_moes, int64_t cache_tok,
                      const int32_t* rlog, const float* hlog) {
  for (uint32_t mi = 0; mi < commit_moes; ++mi) {
    const float* hl_m = hlog + static_cast<size_t>(mi) * 768u;
    const int32_t* t10_m = rlog + static_cast<size_t>(mi) * 16u;
    rls->PredictLayer(
        mi, hl_m,
        pred_all_buf.data() + static_cast<size_t>(mi) * n_experts);
    if (mi == 0) {
      cache->BeginToken(cache_tok, pred_all_buf.data());
    } else {
      cache->UpdateLayerPreds(static_cast<int32_t>(mi), pred_all_buf.data());
    }
    for (uint32_t sk = 0; sk < topk; ++sk) {
      const int32_t eid = t10_m[sk];
      const int32_t iid =
          expert_map[static_cast<size_t>(mi) * n_experts +
                     static_cast<size_t>(eid)];
      evicted_scratch.clear();
      (void)cache->Access(iid, &evicted_scratch);
    }
    rls->ObserveLayer(mi, hl_m, t10_m, topk);
  }
  rls->EndToken();
}

void DecodeContext::WaitAsyncRlsReplay() {
  if (!rls_replay_thread.joinable()) return;
  std::unique_lock<std::mutex> lk(rls_replay_mu);
  rls_replay_cv.wait(lk, [this] { return !rls_replay_busy; });
}

void DecodeContext::StartAsyncRlsReplay(uint32_t commit_moes, int64_t cache_tok,
                         const int32_t* rlog, const float* hlog) {
  if (!rls_replay_thread.joinable()) {
    rls_replay_stop = false;
    rls_replay_busy = false;
    rls_replay_thread = std::thread([this] {
      for (;;) {
        uint32_t cm = 0;
        int64_t ct = 0;
        {
          std::unique_lock<std::mutex> lk(rls_replay_mu);
          rls_replay_cv.wait(
              lk, [this] { return rls_replay_busy || rls_replay_stop; });
          if (rls_replay_stop && !rls_replay_busy) break;
          cm = rls_replay_commit_moes;
          ct = rls_replay_cache_tok;
        }
        RunRlsReplayBody(cm, ct, rls_replay_rlog, rls_replay_hlog);
        {
          std::lock_guard<std::mutex> lk(rls_replay_mu);
          rls_replay_busy = false;
        }
        rls_replay_cv.notify_all();
      }
    });
  }
  std::unique_lock<std::mutex> lk(rls_replay_mu);
  rls_replay_cv.wait(lk, [this] { return !rls_replay_busy; });
  rls_replay_commit_moes = commit_moes;
  rls_replay_cache_tok = cache_tok;
  std::memcpy(rls_replay_rlog, rlog,
              static_cast<size_t>(commit_moes) * 16u * sizeof(int32_t));
  std::memcpy(rls_replay_hlog, hlog,
              static_cast<size_t>(commit_moes) * 768u * sizeof(float));
  rls_replay_busy = true;
  lk.unlock();
  rls_replay_cv.notify_one();
}

void DecodeContext::StopAsyncRlsReplay() {
  if (!rls_replay_thread.joinable()) return;
  {
    std::lock_guard<std::mutex> lk(rls_replay_mu);
    rls_replay_stop = true;
  }
  rls_replay_cv.notify_all();
  rls_replay_thread.join();
}

const char* DecodeContext::BisectDir() {
  static const char* dir = std::getenv("NC16_VK_BISECT");
  return dir;
}

bool DecodeContext::BisectActive() const { return BisectDir() != nullptr; }

void DecodeContext::BisectWriteFile(const char* tag, const char* slice, const void* data,
                     uint64_t bytes) const {
  const char* dir = BisectDir();
  if (!dir || !data || bytes == 0) return;
  char path[640];
  std::snprintf(path, sizeof(path), "%s/%s_%s.bin", dir, tag, slice);
  if (FILE* f = std::fopen(path, "wb")) {
    std::fwrite(data, 1, static_cast<size_t>(bytes), f);
    std::fclose(f);
  }
}

void DecodeContext::BisectDumpSlices(const char* tag, bool from_vk) const {
  if (!BisectActive()) return;
  const uint8_t* base = from_vk ? vk_ws_host : ws_host;
  if (!base) return;
  const nc16_ws_layout_t& w = ws;
  const VkWsLayout& v = vk;
  auto dump = [&](const char* name, const nc16_buf_slice_t& s,
                  uint64_t bytes) {
    if (s.len >= bytes) BisectWriteFile(tag, name, base + s.off, bytes);
  };
  const uint64_t d4 = static_cast<uint64_t>(dim) * 4ULL;
  if (from_vk) {
    dump("streams", v.streams, 3ULL * d4);
    dump("x_norm", v.x_norm, d4);
    dump("routed_in", v.routed_in, d4);
    dump("router_logits", v.router_logits,
         static_cast<uint64_t>(n_experts) * 4ULL);
    dump("h_lat", v.h_lat, static_cast<uint64_t>(expert_latent_dim) * 4ULL);
    dump("top_w", v.top_w, static_cast<uint64_t>(topk) * 4ULL);
    dump("upd", v.upd, d4);
    dump("mlp_a", v.mlp_a, static_cast<uint64_t>(dense_ffn_dim) * 4ULL);
    dump("shared_out", v.shared_out, d4);
    dump("routed_out", v.routed_out, d4);
    dump("routed_sum", v.routed_sum,
         static_cast<uint64_t>(expert_latent_dim) * 4ULL);
    dump("routed_norm", v.routed_norm,
         static_cast<uint64_t>(expert_latent_dim) * 4ULL);
    dump("shared_in", v.shared_in, d4);
    dump("gdp_y", v.gdp_y, 1536ULL * 4ULL);
    dump("dsa_o", v.dsa_o, 4096ULL * 4ULL);
  } else {
    dump("streams", w.streams, 3ULL * d4);
    dump("x_norm", w.x_norm, d4);
    dump("routed_in", w.routed_in, d4);
    dump("router_logits", w.router_logits,
         static_cast<uint64_t>(n_experts) * 4ULL);
    dump("h_lat", w.h_lat, static_cast<uint64_t>(expert_latent_dim) * 4ULL);
    dump("top_w", w.top_w, static_cast<uint64_t>(topk) * 4ULL);
    dump("upd", w.upd, d4);
    dump("mlp_a", w.mlp_a, static_cast<uint64_t>(dense_ffn_dim) * 4ULL);
    dump("shared_out", w.shared_out, d4);
    dump("routed_out", w.routed_out, d4);
    dump("routed_sum", w.routed_sum,
         static_cast<uint64_t>(expert_latent_dim) * 4ULL);
    dump("routed_norm", w.routed_norm,
         static_cast<uint64_t>(expert_latent_dim) * 4ULL);
    dump("shared_in", w.shared_in, d4);
    dump("gdp_y", w.gdp_y, 1536ULL * 4ULL);
    dump("dsa_o", w.dsa_o, 4096ULL * 4ULL);
  }
}

bool DecodeContext::UseVkV6FastPath() const {
  if (!Nc16IsV6Family(archive_version) || !k1_aux_ready ||
      !kernels.vk_v6_ksplit_combine) {
    return false;
  }
  if (v7_wide_active()) {
    return kernels.v7_shk2_multi_vk4_b128 && kernels.v7_shk2_ksplit_vk4_b128;
  }
  return kernels.vk_v6_shk2_multi_k4 && kernels.vk_v6_shk2_ksplit_k4;
}

int DecodeContext::VkDispatchV6Combine(
    uint32_t k_cur, uint32_t n_out, uint32_t ks, int32_t mode,
    const nc16_buf_slice_t& part_vk, const nc16_buf_slice_t& add_vk,
    const nc16_buf_slice_t& wl, const nc16_buf_slice_t& rl,
    const nc16_buf_slice_t& y_vk, int barrier_after) {
  const uint32_t gx = (n_out + 63u) / 64u;
  const uint64_t sc[4] = {n_out, ks, I32ToU64(mode), F32ToU64(clamp_relu2)};
  const uint64_t p_len =
      static_cast<uint64_t>(k_cur) * static_cast<uint64_t>(ks) * n_out * 4ULL;
  const uint64_t y_len = static_cast<uint64_t>(k_cur) * n_out * 4ULL;
  const nc16_buf_slice_t safe_add = (add_vk.len > 0) ? add_vk : vk.upd;
  const nc16_buf_slice_t safe_wl = (wl.len > 0) ? wl : kvalues_mxfp4;
  const nc16_buf_slice_t safe_rl = (rl.len > 0) ? rl : kvalues_mxfp4;
  const nc16_buf_slice_t safe_y = (y_vk.len > 0) ? y_vk : vk.upd;
  void* const bufs[6] = {vk_ws_buf,     vk_ws_buf, param_f32_buf,
                         param_f32_buf, vk_ws_buf, vk_ws_buf};
  const uint64_t offs[6] = {part_vk.off, safe_add.off,  safe_wl.off,
                            safe_rl.off, vk.streams.off, safe_y.off};
  const uint64_t lens[6] = {p_len,
                            safe_add.len,
                            safe_wl.len,
                            safe_rl.len,
                            static_cast<uint64_t>(k_cur) * 3ULL * dim * 4ULL,
                            std::min<uint64_t>(safe_y.len, y_len)};
  return Dispatch(kernels.vk_v6_ksplit_combine, gx, k_cur, 1, sc, 4, bufs,
                  offs, lens, 6, barrier_after);
}

int DecodeContext::VkDispatchGdpSnapCopy(bool to_snap, int barrier_after) {
  if (!gdp_state_buf || !gdp_snap_buf || gdp_state_bytes == 0 ||
      !kernels.vk_v6_copy_vec4) {
    SetDecodeError("VkDispatchGdpSnapCopy: missing buffer or kernel");
    return -1;
  }
  const uint64_t n_vec4 = gdp_state_bytes / 16ULL;
  const uint32_t n_wg = static_cast<uint32_t>(
      std::min<uint64_t>((n_vec4 + 255ULL) / 256ULL, 512ULL));
  const uint64_t sc[1] = {n_vec4};
  void* const bufs[2] = {to_snap ? gdp_state_buf : gdp_snap_buf,
                         to_snap ? gdp_snap_buf : gdp_state_buf};
  const uint64_t offs[2] = {0ULL, 0ULL};
  const uint64_t lens[2] = {gdp_state_bytes, gdp_state_bytes};
  return Dispatch(kernels.vk_v6_copy_vec4, n_wg, 1, 1, sc, 1, bufs, offs, lens,
                  2, barrier_after);
}

int DecodeContext::VkDispatchV6TransposeX(uint32_t k_cur, uint32_t k_in,
                                          const nc16_buf_slice_t& x_vk,
                                          const nc16_buf_slice_t& xt_vk,
                                          int barrier_after) {
  const uint32_t kt_pad = (k_cur <= 8u) ? 8u : 16u;
  const uint64_t k4 = static_cast<uint64_t>(k_in) / 4ULL;
  const uint64_t tot = k4 * static_cast<uint64_t>(kt_pad);
  const uint32_t n_wg = static_cast<uint32_t>((tot + 255ULL) / 256ULL);
  const uint64_t sc[3] = {k4, k_cur, kt_pad};
  void* const bufs[2] = {vk_ws_buf, vk_ws_buf};
  const uint64_t offs[2] = {x_vk.off, xt_vk.off};
  const uint64_t lens[2] = {static_cast<uint64_t>(k_cur) * k_in * 4ULL,
                            static_cast<uint64_t>(kt_pad) * k_in * 4ULL};
  return Dispatch(kernels.vk_v6_transpose_x, n_wg, 1, 1, sc, 3, bufs, offs,
                  lens, 2, barrier_after);
}

int DecodeContext::VkDispatchV6Shk2Multi(uint32_t k_cur, const K1MultiDesc& md,
                                         uint32_t tot_y_stride,
                                         const nc16_buf_slice_t& x_vk,
                                         const nc16_buf_slice_t& y_vk,
                                         const nc16_buf_slice_t& part_vk,
                                         int barrier_after,
                                         bool x_already_transposed) {
  const bool is_v7 = md.is_v7 && v7_wide_active();
  const uint32_t gx =
      is_v7 ? ((md.tot_grps + 3u) / 4u) : ((md.tot_grps + 1u) / 2u);
  const bool need_xt = (k_cur >= 5u && kernels.vk_v6_transpose_x);
  const uint32_t kt_pad = (k_cur <= 8u) ? 8u : 16u;
  uint64_t x_off_use = x_vk.off;
  uint64_t x_len = static_cast<uint64_t>(k_cur) * md.k_in * 4ULL;
  if (need_xt) {
    if (!x_already_transposed) {
      if (VkDispatchV6TransposeX(k_cur, md.k_in, x_vk, vk.mlp_z, 1) != 0)
        return -1;
      x_off_use = vk.mlp_z.off;
    }
    x_len = static_cast<uint64_t>(kt_pad) * md.k_in * 4ULL;
  }
  if (md.ks > 1u && md.chk_len > 0 && md.tot_rows > 0) {
    const uint64_t p_len = static_cast<uint64_t>(k_cur) * md.ks *
                           static_cast<uint64_t>(tot_y_stride) * 4ULL;
    void* const ks_k1 =
        is_v7 ? kernels.v7_shk2_ksplit_b128 : kernels.v6_shk2_ksplit;
    if (k_cur == 1u && ks_k1) {
      const uint64_t sc[5] = {md.n_tensors, md.k_in, tot_y_stride, md.tot_rows,
                              dense_buf_bytes};
      void* const bufs[5] = {vk_ws_buf, k1_aux_buf, k1_aux_buf, dense_buf,
                             vk_ws_buf};
      const uint64_t offs[5] = {x_vk.off, md.tdesc_off, md.chk_off, 0ULL,
                                part_vk.off};
      const uint64_t lens[5] = {x_len, md.tdesc_len, md.chk_len,
                                dense_buf_bytes, p_len};
      if (Dispatch(ks_k1, gx, md.ks, 1, sc, 5, bufs, offs, lens, 5, 1) != 0)
        return -1;
    } else {
      void* const ks_k4 =
          is_v7 ? kernels.v7_shk2_ksplit_vk4_b128 : kernels.vk_v6_shk2_ksplit_k4;
      void* const ks_k8 =
          is_v7 ? kernels.v7_shk2_ksplit_vk8_b128 : kernels.vk_v6_shk2_ksplit_k8;
      void* const ks_k16 = is_v7 ? kernels.v7_shk2_ksplit_vk16_b128
                                 : kernels.vk_v6_shk2_ksplit_k16;
      void* kk = ks_k4;
      uint32_t kt = 4u;
      if (k_cur <= 4u && ks_k4) {
        kk = ks_k4;
        kt = 4u;
      } else if (k_cur <= 8u && ks_k8) {
        kk = ks_k8;
        kt = 8u;
      } else if (ks_k16) {
        kk = ks_k16;
        kt = 16u;
      } else if (ks_k8) {
        kk = ks_k8;
        kt = 8u;
      }
      const uint32_t gz = (k_cur + kt - 1u) / kt;
      const uint64_t sc[6] = {md.n_tensors, md.k_in, tot_y_stride, md.tot_rows,
                              k_cur, dense_buf_bytes};
      void* const bufs[5] = {vk_ws_buf, k1_aux_buf, k1_aux_buf, dense_buf,
                             vk_ws_buf};
      const uint64_t offs[5] = {x_off_use, md.tdesc_off, md.chk_off, 0ULL,
                                part_vk.off};
      const uint64_t lens[5] = {x_len, md.tdesc_len, md.chk_len,
                                dense_buf_bytes, p_len};
      if (Dispatch(kk, gx, md.ks, gz, sc, 6, bufs, offs, lens, 5, 1) != 0)
        return -1;
    }
    return VkDispatchV6Combine(k_cur, tot_y_stride, md.ks, 0, part_vk, vk.upd,
                               {}, {}, y_vk, barrier_after);
  }
  const uint64_t y_len =
      static_cast<uint64_t>(k_cur) * static_cast<uint64_t>(tot_y_stride) * 4ULL;
  void* const m_k1 =
      is_v7 ? kernels.v7_shk2_multi_b128 : kernels.v6_shk2_multi;
  if (k_cur == 1u && m_k1) {
    const uint64_t sc[5] = {md.n_tensors, md.k_in, tot_y_stride, md.tot_grps,
                            dense_buf_bytes};
    void* const bufs[4] = {vk_ws_buf, k1_aux_buf, dense_buf, vk_ws_buf};
    const uint64_t offs[4] = {x_vk.off, md.tdesc_off, 0ULL, y_vk.off};
    const uint64_t lens[4] = {x_len, md.tdesc_len, dense_buf_bytes, y_len};
    return Dispatch(m_k1, gx, 1, 1, sc, 5, bufs, offs, lens, 4, barrier_after);
  }
  void* const m_k4 =
      is_v7 ? kernels.v7_shk2_multi_vk4_b128 : kernels.vk_v6_shk2_multi_k4;
  void* const m_k8 =
      is_v7 ? kernels.v7_shk2_multi_vk8_b128 : kernels.vk_v6_shk2_multi_k8;
  void* const m_k16 =
      is_v7 ? kernels.v7_shk2_multi_vk16_b128 : kernels.vk_v6_shk2_multi_k16;
  void* mk = m_k4;
  uint32_t kt = 4u;
  if (k_cur <= 4u && m_k4) {
    mk = m_k4;
    kt = 4u;
  } else if (k_cur <= 8u && m_k8) {
    mk = m_k8;
    kt = 8u;
  } else if (m_k16) {
    mk = m_k16;
    kt = 16u;
  } else if (m_k8) {
    mk = m_k8;
    kt = 8u;
  }
  const uint32_t gy = (k_cur + kt - 1u) / kt;
  const uint64_t sc[6] = {md.n_tensors, md.k_in, tot_y_stride, md.tot_grps,
                          k_cur, dense_buf_bytes};
  void* const bufs[4] = {vk_ws_buf, k1_aux_buf, dense_buf, vk_ws_buf};
  const uint64_t offs[4] = {x_off_use, md.tdesc_off, 0ULL, y_vk.off};
  const uint64_t lens[4] = {x_len, md.tdesc_len, dense_buf_bytes, y_len};
  return Dispatch(mk, gx, gy, 1, sc, 6, bufs, offs, lens, 4, barrier_after);
}

int DecodeContext::VkDispatchV6Shk2KsplitOnly(
    uint32_t k_cur, const nc16_dense_lin_desc_t& d, const K1KsplitEntry& ke,
    const nc16_buf_slice_t& x_vk, const nc16_buf_slice_t& part_vk,
    int barrier_after, bool x_already_transposed) {
  const bool is_v7 =
      v7_wide_active() && ((d.flags & NC16_TD_FLAG_V7_SHK2_B128) != 0);
  const uint32_t gx = is_v7 ? ((((d.n_out + 31u) / 32u) + 3u) / 4u)
                            : ((((d.n_out + 63u) / 64u) + 1u) / 2u);
  const bool need_xt = (k_cur >= 5u && kernels.vk_v6_transpose_x);
  const uint32_t kt_pad = (k_cur <= 8u) ? 8u : 16u;
  uint64_t x_off_use = x_vk.off;
  uint64_t x_len = static_cast<uint64_t>(k_cur) * d.k_in * 4ULL;
  if (need_xt) {
    if (!x_already_transposed) {
      if (VkDispatchV6TransposeX(k_cur, d.k_in, x_vk, vk.mlp_z, 1) != 0)
        return -1;
      x_off_use = vk.mlp_z.off;
    }
    x_len = static_cast<uint64_t>(kt_pad) * d.k_in * 4ULL;
  }
  const uint64_t p_len =
      static_cast<uint64_t>(k_cur) * static_cast<uint64_t>(ke.ks) * d.n_out *
      4ULL;
  void* const ks_k1 =
      is_v7 ? kernels.v7_shk2_ksplit_b128 : kernels.v6_shk2_ksplit;
  if (k_cur == 1u && ks_k1) {
    const uint64_t sc[5] = {1ULL, d.k_in, d.n_out, d.n_out, dense_buf_bytes};
    void* const bufs[5] = {vk_ws_buf, k1_aux_buf, k1_aux_buf, dense_buf,
                           vk_ws_buf};
    const uint64_t offs[5] = {x_vk.off, ke.tdesc_off, ke.chk_off, 0ULL,
                              part_vk.off};
    const uint64_t lens[5] = {x_len, 64ULL, ke.chk_len, dense_buf_bytes, p_len};
    return Dispatch(ks_k1, gx, ke.ks, 1, sc, 5, bufs, offs, lens, 5,
                    barrier_after);
  }
  void* const ks_k4 =
      is_v7 ? kernels.v7_shk2_ksplit_vk4_b128 : kernels.vk_v6_shk2_ksplit_k4;
  void* const ks_k8 =
      is_v7 ? kernels.v7_shk2_ksplit_vk8_b128 : kernels.vk_v6_shk2_ksplit_k8;
  void* const ks_k16 =
      is_v7 ? kernels.v7_shk2_ksplit_vk16_b128 : kernels.vk_v6_shk2_ksplit_k16;
  void* kk = ks_k4;
  uint32_t kt = 4u;
  if (k_cur <= 4u && ks_k4) {
    kk = ks_k4;
    kt = 4u;
  } else if (k_cur <= 8u && ks_k8) {
    kk = ks_k8;
    kt = 8u;
  } else if (ks_k16) {
    kk = ks_k16;
    kt = 16u;
  } else if (ks_k8) {
    kk = ks_k8;
    kt = 8u;
  }
  const uint32_t gz = (k_cur + kt - 1u) / kt;
  const uint64_t sc[6] = {1ULL, d.k_in, d.n_out, d.n_out, k_cur,
                          dense_buf_bytes};
  void* const bufs[5] = {vk_ws_buf, k1_aux_buf, k1_aux_buf, dense_buf,
                         vk_ws_buf};
  const uint64_t offs[5] = {x_off_use, ke.tdesc_off, ke.chk_off, 0ULL,
                            part_vk.off};
  const uint64_t lens[5] = {x_len, 64ULL, ke.chk_len, dense_buf_bytes, p_len};
  return Dispatch(kk, gx, ke.ks, gz, sc, 6, bufs, offs, lens, 5, barrier_after);
}

bool DecodeContext::UseVkMegakernel() const {
  // Always-on for v7 K>=2 (#1091): live-verified faster than baseline across
  // K=2,4,8,16. Zero env toggle, zero silent fallback (missing handles hard-error).
  return v7_wide_active() && gpu_v7_ctrl0_off != 0 &&
         kernels.v7_shk2_ksplit_vk4_b128 != nullptr &&
         kernels.v7_shk2_ksplit_vk8_b128 != nullptr &&
         kernels.v7_shk2_ksplit_vk16_b128 != nullptr &&
         kernels.v7_shk2_ksplit_fused_vk4_b128 != nullptr &&
         kernels.v7_shk2_ksplit_fused_vk8_b128 != nullptr &&
         kernels.v7_shk2_ksplit_fused_vk16_b128 != nullptr &&
         kernels.vk_hc_read_norm_dual != nullptr &&
         kernels.vk_hc_read_norm_xt != nullptr &&
         kernels.vk_w2_combine_rmsnorm_xt != nullptr &&
         kernels.vk_gdp_step_xt != nullptr &&
         kernels.vk_dsa_kv_append != nullptr &&
         kernels.vk_dsa_decode_causal != nullptr;
}

int DecodeContext::VkDispatchV7Shk2Fused(
    uint32_t k_cur, uint32_t n_tensors, uint32_t k_in, uint32_t tot_y,
    uint32_t tot_rows, uint32_t tot_waves, uint32_t ks, int32_t mode,
    uint64_t tdesc_off, uint64_t chk_off, uint64_t chk_len,
    const nc16_buf_slice_t& x_vk, const nc16_buf_slice_t& part_vk,
    uint32_t ctrl_slot, const nc16_buf_slice_t& wl, const nc16_buf_slice_t& rl,
    const nc16_buf_slice_t& y_vk, int barrier_after,
    bool x_already_transposed) {
  // Live-profiled (#1091): for K>=2 with ks>1, the zero-atomic 8 KB unfused
  // v7_shk2_ksplit_vk{4,8,16}_b128 + parallel [ceil(tot_y/64) x k_cur]
  // VkDispatchV6Combine (fusing mode=0/1/2/4 epilogue) beats the atomic
  // persistent-fused SHK2 kernel by 5-20% across all shapes while preserving
  // all 6 nc16_vk_megakernel.loom fusions (dual HC read, direct x_T, GDP, DSA).
  // When ks == 1, v7_shk2_ksplit_fused_vk{4,8,16}_b128 takes the zero-atomic
  // ks_is_1 direct-write fast path in 1 dispatch.
  if (ks == 1u) {
    void* fk = (k_cur <= 4u)
                   ? kernels.v7_shk2_ksplit_fused_vk4_b128
                   : ((k_cur <= 8u) ? kernels.v7_shk2_ksplit_fused_vk8_b128
                                    : kernels.v7_shk2_ksplit_fused_vk16_b128);
    const uint32_t fkt = (k_cur <= 4u) ? 4u : ((k_cur <= 8u) ? 8u : 16u);
    const bool need_xt = (k_cur >= 5u);
    uint64_t x_off_use = x_vk.off;
    uint64_t x_len = static_cast<uint64_t>(k_cur) * k_in * 4ULL;
    if (need_xt) {
      if (!x_already_transposed) {
        if (VkDispatchV6TransposeX(k_cur, k_in, x_vk, vk.mlp_z, 1) != 0)
          return -1;
        x_off_use = vk.mlp_z.off;
      }
      x_len = static_cast<uint64_t>(fkt) * k_in * 4ULL;
    }
    const uint32_t n_wg = (tot_waves + 3u) / 4u;
    const uint64_t ctrl_off =
        (ctrl_slot == 0u) ? gpu_v7_ctrl0_off : gpu_v7_ctrl1_off;
    const nc16_buf_slice_t safe_wl = (wl.len > 0) ? wl : kvalues_mxfp4;
    const nc16_buf_slice_t safe_rl = (rl.len > 0) ? rl : kvalues_mxfp4;
    const nc16_buf_slice_t safe_y = (y_vk.len > 0) ? y_vk : vk.upd;
    const uint64_t safe_chk_off = (chk_len > 0) ? chk_off : tdesc_off;
    const uint64_t safe_chk_len = (chk_len > 0) ? chk_len : 64ULL;
    const uint64_t sc[10] = {n_tensors,
                             k_in,
                             tot_y,
                             tot_rows,
                             dense_buf_bytes,
                             tot_waves,
                             1ULL,
                             k_cur,
                             I32ToU64(mode),
                             F32ToU64(clamp_relu2)};
    void* const bufs[10] = {vk_ws_buf,     k1_aux_buf,    k1_aux_buf,
                            dense_buf,     vk_ws_buf,     k1_aux_buf,
                            param_f32_buf, param_f32_buf, vk_ws_buf,
                            vk_ws_buf};
    const uint64_t offs[10] = {x_off_use,    tdesc_off,   safe_chk_off,
                               0ULL,         part_vk.off, ctrl_off,
                               safe_wl.off,  safe_rl.off, vk.streams.off,
                               safe_y.off};
    const uint64_t lens[10] = {
        x_len,
        static_cast<uint64_t>(n_tensors) * 64ULL,
        safe_chk_len,
        dense_buf_bytes,
        std::max<uint64_t>(part_vk.len, 128ULL),
        4096ULL,
        safe_wl.len,
        safe_rl.len,
        static_cast<uint64_t>(k_cur) * 3ULL * dim * 4ULL,
        std::max<uint64_t>(safe_y.len,
                           static_cast<uint64_t>(k_cur) * tot_y * 4ULL)};
    return Dispatch(fk, n_wg, 1, 1, sc, 10, bufs, offs, lens, 10,
                    barrier_after);
  }
  (void)ctrl_slot;
  void* kk = kernels.v7_shk2_ksplit_vk4_b128;
  uint32_t kt = 4u;
  if (k_cur <= 4u) {
    kk = kernels.v7_shk2_ksplit_vk4_b128;
    kt = 4u;
  } else if (k_cur <= 8u) {
    kk = kernels.v7_shk2_ksplit_vk8_b128;
    kt = 8u;
  } else {
    kk = kernels.v7_shk2_ksplit_vk16_b128;
    kt = 16u;
  }
  const bool need_xt = (k_cur >= 5u);
  uint64_t x_off_use = x_vk.off;
  uint64_t x_len = static_cast<uint64_t>(k_cur) * k_in * 4ULL;
  if (need_xt) {
    if (!x_already_transposed) {
      if (VkDispatchV6TransposeX(k_cur, k_in, x_vk, vk.mlp_z, 1) != 0)
        return -1;
      x_off_use = vk.mlp_z.off;
    }
    x_len = static_cast<uint64_t>(kt) * k_in * 4ULL;
  }
  const uint32_t gx = (tot_waves + 3u) / 4u;
  const uint32_t gz = (k_cur + kt - 1u) / kt;
  const uint64_t p_len = static_cast<uint64_t>(k_cur) *
                         static_cast<uint64_t>(ks) *
                         static_cast<uint64_t>(tot_y) * 4ULL;
  if (part_vk.len < p_len) {
    SetDecodeError("VkDispatchV7Shk2Fused: partial workspace too small");
    return -1;
  }
  const uint64_t safe_chk_off = (chk_len > 0) ? chk_off : tdesc_off;
  const uint64_t safe_chk_len = (chk_len > 0) ? chk_len : 64ULL;
  const uint64_t sc[6] = {n_tensors, k_in, tot_y, tot_rows, k_cur,
                          dense_buf_bytes};
  void* const bufs[5] = {vk_ws_buf, k1_aux_buf, k1_aux_buf, dense_buf,
                         vk_ws_buf};
  const uint64_t offs[5] = {x_off_use, tdesc_off, safe_chk_off, 0ULL,
                            part_vk.off};
  const uint64_t lens[5] = {
      x_len, static_cast<uint64_t>(n_tensors) * 64ULL, safe_chk_len,
      dense_buf_bytes, p_len};
  if (Dispatch(kk, gx, ks, gz, sc, 6, bufs, offs, lens, 5, 1) != 0) return -1;
  const nc16_buf_slice_t empty_add{};
  return VkDispatchV6Combine(k_cur, tot_y, ks, mode, part_vk, empty_add, wl,
                             rl, y_vk, barrier_after);
}

int DecodeContext::VkDispatchReadStreamsRmsNormDual(
    uint32_t k_cur, uint32_t kt_pad, const nc16_buf_slice_t& rl0,
    const nc16_buf_slice_t& nw0, const nc16_buf_slice_t& rl1,
    const nc16_buf_slice_t& nw1, const nc16_buf_slice_t& out0,
    const nc16_buf_slice_t& out1, int barrier_after) {
  const uint32_t n_y = (kt_pad > 0u) ? kt_pad : k_cur;
  const uint64_t sc[3] = {k_cur, kt_pad, F32ToU64(rms_eps)};
  void* const bufs[7] = {vk_ws_buf, param_f32_buf, dense_buf, param_f32_buf,
                         dense_buf, vk_ws_buf,     vk_ws_buf};
  const uint64_t offs[7] = {vk.streams.off, rl0.off,  nw0.off, rl1.off,
                            nw1.off,        out0.off, out1.off};
  const uint64_t lens[7] = {static_cast<uint64_t>(k_cur) * 3ULL * dim * 4ULL,
                            rl0.len,
                            nw0.len,
                            rl1.len,
                            nw1.len,
                            static_cast<uint64_t>(n_y) * dim * 4ULL,
                            static_cast<uint64_t>(n_y) * dim * 4ULL};
  return Dispatch(kernels.vk_hc_read_norm_dual, 1, n_y, 1, sc, 3, bufs, offs,
                  lens, 7, barrier_after);
}

int DecodeContext::VkDispatchReadStreamsRmsNormXt(
    uint32_t k_cur, uint32_t kt_pad, const nc16_buf_slice_t& rl,
    const nc16_buf_slice_t& nw, const nc16_buf_slice_t& out_xt,
    int barrier_after) {
  const uint64_t sc[2] = {k_cur, F32ToU64(rms_eps)};
  void* const bufs[4] = {vk_ws_buf, param_f32_buf, dense_buf, vk_ws_buf};
  const uint64_t offs[4] = {vk.streams.off, rl.off, nw.off, out_xt.off};
  const uint64_t lens[4] = {static_cast<uint64_t>(k_cur) * 3ULL * dim * 4ULL,
                            rl.len, nw.len,
                            static_cast<uint64_t>(kt_pad) * dim * 4ULL};
  return Dispatch(kernels.vk_hc_read_norm_xt, 1, kt_pad, 1, sc, 2, bufs, offs,
                  lens, 4, barrier_after);
}

int DecodeContext::VkDispatchGdpStepXt(int32_t gdp_idx,
                                       const nc16_block_desc_t& b,
                                       uint32_t n_steps, uint32_t kt_pad) {
  const auto& go = gdp_offs[gdp_idx];
  const uint64_t sc[2] = {n_steps, kt_pad};
  void* const bufs[12] = {vk_ws_buf,     dense_buf,     dense_buf,
                          dense_buf,     gdp_state_buf, gdp_state_buf,
                          gdp_state_buf, param_f32_buf, param_f32_buf,
                          dense_buf,     gdp_state_buf, vk_ws_buf};
  const uint64_t offs[12] = {vk.gdp_in_all[gdp_idx].off,
                             b.gdp_v_conv1d.off,
                             b.gdp_k_conv1d.off,
                             b.gdp_q_conv1d.off,
                             go.cv.off,
                             go.ck.off,
                             go.cq.off,
                             b.gdp_a_log.off,
                             b.gdp_dt_bias.off,
                             b.gdp_o_norm.off,
                             go.s.off,
                             vk.gdp_y.off};
  const uint64_t lens[12] = {static_cast<uint64_t>(n_steps) * 18624ULL * 4ULL,
                             b.gdp_v_conv1d.len,
                             b.gdp_k_conv1d.len,
                             b.gdp_q_conv1d.len,
                             go.cv.len,
                             go.ck.len,
                             go.cq.len,
                             b.gdp_a_log.len,
                             b.gdp_dt_bias.len,
                             b.gdp_o_norm.len,
                             go.s.len,
                             static_cast<uint64_t>(kt_pad) * 1536ULL * 4ULL};
  return Dispatch(kernels.vk_gdp_step_xt, 24, 1, 1, sc, 2, bufs, offs, lens, 12,
                  1);
}

int DecodeContext::VkDispatchDsaBatched(int32_t dsa_idx, uint32_t k_cur,
                                        uint32_t kt_pad,
                                        int32_t token_pos_start,
                                        const nc16_buf_slice_t& out_vk,
                                        int barrier_after) {
  const uint64_t hk_off = DsaHotKOff(dsa_idx);
  const uint64_t hv_off = DsaHotVOff(dsa_idx);
  const uint64_t layer_bytes = DsaLayerBytes();
  const uint64_t in_bytes = static_cast<uint64_t>(k_cur) * 4608ULL * 4ULL;
  const uint64_t app_sc[2] = {static_cast<uint64_t>(token_pos_start),
                              static_cast<uint64_t>(max_hot_kv_tokens)};
  void* const app_bufs[3] = {vk_ws_buf, dsa_hot_kv_buf, dsa_hot_kv_buf};
  const uint64_t app_offs[3] = {vk.dsa_in_all.off, hk_off, hv_off};
  const uint64_t app_lens[3] = {in_bytes, layer_bytes, layer_bytes};
  if (Dispatch(kernels.vk_dsa_kv_append, 1, k_cur, 1, app_sc, 2, app_bufs,
               app_offs, app_lens, 3, 1) != 0)
    return -1;
  const uint32_t n_y = (kt_pad > 0u) ? kt_pad : k_cur;
  const uint64_t dec_sc[4] = {k_cur, kt_pad,
                              static_cast<uint64_t>(token_pos_start),
                              static_cast<uint64_t>(max_hot_kv_tokens)};
  void* const dec_bufs[4] = {vk_ws_buf, dsa_hot_kv_buf, dsa_hot_kv_buf,
                             vk_ws_buf};
  const uint64_t dec_offs[4] = {vk.dsa_in_all.off, hk_off, hv_off, out_vk.off};
  const uint64_t dec_lens[4] = {in_bytes, layer_bytes, layer_bytes,
                                static_cast<uint64_t>(n_y) * 4096ULL * 4ULL};
  if (Dispatch(kernels.vk_dsa_decode_causal, 16, n_y, 1, dec_sc, 4, dec_bufs,
               dec_offs, dec_lens, 4, barrier_after) != 0)
    return -1;
  for (uint32_t t = 0; t < k_cur; ++t) {
    const int32_t tp = token_pos_start + static_cast<int32_t>(t);
    vk_pending_dsa_kv.push_back({dsa_idx, tp, tp, t});
  }
  return 0;
}

int DecodeContext::VkDispatchV6Dwz48Only(uint32_t k_cur,
                                         const nc16_dense_lin_desc_t& d,
                                         const nc16_buf_slice_t& x_vk,
                                         const nc16_buf_slice_t& part_vk,
                                         int barrier_after) {
  const uint32_t ks = 320u;
  const uint32_t n_part = 80u;
  const uint64_t k = static_cast<uint64_t>(d.k_in);
  const uint64_t col_off_len = k * 4ULL;
  const uint64_t base_col_off =
      d.s0_off + nc16_align_up(col_off_len, NC16_STREAM_ALIGN) +
      nc16_align_up(k * 2ULL, NC16_STREAM_ALIGN);
  const uint64_t p_len =
      static_cast<uint64_t>(k_cur) * n_part * 3072ULL * 4ULL;
  void* const bufs[7] = {vk_ws_buf, dense_buf, dense_buf, dense_buf,
                         dense_buf, dense_buf, vk_ws_buf};
  const uint64_t offs[7] = {x_vk.off,     lut_offs[d.table_id],
                            d.s0_off,     base_col_off,
                            d.s1_off,     d.s2_off,
                            part_vk.off};
  const uint64_t lens[7] = {static_cast<uint64_t>(k_cur) * k * 4ULL,
                            4096ULL,
                            col_off_len,
                            k,
                            d.s1_len,
                            d.s2_len,
                            p_len};
  if (k_cur == 1u && kernels.nc16_dwz48_w2_zskip) {
    const uint64_t sc[3] = {k, d.s1_len / 4ULL, ks};
    return Dispatch(kernels.nc16_dwz48_w2_zskip, n_part, 1, 1, sc, 3, bufs,
                    offs, lens, 7, barrier_after);
  }
  if (k_cur > 1u && k_cur <= 4u && kernels.vk_v6_dwz48_vk4) {
    const uint64_t sc[4] = {k, k_cur, d.s1_len / 4ULL, n_part};
    return Dispatch(kernels.vk_v6_dwz48_vk4, n_part, 1, 1, sc, 4, bufs, offs,
                    lens, 7, barrier_after);
  }
  if (k_cur > 1u && k_cur <= 8u && kernels.vk_v6_dwz48_vk8) {
    const uint64_t sc[4] = {k, k_cur, d.s1_len / 4ULL, n_part};
    return Dispatch(kernels.vk_v6_dwz48_vk8, n_part, 1, 1, sc, 4, bufs, offs,
                    lens, 7, barrier_after);
  }
  if (k_cur > 1u && kernels.vk_v6_dwz48_vk_fast) {
    const uint32_t gy = (k_cur + 15u) / 16u;
    const uint64_t sc[4] = {k, k_cur, d.s1_len / 4ULL, n_part};
    return Dispatch(kernels.vk_v6_dwz48_vk_fast, n_part, gy, 1, sc, 4, bufs,
                    offs, lens, 7, barrier_after);
  }
  const uint32_t gy = (k_cur + 3u) / 4u;
  const uint64_t sc[4] = {k, k_cur, d.s1_len / 4ULL, ks};
  return Dispatch(kernels.vk_v6_dwz48_w2_zskip, n_part, gy, 1, sc, 4, bufs,
                  offs, lens, 7, barrier_after);
}

int DecodeContext::VkDispatchV6GpuRouteBucket(uint32_t k_cur,
                                              uint32_t max_items,
                                              const nc16_block_desc_t& b,
                                              int barrier_after) {
  const uint64_t max_u = vk.u_tok_ids.len / 64ULL;
  const uint64_t w2_rel_base = vk.v6_w2_scales.off - vk.v6_w1_scales.off;
  const uint64_t sc[8] = {static_cast<uint64_t>(b.moe_idx),
                          k_cur,
                          n_experts,
                          topk,
                          max_items,
                          max_u,
                          w2_rel_base,
                          F32ToU64(route_scale)};
  void* const bufs[15] = {
      vk_ws_buf,     vk_ws_buf,     param_f32_buf, vk_ws_buf,  vk_ws_buf,
      vk_ws_buf,     vk_ws_buf,     vk_ws_buf,     vk_ws_buf,  k1_aux_buf,
      k1_aux_buf,    vk_ws_buf,     vk_ws_buf,     vk_ws_buf,  vk_ws_buf};
  const uint64_t offs[15] = {vk.h_lat.off,
                             vk.router_logits.off,
                             b.moe_router_biases.off,
                             vk.u_tok_ids.off,
                             vk.u_slot_ids.off,
                             vk.u_weights.off,
                             vk.v6_vk_e8_desc.off,
                             vk.u_desc.off,
                             vk.u_w2_desc.off,
                             gpu_item_to_slot_off,
                             gpu_slot_descs_off,
                             vk.vk_abort.off,
                             vk.vk_route_log.off,
                             vk.vk_h_lat_log.off,
                             vk.vk_u_cnt.off};
  const uint64_t lens[15] = {
      static_cast<uint64_t>(k_cur) * 768ULL * 4ULL,
      static_cast<uint64_t>(k_cur) * 512ULL * 4ULL,
      b.moe_router_biases.len,
      vk.u_tok_ids.len,
      vk.u_slot_ids.len,
      vk.u_weights.len,
      static_cast<uint64_t>(max_items) * 80ULL,
      static_cast<uint64_t>(max_items) * 64ULL,
      static_cast<uint64_t>(max_items) * 64ULL,
      28ULL * 512ULL * 4ULL,
      static_cast<uint64_t>(kGpuSlotDescMaxSlots) * 44ULL * 4ULL,
      16ULL,
      28ULL * static_cast<uint64_t>(k_cur) * 16ULL * 4ULL,
      28ULL * static_cast<uint64_t>(k_cur) * 768ULL * 4ULL,
      28ULL * 4ULL};
  return Dispatch(kernels.vk_v6_gpu_route_bucket, 1, 1, 1, sc, 8, bufs, offs,
                  lens, 15, barrier_after);
}

int DecodeContext::VkDispatchReadStreamsRmsNorm(uint32_t k_cur,
                                 const nc16_buf_slice_t& read_logit,
                                 const nc16_buf_slice_t& norm_w,
                                 const nc16_buf_slice_t& out_vk,
                                 int barrier_after) {
  const uint64_t st_stride = 3ULL * static_cast<uint64_t>(dim) * 4ULL;
  const uint64_t out_stride = static_cast<uint64_t>(dim) * 4ULL;
  const uint64_t sc[2] = {dim, F32ToU64(rms_eps)};
  if (kernels.vk_v6_hc_read_norm) {
    void* const bufs[4] = {vk_ws_buf, param_f32_buf, dense_buf, vk_ws_buf};
    const uint64_t offs[4] = {vk.streams.off, read_logit.off, norm_w.off,
                              out_vk.off};
    const uint64_t lens[4] = {static_cast<uint64_t>(k_cur) * st_stride,
                              read_logit.len, norm_w.len,
                              static_cast<uint64_t>(k_cur) * out_stride};
    return Dispatch(kernels.vk_v6_hc_read_norm, 1, k_cur, 1, sc, 2, bufs, offs,
                    lens, 4, barrier_after);
  }
  void* k = (enable_k1_megakernels && kernels.k1_hc_read_norm)
                ? kernels.k1_hc_read_norm
                : kernels.read_streams_rmsnorm;
  for (uint32_t t = 0; t < k_cur; ++t) {
    void* const bufs[4] = {vk_ws_buf, param_f32_buf, dense_buf, vk_ws_buf};
    const uint64_t offs[4] = {vk.streams.off + t * st_stride, read_logit.off,
                              norm_w.off, out_vk.off + t * out_stride};
    const uint64_t lens[4] = {st_stride, read_logit.len, norm_w.len,
                              out_stride};
    const int bar = (t + 1u == k_cur) ? barrier_after : 0;
    if (Dispatch(k, 1, 1, 1, sc, 2, bufs, offs, lens, 4, bar) != 0)
      return -1;
  }
  return 0;
}

int DecodeContext::VkDispatchWriteStreams(uint32_t k_cur,
                           const nc16_buf_slice_t& write_logit,
                           const nc16_buf_slice_t& ret_logit,
                           int barrier_after) {
  const uint32_t gx = (dim + 255u) / 256u;
  const uint64_t st_stride = 3ULL * static_cast<uint64_t>(dim) * 4ULL;
  const uint64_t upd_stride = static_cast<uint64_t>(dim) * 4ULL;
  const uint64_t sc[1] = {dim};
  if (kernels.vk_v6_write_streams) {
    void* const bufs[4] = {vk_ws_buf, vk_ws_buf, param_f32_buf, param_f32_buf};
    const uint64_t offs[4] = {vk.streams.off, vk.upd.off, write_logit.off,
                              ret_logit.off};
    const uint64_t lens[4] = {static_cast<uint64_t>(k_cur) * st_stride,
                              static_cast<uint64_t>(k_cur) * upd_stride,
                              write_logit.len, ret_logit.len};
    return Dispatch(kernels.vk_v6_write_streams, gx, k_cur, 1, sc, 1, bufs,
                    offs, lens, 4, barrier_after);
  }
  for (uint32_t t = 0; t < k_cur; ++t) {
    void* const bufs[4] = {vk_ws_buf, vk_ws_buf, param_f32_buf, param_f32_buf};
    const uint64_t offs[4] = {vk.streams.off + t * st_stride,
                              vk.upd.off + t * upd_stride, write_logit.off,
                              ret_logit.off};
    const uint64_t lens[4] = {st_stride, upd_stride, write_logit.len,
                              ret_logit.len};
    const int bar = (t + 1u == k_cur) ? barrier_after : 0;
    if (Dispatch(kernels.write_streams, gx, 1, 1, sc, 1, bufs, offs, lens, 4,
                 bar) != 0)
      return -1;
  }
  return 0;
}

int DecodeContext::VkDispatchMaybeAbliterate(uint32_t k_cur, const nc16_block_desc_t& b,
                              int32_t abliterate) {
  if (!abliterate || !ablit_buf || k_cur == 0) {
    return 0;
  }
  const uint64_t st_stride = 3ULL * static_cast<uint64_t>(dim) * 4ULL;
  if (b.ablit_v2 && kernels.abliterate_v2 && b.ablit_det_slice.len != 0 &&
      b.ablit_basis_slice.len != 0 && b.ablit_anchor_slice.len != 0) {
    const uint64_t sc[11] = {
        dim,
        static_cast<uint64_t>(b.ablit_rank),
        I32ToU64(abliterate),
        I32ToU64(b.ablit_norm_preserve_v2 ? 1 : 0),
        F32ToU64(b.ablit_tau_ref),
        F32ToU64(b.ablit_tau_harm),
        F32ToU64(b.ablit_alpha_v2),
        F32ToU64(b.ablit_ramp),
        F32ToU64(b.ablit_read_w[0]),
        F32ToU64(b.ablit_read_w[1]),
        F32ToU64(b.ablit_read_w[2]),
    };
    void* const bufs[4] = {vk_ws_buf, ablit_buf, ablit_buf, ablit_buf};
    const uint64_t offs[4] = {vk.streams.off, b.ablit_det_slice.off,
                              b.ablit_basis_slice.off,
                              b.ablit_anchor_slice.off};
    const uint64_t lens[4] = {st_stride * k_cur, b.ablit_det_slice.len,
                              b.ablit_basis_slice.len,
                              b.ablit_anchor_slice.len};
    return Dispatch(kernels.abliterate_v2, 1, k_cur, 1, sc, 11, bufs, offs,
                    lens, 4, 1);
  }
  if (b.ablit_rank <= 0 || b.ablit_slice.len == 0) {
    return 0;
  }
  const uint64_t sc[6] = {dim,
                          static_cast<uint64_t>(b.ablit_rank),
                          I32ToU64(1),
                          I32ToU64(ablit_norm_preserve ? 1 : 0),
                          F32ToU64(ablit_alpha),
                          F32ToU64(ablit_tau)};
  void* const bufs[2] = {vk_ws_buf, ablit_buf};
  const uint64_t offs[2] = {vk.streams.off, b.ablit_slice.off};
  const uint64_t lens[2] = {st_stride * k_cur, b.ablit_slice.len};
  return Dispatch(kernels.abliterate, 3, k_cur, 1, sc, 6, bufs, offs, lens,
                  2, 1);
}

int DecodeContext::VkDispatchGdpStepSeq(int32_t gdp_idx, const nc16_block_desc_t& b,
                         uint32_t n_steps) {
  const auto& go = gdp_offs[gdp_idx];
  const uint64_t gate_s = 1536ULL * 4ULL;
  const uint64_t v_s = 4608ULL * 4ULL;
  const uint64_t k_s = 9216ULL * 4ULL;
  const uint64_t q_s = 3072ULL * 4ULL;
  const uint64_t beta_s = 72ULL * 4ULL;
  const uint64_t dec_s = 24ULL * 4ULL;
  const uint64_t y_s = 1536ULL * 4ULL;
  const bool packed = (gdp_idx >= 0 && gdp_idx < 32 &&
                       (vk_gdp_packed_mask & (1u << static_cast<uint32_t>(gdp_idx))) != 0u);
  if (packed && n_steps >= 2u && kernels.vk_v6_gdp_step) {
    const uint64_t sc[1] = {n_steps};
    void* const bufs[12] = {vk_ws_buf,     dense_buf,     dense_buf,
                            dense_buf,     gdp_state_buf, gdp_state_buf,
                            gdp_state_buf, param_f32_buf, param_f32_buf,
                            dense_buf,     gdp_state_buf, vk_ws_buf};
    const uint64_t offs[12] = {vk.gdp_in_all[gdp_idx].off,
                               b.gdp_v_conv1d.off,
                               b.gdp_k_conv1d.off,
                               b.gdp_q_conv1d.off,
                               go.cv.off,
                               go.ck.off,
                               go.cq.off,
                               b.gdp_a_log.off,
                               b.gdp_dt_bias.off,
                               b.gdp_o_norm.off,
                               go.s.off,
                               vk.gdp_y.off};
    const uint64_t lens[12] = {static_cast<uint64_t>(n_steps) * 18624ULL * 4ULL,
                               b.gdp_v_conv1d.len,
                               b.gdp_k_conv1d.len,
                               b.gdp_q_conv1d.len,
                               go.cv.len,
                               go.ck.len,
                               go.cq.len,
                               b.gdp_a_log.len,
                               b.gdp_dt_bias.len,
                               b.gdp_o_norm.len,
                               go.s.len,
                               static_cast<uint64_t>(n_steps) * y_s};
    return Dispatch(kernels.vk_v6_gdp_step, 24, 1, 1, sc, 1, bufs, offs, lens,
                    12, 1);
  }
  for (uint32_t t = 0; t < n_steps; ++t) {
    const uint64_t tb =
        vk.gdp_in_all[gdp_idx].off + static_cast<uint64_t>(t) * 18624ULL * 4ULL;
    void* const bufs[17] = {
        vk_ws_buf,     vk_ws_buf,     vk_ws_buf,     vk_ws_buf,
        vk_ws_buf,     vk_ws_buf,     dense_buf,     dense_buf,
        dense_buf,     gdp_state_buf, gdp_state_buf, gdp_state_buf,
        param_f32_buf, param_f32_buf, dense_buf,     gdp_state_buf,
        vk_ws_buf};
    const uint64_t offs[17] = {
        packed ? (tb + 0ULL) : (vk.gdp_gate[gdp_idx].off + t * gate_s),
        packed ? (tb + 6144ULL) : (vk.gdp_v[gdp_idx].off + t * v_s),
        packed ? (tb + 24576ULL) : (vk.gdp_k[gdp_idx].off + t * k_s),
        packed ? (tb + 61440ULL) : (vk.gdp_q[gdp_idx].off + t * q_s),
        packed ? (tb + 73728ULL) : (vk.gdp_beta[gdp_idx].off + t * beta_s),
        packed ? (tb + 74240ULL) : (vk.gdp_decay[gdp_idx].off + t * dec_s),
        b.gdp_v_conv1d.off,
        b.gdp_k_conv1d.off,
        b.gdp_q_conv1d.off,
        go.cv.off,
        go.ck.off,
        go.cq.off,
        b.gdp_a_log.off,
        b.gdp_dt_bias.off,
        b.gdp_o_norm.off,
        go.s.off,
        vk.gdp_y.off + t * y_s};
    const uint64_t lens[17] = {
        gate_s,           v_s,              k_s,
        q_s,              beta_s,           dec_s,
        b.gdp_v_conv1d.len, b.gdp_k_conv1d.len, b.gdp_q_conv1d.len,
        go.cv.len,        go.ck.len,        go.cq.len,
        b.gdp_a_log.len,  b.gdp_dt_bias.len, b.gdp_o_norm.len,
        go.s.len,         y_s};
    void* gk = (enable_k1_megakernels && kernels.k1_gdp_step_fast)
                   ? kernels.k1_gdp_step_fast
                   : kernels.gdp_step;
    if (Dispatch(gk, 24, 1, 1, nullptr, 0, bufs, offs, lens, 17, 1) != 0)
      return -1;
  }
  return 0;
}

int DecodeContext::VkDispatchGdpMixer(uint32_t k_cur, const nc16_block_desc_t& b,
                       const nc16_buf_slice_t& x_vk,
                       const nc16_buf_slice_t& upd_vk) {
  const int32_t gi = b.gdp_idx;
  const uint64_t x_len = static_cast<uint64_t>(k_cur) * dim * 4ULL;
  if (UseVkV6FastPath() && b.block_idx >= 0 &&
      static_cast<size_t>(b.block_idx) < k1_blocks.size()) {
    const auto& k1b = k1_blocks[static_cast<size_t>(b.block_idx)];
    if (k1b.gdp_multi.valid && (k1b.gdp_multi.is_v6 || k1b.gdp_multi.is_v7)) {
      if (VkDispatchV6Shk2Multi(k_cur, k1b.gdp_multi, 18624u, x_vk,
                                vk.gdp_in_all[gi], vk.zskip_partial, 1) != 0)
        return -1;
      vk_gdp_packed_mask |= (1u << static_cast<uint32_t>(gi));
      if (VkDispatchGdpStepSeq(gi, b, k_cur) != 0) return -1;
      if (k1b.gdp_wo_ks.valid) {
        if (VkDispatchV6Shk2KsplitOnly(k_cur, b.gdp_wo, k1b.gdp_wo_ks,
                                       vk.gdp_y, vk.zskip_partial, 1) != 0)
          return -1;
        return VkDispatchV6Combine(k_cur, b.gdp_wo.n_out, k1b.gdp_wo_ks.ks, 0,
                                   vk.zskip_partial, vk.upd, {}, {}, upd_vk, 1);
      }
      return DispatchDenseLinearEx(b.gdp_wo, vk_ws_buf, vk.gdp_y.off,
                                   k_cur * 1536ULL * 4ULL, vk_ws_buf,
                                   upd_vk.off,
                                   k_cur * static_cast<uint64_t>(dim) * 4ULL,
                                   k_cur, 0, 1);
    }
  }
  // Batched 6-way in-proj directly into per-layer vk.gdp_*[gi] (also serves
  // as zero-copy rollback replay cache if verification rejects early!).
  // When v5 unified K-split is enabled, pack all 6 partials inside existing
  // vk.zskip_partial (246 KiB*K <= 384 KiB*K) -> 0.0 ULP == K=1 + 1008 WGs!
  if (HasVkV5KsplitKernel() && vk_ws_buf && v5_ks_enabled) {
    const nc16_dense_lin_desc_t* ds[6] = {&b.gdp_w_decay, &b.gdp_w_beta,
                                          &b.gdp_wo_gate, &b.gdp_wq,
                                          &b.gdp_wv,      &b.gdp_wk};
    const nc16_buf_slice_t ys[6] = {vk.gdp_decay[gi], vk.gdp_beta[gi],
                                    vk.gdp_gate[gi],  vk.gdp_q[gi],
                                    vk.gdp_v[gi],     vk.gdp_k[gi]};
    const uint64_t y_lens[6] = {k_cur * 24ULL * 4ULL,   k_cur * 72ULL * 4ULL,
                                k_cur * 1536ULL * 4ULL, k_cur * 3072ULL * 4ULL,
                                k_cur * 4608ULL * 4ULL, k_cur * 9216ULL * 4ULL};
    const V5KsEntry* kss[6];
    uint64_t p_off[6] = {};
    uint64_t p_len[6] = {};
    uint64_t p_cur = vk.zskip_partial.off;
    const uint64_t p_end = vk.zskip_partial.off + vk.zskip_partial.len;
    bool all_fit = true;
    for (int i = 0; i < 6; ++i) {
      kss[i] = FindV5Ksplit(*ds[i]);
      if (kss[i]) {
        p_len[i] = static_cast<uint64_t>(k_cur) *
                   static_cast<uint64_t>(kss[i]->k_split) *
                   static_cast<uint64_t>(ds[i]->n_out) * 4ULL;
        p_off[i] = p_cur;
        p_cur = nc16_align_up(p_cur + p_len[i], 256ULL);
        if (p_cur > p_end) all_fit = false;
      }
    }
    if (all_fit && (kss[0] || kss[1] || kss[2] || kss[3] || kss[4] || kss[5])) {
      int last_ks = -1;
      for (int i = 0; i < 6; ++i) {
        if (kss[i]) last_ks = i;
      }
      for (int i = 0; i < 6; ++i) {
        const int bar = (i == 5) ? 1 : 0;
        if (kss[i]) {
          if (DispatchV5KsplitStage1Ex(*ds[i], *kss[i], vk_ws_buf, p_off[i],
                                       p_len[i], vk_ws_buf, x_vk.off, x_len,
                                       k_cur, bar) != 0)
            return -1;
        } else {
          if (DispatchDenseLinearEx(*ds[i], vk_ws_buf, x_vk.off, x_len,
                                    vk_ws_buf, ys[i].off, y_lens[i], k_cur, 0,
                                    bar) != 0)
            return -1;
        }
      }
      for (int i = 0; i < 6; ++i) {
        if (kss[i]) {
          if (DispatchV5KsplitStage2Ex(*ds[i], *kss[i], vk_ws_buf, p_off[i],
                                       p_len[i], vk_ws_buf, ys[i].off,
                                       y_lens[i], k_cur, 0,
                                       (i == last_ks) ? 1 : 0) != 0)
            return -1;
        }
      }
      if (VkDispatchGdpStepSeq(gi, b, k_cur) != 0) return -1;
      return DispatchDenseLinearEx(b.gdp_wo, vk_ws_buf, vk.gdp_y.off,
                                   k_cur * 1536ULL * 4ULL, vk_ws_buf,
                                   upd_vk.off,
                                   k_cur * static_cast<uint64_t>(dim) * 4ULL,
                                   k_cur, 0, 1);
    }
  }
  if (DispatchDenseLinearEx(b.gdp_wo_gate, vk_ws_buf, x_vk.off, x_len,
                            vk_ws_buf, vk.gdp_gate[gi].off,
                            k_cur * 1536ULL * 4ULL, k_cur, 0, 0) != 0)
    return -1;
  if (DispatchDenseLinearEx(b.gdp_wv, vk_ws_buf, x_vk.off, x_len, vk_ws_buf,
                            vk.gdp_v[gi].off, k_cur * 4608ULL * 4ULL, k_cur,
                            0, 0) != 0)
    return -1;
  if (DispatchDenseLinearEx(b.gdp_wk, vk_ws_buf, x_vk.off, x_len, vk_ws_buf,
                            vk.gdp_k[gi].off, k_cur * 9216ULL * 4ULL, k_cur,
                            0, 0) != 0)
    return -1;
  if (DispatchDenseLinearEx(b.gdp_wq, vk_ws_buf, x_vk.off, x_len, vk_ws_buf,
                            vk.gdp_q[gi].off, k_cur * 3072ULL * 4ULL, k_cur,
                            0, 0) != 0)
    return -1;
  if (DispatchDenseLinearEx(b.gdp_w_beta, vk_ws_buf, x_vk.off, x_len,
                            vk_ws_buf, vk.gdp_beta[gi].off,
                            k_cur * 72ULL * 4ULL, k_cur, 0, 0) != 0)
    return -1;
  if (DispatchDenseLinearEx(b.gdp_w_decay, vk_ws_buf, x_vk.off, x_len,
                            vk_ws_buf, vk.gdp_decay[gi].off,
                            k_cur * 24ULL * 4ULL, k_cur, 0, 1) != 0)
    return -1;

  if (VkDispatchGdpStepSeq(gi, b, k_cur) != 0) return -1;

  return DispatchDenseLinearEx(b.gdp_wo, vk_ws_buf, vk.gdp_y.off,
                               k_cur * 1536ULL * 4ULL, vk_ws_buf, upd_vk.off,
                               k_cur * static_cast<uint64_t>(dim) * 4ULL,
                               k_cur, 0, 1);
}

int DecodeContext::VkDispatchDsaMixer(uint32_t k_cur, const nc16_block_desc_t& b,
                       int32_t token_pos_start, const nc16_buf_slice_t& x_vk,
                       const nc16_buf_slice_t& upd_vk) {
  const uint64_t x_len = static_cast<uint64_t>(k_cur) * dim * 4ULL;
  bool dsa_ks_done = false;
  bool dsa_packed = false;
  const BlockK1Meta* k1b_ptr =
      (UseVkV6FastPath() && b.block_idx >= 0 &&
       static_cast<size_t>(b.block_idx) < k1_blocks.size())
          ? &k1_blocks[static_cast<size_t>(b.block_idx)]
          : nullptr;
  if (k1b_ptr && k1b_ptr->dsa_multi.valid &&
      (k1b_ptr->dsa_multi.is_v6 || k1b_ptr->dsa_multi.is_v7)) {
    if (VkDispatchV6Shk2Multi(k_cur, k1b_ptr->dsa_multi, 4608u, x_vk,
                              vk.dsa_in_all, vk.zskip_partial, 1) != 0)
      return -1;
    dsa_ks_done = true;
    dsa_packed = true;
  }
  if (!dsa_ks_done && HasVkV5KsplitKernel() && vk_ws_buf && v5_ks_enabled) {
    const nc16_dense_lin_desc_t* ds[3] = {&b.dsa_wk, &b.dsa_wv, &b.dsa_wq};
    const nc16_buf_slice_t ys[3] = {vk.dsa_k, vk.dsa_v, vk.dsa_q};
    const uint64_t y_lens[3] = {k_cur * 256ULL * 4ULL, k_cur * 256ULL * 4ULL,
                                k_cur * 4096ULL * 4ULL};
    const V5KsEntry* kss[3];
    uint64_t p_off[3] = {}, p_len[3] = {};
    uint64_t p_cur = vk.zskip_partial.off;
    const uint64_t p_end = vk.zskip_partial.off + vk.zskip_partial.len;
    bool all_fit = true;
    int last_ks = -1;
    for (int i = 0; i < 3; ++i) {
      kss[i] = FindV5Ksplit(*ds[i]);
      if (kss[i]) {
        last_ks = i;
        p_len[i] = static_cast<uint64_t>(k_cur) *
                   static_cast<uint64_t>(kss[i]->k_split) *
                   static_cast<uint64_t>(ds[i]->n_out) * 4ULL;
        p_off[i] = p_cur;
        p_cur = nc16_align_up(p_cur + p_len[i], 256ULL);
        if (p_cur > p_end) all_fit = false;
      }
    }
    if (all_fit && last_ks >= 0) {
      for (int i = 0; i < 3; ++i) {
        const int bar = (i == 2) ? 1 : 0;
        if (kss[i]) {
          if (DispatchV5KsplitStage1Ex(*ds[i], *kss[i], vk_ws_buf, p_off[i],
                                       p_len[i], vk_ws_buf, x_vk.off, x_len,
                                       k_cur, bar) != 0)
            return -1;
        } else {
          if (DispatchDenseLinearEx(*ds[i], vk_ws_buf, x_vk.off, x_len,
                                    vk_ws_buf, ys[i].off, y_lens[i], k_cur, 0,
                                    bar) != 0)
            return -1;
        }
      }
      for (int i = 0; i < 3; ++i) {
        if (kss[i]) {
          if (DispatchV5KsplitStage2Ex(*ds[i], *kss[i], vk_ws_buf, p_off[i],
                                       p_len[i], vk_ws_buf, ys[i].off,
                                       y_lens[i], k_cur, 0,
                                       (i == last_ks) ? 1 : 0) != 0)
            return -1;
        }
      }
      dsa_ks_done = true;
    }
  }
  if (!dsa_ks_done) {
    if (DispatchDenseLinearEx(b.dsa_wq, vk_ws_buf, x_vk.off, x_len, vk_ws_buf,
                              vk.dsa_q.off, k_cur * 4096ULL * 4ULL, k_cur, 0,
                              0) != 0)
      return -1;
    if (DispatchDenseLinearEx(b.dsa_wk, vk_ws_buf, x_vk.off, x_len, vk_ws_buf,
                              vk.dsa_k.off, k_cur * 256ULL * 4ULL, k_cur, 0,
                              0) != 0)
      return -1;
    if (DispatchDenseLinearEx(b.dsa_wv, vk_ws_buf, x_vk.off, x_len, vk_ws_buf,
                              vk.dsa_v.off, k_cur * 256ULL * 4ULL, k_cur, 0,
                              1) != 0)
      return -1;
  }

  const int32_t dsa_idx = b.dsa_idx;
  const uint32_t n_total_end =
      static_cast<uint32_t>(token_pos_start) + k_cur;
  const uint64_t hk_off = DsaHotKOff(dsa_idx);
  const uint64_t hv_off = DsaHotVOff(dsa_idx);
  const uint64_t layer_bytes = DsaLayerBytes();

  if (n_total_end <= dsa_topk && n_total_end <= max_hot_kv_tokens &&
      kernels.dsa_kv_append_bf16 != nullptr) {
    // Snapshot pre-write hot KV slots for 0-ULP 8-layer DSA rollback!
    if (dsa_hot_kv_host) {
      const uint64_t layer_floats =
          static_cast<uint64_t>(max_hot_kv_tokens) * 256ULL;
      const float* hot_k_l =
          dsa_hot_kv_host +
          (static_cast<uint64_t>(dsa_idx) * 2ULL) * layer_floats;
      const float* hot_v_l =
          dsa_hot_kv_host +
          (static_cast<uint64_t>(dsa_idx) * 2ULL + 1ULL) * layer_floats;
      for (uint32_t t = 0; t < k_cur; ++t) {
        const uint32_t tp_u = static_cast<uint32_t>(token_pos_start) + t;
        dsa_kv_rollback.SaveBeforeWrite(
            static_cast<uint32_t>(dsa_idx), t, tp_u,
            hot_k_l + static_cast<uint64_t>(tp_u) * 256ULL,
            hot_v_l + static_cast<uint64_t>(tp_u) * 256ULL);
      }
    }
    // Strictly causal GPU append + decode for t = 0..k_cur-1 (0 waits!)
    for (uint32_t t = 0; t < k_cur; ++t) {
      const int32_t tp = token_pos_start + static_cast<int32_t>(t);
      const uint32_t n_tot = static_cast<uint32_t>(tp + 1);
      const uint64_t db = vk.dsa_in_all.off + static_cast<uint64_t>(t) * 4608ULL * 4ULL;
      const uint64_t q_off = dsa_packed ? db : (vk.dsa_q.off + t * 4096ULL * 4ULL);
      const uint64_t k_off = dsa_packed ? (db + 4096ULL * 4ULL) : (vk.dsa_k.off + t * 256ULL * 4ULL);
      const uint64_t v_off = dsa_packed ? (db + 4352ULL * 4ULL) : (vk.dsa_v.off + t * 256ULL * 4ULL);
      const uint64_t app_sc[2] = {static_cast<uint64_t>(tp),
                                  static_cast<uint64_t>(max_hot_kv_tokens)};
      void* const app_bufs[4] = {vk_ws_buf, vk_ws_buf, dsa_hot_kv_buf,
                                 dsa_hot_kv_buf};
      const uint64_t app_offs[4] = {k_off, v_off, hk_off, hv_off};
      const uint64_t app_lens[4] = {256ULL * 4ULL, 256ULL * 4ULL, layer_bytes,
                                    layer_bytes};
      if (Dispatch(kernels.dsa_kv_append_bf16, 1, 1, 1, app_sc, 2, app_bufs,
                   app_offs, app_lens, 4, 1) != 0)
        return -1;

      const uint64_t n_ctx_bytes = static_cast<uint64_t>(n_tot) * 256ULL * 4ULL;
      const uint64_t dec_sc[1] = {static_cast<uint64_t>(n_tot)};
      void* const dec_bufs[4] = {vk_ws_buf, dsa_hot_kv_buf, dsa_hot_kv_buf,
                                 vk_ws_buf};
      const uint64_t dec_offs[4] = {q_off, hk_off, hv_off,
                                    vk.dsa_o.off + t * 4096ULL * 4ULL};
      const uint64_t dec_lens[4] = {4096ULL * 4ULL, n_ctx_bytes, n_ctx_bytes,
                                    4096ULL * 4ULL};
      if (Dispatch(kernels.dsa_decode, 16, 1, 1, dec_sc, 1, dec_bufs,
                   dec_offs, dec_lens, 4, 1) != 0)
        return -1;

      vk_pending_dsa_kv.push_back({dsa_idx, tp, tp, t});
    }
    if (k1b_ptr && k1b_ptr->dsa_wo_ks.valid) {
      if (VkDispatchV6Shk2KsplitOnly(k_cur, b.dsa_wo, k1b_ptr->dsa_wo_ks,
                                     vk.dsa_o, vk.zskip_partial, 1) != 0)
        return -1;
      return VkDispatchV6Combine(k_cur, b.dsa_wo.n_out, k1b_ptr->dsa_wo_ks.ks,
                                 0, vk.zskip_partial, vk.upd, {}, {}, upd_vk,
                                 1);
    }
    return DispatchDenseLinearEx(b.dsa_wo, vk_ws_buf, vk.dsa_o.off,
                                 k_cur * 4096ULL * 4ULL, vk_ws_buf,
                                 upd_vk.off,
                                 k_cur * static_cast<uint64_t>(dim) * 4ULL,
                                 k_cur, 0, 1);
  }

  // Long-context causal path (> dsa_topk): sync, populate hot ring & gather
  // per token t without committing cold kv_pager until verify_commit!
  uint64_t sig = 0;
  if (SubmitAsync(&sig) != 0) return -1;
  if (WaitSignal(sig) != 0) return -1;

  const uint64_t layer_floats =
      static_cast<uint64_t>(max_hot_kv_tokens) * 256ULL;
  float* hot_k_layer =
      dsa_hot_kv_host + (static_cast<uint64_t>(dsa_idx) * 2ULL) * layer_floats;
  float* hot_v_layer = dsa_hot_kv_host +
                       (static_cast<uint64_t>(dsa_idx) * 2ULL + 1ULL) * layer_floats;
  const float* k_all = dsa_packed ? VkF32(vk.dsa_in_all) : VkF32(vk.dsa_k);
  const float* v_all = dsa_packed ? VkF32(vk.dsa_in_all) : VkF32(vk.dsa_v);

  for (uint32_t t = 0; t < k_cur; ++t) {
    const int32_t tp = token_pos_start + static_cast<int32_t>(t);
    const uint32_t n_total = static_cast<uint32_t>(tp + 1);
    const uint32_t sp = static_cast<uint32_t>(tp) % max_hot_kv_tokens;
    float* k_dst = hot_k_layer + static_cast<uint64_t>(sp) * 256ULL;
    float* v_dst = hot_v_layer + static_cast<uint64_t>(sp) * 256ULL;
    dsa_kv_rollback.SaveBeforeWrite(static_cast<uint32_t>(dsa_idx), t, sp,
                                    k_dst, v_dst);
    const float* kt_src =
        dsa_packed ? (k_all + t * 4608u + 4096u) : (k_all + t * 256u);
    const float* vt_src =
        dsa_packed ? (v_all + t * 4608u + 4352u) : (v_all + t * 256u);
    for (int i = 0; i < 256; ++i) {
      k_dst[i] = Bf16RoundF32(kt_src[i]);
      v_dst[i] = Bf16RoundF32(vt_src[i]);
    }
    vk_pending_dsa_kv.push_back({dsa_idx, tp, static_cast<int32_t>(sp), t});

    const uint32_t n_ctx = std::min(n_total, dsa_topk);
    const uint32_t start = n_total - n_ctx;
    float* k_ctx = WsF32(ws.dsa_k_ctx);
    float* v_ctx = WsF32(ws.dsa_v_ctx);
    std::vector<uint32_t> cold_tokens;
    std::vector<uint32_t> cold_slots;
    for (uint32_t j = 0; j < n_ctx; ++j) {
      const uint32_t pos_j = start + j;
      if (n_total - pos_j <= max_hot_kv_tokens) {
        const uint32_t sp_j = pos_j % max_hot_kv_tokens;
        std::memcpy(k_ctx + static_cast<uint64_t>(j) * 256ULL,
                    hot_k_layer + static_cast<uint64_t>(sp_j) * 256ULL,
                    256 * sizeof(float));
        std::memcpy(v_ctx + static_cast<uint64_t>(j) * 256ULL,
                    hot_v_layer + static_cast<uint64_t>(sp_j) * 256ULL,
                    256 * sizeof(float));
      } else if (kv_pager) {
        cold_tokens.push_back(pos_j);
        cold_slots.push_back(j);
      }
    }
    if (!cold_tokens.empty() && kv_pager) {
      const size_t n_cold = cold_tokens.size();
      if (dsa_page_tmp.size() < n_cold * 512ULL) {
        dsa_page_tmp.resize(n_cold * 512ULL);
      }
      if (kv_pager->GatherTopKTokens(static_cast<uint32_t>(dsa_idx),
                                     cold_tokens.data(),
                                     static_cast<uint32_t>(n_cold),
                                     dsa_page_tmp.data()) != 0) {
        SetDecodeError("vk kv_pager->GatherTopKTokens failed");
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
    const uint64_t n_ctx_bytes = static_cast<uint64_t>(n_ctx) * 256ULL * 4ULL;
    const uint64_t dec_sc[1] = {static_cast<uint64_t>(n_ctx)};
    void* const dec_bufs[4] = {vk_ws_buf, ws_buf, ws_buf, vk_ws_buf};
    const uint64_t q_off = dsa_packed
                               ? (vk.dsa_in_all.off +
                                  static_cast<uint64_t>(t) * 4608ULL * 4ULL)
                               : (vk.dsa_q.off + t * 4096ULL * 4ULL);
    const uint64_t dec_offs[4] = {q_off,
                                  ws.dsa_k_ctx.off, ws.dsa_v_ctx.off,
                                  vk.dsa_o.off + t * 4096ULL * 4ULL};
    const uint64_t dec_lens[4] = {4096ULL * 4ULL, n_ctx_bytes, n_ctx_bytes,
                                  4096ULL * 4ULL};
    if (Dispatch(kernels.dsa_decode, 16, 1, 1, dec_sc, 1, dec_bufs, dec_offs,
                 dec_lens, 4, 1) != 0)
      return -1;
    uint64_t s_t = 0;
    if (SubmitAsync(&s_t) != 0) return -1;
    if (WaitSignal(s_t) != 0) return -1;
  }

  if (nc16_hal_batch_begin(hal) != 0) {
    SetDecodeError(nc16_hal_last_error());
    return -1;
  }
  if (k1b_ptr && k1b_ptr->dsa_wo_ks.valid) {
    if (VkDispatchV6Shk2KsplitOnly(k_cur, b.dsa_wo, k1b_ptr->dsa_wo_ks,
                                   vk.dsa_o, vk.zskip_partial, 1) != 0)
      return -1;
    return VkDispatchV6Combine(k_cur, b.dsa_wo.n_out, k1b_ptr->dsa_wo_ks.ks, 0,
                               vk.zskip_partial, vk.upd, {}, {}, upd_vk, 1);
  }
  return DispatchDenseLinearEx(b.dsa_wo, vk_ws_buf, vk.dsa_o.off,
                               k_cur * 4096ULL * 4ULL, vk_ws_buf, upd_vk.off,
                               k_cur * static_cast<uint64_t>(dim) * 4ULL,
                               k_cur, 0, 1);
}

int DecodeContext::VkRecordNonMoeBlock(uint32_t k_cur, const nc16_block_desc_t& b,
                        int32_t abliterate) {
  const BlockK1Meta* k1b =
      (UseVkV6FastPath() && b.block_idx >= 0 &&
       static_cast<size_t>(b.block_idx) < k1_blocks.size())
          ? &k1_blocks[static_cast<size_t>(b.block_idx)]
          : nullptr;
  if (b.ltype == NC16_BLOCK_MLP) {
    const bool is_tap_block =
        tap_capture_enabled && (TapSlotForSubIdx(b.sub_idx) >= 0);
    const bool use_mega = UseVkMegakernel() && k1b && k1b->mlp_w1_ks.valid &&
                          k_cur >= 2u && k_cur <= 16u;
    if (use_mega) perf.vk_megakernel_blocks++;
    const uint32_t kt_pad = (k_cur <= 8u) ? 8u : 16u;
    const bool can_direct_xt =
        use_mega && !is_tap_block && (k_cur >= 5u) && (vk_max_k >= kt_pad);
    if (can_direct_xt) {
      if (VkDispatchReadStreamsRmsNormXt(k_cur, kt_pad, b.ffn_read_logit,
                                         b.ffn_norm_w, vk.x_norm, 1) != 0)
        return -1;
    } else {
      if (VkDispatchReadStreamsRmsNorm(k_cur, b.ffn_read_logit, b.ffn_norm_w,
                                       vk.x_norm, 1) != 0)
        return -1;
    }
    if (VkCaptureTapRows(k_cur, TapSlotForSubIdx(b.sub_idx), 1) != 0) return -1;
    if (k1b && k1b->mlp_w1_ks.valid) {
      if (use_mega) {
        const uint32_t w1_waves = (b.mlp_w1.n_out + 31u) / 32u;
        if (VkDispatchV7Shk2Fused(
                k_cur, 1u, b.mlp_w1.k_in, b.mlp_w1.n_out, b.mlp_w1.n_out,
                w1_waves, k1b->mlp_w1_ks.ks, /*mode=1 clamped_relu2*/ 1,
                k1b->mlp_w1_ks.tdesc_off, k1b->mlp_w1_ks.chk_off,
                k1b->mlp_w1_ks.chk_len, vk.x_norm, vk.zskip_partial, 0u, {}, {},
                vk.mlp_a, 1, can_direct_xt) != 0)
          return -1;
      } else {
        if (VkDispatchV6Shk2KsplitOnly(k_cur, b.mlp_w1, k1b->mlp_w1_ks,
                                       vk.x_norm, vk.zskip_partial, 1) != 0)
          return -1;
        if (VkDispatchV6Combine(k_cur, b.mlp_w1.n_out, k1b->mlp_w1_ks.ks,
                                /*mode=1 clamped_relu2*/ 1, vk.zskip_partial,
                                vk.upd, {}, {}, vk.mlp_a, 1) != 0)
          return -1;
      }
      if (b.mlp_w2.codec == NC16_CODEC_BF16_DWZ48 &&
          kernels.vk_v6_dwz48_w2_zskip) {
        if (VkDispatchV6Dwz48Only(k_cur, b.mlp_w2, vk.mlp_a, vk.zskip_partial,
                                  1) != 0)
          return -1;
        if (VkDispatchV6Combine(k_cur, 3072u, 80u,
                                /*mode=2 fused write_streams*/ 2,
                                vk.zskip_partial, vk.upd, b.ffn_write_logit,
                                b.ffn_ret_logit, vk.upd, 1) != 0)
          return -1;
        return VkDispatchMaybeAbliterate(k_cur, b, abliterate);
      }
      if (DispatchDenseLinearEx(
              b.mlp_w2, vk_ws_buf, vk.mlp_a.off,
              static_cast<uint64_t>(k_cur) * dense_ffn_dim * 4ULL, vk_ws_buf,
              vk.upd.off, static_cast<uint64_t>(k_cur) * dim * 4ULL, k_cur, 0,
              1) != 0)
        return -1;
      if (VkDispatchWriteStreams(k_cur, b.ffn_write_logit, b.ffn_ret_logit,
                                 1) != 0)
        return -1;
      return VkDispatchMaybeAbliterate(k_cur, b, abliterate);
    }
    const bool fuse_relu =
        ((b.mlp_w1.codec == NC16_CODEC_BF16_SHIFT_K2 &&
          (kernels.vk_bf16_v5_k4 || kernels.vk_bf16_v5_k8 ||
           kernels.vk_bf16_v5_k16)) ||
         (b.mlp_w1.codec == NC16_CODEC_BF16_SHK2_4W &&
          (kernels.sfc_bf16_shk2_gemv || kernels.vk_v6_shk2_k4 ||
           kernels.vk_v6_shk2_k8 || kernels.vk_v6_shk2_k16))) &&
        fabsf(clamp_relu2 - 16.0f) < 1e-6f;
    if (fuse_relu) {
      if (DispatchDenseLinearEx(
              b.mlp_w1, vk_ws_buf, vk.x_norm.off,
              static_cast<uint64_t>(k_cur) * dim * 4ULL, vk_ws_buf,
              vk.mlp_a.off,
              static_cast<uint64_t>(k_cur) * dense_ffn_dim * 4ULL, k_cur, 3,
              1) != 0)
        return -1;
    } else {
      if (DispatchDenseLinearEx(
              b.mlp_w1, vk_ws_buf, vk.x_norm.off,
              static_cast<uint64_t>(k_cur) * dim * 4ULL, vk_ws_buf,
              vk.mlp_z.off,
              static_cast<uint64_t>(k_cur) * dense_ffn_dim * 4ULL, k_cur, 0,
              1) != 0)
        return -1;
      const uint32_t gx = (dense_ffn_dim + 255u) / 256u;
      const uint64_t sc[2] = {dense_ffn_dim, F32ToU64(clamp_relu2)};
      const uint64_t stride = static_cast<uint64_t>(dense_ffn_dim) * 4ULL;
      for (uint32_t t = 0; t < k_cur; ++t) {
        void* const bufs[2] = {vk_ws_buf, vk_ws_buf};
        const uint64_t offs[2] = {vk.mlp_z.off + t * stride,
                                  vk.mlp_a.off + t * stride};
        const uint64_t lens[2] = {stride, stride};
        const int bar = (t + 1u == k_cur) ? 1 : 0;
        if (Dispatch(kernels.clamped_relu2, gx, 1, 1, sc, 2, bufs, offs, lens,
                     2, bar) != 0)
          return -1;
      }
    }
    if (DispatchDenseLinearEx(
            b.mlp_w2, vk_ws_buf, vk.mlp_a.off,
            static_cast<uint64_t>(k_cur) * dense_ffn_dim * 4ULL, vk_ws_buf,
            vk.upd.off, static_cast<uint64_t>(k_cur) * dim * 4ULL, k_cur, 0,
            1) != 0)
      return -1;
    if (VkDispatchWriteStreams(k_cur, b.ffn_write_logit, b.ffn_ret_logit,
                               1) != 0)
      return -1;
    return VkDispatchMaybeAbliterate(k_cur, b, abliterate);
  } else if (b.ltype == NC16_BLOCK_LINEAR_ATTN) {
    const bool is_tap_block =
        tap_capture_enabled && (TapSlotForSubIdx(b.sub_idx) >= 0);
    const bool use_mega = UseVkMegakernel() && k1b && k1b->gdp_multi.valid &&
                          k1b->gdp_multi.is_v7 && k1b->gdp_wo_ks.valid &&
                          k_cur >= 2u && k_cur <= 16u;
    if (use_mega) perf.vk_megakernel_blocks++;
    const uint32_t kt_pad = (k_cur <= 8u) ? 8u : 16u;
    const bool can_direct_xt =
        use_mega && !is_tap_block && (k_cur >= 5u) && (vk_max_k >= kt_pad);
    if (can_direct_xt) {
      if (VkDispatchReadStreamsRmsNormXt(k_cur, kt_pad, b.attn_read_logit,
                                         b.attn_norm_w, vk.x_norm, 1) != 0)
        return -1;
    } else {
      if (VkDispatchReadStreamsRmsNorm(k_cur, b.attn_read_logit, b.attn_norm_w,
                                       vk.x_norm, 1) != 0)
        return -1;
    }
    if (VkCaptureTapRows(k_cur, TapSlotForSubIdx(b.sub_idx), 1) != 0) return -1;
    if (k1b && k1b->gdp_multi.valid &&
        (k1b->gdp_multi.is_v6 || k1b->gdp_multi.is_v7) &&
        k1b->gdp_wo_ks.valid) {
      const int32_t gi = b.gdp_idx;
      if (use_mega) {
        const auto& md = k1b->gdp_multi;
        if (VkDispatchV7Shk2Fused(k_cur, md.n_tensors, md.k_in, 18624u,
                                  md.tot_rows, md.tot_grps, md.ks, /*mode=0*/ 0,
                                  md.tdesc_off, md.chk_off, md.chk_len,
                                  vk.x_norm, vk.zskip_partial, 0u, {}, {},
                                  vk.gdp_in_all[gi], 1, can_direct_xt) != 0)
          return -1;
        vk_gdp_packed_mask |= (1u << static_cast<uint32_t>(gi));
        if (can_direct_xt) {
          if (VkDispatchGdpStepXt(gi, b, k_cur, kt_pad) != 0) return -1;
        } else {
          if (VkDispatchGdpStepSeq(gi, b, k_cur) != 0) return -1;
        }
        const uint32_t wo_waves = (b.gdp_wo.n_out + 31u) / 32u;
        if (VkDispatchV7Shk2Fused(
                k_cur, 1u, b.gdp_wo.k_in, b.gdp_wo.n_out, b.gdp_wo.n_out,
                wo_waves, k1b->gdp_wo_ks.ks, /*mode=2 write_streams*/ 2,
                k1b->gdp_wo_ks.tdesc_off, k1b->gdp_wo_ks.chk_off,
                k1b->gdp_wo_ks.chk_len, vk.gdp_y, vk.zskip_partial, 0u,
                b.attn_write_logit, b.attn_ret_logit, vk.upd, 1,
                can_direct_xt) != 0)
          return -1;
        return VkDispatchMaybeAbliterate(k_cur, b, abliterate);
      }
      if (VkDispatchV6Shk2Multi(k_cur, k1b->gdp_multi, 18624u, vk.x_norm,
                                vk.gdp_in_all[gi], vk.zskip_partial, 1) != 0)
        return -1;
      vk_gdp_packed_mask |= (1u << static_cast<uint32_t>(gi));
      if (VkDispatchGdpStepSeq(gi, b, k_cur) != 0) return -1;
      if (VkDispatchV6Shk2KsplitOnly(k_cur, b.gdp_wo, k1b->gdp_wo_ks, vk.gdp_y,
                                     vk.zskip_partial, 1) != 0)
        return -1;
      if (VkDispatchV6Combine(k_cur, b.gdp_wo.n_out, k1b->gdp_wo_ks.ks,
                              /*mode=2 fused write_streams*/ 2,
                              vk.zskip_partial, vk.upd, b.attn_write_logit,
                              b.attn_ret_logit, vk.upd, 1) != 0)
        return -1;
      return VkDispatchMaybeAbliterate(k_cur, b, abliterate);
    }
    if (VkDispatchGdpMixer(k_cur, b, vk.x_norm, vk.upd) != 0) return -1;
    if (VkDispatchWriteStreams(k_cur, b.attn_write_logit, b.attn_ret_logit,
                               1) != 0)
      return -1;
    return VkDispatchMaybeAbliterate(k_cur, b, abliterate);
  }
  SetDecodeError("VkRecordNonMoeBlock called on MoE block");
  return -1;
}

int DecodeContext::VkRecordMoeStepA(uint32_t k_cur, const nc16_block_desc_t& b) {
  spec_cand_count = 0;
  // L+1 real-gate lookahead (depth=1): maximizes precision (~70%+) and halves
  // Step-A overhead vs depth=2 while covering the full L+1 cold union.
  const uint32_t target_depth =
      std::min<uint32_t>(spec_lookahead_depth, 1u);
  if (enable_spec_prefetch && slab_direct_io_safe &&
      consec_zero_miss_layers < 28u && !BisectActive() && UseVkV6FastPath() &&
      target_depth > 0u && b.block_idx >= 0 &&
      static_cast<size_t>(b.block_idx) < k1_blocks.size() &&
      k1_blocks[static_cast<size_t>(b.block_idx)].moe_gate_ks.valid &&
      k1_blocks[static_cast<size_t>(b.block_idx)].moe_down_ks.valid &&
      vk.spec_routed_in.len > 0 && vk.spec_router_logits.len > 0 &&
      vk.spec_ks_partial.len > 0) {
    for (uint32_t nb_i = static_cast<uint32_t>(b.block_idx) + 1u;
         nb_i < blocks.size() && spec_cand_count < target_depth; ++nb_i) {
      if (blocks[nb_i].moe_idx >= 0 && nb_i < k1_blocks.size() &&
          k1_blocks[nb_i].moe_gate_ks.valid &&
          k1_blocks[nb_i].moe_gate_ks.ks <= 16u) {
        spec_cand_b_idx[spec_cand_count++] = static_cast<int32_t>(nb_i);
      }
    }
  }

  if (spec_cand_count > 0u) {
    const auto& k1b = k1_blocks[static_cast<size_t>(b.block_idx)];
    const uint64_t sr_stride = static_cast<uint64_t>(vk_max_k) * 3072ULL * 4ULL;
    const uint64_t sr_xt_stride =
        std::max<uint64_t>(vk_max_k, 16ULL) * 3072ULL * 4ULL;
    const uint64_t p3_stride =
        static_cast<uint64_t>(vk_max_k) * 16ULL * 512ULL * 4ULL;
    const uint64_t slg_stride = static_cast<uint64_t>(vk_max_k) * 512ULL * 4ULL;

    if (VkDispatchReadStreamsRmsNorm(k_cur, b.moe_read_logit, b.moe_pre_norm_w,
                                     vk.routed_in, 0) != 0)
      return -1;
    for (uint32_t d = 0; d < spec_cand_count; ++d) {
      const auto& nb = blocks[static_cast<size_t>(spec_cand_b_idx[d])];
      const nc16_buf_slice_t sr_in = {
          vk.spec_routed_in.off + static_cast<uint64_t>(d) * sr_stride,
          sr_stride};
      if (VkDispatchReadStreamsRmsNorm(k_cur, nb.moe_read_logit,
                                       nb.moe_pre_norm_w, sr_in,
                                       (d + 1u == spec_cand_count) ? 1 : 0) !=
          0)
        return -1;
    }

    const bool use_xt = (k_cur >= 5u && kernels.vk_v6_transpose_x);
    if (use_xt) {
      if (VkDispatchV6TransposeX(k_cur, b.moe_gate.k_in, vk.routed_in,
                                 vk.mlp_z, 0) != 0)
        return -1;
      for (uint32_t d = 0; d < spec_cand_count; ++d) {
        const auto& nb = blocks[static_cast<size_t>(spec_cand_b_idx[d])];
        const nc16_buf_slice_t sr_in = {
            vk.spec_routed_in.off + static_cast<uint64_t>(d) * sr_stride,
            sr_stride};
        const nc16_buf_slice_t sr_xt = {
            vk.spec_routed_in_xt.off + static_cast<uint64_t>(d) * sr_xt_stride,
            sr_xt_stride};
        if (VkDispatchV6TransposeX(k_cur, nb.moe_gate.k_in, sr_in, sr_xt,
                                   (d + 1u == spec_cand_count) ? 1 : 0) != 0)
          return -1;
      }
    }

    if (VkDispatchV6Shk2KsplitOnly(k_cur, b.moe_gate, k1b.moe_gate_ks,
                                   use_xt ? vk.mlp_z : vk.routed_in,
                                   vk.zskip_partial, 0, use_xt) != 0)
      return -1;
    if (VkDispatchV6Shk2KsplitOnly(k_cur, b.moe_down_proj, k1b.moe_down_ks,
                                   use_xt ? vk.mlp_z : vk.routed_in,
                                   vk.ks_partial2, 0, use_xt) != 0)
      return -1;
    for (uint32_t d = 0; d < spec_cand_count; ++d) {
      const uint32_t nbi = static_cast<uint32_t>(spec_cand_b_idx[d]);
      const auto& nb = blocks[nbi];
      const auto& k1n = k1_blocks[nbi];
      const nc16_buf_slice_t sr_x =
          use_xt
              ? nc16_buf_slice_t{vk.spec_routed_in_xt.off +
                                     static_cast<uint64_t>(d) * sr_xt_stride,
                                 sr_xt_stride}
              : nc16_buf_slice_t{vk.spec_routed_in.off +
                                     static_cast<uint64_t>(d) * sr_stride,
                                 sr_stride};
      const nc16_buf_slice_t p3 = {
          vk.spec_ks_partial.off + static_cast<uint64_t>(d) * p3_stride,
          p3_stride};
      if (VkDispatchV6Shk2KsplitOnly(k_cur, nb.moe_gate, k1n.moe_gate_ks, sr_x,
                                     p3, (d + 1u == spec_cand_count) ? 1 : 0,
                                     use_xt) != 0)
        return -1;
    }

    if (VkDispatchV6Combine(k_cur, b.moe_gate.n_out, k1b.moe_gate_ks.ks, 0,
                            vk.zskip_partial, vk.upd, {}, {},
                            vk.router_logits, 0) != 0)
      return -1;
    if (VkDispatchV6Combine(k_cur, b.moe_down_proj.n_out, k1b.moe_down_ks.ks, 0,
                            vk.ks_partial2, vk.upd, {}, {}, vk.h_lat, 0) != 0)
      return -1;
    for (uint32_t d = 0; d < spec_cand_count; ++d) {
      const uint32_t nbi = static_cast<uint32_t>(spec_cand_b_idx[d]);
      const auto& nb = blocks[nbi];
      const auto& k1n = k1_blocks[nbi];
      const nc16_buf_slice_t p3 = {
          vk.spec_ks_partial.off + static_cast<uint64_t>(d) * p3_stride,
          p3_stride};
      const nc16_buf_slice_t slg = {
          vk.spec_router_logits.off + static_cast<uint64_t>(d) * slg_stride,
          slg_stride};
      if (VkDispatchV6Combine(k_cur, nb.moe_gate.n_out, k1n.moe_gate_ks.ks, 0,
                              p3, vk.upd, {}, {}, slg,
                              (d + 1u == spec_cand_count) ? 1 : 0) != 0)
        return -1;
    }
    return 0;
  }

  if (VkDispatchReadStreamsRmsNorm(k_cur, b.moe_read_logit, b.moe_pre_norm_w,
                                   vk.routed_in, 1) != 0)
    return -1;
  if (UseVkV6FastPath() && b.block_idx >= 0 &&
      static_cast<size_t>(b.block_idx) < k1_blocks.size()) {
    const auto& k1b = k1_blocks[static_cast<size_t>(b.block_idx)];
    if (k1b.moe_gate_ks.valid && k1b.moe_down_ks.valid) {
      const bool use_xt = (k_cur >= 5u && kernels.vk_v6_transpose_x);
      if (use_xt) {
        if (VkDispatchV6TransposeX(k_cur, b.moe_gate.k_in, vk.routed_in,
                                   vk.mlp_z, 1) != 0)
          return -1;
      }
      if (VkDispatchV6Shk2KsplitOnly(k_cur, b.moe_gate, k1b.moe_gate_ks,
                                     use_xt ? vk.mlp_z : vk.routed_in,
                                     vk.zskip_partial, 0, use_xt) != 0)
        return -1;
      if (VkDispatchV6Shk2KsplitOnly(k_cur, b.moe_down_proj, k1b.moe_down_ks,
                                     use_xt ? vk.mlp_z : vk.routed_in,
                                     vk.ks_partial2, 1, use_xt) != 0)
        return -1;
      if (VkDispatchV6Combine(k_cur, b.moe_gate.n_out, k1b.moe_gate_ks.ks, 0,
                              vk.zskip_partial, vk.upd, {}, {},
                              vk.router_logits, 0) != 0)
        return -1;
      return VkDispatchV6Combine(k_cur, b.moe_down_proj.n_out,
                                 k1b.moe_down_ks.ks, 0, vk.ks_partial2, vk.upd,
                                 {}, {}, vk.h_lat, 1);
    }
  }
  const uint64_t rin_len = static_cast<uint64_t>(k_cur) * dim * 4ULL;
  if (HasVkV5KsplitKernel() && vk_ws_buf && v5_ks_enabled) {
    const V5KsEntry* ks_g = FindV5Ksplit(b.moe_gate);
    const V5KsEntry* ks_d = FindV5Ksplit(b.moe_down_proj);
    if (ks_g && ks_d) {
      const uint64_t pg_len = static_cast<uint64_t>(k_cur) * ks_g->k_split *
                              b.moe_gate.n_out * 4ULL;
      const uint64_t pd_off =
          nc16_align_up(vk.zskip_partial.off + pg_len, 256ULL);
      const uint64_t pd_len = static_cast<uint64_t>(k_cur) * ks_d->k_split *
                              b.moe_down_proj.n_out * 4ULL;
      if (pd_off + pd_len <= vk.zskip_partial.off + vk.zskip_partial.len) {
        if (DispatchV5KsplitStage1Ex(b.moe_gate, *ks_g, vk_ws_buf,
                                     vk.zskip_partial.off, pg_len, vk_ws_buf,
                                     vk.routed_in.off, rin_len, k_cur, 0) != 0)
          return -1;
        if (DispatchV5KsplitStage1Ex(b.moe_down_proj, *ks_d, vk_ws_buf,
                                     pd_off, pd_len, vk_ws_buf,
                                     vk.routed_in.off, rin_len, k_cur, 1) != 0)
          return -1;
        if (DispatchV5KsplitStage2Ex(
                b.moe_gate, *ks_g, vk_ws_buf, vk.zskip_partial.off, pg_len,
                vk_ws_buf, vk.router_logits.off,
                static_cast<uint64_t>(k_cur) * n_experts * 4ULL, k_cur, 0,
                0) != 0)
          return -1;
        return DispatchV5KsplitStage2Ex(
            b.moe_down_proj, *ks_d, vk_ws_buf, pd_off, pd_len, vk_ws_buf,
            vk.h_lat.off,
            static_cast<uint64_t>(k_cur) * expert_latent_dim * 4ULL, k_cur, 0,
            1);
      }
    }
  }
  if (DispatchDenseLinearEx(b.moe_gate, vk_ws_buf, vk.routed_in.off, rin_len,
                            vk_ws_buf, vk.router_logits.off,
                            static_cast<uint64_t>(k_cur) * n_experts * 4ULL,
                            k_cur, 0, 0) != 0)
    return -1;
  return DispatchDenseLinearEx(
      b.moe_down_proj, vk_ws_buf, vk.routed_in.off, rin_len, vk_ws_buf,
      vk.h_lat.off, static_cast<uint64_t>(k_cur) * expert_latent_dim * 4ULL,
      k_cur, 0, 1);
}

int DecodeContext::VkRecordSharedExperts(uint32_t k_cur, const nc16_block_desc_t& b) {
  if (VkDispatchReadStreamsRmsNorm(k_cur, b.ffn_read_logit, b.ffn_norm_w,
                                   vk.shared_in, 1) != 0)
    return -1;
  if (UseVkV6FastPath() && b.block_idx >= 0 &&
      static_cast<size_t>(b.block_idx) < k1_blocks.size()) {
    const auto& k1b = k1_blocks[static_cast<size_t>(b.block_idx)];
    if (k1b.shared_w1_ks.valid) {
      if (VkDispatchV6Shk2KsplitOnly(k_cur, b.shared_w1, k1b.shared_w1_ks,
                                     vk.shared_in, vk.zskip_partial, 1) != 0)
        return -1;
      if (VkDispatchV6Combine(k_cur, b.shared_w1.n_out, k1b.shared_w1_ks.ks,
                              /*mode=1 clamped_relu2*/ 1, vk.zskip_partial,
                              vk.upd, {}, {}, vk.shared_a, 1) != 0)
        return -1;
      if (b.shared_w2.codec == NC16_CODEC_BF16_DWZ48 &&
          kernels.vk_v6_dwz48_w2_zskip) {
        if (VkDispatchV6Dwz48Only(k_cur, b.shared_w2, vk.shared_a,
                                  vk.zskip_partial, 1) != 0)
          return -1;
        return VkDispatchV6Combine(k_cur, 3072u, 80u, 0, vk.zskip_partial,
                                   vk.upd, {}, {}, vk.shared_out, 1);
      }
      return DispatchDenseLinearEx(
          b.shared_w2, vk_ws_buf, vk.shared_a.off,
          static_cast<uint64_t>(k_cur) * shared_hidden_dim * 4ULL, vk_ws_buf,
          vk.shared_out.off, static_cast<uint64_t>(k_cur) * dim * 4ULL, k_cur,
          0, 1);
    }
  }
  const bool fuse_relu =
      ((b.shared_w1.codec == NC16_CODEC_BF16_SHIFT_K2 &&
        (kernels.vk_bf16_v5_k4 || kernels.vk_bf16_v5_k8 ||
         kernels.vk_bf16_v5_k16)) ||
       (b.shared_w1.codec == NC16_CODEC_BF16_SHK2_4W &&
        (kernels.sfc_bf16_shk2_gemv || kernels.vk_v6_shk2_k4 ||
         kernels.vk_v6_shk2_k8 || kernels.vk_v6_shk2_k16))) &&
      fabsf(clamp_relu2 - 16.0f) < 1e-6f;
  if (fuse_relu) {
    if (DispatchDenseLinearEx(
            b.shared_w1, vk_ws_buf, vk.shared_in.off,
            static_cast<uint64_t>(k_cur) * dim * 4ULL, vk_ws_buf,
            vk.shared_a.off,
            static_cast<uint64_t>(k_cur) * shared_hidden_dim * 4ULL, k_cur, 3,
            1) != 0)
      return -1;
  } else {
    if (DispatchDenseLinearEx(
            b.shared_w1, vk_ws_buf, vk.shared_in.off,
            static_cast<uint64_t>(k_cur) * dim * 4ULL, vk_ws_buf,
            vk.shared_z.off,
            static_cast<uint64_t>(k_cur) * shared_hidden_dim * 4ULL, k_cur, 0,
            1) != 0)
      return -1;
    const uint32_t gx = (shared_hidden_dim + 255u) / 256u;
    const uint64_t sc[2] = {shared_hidden_dim, F32ToU64(clamp_relu2)};
    const uint64_t stride = static_cast<uint64_t>(shared_hidden_dim) * 4ULL;
    for (uint32_t t = 0; t < k_cur; ++t) {
      void* const bufs[2] = {vk_ws_buf, vk_ws_buf};
      const uint64_t offs[2] = {vk.shared_z.off + t * stride,
                                vk.shared_a.off + t * stride};
      const uint64_t lens[2] = {stride, stride};
      const int bar = (t + 1u == k_cur) ? 1 : 0;
      if (Dispatch(kernels.clamped_relu2, gx, 1, 1, sc, 2, bufs, offs, lens,
                   2, bar) != 0)
        return -1;
    }
  }
  return DispatchDenseLinearEx(
      b.shared_w2, vk_ws_buf, vk.shared_a.off,
      static_cast<uint64_t>(k_cur) * shared_hidden_dim * 4ULL, vk_ws_buf,
      vk.shared_out.off, static_cast<uint64_t>(k_cur) * dim * 4ULL, k_cur, 0,
      1);
}

int DecodeContext::VkDispatchUniqueExpertsW1W2(uint32_t k_cur,
                                const VkUniqueExpert* subset, uint32_t count,
                                bool do_w1, bool do_w2,
                                int barrier_after_last,
                                uint32_t desc_base) {
  if (count == 0) return 0;
  const uint64_t h_lat_len =
      static_cast<uint64_t>(k_cur) * expert_latent_dim * 4ULL;
  const uint64_t h_act_len =
      static_cast<uint64_t>(k_cur) * topk * 4096ULL * 4ULL;
  const uint64_t slot_out_v3_len =
      static_cast<uint64_t>(k_cur) * topk * 32ULL * 768ULL * 4ULL;

  // Check if v5 slabs
  if (IsV5Slab(subset[0].hdr)) {
    const uint64_t slot_out_v5_len =
        static_cast<uint64_t>(k_cur) * topk * 16ULL * 768ULL * 4ULL;
    const uint64_t max_u = vk.u_tok_ids.len / 64ULL;
    // Process v5 unique experts in chunks of up to 10 (reusing ws.v5_*_scales!)
    for (uint32_t base = 0; base < count; base += 10u) {
      const uint32_t chunk = std::min<uint32_t>(10u, count - base);
      const uint64_t chunk_desc_idx = static_cast<uint64_t>(desc_base + base);

      // 1. Decode e8m0_w1 (1 single batched dispatch for all `chunk` experts!)
      if (do_w1) {
        bool can_b_sc1 = (kernels.tans_e8m0_v5_decode_batch != nullptr);
        const uint16_t tbl0 = subset[base].hdr.tbl_w1_scale;
        for (uint32_t ci = 0; ci < chunk; ++ci) {
          if (subset[base + ci].hdr.tbl_w1_scale != tbl0) {
            can_b_sc1 = false;
            break;
          }
        }
        if (can_b_sc1) {
          const uint64_t d_off = ws.v5_sc_desc.off + chunk_desc_idx * 64ULL;
          for (uint32_t ci = 0; ci < chunk; ++ci) {
            const auto& ue = subset[base + ci];
            const uint32_t n_grp = (ue.hdr.n_alive + 63u) / 64u;
            const uint32_t out_rows = n_grp * 24u;
            const uint64_t s_base = SlotBaseOff(ue.slab_slot);
            const uint64_t init_off = s_base + ue.hdr.w1_scales_off;
            const uint64_t st_off = init_off + 64ULL;
            int32_t* sd = reinterpret_cast<int32_t*>(
                ws_host + d_off + static_cast<uint64_t>(ci) * 64ULL);
            sd[0] = static_cast<int32_t>(out_rows);
            sd[1] = static_cast<int32_t>(static_cast<uint32_t>(init_off & 0xFFFFFFFFULL));
            sd[2] = static_cast<int32_t>(static_cast<uint32_t>(init_off >> 32));
            sd[3] = static_cast<int32_t>(static_cast<uint32_t>(st_off & 0xFFFFFFFFULL));
            sd[4] = static_cast<int32_t>(static_cast<uint32_t>(st_off >> 32));
            sd[5] = static_cast<int32_t>((ue.hdr.w1_scales_len - 64u) / 2u);
            sd[6] = static_cast<int32_t>(ci * 64u * 24u);
            sd[7] = 24;
            sd[8] = static_cast<int32_t>(ue.hdr.w1_base_e8m0);
          }
          const uint64_t total_rows = 10ULL * 64ULL * 24ULL;
          const uint64_t sc[1] = {total_rows};
          void* const bufs[4] = {ws_buf, dense_buf, slab_pool_buf, ws_buf};
          const uint64_t offs[4] = {d_off, lut_offs[tbl0], 0ULL,
                                    ws.v5_w1_scales.off};
          const uint64_t lens[4] = {static_cast<uint64_t>(chunk) * 64ULL,
                                    2048ULL, slab_pool_bytes,
                                    total_rows * 64ULL};
          if (Dispatch(kernels.tans_e8m0_v5_decode_batch, chunk, 1, 1, sc, 1,
                       bufs, offs, lens, 4, /*barrier_after=*/1) != 0)
            return -1;
        } else {
          for (uint32_t ci = 0; ci < chunk; ++ci) {
            const auto& ue = subset[base + ci];
            const uint32_t na = ue.hdr.n_alive;
            const uint32_t n_grp = (na + 63u) / 64u;
            const uint32_t out_rows = n_grp * 24u;
            const uint64_t s_base = SlotBaseOff(ue.slab_slot);
            const uint64_t sc_desc_off =
                ws.v5_sc_desc.off + static_cast<uint64_t>(ue.u_idx) * 64ULL;
            int32_t* sd = reinterpret_cast<int32_t*>(ws_host + sc_desc_off);
            sd[0] = static_cast<int32_t>(out_rows);
            sd[1] = sd[2] = sd[3] = 0;
            sd[4] = 24;
            sd[5] = static_cast<int32_t>(ue.hdr.w1_base_e8m0);
            const uint64_t sc_u16_len = (ue.hdr.w1_scales_len - 64u) / 2u;
            const uint64_t sc[3] = {64ULL, sc_u16_len, out_rows};
            const uint64_t w1_sc_off =
                ws.v5_w1_scales.off + static_cast<uint64_t>(ci) * 64ULL * 24ULL * 64ULL;
            void* const bufs[5] = {ws_buf, dense_buf, slab_pool_buf,
                                   slab_pool_buf, ws_buf};
            const uint64_t offs[5] = {sc_desc_off, lut_offs[ue.hdr.tbl_w1_scale],
                                      s_base + ue.hdr.w1_scales_off,
                                      s_base + ue.hdr.w1_scales_off + 64ULL,
                                      w1_sc_off};
            const uint64_t lens[5] = {24ULL, 2048ULL, 64ULL,
                                      ue.hdr.w1_scales_len - 64ULL,
                                      static_cast<uint64_t>(out_rows) * 64ULL};
            if (Dispatch(kernels.tans_e8m0_v5_decode, 1, 1, 1, sc, 3, bufs,
                         offs, lens, 5, (ci + 1u == chunk) ? 1 : 0) != 0)
              return -1;
          }
        }
      }
      // Populate per-unique-expert token/slot/weight metadata once per chunk
      for (uint32_t ci = 0; ci < chunk; ++ci) {
        const auto& ue = subset[base + ci];
        const uint64_t u64 = static_cast<uint64_t>(ue.u_idx);
        const uint64_t tc_off = vk.u_tok_cnt.off + u64 * 64ULL;
        const uint64_t ti_off = vk.u_tok_ids.off + u64 * 64ULL;
        const uint64_t si_off = vk.u_slot_ids.off + u64 * 64ULL;
        const uint64_t tw_off = vk.u_weights.off + u64 * 64ULL;
        *reinterpret_cast<int32_t*>(vk_ws_host + tc_off) =
            static_cast<int32_t>(ue.m_cnt);
        std::memcpy(vk_ws_host + ti_off, ue.tok_ids,
                    ue.m_cnt * sizeof(int32_t));
        std::memcpy(vk_ws_host + si_off, ue.slot_ids,
                    ue.m_cnt * sizeof(int32_t));
        std::memcpy(vk_ws_host + tw_off, ue.weights,
                    ue.m_cnt * sizeof(float));
      }
      // 2. Dispatch w1 (1 single batched dispatch, overlapped with e8m0_w2 when do_w2!)
      if (do_w1) {
        bool can_b_w1 = (kernels.vk_mxfp4_v5_w1_batch != nullptr);
        const uint16_t tbl0 = subset[base].hdr.tbl_w1_nib;
        for (uint32_t ci = 0; ci < chunk; ++ci) {
          if (subset[base + ci].hdr.tbl_w1_nib != tbl0) {
            can_b_w1 = false;
            break;
          }
        }
        if (can_b_w1) {
          const uint64_t d_off = vk.u_desc.off + chunk_desc_idx * 64ULL;
          for (uint32_t ci = 0; ci < chunk; ++ci) {
            const auto& ue = subset[base + ci];
            const uint32_t na = ue.hdr.n_alive;
            const uint32_t n_grp = (na + 63u) / 64u;
            const uint64_t s_base = SlotBaseOff(ue.slab_slot);
            const uint64_t meta_off = s_base + ue.hdr.w1_meta_off;
            const uint64_t oc_off = s_base + ue.hdr.w1_orig_col_off;
            const uint64_t gb_off = s_base + ue.hdr.w1_grp_base_off;
            const uint64_t st_off = s_base + ue.hdr.w1_stream_off;
            int32_t* dp = reinterpret_cast<int32_t*>(
                vk_ws_host + d_off + static_cast<uint64_t>(ci) * 64ULL);
            dp[0] = static_cast<int32_t>(na);
            dp[1] = static_cast<int32_t>(n_grp);
            dp[2] = static_cast<int32_t>(ue.u_idx);
            dp[3] = static_cast<int32_t>(ue.hdr.w1_base_e8m0);
            dp[4] = static_cast<int32_t>(ue.hdr.flags & NC16_SLAB_FLAG_W1_SCATTER);
            dp[5] = static_cast<int32_t>(ue.hdr.w1_stream_len / 2u);
            dp[6] = static_cast<int32_t>(static_cast<uint32_t>(meta_off & 0xFFFFFFFFULL));
            dp[7] = static_cast<int32_t>(static_cast<uint32_t>(meta_off >> 32));
            dp[8] = static_cast<int32_t>(static_cast<uint32_t>(oc_off & 0xFFFFFFFFULL));
            dp[9] = static_cast<int32_t>(static_cast<uint32_t>(oc_off >> 32));
            dp[10] = static_cast<int32_t>(static_cast<uint32_t>(gb_off & 0xFFFFFFFFULL));
            dp[11] = static_cast<int32_t>(static_cast<uint32_t>(gb_off >> 32));
            dp[12] = static_cast<int32_t>(static_cast<uint32_t>(st_off & 0xFFFFFFFFULL));
            dp[13] = static_cast<int32_t>(static_cast<uint32_t>(st_off >> 32));
            dp[14] = static_cast<int32_t>(ci * 64u);
            dp[15] = static_cast<int32_t>(ue.m_cnt);
          }
          const uint64_t total_sc_grps = 10ULL * 64ULL;
          const uint64_t sc[4] = {k_cur, topk, max_u, total_sc_grps};
          void* const bufs[8] = {vk_ws_buf,     vk_ws_buf, vk_ws_buf,
                                 vk_ws_buf,     dense_buf, slab_pool_buf,
                                 ws_buf,        vk_ws_buf};
          const uint64_t offs[8] = {vk.h_lat.off,      vk.u_tok_ids.off,
                                    vk.u_slot_ids.off, d_off,
                                    lut_offs[tbl0],    0ULL,
                                    ws.v5_w1_scales.off, vk.h_act.off};
          const uint64_t lens[8] = {h_lat_len,
                                    vk.u_tok_ids.len,
                                    vk.u_slot_ids.len,
                                    static_cast<uint64_t>(chunk) * 64ULL,
                                    4096ULL,
                                    slab_pool_bytes,
                                    total_sc_grps * 24ULL * 64ULL,
                                    h_act_len};
          const int bar =
              (!do_w2) ? ((base + chunk < count) ? 1 : barrier_after_last) : 0;
          if (Dispatch(kernels.vk_mxfp4_v5_w1_batch, 32, chunk, 1, sc, 4,
                       bufs, offs, lens, 8, bar) != 0)
            return -1;
        } else {
          for (uint32_t ci = 0; ci < chunk; ++ci) {
            const auto& ue = subset[base + ci];
            const uint32_t na = ue.hdr.n_alive;
            const uint32_t n_grp = (na + 63u) / 64u;
            const uint64_t s_base = SlotBaseOff(ue.slab_slot);
            const uint64_t u64 = static_cast<uint64_t>(ue.u_idx);
            const uint64_t tc_off = vk.u_tok_cnt.off + u64 * 64ULL;
            const uint64_t ti_off = vk.u_tok_ids.off + u64 * 64ULL;
            const uint64_t si_off = vk.u_slot_ids.off + u64 * 64ULL;
            const uint64_t desc_off = vk.u_desc.off + u64 * 64ULL;
            int32_t* dptr = reinterpret_cast<int32_t*>(vk_ws_host + desc_off);
            dptr[0] = static_cast<int32_t>(na);
            dptr[1] = dptr[2] = dptr[3] = 0;
            dptr[4] = static_cast<int32_t>(ue.hdr.w1_base_e8m0);
            dptr[5] = 0;
            dptr[6] = static_cast<int32_t>(ue.hdr.flags & NC16_SLAB_FLAG_W1_SCATTER);
            dptr[7] = 0;
            const uint64_t w1_sc_off =
                ws.v5_w1_scales.off + static_cast<uint64_t>(ci) * 64ULL * 24ULL * 64ULL;
            if (kernels.vk_mxfp4_v5_w1) {
              const uint64_t sc[6] = {
                  k_cur,
                  topk,
                  1ULL,
                  na,
                  n_grp,
                  static_cast<uint64_t>(ue.hdr.w1_stream_len / 2u)};
              void* const bufs[12] = {vk_ws_buf,     vk_ws_buf,     vk_ws_buf,
                                      vk_ws_buf,     vk_ws_buf,     dense_buf,
                                      slab_pool_buf, slab_pool_buf, slab_pool_buf,
                                      slab_pool_buf, ws_buf,        vk_ws_buf};
              const uint64_t offs[12] = {vk.h_lat.off,
                                         tc_off,
                                         ti_off,
                                         si_off,
                                         desc_off,
                                         lut_offs[ue.hdr.tbl_w1_nib],
                                         s_base + ue.hdr.w1_meta_off,
                                         s_base + ue.hdr.w1_orig_col_off,
                                         s_base + ue.hdr.w1_grp_base_off,
                                         s_base + ue.hdr.w1_stream_off,
                                         w1_sc_off,
                                         vk.h_act.off};
              const uint64_t lens[12] = {h_lat_len,
                                         4ULL,
                                         64ULL,
                                         64ULL,
                                         32ULL,
                                         4096ULL,
                                         static_cast<uint64_t>(na) * 4ULL,
                                         static_cast<uint64_t>(na) * 2ULL,
                                         static_cast<uint64_t>(n_grp) * 4ULL,
                                         ue.hdr.w1_stream_len,
                                         static_cast<uint64_t>(n_grp) * 24ULL * 64ULL,
                                         h_act_len};
              const int bar =
                  (!do_w2 && ci + 1u == chunk)
                      ? ((base + chunk < count) ? 1 : barrier_after_last)
                      : 0;
              if (Dispatch(kernels.vk_mxfp4_v5_w1, 32, 1, 1, sc, 6, bufs, offs,
                           lens, 12, bar) != 0)
                return -1;
            } else {
              const uint64_t sc[4] = {1ULL, na, n_grp,
                                      static_cast<uint64_t>(ue.hdr.w1_stream_len / 2u)};
              for (uint32_t m = 0; m < ue.m_cnt; ++m) {
                const uint64_t t_idx = static_cast<uint64_t>(ue.tok_ids[m]);
                const uint64_t s_idx = static_cast<uint64_t>(ue.slot_ids[m]);
                const uint64_t lat_off =
                    vk.h_lat.off + t_idx * expert_latent_dim * 4ULL;
                const uint64_t h_off =
                    vk.h_act.off + (t_idx * topk + s_idx) * 4096ULL * 4ULL;
                void* const bufs[10] = {vk_ws_buf,     param_f32_buf, vk_ws_buf,
                                        dense_buf,     slab_pool_buf, slab_pool_buf,
                                        slab_pool_buf, slab_pool_buf, ws_buf,
                                        vk_ws_buf};
                const uint64_t offs[10] = {lat_off,
                                           slot_id_zero.off,
                                           desc_off,
                                           lut_offs[ue.hdr.tbl_w1_nib],
                                           s_base + ue.hdr.w1_meta_off,
                                           s_base + ue.hdr.w1_orig_col_off,
                                           s_base + ue.hdr.w1_grp_base_off,
                                           s_base + ue.hdr.w1_stream_off,
                                           w1_sc_off,
                                           h_off};
                const uint64_t lens[10] = {expert_latent_dim * 4ULL,
                                           slot_id_zero.len,
                                           32ULL,
                                           4096ULL,
                                           static_cast<uint64_t>(na) * 4ULL,
                                           static_cast<uint64_t>(na) * 2ULL,
                                           static_cast<uint64_t>(n_grp) * 4ULL,
                                           ue.hdr.w1_stream_len,
                                           static_cast<uint64_t>(n_grp) * 24ULL * 64ULL,
                                           4096ULL * 4ULL};
                const bool is_last =
                    (ci + 1u == chunk) && (m + 1u == ue.m_cnt);
                const int bar = (!do_w2 && is_last) ? ((base + chunk < count) ? 1 : barrier_after_last) : 0;
                if (Dispatch(kernels.tans_mxfp4_v5_w1, 32, 1, 1, sc, 4, bufs,
                             offs, lens, 10, bar) != 0)
                  return -1;
              }
            }
          }
        }
      }
      // 3. Decode e8m0_w2 (1 single batched dispatch, overlaps with w1!)
      if (do_w2) {
        bool can_b_sc2 = (kernels.tans_e8m0_v5_decode_batch != nullptr);
        const uint16_t tbl0 = subset[base].hdr.tbl_w2_scale;
        for (uint32_t ci = 0; ci < chunk; ++ci) {
          if (subset[base + ci].hdr.tbl_w2_scale != tbl0) {
            can_b_sc2 = false;
            break;
          }
        }
        if (can_b_sc2) {
          const uint64_t d_off =
              ws.v5_sc_desc.off + (160ULL + chunk_desc_idx) * 64ULL;
          for (uint32_t ci = 0; ci < chunk; ++ci) {
            const auto& ue = subset[base + ci];
            const uint64_t s_base = SlotBaseOff(ue.slab_slot);
            const uint64_t init_off = s_base + ue.hdr.w2_scales_off;
            const uint64_t st_off = init_off + 64ULL;
            int32_t* sd = reinterpret_cast<int32_t*>(
                ws_host + d_off + static_cast<uint64_t>(ci) * 64ULL);
            sd[0] = 1536;
            sd[1] = static_cast<int32_t>(static_cast<uint32_t>(init_off & 0xFFFFFFFFULL));
            sd[2] = static_cast<int32_t>(static_cast<uint32_t>(init_off >> 32));
            sd[3] = static_cast<int32_t>(static_cast<uint32_t>(st_off & 0xFFFFFFFFULL));
            sd[4] = static_cast<int32_t>(static_cast<uint32_t>(st_off >> 32));
            sd[5] = static_cast<int32_t>((ue.hdr.w2_scales_len - 64u) / 2u);
            sd[6] = static_cast<int32_t>(ci * 1536u);
            sd[7] = 0;
            sd[8] = 255;
          }
          const uint64_t total_rows = 10ULL * 1536ULL;
          const uint64_t sc[1] = {total_rows};
          void* const bufs[4] = {ws_buf, dense_buf, slab_pool_buf, ws_buf};
          const uint64_t offs[4] = {d_off, lut_offs[tbl0], 0ULL,
                                    ws.v5_w2_scales.off};
          const uint64_t lens[4] = {static_cast<uint64_t>(chunk) * 64ULL,
                                    2048ULL, slab_pool_bytes,
                                    total_rows * 64ULL};
          if (Dispatch(kernels.tans_e8m0_v5_decode_batch, chunk, 1, 1, sc, 1,
                       bufs, offs, lens, 4, /*barrier_after=*/1) != 0)
            return -1;
        } else {
          for (uint32_t ci = 0; ci < chunk; ++ci) {
            const auto& ue = subset[base + ci];
            const uint64_t s_base = SlotBaseOff(ue.slab_slot);
            const uint64_t sc_desc_off =
                ws.v5_sc_desc.off + static_cast<uint64_t>(160u + ue.u_idx) * 64ULL;
            int32_t* sd = reinterpret_cast<int32_t*>(ws_host + sc_desc_off);
            sd[0] = 1536;
            sd[1] = sd[2] = sd[3] = sd[4] = 0;
            sd[5] = 255;
            const uint64_t sc_u16_len = (ue.hdr.w2_scales_len - 64u) / 2u;
            const uint64_t sc[3] = {64ULL, sc_u16_len, 1536ULL};
            const uint64_t w2_sc_off =
                ws.v5_w2_scales.off + static_cast<uint64_t>(ci) * 768ULL * 128ULL;
            void* const bufs[5] = {ws_buf, dense_buf, slab_pool_buf,
                                   slab_pool_buf, ws_buf};
            const uint64_t offs[5] = {sc_desc_off, lut_offs[ue.hdr.tbl_w2_scale],
                                      s_base + ue.hdr.w2_scales_off,
                                      s_base + ue.hdr.w2_scales_off + 64ULL,
                                      w2_sc_off};
            const uint64_t lens[5] = {24ULL, 2048ULL, 64ULL,
                                      ue.hdr.w2_scales_len - 64ULL,
                                      768ULL * 128ULL};
            if (Dispatch(kernels.tans_e8m0_v5_decode, 1, 1, 1, sc, 3, bufs,
                         offs, lens, 5, (ci + 1u == chunk) ? 1 : 0) != 0)
              return -1;
          }
        }
      }
      // 4. Dispatch w2 (1 single batched dispatch for all `chunk` zskip_1l experts!)
      if (do_w2) {
        bool can_b_w2 = (kernels.vk_mxfp4_v5_w2_zskip_batch != nullptr);
        const uint16_t tbl0 = subset[base].hdr.tbl_w2_nib;
        for (uint32_t ci = 0; ci < chunk; ++ci) {
          if ((subset[base + ci].hdr.flags & NC16_SLAB_FLAG_W2_V5_ZSKIP_1L) == 0 ||
              subset[base + ci].hdr.tbl_w2_nib != tbl0) {
            can_b_w2 = false;
            break;
          }
        }
        if (can_b_w2) {
          cur_moe_is_v5 = true;
          cur_moe_combine_slots = topk * 16u;
          const uint64_t d_off = vk.u_w2_desc.off + chunk_desc_idx * 64ULL;
          for (uint32_t ci = 0; ci < chunk; ++ci) {
            const auto& ue = subset[base + ci];
            const uint64_t s_base = SlotBaseOff(ue.slab_slot);
            const uint64_t g64_off = s_base + ue.hdr.w2_col_off_off;
            const uint64_t cl_off = g64_off + 256ULL;
            const uint64_t st_off = s_base + ue.hdr.w2_stream_off;
            int32_t* dp = reinterpret_cast<int32_t*>(
                vk_ws_host + d_off + static_cast<uint64_t>(ci) * 64ULL);
            dp[0] = static_cast<int32_t>(ue.u_idx);
            dp[1] = static_cast<int32_t>(ue.hdr.w2_base_e8m0);
            dp[2] = static_cast<int32_t>(ue.hdr.w2_stream_len / 2u);
            dp[3] = static_cast<int32_t>(ci * 768u);
            dp[4] = static_cast<int32_t>(static_cast<uint32_t>(g64_off & 0xFFFFFFFFULL));
            dp[5] = static_cast<int32_t>(static_cast<uint32_t>(g64_off >> 32));
            dp[6] = static_cast<int32_t>(static_cast<uint32_t>(cl_off & 0xFFFFFFFFULL));
            dp[7] = static_cast<int32_t>(static_cast<uint32_t>(cl_off >> 32));
            dp[8] = static_cast<int32_t>(static_cast<uint32_t>(st_off & 0xFFFFFFFFULL));
            dp[9] = static_cast<int32_t>(static_cast<uint32_t>(st_off >> 32));
            dp[10] = static_cast<int32_t>(ue.m_cnt);
          }
          const uint64_t total_sc_rows = 10ULL * 768ULL;
          const uint64_t sc[4] = {k_cur, topk, max_u, total_sc_rows};
          void* const bufs[9] = {vk_ws_buf,     vk_ws_buf, vk_ws_buf,
                                 vk_ws_buf,     vk_ws_buf, dense_buf,
                                 ws_buf,        slab_pool_buf, vk_ws_buf};
          const uint64_t offs[9] = {vk.h_act.off,      vk.u_tok_ids.off,
                                    vk.u_slot_ids.off, vk.u_weights.off,
                                    d_off,             lut_offs[tbl0],
                                    ws.v5_w2_scales.off, 0ULL,
                                    vk.slot_out.off};
          const uint64_t lens[9] = {h_act_len,
                                    vk.u_tok_ids.len,
                                    vk.u_slot_ids.len,
                                    vk.u_weights.len,
                                    static_cast<uint64_t>(chunk) * 64ULL,
                                    4096ULL,
                                    total_sc_rows * 128ULL,
                                    slab_pool_bytes,
                                    slot_out_v5_len};
          const int bar = (base + chunk < count) ? 1 : barrier_after_last;
          if (Dispatch(kernels.vk_mxfp4_v5_w2_zskip_batch, 8, chunk, 1, sc, 4,
                       bufs, offs, lens, 9, bar) != 0)
            return -1;
        } else {
          for (uint32_t ci = 0; ci < chunk; ++ci) {
            const auto& ue = subset[base + ci];
            const uint64_t s_base = SlotBaseOff(ue.slab_slot);
            const uint64_t u64 = static_cast<uint64_t>(ue.u_idx);
            const uint64_t ti_off = vk.u_tok_ids.off + u64 * 64ULL;
            const uint64_t si_off = vk.u_slot_ids.off + u64 * 64ULL;
            const uint64_t tw_off = vk.u_weights.off + u64 * 64ULL;
            const uint64_t desc_off = vk.u_w2_desc.off + u64 * 64ULL;
            int32_t* dptr = reinterpret_cast<int32_t*>(vk_ws_host + desc_off);
            const uint64_t w2_sc_off =
                ws.v5_w2_scales.off + static_cast<uint64_t>(ci) * 768ULL * 128ULL;
            const bool is_rm = (ue.hdr.flags & NC16_SLAB_FLAG_W2_V5_ROWMAJOR) != 0;
            cur_moe_is_v5 = true;
            cur_moe_combine_slots = is_rm ? topk : (topk * 16u);
            if (is_rm) {
              const uint32_t na = ue.hdr.n_alive;
              const uint64_t alive_off =
                  vk.v5_alive_idx.off + u64 * 4096ULL * 2ULL;
              ExtractAliveColsFromBitmap(
                  ue.hdr.alive_bitmap,
                  reinterpret_cast<uint16_t*>(vk_ws_host + alive_off), na);
              dptr[0] = static_cast<int32_t>(na);
              dptr[1] = dptr[2] = dptr[3] = 0;
              dptr[4] = static_cast<int32_t>(ue.hdr.w2_base_e8m0);
              dptr[5] = dptr[6] = dptr[7] = 0;
              const uint64_t sc[6] = {
                  1ULL, 768ULL, 12ULL,
                  static_cast<uint64_t>(ue.hdr.w2_stream_len / 2u), 768ULL, na};
              for (uint32_t m = 0; m < ue.m_cnt; ++m) {
                const uint64_t t_idx = static_cast<uint64_t>(ue.tok_ids[m]);
                const uint64_t s_idx = static_cast<uint64_t>(ue.slot_ids[m]);
                const uint64_t h_off =
                    vk.h_act.off + (t_idx * topk + s_idx) * 4096ULL * 4ULL;
                const uint64_t rw_off =
                    vk.top_w.off + (t_idx * topk + s_idx) * 4ULL;
                const uint64_t so_off =
                    vk.slot_out.off + (t_idx * topk + s_idx) * 768ULL * 4ULL;
                void* const bufs[12] = {vk_ws_buf,     param_f32_buf, vk_ws_buf,
                                        vk_ws_buf,     dense_buf,     slab_pool_buf,
                                        slab_pool_buf, slab_pool_buf, slab_pool_buf,
                                        ws_buf,        vk_ws_buf,     vk_ws_buf};
                const uint64_t offs[12] = {h_off,
                                           slot_id_zero.off,
                                           rw_off,
                                           desc_off,
                                           lut_offs[ue.hdr.tbl_w2_nib],
                                           s_base + ue.hdr.w2_col_off_off,
                                           s_base + ue.hdr.w2_orig_row_off,
                                           s_base + ue.hdr.w2_grp_base_off,
                                           s_base + ue.hdr.w2_stream_off,
                                           w2_sc_off,
                                           alive_off,
                                           so_off};
                const uint64_t lens[12] = {4096ULL * 4ULL,
                                           slot_id_zero.len,
                                           4ULL,
                                           32ULL,
                                           4096ULL,
                                           3072ULL,
                                           1536ULL,
                                           48ULL,
                                           ue.hdr.w2_stream_len,
                                           768ULL * 128ULL,
                                           static_cast<uint64_t>(na) * 2ULL,
                                           768ULL * 4ULL};
                const bool is_last =
                    (ci + 1u == chunk) && (m + 1u == ue.m_cnt);
                const int bar = is_last ? ((base + chunk < count) ? 1 : barrier_after_last) : 0;
                if (Dispatch(kernels.tans_mxfp4_v5_w2_rm, 12, 1, 1, sc, 6, bufs,
                             offs, lens, 12, bar) != 0)
                  return -1;
              }
            } else if (kernels.vk_mxfp4_v5_w2_zskip) {
              const uint64_t sc[8] = {
                  k_cur,
                  topk,
                  ue.m_cnt,
                  768ULL,
                  64ULL,
                  4096ULL,
                  static_cast<uint64_t>(ue.hdr.w2_stream_len / 2u),
                  I32ToU64(static_cast<int32_t>(ue.hdr.w2_base_e8m0))};
              void* const bufs[10] = {vk_ws_buf,     vk_ws_buf,     vk_ws_buf,
                                      vk_ws_buf,     dense_buf,     ws_buf,
                                      slab_pool_buf, slab_pool_buf, slab_pool_buf,
                                      vk_ws_buf};
              const uint64_t offs[10] = {vk.h_act.off,
                                         ti_off,
                                         si_off,
                                         tw_off,
                                         lut_offs[ue.hdr.tbl_w2_nib],
                                         w2_sc_off,
                                         s_base + ue.hdr.w2_col_off_off,
                                         s_base + ue.hdr.w2_col_off_off + 256ULL,
                                         s_base + ue.hdr.w2_stream_off,
                                         vk.slot_out.off};
              const uint64_t lens[10] = {h_act_len,
                                         64ULL,
                                         64ULL,
                                         64ULL,
                                         4096ULL,
                                         768ULL * 128ULL,
                                         256ULL,
                                         4096ULL,
                                         ue.hdr.w2_stream_len,
                                         slot_out_v5_len};
              const int bar =
                  (ci + 1u == chunk)
                      ? ((base + chunk < count) ? 1 : barrier_after_last)
                      : 0;
              if (Dispatch(kernels.vk_mxfp4_v5_w2_zskip, 8, 1, 1, sc, 8, bufs,
                           offs, lens, 10, bar) != 0)
                return -1;
            } else {
              dptr[0] = static_cast<int32_t>(ue.hdr.n_alive);
              dptr[1] = dptr[2] = dptr[3] = dptr[4] = dptr[5] = dptr[6] = 0;
              dptr[7] = static_cast<int32_t>(ue.hdr.w2_base_e8m0);
              const uint64_t sc[5] = {
                  1ULL, 768ULL, 64ULL, 4096ULL,
                  static_cast<uint64_t>(ue.hdr.w2_stream_len / 2u)};
              for (uint32_t m = 0; m < ue.m_cnt; ++m) {
                const uint64_t t_idx = static_cast<uint64_t>(ue.tok_ids[m]);
                const uint64_t s_idx = static_cast<uint64_t>(ue.slot_ids[m]);
                const uint64_t h_off =
                    vk.h_act.off + (t_idx * topk + s_idx) * 4096ULL * 4ULL;
                const uint64_t rw_off =
                    vk.top_w.off + (t_idx * topk + s_idx) * 4ULL;
                const uint64_t so_off =
                    vk.slot_out.off +
                    (t_idx * topk + s_idx) * 16ULL * 768ULL * 4ULL;
                void* const bufs[10] = {vk_ws_buf,     param_f32_buf, vk_ws_buf,
                                        vk_ws_buf,     dense_buf,     ws_buf,
                                        slab_pool_buf, slab_pool_buf, slab_pool_buf,
                                        vk_ws_buf};
                const uint64_t offs[10] = {h_off,
                                           slot_id_zero.off,
                                           rw_off,
                                           desc_off,
                                           lut_offs[ue.hdr.tbl_w2_nib],
                                           w2_sc_off,
                                           s_base + ue.hdr.w2_col_off_off,
                                           s_base + ue.hdr.w2_col_off_off + 256ULL,
                                           s_base + ue.hdr.w2_stream_off,
                                           so_off};
                const uint64_t lens[10] = {4096ULL * 4ULL,
                                           slot_id_zero.len,
                                           4ULL,
                                           32ULL,
                                           4096ULL,
                                           768ULL * 128ULL,
                                           256ULL,
                                           4096ULL,
                                           ue.hdr.w2_stream_len,
                                           16ULL * 768ULL * 4ULL};
                const bool is_last =
                    (ci + 1u == chunk) && (m + 1u == ue.m_cnt);
                const int bar = is_last ? ((base + chunk < count) ? 1 : barrier_after_last) : 0;
                if (Dispatch(kernels.tans_mxfp4_v5_w2_zskip, 8, 1, 1, sc, 5,
                             bufs, offs, lens, 10, bar) != 0)
                  return -1;
              }
            }
          }
        }
      }
    }
    return 0;
  }

  // v6 HUF_PAIR verify-k (#1045): per-token batched k1 kernels. for each
  // token t this dispatches nc16_k1_e8m0_v5_batch (e8m0 scale decode) +
  // nc16_k1_huf_pair_w1_batch + nc16_k1_huf_pair_w2_zskip_batch over THIS
  // subset's experts routing at t. outputs are indexed by the routing
  // slot_k carried in each descriptor, so hit and miss calls write disjoint
  // (t, slot_k) cells and the batch-1/batch-2 pipeline needs no dummy
  // descriptors:
  //   h_act    [K, topk, 4096] f32        (vk.h_act band t)
  //   slot_out [K, topk*8, 768] f32 packed (vk.slot_out band t, n_comb=topk*8)
  // weight streams are re-read once per token (the k1 batch kernels have no
  // token axis); the 1x-weight-read token-bucketed v6 batch kernels remain
  // neon item C. bit-exact vs K=1 because K=1 uses these same kernels.
  if (IsV6Slab(subset[0].hdr)) {
    cur_moe_is_v5 = false;
    cur_moe_is_v6 = true;
    cur_moe_combine_slots = topk * 8u;
    if (topk != 10u) {
      SetDecodeError("v6 verify-k moe: topk must be 10 (vk workspace layout)");
      return -1;
    }
    if (!vk_ws_buf || !vk_ws_host || vk.v6_vk_e8_desc.len == 0 ||
        vk.h_act.len < static_cast<uint64_t>(k_cur) * topk * 4096ULL * 4ULL ||
        vk.slot_out.len < static_cast<uint64_t>(k_cur) * topk * 8ULL * 768ULL * 4ULL) {
      SetDecodeError("v6 verify-k moe: vk workspace / desc slices missing");
      return -1;
    }
    void* const k1_w1_fb =
        (v7_wide_active() && kernels.v7_huf_pair_w1_b128)
            ? kernels.v7_huf_pair_w1_b128
            : kernels.k1_huf_pair_w1_batch;
    void* const k1_w2_fb =
        (v7_wide_active() && kernels.v7_huf_pair_w2_zskip_b128)
            ? kernels.v7_huf_pair_w2_zskip_b128
            : kernels.k1_huf_pair_w2_zskip_batch;
    void* const w1_vk_k =
        v7_wide_active() ? kernels.v7_huf_pair_w1_vk_b128
                         : kernels.vk_v6_huf_pair_w1_batch;
    if (!kernels.k1_e8m0_batch || (do_w1 && !k1_w1_fb && !w1_vk_k) ||
        (do_w2 && !k1_w2_fb && !kernels.vk_v6_huf_pair_w2_zskip_batch)) {
      SetDecodeError("v6 verify-k moe: k1 batch kernels not loaded");
      return -1;
    }
    if (ws.v5_w1_scales.len < static_cast<uint64_t>(topk) * kV6MoeW1ScalesBytes ||
        ws.v5_w2_scales.len < static_cast<uint64_t>(topk) * kV6MoeW2ScalesBytes) {
      SetDecodeError("v6 verify-k moe: scale workspace slices too small");
      return -1;
    }
    // validate every slab once (mirrors UseK1MoeBatched + V6W2ExtentBase)
    constexpr uint32_t kV6Req =
        NC16_SLAB_FLAG_V6_HUF_PAIR_W1 | NC16_SLAB_FLAG_V6_HUF_PAIR_W2Z |
        NC16_SLAB_FLAG_V6_SCALES_TANS | NC16_SLAB_FLAG_V6_SPLIT_W1W2 |
        NC16_SLAB_FLAG_V6_W2_PAGED4K;
    for (uint32_t i = 0; i < count; ++i) {
      const auto& ue = subset[i];
      const auto& h = ue.hdr;
      if (!IsV6Slab(h)) {
        SetDecodeError("v6 verify-k moe: subset mixes slab versions");
        return -1;
      }
      if ((h.flags & kV6Req) != kV6Req || h.n_alive == 0 || h.n_alive > 4096u ||
          h.w1_scales_len < 64u || h.w1_stream_len < MinW1StreamBytes(h)) {
        SetDecodeError("v6 verify-k moe: slab fails k1 batch requirements");
        return -1;
      }
      if (ue.item_id < 0 ||
          static_cast<size_t>(ue.item_id) >= expert_toc.size() || ue.slab_slot < 0) {
        SetDecodeError("v6 verify-k moe: bad item_id/slab_slot");
        return -1;
      }
      const uint64_t s_base = SlotBaseOff(ue.slab_slot);
      const uint64_t w1_ext = SlabW1ExtentBytes(h);
      const uint64_t w2_base = s_base + w1_ext;
      const uint64_t slab_bytes =
          expert_toc[static_cast<size_t>(ue.item_id)].slab_bytes;
      if (w1_ext > slab_bytes ||
          w2_base + kV6MoeW2V6HeaderBytes > slab_pool_bytes ||
          s_base + slab_bytes > slab_pool_bytes) {
        SetDecodeError("v6 verify-k moe: slab extent outside pool");
        return -1;
      }
      nc16_v6_w2_hdr_t w2h = {};
      std::memcpy(&w2h, slab_pool_host + w2_base, kV6MoeW2V6HeaderBytes);
      if (w2h.magic != NC16_V6_W2_MAGIC || w2h.scales_codec != 1u ||
          w2h.scales_len < 64u || w2h.col_dir_len != 4352u ||
          w2h.stream_u16 < 4u || w2h.n_alive != h.n_alive) {
        SetDecodeError("v6 verify-k moe: bad w2 extent header");
        return -1;
      }
      if ((s_base & 63ULL) || (h.w1_scales_off & 63ULL) ||
          (h.w1_orig_col_off & 63ULL) || (h.w1_grp_base_off & 63ULL) ||
          (h.w1_stream_off & 63ULL) || ((w2_base + w2h.scales_off) & 63ULL) ||
          ((w2_base + w2h.col_dir_off) & 63ULL) ||
          ((w2_base + w2h.stream_off) & 63ULL)) {
        SetDecodeError("v6 verify-k moe: slab arrays not 64 B aligned");
        return -1;
      }
      const uint16_t tbls[5] = {h.tbl_w1_scale, h.tbl_w1_scale_ctx1, h.tbl_w1_nib,
                                h.tbl_w2_scale, h.tbl_w2_nib};
      for (uint16_t tbl : tbls) {
        if (tbl >= NC16_DECODE_MAX_TABLES || !lut_valid[tbl]) {
          SetDecodeError("v6 verify-k moe: invalid lut table id");
          return -1;
        }
      }
      if (lut_offs[h.tbl_w1_scale] + 2048ULL > dense_buf_bytes ||
          lut_offs[h.tbl_w1_scale_ctx1] != lut_offs[h.tbl_w1_scale] + 1024ULL ||
          lut_offs[h.tbl_w2_scale] + 2048ULL > dense_buf_bytes ||
          lut_offs[h.tbl_w1_nib] + 4096ULL > dense_buf_bytes ||
          lut_offs[h.tbl_w2_nib] + 4096ULL > dense_buf_bytes) {
        SetDecodeError("v6 verify-k moe: lut staging out of dense pool");
        return -1;
      }
    }
    // zero h_act once per layer before the first w1 call that owns bank 0
    // (dead cols must read 0.0 for the w2 zero-skip); the miss call owns
    // bank 1 when n_hit > 0 and must not clobber batch-1 h_act cells.
    if (do_w1 && desc_base == 0u) {
      std::memset(vk_ws_host + vk.h_act.off, 0,
                  static_cast<uint64_t>(k_cur) * topk * 4096ULL * 4ULL);
    }
    const uint64_t max_u = vk.u_tok_ids.len / 64ULL;
    const bool use_vk_scales_160 =
        (vk.v6_w1_scales.len >= 160ULL * kV6MoeW1ScalesBytes &&
         vk.v6_w2_scales.len >= 160ULL * kV6MoeW2ScalesBytes &&
         vk.v6_w2_scales.off > vk.v6_w1_scales.off);
    void* const sc_buf = use_vk_scales_160 ? vk_ws_buf : ws_buf;
    const uint64_t w1_sc_base =
        use_vk_scales_160 ? vk.v6_w1_scales.off : ws.v5_w1_scales.off;
    const uint64_t w2_sc_base =
        use_vk_scales_160 ? vk.v6_w2_scales.off : ws.v5_w2_scales.off;
    const uint64_t w2_sc_len =
        use_vk_scales_160 ? vk.v6_w2_scales.len : ws.v5_w2_scales.len;
    const uint64_t w2_rel_base = w2_sc_base - w1_sc_base;
    const uint64_t out_total = w2_rel_base + w2_sc_len;
    const uint32_t max_chunk = use_vk_scales_160 ? 160u : 10u;

    // Fast 1x-weight-read token-bucketed v6 verify-K HUF_PAIR path
    // (nc16_verify_k_v6.loom): decodes each unique expert ONCE across all
    // tokens routed to it, in a single chunk up to 128 (LPT-sorted by m_cnt desc)!
    if (w1_vk_k &&
        kernels.vk_v6_huf_pair_w2_zskip_batch &&
        (static_cast<uint64_t>(desc_base) + count) * 80ULL <=
            vk.v6_vk_e8_desc.len &&
        (static_cast<uint64_t>(desc_base) + count) * 64ULL <= vk.u_desc.len &&
        (static_cast<uint64_t>(desc_base) + count) * 64ULL <=
            vk.u_w2_desc.len) {
      VkUniqueExpert sorted_sub[NC16_VERIFY_MAX_K * 10];
      const VkUniqueExpert* sub_ptr = subset;
      if (count > 1u && count <= NC16_VERIFY_MAX_K * 10u) {
        std::memcpy(sorted_sub, subset, count * sizeof(VkUniqueExpert));
        std::sort(sorted_sub, sorted_sub + count,
                  [](const VkUniqueExpert& a, const VkUniqueExpert& b) {
                    if (a.m_cnt != b.m_cnt) return a.m_cnt > b.m_cnt;
                    return a.u_idx < b.u_idx;
                  });
        sub_ptr = sorted_sub;
      }
      const uint64_t slot_out_v6_len =
          static_cast<uint64_t>(k_cur) * topk * 8ULL * 768ULL * 4ULL;
      for (uint32_t base = 0; base < count; base += max_chunk) {
        const uint32_t chunk = std::min<uint32_t>(max_chunk, count - base);
        const uint64_t chunk_idx = static_cast<uint64_t>(desc_base + base);
        const uint64_t e8_off = vk.v6_vk_e8_desc.off + chunk_idx * 80ULL;
        const uint64_t w1_d_off = vk.u_desc.off + chunk_idx * 64ULL;
        const uint64_t w2_d_off = vk.u_w2_desc.off + chunk_idx * 64ULL;
        int32_t* const e8d = reinterpret_cast<int32_t*>(vk_ws_host + e8_off);
        uint32_t n_e8 = 0;
        for (uint32_t ci = 0; ci < chunk; ++ci) {
          const auto& ue = sub_ptr[base + ci];
          const uint64_t u64 = static_cast<uint64_t>(ue.u_idx);
          std::memcpy(vk_ws_host + vk.u_tok_ids.off + u64 * 64ULL, ue.tok_ids,
                      ue.m_cnt * sizeof(int32_t));
          std::memcpy(vk_ws_host + vk.u_slot_ids.off + u64 * 64ULL, ue.slot_ids,
                      ue.m_cnt * sizeof(int32_t));
          std::memcpy(vk_ws_host + vk.u_weights.off + u64 * 64ULL, ue.weights,
                      ue.m_cnt * sizeof(float));

          const auto& h = ue.hdr;
          const uint64_t s_base = SlotBaseOff(ue.slab_slot);
          const uint64_t w2_base = s_base + SlabW1ExtentBytes(h);
          nc16_v6_w2_hdr_t w2h = {};
          std::memcpy(&w2h, slab_pool_host + w2_base, kV6MoeW2V6HeaderBytes);

          if (do_w1) {
            int32_t* const q = e8d + static_cast<size_t>(n_e8++) * 10;
            const uint32_t n_grp = (h.n_alive + 63u) / 64u;
            q[0] = static_cast<int32_t>(n_grp * 24u);
            q[1] = static_cast<int32_t>((s_base + h.w1_scales_off) >> 6);
            q[2] =
                static_cast<int32_t>((s_base + h.w1_scales_off + 64ULL) >> 6);
            q[3] = static_cast<int32_t>((h.w1_scales_len - 64u) / 2u);
            q[4] = static_cast<int32_t>(lut_offs[h.tbl_w1_scale] >> 6);
            q[5] = static_cast<int32_t>(static_cast<uint64_t>(ci) *
                                        kV6MoeW1ScalesBytes);
            q[6] = 24;
            q[7] = static_cast<int32_t>(h.w1_base_e8m0);
            q[8] = (v7_wide_active() && (h.flags & NC16_SLAB_FLAG_V7_W1_B128))
                       ? 2
                       : 0;
            q[9] = 0;

            const uint64_t oc_off = s_base + h.w1_orig_col_off;
            const uint64_t gb_off = s_base + h.w1_grp_base_off;
            const uint64_t st_off = s_base + h.w1_stream_off;
            const uint64_t lut1_off = lut_offs[h.tbl_w1_nib];
            int32_t* const dp = reinterpret_cast<int32_t*>(
                vk_ws_host + w1_d_off + static_cast<uint64_t>(ci) * 64ULL);
            dp[0] = static_cast<int32_t>(h.n_alive);
            dp[1] = static_cast<int32_t>(n_grp);
            dp[2] = static_cast<int32_t>(ue.u_idx);
            dp[3] = static_cast<int32_t>(h.w1_base_e8m0);
            dp[4] = (h.w1_orig_col_off != 0) ? 1 : 0;
            dp[5] = static_cast<int32_t>(h.w1_stream_len / 2u);
            dp[6] = static_cast<int32_t>(
                static_cast<uint32_t>(oc_off & 0xFFFFFFFFULL));
            dp[7] = static_cast<int32_t>(static_cast<uint32_t>(oc_off >> 32));
            dp[8] = static_cast<int32_t>(
                static_cast<uint32_t>(gb_off & 0xFFFFFFFFULL));
            dp[9] = static_cast<int32_t>(static_cast<uint32_t>(gb_off >> 32));
            dp[10] = static_cast<int32_t>(
                static_cast<uint32_t>(st_off & 0xFFFFFFFFULL));
            dp[11] = static_cast<int32_t>(static_cast<uint32_t>(st_off >> 32));
            dp[12] = static_cast<int32_t>(ci * 64u);
            dp[13] = static_cast<int32_t>(
                static_cast<uint32_t>(lut1_off & 0xFFFFFFFFULL));
            dp[14] =
                static_cast<int32_t>(static_cast<uint32_t>(lut1_off >> 32));
            dp[15] = static_cast<int32_t>(ue.m_cnt);
          }
          if (do_w2) {
            int32_t* const q = e8d + static_cast<size_t>(n_e8++) * 10;
            q[0] = 1536;
            q[1] = static_cast<int32_t>((w2_base + w2h.scales_off) >> 6);
            q[2] =
                static_cast<int32_t>((w2_base + w2h.scales_off + 64ULL) >> 6);
            q[3] = static_cast<int32_t>((w2h.scales_len - 64u) / 2u);
            q[4] = static_cast<int32_t>(lut_offs[h.tbl_w2_scale] >> 6);
            q[5] = static_cast<int32_t>(w2_rel_base +
                                        static_cast<uint64_t>(ci) *
                                            kV6MoeW2ScalesBytes);
            q[6] = 0;
            q[7] = 255;
            q[8] = 1;  // fused transpose into [max_sc_slots, 128, 24, 32]
            q[9] = 0;

            const uint64_t g64_off = w2_base + w2h.col_dir_off;
            const uint64_t cl_off = g64_off + 256ULL;
            const uint64_t w2_st_off = w2_base + w2h.stream_off;
            const uint64_t lut2_off = lut_offs[h.tbl_w2_nib];
            int32_t* const dp = reinterpret_cast<int32_t*>(
                vk_ws_host + w2_d_off + static_cast<uint64_t>(ci) * 64ULL);
            dp[0] = static_cast<int32_t>(ue.u_idx);
            dp[1] = static_cast<int32_t>(w2h.base_e8m0);
            dp[2] = static_cast<int32_t>(w2h.stream_u16);
            dp[3] = static_cast<int32_t>(ci);
            dp[4] = static_cast<int32_t>(
                static_cast<uint32_t>(g64_off & 0xFFFFFFFFULL));
            dp[5] = static_cast<int32_t>(static_cast<uint32_t>(g64_off >> 32));
            dp[6] = static_cast<int32_t>(
                static_cast<uint32_t>(cl_off & 0xFFFFFFFFULL));
            dp[7] = static_cast<int32_t>(static_cast<uint32_t>(cl_off >> 32));
            dp[8] = static_cast<int32_t>(
                static_cast<uint32_t>(w2_st_off & 0xFFFFFFFFULL));
            dp[9] =
                static_cast<int32_t>(static_cast<uint32_t>(w2_st_off >> 32));
            dp[10] = static_cast<int32_t>(ue.m_cnt);
            dp[11] = static_cast<int32_t>(
                static_cast<uint32_t>(lut2_off & 0xFFFFFFFFULL));
            dp[12] =
                static_cast<int32_t>(static_cast<uint32_t>(lut2_off >> 32));
            dp[13] = dp[14] = dp[15] = 0;
          }
        }
        if (n_e8 > 0) {
          const uint64_t sc_e8[2] = {out_total, slab_pool_bytes};
          void* const bufs_e8[4] = {vk_ws_buf, dense_buf, slab_pool_buf,
                                    sc_buf};
          const uint64_t offs_e8[4] = {e8_off, 0ULL, 0ULL, w1_sc_base};
          const uint64_t lens_e8[4] = {static_cast<uint64_t>(n_e8) * 40ULL,
                                       dense_buf_bytes, slab_pool_bytes,
                                       out_total};
          if (Dispatch(kernels.k1_e8m0_batch, n_e8, 2, 1, sc_e8, 2, bufs_e8,
                       offs_e8, lens_e8, 4, 1) != 0)
            return -1;
        }
        if (do_w1) {
          const uint64_t total_sc_grps = static_cast<uint64_t>(max_chunk) * 64ULL;
          const uint64_t sc_w1[4] = {k_cur, topk, max_u, total_sc_grps};
          void* const bufs_w1[8] = {vk_ws_buf,     vk_ws_buf, vk_ws_buf,
                                    vk_ws_buf,     dense_buf, slab_pool_buf,
                                    sc_buf,        vk_ws_buf};
          const uint64_t offs_w1[8] = {vk.h_lat.off,      vk.u_tok_ids.off,
                                       vk.u_slot_ids.off, w1_d_off,
                                       0ULL,              0ULL,
                                       w1_sc_base,        vk.h_act.off};
          const uint64_t lens_w1[8] = {h_lat_len,
                                       vk.u_tok_ids.len,
                                       vk.u_slot_ids.len,
                                       static_cast<uint64_t>(chunk) * 64ULL,
                                       dense_buf_bytes,
                                       slab_pool_bytes,
                                       static_cast<uint64_t>(max_chunk) *
                                           kV6MoeW1ScalesBytes,
                                       h_act_len};
          const int bar =
              do_w2 ? 1 : ((base + chunk < count) ? 1 : barrier_after_last);
          if (Dispatch(w1_vk_k, 16, chunk, 1, sc_w1, 4,
                       bufs_w1, offs_w1, lens_w1, 8, bar) != 0)
            return -1;
        }
        if (do_w2) {
          const uint64_t sc_w2[4] = {k_cur, topk, max_u,
                                     static_cast<uint64_t>(max_chunk)};
          void* const bufs_w2[9] = {vk_ws_buf,     vk_ws_buf, vk_ws_buf,
                                    vk_ws_buf,     vk_ws_buf, dense_buf,
                                    sc_buf,        slab_pool_buf, vk_ws_buf};
          const uint64_t offs_w2[9] = {vk.h_act.off,      vk.u_tok_ids.off,
                                       vk.u_slot_ids.off, vk.u_weights.off,
                                       w2_d_off,          0ULL,
                                       w2_sc_base,        0ULL,
                                       vk.slot_out.off};
          const uint64_t lens_w2[9] = {h_act_len,
                                       vk.u_tok_ids.len,
                                       vk.u_slot_ids.len,
                                       vk.u_weights.len,
                                       static_cast<uint64_t>(chunk) * 64ULL,
                                       dense_buf_bytes,
                                       static_cast<uint64_t>(max_chunk) *
                                           kV6MoeW2ScalesBytes,
                                       slab_pool_bytes,
                                       slot_out_v6_len};
          const int bar = (base + chunk < count) ? 1 : barrier_after_last;
          if (Dispatch(kernels.vk_v6_huf_pair_w2_zskip_batch, 8, chunk, 1,
                       sc_w2, 4, bufs_w2, offs_w2, lens_w2, 9, bar) != 0)
            return -1;
        }
      }
      return 0;
    }
    const uint64_t bank_sel = (desc_base > 0u) ? 1ULL : 0ULL;
    const uint64_t e8_bank =
        vk.v6_vk_e8_desc.off + bank_sel * (vk.v6_vk_e8_desc.len / 2ULL);
    const uint64_t w1_bank =
        vk.v6_vk_w1_desc.off + bank_sel * (vk.v6_vk_w1_desc.len / 2ULL);
    const uint64_t w2_bank =
        vk.v6_vk_w2_desc.off + bank_sel * (vk.v6_vk_w2_desc.len / 2ULL);
    const uint64_t hact_tok = static_cast<uint64_t>(topk) * 4096ULL * 4ULL;
    const uint64_t so_tok = static_cast<uint64_t>(topk) * 8ULL * 768ULL * 4ULL;
    for (uint32_t t = 0; t < k_cur; ++t) {
      int32_t* const e8d = reinterpret_cast<int32_t*>(
          vk_ws_host + e8_bank + static_cast<uint64_t>(t) * 1024ULL);
      int32_t* const w1d = reinterpret_cast<int32_t*>(
          vk_ws_host + w1_bank + static_cast<uint64_t>(t) * 512ULL);
      int32_t* const w2d = reinterpret_cast<int32_t*>(
          vk_ws_host + w2_bank + static_cast<uint64_t>(t) * 512ULL);
      uint32_t n_it = 0;
      uint32_t n_e8 = 0;
      for (uint32_t i = 0; i < count; ++i) {
        const auto& ue = subset[i];
        for (uint32_t m = 0; m < ue.m_cnt; ++m) {
          if (ue.tok_ids[m] != static_cast<int32_t>(t)) continue;
          const int32_t slot_k = ue.slot_ids[m];
          if (n_it >= kV6MoeMaxSubset) {
            // per-token desc regions are 512 B (10 x 48 B) / 1024 B
            // (25 x 40 B e8 entries); never stage past them.
            SetDecodeError("v6 verify-k moe: per-token desc region overflow");
            return -1;
          }
          if (slot_k < 0 || slot_k >= static_cast<int32_t>(topk)) {
            SetDecodeError("v6 verify-k moe: slot_k out of range");
            return -1;
          }
          const auto& h = ue.hdr;
          const uint64_t s_base = SlotBaseOff(ue.slab_slot);
          const uint64_t w2_base = s_base + SlabW1ExtentBytes(h);
          nc16_v6_w2_hdr_t w2h = {};
          std::memcpy(&w2h, slab_pool_host + w2_base, kV6MoeW2V6HeaderBytes);
          if (do_w1) {
            int32_t* const e = w1d + static_cast<size_t>(n_it) * 12;
            e[0] = slot_k;
            e[1] = static_cast<int32_t>(h.n_alive);
            e[2] = static_cast<int32_t>(h.w1_base_e8m0);
            e[3] = (h.w1_orig_col_off != 0) ? 1 : 0;
            e[4] = static_cast<int32_t>(lut_offs[h.tbl_w1_nib] >> 6);
            e[5] = static_cast<int32_t>((s_base + h.w1_orig_col_off) >> 6);
            e[6] = static_cast<int32_t>((s_base + h.w1_grp_base_off) >> 6);
            e[7] = static_cast<int32_t>((s_base + h.w1_stream_off) >> 6);
            e[8] = static_cast<int32_t>(h.w1_stream_len / 2u);
            e[9] = e[10] = e[11] = 0;
            int32_t* const q = e8d + static_cast<size_t>(n_e8++) * 10;
            const uint32_t n_grp = (h.n_alive + 63u) / 64u;
            q[0] = static_cast<int32_t>(n_grp * 24u);
            q[1] = static_cast<int32_t>((s_base + h.w1_scales_off) >> 6);
            q[2] = static_cast<int32_t>((s_base + h.w1_scales_off + 64ULL) >> 6);
            q[3] = static_cast<int32_t>((h.w1_scales_len - 64u) / 2u);
            q[4] = static_cast<int32_t>(lut_offs[h.tbl_w1_scale] >> 6);
            q[5] = static_cast<int32_t>(static_cast<uint64_t>(slot_k) *
                                        kV6MoeW1ScalesBytes);
            q[6] = 24;
            q[7] = static_cast<int32_t>(h.w1_base_e8m0);
            q[8] = (v7_wide_active() && (h.flags & NC16_SLAB_FLAG_V7_W1_B128))
                       ? 2
                       : 0;
            q[9] = 0;
          }
          if (do_w2) {
            int32_t* const e = w2d + static_cast<size_t>(n_it) * 12;
            e[0] = slot_k;
            e[1] = static_cast<int32_t>(w2h.base_e8m0);
            e[2] = static_cast<int32_t>(lut_offs[h.tbl_w2_nib] >> 6);
            e[3] = static_cast<int32_t>((w2_base + w2h.col_dir_off) >> 6);
            e[4] = static_cast<int32_t>((w2_base + w2h.col_dir_off + 256ULL) >> 6);
            e[5] = static_cast<int32_t>((w2_base + w2h.stream_off) >> 6);
            e[6] = static_cast<int32_t>(w2h.stream_u16);
            e[7] = e[8] = e[9] = e[10] = e[11] = 0;
            int32_t* const q = e8d + static_cast<size_t>(n_e8++) * 10;
            q[0] = 1536;
            q[1] = static_cast<int32_t>((w2_base + w2h.scales_off) >> 6);
            q[2] = static_cast<int32_t>((w2_base + w2h.scales_off + 64ULL) >> 6);
            q[3] = static_cast<int32_t>((w2h.scales_len - 64u) / 2u);
            q[4] = static_cast<int32_t>(lut_offs[h.tbl_w2_scale] >> 6);
            q[5] = static_cast<int32_t>(w2_rel_base +
                                        static_cast<uint64_t>(slot_k) *
                                            kV6MoeW2ScalesBytes);
            q[6] = 0;
            q[7] = 255;
            q[8] = 1;  // fused transpose into the batch-w2 scale layout
            q[9] = 0;
          }
          ++n_it;
        }
      }
      if (n_it == 0) continue;
      if (n_e8 > 0) {
        const uint64_t sc[2] = {out_total, slab_pool_bytes};
        void* const bufs[4] = {vk_ws_buf, dense_buf, slab_pool_buf, ws_buf};
        const uint64_t offs[4] = {e8_bank + static_cast<uint64_t>(t) * 1024ULL,
                                  0ULL, 0ULL, ws.v5_w1_scales.off};
        const uint64_t lens[4] = {static_cast<uint64_t>(n_e8) * 40ULL,
                                  dense_buf_bytes, slab_pool_bytes, out_total};
        if (Dispatch(kernels.k1_e8m0_batch, n_e8, 2, 1, sc, 2, bufs, offs,
                     lens, 4, 1) != 0)
          return -1;
      }
      if (do_w1) {
        const uint64_t sc[2] = {topk, slab_pool_bytes};
        void* const bufs[6] = {vk_ws_buf, vk_ws_buf, dense_buf, slab_pool_buf,
                               ws_buf, vk_ws_buf};
        const uint64_t offs[6] = {
            vk.h_lat.off + static_cast<uint64_t>(t) * 768ULL * 4ULL,
            w1_bank + static_cast<uint64_t>(t) * 512ULL, 0ULL, 0ULL,
            ws.v5_w1_scales.off,
            vk.h_act.off + static_cast<uint64_t>(t) * hact_tok};
        const uint64_t lens[6] = {768ULL * 4ULL,
                                  static_cast<uint64_t>(n_it) * 48ULL,
                                  dense_buf_bytes, slab_pool_bytes,
                                  ws.v5_w1_scales.len, hact_tok};
        if (Dispatch(k1_w1_fb, kV6MoeW1GridX, n_it, 1, sc,
                     2, bufs, offs, lens, 6, 1) != 0)
          return -1;
      }
      if (do_w2) {
        const uint64_t sc[2] = {topk, slab_pool_bytes};
        void* const bufs[7] = {vk_ws_buf, vk_ws_buf, vk_ws_buf, dense_buf,
                               slab_pool_buf, ws_buf, vk_ws_buf};
        const uint64_t offs[7] = {
            vk.h_act.off + static_cast<uint64_t>(t) * hact_tok,
            vk.top_w.off + static_cast<uint64_t>(t) * topk * 4ULL,
            w2_bank + static_cast<uint64_t>(t) * 512ULL, 0ULL, 0ULL,
            ws.v5_w2_scales.off,
            vk.slot_out.off + static_cast<uint64_t>(t) * so_tok};
        const uint64_t lens[7] = {hact_tok, static_cast<uint64_t>(topk) * 4ULL,
                                  static_cast<uint64_t>(n_it) * 48ULL,
                                  dense_buf_bytes, slab_pool_bytes,
                                  ws.v5_w2_scales.len, so_tok};
        if (Dispatch(k1_w2_fb, 8, n_it, 1, sc, 2,
                     bufs, offs, lens, 7, 1) != 0)
          return -1;
      }
    }
    return 0;
  }

  // v3 W2_RAW_KM fast batched unique-expert #884 verify_k kernels!
  cur_moe_is_v5 = false;
  cur_moe_combine_slots = topk * 32u;
  if (!kernels.vk_mxfp4_w1 || !kernels.vk_mxfp4_w2_raw) {
    SetDecodeError("missing nc16_mxfp4_w1_verify_k / w2_raw_verify_k kernels");
    return -1;
  }

  if (do_w1) {
    for (uint32_t i = 0; i < count; ++i) {
      const auto& ue = subset[i];
      const uint32_t na = ue.hdr.n_alive;
      const uint16_t tbl = ue.hdr.tbl_w1_nib;
      if (tbl >= NC16_DECODE_MAX_TABLES || !lut_valid[tbl]) {
        SetDecodeError("invalid v3 verify_k tbl_w1_nib");
        return -1;
      }
      const uint64_t s_base = SlotBaseOff(ue.slab_slot);
      const uint64_t u64 = static_cast<uint64_t>(ue.u_idx);
      const uint64_t tc_off = vk.u_tok_cnt.off + u64 * 64ULL;
      const uint64_t ti_off = vk.u_tok_ids.off + u64 * 64ULL;
      const uint64_t si_off = vk.u_slot_ids.off + u64 * 64ULL;
      const uint64_t tw_off = vk.u_weights.off + u64 * 64ULL;
      const uint64_t desc_off = vk.u_desc.off + u64 * 64ULL;
      const uint64_t cnt_off = vk.u_cnt.off + u64 * 32ULL * 4ULL;
      const uint64_t col_off = vk.u_col.off + u64 * 32ULL * 128ULL * 4ULL;

      *reinterpret_cast<int32_t*>(vk_ws_host + tc_off) =
          static_cast<int32_t>(ue.m_cnt);
      std::memcpy(vk_ws_host + ti_off, ue.tok_ids,
                  ue.m_cnt * sizeof(int32_t));
      std::memcpy(vk_ws_host + si_off, ue.slot_ids,
                  ue.m_cnt * sizeof(int32_t));
      std::memcpy(vk_ws_host + tw_off, ue.weights, ue.m_cnt * sizeof(float));
      int32_t* dp = reinterpret_cast<int32_t*>(vk_ws_host + desc_off);
      dp[0] = static_cast<int32_t>(na);
      dp[1] = 0;
      dp[2] = 0;
      dp[3] = static_cast<int32_t>(ue.hdr.w1_base_e8m0);
      dp[4] = 0;
      dp[5] = 0;
      dp[6] = 0;
      dp[7] = static_cast<int32_t>(ue.hdr.flags & NC16_SLAB_FLAG_W1_SCATTER);

      const uint64_t sc[5] = {k_cur, topk, 1ULL, na,
                              static_cast<uint64_t>(ue.hdr.w1_stream_len / 4u)};
      void* const bufs[13] = {vk_ws_buf,     vk_ws_buf,     param_f32_buf,
                              vk_ws_buf,     vk_ws_buf,     vk_ws_buf,
                              vk_ws_buf,     dense_buf,     slab_pool_buf,
                              slab_pool_buf, vk_ws_buf,     vk_ws_buf,
                              vk_ws_buf};
      const uint64_t offs[13] = {vk.h_lat.off,
                                 vk.u_count_one.off,
                                 slot_id_zero.off,
                                 tc_off,
                                 ti_off,
                                 si_off,
                                 desc_off,
                                 lut_offs[tbl],
                                 s_base + ue.hdr.w1_meta_off,
                                 s_base + ue.hdr.w1_stream_off,
                                 vk.h_act.off,
                                 cnt_off,
                                 col_off};
      const uint64_t lens[13] = {h_lat_len,
                                 4ULL,
                                 slot_id_zero.len,
                                 4ULL,
                                 64ULL,
                                 64ULL,
                                 32ULL,
                                 4096ULL,
                                 ue.hdr.w1_meta_len,
                                 ue.hdr.w1_stream_len,
                                 h_act_len,
                                 32ULL * 4ULL,
                                 32ULL * 128ULL * 4ULL};
      const int bar = (i + 1u == count) ? (do_w2 ? 1 : barrier_after_last) : 0;
      if (Dispatch(kernels.vk_mxfp4_w1, 32, 1, 1, sc, 5, bufs, offs, lens,
                   13, bar) != 0)
        return -1;
    }
  }

  if (do_w2) {
    for (uint32_t i = 0; i < count; ++i) {
      const auto& ue = subset[i];
      const uint64_t s_base = SlotBaseOff(ue.slab_slot);
      const uint64_t u64 = static_cast<uint64_t>(ue.u_idx);
      const uint64_t tc_off = vk.u_tok_cnt.off + u64 * 64ULL;
      const uint64_t ti_off = vk.u_tok_ids.off + u64 * 64ULL;
      const uint64_t si_off = vk.u_slot_ids.off + u64 * 64ULL;
      const uint64_t tw_off = vk.u_weights.off + u64 * 64ULL;
      const uint64_t desc_off = vk.u_desc.off + u64 * 64ULL;
      const uint64_t cnt_off = vk.u_cnt.off + u64 * 32ULL * 4ULL;
      const uint64_t col_off = vk.u_col.off + u64 * 32ULL * 128ULL * 4ULL;

      const uint64_t sc[5] = {k_cur, topk, 1ULL, 128ULL,
                              static_cast<uint64_t>(ue.hdr.w2_stream_len)};
      void* const bufs[14] = {vk_ws_buf,     vk_ws_buf,     param_f32_buf,
                              vk_ws_buf,     vk_ws_buf,     vk_ws_buf,
                              vk_ws_buf,     vk_ws_buf,     vk_ws_buf,
                              vk_ws_buf,     param_f32_buf, slab_pool_buf,
                              slab_pool_buf, vk_ws_buf};
      const uint64_t offs[14] = {vk.h_act.off,
                                 vk.u_count_one.off,
                                 slot_id_zero.off,
                                 tc_off,
                                 ti_off,
                                 si_off,
                                 tw_off,
                                 cnt_off,
                                 col_off,
                                 desc_off,
                                 kvalues_mxfp4.off,
                                 s_base + ue.hdr.w2_scales_off,
                                 s_base + ue.hdr.w2_stream_off,
                                 vk.slot_out.off};
      const uint64_t lens[14] = {h_act_len,
                                 4ULL,
                                 slot_id_zero.len,
                                 4ULL,
                                 64ULL,
                                 64ULL,
                                 64ULL,
                                 32ULL * 4ULL,
                                 32ULL * 128ULL * 4ULL,
                                 32ULL,
                                 kvalues_mxfp4.len,
                                 ue.hdr.w2_scales_len,
                                 ue.hdr.w2_stream_len,
                                 slot_out_v3_len};
      const int bar = (i + 1u == count) ? barrier_after_last : 0;
      if (Dispatch(kernels.vk_mxfp4_w2_raw, 32, 1, 1, sc, 5, bufs, offs, lens,
                   14, bar) != 0)
        return -1;
    }
  }
  return 0;
}

int DecodeContext::VkRecordMoeMergeAndWrite(uint32_t k_cur, const nc16_block_desc_t& b,
                             int32_t abliterate) {
  // 1+2. Combine slots + latent_norm per token -> vk.routed_norm[k_cur, 768]
  const uint64_t n_comb = (cur_moe_is_v5 || cur_moe_is_v6)
                              ? static_cast<uint64_t>(cur_moe_combine_slots)
                              : static_cast<uint64_t>(topk * 32u);
  const uint64_t lat_s = static_cast<uint64_t>(expert_latent_dim) * 4ULL;
  if (cur_moe_is_v6 && kernels.vk_v6_w2_combine_rmsnorm &&
      expert_latent_dim == 768u) {
    const uint64_t slot_all_bytes =
        static_cast<uint64_t>(k_cur) * n_comb * 768ULL * 4ULL;
    const uint64_t c_sc[2] = {n_comb, F32ToU64(rms_eps)};
    void* const c_bufs[3] = {vk_ws_buf, dense_buf, vk_ws_buf};
    const uint64_t c_offs[3] = {vk.slot_out.off, b.moe_latent_norm_w.off,
                                vk.routed_norm.off};
    const uint64_t c_lens[3] = {slot_all_bytes, b.moe_latent_norm_w.len,
                                k_cur * lat_s};
    if (Dispatch(kernels.vk_v6_w2_combine_rmsnorm, 1, k_cur, 1, c_sc, 2,
                 c_bufs, c_offs, c_lens, 3, 1) != 0)
      return -1;
  } else if (cur_moe_is_v6 && kernels.k1_w2_combine_rmsnorm &&
             expert_latent_dim == 768u) {
    const uint64_t slot_tok_bytes = n_comb * 768ULL * 4ULL;
    const uint64_t c_sc[2] = {n_comb, F32ToU64(rms_eps)};
    for (uint32_t t = 0; t < k_cur; ++t) {
      void* const c_bufs[3] = {vk_ws_buf, dense_buf, vk_ws_buf};
      const uint64_t c_offs[3] = {vk.slot_out.off + t * slot_tok_bytes,
                                  b.moe_latent_norm_w.off,
                                  vk.routed_norm.off + t * lat_s};
      const uint64_t c_lens[3] = {slot_tok_bytes, b.moe_latent_norm_w.len,
                                  lat_s};
      const int bar = (t + 1u == k_cur) ? 1 : 0;
      if (Dispatch(kernels.k1_w2_combine_rmsnorm, 1, 1, 1, c_sc, 2, c_bufs,
                   c_offs, c_lens, 3, bar) != 0)
        return -1;
    }
  } else if (cur_moe_is_v5 && kernels.tans_mxfp4_v5_w2_combine_rmsnorm &&
             expert_latent_dim == 768u) {
    const uint64_t c_sc[3] = {n_comb, F32ToU64(rms_eps), I32ToU64(1)};
    void* const c_bufs[3] = {vk_ws_buf, dense_buf, vk_ws_buf};
    const uint64_t c_offs[3] = {vk.slot_out.off, b.moe_latent_norm_w.off,
                                vk.routed_norm.off};
    const uint64_t c_lens[3] = {k_cur * n_comb * 768ULL * 4ULL,
                                b.moe_latent_norm_w.len, k_cur * lat_s};
    if (Dispatch(kernels.tans_mxfp4_v5_w2_combine_rmsnorm, 1, k_cur, 1, c_sc,
                 3, c_bufs, c_offs, c_lens, 3, 1) != 0)
      return -1;
  } else {
    if (cur_moe_is_v5 && kernels.tans_mxfp4_v5_w2_combine) {
      const uint64_t c_sc[1] = {n_comb};
      void* const c_bufs[2] = {vk_ws_buf, vk_ws_buf};
      const uint64_t c_offs[2] = {vk.slot_out.off, vk.routed_sum.off};
      const uint64_t c_lens[2] = {k_cur * n_comb * 768ULL * 4ULL,
                                  k_cur * 768ULL * 4ULL};
      if (Dispatch(kernels.tans_mxfp4_v5_w2_combine, 3, k_cur, 1, c_sc, 1,
                   c_bufs, c_offs, c_lens, 2, 1) != 0)
        return -1;
    } else {
      const uint64_t slot_tok_bytes = n_comb * 768ULL * 4ULL;
      const uint64_t rsum_tok_bytes = 768ULL * 4ULL;
      const uint64_t c_sc[1] = {n_comb};
      for (uint32_t t = 0; t < k_cur; ++t) {
        void* const c_bufs[2] = {vk_ws_buf, vk_ws_buf};
        const uint64_t c_offs[2] = {vk.slot_out.off + t * slot_tok_bytes,
                                    vk.routed_sum.off + t * rsum_tok_bytes};
        const uint64_t c_lens[2] = {slot_tok_bytes, rsum_tok_bytes};
        const int bar = (t + 1u == k_cur) ? 1 : 0;
        if (Dispatch(kernels.tans_mxfp4_w2_combine, 3, 1, 1, c_sc, 1, c_bufs,
                     c_offs, c_lens, 2, bar) != 0)
          return -1;
      }
    }

    // 2. latent_norm per token -> vk.routed_norm[k_cur, 768]
    const uint64_t n_sc[3] = {expert_latent_dim, F32ToU64(rms_eps), I32ToU64(1)};
    for (uint32_t t = 0; t < k_cur; ++t) {
      void* const n_bufs[3] = {vk_ws_buf, dense_buf, vk_ws_buf};
      const uint64_t n_offs[3] = {vk.routed_sum.off + t * lat_s,
                                  b.moe_latent_norm_w.off,
                                  vk.routed_norm.off + t * lat_s};
      const uint64_t n_lens[3] = {lat_s, b.moe_latent_norm_w.len, lat_s};
      const int bar = (t + 1u == k_cur) ? 1 : 0;
      if (Dispatch(kernels.rmsnorm_f32, 1, 1, 1, n_sc, 3, n_bufs, n_offs,
                   n_lens, 3, bar) != 0)
        return -1;
    }
  }

  // 3. Batched routed_expert_up_proj -> vk.routed_out[k_cur, 3072]
  if (UseVkV6FastPath() && b.block_idx >= 0 &&
      static_cast<size_t>(b.block_idx) < k1_blocks.size() &&
      k1_blocks[static_cast<size_t>(b.block_idx)].moe_up_ks.valid) {
    const auto& ke = k1_blocks[static_cast<size_t>(b.block_idx)].moe_up_ks;
    if (VkDispatchV6Shk2KsplitOnly(k_cur, b.moe_up_proj, ke, vk.routed_norm,
                                   vk.zskip_partial, 1) != 0)
      return -1;
    if (VkDispatchV6Combine(k_cur, b.moe_up_proj.n_out, ke.ks, 0,
                            vk.zskip_partial, vk.upd, {}, {}, vk.routed_out,
                            1) != 0)
      return -1;
  } else {
    if (DispatchDenseLinearEx(b.moe_up_proj, vk_ws_buf, vk.routed_norm.off,
                              k_cur * lat_s, vk_ws_buf, vk.routed_out.off,
                              k_cur * static_cast<uint64_t>(dim) * 4ULL, k_cur,
                              0, 1) != 0)
      return -1;
  }

  // 4+5. Fused BF16 vec_add(routed_out, shared_out) + write_streams when available!
  const uint32_t gx = (dim + 255u) / 256u;
  const uint64_t v_sc[1] = {dim};
  const uint64_t d_s = static_cast<uint64_t>(dim) * 4ULL;
  const uint64_t st_s = 3ULL * d_s;
  if (kernels.vk_v6_vec_add_write_streams) {
    void* const f_bufs[5] = {vk_ws_buf, vk_ws_buf, vk_ws_buf, param_f32_buf,
                             param_f32_buf};
    const uint64_t f_offs[5] = {vk.routed_out.off, vk.shared_out.off,
                                vk.streams.off, b.ffn_write_logit.off,
                                b.ffn_ret_logit.off};
    const uint64_t f_lens[5] = {k_cur * d_s, k_cur * d_s, k_cur * st_s,
                                b.ffn_write_logit.len, b.ffn_ret_logit.len};
    if (Dispatch(kernels.vk_v6_vec_add_write_streams, gx, k_cur, 1, v_sc, 1,
                 f_bufs, f_offs, f_lens, 5, 1) != 0)
      return -1;
    return VkDispatchMaybeAbliterate(k_cur, b, abliterate);
  }
  if (kernels.vec_add_write_streams) {
    for (uint32_t t = 0; t < k_cur; ++t) {
      void* const f_bufs[5] = {vk_ws_buf, vk_ws_buf, vk_ws_buf, param_f32_buf,
                               param_f32_buf};
      const uint64_t f_offs[5] = {vk.routed_out.off + t * d_s,
                                  vk.shared_out.off + t * d_s,
                                  vk.streams.off + t * st_s,
                                  b.ffn_write_logit.off, b.ffn_ret_logit.off};
      const uint64_t f_lens[5] = {d_s, d_s, st_s, b.ffn_write_logit.len,
                                  b.ffn_ret_logit.len};
      const int bar = (t + 1u == k_cur) ? 1 : 0;
      if (Dispatch(kernels.vec_add_write_streams, gx, 1, 1, v_sc, 1, f_bufs,
                   f_offs, f_lens, 5, bar) != 0)
        return -1;
    }
    return VkDispatchMaybeAbliterate(k_cur, b, abliterate);
  }
  for (uint32_t t = 0; t < k_cur; ++t) {
    void* const v_bufs[3] = {vk_ws_buf, vk_ws_buf, vk_ws_buf};
    const uint64_t v_offs[3] = {vk.routed_out.off + t * d_s,
                                vk.shared_out.off + t * d_s,
                                vk.upd.off + t * d_s};
    const uint64_t v_lens[3] = {d_s, d_s, d_s};
    const int bar = (t + 1u == k_cur) ? 1 : 0;
    if (Dispatch(kernels.vec_add_f32, gx, 1, 1, v_sc, 1, v_bufs, v_offs,
                 v_lens, 3, bar) != 0)
      return -1;
  }

  // 5. write_streams + optional abliterate
  if (VkDispatchWriteStreams(k_cur, b.ffn_write_logit, b.ffn_ret_logit, 1) !=
      0)
    return -1;
  return VkDispatchMaybeAbliterate(k_cur, b, abliterate);
}

int DecodeContext::VkRecordFinalReadoutAndLmHead(uint32_t k_cur, int32_t mode,
                                  float cs_margin, bool* out_used_pen) {
  *out_used_pen = false;
  if (mode == NC16_DECODE_NO_LOGITS) return 0;

  if (VkDispatchReadStreamsRmsNorm(k_cur, final_read_logit, final_norm_w,
                                   vk.x_norm, 1) != 0)
    return -1;
  if (VkCaptureTapRows(k_cur, 4, 1) != 0) return -1;
  return VkRecordLmHeadFromXNorm(k_cur, mode, cs_margin, out_used_pen);
}

int DecodeContext::VkRecordLmHeadFromXNorm(uint32_t k_cur, int32_t mode,
                                           float cs_margin,
                                           bool* out_used_pen) {
  *out_used_pen = false;
  if (mode == NC16_DECODE_NO_LOGITS) return 0;

  if (pen_ready && mode == NC16_DECODE_GREEDY_CS && kernels.pen_eval_tau &&
      kernels.pen_collect && kernels.pen_eval_ids &&
      kernels.pen_fallback_scan && kernels.pen_argmax) {
    *out_used_pen = true;
    const uint32_t V = pen_vocab;
    const uint32_t K = pen_k;
    const uint32_t n_sh = (cs_n_shards == 256u) ? 200u : std::min<uint32_t>(cs_n_shards, 256u);
    const uint32_t max_s = 8192u;
    const uint64_t x_len = static_cast<uint64_t>(k_cur) * K * 4ULL;
    const uint64_t ub_len = static_cast<uint64_t>(k_cur) * V * 4ULL;
    const uint64_t sh_len = static_cast<uint64_t>(k_cur) * n_sh * 4ULL;
    const uint64_t sl_len = static_cast<uint64_t>(k_cur) * 64ULL * 4ULL;
    const uint64_t sv_len = static_cast<uint64_t>(k_cur) * max_s * 4ULL;
    const uint64_t k4_len = static_cast<uint64_t>(k_cur) * 4ULL;

    // 1. Batched Phase A screen: prefer exact Weighted Cauchy-Schwarz
    //    (wrad + inv_d -> 0 overflows, ~2-4 ms, zeroes surv_cnt/overflow on GPU!).
    bool did_weighted = false;
    if (pen_wrad_ready && k_cur == 1u && kernels.pen_screen_w) {
      const uint64_t sc[2] = {V, K};
      void* const bufs[10] = {vk_ws_buf, pen_buf,   pen_buf,   pen_buf,
                              pen_buf,   vk_ws_buf, vk_ws_buf, vk_ws_buf,
                              vk_ws_buf, vk_ws_buf};
      const uint64_t offs[10] = {vk.x_norm.off,       pen_q4_nib_off,
                                 pen_q4_scale_off,    pen_wrad_off,
                                 pen_inv_d_off,       vk.lmh_ub.off,
                                 vk.lmh_shard_ids.off, vk.lmh_shard_q.off,
                                 vk.lmh_surv_cnt.off, vk.lmh_overflow.off};
      const uint64_t lens[10] = {x_len,            pen_q4_nib_len,
                                 pen_q4_scale_len, pen_wrad_len,
                                 pen_inv_d_len,    ub_len,
                                 sh_len,           sh_len,
                                 k4_len,           k4_len};
      if (Dispatch(kernels.pen_screen_w, n_sh, 1, 1, sc, 2, bufs, offs, lens,
                   10, 1) != 0)
        return -1;
      did_weighted = true;
    } else if (pen_wrad_ready && kernels.vk_v6_pen_screen_w_k4) {
      if (k_cur <= 4u) {
        const uint64_t sc[3] = {V, K, k_cur};
        void* const bufs[10] = {vk_ws_buf, pen_buf,   pen_buf,   pen_buf,
                                pen_buf,   vk_ws_buf, vk_ws_buf, vk_ws_buf,
                                vk_ws_buf, vk_ws_buf};
        const uint64_t offs[10] = {vk.x_norm.off,       pen_q4_nib_off,
                                   pen_q4_scale_off,    pen_wrad_off,
                                   pen_inv_d_off,       vk.lmh_ub.off,
                                   vk.lmh_shard_ids.off, vk.lmh_shard_q.off,
                                   vk.lmh_surv_cnt.off, vk.lmh_overflow.off};
        const uint64_t lens[10] = {x_len,            pen_q4_nib_len,
                                   pen_q4_scale_len, pen_wrad_len,
                                   pen_inv_d_len,    ub_len,
                                   sh_len,           sh_len,
                                   k4_len,           k4_len};
        if (Dispatch(kernels.vk_v6_pen_screen_w_k4, n_sh, 1, 1, sc, 3, bufs,
                     offs, lens, 10, 1) != 0)
          return -1;
        did_weighted = true;
      } else if (kernels.vk_v6_pen_screen_w_k8 && kernels.vk_v6_transpose_x) {
        // Dispatch clean 5D ins=1408 pen_screen_w_k8 (100% occ, 0 spills!) over
        // 1 or 2 overlapped 8-token halves!
        const uint32_t n_tb = (k_cur + 7u) / 8u;
        const uint64_t half_xt = 8ULL * K * 4ULL;
        for (uint32_t tb = 0; tb < n_tb; ++tb) {
          const uint32_t k_sub = std::min<uint32_t>(8u, k_cur - tb * 8u);
          nc16_buf_slice_t src_sl{vk.x_norm.off + tb * half_xt,
                                  static_cast<uint64_t>(k_sub) * K * 4ULL};
          nc16_buf_slice_t dst_sl{vk.mlp_z.off + tb * half_xt, half_xt};
          if (VkDispatchV6TransposeX(k_sub, static_cast<uint32_t>(K), src_sl,
                                     dst_sl, (tb + 1u == n_tb) ? 1 : 0) != 0)
            return -1;
        }
        for (uint32_t tb = 0; tb < n_tb; ++tb) {
          const uint32_t k_sub = std::min<uint32_t>(8u, k_cur - tb * 8u);
          const uint64_t t_off = static_cast<uint64_t>(tb) * 8ULL;
          const uint64_t sc[3] = {V, K, k_sub};
          void* const bufs[10] = {vk_ws_buf, pen_buf,   pen_buf,   pen_buf,
                                  pen_buf,   vk_ws_buf, vk_ws_buf, vk_ws_buf,
                                  vk_ws_buf, vk_ws_buf};
          const uint64_t offs[10] = {
              vk.mlp_z.off + tb * half_xt,
              pen_q4_nib_off,
              pen_q4_scale_off,
              pen_wrad_off,
              pen_inv_d_off,
              vk.lmh_ub.off + t_off * V * 4ULL,
              vk.lmh_shard_ids.off + t_off * n_sh * 4ULL,
              vk.lmh_shard_q.off + t_off * n_sh * 4ULL,
              vk.lmh_surv_cnt.off + t_off * 4ULL,
              vk.lmh_overflow.off + t_off * 4ULL};
          const uint64_t lens[10] = {
              half_xt,
              pen_q4_nib_len,
              pen_q4_scale_len,
              pen_wrad_len,
              pen_inv_d_len,
              static_cast<uint64_t>(k_sub) * V * 4ULL,
              static_cast<uint64_t>(k_sub) * n_sh * 4ULL,
              static_cast<uint64_t>(k_sub) * n_sh * 4ULL,
              static_cast<uint64_t>(k_sub) * 4ULL,
              static_cast<uint64_t>(k_sub) * 4ULL};
          if (Dispatch(kernels.vk_v6_pen_screen_w_k8, n_sh, 1, 1, sc, 3, bufs,
                       offs, lens, 10, (tb + 1u == n_tb) ? 1 : 0) != 0)
            return -1;
        }
        did_weighted = true;
      }
    }

    if (!did_weighted) {
      // Zero per-token surv_cnt[k_cur] & overflow[k_cur] on host!
      std::memset(vk_ws_host + vk.lmh_surv_cnt.off, 0, k4_len);
      std::memset(vk_ws_host + vk.lmh_overflow.off, 0, k4_len);

      void* scr_k = nullptr;
      uint32_t kt = 4u;
      if (k_cur <= 4u && kernels.vk_lmh_screen_k4) {
        scr_k = kernels.vk_lmh_screen_k4;
        kt = 4u;
      } else if (k_cur <= 8u && kernels.vk_lmh_screen_k8) {
        scr_k = kernels.vk_lmh_screen_k8;
        kt = 8u;
      } else if (kernels.vk_lmh_screen_k16) {
        scr_k = kernels.vk_lmh_screen_k16;
        kt = 16u;
      }
      if (scr_k) {
        const uint32_t gy = (k_cur + kt - 1u) / kt;
        const uint64_t sc[3] = {V, K, k_cur};
        void* const bufs[9] = {vk_ws_buf, pen_buf,   pen_buf,
                               pen_buf,   vk_ws_buf, vk_ws_buf,
                               vk_ws_buf, vk_ws_buf, vk_ws_buf};
        const uint64_t offs[9] = {vk.x_norm.off,       pen_q4_nib_off,
                                  pen_q4_scale_off,    pen_rad_off,
                                  vk.lmh_ub.off,       vk.lmh_shard_ids.off,
                                  vk.lmh_shard_q.off,  vk.lmh_dummy_uc.off,
                                  vk.lmh_dummy_ov.off};
        const uint64_t lens[9] = {x_len,          pen_q4_nib_len,
                                  pen_q4_scale_len, pen_rad_len,
                                  ub_len,         sh_len,
                                  sh_len,         4ULL,
                                  4ULL};
        if (Dispatch(scr_k, n_sh, gy, 1, sc, 3, bufs, offs, lens, 9, 1) != 0)
          return -1;
      } else {
        const uint64_t sc[2] = {V, K};
        void* const bufs[9] = {vk_ws_buf, pen_buf,   pen_buf,
                               pen_buf,   vk_ws_buf, vk_ws_buf,
                               vk_ws_buf, vk_ws_buf, vk_ws_buf};
        const uint64_t offs[9] = {vk.x_norm.off,        pen_q4_nib_off,
                                  pen_q4_scale_off,     pen_rad_off,
                                  vk.lmh_ub.off,        vk.lmh_shard_ids.off,
                                  vk.lmh_shard_q.off,   vk.lmh_surv_cnt.off,
                                  vk.lmh_overflow.off};
        const uint64_t lens[9] = {x_len,          pen_q4_nib_len,
                                  pen_q4_scale_len, pen_rad_len,
                                  ub_len,         sh_len,
                                  sh_len,         k4_len,
                                  k4_len};
        if (Dispatch(kernels.pen_screen, n_sh, k_cur, 1, sc, 2, bufs, offs,
                     lens, 9, 1) != 0)
          return -1;
      }
    }

    // 2..6. Native batched T=k_cur Penumbra Phase B exact top-1!
    {
      const uint64_t sc[4] = {V, K, pen_res_words_count, n_sh};
      void* const bufs[9] = {vk_ws_buf, pen_buf,   pen_buf,
                             pen_buf,   pen_buf,   pen_buf,
                             vk_ws_buf, vk_ws_buf, vk_ws_buf};
      const uint64_t offs[9] = {vk.x_norm.off,         pen_q4_nib_off,
                                pen_q4_scale_off,      pen_row_off_off,
                                pen_chunk_len_off,     pen_res_words_off,
                                vk.lmh_shard_ids.off,  vk.lmh_shard_q.off,
                                vk.lmh_shard_logits.off};
      const uint64_t lens[9] = {x_len,             pen_q4_nib_len,
                                pen_q4_scale_len,  pen_row_off_len,
                                pen_chunk_len_len, pen_res_words_len,
                                sh_len,            sh_len,
                                sl_len};
      if (Dispatch(kernels.pen_eval_tau, 64, k_cur, 1, sc, 4, bufs, offs,
                   lens, 9, 1) != 0)
        return -1;
    }
    {
      const uint64_t sc[3] = {V, max_s, F32ToU64(cs_margin)};
      void* const bufs[6] = {vk_ws_buf, vk_ws_buf, vk_ws_buf,
                             vk_ws_buf, vk_ws_buf, vk_ws_buf};
      const uint64_t offs[6] = {vk.lmh_ub.off,          vk.lmh_shard_logits.off,
                                vk.lmh_tau.off,         vk.lmh_surv_cnt.off,
                                vk.lmh_surv_ids.off,    vk.lmh_overflow.off};
      const uint64_t lens[6] = {ub_len, sl_len, k4_len,
                                k4_len, sv_len, k4_len};
      if (Dispatch(kernels.pen_collect, 64, k_cur, 1, sc, 3, bufs, offs, lens,
                   6, 1) != 0)
        return -1;
    }
    {
      const uint64_t sc[4] = {V, K, pen_res_words_count, max_s};
      void* const bufs[9] = {vk_ws_buf, pen_buf,   pen_buf,
                             pen_buf,   pen_buf,   pen_buf,
                             vk_ws_buf, vk_ws_buf, vk_ws_buf};
      const uint64_t offs[9] = {vk.x_norm.off,        pen_q4_nib_off,
                                pen_q4_scale_off,     pen_row_off_off,
                                pen_chunk_len_off,    pen_res_words_off,
                                vk.lmh_surv_ids.off,  vk.lmh_surv_cnt.off,
                                vk.lmh_surv_logits.off};
      const uint64_t lens[9] = {x_len,             pen_q4_nib_len,
                                pen_q4_scale_len,  pen_row_off_len,
                                pen_chunk_len_len, pen_res_words_len,
                                sv_len,            k4_len,
                                sv_len};
      const uint32_t vk_eval_wgs = std::min<uint32_t>((max_s + 3u) / 4u, 1024u);
      if (Dispatch(kernels.pen_eval_ids, vk_eval_wgs, k_cur, 1, sc, 4, bufs,
                   offs, lens, 9, 1) != 0)
        return -1;
    }
    {
      const uint64_t sc[3] = {V, K, pen_res_words_count};
      void* const bufs[11] = {vk_ws_buf, pen_buf,   pen_buf,   pen_buf,
                              pen_buf,   pen_buf,   vk_ws_buf, vk_ws_buf,
                              vk_ws_buf, vk_ws_buf, vk_ws_buf};
      const uint64_t offs[11] = {vk.x_norm.off,       pen_q4_nib_off,
                                 pen_q4_scale_off,    pen_row_off_off,
                                 pen_chunk_len_off,   pen_res_words_off,
                                 vk.lmh_ub.off,       vk.lmh_tau.off,
                                 vk.lmh_overflow.off, vk.lmh_fb_ids.off,
                                 vk.lmh_fb_logits.off};
      const uint64_t lens[11] = {x_len,             pen_q4_nib_len,
                                 pen_q4_scale_len,  pen_row_off_len,
                                 pen_chunk_len_len, pen_res_words_len,
                                 ub_len,            k4_len,
                                 k4_len,            sh_len,
                                 sh_len};
      if (Dispatch(kernels.pen_fallback_scan, n_sh, k_cur, 1, sc, 3, bufs,
                   offs, lens, 11, 1) != 0)
        return -1;
    }
    {
      const uint64_t sc[3] = {V, max_s, n_sh};
      void* const bufs[8] = {vk_ws_buf, vk_ws_buf, vk_ws_buf, vk_ws_buf,
                             vk_ws_buf, vk_ws_buf, vk_ws_buf, vk_ws_buf};
      const uint64_t offs[8] = {vk.lmh_surv_cnt.off,  vk.lmh_overflow.off,
                                vk.lmh_surv_ids.off,  vk.lmh_surv_logits.off,
                                vk.lmh_fb_ids.off,    vk.lmh_fb_logits.off,
                                vk.lmh_out_id.off,    vk.lmh_out_logit.off};
      const uint64_t lens[8] = {k4_len, k4_len, sv_len, sv_len,
                                sh_len, sh_len, k4_len, k4_len};
      return Dispatch(kernels.pen_argmax, k_cur, 1, 1, sc, 3, bufs, offs,
                      lens, 8, 1);
    }
  }

  // Full batched dense output.weight fallback (when Penumbra disabled)
  if (output_weight.s1_len > 0) {
    return DispatchDenseLinearEx(
        output_weight, vk_ws_buf, vk.x_norm.off,
        static_cast<uint64_t>(k_cur) * output_weight.k_in * 4ULL, vk_ws_buf,
        vk.lmh_ub.off,
        static_cast<uint64_t>(k_cur) * output_weight.n_out * 4ULL, k_cur, 0,
        1);
  }
  return 0;
}

int DecodeContext::VkRunMoeBodyAndChainTail(uint32_t b_idx, uint32_t* io_k_cur,
                             int32_t token_pos_start, int32_t abliterate,
                             int32_t mode, float cs_margin,
                             uint32_t match_len, uint32_t* out_next_moe_idx,
                             bool* out_used_pen, uint64_t* out_sig) {
  if (ready_first_moe) rf_tracker.Reset();
  const auto& b = blocks[b_idx];
  uint32_t k_cur = *io_k_cur;
  const uint32_t moe_idx = static_cast<uint32_t>(b.moe_idx);
  const uint64_t t_route0 = NowUs();

  // 1. Round h_lat[0..k_cur-1] to BF16 & compute exact router top-10 in L1-cached
  //    stack buffers (eliminates uncached WC reads inside RLS PredictLayer!).
  float h_lat_loc[NC16_VERIFY_MAX_K * 768];
  float r_logits_loc[NC16_VERIFY_MAX_K * 512];
  float* h_lat_all = VkF32(vk.h_lat);
  std::memcpy(h_lat_loc, h_lat_all,
              static_cast<size_t>(k_cur) * expert_latent_dim * sizeof(float));
  std::memcpy(r_logits_loc, VkF32(vk.router_logits),
              static_cast<size_t>(k_cur) * n_experts * sizeof(float));
  const float* r_bias =
      (cached_router_biases.size() >=
       static_cast<size_t>(moe_idx + 1u) * n_experts)
          ? (cached_router_biases.data() +
             static_cast<size_t>(moe_idx) * n_experts)
          : reinterpret_cast<const float*>(param_f32_host +
                                           b.moe_router_biases.off);
  float* top_w_all = VkF32(vk.top_w);

  int32_t top10_k[NC16_VERIFY_MAX_K][16];
  float topw_k[NC16_VERIFY_MAX_K][16];
  float scores[512];
  float keys[512];
  int32_t order[512];

  // Bit-exact match to GPU @vk6_exact_expf_clamped60 / @mx_exact_expf_clamped60
  // so 1-CB GPU router and 29-CB CPU router agree 0.0 ULP on every layer!
  auto exact_expf_clamped60 = [](float x) -> float {
    constexpr float log2e = 1.4426950408889634f;
    constexpr float ln2_hi = -0.693145751953125f;
    constexpr float ln2_lo = -1.428606765330187e-6f;
    const float t = x * log2e;
    const int32_t ki = static_cast<int32_t>(t + (t < 0.0f ? -0.5f : 0.5f));
    const float kf = static_cast<float>(ki);
    const float r0 = std::fmaf(kf, ln2_hi, x);
    const float r = std::fmaf(kf, ln2_lo, r0);
    float p = std::fmaf(0.0001984126984126984f, r, 0.001388888888888889f);
    p = std::fmaf(p, r, 0.008333333333333333f);
    p = std::fmaf(p, r, 0.041666666666666664f);
    p = std::fmaf(p, r, 0.16666666666666666f);
    p = std::fmaf(p, r, 0.5f);
    p = std::fmaf(p, r, 1.0f);
    p = std::fmaf(p, r, 1.0f);
    const uint32_t eb = static_cast<uint32_t>(ki + 127) << 23;
    float pow2k = 0.0f;
    std::memcpy(&pow2k, &eb, sizeof(pow2k));
    return p * pow2k;
  };

  for (uint32_t t = 0; t < k_cur; ++t) {
    float* hl = h_lat_loc + static_cast<size_t>(t) * expert_latent_dim;
    for (uint32_t i = 0; i < expert_latent_dim; ++i) {
      hl[i] = Bf16RoundF32(hl[i]);
    }
    const float* rl = r_logits_loc + static_cast<size_t>(t) * n_experts;
    for (uint32_t e = 0; e < n_experts; ++e) {
      float x = rl[e];
      if (x > 60.0f) x = 60.0f;
      if (x < -60.0f) x = -60.0f;
      const float s = 1.0f / (1.0f + exact_expf_clamped60(-x));
      scores[e] = s;
      keys[e] = s + r_bias[e];
      order[e] = static_cast<int32_t>(e);
    }
    std::partial_sort(order, order + topk, order + n_experts,
                      [&keys](int32_t a, int32_t b_id) {
                        if (keys[a] != keys[b_id]) return keys[a] > keys[b_id];
                        return a < b_id;
                      });
    float sum_s = 0.0f;
    for (uint32_t sk = 0; sk < topk; ++sk) {
      top10_k[t][sk] = order[sk];
      sum_s += scores[order[sk]];
    }
    const float inv_sum = (sum_s > 0.0f) ? (route_scale / sum_s) : 0.0f;
    for (uint32_t sk = 0; sk < topk; ++sk) {
      const float w = scores[order[sk]] * inv_sum;
      topw_k[t][sk] = w;
      top_w_all[t * topk + sk] = w;
    }
  }
  std::memcpy(h_lat_all, h_lat_loc,
              static_cast<size_t>(k_cur) * expert_latent_dim * sizeof(float));

  // 2. Stage-2 Mid-Layer Exact Causal Prefix Truncation BEFORE cache/io_uring!
  // Prefer OmniSuffix-2026 Cumulative SpecFit + HybridSpec gate (+40.7% over
  // #878 blind cap!); fall back to legacy SuffixTrie if only suffix_trie is set.
  if (omni_suffix != nullptr && vk_has_path_probs && k_cur > 1u) {
    uint32_t marginal_cold[NC16_VERIFY_MAX_K] = {};
    uint8_t seen_exp[512] = {};
    for (uint32_t t = 0; t < k_cur; ++t) {
      uint32_t dm = 0;
      for (uint32_t sk = 0; sk < topk; ++sk) {
        const int32_t eid = top10_k[t][sk];
        if (seen_exp[eid]) continue;
        seen_exp[eid] = 1;
        const int32_t iid =
            expert_map[static_cast<size_t>(moe_idx) * n_experts +
                       static_cast<size_t>(eid)];
        if (!cache->IsResident(iid) || item_to_slot[iid] < 0) {
          dm++;
        }
      }
      marginal_cold[t] = dm;
    }
    const uint32_t k_new = omni_suffix->MidLayerTruncateSpecFit(
        moe_idx, n_moe_layers, k_cur, vk_path_probs + 1, marginal_cold,
        vk_cum_cold_f64);
    if (k_new >= 1u && k_new < k_cur) {
      k_cur = k_new;
      *io_k_cur = k_cur;
      perf.verify_k_mid_truncations++;
    }
  } else if (suffix_trie != nullptr && k_cur > 1u && match_len > 0u) {
    uint32_t avg_cold[NC16_VERIFY_MAX_K] = {};
    uint8_t seen_exp[512] = {};
    for (uint32_t t = 0; t < k_cur; ++t) {
      uint32_t dm = 0;
      for (uint32_t sk = 0; sk < topk; ++sk) {
        const int32_t eid = top10_k[t][sk];
        if (seen_exp[eid]) continue;
        seen_exp[eid] = 1;
        const int32_t iid = expert_map[static_cast<size_t>(moe_idx) * n_experts +
                                       static_cast<size_t>(eid)];
        if (!cache->IsResident(iid) || item_to_slot[iid] < 0) {
          dm++;
        }
      }
      vk_cum_cold[t] += dm;
      avg_cold[t] = vk_cum_cold[t] / (moe_idx + 1u);
    }
    if (moe_idx >= 3u) {
      const uint32_t k_new =
          suffix_trie->MidLayerTruncate(k_cur, match_len, avg_cold);
      if (k_new >= 1u && k_new < k_cur) {
        k_cur = k_new;
        *io_k_cur = k_cur;
        perf.verify_k_mid_truncations++;
      }
    }
  }

  // Cache h_lat & top10 for clean RLS observation on verify_commit!
  if (h1c_window) {
    h1c_cur_tok = k_cur;
    H1cRecordBatchRls(moe_idx, k_cur, h_lat_loc, top10_k, topk);
  }
  for (uint32_t t = 0; t < k_cur; ++t) {
    std::memcpy(
        vk_rls_h_lat_cache.data() +
            (static_cast<size_t>(moe_idx) * vk_max_k + t) * expert_latent_dim,
        h_lat_loc + static_cast<size_t>(t) * expert_latent_dim,
        expert_latent_dim * sizeof(float));
    std::memcpy(
        vk_rls_top10_cache.data() +
            (static_cast<size_t>(moe_idx) * vk_max_k + t) * topk,
        top10_k[t], topk * sizeof(int32_t));
  }
  vk_rls_layer_valid[moe_idx] = 1;

  // 3. Deduplicate unique experts across t = 0..k_cur-1
  int32_t exp_to_u[512];
  std::memset(exp_to_u, -1, sizeof(exp_to_u));
  VkUniqueExpert unique_exps[NC16_VERIFY_MAX_K * 10];
  uint32_t n_unique = 0;
  for (uint32_t t = 0; t < k_cur; ++t) {
    for (uint32_t sk = 0; sk < topk; ++sk) {
      const int32_t eid = top10_k[t][sk];
      int32_t u = exp_to_u[eid];
      if (u < 0) {
        u = static_cast<int32_t>(n_unique++);
        exp_to_u[eid] = u;
        unique_exps[u] = {};
        unique_exps[u].item_id =
            expert_map[static_cast<size_t>(moe_idx) * n_experts +
                       static_cast<size_t>(eid)];
        unique_exps[u].u_idx = static_cast<uint32_t>(u);
      }
      auto& ue = unique_exps[u];
      ue.tok_ids[ue.m_cnt] = static_cast<int32_t>(t);
      ue.slot_ids[ue.m_cnt] = static_cast<int32_t>(sk);
      ue.weights[ue.m_cnt] = topw_k[t][sk];
      ue.m_cnt++;
    }
  }

  // 3b. Reap any already-completed SpecPrefetch CQEs (0 syscalls!)
  if (enable_spec_prefetch && uring->InFlight() > 0) {
    uring_comps_scratch.clear();
    (void)uring->ReapReadyCompletions(&uring_comps_scratch);
    ProcessCqeCompletions(uring_comps_scratch);
  }

  // 4. RLS prediction + UnifiedExpertCache access + pin all unique slots
  rls->PredictLayer(
      moe_idx, h_lat_loc,
      pred_all_buf.data() + static_cast<size_t>(moe_idx) * n_experts);
  if (!h1c_window) {
    if (moe_idx == 0) {
      cache->BeginToken(global_cache_tok, pred_all_buf.data());
    } else {
      cache->UpdateLayerPreds(static_cast<int32_t>(moe_idx),
                              pred_all_buf.data());
    }
  }

  VkUniqueExpert hit_exps[NC16_VERIFY_MAX_K * 10];
  VkUniqueExpert miss_exps[NC16_VERIFY_MAX_K * 10];
  uint32_t n_hit = 0;
  uint32_t n_miss = 0;
  int32_t pinned_slots[NC16_VERIFY_MAX_K * 10];
  uint32_t n_pinned = 0;
  int32_t layer_prot_iids[NC16_VERIFY_MAX_K * 10];
  uint32_t n_layer_prot = 0;
  auto is_pinned = [&](int32_t s) -> bool {
    for (uint32_t p = 0; p < n_pinned; ++p) {
      if (pinned_slots[p] == s) return true;
    }
    return false;
  };

  for (uint32_t u = 0; u < n_unique; ++u) {
    auto& ue = unique_exps[u];
    const int32_t iid = ue.item_id;
    const uint32_t owner_tok =
        (ue.m_cnt > 0 && ue.tok_ids[0] >= 0)
            ? static_cast<uint32_t>(ue.tok_ids[0])
            : 0u;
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
    const auto cres = cache->Access(iid, &evicted_scratch, h1c_window);
    // Protect this layer's active/in-flight item from intra-layer eviction.
    MarkCacheProtected(iid, 1u);
    if (n_layer_prot < NC16_VERIFY_MAX_K * 10) {
      layer_prot_iids[n_layer_prot++] = iid;
    }
    if (h1c_window) {
      for (uint32_t mi = 0; mi < ue.m_cnt; ++mi) {
        const int32_t tt = ue.tok_ids[mi];
        if (tt >= 0) {
          H1cRecordAccessForTok(static_cast<uint32_t>(tt), iid);
        }
      }
    }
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
    if ((cres.hit || h1c_window) && item_to_slot[iid] >= 0) {
      if (pf_idx >= 0) {
        auto& pf = active_prefetches[static_cast<size_t>(pf_idx)];
        SetPrefetchMask(iid, 0u);
        if (!pf.submitted) {
          spec_staged_cancelled_zero_io++;
          active_prefetches[static_cast<size_t>(pf_idx)] =
              active_prefetches.back();
          active_prefetches.pop_back();
        } else if (pf.ready) {
          ReturnFreeSlot(pf.slab_slot);
          active_prefetches[static_cast<size_t>(pf_idx)] =
              active_prefetches.back();
          active_prefetches.pop_back();
        } else {
          pf.abandoned = true;
        }
      }
      ue.slab_slot = item_to_slot[iid];
      ue.hdr = slot_hdrs[static_cast<size_t>(ue.slab_slot)];
      pinned_slots[n_pinned++] = ue.slab_slot;
      hit_exps[n_hit++] = ue;
    } else if (pf_idx >= 0 &&
               active_prefetches[static_cast<size_t>(pf_idx)].submitted) {
      // SpecPrefetch HIT! Adopt its already-allocated slab_slot (0 copy!)
      const PrefetchEntry pf = active_prefetches[static_cast<size_t>(pf_idx)];
      active_prefetches[static_cast<size_t>(pf_idx)] = active_prefetches.back();
      active_prefetches.pop_back();
      SetPrefetchMask(iid, 0u);

      if (item_to_slot[iid] >= 0 && item_to_slot[iid] != pf.slab_slot) {
        ReturnFreeSlot(item_to_slot[iid]);
      }
      item_to_slot[iid] = pf.slab_slot;
      if (h1c_window) {
        H1cRecordNewSlotForTok(owner_tok, iid, pf.slab_slot);
      }
      pinned_slots[n_pinned++] = pf.slab_slot;
      ue.slab_slot = pf.slab_slot;

      if (pf.ready) {
        perf.spec_prefetch_hits_ready++;
        const uint8_t* dst_slot = slab_pool_host + SlotBaseOff(pf.slab_slot);
        nc16_expert_slab_hdr_t sh;
        std::memcpy(&sh, dst_slot, sizeof(sh));
        if (sh.magic != NC16_SLAB_MAGIC) {
          SetDecodeError("verify_k corrupt prefetched expert slab magic");
          return -1;
        }
        slot_hdrs[static_cast<size_t>(pf.slab_slot)] = sh;
        SyncGpuSlotEntry(iid, pf.slab_slot, &sh);
        ue.hdr = sh;
        hit_exps[n_hit++] = ue;
      } else {
        SyncGpuSlotEntry(iid, -1, nullptr);
        perf.spec_prefetch_hits_inflight++;
        ue.io_tag = pf.tag;
        ue.already_submitted = true;
        miss_exps[n_miss++] = ue;
      }
    } else {
      if (pf_idx >= 0 &&
          !active_prefetches[static_cast<size_t>(pf_idx)].submitted) {
        SetPrefetchMask(iid, 0u);
        active_prefetches[static_cast<size_t>(pf_idx)] =
            active_prefetches.back();
        active_prefetches.pop_back();
        spec_staged_cancelled_zero_io++;
      }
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
          SetDecodeError("verify_k slab slot pool exhausted without eviction");
          return -1;
        }
        item_to_slot[iid] = ss;
        if (h1c_window) {
          H1cRecordNewSlotForTok(owner_tok, iid, ss);
        }
      }
      ue.slab_slot = ss;
      ue.io_tag = next_io_tag++;
      ue.already_submitted = false;
      pinned_slots[n_pinned++] = ss;
      miss_exps[n_miss++] = ue;
    }
  }

  ClearCacheProtection(layer_prot_iids, n_layer_prot);

  // Update online TokenExpertTable + L-1 -> L CoActTable using guaranteed-accepted t=0,
  // and release any stale prefetches for layers <= moe_idx (0-I/O cancel if staged!).
  if (enable_spec_prefetch) {
    if (!h1c_window) {
      cur_step_token_id = vk_input_tokens[0];
      ObserveTokenEarlyAndCoAct(moe_idx, top10_k[0], topk);
    }
    ReleaseStalePrefetches(static_cast<int32_t>(moe_idx));
  }
  if (!horizon_tokens.empty()) {
    IssueHorizonPrefetches(moe_idx);
  }

  // Track exact MoE SSD expert-union amortization (unique vs unbatched misses).
  perf.verify_k_expert_requests += static_cast<uint64_t>(k_cur) * topk;
  perf.verify_k_unique_experts += n_unique;
  perf.verify_k_unique_cold_misses += n_miss;
  for (uint32_t i = 0; i < n_miss; ++i) {
    perf.verify_k_unbatched_cold_misses += miss_exps[i].m_cnt;
  }
  if (n_miss > 0) {
    consec_zero_miss_layers = 0;
  } else if (consec_zero_miss_layers < 1000000u) {
    consec_zero_miss_layers++;
  }
  perf.cpu_route_us += (NowUs() - t_route0);

  // 5. Submit batched O_DIRECT io_uring reads for ALL unique cold misses
  //    (LBA-sorted) PLUS L+1 cross-layer SpecPrefetch backfill!
  //    - While demand misses are pending (n_miss > 0), cap backfill at spec_hw_qd (4)
  //      so prefetches never congest current-layer demand reads.
  //    - Once demand misses finish (or on n_miss == 0), pump up to vk_refill_qd
  //      L+1 prefetches to saturate SN5000S during the ~1.5-2.5ms GPU Batch 2 +
  //      Merge + trailing non-MoE + L+1 Step A window!
  const uint32_t vk_backfill_qd = spec_hw_qd;
  const uint32_t vk_refill_qd = spec_hw_qd;
  const uint32_t vk_max_ready = std::max<uint32_t>(spec_max_ready, 24u);
  const uint32_t vk_min_res = std::max<uint32_t>(16u, k_cur * 2u);
  uint64_t demand_tags[NC16_VERIFY_MAX_K * 10];
  MissReqInfo miss_reqs[NC16_VERIFY_MAX_K * 10];
  uint32_t n_demand_tags = 0;
  uring_reqs_scratch.clear();
  if (n_miss > 0) {
    if (!slab_direct_io_safe) {
      if (fallback_bounce.NumSlots() < n_miss ||
          fallback_bounce.SlotBytes() < slab_slot_bytes) {
        if (!fallback_bounce.Allocate(std::max<uint32_t>(16u, n_miss),
                                      slab_slot_bytes)) {
          SetDecodeError("verify_k fallback bounce OOM");
          return -1;
        }
      }
    }
    uint32_t new_reads = 0;
    for (uint32_t i = 0; i < n_miss; ++i) {
      const auto& ed = expert_toc[miss_exps[i].item_id];
      miss_reqs[i] = {static_cast<int32_t>(i), miss_exps[i].slab_slot,
                      miss_exps[i].item_id, ed.file_offset, ed.slab_bytes,
                      miss_exps[i].io_tag, miss_exps[i].already_submitted};
      demand_tags[n_demand_tags++] = miss_exps[i].io_tag;
      if (ready_first_moe) {
        rf_tracker.RegisterMiss(miss_exps[i].io_tag, i,
                                miss_exps[i].slab_slot);
      }
      if (miss_exps[i].already_submitted) continue;
      nc16::SlabReadRequest req;
      req.file_offset = ed.file_offset;
      req.length = ed.slab_bytes;
      req.dst = slab_direct_io_safe
                    ? static_cast<void*>(
                          slab_pool_host + SlotBaseOff(miss_exps[i].slab_slot))
                    : fallback_bounce.SlotPtr(i);
      req.user_tag = miss_exps[i].io_tag;
      req.is_prefetch = false;
      uring_reqs_scratch.push_back(req);
      new_reads++;
    }
    if (slab_direct_io_safe && uring_reqs_scratch.size() > 1u) {
      std::sort(uring_reqs_scratch.begin(), uring_reqs_scratch.end(),
                [](const nc16::SlabReadRequest& a,
                   const nc16::SlabReadRequest& b) {
                  return a.file_offset < b.file_offset;
                });
    }
    if (slab_direct_io_safe) {
      perf.zero_copy_slab_reads += new_reads;
    } else {
      perf.bounce_slab_reads += new_reads;
    }
  }
  const uint32_t pending_dem_new =
      static_cast<uint32_t>(uring_reqs_scratch.size());
  const bool defer_spec = (n_miss > 0 && spec_defer_on_miss && !spec_backfill_qd);
  const uint32_t step5_qd = (n_miss > 0u) ? vk_backfill_qd : vk_refill_qd;
  const bool allow_cb_step5 = (n_miss == 0u);
  if (enable_spec_prefetch && slab_direct_io_safe && !BisectActive()) {
    if (spec_cand_count > 0u) {
      VkIssueRouterLookaheadPrefetches(
          k_cur, uring_reqs_scratch, pending_dem_new, /*stage_only=*/defer_spec,
          step5_qd, vk_max_ready, vk_min_res, allow_cb_step5);
    } else if (!defer_spec) {
      PumpStagedPrefetches(uring_reqs_scratch, pending_dem_new, step5_qd,
                           vk_max_ready, vk_min_res, allow_cb_step5);
    }
  }
  if (!uring_reqs_scratch.empty()) {
    const uint64_t t_sub0 = NowUs();
    uring_comps_scratch.clear();
    int rc = uring->SubmitAsync(uring_reqs_scratch, &uring_comps_scratch);
    perf.uring_wait_us += (NowUs() - t_sub0);
    if (rc != 0) {
      SetDecodeError("verify_k uring->SubmitAsync failed rc=" +
                     std::to_string(rc));
      return -1;
    }
    ProcessCqeCompletions(uring_comps_scratch);
  }

  // Zero vk.slot_out ONLY on v3 (v5/v6/v7 zskip explicitly writes all 768 outputs
  // including zero-active chunks & empty streams -> 0 CPU memset!).
  if (archive_version != NC16_VERSION_V5 &&
      !Nc16IsV6Family(archive_version)) {
    std::memset(vk_ws_host + vk.slot_out.off, 0,
                static_cast<uint64_t>(k_cur) * topk * 32ULL * 768ULL * 4ULL);
  }

  // 6. GPU Batch 1 (overlapped with NVMe!): hit experts + Mixer + Shared!
  if (nc16_hal_batch_begin(hal) != 0) {
    SetDecodeError(nc16_hal_last_error());
    return -1;
  }
  if (n_hit > 0 &&
      (archive_version == NC16_VERSION_V5 || Nc16IsV6Family(archive_version))) {
    if (VkDispatchUniqueExpertsW1W2(k_cur, hit_exps, n_hit, /*do_w1=*/true,
                                    /*do_w2=*/true, 0) != 0)
      return -1;
    if (VkDispatchReadStreamsRmsNorm(k_cur, b.attn_read_logit, b.attn_norm_w,
                                     vk.x_norm, 1) != 0)
      return -1;
    if (VkCaptureTapRows(k_cur, TapSlotForSubIdx(b.sub_idx), 1) != 0) return -1;
  } else {
    if (n_hit > 0) {
      if (VkDispatchUniqueExpertsW1W2(k_cur, hit_exps, n_hit, /*do_w1=*/true,
                                      /*do_w2=*/false, 0) != 0)
        return -1;
    }
    if (VkDispatchReadStreamsRmsNorm(k_cur, b.attn_read_logit, b.attn_norm_w,
                                     vk.x_norm, 1) != 0)
      return -1;
    if (VkCaptureTapRows(k_cur, TapSlotForSubIdx(b.sub_idx), 1) != 0) return -1;
    if (n_hit > 0) {
      if (VkDispatchUniqueExpertsW1W2(k_cur, hit_exps, n_hit, /*do_w1=*/false,
                                      /*do_w2=*/true, 0) != 0)
        return -1;
    }
  }
  if (b.ltype == NC16_BLOCK_SHORTCUT_MOE_GDP) {
    if (VkDispatchGdpMixer(k_cur, b, vk.x_norm, vk.upd) != 0) return -1;
  } else {
    if (VkDispatchDsaMixer(k_cur, b, token_pos_start, vk.x_norm, vk.upd) != 0)
      return -1;
  }
  if (VkDispatchWriteStreams(k_cur, b.attn_write_logit, b.attn_ret_logit,
                             1) != 0)
    return -1;
  if (VkRecordSharedExperts(k_cur, b) != 0) return -1;

  if (n_miss > 0) {
    uint64_t b1_sig = 0;
    if (SubmitAsync(&b1_sig, /*device_only=*/true) != 0) return -1;

    const uint64_t t_io0 = NowUs();
    SlotDispatchInfo miss_slots[NC16_VERIFY_MAX_K * 10];
    bool rf_done[NC16_VERIFY_MAX_K * 10] = {};
    int rc = 0;
    if (ready_first_moe) {
      rc = ReadyFirstWaitDemand(demand_tags, n_demand_tags, miss_reqs, n_miss,
                                miss_slots, rf_done);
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
      SetDecodeError("verify_k uring wait failed rc=" +
                     std::to_string(rc));
      return -1;
    }

    // Immediately promote staged L+1 prefetches to saturate NVMe during
    // GPU Batch 2 + Merge + trailing non-MoE + L+1 Step A!
    if (enable_spec_prefetch && slab_direct_io_safe && !BisectActive()) {
      uring_reqs_scratch.clear();
      PumpStagedPrefetches(uring_reqs_scratch, /*pending_demand_reads=*/0u,
                           vk_refill_qd, vk_max_ready, vk_min_res);
      if (!uring_reqs_scratch.empty()) {
        const uint64_t t_sub1 = NowUs();
        uring_comps_scratch.clear();
        int prc = uring->SubmitAsync(uring_reqs_scratch, &uring_comps_scratch);
        perf.uring_wait_us += (NowUs() - t_sub1);
        if (prc != 0) {
          SetDecodeError("verify_k uring->SubmitAsync (refill spec) failed rc=" +
                         std::to_string(prc));
          return -1;
        }
        ProcessCqeCompletions(uring_comps_scratch);
      }
    }

    for (uint32_t i = 0; i < n_miss; ++i) {
      if (ready_first_moe && rf_done[i]) {
        miss_exps[i].hdr = miss_slots[i].hdr;
        continue;
      }
      const auto& ed = expert_toc[miss_exps[i].item_id];
      uint8_t* dst_slot =
          slab_pool_host + SlotBaseOff(miss_exps[i].slab_slot);
      if (!slab_direct_io_safe) {
        std::memcpy(dst_slot, fallback_bounce.SlotPtr(i), ed.slab_bytes);
      }
      nc16_expert_slab_hdr_t sh;
      std::memcpy(&sh, dst_slot, sizeof(sh));
      if (sh.magic != NC16_SLAB_MAGIC) {
        SetDecodeError("verify_k corrupt expert slab magic after O_DIRECT read");
        return -1;
      }
      slot_hdrs[static_cast<size_t>(miss_exps[i].slab_slot)] = sh;
      SyncGpuSlotEntry(miss_exps[i].item_id, miss_exps[i].slab_slot, &sh);
      miss_exps[i].hdr = sh;
    }

    if (nc16_hal_batch_begin(hal) != 0) {
      SetDecodeError(nc16_hal_last_error());
      return -1;
    }
    if (VkDispatchUniqueExpertsW1W2(k_cur, miss_exps, n_miss, /*do_w1=*/true,
                                    /*do_w2=*/true, 1,
                                    /*desc_base=*/n_hit) != 0)
      return -1;
  }

  // 7. Merge routed + shared + chain tail non-MoE blocks + next Step A or lm_head
  if (VkRecordMoeMergeAndWrite(k_cur, b, abliterate) != 0) return -1;

  if (BisectActive()) {
    // NC16_VK_BISECT: skip the chain tail so the caller can sync + dump
    // after every single block; next block is always b_idx + 1.
    if (out_next_moe_idx) *out_next_moe_idx = b_idx + 1u;
    return SubmitAsync(out_sig);
  }

  uint32_t next_i = b_idx + 1u;
  while (next_i < blocks.size() &&
         (blocks[next_i].ltype == NC16_BLOCK_MLP ||
          blocks[next_i].ltype == NC16_BLOCK_LINEAR_ATTN)) {
    if (VkRecordNonMoeBlock(k_cur, blocks[next_i], abliterate) != 0)
      return -1;
    next_i++;
  }
  if (next_i < blocks.size()) {
    if (VkRecordMoeStepA(k_cur, blocks[next_i]) != 0) return -1;
  } else {
    if (VkRecordFinalReadoutAndLmHead(k_cur, mode, cs_margin,
                                      out_used_pen) != 0)
      return -1;
  }
  if (out_next_moe_idx) *out_next_moe_idx = next_i;
  return SubmitAsync(out_sig);
}

int DecodeContext::VkTryRunV6Chained1Cb(uint32_t k_init,
                                        int32_t token_pos_start,
                                        int32_t abliterate, int32_t mode,
                                        float cs_margin, bool* out_completed,
                                        bool* out_used_pen) {
  *out_completed = false;
  *out_used_pen = false;
  const uint32_t n_total_end =
      static_cast<uint32_t>(token_pos_start) + k_init;
  void* const w1_vk_k =
      v7_wide_active() ? kernels.v7_huf_pair_w1_vk_b128
                       : kernels.vk_v6_huf_pair_w1_batch;
  if (disable_chained_1cb || !UseVkV6FastPath() ||
      consec_zero_miss_layers < 28u || BisectActive() || dflash_taps_enabled ||
      !kernels.vk_v6_gpu_route_bucket || !kernels.k1_e8m0_batch ||
      !w1_vk_k ||
      !kernels.vk_v6_huf_pair_w2_zskip_batch ||
      !kernels.vk_v6_w2_combine_rmsnorm ||
      !kernels.vk_v6_vec_add_write_streams || !kernels.vk_v6_dwz48_w2_zskip ||
      !kernels.dsa_kv_append_bf16 || gpu_item_to_slot_off == 0 ||
      any_valid_v5_slot < 0 || n_moe_layers > 28u || n_experts > 512u ||
      topk > 10u || n_total_end > dsa_topk ||
      n_total_end > max_hot_kv_tokens ||
      vk.v6_w1_scales.len < 160ULL * kV6MoeW1ScalesBytes ||
      vk.v6_w2_scales.len < 160ULL * kV6MoeW2ScalesBytes) {
    return 0;
  }
  if (blocks.size() != k1_blocks.size()) return 0;

  uint32_t max_items = std::min<uint32_t>(k_init * topk, 160u);
  if (const char* ev = std::getenv("NC16_VK_1CB_MAX_ITEMS")) {
    const int v = std::atoi(ev);
    if (v >= 10 && v <= 160) {
      max_items = std::min<uint32_t>(static_cast<uint32_t>(v),
                                     std::min<uint32_t>(k_init * topk, 160u));
    }
  }
  const uint64_t max_u = vk.u_tok_ids.len / 64ULL;
  if (max_items == 0 || max_items > max_u ||
      static_cast<uint64_t>(max_items) * 80ULL > vk.v6_vk_e8_desc.len ||
      static_cast<uint64_t>(max_items) * 64ULL > vk.u_desc.len ||
      static_cast<uint64_t>(max_items) * 64ULL > vk.u_w2_desc.len) {
    return 0;
  }

  // Pre-save pre-write hot KV slots for all 8 DSA layers so BOTH partial-accept
  // rollback AND 1-CB abort restore DSA hot KV 0.0 ULP exact!
  if (dsa_hot_kv_host) {
    const uint64_t layer_floats =
        static_cast<uint64_t>(max_hot_kv_tokens) * 256ULL;
    for (uint32_t di = 0; di < n_dsa_layers; ++di) {
      const float* hot_k_l =
          dsa_hot_kv_host + (static_cast<uint64_t>(di) * 2ULL) * layer_floats;
      const float* hot_v_l =
          dsa_hot_kv_host +
          (static_cast<uint64_t>(di) * 2ULL + 1ULL) * layer_floats;
      for (uint32_t t = 0; t < k_init; ++t) {
        const uint32_t tp_u = static_cast<uint32_t>(token_pos_start) + t;
        dsa_kv_rollback.SaveBeforeWrite(
            di, t, tp_u, hot_k_l + static_cast<uint64_t>(tp_u) * 256ULL,
            hot_v_l + static_cast<uint64_t>(tp_u) * 256ULL);
      }
    }
  }

  int32_t* ab_host = VkI32(vk.vk_abort);
  ab_host[0] = 0;
  ab_host[1] = -1;
  ab_host[2] = 0;
  ab_host[3] = 0;

  if (nc16_hal_batch_begin(hal) != 0) {
    SetDecodeError(nc16_hal_last_error());
    return -1;
  }

  // GPU-side 0.15ms GDP anchor snapshot inside the SAME 1-CB (0 CPU memcpy!)
  if (vk_gdp_snap_on_gpu) {
    if (VkDispatchGdpSnapCopy(/*to_snap=*/true, /*barrier_after=*/1) != 0)
      return -1;
  }

  const bool use_xt = (k_init >= 5u && kernels.vk_v6_transpose_x);
  if (v7_wide_active() && k_init >= 2u && k_init <= 16u && !UseVkMegakernel()) {
    SetDecodeError(
        "VkTryRunV6Chained1CB: required v7 verify-K megakernel HSACO handles "
        "missing (zero silent fallback)");
    return -1;
  }
  const bool use_mega = UseVkMegakernel() && k_init >= 2u && k_init <= 16u;
  const uint32_t kt_pad = (k_init <= 8u) ? 8u : 16u;
  const bool base_direct_xt = use_mega && use_xt && (vk_max_k >= kt_pad);
  const uint64_t w2_rel_base = vk.v6_w2_scales.off - vk.v6_w1_scales.off;
  const uint64_t e8_out_total = w2_rel_base + vk.v6_w2_scales.len;
  const uint64_t h_lat_len =
      static_cast<uint64_t>(k_init) * expert_latent_dim * 4ULL;
  const uint64_t h_act_len =
      static_cast<uint64_t>(k_init) * topk * 4096ULL * 4ULL;
  const uint64_t slot_out_v6_len =
      static_cast<uint64_t>(k_init) * topk * 8ULL * 768ULL * 4ULL;
  const uint64_t lat_s = static_cast<uint64_t>(expert_latent_dim) * 4ULL;
  const uint64_t d_s = static_cast<uint64_t>(dim) * 4ULL;
  const uint64_t st_s = 3ULL * d_s;
  const uint32_t dim_gx = (dim + 255u) / 256u;

  for (uint32_t bi = 0; bi < blocks.size(); ++bi) {
    const auto& b = blocks[bi];
    const auto& k1b = k1_blocks[bi];
    if (b.ltype == NC16_BLOCK_MLP || b.ltype == NC16_BLOCK_LINEAR_ATTN) {
      if (VkRecordNonMoeBlock(k_init, b, abliterate) != 0) return -1;
      continue;
    }

    if (use_mega) {
      perf.vk_megakernel_blocks++;
      // =====================================================================
      // ALWAYS-ON MEGAKERNEL VERIFY-K 1-CB PATH (K>=2, #1091):
      //   - Wave 1: 1-dispatch fused dual HC-read+RMSNorm (+ direct x_T)
      //   - Wave 2: persistent fused moe_gate (ctrl0) || moe_down (ctrl1)
      //   - Wave 3: gpu_route_bucket || persistent fused gdp_multi / dsa_multi
      //   - Wave 4: e8m0_batch || gdp_step(_xt) OR batched dsa_kv_append+decode
      //   - Wave 5: huf_pair_w1_vk_b128 || persistent fused gdp_wo / dsa_wo (mode=2)
      //   - Wave 6: shared_norm(_xt)
      //   - Wave 7: huf_pair_w2_zskip_vk || persistent fused shared_w1 (mode=1)
      //   - Wave 8: w2_combine_rmsnorm(_xt)
      //   - Wave 9: shared_w2 DWZ-48 || persistent fused moe_up (mode=0)
      //   - Wave 10: 1-dispatch combine(shared_w2, mode=3 add routed_out + streams)
      // =====================================================================
      const bool is_tap_block =
          tap_capture_enabled && (TapSlotForSubIdx(b.sub_idx) >= 0);
      const bool direct_xt = base_direct_xt && !is_tap_block;
      const uint32_t mega_xt_arg = direct_xt ? kt_pad : 0u;
      if (VkDispatchReadStreamsRmsNormDual(
              k_init, mega_xt_arg, b.moe_read_logit, b.moe_pre_norm_w,
              b.attn_read_logit, b.attn_norm_w, vk.routed_in, vk.x_norm, 1) != 0)
        return -1;
      if (VkCaptureTapRows(k_init, TapSlotForSubIdx(b.sub_idx), 1) != 0) return -1;

      const bool need_rin_xt = use_xt && !direct_xt;
      if (need_rin_xt) {
        if (VkDispatchV6TransposeX(k_init, b.moe_gate.k_in, vk.routed_in,
                                   vk.mlp_z, 1) != 0)
          return -1;
      }
      const nc16_buf_slice_t& rin_x = need_rin_xt ? vk.mlp_z : vk.routed_in;
      if (VkDispatchV6Shk2KsplitOnly(k_init, b.moe_gate, k1b.moe_gate_ks,
                                     rin_x, vk.zskip_partial, 0, use_xt) != 0)
        return -1;
      if (VkDispatchV6Shk2KsplitOnly(k_init, b.moe_down_proj, k1b.moe_down_ks,
                                     rin_x, vk.ks_partial2, 1, use_xt) != 0)
        return -1;
      const nc16_buf_slice_t empty_add_w2{};
      if (VkDispatchV6Combine(k_init, b.moe_gate.n_out, k1b.moe_gate_ks.ks,
                              /*mode=0*/ 0, vk.zskip_partial, empty_add_w2, {},
                              {}, vk.router_logits, 0) != 0)
        return -1;
      if (VkDispatchV6Combine(k_init, b.moe_down_proj.n_out,
                              k1b.moe_down_ks.ks, /*mode=4 bf16*/ 4,
                              vk.ks_partial2, empty_add_w2, {}, {}, vk.h_lat,
                              1) != 0)
        return -1;
      if (need_rin_xt) {
        if (VkDispatchV6TransposeX(k_init, dim, vk.x_norm, vk.mlp_z, 1) != 0)
          return -1;
      }
      const nc16_buf_slice_t& xn_x = need_rin_xt ? vk.mlp_z : vk.x_norm;

      // Wave 3: GPU router || fused mixer in_proj
      if (VkDispatchV6GpuRouteBucket(k_init, max_items, b, 0) != 0) return -1;

      if (b.ltype == NC16_BLOCK_SHORTCUT_MOE_GDP) {
        const int32_t gi = b.gdp_idx;
        const auto& md = k1b.gdp_multi;
        if (VkDispatchV7Shk2Fused(k_init, md.n_tensors, md.k_in, 18624u,
                                  md.tot_rows, md.tot_grps, md.ks, /*mode=0*/ 0,
                                  md.tdesc_off, md.chk_off, md.chk_len, xn_x,
                                  vk.zskip_partial, 0u, {}, {},
                                  vk.gdp_in_all[gi], 1, use_xt) != 0)
          return -1;
        vk_gdp_packed_mask |= (1u << static_cast<uint32_t>(gi));

        // Wave 4: e8m0_batch || gdp_step(_xt)
        {
          const uint64_t sc_e8[2] = {e8_out_total, slab_pool_bytes};
          void* const bufs_e8[4] = {vk_ws_buf, dense_buf, slab_pool_buf,
                                    vk_ws_buf};
          const uint64_t offs_e8[4] = {vk.v6_vk_e8_desc.off, 0ULL, 0ULL,
                                       vk.v6_w1_scales.off};
          const uint64_t lens_e8[4] = {static_cast<uint64_t>(max_items) * 80ULL,
                                       dense_buf_bytes, slab_pool_bytes,
                                       e8_out_total};
          if (Dispatch(kernels.k1_e8m0_batch, max_items * 2u, 2, 1, sc_e8, 2,
                       bufs_e8, offs_e8, lens_e8, 4, 0) != 0)
            return -1;
        }
        if (direct_xt) {
          if (VkDispatchGdpStepXt(gi, b, k_init, kt_pad) != 0) return -1;
        } else {
          if (VkDispatchGdpStepSeq(gi, b, k_init) != 0) return -1;
          if (use_xt) {
            if (VkDispatchV6TransposeX(k_init, b.gdp_wo.k_in, vk.gdp_y,
                                       vk.mlp_z, 1) != 0)
              return -1;
          }
        }

        // Wave 5: huf_pair_w1_vk_b128 || fused gdp_wo (mode=2 -> streams)
        {
          const uint64_t sc_w1[4] = {k_init, topk, max_u, 160ULL * 64ULL};
          void* const bufs_w1[8] = {vk_ws_buf, vk_ws_buf, vk_ws_buf,
                                    vk_ws_buf, dense_buf, slab_pool_buf,
                                    vk_ws_buf, vk_ws_buf};
          const uint64_t offs_w1[8] = {vk.h_lat.off,      vk.u_tok_ids.off,
                                       vk.u_slot_ids.off, vk.u_desc.off,
                                       0ULL,              0ULL,
                                       vk.v6_w1_scales.off, vk.h_act.off};
          const uint64_t lens_w1[8] = {
              h_lat_len,
              vk.u_tok_ids.len,
              vk.u_slot_ids.len,
              static_cast<uint64_t>(max_items) * 64ULL,
              dense_buf_bytes,
              slab_pool_bytes,
              160ULL * kV6MoeW1ScalesBytes,
              h_act_len};
          if (Dispatch(w1_vk_k, 16, max_items, 1, sc_w1, 4, bufs_w1, offs_w1,
                       lens_w1, 8, 0) != 0)
            return -1;
        }
        const uint32_t wo_waves = (b.gdp_wo.n_out + 31u) / 32u;
        if (VkDispatchV7Shk2Fused(
                k_init, 1u, b.gdp_wo.k_in, b.gdp_wo.n_out, b.gdp_wo.n_out,
                wo_waves, k1b.gdp_wo_ks.ks, /*mode=2 write_streams*/ 2,
                k1b.gdp_wo_ks.tdesc_off, k1b.gdp_wo_ks.chk_off,
                k1b.gdp_wo_ks.chk_len,
                (use_xt && !direct_xt) ? vk.mlp_z : vk.gdp_y, vk.zskip_partial,
                0u, b.attn_write_logit, b.attn_ret_logit, vk.upd, 1,
                use_xt) != 0)
          return -1;
      } else {
        // DSA+MoE block: fused dsa_multi || route_bucket
        const auto& md = k1b.dsa_multi;
        if (VkDispatchV7Shk2Fused(k_init, md.n_tensors, md.k_in, 4608u,
                                  md.tot_rows, md.tot_grps, md.ks, /*mode=0*/ 0,
                                  md.tdesc_off, md.chk_off, md.chk_len, xn_x,
                                  vk.zskip_partial, 0u, {}, {}, vk.dsa_in_all,
                                  1, use_xt) != 0)
          return -1;

        // Wave 4: e8m0_batch || batched DSA kv_append + causal decode (+ direct x_T)
        {
          const uint64_t sc_e8[2] = {e8_out_total, slab_pool_bytes};
          void* const bufs_e8[4] = {vk_ws_buf, dense_buf, slab_pool_buf,
                                    vk_ws_buf};
          const uint64_t offs_e8[4] = {vk.v6_vk_e8_desc.off, 0ULL, 0ULL,
                                       vk.v6_w1_scales.off};
          const uint64_t lens_e8[4] = {static_cast<uint64_t>(max_items) * 80ULL,
                                       dense_buf_bytes, slab_pool_bytes,
                                       e8_out_total};
          if (Dispatch(kernels.k1_e8m0_batch, max_items * 2u, 2, 1, sc_e8, 2,
                       bufs_e8, offs_e8, lens_e8, 4, 0) != 0)
            return -1;
        }
        if (VkDispatchDsaBatched(b.dsa_idx, k_init, mega_xt_arg,
                                 token_pos_start, vk.dsa_o, 1) != 0)
          return -1;
        if (use_xt && !direct_xt) {
          if (VkDispatchV6TransposeX(k_init, b.dsa_wo.k_in, vk.dsa_o, vk.mlp_z,
                                     1) != 0)
            return -1;
        }

        // Wave 5: huf_pair_w1_vk_b128 || fused dsa_wo (mode=2 -> streams)
        {
          const uint64_t sc_w1[4] = {k_init, topk, max_u, 160ULL * 64ULL};
          void* const bufs_w1[8] = {vk_ws_buf, vk_ws_buf, vk_ws_buf,
                                    vk_ws_buf, dense_buf, slab_pool_buf,
                                    vk_ws_buf, vk_ws_buf};
          const uint64_t offs_w1[8] = {vk.h_lat.off,      vk.u_tok_ids.off,
                                       vk.u_slot_ids.off, vk.u_desc.off,
                                       0ULL,              0ULL,
                                       vk.v6_w1_scales.off, vk.h_act.off};
          const uint64_t lens_w1[8] = {
              h_lat_len,
              vk.u_tok_ids.len,
              vk.u_slot_ids.len,
              static_cast<uint64_t>(max_items) * 64ULL,
              dense_buf_bytes,
              slab_pool_bytes,
              160ULL * kV6MoeW1ScalesBytes,
              h_act_len};
          if (Dispatch(w1_vk_k, 16, max_items, 1, sc_w1, 4, bufs_w1, offs_w1,
                       lens_w1, 8, 0) != 0)
            return -1;
        }
        const uint32_t wo_waves = (b.dsa_wo.n_out + 31u) / 32u;
        if (VkDispatchV7Shk2Fused(
                k_init, 1u, b.dsa_wo.k_in, b.dsa_wo.n_out, b.dsa_wo.n_out,
                wo_waves, k1b.dsa_wo_ks.ks, /*mode=2 write_streams*/ 2,
                k1b.dsa_wo_ks.tdesc_off, k1b.dsa_wo_ks.chk_off,
                k1b.dsa_wo_ks.chk_len,
                (use_xt && !direct_xt) ? vk.mlp_z : vk.dsa_o, vk.zskip_partial,
                0u, b.attn_write_logit, b.attn_ret_logit, vk.upd, 1,
                use_xt) != 0)
          return -1;
      }

      // Wave 6: shared_norm (+ direct x_T)
      if (direct_xt) {
        if (VkDispatchReadStreamsRmsNormXt(k_init, kt_pad, b.ffn_read_logit,
                                           b.ffn_norm_w, vk.shared_in, 1) != 0)
          return -1;
      } else {
        if (VkDispatchReadStreamsRmsNorm(k_init, b.ffn_read_logit, b.ffn_norm_w,
                                         vk.shared_in, 1) != 0)
          return -1;
        if (use_xt) {
          if (VkDispatchV6TransposeX(k_init, b.shared_w1.k_in, vk.shared_in,
                                     vk.mlp_z, 1) != 0)
            return -1;
        }
      }

      // Wave 7: huf_pair_w2_zskip_batch || fused shared_w1 (mode=1 clamped_relu2)
      cur_moe_is_v6 = true;
      cur_moe_combine_slots = topk * 8u;
      {
        const uint64_t sc_w2[4] = {k_init, topk, max_u, 160ULL};
        void* const bufs_w2[9] = {vk_ws_buf, vk_ws_buf, vk_ws_buf,
                                  vk_ws_buf, vk_ws_buf, dense_buf,
                                  vk_ws_buf, slab_pool_buf, vk_ws_buf};
        const uint64_t offs_w2[9] = {vk.h_act.off,      vk.u_tok_ids.off,
                                     vk.u_slot_ids.off, vk.u_weights.off,
                                     vk.u_w2_desc.off,  0ULL,
                                     vk.v6_w2_scales.off, 0ULL,
                                     vk.slot_out.off};
        const uint64_t lens_w2[9] = {
            h_act_len,
            vk.u_tok_ids.len,
            vk.u_slot_ids.len,
            vk.u_weights.len,
            static_cast<uint64_t>(max_items) * 64ULL,
            dense_buf_bytes,
            160ULL * kV6MoeW2ScalesBytes,
            slab_pool_bytes,
            slot_out_v6_len};
        if (Dispatch(kernels.vk_v6_huf_pair_w2_zskip_batch, 8, max_items, 1,
                     sc_w2, 4, bufs_w2, offs_w2, lens_w2, 9, 0) != 0)
          return -1;
      }
      // Wave 7: huf_pair_w2_zskip_batch || shared_w1 ksplit -> barrier ->
      //         combine(shared_w1, barrier=0) || Wave 8 w2_combine_rmsnorm_xt (barrier=1)
      const uint32_t sw1_waves = (b.shared_w1.n_out + 31u) / 32u;
      if (VkDispatchV7Shk2Fused(
              k_init, 1u, b.shared_w1.k_in, b.shared_w1.n_out,
              b.shared_w1.n_out, sw1_waves, k1b.shared_w1_ks.ks,
              /*mode=1 clamped_relu2*/ 1, k1b.shared_w1_ks.tdesc_off,
              k1b.shared_w1_ks.chk_off, k1b.shared_w1_ks.chk_len,
              (use_xt && !direct_xt) ? vk.mlp_z : vk.shared_in,
              vk.zskip_partial, 0u, {}, {}, vk.shared_a, 0, use_xt) != 0)
        return -1;

      // Wave 8: w2_combine_rmsnorm (+ direct x_T)
      if (direct_xt) {
        const uint64_t c_sc[3] = {k_init,
                                  static_cast<uint64_t>(cur_moe_combine_slots),
                                  F32ToU64(rms_eps)};
        void* const c_bufs[3] = {vk_ws_buf, dense_buf, vk_ws_buf};
        const uint64_t c_offs[3] = {vk.slot_out.off, b.moe_latent_norm_w.off,
                                    vk.routed_norm.off};
        const uint64_t c_lens[3] = {slot_out_v6_len, b.moe_latent_norm_w.len,
                                    static_cast<uint64_t>(kt_pad) * lat_s};
        if (Dispatch(kernels.vk_w2_combine_rmsnorm_xt, 1, kt_pad, 1, c_sc, 3,
                     c_bufs, c_offs, c_lens, 3, 1) != 0)
          return -1;
      } else {
        const uint64_t c_sc[2] = {static_cast<uint64_t>(cur_moe_combine_slots),
                                  F32ToU64(rms_eps)};
        void* const c_bufs[3] = {vk_ws_buf, dense_buf, vk_ws_buf};
        const uint64_t c_offs[3] = {vk.slot_out.off, b.moe_latent_norm_w.off,
                                    vk.routed_norm.off};
        const uint64_t c_lens[3] = {slot_out_v6_len, b.moe_latent_norm_w.len,
                                    k_init * lat_s};
        if (Dispatch(kernels.vk_v6_w2_combine_rmsnorm, 1, k_init, 1, c_sc, 2,
                     c_bufs, c_offs, c_lens, 3, 1) != 0)
          return -1;
        if (use_xt) {
          if (VkDispatchV6TransposeX(k_init, b.moe_up_proj.k_in, vk.routed_norm,
                                     vk.mlp_z, 1) != 0)
            return -1;
        }
      }

      // Wave 9: shared_w2 DWZ-48 (zskip_partial) || fused moe_up (mode=0 -> routed_out)
      if (VkDispatchV6Dwz48Only(k_init, b.shared_w2, vk.shared_a,
                                vk.zskip_partial, 0) != 0)
        return -1;
      const uint32_t up_waves = (b.moe_up_proj.n_out + 31u) / 32u;
      if (VkDispatchV7Shk2Fused(
              k_init, 1u, b.moe_up_proj.k_in, b.moe_up_proj.n_out,
              b.moe_up_proj.n_out, up_waves, k1b.moe_up_ks.ks, /*mode=0*/ 0,
              k1b.moe_up_ks.tdesc_off, k1b.moe_up_ks.chk_off,
              k1b.moe_up_ks.chk_len,
              (use_xt && !direct_xt) ? vk.mlp_z : vk.routed_norm,
              vk.ks_partial2, 0u, {}, {}, vk.routed_out, 1, use_xt) != 0)
        return -1;

      // Wave 10: 1-dispatch fused combine(shared_w2) + add(routed_out) + write_streams!
      if (VkDispatchV6Combine(k_init, 3072u, 80u, /*mode=3*/ 3,
                              vk.zskip_partial, vk.routed_out,
                              b.ffn_write_logit, b.ffn_ret_logit, vk.upd,
                              1) != 0)
        return -1;
      if (VkDispatchMaybeAbliterate(k_init, b, abliterate) != 0) return -1;
      continue;
    }

    // Wave 1: moe_pre_norm || attn_norm
    if (VkDispatchReadStreamsRmsNorm(k_init, b.moe_read_logit, b.moe_pre_norm_w,
                                     vk.routed_in, 0) != 0)
      return -1;
    if (VkDispatchReadStreamsRmsNorm(k_init, b.attn_read_logit, b.attn_norm_w,
                                     vk.x_norm, 1) != 0)
      return -1;
    if (VkCaptureTapRows(k_init, TapSlotForSubIdx(b.sub_idx), 1) != 0) return -1;

    // Wave 2+3: transpose routed_in once (for K>=5) -> moe_gate || moe_down -> combine
    if (use_xt) {
      if (VkDispatchV6TransposeX(k_init, b.moe_gate.k_in, vk.routed_in,
                                 vk.mlp_z, 1) != 0)
        return -1;
    }
    if (VkDispatchV6Shk2KsplitOnly(k_init, b.moe_gate, k1b.moe_gate_ks,
                                   use_xt ? vk.mlp_z : vk.routed_in,
                                   vk.zskip_partial, 0, use_xt) != 0)
      return -1;
    if (VkDispatchV6Shk2KsplitOnly(k_init, b.moe_down_proj, k1b.moe_down_ks,
                                   use_xt ? vk.mlp_z : vk.routed_in,
                                   vk.ks_partial2, 1, use_xt) != 0)
      return -1;
    if (VkDispatchV6Combine(k_init, b.moe_gate.n_out, k1b.moe_gate_ks.ks, 0,
                            vk.zskip_partial, vk.upd, {}, {}, vk.router_logits,
                            0) != 0)
      return -1;
    if (VkDispatchV6Combine(k_init, b.moe_down_proj.n_out, k1b.moe_down_ks.ks,
                            4, vk.ks_partial2, vk.upd, {}, {}, vk.h_lat,
                            use_xt ? 0 : 1) != 0)
      return -1;
    if (use_xt) {
      // Overlap x_norm transpose with Wave 3 combine!
      if (VkDispatchV6TransposeX(k_init, dim, vk.x_norm, vk.mlp_z, 1) != 0)
        return -1;
    }

    // Wave 4: GPU Top-K router + bucketer (barrier=0) || Mixer in_proj (gdp_multi / dsa_multi)!
    if (VkDispatchV6GpuRouteBucket(k_init, max_items, b, 0) != 0) return -1;

    if (b.ltype == NC16_BLOCK_SHORTCUT_MOE_GDP) {
      const int32_t gi = b.gdp_idx;
      if (VkDispatchV6Shk2Multi(k_init, k1b.gdp_multi, 18624u,
                                use_xt ? vk.mlp_z : vk.x_norm,
                                vk.gdp_in_all[gi], vk.zskip_partial, 1,
                                use_xt) != 0)
        return -1;
      vk_gdp_packed_mask |= (1u << static_cast<uint32_t>(gi));
      // Wave 5: e8m0_batch (barrier=0) || 1-dispatch VGPR-resident gdp_step_vk (barrier=1)!
      {
        const uint64_t sc_e8[2] = {e8_out_total, slab_pool_bytes};
        void* const bufs_e8[4] = {vk_ws_buf, dense_buf, slab_pool_buf,
                                  vk_ws_buf};
        const uint64_t offs_e8[4] = {vk.v6_vk_e8_desc.off, 0ULL, 0ULL,
                                     vk.v6_w1_scales.off};
        const uint64_t lens_e8[4] = {static_cast<uint64_t>(max_items) * 80ULL,
                                     dense_buf_bytes, slab_pool_bytes,
                                     e8_out_total};
        if (Dispatch(kernels.k1_e8m0_batch, max_items * 2u, 2, 1, sc_e8, 2,
                     bufs_e8, offs_e8, lens_e8, 4, 0) != 0)
          return -1;
      }
      if (VkDispatchGdpStepSeq(gi, b, k_init) != 0) return -1;
      if (use_xt) {
        if (VkDispatchV6TransposeX(k_init, b.gdp_wo.k_in, vk.gdp_y, vk.mlp_z,
                                   1) != 0)
          return -1;
      }
      // Wave 6: huf_pair_w1_batch || gdp_wo_ks
      {
        const uint64_t sc_w1[4] = {k_init, topk, max_u, 160ULL * 64ULL};
        void* const bufs_w1[8] = {vk_ws_buf, vk_ws_buf, vk_ws_buf,
                                  vk_ws_buf, dense_buf, slab_pool_buf,
                                  vk_ws_buf, vk_ws_buf};
        const uint64_t offs_w1[8] = {vk.h_lat.off,      vk.u_tok_ids.off,
                                     vk.u_slot_ids.off, vk.u_desc.off,
                                     0ULL,              0ULL,
                                     vk.v6_w1_scales.off, vk.h_act.off};
        const uint64_t lens_w1[8] = {h_lat_len,
                                     vk.u_tok_ids.len,
                                     vk.u_slot_ids.len,
                                     static_cast<uint64_t>(max_items) * 64ULL,
                                     dense_buf_bytes,
                                     slab_pool_bytes,
                                     160ULL * kV6MoeW1ScalesBytes,
                                     h_act_len};
        if (Dispatch(w1_vk_k, 16, max_items, 1, sc_w1,
                     4, bufs_w1, offs_w1, lens_w1, 8, 0) != 0)
          return -1;
      }
      if (VkDispatchV6Shk2KsplitOnly(k_init, b.gdp_wo, k1b.gdp_wo_ks,
                                     use_xt ? vk.mlp_z : vk.gdp_y,
                                     vk.zskip_partial, 1, use_xt) != 0)
        return -1;
      // Wave 7: combine(gdp_wo, mode=2 -> streams)
      if (VkDispatchV6Combine(k_init, b.gdp_wo.n_out, k1b.gdp_wo_ks.ks, 2,
                              vk.zskip_partial, vk.upd, b.attn_write_logit,
                              b.attn_ret_logit, vk.upd, 1) != 0)
        return -1;
    } else {
      // DSA+MoE block: dsa_multi overlaps route_bucket in Wave 4!
      if (VkDispatchV6Shk2Multi(k_init, k1b.dsa_multi, 4608u,
                                use_xt ? vk.mlp_z : vk.x_norm, vk.dsa_in_all,
                                vk.zskip_partial, 1, use_xt) != 0)
        return -1;
      // Wave 5: e8m0_batch (barrier=0) || DSA append/decode
      {
        const uint64_t sc_e8[2] = {e8_out_total, slab_pool_bytes};
        void* const bufs_e8[4] = {vk_ws_buf, dense_buf, slab_pool_buf,
                                  vk_ws_buf};
        const uint64_t offs_e8[4] = {vk.v6_vk_e8_desc.off, 0ULL, 0ULL,
                                     vk.v6_w1_scales.off};
        const uint64_t lens_e8[4] = {static_cast<uint64_t>(max_items) * 80ULL,
                                     dense_buf_bytes, slab_pool_bytes,
                                     e8_out_total};
        if (Dispatch(kernels.k1_e8m0_batch, max_items * 2u, 2, 1, sc_e8, 2,
                     bufs_e8, offs_e8, lens_e8, 4, 0) != 0)
          return -1;
      }
      const int32_t dsa_idx = b.dsa_idx;
      const uint64_t hk_off = DsaHotKOff(dsa_idx);
      const uint64_t hv_off = DsaHotVOff(dsa_idx);
      const uint64_t layer_bytes = DsaLayerBytes();
      for (uint32_t t = 0; t < k_init; ++t) {
        const int32_t tp = token_pos_start + static_cast<int32_t>(t);
        const uint32_t n_tot = static_cast<uint32_t>(tp + 1);
        const uint64_t db =
            vk.dsa_in_all.off + static_cast<uint64_t>(t) * 4608ULL * 4ULL;
        const uint64_t app_sc[2] = {static_cast<uint64_t>(tp),
                                    static_cast<uint64_t>(max_hot_kv_tokens)};
        void* const app_bufs[4] = {vk_ws_buf, vk_ws_buf, dsa_hot_kv_buf,
                                   dsa_hot_kv_buf};
        const uint64_t app_offs[4] = {db + 4096ULL * 4ULL, db + 4352ULL * 4ULL,
                                      hk_off, hv_off};
        const uint64_t app_lens[4] = {256ULL * 4ULL, 256ULL * 4ULL, layer_bytes,
                                      layer_bytes};
        if (Dispatch(kernels.dsa_kv_append_bf16, 1, 1, 1, app_sc, 2, app_bufs,
                     app_offs, app_lens, 4, 1) != 0)
          return -1;
        const uint64_t n_ctx_bytes =
            static_cast<uint64_t>(n_tot) * 256ULL * 4ULL;
        const uint64_t dec_sc[1] = {static_cast<uint64_t>(n_tot)};
        void* const dec_bufs[4] = {vk_ws_buf, dsa_hot_kv_buf, dsa_hot_kv_buf,
                                   vk_ws_buf};
        const uint64_t dec_offs[4] = {db, hk_off, hv_off,
                                      vk.dsa_o.off + t * 4096ULL * 4ULL};
        const uint64_t dec_lens[4] = {4096ULL * 4ULL, n_ctx_bytes, n_ctx_bytes,
                                      4096ULL * 4ULL};
        if (Dispatch(kernels.dsa_decode, 16, 1, 1, dec_sc, 1, dec_bufs,
                     dec_offs, dec_lens, 4, 1) != 0)
          return -1;
        vk_pending_dsa_kv.push_back({dsa_idx, tp, tp, t});
      }
      if (use_xt) {
        if (VkDispatchV6TransposeX(k_init, b.dsa_wo.k_in, vk.dsa_o, vk.mlp_z,
                                   1) != 0)
          return -1;
      }
      // Wave 7 (DSA): huf_pair_w1_batch || dsa_wo_ks
      {
        const uint64_t sc_w1[4] = {k_init, topk, max_u, 160ULL * 64ULL};
        void* const bufs_w1[8] = {vk_ws_buf, vk_ws_buf, vk_ws_buf,
                                  vk_ws_buf, dense_buf, slab_pool_buf,
                                  vk_ws_buf, vk_ws_buf};
        const uint64_t offs_w1[8] = {vk.h_lat.off,      vk.u_tok_ids.off,
                                     vk.u_slot_ids.off, vk.u_desc.off,
                                     0ULL,              0ULL,
                                     vk.v6_w1_scales.off, vk.h_act.off};
        const uint64_t lens_w1[8] = {h_lat_len,
                                     vk.u_tok_ids.len,
                                     vk.u_slot_ids.len,
                                     static_cast<uint64_t>(max_items) * 64ULL,
                                     dense_buf_bytes,
                                     slab_pool_bytes,
                                     160ULL * kV6MoeW1ScalesBytes,
                                     h_act_len};
        if (Dispatch(w1_vk_k, 16, max_items, 1, sc_w1,
                     4, bufs_w1, offs_w1, lens_w1, 8, 0) != 0)
          return -1;
      }
      if (VkDispatchV6Shk2KsplitOnly(k_init, b.dsa_wo, k1b.dsa_wo_ks,
                                     use_xt ? vk.mlp_z : vk.dsa_o,
                                     vk.zskip_partial, 1, use_xt) != 0)
        return -1;
      if (VkDispatchV6Combine(k_init, b.dsa_wo.n_out, k1b.dsa_wo_ks.ks, 2,
                              vk.zskip_partial, vk.upd, b.attn_write_logit,
                              b.attn_ret_logit, vk.upd, 1) != 0)
        return -1;
    }

    // Wave 8b: shared_norm (+ transpose for K>=5)
    if (VkDispatchReadStreamsRmsNorm(k_init, b.ffn_read_logit, b.ffn_norm_w,
                                     vk.shared_in, 1) != 0)
      return -1;
    if (use_xt) {
      if (VkDispatchV6TransposeX(k_init, b.shared_w1.k_in, vk.shared_in,
                                 vk.mlp_z, 1) != 0)
        return -1;
    }

    // Wave 9: huf_pair_w2_zskip_batch || shared_w1_ks
    cur_moe_is_v6 = true;
    cur_moe_combine_slots = topk * 8u;
    {
      const uint64_t sc_w2[4] = {k_init, topk, max_u, 160ULL};
      void* const bufs_w2[9] = {vk_ws_buf, vk_ws_buf, vk_ws_buf,
                                vk_ws_buf, vk_ws_buf, dense_buf,
                                vk_ws_buf, slab_pool_buf, vk_ws_buf};
      const uint64_t offs_w2[9] = {vk.h_act.off,      vk.u_tok_ids.off,
                                   vk.u_slot_ids.off, vk.u_weights.off,
                                   vk.u_w2_desc.off,  0ULL,
                                   vk.v6_w2_scales.off, 0ULL,
                                   vk.slot_out.off};
      const uint64_t lens_w2[9] = {h_act_len,
                                   vk.u_tok_ids.len,
                                   vk.u_slot_ids.len,
                                   vk.u_weights.len,
                                   static_cast<uint64_t>(max_items) * 64ULL,
                                   dense_buf_bytes,
                                   160ULL * kV6MoeW2ScalesBytes,
                                   slab_pool_bytes,
                                   slot_out_v6_len};
      if (Dispatch(kernels.vk_v6_huf_pair_w2_zskip_batch, 8, max_items, 1,
                   sc_w2, 4, bufs_w2, offs_w2, lens_w2, 9, 0) != 0)
        return -1;
    }
    if (VkDispatchV6Shk2KsplitOnly(k_init, b.shared_w1, k1b.shared_w1_ks,
                                   use_xt ? vk.mlp_z : vk.shared_in,
                                   vk.zskip_partial, 1, use_xt) != 0)
      return -1;

    // Wave 10: w2_combine_rmsnorm || combine(shared_w1, mode=1 clamped_relu2)
    {
      const uint64_t c_sc[2] = {static_cast<uint64_t>(cur_moe_combine_slots),
                                F32ToU64(rms_eps)};
      void* const c_bufs[3] = {vk_ws_buf, dense_buf, vk_ws_buf};
      const uint64_t c_offs[3] = {vk.slot_out.off, b.moe_latent_norm_w.off,
                                  vk.routed_norm.off};
      const uint64_t c_lens[3] = {slot_out_v6_len, b.moe_latent_norm_w.len,
                                  k_init * lat_s};
      if (Dispatch(kernels.vk_v6_w2_combine_rmsnorm, 1, k_init, 1, c_sc, 2,
                   c_bufs, c_offs, c_lens, 3, 0) != 0)
        return -1;
    }
    if (VkDispatchV6Combine(k_init, b.shared_w1.n_out, k1b.shared_w1_ks.ks, 1,
                            vk.zskip_partial, vk.upd, {}, {}, vk.shared_a,
                            1) != 0)
      return -1;
    if (use_xt) {
      if (VkDispatchV6TransposeX(k_init, b.moe_up_proj.k_in, vk.routed_norm,
                                 vk.mlp_z, 1) != 0)
        return -1;
    }

    // Wave 11: shared_w2 DWZ-48 (zskip_partial) || moe_up_ks (ks_partial2)
    if (VkDispatchV6Dwz48Only(k_init, b.shared_w2, vk.shared_a,
                              vk.zskip_partial, 0) != 0)
      return -1;
    if (VkDispatchV6Shk2KsplitOnly(k_init, b.moe_up_proj, k1b.moe_up_ks,
                                   use_xt ? vk.mlp_z : vk.routed_norm,
                                   vk.ks_partial2, 1, use_xt) != 0)
      return -1;

    // Wave 12: combine(shared_w2 -> shared_out) || combine(moe_up -> routed_out)
    if (VkDispatchV6Combine(k_init, 3072u, 80u, 0, vk.zskip_partial, vk.upd,
                            {}, {}, vk.shared_out, 0) != 0)
      return -1;
    if (VkDispatchV6Combine(k_init, b.moe_up_proj.n_out, k1b.moe_up_ks.ks, 0,
                            vk.ks_partial2, vk.upd, {}, {}, vk.routed_out,
                            1) != 0)
      return -1;

    // Wave 13: fused vec_add(routed_out, shared_out) + write_streams + abliterate
    {
      const uint64_t v_sc[1] = {dim};
      void* const f_bufs[5] = {vk_ws_buf, vk_ws_buf, vk_ws_buf, param_f32_buf,
                               param_f32_buf};
      const uint64_t f_offs[5] = {vk.routed_out.off, vk.shared_out.off,
                                  vk.streams.off, b.ffn_write_logit.off,
                                  b.ffn_ret_logit.off};
      const uint64_t f_lens[5] = {k_init * d_s, k_init * d_s, k_init * st_s,
                                  b.ffn_write_logit.len, b.ffn_ret_logit.len};
      if (Dispatch(kernels.vk_v6_vec_add_write_streams, dim_gx, k_init, 1,
                   v_sc, 1, f_bufs, f_offs, f_lens, 5, 1) != 0)
        return -1;
    }
    if (VkDispatchMaybeAbliterate(k_init, b, abliterate) != 0) return -1;
  }

  // Final readout + Weighted Penumbra lm_head in the SAME 1-CB!
  if (VkRecordFinalReadoutAndLmHead(k_init, mode, cs_margin, out_used_pen) != 0)
    return -1;

  uint64_t sig_1cb = 0;
  if (SubmitAsync(&sig_1cb) != 0) return -1;
  if (WaitSignal(sig_1cb) != 0) return -1;
  if (vk_gdp_snap_on_gpu) vk_gdp_snap_recorded = true;

  if (ab_host[0] != 0) {
    // Surprise miss or n_unique > max_items: cleanly roll back GDP & DSA and
    // let caller fall back to the 29-CB pipelined path!
    if (vk_gdp_snap_on_gpu) {
      if (nc16_hal_batch_begin(hal) != 0) {
        SetDecodeError(nc16_hal_last_error());
        return -1;
      }
      if (VkDispatchGdpSnapCopy(/*to_snap=*/false, 1) != 0) return -1;
      uint64_t sig_rst = 0;
      if (SubmitAsync(&sig_rst) != 0) return -1;
      if (WaitSignal(sig_rst) != 0) return -1;
    } else if (gdp_spec_ring && gdp_spec_ring->AnchorValid() &&
               gdp_spec_ring->StateBytes() == gdp_state_bytes) {
      if (gdp_spec_ring->CommitOrRollback(gdp_state_host, gdp_state_bytes, 0u,
                                          k_init) != 0)
        return -1;
      if (gdp_spec_ring->BeginSpecStep(gdp_state_host, gdp_state_bytes) != 0)
        return -1;
    } else if (gdp_state_host && gdp_state_bytes > 0 &&
               gdp_state_backup.size() == gdp_state_bytes) {
      std::memcpy(gdp_state_host, gdp_state_backup.data(), gdp_state_bytes);
    }
    if (dsa_hot_kv_host && dsa_kv_rollback.SavedCount() > 0) {
      (void)dsa_kv_rollback.CommitOrRollback(0u, dsa_hot_kv_host,
                                             max_hot_kv_tokens);
    }
    dsa_kv_rollback.BeginStep();
    vk_pending_dsa_kv.clear();
    vk_gdp_packed_mask = 0;
    consec_zero_miss_layers = 0;
    *out_completed = false;
    *out_used_pen = false;
    return 0;
  }

  // 1-CB succeeded with 0 misses! Populate RLS caches + touch cache LRU hits.
  const int32_t* rlog = VkI32(vk.vk_route_log);
  const float* hlog = VkF32(vk.vk_h_lat_log);
  const int32_t* ucnt = VkI32(vk.vk_u_cnt);
  uint64_t sum_u = 0;
  if (!h1c_window) {
    cache->BeginToken(global_cache_tok, pred_all_buf.data());
  }
  for (uint32_t m = 0; m < n_moe_layers; ++m) {
    sum_u += static_cast<uint64_t>(ucnt[m] > 0 ? ucnt[m] : 0);
    for (uint32_t t = 0; t < k_init; ++t) {
      const float* hl_src = hlog + (static_cast<size_t>(m) * k_init + t) * 768u;
      const int32_t* t10_src = rlog + (static_cast<size_t>(m) * k_init + t) * 16u;
      std::memcpy(vk_rls_h_lat_cache.data() +
                      (static_cast<size_t>(m) * vk_max_k + t) *
                          expert_latent_dim,
                  hl_src, expert_latent_dim * sizeof(float));
      std::memcpy(
          vk_rls_top10_cache.data() + (static_cast<size_t>(m) * vk_max_k + t) * topk,
          t10_src, topk * sizeof(int32_t));
      if (h1c_window) {
        if (t < h1c_rls_log.size()) {
          H1cRlsEntry e{};
          e.moe_idx = m;
          std::memcpy(e.h_lat, hl_src, sizeof(e.h_lat));
          std::memcpy(e.top10, t10_src,
                      sizeof(int32_t) * std::min<uint32_t>(topk, 16u));
          h1c_rls_log[t].push_back(e);
        }
      } else {
        for (uint32_t sk = 0; sk < topk; ++sk) {
          const int32_t eid = t10_src[sk];
          if (eid >= 0 && static_cast<uint32_t>(eid) < n_experts) {
            const int32_t iid =
                expert_map[static_cast<size_t>(m) * n_experts +
                           static_cast<size_t>(eid)];
            evicted_scratch.clear();
            (void)cache->Access(iid, &evicted_scratch);
            ReleaseEvictedItems(evicted_scratch);
          }
        }
      }
    }
    vk_rls_layer_valid[m] = 1;
  }
  perf.verify_k_expert_requests +=
      static_cast<uint64_t>(n_moe_layers) * k_init * topk;
  perf.verify_k_unique_experts += sum_u;
  if (consec_zero_miss_layers < 1000000u) {
    consec_zero_miss_layers += n_moe_layers;
  }
  *out_completed = true;
  return 0;
}

int DecodeContext::VkReplayGdpRollback(uint32_t n_accepted_inputs) {
  if (!gdp_state_host || gdp_state_backup.size() != gdp_state_bytes) {
    SetDecodeError("missing gdp_state_host/backup for verify_k rollback");
    return -1;
  }
  std::memcpy(gdp_state_host, gdp_state_backup.data(), gdp_state_bytes);
  return VkDispatchGpuReplaySteps(n_accepted_inputs);
}

int DecodeContext::VkDispatchGpuReplaySteps(uint32_t n_accepted_inputs) {
  if (n_accepted_inputs == 0) return 0;

  if (nc16_hal_batch_begin(hal) != 0) {
    SetDecodeError(nc16_hal_last_error());
    return -1;
  }
  for (const auto& b : blocks) {
    if (b.ltype == NC16_BLOCK_LINEAR_ATTN ||
        b.ltype == NC16_BLOCK_SHORTCUT_MOE_GDP) {
      if (VkDispatchGdpStepSeq(b.gdp_idx, b, n_accepted_inputs) != 0)
        return -1;
    }
  }
  uint64_t sig = 0;
  if (SubmitAsync(&sig) != 0) return -1;
  return WaitSignal(sig);
}

}  // namespace nc16_decode_internal
#pragma GCC visibility pop

using namespace nc16_decode_internal;

extern "C" {

int nc16_decode_run_block(void* ctx, int32_t block_idx, int32_t token_pos,
                          int32_t abliterate) {
  if (!ctx) return -1;
  auto* c = static_cast<DecodeContext*>(ctx);
  c->WaitAsyncRlsReplay();
  if (block_idx < 0 || static_cast<uint32_t>(block_idx) >= c->blocks.size()) {
    SetDecodeError("block_idx out of range");
    return -1;
  }
  const auto& b = c->blocks[block_idx];
  if (b.ltype == NC16_BLOCK_MLP || b.ltype == NC16_BLOCK_LINEAR_ATTN) {
    if (nc16_hal_batch_begin(c->hal) != 0) {
      SetDecodeError(nc16_hal_last_error());
      return -1;
    }
    if (c->RecordNonMoeBlock(static_cast<uint32_t>(block_idx), b, abliterate) !=
        0)
      return -1;
    uint64_t sig = 0;
    if (c->SubmitAsync(&sig) != 0) return -1;
    return c->WaitSignal(sig);
  }

  // Shortcut-MoE block: run Step A, wait, then RunMoeBodyAndChainTail(chain_tail=false)
  c->global_cache_tok++;
  if (nc16_hal_batch_begin(c->hal) != 0) {
    SetDecodeError(nc16_hal_last_error());
    return -1;
  }
  if (c->RecordMoeStepA(static_cast<uint32_t>(block_idx), b) != 0) return -1;
  uint64_t sig_a = 0;
  if (c->SubmitAsync(&sig_a) != 0) return -1;
  if (c->WaitSignal(sig_a) != 0) return -1;

  uint64_t sig_b = 0;
  bool used_cs = false;
  bool used_pen = false;
  if (c->RunMoeBodyAndChainTail(static_cast<uint32_t>(block_idx), token_pos,
                                abliterate, /*chain_tail=*/false,
                                NC16_DECODE_NO_LOGITS, 0.0f, nullptr, &used_cs,
                                &used_pen, &sig_b) != 0) {
    return -1;
  }
  int rc = c->WaitSignal(sig_b);
  c->FlushPendingDsaKv();
  return rc;
}

int nc16_decode_step_token(void* ctx, int32_t token_id, int32_t token_pos,
                           int32_t abliterate, int32_t mode, float cs_margin,
                           int32_t* out_token_id,
                           int32_t* out_used_full_logits,
                           int32_t* out_surv_cnt, int32_t* out_surv_ids,
                           float* out_surv_logits, int32_t max_surv_out) {
  if (!ctx) return -1;
  auto* c = static_cast<DecodeContext*>(ctx);
  const uint64_t t_start = NowUs();
  c->global_cache_tok++;
  c->cur_step_token_id = token_id;
  c->prev_moe_layer_idx = -1;
  c->prev_moe_topk = 0;
  c->gantt_cur = nullptr;
  if (c->gantt_trace && mode != NC16_DECODE_NO_LOGITS) {
    c->gantt_tokens.emplace_back();
    c->gantt_cur = &c->gantt_tokens.back();
    c->gantt_cur->seq = static_cast<uint32_t>(c->gantt_tokens.size() - 1u);
    c->gantt_cur->token_id = token_id;
    c->gantt_cur->token_pos = token_pos;
    c->gantt_cur->mode = mode;
    c->gantt_cur->t0_us = t_start;
  }
  if (out_used_full_logits) *out_used_full_logits = 0;
  if (out_surv_cnt) *out_surv_cnt = 0;

  // 0-FLOP tap capture: reset per-token meta + host router mirror.
  if (c->tap_capture_enabled && c->k1_aux_host && c->gpu_tap_meta_off != 0) {
    c->tap_valid_mask = 0;
    int32_t* meta =
        reinterpret_cast<int32_t*>(c->k1_aux_host + c->gpu_tap_meta_off);
    meta[0] = token_id;   // input token id
    meta[1] = token_pos;  // position
    meta[2] = 0;          // valid mask (host-tracked in tap_valid_mask, returned
                          // by nc16_decode_read_taps as meta[2]; bit s = slot s)
    meta[3] = static_cast<int32_t>(c->topk);
    meta[4] = 0;
    meta[5] = 0;
    meta[6] = 0;
    meta[7] = 0;
    std::memset(c->tap_router_host, 0, sizeof(c->tap_router_host));
    std::memset(c->tap_h_lat_host, 0, sizeof(c->tap_h_lat_host));
  }

  // 1. Cached / O_DIRECT embedding lookup -> broadcast BF16->FP32 to 3 streams
  {
    const uint64_t t0 = NowUs();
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
    const uint64_t t_e1 = NowUs();
    c->perf.embed_us += (t_e1 - t0);
    if (c->gantt_cur) c->gantt_cur->embed_us = static_cast<uint32_t>(t_e1 - t0);
  }

  // 2. Zero-Sync 1-CB Chained GPU-Only Fast Path (ZERO GPU spin-waits!)
  //    When cache has been 100% warm (consec_zero_miss_layers >= 28), record ALL
  //    72 sublayers + lm_head into ONE CB using exact GPU Top-10 routing + resident
  //    descriptor table (drops gpu_waits 29 -> 1!). On any rare surprise miss at
  //    layer M, GPU snapshots streams[9216], gates all GDP state updates for >= M,
  //    and host seamlessly resumes normal per-layer loop from layer M!
  bool used_cs = false;
  bool used_pen = false;
  uint64_t pending_sig = 0;
  uint32_t cur_idx = 0;
  bool cur_ms_prelaunched = false;
  bool completed_in_1cb = false;

  // Hide cold MoE 0..2 slabs behind the ~4 ms pre-MoE-0 dense window (4x MLP + 4x GDP)!
  // Uses zero-GPU TokenExpertTable (72-84% precision) first, plus optional RLS boundary!
  if (c->enable_spec_prefetch && c->slab_direct_io_safe &&
      c->consec_zero_miss_layers < 28u && cur_idx < c->blocks.size()) {
    c->uring_reqs_scratch.clear();
    if (c->spec_enable_prologue_prefetch) {
      c->IssuePrologueTokenPrefetches(token_id, c->uring_reqs_scratch);
    }
    if (c->spec_enable_boundary_prefetch) {
      c->IssueSpecPrefetches(0u, 3u, c->uring_reqs_scratch, 2u, 0.25);
    }
    if (!c->uring_reqs_scratch.empty()) {
      const uint64_t t_sub0 = NowUs();
      c->uring_comps_scratch.clear();
      int rc = c->uring->SubmitAsync(c->uring_reqs_scratch,
                                     &c->uring_comps_scratch);
      const uint64_t t_sub1 = NowUs();
      c->perf.uring_wait_us += (t_sub1 - t_sub0);
      if (c->gantt_cur) {
        c->gantt_cur->prolog_pf_sub =
            static_cast<uint32_t>(c->uring_reqs_scratch.size());
        c->gantt_cur->prolog_pf_us = static_cast<uint32_t>(t_sub1 - t_sub0);
      }
      if (rc != 0) {
        SetDecodeError("uring->SubmitAsync (pre-MoE-0) failed rc=" +
                       std::to_string(rc));
        return -1;
      }
    }
  }

  const uint32_t n_total_kv = static_cast<uint32_t>(token_pos + 1);
  // H1c: the chained 1-CB path runs its own GPU-side router + async cache
  // replay, so it is disabled inside verify windows; stepped tokens then all
  // flow through the normal pipelined path where the tentative (polluted)
  // access semantics are enforced at a single choke point.
  const bool can_chained_1cb =
      !c->disable_chained_1cb && !c->h1c_window && !c->ProfActive() && c->UseK1FastPath() &&
      c->consec_zero_miss_layers >= 28u && c->kernels.k1_gpu_route_top10 &&
      c->kernels.k1_gdp_step_fast_gated && c->kernels.dsa_kv_append_bf16 &&
      c->gpu_item_to_slot_off != 0 && c->any_valid_v5_slot >= 0 &&
      c->n_moe_layers <= 28u && c->n_experts <= 512u && c->topk <= 10u &&
      n_total_kv <= c->dsa_topk && n_total_kv <= c->max_hot_kv_tokens;

  if (can_chained_1cb) {
    int32_t* ab_host =
        reinterpret_cast<int32_t*>(c->k1_aux_host + c->gpu_abort_off);
    ab_host[0] = 0;
    ab_host[1] = -1;
    ab_host[2] = c->any_valid_v5_slot;
    ab_host[3] = 0;
    ab_host[4] = token_pos;
    ab_host[5] = static_cast<int32_t>(n_total_kv);

    const bool use_reusable =
        (c->kernels.dsa_kv_append_bf16_dyn != nullptr &&
         c->kernels.k1_dsa_decode_coop_dyn != nullptr);
    const bool reuse_hit =
        use_reusable && c->cached_1cb != nullptr &&
        c->cached_1cb_mode == mode && c->cached_1cb_ablit == abliterate &&
        c->cached_1cb_csm == cs_margin;

    uint32_t moe_block_indices[28];
    DecodeContext::PendingDsa1Cb dsa_log[16];
    uint32_t n_dsa_log = 0;

    if (reuse_hit) {
      used_cs = c->cached_1cb_used_cs;
      used_pen = c->cached_1cb_used_pen;
      std::memcpy(moe_block_indices, c->cached_1cb_moe_blocks,
                  sizeof(moe_block_indices));
      n_dsa_log = c->cached_1cb_n_dsa_log;
      std::memcpy(dsa_log, c->cached_1cb_dsa_log,
                  n_dsa_log * sizeof(DecodeContext::PendingDsa1Cb));
      // Replay executes the tap_copy dispatches recorded into the cached CB, so
      // restore the slot mask saved at record time (token start cleared it).
      c->tap_valid_mask = c->cached_1cb_tap_mask;
      uint64_t sig_1cb = 0;
      if (nc16_hal_reusable_submit_async(c->hal, c->cached_1cb, &sig_1cb) != 0) {
        SetDecodeError(std::string("reusable_submit_async failed: ") +
                       nc16_hal_last_error());
        return -1;
      }
      c->perf.gpu_submits++;
      if (c->WaitSignal(sig_1cb) != 0) return -1;
    } else {
      if (use_reusable) {
        if (c->cached_1cb) {
          nc16_hal_reusable_release(c->hal, c->cached_1cb);
          c->cached_1cb = nullptr;
        }
        if (nc16_hal_batch_begin_reusable(c->hal) != 0) {
          SetDecodeError(nc16_hal_last_error());
          return -1;
        }
      } else {
        if (nc16_hal_batch_begin(c->hal) != 0) {
          SetDecodeError(nc16_hal_last_error());
          return -1;
        }
      }
      bool seen_moe = false;
      for (uint32_t m = 0; m < 28u; ++m) moe_block_indices[m] = 0u;

      for (uint32_t bi = 0; bi < c->blocks.size(); ++bi) {
        const auto& b = c->blocks[bi];
        if (b.ltype == NC16_BLOCK_MLP || b.ltype == NC16_BLOCK_LINEAR_ATTN) {
          if (c->RecordNonMoeBlock(bi, b, abliterate, /*gated_abort=*/seen_moe) !=
              0)
            return -1;
          continue;
        }
        seen_moe = true;
        const uint32_t mi = static_cast<uint32_t>(b.moe_idx);
        if (mi < 28u) moe_block_indices[mi] = bi;
        const auto& k1b = c->k1_blocks[bi];

        // Wave-Fused Zero-Bubble Shortcut-MoE Schedule (100% conflict-free & abort-safe!):
        // Wave 1: fused moe_pre_norm || attn_norm (2 WGs, 1 AQL packet)
        if (c->DispatchReadStreamsRmsNormDual(
                b.moe_read_logit, b.moe_pre_norm_w, c->ws.routed_in,
                b.attn_read_logit, b.attn_norm_w, c->ws.x_norm, 1) != 0)
          return -1;
        if (c->MaybeCaptureTap(DecodeContext::TapSlotForSubIdx(b.sub_idx), 1) != 0)
          return -1;

        if (b.ltype == NC16_BLOCK_SHORTCUT_MOE_GDP) {
          // Wave 2-3: Step A (moe_gate || moe_down -> fused or comb) -> Wave 4: GPU Top-10 router!
          // Keeping e8m0_batch (3.11 ms) 100% hidden inside gdp_in_proj!
          if (c->UseV7FusedKsplit(b.moe_gate) &&
              c->UseV7FusedKsplit(b.moe_down_proj)) {
            const uint32_t g_w = (b.moe_gate.n_out + 31u) / 32u;
            const uint32_t d_w = (b.moe_down_proj.n_out + 31u) / 32u;
            if (c->DispatchK1V7Fused(
                    1u, b.moe_gate.k_in, b.moe_gate.n_out, b.moe_gate.n_out,
                    g_w, k1b.moe_gate_ks.ks, 0, k1b.moe_gate_ks.tdesc_off,
                    k1b.moe_gate_ks.chk_off, k1b.moe_gate_ks.chk_len,
                    c->ws.routed_in, c->ws.k1_ks_partial, /*ctrl_slot=0*/ 0u,
                    {}, {}, c->ws.router_logits, 0) != 0)
              return -1;
            if (c->DispatchK1V7Fused(
                    1u, b.moe_down_proj.k_in, b.moe_down_proj.n_out,
                    b.moe_down_proj.n_out, d_w, k1b.moe_down_ks.ks, 4,
                    k1b.moe_down_ks.tdesc_off, k1b.moe_down_ks.chk_off,
                    k1b.moe_down_ks.chk_len, c->ws.routed_in,
                    c->ws.k1_ks_partial2, /*ctrl_slot=1*/ 1u, {}, {},
                    c->ws.h_lat, 1) != 0)
              return -1;
          } else {
            if (c->DispatchK1KsplitOnly(b.moe_gate, k1b.moe_gate_ks,
                                        c->ws.routed_in, c->ws.k1_ks_partial,
                                        0) != 0)
              return -1;
            if (c->DispatchK1KsplitOnly(b.moe_down_proj, k1b.moe_down_ks,
                                        c->ws.routed_in, c->ws.k1_ks_partial2,
                                        1) != 0)
              return -1;
            if (c->DispatchK1Combine(b.moe_gate.n_out, k1b.moe_gate_ks.ks, 0,
                                     c->ws.k1_ks_partial, c->ws.upd, {}, {},
                                     c->ws.router_logits, 0) != 0)
              return -1;
            if (c->DispatchK1Combine(b.moe_down_proj.n_out, k1b.moe_down_ks.ks,
                                     4, c->ws.k1_ks_partial2, c->ws.upd, {}, {},
                                     c->ws.h_lat, 1) != 0)
              return -1;
          }
          // Wave 4: GPU Top-10 router + desc copy (runs BEFORE GDP state & streams mutation!)
          if (c->DispatchK1GpuRouteTop10(b, 1) != 0) return -1;
          // Wave 5: e8m0_batch (20 WG) || gdp_in_proj (v7 fused -> 100% hidden!)
          if (c->DispatchK1E8m0BatchPrebuilt(c->topk, 0) != 0) return -1;
          if (c->k1_shk2_ready && k1b.gdp_shk2.valid &&
              c->kernels.sfc_bf16_shk2_gemv) {
            if (c->DispatchK1Shk2(k1b.gdp_shk2, c->ws.x_norm,
                                  c->ws.k1_gdp_multi_y, 0, 1) != 0)
              return -1;
          } else {
            if (c->DispatchK1Multi(k1b.gdp_multi, c->ws.x_norm,
                                   c->ws.k1_gdp_multi_y, 1) != 0)
              return -1;
          }
          // Wave 6: w1_batch (160 WG, reads h_lat+e8m0 -> h_act) ||
          //         gdp_step_fast_gated (24 WG, reads gdp_multi_y -> gdp_y)!
          // 100% disjoint buffers & abort-safe: hides all 20L gdp_step!
          const uint64_t mb = c->ws.k1_gdp_multi_y.off;
          if (c->DispatchK1MoeW1BatchPrebuilt(c->topk, 0) != 0) return -1;
          if (c->DispatchGdpStepBuffers(b, mb + 0ULL, mb + 6144ULL,
                                        mb + 24576ULL, mb + 61440ULL,
                                        mb + 73728ULL, mb + 74240ULL, 1,
                                        /*gated_abort=*/true) != 0)
            return -1;
          // Wave 7: w2_zskip_batch (80 WG -> slot_out) ||
          //         gdp_wo (mode=2 -> streams)! Completely disjoint buffers!
          if (c->DispatchK1MoeW2BatchPrebuilt(c->topk, 0) != 0) return -1;
          if (c->UseV7FusedKsplit(b.gdp_wo)) {
            const uint32_t w_w = (b.gdp_wo.n_out + 31u) / 32u;
            if (c->DispatchK1V7Fused(
                    1u, b.gdp_wo.k_in, b.gdp_wo.n_out, b.gdp_wo.n_out, w_w,
                    k1b.gdp_wo_ks.ks, /*mode=2*/ 2, k1b.gdp_wo_ks.tdesc_off,
                    k1b.gdp_wo_ks.chk_off, k1b.gdp_wo_ks.chk_len, c->ws.gdp_y,
                    c->ws.k1_ks_partial, /*ctrl_slot=0*/ 0u, b.attn_write_logit,
                    b.attn_ret_logit, c->ws.upd, 1) != 0)
              return -1;
          } else {
            if (c->DispatchK1KsplitOnly(b.gdp_wo, k1b.gdp_wo_ks, c->ws.gdp_y,
                                        c->ws.k1_ks_partial, 1) != 0)
              return -1;
            if (c->DispatchK1Combine(b.gdp_wo.n_out, k1b.gdp_wo_ks.ks, 2,
                                     c->ws.k1_ks_partial, c->ws.upd,
                                     b.attn_write_logit, b.attn_ret_logit,
                                     c->ws.upd, 1) != 0)
              return -1;
          }
        } else {
          // DSA+MoE block: Wave 2-3 Step A -> Wave 4 router -> Wave 5 e8m0 || dsa_multi
          if (c->UseV7FusedKsplit(b.moe_gate) &&
              c->UseV7FusedKsplit(b.moe_down_proj)) {
            const uint32_t g_w = (b.moe_gate.n_out + 31u) / 32u;
            const uint32_t d_w = (b.moe_down_proj.n_out + 31u) / 32u;
            if (c->DispatchK1V7Fused(
                    1u, b.moe_gate.k_in, b.moe_gate.n_out, b.moe_gate.n_out,
                    g_w, k1b.moe_gate_ks.ks, 0, k1b.moe_gate_ks.tdesc_off,
                    k1b.moe_gate_ks.chk_off, k1b.moe_gate_ks.chk_len,
                    c->ws.routed_in, c->ws.k1_ks_partial, /*ctrl_slot=0*/ 0u,
                    {}, {}, c->ws.router_logits, 0) != 0)
              return -1;
            if (c->DispatchK1V7Fused(
                    1u, b.moe_down_proj.k_in, b.moe_down_proj.n_out,
                    b.moe_down_proj.n_out, d_w, k1b.moe_down_ks.ks, 4,
                    k1b.moe_down_ks.tdesc_off, k1b.moe_down_ks.chk_off,
                    k1b.moe_down_ks.chk_len, c->ws.routed_in,
                    c->ws.k1_ks_partial2, /*ctrl_slot=1*/ 1u, {}, {},
                    c->ws.h_lat, 1) != 0)
              return -1;
          } else {
            if (c->DispatchK1KsplitOnly(b.moe_gate, k1b.moe_gate_ks,
                                        c->ws.routed_in, c->ws.k1_ks_partial,
                                        0) != 0)
              return -1;
            if (c->DispatchK1KsplitOnly(b.moe_down_proj, k1b.moe_down_ks,
                                        c->ws.routed_in, c->ws.k1_ks_partial2,
                                        1) != 0)
              return -1;
            if (c->DispatchK1Combine(b.moe_gate.n_out, k1b.moe_gate_ks.ks, 0,
                                     c->ws.k1_ks_partial, c->ws.upd, {}, {},
                                     c->ws.router_logits, 0) != 0)
              return -1;
            if (c->DispatchK1Combine(b.moe_down_proj.n_out, k1b.moe_down_ks.ks,
                                     4, c->ws.k1_ks_partial2, c->ws.upd, {}, {},
                                     c->ws.h_lat, 1) != 0)
              return -1;
          }
          if (c->DispatchK1GpuRouteTop10(b, 1) != 0) return -1;
          if (c->DispatchK1E8m0BatchPrebuilt(c->topk, 0) != 0) return -1;
          if (c->DispatchK1Multi(k1b.dsa_multi, c->ws.x_norm,
                                 c->ws.k1_dsa_multi_y, 1) != 0)
            return -1;
          const uint64_t q_off = c->ws.k1_dsa_multi_y.off + 0ULL;
          const uint64_t k_off = c->ws.k1_dsa_multi_y.off + 4096ULL * 4ULL;
          const uint64_t v_off = c->ws.k1_dsa_multi_y.off + 4352ULL * 4ULL;
          const int32_t dsa_idx = b.dsa_idx;
          const uint64_t hk_off = c->DsaHotKOff(dsa_idx);
          const uint64_t hv_off = c->DsaHotVOff(dsa_idx);
          const uint64_t layer_bytes = c->DsaLayerBytes();
          // Wave 6a: dsa_kv_append (1 WG -> hot_kv), then
          // Wave 6b: w1_batch (160 WG -> h_act) || dsa_decode (16 WG -> dsa_o)!
          if (use_reusable) {
            const uint64_t app_sc[1] = {
                static_cast<uint64_t>(c->max_hot_kv_tokens)};
            void* const app_bufs[5] = {c->ws_buf, c->ws_buf, c->dsa_hot_kv_buf,
                                       c->dsa_hot_kv_buf, c->k1_aux_buf};
            const uint64_t app_offs[5] = {k_off, v_off, hk_off, hv_off,
                                          c->gpu_abort_off};
            const uint64_t app_lens[5] = {c->ws.dsa_k.len, c->ws.dsa_v.len,
                                          layer_bytes, layer_bytes, 32ULL};
            if (c->Dispatch(c->kernels.dsa_kv_append_bf16_dyn, 1, 1, 1, app_sc,
                            1, app_bufs, app_offs, app_lens, 5, 1) != 0)
              return -1;
            if (c->DispatchK1MoeW1BatchPrebuilt(c->topk, 0) != 0) return -1;
            if (c->DispatchDsaDecodeCoreDyn(q_off, c->dsa_hot_kv_buf, hk_off,
                                            hv_off, layer_bytes, 1) != 0)
              return -1;
          } else {
            const uint64_t app_sc[2] = {
                static_cast<uint64_t>(token_pos),
                static_cast<uint64_t>(c->max_hot_kv_tokens)};
            void* const app_bufs[4] = {c->ws_buf, c->ws_buf, c->dsa_hot_kv_buf,
                                       c->dsa_hot_kv_buf};
            const uint64_t app_offs[4] = {k_off, v_off, hk_off, hv_off};
            const uint64_t app_lens[4] = {c->ws.dsa_k.len, c->ws.dsa_v.len,
                                          layer_bytes, layer_bytes};
            if (c->Dispatch(c->kernels.dsa_kv_append_bf16, 1, 1, 1, app_sc, 2,
                            app_bufs, app_offs, app_lens, 4, 1) != 0)
              return -1;
            if (c->DispatchK1MoeW1BatchPrebuilt(c->topk, 0) != 0) return -1;
            if (c->DispatchDsaDecodeCore(n_total_kv, q_off, c->dsa_hot_kv_buf,
                                         hk_off, hv_off, 1) != 0)
              return -1;
          }
          if (n_dsa_log < 16u) {
            dsa_log[n_dsa_log++] = {dsa_idx, static_cast<int32_t>(mi)};
          }
          // Wave 7 (DSA): w2_zskip_batch (80 WG -> slot_out) ||
          //               dsa_wo (mode=2 -> streams)!
          if (c->DispatchK1MoeW2BatchPrebuilt(c->topk, 0) != 0) return -1;
          if (c->UseV7FusedKsplit(b.dsa_wo)) {
            const uint32_t w_w = (b.dsa_wo.n_out + 31u) / 32u;
            if (c->DispatchK1V7Fused(
                    1u, b.dsa_wo.k_in, b.dsa_wo.n_out, b.dsa_wo.n_out, w_w,
                    k1b.dsa_wo_ks.ks, /*mode=2*/ 2, k1b.dsa_wo_ks.tdesc_off,
                    k1b.dsa_wo_ks.chk_off, k1b.dsa_wo_ks.chk_len, c->ws.dsa_o,
                    c->ws.k1_ks_partial, /*ctrl_slot=0*/ 0u, b.attn_write_logit,
                    b.attn_ret_logit, c->ws.upd, 1) != 0)
              return -1;
          } else {
            if (c->DispatchK1KsplitOnly(b.dsa_wo, k1b.dsa_wo_ks, c->ws.dsa_o,
                                        c->ws.k1_ks_partial, 1) != 0)
              return -1;
            if (c->DispatchK1Combine(b.dsa_wo.n_out, k1b.dsa_wo_ks.ks, 2,
                                     c->ws.k1_ks_partial, c->ws.upd,
                                     b.attn_write_logit, b.attn_ret_logit,
                                     c->ws.upd, 1) != 0)
              return -1;
          }
        }

        // Wave 8: shared_norm (1 WG -> shared_in) [|| w2_combine_rmsnorm unless deferred to Wave 9!]
        static const bool wave10_moe_up = []() {
          const char* e = std::getenv("NC16_V7_WAVE10_MOE_UP");
          return !(e && e[0] == '0' && e[1] == '\0');
        }();
        const bool has_fast_w2_next =
            (c->k1_zskip_ready && k1b.w2_zskip.valid &&
             c->kernels.k1_bf16_w2_zskip) ||
            (b.shared_w2.codec == NC16_CODEC_BF16_DWZ48 &&
             c->kernels.nc16_dwz48_w2_zskip);
        const bool defer_w2_comb_to_w9 =
            wave10_moe_up && has_fast_w2_next &&
            c->UseV7FusedKsplit(b.shared_w1) &&
            !(c->k1_shk2_ready && k1b.w1_shk2.valid &&
              c->kernels.sfc_bf16_shk2_gemv);
        auto dispatch_w2_comb_rmsnorm = [&](int bar) -> int {
          const uint64_t cr_sc[2] = {static_cast<uint64_t>(c->cur_moe_combine_slots),
                                     F32ToU64(c->rms_eps)};
          void* const cr_bufs[3] = {c->ws_buf, c->dense_buf, c->ws_buf};
          const uint64_t cr_offs[3] = {c->ws.slot_out.off,
                                       b.moe_latent_norm_w.off,
                                       c->ws.routed_norm.off};
          const uint64_t cr_lens[3] = {
              static_cast<uint64_t>(c->cur_moe_combine_slots) * 768ULL * 4ULL,
              b.moe_latent_norm_w.len, c->ws.routed_norm.len};
          return c->Dispatch(c->kernels.k1_w2_combine_rmsnorm, 1, 1, 1, cr_sc, 2,
                             cr_bufs, cr_offs, cr_lens, 3, bar);
        };
        if (c->DispatchReadStreamsRmsNorm(b.ffn_read_logit, b.ffn_norm_w,
                                          c->ws.shared_in,
                                          defer_w2_comb_to_w9 ? 1 : 0) != 0)
          return -1;
        if (!defer_w2_comb_to_w9) {
          if (dispatch_w2_comb_rmsnorm(1) != 0) return -1;
        }

        // Wave 9: shared_w1 (mode=1 -> shared_a, partial/ctrl0) ||
        //         [w2_combine_rmsnorm (1 WG -> routed_norm) when moe_up deferred to Wave 10!]
        const bool can_overlap_moe_up =
            k1b.moe_up_ks.valid &&
            c->ws.k1_ks_partial2.len >=
                static_cast<uint64_t>(k1b.moe_up_ks.ks) * b.moe_up_proj.n_out *
                    4ULL;
        bool moe_up_done = false;
        if (c->k1_shk2_ready && k1b.w1_shk2.valid &&
            c->kernels.sfc_bf16_shk2_gemv) {
          if (c->DispatchK1Shk2(k1b.w1_shk2, c->ws.shared_in, c->ws.shared_a,
                                /*add_flag=3*/ 3, 1) != 0)
            return -1;
        } else if (c->UseV7FusedKsplit(b.shared_w1)) {
          const uint32_t s_w = (b.shared_w1.n_out + 31u) / 32u;
          const bool ov_up = can_overlap_moe_up &&
                             c->UseV7FusedKsplit(b.moe_up_proj) &&
                             !(wave10_moe_up && has_fast_w2_next);
          if (defer_w2_comb_to_w9) {
            if (dispatch_w2_comb_rmsnorm(0) != 0) return -1;
          }
          if (c->DispatchK1V7Fused(
                  1u, b.shared_w1.k_in, b.shared_w1.n_out, b.shared_w1.n_out,
                  s_w, k1b.shared_w1_ks.ks, /*mode=1 clamped_relu2*/ 1,
                  k1b.shared_w1_ks.tdesc_off, k1b.shared_w1_ks.chk_off,
                  k1b.shared_w1_ks.chk_len, c->ws.shared_in,
                  c->ws.k1_ks_partial, /*ctrl_slot=0*/ 0u, {}, {},
                  c->ws.shared_a, ov_up ? 0 : 1) != 0)
            return -1;
          if (ov_up) {
            const uint32_t u_w = (b.moe_up_proj.n_out + 31u) / 32u;
            if (c->DispatchK1V7Fused(
                    1u, b.moe_up_proj.k_in, b.moe_up_proj.n_out,
                    b.moe_up_proj.n_out, u_w, k1b.moe_up_ks.ks, /*mode=0*/ 0,
                    k1b.moe_up_ks.tdesc_off, k1b.moe_up_ks.chk_off,
                    k1b.moe_up_ks.chk_len, c->ws.routed_norm,
                    c->ws.k1_ks_partial2, /*ctrl_slot=1*/ 1u, {}, {},
                    c->ws.routed_out, 1) != 0)
              return -1;
            moe_up_done = true;
          }
        } else {
          if (c->DispatchK1KsplitOnly(b.shared_w1, k1b.shared_w1_ks,
                                      c->ws.shared_in, c->ws.k1_ks_partial,
                                      can_overlap_moe_up ? 0 : 1) != 0)
            return -1;
          if (can_overlap_moe_up) {
            if (c->DispatchK1KsplitOnly(b.moe_up_proj, k1b.moe_up_ks,
                                        c->ws.routed_norm, c->ws.k1_ks_partial2,
                                        1) != 0)
              return -1;
            if (c->DispatchK1Combine(b.shared_w1.n_out, k1b.shared_w1_ks.ks,
                                     /*mode=1 clamped_relu2*/ 1,
                                     c->ws.k1_ks_partial, c->ws.upd, {}, {},
                                     c->ws.shared_a, 0) != 0)
              return -1;
            if (c->DispatchK1Combine(b.moe_up_proj.n_out, k1b.moe_up_ks.ks, 0,
                                     c->ws.k1_ks_partial2, c->ws.upd, {}, {},
                                     c->ws.routed_out, 1) != 0)
              return -1;
            moe_up_done = true;
          } else {
            if (c->DispatchK1Combine(b.shared_w1.n_out, k1b.shared_w1_ks.ks,
                                     /*mode=1 clamped_relu2*/ 1,
                                     c->ws.k1_ks_partial, c->ws.upd, {}, {},
                                     c->ws.shared_a, 1) != 0)
              return -1;
          }
        }

        // Wave 10: shared_w2_zskip (-> partial) [|| moe_up if not already done]
        // -> Wave 11: ONE combine(shared_w2, mode=3: add routed_out + write_streams)!
        const bool has_fast_w2 =
            (c->k1_zskip_ready && k1b.w2_zskip.valid &&
             c->kernels.k1_bf16_w2_zskip) ||
            (b.shared_w2.codec == NC16_CODEC_BF16_DWZ48 &&
             c->kernels.nc16_dwz48_w2_zskip);
        if (has_fast_w2 && (moe_up_done || can_overlap_moe_up)) {
          if (b.shared_w2.codec == NC16_CODEC_BF16_DWZ48) {
            if (c->DispatchDwz48Only(b.shared_w2, c->ws.shared_a,
                                     moe_up_done ? 1 : 0) != 0)
              return -1;
          } else {
            if (c->DispatchK1W2ZskipOnly(k1b.w2_zskip, c->ws.shared_a,
                                         moe_up_done ? 1 : 0) != 0)
              return -1;
          }
          if (!moe_up_done) {
            if (c->UseV7FusedKsplit(b.moe_up_proj)) {
              const uint32_t u_w = (b.moe_up_proj.n_out + 31u) / 32u;
              if (c->DispatchK1V7Fused(
                      1u, b.moe_up_proj.k_in, b.moe_up_proj.n_out,
                      b.moe_up_proj.n_out, u_w, k1b.moe_up_ks.ks, /*mode=0*/ 0,
                      k1b.moe_up_ks.tdesc_off, k1b.moe_up_ks.chk_off,
                      k1b.moe_up_ks.chk_len, c->ws.routed_norm,
                      c->ws.k1_ks_partial2, /*ctrl_slot=1*/ 1u, {}, {},
                      c->ws.routed_out, 1) != 0)
                return -1;
            } else {
              if (c->DispatchK1KsplitOnly(b.moe_up_proj, k1b.moe_up_ks,
                                          c->ws.routed_norm,
                                          c->ws.k1_ks_partial2, 1) != 0)
                return -1;
              if (c->DispatchK1Combine(b.moe_up_proj.n_out, k1b.moe_up_ks.ks, 0,
                                       c->ws.k1_ks_partial2, c->ws.upd, {}, {},
                                       c->ws.routed_out, 1) != 0)
                return -1;
            }
          }
          if (c->DispatchK1Combine(
                  3072u,
                  (b.shared_w2.codec == NC16_CODEC_BF16_DWZ48)
                      ? c->Dwz48Partials()
                      : 128u,
                  /*mode=3 add+hc_write*/ 3, c->ws.k1_ks_partial,
                  c->ws.routed_out, b.ffn_write_logit, b.ffn_ret_logit,
                  c->ws.upd, 1) != 0)
            return -1;
          if (c->DispatchMaybeAbliterate(b, abliterate) != 0) return -1;
        } else {
          if (c->k1_zskip_ready && k1b.w2_zskip.valid &&
              c->kernels.k1_bf16_w2_zskip) {
            if (c->DispatchK1W2ZskipAndCombine(k1b.w2_zskip, c->ws.shared_a, 0,
                                               {}, {}, c->ws.shared_out,
                                               1) != 0)
              return -1;
          } else if (k1b.shared_w2_ks.valid && b.shared_w2.s1_len > 0) {
            if (c->DispatchK1KsplitOnly(b.shared_w2, k1b.shared_w2_ks,
                                        c->ws.shared_a, c->ws.k1_ks_partial,
                                        1) != 0)
              return -1;
            if (c->DispatchK1Combine(b.shared_w2.n_out, k1b.shared_w2_ks.ks, 0,
                                     c->ws.k1_ks_partial, c->ws.upd, {}, {},
                                     c->ws.shared_out, 1) != 0)
              return -1;
          } else {
            if (c->DispatchDenseLinear(b.shared_w2, c->ws.shared_a,
                                       c->ws.shared_out, 0, 1) != 0)
              return -1;
          }
          if (!moe_up_done) {
            if (c->DispatchDenseLinear(b.moe_up_proj, c->ws.routed_norm,
                                       c->ws.routed_out, 0, 1) != 0)
              return -1;
          }
          const uint32_t gx = (c->dim + 255u) / 256u;
          const uint64_t f_sc[1] = {c->dim};
          void* const f_bufs[5] = {c->ws_buf, c->ws_buf, c->ws_buf,
                                   c->param_f32_buf, c->param_f32_buf};
          const uint64_t f_offs[5] = {c->ws.routed_out.off,
                                      c->ws.shared_out.off, c->ws.streams.off,
                                      b.ffn_write_logit.off,
                                      b.ffn_ret_logit.off};
          const uint64_t f_lens[5] = {c->ws.routed_out.len,
                                      c->ws.shared_out.len, c->ws.streams.len,
                                      b.ffn_write_logit.len,
                                      b.ffn_ret_logit.len};
          if (c->Dispatch(c->kernels.vec_add_write_streams, gx, 1, 1, f_sc, 1,
                          f_bufs, f_offs, f_lens, 5, 1) != 0)
            return -1;
          if (c->DispatchMaybeAbliterate(b, abliterate) != 0) return -1;
        }
      }

      if (c->RecordFinalReadoutAndLmHead(mode, cs_margin, &used_cs, &used_pen) !=
          0)
        return -1;
      uint64_t sig_1cb = 0;
      if (use_reusable) {
        c->cached_1cb = nc16_hal_batch_finalize_reusable(c->hal);
        if (!c->cached_1cb) {
          SetDecodeError(std::string("finalize_reusable failed: ") +
                         nc16_hal_last_error());
          return -1;
        }
        c->cached_1cb_mode = mode;
        c->cached_1cb_ablit = abliterate;
        c->cached_1cb_csm = cs_margin;
        c->cached_1cb_used_cs = used_cs;
        c->cached_1cb_used_pen = used_pen;
        std::memcpy(c->cached_1cb_moe_blocks, moe_block_indices,
                    sizeof(moe_block_indices));
        c->cached_1cb_n_dsa_log = n_dsa_log;
        std::memcpy(c->cached_1cb_dsa_log, dsa_log,
                    n_dsa_log * sizeof(DecodeContext::PendingDsa1Cb));
        c->cached_1cb_tap_mask = c->tap_valid_mask;
        if (nc16_hal_reusable_submit_async(c->hal, c->cached_1cb, &sig_1cb) !=
            0) {
          SetDecodeError(std::string("reusable_submit_async failed: ") +
                         nc16_hal_last_error());
          return -1;
        }
        c->perf.gpu_submits++;
      } else {
        if (c->SubmitAsync(&sig_1cb) != 0) return -1;
      }
      if (c->WaitSignal(sig_1cb) != 0) return -1;
    }

    const int32_t ab_flag = ab_host[0];
    const int32_t ab_moe = ab_host[1];
    const uint32_t commit_moes =
        (ab_flag == 0)
            ? c->n_moe_layers
            : static_cast<uint32_t>(std::clamp(ab_moe, 0,
                                               static_cast<int32_t>(c->n_moe_layers)));

    // Replay DSA pending KV for committed layers (< ab_moe or all)
    for (uint32_t di = 0; di < n_dsa_log; ++di) {
      if (static_cast<uint32_t>(dsa_log[di].moe_idx) < commit_moes) {
        c->pending_dsa_kv.push_back(
            {dsa_log[di].dsa_idx, token_pos, token_pos, 0u});
      }
    }
    c->FlushPendingDsaKv();

    // Replay cache LRU hits + RLS updates on host for committed layers!
    const uint64_t t_rep0 = NowUs();
    const int32_t* rlog =
        reinterpret_cast<const int32_t*>(c->k1_aux_host + c->gpu_route_log_off);
    const float* hlog =
        reinterpret_cast<const float*>(c->k1_aux_host + c->gpu_h_lat_log_off);

    if (ab_flag == 0) {
      // Lossless background RLS+cache replay: overlaps 1.2 ms CPU with next 1-CB!
      c->StartAsyncRlsReplay(commit_moes, c->global_cache_tok, rlog, hlog);
      c->perf.cpu_route_us += (NowUs() - t_rep0);
      c->chained_1cb_tokens++;
      if (c->consec_zero_miss_layers < 1000000u) {
        c->consec_zero_miss_layers += c->n_moe_layers;
      }
      completed_in_1cb = true;
      if (c->tap_capture_enabled && c->k1_aux_host &&
          c->gpu_tap_meta_off != 0) {
        reinterpret_cast<int32_t*>(c->k1_aux_host + c->gpu_tap_meta_off)[4] = 1;
      }
    } else {
      c->WaitAsyncRlsReplay();
      for (uint32_t mi = 0; mi < commit_moes; ++mi) {
        const float* hl_m = hlog + static_cast<size_t>(mi) * 768u;
        const int32_t* t10_m = rlog + static_cast<size_t>(mi) * 16u;
        c->rls->PredictLayer(
            mi, hl_m,
            c->pred_all_buf.data() + static_cast<size_t>(mi) * c->n_experts);
        if (mi == 0) {
          c->cache->BeginToken(c->global_cache_tok, c->pred_all_buf.data());
        } else {
          c->cache->UpdateLayerPreds(static_cast<int32_t>(mi),
                                     c->pred_all_buf.data());
        }
        for (uint32_t sk = 0; sk < c->topk; ++sk) {
          const int32_t eid = t10_m[sk];
          const int32_t iid =
              c->expert_map[static_cast<size_t>(mi) * c->n_experts +
                            static_cast<size_t>(eid)];
          c->evicted_scratch.clear();
          (void)c->cache->Access(iid, &c->evicted_scratch);
        }
        c->rls->ObserveLayer(mi, hl_m, t10_m, c->topk);
      }
      c->perf.cpu_route_us += (NowUs() - t_rep0);
      // Rare mid-token surprise miss! Restore pre-miss streams and seamlessly
      // resume normal per-layer loop from miss_moe_block!
      c->chained_1cb_aborts++;
      c->consec_zero_miss_layers = 0;
      std::memcpy(c->ws_host + c->ws.streams.off,
                  c->k1_aux_host + c->gpu_abort_streams_off,
                  9216ULL * sizeof(float));
      cur_idx = (commit_moes < 28u) ? moe_block_indices[commit_moes]
                                    : static_cast<uint32_t>(c->blocks.size());
      if (nc16_hal_batch_begin(c->hal) != 0) {
        SetDecodeError(nc16_hal_last_error());
        return -1;
      }
      if (cur_idx < c->blocks.size()) {
        if (c->RecordMoeStepA(cur_idx, c->blocks[cur_idx]) != 0) return -1;
      } else {
        if (c->RecordFinalReadoutAndLmHead(mode, cs_margin, &used_cs,
                                           &used_pen) != 0)
          return -1;
      }
      if (c->SubmitAsync(&pending_sig) != 0) return -1;
    }
  }

  if (!can_chained_1cb) {
    const uint64_t t_pg0 = NowUs();
    c->WaitAsyncRlsReplay();
    // 2. Coalesce leading non-MoE blocks (0..4) + first MoE block's Step A into ONE CB!
    if (nc16_hal_batch_begin(c->hal) != 0) {
      SetDecodeError(nc16_hal_last_error());
      return -1;
    }
    while (cur_idx < c->blocks.size() &&
           (c->blocks[cur_idx].ltype == NC16_BLOCK_MLP ||
            c->blocks[cur_idx].ltype == NC16_BLOCK_LINEAR_ATTN)) {
      if (c->RecordNonMoeBlock(cur_idx, c->blocks[cur_idx], abliterate) != 0)
        return -1;
      cur_idx++;
    }

    if (cur_idx < c->blocks.size()) {
      if (c->RecordMoeStepA(cur_idx, c->blocks[cur_idx]) != 0) return -1;
    } else {
      if (c->RecordFinalReadoutAndLmHead(mode, cs_margin, &used_cs,
                                         &used_pen) != 0)
        return -1;
    }
    if (c->SubmitAsync(&pending_sig) != 0) return -1;
    if (c->gantt_cur) {
      c->gantt_cur->prolog_gpu_us = static_cast<uint32_t>(NowUs() - t_pg0);
    }

    // Immediately pre-launch CB-Mixer (or CB-MS) for first MoE block behind Step A!
    if (cur_idx < c->blocks.size() &&
        c->CanPrelaunchMoeMixerShared(cur_idx, token_pos)) {
      if (c->PrelaunchMoeMixerShared(cur_idx, token_pos) != 0) return -1;
      cur_ms_prelaunched = true;
    }

    // Hide cold MoE 0..3 slabs behind the ~4 ms pre-MoE-0 dense window (4x MLP + 4x GDP)!
    if (c->enable_spec_prefetch && c->spec_enable_boundary_prefetch &&
        c->slab_direct_io_safe && c->consec_zero_miss_layers < 28u &&
        cur_idx < c->blocks.size()) {
      c->uring_reqs_scratch.clear();
      c->IssueSpecPrefetches(0u, 3u, c->uring_reqs_scratch, 2u, 0.25);
      if (!c->uring_reqs_scratch.empty()) {
        const uint64_t t_sub0 = NowUs();
        c->uring_comps_scratch.clear();
        int rc = c->uring->SubmitAsync(c->uring_reqs_scratch,
                                       &c->uring_comps_scratch);
        c->perf.uring_wait_us += (NowUs() - t_sub0);
        if (rc != 0) {
          SetDecodeError("uring->SubmitAsync (pre-MoE-0) failed rc=" +
                         std::to_string(rc));
          return -1;
        }
        c->ProcessCqeCompletions(c->uring_comps_scratch);
      }
    }
  }

  // 3. Pipelined loop over all 28 Shortcut-MoE blocks (skipped if completed_in_1cb!)
  if (!completed_in_1cb) {
    while (cur_idx < c->blocks.size()) {
      const uint64_t t_ws0 = NowUs();
      if (c->WaitSignal(pending_sig) != 0) return -1;
      const uint64_t t_ws1 = NowUs();
      c->FlushPendingDsaKv();
      if (c->gantt_cur && cur_idx < c->blocks.size()) {
        const int32_t mi = c->blocks[cur_idx].moe_idx;
        if (mi >= 0 && mi < 28) {
          c->gantt_cur->layers[mi].t_wait_sig_0 =
              static_cast<uint32_t>(t_ws0 - c->gantt_cur->t0_us);
          c->gantt_cur->layers[mi].t_wait_sig_1 =
              static_cast<uint32_t>(t_ws1 - c->gantt_cur->t0_us);
        }
      }

      uint32_t next_idx = cur_idx + 1;
      bool next_ms_prelaunched = false;
      if (c->RunMoeBodyAndChainTail(cur_idx, token_pos, abliterate,
                                    /*chain_tail=*/true, mode, cs_margin,
                                    &next_idx, &used_cs, &used_pen, &pending_sig,
                                    cur_ms_prelaunched,
                                    &next_ms_prelaunched) != 0) {
        return -1;
      }
      cur_idx = next_idx;
      cur_ms_prelaunched = next_ms_prelaunched;
    }
  }

  // 4. Final wait for trailing blocks (40..43) + readout + lm_head!
  const uint64_t t_lmh0 = NowUs();
  if (!completed_in_1cb) {
    // Advance RLS mini-batch token counter (hands off async Cholesky at 128 tok,
    // running on background thread while GPU finishes trailing blocks + lm_head!)
    // H1c: inside a verify window the token-boundary RLS observation is
    // deferred to verify_commit (accepted tokens only).
    if (!c->h1c_window) c->rls->EndToken();
    // Hide next-token MoE 0..2 cold slabs behind the ~5-6 ms trailing + lm_head window!
    if (c->enable_spec_prefetch && !c->h1c_window && c->spec_enable_boundary_prefetch &&
        c->slab_direct_io_safe && c->consec_zero_miss_layers < 28u) {
      c->uring_reqs_scratch.clear();
      c->IssueSpecPrefetches(0u, 2u, c->uring_reqs_scratch, 2u, 0.25);
      if (!c->uring_reqs_scratch.empty()) {
        const uint64_t t_sub0 = NowUs();
        c->uring_comps_scratch.clear();
        int rc = c->uring->SubmitAsync(c->uring_reqs_scratch,
                                       &c->uring_comps_scratch);
        c->perf.uring_wait_us += (NowUs() - t_sub0);
        if (rc != 0) {
          SetDecodeError("uring->SubmitAsync (lm_head boundary) failed rc=" +
                         std::to_string(rc));
          return -1;
        }
        c->ProcessCqeCompletions(c->uring_comps_scratch);
      }
    }
    if (c->gantt_cur) {
      c->gantt_cur->lmh_wait_0 = static_cast<uint32_t>(NowUs() - c->gantt_cur->t0_us);
    }
    if (c->WaitSignal(pending_sig) != 0) return -1;
    if (c->gantt_cur) {
      c->gantt_cur->lmh_wait_1 = static_cast<uint32_t>(NowUs() - c->gantt_cur->t0_us);
      c->gantt_cur->lmh_end_inf = c->uring->InFlight();
      c->gantt_cur->tot_us = c->gantt_cur->lmh_wait_1;
    }
    c->FlushPendingDsaKv();
  }
  if (c->ProfActive()) {
    c->stg.tokens++;
  }
  c->profile_tokens_done++;

  if (mode == NC16_DECODE_NO_LOGITS) {
    c->perf.tokens_stepped++;
    c->perf.total_us += (NowUs() - t_start);
    return 0;
  }

  if (used_pen) {
    const int32_t ov = c->WsI32(c->ws.cs_overflow)[0];
    const int32_t ns = c->WsI32(c->ws.cs_surv_cnt)[0];
    if (mode == NC16_DECODE_GREEDY_CS) {
      // Penumbra greedy already ran fallback_scan + argmax in the SAME CB!
      if (ov == 0) {
        c->perf.penumbra_lmh_hits++;
        c->perf.cs_lmh_hits++;
        c->perf.cs_total_survivors += static_cast<uint64_t>(ns > 0 ? ns : 0);
      } else {
        c->perf.penumbra_lmh_fallbacks++;
        c->perf.cs_lmh_fallbacks++;
      }
      if (out_token_id) *out_token_id = c->WsI32(c->ws.pen_out_id)[0];
      if (out_surv_cnt) *out_surv_cnt = ns;
      c->perf.lmh_us += (NowUs() - t_lmh0);
      c->perf.tokens_stepped++;
      c->perf.total_us += (NowUs() - t_start);
      return 0;
    }
    // NC16_DECODE_SHORTLIST_CS with Penumbra
    if (ov == 0 && ns > 0 && static_cast<uint32_t>(ns) <= c->cs_max_surv) {
      c->perf.penumbra_lmh_hits++;
      c->perf.cs_lmh_hits++;
      c->perf.cs_total_survivors += static_cast<uint64_t>(ns);
      const int32_t* s_ids = c->WsI32(c->ws.cs_surv_ids);
      const float* s_lgs = c->WsF32(c->ws.cs_surv_logits);
      const int32_t copy_n = std::min(ns, max_surv_out);
      if (out_surv_ids && copy_n > 0) {
        std::memcpy(out_surv_ids, s_ids,
                    static_cast<size_t>(copy_n) * sizeof(int32_t));
      }
      if (out_surv_logits && copy_n > 0) {
        std::memcpy(out_surv_logits, s_lgs,
                    static_cast<size_t>(copy_n) * sizeof(float));
      }
      if (out_surv_cnt) *out_surv_cnt = copy_n;
      c->perf.lmh_us += (NowUs() - t_lmh0);
      c->perf.tokens_stepped++;
      c->perf.total_us += (NowUs() - t_start);
      return 0;
    }
    // Rare shortlist overflow -> compute exact full logits via Penumbra Phase B!
    c->perf.penumbra_lmh_fallbacks++;
    c->perf.cs_lmh_fallbacks++;
    if (c->ComputePenumbraFullLogits(c->ws_buf, c->ws.x_norm.off,
                                     c->ws.x_norm.len, c->ws_buf,
                                     c->ws.logits.off) != 0)
      return -1;
  } else if (used_cs) {
    const int32_t ov = c->WsI32(c->ws.cs_overflow)[0];
    const int32_t ns = c->WsI32(c->ws.cs_surv_cnt)[0];
    if (ov == 0 && ns > 0 && static_cast<uint32_t>(ns) <= c->cs_max_surv) {
      c->perf.cs_lmh_hits++;
      c->perf.cs_total_survivors += static_cast<uint64_t>(ns);
      const int32_t* s_ids = c->WsI32(c->ws.cs_surv_ids);
      const float* s_lgs = c->WsF32(c->ws.cs_surv_logits);

      if (mode == NC16_DECODE_GREEDY_CS) {
        int32_t best_id = s_ids[0];
        float best_val = s_lgs[0];
        for (int32_t i = 1; i < ns; ++i) {
          if (s_lgs[i] > best_val ||
              (s_lgs[i] == best_val && s_ids[i] < best_id)) {
            best_val = s_lgs[i];
            best_id = s_ids[i];
          }
        }
        if (out_token_id) *out_token_id = best_id;
        if (out_surv_cnt) *out_surv_cnt = ns;
      } else {
        // NC16_DECODE_SHORTLIST_CS
        const int32_t copy_n = std::min(ns, max_surv_out);
        if (out_surv_ids && copy_n > 0) {
          std::memcpy(out_surv_ids, s_ids,
                      static_cast<size_t>(copy_n) * sizeof(int32_t));
        }
        if (out_surv_logits && copy_n > 0) {
          std::memcpy(out_surv_logits, s_lgs,
                      static_cast<size_t>(copy_n) * sizeof(float));
        }
        if (out_surv_cnt) *out_surv_cnt = copy_n;
      }
      c->perf.lmh_us += (NowUs() - t_lmh0);
      c->perf.tokens_stepped++;
      c->perf.total_us += (NowUs() - t_start);
      return 0;
    }

    // Overflow or empty shortlist -> 100% bit-exact full output.weight fallback!
    c->perf.cs_lmh_fallbacks++;
    if (nc16_hal_batch_begin(c->hal) != 0) {
      SetDecodeError(nc16_hal_last_error());
      return -1;
    }
    if (c->DispatchDenseLinear(c->output_weight, c->ws.x_norm, c->ws.logits, 0,
                               1) != 0)
      return -1;
    uint64_t fb_sig = 0;
    if (c->SubmitAsync(&fb_sig) != 0) return -1;
    if (c->WaitSignal(fb_sig) != 0) return -1;
  } else if (c->output_weight.s1_len == 0 && c->pen_ready) {
    // Full logits requested while output.weight excluded from dense_buf!
    if (c->ComputePenumbraFullLogits(c->ws_buf, c->ws.x_norm.off,
                                     c->ws.x_norm.len, c->ws_buf,
                                     c->ws.logits.off) != 0)
      return -1;
  }

  // Full logits are in ws.logits
  if (out_used_full_logits) *out_used_full_logits = 1;
  if (mode == NC16_DECODE_GREEDY_CS && out_token_id) {
    const float* lg = c->WsF32(c->ws.logits);
    const uint32_t V = c->pen_ready ? c->pen_vocab : c->output_weight.n_out;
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
  c->perf.lmh_us += (NowUs() - t_lmh0);
  c->perf.tokens_stepped++;
  c->perf.total_us += (NowUs() - t_start);
  return 0;
}

int nc16_decode_verify_k(void* ctx, const int32_t* token_ids, uint32_t k_tokens,
                         int32_t token_pos_start, int32_t abliterate,
                         int32_t mode, float cs_margin, uint32_t match_len,
                         uint32_t* out_k_executed, int32_t* out_argmax_ids,
                         float* out_argmax_logits,
                         int32_t* out_used_full_logits) {
  return nc16_decode_verify_k_ex(ctx, token_ids, k_tokens, token_pos_start,
                                 abliterate, mode, cs_margin, match_len,
                                 nullptr, out_k_executed, out_argmax_ids,
                                 out_argmax_logits, out_used_full_logits);
}

int nc16_decode_verify_k_ex(void* ctx, const int32_t* token_ids,
                            uint32_t k_tokens, int32_t token_pos_start,
                            int32_t abliterate, int32_t mode, float cs_margin,
                            uint32_t match_len, const float* path_probs,
                            uint32_t* out_k_executed, int32_t* out_argmax_ids,
                            float* out_argmax_logits,
                            int32_t* out_used_full_logits) {
  if (!ctx || !token_ids || k_tokens == 0) {
    SetDecodeError("nc16_decode_verify_k: invalid args");
    return -1;
  }
  auto* c = static_cast<DecodeContext*>(ctx);
  // Batched 1x-weight-read verify-K is default ON for v3/v5/v6/v7 (v6/v7 use
  // the bit-exact verify-K kernels). Set NC16_VERIFY_SEQ=1 for sequential fallback.
  bool seq_mode = false;
  if (const char* env = std::getenv("NC16_VERIFY_SEQ")) {
    seq_mode = (std::atoi(env) != 0);
  }
  if (seq_mode) {
    const uint64_t t_start = NowUs();
    const uint32_t k_req = std::min<uint32_t>(k_tokens, NC16_VERIFY_MAX_K);
    for (uint32_t t = 0; t < k_req; ++t) {
      if (token_ids[t] < 0 ||
          static_cast<uint32_t>(token_ids[t]) >= c->embed_rows) {
        SetDecodeError("verify_k token_id out of range");
        return -1;
      }
      c->vk_input_tokens[t] = token_ids[t];
    }
    c->WaitAsyncRlsReplay();
    c->DrainAllPrefetches();
    c->global_cache_tok++;
    c->vk_pending_dsa_kv.clear();
    c->vk_seq_pos0 = token_pos_start;
    c->vk_seq_defer_kv = true;

    // H1c zero-admit window (NC16_H1C, default 1): every stepped token runs
    // with polluted cache accesses (no logical admission / EMA / eviction),
    // physical first-loads are recorded per token, and RLS observations are
    // deferred. verify_commit evicts rejected tails' first-loads and replays
    // accepted tokens causally, so only accepted tokens update residency/RLS.
    if (c->h1c_enabled) {
      c->h1c_window = true;
      c->h1c_batched = false;
      c->h1c_cur_tok = 0;
      c->h1c_tok_access.assign(k_req, {});
      c->h1c_tok_newslots.assign(k_req, {});
      c->h1c_rls_log.assign(k_req, {});
      c->h1c_tok_cache_tok.assign(k_req, 0);
      c->h1c_tok_input_id.assign(k_req, 0);
      for (uint32_t t = 0; t < k_req; ++t) {
        c->h1c_tok_input_id[t] = token_ids[t];
      }
    }

    // Prefix-acceptance early exit (default on): stop at the first draft
    // mismatch. With early exit the executed steps are exactly the accepted
    // prefix (commit n == ke), so no rollback snapshots are needed; disabling
    // it (NC16_VERIFY_SEQ_EARLY=0) evaluates all K drafts and exercises the
    // snapshot restore path at commit.
    bool early_exit = true;
    if (const char* env = std::getenv("NC16_VERIFY_SEQ_EARLY")) {
      early_exit = (std::atoi(env) != 0);
    }
    const bool logits_mode = (mode != NC16_DECODE_NO_LOGITS);
    const bool need_snaps = !(early_exit && logits_mode);
    // Per-step FP32 GDP snapshots (S_i = state after i steps) + pre-window
    // DSA hot-ring slot snapshot for the whole window (wrap-safe restore of
    // rejected tail slots at commit). Skipped when early exit makes the
    // executed prefix exactly the accepted prefix (commit n == ke always).
    const bool has_gdp = need_snaps && (c->gdp_state_host != nullptr &&
                                        c->gdp_state_bytes > 0);
    const uint64_t gdp_bytes = c->gdp_state_bytes;
    std::vector<uint8_t> gdp_snaps;
    if (has_gdp) {
      gdp_snaps.resize(static_cast<size_t>(k_req + 1u) * gdp_bytes);
      std::memcpy(gdp_snaps.data(), c->gdp_state_host, gdp_bytes);
    }
    std::vector<uint8_t> ring_snaps;
    const bool has_ring = need_snaps && (c->dsa_hot_kv_host != nullptr &&
                                         c->n_dsa_layers > 0 &&
                                         c->max_hot_kv_tokens > 0);
    const uint64_t ring_slot_bytes =
        static_cast<uint64_t>(c->n_dsa_layers) * 2ULL * 256ULL * 4ULL;
    if (has_ring) {
      ring_snaps.resize(static_cast<size_t>(k_req) * ring_slot_bytes);
      const uint64_t layer_floats =
          static_cast<uint64_t>(c->max_hot_kv_tokens) * 256ULL;
      for (uint32_t t = 0; t < k_req; ++t) {
        const uint64_t slot_pos =
            (static_cast<uint64_t>(token_pos_start) + t) % c->max_hot_kv_tokens;
        for (uint32_t m = 0; m < c->n_dsa_layers; ++m) {
          uint8_t* dst = ring_snaps.data() +
                         (static_cast<size_t>(t) * c->n_dsa_layers + m) * 2ULL *
                             256ULL * 4ULL;
          const uint8_t* src_k =
              reinterpret_cast<const uint8_t*>(c->dsa_hot_kv_host) +
              (static_cast<uint64_t>(m) * 2ULL) * layer_floats * 4ULL +
              slot_pos * 256ULL * 4ULL;
          std::memcpy(dst, src_k, 256ULL * 4ULL);
          std::memcpy(dst + 256ULL * 4ULL, src_k + layer_floats * 4ULL,
                      256ULL * 4ULL);
        }
      }
    }

    nc16_decode_perf_stats_t perf_save = c->perf;
    const uint64_t sub0 = c->perf.gpu_submits;
    const uint64_t wait0 = c->perf.gpu_waits;
    const uint64_t zc0 = c->perf.zero_copy_slab_reads;
    const uint64_t bc0 = c->perf.bounce_slab_reads;

    uint32_t ke = 0;
    int32_t any_full = 0;
    for (uint32_t t = 0; t < k_req; ++t) {
      int32_t out_id = -1;
      int32_t used_full = 0;
      int32_t surv_cnt = 0;
      c->h1c_cur_tok = t;
      if (nc16_decode_step_token(ctx, c->vk_input_tokens[t],
                                 token_pos_start + static_cast<int32_t>(t),
                                 abliterate, mode, cs_margin, &out_id,
                                 &used_full, &surv_cnt, nullptr, nullptr, 0) != 0) {
        c->vk_seq_defer_kv = false;
        c->H1cWindowAbort();
        return -1;
      }
      if (c->h1c_window && t < c->h1c_tok_cache_tok.size()) {
        c->h1c_tok_cache_tok[t] = c->global_cache_tok;
      }
      ke = t + 1u;
      any_full |= used_full;
      if (mode != NC16_DECODE_NO_LOGITS) {
        if (out_argmax_ids) out_argmax_ids[t] = out_id;
        if (out_argmax_logits) {
          float lg = 0.0f;
          if (used_full) {
            const float* lgv = c->WsF32(c->ws.logits);
            const uint32_t V =
                c->pen_ready ? c->pen_vocab : c->output_weight.n_out;
            float best = lgv[0];
            for (uint32_t i = 1; i < V; ++i) {
              if (lgv[i] > best) best = lgv[i];
            }
            lg = best;
          } else if (c->pen_ready) {
            lg = c->WsF32(c->ws.pen_out_logit)[0];
          }
          out_argmax_logits[t] = lg;
        }
      }
      if (has_gdp) {
        std::memcpy(gdp_snaps.data() + static_cast<size_t>(ke) * gdp_bytes,
                    c->gdp_state_host, gdp_bytes);
      }
      // Prefix-acceptance early exit: once a draft mismatches, later drafts
      // can never be accepted, so stop evaluating (batched path keeps going).
      if (early_exit && logits_mode && (t + 1u) < k_req &&
          out_id != c->vk_input_tokens[t + 1u]) {
        break;
      }
    }

    // Restore perf counters inflated by the inner step_token calls, keeping
    // honest GPU submit/wait and slab-read deltas.
    const uint64_t ds = c->perf.gpu_submits - sub0;
    const uint64_t dw = c->perf.gpu_waits - wait0;
    const uint64_t dzc = c->perf.zero_copy_slab_reads - zc0;
    const uint64_t dbc = c->perf.bounce_slab_reads - bc0;
    c->perf = perf_save;
    c->perf.gpu_submits += ds;
    c->perf.gpu_waits += dw;
    c->perf.zero_copy_slab_reads += dzc;
    c->perf.bounce_slab_reads += dbc;
    c->perf.verify_k_calls += 1;
    c->perf.verify_k_tokens_eval += ke;
    c->perf.total_us += (NowUs() - t_start);

    c->vk_seq_active = true;
    c->vk_seq_k = ke;
    c->vk_seq_has_gdp = has_gdp;
    c->vk_seq_gdp_snaps = std::move(gdp_snaps);
    c->vk_seq_ring_snaps = std::move(ring_snaps);
    c->vk_last_k_init = k_req;
    c->vk_last_k_executed = ke;
    if (out_k_executed) *out_k_executed = ke;
    if (out_used_full_logits) *out_used_full_logits = any_full;
    return 0;
  }
  if (!c->vk_ws_buf || !c->vk_ws_host || c->vk_max_k == 0) {
    SetDecodeError("nc16_decode_verify_k called without vk_ws_buf initialized");
    return -1;
  }
  uint32_t k_init = std::min<uint32_t>(k_tokens, c->vk_max_k);
  if (c->tap_capture_enabled && c->k1_aux_host && c->gpu_tap_meta_off != 0) {
    c->tap_valid_mask = 0;
    int32_t* meta =
        reinterpret_cast<int32_t*>(c->k1_aux_host + c->gpu_tap_meta_off);
    meta[0] = token_ids[0];
    meta[1] = token_pos_start;
    meta[2] = 0;
    meta[3] = static_cast<int32_t>(c->topk);
    meta[4] = 1;
    meta[5] = 0;
    meta[6] = 0;
    meta[7] = 0;
  }
  const uint64_t t_start = NowUs();
  c->WaitAsyncRlsReplay();
  c->DrainNonEpochPrefetches(c->cb_active_epoch);
  c->ActivatePendingCrystalBall();
  c->global_cache_tok++;
  const bool h1c_win_open =
      c->h1c_enabled && mode != NC16_DECODE_NO_LOGITS && k_init > 1u;
  struct H1cOpenGuard {
    DecodeContext* c;
    bool armed;
    ~H1cOpenGuard() {
      if (armed) c->H1cWindowAbort();
    }
  } h1c_guard{c, false};
  if (h1c_win_open) {
    c->H1cWindowAbort();
    c->h1c_window = true;
    c->h1c_batched = true;
    c->h1c_cur_tok = 0;
    c->h1c_tok_access.assign(k_init, {});
    c->h1c_tok_newslots.assign(k_init, {});
    c->h1c_rls_log.assign(k_init, {});
    c->h1c_tok_cache_tok.resize(k_init);
    c->h1c_tok_input_id.resize(k_init);
    for (uint32_t t = 0; t < k_init; ++t) {
      c->h1c_tok_cache_tok[t] = c->global_cache_tok + static_cast<int64_t>(t);
      c->h1c_tok_input_id[t] = token_ids[t];
    }
    h1c_guard.armed = true;
  }
  c->vk_pending_dsa_kv.clear();
  c->vk_gdp_packed_mask = 0;
  c->dsa_kv_rollback.BeginStep();
  std::memset(c->vk_cum_cold, 0, sizeof(c->vk_cum_cold));
  std::memset(c->vk_cum_cold_f64, 0, sizeof(c->vk_cum_cold_f64));
  std::fill(c->vk_rls_layer_valid.begin(), c->vk_rls_layer_valid.end(), 0u);
  for (uint32_t t = 0; t < k_init; ++t) c->vk_input_tokens[t] = token_ids[t];
  if (path_probs != nullptr) {
    c->vk_has_path_probs = true;
    for (uint32_t t = 0; t < k_init; ++t) c->vk_path_probs[t] = path_probs[t];
  } else {
    c->vk_has_path_probs = false;
  }
  c->dflash_taps_count = 0;
  if (out_used_full_logits) *out_used_full_logits = 0;

  // 0. Snapshot FP32 GDP state: prefer GPU-side 0.15ms copy inside the 1-CB
  //    (eliminates 3-4 ms of synchronous CPU memcpy from GPU-coherent RAM!).
  c->vk_gdp_snap_on_gpu = false;
  c->vk_gdp_snap_recorded = false;
  if (c->gdp_state_buf && c->gdp_snap_buf && c->gdp_state_bytes > 0 &&
      c->kernels.vk_v6_copy_vec4) {
    c->vk_gdp_snap_on_gpu = true;
  } else if (c->gdp_state_host && c->gdp_state_bytes > 0) {
    if (c->gdp_spec_ring &&
        c->gdp_spec_ring->StateBytes() == c->gdp_state_bytes) {
      if (c->gdp_spec_ring->BeginSpecStep(c->gdp_state_host,
                                          c->gdp_state_bytes) != 0) {
        SetDecodeError("gdp_spec_ring BeginSpecStep failed");
        return -1;
      }
    } else {
      std::memcpy(c->gdp_state_backup.data(), c->gdp_state_host,
                  c->gdp_state_bytes);
    }
  }

  // 1. Cached / O_DIRECT embedding lookups for token_ids[0..k_init-1] -> vk.streams[t]
  auto load_vk_embeddings = [&]() -> int {
    const uint64_t t0 = NowUs();
    if (c->embed_cache_tags.empty()) {
      c->embed_cache_tags.assign(DecodeContext::kEmbedCacheSlots, -1);
      c->embed_cache_bf16.resize(
          static_cast<size_t>(DecodeContext::kEmbedCacheSlots) * c->embed_cols);
    }
    for (uint32_t t = 0; t < k_init; ++t) {
      const int32_t tid = token_ids[t];
      if (tid < 0 || static_cast<uint32_t>(tid) >= c->embed_rows) {
        SetDecodeError("verify_k token_id out of range");
        return -1;
      }
      const uint32_t e_slot =
          static_cast<uint32_t>(tid) & (DecodeContext::kEmbedCacheSlots - 1u);
      uint16_t* row_ptr = c->embed_cache_bf16.data() +
                          static_cast<size_t>(e_slot) * c->embed_cols;
      if (c->embed_cache_tags[e_slot] != tid) {
        int rc = c->uring->ReadEmbeddingRow(
            c->embed_offset, static_cast<uint64_t>(tid), c->embed_row_stride,
            static_cast<uint64_t>(c->embed_cols) * 2ULL, row_ptr);
        if (rc != 0) {
          SetDecodeError("verify_k ReadEmbeddingRow failed rc=" +
                         std::to_string(rc));
          return -1;
        }
        c->embed_cache_tags[e_slot] = tid;
      }
      float* st0 =
          c->VkF32(c->vk.streams) + static_cast<size_t>(t) * 3u * c->dim;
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
    }
    c->perf.embed_us += (NowUs() - t0);
    return 0;
  };
  if (load_vk_embeddings() != 0) return -1;

  // 2. Leading non-MoE blocks (0..4) + first MoE block Step A (or 1-CB warm fast path!)
  uint32_t k_cur = k_init;
  uint32_t cur_idx = 0;
  bool used_pen = false;
  bool completed_1cb = false;
  uint64_t pending_sig = 0;
  if (!c->BisectActive()) {
    if (c->VkTryRunV6Chained1Cb(k_init, token_pos_start, abliterate, mode,
                                cs_margin, &completed_1cb, &used_pen) != 0) {
      return -1;
    }
    if (!completed_1cb && c->consec_zero_miss_layers == 0) {
      // If 1-CB aborted on a surprise miss, restore input streams from embed cache!
      if (load_vk_embeddings() != 0) return -1;
    }
  }
  if (!completed_1cb && c->vk_gdp_snap_on_gpu && !c->vk_gdp_snap_recorded) {
    // 1-CB was skipped (cold / bisect): snapshot GDP anchor on GPU before 29-CB!
    if (nc16_hal_batch_begin(c->hal) != 0) {
      SetDecodeError(nc16_hal_last_error());
      return -1;
    }
    if (c->VkDispatchGdpSnapCopy(/*to_snap=*/true, 1) != 0) return -1;
    uint64_t sig_sn = 0;
    if (c->SubmitAsync(&sig_sn) != 0) return -1;
    if (c->WaitSignal(sig_sn) != 0) return -1;
    c->vk_gdp_snap_recorded = true;
  }
  if (completed_1cb) {
    // 1-CB already completed all 72 sublayers + lm_head in 1 submit / 1 wait!
  } else if (c->BisectActive()) {
    // NC16_VK_BISECT: fully synchronous per-block execution with residual
    // dumps after every block (chain tail disabled inside
    // VkRunMoeBodyAndChainTail). Same dispatches as the pipelined path, only
    // the sync granularity differs, so numerics are unchanged.
    while (cur_idx < c->blocks.size()) {
      const auto& bb = c->blocks[cur_idx];
      char tag[64];
      if (bb.ltype == NC16_BLOCK_MLP || bb.ltype == NC16_BLOCK_LINEAR_ATTN) {
        if (nc16_hal_batch_begin(c->hal) != 0) {
          SetDecodeError(nc16_hal_last_error());
          return -1;
        }
        if (c->VkRecordNonMoeBlock(k_cur, bb, abliterate) != 0) return -1;
        if (c->SubmitAsync(&pending_sig) != 0) return -1;
        if (c->WaitSignal(pending_sig) != 0) return -1;
        pending_sig = 0;
        std::snprintf(tag, sizeof(tag), "batch_b%u", cur_idx);
        c->BisectDumpSlices(tag, /*from_vk=*/true);
        cur_idx++;
        continue;
      }
      if (nc16_hal_batch_begin(c->hal) != 0) {
        SetDecodeError(nc16_hal_last_error());
        return -1;
      }
      if (c->VkRecordMoeStepA(k_cur, bb) != 0) return -1;
      if (c->SubmitAsync(&pending_sig) != 0) return -1;
      if (c->WaitSignal(pending_sig) != 0) return -1;
      pending_sig = 0;
      std::snprintf(tag, sizeof(tag), "batch_stepA_b%u", cur_idx);
      c->BisectDumpSlices(tag, /*from_vk=*/true);
      uint32_t next_idx = cur_idx + 1u;
      if (c->VkRunMoeBodyAndChainTail(cur_idx, &k_cur, token_pos_start,
                                      abliterate, mode, cs_margin, match_len,
                                      &next_idx, &used_pen, &pending_sig) != 0) {
        return -1;
      }
      if (c->WaitSignal(pending_sig) != 0) return -1;
      pending_sig = 0;
      std::snprintf(tag, sizeof(tag), "batch_b%u", cur_idx);
      c->BisectDumpSlices(tag, /*from_vk=*/true);
      cur_idx++;
    }
    if (nc16_hal_batch_begin(c->hal) != 0) {
      SetDecodeError(nc16_hal_last_error());
      return -1;
    }
    if (c->VkRecordFinalReadoutAndLmHead(k_cur, mode, cs_margin, &used_pen) !=
        0)
      return -1;
    if (c->SubmitAsync(&pending_sig) != 0) return -1;
    if (c->WaitSignal(pending_sig) != 0) return -1;
    pending_sig = 0;
    c->BisectDumpSlices("batch_final", /*from_vk=*/true);
  } else {
    if (nc16_hal_batch_begin(c->hal) != 0) {
      SetDecodeError(nc16_hal_last_error());
      return -1;
    }
    while (cur_idx < c->blocks.size() &&
           (c->blocks[cur_idx].ltype == NC16_BLOCK_MLP ||
            c->blocks[cur_idx].ltype == NC16_BLOCK_LINEAR_ATTN)) {
      if (c->VkRecordNonMoeBlock(k_cur, c->blocks[cur_idx], abliterate) != 0)
        return -1;
      cur_idx++;
    }

    if (cur_idx < c->blocks.size()) {
      if (c->VkRecordMoeStepA(k_cur, c->blocks[cur_idx]) != 0) return -1;
    } else {
      if (c->VkRecordFinalReadoutAndLmHead(k_cur, mode, cs_margin, &used_pen) !=
          0)
        return -1;
    }
    if (c->SubmitAsync(&pending_sig) != 0) return -1;

    // Overlap M00..M02 prologue prefetches with the ~4ms leading non-MoE blocks!
    if (c->enable_spec_prefetch && c->slab_direct_io_safe &&
        c->consec_zero_miss_layers < 28u && cur_idx < c->blocks.size()) {
      c->uring_reqs_scratch.clear();
      c->IssuePrologueTokenPrefetches(token_ids[0], c->uring_reqs_scratch);
      if (c->uring_reqs_scratch.size() < 6u) {
        c->IssueSpecPrefetches(0u, 3u, c->uring_reqs_scratch, 3u, 0.25);
      }
      if (!c->uring_reqs_scratch.empty()) {
        const uint64_t t_sub0 = NowUs();
        c->uring_comps_scratch.clear();
        (void)c->uring->SubmitAsync(c->uring_reqs_scratch,
                                    &c->uring_comps_scratch);
        c->perf.uring_wait_us += (NowUs() - t_sub0);
        c->ProcessCqeCompletions(c->uring_comps_scratch);
      }
    }

    // 3. Pipelined loop over all 28 Shortcut-MoE blocks
    while (cur_idx < c->blocks.size()) {
      if (c->WaitSignal(pending_sig) != 0) return -1;
      c->FlushDeferredFreeSlots();
      uint32_t next_idx = cur_idx + 1u;
      if (c->VkRunMoeBodyAndChainTail(cur_idx, &k_cur, token_pos_start,
                                      abliterate, mode, cs_margin, match_len,
                                      &next_idx, &used_pen, &pending_sig) != 0) {
        return -1;
      }
      cur_idx = next_idx;
    }
  }

  // 4. Final wait for trailing blocks + batched lm_head
  const uint64_t t_lmh0 = NowUs();
  if (c->WaitSignal(pending_sig) != 0) return -1;
  c->FlushDeferredFreeSlots();
  c->DrainAllPrefetches();

  c->vk_last_k_init = k_init;
  c->vk_last_k_executed = k_cur;
  if (out_k_executed) *out_k_executed = k_cur;

  // Capture final readout tap (target_layer_id = 39) if DFlash2 taps enabled!
  if (c->dflash_taps_enabled &&
      c->dflash_tap_buf.size() >=
          static_cast<size_t>(k_cur) * nc16::kDraftMinmaxDFlashTaps * c->dim) {
    const float* final_xn = c->VkF32(c->vk.x_norm);
    for (uint32_t t = 0; t < k_cur; ++t) {
      std::memcpy(
          c->dflash_tap_buf.data() +
              (static_cast<size_t>(t) * nc16::kDraftMinmaxDFlashTaps + 4u) *
                  c->dim,
          final_xn + static_cast<size_t>(t) * c->dim,
          static_cast<size_t>(c->dim) * sizeof(float));
    }
    c->dflash_taps_count = k_cur;
  }

  if (mode != NC16_DECODE_NO_LOGITS) {
    if (used_pen) {
      const int32_t* oids = c->VkI32(c->vk.lmh_out_id);
      const float* olgs = c->VkF32(c->vk.lmh_out_logit);
      const int32_t* ovs = c->VkI32(c->vk.lmh_overflow);
      const int32_t* cnts = c->VkI32(c->vk.lmh_surv_cnt);
      for (uint32_t t = 0; t < k_cur; ++t) {
        if (out_argmax_ids) out_argmax_ids[t] = oids[t];
        if (out_argmax_logits) out_argmax_logits[t] = olgs[t];
        if (ovs[t] == 0) {
          c->perf.penumbra_lmh_hits++;
          c->perf.cs_lmh_hits++;
          c->perf.cs_total_survivors +=
              static_cast<uint64_t>(cnts[t] > 0 ? cnts[t] : 0);
        } else {
          c->perf.penumbra_lmh_fallbacks++;
          c->perf.cs_lmh_fallbacks++;
        }
      }
    } else {
      // Compute full logits via Penumbra if output_weight excluded from dense_buf
      const uint32_t V = c->pen_ready ? c->pen_vocab : c->output_weight.n_out;
      if (c->output_weight.s1_len == 0 && c->pen_ready) {
        for (uint32_t t = 0; t < k_cur; ++t) {
          if (c->ComputePenumbraFullLogits(
                  c->vk_ws_buf, c->vk.x_norm.off + t * c->dim * 4ULL,
                  c->dim * 4ULL, c->vk_ws_buf,
                  c->vk.lmh_ub.off +
                      static_cast<uint64_t>(t) * V * 4ULL) != 0)
            return -1;
        }
      }
      if (out_used_full_logits) *out_used_full_logits = 1;
      for (uint32_t t = 0; t < k_cur; ++t) {
        const float* lg = c->VkF32(c->vk.lmh_ub) + static_cast<size_t>(t) * V;
        int32_t best_id = 0;
        float best_val = lg[0];
        for (uint32_t i = 1; i < V; ++i) {
          if (lg[i] > best_val) {
            best_val = lg[i];
            best_id = static_cast<int32_t>(i);
          }
        }
        if (out_argmax_ids) out_argmax_ids[t] = best_id;
        if (out_argmax_logits) out_argmax_logits[t] = best_val;
      }
    }
  }

  c->perf.lmh_us += (NowUs() - t_lmh0);
  c->perf.verify_k_calls++;
  c->perf.verify_k_tokens_eval += k_cur;
  c->perf.total_us += (NowUs() - t_start);
  h1c_guard.armed = false;
  return 0;
}

int nc16_decode_verify_commit(void* ctx, uint32_t n_accepted_inputs,
                              int32_t token_pos_start) {
  (void)token_pos_start;
  if (!ctx) return -1;
  auto* c = static_cast<DecodeContext*>(ctx);
  // Sequential verify-K commit: state already advanced by all executed steps;
  // restore the accepted prefix from the per-step FP32 GDP snapshot, flush
  // only accepted DSA KV to the pager, and undo rejected tail ring slots.
  if (c->vk_seq_active) {
    const uint32_t k_exec = c->vk_seq_k;
    c->vk_seq_active = false;
    c->vk_seq_defer_kv = false;
    if (n_accepted_inputs == 0 || n_accepted_inputs > k_exec) {
      SetDecodeError("nc16_decode_verify_commit: invalid n_accepted_inputs");
      return -1;
    }
    const bool seq_rolling_state =
        (c->gdp_state_host != nullptr && c->gdp_state_bytes > 0) ||
        (c->dsa_hot_kv_host != nullptr && c->n_dsa_layers > 0);
    if (n_accepted_inputs < k_exec && !c->vk_seq_has_gdp &&
        c->vk_seq_ring_snaps.empty() && seq_rolling_state) {
      // Early-exit seq windows always commit n == ke; a smaller n without
      // snapshots would silently keep the over-advanced state.
      SetDecodeError(
          "nc16_decode_verify_commit: seq rollback requested without "
          "snapshots (early-exit window must commit n == ke)");
      return -1;
    }
    // 1. Flush ONLY accepted DSA KV positions to the pager (deferred during
    //    the seq window so rejected tails never touch pager/canopy state).
    if (!c->vk_pending_dsa_kv.empty() && c->kv_pager && c->dsa_hot_kv_host) {
      uint8_t fp8[512];
      const uint64_t layer_floats =
          static_cast<uint64_t>(c->max_hot_kv_tokens) * 256ULL;
      for (const auto& p : c->vk_pending_dsa_kv) {
        if (p.tok_idx >= n_accepted_inputs) continue;
        const float* k_ptr =
            c->dsa_hot_kv_host +
            (static_cast<uint64_t>(p.dsa_idx) * 2ULL) * layer_floats +
            static_cast<uint64_t>(p.slot_pos) * 256ULL;
        const float* v_ptr =
            c->dsa_hot_kv_host +
            (static_cast<uint64_t>(p.dsa_idx) * 2ULL + 1ULL) * layer_floats +
            static_cast<uint64_t>(p.slot_pos) * 256ULL;
        PackFp8E4M3Kv(k_ptr, v_ptr, fp8);
        c->kv_pager->AppendTokenKv(static_cast<uint32_t>(p.dsa_idx),
                                   static_cast<uint32_t>(p.token_pos), fp8);
      }
    }
    c->vk_pending_dsa_kv.clear();
    // 2. Restore rejected tail DSA hot-ring slots from the pre-window snapshot
    //    (wrap-safe: a tail step may have evicted an older position's slot).
    if (n_accepted_inputs < k_exec && !c->vk_seq_ring_snaps.empty() &&
        c->dsa_hot_kv_host) {
      const uint64_t layer_floats =
          static_cast<uint64_t>(c->max_hot_kv_tokens) * 256ULL;
      const uint64_t ring_slot_bytes =
          static_cast<uint64_t>(c->n_dsa_layers) * 2ULL * 256ULL * 4ULL;
      for (uint32_t t = n_accepted_inputs; t < k_exec; ++t) {
        const uint64_t slot_pos =
            (static_cast<uint64_t>(c->vk_seq_pos0) + t) % c->max_hot_kv_tokens;
        for (uint32_t m = 0; m < c->n_dsa_layers; ++m) {
          const uint8_t* src = c->vk_seq_ring_snaps.data() +
                               (static_cast<size_t>(t) * c->n_dsa_layers + m) *
                                   2ULL * 256ULL * 4ULL;
          uint8_t* dst_k =
              reinterpret_cast<uint8_t*>(c->dsa_hot_kv_host) +
              (static_cast<uint64_t>(m) * 2ULL) * layer_floats * 4ULL +
              slot_pos * 256ULL * 4ULL;
          std::memcpy(dst_k, src, 256ULL * 4ULL);
          std::memcpy(dst_k + layer_floats * 4ULL, src + 256ULL * 4ULL,
                      256ULL * 4ULL);
        }
      }
      (void)ring_slot_bytes;
      c->perf.verify_k_dsa_rollbacks++;
    }
    c->vk_seq_ring_snaps.clear();
    // 3. Exact FP32 GDP state restore for the accepted prefix.
    if (n_accepted_inputs < k_exec && c->vk_seq_has_gdp &&
        c->gdp_state_host && c->gdp_state_bytes > 0 &&
        c->vk_seq_gdp_snaps.size() >=
            static_cast<size_t>(n_accepted_inputs + 1u) * c->gdp_state_bytes) {
      std::memcpy(c->gdp_state_host,
                  c->vk_seq_gdp_snaps.data() +
                      static_cast<size_t>(n_accepted_inputs) * c->gdp_state_bytes,
                  c->gdp_state_bytes);
      c->perf.verify_k_gdp_rollbacks++;
    }
    c->vk_seq_gdp_snaps.clear();
    c->vk_seq_k = 0;
    c->vk_seq_has_gdp = false;
    // H1c window commit: evict rejected tails' first-loaded experts, then
    // replay accepted tokens causally (only accepted tokens update
    // residency/RLS). No-op when the window never opened (NC16_H1C=0).
    c->H1cCommitWindow(n_accepted_inputs, k_exec);
    c->perf.tokens_stepped += n_accepted_inputs;
    c->perf.verify_k_tokens_accepted += n_accepted_inputs;
    c->vk_last_k_init = 0;
    c->vk_last_k_executed = 0;
    return 0;
  }
  const bool h1c_win_open = c->h1c_window;
  const bool h1c_was_batched = c->h1c_batched;
  const uint32_t k_exec = c->vk_last_k_executed;
  if (k_exec == 0 || n_accepted_inputs == 0 || n_accepted_inputs > k_exec) {
    SetDecodeError("nc16_decode_verify_commit: invalid n_accepted_inputs");
    return -1;
  }

  // 1. Flush ONLY accepted DSA KV positions (0..n_accepted_inputs-1) to kv_pager!
  if (!c->vk_pending_dsa_kv.empty() && c->kv_pager && c->dsa_hot_kv_host) {
    uint8_t fp8[512];
    const uint64_t layer_floats =
        static_cast<uint64_t>(c->max_hot_kv_tokens) * 256ULL;
    for (const auto& p : c->vk_pending_dsa_kv) {
      if (p.tok_idx >= n_accepted_inputs) continue;
      const float* k_ptr =
          c->dsa_hot_kv_host +
          (static_cast<uint64_t>(p.dsa_idx) * 2ULL) * layer_floats +
          static_cast<uint64_t>(p.slot_pos) * 256ULL;
      const float* v_ptr =
          c->dsa_hot_kv_host +
          (static_cast<uint64_t>(p.dsa_idx) * 2ULL + 1ULL) * layer_floats +
          static_cast<uint64_t>(p.slot_pos) * 256ULL;
      PackFp8E4M3Kv(k_ptr, v_ptr, fp8);
      c->kv_pager->AppendTokenKv(static_cast<uint32_t>(p.dsa_idx),
                                 static_cast<uint32_t>(p.token_pos), fp8);
    }
  }
  c->vk_pending_dsa_kv.clear();

  // 1b. Exact 0.0-ULP 8-layer DSA hot-KV rollback (restores rejected ring slots
  //     in reverse write order so circular wrap-around never corrupts hot KV!).
  if (c->dsa_hot_kv_host && c->dsa_kv_rollback.SavedCount() > 0) {
    const uint32_t restored = c->dsa_kv_rollback.CommitOrRollback(
        n_accepted_inputs, c->dsa_hot_kv_host, c->max_hot_kv_tokens);
    if (restored > 0) {
      c->perf.verify_k_dsa_rollbacks++;
    }
  }

  // 2. Exact 0.0-ULP GDP state rollback (0.0 ms NO-OP when all k_init accepted
  //    with zero mid-layer truncation!). Must compare against vk_last_k_init
  //    because early GDP layers (blocks 0..4) ran at k_init before any
  //    Stage-2 MidLayerTruncate shrank k_cur!
  if (c->vk_gdp_snap_on_gpu) {
    c->vk_gdp_snap_on_gpu = false;
    c->vk_gdp_snap_recorded = false;
    if (n_accepted_inputs < c->vk_last_k_init) {
      c->perf.verify_k_gdp_rollbacks++;
      if (nc16_hal_batch_begin(c->hal) != 0) {
        SetDecodeError(nc16_hal_last_error());
        return -1;
      }
      if (c->VkDispatchGdpSnapCopy(/*to_snap=*/false, 1) != 0) return -1;
      for (const auto& b : c->blocks) {
        if (b.ltype == NC16_BLOCK_LINEAR_ATTN ||
            b.ltype == NC16_BLOCK_SHORTCUT_MOE_GDP) {
          if (c->VkDispatchGdpStepSeq(b.gdp_idx, b, n_accepted_inputs) != 0)
            return -1;
        }
      }
      uint64_t sig_rb = 0;
      if (c->SubmitAsync(&sig_rb) != 0) return -1;
      if (c->WaitSignal(sig_rb) != 0) return -1;
    }
  } else if (c->gdp_spec_ring && c->gdp_spec_ring->AnchorValid() &&
             c->gdp_spec_ring->StateBytes() == c->gdp_state_bytes) {
    if (n_accepted_inputs < c->vk_last_k_init) {
      c->perf.verify_k_gdp_rollbacks++;
    }
    auto gpu_replay = [](void* user, uint32_t n_acc) -> int {
      return static_cast<DecodeContext*>(user)->VkDispatchGpuReplaySteps(n_acc);
    };
    if (c->gdp_spec_ring->CommitOrRollback(c->gdp_state_host,
                                           c->gdp_state_bytes,
                                           n_accepted_inputs, c->vk_last_k_init,
                                           nullptr, gpu_replay, c) != 0) {
      return -1;
    }
  } else if (n_accepted_inputs < c->vk_last_k_init) {
    c->perf.verify_k_gdp_rollbacks++;
    if (c->VkReplayGdpRollback(n_accepted_inputs) != 0) return -1;
  }

  if (h1c_win_open) {
    // H1c zero-admit batched commit: evict rejected tails' first-loaded
    // experts (attributed via first-token owner), then replay ONLY the
    // accepted prefix causally (cache admission + RLS + H-OPT routing).
    c->H1cCommitWindow(n_accepted_inputs, k_exec);
    if (h1c_was_batched && n_accepted_inputs > 1u) {
      c->global_cache_tok +=
          static_cast<int64_t>(n_accepted_inputs - 1u);
    }
  }

  // 3. Cleanly observe RLS ONLY for accepted tokens!
  if (!h1c_win_open) {
    for (uint32_t t = 0; t < n_accepted_inputs; ++t) {
      for (uint32_t m = 0; m < c->n_moe_layers; ++m) {
        if (!c->vk_rls_layer_valid[m]) continue;
        const float* hl =
            c->vk_rls_h_lat_cache.data() +
            (static_cast<size_t>(m) * c->vk_max_k + t) * c->expert_latent_dim;
        const int32_t* t10 =
            c->vk_rls_top10_cache.data() +
            (static_cast<size_t>(m) * c->vk_max_k + t) * c->topk;
        c->rls->ObserveLayer(m, hl, t10, c->topk);
        // Feed live H-OPT M00..M05 routing prior strictly for accepted tokens!
        if (c->omni_suffix && m < nc16::kHoptPrefetchLayers) {
          c->omni_suffix->ObserveLayerRouting(c->vk_input_tokens[t], m, t10,
                                              c->topk);
        }
      }
      c->rls->EndToken();
    }
  }

  // 4. Publish exact last-accepted token's 5-layer taps into gpu_tap_xnorm_off
  //    so TLWU always drafts from the true accepted anchor token (never stale t=0!).
  if (c->tap_capture_enabled && c->k1_aux_host && c->gpu_tap_xnorm_off != 0 &&
      c->gpu_vk_tap_xnorm_off != 0 && n_accepted_inputs > 0) {
    const uint32_t last_t = std::min<uint32_t>(n_accepted_inputs - 1u, 15u);
    std::memcpy(
        c->k1_aux_host + c->gpu_tap_xnorm_off,
        c->k1_aux_host + c->gpu_vk_tap_xnorm_off +
            static_cast<uint64_t>(last_t) * 5ULL * 3072ULL * sizeof(float),
        5ULL * 3072ULL * sizeof(float));
    if (c->gpu_tap_meta_off != 0) {
      int32_t* meta =
          reinterpret_cast<int32_t*>(c->k1_aux_host + c->gpu_tap_meta_off);
      meta[0] = c->vk_input_tokens[last_t];
      meta[1] = token_pos_start + static_cast<int32_t>(last_t);
      meta[2] = static_cast<int32_t>(c->tap_valid_mask);
    }
  }

  c->perf.tokens_stepped += n_accepted_inputs;
  c->perf.verify_k_tokens_accepted += n_accepted_inputs;
  c->vk_last_k_init = 0;
  c->vk_last_k_executed = 0;
  return 0;
}

int nc16_decode_verify_abort(void* ctx) {
  if (!ctx) return -1;
  auto* c = static_cast<DecodeContext*>(ctx);
  c->H1cWindowAbort();
  c->CancelCrystalBallEpoch(0xFFFFFFFFu);
  return 0;
}

int nc16_decode_stage_crystalball_prefetch(void* ctx, const int32_t* layers,
                                           const int32_t* experts,
                                           const float* probs,
                                           const int32_t* modes, uint32_t n,
                                           uint32_t epoch) {
  if (!ctx) return -1;
  auto* c = static_cast<DecodeContext*>(ctx);
  return c->StageCrystalBallPrefetch(layers, experts, probs, modes, n, epoch);
}

int nc16_decode_pump_crystalball_prefetch(void* ctx, uint32_t max_layer,
                                          uint32_t max_submit) {
  if (!ctx) return -1;
  auto* c = static_cast<DecodeContext*>(ctx);
  return c->PumpCrystalBallPrologue(max_layer, max_submit);
}

int nc16_decode_get_resident_bitmap(void* ctx, uint64_t* out_words,
                                    uint32_t n_words) {
  if (!ctx) return -1;
  auto* c = static_cast<DecodeContext*>(ctx);
  return c->GetResidentBitmap(out_words, n_words);
}

int nc16_decode_cancel_crystalball_epoch(void* ctx, uint32_t min_epoch) {
  if (!ctx) return -1;
  auto* c = static_cast<DecodeContext*>(ctx);
  return static_cast<int>(c->CancelCrystalBallEpoch(min_epoch));
}

int nc16_decode_commit_crystalball_epoch(void* ctx, uint32_t valid_epoch) {
  if (!ctx) return -1;
  auto* c = static_cast<DecodeContext*>(ctx);
  return static_cast<int>(c->CommitCrystalBallEpoch(valid_epoch));
}

int nc16_decode_set_eviction_guidance(void* ctx, const float* scores,
                                      uint32_t n_scores) {
  if (!ctx) return -1;
  auto* c = static_cast<DecodeContext*>(ctx);
  return c->SetEvictionGuidance(scores, n_scores);
}

int nc16_decode_read_final_h_f32(void* ctx, float* out_h, uint32_t n_dim) {
  if (!ctx || !out_h) return -1;
  auto* c = static_cast<DecodeContext*>(ctx);
  if (n_dim < c->dim || c->dim == 0u) return -1;
  // Fully cache-warm path (0 SSD misses): skip CPU prediction overhead.
  if (c->consec_zero_miss_layers >= 28u) return 1;
  if (!c->ws_host) return -1;
  // Exact CrystalBall training-space input: the post-RMSNorm final readout
  // the GPU already materialized in ws.x_norm (RecordFinalReadoutAndLmHead ->
  // DispatchReadStreamsRmsNorm(final_read_logit, final_norm_w, ws.x_norm)).
  // This is the same buffer MaybeCaptureTap(4) copies for #1018 training
  // data, so no host-side recomputation (and no input-space drift) is needed.
  std::memcpy(out_h, c->ws_host + c->ws.x_norm.off,
              static_cast<size_t>(c->dim) * sizeof(float));
  return 0;
}

int nc16_decode_set_horizon_tokens(void* ctx, const int32_t* tokens,
                                   uint32_t n) {
  if (!ctx) return -1;
  auto* c = static_cast<DecodeContext*>(ctx);
  c->horizon_tokens.clear();
  if (tokens != nullptr && n > 0) {
    const uint32_t lim = std::min<uint32_t>(n, 64u);
    c->horizon_tokens.assign(tokens, tokens + lim);
  }
  return 0;
}

int nc16_decode_project_lm_head_bf16(void* ctx, const uint16_t* hidden_bf16,
                                     uint32_t k_tokens, float cs_margin,
                                     int32_t* out_argmax_ids,
                                     float* out_argmax_logits) {
  if (!ctx || !hidden_bf16 || !out_argmax_ids || k_tokens == 0) {
    SetDecodeError("nc16_decode_project_lm_head_bf16: invalid args");
    return -1;
  }
  auto* c = static_cast<DecodeContext*>(ctx);
  if (!c->vk_ws_buf || !c->vk_ws_host || c->vk_max_k == 0) {
    SetDecodeError(
        "nc16_decode_project_lm_head_bf16: vk_ws_buf not initialized");
    return -1;
  }
  if (k_tokens > c->vk_max_k) {
    SetDecodeError("nc16_decode_project_lm_head_bf16: k_tokens > vk_max_k");
    return -1;
  }
  if (!c->pen_ready && c->output_weight.s1_len == 0) {
    SetDecodeError("nc16_decode_project_lm_head_bf16: no lm_head available");
    return -1;
  }

  const size_t n_elems = static_cast<size_t>(k_tokens) * c->dim;
  float* dst = c->VkF32(c->vk.x_norm);
  for (size_t i = 0; i < n_elems; ++i) {
    const uint32_t u = static_cast<uint32_t>(hidden_bf16[i]) << 16;
    std::memcpy(&dst[i], &u, sizeof(float));
  }

  bool used_pen = false;
  if (nc16_hal_batch_begin(c->hal) != 0) {
    SetDecodeError(nc16_hal_last_error());
    return -1;
  }
  if (c->VkRecordLmHeadFromXNorm(k_tokens, NC16_DECODE_GREEDY_CS, cs_margin,
                                 &used_pen) != 0) {
    return -1;
  }
  uint64_t sig = 0;
  if (c->SubmitAsync(&sig) != 0) return -1;
  if (c->WaitSignal(sig) != 0) return -1;

  if (used_pen) {
    const int32_t* oids = c->VkI32(c->vk.lmh_out_id);
    const float* olgs = c->VkF32(c->vk.lmh_out_logit);
    for (uint32_t t = 0; t < k_tokens; ++t) {
      out_argmax_ids[t] = oids[t];
      if (out_argmax_logits) out_argmax_logits[t] = olgs[t];
    }
    return 0;
  }

  const uint32_t V = c->pen_ready ? c->pen_vocab : c->output_weight.n_out;
  if (c->output_weight.s1_len == 0 && c->pen_ready) {
    for (uint32_t t = 0; t < k_tokens; ++t) {
      if (c->ComputePenumbraFullLogits(
              c->vk_ws_buf, c->vk.x_norm.off + static_cast<uint64_t>(t) * c->dim * 4ULL,
              c->dim * 4ULL, c->vk_ws_buf,
              c->vk.lmh_ub.off + static_cast<uint64_t>(t) * V * 4ULL) != 0) {
        return -1;
      }
    }
  }
  for (uint32_t t = 0; t < k_tokens; ++t) {
    const float* lg = c->VkF32(c->vk.lmh_ub) + static_cast<size_t>(t) * V;
    int32_t best_id = 0;
    float best_val = lg[0];
    for (uint32_t i = 1; i < V; ++i) {
      if (lg[i] > best_val) {
        best_val = lg[i];
        best_id = static_cast<int32_t>(i);
      }
    }
    out_argmax_ids[t] = best_id;
    if (out_argmax_logits) out_argmax_logits[t] = best_val;
  }
  return 0;
}

int nc16_decode_read_vk_taps(void* ctx, uint32_t n_tokens, float* out_xnorm) {
  if (!ctx || !out_xnorm || n_tokens == 0u || n_tokens > 16u) {
    SetDecodeError("nc16_decode_read_vk_taps: invalid args");
    return -1;
  }
  auto* c = static_cast<DecodeContext*>(ctx);
  if (!c->tap_capture_enabled || !c->k1_aux_host ||
      c->gpu_vk_tap_xnorm_off == 0) {
    SetDecodeError("nc16_decode_read_vk_taps: tap capture disabled");
    return -1;
  }
  const size_t bytes =
      static_cast<size_t>(n_tokens) * 5ULL * 3072ULL * sizeof(float);
  std::memcpy(out_xnorm, c->k1_aux_host + c->gpu_vk_tap_xnorm_off, bytes);
  return 0;
}

int nc16_decode_project_lm_head_screen_topk_bf16(
    void* ctx, const uint16_t* hidden_bf16, uint32_t k_tokens, uint32_t top_k,
    int32_t* out_ids, float* out_logits) {
  if (!ctx || !hidden_bf16 || !out_ids || !out_logits || k_tokens == 0u ||
      top_k == 0u) {
    SetDecodeError("nc16_decode_project_lm_head_screen_topk_bf16: invalid args");
    return -1;
  }
  auto* c = static_cast<DecodeContext*>(ctx);
  if (!c->vk_ws_buf || !c->vk_ws_host || c->vk_max_k == 0) {
    SetDecodeError(
        "nc16_decode_project_lm_head_screen_topk_bf16: vk_ws_buf not initialized");
    return -1;
  }
  if (k_tokens > c->vk_max_k) {
    SetDecodeError(
        "nc16_decode_project_lm_head_screen_topk_bf16: k_tokens > vk_max_k");
    return -1;
  }
  if (!c->pen_ready || !c->pen_wrad_ready) {
    SetDecodeError(
        "nc16_decode_project_lm_head_screen_topk_bf16: penumbra screen unavailable");
    return -1;
  }
  const uint32_t V = c->pen_vocab;
  const uint32_t K = c->pen_k;
  const uint32_t n_sh =
      (c->cs_n_shards == 256u) ? 200u : std::min<uint32_t>(c->cs_n_shards, 256u);
  if (top_k > n_sh) top_k = n_sh;

  const size_t n_elems = static_cast<size_t>(k_tokens) * c->dim;
  float* dst = c->VkF32(c->vk.x_norm);
  for (size_t i = 0; i < n_elems; ++i) {
    const uint32_t u = static_cast<uint32_t>(hidden_bf16[i]) << 16;
    std::memcpy(&dst[i], &u, sizeof(float));
  }

  const uint64_t x_len = static_cast<uint64_t>(k_tokens) * K * 4ULL;
  const uint64_t ub_len = static_cast<uint64_t>(k_tokens) * V * 4ULL;
  const uint64_t sh_len = static_cast<uint64_t>(k_tokens) * n_sh * 4ULL;
  const uint64_t k4_len = static_cast<uint64_t>(k_tokens) * 4ULL;

  if (nc16_hal_batch_begin(c->hal) != 0) {
    SetDecodeError(nc16_hal_last_error());
    return -1;
  }
  if (k_tokens == 1u && c->kernels.pen_screen_w) {
    const uint64_t sc[2] = {V, K};
    void* const bufs[10] = {c->vk_ws_buf, c->pen_buf,   c->pen_buf,
                            c->pen_buf,   c->pen_buf,   c->vk_ws_buf,
                            c->vk_ws_buf, c->vk_ws_buf, c->vk_ws_buf,
                            c->vk_ws_buf};
    const uint64_t offs[10] = {c->vk.x_norm.off,        c->pen_q4_nib_off,
                               c->pen_q4_scale_off,     c->pen_wrad_off,
                               c->pen_inv_d_off,        c->vk.lmh_ub.off,
                               c->vk.lmh_shard_ids.off, c->vk.lmh_shard_q.off,
                               c->vk.lmh_surv_cnt.off,  c->vk.lmh_overflow.off};
    const uint64_t lens[10] = {x_len,               c->pen_q4_nib_len,
                               c->pen_q4_scale_len, c->pen_wrad_len,
                               c->pen_inv_d_len,    ub_len,
                               sh_len,              sh_len,
                               k4_len,              k4_len};
    if (c->Dispatch(c->kernels.pen_screen_w, n_sh, 1, 1, sc, 2, bufs, offs,
                    lens, 10, 1) != 0)
      return -1;
  } else if (k_tokens <= 4u && c->kernels.vk_v6_pen_screen_w_k4) {
    const uint64_t sc[3] = {V, K, k_tokens};
    void* const bufs[10] = {c->vk_ws_buf, c->pen_buf,   c->pen_buf,
                            c->pen_buf,   c->pen_buf,   c->vk_ws_buf,
                            c->vk_ws_buf, c->vk_ws_buf, c->vk_ws_buf,
                            c->vk_ws_buf};
    const uint64_t offs[10] = {c->vk.x_norm.off,        c->pen_q4_nib_off,
                               c->pen_q4_scale_off,     c->pen_wrad_off,
                               c->pen_inv_d_off,        c->vk.lmh_ub.off,
                               c->vk.lmh_shard_ids.off, c->vk.lmh_shard_q.off,
                               c->vk.lmh_surv_cnt.off,  c->vk.lmh_overflow.off};
    const uint64_t lens[10] = {x_len,               c->pen_q4_nib_len,
                               c->pen_q4_scale_len, c->pen_wrad_len,
                               c->pen_inv_d_len,    ub_len,
                               sh_len,              sh_len,
                               k4_len,              k4_len};
    if (c->Dispatch(c->kernels.vk_v6_pen_screen_w_k4, n_sh, 1, 1, sc, 3, bufs,
                    offs, lens, 10, 1) != 0)
      return -1;
  } else if (c->kernels.vk_v6_pen_screen_w_k8 && c->kernels.vk_v6_transpose_x) {
    const uint32_t n_tb = (k_tokens + 7u) / 8u;
    const uint64_t half_xt = 8ULL * K * 4ULL;
    for (uint32_t tb = 0; tb < n_tb; ++tb) {
      const uint32_t k_sub = std::min<uint32_t>(8u, k_tokens - tb * 8u);
      nc16_buf_slice_t src_sl{c->vk.x_norm.off + tb * half_xt,
                              static_cast<uint64_t>(k_sub) * K * 4ULL};
      nc16_buf_slice_t dst_sl{c->vk.mlp_z.off + tb * half_xt, half_xt};
      if (c->VkDispatchV6TransposeX(k_sub, static_cast<uint32_t>(K), src_sl,
                                    dst_sl, (tb + 1u == n_tb) ? 1 : 0) != 0)
        return -1;
    }
    for (uint32_t tb = 0; tb < n_tb; ++tb) {
      const uint32_t k_sub = std::min<uint32_t>(8u, k_tokens - tb * 8u);
      const uint64_t t_off = static_cast<uint64_t>(tb) * 8ULL;
      const uint64_t sc[3] = {V, K, k_sub};
      void* const bufs[10] = {c->vk_ws_buf, c->pen_buf,   c->pen_buf,
                              c->pen_buf,   c->pen_buf,   c->vk_ws_buf,
                              c->vk_ws_buf, c->vk_ws_buf, c->vk_ws_buf,
                              c->vk_ws_buf};
      const uint64_t offs[10] = {
          c->vk.mlp_z.off + tb * half_xt,
          c->pen_q4_nib_off,
          c->pen_q4_scale_off,
          c->pen_wrad_off,
          c->pen_inv_d_off,
          c->vk.lmh_ub.off + t_off * V * 4ULL,
          c->vk.lmh_shard_ids.off + t_off * n_sh * 4ULL,
          c->vk.lmh_shard_q.off + t_off * n_sh * 4ULL,
          c->vk.lmh_surv_cnt.off + t_off * 4ULL,
          c->vk.lmh_overflow.off + t_off * 4ULL};
      const uint64_t lens[10] = {
          half_xt,
          c->pen_q4_nib_len,
          c->pen_q4_scale_len,
          c->pen_wrad_len,
          c->pen_inv_d_len,
          static_cast<uint64_t>(k_sub) * V * 4ULL,
          static_cast<uint64_t>(k_sub) * n_sh * 4ULL,
          static_cast<uint64_t>(k_sub) * n_sh * 4ULL,
          static_cast<uint64_t>(k_sub) * 4ULL,
          static_cast<uint64_t>(k_sub) * 4ULL};
      if (c->Dispatch(c->kernels.vk_v6_pen_screen_w_k8, n_sh, 1, 1, sc, 3, bufs,
                      offs, lens, 10, (tb + 1u == n_tb) ? 1 : 0) != 0)
        return -1;
    }
  } else {
    SetDecodeError(
        "nc16_decode_project_lm_head_screen_topk_bf16: missing screen kernel");
    return -1;
  }

  uint64_t sig = 0;
  if (c->SubmitAsync(&sig) != 0) return -1;
  if (c->WaitSignal(sig) != 0) return -1;

  const int32_t* sh_ids = c->VkI32(c->vk.lmh_shard_ids);
  const float* sh_q = c->VkF32(c->vk.lmh_shard_q);
  uint32_t order[256];
  for (uint32_t t = 0; t < k_tokens; ++t) {
    const int32_t* row_ids = sh_ids + static_cast<size_t>(t) * n_sh;
    const float* row_q = sh_q + static_cast<size_t>(t) * n_sh;
    for (uint32_t s = 0; s < n_sh; ++s) order[s] = s;
    std::partial_sort(order, order + top_k, order + n_sh,
                      [row_q](uint32_t a, uint32_t b) {
                        return row_q[a] > row_q[b];
                      });
    int32_t* dst_ids = out_ids + static_cast<size_t>(t) * top_k;
    float* dst_lg = out_logits + static_cast<size_t>(t) * top_k;
    for (uint32_t j = 0; j < top_k; ++j) {
      const uint32_t s = order[j];
      dst_ids[j] = row_ids[s];
      dst_lg[j] = row_q[s];
    }
  }
  return 0;
}

}  // extern "C"
