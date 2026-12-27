// Copyright 2026 NemoChonk-16G Contributors
// nc16_k1_fast.cc: modular split of nc16_decode_step.cc (behavior-identical).
#include "nc16_decode_internal.h"

#pragma GCC visibility push(hidden)
namespace nc16_decode_internal {

bool DecodeContext::UseV7FusedKsplit(const nc16_dense_lin_desc_t& d) const {
  if (!v7_wide_active() || !kernels.v7_shk2_ksplit_fused_b128 ||
      gpu_v7_ctrl0_off == 0) {
    return false;
  }
  static const bool enabled = []() {
    const char* e = std::getenv("NC16_V7_FUSED");
    return !(e && e[0] == '0' && e[1] == '\0');
  }();
  static const bool fused_small = []() {
    const char* e = std::getenv("NC16_V7_FUSED_SMALL");
    return !(e && e[0] == '0' && e[1] == '\0');
  }();
  if (!enabled || !fused_small) return false;
  return d.codec == NC16_CODEC_BF16_SHK2_4W &&
         (d.flags & NC16_TD_FLAG_V7_SHK2_B128) != 0;
}

int DecodeContext::DispatchK1V7Fused(
    uint32_t n_tensors, uint32_t k_in, uint32_t tot_y, uint32_t tot_rows,
    uint32_t tot_waves, uint32_t ks, int32_t mode, uint64_t tdesc_off,
    uint64_t chk_off, uint64_t chk_len, const nc16_buf_slice_t& x_ws,
    const nc16_buf_slice_t& part_ws, uint32_t ctrl_slot,
    const nc16_buf_slice_t& wl, const nc16_buf_slice_t& rl,
    const nc16_buf_slice_t& y_ws, int barrier_after) {
  static const uint32_t max_pers_wg = []() -> uint32_t {
    const char* e = std::getenv("NC16_V7_PERS_WG");
    if (e && e[0] != '\0') {
      int v = std::atoi(e);
      if (v >= 0 && v <= 4096) return static_cast<uint32_t>(v);
    }
    return 280u;  // 7 WGs/CU x 40 CUs = 1,120 wave32s (87.5% occ + 16 KiB/WGP headroom for Wave 5 e8m0!)
  }();
  const uint32_t tot_wave_tiles = tot_waves * ks;
  const uint32_t n_wg_direct = (tot_wave_tiles + 3u) / 4u;
  // Hybrid persistent rule: launch directly when <= 200 WGs or <= max_pers_wg
  // (0 work-steal atomics on small/medium ops); clamp to max_pers_wg (280) for
  // large multi-wave dispatches (gdp_multi/mlp_w1).
  const uint32_t n_wg =
      (max_pers_wg > 0u && n_wg_direct > 200u && n_wg_direct > max_pers_wg)
          ? max_pers_wg
          : n_wg_direct;
  // Wave-tiled contiguous partial[tot_waves, k_split, 32] (128 B = 1 cache line/split).
  const uint64_t p_len =
      static_cast<uint64_t>(tot_waves) * static_cast<uint64_t>(ks) * 128ULL;
  if (part_ws.len < p_len) {
    SetDecodeError("DispatchK1V7Fused: partial workspace too small for wave-tiled layout");
    return -1;
  }
  const uint64_t ctrl_off =
      (ctrl_slot == 0u) ? gpu_v7_ctrl0_off : gpu_v7_ctrl1_off;
  const nc16_buf_slice_t safe_wl = (wl.len > 0) ? wl : kvalues_mxfp4;
  const nc16_buf_slice_t safe_rl = (rl.len > 0) ? rl : kvalues_mxfp4;
  const nc16_buf_slice_t safe_y = (y_ws.len > 0) ? y_ws : ws.upd;
  const uint64_t safe_chk_off = (chk_len > 0) ? chk_off : tdesc_off;
  const uint64_t safe_chk_len = (chk_len > 0) ? chk_len : 64ULL;
  const uint64_t sc[9] = {n_tensors,
                          k_in,
                          tot_y,
                          tot_rows,
                          dense_buf_bytes,
                          tot_waves,
                          ks,
                          I32ToU64(mode),
                          F32ToU64(clamp_relu2)};
  void* const bufs[10] = {ws_buf,        k1_aux_buf,    k1_aux_buf,
                          dense_buf,     ws_buf,        k1_aux_buf,
                          param_f32_buf, param_f32_buf, ws_buf,
                          ws_buf};
  const uint64_t offs[10] = {x_ws.off,       tdesc_off,   safe_chk_off,
                             0ULL,           part_ws.off, ctrl_off,
                             safe_wl.off,    safe_rl.off, ws.streams.off,
                             safe_y.off};
  const uint64_t lens[10] = {
      x_ws.len,
      static_cast<uint64_t>(n_tensors) * 64ULL,
      safe_chk_len,
      dense_buf_bytes,
      p_len,
      4096ULL,
      safe_wl.len,
      safe_rl.len,
      ws.streams.len,
      std::max<uint64_t>(safe_y.len, static_cast<uint64_t>(tot_y) * 4ULL)};
  return Dispatch(kernels.v7_shk2_ksplit_fused_b128, n_wg, 1, 1, sc, 9, bufs,
                  offs, lens, 10, barrier_after);
}

int DecodeContext::DispatchK1Multi(const K1MultiDesc& md, const nc16_buf_slice_t& x_ws,
                    const nc16_buf_slice_t& y_ws, int barrier_after) {
  const uint64_t p_len =
      static_cast<uint64_t>(md.ks) * static_cast<uint64_t>(md.tot_y) * 4ULL;
  const uint64_t p_len_fused =
      static_cast<uint64_t>(md.tot_grps) * static_cast<uint64_t>(md.ks) * 128ULL;
  if (md.is_v7) {
    static const bool v7_fused_on = []() {
      const char* e = std::getenv("NC16_V7_FUSED");
      return !(e && e[0] == '0' && e[1] == '\0');
    }();
    if (v7_fused_on && kernels.v7_shk2_ksplit_fused_b128 != nullptr &&
        gpu_v7_ctrl0_off != 0 && md.tot_grps >= 1u && md.tot_grps <= 1022u &&
        md.chk_len > 0 && ws.k1_ks_partial.len >= p_len_fused) {
      return DispatchK1V7Fused(md.n_tensors, md.k_in, md.tot_y, md.tot_rows,
                               md.tot_grps, md.ks, /*mode=0*/ 0, md.tdesc_off,
                               md.chk_off, md.chk_len, x_ws, ws.k1_ks_partial,
                               /*ctrl_slot=0*/ 0u, {}, {}, y_ws,
                               barrier_after);
    }
    if (md.ks > 1u && md.chk_len > 0 && md.tot_rows > 0 &&
        kernels.v7_shk2_ksplit_b128 != nullptr && ws.k1_ks_partial.len >= p_len) {
      const uint32_t gx_ks = (md.tot_grps + 3u) / 4u;  // tot_grps holds tot_waves; 4 wave32/WG
      const uint64_t sc[5] = {md.n_tensors, md.k_in, md.tot_y, md.tot_rows,
                              dense_buf_bytes};
      void* const bufs[5] = {ws_buf, k1_aux_buf, k1_aux_buf, dense_buf,
                             ws_buf};
      const uint64_t offs[5] = {x_ws.off, md.tdesc_off, md.chk_off, 0ULL,
                                ws.k1_ks_partial.off};
      const uint64_t lens[5] = {x_ws.len, md.tdesc_len, md.chk_len,
                                dense_buf_bytes, p_len};
      if (Dispatch(kernels.v7_shk2_ksplit_b128, gx_ks, md.ks, 1, sc, 5, bufs,
                   offs, lens, 5, 1) != 0)
        return -1;
      return DispatchK1Combine(md.tot_y, md.ks, /*mode=0*/ 0, ws.k1_ks_partial,
                               ws.upd, {}, {}, y_ws, barrier_after);
    }
    const uint32_t gx = (md.tot_grps + 3u) / 4u;  // tot_grps holds tot_waves; 4 wave32/WG
    const uint64_t sc[5] = {md.n_tensors, md.k_in, md.tot_y, md.tot_grps,
                            dense_buf_bytes};
    void* const bufs[4] = {ws_buf, k1_aux_buf, dense_buf, ws_buf};
    const uint64_t offs[4] = {x_ws.off, md.tdesc_off, 0ULL, y_ws.off};
    const uint64_t lens[4] = {x_ws.len, md.tdesc_len, dense_buf_bytes,
                              static_cast<uint64_t>(md.tot_y) * 4ULL};
    return Dispatch(kernels.v7_shk2_multi_b128, gx, 1, 1, sc, 5, bufs, offs,
                    lens, 4, barrier_after);
  }
  if (md.is_v6) {
    if (md.ks > 1u && md.chk_len > 0 && md.tot_rows > 0 &&
        kernels.v6_shk2_ksplit != nullptr && ws.k1_ks_partial.len >= p_len) {
      const uint32_t gx_ks = (md.tot_grps + 1u) / 2u;  // wg=128 (4 wave32/WG = 100% occ)
      const uint64_t sc[5] = {md.n_tensors, md.k_in, md.tot_y, md.tot_rows,
                              dense_buf_bytes};
      void* const bufs[5] = {ws_buf, k1_aux_buf, k1_aux_buf, dense_buf,
                             ws_buf};
      const uint64_t offs[5] = {x_ws.off, md.tdesc_off, md.chk_off, 0ULL,
                                ws.k1_ks_partial.off};
      const uint64_t lens[5] = {x_ws.len, md.tdesc_len, md.chk_len,
                                dense_buf_bytes, p_len};
      if (Dispatch(kernels.v6_shk2_ksplit, gx_ks, md.ks, 1, sc, 5, bufs,
                   offs, lens, 5, 1) != 0)
        return -1;
      return DispatchK1Combine(md.tot_y, md.ks, /*mode=0*/ 0, ws.k1_ks_partial,
                               ws.upd, {}, {}, y_ws, barrier_after);
    }
    const uint32_t gx = (md.tot_grps + 1u) / 2u;  // wg=128 (4 wave32/WG = 100% occ!)
    const uint64_t sc[5] = {md.n_tensors, md.k_in, md.tot_y, md.tot_grps,
                            dense_buf_bytes};
    void* const bufs[4] = {ws_buf, k1_aux_buf, dense_buf, ws_buf};
    const uint64_t offs[4] = {x_ws.off, md.tdesc_off, 0ULL, y_ws.off};
    const uint64_t lens[4] = {x_ws.len, md.tdesc_len, dense_buf_bytes,
                              static_cast<uint64_t>(md.tot_y) * 4ULL};
    return Dispatch(kernels.v6_shk2_multi, gx, 1, 1, sc, 5, bufs, offs, lens,
                    4, barrier_after);
  }
  if (md.ks > 1u && md.chk_len > 0 && md.tot_rows > 0 &&
      kernels.k1_bf16_multi_ks != nullptr && ws.k1_ks_partial.len >= p_len) {
    const uint64_t sc[5] = {md.n_tensors, md.k_in, md.tot_y, md.tot_rows,
                            dense_buf_bytes};
    void* const bufs[6] = {ws_buf, dense_buf, k1_aux_buf,
                           k1_aux_buf, dense_buf, ws_buf};
    const uint64_t offs[6] = {x_ws.off, lut_offs[md.table_id], md.tdesc_off,
                              md.chk_off, 0ULL, ws.k1_ks_partial.off};
    const uint64_t lens[6] = {x_ws.len, 4096ULL, md.tdesc_len,
                              md.chk_len, dense_buf_bytes, p_len};
    if (Dispatch(kernels.k1_bf16_multi_ks, md.tot_grps, md.ks, 1, sc, 5, bufs,
                 offs, lens, 6, 1) != 0)
      return -1;
    return DispatchK1Combine(md.tot_y, md.ks, /*mode=0*/ 0, ws.k1_ks_partial,
                             ws.upd, {}, {}, y_ws, barrier_after);
  }
  const uint32_t gx = md.tot_grps;
  const uint64_t sc[5] = {md.n_tensors, md.k_in, md.tot_y, md.tot_grps,
                          dense_buf_bytes};
  void* const bufs[5] = {ws_buf, dense_buf, k1_aux_buf, dense_buf, ws_buf};
  const uint64_t offs[5] = {x_ws.off, lut_offs[md.table_id], md.tdesc_off,
                            0ULL, y_ws.off};
  const uint64_t lens[5] = {x_ws.len, 4096ULL, md.tdesc_len, dense_buf_bytes,
                            static_cast<uint64_t>(md.tot_y) * 4ULL};
  return Dispatch(kernels.k1_bf16_multi, gx, 1, 1, sc, 5, bufs, offs, lens, 5,
                  barrier_after);
}

int DecodeContext::DispatchK1KsplitOnly(const nc16_dense_lin_desc_t& d,
                         const K1KsplitEntry& ke,
                         const nc16_buf_slice_t& x_ws,
                         const nc16_buf_slice_t& part_ws, int barrier_after) {
  const uint32_t gx = (d.n_out + 63u) / 64u;
  const uint64_t p_len = static_cast<uint64_t>(ke.ks) * d.n_out * 4ULL;
  if (d.codec == NC16_CODEC_BF16_SHK2_4W) {
    const bool is_v7_t = (d.flags & NC16_TD_FLAG_V7_SHK2_B128) != 0;
    const uint32_t gx_k =
        is_v7_t ? (((d.n_out + 31u) / 32u + 3u) / 4u) : ((gx + 1u) / 2u);
    const uint64_t sc[5] = {1ULL, d.k_in, d.n_out, d.n_out, dense_buf_bytes};
    void* const bufs[5] = {ws_buf, k1_aux_buf, k1_aux_buf, dense_buf, ws_buf};
    const uint64_t offs[5] = {x_ws.off, ke.tdesc_off, ke.chk_off, 0ULL,
                              part_ws.off};
    const uint64_t lens[5] = {x_ws.len, 64ULL, ke.chk_len, dense_buf_bytes,
                              p_len};
    void* ks_kern =
        (is_v7_t && kernels.v7_shk2_ksplit_b128) ? kernels.v7_shk2_ksplit_b128
                                                 : kernels.v6_shk2_ksplit;
    return Dispatch(ks_kern, gx_k, ke.ks, 1, sc, 5, bufs, offs, lens, 5,
                    barrier_after);
  }
  const uint32_t shift_mode = static_cast<uint32_t>(d.flags & NC16_BFK2_SHIFT_MASK);
  const uint64_t meta2_len = static_cast<uint64_t>(d.n_out) * 8ULL;
  const uint64_t n_grp = (static_cast<uint64_t>(d.n_out) + 63ULL) / 64ULL;
  const uint64_t gb_off = d.s0_off + nc16_align_up(meta2_len, NC16_STREAM_ALIGN);
  const uint64_t gb_len = n_grp * 4ULL;
  const uint64_t base_off =
      d.s0_off + nc16_align_up(nc16_align_up(meta2_len, NC16_STREAM_ALIGN) + gb_len,
                               NC16_STREAM_ALIGN);
  const uint64_t base_len =
      (shift_mode == NC16_BFK2_SHIFT_CONST)
          ? 1ULL
          : ((shift_mode == NC16_BFK2_SHIFT_ROW) ? static_cast<uint64_t>(d.n_out)
                                                 : static_cast<uint64_t>(d.k_in));
  const uint64_t sc[5] = {d.n_out, d.k_in, d.s1_len / 4ULL,
                          I32ToU64(static_cast<int32_t>(shift_mode)),
                          base_len};
  void* const bufs[9] = {ws_buf,    dense_buf, dense_buf,
                         k1_aux_buf, dense_buf, dense_buf,
                         dense_buf, dense_buf, ws_buf};
  const uint64_t offs[9] = {x_ws.off, lut_offs[d.table_id], d.s0_off,
                            ke.chk_off, gb_off, base_off,
                            d.s1_off, d.s2_off, part_ws.off};
  const uint64_t lens[9] = {x_ws.len, 4096ULL, meta2_len, ke.chk_len, gb_len,
                            base_len, d.s1_len, d.s2_len, p_len};
  return Dispatch(kernels.k1_bf16_ksplit, gx, ke.ks, 1, sc, 5, bufs, offs,
                  lens, 9, barrier_after);
}

int DecodeContext::DispatchK1Combine(uint32_t n_out, uint32_t ks, int32_t mode,
                      const nc16_buf_slice_t& part_ws,
                      const nc16_buf_slice_t& add_ws,
                      const nc16_buf_slice_t& wl, const nc16_buf_slice_t& rl,
                      const nc16_buf_slice_t& y_ws, int barrier_after) {
  const uint32_t gx = (n_out + 63u) / 64u;
  const uint64_t sc[4] = {n_out, ks, I32ToU64(mode), F32ToU64(clamp_relu2)};
  const uint64_t p_len = static_cast<uint64_t>(ks) * n_out * 4ULL;
  const nc16_buf_slice_t safe_add = (add_ws.len > 0) ? add_ws : ws.upd;
  const nc16_buf_slice_t safe_wl = (wl.len > 0) ? wl : kvalues_mxfp4;
  const nc16_buf_slice_t safe_rl = (rl.len > 0) ? rl : kvalues_mxfp4;
  const nc16_buf_slice_t safe_y = (y_ws.len > 0) ? y_ws : ws.upd;
  void* const bufs[6] = {ws_buf,        ws_buf, param_f32_buf,
                         param_f32_buf, ws_buf, ws_buf};
  const uint64_t offs[6] = {part_ws.off, safe_add.off, safe_wl.off,
                            safe_rl.off, ws.streams.off, safe_y.off};
  const uint64_t lens[6] = {p_len, safe_add.len, safe_wl.len,
                            safe_rl.len, ws.streams.len, safe_y.len};
  return Dispatch(kernels.k1_ksplit_combine, gx, 1, 1, sc, 4, bufs, offs,
                  lens, 6, barrier_after);
}

int DecodeContext::DispatchK1W2ZskipOnly(const K1ZskipDesc& zd,
                          const nc16_buf_slice_t& x_ws, int barrier_after) {
  const uint32_t ks = 128u;
  const uint32_t gx = (ks + 1u) / 2u;  // 64 WGs x 3 strips = 192 WGs (wg=128)
  const uint64_t sc[3] = {zd.k_in, zd.stream_len / 4ULL, ks};
  const uint64_t p_len = static_cast<uint64_t>(ks) * 3072ULL * 4ULL;
  void* const bufs[7] = {ws_buf,      dense_buf,    k1_zskip_buf,
                         k1_zskip_buf, k1_zskip_buf, k1_zskip_buf, ws_buf};
  const uint64_t offs[7] = {x_ws.off,        lut_offs[zd.table_id],
                            zd.col_off_off,  zd.base_col_off,
                            zd.stream_off,   zd.sm6_off,
                            ws.k1_ks_partial.off};
  const uint64_t lens[7] = {x_ws.len,       4096ULL,
                            zd.col_off_len, zd.base_col_len,
                            zd.stream_len,  zd.sm6_len,
                            p_len};
  return Dispatch(kernels.k1_bf16_w2_zskip, gx, 3, 1, sc, 3, bufs, offs, lens,
                  7, barrier_after);
}

int DecodeContext::DispatchK1W2ZskipAndCombine(const K1ZskipDesc& zd,
                                const nc16_buf_slice_t& x_ws, int32_t mode,
                                const nc16_buf_slice_t& wl,
                                const nc16_buf_slice_t& rl,
                                const nc16_buf_slice_t& y_ws,
                                int barrier_after) {
  if (DispatchK1W2ZskipOnly(zd, x_ws, 1) != 0) return -1;
  return DispatchK1Combine(3072u, 128u, mode, ws.k1_ks_partial, ws.upd, wl, rl,
                           y_ws, barrier_after);
}

int DecodeContext::DispatchK1Shk2(const K1Shk2Desc& sd, const nc16_buf_slice_t& x_ws,
                   const nc16_buf_slice_t& y_ws, int32_t add_flag,
                   int barrier_after) {
  // #1067: sfc_bf16_shk2_gemv upgraded to workgroup_size(128) (2 groups/WG);
  // host grid x must match the kernel's internal (n_out + 127) / 128.
  const uint32_t wg = (sd.n_out + 127u) / 128u;
  const uint64_t sc[6] = {static_cast<uint64_t>(sd.n_out),
                          static_cast<uint64_t>(sd.k_in),
                          static_cast<uint64_t>(sd.stream_words),
                          I32ToU64(add_flag),
                          I32ToU64(static_cast<int32_t>(sd.shift_mode)),
                          sd.base_len};
  void* const bufs[9] = {ws_buf,      k1_shk2_buf, k1_shk2_buf,
                         k1_shk2_buf, k1_shk2_buf, k1_shk2_buf,
                         k1_shk2_buf, k1_shk2_buf, ws_buf};
  const uint64_t offs[9] = {x_ws.off,    sd.lut_off,    sd.ist_off,
                            sd.orow_off, sd.gb_off,     sd.base_off,
                            sd.stream_off, sd.sm6_off,  y_ws.off};
  const uint64_t lens[9] = {x_ws.len,      8192ULL,       sd.ist_len,
                            sd.orow_len,   sd.gb_len,     sd.base_len,
                            sd.stream_len, sd.sm6_len,    y_ws.len};
  return Dispatch(kernels.sfc_bf16_shk2_gemv, wg, 1, 1, sc, 6, bufs, offs,
                  lens, 9, barrier_after);
}

int DecodeContext::DispatchK1E8m0Batch(const SlotDispatchInfo* subset, uint32_t count,
                        uint64_t desc_rel_off, int barrier_after,
                        uint32_t mask) {
  if (count == 0 || (mask & 3u) == 0u) return 0;
  const uint64_t desc_off = ws.k1_e8_desc.off + desc_rel_off;
  int32_t* d = reinterpret_cast<int32_t*>(ws_host + desc_off);
  const uint64_t w2_rel_base = ws.v5_w2_scales.off - ws.v5_w1_scales.off;
  const uint64_t out_total = w2_rel_base + ws.v5_w2_scales.len;

  uint32_t n_it = 0;
  for (uint32_t i = 0; i < count; ++i) {
    const auto& si = subset[i];
    const uint64_t s_base = SlotBaseOff(si.slab_slot);
    // 1. w1_scales (order-1, reset every 24 rows)
    if (mask & 1u) {
      const uint32_t n_grp = (si.hdr.n_alive + 63u) / 64u;
      const uint32_t out_rows = n_grp * 24u;
      int32_t* e = d + static_cast<size_t>(n_it++) * 10u;
      e[0] = static_cast<int32_t>(out_rows);
      e[1] = static_cast<int32_t>((s_base + si.hdr.w1_scales_off) >> 6);
      e[2] = static_cast<int32_t>((s_base + si.hdr.w1_scales_off + 64ULL) >> 6);
      e[3] = static_cast<int32_t>((si.hdr.w1_scales_len - 64u) / 2u);
      e[4] = static_cast<int32_t>(lut_offs[si.hdr.tbl_w1_scale] >> 6);
      e[5] = static_cast<int32_t>(static_cast<uint64_t>(si.slot_k) * 64ULL * 24ULL * 64ULL);
      e[6] = 24;
      e[7] = static_cast<int32_t>(si.hdr.w1_base_e8m0);
      e[8] = (v7_wide_active() && (si.hdr.flags & NC16_SLAB_FLAG_V7_W1_B128)) ? 2 : 0;
      e[9] = 0;
    }
    // 2. w2_scales (order-0, 1536 rows; v6/v7 adds e[8]=1 fused transpose!)
    if (mask & 2u) {
      int32_t* e = d + static_cast<size_t>(n_it++) * 10u;
      e[0] = 1536;
      if (Nc16IsV6Family(archive_version)) {
        const uint64_t w1_ext = SlabW1ExtentBytes(si.hdr);
        const uint64_t w2_base = s_base + w1_ext;
        nc16_v6_w2_hdr_t w2h = {};
        std::memcpy(&w2h, slab_pool_host + w2_base, kV6MoeW2V6HeaderBytes);
        e[1] = static_cast<int32_t>((w2_base + w2h.scales_off) >> 6);
        e[2] = static_cast<int32_t>((w2_base + w2h.scales_off + 64ULL) >> 6);
        e[3] = static_cast<int32_t>((w2h.scales_len - 64u) / 2u);
        e[4] = static_cast<int32_t>(lut_offs[si.hdr.tbl_w2_scale] >> 6);
        e[5] = static_cast<int32_t>(w2_rel_base +
                                    static_cast<uint64_t>(si.slot_k) * 768ULL * 128ULL);
        e[6] = 0;
        e[7] = 255;
        e[8] = 1;
        e[9] = 0;
      } else {
        e[1] = static_cast<int32_t>((s_base + si.hdr.w2_scales_off) >> 6);
        e[2] = static_cast<int32_t>((s_base + si.hdr.w2_scales_off + 64ULL) >> 6);
        e[3] = static_cast<int32_t>((si.hdr.w2_scales_len - 64u) / 2u);
        e[4] = static_cast<int32_t>(lut_offs[si.hdr.tbl_w2_scale] >> 6);
        e[5] = static_cast<int32_t>(w2_rel_base +
                                    static_cast<uint64_t>(si.slot_k) * 768ULL * 128ULL);
        e[6] = 0;
        e[7] = 255;
        e[8] = 0;
        e[9] = 0;
      }
    }
  }
  const uint64_t sc[2] = {out_total, slab_pool_bytes};
  void* const bufs[4] = {ws_buf, dense_buf, slab_pool_buf, ws_buf};
  const uint64_t offs[4] = {desc_off, 0ULL, 0ULL, ws.v5_w1_scales.off};
  const uint64_t lens[4] = {static_cast<uint64_t>(n_it) * 40ULL,
                            dense_buf_bytes, slab_pool_bytes, out_total};
  return Dispatch(kernels.k1_e8m0_batch, n_it, 2, 1, sc, 2, bufs, offs, lens,
                  4, barrier_after);
}

int DecodeContext::DispatchK1MoeW1Batch(const SlotDispatchInfo* subset, uint32_t count,
                         uint64_t desc_rel_off, int barrier_after) {
  if (count == 0) return 0;
  const uint64_t desc_off = ws.k1_w1_desc.off + desc_rel_off;
  int32_t* d = reinterpret_cast<int32_t*>(ws_host + desc_off);
  const bool is_v6 = Nc16IsV6Family(archive_version);
  for (uint32_t i = 0; i < count; ++i) {
    const auto& si = subset[i];
    const uint64_t s_base = SlotBaseOff(si.slab_slot);
    int32_t* e = d + static_cast<size_t>(i) * 12u;
    if (is_v6) {
      e[0] = si.slot_k;
      e[1] = static_cast<int32_t>(si.hdr.n_alive);
      e[2] = static_cast<int32_t>(si.hdr.w1_base_e8m0);
      e[3] = (si.hdr.w1_orig_col_off != 0) ? 1 : 0;
      e[4] = static_cast<int32_t>(lut_offs[si.hdr.tbl_w1_nib] >> 6);
      e[5] = static_cast<int32_t>((s_base + si.hdr.w1_orig_col_off) >> 6);
      e[6] = static_cast<int32_t>((s_base + si.hdr.w1_grp_base_off) >> 6);
      e[7] = static_cast<int32_t>((s_base + si.hdr.w1_stream_off) >> 6);
      e[8] = static_cast<int32_t>(si.hdr.w1_stream_len / 2u);
      e[9] = 0;
      e[10] = 0;
      e[11] = 0;
    } else {
      e[0] = si.slot_k;
      e[1] = static_cast<int32_t>(si.hdr.n_alive);
      e[2] = static_cast<int32_t>(si.hdr.w1_base_e8m0);
      e[3] = static_cast<int32_t>(si.hdr.flags & NC16_SLAB_FLAG_W1_SCATTER);
      e[4] = static_cast<int32_t>(lut_offs[si.hdr.tbl_w1_nib] >> 6);
      e[5] = static_cast<int32_t>((s_base + si.hdr.w1_meta_off) >> 6);
      e[6] = static_cast<int32_t>((s_base + si.hdr.w1_orig_col_off) >> 6);
      e[7] = static_cast<int32_t>((s_base + si.hdr.w1_grp_base_off) >> 6);
      e[8] = static_cast<int32_t>((s_base + si.hdr.w1_stream_off) >> 6);
      e[9] = static_cast<int32_t>(si.hdr.w1_stream_len / 2u);
      e[10] = 0;
      e[11] = 0;
    }
  }
  const uint64_t sc[2] = {topk, slab_pool_bytes};
  void* const bufs[6] = {ws_buf, ws_buf, dense_buf, slab_pool_buf, ws_buf,
                         ws_buf};
  const uint64_t offs[6] = {ws.h_lat.off, desc_off, 0ULL, 0ULL,
                            ws.v5_w1_scales.off, ws.h_act.off};
  const uint64_t lens[6] = {ws.h_lat.len, static_cast<uint64_t>(count) * 48ULL,
                            dense_buf_bytes, slab_pool_bytes,
                            ws.v5_w1_scales.len, ws.h_act.len};
  if (is_v6) {
    void* w1_kern =
        (v7_wide_active() && kernels.v7_huf_pair_w1_b128)
            ? kernels.v7_huf_pair_w1_b128
            : kernels.k1_huf_pair_w1_batch;
    return Dispatch(w1_kern, 16, count, 1, sc, 2, bufs, offs, lens, 6,
                    barrier_after);
  }
  return Dispatch(kernels.k1_mxfp4_w1_batch, 32, count, 1, sc, 2, bufs, offs,
                  lens, 6, barrier_after);
}

int DecodeContext::DispatchK1MoeW2Batch(const SlotDispatchInfo* subset, uint32_t count,
                         uint64_t desc_rel_off, int barrier_after) {
  if (count == 0) return 0;
  const uint64_t desc_off = ws.k1_w2_desc.off + desc_rel_off;
  int32_t* d = reinterpret_cast<int32_t*>(ws_host + desc_off);
  const bool is_v6 = Nc16IsV6Family(archive_version);
  for (uint32_t i = 0; i < count; ++i) {
    const auto& si = subset[i];
    const uint64_t s_base = SlotBaseOff(si.slab_slot);
    int32_t* e = d + static_cast<size_t>(i) * 12u;
    if (is_v6) {
      const uint64_t w1_ext = SlabW1ExtentBytes(si.hdr);
      const uint64_t w2_base = s_base + w1_ext;
      nc16_v6_w2_hdr_t w2h = {};
      std::memcpy(&w2h, slab_pool_host + w2_base, kV6MoeW2V6HeaderBytes);
      e[0] = si.slot_k;
      e[1] = static_cast<int32_t>(w2h.base_e8m0);
      e[2] = static_cast<int32_t>(lut_offs[si.hdr.tbl_w2_nib] >> 6);
      e[3] = static_cast<int32_t>((w2_base + w2h.col_dir_off) >> 6);
      e[4] = static_cast<int32_t>((w2_base + w2h.col_dir_off + 256ULL) >> 6);
      e[5] = static_cast<int32_t>((w2_base + w2h.stream_off) >> 6);
      e[6] = static_cast<int32_t>(w2h.stream_u16);
      e[7] = 0;
      e[8] = 0;
      e[9] = 0;
      e[10] = 0;
      e[11] = 0;
    } else {
      e[0] = si.slot_k;
      e[1] = static_cast<int32_t>(si.hdr.w2_base_e8m0);
      e[2] = static_cast<int32_t>(lut_offs[si.hdr.tbl_w2_nib] >> 6);
      e[3] = static_cast<int32_t>((s_base + si.hdr.w2_col_off_off) >> 6);
      e[4] = static_cast<int32_t>((s_base + si.hdr.w2_col_off_off + 256ULL) >> 6);
      e[5] = static_cast<int32_t>((s_base + si.hdr.w2_stream_off) >> 6);
      e[6] = static_cast<int32_t>(si.hdr.w2_stream_len / 2u);
      e[7] = 0;
      e[8] = 0;
      e[9] = 0;
      e[10] = 0;
      e[11] = 0;
    }
  }
  const uint64_t sc[2] = {topk, slab_pool_bytes};
  if (is_v6) {
    static const bool w2_v6_force = []() {
      const char* e = std::getenv("NC16_V7_W2_V6");
      return (e && e[0] == '1' && e[1] == '\0');
    }();
    static const bool w2_g16_on = []() {
      const char* e = std::getenv("NC16_V7_W2_G16");
      return (e && e[0] == '1' && e[1] == '\0');
    }();
    const bool use_g16 =
        v7_wide_active() && !w2_v6_force && w2_g16_on &&
        kernels.v7_huf_pair_w2_zskip_g16_b128 != nullptr &&
        ws.slot_out.len >= static_cast<uint64_t>(topk) * 16ULL * 768ULL * 4ULL;
    const uint32_t gx_w2 = use_g16 ? 16u : 8u;
    const uint64_t slot_out_len =
        static_cast<uint64_t>(topk) * static_cast<uint64_t>(gx_w2) * 768ULL * 4ULL;
    void* const bufs[7] = {ws_buf, ws_buf, ws_buf, dense_buf, slab_pool_buf,
                           ws_buf, ws_buf};
    const uint64_t offs[7] = {ws.h_act.off, ws.top_w.off, desc_off, 0ULL,
                              0ULL, ws.v5_w2_scales.off, ws.slot_out.off};
    const uint64_t lens[7] = {ws.h_act.len, ws.top_w.len,
                              static_cast<uint64_t>(count) * 48ULL,
                              dense_buf_bytes, slab_pool_bytes,
                              ws.v5_w2_scales.len, slot_out_len};
    cur_moe_is_v6 = true;
    cur_moe_is_k1_batched = true;
    cur_moe_combine_slots = topk * gx_w2;
    void* w2_kern = use_g16
                        ? kernels.v7_huf_pair_w2_zskip_g16_b128
                        : ((v7_wide_active() && kernels.v7_huf_pair_w2_zskip_b128 &&
                            !w2_v6_force)
                               ? kernels.v7_huf_pair_w2_zskip_b128
                               : kernels.k1_huf_pair_w2_zskip_batch);
    return Dispatch(w2_kern, gx_w2, count, 1, sc, 2, bufs, offs, lens, 7,
                    barrier_after);
  }
  const uint64_t slot_out_len = static_cast<uint64_t>(topk) * 8ULL * 768ULL * 4ULL;
  void* const bufs[7] = {ws_buf, ws_buf, ws_buf, dense_buf, ws_buf,
                         slab_pool_buf, ws_buf};
  const uint64_t offs[7] = {ws.h_act.off, ws.top_w.off, desc_off, 0ULL,
                            ws.v5_w2_scales.off, 0ULL, ws.slot_out.off};
  const uint64_t lens[7] = {ws.h_act.len, ws.top_w.len,
                            static_cast<uint64_t>(count) * 48ULL,
                            dense_buf_bytes, ws.v5_w2_scales.len,
                            slab_pool_bytes, slot_out_len};
  cur_moe_is_v5 = true;
  cur_moe_is_k1_batched = true;
  cur_moe_combine_slots = topk * 8u;
  return Dispatch(kernels.k1_mxfp4_w2_zskip_batch, 8, count, 1, sc, 2, bufs,
                  offs, lens, 7, barrier_after);
}

void DecodeContext::SyncGpuSlotEntry(int32_t iid, int32_t slab_slot,
                      const nc16_expert_slab_hdr_t* hdr) {
  if (!k1_aux_ready || !k1_aux_host || gpu_item_to_slot_off == 0) return;
  if (iid < 0 || static_cast<size_t>(iid) >= expert_toc.size()) return;
  const auto& ed = expert_toc[static_cast<size_t>(iid)];
  if (ed.moe_idx >= 28u || ed.expert_idx >= 512u) return;
  int32_t* g_i2s = reinterpret_cast<int32_t*>(k1_aux_host + gpu_item_to_slot_off);
  const size_t key = static_cast<size_t>(ed.moe_idx) * 512u + ed.expert_idx;
  if (slab_slot < 0 || static_cast<uint32_t>(slab_slot) >= kGpuSlotDescMaxSlots ||
      !hdr) {
    g_i2s[key] = -1;
    return;
  }
  const uint64_t s_base = SlotBaseOff(slab_slot);
  if (Nc16IsV6Family(archive_version)) {
    constexpr uint16_t kV6Req =
        NC16_SLAB_FLAG_V6_HUF_PAIR_W1 | NC16_SLAB_FLAG_V6_HUF_PAIR_W2Z |
        NC16_SLAB_FLAG_V6_SCALES_TANS | NC16_SLAB_FLAG_V6_SPLIT_W1W2 |
        NC16_SLAB_FLAG_V6_W2_PAGED4K;
    if ((hdr->flags & kV6Req) != kV6Req || hdr->n_alive == 0 ||
        hdr->n_alive > 4096u || hdr->w1_scales_len < 64u ||
        hdr->w1_stream_len < MinW1StreamBytes(*hdr)) {
      g_i2s[key] = -1;
      return;
    }
    const uint64_t w1_ext = SlabW1ExtentBytes(*hdr);
    if (w1_ext + kV6MoeW2V6HeaderBytes > ed.slab_bytes ||
        s_base + ed.slab_bytes > slab_pool_bytes) {
      g_i2s[key] = -1;
      return;
    }
    const uint64_t w2_base = s_base + w1_ext;
    nc16_v6_w2_hdr_t w2h = {};
    std::memcpy(&w2h, slab_pool_host + w2_base, kV6MoeW2V6HeaderBytes);
    if (w2h.magic != NC16_V6_W2_MAGIC || w2h.scales_codec != 1u ||
        w2h.scales_len < 64u || w2h.col_dir_len != 4352u ||
        w2h.stream_u16 < 4u || w2h.n_alive != hdr->n_alive) {
      g_i2s[key] = -1;
      return;
    }
    if ((s_base & 63ULL) || (hdr->w1_scales_off & 63ULL) ||
        (hdr->w1_orig_col_off & 63ULL) || (hdr->w1_grp_base_off & 63ULL) ||
        (hdr->w1_stream_off & 63ULL) || ((w2_base + w2h.scales_off) & 63ULL) ||
        ((w2_base + w2h.col_dir_off) & 63ULL) ||
        ((w2_base + w2h.stream_off) & 63ULL)) {
      g_i2s[key] = -1;
      return;
    }
    int32_t* row =
        reinterpret_cast<int32_t*>(k1_aux_host + gpu_slot_descs_off) +
        static_cast<size_t>(slab_slot) * 44u;
    const uint32_t n_grp = (hdr->n_alive + 63u) / 64u;
    // [0..9] e8_w1 (order-1 2-ctx tANS, same as v5)
    row[0] = static_cast<int32_t>(n_grp * 24u);
    row[1] = static_cast<int32_t>((s_base + hdr->w1_scales_off) >> 6);
    row[2] = static_cast<int32_t>((s_base + hdr->w1_scales_off + 64ULL) >> 6);
    row[3] = static_cast<int32_t>((hdr->w1_scales_len - 64u) / 2u);
    row[4] = static_cast<int32_t>(lut_offs[hdr->tbl_w1_scale] >> 6);
    row[5] = 0;  // overwritten on GPU with k * 98304
    row[6] = 24;
    row[7] = static_cast<int32_t>(hdr->w1_base_e8m0);
    row[8] = (v7_wide_active() && (hdr->flags & NC16_SLAB_FLAG_V7_W1_B128)) ? 2 : 0;
    row[9] = 0;
    // [10..19] e8_w2 (order-0 tANS + row[18]=1 fused transpose -> v5_w2_scales!)
    row[10] = 1536;
    row[11] = static_cast<int32_t>((w2_base + w2h.scales_off) >> 6);
    row[12] = static_cast<int32_t>((w2_base + w2h.scales_off + 64ULL) >> 6);
    row[13] = static_cast<int32_t>((w2h.scales_len - 64u) / 2u);
    row[14] = static_cast<int32_t>(lut_offs[hdr->tbl_w2_scale] >> 6);
    row[15] = 0;  // overwritten on GPU with w2_rel_base + k * 98304
    row[16] = 0;
    row[17] = 255;
    row[18] = 1;  // fused transpose flag in nc16_k1_e8m0_v5_batch!
    row[19] = 0;
    // [20..31] w1_desc for nc16_k1_huf_pair_w1_batch
    row[20] = 0;  // overwritten on GPU with k
    row[21] = static_cast<int32_t>(hdr->n_alive);
    row[22] = static_cast<int32_t>(hdr->w1_base_e8m0);
    row[23] = (hdr->w1_orig_col_off != 0) ? 1 : 0;
    row[24] = static_cast<int32_t>(lut_offs[hdr->tbl_w1_nib] >> 6);
    row[25] = static_cast<int32_t>((s_base + hdr->w1_orig_col_off) >> 6);
    row[26] = static_cast<int32_t>((s_base + hdr->w1_grp_base_off) >> 6);
    row[27] = static_cast<int32_t>((s_base + hdr->w1_stream_off) >> 6);
    row[28] = static_cast<int32_t>(hdr->w1_stream_len / 2u);
    row[29] = 0;
    row[30] = 0;
    row[31] = 0;
    // [32..43] w2_desc for nc16_k1_huf_pair_w2_zskip_batch
    row[32] = 0;  // overwritten on GPU with k
    row[33] = static_cast<int32_t>(w2h.base_e8m0);
    row[34] = static_cast<int32_t>(lut_offs[hdr->tbl_w2_nib] >> 6);
    row[35] = static_cast<int32_t>((w2_base + w2h.col_dir_off) >> 6);
    row[36] = static_cast<int32_t>((w2_base + w2h.col_dir_off + 256ULL) >> 6);
    row[37] = static_cast<int32_t>((w2_base + w2h.stream_off) >> 6);
    row[38] = static_cast<int32_t>(w2h.stream_u16);
    row[39] = 0;
    row[40] = 0;
    row[41] = 0;
    row[42] = 0;
    row[43] = 0;
    g_i2s[key] = slab_slot;
    any_valid_v5_slot = slab_slot;
    return;
  }
  if ((hdr->flags & (NC16_SLAB_FLAG_W1_V5_QUAD8 | NC16_SLAB_FLAG_W2_V5_ZSKIP_1L)) !=
          (NC16_SLAB_FLAG_W1_V5_QUAD8 | NC16_SLAB_FLAG_W2_V5_ZSKIP_1L)) {
    g_i2s[key] = -1;
    return;
  }
  if ((s_base & 63ULL) || (hdr->w1_scales_off & 63ULL) ||
      (hdr->w2_scales_off & 63ULL) || (hdr->w1_meta_off & 63ULL) ||
      (hdr->w1_orig_col_off & 63ULL) || (hdr->w1_grp_base_off & 63ULL) ||
      (hdr->w1_stream_off & 63ULL) || (hdr->w2_col_off_off & 63ULL) ||
      (hdr->w2_stream_off & 63ULL)) {
    g_i2s[key] = -1;
    return;
  }
  int32_t* row = reinterpret_cast<int32_t*>(k1_aux_host + gpu_slot_descs_off) +
                 static_cast<size_t>(slab_slot) * 44u;
  const uint32_t n_grp = (hdr->n_alive + 63u) / 64u;
  // [0..9] e8_w1
  row[0] = static_cast<int32_t>(n_grp * 24u);
  row[1] = static_cast<int32_t>((s_base + hdr->w1_scales_off) >> 6);
  row[2] = static_cast<int32_t>((s_base + hdr->w1_scales_off + 64ULL) >> 6);
  row[3] = static_cast<int32_t>((hdr->w1_scales_len - 64u) / 2u);
  row[4] = static_cast<int32_t>(lut_offs[hdr->tbl_w1_scale] >> 6);
  row[5] = 0;  // overwritten on GPU with k * 98304
  row[6] = 24;
  row[7] = static_cast<int32_t>(hdr->w1_base_e8m0);
  row[8] = 0;
  row[9] = 0;
  // [10..19] e8_w2
  row[10] = 1536;
  row[11] = static_cast<int32_t>((s_base + hdr->w2_scales_off) >> 6);
  row[12] = static_cast<int32_t>((s_base + hdr->w2_scales_off + 64ULL) >> 6);
  row[13] = static_cast<int32_t>((hdr->w2_scales_len - 64u) / 2u);
  row[14] = static_cast<int32_t>(lut_offs[hdr->tbl_w2_scale] >> 6);
  row[15] = 0;  // overwritten on GPU with w2_rel_base + k * 98304
  row[16] = 0;
  row[17] = 255;
  row[18] = 0;
  row[19] = 0;
  // [20..31] w1_desc
  row[20] = 0;  // overwritten on GPU with k
  row[21] = static_cast<int32_t>(hdr->n_alive);
  row[22] = static_cast<int32_t>(hdr->w1_base_e8m0);
  row[23] = static_cast<int32_t>(hdr->flags & NC16_SLAB_FLAG_W1_SCATTER);
  row[24] = static_cast<int32_t>(lut_offs[hdr->tbl_w1_nib] >> 6);
  row[25] = static_cast<int32_t>((s_base + hdr->w1_meta_off) >> 6);
  row[26] = static_cast<int32_t>((s_base + hdr->w1_orig_col_off) >> 6);
  row[27] = static_cast<int32_t>((s_base + hdr->w1_grp_base_off) >> 6);
  row[28] = static_cast<int32_t>((s_base + hdr->w1_stream_off) >> 6);
  row[29] = static_cast<int32_t>(hdr->w1_stream_len / 2u);
  row[30] = 0;
  row[31] = 0;
  // [32..43] w2_desc
  row[32] = 0;  // overwritten on GPU with k
  row[33] = static_cast<int32_t>(hdr->w2_base_e8m0);
  row[34] = static_cast<int32_t>(lut_offs[hdr->tbl_w2_nib] >> 6);
  row[35] = static_cast<int32_t>((s_base + hdr->w2_col_off_off) >> 6);
  row[36] = static_cast<int32_t>((s_base + hdr->w2_col_off_off + 256ULL) >> 6);
  row[37] = static_cast<int32_t>((s_base + hdr->w2_stream_off) >> 6);
  row[38] = static_cast<int32_t>(hdr->w2_stream_len / 2u);
  row[39] = 0;
  row[40] = 0;
  row[41] = 0;
  row[42] = 0;
  row[43] = 0;

  g_i2s[key] = slab_slot;
  any_valid_v5_slot = slab_slot;
}

void DecodeContext::RebuildGpuSlotTable() {
  if (!k1_aux_ready || !k1_aux_host || gpu_item_to_slot_off == 0) return;
  int32_t* g_i2s = reinterpret_cast<int32_t*>(k1_aux_host + gpu_item_to_slot_off);
  for (size_t i = 0; i < 28u * 512u; ++i) g_i2s[i] = -1;
  any_valid_v5_slot = -1;
  for (size_t iid = 0; iid < item_to_slot.size(); ++iid) {
    int32_t ss = item_to_slot[iid];
    if (ss >= 0 && static_cast<size_t>(ss) < slot_hdrs.size() &&
        slot_hdrs[static_cast<size_t>(ss)].magic == NC16_SLAB_MAGIC) {
      SyncGpuSlotEntry(static_cast<int32_t>(iid), ss,
                       &slot_hdrs[static_cast<size_t>(ss)]);
    }
  }
}

int DecodeContext::DispatchK1GpuRouteTop10(const nc16_block_desc_t& b, int barrier_after) {
  const uint64_t w2_rel_base = ws.v5_w2_scales.off - ws.v5_w1_scales.off;
  const uint64_t sc[5] = {static_cast<uint64_t>(b.moe_idx),
                          static_cast<uint64_t>(n_experts),
                          static_cast<uint64_t>(topk), w2_rel_base,
                          F32ToU64(route_scale)};
  void* const bufs[15] = {ws_buf,        ws_buf,        param_f32_buf,
                          ws_buf,        ws_buf,        ws_buf,
                          ws_buf,        ws_buf,        ws_buf,
                          k1_aux_buf,    k1_aux_buf,    k1_aux_buf,
                          k1_aux_buf,    k1_aux_buf,    k1_aux_buf};
  const uint64_t offs[15] = {ws.h_lat.off,          ws.router_logits.off,
                             b.moe_router_biases.off, ws.streams.off,
                             ws.h_act.off,          ws.top_w.off,
                             ws.k1_e8_desc.off,     ws.k1_w1_desc.off,
                             ws.k1_w2_desc.off,     gpu_item_to_slot_off,
                             gpu_slot_descs_off,    gpu_abort_off,
                             gpu_abort_streams_off, gpu_route_log_off,
                             gpu_h_lat_log_off};
  const uint64_t lens[15] = {
      ws.h_lat.len, ws.router_logits.len, b.moe_router_biases.len,
      ws.streams.len, ws.h_act.len, ws.top_w.len,
      20ULL * 40ULL, 10ULL * 48ULL, 10ULL * 48ULL,
      28ULL * 512ULL * 4ULL,
      static_cast<uint64_t>(kGpuSlotDescMaxSlots) * 44ULL * 4ULL, 16ULL,
      9216ULL * 4ULL, 28ULL * 16ULL * 4ULL, 28ULL * 768ULL * 4ULL};
  const uint32_t gx = (topk * 2u > 1u) ? (topk * 2u) : 1u;
  return Dispatch(kernels.k1_gpu_route_top10, gx, 1, 1, sc, 5, bufs, offs,
                  lens, 15, barrier_after);
}

int DecodeContext::DispatchK1E8m0BatchPrebuilt(uint32_t count, int barrier_after) {
  const uint64_t w2_rel_base = ws.v5_w2_scales.off - ws.v5_w1_scales.off;
  const uint64_t out_total = w2_rel_base + ws.v5_w2_scales.len;
  const uint32_t n_it = count * 2u;
  const uint64_t sc[2] = {out_total, slab_pool_bytes};
  void* const bufs[4] = {ws_buf, dense_buf, slab_pool_buf, ws_buf};
  const uint64_t offs[4] = {ws.k1_e8_desc.off, 0ULL, 0ULL,
                            ws.v5_w1_scales.off};
  const uint64_t lens[4] = {static_cast<uint64_t>(n_it) * 40ULL,
                            dense_buf_bytes, slab_pool_bytes, out_total};
  return Dispatch(kernels.k1_e8m0_batch, n_it, 2, 1, sc, 2, bufs, offs, lens,
                  4, barrier_after);
}

int DecodeContext::DispatchK1MoeW1BatchPrebuilt(uint32_t count, int barrier_after) {
  const uint64_t sc[2] = {topk, slab_pool_bytes};
  void* const bufs[6] = {ws_buf, ws_buf, dense_buf, slab_pool_buf, ws_buf,
                         ws_buf};
  const uint64_t offs[6] = {ws.h_lat.off, ws.k1_w1_desc.off, 0ULL, 0ULL,
                            ws.v5_w1_scales.off, ws.h_act.off};
  const uint64_t lens[6] = {ws.h_lat.len, static_cast<uint64_t>(count) * 48ULL,
                            dense_buf_bytes, slab_pool_bytes,
                            ws.v5_w1_scales.len, ws.h_act.len};
  if (Nc16IsV6Family(archive_version)) {
    void* w1_kern =
        (v7_wide_active() && kernels.v7_huf_pair_w1_b128)
            ? kernels.v7_huf_pair_w1_b128
            : kernels.k1_huf_pair_w1_batch;
    return Dispatch(w1_kern, 16, count, 1, sc, 2, bufs, offs, lens, 6,
                    barrier_after);
  }
  return Dispatch(kernels.k1_mxfp4_w1_batch, 32, count, 1, sc, 2, bufs, offs,
                  lens, 6, barrier_after);
}

int DecodeContext::DispatchK1MoeW2BatchPrebuilt(uint32_t count, int barrier_after) {
  const uint64_t sc[2] = {topk, slab_pool_bytes};
  if (Nc16IsV6Family(archive_version)) {
    static const bool w2_v6_force = []() {
      const char* e = std::getenv("NC16_V7_W2_V6");
      return (e && e[0] == '1' && e[1] == '\0');
    }();
    static const bool w2_g16_on = []() {
      const char* e = std::getenv("NC16_V7_W2_G16");
      return (e && e[0] == '1' && e[1] == '\0');
    }();
    const bool use_g16 =
        v7_wide_active() && !w2_v6_force && w2_g16_on &&
        kernels.v7_huf_pair_w2_zskip_g16_b128 != nullptr &&
        ws.slot_out.len >= static_cast<uint64_t>(topk) * 16ULL * 768ULL * 4ULL;
    const uint32_t gx_w2 = use_g16 ? 16u : 8u;
    const uint64_t slot_out_len =
        static_cast<uint64_t>(topk) * static_cast<uint64_t>(gx_w2) * 768ULL * 4ULL;
    void* const bufs[7] = {ws_buf, ws_buf, ws_buf, dense_buf, slab_pool_buf,
                           ws_buf, ws_buf};
    const uint64_t offs[7] = {ws.h_act.off, ws.top_w.off, ws.k1_w2_desc.off,
                              0ULL, 0ULL, ws.v5_w2_scales.off,
                              ws.slot_out.off};
    const uint64_t lens[7] = {ws.h_act.len, ws.top_w.len,
                              static_cast<uint64_t>(count) * 48ULL,
                              dense_buf_bytes, slab_pool_bytes,
                              ws.v5_w2_scales.len, slot_out_len};
    cur_moe_is_v6 = true;
    cur_moe_is_k1_batched = true;
    cur_moe_combine_slots = topk * gx_w2;
    void* w2_kern = use_g16
                        ? kernels.v7_huf_pair_w2_zskip_g16_b128
                        : ((v7_wide_active() && kernels.v7_huf_pair_w2_zskip_b128 &&
                            !w2_v6_force)
                               ? kernels.v7_huf_pair_w2_zskip_b128
                               : kernels.k1_huf_pair_w2_zskip_batch);
    return Dispatch(w2_kern, gx_w2, count, 1, sc, 2, bufs, offs, lens, 7,
                    barrier_after);
  }
  const uint64_t slot_out_len =
      static_cast<uint64_t>(topk) * 8ULL * 768ULL * 4ULL;
  void* const bufs[7] = {ws_buf, ws_buf, ws_buf, dense_buf, ws_buf,
                         slab_pool_buf, ws_buf};
  const uint64_t offs[7] = {ws.h_act.off, ws.top_w.off, ws.k1_w2_desc.off,
                            0ULL, ws.v5_w2_scales.off, 0ULL, ws.slot_out.off};
  const uint64_t lens[7] = {ws.h_act.len, ws.top_w.len,
                            static_cast<uint64_t>(count) * 48ULL,
                            dense_buf_bytes, ws.v5_w2_scales.len,
                            slab_pool_bytes, slot_out_len};
  cur_moe_is_v5 = true;
  cur_moe_is_k1_batched = true;
  cur_moe_combine_slots = topk * 8u;
  return Dispatch(kernels.k1_mxfp4_w2_zskip_batch, 8, count, 1, sc, 2, bufs,
                  offs, lens, 7, barrier_after);
}

void DecodeContext::FlushPendingDsaKv() {
  FlushDeferredFreeSlots();
  if (pending_dsa_kv.empty() || !kv_pager || !dsa_hot_kv_host) return;
  if (vk_seq_defer_kv) {
    // Sequential verify-K: defer pager appends until verify_commit so
    // rejected tail positions never reach the pager (page canopy / indexer
    // state stays exact). tok_idx = position index inside the verify window.
    for (auto& p : pending_dsa_kv) {
      p.tok_idx = static_cast<uint32_t>(p.token_pos - vk_seq_pos0);
      vk_pending_dsa_kv.push_back(p);
    }
    pending_dsa_kv.clear();
    return;
  }
  uint8_t fp8[512];
  const uint64_t layer_floats =
      static_cast<uint64_t>(max_hot_kv_tokens) * 256ULL;
  for (const auto& p : pending_dsa_kv) {
    const float* k_ptr = dsa_hot_kv_host +
                         (static_cast<uint64_t>(p.dsa_idx) * 2ULL) * layer_floats +
                         static_cast<uint64_t>(p.slot_pos) * 256ULL;
    const float* v_ptr = dsa_hot_kv_host +
                         (static_cast<uint64_t>(p.dsa_idx) * 2ULL + 1ULL) * layer_floats +
                         static_cast<uint64_t>(p.slot_pos) * 256ULL;
    PackFp8E4M3Kv(k_ptr, v_ptr, fp8);
    kv_pager->AppendTokenKv(static_cast<uint32_t>(p.dsa_idx),
                            static_cast<uint32_t>(p.token_pos), fp8);
  }
  pending_dsa_kv.clear();
}

float* DecodeContext::VkF32(const nc16_buf_slice_t& s) {
  return reinterpret_cast<float*>(vk_ws_host + s.off);
}

int32_t* DecodeContext::VkI32(const nc16_buf_slice_t& s) {
  return reinterpret_cast<int32_t*>(vk_ws_host + s.off);
}

const DecodeContext::V5KsEntry* DecodeContext::FindV5Ksplit(const nc16_dense_lin_desc_t& d) const {
  if (!v5_ks_enabled || !v5_ks_buf || d.codec != NC16_CODEC_BF16_SHIFT_K2) {
    return nullptr;
  }
  auto it = v5_ks_map.find(d.s0_off);
  return (it != v5_ks_map.end()) ? &it->second : nullptr;
}

int DecodeContext::InitV5Ksplit() {
  if (archive_version < 5u || !kernels.tans_bf16_v5_build_ksplit ||
      !kernels.tans_bf16_v5_ksplit || !kernels.tans_bf16_v5_ksplit_combine) {
    return 0;
  }
  if (enable_k1_megakernels && !profile_stages && !kernels.vk_bf16_v5_k4) {
    return 0;
  }
  if (const char* env = std::getenv("NC16_V5_KSPLIT")) {
    if (env[0] == '0' && env[1] == '\0') return 0;
  }

  struct PendingKs {
    nc16_dense_lin_desc_t d;
    uint32_t ks;
    uint64_t off;
    uint64_t len;
  };
  std::vector<PendingKs> list;
  list.reserve(256);
  std::unordered_map<uint64_t, bool> seen;
  uint64_t cur = 0;
  // 6 concurrent partial slots of 16 * 4096 * 4 B = 256 KiB each (1.5 MiB total)
  // Covers all 6 concurrent GDP projections + ks=4*12288 (192 KiB), ks=8*4096 (128 KiB), etc.!
  v5_ks_part_off = 0;
  v5_ks_part_stride = 16ULL * 4096ULL * 4ULL;
  cur = nc16_align_up(6ULL * v5_ks_part_stride, 256ULL);

  auto maybe_add = [&](const nc16_dense_lin_desc_t& d, uint32_t ks) {
    if (d.codec != NC16_CODEC_BF16_SHIFT_K2 || d.n_out == 0 || d.k_in < 256u ||
        d.s0_len == 0 || d.s1_len == 0 || ks <= 1u || d.n_out > 12288u ||
        ks > 16u) {
      return;
    }
    if (static_cast<uint64_t>(ks) * static_cast<uint64_t>(d.n_out) * 4ULL >
        v5_ks_part_stride) {
      return;
    }
    const uint32_t k16 = d.k_in / 16u;
    if (k16 < ks * 2u) return;
    if (seen.find(d.s0_off) != seen.end()) return;
    seen[d.s0_off] = true;
    const uint64_t bytes =
        static_cast<uint64_t>(ks) * static_cast<uint64_t>(d.n_out) * 8ULL;
    list.push_back({d, ks, cur, bytes});
    v5_ks_map[d.s0_off] = {cur, bytes, ks};
    cur = nc16_align_up(cur + bytes, 256ULL);
  };

  for (const auto& b : blocks) {
    if (b.ltype == NC16_BLOCK_MLP) {
      maybe_add(b.mlp_w1, 4u);
      maybe_add(b.mlp_w2, 8u);
    } else if (b.ltype == NC16_BLOCK_LINEAR_ATTN) {
      maybe_add(b.gdp_w_decay, 16u);
      maybe_add(b.gdp_w_beta, 16u);
      maybe_add(b.gdp_wo_gate, 8u);
      maybe_add(b.gdp_wq, 4u);
      maybe_add(b.gdp_wv, 4u);
      maybe_add(b.gdp_wk, 4u);
      maybe_add(b.gdp_wo, 8u);
    } else if (b.ltype == NC16_BLOCK_SHORTCUT_MOE_GDP) {
      maybe_add(b.moe_gate, 16u);
      maybe_add(b.moe_down_proj, 16u);
      maybe_add(b.moe_up_proj, 8u);
      maybe_add(b.shared_w1, 8u);
      maybe_add(b.shared_w2, 8u);
      maybe_add(b.gdp_w_decay, 16u);
      maybe_add(b.gdp_w_beta, 16u);
      maybe_add(b.gdp_wo_gate, 8u);
      maybe_add(b.gdp_wq, 4u);
      maybe_add(b.gdp_wv, 4u);
      maybe_add(b.gdp_wk, 4u);
      maybe_add(b.gdp_wo, 8u);
    } else if (b.ltype == NC16_BLOCK_SHORTCUT_MOE_ATTN) {
      maybe_add(b.moe_gate, 16u);
      maybe_add(b.moe_down_proj, 16u);
      maybe_add(b.moe_up_proj, 8u);
      maybe_add(b.shared_w1, 8u);
      maybe_add(b.shared_w2, 8u);
      maybe_add(b.dsa_wk, 8u);
      maybe_add(b.dsa_wv, 8u);
      maybe_add(b.dsa_wq, 4u);
      maybe_add(b.dsa_wo, 8u);
    }
  }
  if (list.empty()) return 0;

  if (std::getenv("NC16_V5_KSPLIT_TRACE")) {
    std::fprintf(stderr,
                 "[InitV5Ksplit] tensors=%zu total_bytes=%llu (%.3f MiB)\n",
                 list.size(), static_cast<unsigned long long>(cur),
                 static_cast<double>(cur) / (1024.0 * 1024.0));
  }

  const uint64_t total_bytes = nc16_align_up(cur, NC16_PAGE_ALIGN);
  void* dummy_host = nullptr;
  v5_ks_buf = nc16_hal_alloc_buffer(hal, total_bytes, 4096ULL, &dummy_host);
  if (!v5_ks_buf) {
    v5_ks_map.clear();
    return 0;  // Non-fatal fallback to non-ksplit v5_w64
  }

  if (nc16_hal_batch_begin(hal) != 0) {
    nc16_hal_free_buffer(hal, v5_ks_buf);
    v5_ks_buf = nullptr;
    v5_ks_map.clear();
    return -1;
  }
  for (size_t i = 0; i < list.size(); ++i) {
    const auto& p = list[i];
    const uint64_t lut_off = lut_offs[p.d.table_id];
    const uint64_t meta2_len = static_cast<uint64_t>(p.d.n_out) * 8ULL;
    const uint64_t n_grp = (static_cast<uint64_t>(p.d.n_out) + 63ULL) / 64ULL;
    const uint64_t gb_off =
        p.d.s0_off + nc16_align_up(meta2_len, NC16_STREAM_ALIGN);
    const uint64_t gb_len = n_grp * 4ULL;
    const uint64_t stream_words = p.d.s1_len / 4ULL;
    const uint64_t sc[4] = {p.d.n_out, p.d.k_in, stream_words, p.ks};
    void* const bufs[5] = {dense_buf, dense_buf, dense_buf, dense_buf,
                           v5_ks_buf};
    const uint64_t offs[5] = {lut_off, p.d.s0_off, gb_off, p.d.s1_off, p.off};
    const uint64_t lens[5] = {4096ULL, meta2_len, gb_len, p.d.s1_len, p.len};
    const int bar = (i + 1u == list.size()) ? 1 : 0;
    if (Dispatch(kernels.tans_bf16_v5_build_ksplit,
                 static_cast<uint32_t>(n_grp), 1, 1, sc, 4, bufs, offs, lens,
                 5, bar) != 0) {
      nc16_hal_free_buffer(hal, v5_ks_buf);
      v5_ks_buf = nullptr;
      v5_ks_map.clear();
      return -1;
    }
  }
  if (nc16_hal_batch_submit_and_wait(hal) != 0) {
    SetDecodeError(std::string("InitV5Ksplit submit_and_wait failed: ") +
                   nc16_hal_last_error());
    nc16_hal_free_buffer(hal, v5_ks_buf);
    v5_ks_buf = nullptr;
    v5_ks_map.clear();
    return -1;
  }
  v5_ks_enabled = true;
  return 0;
}

int DecodeContext::DispatchV5KsplitStage1Ex(const nc16_dense_lin_desc_t& d,
                             const V5KsEntry& ks, void* part_buf,
                             uint64_t part_off, uint64_t part_len,
                             void* x_buf, uint64_t x_off, uint64_t x_len,
                             uint32_t n_tokens, int barrier_after) {
  const uint64_t lut_off = lut_offs[d.table_id];
  const uint64_t stream_words = d.s1_len / 4ULL;
  const uint32_t shift_mode =
      static_cast<uint32_t>(d.flags & NC16_BFK2_SHIFT_MASK);
  const uint64_t meta2_len = static_cast<uint64_t>(d.n_out) * 8ULL;
  const uint64_t n_grp = (static_cast<uint64_t>(d.n_out) + 63ULL) / 64ULL;
  const uint64_t gb_off =
      d.s0_off + nc16_align_up(meta2_len, NC16_STREAM_ALIGN);
  const uint64_t gb_len = n_grp * 4ULL;
  const uint64_t base_off =
      d.s0_off + nc16_align_up(
                     nc16_align_up(meta2_len, NC16_STREAM_ALIGN) + gb_len,
                     NC16_STREAM_ALIGN);
  const uint64_t base_len =
      (shift_mode == NC16_BFK2_SHIFT_CONST)
          ? 1ULL
          : ((shift_mode == NC16_BFK2_SHIFT_ROW)
                 ? static_cast<uint64_t>(d.n_out)
                 : static_cast<uint64_t>(d.k_in));
  void* const bufs[9] = {x_buf,     dense_buf, dense_buf,
                         v5_ks_buf, dense_buf, dense_buf,
                         dense_buf, dense_buf, part_buf};
  const uint64_t offs[9] = {x_off,  lut_off,  d.s0_off, ks.off,  gb_off,
                            base_off, d.s1_off, d.s2_off, part_off};
  const uint64_t lens[9] = {x_len,    4096ULL,  meta2_len, ks.len,   gb_len,
                            base_len, d.s1_len, d.s2_len,  part_len};
  if (n_tokens == 1u) {
    const uint64_t sc[5] = {d.n_out, d.k_in, stream_words,
                            I32ToU64(static_cast<int32_t>(shift_mode)),
                            base_len};
    return Dispatch(kernels.tans_bf16_v5_ksplit, static_cast<uint32_t>(n_grp),
                    ks.k_split, 1, sc, 5, bufs, offs, lens, 9, barrier_after);
  }
  void* vk_ks_k = nullptr;
  uint32_t kt = 4u;
  if (n_tokens <= 4u && kernels.vk_bf16_v5_ksplit_k4) {
    vk_ks_k = kernels.vk_bf16_v5_ksplit_k4;
    kt = 4u;
  } else if (n_tokens <= 8u && kernels.vk_bf16_v5_ksplit_k8) {
    vk_ks_k = kernels.vk_bf16_v5_ksplit_k8;
    kt = 8u;
  } else if (kernels.vk_bf16_v5_ksplit_k16) {
    vk_ks_k = kernels.vk_bf16_v5_ksplit_k16;
    kt = 16u;
  } else if (kernels.vk_bf16_v5_ksplit_k8) {
    vk_ks_k = kernels.vk_bf16_v5_ksplit_k8;
    kt = 8u;
  } else if (kernels.vk_bf16_v5_ksplit_k4) {
    vk_ks_k = kernels.vk_bf16_v5_ksplit_k4;
    kt = 4u;
  }
  if (!vk_ks_k) {
    SetDecodeError("missing vk_bf16_v5_ksplit_k* kernel");
    return -1;
  }
  const uint32_t gz = (n_tokens + kt - 1u) / kt;
  const uint64_t sc[6] = {d.n_out,
                          d.k_in,
                          n_tokens,
                          stream_words,
                          I32ToU64(static_cast<int32_t>(shift_mode)),
                          base_len};
  return Dispatch(vk_ks_k, static_cast<uint32_t>(n_grp), ks.k_split, gz, sc,
                  6, bufs, offs, lens, 9, barrier_after);
}

int DecodeContext::DispatchV5KsplitStage2Ex(const nc16_dense_lin_desc_t& d,
                             const V5KsEntry& ks, void* part_buf,
                             uint64_t part_off, uint64_t part_len,
                             void* y_buf, uint64_t y_off, uint64_t y_len,
                             uint32_t n_tokens, int32_t add_flag,
                             int barrier_after) {
  const uint64_t n_grp = (static_cast<uint64_t>(d.n_out) + 63ULL) / 64ULL;
  const uint64_t sc[3] = {d.n_out, ks.k_split, I32ToU64(add_flag)};
  void* const bufs[2] = {part_buf, y_buf};
  const uint64_t offs[2] = {part_off, y_off};
  const uint64_t lens[2] = {part_len, y_len};
  return Dispatch(kernels.tans_bf16_v5_ksplit_combine,
                  static_cast<uint32_t>(n_grp), n_tokens, 1, sc, 3, bufs,
                  offs, lens, 2, barrier_after);
}

bool DecodeContext::HasVkV5KsplitKernel() const {
  return kernels.vk_bf16_v5_ksplit_k4 != nullptr ||
         kernels.vk_bf16_v5_ksplit_k8 != nullptr ||
         kernels.vk_bf16_v5_ksplit_k16 != nullptr;
}

int DecodeContext::DispatchV5KsplitStage1(const nc16_dense_lin_desc_t& d,
                           const V5KsEntry& ks, uint32_t part_slot,
                           void* x_buf, uint64_t x_off, uint64_t x_len,
                           int barrier_after) {
  const uint64_t part_off =
      v5_ks_part_off + static_cast<uint64_t>(part_slot) * v5_ks_part_stride;
  const uint64_t part_len =
      static_cast<uint64_t>(ks.k_split) * static_cast<uint64_t>(d.n_out) * 4ULL;
  return DispatchV5KsplitStage1Ex(d, ks, v5_ks_buf, part_off, part_len, x_buf,
                                  x_off, x_len, 1u, barrier_after);
}

int DecodeContext::DispatchV5KsplitStage2(const nc16_dense_lin_desc_t& d,
                           const V5KsEntry& ks, uint32_t part_slot,
                           void* y_buf, uint64_t y_off, uint64_t y_len,
                           int32_t add_flag, int barrier_after) {
  const uint64_t part_off =
      v5_ks_part_off + static_cast<uint64_t>(part_slot) * v5_ks_part_stride;
  const uint64_t part_len =
      static_cast<uint64_t>(ks.k_split) * static_cast<uint64_t>(d.n_out) * 4ULL;
  return DispatchV5KsplitStage2Ex(d, ks, v5_ks_buf, part_off, part_len, y_buf,
                                  y_off, y_len, 1u, add_flag, barrier_after);
}

bool ParseW2SubIdx(const char* name, int32_t* out_sub_idx) {
  if (std::strncmp(name, "layers.", 7) != 0) return false;
  char* endp = nullptr;
  long sub = std::strtol(name + 7, &endp, 10);
  if (!endp || *endp != '.' || sub < 0 || sub >= 128) return false;
  const char* rest = endp + 1;
  if (std::strcmp(rest, "ffn.ffn.w2.weight") == 0 ||
      std::strcmp(rest, "shared_experts.w2.weight") == 0) {
    *out_sub_idx = static_cast<int32_t>(sub);
    return true;
  }
  return false;
}

uint64_t ComputeK1AuxLayout(const std::vector<nc16_block_desc_t>& blocks,
                            std::vector<BlockK1Meta>* out_meta,
                            bool tap_capture,
                            uint64_t* out_tail_start) {
  uint64_t cur = 0;
  auto alloc_aux = [&](uint64_t len) -> uint64_t {
    uint64_t off = cur;
    cur = nc16_align_up(cur + len, 256ULL);
    return off;
  };
  if (out_meta) out_meta->assign(blocks.size(), BlockK1Meta{});

  auto add_ks = [&](const nc16_dense_lin_desc_t& d, uint32_t ks,
                    K1KsplitEntry* ke) {
    if ((d.codec != NC16_CODEC_BF16_SHIFT_K2 &&
         d.codec != NC16_CODEC_BF16_SHK2_4W) ||
        d.s1_len == 0 || ks == 0)
      return;
    uint64_t td_off = 0;
    if (d.codec == NC16_CODEC_BF16_SHK2_4W) {
      td_off = alloc_aux(64ULL);
    }
    const uint64_t len = static_cast<uint64_t>(ks) * d.n_out * 8ULL;
    const uint64_t off = alloc_aux(len);
    if (ke) {
      ke->ks = ks;
      ke->tdesc_off = td_off;
      ke->chk_off = off;
      ke->chk_len = len;
      ke->valid = true;
    }
  };

  auto env_ks = [](const char* name, uint32_t def_v, uint32_t max_v) -> uint32_t {
    if (const char* env = std::getenv(name)) {
      int v = std::atoi(env);
      if (v >= 1 && v <= static_cast<int>(max_v)) return static_cast<uint32_t>(v);
    }
    return def_v;
  };
  const uint32_t v7_mlp_w1_ks = env_ks("NC16_V7_MLP_W1_KS", 4u, 16u);
  const uint32_t v7_gdp_multi_ks = env_ks("NC16_V7_GDP_MULTI_KS", 4u, 12u);
  const uint32_t v7_gdp_wo_ks = env_ks("NC16_V7_GDP_WO_KS", 4u, 12u);
  const uint32_t v7_dsa_multi_ks = env_ks("NC16_V7_DSA_MULTI_KS", 4u, 12u);
  const uint32_t v7_dsa_wo_ks = env_ks("NC16_V7_DSA_WO_KS", 4u, 12u);
  const uint32_t v7_shared_w1_ks = env_ks("NC16_V7_SHARED_W1_KS", 4u, 12u);
  const uint32_t v7_step_a_ks = env_ks("NC16_V7_STEP_A_KS", 16u, 24u);
  const uint32_t v7_moe_up_ks = env_ks("NC16_V7_MOE_UP_KS", 4u, 8u);

  for (size_t i = 0; i < blocks.size(); ++i) {
    const auto& b = blocks[i];
    BlockK1Meta* km = out_meta ? &(*out_meta)[i] : nullptr;
    if (b.ltype == NC16_BLOCK_MLP) {
      const bool is_v6_p = (b.mlp_w1.codec == NC16_CODEC_BF16_SHK2_4W);
      const bool is_v7_p =
          is_v6_p && ((b.mlp_w1.flags & NC16_TD_FLAG_V7_SHK2_B128) != 0);
      const uint32_t w1_ks = is_v7_p ? v7_mlp_w1_ks : (is_v6_p ? 2u : 4u);
      add_ks(b.mlp_w1, w1_ks, km ? &km->mlp_w1_ks : nullptr);
      add_ks(b.mlp_w2, 8u, km ? &km->mlp_w2_ks : nullptr);
    } else if (b.ltype == NC16_BLOCK_LINEAR_ATTN ||
               b.ltype == NC16_BLOCK_SHORTCUT_MOE_GDP) {
      const bool is_v5_g = (b.gdp_wo_gate.codec == NC16_CODEC_BF16_SHIFT_K2);
      const bool is_v6_g = (b.gdp_wo_gate.codec == NC16_CODEC_BF16_SHK2_4W);
      const bool is_v7_g =
          is_v6_g && ((b.gdp_wo_gate.flags & NC16_TD_FLAG_V7_SHK2_B128) != 0);
      if ((is_v5_g || is_v6_g) && b.gdp_wo_gate.s1_len > 0) {
        const uint64_t td_len =
            6ULL * (is_v6_g ? 16ULL : 12ULL) * sizeof(int32_t);
        const uint64_t td_off = alloc_aux(td_len);
        const uint32_t tot_rows = b.gdp_wo_gate.n_out + b.gdp_wv.n_out +
                                  b.gdp_wk.n_out + b.gdp_wq.n_out +
                                  b.gdp_w_beta.n_out + b.gdp_w_decay.n_out;
        const uint32_t m_ks = is_v7_g ? v7_gdp_multi_ks : 1u;
        const uint64_t c_len =
            (m_ks > 1u)
                ? (static_cast<uint64_t>(m_ks) *
                   static_cast<uint64_t>(tot_rows) * 8ULL)
                : 0ULL;
        const uint64_t c_off = (c_len > 0ULL) ? alloc_aux(c_len) : 0ULL;
        if (km) {
          km->gdp_multi.n_tensors = 6u;
          km->gdp_multi.k_in = b.gdp_wo_gate.k_in;
          km->gdp_multi.tot_y = 18584u;  // padded beta (+128) -> all 6 256B-aligned
          km->gdp_multi.tot_rows = tot_rows;
          km->gdp_multi.ks = m_ks;
          km->gdp_multi.table_id = b.gdp_wo_gate.table_id;
          km->gdp_multi.tdesc_off = td_off;
          km->gdp_multi.tdesc_len = td_len;
          km->gdp_multi.chk_off = c_off;
          km->gdp_multi.chk_len = c_len;
          km->gdp_multi.is_v6 = is_v6_g && !is_v7_g;
          km->gdp_multi.is_v7 = is_v7_g;
          km->gdp_multi.valid = true;
        }
      }
      const uint32_t gdp_wo_ks = is_v7_g ? v7_gdp_wo_ks : (is_v6_g ? 5u : 8u);
      add_ks(b.gdp_wo, gdp_wo_ks, km ? &km->gdp_wo_ks : nullptr);
    } else if (b.ltype == NC16_BLOCK_SHORTCUT_MOE_ATTN) {
      const bool is_v5_d = (b.dsa_wq.codec == NC16_CODEC_BF16_SHIFT_K2);
      const bool is_v6_d = (b.dsa_wq.codec == NC16_CODEC_BF16_SHK2_4W);
      const bool is_v7_d =
          is_v6_d && ((b.dsa_wq.flags & NC16_TD_FLAG_V7_SHK2_B128) != 0);
      if ((is_v5_d || is_v6_d) && b.dsa_wq.s1_len > 0) {
        const uint64_t td_len =
            3ULL * (is_v6_d ? 16ULL : 12ULL) * sizeof(int32_t);
        const uint64_t td_off = alloc_aux(td_len);
        const uint32_t tot_rows =
            b.dsa_wq.n_out + b.dsa_wk.n_out + b.dsa_wv.n_out;
        const uint32_t m_ks = is_v7_d ? v7_dsa_multi_ks : (is_v6_d ? 5u : 8u);
        const uint64_t c_len =
            static_cast<uint64_t>(m_ks) * static_cast<uint64_t>(tot_rows) * 8ULL;
        const uint64_t c_off = alloc_aux(c_len);
        if (km) {
          km->dsa_multi.n_tensors = 3u;
          km->dsa_multi.k_in = b.dsa_wq.k_in;
          km->dsa_multi.tot_y = 4608u;  // 4096 + 256 + 256 -> all 3 256B-aligned
          km->dsa_multi.tot_rows = tot_rows;
          km->dsa_multi.ks = m_ks;
          km->dsa_multi.table_id = b.dsa_wq.table_id;
          km->dsa_multi.tdesc_off = td_off;
          km->dsa_multi.tdesc_len = td_len;
          km->dsa_multi.chk_off = c_off;
          km->dsa_multi.chk_len = c_len;
          km->dsa_multi.is_v6 = is_v6_d && !is_v7_d;
          km->dsa_multi.is_v7 = is_v7_d;
          km->dsa_multi.valid = true;
        }
      }
      const uint32_t dsa_wo_ks = is_v7_d ? v7_dsa_wo_ks : (is_v6_d ? 5u : 4u);
      add_ks(b.dsa_wo, dsa_wo_ks, km ? &km->dsa_wo_ks : nullptr);
    }

    if (b.ltype == NC16_BLOCK_SHORTCUT_MOE_GDP ||
        b.ltype == NC16_BLOCK_SHORTCUT_MOE_ATTN) {
      const bool is_v6_m = (b.shared_w1.codec == NC16_CODEC_BF16_SHK2_4W);
      const bool is_v7_m =
          is_v6_m && ((b.shared_w1.flags & NC16_TD_FLAG_V7_SHK2_B128) != 0);
      add_ks(b.shared_w1, is_v7_m ? v7_shared_w1_ks : (is_v6_m ? 5u : 4u),
             km ? &km->shared_w1_ks : nullptr);
      add_ks(b.shared_w2, 8u, km ? &km->shared_w2_ks : nullptr);
      add_ks(b.moe_gate, is_v7_m ? v7_step_a_ks : (is_v6_m ? 20u : 16u),
             km ? &km->moe_gate_ks : nullptr);
      add_ks(b.moe_down_proj, is_v7_m ? v7_step_a_ks : (is_v6_m ? 20u : 16u),
             km ? &km->moe_down_ks : nullptr);
      add_ks(b.moe_up_proj, is_v7_m ? v7_moe_up_ks : 4u,
             km ? &km->moe_up_ks : nullptr);
    }
  }
  if (out_tail_start) *out_tail_start = cur;
  // Reserve ~0.86 MiB at end of k1_aux_buf for 1-CB GPU router & resident desc table
  // (exact offsets populated in nc16_decode_init_k1_fast_path!)
  (void)alloc_aux(28ULL * 512ULL * sizeof(int32_t));
  (void)alloc_aux(static_cast<uint64_t>(DecodeContext::kGpuSlotDescMaxSlots) *
                  44ULL * sizeof(int32_t));
  (void)alloc_aux(32ULL);
  (void)alloc_aux(9216ULL * sizeof(float));
  (void)alloc_aux(28ULL * 16ULL * sizeof(int32_t));
  (void)alloc_aux(28ULL * 768ULL * sizeof(float));
  (void)alloc_aux(1024ULL * sizeof(int32_t));  // gpu_v7_ctrl0_off
  (void)alloc_aux(1024ULL * sizeof(int32_t));  // gpu_v7_ctrl1_off
  if (tap_capture) {
    // 0-FLOP tap capture area: [5][3072] f32 x_norm slots + [8] i32 meta
    // + [28][16] i32 router mirror + [16][5][3072] f32 verify_k per-pos taps.
    (void)alloc_aux(5ULL * 3072ULL * sizeof(float));
    (void)alloc_aux(8ULL * sizeof(int32_t));
    (void)alloc_aux(28ULL * 16ULL * sizeof(int32_t));
    (void)alloc_aux(16ULL * 5ULL * 3072ULL * sizeof(float));
  }
  return nc16_align_up(std::max<uint64_t>(cur, 4096ULL), NC16_PAGE_ALIGN);
}

bool FillMultiTdesc(const nc16_dense_lin_desc_t* const* descs,
                    const uint32_t* y_offs, uint32_t n_t, uint8_t* aux_host,
                    K1MultiDesc* md) {
  if (!md || !md->valid) return true;
  int32_t* td = reinterpret_cast<int32_t*>(aux_host + md->tdesc_off);
  uint32_t g_cur = 0;
  uint32_t r_cur = 0;
  const uint32_t tid0 = descs[0]->table_id;
  for (uint32_t t = 0; t < n_t; ++t) {
    const auto& d = *descs[t];
    if (d.codec != NC16_CODEC_BF16_SHIFT_K2 || d.table_id != tid0 ||
        d.s1_len == 0) {
      md->valid = false;
      return false;
    }
    const uint32_t ng = (d.n_out + 63u) / 64u;
    const uint32_t sm = static_cast<uint32_t>(d.flags & NC16_BFK2_SHIFT_MASK);
    const uint64_t m2_len = static_cast<uint64_t>(d.n_out) * 8ULL;
    const uint64_t gb_off = d.s0_off + nc16_align_up(m2_len, NC16_STREAM_ALIGN);
    const uint64_t gb_len = static_cast<uint64_t>(ng) * 4ULL;
    const uint64_t ba_off =
        d.s0_off + nc16_align_up(nc16_align_up(m2_len, NC16_STREAM_ALIGN) + gb_len,
                                 NC16_STREAM_ALIGN);
    if ((d.s0_off & 63ULL) || (gb_off & 63ULL) || (ba_off & 63ULL) ||
        (d.s1_off & 63ULL) || (d.s2_off & 63ULL)) {
      md->valid = false;
      return false;
    }
    int32_t* e = td + static_cast<size_t>(t) * 12u;
    e[0] = static_cast<int32_t>(g_cur);
    e[1] = static_cast<int32_t>(g_cur + ng);
    e[2] = static_cast<int32_t>(d.n_out);
    e[3] = static_cast<int32_t>(y_offs[t]);
    e[4] = static_cast<int32_t>(sm);
    e[5] = static_cast<int32_t>(d.s1_len / 4ULL);
    e[6] = static_cast<int32_t>(d.s0_off >> 6);
    e[7] = static_cast<int32_t>(gb_off >> 6);
    e[8] = static_cast<int32_t>(ba_off >> 6);
    e[9] = static_cast<int32_t>(d.s1_off >> 6);
    e[10] = static_cast<int32_t>(d.s2_off >> 6);
    e[11] = static_cast<int32_t>(r_cur);
    g_cur += ng;
    r_cur += d.n_out;
  }
  md->tot_grps = g_cur;
  md->tot_rows = r_cur;
  return true;
}

bool FillShk2Tdesc(const nc16_dense_lin_desc_t* const* descs,
                   const uint32_t* y_offs, uint32_t n_t,
                   const uint64_t* lut_offs, const uint8_t* lut_valid,
                   uint8_t* aux_host, uint64_t tdesc_off,
                   uint32_t* out_tot_grps, uint32_t* out_tot_rows) {
  int32_t* td = reinterpret_cast<int32_t*>(aux_host + tdesc_off);
  uint32_t g_cur = 0;
  uint32_t r_cur = 0;
  for (uint32_t t = 0; t < n_t; ++t) {
    const auto& d = *descs[t];
    if (d.codec != NC16_CODEC_BF16_SHK2_4W || d.s1_len == 0 ||
        d.table_id >= NC16_DECODE_MAX_TABLES || !lut_valid[d.table_id]) {
      return false;
    }
    const bool is_v7_t = (d.flags & NC16_TD_FLAG_V7_SHK2_B128) != 0;
    const uint32_t ng = is_v7_t ? ((d.n_out + 31u) / 32u) : ((d.n_out + 63u) / 64u);
    const uint32_t sm = static_cast<uint32_t>(d.flags & NC16_BFK2_SHIFT_MASK);
    const uint64_t ist_off = d.s0_off;
    const uint64_t ist_len = static_cast<uint64_t>(d.n_out) * 6ULL;
    const uint64_t orow_off = ist_off + nc16_align_up(ist_len, NC16_STREAM_ALIGN);
    const uint64_t orow_len = static_cast<uint64_t>(d.n_out) * 4ULL;
    const uint64_t gb_off = orow_off + nc16_align_up(orow_len, NC16_STREAM_ALIGN);
    const uint64_t gb_len = static_cast<uint64_t>(is_v7_t ? (ng + 1u) : ng) * 4ULL;
    const uint64_t ba_off = gb_off + nc16_align_up(gb_len, NC16_STREAM_ALIGN);
    const uint64_t lo = lut_offs[d.table_id];
    if ((ist_off & 63ULL) || (orow_off & 63ULL) || (gb_off & 63ULL) ||
        (ba_off & 63ULL) || (d.s1_off & 63ULL) || (d.s2_off & 63ULL) ||
        (lo & 63ULL)) {
      return false;
    }
    int32_t* e = td + static_cast<size_t>(t) * 16u;
    e[0] = static_cast<int32_t>(g_cur);
    e[1] = static_cast<int32_t>(g_cur + ng);
    e[2] = static_cast<int32_t>(d.n_out);
    e[3] = static_cast<int32_t>(y_offs[t]);
    e[4] = static_cast<int32_t>(sm);
    e[5] = static_cast<int32_t>(d.s1_len / 4ULL);
    e[6] = static_cast<int32_t>(ist_off >> 6);
    e[7] = static_cast<int32_t>(orow_off >> 6);
    e[8] = static_cast<int32_t>(gb_off >> 6);
    e[9] = static_cast<int32_t>(ba_off >> 6);
    e[10] = static_cast<int32_t>(d.s1_off >> 6);
    e[11] = static_cast<int32_t>(d.s2_off >> 6);
    e[12] = static_cast<int32_t>(r_cur);
    e[13] = static_cast<int32_t>(lo >> 6);
    e[14] = 0;
    e[15] = 0;
    g_cur += ng;
    r_cur += d.n_out;
  }
  if (out_tot_grps) *out_tot_grps = g_cur;
  if (out_tot_rows) *out_tot_rows = r_cur;
  return true;
}

bool DecodeV5Bf16TensorFromFd(int fd, const nc16_tensor_desc_t& td,
                              const std::vector<std::vector<uint32_t>>& luts,
                              uint16_t* dst_bf16) {
  if (td.codec != NC16_CODEC_BF16_SHIFT_K2 ||
      td.table_id >= NC16_DECODE_MAX_TABLES || luts[td.table_id].empty()) {
    return false;
  }
  const uint64_t s2_off = nc16_tensor_stream2_off(&td);
  const uint64_t packed_len = s2_off + td.stream2_bytes;
  std::vector<uint8_t> payload(packed_len);
  if (!ReadFullFd(fd, payload.data(), packed_len, td.file_offset)) return false;

  const uint32_t N = td.shape[0];
  const uint32_t K = td.shape[1];
  const uint32_t shift_mode = td.flags & NC16_BFK2_SHIFT_MASK;
  const uint64_t meta2_len = static_cast<uint64_t>(N) * 8ULL;
  const uint32_t n_grp = (N + 63u) / 64u;
  const uint64_t gb_off = nc16_align_up(meta2_len, NC16_STREAM_ALIGN);
  const uint64_t base_off = nc16_align_up(
      gb_off + static_cast<uint64_t>(n_grp) * 4ULL, NC16_STREAM_ALIGN);

  tans_bf16_v5_table_t tbl = {};
  std::memcpy(tbl.lut, luts[td.table_id].data(), 4096u);
  const uint32_t* row_meta2 = reinterpret_cast<const uint32_t*>(payload.data());
  const uint32_t* grp_base =
      reinterpret_cast<const uint32_t*>(payload.data() + gb_off);
  const uint8_t* base_sorted = payload.data() + base_off;
  const uint32_t* stream =
      reinterpret_cast<const uint32_t*>(payload.data() + td.stream1_off);
  const uint32_t* sm6 = reinterpret_cast<const uint32_t*>(payload.data() + s2_off);
  return tans_decode_bf16_v5(&tbl, N, K, static_cast<int>(shift_mode),
                             base_sorted, row_meta2, grp_base, stream,
                             td.stream1_bytes / 4u, sm6, dst_bf16) == 0;
}

void ComputeOptimalRowBase(const uint16_t* w_bf16, uint32_t N, uint32_t K,
                           uint8_t* base_out) {
  // Exact p65 per-row exponent base (matches pack_nc16.py compute_bfk2_base):
  // places ~99.98% of weights in de in [-12..+3] so SHK2_4W ESC rate < 0.02%!
  const uint32_t target_rank = (K * 65u) / 100u;
  for (uint32_t r = 0; r < N; ++r) {
    uint32_t hist[256] = {};
    const uint16_t* row = w_bf16 + static_cast<size_t>(r) * K;
    for (uint32_t c = 0; c < K; ++c) {
      hist[(row[c] >> 7) & 0xFFu]++;
    }
    uint32_t acc = 0;
    uint8_t b = 127;
    for (uint32_t e = 0; e < 256u; ++e) {
      acc += hist[e];
      if (acc > target_rank) {
        b = static_cast<uint8_t>(e);
        break;
      }
    }
    base_out[r] = b;
  }
}

}  // namespace nc16_decode_internal
#pragma GCC visibility pop

using namespace nc16_decode_internal;

extern "C" {

int nc16_k1_ensure_zskip_file_from_nc16(const char* nc16_path,
                                        const char* zskip_cache_path,
                                        uint64_t* out_total_hal_bytes) {
  g_decode_error.clear();
  if (!nc16_path || !nc16_path[0] || !zskip_cache_path || !zskip_cache_path[0]) {
    SetDecodeError("nc16_k1_ensure_zskip_file_from_nc16: invalid args");
    return -1;
  }
  int fd = ::open(nc16_path, O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    SetDecodeError(std::string("failed to open .nc16: ") + nc16_path);
    return -1;
  }
  nc16_global_header_t gh = {};
  if (!ReadFullFd(fd, &gh, sizeof(gh), 0) ||
      std::memcmp(gh.magic, NC16_MAGIC_BYTES, 8) != 0) {
    ::close(fd);
    SetDecodeError("bad .nc16 global header while building k1zskip");
    return -1;
  }
  std::vector<nc16_tensor_desc_t> dtoc(gh.dense_toc_count);
  if (gh.dense_toc_count == 0 ||
      !ReadFullFd(fd, dtoc.data(),
                  static_cast<uint64_t>(gh.dense_toc_count) *
                      sizeof(nc16_tensor_desc_t),
                  gh.dense_toc_offset)) {
    ::close(fd);
    SetDecodeError("failed reading dense_toc for k1zskip");
    return -1;
  }

  struct W2Job {
    int32_t sub_idx;
    nc16_tensor_desc_t td;
  };
  std::vector<W2Job> jobs;
  for (const auto& td : dtoc) {
    int32_t sub = -1;
    if (!ParseW2SubIdx(td.name, &sub)) continue;
    if (td.codec != NC16_CODEC_BF16_SHIFT_K2) continue;
    if ((td.flags & NC16_BFK2_SHIFT_MASK) != NC16_BFK2_SHIFT_COL) continue;
    if (td.shape[0] != 3072u) continue;
    jobs.push_back({sub, td});
  }
  std::sort(jobs.begin(), jobs.end(), [](const W2Job& a, const W2Job& b) {
    return a.sub_idx < b.sub_idx;
  });
  if (jobs.empty()) {
    ::close(fd);
    if (out_total_hal_bytes) *out_total_hal_bytes = 0;
    return 0;
  }

  // Compute deterministic FNV-1a 64-bit fingerprint over all 32 w2 descriptors
  uint64_t crc_acc = 1469598103934665603ULL;
  auto mix64 = [&](uint64_t v) {
    crc_acc ^= v;
    crc_acc *= 1099511628211ULL;
  };
  for (const auto& j : jobs) {
    mix64(static_cast<uint64_t>(j.sub_idx));
    mix64(j.td.shape[0]);
    mix64(j.td.shape[1]);
    mix64(j.td.crc32);
    mix64(j.td.table_id);
  }

  // Fast path: reuse validated on-disk .k1zskip cache!
  {
    int cfd = ::open(zskip_cache_path, O_RDONLY | O_CLOEXEC);
    if (cfd >= 0) {
      K1ZskipFileHeader hdr = {};
      bool ok = ReadFullFd(cfd, &hdr, sizeof(hdr), 0) &&
                std::memcmp(hdr.magic, "NC16K1Z1", 8) == 0 &&
                hdr.version == 1u && hdr.n_tensors == jobs.size() &&
                hdr.combined_crc == crc_acc && hdr.total_hal_bytes > 0;
      ::close(cfd);
      if (ok) {
        ::close(fd);
        if (out_total_hal_bytes) *out_total_hal_bytes = hdr.total_hal_bytes;
        return 0;
      }
    }
  }

  // Load all tANS LUTs from .nc16
  std::vector<std::vector<uint32_t>> luts(NC16_DECODE_MAX_TABLES);
  {
    std::vector<uint8_t> tbl_blob(gh.tans_tables_bytes);
    if (!ReadFullFd(fd, tbl_blob.data(), gh.tans_tables_bytes,
                    gh.tans_tables_offset)) {
      ::close(fd);
      SetDecodeError("failed reading tans_tables for k1zskip");
      return -1;
    }
    uint64_t pos = 0;
    for (uint32_t i = 0; i < gh.tans_tables_count; ++i) {
      if (pos + sizeof(nc16_tans_table_hdr_t) > tbl_blob.size()) break;
      nc16_tans_table_hdr_t th = {};
      std::memcpy(&th, tbl_blob.data() + pos, sizeof(th));
      if (th.table_id < NC16_DECODE_MAX_TABLES && th.dtable_bytes == 4096u) {
        luts[th.table_id].resize(1024u);
        std::memcpy(luts[th.table_id].data(), tbl_blob.data() + pos + sizeof(th),
                    4096u);
      }
      pos += nc16_align_up(sizeof(th) + th.dtable_bytes, NC16_STREAM_ALIGN);
    }
  }

  // Repack each w2 tensor into compact memory buffers (parallel across CPU cores!)
  struct RepackedW2 {
    int32_t sub_idx = -1;
    uint32_t k_in = 0;
    uint32_t table_id = 0;
    uint32_t orig_crc32 = 0;
    std::vector<uint32_t> col_off;
    std::vector<uint8_t> base_col;
    std::vector<uint32_t> stream;
    std::vector<uint32_t> sm6;
    int rc = 0;
  };
  const size_t n_jobs = jobs.size();
  std::vector<RepackedW2> out(n_jobs);

  uint32_t n_threads = std::thread::hardware_concurrency();
  if (n_threads == 0) n_threads = 8;
  if (n_threads > 8) n_threads = 8;  // Bound peak tmp RAM (< 200 MiB)

  std::atomic<size_t> next_job{0};
  std::vector<std::thread> workers;
  workers.reserve(n_threads);
  for (uint32_t tid = 0; tid < n_threads; ++tid) {
    workers.emplace_back([&]() {
      for (;;) {
        const size_t ji = next_job.fetch_add(1);
        if (ji >= n_jobs) break;
        const auto& j = jobs[ji];
        auto& dst = out[ji];
        dst.sub_idx = j.sub_idx;
        dst.k_in = j.td.shape[1];
        dst.table_id = j.td.table_id;
        dst.orig_crc32 = j.td.crc32;
        if (j.td.table_id >= NC16_DECODE_MAX_TABLES ||
            luts[j.td.table_id].empty()) {
          dst.rc = -10;
          continue;
        }
        const uint64_t s2_off = nc16_tensor_stream2_off(&j.td);
        const uint64_t packed_len = s2_off + j.td.stream2_bytes;
        std::vector<uint8_t> payload(packed_len);
        if (!ReadFullFd(fd, payload.data(), packed_len, j.td.file_offset)) {
          dst.rc = -11;
          continue;
        }
        const uint32_t N = j.td.shape[0];
        const uint32_t K = j.td.shape[1];
        const uint64_t meta2_len = static_cast<uint64_t>(N) * 8ULL;
        const uint32_t n_grp = (N + 63u) / 64u;
        const uint64_t gb_off = nc16_align_up(meta2_len, NC16_STREAM_ALIGN);
        const uint64_t base_off =
            nc16_align_up(gb_off + static_cast<uint64_t>(n_grp) * 4ULL,
                          NC16_STREAM_ALIGN);
        const uint32_t* row_meta2 =
            reinterpret_cast<const uint32_t*>(payload.data());
        const uint32_t* grp_base =
            reinterpret_cast<const uint32_t*>(payload.data() + gb_off);
        const uint8_t* base_col_ptr = payload.data() + base_off;
        const uint32_t* src_stream =
            reinterpret_cast<const uint32_t*>(payload.data() + j.td.stream1_off);
        const size_t src_words = j.td.stream1_bytes / 4u;
        const uint32_t* src_sm6 =
            reinterpret_cast<const uint32_t*>(payload.data() + s2_off);

        dst.base_col.assign(base_col_ptr, base_col_ptr + K);
        dst.col_off.resize(static_cast<size_t>(3u) * K);
        const size_t cap_w = nc16_k1_zskip_stream_bound(K);
        dst.stream.resize(cap_w);
        dst.sm6.resize(static_cast<size_t>(K) * 3u * 3u * 64u);
        size_t actual_w = 0;
        dst.rc = nc16_k1_repack_shift_col_zskip(
            luts[j.td.table_id].data(), N, K, base_col_ptr, row_meta2, grp_base,
            src_stream, src_words, src_sm6, dst.col_off.data(),
            dst.stream.data(), cap_w, &actual_w, dst.sm6.data());
        if (dst.rc == 0) {
          dst.stream.resize(actual_w);
          dst.stream.shrink_to_fit();
        }
      }
    });
  }
  for (auto& w : workers) w.join();
  ::close(fd);

  for (size_t i = 0; i < n_jobs; ++i) {
    if (out[i].rc != 0) {
      SetDecodeError("nc16_k1_repack_shift_col_zskip failed sub=" +
                     std::to_string(out[i].sub_idx) + " rc=" +
                     std::to_string(out[i].rc));
      return -1;
    }
  }

  // Compute packed HAL buffer layout (64B-aligned arrays!)
  std::vector<K1ZskipTensorEntry> entries(n_jobs);
  uint64_t cur = 0;
  auto alloc_z = [&](uint64_t len) -> uint64_t {
    uint64_t off = cur;
    cur = nc16_align_up(cur + len, NC16_STREAM_ALIGN);
    return off;
  };
  for (size_t i = 0; i < n_jobs; ++i) {
    auto& e = entries[i];
    e.sub_idx = out[i].sub_idx;
    e.k_in = out[i].k_in;
    e.table_id = out[i].table_id;
    e.orig_crc32 = out[i].orig_crc32;
    e.col_off_len = out[i].col_off.size() * sizeof(uint32_t);
    e.col_off_off = alloc_z(e.col_off_len);
    e.base_col_len = out[i].base_col.size();
    e.base_col_off = alloc_z(e.base_col_len);
    e.stream_len = out[i].stream.size() * sizeof(uint32_t);
    e.stream_off = alloc_z(e.stream_len);
    e.sm6_len = out[i].sm6.size() * sizeof(uint32_t);
    e.sm6_off = alloc_z(e.sm6_len);
  }
  const uint64_t total_hal = nc16_align_up(cur, NC16_PAGE_ALIGN);

  // Save atomically: [64B header][entries][4K-aligned packed HAL image]
  const uint64_t data_base_off = nc16_align_up(
      sizeof(K1ZskipFileHeader) + n_jobs * sizeof(K1ZskipTensorEntry),
      NC16_PAGE_ALIGN);
  const std::string tmp_path = std::string(zskip_cache_path) + ".tmp";
  int ofd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC,
                   0644);
  if (ofd < 0) {
    SetDecodeError(std::string("failed creating k1zskip file: ") + tmp_path);
    return -1;
  }
  K1ZskipFileHeader hdr = {};
  std::memcpy(hdr.magic, "NC16K1Z1", 8);
  hdr.version = 1u;
  hdr.n_tensors = static_cast<uint32_t>(n_jobs);
  hdr.combined_crc = crc_acc;
  hdr.total_hal_bytes = total_hal;
  bool ok = WriteFullFd(ofd, &hdr, sizeof(hdr), 0) &&
            WriteFullFd(ofd, entries.data(),
                        n_jobs * sizeof(K1ZskipTensorEntry), sizeof(hdr));
  for (size_t i = 0; i < n_jobs && ok; ++i) {
    const auto& e = entries[i];
    ok = ok && WriteFullFd(ofd, out[i].col_off.data(), e.col_off_len,
                           data_base_off + e.col_off_off);
    ok = ok && WriteFullFd(ofd, out[i].base_col.data(), e.base_col_len,
                           data_base_off + e.base_col_off);
    ok = ok && WriteFullFd(ofd, out[i].stream.data(), e.stream_len,
                           data_base_off + e.stream_off);
    ok = ok && WriteFullFd(ofd, out[i].sm6.data(), e.sm6_len,
                           data_base_off + e.sm6_off);
  }
  if (ok) {
    // Ensure file extends to data_base_off + total_hal so sequential ReadFullFd works!
    ok = (::ftruncate(ofd, static_cast<off_t>(data_base_off + total_hal)) == 0);
  }
  ::close(ofd);
  if (!ok) {
    ::unlink(tmp_path.c_str());
    SetDecodeError("failed writing k1zskip cache file");
    return -1;
  }
  if (::rename(tmp_path.c_str(), zskip_cache_path) != 0) {
    ::unlink(tmp_path.c_str());
    SetDecodeError("failed renaming k1zskip.tmp");
    return -1;
  }
  if (out_total_hal_bytes) *out_total_hal_bytes = total_hal;
  return 0;
}

int nc16_decode_estimate_k1_bytes(void* ctx, const char* zskip_cache_path,
                                  uint64_t* out_aux_bytes,
                                  uint64_t* out_zskip_bytes) {
  g_decode_error.clear();
  if (!ctx) {
    SetDecodeError("nc16_decode_estimate_k1_bytes: null ctx");
    return -1;
  }
  auto* c = static_cast<DecodeContext*>(ctx);
  if (out_aux_bytes) {
    *out_aux_bytes = ComputeK1AuxLayout(c->blocks, nullptr,
                                        c->tap_capture_enabled);
  }
  if (out_zskip_bytes) {
    *out_zskip_bytes = 0;
    if (zskip_cache_path && zskip_cache_path[0]) {
      int fd = ::open(zskip_cache_path, O_RDONLY | O_CLOEXEC);
      if (fd >= 0) {
        K1ZskipFileHeader hdr = {};
        if (ReadFullFd(fd, &hdr, sizeof(hdr), 0) &&
            std::memcmp(hdr.magic, "NC16K1Z1", 8) == 0 && hdr.version == 1u) {
          *out_zskip_bytes = hdr.total_hal_bytes;
        }
        ::close(fd);
      }
    }
  }
  return 0;
}

int nc16_decode_init_k1_fast_path(void* ctx, void* k1_aux_buf,
                                  void* k1_aux_host, uint64_t k1_aux_bytes,
                                  void* k1_zskip_buf, void* k1_zskip_host,
                                  uint64_t k1_zskip_bytes,
                                  const char* zskip_cache_path) {
  g_decode_error.clear();
  if (!ctx || !k1_aux_buf || !k1_aux_host) {
    SetDecodeError("nc16_decode_init_k1_fast_path: invalid args");
    return -1;
  }
  auto* c = static_cast<DecodeContext*>(ctx);
  uint64_t tail = 0;
  const uint64_t need_aux = ComputeK1AuxLayout(
      c->blocks, &c->k1_blocks, c->tap_capture_enabled, &tail);
  if (k1_aux_bytes < need_aux) {
    SetDecodeError("k1_aux_buf too small: need " + std::to_string(need_aux) +
                   " B, got " + std::to_string(k1_aux_bytes));
    return -1;
  }
  uint8_t* aux = static_cast<uint8_t*>(k1_aux_host);
  std::memset(aux, 0, need_aux);

  // 1. Build multi-tensor tdesc tables & collect parallel K-split checkpoint jobs
  struct KsJob {
    nc16_dense_lin_desc_t desc;
    uint32_t ks;
    uint64_t chk_off;
    uint32_t row_off;
    uint32_t tot_rows;
  };
  std::vector<KsJob> ks_jobs;
  ks_jobs.reserve(450);

  auto push_single = [&](const nc16_dense_lin_desc_t& d,
                         K1KsplitEntry& ke) {
    if (!ke.valid) return;
    if (d.codec == NC16_CODEC_BF16_SHK2_4W) {
      const nc16_dense_lin_desc_t* dp[1] = {&d};
      const uint32_t y0[1] = {0u};
      if (!FillShk2Tdesc(dp, y0, 1u, c->lut_offs, c->lut_valid, aux,
                         ke.tdesc_off, nullptr, nullptr)) {
        ke.valid = false;
        return;
      }
    }
    ks_jobs.push_back({d, ke.ks, ke.chk_off, 0u, d.n_out});
  };
  auto push_multi = [&](const nc16_dense_lin_desc_t* const* ds, uint32_t n_t,
                        const K1MultiDesc& md) {
    if (!md.valid || md.ks <= 1u || md.chk_len == 0) return;
    uint32_t r_cur = 0;
    for (uint32_t t = 0; t < n_t; ++t) {
      ks_jobs.push_back({*ds[t], md.ks, md.chk_off, r_cur, md.tot_rows});
      r_cur += ds[t]->n_out;
    }
  };

  for (size_t i = 0; i < c->blocks.size(); ++i) {
    const auto& b = c->blocks[i];
    auto& km = c->k1_blocks[i];
    if (b.ltype == NC16_BLOCK_MLP) {
      push_single(b.mlp_w1, km.mlp_w1_ks);
      push_single(b.mlp_w2, km.mlp_w2_ks);
    } else if (b.ltype == NC16_BLOCK_LINEAR_ATTN ||
               b.ltype == NC16_BLOCK_SHORTCUT_MOE_GDP) {
      if (km.gdp_multi.valid) {
        // Longest-first wave order (w_decay ml=489, w_beta ml=471 first!) kills
        // tail straggler bubbles on v6/v7 while preserving exact output yoffs.
        const nc16_dense_lin_desc_t* ds[6] = {&b.gdp_w_decay, &b.gdp_w_beta,
                                              &b.gdp_wq,      &b.gdp_wk,
                                              &b.gdp_wv,      &b.gdp_wo_gate};
        const uint32_t yoffs[6] = {18560u, 18432u, 15360u, 6144u, 1536u, 0u};
        bool ok = (km.gdp_multi.is_v6 || km.gdp_multi.is_v7)
                      ? FillShk2Tdesc(ds, yoffs, 6u, c->lut_offs, c->lut_valid,
                                      aux, km.gdp_multi.tdesc_off,
                                      &km.gdp_multi.tot_grps,
                                      &km.gdp_multi.tot_rows)
                      : FillMultiTdesc(ds, yoffs, 6u, aux, &km.gdp_multi);
        if (ok) {
          push_multi(ds, 6u, km.gdp_multi);
        } else {
          km.gdp_multi.valid = false;
        }
      }
      push_single(b.gdp_wo, km.gdp_wo_ks);
    } else if (b.ltype == NC16_BLOCK_SHORTCUT_MOE_ATTN) {
      if (km.dsa_multi.valid) {
        const nc16_dense_lin_desc_t* ds[3] = {&b.dsa_wq, &b.dsa_wk, &b.dsa_wv};
        const uint32_t yoffs[3] = {0u, 4096u, 4352u};
        bool ok = (km.dsa_multi.is_v6 || km.dsa_multi.is_v7)
                      ? FillShk2Tdesc(ds, yoffs, 3u, c->lut_offs, c->lut_valid,
                                      aux, km.dsa_multi.tdesc_off,
                                      &km.dsa_multi.tot_grps,
                                      &km.dsa_multi.tot_rows)
                      : FillMultiTdesc(ds, yoffs, 3u, aux, &km.dsa_multi);
        if (ok) {
          push_multi(ds, 3u, km.dsa_multi);
        } else {
          km.dsa_multi.valid = false;
        }
      }
      push_single(b.dsa_wo, km.dsa_wo_ks);
    }
    if (b.ltype == NC16_BLOCK_SHORTCUT_MOE_GDP ||
        b.ltype == NC16_BLOCK_SHORTCUT_MOE_ATTN) {
      push_single(b.shared_w1, km.shared_w1_ks);
      push_single(b.shared_w2, km.shared_w2_ks);
      push_single(b.moe_gate, km.moe_gate_ks);
      push_single(b.moe_down_proj, km.moe_down_ks);
      push_single(b.moe_up_proj, km.moe_up_ks);
    }
  }

  // Build all K-split checkpoints (single + multi_ks!) in parallel across CPU cores (~0.1s!)
  std::atomic<int> ks_err{0};
  std::atomic<size_t> next_ks{0};
  uint32_t n_threads = std::thread::hardware_concurrency();
  if (n_threads == 0) n_threads = 8;
  if (n_threads > 16) n_threads = 16;
  std::vector<std::thread> workers;
  workers.reserve(n_threads);
  for (uint32_t tid = 0; tid < n_threads; ++tid) {
    workers.emplace_back([&]() {
      std::vector<uint32_t> tmp;
      for (;;) {
        const size_t ji = next_ks.fetch_add(1);
        if (ji >= ks_jobs.size()) break;
        const auto& job = ks_jobs[ji];
        const auto& d = job.desc;
        if (d.table_id >= NC16_DECODE_MAX_TABLES || !c->lut_valid[d.table_id]) {
          ks_err.store(-1);
          continue;
        }
        const uint32_t* lut =
            reinterpret_cast<const uint32_t*>(c->dense_host + c->lut_offs[d.table_id]);
        const uint32_t* stream =
            reinterpret_cast<const uint32_t*>(c->dense_host + d.s1_off);
        uint32_t* chk_base = reinterpret_cast<uint32_t*>(aux + job.chk_off);
        auto run_build = [&](uint32_t* out_ptr) -> int {
          if (d.codec == NC16_CODEC_BF16_SHK2_4W) {
            const uint64_t ist_len = static_cast<uint64_t>(d.n_out) * 6ULL;
            const uint64_t orow_off =
                d.s0_off + nc16_align_up(ist_len, NC16_STREAM_ALIGN);
            const uint64_t orow_len = static_cast<uint64_t>(d.n_out) * 4ULL;
            const uint64_t gb_off =
                orow_off + nc16_align_up(orow_len, NC16_STREAM_ALIGN);
            const uint16_t* ist =
                reinterpret_cast<const uint16_t*>(c->dense_host + d.s0_off);
            const uint32_t* gb =
                reinterpret_cast<const uint32_t*>(c->dense_host + gb_off);
            if ((d.flags & NC16_TD_FLAG_V7_SHK2_B128) != 0) {
              return nc16_v7_build_shk2_ksplit_chk(lut, d.n_out, d.k_in, job.ks,
                                                   ist, gb, stream, d.s1_len / 4u,
                                                   out_ptr);
            }
            return nc16_v6_build_shk2_ksplit_chk(lut, d.n_out, d.k_in, job.ks,
                                                 ist, gb, stream, d.s1_len / 4u,
                                                 out_ptr);
          }
          const uint64_t m2_len = static_cast<uint64_t>(d.n_out) * 8ULL;
          const uint64_t gb_off =
              d.s0_off + nc16_align_up(m2_len, NC16_STREAM_ALIGN);
          const uint32_t* meta2 =
              reinterpret_cast<const uint32_t*>(c->dense_host + d.s0_off);
          const uint32_t* gb =
              reinterpret_cast<const uint32_t*>(c->dense_host + gb_off);
          return nc16_k1_build_ksplit_chk(lut, d.n_out, d.k_in, job.ks, meta2,
                                          gb, stream, d.s1_len / 4u, out_ptr);
        };
        if (job.tot_rows == d.n_out && job.row_off == 0u) {
          int rc = run_build(chk_base);
          if (rc != 0) ks_err.store(rc);
        } else {
          tmp.resize(static_cast<size_t>(job.ks) * d.n_out * 2u);
          int rc = run_build(tmp.data());
          if (rc != 0) {
            ks_err.store(rc);
            continue;
          }
          for (uint32_t s = 0; s < job.ks; ++s) {
            uint32_t* dst_s =
                chk_base +
                (static_cast<size_t>(s) * job.tot_rows + job.row_off) * 2u;
            const uint32_t* src_s =
                tmp.data() + static_cast<size_t>(s) * d.n_out * 2u;
            std::memcpy(dst_s, src_s, static_cast<size_t>(d.n_out) * 8u);
          }
        }
      }
    });
  }
  for (auto& w : workers) w.join();
  if (ks_err.load() != 0) {
    SetDecodeError("nc16_k1_build_ksplit_chk failed rc=" +
                   std::to_string(ks_err.load()));
    return -1;
  }

  c->k1_aux_buf = k1_aux_buf;
  c->k1_aux_host = aux;
  c->k1_aux_bytes = k1_aux_bytes;
  // Exact tail offsets for 1-CB GPU router buffers (from ComputeK1AuxLayout)
  {
    auto alloc_tail = [&](uint64_t len) -> uint64_t {
      uint64_t off = tail;
      tail = nc16_align_up(tail + len, 256ULL);
      return off;
    };
    c->gpu_item_to_slot_off = alloc_tail(28ULL * 512ULL * sizeof(int32_t));
    c->gpu_slot_descs_off =
        alloc_tail(static_cast<uint64_t>(DecodeContext::kGpuSlotDescMaxSlots) *
                   44ULL * sizeof(int32_t));
    c->gpu_abort_off = alloc_tail(32ULL);
    c->gpu_abort_streams_off = alloc_tail(9216ULL * sizeof(float));
    c->gpu_route_log_off = alloc_tail(28ULL * 16ULL * sizeof(int32_t));
    c->gpu_h_lat_log_off = alloc_tail(28ULL * 768ULL * sizeof(float));
    c->gpu_v7_ctrl0_off = alloc_tail(1024ULL * sizeof(int32_t));
    c->gpu_v7_ctrl1_off = alloc_tail(1024ULL * sizeof(int32_t));
    if (c->tap_capture_enabled) {
      c->gpu_tap_xnorm_off = alloc_tail(5ULL * 3072ULL * sizeof(float));
      c->gpu_tap_meta_off = alloc_tail(8ULL * sizeof(int32_t));
      c->gpu_tap_router_off = alloc_tail(28ULL * 16ULL * sizeof(int32_t));
      c->gpu_vk_tap_xnorm_off =
          alloc_tail(16ULL * 5ULL * 3072ULL * sizeof(float));
    }
  }
  c->k1_aux_ready = true;
  c->RebuildGpuSlotTable();

  // 2. Optional: stream 32 repacked K-major ZSKIP w2 tensors straight into k1_zskip_buf!
  if (k1_zskip_buf && k1_zskip_host && zskip_cache_path && zskip_cache_path[0]) {
    int zfd = ::open(zskip_cache_path, O_RDONLY | O_CLOEXEC);
    if (zfd < 0) {
      SetDecodeError(std::string("failed to open k1zskip file: ") +
                     zskip_cache_path);
      return -1;
    }
    K1ZskipFileHeader hdr = {};
    if (!ReadFullFd(zfd, &hdr, sizeof(hdr), 0) ||
        std::memcmp(hdr.magic, "NC16K1Z1", 8) != 0 || hdr.version != 1u) {
      ::close(zfd);
      SetDecodeError("bad k1zskip header");
      return -1;
    }
    if (k1_zskip_bytes < hdr.total_hal_bytes) {
      ::close(zfd);
      SetDecodeError("k1_zskip_buf too small");
      return -1;
    }
    std::vector<K1ZskipTensorEntry> entries(hdr.n_tensors);
    if (!ReadFullFd(zfd, entries.data(),
                    static_cast<uint64_t>(hdr.n_tensors) *
                        sizeof(K1ZskipTensorEntry),
                    sizeof(hdr))) {
      ::close(zfd);
      SetDecodeError("failed reading k1zskip TOC");
      return -1;
    }
    const uint64_t data_base_off = nc16_align_up(
        sizeof(K1ZskipFileHeader) +
            static_cast<uint64_t>(hdr.n_tensors) * sizeof(K1ZskipTensorEntry),
        NC16_PAGE_ALIGN);
    if (!ReadFullFd(zfd, k1_zskip_host, hdr.total_hal_bytes, data_base_off)) {
      ::close(zfd);
      SetDecodeError("short read streaming k1zskip payload into HAL");
      return -1;
    }
    ::close(zfd);

    for (const auto& e : entries) {
      for (size_t bi = 0; bi < c->blocks.size(); ++bi) {
        if (c->blocks[bi].sub_idx == e.sub_idx) {
          auto& zd = c->k1_blocks[bi].w2_zskip;
          zd.k_in = e.k_in;
          zd.table_id = e.table_id;
          zd.col_off_off = e.col_off_off;
          zd.col_off_len = e.col_off_len;
          zd.base_col_off = e.base_col_off;
          zd.base_col_len = e.base_col_len;
          zd.stream_off = e.stream_off;
          zd.stream_len = e.stream_len;
          zd.sm6_off = e.sm6_off;
          zd.sm6_len = e.sm6_len;
          zd.valid = true;
          break;
        }
      }
    }
    c->k1_zskip_buf = k1_zskip_buf;
    c->k1_zskip_host = static_cast<uint8_t*>(k1_zskip_host);
    c->k1_zskip_bytes = k1_zskip_bytes;
    c->k1_zskip_ready = true;
  }
  return 0;
}

int nc16_k1_ensure_shk2_file_from_nc16(const char* nc16_path,
                                       const char* shk2_cache_path,
                                       uint64_t* out_total_hal_bytes) {
  g_decode_error.clear();
  if (!nc16_path || !nc16_path[0] || !shk2_cache_path || !shk2_cache_path[0]) {
    SetDecodeError("nc16_k1_ensure_shk2_file_from_nc16: invalid args");
    return -1;
  }
  int fd = ::open(nc16_path, O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    SetDecodeError(std::string("failed to open .nc16: ") + nc16_path);
    return -1;
  }
  nc16_global_header_t gh = {};
  if (!ReadFullFd(fd, &gh, sizeof(gh), 0) ||
      std::memcmp(gh.magic, NC16_MAGIC_BYTES, 8) != 0) {
    ::close(fd);
    SetDecodeError("bad .nc16 global header while building k1shk2");
    return -1;
  }
  std::vector<nc16_tensor_desc_t> dtoc(gh.dense_toc_count);
  if (gh.dense_toc_count == 0 ||
      !ReadFullFd(fd, dtoc.data(),
                  static_cast<uint64_t>(gh.dense_toc_count) *
                      sizeof(nc16_tensor_desc_t),
                  gh.dense_toc_offset)) {
    ::close(fd);
    SetDecodeError("failed reading dense_toc for k1shk2");
    return -1;
  }
  std::unordered_map<std::string, const nc16_tensor_desc_t*> tmap;
  tmap.reserve(dtoc.size() * 2u);
  for (const auto& td : dtoc) {
    tmap[std::string(td.name)] = &td;
  }

  struct Shk2Job {
    int32_t sub_idx = -1;
    uint32_t kind = 0;  // 0=gdp6, 1=mlp_w1, 2=shared_w1
    std::vector<const nc16_tensor_desc_t*> srcs;
  };
  std::vector<Shk2Job> jobs;
  for (int32_t sub = 0; sub < 96; ++sub) {
    const std::string p = "layers." + std::to_string(sub) + ".";
    // Kind 0: 6-way GDP in_proj stacked [18584 x 3072] (beta padded 24->128 -> exact offsets!)
    auto it_g = tmap.find(p + "attention.wo_gate.weight");
    if (it_g != tmap.end()) {
      const char* sfx[6] = {
          "attention.wo_gate.weight", "attention.wv.weight",
          "attention.wk.weight",      "attention.wq.weight",
          "attention.w_beta.weight",  "attention.w_decay.weight"};
      Shk2Job j;
      j.sub_idx = sub;
      j.kind = 0;
      bool ok = true;
      for (int s = 0; s < 6; ++s) {
        auto it = tmap.find(p + sfx[s]);
        if (it == tmap.end() || it->second->codec != NC16_CODEC_BF16_SHIFT_K2 ||
            it->second->shape[1] != 3072u) {
          ok = false;
          break;
        }
        j.srcs.push_back(it->second);
      }
      if (ok && j.srcs[0]->shape[0] == 1536u && j.srcs[1]->shape[0] == 4608u &&
          j.srcs[2]->shape[0] == 9216u && j.srcs[3]->shape[0] == 3072u &&
          j.srcs[4]->shape[0] == 72u && j.srcs[5]->shape[0] == 24u) {
        jobs.push_back(std::move(j));
      }
    }
    // Kind 1: dense MLP w1 [12288 x 3072]
    auto it_mw = tmap.find(p + "ffn.ffn.w1.weight");
    if (it_mw != tmap.end() &&
        it_mw->second->codec == NC16_CODEC_BF16_SHIFT_K2 &&
        it_mw->second->shape[1] == 3072u) {
      Shk2Job j;
      j.sub_idx = sub;
      j.kind = 1;
      j.srcs.push_back(it_mw->second);
      jobs.push_back(std::move(j));
    }
    // Kind 2: shared FFN w1 [4096 x 3072]
    auto it_sw = tmap.find(p + "shared_experts.w1.weight");
    if (it_sw != tmap.end() &&
        it_sw->second->codec == NC16_CODEC_BF16_SHIFT_K2 &&
        it_sw->second->shape[1] == 3072u) {
      Shk2Job j;
      j.sub_idx = sub;
      j.kind = 2;
      j.srcs.push_back(it_sw->second);
      jobs.push_back(std::move(j));
    }
  }
  if (jobs.empty()) {
    ::close(fd);
    if (out_total_hal_bytes) *out_total_hal_bytes = 0;
    return 0;
  }

  // Deterministic 64-bit fingerprint over all source descriptors
  uint64_t crc_acc = 1469598103934665603ULL;
  auto mix64 = [&](uint64_t v) {
    crc_acc ^= v;
    crc_acc *= 1099511628211ULL;
  };
  for (const auto& j : jobs) {
    mix64(static_cast<uint64_t>(j.sub_idx));
    mix64(j.kind);
    for (const auto* s : j.srcs) {
      mix64(s->shape[0]);
      mix64(s->shape[1]);
      mix64(s->crc32);
      mix64(s->table_id);
    }
  }

  // Fast path: reuse validated on-disk .k1shk2 cache!
  {
    int cfd = ::open(shk2_cache_path, O_RDONLY | O_CLOEXEC);
    if (cfd >= 0) {
      K1Shk2FileHeader hdr = {};
      bool ok = ReadFullFd(cfd, &hdr, sizeof(hdr), 0) &&
                std::memcmp(hdr.magic, "NC16SHK2", 8) == 0 &&
                hdr.version == 2u && hdr.n_tensors == jobs.size() &&
                hdr.combined_crc == crc_acc && hdr.total_hal_bytes > 0;
      ::close(cfd);
      if (ok) {
        ::close(fd);
        if (out_total_hal_bytes) *out_total_hal_bytes = hdr.total_hal_bytes;
        return 0;
      }
    }
  }

  // Load v5 tANS LUTs
  std::vector<std::vector<uint32_t>> luts(NC16_DECODE_MAX_TABLES);
  {
    std::vector<uint8_t> tbl_blob(gh.tans_tables_bytes);
    if (!ReadFullFd(fd, tbl_blob.data(), gh.tans_tables_bytes,
                    gh.tans_tables_offset)) {
      ::close(fd);
      SetDecodeError("failed reading tans_tables for k1shk2");
      return -1;
    }
    uint64_t pos = 0;
    for (uint32_t i = 0; i < gh.tans_tables_count; ++i) {
      if (pos + sizeof(nc16_tans_table_hdr_t) > tbl_blob.size()) break;
      nc16_tans_table_hdr_t th = {};
      std::memcpy(&th, tbl_blob.data() + pos, sizeof(th));
      if (th.table_id < NC16_DECODE_MAX_TABLES && th.dtable_bytes == 4096u) {
        luts[th.table_id].resize(1024u);
        std::memcpy(luts[th.table_id].data(), tbl_blob.data() + pos + sizeof(th),
                    4096u);
      }
      pos += nc16_align_up(sizeof(th) + th.dtable_bytes, NC16_STREAM_ALIGN);
    }
  }

  // Stream repacked SHK2 tensors in waves of 4 threads directly to temp file
  // so peak build RAM stays < 450 MiB!
  const size_t n_jobs = jobs.size();
  const uint64_t data_base_off = nc16_align_up(
      sizeof(K1Shk2FileHeader) + n_jobs * sizeof(K1Shk2TensorEntry),
      NC16_PAGE_ALIGN);
  const std::string tmp_path = std::string(shk2_cache_path) + ".tmp";
  int ofd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC,
                   0644);
  if (ofd < 0) {
    ::close(fd);
    SetDecodeError(std::string("failed creating k1shk2 file: ") + tmp_path);
    return -1;
  }

  std::vector<K1Shk2TensorEntry> entries(n_jobs);
  uint64_t cur = 0;
  auto alloc_s = [&](uint64_t len) -> uint64_t {
    uint64_t off = cur;
    cur = nc16_align_up(cur + len, NC16_STREAM_ALIGN);
    return off;
  };

  struct PackedOne {
    uint32_t n_out = 0;
    uint32_t k_in = 0;
    uint32_t stream_words = 0;
    sfc_bf16_shk2_tbl_t tbl = {};
    std::vector<uint16_t> ist;
    std::vector<uint32_t> orow;
    std::vector<uint32_t> gb;
    std::vector<uint8_t> base_s;
    std::vector<uint32_t> stream;
    std::vector<uint32_t> sm6;
    int rc = 0;
  };

  constexpr size_t kWave = 4u;
  bool write_ok = true;
  for (size_t base_i = 0; base_i < n_jobs && write_ok; base_i += kWave) {
    const size_t cnt = std::min(kWave, n_jobs - base_i);
    std::vector<PackedOne> wave(cnt);
    std::vector<std::thread> ths;
    ths.reserve(cnt);
    for (size_t wi = 0; wi < cnt; ++wi) {
      ths.emplace_back([&, wi]() {
        const auto& j = jobs[base_i + wi];
        auto& dst = wave[wi];
        const uint32_t K = 3072u;
        const uint32_t N = (j.kind == 0u) ? 18584u : j.srcs[0]->shape[0];
        dst.n_out = N;
        dst.k_in = K;
        std::vector<uint16_t> w_u16(static_cast<size_t>(N) * K, 0u);
        if (j.kind == 0u) {
          const uint32_t r_offs[6] = {0u, 1536u, 6144u, 15360u, 18432u, 18560u};
          for (int s = 0; s < 6; ++s) {
            if (!DecodeV5Bf16TensorFromFd(
                    fd, *j.srcs[s], luts,
                    w_u16.data() + static_cast<size_t>(r_offs[s]) * K)) {
              dst.rc = -10 - s;
              return;
            }
          }
        } else {
          if (!DecodeV5Bf16TensorFromFd(fd, *j.srcs[0], luts, w_u16.data())) {
            dst.rc = -20;
            return;
          }
        }
        std::vector<uint8_t> base_row(N);
        ComputeOptimalRowBase(w_u16.data(), N, K, base_row.data());
        uint64_t counts[64] = {};
        sfc_bf16_shk2_count(w_u16.data(), N, K, SFC_SHIFT_ROW, base_row.data(),
                            counts);
        if (sfc_bf16_shk2_build(&dst.tbl, counts) != 0) {
          dst.rc = -30;
          return;
        }
        const uint32_t n_grp = (N + 63u) / 64u;
        const size_t cap_w = sfc_bf16_shk2_stream_bound(N, K);
        dst.ist.resize(static_cast<size_t>(N) * 3u);
        dst.orow.resize(N);
        dst.gb.resize(n_grp);
        dst.base_s.resize(N);
        dst.stream.resize(cap_w);
        dst.sm6.resize(static_cast<size_t>(n_grp) * (K / 16u) * 3u * 64u);
        size_t actual_w = 0;
        if (sfc_bf16_shk2_pack(&dst.tbl, w_u16.data(), N, K, SFC_SHIFT_ROW,
                               base_row.data(), /*sort_rows=*/1, dst.ist.data(),
                               dst.orow.data(), dst.gb.data(), dst.stream.data(),
                               cap_w, &actual_w, dst.sm6.data(),
                               dst.base_s.data()) != 0) {
          dst.rc = -31;
          return;
        }
        dst.stream.resize(actual_w);
        dst.stream_words = static_cast<uint32_t>(actual_w);
      });
    }
    for (auto& t : ths) t.join();

    for (size_t wi = 0; wi < cnt; ++wi) {
      const size_t ji = base_i + wi;
      const auto& p = wave[wi];
      if (p.rc != 0) {
        ::close(fd);
        ::close(ofd);
        ::unlink(tmp_path.c_str());
        SetDecodeError("k1shk2 pack failed sub=" +
                       std::to_string(jobs[ji].sub_idx) +
                       " rc=" + std::to_string(p.rc));
        return -1;
      }
      auto& e = entries[ji];
      e.sub_idx = jobs[ji].sub_idx;
      e.kind = jobs[ji].kind;
      e.n_out = p.n_out;
      e.k_in = p.k_in;
      e.stream_words = p.stream_words;
      e.shift_mode = SFC_SHIFT_ROW;
      e.lut_off = alloc_s(8192ULL);
      e.ist_len = p.ist.size() * sizeof(uint16_t);
      e.ist_off = alloc_s(e.ist_len);
      e.orow_len = p.orow.size() * sizeof(uint32_t);
      e.orow_off = alloc_s(e.orow_len);
      e.gb_len = p.gb.size() * sizeof(uint32_t);
      e.gb_off = alloc_s(e.gb_len);
      e.base_len = p.base_s.size();
      e.base_off = alloc_s(e.base_len);
      e.stream_len = p.stream.size() * sizeof(uint32_t);
      e.stream_off = alloc_s(e.stream_len);
      e.sm6_len = p.sm6.size() * sizeof(uint32_t);
      e.sm6_off = alloc_s(e.sm6_len);

      write_ok = write_ok &&
                 WriteFullFd(ofd, p.tbl.lut, 8192ULL, data_base_off + e.lut_off) &&
                 WriteFullFd(ofd, p.ist.data(), e.ist_len, data_base_off + e.ist_off) &&
                 WriteFullFd(ofd, p.orow.data(), e.orow_len, data_base_off + e.orow_off) &&
                 WriteFullFd(ofd, p.gb.data(), e.gb_len, data_base_off + e.gb_off) &&
                 WriteFullFd(ofd, p.base_s.data(), e.base_len, data_base_off + e.base_off) &&
                 WriteFullFd(ofd, p.stream.data(), e.stream_len, data_base_off + e.stream_off) &&
                 WriteFullFd(ofd, p.sm6.data(), e.sm6_len, data_base_off + e.sm6_off);
    }
  }
  ::close(fd);

  const uint64_t total_hal = nc16_align_up(cur, NC16_PAGE_ALIGN);
  K1Shk2FileHeader hdr = {};
  std::memcpy(hdr.magic, "NC16SHK2", 8);
  hdr.version = 2u;
  hdr.n_tensors = static_cast<uint32_t>(n_jobs);
  hdr.combined_crc = crc_acc;
  hdr.total_hal_bytes = total_hal;
  write_ok = write_ok &&
             WriteFullFd(ofd, &hdr, sizeof(hdr), 0) &&
             WriteFullFd(ofd, entries.data(),
                         n_jobs * sizeof(K1Shk2TensorEntry), sizeof(hdr));
  if (write_ok && ::ftruncate(ofd, static_cast<off_t>(data_base_off + total_hal)) != 0) {
    write_ok = false;
  }
  ::close(ofd);
  if (!write_ok || ::rename(tmp_path.c_str(), shk2_cache_path) != 0) {
    ::unlink(tmp_path.c_str());
    SetDecodeError("failed writing/renaming k1shk2 file");
    return -1;
  }
  if (out_total_hal_bytes) *out_total_hal_bytes = total_hal;
  return 0;
}

int nc16_decode_init_k1_shk2(void* ctx, void* k1_shk2_buf, void* k1_shk2_host,
                             uint64_t k1_shk2_bytes,
                             const char* shk2_cache_path) {
  g_decode_error.clear();
  if (!ctx || !k1_shk2_buf || !k1_shk2_host || !shk2_cache_path ||
      !shk2_cache_path[0]) {
    SetDecodeError("nc16_decode_init_k1_shk2: invalid args");
    return -1;
  }
  auto* c = static_cast<DecodeContext*>(ctx);
  int sfd = ::open(shk2_cache_path, O_RDONLY | O_CLOEXEC);
  if (sfd < 0) {
    SetDecodeError(std::string("failed to open k1shk2 file: ") +
                   shk2_cache_path);
    return -1;
  }
  K1Shk2FileHeader hdr = {};
  if (!ReadFullFd(sfd, &hdr, sizeof(hdr), 0) ||
      std::memcmp(hdr.magic, "NC16SHK2", 8) != 0 || hdr.version != 2u) {
    ::close(sfd);
    SetDecodeError("bad k1shk2 header");
    return -1;
  }
  if (k1_shk2_bytes < hdr.total_hal_bytes) {
    ::close(sfd);
    SetDecodeError("k1_shk2_buf too small");
    return -1;
  }
  std::vector<K1Shk2TensorEntry> entries(hdr.n_tensors);
  if (!ReadFullFd(sfd, entries.data(),
                  static_cast<uint64_t>(hdr.n_tensors) *
                      sizeof(K1Shk2TensorEntry),
                  sizeof(hdr))) {
    ::close(sfd);
    SetDecodeError("failed reading k1shk2 TOC");
    return -1;
  }
  const uint64_t data_base_off = nc16_align_up(
      sizeof(K1Shk2FileHeader) +
          static_cast<uint64_t>(hdr.n_tensors) * sizeof(K1Shk2TensorEntry),
      NC16_PAGE_ALIGN);
  if (!ReadFullFd(sfd, k1_shk2_host, hdr.total_hal_bytes, data_base_off)) {
    ::close(sfd);
    SetDecodeError("short read streaming k1shk2 payload into HAL");
    return -1;
  }
  ::close(sfd);

  for (const auto& e : entries) {
    for (size_t bi = 0; bi < c->blocks.size(); ++bi) {
      if (c->blocks[bi].sub_idx == e.sub_idx) {
        K1Shk2Desc* dst = (e.kind == 0u) ? &c->k1_blocks[bi].gdp_shk2
                                         : &c->k1_blocks[bi].w1_shk2;
        dst->n_out = e.n_out;
        dst->k_in = e.k_in;
        dst->stream_words = e.stream_words;
        dst->shift_mode = e.shift_mode;
        dst->lut_off = e.lut_off;
        dst->ist_off = e.ist_off;
        dst->ist_len = e.ist_len;
        dst->orow_off = e.orow_off;
        dst->orow_len = e.orow_len;
        dst->gb_off = e.gb_off;
        dst->gb_len = e.gb_len;
        dst->base_off = e.base_off;
        dst->base_len = e.base_len;
        dst->stream_off = e.stream_off;
        dst->stream_len = e.stream_len;
        dst->sm6_off = e.sm6_off;
        dst->sm6_len = e.sm6_len;
        dst->valid = true;
        break;
      }
    }
  }
  c->k1_shk2_buf = k1_shk2_buf;
  c->k1_shk2_host = static_cast<uint8_t*>(k1_shk2_host);
  c->k1_shk2_bytes = k1_shk2_bytes;
  c->k1_shk2_ready = true;
  return 0;
}

}  // extern "C"
