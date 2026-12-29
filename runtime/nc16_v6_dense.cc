// Copyright 2026 NemoChonk-16G Contributors
// nc16_v6_dense.cc: modular split of nc16_decode_step.cc (behavior-identical).
#include "nc16_decode_internal.h"

#pragma GCC visibility push(hidden)
namespace nc16_decode_internal {

uint32_t DecodeContext::Dwz48Ks() const {
  static const uint32_t env_ks = []() -> uint32_t {
    if (const char* e = std::getenv("NC16_DWZ48_KS")) {
      int v = std::atoi(e);
      if (v >= 128 && v <= 512 && (v % 4) == 0) return static_cast<uint32_t>(v);
    }
    return 320u;
  }();
  const uint64_t need = static_cast<uint64_t>((env_ks + 3u) / 4u) * 3072ULL * 4ULL;
  if (ws.k1_ks_partial.len >= need) return env_ks;
  return (ws.k1_ks_partial.len >= 80ULL * 3072ULL * 4ULL) ? 320u : 128u;
}

uint32_t DecodeContext::Dwz48Partials() const {
  return (Dwz48Ks() + 3u) / 4u;
}

int DecodeContext::DispatchDwz48Only(const nc16_dense_lin_desc_t& d,
                      const nc16_buf_slice_t& x_ws, int barrier_after) {
  const uint32_t ks = Dwz48Ks();
  const uint32_t gx = (ks + 3u) / 4u;
  const uint64_t p_len = static_cast<uint64_t>(gx) * 3072ULL * 4ULL;
  const uint64_t k = static_cast<uint64_t>(d.k_in);
  const uint64_t col_off_len = k * 4ULL;
  const uint64_t base_col_off =
      d.s0_off + nc16_align_up(col_off_len, NC16_STREAM_ALIGN) +
      nc16_align_up(k * 2ULL, NC16_STREAM_ALIGN);
  const uint64_t sc[3] = {k, d.s1_len / 4ULL, ks};
  void* const bufs[7] = {ws_buf,    dense_buf, dense_buf, dense_buf,
                         dense_buf, dense_buf, ws_buf};
  const uint64_t offs[7] = {x_ws.off,           lut_offs[d.table_id],
                            d.s0_off,           base_col_off,
                            d.s1_off,           d.s2_off,
                            ws.k1_ks_partial.off};
  const uint64_t lens[7] = {x_ws.len, 4096ULL, col_off_len, k,
                            d.s1_len, d.s2_len, p_len};
  return Dispatch(kernels.nc16_dwz48_w2_zskip, gx, 1, 1, sc, 3, bufs, offs,
                  lens, 7, barrier_after);
}

int DecodeContext::DispatchDenseLinearEx(const nc16_dense_lin_desc_t& d, void* x_buf,
                          uint64_t x_off, uint64_t x_len, void* y_buf,
                          uint64_t y_off, uint64_t y_len, uint32_t n_tokens,
                          int32_t add_flag, int barrier_after,
                          const nc16_buf_slice_t* wl,
                          const nc16_buf_slice_t* rl,
                          int32_t combine_mode) {
  if (d.table_id >= NC16_DECODE_MAX_TABLES || !lut_valid[d.table_id]) {
    SetDecodeError("invalid table_id in dense linear");
    return -1;
  }
  const uint64_t lut_off = lut_offs[d.table_id];
  const uint64_t stream_words = d.s1_len / 4ULL;

  if (d.codec == NC16_CODEC_BF16_SHIFT_K2) {
    if (n_tokens == 1u && (barrier_after != 0 || ProfActive())) {
      if (const V5KsEntry* ks = FindV5Ksplit(d)) {
        if (DispatchV5KsplitStage1(d, *ks, 0u, x_buf, x_off, x_len, 1) != 0)
          return -1;
        return DispatchV5KsplitStage2(d, *ks, 0u, y_buf, y_off, y_len,
                                      add_flag, barrier_after);
      }
    }
    if (n_tokens > 1u && barrier_after != 0 && vk_ws_buf &&
        HasVkV5KsplitKernel()) {
      if (const V5KsEntry* ks = FindV5Ksplit(d)) {
        const uint64_t part_len = static_cast<uint64_t>(n_tokens) *
                                  static_cast<uint64_t>(ks->k_split) *
                                  static_cast<uint64_t>(d.n_out) * 4ULL;
        if (part_len <= vk.zskip_partial.len) {
          if (DispatchV5KsplitStage1Ex(d, *ks, vk_ws_buf, vk.zskip_partial.off,
                                       part_len, x_buf, x_off, x_len,
                                       n_tokens, 1) != 0)
            return -1;
          return DispatchV5KsplitStage2Ex(d, *ks, vk_ws_buf,
                                          vk.zskip_partial.off, part_len,
                                          y_buf, y_off, y_len, n_tokens,
                                          add_flag, barrier_after);
        }
      }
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
    void* const bufs[8] = {x_buf,     dense_buf, dense_buf, dense_buf,
                           dense_buf, dense_buf, dense_buf, y_buf};
    const uint64_t offs[8] = {x_off,   lut_off,  d.s0_off, gb_off,
                              base_off, d.s1_off, d.s2_off, y_off};
    const uint64_t lens[8] = {x_len,    4096ULL,  meta2_len, gb_len,
                              base_len, d.s1_len, d.s2_len,  y_len};

    if (n_tokens > 1u) {
      void* vk_k = nullptr;
      uint32_t kt = 4u;
      if (n_tokens <= 4u && kernels.vk_bf16_v5_k4) {
        vk_k = kernels.vk_bf16_v5_k4;
        kt = 4u;
      } else if (n_tokens <= 8u && kernels.vk_bf16_v5_k8) {
        vk_k = kernels.vk_bf16_v5_k8;
        kt = 8u;
      } else if (kernels.vk_bf16_v5_k16) {
        vk_k = kernels.vk_bf16_v5_k16;
        kt = 16u;
      } else if (kernels.vk_bf16_v5_k8) {
        vk_k = kernels.vk_bf16_v5_k8;
        kt = 8u;
      } else if (kernels.vk_bf16_v5_k4) {
        vk_k = kernels.vk_bf16_v5_k4;
        kt = 4u;
      }
      if (vk_k) {
        const uint32_t gx = static_cast<uint32_t>(n_grp);
        const uint32_t gy = (n_tokens + kt - 1u) / kt;
        const uint64_t sc[7] = {d.n_out,
                                d.k_in,
                                n_tokens,
                                stream_words,
                                I32ToU64(add_flag),
                                I32ToU64(static_cast<int32_t>(shift_mode)),
                                base_len};
        return Dispatch(vk_k, gx, gy, 1, sc, 7, bufs, offs, lens, 8,
                        barrier_after);
      }
    }

    void* v5_k = (n_tokens == 1u && kernels.tans_bf16_v5_w64)
                     ? kernels.tans_bf16_v5_w64
                     : kernels.tans_bf16_v5;
    if (!v5_k) {
      SetDecodeError("missing nc16_tans_bf16_v5 kernel for v5 SHIFT_K2 tensor");
      return -1;
    }
    const uint32_t gx = (v5_k == kernels.tans_bf16_v5_w64)
                            ? static_cast<uint32_t>(n_grp)
                            : ((d.n_out + 127u) / 128u);
    const uint64_t sc[6] = {d.n_out,
                            d.k_in,
                            stream_words,
                            I32ToU64(add_flag),
                            I32ToU64(static_cast<int32_t>(shift_mode)),
                            base_len};
    return Dispatch(v5_k, gx, n_tokens, 1, sc, 6, bufs, offs, lens, 8,
                    barrier_after);
  }

  if (d.codec == NC16_CODEC_BF16_TANS_W64) {
    if (n_tokens == 1u) {
      const uint32_t gx = (d.n_out + 63u) / 64u;
      const uint64_t sc[4] = {d.n_out, d.k_in, stream_words, I32ToU64(add_flag)};
      void* const bufs[6] = {x_buf,     dense_buf, dense_buf,
                             dense_buf, dense_buf, y_buf};
      const uint64_t offs[6] = {x_off, lut_off, d.s0_off,
                                d.s1_off, d.s2_off, y_off};
      const uint64_t lens[6] = {x_len, 4096ULL, d.s0_len,
                                d.s1_len, d.s2_len, y_len};
      return Dispatch(kernels.tans_bf16_gemv, gx, 1, 1, sc, 4, bufs, offs,
                      lens, 6, barrier_after);
    }
    // Token block for the verify GEMV. The 16-token kernel lands at 0.9-1.8
    // waves per SIMD slot on gfx1151 and measures 1.24-2.3x slower than the
    // 8-token block at 16 tokens: two 8-token blocks read the same weights,
    // and the duplicate stream is absorbed by L2/MALL while doubling the
    // memory-level parallelism. NC16_VK_TOKBLK=16 restores the old choice.
    static const uint32_t vk_tokblk = []() -> uint32_t {
      const char* ev = std::getenv("NC16_VK_TOKBLK");
      const int v = ev ? std::atoi(ev) : 0;
      return (v == 4 || v == 8 || v == 16) ? static_cast<uint32_t>(v) : 8u;
    }();
    void* vk_k = nullptr;
    uint32_t kt = 4u;
    if (n_tokens <= 4u && kernels.vk_bf16_k4) {
      vk_k = kernels.vk_bf16_k4;
      kt = 4u;
    } else if (n_tokens <= 8u && kernels.vk_bf16_k8) {
      vk_k = kernels.vk_bf16_k8;
      kt = 8u;
    } else if (vk_tokblk >= 16u && kernels.vk_bf16_k16) {
      vk_k = kernels.vk_bf16_k16;
      kt = 16u;
    } else if (kernels.vk_bf16_k8) {
      vk_k = kernels.vk_bf16_k8;
      kt = 8u;
    } else if (kernels.vk_bf16_k16) {
      vk_k = kernels.vk_bf16_k16;
      kt = 16u;
    }
    if (vk_k) {
      const uint32_t gx = (d.n_out + 127u) / 128u;
      const uint32_t gy = (n_tokens + kt - 1u) / kt;
      const int32_t act_mode = (add_flag == 1) ? 2 : 0;
      const uint64_t sc[5] = {d.n_out, d.k_in, n_tokens, stream_words,
                              I32ToU64(act_mode)};
      void* const bufs[6] = {x_buf,     dense_buf, dense_buf,
                             dense_buf, dense_buf, y_buf};
      const uint64_t offs[6] = {x_off, lut_off, d.s0_off,
                                d.s1_off, d.s2_off, y_off};
      const uint64_t lens[6] = {x_len, 4096ULL, d.s0_len,
                                d.s1_len, d.s2_len, y_len};
      return Dispatch(vk_k, gx, gy, 1, sc, 5, bufs, offs, lens, 6,
                      barrier_after);
    }
    // Fallback: loop K=1 gemv per token
    const uint64_t x_stride = static_cast<uint64_t>(d.k_in) * 4ULL;
    const uint64_t y_stride = static_cast<uint64_t>(d.n_out) * 4ULL;
    const uint32_t gx = (d.n_out + 63u) / 64u;
    for (uint32_t t = 0; t < n_tokens; ++t) {
      const uint64_t sc[4] = {d.n_out, d.k_in, stream_words, I32ToU64(add_flag)};
      void* const bufs[6] = {x_buf,     dense_buf, dense_buf,
                             dense_buf, dense_buf, y_buf};
      const uint64_t offs[6] = {x_off + t * x_stride, lut_off, d.s0_off,
                                d.s1_off, d.s2_off, y_off + t * y_stride};
      const uint64_t lens[6] = {x_stride, 4096ULL, d.s0_len,
                                d.s1_len, d.s2_len, y_stride};
      int bar = (t + 1u == n_tokens) ? barrier_after : 0;
      if (Dispatch(kernels.tans_bf16_gemv, gx, 1, 1, sc, 4, bufs, offs, lens,
                   6, bar) != 0)
        return -1;
    }
    return 0;
  }

  if (d.codec == NC16_CODEC_BF16_W2_ZSKIP) {
    const uint32_t n_tiles = d.n_out / 768u;
    const uint32_t k_split = 32u;
    if (n_tokens == 1u) {
      const uint64_t sc1[2] = {d.k_in, stream_words};
      void* const b1[6] = {x_buf,     dense_buf, dense_buf,
                           dense_buf, dense_buf, ws_buf};
      const uint64_t o1[6] = {x_off, lut_off, d.s0_off,
                              d.s1_off, d.s2_off, ws.zskip_partial.off};
      const uint64_t l1[6] = {x_len, 4096ULL, d.s0_len,
                              d.s1_len, d.s2_len, ws.zskip_partial.len};
      int rc = Dispatch(kernels.tans_bf16_w2_zskip, n_tiles, k_split, 1, sc1,
                        2, b1, o1, l1, 6, /*barrier_after=*/1);
      if (rc != 0) return rc;
      const uint32_t wg_c = (d.n_out + 255u) / 256u;
      const uint64_t sc2[3] = {d.n_out, k_split, I32ToU64(add_flag)};
      void* const b2[2] = {ws_buf, y_buf};
      const uint64_t o2[2] = {ws.zskip_partial.off, y_off};
      const uint64_t l2[2] = {ws.zskip_partial.len, y_len};
      return Dispatch(kernels.tans_bf16_w2_zskip_combine, wg_c, 1, 1, sc2, 3,
                      b2, o2, l2, 2, barrier_after);
    }
    void* z_k = nullptr;
    uint32_t kt = 4u;
    if (n_tokens <= 4u && kernels.vk_bf16_w2_zskip_k4) {
      z_k = kernels.vk_bf16_w2_zskip_k4;
      kt = 4u;
    } else if (kernels.vk_bf16_w2_zskip_k8) {
      z_k = kernels.vk_bf16_w2_zskip_k8;
      kt = 8u;
    }
    if (!z_k || !vk_ws_buf) {
      SetDecodeError("missing vk_bf16_w2_zskip_k4/k8 kernel for batched verify");
      return -1;
    }
    const uint32_t gz = (n_tokens + kt - 1u) / kt;
    const uint64_t part_per_tok =
        static_cast<uint64_t>(k_split) * static_cast<uint64_t>(d.n_out) * 4ULL;
    const uint64_t sc1[3] = {d.k_in, n_tokens, stream_words};
    void* const b1[6] = {x_buf,     dense_buf, dense_buf,
                         dense_buf, dense_buf, vk_ws_buf};
    const uint64_t o1[6] = {x_off, lut_off, d.s0_off,
                            d.s1_off, d.s2_off, vk.zskip_partial.off};
    const uint64_t l1[6] = {x_len, 4096ULL, d.s0_len,
                            d.s1_len, d.s2_len, n_tokens * part_per_tok};
    if (Dispatch(z_k, n_tiles, k_split, gz, sc1, 3, b1, o1, l1, 6, 1) != 0)
      return -1;
    const uint32_t wg_c = (d.n_out + 255u) / 256u;
    const uint64_t y_stride = static_cast<uint64_t>(d.n_out) * 4ULL;
    for (uint32_t t = 0; t < n_tokens; ++t) {
      const uint64_t sc2[3] = {d.n_out, k_split, I32ToU64(add_flag)};
      void* const b2[2] = {vk_ws_buf, y_buf};
      const uint64_t o2[2] = {vk.zskip_partial.off + t * part_per_tok,
                              y_off + t * y_stride};
      const uint64_t l2[2] = {part_per_tok, y_stride};
      int bar = (t + 1u == n_tokens) ? barrier_after : 0;
      if (Dispatch(kernels.tans_bf16_w2_zskip_combine, wg_c, 1, 1, sc2, 3, b2,
                   o2, l2, 2, bar) != 0)
        return -1;
    }
    return 0;
  }

  // v6 native dense BF16-SHK2-4W (codec 5): the .nc16 stores the whole SHK2
  // stream group in place, so no .k1shk2 sidecar is needed. stream0 =
  // init_st[n*3]u16 || orig_row[n]u32 || grp_base[n_grp]u32 || base[base_len]u8
  // (each part 64 B aligned), stream1 = u32 pack stream, stream2 = sm6.
  if (d.codec == NC16_CODEC_BF16_SHK2_4W) {
    const bool is_v7_t = (d.flags & NC16_TD_FLAG_V7_SHK2_B128) != 0;
    const uint32_t shift_mode = static_cast<uint32_t>(d.flags & NC16_BFK2_SHIFT_MASK);
    const uint64_t n = static_cast<uint64_t>(d.n_out);
    const uint64_t k = static_cast<uint64_t>(d.k_in);
    const uint64_t n_grp = is_v7_t ? ((n + 31ULL) / 32ULL) : ((n + 63ULL) / 64ULL);
    const uint64_t ist_off = d.s0_off;
    const uint64_t ist_len = n * 6ULL;  /* init_st[n*3] u16 */
    const uint64_t orow_off = ist_off + nc16_align_up(ist_len, NC16_STREAM_ALIGN);
    const uint64_t orow_len = n * 4ULL;
    const uint64_t gb_off = orow_off + nc16_align_up(orow_len, NC16_STREAM_ALIGN);
    const uint64_t gb_len = (is_v7_t ? (n_grp + 1ULL) : n_grp) * 4ULL;
    const uint64_t base_off = gb_off + nc16_align_up(gb_len, NC16_STREAM_ALIGN);
    const uint64_t base_len =
        (shift_mode == NC16_BFK2_SHIFT_CONST)
            ? 1ULL
            : ((shift_mode == NC16_BFK2_SHIFT_ROW) ? n : k);
    const uint64_t stream_words = d.s1_len / 4ULL;
    void* const bufs[9] = {x_buf,     dense_buf, dense_buf, dense_buf, dense_buf,
                           dense_buf, dense_buf, dense_buf, y_buf};
    const uint64_t offs[9] = {x_off,   lut_off, ist_off,     orow_off, gb_off,
                              base_off, d.s1_off, d.s2_off,   y_off};
    const uint64_t lens[9] = {x_len,     8192ULL,    ist_len,    orow_len, gb_len,
                              base_len, d.s1_len,  d.s2_len,   y_len};
    if (is_v7_t) {
      void* v7_k = nullptr;
      uint32_t kt = 4u;
      if (n_tokens <= 4u && kernels.v7_shk2_verify_k4_b128) {
        v7_k = kernels.v7_shk2_verify_k4_b128;
        kt = 4u;
      } else if (n_tokens <= 8u && kernels.v7_shk2_verify_k8_b128) {
        v7_k = kernels.v7_shk2_verify_k8_b128;
        kt = 8u;
      } else if (kernels.v7_shk2_verify_k16_b128) {
        v7_k = kernels.v7_shk2_verify_k16_b128;
        kt = 16u;
      } else if (kernels.v7_shk2_verify_k8_b128) {
        v7_k = kernels.v7_shk2_verify_k8_b128;
        kt = 8u;
      } else if (kernels.v7_shk2_verify_k4_b128) {
        v7_k = kernels.v7_shk2_verify_k4_b128;
        kt = 4u;
      }
      if (!v7_k) {
        SetDecodeError("v7 SHK2_4W dense: v7_shk2_verify_k*_b128 not loaded");
        return -1;
      }
      const uint32_t gx = static_cast<uint32_t>((n + 127ULL) / 128ULL);
      const uint32_t gy = (n_tokens + kt - 1u) / kt;
      const uint64_t sc_vk[7] = {n,
                                 k,
                                 n_tokens,
                                 stream_words,
                                 I32ToU64(add_flag),
                                 I32ToU64(static_cast<int32_t>(shift_mode)),
                                 base_len};
      return Dispatch(v7_k, gx, gy, 1, sc_vk, 7, bufs, offs, lens, 9,
                      barrier_after);
    }
    if (!kernels.sfc_bf16_shk2_gemv) {
      SetDecodeError("v6 SHK2_4W dense: sfc_bf16_shk2_gemv not loaded");
      return -1;
    }
    if (n_tokens > 1u) {
      void* vk_k = nullptr;
      uint32_t kt = 4u;
      if (n_tokens <= 4u && kernels.vk_v6_shk2_k4) {
        vk_k = kernels.vk_v6_shk2_k4;
        kt = 4u;
      } else if (n_tokens <= 8u && kernels.vk_v6_shk2_k8) {
        vk_k = kernels.vk_v6_shk2_k8;
        kt = 8u;
      } else if (kernels.vk_v6_shk2_k16) {
        vk_k = kernels.vk_v6_shk2_k16;
        kt = 16u;
      } else if (kernels.vk_v6_shk2_k8) {
        vk_k = kernels.vk_v6_shk2_k8;
        kt = 8u;
      } else if (kernels.vk_v6_shk2_k4) {
        vk_k = kernels.vk_v6_shk2_k4;
        kt = 4u;
      }
      if (vk_k) {
        const uint32_t gx = static_cast<uint32_t>((n + 127ULL) / 128ULL);
        const uint32_t gy = (n_tokens + kt - 1u) / kt;
        const uint64_t sc_vk[7] = {n,
                                   k,
                                   n_tokens,
                                   stream_words,
                                   I32ToU64(add_flag),
                                   I32ToU64(static_cast<int32_t>(shift_mode)),
                                   base_len};
        return Dispatch(vk_k, gx, gy, 1, sc_vk, 7, bufs, offs, lens, 9,
                        barrier_after);
      }
    }
    const uint64_t sc[6] = {n, k, stream_words, I32ToU64(add_flag),
                            I32ToU64(static_cast<int32_t>(shift_mode)), base_len};
    // #1067: sfc_bf16_shk2_gemv upgraded to workgroup_size(128) (2 groups/WG);
    // host grid x must match the kernel's internal (n + 127) / 128.
    const uint32_t wg = static_cast<uint32_t>((n + 127ULL) / 128ULL);
    return Dispatch(kernels.sfc_bf16_shk2_gemv, wg, n_tokens, 1, sc, 6, bufs,
                    offs, lens, 9, barrier_after);
  }

  // v6 native dense BF16-DWZ-48 (codec 10): column-wise zero-skip w2 read
  // straight out of the .nc16 (stream0 = col_off[K]u32 || col_ml[K]u16 ||
  // base_col[K]u8, stream1 = column tiles + sentinel, stream2 = sm6).
  // One fused wave32 dispatch, then the shared k-split combine. The DWZ-48
  // kernel structurally produces [k_split][12*4*64=3072] f32 partials and
  // reads x as a single [k_dim] token, so this path requires n_out == 3072
  // and n_tokens == 1. The combine writes y into ws_buf (its y binding is
  // hardwired to the decode workspace), so y_buf must be ws_buf; default
  // combine_mode 0 writes the raw sum to y_ws (matching every other dense
  // codec), while callers that omit a following DispatchWriteStreams (e.g.
  // dense mlp_w2) explicitly pass combine_mode 2 to fuse hc_write_streams.
  if (d.codec == NC16_CODEC_BF16_DWZ48) {
    if (!kernels.nc16_dwz48_w2_zskip || !kernels.k1_ksplit_combine) {
      SetDecodeError("v6 DWZ-48 dense w2: kernel not loaded");
      return -1;
    }
    if (d.n_out != 3072u) {
      SetDecodeError("v6 DWZ-48 dense w2: n_out must be 3072 (kernel partial layout)");
      return -1;
    }
    // K=1 fast path (normal decode) requires y in the decode workspace:
    // DispatchK1Combine hardwires ws_buf bindings. verify-K calls (any
    // k_cur, x/y in vk_ws_buf) take the per-token loop below, which runs
    // the same kernel with the same k_split and combine order, so each
    // token is bit-identical to a solo K=1 step on that token.
    const bool k1_fast_path = (n_tokens == 1u && y_buf == ws_buf);
    if (!k1_fast_path && !vk_ws_buf) {
      SetDecodeError("v6 DWZ-48 dense w2: y buffer must be the decode workspace");
      return -1;
    }
    const uint32_t ks = Dwz48Ks();
    const uint32_t gx = (ks + 3u) / 4u;
    const uint64_t p_len = static_cast<uint64_t>(gx) * 3072ULL * 4ULL;
    if (ws.k1_ks_partial.len < p_len) {
      SetDecodeError("v6 DWZ-48 dense w2: k1_ks_partial workspace too small");
      return -1;
    }
    const uint64_t k = static_cast<uint64_t>(d.k_in);
    const uint64_t col_off_len = k * 4ULL;
    const uint64_t base_col_off =
        d.s0_off + nc16_align_up(col_off_len, NC16_STREAM_ALIGN) +
        nc16_align_up(k * 2ULL, NC16_STREAM_ALIGN);
    const uint64_t sc[3] = {k, d.s1_len / 4ULL, ks};
    if (k1_fast_path) {
      void* const bufs[7] = {x_buf, dense_buf, dense_buf, dense_buf,
                             dense_buf, dense_buf, ws_buf};
      const uint64_t offs[7] = {x_off,          lut_off,     d.s0_off,
                                base_col_off,   d.s1_off,    d.s2_off,
                                ws.k1_ks_partial.off};
      const uint64_t lens[7] = {x_len,       4096ULL,    col_off_len,
                                k,           d.s1_len,   d.s2_len,
                                p_len};
      if (Dispatch(kernels.nc16_dwz48_w2_zskip, gx, 1, 1, sc, 3, bufs, offs,
                   lens, 7, 1) != 0)
        return -1;
      const nc16_buf_slice_t empty_wl{0, 0};
      const nc16_buf_slice_t y_slice{y_off, y_len};
      return DispatchK1Combine(3072u, gx, combine_mode, ws.k1_ks_partial,
                                ws.upd, (wl && wl->len > 0) ? *wl : empty_wl,
                                (rl && rl->len > 0) ? *rl : empty_wl, y_slice,
                                barrier_after);
    }
    // verify-K path (any k_cur with x/y in vk_ws_buf, including k_cur==1):
    // per-token loop reusing the SAME kernel,
    // the SAME k_split (Dwz48Ks) and the SAME 4-split-LDS-reduction combine
    // order as K=1, so every token's y is bit-identical to a solo K=1 step
    // on that token. partials reuse ws.k1_ks_partial across tokens, ordered
    // by the barrier after each dispatch. x/y are token-major [K, dim].
    const uint64_t x_tok = k * 4ULL;
    const uint64_t y_tok = 3072ULL * 4ULL;
    if (x_len < static_cast<uint64_t>(n_tokens) * x_tok ||
        y_len < static_cast<uint64_t>(n_tokens) * y_tok) {
      SetDecodeError("v6 DWZ-48 dense w2: verify x/y slices too small");
      return -1;
    }
    // wl/rl fallback mirrors DispatchK1Combine exactly (kvalues_mxfp4 on
    // param_f32_buf) so the combine binding is byte-identical to K=1.
    const nc16_buf_slice_t safe_wl = (wl && wl->len > 0) ? *wl : kvalues_mxfp4;
    const nc16_buf_slice_t safe_rl = (rl && rl->len > 0) ? *rl : kvalues_mxfp4;
    // Batched 1x-weight-read union-active DWZ-48 verify-K fast path!
    // Uses k_split=320 (n_part=80, matching K=1!) when vk.zskip_partial fits, else 128/32.
    if (n_tokens > 1u &&
        (kernels.vk_v6_dwz48_vk_fast || kernels.vk_v6_dwz48_w2_zskip) &&
        vk_ws_buf) {
      const uint32_t vk_dwz_ks =
          (vk.zskip_partial.len >=
           static_cast<uint64_t>(n_tokens) * 80ULL * 3072ULL * 4ULL)
              ? 320u
              : 128u;
      const uint32_t vk_dwz_part = (vk_dwz_ks + 3u) / 4u;
      const uint64_t part_tok =
          static_cast<uint64_t>(vk_dwz_part) * 3072ULL * 4ULL;
      const uint64_t part_all = static_cast<uint64_t>(n_tokens) * part_tok;
      if (vk.zskip_partial.len >= part_all) {
        void* const z_bufs[7] = {x_buf,     dense_buf, dense_buf, dense_buf,
                                 dense_buf, dense_buf, vk_ws_buf};
        const uint64_t z_offs[7] = {x_off,        lut_off,  d.s0_off,
                                    base_col_off, d.s1_off, d.s2_off,
                                    vk.zskip_partial.off};
        const uint64_t z_lens[7] = {static_cast<uint64_t>(n_tokens) * x_tok,
                                    4096ULL,
                                    col_off_len,
                                    k,
                                    d.s1_len,
                                    d.s2_len,
                                    part_all};
        if (n_tokens <= 8u && kernels.vk_v6_dwz48_vk8) {
          const uint64_t sc_vk[4] = {k, n_tokens, d.s1_len / 4ULL, vk_dwz_part};
          if (Dispatch(kernels.vk_v6_dwz48_vk8, vk_dwz_part, 1, 1, sc_vk, 4,
                       z_bufs, z_offs, z_lens, 7, 1) != 0)
            return -1;
        } else if (kernels.vk_v6_dwz48_vk_fast) {
          const uint32_t gy = (n_tokens + 15u) / 16u;
          const uint64_t sc_vk[4] = {k, n_tokens, d.s1_len / 4ULL, vk_dwz_part};
          if (Dispatch(kernels.vk_v6_dwz48_vk_fast, vk_dwz_part, gy, 1, sc_vk,
                       4, z_bufs, z_offs, z_lens, 7, 1) != 0)
            return -1;
        } else {
          const uint32_t gy = (n_tokens + 3u) / 4u;
          const uint64_t sc_vk[4] = {k, n_tokens, d.s1_len / 4ULL, vk_dwz_ks};
          if (Dispatch(kernels.vk_v6_dwz48_w2_zskip, vk_dwz_part, gy, 1, sc_vk,
                       4, z_bufs, z_offs, z_lens, 7, 1) != 0)
            return -1;
        }
        const uint64_t c_sc_vk[4] = {3072ULL, static_cast<uint64_t>(vk_dwz_part),
                                     I32ToU64(combine_mode),
                                     F32ToU64(clamp_relu2)};
        if (kernels.vk_v6_ksplit_combine) {
          void* const c_bufs[6] = {vk_ws_buf,     vk_ws_buf,
                                   param_f32_buf, param_f32_buf,
                                   vk_ws_buf,     y_buf};
          const uint64_t c_offs[6] = {vk.zskip_partial.off, vk.upd.off,
                                      safe_wl.off,          safe_rl.off,
                                      vk.streams.off,       y_off};
          const uint64_t c_lens[6] = {part_all,
                                      static_cast<uint64_t>(n_tokens) * y_tok,
                                      safe_wl.len,
                                      safe_rl.len,
                                      static_cast<uint64_t>(n_tokens) * 3ULL * y_tok,
                                      static_cast<uint64_t>(n_tokens) * y_tok};
          return Dispatch(kernels.vk_v6_ksplit_combine, (3072u + 63u) / 64u,
                          n_tokens, 1, c_sc_vk, 4, c_bufs, c_offs, c_lens, 6,
                          barrier_after);
        }
        for (uint32_t t = 0; t < n_tokens; ++t) {
          void* const c_bufs[6] = {vk_ws_buf,      vk_ws_buf,
                                   param_f32_buf,  param_f32_buf,
                                   vk_ws_buf,      y_buf};
          const uint64_t c_offs[6] = {
              vk.zskip_partial.off + static_cast<uint64_t>(t) * part_tok,
              vk.upd.off + static_cast<uint64_t>(t) * y_tok,
              safe_wl.off,
              safe_rl.off,
              vk.streams.off + static_cast<uint64_t>(t) * 3ULL * y_tok,
              y_off + static_cast<uint64_t>(t) * y_tok};
          const uint64_t c_lens[6] = {part_tok, y_tok, safe_wl.len,
                                      safe_rl.len, 3ULL * y_tok, y_tok};
          const int bar = (t + 1u == n_tokens) ? barrier_after : 0;
          if (Dispatch(kernels.k1_ksplit_combine, (3072u + 63u) / 64u, 1, 1,
                       c_sc_vk, 4, c_bufs, c_offs, c_lens, 6, bar) != 0)
            return -1;
        }
        return 0;
      }
    }
    const uint64_t c_sc[4] = {3072ULL, static_cast<uint64_t>(gx),
                              I32ToU64(combine_mode), F32ToU64(clamp_relu2)};
    for (uint32_t t = 0; t < n_tokens; ++t) {
      void* const z_bufs[7] = {x_buf, dense_buf, dense_buf, dense_buf,
                               dense_buf, dense_buf, ws_buf};
      const uint64_t z_offs[7] = {
          x_off + static_cast<uint64_t>(t) * x_tok, lut_off, d.s0_off,
          base_col_off, d.s1_off, d.s2_off, ws.k1_ks_partial.off};
      const uint64_t z_lens[7] = {x_tok, 4096ULL, col_off_len,
                                  k, d.s1_len, d.s2_len, p_len};
      if (Dispatch(kernels.nc16_dwz48_w2_zskip, gx, 1, 1, sc, 3, z_bufs,
                   z_offs, z_lens, 7, 1) != 0)
        return -1;
      // combine straight into y_buf + t*3072*4; add/streams bind the
      // per-token vk slices (only read for combine_mode >= 2/3).
      void* const c_bufs[6] = {ws_buf,   vk_ws_buf ? vk_ws_buf : ws_buf,
                               param_f32_buf, param_f32_buf,
                               vk_ws_buf ? vk_ws_buf : ws_buf, y_buf};
      const uint64_t c_offs[6] = {
          ws.k1_ks_partial.off,
          vk_ws_buf ? vk.upd.off + static_cast<uint64_t>(t) * y_tok
                    : ws.upd.off,
          safe_wl.off,
          safe_rl.off,
          vk_ws_buf ? vk.streams.off + static_cast<uint64_t>(t) * 3ULL * y_tok
                    : ws.streams.off,
          y_off + static_cast<uint64_t>(t) * y_tok};
      const uint64_t c_lens[6] = {p_len,
                                  vk_ws_buf ? y_tok : ws.upd.len,
                                  safe_wl.len,
                                  safe_rl.len,
                                  vk_ws_buf ? 3ULL * y_tok : ws.streams.len,
                                  y_tok};
      const int bar = (t + 1u == n_tokens) ? barrier_after : 1;
      if (Dispatch(kernels.k1_ksplit_combine, (3072u + 63u) / 64u, 1, 1,
                   c_sc, 4, c_bufs, c_offs, c_lens, 6, bar) != 0)
        return -1;
    }
    return 0;
  }

  SetDecodeError("unsupported dense codec=" + std::to_string(d.codec));
  return -1;
}

int DecodeContext::DispatchDenseLinear(const nc16_dense_lin_desc_t& d,
                        const nc16_buf_slice_t& x_ws,
                        const nc16_buf_slice_t& y_ws, int32_t add_flag,
                        int barrier_after,
                        const nc16_buf_slice_t* wl,
                        const nc16_buf_slice_t* rl,
                        int32_t combine_mode) {
  return DispatchDenseLinearEx(d, ws_buf, x_ws.off, x_ws.len, ws_buf,
                               y_ws.off, y_ws.len, 1u, add_flag,
                               barrier_after, wl, rl, combine_mode);
}

int DecodeContext::DispatchReadStreamsRmsNorm(const nc16_buf_slice_t& read_logit,
                               const nc16_buf_slice_t& norm_w,
                               const nc16_buf_slice_t& out_ws,
                               int barrier_after) {
  const uint64_t sc[2] = {dim, F32ToU64(rms_eps)};
  void* const bufs[4] = {ws_buf, param_f32_buf, dense_buf, ws_buf};
  const uint64_t offs[4] = {ws.streams.off, read_logit.off, norm_w.off,
                            out_ws.off};
  const uint64_t lens[4] = {ws.streams.len, read_logit.len, norm_w.len,
                            out_ws.len};
  void* k = (enable_k1_megakernels && kernels.k1_hc_read_norm)
                ? kernels.k1_hc_read_norm
                : kernels.read_streams_rmsnorm;
  return Dispatch(k, 1, 1, 1, sc, 2, bufs, offs, lens, 4, barrier_after);
}

int DecodeContext::DispatchReadStreamsRmsNormDual(
    const nc16_buf_slice_t& rl0, const nc16_buf_slice_t& nw0,
    const nc16_buf_slice_t& out0, const nc16_buf_slice_t& rl1,
    const nc16_buf_slice_t& nw1, const nc16_buf_slice_t& out1,
    int barrier_after) {
  if (!enable_k1_megakernels || !kernels.k1_hc_read_norm_dual) {
    if (DispatchReadStreamsRmsNorm(rl0, nw0, out0, 0) != 0) return -1;
    return DispatchReadStreamsRmsNorm(rl1, nw1, out1, barrier_after);
  }
  const uint64_t sc[2] = {dim, F32ToU64(rms_eps)};
  void* const bufs[7] = {ws_buf,       param_f32_buf, dense_buf, ws_buf,
                         param_f32_buf, dense_buf,     ws_buf};
  const uint64_t offs[7] = {ws.streams.off, rl0.off, nw0.off, out0.off,
                            rl1.off,          nw1.off, out1.off};
  const uint64_t lens[7] = {ws.streams.len, rl0.len, nw0.len, out0.len,
                            rl1.len,        nw1.len, out1.len};
  return Dispatch(kernels.k1_hc_read_norm_dual, 1, 1, 1, sc, 2, bufs, offs,
                  lens, 7, barrier_after);
}

int DecodeContext::MaybeCaptureTap(int32_t tap_slot, int barrier_after) {
  if (!tap_capture_enabled || tap_slot < 0 || tap_slot > 4) return 0;
  if (!kernels.tap_copy || gpu_tap_xnorm_off == 0) return 0;
  tap_valid_mask |= (1u << static_cast<uint32_t>(tap_slot));
  const uint64_t sc[1] = {static_cast<uint64_t>(dim)};
  void* const bufs[2] = {ws_buf, k1_aux_buf};
  const uint64_t offs[2] = {
      ws.x_norm.off,
      gpu_tap_xnorm_off + static_cast<uint64_t>(tap_slot) * 3072ULL * 4ULL};
  const uint64_t lens[2] = {ws.x_norm.len, 3072ULL * 4ULL};
  return Dispatch(kernels.tap_copy, (dim + 255u) / 256u, 1, 1, sc, 1, bufs,
                  offs, lens, 2, barrier_after);
}

int DecodeContext::VkMaybeCaptureTap(uint32_t tok_idx, int32_t tap_slot,
                                     int barrier_after) {
  if (!tap_capture_enabled || tap_slot < 0 || tap_slot > 4) return 0;
  if (!vk_ws_buf || !kernels.tap_copy || gpu_tap_xnorm_off == 0) return 0;
  tap_valid_mask |= (1u << static_cast<uint32_t>(tap_slot));
  const uint64_t row_bytes = static_cast<uint64_t>(dim) * 4ULL;
  const uint64_t sc[1] = {static_cast<uint64_t>(dim)};
  void* const bufs[2] = {vk_ws_buf, k1_aux_buf};
  const uint64_t offs[2] = {
      vk.x_norm.off + static_cast<uint64_t>(tok_idx) * row_bytes,
      gpu_tap_xnorm_off + static_cast<uint64_t>(tap_slot) * 3072ULL * 4ULL};
  const uint64_t lens[2] = {row_bytes, 3072ULL * 4ULL};
  return Dispatch(kernels.tap_copy, (dim + 255u) / 256u, 1, 1, sc, 1, bufs,
                  offs, lens, 2, barrier_after);
}

int DecodeContext::VkCaptureTapRows(uint32_t k_cur, int32_t tap_slot,
                                    int barrier_after) {
  if (!tap_capture_enabled || tap_slot < 0 || tap_slot > 4) return 0;
  if (!vk_ws_buf || !kernels.tap_copy || gpu_tap_xnorm_off == 0) return 0;
  const uint32_t n_cap = std::min<uint32_t>(std::max<uint32_t>(k_cur, 1u), 16u);
  if (gpu_vk_tap_xnorm_off == 0) {
    return VkMaybeCaptureTap(0u, tap_slot, barrier_after);
  }
  tap_valid_mask |= (1u << static_cast<uint32_t>(tap_slot));
  const uint64_t row_bytes = static_cast<uint64_t>(dim) * 4ULL;
  const uint64_t sc[1] = {static_cast<uint64_t>(dim)};
  void* const bufs[2] = {vk_ws_buf, k1_aux_buf};
  const uint64_t lens[2] = {row_bytes, 3072ULL * 4ULL};
  for (uint32_t t = 0; t < n_cap; ++t) {
    const uint64_t offs[2] = {
        vk.x_norm.off + static_cast<uint64_t>(t) * row_bytes,
        gpu_vk_tap_xnorm_off +
            (static_cast<uint64_t>(t) * 5ULL + static_cast<uint64_t>(tap_slot)) *
                3072ULL * 4ULL};
    const int bar = (t + 1u == n_cap) ? barrier_after : 0;
    if (Dispatch(kernels.tap_copy, (dim + 255u) / 256u, 1, 1, sc, 1, bufs, offs,
                 lens, 2, bar) != 0) {
      return -1;
    }
  }
  return 0;
}

int32_t DecodeContext::TapSlotForSubIdx(int32_t sub_idx) {
  switch (sub_idx) {
    case 5: return 0;
    case 21: return 1;
    case 39: return 2;
    case 57: return 3;
    default: return -1;
  }
}

int DecodeContext::DispatchWriteStreams(const nc16_buf_slice_t& write_logit,
                         const nc16_buf_slice_t& ret_logit,
                         int barrier_after) {
  const uint32_t gx = (dim + 255u) / 256u;
  const uint64_t sc[1] = {dim};
  void* const bufs[4] = {ws_buf, ws_buf, param_f32_buf, param_f32_buf};
  const uint64_t offs[4] = {ws.streams.off, ws.upd.off, write_logit.off,
                            ret_logit.off};
  const uint64_t lens[4] = {ws.streams.len, ws.upd.len, write_logit.len,
                            ret_logit.len};
  return Dispatch(kernels.write_streams, gx, 1, 1, sc, 1, bufs, offs, lens, 4,
                  barrier_after);
}

int DecodeContext::DispatchMaybeAbliterate(const nc16_block_desc_t& b, int32_t abliterate) {
  if (!abliterate || !ablit_buf) {
    return 0;
  }
  if (b.ablit_v2 && kernels.abliterate_v2 && b.ablit_det_slice.len != 0 &&
      b.ablit_basis_slice.len != 0 && b.ablit_anchor_slice.len != 0) {
    // NCAB v2 (CG-NPA-RMD): per-block/per-stream params, decoupled
    // 2-signal cosine gate -> 0-write early exit when closed.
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
    void* const bufs[4] = {ws_buf, ablit_buf, ablit_buf, ablit_buf};
    const uint64_t offs[4] = {ws.streams.off, b.ablit_det_slice.off,
                              b.ablit_basis_slice.off,
                              b.ablit_anchor_slice.off};
    const uint64_t lens[4] = {ws.streams.len, b.ablit_det_slice.len,
                              b.ablit_basis_slice.len,
                              b.ablit_anchor_slice.len};
    return Dispatch(kernels.abliterate_v2, 1, 1, 1, sc, 11, bufs, offs, lens,
                    4, 1);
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
  void* const bufs[2] = {ws_buf, ablit_buf};
  const uint64_t offs[2] = {ws.streams.off, b.ablit_slice.off};
  const uint64_t lens[2] = {ws.streams.len, b.ablit_slice.len};
  return Dispatch(kernels.abliterate, 3, 1, 1, sc, 6, bufs, offs, lens, 2, 1);
}

}  // namespace nc16_decode_internal
#pragma GCC visibility pop
