// Copyright 2026 NemoChonk-16G Contributors
// nc16_v6_moe.cc: modular split of nc16_decode_step.cc (behavior-identical).
#include "nc16_decode_internal.h"

#pragma GCC visibility push(hidden)
namespace nc16_decode_internal {

bool DecodeContext::IsV5Slab(const nc16_expert_slab_hdr_t& hdr) const {
  return !Nc16IsV6Family(archive_version) &&
         (hdr.flags & NC16_SLAB_FLAG_W1_V5_QUAD8) != 0;
}

bool DecodeContext::UseCompactMoe(const nc16_expert_slab_hdr_t& hdr) const {
  return !IsV5Slab(hdr) &&
         kernels.tans_mxfp4_w1_act_compact != nullptr &&
         kernels.tans_mxfp4_w2_raw_compact != nullptr &&
         ws.chunk_cnt.len > 0 && ws.chunk_col.len > 0 &&
         ws.chunk_val.len > 0 && (hdr.flags & NC16_SLAB_FLAG_W2_RAW_KM) != 0;
}

bool DecodeContext::IsV6Slab(const nc16_expert_slab_hdr_t& hdr) const {
  return Nc16IsV6Family(archive_version) &&
         (hdr.flags & NC16_SLAB_FLAG_V6_HUF_PAIR_W1) != 0;
}

bool DecodeContext::V6RangeOk(uint64_t off, uint64_t len, uint64_t lo, uint64_t hi) {
  return off >= lo && off <= hi && len <= hi - off;
}

uint32_t DecodeContext::V6SlotBase(const SlotDispatchInfo* subset, uint32_t count) {
  if (count == 0) return 0;
  if (count == v6_last_count) {
    bool same = true;
    for (uint32_t i = 0; i < count; ++i) {
      if (subset[i].item_id != v6_last_items[i]) { same = false; break; }
    }
    if (same) return v6_last_base;
  }
  if (count > kV6MoeMaxSubset || v6_next_slot + count > kV6MoeMaxSubset) {
    SetDecodeError("v6 moe subset exceeds physical slot capacity");
    return UINT32_MAX;
  }
  const uint32_t base = v6_next_slot;
  v6_next_slot += count;
  v6_last_base = base;
  v6_last_count = count;
  for (uint32_t i = 0; i < count; ++i) v6_last_items[i] = subset[i].item_id;
  return base;
}

uint64_t DecodeContext::V6W2ExtentBase(const SlotDispatchInfo& si, nc16_v6_w2_hdr_t* out,
                        uint64_t* out_slab_bytes) const {
  const int32_t iid = si.item_id;
  if (iid < 0 || static_cast<size_t>(iid) >= expert_toc.size()) {
    SetDecodeError("v6 moe bad item_id");
    return UINT64_MAX;
  }
  const auto& ed = expert_toc[static_cast<size_t>(iid)];
  if ((si.hdr.flags & NC16_SLAB_FLAG_V6_SPLIT_W1W2) == 0 ||
      (si.hdr.flags & NC16_SLAB_FLAG_V6_W2_PAGED4K) == 0) {
    SetDecodeError("v6 moe slab missing SPLIT_W1W2/W2_PAGED4K flags");
    return UINT64_MAX;
  }
  const uint64_t s_base = SlotBaseOff(si.slab_slot);
  const uint64_t slab_bytes = ed.slab_bytes;
  const uint64_t w1_ext = SlabW1ExtentBytes(si.hdr);
  if (w1_ext > slab_bytes || s_base + slab_bytes > slab_pool_bytes) {
    SetDecodeError("v6 moe slab extent outside slab pool");
    return UINT64_MAX;
  }
  const uint64_t w2_base = s_base + w1_ext;
  if (!V6RangeOk(w2_base, kV6MoeW2V6HeaderBytes, s_base, s_base + slab_bytes)) {
    SetDecodeError("v6 w2 extent header outside slab extent");
    return UINT64_MAX;
  }
  std::memcpy(out, slab_pool_host + w2_base, kV6MoeW2V6HeaderBytes);
  if (out->magic != NC16_V6_W2_MAGIC) {
    SetDecodeError("v6 w2 extent magic mismatch");
    return UINT64_MAX;
  }
  if (out->n_alive != si.hdr.n_alive) {
    SetDecodeError("v6 w2 header n_alive mismatch");
    return UINT64_MAX;
  }
  *out_slab_bytes = slab_bytes;
  return w2_base;
}

int DecodeContext::DispatchMoeV6E8m0Scales(const SlotDispatchInfo* subset, uint32_t count,
                            uint32_t base, bool do_w1, bool do_w2,
                            int barrier_after) {
  if (count == 0 || (!do_w1 && !do_w2)) return 0;
  if (!kernels.tans_e8m0_v5_decode) {
    SetDecodeError("missing nc16_tans_e8m0_v5_decode kernel for v6 moe");
    return -1;
  }
  if ((do_w1 && ws.v5_w1_scales.len < (uint64_t)(base + count) * kV6MoeW1ScalesBytes) ||
      (do_w2 && ws.v5_w2_scales.len < (uint64_t)(base + count) * kV6MoeW2ScalesBytes) ||
      ws.v5_sc_desc.len < (184u + count) * 64ULL) {
    SetDecodeError("v6 moe e8m0 workspace slices too small");
    return -1;
  }
  for (uint32_t idx = 0; idx < count; ++idx) {
    const auto& si = subset[idx];
    const uint32_t phys = base + idx;
    const uint64_t s_base = SlotBaseOff(si.slab_slot);
    if (do_w1) {
      const uint16_t tbl = si.hdr.tbl_w1_scale;
      const uint16_t tbl1 = si.hdr.tbl_w1_scale_ctx1;
      if (tbl >= NC16_DECODE_MAX_TABLES || !lut_valid[tbl] ||
          tbl1 >= NC16_DECODE_MAX_TABLES || !lut_valid[tbl1] ||
          lut_offs[tbl1] != lut_offs[tbl] + 1024ULL ||
          lut_offs[tbl] + 2048ULL > dense_buf_bytes) {
        SetDecodeError("invalid v6 w1 e8m0 table triple staging");
        return -1;
      }
      const uint32_t na = si.hdr.n_alive;
      const uint32_t n_grp = (na + 63u) / 64u;
      const uint32_t out_rows = n_grp * 24u;
      const uint64_t w1_ext = SlabW1ExtentBytes(si.hdr);
      if (na == 0 || na > 4096u || si.hdr.w1_scales_len < 64u ||
          !V6RangeOk(s_base + si.hdr.w1_scales_off, si.hdr.w1_scales_len,
                     s_base, s_base + w1_ext)) {
        SetDecodeError("v6 w1 scales payload out of w1 extent");
        return -1;
      }
      uint8_t* out_host = ws_host + ws.v5_w1_scales.off +
                          (uint64_t)phys * kV6MoeW1ScalesBytes;
      if ((si.hdr.flags & NC16_SLAB_FLAG_V6_SCALES_TANS) == 0) {
        // Raw scales: payload is sorted [na,24]; expand on CPU to the
        // [n_grp,24,64] kernel layout (mirror of pack_w1_scales_tans:
        // base-pad rows to n_grp*64, then coal[(g*24+b)*64+l] =
        // pad[(g*64+l)*24+b]).
        if (si.hdr.w1_scales_len != (uint64_t)na * 24u) {
          SetDecodeError("v6 raw w1 scales length mismatch");
          return -1;
        }
        const uint8_t* sorted = slab_pool_host + s_base + si.hdr.w1_scales_off;
        const uint8_t pad_val = static_cast<uint8_t>(si.hdr.w1_base_e8m0);
        for (uint32_t g = 0; g < n_grp; ++g) {
          for (uint32_t b = 0; b < 24u; ++b) {
            for (uint32_t l = 0; l < 64u; ++l) {
              const uint32_t row = g * 64u + l;
              out_host[(g * 24u + b) * 64u + l] =
                  row < na ? sorted[row * 24u + b] : pad_val;
            }
          }
        }
        continue;
      }
      const uint64_t init_off = s_base + si.hdr.w1_scales_off;
      const uint64_t sc_u16_len = (si.hdr.w1_scales_len - 64u) / 2u;
      if (sc_u16_len < 256u) {
        SetDecodeError("v6 w1 scales stream too short for e8m0 kernel");
        return -1;
      }
      const uint64_t sc_desc_off = ws.v5_sc_desc.off + (uint64_t)phys * 64ULL;
      int32_t* sd = reinterpret_cast<int32_t*>(ws_host + sc_desc_off);
      sd[0] = static_cast<int32_t>(out_rows);
      sd[1] = sd[2] = sd[3] = 0;
      sd[4] = 24;  // n_blk_reset: order-1 2-ctx (matches pack_w1_scales_tans)
      sd[5] = static_cast<int32_t>(si.hdr.w1_base_e8m0);
      const uint64_t sc[3] = {64ULL, sc_u16_len, static_cast<uint64_t>(out_rows)};
      void* const bufs[5] = {ws_buf, dense_buf, slab_pool_buf, slab_pool_buf, ws_buf};
      const uint64_t offs[5] = {sc_desc_off, lut_offs[tbl], init_off,
                                init_off + 64ULL,
                                ws.v5_w1_scales.off +
                                    (uint64_t)phys * kV6MoeW1ScalesBytes};
      const uint64_t lens[5] = {24ULL, 2048ULL, 64ULL,
                                si.hdr.w1_scales_len - 64ULL,
                                static_cast<uint64_t>(out_rows) * 64ULL};
      if (Dispatch(kernels.tans_e8m0_v5_decode, 1, 1, 1, sc, 3, bufs, offs,
                   lens, 5, /*barrier_after=*/0) != 0)
        return -1;
    }
    if (do_w2) {
      nc16_v6_w2_hdr_t w2h;
      uint64_t slab_bytes = 0;
      const uint64_t w2_base = V6W2ExtentBase(si, &w2h, &slab_bytes);
      if (w2_base == UINT64_MAX) return -1;
      const uint64_t w2_hi = s_base + slab_bytes;
      const uint16_t tbl = si.hdr.tbl_w2_scale;
      if (tbl >= NC16_DECODE_MAX_TABLES || !lut_valid[tbl] ||
          lut_offs[tbl] + 2048ULL > dense_buf_bytes) {
        SetDecodeError("invalid v6 w2 e8m0 table id");
        return -1;
      }
      if (!V6RangeOk(w2_base + w2h.scales_off, w2h.scales_len, w2_base, w2_hi) ||
          w2h.scales_off < kV6MoeW2V6HeaderBytes || w2h.scales_len < 64u) {
        SetDecodeError("v6 w2 scales payload out of w2 extent");
        return -1;
      }
      uint8_t* out_host = ws_host + ws.v5_w2_scales.off +
                          (uint64_t)phys * kV6MoeW2ScalesBytes;
      if (w2h.scales_codec == 0u) {
        if (w2h.scales_len != kV6MoeW2ScalesBytes) {
          SetDecodeError("v6 raw w2 scales length mismatch");
          return -1;
        }
        std::memcpy(out_host, slab_pool_host + w2_base + w2h.scales_off,
                    kV6MoeW2ScalesBytes);
        continue;
      }
      if (w2h.scales_codec != 1u) {
        SetDecodeError("v6 w2 scales unknown codec");
        return -1;
      }
      const uint64_t init_off = w2_base + w2h.scales_off;
      const uint64_t sc_u16_len = (w2h.scales_len - 64u) / 2u;
      if (sc_u16_len < 256u) {
        SetDecodeError("v6 w2 scales stream too short for e8m0 kernel");
        return -1;
      }
      const uint64_t sc_desc_off =
          ws.v5_sc_desc.off + (160u + phys) * 64ULL;
      int32_t* sd = reinterpret_cast<int32_t*>(ws_host + sc_desc_off);
      sd[0] = 1536;  // out_rows: 768*128 bytes / 64
      sd[1] = sd[2] = sd[3] = 0;
      sd[4] = 0;     // n_blk_reset: order-0
      sd[5] = 255;   // base_e8m0 (matches pack_w2_scales_tans)
      const uint64_t sc[3] = {64ULL, sc_u16_len, 1536ULL};
      void* const bufs[5] = {ws_buf, dense_buf, slab_pool_buf, slab_pool_buf, ws_buf};
      const uint64_t offs[5] = {sc_desc_off, lut_offs[tbl], init_off,
                                init_off + 64ULL,
                                ws.v5_w2_scales.off +
                                    (uint64_t)phys * kV6MoeW2ScalesBytes};
      const uint64_t lens[5] = {24ULL, 2048ULL, 64ULL,
                                w2h.scales_len - 64ULL,
                                static_cast<uint64_t>(kV6MoeW2ScalesBytes)};
      if (Dispatch(kernels.tans_e8m0_v5_decode, 1, 1, 1, sc, 3, bufs, offs,
                   lens, 5, /*barrier_after=*/0) != 0)
        return -1;
    }
  }
  if (barrier_after) {
    perf.gpu_barriers++;  // #1091: explicit barrier recording
    if (nc16_hal_batch_barrier(hal) != 0) {
      SetDecodeError(nc16_hal_last_error());
      return -1;
    }
  }
  return 0;
}

uint32_t DecodeContext::V6StageTopEntry(const SlotDispatchInfo& si, uint32_t phys) {
  const int32_t iid = si.item_id;
  if (iid < 0 || static_cast<size_t>(iid) >= expert_toc.size() ||
      si.slot_k < 0 || static_cast<uint32_t>(si.slot_k) >= topk) {
    SetDecodeError("v6 moe bad item_id/slot_k");
    return UINT32_MAX;
  }
  const uint32_t eid = expert_toc[static_cast<size_t>(iid)].expert_idx;
  if (eid >= n_experts) {
    SetDecodeError("v6 moe expert id out of range");
    return UINT32_MAX;
  }
  *reinterpret_cast<int32_t*>(ws_host + ws.v6_top_ids.off + (uint64_t)phys * 4ULL) =
      static_cast<int32_t>(eid);
  *reinterpret_cast<float*>(ws_host + ws.v6_top_w.off + (uint64_t)phys * 4ULL) =
      WsF32(ws.top_w)[si.slot_k];
  return eid;
}

int DecodeContext::DispatchMoeV6HufPairW1(const SlotDispatchInfo* subset, uint32_t count,
                           uint32_t base, int barrier_after_last) {
  if (count == 0) return 0;
  if (!kernels.sfc_mx4_huf_pair_w1) {
    SetDecodeError("missing sfc_mx4_huf_pair_w1 kernel");
    return -1;
  }
  if (ws.h_lat.len < 768ULL * 4ULL ||
      ws.h_act.len < (uint64_t)(base + count) * kV6MoeHActBytesPerSlot ||
      ws.v6_top_ids.len < (uint64_t)(base + count) * 4ULL ||
      ws.v6_top_w.len < (uint64_t)(base + count) * 4ULL ||
      ws.v6_huf_desc.len < (uint64_t)n_experts * 32ULL ||
      ws.v5_w1_scales.len < (uint64_t)(base + count) * kV6MoeW1ScalesBytes) {
    SetDecodeError("v6 moe w1 workspace slices too small");
    return -1;
  }
  // The w1 kernel stores only alive rows (row < n_alive, scattered through
  // orig_col when desc flags bit0 is set); w2_zskip later reads ALL 4096
  // h_in columns and tests hv != 0 (AND col_len != 0), so stale bytes must
  // never look alive. Zero only this subset's own compacted slots
  // [base, base+count): hit and miss subsets get disjoint bases, and the
  // previous layer's dispatches are complete before the host stages here
  // (RunMoeBodyAndChainTail runs only after WaitSignal(pending_sig)).
  std::memset(ws_host + ws.h_act.off + (uint64_t)base * kV6MoeHActBytesPerSlot,
              0, (uint64_t)count * kV6MoeHActBytesPerSlot);

  uint16_t tbl0 = 0;
  for (uint32_t idx = 0; idx < count; ++idx) {
    const auto& si = subset[idx];
    const uint32_t phys = base + idx;
    const uint32_t eid = V6StageTopEntry(si, phys);
    if (eid == UINT32_MAX) return -1;
    const uint16_t tbl = si.hdr.tbl_w1_nib;
    if (tbl >= NC16_DECODE_MAX_TABLES || !lut_valid[tbl] ||
        lut_offs[tbl] + 4096ULL > dense_buf_bytes) {
      SetDecodeError("invalid v6 tbl_w1_nib");
      return -1;
    }
    if (idx == 0) tbl0 = tbl;
    else if (tbl != tbl0) {
      SetDecodeError("v6 moe w1 subset mixes huf tables");
      return -1;
    }
    const uint64_t s_base = SlotBaseOff(si.slab_slot);
    const uint64_t w1_ext = SlabW1ExtentBytes(si.hdr);
    const uint64_t w1_hi = s_base + w1_ext;
    const uint32_t na = si.hdr.n_alive;
    const uint32_t n_grp = (na + 63u) / 64u;
    if (na == 0 || na > 4096u || w1_ext > slab_pool_bytes ||
        s_base + w1_ext > slab_pool_bytes ||
        !V6RangeOk(s_base + si.hdr.w1_orig_col_off, (uint64_t)na * 2ULL, s_base, w1_hi) ||
        !V6RangeOk(s_base + si.hdr.w1_grp_base_off, (uint64_t)n_grp * 4ULL, s_base, w1_hi) ||
        !V6RangeOk(s_base + si.hdr.w1_stream_off, si.hdr.w1_stream_len, s_base, w1_hi) ||
        (si.hdr.w1_stream_off & 1u) || (si.hdr.w1_grp_base_off & 3u) ||
        (si.hdr.w1_orig_col_off & 1u) || si.hdr.w1_stream_len < MinW1StreamBytes(si.hdr)) {
      SetDecodeError("v6 moe w1 slab arrays out of w1 extent");
      return -1;
    }
    // CPU validation of kernel index.assume contracts on immutable slab
    // data (orig_col destinations < 4096, grp_base stream offsets within
    // the expert stream). Cheap per expert; catches corrupt slabs loudly
    // instead of wedging the GPU queue.
    const uint16_t* oc = reinterpret_cast<const uint16_t*>(slab_pool_host +
        s_base + si.hdr.w1_orig_col_off);
    for (uint32_t r = 0; r < na; ++r) {
      if (oc[r] >= 4096u) {
        SetDecodeError("v6 moe w1 orig_col value out of range");
        return -1;
      }
    }
    const uint32_t* gb = reinterpret_cast<const uint32_t*>(slab_pool_host +
        s_base + si.hdr.w1_grp_base_off);
    const uint32_t stream_u16 = si.hdr.w1_stream_len / 2u;
    for (uint32_t g = 0; g < n_grp; ++g) {
      if (gb[g] >= stream_u16) {
        SetDecodeError("v6 moe w1 grp_base offset outside stream");
        return -1;
      }
    }
    // exp_desc row indexed by GLOBAL expert id (kernel contract).
    int32_t* dp = reinterpret_cast<int32_t*>(ws_host + ws.v6_huf_desc.off +
                                             (uint64_t)eid * 32ULL);
    dp[0] = static_cast<int32_t>(na);
    dp[1] = 0;  // meta_base: per-expert orig_col bind -> i16 element 0
    dp[2] = 0;  // gb_base: per-expert grp_base bind -> i32 element 0
    dp[3] = 0;  // sb_i: per-expert stream bind -> u16 element 0
    dp[4] = static_cast<int32_t>(si.hdr.w1_base_e8m0);
    dp[5] = 0;  // sc_base: per-expert scales bind -> 1536-B group 0
    dp[6] = (si.hdr.w1_orig_col_off != 0) ? 1 : 0;  // bit0: scatter via orig_col
    dp[7] = 0;

    const uint32_t out_rows = n_grp * 24u;
    const uint64_t sc[4] = {static_cast<uint64_t>(n_experts),
                            static_cast<uint64_t>(na),   // meta_rows_arg
                            static_cast<uint64_t>(n_grp),  // total_grps_arg
                            static_cast<uint64_t>(stream_u16)};
    void* const bufs[9] = {ws_buf, ws_buf, ws_buf, dense_buf, slab_pool_buf,
                           slab_pool_buf, slab_pool_buf, ws_buf, ws_buf};
    const uint64_t offs[9] = {
        ws.h_lat.off,
        ws.v6_top_ids.off + (uint64_t)phys * 4ULL,
        ws.v6_huf_desc.off,
        lut_offs[tbl],
        s_base + si.hdr.w1_orig_col_off,
        s_base + si.hdr.w1_grp_base_off,
        s_base + si.hdr.w1_stream_off,
        ws.v5_w1_scales.off + (uint64_t)phys * kV6MoeW1ScalesBytes,
        ws.h_act.off + (uint64_t)phys * kV6MoeHActBytesPerSlot};
    const uint64_t lens[9] = {
        768ULL * 4ULL,
        4ULL,
        (uint64_t)n_experts * 32ULL,
        4096ULL,
        (uint64_t)na * 2ULL,
        (uint64_t)n_grp * 4ULL,
        si.hdr.w1_stream_len,
        static_cast<uint64_t>(out_rows) * 64ULL,
        kV6MoeHActBytesPerSlot};
    const int bar = (idx + 1 == count) ? barrier_after_last : 0;
    if (Dispatch(kernels.sfc_mx4_huf_pair_w1, kV6MoeW1GridX, 1, 1, sc, 4,
                 bufs, offs, lens, 9, bar) != 0)
      return -1;
  }
  return 0;
}

[[maybe_unused]] void DecodeContext::V6TransposeW2Scales(uint8_t* dst, const uint8_t* raw) {
  for (uint32_t row = 0; row < 768u; ++row) {
    for (uint32_t sb = 0; sb < 128u; ++sb) {
      dst[sb * 768u + row] = raw[row * 128u + sb];
    }
  }
}

int DecodeContext::DispatchMoeV6HufPairW2(const SlotDispatchInfo* subset, uint32_t count,
                           uint32_t base, int barrier_after_last,
                           bool scales_already_decoded) {
  if (count == 0) return 0;
  const bool want_z = (subset[0].hdr.flags & NC16_SLAB_FLAG_V6_HUF_PAIR_W2Z) != 0;
  const bool want_rm = (subset[0].hdr.flags & NC16_SLAB_FLAG_V6_HUF_PAIR_W2RM) != 0;
  if (want_z == want_rm) {
    SetDecodeError("v6 moe w2 mode flags ambiguous");
    return -1;
  }
  for (uint32_t i = 1; i < count; ++i) {
    const bool z = (subset[i].hdr.flags & NC16_SLAB_FLAG_V6_HUF_PAIR_W2Z) != 0;
    const bool rm = (subset[i].hdr.flags & NC16_SLAB_FLAG_V6_HUF_PAIR_W2RM) != 0;
    if (z != want_z || rm != want_rm) {
      SetDecodeError("v6 moe w2 subset mixes zskip/rm modes");
      return -1;
    }
  }
  if (want_z && !kernels.sfc_mx4_huf_pair_w2_zskip) {
    SetDecodeError("missing sfc_mx4_huf_pair_w2_zskip kernel");
    return -1;
  }
  if (want_rm && !kernels.sfc_mx4_huf_pair_w2_rm) {
    SetDecodeError("missing sfc_mx4_huf_pair_w2_rm kernel");
    return -1;
  }
  if (ws.h_act.len < (uint64_t)(base + count) * kV6MoeHActBytesPerSlot ||
      ws.v6_top_ids.len < (uint64_t)(base + count) * 4ULL ||
      ws.v6_top_w.len < (uint64_t)(base + count) * 4ULL ||
      ws.v6_huf_desc_w2.len < (uint64_t)n_experts * 32ULL ||
      ws.v5_w2_scales.len < (uint64_t)(base + count) * kV6MoeW2ScalesBytes ||
      ws.slot_out.len < (uint64_t)(base + count) * kV6MoeMaxKSplit *
                            kV6MoeSlotOutBytesPerSlot ||
      (want_z && ws.v6_w2_xpose.len <
                     (uint64_t)(base + count) * kV6MoeW2ScalesBytes) ||
      (want_rm && ws.v6_alive_idx.len <
                      (uint64_t)(base + count) * kV6MoeAliveStrideBytes)) {
    SetDecodeError("v6 moe w2 workspace slices too small");
    return -1;
  }
  if (!scales_already_decoded) {
    if (DispatchMoeV6E8m0Scales(subset, count, base, /*do_w1=*/false,
                                /*do_w2=*/true, /*barrier_after=*/0) != 0)
      return -1;
  }
  if (want_z) {
    // The zskip kernel reads TRANSPOSED scales T[sb*768 + row] =
    // raw[row*128 + sb]. nc16_v6_transpose_w2_scales does the whole subset
    // in ONE dispatch inside the current command buffer (grid
    // (kV6MoeXposeGridX, count, 1)): zero host syncs, zero cpu transpose,
    // so v6 MoE stays 100% single-CB (was: submit_and_wait + 96 KiB cpu
    // transpose per expert + batch_begin per moe layer per token). The
    // cb-internal barrier before it orders it after the e8m0 w2 decode and
    // the w1 dispatches (producers); barrier_after=1 orders the zskip
    // dispatches (consumers) after it. V6TransposeW2Scales stays only as
    // the cpu reference mirrored by tests/test_v6_file_parity.py.
    if (!kernels.nc16_v6_transpose_w2_scales) {
      SetDecodeError("missing nc16_v6_transpose_w2_scales kernel");
      return -1;
    }
    perf.gpu_barriers++;  // #1091: explicit barrier recording
    if (nc16_hal_batch_barrier(hal) != 0) {
      SetDecodeError(nc16_hal_last_error());
      return -1;
    }
    const uint64_t sc[1] = {static_cast<uint64_t>(count)};
    void* const bufs[2] = {ws_buf, ws_buf};
    const uint64_t offs[2] = {
        ws.v5_w2_scales.off + (uint64_t)base * kV6MoeW2ScalesBytes,
        ws.v6_w2_xpose.off + (uint64_t)base * kV6MoeW2ScalesBytes};
    const uint64_t lens[2] = {
        static_cast<uint64_t>(count) * kV6MoeW2ScalesBytes,
        static_cast<uint64_t>(count) * kV6MoeW2ScalesBytes};
    if (Dispatch(kernels.nc16_v6_transpose_w2_scales, kV6MoeXposeGridX, count, 1,
                 sc, 1, bufs, offs, lens, 2, /*barrier_after=*/1) != 0)
      return -1;
  }

  uint16_t tbl0 = 0;
  uint32_t max_k = 1;
  for (uint32_t idx = 0; idx < count; ++idx) {
    const auto& si = subset[idx];
    const uint32_t phys = base + idx;
    const uint32_t eid = V6StageTopEntry(si, phys);
    if (eid == UINT32_MAX) return -1;
    const uint16_t tbl = si.hdr.tbl_w2_nib;
    if (tbl >= NC16_DECODE_MAX_TABLES || !lut_valid[tbl] ||
        lut_offs[tbl] + 4096ULL > dense_buf_bytes) {
      SetDecodeError("invalid v6 tbl_w2_nib");
      return -1;
    }
    if (idx == 0) tbl0 = tbl;
    else if (tbl != tbl0) {
      SetDecodeError("v6 moe w2 subset mixes huf tables");
      return -1;
    }
    nc16_v6_w2_hdr_t w2h;
    uint64_t slab_bytes = 0;
    const uint64_t w2_base = V6W2ExtentBase(si, &w2h, &slab_bytes);
    if (w2_base == UINT64_MAX) return -1;
    const uint64_t s_base = SlotBaseOff(si.slab_slot);
    const uint64_t w2_hi = s_base + slab_bytes;
    const uint32_t na = si.hdr.n_alive;
    if (na == 0 || na > 4096u || w2h.n_alive != na ||
        w2h.stream_u16 != w2h.stream_len / 2u || w2h.stream_u16 < 256u ||
        (w2h.stream_off & (W2StreamAlignBytes(si.hdr) - 1u)) != 0 ||
        !V6RangeOk(w2_base + w2h.stream_off, w2h.stream_len, w2_base, w2_hi)) {
      SetDecodeError("v6 moe w2 stream header invalid");
      return -1;
    }
    // w2 rows live in the SECOND bank: the whole token command buffer is
    // host-staged before submit, so sharing the w1 rows would clobber the w1
    // desc (base_e8m0 + the scatter flag) before the w1 kernel reads it.
    int32_t* dp = reinterpret_cast<int32_t*>(ws_host + ws.v6_huf_desc_w2.off +
                                             (uint64_t)eid * 32ULL);
    const int bar = (idx + 1 == count) ? barrier_after_last : 0;

    if (want_z) {
      if (w2h.col_dir_len != 4352u ||
          !V6RangeOk(w2_base + w2h.col_dir_off, w2h.col_dir_len, w2_base, w2_hi)) {
        SetDecodeError("v6 zskip col_dir out of w2 extent");
        return -1;
      }
      const uint32_t* g64 = reinterpret_cast<const uint32_t*>(slab_pool_host +
          w2_base + w2h.col_dir_off);
      for (uint32_t g = 0; g < 64u; ++g) {
        if (g64[g] >= w2h.stream_u16) {
          SetDecodeError("v6 zskip grp64 offset outside stream");
          return -1;
        }
      }
      dp[0] = static_cast<int32_t>(na);
      dp[1] = 0;  // cl_base: per-expert col_len bind -> byte 0
      dp[2] = 0;
      dp[3] = 0;
      dp[4] = 0;  // g64_base: per-expert grp64 bind -> i32 element 0
      dp[5] = 0;  // st_i: per-expert stream bind -> u16 element 0
      dp[6] = 0;  // scb_base: per-expert xpose bind -> 768-B block 0
      dp[7] = static_cast<int32_t>(w2h.base_e8m0);
      const uint64_t sc[5] = {static_cast<uint64_t>(n_experts),
                              0ULL,  // total_sc_blk_arg (unused by kernel)
                              64ULL,   // total_grp64_arg
                              4096ULL,  // total_col_len_arg (i8 = bytes)
                              static_cast<uint64_t>(w2h.stream_u16)};
      void* const bufs[10] = {ws_buf, ws_buf, ws_buf, ws_buf, dense_buf,
                              ws_buf, slab_pool_buf, slab_pool_buf,
                              slab_pool_buf, ws_buf};
      const uint64_t offs[10] = {
          ws.h_act.off + (uint64_t)phys * kV6MoeHActBytesPerSlot,
          ws.v6_top_ids.off + (uint64_t)phys * 4ULL,
          ws.v6_top_w.off + (uint64_t)phys * 4ULL,
          ws.v6_huf_desc_w2.off,
          lut_offs[tbl],
          ws.v6_w2_xpose.off + (uint64_t)phys * kV6MoeW2ScalesBytes,
          w2_base + w2h.col_dir_off,
          w2_base + w2h.col_dir_off + 256ULL,
          w2_base + w2h.stream_off,
          ws.slot_out.off + (uint64_t)phys * 4ULL * kV6MoeSlotOutBytesPerSlot};
      const uint64_t lens[10] = {
          kV6MoeHActBytesPerSlot,
          4ULL,
          4ULL,
          (uint64_t)n_experts * 32ULL,
          4096ULL,
          static_cast<uint64_t>(kV6MoeW2ScalesBytes),
          256ULL,
          4096ULL,
          w2h.stream_len,
          4ULL * kV6MoeSlotOutBytesPerSlot};
      if (Dispatch(kernels.sfc_mx4_huf_pair_w2_zskip, kV6MoeW2ZGridX, 1, 1,
                   sc, 5, bufs, offs, lens, 10, bar) != 0)
        return -1;
      continue;
    }

    // ---- w2_rm ----
    if (w2h.col_dir_len % kV6MoeRmMetaBytesPerKs != 0u) {
      SetDecodeError("v6 rm col_dir_len not a multiple of 1584");
      return -1;
    }
    const uint32_t ksplit = w2h.col_dir_len / kV6MoeRmMetaBytesPerKs;
    if (ksplit == 0u || ksplit > kV6MoeMaxKSplit ||
        (ksplit & (ksplit - 1u)) != 0u) {
      SetDecodeError("v6 rm ksplit not a power of two in 1..16");
      return -1;
    }
    if (idx == 0) max_k = ksplit;
    else if (ksplit != max_k) {
      SetDecodeError("v6 moe rm subset mixes ksplit values");
      return -1;
    }
    if (!V6RangeOk(w2_base + w2h.col_dir_off, w2h.col_dir_len, w2_base, w2_hi)) {
      SetDecodeError("v6 rm col_dir out of w2 extent");
      return -1;
    }
    // orig_row[ksplit*768] u16 must be a permutation of 0..767 per ks
    // (the kernel stores slot_out[., sk, orig_row] with no zero-init;
    // duplicates would leave stale floats for the combine).
    const uint16_t* orow = reinterpret_cast<const uint16_t*>(slab_pool_host +
        w2_base + w2h.col_dir_off);
    for (uint32_t ks = 0; ks < ksplit; ++ks) {
      uint8_t seen[768] = {};
      for (uint32_t r = 0; r < 768u; ++r) {
        const uint16_t v = orow[ks * 768u + r];
        if (v >= 768u || seen[v]) {
          SetDecodeError("v6 rm orig_row not a permutation of 0..767");
          return -1;
        }
        seen[v] = 1u;
      }
    }
    const uint32_t* gb2 = reinterpret_cast<const uint32_t*>(slab_pool_host +
        w2_base + w2h.col_dir_off + (uint64_t)ksplit * 768u * 2u);
    for (uint32_t g = 0; g < ksplit * 12u; ++g) {
      if (gb2[g] >= w2h.stream_u16) {
        SetDecodeError("v6 rm grp_base offset outside stream");
        return -1;
      }
    }
    // alive column indices from the slab header bitmap (u16, values < 4096
    // by construction) into the per-slot padded staging stride.
    uint16_t* aidx = reinterpret_cast<uint16_t*>(ws_host +
        ws.v6_alive_idx.off + (uint64_t)phys * kV6MoeAliveStrideBytes);
    ExtractAliveColsFromBitmap(si.hdr.alive_bitmap, aidx, na);
    dp[0] = static_cast<int32_t>(na);
    dp[1] = 0;  // row_base: per-expert orig_row bind -> i16 element 0
    dp[2] = 0;  // gb_base: per-expert grp_base bind -> i32 element 0
    dp[3] = 0;  // st_i: per-expert stream bind -> u16 element 0
    dp[4] = static_cast<int32_t>(w2h.base_e8m0);
    dp[5] = 0;  // sc_base: per-expert raw scales bind -> 128-B row 0
    dp[6] = 0;  // aidx_base: per-expert alive_idx bind -> u16 element 0
    dp[7] = 0;
    const uint32_t total_alive = na + 16u;  // covers the main-loop over-read
    const uint64_t sc[7] = {static_cast<uint64_t>(n_experts),
                            static_cast<uint64_t>(ksplit),
                            static_cast<uint64_t>(ksplit) * 768ULL,  // meta_rows
                            static_cast<uint64_t>(ksplit) * 12ULL,   // total_grps
                            static_cast<uint64_t>(w2h.stream_u16),
                            0ULL,  // total_sc_rows_arg (unused by kernel)
                            static_cast<uint64_t>(total_alive)};
    void* const bufs[11] = {ws_buf, ws_buf, ws_buf, ws_buf, dense_buf,
                            slab_pool_buf, slab_pool_buf, slab_pool_buf,
                            ws_buf, ws_buf, ws_buf};
    const uint64_t offs[11] = {
        ws.h_act.off + (uint64_t)phys * kV6MoeHActBytesPerSlot,
        ws.v6_top_ids.off + (uint64_t)phys * 4ULL,
        ws.v6_top_w.off + (uint64_t)phys * 4ULL,
        ws.v6_huf_desc_w2.off,
        lut_offs[tbl],
        w2_base + w2h.col_dir_off,
        w2_base + w2h.col_dir_off + (uint64_t)ksplit * 768ULL * 2ULL,
        w2_base + w2h.stream_off,
        ws.v5_w2_scales.off + (uint64_t)phys * kV6MoeW2ScalesBytes,
        ws.v6_alive_idx.off + (uint64_t)phys * kV6MoeAliveStrideBytes,
        ws.slot_out.off + (uint64_t)phys * ksplit * kV6MoeSlotOutBytesPerSlot};
    const uint64_t lens[11] = {
        kV6MoeHActBytesPerSlot,
        4ULL,
        4ULL,
        (uint64_t)n_experts * 32ULL,
        4096ULL,
        (uint64_t)ksplit * 768ULL * 2ULL,
        (uint64_t)ksplit * 12ULL * 4ULL,
        w2h.stream_len,
        static_cast<uint64_t>(kV6MoeW2ScalesBytes),
        (uint64_t)total_alive * 2ULL,
        (uint64_t)ksplit * kV6MoeSlotOutBytesPerSlot};
    if (Dispatch(kernels.sfc_mx4_huf_pair_w2_rm, kV6MoeW2RmGridX, ksplit, 1,
                 sc, 7, bufs, offs, lens, 11, bar) != 0)
      return -1;
  }
  // Combine slot count for RecordMoeMergeAndWrite: every physical slot
  // used this layer is written by these dispatches (compacted bases are
  // contiguous from 0), so the deterministic combine can sum [0, n_comb).
  cur_moe_is_v6 = true;
  cur_moe_combine_slots =
      (want_z ? 4u : max_k) * v6_next_slot;
  return 0;
}

int DecodeContext::DispatchMoeV5E8m0Scales(const SlotDispatchInfo* subset, uint32_t count,
                            bool do_w1, bool do_w2, int barrier_after,
                            uint32_t desc_bank) {
  if (count == 0 || (!do_w1 && !do_w2)) return 0;
  // v6 HUF_PAIR slabs route to the v6 e8m0 decode (merged-LUT staging);
  // gated on archive_version first because v6 flag bits overlap legacy ones.
  if (Nc16IsV6Family(archive_version) && IsV6Slab(subset[0].hdr)) {
    for (uint32_t i = 1; i < count; ++i) {
      if (!IsV6Slab(subset[i].hdr)) {
        SetDecodeError("v6 moe e8m0 subset mixes slab versions");
        return -1;
      }
    }
    const uint32_t base = V6SlotBase(subset, count);
    if (base == UINT32_MAX) return -1;
    return DispatchMoeV6E8m0Scales(subset, count, base, do_w1, do_w2,
                                   barrier_after);
  }
  bool any_v5 = false;
  if (do_w1) {
    if (ProfSyncFlush(nullptr) != 0) return -1;
    bool can_batch = (kernels.tans_e8m0_v5_decode_batch != nullptr);
    uint16_t tbl0 = 0;
    for (uint32_t idx = 0; idx < count; ++idx) {
      if (!IsV5Slab(subset[idx].hdr)) {
        can_batch = false;
        break;
      }
      if (idx == 0) {
        tbl0 = subset[idx].hdr.tbl_w1_scale;
      } else if (subset[idx].hdr.tbl_w1_scale != tbl0) {
        can_batch = false;
        break;
      }
    }
    if (can_batch) {
      if (tbl0 >= NC16_DECODE_MAX_TABLES || !lut_valid[tbl0]) {
        SetDecodeError("invalid v5 tbl_w1_scale");
        return -1;
      }
      any_v5 = true;
      const uint64_t desc_base_off =
          ws.v5_sc_desc.off + static_cast<uint64_t>(desc_bank) * 64ULL;
      for (uint32_t idx = 0; idx < count; ++idx) {
        const auto& si = subset[idx];
        const uint32_t n_grp = (si.hdr.n_alive + 63u) / 64u;
        const uint32_t out_rows = n_grp * 24u;
        const uint64_t s_base = SlotBaseOff(si.slab_slot);
        const uint64_t init_off = s_base + si.hdr.w1_scales_off;
        const uint64_t st_off = init_off + 64ULL;
        int32_t* sd = reinterpret_cast<int32_t*>(
            ws_host + desc_base_off + static_cast<uint64_t>(idx) * 64ULL);
        sd[0] = static_cast<int32_t>(out_rows);
        sd[1] = static_cast<int32_t>(static_cast<uint32_t>(init_off & 0xFFFFFFFFULL));
        sd[2] = static_cast<int32_t>(static_cast<uint32_t>(init_off >> 32));
        sd[3] = static_cast<int32_t>(static_cast<uint32_t>(st_off & 0xFFFFFFFFULL));
        sd[4] = static_cast<int32_t>(static_cast<uint32_t>(st_off >> 32));
        sd[5] = static_cast<int32_t>((si.hdr.w1_scales_len - 64u) / 2u);
        sd[6] = static_cast<int32_t>(static_cast<uint32_t>(si.slot_k) * 64u * 24u);
        sd[7] = 24;
        sd[8] = static_cast<int32_t>(si.hdr.w1_base_e8m0);
      }
      const uint64_t total_rows = static_cast<uint64_t>(topk) * 64ULL * 24ULL;
      const uint64_t sc[1] = {total_rows};
      void* const bufs[4] = {ws_buf, dense_buf, slab_pool_buf, ws_buf};
      const uint64_t offs[4] = {desc_base_off, lut_offs[tbl0], 0ULL,
                                ws.v5_w1_scales.off};
      const uint64_t lens[4] = {static_cast<uint64_t>(count) * 64ULL, 2048ULL,
                                slab_pool_bytes, total_rows * 64ULL};
      if (Dispatch(kernels.tans_e8m0_v5_decode_batch, count, 1, 1, sc, 1,
                   bufs, offs, lens, 4, /*barrier_after=*/0) != 0)
        return -1;
    } else {
      for (uint32_t idx = 0; idx < count; ++idx) {
        const auto& si = subset[idx];
        if (!IsV5Slab(si.hdr)) continue;
        any_v5 = true;
        if (!kernels.tans_e8m0_v5_decode || !kernels.tans_mxfp4_v5_w1) {
          SetDecodeError("missing v5 MXFP4 w1/e8m0 kernels");
          return -1;
        }
        const uint16_t tbl_sc = si.hdr.tbl_w1_scale;
        if (tbl_sc >= NC16_DECODE_MAX_TABLES || !lut_valid[tbl_sc]) {
          SetDecodeError("invalid v5 tbl_w1_scale");
          return -1;
        }
        const uint32_t n_grp = (si.hdr.n_alive + 63u) / 64u;
        const uint32_t out_rows = n_grp * 24u;
        const uint64_t s_base = SlotBaseOff(si.slab_slot);
        const uint64_t sc_desc_off =
            ws.v5_sc_desc.off + static_cast<uint64_t>(si.slot_k) * 64ULL;
        int32_t* sd = reinterpret_cast<int32_t*>(ws_host + sc_desc_off);
        sd[0] = static_cast<int32_t>(out_rows);
        sd[1] = 0;
        sd[2] = 0;
        sd[3] = 0;
        sd[4] = 24;
        sd[5] = static_cast<int32_t>(si.hdr.w1_base_e8m0);

        const uint64_t sc_u16_len = (si.hdr.w1_scales_len - 64u) / 2u;
        const uint64_t sc[3] = {64ULL, sc_u16_len,
                                static_cast<uint64_t>(out_rows)};
        const uint64_t w1_sc_slot_off =
            ws.v5_w1_scales.off +
            static_cast<uint64_t>(si.slot_k) * 64ULL * 24ULL * 64ULL;
        void* const bufs[5] = {ws_buf, dense_buf, slab_pool_buf, slab_pool_buf,
                               ws_buf};
        const uint64_t offs[5] = {sc_desc_off, lut_offs[tbl_sc],
                                  s_base + si.hdr.w1_scales_off,
                                  s_base + si.hdr.w1_scales_off + 64ULL,
                                  w1_sc_slot_off};
        const uint64_t lens[5] = {24ULL, 2048ULL, 64ULL,
                                  si.hdr.w1_scales_len - 64ULL,
                                  static_cast<uint64_t>(out_rows) * 64ULL};
        if (Dispatch(kernels.tans_e8m0_v5_decode, 1, 1, 1, sc, 3, bufs, offs,
                     lens, 5, /*barrier_after=*/0) != 0)
          return -1;
      }
    }
    if (any_v5 && ProfActive()) {
      if (ProfSyncFlush(&stg.moe_e8m0_w1) != 0) return -1;
    }
  }
  if (do_w2) {
    if (ProfActive() && ProfSyncFlush(nullptr) != 0) return -1;
    bool any_v5_w2 = false;
    bool can_batch = (kernels.tans_e8m0_v5_decode_batch != nullptr);
    uint16_t tbl0 = 0;
    for (uint32_t idx = 0; idx < count; ++idx) {
      if (!IsV5Slab(subset[idx].hdr)) {
        can_batch = false;
        break;
      }
      if (idx == 0) {
        tbl0 = subset[idx].hdr.tbl_w2_scale;
      } else if (subset[idx].hdr.tbl_w2_scale != tbl0) {
        can_batch = false;
        break;
      }
    }
    if (can_batch) {
      if (tbl0 >= NC16_DECODE_MAX_TABLES || !lut_valid[tbl0]) {
        SetDecodeError("invalid v5 tbl_w2_scale");
        return -1;
      }
      any_v5 = true;
      any_v5_w2 = true;
      const uint64_t desc_base_off =
          ws.v5_sc_desc.off + static_cast<uint64_t>(160u + desc_bank) * 64ULL;
      for (uint32_t idx = 0; idx < count; ++idx) {
        const auto& si = subset[idx];
        const uint64_t s_base = SlotBaseOff(si.slab_slot);
        const uint64_t init_off = s_base + si.hdr.w2_scales_off;
        const uint64_t st_off = init_off + 64ULL;
        int32_t* sd = reinterpret_cast<int32_t*>(
            ws_host + desc_base_off + static_cast<uint64_t>(idx) * 64ULL);
        sd[0] = 1536;
        sd[1] = static_cast<int32_t>(static_cast<uint32_t>(init_off & 0xFFFFFFFFULL));
        sd[2] = static_cast<int32_t>(static_cast<uint32_t>(init_off >> 32));
        sd[3] = static_cast<int32_t>(static_cast<uint32_t>(st_off & 0xFFFFFFFFULL));
        sd[4] = static_cast<int32_t>(static_cast<uint32_t>(st_off >> 32));
        sd[5] = static_cast<int32_t>((si.hdr.w2_scales_len - 64u) / 2u);
        sd[6] = static_cast<int32_t>(static_cast<uint32_t>(si.slot_k) * 1536u);
        sd[7] = 0;
        sd[8] = 255;
      }
      const uint64_t total_rows = static_cast<uint64_t>(topk) * 1536ULL;
      const uint64_t sc[1] = {total_rows};
      void* const bufs[4] = {ws_buf, dense_buf, slab_pool_buf, ws_buf};
      const uint64_t offs[4] = {desc_base_off, lut_offs[tbl0], 0ULL,
                                ws.v5_w2_scales.off};
      const uint64_t lens[4] = {static_cast<uint64_t>(count) * 64ULL, 2048ULL,
                                slab_pool_bytes, total_rows * 64ULL};
      if (Dispatch(kernels.tans_e8m0_v5_decode_batch, count, 1, 1, sc, 1,
                   bufs, offs, lens, 4, /*barrier_after=*/0) != 0)
        return -1;
    } else {
      for (uint32_t idx = 0; idx < count; ++idx) {
        const auto& si = subset[idx];
        if (!IsV5Slab(si.hdr)) continue;
        any_v5 = true;
        any_v5_w2 = true;
        const uint16_t tbl_sc = si.hdr.tbl_w2_scale;
        if (tbl_sc >= NC16_DECODE_MAX_TABLES || !lut_valid[tbl_sc]) {
          SetDecodeError("invalid v5 tbl_w2_scale");
          return -1;
        }
        const uint64_t s_base = SlotBaseOff(si.slab_slot);
        const uint64_t sc_desc_off =
            ws.v5_sc_desc.off + static_cast<uint64_t>(160u + si.slot_k) * 64ULL;
        int32_t* sd = reinterpret_cast<int32_t*>(ws_host + sc_desc_off);
        sd[0] = 1536;
        sd[1] = 0;
        sd[2] = 0;
        sd[3] = 0;
        sd[4] = 0;
        sd[5] = 255;

        const uint64_t sc_u16_len = (si.hdr.w2_scales_len - 64u) / 2u;
        const uint64_t sc[3] = {64ULL, sc_u16_len, 1536ULL};
        const uint64_t w2_sc_slot_off =
            ws.v5_w2_scales.off +
            static_cast<uint64_t>(si.slot_k) * 768ULL * 128ULL;
        void* const bufs[5] = {ws_buf, dense_buf, slab_pool_buf, slab_pool_buf,
                               ws_buf};
        const uint64_t offs[5] = {sc_desc_off, lut_offs[tbl_sc],
                                  s_base + si.hdr.w2_scales_off,
                                  s_base + si.hdr.w2_scales_off + 64ULL,
                                  w2_sc_slot_off};
        const uint64_t lens[5] = {24ULL, 2048ULL, 64ULL,
                                  si.hdr.w2_scales_len - 64ULL,
                                  768ULL * 128ULL};
        if (Dispatch(kernels.tans_e8m0_v5_decode, 1, 1, 1, sc, 3, bufs, offs,
                     lens, 5, /*barrier_after=*/0) != 0)
          return -1;
      }
    }
    if (any_v5_w2 && ProfActive()) {
      if (ProfSyncFlush(&stg.moe_e8m0_w2) != 0) return -1;
    }
  }
  if (any_v5 && barrier_after && !ProfActive()) {
    perf.gpu_barriers++;  // #1091: explicit barrier recording
    if (nc16_hal_batch_barrier(hal) != 0) {
      SetDecodeError(nc16_hal_last_error());
      return -1;
    }
  }
  return 0;
}

int DecodeContext::DispatchMoeExpertsW1(const SlotDispatchInfo* subset, uint32_t count,
                         int barrier_after_last,
                         bool scales_already_decoded,
                         uint32_t desc_bank) {
  if (count == 0) return 0;
  // v6 HUF_PAIR slabs route to the v6 w1 dispatch (v5/v3 untouched: the
  // gate is false for them because IsV6Slab requires version 6).
  if (Nc16IsV6Family(archive_version) && IsV6Slab(subset[0].hdr)) {
    for (uint32_t i = 1; i < count; ++i) {
      if (!IsV6Slab(subset[i].hdr)) {
        SetDecodeError("v6 moe w1 subset mixes slab versions");
        return -1;
      }
    }
    const uint32_t base = V6SlotBase(subset, count);
    if (base == UINT32_MAX) return -1;
    if (!scales_already_decoded) {
      if (DispatchMoeV6E8m0Scales(subset, count, base, /*do_w1=*/true,
                                  /*do_w2=*/false, /*barrier_after=*/1) != 0)
        return -1;
    }
    return DispatchMoeV6HufPairW1(subset, count, base, barrier_after_last);
  }
  const uint64_t desc_stride = (ws.w1_desc.len >= 10ULL * 64ULL) ? 64ULL : 32ULL;

  if (!scales_already_decoded) {
    if (DispatchMoeV5E8m0Scales(subset, count, /*do_w1=*/true, /*do_w2=*/false,
                                /*barrier_after=*/1, desc_bank) != 0)
      return -1;
  }

  // Fast 1-dispatch batched path for homogeneous v5 experts (all 10 share tbl_w1_nib!)
  bool can_batch_v5 = (kernels.tans_mxfp4_v5_w1_batch != nullptr);
  uint16_t tbl0 = 0;
  for (uint32_t idx = 0; idx < count; ++idx) {
    if (!IsV5Slab(subset[idx].hdr)) {
      can_batch_v5 = false;
      break;
    }
    if (idx == 0) {
      tbl0 = subset[idx].hdr.tbl_w1_nib;
    } else if (subset[idx].hdr.tbl_w1_nib != tbl0) {
      can_batch_v5 = false;
      break;
    }
  }
  if (can_batch_v5) {
    if (tbl0 >= NC16_DECODE_MAX_TABLES || !lut_valid[tbl0]) {
      SetDecodeError("invalid expert tbl_w1_nib");
      return -1;
    }
    const uint64_t desc_base_off =
        ws.v5_sc_desc.off + static_cast<uint64_t>(32u + desc_bank) * 64ULL;
    for (uint32_t idx = 0; idx < count; ++idx) {
      const auto& si = subset[idx];
      const uint32_t na = si.hdr.n_alive;
      const uint32_t n_grp = (na + 63u) / 64u;
      const uint64_t s_base = SlotBaseOff(si.slab_slot);
      if (ProfActive()) {
        std::memset(ws_host + ws.h_act.off +
                        static_cast<uint64_t>(si.slot_k) * 4096ULL * 4ULL,
                    0, 4096ULL * 4ULL);
      }
      const uint64_t meta_off = s_base + si.hdr.w1_meta_off;
      const uint64_t oc_off = s_base + si.hdr.w1_orig_col_off;
      const uint64_t gb_off = s_base + si.hdr.w1_grp_base_off;
      const uint64_t st_off = s_base + si.hdr.w1_stream_off;
      int32_t* dp = reinterpret_cast<int32_t*>(
          ws_host + desc_base_off + static_cast<uint64_t>(idx) * 64ULL);
      dp[0] = static_cast<int32_t>(na);
      dp[1] = static_cast<int32_t>(n_grp);
      dp[2] = si.slot_k;
      dp[3] = static_cast<int32_t>(si.hdr.w1_base_e8m0);
      dp[4] = static_cast<int32_t>(si.hdr.flags & NC16_SLAB_FLAG_W1_SCATTER);
      dp[5] = static_cast<int32_t>(si.hdr.w1_stream_len / 2u);
      dp[6] = static_cast<int32_t>(static_cast<uint32_t>(meta_off & 0xFFFFFFFFULL));
      dp[7] = static_cast<int32_t>(static_cast<uint32_t>(meta_off >> 32));
      dp[8] = static_cast<int32_t>(static_cast<uint32_t>(oc_off & 0xFFFFFFFFULL));
      dp[9] = static_cast<int32_t>(static_cast<uint32_t>(oc_off >> 32));
      dp[10] = static_cast<int32_t>(static_cast<uint32_t>(gb_off & 0xFFFFFFFFULL));
      dp[11] = static_cast<int32_t>(static_cast<uint32_t>(gb_off >> 32));
      dp[12] = static_cast<int32_t>(static_cast<uint32_t>(st_off & 0xFFFFFFFFULL));
      dp[13] = static_cast<int32_t>(static_cast<uint32_t>(st_off >> 32));
      dp[14] = si.slot_k * 64;
      dp[15] = 0;
    }
    const uint64_t total_sc_grps = static_cast<uint64_t>(topk) * 64ULL;
    const uint64_t sc[2] = {static_cast<uint64_t>(topk), total_sc_grps};
    void* const bufs[6] = {ws_buf,        ws_buf, dense_buf,
                           slab_pool_buf, ws_buf, ws_buf};
    const uint64_t offs[6] = {ws.h_lat.off,        desc_base_off,
                              lut_offs[tbl0],      0ULL,
                              ws.v5_w1_scales.off, ws.h_act.off};
    const uint64_t lens[6] = {ws.h_lat.len,
                              static_cast<uint64_t>(count) * 64ULL,
                              4096ULL,
                              slab_pool_bytes,
                              total_sc_grps * 24ULL * 64ULL,
                              static_cast<uint64_t>(topk) * 4096ULL * 4ULL};
    if (Dispatch(kernels.tans_mxfp4_v5_w1_batch, 32, count, 1, sc, 2, bufs,
                 offs, lens, 6, barrier_after_last) != 0)
      return -1;
    if (ProfSyncFlush(&stg.moe_w1) != 0) return -1;
    if (ProfActive()) {
      for (uint32_t idx = 0; idx < count; ++idx) {
        const auto& si = subset[idx];
        const float* hp =
            WsF32(ws.h_act) + static_cast<size_t>(si.slot_k) * 4096u;
        for (uint32_t c = 0; c < 4096u; ++c) {
          if (hp[c] != 0.0f) stg.h_act_nz++;
        }
        stg.h_act_tot += 4096u;
      }
    }
    return 0;
  }

  for (uint32_t idx = 0; idx < count; ++idx) {
    const auto& si = subset[idx];
    const uint64_t s_base = SlotBaseOff(si.slab_slot);
    const uint32_t na = si.hdr.n_alive;
    const uint16_t tbl = si.hdr.tbl_w1_nib;
    if (tbl >= NC16_DECODE_MAX_TABLES || !lut_valid[tbl]) {
      SetDecodeError("invalid expert tbl_w1_nib");
      return -1;
    }
    const uint64_t desc_off = ws.w1_desc.off + static_cast<uint64_t>(si.slot_k) * desc_stride;
    int32_t* dptr = reinterpret_cast<int32_t*>(ws_host + desc_off);
    const int bar = (idx + 1 == count) ? barrier_after_last : 0;

    if (IsV5Slab(si.hdr)) {
      const uint32_t n_grp = (na + 63u) / 64u;
      // Zero CPU h_act memset NOT needed on v5: w1 writes every alive col,
      // w2_zskip skips dead cols via col_len > 0, and w2_rm iterates alive_idx!
      // Only zero when profiling h_act sparsity so dead slots don't skew stats.
      if (ProfActive()) {
        std::memset(ws_host + ws.h_act.off +
                        static_cast<uint64_t>(si.slot_k) * 4096ULL * 4ULL,
                    0, 4096ULL * 4ULL);
      }
      dptr[0] = static_cast<int32_t>(na);
      dptr[1] = 0;
      dptr[2] = 0;
      dptr[3] = 0;
      dptr[4] = static_cast<int32_t>(si.hdr.w1_base_e8m0);
      dptr[5] = 0;
      dptr[6] = static_cast<int32_t>(si.hdr.flags & NC16_SLAB_FLAG_W1_SCATTER);
      dptr[7] = 0;

      const uint64_t sc[4] = {1ULL, static_cast<uint64_t>(na),
                              static_cast<uint64_t>(n_grp),
                              static_cast<uint64_t>(si.hdr.w1_stream_len / 2u)};
      const uint64_t w1_sc_slot_off =
          ws.v5_w1_scales.off + static_cast<uint64_t>(si.slot_k) * 64ULL * 24ULL * 64ULL;
      void* const bufs[10] = {ws_buf,        param_f32_buf, ws_buf,
                              dense_buf,     slab_pool_buf, slab_pool_buf,
                              slab_pool_buf, slab_pool_buf, ws_buf,
                              ws_buf};
      const uint64_t offs[10] = {
          ws.h_lat.off,
          slot_id_zero.off,
          desc_off,
          lut_offs[tbl],
          s_base + si.hdr.w1_meta_off,
          s_base + si.hdr.w1_orig_col_off,
          s_base + si.hdr.w1_grp_base_off,
          s_base + si.hdr.w1_stream_off,
          w1_sc_slot_off,
          ws.h_act.off + static_cast<uint64_t>(si.slot_k) * 4096ULL * 4ULL};
      const uint64_t lens[10] = {ws.h_lat.len,
                                 slot_id_zero.len,
                                 32ULL,
                                 4096ULL,
                                 static_cast<uint64_t>(na) * 4ULL,
                                 static_cast<uint64_t>(na) * 2ULL,
                                 static_cast<uint64_t>(n_grp) * 4ULL,
                                 si.hdr.w1_stream_len,
                                 static_cast<uint64_t>(n_grp) * 24ULL * 64ULL,
                                 4096ULL * 4ULL};
      if (Dispatch(kernels.tans_mxfp4_v5_w1, 32, 1, 1, sc, 4, bufs, offs,
                   lens, 10, bar) != 0)
        return -1;
      continue;
    }

    dptr[0] = static_cast<int32_t>(na);
    dptr[1] = 0;
    dptr[2] = 0;
    dptr[3] = static_cast<int32_t>(si.hdr.w1_base_e8m0);
    dptr[4] = 0;
    dptr[5] = 0;
    dptr[6] = 0;
    dptr[7] = 1;

    const uint64_t sc[3] = {1ULL, static_cast<uint64_t>(na),
                            static_cast<uint64_t>(si.hdr.w1_stream_len / 4u)};
    if (UseCompactMoe(si.hdr)) {
      void* const bufs[9] = {ws_buf,        param_f32_buf, ws_buf,
                             dense_buf,     slab_pool_buf, slab_pool_buf,
                             ws_buf,        ws_buf,        ws_buf};
      const uint64_t offs[9] = {
          ws.h_lat.off,
          slot_id_zero.off,
          desc_off,
          lut_offs[tbl],
          s_base + si.hdr.w1_meta_off,
          s_base + si.hdr.w1_stream_off,
          ws.chunk_cnt.off + static_cast<uint64_t>(si.slot_k) * 32ULL * 4ULL,
          ws.chunk_col.off + static_cast<uint64_t>(si.slot_k) * 4096ULL * 4ULL,
          ws.chunk_val.off + static_cast<uint64_t>(si.slot_k) * 4096ULL * 4ULL};
      const uint64_t lens[9] = {ws.h_lat.len,
                                slot_id_zero.len,
                                32ULL,
                                4096ULL,
                                si.hdr.w1_meta_len,
                                si.hdr.w1_stream_len,
                                32ULL * 4ULL,
                                4096ULL * 4ULL,
                                4096ULL * 4ULL};
      if (Dispatch(kernels.tans_mxfp4_w1_act_compact, 32, 1, 1, sc, 3, bufs,
                   offs, lens, 9, bar) != 0)
        return -1;
    } else {
      // Fallback path requires h_act[slot_k] zeroed (dead rows skipped by w1_act).
      std::memset(ws_host + ws.h_act.off +
                      static_cast<uint64_t>(si.slot_k) * 4096ULL * 4ULL,
                  0, 4096ULL * 4ULL);
      void* const bufs[7] = {ws_buf, param_f32_buf, ws_buf, dense_buf,
                             slab_pool_buf, slab_pool_buf, ws_buf};
      const uint64_t offs[7] = {
          ws.h_lat.off,
          slot_id_zero.off,
          desc_off,
          lut_offs[tbl],
          s_base + si.hdr.w1_meta_off,
          s_base + si.hdr.w1_stream_off,
          ws.h_act.off + static_cast<uint64_t>(si.slot_k) * 4096ULL * 4ULL};
      const uint64_t lens[7] = {ws.h_lat.len,
                                slot_id_zero.len,
                                32ULL,
                                4096ULL,
                                si.hdr.w1_meta_len,
                                si.hdr.w1_stream_len,
                                4096ULL * 4ULL};
      if (Dispatch(kernels.tans_mxfp4_w1_act, 32, 1, 1, sc, 3, bufs, offs,
                   lens, 7, bar) != 0)
        return -1;
    }
  }
  if (ProfSyncFlush(&stg.moe_w1) != 0) return -1;
  if (ProfActive()) {
    for (uint32_t idx = 0; idx < count; ++idx) {
      const auto& si = subset[idx];
      const float* hp = WsF32(ws.h_act) + static_cast<size_t>(si.slot_k) * 4096u;
      for (uint32_t c = 0; c < 4096u; ++c) {
        if (hp[c] != 0.0f) stg.h_act_nz++;
      }
      stg.h_act_tot += 4096u;
    }
  }
  return 0;
}

int DecodeContext::DispatchMoeExpertsW2(const SlotDispatchInfo* subset, uint32_t count,
                         int barrier_after_last,
                         bool scales_already_decoded,
                         uint32_t desc_bank) {
  if (count == 0) return 0;
  // v6 HUF_PAIR slabs route to the v6 w2 dispatch (zskip or rm).
  if (Nc16IsV6Family(archive_version) && IsV6Slab(subset[0].hdr)) {
    for (uint32_t i = 1; i < count; ++i) {
      if (!IsV6Slab(subset[i].hdr)) {
        SetDecodeError("v6 moe w2 subset mixes slab versions");
        return -1;
      }
    }
    const uint32_t base = V6SlotBase(subset, count);
    if (base == UINT32_MAX) return -1;
    return DispatchMoeV6HufPairW2(subset, count, base, barrier_after_last,
                                  scales_already_decoded);
  }
  const uint64_t desc_stride = (ws.w2_desc.len >= 10ULL * 64ULL) ? 64ULL : 32ULL;

  if (!scales_already_decoded) {
    if (DispatchMoeV5E8m0Scales(subset, count, /*do_w1=*/false, /*do_w2=*/true,
                                /*barrier_after=*/1, desc_bank) != 0)
      return -1;
  }

  // Fast 1-dispatch batched path for homogeneous v5 w2_zskip_1l experts!
  bool can_batch_v5 = (kernels.tans_mxfp4_v5_w2_zskip_batch != nullptr);
  uint16_t tbl0 = 0;
  for (uint32_t idx = 0; idx < count; ++idx) {
    if ((subset[idx].hdr.flags & NC16_SLAB_FLAG_W2_V5_ZSKIP_1L) == 0) {
      can_batch_v5 = false;
      break;
    }
    if (idx == 0) {
      tbl0 = subset[idx].hdr.tbl_w2_nib;
    } else if (subset[idx].hdr.tbl_w2_nib != tbl0) {
      can_batch_v5 = false;
      break;
    }
  }
  if (can_batch_v5) {
    if (tbl0 >= NC16_DECODE_MAX_TABLES || !lut_valid[tbl0]) {
      SetDecodeError("invalid v5 w2_zskip table");
      return -1;
    }
    cur_moe_is_v5 = true;
    cur_moe_combine_slots = topk * 16u;
    const uint64_t desc_base_off =
        ws.v5_sc_desc.off + static_cast<uint64_t>(64u + desc_bank) * 64ULL;
    for (uint32_t idx = 0; idx < count; ++idx) {
      const auto& si = subset[idx];
      const uint64_t s_base = SlotBaseOff(si.slab_slot);
      const uint64_t g64_off = s_base + si.hdr.w2_col_off_off;
      const uint64_t cl_off = g64_off + 256ULL;
      const uint64_t st_off = s_base + si.hdr.w2_stream_off;
      int32_t* dp = reinterpret_cast<int32_t*>(
          ws_host + desc_base_off + static_cast<uint64_t>(idx) * 64ULL);
      dp[0] = si.slot_k;
      dp[1] = static_cast<int32_t>(si.hdr.w2_base_e8m0);
      dp[2] = static_cast<int32_t>(si.hdr.w2_stream_len / 2u);
      dp[3] = si.slot_k * 768;
      dp[4] = static_cast<int32_t>(static_cast<uint32_t>(g64_off & 0xFFFFFFFFULL));
      dp[5] = static_cast<int32_t>(static_cast<uint32_t>(g64_off >> 32));
      dp[6] = static_cast<int32_t>(static_cast<uint32_t>(cl_off & 0xFFFFFFFFULL));
      dp[7] = static_cast<int32_t>(static_cast<uint32_t>(cl_off >> 32));
      dp[8] = static_cast<int32_t>(static_cast<uint32_t>(st_off & 0xFFFFFFFFULL));
      dp[9] = static_cast<int32_t>(static_cast<uint32_t>(st_off >> 32));
    }
    const uint64_t total_sc_rows = static_cast<uint64_t>(topk) * 768ULL;
    const uint64_t sc[2] = {static_cast<uint64_t>(topk), total_sc_rows};
    void* const bufs[7] = {ws_buf,        ws_buf, ws_buf, dense_buf,
                           ws_buf, slab_pool_buf, ws_buf};
    const uint64_t offs[7] = {ws.h_act.off,        ws.top_w.off,
                              desc_base_off,       lut_offs[tbl0],
                              ws.v5_w2_scales.off, 0ULL,
                              ws.slot_out.off};
    const uint64_t lens[7] = {static_cast<uint64_t>(topk) * 4096ULL * 4ULL,
                              static_cast<uint64_t>(topk) * 4ULL,
                              static_cast<uint64_t>(count) * 64ULL,
                              4096ULL,
                              total_sc_rows * 128ULL,
                              slab_pool_bytes,
                              static_cast<uint64_t>(topk) * 16ULL * 768ULL * 4ULL};
    if (Dispatch(kernels.tans_mxfp4_v5_w2_zskip_batch, 8, count, 1, sc, 2,
                 bufs, offs, lens, 7, barrier_after_last) != 0)
      return -1;
    return ProfSyncFlush(&stg.moe_w2);
  }

  for (uint32_t idx = 0; idx < count; ++idx) {
    const auto& si = subset[idx];
    const uint64_t s_base = SlotBaseOff(si.slab_slot);
    const uint64_t desc_off = ws.w2_desc.off + static_cast<uint64_t>(si.slot_k) * desc_stride;
    int32_t* dptr = reinterpret_cast<int32_t*>(ws_host + desc_off);
    const int bar = (idx + 1 == count) ? barrier_after_last : 0;

    if (si.hdr.flags & NC16_SLAB_FLAG_W2_V5_ZSKIP_1L) {
      const uint16_t tbl = si.hdr.tbl_w2_nib;
      if (tbl >= NC16_DECODE_MAX_TABLES || !lut_valid[tbl] ||
          !kernels.tans_mxfp4_v5_w2_zskip) {
        SetDecodeError("invalid v5 w2_zskip table or kernel");
        return -1;
      }
      cur_moe_is_v5 = true;
      cur_moe_combine_slots = topk * 16u;
      dptr[0] = static_cast<int32_t>(si.hdr.n_alive);
      dptr[1] = dptr[2] = dptr[3] = dptr[4] = dptr[5] = dptr[6] = 0;
      dptr[7] = static_cast<int32_t>(si.hdr.w2_base_e8m0);
      const uint64_t w2_sc_slot_off =
          ws.v5_w2_scales.off + static_cast<uint64_t>(si.slot_k) * 768ULL * 128ULL;
      const uint64_t sc[5] = {1ULL, 768ULL, 64ULL, 4096ULL,
                              static_cast<uint64_t>(si.hdr.w2_stream_len / 2u)};
      void* const bufs[10] = {ws_buf,        param_f32_buf, ws_buf,
                              ws_buf,        dense_buf,     ws_buf,
                              slab_pool_buf, slab_pool_buf, slab_pool_buf,
                              ws_buf};
      const uint64_t offs[10] = {
          ws.h_act.off + static_cast<uint64_t>(si.slot_k) * 4096ULL * 4ULL,
          slot_id_zero.off,
          ws.top_w.off + static_cast<uint64_t>(si.slot_k) * 4ULL,
          desc_off,
          lut_offs[tbl],
          w2_sc_slot_off,
          s_base + si.hdr.w2_col_off_off,
          s_base + si.hdr.w2_col_off_off + 256ULL,
          s_base + si.hdr.w2_stream_off,
          ws.slot_out.off +
              static_cast<uint64_t>(si.slot_k) * 16ULL * 768ULL * 4ULL};
      const uint64_t lens[10] = {4096ULL * 4ULL,
                                 slot_id_zero.len,
                                 4ULL,
                                 32ULL,
                                 4096ULL,
                                 768ULL * 128ULL,
                                 256ULL,
                                 4096ULL,
                                 si.hdr.w2_stream_len,
                                 16ULL * 768ULL * 4ULL};
      if (Dispatch(kernels.tans_mxfp4_v5_w2_zskip, 8, 1, 1, sc, 5, bufs, offs,
                   lens, 10, bar) != 0)
        return -1;
      continue;
    }

    if (si.hdr.flags & NC16_SLAB_FLAG_W2_V5_ROWMAJOR) {
      const uint16_t tbl = si.hdr.tbl_w2_nib;
      if (tbl >= NC16_DECODE_MAX_TABLES || !lut_valid[tbl] ||
          !kernels.tans_mxfp4_v5_w2_rm) {
        SetDecodeError("invalid v5 w2_rm table or kernel");
        return -1;
      }
      cur_moe_is_v5 = true;
      cur_moe_combine_slots = topk;
      const uint32_t na = si.hdr.n_alive;
      const uint64_t alive_off =
          ws.v5_alive_idx.off + static_cast<uint64_t>(si.slot_k) * 4096ULL * 2ULL;
      ExtractAliveColsFromBitmap(
          si.hdr.alive_bitmap, reinterpret_cast<uint16_t*>(ws_host + alive_off),
          na);
      dptr[0] = static_cast<int32_t>(na);
      dptr[1] = dptr[2] = dptr[3] = 0;
      dptr[4] = static_cast<int32_t>(si.hdr.w2_base_e8m0);
      dptr[5] = dptr[6] = dptr[7] = 0;
      const uint64_t w2_sc_slot_off =
          ws.v5_w2_scales.off + static_cast<uint64_t>(si.slot_k) * 768ULL * 128ULL;
      const uint64_t sc[6] = {1ULL, 768ULL, 12ULL,
                              static_cast<uint64_t>(si.hdr.w2_stream_len / 2u),
                              768ULL, static_cast<uint64_t>(na)};
      void* const bufs[12] = {ws_buf,        param_f32_buf, ws_buf,
                              ws_buf,        dense_buf,     slab_pool_buf,
                              slab_pool_buf, slab_pool_buf, slab_pool_buf,
                              ws_buf,        ws_buf,        ws_buf};
      const uint64_t offs[12] = {
          ws.h_act.off + static_cast<uint64_t>(si.slot_k) * 4096ULL * 4ULL,
          slot_id_zero.off,
          ws.top_w.off + static_cast<uint64_t>(si.slot_k) * 4ULL,
          desc_off,
          lut_offs[tbl],
          s_base + si.hdr.w2_col_off_off,
          s_base + si.hdr.w2_orig_row_off,
          s_base + si.hdr.w2_grp_base_off,
          s_base + si.hdr.w2_stream_off,
          w2_sc_slot_off,
          alive_off,
          ws.slot_out.off + static_cast<uint64_t>(si.slot_k) * 768ULL * 4ULL};
      const uint64_t lens[12] = {4096ULL * 4ULL,
                                 slot_id_zero.len,
                                 4ULL,
                                 32ULL,
                                 4096ULL,
                                 3072ULL,
                                 1536ULL,
                                 48ULL,
                                 si.hdr.w2_stream_len,
                                 768ULL * 128ULL,
                                 static_cast<uint64_t>(na) * 2ULL,
                                 768ULL * 4ULL};
      if (Dispatch(kernels.tans_mxfp4_v5_w2_rm, 12, 1, 1, sc, 6, bufs, offs,
                   lens, 12, bar) != 0)
        return -1;
      continue;
    }

    cur_moe_is_v5 = false;
    cur_moe_combine_slots = topk * 32u;
    dptr[0] = 4096;
    dptr[1] = dptr[2] = dptr[3] = dptr[4] = dptr[5] = dptr[6] = dptr[7] = 0;

    if (UseCompactMoe(si.hdr)) {
      const uint64_t sc[3] = {1ULL, 4096ULL,
                              static_cast<uint64_t>(si.hdr.w2_stream_len)};
      void* const bufs[10] = {ws_buf,        ws_buf,        ws_buf,
                              param_f32_buf, ws_buf,        ws_buf,
                              param_f32_buf, slab_pool_buf, slab_pool_buf,
                              ws_buf};
      const uint64_t offs[10] = {
          ws.chunk_cnt.off + static_cast<uint64_t>(si.slot_k) * 32ULL * 4ULL,
          ws.chunk_col.off + static_cast<uint64_t>(si.slot_k) * 4096ULL * 4ULL,
          ws.chunk_val.off + static_cast<uint64_t>(si.slot_k) * 4096ULL * 4ULL,
          slot_id_zero.off,
          ws.top_w.off + static_cast<uint64_t>(si.slot_k) * 4ULL,
          desc_off,
          kvalues_mxfp4.off,
          s_base + si.hdr.w2_scales_off,
          s_base + si.hdr.w2_stream_off,
          ws.slot_out.off +
              static_cast<uint64_t>(si.slot_k) * 32ULL * 768ULL * 4ULL};
      const uint64_t lens[10] = {32ULL * 4ULL,
                                 4096ULL * 4ULL,
                                 4096ULL * 4ULL,
                                 slot_id_zero.len,
                                 4ULL,
                                 32ULL,
                                 kvalues_mxfp4.len,
                                 si.hdr.w2_scales_len,
                                 si.hdr.w2_stream_len,
                                 32ULL * 768ULL * 4ULL};
      if (Dispatch(kernels.tans_mxfp4_w2_raw_compact, 32, 1, 1, sc, 3, bufs,
                   offs, lens, 10, bar) != 0)
        return -1;
    } else if (si.hdr.flags & NC16_SLAB_FLAG_W2_RAW_KM) {
      const uint64_t sc[4] = {1ULL, 128ULL, 4096ULL,
                              static_cast<uint64_t>(si.hdr.w2_stream_len)};
      void* const bufs[9] = {ws_buf,        param_f32_buf, ws_buf,
                             ws_buf,        param_f32_buf, slab_pool_buf,
                             slab_pool_buf, slab_pool_buf, ws_buf};
      const uint64_t offs[9] = {
          ws.h_act.off + static_cast<uint64_t>(si.slot_k) * 4096ULL * 4ULL,
          slot_id_zero.off,
          ws.top_w.off + static_cast<uint64_t>(si.slot_k) * 4ULL,
          desc_off,
          kvalues_mxfp4.off,
          s_base + si.hdr.w2_scales_off,
          s_base + si.hdr.w2_col_off_off,
          s_base + si.hdr.w2_stream_off,
          ws.slot_out.off +
              static_cast<uint64_t>(si.slot_k) * 32ULL * 768ULL * 4ULL};
      const uint64_t lens[9] = {4096ULL * 4ULL,
                                slot_id_zero.len,
                                4ULL,
                                32ULL,
                                kvalues_mxfp4.len,
                                si.hdr.w2_scales_len,
                                si.hdr.w2_col_off_len,
                                si.hdr.w2_stream_len,
                                32ULL * 768ULL * 4ULL};
      if (Dispatch(kernels.tans_mxfp4_w2_raw_zskip, 32, 1, 1, sc, 4, bufs,
                   offs, lens, 9, bar) != 0)
        return -1;
    } else if (si.hdr.flags & NC16_SLAB_FLAG_W2_ZSKIP) {
      const uint16_t tbl = si.hdr.tbl_w2_nib;
      if (tbl >= NC16_DECODE_MAX_TABLES || !lut_valid[tbl]) {
        SetDecodeError("invalid expert tbl_w2_nib");
        return -1;
      }
      const uint64_t sc[4] = {1ULL, 128ULL, 4096ULL,
                              static_cast<uint64_t>(si.hdr.w2_stream_len / 4u)};
      void* const bufs[9] = {ws_buf,        param_f32_buf, ws_buf,
                             ws_buf,        dense_buf,     slab_pool_buf,
                             slab_pool_buf, slab_pool_buf, ws_buf};
      const uint64_t offs[9] = {
          ws.h_act.off + static_cast<uint64_t>(si.slot_k) * 4096ULL * 4ULL,
          slot_id_zero.off,
          ws.top_w.off + static_cast<uint64_t>(si.slot_k) * 4ULL,
          desc_off,
          lut_offs[tbl],
          s_base + si.hdr.w2_scales_off,
          s_base + si.hdr.w2_col_off_off,
          s_base + si.hdr.w2_stream_off,
          ws.slot_out.off +
              static_cast<uint64_t>(si.slot_k) * 32ULL * 768ULL * 4ULL};
      const uint64_t lens[9] = {4096ULL * 4ULL,
                                slot_id_zero.len,
                                4ULL,
                                32ULL,
                                4096ULL,
                                si.hdr.w2_scales_len,
                                si.hdr.w2_col_off_len,
                                si.hdr.w2_stream_len,
                                32ULL * 768ULL * 4ULL};
      if (Dispatch(kernels.tans_mxfp4_w2_zskip, 32, 1, 1, sc, 4, bufs, offs,
                   lens, 9, bar) != 0)
        return -1;
    } else {
      SetDecodeError("unsupported expert slab w2 flags");
      return -1;
    }
  }
  return ProfSyncFlush(&stg.moe_w2);
}

}  // namespace nc16_decode_internal
#pragma GCC visibility pop
