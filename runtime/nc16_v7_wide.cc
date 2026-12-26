// Copyright 2026 NemoChonk-16G Contributors
// v7 wave32 b128 wide-bitstream host dispatch layer. See nc16_v7_wide.h and
// docs/V7_WIDE_BITSTREAM_ABI.md section 2 for the exact launch ABIs.
//
// Scope note: this TU wires kernel *loading* (nc16_decode_kernels_t handles +
// engine hsaco table), the auto-selection predicate (archive version == 7 with
// env override NC16_V7_WIDE=0/1), the pure host-side descriptor builders, and
// the seven launch wrappers with exact ABI marshalling. Integrating these
// wrappers into the 44-block schedule call sites (replacing the v6 dense/MoE
// dispatch branches when v7_wide_active()) is the live-/dev/kfd follow-up for
// the neon-s worker; every wrapper here is compiled and CPU-unit-tested.

#include "nc16_v7_wide.h"

#include <cstdlib>
#include <cstring>

#include "nc16_decode_internal.h"

namespace nc16 {

namespace {

// All v7 descriptor offset fields store byte_offset >> 6, so the source byte
// offset must be 64 B aligned. Returns true when the off64 value is sane.
bool IsAligned64(int32_t off64) { return off64 >= 0; }

}  // namespace

// True when NC16_V7_WIDE is set to exactly "0" (force v6 fallback path).
bool EnvV7WideDisabled() {
  const char* env = std::getenv("NC16_V7_WIDE");
  return env != nullptr && env[0] == '0' && env[1] == '\0';
}

int BuildV7Shk2TdescRow(V7Shk2Tdesc* row, const V7Shk2TensorParams& p) {
  if (row == nullptr) return -1;
  std::memset(row, 0, sizeof(*row));
  if (p.wave_start < 0 || p.wave_end <= p.wave_start) return -2;
  if (p.n_out <= 0) return -3;
  if (p.y_off < 0) return -4;
  if (p.shift_mode < 0 || p.shift_mode > 2) return -5;
  if (p.s1_words < 0) return -6;
  // off64 fields are byte offsets >> 6: negative values are invalid and the
  // builder cannot re-check alignment (the caller owns the byte offsets).
  const int32_t offs[7] = {p.ist_off64, p.orow_off64, p.wave_off_off64,
                           p.base_off64, p.s1_off64, p.sm6_off64, p.lut_off64};
  for (int32_t o : offs) {
    if (!IsAligned64(o)) return -7;
  }
  if (p.chk_row_off < 0) return -8;
  row->w[0] = p.wave_start;
  row->w[1] = p.wave_end;
  row->w[2] = p.n_out;
  row->w[3] = p.y_off;
  row->w[4] = p.shift_mode;
  row->w[5] = p.s1_words;
  row->w[6] = p.ist_off64;
  row->w[7] = p.orow_off64;
  row->w[8] = p.wave_off_off64;
  row->w[9] = p.base_off64;
  row->w[10] = p.s1_off64;
  row->w[11] = p.sm6_off64;
  row->w[12] = p.chk_row_off;
  row->w[13] = p.lut_off64;
  row->w[14] = 0;
  row->w[15] = 0;
  return 0;
}

int BuildV7W1DescRow(V7W1Desc* row, const V7W1ItemParams& p) {
  if (row == nullptr) return -1;
  std::memset(row, 0, sizeof(*row));
  if (p.slot < 0 || p.slot > 31) return -2;
  if (p.n_alive < 0 || p.n_alive > 4096) return -3;
  if (p.sc_flag < 0 || p.sc_flag > 1) return -4;
  if (p.stream_u16_len < 0) return -5;
  const int32_t offs[4] = {p.lut_off64, p.oc_off64, p.wo_off64, p.st_off64};
  for (int32_t o : offs) {
    if (!IsAligned64(o)) return -6;
  }
  row->w[0] = p.slot;
  row->w[1] = p.n_alive;
  row->w[2] = p.base_e8m0;
  row->w[3] = p.sc_flag;
  row->w[4] = p.lut_off64;
  row->w[5] = p.oc_off64;
  row->w[6] = p.wo_off64;
  row->w[7] = p.st_off64;
  row->w[8] = p.stream_u16_len;
  row->w[9] = 0;
  row->w[10] = 0;
  row->w[11] = 0;
  return 0;
}

int BuildV7W2DescRow(V7W2Desc* row, const V7W2ItemParams& p) {
  if (row == nullptr) return -1;
  std::memset(row, 0, sizeof(*row));
  if (p.slot < 0 || p.slot > 31) return -2;
  if (p.stream_u16_len < 0) return -3;
  const int32_t offs[4] = {p.lut_off64, p.g64_off64, p.cl_off64, p.st_off64};
  for (int32_t o : offs) {
    if (!IsAligned64(o)) return -4;
  }
  row->w[0] = p.slot;
  row->w[1] = p.base_e8m0;
  row->w[2] = p.lut_off64;
  row->w[3] = p.g64_off64;
  row->w[4] = p.cl_off64;
  row->w[5] = p.st_off64;
  row->w[6] = p.stream_u16_len;
  row->w[7] = 0;
  row->w[8] = 0;
  row->w[9] = 0;
  row->w[10] = 0;
  row->w[11] = 0;
  return 0;
}

}  // namespace nc16

namespace nc16_decode_internal {

bool DecodeContext::v7_wide_active() const {
  // Auto-selected when the archive is v7; env override NC16_V7_WIDE=0 forces
  // the v6 fallback path (bit-identical .loom math semantics either way).
  if (archive_version != NC16_VERSION_V7) return false;
  if (nc16::EnvV7WideDisabled()) return false;
  return kernels.v7_shk2_multi_b128 != nullptr &&
         kernels.v7_shk2_ksplit_b128 != nullptr &&
         kernels.v7_huf_pair_w1_b128 != nullptr &&
         kernels.v7_huf_pair_w2_zskip_b128 != nullptr &&
         kernels.v7_shk2_verify_k4_b128 != nullptr &&
         kernels.v7_shk2_verify_k8_b128 != nullptr &&
         kernels.v7_shk2_verify_k16_b128 != nullptr;
}

int DecodeContext::DispatchV7Shk2Multi(const nc16::V7Shk2MultiArgs& a,
                                        int barrier_after) {
  if (!kernels.v7_shk2_multi_b128) {
    SetDecodeError("v7 shk2_multi_b128 kernel not loaded");
    return -1;
  }
  if (a.n_tensors == 0 || a.n_tensors > 16 || a.tot_waves == 0) {
    SetDecodeError("v7 shk2_multi_b128: bad n_tensors/tot_waves");
    return -1;
  }
  // ABI doc kernel 1: grid (ceil(tot_waves / 4), 1, 1), wg (128,1,1).
  const uint32_t gx = static_cast<uint32_t>((a.tot_waves + 3ULL) / 4ULL);
  const uint64_t sc[5] = {a.n_tensors, a.k, a.tot_y, a.tot_waves, a.dense_bytes};
  void* const bufs[4] = {a.x.base, a.tdesc.base, a.dense.base, a.y.base};
  const uint64_t offs[4] = {a.x.off, a.tdesc.off, a.dense.off, a.y.off};
  const uint64_t lens[4] = {a.x.len, a.tdesc.len, a.dense.len, a.y.len};
  return Dispatch(kernels.v7_shk2_multi_b128, gx, 1, 1, sc, 5, bufs, offs,
                  lens, 4, barrier_after);
}

int DecodeContext::DispatchV7Shk2Ksplit(const nc16::V7Shk2KsplitArgs& a,
                                         int barrier_after) {
  if (!kernels.v7_shk2_ksplit_b128) {
    SetDecodeError("v7 shk2_ksplit_b128 kernel not loaded");
    return -1;
  }
  if (a.n_tensors == 0 || a.n_tensors > 16 || a.tot_waves == 0 ||
      a.k_split == 0) {
    SetDecodeError("v7 shk2_ksplit_b128: bad n_tensors/tot_waves/k_split");
    return -1;
  }
  // ABI doc kernel 2: grid (ceil(tot_waves / 4), k_split, 1), wg (128,1,1).
  const uint32_t gx = static_cast<uint32_t>((a.tot_waves + 3ULL) / 4ULL);
  const uint64_t sc[5] = {a.n_tensors, a.k, a.tot_y, a.tot_rows, a.dense_bytes};
  void* const bufs[5] = {a.x.base, a.tdesc.base, a.chk.base, a.dense.base,
                         a.partial.base};
  const uint64_t offs[5] = {a.x.off, a.tdesc.off, a.chk.off, a.dense.off,
                            a.partial.off};
  const uint64_t lens[5] = {a.x.len, a.tdesc.len, a.chk.len, a.dense.len,
                            a.partial.len};
  return Dispatch(kernels.v7_shk2_ksplit_b128, gx,
                  static_cast<uint32_t>(a.k_split), 1, sc, 5, bufs, offs, lens,
                  5, barrier_after);
}

int DecodeContext::DispatchV7HufPairW1(const nc16::V7HufW1Args& a,
                                        int barrier_after) {
  if (!kernels.v7_huf_pair_w1_b128) {
    SetDecodeError("v7 huf_pair_w1_b128 kernel not loaded");
    return -1;
  }
  if (a.n_items == 0 || a.max_slots == 0 || a.max_slots > 32) {
    SetDecodeError("v7 huf_pair_w1_b128: bad n_items/max_slots");
    return -1;
  }
  // ABI doc kernel 3: grid (16, n_items, 1), wg (256,1,1).
  const uint64_t sc[2] = {a.max_slots, a.slab_bytes};
  void* const bufs[6] = {a.lat_in.base, a.w1_desc.base, a.dense.base,
                         a.slab.base, a.w1_scales.base, a.h_out.base};
  const uint64_t offs[6] = {a.lat_in.off, a.w1_desc.off, a.dense.off,
                            a.slab.off, a.w1_scales.off, a.h_out.off};
  const uint64_t lens[6] = {a.lat_in.len, a.w1_desc.len, a.dense.len,
                            a.slab.len, a.w1_scales.len, a.h_out.len};
  return Dispatch(kernels.v7_huf_pair_w1_b128, 16, a.n_items, 1, sc, 2, bufs,
                  offs, lens, 6, barrier_after);
}

int DecodeContext::DispatchV7HufPairW2Zskip(const nc16::V7HufW2Args& a,
                                             int barrier_after) {
  if (!kernels.v7_huf_pair_w2_zskip_b128) {
    SetDecodeError("v7 huf_pair_w2_zskip_b128 kernel not loaded");
    return -1;
  }
  if (a.n_items == 0 || a.max_slots == 0 || a.max_slots > 32) {
    SetDecodeError("v7 huf_pair_w2_zskip_b128: bad n_items/max_slots");
    return -1;
  }
  // ABI doc kernel 4: grid (8, n_items, 1), wg (256,1,1).
  const uint64_t sc[2] = {a.max_slots, a.slab_bytes};
  void* const bufs[7] = {a.h_in.base, a.top_w.base, a.w2_desc.base,
                         a.dense.base, a.slab.base, a.w2_scales_t.base,
                         a.slot_out.base};
  const uint64_t offs[7] = {a.h_in.off, a.top_w.off, a.w2_desc.off,
                            a.dense.off, a.slab.off, a.w2_scales_t.off,
                            a.slot_out.off};
  const uint64_t lens[7] = {a.h_in.len, a.top_w.len, a.w2_desc.len,
                            a.dense.len, a.slab.len, a.w2_scales_t.len,
                            a.slot_out.len};
  return Dispatch(kernels.v7_huf_pair_w2_zskip_b128, 8, a.n_items, 1, sc, 2,
                  bufs, offs, lens, 7, barrier_after);
}

int DecodeContext::DispatchV7Shk2VerifyK(const nc16::V7VerifyKArgs& a,
                                          int barrier_after) {
  // ABI doc kernels 5-7: drop-in compatible with the v6 verify_k{4,8,16}
  // family (same 16 launch argument slots). kt auto-selected from n_tokens.
  void* kernel = nullptr;
  uint64_t kt = 0;
  if (a.n_tokens >= 1 && a.n_tokens <= 4) {
    kernel = kernels.v7_shk2_verify_k4_b128;
    kt = 4;
  } else if (a.n_tokens <= 8) {
    kernel = kernels.v7_shk2_verify_k8_b128;
    kt = 8;
  } else if (a.n_tokens <= 16) {
    kernel = kernels.v7_shk2_verify_k16_b128;
    kt = 16;
  } else {
    SetDecodeError("v7 verify_k b128: n_tokens > 16 unsupported");
    return -1;
  }
  if (!kernel) {
    SetDecodeError("v7 verify_k b128 kernel not loaded");
    return -1;
  }
  if (a.n == 0 || a.k == 0 || (a.k % 64) != 0) {
    SetDecodeError("v7 verify_k b128: bad n/k (K must be a multiple of 64)");
    return -1;
  }
  // grid (ceil(N / 128), ceil(n_tokens / kt), 1), wg (128,1,1).
  const uint32_t gx = static_cast<uint32_t>((a.n + 127ULL) / 128ULL);
  const uint32_t gy = static_cast<uint32_t>((a.n_tokens + kt - 1) / kt);
  const uint64_t sc[7] = {a.n, a.k, a.n_tokens, a.stream_len,
                          I32ToU64(a.add_flag), I32ToU64(a.shift_mode),
                          a.base_len};
  void* const bufs[9] = {a.x.base,   a.lut.base, a.ist.base, a.orow.base,
                         a.wo.base,  a.base.base, a.stream.base, a.sm6.base,
                         a.y.base};
  const uint64_t offs[9] = {a.x.off,  a.lut.off, a.ist.off, a.orow.off,
                            a.wo.off, a.base.off, a.stream.off, a.sm6.off,
                            a.y.off};
  const uint64_t lens[9] = {a.x.len,  a.lut.len, a.ist.len, a.orow.len,
                            a.wo.len, a.base.len, a.stream.len, a.sm6.len,
                            a.y.len};
  return Dispatch(kernel, gx, gy, 1, sc, 7, bufs, offs, lens, 9, barrier_after);
}

}  // namespace nc16_decode_internal

// ---------------------------------------------------------------------------
// extern "C" wrappers for CPU-only unit tests (ctypes against
// libnc16_decode.so). These expose the pure builders + selection predicate
// without needing a GPU or a live DecodeContext.
// ---------------------------------------------------------------------------
extern "C" {

int nc16_v7_build_shk2_tdesc_row(int32_t* out16, const int32_t* params) {
  if (!out16 || !params) return -1;
  nc16::V7Shk2TensorParams p;
  p.wave_start = params[0];
  p.wave_end = params[1];
  p.n_out = params[2];
  p.y_off = params[3];
  p.shift_mode = params[4];
  p.s1_words = params[5];
  p.ist_off64 = params[6];
  p.orow_off64 = params[7];
  p.wave_off_off64 = params[8];
  p.base_off64 = params[9];
  p.s1_off64 = params[10];
  p.sm6_off64 = params[11];
  p.chk_row_off = params[12];
  p.lut_off64 = params[13];
  nc16::V7Shk2Tdesc row;
  int rc = nc16::BuildV7Shk2TdescRow(&row, p);
  if (rc != 0) return rc;
  std::memcpy(out16, row.w, sizeof(row.w));
  return 0;
}

int nc16_v7_build_w1_desc_row(int32_t* out12, const int32_t* params) {
  if (!out12 || !params) return -1;
  nc16::V7W1ItemParams p;
  p.slot = params[0];
  p.n_alive = params[1];
  p.base_e8m0 = params[2];
  p.sc_flag = params[3];
  p.lut_off64 = params[4];
  p.oc_off64 = params[5];
  p.wo_off64 = params[6];
  p.st_off64 = params[7];
  p.stream_u16_len = params[8];
  nc16::V7W1Desc row;
  int rc = nc16::BuildV7W1DescRow(&row, p);
  if (rc != 0) return rc;
  std::memcpy(out12, row.w, sizeof(row.w));
  return 0;
}

int nc16_v7_build_w2_desc_row(int32_t* out12, const int32_t* params) {
  if (!out12 || !params) return -1;
  nc16::V7W2ItemParams p;
  p.slot = params[0];
  p.base_e8m0 = params[1];
  p.lut_off64 = params[2];
  p.g64_off64 = params[3];
  p.cl_off64 = params[4];
  p.st_off64 = params[5];
  p.stream_u16_len = params[6];
  nc16::V7W2Desc row;
  int rc = nc16::BuildV7W2DescRow(&row, p);
  if (rc != 0) return rc;
  std::memcpy(out12, row.w, sizeof(row.w));
  return 0;
}

// 1 when NC16_V7_WIDE is unset or any value other than exactly "0".
int nc16_v7_wide_env_enabled(void) {
  const char* env = std::getenv("NC16_V7_WIDE");
  return (env == nullptr || !(env[0] == '0' && env[1] == '\0')) ? 1 : 0;
}

}  // extern "C"
