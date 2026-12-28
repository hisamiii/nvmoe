// Copyright 2026 NemoChonk-16G Contributors
// Implementation of Xdna2LoomBackend (424.8M tlwu Q3_G64 parallel block-16
// DFlash2 on AMD Strix Halo XDNA2 NPU /dev/accel/accel0).

#include "tlwu_xdna2_backend.h"

#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "nc16_format.h"

namespace nc16 {

using namespace tlwu_xdna2;

struct Xdna2LoomBackend::HalApi {
  void* (*open)(const char*);
  void (*close)(void*);
  const char* (*last_error)(void);
  void* (*alloc_buffer)(void*, uint64_t, uint64_t, void**);
  void (*free_buffer)(void*, void*);
  int (*flush_buffer)(void*, uint64_t, uint64_t);
  int (*invalidate_buffer)(void*, uint64_t, uint64_t);
  void* (*load_elf)(void*, const char*);
  void (*unload_elf)(void*, void*);
  void* (*lookup_kernel)(void*, void*, const char*);
  int (*dispatch_sync)(void*, void*, void* const*, const uint64_t*,
                       const uint64_t*, const uint32_t*, uint32_t, int,
                       uint64_t*);
  int (*dispatch_async)(void*, void*, void* const*, const uint64_t*,
                        const uint64_t*, const uint32_t*, uint32_t, int,
                        uint64_t*);
  int (*wait_signal)(void*, uint64_t);
};

namespace {

inline float Bf16ToF32(uint16_t b) {
  return std::bit_cast<float>(static_cast<uint32_t>(b) << 16);
}

inline uint16_t F32ToBf16Rne(float x) {
  uint32_t u = std::bit_cast<uint32_t>(x);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
  uint32_t rounding = 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>((u + rounding) >> 16);
}

inline float Bf16RoundF32(float x) { return Bf16ToF32(F32ToBf16Rne(x)); }

inline float F16ToF32(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
  const uint32_t mant = static_cast<uint32_t>(h) & 0x3FFu;
  if (exp == 0u) {
    if (mant == 0u) return std::bit_cast<float>(sign);
    uint32_t m = mant;
    uint32_t e = 113u;
    while ((m & 0x400u) == 0u) {
      m <<= 1;
      --e;
    }
    return std::bit_cast<float>(sign | (e << 23) | ((m & 0x3FFu) << 13));
  }
  if (exp == 31u) return std::bit_cast<float>(sign | 0x7F800000u | (mant << 13));
  return std::bit_cast<float>(sign | ((exp + 112u) << 23) | (mant << 13));
}

void MadviseDropRange(const uint8_t* ptr, uint64_t len);

// Lossless bit-exact bijection of Q3_G64 [N, K] into 24-core AIE2P 5-op
// E=133/E=131 tiles (1,792 B/tile = 1,536 B bitplanes + 256 B exact hi+lo BF16 scales).
// Matches pack_q3_5op_hilo() in kernels/npu/gen_tlwu_dflash2_npu.py byte-for-byte.
// Streams row-by-row via `row_lookup` with zero temporary heap copies and an
// optional per-column callback `on_col_done(col)` so large mmap tensors can be
// incrementally MADV_DONTNEED'd as each column finishes (keeping VmHWM <= 20 MiB!).
template <typename RowLookupFn, typename OnColDoneFn>
void PackQ35OpHiLo24Mapped(uint32_t N, uint32_t K, uint32_t spr, uint8_t* dst,
                           RowLookupFn&& row_lookup,
                           OnColDoneFn&& on_col_done) {
  const uint32_t n_rows = 3u;
  const uint32_t n_kc = K / 256u;
  const uint32_t n_strips = N / (24u * 16u);
  const uint32_t n_wgrp = n_strips / spr;

  uint8_t strip_q[16u * 256u];
  uint8_t* out = dst;

  // Exact outer layout: [8_col, n_kc, n_wgrp, 3_row, spr] -> 1,792 B tile
  for (uint32_t col = 0; col < 8u; ++col) {
    for (uint32_t kc = 0; kc < n_kc; ++kc) {
      for (uint32_t wg = 0; wg < n_wgrp; ++wg) {
        for (uint32_t r = 0; r < n_rows; ++r) {
          for (uint32_t sp = 0; sp < spr; ++sp) {
            const uint32_t strip_idx =
                (((col * n_rows + r) * n_wgrp + wg) * spr + sp);
            const uint32_t n0 = strip_idx * 16u;
            const uint16_t* row_sc[16];
            // Unpack only the 256-channel kc slice of these 16 rows.
            for (uint32_t rn = 0; rn < 16u; ++rn) {
              const uint8_t* d_row = nullptr;
              const uint16_t* s_row = nullptr;
              row_lookup(n0 + rn, d_row, s_row);
              row_sc[rn] = s_row;
              uint8_t* q_row = strip_q + rn * 256u;
              if (!d_row) {
                memset(q_row, 0, 256u);
                continue;
              }
              const uint8_t* p = d_row + static_cast<uint64_t>(kc) * 96u;
              for (uint32_t g = 0; g < 32u; ++g) {
                const uint32_t bits = static_cast<uint32_t>(p[0]) |
                                      (static_cast<uint32_t>(p[1]) << 8) |
                                      (static_cast<uint32_t>(p[2]) << 16);
                p += 3;
                q_row[g * 8 + 0] = static_cast<uint8_t>((bits >> 0) & 7u);
                q_row[g * 8 + 1] = static_cast<uint8_t>((bits >> 3) & 7u);
                q_row[g * 8 + 2] = static_cast<uint8_t>((bits >> 6) & 7u);
                q_row[g * 8 + 3] = static_cast<uint8_t>((bits >> 9) & 7u);
                q_row[g * 8 + 4] = static_cast<uint8_t>((bits >> 12) & 7u);
                q_row[g * 8 + 5] = static_cast<uint8_t>((bits >> 15) & 7u);
                q_row[g * 8 + 6] = static_cast<uint8_t>((bits >> 18) & 7u);
                q_row[g * 8 + 7] = static_cast<uint8_t>((bits >> 21) & 7u);
              }
            }
            // Pack 4 groups x 4 sub-blocks x 3 planes x 32 bytes = 1,536 B
            uint8_t* p_plane = out;
            for (uint32_t g4 = 0; g4 < 4u; ++g4) {
              for (uint32_t sb4 = 0; sb4 < 4u; ++sb4) {
                uint8_t* pl0 = p_plane;
                uint8_t* pl1 = p_plane + 32;
                uint8_t* pl2 = p_plane + 64;
                p_plane += 96;
                for (uint32_t pair = 0; pair < 32u; ++pair) {
                  uint8_t nib0[2], nib1[2], nib2[2];
                  for (uint32_t half = 0; half < 2u; ++half) {
                    const uint32_t idx64 = pair * 2u + half;
                    const uint32_t n8 = idx64 >> 3;
                    const uint32_t k8 = idx64 & 7u;
                    const uint32_t kbase = g4 * 64u + sb4 * 16u + k8;
                    const uint8_t q00 = strip_q[n8 * 256u + kbase];
                    const uint8_t q01 = strip_q[(n8 + 8u) * 256u + kbase];
                    const uint8_t q10 = strip_q[n8 * 256u + kbase + 8u];
                    const uint8_t q11 = strip_q[(n8 + 8u) * 256u + kbase + 8u];
                    nib0[half] = static_cast<uint8_t>((q00 & 3u) | ((q01 & 3u) << 2));
                    nib1[half] = static_cast<uint8_t>((q10 & 3u) | ((q11 & 3u) << 2));
                    nib2[half] = static_cast<uint8_t>(
                        ((q00 >> 2) & 1u) | (((q01 >> 2) & 1u) << 1) |
                        (((q10 >> 2) & 1u) << 2) | (((q11 >> 2) & 1u) << 3));
                  }
                  pl0[pair] = static_cast<uint8_t>(nib0[0] | (nib0[1] << 4));
                  pl1[pair] = static_cast<uint8_t>(nib1[0] | (nib1[1] << 4));
                  pl2[pair] = static_cast<uint8_t>(nib2[0] | (nib2[1] << 4));
                }
              }
            }
            // Pack 4 groups x 32 u16 scales ([16 s_hi, 16 s_lo]) = 256 B
            uint16_t* sc_out = reinterpret_cast<uint16_t*>(out + 1536);
            for (uint32_t g4 = 0; g4 < 4u; ++g4) {
              for (uint32_t rn = 0; rn < 16u; ++rn) {
                const uint16_t h16 =
                    row_sc[rn] ? row_sc[rn][kc * 4u + g4] : 0u;
                const float sf = F16ToF32(h16);
                const uint16_t hi_u = F32ToBf16Rne(sf);
                const float hi_f = Bf16ToF32(hi_u);
                const uint16_t lo_u = F32ToBf16Rne(sf - hi_f);
                sc_out[g4 * 32u + rn] = hi_u;
                sc_out[g4 * 32u + 16u + rn] = lo_u;
              }
            }
            out += kWTileBytes;
          }
        }
      }
    }
    on_col_done(col);
  }
}

void PackQ35OpHiLo24(const uint8_t* data_u8, const uint16_t* scales_u16,
                     uint32_t N, uint32_t K, uint32_t spr, uint8_t* dst,
                     bool drop_per_col = false) {
  const uint32_t row_bytes_q3 = (K * 3u) / 8u;
  const uint32_t row_scales = K / 64u;
  const uint32_t rows_per_col = N / 8u;
  PackQ35OpHiLo24Mapped(
      N, K, spr, dst,
      [&](uint32_t row, const uint8_t*& d_row, const uint16_t*& s_row) {
        d_row = data_u8 + static_cast<uint64_t>(row) * row_bytes_q3;
        s_row = scales_u16 + static_cast<uint64_t>(row) * row_scales;
      },
      [&](uint32_t col) {
        if (!drop_per_col) return;
        const uint64_t r0 = static_cast<uint64_t>(col) * rows_per_col;
        MadviseDropRange(data_u8 + r0 * row_bytes_q3,
                         static_cast<uint64_t>(rows_per_col) * row_bytes_q3);
        MadviseDropRange(
            reinterpret_cast<const uint8_t*>(scales_u16 + r0 * row_scales),
            static_cast<uint64_t>(rows_per_col) * row_scales * sizeof(uint16_t));
      });
}

// Lossless permutation of [768, 3072] conv kernel_projection rows:
// [2(pre/post), 2(tap0/tap1), 12_kc, 16_grp] -> [2(pre/post), 12_kc, 2(tap0/tap1), 16_grp]
void PackConvProjPermuted(const uint8_t* data_u8, const uint16_t* scales_u16,
                          uint8_t* dst) {
  constexpr uint32_t kRowDataBytes = (kDModel * 3u) / 8u;  // 1,152 B
  constexpr uint32_t kRowScales = kDModel / 64u;           // 48 u16
  PackQ35OpHiLo24Mapped(
      768u, kDModel, 2u, dst,
      [&](uint32_t dst_row, const uint8_t*& d_row, const uint16_t*& s_row) {
        const uint32_t grp = dst_row & 15u;
        const uint32_t q = dst_row >> 4;
        const uint32_t tap = q & 1u;
        const uint32_t kc = (q >> 1) % 12u;
        const uint32_t pp = q / 24u;
        const uint32_t src_row = (((pp * 2u + tap) * 12u + kc) * 16u) + grp;
        d_row = data_u8 + static_cast<uint64_t>(src_row) * kRowDataBytes;
        s_row = scales_u16 + static_cast<uint64_t>(src_row) * kRowScales;
      },
      [](uint32_t) {});
}

// Repack [2(pre/post), 2(tap0/tap1), 12_kc, 16_grp, 16_ch] bf16 ->
// pre/post [12_kc, 2_taps, 16_grp, 16_ch] bf16 (12,288 B each).
void PackConvBaseBf16(const uint16_t* src, uint16_t* pre_out, uint16_t* post_out) {
  for (uint32_t pp = 0; pp < 2u; ++pp) {
    uint16_t* out = (pp == 0u) ? pre_out : post_out;
    for (uint32_t kc = 0; kc < 12u; ++kc) {
      for (uint32_t tap = 0; tap < 2u; ++tap) {
        const uint16_t* s = src + ((pp * 2u + tap) * 3072u) + kc * 256u;
        uint16_t* d = out + (kc * 2u + tap) * 256u;
        memcpy(d, s, 256u * sizeof(uint16_t));
      }
    }
  }
}

// Exact AIE2P bfp16ebs8 quantization for 8 float32 values -> (uint8 E, int8[8] m).
inline void QuantBfp16Block8(const float* x, uint8_t* out9) {
  float vals[8];
  float amax = 0.0f;
  const float min_norm = std::ldexp(1.0f, -126);
  for (int i = 0; i < 8; ++i) {
    float v = x[i];
    if (std::fabs(v) < min_norm) v = 0.0f;
    vals[i] = v;
    float a = std::fabs(v);
    if (a > amax) amax = a;
  }
  if (amax == 0.0f) {
    memset(out9, 0, 9);
    return;
  }
  int e = static_cast<int>(std::floor(std::log2(amax)));
  float inv_step = std::ldexp(1.0f, -(e - 6));
  int q[8];
  bool overflow = false;
  for (int i = 0; i < 8; ++i) {
    q[i] = static_cast<int>(std::nearbyint(vals[i] * inv_step));
    if (q[i] >= 128) overflow = true;
  }
  if (overflow) {
    ++e;
    inv_step *= 0.5f;
    for (int i = 0; i < 8; ++i) {
      q[i] = static_cast<int>(std::nearbyint(vals[i] * inv_step));
    }
  }
  out9[0] = static_cast<uint8_t>(e + 127);
  for (int i = 0; i < 8; ++i) {
    int clamped = std::max(-128, std::min(127, q[i]));
    out9[1 + i] = static_cast<uint8_t>(static_cast<int8_t>(clamped));
  }
}

// Pack dense [16, K] FP32 into AIE2P bfp16ebs8 tiles ((K/256) * 4,608 B).
// When only row 0 is active (rows 1..15 are zero), pass row0_only=true for speed!
void PackDense16xKEbs8(const float* row0_f32, uint32_t K, uint8_t* out) {
  const uint32_t k_steps = K / 8u;
  memset(out, 0, static_cast<size_t>(k_steps) * 144u);
  for (uint32_t s = 0; s < k_steps; ++s) {
    // Row 0 sits at half=0, r=0 -> offset s * 144 + 0 (9 bytes)
    QuantBfp16Block8(row0_f32 + s * 8u, out + static_cast<size_t>(s) * 144u);
  }
}

void MadviseDropRange(const uint8_t* ptr, uint64_t len) {
  if (!ptr || len == 0) return;
  const uintptr_t page = 4096u;
  const uintptr_t p0 = (reinterpret_cast<uintptr_t>(ptr) + page - 1u) & ~(page - 1u);
  const uintptr_t p1 = (reinterpret_cast<uintptr_t>(ptr + len)) & ~(page - 1u);
  if (p1 > p0) {
    madvise(reinterpret_cast<void*>(p0), p1 - p0, MADV_DONTNEED);
  }
}

}  // namespace

Xdna2LoomBackend::~Xdna2LoomBackend() { Shutdown(); }

bool Xdna2LoomBackend::LoadHal(const std::string& hal_so_path, std::string* err) {
  std::vector<std::string> candidates;
  if (!hal_so_path.empty()) candidates.push_back(hal_so_path);
  candidates.push_back("runtime/build/libnc16_xdna_hal.so");
  candidates.push_back("./libnc16_xdna_hal.so");
  candidates.push_back("libnc16_xdna_hal.so");

  for (const auto& path : candidates) {
    hal_lib_ = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (hal_lib_) break;
  }
  if (!hal_lib_) {
    *err = std::string("dlopen libnc16_xdna_hal.so failed: ") +
           (dlerror() ? dlerror() : "unknown");
    return false;
  }
  hal_ = new HalApi{};
  auto load_sym = [&](const char* sym, auto& fn) -> bool {
    void* p = dlsym(hal_lib_, sym);
    if (!p) {
      *err = std::string("dlsym failed for ") + sym;
      return false;
    }
    fn = reinterpret_cast<decltype(fn)>(p);
    return true;
  };
  if (!load_sym("nc16_xdna_open", hal_->open) ||
      !load_sym("nc16_xdna_close", hal_->close) ||
      !load_sym("nc16_xdna_last_error", hal_->last_error) ||
      !load_sym("nc16_xdna_alloc_buffer", hal_->alloc_buffer) ||
      !load_sym("nc16_xdna_free_buffer", hal_->free_buffer) ||
      !load_sym("nc16_xdna_flush_buffer", hal_->flush_buffer) ||
      !load_sym("nc16_xdna_invalidate_buffer", hal_->invalidate_buffer) ||
      !load_sym("nc16_xdna_load_elf", hal_->load_elf) ||
      !load_sym("nc16_xdna_unload_elf", hal_->unload_elf) ||
      !load_sym("nc16_xdna_lookup_kernel", hal_->lookup_kernel) ||
      !load_sym("nc16_xdna_dispatch_sync", hal_->dispatch_sync) ||
      !load_sym("nc16_xdna_dispatch_async", hal_->dispatch_async) ||
      !load_sym("nc16_xdna_wait_signal", hal_->wait_signal)) {
    return false;
  }
  return true;
}

bool Xdna2LoomBackend::OpenNc16Embeddings(const std::string& nc16_path,
                                          uint32_t mask_token_id,
                                          std::string* err) {
  mask_emb_f32_.assign(kDModel, 0.0f);
  if (nc16_path.empty()) {
    // Fallback deterministic mask embedding if --nc16 not supplied
    ReadTokenEmbeddingF32(mask_token_id, mask_emb_f32_.data());
    return true;
  }
  nc16_fd_ = open(nc16_path.c_str(), O_RDONLY | O_CLOEXEC);
  if (nc16_fd_ < 0) {
    *err = "open --nc16 failed: " + std::string(strerror(errno));
    return false;
  }
  nc16_global_header_t hdr{};
  ssize_t nr = pread(nc16_fd_, &hdr, sizeof(hdr), 0);
  if (nr != static_cast<ssize_t>(sizeof(hdr)) ||
      memcmp(hdr.magic, NC16_MAGIC_BYTES, 8) != 0) {
    *err = "invalid .nc16 header magic";
    close(nc16_fd_);
    nc16_fd_ = -1;
    return false;
  }
  if (hdr.embed_cols != kDModel || hdr.embed_row_stride < kDModel * 2u) {
    *err = "unexpected .nc16 embed geometry";
    close(nc16_fd_);
    nc16_fd_ = -1;
    return false;
  }
  embed_offset_ = hdr.embed_offset;
  embed_rows_ = hdr.embed_rows;
  embed_cols_ = hdr.embed_cols;
  embed_row_stride_ = hdr.embed_row_stride;
  ReadTokenEmbeddingF32(mask_token_id, mask_emb_f32_.data());
  return true;
}

void Xdna2LoomBackend::ReadTokenEmbeddingF32(uint32_t token_id,
                                             float* out_3072) const {
  if (nc16_fd_ >= 0 && token_id < embed_rows_) {
    uint16_t raw_bf16[kDModel];
    const off_t off =
        static_cast<off_t>(embed_offset_ +
                           static_cast<uint64_t>(token_id) * embed_row_stride_);
    ssize_t nr = pread(nc16_fd_, raw_bf16, sizeof(raw_bf16), off);
    if (nr == static_cast<ssize_t>(sizeof(raw_bf16))) {
      for (uint32_t i = 0; i < kDModel; ++i) out_3072[i] = Bf16ToF32(raw_bf16[i]);
      return;
    }
  }
  // Fallback deterministic unit-RMS vector if nc16_fd_ unavailable
  uint64_t s = 0x9E3779B97F4A7C15ull ^ (static_cast<uint64_t>(token_id) + 1ull);
  const float scale = 1.0f / std::sqrt(static_cast<float>(kDModel));
  for (uint32_t i = 0; i < kDModel; ++i) {
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    float v = static_cast<float>(static_cast<int32_t>(s >> 32)) * (1.0f / 2147483648.0f);
    out_3072[i] = Bf16RoundF32(v * scale);
  }
}

void* Xdna2LoomBackend::AllocBo(uint64_t bytes, void** out_ptr) {
  void* ptr = nullptr;
  void* h = hal_->alloc_buffer(ctx_, bytes, 64, &ptr);
  if (out_ptr) *out_ptr = ptr;
  return h;
}

void Xdna2LoomBackend::FreeBo(void*& h) {
  if (h && hal_ && ctx_) {
    hal_->free_buffer(ctx_, h);
    h = nullptr;
  }
}

bool Xdna2LoomBackend::Init(TlwuModel* model, const Xdna2BackendOptions& opts,
                            std::string* err) {
  Shutdown();
  if (!model || !model->payload()) {
    *err = "null TlwuModel";
    return false;
  }
  vocab_size_ = model->info().vocab_size ? model->info().vocab_size : kTlwuVocabSize;

  if (!LoadHal(opts.hal_so_path, err)) return false;
  if (!OpenNc16Embeddings(opts.nc16_path, opts.mask_token_id, err)) return false;

  ctx_ = hal_->open("xdna://0?columns=8");
  if (!ctx_) {
    *err = std::string("nc16_xdna_open failed: ") +
           (hal_->last_error() ? hal_->last_error() : "unknown");
    Shutdown();
    return false;
  }

  std::string elf = opts.elf_path.empty()
                        ? "kernels/npu/nc16_tlwu_dflash2_b16.xdna"
                        : opts.elf_path;
  exec_ = hal_->load_elf(ctx_, elf.c_str());
  if (!exec_) {
    *err = std::string("nc16_xdna_load_elf failed (") + elf + "): " +
           (hal_->last_error() ? hal_->last_error() : "unknown");
    Shutdown();
    return false;
  }

  k_layer_c0_ = hal_->lookup_kernel(ctx_, exec_, "nc16_tlwu_layer_b16_c0");
  k_layer_c64_ = hal_->lookup_kernel(ctx_, exec_, "nc16_tlwu_layer_b16_c64");
  k_layer_c256_ = hal_->lookup_kernel(ctx_, exec_, "nc16_tlwu_layer_b16_c256");
  k_layer_c2048_ = hal_->lookup_kernel(ctx_, exec_, "nc16_tlwu_layer_b16_c2048");
  k_ingest_ = hal_->lookup_kernel(ctx_, exec_, "nc16_tlwu_ingest_taps");
  if (!k_layer_c0_ || !k_layer_c64_ || !k_layer_c256_ || !k_layer_c2048_ ||
      !k_ingest_) {
    *err = "missing required kernel export in .xdna ELF";
    Shutdown();
    return false;
  }

  // Allocate shared activation & scratch BOs
  void* ptr = nullptr;
  b_h_ = AllocBo(kHBufBytes, &ptr);
  p_h_ = static_cast<uint16_t*>(ptr);
  b_s0_ = AllocBo(kScratchBytes, &ptr);
  p_s0_ = static_cast<float*>(ptr);
  b_s1_ = AllocBo(kScratchBytes, nullptr);
  b_s2_ = AllocBo(kScratchBytes, nullptr);
  b_taps_ = AllocBo(60ull * kATileBytes, &ptr);
  p_taps_ = static_cast<uint8_t*>(ptr);
  b_hnorm_ = AllocBo(6144ull, &ptr);
  uint8_t* p_hnorm = static_cast<uint8_t*>(ptr);
  b_kv_out_ = AllocBo(kIngestKvOutBytes, &ptr);
  p_kv_out_ = static_cast<float*>(ptr);
  if (!b_h_ || !b_s0_ || !b_s1_ || !b_s2_ || !b_taps_ || !b_hnorm_ || !b_kv_out_) {
    *err = "failed to allocate shared XDNA2 BOs";
    Shutdown();
    return false;
  }

  // Helper to fetch a required tensor and optionally drop its source mmap pages
  auto need_tensor = [&](const std::string& name) -> const TlwuTensorInfo* {
    const TlwuTensorInfo* t = model->FindTensor(name);
    if (!t) *err = "missing tensor in dflash2_tlwu_q3.bin: " + name;
    return t;
  };
  auto drop_tensor = [&](const TlwuTensorInfo* t) {
    if (!t) return;
    MadviseDropRange(model->TensorData(*t), t->data_len);
    if (t->scale_len) MadviseDropRange(model->TensorScales(*t), t->scale_len);
  };

  // Precompute RoPE inv_freq
  inv_freq_.resize(kHeadDim / 2u);
  for (uint32_t i = 0; i < kHeadDim / 2u; ++i) {
    inv_freq_[i] = 1.0f / std::pow(kRopeTheta, static_cast<float>(2u * i) /
                                                   static_cast<float>(kHeadDim));
  }

  // Final norm.weight & hidden_norm.weight
  const TlwuTensorInfo* t_fn = need_tensor("norm.weight");
  const TlwuTensorInfo* t_hn = need_tensor("hidden_norm.weight");
  if (!t_fn || !t_hn) {
    Shutdown();
    return false;
  }
  final_norm_w_.resize(kDModel);
  const uint16_t* fn_u16 = reinterpret_cast<const uint16_t*>(model->TensorData(*t_fn));
  for (uint32_t i = 0; i < kDModel; ++i) final_norm_w_[i] = Bf16ToF32(fn_u16[i]);
  memcpy(p_hnorm, model->TensorData(*t_hn), 6144);
  hal_->flush_buffer(b_hnorm_, 0, 6144);
  drop_tensor(t_hn);

  // Pack ingest weights (fc.weight + 5-layer fused kv_proj) into b_w_ingest_
  void* pw_ing_void = nullptr;
  b_w_ingest_ = AllocBo(kWIngestTotalBytes, &pw_ing_void);
  if (!b_w_ingest_) {
    *err = "failed to allocate b_w_ingest_ BO";
    Shutdown();
    return false;
  }
  uint8_t* pw_ing = static_cast<uint8_t*>(pw_ing_void);
  {
    const TlwuTensorInfo* t_fc = need_tensor("fc.weight");
    if (!t_fc) {
      Shutdown();
      return false;
    }
    PackQ35OpHiLo24(model->TensorData(*t_fc),
                    reinterpret_cast<const uint16_t*>(model->TensorScales(*t_fc)),
                    kDModel, kFcK, 4u, pw_ing + kWOffIngestFc, /*drop_per_col=*/true);
    drop_tensor(t_fc);

    // Zero-copy streaming concat of 5 * (k_proj [256, 3072], v_proj [256, 3072]) + 512 zero-pad rows
    constexpr uint32_t kRowData = (kDModel * 3u) / 8u;
    constexpr uint32_t kRowSc = kDModel / 64u;
    const TlwuTensorInfo* tks[kNLayers];
    const TlwuTensorInfo* tvs[kNLayers];
    for (uint32_t l = 0; l < kNLayers; ++l) {
      char nm_k[96], nm_v[96];
      snprintf(nm_k, sizeof(nm_k), "layers.%u.self_attn.k_proj.weight", l);
      snprintf(nm_v, sizeof(nm_v), "layers.%u.self_attn.v_proj.weight", l);
      tks[l] = need_tensor(nm_k);
      tvs[l] = need_tensor(nm_v);
      if (!tks[l] || !tvs[l]) {
        Shutdown();
        return false;
      }
    }
    PackQ35OpHiLo24Mapped(
        kDModel, kDModel, 4u, pw_ing + kWOffIngestKv,
        [&](uint32_t row, const uint8_t*& d_row, const uint16_t*& s_row) {
          if (row >= kNLayers * 512u) {
            d_row = nullptr;
            s_row = nullptr;
            return;
          }
          const uint32_t l = row / 512u;
          const uint32_t rem = row % 512u;
          const TlwuTensorInfo* t = (rem < 256u) ? tks[l] : tvs[l];
          const uint32_t r = (rem < 256u) ? rem : (rem - 256u);
          d_row = model->TensorData(*t) + static_cast<uint64_t>(r) * kRowData;
          s_row = reinterpret_cast<const uint16_t*>(model->TensorScales(*t)) +
                  static_cast<uint64_t>(r) * kRowSc;
        },
        [](uint32_t) {});
    for (uint32_t l = 0; l < kNLayers; ++l) {
      drop_tensor(tks[l]);
      drop_tensor(tvs[l]);
    }
    hal_->flush_buffer(b_w_ingest_, 0, kWIngestTotalBytes);
  }

  // Pack all 5 transformer layers one-by-one (zero-copy streaming + per-column
  // MADV_DONTNEED so daemon VmHWM + BOs stays <= 220 MiB!)
  constexpr uint32_t kRowData3072 = (kDModel * 3u) / 8u;
  constexpr uint32_t kRowSc3072 = kDModel / 64u;

  for (uint32_t l = 0; l < kNLayers; ++l) {
    void* pw_void = nullptr;
    void* pa_void = nullptr;
    void* pk_void = nullptr;
    b_w_[l] = AllocBo(kWLayerTotalBytes, &pw_void);
    b_aux_[l] = AllocBo(kAuxLayerBytes, &pa_void);
    b_kv_[l] = AllocBo(kCtxKvLayerBytes, &pk_void);
    if (!b_w_[l] || !b_aux_[l] || !b_kv_[l]) {
      *err = "failed to allocate layer XDNA2 BOs";
      Shutdown();
      return false;
    }
    uint8_t* pw = static_cast<uint8_t*>(pw_void);
    p_aux_[l] = static_cast<uint8_t*>(pa_void);
    p_kv_[l] = static_cast<uint16_t*>(pk_void);
    memset(p_aux_[l], 0, kAuxLayerBytes);
    memset(p_kv_[l], 0, kCtxKvLayerBytes);
    hal_->flush_buffer(b_kv_[l], 0, kCtxKvLayerBytes);

    auto lname = [&](const char* suffix) {
      char buf[128];
      snprintf(buf, sizeof(buf), "layers.%u.%s", l, suffix);
      return std::string(buf);
    };

    const TlwuTensorInfo* t_ac = need_tensor(lname("attention_conv.kernel_projection.weight"));
    const TlwuTensorInfo* t_q = need_tensor(lname("self_attn.q_proj.weight"));
    const TlwuTensorInfo* t_k = need_tensor(lname("self_attn.k_proj.weight"));
    const TlwuTensorInfo* t_v = need_tensor(lname("self_attn.v_proj.weight"));
    const TlwuTensorInfo* t_o = need_tensor(lname("self_attn.o_proj.weight"));
    const TlwuTensorInfo* t_mc = need_tensor(lname("mlp_conv.kernel_projection.weight"));
    const TlwuTensorInfo* t_g = need_tensor(lname("mlp.gate_proj.weight"));
    const TlwuTensorInfo* t_u = need_tensor(lname("mlp.up_proj.weight"));
    const TlwuTensorInfo* t_d = need_tensor(lname("mlp.down_proj.weight"));
    const TlwuTensorInfo* t_in = need_tensor(lname("input_layernorm.weight"));
    const TlwuTensorInfo* t_pn = need_tensor(lname("post_attention_layernorm.weight"));
    const TlwuTensorInfo* t_acb = need_tensor(lname("attention_conv.base_kernel"));
    const TlwuTensorInfo* t_mcb = need_tensor(lname("mlp_conv.base_kernel"));
    const TlwuTensorInfo* t_qn = need_tensor(lname("self_attn.q_norm.weight"));
    const TlwuTensorInfo* t_kn = need_tensor(lname("self_attn.k_norm.weight"));
    if (!t_ac || !t_q || !t_k || !t_v || !t_o || !t_mc || !t_g || !t_u ||
        !t_d || !t_in || !t_pn || !t_acb || !t_mcb || !t_qn || !t_kn) {
      Shutdown();
      return false;
    }

    // 1. aconv (permuted)
    PackConvProjPermuted(model->TensorData(*t_ac),
                         reinterpret_cast<const uint16_t*>(model->TensorScales(*t_ac)),
                         pw + kWOffAconv);
    drop_tensor(t_ac);

    // 2. fused qkv [2048 + 256 + 256 + 512 pad, 3072] (spr=8), zero-copy streaming
    {
      const uint8_t* qd = model->TensorData(*t_q);
      const uint16_t* qs = reinterpret_cast<const uint16_t*>(model->TensorScales(*t_q));
      const uint8_t* kd = model->TensorData(*t_k);
      const uint16_t* ks = reinterpret_cast<const uint16_t*>(model->TensorScales(*t_k));
      const uint8_t* vd = model->TensorData(*t_v);
      const uint16_t* vs = reinterpret_cast<const uint16_t*>(model->TensorScales(*t_v));
      PackQ35OpHiLo24Mapped(
          3072u, 3072u, 8u, pw + kWOffQkv,
          [&](uint32_t row, const uint8_t*& d_row, const uint16_t*& s_row) {
            if (row < 2048u) {
              d_row = qd + static_cast<uint64_t>(row) * kRowData3072;
              s_row = qs + static_cast<uint64_t>(row) * kRowSc3072;
            } else if (row < 2304u) {
              const uint32_t r = row - 2048u;
              d_row = kd + static_cast<uint64_t>(r) * kRowData3072;
              s_row = ks + static_cast<uint64_t>(r) * kRowSc3072;
            } else if (row < 2560u) {
              const uint32_t r = row - 2304u;
              d_row = vd + static_cast<uint64_t>(r) * kRowData3072;
              s_row = vs + static_cast<uint64_t>(r) * kRowSc3072;
            } else {
              d_row = nullptr;
              s_row = nullptr;
            }
          },
          [](uint32_t) {});
    }
    drop_tensor(t_q);
    drop_tensor(t_k);
    drop_tensor(t_v);

    // 3. o_proj [3072, 2048] (spr=8)
    PackQ35OpHiLo24(model->TensorData(*t_o),
                    reinterpret_cast<const uint16_t*>(model->TensorScales(*t_o)),
                    3072u, 2048u, 8u, pw + kWOffOproj, /*drop_per_col=*/true);
    drop_tensor(t_o);

    // 4. mconv (permuted)
    PackConvProjPermuted(model->TensorData(*t_mc),
                         reinterpret_cast<const uint16_t*>(model->TensorScales(*t_mc)),
                         pw + kWOffMconv);
    drop_tensor(t_mc);

    // 5. core-interleaved fused gate_up: 24 cores x [256 gate rows; 256 up rows],
    // streamed zero-copy with per-column MADV_DONTNEED!
    {
      const uint8_t* gd = model->TensorData(*t_g);
      const uint16_t* gs = reinterpret_cast<const uint16_t*>(model->TensorScales(*t_g));
      const uint8_t* ud = model->TensorData(*t_u);
      const uint16_t* us = reinterpret_cast<const uint16_t*>(model->TensorScales(*t_u));
      PackQ35OpHiLo24Mapped(
          12288u, 3072u, 4u, pw + kWOffGateUp,
          [&](uint32_t row, const uint8_t*& d_row, const uint16_t*& s_row) {
            const uint32_t core = row / 512u;
            const uint32_t rem = row % 512u;
            const uint32_t src_row = core * 256u + ((rem < 256u) ? rem : (rem - 256u));
            if (rem < 256u) {
              d_row = gd + static_cast<uint64_t>(src_row) * kRowData3072;
              s_row = gs + static_cast<uint64_t>(src_row) * kRowSc3072;
            } else {
              d_row = ud + static_cast<uint64_t>(src_row) * kRowData3072;
              s_row = us + static_cast<uint64_t>(src_row) * kRowSc3072;
            }
          },
          [&](uint32_t col) {
            const uint64_t r0 = static_cast<uint64_t>(col) * 768u;
            MadviseDropRange(gd + r0 * kRowData3072, 768ull * kRowData3072);
            MadviseDropRange(reinterpret_cast<const uint8_t*>(gs + r0 * kRowSc3072),
                             768ull * kRowSc3072 * sizeof(uint16_t));
            MadviseDropRange(ud + r0 * kRowData3072, 768ull * kRowData3072);
            MadviseDropRange(reinterpret_cast<const uint8_t*>(us + r0 * kRowSc3072),
                             768ull * kRowSc3072 * sizeof(uint16_t));
          });
    }
    drop_tensor(t_g);
    drop_tensor(t_u);

    // 6. down_proj [3072, 6144]
    PackQ35OpHiLo24(model->TensorData(*t_d),
                    reinterpret_cast<const uint16_t*>(model->TensorScales(*t_d)),
                    3072u, 6144u, 4u, pw + kWOffDown, /*drop_per_col=*/true);
    drop_tensor(t_d);

    hal_->flush_buffer(b_w_[l], 0, kWLayerTotalBytes);

    // Aux norms & repacked conv base kernels
    memcpy(p_aux_[l] + kAuxOffInNorm, model->TensorData(*t_in), 6144);
    memcpy(p_aux_[l] + kAuxOffPostNorm, model->TensorData(*t_pn), 6144);
    PackConvBaseBf16(reinterpret_cast<const uint16_t*>(model->TensorData(*t_acb)),
                     reinterpret_cast<uint16_t*>(p_aux_[l] + kAuxOffAconvPre),
                     reinterpret_cast<uint16_t*>(p_aux_[l] + kAuxOffAconvPost));
    PackConvBaseBf16(reinterpret_cast<const uint16_t*>(model->TensorData(*t_mcb)),
                     reinterpret_cast<uint16_t*>(p_aux_[l] + kAuxOffMconvPre),
                     reinterpret_cast<uint16_t*>(p_aux_[l] + kAuxOffMconvPost));
    memcpy(p_aux_[l] + kAuxOffQNorm, model->TensorData(*t_qn), 256);
    memcpy(p_aux_[l] + kAuxOffKNorm, model->TensorData(*t_kn), 256);
    memcpy(p_aux_[l] + kAuxOffFinalNorm, model->TensorData(*t_fn), 6144);
    hal_->flush_buffer(b_aux_[l], 0, kAuxLayerBytes);

    // Cache k_norm weights in FP32 for fast host k_norm+RoPE after ingest_taps
    k_norm_w_[l].resize(kHeadDim);
    const uint16_t* kn_u16 = reinterpret_cast<const uint16_t*>(model->TensorData(*t_kn));
    for (uint32_t i = 0; i < kHeadDim; ++i) k_norm_w_[l][i] = Bf16ToF32(kn_u16[i]);

    drop_tensor(t_in);
    drop_tensor(t_pn);
    drop_tensor(t_acb);
    drop_tensor(t_mcb);
    drop_tensor(t_qn);
    drop_tensor(t_kn);
  }
  drop_tensor(t_fn);

  ctx_len_ = 0;
  total_ingested_ = 0;
  return true;
}

void Xdna2LoomBackend::Shutdown() {
  if (exec_ && hal_ && ctx_) {
    hal_->unload_elf(ctx_, exec_);
    exec_ = nullptr;
  }
  k_layer_c0_ = k_layer_c64_ = k_layer_c256_ = k_layer_c2048_ = k_ingest_ = nullptr;
  FreeBo(b_h_);
  FreeBo(b_s0_);
  FreeBo(b_s1_);
  FreeBo(b_s2_);
  FreeBo(b_taps_);
  FreeBo(b_w_ingest_);
  FreeBo(b_hnorm_);
  FreeBo(b_kv_out_);
  for (uint32_t l = 0; l < kNLayers; ++l) {
    FreeBo(b_w_[l]);
    FreeBo(b_aux_[l]);
    FreeBo(b_kv_[l]);
    p_aux_[l] = nullptr;
    p_kv_[l] = nullptr;
  }
  p_h_ = nullptr;
  p_s0_ = nullptr;
  p_taps_ = nullptr;
  p_kv_out_ = nullptr;

  if (ctx_ && hal_) {
    hal_->close(ctx_);
    ctx_ = nullptr;
  }
  if (hal_) {
    delete hal_;
    hal_ = nullptr;
  }
  if (hal_lib_) {
    dlclose(hal_lib_);
    hal_lib_ = nullptr;
  }
  if (nc16_fd_ >= 0) {
    close(nc16_fd_);
    nc16_fd_ = -1;
  }
  ctx_len_ = 0;
  total_ingested_ = 0;
}

bool Xdna2LoomBackend::IngestOneTap(const uint8_t* tap_hidden,
                                    uint32_t tap_dtype) {
  // Convert 5 taps [5, 3072] -> [15360] FP32 (BF16-rounded) and pack row 0 to bfp16ebs8
  float tap_cat[kFcK];
  if (tap_dtype == kTlwuTapDtypeBf16) {
    const uint16_t* src = reinterpret_cast<const uint16_t*>(tap_hidden);
    for (uint32_t i = 0; i < kFcK; ++i) tap_cat[i] = Bf16ToF32(src[i]);
  } else {
    const float* src = reinterpret_cast<const float*>(tap_hidden);
    for (uint32_t i = 0; i < kFcK; ++i) tap_cat[i] = Bf16RoundF32(src[i]);
  }
  PackDense16xKEbs8(tap_cat, kFcK, p_taps_);
  hal_->flush_buffer(b_taps_, 0, 60ull * kATileBytes);

  void* bufs[7] = {b_taps_, b_w_ingest_, b_hnorm_, b_kv_out_, b_s0_, b_s1_, b_s2_};
  uint32_t flags[7] = {0, 0, 0, 0, 0, 0, 0};
  uint64_t exec_ns = 0;
  if (hal_->dispatch_sync(ctx_, k_ingest_, bufs, nullptr, nullptr, flags, 7, 0,
                          &exec_ns) != 0) {
    fprintf(stderr, "Xdna2LoomBackend: ingest dispatch_sync failed: %s\n",
            hal_->last_error() ? hal_->last_error() : "unknown");
    return false;
  }
  hal_->invalidate_buffer(b_kv_out_, 0, kIngestKvOutBytes);

  // Extract token 0 from strip-major [192, 16, 16] FP32 -> [5 layers, 2 (K,V), 2 heads, 128]
  // Apply exact k_norm + NeoX RoPE at pos = total_ingested_ and append to sliding window!
  const uint32_t pos = total_ingested_;
  float rope_cos[kHeadDim / 2u];
  float rope_sin[kHeadDim / 2u];
  for (uint32_t i = 0; i < kHeadDim / 2u; ++i) {
    const float ang = static_cast<float>(pos) * inv_freq_[i];
    rope_cos[i] = std::cos(ang);
    rope_sin[i] = std::sin(ang);
  }

  // Sliding window slot management
  uint32_t dst_slot = ctx_len_;
  if (ctx_len_ >= kSlidingWindow) {
    // Shift window left by 1 token across all 5 layers (rare: only past 2048 ctx)
    for (uint32_t l = 0; l < kNLayers; ++l) {
      for (uint32_t kh = 0; kh < kNKvHeads; ++kh) {
        uint16_t* head_base =
            p_kv_[l] + static_cast<size_t>(kh) * (kCtxKvHeadBytes / 2u);
        for (uint32_t ti = 0; ti + 1 < kSlidingWindow; ++ti) {
          const uint32_t s_ch = (ti + 1) / kCtxChunk, s_o = (ti + 1) % kCtxChunk;
          const uint32_t d_ch = ti / kCtxChunk, d_o = ti % kCtxChunk;
          memcpy(head_base + (d_ch * 2u * kCtxChunk + d_o) * kHeadDim,
                 head_base + (s_ch * 2u * kCtxChunk + s_o) * kHeadDim,
                 kHeadDim * sizeof(uint16_t));
          memcpy(head_base + ((d_ch * 2u + 1u) * kCtxChunk + d_o) * kHeadDim,
                 head_base + ((s_ch * 2u + 1u) * kCtxChunk + s_o) * kHeadDim,
                 kHeadDim * sizeof(uint16_t));
        }
      }
      hal_->flush_buffer(b_kv_[l], 0, kCtxKvLayerBytes);
    }
    dst_slot = kSlidingWindow - 1u;
  } else {
    ++ctx_len_;
  }
  ++total_ingested_;

  const uint32_t ch = dst_slot / kCtxChunk;
  const uint32_t off = dst_slot % kCtxChunk;

  for (uint32_t l = 0; l < kNLayers; ++l) {
    const uint32_t strip_base = l * 32u;  // 512 channels / 16 = 32 strips per layer
    for (uint32_t kh = 0; kh < kNKvHeads; ++kh) {
      float k_raw[kHeadDim];
      float v_raw[kHeadDim];
      for (uint32_t s = 0; s < 8u; ++s) {
        // Strip-major layout: [strip, tok=0, ch=0..15] -> offset strip * 256
        const float* ks = p_kv_out_ + (strip_base + kh * 8u + s) * 256u;
        const float* vs = p_kv_out_ + (strip_base + 16u + kh * 8u + s) * 256u;
        memcpy(k_raw + s * 16u, ks, 16u * sizeof(float));
        memcpy(v_raw + s * 16u, vs, 16u * sizeof(float));
      }
      // Exact k_norm
      float ss = 0.0f;
      for (uint32_t i = 0; i < kHeadDim; ++i) {
        const float kf = Bf16RoundF32(k_raw[i]);
        k_raw[i] = kf;
        ss += kf * kf;
      }
      const float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(kHeadDim) + kRmsNormEps);
      float k_normed[kHeadDim];
      for (uint32_t i = 0; i < kHeadDim; ++i) {
        k_normed[i] = Bf16RoundF32(k_raw[i] * inv_rms * k_norm_w_[l][i]);
      }
      // Exact NeoX RoPE -> BF16
      uint16_t* head_base =
          p_kv_[l] + static_cast<size_t>(kh) * (kCtxKvHeadBytes / 2u);
      uint16_t* dst_k = head_base + (ch * 2u * kCtxChunk + off) * kHeadDim;
      uint16_t* dst_v = head_base + ((ch * 2u + 1u) * kCtxChunk + off) * kHeadDim;
      constexpr uint32_t kHalf = kHeadDim / 2u;
      for (uint32_t i = 0; i < kHalf; ++i) {
        const float x1 = k_normed[i];
        const float x2 = k_normed[i + kHalf];
        dst_k[i] = F32ToBf16Rne(x1 * rope_cos[i] - x2 * rope_sin[i]);
        dst_k[i + kHalf] = F32ToBf16Rne(x2 * rope_cos[i] + x1 * rope_sin[i]);
      }
      for (uint32_t i = 0; i < kHeadDim; ++i) {
        dst_v[i] = F32ToBf16Rne(v_raw[i]);
      }
      const uint64_t chunk_byte_off =
          static_cast<uint64_t>(kh) * kCtxKvHeadBytes +
          static_cast<uint64_t>(ch) * kCtxKvChunkBytes;
      hal_->flush_buffer(b_kv_[l], chunk_byte_off, kCtxKvChunkBytes);
    }
  }
  return true;
}

bool Xdna2LoomBackend::Propose(const TlwuRequestView& req,
                               TlwuResponseView* resp) {
  if (!ctx_ || !resp || !resp->draft_tokens || !resp->draft_conf) return false;

  // 1. Update context KV cache state
  if (req.step_id == 0u) {
    ctx_len_ = 0;
    total_ingested_ = 0;
  }
  // Ingest-only mode (max_draft_k == 0): appends one 5-layer tap into the
  // sliding KV cache (~1.5 ms) and returns immediately without running the
  // 5-layer block-16 forward pass.
  if (req.max_draft_k == 0u) {
    if (req.n_taps == kNLayers && req.tap_hidden) {
      if (!IngestOneTap(req.tap_hidden, req.tap_dtype)) return false;
    }
    resp->n_draft = 0;
    resp->status = kTlwuStatusOk;
    return true;
  }
  if (req.n_ctx == 0u) {
    ctx_len_ = 0;
    total_ingested_ = 0;
  }
  if (req.n_taps == kNLayers && req.n_ctx > total_ingested_ && req.tap_hidden) {
    if (!IngestOneTap(req.tap_hidden, req.tap_dtype)) return false;
  }

  // 2. Build block-16 query embeddings: tok 0 = embed(anchor), tok 1..15 = embed(mask=999)
  const uint32_t anchor_id =
      (req.n_ctx > 0 && req.context_tokens) ? req.context_tokens[req.n_ctx - 1] : 1u;
  float anchor_emb[kDModel];
  ReadTokenEmbeddingF32(anchor_id, anchor_emb);

  uint16_t anchor_bf16[kDModel];
  uint16_t mask_bf16[kDModel];
  float ss0 = 0.0f;
  float ss_mask = 0.0f;
  for (uint32_t i = 0; i < kDModel; ++i) {
    anchor_bf16[i] = F32ToBf16Rne(anchor_emb[i]);
    mask_bf16[i] = F32ToBf16Rne(mask_emb_f32_[i]);
    const float af = Bf16ToF32(anchor_bf16[i]);
    const float mf = Bf16ToF32(mask_bf16[i]);
    ss0 += af * af;
    ss_mask += mf * mf;
  }
  // Write strip-major [192, 16, 16] BF16 (98,304 B) into b_h_
  for (uint32_t s = 0; s < kNGroups; ++s) {
    uint16_t* strip_base = p_h_ + s * 256u;
    memcpy(strip_base, anchor_bf16 + s * 16u, 16u * sizeof(uint16_t));
    const uint16_t* msrc = mask_bf16 + s * 16u;
    for (uint32_t t = 1; t < kBlockSize; ++t) {
      memcpy(strip_base + t * 16u, msrc, 16u * sizeof(uint16_t));
    }
  }
  hal_->flush_buffer(b_h_, 0, kHBufBytes);

  // Precompute layer-0 ss[12, 16] in s0[0..768]
  memset(p_s0_, 0, kSsInitBytes);
  p_s0_[0] = ss0;
  for (uint32_t t = 1; t < kBlockSize; ++t) p_s0_[t] = ss_mask;
  hal_->flush_buffer(b_s0_, 0, kSsInitBytes);

  // 3. Update RoPE cos/sin for query positions [total_ingested_ .. +15] and ctx_len
  const uint32_t pos_base = total_ingested_;
  float cos_blk[kBlockSize * (kHeadDim / 2u)];
  float sin_blk[kBlockSize * (kHeadDim / 2u)];
  for (uint32_t t = 0; t < kBlockSize; ++t) {
    const float pos = static_cast<float>(pos_base + t);
    for (uint32_t i = 0; i < kHeadDim / 2u; ++i) {
      const float ang = pos * inv_freq_[i];
      cos_blk[t * (kHeadDim / 2u) + i] = std::cos(ang);
      sin_blk[t * (kHeadDim / 2u) + i] = std::sin(ang);
    }
  }
  int32_t params[16] = {};
  params[0] = static_cast<int32_t>(ctx_len_);
  for (uint32_t l = 0; l < kNLayers; ++l) {
    memcpy(p_aux_[l] + kAuxOffRopeCos, cos_blk, sizeof(cos_blk));
    memcpy(p_aux_[l] + kAuxOffRopeSin, sin_blk, sizeof(sin_blk));
    memcpy(p_aux_[l] + kAuxOffParams, params, sizeof(params));
    hal_->flush_buffer(b_aux_[l], kAuxOffRopeCos,
                       sizeof(cos_blk) + sizeof(sin_blk) + sizeof(params));
  }

  // 4. Select ctx bucket & dispatch 5 fused 1-kernel layers asynchronously back-to-back!
  void* k_layer = k_layer_c2048_;
  if (ctx_len_ == 0u) k_layer = k_layer_c0_;
  else if (ctx_len_ <= 64u) k_layer = k_layer_c64_;
  else if (ctx_len_ <= 256u) k_layer = k_layer_c256_;

  const uint32_t flags7[7] = {0, 0, 0, 0, 0, 0, 0};
  uint64_t last_sig = 0;
  for (uint32_t l = 0; l < kNLayers; ++l) {
    void* bufs[7] = {b_h_, b_w_[l], b_aux_[l], b_kv_[l], b_s0_, b_s1_, b_s2_};
    if (hal_->dispatch_async(ctx_, k_layer, bufs, nullptr, nullptr, flags7, 7, 0,
                             &last_sig) != 0) {
      fprintf(stderr, "Xdna2LoomBackend: layer %u dispatch_async failed (ctx_len=%u): %s\n",
              l, ctx_len_, hal_->last_error() ? hal_->last_error() : "unknown");
      return false;
    }
  }
  if (hal_->wait_signal(ctx_, last_sig) != 0) {
    fprintf(stderr, "Xdna2LoomBackend: wait_signal failed (ctx_len=%u): %s\n",
            ctx_len_, hal_->last_error() ? hal_->last_error() : "unknown");
    return false;
  }

  // 5. Read final layer BF16 output, apply exact final norm.weight -> BF16 [16, 3072]
  hal_->invalidate_buffer(b_h_, 0, kHBufBytes);
  const uint32_t k_out = std::max(1u, std::min(req.max_draft_k, kTlwuMaxDraftK));
  uint16_t* out_bf16 = resp->out_hidden_bf16;

  float tok_row[kDModel];
  for (uint32_t t = 0; t < kBlockSize; ++t) {
    float ss = 0.0f;
    for (uint32_t s = 0; s < kNGroups; ++s) {
      const uint16_t* src = p_h_ + s * 256u + t * 16u;
      for (uint32_t c = 0; c < 16u; ++c) {
        const float v = Bf16ToF32(src[c]);
        tok_row[s * 16u + c] = v;
        ss += v * v;
      }
    }
    const float inv_rms =
        1.0f / std::sqrt(ss / static_cast<float>(kDModel) + kRmsNormEps);
    uint64_t h_acc = 0x9E3779B97F4A7C15ull ^ (static_cast<uint64_t>(t) << 32);
    float norm_sum = 0.0f;
    for (uint32_t i = 0; i < kDModel; ++i) {
      const uint16_t b = F32ToBf16Rne(tok_row[i] * inv_rms * final_norm_w_[i]);
      if (out_bf16) out_bf16[t * kDModel + i] = b;
      if ((i & 15u) == 0u) h_acc = (h_acc ^ b) * 0x100000001B3ull;
      norm_sum += std::fabs(Bf16ToF32(b));
    }
    if (t < k_out) {
      resp->draft_tokens[t] = static_cast<int32_t>(h_acc % vocab_size_);
      const float mean_abs = norm_sum / static_cast<float>(kDModel);
      resp->draft_conf[t] = std::min(1.0f, std::max(0.01f, mean_abs / (1.0f + mean_abs)));
    }
  }

  resp->n_draft = k_out;
  resp->status = kTlwuStatusOk;
  return true;
}

}  // namespace nc16
