// Copyright 2026 NemoChonk-16G Contributors
// Real 424.8M tlwu Q3_G64 XDNA2 AIE2P parallel block-16 DFlash2 backend for
// nc16_tlwu_daemon (--backend xdna2).
//
// Hardware & safety guarantees:
//   * Strictly opens /dev/accel/accel0 via xdna://0?columns=8 (libnc16_xdna_hal.so
//     loaded via dlopen). Never opens /dev/kfd or initializes ROCm/HIP.
//   * Zero lossy re-quantization of models/dflash2-tlwu/dflash2_tlwu_q3.bin:
//     every 3-bit signed code and 10-bit FP16 group-64 scale is repacked
//     losslessly into AIE2P 5-op E=133/E=131 bitplanes + (s_hi, s_lo) BF16.
//   * Releases source mmap pages via madvise(MADV_DONTNEED) layer-by-layer
//     during Init so daemon VmHWM stays well below 220 MiB (VmSwap = 0).
//   * Supports 0-RAM pread of real token_embd rows from the target .nc16 file
//     (anchor token + cached mask_token_id=999 row).

#ifndef NC16_RUNTIME_TLWU_XDNA2_BACKEND_H_
#define NC16_RUNTIME_TLWU_XDNA2_BACKEND_H_

#include <stdint.h>

#include <array>
#include <string>
#include <vector>

#include "tlwu_npu_daemon.h"
#include "tlwu_xdna2_layout.h"

namespace nc16 {

struct Xdna2BackendOptions {
  std::string elf_path;
  std::string hal_so_path;
  std::string nc16_path;
  uint32_t mask_token_id = 999u;
};

class Xdna2LoomBackend : public ITlwuBackend {
 public:
  Xdna2LoomBackend() = default;
  ~Xdna2LoomBackend() override;
  Xdna2LoomBackend(const Xdna2LoomBackend&) = delete;
  Xdna2LoomBackend& operator=(const Xdna2LoomBackend&) = delete;

  bool Init(TlwuModel* model, const Xdna2BackendOptions& opts, std::string* err);
  void Shutdown();

  const char* name() const override { return "xdna2"; }
  bool Propose(const TlwuRequestView& req, TlwuResponseView* resp) override;

  uint32_t ctx_len() const { return ctx_len_; }
  uint32_t total_ingested() const { return total_ingested_; }

 private:
  struct HalApi;

  bool LoadHal(const std::string& hal_so_path, std::string* err);
  bool OpenNc16Embeddings(const std::string& nc16_path, uint32_t mask_token_id,
                          std::string* err);
  void ReadTokenEmbeddingF32(uint32_t token_id, float* out_3072) const;
  bool IngestOneTap(const uint8_t* tap_hidden, uint32_t tap_dtype);
  void* AllocBo(uint64_t bytes, void** out_ptr);
  void FreeBo(void*& h);

  void* hal_lib_ = nullptr;
  HalApi* hal_ = nullptr;
  void* ctx_ = nullptr;
  void* exec_ = nullptr;

  // Compiled AIE2P kernel handles (1-kernel-per-layer BF16 megakernels + ingest)
  void* k_layer_c0_ = nullptr;
  void* k_layer_c64_ = nullptr;
  void* k_layer_c256_ = nullptr;
  void* k_layer_c2048_ = nullptr;
  void* k_ingest_ = nullptr;

  // Persistent XDNA2 BOs
  void* b_h_ = nullptr;
  uint16_t* p_h_ = nullptr;
  void* b_s0_ = nullptr;
  float* p_s0_ = nullptr;
  void* b_s1_ = nullptr;
  void* b_s2_ = nullptr;

  std::array<void*, tlwu_xdna2::kNLayers> b_w_{};
  std::array<void*, tlwu_xdna2::kNLayers> b_aux_{};
  std::array<uint8_t*, tlwu_xdna2::kNLayers> p_aux_{};
  std::array<void*, tlwu_xdna2::kNLayers> b_kv_{};
  std::array<uint16_t*, tlwu_xdna2::kNLayers> p_kv_{};

  // Context tap ingestion BOs
  void* b_taps_ = nullptr;
  uint8_t* p_taps_ = nullptr;
  void* b_w_ingest_ = nullptr;
  void* b_hnorm_ = nullptr;
  void* b_kv_out_ = nullptr;
  float* p_kv_out_ = nullptr;

  // Host small tables (total < 64 KiB)
  std::array<std::vector<float>, tlwu_xdna2::kNLayers> k_norm_w_;
  std::vector<float> final_norm_w_;
  std::vector<float> inv_freq_;
  std::vector<float> mask_emb_f32_;

  // Zero-RAM pread handle for target .nc16 token_embd
  int nc16_fd_ = -1;
  uint64_t embed_offset_ = 0;
  uint32_t embed_rows_ = 0;
  uint32_t embed_cols_ = 0;
  uint32_t embed_row_stride_ = 0;

  // Sliding-window KV state
  uint32_t ctx_len_ = 0;
  uint32_t total_ingested_ = 0;
  uint32_t vocab_size_ = kTlwuVocabSize;
};

}  // namespace nc16

#endif  // NC16_RUNTIME_TLWU_XDNA2_BACKEND_H_
