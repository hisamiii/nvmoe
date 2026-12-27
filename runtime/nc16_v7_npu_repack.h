// Copyright 2026 NemoChonk-16G Contributors
// Multi-threaded C++20 v7.nc16 decoder, AIE2P bfp16ebs8/16 repacker,
// bounded-ring overlapped MoE NPU runner, and exact FP32 GDP/DSA tail helpers.
//
// Strictly FD-isolated: this library NEVER opens /dev/kfd or /dev/accel/accel0.
// For nc16_v7_run_moe_layer_npu(), the caller (inside an already-isolated NPU
// child process) passes its live XDNA HAL handle + kernel handles.

#ifndef NC16_RUNTIME_V7_NPU_REPACK_H_
#define NC16_RUNTIME_V7_NPU_REPACK_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

static constexpr size_t NC16_V7_NPU_W1_EBS8_BYTES =
    8ULL * 32ULL * 96ULL * 144ULL;  // 3,538,944 B
static constexpr size_t NC16_V7_NPU_W2_EBS16_BYTES =
    8ULL * 8ULL * 6ULL * 8704ULL;  // 3,342,336 B

// Opens a v7.nc16 archive read-only (plain pread, supports 512 B aligned slabs,
// 0 device FDs opened) and creates a persistent condition-variable thread pool.
void* nc16_v7_repack_open(const char* nc16_path, int n_threads);
void nc16_v7_repack_close(void* ctx);
const char* nc16_v7_repack_last_error(void);

uint32_t nc16_v7_repack_version(void* ctx);
uint32_t nc16_v7_repack_dense_count(void* ctx);
uint32_t nc16_v7_repack_expert_count(void* ctx);

// Reads [n_tokens, 3072] BF16 embeddings from v7.nc16 -> FP32 [n_tokens, 3072].
int nc16_v7_read_embeddings_f32(void* ctx, const int32_t* token_ids,
                                uint32_t n_tokens, float* out_f32);

// Multi-threaded bit-exact dense tensor decode from v7.nc16 -> FP32 [N, K].
// Supports RAW (BF16/F32), SHK2_4W (v7 wave32 b128 & v6), and DWZ-48.
int nc16_v7_decode_dense_f32(void* ctx, const char* tensor_name, float* dst_f32,
                             size_t max_elems, uint32_t* out_n,
                             uint32_t* out_k);

// Multi-threaded bit-exact dense tensor decode -> BF16 uint16 [N, K].
int nc16_v7_decode_dense_bf16(void* ctx, const char* tensor_name,
                              uint16_t* dst_bf16, size_t max_elems,
                              uint32_t* out_n, uint32_t* out_k);

// Decodes ONE v7.nc16 routed expert (moe_idx, expert_idx) directly into AIE2P
// w1_ebs8 (3,538,944 B) and w2_ebs16 (3,342,336 B), 0.000e+00 MXFP4->BFP16 error.
int nc16_v7_decode_expert_repack(void* ctx, uint32_t moe_idx,
                                 uint32_t expert_idx, uint8_t* w1_ebs8_out,
                                 uint8_t* w2_ebs16_out);

typedef struct nc16_v7_moe_layer_stats {
  uint32_t active_experts;
  uint32_t total_batches;
  uint32_t pass2_dispatches;
  uint64_t bytes_read;
  double io_repack_sec;
  double npu_exec_sec;
  double wall_sec;
} nc16_v7_moe_layer_stats_t;

// Runs ONE complete MoE layer (all active experts in LBA file_offset order) on
// /dev/accel/accel0 using a bounded 8-slot overlapped decode/repack ring (~55 MiB)
// + exact 2-pass zero-drop AIE2P MoE kernels (kh_w1, kh_w2) + FP32 weighted
// scatter-add into routed_sum_out [n_tokens, 768].
// Caller must pass an already-open XDNA HAL handle (xdna_ctx) and kernel handles
// from libnc16_xdna_hal.so (loaded via hal_so_path).
int nc16_v7_run_moe_layer_npu(
    void* ctx, uint32_t moe_idx, const int32_t* topk_ids,
    const float* topk_weights, uint32_t n_tokens, uint32_t topk,
    const float* h_lat_f32, float* routed_sum_out, const char* hal_so_path,
    void* xdna_ctx, void* kh_w1, void* kh_w2,
    nc16_v7_moe_layer_stats_t* out_stats);

// Multi-threaded exact FP32 GDP recurrence matching XdnaNpuPrefillDriver's
// _gdp_step_tail_fp32 bit-for-bit across all 24 heads (or a head subset).
// Input/output states are updated in-place:
//   S[n_heads, 128, 64], cv[n_heads, 3, 64, 3], ck[n_heads, 3, 128, 3],
//   cq[n_heads, 128, 3].
// If ckpt_after_step > 0 and <= n_tokens, copies exact intermediate state right
// after step (ckpt_after_step - 1) into ckpt_S/cv/ck/cq (when non-NULL).
int nc16_v7_gdp_recurrence_f32(
    void* ctx, uint32_t n_tokens, const int32_t* head_ids, uint32_t n_heads,
    const float* v_raw, const float* k_raw, const float* q_raw,
    const float* gate, const float* beta_in, const float* decay_in,
    const float* cw_v, const float* cw_k, const float* cw_q,
    const float* a_log, const float* dt_bias, const float* o_norm,
    float* S_io, float* cv_io, float* ck_io, float* cq_io,
    uint32_t ckpt_after_step, float* ckpt_S_out, float* ckpt_cv_out,
    float* ckpt_ck_out, float* ckpt_cq_out, float* y_out);

// Multi-threaded exact causal sliding-window DSA attention matching
// DecodeContext::DispatchDsaMixer (window <= max_window = 2048):
// Q: [n_q, 16, 256], K_all: [n_past + n_q, 256], V_all: [n_past + n_q, 256]
// O_out: [n_q, 16, 256]. Token t in [0..n_q-1] attends to
// [max(0, n_past + t + 1 - max_window) .. n_past + t].
int nc16_v7_dsa_causal_f32(void* ctx, const float* Q, const float* K_all,
                           const float* V_all, uint32_t n_q, uint32_t n_past,
                           uint32_t max_window, float* O_out);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // NC16_RUNTIME_V7_NPU_REPACK_H_
