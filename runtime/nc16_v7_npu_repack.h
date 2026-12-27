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

// O(1) TOC shape lookup for a dense tensor (returns 0 on success, -10 if absent).
int nc16_v7_dense_shape(void* ctx, const char* tensor_name, uint32_t* out_n,
                        uint32_t* out_k);

// Releases all cached persistent XDNA BOs held by ctx (call BEFORE closing xdna_ctx!).
void nc16_v7_repack_release_xdna(void* ctx);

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

// Issues POSIX_FADV_WILLNEED readahead on dense weights in v7.nc16.
void nc16_v7_prefetch_dense(void* ctx, const char* const* weight_names,
                            uint32_t n_weights);

// Zero-Python-overhead dense linear Y[M, N_tot] = X[M, K] @ W[N_tot, K]^T on
// /dev/accel/accel0 using #1078 0-ERT VShare BF16-C kernels
// (nc16_4k_dense_m{M}_n{N_tile}_k{K_chunk}, 4 bindings: A, B_ev, B_od, C_bf16).
int nc16_v7_run_dense_linear_npu_4k(
    void* ctx, const char* const* weight_names, uint32_t n_weights,
    const float* x_f32, uint32_t M, uint32_t K, uint32_t m_chunk,
    uint32_t n_tile, uint32_t k_chunk, uint32_t k_blk, void* kh_4k,
    const char* hal_so_path, void* xdna_ctx, float* y_out_f32,
    uint64_t* out_dispatches);

// Zero-Python-overhead dense linear Y[M, N_tot] = X[M, K] @ W[N_tot, K]^T on
// /dev/accel/accel0: decodes weight_names[0..n_weights-1] (concatenated along N)
// directly into a reusable BF16 scratch buffer, packs directly to AIE2P
// bfp16ebs8 B in double-buffered persistent XDNA BOs, and pipelines async
// XDNA dispatches overlapped with 16-thread pack/unpack!
int nc16_v7_run_dense_linear_npu(
    void* ctx, const char* const* weight_names, uint32_t n_weights,
    const float* x_f32, uint32_t M, uint32_t K, uint32_t m_chunk,
    uint32_t n_tile, uint32_t k_chunk, uint32_t k_blk, uint32_t n_groups,
    const uint32_t* group_n0, const uint32_t* group_nb,
    void* const* group_khs, const char* hal_so_path, void* xdna_ctx,
    float* y_out_f32, uint64_t* out_dispatches);

// Fast C++ OCP FP8 E4M3FN KV packer matching PackFp8E4M3Kv bit-for-bit:
// k_f32[n_tokens, 256], v_f32[n_tokens, 256] -> out_fp8[n_tokens, 512].
int nc16_v7_pack_dsa_kv_fp8(const float* k_f32, const float* v_f32,
                            uint32_t n_tokens, uint8_t* out_fp8);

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

// Fast zero-drop MoE runner using io_uring O_DIRECT + 4/8-way ILP branchless
// HUF_PAIR decode into a 32-slot XDNA BO ring + adaptive M=64/256 NPU GEMMs.
int nc16_v7_run_moe_layer_npu_fast(
    void* ctx, uint32_t moe_idx, const int32_t* topk_ids,
    const float* topk_weights, uint32_t n_tokens, uint32_t topk,
    const float* h_lat_f32, float* routed_sum_out, float clamp_relu2,
    const char* hal_so_path, void* xdna_ctx, void* kh_w1_gemm,
    void* kh_w2_gemm, nc16_v7_moe_layer_stats_t* out_stats);

// Asynchronous MoE prefetch: starts io_uring O_DIRECT (QD=24) + 16-thread
// 4/8-way ILP HUF_PAIR decode of all LBA-sorted active experts into the
// 32-slot XDNA BO ring so dense/GDP/DSA/shared-expert compute overlaps NVMe!
int nc16_v7_moe_prefetch_start(
    void* ctx, uint32_t moe_idx, const int32_t* topk_ids,
    const float* topk_weights, uint32_t n_tokens, uint32_t topk,
    const char* hal_so_path, void* xdna_ctx);

// Consumes a prefetched MoE layer (or runs synchronously if not prefetched)
// with multi-bucket adaptive M=64 / M=256 AIE2P W1+W2 dispatches.
// kh_w1_m256 / kh_w2_m256 may be NULL to fall back to M=64 only.
int nc16_v7_moe_run_prefetched(
    void* ctx, const float* h_lat_f32, float* routed_sum_out, float clamp_relu2,
    void* xdna_ctx, void* kh_w1_m64, void* kh_w2_m64, void* kh_w1_m256,
    void* kh_w2_m256, nc16_v7_moe_layer_stats_t* out_stats);

// Cancels and joins any active background MoE prefetch safely.
void nc16_v7_moe_prefetch_cancel(void* ctx);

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

// Fast multi-threaded C++ auxiliary ops (50x faster than Python chunked NPU aux,
// exact FP32 sigmoid + RMSNorm + lower-index tie-break top-10, in-place streams!).
int nc16_v7_hc_read_rmsnorm_f32(void* ctx, const float* streams,
                                const float* read_logit, const float* norm_w,
                                uint32_t L, float rms_eps, float* out_x_norm);

int nc16_v7_hc_write_f32(void* ctx, float* streams_io, const float* upd,
                         const float* write_logit, const float* ret_logit,
                         uint32_t L, float max_forget);

int nc16_v7_hc_write_read_rmsnorm_f32(
    void* ctx, float* streams_io, const float* upd, const float* write_logit,
    const float* ret_logit, const float* read_logit, const float* norm_w,
    uint32_t L, float max_forget, float rms_eps, float* out_x_norm);

int nc16_v7_router_top10_f32(void* ctx, const float* logits,
                             const float* biases, uint32_t L, float route_scale,
                             int32_t* out_ids, float* out_wts);

int nc16_v7_clamped_relu2_f32(void* ctx, float* x_io, size_t n_elems,
                              float clamp_val);

// Zero-copy strided GDP packer + exact bad_heads detector directly from
// contiguous proj[L, 18528] = [gate(1536), v(4608), k(9216), q(3072), beta(72), decay(24)].
// Writes out_bad_mask bitmask (bit h = 1 iff max_chunk_g[h] > 6.0) and masks
// bad heads cleanly in the packed NPU stream so NPU + CPU bad_heads run in parallel!
int nc16_v7_pack_gdp_inputs_proj(
    void* ctx, uint32_t L, const float* proj_18528, const float* cw_v,
    const float* cw_k, const float* cw_q, const float* a_log,
    const float* dt_bias, const float* o_norm, uint8_t* dst_raw_u8,
    uint32_t* out_bad_mask);

// Zero-copy strided exact FP32 GDP recurrence reading directly from contiguous
// proj[n_tokens, 18528] (eliminates 150 MB Python slice copies per layer!).
int nc16_v7_gdp_recurrence_proj_f32(
    void* ctx, uint32_t n_tokens, const int32_t* head_ids, uint32_t n_heads,
    const float* proj_18528, const float* cw_v, const float* cw_k,
    const float* cw_q, const float* a_log, const float* dt_bias,
    const float* o_norm, float* S_io, float* cv_io, float* ck_io, float* cq_io,
    uint32_t ckpt_after_step, float* ckpt_S_out, float* ckpt_cv_out,
    float* ckpt_ck_out, float* ckpt_cq_out, float* y_out);

// Multi-threaded C++ GDP AIE2P input packer & output unpacker (writes directly
// into/from XDNA BO host pointers; eliminates 3.4s Python pack overhead!).
int nc16_v7_pack_gdp_inputs(void* ctx, uint32_t L, const float* v_raw,
                            const float* k_raw, const float* q_raw,
                            const float* gate, const float* beta_in,
                            const float* decay_in, const float* cw_v,
                            const float* cw_k, const float* cw_q,
                            const float* a_log, const float* dt_bias,
                            const float* o_norm, uint8_t* dst_raw_u8);

int nc16_v7_unpack_gdp_outputs(void* ctx, uint32_t L, const uint8_t* raw_u8,
                               float* y_out, float* S_out);

// Multi-threaded RMSNorm + BF16 round: out[t, d] = bf16(x[t, d] * inv_rms * norm_w[d]).
int nc16_v7_rmsnorm_bf16_f32(void* ctx, const float* x, const float* norm_w,
                             uint32_t L, uint32_t D, float rms_eps,
                             float* out_f32);

// Fused bf16(a) + bf16(b) -> hc_write_inplace on 3-stream [L, 3, 3072].
int nc16_v7_bf16_add_hc_write_f32(void* ctx, float* streams_io, const float* a,
                                  const float* b, const float* write_logit,
                                  const float* ret_logit, uint32_t L,
                                  float max_forget);

// Multi-threaded C++ DSA AIE2P packers & 4K-fast unpacker (writes directly
// into/from XDNA BO host pointers; eliminates 1.5s Python pack/unpack!).
// scale = 1/16 for legacy nc16_dsa_attn_32core, or (1/16)*log2(e) for nc16_4k_dsa!
int nc16_v7_pack_dsa_q(void* ctx, const float* Q, uint32_t L_real,
                       uint32_t L_pad, float q_scale, uint8_t* dst_u8);

int nc16_v7_pack_dsa_kv_causal(void* ctx, const float* K, const float* V,
                               uint32_t L_real, uint32_t L_pad,
                               uint8_t* dst_u8);

int nc16_v7_unpack_fast_dsa_o(void* ctx, const uint8_t* raw_u8, uint32_t L_pad,
                              uint32_t L_real, float* O_out);

// Multi-threaded AVX2 round-to-nearest-even BF16 in FP32 container (src == dst allowed).
int nc16_v7_bf16_round_f32(void* ctx, const float* src, float* dst, size_t n_elems);

// ---------------------------------------------------------------------------
// #1092 Zero-CPU v7.nc16 NPU Prefill API (NC16_ZERO_CPU_PREFILL=1 default ON)
// ---------------------------------------------------------------------------
typedef struct nc16_v7_zero_cpu_stats {
  // Weight bytes read+written on CPU. Includes dense CPU fallbacks AND (since
  // the #1092 follow-up) every MoE expert slab decoded by the CPU
  // DecodeV7ExpertSlabDenseFast path: slab_bytes read + 3,538,944 B W1 GemmB
  // written + 3,538,944 B live W2d GemmB written per expert. This is the
  // honest baseline the NPU HUF_PAIR v2 kernels must drive to ~0.
  uint64_t cpu_weight_bytes_touched;
  uint64_t npu_shk2_dispatches;
  uint64_t npu_huf_w1_dispatches;
  uint64_t npu_huf_w2_dispatches;
  uint64_t npu_relu2_dispatches;
  uint64_t npu_aux_dispatches;
  uint64_t moe_m64_dispatches;
  uint64_t moe_large_m_dispatches;
} nc16_v7_zero_cpu_stats_t;

// Returns 1 if NC16_ZERO_CPU_PREFILL is enabled (default ON), 0 if legacy fallback.
int nc16_v7_zero_cpu_enabled(void* ctx);

// Registers the 4 compiled 32-core AIE2P zero-CPU kernel handles on ctx:
//   kh_shk2   : nc16_v7_shk2_decode_32core.xdna
//   kh_huf_w1 : nc16_v7_huf_pair_w1_32core.xdna
//   kh_huf_w2 : nc16_v7_huf_pair_w2_32core.xdna
//   kh_relu2  : nc16_v7_clamped_relu2_32core.xdna
void nc16_v7_zero_cpu_set_kernels(void* ctx, void* kh_shk2, void* kh_huf_w1,
                                  void* kh_huf_w2, void* kh_relu2);

void nc16_v7_zero_cpu_get_stats(void* ctx, nc16_v7_zero_cpu_stats_t* out);
void nc16_v7_zero_cpu_reset_stats(void* ctx);
void nc16_v7_zero_cpu_note_aux_dispatch(void* ctx, uint64_t count);

// Offline-testable tile framers for real v7.nc16 SHK2_4W & HUF_PAIR payloads
// (0 device FDs opened; produces exact 32-core AIE2P input buffers).
// SHK2 wave: out_tile_in must be 32 * 16,384 = 524,288 B.
int nc16_v7_prepare_shk2_npu_wave(void* ctx, const char* tensor_name,
                                  uint32_t wave_idx, uint8_t* out_tile_in,
                                  uint32_t* out_orig_rows_32, uint32_t* out_n,
                                  uint32_t* out_k);

// HUF_PAIR W1 wave: out_tile_in must be 32 * 5,248 = 167,936 B.
int nc16_v7_prepare_huf_w1_npu_wave(void* ctx, uint32_t moe_idx,
                                    uint32_t expert_idx, uint32_t wave_idx,
                                    uint8_t* out_tile_in,
                                    uint16_t* out_orig_cols_32,
                                    uint32_t* out_n_alive);

// HUF_PAIR W2 32-col group (group32 in 0..127): out_tile_in must be 32 * 5,568 = 178,176 B.
int nc16_v7_prepare_huf_w2_npu_group32(void* ctx, uint32_t moe_idx,
                                       uint32_t expert_idx, uint32_t group32,
                                       uint8_t* out_tile_in);

// ---------------------------------------------------------------------------
// #1092 follow-up offline hooks: prove the kh_huf_w1/kh_huf_w2 NPU decode
// output can be scattered into the fast MoE GEMM B buffers bit-exactly vs the
// CPU DecodeV7ExpertSlabDenseFast reference (0 device FDs opened; plain pread).
// ---------------------------------------------------------------------------

// CPU reference: decodes one real v7.nc16 expert slab with
// DecodeV7ExpertSlabDenseFast into w1_out (3,538,944 B) and w2_out
// (4,718,592 B, cols 6..7 zeroed like EnsureMoeFastBos).
int nc16_v7_offline_decode_expert_densefast(void* ctx, uint32_t moe_idx,
                                             uint32_t expert_idx,
                                             uint8_t* w1_out, uint8_t* w2_out);

// Scatters one expert's kh_huf_w1 output into the fast W1 GEMM B layout.
// waves_out: n_waves * 32 * 896 B (per-core out stride 896 B, 864 valid B),
// wave-major, exactly what n_waves dispatches of nc16_v7_huf_pair_w1_32core
// produce when fed nc16_v7_prepare_huf_w1_npu_wave tiles. w1_out must be
// 3,538,944 B. Bit-exact vs nc16_v7_offline_decode_expert_densefast w1_out.
int nc16_v7_offline_scatter_huf_w1_gemmb(void* ctx, uint32_t moe_idx,
                                         uint32_t expert_idx,
                                         const uint8_t* waves_out,
                                         uint8_t* w1_out);

// Scatters one expert's kh_huf_w2 output (raw int8 mantissas) into the fast
// W2 GEMM B layout, attaching the E8M0 exponent bytes on the host.
// grps_out: 128 * 32 * 768 B (group32-major, per-core 768 B mantissas),
// exactly what 128 dispatches of nc16_v7_huf_pair_w2_32core produce when fed
// nc16_v7_prepare_huf_w2_npu_group32 tiles. w2_out must be 4,718,592 B
// (cols 6..7 stay zero). Bit-exact vs the reference w2_out.
int nc16_v7_offline_scatter_huf_w2_gemmb(void* ctx, uint32_t moe_idx,
                                         uint32_t expert_idx,
                                         const uint8_t* grps_out,
                                         uint8_t* w2_out);

// Live 32-core AIE2P hardware vtanh clamped_relu2(x) in-place on FP32 buffer
// (dispatches kh_relu2 in 262,144-element BF16 chunks; falls back to CPU if kh_relu2==NULL).
int nc16_v7_clamped_relu2_npu(void* ctx, const char* hal_so_path,
                              void* xdna_ctx, float* x_io, size_t n_elems,
                              float clamp_val);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // NC16_RUNTIME_V7_NPU_REPACK_H_
