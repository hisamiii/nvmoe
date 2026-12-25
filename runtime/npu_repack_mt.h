// Copyright 2026 NemoChonk-16G Contributors
// Multi-threaded C++20 O_DIRECT v3 & v5 (MXFP4_QUAD8 + BF16_SHIFT_K2) ->
// AIE2P bfp16ebs8 / bfp16ebs16 host repacker for 100%-NPU prefill.
//
// Features:
//   - Persistent condition-variable std::thread worker pool (0% idle CPU, nice -n 10 friendly)
//   - Pre-builds all v3 (tlog=10) & v5 (tlog=8 QUAD8, E8M0_SC8, tlog=10 BF16_SHIFT_K2) tables once
//   - Zero-error MXFP4 -> bfp16ebs8 (W1: 3,538,944 B) & bfp16ebs16 (W2: 3,342,336 B) direct scatter
//   - Parallel across wave64 row groups (W1) and 64-col / row groups (W2) + batch-of-slabs
//   - O_DIRECT io_uring batched slab read + parallel repack pipeline for real v3 & v5 .nc16 archives
//   - Parallel dense BF16 (v3 BF16_TANS_W64 & v5 BF16_SHIFT_K2) -> large-M GEMM bfp16ebs8 packer
//   - Parallel FP32 large-M activation/weight bfp16ebs8 packer & FP32 C unpacker

#ifndef NC16_RUNTIME_NPU_REPACK_MT_H_
#define NC16_RUNTIME_NPU_REPACK_MT_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

static constexpr size_t NC16_NPU_W1_EBS8_BYTES = 8ULL * 32ULL * 96ULL * 144ULL;   // 3,538,944 B
static constexpr size_t NC16_NPU_W2_EBS16_BYTES = 8ULL * 8ULL * 6ULL * 8704ULL;   // 3,342,336 B

// Opens an .nc16 (v3 or v5) archive, pre-builds all tANS tables, and creates a
// persistent worker thread pool. Pass n_threads <= 0 for auto (min(16, hw_cores)).
void* nc16_repack_open(const char* nc16_path, int n_threads, int use_o_direct);

// Creates a standalone thread-pool context without opening an archive (for FP32
// pack/unpack or manual table registration).
void* nc16_repack_create_pool(int n_threads);

void nc16_repack_close(void* ctx);
const char* nc16_repack_last_error(void);

// Archive metadata queries.
uint32_t nc16_repack_archive_version(void* ctx);
int nc16_repack_num_threads(void* ctx);
uint32_t nc16_repack_expert_count(void* ctx);
uint32_t nc16_repack_dense_count(void* ctx);

// Multi-threaded single-slab decode + direct scatter repack (auto-detects v3 vs v5 slab!).
// w1_ebs8_out must point to >= 3,538,944 B; w2_ebs16_out must point to >= 3,342,336 B.
// Returns 0 on success, negative on error.
int nc16_repack_slab_mt(void* ctx, const uint8_t* slab_ptr, size_t slab_bytes,
                        uint8_t* w1_ebs8_out, uint8_t* w2_ebs16_out);

// Multi-threaded batch-of-slabs repack (parallelizes across slabs + within slabs).
int nc16_repack_slabs_batch_mt(void* ctx, size_t n_slabs,
                               const uint8_t* const* slab_ptrs,
                               const size_t* slab_bytes_arr,
                               uint8_t* const* w1_ebs8_outs,
                               uint8_t* const* w2_ebs16_outs);

// O_DIRECT io_uring batched read from the opened v3/v5 .nc16 archive + parallel repack!
// Reads experts (moe_layer, expert_ids[i]) in ascending file-offset order via O_DIRECT
// staging buffer and repacks into w1_ebs8_outs[i] / w2_ebs16_outs[i].
// Optionally writes io_ns and repack_ns timings.
int nc16_repack_read_slabs_odirect_mt(void* ctx, uint32_t moe_layer,
                                      size_t n_experts,
                                      const uint32_t* expert_ids,
                                      uint8_t* const* w1_ebs8_outs,
                                      uint8_t* const* w2_ebs16_outs,
                                      uint64_t* out_io_ns,
                                      uint64_t* out_repack_ns,
                                      uint64_t* out_bytes_read);

// Multi-threaded dense tensor decode (v3 BF16_TANS_W64, v5 BF16_SHIFT_K2, or RAW BF16)
// directly from the opened .nc16 archive -> uint16_t BF16 [N, K].
int nc16_repack_decode_dense_bf16_mt(void* ctx, const char* tensor_name,
                                     uint16_t* dst_bf16, size_t max_elems,
                                     uint32_t* out_n, uint32_t* out_k);

// Multi-threaded dense tensor decode (v3/v5 BF16_SHIFT_K2/RAW) + direct AIE2P large-M
// GEMM B packing into [n_nt, n_kt, 8_col, col_bytes] bfp16ebs8!
int nc16_repack_dense_to_gemm_ebs8_mt(void* ctx, const char* tensor_name,
                                      uint32_t n_tile, uint32_t k_chunk,
                                      uint32_t k_blk, uint8_t* dst_packed,
                                      size_t dst_cap_bytes,
                                      uint32_t* out_n, uint32_t* out_k,
                                      size_t* out_packed_bytes);

// Multi-threaded FP32 activation/weight AIE2P bfp16ebs8 packers & C unpacker
// (exact bit-for-bit match to gen_npu_prefill_bridge.py quant_bfp16_ebs8_vec!).
int nc16_pack_large_m_a_f32_mt(void* ctx, const float* A, uint32_t M, uint32_t K,
                               uint32_t k_blk, uint8_t* out_u8);
int nc16_pack_large_m_b_f32_mt(void* ctx, const float* W, uint32_t N, uint32_t K,
                               uint32_t n_tile, uint32_t k_blk, uint8_t* out_u8);
int nc16_unpack_large_m_c_f32_mt(void* ctx, const float* c_raw, uint32_t M,
                                 uint32_t n_tile, uint32_t n_nb, float* c_out);
int nc16_pack_dense_64xk_f32_mt(void* ctx, const float* A, uint32_t K,
                                uint8_t* out_u8);

// ---------------------------------------------------------------------------
// True 3-Stage Bounded-Ring Pipeline:
//   Stage 1: LBA-sorted coalesced O_DIRECT io_uring NVMe Producer (<= 48 MiB)
//   Stage 2: Barrier-free MT AVX-512 v5 Repack Workers -> NPU Ring (<= 68 MiB)
//   Stage 3: NPU Consumer Callback (0 decode cache evictions, <= 128 MiB total)
// ---------------------------------------------------------------------------
typedef struct nc16_repack_pipeline_stats {
  uint64_t active_experts;
  uint64_t resident_experts;
  uint64_t cold_experts;
  uint64_t skipped_experts;
  uint64_t coalesced_extents;
  uint64_t cold_bytes_read;
  uint64_t raw_io_bytes;
  uint64_t staging_ring_bytes;
  uint64_t slab_magic_verified;
  uint64_t io_errors;
  uint64_t decode_cache_evictions_delta;
  double wall_sec;
  double nvme_thread_sec;
  double repack_cpu_sum_sec;
  double consumer_sec;
  double effective_gbps;
  double raw_io_gbps;
  double effective_repack_ms_per_slab;
} nc16_repack_pipeline_stats_t;

typedef void (*nc16_repack_npu_cb_t)(uint32_t moe_layer, uint32_t expert_id,
                                     const uint8_t* w1_ebs8,
                                     const uint8_t* w2_ebs16,
                                     uint32_t bucket_tokens, void* user_ctx);

int nc16_repack_pipeline_stream_prompt(
    void* ctx, const int32_t* topk_ids_all_layers, uint32_t n_layers,
    uint32_t batch_tokens, uint32_t topk,
    const uint8_t* resident_mask_all_layers, uint32_t queue_depth,
    uint64_t max_extent_bytes, uint64_t max_gap_bytes,
    uint64_t max_staging_bytes, int verify_slab_magic,
    nc16_repack_npu_cb_t consumer_cb, void* consumer_ctx,
    nc16_repack_pipeline_stats_t* out_stats);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // NC16_RUNTIME_NPU_REPACK_MT_H_
