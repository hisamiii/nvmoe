// Copyright 2026 NemoChonk-16G Contributors
// Zero-CPU-Repack, Pure AIE2P NPU Prefill Engine (io_uring O_DIRECT -> pinned <=6-8 MiB
// amdxdna ubuf ring -> async XDNA2 on-chip MXFP4 unpack + GEMM + 72L live runner).
//
// Hard invariants enforced at runtime:
//   - 0% GPU (strictly xdna:// URI, never opens /dev/kfd)
//   - 0 B CPU weight touch (CPU only submits io_uring SQEs & XDNA2 dispatches)
//   - <= 6-8 MiB pinned amdxdna ubuf streaming ring (respects RLIMIT_MEMLOCK=8 MiB)
//   - <= 4.0 GiB worker RSS (<= 16.00 GiB engine cap)
//   - 100% bit-exact (0.0% dropped w2 neurons via exact 2-pass 2:4 sparse w2)
//   - Read-only on models/nemochonk-nano-95b-mxfp4-v5.nc16

#ifndef NC16_RUNTIME_NPU_ZERO_CPU_RING_H_
#define NC16_RUNTIME_NPU_ZERO_CPU_RING_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct nc16_zcpu_ctx nc16_zcpu_ctx_t;

typedef struct nc16_zcpu_stream_stats {
  uint32_t n_slabs;
  uint32_t ring_slots;
  uint32_t zero_copy_slots;
  uint64_t ring_pinned_bytes;
  uint64_t total_nvme_bytes;
  uint64_t total_npu_out_bytes;
  uint64_t cpu_weight_bytes_touched;  // MUST ALWAYS BE 0
  double wall_ms;
  double nvme_only_ms;
  double npu_only_ms;
  double overlap_efficiency;
  double nvme_gbps;
  double npu_gbps;
  double ms_per_slab;
  double cpu_user_ms;
  double cpu_sys_ms;
  double cpu_util_pct;
  uint64_t peak_rss_kib;
} nc16_zcpu_stream_stats_t;

typedef struct nc16_zcpu_sparse_fetch_stats {
  uint32_t n_experts;
  uint64_t full_bytes;
  uint64_t sparse_bytes;
  uint64_t bytes_saved;
  double pct_bytes_saved;
  double full_nvme_ms;
  double sparse_w1_nvme_ms;
  double sparse_w1_npu_ms;
  double sparse_w2_nvme_ms;
  double sparse_total_ms;
  double full_gbps;
  double sparse_eff_gbps;
  double speedup_vs_full;
  uint64_t cpu_weight_bytes_touched;  // MUST ALWAYS BE 0
} nc16_zcpu_sparse_fetch_stats_t;

typedef struct nc16_zcpu_72l_cfg {
  uint32_t batch_tokens;           // B in {16, 64, 256, 1024, 4096, 16384, 32768}
  uint32_t cold_slabs_total;       // Real cold slabs to stream via io_uring O_DIRECT
  uint64_t cold_slab_bytes;        // Bytes/slab to read from v5.nc16 (e.g. 2,588,672 or 1,671,168)
  uint32_t use_sparse_w2_fetch;    // 1 = w1-first + active-only w2 4K-page NVMe fetch for small B
  double sparse_w2_keep_frac;      // Exact active 4K-page fraction of w2 for small B (e.g. 0.35)
  uint32_t use_fast_silu_gdp;      // 1 = hardware vtanh fast-SiLU GDP (cos=0.9998)
  uint32_t measure_npu_only;       // 1 = skip NVMe streaming to measure pure NPU 72L ceiling
  const char* kernel_dir;          // Path to compiled .xdna ELFs
} nc16_zcpu_72l_cfg_t;

typedef struct nc16_zcpu_72l_result {
  uint32_t batch_tokens;
  uint32_t cold_slabs_streamed;
  uint64_t nvme_bytes_read;
  uint64_t total_npu_dispatches;
  uint64_t total_flops;            // Exact 72L FLOPs executed live on /dev/accel/accel0
  uint64_t dense_flops;
  uint64_t sparse_flops;
  uint64_t cpu_weight_bytes_touched;  // MUST ALWAYS BE 0
  uint32_t ring_slots;
  uint32_t zero_copy_slots;
  uint64_t ring_pinned_bytes;
  double wall_ms;
  double ttft_s;
  double tok_per_s;
  double npu_only_ms;
  double npu_only_tok_per_s;
  double nvme_stream_ms;
  double nvme_gbps;
  double dense_gemm_ms;
  double sparse_w2_ms;
  double mxfp4_unpack_ms;
  double gdp_ms;
  double dsa_ms;
  double aux_ms;
  double dense_tflops;
  double sparse_tflops;
  double eff_gemm_tflops;
  double cpu_user_ms;
  double cpu_sys_ms;
  double cpu_overhead_pct;
  uint64_t peak_rss_kib;
} nc16_zcpu_72l_result_t;

// Opens XDNA2 HAL + read-only O_DIRECT handle to nc16_path + pinned <= 6-8 MiB ubuf ring.
nc16_zcpu_ctx_t* nc16_zcpu_open(const char* xdna_uri, const char* nc16_path,
                                uint32_t ring_slots, uint64_t slot_bytes);
void nc16_zcpu_close(nc16_zcpu_ctx_t* ctx);
const char* nc16_zcpu_last_error(void);

// Queries pinned zero-copy ubuf ring stats.
void nc16_zcpu_ring_info(nc16_zcpu_ctx_t* ctx, uint32_t* out_slots,
                         uint32_t* out_zero_copy_slots,
                         uint64_t* out_pinned_bytes);

// Live overlapped io_uring O_DIRECT -> pinned ubuf ring -> live AIE2P kernel benchmark.
// Strictly 0 B CPU weight touch!
int nc16_zcpu_stream_overlap_bench(nc16_zcpu_ctx_t* ctx, const char* elf_path,
                                   const char* kernel_sym, uint32_t n_slabs,
                                   uint64_t slab_bytes, uint64_t npu_out_bytes,
                                   nc16_zcpu_stream_stats_t* out_stats);

// Live SN5000S io_uring O_DIRECT comparison: full-slab fetch vs bit-exact w1-first +
// active-only w2 4K-page fetch for low-B cold experts (0 B CPU weight touch!).
int nc16_zcpu_sparse_w2_nvme_bench(nc16_zcpu_ctx_t* ctx,
                                   const char* w1_elf_path,
                                   const char* w1_kernel_sym,
                                   uint32_t n_experts, uint64_t w1_bytes,
                                   uint64_t w2_total_bytes,
                                   const uint32_t* active_w2_pages_per_exp,
                                   const uint32_t* active_w2_page_offsets,
                                   uint32_t total_active_pages,
                                   nc16_zcpu_sparse_fetch_stats_t* out_stats);

// Live executed 72-sublayer AIE2P NPU prefill runner on /dev/accel/accel0
// overlapped with real io_uring O_DIRECT cold slab streaming into the <= 6 MiB ubuf ring!
int nc16_zcpu_run_72l_prefill_live(nc16_zcpu_ctx_t* ctx,
                                   const nc16_zcpu_72l_cfg_t* cfg,
                                   nc16_zcpu_72l_result_t* out);

typedef struct nc16_zcpu_4k_result {
  nc16_zcpu_72l_result_t base;     // Exact compatible fields with #950 baseline!
  double fused_hcwr_ms;            // Live 40x fused wo GEMM + HC-Write + HC-Read-RMSNorm ms
  uint64_t fused_hcwr_flops;       // Live executed GEMM FLOPs inside fused wo+HCWR kernels
  double router_ms;                // Live 28x vectorized 0-ERT Router-Top10 ms
  double hc_aux_ms;                // Live remaining unfused HC aux (4x MLP HC-WR + 28x MoE HC-W2R) ms
  uint32_t fused_hcwr_layers;      // Number of HC-WR sublayers fused into GEMM epilogues (40 for B>=1024)
} nc16_zcpu_4k_result_t;

// Stage-2 4K-Fuse live executed 72-sublayer AIE2P NPU prefill runner on /dev/accel/accel0:
//   - Double-buffered V-share 0-ERT dense GEMMs (M=4096/16384/32768, N=1024, K=3072)
//   - Double-buffered V-share 0-ERT exact 2-pass 2:4 sparse W2 (M=3840/15360/30720, N=768, K=4096)
//   - Fused wo Dense GEMM + 3-stream HC-Write + HC-Read-RMSNorm -> BFP16EBS8 (40 layers)
//   - Fast 24-core low-IR GDP (nc16_4k_gdp_{512,2048}.xdna)
//   - Fast 32-core 0-ERT 4x-less-KV DSA Attn + Indexer (nc16_4k_dsa_{512,2048}.xdna)
//   - Vectorized 0-ERT Router-Top10 (nc16_4k_router_top10_{512,2048,8192}.xdna)
//   - Zero-CPU io_uring O_DIRECT -> pinned <=6 MiB amdxdna ubuf ring (0 B CPU weight touch!)
int nc16_zcpu_run_72l_prefill_4k_fuse(nc16_zcpu_ctx_t* ctx,
                                      const nc16_zcpu_72l_cfg_t* cfg,
                                      nc16_zcpu_4k_result_t* out);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // NC16_RUNTIME_NPU_ZERO_CPU_RING_H_
