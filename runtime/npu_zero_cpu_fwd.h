// Copyright 2026 NemoChonk-16G Contributors
// Real v7.nc16 Zero-CPU-Activation / Zero-CPU-Aux / Zero-CPU-GDP / Zero-CPU-DSA /
// Zero-CPU-MoE-Act AIE2P NPU Prefill Forward Graph Planner & Executor.
//
// Core invariant:
//   During real v7.nc16 prefill across all 44 blocks (72 sublayers), the CPU
//   performs ZERO activation repack, ZERO aux ops, ZERO host FP32 GDP bounce,
//   ZERO DSA host bounce, and ZERO MoE activation gather/ReLU^2/scatter math
//   (cpu_compute_bytes == 0). The CPU ONLY submits io_uring O_DIRECT NVMe DMA
//   and XDNA2 doorbells + reads minimal routing indices for NVMe expert scheduling.
//
// Strict FD-isolation invariant:
//   This library NEVER opens /dev/kfd or /dev/dri/*. Live XDNA execution uses an
//   already-open xdna:// HAL context passed by the isolated NPU prefill child.
//   Offline planning/verification runs with xdna_ctx == NULL and opens 0 device FDs.

#ifndef NC16_RUNTIME_NPU_ZERO_CPU_FWD_H_
#define NC16_RUNTIME_NPU_ZERO_CPU_FWD_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

static constexpr uint32_t NC16_ZCPU_N_BLOCKS = 44U;
static constexpr uint32_t NC16_ZCPU_N_SUBLAYERS = 72U;
static constexpr uint32_t NC16_ZCPU_N_GDP_LAYERS = 32U;
static constexpr uint32_t NC16_ZCPU_N_DSA_LAYERS = 8U;
static constexpr uint32_t NC16_ZCPU_N_MOE_LAYERS = 28U;
static constexpr uint32_t NC16_ZCPU_N_MLP_LAYERS = 4U;
static constexpr uint32_t NC16_ZCPU_HIDDEN = 3072U;
static constexpr uint32_t NC16_ZCPU_LATENT = 768U;
static constexpr uint32_t NC16_ZCPU_N_EXPERTS = 512U;
static constexpr uint32_t NC16_ZCPU_TOPK = 10U;
static constexpr uint32_t NC16_ZCPU_MAX_BOS = 48U;
static constexpr uint32_t NC16_ZCPU_MAX_BINDINGS = 8U;

// Logical BO IDs inside the zero-CPU NPU-resident forward arena.
typedef enum nc16_zcpu_bo_id {
  NC16_ZCPU_BO_STREAMS_0 = 0,       // [L_chunk, 3, 3072] BF16 ping-pong slot 0
  NC16_ZCPU_BO_STREAMS_1 = 1,       // [L_chunk, 3, 3072] BF16 ping-pong slot 1
  NC16_ZCPU_BO_UPD_A = 2,           // [L_chunk, 3072] BF16 update A
  NC16_ZCPU_BO_UPD_B = 3,           // [L_chunk, 3072] BF16 update B (MoE shared+routed)
  NC16_ZCPU_BO_HCWR_IN = 4,         // [L_chunk, 5, 3072] BF16 packed 5-stream input
  NC16_ZCPU_BO_HCWR_PARAMS = 5,     // 6,208 B HCWR params (norm_w + 64 B header)
  NC16_ZCPU_BO_HCWR_OUT = 6,        // [L_chunk, 21,888 B] S_new + BFP16EBS8 x_norm
  NC16_ZCPU_BO_DENSE_A = 7,         // BFP16EBS8 A-Share dense input (up to K=4096)
  NC16_ZCPU_BO_DENSE_C_0 = 8,       // 16-S2MM BF16 C tile ping-pong 0 (up to 19x1024 for GDP)
  NC16_ZCPU_BO_DENSE_C_1 = 9,       // 16-S2MM BF16 C tile ping-pong 1 (K-acc / double-buf)
  NC16_ZCPU_BO_DENSE_W_EV_0 = 10,   // BFP16EBS8 weight even half slot 0 (codec-vliw plug-in)
  NC16_ZCPU_BO_DENSE_W_OD_0 = 11,   // BFP16EBS8 weight odd half slot 0 (codec-vliw plug-in)
  NC16_ZCPU_BO_DENSE_W_EV_1 = 12,   // BFP16EBS8 weight even half slot 1 (codec-vliw plug-in)
  NC16_ZCPU_BO_DENSE_W_OD_1 = 13,   // BFP16EBS8 weight odd half slot 1 (codec-vliw plug-in)
  NC16_ZCPU_BO_ZERO_BF16 = 14,      // [L_chunk, 1024] BF16 constant zeros (ki==0 untile acc)
  NC16_ZCPU_BO_GDP_META = 15,       // 64 B GDP tail metadata (L_real for identity mask)
  NC16_ZCPU_BO_GDP_RAW = 16,        // nc16_4k_gdp raw_in BO (0 host FP32 bounce!)
  NC16_ZCPU_BO_GDP_YS = 17,         // nc16_4k_gdp y_s_out BO (y BF16 + S BF16)
  NC16_ZCPU_BO_DSA_Q_BFP8 = 18,     // nc16_4k_dsa scaled BFP16EBS8 Q BO
  NC16_ZCPU_BO_DSA_KV_BFP8 = 19,    // nc16_4k_dsa BFP16EBS8 causal/windowed KV BO
  NC16_ZCPU_BO_DSA_O_BF16 = 20,     // nc16_4k_dsa 16-S2MM BF16 O BO
  NC16_ZCPU_BO_ROUTER_LOGITS = 21,  // [L_chunk, 512] FP32 router logits BO
  NC16_ZCPU_BO_ROUTER_BIAS = 22,    // 2,048 B FP32 router biases BO
  NC16_ZCPU_BO_ROUTER_OUT = 23,     // [L_chunk, 128 B] top-10 IDs + weights BO
  NC16_ZCPU_BO_MOE_HLAT_BF16 = 24,  // [L_chunk, 768] BF16 latent activations BO
  NC16_ZCPU_BO_MOE_TOK_IDS = 25,    // [256] i32 gather token IDs BO (1 KiB)
  NC16_ZCPU_BO_MOE_IDS_WTS = 26,    // [512] i32/f32 scatter token IDs + weights BO (2 KiB)
  NC16_ZCPU_BO_MOE_W1_A = 27,       // BFP16EBS8 MoE W1 input BO (M=256, K=768)
  NC16_ZCPU_BO_MOE_W1_C = 28,       // FP32 MoE W1 output BO (M=256, N=4096 = 4 MiB)
  NC16_ZCPU_BO_MOE_W2_A = 29,       // BFP16EBS8 MoE W2 input BO (M=256, K=4096 = 1.18 MiB)
  NC16_ZCPU_BO_MOE_W2_C = 30,       // FP32 MoE W2 output BO (M=256, N=768)
  NC16_ZCPU_BO_MOE_SCAT_DATA = 31,  // Multiplexed acc_in + w2_c input BO for scatter kernel
  NC16_ZCPU_BO_MOE_ROUTED_0 = 32,   // [L_chunk, 768] FP32 routed_sum ping-pong 0
  NC16_ZCPU_BO_MOE_ROUTED_1 = 33,   // [L_chunk, 768] FP32 routed_sum ping-pong 1
  NC16_ZCPU_BO_MOE_NORM_W = 34,     // 1,536 B BF16 routed_expert_norm weight BO
  NC16_ZCPU_BO_MOE_W1_WEIGHT = 35,  // 3,538,944 B BFP16EBS8 MoE W1 weight BO (codec-vliw plug-in)
  NC16_ZCPU_BO_MOE_W2_WEIGHT = 36,  // 4,718,592 B BFP16EBS8 MoE W2 weight BO (codec-vliw plug-in)
  NC16_ZCPU_BO_NVME_RING_0 = 37,    // 2 MiB pinned O_DIRECT io_uring zero-copy slot 0
  NC16_ZCPU_BO_NVME_RING_1 = 38,    // 2 MiB pinned O_DIRECT io_uring zero-copy slot 1
  NC16_ZCPU_BO_NVME_RING_2 = 39,    // 2 MiB pinned O_DIRECT io_uring zero-copy slot 2
  NC16_ZCPU_BO_DENSE_W_LIN_EV = 40, // linear-row codec output (even half) before B-Share repack
  NC16_ZCPU_BO_DENSE_W_LIN_OD = 41, // linear-row codec output (odd half) before B-Share repack
  NC16_ZCPU_BO_DENSE_META = 42,     // per-untile-node [dst_row_stride, dst_col_off] meta
  NC16_ZCPU_BO_GDP_HDR = 43,        // 24 heads x 7,168 B static GDP conv/decay header packets
  NC16_ZCPU_BO_MOE_SLAB_RAW = 44,   // raw v7.nc16 expert slab (NVMe O_DIRECT target)
  NC16_ZCPU_BO_MOE_HUF_IN = 45,     // repacked HUF_PAIR per-strip codec input packets
  NC16_ZCPU_BO_MOE_HUF_DESC = 46,   // HUF slab repack descriptor table (metadata)
  NC16_ZCPU_BO_MOE_HUF_HDR = 47,    // HUF slab repack per-strip headers (e_val/ctx_bits)
  NC16_ZCPU_BO_MOE_W1_LIN = 48,     // HUF_PAIR W1 codec linear output before packet repack
  NC16_ZCPU_BO_MOE_W2_LIN = 49,     // HUF_PAIR W2 codec linear output before packet repack
  NC16_ZCPU_BO_DENSE_OUT = 50,      // row-major [L, 18528] BF16 dense projection output
  NC16_ZCPU_BO_GDP_PROJ_PACKED = 51,// [L, 24, 800] BF16 gathered GDP in_proj output
  NC16_ZCPU_BO_DENSE_A_LIN = 52,    // linear-row BFP16EBS8 Dense-A before A-Share repack
  NC16_ZCPU_BO_DSA_KV_BF16 = 53,    // [L, 512] BF16 DSA K/V split output
  NC16_ZCPU_BO_ROUTER_GATE_BF16 = 54, // [L, 512] BF16 router gate split output
  NC16_ZCPU_BO_DENSE_OUT_ACC = 55,  // row-major K-chunk accumulator ping-pong buffer
  NC16_ZCPU_BO_COUNT = 56
} nc16_zcpu_bo_id_t;

typedef enum nc16_zcpu_op_kind {
  NC16_ZCPU_OP_HCWR_BFP8 = 0,
  NC16_ZCPU_OP_DENSE_GEMM = 1,
  NC16_ZCPU_OP_DENSE_C_UNTILE = 2,
  NC16_ZCPU_OP_RELU2_DENSE_A = 3,
  NC16_ZCPU_OP_GDP_IN_ADAPT = 4,
  NC16_ZCPU_OP_GDP_RECURRENCE = 5,
  NC16_ZCPU_OP_GDP_OUT_TO_A = 6,
  NC16_ZCPU_OP_DSA_Q_ADAPT = 7,
  NC16_ZCPU_OP_DSA_KV_ADAPT = 8,
  NC16_ZCPU_OP_DSA_ATTN = 9,
  NC16_ZCPU_OP_DSA_O_TO_A = 10,
  NC16_ZCPU_OP_ROUTER_BF16_ADAPT = 11,
  NC16_ZCPU_OP_ROUTER_TOP10 = 12,
  NC16_ZCPU_OP_MOE_GATHER_W1A = 13,
  NC16_ZCPU_OP_MOE_W1_GEMM = 14,
  NC16_ZCPU_OP_MOE_W1_RELU2_W2A = 15,
  NC16_ZCPU_OP_MOE_W2_GEMM = 16,
  NC16_ZCPU_OP_MOE_SCATTER_W2C = 17,
  NC16_ZCPU_OP_RMSNORM_768_A = 18,
  NC16_ZCPU_OP_WEIGHT_DECODE_HOOK = 19,
  NC16_ZCPU_OP_WREPACK_B_SHARE = 20,
  NC16_ZCPU_OP_HUF_SLAB_REPACK = 21,
  NC16_ZCPU_OP_HUF_PKT_REPACK_W1 = 22,
  NC16_ZCPU_OP_HUF_PKT_REPACK_W2 = 23,
  NC16_ZCPU_OP_DENSE_C_UNTILE_ASHARE = 24,
  NC16_ZCPU_OP_HCWR_TO_DENSE_A = 25,
  NC16_ZCPU_OP_GDP_IN_ADAPT_BFP8 = 26,
  NC16_ZCPU_OP_MOE_EXPERT_LOOP = 27,
  NC16_ZCPU_OP_DSA_QKV_SPLIT = 28,
  NC16_ZCPU_OP_ROUTER_SPLIT = 29,
  NC16_ZCPU_OP_GDP_PROJ_GATHER = 30
} nc16_zcpu_op_kind_t;

typedef struct nc16_zcpu_bo_desc {
  uint32_t bo_id;
  uint32_t alignment;           // 64 B (4096 B for NVMe O_DIRECT ring slots)
  uint64_t arena_offset;        // Disjoint virtual offset inside arena verifier
  uint64_t byte_size;           // Exact BO allocation size in bytes
  uint32_t is_pinned_nvme;      // 1 for <= 6 MiB io_uring O_DIRECT ubuf ring
  uint32_t first_use_node;      // First dispatch node touching this BO
  uint32_t last_use_node;       // Last dispatch node touching this BO
  char name[48];
} nc16_zcpu_bo_desc_t;

typedef struct nc16_zcpu_dispatch_node {
  uint32_t node_id;
  uint32_t block_idx;           // 0..43
  uint32_t op_kind;             // nc16_zcpu_op_kind_t
  uint32_t n_bindings;          // <= NC16_ZCPU_MAX_BINDINGS
  uint32_t bo_ids[NC16_ZCPU_MAX_BINDINGS];
  uint64_t bo_offs[NC16_ZCPU_MAX_BINDINGS];
  uint64_t bo_lens[NC16_ZCPU_MAX_BINDINGS];
  uint32_t bo_access[NC16_ZCPU_MAX_BINDINGS];  // 1=READ, 2=WRITE
  char kernel_name[64];
} nc16_zcpu_dispatch_node_t;

// Before/After CPU-touch accounting ledger proving cpu_compute_bytes == 0!
typedef struct nc16_zcpu_fwd_ledger {
  uint32_t n_tokens_real;
  uint32_t n_tokens_pad;
  uint32_t chunk_size;
  uint32_t n_chunks;
  uint32_t start_pos;

  // Baseline CPU byte traffic (from pre-zero-CPU v7 prefill child)
  uint64_t baseline_cpu_aux_bytes;
  uint64_t baseline_cpu_dense_pack_unpack_bytes;
  uint64_t baseline_cpu_gdp_bounce_bytes;
  uint64_t baseline_cpu_dsa_bounce_bytes;
  uint64_t baseline_cpu_moe_act_bytes;
  uint64_t baseline_cpu_total_compute_bytes;

  // Zero-CPU forward graph CPU byte traffic (MUST ALL BE 0!)
  uint64_t cpu_aux_bytes;
  uint64_t cpu_dense_pack_unpack_bytes;
  uint64_t cpu_gdp_bounce_bytes;
  uint64_t cpu_dsa_bounce_bytes;
  uint64_t cpu_moe_act_bytes;
  uint64_t cpu_compute_bytes;           // MUST ALWAYS BE 0

  // Control-plane / I/O counters (non-compute)
  uint64_t npu_dispatches_planned;
  uint64_t npu_dispatches_executed;
  uint64_t bo_to_bo_edges;
  uint64_t total_bo_arena_bytes;
  uint64_t nvme_ring_pinned_bytes;      // <= 6 MiB (RLIMIT_MEMLOCK safe)
  uint32_t alias_violations;            // MUST BE 0
  uint32_t alignment_violations;        // MUST BE 0
  uint32_t lifetime_violations;         // MUST BE 0
  uint32_t silent_cpu_fallbacks;        // MUST BE 0
} nc16_zcpu_fwd_ledger_t;

// Clean plug-in hook where sibling `nemochonk-npu-codec-vliw` attaches its
// NPU-resident HUF_PAIR / SHK2_4W / DWZ-48 weight-decode ELFs.
typedef int (*nc16_zcpu_dense_decode_fn)(
    void* user_ctx, void* xdna_ctx, const char* tensor_name,
    uint32_t n_tile_idx, uint32_t k_chunk_idx, void* dst_bo_ev,
    void* dst_bo_od, uint64_t* out_signal);

typedef int (*nc16_zcpu_moe_decode_fn)(
    void* user_ctx, void* xdna_ctx, uint32_t moe_idx, uint32_t expert_idx,
    void* nvme_ubuf_bo, uint64_t nvme_off, uint64_t nvme_len,
    void* dst_w1_bo, void* dst_w2_bo, uint64_t* out_signal);

typedef struct nc16_zcpu_weight_codec_hooks {
  void* user_ctx;
  const char* shk2_elf_path;      // e.g. runtime/build/npu_kernels/nc16_v7_shk2_dense_fast.xdna
  const char* dwz48_elf_path;     // e.g. runtime/build/npu_kernels/nc16_v7_dwz48_dense_fast.xdna
  const char* huf_w1_elf_path;    // e.g. runtime/build/npu_kernels/nc16_v7_huf_pair_w1_fast.xdna
  const char* huf_w2_elf_path;    // e.g. runtime/build/npu_kernels/nc16_v7_huf_pair_w2_fast.xdna
  nc16_zcpu_dense_decode_fn decode_dense_shk2;
  nc16_zcpu_dense_decode_fn decode_dense_dwz48;
  nc16_zcpu_moe_decode_fn decode_moe_huf_pair;
} nc16_zcpu_weight_codec_hooks_t;

typedef struct nc16_zcpu_fwd_plan nc16_zcpu_fwd_plan_t;

// Builds the complete 44-block / 72-sublayer zero-CPU forward graph and BO arena
// for any prompt length `n_tokens_real >= 1` and optional warm `start_pos`.
// Purely offline (0 device FDs opened). Automatically pads short prompts < 512
// to M=512 NPU tiles (0 silent CPU fallbacks).
nc16_zcpu_fwd_plan_t* nc16_zcpu_fwd_plan_create(uint32_t n_tokens_real,
                                                uint32_t start_pos,
                                                uint32_t preferred_chunk_size);
void nc16_zcpu_fwd_plan_destroy(nc16_zcpu_fwd_plan_t* plan);
const char* nc16_zcpu_fwd_last_error(void);

// Verifies BO alignment (64 B / 4096 B NVMe ring), disjoint arena ranges
// (0 scratch overlaps), read-before-write / no-aliasing per dispatch node,
// 16 GiB RAM budget compliance, and cpu_compute_bytes == 0.
// Returns 0 on pass, negative error code on any violation.
int nc16_zcpu_fwd_plan_verify(const nc16_zcpu_fwd_plan_t* plan,
                              nc16_zcpu_fwd_ledger_t* out_ledger);

// Queries BO table and dispatch graph nodes for unit tests & diagnostics.
uint32_t nc16_zcpu_fwd_plan_bo_count(const nc16_zcpu_fwd_plan_t* plan);
int nc16_zcpu_fwd_plan_get_bo(const nc16_zcpu_fwd_plan_t* plan, uint32_t idx,
                              nc16_zcpu_bo_desc_t* out_bo);
uint32_t nc16_zcpu_fwd_plan_node_count(const nc16_zcpu_fwd_plan_t* plan);
int nc16_zcpu_fwd_plan_get_node(const nc16_zcpu_fwd_plan_t* plan, uint32_t idx,
                                nc16_zcpu_dispatch_node_t* out_node);

// Computes the unique active expert IDs for one MoE layer from a router top-10
// output buffer [n_tokens, 128 B] (10 x (i32 expert_id, f32 weight) pairs).
// Returns the number of unique active experts written to out_expert_ids (sorted).
uint32_t nc16_zcpu_fwd_active_experts(const uint8_t* router_out,
                                      uint32_t n_tokens,
                                      uint32_t* out_expert_ids,
                                      uint32_t max_experts);

// Verifies that every `.xdna` ELF referenced by the 72-sublayer plan exists on
// disk inside `kernel_dir` (0 device opens). Returns 0 if all present, else
// negative count of missing ELFs and populates last_error().
int nc16_zcpu_fwd_verify_kernel_dir(const nc16_zcpu_fwd_plan_t* plan,
                                    const char* kernel_dir,
                                    uint32_t* out_unique_kernels,
                                    uint32_t* out_missing_kernels);

// Live per-phase execution timing & memory breakdown (real silicon telemetry).
typedef struct nc16_zcpu_live_timing {
  uint64_t total_wall_ns;
  uint64_t nvme_iouring_ns;
  uint64_t nvme_bytes_read;
  uint64_t nvme_reads;
  uint64_t codec_shk2_ns;
  uint64_t codec_dwz48_ns;
  uint64_t codec_huf_w1_ns;
  uint64_t codec_huf_w2_ns;
  uint64_t codec_dispatches;
  uint64_t dense_gemm_ns;
  uint64_t moe_gemm_ns;
  uint64_t gdp_ns;
  uint64_t dsa_ns;
  uint64_t aux_ns;
  uint64_t sync_overhead_ns;
  uint64_t peak_rss_kib;
  uint64_t swap_kib;
  uint64_t cpu_compute_bytes;  // MUST ALWAYS BE 0
  uint32_t vliw_codecs_loaded; // MUST BE 7 when live VLIW codec runtime active
  uint32_t reserved;
} nc16_zcpu_live_timing_t;

typedef struct nc16_zcpu_vliw_codec_ctx nc16_zcpu_vliw_codec_ctx_t;

// Opens the strict v7.nc16 O_DIRECT + io_uring + 7-ELF VLIW NPU codec runtime
// on an already-open xdna_ctx (NEVER opens /dev/kfd or /dev/dri).
// Loads ALL 7 VLIW codec ELFs (HUF_PAIR W1/W2, SHK2_4W K=768/1536/3072/4096,
// DWZ48) and hard-fails if any ELF is missing or archive is not v7.nc16.
nc16_zcpu_vliw_codec_ctx_t* nc16_zcpu_vliw_codec_open(
    const char* nc16_v7_path, const char* kernel_dir, const char* hal_so_path,
    void* xdna_ctx);
void nc16_zcpu_vliw_codec_close(nc16_zcpu_vliw_codec_ctx_t* cctx);
int nc16_zcpu_vliw_codec_fill_hooks(nc16_zcpu_vliw_codec_ctx_t* cctx,
                                    nc16_zcpu_weight_codec_hooks_t* out_hooks);
int nc16_zcpu_vliw_codec_get_timing(const nc16_zcpu_vliw_codec_ctx_t* cctx,
                                    nc16_zcpu_live_timing_t* out_timing);
int nc16_zcpu_vliw_codec_get_coalesce_stats(
    const nc16_zcpu_vliw_codec_ctx_t* cctx, uint64_t* out_active_experts,
    uint64_t* out_total_pairs, uint64_t* out_unique_experts,
    uint64_t* out_reads_saved);

// Live execution entry point with optional per-phase timing breakdown
// (if profile_sync != 0, checkpoints each op category to record exact ns).
int nc16_zcpu_fwd_execute_live_profiled(
    const nc16_zcpu_fwd_plan_t* plan, const char* kernel_dir,
    const char* hal_so_path, void* xdna_ctx,
    const nc16_zcpu_weight_codec_hooks_t* codec_hooks,
    const uint16_t* initial_embeds_bf16,
    float* out_final_streams_f32,
    float* out_gdp_state_f32,
    uint8_t* out_dsa_kv_fp8,
    nc16_zcpu_fwd_ledger_t* out_ledger,
    int profile_sync,
    nc16_zcpu_live_timing_t* out_timing);

// Live execution entry point (strictly called inside the FD-isolated NPU child
// with an already-open xdna:// HAL context; NEVER opens /dev/kfd!).
// Loads all required .xdna ELFs (hard-fails if any missing, 0 silent CPU
// fallbacks), allocates all disjoint XDNA BOs, binds codec_hooks for weight
// decode, executes the 72-sublayer BO-to-BO graph with auto_flush_inputs=0 on
// all NPU->NPU edges, and writes the final handoff tensors (final_streams_f32
// [3, 3072], gdp_state_f32 [32 * 247296], dsa_kv_fp8 [8, n_tokens_real, 512]).
int nc16_zcpu_fwd_execute_live(
    const nc16_zcpu_fwd_plan_t* plan, const char* kernel_dir,
    const char* hal_so_path, void* xdna_ctx,
    const nc16_zcpu_weight_codec_hooks_t* codec_hooks,
    const uint16_t* initial_embeds_bf16,
    float* out_final_streams_f32,
    float* out_gdp_state_f32,
    uint8_t* out_dsa_kv_fp8,
    nc16_zcpu_fwd_ledger_t* out_ledger);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // NC16_RUNTIME_NPU_ZERO_CPU_FWD_H_
