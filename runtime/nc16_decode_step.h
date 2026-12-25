// Copyright 2026 NemoChonk-16G Contributors
// Full C++ 72-sublayer decode token step for NemoChonk-Nano-95B-A7B (16 GiB).
//
// Eliminates all 4 decode bottlenecks:
//   1. Single C call per token (0 Python->ctypes per-layer round-trips, coalesced
//      command buffers, pipelined next-block router Step A).
//   2. Zero-copy O_DIRECT io_uring straight into imported host-backed GPU BO
//      slab pool (0 bounce memcpy).
//   3. Batched QD=10..64 io_uring_submit + io_uring_wait_cqe_nr overlapped with
//      hit experts + FULL GDP/DSA mixer + FULL shared experts on GPU!
//   4. Exact 2.08 ms Cauchy-Schwarz screened lm_head (nc16_lm_head_cs.loom)
//      with automatic 100% bit-exact full-GEMV fallback on overflow.

#ifndef NC16_RUNTIME_DECODE_STEP_H_
#define NC16_RUNTIME_DECODE_STEP_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Logical block types matching engine/config.py parse_layer_schedule().
enum nc16_block_type {
  NC16_BLOCK_MLP = 0,
  NC16_BLOCK_LINEAR_ATTN = 1,
  NC16_BLOCK_SHORTCUT_MOE_GDP = 2,
  NC16_BLOCK_SHORTCUT_MOE_ATTN = 3,
};

// Decode step output modes.
enum nc16_decode_mode {
  NC16_DECODE_NO_LOGITS = 0,      // Prefill / state advance only
  NC16_DECODE_GREEDY_CS = 1,      // Greedy argmax via lm_head_cs (exact top-1)
  NC16_DECODE_SHORTLIST_CS = 2,   // Return exact survivor shortlist via lm_head_cs
  NC16_DECODE_FULL_LOGITS = 3,    // Full exact output.weight GEMV into ws.logits
};

typedef struct nc16_buf_slice {
  uint64_t off;
  uint64_t len;
} nc16_buf_slice_t;

typedef struct nc16_dense_lin_desc {
  uint32_t n_out;
  uint32_t k_in;
  uint32_t codec;       // NC16_CODEC_BF16_TANS_W64 or NC16_CODEC_BF16_W2_ZSKIP
  uint32_t table_id;
  uint64_t s0_off;
  uint64_t s0_len;
  uint64_t s1_off;
  uint64_t s1_len;
  uint64_t s2_off;
  uint64_t s2_len;
} nc16_dense_lin_desc_t;

typedef struct nc16_gdp_state_offs {
  nc16_buf_slice_t s;
  nc16_buf_slice_t cv;
  nc16_buf_slice_t ck;
  nc16_buf_slice_t cq;
} nc16_gdp_state_offs_t;

typedef struct nc16_block_desc {
  int32_t block_idx;
  int32_t sub_idx;
  int32_t ltype;     // enum nc16_block_type
  int32_t gdp_idx;
  int32_t dsa_idx;
  int32_t moe_idx;
  int32_t mlp_idx;
  int32_t ablit_rank;
  nc16_buf_slice_t ablit_slice;

  // Dense MLP (ltype == NC16_BLOCK_MLP)
  nc16_buf_slice_t ffn_read_logit;
  nc16_buf_slice_t ffn_norm_w;
  nc16_buf_slice_t ffn_write_logit;
  nc16_buf_slice_t ffn_ret_logit;
  nc16_dense_lin_desc_t mlp_w1;
  nc16_dense_lin_desc_t mlp_w2;

  // Mixer common (GDP or DSA)
  nc16_buf_slice_t attn_read_logit;
  nc16_buf_slice_t attn_norm_w;
  nc16_buf_slice_t attn_write_logit;
  nc16_buf_slice_t attn_ret_logit;

  // GDP mixer
  nc16_dense_lin_desc_t gdp_wo_gate;
  nc16_dense_lin_desc_t gdp_wv;
  nc16_dense_lin_desc_t gdp_wk;
  nc16_dense_lin_desc_t gdp_wq;
  nc16_dense_lin_desc_t gdp_w_beta;
  nc16_dense_lin_desc_t gdp_w_decay;
  nc16_dense_lin_desc_t gdp_wo;
  nc16_buf_slice_t gdp_v_conv1d;
  nc16_buf_slice_t gdp_k_conv1d;
  nc16_buf_slice_t gdp_q_conv1d;
  nc16_buf_slice_t gdp_a_log;
  nc16_buf_slice_t gdp_dt_bias;
  nc16_buf_slice_t gdp_o_norm;

  // DSA mixer
  nc16_dense_lin_desc_t dsa_wq;
  nc16_dense_lin_desc_t dsa_wk;
  nc16_dense_lin_desc_t dsa_wv;
  nc16_dense_lin_desc_t dsa_wo;

  // Shortcut-MoE
  nc16_buf_slice_t moe_read_logit;
  nc16_buf_slice_t moe_pre_norm_w;
  nc16_buf_slice_t moe_router_biases;
  nc16_buf_slice_t moe_latent_norm_w;
  nc16_dense_lin_desc_t moe_gate;
  nc16_dense_lin_desc_t moe_down_proj;
  nc16_dense_lin_desc_t moe_up_proj;
  nc16_dense_lin_desc_t shared_w1;
  nc16_dense_lin_desc_t shared_w2;
} nc16_block_desc_t;

typedef struct nc16_decode_kernels {
  void* tans_bf16_gemv;
  void* tans_bf16_w2_zskip;
  void* tans_bf16_w2_zskip_combine;
  void* tans_mxfp4_w1_act;
  void* tans_mxfp4_w1_act_compact;
  void* tans_mxfp4_w2_zskip;
  void* tans_mxfp4_w2_raw_zskip;
  void* tans_mxfp4_w2_raw_compact;
  void* tans_mxfp4_w2_combine;
  void* read_streams_rmsnorm;
  void* write_streams;
  void* rmsnorm_f32;
  void* clamped_relu2;
  void* vec_add_f32;
  void* gdp_step;
  void* dsa_decode;
  void* dsa_kv_append_bf16;
  void* abliterate;
  void* lmh_cs_screen;
  void* lmh_cs_eval_tau;
  void* lmh_cs_collect;
  void* lmh_cs_tans_eval_ids;
} nc16_decode_kernels_t;

typedef struct nc16_ws_layout {
  nc16_buf_slice_t streams;
  nc16_buf_slice_t x_norm;
  nc16_buf_slice_t routed_in;
  nc16_buf_slice_t router_logits;
  nc16_buf_slice_t h_lat;
  nc16_buf_slice_t h_act;
  nc16_buf_slice_t chunk_cnt;
  nc16_buf_slice_t chunk_col;
  nc16_buf_slice_t chunk_val;
  nc16_buf_slice_t top_w;
  nc16_buf_slice_t w1_desc;
  nc16_buf_slice_t w2_desc;
  nc16_buf_slice_t slot_out;
  nc16_buf_slice_t routed_sum;
  nc16_buf_slice_t routed_norm;
  nc16_buf_slice_t routed_out;
  nc16_buf_slice_t shared_in;
  nc16_buf_slice_t shared_z;
  nc16_buf_slice_t shared_a;
  nc16_buf_slice_t shared_out;
  nc16_buf_slice_t mlp_z;
  nc16_buf_slice_t mlp_a;
  nc16_buf_slice_t zskip_partial;
  nc16_buf_slice_t upd;
  nc16_buf_slice_t gdp_gate;
  nc16_buf_slice_t gdp_v;
  nc16_buf_slice_t gdp_k;
  nc16_buf_slice_t gdp_q;
  nc16_buf_slice_t gdp_beta;
  nc16_buf_slice_t gdp_decay;
  nc16_buf_slice_t gdp_y;
  nc16_buf_slice_t dsa_q;
  nc16_buf_slice_t dsa_k;
  nc16_buf_slice_t dsa_v;
  nc16_buf_slice_t dsa_o;
  nc16_buf_slice_t dsa_k_ctx;
  nc16_buf_slice_t dsa_v_ctx;
  nc16_buf_slice_t logits;
  // Cauchy-Schwarz lm_head scratch (ub shares logits offset!)
  nc16_buf_slice_t cs_shard_ids;
  nc16_buf_slice_t cs_shard_q;
  nc16_buf_slice_t cs_shard_logits;
  nc16_buf_slice_t cs_tau;
  nc16_buf_slice_t cs_surv_cnt;
  nc16_buf_slice_t cs_overflow;
  nc16_buf_slice_t cs_surv_ids;
  nc16_buf_slice_t cs_surv_logits;
} nc16_ws_layout_t;

typedef struct nc16_expert_toc_entry {
  uint64_t file_offset;
  uint32_t slab_bytes;
  uint16_t moe_idx;
  uint16_t expert_idx;
} nc16_expert_toc_entry_t;

typedef struct nc16_decode_init {
  // Borrowed runtime handles
  void* hal;
  void* uring;
  void* cache;
  void* rls;
  void* kv_pager;

  // Unified HAL buffer handles & persistent host pointers
  void* dense_buf;
  void* dense_host_ptr;
  void* param_f32_buf;
  void* param_f32_host_ptr;
  void* slab_pool_buf;
  void* slab_pool_host_ptr;
  void* ws_buf;
  void* ws_host_ptr;
  void* gdp_state_buf;
  void* dsa_hot_kv_buf;      // [8][2][max_hot_kv_tokens][256] f32 (K then V per layer)
  void* dsa_hot_kv_host_ptr;
  void* ablit_buf;

  // Slab pool configuration
  uint64_t slab_slot_bytes;
  uint32_t slab_num_slots;
  int32_t slab_direct_io_safe;

  // Embedding table metadata (O_DIRECT 0-RAM lookup)
  uint64_t embed_offset;
  uint32_t embed_rows;
  uint32_t embed_cols;
  uint32_t embed_row_stride;

  // Model & runtime constants
  uint32_t dim;
  uint32_t vocab_size;
  uint32_t n_moe_layers;
  uint32_t n_experts;
  uint32_t topk;
  uint32_t expert_latent_dim;
  uint32_t shared_hidden_dim;
  uint32_t dense_ffn_dim;
  uint32_t n_dsa_layers;
  uint32_t dsa_topk;
  uint32_t max_hot_kv_tokens;
  uint32_t cs_max_surv;
  uint32_t cs_n_shards;
  float rms_eps;
  float clamp_relu2;
  float route_scale;

  // Constant param_f32 slices
  nc16_buf_slice_t kvalues_mxfp4;
  nc16_buf_slice_t slot_id_zero;

  // Abliteration parameters
  float ablit_alpha;
  float ablit_tau;
  int32_t ablit_norm_preserve;

  // LUT table offsets inside dense_buf (indexed by table_id < 128)
  uint64_t lut_offs[128];
  uint8_t lut_valid[128];

  // GDP per-layer state offsets (32 layers)
  nc16_gdp_state_offs_t gdp_offs[32];

  // Kernels & workspace layout
  nc16_decode_kernels_t kernels;
  nc16_ws_layout_t ws;

  // 44-block schedule
  const nc16_block_desc_t* blocks;
  uint32_t n_blocks;

  // 14,336 expert TOC entries
  const nc16_expert_toc_entry_t* expert_toc;
  uint32_t n_expert_items;

  // Final readout & output.weight
  nc16_buf_slice_t final_read_logit;
  nc16_buf_slice_t final_norm_w;
  nc16_dense_lin_desc_t output_weight;
  uint32_t output_weight_crc32;
} nc16_decode_init_t;

typedef struct nc16_decode_perf_stats {
  uint64_t tokens_stepped;
  uint64_t total_us;
  uint64_t embed_us;
  uint64_t cpu_route_us;
  uint64_t uring_wait_us;
  uint64_t gpu_wait_us;
  uint64_t lmh_us;
  uint64_t gpu_submits;
  uint64_t gpu_waits;
  uint64_t zero_copy_slab_reads;
  uint64_t bounce_slab_reads;
  uint64_t cs_lmh_hits;
  uint64_t cs_lmh_fallbacks;
  uint64_t cs_total_survivors;
} nc16_decode_perf_stats_t;

const char* nc16_decode_last_error(void);

void* nc16_decode_ctx_create(const nc16_decode_init_t* init);
void nc16_decode_ctx_destroy(void* ctx);

// Loads or builds the exact Q4_G128 Cauchy-Schwarz lm_head index (397 MiB) into
// cs_buf (allocated by caller on HAL) directly from output.weight tANS streams
// in dense_buf, optionally caching to disk at cache_path.
int nc16_decode_init_lm_head_cs(void* ctx, void* cs_buf_handle,
                                void* cs_host_ptr, uint64_t cs_bytes,
                                const char* cache_path);

// Resets sequence-level transient state (keeps expert slab cache warm!).
void nc16_decode_reset_state(void* ctx);

// Executes ONE single block (for single-layer parity tests vs PyTorch ref).
int nc16_decode_run_block(void* ctx, int32_t block_idx, int32_t token_pos,
                          int32_t abliterate);

// Executes ONE full 72-sublayer token decode step in C++!
int nc16_decode_step_token(void* ctx, int32_t token_id, int32_t token_pos,
                           int32_t abliterate, int32_t mode, float cs_margin,
                           int32_t* out_token_id,
                           int32_t* out_used_full_logits,
                           int32_t* out_surv_cnt, int32_t* out_surv_ids,
                           float* out_surv_logits, int32_t max_surv_out);

void nc16_decode_get_perf_stats(void* ctx, nc16_decode_perf_stats_t* out_stats);
void nc16_decode_reset_perf_stats(void* ctx);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // NC16_RUNTIME_DECODE_STEP_H_
