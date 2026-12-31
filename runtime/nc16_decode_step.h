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

// NCAB v2 (CG-NPA-RMD) wire format + CPU reference (single source of truth
// for the v2 binary layout shared with engine/ncab_v2.py and
// scripts/extract_abliterate.py).
#include "ncab_v2.h"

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

// Maximum shared tANS LUTs (matches NC16_MAX_TABLES in include/nc16_format.h).
#define NC16_DECODE_MAX_TABLES 192U
#define NC16_VERIFY_MAX_K 16U

typedef struct nc16_buf_slice {
  uint64_t off;
  uint64_t len;
} nc16_buf_slice_t;

typedef struct nc16_dense_lin_desc {
  uint32_t n_out;
  uint32_t k_in;
  uint32_t codec;       // NC16_CODEC_BF16_TANS_W64, W2_ZSKIP, or SHIFT_K2 (v5)
  uint32_t table_id;
  uint16_t flags;       // v5: shift_mode in [1:0], SORTED in [2]
  uint16_t reserved0;   // v5: scalar shift when SHIFT_CONST
  uint32_t pad0;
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

  // NCAB v2 (CG-NPA-RMD) per-block steering params (appended after all v1
  // fields so every pre-existing offset is unchanged). Valid when
  // ablit_v2 != 0; wire layout mirrors runtime/ncab_v2.h
  // (ncab_v2_block_desc_t, 128 B) and engine/ncab_v2.py.
  nc16_buf_slice_t ablit_det_slice;     // D_det[2, dim] bf16 (d_ref, d_harm)
  nc16_buf_slice_t ablit_basis_slice;   // U[3, rank, dim] bf16
  nc16_buf_slice_t ablit_anchor_slice;  // b_anchor[3, 4] f32 (48 B)
  float ablit_tau_ref;                  // per-block refusal cosine threshold
  float ablit_tau_harm;                 // per-block harm guard threshold
  float ablit_alpha_v2;                 // per-block steering scale
  float ablit_ramp;                     // soft ramp width (0.0 = hard step)
  float ablit_read_w[3];                // sigmoid(next_block.read_logit)
  int32_t ablit_norm_preserve_v2;       // exact L2 norm preservation
  int32_t ablit_v2;                     // 1 when the v2 fields above are valid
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
  void* vec_add_write_streams;
  void* gdp_step;
  void* dsa_decode;
  void* dsa_kv_append_bf16;
  void* abliterate;
  void* lmh_cs_screen;
  void* lmh_cs_eval_tau;
  void* lmh_cs_collect;
  void* lmh_cs_tans_eval_ids;
  // NC16-v5 kernels (nc16_tans_v5.hsaco, optional when v3)
  void* tans_bf16_v5;
  void* tans_bf16_v5_w64;
  void* tans_bf16_v5_build_ksplit;
  void* tans_bf16_v5_ksplit;
  void* tans_bf16_v5_ksplit_combine;
  void* tans_e8m0_v5_decode;
  void* tans_e8m0_v5_decode_batch;
  void* tans_mxfp4_v5_w1;
  void* tans_mxfp4_v5_w1_batch;
  void* tans_mxfp4_v5_w2_zskip;
  void* tans_mxfp4_v5_w2_zskip_batch;
  void* tans_mxfp4_v5_w2_rm;
  void* tans_mxfp4_v5_w2_combine;
  void* tans_mxfp4_v5_w2_combine_rmsnorm;
  // Zero-duplicate progressive Penumbra lm_head kernels (nc16_penumbra_lmhead.hsaco)
  void* pen_screen;
  void* pen_screen_w;
  void* pen_eval_tau;
  void* pen_collect;
  void* pen_eval_ids;
  void* pen_fallback_scan;
  void* pen_argmax;
  // Batched K=4/8/16 GPU verify kernels (nc16_verify_k.hsaco / nc16_verify_k_v5.hsaco)
  void* vk_bf16_k4;
  void* vk_bf16_k8;
  void* vk_bf16_k16;
  void* vk_bf16_w2_zskip_k4;
  void* vk_bf16_w2_zskip_k8;
  void* vk_mxfp4_w1;
  void* vk_mxfp4_w2_raw;
  void* vk_lmh_screen_k4;
  void* vk_lmh_screen_k8;
  void* vk_lmh_screen_k16;
  void* vk_lmh_eval_tau;
  void* vk_lmh_collect_union;
  void* vk_lmh_tans_eval_union;
  void* vk_bf16_v5_k4;
  void* vk_bf16_v5_k8;
  void* vk_bf16_v5_k16;
  void* vk_bf16_v5_ksplit_k4;
  void* vk_bf16_v5_ksplit_k8;
  void* vk_bf16_v5_ksplit_k16;
  void* vk_mxfp4_v5_w1;
  void* vk_mxfp4_v5_w1_batch;
  void* vk_mxfp4_v5_w2_zskip;
  void* vk_mxfp4_v5_w2_zskip_batch;
  // K=1 megakernels (nc16_k1_dense.hsaco + nc16_k1_moe_mix.hsaco, v5 K=1 fast path)
  void* k1_bf16_cr;
  void* k1_bf16_multi;
  void* k1_bf16_multi_ks;
  void* k1_bf16_ksplit;
  void* k1_ksplit_combine;
  void* k1_bf16_w2_zskip;
  void* k1_e8m0_batch;
  void* k1_mxfp4_w1_batch;
  void* k1_mxfp4_w2_zskip_batch;
  void* k1_w2_combine_rmsnorm;
  void* k1_hc_read_norm;
  void* k1_gdp_step_fast;
  void* k1_gdp_step_fast_gated;
  void* k1_gpu_route_top10;
  void* k1_dsa_decode_coop;
  void* dsa_kv_append_bf16_dyn;
  void* k1_dsa_decode_coop_dyn;
  void* sfc_bf16_shk2_gemv;
  // v6 native codecs (in-file, no sidecar): SHK2_4W / HUF_PAIR / DWZ-48
  void* sfc_mx4_huf_pair_w1;
  void* sfc_mx4_huf_pair_w2_zskip;
  void* sfc_mx4_huf_pair_w2_rm;
  void* nc16_dwz48_w2_zskip;
  // v6 zero-sync w2 scale transpose (nc16_sfc_mxfp4.hsaco; appended so all
  // prior kernel offsets are unchanged).
  void* nc16_v6_transpose_w2_scales;
  // 0-FLOP tap capture (NC16_TAP_CAPTURE): bit-exact f32 copy ws.x_norm -> slot
  // (appended after the v6 kernels so all prior kernel offsets are unchanged).
  void* tap_copy;
  // NCAB v2 (CG-NPA-RMD) wave32 steering kernel (nc16_abliterate_v2.hsaco,
  // optional; NULL when only legacy v1 vectors are loaded). Appended last so
  // all prior kernel offsets are unchanged.
  void* abliterate_v2;
  // v6 1-CB megakernels (SHK2_4W multi/ksplit + batched HUF_PAIR w1/w2_zskip).
  // Appended last so all prior kernel offsets are unchanged.
  void* v6_shk2_multi;
  void* v6_shk2_ksplit;
  void* k1_huf_pair_w1_batch;
  void* k1_huf_pair_w2_zskip_batch;
  // v7 wave32 b128 wide-bitstream kernels (nc16_v7_wide_bitstream.hsaco,
  // docs/V7_WIDE_BITSTREAM_ABI.md). Appended last so all prior kernel
  // offsets are unchanged. Auto-selected when archive version == 7 with
  // env override NC16_V7_WIDE=0/1 (see DecodeContext::v7_wide_active()).
  void* v7_shk2_multi_b128;
  void* v7_shk2_ksplit_b128;
  void* v7_huf_pair_w1_b128;
  void* v7_huf_pair_w2_zskip_b128;
  void* v7_shk2_verify_k4_b128;
  void* v7_shk2_verify_k8_b128;
  void* v7_shk2_verify_k16_b128;
  // v6 1x-weight-read batched verify-K kernels (nc16_verify_k_v6.hsaco).
  void* vk_v6_shk2_k4;
  void* vk_v6_shk2_k8;
  void* vk_v6_shk2_k16;
  void* vk_v6_dwz48_w2_zskip;
  void* vk_v6_huf_pair_w1_batch;
  void* vk_v6_huf_pair_w2_zskip_batch;
  // v6 high-bandwidth pair96 SHK2 multi/ksplit, weighted Penumbra, batched
  // micro-ops, and 1-CB GPU router/bucketer (nc16_verify_k_v6.hsaco).
  void* vk_v6_shk2_multi_k4;
  void* vk_v6_shk2_multi_k8;
  void* vk_v6_shk2_multi_k16;
  void* vk_v6_shk2_ksplit_k4;
  void* vk_v6_shk2_ksplit_k8;
  void* vk_v6_shk2_ksplit_k16;
  void* vk_v6_pen_screen_w_k4;
  void* vk_v6_pen_screen_w_k8;
  void* vk_v6_pen_screen_w_k16;
  void* vk_v6_ksplit_combine;
  void* vk_v6_hc_read_norm;
  void* vk_v6_w2_combine_rmsnorm;
  void* vk_v6_vec_add_write_streams;
  void* vk_v6_write_streams;
  void* vk_v6_gpu_route_bucket;
  void* vk_v6_dwz48_vk_fast;
  void* vk_v6_dwz48_vk8;
  void* vk_v6_dwz48_vk4;
  void* vk_v6_gdp_step;
  void* vk_v6_copy_vec4;
  void* vk_v6_transpose_x;
  // v7 persistent work-stealing + fused last-arriving split-K combine (appended last).
  void* v7_shk2_ksplit_fused_b128;
  // v7 b128 batched multi/ksplit/W1 verify-K kernels (appended last so all
  // prior kernel offsets are unchanged).
  void* v7_shk2_multi_vk4_b128;
  void* v7_shk2_multi_vk8_b128;
  void* v7_shk2_multi_vk16_b128;
  void* v7_shk2_ksplit_vk4_b128;
  void* v7_shk2_ksplit_vk8_b128;
  void* v7_shk2_ksplit_vk16_b128;
  void* v7_huf_pair_w1_vk_b128;
  void* v7_huf_pair_w2_zskip_g16_b128;
  // v7 verify-K persistent megakernel fusions (appended last for ABI stability).
  void* v7_shk2_ksplit_fused_vk4_b128;
  void* v7_shk2_ksplit_fused_vk8_b128;
  void* v7_shk2_ksplit_fused_vk16_b128;
  void* vk_hc_read_norm_dual;
  void* vk_hc_read_norm_xt;
  void* vk_w2_combine_rmsnorm_xt;
  void* vk_gdp_step_xt;
  void* vk_dsa_kv_append;
  void* vk_dsa_decode_causal;
  // K=1 dual independent read-streams+RMSNorm (moe_pre_norm || attn_norm).
  void* k1_hc_read_norm_dual;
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
  // NC16-v5 MoE decoded scales & alive index scratch (~2.1 MiB)
  nc16_buf_slice_t v5_sc_desc;
  nc16_buf_slice_t v5_w1_scales;
  nc16_buf_slice_t v5_w2_scales;
  nc16_buf_slice_t v5_alive_idx;
  // Penumbra lm_head scratch (zero-dup Phase B fallback & argmax)
  nc16_buf_slice_t pen_fb_ids;
  nc16_buf_slice_t pen_fb_logits;
  nc16_buf_slice_t pen_out_id;
  nc16_buf_slice_t pen_out_logit;
  nc16_buf_slice_t pen_full_ids;
  nc16_buf_slice_t pen_full_cnt;
  // K=1 megakernel workspace slices (~1.8 MiB total inside ws_buf)
  nc16_buf_slice_t k1_ks_partial;
  nc16_buf_slice_t k1_ks_partial2;
  nc16_buf_slice_t k1_ks_partial3;
  nc16_buf_slice_t k1_spec_routed_in;
  nc16_buf_slice_t k1_spec_router_logits;
  nc16_buf_slice_t k1_gdp_multi_y;
  nc16_buf_slice_t k1_dsa_multi_y;
  nc16_buf_slice_t k1_dsa_po;
  nc16_buf_slice_t k1_dsa_ml;
  nc16_buf_slice_t k1_dsa_done;
  nc16_buf_slice_t k1_e8_desc;
  nc16_buf_slice_t k1_w1_desc;
  nc16_buf_slice_t k1_w2_desc;
  // v6 HUF_PAIR MoE staging (appended: all prior offsets unchanged).
  // v6_top_ids/v6_top_w: compacted [subset] i32/f32 staged per dispatch base.
  // v6_huf_desc: exp_desc bank indexed by GLOBAL expert id, n_experts*8 i32.
  // v6_w2_xpose: transposed w2 scales [128][768] i8 per physical slot (zskip).
  // v6_alive_idx: alive column indices u16 per physical slot (+pad for the
  //               w2_rm main-loop aligned u32 over-read, <= 18 B past end).
  nc16_buf_slice_t v6_top_ids;
  nc16_buf_slice_t v6_top_w;
  nc16_buf_slice_t v6_huf_desc;
  nc16_buf_slice_t v6_w2_xpose;
  nc16_buf_slice_t v6_alive_idx;
  // v6_huf_desc_w2: second exp_desc bank, one row per global expert id, used by
  // the w2 dispatches ONLY. the bank is host-staged before the whole token
  // command buffer is submitted, so a single shared row per expert would let
  // the w2 staging overwrite the w1 desc before the w1 kernel reads it.
  nc16_buf_slice_t v6_huf_desc_w2;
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
  void* suffix_trie;         // Optional nc16::SuffixTrie* for Stage-2 mid-layer truncation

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
  void* gdp_state_host_ptr;  // Host pointer to gdp_state_buf (for exact verify rollback)
  uint64_t gdp_state_bytes;  // Total bytes of gdp_state_buf
  void* dsa_hot_kv_buf;      // [8][2][max_hot_kv_tokens][256] f32 (K then V per layer)
  void* dsa_hot_kv_host_ptr;
  void* ablit_buf;
  void* vk_ws_buf;           // Optional Verify-K workspace buffer (NULL when pure K=1)
  void* vk_ws_host_ptr;
  uint64_t vk_ws_bytes;
  uint32_t vk_max_k;         // Max K for batched verify (0 when pure K=1, up to 16)
  uint32_t archive_version;  // 2, 3, 5, 6, or 7 (auto-detected from .nc16 header)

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

  // LUT table offsets inside dense_buf (indexed by table_id < 192)
  uint64_t lut_offs[NC16_DECODE_MAX_TABLES];
  uint8_t lut_valid[NC16_DECODE_MAX_TABLES];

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

  // K=1 megakernel + multi-class slab pool + cross-layer SpecPrefetch options
  uint64_t dense_buf_bytes;
  uint64_t slab_pool_bytes;
  int32_t enable_k1_megakernels;
  int32_t enable_spec_prefetch;
  uint32_t spec_prefetch_max_per_layer;
  float spec_prefetch_min_score;
  // Optional 3-class slab pool (if slab_class_counts[0] > 0, overrides uniform slab_slot_bytes)
  uint32_t slab_class_counts[3];
  uint32_t slab_class_cache_caps[3];
  uint64_t slab_class_slot_bytes[3];
  // 0-FLOP tap capture (NC16_TAP_CAPTURE=1): when != 0, the decode step copies
  // ws.x_norm at sublayers {5,21,39,57} + final readout (72) into a persistent
  // [5][3072] f32 area at the tail of k1_aux_buf, plus per-token meta.
  // Requires kernels.tap_copy. Default 0 = bit-identical behavior, zero extra
  // dispatches.
  int32_t tap_capture_enabled;
  // #1035 packed slab arena (feat/v7-runtime-plumb): when slab_packed_arena
  // != 0 the DecodeContext manages slab_pool_bytes with a variable-size
  // page-granular PackedSlabArena (granularity = slab_arena_granularity,
  // 512 B for v7 / 4096 B for v6) instead of fixed worst-case slots.
  // Default 0 = legacy fixed-slot behavior, bit-identical.
  int32_t slab_packed_arena;
  uint32_t slab_arena_granularity;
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
  uint64_t penumbra_lmh_hits;
  uint64_t penumbra_lmh_fallbacks;
  uint64_t verify_k_calls;
  uint64_t verify_k_tokens_eval;
  uint64_t verify_k_tokens_accepted;
  uint64_t verify_k_mid_truncations;
  uint64_t verify_k_gdp_rollbacks;
  uint64_t verify_k_dsa_rollbacks;
  uint64_t verify_k_expert_requests;
  uint64_t verify_k_unique_experts;
  uint64_t verify_k_unique_cold_misses;
  uint64_t verify_k_unbatched_cold_misses;
  uint64_t verify_k_hopt_prefetches;
  uint64_t spec_prefetch_issued;
  uint64_t spec_prefetch_hits_ready;
  uint64_t spec_prefetch_hits_inflight;
  uint64_t spec_prefetch_wasted;
  // #1091: intra-CB fusion visibility. gpu_submits counts CB submissions and
  // structurally cannot see dispatch/barrier fusion recorded inside a single
  // CB (the verify-K megakernel fusion lives inside the 1-CB verify-K path).
  // gpu_dispatches/gpu_barriers count recorded dispatches at the
  // DecodeContext::Dispatch choke point (barrier_after != 0 counts as one
  // barrier); vk_megakernel_blocks counts blocks that actually took the
  // megakernel path, so a live gate can prove activation instead of silently
  // falling back when a fused kernel handle failed to load.
  uint64_t gpu_dispatches;
  uint64_t gpu_barriers;
  uint64_t vk_megakernel_blocks;
} nc16_decode_perf_stats_t;

const char* nc16_decode_last_error(void);

// Ensures a zero-duplicate progressive Penumbra .penumbra file exists for the
// given .nc16 (v3 or v5) archive by decoding output.weight on CPU (peak ~2.6 GiB)
// and packing via PenumbraLmHead::PackFromBf16 if not already cached on disk.
// Writes exact required unified HAL buffer bytes to *out_total_hal_bytes.
int nc16_penumbra_ensure_file_from_nc16(const char* nc16_path,
                                        const char* penumbra_path,
                                        uint32_t expected_crc32,
                                        uint64_t* out_total_hal_bytes);

// Returns exact byte requirement for Verify-K workspace buffer for `max_k` (<= 16).
uint64_t nc16_decode_verify_k_ws_bytes(uint32_t max_k, uint32_t vocab_size);
uint64_t nc16_decode_verify_k_ws_bytes_for_version(uint32_t archive_version,
                                                   uint32_t max_k,
                                                   uint32_t vocab_size);

void* nc16_decode_ctx_create(const nc16_decode_init_t* init);
void nc16_decode_ctx_destroy(void* ctx);

// Loads or builds the legacy Q4_G128 Cauchy-Schwarz lm_head index (397 MiB) into
// cs_buf (allocated by caller on HAL) directly from output.weight tANS streams
// in dense_buf, optionally caching to disk at cache_path.
int nc16_decode_init_lm_head_cs(void* ctx, void* cs_buf_handle,
                                void* cs_host_ptr, uint64_t cs_bytes,
                                const char* cache_path);

// Streams a zero-duplicate progressive Penumbra lm_head file (.penumbra)
// straight into unified HAL buffer pen_buf_handle (Phase A + Phase B, ~1.057 GiB,
// freeing +366.3 MiB RAM when output.weight is excluded from dense_buf!).
int nc16_decode_init_penumbra_lm_head(void* ctx, void* pen_buf_handle,
                                      void* pen_host_ptr, uint64_t pen_bytes,
                                      const char* penumbra_path);

// Estimates K=1 megakernel auxiliary bytes (K-split checkpoints + multi tdesc ~8 MiB)
// and (when nc16_path != NULL) repacked 3-strip K-major ZSKIP w2 bytes (all 32 w2 tensors).
int nc16_decode_estimate_k1_bytes(void* ctx, const char* nc16_path,
                                  uint64_t* out_aux_bytes,
                                  uint64_t* out_zskip_bytes);

// Initializes K=1 static K-split checkpoints & multi-tensor descriptors in k1_aux_buf,
// and (when k1_zskip_buf != NULL && nc16_path != NULL) repacks all 32 SHIFT_COL w2 tensors
// in parallel from nc16_path directly into k1_zskip_buf (saving dense_buf RAM!).
int nc16_decode_init_k1_fast_path(void* ctx, void* k1_aux_buf,
                                  void* k1_aux_host, uint64_t k1_aux_bytes,
                                  void* k1_zskip_buf, void* k1_zskip_host,
                                  uint64_t k1_zskip_bytes,
                                  const char* nc16_path);

// Standalone helper: computes exact required HAL bytes for the 32 repacked w2 tensors
// (and caches them on disk at zskip_cache_path if provided) BEFORE dense_buf allocation!
int nc16_k1_ensure_zskip_file_from_nc16(const char* nc16_path,
                                        const char* zskip_cache_path,
                                        uint64_t* out_total_hal_bytes);

// Standalone helper: packs 32 stacked GDP in_proj + 4 dense_w1 + 28 shared_w1
// into SHK2_4W sidecar (.k1shk2) BEFORE dense_buf allocation (saves ~16 MiB RAM!).
int nc16_k1_ensure_shk2_file_from_nc16(const char* nc16_path,
                                       const char* shk2_cache_path,
                                       uint64_t* out_total_hal_bytes);

// Streams validated .k1shk2 payload directly into k1_shk2_buf and binds all 64 descriptors.
int nc16_decode_init_k1_shk2(void* ctx, void* k1_shk2_buf, void* k1_shk2_host,
                             uint64_t k1_shk2_bytes,
                             const char* shk2_cache_path);

// Resets sequence-level transient state (keeps expert slab cache warm!).
void nc16_decode_reset_state(void* ctx);

// Executes ONE single block (for single-layer parity tests vs PyTorch ref).
// `abliterate` is the per-request steer_mode: 0=OFF, 1=FALSE_REFUSAL_ONLY
// (NCAB v2 harm-guarded gate), 2=FULL_SUPPRESS (v2 gate without harm guard).
// Legacy 0/1 callers keep their exact meaning; legacy v1 vector files treat
// any nonzero value as "enabled".
int nc16_decode_run_block(void* ctx, int32_t block_idx, int32_t token_pos,
                          int32_t abliterate);

// NC16_VK_BISECT debug APIs (tests only): block-by-block K=1 driver used to
// diff the K=1 step_token path against the batched verify_k path.
// nc16_decode_debug_load_embed replicates step_token's embedding broadcast
// into ws.streams without running any block; nc16_decode_debug_dump_ws dumps
// token-0 ws slices to $NC16_VK_BISECT/<tag>_<slice>.bin;
// nc16_decode_debug_final_readout runs the K=1 final readout + lm_head on the
// current ws state and returns the greedy token id.
int nc16_decode_debug_load_embed(void* ctx, int32_t token_id);
int nc16_decode_debug_dump_ws(void* ctx, const char* tag);
int nc16_decode_debug_final_readout(void* ctx, int32_t mode, float cs_margin,
                                    int32_t* out_token_id);

// Executes ONE full 72-sublayer token decode step in C++!
// `abliterate` = steer_mode (0=OFF, 1=FALSE_REFUSAL_ONLY, 2=FULL_SUPPRESS).
int nc16_decode_step_token(void* ctx, int32_t token_id, int32_t token_pos,
                           int32_t abliterate, int32_t mode, float cs_margin,
                           int32_t* out_token_id,
                           int32_t* out_used_full_logits,
                           int32_t* out_surv_cnt, int32_t* out_surv_ids,
                           float* out_surv_logits, int32_t max_surv_out);

// Executes ONE batched K-token (K in 2..vk_max_k) bit-exact 72-sublayer GPU
// verification step (for --suffix-spec, using #884 verify_k / #893 v5 / #896
// Penumbra kernels + optional #878 Stage-2 mid-layer causal prefix truncation).
// `abliterate` = steer_mode (0=OFF, 1=FALSE_REFUSAL_ONLY, 2=FULL_SUPPRESS).
// Must be followed by nc16_decode_verify_commit(n_accepted_inputs, token_pos_start)!
int nc16_decode_verify_k(void* ctx, const int32_t* token_ids, uint32_t k_tokens,
                         int32_t token_pos_start, int32_t abliterate,
                         int32_t mode, float cs_margin, uint32_t match_len,
                         uint32_t* out_k_executed, int32_t* out_argmax_ids,
                         float* out_argmax_logits,
                         int32_t* out_used_full_logits);

// Extended Verify-K accepting optional per-position cumulative path_probs[k_tokens]
// for OmniSuffix-2026 Cumulative SpecFit + HybridSpec mid-layer truncation.
int nc16_decode_verify_k_ex(void* ctx, const int32_t* token_ids,
                            uint32_t k_tokens, int32_t token_pos_start,
                            int32_t abliterate, int32_t mode, float cs_margin,
                            uint32_t match_len, const float* path_probs,
                            uint32_t* out_k_executed, int32_t* out_argmax_ids,
                            float* out_argmax_logits,
                            int32_t* out_used_full_logits);

// Commits the first `n_accepted_inputs` (1..k_executed) tokens from the last
// nc16_decode_verify_k call: commits DSA KV & RLS observations and performs
// exact 0.0-ULP GDP state rollback + 8-layer DSA hot-KV rollback.
int nc16_decode_verify_commit(void* ctx, uint32_t n_accepted_inputs,
                              int32_t token_pos_start);

// Abandons a stale H1c verify window (call on exception paths between
// nc16_decode_verify_k and nc16_decode_verify_commit). No-op when no window
// is active. Returns 0 on success.
int nc16_decode_verify_abort(void* ctx);

// #1018 Crystal-Ball live hot-loop hooks: UringPriorityQueue draft staging,
// epoch reject-cancel / commit, and OmniSuffix horizon-token prefetch.
int nc16_decode_stage_crystalball_prefetch(void* ctx, const int32_t* layers,
                                           const int32_t* experts,
                                           const float* probs,
                                           const int32_t* modes, uint32_t n,
                                           uint32_t epoch);
int nc16_decode_pump_crystalball_prefetch(void* ctx, uint32_t max_layer,
                                          uint32_t max_submit);
int nc16_decode_get_resident_bitmap(void* ctx, uint64_t* out_words,
                                    uint32_t n_words);
int nc16_decode_cancel_crystalball_epoch(void* ctx, uint32_t min_epoch);
int nc16_decode_commit_crystalball_epoch(void* ctx, uint32_t valid_epoch);
// End-to-end eviction guidance: `scores` is [n_moe_layers * n_experts] float32
// in layer-major expert layout (Crystal-Ball p_need). nullptr clears guidance.
int nc16_decode_set_eviction_guidance(void* ctx, const float* scores,
                                      uint32_t n_scores);
// Live K=1 Crystal-Ball input: copies the exact post-RMSNorm final readout
// h_t[dim] that the GPU materialized in ws.x_norm during this step (the same
// buffer the #1018 trace tap copies for training data, i.e. the exact
// CrystalBall training input space). Returns 0 on success, 1 when the decode
// path is fully cache-warm (consec_zero_miss_layers >= 28, no SSD pressure,
// skip prediction), <0 on error. Only valid after a step run with
// mode != NC16_DECODE_NO_LOGITS.
int nc16_decode_read_final_h_f32(void* ctx, float* out_h, uint32_t n_dim);
int nc16_decode_set_horizon_tokens(void* ctx, const int32_t* tokens,
                                   uint32_t n);

// Projects [k_tokens, 3072] BF16 hidden states (e.g. rows 1..k from XDNA2
// nc16_tlwu_daemon return_hidden=True) through the GPU Penumbra / LM-head
// into exact argmax draft token IDs (and optional argmax logits).
// Mutates only vk.x_norm, vk.mlp_z, and vk.lmh_* scratch slices; safe to call
// on the GPU thread between verify_k / verify_commit steps.
int nc16_decode_project_lm_head_bf16(void* ctx,
                                     const uint16_t* hidden_bf16,
                                     uint32_t k_tokens,
                                     float cs_margin,
                                     int32_t* out_argmax_ids,
                                     float* out_argmax_logits);

// Boot order_table preloader + prefill-histogram warm seeding (#1060
// follow-up): sequentially loads the given expert item ids into FREE slab-pool
// slots (logical cache admission + synchronous O_DIRECT read straight into the
// slot + GPU descriptor publish). Fills existing pool slots only (zero extra
// RAM above the allocated pool); stops cleanly when the free list is
// exhausted. out_loaded receives the number of items now resident.
// Returns 0 on success, -1 on error.
int nc16_decode_preload_experts(void* ctx, const int32_t* item_ids,
                                uint32_t n_ids, uint32_t* out_loaded);

// Reads (and optionally resets) the host-side router activation histogram
// accumulated under NC16_WARM_SEED (default 1). out_counts receives
// min(max_counts, n_moe_layers*n_experts) u32 per-expert activation counts;
// out_tokens (optional) receives the number of tokens accumulated.
// Returns the count copied, or -1 when the histogram is disabled.
int nc16_decode_read_router_hist(void* ctx, uint32_t* out_counts,
                                 uint32_t max_counts, uint64_t* out_tokens,
                                 int reset);

// Opt-in hook: attaches an external nc16::GdpSpecRing* to manage S_pre anchor
// snapshots and O(1) commit/rollback telemetry during verify_k / verify_commit
// (pass NULL to detach; existing verify_k path remains 100% unchanged).
int nc16_decode_attach_gdp_spec_ring(void* ctx, void* gdp_spec_ring);

// 0-FLOP tap capture readback (NC16_TAP_CAPTURE=1 only).
// Copies the last token's captured taps out of the persistent host-mapped
// capture area (tail of k1_aux_buf) into caller buffers:
//   out_xnorm  : [5][3072] float32 (sublayers 5,21,39,57 + final readout 72)
//   out_router : [28][16] int32 (top-k expert IDs per MoE layer, row-major;
//                only the first topk entries of each row are meaningful)
//   out_meta   : [8] int32 (token_id, token_pos, valid_mask, topk, reserved...)
// Call only after the token step has completed (host-visible unified RAM).
// Returns 0 on success, -1 when capture is disabled or args are invalid.
int nc16_decode_read_taps(void* ctx, float* out_xnorm, int32_t* out_router,
                          int32_t* out_meta);

// 0-FLOP latent readback (NC16_TAP_CAPTURE=1 only): copies the last token's
// per-MoE-layer bf16-rounded h_lat out of the host-side mirror written at
// routing time.
//   out_h_lat : [28][768] float32 (MoE layer latent, the exact vector the
//               router selected from and OnlineGeometricRls::PredictLayer saw)
// Valid only when meta[4] == 0 (normal pipelined path) for that token; warm
// 1-CB tokens log latents GPU-side instead.
// Returns 0 on success, -1 when capture is disabled or args are invalid.
int nc16_decode_read_taps_h(void* ctx, float* out_h_lat);

// Returns the exact extra k1_aux_buf bytes required when tap capture is
// enabled (capture area appended at the aux tail): [5][3072] f32 + [8] i32
// meta + [28][16] i32 host router mirror, 256-byte aligned.
uint64_t nc16_decode_tap_capture_bytes(void);

// Copies the first `n_tokens` (<= 16) verified tokens' 5-layer taps out of
// gpu_vk_tap_xnorm_off into `out_xnorm` ([n_tokens][5][3072] float32).
// Returns 0 on success, -1 when tap capture is disabled or args are invalid.
int nc16_decode_read_vk_taps(void* ctx, uint32_t n_tokens, float* out_xnorm);

// Fast draft-only LM-head projection: runs ONLY Penumbra Phase A Q4_G128
// weighted screen (single GPU dispatch, ~2-3 ms vs ~58 ms for exact Phase B
// fallback) and returns the top-`top_k` (<= n_shards, e.g. 32) candidate IDs
// and Q4 logits per token row for CandidateSelector or greedy drafting.
// Acceptance is always verified by the exact target model, so Q4 screen
// approximation never affects output correctness.
int nc16_decode_project_lm_head_screen_topk_bf16(
    void* ctx, const uint16_t* hidden_bf16, uint32_t k_tokens, uint32_t top_k,
    int32_t* out_ids, float* out_logits);

// Opt-in hook: attaches an external nc16::OmniSuffixEngine* for Cumulative
// SpecFit + HybridSpec mid-layer truncation and live H-OPT M00..M05 updates.
int nc16_decode_attach_omni_suffix(void* ctx, void* omni_suffix);

// Opt-in 0-FLOP DFlash2 5-layer "block_readout" hidden-tap capture
// (blk44_end = 1, 12, 21, 31, 43 -> 5 * 3072 FP32 per verified token).
int nc16_decode_enable_dflash_taps(void* ctx, int enable);
uint32_t nc16_decode_read_dflash_taps(void* ctx, float* out_taps,
                                      uint32_t max_tokens);

void nc16_decode_get_perf_stats(void* ctx, nc16_decode_perf_stats_t* out_stats);
void nc16_decode_reset_perf_stats(void* ctx);

// v6 dense codec probe (tests only): create a minimal context over a caller-owned
// dense buffer + LUT offset table, exercise DispatchDenseLinearEx, then destroy.
void* nc16_decode_v6_probe_ctx(void* hal, void* dense_buf,
                               const uint64_t* lut_offsets, uint32_t n_luts,
                               const nc16_decode_kernels_t* kernels);
void nc16_decode_v6_probe_ctx_destroy(void* ctx);

// v6 dense codec probe (tests only): runs ONE dense-linear dispatch through the
// production DispatchDenseLinearEx for a caller-supplied v6 descriptor whose
// stream offsets are relative to the ctx dense buffer. combine_mode is forwarded
// to the DWZ-48 branch's k-split combine (0 = raw sum to y, 2 = production
// streams state update). Returns 0 on success.
int nc16_decode_v6_dense_probe(void* ctx, const nc16_dense_lin_desc_t* d,
                               const float* x_host, uint32_t n_tokens,
                               float* y_host, uint32_t y_elems,
                               int32_t combine_mode);

// v6 HUF_PAIR MoE probe (tests only): create a minimal context over a
// caller-owned slab pool buffer + dense LUT buffer + workspace, exercise the
// production v6 MoE dispatch path (e8m0 scale decode -> huf_pair w1 ->
// huf_pair w2 zskip/rm -> combine), then destroy. The caller stages whole
// expert slabs (640 B header + extents) contiguously in slab_pool_buf at
// slot_stride bytes each; eids[i] is the global expert id of probe slot i
// (probe item id == probe slot index). n_probe_slots <= 10.
void* nc16_decode_v6_moe_probe_ctx(void* hal, void* slab_pool_buf,
                                   uint64_t slab_pool_bytes,
                                   uint64_t slot_stride, void* dense_buf,
                                   const uint64_t* lut_offsets, uint32_t n_luts,
                                   const nc16_decode_kernels_t* kernels,
                                   const int32_t* eids, uint32_t n_probe_slots,
                                   uint32_t n_experts);
void nc16_decode_v6_moe_probe_ctx_destroy(void* ctx);

// v6 HUF_PAIR MoE probe (tests only): runs ONE token through the production
// DispatchMoeExpertsW1/W2 entries for probe slots [0, count) plus the
// deterministic combine. top_w_host[i] is the router weight of probe slot i,
// lat_host holds 768 f32 inputs. On return h_host holds count*4096 f32 (w1
// output, compacted physical slots) and out_host holds 768 f32 (combined
// rw-weighted w2 output). The w2 mode (zskip/rm) and ksplit are taken from
// the staged slab flags / W2V6 headers. Returns 0 on success.
int nc16_decode_v6_moe_probe(void* ctx, uint32_t count,
                             const float* top_w_host, const float* lat_host,
                             float* h_host, float* out_host);

// v6 HUF_PAIR MoE probe debug hook (tests only): copies `len` bytes from the
// probe workspace slice named by `region` (offset `off` inside that slice) into
// `out`. region: 0=v5_w1_scales, 1=v5_w2_scales, 2=h_act, 3=v5_sc_desc,
// 4=v6_huf_desc, 5=slot_out, 6=routed_sum, 7=v6_huf_desc_w2,
// 8=v6_w2_xpose. Returns 0 on success, -1 on a bad
// region or an out-of-range request.
int nc16_decode_v6_moe_probe_dump(void* ctx, int region, uint64_t off,
                                  uint64_t len, void* out);
#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // NC16_RUNTIME_DECODE_STEP_H_
