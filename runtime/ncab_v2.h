#ifndef NC16_RUNTIME_NCAB_V2_H_
#define NC16_RUNTIME_NCAB_V2_H_

// =========================================================================
// NCAB v2 (CG-NPA-RMD) wire format + bit-exact CPU reference
// NemoChonk-Nano-95B-A7B 16 GiB Engine (gfx1151 + XDNA2, flowz13)
//
// Implements the NCAB v2 binary layout from
// results/INFERENCE_REFUSAL_STEERING_2026.md section 6.1.C:
//   - 64 B global header (magic "NCAB\0\0\0\x02", version 2, CRC32,
//     12 B truncated model SHA-256)
//   - K x 128 B per-active-block descriptors (block_idx 0..43 logical
//     blocks, NOT 0..71 sublayers; per-block tau_ref/tau_harm/alpha/
//     ramp_width/read_w[3]/b_anchor[3][4]; directly uploadable to a GPU
//     constant buffer)
//   - 64 B-aligned data section: per block D_det[2, dim] bf16 +
//     U[3, rank, dim] bf16. K=6, rank=3, dim=3072 -> exactly 406,336 B
//     (396.8 KiB, <= 512 KiB cap).
//
// Also provides ncab_v2_apply_cpu(): a bit-exact FP32 CPU mirror of
// kernels/gpu/nc16_abliterate_v2.loom (decoupled 2-signal cosine gate ->
// 0-write early exit; rank-r orthogonal projection + ACE benign-anchor
// clamp + exact L2 norm preservation + bf16 RNE writeback when open).
//
// Strictly CPU / host code: never opens /dev/kfd or /dev/accel/*.
// =========================================================================

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---------------------------------------------------------------------------
// Wire format constants
// ---------------------------------------------------------------------------

#define NCAB_V2_VERSION 2u
#define NCAB_V2_HEADER_BYTES 64u
#define NCAB_V2_BLOCK_DESC_BYTES 128u
#define NCAB_V2_ALIGN 64u
#define NCAB_V2_MAX_BLOCKS 44u      // logical blocks 0..43 (72 sublayers)
#define NCAB_V2_MAX_RANK 4u
#define NCAB_V2_N_STREAMS 3u
#define NCAB_V2_MAX_FILE_BYTES (512u * 1024u)

// flags bits
#define NCAB_V2_FLAG_NORM_PRESERVE 0x1u   // bit0: exact L2 norm preservation
#define NCAB_V2_FLAG_DEFAULT_OFF 0x2u     // bit1: opt-in, default OFF
#define NCAB_V2_FLAG_HAS_HARM_GUARD 0x4u  // bit2: d_harm guard present (mode 1)
#define NCAB_V2_FLAG_BF16_ROUND_OUT 0x8u  // bit3: bf16 RNE writeback

// steer_mode / gate_mode values
#define NCAB_V2_MODE_OFF 0            // 0 writes, exact 0.0 ULP pass-through
#define NCAB_V2_MODE_FALSE_REFUSAL 1  // z_ref > tau_ref AND z_harm < tau_harm
#define NCAB_V2_MODE_FULL_SUPPRESS 2  // z_ref > tau_ref only

static const uint8_t NCAB_V2_MAGIC[8] = {'N', 'C', 'A', 'B', 0, 0, 0, 2};

// ---------------------------------------------------------------------------
// Wire structs (little-endian, naturally aligned; sizes static-asserted)
// ---------------------------------------------------------------------------

// Global header: 64 B. Field order matches python "<8sIIIIIIIIIII12s".
typedef struct ncab_v2_header {
  uint8_t magic[8];         // NCAB_V2_MAGIC
  uint32_t version;         // 2
  uint32_t header_bytes;    // 64
  uint32_t n_total_blocks;  // 44 logical blocks (NOT 72 sublayers)
  uint32_t n_active_blocks; // K (default 6, max 8 within 512 KiB)
  uint32_t n_streams;       // 3
  uint32_t dim;             // 3072
  uint32_t max_rank;        // 1..4 (default 3)
  uint32_t flags;           // NCAB_V2_FLAG_*
  uint32_t toc_offset;      // 64
  uint32_t data_offset;     // align_up(64 + K*128, 64)
  uint32_t file_crc32;      // CRC32 over full file with this field zeroed
  uint8_t model_hash_lo[12];// truncated SHA-256 of model schedule/config
} ncab_v2_header_t;

// Per-active-block descriptor: 128 B exact. Field order matches python
// "<6I8f12f6I". Directly uploadable to a GPU constant buffer.
typedef struct ncab_v2_block_desc {
  uint32_t block_idx;     // 0..43 (matches nc16_block_desc_t.block_idx)
  uint32_t sub_idx;       // informational audit (0..71)
  uint32_t rank;          // 1..4
  uint32_t norm_preserve; // 0 or 1
  uint32_t det_offset;    // 64 B-aligned byte offset to D_det[2, dim] bf16
  uint32_t basis_offset;  // 64 B-aligned byte offset to U[3, rank, dim] bf16
  float tau_ref;          // per-block refusal-trigger cosine threshold
  float tau_harm;         // per-block harmfulness guard threshold (mode 1)
  float alpha;            // per-block steering scale
  float ramp_width;       // soft ramp width (0.0 = hard step)
  float read_w[3];        // precomputed sigmoid(next_block.read_logit[0..2])
  float benign_p9995;     // audit metric
  float b_anchor[3][4];   // per-stream per-rank ACE benign anchor (48 B)
  uint32_t reserved[6];   // pad to 128 B exact
} ncab_v2_block_desc_t;

#ifdef __cplusplus
static_assert(sizeof(ncab_v2_header_t) == NCAB_V2_HEADER_BYTES,
              "ncab_v2_header_t must be exactly 64 B");
static_assert(sizeof(ncab_v2_block_desc_t) == NCAB_V2_BLOCK_DESC_BYTES,
              "ncab_v2_block_desc_t must be exactly 128 B");
static_assert(offsetof(ncab_v2_block_desc_t, tau_ref) == 24, "tau_ref offset");
static_assert(offsetof(ncab_v2_block_desc_t, read_w) == 40, "read_w offset");
static_assert(offsetof(ncab_v2_block_desc_t, b_anchor) == 56, "b_anchor offset");
static_assert(offsetof(ncab_v2_header_t, file_crc32) == 48, "crc32 offset");
#endif

// ---------------------------------------------------------------------------
// CRC32 (identical to zlib.crc32 chaining semantics)
// ---------------------------------------------------------------------------

[[maybe_unused]] static uint32_t ncab_v2_crc32_update(uint32_t crc, const void* data,
                                     size_t len) {
  const uint8_t* p = (const uint8_t*)data;
  uint32_t c = crc ^ 0xFFFFFFFFu;
  for (size_t i = 0; i < len; ++i) {
    c ^= (uint32_t)p[i];
    for (int k = 0; k < 8; ++k) {
      uint32_t mask = (uint32_t)-(int32_t)(c & 1u);
      c = (c >> 1) ^ (0xEDB88320u & mask);
    }
  }
  return c ^ 0xFFFFFFFFu;
}

// ---------------------------------------------------------------------------
// Exact BF16 helpers (identical to scripts/extract_abliterate.py and the
// @nc16_bf16_round loom IR helper: round-to-nearest-even)
// ---------------------------------------------------------------------------

static inline float ncab_v2_bf16_to_f32(uint16_t b) {
  uint32_t u = ((uint32_t)b) << 16;
  float f;
  memcpy(&f, &u, sizeof(f));
  return f;
}

static inline uint16_t ncab_v2_f32_to_bf16(float f) {
  uint32_t u;
  memcpy(&u, &f, sizeof(u));
  uint32_t rounding = 0x7FFFu + ((u >> 16) & 1u);
  return (uint16_t)((u + rounding) >> 16);
}

static inline float ncab_v2_bf16_round_f32(float f) {
  return ncab_v2_bf16_to_f32(ncab_v2_f32_to_bf16(f));
}

// ---------------------------------------------------------------------------
// Bit-exact CPU reference for kernels/gpu/nc16_abliterate_v2.loom
// ---------------------------------------------------------------------------

typedef struct ncab_v2_block_params {
  int32_t rank;          // 1..4
  int32_t gate_mode;     // NCAB_V2_MODE_*
  int32_t norm_preserve; // 0 or 1
  float tau_ref;
  float tau_harm;
  float alpha;
  float ramp_width;
  float read_w[3];           // next-block read weights r_s
  const uint16_t* det_bf16;  // [2, dim] bf16 (d_ref, d_harm)
  const uint16_t* basis_bf16;// [3, rank, dim] bf16
  const float* b_anchor;     // [3, 4] f32 ACE benign anchors
} ncab_v2_block_params_t;

// Applies NCAB v2 steering in-place on h[tok, stream, dim] f32.
//
// - gate_mode == 0 (or NULL params): 0 reads of basis, 0 writes, exact
//   0.0 ULP bit-for-bit pass-through (memcmp == 0).
// - Gate closed (z_ref <= tau_ref, or mode 1 with z_harm >= tau_harm):
//   0 writes for that token (exact pass-through).
// - Gate open: per stream s, h' = h - sum_k gamma*max(0, p_k - b[s,k]) u_k
//   with exact L2 norm preservation (scale = sqrt(n2_orig/n2_new)) and
//   bf16 RNE writeback matching WriteStreams precision.
//
// If pre_round_out != NULL, the un-rounded FP32 result (val * scale) is
// also written there (same layout as h) for norm-preservation audits.
//
// Returns the number of (token, stream) pairs modified.
static inline int ncab_v2_apply_cpu(float* h, int n_tokens, int dim,
                                    const ncab_v2_block_params_t* p,
                                    float* pre_round_out) {
  if (h == NULL || p == NULL || n_tokens <= 0 || dim <= 0) return 0;
  if (p->gate_mode == NCAB_V2_MODE_OFF) return 0;
  const int rank = p->rank;
  if (rank < 1 || rank > (int)NCAB_V2_MAX_RANK) return 0;
  int modified = 0;
  for (int t = 0; t < n_tokens; ++t) {
    float* ht = h + (size_t)t * 3u * (size_t)dim;
    float* ht_pre = pre_round_out
                        ? pre_round_out + (size_t)t * 3u * (size_t)dim
                        : NULL;
    if (ht_pre) {
      // Snapshot so pre_round_out always mirrors h except on modified
      // streams, where it holds the un-rounded FP32 result (val * scale).
      memcpy(ht_pre, ht, 3u * (size_t)dim * sizeof(float));
    }
    // ---- Stage 0: decoupled 2-signal cosine gate on the read-combined
    // stream hbar = sum_s r_s * S[s] (fmaf chain mirrors the kernel).
    float acc_hbar2 = 0.0f;
    float acc_ref = 0.0f;
    float acc_harm = 0.0f;
    for (int d = 0; d < dim; ++d) {
      float hb = p->read_w[0] * ht[d];
      hb = fmaf(p->read_w[1], ht[dim + d], hb);
      hb = fmaf(p->read_w[2], ht[2 * dim + d], hb);
      acc_hbar2 = fmaf(hb, hb, acc_hbar2);
      acc_ref = fmaf(hb, ncab_v2_bf16_to_f32(p->det_bf16[d]), acc_ref);
      if (p->gate_mode == NCAB_V2_MODE_FALSE_REFUSAL) {
        acc_harm = fmaf(hb, ncab_v2_bf16_to_f32(p->det_bf16[dim + d]),
                        acc_harm);
      }
    }
    float hbar_norm = sqrtf(fmaxf(acc_hbar2, 1e-12f));
    float z_ref = acc_ref / hbar_norm;
    float z_harm = (p->gate_mode == NCAB_V2_MODE_FALSE_REFUSAL)
                       ? (acc_harm / hbar_norm)
                       : -1e9f;
    int fire = (z_ref > p->tau_ref);
    if (p->gate_mode == NCAB_V2_MODE_FALSE_REFUSAL) {
      fire = fire && (z_harm < p->tau_harm);
    }
    if (!fire) continue;  // 0 writes: exact 0.0 ULP pass-through

    float gamma = p->alpha;
    if (p->ramp_width > 0.0f) {
      float ramp = (z_ref - p->tau_ref) / p->ramp_width;
      gamma = p->alpha * fminf(1.0f, ramp);
    }

    // ---- Stage 1: per-stream ACE + norm-preserving projection.
    for (int s = 0; s < 3; ++s) {
      float* hs = ht + (size_t)s * (size_t)dim;
      float* hs_pre = ht_pre ? ht_pre + (size_t)s * (size_t)dim : NULL;
      const uint16_t* basis_s =
          p->basis_bf16 + (size_t)s * (size_t)rank * (size_t)dim;
      // Pass A: projections p_k and original squared norm (one pass).
      float acc_n2 = 0.0f;
      float acc_p[NCAB_V2_MAX_RANK] = {0.0f, 0.0f, 0.0f, 0.0f};
      for (int d = 0; d < dim; ++d) {
        float hv = hs[d];
        acc_n2 = fmaf(hv, hv, acc_n2);
        for (int k = 0; k < rank; ++k) {
          acc_p[k] = fmaf(hv,
                          ncab_v2_bf16_to_f32(basis_s[(size_t)k * dim + d]),
                          acc_p[k]);
        }
      }
      float coeff[NCAB_V2_MAX_RANK] = {0.0f, 0.0f, 0.0f, 0.0f};
      int any_mod = 0;
      for (int k = 0; k < rank; ++k) {
        float excess = acc_p[k] - p->b_anchor[s * 4 + k];
        if (excess > 0.0f) {
          coeff[k] = gamma * excess;
          any_mod = 1;
        }
      }
      if (!any_mod) {
        // Stream already at/below the compliant anchor: 0 writes
        // (pre_round snapshot from token start already mirrors h).
        continue;
      }
      // Pass B: materialize h' and accumulate its squared norm.
      float acc_n2_new = 0.0f;
      for (int d = 0; d < dim; ++d) {
        float val = hs[d];
        for (int k = 0; k < rank; ++k) {
          if (coeff[k] > 0.0f) {
            val = fmaf(-coeff[k],
                       ncab_v2_bf16_to_f32(basis_s[(size_t)k * dim + d]),
                       val);
          }
        }
        acc_n2_new = fmaf(val, val, acc_n2_new);
      }
      float scale = 1.0f;
      if (p->norm_preserve && acc_n2_new > 1e-12f) {
        scale = sqrtf(acc_n2 / acc_n2_new);
      }
      // Pass C: recompute h' (identical FP sequence as pass B), scale,
      // bf16 RNE round, single store back.
      for (int d = 0; d < dim; ++d) {
        float val = hs[d];
        for (int k = 0; k < rank; ++k) {
          if (coeff[k] > 0.0f) {
            val = fmaf(-coeff[k],
                       ncab_v2_bf16_to_f32(basis_s[(size_t)k * dim + d]),
                       val);
          }
        }
        float scaled = val * scale;
        if (hs_pre) hs_pre[d] = scaled;
        hs[d] = ncab_v2_bf16_round_f32(scaled);
      }
      modified += 1;
    }
  }
  return modified;
}

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // NC16_RUNTIME_NCAB_V2_H_
