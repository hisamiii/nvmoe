// Copyright 2026 NemoChonk-16G Contributors
// Binary .nc16 format definitions: 4K-aligned O_DIRECT slabs for routed MXFP4
// experts, dense BF16 tANS tiles, zero-RAM tok_embeddings, and vision weights.

#ifndef NC16_RUNTIME_NC16_FORMAT_H_
#define NC16_RUNTIME_NC16_FORMAT_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

static constexpr uint64_t kNc16Alignment = 4096;
static constexpr uint32_t kNc16DefaultMoeLayers = 28;
static constexpr uint32_t kNc16DefaultExpertsPerLayer = 512;
static constexpr uint32_t kNc16DefaultTotalExperts =
    kNc16DefaultMoeLayers * kNc16DefaultExpertsPerLayer;  // 14,336
static constexpr uint32_t kNc16DefaultLatentDim = 768;
static constexpr uint32_t kNc16DefaultTopK = 10;
static constexpr uint32_t kNc16DefaultTansTableLog = 11;

// Global .nc16 file header (padded to 4096 bytes for O_DIRECT).
struct alignas(64) Nc16GlobalHeader {
  char magic[8];                // "NC16\0\0\0\1"
  uint8_t model_sha256[32];
  uint32_t version;
  uint32_t n_moe_layers;        // 28
  uint32_t n_experts;           // 512
  uint32_t table_log;           // 11 (4 KiB L1-resident tANS LUT)
  uint64_t dense_toc_offset;
  uint64_t dense_toc_count;
  uint64_t expert_toc_offset;
  uint64_t expert_toc_count;
  uint64_t embed_table_offset;
  uint64_t embed_row_bytes;     // 6144 B logical, 8192 B aligned stride
  uint64_t vision_toc_offset;
  uint64_t vision_toc_count;
  uint64_t tans_lut_offset;
  uint64_t tans_lut_bytes;
  uint8_t reserved[4096 - 144];
};
static_assert(sizeof(Nc16GlobalHeader) == 4096, "Nc16GlobalHeader must be 4K");

// 64-byte descriptor for one 4K-aligned whole-cold-w2 expert slab (w1 + w2).
struct alignas(64) Nc16ExpertDescriptor {
  uint32_t layer_id;        // 0..27
  uint32_t expert_id;       // 0..511
  uint32_t k_live;          // Live neurons after joint dead-w2+w1 strip (<=4096)
  uint32_t flags;           // Bit 0: tANS compressed, Bit 1: 1-bit E8M0
  uint64_t file_offset;     // 4096-byte aligned offset in nc16_experts.bin
  uint64_t slab_bytes;      // 4096-byte aligned total read length (w1 + w2)
  uint64_t w1_bytes;        // Payload bytes for w1 inside slab
  uint64_t w2_bytes;        // Payload bytes for w2 inside slab
  uint64_t checksum_xxh64;  // Integrity hash of slab payload
  uint64_t reserved;
};
static_assert(sizeof(Nc16ExpertDescriptor) == 64,
              "Nc16ExpertDescriptor must be 64B");

static inline uint64_t nc16_align_up(uint64_t v, uint64_t align = kNc16Alignment) {
  return (v + align - 1) & ~(align - 1);
}

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // NC16_RUNTIME_NC16_FORMAT_H_
