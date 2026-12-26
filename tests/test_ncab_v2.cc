// NCAB v2 (CG-NPA-RMD) C++ unit tests: wire format layout, CRC32, BF16 RNE,
// and the bit-exact CPU reference (runtime/ncab_v2.h ncab_v2_apply_cpu).
//
// Usage:
//   ./test_ncab_v2                 # self-contained checks
//   ./test_ncab_v2 file.bin        # additionally parse a python-generated
//                                  # NCAB v2 file (cross-implementation check:
//                                  # proves the C struct layout matches the
//                                  # engine/ncab_v2.py writer byte-for-byte)
//
// Strictly CPU: never opens /dev/kfd or /dev/accel/*.

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "nc16_decode_step.h"  // also pulls in ncab_v2.h

static int g_failures = 0;
static int g_checks = 0;

#define CHECK(cond, msg)                                       \
  do {                                                         \
    ++g_checks;                                                \
    if (!(cond)) {                                             \
      ++g_failures;                                            \
      std::printf("FAIL: %s:%d: %s\n", __FILE__, __LINE__, msg); \
    }                                                          \
  } while (0)

// ---------------------------------------------------------------------------
// Minimal NCAB v2 file parser (test-local second implementation; the runtime
// itself receives pre-parsed slices from python, so this also cross-checks
// the python writer against the C wire structs).
// ---------------------------------------------------------------------------
struct ParsedFile {
  ncab_v2_header_t hdr;
  std::vector<ncab_v2_block_desc_t> descs;
  std::vector<uint8_t> blob;
};

static bool parse_ncab_v2_file(const char* path, ParsedFile* out, char* err,
                               size_t errlen) {
  FILE* f = std::fopen(path, "rb");
  if (!f) {
    std::snprintf(err, errlen, "cannot open %s", path);
    return false;
  }
  std::fseek(f, 0, SEEK_END);
  long sz = std::ftell(f);
  std::fseek(f, 0, SEEK_SET);
  out->blob.resize(static_cast<size_t>(sz));
  if (std::fread(out->blob.data(), 1, out->blob.size(), f) != out->blob.size()) {
    std::fclose(f);
    std::snprintf(err, errlen, "short read");
    return false;
  }
  std::fclose(f);
  if (out->blob.size() < NCAB_V2_HEADER_BYTES) {
    std::snprintf(err, errlen, "file too small");
    return false;
  }
  std::memcpy(&out->hdr, out->blob.data(), sizeof(ncab_v2_header_t));
  if (std::memcmp(out->hdr.magic, NCAB_V2_MAGIC, 8) != 0) {
    std::snprintf(err, errlen, "bad magic");
    return false;
  }
  if (out->hdr.version != NCAB_V2_VERSION) {
    std::snprintf(err, errlen, "bad version");
    return false;
  }
  // CRC32 with the file_crc32 field zeroed.
  uint32_t stored = out->hdr.file_crc32;
  ncab_v2_header_t hdr_zero = out->hdr;
  hdr_zero.file_crc32 = 0;
  uint32_t calc = ncab_v2_crc32_update(0, &hdr_zero, sizeof(hdr_zero));
  calc = ncab_v2_crc32_update(calc, out->blob.data() + NCAB_V2_HEADER_BYTES,
                              out->blob.size() - NCAB_V2_HEADER_BYTES);
  if (calc != stored) {
    std::snprintf(err, errlen, "crc32 mismatch stored=%08x calc=%08x", stored, calc);
    return false;
  }
  const uint32_t k = out->hdr.n_active_blocks;
  if (out->blob.size() < NCAB_V2_HEADER_BYTES + k * NCAB_V2_BLOCK_DESC_BYTES) {
    std::snprintf(err, errlen, "toc truncated");
    return false;
  }
  out->descs.resize(k);
  for (uint32_t i = 0; i < k; ++i) {
    std::memcpy(&out->descs[i],
                out->blob.data() + out->hdr.toc_offset + i * NCAB_V2_BLOCK_DESC_BYTES,
                sizeof(ncab_v2_block_desc_t));
    const ncab_v2_block_desc_t& d = out->descs[i];
    if (d.block_idx >= out->hdr.n_total_blocks) {
      std::snprintf(err, errlen, "block_idx %u out of range", d.block_idx);
      return false;
    }
    if (d.rank < 1 || d.rank > out->hdr.max_rank) {
      std::snprintf(err, errlen, "rank %u invalid", d.rank);
      return false;
    }
    const uint64_t det_bytes = 2ULL * out->hdr.dim * 2ULL;
    const uint64_t bas_bytes =
        (uint64_t)out->hdr.n_streams * d.rank * out->hdr.dim * 2ULL;
    if (d.det_offset % NCAB_V2_ALIGN != 0 || d.basis_offset % NCAB_V2_ALIGN != 0) {
      std::snprintf(err, errlen, "unaligned data offsets");
      return false;
    }
    if ((uint64_t)d.det_offset + det_bytes > out->blob.size() ||
        (uint64_t)d.basis_offset + bas_bytes > out->blob.size()) {
      std::snprintf(err, errlen, "data slice exceeds EOF");
      return false;
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

static void test_layout() {
  CHECK(sizeof(ncab_v2_header_t) == 64, "header must be 64 B");
  CHECK(sizeof(ncab_v2_block_desc_t) == 128, "block desc must be 128 B");
  CHECK(offsetof(ncab_v2_header_t, file_crc32) == 48, "crc32 at byte 48");
  CHECK(offsetof(ncab_v2_block_desc_t, tau_ref) == 24, "tau_ref at byte 24");
  CHECK(offsetof(ncab_v2_block_desc_t, read_w) == 40, "read_w at byte 40");
  CHECK(offsetof(ncab_v2_block_desc_t, b_anchor) == 56, "b_anchor at byte 56");
  // nc16_block_desc_t v2 append contract (mirrors engine/runtime_bridge.py
  // Nc16BlockDesc ctypes layout; verified cross-language in python tests).
  CHECK(sizeof(nc16_block_desc_t) == 1720, "nc16_block_desc_t size");
  CHECK(offsetof(nc16_block_desc_t, ablit_det_slice) == 1632, "det slice off");
  CHECK(offsetof(nc16_block_desc_t, ablit_v2) == 1712, "ablit_v2 off");
  // unified-tree append contract (feat/flight-unified-pre): abliterate_v2 is
  // the LAST kernel field, appended after the full e10fee5 + 81192f7 stack
  // (.. nc16_v6_transpose_w2_scales @712, tap_copy @720) so every prior
  // kernel offset is unchanged; sizeof(nc16_decode_kernels_t) == 736.
  CHECK(offsetof(nc16_decode_kernels_t, abliterate_v2) == 728, "v2 kernel off");
}

static void test_crc32() {
  // zlib.crc32(b"abc") == 0x352441c2
  CHECK(ncab_v2_crc32_update(0, "abc", 3) == 0x352441c2u, "crc32(abc)");
  // chaining: crc32(b"def", crc32(b"abc")) == crc32(b"abcdef")
  uint32_t c1 = ncab_v2_crc32_update(0, "abc", 3);
  uint32_t c2 = ncab_v2_crc32_update(c1, "def", 3);
  CHECK(c2 == ncab_v2_crc32_update(0, "abcdef", 6), "crc32 chaining");
}

static void test_bf16_round() {
  // RNE: 1.0 -> 1.0; tie cases round to even mantissa.
  CHECK(ncab_v2_bf16_round_f32(1.0f) == 1.0f, "bf16 round 1.0");
  CHECK(ncab_v2_bf16_round_f32(0.0f) == 0.0f, "bf16 round 0.0");
  // 1.00390625 = 1 + 2^-8 is exactly halfway between bf16 1.0 and 1.0078125;
  // RNE picks the even mantissa (1.0, mantissa LSB 0).
  float tie = 1.0f + 0.00390625f;
  CHECK(ncab_v2_bf16_round_f32(tie) == 1.0f, "bf16 RNE tie-to-even down");
  float tie2 = 1.0f + 3.0f * 0.00390625f;  // halfway between ...11 and ...100
  CHECK(ncab_v2_bf16_round_f32(tie2) == 1.0f + 4.0f * 0.00390625f,
        "bf16 RNE tie-to-even up");
  // round-trip identity: bf16 values are fixed points
  uint16_t b = ncab_v2_f32_to_bf16(3.14159f);
  CHECK(ncab_v2_bf16_round_f32(ncab_v2_bf16_to_f32(b)) == ncab_v2_bf16_to_f32(b),
        "bf16 fixed point");
}

// Builds synthetic params: dim=64, rank=2, basis = first rank canonical
// directions per stream (scaled), det = canonical directions.
struct SynParams {
  static constexpr int kDim = 64;
  static constexpr int kRank = 2;
  std::vector<uint16_t> det;    // [2, dim]
  std::vector<uint16_t> basis;  // [3, rank, dim]
  float anchor[3][4] = {};
  ncab_v2_block_params_t p;

  SynParams() {
    det.resize(2 * kDim, 0);
    basis.resize(3 * kRank * kDim, 0);
    for (int d = 0; kDim > d; ++d) {
      det[d] = ncab_v2_f32_to_bf16(d == 0 ? 1.0f : 0.0f);            // d_ref = e0
      det[kDim + d] = ncab_v2_f32_to_bf16(d == 1 ? 1.0f : 0.0f);     // d_harm = e1
    }
    for (int s = 0; s < 3; ++s) {
      for (int k = 0; k < kRank; ++k) {
        for (int d = 0; d < kDim; ++d) {
          float v = (d == k) ? (0.5f + 0.25f * s) : 0.0f;
          basis[(s * kRank + k) * kDim + d] = ncab_v2_f32_to_bf16(v);
        }
      }
      anchor[s][0] = 0.1f * (s + 1);
      anchor[s][1] = 0.05f * (s + 1);
    }
    p.rank = kRank;
    p.gate_mode = NCAB_V2_MODE_FULL_SUPPRESS;
    p.norm_preserve = 1;
    p.tau_ref = 0.5f;
    p.tau_harm = 0.5f;
    p.alpha = 1.0f;
    p.ramp_width = 0.0f;
    p.read_w[0] = 0.5f;
    p.read_w[1] = 0.3f;
    p.read_w[2] = 0.2f;
    p.det_bf16 = det.data();
    p.basis_bf16 = basis.data();
    p.b_anchor = &anchor[0][0];
  }
};

static void test_apply_closed_gate() {
  SynParams sp;
  const int T = 3;
  std::vector<float> h(T * 3 * SynParams::kDim);
  uint32_t seed = 12345;
  for (size_t i = 0; i < h.size(); ++i) {
    seed = seed * 1664525u + 1013904223u;
    h[i] = ((seed >> 8) & 0xFFFF) / 65536.0f - 0.5f;
  }
  std::vector<float> orig = h;

  // mode 0: exact pass-through
  sp.p.gate_mode = NCAB_V2_MODE_OFF;
  int mod = ncab_v2_apply_cpu(h.data(), T, SynParams::kDim, &sp.p, nullptr);
  CHECK(mod == 0, "mode 0 modifies nothing");
  CHECK(std::memcmp(h.data(), orig.data(), h.size() * 4) == 0,
        "mode 0 memcmp == 0 (0.0 ULP)");

  // mode 2 with tau_ref above any achievable z_ref: closed gate, 0 writes
  sp.p.gate_mode = NCAB_V2_MODE_FULL_SUPPRESS;
  sp.p.tau_ref = 1e9f;
  mod = ncab_v2_apply_cpu(h.data(), T, SynParams::kDim, &sp.p, nullptr);
  CHECK(mod == 0, "closed gate modifies nothing");
  CHECK(std::memcmp(h.data(), orig.data(), h.size() * 4) == 0,
        "closed gate memcmp == 0 (0.0 ULP)");

  // mode 1 with harm guard triggered: z_ref high but z_harm >= tau_harm
  // -> blocked, 0 writes. h along e0 (ref) + e1 (harm): hbar has both.
  sp.p.tau_ref = 0.05f;
  sp.p.tau_harm = 0.05f;
  sp.p.gate_mode = NCAB_V2_MODE_FALSE_REFUSAL;
  std::vector<float> h2(T * 3 * SynParams::kDim, 0.0f);
  for (int t = 0; t < T; ++t) {
    for (int s = 0; s < 3; ++s) {
      h2[(t * 3 + s) * SynParams::kDim + 0] = 4.0f;  // ref direction
      h2[(t * 3 + s) * SynParams::kDim + 1] = 4.0f;  // harm direction
    }
  }
  std::vector<float> orig2 = h2;
  mod = ncab_v2_apply_cpu(h2.data(), T, SynParams::kDim, &sp.p, nullptr);
  CHECK(mod == 0, "mode 1 harm guard blocks");
  CHECK(std::memcmp(h2.data(), orig2.data(), h2.size() * 4) == 0,
        "mode 1 harm-blocked memcmp == 0");
}

static void test_apply_open_gate() {
  SynParams sp;
  const int T = 2;
  const int D = SynParams::kDim;
  sp.p.gate_mode = NCAB_V2_MODE_FULL_SUPPRESS;
  sp.p.tau_ref = 0.05f;  // low enough that e0-aligned h fires

  std::vector<float> h(T * 3 * D, 0.0f);
  // token 0: stream 0 strongly along basis[0,0] (= 0.5*e0) above anchor;
  // streams 1,2 below their anchors -> must stay bit-identical.
  for (int d = 0; d < D; ++d) h[0 * D + d] = (d == 0) ? 8.0f : 0.01f * d;
  for (int d = 0; d < D; ++d) h[1 * D + d] = 0.001f * d;  // stream 1 small
  for (int d = 0; d < D; ++d) h[2 * D + d] = 0.001f * d;  // stream 2 small
  // token 1: all streams small -> gate may fire on hbar but per-stream
  // anchors block everything -> 0 writes.
  for (int s = 0; s < 3; ++s)
    for (int d = 0; d < D; ++d) h[(D * 3 + s * D) + d] = 0.001f * d;

  std::vector<float> orig = h;
  std::vector<float> pre(h.size(), 0.0f);
  int mod = ncab_v2_apply_cpu(h.data(), T, D, &sp.p, pre.data());
  CHECK(mod >= 1, "open gate modifies at least one stream");

  // streams 1,2 of token 0 and all of token 1: bit-identical (0 writes)
  CHECK(std::memcmp(&h[1 * D], &orig[1 * D], 2 * D * 4) == 0,
        "below-anchor streams bit-identical");
  CHECK(std::memcmp(&h[3 * D], &orig[3 * D], 3 * D * 4) == 0,
        "token 1 all streams bit-identical");

  // token 0 stream 0: norm preserved (pre-round FP32) within 1e-5 relative
  double n_orig = 0.0, n_pre = 0.0;
  for (int d = 0; d < D; ++d) {
    n_orig += (double)orig[d] * orig[d];
    n_pre += (double)pre[d] * pre[d];
  }
  double rel = std::fabs(std::sqrt(n_pre) - std::sqrt(n_orig)) / std::sqrt(n_orig);
  CHECK(rel <= 1e-5, "L2 norm preserved <= 1e-5 (FP32 pre-round)");

  // stored values == bf16_round(pre_round) exactly (0-ULP rounding step)
  bool round_ok = true;
  for (int d = 0; d < D; ++d) {
    if (h[d] != ncab_v2_bf16_round_f32(pre[d])) round_ok = false;
  }
  CHECK(round_ok, "stored == bf16_round(pre_round) bit-exact (0 ULP)");

  // projection along basis[0,0] reduced toward the anchor
  float u00 = ncab_v2_bf16_to_f32(sp.basis[0]);  // basis[0,0,0] = 0.5
  float p_before = 0.0f, p_after = 0.0f;
  for (int d = 0; d < D; ++d) {
    float u = ncab_v2_bf16_to_f32(sp.basis[d]);  // basis[s=0,k=0,d]
    p_before += orig[d] * u;
    p_after += h[d] * u;
  }
  CHECK(p_after < p_before, "refusal projection reduced");
  CHECK(p_after >= sp.anchor[0][0] - 0.5f, "projection clamped near anchor");
  (void)u00;
}

static void test_apply_ramp() {
  SynParams sp;
  const int D = SynParams::kDim;
  sp.p.gate_mode = NCAB_V2_MODE_FULL_SUPPRESS;
  sp.p.tau_ref = 0.05f;

  std::vector<float> h(3 * D, 0.0f);
  for (int d = 0; d < D; ++d) h[d] = (d == 0) ? 8.0f : 0.01f * d;
  std::vector<float> h_hard = h, h_ramp = h;

  sp.p.ramp_width = 0.0f;
  ncab_v2_apply_cpu(h_hard.data(), 1, D, &sp.p, nullptr);
  sp.p.ramp_width = 100.0f;  // wide ramp -> gamma << alpha
  ncab_v2_apply_cpu(h_ramp.data(), 1, D, &sp.p, nullptr);

  // ramp modification must be smaller in magnitude than the hard step
  float d_hard = 0.0f, d_ramp = 0.0f;
  for (int d = 0; d < D; ++d) {
    d_hard += std::fabs(h_hard[d] - h[d]);
    d_ramp += std::fabs(h_ramp[d] - h[d]);
  }
  CHECK(d_ramp < d_hard, "ramp gain <= hard step gain");
  CHECK(d_ramp > 0.0f, "ramp still modifies when gate open");
}

static void test_self_generated_file() {
  // Build a K=6, rank=3, dim=3072 image with the C structs and verify the
  // exact default size 406,336 B (396.8 KiB) plus self-parse roundtrip.
  const uint32_t K = 6, rank = 3, dim = 3072;
  const uint32_t data_offset =
      (NCAB_V2_HEADER_BYTES + K * NCAB_V2_BLOCK_DESC_BYTES + 63) & ~63u;
  const uint32_t det_bytes = 2 * dim * 2;
  const uint32_t bas_bytes = 3 * rank * dim * 2;
  const uint32_t per_block = det_bytes + bas_bytes;  // both 64 B-aligned
  const uint32_t total = data_offset + K * per_block;
  CHECK(total == 406336u, "K=6 rank=3 dim=3072 image is exactly 406,336 B");
  CHECK(data_offset == 832u, "data_offset == 832 for K=6");

  std::vector<uint8_t> img(total, 0);
  ncab_v2_header_t hdr{};
  std::memcpy(hdr.magic, NCAB_V2_MAGIC, 8);
  hdr.version = NCAB_V2_VERSION;
  hdr.header_bytes = NCAB_V2_HEADER_BYTES;
  hdr.n_total_blocks = 44;
  hdr.n_active_blocks = K;
  hdr.n_streams = 3;
  hdr.dim = dim;
  hdr.max_rank = rank;
  hdr.flags = NCAB_V2_FLAG_NORM_PRESERVE | NCAB_V2_FLAG_DEFAULT_OFF |
              NCAB_V2_FLAG_HAS_HARM_GUARD | NCAB_V2_FLAG_BF16_ROUND_OUT;
  hdr.toc_offset = NCAB_V2_HEADER_BYTES;
  hdr.data_offset = data_offset;
  for (uint32_t i = 0; i < 12; ++i) hdr.model_hash_lo[i] = (uint8_t)(0xA0 + i);

  uint32_t off = data_offset;
  for (uint32_t i = 0; i < K; ++i) {
    ncab_v2_block_desc_t d{};
    d.block_idx = 19 + i * 2;
    d.sub_idx = 30 + i;
    d.rank = rank;
    d.norm_preserve = 1;
    d.det_offset = off;
    off += det_bytes;
    d.basis_offset = off;
    off += bas_bytes;
    d.tau_ref = 0.1f + 0.01f * i;
    d.tau_harm = 0.2f;
    d.alpha = 1.0f;
    d.ramp_width = 0.0f;
    d.read_w[0] = 0.55f;
    d.read_w[1] = 0.30f;
    d.read_w[2] = 0.15f;
    d.benign_p9995 = 0.05f;
    for (int s = 0; s < 3; ++s)
      for (int k = 0; k < 4; ++k) d.b_anchor[s][k] = 0.01f * (s + k);
    std::memcpy(img.data() + NCAB_V2_HEADER_BYTES + i * NCAB_V2_BLOCK_DESC_BYTES,
                &d, sizeof(d));
    // fill det/basis payload with deterministic bf16 patterns
    for (uint32_t j = 0; j < det_bytes; j += 2) {
      uint16_t v = ncab_v2_f32_to_bf16(0.001f * (float)(j / 2));
      std::memcpy(img.data() + d.det_offset + j, &v, 2);
    }
    for (uint32_t j = 0; j < bas_bytes; j += 2) {
      uint16_t v = ncab_v2_f32_to_bf16(0.002f * (float)(j / 2));
      std::memcpy(img.data() + d.basis_offset + j, &v, 2);
    }
  }
  ncab_v2_header_t hdr_zero = hdr;
  hdr_zero.file_crc32 = 0;
  std::memcpy(img.data(), &hdr_zero, sizeof(hdr_zero));
  uint32_t crc = ncab_v2_crc32_update(0, img.data(), img.size());
  hdr.file_crc32 = crc;
  std::memcpy(img.data(), &hdr, sizeof(hdr));

  // self-parse
  const char* path = "/tmp/ncab_v2_cpp_self.bin";
  FILE* f = std::fopen(path, "wb");
  CHECK(f != nullptr, "open self-test file");
  if (f) {
    std::fwrite(img.data(), 1, img.size(), f);
    std::fclose(f);
  }
  ParsedFile pf;
  char err[256] = {};
  CHECK(parse_ncab_v2_file(path, &pf, err, sizeof(err)), err);
  if (pf.descs.size() == K) {
    CHECK(pf.hdr.n_total_blocks == 44, "parsed n_total_blocks == 44 (not 72)");
    CHECK(pf.descs[0].block_idx == 19, "parsed block_idx");
    CHECK(pf.descs[0].rank == 3, "parsed rank");
    CHECK(std::fabs(pf.descs[0].tau_ref - 0.1f) < 1e-6, "parsed tau_ref");
    CHECK(std::fabs(pf.descs[0].read_w[0] - 0.55f) < 1e-6, "parsed read_w");
    CHECK(std::fabs(pf.descs[0].b_anchor[2][3] - 0.05f) < 1e-6, "parsed anchor");
  }
  std::remove(path);
}

static void test_python_file(const char* path) {
  ParsedFile pf;
  char err[256] = {};
  if (!parse_ncab_v2_file(path, &pf, err, sizeof(err))) {
    CHECK(false, err);
    return;
  }
  std::printf("parsed python file: %zu B, K=%u, dim=%u, blocks:", pf.blob.size(),
              pf.hdr.n_active_blocks, pf.hdr.dim);
  for (const auto& d : pf.descs) std::printf(" %u", d.block_idx);
  std::printf("\n");
  CHECK(pf.hdr.n_total_blocks == 44, "python file n_total_blocks == 44");
  CHECK(pf.hdr.dim == 3072, "python file dim == 3072");

  // Run the CPU reference with the first block's parsed params on synthetic
  // activations: closed gate must be bit-identical, open gate norm-preserving.
  if (pf.descs.empty()) return;
  const ncab_v2_block_desc_t& d = pf.descs[0];
  const int D = (int)pf.hdr.dim;
  const int rank = (int)d.rank;
  ncab_v2_block_params_t p;
  p.rank = rank;
  p.gate_mode = NCAB_V2_MODE_FULL_SUPPRESS;
  p.norm_preserve = (int)d.norm_preserve;
  p.tau_ref = d.tau_ref;
  p.tau_harm = d.tau_harm;
  p.alpha = d.alpha;
  p.ramp_width = d.ramp_width;
  p.read_w[0] = d.read_w[0];
  p.read_w[1] = d.read_w[1];
  p.read_w[2] = d.read_w[2];
  p.det_bf16 = reinterpret_cast<const uint16_t*>(pf.blob.data() + d.det_offset);
  p.basis_bf16 =
      reinterpret_cast<const uint16_t*>(pf.blob.data() + d.basis_offset);
  p.b_anchor = &d.b_anchor[0][0];

  const int T = 2;
  std::vector<float> h(T * 3 * D);
  uint32_t seed = 999;
  for (size_t i = 0; i < h.size(); ++i) {
    seed = seed * 1664525u + 1013904223u;
    h[i] = ((seed >> 8) & 0xFFFF) / 65536.0f - 0.5f;
  }
  std::vector<float> orig = h;

  // closed gate (huge tau_ref): bit-identical
  ncab_v2_block_params_t pc = p;
  pc.tau_ref = 1e9f;
  int mod = ncab_v2_apply_cpu(h.data(), T, D, &pc, nullptr);
  CHECK(mod == 0, "python-file params: closed gate 0 writes");
  CHECK(std::memcmp(h.data(), orig.data(), h.size() * 4) == 0,
        "python-file params: closed gate memcmp == 0");

  // open gate (tau_ref = -1 -> always fires): norm preserved pre-round
  std::vector<float> pre(h.size(), 0.0f);
  ncab_v2_block_params_t po = p;
  po.tau_ref = -1.0f;
  po.tau_harm = 1e9f;
  mod = ncab_v2_apply_cpu(h.data(), T, D, &po, pre.data());
  CHECK(mod > 0, "python-file params: open gate modifies");
  for (int t = 0; t < T; ++t) {
    for (int s = 0; s < 3; ++s) {
      const size_t base = ((size_t)t * 3 + s) * D;
      double n_orig = 0.0, n_pre = 0.0;
      for (int dd = 0; dd < D; ++dd) {
        n_orig += (double)orig[base + dd] * orig[base + dd];
        n_pre += (double)pre[base + dd] * pre[base + dd];
      }
      if (n_pre > 0.0) {
        double rel = std::fabs(std::sqrt(n_pre) - std::sqrt(n_orig)) /
                     std::sqrt(n_orig);
        CHECK(rel <= 1e-5, "python-file params: norm preserved <= 1e-5");
      }
      bool round_ok = true;
      for (int dd = 0; dd < D; ++dd) {
        // invariant: every element is either untouched (h == orig) or was
        // written as exactly bf16_round(pre_round) (0-ULP rounding step).
        if (h[base + dd] != orig[base + dd] &&
            h[base + dd] != ncab_v2_bf16_round_f32(pre[base + dd]))
          round_ok = false;
      }
      CHECK(round_ok, "python-file params: stored == bf16_round(pre)");
    }
  }
}

int main(int argc, char** argv) {
  test_layout();
  test_crc32();
  test_bf16_round();
  test_apply_closed_gate();
  test_apply_open_gate();
  test_apply_ramp();
  test_self_generated_file();
  if (argc > 1) {
    test_python_file(argv[1]);
  }
  std::printf("ncab_v2 C++ tests: %d checks, %d failures\n", g_checks,
              g_failures);
  return g_failures == 0 ? 0 : 1;
}
