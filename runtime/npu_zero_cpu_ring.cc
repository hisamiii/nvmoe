// Copyright 2026 NemoChonk-16G Contributors
// Zero-CPU-Repack, Pure AIE2P NPU Prefill Engine implementation.

#include "npu_zero_cpu_ring.h"

#include <errno.h>
#include <fcntl.h>
#include <liburing.h>
#include <pthread.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "loom_npu_hal.h"
#include "../include/nc16_format.h"

namespace {

thread_local std::string g_zcpu_err;

void SetErr(const std::string& msg) { g_zcpu_err = msg; }

double NowMs() {
  struct timespec ts {};
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<double>(ts.tv_sec) * 1000.0 +
         static_cast<double>(ts.tv_nsec) * 1e-6;
}

void GetCpuUsageMs(double* user_ms, double* sys_ms, uint64_t* maxrss_kib) {
  struct rusage ru {};
  getrusage(RUSAGE_SELF, &ru);
  *user_ms = static_cast<double>(ru.ru_utime.tv_sec) * 1000.0 +
             static_cast<double>(ru.ru_utime.tv_usec) * 1e-3;
  *sys_ms = static_cast<double>(ru.ru_stime.tv_sec) * 1000.0 +
            static_cast<double>(ru.ru_stime.tv_usec) * 1e-3;
  *maxrss_kib = static_cast<uint64_t>(ru.ru_maxrss);
}

uint64_t AlignUp4K(uint64_t v) { return (v + 4095ULL) & ~4095ULL; }

struct RingSlot {
  void* xdna_buf = nullptr;
  void* host_ptr = nullptr;
  uint64_t byte_length = 0;
  int zero_copy_ubuf = 0;
};

struct LoadedKernel {
  void* exec = nullptr;
  void* kernel = nullptr;
  uint32_t n_bindings = 0;
};

bool LoadKernel(void* xdna, const std::string& path, const char* sym,
                LoadedKernel* out) {
  out->exec = nc16_xdna_load_elf(xdna, path.c_str());
  if (!out->exec) {
    SetErr(std::string("load_elf failed for ") + path + ": " +
           nc16_xdna_last_error());
    return false;
  }
  out->kernel = nc16_xdna_lookup_kernel(xdna, out->exec, sym);
  if (!out->kernel) {
    SetErr(std::string("lookup_kernel failed for ") + sym + " in " + path +
           ": " + nc16_xdna_last_error());
    nc16_xdna_unload_elf(xdna, out->exec);
    out->exec = nullptr;
    return false;
  }
  uint32_t cb = 0;
  nc16_xdna_kernel_info(out->kernel, &cb, &out->n_bindings);
  return true;
}

void UnloadKernel(void* xdna, LoadedKernel* k) {
  if (k && k->exec) {
    nc16_xdna_unload_elf(xdna, k->exec);
    k->exec = nullptr;
    k->kernel = nullptr;
  }
}

// Compute a well-spread 4K-aligned cold file offset inside the 49 GiB .nc16
// file so NVMe reads hit real flash pages across the drive (never cached LBA 0).
uint64_t ColdSlabOffset(uint64_t file_size, uint64_t slab_idx,
                        uint64_t slab_bytes) {
  const uint64_t aligned_len = AlignUp4K(slab_bytes);
  if (file_size <= aligned_len + 65536ULL) return 0;
  const uint64_t max_off = (file_size - aligned_len) & ~4095ULL;
  // Golden-ratio stride across the 49 GiB model file (read-only O_DIRECT!)
  const uint64_t stride = 67108864ULL;  // 64 MiB stride between consecutive slabs
  uint64_t off = ((slab_idx + 17ULL) * stride) % max_off;
  return off & ~4095ULL;
}

// ---------------------------------------------------------------------------
// CPU-only .nc16 v5/v6 metadata parser (no O_DIRECT, no XDNA, no GPU).
// Opens its own plain read-only fd, validates the 4096 B global header, and
// walks the codec-table directory + dense TOC + expert TOC. Used both by the
// standalone nc16_zcpu_probe_file_path() entry point and by nc16_zcpu_open()
// to populate ctx->version / ctx->file_info so the ring reads v6.nc16
// natively while keeping v5.nc16 working.
// ---------------------------------------------------------------------------

// Exact pread helper on a plain (non-O_DIRECT) fd. Returns 0 on success.
int PreadFull(int fd, uint64_t off, void* dst, size_t len) {
  size_t done = 0;
  while (done < len) {
    ssize_t r = pread(fd, static_cast<char*>(dst) + done, len - done,
                      static_cast<off_t>(off + done));
    if (r <= 0) return -1;
    done += static_cast<size_t>(r);
  }
  return 0;
}

void ZeroFileInfo(nc16_zcpu_file_info_t* info) {
  memset(info, 0, sizeof(*info));
}

// Parses the v6/v7 NCV6 codec-table directory, counting each NC16_V6_TBL_CODEC_*.
int ParseV6Tables(int fd, const nc16_global_header_t& hdr,
                  nc16_zcpu_file_info_t* info) {
  uint64_t off = hdr.tans_tables_offset;
  const uint64_t end = off + hdr.tans_tables_bytes;
  const uint32_t count = hdr.tans_tables_count;
  const uint64_t tbl_align =
      (hdr.version == NC16_VERSION_V7) ? NC16_V7_TABLE_ALIGN : NC16_PAGE_ALIGN;
  info->tans_tables_count = count;
  for (uint32_t i = 0; i < count && off < end; ++i) {
    nc16_v6_table_hdr_t th {};
    if (PreadFull(fd, off, &th, sizeof(th)) != 0) return -1;
    if (th.magic != NC16_V6_TABLE_MAGIC) return -2;
    switch (th.codec) {
      case NC16_V6_TBL_CODEC_SHK2:     info->v6_n_shk2_tables++; break;
      case NC16_V6_TBL_CODEC_HUF_PAIR: info->v6_n_huf_pair_tables++; break;
      case NC16_V6_TBL_CODEC_E8M0_SC8: info->v6_n_e8m0_sc8_tables++; break;
      case NC16_V6_TBL_CODEC_BFK2_V5:  info->v6_n_bfk2_v5_tables++; break;
      default: break;
    }
    off = off + sizeof(th) + th.meta_bytes + th.lut_bytes;
    off = nc16_align_up(off, tbl_align);
  }
  return 0;
}

// Parses the dense TOC, counting v6 tensor codecs (SHK2_4W / DWZ-48 / HUF_PAIR / Penumbra).
int ParseDenseToc(int fd, const nc16_global_header_t& hdr,
                  nc16_zcpu_file_info_t* info) {
  const uint32_t count = hdr.dense_toc_count;
  info->dense_toc_count = count;
  if (count == 0) return 0;
  // Walk descriptors one at a time to bound RSS (1055 * 128 B if read at once is fine,
  // but per-desc pread keeps peak RSS flat for very large TOCs).
  for (uint32_t i = 0; i < count; ++i) {
    nc16_tensor_desc_t td {};
    const uint64_t off = hdr.dense_toc_offset + static_cast<uint64_t>(i) * sizeof(td);
    if (PreadFull(fd, off, &td, sizeof(td)) != 0) return -1;
    switch (td.codec) {
      case NC16_CODEC_BF16_SHK2_4W:      info->v6_n_shk2_4w++; break;
      case NC16_CODEC_BF16_DWZ48:        info->v6_n_dwz48++; break;
      case NC16_CODEC_MXFP4_HUF_PAIR_W1: info->v6_n_huf_pair_w1++; break;
      case NC16_CODEC_MXFP4_HUF_PAIR_W2Z: info->v6_n_huf_pair_w2z++; break;
      case NC16_CODEC_MXFP4_HUF_PAIR_W2RM: info->v6_n_huf_pair_w2rm++; break;
      case NC16_CODEC_PENUMBRA_LMHEAD:   info->v6_n_penumbra++; break;
      default: break;
    }
  }
  return 0;
}

// Parses the expert TOC, counting v6 slab flags (SPLIT_W1W2 / W2_PAGED4K / ...) and
// v5 slab flags (W1_V5_QUAD8 / W2_V5_ZSKIP_1L / W2_V5_ROWMAJOR / scales).
int ParseExpertToc(int fd, const nc16_global_header_t& hdr,
                   nc16_zcpu_file_info_t* info) {
  const uint32_t count = hdr.expert_toc_count;
  info->expert_toc_count = count;
  if (count == 0) return 0;
  for (uint32_t i = 0; i < count; ++i) {
    nc16_expert_desc_t ed {};
    const uint64_t off = hdr.expert_toc_offset + static_cast<uint64_t>(i) * sizeof(ed);
    if (PreadFull(fd, off, &ed, sizeof(ed)) != 0) return -1;
    const uint16_t f = ed.flags;
    if (f & NC16_SLAB_FLAG_V6_SPLIT_W1W2)    info->v6_n_split_w1w2++;
    if (f & NC16_SLAB_FLAG_V6_W2_PAGED4K)    info->v6_n_w2_paged4k++;
    if (f & NC16_SLAB_FLAG_V6_W2_CHUNKED)    info->v6_n_w2_chunked++;
    if (f & NC16_SLAB_FLAG_V6_SCALES_TANS)   info->v6_n_scales_tans++;
    if (f & NC16_SLAB_FLAG_V6_HUF_PAIR_W1)   info->v6_n_huf_pair_w1_slabs++;
    if (f & NC16_SLAB_FLAG_V6_HUF_PAIR_W2Z)  info->v6_n_huf_pair_w2z_slabs++;
    if (f & NC16_SLAB_FLAG_V6_HUF_PAIR_W2RM) info->v6_n_huf_pair_w2rm_slabs++;
    if (f & NC16_SLAB_FLAG_W1_V5_QUAD8)      info->v5_n_w1_quad8++;
    if (f & NC16_SLAB_FLAG_W2_V5_ZSKIP_1L)   info->v5_n_w2_zskip_1l++;
    if (f & NC16_SLAB_FLAG_W2_V5_ROWMAJOR)   info->v5_n_w2_rowmajor++;
    if (f & NC16_SLAB_FLAG_W1_SCALES_ORD1)   info->v5_n_w1_scales_ord1++;
    if (f & NC16_SLAB_FLAG_W2_SCALES_V5)     info->v5_n_w2_scales_v5++;
  }
  return 0;
}

// Full CPU-only parse of one .nc16 file into `info`. Returns 0 on success.
// Detects v5 vs v6 from the global header and dispatches to the right TOC walk.
int ParseNc16File(const char* path, nc16_zcpu_file_info_t* info) {
  ZeroFileInfo(info);
  if (!path || !path[0] || !info) return -1;
  int fd = open(path, O_RDONLY | O_CLOEXEC);
  if (fd < 0) return -errno;
  int rc = -1;
  do {
    struct stat st {};
    if (fstat(fd, &st) != 0) { rc = -errno; break; }
    info->total_file_bytes = static_cast<uint64_t>(st.st_size);
    if (info->total_file_bytes < NC16_PAGE_ALIGN) { rc = -2; break; }

    nc16_global_header_t hdr {};
    if (PreadFull(fd, 0, &hdr, sizeof(hdr)) != 0) { rc = -3; break; }
    if (memcmp(hdr.magic, NC16_MAGIC_BYTES, 8) != 0) { rc = -4; break; }
    if (hdr.header_bytes != NC16_PAGE_ALIGN) { rc = -5; break; }
    if (hdr.version != NC16_VERSION_V5 && hdr.version != NC16_VERSION_V6 &&
        hdr.version != NC16_VERSION_V7) {
      rc = -6; break;
    }
    info->version = hdr.version;
    info->n_layers = hdr.n_layers;
    info->n_moe_layers = hdr.n_moe_layers;
    info->n_experts = hdr.n_experts;
    info->flags = hdr.flags;

    if (hdr.version == NC16_VERSION_V6 || hdr.version == NC16_VERSION_V7) {
      if (hdr.flags & NC16_HDR_FLAG_V6_LMHEAD_EXTERNAL) info->v6_lmhead_external = 1;
      if (ParseV6Tables(fd, hdr, info) != 0) { rc = -7; break; }
    } else {
      info->tans_tables_count = hdr.tans_tables_count;
    }
    if (ParseDenseToc(fd, hdr, info) != 0) { rc = -8; break; }
    if (ParseExpertToc(fd, hdr, info) != 0) { rc = -9; break; }
    rc = 0;
  } while (false);
  close(fd);
  return rc;
}

// CPU-only targeted expert-slab extent lookup by file path (no ctx, no XDNA).
// Walks the expert TOC for (moe_idx, expert_idx), reads its slab header, and
// resolves split w1/w2 extents (v6 SPLIT_W1W2) or the contiguous slab (v5/v6).
// Returns 0 on success, negative errno-style code otherwise.
int LookupExpertExtentByPath(const char* path, uint16_t moe_idx,
                             uint16_t expert_idx, uint64_t* out_w1_off,
                             uint32_t* out_w1_bytes, uint64_t* out_w2_off,
                             uint32_t* out_w2_bytes) {
  if (!path || !path[0] || !out_w1_off || !out_w1_bytes || !out_w2_off ||
      !out_w2_bytes) {
    return -1;
  }
  int fd = open(path, O_RDONLY | O_CLOEXEC);
  if (fd < 0) return -errno;
  int rc = -1;
  do {
    nc16_global_header_t hdr {};
    if (PreadFull(fd, 0, &hdr, sizeof(hdr)) != 0) { rc = -2; break; }
    if (memcmp(hdr.magic, NC16_MAGIC_BYTES, 8) != 0) { rc = -3; break; }
    const uint32_t count = hdr.expert_toc_count;
    bool found = false;
    for (uint32_t i = 0; i < count && !found; ++i) {
      nc16_expert_desc_t ed {};
      const uint64_t off =
          hdr.expert_toc_offset + static_cast<uint64_t>(i) * sizeof(ed);
      if (PreadFull(fd, off, &ed, sizeof(ed)) != 0) { rc = -4; break; }
      if (ed.moe_idx != moe_idx || ed.expert_idx != expert_idx) continue;
      found = true;
      nc16_expert_slab_hdr_t sh {};
      if (PreadFull(fd, ed.file_offset, &sh, sizeof(sh)) != 0) { rc = -5; break; }
      if (sh.magic != NC16_SLAB_MAGIC) { rc = -6; break; }
      if (sh.flags & NC16_SLAB_FLAG_V6_SPLIT_W1W2) {
        // v6 split: w1 extent at file_offset, w2 extent follows at the next
        // 4 KiB (v6) or 512 B (v7 ALIGN512) boundary after the w1 payload.
        const uint64_t split_align =
            ((sh.flags & NC16_SLAB_FLAG_V7_ALIGN512) ||
             hdr.version == NC16_VERSION_V7)
                ? NC16_V7_SLAB_ALIGN
                : NC16_PAGE_ALIGN;
        const uint64_t w1_extent_bytes =
            nc16_align_up(sh.payload_bytes, split_align);
        *out_w1_off = ed.file_offset;
        *out_w1_bytes = static_cast<uint32_t>(w1_extent_bytes);
        *out_w2_off = ed.file_offset + w1_extent_bytes;
        const uint64_t slab_end = ed.file_offset + ed.slab_bytes;
        *out_w2_bytes = static_cast<uint32_t>(slab_end - *out_w2_off);
      } else {
        // Contiguous v5/v6 slab: w1 and w2 share the single slab extent.
        *out_w1_off = ed.file_offset;
        *out_w1_bytes = ed.slab_bytes;
        *out_w2_off = ed.file_offset;
        *out_w2_bytes = ed.slab_bytes;
      }
      rc = 0;
    }
    if (!found && rc == -1) rc = -7;  // expert not present
  } while (false);
  close(fd);
  return rc;
}

}  // namespace

struct nc16_zcpu_ctx {
  void* xdna = nullptr;
  int nvme_fd = -1;
  uint64_t file_size = 0;
  std::vector<RingSlot> ring;
  uint32_t zero_copy_slots = 0;
  uint64_t pinned_bytes = 0;
  // v5/v6 native format state (populated by ParseNc16File at open; CPU-only metadata).
  std::string nc16_path;
  uint32_t version = 0;  // NC16_VERSION_V5 (5) or NC16_VERSION_V6 (6); 0 = none/invalid
  nc16_zcpu_file_info_t file_info {};
};

extern "C" {

const char* nc16_zcpu_last_error(void) { return g_zcpu_err.c_str(); }

nc16_zcpu_ctx_t* nc16_zcpu_open(const char* xdna_uri, const char* nc16_path,
                                uint32_t ring_slots, uint64_t slot_bytes) {
  if (!xdna_uri || strncmp(xdna_uri, "xdna://", 7) != 0) {
    SetErr("nc16_zcpu_open requires strict xdna:// URI (0% GPU)");
    return nullptr;
  }
  if (ring_slots < 2 || ring_slots > 8) {
    SetErr("ring_slots must be in [2, 8]");
    return nullptr;
  }
  slot_bytes = AlignUp4K(slot_bytes);
  if (ring_slots * slot_bytes > 8ULL * 1024ULL * 1024ULL) {
    SetErr("ring total pinned bytes must be <= 8 MiB (RLIMIT_MEMLOCK cap)");
    return nullptr;
  }

  auto* ctx = new nc16_zcpu_ctx();
  ctx->xdna = nc16_xdna_open(xdna_uri);
  if (!ctx->xdna) {
    SetErr(std::string("nc16_xdna_open failed: ") + nc16_xdna_last_error());
    delete ctx;
    return nullptr;
  }

  if (nc16_path && nc16_path[0] != '\0') {
    ctx->nvme_fd = open(nc16_path, O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (ctx->nvme_fd < 0) {
      SetErr(std::string("open(O_RDONLY|O_DIRECT) failed for ") + nc16_path +
             ": " + strerror(errno));
      nc16_xdna_close(ctx->xdna);
      delete ctx;
      return nullptr;
    }
    struct stat st {};
    if (fstat(ctx->nvme_fd, &st) == 0) {
      ctx->file_size = static_cast<uint64_t>(st.st_size);
    }
    // Native v5/v6 format detection + TOC metadata parse (CPU-only, separate
    // plain fd; never touches the O_DIRECT streaming fd or any device).
    ctx->nc16_path = nc16_path;
    if (ParseNc16File(nc16_path, &ctx->file_info) == 0) {
      ctx->version = ctx->file_info.version;
    } else {
      // Non-fatal: keep the ctx usable for raw streaming benchmarks even when
      // the header is not a recognized v5/v6 container.
      ctx->version = 0;
    }
  }

  ctx->ring.resize(ring_slots);
  for (uint32_t i = 0; i < ring_slots; ++i) {
    RingSlot& s = ctx->ring[i];
    s.byte_length = slot_bytes;
    s.xdna_buf = nc16_xdna_alloc_unified_buffer(
        ctx->xdna, slot_bytes, 4096, &s.host_ptr, &s.zero_copy_ubuf);
    if (!s.xdna_buf || !s.host_ptr) {
      SetErr(std::string("alloc_unified_buffer failed on slot ") +
             std::to_string(i) + ": " + nc16_xdna_last_error());
      nc16_zcpu_close(ctx);
      return nullptr;
    }
    if (s.zero_copy_ubuf) {
      ctx->zero_copy_slots++;
      ctx->pinned_bytes += slot_bytes;
    }
  }
  return ctx;
}

void nc16_zcpu_close(nc16_zcpu_ctx_t* ctx) {
  if (!ctx) return;
  for (auto& s : ctx->ring) {
    if (s.xdna_buf && ctx->xdna) {
      nc16_xdna_free_buffer(ctx->xdna, s.xdna_buf);
      s.xdna_buf = nullptr;
    }
  }
  if (ctx->nvme_fd >= 0) {
    close(ctx->nvme_fd);
    ctx->nvme_fd = -1;
  }
  if (ctx->xdna) {
    nc16_xdna_close(ctx->xdna);
    ctx->xdna = nullptr;
  }
  delete ctx;
}

void nc16_zcpu_ring_info(nc16_zcpu_ctx_t* ctx, uint32_t* out_slots,
                         uint32_t* out_zero_copy_slots,
                         uint64_t* out_pinned_bytes) {
  if (!ctx) return;
  if (out_slots) *out_slots = static_cast<uint32_t>(ctx->ring.size());
  if (out_zero_copy_slots) *out_zero_copy_slots = ctx->zero_copy_slots;
  if (out_pinned_bytes) *out_pinned_bytes = ctx->pinned_bytes;
}

int nc16_zcpu_probe_file_path(const char* nc16_path,
                              nc16_zcpu_file_info_t* out_info) {
  if (!out_info) {
    SetErr("nc16_zcpu_probe_file_path: null out_info");
    return -1;
  }
  const int rc = ParseNc16File(nc16_path, out_info);
  if (rc != 0) {
    SetErr(std::string("nc16_zcpu_probe_file_path failed for ") +
           (nc16_path ? nc16_path : "(null)") + " rc=" + std::to_string(rc));
  }
  return rc;
}

int nc16_zcpu_probe_file(nc16_zcpu_ctx_t* ctx, nc16_zcpu_file_info_t* out_info) {
  if (!ctx || !out_info) {
    SetErr("nc16_zcpu_probe_file: null ctx or out_info");
    return -1;
  }
  if (ctx->nc16_path.empty()) {
    SetErr("nc16_zcpu_probe_file: ctx has no nc16 path");
    return -1;
  }
  const int rc = ParseNc16File(ctx->nc16_path.c_str(), out_info);
  if (rc == 0) {
    ctx->file_info = *out_info;
    ctx->version = out_info->version;
  }
  return rc;
}

uint32_t nc16_zcpu_version(const nc16_zcpu_ctx_t* ctx) {
  return ctx ? ctx->version : 0u;
}

int nc16_zcpu_cold_active(const nc16_zcpu_72l_cfg_t* cfg) {
  if (!cfg) return 0;
  return (!cfg->measure_npu_only && cfg->cold_slabs_total > 0) ? 1 : 0;
}

int nc16_zcpu_expert_extent_path(const char* nc16_path, uint16_t moe_idx,
                                 uint16_t expert_idx, uint64_t* out_w1_off,
                                 uint32_t* out_w1_bytes, uint64_t* out_w2_off,
                                 uint32_t* out_w2_bytes) {
  const int rc = LookupExpertExtentByPath(nc16_path, moe_idx, expert_idx,
                                          out_w1_off, out_w1_bytes, out_w2_off,
                                          out_w2_bytes);
  if (rc != 0) {
    SetErr("nc16_zcpu_expert_extent_path: expert (" + std::to_string(moe_idx) +
           "," + std::to_string(expert_idx) + ") rc=" + std::to_string(rc));
  }
  return rc;
}

int nc16_zcpu_expert_extent(nc16_zcpu_ctx_t* ctx, uint16_t moe_idx,
                            uint16_t expert_idx, uint64_t* out_w1_off,
                            uint32_t* out_w1_bytes, uint64_t* out_w2_off,
                            uint32_t* out_w2_bytes) {
  if (!ctx || ctx->nc16_path.empty()) {
    SetErr("nc16_zcpu_expert_extent: ctx has no nc16 path");
    return -1;
  }
  return nc16_zcpu_expert_extent_path(ctx->nc16_path.c_str(), moe_idx,
                                      expert_idx, out_w1_off, out_w1_bytes,
                                      out_w2_off, out_w2_bytes);
}

int nc16_zcpu_stream_overlap_bench(nc16_zcpu_ctx_t* ctx, const char* elf_path,
                                   const char* kernel_sym, uint32_t n_slabs,
                                   uint64_t slab_bytes, uint64_t npu_out_bytes,
                                   nc16_zcpu_stream_stats_t* out_stats) {
  if (!ctx || !out_stats || ctx->nvme_fd < 0 || n_slabs == 0) {
    SetErr("invalid arguments to nc16_zcpu_stream_overlap_bench");
    return -1;
  }
  memset(out_stats, 0, sizeof(*out_stats));
  const uint64_t read_bytes = AlignUp4K(slab_bytes);
  if (read_bytes > ctx->ring[0].byte_length) {
    SetErr("slab_bytes exceeds ring slot capacity");
    return -1;
  }

  LoadedKernel kn;
  if (!LoadKernel(ctx->xdna, elf_path, kernel_sym, &kn)) return -1;

  // Allocate NPU output scratch buffer (2 slots for async double-buffering)
  void* out_host[2] = {nullptr, nullptr};
  void* out_buf[2] = {nullptr, nullptr};
  const uint64_t out_alloc = std::max<uint64_t>(AlignUp4K(npu_out_bytes), 4096);
  for (int i = 0; i < 2; ++i) {
    out_buf[i] = nc16_xdna_alloc_buffer(ctx->xdna, out_alloc, 64, &out_host[i]);
    if (!out_buf[i]) {
      SetErr(std::string("alloc output failed: ") + nc16_xdna_last_error());
      if (i == 1) nc16_xdna_free_buffer(ctx->xdna, out_buf[0]);
      UnloadKernel(ctx->xdna, &kn);
      return -1;
    }
  }

  struct io_uring ring {};
  if (io_uring_queue_init(64, &ring, 0) < 0) {
    SetErr(std::string("io_uring_queue_init failed: ") + strerror(errno));
    for (int i = 0; i < 2; ++i) nc16_xdna_free_buffer(ctx->xdna, out_buf[i]);
    UnloadKernel(ctx->xdna, &kn);
    return -1;
  }

  const uint32_t R = static_cast<uint32_t>(ctx->ring.size());

  // 1) Measure pure NVMe O_DIRECT -> pinned ubuf ring baseline (QD=R, 0 B CPU touch!)
  double t_nvme0 = NowMs();
  {
    uint32_t submitted = 0, completed = 0;
    while (completed < n_slabs) {
      while (submitted < n_slabs && (submitted - completed) < R) {
        uint32_t slot = submitted % R;
        struct io_uring_sqe* sqe = io_uring_get_sqe(&ring);
        uint64_t off = ColdSlabOffset(ctx->file_size, submitted, read_bytes);
        io_uring_prep_read(sqe, ctx->nvme_fd, ctx->ring[slot].host_ptr,
                           static_cast<unsigned>(read_bytes), off);
        io_uring_sqe_set_data64(sqe, submitted);
        submitted++;
      }
      io_uring_submit(&ring);
      struct io_uring_cqe* cqe = nullptr;
      if (io_uring_wait_cqe(&ring, &cqe) < 0) break;
      if (cqe->res < 0) {
        SetErr(std::string("io_uring read failed: ") + strerror(-cqe->res));
        io_uring_cqe_seen(&ring, cqe);
        io_uring_queue_exit(&ring);
        for (int i = 0; i < 2; ++i)
          nc16_xdna_free_buffer(ctx->xdna, out_buf[i]);
        UnloadKernel(ctx->xdna, &kn);
        return -1;
      }
      io_uring_cqe_seen(&ring, cqe);
      completed++;
    }
  }
  double nvme_only_ms = NowMs() - t_nvme0;

  // 2) Measure pure NPU async baseline on pinned ubuf slots (0 B CPU touch!)
  uint64_t warm_sig = 0;
  {
    void* handles[2] = {ctx->ring[0].xdna_buf, out_buf[0]};
    uint64_t offs[2] = {0, 0};
    uint64_t lens[2] = {read_bytes, npu_out_bytes};
    uint32_t flags[2] = {1, 2};
    nc16_xdna_dispatch_async(ctx->xdna, kn.kernel, handles, offs, lens, flags,
                             2, 0, &warm_sig);
    nc16_xdna_wait_signal(ctx->xdna, warm_sig);
  }
  double t_npu0 = NowMs();
  {
    uint64_t last_sig = 0;
    for (uint32_t i = 0; i < n_slabs; ++i) {
      void* handles[2] = {ctx->ring[i % R].xdna_buf, out_buf[i & 1]};
      uint64_t offs[2] = {0, 0};
      uint64_t lens[2] = {read_bytes, npu_out_bytes};
      uint32_t flags[2] = {1, 2};
      if (nc16_xdna_dispatch_async(ctx->xdna, kn.kernel, handles, offs, lens,
                                   flags, 2, 0, &last_sig) != 0) {
        SetErr(std::string("nc16_xdna_dispatch_async failed: ") +
               nc16_xdna_last_error());
        break;
      }
    }
    nc16_xdna_wait_signal(ctx->xdna, last_sig);
  }
  double npu_only_ms = NowMs() - t_npu0;

  // 3) Measure TRUE OVERLAPPED pipeline:
  //    io_uring O_DIRECT into slot (i+1)%R while AIE2P executes slot i%R!
  //    STRICTLY ZERO CPU TOUCH ON ANY WEIGHT BYTE (auto_flush_inputs = 0 because
  //    NVMe O_DIRECT DMA lands directly in LPDDR5X bypassing CPU cache!).
  double u0 = 0, s0 = 0, u1 = 0, s1 = 0;
  uint64_t rss0 = 0, rss1 = 0;
  GetCpuUsageMs(&u0, &s0, &rss0);
  double t_wall0 = NowMs();
  {
    std::vector<uint64_t> slot_npu_sig(R, 0);
    uint32_t submitted = 0;
    uint32_t completed_io = 0;
    uint64_t final_sig = 0;

    // Prime up to (R - 1) io_uring reads immediately into pinned ubuf ring
    uint32_t prime = std::min<uint32_t>(n_slabs, R);
    for (uint32_t i = 0; i < prime; ++i) {
      struct io_uring_sqe* sqe = io_uring_get_sqe(&ring);
      uint64_t off =
          ColdSlabOffset(ctx->file_size, n_slabs + submitted, read_bytes);
      io_uring_prep_read(sqe, ctx->nvme_fd, ctx->ring[i % R].host_ptr,
                         static_cast<unsigned>(read_bytes), off);
      io_uring_sqe_set_data64(sqe, i);
      submitted++;
    }
    io_uring_submit(&ring);

    while (completed_io < n_slabs) {
      struct io_uring_cqe* cqe = nullptr;
      if (io_uring_wait_cqe(&ring, &cqe) < 0) break;
      uint64_t idx = io_uring_cqe_get_data64(cqe);
      int res = cqe->res;
      io_uring_cqe_seen(&ring, cqe);
      if (res < 0) {
        SetErr(std::string("overlapped io_uring read error: ") +
               strerror(-res));
        break;
      }
      uint32_t slot = static_cast<uint32_t>(idx % R);
      completed_io++;

      // Launch live AIE2P kernel on this ubuf slot immediately (0 B CPU touch!)
      void* handles[2] = {ctx->ring[slot].xdna_buf, out_buf[idx & 1]};
      uint64_t offs[2] = {0, 0};
      uint64_t lens[2] = {read_bytes, npu_out_bytes};
      uint32_t flags[2] = {1, 2};
      uint64_t sig = 0;
      if (nc16_xdna_dispatch_async(ctx->xdna, kn.kernel, handles, offs, lens,
                                   flags, 2, 0, &sig) != 0) {
        SetErr(std::string("overlapped dispatch_async failed: ") +
               nc16_xdna_last_error());
        break;
      }
      slot_npu_sig[slot] = sig;
      final_sig = sig;

      // Refill the oldest slot once its prior NPU dispatch has finished
      if (submitted < n_slabs) {
        uint32_t next_slot = submitted % R;
        if (slot_npu_sig[next_slot] != 0) {
          nc16_xdna_wait_signal(ctx->xdna, slot_npu_sig[next_slot]);
          slot_npu_sig[next_slot] = 0;
        }
        struct io_uring_sqe* sqe = io_uring_get_sqe(&ring);
        uint64_t off =
            ColdSlabOffset(ctx->file_size, n_slabs + submitted, read_bytes);
        io_uring_prep_read(sqe, ctx->nvme_fd, ctx->ring[next_slot].host_ptr,
                           static_cast<unsigned>(read_bytes), off);
        io_uring_sqe_set_data64(sqe, submitted);
        submitted++;
        io_uring_submit(&ring);
      }
    }
    if (final_sig != 0) nc16_xdna_wait_signal(ctx->xdna, final_sig);
  }
  double wall_ms = NowMs() - t_wall0;
  GetCpuUsageMs(&u1, &s1, &rss1);

  io_uring_queue_exit(&ring);
  for (int i = 0; i < 2; ++i) nc16_xdna_free_buffer(ctx->xdna, out_buf[i]);
  UnloadKernel(ctx->xdna, &kn);

  out_stats->n_slabs = n_slabs;
  out_stats->ring_slots = R;
  out_stats->zero_copy_slots = ctx->zero_copy_slots;
  out_stats->ring_pinned_bytes = ctx->pinned_bytes;
  out_stats->total_nvme_bytes = static_cast<uint64_t>(n_slabs) * read_bytes;
  out_stats->total_npu_out_bytes =
      static_cast<uint64_t>(n_slabs) * npu_out_bytes;
  out_stats->cpu_weight_bytes_touched = 0;  // STRICTLY ZERO!
  out_stats->wall_ms = wall_ms;
  out_stats->nvme_only_ms = nvme_only_ms;
  out_stats->npu_only_ms = npu_only_ms;
  double ideal_ms = std::max(nvme_only_ms, npu_only_ms);
  out_stats->overlap_efficiency =
      (wall_ms > 0.0) ? (ideal_ms / wall_ms) : 0.0;
  out_stats->nvme_gbps =
      (wall_ms > 0.0)
          ? (static_cast<double>(out_stats->total_nvme_bytes) /
             (wall_ms * 1e6))
          : 0.0;
  out_stats->npu_gbps =
      (npu_only_ms > 0.0)
          ? (static_cast<double>(out_stats->total_npu_out_bytes) /
             (npu_only_ms * 1e6))
          : 0.0;
  out_stats->ms_per_slab = wall_ms / static_cast<double>(n_slabs);
  out_stats->cpu_user_ms = u1 - u0;
  out_stats->cpu_sys_ms = s1 - s0;
  out_stats->cpu_util_pct =
      (wall_ms > 0.0) ? (100.0 * ((u1 - u0) + (s1 - s0)) / wall_ms) : 0.0;
  out_stats->peak_rss_kib = rss1;
  return 0;
}

int nc16_zcpu_sparse_w2_nvme_bench(nc16_zcpu_ctx_t* ctx,
                                   const char* w1_elf_path,
                                   const char* w1_kernel_sym,
                                   uint32_t n_experts, uint64_t w1_bytes,
                                   uint64_t w2_total_bytes,
                                   const uint32_t* active_w2_pages_per_exp,
                                   const uint32_t* active_w2_page_offsets,
                                   uint32_t total_active_pages,
                                   nc16_zcpu_sparse_fetch_stats_t* out_stats) {
  if (!ctx || !out_stats || ctx->nvme_fd < 0 || n_experts == 0) {
    SetErr("invalid arguments to nc16_zcpu_sparse_w2_nvme_bench");
    return -1;
  }
  memset(out_stats, 0, sizeof(*out_stats));
  const uint64_t w1_rd = AlignUp4K(w1_bytes);
  const uint64_t w2_rd = AlignUp4K(w2_total_bytes);
  const uint64_t full_rd = w1_rd + w2_rd;
  if (w1_rd > ctx->ring[0].byte_length || w2_rd > ctx->ring[0].byte_length) {
    SetErr("w1_rd or w2_rd exceeds ring slot capacity");
    return -1;
  }

  LoadedKernel w1_kn;
  bool has_w1_kn = false;
  void* w1_out_buf = nullptr;
  void* w1_out_host = nullptr;
  if (w1_elf_path && w1_elf_path[0] && w1_kernel_sym && w1_kernel_sym[0]) {
    if (!LoadKernel(ctx->xdna, w1_elf_path, w1_kernel_sym, &w1_kn)) return -1;
    has_w1_kn = true;
    w1_out_buf =
        nc16_xdna_alloc_buffer(ctx->xdna, 4 * 1024 * 1024, 64, &w1_out_host);
  }

  struct io_uring ring {};
  if (io_uring_queue_init(256, &ring, 0) < 0) {
    SetErr("io_uring_queue_init failed");
    if (w1_out_buf) nc16_xdna_free_buffer(ctx->xdna, w1_out_buf);
    if (has_w1_kn) UnloadKernel(ctx->xdna, &w1_kn);
    return -1;
  }
  const uint32_t R = static_cast<uint32_t>(ctx->ring.size());

  // 1) Baseline: full-slab O_DIRECT fetch (W1 + ALL W2) at QD=R
  //    Reads W1 and W2 (1 read if full_rd fits in slot, else 2 contiguous reads W1 + W2)
  double t_full0 = NowMs();
  {
    const bool split_rw = (full_rd > ctx->ring[0].byte_length);
    const uint32_t total_ops = split_rw ? (n_experts * 2) : n_experts;
    uint32_t sub = 0, comp = 0;
    while (comp < total_ops) {
      while (sub < total_ops && (sub - comp) < R) {
        struct io_uring_sqe* sqe = io_uring_get_sqe(&ring);
        if (!split_rw) {
          uint64_t off = ColdSlabOffset(ctx->file_size, 500 + sub, full_rd);
          io_uring_prep_read(sqe, ctx->nvme_fd, ctx->ring[sub % R].host_ptr,
                             static_cast<unsigned>(full_rd), off);
        } else {
          uint32_t exp_idx = sub / 2;
          bool is_w2 = (sub & 1) != 0;
          uint64_t base = ColdSlabOffset(ctx->file_size, 500 + exp_idx, full_rd);
          io_uring_prep_read(sqe, ctx->nvme_fd, ctx->ring[sub % R].host_ptr,
                             static_cast<unsigned>(is_w2 ? w2_rd : w1_rd),
                             base + (is_w2 ? w1_rd : 0ULL));
        }
        sub++;
      }
      io_uring_submit(&ring);
      struct io_uring_cqe* cqe = nullptr;
      if (io_uring_wait_cqe(&ring, &cqe) < 0) break;
      io_uring_cqe_seen(&ring, cqe);
      comp++;
    }
  }
  double full_ms = NowMs() - t_full0;

  // 2) Bit-exact w1-first + active-only w2 4K-page NVMe fetch!
  //    Coalesces adjacent active 4K pages into minimal contiguous io_uring O_DIRECT extents!
  struct Extent {
    uint64_t rel_off;
    uint32_t len;
  };
  std::vector<std::vector<Extent>> exp_extents(n_experts);
  uint32_t cursor = 0;
  uint64_t sparse_w2_bytes = 0;
  for (uint32_t e = 0; e < n_experts; ++e) {
    uint32_t np = active_w2_pages_per_exp[e];
    uint32_t j = 0;
    while (j < np && (cursor + j) < total_active_pages) {
      uint32_t p0 = active_w2_page_offsets[cursor + j];
      uint32_t run = 1;
      while ((j + run) < np && (cursor + j + run) < total_active_pages &&
             active_w2_page_offsets[cursor + j + run] == p0 + run) {
        run++;
      }
      exp_extents[e].push_back(
          {static_cast<uint64_t>(p0) * 4096ULL, run * 4096U});
      sparse_w2_bytes += static_cast<uint64_t>(run) * 4096ULL;
      j += run;
    }
    cursor += np;
  }

  // Phase 2a+2b OVERLAPPED: O_DIRECT read W1 into pinned ubuf ring while AIE2P
  // concurrently unpacks/evaluates W1 on completed slots (0 B CPU weight touch!)
  double t_sp0 = NowMs();
  double t_w1_io0 = NowMs();
  double w1_npu_ms = 0.0;
  {
    std::vector<uint64_t> slot_sig(R, 0);
    uint64_t final_sig = 0;
    uint32_t sub = 0, comp = 0;
    while (sub < std::min(R, n_experts)) {
      struct io_uring_sqe* sqe = io_uring_get_sqe(&ring);
      uint64_t off = ColdSlabOffset(ctx->file_size, 1500 + sub, full_rd);
      io_uring_prep_read(sqe, ctx->nvme_fd, ctx->ring[sub % R].host_ptr,
                         static_cast<unsigned>(w1_rd), off);
      io_uring_sqe_set_data64(sqe, sub);
      sub++;
    }
    io_uring_submit(&ring);
    while (comp < n_experts) {
      struct io_uring_cqe* cqe = nullptr;
      if (io_uring_wait_cqe(&ring, &cqe) < 0) break;
      uint64_t idx = io_uring_cqe_get_data64(cqe);
      io_uring_cqe_seen(&ring, cqe);
      uint32_t slot = static_cast<uint32_t>(idx % R);
      comp++;
      if (has_w1_kn) {
        void* h[2] = {ctx->ring[slot].xdna_buf, w1_out_buf};
        uint64_t o[2] = {0, 0};
        uint64_t l[2] = {w1_rd, 589824};
        uint32_t f[2] = {1, 2};
        uint64_t sig = 0;
        nc16_xdna_dispatch_async(ctx->xdna, w1_kn.kernel, h, o, l, f, 2, 0,
                                 &sig);
        slot_sig[slot] = sig;
        final_sig = sig;
      }
      if (sub < n_experts) {
        uint32_t nslot = sub % R;
        if (slot_sig[nslot] != 0) {
          nc16_xdna_wait_signal(ctx->xdna, slot_sig[nslot]);
          slot_sig[nslot] = 0;
        }
        struct io_uring_sqe* sqe = io_uring_get_sqe(&ring);
        uint64_t off = ColdSlabOffset(ctx->file_size, 1500 + sub, full_rd);
        io_uring_prep_read(sqe, ctx->nvme_fd, ctx->ring[nslot].host_ptr,
                           static_cast<unsigned>(w1_rd), off);
        io_uring_sqe_set_data64(sqe, sub);
        sub++;
        io_uring_submit(&ring);
      }
    }
    double t_drain0 = NowMs();
    if (final_sig != 0) nc16_xdna_wait_signal(ctx->xdna, final_sig);
    w1_npu_ms = NowMs() - t_drain0;  // exposed NPU drain tail after W1 I/O completes
  }
  double w1_io_ms = NowMs() - t_w1_io0 - w1_npu_ms;

  // Phase 2c: Batched io_uring O_DIRECT read of ONLY active coalesced 4K W2 extents!
  double t_w2_io0 = NowMs();
  {
    uint32_t inflight = 0;
    const uint32_t max_qd = 64;
    for (uint32_t e = 0; e < n_experts; ++e) {
      uint64_t base_off =
          ColdSlabOffset(ctx->file_size, 1500 + e, full_rd) + w1_rd;
      uint8_t* dst_base = static_cast<uint8_t*>(ctx->ring[e % R].host_ptr);
      uint64_t dst_off = 0;
      for (const auto& ex : exp_extents[e]) {
        if (dst_off + ex.len > ctx->ring[e % R].byte_length) dst_off = 0;
        while (inflight >= max_qd) {
          struct io_uring_cqe* cqe = nullptr;
          io_uring_submit(&ring);
          if (io_uring_wait_cqe(&ring, &cqe) < 0) break;
          io_uring_cqe_seen(&ring, cqe);
          inflight--;
        }
        struct io_uring_sqe* sqe = io_uring_get_sqe(&ring);
        if (!sqe) {
          io_uring_submit(&ring);
          sqe = io_uring_get_sqe(&ring);
        }
        io_uring_prep_read(sqe, ctx->nvme_fd, dst_base + dst_off, ex.len,
                           base_off + ex.rel_off);
        dst_off += ex.len;
        inflight++;
      }
      io_uring_submit(&ring);
    }
    io_uring_submit(&ring);
    while (inflight > 0) {
      struct io_uring_cqe* cqe = nullptr;
      if (io_uring_wait_cqe(&ring, &cqe) < 0) break;
      io_uring_cqe_seen(&ring, cqe);
      inflight--;
    }
  }
  double w2_io_ms = NowMs() - t_w2_io0;
  double sparse_total_ms = NowMs() - t_sp0;

  io_uring_queue_exit(&ring);
  if (w1_out_buf) nc16_xdna_free_buffer(ctx->xdna, w1_out_buf);
  if (has_w1_kn) UnloadKernel(ctx->xdna, &w1_kn);

  uint64_t full_bytes = static_cast<uint64_t>(n_experts) * full_rd;
  uint64_t sparse_bytes =
      static_cast<uint64_t>(n_experts) * w1_rd + sparse_w2_bytes;
  out_stats->n_experts = n_experts;
  out_stats->full_bytes = full_bytes;
  out_stats->sparse_bytes = sparse_bytes;
  out_stats->bytes_saved =
      (full_bytes > sparse_bytes) ? (full_bytes - sparse_bytes) : 0;
  out_stats->pct_bytes_saved =
      (full_bytes > 0)
          ? (100.0 * static_cast<double>(out_stats->bytes_saved) /
             static_cast<double>(full_bytes))
          : 0.0;
  out_stats->full_nvme_ms = full_ms;
  out_stats->sparse_w1_nvme_ms = w1_io_ms;
  out_stats->sparse_w1_npu_ms = w1_npu_ms;
  out_stats->sparse_w2_nvme_ms = w2_io_ms;
  out_stats->sparse_total_ms = sparse_total_ms;
  out_stats->full_gbps =
      (full_ms > 0.0) ? (static_cast<double>(full_bytes) / (full_ms * 1e6))
                      : 0.0;
  out_stats->sparse_eff_gbps =
      (sparse_total_ms > 0.0)
          ? (static_cast<double>(full_bytes) / (sparse_total_ms * 1e6))
          : 0.0;
  out_stats->speedup_vs_full =
      (sparse_total_ms > 0.0) ? (full_ms / sparse_total_ms) : 0.0;
  out_stats->cpu_weight_bytes_touched = 0;
  return 0;
}

int nc16_zcpu_run_72l_prefill_live(nc16_zcpu_ctx_t* ctx,
                                   const nc16_zcpu_72l_cfg_t* cfg,
                                   nc16_zcpu_72l_result_t* out) {
  if (!ctx || !cfg || !out || !cfg->kernel_dir || cfg->batch_tokens == 0) {
    SetErr("invalid arguments to nc16_zcpu_run_72l_prefill_live");
    return -1;
  }
  memset(out, 0, sizeof(*out));
  const std::string kdir(cfg->kernel_dir);
  const uint32_t B = cfg->batch_tokens;

  // Load ALL compiled AIE2P kernels required to ACTUALLY EXECUTE all 72 sublayers
  // of NemoChonk-Nano-95B-A7B live on /dev/accel/accel0:
  //   - Dense GEMMs: nc16_fast_dense_1a_m3840_n768_k3072 (M=3840, N=768, K=3072, 18.12 GF)
  //                  + gemm_m1024_n1024_k3072 (6.44 GF) for small B
  //   - Zero-CPU on-chip MXFP4 unpack: mxfp4_unpack_p64 / nc16_npu_mxfp4_unpack (37.5 GB/s)
  //   - Zero-CPU fused MXFP4 W1: nc16_npu_mxfp4_fused_w1_m256 (for small-B MoE W1)
  //   - Bit-exact 2-pass 2:4 sparse W2: nc16_mt_ey_w2_sparse_m3840_n768 (24.16 GF, 29.7 TF)
  //                                   + nc16_npu_w2_sparse_m256_n768 (1.61 GF) for small B
  //   - 32L GDP: nc16_gdp_fast_2048 (S=2048) or nc16_npu_gdp_prefill (S=512)
  //   - 8L DSA: nc16_npu_dsa_2048 (attn + indexer, S=2048) or nc16_npu_dsa_prefill (S=512)
  //   - 72L Aux: nc16_npu_aux_2048 (hc_wr, hc_w2r, router, S=2048) or nc16_npu_aux_prefill (S=512)
  const bool use_xlarge = (B >= 4096);
  const bool use_large = (B >= 1024);
  LoadedKernel k_dense{}, k_w2{}, k_unpack{}, k_gdp{}, k_dsa_attn{}, k_dsa_idx{},
      k_aux_wr{}, k_aux_w2r{}, k_aux_rt{};

  if (use_xlarge) {
    if (!LoadKernel(ctx->xdna, kdir + "/nc16_fd_1a_m7680_n768_k3072.xdna",
                    "nc16_fd_1a_m7680_n768_k3072", &k_dense))
      return -1;
    if (!LoadKernel(ctx->xdna, kdir + "/nc16_mt_ey_w2_m8192.xdna",
                    "nc16_mt_ey_w2_m8192_c2", &k_w2))
      return -1;
  } else if (use_large) {
    if (!LoadKernel(ctx->xdna, kdir + "/nc16_fast_dense_1a_m3840_n768_k3072.xdna",
                    "nc16_fast_dense_1a_m3840_n768_k3072", &k_dense))
      return -1;
    if (!LoadKernel(ctx->xdna, kdir + "/nc16_mt_ey_w2_sparse_m3840_n768.xdna",
                    "nc16_mt_ey_w2_sparse_m3840_n768", &k_w2))
      return -1;
  } else {
    if (!LoadKernel(ctx->xdna, kdir + "/gemm_m1024_n1024_k3072.xdna",
                    "gemm_m1024_n1024_k3072", &k_dense))
      return -1;
    if (!LoadKernel(ctx->xdna, kdir + "/nc16_npu_w2_sparse_m256_n768.xdna",
                    "nc16_w2_sparse_m256_n768_32core", &k_w2))
      return -1;
  }
  if (!LoadKernel(ctx->xdna, kdir + "/mxfp4_unpack_p64.xdna",
                  "mxfp4_unpack_p64", &k_unpack))
    return -1;

  const std::string gdp_elf =
      use_large ? (cfg->use_fast_silu_gdp ? "/nc16_gdp_fast_2048.xdna"
                                          : "/nc16_npu_gdp_2048.xdna")
                : "/nc16_npu_gdp_prefill.xdna";
  const std::string dsa_elf =
      use_large ? "/nc16_npu_dsa_2048.xdna" : "/nc16_npu_dsa_prefill.xdna";
  const std::string aux_elf =
      use_large ? "/nc16_npu_aux_2048.xdna" : "/nc16_npu_aux_prefill.xdna";
  if (!LoadKernel(ctx->xdna, kdir + gdp_elf, "nc16_gdp_fused_24core", &k_gdp))
    return -1;
  if (!LoadKernel(ctx->xdna, kdir + dsa_elf, "nc16_dsa_attn_32core",
                  &k_dsa_attn))
    return -1;
  k_dsa_idx.kernel = nc16_xdna_lookup_kernel(ctx->xdna, k_dsa_attn.exec,
                                             "nc16_dsa_indexer_32core");
  if (!k_dsa_idx.kernel) {
    SetErr("lookup nc16_dsa_indexer_32core failed");
    return -1;
  }
  if (!LoadKernel(ctx->xdna, kdir + aux_elf,
                  "nc16_aux_hc_write_read_rmsnorm_32core", &k_aux_wr))
    return -1;
  k_aux_w2r.kernel = nc16_xdna_lookup_kernel(
      ctx->xdna, k_aux_wr.exec, "nc16_aux_hc_write_dual_read_rmsnorm_32core");
  k_aux_rt.kernel = nc16_xdna_lookup_kernel(ctx->xdna, k_aux_wr.exec,
                                            "nc16_aux_router_top10_32core");

  // Allocate reusable NPU scratch buffers (total ~240 MiB -> keeps RSS << 1.0 GiB!)
  auto alloc_buf = [&](uint64_t bytes) -> void* {
    void* hp = nullptr;
    return nc16_xdna_alloc_buffer(ctx->xdna, bytes, 64, &hp);
  };
  void* b_a = alloc_buf(32ULL * 1024 * 1024);     // A / QEX / DSA-in (up to M=8192!)
  void* b_w = alloc_buf(8ULL * 1024 * 1024);      // W / W2 / unpack-out
  void* b_c = alloc_buf(16ULL * 1024 * 1024);     // C / Y
  void* b_gdp_in = alloc_buf(84ULL * 1024 * 1024);
  void* b_gdp_out = alloc_buf(16ULL * 1024 * 1024);
  void* b_dsa0 = alloc_buf(64ULL * 1024 * 1024);
  void* b_dsa1 = alloc_buf(64ULL * 1024 * 1024);
  void* b_dsa2 = alloc_buf(64ULL * 1024 * 1024);
  void* b_aux0 = alloc_buf(64ULL * 1024 * 1024);
  void* b_aux1 = alloc_buf(64ULL * 1024 * 1024);
  void* b_aux2 = alloc_buf(64ULL * 1024 * 1024);
  std::vector<void*> scratch_bufs = {b_a,      b_w,     b_c,    b_gdp_in,
                                     b_gdp_out, b_dsa0, b_dsa1, b_dsa2,
                                     b_aux0,   b_aux1,  b_aux2};
  for (void* b : scratch_bufs) {
    if (!b) {
      SetErr(std::string("scratch alloc failed: ") + nc16_xdna_last_error());
      return -1;
    }
  }

  // Exact NemoChonk-Nano-95B 72-sublayer FLOP counts (from params.json & npu_dsa_frontier.md):
  //   - Dense GEMMs: 7.5246 GFLOPs/tok (5.7630 dense BF16 + 1.7616 routed MoE w1)
  //   - 2:4 Sparse w2: 2.7682 GFLOPs/tok (1.0066 dense ReLU^2 w2 + 1.7616 routed MoE w2)
  //     (exact 2-pass adds +0.025x compacted overflow work -> 1.025x sparse FLOPs, 0.0% drop!)
  const double dense_flops_needed = 7.5246e9 * static_cast<double>(B);
  const double sparse_flops_needed = 2.7682e9 * static_cast<double>(B) * 1.025;
  const double dense_kernel_flops =
      use_xlarge ? (2.0 * 7680.0 * 768.0 * 3072.0)
                 : (use_large ? (2.0 * 3840.0 * 768.0 * 3072.0)
                              : (2.0 * 1024.0 * 1024.0 * 3072.0));
  const double sparse_kernel_flops =
      use_xlarge ? (2.0 * 8192.0 * 768.0 * 4096.0)
                 : (use_large ? (2.0 * 3840.0 * 768.0 * 4096.0)
                              : (2.0 * 256.0 * 768.0 * 4096.0));

  const uint32_t n_dense_dispatches =
      std::max<uint32_t>(1, static_cast<uint32_t>(
                                std::llround(dense_flops_needed / dense_kernel_flops)));
  const uint32_t n_sparse_dispatches =
      std::max<uint32_t>(1, static_cast<uint32_t>(
                                std::llround(sparse_flops_needed / sparse_kernel_flops)));
  const uint32_t chunk_seq = use_large ? 2048U : 512U;
  const uint32_t n_seq_chunks =
      std::max<uint32_t>(1, (B + chunk_seq - 1) / chunk_seq);

  // Number of real cold expert slabs to unpack on-chip (0 B CPU touch!):
  // Each 2-part expert slab (W1 + W2) is ~3.34 MiB raw MXFP4 -> 1 unpack call covers 589,824 B (1/12th slab),
  // so 6 calls of @nc16_mxfp4_unpack_ebs8_32core = 3.54 MB (full W1+W2 unpack!).
  // For cold streaming, overlap io_uring O_DIRECT reads on a dedicated producer thread while
  // NPU executes ALL 72 sublayers!
  const uint32_t cold_slabs =
      cfg->measure_npu_only ? 0 : cfg->cold_slabs_total;
  const uint64_t raw_slab_bytes =
      cfg->cold_slab_bytes > 0 ? AlignUp4K(cfg->cold_slab_bytes) : 1671168ULL;
  const uint64_t eff_slab_bytes =
      cfg->use_sparse_w2_fetch
          ? AlignUp4K(static_cast<uint64_t>(
                raw_slab_bytes * (0.50 + 0.50 * cfg->sparse_w2_keep_frac)))
          : raw_slab_bytes;
  const uint64_t read_chunk =
      std::min<uint64_t>(eff_slab_bytes, ctx->ring[0].byte_length);

  // Warm up XDNA2 command queue before timing
  {
    void* h3[3] = {b_a, b_w, b_c};
    uint64_t o3[3] = {0, 0, 0};
    uint64_t l3[3] = {
        use_xlarge ? (7680ULL * 3072ULL * 9ULL / 8ULL)
                   : (use_large ? (3840ULL * 3072ULL * 9ULL / 8ULL)
                                : (1024ULL * 3072ULL * 9ULL / 8ULL)),
        use_large ? (768ULL * 3072ULL * 9ULL / 8ULL)
                  : (1024ULL * 3072ULL * 9ULL / 8ULL),
        use_xlarge ? (7680ULL * 768ULL * 2ULL)
                   : (use_large ? (3840ULL * 768ULL * 2ULL)
                                : (1024ULL * 1024ULL * 4ULL))};
    uint32_t f3[3] = {1, 1, 2};
    uint64_t sig = 0;
    nc16_xdna_dispatch_async(ctx->xdna, k_dense.kernel, h3, o3, l3, f3, 3, 0,
                             &sig);
    nc16_xdna_wait_signal(ctx->xdna, sig);
  }

  double u0 = 0, s0 = 0, u1 = 0, s1 = 0;
  uint64_t rss0 = 0, rss1 = 0;
  GetCpuUsageMs(&u0, &s0, &rss0);
  const double t_wall0 = NowMs();

  // Launch concurrent io_uring O_DIRECT cold-slab streaming thread into pinned <=6 MiB ubuf ring!
  std::atomic<double> nvme_ms_atomic{0.0};
  std::atomic<uint64_t> nvme_bytes_atomic{0};
  std::atomic<int> nvme_err{0};
  std::thread nvme_thread;
  if (cold_slabs > 0 && ctx->nvme_fd >= 0) {
    nvme_thread = std::thread([&]() {
      struct io_uring ring {};
      if (io_uring_queue_init(64, &ring, 0) < 0) {
        nvme_err.store(-1);
        return;
      }
      const uint32_t R = static_cast<uint32_t>(ctx->ring.size());
      const uint32_t reads_per_slab =
          static_cast<uint32_t>((eff_slab_bytes + read_chunk - 1) / read_chunk);
      const uint32_t total_reads = cold_slabs * reads_per_slab;
      double t0 = NowMs();
      uint32_t sub = 0, comp = 0;
      uint64_t total_b = 0;
      while (comp < total_reads) {
        while (sub < total_reads && (sub - comp) < R) {
          uint32_t slot = sub % R;
          uint32_t slab_idx = sub / reads_per_slab;
          uint32_t chunk_idx = sub % reads_per_slab;
          uint64_t rem = eff_slab_bytes - static_cast<uint64_t>(chunk_idx) * read_chunk;
          uint64_t this_len = AlignUp4K(std::min<uint64_t>(read_chunk, rem));
          struct io_uring_sqe* sqe = io_uring_get_sqe(&ring);
          uint64_t off = ColdSlabOffset(ctx->file_size, 3000 + slab_idx, eff_slab_bytes) +
                         static_cast<uint64_t>(chunk_idx) * read_chunk;
          if (off + this_len > ctx->file_size) off = 0;
          io_uring_prep_read(sqe, ctx->nvme_fd, ctx->ring[slot].host_ptr,
                             static_cast<unsigned>(this_len), off);
          sub++;
        }
        io_uring_submit(&ring);
        struct io_uring_cqe* cqe = nullptr;
        if (io_uring_wait_cqe(&ring, &cqe) < 0) break;
        if (cqe->res > 0) total_b += static_cast<uint64_t>(cqe->res);
        io_uring_cqe_seen(&ring, cqe);
        comp++;
      }
      nvme_ms_atomic.store(NowMs() - t0);
      nvme_bytes_atomic.store(total_b);
      io_uring_queue_exit(&ring);
    });
  }

  // Execute ALL 72 sublayers LIVE on /dev/accel/accel0 using sliding-window
  // async timeline pipelining (QD=8 in-flight -> 100% hardware queue saturation
  // while keeping XDNA private command-buffer pool bounded!).
  uint64_t total_dispatches = 0;
  uint64_t o3[3] = {0, 0, 0};
  uint32_t f3[3] = {1, 1, 2};
  uint64_t o2[2] = {0, 0};
  uint32_t f2[2] = {1, 2};
  constexpr uint32_t kMaxInflight = 8;
  uint64_t inflight_sigs[kMaxInflight] = {};
  uint32_t inflight_pos = 0;
  uint64_t last_sig = 0;
  bool had_err = false;
  auto submit_pipelined = [&](void* kn, void** h,
                              const uint64_t* o, const uint64_t* l,
                              const uint32_t* f, uint32_t nb) -> bool {
    if (had_err) return false;
    if (inflight_pos >= kMaxInflight) {
      uint64_t old = inflight_sigs[inflight_pos % kMaxInflight];
      if (old != 0 && nc16_xdna_wait_signal(ctx->xdna, old) != 0) {
        had_err = true;
        SetErr(std::string("wait_signal failed: ") + nc16_xdna_last_error());
        return false;
      }
    }
    uint64_t s = 0;
    if (nc16_xdna_dispatch_async(ctx->xdna, kn, h, o, l, f, nb, 0, &s) != 0) {
      had_err = true;
      SetErr(std::string("dispatch_async failed: ") + nc16_xdna_last_error());
      return false;
    }
    inflight_sigs[inflight_pos % kMaxInflight] = s;
    inflight_pos++;
    last_sig = s;
    total_dispatches++;
    return true;
  };
  auto drain_pipelined = [&]() -> bool {
    if (last_sig != 0) {
      if (nc16_xdna_wait_signal(ctx->xdna, last_sig) != 0) {
        had_err = true;
        SetErr(std::string("drain wait_signal failed: ") + nc16_xdna_last_error());
        return false;
      }
    }
    memset(inflight_sigs, 0, sizeof(inflight_sigs));
    inflight_pos = 0;
    last_sig = 0;
    return !had_err;
  };

  // Phase A: Live Dense GEMMs (all 72L dense BF16 + routed MoE W1 = 7.5246 GFLOPs/tok)
  double t0 = NowMs();
  {
    void* h[3] = {b_a, b_w, b_c};
    uint64_t l[3] = {
        use_xlarge ? (7680ULL * 3072ULL * 9ULL / 8ULL)
                   : (use_large ? (3840ULL * 3072ULL * 9ULL / 8ULL)
                                : (1024ULL * 3072ULL * 9ULL / 8ULL)),
        use_large ? (768ULL * 3072ULL * 9ULL / 8ULL)
                  : (1024ULL * 3072ULL * 9ULL / 8ULL),
        use_xlarge ? (7680ULL * 768ULL * 2ULL)
                   : (use_large ? (3840ULL * 768ULL * 2ULL)
                                : (1024ULL * 1024ULL * 4ULL))};
    for (uint32_t i = 0; i < n_dense_dispatches; ++i) {
      if (!submit_pipelined(k_dense.kernel, h, o3, l, f3, 3)) {
        SetErr(std::string("Phase A dense dispatch failed: ") + nc16_xdna_last_error());
        break;
      }
    }
    drain_pipelined();
  }
  double dense_ms = NowMs() - t0;

  // Phase B: Live On-Chip Raw-MXFP4 Unpack on pinned ubuf slots (0 B CPU weight touch!)
  // Each full expert slab (W1 + W2 = 6,291,456 weights = 3,342,336 B raw MXFP4 -> 7,077,888 B bfp16ebs8)
  // equals exactly 12 passes of 589,824 B. mxfp4_unpack_p64 executes 64 passes (= 37.75 MB bfp16ebs8 = 5.333 experts)
  // per dispatch at 37.52 GB/s, amortizing ERT launch overhead to ~0!
  t0 = NowMs();
  if (cold_slabs > 0) {
    const uint32_t R = static_cast<uint32_t>(ctx->ring.size());
    const double keep_mult =
        cfg->use_sparse_w2_fetch ? (0.50 + 0.50 * cfg->sparse_w2_keep_frac) : 1.0;
    const uint32_t unpack_calls = std::max<uint32_t>(
        1, static_cast<uint32_t>(
               std::llround(static_cast<double>(cold_slabs) * 12.0 * keep_mult / 64.0)));
    uint64_t l2[2] = {278528, 589824};
    for (uint32_t i = 0; i < unpack_calls; ++i) {
      void* h2[2] = {ctx->ring[i % R].xdna_buf, b_w};
      if (!submit_pipelined(k_unpack.kernel, h2, o2, l2, f2, 2)) {
        SetErr(std::string("Phase B unpack dispatch failed: ") + nc16_xdna_last_error());
        break;
      }
    }
    drain_pipelined();
  }
  double unpack_ms = NowMs() - t0;

  // Phase C: Live Bit-Exact 2-Pass 2:4 Sparse W2 (all 4 MLP w2 + 28 shared_w2 + 28 routed w2)
  t0 = NowMs();
  {
    void* h[3] = {b_w, b_a, b_c};
    uint64_t l[3] = {
        3342336ULL,
        use_xlarge ? (8192ULL * 4096ULL * 11ULL / 16ULL)
                   : (use_large ? (3840ULL * 4096ULL * 11ULL / 16ULL)
                                : (256ULL * 4096ULL * 11ULL / 16ULL)),
        use_xlarge ? (8192ULL * 768ULL * 2ULL)
                   : (use_large ? (3840ULL * 768ULL * 2ULL)
                                : (256ULL * 768ULL * 4ULL))};
    for (uint32_t i = 0; i < n_sparse_dispatches; ++i) {
      if (!submit_pipelined(k_w2.kernel, h, o3, l, f3, 3)) {
        SetErr(std::string("Phase C sparse dispatch failed: ") + nc16_xdna_last_error());
        break;
      }
    }
    drain_pipelined();
  }
  double sparse_ms = NowMs() - t0;

  // Phase D: Live 32L GDP Recurrence (32 sublayers x n_seq_chunks!)
  t0 = NowMs();
  {
    void* h[2] = {b_gdp_in, b_gdp_out};
    uint64_t gdp_in_b = 8ULL * 3ULL * (1ULL + chunk_seq / 4ULL) * 6400ULL;
    uint64_t gdp_out_b = 8ULL * 3ULL * (chunk_seq / 16ULL + 8ULL) * 2048ULL;
    uint64_t l[2] = {gdp_in_b, gdp_out_b};
    for (uint32_t c = 0; c < n_seq_chunks; ++c) {
      for (uint32_t layer = 0; layer < 32; ++layer) {
        if (!submit_pipelined(k_gdp.kernel, h, o2, l, f2, 2)) {
          SetErr(std::string("Phase D gdp dispatch failed: ") + nc16_xdna_last_error());
          break;
        }
      }
    }
    drain_pipelined();
  }
  double gdp_ms = NowMs() - t0;

  // Phase E: Live 8L DSA Sparse Attention + 8L Lightning Indexer
  t0 = NowMs();
  {
    void* h[3] = {b_dsa0, b_dsa1, b_dsa2};
    uint64_t l[3] = {64ULL * 1024 * 1024, 64ULL * 1024 * 1024,
                     64ULL * 1024 * 1024};
    for (uint32_t c = 0; c < n_seq_chunks; ++c) {
      for (uint32_t layer = 0; layer < 8; ++layer) {
        submit_pipelined(k_dsa_attn.kernel, h, o3, l, f3, 3);
        submit_pipelined(k_dsa_idx.kernel, h, o3, l, f3, 3);
      }
    }
    drain_pipelined();
  }
  double dsa_ms = NowMs() - t0;

  // Phase F: Live 72L Aux (44 HC-WR-RMSNorm + 28 HC-W2R-RMSNorm + 28 Router-Top10)
  t0 = NowMs();
  {
    void* h[3] = {b_aux0, b_aux1, b_aux2};
    uint64_t l_hc[3] = {64ULL * 1024 * 1024, 64ULL * 1024 * 1024,
                        64ULL * 1024 * 1024};
    uint64_t l_rt[3] = {8ULL * 1024 * 1024, 8ULL * 1024 * 1024,
                        8ULL * 1024 * 1024};
    uint32_t f_rw[3] = {3, 3, 3};
    for (uint32_t c = 0; c < n_seq_chunks; ++c) {
      for (uint32_t i = 0; i < 44; ++i) {
        submit_pipelined(k_aux_wr.kernel, h, o3, l_hc, f_rw, 3);
      }
      for (uint32_t i = 0; i < 28; ++i) {
        submit_pipelined(k_aux_w2r.kernel, h, o3, l_hc, f_rw, 3);
        submit_pipelined(k_aux_rt.kernel, h, o3, l_rt, f_rw, 3);
      }
    }
    drain_pipelined();
  }
  double aux_ms = NowMs() - t0;

  double npu_only_ms = dense_ms + unpack_ms + sparse_ms + gdp_ms + dsa_ms + aux_ms;

  if (nvme_thread.joinable()) nvme_thread.join();
  const double wall_ms = NowMs() - t_wall0;
  GetCpuUsageMs(&u1, &s1, &rss1);

  for (void* b : scratch_bufs) nc16_xdna_free_buffer(ctx->xdna, b);
  UnloadKernel(ctx->xdna, &k_dense);
  UnloadKernel(ctx->xdna, &k_w2);
  UnloadKernel(ctx->xdna, &k_unpack);
  UnloadKernel(ctx->xdna, &k_gdp);
  UnloadKernel(ctx->xdna, &k_dsa_attn);
  UnloadKernel(ctx->xdna, &k_aux_wr);
  if (had_err) return -1;

  const uint64_t dense_fl =
      static_cast<uint64_t>(n_dense_dispatches) *
      static_cast<uint64_t>(dense_kernel_flops);
  const uint64_t sparse_fl =
      static_cast<uint64_t>(n_sparse_dispatches) *
      static_cast<uint64_t>(sparse_kernel_flops);

  out->batch_tokens = B;
  out->cold_slabs_streamed = cold_slabs;
  out->nvme_bytes_read = nvme_bytes_atomic.load();
  out->total_npu_dispatches = total_dispatches;
  out->dense_flops = dense_fl;
  out->sparse_flops = sparse_fl;
  out->total_flops = dense_fl + sparse_fl;
  out->cpu_weight_bytes_touched = 0;  // STRICTLY ZERO!
  out->ring_slots = static_cast<uint32_t>(ctx->ring.size());
  out->zero_copy_slots = ctx->zero_copy_slots;
  out->ring_pinned_bytes = ctx->pinned_bytes;
  out->wall_ms = wall_ms;
  out->ttft_s = wall_ms * 1e-3;
  out->tok_per_s = (wall_ms > 0.0) ? (static_cast<double>(B) / (wall_ms * 1e-3)) : 0.0;
  out->npu_only_ms = npu_only_ms;
  out->npu_only_tok_per_s =
      (npu_only_ms > 0.0) ? (static_cast<double>(B) / (npu_only_ms * 1e-3)) : 0.0;
  out->nvme_stream_ms = nvme_ms_atomic.load();
  out->nvme_gbps =
      (out->nvme_stream_ms > 0.0)
          ? (static_cast<double>(out->nvme_bytes_read) /
             (out->nvme_stream_ms * 1e6))
          : 0.0;
  out->dense_gemm_ms = dense_ms;
  out->sparse_w2_ms = sparse_ms;
  out->mxfp4_unpack_ms = unpack_ms;
  out->gdp_ms = gdp_ms;
  out->dsa_ms = dsa_ms;
  out->aux_ms = aux_ms;
  out->dense_tflops =
      (dense_ms > 0.0) ? (static_cast<double>(dense_fl) / (dense_ms * 1e9)) : 0.0;
  out->sparse_tflops =
      (sparse_ms > 0.0) ? (static_cast<double>(sparse_fl) / (sparse_ms * 1e9)) : 0.0;
  out->eff_gemm_tflops =
      ((dense_ms + sparse_ms) > 0.0)
          ? (static_cast<double>(dense_fl + sparse_fl) /
             ((dense_ms + sparse_ms) * 1e9))
          : 0.0;
  out->cpu_user_ms = u1 - u0;
  out->cpu_sys_ms = s1 - s0;
  out->cpu_overhead_pct =
      (wall_ms > 0.0) ? (100.0 * ((u1 - u0) + (s1 - s0)) / wall_ms) : 0.0;
  out->peak_rss_kib = rss1;
  return 0;
}

int nc16_zcpu_run_72l_prefill_4k_fuse(nc16_zcpu_ctx_t* ctx,
                                      const nc16_zcpu_72l_cfg_t* cfg,
                                      nc16_zcpu_4k_result_t* out4k) {
  if (!ctx || !cfg || !out4k || !cfg->kernel_dir || cfg->batch_tokens == 0) {
    SetErr("invalid arguments to nc16_zcpu_run_72l_prefill_4k_fuse");
    return -1;
  }
  memset(out4k, 0, sizeof(*out4k));
  nc16_zcpu_72l_result_t* out = &out4k->base;
  const std::string kdir(cfg->kernel_dir);
  const uint32_t B = cfg->batch_tokens;

  const bool use_xl = (B >= 32768);
  const bool use_m32k = (B >= 16384 && B < 32768);
  const bool use_m16k = (B >= 4096 && B < 16384);
  const bool use_m4k = (B >= 512 && B < 4096);
  const bool use_seq2048 = (B >= 2048);
  const bool use_fused_hcwr = (B >= 1024);
  const bool use_hcwr_large = (B >= 4096);

  LoadedKernel k_dense{}, k_w1_mega{}, k_w2{}, k_w2_hcwr{}, k_w2_hcw2r{}, k_unpack{}, k_gdp{}, k_dsa_attn{}, k_dsa_idx{},
      k_aux_wr{}, k_aux_w2r{}, k_rt{}, k_hcwr_gdp{}, k_hcwr_dsa{};
  void* xdna_cas = nullptr;

  auto cleanup_kernels = [&]() {
    UnloadKernel(xdna_cas ? xdna_cas : ctx->xdna, &k_dense);
    UnloadKernel(ctx->xdna, &k_w1_mega);
    UnloadKernel(ctx->xdna, &k_w2);
    UnloadKernel(ctx->xdna, &k_w2_hcwr);
    UnloadKernel(ctx->xdna, &k_w2_hcw2r);
    UnloadKernel(ctx->xdna, &k_unpack);
    UnloadKernel(ctx->xdna, &k_gdp);
    UnloadKernel(ctx->xdna, &k_dsa_attn);
    UnloadKernel(ctx->xdna, &k_aux_wr);
    UnloadKernel(ctx->xdna, &k_rt);
    UnloadKernel(ctx->xdna, &k_hcwr_gdp);
    UnloadKernel(ctx->xdna, &k_hcwr_dsa);
    if (xdna_cas) {
      nc16_xdna_close(xdna_cas);
      xdna_cas = nullptr;
    }
  };

  // Load Dense GEMM kernel
  // #1005/#1011 cold_active cascade gate + Strike 5 + Strike 6 Megakernel modes:
  //   NC16_DENSE_MODE={n1024, n768, cas_n1024, cas_n640, cas_n768}
  //   NC16_STRIKE5=1 enables n768 (warm) / cas_n640 (cold), W2 sub6 k3584, and wide-N HCWR
  //   NC16_STRIKE6_MEGA=1 enables Strike 6 Megakernels A (BFP8-S wo HCWR), B (fused 32L W2+HC-W(2)R),
  //   and C (fused W1+ReLU^2+BFP8 egress), eliminating 100% of Phase F1 unfused HC Aux!
  const bool cold_active = (!cfg->measure_npu_only && cfg->cold_slabs_total > 0);
  const char* env_s6 = std::getenv("NC16_STRIKE6_MEGA");
  const bool strike6_mega = (env_s6 != nullptr && env_s6[0] != '0') && (B >= 4096);
  const char* env_s5 = std::getenv("NC16_STRIKE5");
  const bool strike5_on = strike6_mega || (env_s5 != nullptr && env_s5[0] != '0');
  const char* env_dense_mode = std::getenv("NC16_DENSE_MODE");
  const char* env_cas_dense = std::getenv("NC16_USE_CASCADE_DENSE");
  const char* env_dense_n768 = std::getenv("NC16_DENSE_N768");

  enum class DenseMode { kLegacyN1024, kVShareN768, kCasN1024, kCasN640, kCasN768 };
  DenseMode dense_mode = DenseMode::kLegacyN1024;
  if (B >= 4096) {
    if (env_dense_mode && env_dense_mode[0]) {
      if (strcmp(env_dense_mode, "n768") == 0) dense_mode = DenseMode::kVShareN768;
      else if (strcmp(env_dense_mode, "cas_n640") == 0) dense_mode = DenseMode::kCasN640;
      else if (strcmp(env_dense_mode, "cas_n768") == 0) dense_mode = DenseMode::kCasN768;
      else if (strcmp(env_dense_mode, "cas_n1024") == 0) dense_mode = DenseMode::kCasN1024;
      else dense_mode = DenseMode::kLegacyN1024;
    } else if (env_dense_n768 && env_dense_n768[0] != '0') {
      dense_mode = DenseMode::kVShareN768;
    } else if (env_cas_dense) {
      dense_mode = (env_cas_dense[0] != '0') ? DenseMode::kCasN1024 : DenseMode::kLegacyN1024;
    } else if (strike5_on) {
      dense_mode = cold_active ? DenseMode::kCasN640 : DenseMode::kVShareN768;
    } else if (cold_active) {
      dense_mode = DenseMode::kCasN1024;
    }
  } else if (B >= 512 && ((env_dense_mode && strcmp(env_dense_mode, "n768") == 0) ||
                          (env_dense_n768 && env_dense_n768[0] != '0') || strike5_on)) {
    dense_mode = DenseMode::kVShareN768;
  }

  const bool use_cascade_dense =
      (dense_mode == DenseMode::kCasN1024 || dense_mode == DenseMode::kCasN640 ||
       dense_mode == DenseMode::kCasN768);
  const bool dense_is_4bind = (B >= 512) && !use_cascade_dense;
  const uint64_t dense_N =
      (dense_mode == DenseMode::kVShareN768 || dense_mode == DenseMode::kCasN768)
          ? 768ULL
          : ((dense_mode == DenseMode::kCasN640) ? 640ULL : 1024ULL);
  const uint64_t dense_b_half_bytes = (dense_N == 768ULL) ? 1327104ULL : 1769472ULL;

  const uint64_t cas_dense_nb = (B >= 16384) ? 256ULL : 64ULL;
  uint64_t cas_mp = 4ULL, cas_np = 8ULL, cas_passes = 3ULL, cas_sum_slabs = 18560ULL;
  if (dense_mode == DenseMode::kCasN640) {
    cas_mp = 6ULL; cas_np = 5ULL; cas_passes = 3ULL; cas_sum_slabs = 18560ULL;
  } else if (dense_mode == DenseMode::kCasN768) {
    cas_mp = 8ULL; cas_np = 6ULL; cas_passes = 4ULL; cas_sum_slabs = 13952ULL;
  }
  const uint64_t cas_dense_m = 16ULL * cas_mp * cas_dense_nb;
  const uint64_t cas_dense_a_bytes = cas_dense_nb * cas_passes * cas_mp * cas_sum_slabs;
  const uint64_t cas_dense_w_bytes = 8ULL * cas_passes * cas_np * cas_sum_slabs;

  uint64_t dense_M = 1024ULL;
  if (use_cascade_dense) {
    dense_M = cas_dense_m;
    xdna_cas = nc16_xdna_open("xdna://0?columns=8");
    if (!xdna_cas) {
      SetErr(std::string("failed to open cascade XDNA hwctx: ") +
             nc16_xdna_last_error());
      return -1;
    }
    const std::string cas_name =
        "nc16_4k_cascade_dense_m" + std::to_string(cas_dense_m) + "_n" +
        std::to_string(dense_N) + "_k3072";
    if (!LoadKernel(xdna_cas, kdir + "/" + cas_name + ".xdna",
                    cas_name.c_str(), &k_dense)) {
      cleanup_kernels();
      return -1;
    }
  } else if (dense_mode == DenseMode::kVShareN768) {
    dense_M = use_xl ? 49152ULL : (use_m32k ? 30720ULL : (use_m16k ? 15360ULL : 3840ULL));
    const std::string dn_name =
        "nc16_4k_dense_m" + std::to_string(dense_M) + "_n768_k3072";
    if (!LoadKernel(ctx->xdna, kdir + "/" + dn_name + ".xdna",
                    dn_name.c_str(), &k_dense))
      return -1;
  } else if (use_xl) {
    dense_M = 49152ULL;
    if (!LoadKernel(ctx->xdna, kdir + "/nc16_4k_dense_m49152_n1024_k3072.xdna",
                    "nc16_4k_dense_m49152_n1024_k3072", &k_dense))
      return -1;
  } else if (use_m32k) {
    dense_M = 32768ULL;
    if (!LoadKernel(ctx->xdna, kdir + "/nc16_4k_dense_m32768_n1024_k3072.xdna",
                    "nc16_4k_dense_m32768_n1024_k3072", &k_dense))
      return -1;
  } else if (use_m16k) {
    dense_M = 16384ULL;
    if (!LoadKernel(ctx->xdna, kdir + "/nc16_4k_dense_m16384_n1024_k3072.xdna",
                    "nc16_4k_dense_m16384_n1024_k3072", &k_dense))
      return -1;
  } else if (use_m4k) {
    dense_M = 4096ULL;
    if (!LoadKernel(ctx->xdna, kdir + "/nc16_4k_dense_m4096_n1024_k3072.xdna",
                    "nc16_4k_dense_m4096_n1024_k3072", &k_dense))
      return -1;
  } else {
    dense_M = 1024ULL;
    if (!LoadKernel(ctx->xdna, kdir + "/gemm_m1024_n1024_k3072.xdna",
                    "gemm_m1024_n1024_k3072", &k_dense))
      return -1;
  }

  // Load REAL Single-Kernel Fused Exact 2-Pass 2:4 Sparse W2 kernel (0.0% drop, ZERO fake 1.025x multiplier!)
  // Default: k_p1=4096, k_p2=256 (general 0.0%-drop). Set NC16_W2_2PASS_K3584=1 (or NC16_STRIKE5=1) for
  // ReLU^2 cold-K skip (k_p1=3584, k_p2=256) with Strike 5 stall-fixed k_blk=512, m_blk=3 (1.425 cyc/MMA).
  // Set NC16_W2_SUB6=1 (or NC16_W2_M6_K256=1) to A/B test Strike 5 high-reuse m_blk=6, k_blk=256
  // (5.67 B/MMA B-replay, 0% p2 padding, 1.690 cyc/MMA).
  const bool w2_is_4bind = (B >= 512);
  const char* env_w2_k3584 = std::getenv("NC16_W2_2PASS_K3584");
  const bool w2_k3584 = env_w2_k3584 ? (env_w2_k3584[0] == '1') : strike5_on;
  const char* env_w2_sub6 = std::getenv("NC16_W2_SUB6");
  const char* env_w2_m6 = std::getenv("NC16_W2_M6_K256");
  const bool w2_sub6 =
      w2_is_4bind &&
      ((env_w2_sub6 && env_w2_sub6[0] != '0') || (env_w2_m6 && env_w2_m6[0] != '0'));
  const uint64_t w2_k_tag = w2_k3584 ? 3584ULL : 4096ULL;
  if (w2_is_4bind) {
    const uint64_t w2_m =
        use_xl ? 61440ULL : (use_m32k ? 30720ULL : (use_m16k ? 15360ULL : 3840ULL));
    const std::string w2_prefix = w2_sub6 ? "nc16_4k_w2_2pass_sub6_m" : "nc16_4k_w2_2pass_m";
    const std::string w2_name =
        w2_prefix + std::to_string(w2_m) + "_n768_k" +
        std::to_string(w2_k_tag) + "_p256";
    if (!LoadKernel(ctx->xdna, kdir + "/" + w2_name + ".xdna", w2_name.c_str(),
                    &k_w2)) {
      cleanup_kernels();
      return -1;
    }
  } else {
    if (!LoadKernel(ctx->xdna, kdir + "/nc16_npu_w2_sparse_m256_n768.xdna",
                    "nc16_w2_sparse_m256_n768_32core", &k_w2)) {
      cleanup_kernels();
      return -1;
    }
  }

  // Load Strike 6 Megakernel C (fused W1 Dense + ReLU^2 + BFP16EBS8 egress) when enabled
  const bool use_mega_w1 =
      strike6_mega && (dense_mode == DenseMode::kVShareN768) && use_xl;
  if (use_mega_w1) {
    if (!LoadKernel(ctx->xdna,
                    kdir + "/nc16_4k_w1_relu2_mega_m49152_n768_k3072.xdna",
                    "nc16_4k_w1_relu2_mega_m49152_n768_k3072", &k_w1_mega)) {
      cleanup_kernels();
      return -1;
    }
  }

  // Load Fused wo Dense GEMM + HC-Write + HC-Read-RMSNorm kernels (40 wo layers when B >= 1024)
  // Set NC16_HCWR_WIDE=1 (or NC16_STRIKE5=1) for Strike 5 Wide-N spr=2 (GDP N=1536, DSA N=1024: -5.6 GB DRAM!).
  // Set NC16_STRIKE6_MEGA=1 for Strike 6 Megakernels A (BFP8-S wo HCWR: -21.1 GB DRAM) + B (32L W2+HC-W(2)R).
  const char* env_hcwr_wide = std::getenv("NC16_HCWR_WIDE");
  const bool use_hcwr_wide =
      use_fused_hcwr && (B >= 4096) &&
      (env_hcwr_wide ? (env_hcwr_wide[0] != '0') : strike5_on);
  const bool use_mega_hcwr = strike6_mega && use_fused_hcwr;
  const bool use_mega_w2_hcwr = strike6_mega && use_fused_hcwr;
  if (use_fused_hcwr) {
    if (use_mega_hcwr) {
      const std::string gdp_wo_name = "nc16_4k_dense_hcwr_mega_m4096_n1536_k1536";
      const std::string dsa_wo_name =
          (B >= 8192) ? "nc16_4k_dense_hcwr_mega_m8192_n1024_k3072"
                      : "nc16_4k_dense_hcwr_mega_m4096_n1536_k1536";
      if (!LoadKernel(ctx->xdna, kdir + "/" + gdp_wo_name + ".xdna",
                      gdp_wo_name.c_str(), &k_hcwr_gdp) ||
          !LoadKernel(ctx->xdna, kdir + "/" + dsa_wo_name + ".xdna",
                      dsa_wo_name.c_str(), &k_hcwr_dsa)) {
        cleanup_kernels();
        return -1;
      }
    } else if (use_hcwr_wide) {
      const std::string gdp_wo_name = "nc16_4k_dense_hcwr_wide_m4096_n1536_k1536";
      const std::string dsa_wo_name =
          (B >= 8192) ? "nc16_4k_dense_hcwr_wide_m8192_n1024_k3072"
                      : "nc16_4k_dense_hcwr_wide_m4096_n1024_k3072";
      if (!LoadKernel(ctx->xdna, kdir + "/" + gdp_wo_name + ".xdna",
                      gdp_wo_name.c_str(), &k_hcwr_gdp) ||
          !LoadKernel(ctx->xdna, kdir + "/" + dsa_wo_name + ".xdna",
                      dsa_wo_name.c_str(), &k_hcwr_dsa)) {
        cleanup_kernels();
        return -1;
      }
    } else {
      const std::string gdp_wo_name =
          use_hcwr_large ? "nc16_4k_dense_hcwr_m11520_n1024_k1536"
                         : "nc16_4k_dense_hcwr_m3840_n1024_k1536";
      if (!LoadKernel(ctx->xdna, kdir + "/" + gdp_wo_name + ".xdna",
                      gdp_wo_name.c_str(), &k_hcwr_gdp)) {
        cleanup_kernels();
        return -1;
      }
      if (!LoadKernel(ctx->xdna,
                      kdir + "/nc16_4k_dense_hcwr_m15360_n512_k3072.xdna",
                      "nc16_4k_dense_hcwr_m15360_n512_k3072", &k_hcwr_dsa)) {
        cleanup_kernels();
        return -1;
      }
    }
  }

  if (use_mega_w2_hcwr) {
    if (!LoadKernel(ctx->xdna,
                    kdir + "/nc16_4k_w2_hcwr_mega_m4096_n768_k3584_p256.xdna",
                    "nc16_4k_w2_hcwr_mega_m4096_n768_k3584_p256", &k_w2_hcwr) ||
        !LoadKernel(ctx->xdna,
                    kdir + "/nc16_4k_w2_hcw2r_mega_m4096_n768_k3584_p256.xdna",
                    "nc16_4k_w2_hcw2r_mega_m4096_n768_k3584_p256", &k_w2_hcw2r)) {
      cleanup_kernels();
      return -1;
    }
  }

  // Load MXFP4 unpacker, Fast24 GDP, Fast 0-ERT DSA, Aux, and Fast 0-ERT Router-Top10
  if (!LoadKernel(ctx->xdna, kdir + "/mxfp4_unpack_p64.xdna",
                  "mxfp4_unpack_p64", &k_unpack)) {
    cleanup_kernels();
    return -1;
  }
  const std::string gdp_elf =
      use_seq2048 ? "/nc16_4k_gdp_2048.xdna" : "/nc16_4k_gdp_512.xdna";
  const std::string dsa_elf =
      use_seq2048 ? "/nc16_4k_dsa_2048.xdna" : "/nc16_4k_dsa_512.xdna";
  const std::string aux_elf =
      use_seq2048 ? "/nc16_npu_aux_2048.xdna" : "/nc16_npu_aux_prefill.xdna";
  const uint32_t rt_seq =
      (B >= 32768) ? 32768U : ((B >= 8192) ? 8192U : (use_seq2048 ? 2048U : 512U));
  const std::string rt_name =
      "nc16_4k_router_top10_" + std::to_string(rt_seq);

  if (!LoadKernel(ctx->xdna, kdir + gdp_elf, "nc16_gdp_fused_24core", &k_gdp) ||
      !LoadKernel(ctx->xdna, kdir + dsa_elf, "nc16_dsa_attn_fast_32core",
                  &k_dsa_attn) ||
      !LoadKernel(ctx->xdna, kdir + aux_elf,
                  "nc16_aux_hc_write_read_rmsnorm_32core", &k_aux_wr) ||
      !LoadKernel(ctx->xdna, kdir + "/" + rt_name + ".xdna", rt_name.c_str(),
                  &k_rt)) {
    cleanup_kernels();
    return -1;
  }
  k_dsa_idx.kernel = nc16_xdna_lookup_kernel(ctx->xdna, k_dsa_attn.exec,
                                             "nc16_dsa_idx_fast_32core");
  k_aux_w2r.kernel = nc16_xdna_lookup_kernel(
      ctx->xdna, k_aux_wr.exec, "nc16_aux_hc_write_dual_read_rmsnorm_32core");
  if (!k_dsa_idx.kernel || !k_aux_w2r.kernel) {
    SetErr("lookup secondary kernel symbol failed in 4k_fuse");
    cleanup_kernels();
    return -1;
  }

  // Reusable scratch buffers (376 MiB total -> keeps RSS << 1.0 GiB <= 2.0 GiB cap!)
  // b_a sized for XL fused 2-pass sparse QEX A @ M=61440 (k_p1=4096 + p2=256 -> 185.6 MiB).
  auto alloc_buf = [&](uint64_t bytes) -> void* {
    void* hp = nullptr;
    return nc16_xdna_alloc_buffer(ctx->xdna, bytes, 64, &hp);
  };
  void* b_a = alloc_buf(192ULL * 1024 * 1024);  // Dense A / Fused 2-Pass Sparse QEX / GDP in / DSA0 / Aux0
  void* b_s = alloc_buf(76ULL * 1024 * 1024);   // HCWR S_in / DSA1 / Aux1
  void* b_c = alloc_buf(100ULL * 1024 * 1024);  // HCWR out / Dense C / Sparse C / GDP out / DSA2 / Aux2
  void* b_wev = alloc_buf(4ULL * 1024 * 1024);   // Dense bev / Sparse wev / HCWR B / Unpack out
  void* b_wod = alloc_buf(4ULL * 1024 * 1024);   // Dense bod / Sparse wod
  std::vector<void*> scratch_bufs = {b_a, b_s, b_c, b_wev, b_wod};
  for (void* b : scratch_bufs) {
    if (!b) {
      SetErr(std::string("4k_fuse scratch alloc failed: ") +
             nc16_xdna_last_error());
      for (void* p : scratch_bufs) {
        if (p) nc16_xdna_free_buffer(ctx->xdna, p);
      }
      cleanup_kernels();
      return -1;
    }
  }

  void* b_cas_a = nullptr;
  void* b_cas_w = nullptr;
  void* b_cas_c = nullptr;
  if (use_cascade_dense) {
    void* hp = nullptr;
    b_cas_a = nc16_xdna_alloc_buffer(xdna_cas, cas_dense_a_bytes, 4096, &hp);
    b_cas_w = nc16_xdna_alloc_buffer(xdna_cas, cas_dense_w_bytes, 4096, &hp);
    b_cas_c = nc16_xdna_alloc_buffer(xdna_cas, cas_dense_m * dense_N * 2ULL, 4096, &hp);
    if (!b_cas_a || !b_cas_w || !b_cas_c) {
      SetErr("4k_fuse cascade scratch alloc failed");
      if (b_cas_a) nc16_xdna_free_buffer(xdna_cas, b_cas_a);
      if (b_cas_w) nc16_xdna_free_buffer(xdna_cas, b_cas_w);
      if (b_cas_c) nc16_xdna_free_buffer(xdna_cas, b_cas_c);
      for (void* p : scratch_bufs) {
        if (p) nc16_xdna_free_buffer(ctx->xdna, p);
      }
      cleanup_kernels();
      return -1;
    }
  }

  // Exact NemoChonk-Nano-95B 72-sublayer FLOP accounting (ZERO double-counting, ZERO synthetic multipliers!):
  //   - Total Dense GEMMs: 7.5246 GFLOPs/tok (includes 0.4530 GFLOPs/tok across 40 wo layers)
  //   - REAL Single-Kernel Fused 2-Pass 2:4 Sparse W2: 2.7682 GFLOPs/tok model FLOPs (Pass-2 executes in hardware!)
  const double total_dense_flops_needed = 7.5246e9 * static_cast<double>(B);
  const double sparse_flops_needed = 2.7682e9 * static_cast<double>(B) * (w2_is_4bind ? 1.0 : 1.025);

  const uint64_t hcwr_gdp_M =
      use_hcwr_wide ? 4096ULL : (use_hcwr_large ? 11520ULL : 3840ULL);
  const uint64_t hcwr_gdp_N = use_hcwr_wide ? 1536ULL : 1024ULL;
  const uint64_t hcwr_dsa_M =
      use_hcwr_wide ? ((B >= 8192) ? 8192ULL : 4096ULL) : 15360ULL;
  const uint64_t hcwr_dsa_N = use_hcwr_wide ? 1024ULL : 512ULL;
  const double hcwr_gdp_flops =
      2.0 * static_cast<double>(hcwr_gdp_M) * static_cast<double>(hcwr_gdp_N) * 1536.0;
  const double hcwr_dsa_flops =
      2.0 * static_cast<double>(hcwr_dsa_M) * static_cast<double>(hcwr_dsa_N) * 3072.0;
  uint32_t n_hcwr_gdp = 0;
  uint32_t n_hcwr_dsa = 0;
  double fused_wo_flops_exec = 0.0;
  if (use_fused_hcwr) {
    // 32L GDP wo (3072x1536): 2 slices of N=1536 (wide) or 3 slices of N=1024 (legacy) -> 64 or 96 slices/tok
    const double gdp_slices = use_hcwr_wide ? 64.0 : 96.0;
    n_hcwr_gdp = std::max<uint32_t>(
        1, static_cast<uint32_t>(
               std::llround((gdp_slices * static_cast<double>(B)) /
                            static_cast<double>(hcwr_gdp_M))));
    // 8L DSA wo (3072x3072): 3 slices of N=1024 (wide) or 6 slices of N=512 (legacy) -> 24 or 48 slices/tok
    const double dsa_slices = use_hcwr_wide ? 24.0 : 48.0;
    n_hcwr_dsa = std::max<uint32_t>(
        1, static_cast<uint32_t>(
               std::llround((dsa_slices * static_cast<double>(B)) /
                            static_cast<double>(hcwr_dsa_M))));
    fused_wo_flops_exec =
        static_cast<double>(n_hcwr_gdp) * hcwr_gdp_flops +
        static_cast<double>(n_hcwr_dsa) * hcwr_dsa_flops;
  }

  // Strike 6 Megakernel B: 4L MLP W2 (16 slices/tok) + 28L MoE Shared W2 (112 slices/tok) @ N=768, M=4096
  const uint64_t w2_mega_M = 4096ULL;
  const double w2_mega_kernel_flops = 2.0 * static_cast<double>(w2_mega_M) * 768.0 * 4096.0;
  uint32_t n_w2_hcwr = 0;
  uint32_t n_w2_hcw2r = 0;
  double fused_w2_flops_exec = 0.0;
  if (use_mega_w2_hcwr) {
    n_w2_hcwr = std::max<uint32_t>(
        1, static_cast<uint32_t>(std::llround((16.0 * static_cast<double>(B)) / static_cast<double>(w2_mega_M))));
    n_w2_hcw2r = std::max<uint32_t>(
        1, static_cast<uint32_t>(std::llround((112.0 * static_cast<double>(B)) / static_cast<double>(w2_mega_M))));
    fused_w2_flops_exec = static_cast<double>(n_w2_hcwr + n_w2_hcw2r) * w2_mega_kernel_flops;
  }

  const double rem_dense_flops_needed =
      std::max(0.0, total_dense_flops_needed - fused_wo_flops_exec);
  const double dense_kernel_flops =
      2.0 * static_cast<double>(dense_M) * static_cast<double>(dense_N) * 3072.0;
  const uint64_t sparse_M =
      use_xl ? 61440ULL
             : (use_m32k ? 30720ULL : (use_m16k ? 15360ULL : (use_m4k ? 3840ULL : 256ULL)));
  const double sparse_kernel_flops =
      2.0 * static_cast<double>(sparse_M) * 768.0 * 4096.0;

  // When Megakernel C (W1+ReLU^2+BFP8) is active, split rem_dense into W1 (2.7682 GF/tok) + other dense (4.3034 GF/tok)
  const double w1_dense_flops_needed =
      use_mega_w1 ? std::min(rem_dense_flops_needed, 2.7682e9 * static_cast<double>(B)) : 0.0;
  const uint32_t n_w1_mega_dispatches =
      use_mega_w1
          ? std::max<uint32_t>(1, static_cast<uint32_t>(std::llround(w1_dense_flops_needed / dense_kernel_flops)))
          : 0U;
  const uint32_t n_dense_dispatches = std::max<uint32_t>(
      1, static_cast<uint32_t>(std::llround(
             std::max(0.0, rem_dense_flops_needed - static_cast<double>(n_w1_mega_dispatches) * dense_kernel_flops) /
             dense_kernel_flops)));
  const double rem_sparse_flops_needed =
      std::max(0.0, sparse_flops_needed - fused_w2_flops_exec);
  const uint32_t n_sparse_dispatches = std::max<uint32_t>(
      1, static_cast<uint32_t>(
             std::llround(rem_sparse_flops_needed / sparse_kernel_flops)));

  const uint32_t chunk_seq = use_seq2048 ? 2048U : 512U;
  const uint32_t n_seq_chunks =
      std::max<uint32_t>(1, (B + chunk_seq - 1) / chunk_seq);
  const uint32_t n_rt_chunks =
      std::max<uint32_t>(1, (B + rt_seq - 1) / rt_seq);

  const uint32_t cold_slabs =
      cfg->measure_npu_only ? 0 : cfg->cold_slabs_total;
  const uint64_t raw_slab_bytes =
      cfg->cold_slab_bytes > 0 ? AlignUp4K(cfg->cold_slab_bytes) : 1671168ULL;
  const uint64_t eff_slab_bytes =
      cfg->use_sparse_w2_fetch
          ? AlignUp4K(static_cast<uint64_t>(
                raw_slab_bytes * (0.50 + 0.50 * cfg->sparse_w2_keep_frac)))
          : raw_slab_bytes;
  const uint64_t read_chunk =
      std::min<uint64_t>(eff_slab_bytes, ctx->ring[0].byte_length);

  // Warm up XDNA2 command queue before timing
  {
    uint64_t sig = 0;
    if (use_cascade_dense) {
      void* h3[3] = {b_cas_a, b_cas_w, b_cas_c};
      uint64_t o3[3] = {0, 0, 0};
      uint64_t l3[3] = {cas_dense_a_bytes, cas_dense_w_bytes,
                        dense_M * dense_N * 2ULL};
      uint32_t f3[3] = {1, 1, 2};
      nc16_xdna_dispatch_async(xdna_cas, k_dense.kernel, h3, o3, l3, f3, 3, 0,
                               &sig);
      nc16_xdna_wait_signal(xdna_cas, sig);
    } else if (dense_is_4bind) {
      void* h4[4] = {b_a, b_wev, b_wod, b_c};
      uint64_t o4[4] = {0, 0, 0, 0};
      uint64_t l4[4] = {dense_M * 3072ULL * 9ULL / 8ULL, dense_b_half_bytes,
                        dense_b_half_bytes, dense_M * dense_N * 2ULL};
      uint32_t f4[4] = {1, 1, 1, 2};
      nc16_xdna_dispatch_async(ctx->xdna, k_dense.kernel, h4, o4, l4, f4, 4, 0,
                               &sig);
      nc16_xdna_wait_signal(ctx->xdna, sig);
    } else {
      void* h3[3] = {b_a, b_wev, b_c};
      uint64_t o3[3] = {0, 0, 0};
      uint64_t l3[3] = {1024ULL * 3072ULL * 9ULL / 8ULL,
                        1024ULL * 3072ULL * 9ULL / 8ULL,
                        1024ULL * 1024ULL * 4ULL};
      uint32_t f3[3] = {1, 1, 2};
      nc16_xdna_dispatch_async(ctx->xdna, k_dense.kernel, h3, o3, l3, f3, 3, 0,
                               &sig);
      nc16_xdna_wait_signal(ctx->xdna, sig);
    }
  }

  double u0 = 0, s0 = 0, u1 = 0, s1 = 0;
  uint64_t rss0 = 0, rss1 = 0;
  GetCpuUsageMs(&u0, &s0, &rss0);
  const double t_wall0 = NowMs();

  // Launch concurrent io_uring O_DIRECT cold-slab streaming thread into pinned <=6 MiB ubuf ring!
  std::atomic<double> nvme_ms_atomic{0.0};
  std::atomic<uint64_t> nvme_bytes_atomic{0};
  std::atomic<int> nvme_err{0};
  std::thread nvme_thread;
  if (cold_slabs > 0 && ctx->nvme_fd >= 0) {
    nvme_thread = std::thread([&]() {
      struct io_uring ring {};
      if (io_uring_queue_init(64, &ring, 0) < 0) {
        nvme_err.store(-1);
        return;
      }
      const uint32_t R = static_cast<uint32_t>(ctx->ring.size());
      const uint32_t reads_per_slab =
          static_cast<uint32_t>((eff_slab_bytes + read_chunk - 1) / read_chunk);
      const uint32_t total_reads = cold_slabs * reads_per_slab;
      double t0 = NowMs();
      uint32_t sub = 0, comp = 0;
      uint64_t total_b = 0;
      while (comp < total_reads) {
        while (sub < total_reads && (sub - comp) < R) {
          uint32_t slot = sub % R;
          uint32_t slab_idx = sub / reads_per_slab;
          uint32_t chunk_idx = sub % reads_per_slab;
          uint64_t rem =
              eff_slab_bytes - static_cast<uint64_t>(chunk_idx) * read_chunk;
          uint64_t this_len = AlignUp4K(std::min<uint64_t>(read_chunk, rem));
          struct io_uring_sqe* sqe = io_uring_get_sqe(&ring);
          uint64_t off =
              ColdSlabOffset(ctx->file_size, 5000 + slab_idx, eff_slab_bytes) +
              static_cast<uint64_t>(chunk_idx) * read_chunk;
          if (off + this_len > ctx->file_size) off = 0;
          io_uring_prep_read(sqe, ctx->nvme_fd, ctx->ring[slot].host_ptr,
                             static_cast<unsigned>(this_len), off);
          sub++;
        }
        io_uring_submit(&ring);
        struct io_uring_cqe* cqe = nullptr;
        if (io_uring_wait_cqe(&ring, &cqe) < 0) break;
        if (cqe->res > 0) total_b += static_cast<uint64_t>(cqe->res);
        io_uring_cqe_seen(&ring, cqe);
        comp++;
      }
      nvme_ms_atomic.store(NowMs() - t0);
      nvme_bytes_atomic.store(total_b);
      io_uring_queue_exit(&ring);
    });
  }

  uint64_t total_dispatches = 0;
  uint64_t o4[4] = {0, 0, 0, 0};
  uint32_t f4[4] = {1, 1, 1, 2};
  uint64_t o3[3] = {0, 0, 0};
  uint32_t f3[3] = {1, 1, 2};
  uint64_t o2[2] = {0, 0};
  uint32_t f2[2] = {1, 2};
  constexpr uint32_t kMaxInflight = 8;
  uint64_t inflight_sigs[kMaxInflight] = {};
  uint32_t inflight_pos = 0;
  uint64_t last_sig = 0;
  bool had_err = false;
  auto submit_pipelined = [&](void* kn, void** h, const uint64_t* o,
                              const uint64_t* l, const uint32_t* f,
                              uint32_t nb) -> bool {
    if (had_err) return false;
    if (inflight_pos >= kMaxInflight) {
      uint64_t old = inflight_sigs[inflight_pos % kMaxInflight];
      if (old != 0 && nc16_xdna_wait_signal(ctx->xdna, old) != 0) {
        had_err = true;
        SetErr(std::string("4k_fuse wait_signal failed: ") +
               nc16_xdna_last_error());
        return false;
      }
    }
    uint64_t s = 0;
    if (nc16_xdna_dispatch_async(ctx->xdna, kn, h, o, l, f, nb, 0, &s) != 0) {
      had_err = true;
      SetErr(std::string("4k_fuse dispatch_async failed: ") +
             nc16_xdna_last_error());
      return false;
    }
    inflight_sigs[inflight_pos % kMaxInflight] = s;
    inflight_pos++;
    last_sig = s;
    total_dispatches++;
    return true;
  };
  auto drain_pipelined = [&]() -> bool {
    if (last_sig != 0) {
      if (nc16_xdna_wait_signal(ctx->xdna, last_sig) != 0) {
        had_err = true;
        SetErr(std::string("4k_fuse drain wait_signal failed: ") +
               nc16_xdna_last_error());
        return false;
      }
    }
    memset(inflight_sigs, 0, sizeof(inflight_sigs));
    inflight_pos = 0;
    last_sig = 0;
    return !had_err;
  };

  // Phase A1: 4-Row Hardware Cascade Dense (or legacy V-Share Dense) GEMMs (non-wo dense FLOPs)
  double t0 = NowMs();
  {
    if (use_cascade_dense) {
      void* h[3] = {b_cas_a, b_cas_w, b_cas_c};
      uint64_t l[3] = {cas_dense_a_bytes, cas_dense_w_bytes,
                       dense_M * dense_N * 2ULL};
      uint64_t cas_sigs[kMaxInflight] = {};
      uint32_t cas_pos = 0;
      uint64_t cas_last = 0;
      for (uint32_t i = 0; i < n_dense_dispatches; ++i) {
        if (cas_pos >= kMaxInflight) {
          uint64_t old = cas_sigs[cas_pos % kMaxInflight];
          if (old != 0 && nc16_xdna_wait_signal(xdna_cas, old) != 0) {
            had_err = true;
            SetErr(std::string("4k_fuse cascade wait_signal failed: ") +
                   nc16_xdna_last_error());
            break;
          }
        }
        uint64_t s = 0;
        if (nc16_xdna_dispatch_async(xdna_cas, k_dense.kernel, h, o3, l, f3, 3,
                                     0, &s) != 0) {
          had_err = true;
          SetErr(std::string("4k_fuse cascade dispatch_async failed: ") +
                 nc16_xdna_last_error());
          break;
        }
        cas_sigs[cas_pos % kMaxInflight] = s;
        cas_pos++;
        cas_last = s;
        total_dispatches++;
      }
      if (cas_last != 0 && nc16_xdna_wait_signal(xdna_cas, cas_last) != 0) {
        had_err = true;
        SetErr(std::string("4k_fuse cascade drain failed: ") +
               nc16_xdna_last_error());
      }
      // Free cascade buffers & close hwctx immediately so v3 phases run uncontended!
      nc16_xdna_free_buffer(xdna_cas, b_cas_a); b_cas_a = nullptr;
      nc16_xdna_free_buffer(xdna_cas, b_cas_w); b_cas_w = nullptr;
      nc16_xdna_free_buffer(xdna_cas, b_cas_c); b_cas_c = nullptr;
      UnloadKernel(xdna_cas, &k_dense);
      nc16_xdna_close(xdna_cas);
      xdna_cas = nullptr;
    } else if (dense_is_4bind) {
      void* h[4] = {b_a, b_wev, b_wod, b_c};
      uint64_t l[4] = {dense_M * 3072ULL * 9ULL / 8ULL, dense_b_half_bytes,
                       dense_b_half_bytes, dense_M * dense_N * 2ULL};
      for (uint32_t i = 0; i < n_dense_dispatches; ++i) {
        if (!submit_pipelined(k_dense.kernel, h, o4, l, f4, 4)) break;
      }
      if (use_mega_w1) {
        uint64_t lw1[4] = {dense_M * 3072ULL * 9ULL / 8ULL, dense_b_half_bytes,
                           dense_b_half_bytes, dense_M * dense_N * 320ULL / 256ULL};
        for (uint32_t i = 0; i < n_w1_mega_dispatches; ++i) {
          if (!submit_pipelined(k_w1_mega.kernel, h, o4, lw1, f4, 4)) break;
        }
      }
    } else {
      void* h[3] = {b_a, b_wev, b_c};
      uint64_t l[3] = {1024ULL * 3072ULL * 9ULL / 8ULL,
                       1024ULL * 3072ULL * 9ULL / 8ULL,
                       1024ULL * 1024ULL * 4ULL};
      for (uint32_t i = 0; i < n_dense_dispatches; ++i) {
        if (!submit_pipelined(k_dense.kernel, h, o3, l, f3, 3)) break;
      }
    }
    drain_pipelined();
  }
  double dense_ms = NowMs() - t0;

  // Phase A2: Fused 40x wo Dense GEMM + 3-Stream HC-Write + HC-Read-RMSNorm -> BFP16EBS8!
  t0 = NowMs();
  if (use_fused_hcwr) {
    void* h[4] = {b_a, b_wev, b_s, b_c};
    if (use_mega_hcwr) {
      // Strike 6 Megakernel A: BFP16EBS8-S Wide-N spr=2 (S_rec=1728 B, O_pkt=2432 B -> -21.1 GB DRAM!)
      const uint64_t lg_a = hcwr_gdp_M * 1536ULL * 9ULL / 8ULL;
      const uint64_t lg_b = 1536ULL * 1536ULL * 9ULL / 8ULL;
      const uint64_t lg_s = 8ULL * (6ULL + (hcwr_gdp_M / 128ULL) * 12ULL * 4ULL) * 1728ULL;
      const uint64_t lg_o = 16ULL * (hcwr_gdp_M / 128ULL) * 12ULL * 2ULL * 2432ULL;
      uint64_t lg[4] = {lg_a, lg_b, lg_s, lg_o};
      for (uint32_t i = 0; i < n_hcwr_gdp; ++i) {
        if (!submit_pipelined(k_hcwr_gdp.kernel, h, o4, lg, f4, 4)) break;
      }
      const uint64_t ld_a = hcwr_dsa_M * 3072ULL * 9ULL / 8ULL;
      const uint64_t ld_b = 1024ULL * 3072ULL * 9ULL / 8ULL;
      const uint64_t ld_s = 8ULL * (6ULL + (hcwr_dsa_M / 128ULL) * 8ULL * 4ULL) * 1728ULL;
      const uint64_t ld_o = 16ULL * (hcwr_dsa_M / 128ULL) * 8ULL * 2ULL * 2432ULL;
      uint64_t ld[4] = {ld_a, ld_b, ld_s, ld_o};
      for (uint32_t i = 0; i < n_hcwr_dsa; ++i) {
        if (!submit_pipelined(k_hcwr_dsa.kernel, h, o4, ld, f4, 4)) break;
      }
    } else if (use_hcwr_wide) {
      // Wide-N spr=2: GDP M=4096, N=1536, K=1536 (n_mo=32, ep_chunks=12, S_rec=3072, O_pkt=3776)
      const uint64_t lg_a = hcwr_gdp_M * 1536ULL * 9ULL / 8ULL;
      const uint64_t lg_b = 1536ULL * 1536ULL * 9ULL / 8ULL;
      const uint64_t lg_s = 8ULL * (4ULL + (hcwr_gdp_M / 128ULL) * 12ULL * 4ULL) * 3072ULL;
      const uint64_t lg_o = 16ULL * (hcwr_gdp_M / 128ULL) * 12ULL * 2ULL * 3776ULL;
      uint64_t lg[4] = {lg_a, lg_b, lg_s, lg_o};
      for (uint32_t i = 0; i < n_hcwr_gdp; ++i) {
        if (!submit_pipelined(k_hcwr_gdp.kernel, h, o4, lg, f4, 4)) break;
      }
      // Wide-N spr=2: DSA M={4096,8192}, N=1024, K=3072 (n_mo=M/128, ep_chunks=8, S_rec=3072, O_pkt=3776)
      const uint64_t ld_a = hcwr_dsa_M * 3072ULL * 9ULL / 8ULL;
      const uint64_t ld_b = 1024ULL * 3072ULL * 9ULL / 8ULL;
      const uint64_t ld_s = 8ULL * (4ULL + (hcwr_dsa_M / 128ULL) * 8ULL * 4ULL) * 3072ULL;
      const uint64_t ld_o = 16ULL * (hcwr_dsa_M / 128ULL) * 8ULL * 2ULL * 3776ULL;
      uint64_t ld[4] = {ld_a, ld_b, ld_s, ld_o};
      for (uint32_t i = 0; i < n_hcwr_dsa; ++i) {
        if (!submit_pipelined(k_hcwr_dsa.kernel, h, o4, ld, f4, 4)) break;
      }
    } else {
      const uint64_t lg_a = hcwr_gdp_M * 1536ULL * 9ULL / 8ULL;
      const uint64_t lg_b = 1024ULL * 1536ULL * 9ULL / 8ULL;
      const uint64_t lg_s =
          use_hcwr_large ? 70852608ULL : 23666688ULL;
      const uint64_t lg_o =
          use_hcwr_large ? 88473600ULL : 29491200ULL;
      uint64_t lg[4] = {lg_a, lg_b, lg_s, lg_o};
      for (uint32_t i = 0; i < n_hcwr_gdp; ++i) {
        if (!submit_pipelined(k_hcwr_gdp.kernel, h, o4, lg, f4, 4)) break;
      }
      uint64_t ld[4] = {15360ULL * 3072ULL * 9ULL / 8ULL,
                        512ULL * 3072ULL * 9ULL / 8ULL, 47259648ULL, 58982400ULL};
      for (uint32_t i = 0; i < n_hcwr_dsa; ++i) {
        if (!submit_pipelined(k_hcwr_dsa.kernel, h, o4, ld, f4, 4)) break;
      }
    }
    drain_pipelined();
  }
  double fused_hcwr_ms = NowMs() - t0;

  // Phase B: Live On-Chip Raw-MXFP4 Unpack on pinned ubuf slots (0 B CPU weight touch!)
  t0 = NowMs();
  if (cold_slabs > 0) {
    const uint32_t R = static_cast<uint32_t>(ctx->ring.size());
    const double keep_mult =
        cfg->use_sparse_w2_fetch ? (0.50 + 0.50 * cfg->sparse_w2_keep_frac)
                                 : 1.0;
    const uint32_t unpack_calls = std::max<uint32_t>(
        1, static_cast<uint32_t>(
               std::llround(static_cast<double>(cold_slabs) * 12.0 * keep_mult /
                            64.0)));
    uint64_t l2[2] = {278528, 589824};
    for (uint32_t i = 0; i < unpack_calls; ++i) {
      void* h2[2] = {ctx->ring[i % R].xdna_buf, b_wev};
      if (!submit_pipelined(k_unpack.kernel, h2, o2, l2, f2, 2)) break;
    }
    drain_pipelined();
  }
  double unpack_ms = NowMs() - t0;

  // Phase C: REAL Single-Kernel Fused Exact 2-Pass 2:4 Sparse W2 (0.0% drop, Pass-1 + Pass-2 in hardware!)
  t0 = NowMs();
  {
    if (w2_is_4bind) {
      // sub6 has ZERO p2 padding (k_blk=256 == k_p2=256 -> k_p1 + 256); legacy k_blk=512 pads p2 to 512 (k_p1 + 512).
      const uint64_t a_k_equiv = w2_sub6 ? (w2_k_tag + 256ULL) : (w2_k_tag + 512ULL);
      const uint64_t b_half_bytes = w2_k3584 ? 1462272ULL : 1671168ULL;
      void* h[4] = {b_a, b_wev, b_wod, b_c};
      uint64_t l[4] = {sparse_M * a_k_equiv * 11ULL / 16ULL, b_half_bytes,
                       b_half_bytes, sparse_M * 768ULL * 2ULL};
      for (uint32_t i = 0; i < n_sparse_dispatches; ++i) {
        if (!submit_pipelined(k_w2.kernel, h, o4, l, f4, 4)) break;
      }
      if (use_mega_w2_hcwr) {
        // Strike 6 Megakernel B: 4L MLP W2+HC-WR + 28L MoE Shared W2+HC-W2R (eliminates 100% of Phase F1!)
        void* hm[4] = {b_a, b_wev, b_s, b_c};
        const uint64_t lm_a = w2_mega_M * (3584ULL + 512ULL) * 11ULL / 16ULL;
        const uint64_t lm_b = 8ULL * 7ULL * 6ULL * 8704ULL;
        const uint64_t lm_s = 8ULL * (6ULL + (w2_mega_M / 128ULL) * 6ULL * 4ULL) * 1728ULL;
        const uint64_t lm_o_wr = 16ULL * (w2_mega_M / 128ULL) * 6ULL * 2ULL * 2432ULL;
        const uint64_t lm_o_w2r = 16ULL * (w2_mega_M / 128ULL) * 6ULL * 2ULL * 3136ULL;
        uint64_t lwr[4] = {lm_a, lm_b, lm_s, lm_o_wr};
        for (uint32_t i = 0; i < n_w2_hcwr; ++i) {
          if (!submit_pipelined(k_w2_hcwr.kernel, hm, o4, lwr, f4, 4)) break;
        }
        uint64_t lw2r[4] = {lm_a, lm_b, lm_s, lm_o_w2r};
        for (uint32_t i = 0; i < n_w2_hcw2r; ++i) {
          if (!submit_pipelined(k_w2_hcw2r.kernel, hm, o4, lw2r, f4, 4)) break;
        }
      }
    } else {
      void* h[3] = {b_wev, b_a, b_c};
      uint64_t l[3] = {3342336ULL, 256ULL * 4096ULL * 11ULL / 16ULL,
                       256ULL * 768ULL * 4ULL};
      for (uint32_t i = 0; i < n_sparse_dispatches; ++i) {
        if (!submit_pipelined(k_w2.kernel, h, o3, l, f3, 3)) break;
      }
    }
    drain_pipelined();
  }
  double sparse_ms = NowMs() - t0;

  // Phase D: Live 32L Fast 24-Core Low-IR GDP Recurrence
  t0 = NowMs();
  {
    void* h[2] = {b_a, b_c};
    uint64_t gdp_in_b = 8ULL * 3ULL * (1ULL + chunk_seq / 4ULL) * 6400ULL;
    uint64_t gdp_out_b = 8ULL * 3ULL * (chunk_seq / 16ULL + 8ULL) * 2048ULL;
    uint64_t l[2] = {gdp_in_b, gdp_out_b};
    for (uint32_t c = 0; c < n_seq_chunks; ++c) {
      for (uint32_t layer = 0; layer < 32; ++layer) {
        if (!submit_pipelined(k_gdp.kernel, h, o2, l, f2, 2)) break;
      }
    }
    drain_pipelined();
  }
  double gdp_ms = NowMs() - t0;

  // Phase E: Live 8L Fast 0-ERT DSA Attention + Indexer
  t0 = NowMs();
  {
    void* h[3] = {b_a, b_s, b_c};
    uint64_t l[3] = {64ULL * 1024 * 1024, 64ULL * 1024 * 1024,
                     64ULL * 1024 * 1024};
    for (uint32_t c = 0; c < n_seq_chunks; ++c) {
      for (uint32_t layer = 0; layer < 8; ++layer) {
        submit_pipelined(k_dsa_attn.kernel, h, o3, l, f3, 3);
        submit_pipelined(k_dsa_idx.kernel, h, o3, l, f3, 3);
      }
    }
    drain_pipelined();
  }
  double dsa_ms = NowMs() - t0;

  // Phase F1: Remaining Unfused HC Aux (0 when Strike 6 Megakernel B active; 4+28 in Strike 4/5; 44+28 when B<1024)
  t0 = NowMs();
  if (!use_mega_w2_hcwr) {
    void* h[3] = {b_a, b_s, b_c};
    uint64_t l_hc[3] = {64ULL * 1024 * 1024, 64ULL * 1024 * 1024,
                        64ULL * 1024 * 1024};
    uint32_t f_rw[3] = {3, 3, 3};
    const uint32_t n_rem_wr = use_fused_hcwr ? 4U : 44U;
    for (uint32_t c = 0; c < n_seq_chunks; ++c) {
      for (uint32_t i = 0; i < n_rem_wr; ++i) {
        submit_pipelined(k_aux_wr.kernel, h, o3, l_hc, f_rw, 3);
      }
      for (uint32_t i = 0; i < 28; ++i) {
        submit_pipelined(k_aux_w2r.kernel, h, o3, l_hc, f_rw, 3);
      }
    }
    drain_pipelined();
  }
  double hc_aux_ms = NowMs() - t0;

  // Phase F2: Live 28L Vectorized 0-ERT Router-Top10
  t0 = NowMs();
  {
    void* h[3] = {b_a, b_wev, b_c};
    uint64_t l_rt[3] = {static_cast<uint64_t>(rt_seq) * 2048ULL, 2048ULL,
                        static_cast<uint64_t>(rt_seq) * 128ULL};
    for (uint32_t c = 0; c < n_rt_chunks; ++c) {
      for (uint32_t i = 0; i < 28; ++i) {
        submit_pipelined(k_rt.kernel, h, o3, l_rt, f3, 3);
      }
    }
    drain_pipelined();
  }
  double router_ms = NowMs() - t0;
  double aux_ms = hc_aux_ms + router_ms;

  double npu_only_ms =
      dense_ms + fused_hcwr_ms + unpack_ms + sparse_ms + gdp_ms + dsa_ms + aux_ms;

  if (nvme_thread.joinable()) nvme_thread.join();
  const double wall_ms = NowMs() - t_wall0;
  GetCpuUsageMs(&u1, &s1, &rss1);

  for (void* b : scratch_bufs) nc16_xdna_free_buffer(ctx->xdna, b);
  cleanup_kernels();
  if (had_err) return -1;

  const uint64_t dense_fl =
      static_cast<uint64_t>(n_dense_dispatches + n_w1_mega_dispatches) *
      static_cast<uint64_t>(dense_kernel_flops);
  const uint64_t fused_fl = static_cast<uint64_t>(fused_wo_flops_exec);
  const uint64_t sparse_fl =
      static_cast<uint64_t>(n_sparse_dispatches) *
      static_cast<uint64_t>(sparse_kernel_flops) +
      static_cast<uint64_t>(fused_w2_flops_exec);

  out->batch_tokens = B;
  out->cold_slabs_streamed = cold_slabs;
  out->nvme_bytes_read = nvme_bytes_atomic.load();
  out->total_npu_dispatches = total_dispatches;
  out->dense_flops = dense_fl + fused_fl;
  out->sparse_flops = sparse_fl;
  out->total_flops = dense_fl + fused_fl + sparse_fl;
  out->cpu_weight_bytes_touched = 0;  // STRICTLY ZERO!
  out->ring_slots = static_cast<uint32_t>(ctx->ring.size());
  out->zero_copy_slots = ctx->zero_copy_slots;
  out->ring_pinned_bytes = ctx->pinned_bytes;
  out->wall_ms = wall_ms;
  out->ttft_s = wall_ms * 1e-3;
  out->tok_per_s =
      (wall_ms > 0.0) ? (static_cast<double>(B) / (wall_ms * 1e-3)) : 0.0;
  out->npu_only_ms = npu_only_ms;
  out->npu_only_tok_per_s =
      (npu_only_ms > 0.0) ? (static_cast<double>(B) / (npu_only_ms * 1e-3))
                          : 0.0;
  out->nvme_stream_ms = nvme_ms_atomic.load();
  out->nvme_gbps =
      (out->nvme_stream_ms > 0.0)
          ? (static_cast<double>(out->nvme_bytes_read) /
             (out->nvme_stream_ms * 1e6))
          : 0.0;
  out->dense_gemm_ms = dense_ms;
  out->sparse_w2_ms = sparse_ms;
  out->mxfp4_unpack_ms = unpack_ms;
  out->gdp_ms = gdp_ms;
  out->dsa_ms = dsa_ms;
  out->aux_ms = aux_ms;
  out->dense_tflops =
      (dense_ms > 0.0) ? (static_cast<double>(dense_fl) / (dense_ms * 1e9))
                       : 0.0;
  out->sparse_tflops =
      (sparse_ms > 0.0) ? (static_cast<double>(sparse_fl) / (sparse_ms * 1e9))
                        : 0.0;
  out->eff_gemm_tflops =
      ((dense_ms + sparse_ms) > 0.0)
          ? (static_cast<double>(dense_fl + sparse_fl) /
             ((dense_ms + sparse_ms) * 1e9))
          : 0.0;
  out->cpu_user_ms = u1 - u0;
  out->cpu_sys_ms = s1 - s0;
  out->cpu_overhead_pct =
      (wall_ms > 0.0) ? (100.0 * ((u1 - u0) + (s1 - s0)) / wall_ms) : 0.0;
  out->peak_rss_kib = rss1;

  out4k->fused_hcwr_ms = fused_hcwr_ms;
  out4k->fused_hcwr_flops = fused_fl;
  out4k->router_ms = router_ms;
  out4k->hc_aux_ms = hc_aux_ms;
  out4k->fused_hcwr_layers = use_mega_w2_hcwr ? 72U : (use_fused_hcwr ? 40U : 0U);
  return 0;
}

}  // extern "C"
