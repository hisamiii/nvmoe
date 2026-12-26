// Copyright 2026 NemoChonk-16G Contributors
// Pure hrx-loom (loom-main iree_hal + libamdf) in-process XDNA2 NPU HAL bridge
// + Linux 7.3 amdkfd/amdxdna zero-copy dmabuf / unified-THP handoff C ABI.
//
// Strictly 100% NPU-only during prefill (xdna://0?columns=8 -> /dev/accel/accel0,
// gpu_dispatches == 0, 0% GPU). Never touches /dev/kfd unless explicit GPU handoff
// registration is requested after prefill completes.

#ifndef NC16_RUNTIME_LOOM_NPU_HAL_H_
#define NC16_RUNTIME_LOOM_NPU_HAL_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Opens an XDNA2 NPU HAL context (strictly xdna:// URI, e.g. "xdna://0?columns=8").
// Refuses non-xdna URIs so GPU /dev/kfd can never be accidentally opened.
void* nc16_xdna_open(const char* device_uri);
void nc16_xdna_close(void* ctx);
const char* nc16_xdna_last_error(void);

// Allocates a persistently host-mapped, XDNA-dispatchable buffer from the HAL
// staging pool. Writes host pointer to *out_host_ptr.
void* nc16_xdna_alloc_buffer(void* ctx, uint64_t byte_length,
                             uint64_t min_alignment, void** out_host_ptr);

// Allocates a 2 MiB THP / 4K-aligned host buffer and attempts zero-copy
// HOST_POINTER import into the XDNA HAL pool; falls back cleanly to
// nc16_xdna_alloc_buffer if external host import is unavailable.
void* nc16_xdna_alloc_unified_buffer(void* ctx, uint64_t byte_length,
                                     uint64_t min_alignment,
                                     void** out_host_ptr,
                                     int* out_is_zero_copy_imported);

void nc16_xdna_free_buffer(void* ctx, void* buf_handle);
uint64_t nc16_xdna_buffer_size(void* buf_handle);
void* nc16_xdna_buffer_host_ptr(void* buf_handle);

// Explicit noncoherent CPU <-> XDNA2 cache maintenance for a buffer range.
int nc16_xdna_flush_buffer(void* buf_handle, uint64_t offset, uint64_t length);
int nc16_xdna_invalidate_buffer(void* buf_handle, uint64_t offset,
                                uint64_t length);

// Loads a compiled .xdna ELF binary (from loom-compile --target=amd.xdna.aie2p:...).
void* nc16_xdna_load_elf(void* ctx, const char* elf_path);
void nc16_xdna_unload_elf(void* ctx, void* exec_handle);

// Looks up an exported pipeline kernel symbol (e.g. "nc16_gdp_fused_24core").
void* nc16_xdna_lookup_kernel(void* ctx, void* exec_handle,
                              const char* export_name);
int nc16_xdna_kernel_info(void* kernel_handle, uint32_t* out_const_bytes,
                          uint32_t* out_num_bindings);

// Synchronous event-driven dispatch of an AIE2P kernel on /dev/accel/accel0.
// Automatically flushes input/inout buffers before dispatch and invalidates
// output/inout buffers after completion when auto_cache_sync != 0.
// buf_access_flags[i]: 1 = READ (flush before), 2 = WRITE (invalidate after),
//                      3 = READ|WRITE (both). If NULL, flushes & invalidates all.
int nc16_xdna_dispatch_sync(void* ctx, void* kernel_handle,
                            void* const* buf_handles,
                            const uint64_t* buf_offsets,
                            const uint64_t* buf_lengths,
                            const uint32_t* buf_access_flags,
                            uint32_t n_bufs, int auto_cache_sync,
                            uint64_t* out_exec_ns);

// Asynchronous pipelined dispatch onto the XDNA timeline semaphore (0 host wait
// bubbles between consecutive kernels!). Returns 0 on success and writes the
// timeline semaphore signal value to *out_signal_value.
int nc16_xdna_dispatch_async(void* ctx, void* kernel_handle,
                             void* const* buf_handles,
                             const uint64_t* buf_offsets,
                             const uint64_t* buf_lengths,
                             const uint32_t* buf_access_flags,
                             uint32_t n_bufs, int auto_flush_inputs,
                             uint64_t* out_signal_value);

// Blocks until the XDNA timeline semaphore reaches target_signal_value (or
// the latest submitted signal when target_signal_value == 0).
int nc16_xdna_wait_signal(void* ctx, uint64_t target_signal_value);

// Telemetry counters (real hardware dispatches on /dev/accel/accel0).
void nc16_xdna_stats(void* ctx, uint64_t* out_dispatches,
                     uint64_t* out_total_exec_ns,
                     uint64_t* out_allocated_bytes,
                     uint64_t* out_imported_bytes);

// Live /dev/accel/accel0 power mode and clock metadata via AMDXDNA DRM ioctls.
// power_mode: 0=DEFAULT, 1=LOW, 2=MEDIUM, 3=HIGH, 4=TURBO (1800 MHz max DPM).
// Setting power_mode requires CAP_SYS_ADMIN (DRM_ROOT_ONLY) and TURBO requires
// 0 active hwctx; pass -1 to query only. Never touches GPU /dev/kfd or GPU DPM.
typedef struct nc16_xdna_clock_info_c {
  uint32_t power_mode;
  uint32_t mp_npu_mhz;
  uint32_t h_clock_mhz;
  uint64_t clk_max_mhz;
  uint64_t tops_max;
  uint64_t tops_curr;
  uint64_t task_curr;
} nc16_xdna_clock_info_c_t;

int nc16_xdna_get_clock_info(const char* accel_path,
                             nc16_xdna_clock_info_c_t* out_info);
int nc16_xdna_set_power_mode(const char* accel_path, uint32_t power_mode);

// ---------------------------------------------------------------------------
// Zero-copy dmabuf / UnifiedThpPool bridge C ABI (runtime/dmabuf_bridge.{h,cc})
// ---------------------------------------------------------------------------

typedef struct nc16_bridge_caps_c {
  int32_t kfd_accessible;
  int32_t xdna_accessible;
  int32_t drm_render_accessible;
  int32_t has_booted_dmabuf_prefault_bug;
  int32_t recommended_mode;  // 0=ArchAUnifiedThp, 1=ArchBHybridStreaming, 2=CpuFallback
  uint64_t memlock_soft_bytes;
  uint64_t memlock_hard_bytes;
  char kernel_release[128];
} nc16_bridge_caps_c_t;

// Passive capability probe (does NOT open /dev/kfd or /dev/accel/accel0).
void nc16_bridge_probe_caps(uint64_t desired_npu_pool_bytes,
                            nc16_bridge_caps_c_t* out_caps);

// Explicit x86_64 CLFLUSH + MFENCE helpers for noncoherent CPU <-> XDNA2.
void nc16_bridge_flush_cpu_for_npu(const void* addr, uint64_t len);
void nc16_bridge_invalidate_cpu_from_npu(const void* addr, uint64_t len);

// Move-only 2 MiB THP unified handoff pool (<= 16 GiB cap, 0 GPU/NPU opens).
void* nc16_bridge_thp_alloc(uint64_t size_bytes, int touch_pages);
void nc16_bridge_thp_free(void* thp_handle);
void* nc16_bridge_thp_data(void* thp_handle);
uint64_t nc16_bridge_thp_size(void* thp_handle);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // NC16_RUNTIME_LOOM_NPU_HAL_H_
