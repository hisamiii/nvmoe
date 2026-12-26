// Copyright 2026 NemoChonk-16G Contributors
// Pure hrx-loom 0.3.0 (iree_hal + libamdf) event-driven gfx1151 GPU HAL bridge.
//
// Zero busy-spin (rdna://0?completion_spin_ns=0 + IREE_ASYNC_WAIT_FLAG_NONE),
// zero clock caps (DPM=auto), zero llama.cpp, unified host-visible device-local
// buffers (zero CPU<->GPU copy on Strix Halo LPDDR5X).

#ifndef NC16_RUNTIME_LOOM_GPU_HAL_H_
#define NC16_RUNTIME_LOOM_GPU_HAL_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Opens a Loom HAL device (default: "rdna://0?completion_spin_ns=0").
// Returns opaque context handle or NULL on error (check nc16_hal_last_error).
void* nc16_hal_open(const char* device_uri);
void nc16_hal_close(void* ctx);
const char* nc16_hal_last_error(void);

// Allocates a persistently host-mapped, GPU-dispatchable unified buffer from
// the HAL staging/unified pool. Writes the persistent host pointer to
// *out_host_ptr (aligned to >= min_alignment, e.g. 4096 for O_DIRECT).
void* nc16_hal_alloc_buffer(void* ctx, uint64_t byte_length,
                            uint64_t min_alignment, void** out_host_ptr);

// Allocates a 4K-aligned normal host RAM buffer (posix_memalign) and imports it
// zero-copy into the GPU HAL pool via iree_hal_pool_import_buffer(HOST_POINTER)
// so O_DIRECT io_uring DMAs straight into GPU-visible unified RAM (0 bounce copy!).
// Falls back to nc16_hal_alloc_buffer if host import is unsupported.
// Writes *out_is_direct_io_safe = 1 on zero-copy host import, 0 on fallback.
void* nc16_hal_alloc_direct_io_buffer(void* ctx, uint64_t byte_length,
                                      uint64_t min_alignment,
                                      void** out_host_ptr,
                                      int* out_is_direct_io_safe);

void nc16_hal_free_buffer(void* ctx, void* buf_handle);
uint64_t nc16_hal_buffer_size(void* buf_handle);
void* nc16_hal_buffer_host_ptr(void* buf_handle);
uint64_t nc16_hal_total_allocated_bytes(void* ctx);
uint64_t nc16_hal_total_imported_bytes(void* ctx);

// Loads a pre-compiled amdgpu-hsaco binary (from loom-compile --format=amdgpu-hsaco).
void* nc16_hal_load_hsaco(void* ctx, const char* hsaco_path);
void nc16_hal_unload_hsaco(void* ctx, void* exec_handle);

// Resolves a kernel export symbol and caches its reflected constant/binding ABI.
void* nc16_hal_lookup_kernel(void* ctx, void* exec_handle,
                             const char* export_name);
int nc16_hal_kernel_info(void* kernel_handle, uint32_t* out_const_bytes,
                         uint32_t* out_num_const_params,
                         uint32_t* out_num_bindings);

// Coalesced batched command-buffer recording & event-driven execution.
int nc16_hal_batch_begin(void* ctx);
int nc16_hal_batch_dispatch(void* ctx, void* kernel_handle, uint32_t gx,
                            uint32_t gy, uint32_t gz,
                            const uint64_t* scalar_vals, uint32_t n_scalars,
                            void* const* buf_handles,
                            const uint64_t* buf_offsets,
                            const uint64_t* buf_lengths, uint32_t n_bufs,
                            int barrier_after);
int nc16_hal_batch_barrier(void* ctx);
int nc16_hal_batch_submit_async(void* ctx, uint64_t* out_signal_val);
int nc16_hal_batch_submit_device_only(void* ctx, uint64_t* out_signal_val);
int nc16_hal_wait(void* ctx, uint64_t signal_val);
int nc16_hal_batch_submit_and_wait(void* ctx);

// Reusable (non-ONE_SHOT) command-buffer recording & zero-recording replay.
int nc16_hal_batch_begin_reusable(void* ctx);
void* nc16_hal_batch_finalize_reusable(void* ctx);
int nc16_hal_reusable_submit_async(void* ctx, void* cb_handle,
                                   uint64_t* out_signal_val);
void nc16_hal_reusable_release(void* ctx, void* cb_handle);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // NC16_RUNTIME_LOOM_GPU_HAL_H_
