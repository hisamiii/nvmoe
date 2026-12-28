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

// ---------------------------------------------------------------------------
// Native AQL / KFD profiling (zero overhead when off, zero rocprofv3 PMC)
// ---------------------------------------------------------------------------

// Profiling flags for nc16_hal_profile_begin().
#define NC16_HAL_PROFILE_FLAG_NONE 0u
#define NC16_HAL_PROFILE_FLAG_ALL_SUBS (1u << 0)     // Aggregate all subs (like NC16_HAL_PROFILE=2)
#define NC16_HAL_PROFILE_FLAG_QUEUE_EVENTS (1u << 1) // Also capture host queue submit/ready events

// Clock modes for in-kernel .loom source-region probes (slot layout matches
// tools/loom_probe.py and tools/loom_prof.py).
#define NC16_HAL_PROBE_MAGIC UINT64_C(0x4C4F4F4D50524F46)  // "LOOMPROF"
#define NC16_HAL_PROBE_VERSION 1u
#define NC16_HAL_PROBE_HEADER_U64S 8u
#define NC16_HAL_PROBE_SLOT_U64S 4u
#define NC16_HAL_PROBE_CLOCK_REALTIME 0u  // s_sendmsg_rtn_b32 (100 MHz)
#define NC16_HAL_PROBE_CLOCK_CYCLES 1u    // s_getreg_b32 HW_REG_SHADER_CYCLES
#define NC16_HAL_PROBE_CLOCK_BOTH 2u      // realtime in total_ticks + cycles in aux_ticks

typedef struct nc16_hal_dispatch_record_t {
  uint64_t submission_id;
  uint64_t executable_id;
  uint32_t function_ordinal;
  uint32_t command_index;
  uint32_t workgroup_count[3];
  uint32_t pad;
  uint64_t start_tick;
  uint64_t end_tick;
} nc16_hal_dispatch_record_t;

typedef struct nc16_hal_profile_summary_t {
  uint64_t ts_freq_hz;
  uint64_t total_submissions;
  uint64_t total_dispatches;
  uint64_t dropped_events;
  double gpu_span_ms;         // global max_end - min_start across submissions
  double gpu_busy_ms;         // union of dispatch intervals inside submissions
  double sum_dispatches_ms;   // raw sum of (end - start) across dispatches
  double intra_cb_bubble_ms;  // sum of (sub_span - sub_union_busy) inside CBs
  double inter_cb_bubble_ms;  // sum of max(0, next_sub_start - prev_sub_end)
  double overlap_ms;          // sum_dispatches_ms - gpu_busy_ms (async overlap)
  double host_submit_ms;
  double host_wait_ms;
  uint64_t host_submits;
  uint64_t host_waits;
} nc16_hal_profile_summary_t;

typedef struct nc16_hal_probe_header_t {
  uint64_t magic;
  uint64_t version;
  uint64_t clock_mode;
  uint64_t clock_freq_hz;
  uint64_t num_regions;
  uint64_t flags;
  uint64_t reserved[2];
} nc16_hal_probe_header_t;

typedef struct nc16_hal_probe_slot_t {
  uint64_t total_ticks;
  uint64_t sample_count;
  uint64_t aux_ticks;
  uint64_t reserved;
} nc16_hal_probe_slot_t;

// Opt-in runtime profiling lifecycle (zero overhead when never started).
int nc16_hal_profile_begin(void* ctx, uint32_t flags);
int nc16_hal_profile_end(void* ctx);
int nc16_hal_profile_is_enabled(void* ctx);
int nc16_hal_profile_get_summary(void* ctx,
                                 nc16_hal_profile_summary_t* out_summary);
int nc16_hal_profile_dump_json(void* ctx, const char* json_path);

// In-kernel clock-probe scratch buffer helpers (zero GPU touch in parse).
void* nc16_hal_probe_alloc(void* ctx, uint32_t num_regions, uint32_t clock_mode,
                           uint64_t clock_freq_hz);
int nc16_hal_probe_reset(void* buf_handle, uint32_t num_regions,
                         uint32_t clock_mode, uint64_t clock_freq_hz);
int nc16_hal_probe_read(void* buf_handle, uint32_t max_regions,
                        nc16_hal_probe_header_t* out_header,
                        nc16_hal_probe_slot_t* out_slots);

// Pure CPU/offline timeline & probe-buffer analyzers (NEVER open /dev/kfd).
int nc16_hal_analyze_dispatches(const nc16_hal_dispatch_record_t* records,
                                uint32_t count, uint64_t ts_freq_hz,
                                nc16_hal_profile_summary_t* out_summary);
int nc16_hal_probe_parse_buffer(const void* data, uint64_t byte_length,
                                nc16_hal_probe_header_t* out_header,
                                nc16_hal_probe_slot_t* out_slots,
                                uint32_t max_slots);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // NC16_RUNTIME_LOOM_GPU_HAL_H_
