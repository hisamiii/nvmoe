// Copyright 2026 NemoChonk-16G Contributors
// Pure hrx-loom (loom-main iree_hal + libamdf) in-process XDNA2 NPU HAL bridge
// + Linux 7.3 amdkfd/amdxdna zero-copy dmabuf / UnifiedThpPool C ABI.

#include "loom_npu_hal.h"

#include <errno.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <unordered_set>
#include <vector>

#include "dmabuf_bridge.h"
#include "iree/base/api.h"
#include "iree/hal/api.h"
#include "iree/hal/driver/amd/registration/driver_module.h"
#include "iree/hal/driver/amd/xdna/executable_storage.h"
#include "iree/tooling/device_util.h"
#include "loom/tooling/execution/hal/runtime.h"

namespace {

thread_local std::string g_xdna_last_error;

// Continuation tracking for multi-invocation HRX array_program executables
// (e.g. 4-row cascade dense with LOOM_EXP_PANEL_GROUPS). When the exact same
// function runs back-to-back and publishes >=2 invocations, invocation 1 skips
// the ~0.78 ms tile-program setup and executes compute directly.
using ContKey = std::tuple<const void*, uint64_t, uint64_t>;
std::map<ContKey, amdf_xdna_kernel_command_t> g_cont_cmd_map;
const void* g_last_cont_fn = nullptr;
uint64_t g_last_cont_ns = 0;
// Linux amdxdna runtime autosuspend defaults to 5000 ms, which power-gates
// the AIE2P array and wipes tile PMEM. Invalidate the continuation cache after
// 2000 ms of inactivity so the first dispatch after any idle pause reloads
// column programs cleanly instead of hitting FIRMWARE status 0x8.
constexpr uint64_t kContMaxIdleNs = 2000000000ULL;

void ResetContinuationState() {
  g_last_cont_fn = nullptr;
  g_last_cont_ns = 0;
}

void SetError(const std::string& msg) { g_xdna_last_error = msg; }

void SetStatusError(const char* prefix, iree_status_t status) {
  if (iree_status_is_ok(status)) return;
  char buf[1024];
  iree_host_size_t len = 0;
  if (iree_status_format(status, sizeof(buf), buf, &len)) {
    g_xdna_last_error = std::string(prefix) + ": " + std::string(buf, len);
  } else {
    g_xdna_last_error =
        std::string(prefix) + ": status=" +
        std::to_string(static_cast<int>(iree_status_code(status)));
  }
  iree_status_ignore(status);
}

uint64_t NowMonotonicNs() {
  struct timespec ts {};
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL +
         static_cast<uint64_t>(ts.tv_nsec);
}

struct XdnaBuffer {
  iree_hal_buffer_t* buffer = nullptr;
  iree_hal_buffer_mapping_t mapping = {};
  void* host_ptr = nullptr;
  bool mapped = false;
  bool is_host_imported = false;
  bool is_coherent = false;
  uint64_t byte_length = 0;
};

struct XdnaKernel {
  iree_hal_executable_t* executable = nullptr;
  iree_hal_executable_function_t function = {};
  uint32_t constant_byte_length = 0;
  uint16_t binding_count = 0;
};

struct XdnaExecutable {
  iree_hal_executable_t* executable = nullptr;
  std::vector<std::unique_ptr<XdnaKernel>> kernels;
};

struct XdnaContext {
  loom_run_hal_runtime_t rt = {};
  bool rt_init = false;
  iree_hal_pool_t* host_import_pool = nullptr;
  const iree_hal_executable_target_t* exec_target = nullptr;
  iree_hal_semaphore_t* timeline_sem = nullptr;
  uint64_t next_signal = 0;
  uint64_t completed_signal = 0;
  std::unordered_set<XdnaBuffer*> buffers;
  std::unordered_set<XdnaExecutable*> executables;
  uint64_t total_dispatches = 0;
  uint64_t total_exec_ns = 0;
  uint64_t total_allocated_bytes = 0;
  uint64_t total_imported_bytes = 0;
};

void EnsureDriversRegistered() {
  static bool registered = false;
  if (!registered) {
    iree_status_t st = iree_hal_amd_driver_module_register(
        iree_hal_available_driver_registry());
    if (!iree_status_is_ok(st) &&
        iree_status_code(st) != IREE_STATUS_ALREADY_EXISTS) {
      SetStatusError("register_amd_drivers", st);
    } else {
      iree_status_ignore(st);
    }
    registered = true;
  }
}

}  // namespace

extern "C" {

iree_status_t __real_iree_hal_amd_xdna_executable_storage_query_invocation(
    const iree_hal_amd_xdna_image_t* image, uint32_t entry_ordinal,
    iree_host_size_t storage_count,
    const iree_hal_amd_xdna_executable_storage_t* storage,
    amdf_xdna_kernel_command_t* out_command);

iree_status_t __wrap_iree_hal_amd_xdna_executable_storage_query_invocation(
    const iree_hal_amd_xdna_image_t* image, uint32_t entry_ordinal,
    iree_host_size_t storage_count,
    const iree_hal_amd_xdna_executable_storage_t* storage,
    amdf_xdna_kernel_command_t* out_command) {
  iree_status_t st =
      __real_iree_hal_amd_xdna_executable_storage_query_invocation(
          image, entry_ordinal, storage_count, storage, out_command);
  if (!iree_status_is_ok(st)) return st;
  const iree_hal_amd_xdna_image_tables_t* tables =
      iree_hal_amd_xdna_image_tables(image);
  const iree_xdna_elf_entry_record_t entry =
      iree_hal_amd_xdna_image_tables_entry(tables, entry_ordinal);
  if (entry.invocation_count >= 2) {
    const iree_xdna_elf_invocation_record_t inv =
        iree_hal_amd_xdna_image_tables_invocation(tables,
                                                  entry.first_invocation + 1);
    if (inv.allocation_use < storage_count) {
      const uint32_t alloc_ord = iree_hal_amd_xdna_image_tables_allocation_use(
          tables, entry.first_allocation_use + inv.allocation_use);
      const iree_xdna_elf_allocation_record_t allocation =
          iree_hal_amd_xdna_image_tables_allocation(tables, alloc_ord);
      const iree_hal_amd_xdna_executable_storage_t* backing =
          &storage[inv.allocation_use];
      amdf_xdna_kernel_command_t cont_cmd = *out_command;
      cont_cmd.memory = backing->memory;
      cont_cmd.access_ordinal = backing->access_ordinal;
      cont_cmd.controller_mask =
          (allocation.flags & IREE_XDNA_ELF_ALLOCATION_FLAG_COLUMN_PROGRAMS)
              ? iree_xdna_elf_column_controller_mask(
                    tables->header.column_count)
              : 0;
      cont_cmd.byte_offset = backing->memory_byte_offset + inv.byte_offset;
      cont_cmd.byte_length = inv.byte_length;
      ContKey key{out_command->memory, out_command->byte_offset,
                  out_command->byte_length};
      g_cont_cmd_map[key] = cont_cmd;
    }
  }
  return st;
}

iree_status_t __real_iree_hal_amd_xdna_function_prepare(
    void* function, void* bindings, void** out_invocation,
    amdf_xdna_kernel_command_t* out_command);

iree_status_t __wrap_iree_hal_amd_xdna_function_prepare(
    void* function, void* bindings, void** out_invocation,
    amdf_xdna_kernel_command_t* out_command) {
  iree_status_t st = __real_iree_hal_amd_xdna_function_prepare(
      function, bindings, out_invocation, out_command);
  if (!iree_status_is_ok(st)) {
    ResetContinuationState();
    return st;
  }
  const char* env_cont = std::getenv("NC16_XDNA_CONTINUATION");
  const bool allow_cont = (!env_cont || env_cont[0] != '0');
  const uint64_t now_ns = NowMonotonicNs();
  if (g_last_cont_fn != nullptr &&
      (now_ns < g_last_cont_ns || (now_ns - g_last_cont_ns) >= kContMaxIdleNs)) {
    ResetContinuationState();
  }
  ContKey key{out_command->memory, out_command->byte_offset,
              out_command->byte_length};
  auto it = g_cont_cmd_map.find(key);
  if (allow_cont && it != g_cont_cmd_map.end()) {
    if (function == g_last_cont_fn) {
      *out_command = it->second;
    } else {
      g_last_cont_fn = function;
    }
    g_last_cont_ns = now_ns;
  } else {
    ResetContinuationState();
  }
  return st;
}

const char* nc16_xdna_last_error(void) { return g_xdna_last_error.c_str(); }

void* nc16_xdna_open(const char* device_uri) {
  g_xdna_last_error.clear();
  const char* uri = (device_uri && device_uri[0]) ? device_uri
                                                  : "xdna://0?columns=8";
  // Hard guard: never allow GPU device URIs through the NPU HAL!
  if (std::strncmp(uri, "xdna://", 7) != 0 && std::strcmp(uri, "xdna") != 0) {
    SetError(std::string("nc16_xdna_open refuses non-XDNA URI: ") + uri);
    return nullptr;
  }

  EnsureDriversRegistered();

  auto ctx = std::make_unique<XdnaContext>();
  loom_run_hal_runtime_options_t opts;
  loom_run_hal_runtime_options_initialize(iree_make_cstring_view(uri), &opts);

  iree_status_t st = loom_run_hal_runtime_initialize(
      &opts, iree_allocator_system(), &ctx->rt);
  if (!iree_status_is_ok(st)) {
    SetStatusError("loom_run_hal_runtime_initialize(xdna)", st);
    return nullptr;
  }
  ctx->rt_init = true;

  const iree_hal_device_spec_t* spec = iree_hal_device_spec(ctx->rt.device);
  const iree_hal_device_executable_spec_t* exec_spec =
      iree_hal_device_spec_executables(spec);
  if (!exec_spec || exec_spec->target_count == 0) {
    SetError("XDNA HAL device exposes 0 executable targets");
    loom_run_hal_runtime_deinitialize(&ctx->rt);
    return nullptr;
  }
  ctx->exec_target = &exec_spec->targets[0];

  st = iree_hal_semaphore_create(ctx->rt.device,
                                 IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY,
                                 /*initial_value=*/0,
                                 IREE_HAL_SEMAPHORE_FLAG_DEFAULT,
                                 &ctx->timeline_sem);
  if (!iree_status_is_ok(st)) {
    SetStatusError("iree_hal_semaphore_create(xdna)", st);
    loom_run_hal_runtime_deinitialize(&ctx->rt);
    return nullptr;
  }

  // Optional HOST_POINTER zero-copy import pool for UnifiedThpPool handoffs.
  {
    iree_hal_pool_family_access_t fam = {
        .family = iree_hal_queue_family(ctx->rt.dispatch_queue),
        .usage = IREE_HAL_BUFFER_USAGE_DISPATCH | IREE_HAL_BUFFER_USAGE_TRANSFER,
    };
    const iree_hal_pool_scope_t import_scope = {
        .family_count = 1,
        .families = &fam,
        .host =
            {
                .access = IREE_HAL_MEMORY_ACCESS_READ |
                          IREE_HAL_MEMORY_ACCESS_WRITE,
                .modes = IREE_HAL_MAPPING_MODE_SCOPED |
                         IREE_HAL_MAPPING_MODE_PERSISTENT,
            },
    };
    const iree_hal_pool_import_class_t host_import = {
        .storage_class = iree_hal_make_external_storage_class(
            IREE_HAL_EXTERNAL_STORAGE_TYPE_HOST_POINTER),
    };
    iree_hal_slab_pool_options_t import_opts;
    iree_hal_slab_pool_options_initialize(&import_opts);
    import_opts.owned.mode = IREE_HAL_SLAB_POOL_IMPORT_ONLY;
    import_opts.imports.class_count = 1;
    import_opts.imports.classes = &host_import;
    import_opts.trace_name = IREE_SV("nc16.xdna.host_import");
    iree_status_t imp_st = iree_hal_slab_pool_create(
        ctx->rt.device_group, import_scope, &import_opts,
        iree_allocator_system(), &ctx->host_import_pool);
    if (!iree_status_is_ok(imp_st)) {
      iree_status_ignore(imp_st);
      ctx->host_import_pool = nullptr;
    }
  }

  return ctx.release();
}

void nc16_xdna_close(void* handle) {
  if (!handle) return;
  ResetContinuationState();
  auto* c = static_cast<XdnaContext*>(handle);
  if (c->timeline_sem && c->next_signal > c->completed_signal) {
    iree_status_t st = loom_run_hal_semaphore_wait(
        c->timeline_sem, c->next_signal, iree_infinite_timeout(),
        IREE_ASYNC_WAIT_FLAG_NONE);
    iree_status_ignore(st);
  }
  for (auto* ex : c->executables) {
    if (ex->executable) iree_hal_executable_release(ex->executable);
    delete ex;
  }
  c->executables.clear();
  for (auto* hb : c->buffers) {
    if (hb->mapped) {
      iree_status_ignore(iree_hal_buffer_unmap_range(&hb->mapping));
    }
    if (hb->buffer) iree_hal_buffer_release(hb->buffer);
    delete hb;
  }
  c->buffers.clear();
  if (c->timeline_sem) {
    iree_hal_semaphore_release(c->timeline_sem);
    c->timeline_sem = nullptr;
  }
  if (c->host_import_pool) {
    iree_hal_pool_release(c->host_import_pool);
    c->host_import_pool = nullptr;
  }
  if (c->rt_init) {
    loom_run_hal_runtime_deinitialize(&c->rt);
    c->rt_init = false;
  }
  delete c;
}

void* nc16_xdna_alloc_buffer(void* ctx, uint64_t byte_length,
                             uint64_t min_alignment, void** out_host_ptr) {
  if (!ctx || byte_length == 0) {
    SetError("nc16_xdna_alloc_buffer: invalid args");
    return nullptr;
  }
  auto* c = static_cast<XdnaContext*>(ctx);
  auto hb = std::make_unique<XdnaBuffer>();
  hb->byte_length = byte_length;

  const iree_device_size_t align =
      min_alignment > 0 ? static_cast<iree_device_size_t>(min_alignment) : 4096u;
  iree_status_t st = iree_hal_pool_allocate_buffer(
      c->rt.staging_pool,
      iree_hal_make_pool_reservation_request(
          static_cast<iree_device_size_t>(byte_length), align),
      iree_infinite_timeout(), &hb->buffer);
  if (!iree_status_is_ok(st)) {
    SetStatusError("iree_hal_pool_allocate_buffer(xdna)", st);
    return nullptr;
  }

  st = iree_hal_buffer_map_range(
      hb->buffer, IREE_HAL_MAPPING_MODE_PERSISTENT,
      IREE_HAL_MEMORY_ACCESS_READ | IREE_HAL_MEMORY_ACCESS_WRITE,
      IREE_HAL_BUFFER_MAP_FLAG_NONE, /*byte_offset=*/0,
      static_cast<iree_device_size_t>(byte_length), &hb->mapping);
  if (!iree_status_is_ok(st)) {
    SetStatusError("iree_hal_buffer_map_range(xdna, PERSISTENT)", st);
    iree_hal_buffer_release(hb->buffer);
    return nullptr;
  }
  hb->mapped = true;
  hb->host_ptr = hb->mapping.contents.data;
  hb->is_coherent = iree_all_bits_set(iree_hal_buffer_memory_type(hb->buffer),
                                      IREE_HAL_MEMORY_TYPE_HOST_COHERENT);

  if (out_host_ptr) *out_host_ptr = hb->host_ptr;
  c->total_allocated_bytes += byte_length;
  XdnaBuffer* raw = hb.release();
  c->buffers.insert(raw);
  return raw;
}

void* nc16_xdna_alloc_unified_buffer(void* ctx, uint64_t byte_length,
                                     uint64_t min_alignment,
                                     void** out_host_ptr,
                                     int* out_is_zero_copy_imported) {
  if (out_is_zero_copy_imported) *out_is_zero_copy_imported = 0;
  if (!ctx || byte_length == 0) {
    SetError("nc16_xdna_alloc_unified_buffer: invalid args");
    return nullptr;
  }
  auto* c = static_cast<XdnaContext*>(ctx);

  iree_hal_pool_t* import_pool =
      c->host_import_pool ? c->host_import_pool : c->rt.staging_pool;
  const iree_hal_external_storage_class_t storage_class =
      iree_hal_make_external_storage_class(
          IREE_HAL_EXTERNAL_STORAGE_TYPE_HOST_POINTER);
  iree_hal_pool_import_requirements_t reqs = {};
  const bool can_import = iree_hal_pool_query_import_requirements(
      import_pool, storage_class, &reqs);

  if (can_import) {
    uint64_t align = min_alignment > 4096u ? min_alignment : 4096u;
    if (byte_length >= (2ULL << 20) && align < (2ULL << 20)) {
      align = (2ULL << 20);
    }
    if (reqs.base_alignment > align) align = reqs.base_alignment;
    uint64_t gran = reqs.byte_length_granularity > 4096u
                        ? reqs.byte_length_granularity
                        : 4096u;
    uint64_t alloc_len = (byte_length + gran - 1u) & ~(gran - 1u);
    if (reqs.min_byte_length > alloc_len) {
      alloc_len = (reqs.min_byte_length + gran - 1u) & ~(gran - 1u);
    }
    void* ptr = nullptr;
    if (posix_memalign(&ptr, static_cast<size_t>(align),
                       static_cast<size_t>(alloc_len)) == 0 &&
        ptr != nullptr) {
#if defined(MADV_HUGEPAGE)
      if (alloc_len >= (2ULL << 20)) {
        (void)madvise(ptr, static_cast<size_t>(alloc_len), MADV_HUGEPAGE);
      }
#endif
      iree_hal_external_storage_t storage = {};
      storage.storage_class = storage_class;
      storage.payload.host_pointer = ptr;
      storage.byte_length = static_cast<iree_device_size_t>(alloc_len);
      storage.host_properties = IREE_HAL_HOST_MEMORY_PROPERTY_READ_CACHED |
                                IREE_HAL_HOST_MEMORY_PROPERTY_WRITE_BACK;
      storage.maintenance_range = iree_hal_make_buffer_range(
          0, static_cast<iree_device_size_t>(alloc_len));
      storage.release = [](void*, iree_hal_external_storage_class_t,
                           iree_hal_external_storage_payload_t payload) {
        free(payload.host_pointer);
      };
      storage.release_user_data = nullptr;

      auto hb = std::make_unique<XdnaBuffer>();
      hb->byte_length = byte_length;
      hb->host_ptr = ptr;
      hb->is_host_imported = true;
      hb->is_coherent = false;

      iree_status_t st = iree_hal_pool_import_buffer(
          import_pool, &storage,
          iree_hal_make_buffer_range(
              0, static_cast<iree_device_size_t>(byte_length)),
          &hb->buffer);
      iree_hal_external_storage_release(&storage);
      if (iree_status_is_ok(st)) {
        if (out_host_ptr) *out_host_ptr = ptr;
        if (out_is_zero_copy_imported) *out_is_zero_copy_imported = 1;
        c->total_imported_bytes += alloc_len;
        XdnaBuffer* raw = hb.release();
        c->buffers.insert(raw);
        return raw;
      }
      iree_status_ignore(st);
    }
  }

  return nc16_xdna_alloc_buffer(ctx, byte_length, min_alignment, out_host_ptr);
}

void nc16_xdna_free_buffer(void* ctx, void* buf_handle) {
  if (!ctx || !buf_handle) return;
  auto* c = static_cast<XdnaContext*>(ctx);
  auto* hb = static_cast<XdnaBuffer*>(buf_handle);
  auto it = c->buffers.find(hb);
  if (it != c->buffers.end()) {
    c->buffers.erase(it);
    if (hb->is_host_imported) {
      if (c->total_imported_bytes >= hb->byte_length) {
        c->total_imported_bytes -= hb->byte_length;
      }
    } else if (c->total_allocated_bytes >= hb->byte_length) {
      c->total_allocated_bytes -= hb->byte_length;
    }
  }
  if (hb->mapped) {
    iree_status_ignore(iree_hal_buffer_unmap_range(&hb->mapping));
    hb->mapped = false;
  }
  if (hb->buffer) {
    iree_hal_buffer_release(hb->buffer);
    hb->buffer = nullptr;
  }
  delete hb;
}

uint64_t nc16_xdna_buffer_size(void* buf_handle) {
  if (!buf_handle) return 0;
  return static_cast<XdnaBuffer*>(buf_handle)->byte_length;
}

void* nc16_xdna_buffer_host_ptr(void* buf_handle) {
  if (!buf_handle) return nullptr;
  return static_cast<XdnaBuffer*>(buf_handle)->host_ptr;
}

int nc16_xdna_flush_buffer(void* buf_handle, uint64_t offset, uint64_t length) {
  if (!buf_handle) return -1;
  auto* hb = static_cast<XdnaBuffer*>(buf_handle);
  if (offset > hb->byte_length) return -1;
  const uint64_t len = (length == 0 || offset + length > hb->byte_length)
                           ? (hb->byte_length - offset)
                           : length;
  if (len == 0) return 0;
  if (hb->mapped) {
    iree_status_t st = iree_hal_buffer_mapping_flush_range(
        &hb->mapping, static_cast<iree_device_size_t>(offset),
        static_cast<iree_device_size_t>(len));
    if (!iree_status_is_ok(st)) {
      iree_status_ignore(st);
    }
  }
  if (!hb->is_coherent && hb->host_ptr) {
    nc16::FlushCpuCacheForNpu(static_cast<const uint8_t*>(hb->host_ptr) + offset,
                              static_cast<size_t>(len));
  }
  return 0;
}

int nc16_xdna_invalidate_buffer(void* buf_handle, uint64_t offset,
                                uint64_t length) {
  if (!buf_handle) return -1;
  auto* hb = static_cast<XdnaBuffer*>(buf_handle);
  if (offset > hb->byte_length) return -1;
  const uint64_t len = (length == 0 || offset + length > hb->byte_length)
                           ? (hb->byte_length - offset)
                           : length;
  if (len == 0) return 0;
  if (hb->mapped) {
    iree_status_t st = iree_hal_buffer_mapping_invalidate_range(
        &hb->mapping, static_cast<iree_device_size_t>(offset),
        static_cast<iree_device_size_t>(len));
    if (!iree_status_is_ok(st)) {
      iree_status_ignore(st);
    }
  }
  if (!hb->is_coherent && hb->host_ptr) {
    nc16::InvalidateCpuCacheFromNpu(
        static_cast<const uint8_t*>(hb->host_ptr) + offset,
        static_cast<size_t>(len));
  }
  return 0;
}

void* nc16_xdna_load_elf(void* ctx, const char* elf_path) {
  if (!ctx || !elf_path) {
    SetError("nc16_xdna_load_elf: invalid args");
    return nullptr;
  }
  auto* c = static_cast<XdnaContext*>(ctx);

  std::ifstream ifs(elf_path, std::ios::binary | std::ios::ate);
  if (!ifs) {
    SetError(std::string("failed to open xdna elf: ") + elf_path);
    return nullptr;
  }
  const std::streamsize sz = ifs.tellg();
  if (sz <= 0) {
    SetError(std::string("empty xdna elf: ") + elf_path);
    return nullptr;
  }
  ifs.seekg(0, std::ios::beg);
  std::vector<uint8_t> bytes(static_cast<size_t>(sz));
  if (!ifs.read(reinterpret_cast<char*>(bytes.data()), sz)) {
    SetError(std::string("failed reading xdna elf: ") + elf_path);
    return nullptr;
  }

  iree_hal_executable_load_params_t params;
  iree_hal_executable_load_params_initialize(&params);
  params.executable_data =
      iree_make_const_byte_span(bytes.data(), bytes.size());

  auto ex = std::make_unique<XdnaExecutable>();
  iree_status_t st = iree_hal_executable_load(
      iree_hal_queue_family(c->rt.dispatch_queue), c->exec_target, &params,
      &ex->executable);
  if (!iree_status_is_ok(st)) {
    SetStatusError("iree_hal_executable_load(xdna)", st);
    return nullptr;
  }

  XdnaExecutable* raw = ex.release();
  c->executables.insert(raw);
  return raw;
}

void nc16_xdna_unload_elf(void* ctx, void* exec_handle) {
  if (!ctx || !exec_handle) return;
  ResetContinuationState();
  auto* c = static_cast<XdnaContext*>(ctx);
  auto* ex = static_cast<XdnaExecutable*>(exec_handle);
  c->executables.erase(ex);
  if (ex->executable) {
    iree_hal_executable_release(ex->executable);
    ex->executable = nullptr;
  }
  delete ex;
}

void* nc16_xdna_lookup_kernel(void* ctx, void* exec_handle,
                              const char* export_name) {
  if (!ctx || !exec_handle || !export_name) {
    SetError("nc16_xdna_lookup_kernel: invalid args");
    return nullptr;
  }
  auto* ex = static_cast<XdnaExecutable*>(exec_handle);
  iree_hal_executable_function_t fn = iree_hal_executable_function_invalid();
  iree_status_t st = iree_hal_executable_lookup_function_by_name(
      ex->executable, iree_make_cstring_view(export_name), &fn);
  if (!iree_status_is_ok(st)) {
    SetStatusError(export_name, st);
    return nullptr;
  }

  iree_hal_executable_function_info_t info = {};
  st = iree_hal_executable_function_info(ex->executable, fn, &info);
  if (!iree_status_is_ok(st)) {
    SetStatusError("iree_hal_executable_function_info(xdna)", st);
    return nullptr;
  }

  auto k = std::make_unique<XdnaKernel>();
  k->executable = ex->executable;
  k->function = fn;
  k->constant_byte_length = info.constant_byte_length;
  k->binding_count = info.binding_count;

  XdnaKernel* raw = k.get();
  ex->kernels.push_back(std::move(k));
  return raw;
}

int nc16_xdna_kernel_info(void* kernel_handle, uint32_t* out_const_bytes,
                          uint32_t* out_num_bindings) {
  if (!kernel_handle) return -1;
  auto* k = static_cast<XdnaKernel*>(kernel_handle);
  if (out_const_bytes) *out_const_bytes = k->constant_byte_length;
  if (out_num_bindings) *out_num_bindings = k->binding_count;
  return 0;
}

int nc16_xdna_dispatch_sync(void* ctx, void* kernel_handle,
                            void* const* buf_handles,
                            const uint64_t* buf_offsets,
                            const uint64_t* buf_lengths,
                            const uint32_t* buf_access_flags,
                            uint32_t n_bufs, int auto_cache_sync,
                            uint64_t* out_exec_ns) {
  if (!ctx || !kernel_handle) {
    SetError("nc16_xdna_dispatch_sync: invalid args");
    return -1;
  }
  auto* c = static_cast<XdnaContext*>(ctx);
  auto* k = static_cast<XdnaKernel*>(kernel_handle);

  if (n_bufs != k->binding_count || n_bufs > 64) {
    SetError("nc16_xdna_dispatch_sync: binding count mismatch (got " +
             std::to_string(n_bufs) + ", expected " +
             std::to_string(k->binding_count) + ")");
    return -1;
  }

  iree_hal_buffer_ref_t refs[64];
  for (uint32_t i = 0; i < n_bufs; ++i) {
    auto* hb = static_cast<XdnaBuffer*>(buf_handles[i]);
    if (!hb || !hb->buffer) {
      SetError("nc16_xdna_dispatch_sync: null buffer handle at binding " +
               std::to_string(i));
      return -1;
    }
    const uint64_t off = buf_offsets ? buf_offsets[i] : 0;
    const uint64_t len =
        (buf_lengths && buf_lengths[i] > 0) ? buf_lengths[i]
                                            : (hb->byte_length - off);
    if (auto_cache_sync) {
      const uint32_t acc = buf_access_flags ? buf_access_flags[i] : 3u;
      if (acc & 1u) {
        nc16_xdna_flush_buffer(hb, off, len);
      }
    }
    refs[i] = iree_hal_make_buffer_ref(hb->buffer,
                                       static_cast<iree_device_size_t>(off),
                                       static_cast<iree_device_size_t>(len));
  }

  const iree_hal_dispatch_config_t cfg =
      iree_hal_make_static_dispatch_config(1, 1, 1);
  const iree_hal_buffer_ref_list_t blist = {n_bufs, refs};

  uint64_t wait_val = c->next_signal;
  uint64_t sig_val = ++c->next_signal;
  iree_hal_semaphore_list_t wait_list = iree_hal_semaphore_list_empty();
  if (wait_val > c->completed_signal) {
    wait_list.count = 1;
    wait_list.semaphores = &c->timeline_sem;
    wait_list.payload_values = &wait_val;
  }
  const iree_hal_semaphore_list_t sig_list = {
      .count = 1,
      .semaphores = &c->timeline_sem,
      .payload_values = &sig_val,
  };

  const uint64_t t0 = NowMonotonicNs();
  iree_status_t st = iree_hal_queue_dispatch(
      c->rt.dispatch_queue, wait_list, sig_list, k->executable, k->function,
      cfg, iree_const_byte_span_empty(), blist, /*barriers=*/nullptr,
      IREE_HAL_DISPATCH_FLAG_BORROW_RESOURCE_LIFETIMES);
  if (iree_status_is_ok(st)) {
    st = loom_run_hal_semaphore_wait(c->timeline_sem, sig_val,
                                     iree_infinite_timeout(),
                                     IREE_ASYNC_WAIT_FLAG_NONE);
  }
  const uint64_t dt_ns = NowMonotonicNs() - t0;

  if (!iree_status_is_ok(st)) {
    SetStatusError("nc16_xdna_dispatch_sync", st);
    return -1;
  }
  c->completed_signal = sig_val;
  c->total_dispatches += 1;
  c->total_exec_ns += dt_ns;
  if (out_exec_ns) *out_exec_ns = dt_ns;

  if (auto_cache_sync) {
    for (uint32_t i = 0; i < n_bufs; ++i) {
      const uint32_t acc = buf_access_flags ? buf_access_flags[i] : 3u;
      if (acc & 2u) {
        auto* hb = static_cast<XdnaBuffer*>(buf_handles[i]);
        const uint64_t off = buf_offsets ? buf_offsets[i] : 0;
        const uint64_t len =
            (buf_lengths && buf_lengths[i] > 0) ? buf_lengths[i]
                                                : (hb->byte_length - off);
        nc16_xdna_invalidate_buffer(hb, off, len);
      }
    }
  }
  return 0;
}

int nc16_xdna_dispatch_async(void* ctx, void* kernel_handle,
                             void* const* buf_handles,
                             const uint64_t* buf_offsets,
                             const uint64_t* buf_lengths,
                             const uint32_t* buf_access_flags,
                             uint32_t n_bufs, int auto_flush_inputs,
                             uint64_t* out_signal_value) {
  if (!ctx || !kernel_handle) {
    SetError("nc16_xdna_dispatch_async: invalid args");
    return -1;
  }
  auto* c = static_cast<XdnaContext*>(ctx);
  auto* k = static_cast<XdnaKernel*>(kernel_handle);

  if (n_bufs != k->binding_count || n_bufs > 64) {
    SetError("nc16_xdna_dispatch_async: binding count mismatch");
    return -1;
  }

  iree_hal_buffer_ref_t refs[64];
  for (uint32_t i = 0; i < n_bufs; ++i) {
    auto* hb = static_cast<XdnaBuffer*>(buf_handles[i]);
    if (!hb || !hb->buffer) {
      SetError("nc16_xdna_dispatch_async: null buffer handle");
      return -1;
    }
    const uint64_t off = buf_offsets ? buf_offsets[i] : 0;
    const uint64_t len =
        (buf_lengths && buf_lengths[i] > 0) ? buf_lengths[i]
                                            : (hb->byte_length - off);
    if (auto_flush_inputs) {
      const uint32_t acc = buf_access_flags ? buf_access_flags[i] : 3u;
      if (acc & 1u) {
        nc16_xdna_flush_buffer(hb, off, len);
      }
    }
    refs[i] = iree_hal_make_buffer_ref(hb->buffer,
                                       static_cast<iree_device_size_t>(off),
                                       static_cast<iree_device_size_t>(len));
  }

  const iree_hal_dispatch_config_t cfg =
      iree_hal_make_static_dispatch_config(1, 1, 1);
  const iree_hal_buffer_ref_list_t blist = {n_bufs, refs};

  uint64_t wait_val = c->next_signal;
  uint64_t sig_val = ++c->next_signal;
  iree_hal_semaphore_list_t wait_list = iree_hal_semaphore_list_empty();
  if (wait_val > c->completed_signal) {
    wait_list.count = 1;
    wait_list.semaphores = &c->timeline_sem;
    wait_list.payload_values = &wait_val;
  }
  const iree_hal_semaphore_list_t sig_list = {
      .count = 1,
      .semaphores = &c->timeline_sem,
      .payload_values = &sig_val,
  };

  iree_status_t st = iree_hal_queue_dispatch(
      c->rt.dispatch_queue, wait_list, sig_list, k->executable, k->function,
      cfg, iree_const_byte_span_empty(), blist, /*barriers=*/nullptr,
      IREE_HAL_DISPATCH_FLAG_BORROW_RESOURCE_LIFETIMES);
  if (!iree_status_is_ok(st)) {
    --c->next_signal;
    SetStatusError("nc16_xdna_dispatch_async", st);
    return -1;
  }
  c->total_dispatches += 1;
  if (out_signal_value) *out_signal_value = sig_val;
  return 0;
}

int nc16_xdna_wait_signal(void* ctx, uint64_t target_signal_value) {
  if (!ctx) return -1;
  auto* c = static_cast<XdnaContext*>(ctx);
  uint64_t target =
      (target_signal_value == 0) ? c->next_signal : target_signal_value;
  if (target <= c->completed_signal) return 0;
  iree_status_t st = loom_run_hal_semaphore_wait(
      c->timeline_sem, target, iree_infinite_timeout(),
      IREE_ASYNC_WAIT_FLAG_NONE);
  if (!iree_status_is_ok(st)) {
    SetStatusError("nc16_xdna_wait_signal", st);
    return -1;
  }
  c->completed_signal = target;
  return 0;
}

void nc16_xdna_stats(void* ctx, uint64_t* out_dispatches,
                     uint64_t* out_total_exec_ns,
                     uint64_t* out_allocated_bytes,
                     uint64_t* out_imported_bytes) {
  if (!ctx) return;
  auto* c = static_cast<XdnaContext*>(ctx);
  if (out_dispatches) *out_dispatches = c->total_dispatches;
  if (out_total_exec_ns) *out_total_exec_ns = c->total_exec_ns;
  if (out_allocated_bytes) *out_allocated_bytes = c->total_allocated_bytes;
  if (out_imported_bytes) *out_imported_bytes = c->total_imported_bytes;
}

int nc16_xdna_get_clock_info(const char* accel_path,
                             nc16_xdna_clock_info_c_t* out_info) {
  if (!out_info) return -1;
  std::memset(out_info, 0, sizeof(*out_info));
  const char* path =
      (accel_path && accel_path[0]) ? accel_path : "/dev/accel/accel0";
  int fd = open(path, O_RDWR | O_CLOEXEC);
  if (fd < 0) {
    SetError(std::string("nc16_xdna_get_clock_info open failed: ") +
             std::strerror(errno));
    return -1;
  }
  struct XdnaGetInfo {
    uint32_t param;
    uint32_t buffer_size;
    uint64_t buffer;
  };
  constexpr unsigned long kIoctlGetInfo = _IOWR('d', 0x40 + 7, XdnaGetInfo);

  // 1. Power mode (DRM_AMDXDNA_GET_POWER_MODE = 9)
  uint8_t pm_buf[8] = {};
  XdnaGetInfo gi = {9u, sizeof(pm_buf), reinterpret_cast<uint64_t>(pm_buf)};
  if (ioctl(fd, kIoctlGetInfo, &gi) == 0) {
    out_info->power_mode = pm_buf[0];
  }

  // 2. Clock metadata (DRM_AMDXDNA_QUERY_CLOCK_METADATA = 3)
  struct XdnaClock {
    char name[16];
    uint32_t freq_mhz;
    uint32_t pad;
  };
  struct XdnaClockMeta {
    XdnaClock mp_npu;
    XdnaClock h_clk;
  } cm = {};
  gi = {3u, sizeof(cm), reinterpret_cast<uint64_t>(&cm)};
  if (ioctl(fd, kIoctlGetInfo, &gi) == 0) {
    out_info->mp_npu_mhz = cm.mp_npu.freq_mhz;
    out_info->h_clock_mhz = cm.h_clk.freq_mhz;
  }

  // 3. Resource info (DRM_AMDXDNA_QUERY_RESOURCE_INFO = 12)
  struct XdnaResInfo {
    uint64_t clk_max;
    uint64_t tops_max;
    uint64_t task_max;
    uint64_t tops_curr;
    uint64_t task_curr;
  } ri = {};
  gi = {12u, sizeof(ri), reinterpret_cast<uint64_t>(&ri)};
  if (ioctl(fd, kIoctlGetInfo, &gi) == 0) {
    out_info->clk_max_mhz = ri.clk_max;
    out_info->tops_max = ri.tops_max;
    out_info->tops_curr = ri.tops_curr;
    out_info->task_curr = ri.task_curr;
  }

  close(fd);
  return 0;
}

int nc16_xdna_set_power_mode(const char* accel_path, uint32_t power_mode) {
  if (power_mode > 4u) {
    SetError("nc16_xdna_set_power_mode: power_mode must be in [0..4]");
    return -1;
  }
  const char* path =
      (accel_path && accel_path[0]) ? accel_path : "/dev/accel/accel0";
  int fd = open(path, O_RDWR | O_CLOEXEC);
  if (fd < 0) {
    SetError(std::string("nc16_xdna_set_power_mode open failed: ") +
             std::strerror(errno));
    return -1;
  }
  struct XdnaSetState {
    uint32_t param;
    uint32_t buffer_size;
    uint64_t buffer;
  };
  constexpr unsigned long kIoctlSetState = _IOWR('d', 0x40 + 8, XdnaSetState);
  uint8_t pm_buf[8] = {};
  pm_buf[0] = static_cast<uint8_t>(power_mode);
  XdnaSetState ss = {0u, sizeof(pm_buf), reinterpret_cast<uint64_t>(pm_buf)};
  int rc = ioctl(fd, kIoctlSetState, &ss);
  int saved_err = errno;
  close(fd);
  if (rc != 0) {
    SetError(std::string("nc16_xdna_set_power_mode ioctl failed: ") +
             std::strerror(saved_err));
    return -1;
  }
  return 0;
}

// ---------------------------------------------------------------------------
// Zero-copy dmabuf / UnifiedThpPool bridge C ABI
// ---------------------------------------------------------------------------

void nc16_bridge_probe_caps(uint64_t desired_npu_pool_bytes,
                            nc16_bridge_caps_c_t* out_caps) {
  if (!out_caps) return;
  std::memset(out_caps, 0, sizeof(*out_caps));
  const nc16::ApuZeroCopyCapabilities caps =
      nc16::ProbeZeroCopyCapabilities(desired_npu_pool_bytes);
  out_caps->kfd_accessible = caps.kfd_accessible ? 1 : 0;
  out_caps->xdna_accessible = caps.xdna_accessible ? 1 : 0;
  out_caps->drm_render_accessible = caps.drm_render_accessible ? 1 : 0;
  out_caps->has_booted_dmabuf_prefault_bug =
      caps.has_booted_dmabuf_prefault_bug ? 1 : 0;
  out_caps->recommended_mode = static_cast<int32_t>(caps.recommended_mode);
  out_caps->memlock_soft_bytes = caps.memlock_soft_bytes;
  out_caps->memlock_hard_bytes = caps.memlock_hard_bytes;
  std::snprintf(out_caps->kernel_release, sizeof(out_caps->kernel_release),
                "%s", caps.kernel_release.c_str());
}

void nc16_bridge_flush_cpu_for_npu(const void* addr, uint64_t len) {
  nc16::FlushCpuCacheForNpu(addr, static_cast<size_t>(len));
}

void nc16_bridge_invalidate_cpu_from_npu(const void* addr, uint64_t len) {
  nc16::InvalidateCpuCacheFromNpu(addr, static_cast<size_t>(len));
}

void* nc16_bridge_thp_alloc(uint64_t size_bytes, int touch_pages) {
  auto pool = std::make_unique<nc16::UnifiedThpPool>();
  nc16::BridgeStatus st =
      pool->Allocate(static_cast<size_t>(size_bytes), touch_pages != 0);
  if (!st.Ok()) {
    SetError(st.message);
    return nullptr;
  }
  return pool.release();
}

void nc16_bridge_thp_free(void* thp_handle) {
  delete static_cast<nc16::UnifiedThpPool*>(thp_handle);
}

void* nc16_bridge_thp_data(void* thp_handle) {
  if (!thp_handle) return nullptr;
  return static_cast<nc16::UnifiedThpPool*>(thp_handle)->Data();
}

uint64_t nc16_bridge_thp_size(void* thp_handle) {
  if (!thp_handle) return 0;
  return static_cast<uint64_t>(
      static_cast<nc16::UnifiedThpPool*>(thp_handle)->Size());
}

}  // extern "C"
