// Copyright 2026 NemoChonk-16G Contributors
// Zero-Copy Linux 7.3 amdxdna / amdkfd dmabuf & unified-THP bridge.

#include "dmabuf_bridge.h"

#include <drm/amdxdna_accel.h>
#include <drm/drm.h>
#include <errno.h>
#include <fcntl.h>
#include <linux/kfd_ioctl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/utsname.h>
#include <unistd.h>

#include <atomic>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <utility>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace nc16 {

namespace {

int PosixOpen(const char* path, int flags, void* /*ctx*/) {
  return ::open(path, flags);
}

int PosixClose(int fd, void* /*ctx*/) {
  return ::close(fd);
}

int PosixIoctl(int fd, unsigned long request, void* arg, void* /*ctx*/) {
  int rc = 0;
  do {
    rc = ::ioctl(fd, request, arg);
  } while (rc < 0 && errno == EINTR);
  return rc;
}

std::string ErrnoStr(int err) {
  char buf[128] = {};
#if defined(_GNU_SOURCE) && !defined(__APPLE__)
  const char* msg = ::strerror_r(err, buf, sizeof(buf));
  return msg ? std::string(msg) : std::string("unknown error");
#else
  if (::strerror_r(err, buf, sizeof(buf)) == 0) {
    return std::string(buf);
  }
  return "unknown error";
#endif
}

bool HasBootedDmabufBugRelease(const std::string& release) {
  // Primary-source finding in results/npu_dsa_frontier.md:
  // Linux 7.3 booted 00f877d561 lacks prefault on dmabuf mmap (df4d5352063a),
  // causing -EFAULT / IO_PAGE_FAULT on KFD -> XDNA dmabuf import (fixed in 8d05d26e85).
  return release.find("00f877d561") != std::string::npos;
}

std::string CurrentKernelRelease() {
  struct utsname u{};
  if (::uname(&u) == 0) {
    return std::string(u.release);
  }
  return {};
}

uint64_t CurrentMemlockSoftLimit() {
  struct rlimit rl{};
  if (::getrlimit(RLIMIT_MEMLOCK, &rl) != 0) {
    return 0;
  }
  if (rl.rlim_cur == RLIM_INFINITY) {
    return UINT64_MAX;
  }
  return static_cast<uint64_t>(rl.rlim_cur);
}

// Kernel UAPI wire layout checks matching Linux 7.3 headers.
static_assert(sizeof(struct amdxdna_drm_va_entry) == 16, "amdxdna_drm_va_entry size");
static_assert(sizeof(struct amdxdna_drm_va_tbl) == 8, "amdxdna_drm_va_tbl header size");
static_assert(AMDXDNA_BO_SHARE == AMDXDNA_BO_SHMEM, "AMDXDNA_BO_SHARE alias");

struct alignas(alignof(struct amdxdna_drm_va_tbl)) SingleEntryVaTblBuf {
  uint8_t raw[sizeof(struct amdxdna_drm_va_tbl) + sizeof(struct amdxdna_drm_va_entry)];
};
static_assert(sizeof(SingleEntryVaTblBuf) == 24,
              "SingleEntryVaTblBuf must be exact 8 + 16 = 24 bytes for kernel copy_from_user");

}  // namespace

BridgeSyscalls BridgeSyscalls::PosixDefault() {
  BridgeSyscalls ops{};
  ops.open_fn = &PosixOpen;
  ops.close_fn = &PosixClose;
  ops.ioctl_fn = &PosixIoctl;
  ops.ctx = nullptr;
  return ops;
}

ApuZeroCopyCapabilities ProbeZeroCopyCapabilities(uint64_t desired_npu_pool_bytes) {
  ApuZeroCopyCapabilities caps{};
  caps.kfd_accessible = (::access("/dev/kfd", R_OK | W_OK) == 0);
  caps.xdna_accessible = (::access("/dev/accel/accel0", R_OK | W_OK) == 0);
  caps.drm_render_accessible = (::access("/dev/dri/renderD128", R_OK | W_OK) == 0);

  struct rlimit rl{};
  if (::getrlimit(RLIMIT_MEMLOCK, &rl) == 0) {
    caps.memlock_soft_bytes =
        (rl.rlim_cur == RLIM_INFINITY) ? UINT64_MAX : static_cast<uint64_t>(rl.rlim_cur);
    caps.memlock_hard_bytes =
        (rl.rlim_max == RLIM_INFINITY) ? UINT64_MAX : static_cast<uint64_t>(rl.rlim_max);
  }

  caps.kernel_release = CurrentKernelRelease();
  caps.has_booted_dmabuf_prefault_bug = HasBootedDmabufBugRelease(caps.kernel_release);

  const uint64_t req = desired_npu_pool_bytes > 0 ? desired_npu_pool_bytes
                                                  : kDefaultStreamingRingBytes;
  if (!caps.kfd_accessible && !caps.xdna_accessible) {
    caps.recommended_mode = ZeroCopyMode::kCpuFallback;
  } else if (caps.memlock_soft_bytes >= req && req > kDefaultStreamingRingBytes) {
    caps.recommended_mode = ZeroCopyMode::kArchAUnifiedThp;
  } else {
    caps.recommended_mode = ZeroCopyMode::kArchBHybridStreaming;
  }
  return caps;
}

void FlushCpuCacheForNpu(const void* addr, size_t len) {
  if (!addr || len == 0) return;
#if defined(__x86_64__) || defined(_M_X64)
  constexpr uintptr_t kLine = 64;
  const uintptr_t start = reinterpret_cast<uintptr_t>(addr) & ~(kLine - 1);
  const uintptr_t end = reinterpret_cast<uintptr_t>(addr) + len;
  _mm_mfence();
  for (uintptr_t p = start; p < end; p += kLine) {
    _mm_clflush(reinterpret_cast<const void*>(p));
  }
  _mm_mfence();
#else
  std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
}

void InvalidateCpuCacheFromNpu(const void* addr, size_t len) {
  // On x86_64, CLFLUSH invalidates clean lines and writes back dirty lines;
  // surrounded by MFENCE it enforces strict CPU <-> noncoherent XDNA2 ordering.
  FlushCpuCacheForNpu(addr, len);
}

// ---------------------------------------------------------------------------
// UniqueFd
// ---------------------------------------------------------------------------
UniqueFd::~UniqueFd() { Reset(); }

UniqueFd::UniqueFd(UniqueFd&& other) noexcept
    : fd_(other.fd_), syscalls_(other.syscalls_) {
  other.fd_ = -1;
}

UniqueFd& UniqueFd::operator=(UniqueFd&& other) noexcept {
  if (this != &other) {
    Reset();
    fd_ = other.fd_;
    syscalls_ = other.syscalls_;
    other.fd_ = -1;
  }
  return *this;
}

int UniqueFd::Release() {
  const int old = fd_;
  fd_ = -1;
  return old;
}

void UniqueFd::Reset(int new_fd) {
  if (fd_ >= 0 && syscalls_.close_fn) {
    syscalls_.close_fn(fd_, syscalls_.ctx);
  }
  fd_ = new_fd;
}

// ---------------------------------------------------------------------------
// UnifiedThpPool
// ---------------------------------------------------------------------------
UnifiedThpPool::~UnifiedThpPool() { Release(); }

UnifiedThpPool::UnifiedThpPool(UnifiedThpPool&& other) noexcept
    : ptr_(other.ptr_), size_(other.size_) {
  other.ptr_ = nullptr;
  other.size_ = 0;
}

UnifiedThpPool& UnifiedThpPool::operator=(UnifiedThpPool&& other) noexcept {
  if (this != &other) {
    Release();
    ptr_ = other.ptr_;
    size_ = other.size_;
    other.ptr_ = nullptr;
    other.size_ = 0;
  }
  return *this;
}

BridgeStatus UnifiedThpPool::Allocate(size_t size_bytes, bool touch_pages) {
  Release();
  if (size_bytes == 0 || (size_bytes % 4096U) != 0) {
    return BridgeStatus::Error(BridgeErrorCode::kInvalidArg, EINVAL,
                               "UnifiedThpPool size must be non-zero and 4K-aligned");
  }
  if (static_cast<uint64_t>(size_bytes) > kApuMaxPoolBytes) {
    return BridgeStatus::Error(BridgeErrorCode::kPoolCapExceeded, ENOMEM,
                               "Requested pool exceeds hard 16.00 GiB APU RAM cap");
  }

  void* p = ::mmap(nullptr, size_bytes, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (p == MAP_FAILED) {
    const int err = errno;
    return BridgeStatus::Error(BridgeErrorCode::kMmapFailed, err,
                               "mmap(MAP_PRIVATE|MAP_ANONYMOUS) failed: " + ErrnoStr(err));
  }

  // Request 2 MiB transparent hugepages (best-effort; kernel falls back cleanly).
  (void)::madvise(p, size_bytes, MADV_HUGEPAGE);

  if (touch_pages) {
    auto* bytes = static_cast<volatile uint8_t*>(p);
    for (size_t off = 0; off < size_bytes; off += 4096U) {
      bytes[off] = 0;
    }
  }

  ptr_ = p;
  size_ = size_bytes;
  return BridgeStatus::Success();
}

void UnifiedThpPool::Release() {
  if (ptr_ && size_ > 0) {
    ::munmap(ptr_, size_);
  }
  ptr_ = nullptr;
  size_ = 0;
}

// ---------------------------------------------------------------------------
// KfdBoHandle
// ---------------------------------------------------------------------------
KfdBoHandle::KfdBoHandle(int kfd_fd, uint64_t handle, uint64_t va_addr, uint64_t size,
                         uint32_t gpu_id, uint64_t mmap_offset, bool mapped,
                         BridgeSyscalls syscalls)
    : kfd_fd_(kfd_fd),
      handle_(handle),
      va_addr_(va_addr),
      size_(size),
      gpu_id_(gpu_id),
      mmap_offset_(mmap_offset),
      mapped_(mapped),
      syscalls_(syscalls) {}

KfdBoHandle::~KfdBoHandle() { Reset(); }

KfdBoHandle::KfdBoHandle(KfdBoHandle&& other) noexcept
    : kfd_fd_(other.kfd_fd_),
      handle_(other.handle_),
      va_addr_(other.va_addr_),
      size_(other.size_),
      gpu_id_(other.gpu_id_),
      mmap_offset_(other.mmap_offset_),
      mapped_(other.mapped_),
      syscalls_(other.syscalls_) {
  other.kfd_fd_ = -1;
  other.handle_ = 0;
  other.mapped_ = false;
}

KfdBoHandle& KfdBoHandle::operator=(KfdBoHandle&& other) noexcept {
  if (this != &other) {
    Reset();
    kfd_fd_ = other.kfd_fd_;
    handle_ = other.handle_;
    va_addr_ = other.va_addr_;
    size_ = other.size_;
    gpu_id_ = other.gpu_id_;
    mmap_offset_ = other.mmap_offset_;
    mapped_ = other.mapped_;
    syscalls_ = other.syscalls_;
    other.kfd_fd_ = -1;
    other.handle_ = 0;
    other.mapped_ = false;
  }
  return *this;
}

void KfdBoHandle::Reset() {
  if (handle_ != 0 && kfd_fd_ >= 0 && syscalls_.ioctl_fn) {
    if (mapped_ && gpu_id_ != 0) {
      uint32_t dev_id = gpu_id_;
      struct kfd_ioctl_unmap_memory_from_gpu_args unmap{};
      unmap.handle = handle_;
      unmap.device_ids_array_ptr = reinterpret_cast<uint64_t>(&dev_id);
      unmap.n_devices = 1;
      unmap.n_success = 0;
      (void)syscalls_.ioctl_fn(kfd_fd_, AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap,
                               syscalls_.ctx);
    }
    struct kfd_ioctl_free_memory_of_gpu_args free_args{};
    free_args.handle = handle_;
    (void)syscalls_.ioctl_fn(kfd_fd_, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free_args,
                             syscalls_.ctx);
  }
  kfd_fd_ = -1;
  handle_ = 0;
  va_addr_ = 0;
  size_ = 0;
  gpu_id_ = 0;
  mmap_offset_ = 0;
  mapped_ = false;
}

// ---------------------------------------------------------------------------
// XdnaBoHandle
// ---------------------------------------------------------------------------
XdnaBoHandle::XdnaBoHandle(int xdna_fd, uint32_t gem_handle, uint64_t size,
                           uint64_t xdna_addr, uint64_t map_offset, uint64_t user_vaddr,
                           BridgeSyscalls syscalls)
    : xdna_fd_(xdna_fd),
      gem_handle_(gem_handle),
      size_(size),
      xdna_addr_(xdna_addr),
      map_offset_(map_offset),
      user_vaddr_(user_vaddr),
      syscalls_(syscalls) {}

XdnaBoHandle::~XdnaBoHandle() { Reset(); }

XdnaBoHandle::XdnaBoHandle(XdnaBoHandle&& other) noexcept
    : xdna_fd_(other.xdna_fd_),
      gem_handle_(other.gem_handle_),
      size_(other.size_),
      xdna_addr_(other.xdna_addr_),
      map_offset_(other.map_offset_),
      user_vaddr_(other.user_vaddr_),
      syscalls_(other.syscalls_) {
  other.xdna_fd_ = -1;
  other.gem_handle_ = 0;
}

XdnaBoHandle& XdnaBoHandle::operator=(XdnaBoHandle&& other) noexcept {
  if (this != &other) {
    Reset();
    xdna_fd_ = other.xdna_fd_;
    gem_handle_ = other.gem_handle_;
    size_ = other.size_;
    xdna_addr_ = other.xdna_addr_;
    map_offset_ = other.map_offset_;
    user_vaddr_ = other.user_vaddr_;
    syscalls_ = other.syscalls_;
    other.xdna_fd_ = -1;
    other.gem_handle_ = 0;
  }
  return *this;
}

void XdnaBoHandle::Reset() {
  if (gem_handle_ != 0 && xdna_fd_ >= 0 && syscalls_.ioctl_fn) {
    struct drm_gem_close close_args{};
    close_args.handle = gem_handle_;
    (void)syscalls_.ioctl_fn(xdna_fd_, DRM_IOCTL_GEM_CLOSE, &close_args, syscalls_.ctx);
  }
  xdna_fd_ = -1;
  gem_handle_ = 0;
  size_ = 0;
  xdna_addr_ = 0;
  map_offset_ = 0;
  user_vaddr_ = 0;
}

// ---------------------------------------------------------------------------
// KfdDevice
// ---------------------------------------------------------------------------
KfdDevice::KfdDevice(BridgeSyscalls syscalls) : syscalls_(syscalls) {}

uint32_t KfdDevice::DiscoverPrimaryGpuId() {
  namespace fs = std::filesystem;
  const fs::path topo("/sys/class/kfd/kfd/topology/nodes");
  std::error_code ec;
  if (!fs::exists(topo, ec)) return 0;
  for (const auto& entry : fs::directory_iterator(topo, ec)) {
    std::ifstream f(entry.path() / "gpu_id");
    uint32_t id = 0;
    if (f >> id && id != 0) {
      return id;
    }
  }
  return 0;
}

BridgeStatus KfdDevice::Open(const char* kfd_path, const char* drm_render_path,
                             uint32_t gpu_id_override) {
  Close();
  if (!kfd_path || !syscalls_.open_fn || !syscalls_.ioctl_fn) {
    return BridgeStatus::Error(BridgeErrorCode::kInvalidArg, EINVAL, "Invalid KFD open args");
  }

  const int kfd = syscalls_.open_fn(kfd_path, O_RDWR | O_CLOEXEC, syscalls_.ctx);
  if (kfd < 0) {
    const int err = errno;
    const auto code = (err == EACCES || err == EPERM) ? BridgeErrorCode::kPermissionDenied
                                                      : BridgeErrorCode::kDeviceUnavailable;
    return BridgeStatus::Error(code, err,
                               std::string("Failed to open ") + kfd_path + ": " + ErrnoStr(err));
  }
  UniqueFd kfd_guard(kfd, syscalls_);

  const uint32_t gid = gpu_id_override != 0 ? gpu_id_override : DiscoverPrimaryGpuId();
  if (gid == 0) {
    return BridgeStatus::Error(BridgeErrorCode::kDeviceUnavailable, ENODEV,
                               "Could not discover KFD gpu_id from sysfs topology");
  }

  UniqueFd drm_guard;
  if (drm_render_path && drm_render_path[0] != '\0') {
    const int dfd = syscalls_.open_fn(drm_render_path, O_RDWR | O_CLOEXEC, syscalls_.ctx);
    if (dfd < 0) {
      const int err = errno;
      return BridgeStatus::Error(BridgeErrorCode::kDeviceUnavailable, err,
                                 std::string("Failed to open DRM render node ") +
                                     drm_render_path + ": " + ErrnoStr(err));
    }
    drm_guard = UniqueFd(dfd, syscalls_);

    struct kfd_ioctl_acquire_vm_args vm_args{};
    vm_args.drm_fd = static_cast<uint32_t>(drm_guard.Get());
    vm_args.gpu_id = gid;
    if (syscalls_.ioctl_fn(kfd_guard.Get(), AMDKFD_IOC_ACQUIRE_VM, &vm_args,
                           syscalls_.ctx) < 0) {
      const int err = errno;
      return BridgeStatus::Error(BridgeErrorCode::kIoctlFailed, err,
                                 "AMDKFD_IOC_ACQUIRE_VM failed: " + ErrnoStr(err));
    }
  }

  kfd_fd_ = std::move(kfd_guard);
  drm_fd_ = std::move(drm_guard);
  gpu_id_ = gid;
  return BridgeStatus::Success();
}

void KfdDevice::Close() {
  drm_fd_.Reset();
  kfd_fd_.Reset();
  gpu_id_ = 0;
}

BridgeStatus KfdDevice::MapToGpu(uint64_t handle) const {
  uint32_t dev_id = gpu_id_;
  struct kfd_ioctl_map_memory_to_gpu_args map_args{};
  map_args.handle = handle;
  map_args.device_ids_array_ptr = reinterpret_cast<uint64_t>(&dev_id);
  map_args.n_devices = 1;
  map_args.n_success = 0;
  if (syscalls_.ioctl_fn(kfd_fd_.Get(), AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map_args,
                         syscalls_.ctx) < 0) {
    const int err = errno;
    return BridgeStatus::Error(BridgeErrorCode::kIoctlFailed, err,
                               "AMDKFD_IOC_MAP_MEMORY_TO_GPU failed: " + ErrnoStr(err));
  }
  return BridgeStatus::Success();
}

BridgeStatus KfdDevice::AllocGttBo(uint64_t va_addr, size_t size, bool map_to_gpu,
                                   KfdBoHandle* out_bo) const {
  if (!IsOpen() || !out_bo || size == 0 || (size % 4096U) != 0) {
    return BridgeStatus::Error(BridgeErrorCode::kInvalidArg, EINVAL,
                               "AllocGttBo requires open KfdDevice and 4K-aligned size");
  }

  struct kfd_ioctl_alloc_memory_of_gpu_args args{};
  args.va_addr = va_addr;
  args.size = static_cast<uint64_t>(size);
  args.gpu_id = gpu_id_;
  args.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
               KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE;

  if (syscalls_.ioctl_fn(kfd_fd_.Get(), AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &args,
                         syscalls_.ctx) < 0) {
    const int err = errno;
    return BridgeStatus::Error(BridgeErrorCode::kIoctlFailed, err,
                               "AMDKFD_IOC_ALLOC_MEMORY_OF_GPU(GTT) failed: " + ErrnoStr(err));
  }

  if (map_to_gpu) {
    BridgeStatus st = MapToGpu(args.handle);
    if (!st.Ok()) {
      struct kfd_ioctl_free_memory_of_gpu_args fa{};
      fa.handle = args.handle;
      (void)syscalls_.ioctl_fn(kfd_fd_.Get(), AMDKFD_IOC_FREE_MEMORY_OF_GPU, &fa,
                               syscalls_.ctx);
      return st;
    }
  }

  *out_bo = KfdBoHandle(kfd_fd_.Get(), args.handle, args.va_addr, args.size, gpu_id_,
                        args.mmap_offset, map_to_gpu, syscalls_);
  return BridgeStatus::Success();
}

BridgeStatus KfdDevice::RegisterUserptr(void* host_ptr, size_t size, bool writable,
                                        bool coherent, bool map_to_gpu,
                                        KfdBoHandle* out_bo) const {
  if (!IsOpen() || !out_bo || !host_ptr || size == 0 || (size % 4096U) != 0 ||
      (reinterpret_cast<uintptr_t>(host_ptr) % 4096U) != 0) {
    return BridgeStatus::Error(BridgeErrorCode::kInvalidArg, EINVAL,
                               "RegisterUserptr requires 4K-aligned host_ptr and size");
  }

  struct kfd_ioctl_alloc_memory_of_gpu_args args{};
  args.va_addr = reinterpret_cast<uint64_t>(host_ptr);
  args.size = static_cast<uint64_t>(size);
  args.mmap_offset = reinterpret_cast<uint64_t>(host_ptr);
  args.gpu_id = gpu_id_;
  args.flags = KFD_IOC_ALLOC_MEM_FLAGS_USERPTR | KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE;
  if (writable) args.flags |= KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  // Avoid MTYPE_UC (COHERENT) on read-mostly weights unless explicitly requested!
  if (coherent) args.flags |= KFD_IOC_ALLOC_MEM_FLAGS_COHERENT;

  if (syscalls_.ioctl_fn(kfd_fd_.Get(), AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &args,
                         syscalls_.ctx) < 0) {
    const int err = errno;
    return BridgeStatus::Error(BridgeErrorCode::kIoctlFailed, err,
                               "AMDKFD_IOC_ALLOC_MEMORY_OF_GPU(USERPTR) failed: " +
                                   ErrnoStr(err));
  }

  if (map_to_gpu) {
    BridgeStatus st = MapToGpu(args.handle);
    if (!st.Ok()) {
      struct kfd_ioctl_free_memory_of_gpu_args fa{};
      fa.handle = args.handle;
      (void)syscalls_.ioctl_fn(kfd_fd_.Get(), AMDKFD_IOC_FREE_MEMORY_OF_GPU, &fa,
                               syscalls_.ctx);
      return st;
    }
  }

  *out_bo = KfdBoHandle(kfd_fd_.Get(), args.handle, args.va_addr, args.size, gpu_id_,
                        args.mmap_offset, map_to_gpu, syscalls_);
  return BridgeStatus::Success();
}

BridgeStatus KfdDevice::ExportDmabuf(const KfdBoHandle& bo, UniqueFd* out_dmabuf_fd) const {
  if (!IsOpen() || !bo.Valid() || !out_dmabuf_fd) {
    return BridgeStatus::Error(BridgeErrorCode::kInvalidArg, EINVAL,
                               "ExportDmabuf requires open KfdDevice and valid KfdBoHandle");
  }

  struct kfd_ioctl_export_dmabuf_args args{};
  args.handle = bo.Handle();
  args.flags = O_RDWR | O_CLOEXEC;
  args.dmabuf_fd = 0;

  if (syscalls_.ioctl_fn(kfd_fd_.Get(), AMDKFD_IOC_EXPORT_DMABUF, &args,
                         syscalls_.ctx) < 0) {
    const int err = errno;
    return BridgeStatus::Error(BridgeErrorCode::kIoctlFailed, err,
                               "AMDKFD_IOC_EXPORT_DMABUF failed: " + ErrnoStr(err));
  }
  *out_dmabuf_fd = UniqueFd(static_cast<int>(args.dmabuf_fd), syscalls_);
  return BridgeStatus::Success();
}

BridgeStatus KfdDevice::QueryDmabufInfo(int dmabuf_fd, KfdDmabufInfo* out_info) const {
  if (!IsOpen() || dmabuf_fd < 0 || !out_info) {
    return BridgeStatus::Error(BridgeErrorCode::kInvalidArg, EINVAL,
                               "QueryDmabufInfo requires valid dmabuf_fd");
  }

  struct kfd_ioctl_get_dmabuf_info_args args{};
  args.dmabuf_fd = static_cast<uint32_t>(dmabuf_fd);
  if (syscalls_.ioctl_fn(kfd_fd_.Get(), AMDKFD_IOC_GET_DMABUF_INFO, &args,
                         syscalls_.ctx) < 0) {
    const int err = errno;
    return BridgeStatus::Error(BridgeErrorCode::kIoctlFailed, err,
                               "AMDKFD_IOC_GET_DMABUF_INFO failed (note: non-amdgpu "
                               "dmabufs such as AMDXDNA_BO_SHMEM return -EINVAL): " +
                                   ErrnoStr(err));
  }
  out_info->size = args.size;
  out_info->gpu_id = args.gpu_id;
  out_info->flags = args.flags;
  return BridgeStatus::Success();
}

BridgeStatus KfdDevice::ImportDmabuf(int dmabuf_fd, uint64_t va_addr, size_t size,
                                     bool map_to_gpu, KfdBoHandle* out_bo) const {
  if (!IsOpen() || dmabuf_fd < 0 || !out_bo || size == 0) {
    return BridgeStatus::Error(BridgeErrorCode::kInvalidArg, EINVAL,
                               "ImportDmabuf requires open KfdDevice and valid dmabuf_fd");
  }

  struct kfd_ioctl_import_dmabuf_args args{};
  args.va_addr = va_addr;
  args.gpu_id = gpu_id_;
  args.dmabuf_fd = static_cast<uint32_t>(dmabuf_fd);
  args.handle = 0;

  if (syscalls_.ioctl_fn(kfd_fd_.Get(), AMDKFD_IOC_IMPORT_DMABUF, &args,
                         syscalls_.ctx) < 0) {
    const int err = errno;
    return BridgeStatus::Error(BridgeErrorCode::kIoctlFailed, err,
                               "AMDKFD_IOC_IMPORT_DMABUF failed: " + ErrnoStr(err));
  }

  if (map_to_gpu) {
    BridgeStatus st = MapToGpu(args.handle);
    if (!st.Ok()) {
      struct kfd_ioctl_free_memory_of_gpu_args fa{};
      fa.handle = args.handle;
      (void)syscalls_.ioctl_fn(kfd_fd_.Get(), AMDKFD_IOC_FREE_MEMORY_OF_GPU, &fa,
                               syscalls_.ctx);
      return st;
    }
  }

  *out_bo = KfdBoHandle(kfd_fd_.Get(), args.handle, va_addr, static_cast<uint64_t>(size),
                        gpu_id_, 0, map_to_gpu, syscalls_);
  return BridgeStatus::Success();
}

// ---------------------------------------------------------------------------
// XdnaDevice
// ---------------------------------------------------------------------------
XdnaDevice::XdnaDevice(BridgeSyscalls syscalls) : syscalls_(syscalls) {}

BridgeStatus XdnaDevice::Open(const char* accel_path) {
  Close();
  if (!accel_path || !syscalls_.open_fn || !syscalls_.ioctl_fn) {
    return BridgeStatus::Error(BridgeErrorCode::kInvalidArg, EINVAL, "Invalid XDNA open args");
  }
  const int fd = syscalls_.open_fn(accel_path, O_RDWR | O_CLOEXEC, syscalls_.ctx);
  if (fd < 0) {
    const int err = errno;
    const auto code = (err == EACCES || err == EPERM) ? BridgeErrorCode::kPermissionDenied
                                                      : BridgeErrorCode::kDeviceUnavailable;
    return BridgeStatus::Error(code, err,
                               std::string("Failed to open ") + accel_path + ": " +
                                   ErrnoStr(err));
  }
  xdna_fd_ = UniqueFd(fd, syscalls_);
  return BridgeStatus::Success();
}

void XdnaDevice::Close() { xdna_fd_.Reset(); }

BridgeStatus XdnaDevice::QueryBoInfo(uint32_t gem_handle, uint64_t* out_xdna_addr,
                                     uint64_t* out_map_offset, uint64_t* out_vaddr) const {
  struct amdxdna_drm_get_bo_info info{};
  info.handle = gem_handle;
  if (syscalls_.ioctl_fn(xdna_fd_.Get(), DRM_IOCTL_AMDXDNA_GET_BO_INFO, &info,
                         syscalls_.ctx) < 0) {
    const int err = errno;
    return BridgeStatus::Error(BridgeErrorCode::kIoctlFailed, err,
                               "DRM_IOCTL_AMDXDNA_GET_BO_INFO failed: " + ErrnoStr(err));
  }
  if (out_xdna_addr) *out_xdna_addr = info.xdna_addr;
  if (out_map_offset) *out_map_offset = info.map_offset;
  if (out_vaddr) *out_vaddr = info.vaddr;
  return BridgeStatus::Success();
}

BridgeStatus XdnaDevice::CreateShmemBo(size_t size, XdnaBoHandle* out_bo) const {
  if (!IsOpen() || !out_bo || size == 0 || (size % 4096U) != 0) {
    return BridgeStatus::Error(BridgeErrorCode::kInvalidArg, EINVAL,
                               "CreateShmemBo requires open XdnaDevice and 4K-aligned size");
  }

  struct amdxdna_drm_create_bo args{};
  args.flags = 0;
  args.vaddr = 0;
  args.size = static_cast<uint64_t>(size);
  args.type = AMDXDNA_BO_SHMEM;

  if (syscalls_.ioctl_fn(xdna_fd_.Get(), DRM_IOCTL_AMDXDNA_CREATE_BO, &args,
                         syscalls_.ctx) < 0) {
    const int err = errno;
    return BridgeStatus::Error(BridgeErrorCode::kIoctlFailed, err,
                               "DRM_IOCTL_AMDXDNA_CREATE_BO(SHMEM) failed: " + ErrnoStr(err));
  }

  uint64_t xdna_addr = 0, map_offset = 0, user_vaddr = 0;
  BridgeStatus st = QueryBoInfo(args.handle, &xdna_addr, &map_offset, &user_vaddr);
  if (!st.Ok()) {
    struct drm_gem_close gc{};
    gc.handle = args.handle;
    (void)syscalls_.ioctl_fn(xdna_fd_.Get(), DRM_IOCTL_GEM_CLOSE, &gc, syscalls_.ctx);
    return st;
  }

  *out_bo = XdnaBoHandle(xdna_fd_.Get(), args.handle, static_cast<uint64_t>(size),
                         xdna_addr, map_offset, user_vaddr, syscalls_);
  return BridgeStatus::Success();
}

BridgeStatus XdnaDevice::ImportUserptrUbuf(void* host_ptr, size_t size,
                                           XdnaBoHandle* out_bo,
                                           bool skip_memlock_check) const {
  if (!IsOpen() || !out_bo || !host_ptr || size == 0 || (size % 4096U) != 0 ||
      (reinterpret_cast<uintptr_t>(host_ptr) % 4096U) != 0) {
    return BridgeStatus::Error(BridgeErrorCode::kInvalidArg, EINVAL,
                               "ImportUserptrUbuf requires 4K-aligned host_ptr and size");
  }

  if (!skip_memlock_check) {
    const uint64_t limit = CurrentMemlockSoftLimit();
    if (limit != UINT64_MAX && static_cast<uint64_t>(size) > limit) {
      std::ostringstream oss;
      oss << "Requested XDNA ubuf size (" << size << " B) exceeds RLIMIT_MEMLOCK ("
          << limit << " B); raise RLIMIT_MEMLOCK or use Architecture B <=6 MiB ring";
      return BridgeStatus::Error(BridgeErrorCode::kMemlockExceeded, ENOMEM, oss.str());
    }
  }

  SingleEntryVaTblBuf tbl_buf{};
  struct amdxdna_drm_va_tbl hdr{};
  hdr.dmabuf_fd = -1;
  hdr.num_entries = 1;
  struct amdxdna_drm_va_entry entry{};
  entry.vaddr = reinterpret_cast<uint64_t>(host_ptr);
  entry.len = static_cast<uint64_t>(size);
  std::memcpy(tbl_buf.raw, &hdr, sizeof(hdr));
  std::memcpy(tbl_buf.raw + sizeof(hdr), &entry, sizeof(entry));

  struct amdxdna_drm_create_bo args{};
  args.flags = 0;
  args.vaddr = reinterpret_cast<uint64_t>(tbl_buf.raw);
  args.size = static_cast<uint64_t>(size);
  args.type = AMDXDNA_BO_SHARE;

  if (syscalls_.ioctl_fn(xdna_fd_.Get(), DRM_IOCTL_AMDXDNA_CREATE_BO, &args,
                         syscalls_.ctx) < 0) {
    const int err = errno;
    const auto code = (err == ENOMEM) ? BridgeErrorCode::kMemlockExceeded
                                      : BridgeErrorCode::kIoctlFailed;
    return BridgeStatus::Error(code, err,
                               "DRM_IOCTL_AMDXDNA_CREATE_BO(ubuf) failed: " + ErrnoStr(err));
  }

  uint64_t xdna_addr = 0, map_offset = 0, user_vaddr = 0;
  BridgeStatus st = QueryBoInfo(args.handle, &xdna_addr, &map_offset, &user_vaddr);
  if (!st.Ok()) {
    struct drm_gem_close gc{};
    gc.handle = args.handle;
    (void)syscalls_.ioctl_fn(xdna_fd_.Get(), DRM_IOCTL_GEM_CLOSE, &gc, syscalls_.ctx);
    return st;
  }

  const uint64_t resolved_vaddr =
      (user_vaddr != 0 && user_vaddr != AMDXDNA_INVALID_ADDR)
          ? user_vaddr
          : reinterpret_cast<uint64_t>(host_ptr);
  *out_bo = XdnaBoHandle(xdna_fd_.Get(), args.handle, static_cast<uint64_t>(size),
                         xdna_addr, map_offset, resolved_vaddr, syscalls_);
  return BridgeStatus::Success();
}

BridgeStatus XdnaDevice::ImportDmabuf(int dmabuf_fd, size_t size,
                                      XdnaBoHandle* out_bo) const {
  if (!IsOpen() || !out_bo || dmabuf_fd < 0 || size == 0) {
    return BridgeStatus::Error(BridgeErrorCode::kInvalidArg, EINVAL,
                               "ImportDmabuf requires open XdnaDevice and valid dmabuf_fd");
  }

  struct amdxdna_drm_va_tbl tbl{};
  tbl.dmabuf_fd = dmabuf_fd;
  tbl.num_entries = 0;

  struct amdxdna_drm_create_bo args{};
  args.flags = 0;
  args.vaddr = reinterpret_cast<uint64_t>(&tbl);
  args.size = static_cast<uint64_t>(size);
  args.type = AMDXDNA_BO_SHARE;

  if (syscalls_.ioctl_fn(xdna_fd_.Get(), DRM_IOCTL_AMDXDNA_CREATE_BO, &args,
                         syscalls_.ctx) < 0) {
    const int err = errno;
    if (err == EFAULT) {
      return BridgeStatus::Error(
          BridgeErrorCode::kKernelDmabufPrefaultBug, err,
          "DRM_IOCTL_AMDXDNA_CREATE_BO(dmabuf_fd) returned -EFAULT: known Linux 7.3 "
          "00f877d561 dmabuf prefault bug (df4d5352063a); fall back to Architecture A "
          "unified THP USERPTR+ubuf or staged kernel 8d05d26e85");
    }
    return BridgeStatus::Error(BridgeErrorCode::kIoctlFailed, err,
                               "DRM_IOCTL_AMDXDNA_CREATE_BO(dmabuf_fd) failed: " +
                                   ErrnoStr(err));
  }

  uint64_t xdna_addr = 0, map_offset = 0, user_vaddr = 0;
  BridgeStatus st = QueryBoInfo(args.handle, &xdna_addr, &map_offset, &user_vaddr);
  if (!st.Ok()) {
    struct drm_gem_close gc{};
    gc.handle = args.handle;
    (void)syscalls_.ioctl_fn(xdna_fd_.Get(), DRM_IOCTL_GEM_CLOSE, &gc, syscalls_.ctx);
    return st;
  }

  *out_bo = XdnaBoHandle(xdna_fd_.Get(), args.handle, static_cast<uint64_t>(size),
                         xdna_addr, map_offset, user_vaddr, syscalls_);
  return BridgeStatus::Success();
}

BridgeStatus XdnaDevice::ExportDmabuf(const XdnaBoHandle& bo,
                                      UniqueFd* out_dmabuf_fd) const {
  if (!IsOpen() || !bo.Valid() || !out_dmabuf_fd) {
    return BridgeStatus::Error(BridgeErrorCode::kInvalidArg, EINVAL,
                               "ExportDmabuf requires open XdnaDevice and valid XdnaBoHandle");
  }

  struct drm_prime_handle prime{};
  prime.handle = bo.GemHandle();
  prime.flags = DRM_CLOEXEC | DRM_RDWR;
  prime.fd = -1;

  if (syscalls_.ioctl_fn(xdna_fd_.Get(), DRM_IOCTL_PRIME_HANDLE_TO_FD, &prime,
                         syscalls_.ctx) < 0) {
    const int err = errno;
    return BridgeStatus::Error(BridgeErrorCode::kIoctlFailed, err,
                               "DRM_IOCTL_PRIME_HANDLE_TO_FD failed: " + ErrnoStr(err));
  }

  *out_dmabuf_fd = UniqueFd(prime.fd, syscalls_);
  return BridgeStatus::Success();
}

// ---------------------------------------------------------------------------
// DmabufBridge
// ---------------------------------------------------------------------------
DmabufBridge::DmabufBridge(const KfdDevice* kfd, const XdnaDevice* xdna)
    : kfd_(kfd), xdna_(xdna) {}

BridgeStatus DmabufBridge::BridgeUnifiedHostBuffer(void* host_ptr, size_t size,
                                                   bool writable, bool map_to_gpu,
                                                   BridgedApuBuffer* out_buf,
                                                   bool skip_memlock_check) const {
  if (!kfd_ || !xdna_ || !out_buf) {
    return BridgeStatus::Error(BridgeErrorCode::kInvalidArg, EINVAL,
                               "BridgeUnifiedHostBuffer requires valid KFD, XDNA, and out_buf");
  }

  // Register XDNA ubuf first (pins pages via ubuf / FOLL_LONGTERM) before KFD
  // USERPTR (HMM) so kcompactd cannot migrate pages underneath KFD.
  XdnaBoHandle xbo;
  BridgeStatus xst = xdna_->ImportUserptrUbuf(host_ptr, size, &xbo, skip_memlock_check);
  if (!xst.Ok()) return xst;

  KfdBoHandle kbo;
  BridgeStatus kst = kfd_->RegisterUserptr(host_ptr, size, writable, /*coherent=*/false,
                                           map_to_gpu, &kbo);
  if (!kst.Ok()) return kst;

  out_buf->kfd_bo = std::move(kbo);
  out_buf->xdna_bo = std::move(xbo);
  out_buf->dmabuf_fd.Reset();
  out_buf->host_ptr = host_ptr;
  out_buf->size = size;
  out_buf->used_unified_userptr = true;
  return BridgeStatus::Success();
}

BridgeStatus DmabufBridge::BridgeKfdBoToXdna(const KfdBoHandle& kfd_bo,
                                             UniqueFd* out_dmabuf_fd,
                                             XdnaBoHandle* out_xdna_bo) const {
  if (!kfd_ || !xdna_ || !out_dmabuf_fd || !out_xdna_bo) {
    return BridgeStatus::Error(BridgeErrorCode::kInvalidArg, EINVAL,
                               "BridgeKfdBoToXdna requires valid KFD, XDNA, and outputs");
  }

  UniqueFd dmabuf;
  BridgeStatus est = kfd_->ExportDmabuf(kfd_bo, &dmabuf);
  if (!est.Ok()) return est;

  XdnaBoHandle xbo;
  BridgeStatus ist = xdna_->ImportDmabuf(dmabuf.Get(), static_cast<size_t>(kfd_bo.Size()), &xbo);
  if (!ist.Ok()) return ist;

  *out_dmabuf_fd = std::move(dmabuf);
  *out_xdna_bo = std::move(xbo);
  return BridgeStatus::Success();
}

BridgeStatus DmabufBridge::BridgeXdnaBoToKfd(const XdnaBoHandle& xdna_bo,
                                             uint64_t kfd_va_addr, bool map_to_gpu,
                                             UniqueFd* out_dmabuf_fd,
                                             KfdBoHandle* out_kfd_bo) const {
  if (!kfd_ || !xdna_ || !out_dmabuf_fd || !out_kfd_bo) {
    return BridgeStatus::Error(BridgeErrorCode::kInvalidArg, EINVAL,
                               "BridgeXdnaBoToKfd requires valid KFD, XDNA, and outputs");
  }

  UniqueFd dmabuf;
  BridgeStatus est = xdna_->ExportDmabuf(xdna_bo, &dmabuf);
  if (!est.Ok()) return est;

  KfdBoHandle kbo;
  BridgeStatus ist = kfd_->ImportDmabuf(dmabuf.Get(), kfd_va_addr,
                                        static_cast<size_t>(xdna_bo.Size()), map_to_gpu, &kbo);
  if (!ist.Ok()) return ist;

  *out_dmabuf_fd = std::move(dmabuf);
  *out_kfd_bo = std::move(kbo);
  return BridgeStatus::Success();
}

}  // namespace nc16
