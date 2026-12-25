// Copyright 2026 NemoChonk-16G Contributors
// Zero-Copy Linux 7.3 amdxdna / amdkfd dmabuf & unified-THP bridge.
//
// Implements the exact multi-subsystem zero-copy unified APU memory bridge
// verified in results/npu_dsa_frontier.md for AMD Strix Halo (gfx1151 RDNA3.5
// + XDNA2 AIE2P on Linux 7.3):
//
//   1. Architecture A (Unified 2 MiB THP pool, 1x physical RAM <= 16 GiB):
//        mmap(MAP_PRIVATE | MAP_ANONYMOUS) + madvise(MADV_HUGEPAGE)
//        -> AMDKFD_IOC_ALLOC_MEMORY_OF_GPU (USERPTR, MTYPE_NC + SNOOPED, 0 memlock)
//        -> DRM_IOCTL_AMDXDNA_CREATE_BO (AMDXDNA_BO_SHARE, va_tbl.num_entries = 1)
//      Works identically on BOTH booted 00f877d561 and staged 8d05d26e85 kernels!
//      Requires RLIMIT_MEMLOCK >= XDNA-registered size (or 6 MiB streaming ring
//      under default 8 MiB RLIMIT_MEMLOCK in Architecture B).
//
//   2. Cross-Device DMABUF Bridge (KFD <-> XDNA2):
//        - KFD -> XDNA2: AMDKFD_IOC_EXPORT_DMABUF -> DRM_IOCTL_AMDXDNA_CREATE_BO
//          (AMDXDNA_BO_SHARE, va_tbl.dmabuf_fd = fd, va_tbl.num_entries = 0)
//          + DRM_IOCTL_AMDXDNA_GET_BO_INFO for xdna_addr.
//          Note: detects booted 00f877d561's df4d5352063a -EFAULT trap cleanly
//          and reports actionable fallback diagnostics.
//        - XDNA2 -> KFD: DRM_IOCTL_PRIME_HANDLE_TO_FD -> AMDKFD_IOC_IMPORT_DMABUF
//          (supported with explicit double-GTT-charge advisory).
//
//   3. Noncoherent Coherency Helpers (CPU <-> XDNA2):
//        XDNA2 is noncoherent with CPU L1/L2/L3 and GPU GL2; DRM_IOCTL_AMDXDNA_SYNC_BO
//        returns -EOPNOTSUPP on imported/ubuf BOs. Provides explicit cacheline
//        CLFLUSH + MFENCE helpers for CPU <-> NPU handoffs.

#ifndef NC16_RUNTIME_DMABUF_BRIDGE_H_
#define NC16_RUNTIME_DMABUF_BRIDGE_H_

#include <stddef.h>
#include <stdint.h>

#include <string>

namespace nc16 {

inline constexpr uint64_t kApuMaxPoolBytes = 16ULL * 1024 * 1024 * 1024;  // Hard 16 GiB cap
inline constexpr uint64_t kThpPageBytes = 2ULL * 1024 * 1024;             // 2 MiB THP
inline constexpr uint64_t kDefaultStreamingRingBytes = 6ULL * 1024 * 1024; // <= 8 MiB RLIMIT_MEMLOCK

enum class BridgeErrorCode : int32_t {
  kOk = 0,
  kInvalidArg = -1,
  kDeviceUnavailable = -2,
  kPermissionDenied = -3,
  kMemlockExceeded = -4,
  kKernelDmabufPrefaultBug = -5,  // Booted 00f877d561 hmm_range_fault -EFAULT
  kIoctlFailed = -6,
  kMmapFailed = -7,
  kPoolCapExceeded = -8,
  kUnsupported = -9,
};

struct BridgeStatus {
  BridgeErrorCode code = BridgeErrorCode::kOk;
  int sys_errno = 0;
  std::string message;

  bool Ok() const { return code == BridgeErrorCode::kOk; }
  explicit operator bool() const { return Ok(); }

  static BridgeStatus Success() { return BridgeStatus{BridgeErrorCode::kOk, 0, {}}; }
  static BridgeStatus Error(BridgeErrorCode c, int err, std::string msg) {
    return BridgeStatus{c, err, std::move(msg)};
  }
};

enum class ZeroCopyMode {
  kArchAUnifiedThp,       // Single mmap(MADV_HUGEPAGE) + KFD USERPTR + XDNA ubuf
  kArchBHybridStreaming,  // KFD USERPTR (0 memlock) + <=6 MiB XDNA ubuf + dmabuf
  kCpuFallback,           // Hardware absent or unavailable
};

struct ApuZeroCopyCapabilities {
  bool kfd_accessible = false;
  bool xdna_accessible = false;
  bool drm_render_accessible = false;
  uint64_t memlock_soft_bytes = 0;
  uint64_t memlock_hard_bytes = 0;
  std::string kernel_release;
  bool has_booted_dmabuf_prefault_bug = false;  // Linux 7.3 00f877d561 split
  ZeroCopyMode recommended_mode = ZeroCopyMode::kCpuFallback;
};

// Passive probe (does NOT open /dev/kfd or /dev/accel/accel0; uses access/uname/getrlimit).
ApuZeroCopyCapabilities ProbeZeroCopyCapabilities(uint64_t desired_npu_pool_bytes = 0);

// Noncoherent CPU <-> XDNA2 cacheline flush/invalidate + MFENCE.
void FlushCpuCacheForNpu(const void* addr, size_t len);
void InvalidateCpuCacheFromNpu(const void* addr, size_t len);

// Injectable OS syscall interface (defaults to real POSIX open/close/ioctl).
// Enables deterministic unit testing of every ioctl path and error fallback
// without touching live GPU/NPU hardware when sibling processes hold locks.
struct BridgeSyscalls {
  int (*open_fn)(const char* path, int flags, void* ctx) = nullptr;
  int (*close_fn)(int fd, void* ctx) = nullptr;
  int (*ioctl_fn)(int fd, unsigned long request, void* arg, void* ctx) = nullptr;
  void* ctx = nullptr;

  static BridgeSyscalls PosixDefault();
};

// Move-only RAII POSIX file descriptor.
class UniqueFd {
 public:
  UniqueFd() = default;
  explicit UniqueFd(int fd, BridgeSyscalls syscalls = BridgeSyscalls::PosixDefault())
      : fd_(fd), syscalls_(syscalls) {}
  ~UniqueFd();

  UniqueFd(const UniqueFd&) = delete;
  UniqueFd& operator=(const UniqueFd&) = delete;
  UniqueFd(UniqueFd&& other) noexcept;
  UniqueFd& operator=(UniqueFd&& other) noexcept;

  bool Valid() const { return fd_ >= 0; }
  int Get() const { return fd_; }
  int Release();
  void Reset(int new_fd = -1);

 private:
  int fd_ = -1;
  BridgeSyscalls syscalls_ = BridgeSyscalls::PosixDefault();
};

// Move-only RAII anonymous 2 MiB THP pool (strictly <= 16.00 GiB).
class UnifiedThpPool {
 public:
  UnifiedThpPool() = default;
  ~UnifiedThpPool();

  UnifiedThpPool(const UnifiedThpPool&) = delete;
  UnifiedThpPool& operator=(const UnifiedThpPool&) = delete;
  UnifiedThpPool(UnifiedThpPool&& other) noexcept;
  UnifiedThpPool& operator=(UnifiedThpPool&& other) noexcept;

  BridgeStatus Allocate(size_t size_bytes, bool touch_pages = true);
  void Release();

  void* Data() const { return ptr_; }
  size_t Size() const { return size_; }
  bool Valid() const { return ptr_ != nullptr && size_ > 0; }

 private:
  void* ptr_ = nullptr;
  size_t size_ = 0;
};

struct KfdDmabufInfo {
  uint64_t size = 0;
  uint32_t gpu_id = 0;
  uint32_t flags = 0;
};

// Move-only RAII AMDKFD GPU memory handle (auto UNMAP + FREE_MEMORY_OF_GPU).
class KfdBoHandle {
 public:
  KfdBoHandle() = default;
  KfdBoHandle(int kfd_fd, uint64_t handle, uint64_t va_addr, uint64_t size,
              uint32_t gpu_id, uint64_t mmap_offset, bool mapped,
              BridgeSyscalls syscalls);
  ~KfdBoHandle();

  KfdBoHandle(const KfdBoHandle&) = delete;
  KfdBoHandle& operator=(const KfdBoHandle&) = delete;
  KfdBoHandle(KfdBoHandle&& other) noexcept;
  KfdBoHandle& operator=(KfdBoHandle&& other) noexcept;

  void Reset();

  bool Valid() const { return handle_ != 0 && kfd_fd_ >= 0; }
  uint64_t Handle() const { return handle_; }
  uint64_t VaAddr() const { return va_addr_; }
  uint64_t Size() const { return size_; }
  uint32_t GpuId() const { return gpu_id_; }
  uint64_t MmapOffset() const { return mmap_offset_; }
  bool Mapped() const { return mapped_; }

 private:
  int kfd_fd_ = -1;
  uint64_t handle_ = 0;
  uint64_t va_addr_ = 0;
  uint64_t size_ = 0;
  uint32_t gpu_id_ = 0;
  uint64_t mmap_offset_ = 0;
  bool mapped_ = false;
  BridgeSyscalls syscalls_ = BridgeSyscalls::PosixDefault();
};

// Move-only RAII AMDXDNA GEM buffer handle (auto DRM_IOCTL_GEM_CLOSE).
class XdnaBoHandle {
 public:
  XdnaBoHandle() = default;
  XdnaBoHandle(int xdna_fd, uint32_t gem_handle, uint64_t size,
               uint64_t xdna_addr, uint64_t map_offset, uint64_t user_vaddr,
               BridgeSyscalls syscalls);
  ~XdnaBoHandle();

  XdnaBoHandle(const XdnaBoHandle&) = delete;
  XdnaBoHandle& operator=(const XdnaBoHandle&) = delete;
  XdnaBoHandle(XdnaBoHandle&& other) noexcept;
  XdnaBoHandle& operator=(XdnaBoHandle&& other) noexcept;

  void Reset();

  bool Valid() const { return gem_handle_ != 0 && xdna_fd_ >= 0; }
  uint32_t GemHandle() const { return gem_handle_; }
  uint64_t Size() const { return size_; }
  uint64_t XdnaAddr() const { return xdna_addr_; }
  uint64_t MapOffset() const { return map_offset_; }
  uint64_t UserVaddr() const { return user_vaddr_; }

 private:
  int xdna_fd_ = -1;
  uint32_t gem_handle_ = 0;
  uint64_t size_ = 0;
  uint64_t xdna_addr_ = 0;
  uint64_t map_offset_ = 0;
  uint64_t user_vaddr_ = 0;
  BridgeSyscalls syscalls_ = BridgeSyscalls::PosixDefault();
};

// RAII AMDKFD device wrapper.
class KfdDevice {
 public:
  explicit KfdDevice(BridgeSyscalls syscalls = BridgeSyscalls::PosixDefault());

  BridgeStatus Open(const char* kfd_path = "/dev/kfd",
                    const char* drm_render_path = "/dev/dri/renderD128",
                    uint32_t gpu_id_override = 0);
  void Close();
  bool IsOpen() const { return kfd_fd_.Valid(); }
  int Fd() const { return kfd_fd_.Get(); }
  uint32_t GpuId() const { return gpu_id_; }

  // Discover primary GPU ID from /sys/class/kfd/kfd/topology/nodes/*/gpu_id.
  static uint32_t DiscoverPrimaryGpuId();

  // Allocate GTT BO on KFD (suitable for AMDKFD_IOC_EXPORT_DMABUF).
  BridgeStatus AllocGttBo(uint64_t va_addr, size_t size, bool map_to_gpu,
                          KfdBoHandle* out_bo) const;

  // Zero-copy HMM USERPTR registration of host mmap(MADV_HUGEPAGE) memory
  // (0 memlock; default MTYPE_NC + SNOOPED for read-mostly weights/KV).
  BridgeStatus RegisterUserptr(void* host_ptr, size_t size, bool writable,
                               bool coherent, bool map_to_gpu,
                               KfdBoHandle* out_bo) const;

  // Export KFD BO as a Linux dmabuf file descriptor (AMDKFD_IOC_EXPORT_DMABUF).
  BridgeStatus ExportDmabuf(const KfdBoHandle& bo, UniqueFd* out_dmabuf_fd) const;

  // Query KFD dmabuf metadata (AMDKFD_IOC_GET_DMABUF_INFO).
  BridgeStatus QueryDmabufInfo(int dmabuf_fd, KfdDmabufInfo* out_info) const;

  // Import a dmabuf fd into KFD (AMDKFD_IOC_IMPORT_DMABUF).
  BridgeStatus ImportDmabuf(int dmabuf_fd, uint64_t va_addr, size_t size,
                            bool map_to_gpu, KfdBoHandle* out_bo) const;

 private:
  BridgeStatus MapToGpu(uint64_t handle) const;

  BridgeSyscalls syscalls_;
  UniqueFd kfd_fd_;
  UniqueFd drm_fd_;
  uint32_t gpu_id_ = 0;
};

// RAII AMDXDNA NPU device wrapper (/dev/accel/accel0).
class XdnaDevice {
 public:
  explicit XdnaDevice(BridgeSyscalls syscalls = BridgeSyscalls::PosixDefault());

  BridgeStatus Open(const char* accel_path = "/dev/accel/accel0");
  void Close();
  bool IsOpen() const { return xdna_fd_.Valid(); }
  int Fd() const { return xdna_fd_.Get(); }

  // Allocate native AMDXDNA_BO_SHMEM buffer.
  BridgeStatus CreateShmemBo(size_t size, XdnaBoHandle* out_bo) const;

  // Zero-copy userptr registration via AMDXDNA_BO_SHARE + va_tbl(num_entries=1).
  // Checks RLIMIT_MEMLOCK proactively unless skip_memlock_check is true.
  BridgeStatus ImportUserptrUbuf(void* host_ptr, size_t size,
                                 XdnaBoHandle* out_bo,
                                 bool skip_memlock_check = false) const;

  // Zero-copy dmabuf import via AMDXDNA_BO_SHARE + va_tbl(dmabuf_fd, num_entries=0).
  BridgeStatus ImportDmabuf(int dmabuf_fd, size_t size, XdnaBoHandle* out_bo) const;

  // Export an AMDXDNA GEM handle as a Linux dmabuf fd (DRM_IOCTL_PRIME_HANDLE_TO_FD).
  BridgeStatus ExportDmabuf(const XdnaBoHandle& bo, UniqueFd* out_dmabuf_fd) const;

 private:
  BridgeStatus QueryBoInfo(uint32_t gem_handle, uint64_t* out_xdna_addr,
                           uint64_t* out_map_offset, uint64_t* out_vaddr) const;

  BridgeSyscalls syscalls_;
  UniqueFd xdna_fd_;
};

// High-level RAII bridged zero-copy buffer shared between RDNA3.5 GPU and XDNA2 NPU.
struct BridgedApuBuffer {
  KfdBoHandle kfd_bo;
  XdnaBoHandle xdna_bo;
  UniqueFd dmabuf_fd;
  void* host_ptr = nullptr;
  size_t size = 0;
  bool used_unified_userptr = false;

  bool Valid() const { return kfd_bo.Valid() && xdna_bo.Valid(); }
};

// Zero-copy AMDKFD <-> AMDXDNA bridge orchestrator.
class DmabufBridge {
 public:
  DmabufBridge(const KfdDevice* kfd, const XdnaDevice* xdna);

  // Path 1 (Architecture A / B streaming ring): Register one unified anonymous
  // 2 MiB THP host buffer with BOTH KFD USERPTR and XDNA ubuf (1x physical RAM,
  // immune to Linux 7.3 00f877d561 dmabuf prefault bug).
  BridgeStatus BridgeUnifiedHostBuffer(void* host_ptr, size_t size,
                                       bool writable, bool map_to_gpu,
                                       BridgedApuBuffer* out_buf,
                                       bool skip_memlock_check = false) const;

  // Path 2 (KFD -> XDNA2 dmabuf): Export existing KFD BO via AMDKFD_IOC_EXPORT_DMABUF
  // and import into XDNA2 via DRM_IOCTL_AMDXDNA_CREATE_BO (va_tbl.dmabuf_fd).
  BridgeStatus BridgeKfdBoToXdna(const KfdBoHandle& kfd_bo,
                                 UniqueFd* out_dmabuf_fd,
                                 XdnaBoHandle* out_xdna_bo) const;

  // Path 3 (XDNA2 -> KFD dmabuf): Export XDNA2 SHMEM BO via PRIME_HANDLE_TO_FD
  // and import into KFD via AMDKFD_IOC_IMPORT_DMABUF.
  BridgeStatus BridgeXdnaBoToKfd(const XdnaBoHandle& xdna_bo,
                                 uint64_t kfd_va_addr, bool map_to_gpu,
                                 UniqueFd* out_dmabuf_fd,
                                 KfdBoHandle* out_kfd_bo) const;

 private:
  const KfdDevice* kfd_ = nullptr;
  const XdnaDevice* xdna_ = nullptr;
};

}  // namespace nc16

#endif  // NC16_RUNTIME_DMABUF_BRIDGE_H_
