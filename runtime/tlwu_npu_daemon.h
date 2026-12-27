// Copyright 2026 NemoChonk-16G Contributors
// FD-isolated CPU-only TLWU NPU drafter daemon scaffold (#1030, root cause of
// #1022's 3.18 GiB PyTorch drafter spike):
//
//   * Zero-PyTorch binary loader for models/dflash2-tlwu/dflash2_tlwu_q3.bin
//     (164.84 MiB, 424,834,304 params) via read-only mmap + a minimal JSON
//     directory parser. Target daemon RSS <= 205 MiB (15x smaller than the
//     3.18 GiB in-process PyTorch drafter).
//   * Lock-free memfd/shm + Linux futex IPC ring (TlwuShmRing) so the GPU
//     parent process is the ONLY process that ever opens /dev/kfd; the
//     drafter child never touches /dev/kfd or /dev/accel/accel0.
//   * Pluggable backend interface (ITlwuBackend): CpuStubBackend today for
//     CPU-only round-trip testing, clean hook for the upcoming
//     Xdna2LoomBackend.
//
// Binary layout (verified byte-exact against the real 172,857,976 B file):
//   [0, 8)              magic "DF2P0001"
//   [8, 12)             u32 le version = 1
//   [12, 20)            u64 le header (directory) length = 12,388
//   [20, 20 + dir_len)  JSON tensor directory: {"version", "quant_scheme",
//                       "ffn_dim", "config": {...}, "tensors": [...], "extra"}
//   [20 + dir_len, EOF) payload, 172,845,568 B. Tensor data_off/scale_off are
//                       relative to the payload start. q3_g64 tensors store
//                       ceil(numel * 3 / 8) bytes of 3-bit codes plus
//                       ceil(numel / 64) * 2 bytes of fp16 group scales;
//                       quant=0 tensors store numel * 2 raw bf16 bytes.
//
// IPC protocol (single request slot, seq-count futex words, x86-64 TSO):
//   parent: fill request fields -> __atomic_add_fetch(&req_seq, 1, RELEASE)
//           -> futex(Wake, &req_seq, 1)
//   daemon: futex(Wait, &req_seq, seen) -> on new seq: validate request, run
//           ITlwuBackend::Propose, fill response fields ->
//           __atomic_add_fetch(&resp_seq, 1, RELEASE) -> futex(Wake, &resp_seq, 1)
//   shutdown: parent sets shutdown_flag = 1, bumps req_seq, wakes; daemon
//           exits 0. PR_SET_PDEATHSIG(SIGTERM) in the child guarantees no
//           orphan daemons when the parent dies; the daemon refuses to start
//           if /dev/kfd or /dev/accel/* is already open in its fd table.

#ifndef NC16_RUNTIME_TLWU_NPU_DAEMON_H_
#define NC16_RUNTIME_TLWU_NPU_DAEMON_H_

#include <stddef.h>
#include <stdint.h>

#include <csignal>
#include <string>
#include <vector>

namespace nc16 {

// Set by the SIGTERM/SIGINT handler installed in tlwu_daemon_main.cc; the
// serve loop polls it (futex waits are bounded to 100 ms).
extern volatile sig_atomic_t g_tlwu_daemon_stop;

// ---------------------------------------------------------------------------
// Fixed protocol constants (mirrored exactly in engine/tlwu_daemon_client.py)
// ---------------------------------------------------------------------------

constexpr uint32_t kTlwuShmMagic = 0x544C5755u;  // "TLWU" little-endian
constexpr uint32_t kTlwuShmVersion = 1u;

constexpr uint32_t kTlwuHiddenDim = 3072u;  // d
constexpr uint32_t kTlwuFfnDim = 6144u;     // ffn
constexpr uint32_t kTlwuNumQueryHeads = 16u;
constexpr uint32_t kTlwuNumKvHeads = 2u;
constexpr uint32_t kTlwuNumLayers = 5u;
constexpr uint32_t kTlwuVocabSize = 262144u;

constexpr uint32_t kTlwuMaxTaps = 8u;
constexpr uint32_t kTlwuMaxCtxTokens = 4096u;
constexpr uint32_t kTlwuMaxDraftK = 16u;

// tap_hidden staging area sized for the worst case (f32):
// max_taps * hidden_dim * 4 B = 98,304 B.
constexpr uint32_t kTlwuTapAreaBytes = kTlwuMaxTaps * kTlwuHiddenDim * 4u;

constexpr uint32_t kTlwuStatusOk = 0u;
constexpr uint32_t kTlwuStatusBadRequest = 1u;
constexpr uint32_t kTlwuStatusBackendError = 2u;

constexpr uint32_t kTlwuTapDtypeBf16 = 0u;
constexpr uint32_t kTlwuTapDtypeF32 = 1u;

// Optional extended shm tail immediately following TlwuShmRing (offset 114,880):
// [16, 3072] BF16 final hidden states (98,304 B) written by Xdna2LoomBackend
// when the parent creates the shm object with size >= sizeof(TlwuShmRing) +
// kTlwuExtHiddenBytes. Backward-compatible with sizeof(TlwuShmRing) == 114,880.
constexpr uint32_t kTlwuExtHiddenBytes = kTlwuMaxDraftK * kTlwuHiddenDim * 2u;

// Exact #1030 expectations for models/dflash2-tlwu/dflash2_tlwu_q3.bin.
constexpr uint64_t kTlwuExpectedTotalBytes = 172857976ull;  // 20 + 12388 + 172845568
constexpr uint64_t kTlwuExpectedDirLen = 12388ull;
constexpr uint64_t kTlwuExpectedPayloadBytes = 172845568ull;
constexpr uint64_t kTlwuExpectedParams = 424834304ull;
constexpr uint32_t kTlwuExpectedTensors = 78u;

// ---------------------------------------------------------------------------
// Shared-memory IPC ring (parent <-> daemon). All control fields are 32-bit
// so the layout is identical for C++ and the stdlib Python client.
// ---------------------------------------------------------------------------

struct TlwuShmRing {
  uint32_t magic;                  // kTlwuShmMagic (parent writes pre-spawn)
  uint32_t version;                // kTlwuShmVersion
  volatile uint32_t req_seq;       // futex word, parent -> daemon
  volatile uint32_t resp_seq;      // futex word, daemon -> parent
  volatile uint32_t shutdown_flag;
  uint32_t status;                 // kTlwuStatus* (response)
  // Request fields (parent writes before bumping req_seq).
  uint32_t step_id;
  uint32_t n_taps;
  uint32_t n_ctx;
  uint32_t max_draft_k;
  uint32_t seed;
  uint32_t tap_dtype;              // kTlwuTapDtype*
  float temperature;
  // Response fields (daemon writes before bumping resp_seq).
  uint32_t latency_us;             // backend invocation latency
  uint32_t n_draft;
  uint32_t reserved0;
  int32_t draft_tokens[kTlwuMaxDraftK];
  float draft_conf[kTlwuMaxDraftK];
  // Request payload areas.
  uint32_t context_tokens[kTlwuMaxCtxTokens];
  uint8_t tap_hidden[kTlwuTapAreaBytes];  // bf16: n_taps*hidden*2 B; f32: *4 B
};

static_assert(offsetof(TlwuShmRing, req_seq) == 8, "tlwu shm layout drift");
static_assert(offsetof(TlwuShmRing, resp_seq) == 12, "tlwu shm layout drift");
static_assert(offsetof(TlwuShmRing, shutdown_flag) == 16, "tlwu shm layout drift");
static_assert(offsetof(TlwuShmRing, step_id) == 24, "tlwu shm layout drift");
static_assert(offsetof(TlwuShmRing, temperature) == 48, "tlwu shm layout drift");
static_assert(offsetof(TlwuShmRing, latency_us) == 52, "tlwu shm layout drift");
static_assert(offsetof(TlwuShmRing, draft_tokens) == 64, "tlwu shm layout drift");
static_assert(offsetof(TlwuShmRing, draft_conf) == 128, "tlwu shm layout drift");
static_assert(offsetof(TlwuShmRing, context_tokens) == 192, "tlwu shm layout drift");
static_assert(offsetof(TlwuShmRing, tap_hidden) == 16576, "tlwu shm layout drift");
static_assert(sizeof(TlwuShmRing) == 114880, "tlwu shm layout drift");

// ---------------------------------------------------------------------------
// Binary model loader (zero copy, read-only mmap, no PyTorch)
// ---------------------------------------------------------------------------

struct TlwuTensorInfo {
  std::string name;
  std::vector<int64_t> shape;
  uint32_t quant = 0;  // 0 = raw bf16; 3 = q3_g64 (3-bit codes + g64 fp16 scales)
  uint64_t numel = 0;
  uint64_t data_off = 0;
  uint64_t data_len = 0;
  uint64_t scale_off = 0;
  uint64_t scale_len = 0;
};

struct TlwuModelInfo {
  uint32_t version = 0;
  uint64_t dir_len = 0;
  uint64_t total_bytes = 0;
  uint64_t payload_bytes = 0;
  uint64_t payload_file_off = 0;  // 20 + dir_len
  uint64_t num_params = 0;
  std::string quant_scheme;
  uint32_t hidden_size = 0;
  uint32_t ffn_dim = 0;
  uint32_t num_layers = 0;
  uint32_t num_query_heads = 0;
  uint32_t num_kv_heads = 0;
  uint32_t head_dim = 0;
  uint32_t vocab_size = 0;
  std::vector<TlwuTensorInfo> tensors;
};

class TlwuModel {
 public:
  TlwuModel() = default;
  ~TlwuModel();
  TlwuModel(const TlwuModel&) = delete;
  TlwuModel& operator=(const TlwuModel&) = delete;

  // mmaps `path` read-only (zero copy) and validates the header + tensor
  // directory. With strict=true it additionally requires the exact #1030
  // expectations (magic, dir len, total/payload bytes, param count, tensor
  // count, d/ffn/heads/layers/vocab, and an exact gap-free tiling of the
  // payload by tensor data+scale ranges). Returns false and sets `err` on
  // any violation.
  bool Load(const std::string& path, bool strict, std::string* err);
  void Unload();

  // Forces every payload page resident (volatile byte load per 4 KiB page) so
  // the daemon's worst-case RSS can be measured against the <= 205 MiB budget.
  // Returns a rolling checksum of the sampled bytes.
  uint64_t TouchPayload();

  const TlwuModelInfo& info() const { return info_; }
  const uint8_t* payload() const { return payload_; }
  const TlwuTensorInfo* FindTensor(const std::string& name) const;
  const uint8_t* TensorData(const TlwuTensorInfo& t) const {
    return payload_ + t.data_off;
  }
  const uint8_t* TensorScales(const TlwuTensorInfo& t) const {
    return payload_ + t.scale_off;
  }

 private:
  int fd_ = -1;
  uint8_t* map_ = nullptr;
  uint64_t map_len_ = 0;
  const uint8_t* payload_ = nullptr;
  TlwuModelInfo info_;
};

// ---------------------------------------------------------------------------
// Pluggable drafter backend
// ---------------------------------------------------------------------------

struct TlwuRequestView {
  uint32_t step_id = 0;
  uint32_t n_taps = 0;
  uint32_t n_ctx = 0;
  uint32_t max_draft_k = 0;
  uint32_t seed = 0;
  float temperature = 0.0f;
  uint32_t tap_dtype = kTlwuTapDtypeBf16;
  uint32_t hidden_dim = kTlwuHiddenDim;
  uint32_t vocab_size = kTlwuVocabSize;
  const uint32_t* context_tokens = nullptr;  // n_ctx ids, points into shm
  const uint8_t* tap_hidden = nullptr;       // n_taps*hidden*(2|4) B, in shm
};

struct TlwuResponseView {
  uint32_t status = kTlwuStatusOk;
  uint32_t n_draft = 0;
  uint32_t latency_us = 0;
  int32_t* draft_tokens = nullptr;      // capacity kTlwuMaxDraftK, points into shm
  float* draft_conf = nullptr;          // capacity kTlwuMaxDraftK, points into shm
  uint16_t* out_hidden_bf16 = nullptr;  // optional [16, 3072] BF16 tail in shm
};

class ITlwuBackend {
 public:
  virtual ~ITlwuBackend() = default;
  virtual const char* name() const = 0;
  // Fills resp->draft_tokens/draft_conf (and resp->n_draft) for one request.
  // Returns true on success. Latency is measured by the daemon, not here.
  virtual bool Propose(const TlwuRequestView& req, TlwuResponseView* resp) = 0;
};

// Deterministic CPU round-trip stub (no NPU, no GPU): an xorshift64* stream
// keyed by (step_id, seed, context tokens, tap bytes). Stand-in for the
// upcoming Xdna2LoomBackend; lets the parent validate the full shm+futex IPC
// path 100% CPU-only. Same inputs always produce the same draft.
class CpuStubBackend : public ITlwuBackend {
 public:
  explicit CpuStubBackend(uint32_t vocab_size = kTlwuVocabSize)
      : vocab_size_(vocab_size ? vocab_size : kTlwuVocabSize) {}
  const char* name() const override { return "cpu_stub"; }
  bool Propose(const TlwuRequestView& req, TlwuResponseView* resp) override;

 private:
  uint32_t vocab_size_;
};

// ---------------------------------------------------------------------------
// Daemon serve loop over the shm ring
// ---------------------------------------------------------------------------

class TlwuDaemon {
 public:
  TlwuDaemon() = default;
  ~TlwuDaemon();
  TlwuDaemon(const TlwuDaemon&) = delete;
  TlwuDaemon& operator=(const TlwuDaemon&) = delete;

  // Maps an already-initialized TlwuShmRing (the parent wrote magic+version
  // before spawning). The fd/path must refer to a >= sizeof(TlwuShmRing)
  // shared mapping.
  bool AttachShmFd(int fd, std::string* err);
  bool AttachShmPath(const std::string& path, std::string* err);

  void SetBackend(ITlwuBackend* backend) { backend_ = backend; }  // not owned
  void RequestStop() { stop_requested_ = true; }

  // Serves until shutdown_flag, RequestStop(), or g_tlwu_daemon_stop
  // (SIGTERM/SIGINT). Returns the process exit code (0 = clean).
  int Run();

  uint64_t served_requests() const { return served_; }
  const TlwuShmRing* shm() const { return shm_; }

 private:
  bool MapShm(int fd, std::string* err);

  int shm_fd_ = -1;
  TlwuShmRing* shm_ = nullptr;
  size_t shm_len_ = 0;
  ITlwuBackend* backend_ = nullptr;
  volatile bool stop_requested_ = false;
  uint64_t served_ = 0;
};

// ---------------------------------------------------------------------------
// Linux helpers
// ---------------------------------------------------------------------------

// futex(2) wrappers on 32-bit words inside the shared ring. Wait uses a
// relative timeout (ms); returns 0 when woken, ETIMEDOUT/EINTR/EAGAIN else.
int TlwuFutexWait(volatile uint32_t* addr, uint32_t expected,
                  uint32_t timeout_ms);
int TlwuFutexWake(volatile uint32_t* addr, int wake_count);

// Scans /proc/self/fd and returns true if any open fd targets /dev/kfd or
// (when allow_accel == false) /dev/accel/*. /dev/kfd is ALWAYS forbidden in
// the drafter daemon. `detail` receives the offending target when true.
bool TlwuForbiddenDeviceFdOpen(std::string* detail, bool allow_accel = false);

}  // namespace nc16

#endif  // NC16_RUNTIME_TLWU_NPU_DAEMON_H_
