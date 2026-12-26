// Copyright 2026 NemoChonk-16G Contributors
// Entry point of the FD-isolated CPU-only TLWU NPU drafter daemon (#1030).
//
// The daemon is spawned by the GPU parent (engine/tlwu_daemon_client.py)
// with a memfd/shm ring passed via --shm-fd (or --shm-path). It loads
// models/dflash2-tlwu/dflash2_tlwu_q3.bin with zero PyTorch, never opens
// /dev/kfd or /dev/accel/accel0 (it refuses to start if such an fd is
// already present), arms PR_SET_PDEATHSIG(SIGTERM) so a parent crash can
// never leak an orphan daemon, and serves shm+futex propose() requests
// until shutdown_flag / SIGTERM / SIGINT.
//
// Usage:
//   nc16_tlwu_daemon --model PATH [--shm-fd N | --shm-path P]
//                    [--touch-payload] [--no-strict]
//
// Stdout protocol (line based, flushed):
//   TLWU_DAEMON_READY pid=.. params=.. tensors=.. payload_bytes=.. ...
//   TLWU_DAEMON_BYE rc=.. served=.. vmhwm_kib=..

#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/types.h>
#include <unistd.h>

#include <string>

#include "tlwu_npu_daemon.h"

namespace {

void OnStopSignal(int) { nc16::g_tlwu_daemon_stop = 1; }

void InstallStopHandlers() {
  struct sigaction sa;
  memset(&sa, 0, sizeof(sa));
  sa.sa_handler = OnStopSignal;
  sigemptyset(&sa.sa_mask);
  sa.sa_flags = 0;  // no SA_RESTART: futex waits return EINTR and re-check
  sigaction(SIGTERM, &sa, nullptr);
  sigaction(SIGINT, &sa, nullptr);
  signal(SIGPIPE, SIG_IGN);  // parent may vanish; writes then fail silently
}

uint64_t ReadSelfVmHwmKiB() {
  FILE* f = fopen("/proc/self/status", "r");
  if (!f) return 0;
  char line[256];
  uint64_t kib = 0;
  while (fgets(line, sizeof(line), f)) {
    if (strncmp(line, "VmHWM:", 6) == 0) {
      kib = strtoull(line + 6, nullptr, 10);
      break;
    }
  }
  fclose(f);
  return kib;
}

int Usage(const char* argv0) {
  fprintf(stderr,
          "usage: %s --model PATH [--shm-fd N | --shm-path P] "
          "[--touch-payload] [--no-strict]\n",
          argv0);
  return 2;
}

}  // namespace

int main(int argc, char** argv) {
  // CPU-only redline: make sure no GPU/NPU runtime can ever initialize in
  // this process even if a future backend links one by mistake.
  setenv("HIP_VISIBLE_DEVICES", "", 1);
  setenv("ROCR_VISIBLE_DEVICES", "", 1);
  setenv("OMP_NUM_THREADS", "1", 0);

  std::string model_path;
  std::string shm_path;
  int shm_fd = -1;
  bool touch_payload = false;
  bool strict = true;

  for (int i = 1; i < argc; ++i) {
    const char* a = argv[i];
    if (strcmp(a, "--model") == 0 && i + 1 < argc) {
      model_path = argv[++i];
    } else if (strcmp(a, "--shm-fd") == 0 && i + 1 < argc) {
      shm_fd = atoi(argv[++i]);
    } else if (strcmp(a, "--shm-path") == 0 && i + 1 < argc) {
      shm_path = argv[++i];
    } else if (strcmp(a, "--touch-payload") == 0) {
      touch_payload = true;
    } else if (strcmp(a, "--no-strict") == 0) {
      strict = false;
    } else if (strcmp(a, "--help") == 0) {
      return Usage(argv[0]);
    } else {
      return Usage(argv[0]);
    }
  }
  if (model_path.empty() || (shm_fd < 0 && shm_path.empty())) {
    return Usage(argv[0]);
  }

  // Arm PDEATHSIG before anything else; close the classic race where the
  // parent dies between fork and prctl by re-checking getppid().
  const pid_t ppid_before = getppid();
  if (prctl(PR_SET_PDEATHSIG, SIGTERM) != 0) {
    fprintf(stderr, "FATAL: prctl(PR_SET_PDEATHSIG) failed: %s\n",
            strerror(errno));
    return 3;
  }
  if (getppid() != ppid_before) return 0;  // parent already gone

  InstallStopHandlers();

  // FD hygiene (#1030): the drafter child must never hold GPU/NPU device fds.
  std::string bad_fd;
  if (nc16::TlwuForbiddenDeviceFdOpen(&bad_fd)) {
    fprintf(stderr, "FATAL: forbidden device fd open in daemon: %s\n",
            bad_fd.c_str());
    return 3;
  }

  nc16::TlwuModel model;
  std::string err;
  if (!model.Load(model_path, strict, &err)) {
    fprintf(stderr, "FATAL: model load failed: %s\n", err.c_str());
    return 4;
  }
  uint64_t touch_checksum = 0;
  if (touch_payload) touch_checksum = model.TouchPayload();

  nc16::TlwuDaemon daemon;
  if (shm_fd >= 0) {
    if (!daemon.AttachShmFd(shm_fd, &err)) {
      fprintf(stderr, "FATAL: shm attach failed: %s\n", err.c_str());
      return 5;
    }
  } else {
    if (!daemon.AttachShmPath(shm_path, &err)) {
      fprintf(stderr, "FATAL: shm attach failed: %s\n", err.c_str());
      return 5;
    }
  }

  nc16::CpuStubBackend backend(model.info().vocab_size);
  daemon.SetBackend(&backend);

  // Re-verify FD hygiene after all opens (model mmap, shm map): still clean.
  if (nc16::TlwuForbiddenDeviceFdOpen(&bad_fd)) {
    fprintf(stderr, "FATAL: forbidden device fd open at ready: %s\n",
            bad_fd.c_str());
    return 3;
  }

  const nc16::TlwuModelInfo& info = model.info();
  printf("TLWU_DAEMON_READY pid=%d params=%llu tensors=%zu payload_bytes=%llu "
         "dir_len=%llu total_bytes=%llu hidden=%u ffn=%u q_heads=%u kv_heads=%u "
         "layers=%u vocab=%u quant_scheme=%s kfd_open=0 accel_open=0 backend=%s "
         "shm_bytes=%zu touch_payload=%d touch_checksum=%llu\n",
         (int)getpid(), (unsigned long long)info.num_params,
         info.tensors.size(), (unsigned long long)info.payload_bytes,
         (unsigned long long)info.dir_len,
         (unsigned long long)info.total_bytes, info.hidden_size, info.ffn_dim,
         info.num_query_heads, info.num_kv_heads, info.num_layers,
         info.vocab_size, info.quant_scheme.c_str(), backend.name(),
         sizeof(nc16::TlwuShmRing), (int)touch_payload,
         (unsigned long long)touch_checksum);
  fflush(stdout);

  const int rc = daemon.Run();

  printf("TLWU_DAEMON_BYE rc=%d served=%llu vmhwm_kib=%llu\n", rc,
         (unsigned long long)daemon.served_requests(),
         (unsigned long long)ReadSelfVmHwmKiB());
  fflush(stdout);
  return rc;
}
