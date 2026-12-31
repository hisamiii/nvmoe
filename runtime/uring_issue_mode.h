#pragma once
// Multi-threaded issuer support for io_uring ring setup.
//
// IORING_SETUP_SINGLE_ISSUER makes the kernel refuse io_uring_enter submits
// from any task other than the ring creator (-EEXIST). every nc16 ring was
// built for single-threaded use (benches drive the engine from one thread),
// but the OpenAI serve stack runs generate_stream on threadinghttpserver
// worker threads, so rings created during engine init reject their submits.
//
// set NC16_URING_MULTI_ISSUER=1 before engine init to strip the issuer and
// taskrun setup flags at every ring setup site; rings then use plain
// event-driven io_uring, which is safe to submit from any thread.
// single-threaded benches leave the variable unset and keep the proven
// SINGLE_ISSUER fast paths bit-for-bit.
#include <cstdlib>
#include <liburing.h>

namespace nc16 {

inline bool uring_multi_issuer() {
  const char* e = std::getenv("NC16_URING_MULTI_ISSUER");
  return e != nullptr &&
         (e[0] == '1' || e[0] == 'y' || e[0] == 'Y' || e[0] == 't' || e[0] == 'T');
}

// strip flags that pin the ring to its creator task (multi-issuer mode only).
inline uint32_t uring_setup_flags(uint32_t flags) {
  if (!uring_multi_issuer()) return flags;
#ifdef IORING_SETUP_SINGLE_ISSUER
  flags &= ~static_cast<uint32_t>(IORING_SETUP_SINGLE_ISSUER);
#endif
#ifdef IORING_SETUP_DEFER_TASKRUN
  flags &= ~static_cast<uint32_t>(IORING_SETUP_DEFER_TASKRUN);
#endif
#ifdef IORING_SETUP_COOP_TASKRUN
  flags &= ~static_cast<uint32_t>(IORING_SETUP_COOP_TASKRUN);
#endif
#ifdef IORING_SETUP_TASKRUN_FLAG
  flags &= ~static_cast<uint32_t>(IORING_SETUP_TASKRUN_FLAG);
#endif
  return flags;
}

}  // namespace nc16
