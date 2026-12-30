cmake_minimum_required(VERSION 3.20)
project(nc16_runtime LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(NC16_WITH_LOOM_HEADERS "Enable hrx-loom 0.3.0 header integration" OFF)
set(LOOM_ROOT "/home/q/Development/Scratch/loom-0.3/hrx-system" CACHE PATH "Path to hrx-system root")

find_package(Threads REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(LIBURING REQUIRED IMPORTED_TARGET liburing)
pkg_check_modules(LIBLZ4 REQUIRED IMPORTED_TARGET liblz4)
pkg_check_modules(LIBZSTD REQUIRED IMPORTED_TARGET libzstd)

add_library(nc16_runtime STATIC
  uring_provider.cc
  rls_cache.cc
  hopt_cache.cc
  topic_horizon.cc
  swarm_batch_sched.cc
  dsa_exact_prune.cc
  ssd_kv_pager.cc
  prefix_ckpt.cc
  ready_first_moe.cc
  mode_pool.cc
  nc16_v6_loader.cc
  packed_slab_arena.cc
)

target_include_directories(nc16_runtime PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/../include
)

target_compile_options(nc16_runtime PRIVATE
  -O3
  -march=native
  -Wall
  -Wextra
  -Wpedantic
  -fno-omit-frame-pointer
)

target_link_libraries(nc16_runtime PUBLIC
  PkgConfig::LIBURING
  Threads::Threads
)

if(NC16_WITH_LOOM_HEADERS)
  target_compile_definitions(nc16_runtime PUBLIC NC16_WITH_LOOM_HEADERS=1)
  target_include_directories(nc16_runtime SYSTEM PUBLIC
    ${LOOM_ROOT}/runtime/src
    ${LOOM_ROOT}/../build/runtime/src
  )
endif()

# Shared library for Python ctypes parity harness & E2E engine
add_library(nc16_runtime_c SHARED
  uring_provider.cc
  rls_cache.cc
  hopt_cache.cc
  topic_horizon.cc
  dsa_exact_prune.cc
  ssd_kv_pager.cc
  prefix_ckpt.cc
  k1_repack.cc
  ready_first_moe.cc
  mode_pool.cc
  nc16_c_api.cc
  packed_slab_arena.cc
)
target_include_directories(nc16_runtime_c PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/../include
)
target_compile_options(nc16_runtime_c PRIVATE -O3 -march=native -Wall -Wextra)
target_link_libraries(nc16_runtime_c PUBLIC PkgConfig::LIBURING Threads::Threads)

# Zero-duplicate progressive Penumbra lm_head codec (#896)
add_library(nc16_penumbra_lmhead SHARED
  penumbra_lmhead.cc
)
target_include_directories(nc16_penumbra_lmhead PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/../include
)
target_compile_options(nc16_penumbra_lmhead PRIVATE -O3 -march=native -Wall -Wextra)
target_link_libraries(nc16_penumbra_lmhead PUBLIC Threads::Threads m)

# Zero-weight SuffixDecoding trie + Radix prefix cache (#878) + 2-level GDP Ring Buffer
add_library(nc16_suffix_radix SHARED
  suffix_trie.cc
  radix_prefix.cc
  gdp_ring.cc
  gdp_tree_wy.cc
)
set_source_files_properties(gdp_ring.cc PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
set_source_files_properties(gdp_tree_wy.cc PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
target_include_directories(nc16_suffix_radix PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/../include
)
target_compile_options(nc16_suffix_radix PRIVATE -O3 -march=native -Wall -Wextra -Wpedantic)
target_link_libraries(nc16_suffix_radix PUBLIC PkgConfig::LIBURING PkgConfig::LIBLZ4 PkgConfig::LIBZSTD Threads::Threads m)

# OmniSuffix-2026 zero-weight successor to SuffixDecoding
add_library(nc16_omni_suffix SHARED
  omni_suffix.cc
  suffix_trie.cc
)
target_include_directories(nc16_omni_suffix PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/../include
)
target_compile_options(nc16_omni_suffix PRIVATE -O3 -march=native -Wall -Wextra -Wpedantic)
target_link_libraries(nc16_omni_suffix PUBLIC Threads::Threads m)

# PEARL async NPU-draft / GPU-verify orchestrator
add_library(nc16_pearl_dflash SHARED
  pearl_dflash.cc
  suffix_trie.cc
)
target_include_directories(nc16_pearl_dflash PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/../include
)
target_compile_options(nc16_pearl_dflash PRIVATE -O3 -march=native -Wall -Wextra -Wpedantic)
target_link_libraries(nc16_pearl_dflash PUBLIC Threads::Threads m)

# Unified Minmaxed Speculative Drafting Engine (OmniSuffix-2026 + 232 MiB DFlash2 +
# PEARL async + NVMe-Sequoia micro-tree + SpecFit + GdpSpecRing + DsaKvRollback)
add_library(nc16_draft_minmax SHARED
  draft_minmax.cc
  spec2026.cc
  omni_suffix.cc
  pearl_dflash.cc
  suffix_trie.cc
  radix_prefix.cc
  gdp_ring.cc
)
set_source_files_properties(gdp_ring.cc draft_minmax.cc spec2026.cc PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
target_include_directories(nc16_draft_minmax PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/../include
)
target_compile_options(nc16_draft_minmax PRIVATE -O3 -march=native -Wall -Wextra -Wpedantic)
target_link_libraries(nc16_draft_minmax PUBLIC PkgConfig::LIBURING PkgConfig::LIBLZ4 PkgConfig::LIBZSTD Threads::Threads m)

# Bit-exact WarmPrefillEngine (FP32 RadixPrefix + DSA KV + Dual-EMA pinner + zero-bubble io_uring, #886)
add_library(nc16_warm_prefill SHARED
  warm_prefill_engine.cc
  radix_prefix.cc
  npu_prefill_stream.cc
  rls_cache.cc
  hopt_cache.cc
  topic_horizon.cc
)
target_include_directories(nc16_warm_prefill PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/../include
)
target_compile_options(nc16_warm_prefill PRIVATE -O3 -march=native -ffp-contract=off -Wall -Wextra)
target_link_libraries(nc16_warm_prefill PUBLIC PkgConfig::LIBURING PkgConfig::LIBLZ4 PkgConfig::LIBZSTD Threads::Threads m)

# Multi-threaded C++20 O_DIRECT v3 & v5 (MXFP4_QUAD8 + BF16_SHIFT_K2) -> AIE2P bfp16ebs8/16 repacker
add_library(nc16_npu_repack SHARED
  npu_repack_mt.cc
  uring_provider.cc
  ${CMAKE_CURRENT_SOURCE_DIR}/../packer/tans_codec.c
)
set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/../packer/tans_codec.c PROPERTIES LANGUAGE C)
target_include_directories(nc16_npu_repack PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/../include
  ${CMAKE_CURRENT_SOURCE_DIR}/../packer
)
target_compile_options(nc16_npu_repack PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-O3 -march=native -Wall -Wextra>
  $<$<COMPILE_LANGUAGE:C>:-O3 -march=native -Wall -Wextra -std=c11 -D_POSIX_C_SOURCE=200809L>
)
target_link_libraries(nc16_npu_repack PUBLIC PkgConfig::LIBURING Threads::Threads m)

# Multi-threaded C++20 v7.nc16 decoder, AIE2P bfp16ebs8/16 repacker, bounded-ring
# overlapped MoE NPU runner, and exact FP32 GDP/DSA tail helpers (#1085).
# Strictly FD-isolated: never links or opens /dev/kfd or /dev/accel/accel0.
add_library(nc16_v7_npu_repack SHARED
  nc16_v7_npu_repack.cc
  ${CMAKE_CURRENT_SOURCE_DIR}/../packer/tans_codec.c
  ${CMAKE_CURRENT_SOURCE_DIR}/../packer/shannon_fast_codec.c
  ${CMAKE_CURRENT_SOURCE_DIR}/../packer/dense_w2_zskip_codec.c
)
set_source_files_properties(
  ${CMAKE_CURRENT_SOURCE_DIR}/../packer/tans_codec.c
  ${CMAKE_CURRENT_SOURCE_DIR}/../packer/shannon_fast_codec.c
  ${CMAKE_CURRENT_SOURCE_DIR}/../packer/dense_w2_zskip_codec.c
  PROPERTIES LANGUAGE C
)
target_include_directories(nc16_v7_npu_repack PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/../include
  ${CMAKE_CURRENT_SOURCE_DIR}/../packer
)
target_compile_options(nc16_v7_npu_repack PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-O3 -march=native -Wall -Wextra>
  $<$<COMPILE_LANGUAGE:C>:-O3 -march=native -Wall -Wextra -std=c11 -D_POSIX_C_SOURCE=200809L>
)
target_link_libraries(nc16_v7_npu_repack PUBLIC Threads::Threads dl m uring)

# Pure hrx-loom 0.3.0 (iree_hal + libamdf) GPU HAL shared library (rdna://0?completion_spin_ns=0)
option(NC16_BUILD_LOOM_HAL "Build pure hrx-loom 0.3.0 gfx1151 GPU HAL bridge" ON)
set(LOOM_BUILD_DIR "/home/q/Development/Scratch/loom-0.3/build" CACHE PATH "Path to loom-0.3 build dir")

if(NC16_BUILD_LOOM_HAL AND EXISTS "${LOOM_BUILD_DIR}/libamdf/libamdf_static.a")
  add_library(nc16_loom_hal SHARED
    loom_gpu_hal.cc
  )
  target_include_directories(nc16_loom_hal PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${LOOM_ROOT}/runtime/src
    ${LOOM_ROOT}/loom/src
    ${LOOM_ROOT}/libamdf/include
    ${LOOM_BUILD_DIR}/runtime/src
    ${LOOM_BUILD_DIR}/loom/src
  )
  target_compile_definitions(nc16_loom_hal PRIVATE
    IREE_ALLOCATOR_SYSTEM_CTL=iree_allocator_libc_ctl
  )
  target_compile_options(nc16_loom_hal PRIVATE -O3 -march=native -Wall -Wextra -Wno-missing-field-initializers)

  file(GLOB_RECURSE LOOM_HAL_ARCHIVES
    "${LOOM_BUILD_DIR}/runtime/src/iree/hal/*.a"
    "${LOOM_BUILD_DIR}/runtime/src/iree/async/*.a"
    "${LOOM_BUILD_DIR}/runtime/src/iree/base/*.a"
    "${LOOM_BUILD_DIR}/runtime/src/iree/io/*.a"
    "${LOOM_BUILD_DIR}/runtime/src/iree/tooling/libiree_tooling_device*.a"
    "${LOOM_BUILD_DIR}/loom/src/loom/tooling/execution/hal/libloom_tooling_execution_hal_runtime.a"
  )
  # Exclude duplicate driver registries and test/mock/cts archives
  list(FILTER LOOM_HAL_ARCHIVES EXCLUDE REGEX "(test|cts|mock|benchmark|empty_external_driver_registry|empty_pdi)")
  list(APPEND LOOM_HAL_ARCHIVES
    "${LOOM_BUILD_DIR}/runtime/src/iree/hal/driver/libiree_hal_driver_empty_external_driver_registry.a"
    "${LOOM_BUILD_DIR}/runtime/src/iree/hal/driver/amd/xdna/image/aie2p/libiree_hal_driver_amd_xdna_image_aie2p_empty_pdi.a"
    "${LOOM_BUILD_DIR}/runtime/src/iree/schemas/libiree_schemas_xdna_executable.a"
    "${LOOM_BUILD_DIR}/runtime/src/iree/task/libiree_task_api.a"
    "${LOOM_BUILD_DIR}/runtime/src/iree/task/libiree_task_task.a"
    "${LOOM_BUILD_DIR}/libamdf/libamdf_static.a"
  )

  target_link_libraries(nc16_loom_hal PRIVATE
    "-Wl,--start-group"
    ${LOOM_HAL_ARCHIVES}
    "-Wl,--end-group"
    Threads::Threads
    dl
    rt
    m
  )

  # Full C++ 72-sublayer decode token step (zero-copy io_uring + GPU overlap + lm_head_cs + SHK2_4W)
  # Modular split of the former monolithic nc16_decode_step.cc into cohesive TUs
  # sharing the internal header nc16_decode_internal.h (DecodeContext layout bit-exact).
  add_library(nc16_decode SHARED
    nc16_decode_core.cc
    nc16_k1_fast.cc
    nc16_v6_moe.cc
    nc16_v6_dense.cc
    nc16_v7_wide.cc
    nc16_gdp_dsa.cc
    nc16_block_record.cc
    nc16_verify_k.cc
    nc16_penumbra.cc
    nc16_probe.cc
    k1_repack.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/../packer/tans_codec.c
    ${CMAKE_CURRENT_SOURCE_DIR}/../packer/shannon_fast_codec.c
  )
  set_source_files_properties(
    ${CMAKE_CURRENT_SOURCE_DIR}/../packer/tans_codec.c
    ${CMAKE_CURRENT_SOURCE_DIR}/../packer/shannon_fast_codec.c
    PROPERTIES LANGUAGE C
  )
  target_include_directories(nc16_decode PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_CURRENT_SOURCE_DIR}/../packer
  )
  target_compile_options(nc16_decode PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -march=native -Wall -Wextra -Wno-missing-field-initializers>
    $<$<COMPILE_LANGUAGE:C>:-O3 -march=native -Wall -Wextra -std=c11 -D_POSIX_C_SOURCE=200809L>
  )
  set_target_properties(nc16_decode PROPERTIES
    BUILD_RPATH "$ORIGIN"
    INSTALL_RPATH "$ORIGIN"
  )
  target_link_libraries(nc16_decode PRIVATE
    nc16_runtime_c
    nc16_loom_hal
    nc16_penumbra_lmhead
    nc16_draft_minmax
    Threads::Threads
    m
  )
endif()

# Pure hrx-loom (loom-main iree_hal + libamdf) in-process XDNA2 NPU HAL bridge (xdna://0?columns=8)
option(NC16_BUILD_XDNA_HAL "Build pure hrx-loom loom-main XDNA2 NPU HAL bridge" ON)
set(LOOM_MAIN_ROOT "/home/q/Development/Scratch/loom-main/hrx-system" CACHE PATH "Path to loom-main hrx-system root")
set(LOOM_MAIN_BUILD_DIR "/home/q/Development/Scratch/loom-main/build" CACHE PATH "Path to loom-main build dir")

if(NC16_BUILD_XDNA_HAL AND EXISTS "${LOOM_MAIN_BUILD_DIR}/libamdf/libamdf_static.a")
  add_library(nc16_xdna_hal SHARED
    loom_npu_hal.cc
    dmabuf_bridge.cc
  )
  target_include_directories(nc16_xdna_hal PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${LOOM_MAIN_ROOT}/runtime/src
    ${LOOM_MAIN_ROOT}/loom/src
    ${LOOM_MAIN_ROOT}/libamdf/include
    ${LOOM_MAIN_BUILD_DIR}/runtime/src
    ${LOOM_MAIN_BUILD_DIR}/loom/src
  )
  target_compile_definitions(nc16_xdna_hal PRIVATE
    IREE_ALLOCATOR_SYSTEM_CTL=iree_allocator_libc_ctl
  )
  target_compile_options(nc16_xdna_hal PRIVATE -O3 -march=native -Wall -Wextra -Wno-missing-field-initializers)

  file(GLOB_RECURSE LOOM_MAIN_HAL_ARCHIVES
    "${LOOM_MAIN_BUILD_DIR}/runtime/src/iree/hal/*.a"
    "${LOOM_MAIN_BUILD_DIR}/runtime/src/iree/async/*.a"
    "${LOOM_MAIN_BUILD_DIR}/runtime/src/iree/base/*.a"
    "${LOOM_MAIN_BUILD_DIR}/runtime/src/iree/io/*.a"
    "${LOOM_MAIN_BUILD_DIR}/runtime/src/iree/tooling/libiree_tooling_device*.a"
    "${LOOM_MAIN_BUILD_DIR}/loom/src/loom/tooling/execution/hal/libloom_tooling_execution_hal_runtime.a"
  )
  list(FILTER LOOM_MAIN_HAL_ARCHIVES EXCLUDE REGEX "(test|cts|mock|benchmark|empty_external_driver_registry|empty_pdi)")
  list(APPEND LOOM_MAIN_HAL_ARCHIVES
    "${LOOM_MAIN_BUILD_DIR}/runtime/src/iree/hal/driver/libiree_hal_driver_empty_external_driver_registry.a"
    "${LOOM_MAIN_BUILD_DIR}/runtime/src/iree/hal/driver/amd/xdna/image/aie2p/libiree_hal_driver_amd_xdna_image_aie2p_empty_pdi.a"
    "${LOOM_MAIN_BUILD_DIR}/runtime/src/iree/schemas/libiree_schemas_xdna_executable.a"
    "${LOOM_MAIN_BUILD_DIR}/runtime/src/iree/task/libiree_task_api.a"
    "${LOOM_MAIN_BUILD_DIR}/runtime/src/iree/task/libiree_task_task.a"
    "${LOOM_MAIN_BUILD_DIR}/libamdf/libamdf_static.a"
  )

  # #1005 continuation dispatch: wrap the two XDNA executable-prepare entry
  # points so multi-invocation HRX array_program kernels (4-row cascade dense)
  # can skip tile-program setup on back-to-back identical invocations.
  target_link_options(nc16_xdna_hal PRIVATE
    "-Wl,--wrap=iree_hal_amd_xdna_executable_storage_query_invocation"
    "-Wl,--wrap=iree_hal_amd_xdna_function_prepare"
  )

  target_link_libraries(nc16_xdna_hal PRIVATE
    "-Wl,--start-group"
    ${LOOM_MAIN_HAL_ARCHIVES}
    "-Wl,--end-group"
    PkgConfig::LIBURING
    Threads::Threads
    dl
    rt
    m
  )

  # Zero-CPU-Repack pure AIE2P NPU prefill ring with native v5 + v6 .nc16 reader
  # (v6 TOC / SHK2_4W / DWZ-48 / HUF_PAIR / E8M0_SC8 metadata + #1011 cold_active
  # cascade gate). Links the in-process XDNA2 HAL for the live dispatch paths;
  # the nc16_zcpu_probe_* / nc16_zcpu_expert_extent / nc16_zcpu_cold_active entry
  # points are CPU-only and never open /dev/accel/accel0 or /dev/kfd.
  add_library(nc16_zero_cpu_npu SHARED
    npu_zero_cpu_ring.cc
  )
  target_include_directories(nc16_zero_cpu_npu PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
  )
  target_compile_options(nc16_zero_cpu_npu PRIVATE
    -O3 -march=native -Wall -Wextra -Wno-missing-field-initializers
  )
  set_target_properties(nc16_zero_cpu_npu PROPERTIES
    BUILD_RPATH "$ORIGIN"
    INSTALL_RPATH "$ORIGIN"
  )
  target_link_libraries(nc16_zero_cpu_npu PRIVATE
    nc16_xdna_hal
    PkgConfig::LIBURING
    Threads::Threads
    m
  )
endif()

# Zero-CPU Activation/Aux/GDP/DSA/MoE-Act real v7.nc16 forward graph executor
# (0 device FDs opened offline; dynamically loads libnc16_xdna_hal.so only in
# live FD-isolated NPU child; 0 getenv flags, 0 silent CPU fallbacks).
add_library(nc16_zero_cpu_fwd SHARED
  npu_zero_cpu_fwd.cc
)
target_include_directories(nc16_zero_cpu_fwd PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/../include
)
target_compile_options(nc16_zero_cpu_fwd PRIVATE
  -O3 -march=native -Wall -Wextra -Werror
)
target_link_libraries(nc16_zero_cpu_fwd PRIVATE
  dl
  Threads::Threads
  PkgConfig::LIBURING
)

# C++ unit + O_DIRECT throughput + RSS test binaries
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../tests/test_uring_rls.cc")
  add_executable(test_uring_rls
    ${CMAKE_CURRENT_SOURCE_DIR}/../tests/test_uring_rls.cc
  )
  target_compile_options(test_uring_rls PRIVATE -O3 -march=native -Wall -Wextra)
  target_link_libraries(test_uring_rls PRIVATE nc16_runtime)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../tests/test_swarm_batch_sched.cc")
  add_executable(test_swarm_batch_sched
    ${CMAKE_CURRENT_SOURCE_DIR}/../tests/test_swarm_batch_sched.cc
  )
  target_compile_options(test_swarm_batch_sched PRIVATE -O3 -march=native -Wall -Wextra)
  target_link_libraries(test_swarm_batch_sched PRIVATE nc16_runtime)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../tests/test_belady_hacks.cc")
  add_executable(test_belady_hacks
    ${CMAKE_CURRENT_SOURCE_DIR}/../tests/test_belady_hacks.cc
  )
  target_compile_options(test_belady_hacks PRIVATE -O3 -march=native -Wall -Wextra)
  target_link_libraries(test_belady_hacks PRIVATE nc16_runtime)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../tests/test_eviction_guidance.cc")
  add_executable(test_eviction_guidance
    ${CMAKE_CURRENT_SOURCE_DIR}/../tests/test_eviction_guidance.cc
  )
  target_compile_options(test_eviction_guidance PRIVATE -O3 -march=native -Wall -Wextra -UNDEBUG)
  target_link_libraries(test_eviction_guidance PRIVATE nc16_runtime)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../tests/test_nvme_mask.cc")
  add_executable(test_nvme_mask
    ${CMAKE_CURRENT_SOURCE_DIR}/../tests/test_nvme_mask.cc
  )
  target_compile_options(test_nvme_mask PRIVATE -O3 -march=native -Wall -Wextra -UNDEBUG)
  target_link_libraries(test_nvme_mask PRIVATE nc16_runtime)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../tests/bench_nvme_mask_replay.cc")
  add_executable(bench_nvme_mask_replay
    ${CMAKE_CURRENT_SOURCE_DIR}/../tests/bench_nvme_mask_replay.cc
  )
  target_compile_options(bench_nvme_mask_replay PRIVATE -O3 -march=native -Wall -Wextra)
  target_link_libraries(bench_nvme_mask_replay PRIVATE nc16_runtime)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../tests/test_topic_horizon.cc")
  add_executable(test_topic_horizon
    ${CMAKE_CURRENT_SOURCE_DIR}/../tests/test_topic_horizon.cc
  )
  target_compile_options(test_topic_horizon PRIVATE -O3 -march=native -Wall -Wextra)
  target_link_libraries(test_topic_horizon PRIVATE nc16_runtime)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../tests/bench_hopt_replay.cc")
  add_executable(bench_hopt_replay
    ${CMAKE_CURRENT_SOURCE_DIR}/../tests/bench_hopt_replay.cc
  )
  target_compile_options(bench_hopt_replay PRIVATE -O3 -march=native -Wall -Wextra)
  target_link_libraries(bench_hopt_replay PRIVATE nc16_runtime)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../tests/bench_decode_ssd_overlap.cc")
  add_executable(bench_decode_ssd_overlap
    ${CMAKE_CURRENT_SOURCE_DIR}/../tests/bench_decode_ssd_overlap.cc
  )
  target_compile_options(bench_decode_ssd_overlap PRIVATE -O3 -march=native -Wall -Wextra)
  target_link_libraries(bench_decode_ssd_overlap PRIVATE nc16_runtime)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../tests/test_ready_first_moe.cc")
  add_executable(test_ready_first_moe
    ${CMAKE_CURRENT_SOURCE_DIR}/../tests/test_ready_first_moe.cc
  )
  target_compile_options(test_ready_first_moe PRIVATE -O3 -march=native -ffp-contract=off -Wall -Wextra)
  target_link_libraries(test_ready_first_moe PRIVATE nc16_runtime)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../tests/bench_ready_first_moe.cc")
  add_executable(bench_ready_first_moe
    ${CMAKE_CURRENT_SOURCE_DIR}/../tests/bench_ready_first_moe.cc
  )
  target_compile_options(bench_ready_first_moe PRIVATE -O3 -march=native -ffp-contract=off -Wall -Wextra)
  target_link_libraries(bench_ready_first_moe PRIVATE nc16_runtime)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../tests/test_penumbra_lmhead.cc")
  add_executable(test_penumbra_lmhead
    ${CMAKE_CURRENT_SOURCE_DIR}/../tests/test_penumbra_lmhead.cc
  )
  target_include_directories(test_penumbra_lmhead PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
  )
  target_compile_options(test_penumbra_lmhead PRIVATE -O3 -march=native -Wall -Wextra)
  target_link_libraries(test_penumbra_lmhead PRIVATE nc16_penumbra_lmhead Threads::Threads m)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../tests/test_suffix_radix.cc")
  add_executable(test_suffix_radix
    ${CMAKE_CURRENT_SOURCE_DIR}/../tests/test_suffix_radix.cc
  )
  target_include_directories(test_suffix_radix PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
  )
  target_compile_options(test_suffix_radix PRIVATE -O3 -march=native -Wall -Wextra -Wpedantic)
  target_link_libraries(test_suffix_radix PRIVATE nc16_suffix_radix PkgConfig::LIBURING PkgConfig::LIBLZ4 PkgConfig::LIBZSTD Threads::Threads m)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../tests/test_warm_prefill_minmax.cc")
  add_executable(test_warm_prefill_minmax
    ${CMAKE_CURRENT_SOURCE_DIR}/../tests/test_warm_prefill_minmax.cc
  )
  target_include_directories(test_warm_prefill_minmax PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
  )
  target_compile_options(test_warm_prefill_minmax PRIVATE -O3 -march=native -ffp-contract=off -Wall -Wextra)
  target_link_libraries(test_warm_prefill_minmax PRIVATE nc16_warm_prefill PkgConfig::LIBURING Threads::Threads m)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../tests/test_radix_prefill_floor.cc")
  add_executable(test_radix_prefill_floor
    ${CMAKE_CURRENT_SOURCE_DIR}/../tests/test_radix_prefill_floor.cc
  )
  target_include_directories(test_radix_prefill_floor PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
  )
  target_compile_options(test_radix_prefill_floor PRIVATE -O3 -march=native -ffp-contract=off -Wall -Wextra)
  target_link_libraries(test_radix_prefill_floor PRIVATE nc16_warm_prefill nc16_npu_repack PkgConfig::LIBURING PkgConfig::LIBLZ4 PkgConfig::LIBZSTD Threads::Threads m)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../tests/test_gdp_tree_wy.cc")
  add_executable(test_gdp_tree_wy
    ${CMAKE_CURRENT_SOURCE_DIR}/../tests/test_gdp_tree_wy.cc
  )
  target_include_directories(test_gdp_tree_wy PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
  )
  target_compile_options(test_gdp_tree_wy PRIVATE -O3 -march=native -ffp-contract=off -Wall -Wextra -Wpedantic)
  target_link_libraries(test_gdp_tree_wy PRIVATE nc16_suffix_radix PkgConfig::LIBURING PkgConfig::LIBLZ4 PkgConfig::LIBZSTD Threads::Threads m)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../tests/test_gdp_ring.cc")
  add_executable(test_gdp_ring
    ${CMAKE_CURRENT_SOURCE_DIR}/../tests/test_gdp_ring.cc
  )
  target_include_directories(test_gdp_ring PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
  )
  target_compile_options(test_gdp_ring PRIVATE -O3 -march=native -ffp-contract=off -Wall -Wextra -Wpedantic)
  target_link_libraries(test_gdp_ring PRIVATE nc16_suffix_radix PkgConfig::LIBURING PkgConfig::LIBLZ4 PkgConfig::LIBZSTD Threads::Threads m)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../tests/test_omni_suffix.cc")
  add_executable(test_omni_suffix
    ${CMAKE_CURRENT_SOURCE_DIR}/../tests/test_omni_suffix.cc
  )
  target_include_directories(test_omni_suffix PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
  )
  target_compile_options(test_omni_suffix PRIVATE -O3 -march=native -Wall -Wextra -Wpedantic)
  target_link_libraries(test_omni_suffix PRIVATE nc16_omni_suffix Threads::Threads m)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../tests/test_pearl_dflash.cc")
  add_executable(test_pearl_dflash
    ${CMAKE_CURRENT_SOURCE_DIR}/../tests/test_pearl_dflash.cc
  )
  target_include_directories(test_pearl_dflash PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
  )
  target_compile_options(test_pearl_dflash PRIVATE -O3 -march=native -Wall -Wextra -Wpedantic)
  target_link_libraries(test_pearl_dflash PRIVATE nc16_pearl_dflash Threads::Threads m)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../tests/test_draft_minmax.cc")
  add_executable(test_draft_minmax
    ${CMAKE_CURRENT_SOURCE_DIR}/../tests/test_draft_minmax.cc
  )
  target_include_directories(test_draft_minmax PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
  )
  target_compile_options(test_draft_minmax PRIVATE -O3 -march=native -ffp-contract=off -Wall -Wextra -Wpedantic)
  target_link_libraries(test_draft_minmax PRIVATE nc16_draft_minmax PkgConfig::LIBURING PkgConfig::LIBLZ4 PkgConfig::LIBZSTD Threads::Threads m)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../tests/test_spec2026.cc")
  add_executable(test_spec2026
    ${CMAKE_CURRENT_SOURCE_DIR}/../tests/test_spec2026.cc
  )
  target_include_directories(test_spec2026 PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
  )
  target_compile_options(test_spec2026 PRIVATE -O3 -march=native -ffp-contract=off -Wall -Wextra -Wpedantic)
  target_link_libraries(test_spec2026 PRIVATE nc16_draft_minmax PkgConfig::LIBURING PkgConfig::LIBLZ4 PkgConfig::LIBZSTD Threads::Threads m)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../tests/bench_spec2026.cc")
  add_executable(bench_spec2026
    ${CMAKE_CURRENT_SOURCE_DIR}/../tests/bench_spec2026.cc
  )
  target_include_directories(bench_spec2026 PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
  )
  target_compile_options(bench_spec2026 PRIVATE -O3 -march=native -ffp-contract=off -Wall -Wextra -Wpedantic)
  target_link_libraries(bench_spec2026 PRIVATE nc16_draft_minmax PkgConfig::LIBURING PkgConfig::LIBLZ4 PkgConfig::LIBZSTD Threads::Threads m)
endif()

# FD-isolated CPU-only TLWU NPU drafter daemon (#1030): zero-PyTorch mmap
# loader + lock-free memfd/shm + futex IPC ring. Standalone executable; the
# GPU parent (engine/tlwu_daemon_client.py) is the only process touching
# /dev/kfd. No dependency on nc16_decode_step.cc (zero merge conflicts).
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tlwu_daemon_main.cc")
  add_executable(nc16_tlwu_daemon
    tlwu_daemon_main.cc
    tlwu_npu_daemon.cc
    tlwu_xdna2_backend.cc
  )
  target_include_directories(nc16_tlwu_daemon PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
  )
  target_compile_options(nc16_tlwu_daemon PRIVATE -O3 -Wall -Wextra -Wpedantic)
  target_link_libraries(nc16_tlwu_daemon PRIVATE Threads::Threads dl m)
endif()
