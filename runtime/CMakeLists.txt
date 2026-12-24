cmake_minimum_required(VERSION 3.20)
project(nc16_runtime LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(NC16_WITH_LOOM_HEADERS "Enable hrx-loom 0.3.0 header integration" OFF)
set(LOOM_ROOT "/home/q/Development/Scratch/loom-0.3/hrx-system" CACHE PATH "Path to hrx-system root")

find_package(Threads REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(LIBURING REQUIRED IMPORTED_TARGET liburing)

add_library(nc16_runtime STATIC
  uring_provider.cc
  rls_cache.cc
  ssd_kv_pager.cc
  prefix_ckpt.cc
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

# Shared library for Python ctypes parity harness (tests/test_uring_rls.py)
add_library(nc16_runtime_c SHARED
  uring_provider.cc
  rls_cache.cc
  ssd_kv_pager.cc
  prefix_ckpt.cc
)
target_include_directories(nc16_runtime_c PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/../include
)
target_compile_options(nc16_runtime_c PRIVATE -O3 -march=native -Wall -Wextra)
target_link_libraries(nc16_runtime_c PUBLIC PkgConfig::LIBURING Threads::Threads)

# C++ unit + O_DIRECT throughput + RSS test binary
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../tests/test_uring_rls.cc")
  add_executable(test_uring_rls
    ${CMAKE_CURRENT_SOURCE_DIR}/../tests/test_uring_rls.cc
  )
  target_compile_options(test_uring_rls PRIVATE -O3 -march=native -Wall -Wextra)
  target_link_libraries(test_uring_rls PRIVATE nc16_runtime)
endif()
