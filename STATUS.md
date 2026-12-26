# NemoChonk-Nano-95B-A7B 16 GiB Engine Status

Date: 2026-12-25
Board item: `#613` / `perf/flight-22ms-unify` (Flight-ready 72L decode unified)
Repo: `/home/q/Development/Projects/nemochonk-16g/`
Hard cap: **16.00 GiB total process RAM** (`0` swap, 100% bit-exact weights and routing, `DPM=auto`, 0 GPU spin-waits)

## Flight-Ready Live 72L Decode Status (`perf/flight-22ms-unify`, vs `ee6c758`)
- **Live 72L `e2e_gpu` (12 tok, 0 SSD misses, 12/12 bit-exact):** p50 `34.881 -> 32.832 ms best / 33.179 ms suite` (`30.46 / 30.14 tok/s`), mean `37.561 -> 32.789 ms best / 33.291 ms suite` (`-4.27..-4.77 ms`, `+12.8%..+14.6%`), min `33.561 -> 32.272 ms`, `gpu_waits: 29.0 -> 1.0` (reusable pre-recorded 1-CB + wave-fused Shortcut-MoE + exact GPU Top-10 router), `peak = 15.97 GiB`, `swap = 0 KiB`.
- **Weighted-CS Penumbra `lm_head`:** `lmh` final-CB `7.804 -> 4.467 - 4.766 ms` (`-3.04..-3.34 ms`), `0/12` fallbacks, survivors cut 21.6x avg (`10,433 -> 482.5`) / 56.4x max (`95,432 -> 1,691`).
- **100% Native RDNA 3.5 `wave32` hot path:** 32/32 live K=1 decode kernels (`nc16_penumbra_lmhead`, `nc16_decode_ops`, `nc16_k1_moe_mix`, `nc16_k1_dense`) on native `wave32`, 0 spills, 0 hazards, `--sanitizer=all` clean, `scf.while` = 0 matches.
- **Live 72L `e2e_nvme` (32 novel tok, `O_DIRECT io_uring`):** p50 `49.644 -> 49.508 ms` (`20.20 tok/s`), `lmh = 4.467 ms`, `uring_wait = 19.07 ms`, `SpecPrefetch = 64.4%` precision, `peak = 15.97 GiB`, `swap = 0 KiB`.
- **Live 72L `OmniSuffix-2026` adaptive `K`:** Wired into `NemoChonkEngine` (`use_omni_suffix=True`); **36.43 tok/s (27.45 ms/tok, 1.88x)** on C++20 code-edit (48/48 bit-exact, 42/42 accepted), **23.91 tok/s (1.27x)** on chat quote (24/24 bit-exact, 8/8 accepted), 0% adversarial slowdown in `tests/test_omni_suffix.py`.
- **`SHK2_4W` / `HUF_PAIR` / `DFlash2`:** `SHK2_4W` wired & benchmarked on real 72L weights (`173.9 GB/s` 32L GDP vs v5 `201.1 GB/s` due to 8 KiB LDS 50% occ + variable-nb divergence; kept opt-in `NC16_K1_SHK2=0` default). `HUF_PAIR` awaits offline v6 42.4 GB expert repack. `DFlash2` (`233 MB` `dflash2_pruned.bin` on disk) not yet wired into live decode. Full report: [results/FLIGHT_22MS_REPORT.md](results/FLIGHT_22MS_REPORT.md).

## Phase 0 Verification Summary

### 1. Local Toolchain Status (`flowz13`)
| Component | Status | Verified Path / Version |
| --- | --- | --- |
| `hrx-loom 0.3.0` (`e2c41a72` + 3 YAH patches) | READY | `/home/q/Development/Scratch/loom-0.3/build/loom/src/loom/tools/{loom-serve,loom-compile,loom-run,loom-test}` |
| `rdna://` & `amdgpu://` GPU HAL | READY | `loom-run --list-devices` detects `rdna://id/000000e20000008091c86d79a48b5271` (`gfx1151` Radeon 8060S) |
| `xdna://` AIE2P NPU HAL | READY | `loom-run --list-devices` detects `xdna://id/0000010500000000c61284a26697030e` (`/dev/accel/accel0`, 8 cols) |
| `liburing` | READY | `2.15` (`/usr/lib64/liburing.so.2`) |
| Host compilers | READY | `clang++` (LLVM 23 `/usr/lib/llvm/23/bin/clang++`), `g++`, `cmake`, `ninja` |
| PyTorch ROCm (eager verification) | READY | `/home/q/Downloads/thenoise/bin/python3` (`torch 2.14.0+rocm10.1.0rc2`, `hip 7.16.26382`, `AMD Radeon 8060S Graphics`) |
| `loom-fun` Nano metadata & kernels | READY | Cloned (`12 MiB`, `51` `.loom` kernels + `program/*.loom`, `GIT_LFS_SKIP_SMUDGE=1`) to `upstream/loom-fun-nano/` |
| Source 58.94 GiB MXFP4 checkpoint | READY | `/home/q/Downloads/NemoChonk-Nano-95B-A7B-MXFP4/NemoChonk.2026.Nano.95BA7B.MXFP4-MiSTRAL` (not re-downloaded) |
| Standalone `hipcc` / `rocm_sdk_devel` | MISSING | Not installed on host (`thenoise` ships runtime wheel only); GPU kernels compile directly via `loom-compile` (`.loom` IR -> `gfx1151` ISA) |
| Standalone `xrt-smi` / `peano` / `mlir-aie` | MISSING | Not installed on host; AIE2P NPU kernels compile directly via `hrx-loom 0.3.0` (`target<amd.xdna.aie2p.core>`) |
| AIE2P 2:4 sparse `bfp16` MAC in `hrx-system` | NOT IN v0.3.0 | Dense `mmul.bfp16ebs8.m8n8k8` / `mma.bfp16ebs8.m8n8k8` ready (`54.5 TFLOPS`); 2:4 sparse op deferred to Day 3 T3.2 |

### 2. `hrx-loom 0.3.0` + `loom-fun` Integration Surface Mapped
- **Composable C++ async weight streaming provider:**
  - `runtime/src/iree/io/parameter_provider.h` (`iree_io_parameter_provider_t`: `load`, `read`, `gather`, `scatter` with HAL semaphore wait/signal lists)
  - `loom/src/loom/runtime/parameter/sources.h` (`loom_runtime_parameter_sources_t`: native file/direct I/O without preload)
  - `loom/src/loom/runtime/parameter/stream_plan.h` (`loom_runtime_weight_stream_plan_t`: physical read windows and direct gathers)
  - `loom/src/loom/runtime/parameter/residency.h` (`loom_runtime_residency_cache_t`: elastic pool backing and evictable groups, used for hot-load/release `vision_mm`)
  - C++ host module import via `-DLOOM_IMPORT_CXX=ON` (`func.decl import(...)`)
- **KV / GDP prefix cache & OpenAI HTTP server:**
  - `loom/src/loom/serve/service/text/{prefix_cache.h,checkpoint_registry.h,checkpoint_control.h,http.h,session_cache.h}`
  - `upstream/loom-fun-nano/program/{nc_chat.loom,nc_prepare.loom,nc_epoch.loom,nc_weights.loom}`
  - `upstream/loom-fun-nano/program/kernel/{nc_dsa_*,nc_gdp*,nc_moe_mxfp4_*}`
- **XDNA2 AIE2P NPU prefill reference (read-only):**
  - `/home/q/Development/Projects/yet-another-halo-engine-loom-serve/{docs/architecture.md,model/devices-npu.json,model/gen_npu_ffn.py,model/gen_gpu_bfp16_carrier.py,hrx/patches/0001-loom-multi-device-stage-execution.patch}`

### 3. 72-Sublayer `bfp16ebs8` NPU Prefill Precision Verification (Live Eager ROCm)
Executed `scripts/verify_bfp16ebs8_prefill.py` on `AMD Radeon 8060S Graphics` (`ROCFFT_RTC_PROCESS=0`, `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`, pure eager, peak RSS `5.96 GiB`, peak VRAM `4.90 GiB`, `180.3s`, exit `0`). Raw output: `results/bfp16ebs8_prefill_verify.json`.

- **MXFP4 -> `bfp16ebs8` weight conversion max abs error:** **`0.000e+00`** (100% mathematically bit-exact).
- **72-sublayer `bfp16ebs8` (all linear + MoE matmuls; norms/softmax/GDP recurrence/router/lm_head FP32/BF16) vs exact BF16 reference on `decode_cot_code`:**

| Window | `KL(ref \|\| npu)` mean (p95 / max) | `KL(npu \|\| ref)` mean | Logit Cosine mean (min) | Top-1 Greedy Agree | Top-5 Overlap |
| --- | ---: | ---: | ---: | ---: | ---: |
| `0..255` (256 tok) | **0.00440** (0.0114 / 0.0443) | 0.00445 | **0.99904** (0.9535) | **97.27%** (249/256) | 95.39% |
| `0..511` (512 tok) | **0.00430** (0.0124 / 0.0443) | 0.00432 | **0.99894** (0.9535) | **96.09%** (492/512) | 96.02% |

- Final `h_norm` cosine similarity: **`0.99783`** (`rel_l2 = 0.0515`).
- 28-layer MoE routing top-10 element overlap: **`97.26%`** (exact 10/10 set agreement: `74.80%`).

## Next Steps (Ready for Parallel Day 1 Builders)
- **T1.1:** Offline bit-exact `.nc16` packer (`packer/pack_nc16.py` + `tans_codec.c`).
- **T1.2:** Composable C++ `io_uring` + `36.8 MiB` online geometric-hazard RLS provider (`runtime/uring_provider.cc` + `rls_cache.cc`).
- **T1.3:** Unified wave64 fused `tANS` BF16/MXFP4 GPU kernels in `.loom` (`kernels/gpu/nc16_tans_*.loom`).
