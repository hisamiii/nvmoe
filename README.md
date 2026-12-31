# nvmoe

NVMe-offloaded native-MXFP4 MoE inference engine for AMD Strix Halo (`gfx1151` RDNA 3.5 GPU + 8-column XDNA 2 NPU + `io_uring` `O_DIRECT` NVMe), written from scratch without `llama.cpp`. WIP; model weights are not included.

Target workload: running a 72-layer 95B-A7B MoE (`512` experts, `top-10` routing, 36 GDP mixers + 8 DSA sparse-attention layers + 28 shortcut-MoE layers) inside a hard **16.00 GiB** RAM cap with **0 swap** and bit-exact GPU decode.

![nvmoe performance summary on AMD Strix Halo](docs/perf_summary.png)

## Verified results (AMD Strix Halo, 16 GiB RAM cap, 0 swap)

Measured on ROG Flow Z13 (Ryzen AI MAX+ 395, Radeon 8060S, 30 GiB unified LPDDR5X-8000, WD PC SN5000S NVMe, `DPM=auto`, peak RSS `15.96 GiB`, 0 swap):

| Workload | Throughput | Latency (p50) | Notes |
|---|---:|---:|---|
| 72L GPU-only K=1 decode (`e2e_gpu`) | **28.93 tok/s** | 34.57 ms/tok | 12/12 golden exact, 1 CB/tok (`gpu_waits = 1`) |
| 72L NVMe `O_DIRECT` decode (`e2e_nvme`) | **19.76 tok/s** | 50.61 ms/tok | 16/16 head tokens exact, mean 19.34 tok/s, `uring_wait` 18.11 ms |
| XDNA 2 NPU prefill (`L=2048..32768`) | **2,337-2,350 tok/s** | 876 ms (`L=2048`) | 0 B CPU compute, 0.30 GiB peak RSS |
| `io_uring` `O_DIRECT` slab reader (`QD=64`) | **6.35 GB/s** | - | fixed buffers, 0 I/O errors, 0.17 GiB RSS |

Offline trace sim (50k-token split, 14M requests): wiring CrystalBall v3 next-use eviction guidance + cross-block prefetch raises cache hit from `84.0%` to `87.9%` and cuts simulated `uring_wait` by **-45.4%** (`7.92 -> 4.33 ms`).

## Architecture

- **`.nc16` slab container & lossless codecs**: 4K-aligned slabs with joint dead-neuron stripping (`w2` zero columns prune `w1` rows), 8-way `tANS` (`table_log=11`), `SHK2`, `DWZ48`, and `HUF_PAIR` bitstream codecs (`packer/`, `kernels/`).
- **Loom `gfx1151` GPU decode**: 32/32 live K=1 decode kernels run native `wave32` (0 spills, 0 hazards), fused into a pre-recorded 1-CB graph with exact GPU top-10 routing (`gpu_waits` cut from 29 to 1) and a weighted Cauchy-Schwarz Penumbra `lm_head` (`7.80 -> 4.47 ms`, 0 fallbacks).
- **Async NVMe streaming & Ready-First overlap**: `O_DIRECT` `io_uring` (`IORING_SETUP_TASKRUN_FLAG`, LBA-sorted early demand launch, non-blocking CQE reaping, Ready-First per-CQE GPU miss dispatch, CB-Mixer prelaunch) feeding a unified 28-layer expert slab pool (`4,096` slots, ~`10.05 GiB`) with anti-fragmentation arena allocation and `V5DualEmaRls` eviction (`runtime/`).
- **XDNA 2 NPU prefill**: 8-column, 32-core AIE2P `bfp16ebs8` prefill pipeline (`kernels/npu/`, `runtime/npu_zero_cpu_ring.cc`) with exact MXFP4-to-`bfp16ebs8` weight conversion (`max_abs_err = 0.0`).
- **Hard memory enforcement**: atomic `16.00 GiB` process + device BO budget (`runtime/ram_budget.h`) with OpenAI-compatible HTTP serving (`serve/server.py`).

## Caveats & active work

- **Remaining NVMe wait (`18.11 ms`)**: continuous overlap and Ready-First dispatch lifted live NVMe decode from `17.09` to `19.76 tok/s` (`+21.0%` mean), leaving unpredicted cold-miss bursts (`128 MiB/tok`, `83.7%` hit). Multi-horizon / cross-block prefetching and bit-exact slab compression (`HUF_PAIR`/`V8`) are in active work.
- **NPU prefill precision**: weight conversion is bit-exact (`0.0` error), while 72-sublayer `bfp16ebs8` compute has small numerical drift vs pure BF16 (documented in `STATUS.md`).
- **Speculative decoding**: `OmniSuffix-2026` (measured up to `36.4 tok/s` bit-exact on code-edit) and `DFlash2` drafter exist in-tree but are not yet enabled as the default decode path.

## Layout

- `runtime/`: C++20 decode core, `io_uring` provider, RLS cache, Loom GPU/NPU HAL, RAM budget
- `kernels/gpu/`, `kernels/npu/`: `gfx1151` wave32 and XDNA 2 AIE2P Loom kernels and generators
- `packer/`: `.nc16` packer and lossless `tANS`/`SHK2`/`DWZ48`/`HUF_PAIR` codecs
- `engine/`, `serve/`: Python orchestration, CrystalBall prefetch head, spec-decode controllers, HTTP server
- `ARCHITECTURE_SPEC.md`, `STATUS.md`, `docs/`: memory budget, codec ABIs, kernel guides, prefetch specs
