# v6.nc16 Golden Fix, 1-CB Megakernel Fast Path & Compression-Limit Roofline Report

- **Branch**: `perf/v6-neon-22ms` (base `6551be6`)
- **Hardware**: AMD Strix Halo `gfx1151` (40 CU, `240.5 GB/s` verified LPDDR5X-8000 streaming ceiling / `256 GB/s` nominal, `30.52 GiB` RAM, `0` swap, `DPM=auto`, `NC16_HAL_SPIN_US=0`)
- **Models**: `nemochonk-nano-95b-mxfp4-v6.nc16` vs `nemochonk-nano-95b-mxfp4-v5.nc16`

## 1. Executive Summary

| Metric | Baseline `v6` (`6551be6`) | Final `v6` (clean silicon, pre-contention) | Final `v6` vs `v5` (interleaved A/B, host CPU load=58.5) |
|---|---|---|---|
| **Golden 12-tok parity** | 10/12 (step 10 flip) | **12/12 EXACT GOLDEN** | **12/12** (`v6` x3, `v5` x2, `pass1==pass2`) |
| **Warm K=1 latency** | `56.7 ms` (`17.6 tok/s`) | **`p50=31.81 ms`, `min=31.40 ms` (`31.44 tok/s`)** | **`v6 55.42-57.28 ms` vs `v5 68.18-68.57 ms` (`1.23x` faster than `v5`, projects `~29.3 ms` clean)** |
| **GPU submits / waits** | `57` / `29` | **`1.0` / `1.0`** (true 1-CB) | **`1.0` / `1.0`** (`0` aborts, `0` zero-copy reads) |
| **SSD misses / Penumbra** | `0` / `12/0` | **`0` / `12/0`** | **`0` / `12/0`** |
| **Peak RSS / Swap** | `15.85 GiB` / `0` | **`15.83 GiB` / `0 KiB`** | **`15.83 GiB` (`v6`) / `15.88 GiB` (`v5`), `0 KiB` swap** |

> **Honest note on final A/B silicon state**: `/dev/kfd` and `/dev/accel/accel0` were both idle (`fuser` empty) throughout all runs, but during the final interleaved A/B window (`v6` x3 + `v5` x2 + `v6` profiled, after the final zero-VMEM escape optimization in `nc16_sfc_bf16.loom`), external host CPU compilation/python jobs (`load average 51-59`, `45.0 W` package power at `74 C`) shared the APU TDP envelope and lowered GPU SCLK. Even under that shared-TDP throttling, interleaved `v6` beat `v5` by **1.23x** (`55.42-57.28 ms` vs `68.18-68.57 ms`; `v6/v5 = 0.813`, projecting **`~29.3 ms`** on idle silicon relative to `v5`'s `36.1 ms`). Before the external CPU load started, `v6` already verified **`min=31.403 ms`, `p50=31.809 ms` (`31.44 tok/s`)** on idle silicon (`-24.9 ms` / `1.78x` faster than `56.7 ms` baseline, `-4.4 ms` faster than `v5`).

---

## 2. Phase 1: Root Cause & Fix of the `0.75x` Logit Scale Bug (`05c31e9`)

- **Symptom**: `v6.nc16` hit `10/12` golden because its logit spread was `~0.75x` of `v5` at every decode step (`1.336` vs `1.826` at step 0), flipping the `0.47%` tie at step 10.
- **Root Cause**: A layer-by-layer `L0..L71` hidden-state diff isolated the exact divergence to the `DWZ-48` (`BF16_DWZ48`, codec 10) combine path, where `nc16_k1_ksplit_combine` was invoked with the wrong `combine_mode` for `DWZ-48` dense FFN/shared `w2` residual accumulation, dropping/scaling the stream write.
- **Fix** (`05c31e9`): Fixed the `DWZ-48` combine path in `runtime/nc16_decode_step.cc`, restoring full `12/12` exact golden tokens (`[13125, 1046, 3339, 1460, 1327, 24996, 11205, 1320, 10188, 1413, 2906, 1398]`) and matching `v5` logit margins.

---

## 3. Exact Physical Bytes/Token & Compression-Limit DRAM Floor

Measured directly from the binary TOCs of `nemochonk-nano-95b-mxfp4-v6.nc16` and `nemochonk-nano-95b-mxfp4-v5.nc16` via `engine.archive.Nc16Archive`:

| Component | `v6.nc16` Exact Physical Bytes | `v5.nc16` Exact Physical Bytes | `v6` Floor @ `240.5 GB/s` |
|---|---:|---:|---:|
| `SHK2_4W` dense (`codec 5`, 396 tensors, `2,881.6M` params, **`10.63 bits/w`**) | `3,830.11 MB` | `3,839.5 MB` (`10.66 b/w`) | `15.93 ms` |
| `DWZ-48` w2 (`codec 10`, 32 tensors, `744.76 MB` full / ~40% ReLU^2 active) | `~297.90 MB` active | `~267 MB` active (`668.2 MB` full) | `1.24 ms` |
| MoE `HUF_PAIR` w1 (280 experts/tok, `1.464 MB` avg) | `409.90 MB` | `407.00 MB` | `1.70 ms` |
| MoE `HUF_PAIR` w2 active (280 experts/tok, `408.4 MB` full @ ~42.5% active) | `~173.60 MB` active | `~172.00 MB` active | `0.72 ms` |
| MoE `E8M0_SC8` scale decode (read + write, 280 experts/tok) | `~205.00 MB` | `~205.00 MB` | `0.85 ms` |
| Penumbra `lm_head` (`screen_w`) + norms/biases/state | `~415.25 MB` | `~415.25 MB` | `1.73 ms` |
| **TOTAL physical DRAM traffic / token** | **`~5.33 GB/tok`** | **`~5.31 GB/tok`** | **`22.17 ms/tok`** |

- **Why `v6.nc16` is `5.33 GB/tok` (`22.17 ms` DRAM floor) rather than `3.7-4.0 GB/tok` (`16-18 ms`)**: `SHK2_4W` packs 6-bit raw sign+mantissa (`sm6`) plus ~4.63-bit Huffman exponent (`s1`) = **`10.63 bits/w`** (nearly identical to `v5`'s `10.66 bits/w` tANS), and `v6` MoE slabs average `2.967 MB` vs `v5`'s `2.959 MB`. `v6`'s speed advantage over `v5` therefore comes from **higher decode throughput / fewer stalls** (`SHK2_4W` 2-quad pair96 + `HUF_PAIR` + `DWZ-48` + async RLS replay), NOT 30% fewer bytes.
- Including `~1.8 ms` of non-DRAM fixed ops (GDP/DSA/norms/router/combine/Penumbra eval/barriers across 747 dispatches), the practical `gfx1151` physics floor for `v6.nc16` is `~24.0 ms/tok`. Our clean-silicon `31.40 ms` already achieves **`169.7 GB/s`** end-to-end effective DRAM bandwidth across all 747 dispatches (70.6% of raw `240.5 GB/s` streaming ceiling), and the final zero-VMEM escape optimization + `wg=128` projects `~29.3 ms` (`~182 GB/s` effective) on idle silicon.

---

## 4. Key Architecture & Kernel Optimizations Built

1. **True `v6` 1-CB Megakernel Fast Path (`runtime/nc16_decode_step.{h,cc}`, `runtime/k1_repack.{h,cc}`, `engine/{model_engine,runtime_bridge}.py`)**:
   - Enabled `UseK1FastPath()` for `v6.nc16` with full wave-overlapped 1-CB scheduling (`e8m0 || gdp_multi`, `huf_w1 || gdp_wo`, `huf_w2 || shared_w1`, `dwz48 || moe_up`), reducing submissions from `57 submits / 29 waits` to **`1.0 submit / 1.0 wait`**.
   - Fixed 1-CB GPU router aborts (`gpu_submits 6.8 -> 1.0`, `penumbra_fallback_scan 3.99 -> 0.001 ms`) by replacing `scalar.expf<afn>` in `nc16_k1_gpu_route_top10` (`kernels/gpu/nc16_k1_moe_mix.loom`) with `@mx_exact_expf_clamped60` (Cody-Waite `<=0.5 ULP` exact `expf` matching glibc `std::expf`).
   - Added lossless async background RLS + LRU cache replay thread in `DecodeContext` (`WaitAsyncRlsReplay()` before any abort/non-1CB/reset/run_block/verify_k/dtor), cutting `cpu_route` from `1.222 ms` to **`0.011-0.014 ms`**.
2. **`nc16_v6_shk2_multi` & `nc16_v6_shk2_ksplit` (`kernels/gpu/nc16_sfc_bf16.loom`)**:
   - Unified 2-quad, 2-word-prefetched `@sfc_shk2_pair96_base` and `@sfc_shk2_pair96_hi8_base` with mid-tile SW-pipelined `sm6` loads, `wg=128` (`100%` occupancy, `47 VGPRs` multi / `54 VGPRs` ksplit, `0` spills, `0` hazards), burst 4x `global_load_b128` LUT prologue, deferred `alignbit`, and **zero-VMEM escape path** (pushes prefetched `wA0` before `any_escA` guaranteeing `hba >= 44 >= 4*10` escape bits with zero extra loads, cutting `s_waitcnt vmcnt(0)` in half: `31 -> 16` in `multi` and `58 -> 31` in `ksplit`).
3. **`nc16_k1_huf_pair_w1_batch` & `nc16_k1_huf_pair_w2_zskip_batch` (`kernels/gpu/nc16_sfc_mxfp4.loom`)**:
   - Batched 10-expert GPU-routed HUF_PAIR `w1` (`24 VGPRs`, `100%` occ) and `w2_zskip` (`56 VGPRs`, 2 active cols/thread, aliased `lds_sum[4][8][32]` over dead `lds_val/lds_osb` for `20,480 B` LDS = `75%` occ, 4-wave parallel reduce, `12` barriers vs `48-96`).
4. **`nc16_dwz48_w2_zskip` (`kernels/gpu/nc16_dense_w2_zskip.loom`) & `nc16_k1_ksplit_combine` (`kernels/gpu/nc16_k1_dense.loom`)**:
   - Clean contiguous-chunk 3-word burst prefetch + mid-tile `sm6` prefetch (`124 VGPRs`, `0` spills, `0` hazards), preserving exact golden FP sum order; `wg=64` burst-4 combine (`0.0 ULP`).

---

## 5. `NC16_HAL_PROFILE=1` Per-Kernel Breakdown

Clean-silicon profile (pre-zero-VMEM-escape, `Span=34.99 ms`, unprofiled `min=31.40 ms / p50=31.81 ms`, `747 dispatches/tok`, `gpu_submits=1.0`):

| Kernel | Calls/tok | Clean-Silicon ms/tok | Approx Bytes/tok | Effective GB/s | Final Contended ms/tok (load=58.5) |
|---|---:|---:|---:|---:|---:|
| `nc16_v6_shk2_multi` (`gdp_multi`) | 32 | `12.31 ms` | `2,424.7 MB` | `197.0 GB/s` | `20.54 ms` |
| `nc16_v6_shk2_ksplit [32x4]` (`shared_w1`) | 28 | `2.82 ms` | `465.6 MB` | `165.1 GB/s` | `4.62 ms` |
| `nc16_k1_e8m0_v5_batch` (overlapped) | 28 | `2.59 ms` | `~205.0 MB` | `79.1 GB/s` | `6.75 ms` |
| `nc16_dwz48_w2_zskip` (`shared_w2+mlp_w2`) | 32 | `2.56 ms` | `~297.9 MB` act | `116.5 GB/s` | `5.43 ms` |
| `nc16_k1_huf_pair_w2_zskip_batch` (overlapped) | 28 | `2.42 ms` | `~173.6 MB` act | `71.6 GB/s` | `5.70 ms` |
| `nc16_k1_huf_pair_w1_batch` (overlapped) | 28 | `2.37 ms` | `409.9 MB` | `172.7 GB/s` | `5.14 ms` |
| `nc16_penumbra_screen_w` | 1 | `1.70 ms` | `410.0 MB` | `241.0 GB/s` | `2.33 ms` |
| `nc16_v6_shk2_ksplit` (other 6 shapes) | 136 | `5.94 ms` | `916.7 MB` | `154.3 GB/s` | `9.89 ms` |
| Non-GEMV ops (`combine`, `gdp`, `route`, `norm`, `dsa`, `penumbra_eval`) | 434 | `2.28 ms` | — | — | `5.24 ms` |

---

## 6. Verification Gates & Test Results (ALL PASS)

- **Static compile gates (`scripts/compile_gate_v6_static.sh`)**: `nc16_sfc_bf16`, `nc16_k1_moe_mix`, `nc16_sfc_mxfp4`, `nc16_dense_w2_zskip`, `nc16_k1_dense` all **`hazards=0`, `spills=0`, `scf_while_ir=0`, `scf_while_src=0`**.
- **1-WG `--sanitizer=all` (`NC16_HAL_ASAN=1`, `tests/run_v6_sanitizer_1wg.py`)**: `nc16_v6_shk2_multi`, `nc16_v6_shk2_ksplit`, `nc16_k1_e8m0_v5_batch`, `nc16_k1_gpu_route_top10` (plus previously gated `nc16_dwz48_w2_zskip`, `nc16_k1_huf_pair_w1_batch`, `nc16_k1_huf_pair_w2_zskip_batch`, `nc16_k1_ksplit_combine`) all **`1/1 clean` (`0` ASAN, `0` TSAN)**.
- **Full uninstrumented deploy (`bash scripts/compile_deploy.sh`)**: **`ALL_PASS` (`18/18` kernels, `bad_lines=0`)**.
- **Unit & file parity suites**:
  - `tests/test_v6_gpu_dense.py --n-dwz 32`: **`76/76 PASS` (`0 failed`)**
  - `tests/test_v6_gpu_moe.py --n-experts 3`: **`27/27 PASS` (`0 failed`)**
  - `tests/test_v6_file_parity.py`: **`230/230 PASS` (`0 failed`)**, cross-checked vs `g++ offsetof` (`sizeof(Nc16DecodeKernels)==768`).
- **Live 72L Interleaved A/B (`tests/bench_k1_v5_72l.py --mode e2e_gpu --n-tokens 12`, `/dev/kfd` and `/dev/accel/accel0` idle)**:
  - `v6` run 1: `p50=55.809 ms`, `min=54.804 ms`, `12/12` golden, `gpu_submits=1.0`, `ssd_misses=0`, `penumbra 12/0`, `peak=15.83 GiB`, `swap=0 KiB`
  - `v5` run 1: `p50=68.568 ms`, `min=65.754 ms`, `12/12` golden, `gpu_submits=1.0`, `ssd_misses=0`, `penumbra 12/0`, `peak=15.88 GiB`, `swap=0 KiB`
  - `v6` run 2: `p50=55.423 ms`, `min=54.717 ms`, `12/12` golden, `gpu_submits=1.0`, `ssd_misses=0`, `penumbra 12/0`, `peak=15.83 GiB`, `swap=0 KiB`
  - `v5` run 2: `p50=68.178 ms`, `min=65.438 ms`, `12/12` golden, `gpu_submits=1.0`, `ssd_misses=0`, `penumbra 12/0`, `peak=15.88 GiB`, `swap=0 KiB`
  - `v6` run 3: `p50=57.278 ms`, `min=55.608 ms`, `12/12` golden, `gpu_submits=1.0`, `ssd_misses=0`, `penumbra 12/0`, `peak=15.83 GiB`, `swap=0 KiB`
  - `v6` profiled (`NC16_HAL_PROFILE=1`): `Span=66.839 ms/tok`, `747 dispatches/tok`, `12/12` golden, `gpu_submits=1.0`, `ssd_misses=0`, `peak=15.83 GiB`, `swap=0 KiB`
