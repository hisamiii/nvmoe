# NPU GDP Neon Optimization Report (`perf/npu-gdp-neon`)

## Executive Summary

Scaled the 24-head chunkwise WY Gated DeltaNet Prefill (GDP) kernel on Strix Halo XDNA2 AIE2P (`/dev/accel/accel0`) from **24 cores** (`gen_gdp_fast24.py`) to **all 32 cores** (`gen_gdp_fast32.py`, 24 Producer + 8 Consumer pipelined architecture) with native `BFP16EBS8` recurrent state, L1 input double-buffering, hardware 2-MMA reductions, in-register 24x24 inverse, and fused Row-5 WY2/QK@U kernels.

- **32L GDP (`L=2048`, clean silicon `gpu_busy=0-1%`):** `92.0 -> 54.7 us/tok` (`B=4096/16384`; `55.2 us/tok` at `B=32768`), a **`-37.3 us/tok` (`-40.5%`, `1.68x` speedup)** reduction.
- **32L GDP (`L=512`, `B=1024`):** `99.5 -> 62.6 us/tok` (**`-36.9 us/tok`**, **`-37.1%`**, `1.59x` speedup).
- **Warm 72L `B=32768` pure-NPU:** `2,583.8 -> 2,850.2 tok/s` (**`+266.4 tok/s`**, **`+10.31%`**).
- **Cold 72L `B=32768` (35.72 GB SN5000S O_DIRECT):** `2,239.2 -> 2,447.0 tok/s` (**`+207.8 tok/s`**, **`+9.28%`**, TTFT `14.634s -> 13.391s`).
- **Directive target note:** Directive targeted `<= 35-50 us/tok`. We reached `54.7 us/tok` (`4.7 us/tok` above `50 us/tok`), where the 24 Producer cores and 8 Row-5 Consumer cores (3 heads/core sequentially = 983k MMAs/dispatch + 12 MB/col handoff) are balanced near `~3.5 ms/dispatch`.

## Root-Cause Breakdown of the Original `67.7 us/tok` Overhead

Live phase ablation on `/dev/accel/accel0` (`L=2048`, `QD=8`) against the `24.3 us/tok` (`1,556.8 us/dispatch`) DRAM floor showed:
- Baseline (`gen_gdp_fast24.py` at `76573a2`): `5,891.8 us/disp` (`92.06 us/tok`)
- `prep_4tok` (Conv1D+SiLU, L2Norm, Gate SiLU): `1,894.0 us`
- `chunk_meta` (`vexp2` prefix sum): `30.3 us`
- `wy_part1` (A/QK, 19-entry `inv19` loop, Y, W, K_T, QK): `2,208.5 us`
- `wy_part2` (W@S, Q@S, U=Y-W@S, O+=QK@U, S update, GroupRMSNorm): `1,777.4 us`

## Key Structural Changes

### 1. 24-Core Foundation (`kernels/npu/gen_gdp_fast24.py`)
- **Native `BFP16EBS8` recurrent state `S[128, 64]`:** Shrunk `S` from `16,384 B` (BF16) to `9,216 B` (`-7,168 B` core SRAM), eliminating `16x/chunk` `pack_8blks_bf16_to_bfp8_n` repacks via in-place `@s_decay_mma_k24_bfp8` and `@unpack_s_bfp8_pkt`.
- **L1 Input Double-Buffering:** Reclaimed SRAM enabled `cap=2` (`12,800 B`) on `%inb_{h}` (overlapping ingress DMA with Stage-1 compute).
- **Hardware 2-MMA Reduction (`@vsum64_f32_low`):** Replaced 68-instruction serial reduction with an 8-instruction 2-MMA `mmul.bfp16ebs8.m8n8k8` reduction + 2-way interleaved L2Norm and GroupRMSNorm.
- **WY1 Epilogue & M-Pair Packing:** Replaced the 4-level `scf.for` A/QK epilogue (`430 us`) with `@wy1_scale1_low` and WY1 `4a` M_be/M_b (`397 us`) with direct-to-BFP8 `@wy1_pack_m_pair_low`.
- Verified 24-core intermediate milestone (clean silicon): `92.06 -> 69.38 us/tok` (`-24.6%`), `y_cos=0.999088`, `S_cos=0.999212`.

### 2. 32-Core Producer+Consumer Pipeline (`kernels/npu/gen_gdp_fast32.py`)
- **All 32 AIE2P cores active (8x4 array):** Rows 2, 3, 4 (24 Producer cores, 1 head/core) execute Stage 1 + Meta + WY1 and stream two `7,808 B` half-packets per chunk to Row 5 (8 Consumer cores, 3 heads/core), which executes WY2 + GroupRMSNorm + egress with 100% drop-in ABI (`@nc16_gdp_fused_24core`).
- **Zero-DMA north-south shared memory for Row 4 -> Row 5:** Row 4 (`r=2`) shares its handoff buffer directly with Row 5 (0 DMA queues, `-7,808 B` Row 5 SRAM), while Rows 2 & 3 (`r=0, 1`) use 1-to-1 `@gdp_ho_fwd` channels, respecting AIE2P's 2 S2MM DMA queue limit per tile.
- **2-slot software-pipelined schedule on Row 5:** Interleaves `r0_H0 -> r1_H0 -> r0_H1 -> r2_H0 -> r1_H1 -> r2_H1` (`62,848 / 65,536 B` Row 5 SRAM) to eliminate Half0->Half1 DMA stalls.
- **In-register 24x24 inverse (`@inv_diag_8x8_low` + `@inv_offdiag_24x24_low`):** Replaced the 19-entry `inv19` table loop and eliminated intermediate SRAM round-trips.
- **Fused Row-5 K=128 MMA (`@c5_mma128_fused_low`):** Fuses the 4-iter K=128 MMA loop with in-register `U = Y - W@S` / `Q@S * veg`, eliminating 24 calls/chunk and 12 KB/chunk SRAM round-trips.
- **Fused Row-5 QK@U + U_dec pack (`@c5_qk_u_and_pack_udec_low`):** Loads `U` once per `vb2`, computes only the 2 live `O` blocks (`O += QK@U`, dropping 2 dead blocks and raw `U` SRAM round-trips), packs scaled `U_dec` directly to BFP8, and eliminates the 1,024 B `gate` copy loop.

## Live Verification Results (Clean Silicon, `gpu_busy=0-1%`)

### 1. 72-Layer End-to-End Benchmark (`scripts/bench_npu_4k_fuse.py`)

| Config | Baseline (`76573a2`) | 32-Core (`perf/npu-gdp-neon`) | Delta |
|---|---:|---:|---:|
| **32L GDP (`B=16384`, `L=2048`)** | `92.0 us/tok` | **`54.7 us/tok`** | **`-37.3 us/tok` (`-40.5%`, `1.68x`)** |
| **32L GDP (`B=32768`, `L=2048`)** | `92.0 us/tok` | **`55.2 us/tok`** | **`-36.8 us/tok` (`-40.0%`, `1.67x`)** |
| **32L GDP (`B=1024`, `L=512`)** | `99.5 us/tok` | **`62.6 us/tok`** | **`-36.9 us/tok` (`-37.1%`, `1.59x`)** |
| **Warm 72L `B=32768`** | `2,583.8 tok/s` (`387.0 us/tok`) | **`2,850.2 tok/s`** (`350.8 us/tok`) | **`+266.4 tok/s` (`+10.31%`)** |
| **Warm 72L `B=16384`** | `2,534.2 tok/s` (`394.6 us/tok`) | **`2,815.4 tok/s`** (`355.2 us/tok`) | **`+281.2 tok/s` (`+11.10%`)** |
| **Warm 72L `B=4096`** | `2,437.4 tok/s` (`410.3 us/tok`) | **`2,703.8 tok/s`** (`369.8 us/tok`) | **`+266.4 tok/s` (`+10.93%`)** |
| **Warm 72L `B=1024`** | `1,948.8 tok/s` (`513.1 us/tok`) | **`2,145.3 tok/s`** (`466.1 us/tok`) | **`+196.5 tok/s` (`+10.08%`)** |
| **Cold 72L `B=32768` (35.72 GB NVMe)** | `2,239.2 tok/s` (TTFT `14.634s`) | **`2,447.0 tok/s`** (TTFT `13.391s`) | **`+207.8 tok/s` (`+9.28%`)** |
| **Cold 72L `B=16384` (35.72 GB NVMe)** | `1,961.1 tok/s` (TTFT `8.355s`) | **`2,119.3 tok/s`** (TTFT `7.731s`) | **`+158.2 tok/s` (`+8.07%`)** |

### 2. Focused GDP Microbenchmark (`scripts/bench_gdp_micro.py`, `L=2048`, QD=1 sync)
- `median = 5,751.9 us` (`min = 5,297.7 us`, `2.81 us/tok/layer`) vs `7,998 us` baseline (`-28.1%`).

### 3. Parity & Redline Suite (`tests/test_npu_4k_fuse.py`)
- **8/8 PASS** on `/dev/accel/accel0`:
  - Test 6 GDP `L=2048` vs `#950` baseline: `y_cos = 0.999081`, `S_cos = 0.999049` (threshold `>= 0.9990`).
  - Test 7 C++20 4K-Fuse 72L E2E (`B=4096`, 64 cold slabs): `2,680.6 tok/s` pure-NPU, `fused=40L`, `zc=3/3 (6.0 MiB)`, `cpu_wt=0 B`.
  - Test 8 Redlines: `kfd_fds=0`, `render_fds=0`, `hip_maps=0`, `peak_rss=1,174.2 MiB <= 4096 MiB`, `cpu_wt_touched=0 B`.

### 4. Live Physics / Throughput Sanity
- `gpu_busy_percent = 0% -> 1%`, `kfd_fds = 0`, `render_fds = 0`, `hip_maps = 0`
- `peak_rss = 62.9 MiB` (`bench_npu_4k_fuse.py`), `wt_touch = 0 B`, `NVMe O_DIRECT = 5.36 GB/s`
- Dense `42.2 TF`, Sparse `64.4-65.0 TF`, `stray_procs = 0`
- Compiler (`loom-compile --target=amd.xdna.aie2p:amd.xdna.strix_halo.17f0_11`): clean compile for both `L=512` and `L=2048` with `0` spills and `0` hazards.

## Not Exercised
- `not exercised: standalone L=512 cosine parity test (L=512 was exercised live in bench_npu_4k_fuse.py B=1024; test_npu_4k_fuse.py Test 6 checks L=2048 parity); multi-batch decode/chunked-state carry across sequential dispatches.`
