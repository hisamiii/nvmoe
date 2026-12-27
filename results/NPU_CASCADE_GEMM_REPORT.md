# XDNA2 4-Row Hardware Cascade Dense & 2:4 Sparse GEMM Report

Branch: `perf/npu-cascade-gemm` (based on `7074678`)
Device: AMD Strix Halo XDNA2 (`xdna://0?columns=8`, `/dev/accel/accel0`, 32 AIE2P tiles, 58.98 TF dense / 117.96 TF 2:4 sparse silicon peak @ 1.80 GHz)
Raw benchmark telemetry: `results/npu_cascade_gemm_live.json`

## 1. Honest Headline Summary

- **4-Row Hardware Cascade Dense GEMM (`kernels/npu/gen_4k_cascade_dense.py`)**:
  - Built, compiled (`0` spills, `0` hazards, HRX `array_program` + `schedule(locked)` + hardware-fused `vlda.convert.bf16x16.to.f32x16` / `vst.convert.f32x16.to.bf16x16` BF16 C on Tail + `LOOM_EXP_PANEL_GROUPS=3` + `LOOM_EXP_ROUTE_RESET=1`), parity-verified (`cos = 0.9999372..0.9999381 >= 0.9999` vs f64 oracle across setup and continuation dispatches), and wired into `runtime/npu_zero_cpu_ring.cc` with hardware continuation dispatch (`invocation 1`) in `runtime/loom_npu_hal.cc`.
  - **Standalone continuation slope**: **`44.75 TF`** (`39.3 GB/s` DRAM) on `f_mp4_np8_34_26_a2` (`M=16384, N=1024, K=3072, MP=4, NP=8, ks=(34,34,34,26), passes=3`, flipped A/W).
  - **72L Prefill Interleaved A/B (`B=32768`, `gpu_busy=0%` warm)**:
    - **Warm `k3584+p256`**: `3,007.9 tok/s` (`332.5 us/tok`, dense `42.96 TF`) vs `7074678` baseline `3,039.1 tok/s` (`329.0 us/tok`, dense `43.82 TF`) (**`-1.0%` warm** due to 3x more dispatches `2,248` vs `749` at `nb<=256`).
    - **Warm `k4096+p256`**: `2,963.9 tok/s` (`337.4 us/tok`, dense `42.95 TF`) vs baseline `2,987.3 tok/s` (`334.8 us/tok`, dense `43.58 TF`) (**`-0.8%` warm**).
    - **Cold `k3584+p256` (`10,686` slabs = `35.72 GB` SN5000S `O_DIRECT`)**: **`2,592.3 tok/s`** (`12.641 s` TTFT, dense `42.94 TF`, NVMe `5.22 GB/s`) vs baseline `2,523.6 tok/s` (`12.985 s` TTFT, dense `41.18 TF`, NVMe `4.53 GB/s`) (**`+2.72%` faster cold!**).
    - **Cold `k4096+p256` (`35.72 GB` SN5000S `O_DIRECT`)**: **`2,541.7 tok/s`** (`12.892 s` TTFT, dense `42.95 TF`, NVMe `5.21 GB/s`) vs baseline `2,504.6 tok/s` (`13.083 s` TTFT, dense `42.77 TF`, NVMe `4.29 GB/s`) (**`+1.48%` faster cold!**).
  - **Why cold improves while warm is -1.0%**: Cascade dense uses `~39 GB/s` DRAM vs legacy `v3` `m49152`'s `~48 GB/s`, leaving DRAM headroom for concurrent `io_uring` `O_DIRECT` NVMe streaming (`5.22 GB/s` vs `4.53 GB/s`, `0%` dense degradation under 35.72 GB NVMe load).
  - **Why dense stopped at `44.75 TF` (not `52-56 TF`)**: At `K=3072` (`passes=3`, `ks=(34,34,34,26)`), `MP=4` hits the `W`-stream MemTile->Core rate (`36/4 = 9.0 B/MMA` vs `~7.7 B/cyc`), while `MP>=5` at `passes=3` overflows Core SRAM (`64 KiB`) and `passes=4` (`ks=(26,26,26,18)`) increases Tail C load/store pass overhead (`41.54 TF`).

- **4-Row Hardware Cascade 2:4 Sparse `w2` (`85-105 TF` target: COMPILER-BLOCKED)**:
  - Verified against all `loom-compile` binaries on this machine:
    - `hrx-v` (`patch-audit/hrx-v`): has HRX patch 0013 (`constrain.stage`, `constrain.leaf_sync`, `schedule(locked)`, `LOOM_EXP_PANEL_GROUPS`), **lacks** `mmul/mma.bfp16ebs8.sparse.ey_qex` and `vldb.pop.bfp16ebs8.sparse` (`unknown low asm mnemonic`).
    - `loom-main` (`Scratch/loom-main`): has `mmul/mma.bfp16ebs8.sparse.ey_qex` and `vldb.pop.bfp16ebs8.sparse`, **lacks** HRX patch 0013 (`constrain.stage`, `constrain.leaf_sync`):
      - `abi(array_program)` on 32 cores fails with `XDNA/006: the array has no remaining shim memory-to-stream DMA channel` (32 weight channels > 16 Shim MM2S channels without MemTile staging).
      - `v3` `pipeline.def` with `vmov.scd.acc` fails with `XDNA/051: XDNA worker realization requires an independently assigned compute tile for each instruction-executing strand` because `vmov.scd.acc` clears `destination_exclusive` in `v3` alias analysis.
  - Tested non-cascade `v3` `w2` optimizations in `loom-main` (`m_blk=5/6 k_blk=256`: `55.7/53.4 TF`; `vlda.convert/vst.convert`: `60.5 TF`; `N=1024 mt_a_cap=1 align(64)`: `54.0 TF`); all were slower than `7074678`'s `m_blk=3 k_blk=512 N=768 align(4096)` (`66.06 TF` `k3584+p256` / `59.30 TF` `k4096+p256`), which is retained unchanged.

## 2. Live Interleaved A/B Results (`B=32768`, 72L Prefill)

| Run | Mode | `tok/s` | `us/tok` | Dense TF | W2 TF | GDP `us/tok` | NVMe | Delta vs Base |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Warm `k3584+p256` | `7074678` Base (mean 2) | `3,039.1` | `329.0` | `43.82` | `66.06` | `45.1` | - | - |
| Warm `k3584+p256` | Cascade Dense (mean 2) | `3,007.9` | `332.5` | `42.96` | `66.05` | `45.1` | - | `-1.0%` |
| Warm `k4096+p256` | `7074678` Base (mean 2) | `2,987.3` | `334.8` | `43.58` | `59.30` | `45.1` | - | - |
| Warm `k4096+p256` | Cascade Dense (mean 2) | `2,963.9` | `337.4` | `42.95` | `59.07` | `45.1` | - | `-0.8%` |
| Cold `k3584+p256` | `7074678` Base (35.72 GB) | `2,523.6` | `396.3` | `41.18` | `66.06` | `48.9` | `4.53 GB/s` | - |
| Cold `k3584+p256` | Cascade Dense (35.72 GB) | **`2,592.3`** | **`385.8`** | **`42.94`** | `66.05` | `45.1` | **`5.22 GB/s`** | **`+2.72%`** |
| Cold `k4096+p256` | `7074678` Base (35.72 GB) | `2,504.6` | `399.3` | `42.77` | `59.29` | `45.1` | `4.29 GB/s` | - |
| Cold `k4096+p256` | Cascade Dense (35.72 GB) | **`2,541.7`** | **`393.4`** | **`42.95`** | `59.29` | `45.1` | **`5.21 GB/s`** | **`+1.48%`** |

## 3. Verification & Redlines

- `tests/test_npu_cascade_gemm.py`: **2/2 PASS** (`cos = 0.9999372..0.9999381` across setup + continuation dispatches; async pipelined `m16384` verified).
- `tests/test_npu_4k_fuse.py`: **8/8 PASS** (`2,736.6 tok/s` @ `B=4096`, `cpu_wt=0 B`, `peak_rss=1178.4 MiB`).
- `tests/test_npu_100tf_mxfp4.py`: **6/6 PASS** (`cos_dq=0.9999940`, `p2_out=0.0`, `peak_rss=1596.9 MiB <= 2048 MiB`).
- Redlines: `kfd_fds=0`, `render_fds=0`, `cpu_wt_touched=0 B`, `peak_rss <= 1.60 GiB` (`<= 2.0 GiB` cap), `0` stray procs, `yet-another-halo-engine*` untouched.
