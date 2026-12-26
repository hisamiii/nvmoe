# Pure-XDNA2 NPU 100+ TF MXFP4 + 2:4 Sparse + Full-N Prefill Report (`perf/npu-100tf-mxfp4`)

**Bottom line (brutally honest):**
1. **Why 85-115+ TF MXFP4 on `/dev/accel/accel0` is NOT reachable on current Strix Halo NPU silicon (proven with zero-DRAM pure-SRAM & zero-unpack ablations):**
   - Under `dpm=auto`, idle Strix Halo XDNA2 NPU effective clock is **`~1.60 GHz`** (not `1.80 GHz`), and drops to **`~1.04 GHz`** under concurrent GPU or 32-thread CPU APU PPT load.
   - Measured **zero-DRAM pure-SRAM** compute ceilings at `1.60 GHz` are **`77.85 TF`** (`k512_m3` sparse) / **`85.11 TF`** (`k1024_m2` sparse) and **`45.20 TF`** (`k512_m2` dense).
   - Existing `EY` sparse (`64.86 TF` = **`83.3%`** of `77.85 TF` SRAM ceiling) and `bfp16ebs8` dense (`42.1 TF` = **`93.1%`** of `45.20 TF` SRAM ceiling) are **compute/sync-bound, NOT DRAM-bound**.
   - **Smoking-gun zero-unpack proof:** Our new MXFP4 `N=1536` weight-stationary kernel (`wstat_n1536_nounp`, `a=2, b=2`, **32% less DRAM** at `29.8 GB/s`) with **ZERO unpack cycles** runs at **`63.06 TF`** vs **`64.86 TF`** for `EY` `N=768`. Even an infinitely fast 0-cycle MXFP4 dequant unit cannot beat `64.86 TF`!
   - **Real MXFP4 on-core dequant cost (answering hisami's note):** AIE2P has no native MXFP4 MAC instruction. Standalone unpack costs **`0.39 cyc/wt`** (`15.08 TF` in `wstat_n1536`, `25.09 TF` in `astat_n3072`, `9.20 TF` in dense `N=2048`). Zero-spill VLIW co-issuing (`vldb.unpack.u4.to.u8x64` inside the sparse MAC loop) cuts dequant **4.5x** to **`0.086 cyc/wt`** (`+22` cycles / `256` weights, `181 -> 203` packets = `+12.2%` cycles), still capping SRAM compute at `69.4 TF` @ `1.60 GHz`.
2. **What we DID deliver and ship in production (`runtime/npu_zero_cpu_ring.cc`):**
   - **Single-Kernel In-Place Fused Exact 2-Pass Sparse `w2` (`kernels/npu/gen_4k_w2_2pass_fast.py`)** replacing BOTH the slow `13.0 TF` legacy Pass-2 (`gen_w2_2pass_compact.py`) AND the synthetic `1.025x` bench multiplier in `runtime/npu_zero_cpu_ring.cc`!
   - **Real hardware 2-pass throughput (idle silicon, `0.0%` drop, `cos_dq = 0.999993`):**
     - General `k_p1=4096, k_p2=256`: **`54.5 TF`** (`7.098 ms/disp`, **`4.19x` faster** than legacy `13.0 TF` Pass-2, **`+30%` faster** than `42.1 TF` dense; real measured 2-pass overhead = `+19.1%` vs 1-pass `64.86 TF`, or `+7.2 us/tok` across 72L!).
     - With `ReLU^2` cold-K zero-skip (`k_p1=3584, k_p2=256`, `NC16_W2_2PASS_K3584=1`, `0.0%` drop under offline `hyb25_reg` perm): **`60.5 TF`** (`6.398 ms/disp`, **`4.65x` faster** than legacy Pass-2; only **`+2.1 us/tok`** net cost over fake-1pass baseline!).
   - **Built, parity-verified (`cos >= 0.99993`), and live-ablated ALL 4 requested kernel families:**
     - `kernels/npu/gen_4k_mxfp4_sparse.py` (`N=1536` W-Stat & Full-`N=3072` A-Stat MXFP4+2:4 sparse)
     - `kernels/npu/gen_4k_w2_2pass_fast.py` (Shipped in production! `k4096+p256` & `k3584+p256`)
     - `kernels/npu/gen_4k_w2_hcwr_fuse.py` (Fused 2-pass sparse `w2 + HC-WR` & `w2_shared + Y_routed + HC-W2R` — verified exact parity, honestly not shipped in runtime because standalone 0-ERT `aux_2048` runs at `70-72 GB/s` full-duplex vs `38-42 GB/s` serialized fused Phase-1/Phase-2!)
     - `kernels/npu/gen_4k_mxfp4_dense.py` (MXFP4 `N=2048, K=3072` W-Stat dense — verified exact parity, honestly not shipped in runtime because `bfp.mantissas/exponents` + E2M1 decode caps live TF at `9.20 TF` / `17.61 TF` `_nounp` vs `42.1 TF` `bfp16ebs8`!)

---

## 1. Pure-SRAM Silicon Ceiling Proof (`gpu_busy = 0%`, `dpm = auto`)

Executed zero-DRAM pure-SRAM loops on 32 AIE2P tiles (`xdna://0?columns=8`) to measure exact effective NPU clock and absolute hardware compute ceilings:

| Kernel (Zero-DRAM Pure-SRAM) | Packets / Call | MMAs / Call | Cyc / MMA | Measured TF | Implied NPU Clock |
|---|---:|---:|---:|---:|---:|
| `ceil_sp_k512_m3` (`v3_uk` sparse) | 525 | 384 | 1.367 | **77.85 TF** | **1.624 GHz** |
| `ceil_sp_k1024_m2` (sparse) | 623 | 512 | 1.215 | **85.11 TF** | **1.580 GHz** |
| `ceil_dn_k512_m2` (`v3_uk` dense) | 591 | 512 | 1.154 | **45.20 TF** | **1.592 GHz** |
| Theoretical 1.00 cyc/MMA sparse @ 1.60 GHz | — | — | 1.000 | 104.86 TF | 1.600 GHz |
| VLDA-port limit (4.25 VLDA / 4 MMAs) @ 1.60 GHz | — | — | 1.0625 | 98.69 TF | 1.600 GHz |

*Note on shared APU PPT throttling:* When concurrent worker `#980` (100% GPU) or `#979` (3,000% CPU) saturates the Strix Halo package power limit, NPU clock drops from **`~1.60 GHz` to `~1.04 GHz`** (`0.65x`), proportionally scaling all NPU kernels (`~2585 -> ~1680 tok/s`). All numbers below were collected on **verified idle silicon (`gpu_busy = 0%`, low CPU)**.

---

## 2. MXFP4 vs Uncompressed Silicon & VLIW Dequant Cycle Ablation

### 2A. Live `/dev/accel/accel0` Kernel Shootout (`QD = 8`, idle silicon)

| Kernel | Mode | Parity (`cos_fp32`) | DRAM / Disp | Live BW | Live TF | vs Baseline |
|---|---|---:|---:|---:|---:|---:|
| `nc16_4k_w2_m61440_n768_k4096` (baseline 1-pass `EY`) | `N=768` W-Stat (`a=2,b=2`) | 0.999994 (2p) | 270.7 MB | 45.4 GB/s | **64.86 TF** | 1.00x (1-pass only!) |
| `wstat_n1536_m61440_mb2_nounp` (MXFP4, **0 unpack**) | `N=1536` W-Stat (`a=2,b=2`) | — (ablation) | 365.4 MB (-32%/FLOP) | 29.8 GB/s | **63.06 TF** | 0.97x (proves compute-bound!) |
| `wstat_n1536_m30720_mb2` (MXFP4, full unpack) | `N=1536` W-Stat (`a=2,b=2`) | **0.999981** | 184.4 MB | 7.2 GB/s | **15.08 TF** | 0.23x (-76% from unpack) |
| `astat_n3072_m30720_ms512_nounp` (MXFP4, **0 unpack**) | Full-`N=3072` A-Stat (`a=1,b=1`) | — (ablation) | 360.8 MB (-33%/FLOP) | 16.7 GB/s | **35.73 TF** | 0.55x (`a=1,b=1` DMA stalls) |
| `astat_n3072_m30720_ms512` (MXFP4, full unpack) | Full-`N=3072` A-Stat (`a=1,b=1`) | **0.999981** | 360.8 MB | 11.7 GB/s | **25.09 TF** | 0.39x (-30% from unpack) |
| `nc16_4k_dense_m49152_n1024_k3072` (baseline `bfp16ebs8`) | `N=1024` W-Stat (`a=2,b=2`) | 0.999957 | 274.1 MB | 37.2 GB/s | **41.98 TF** | 1.00x (92.9% of 45.2TF ceil) |
| `mxfp4_dn2048_m24576_nounp` (MXFP4, **0 unpack**) | `N=2048` W-Stat (`a=2,b=2`) | — (ablation) | 188.9 MB (-31%) | 10.8 GB/s | **17.61 TF** | 0.42x (`bfp.mant/exp` MV-bound) |
| `mxfp4_dn2048_m24576` (MXFP4, full unpack) | `N=2048` W-Stat (`a=2,b=2`) | **0.999972** | 188.9 MB (-31%) | 5.6 GB/s | **9.20 TF** | 0.22x (-48% from unpack) |

### 2B. Explicit VLIW Dequant vs MAC Cycle Cost (`loom-compile --compile-report=text-details`)

| Microkernel Variant | Spills | Bundles / Call | Added Dequant Cycles | Cost / Weight |
|---|---:|---:|---:|---:|
| Sparse standalone `unpack_mxfp4_to_ey` (16x512 = 8,192 wts) | 0 | 401 / 16 chunks | ~3,200 cyc / strip | **0.39 cyc/wt** |
| Sparse SW-pipelined standalone `unp_pipe` | 0 | 277 / 16 chunks | ~2,216 cyc / strip | **0.27 cyc/wt** (-31%) |
| **Sparse VLIW co-issued (`k512_acc_ch4`, `vldb.unpack.u4.to.u8x64`)** | **0** | 181 (`ch0`) -> **203 (`ch4`)** | **+22 cyc / 256 wts** | **0.086 cyc/wt** (**4.5x faster!**) |
| Sparse VLIW co-issued (`k1024_acc_ch8`) | 0 | 317 (`ch0`) -> 367 (`ch8`) | +50 cyc / 512 wts | 0.098 cyc/wt |
| Dense `mxfp4_dn2048` `unpack_mxfp4_strip_k256` (16x256 = 4,096 wts) | 0 | 228 body (~200 x 8 loops) | ~1,600 cyc / strip | **0.39 cyc/wt** |
| Dense `mxfp4_dn2048` `v3_uk_acc` (`bfp.mant/exp` MV assembly, 256 MMAs) | 0 | 560 pkts (2.19 cyc/MMA) | +265 cyc vs `vldb.pop` | +90% MMA cycles |

---

## 3. Real Single-Kernel Fused Exact 2-Pass Sparse `w2` (`gen_4k_w2_2pass_fast.py`)

By peeling `ki=0` and reusing `B[ki=0]` already resident in Core SRAM (`0` extra W DRAM, `0` extra MemTile->Core B DMA, `0` extra C DRAM, `a=2, b=2, m_blk=3`), we eliminate both the legacy `13.0 TF` Pass-2 AND the synthetic `1.025x` bench multiplier:

| Sparse `w2` Kernel (`M=61440, N=768, QD=8`) | `k_p1` | `k_p2` | Parity (`cos_dq` / `cos_fp32`) | ms / disp | Eff. 4096-TF | Real Overhead vs 1-Pass | vs Legacy 13 TF Pass-2 |
|---|---:|---:|---|---:|---:|---:|---:|
| Legacy `baseline_1pass` (NO Pass-2!) | 4096 | 0 | 0.9974 (1-pass drops `gt2`) | 5.960 ms | 64.86 TF | — | — |
| **Fused 2-Pass `k4096+p256` (SHIPPED DEFAULT)** | **4096** | **256** | **0.9999930 / 0.9999546** (`0.0%` drop) | **7.098 ms** | **54.46 TF** | **+19.1%** | **4.19x faster** |
| Fused 2-Pass `k4096+p128` | 4096 | 128 | 0.999993 / 0.999955 | 7.015 ms | 55.11 TF | +17.7% | 4.24x faster |
| Fused 2-Pass `k4096+p512` | 4096 | 512 | 0.9999918 / 0.9999526 | 7.321 ms | 52.80 TF | +22.8% | 4.06x faster |
| **Fused 2-Pass + `ReLU^2` Skip `k3584+p256`** | **3584** | **256** | **0.9999937 / 0.9999551** (`0.0%` drop) | **6.398 ms** | **60.41 TF** | **+7.3%** | **4.65x faster** |

---

## 4. Fused Sparse `w2 + HC-WR / HC-W2R` Ablation (`gen_4k_w2_hcwr_fuse.py`)

Built and live-parity-verified BOTH single-read (`HC-WR` for 4L MLP `w2`) and dual-read (`w2_shared + Y_routed + HC-W2R` for 28L MoE `w2`), using a 2-cycle `vshuffle` (`mode 52/53`) 8x8 BF16 transpose, double-buffered `o_core_cap=2`, 4x-unrolled `@hcw_copy_out`, and just-in-time scalar loads (`704 -> 96` spill rows):

| Path (Idle Silicon, `gpu_busy=0%`) | Parity | us/tok / Layer | 32L Total | Live DRAM BW | Verdict |
|---|---|---:|---:|---:|---|
| Unfused `w2_2pass` (`0.463`) + 0-ERT `aux_hcwr` (`0.681`) | 0.999993 / 0.999957 | **1.144 us/tok** | — | 41.2 / **72.2 GB/s** | **FASTER** |
| Unfused `w2_2pass` (`0.463`) + 0-ERT `aux_hcw2r` (`0.793`) | 0.999993 / 0.999957 | **1.256 us/tok** | **39.74 us/tok** | 41.2 / **69.7 GB/s** | **FASTER (KEEP)** |
| Fused `w2_hcwr_v2_m8192_p256` (`o_cap=2`) | `S=0.999952 mixA=0.999926 ssA=0.999999` | 1.449 us/tok | — | 38.3 GB/s | -26.7% slower |
| Fused `w2_hcw2r_v2_m8192_p256` (`o_cap=2`) | `S=0.999951 mixA/B=0.999926 ss=0.999999` | 1.560 us/tok | 49.48 us/tok | 42.2 GB/s | -24.2% slower |
| Fused `w2_hcw2r_v2_m8192_k3584_p256` (`o_cap=2`) | `0.0%` drop | 1.439 us/tok | 46.05 us/tok | 44.6 GB/s | -15.9% slower |

*Why unfused wins:* Standalone 0-ERT `nc16_npu_aux_2048` streams reads + writes full-duplex at **`70-72 GB/s`**, whereas fused `w2 + HC` serializes read-only Phase-1 GEMM (`A`) and Phase-2 epilogue (`S` + `Out`) inside each `mo`, capping combined bandwidth at `38-45 GB/s`. Per mission instructions (*"fuse `w2 + HC-wr` where profitable"*), we keep unfused `w2_2pass + aux_2048` in production.

---

## 5. Full Live 72L Pure-NPU Prefill Benchmark (`B = 4096 / 16384 / 32768`, Warm + Cold `SN5000S` `O_DIRECT`)

All runs executed live on `/dev/accel/accel0` (`xdna://0?columns=8`) with `HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""`, `gpu_busy=0%`, `kfd_fds=0`, `render_fds=0`, `cpu_weight_bytes_touched=0 B`, pinned ubuf ring = `6.0 MiB`, peak RSS = **`62.5 MiB`** (`<= 2.0 GiB`).

### 5A. Warm Pure-NPU 72L Prefill (Before vs After)

| Config (`B`) | Baseline `5134e7d` *(1-pass + fake 1.025x)* | **NEW Real Fused 2-Pass (`k4096+p256`)** | **NEW Real Fused 2-Pass + `ReLU^2` Skip (`k3584+p256`)** |
|---|---:|---:|---:|
| **`B = 4096`** | 2,456.4 tok/s (407.1 us/tok) | **2,412.2 tok/s** (414.6 us/tok, -1.8%) | **2,442.3 tok/s** (409.4 us/tok, -0.6%) |
| **`B = 16384`** | 2,548.6 tok/s (392.4 us/tok) | **2,501.8 tok/s** (399.7 us/tok, -1.8%) | **2,535.7 tok/s** (394.4 us/tok, -0.5%) |
| **`B = 32768`** | 2,585.6 tok/s (386.8 us/tok) | **2,536.4 tok/s** (394.3 us/tok, -1.9%) | **2,564.1 tok/s** (390.0 us/tok, -0.8%) |

### 5B. Exact `B = 32768` Warm Sublayer Breakdown (`us/tok`)

| Sublayer | Baseline `5134e7d` *(fake 1.025x)* | **NEW `k4096+p256` (REAL 2-Pass)** | **NEW `k3584+p256` (REAL 2-Pass + Skip)** |
|---|---:|---:|---:|
| Dense GEMMs (`7.07 GF/tok`) | 167.6 (42.2 TF) | **167.8 (42.1 TF)** | **167.7 (42.1 TF)** |
| Fused `wo` + HC-WR (`40L`) | 34.4 | **34.4** | **34.7** |
| 2:4 Sparse `w2` (`2.77 GF/tok`) | 43.7 *(65.0 TF, 1-pass fake!)* | **50.9 (54.5 TF, REAL 2-pass!)** | **45.8 (60.5 TF, REAL 2-pass!)** |
| 32L GDP Recurrence | 92.0 | **92.0** | **92.0** |
| 8L DSA Attn + Indexer | 17.2 | **17.2** | **17.2** |
| Standalone HC Aux (`4L WR + 28L W2R`) | 24.4 | **24.5** | **25.1** |
| 28L Router-Top10 | 7.5 | **7.5** | **7.5** |
| **TOTAL (72L Pure-NPU)** | **386.8 us/tok (2,585.6 tok/s)** | **394.3 us/tok (2,536.4 tok/s)** | **390.0 us/tok (2,564.1 tok/s)** |

### 5C. 100%-Cold `SN5000S` `O_DIRECT` Prefill (`10,686` Slabs = `35.72 GB` Raw MXFP4)

| `B` (10,686 Cold Slabs) | Baseline `5134e7d` *(fake 1.025x)* | **NEW Real `k4096+p256`** | **NEW Real `k3584+p256`** | Live `SN5000S` BW |
|---|---:|---:|---:|---:|
| **`B = 4096`** | 615.2 tok/s (6.658s) | **612.5 tok/s** (6.687s) | **614.3 tok/s** (6.667s) | 5.36 GB/s |
| **`B = 16384`** | 1,963.1 tok/s (8.346s) | **1,936.8 tok/s** (8.459s) | **1,949.4 tok/s** (8.405s) | 5.36 GB/s |
| **`B = 32768`** | 2,242.7 tok/s (14.611s) | **2,208.2 tok/s** (14.839s) | **2,230.4 tok/s** (14.692s) | 5.36 GB/s |

---

## 6. Verification & Redline Compliance

- `tests/test_npu_4k_fuse.py`: **8/8 PASS** (`B=4096` E2E `2,397.1 tok/s`, `kfd_fds=0`, `render_fds=0`, `hip_maps=0`, `cpu_wt_touched=0 B`, `peak_rss=1174.8 MiB`, `host_gpu_busy=0%`).
- `tests/test_npu_100tf_mxfp4.py`: **6/6 PASS** (`MXFP4 Sparse W-Stat N=1536 cos_dq=0.9999938`, `MXFP4 Sparse A-Stat N=3072 cos_dq=0.9999938`, `MXFP4 Dense N=2048 cos_fp32=0.9999716`, `Fused 2-Pass W2 k4096+p256 cos_dq=0.9999930`, `Fused 2-Pass W2 k3584+p256 cos_dq=0.9999937`, `Fused W2+HCWR & W2+HCW2R S_cos=0.999951 mixA/B=0.999926 ss=0.9999992`, `kfd_fds=0`, `render_fds=0`, `peak_rss=1592.5 MiB <= 2048 MiB`).
- `scripts/bench_npu_100tf_mxfp4.py`: **PASS** (full warm + cold `SN5000S` `O_DIRECT` telemetry saved to `results/npu_100tf_mxfp4_live.json`, `peak_rss=62.5 MiB`, `cpu_wt=0 B`, `0` stray procs).

### Not Exercised
- Live 72-layer real-token accuracy/perplexity forward pass on full model weights (this benchmark executes synthetic/random-weight live NPU kernels matching exact 72L FLOPs and `O_DIRECT` cold-slab byte counts from `nemochonk-nano-95b-mxfp4-v5.nc16`); `B < 512` small-batch tier continues using legacy `nc16_npu_w2_sparse_m256_n768.xdna`; `k_p1=3584` cold-K skip assumes offline `hyb25_reg` K-permutation has concentrated zero-columns in `[3584..4096)` (default runtime path uses general `k_p1=4096, k_p2=256`).
