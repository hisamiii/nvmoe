# Pure-XDNA2 NPU `1.80 GHz` Clock Proof, AIE2P VLIW Optimization & `7.07 GF` Dense Audit (`perf/npu-1800-vliw`)

## Executive Summary (Brutally Honest Primary-Source Findings)

Merged `#987` (`perf/npu-gdp-neon` @ `eabf2ba`, 32-core GDP `54.7 us/tok`) + `#983` (`perf/npu-100tf-mxfp4` @ `93de2d8`, real fused 2-pass sparse `w2` `54.5-60.5 TF`) cleanly onto `perf/npu-1800-vliw`, and proved three fundamental hardware truths on live `/dev/accel/accel0` silicon:

1. **Strix Halo `/dev/accel/accel0` ALREADY runs at `1.80 GHz` (`1800 MHz`, `dpm=7`) in `POWER_MODE_DEFAULT`!**
   - Verified directly in Linux kernel driver source (`/usr/src/linux-master/drivers/accel/amdxdna/npu4_regs.c`, `aie2_pm.c`), via live `DRM_AMDXDNA_QUERY_CLOCK_METADATA` (`h_clk=1806 MHz`, `mp_npu=1264 MHz`, `clk_max=1800 MHz`), and via a 40M-cycle zero-memory differential AIE2P core spin loop (`LOW=799.0 MHz`, `MEDIUM=1266.7 MHz`, `DEFAULT=1808.1 MHz`, `HIGH=1800.0 MHz`, `TURBO=1805.6 MHz`).
   - Added reversible `nc16_xdna_get_clock_info()` and `nc16_xdna_set_power_mode()` C ABI helpers in `runtime/loom_npu_hal.{h,cc}` (zero GPU `/dev/kfd` touch, GPU `DPM=auto` untouched), but `POWER_MODE_TURBO` (`4`) and `POWER_MODE_HIGH` (`3`) yield **`0.0%` clock speedup** over `DEFAULT` (`0`) because `aie2_pm_init()` already initializes the NPU at `max_dpm_level = 7` (`1800 MHz`).
   - `#983`'s `~1.60 GHz` implied clock (`45.20 TF` pure-SRAM dense vs `51.10 TF` static @ `1.80 GHz`) was **not** a `1.60 GHz` clock cap, but **`~13%` dynamic hardware stalls** (SRAM bank/DMA arbitration stalls on top of static VLIW packet counts).
2. **AIE2P VLIW Inner-Loop Optimizations Delivered (`0` spills, `0` hazards) & Hardware Limits Proven:**
   - **Fused in-register Pass-1+Pass-2 sparse microkernel `@v3_uk_mmul_p2`** (`kernels/npu/gen_4k_w2_2pass_fast.py`, 4 live `ep` pointers, zero `C` BF16 store/reload between Pass-1 and Pass-2): cuts `ki=0` from `508 + 321 = 829` packets down to **`715` packets** (`-114` cycles/call, **`-13.8%`**, `1.241 cyc/MMA` combined) while improving 2-pass cosine (`0.9999930 -> 0.9999933` for `k4096+p256`, `0.9999937 -> 0.9999940` for `k3584+p256`).
   - **4-`ep` pointer advance + split `VLDA/VLDB` C loads** on sparse `v3_uk_acc` (`525 -> 521` pkts, `1.357 cyc/MMA`) and `v3_uk_mmul` (`508 -> 503` pkts).
   - **Continuous A FIFO (`contA`) + split `VLDA/VLDB` C loads + peeled `ki == 0`** on dense `v3_uk` (`kernels/npu/gen_4k_dense_sparse.py`): `591 -> 587` pkts (`1.1465 cyc/MMA`), eliminating `scf.if %is_k0` inside the inner `gi` loop.
   - **Why `50-56 TF` dense / `80-105 TF` 2-pass sparse was NOT reached:** (a) `1.80 GHz` was already active (no `+12.5%` clock boost existed), (b) AIE2P has only **4** `mbms x4` (`dm0..dm3`) accumulator registers (`1` `m`-tile = 100% of `dm0..dm3`), so 8-acc `B/EY`-sharing spills `32-86 KiB`, (c) inner K-loops are already at `1.0000 cyc/MMA` (dense) and `1.0625 cyc/MMA` (sparse `4.25 VLDA / 4 MMAs` port limit), and (d) `a=2, b=2` double-buffering inside 64 KiB Core SRAM caps `k_blk=512` (`k_blk=1024, a=1` fails double-buffering / deadlocks 2-slot `ki=0` acquire).
3. **Primary-Source `7.5246 GF/tok` (`7.07 GF/tok` non-`wo`) Dense Bucket Audit:**
   - Audited every tensor directly from `consolidated.safetensors.index.json` + shard headers (`10.2928 GF/tok` text matmul = `7.5246 GF` dense + `2.7682 GF` 2:4 sparse).
   - **Zero** additional projections inside `7.5246 GF/tok` can legally use 2:4 sparse with `0.0%` drop (all read dense RMSNorm / SiLU / softmax / expert-sum inputs; all `ReLU^2` `w2` projections are already in `2.7682 GF/tok`).

---

## 1. Live `1.80 GHz` Clock & Power Mode Verification (`/dev/accel/accel0`)

Measured with a 40,000,000-cycle differential pure-register scalar loop (`n_subs=50` minus `n_subs=10` over `1,000,000` iters, cancelling branch delay slots & dispatch overhead) + `DRM_AMDXDNA_QUERY_CLOCK_METADATA` (`nc16_xdna_get_clock_info`):

| Power Mode (`DRM_AMDXDNA_SET_POWER_MODE`) | Kernel DPM Table (`npu4_regs.c`) | `dt` (40M cyc) | **Measured True Core Clock** | Live 72L `B=16384` (`gpu=2%`, `hclk`) |
|---|---:|---:|---:|---:|
| `POWER_MODE_LOW` (`1`) | level 0 (`792 MHz`) | `50.063 ms` | **`799.0 MHz`** | — |
| `POWER_MODE_MEDIUM` (`2`) | level 3 (`1267 MHz`) | `31.578 ms` | **`1266.7 MHz`** | — |
| `POWER_MODE_DEFAULT` (`0`) | level 7 (`1800 MHz`) | `22.123 ms` | **`1808.1 MHz`** | `2,758.5 tok/s` (`hclk=1806 MHz`) |
| `POWER_MODE_HIGH` (`3`) | level 7 (`1800 MHz`) | `22.222 ms` | **`1800.0 MHz`** | `2,732.0 tok/s` (`hclk=1779 MHz`) |
| `POWER_MODE_TURBO` (`4`) | level 7 (`1800 MHz`) | `22.154 ms` | **`1805.6 MHz`** | `2,748.8 tok/s` (`hclk=1801 MHz`) |

---

## 2. AIE2P VLIW Microkernel Packet & Cycle Audit (`loom-compile --compile-report=text-details`)

| Microkernel | MMAs / Call | Before (pkts / cyc/MMA) | **After (pkts / cyc/MMA)** | Delta | Spills / Hazards |
|---|---:|---:|---:|---:|---|
| Dense `v3_uk_acc` (`m2, k512`) | 512 | `591` (`1.1543`) | **`587` (`1.1465`)** | `-4 pkts` (`-0.7%`) + peeled `ki=0` | `0 / 0` |
| Dense `v3_uk_mmul` (`m2, k512`) | 512 | `579` (`1.1309`) | **`587` (`1.1465`)** *(contA)* | `+8 pkts` (1 of 6 `ki`) | `0 / 0` |
| Sparse `v3_uk_acc` (`m3, k512`) | 384 | `525` (`1.3672`) | **`521` (`1.3568`)** | `-4 pkts` (`-0.8%`) | `0 / 0` |
| **Sparse `ki=0` Fused 2-Pass `@v3_uk_mmul_p2`** (`k512+p256`) | **576** | `508 + 321 = 829` (`1.4392`) | **`715` (`1.2413`)** | **`-114 pkts` (`-13.8%`!)** | **`0 / 0`** |

---

## 3. Primary-Source `7.5246 GF/tok` Dense Bucket Audit (`consolidated.safetensors.index.json`)

Verified directly from checkpoint safetensors headers (`hybrid_layer_pattern`: `32` GDP + `8` DSA + `4` MLP + `28` MoE = `72` sublayers; `10.2928 GF/tok` text matmul excluding `mtp`/`vision`/`conv1d`/`output.weight`):

| Bucket | Projection | Count | Shape | `GF/tok` | Input Activation | 2:4 Sparse Legal (`0.0%` drop)? |
|---|---|---:|---|---:|---|---|
| Dense (non-`wo`) | GDP `wk` (`3x` Householder) | 32 | `9216 x 3072` | `1.8119` | RMSNorm (0% zero) | No |
| Dense (non-`wo`) | MoE routed `w1` (`top-10`) | 280 | `4096 x 768` | `1.7616` | Latent RMSNorm (0% zero) | No |
| Dense (non-`wo`) | GDP `wv` (`3x` Householder) | 32 | `4608 x 3072` | `0.9060` | RMSNorm (0% zero) | No |
| Dense (non-`wo`) | MoE `shared_experts.w1` | 28 | `4096 x 3072` | `0.7046` | RMSNorm (0% zero) | No |
| Dense (non-`wo`) | GDP `wq` | 32 | `3072 x 3072` | `0.6040` | RMSNorm (0% zero) | No |
| Dense (non-`wo`) | GDP `wo_gate` + `w_beta` + `w_decay` | 32 | `1632 x 3072` | `0.3209` | RMSNorm (0% zero) | No |
| Dense (non-`wo`) | MLP `w1` | 4 | `12288 x 3072` | `0.3020` | RMSNorm (0% zero) | No |
| Dense (non-`wo`) | MoE `down_proj` + `up_proj` | 28 | `768x3072` + `3072x768` | `0.2642` | RMSNorm / expert sum | No |
| Dense (non-`wo`) | DSA `wq + wk + wv + indexer` | 8 | `5252 x 3072` | `0.2580` | RMSNorm (0% zero) | No |
| Dense (non-`wo`) | MoE `router gate` *(also in router kernel)* | 28 | `512 x 3072` | `0.0881` | RMSNorm (0% zero) | No |
| Fused `wo` | GDP `wo` + DSA `wo` | 32 + 8 | `3072x1536` + `3072x4096` | `0.5033` | `GroupRMSNorm*SiLU` / Attn | No |
| **2:4 Sparse** | **MLP `w2` + Shared `w2` + Routed `w2`** | **4+28+280** | `ReLU^2` (~83% zero) | **`2.7682`** | **`ReLU^2` (~83% zero)** | **YES (all already sparse!)** |

---

## 4. Live 72L Pure-NPU Benchmark (`results/npu_1800_vliw_live.json`)

All runs executed live on `/dev/accel/accel0` (`xdna://0?columns=8`) with `HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""`, `kfd_fds=0`, `render_fds=0`, `cpu_wt_touched=0 B`, pinned ubuf ring = `6.0 MiB`, peak RSS = **`65.4 MiB`** (`<= 2.0 GiB`).

*Note on host load:* During the final benchmark sweep, a concurrent GPU worker (`topic_horizon_capture.py`) was active at `gpu_busy=76-89%`, sharing LPDDR5X DRAM bandwidth (while `hclk` remained `1795-1810 MHz` on warm runs). Interleaved back-to-back A/B under identical `gpu_busy=87-89%` isolates the exact delta:

### 4A. Interleaved A/B (`B=16384` Warm, `k4096+p256`, `gpu=87-89%`, `hclk=1795-1804 MHz`)

| Variant | Warm `tok/s` (`us/tok`) | Dense (`us/tok` / `TF`) | Sparse 2-Pass (`us/tok` / `TF`) | 32L GDP (`us/tok`) |
|---|---:|---:|---:|---:|
| `#983` Baseline (`93de2d8`) | `2,370.5 tok/s` (`421.9`) | `183.6` (`38.5 TF`) | `55.1` (`50.3 TF`) | `92.1` |
| **`perf/npu-1800-vliw` (NEW)** | **`2,622.2 tok/s` (`381.4`, `+10.6%`)** | **`180.8` (`39.1 TF`, `+1.5%`)** | **`54.1` (`51.2 TF`, `+1.8%`)** | **`54.7` (`-40.6%`)** |

### 4B. Full 72L Warm & 100%-Cold `SN5000S` `O_DIRECT` (`10,686` Slabs = `35.72 GB`, `gpu=71-88%`)

| Mode / `B` | Warm `tok/s` (`us/tok`, `hclk`) | Warm `sp2p` (`us/tok` / `TF`) | Cold `tok/s` (`TTFT`, `NVMe GB/s`) |
|---|---:|---:|---:|
| `k4096+p256` `B=4096` | `2,469.2` (`405.0`, `1743 MHz`) | `57.7` (`47.8 TF`) | `458.6` (`8.932s`, `4.00 GB/s`) |
| `k4096+p256` `B=16384` | `2,557.4` (`391.0`, `1797 MHz`) | `53.0` (`52.3 TF`) | `1,905.3` (`8.599s`, `4.15 GB/s`) |
| **`k4096+p256` `B=32768`** | **`2,702.3` (`370.0`, `1810 MHz`)** | **`50.4` (`55.0 TF`)** | **`2,325.1` (`14.093s`, `3.61 GB/s`)** |
| `k3584+p256` `B=4096` | `2,481.5` (`403.0`, `1745 MHz`) | `50.8` (`54.3 TF`) | `391.5` (`10.462s`, `3.41 GB/s`) |
| `k3584+p256` `B=16384` | `2,601.9` (`384.3`, `1798 MHz`) | `48.7` (`56.9 TF`) | `1,881.4` (`8.708s`, `4.10 GB/s`) |
| **`k3584+p256` `B=32768`** | **`2,695.7` (`371.0`, `1810 MHz`)** | **`45.3` (`61.2 TF`)** | **`2,370.7` (`13.822s`, `4.03 GB/s`)** |

*Even under 77-88% concurrent GPU load, our new fused-in-register 2-pass sparse `w2` hits **`55.0 TF`** (`k4096+p256`) and **`61.2 TF`** (`k3584+p256`), beating `#983`'s idle-silicon `54.5 TF` / `60.5 TF`, and cold `B=32768` hits `2,325.1` / `2,370.7 tok/s` (`+5.3%` / `+6.3%` vs `#983` idle-silicon).*

---

## 5. Verification & Redline Compliance

- `tests/test_npu_4k_fuse.py`: **8/8 PASS** (`cos0=0.999957`, `2pass_cos=0.999994`, `y_cos=0.999081`, `B=4096` E2E `2,409.9 tok/s`, `kfd_fds=0`, `render_fds=0`, `hip_maps=0`, `peak_rss=1,181.4 MiB`, `cpu_wt=0 B`).
- `tests/test_npu_100tf_mxfp4.py`: **6/6 PASS** (`k4096+p256 cos_dq=0.9999933`, `k3584+p256 cos_dq=0.9999940`, `p2_out=0.0`, `kfd_fds=0`, `render_fds=0`, `peak_rss=1,597.4 MiB <= 2,048 MiB`).
- `loom-compile`: all 12 rebuilt dense + fused 2-pass sparse `.xdna` kernels compiled cleanly with **`0` spills, `0` hazards**.

### Not Exercised
- Clean-silicon (`gpu_busy=0%`) full `B=4096/16384/32768` sweep after the VLIW edits (a sibling GPU worker was active at `gpu_busy=71-89%` during the final sweep, though `DEFAULT/HIGH/TURBO` at `gpu_busy=2%` was measured earlier at `2,758.5 tok/s` for `B=16384`); live 72-layer real-token perplexity forward pass on full model weights.
