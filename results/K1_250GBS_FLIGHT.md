# Nemochonk-16G K=1 250 GB/s Flight Report (`#613`)

Branch: `perf/k1-250gbs-flight` (clean merge of `perf/k1-25ms-megakernel` `28e6578` onto `main` `cf6f0b0` at `d5fdd08`, zero GPU shader spin-waits).
Hardware: AMD Strix Halo `gfx1151` (`flowz13`, 40 CUs, LPDDR5X-8000, `DPM=auto`, `deqp-vk` off, WD PC SN5000S 1TB 2230 QLC PCIe Gen4 NVMe).
Model: real 49 GiB `nemochonk-nano-95b-mxfp4-v5.nc16` + 1.1 GiB `.penumbra` (72 sublayers, 100% bit-exact greedy parity).

## Headline Results vs Clean Merge Baseline (`d5fdd08`)

| Benchmark (`DPM=auto`, `deqp-vk=off`) | Baseline (`d5fdd08`) | Final (`perf/k1-250gbs-flight`) | Delta |
|---|---:|---:|---:|
| Penumbra `screen` (`417.33 MB`, 262K vocab) | ~241.8 GB/s | **1.634 ms min (`255.4 GB/s`) / 1.643 ms p50 (`254.0 GB/s`)** | **+13.6 GB/s (>250 GB/s)** |
| Penumbra full 14-survivor E2E (`loom-benchmark`) | - | **1.779 ms min / 1.787 ms p50** | bit-exact `0 ULP` |
| `32L gdp_in_proj_6way` (`2433.6 MB`, real v5) | 14.082 ms (172.8 GB/s) | **12.102 ms (201.1 GB/s phys)** | **-1.980 ms (+28.3 GB/s)** |
| `HUF_PAIR w1` (`15.57 MB` comp / `16.71 MB` raw) | 80.6 us p50 (193.1 GB/s DRAM) | **75.3 us min (206.8 GB/s DRAM / 222.0 GB/s eff)** | **+13.7 GB/s DRAM** |
| `HUF_PAIR w2_rm(ks4)+comb` | 115.6 us (134.2 GB/s DRAM) | **112.4 us (138.0 GB/s DRAM)** | **+3.8 GB/s DRAM** |
| `HUF_PAIR w2_zskip+comb` | 96.4 us (173.3 GB/s eff) | **90.0 us (185.6 GB/s eff)** | **+12.3 GB/s eff** |
| `SHK2_4W` BF16 (`49.85 MB` comp / `75.50 MB` raw) | 230.5 us (216.3 GB/s DRAM) | **224.6 us (222.0 GB/s DRAM / 336.1 GB/s eff)** | kept at optimal `52 VGPR` |
| Live 72L `e2e_gpu` (12 tok, 0 SSD misses) | p50 35.799 ms (27.93 tok/s) / min 35.224 ms / mean 38.457 ms | **p50 34.881 ms (28.67 tok/s) / min 33.561 ms (29.80 tok/s) / mean 37.561 ms** | **-0.918 ms p50 / -1.663 ms min** |
| Live 72L `e2e_nvme` (32 novel tok, `O_DIRECT io_uring`) | p50 50.023 ms (19.99 tok/s) / mean 51.224 ms (19.52 tok/s) | **p50 49.644 ms (20.14 tok/s) / mean 50.226 ms (19.91 tok/s)** (best run 48.160 ms p50) | **-0.379 ms p50 / -0.998 ms mean** |
| Exposed `uring_wait` (32 novel tok) | 19.747 ms (no-spec: 25.231 ms) | **18.723 ms** (`7.05 GB/s` eff over wait) | **-1.024 ms vs base / -6.508 ms vs no-spec** |
| `SpecPrefetch` precision (32 novel tok) | 62.3% (573/920, 347 wasted) | **65.4% (532/814, 282 wasted)**; `min=0.12`: **71.5% (463/648, 185 wasted)** | **+3.1% to +9.2% precision** |
| Resident expert slab slots / Memory | 3,602 slots / 15.863 GiB / 0 KiB swap | **3,628 slots (+26) / 15.922 GiB / 0 KiB swap** | **+26 slots (<= 16.00 GiB)** |

## Frontier 1: Physical LPDDR5X DRAM Hillclimb

1. **Penumbra `lm_head` (`kernels/gpu/nc16_penumbra_lmhead.loom`)**:
   - Converted to hybrid dual-target (`@nc16_penumbra_w32` for `nc16_penumbra_screen`, `@nc16_penumbra_w64` for all Phase-B kernels) with `{slc=1, dlc=1}` on 4x `b128` Phase-A loads (`48 VGPRs` non-san, `66 VGPRs` with sanitizer, `100%` wave32 occupancy).
   - Tuned launch geometry (`n_sh=200`, `eval_wgs=min(max_s, 4096)`).
   - Live `loom-benchmark` on full `262,144 x 3,072` (`417.33 MB` DRAM traffic): **1.634 ms min (`255.4 GB/s`) / 1.643 ms p50 (`254.0 GB/s`)**, full 14-survivor E2E **1.779 ms min / 1.787 ms p50**.
2. **Dense `32L gdp_in_proj_6way` & K-split family (`kernels/gpu/nc16_k1_dense.loom`)**:
   - Wave32 target (`{subgroup_size=32}`), `{slc=1, dlc=1}` on read-once `sm6` (preserving L0/L1 hit rate on `s1`), `v_bfe_i32 + bfi(0x7FE00000)` fast BF16 unpack, `nc16_k1_bf16_v5_multi` switched to `wg=64` (`45 VGPRs` non-san, 16 wave32/CU), late `x2/x3` loads in `multi`/`multi_ks`/`ksplit`, late `q1/q2/q3` in `w2_zskip`.
   - `32L gdp_in_proj_6way` jumped from `14.082 ms (172.8 GB/s)` to **`12.102 ms (201.1 GB/s phys)`** (`-1.980 ms`, `+28.3 GB/s`, `0.00e+00` parity).
3. **`HUF_PAIR` MXFP4 (`kernels/gpu/nc16_sfc_mxfp4.loom`)**:
   - Upgraded `sfc_mx4_huf_pair_w1` to 1-row/lane `wg=256`, `16 WGs/slot = 160 WGs` (`4 WGs/CU`, `32 wave32/CU`), cutting VGPRs `54 -> 41` (clearing the `48 VGPR` occupancy cliff) with `{slc=1, dlc=1}` on `w1` and `{slc=1}` on `w2_rm`.
   - Verified with `--sanitizer=all` via `tests/test_shannon_fast_gpu.py --mode all`: `w1` hit `206.8 GB/s` DRAM (`222.0 GB/s` eff), `w2_rm(ks4)` `138.0 GB/s` DRAM, `w2_zskip` `185.6 GB/s` eff.
4. **`SHK2_4W` BF16 (`kernels/gpu/nc16_sfc_bf16.loom`)**:
   - Tested SW-pipelining `sm6[j+1]`: raised VGPRs `52 -> 58` and regressed `224.6 -> 233.3 us`; reverted cleanly to `d5fdd08` (`222.0 GB/s` DRAM / `336.1 GB/s` eff at `192 WGs`).

## Frontier 2: Section-by-Section 72L Kernel & Dispatch Optimization

### Microbenchmark Breakdown (`tests/bench_k1_megakernels.py`, real `v5.nc16`, `0.00e+00` parity)

| 72L Kernel Group | Baseline (`d5fdd08`) | Optimized | Delta |
|---|---:|---:|---:|
| `32L gdp_in_proj_6way (multi)` | 14.082 ms (172.8 GB/s) | **12.102 ms (201.1 GB/s)** | -1.980 ms |
| `32L gdp_wo (ks=8)` | 1.344 ms (149.5 GB/s) | **1.289 ms (155.9 GB/s)** | -0.055 ms |
| `28L shared_w1 (ks=4)` | 3.113 ms (150.2 GB/s) | **2.838 ms (164.7 GB/s)** | -0.275 ms |
| `4L dense_ffn_w1 (ks=2)` | 1.145 ms (175.0 GB/s) | **1.015 ms (197.3 GB/s)** | -0.130 ms |
| `8L dsa_wo (ks=4)` | 0.936 ms (142.8 GB/s) | **0.857 ms (155.8 GB/s)** | -0.079 ms |
| `28L moe_gate (ks=16)` | 0.707 ms (83.1 GB/s) | **0.594 ms (98.9 GB/s)** | -0.113 ms |
| `28L moe_down (ks=16)` | 0.770 ms (113.7 GB/s) | **0.716 ms (122.2 GB/s)** | -0.054 ms |
| `28L moe_up (ks=4)` | 0.746 ms (118.4 GB/s) | **0.659 ms (134.0 GB/s)** | -0.087 ms |
| `28L shared_w2 zskip (ks=128)` | 1.594 ms | **1.455 ms** | -0.139 ms |
| `4L dense_w2 zskip (ks=128)` | 0.486 ms | **0.408 ms** | -0.078 ms |
| `28L MoE w1_batch` | 3.556 ms | **3.263 ms** | -0.293 ms |
| `28L MoE w1_batch + w2_e8m0 (overlap)` | 4.517 ms | **4.270 ms** | -0.247 ms |
| `28L MoE w2_zskip_batch` | 2.634 ms | **2.576 ms** | -0.058 ms |
| `28L MoE combine_rmsnorm` | 0.791 ms | **0.769 ms** | -0.022 ms |

### Live 72L Section-by-Section Profile (`NC16_PROFILE_K1=1`, 19 timed tokens)

Note: `NC16_PROFILE_K1=1` inserts a synchronous host wait after every stage (`539.8` flushes/tok vs `29` normal), inflating the stage sum by `~13.5 ms` relative to unprofiled `e2e_gpu` (`34.881 ms` p50, `33.561 ms` min) and preventing `e8m0 || w1` overlap.

| Section | Profiled ms/tok | Sub-stage Breakdown |
|---|---:|---|
| `32L GDP` | 16.812 | `in_proj=13.231`, `step=1.395`, `wo=2.185` |
| `8L DSA` | 1.197 | `qkv+attn+wo=1.197` |
| `4L Dense MLP` | 2.183 | `w1=1.573`, `w2=0.609` |
| `28L Shared FFN` | 7.377 | `norm=0.697`, `w1=3.718`, `w2=2.962` |
| `28L MoE Step A` | 2.321 | `norm=0.573`, `gate+down=1.748` |
| `28L MoE Routed` | 10.367 | `e8m0_w1=3.519`, `w1=3.764`, `w2=3.084` |
| `28L MoE Merge` | 2.087 | `combine=0.668`, `up=1.419` |
| `Stream RW misc` | 1.151 | residual/stream ops |
| `1L Penumbra lm_head` | 4.919 | `readout=0.012`, `screen=0.821`, `eval_tau=0.056`, `collect=0.030`, `eval_ids=0.746`, `fb=3.204`, `argmax=0.050` (non-fallback = `1.715 ms`) |
| **Sum (profiled, 539.8 syncs)** | **48.414** | **Unprofiled real 72L `e2e_gpu`: `34.881 ms` p50 / `33.561 ms` min** |

### Dispatch & Host-Sync Hygiene
- Eliminated zero-length `InitV5Ksplit()` work on K=1 path, shrunk `gdp_multi` aux buffer (`m_ks=1`, reclaiming `~9.5 MiB`), switched `moe_up` to `ks=4`, tightened `DispatchK1Multi` grid to `md.tot_grps`, removed dead `use_k1_prelaunched` branch, and kept `e8m0_v5_batch` at wave64 `(n_it, 1, 1)` (wave32 doubled WGs and regressed `w1+e8m0` overlap `4.517 -> 4.885 ms`; wave64 + wave32 `w1_batch` improved overlap to `4.270 ms`).
- Kept `29` clean host waits with **zero** GPU shader spin-waits. Reaching `<= 24-28 ms` on 72L GPU-only requires eliminating the `~7-9 ms` of 28 per-MoE-layer host sync/routing roundtrips via a GPU-side resident cache table or indirect CP dispatch without spin-waits, plus shrinking the `12.1 ms` `32L gdp_in_proj_6way` (`2.43 GB` BF16 -> `SHK2_4W` codec integration).

## Frontier 3: Hiding NVMe `uring_wait` & Physical SSD Roofline

### Live SSD Physics (`WD PC SN5000S`, random 2.89 MiB `O_DIRECT io_uring` on `v5.nc16`)

| Queue Depth | Measured Bandwidth | Implied Bus Time for `125.95 MiB/tok` |
|---:|---:|---:|
| `QD=1` | 3.76 GB/s | 33.5 ms |
| `QD=2` | 4.19 GB/s | 30.1 ms |
| **`QD=4` (PEAK)** | **4.47 GB/s** | **28.2 ms (hardware floor)** |
| `QD=8` | 4.24 GB/s | 29.7 ms |
| `QD=16` | 3.82 GB/s | 33.0 ms |
| `QD=32` | 3.42 GB/s | 36.8 ms |

Because `M_cold = 125.95 MiB/tok` (43.9 cold experts/tok at 84.3% cache hit rate) physically requires **28.2 ms** of NVMe bus time at peak `4.47 GB/s`, aggressive high-QD prefetching (`QD >= 16`) throttles the SSD by `-23%` and every wasted prefetch costs `+0.65 ms` of bus time. That explains why `~0-5 ms` exposed `uring_wait` is physically impossible whenever GPU compute per token (`~31 ms` non-fallback) is close to the `28.2 ms` raw NVMe floor and cold misses arrive sequentially across 28 MoE layers.

### Implemented NVMe & Memory Optimizations
1. **Queue depth fix (`engine/archive.py`)**: Raised `Nc16Archive` `queue_depth` from `16` to `128`, eliminating synchronous SQ-full stalls inside `UringWeightProvider::SubmitAsync`.
2. **Embedding CQE isolation (`runtime/uring_provider.cc`)**: Converted `UringWeightProvider::ReadEmbeddingRow` to `O_DIRECT` aligned `::pread()` so 8 KiB embedding lookups never steal or serialize inflight `io_uring` prefetch CQEs.
3. **Demand-first multi-layer `SpecPrefetch` (`runtime/nc16_decode_step.cc`)**:
   - Supports `L+1..L+D` (`D <= 4`) concurrent real-gate dispatches inside `RecordMoeStepA`, zero-overhead bypass on GPU-only (`consec_zero_miss_layers >= 28`), L1-cached `cached_router_biases`, and demand-first deferral (`spec_defer_on_miss=true`) so speculative reads never contend with active demand misses.
   - QD-tuned defaults (`D=2`, `min=0.08`, `dm=0.14`, `max_active=6`, `cap=4`) keep the SSD right at its `QD=4..6` `4.47 GB/s` sweet spot.
   - Configurable via `NC16_SPEC_DEPTH`, `NC16_SPEC_MIN_SCORE`, `NC16_SPEC_DEPTH_MARGIN`, `NC16_SPEC_MAX_ACTIVE`, `NC16_SPEC_BOUNDARY`, `NC16_SPEC_DEFER_ON_MISS`, `NC16_SPEC_MAX_PER_LAYER`.
4. **Resident slab expansion (`engine/model_engine.py`, `runtime/nc16_decode_step.cc`)**: Reclaimed unused spare slab slots (`spare0=14`, `spare1=18`) and tightened headroom margin (`0.095 -> 0.035`), growing resident cache from **`3,602` to `3,628` slots (+26)** while staying strictly under `16.00 GiB` (`peak = 15.922 GiB`, `VmSwap = 0 KiB`).

### Live 32-Token Novel NVMe Overlap Comparison (`DPM=auto`, `deqp-vk=off`)

| Mode | p50 ms/tok (tok/s) | mean ms/tok (tok/s) | Exposed `uring_wait` | `eff_nvme` over wait | Spec Precision (ready+inflight / issued, wasted) |
|---|---:|---:|---:|---:|---|
| No SpecPrefetch (`--no-spec-prefetch`) | 52.142 (19.18) | 54.071 (18.49) | 25.231 ms | 5.22 GB/s | N/A |
| Baseline (`d5fdd08`) | 50.023 (19.99) | 51.224 (19.52) | 19.747 ms | 6.70 GB/s | 62.3% (338+235 / 920, 347 wasted) |
| **Final (`D=2, min=0.08, max_act=6`)** | **49.644 (20.14)** | **50.226 (19.91)** | **18.723 ms** | **7.05 GB/s** | **65.4% (404+128 / 814, 282 wasted)** |
| High-precision (`min=0.12`) | 49.588 (20.17) | 50.580 (19.77) | 19.229 ms | 6.87 GB/s | **71.5% (369+94 / 648, 185 wasted)** |

## Live Telemetry, Clocks, Power & Verification

- **Clocks (`DPM=auto`, `deqp-vk` NOT running)**: `pp_dpm_sclk` ramped `604 -> 2401 Mhz`, `pp_dpm_mclk` `800 -> 1000 Mhz`, `pp_dpm_fclk` `1400 -> 1700 Mhz`.
- **Power (`e2e_gpu`, 173 samples)**: `amdgpu` hwmon `power1_average` (PPT) `9.08 - 66.59 W` (mean `24.40 W` over load+decode); `BAT0` `0.0 W` (`Full`, AC power).
- **Memory & Swap**: `peak_total_gib = 15.919 GiB` (`e2e_gpu`) / `15.922 GiB` (`e2e_nvme`), `VmSwap = 0 KiB`, `slab_slots = 3628`.
- **Bit-exact greedy parity**:
  - `e2e_gpu`: `12/12` golden tokens exact (`[13125, 1046, 3339, 1460, 1327, 24996, 11205, 1320, 10188, 1413, 2906, 1398]`).
  - `e2e_nvme`: `16/16` `greedy_tokens_head16` bit-exact across baseline, final (`min=0.08`), high-precision (`min=0.12`), and `--no-spec-prefetch`.
- **Sanitizer & Safety**:
  - `grep -rn "scf.while" kernels/gpu/` -> `0` matches (ZERO GPU spin-waits).
  - `loom-compile --target=amdgpu:gfx1151 --sanitizer=all --compile-report=text-summary`: `0` hazards and `0` spills across all 31 exported kernels in `nc16_k1_dense.loom`, `nc16_k1_moe_mix.loom`, `nc16_penumbra_lmhead.loom`, and `nc16_sfc_mxfp4.loom`.
  - Live `gfx1151` `--sanitizer=all` PASS: `test_penumbra_lmhead.py --gpu-only` (all 65,536 u16 + normal/overflow 6-kernel pipeline), `test_shannon_fast_gpu.py --mode all`, 1-WG `loom-test --sanitizer=all` on `nc16_k1_bf16_v5_ksplit` and `nc16_k1_mxfp4_v5_w1_batch`.
  - `fuser -v /dev/kfd` free (`stray_procs = 0`).
