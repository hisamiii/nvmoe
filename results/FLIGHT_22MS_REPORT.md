# Flight-Ready 72L Decode Unification Report (`perf/flight-22ms-unify`)

Date: 2026-12-25
Branch: `perf/flight-22ms-unify` (base `ee6c758`)
Host: `flowz13` (AMD Strix Halo `gfx1151`, 40 CUs / 80 SIMD32s, 32 MB MALL, LPDDR5X-8000, `DPM=auto`)
Model: real 49 GiB `nemochonk-nano-95b-mxfp4-v5.nc16` + 1.1 GiB `.penumbra` (72 sublayers in 44 blocks)

## 1. Executive Summary (Before vs After `ee6c758`)

All redlines held strictly: 0 GPU shader spin-waits (`grep -rn "scf.while" kernels/gpu/` = 0 matches), 100% bit-exact golden token parity (12/12 `e2e_gpu`, 48/48 + 24/24 + 48/48 live `OmniSuffix-2026`), `<= 16.00 GiB` peak total RAM (`15.97 GiB` K=1, `15.984 GiB` spec, `VmSwap = 0 KiB`), `DPM=auto`, `stray_procs = 0`.

| Metric (Live 72L, `DPM=auto`, 100% Bit-Exact) | Baseline `ee6c758` | New HEAD (`perf/flight-22ms-unify`) | Delta |
| --- | ---: | ---: | ---: |
| `e2e_gpu` p50 (12 tok, 0 SSD misses) | 34.881 ms (28.67 tok/s) | **32.832 ms best / 33.179 ms suite (30.46 / 30.14 tok/s)** | **-1.70 to -2.05 ms (+1.47..+1.79 tok/s)** |
| `e2e_gpu` mean (12 tok, 0 SSD misses) | 37.561 ms (26.62 tok/s) | **32.789 ms best / 33.291 ms suite (30.50 / 30.04 tok/s)** | **-4.27 to -4.77 ms (+12.8%..+14.6%)** |
| `e2e_gpu` min | 33.561 ms (29.80 tok/s) | **32.272 ms best / 32.973 ms suite (30.99 / 30.33 tok/s)** | **-0.59 to -1.29 ms** |
| `e2e_gpu` `gpu_waits` / `gpu_submits` | 29.0 / 29.0 | **1.0 / 1.0** (Reusable 1-CB) | **-28 host waits/tok** |
| `e2e_gpu` `cpu_route` | ~0.38 ms | **0.066 - 0.101 ms** | **-0.28 ms** |
| `lmh` final-CB latency (29-CB / `e2e_nvme`) | 7.804 ms | **4.467 - 4.766 ms** | **-3.04 to -3.34 ms** |
| Penumbra `lm_head` survivors (avg / max) | 10,433 / 95,432 (ovf=1) | **482.5 / 1,691 (ovf=0, 12/12 hits)** | **21.6x avg / 56.4x max fewer** |
| `e2e_nvme` p50 (32 novel tok, `O_DIRECT io_uring`) | 49.644 ms (20.14 tok/s) | **49.508 ms (20.20 tok/s)** | **-0.136 ms** (`lmh` 4.467 ms, `uring_wait` 19.07 ms, `SpecPrefetch` 64.4%) |
| Live 72L `OmniSuffix-2026` code-edit (48 tok) | not wired | **36.43 tok/s (27.45 ms/tok, 1.88x vs K=1)** | **48/48 bit-exact, 42/42 (100%) acc** |
| Live 72L `OmniSuffix-2026` chat quote (24 tok) | not wired | **23.91 tok/s (41.83 ms/tok, 1.27x vs K=1)** | **24/24 bit-exact, 8/8 (100%) acc** |
| Hot-path K=1 decode kernels native `wave32` | 11 / 32 | **32 / 32 (100% native `wave32`, 0 spills, 0 hazards)** | **+21 kernels converted** |
| Peak RAM / Swap | 15.922 GiB / 0 KiB | **15.97 GiB K=1 / 15.984 GiB spec / 0 KiB swap** | **<= 16.00 GiB cap met** |

## 2. Key Technical Changes

### 2.1 Weighted Cauchy-Schwarz Penumbra `lm_head` (-3.04 ms `lmh`, 0 fallbacks)
- **Root cause:** On live 72L hidden states, `final_norm_w` scales channels by `0.79..6.53` (L2 = 107.8), inflating `||x_norm||_2` to `130..168` and producing 10,433 avg / 95,432 max survivors (triggering an overflow fallback on token 2 of `e2e_gpu`).
- **Exact fix:** Weighted Cauchy-Schwarz with `d_j = max(|final_norm_w[j]|, 1e-3)` cancels `final_norm_w` out of `||x / d||_2` (identically `sqrt(3072) = 55.43`). Directed-rounding upper bounds `inv_d` and `wrad` are computed in `runtime/penumbra_lmhead.cc` (`nc16_penumbra_compute_weighted_rad_raw`) and cached in `<penumbra_path>.wrad` (1.01 MiB).
- **GPU kernels (`kernels/gpu/nc16_penumbra_lmhead.loom`):** Added `nc16_penumbra_screen_w` (`48 VGPRs`, `100%` occ, `0` spills, `0` hazards), upgraded `nc16_penumbra_eval_ids` to 4-row/WG packed `wave32` (75% active lanes vs 18.75%), and removed `@nc16_penumbra_w64` completely (all 8 Penumbra kernels native `wave32`).

### 2.2 100% Native RDNA 3.5 `wave32` Hot-Path Decode Fleet
- Converted all 10 kernels in `kernels/gpu/nc16_decode_ops.loom` and all 10 kernels in `kernels/gpu/nc16_k1_moe_mix.loom` to native `wave32` (`0` spills, `0` hazards, `--sanitizer=all` clean).
- Zero-barrier `wave32` `nc16_k1_e8m0_v5_batch` (each wave32 flushes its own 32B half of each 64B row) recovered the initial wave32 barrier regression (`w1+e8m0` overlap `6.159 -> 5.727 ms`, `-0.432 ms`, `0.00e+00` parity).
- `nc16_k1_mxfp4_v5_w2_zskip_batch` wave32 improved to `2.487 ms` vs `2.576 ms` wave64 baseline (`0.00e+00` parity).

### 2.3 Zero-Sync Reusable Pre-Recorded 1-CB + Wave-Fused Shortcut-MoE (`gpu_waits: 29 -> 1`)
- **Zero GPU spin-waits:** Added bounded (~5 us) 1-WG GPU exact Top-10 router (`nc16_k1_gpu_route_top10`, 40 VGPRs, 100% occ) reading a host-maintained resident slot/descriptor table (`gpu_item_to_slot[28][512]`, `gpu_slot_descs[4096][44]` in `k1_aux_buf`, ~0.86 MiB). On any mid-token surprise miss at layer `M`, the GPU sets `abort[0]=1, abort[1]=M`, snapshots `streams[9216]`, emits safe dummy descriptors, and `nc16_k1_gdp_step_fast_gated` skips GDP state updates for all blocks `>= M` so host seamlessly resumes the normal per-layer loop from layer `M` (live-verified with 12/12 bit-exact recovery!).
- **Reusable IREE AMDGPU CB (`runtime/loom_gpu_hal.{h,cc}`):** Added `nc16_hal_batch_begin_reusable` (`mode = 0`), `nc16_hal_batch_finalize_reusable`, `nc16_hal_reusable_submit_async`, and `nc16_hal_reusable_release`, paired with dynamic `token_pos` kernels (`nc16_dsa_kv_append_bf16_dyn`, `nc16_k1_dsa_decode_coop_dyn`). Eliminated `~0.87 ms/tok` of per-token CPU CB recording (`total 33.354 ms` vs `gpu_wait 33.067 ms` = 99.1% pure GPU execution).
- **Wave-fused 1-CB Shortcut-MoE schedule:** Overlaps `moe_pre_norm || attn_norm`, `e8m0_batch || gdp_in_proj`, `w1_batch || gdp_wo`, `w2_zskip_batch || shared_w1`, `w2_combine_rmsnorm || shared_w1_combine`, `shared_w2_zskip || moe_up`, and `shared_w2_combine || moe_up_combine` using separate `k1_ks_partial` / `k1_ks_partial2` slices (`-0.63 ms` additional live speedup: `33.466 -> 32.832 ms` p50).

### 2.4 Honest Live Hardware Evaluation of `SHK2_4W` & `HUF_PAIR`
- **`SHK2_4W` (implemented & benchmarked live on real 72L weights):** Built full C++ streaming `.k1shk2` repacker (`nc16_k1_ensure_shk2_file_from_nc16` with `p65` per-row base + `add_flag=3` bit-exact `clamped_relu2_bf16` in `nc16_sfc_bf16.loom`). Packed 64 dense BF16 tensors (`32L gdp_in_proj` stacked + `4L dense_w1` + `28L shared_w1`) to `3,077.92 MB` (`-23.48 MB` smaller than excluded v5 `3,101.4 MB`).
  - **Live cold-DRAM hardware result (real weights, quiet machine):**
    - `32L gdp_in_proj_6way` (`2,413.1 MB`): `13.876 ms` (`173.9 GB/s`) vs v5 `12.102 ms` (`201.1 GB/s`) -> **`+1.774 ms` slower**
    - `4L dense_w1` (`199.4 MB`): `1.075 ms` (`185.4 GB/s`) vs v5 `1.015 ms` -> **`+0.060 ms` slower**
    - `28L shared_w1` (`465.4 MB`): `4.282 ms` (`108.7 GB/s`, 64 WGs) vs v5 `2.838 ms` (256 WGs) -> **`+1.444 ms` slower**
  - **Root cause:** Unlike the constant-stream 2-symbol synthetic shootout (`222 GB/s`), real weights have variable bit-lengths `nb in [1..11]` causing intra-wave32 stream refill divergence, compounded by 8 KiB LDS limiting `sfc_bf16_shk2_gemv` to `50%` occupancy (vs v5's 4 KiB LDS / `100%` occupancy). Therefore `NC16_K1_SHK2` defaults to `0` (opt-in `NC16_K1_SHK2=1` preserved cleanly; 3 GB `.k1shk2` removed from disk).
- **`HUF_PAIR`:** Verified standalone (`75.3 us` w1 / `90.0 us` w2_zskip in `K1_250GBS_FLIGHT.md`); wiring into live 72L decode requires an offline v6 repack of the 42.4 GB on-disk expert pool (not repacked in-place on `v5.nc16` to preserve v5 compatibility and avoid on-miss CPU repack penalties on `e2e_nvme`).

### 2.5 `OmniSuffix-2026` Adaptive `K` & `DFlash2` Status
- Wired `OmniSuffixSpecEngine` into `engine/model_engine.py` (`use_omni_suffix=True` default when `enable_suffix_spec=True`).
- Verified 100% bit-exact on CPU (`tests/test_omni_suffix.py`: 1,000 greedy seqs 0 mismatches, 1,200 Leviathan stochastic seqs `chi2=10.538 < 24.322`, 0.0% adversarial slowdown) AND live 72L GPU (`code_edit_direct`: **36.43 tok/s, 1.88x**, 48/48 bit-exact, 42/42 accepted; `high_entropy` chat: **23.91 tok/s, 1.27x**, 24/24 bit-exact, 8/8 accepted; zero-match `[THINK]` prefix: 48/48 bit-exact, 0 spec thrashing).
- **`DFlash2` (`232 MiB` `models/dflash2-nemochonk/dflash2_pruned.bin`):** Checkpoint present on disk (`233 MB`), `engine/dflash2_drafter.py` exists, NOT yet wired into live `NemoChonkEngine` decode; `tests/test_dflash2_prune.py` could not run on `/home/q/Downloads/bin/python3` because `torch` fails to load `libgomp.so.1` (not installed in system library path).

## 3. Physics Floor & Remaining Headroom to 22 ms
- Exact per-token wire traffic (`K1_ISA_DISASM.md`): ~4.90 GB/tok = **19.15 ms @ 256 GB/s** theoretical / **21.34 ms @ 229.7 GB/s** sustained ceiling.
- Live 72L `e2e_gpu` is now **32.27 - 33.18 ms** (`148 - 152 GB/s` E2E effective across all 72 sublayers + Penumbra `lm_head`, 99.1% pure GPU compute, 0 host-wait bubbles).
- Reaching 22-26 ms on `K=1` requires wire-level + kernel-level work beyond `v5.nc16`: offline v6 `HUF_PAIR` 42.4 GB expert repack (`-1.5..-2.0 ms`), higher-occupancy (4 KiB LDS) BF16 codec rewrite to close `gdp_in_proj` from `201 -> 230+ GB/s` (`-1.5 ms`), `gdp_step_fast` b128/VGPR diet (`-0.3..-0.5 ms`), and fused `w2_zskip + combine_rmsnorm` (`-0.4 ms`). On structured/code workloads, live `OmniSuffix-2026` already delivers **27.45 ms/tok (36.43 tok/s)** bit-exactly today.
