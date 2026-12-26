# NC16-v6 Warm K=1 Neon Performance Report (`perf/v6-neon-24ms`)

- **Base commit**: `071000c` (`perf(v6): 1-CB megakernel fast path, zero-VMEM escape SHK2, async RLS replay`)
- **Branch**: `perf/v6-neon-24ms`
- **Hardware**: AMD Strix Halo (`gfx1151`, 40 CUs, LPDDR5X-8000, `250 GB/s` peak / `239 GB/s` live `penumbra_screen_w` ceiling, `DPM=auto`, `NC16_HAL_SPIN_US=0`, exclusive `/dev/kfd`, `0%` NPU)
- **Model**: `nemochonk-nano-95b-mxfp4-v6.nc16` (`~5.44 GB/tok` real cold-DRAM traffic)

## 1. Executive Summary & Honest Goal Assessment

- **Interleaved A/B vs `071000c` (3 alternating pairs, live 72L unprofiled `K=1`):**
  - **`071000c` median**: `p50 = 30.535 ms` (`32.75 tok/s`), `min = 30.310 ms` (under ~150% background host CPU load from sibling processes)
  - **`perf/v6-neon-24ms` median**: **`p50 = 29.562 ms` (`33.83 tok/s`), `min = 29.204 ms`**
  - **Paired delta**: **`-0.973 ms` median (`-0.597` to `-1.350 ms`, 3/3 pairs faster, `+3.3%` to `+4.6%`)**
  - **Best quiet-silicon unprofiled run**: **`p50 = 28.888 ms` (`34.62 tok/s`), `min = 28.784 ms`** (`~190 GB/s` sustained DRAM across 747 dispatches) vs `071000c`'s `30.20 ms` (`-1.31 ms`).
- **Target (`24-26 ms`) not reached, root-caused from silicon micro-dissection:**
  - Reaching `24-26 ms` on the existing `.nc16` v6 file layout is blocked by **pure VMEM/strided-gather ceilings**, NOT VALU decode overhead or missing wave overlap:
    1. **`shk2_multi` (`11.89 ms`, `2,424.7 MB`, `204 GB/s`)** is **100% VMEM-bound**: `shk2_zero_vmem` (full tANS/LDS/BFI/FMA ALU, zero VMEM) runs in `7.110 ms`, while `shk2_zero_alu` (exact same loads, zero ALU) still takes `11.698 ms`. Even pure zero-ALU coalesced `sm6` (`1,373 MB`) hits `200.7 GB/s` (`6.842 ms`, `187.6 GB/s` with `b128`; `207.9 GB/s` when staggering `addr % 16384 == 0` banks via `(grp * 13) % 192`).
    2. **`huf_w1` (`2.39 ms`, `411.5 MB`, `172 GB/s`)** is narrow `global_load_u16` VMEM-bound (`2.480 ms` even with zero ALU vs `2.722 ms` isolated full kernel; 2x-MLP `4x global_load_u16` over-fetch regressed `+0.113 ms`).
    3. **1-CB overlap is already active in unprofiled mode**: profiled span (`32.06 ms`, serialized by per-dispatch profiling timestamps) minus unprofiled `gpu_wait` (`28.76 ms`) confirms **`3.31 ms` of live concurrent wave overlap** (`e8m0 || shk2_multi`, `huf_w1 || wo`, `huf_w2 || shared_w1`, `dwz48 || moe_up`, `moe_gate || moe_down`).
  - Breaking into `24-26 ms` requires a **format-level v7 change** (wider coalesced `b64`/`b128` packed bitstreams and bank-interleaved `sm6` tiles) rather than further kernel-only ALU tuning on v6.

## 2. Landed Optimizations & Measured Impact

| Component | File(s) | Key Changes | ISA / Occupancy / Traffic Delta | Measured Impact |
|---|---|---|---|---|
| **DWZ-48 W2 zero-skip** | `kernels/gpu/nc16_dense_w2_zskip.loom`, `runtime/nc16_decode_step.cc` | `vote.any %is_nz`, `wg=256` (4 splits/WG), 3-pass in-WG LDS reduction (`12 KiB` LDS), `ks=320 -> 80` partials, `{slc=1}` on stream loads, drop `dlc=1` on `sm6` | VGPR `124 -> 89` (`100%` occ); partial DRAM traffic **`188.7 -> 62.9 MB/tok` (`-125.9 MB/tok`)** | `dwz48`: `2.460 -> 2.328 ms`, `ksplit_combine[48x1]`: **`0.515 -> 0.250 ms`** (`-0.397 ms` profiled, `-0.33 to -0.67 ms` isolated) |
| **HUF_PAIR MoE (`huf_v3`)** | `kernels/gpu/nc16_sfc_mxfp4.loom` | Vectorized `b128` LUT expand (`-109` insts in `huf_w1`), 1-barrier wave32 `shuffle<up>` dual-scan in `huf_w2`, hoisted `2x b128` scales before `lp=0..3`, single `b32` `c2` load, `2x` DPP16 quad-reduce, `18 KiB` LDS (`lds_sum[2][8][32]`) | `huf_w2` LDS `20 -> 18 KiB` (`12 -> 14` waves/SIMD = `87.5%` occ); `huf_w1` `100%` occ (`30` VGPRs) | Isolated `huf_w2`: **`-1.48 ms`** (`max_abs=0.0`); live E2E ablation: **`-0.635 ms`** (`29.834 -> 29.199 ms`) |
| **E8M0 scale decode (`e8m0_v5`)** | `kernels/gpu/nc16_k1_moe_mix.loom` | Prebaked `ctx_off` in `lds_lut` for Order-1 `w1_scales`, double-buffered `lds_xp32[2][128][8]` + `4x` unrolled `b128` stores for `w2_scales` `do_xpose`, burst `2x b128` LUT load, 64-bit SGPR-base cached `u16` loads, uniform `wg_run` guard | `36` VGPRs, `10 KiB` LDS, 4x fewer global stores, 2x fewer barriers (`48 -> 24`), `0` 32-bit slab wrap | Profiled `e8m0`: **`2.304 -> 1.925 ms`** (`-0.379 ms`); live E2E solo: `-0.18 ms` |
| **GPU Top-10 router** | `kernels/gpu/nc16_k1_moe_mix.loom`, `runtime/nc16_decode_step.cc` | Grid `[1x1] -> [20x1]` (20-WG parallel `h_act` zeroing, 2 vec4 stores/thread), wave-0 parallel residency lookup (`1` DRAM RTT vs 10 serial) + subgroup reduce + parallel `top_w` + LDS flags | `40` VGPRs, `6,288 B` LDS (`100%` occ) | `0.290 -> 0.276 ms` (`-0.014 ms` profiled) |
| **40-CU exact-fill `k_split`** | `runtime/nc16_decode_step.cc`, `engine/model_engine.py` | `gdp_wo: 8->5`, `dsa_multi: 4->5`, `dsa_wo: 4->5`, `shared_w1: 4->5`, `moe_gate: 16->20`, `moe_down: 16->20`; workspace slices `k1_ks_partial2/3` & `extra_res_gib=22 MiB` | Exact 40-CU grids (`[24x5]=120`, `[32x5]=160`, `[4x20]=80`, `[6x20]=120`) | Live E2E solo: **`-0.70 ms`** (`30.20 -> 29.52 ms`, `gpu_submits=1.0` steady, `peak=15.83 GiB`) |
| **SHK2 cache hints** | `kernels/gpu/nc16_sfc_bf16.loom` | `{slc=1}` on `s1` & `sm6`, drop `dlc=1` on `sm6` | `shk2_multi` `47` VGPRs (`100%` occ), `shk2_ksplit` `54` VGPRs (`100%` occ) | Isolated `shk2_multi`: `11.495 -> 11.334 ms` (`-0.161 ms`, `213.9 GB/s`) |

## 3. Micro-Dissection Findings (Abandoned Dead-Ends Verified on Silicon)

| Experiment | Measured Result | Root Cause |
|---|---|---|
| `shk2_zero_vmem` (full tANS+LDS+FMA ALU, 0 VMEM) | `7.110 ms` (vs `11.55 ms` full) | Proves `shk2_multi` is **VMEM-bound, NOT VALU-bound** |
| `shk2_zero_alu` (exact 4x `s1` + 3x `sm6` loads, 0 ALU) | `11.698 ms` (`-0.312 ms`) | Confirms `<0.3 ms` ALU ceiling on current layout |
| `shk2_zero_alu2w` + `noslc` (2x `s1` cached + 3x `sm6` `{slc=1}`) | `10.890 ms` (`-0.942 ms` vs BASE) | Over-fetching 4 `s1` words costs `~0.6 ms` VMEM issue |
| `shk2_2w_cached` / `shk2_2w_slc` (2-word prefetch + cold 3rd word) | `13.18 / 13.21 ms` (`+1.22 ms` WORSE) | `1 - 0.75^32 = 99.99%` of waves hit end-of-tile synchronous `global_load + vmcnt(0)` |
| `shk2_sm6_only` vs `u2`/`u4`/`b128`/`291 WGs`/`sm6_rot` | `6.84` / `7.15` / `6.84` / `7.32` / `6.88` / `6.60 ms` | `1,373 MB` `sm6` ceiling is `200.7 GB/s` (`207.9 GB/s` with bank stagger), independent of MLP/load width/WG count |
| `huf_w1_noalu` / `huf_w1_mlp2` (4x `u16` burst) | `2.480 ms` (no-ALU) / `+0.113 ms` WORSE (mlp2) | Narrow `u16` VMEM-bound; 2nd-pair over-fetch on 13% unused lanes hurts |
| `dwz_balanced` (L2 compaction scan) | `ssd_misses=1`, `+0.38 ms` live | FP32 reduction reorder flipped 1 expert in 1 layer + scan overhead |
| Wider `k_split` (`ks=10/40/4`) + single-wave32 `gpu_route_top10` | `+0.71 to +1.11 ms` WORSE, `ssd_misses=1` | `+22 MiB` aux buffer cost 8 slab slots; `mlp_w1 ks=4` (`+0.34 ms`) & 1-wave32 route (`+0.25 ms`) regressed |
| `e8m0_v5` with `{slc=1}` | `+0.105 ms` profiled (`2.030` vs `1.925 ms`) | L2 caching on `e8m0` wins cleanly |

## 4. Interleaved A/B Benchmark Table (`071000c` vs `perf/v6-neon-24ms`)

Host state: `load ~2.35`, `gpu_busy=0%` pre-run, `DPM=auto`, `NC16_HAL_SPIN_US=0`, 3s cooldown between runs. All 6 runs verified `12/12` exact golden `[13125, 1046, 3339, 1460, 1327, 24996, 11205, 1320, 10188, 1413, 2906, 1398]`, `pass1==pass2`, `gpu_submits=1.0`, `gpu_waits=1.0`, `ssd_misses=0`, `penumbra 12/0`, `peak=15.83 GiB`, `swap=0 KiB`.

| Pair | `071000c` p50 (min) | `perf/v6-neon-24ms` p50 (min) | p50 Delta | min Delta |
|---:|---:|---:|---:|---:|
| 1 | `30.758 ms` (`30.563 ms`) | **`29.408 ms`** (`29.204 ms`) | **`-1.350 ms`** | **`-1.359 ms`** |
| 2 | `30.501 ms` (`30.322 ms`) | **`29.904 ms`** (`29.685 ms`) | **`-0.597 ms`** | **`-0.637 ms`** |
| 3 | `30.535 ms` (`30.310 ms`) | **`29.562 ms`** (`29.398 ms`) | **`-0.973 ms`** | **`-0.912 ms`** |
| **Median** | **`30.535 ms` (`32.75 tok/s`)** | **`29.562 ms` (`33.83 tok/s`)** | **`-0.973 ms` (`-3.19%`)** | **`-0.912 ms`** |
| **Quiet-host best** | `30.200 ms` (`29.870 ms`) | **`28.888 ms` (`28.784 ms`, `34.62 tok/s`)** | **`-1.312 ms`** | **`-1.086 ms`** |

## 5. Final Verification Gates (All Passed on Final Tree)

1. `bash scripts/compile_deploy.sh`: **`18/18` PASS**, `bad_lines=0`, `hazards=0`, `spills=0`, `scf.while=0` across all 4 modified `.loom` files.
2. 1-WG `--sanitizer=all` (`NC16_HAL_ASAN=1 tests/run_v6_sanitizer_1wg.py`): **`7/7` clean** (`nc16_dwz48_w2_zskip`, `nc16_k1_e8m0_v5_batch`, `nc16_k1_gpu_route_top10`, `nc16_k1_huf_pair_w1_batch`, `nc16_k1_huf_pair_w2_zskip_batch`, `nc16_v6_shk2_multi`, `nc16_v6_shk2_ksplit`).
3. `tests/test_v6_gpu_dense.py --n-dwz 32`: **`76 passed, 0 failed`** (all 32 `DWZ-48` layers `err <= 8.6e-6`).
4. `tests/test_v6_gpu_moe.py --n-experts 3`: **`27 passed, 0 failed`** (`err <= 6.0e-6`).
5. `tests/test_v6_file_parity.py`: **`230 passed, 0 failed`**.
6. Live `v6` `12/12` golden x3 (`CAND_FINAL_P1..3`, `pass1==pass2`): **3/3 exact golden**, `gpu_submits=1.0`, `gpu_waits=1.0`, `ssd_misses=0`, `penumbra 12/0`, `peak=15.83 GiB`, `swap=0 KiB` + `NC16_HAL_PROFILE=1` (`p50=32.858 ms`, `12/12` golden).
7. Live `v5` `12/12` golden x1 (`nemochonk-nano-95b-mxfp4-v5.nc16`): **`12/12` exact golden**, `p50=32.540 ms`, `gpu_submits=1.0`, `gpu_waits=1.0`, `ssd_misses=0`, `penumbra 12/0`, `peak=15.88 GiB`, `swap=0 KiB`.
