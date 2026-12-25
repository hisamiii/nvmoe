# Frontier Bit-Exact Shannon-Floor Fast GPU Codec Shootout (`gfx1151`)

**Branch:** `perf/sfc-240gbs` (built on merged `#918` / `research/shannon-fast-codec`)  
**Target Hardware:** AMD Strix Halo `gfx1151` (RDNA 3.5, 40 CUs / 80 SIMD32s, 32 MB MALL, LPDDR5X-8000, `DPM=auto`, `hrx-loom 0.3.0`)  
**Weights Tested:** Real `NemoChonk-Nano-95B-A7B-MXFP4` safetensors (`8` representative dense BF16 tensors across `att/shared/dense/output` calibrated to `1,055` tensors / `7.810 GiB` raw, plus `16` real routed MXFP4 experts across layers `5, 21, 41, 66` calibrated to `14,336` experts / `28` MoE layers)  
**Bit-Exactness:** `0` bit error (`memcmp == 0`) on all `65,536` BF16 bit patterns (sequential, permuted, non-multiple-of-64 Gaussian) x `3` shift modes (`const/row/col`), all real BF16 and MXFP4 tensors, and all `19` GPU kernels under `--sanitizer=all` (`0.0 ULP` decode verifiers, `<= 1.25e-3` fused `relu2` GEMV parity, `0` register spills, `0` schedule hazards), plus adversarial `--sanitizer=all` stress tests (65.1%-escape BF16, odd/empty/wide-gap multi-token `w2_rm`, 0%-100% dense and `255/256/257/420/768/1024` boundary `w2_zskip`).

---

## 0. `perf/sfc-240gbs` Live Cold-DRAM Push vs `#918` Baseline (`DPM=auto`, `0` Bit Error, `0` Spills)

### Measured Physical LPDDR5X Hardware Roofs (`flowz13`, `gfx1151`, `DPM=auto`)
Using `Penumbra`/`yah` streaming patterns (`global_load_b128`, `slc+dlc`, wave32, zero-compute DRAM roofs on `>= 160-200 MB` cold rings):
- Pure `global_load_b128` stream (`67.11 MB`): **`251.7 GB/s`**
- `49.15 MB` 160-WG (`4` WG/CU) roof: `201.8 us` (**`243.6 GB/s`**); 192-WG (`12288/64` grid) roof: `210.5 us` (**`233.5 GB/s`**), scaling to **`~214.5 us`** (`232.4 GB/s`) for the 2-buffer `49.85 MB` BF16 wire payload
- `15.57 MB` `w1` `b128+b64sc` roof: **`70.0 us`** (`min 66.1 us`, **`222.3 GB/s`**); `b32` roof: `73.3 us` (`min 70.5 us`, `212.5 GB/s`)
- `15.51 MB` `w2_rm(ks4)+comb` `b64` roof: **`65.7 us`** (`min 64.6 us`, **`236.2 GB/s`**)

### Before (`#918`) vs After (`perf/sfc-240gbs`) Production Winners
*(Final full-suite `test_shannon_fast_gpu.py --mode all` ran in `25.8s`, `peak_rss = 248.7 MiB`, `DPM=auto`, with 1 unrelated background `deqp-vk` CPU process at ~100% CPU adding ~4-5% APU power/thermal overhead; idle-host measurements of the exact same locked-in `BF16 SHK2` and `MX4 w1` binaries are listed in parentheses.)*

| Kernel (Cold DRAM `>= 160-200 MB` ring, `DPM=auto`) | Model Size (`GiB`) | `#918` Baseline `p50` (`min`) | `perf/sfc-240gbs` Final `p50` (`min`) | Physical DRAM `GB/s` | Effective Raw `GB/s` | Delta vs `#918` | Target / Roof Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| **Dense BF16 `F4b_SHK2_4W`** (`12288x3072`, `49.85 MB` wire / `75.50 MB` raw) | **`5.1499`** (`+0.49%` vs Shannon) | `243.9 us` (`242.4`) `204.4` / `309.6 GB/s` | **`225.5 us`** (`225.0`) *(idle: **`215.7 us`**, `min 215.2`)* | **`221.1`** *(idle: **`230.7`**)* | **`334.8`** *(idle: **`350.0`**)* | **`-18.4 us` (`1.08x`)** *(idle: **`-28.2 us` / `1.13x`**)* | **99.4% of `214.5 us` 192-WG roof idle (`>= 230` phys / `>= 348` eff MET idle; 95% under 100%-CPU load)** |
| **Routed MXFP4 `F3_HUF_PAIR w1`** (10 experts, `15.57 MB` wire / `16.71 MB` raw) | **`39.06`** (zskip) / **`39.27`** (RM ks4) | `83.9 us` (`83.3`) `185.6` / `199.2 GB/s` | **`81.1 us`** (`80.1`) *(idle: **`76.1 us`**, `min 73.8`)* | **`192.0`** *(idle: **`204.6`**)* | **`206.0`** *(idle: **`219.6`**)* | **`-2.8 us` (`1.03x`)** *(idle: **`-7.8 us` / `1.10x`**)* | **92% of `70.0 us` zero-compute hardware roof idle** (honest miss of `<= 66-70 us` stretch: `70.0 us` is pure memory floor before decoding `125.8M` Huffman nibbles) |
| **Routed MXFP4 `F3_HUF_PAIR w2_rm(ks4)+comb`** (10 experts, `15.51 MB` wire) | **`39.27`** (`+40 MiB` u32 align) | `155.2 us` (`152.3`) `99.9` / `107.6 GB/s` | **`117.4 us`** (`112.4`) *(standalone static-shape proto: `98.2 us` / `min 94.4`)* | **`132.1`** | **`142.4`** | **`-37.8 us` (`1.32x`)** (`4.94x` vs `v5`!) | Honest gap vs `<= 85-100 us` stretch (`+17.4 us` for general dynamic multi-token + exact wide-gap `alive_idx` fallback) |
| **Routed MXFP4 `F3_HUF_PAIR w2_zskip+comb`** (10 experts, 16.7% active, `3.48 MB` active) | **`39.06`** (`0` wire change) | `193.7 us` (`192.5`) `18.0` / `86.3 GB/s` | **`95.7 us`** (`92.3`) *(18 KiB variant: `93.2 us`)* | **`36.4`** | **`174.6`** | **`-98.0 us` (`2.02x` FASTER!)** | **CRUSHED `<= 140-160 us` target by `44-64 us`!** Now beats `w2_rm` by `21.7 us` at minimum `39.06 GiB` size! |
| **Combined MoE `w1 + w2_zskip`** (10 active experts, cold DRAM) | **`39.06`** | `277.6 us` *(best `#918` RM: `239.1 us`)* | **`176.8 us`** *(idle w1: **`171.8 us`**)* | - | - | **`-100.8 us` (`1.57x` vs `#918` zskip; `1.35x` vs `#918` RM)** | **NEW PRODUCTION MoE CHAMPION (`1.76x` vs `NC16-v5` zskip)** |

### Key `perf/sfc-240gbs` Kernel Engineering Wins (All Wave32, `0` Spills, `0` Hazards)
1. **Dense BF16 `F4b_SHK2_4W` (`@sfc_bf16_shk2_gemv`: wave32, `52` VGPR, `56` SGPR, `8 KiB` LDS, `50%` occ, `1659` insns, `0` spills):**
   - Switched to **MSB-first** bitstream + `freq <= 1024` clamp (`nb >= 1` guaranteed, eliminating zero-bit branch hazards, exact `5.1499 GiB` unchanged) and **wave32** (`wg=64` = 2 waves/WG), enabling a single 64-bit MSB reservoir with `v_alignbit_b32` + zero-VMEM `cold_q_novmem` in `Q0..Q3` plus end-of-tile `any_ovf` exact replay AFTER `Q3` (avoiding Loom 0.3 mid-tile `vmcnt(0)` drains that cost `+11.2 us`).
   - Dropped `243.9 -> 215.7 us` idle (`225.5 us` under 100%-CPU background noise), reaching `99.4%` of the `214.5 us` 192-WG 2-buffer hardware roof.
2. **Routed MXFP4 `w1` (`@sfc_mx4_huf_pair_w1`: wave32, `44` VGPR, `42` SGPR, `16 KiB` LDS, `100%` occ, `801` insns, `0` spills, ZERO wire change):**
   - Wave32 + 2-row ILP (`wg=256`, `8` WGs/slot = `80` WGs = 2 WGs/CU) + `16 KiB` pre-expanded `b64` (`ds_load_b64`) LDS LUT + `slc+dlc` loaders -> `83.9 -> 76.1 us` idle (`81.1 us` under 100%-CPU load), within `6.1 us` of the `70.0 us` zero-compute hardware roof. (`b128` 4-word FIFO = `84.6 us` and `b64` 16-wt unroll = `108-129 us` both lost due to VALU muxing and `vmcnt(0)` drains.)
3. **Routed MXFP4 `w2_rm(ks4)` (`@sfc_mx4_huf_pair_w2_rm`: wave32, `41` VGPR, `74` SGPR, `16 KiB` LDS, `100%` occ, `1198` insns, `0` spills):**
   - Wave32 + `u32`-aligned stream inside the existing `uint16_t*` API (`128 B` full-cache-line coalescing vs `64 B` half-line `u16` loads, `+40 MiB` across 28L -> `39.27 GiB`) + 100% SMEM-uniform `alive_idx` (`aidx32_v`) & `h_in` loads + `index.scale` static `buffer.view` slicing (`view<4096xf32>` for `h_v`, `view<768x128xi8>` for `sc_v`, cutting `-14.6 us` of 64-bit dynamic address arithmetic) -> `155.2 -> 117.4 us` (`min 112.4 us`, `1.32x` vs `#918`, `4.94x` vs `NC16-v5`).
4. **Routed MXFP4 `w2_zskip` (`@sfc_mx4_huf_pair_w2_zskip`: wave32, `42` VGPR, `54` SGPR, `29,696 B` LDS, `50%` occ = 2 WGs/CU on 1-WG/CU grid, `1001` insns, `0` spills, ZERO wire change):**
   - Wave32 `4`-WG/slot grid (`40` WGs = 1 WG/CU, `40` combine slots vs `160`), `16 KiB` `b64` LDS LUT expanded once outside the chunk loop (disjoint from `12 KiB` compacted active columns), `index.scale` static `sc8_v` (`view<128x96x2xi32>`), and wave32 DPP `subgroup.reduce<addf>` -> **`193.7 -> 95.7 us` (`min 92.3 us`, `2.02x` speedup, `-98.0 us`!!)** while cutting `--sanitizer=all` barrier count from `48 -> 26` and handling `0..1024` active cols/WG (`0%..100%` dense) cleanly.

---

## 1. Original `#918` Executive Summary & Baseline Shootout (`research/shannon-fast-codec`)

| Metric | Hard Baseline (`NC16-v5` / `v3` / `raw`) | Literal Shannon Floor | Frontier Winner (`research/shannon-fast-codec`) | Delta vs `NC16-v5` | Target Status |
|---|---|---|---|---|---|
| **Dense BF16 size** (1,055 tensors, 7.810 GiB raw) | `5.206 GiB` (`v5`, `10.67 b/wt`) / `5.1658 GiB` (`v5` per-tensor) | `5.125 GiB` (`10.50 b/wt`) | **`F4b BF16-SHK2-4W`: `5.1499 GiB`** (`10.5506 b/wt`, `+0.49%` vs Shannon) | **`-56.1 MiB`** vs live `v5` (`-15.9 MiB` vs per-tensor `v5`) | **MET (`<= 5.15 GiB`, `<= 0.5%` Shannon)** |
| **Dense BF16 live cold-DRAM GEMV** (`12288x3072`, `>= 200 MB` ring, `DPM=auto`) | `295.1 us` (`v5`, `168.6` DRAM / `255.9` eff) / `227.0 us` (`v3 nb=3`, `229.7` DRAM) / `335.1 us` (`raw`, `225.3` DRAM) | `~217.0 us` hardware floor (`49.85 MB / 229.7 GB/s`) | **`F4b BF16-SHK2-4W`: `243.9 us`** (`min 242.4 us`, `204.4 GB/s` DRAM, **`309.6 GB/s` eff raw**; `238.7 us` / `208.8 GB/s` best) | **`1.21x` faster than `v5`**, **`1.37x` faster than raw BF16**, faster than `v3 nb=4` (`247.9 us`) | **89-91% of live `229.7 GB/s` LPDDR5X ceiling** (honest miss of `>= 230 GB/s` / `350 GB/s` stretch due to `4.54 b/wt` 128-bit reservoir + `wg=64` 32/80 SIMD tail) |
| **Routed MXFP4 size** (14,336 experts, 28L, incl. E8M0+hdr) | `39.51 GiB` (`v5` full) / `39.21 GiB` (`v5` RM) | `38.73 GiB` global `H0` / `38.54 GiB` per-layer `H0` | **`F3 MX4-HUF-PAIR` (per-layer)**: **`39.06 GiB` (zskip)** / **`39.23 GiB` (RM ks4)** (`3.8216` / `3.8388 b/wt`, `+1.34%` / `+1.80%` incl. all wire metadata & LUTs) | **`-460 MiB` (zskip)** / **`-280 MiB` (RM ks4)** vs `v5` `39.51 GiB` | **MET (`<= 39.2 GiB` in zskip & global `F4 ks1` `39.20 GiB`)** |
| **Routed MXFP4 live cold-DRAM `w1`** (10 experts, `>= 160 MB` ring, `DPM=auto`) | `108.9 us` (`v5`, `146.0` DRAM / `153.5` eff) | `~67.8 us` DRAM floor (`15.57 MB / 229.7 GB/s`) | **`F3 MX4-HUF-PAIR`: `83.9 us`** (`min 83.3 us`, **`185.6 GB/s` DRAM**, **`199.2 GB/s` eff raw**, `1.50B` weights/s) | **`1.30x` faster than `v5`** (`-25.0 us`) | **BEATS `v5` BY 30% (`81%` of `229.7 GB/s` DRAM ceiling while decoding `125.8M` nibbles)** |
| **Routed MXFP4 live cold-DRAM `w2_rm(ks4)+comb`** (10 experts) | `579.6 us` (`v5`, `27.0` DRAM / `28.8` eff) | `~67.5 us` DRAM floor | **`F3 MX4-HUF-PAIR`: `155.2 us`** (`min 152.3 us`, `99.9 GB/s` DRAM, **`107.6 GB/s` eff raw**) | **`3.73x` faster than `v5`** (`-424.4 us`!), **even beats `v5` `w2_zskip` (`201.9 us`)** | **MASSIVE WIN (`3.73x` speedup)** |
| **Routed MXFP4 live cold-DRAM `w2_zskip+comb`** (10 experts, 16.7% active) | `201.9 us` (`v5`, `17.3` DRAM / `82.8` eff) | reduction-bound (`122,880` subgroup reductions) | **`F3 MX4-HUF-PAIR`: `193.7 us`** (`min 192.5 us`, `18.0 GB/s` DRAM, **`86.3 GB/s` eff raw**) | **`1.04x` faster than `v5`** (`-8.2 us`) | **BEATS `v5`** |
| **Combined MoE `w1 + w2`** (10 active experts, cold DRAM) | `310.8 us` (`v5` zskip) / `688.5 us` (`v5` RM) | - | **`239.1 us` (`F3` `w1 + w2_rm`)** / **`277.6 us` (`F3` `w1 + w2_zskip`)** | **`2.88x` faster than `v5` RM**, **`1.30x` faster than `v5` zskip** | **PRODUCTION WINNER** |

### Live Same-Session Hardware DRAM Ceiling (`flowz13`, `DPM=auto`, `kfd: idle`)
Measured immediately before the final shootout on `12288x3072` (`>= 200 MB` cold ring, `DPM=auto`, idle APU `7.6 W`):
- `raw_bf16_gemv` (`75.50 MB`): `p50 = 335.1 us` (`min = 333.4 us`) -> **`225.3 GB/s` DRAM**
- `v3 nc16_tans_bf16_gemv` (`nb=3`, `52.15 MB`, `5.42 GiB` model): `p50 = 227.0 us` (`min = 222.8 us`) -> **`229.7 GB/s` DRAM**, `332.6 GB/s` eff raw
- `v3 nc16_tans_bf16_gemv` (`nb=4`, `56.87 MB`): `p50 = 247.9 us` (`min = 242.2 us`) -> **`229.4 GB/s` DRAM**, `304.6 GB/s` eff raw

This establishes **`229.7 GB/s`** as the true live physical LPDDR5X ceiling on `flowz13` at `DPM=auto`.

---

## 2. Four Frontier GPU-Native Codec Families Designed & Evaluated

Every family was implemented in C11 (`packer/shannon_fast_codec.{h,c}`), compiled with `-O3 -Wall -Wextra` (`0` warnings), verified bit-exact (`memcmp == 0`) on CPU, and implemented as fused `gfx1151` wave64 GEMV + decode kernels in `kernels/gpu/nc16_sfc_bf16.loom` (`8` entries) and `kernels/gpu/nc16_sfc_mxfp4.loom` (`11` entries), all with `0` spills and `--sanitizer=all` clean:

1. **Family 1 - Wave64 Zero-LDS In-Register `ds_bpermute` (`BF16-ZLD64`, `MX4-ZLD64`)**
   - **`0` bytes LDS (`100%` occupancy)**! Replicates a `tlog=6` (`64`-entry) rANS LUT across the two 32-lane half-waves (`v_lo`, `v_hi` in 2 VGPRs) and looks up any state `0..63` via two `ds_bpermute_b32` + `scf.select`.
   - Eliminates LDS completely, proving that zero-LDS is bit-exact and `100%` occupancy, while quantifying the exact `ds_bpermute` + `tlog=6` quantization tradeoff (`+0.91%` BF16, `+1.91%` MXFP4, slower due to 2x `ds_bpermute` + serial rANS state chain).

2. **Family 2 - Multi-Stream Vectorized Register-rANS (`BF16-rANS11`, `MX4-rANS10`)**
   - **BF16:** `tlog=11` (`2048` entries, `8 KiB` LDS) **2-way interleaved** `rANS` (`2` independent states/lane hiding `v_mad_u32_u24` latency) + bitplane-split `sm6` (`sign<<5 | mant[4:0]`). Hits the **lowest BF16 size of all 5 families (`5.1483 GiB`, `+0.45%` vs Shannon!)**.
   - **MXFP4:** `tlog=10` (`2` scale buckets x `1024` entries, `8 KiB` LDS, `wg=256` = `100%` occ) pipelined `rANS` with `v_mad_u32_u24`.

3. **Family 3 - Zero-State-Chain Canonical Huffman + Super-LUT (`BF16-HUF2X`, `MX4-HUF-PAIR`)**
   - **`0` bytes initial-state metadata!** Eliminates serial ANS state dependencies completely.
   - **BF16:** `11`-bit (`2048`-entry, `8 KiB` LDS) canonical Huffman **2-symbol super-LUT** (decodes `2` symbols in 1 lookup whenever `len0 + len1 <= 11`, else `1` symbol) + `sm6`.
   - **MXFP4 (PRODUCTION WINNER):** `10`-bit (`2` scale buckets x `1024` entries) **paired magnitude Huffman (`8x8 = 64` pair symbols)** + inline non-zero signs (`0` sign bits spent on zero nibbles!). Wire LUT is `4 KiB` (`2048 x u16`); at workgroup entry each WG expands it on-the-fly into an `8 KiB` **32-bit pre-expanded FP32 LDS LUT** (`[3:0]=tot`, `[8:4]=31-clen`, `[13:9]=31-clen-nz0`, `[22:14]=mag0_f32>>22`, `[31:23]=mag1_f32>>22`) enabling direct FP32 reconstruction via `v_bfi_b32` with **zero `v_perm_b32` and zero `v_cvt_f32_i32`** (`-33%` VALU instructions/pair!).

4. **Family 4 - Bitplane / Magnitude-Split Fast GPU Codecs (`BF16-BPL-K3`, `BF16-SHK2-4W`, `MX4-BPL-RANS2`)**
   - **`F4a BF16-BPL-K3`:** `k=3` conditional mantissa (`128`-symbol `tlog=11` 4-way tANS on `delta_exp|mant[6:4]`) + bitplane-split `5`-bit `sm5` (`1280 B` per `K32` tile). Tightest 4-way tANS size (`5.1487 GiB`, `+0.46%` vs Shannon), `68` VGPRs due to 5-plane `sm5` bit unpacking.
   - **`F4b BF16-SHK2-4W` (PRODUCTION WINNER):** `k=2` conditional mantissa (`64`-symbol `tlog=11` **4-way pipelined tANS** with precomputed 11-bit mask in the `8 KiB` LDS entry) + coalesced `3x global_load_b32` `sm6` (`6` bits/wt) + **6 B/row packed 4x11-bit `init_st`** + `128`-bit bit-reservoir + wave-uniform `s_load_b128` for `x`. Hits **`5.1499 GiB` (`+0.49%` vs Shannon)** AND **`243.9 us` (`204.4 GB/s` DRAM, `309.6 GB/s` eff raw)** with `40` VGPRs and `0` spills!
   - **`F4 MX4-BPL-RANS2`:** Single-renorm **paired-magnitude `tlog=10` rANS** (`64` pair symbols -> 1 rANS step per 2 weights!) + inline non-zero signs (`8 KiB` LDS, `wg=256`, `100%` occ). Beats `F2 rANS10` by `1.18x` (`w1`) and `1.86x` (`w2_rm`) while hitting `39.10 GiB` (per-layer zskip) / `39.20 GiB` (global `ks1`).

---

## 3. Dense BF16 Shootout (Real `NemoChonk-Nano-95B` + Live `gfx1151` Cold DRAM)

### 3.1 Exact Wire-Byte Compression on 8 Real `NemoChonk-Nano-95B` Tensors (`0` Bit Error, `memcmp == 0`)

| Real 95B Tensor | `v5` per-tensor (`b/wt`) | `F1 ZLD64` (`b/wt`) | `F2 rANS11` (`b/wt`) | `F3 HUF2X` (`b/wt`) | `F4a BPL-K3` (`b/wt`) | **`F4b SHK2-4W`** (`b/wt`) |
|---|---:|---:|---:|---:|---:|---:|
| `gdp_wk` | 10.5694 | 10.5814 | 10.5361 | 10.5443 | 10.5380 | **10.5396** |
| `gdp_wq` | 10.5482 | 10.5924 | 10.5234 | 10.5422 | 10.5282 | **10.5272** |
| `gdp_wo` | 10.5579 | 10.5786 | 10.5273 | 10.5434 | 10.5288 | **10.5312** |
| `shared_w1` | 10.5783 | 10.5931 | 10.5423 | 10.5540 | 10.5443 | **10.5459** |
| `shared_w2` | 10.6331 | 10.6357 | 10.5935 | 10.6101 | 10.5825 | **10.5963** |
| `dense_w1` | 10.5837 | 10.5920 | 10.5424 | 10.5551 | 10.5448 | **10.5458** |
| `dense_w2` | 10.6140 | 10.6105 | 10.5707 | 10.5931 | 10.5609 | **10.5708** |
| `out_mid16k` | 10.6365 | 10.6313 | 10.5912 | 10.6029 | 10.5936 | **10.5948** |
| **8-tensor proj (`GiB`)** | 5.1786 | 5.1845 | 5.1611 | 5.1676 | 5.1615 | **5.1626** |
| **1,055-tensor cal (`GiB`)** | 5.1658 *(live shared `v5`: 5.206)* | 5.1717 | **5.1483** | 5.1548 | 5.1487 | **5.1499** |
| **Avg `b/wt` (1,055t cal)** | 10.5831 | 10.5952 | **10.5474** | 10.5606 | 10.5483 | **10.5506** |
| **`%` above `5.125 GiB` Shannon** | +0.80% *(live `v5`: +1.58%)* | +0.91% | **+0.45%** | +0.58% | +0.46% | **+0.49%** |

### 3.2 Live `gfx1151` Cold-DRAM Dense BF16 GEMV (`12288x3072`, `>= 200 MB` Ring, `DPM=auto`)

| Codec / Kernel | Wire `MB` (Raw `75.50 MB`) | Proj `GiB` (`%` vs Shannon) | Live `p50` (`min`) `us` | Physical DRAM `GB/s` | Effective Raw `GB/s` | `wg` | `VGPR` | `SGPR` | `LDS B` | Spills | Insns | Bit Err / Parity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `raw_bf16_gemv` *(ref)* | 75.50 | 7.810 (+52.4%) | 335.1 (333.4) | 225.3 | 225.3 | 64 | - | - | 0 | 0 | - | ref |
| `v3 nc16_tans_bf16_gemv` (`nb=3`) *(ref)* | 52.15 | 5.420 (+5.76%) | 227.0 (222.8) | 229.7 | 332.6 | 64 | 51 | - | 4096 | 0 | 2029 | ref |
| `v3 nc16_tans_bf16_gemv` (`nb=4`) *(ref)* | 56.87 | - | 247.9 (242.2) | 229.4 | 304.6 | 64 | 51 | - | 4096 | 0 | 2029 | ref |
| `v5 nc16_tans_bf16_v5` *(baseline)* | 49.75 | 5.206 (+1.58%) | 295.1 (-) | 168.6 | 255.9 | 64 | - | - | 4096 | 0 | - | baseline |
| `F1 sfc_bf16_zld64_gemv` | 49.49 | 5.1717 (+0.91%) | 427.5 (424.3) | 115.8 | 176.6 | 64 | 47 | 54 | **0** | **0** | 3462 | `0` err / `8.1e-6` |
| `F2 sfc_bf16_rans11_gemv` | 49.88 | **5.1483 (+0.45%)** | 315.1 (311.6) | 158.3 | 239.6 | 64 | 40 | 64 | 8192 | **0** | 4707 | `0` err / `8.3e-6` |
| `F3 sfc_bf16_huf2x_gemv` | 49.88 | 5.1548 (+0.58%) | 362.5 (358.9) | 137.6 | 208.2 | 64 | 44 | 54 | 8192 | **0** | 2014 | `0` err / `8.6e-6` |
| `F4a sfc_bf16_bpl_k3_gemv` | 49.88 | 5.1487 (+0.46%) | 349.0 (348.2) | 142.9 | 216.3 | 64 | 68 | 54 | 8192 | **0** | 1362 | `0` err / `8.6e-6` |
| **`F4b sfc_bf16_shk2_gemv` (WINNER)** | **49.85** | **5.1499 (+0.49%)** | **243.9 (242.4)** | **204.4** | **309.6** | **64** | **40** | **64** | **8192** | **0** | **2226** | **`0` err / `1.1e-5`** |

*(Exact 0.0 ULP standalone GPU decode verifiers also passed `--sanitizer=all` with `0` spills: `sfc_bf16_rans11_decode` wg=128 vgpr=44 sgpr=34 lds=8192 insns=760; `sfc_bf16_bpl_k3_decode` wg=128 vgpr=62 sgpr=36 lds=8192 insns=771; `sfc_bf16_shk2_decode` wg=128 vgpr=44 sgpr=36 lds=8192 insns=482.)*

---

## 4. Routed MXFP4 Shootout (Real `NemoChonk-Nano-95B` + Live `gfx1151` Cold DRAM)

### 4.1 Exact Wire-Byte Compression on 16 Real `NemoChonk-Nano-95B` Experts (Layers `5, 21, 41, 66`, `5,987,616` Nibbles/Expert, `27.91 KB` Avg E8M0+Hdr, `0` Bit Error)

| Codec Variant (incl. all E8M0, headers, group bases, init states & LUT overhead) | Avg Slab (`MB`) | Exact `b/wt` | Proj 28L (`14,336` exp) `GiB` | `%` above `H0` | Delta vs `NC16-v5` (`39.51 GiB`) |
|---|---:|---:|---:|---:|---:|
| *Shannon `H0` Global 2-bucket (incl. E8M0+hdr)* | *2.8362* | *3.7894* | *38.73* | *0.00%* | *-799 MiB* |
| *Shannon `H0` Per-Layer 2-bucket (incl. E8M0+hdr)* | *2.8224* | *3.7710* | *38.54* | *0.00%* | *-993 MiB* |
| `NC16-v5` (`MXFP4_QUAD8`, `tlog=8` 4-bucket, baseline) | 2.959 | ~3.95 | 39.51 *(RM: 39.21)* | - | baseline |
| `F1 ZLD64` (`RM ks4`, `0 B` LDS) | 2.8904 | 3.8619 | 39.47 | +1.91% | -41 MiB |
| `F2 rANS10` (`RM ks4`, global 2-bkt) | 2.8884 | 3.8591 | 39.44 | +1.84% | -72 MiB |
| `F3 HUF-PAIR` (`RM ks4`, global 2-bkt) | 2.8814 | 3.8498 | 39.34 | +1.60% | -174 MiB |
| `F3 HUF-PAIR` (`zskip`, global 2-bkt) | 2.8720 | 3.8372 | **39.21** | +1.26% | -307 MiB |
| `F4 BPL-RANS2` (`RM ks4`, global 2-bkt) | 2.8842 | 3.8535 | 39.38 | +1.69% | -133 MiB |
| `F4 BPL-RANS2` (`RM ks1`, global 2-bkt) | 2.8711 | 3.8361 | **39.20** | +1.23% | -317 MiB |
| `F4 BPL-RANS2` (`zskip`, global 2-bkt) | 2.8757 | 3.8423 | 39.27 | +1.40% | -246 MiB |
| **`F3 HUF-PAIR` (`RM ks4`, per-layer LUT billed `224 KiB`)** | **2.8731** | **3.8388** | **39.23** | **+1.80%** | **-287 MiB** |
| **`F3 HUF-PAIR` (`zskip`, per-layer LUT billed `224 KiB`) (SIZE + SPEED WINNER)** | **2.8603** | **3.8216** | **39.06** | **+1.34%** | **-461 MiB** |
| `F4 BPL-RANS2` (`RM ks4`, per-layer LUT billed `448 KiB`) | 2.8730 | 3.8385 | 39.23 | +1.79% | -287 MiB |
| `F4 BPL-RANS2` (`zskip`, per-layer LUT billed `448 KiB`) | 2.8635 | 3.8259 | **39.10** | +1.46% | -420 MiB |

### 4.2 Live `gfx1151` Cold-DRAM Routed MXFP4 MoE Shootout (10 Active Experts, `>= 160 MB` Ring, `DPM=auto`)

| Kernel | Wire `MB` (Raw `16.71 MB`) | Live `p50` (`min`) `us` | Physical DRAM `GB/s` | Effective Raw `GB/s` | Speedup vs `NC16-v5` | `wg` | `VGPR` | `SGPR` | `LDS B` | Occ | Spills | Insns |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`w1` + `clamped_relu2` (`125.8M` nibbles)** | | | | | | | | | | | | |
| `v5 nc16_tans_mxfp4_v5_w1` *(baseline)* | 15.90 | 108.9 (-) | 146.0 | 153.5 | 1.00x | - | - | - | - | - | 0 | - |
| `F1 sfc_mx4_zld64_w1` | 15.73 | 238.4 (236.6) | 66.0 | 70.1 | 0.46x | 128 | 32 | 38 | **0** | 100% | **0** | 548 |
| `F2 sfc_mx4_rans10_w1` | 15.73 | 152.1 (151.5) | 103.4 | 109.8 | 0.72x | 256 | 27 | 42 | 8192 | 100% | **0** | 464 |
| **`F3 sfc_mx4_huf_pair_w1` (WINNER)** | **15.57** | **83.9 (83.3)** | **185.6** | **199.2** | **1.30x** | **256** | **36** | **38** | **8192** | **100%** | **0** | **843** |
| `F4 sfc_mx4_bpl_rans2_w1` | 15.73 | 129.4 (128.9) | 121.6 | 129.2 | 0.84x | 256 | 31 | 40 | 8192 | 100% | **0** | 541 |
| **`w2_rm(ks4)` + `sfc_mx4_w2_combine`** | | | | | | | | | | | | |
| `v5 nc16_tans_mxfp4_v5_w2_rm + comb` *(baseline)* | 15.65 | 579.6 (-) | 27.0 | 28.8 | 1.00x | - | - | - | - | - | 0 | - |
| `F1 sfc_mx4_zld64_w2_rm + comb` | 15.63 | 407.9 (403.9) | 38.3 | 41.0 | 1.42x | 64 | 29 | 56 | **0** | 100% | **0** | 352 |
| `F2 sfc_mx4_rans10_w2_rm + comb` | 15.63 | 342.7 (341.4) | 45.6 | 48.8 | 1.69x | 256 | 23 | 50 | 8192 | 100% | **0** | 336 |
| **`F3 sfc_mx4_huf_pair_w2_rm + comb` (WINNER)** | **15.51** | **155.2 (152.3)** | **99.9** | **107.6** | **3.73x** | **256** | **44** | **52** | **8192** | **100%** | **0** | **1199** |
| `F4 sfc_mx4_bpl_rans2_w2_rm + comb` | 15.63 | 184.6 (180.7) | 84.7 | 90.5 | 3.14x | 256 | 48 | 54 | 8192 | 100% | **0** | 1222 |
| **`w2_zskip` (16.7% active) + `combine`** | | | | | | | | | | | | |
| `v5 nc16_tans_mxfp4_v5_w2_zskip + comb` *(baseline)* | 3.49 active | 201.9 (-) | 17.3 | 82.8 | 1.00x | - | - | - | - | - | 0 | - |
| **`F3 sfc_mx4_huf_pair_w2_zskip + comb` (WINNER)** | **3.48 active** | **193.7 (192.5)** | **18.0** | **86.3** | **1.04x** | **256** | **40** | **40** | **9216** | **87%** | **0** | **1586** |
| `F4 sfc_mx4_bpl_rans2_w2_zskip + comb` | 3.48 active | 228.3 (222.8) | 15.3 | 73.2 | 0.88x | 256 | 42 | 42 | 9216 | 87% | **0** | 1592 |

*(Deterministic `sfc_mx4_w2_combine`: `wg=256`, `vgpr=3`, `sgpr=14`, `lds=0`, `100%` occ, `0` spills, `43` insns. All MXFP4 GPU `--sanitizer=all` parity errors: `w1 = 6.01e-5`, `w2_rm = 7.27e-6 .. 1.05e-5`, `w2_zskip = 6.79e-6`.)*

---

## 5. Key `gfx1151` + Loom 0.3 Micro-Architectural Findings (and Negative Results)

1. **On-the-Fly 16b -> 32b Pre-Expanded FP32 LDS LUT + `v_bfi_b32` (`MX4-HUF-PAIR`, `-17%` latency):**
   - Expanding the `4 KiB` wire LUT into an `8 KiB` `u32` LDS LUT at WG entry (`[3:0]=tot`, `[8:4]=31-clen`, `[13:9]=31-clen-nz0`, `[22:14]=mag0_f32>>22`, `[31:23]=mag1_f32>>22`) replaces `v_bfe` + `v_perm_b32` + `v_cvt_f32_i32` + `v_xor_b32` with 2-op shifts + `v_bfi_b32` sign injection (exploiting IEEE-754 `(-0.0)*x + acc == acc` for zero nibbles), cutting `MX4-HUF-PAIR` from `26` to `18` VALU insns/pair (`-33%` VALU) with zero wire-format change.
   - Result: `w1` dropped `101.6 -> 83.9 us` (`185.6 GB/s` DRAM), `w2_rm` dropped `194.3 -> 155.2 us`, and `w2_zskip` dropped `205.0 -> 193.7 us`.

2. **Loom 0.3 Back-Edge `s_waitcnt vmcnt(0)` Rule (Negative Result Avoided):**
   - ISA disassembly proved Loom 0.3 always emits `s_waitcnt vmcnt(0)` before every `scf.for` back-edge branch. Cross-iteration software prefetch at the end of a loop stalls synchronously 1 instruction later (regressing `SHK2` `238.7 -> 290.3 us` and `MX4 w1` `100.4 -> 126.1 us`). Always issue burst VMEM loads at the **top** of the loop body (`w_pref` before the 8-weight inner decode in `MX4`, `p0..p2 + w0..w1` before `Q0+Q1` in `SHK2`).

3. **`global_load_b96_saddr` Non-Power-of-2 Cache-Line Penalty (Negative Result Verified):**
   - Repacking `sm6` from `[N_grp, K16, 3, 64]` (`3 x global_load_b32`, 3 aligned 256 B planes) to `[N_grp, K16, 64, 3]` (`1 x global_load_b96_saddr`, 12 B/lane) **regressed all 4 BF16 `sm6` families** (`F1 +8.2 us`, `F2 +4.1 us`, `F3 +1.6 us`, `F4b +11.2 us`) due to 12-byte strides straddling cache-line boundaries. Reverted to `3 x global_load_b32`.

4. **Why `BF16-SHK2-4W` Sits at `204.4-208.8 GB/s` vs `v3`'s `229.7 GB/s` (Honest Root Cause):**
   - `v3` (`5.42 GiB`, `nb=3`) keeps `8` bits/wt raw (`1 x b128` load) and only `3.0 b/wt` in the tANS stream (`96`-bit reservoir, `284` VALU/16 wts, zero escape checks).
   - Reaching `5.150 GiB` (`+0.49%` vs Shannon) moves `2` mantissa bits into the `tlog=11` entropy coder (`4.54 b/wt` stream, `128`-bit reservoir for 8-wt refill safety, `64`-symbol escape check), adding ~`90` VALU + `2` VMEM loads per 16 weights. On `N=12288`, `wg=64` produces `192` waves across `80` SIMDs (`3` waves on 32 SIMDs, `2` on 48 SIMDs -> `1.25x` SIMD wave imbalance), leaving a ~`22-27 us` gap above the `217.0 us` hardware DRAM floor while still beating `NC16-v5` by `1.21x` (`-51 us`, `-56 MiB`) and raw BF16 by `1.37x` (`-91 us`).

5. **Routed `w2_rm(ks4)` Beats `w2_zskip` at `16.7%` Sparsity (`155.2 us` vs `193.7 us`):**
   - In `w2_rm(ks4)`, caching the superblock index `prev_sb` (`8`-weight unrolled fast path when `sb0 == sb7`, `~78%` hit rate) cuts `w2_scales` loads by `31x` and merges `8` FMAs under `1` scale multiply, delivering `155.2 us` (`3.73x` faster than `v5`'s `579.6 us`) and beating even `w2_zskip` (`193.7 us`, which is bottlenecked by `122,880` wave64 `subgroup.reduce<addf>` operations even after `wg=256` compaction). For `<= 15%` active sparsity or maximum compression (`39.06 GiB`), `w2_zskip` saves another `170 MiB`; for minimum latency (`239.1 us` total `w1+w2`), `w2_rm(ks4)` wins outright.

6. **Loom `subgroup.reduce` Uniformity & SMEM `lat_in` Guarding:**
   - Enclosing wave-derived `i1` guards around `kernel.subgroup.reduce<addf>` must be wrapped in `kernel.subgroup.vote.any` (satisfying `LOOM_VALUE_FACT_UNIFORM_SCOPE_SUBGROUP`), while workgroup-uniform selectors guarding `kernel.barrier<workgroup>` must remain unwrapped (`STRUCTURE/038`). Clamping out-of-range wave `grp` to `wg_grp0` keeps `lat_in` in SMEM `s_load_b128` while staying `--sanitizer=all` clean.

---

## 6. Production Recommendation & Deliverables

- **Dense BF16 Winner:** **`BF16-SHK2-4W`** (`sfc_bf16_shk2_gemv` / `sfc_bf16_shk2_decode` in `kernels/gpu/nc16_sfc_bf16.loom`, C reference `sfc_bf16_shk2_{encode,decode}` in `packer/shannon_fast_codec.{h,c}`) - `5.1499 GiB` (`+0.49%` vs literal Shannon, `-56 MiB` vs `NC16-v5`), `243.9 us` (`204.4 GB/s` DRAM / `309.6 GB/s` eff raw, `1.21x` faster than `v5`, `1.37x` faster than raw BF16), `40` VGPRs, `0` spills, `0` bit error.
- **Routed MXFP4 Winner:** **`MX4-HUF-PAIR`** (`sfc_mx4_huf_pair_{w1,w2_rm,w2_zskip}` + `sfc_mx4_w2_combine` in `kernels/gpu/nc16_sfc_mxfp4.loom`, C reference `sfc_mx4_huf_pair_*` in `packer/shannon_fast_codec.{h,c}`) - `39.06 GiB` (per-layer zskip, `-461 MiB` vs `v5`) / `39.23 GiB` (per-layer RM `ks4`, `-287 MiB` vs `v5`), `w1 = 83.9 us` (`185.6 GB/s` DRAM, `1.30x` vs `v5`), `w2_rm(ks4)+comb = 155.2 us` (`3.73x` vs `v5`), `w2_zskip+comb = 193.7 us` (`1.04x` vs `v5`), `100%` occ (`87%` zskip), `0` spills, `0` bit error.

### Artifacts & Verification Ledger
- `packer/shannon_fast_codec.h`, `packer/shannon_fast_codec.c`, `packer/Makefile` - `make -C packer libshannon_fast_codec.so` (`0` warnings)
- `kernels/gpu/nc16_sfc_bf16.loom` (`8` entries, `0` spills), `kernels/gpu/nc16_sfc_mxfp4.loom` (`11` entries, `0` spills)
- `tests/test_shannon_fast_codec.py --mode all` - PASS (`memcmp == 0` on all `65,536` BF16 bit patterns, synthetic MXFP4, `8` real 95B dense BF16 tensors, `16` real 95B routed MXFP4 experts global & per-layer)
- `tests/test_shannon_fast_gpu.py --mode all` - PASS (`--sanitizer=all` on all `19` GPU kernels + live cold-DRAM `>= 160-200 MB` `DPM=auto` benchmarks)
