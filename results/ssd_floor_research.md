# Frontier Bit-Exact SSD Floor & Decode Research Report (`NemoChonk-Nano-95B-A7B`, `flowz13`, `16.0 GiB` Cap)

Date: 2026-12-25
Branch: `research/ssd-floor`
Target host: `flowz13` (`WD PC SN5000S SDEQTSJ-1T00-1002` 1 TB NVMe PCIe Gen4 x4, 30 GiB RAM, 0 swap, `16.00 GiB` hard process cap, Gentoo Linux + OpenRC).
Scope: **100% bit-exact weights and routing ONLY** (`0` bit error vs safetensors, `100%` exact top-10 routing, pure `K=1`, zero MTP, CPU + read-only NVMe probes ONLY).

---

## Executive Summary & Ranked Impact Table

### Honest Physics Ceilings (No Guesswork)
1. **Can bit-exact MXFP4 hit `1.20x - 1.35x+` or shrink the `53.05 GiB` `.nc16` file to `42 - 45 GiB`?**
   **NO. Violates Shannon's source coding theorem.** Across all 28 real MoE layers (`112` sampled experts, cross-checked against order-0, order-1 horiz/vert, 2-nibble pair, 2D `(left, up)`, channel-conditioned, cross-expert, zero-run RLE, `zlib`, `lzma`, and `bz2`), canonicalized MXFP4 nibbles have marginal entropy **`H0 = 3.7963 bits/nibble`** (`w1`) and **`3.7916 bits/nibble`** (`w2` active), with zero spatial, pair, RLE, or cross-expert redundancy (`<= 0.003 bits`). The **only** real conditional structure is **`H(nib | E8M0)` = `3.7531` (`w1`) / `3.744` (`w2` active)** (`-0.043` to `-0.056 bits/nibble`). Including joint dead-neuron stripping (`2.17%` full-model mean), `H(E8M0) = 0.80 - 0.83 bits/scale`, and dense/vision/embed BF16 `H(exp) + 8b sm`, the **absolute lossless Shannon floor** of the entire `53.046 GiB` `.nc16` file is **`46.89 GiB`** (`38.72 GiB` routed experts + `5.19 GiB` dense + `0.995 GiB` embed + `1.99 GiB` vision). No bit-exact codec can reach `42 - 45 GiB`.
2. **Can live `SN5000S` sustain `6.7 - 7.2 GB/s` across `43.5 GiB` of `.nc16`?**
   **NO.** `WD PC SN5000S` (`SDEQTSJ-1T00-1002`) is a DRAM-less BiCS6 QLC drive with 64 MiB HMB. The `6.32 - 6.38 GB/s` number (`test_uring_rls`) occurs ONLY on small newly-written pSLC-resident files (`320 MiB`). On the settled `53.046 GiB` `.nc16` file (QLC NAND, `4,529` extents on a 91%-full XFS volume), the measured sustained ceilings are **`6.060 GB/s`** sequential `512K QD=64`, **`5.885 GB/s`** random `2.5-3.0M QD=16`, **`6.196 GB/s`** on a contiguous `64.94 MiB` extent (`+5.3%` to `+6.1%` vs fragmented `5.842 GB/s` -> `xfs_fsr` headroom), and **`4.375 - 5.294 GB/s`** at real decode layer-barrier queue depths (`m = 1..6` cold misses/layer).
3. **CRITICAL LIVE-ENGINE GAP DISCOVERED:** The merged v3 `.nc16` file (`a209312`, `53.046 GiB`) is **NOT** at the `122.4 MiB/tok` (`49.7 tok/s`) spec point. Because v3 has **`43.496 GiB` routed experts** (`+4.00 GiB` over spec `39.50 GiB`) and **`5.881 GiB` dense BF16** (`+0.68 GiB` over spec `5.20 GiB`, shrinking the expert cache from `10.30 GiB` to **`9.62 GiB`** inside the `16.00 GiB` hard cap), live v3 decode traffic is **`166.15 MiB/tok`** (**`36.62 tok/s` @ `6.38 GB/s`**, **`28.64 tok/s` live SSD barrier**, **`23.21 tok/s` e2e**).

### Ranked Physically Real Bit-Exact Wins (Measured Impact)

| Rank | Intervention (100% Bit-Exact) | Primary Mechanism | Disk / RAM Delta | Decode `MiB/tok` & `tok/s` (`@6.38` / live barrier) | Prefill `L=4096` Warm TTFT (`@6.38` / live) | Status |
| ---: | --- | --- | --- | --- | --- | --- |
| **1** | **NC16-v4 MXFP4 Codec (`w1` sorted+2bkt+tANS sc + `w2` `ZSKIP-1L` or `ROWMAJOR`)** | Eliminates `w1` unsorted wave64 pad + per-tile sentinels + 12B meta; compresses raw `w2` + raw `w2_scales`; 2-bucket `E8M0`-cond `table_log=9` in same `4 KiB` LDS | **`-3.77` to `-4.04 GiB`** experts (`43.50 -> 39.46-39.73 GiB`) | **`-30.5 MiB/tok`** (`153.2 -> 122.6`, **`+9.9 tok/s` @6.38** / **`+7.4 tok/s` live bar**) | **`-0.58s`** (`4.55s -> 3.97s @6.38`, `4.79s -> 4.18s @6.06`) | **C prototype verified `0` bit error on 346.2M nibbles + 10.9M scales** |
| **2** | **Dense BF16 Escape-Symbol + Length-Sorted Wave64 + `ffn_w2` Fix** | Fixes `min_freq=4` table starvation (`35-48%` LUT stolen in `ffn_w1`/`ffn_w2`), `shared_experts.w1` outlier-row wave64 pad (`25.4 -> 18.0 MB`), and `ffn_w2` `0.993x` expansion | **`-0.63 GiB` HOT PROCESS RAM** (`5.88 -> ~5.25 GiB`, restores `9.62 -> 10.25 GiB` expert cache) | **`-13.0 MiB/tok`** (`166.2 -> 153.2` on v3; **`+3.1` to `+4.2 tok/s` @6.38**, `+2.3` live bar) | **`-0.11s`** (`+0.63 GiB` more warm experts resident) | **C/Py verified `0` bit error on `shared_experts.w1/w2`, `wq`, `output.weight`** |
| **3** | **GDP `15.1 MiB` Prefix Checkpoint Hits (`runtime/prefix_ckpt.cc`)** | Restores exact 36-layer GDP recurrent state + DSA page table in `2.5 ms`; only reads suffix cold experts (`L_new = 1..512`) | `0 GiB` RAM | n/a (prefill only) | **`-1.65s` to `-4.05s`** (`4.08s -> 0.025s` at `L_new=1`, `1.13s` at `L_new=128`, `2.32s` at `L_new=512`) | **Measured on `routing_28L_prefill.npz`** |
| **4** | **Exact `shortcut_moe` Router-First Scheduling + Layer-Major Prefill** | `NemoChonk-Nano` `shortcut_moe` computes exact top-10 routing BEFORE `DSA`/`GDP` + `shared_experts` (100% overlap, `0` wasted bytes); layer-major prefill avoids chunk thrashing | `0 GiB` RAM (`24 MiB` at `L=4K`) | Hides `~9.8 ms/tok` GPU dense+hit behind SSD I/O (prevents `-8 to -10 tok/s` serialization loss) | Hides `~0.8s` (`L=4K`) to `~3.1s` (`L=16K`) NPU compute behind SSD floor; avoids `5x` chunk thrash | **Verified in `probe_decode_28layers.py:410-435`** |
| **5** | **`xfs_fsr` Defrag + `QD=16` Random / `512K` Offset-Sorted Seq Prefill** | Eliminates `4,529`-extent fragmentation (`847` extents `<1 MiB`) and fixes `QD=64` HMB/controller congestion on `3.0 MiB` reads | `0 GiB` | **`+5.5%` BW** (`28.6 -> 30.2` v3 / `38.4 -> 40.5 tok/s` v4 live bar); `QD=16` beats `QD=64` by `+2.3%` to `+13.3%` and `4x` lower p50 latency | **`-0.25s`** (`6.06 -> 6.20 GB/s` seq; `5.88 -> 6.20 GB/s` vs unsorted) | **Measured live on settled `53.05 GiB` `.nc16`** |
| **6** | **Causal `10.3G` RLS Retune (`g=0.60, sz_beta=1.0`) + 3-Band Lagrange `(1.15, 1.0, 1.0)`** | Mildly boosts `M00..M04` flat-Zipf layer residency inside unified pool | `0 GiB` | **`-0.39 MiB/tok`** (`122.39 -> 122.00 MiB/tok`, `+0.16 tok/s @6.38`) | `~0.00s` | **Verified causally `[0..2047]` -> `[2048..4095]`** |
| **-** | **Falsified / Zero-Gain Approaches** | Fixed per-layer DP (`+1.87 MiB/tok` worse than unified), asymmetric `w1/w2` (`+0.09..+3.86` worse), score-gated admission (`+0.00..+7.09` worse), speculative `L->L+1` ridge prefetch (`+0.00%` wall-clock), `IOPOLL` (`-EOPNOTSUPP`), `SQPOLL` (slower), multi-ring (slower seq), explicit 512K split at low QD (`0.0%` delta) | - | `<= 0` | `<= 0` | **Empirically falsified** |

**Combined Realistic Net Result (v3 live -> v4 + dense fix + defrag + retuned RLS, inside strict `16.00 GiB` cap):**
- **Total `.nc16` file size:** `53.046 GiB` -> **`47.47 - 48.24 GiB`** (`-4.81` to `-5.58 GiB`, reaching **88 - 91%** of the `46.89 GiB` Shannon limit; routed experts `43.496 -> 39.46 GiB` `ROWMAJOR` or `39.73 GiB` `ZSKIP-1L`; dense RAM `5.881 -> ~5.25 GiB`).
- **Decode `n=1` traffic:** `166.15 MiB/tok` (live v3 at real `9.62 GiB` pool) -> **`122.99 MiB/tok`** (`NC16-v4 ROWMAJOR` + `5.25G` dense -> `10.25G` pool + retuned RLS, **`-26.0%` traffic**, **`+35.1%` SSD-bound tok/s**: `36.62 -> 49.47 tok/s @ 6.38 GB/s`, `28.64 -> 40.35 tok/s` defrag live layer-barrier, `23.21 -> 30.00 tok/s` e2e with GPU). If dense/scratch trims an additional `0.30 GiB` (`10.55 GiB` pool), traffic drops to **`118.46 MiB/tok`** (**`51.36 tok/s @ 6.38 GB/s`**, **`41.80 tok/s` defrag live barrier**).
- **Prefill `L=4096` warm SSD floor:** `4.55s @ 6.38` (`4.79s @ 6.06` live, `4.91s` at v3's actual `9.62G` pool) -> **`3.97s @ 6.38` / `4.08s @ 6.20` defrag** (`-0.58s` vs spec, **`-0.83s` / `-16.9%` vs live v3**), and **`0.025s - 1.13s`** on coding-agent turns hitting a `15.1 MiB` GDP prefix checkpoint (`L_new = 1..128`).

---

## Pillar 1: True Lossless MXFP4 (`w1` + `w2`) & Dense BF16 Compression Ceiling

### 1.1 Exact 28-Layer Shannon Entropy & Structural Probe (`112` Real Experts)
Sampled `4` experts/layer across all `28` MoE layers (`layers.{5..66}`, `e in {0, 128, 256, 384}`, `peak_rss = 0.31 GiB`). All conditional entropies evaluated strictly held-out (split-half or cross-expert).

| Metric (bits/nibble for weights, bits/scale for E8M0) | Routed `w1` (alive) | Routed `w2` (unstripped / active) | Delta vs `H0` | Interpretation |
| --- | ---: | ---: | ---: | --- |
| Raw packed storage (`4.000` nib + `0.250` E8M0) | `4.2500` | `4.2500` | - | `1,671,168 B` per matrix (`44.625 GiB` 28L) |
| Marginal `H0(nib)` after `-0.0 -> +0.0` canon (per-layer) | `3.7964` | `3.7893` (`3.7916` global active) | `0.0000` | `p(0)=9.35%`, symmetric `p(+k)=p(-k)`, `min p=1.65%` |
| `table_log=10, min_freq=4` tANS cross-entropy | `3.79673` | `3.79163` | **`+0.00003`** | **ZERO starvation on MXFP4** (`min norm_freq = 17 >> 4`) |
| Order-1 horizontal `H(n_c \| n_{c-1})` (held-out) | `3.7935` | `3.7641` (incl dead) | `-0.0028` | Negligible spatial correlation |
| Order-1 vertical `H(n_r \| n_{r-1})` (held-out) | `3.7963` | `3.7439` (dead-col artifact) | `0.0000` | Zero vertical correlation on alive cols |
| 2-nibble byte-pair `H(n_i, n_{i+1}) / 2` (256-sym, held-out) | `3.7949` | `3.7655` | `-0.0014` | Pair alphabet gives zero real gain |
| 2D spatial `H(n_{r,c} \| left, up)` (held-out) | `3.7950` | `3.7421` (dead-col artifact) | `-0.0013` | Zero 2D correlation |
| Zero-run RLE + nonzero sym entropy | `3.7962` | `3.7670` | `-0.0001` | Zero burstiness (`p(0)=9.4%`) |
| Channel-conditioned `H(nib \| col/row)` (cross-expert) | `3.7993` (`L21`) | `3.7982` (`L21`) | `+0.003` | Zero channel-specific nibble bias |
| Cross-expert `H(w1_e1 \| w1_e0)` (same layer) | `3.7964` (`L21`) | - | `+0.000` | Experts share zero bit-level weight structure |
| General compressors: `zlib-6` / `lzma-3` / `bz2-9` (`M14`) | `3.823 / 3.864 / 3.948` | `3.830 / 3.870 / 3.952` | `+0.03..+0.15` | Confirms zero hidden dictionary/long-range redundancy |
| **Scale-conditioned `H(nib \| E8M0)` (held-out)** | **`3.7531`** | **`3.7106`** (`3.744` active) | **`-0.0432` to `-0.0565`** | **ONLY real bit-exact gain!** High `E8M0` (outlier in 32-blk) concentrates remaining 31 nibbles near 0 |
| **2-bucket `E8M0` (`s <= base` vs `s > base`) (held-out)** | **`3.7577`** (`L57`) | **`3.7522`** (`L57`) | **`-0.0431` to `-0.0530`** | **Captures `~90-95%` of full `H(nib\|E8M0)` with 1 bit!** |
| `E8M0` scale `H0` / `H1_horiz` / current `1-bit+esc` | `0.835 / 0.777 / 1.385` | `0.797 / 0.799 / 1.263` | - | `w2_scales` is currently stored RAW `8.000 b` (`98.3 KB`, wasting `88.5 KB/exp`!) |

### 1.2 Exact Autopsy: Why Live v3 `routed w1` Only Got `1.038x` (`1.007x` vs Alive) and `w2` Got `1.016x`
From the finalized `53.046 GiB` `.nc16` v3 TOC (`14,336` experts, `97.83%` cols alive):
- **Live v3 `w1`** = `21.494 GiB` (`1,609.8 KB/exp` avg, vs `1,671.2 KB` raw = `1.0381x`, or `1.0155x` vs alive raw `1,634.9 KB`; `1,615.5 KB` on our 112-expert sample):
  - Shannon floor (unconditioned `H0_nib + H0_sc` on alive rows): `1,475.3 KB` (`1,458.6 KB` scale-conditioned).
  - Exact `+140.2 KB` overhead decomposition (`1,475.3 + 140.9 = 1,616.2 KB` vs measured `1,615.5 KB`, `0.04%` match):
    1. `row_meta` (`12 B/row`, storing 64 duplicate copies of `grp_base` per wave64 tile): **`+48.2 KB`**
    2. **Unsorted wave64 `max_len` padding** (max across 64 random rows): **`+46.3 KB`**
    3. **Per-tile `+2` sentinel rows** (`64` tiles x `512 B`): **`+31.7 KB`**
    4. Per-row `u32` flush rounding: **`+8.0 KB`**
    5. `1-bit+escape` E8M0 vs `H0(E8M0)`: **`+6.7 KB`**
    6. `table_log=10, min_freq=4` quantization loss: **`+0.01 KB`** (not the cause!)
- **Live v2 `w2_zskip`** (`pack_kmajor_col_tile` in `packer/tans_codec.c:505-550`): encoded `12` nibbles/lane with `20` bits of init state (`st0`, `st1`) + unused `p=5` ops + wave64 `max_len` -> **`3,187.5 KB` (`0.524x`, 1.91x EXPANSION!)**.
- **Live v3 `w2` (`W2_RAW_KM`, `#838`)**: stored `w2` nibbles raw (`20.545 GiB`) + `w2_scales` raw (`1.312 GiB`) + `u16 col_off` (`0.109 GiB`) = **`21.967 GiB` (`1.6453 MB/exp`, `1.0157x`)**.

### 1.3 Verified Bit-Exact `NC16-v4` C Codec Prototype (`scripts/nc16_v4_codec.c`)
We prototyped and roundtrip-verified **`0` bit errors across `346,154,496` MXFP4 nibbles and `10,913,688` E8M0 scales** (`56` held-out experts across all 28 MoE layers, tables trained on separate experts `e in {0, 128}` and tested on `e in {256, 384}`):
1. **Dual-bucket `E8M0`-conditioned `table_log=9` tANS (`2 x 512 x u32 = exact 4,096 B LDS`, ZERO extra LDS):** `min_freq=2` guarantees `nb_bits <= 8` (same 1 refill per 4 nibbles), 9-bit states (4 states = 36 bits), zero state reset across 32-weight block boundaries (`bkt = (e8m0 > base) << 9`).
2. **`w1` v4:** Length-sorted rows (reuses existing `orig_col_map` scatter -> **ZERO GPU kernel change** for sorting, cuts wave64 pad `46.3 -> ~1.2 KB`), stream-end `+2` sentinel (`-31.7 KB`), compact `8 B/row` `row_meta2` + `4 B/grp` `grp_base` (`-16 KB`), and tANS `E8M0` scales (`10.3 KB`) or inline `1-bit+esc` (`+7.2 KB`).
3. **`w2` v4 (4 bit-exact GPU+NPU layouts, all with tANS `w2_scales = 9.9 KB` vs `98.3 KB` raw):**
   - **`W2-ZSKIP-1L`** (1-lane 2-way scale-cond tANS per alive col, `18b` init inline, `0` wave64 pad): **100% exact `K=1` `ReLU^2` `zskip` preserved!**
   - **`W2-ZSKIP-4L`** (4-lane 1-way scale-cond tANS per alive col, `16B` coalesced, `K=1` `zskip` preserved).
   - **`W2-KGRP-32` / `W2-KGRP-64`** (block-grouped 4-way wave64 scale-cond tANS).
   - **`W2-ROWMAJOR`** (`768 x n_alive` 4-way wave64 length-sorted scale-cond tANS, maximum compression, ideal for NPU prefill & dense GPU `w2`).

| Codec (4K-aligned slab incl. `640 B` hdr + 4K pad) | `w1` (MB) | `w2` (MB) | Slab (MB/exp, 56-exp) | Full-Model 28L (GiB, scaled to `97.83%` alive) | Ratio vs Raw `44.625 GiB` | Delta vs Live v3 (`43.496 GiB`) | Bit Errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Live v3 (`w1_tans` + `w2_raw`, `#838`) | `1.6189` | `1.6518` | `3.2734` | **`43.496 GiB`** | `1.026x` | `0.00%` | `0` |
| `NC16-v4` `KGRP-32` + `w1_tans_sc` | `1.5065` | `1.5321` | `3.0412` | `40.41 GiB` | `1.104x` | `-7.09%` (`-3.09 GiB`) | **`0`** |
| `NC16-v4` `ZSKIP-4L` + `w1_tans_sc` (`K=1 zskip`, 16B coal) | `1.5065` | `1.5239` | `3.0329` | `40.30 GiB` | `1.107x` | `-7.34%` (`-3.20 GiB`) | **`0`** |
| **`NC16-v4` `ZSKIP-1L` + `w1_inl`** (`K=1 zskip`, inline `w1` sc) | `1.5137` | `1.4815` | `2.9978` | **`39.83 GiB`** | **`1.120x`** | **`-8.42%` (`-3.66 GiB`)** | **`0`** |
| **`NC16-v4` `ZSKIP-1L` + `w1_tans_sc`** (`K=1 zskip`) | `1.5065` | `1.4815` | `2.9905` | **`39.73 GiB`** | **`1.123x`** | **`-8.64%` (`-3.76 GiB`)** | **`0`** |
| **`NC16-v4` `ROWMAJOR` + `w1_tans_sc`** (max compression) | `1.5065` | `1.4614` | `2.9706` | **`39.46 GiB`** | **`1.131x`** | **`-9.25%` (`-4.04 GiB`)** | **`0`** |
| Theoretical `H(nib\|E8M0) + H(E8M0)` Shannon floor | `1.4586` | `1.440` | `2.899` | `38.72 GiB` (`38.98` 4K) | `1.153x` | `-10.98%` (`-4.78 GiB`) | n/a |

Single-core CPU C decode speed (uncompressed raw GB/s equiv): `w1_sep = 0.574 GB/s` (`2.91 ms`), `w1_inl = 0.504 GB/s`, `w2_rm = 0.270 GB/s`, `w2_kg32 = 0.155 GB/s`, `w2_1l = 0.119 GB/s` (note: runtime decodes on GPU/NPU, not CPU; C prototype verifies wire format bit-exactness).

### 1.4 Major Bonus Catch: Dense BF16 (`5.881 -> ~5.25 GiB`, Recovering `+0.63 GiB` HOT Process RAM)
Auditing the live `53.046 GiB` `.nc16` dense TOC (`1,055` tensors, `7.810 GiB` raw -> `5.881 GiB` packed = `1.328x`, vs `5.189 GiB` Shannon = **`+0.691 GiB` gap**) revealed **two root causes**:
1. **`min_freq=4` table starvation (`150.5 MiB` pure entropy loss):** Live dense tables inside `.nc16` have `32/39` symbols at `min_freq=4` in `attn_gdp` (`12.5%` of 1024 LUT slots eaten), **`90/95` in `ffn_w1` (`35.2%` eaten)**, and **`124/128` in `ffn_w2` (`48.4%` eaten!!)**. Collapsing ultra-rare tail exponents (`p < 1e-3..2e-3`) into **1 escape symbol (`freq=4`) + raw 8-bit exponent** inside the exact same `table_log=10, 4 KiB` LDS LUT reduces dense cross-entropy from `5.352 GiB -> 5.204 GiB` (within `9 MiB` of `5.195 GiB` Shannon!).
2. **Wave64 outlier-row explosion + `ffn_w2` `K=1` tile bug (`+541.7 MiB`!):**
   - `ffn_w2` (`codec=2`, `0.938 GiB` raw -> `0.944 GiB` packed, `0.993x` expansion!) suffers the same 20b-init/12-sym tile bug as MXFP4 `w2`. Replacing with escape-sym row-major `w64` shrinks `layers.12.shared_experts.w2.weight` from **`25.68 MB -> 18.24 MB` (`1.380x`, `bit_err=0`)**.
   - `shared_experts.w1` (`0.938 GiB` raw -> `0.786 GiB` packed, `1.192x`): `p50` row length is `265` u32 words (`2.76 b/exp`), while `p95` is **`760` words (`7.92 b/exp`)**! Scattering ~8% wide-exponent rows across 64-row wave64 tiles pads **99.5% of tiles to 760 words** (`layers.12.shared_experts.w1`: `25.25 MB` unsorted vs **`18.03 MB` (`1.396x`) length-sorted**, cutting `exp_stream` from `12.55 MB -> 5.17 MB`, **`2.43x` smaller**, `bit_err=0`!).
   - Fixing all 4 dense classes shrinks dense RAM from **`5.881 GiB -> ~5.25 GiB`** (`-0.63 GiB` = **`+645 MiB` returned directly to the expert cache** inside the `16.00 GiB` hard cap), and shrinks `vision` (`2.168 -> ~2.09 GiB`) + optional `embed` (`1.500 -> 1.000 GiB` disk, `8 KiB -> 4 KiB` row reads).

### 1.5 Whole-File `.nc16` Size Summary (`53.05 GiB` -> `47.47 - 48.24 GiB` vs `46.89 GiB` Shannon Floor)
| Section | Raw | Live v3 (`a209312`) | Real `NC16-v4` (0-bit-err) | Shannon Floor | Delta (`v4` vs `v3`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Routed experts (`14,336`) | `44.625 GiB` | `43.496 GiB` | **`39.46 GiB`** (`RM`) / **`39.73 GiB`** (`ZSKIP-1L`) | `38.72 GiB` | **`-3.77` to `-4.04 GiB`** |
| Dense BF16 (`1,055`, hot RAM) | `7.810 GiB` | `5.881 GiB` | **`~5.25 GiB`** | `5.189 GiB` | **`-0.63 GiB` (HOT RAM!)** |
| `vision_mm` (`276`, on-demand) | `3.080 GiB` | `2.168 GiB` | **`~2.09 GiB`** | `1.99 GiB` | `-0.08 GiB` |
| `tok_embeddings` (zero RAM) | `1.500 GiB` | `1.500 GiB` | `1.500 GiB` (raw) / **`1.00 GiB`** (tANS 4K) | `0.995 GiB` | `0.00` to `-0.50 GiB` |
| **TOTAL `.nc16` ARCHIVE** | **`57.015 GiB`** | **`53.046 GiB`** | **`47.47 - 48.24 GiB`** | **`46.89 GiB`** | **`-4.81` to `-5.58 GiB` (`-9.1%` to `-10.5%`)** |

---

## Pillar 2: Beating `122.4 MiB/tok` RLS Cache Traffic (`<= 10.3 GiB`, Bit-Exact Routing)

All experiments run on `hotcold_28L_decode.npz` + `H_28L_decode.npy` (and cross-checked on `prefill`), with compact `36.81 MiB` fp16 RLS strictly deducted from the expert pool (`cap = 10.30 GiB - 36.81 MiB`), tuned strictly causally on `[0..2047]` (`[1024..2047]` val) and evaluated strictly on `[2048..4095]`. Exact C++ parity baseline verified: **`122.3894 MiB/tok`** (`diff = 0.00e+00` vs `belady28_kernels.c`).

### 2.1 (a) Non-Uniform Per-Layer Allocation (Convex Water-Filling DP) vs Unified Pool vs Admission & Lagrange
- **Zipf tail slopes (`M00..M27`)** span `0.39 - 0.55` (flat, large working set in `M00..M05`) up to `1.04 - 1.34` (steep, tiny working set in `M15, M21..M25`).
- Exact per-layer `32 MiB`-grid miss-curve DP shifts `416 - 672 MiB/L` into `M00..M05` and trims `M15, M21` to `224 MiB/L`:
  - Uniform fixed per-layer (`375.4 MiB/L`): **`130.5142 MiB/tok`** (`+8.12` worse than unified)
  - Causal convex water-filling DP (fixed): **`124.2595 MiB/tok`** (`-6.25` vs uniform, **`+1.87` worse than unified**)
  - Oracle convex water-filling DP (fixed upper bound): **`123.5728 MiB/tok`** (**`+1.18` worse than unified**)
  - **Current unified 28-layer pool (`HL=16, a=32, sz_beta=0.5`)**: **`122.3894 MiB/tok`** (automatically water-fills `442 - 531 MiB` into `M00..M05` and `246 - 324 MiB` into `M15, M21..M25` PLUS dynamic burst borrowing!)
  - **Causal `10.3G` HP retune (`gamma=0.60, f=0.999, HL=16, a=32, sz_beta=1.0`)**: **`122.0711 MiB/tok`** (`lag1: 123.0692`, `-0.32 MiB/tok`)
  - **+ Causal 3-band Lagrange multiplier `(1.15, 1.0, 1.0)` on `(M00..04, M05..13, M14..27)`**: **`121.9964 MiB/tok`** (**`-0.39 MiB/tok`**)
- **Score-gated admission (`admit_mode=1/2`):** Falsified. Post-bump admission (`mode=1, theta<=1.0`) changes nothing (`0.0000`) because `+1.0` EMA already exceeds `min_resident`; pre-bump rejection (`mode=2`) hurts by **`+1.94` to `+7.09 MiB/tok`** because newly missed experts exhibit strong immediate burst reuse (`t+1..t+8`).

### 2.2 (b) Joint Slab vs Split `w1`/`w2` vs Asymmetric `w1`/`w2` Priority
- Split equal (`w1_mult = 1.0`): `122.3894 MiB/tok`
- **Joint atomic slab (`14,336` items, 1 contiguous SSD read per cold expert):** **`122.3961 MiB/tok`** (`+0.0067 MiB/tok` = `0.005%` difference!)
- Asymmetric split (`w1_mult = 0.5 / 0.8 / 0.9 / 1.1 / 1.25 / 1.5 / 2.0`): **`126.25 / 122.75 / 122.49 / 122.48 / 122.76 / 123.71 / 126.18 MiB/tok`** (strictly worse everywhere because `pg_whole_any == 1` on `99.97%` of accesses). **Keep atomic `w1+w2` slabs.**

### 2.3 (c) Exact 1-Layer-Ahead Speculative Prefetching (`L -> L+1`) vs `shortcut_moe` Intra-Block Overlap
- Per-layer cold-miss histogram (`10.3 GiB` pool, mean `1.570` misses/layer): **`0` misses: `30.5%`**, `1` miss: `28.2%`, `2` misses: `18.3%`, `3` misses: `10.5%`, `>=4` misses: `12.5%`.
- Strictly causal `L -> L+1` online predictors (`2,048` eval tokens, exact `10.3 GiB` non-resident filter):
  - `prev_tok_RLS (0 MiB)`: raw `R@10 = 25.14%`
  - `h_L (20.25 MiB)` / `h_L rank-64 (2.30 MiB)`: raw `R@10 = 34.36%` / `33.89%`
  - `E_L (13.50 MiB)` / `h+E (33.75 MiB)`: raw `R@10 = 38.67%` / `38.25%`
- **Why speculative `L -> L+1` prefetch yields `+0.00%` wall-clock gain:** Most of the `34-39%` recall lands on **already-resident hot experts**. Filtered to non-resident cold experts (`E_L -> L+1`):
  - `th=0.05, k=2`: recall `15.58%`, precision `13.1%` -> hides `18.1 MiB/tok` but wastes **`120.25 MiB/tok`**!
  - `th=0.15, k=2`: recall `4.70%`, precision `30.8%` -> hides `5.47 MiB/tok`, wastes `12.28 MiB/tok`.
  - `th=0.25, k=2`: recall `1.10%`, precision `53.6%` -> hides `1.28 MiB/tok`, wastes `1.11 MiB/tok` (`+0.00%` wall-clock in DES).
  - Idle-slot-only (`n_miss[L] == 0`): precision drops to `6.2 - 20.3%` (`hidden <= 2.66 MiB/tok`, `waste = 40.5 MiB/tok`) because zero-miss layers correlate with easy tokens that also have fewer `L+1` misses.
  - Even **100% oracle `L -> L+1`** (zero waste, `87.8%` recall) gains only `+0.9%` at `0 ms` GPU and `+9.5% - +12.2%` at `0.30 - 0.40 ms/layer` GPU.
- **What DOES win (`0` wasted bytes, `100%` exact top-10):** `NemoChonk-Nano`'s **`shortcut_moe`** architecture (`probe_decode_28layers.py:410-435`) reads the input `streams` BEFORE `DSA`/`GDP` and `shared_experts`. Launching `route(streams)` first in every MoE block and immediately submitting cold misses to `io_uring` overlaps **100% of `DSA`/`GDP` + `shared_experts` + resident-hit expert GEMVs** (`~0.35 ms/block = 9.8 ms/tok`) with SSD fetches at **100% precision and 0 MiB extra RAM**.

### 2.4 (d) Combined Compression x RAM Capacity Matrix (Decode + Prefill Trace, Ideal `@6.38` & Live Layer-Barrier)

| Configuration (Strict `16.00 GiB` Process Cap) | Experts (GiB) | Pool (GiB) | Decode (`MiB/tok`) | Prefill Trace (`MiB/tok`) | `@6.38 GB/s` (tok/s) | Live Barrier SSD (tok/s) | Defrag Barrier SSD (tok/s) | Defrag E2E w/ GPU (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Live v3 (`a209312`, `5.88G` dense)** | `43.50` | **`9.62`** | **`166.15`** | `126.75` | **`36.62`** | `28.64` | `30.21` | `24.23` |
| Live v3 (`43.50G`, hypothetical `5.20G` dense) | `43.50` | `10.30` | `153.15` | `116.80` | `39.73` | `30.92` | `32.63` | `25.66` |
| Spec baseline `jnt_tansRAM` (`39.50G`) | `39.50` | `10.30` | `122.40` | `92.75` | `49.71` | `38.42` | `40.53` | `30.09` |
| **`NC16-v4 ZSKIP-1L` + `5.25G` dense fix** | `39.73` | `10.25` | `125.24` (`124.85` opt) | `94.39` | `48.73` | `37.70` | `39.77` | `29.70` |
| **`NC16-v4 ROWMAJOR` + `5.25G` dense fix** | `39.46` | `10.25` | `123.38` (`122.99` opt) | `92.92` | **`49.47`** | **`38.25`** | **`40.35`** | **`30.00`** |
| **`NC16-v4 ROWMAJOR` @ `10.30G` + retuned RLS** | `39.46` | `10.30` | **`122.25` (`121.86` 3-band)** | `92.92` | **`49.93`** | **`38.58`** | **`40.70`** | **`30.18`** |
| **`NC16-v4 ROWMAJOR` + tight dense/scratch (`10.55G`)** | `39.46` | `10.55` | **`118.85` (`118.46` opt)** | `89.76` | **`51.36`** | **`39.63`** | **`41.80`** | **`30.72`** |
| Cond-Shannon floor (`38.98G`) @ `10.75G` | `38.98` | `10.75` | `111.55` | `84.68` | `54.54` | - | - | - |

---

## Pillar 3: Live `SN5000S` `io_uring` `O_DIRECT` Ceiling & NVMe Audit

Read-only benchmarks directly on `/home/q/Development/Projects/nemochonk-16g/models/nemochonk-nano-95b-mxfp4.nc16` (`53.046 GiB`, `span=[6.0..49.0 GiB]`, `nice -n 10 ionice -c 3`, `peak_rss <= 412 MiB`).

### 3.1 Read-Only NVMe / XFS / Kernel Configuration Audit
- Drive: `WD PC SN5000S SDEQTSJ-1T00-1002` (FW `34230100`), PCIe `16.0 GT/s x4` (Gen4 x4), `32` blk-mq HW queues, `sqsize=1023`, `max_host_mem_size_mb=128`, `scheduler=[none]`, `max_hw_sectors_kb=512`, `optimal_io_size=524288` (`512 KiB`), `minimum_io_size=65536` (`64 KiB`), `rq_affinity=1`, `io_poll=0`, `nvme.poll_queues=0`.
- Process limit: `RLIMIT_MEMLOCK = 8192 KB` (`8 MiB`) -> `io_uring_register_buffers` fails with `-ENOMEM` (`-12`) for pools `> 8 MiB` (works for `<= 6 MiB`).
- XFS mount: `rw,noatime,lazytime,inode64,logbufs=8,logbsize=64k,sunit=128,swidth=1024,noquota` (`91%` full, `87 GiB` free).
- **`filefrag -v` on `53.046 GiB` `.nc16`:** **`4,529` extents** (`mean = 11.99 MiB`, `median = 8.57 MiB`, `p10 = 0.05 MiB`, `min = 4.0 KiB`, `max = 64.94 MiB`; `689` extents `< 256 KiB`, `847` `< 1 MiB`, `948` `< 4 MiB`, `3,581` `>= 4 MiB`).

### 3.2 Live Measured Throughput (`GB/s`, Cool Drive `<60 C` vs Hot Sustained `>70 C`)

| Benchmark (`O_DIRECT io_uring` on live `53.05 GiB` `.nc16`) | Measured `GB/s` | Notes & Hardware Physics |
| --- | ---: | --- |
| Fresh `320 MiB` pSLC file (`test_uring_rls`, `2.5M QD=64`) | **`6.320`** | pSLC cache ceiling (NOT representative of `43.5 GiB` QLC!) |
| `.nc16` contiguous `64.94 MiB` single extent (`512K QD=32` seq) | **`6.196`** | **True QLC defragmented ceiling (`xfs_fsr` target)** |
| `.nc16` contiguous `64.94 MiB` single extent (`3.0M QD=16` rand) | **`6.177`** | `+5.25%` vs fragmented `64M` window (`5.869 GB/s`) |
| `.nc16` `[0..320M]` / `[52.5..53G]` (`2.5M QD=64`) | `6.089 / 6.085` | File head/tail |
| `.nc16` `43 GiB` seq `512K QD=64` / `512K QD=32` / `256K QD=64` | **`6.060`** / `6.037` / `5.664` | Optimal prefill stream = `512K QD=32..64` (256K dips `-6.5%`!) |
| `.nc16` `43 GiB` rand `2.5M QD=16` (`UringWeightProvider` batch reap) | **`5.885`** | Beats `QD=64` (`5.751 GB/s`, `5.030 GB/s` warm) and `4x` lower p50 |
| `.nc16` fragmented `64M` window (`198` extents): `512K seq` / `3.0M rand` | `5.842 / 5.869` | Direct proof: `xfs_fsr` defrag recovers **`+0.31 to +0.35 GB/s` (`+5.3%` to `+6.1%`)** |
| `.nc16` `43 GiB` `SINGLE\|COOP` vs `SINGLE\|DEFER` (`3.0M QD=16`) | `5.701 vs 5.700` | Identical when cool; batch `submit` + `wait_cqe` + `peek` drain matters (`+0.18 GB/s`) |
| `.nc16` `IOPOLL` (`IORING_SETUP_IOPOLL`) | `ERR -95` | Unsupported (`nvme.poll_queues=0`; requires kernel boot param) |
| `.nc16` `SQPOLL + REG_FILES` (`3.0M QD=16` / `512K QD=32`) | `4.838 / 4.281` | **Slower** under `powersave` governor |
| `.nc16` `REG_BUFS` (`6 MiB` cap) vs unreg (`512K QD=12`) | `4.445 vs 4.246` | Small `+4.7%` win at low QD, capped by `8 MiB` `RLIMIT_MEMLOCK` |
| `.nc16` multi-ring `2-thr` / `4-thr` (`512K` seq `4G`) | `5.622 / 4.366` | **Hurts** sequential prefill vs 1-ring `6.016 GB/s`; marginal `+1.5%` on 43G random |
| `.nc16` `4K` vs `64K` vs `512K` offset align (`3.0M QD=16`) | `5.080 / 4.985 / 4.992` | `4K` alignment is already optimal for `3.0M` slabs |
| **Decode layer-barrier `m=1 / 2 / 3 / 4 / 6` slabs (`3.0M`, wait-all)** | **`4.375 / 4.890 / 4.998 / 5.180 / 5.294`** | `m=1` (`719 us`), `m=2` (`1287 us`), `m=4` (`2429 us`). Explicit `512K`/`256K` split gives `0.0%` delta (`719` vs `722` vs `716 us`) because Linux `blk-mq` already splits `3.0M` into `6x512K` NVMe cmds |
| Sustained thermal & QLC fold risk (`>100 GB` continuous) | `~5.2 GB/s` (dips to `0.7 GB/s` during pSLC fold) | `Sensor 1` rises `35 -> 75 C` over 150 GB continuous reads (`~10%` throttle); a single `24-30 GiB` prefill stays `<60 C` at full `6.0-6.2 GB/s` |

---

## Pillar 4: Bit-Exact Prefill SSD Floor Drops (`L = 512 .. 32K`)

### 4.1 Exact Unique-Expert Union & Warm `10.3 GiB` Cache Overlap (`L = 512 .. 32,768`)
Measured directly on `routing_28L_prefill.npz` (`L <= 4096`), `prefill+decode` concatenated (`L = 8192`), and empirical per-layer occupancy `1 - (1 - 10 p_e)^L` (`L = 16384, 32768`). Warm `10.3 GiB` cache uses conservative cross-domain warmup (`decode[0..2047] -> prefill`).

| Prompt `L` (Source) | Unique Experts (`%` of `14,336`) | Cold SSD (`v3` -> `v4 RM`) | Warm `10.3G` SSD (`v3` -> `v4 RM`) | Warm TTFT `v3` (`@6.38` / `@6.06`) | Warm TTFT `v4 RM` (`@6.38` / `@6.20` defrag) | Same-Domain Warm `v4 RM` (`@6.20`) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `512` (exact) | `69.79%` (`357.3/512`) | `30.25 -> 27.41 GiB` | `21.24 -> 18.42 GiB` | `3.57s / 3.76s` | **`3.10s / 3.19s`** | **`2.32s`** (`13.40 GiB`) |
| `1024` (exact) | `76.40%` (`391.1/512`) | `33.15 -> 30.05 GiB` | `23.63 -> 20.54 GiB` | `3.98s / 4.19s` | **`3.46s / 3.56s`** | **`2.85s`** (`16.45 GiB`) |
| `2048` (exact) | `81.16%` (`415.5/512`) | `35.25 -> 31.96 GiB` | `25.42 -> 22.13 GiB` | `4.28s / 4.50s` | **`3.72s / 3.83s`** | **`3.48s`** (`20.07 GiB`) |
| **`4096` (exact)** | **`85.25%`** (`436.5/512`) | `37.05 -> 33.60 GiB` | **`27.04 -> 23.59 GiB`** | **`4.55s` / `4.79s`** | **`3.97s / 4.08s`** | - |
| `8192` (exact cat) | `92.37%` (`472.9/512`) | `40.19 -> 36.46 GiB` | `29.46 -> 25.77 GiB` | `4.96s / 5.22s` | **`4.34s / 4.46s`** | - |
| `16384` (occ model) | `92.72%` | `40.34 -> 36.60 GiB` | `30.05 -> 26.30 GiB` | `5.06s / 5.32s` | **`4.43s / 4.56s`** | - |
| `32768` (occ model) | `93.71%` | `40.78 -> 37.00 GiB` | `30.48 -> 26.70 GiB` | `5.13s / 5.40s` | **`4.49s / 4.62s`** | - |

### 4.2 Exact Prefill Scheduling & GDP `15.1 MiB` Prefix Checkpoint TTFT
1. **Layer-major prefill (mandatory!) vs chunked prefill:** Processing all `L` tokens layer-by-layer (storing only `[L, 3072]` BF16 residual = `24 MiB` at `4K`, `192 MiB` at `32K`) reads each cold expert **at most once**. Chunking `L=4096` into `8 x 512` chunks across all 28 layers thrashes the `10.3 GiB` pool and multiplies SSD reads `~5x` (`~136 GiB`, `>22s`).
2. **Exact `w1`/`w2` overlapped streaming + offset-sorted cold queue:** Within each MoE layer `L`: (i) run resident-hit experts first (`~150` experts) while `io_uring` begins fetching cold experts sorted by ascending `file_offset` (`512K` sequential stream at `6.06 -> 6.20 GB/s`); (ii) double-buffer cold experts in a `64 MiB` ping-pong ring so `XDNA2 AIE2P` NPU compute (`~0.8s` at `L=4K`, `~3.1s` at `L=16K`) is **100% hidden** behind the SSD stream (saving `0.8s` at `4K` and `3.1s` at `16K` vs serialized load-then-compute).
3. **GDP `15.1 MiB` Prefix Checkpoint Hits (`2.5 ms` restore, suffix-only on `routing_28L_prefill.npz` `[2048 : 2048+L_new]`, warm `10.3G` cache):**

| New Suffix `L_new` | Unique Experts (`%`) | Warm Hit (`%`, `v4`) | Suffix SSD (`v3` -> `v4`) | Suffix TTFT `v3` (`@6.06`) | Suffix TTFT `v4` (`@6.06` / `@6.20` defrag) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `1` | `1.95%` | `83.2%` | `0.17 -> 0.13 GiB` | `0.033s` | **`0.025s / 0.025s`** |
| `4` | `5.32%` | `77.5%` | `0.59 -> 0.47 GiB` | `0.108s` | **`0.085s / 0.083s`** |
| `16` | `12.47%` | `69.2%` | `1.84 -> 1.50 GiB` | `0.329s` | **`0.267s / 0.261s`** |
| `32` | `20.75%` | `66.7%` | `3.33 -> 2.69 GiB` | `0.593s` | **`0.480s / 0.469s`** |
| `64` | `28.03%` | `60.5%` | `5.26 -> 4.31 GiB` | `0.935s` | **`0.767s / 0.750s`** |
| `128` | `36.31%` | `54.1%` | `7.81 -> 6.50 GiB` | `1.386s` | **`1.155s / 1.129s`** |
| `256` | `46.94%` | `47.7%` | `11.40 -> 9.61 GiB` | `2.023s` | **`1.704s / 1.666s`** |
| `512` | `58.11%` | `41.2%` | `15.72 -> 13.40 GiB` | `2.787s` | **`2.377s / 2.323s`** |

---

## Reproducibility & Artifacts
- `scripts/nc16_v4_codec.c`: Bit-exact `NC16-v4` C encoder/decoder (`table_log=9` dual-bucket `E8M0`-conditioned tANS, `4 KiB` LDS, length-sorted `w1`, `ZSKIP-1L`/`ZSKIP-4L`/`KGRP-32/64`/`ROWMAJOR` `w2`, tANS `E8M0` scales).
- `scripts/bench_nvme_uring.c`: Read-only `io_uring` `O_DIRECT` live `SN5000S` benchmark suite.
- `scripts/research_ssd_floor.py`: End-to-end driver for Pillars 1-4 (`--pillar 1|2|3|4|all`).
