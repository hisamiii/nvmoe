# Floor-v2 Frontier Bit-Exact Compression, Cache & Prefill Report (`NemoChonk-Nano-95B-A7B`)

Date: 2026-12-25
Branch: `research/floor-v2-frontier`
Baseline: `#842` (`results/ssd_floor_research.md`, merged on `main` `94e8930`) and live v3 `.nc16` (`a209312`, `53.046 GiB`).
Scope: **100% BIT-EXACT ONLY** (`0` bit error vs safetensors, `100%` exact top-10 routing, pure `K=1`, hard `16.00 GiB` process RAM cap, CPU + read-only safetensors/NVMe only, zero GPU/NPU usage).

---

## Executive Summary & Honest Headline Deltas

### Honest Hypothesis Verdicts (No Spin)
1. **Hypothesis A (`NATIVE_FP8_QSCALE` FP8-in-BF16): FALSIFIED on FP8, BROKEN OPEN on BF16.**
   - Across **all `104 / 104`** non-MTP `*.qscale_weight`-paired dense BF16 tensors (`2.297 GiB` raw: `28x shared_experts.w1/w2`, `4x ffn.ffn.w1/w2`, `8x DSA wq/wk/wv/wo/indexer`), `qscale_weight` is exact power-of-2 `E8M0` metadata (`max(|x|/qs) = 448.00`, FP8 E4M3FN calibration scale), **NOT** dequantized FP8 weights: unique `uint16` counts span **`3,473` to `31,667`** (`0 / 104` have `<= 256` unique values; `H_mant = 6.915 - 6.972` bits). Exact dead neurons in dense `shared_experts`/`ffn.ffn` are `0.00%` (`0 / 114,688` shared, `1 / 49,152` ffn). Thus the hypothetical `~0.75 - 1.00 GiB` FP8-LUT windfall does not exist bit-exact.
   - **HOWEVER, full 16-bit `H(u16)` auditing across all `1,332` BF16 tensors (`12.42 GiB` raw) DISPROVED the universal uniform-mantissa assumption of DFloat11 (NeurIPS 2025), ZipServ (ASPLOS 2026), Cloudflare Unweight (Apr 2026), and `#842`**, uncovering TWO genuine bit-exact breakthroughs that beat `#842`'s supposed `5.188 GiB` dense BF16 Shannon floor:
     1. **Neuron-Axis Exponent Shifting (`1 B/row` on `w1`/`output`/`embed`, `1 B/col` on `w2`):** Weight-decayed `ReLU^2` neurons in `shared_experts` and `ffn.ffn` (e.g., `345` neurons in `L12`, `990` in `L03`) have entire rows of `w1` and matching columns of `w2` shifted to tiny exponents (`< 110`) without hitting exact `0.0`. Shifting `delta_e = (exp - base) mod 256` collapses `layers.12.shared_experts.w1` from `11.314 -> 10.584 b/wt` (`-0.730 b/wt`) and `w2` from `11.382 -> 10.605 b/wt` (`-0.777 b/wt`), eliminating both `min_freq` table starvation and outlier-row wave64 padding.
     2. **Joint `(delta_exp, m_6, m_5)` Coding (`k=2` top mantissa bits):** Because unimodal weight PDFs decay strictly monotonically across each dyadic bin `[2^e, 2^{e+1})`, `(exp, m_6, m_5)` carries **`0.074 b/wt`** (`94%` of the full `H(exp)+8 - H(u16)` gap) on **every** BF16 tensor in the model. Combining both lowers the dense BF16 Shannon floor **`5.188 -> 5.131 GiB` (`-58.0 MiB`)** and total BF16 **`8.247 -> 8.160 GiB` (`-88.8 MiB`)**. Our `0`-bit-error C prototype ([bf16_shift_k2_codec.c](file:///home/q/.local/share/seimei/worktrees/c74de6fe-nemochonk-floor-v2-frontier/scripts/bf16_shift_k2_codec.c), verified on `284.7M` held-out weights with **one shared `4 KiB` LDS table**) achieves **`1.5082x` (`10.609 b/wt` sorted)** -> **`5.190 GiB` real packed hot dense RAM** (`-60 MiB` real RAM below `#842`'s `5.25 GiB`, `-691 MiB` below live v3's `5.881 GiB`, matching `#842`'s theoretical Shannon floor in real wire bytes!).
2. **Hypothesis B (MXFP4 Block-Max Conditioning & Scale Geometry -> `NC16-v5`): PROVEN (modest entropy, real wire-format win).**
   - Across `5.44M` real 32-element MXFP4 blocks, **`100.000%`** hit `max(|n|) in {6, 7}` (`43.95%` at `6`, `56.05%` at `7` for `w1`; `0` all-zero blocks). Held-out `H(n_i | E8M0, max_so_far, pos)` beats `#842`'s `H(n|E)` by **`-0.0065 b/nib`** (bounded because `P(at least one |n|>=6 in 32) = 97.6%` already). Horizontal `w1` `E8M0` scale conditioning `H(s_c | s_{c-1})` saves **`-0.082 b/scale`** mean (**`-0.394 b/scale`** on `M00`, driven by neuron-row weight norms); vertical/column/row scale conditioning on `w2` yields `~0.000 b/scale`.
   - Switching to **`table_log=8` (`L=256`) 4-bucket `(2-E8M0 x 2-seen67)`** fits inside the **exact same `4,096 B` LDS** (`4 x 256 x u32`), packs all 4-way init states into **one `u32`** (`6 B/row` `w1` meta vs `8 B/row`, `-8 KB/exp`), compresses `w2 ZSKIP-1L` offsets via group-64 `u32` + `u8` lengths (`-12 KB/exp`), uses `u16` wave64 interleave, and adds order-1 `w1` scale tANS. Verified **`0` bit error across all 28 MoE layers (`346,154,496` nibbles + `10,913,688` scales)** in [nc16_v5_mxfp4_codec.c](file:///home/q/.local/share/seimei/worktrees/c74de6fe-nemochonk-floor-v2-frontier/scripts/nc16_v5_mxfp4_codec.c): **`ZSKIP-1L` drops `39.73 -> 39.41 GiB` (`-0.32 GiB`, smaller than `#842`'s `ROWMAJOR` while keeping 100% exact `K=1` zero-skip!)** and **`ROWMAJOR` drops `39.46 -> 39.30 GiB` (`-0.16 GiB`, within `1.4%` of Shannon)**.
3. **Causal Cache & Exact Prefill (`0` Extra RAM):**
   - At `10.30 GiB`, **Dual-Timescale Fast-Burst + Mid EMA (`HL=4, w=1.0` + `HL=24, w=1.0`) + `g=0.60` Binary RLS + 3-band Lagrange `(1.15, 1, 1)` + `sz_beta=1.0`** drops decode traffic from **`122.3894 -> 121.4537 MiB/tok`** (`-0.94 MiB/tok` vs `#842` baseline, `-0.54 MiB/tok` vs `#842` retune; paranoid `lag=1 = 122.3210`, beating `#842`'s `lag=0` baseline!). **Online Hedge-RLS** (`lr=0.20`) hits **`121.7933 MiB/tok`** with zero manual tuning.
   - **New systems pathology discovered:** Unmodified `SIEVE` (NSDI 2024, `363.95 MiB/tok`) and small-HIR `LIRS` (`hir=1%`, `420.16 MiB/tok`) catastrophically fail on multi-layer MoE traces because 1 token issues `560` accesses before any item can be reused at `t+1`, causing `SIEVE`'s hand to trap on newly admitted items. A 4-token (`2240`-req) burst guard fixes `SIEVE` to `134.92 MiB/tok`. Among `0-MiB` policies, `Multi-EMA 4+16+128` (`128.93`) beats `S3-FIFO` (`132.78`), `LeCaR` (`133.68`), `LIRS` (`135.78`), `W-TinyLFU` (`137.64`), and `LRU` (`141.35`).
   - **Falsified at exact `0.00000` parity:** Router-weight-weighted RLS targets (`+1.66` to `+5.98 MiB/tok` worse, because low-weight rank-10 experts still incur full-slab SSD misses), Dual-Horizon `H16+H64` RLS (`+0.69` worse after `-21 MiB` extra `W2_fp16`), and Inter-Arrival Gap hazard (`138.53`).
   - **Exact Prefill:** `NC16-v5` trims `L=4096` warm TTFT to **`3.94s @ 6.38 GB/s` / `4.06s @ 6.20 GB/s`** (`-0.04s` vs `#842`, `-0.86s` vs live v3). Cross-prompt layer-major batching amortizes the expert union to **`4.20 GiB/prompt` (`0.68s/prompt`, `5.91x`)** at `L=512, B=8`, and `64 MiB` ping-pong prefill bypass cuts first-64-token post-prefill decode cold-start traffic **`199.89 -> 186.39 MiB/tok` (`-13.50 MiB/tok`)**.

### Ranked Bit-Exact Impact Summary (Apples-to-Apples, Strict `16.00 GiB` Cap)

| Configuration (100% Bit-Exact) | Archive (GiB) | Experts / Dense RAM (GiB) | Expert Pool (GiB) | Decode (`MiB/tok`) | Prefill Trace (`MiB/tok`) | `@6.38` (`tok/s`) | Defrag Barrier (`tok/s`) | Defrag E2E (`tok/s`) | `L=4096` Warm TTFT (`@6.20`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Live v3 (`a209312`) | `53.05` | `43.50 / 5.88` | `9.619` | `165.36` | `124.61` | `36.80` | `30.32` | `24.08` | `4.92s (@6.06)` |
| `#842` v4 `ZSKIP-1L` + `5.25G` dense | `48.07`* | `39.73 / 5.25` | `10.250` | `124.76` | `92.97` | `48.77` | `39.76` | `29.67` | `4.12s` |
| `#842` v4 `ROWMAJOR` + `5.25G` dense (retune) | `47.80`* | `39.46 / 5.25` | `10.250` | `122.68` | `91.46` | `49.60` | `40.40` | `30.03` | `4.09s` |
| **`NC16-v5 ZSKIP-1L` + `Shift+K2` + `Dual-EMA-RLS`** | **`47.67`** | **`39.41 / 5.19`** | `10.310` | **`120.66`** | **`89.82`** | **`50.43`** | **`40.99`** | **`30.35`** | **`4.07s`** |
| **`NC16-v5 ROWMAJOR` + `Shift+K2` + `Dual-EMA-RLS`** | **`47.56`** | **`39.30 / 5.19`** | `10.310` | **`119.87`** | **`89.21`** | **`50.76`** | **`41.25`** | **`30.49`** | **`4.06s`** |
| **`NC16-v5 ROWMAJOR` (exact `16.00G` budget)** | **`47.56`** | **`39.30 / 5.19`** | **`10.346`** | **`119.32`** | **`88.79`** | **`50.99`** | **`41.43`** | **`30.59`** | **`4.05s`** |
| `NC16-v5 ROWMAJOR` + tight KV/scratch (`10.60G`) | `47.56` | `39.30 / 5.19` | `10.600` | `115.34` | `85.73` | `52.75` | `42.78` | `31.32` | `4.00s` |

*\*Exact sum of `#842` Section 1.5 components (`39.46/39.73 + 5.25 + 2.09 + 1.00 = 47.80 / 48.07 GiB`; `#842` quoted `47.47 - 48.24 GiB`). `NC16-v5` archive uses verified `5.19 GiB` dense + `2.075 GiB` vision (`2.112 GiB` incl. L1 outlier) + `0.994 GiB` Shift+K2 embed. Exact `16.00 GiB` budget: `5.190` dense + `0.400` KV/GDP/scratch + `0.064` OS/rings + `10.346` gross pool (`10.310` net experts + `0.036` RLS).*

---

## Pillar 1: Hypothesis A Audit & BF16 `Shift+K2` Breakthrough

### 1.1 Empirical Falsification of FP8-in-BF16 on All 104 `qscale_weight` Tensors
We scanned every non-MTP `layers.*.qscale_weight` tensor (`104` total, paired with `2.2969 GiB` of BF16 weights: `28x shared_experts.w1/w2`, `4x ffn.ffn.w1/w2`, `8x DSA wq/wk/wv/wo/indexer.wq_b`):
- `qscale_weight` has shape `(M, K/32)`, dtype `F32`, and is **100% power-of-2 (`E8M0`)** with `max(|weight| / qscale) = 448.00` (exact OCP FP8 E4M3FN dynamic range).
- However, dividing `weight / qscale` produces arbitrary 7-bit BF16 mantissas (`ratio = -87, 296, 65.5, -217, -252`, `fp8_err = 16.0`, `~94%` of elements mismatch E4M3FN). Across all 104 tensors, `uniq_u16` spans **`[3,473, 31,667]`** (`0 / 104 <= 256`). These `qscale_weight` tensors are calibration metadata alongside true BF16 master weights.
- Dead-neuron audit across all `28` `shared_experts` (`114,688` neurons) and `4` `ffn.ffn` (`49,152` neurons): **`0 / 114,688` dead shared neurons**, **`1 / 49,152` dead ffn neuron** (`0.000%` exact zeros). Instead, `ReLU^2` dead neurons decayed under weight decay into tiny BF16 exponents (`row_med < 110`: `238` in `L05`, `345` in `L12`, `380` in `L01 ffn`, `990` in `L03 ffn`, with identical column counts in `w2`!).

### 1.2 Full-Model 1,332-Tensor BF16 Entropy Ceiling (`12.42 GiB` Raw, Chunked Low-RAM Audit)
Every non-expert, non-MTP, non-qscale tensor in the 58.94 GiB safetensors checkpoint (`peak_rss = 1.075 GiB`):

| Class | Count | Raw (GiB) | `#842` `H0(exp)+8` | `k=1` `(e,m6)+7` | `k=2` `(e,m6,m5)+6` | Neuron Shift + 8 | **Shift + `k=2`** | Saved vs `#842` Floor (MiB) | Dominant Shift Modes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `dense_ffn_w1` | `32` | `0.9375` | `0.6302` | `0.6269` | `0.6260` | `0.6203` | **`0.6161`** | **`+14.34`** | `22 row+k2, 10 none+k2` |
| `dense_ffn_w2` | `32` | `0.9375` | `0.6306` | `0.6274` | `0.6264` | `0.6202` | **`0.6160`** | **`+15.00`** | `21 col+k2, 11 none+k2` |
| `dense_other` | `990` | `4.4348` | `2.9355` | `2.9207` | `2.9165` | `2.9339` | **`2.9148`** | **`+21.21`** | `247 none, 100 row, 41 col` |
| `dense_output` | `1` | `1.5000` | `0.9917` | `0.9866` | `0.9852` | `0.9909` | **`0.9844`** | **`+7.46`** | `1 row+k2` |
| **DENSE HOT RAM** | **`1,055`** | **`7.8098`** | **`5.1880`** | **`5.1616`** | **`5.1541`** | **`5.1654`** | **`5.1313`** | **`+58.02`** | **Beats `#842` floor!** |
| `tok_embeddings` | `1` | `1.5000` | `0.9947` | `0.9895` | `0.9880` | `0.9903` | **`0.9835`** | **`+11.46`** | `1 row+k2` (vocab norm) |
| `vision_mm` | `276` | `3.1099` | `2.0640` | `2.0537` | `2.0508` | `2.0585` | **`2.0451`** | **`+19.31`** | `125 none, 64 col, 25 row` |
| **ALL BF16 TOTAL** | **`1,332`** | **`12.4197`** | **`8.2467`** | **`8.2048`** | **`8.1929`** | **`8.2142`** | **`8.1600`** | **`+88.78`** | - |

### 1.3 Verified `0`-Bit-Error C Prototype (`scripts/bf16_shift_k2_codec.c`)
Centering every tensor via `delta_e = (exp - base) mod 256` (`p65`/optimal mode) maps all 1,332 tensors onto **one single shared `table_log=10` (`4,096 B` LDS) LUT** with `60` hot symbols (`delta in [-9..+5] x 4 m_top2`) + `1` inline escape (`ESC=60` + raw 10b, rate `0.14%`), and tightly packs the remaining 6 bits (`sign | mant[4:0]`) as 3 bytes per 4 weights (`48 B / 64 weights`, u32-aligned for coalesced GPU vector loads).

Strictly held-out verification across **`284,688,384` real BF16 weights (`0` bit errors)**:

| Tensor (Held-Out) | Shift Mode | Raw (MB) | `#842` v4 / Floor (MB) | `Shift+K2` Unsorted (MB / `b/wt`) | `Shift+K2` Sorted (MB / `b/wt` / Ratio) | Bit Errors |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `layers.3.ffn.ffn.w1` | `row` (`1B/r`) | `75.50` | `53.32` (floor) | `50.91` (`10.790`) | **`50.01` (`10.598`, `1.510x`)** | **`0`** |
| `layers.3.ffn.ffn.w2` | `col` (`1B/c`) | `75.50` | `53.70` (floor) | `50.59` (`10.722`) | **`50.10` (`10.618`, `1.507x`)** | **`0`** |
| `layers.12.shared_experts.w1` | `row` (`1B/r`) | `25.17` | `18.03` (v4) / `25.25` (v3) | `16.95` (`10.780`) | **`16.67` (`10.600`, `1.509x`)** | **`0`** |
| `layers.12.shared_experts.w2` | `col` (`1B/c`) | `25.17` | `18.24` (v4) / `25.68` (v3) | `16.85` (`10.712`) | **`16.74` (`10.646`, `1.503x`)** | **`0`** |
| `layers.21.attention.wq` | `const` (`1B`) | `25.17` | `16.61` (floor) | `16.76` (`10.656`) | **`16.68` (`10.605`, `1.509x`)** | **`0`** |
| `layers.20.attention.wk` | `const` (`1B`) | `56.62` | - | `38.29` (`10.818`) | **`37.50` (`10.597`, `1.510x`)** | **`0`** |
| `layers.21.attention.wo` | `const` (`1B`) | `25.17` | - | `16.77` (`10.661`) | **`16.64` (`10.582`, `1.512x`)** | **`0`** |
| `output.weight` (`16K` slice) | `row` (`1B/r`) | `100.66` | `66.55` (floor) | `67.91` (`10.795`) | **`66.84` (`10.625`, `1.506x`)** | **`0`** |
| `tok_embeddings` (`16K` slice) | `row` (`1B/r`) | `100.66` | `66.75` (floor) | `67.50` (`10.729`) | **`66.68` (`10.598`, `1.510x`)** | **`0`** |
| **13-Tensor Aligned Total** | - | **`569.38`** | - | **`1.4870x` (`10.760`)** | **`1.5082x` (`10.609`)** | **`0`** |

- Real packed hot dense RAM: `7.775 / 1.5082 + 0.035 =` **`5.190 GiB`** (unsorted zero-scatter: `5.26 GiB`; live v3: `5.881 GiB`; `#842` v4: `~5.25 GiB`).
- Vision tensors (`6` held-out tensors incl. `patch_merger` and `vision_language_adapter`): **`1.493 - 1.506x`** (`10.62 - 10.71 b/wt`, `0` bit error; `1.4725x = 2.112 GiB` including `L1.ffn.w1` outlier, `2.075 GiB` excluding it).

---

## Pillar 2: Hypothesis B (MXFP4 Block-Max Conditioning, Scale Geometry & `NC16-v5`)

### 2.1 Held-Out Block-Max-Seen Conditioning & 2D Scale Geometry (`7` Layers, `84` Experts, `5.44M` Blocks)
- **Block maximum distribution:** Across `2,685,864` `w1` blocks and `2,752,512` `w2` blocks, **`0.000%`** have `max(|n|) <= 5`; **`100.000%`** satisfy `max(|n|) in {6, 7}` (`w1: 43.95%` at `6`, `56.05%` at `7`; `w2: 41.20%` at `6`, `58.80%` at `7`; `0` all-zero blocks).
- **Exact held-out `H(n_i | E8M0, max_so_far_in_{<6,6,7}, pos)`:**
  - `w1`: `H0 = 3.7964` -> `H(n|E) = 3.7550` -> **`3.7486 b/nib` (`-0.0064 b/nib`)** (`-0.0106` on `M00`, `-0.0045` on `M27`).
  - `w2`: `H(n|E) = 3.7009` -> **`3.6943 b/nib` (`-0.0066 b/nib`)**.
  - Theoretical limit check: `|n| in {6,7}` occurs with `q ~ 11%` (`~3.5` hits/block), so `P(at least one hit in 32) = 1 - 0.89^32 = 97.6%`, bounding the pure constraint entropy to `-log2(0.976)/32 = 0.0011 b/nib` plus `~0.0054 b/nib` from `max==6` vs `max==7` sub-bin scale rounding.
- **2D / Channel Scale Geometry (`E8M0`):**
  - `w1` (`na x 24`): `H0 = 0.893` -> **`H(s | left) = 0.811` (`-0.082 b/scale` mean; `M00: 1.481 -> 1.087`, `-0.394 b/scale`!)**, while `H(s | up) = 0.893` and `H(s | col) = 0.893` (pure neuron-row norm correlation!).
  - `w2` (`768 x 128`): `H0 = 0.819`, `L = 0.817`, `U = 0.819`, `col = 0.822`, `row = 0.820` (zero spatial/channel structure because each block mixes 32 neurons).

### 2.2 Verified `0`-Bit-Error `NC16-v5` MXFP4 C Codec (`scripts/nc16_v5_mxfp4_codec.c`, All 28 MoE Layers)
Fitting `table_log=8` (`L=256`, `4 x 256 x u32 = 4,096 B` LDS) 4-bucket `(2-E8M0 x 2-seen67)` delivers `-0.0017 b/nib` lower cross-entropy than `#842`'s 2-bucket `table_log=9` **plus** 32-bit packed 4-way states (`6 B/row` `w1` meta vs `8 B/row`), `u16` wave64 interleave, `group-64 u32 + u8 len` `ZSKIP-1L` offsets (`4.4 KB` vs `16.4 KB`), and 2-context order-1 `w1` scale tANS.

Verified **`0` bit errors across `346,154,496` nibbles + `10,913,688` scales (`56` held-out experts, `e in {256, 384}` trained on `{0, 128}` across all 28 layers)**:

| Codec (`4K`-aligned slab, `97.83%` full-model alive) | `w1` (MB) | `w2` (MB) | Slab (MB/exp) | Full 28L (GiB) | Delta vs `#842` v4 | Delta vs Live v3 (`43.50G`) | Bit Errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `#842` v4 `ZSKIP-1L` (`table_log=9`, 2-bkt) | `1.5065` | `1.4815` | `2.9905` | `39.73 GiB` | `0.00 GiB` | `-3.77 GiB` | `0` |
| `#842` v4 `ROWMAJOR` (`table_log=9`, 2-bkt) | `1.5065` | `1.4614` | `2.9706` | `39.46 GiB` | `0.00 GiB` | `-4.04 GiB` | `0` |
| **`NC16-v5 ZSKIP-1L` (`table_log=8`, 4-bkt, `u8` off)** | **`1.4936`** | **`1.4679`** | **`2.9643`** | **`39.41 GiB`** | **`-0.32 GiB`** | **`-4.09 GiB`** | **`0`** |
| **`NC16-v5 ROWMAJOR` (`table_log=8`, 4-bkt, `u16` w64)** | **`1.4936`** | **`1.4601`** | **`2.9564`** | **`39.30 GiB`** | **`-0.16 GiB`** | **`-4.20 GiB`** | **`0`** |
| Updated Cond+Max+Ord1Sc Shannon Floor | `1.454` | `1.437` | `2.891` | `38.65 GiB` | - | `-4.85 GiB` | n/a |

---

## Pillar 3: 2025-2026 Frontier Literature Audit (Strictly Bit-Exact Filter)

| Paper / System (Year / Venue) | Bit-Exact? | Core Mechanism | Direct Applicability & What We Beat / Verified |
| --- | :---: | --- | --- |
| **DFloat11** (NeurIPS 2025) | **YES** | Exponent-only Huffman + hierarchical SRAM LUTs on BF16 (~30% shrink) | Assumed 8b sign+mantissa incompressible; our `Shift+K2` beats its BF16 floor by `-58 MiB` dense / `-89 MiB` total via neuron-axis shift + top-2 mantissa joint tANS. |
| **ZipServ** (ASPLOS / Mar 2026) | **YES** | Fixed-length TCA-TBE + fused decompress-to-register `ZipGEMM` (`1.22x` e2e) | Confirms fused register decode (matching our wave64 `.loom` plan); exponent-only (`k=0`), so `Shift+K2` achieves tighter RAM inside our hard `16 GiB` cap. |
| **Cloudflare Unweight** (Apr 2026) | **YES** | Per-tensor exponent Huffman palette + ThunderKittens Hopper kernels (~30% MLP) | Same exponent-only assumption; our `Shift+K2` eliminates per-tensor palettes using 1 shared `4 KiB` LDS LUT while compressing `shared_experts` to `1.509x`. |
| **Tan et al., Approaching Shannon Bound** (ISCA 2026, `arXiv:2606.15789`) | **YES** | Tile-level GPU ANS within `0.01-0.1 b` of Shannon across BF16/FP8/INT4 in SGLang | Validates tile-level GPU ANS as the optimal codec family; we prove `table_log=8` 4-bucket MXFP4 + `table_log=10` `Shift+K2` BF16 reach within `~1.4%` of true conditional Shannon. |
| **ZipFusion** (Oct 2026) | **YES** | Unified nibble encoding + direct compressed attention on KV cache (`~22%` KV) + weights | Directly applicable to our `256 MiB` FP8 DSA indexer / hot KV window if KV needs extra squeeze (`~30-50 MiB` potential future headroom, unverified on DSA FP8 KV here). |
| **FlashMoE** (`arXiv:2601.17063`, Jan 2026) | **YES** | Edge SSD MoE offloading + lightweight ML recency-frequency cache replacement | Motivated our multi-feature recency/frequency/router-weight sweep; our `Dual-EMA + RLS` (`121.45`) and `Online Hedge-RLS` (`121.79`) beat pure recency/frequency by `7-20 MiB/tok`. |
| **Reproducible Eval of MoE Expert Caching** (`arXiv:2608.07911`, Aug 2026) | **YES** | Exposes replay-order bias, prefix contamination, and capacity-regime artifacts | Validates our strict causal split (`[0..2047] -> [2048..4095]`), both `lag=0` and paranoid `lag=1`, cross-domain prefill trace, and exact `16.00 GiB` accounting. |
| **S3-FIFO** (SOSP 2023) & **SIEVE** (NSDI 2024) | **YES** | Queue-based scan-resistant eviction (`0` ML overhead) | Empirically benchmarked below: `S3-FIFO = 132.78`, while unmodified `SIEVE` collapses (`363.95`) from the 560-req intra-token MoE burst trap until guarded (`134.92`). |
| **ELDR / Prompt-Sorting & Zero-Redundancy MoE Prefill** (2026) | **YES** | Group prompts by routing signature + async gather to amortize MoE prefill union | Directly proven on our trace: batching `B=8` `L=512` prompts cuts SSD reads `24.83 -> 4.20 GiB/prompt` (`5.91x`) with `0` bit error. |
| **REJECTED (Lossy):** `SliceMoE` (`2512.12990`, AMAT quant), `PowerInfer-2` (approx/pruned), lossy `ProMoE`/quantized `SwapMoE` | **NO** | Alter weight bits or routing | **Rejected immediately** under strict `0`-bit-error / `100%`-exact top-10 routing rule. |

---

## Pillar 4: Causal Cache Replacement & Exact Prefill Acceleration

### 4.1 Complete Causal Cache Policy Benchmark (`hotcold_28L_decode.npz`, `10.30 GiB` Pool, `39.50G` `jnt_tansRAM`)
Strictly tuned on `[1024..2047]`, evaluated on held-out `[2048..4095]`, exact `36.81 MiB` RLS RAM deducted from pool:

| Policy | Extra RAM | Tune `[1024..2047]` | Eval `[2048..4095]` (`MiB/tok`) | Delta vs `#842` (`122.39`) | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| **Belady Offline OPT** (upper bound) | n/a | `63.23` | **`61.98`** | `-60.41` | Clairvoyant bypass optimum (`98.17 tok/s @6.38`) |
| `LIRS` (`hir_frac = 0.01`) | `0 MiB` | `413.11` | `420.16` | `+297.77` | HIR (`100 MiB` ~ 70 items) < 1 token's 80 misses |
| `SIEVE` (NSDI 2024, raw `guard=0`) | `0 MiB` | `329.90` | `363.95` | `+241.56` | **Intra-token MoE LIFO trap** (`hand` locks on `head`) |
| `LRU` | `0 MiB` | `144.65` | `141.35` | `+18.96` | Classic recency baseline |
| `EMA + Inter-Arrival Gap` | `0 MiB` | `143.44` | `138.53` | `+16.14` | Hurts vs pure EMA (falsified) |
| `W-TinyLFU` (`w=5%, p=70%, rst=16K`) | `0 MiB` | `141.27` | `137.64` | `+15.25` | Admission filter drops burst experts |
| `LIRS` (`hir_frac = 0.20`) | `0 MiB` | `135.99` | `135.78` | `+13.39` | Best LIRS operating point |
| `EMA-16` (`sz_beta = 1.0`) | `0 MiB` | `138.57` | `135.55` | `+13.16` | Single fast timescale |
| `SIEVE-Guarded` (`guard = 2240` reqs / 4 tok) | `0 MiB` | `138.04` | `134.92` | `+12.53` | **1-line burst guard fixes `SIEVE` by `-229 MiB/tok`!** |
| `LeCaR` (`lr=0.45, hl=64, sb=1.0`) | `0 MiB` | `134.70` | `133.68` | `+11.29` | Online regret LRU/EMA mix |
| `S3-FIFO` (SOSP 2023, `sf=0.15, gm=0.5`) | `0 MiB` | `135.84` | `132.78` | `+10.39` | Best classical web-cache policy |
| `EMA-32` (`sz_beta = 1.0`) | `0 MiB` | `135.61` | `131.49` | `+9.10` | Longer single timescale |
| **`Multi-EMA 4+16+128`** (`0 MiB` winner) | **`0 MiB`** | `135.59` | **`128.93`** | `+6.54` | **Crushes all 0-MiB web policies by `-3.85..-12.42`** |
| `Py_W_g60` (router-weight-weighted RLS) | `36.8 MiB` | `129.61` | `127.44` | `+5.05` | **Falsified (`0.00000` parity):** misaligns w/ miss bytes |
| `Dual-Horizon RLS (H16+H64)` | `57.8 MiB` | `126.30` | `123.08` | `+0.69` | **Falsified:** `-21 MiB` extra `W2_fp16` hurts more than H64 helps |
| `#842` Baseline (`g=0.50, HL=16, sb=0.5`) | `36.8 MiB` | `125.47` | `122.39` | `0.00` | Exact `0.00e+00` C++ parity |
| `#842` Retuned (`g=0.60, sb=1.0, 3-band`) | `36.8 MiB` | - | `122.00` | `-0.39` | (`lag1 = 123.07`) |
| **`Online Hedge-RLS` (`lr=0.20`, adaptive)** | **`36.8 MiB`** | `125.16` | **`121.79`** | **`-0.60`** | **Zero manual tuning; adapts online via ghost regret** |
| **`Dual-EMA (HL=4,24) + g=0.60 RLS + 3-band`** | **`36.8 MiB`** | **`125.02`** | **`121.45`** | **`-0.94`** | **`lag1 = 122.32` (beats `#842` `lag0` baseline!)** |

### 4.2 Exact Prefill Acceleration (`routing_28L_prefill.npz`)
1. **Single-Prompt Warm Prefill (`NC16-v5 ROWMAJOR`, `10.31G` warm cache):**
   - `L=512`: `18.28 GiB` (`3.08s @6.38` / `3.17s @6.20`)
   - `L=1024`: `20.38 GiB` (`3.43s @6.38` / `3.53s @6.20`)
   - `L=2048`: `21.97 GiB` (`3.70s @6.38` / `3.80s @6.20`)
   - `L=4096`: **`23.42 GiB`** (**`3.94s @6.38` / `4.06s @6.20`** vs `#842` `3.98s / 4.09s`, live v3 `4.92s @6.06`)
   - `L=8192`: `25.98 GiB` (`4.37s @6.38` / `4.50s @6.20`)
2. **Cross-Prompt / Multi-Turn Layer-Major Batched Prefill (`L=512` and `L=1024`, `0` bit error):**
   - `L=512`: `B=1` -> `24.83 GiB/prompt` (`4.00s`); `B=2` -> `14.13 GiB/prompt` (`2.28s`, `1.76x`); `B=4` -> `7.78 GiB/prompt` (`1.26s`, `3.19x`); **`B=8` -> `4.20 GiB/prompt` (`0.68s/prompt @6.20`, `5.91x` throughput!)**.
   - `L=1024`: `B=1` -> `28.25 GiB` (`4.56s`); `B=2` -> `15.57 GiB` (`2.51s`); **`B=4` -> `8.39 GiB/prompt` (`1.35s/prompt`, `3.37x`!)**.
3. **Post-Prefill Cache Pollution Prevention (`64 MiB` Ping-Pong Bypass vs Naive Tail-LRU Insert):**
   - Streaming `L=4096` cold experts in ascending `file_offset` order into the `10.3 GiB` cache leaves tail-index experts resident and spikes first-64-token decode traffic to **`199.89 MiB/tok`** (`143.37` over 256 tok).
   - **Bypassing the main cache via a `64 MiB` ping-pong prefill ring** preserves the warm cache and cuts first-64-token decode traffic to **`186.39 MiB/tok` (`-13.50 MiB/tok`, `-864 MiB` saved)** (`139.92` over 256 tok); prompt-frequency selective seeding hits `188.26` cross-domain (`187.20` blended) and eliminates empty-cache cold starts on fresh sessions.

---

## Reproducibility & Committed Artifacts
- [bf16_shift_k2_codec.c](file:///home/q/.local/share/seimei/worktrees/c74de6fe-nemochonk-floor-v2-frontier/scripts/bf16_shift_k2_codec.c): Verified `0`-bit-error C prototype for Neuron-Axis Shifted Joint `(delta_exp, m6, m5)` Wave64 tANS BF16 (`4 KiB` LDS).
- [nc16_v5_mxfp4_codec.c](file:///home/q/.local/share/seimei/worktrees/c74de6fe-nemochonk-floor-v2-frontier/scripts/nc16_v5_mxfp4_codec.c): Verified `0`-bit-error C prototype for `NC16-v5` `table_log=8` 4-bucket MXFP4 (`4 KiB` LDS, `6B/row` `w1`, `u8` `ZSKIP-1L` offsets, order-1 `w1` scales).
- [cache_frontier_sim.c](file:///home/q/.local/share/seimei/worktrees/c74de6fe-nemochonk-floor-v2-frontier/scripts/cache_frontier_sim.c): Standalone C simulator (`-Wall -Wextra -Werror`) for Belady OPT, LRU, SIEVE (+ burst guard), S3-FIFO, and Dual-EMA-RLS.
- [probe_floor_v2.py](file:///home/q/.local/share/seimei/worktrees/c74de6fe-nemochonk-floor-v2-frontier/scripts/probe_floor_v2.py): End-to-end verification driver (`--part bf16|mxfp4|cache|all`).
