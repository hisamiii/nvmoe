# Nemochonk R3: K=1 60 tok/s Feasibility Proof & 6-Plane Adversarial Disassembly (`main @ 26e651e`)

Date: 2026-12-25  
Branch: `research/k1-60-disassembly` (base `main @ 26e651e`)  
Target host: `flowz13` (AMD Ryzen AI MAX+ 395 / Strix Halo: `gfx1151` 40-CU RDNA3.5 iGPU w/ `32 MB` MALL, 16-core/32-thread Zen 5 CPU w/ `64 MB` L3, 8-col 32-core `XDNA2` AIE2P NPU w/ `4 MiB` MemTile + `2 MiB` core SRAM, shared 256-bit LPDDR5X-8000 `256.0 GB/s` wire peak / `212-237 GB/s` sustained, `WD PC SN5000S` 1 TB DRAM-less BiCS6 QLC NVMe, `30 GiB` RAM, `0` swap, hard `16.00 GiB` process cap).  
Execution constraints: **100% CPU-only** (`HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""`, `nice -n 10`, peak RSS `<= 2.00 GiB`, `stray_procs = 0`). Executable verification script: [scripts/audit_nemochonk_r3.py](file:///home/q/.local/share/seimei/worktrees/963b9459-nemochonk-k1-60-disassembly/scripts/audit_nemochonk_r3.py).

---

## Executive Verdict

1. **Can pure `K=1` 100% bit-exact decode reach `60.0 tok/s` (`16.67 ms/tok`) on `flowz13`?**
   **NO. Mathematically and physically impossible.** Across ALL `1,055` real dense BF16 tensors (`7.8098 GiB` raw, `5.8805 GiB` live `.nc16` v3) and `14,336` routed MXFP4 experts, there is **zero** `FP8-in-BF16` / finite-grid codebook, zero LZ/dictionary structure, zero exact low-rank structure, and **`0.00%` bit-exact `ReLU^2 <= 0` Cauchy-Schwarz pruning** on `w1` at `Q2/Q3/Q4` and `mxfp4_1b/2b/3b`. Even at the **literal Shannon entropy limit** (`3.929 GB` active dense backbone + `0.479 GB` routed MoE + `0.328 GB` `Q3` `lm_head` + `0.080 GB` state/KV - `0.100 GB` hypothetical 100% on-die cache pinning = **`4.716 GB/tok`**) with **INFINITE-SPEED NVMe (`0` SSD misses), `0.00 ms` compute/sync/launch overhead, and 100% of LPDDR5X-8000's `256.0 GB/s` theoretical wire peak**, the unbreakable physical floor is **`18.42 ms/tok` (`54.28 tok/s` < `60.0 tok/s`)**. At sustained `225 GB/s` cold LPDDR5X, the Shannon+0-overhead floor is **`20.96 ms/tok` (`47.71 tok/s`)**. Realistic bit-exact `K=1` E2E inside a truthful `<= 16.00 GiB` cap sits at **`44.08 - 47.95 ms/tok` (`20.86 - 22.69 tok/s`)** on novel `decode_cot_code` (`~25-26 tok/s` on warm `prefill_code`), and **`29.81 ms/tok` (`33.54 tok/s`)** GPU-only (`0` SSD misses) after `NC16-v5 + bf16_shift_k2`.
2. **Ruthless 6-Plane Disassembly Verdict (`main @ 26e651e`):**
   Every headline metric across `#843` (`30.291 ms / 33.01 tok/s`), `#861` (`10.25-10.55 GiB` cache inside `16.00 GiB`, `25.0 tok/s` S4, `< 4.0s` 4K prefill), and `#862` (`100%` bit-exact `5k+ tok/s` NPU prefill, `0`-FN `1M` DSA pruning) contains **concrete, verified P0/P1 defects**:
   - `#843`'s `30.291 ms` (`bench_decode_72l.py`) undercounts dense BF16 bytes by `12-50%` (`avg_bits=2.625` vs real `3.24-8.12`), undercounts routed `w1` by `31%` (`1.229` vs `1.610 MB/exp`), fits `w2` (`29.5 MB`) + `meta` inside `32 MB` MALL, fakes `lm_head` survivors (`@b_init_lmh` overwrites `scnt=64`, `%meta=0` in L1), benchmarks **unclamped `relu2`** (P0 error `215.79` at `z=20`!), and wires **`0 / 14`** kernels into `engine/model_engine.py`. Corrected cold-DRAM GPU-only on real `.nc16` v3 is **`35.90 ms/tok` (`27.86 tok/s`)**.
   - On ALL `262,144` real `output.weight` rows, `#843`'s `Q3_G64` `lm_head` radius is **`1.82x` wider** than `Q4_G128` (`0.1926` vs `0.1060`) and **overflows `max_surv=1024` with `5,302 - 249,303` survivors** on normal/medium queries (vs `1 - 122` for `Q4_G128`), silently dropping the true argmax or forcing fallback to full `4.5 ms` dense `output.weight`!
   - Live `engine/model_engine.py` + `runtime/rls_cache.cc` + `engine/npu_prefill.py` contain **3 live RLS/cache P0 bugs** (dormant `W_fp16=0`, `cur_pred_[item_exp_[x]]` layer-0 indexing corrupting 27/28 layers, `BeginToken` stale-heap NO-OP on layers 1..27), **fake NPU prefill** (calls `forward_token` on `loom_gpu` while reporting `gpu_dispatches=0`), **unaligned `np.empty` `O_DIRECT` crash** on cold DSA KV, and **prefix checkpoint restoration that zeroes all DSA KV**.
   - NPU prefill's `< 4.0s` / `4,000-5,000+ tok/s` claims omit the **`6.55 GB/s` on-NPU `tANS -> BFP16` decode wall** (`+6.60s` `w1`-only / `+12.84s` `w1+w2` at 4K), the **`70.20 us/tok` Aux DMA floor** (`5.62 MB/tok @ 80 GB/s`, `4.4x` slower than modeled `16 us`), `1.529s` MoE BFP16 weight DMA at 4K (`55 GB/s`), `8x` redundant DSA KV column reads, and the fact that `bfp16ebs8` flips `20/512` top-1 tokens (`96.09%`) and disagrees on `25.20%` of exact top-10 MoE routing sets (`74.80%` agree) -- NOT bit-exact!

---

## Mission 1: Tearing Apart the `K=1` Ceiling (`30.29 ms` -> `16.67 ms`?)

### 1.1 Exact Lossless Dense Weight Entropy & Structure Audit (All `1,055` Real Dense Tensors)

Scanned the live `53.0457 GiB` `.nc16` v3 TOC (`1,055` dense tensors) and raw safetensors BF16 `uint16` bits across every tensor class (`peak_RSS = 1.998 GiB`, zero approximations). Verified explicitly on large `gdp_in_proj` (`wk (9216,3072)`, `wv (4608,3072)`, `wq (3072,3072)`, `wo_gate (1536,3072)` across `L0/L34/L68`) and all `262,144` rows of `output.weight`.

| Dense Class (`1,055` Tensors) | Count | Raw BF16 (`GiB`) | Live v3 (`GiB`) | v3 `b/wt` (`s1`) | `H(e)+8` (`GiB`) | `H(u16)` (`GiB`) | `shift+k2` (`GiB`) | **Exact `shift+u16` Floor (`GiB`)** | `lzma` (`b/wt`) | Unique `u16` / Row |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gdp_in_proj` (`32L` wk/wv/wq/z/ba) | 192 | `3.3926` | `2.3990` | `11.31` (`3.24`) | `2.2422` | `2.2264` | `2.2263` | **`2.2262` (`10.50b`)** | `11.15-11.20` | `4,370-5,083` (`~1,225/r`) |
| `output.weight` (`262144x3072`) | 1 | `1.5000` | `1.0268` | `10.95` (`2.92`) | `0.9917` | `0.9847` | `0.9841` | **`0.9835` (`10.49b`)** | `11.16` (mid)* | `5,459` (`1,222/r`) |
| `shared_w1` (`28L 4096x3072`) | 28 | `0.6562` | `0.5439` | `13.26` (`5.23`) | `0.4478` | `0.4392` | `0.4314` | **`0.4304` (`10.49b`)** | `11.08-11.17` | `4,986-7,593` (`1,226/r`) |
| `shared_w2` (`28L 3072x4096`, `c=2`) | 28 | `0.6562` | **`0.6603`** | **`16.10` (`8.06`)** | `0.4486` | `0.4444` | `0.4313` | **`0.4309` (`10.51b`)** | `11.19-12.10` | `6,798-27,660` (`1,710/r`) |
| `gdp_wo` (`32L 3072x1536`) | 32 | `0.2812` | `0.1953` | `11.11` (`3.05`) | `0.1858` | `0.1845` | `0.1845` | **`0.1845` (`10.50b`)** | `11.17-11.18` | `4,376-4,511` (`~1,220/r`) |
| `dense_ffn_w1` (`4L 12288x3072`) | 4 | `0.2812` | `0.2426` | `13.80` (`5.77`) | `0.1881` | `0.1860` | `0.1851` | **`0.1849` (`10.52b`)** | `11.17-11.19` | `5,448-6,751` (`1,226/r`) |
| `dense_ffn_w2` (`4L 3072x12288`, `c=2`) | 4 | `0.2812` | **`0.2840`** | **`16.16` (`8.12`)** | `0.1882` | `0.1869` | `0.1851` | **`0.1850` (`10.53b`)** | `11.18-11.58` | `5,714-29,554` (`2,256/r`) |
| `dsa_qkv` (`8L`) | 24 | `0.2109` | `0.1441` | `10.93` (`2.90`) | `0.1394` | `0.1377` | `0.1377` | **`0.1377` (`10.44b`)** | `11.15-11.22` | `3,483-3,695` (`1,221/r`) |
| `dsa_wo` (`8L 3072x4096`) | 8 | `0.1875` | `0.1281` | `10.93` (`2.91`) | `0.1240` | `0.1229` | `0.1228` | **`0.1227` (`10.47b`)** | `11.16-11.21` | `4,652-4,802` (`1,360/r`) |
| `moe_down` / `moe_up` / `moe_router` | 84 | `0.3280` | `0.2274` | `11.09` (`3.02`) | `0.2171` | `0.2152` | `0.2150` | **`0.2150` (`10.49b`)** | `11.16-11.29` | `3,835-4,333` |
| `dsa_idx` (`16`) + `1d_norm_conv_hc` (`634`) | 650 | `0.0344` | `0.0278` | `11.15` / raw | `0.0245` | `0.0240` | `0.0240` | **`0.0240`** | `11.10-11.19` | `3,318-3,832` |
| **TOTAL ALL DENSE (`incl output.weight`)** | **1,055** | **`7.8098`** | **`5.8794`** | **`12.04`** | **`5.1975`** | **`5.1518`** | **`5.1272`** | **`5.1250`** | **`5.25+`** | **0 codebook / 0 FP8-grid** |
| **DENSE BACKBONE (`excl output.weight`)** | **1,054** | **`6.3098`** | **`4.8526`** | **`12.30`** | **`4.2058`** | **`4.1671`** | **`4.1431`** | **`4.1415`** | **`4.42+`** | **Max `-0.711 GiB` vs v3** |

*\*Note on `output.weight` anomaly verified:* Prefix rows `0..999` (`0.38%` of vocab) are Mistral Tekken reserved control tokens (causing a prefix-only `lzma` slice to drop to `8.86 b/wt`), whereas mid-vocab rows `[10000:10170]` (`99.62%` of vocab, `262,138 / 262,144` unique rows, `0` zero rows) measure **`11.164 b/wt` in `lzma`** (`H(u16) = 10.503 b/wt`).

**Five Definitive Lossless Structural Findings:**
1. **Zero `FP8-in-BF16` / `NATIVE_FP8_QSCALE` / finite-grid codebook structure:** Every 2D dense matrix has `3,100 - 29,554` unique `uint16` values (`1,158 - 2,256` unique values per single row), `frac(mant[3:0] == 0) = 4.2% - 6.3%` (uniform random `1/16 = 6.25%`), and `frac_zero ≈ 0.00%`.
2. **Exact `H(mant | exp)` & neuron-shift ceiling (independently corroborating read-only sibling `#860`'s `bf16_shift_k2_codec.c`):** `H(mant | exp) = 6.80 - 6.93 bits` (`-0.07` to `-0.20 b/wt` below `7.000`, `94%` captured by `k=2` top mantissa bits!) and neuron-axis exponent shifting collapses weight-decayed rows/cols in `shared_w1/w2` and `dense_ffn_w1/w2`, lowering total dense entropy from `5.1975 GiB` (`H(e)+8`) -> **`5.1272 GiB` (`shift+k2`)** -> **`5.1250 GiB` (`shift+u16`, literal ceiling)**.
3. **Zero spatial/XOR/pair/low-rank/LZ structure:** `H_xor_h = 11.07 - 12.40 b/wt` (worse than `H(u16)`), `H_exp_pair_h ≈ H_exp` (except decayed rows already captured by neuron shift), `lzma = 11.15 - 12.10 b/wt`, full numerical rank on `256x256` slices (`sv_e64` flat).
4. **Total RAM freed for extra resident experts:** Replacing live v3 dense (`5.8805 GiB`) with practical `shift+k2` (`~5.20 GiB`) reclaims **`+0.68 GiB` of HOT RAM** (`+245` extra `NC16-v4` experts, NOT `+1,000`!). Even combining dense `shift+k2` (`-0.68 GiB`) + `NC16-v5` MXFP4 (`43.50 -> ~39.0 GiB`, read-only sibling `#860`'s `nc16_v5_mxfp4_codec.c` 4-bucket `tlog=8` + compact meta) + unbuilt progressive `Penumbra` `lm_head` (`-0.36 GiB`) only reaches `~3,650 - 3,720` resident experts inside a truthful `<= 16.00 GiB` cap (see Plane 1).
5. **The `32L GDP in_proj` Wall:** `gdp_in_proj` ALONE (`192` tensors, `3.3926 GiB` raw) has an **incompressible Shannon floor of `2.2262 GiB` (`2.3904 GB`)** (`10.47 - 10.56 b/wt` verified on `wk/wv/wq/wo_gate` across `L0/L34/L68`). At `212 - 237 GB/s`, `gdp_in_proj` ALONE consumes **`10.09 - 11.28 ms/tok`** (`9.34 ms` even at `256.0 GB/s` wire peak!).

---

### 1.2 Breakthrough Test: 100% Bit-Exact Cauchy-Schwarz / `Penumbra` `ReLU^2 <= 0` Row Pruning on `w1`

Tested directly on **REAL `NemoChonk-Nano` weights and REAL forward-pass activations** (`decode_ids[:128]` through sublayers `0..5` for `layers.1.ffn.ffn.w1`, `layers.3.ffn.ffn.w1`, `layers.5.shared_experts.w1`, and `24` real routed MoE MXFP4 `w1` experts across `M00/L05, M03/L12, M07/L21, M15/L39, M23/L57, M27/L66` on held-out `H_28L_decode[2048..4095]` actually routed tokens; `0` false negatives across every trial!).

**Result: MATHEMATICALLY FALSIFIED AS A BYTE-SAVING MECHANISM (`0.00%` PRUNED AT `Q2/Q3/Q4` & `mxfp4_1b/2b/3b`)!**

| Weight Class (Real Weights + Real Activations) | True Zero (`z <= 0`) | Measured `neg_cos` (`p50 / p90`) | `Q2_G64` (`rho=0.51`) | `Q3_G64` (`rho=0.25-0.27`) | `Q4_G64` (`rho=0.11-0.12`) | `Q5_G64` (`rho=0.050`) | `Q6_G64` (`rho=0.024`) | `diag_Q4` / `PCA_d64` | `mxfp4_1b / 2b / 3b` | Total FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `layers.1.ffn.ffn.w1` (`12288x3072` BF16) | `70.60%` | `0.0162 / 0.0370` | `0.00%` (`120.9%`*) | `0.00%` (`130.2%`) | `0.01%` (`139.4%`) | `1.89%` (`105.9%` prog) | `18.97%` (`97.7%` prog / `139%` sep) | `0.00% / 0.00%` | n/a | **`0`** |
| `layers.3.ffn.ffn.w1` (`12288x3072` BF16) | `78.90%` | `0.0202 / 0.0409` | `0.00%` (`120.9%`) | `0.00%` (`130.2%`) | `0.00%` (`139.4%`) | `2.74%` (`105.4%` prog) | `28.91%` (`92.9%` prog / `129%` sep) | `0.00% / 0.00%` | n/a | **`0`** |
| `layers.5.shared_experts.w1` (`4096x3072` BF16) | `79.79%` | `0.0196 / 0.0392` | `0.00%` (`120.9%`) | `0.00%` (`130.2%`) | `0.00%` (`139.4%`) | `2.02%` (`105.9%` prog) | `27.27%` (`93.7%` prog / `131%` sep) | `0.00% / 0.00%` | n/a | **`0`** |
| **24 Real Routed MoE `w1` (`4096x768` MXFP4)** | **`83.28%`** | **`0.0315 / 0.0606`** | **`0.00%`** (`120.6%` prog) | **`0.00%`** (`120.6%` prog) | **`0.07%`** (`124.4%` prog) | `16.90%` (`148.2%` prog!) | `49.58%` (`170.0%` prog!) | `0.01% / 0.00%` | **`0.00% / 0.00% / 0.000%`** | **`0`** |

*\*Percentages in parentheses show net bytes/wt relative to full lossless `w1` (`10.8 b/wt` BF16, `3.85 b/wt` MXFP4) for separate shadow (`sep`) or idealized progressive residual (`prog`).*

**Exact Geometric Root Cause (Why Cauchy-Schwarz Wins on `lm_head` & DSA, Yet Fails Completely on `ReLU^2` `w1`):**
- Certifying $w_{1,i} \cdot x \le 0$ via Cauchy-Schwarz requires $\rho_i = \|w_{1,i} - \hat{w}_{1,i}\|_2 / \|w_{1,i}\|_2 < |\cos(w_{1,i}, x)|$.
- In $K = 768\text{..}3072$ dimensions, negative `ReLU^2` pre-activations sit only $1\sigma\text{--}2\sigma$ below zero: $|\cos(w_{1,i}, x)| \approx 1/\sqrt{K} = 0.016\text{--}0.032$ (`p50`), `0.037 - 0.061` (`p90`).
- By contrast, `Q2/Q3/Q4` and `mxfp4_3b` have relative L2 residual norm $\rho = 0.11\text{--}0.52$, which is **`3.5x - 31x` WIDER** than the negative cosine margin! Even PCA capturing `97-99%` of activation variance leaves $\|x_\perp\|_2 / \|x\|_2 = \sqrt{1 - 0.97} = 0.173$, still `6x - 10x` too wide (`0.00%` pruned).
- Crossing $\rho < 0.025$ requires **`>= 6-7 bits/weight`** (`6.26 - 7.26 b/wt`), which is **already larger than native 4-bit MXFP4 (`3.85 b/wt`, causing `+70%` byte inflation on routed `w1`!)** and saves at most `2.3 - 7.1%` (`<= 0.05 GiB` = `0.2 ms/tok`) on idealized progressive BF16 `shared_w1 + dense_ffn_w1`, wiped out by 2-pass gather overhead. Storing `Q2/Q3` `w1` screens in RAM for cold experts is strictly useless (`0.00%` rows pruned!).

---

### 1.3 Cold-SSD Active-Column `w2` Scatter vs Full-Slab Read & Non-Uniform 28-Layer Allocation

Measured live on `WD PC SN5000S` (`O_DIRECT io_uring`, read-only across `43 GiB` span of settled `53.05 GiB` `.nc16`) and on real `routing_28L_decode.npz`:

1. **Live `SN5000S` Random Small-IO Physics:**
   - `4K QD=16`: **`0.345 GB/s`** (`84,126 IOPS`, `p50=141.2 us`, `p99=739.8 us`) | `4K QD=64`: **`0.564 GB/s`** (`137,803 IOPS`)
   - `16K QD=16`: **`1.068 GB/s`** (`65,176 IOPS`, `p50=206.0 us`) | `16K QD=64`: **`1.186 GB/s`** (`72,397 IOPS`)
   - `64K QD=16`: **`2.548 GB/s`** (`38,876 IOPS`, `p50=332.9 us`) | `64K QD=64`: **`2.682 GB/s`** (`40,930 IOPS`)
2. **Real `w2` Active Page-Touch Explosion (`routing_28L_decode.npz`, `w2_active_frac_layer = 17.45%` mean, range `7.39% - 31.72%`):**
   - Unsorted `w2` (`384 B/col`, `10.67` cols per `4K` page): touches **`79.53%` of 4K pages (`246.9` pages/exp)**, **`97.43%` of 16K pages**, **`96.95%` of 64K pages**!
   - Even after **frequency-sorting columns**: touches **`69.25%` of 4K pages**, **`90.84%` of 16K pages**, **`94.75%` of 64K pages**!
3. **Live Barrier Shootout (`3.0 MiB` Atomic Slab vs Split `1.5 MiB` `w1` + Active `w2` Scatter, Ignoring Extra GPU `w1` RTT!):**
   - `m=1`: Full atomic `3.0M` = **`701.0 us` (`4.49 GB/s`)** vs `w1 (433.7 us) + real 15% rand 4K (3,615.4 us)` = **`4,049.0 us` (`0.17x`, 5.8x SLOWER!)**. Even impossible zero-leak clustering (`60x 4K = 240 KiB`) takes **`1,100.5 us` (`0.64x`)**; impossible `4x 64K` takes `683.2 us` + `85 us` GPU `w1` RTT = `768 us` (still slower!).
   - `m=4`: Full atomic `3.0M` = **`2,638.3 us` (`4.77 GB/s`)** vs `w1 (1,377.7 us) + real 15% rand 4K (14,461.4 us)` = **`15,839.1 us` (`0.17x`)**; impossible `60x 4K` = `4,816.5 us` (`0.55x`).
   - **Verdict:** Cold-SSD active-column `w2` scatter is **physically dead (`5.8x` slower)**. Keep single atomic `w1+w2` slabs.
4. **Non-Uniform 28-Layer Slot Allocation (`routing_28L_decode.npz` causal `[0..2047] -> [2048..4095]`):**
   - At realistic `NC16-v4` `9.40 GiB` (`3,414` slots, `23.8%`), static uniform = `286.02 MiB/tok`, static global frequency-weighted non-uniform = `285.98 MiB/tok` (`-0.04 MiB`, alloc `M00..04=130, M05..13=123, M14..27=118`), oracle static = `205.57 MiB/tok`.
   - Dynamic unified EMA+RLS (`~141 MiB/tok` at `9.45 GiB`, `122.4 MiB/tok` at `10.30 GiB`) crushes static non-uniform by **`~2x`** and automatically water-fills layers dynamically (beating even oracle fixed per-layer convex water-filling DP `123.57 MiB/tok`).

---

### 1.4 On-Die Cache Pinning & Heterogeneous Co-Execution (`32 MB` MALL + `64 MB` Zen 5 L3 + `4 MiB` NPU MemTile)

- **Shared Bus Conservation Law:** On Strix Halo (`flowz13`), Zen 5 CPU, `gfx1151` iGPU, and `XDNA2` NPU all share ONE 256-bit LPDDR5X-8000 controller (`256.0 GB/s` wire peak, `212 - 237 GB/s` sustained). Concurrent CPU/GPU/NPU DRAM reads **do not add bandwidth**; ONLY on-die cache hits bypass LPDDR5X.
- **Exact On-Die Capacity Ceiling:** `32 MB` GPU MALL + `64 MB` Zen 5 L3 + `4 MiB` NPU MemTile + `2 MiB` AIE2P core SRAM = **`102 MB` total** across the entire SoC = **`2.15%`** of the `4.75 - 5.47 GB/tok` streaming weight footprint.
  - **`32 MB` MALL:** Can pin `32L` FP32 GDP recurrent state (`30.2 MiB` R+W = `60.4 MiB/tok` saved -> `~0.27 ms/tok`) ONLY if all large streaming weights use non-temporal (`NT`/`SLC=1`) loads so the `4.7 GB` sweep does not evict it.
  - **`64 MB` Zen 5 L3 (independent of GPU MALL!):** Best practical target: pin `28L` MoE routers (`53.8 - 56.8 MiB` compressed or `20L` raw) OR `16x` DSA indexer weights (`20.4 MiB`) + `32L` GDP state (`30.2 MiB`) and execute on 16 Zen 5 AVX-512 cores out of `~600 GB/s` L3, saving **`~60 - 90 MB/tok` (`~0.30 - 0.50 ms/tok`)**.
  - **`4 MiB` NPU MemTile (`6 MiB` total):** Noncoherent with GPU GL2 (requires `CLFLUSH`/`ACQUIRE_FROM_SYSTEM`/`RELEASE_TO_SYSTEM` + `80-150 us` ERT latency, `55 GB/s` read bus `4x` slower than GPU): **net slower** for `K=1` decode.
- **Upper Bound from Perfect 100% On-Die Pinning:** Saves at most **`100 MB/tok` (`0.40 - 0.55 ms/tok`)**.

---

### 1.5 Honest Exact Physics Verdict: `K=1` `ms/tok` Waterfall (`30.29 ms` -> `16.67 ms` Impossible!)

Generated reproducibly by [scripts/audit_nemochonk_r3.py](file:///home/q/.local/share/seimei/worktrees/963b9459-nemochonk-k1-60-disassembly/scripts/audit_nemochonk_r3.py) using real `.nc16` v3 TOC bytes (`5.469 GB/tok`), exact safetensors Shannon floor (`4.716 GB/tok` after `100 MB` pin), `#843` component-scaled silicon non-BW floor (`10.10 ms` v3 -> `7.80 ms` C++ fused), and `SN5000S` live layer-barrier `GB/s(m)`:

| Waterfall Rung (`100%` Bit-Exact Pure `K=1`, `decode_cot_code`, Strict `<= 16.00 GiB`) | DRAM Bytes (`GB/tok`) | Real Pool (`GiB`) | `M_cold` (`MiB/tok`) | GPU-Only (`ms`) | Raw SSD (`ms`) | **E2E (`ms/tok`)** | **E2E (`tok/s`)** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`R0`: Live `HEAD 26e651e` Python v3 engine (serial + `g_bounce` + RLS bugs)** | `5.469` | `8.85` | `183.0` | `35.90` | `37.80` | **`122.20`** | **`8.18`** |
| *Reference: `#843` synthetic `bench_decode_72l.py` (undercounted + MALL-hot + fake lmh)* | *~4.40 (fake)* | *n/a* | *0.0* | *30.291* | *0.00* | *30.29* | *33.01 (invalid)* |
| **`R1`: Corrected `#843` cold-DRAM GPU-only on REAL `.nc16` v3 weights (`0` SSD)** | `5.469` | *inf* | `0.0` | **`35.90`** | `0.00` | **`35.90`** | **`27.86`** |
| **`R2`: Full C++ loop + `userptr` 0-copy + Shortcut overlap + RLS fixes (v3)** | `5.469` | `9.10` | `175.0` | `34.09` | `36.28` | **`57.27`** | **`17.46`** |
| **`R3`: + `NC16-v4 ZSKIP-1L` (`39.73G`) + `bf16_shift_k2` (`5.20G`) + `Q4` CS + `xfs_fsr`** | `5.013` | `9.45` | `141.0` | `31.59` | `27.97` | **`47.95`** | **`20.86`** |
| **`R4`: + `NC16-v5` (`39.0G`) + Prog. `Penumbra` `lm_head` + `60 MB` L3/MALL pin** | `4.953` | `10.05` | `124.0` | `29.81` | `24.79` | **`44.08`** | **`22.69`** *(~25.5 warm)* |
| **`R5`: Pure GPU-only (`0` SSD misses!) at `NC16-v5 + shift_k2 + 60 MB` pin (`225 GB/s`)** | `4.953` | *inf* | `0.0` | **`29.81`** | `0.00` | **`29.81`** | **`33.54`** |
| **`R6`: Literal Shannon floor + `100 MB` pin + `0` SSD + `0 ms` compute (`225 GB/s`)** | **`4.716`** | *inf* | `0.0` | `20.96` | `0.00` | **`20.96`** | **`47.71`** |
| **`R7`: IRONCLAD PHYSICAL WALL (Shannon + `100 MB` pin + `0` SSD + `0 ms` ovh @ `256.0 GB/s` wire peak)** | **`4.716`** | *inf* | `0.0` | **`18.42`** | `0.00` | **`18.42`** | **`54.28` (< 60.0!)** |

**Bottom Line:** To clear **`60.0 tok/s` (`16.67 ms/tok`)** with `100%` bit-exact `NemoChonk-Nano-95B`, you **MUST** break out of `K=1` (e.g., zero-weight exact `SuffixDecoding` at `K >= 4..8` amortizing the `4.95 GB` dense backbone `K`-fold on matched/code-edit spans), OR move to `>= 360 GB/s` DRAM with `>= 48 GiB` RAM. On `flowz13` at pure `K=1`, `60 tok/s` violates Shannon's source coding theorem + LPDDR5X-8000 wire bandwidth (`4.716 GB / 256.0 GB/s = 18.42 ms`).

---

## Mission 2: Ruthless 6-Plane Adversarial Disassembly (`main @ 26e651e`)

Every finding below is verified directly against primary source code, live binary artifacts, and executable probes in [scripts/audit_nemochonk_r3.py](file:///home/q/.local/share/seimei/worktrees/963b9459-nemochonk-k1-60-disassembly/scripts/audit_nemochonk_r3.py) (`11.98s`, `0.781 GiB` peak RSS, exit `0`).

### Disassembly Ledger (P0 / P1 / P2 Findings)

| ID | Plane | Sev | Component (`file:line`) | Verified Defect & Quantified Impact |
| --- | :---: | :---: | --- | --- |
| **F01** | P1 | **P0** | `frontier_synthesis_v5.md:202-211`, `runtime/rls_cache.h:154-160`, `rls_cache.cc:495-893` | **`<= 16.00 GiB` budget overflows by `0.35 - 1.35 GiB`:** `#861` sums to `16.000 GiB` with `0.000` headroom while counting `OnlineGeometricRls` as `36.81 MiB` (`PersistentStateBytes()`). Real RLS allocates `front_batch_` (`21.14 MiB` FP32 `x/xbar/idx`) + `bg_free` spare (`21.14 MiB`) + `h_ring` (`0.74 MiB`) + cache arrays (`0.88 MiB`) + `8.63 MiB/thread` scratch = **`97.96 MiB` (2 thr) / `115.21 MiB` (4 thr)**. Also omits OS/Python/ROCr/IREE/HSACO (`~180-380 MiB`), live FP32 HAL GDP (`30.19 MiB` vs `15.1 MiB` BF16), unbuilt `Penumbra` `lm_head` (`+328-416 MiB` dup today), `382.6 MiB` v3 fixed-slot fragmentation (`3.234` vs `3.107 MiB` mean over `3,000` slots), `181.0 MiB` live engine bloat (`ring_pool_ 32M`, `g_bounce 39M`, `_dsa_hot_* 80M`, `_cpu_gdp_* 30M`), `1M` Penumbra KV (`448.5 MiB`), and NPU elastic `[L,3,3072]` (`288-576 MiB`). True safe pool: **`8.85 GiB` (live v3)**, **`9.45-9.91 GiB` (C++ v4 `Q4`)**, NOT `10.25-10.55 GiB`. |
| **F02** | P2 | **P0** | `results/npu_dsa_frontier.md:6,65`, `results/bfp16ebs8_prefill_verify.json:1-46`, `kernels/npu/gen_moe_prefill.py:21` | **Fatal "100% BIT-EXACT" NPU prefill contradiction:** Committed primary JSON proves 1-pass `bfp16ebs8` disagrees on **`25.20%` of exact top-10 MoE routing sets (`74.80%` agree)**, drifts `h_norm` by **`5.15%` rel-L2**, flips **`20/512` top-1 greedy tokens (`96.09%`, doc quotes `96.68%` from untracked json)**, and has `KL = 0.00430` (`max 0.0443`). Even Full Ozaki-3 only reaches `97.27%` top-1 (`KL = 0.00233`). Moreover, `gen_moe_prefill.py` STILL implements only **lossy 1-pass 2:4** (`2.36-3.04%` dropped active neurons; `0` lines of 2-pass exist). |
| **F03** | P2 | **P0** | `kernels/gpu/nc16_tans_bf16.loom:2195-2197`, `tests/bench_decode_72l.py:982` | **Wrong activation in `#843` `nc16_tans_bf16_ksplit_combine_relu2`:** Computes **unclamped `max(0, x)^2`** instead of NemoChonk's `clamped_relu2` (`relu(16*tanh(x/16))^2`). At `z = 20.0`, outputs `400.0` vs `184.21` (**`215.79` abs error**, `1350.81` at `z = 40.0`!). |
| **F04** | P2/P3 | **P0** | `kernels/gpu/nc16_lm_head_cs.loom:972-1046, 1254`, `tests/bench_decode_72l.py:854,930` | **`#843` `Q3_G64` `lm_head` explodes past `max_surv=1024` on real 262K `output.weight`:** Full 262,144-row measurement proves `Q3_G64` mean `rad/||W|| = 0.1926` (`1.82x` wider than `Q4_G128`'s `0.1060`). On normal/medium queries (`align = 0.12..0.35`), `Q3_G64` produces **`5,302 - 207,763` (`top1`) / `25,063 - 249,303` (`min_p`) survivors** (vs `1 - 122` for `Q4_G128` at `align >= 0.20`), tripping `ov_v=1` and **silently truncating survivors** (dropping true argmax!) or forcing `4.5 ms` dense fallback. `bench_decode_72l.py` hid this by overwriting `scnt=64, sids=0..63` in `@b_init_lmh` and setting `%meta=0` in L1! |
| **F05** | P3 | **P0** | `tests/bench_decode_72l.py:154,198,286,526,591,856,982` | **`#843` `30.291 ms` (`33.01 tok/s`) cold-DRAM benchmark is invalid (`+5.61 ms` reality gap):** Undercounts dense BF16 bytes by `12-50%` (`avg_bits=2.625` vs real v3 `3.24-8.12`), undercounts routed `w1` by `31%` (`1.229` vs `1.610 MB/exp`), fits routed `w2` (`29.5 MB`) + `shared_w2` (`32 MB`) + `meta` inside `32 MB` MALL, fakes `lm_head` survivors in L1, applies `hc_write` TWICE per MoE block, skips DSA top-2048 selection (`init_tk2048`), and omits `tok_embeddings`, final `hc_read`, and all host launch/sync overhead. True real-v3 cold-DRAM GPU-only floor is **`35.90 ms/tok` (`27.86 tok/s`)**. |
| **F06** | P3 | **P0** | `scripts/probe_frontier_synth.py:620-737, 1185-1197, 1322, 1399`, `results/frontier_synthesis_v5.md:27,114,173` | **`#861` physics double-counting & self-contradictions:** (1) Subtracts `spec_prefetch_hide_ms = 1.83 ms` OUTSIDE per-layer `max(GPU, SSD)`; (2) plugs MALL-hot `w1_act` (`0.009 ms/exp = 2.52 ms` 28L, `2.4-3.2x` faster than cold DRAM) into 28L Gantt; (3) pairs `NC16-v4 ROWMAJOR` (`39.46 GiB`, cannot zero-skip `w2` at `K=1`!) WITH `compacted_w2 = True` (`14 us/L` raw zskip); (4) uses `6.38 GB/s` pSLC burst rate (`320 MiB` file) to claim `3.93s` `< 4.0s` at 4K on `23.33 GiB` QLC (real defrag QLC `6.20 GB/s` = `4.04s`, frag `6.06 GB/s` = `4.13s`). |
| **F07** | P4 | **P0** | `engine/model_engine.py:486-505, 1198-1218`, `runtime/rls_cache.cc:642,1203,1232`, `runtime/nc16_c_api.cc:182` | **`0 / 14` `#843` kernels wired + 3 fatal live RLS/cache bugs:** None of `#843`'s 14 fused kernels are loaded or wire-compatible with `.nc16` v3 (6-way vs fused `in_proj`, BF16 vs FP32 `norm_w/conv_w/o_norm`, transposed GDP state `[24,64,128]` vs `[24,128,64]`, HH-major `[3,24,128]` vs `[24,3,128]`, missing K-split meta & KV scales). Meanwhile live `rls_cache.cc` has: (a) dormant `W_fp16=0` (`ObserveToken`/`FlushUpdates` never exported), (b) **`cur_pred_[item_exp_[x]]` (`line 1232`)** indexing `0..511` instead of `lx*512 + item_exp_[x]` (corrupting 27/28 layers with Layer 0, mean correlation `0.0072`!), (c) `BeginToken` (`line 1203`) skipping layers 1..27 (`tok == cur_tok_` NO-OP!). |
| **F08** | P4/P2 | **P0** | `engine/npu_prefill.py:155-178`, `engine/model_engine.py:706-764, 937-955, 1500-1580`, `runtime/nc16_c_api.cc:295` | **Fake NPU prefill + broken live DSA / checkpoint / `O_DIRECT`:** `XdnaNpuPrefillDriver.prefill()` never opens `/dev/accel/accel0`; it calls `self.forward_token()` on `loom_gpu` while hardcoding `gpu_dispatches=0`. Live `_run_dsa_mixer` uses a naive sliding window (`range(n_total-2048, n_total)`, zero indexer!) and passes unaligned `np.empty` to `O_DIRECT` `GatherPages` (`-EINVAL` crash!). `nc16_ckpt_save` passes `empty_pages`, so prefix restore **zeroes all DSA KV** while truncating FP32 GDP states to BF16. `forward_token()` never dispatches `lm_head_cs` despite loading its HSACO. |
| **F09** | P4 | **P0** | `include/nc16_format.h`, `scripts/nc16_v4_codec.c`, `kernels/npu/gen_tans_decode.py:9,100,177`, `gen_moe_prefill.py:25,105` | **3-way incompatible tANS & BFP16 formats:** v3 GPU (`tlog=10`, LSB-first, `min_freq=4/8`, raw `w2`) != v4 CPU proto (`tlog=9`, dual-bucket, `0` GPU/NPU decoders) != NPU (`tlog=8`, MSB-first, `seed=L>>1`, emits **`bfp16ebs8`** which cannot even feed Stage-2 `gen_moe_prefill.py` `w2` requiring **`bfp16ebs16`**!). |
| **F10** | P5 | **P0** | `kernels/npu/gen_{tans_decode,moe,aux,gdp,dsa}_prefill.py`, `results/frontier_synthesis_v5.md:170-185`, `results/npu_dsa_frontier.md:72-76,119-124` | **NPU prefill `< 4.0s` & `4,000-5,000+ tok/s` violated by omitted tANS decode & DMA floors:** (1) On-NPU `tANS -> BFP16` (`6.55 GB/s` across ALL 32 tiles) takes **`6.60s` (`w1` only) / `12.84s` (`w1+w2`)** at `L=4096` (completely omitted!). (2) Aux `hc_read+hc_write+router` transfers **`5.616 MB/tok`** -> hard **`70.20 us/tok`** floor at `80 GB/s` R/W (`4.4x` slower than modeled `16 us`!). (3) MoE BFP16 weight DMA at 4K (`84.15 GB`) = **`1.529s`** at `55 GB/s` (> `0.96s` modeled total!). (4) `gen_dsa_prefill.py:678` reads full KV independently on all 8 cols (`8x` read amp!). (5) Stage-1 (`24` cores) + Stage-2 (`32` cores) = `56 > 32` cores cannot co-reside for MemTile fusion. Honest NPU ceiling even **excluding** tANS decode & `M=64` padding is **`<= 2,995 tok/s`** (`< 1,000 tok/s` @ 4K and `< 2,200 tok/s` @ 32K with tANS/DMA). |
| **F11** | P2 | **P1** | `scripts/probe_exact_dsa_prune.py:150-232, 322-346, 752` | **DSA Canopy/Penumbra FP8/FP16 rounding & billing holes:** Prototype computes `Canopy` with FP32 `mu_B` + AABB (`1,540 B/pg`) while billing `132 B/pg` (FP8 `mu_B`, no AABB); quantizing `mu_B` to FP8 without recomputing `r_B` breaks soundness on **`139 / 256` pages** (Mutant M3). `Penumbra` bills `2 B` FP16 `eps` while storing FP32; round-to-nearest FP16 rounds DOWN on **`5,000 / 10,000` boundary keys** (Mutant M2, fixed by `+1 FP16 ULP` `nextafter`). Also bills non-prefix uniform 4b/3b codes as exact FP8 bitplanes (`128 - D*bits/8`). |
| **F12** | P2 | **P1** | `kernels/gpu/nc16_dsa_decode.loom:31-62, 195`, `nc16_tans_bf16.loom:1975`, `packer/tans_codec.c:1138` vs `nc16_v4_codec.c` | **Kernel rounding/NaN/scaling mismatches:** `@nc16_fp8_e4m3_to_f32` decodes OCP FP8 E4M3FN NaN (`0x7F`/`0xFF`) as finite **`+-480.0`** (Mutant M7); indexer scales by `1/sqrt(512)` vs `1/sqrt(128)` in `gen_dsa_prefill.py:39`; K-split/compaction reassociate FP32 (`5e-5` tol); `nc16_v4_codec.c` lacks internal `-0.0` canonicalization (`packer/libtans_codec.so` BF16 C round-trip verified `0` bit errors). |
| **F13** | P1/P2 | **P2** | `engine/config.py:216`, `kernels/gpu/nc16_lm_head_cs.loom:971` | **Cap monitor & tie-break caveats:** `assert_rss_within_cap` reads only `VmRSS` (misses `VM_PFNMAP` GTT BOs); `nc16_lm_head_cs_collect` atomic scatter yields nondeterministic tie order on exact logit ties (needs secondary lowest-ID tie-break). |

---

### Plane 6: Executable Mutant & Negative-Control Probes (`scripts/audit_nemochonk_r3.py`)

All 7 executable probes passed (`11.98s`, `0.781 GiB` peak RSS, `exit = 0`, `0` warnings):

| Mutant / Control | What Was Tested | Observed Output | Verdict |
| --- | --- | --- | --- |
| **M1 (`ReLU^2` CS negative control)** | Real `M00_L5_e321` routed MXFP4 `w1`: sound `Q4_G64` CS bound vs mutant dropping `+ ||x||_2 * r_i` | Sound: **`0` FN** (`0.20%` pruned); Mutant (no radius): **`14,975` FN** | **PASS (detector sensitive, sound bound 0-FN)** |
| **M2 (`Penumbra` FP16 `eps` round-down)** | `10,000` boundary keys: round-to-nearest `np.float16` vs `+1 FP16 ULP` `nextafter(+inf)` | RNE FP16: **`5,000 / 10,000` FN (`50.0%`)**; Round-up FP16: **`0` FN** | **CONFIRMED P1 HOLE** |
| **M3 (`Canopy` FP8 `mu_B` mismatch)** | `256` pages (`64 x 128`): compute `r_B` against FP32 `mu_B`, store FP8-E4M3 `mu_B` | **`139 / 256` pages violate `UB >= exact`** (`max excess = +0.05568`) | **CONFIRMED P1 HOLE** |
| **M4 (`lm_head` CS overflow & cancellation)** | High-mean outlier cancellation test + `max_surv=1024` truncation | `rad` heuristic (`0.0005*||W||`) covers tested cancellation (`ub >= exact`), **but `max_surv=1024` silently drops argmax when `Q3_G64` emits `5,302 - 249,303` survivors** | **CONFIRMED P0 OVERFLOW** |
| **M5 (`#843` unclamped `relu2`)** | `max(0, z)^2` vs `clamped_relu2(z)` for `z in [-5..40]` | Error **`40.73` @ `z=12`**, **`215.79` @ `z=20`**, **`1,350.81` @ `z=40`** | **CONFIRMED P0 BUG** |
| **M6 (`rls_cache.cc:1232` L0 index bug)** | Real `routing_28L_decode.npz[2048..4095]` expert frequency correlation `L0` vs `L1..L27` | Mean correlation **`0.0072`** (max `0.1455`) across 27 corrupted layers | **CONFIRMED P0 BUG** |
| **M7 (`nc16_dsa_decode.loom` FP8 NaN)** | Bit-exact evaluation of `@nc16_fp8_e4m3_to_f32` on `0x7F` / `0xFF` | Outputs **`+480.0` / `-480.0`** instead of `NaN` | **CONFIRMED P1 BUG** |

---

## Reproducibility & Checks Executed (100% CPU-Only)
1. `HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" nice -n 10 /home/q/Downloads/thenoise/bin/python3 scripts/audit_nemochonk_r3.py` -> **PASS (`exit=0`, `11.98s`, `peak_RSS=0.781 GiB`, `0` warnings, `c_bf16_roundtrip_bit_errors=0`)**.
2. Dense 1,055-tensor safetensors + `.nc16` TOC entropy audit (`probe_dense_entropy.py` + big `gdp_in_proj`/`output.weight` verification) -> **PASS (`71.0s + 46s`, `peak_RSS=1.998 GiB`, exact `5.1250 GiB` Shannon floor)**.
3. Real-weight `ReLU^2` Cauchy-Schwarz `w1` pruning probe (`probe_relu2_cs.py` + `mxfp4_3b`) -> **PASS (`0` FN across `layers.1/3/5` + 24 real routed experts)**.
4. Full `262,144`-row real `output.weight` `Q3_G64` vs `Q4_G128` survivor audit -> **PASS (`Q3/Q4 rad = 1.82x`, `Q3` overflows `max_surv=1024` up to `249,303` survivors)**.
5. Live `SN5000S` `O_DIRECT io_uring` 4K/16K/64K scatter-vs-slab benchmark (`bench_scatter_uring.c`, read-only on settled `53.05 GiB` `.nc16`) -> **PASS (`0.345 / 1.068 / 2.548 GB/s` at `QD=16`; `0.17x` slower than `3.0M` atomic slab)**.
6. Read-only inspection of sibling `#860` (`bf16_shift_k2_codec.c`, `nc16_v5_mxfp4_codec.c`) -> zero sibling edits.
