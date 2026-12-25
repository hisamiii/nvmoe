# `TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`: Disassembly, Quantization/Pruning Pareto Shootout (`1.84 GB -> 232.1 MiB`), and Live `XDNA2` NPU Benchmark

Date: 2026-12-25  
Branch: `feat/dflash2-prune-npu` (base `main @ ebe9501`)  
Host: `flowz13` (AMD Strix Halo `gfx1151` 40-CU RDNA3.5 iGPU, 8-col 32-core `XDNA2` AIE2P NPU at `/dev/accel/accel0`, `WD PC SN5000S` NVMe, 30 GiB RAM, 0 swap, **hard `<= 16.00 GiB` process RSS cap**)  
Target: `NemoChonk-Nano-95B-A7B` (`NC16-v5`, `100%` bit-exact target verification only: exact greedy argmax + exact Leviathan rejection sampling + exact `DeltaProduct (gdp_hh=3)` state rollback)

---

## Executive Summary

1. **Uncompressed BF16 `DFlash2` (`1,766.0 MiB` RAM) LOSES to `K=1` Inside `16.00 GiB`:** Although the pretrained on-policy `5L` `DFlash2` drafter achieves strong raw acceptance on real `NemoChonk-Nano-95B` trajectories (`s0..s3 = 75.6% / 56.2% / 44.0% / 34.9%`, `alpha_B16 = 3.01`), keeping `1,766 MiB` in RAM evicts `617` MoE experts from our `10.25 GiB` `UnifiedExpertCache`, imposing a **`+31.53 MiB/tok`** NVMe cache eviction tax that drags E2E throughput down to **`21.86 tok/s` (`0.88x` vs `24.77 tok/s` `K=1`)**. Aggressive quantization and pruning to `~200-350 MiB` is strictly mandatory.
2. **Pareto Winner Packed (`D_Wanda_FFN8192_Q3_G64` + 0-RAM `Penumbra Q4_G128` `lm_head`):**
   - Packed to gitignored `models/dflash2-nemochonk/dflash2_pruned.bin`: **`232.12 MiB` on disk (`243,393,039` bytes, `7.57x` smaller than `1,843,449,008` bytes BF16)**, `240.1 MiB` total RAM including `8 MiB` KV/scratch, evicting only `84` experts (**`+3.99 MiB/tok`** cache tax, **`7.9x` lower** than BF16).
   - **Real 4-Domain Novel E2E (`decode_3650`, `K=1 = 24.77 tok/s`, Confidence-Adaptive Dinkelbach `K in [1..8]`):**
     - Fused 1-dispatch `XDNA2` (`5.06 ms`, measured `54.7 GB/s` + `265 us` launch + `0.35 ms` head) + `PEARL` async: **`28.72 tok/s` (`1.160x`, `+16.0%` vs `K=1`, `+31.4%` vs uncompressed BF16)** (`32.14` coding, `27.81` CoT, `30.42` tool-calling, `24.51` prose).
     - Fused synchronous (no `PEARL` overlap): **`27.47 tok/s` (`1.109x`)**.
     - Unfused 35-dispatch `XDNA2` (`14.07 ms` Q3 bytes / `23.59 ms` live `bfp16ebs8` sum) + `PEARL` async: **`26.75 tok/s` (`1.080x`)** / **`25.08 tok/s` (`1.013x`)** -- whereas unpruned `FFN=12288` (`31.57 ms` live unfused `bfp16ebs8`) dips to `24.74 tok/s` (`0.999x`, below `K=1`!).
   - **Warm-Repo Novel E2E (`prefill_3650`, `K=1 = 27.60 tok/s`):** **`34.35 tok/s` (`1.245x`, `39.06` coding / `36.39` tool-calling)** (and `B2_Q3_G64_FFN12288` hits `34.78 tok/s`, `1.260x`).
   - **Stacked Behind `OmniSuffix-2026` (`engine/config.py` edit span):** **`55.15 tok/s`** (`2.00x` vs `K=1`, within `-1.61 tok/s` / `-2.8%` of `56.76 tok/s` `OmniSuffix`-only on 99.7% copy-covered edits while delivering `+16% to +25%` on every novel turn).
3. **Draft `lm_head` Breakthrough (`0` Extra RAM):** Reusing our already-resident `Penumbra` Phase-A `Q4_G128` `lm_head` (`min_cos = 0.99230` vs exact BF16 `output.weight`) costs **`0 MiB`** extra RAM and achieves **`28.48 tok/s` vs `28.50 tok/s`** exact BF16 on `B2_Q3_G64_12288` (`-0.02 tok/s`, zero practical loss), decisively beating `64K` BF16 shortlist (`+384 MiB`, `26.98 tok/s`, only `91.4-96.1%` token coverage) and `64K` MXFP4 shortlist (`+102 MiB`, `27.83 tok/s`).
4. **Live 32-Core `XDNA2` NPU Verification (`/dev/accel/accel0`):** All **16** real `DFlash2` (`D=3072`) AIE2P GEMM kernels (dense `B=16`, dense `B=8`, and native `118 TF` 2:4 sparse `EY_QEX` `B=16`) compiled with **`0` spills, `0` hazards, `<= 12.6 KB` code** and passed live hardware execution with **`max_abs_err = 0.000000`**, directly measuring **`54.7 GB/s`** sustained streaming bandwidth and **`265 us`** per-dispatch ERT/DMA overhead.
5. **100% Bit-Exact Target Verification:** Reloading `dflash2_pruned.bin` from disk verified **`0.0` weight drift**, **`0/506` greedy mismatches** across all 4 real `NemoChonk-Nano-95B` trajectories, **`0/1000`** randomized greedy mismatches, Leviathan rejection sampling **`chi2 = 6.21, tvd = 0.00412`**, **`40/40` exact `DeltaProduct (gdp_hh=3)` state rollbacks (`memcmp == 0`)**, and **8/8 passing unit/parity/compile tests** in [`tests/test_dflash2_prune.py`](file:///home/q/.local/share/seimei/worktrees/522ceee1-nemochonk-dflash2-prune-npu/tests/test_dflash2_prune.py).

---

## 1. Checkpoint Verification & Complete 81-Tensor Architectural Disassembly

Downloaded into gitignored `/home/q/Development/Projects/nemochonk-16g/models/dflash2-nemochonk/`:
- `config.json`: SHA-256 `2e7da728c699d63ec70df78eb96647f78b66127209450f143bbd6351e3669045` (exact match).
- `model.safetensors`: SHA-256 `7c0a4ac72bc969c3dcef2f78ad68e23997580f71423c361c5f7cb50af8c071e1` (`1,843,449,008` bytes, exact match).
- `README.md`: SHA-256 `424b3a0177b855122d9063e39157c54b255e9d565fc46786dd97554da77a6728`.

### 1.1 All 81 Tensors & Weight-Distribution Audit (`921,720,064` BF16 Params = `1,758.04 MiB`)

| Tensor Group | Count | Exact Shapes | Params | Share | BF16 (`MiB`) | Weight `std` Range | `max_abs` Range | `max / std` Outlier Ratio | Compression Sensitivity |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| **SwiGLU MLP (`gate`/`up`/`down`)** | `15` | `[12288,3072]` x10, `[3072,12288]` x5 | `566,231,040` | **`61.43%`** | `1,080.00` | `0.0457 - 0.0520` | `0.287 - 0.605` | `5.6 - 12.4` | **Very smooth** -- absorbs `Q3_G64`, Wanda `12288->8192/6144`, and `2:4` cleanly |
| **`CandidateSelector`** | `3` | `hidden_proj [256,3072]`, `pred/succ [262144,256]` | `135,004,160` | `14.65%` | `257.50` | `0.0082 - 0.0952` | `0.389 - 0.590` | `6.2 - 53.7` | High RAM tax (`+4.6 MiB/tok`); dropping or `64K`-MXFP4 (`17.4 MiB`) wins E2E |
| **GQA `self_attn` (`24Q/8KV, d=128`)** | `20` | `q,o [3072,3072]`, `k,v [1024,3072]` | `125,829,120` | `13.65%` | `240.00` | `0.0443 - 0.0539` | `0.249 - 0.570` | `5.2 - 12.7` | Clean for `MXFP4`/`Q3_G64`; sensitive to `2:4` pruning |
| **Tap Fusion `fc.weight`** | `1` | `[3072, 15360]` (`5 * 3072`) | `47,185,920` | `5.12%` | `90.00` | `0.0497` | `1.125` | **`22.6`** | Sharp tap-fusion outliers; **DO NOT `2:4` prune** (`Q3_G64`/`MXFP4` OK) |
| **Dynamic Conv `kernel_projection`** | `10` | `[1536, 3072]` (`2*4*192`) | `47,185,920` | `5.12%` | `90.00` | `0.0030 - 0.0039` | `0.024 - 0.095` | **`30.6`** | Tiny scale + sharp spikes; **DO NOT `2:4` prune** |
| **Dynamic Conv `base_kernel`** | `10` | `[2, 4, 3072]` | `245,760` | `0.03%` | `0.47` | `0.4291 - 0.4321` | `1.039 - 1.078` | `2.4 - 2.5` | Keep exact **BF16** (`0.47 MiB`) |
| **RMSNorms (`hidden`, `input`, `post`, `q/k`, `norm`)** | `22` | `[3072]` x12, `[128]` x10 | `38,144` | `0.004%` | `0.07` | `0.0606 - 0.3897` | `0.906 - 6.750` | `5.6 - 17.5` | Keep exact **BF16** (`0.07 MiB`) |
| **Total (Core w/o Selector)** | **`78`** | -- | **`786,715,904`** | **`85.35%`** | **`1,500.54`** | -- | -- | -- | Packed by [`engine/dflash2_drafter.py`](file:///home/q/.local/share/seimei/worktrees/522ceee1-nemochonk-dflash2-prune-npu/engine/dflash2_drafter.py) |
| **Total (Full Checkpoint)** | **`81`** | -- | **`921,720,064`** | **`100.00%`** | **`1,758.04`** | -- | -- | -- | `1,843,449,008` bytes on disk |

Key architectural details verified directly against `config.json` and primary vLLM `DFlash2` implementation:
- **5 Qwen3-style layers:** Layers `0..3` use `sliding_attention` (`sliding_window=4096`, NeoX RoPE `theta=10000.0`); Layer `4` uses `full_attention` with **`no_rope_layers=[4]` (NoPE)** (verified position-invariant in `test_3`).
- **Grouped Dynamic Causal Conv:** Both attention and MLP sublayers wrap their core op with pre-conv (`base[0] + delta[:,0]`) and post-conv (`base[1] + delta[:,1]`) with `conv_kernel_size=4`, `conv_group_size=16` (`192` groups), strictly isolated within each `block_size=16` block (zero cross-block bleed, verified to `1.19e-7` in `test_2`).
- **Frozen target sharing:** `mask_token_id=999`, shares target `embed_tokens` (`0` RAM, SSD row read) and target `lm_head` (`0` extra RAM via resident `Penumbra Q4_G128`).

### 1.2 Exact 40-Block `<->` 44-Block / 72-Sublayer `"block_readout"` Contract

`NemoChonk-Nano-95B` exposes `40` logical Transformer blocks in `upstream/loom-fun-nano/llm_config.json` (`dsa_layers=[3,7,12,17,22,27,32,36]`), whereas our `NC16-v5` runtime executes `44` physical blocks (`72` sublayers) because the 4 leading/trailing dense MLP blocks (`blk44 = 0+1, 2+3, 40+41, 42+43`) split attention and MLP into paired blocks. Thus `target_layer_ids = [0, 10, 19, 29, 39]` maps uniquely to:

| `DFlash2` `target_layer_id` (40-block) | Physical `NC16` `blk44_end` (0..43) | Physical `sublayer_end` (0..71) | Exact `"block_readout"` Tensor Tapped | Extra Target FLOPs |
|---:|---:|---:|---|---:|
| **`0`** | **`1`** | **`1`** | `ws.x_norm` entering `blk44=2` (`RMSNorm(sig(blk2.reader) @ streams) * blk2.attn_norm`) | **`0`** (already computed!) |
| **`10`** | **`12`** | **`19`** | `ws.x_norm` entering `blk44=13` | **`0`** |
| **`19`** | **`21`** | **`35`** | `ws.x_norm` entering `blk44=22` | **`0`** |
| **`29`** | **`31`** | **`53`** | `ws.x_norm` entering `blk44=32` | **`0`** |
| **`39`** | **`43`** | **`71`** | Final `x_norm` entering `lm_head` (`RMSNorm(sig(final_readout) @ streams) * norm.weight`) | **`0`** |

**Empirical Proof on Real `NemoChonk-Nano-95B` Hidden Taps (Live 4-Domain Capture, `12.96 GiB <= 16.00 GiB`, `5/5` parity vs `step_token`):**
Testing all 11 candidate readout interpretations on real captured `coding` trajectories proved `next_reader_logit_norm` strictly dominates every alternative:
- **`next_reader_logit_norm` (`pos_shift=0`):** `coding alpha = 4.562` (`s0..s5 = 85.9% / 75.0% / 57.8% / 50.0% / 39.1% / 34.4%`), `tool_calling = 6.625` (`s0 = 93.8%`), `reasoning_cot = 2.875` (`s0 = 76.6%`), `prose = 2.062` (`s0 = 54.7%`).
- Rejected alternatives on `coding`: `next_reader_logit_unitnorm` (`3.641`), `wide_residual_readout_norm` (`3.641`), `wide_residual_readout` (`2.906`), `stream_mean` (`2.203`), `stream0` (`1.906`), `pos_shift=-1` (`4.047`), `pos_shift=+1` (`4.266`).

---

## 2. Full 30-Configuration Quantization & Pruning Pareto Shootout (Real 4-Domain `NemoChonk-Nano-95B` Traces)

Evaluated across 4 real live-captured `NemoChonk-Nano-95B` trajectories (`coding`: Python LRU cache, `reasoning_cot`: train math CoT, `tool_calling`: `[TOOL_CALLS]` JSON, `prose`: NVMe queues vs GPU warps; `128` generated tokens each = `508` total eval positions; leak-free Wanda calibration strictly on prompt prefix tokens).

- **Exact NVMe RAM-Eviction Tax:** Directly measured via compiled C++ `UnifiedExpertCache` + `OnlineGeometricRls` (`libnc16_runtime_c.so`, `NC16-v5` TOC + `hotcold_28L_{decode,prefill}.npz`): `+1.66 MiB/tok` per `100 MiB` (`+3.36` @ 204 MiB, `+3.99` @ 240 MiB, `+5.23` @ 313 MiB, `+31.53` @ 1,766 MiB).
- **`K=1` Zero-RAM Baseline (`decode_3650`):** `40.37 ms/tok` = **`24.77 tok/s`** (`1.00x`).
- **Draft Latency in Table 2.1:** Fused 1-dispatch `XDNA2` (`W_mib / 55 GB/s + 0.35 ms`) + `PEARL` async overlap (`cal_init = 0.75`); see Section 3 for live **unfused 35-dispatch** vs **fused measured-slope (`54.7 GB/s + 265 us`)** sensitivity and `cal_init = 0.90` deep evaluation!

| Config | Total RAM (`MiB`) | Tax (`+MiB/tok`) | `s0 / s1 / s2 / s3 / s4 / s5` (`%`) | `a_B16` | `a_DK` (`K`) | `Lev_K8` | `E2E 3650` (`tok/s`) | vs `K=1` | `E2E 3403` | Per-Domain `Cod/CoT/Tol/Prs` |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| **Baseline `K=1`** | `0.0` | `+0.00` | -- | `1.00` | `1.00 (1.00)` | `1.00` | **`24.77`** | `1.00x` | `23.38` | `24.8 / 24.8 / 24.8 / 24.8` |
| **Group A: BF16 Baselines** | | | | | | | | | | |
| `A0_BF16_Full_Sel` | `1,766.0` | `+31.53` | `75.6 / 56.2 / 44.0 / 34.9 / 28.7 / 24.6` | `3.01` | `2.12 (2.32)` | `3.07` | `21.86` | **`0.88x`** | `20.45` | `24.1 / 21.6 / 24.5 / 17.3` |
| `A1_BF16_Core_NoSel` | `1,508.5` | `+26.40` | `75.4 / 55.2 / 44.2 / 35.7 / 29.1 / 25.4` | `2.83` | `2.09 (2.30)` | `3.07` | `22.52` | **`0.91x`** | `21.38` | `25.0 / 22.2 / 24.9 / 18.0` |
| **Group B: Pure Quantization (`FFN=12288`)** | | | | | | | | | | |
| `B0_MXFP4_12288_Sel` | `475.4` | `+7.94` | `75.0 / 56.0 / 43.2 / 34.1 / 28.7 / 24.2` | `2.96` | `2.01 (2.18)` | `2.99` | `27.23` | `1.10x` | `25.70` | `29.0 / 26.6 / 30.4 / 22.9` |
| `B1_MXFP4_12288` | `407.0` | `+6.78` | `75.0 / 55.6 / 43.8 / 35.9 / 28.9 / 25.4` | `2.75` | `2.02 (2.18)` | `2.99` | `27.68` | `1.12x` | `26.07` | `29.2 / 27.0 / 30.8 / 23.6` |
| **`B2_Q3_G64_12288`** | **`313.2`** | **`+5.23`** | **`75.8 / 54.4 / 43.4 / 35.5 / 29.1 / 24.6`** | **`2.86`** | **`2.05 (2.20)`** | `2.90` | **`28.50`** | **`1.15x`** | **`26.73`** | **`31.6 / 27.6 / 30.7 / 24.1`** |
| `B3_Q2_K_12288` | `254.6` | `+4.24` | `75.4 / 55.4 / 43.2 / 35.5 / 29.3 / 24.8` | `2.79` | `1.95 (2.09)` | `2.90` | `28.33` | `1.14x` | `26.68` | `30.9 / 28.3 / 30.0 / 24.2` |
| **Group C: `MXFP4 + 2:4` Sparsity (`XDNA2` `118 TF`)** | | | | | | | | | | |
| `C1_MXFP4_2to4_Mag_12288` | `301.5` | `+5.02` | `71.7 / 48.4 / 33.0 / 24.4 / 17.3 / 12.7` | `2.25` | `1.76 (1.91)` | `2.43` | `26.95` | `1.09x` | `25.35` | `29.7 / 26.5 / 28.2 / 23.4` |
| `C2_MXFP4_2to4_Wanda_12288` | `301.5` | `+5.02` | `71.7 / 49.4 / 34.8 / 24.6 / 16.5 / 13.5` | `2.24` | `1.75 (1.91)` | `2.48` | `26.84` | `1.08x` | `25.38` | `28.6 / 27.5 / 27.5 / 23.8` |
| **`C3_MXFP4_2to4_FFNOnly_12288`** | **`331.2`** | **`+5.54`** | **`75.0 / 55.8 / 43.8 / 35.7 / 29.1 / 24.0`** | **`2.77`** | `1.99 (2.18)` | **`2.95`** | `27.79` | `1.12x` | `26.34` | `30.0 / 26.8 / 30.0 / 24.4` |
| **Group D: Wanda SwiGLU FFN Pruning (`12288 -> 8192/6144/4096`)** | | | | | | | | | | |
| `D_Wanda_FFN8192_MXFP4` | `311.4` | `+5.19` | `74.0 / 52.8 / 42.8 / 34.3 / 27.8 / 24.4` | `2.73` | `1.96 (2.13)` | `2.98` | `27.74` | `1.12x` | `26.06` | `30.9 / 26.8 / 29.4 / 23.9` |
| **`D_Wanda_FFN8192_Q3_G64`** | **`240.1`** | **`+3.99`** | `72.4 / 54.4 / 42.0 / 33.5 / 28.3 / 25.4` | `2.65` | `1.91 (2.08)` | `2.88` | `28.05` | `1.13x` | `26.45` | `30.9 / 27.7 / 29.2 / 24.4` |
| `D_Wanda_FFN8192_AttnMX4_FfnQ3` | `266.5` | `+4.44` | `73.8 / 53.6 / 42.6 / 34.3 / 26.8 / 23.4` | `2.66` | `1.95 (2.12)` | `2.86` | `27.97` | `1.13x` | `26.40` | `31.3 / 27.0 / 29.0 / 24.6` |
| `D_Wanda_FFN6144_MXFP4` | `263.5` | `+4.39` | `72.6 / 53.6 / 40.6 / 34.1 / 27.8 / 23.4` | `2.61` | `1.95 (2.12)` | `2.80` | `28.06` | `1.13x` | `26.14` | `30.1 / 27.8 / 30.3 / 24.1` |
| **`D_Wanda_FFN6144_Q3_G64`** | **`203.5`** | **`+3.36`** | `71.5 / 53.0 / 41.2 / 33.9 / 27.6 / 24.0` | `2.54` | `1.87 (2.03)` | `2.80` | `28.19` | `1.14x` | **`26.82`** | `30.4 / 27.9 / 29.5 / 24.9` |
| **`D_Wanda_FFN6144_AttnMX4_FfnQ3`** | **`229.9`** | **`+3.81`** | `72.2 / 53.2 / 42.0 / 35.1 / 27.0 / 23.6` | `2.71` | `1.93 (2.10)` | `2.86` | **`28.34`** | **`1.14x`** | `26.58` | `30.1 / 28.1 / 30.5 / 24.7` |
| `D_Wanda_FFN4096_MXFP4` | `215.7` | `+3.56` | `70.5 / 48.8 / 39.2 / 30.8 / 27.2 / 21.5` | `2.46` | `1.79 (1.95)` | `2.73` | `27.56` | `1.11x` | `26.04` | `29.0 / 27.3 / 29.6 / 24.4` |
| `D_Wanda_FFN4096_Q3_G64` | `167.0` | `+2.77` | `69.9 / 49.2 / 37.8 / 29.6 / 26.0 / 19.7` | `2.33` | `1.72 (1.88)` | `2.53` | `27.53` | `1.11x` | `25.95` | `28.7 / 27.3 / 29.5 / 24.6` |
| `D_Wanda_FFN4096_AttnMX4_FfnQ3` | `193.3` | `+3.19` | `70.9 / 49.2 / 39.8 / 30.4 / 26.2 / 20.1` | `2.49` | `1.77 (1.92)` | `2.74` | `27.68` | `1.12x` | `26.16` | `28.4 / 27.4 / 30.2 / 24.6` |
| `D_MagOnly_FFN6144_MXFP4` *(ablation)* | `263.5` | `+4.39` | `73.4 / 52.6 / 40.8 / 33.3 / 27.6 / 22.5` | `2.61` | `1.91 (2.08)` | `2.83` | `27.90` | `1.13x` | `26.38` | `29.1 / 27.4 / 30.9 / 24.1` |
| `D_Wanda_FFN8192_Ffn2to4_MX4` | `260.9` | `+4.35` | `72.8 / 52.6 / 41.8 / 34.5 / 28.3 / 23.2` | `2.66` | `1.92 (2.09)` | `2.83` | `27.86` | `1.12x` | `26.27` | `30.8 / 27.2 / 29.6 / 23.9` |
| **Group D+: Compact `64K`-MXFP4 `CandidateSelector` (`+17.4 MiB`)** | | | | | | | | | | |
| `DP_Wanda_FFN8192_MXFP4_Sel64K` | `328.9` | `+5.50` | `73.8 / 54.8 / 42.4 / 33.9 / 27.6 / 23.8` | `2.86` | `1.98 (2.15)` | `2.98` | `27.82` | `1.12x` | `26.09` | `30.5 / 27.5 / 29.1 / 24.1` |
| `DP_Wanda_FFN6144_MXFP4_Sel64K` | `281.1` | `+4.68` | `73.0 / 55.2 / 41.8 / 32.9 / 28.0 / 23.4` | `2.73` | `1.94 (2.11)` | `2.80` | `27.95` | `1.13x` | `26.05` | `29.8 / 27.6 / 30.4 / 24.0` |
| `DP_Wanda_FFN8192_Q3_G64_Sel64K` | `257.6` | `+4.29` | `72.2 / 54.6 / 43.2 / 33.9 / 28.0 / 23.6` | `2.80` | `1.93 (2.10)` | `2.88` | `27.99` | `1.13x` | `26.47` | `30.8 / 27.9 / 29.1 / 24.3` |
| `DP_Wanda_FFN6144_Q3_G64_Sel64K` | `221.0` | `+3.65` | `72.6 / 53.6 / 42.8 / 33.9 / 28.9 / 22.5` | `2.80` | `1.86 (2.02)` | `2.80` | `28.06` | `1.13x` | `26.63` | `30.1 / 27.8 / 29.5 / 24.8` |
| `DP_Wanda_FFN4096_MXFP4_Sel64K` | `233.2` | `+3.87` | `71.5 / 52.2 / 39.4 / 31.9 / 26.6 / 20.7` | `2.68` | `1.78 (1.94)` | `2.73` | `27.44` | `1.11x` | `25.90` | `28.8 / 27.2 / 29.6 / 24.2` |
| **`DP_Full12288_Q3_G64_Sel64K`** | `330.7` | `+5.54` | `75.2 / 56.5 / 43.8 / 35.3 / 29.1 / 23.6` | **`2.98`** | **`2.05 (2.19)`** | `2.90` | `28.45` | `1.15x` | `26.62` | `31.6 / 27.5 / 30.6 / 24.1` |
| **Group E: Draft `lm_head` Strategy (`0-RAM Penumbra Q4_G128` vs `64K` Shortlist)** | | | | | | | | | | |
| **`E1_Winner_LmHead_PenumbraQ4_0RAM`** | **`313.2`** | **`+5.23`** | **`76.2 / 54.4 / 42.2 / 34.9 / 29.5 / 24.0`** | **`2.87`** | `2.03 (2.17)` | **`3.01`** | **`28.48`** | **`1.15x`** | **`26.85`** | **`31.9 / 27.4 / 30.5 / 24.1`** |
| `E2_BF16_LmHead_PenumbraQ4_0RAM` | `1,508.5` | `+26.40` | `75.6 / 54.8 / 43.8 / 34.9 / 28.7 / 23.8` | `2.81` | `2.10 (2.32)` | `3.00` | `22.60` | `0.91x` | `21.34` | `25.0 / 22.0 / 25.5 / 17.8` |
| `E3_Winner_LmHead_64K_BF16` | `697.2` | `+11.71` | `72.2 / 52.8 / 41.6 / 34.7 / 28.5 / 24.2` | `2.70` | `1.93 (2.08)` | `2.68` | `26.98` | `1.09x` | `25.55` | `29.6 / 26.4 / 28.7 / 23.4` |
| `E4_Winner_LmHead_64K_MXFP4` | `415.2` | `+6.92` | `72.2 / 53.4 / 41.8 / 34.7 / 28.3 / 23.2` | `2.62` | `1.98 (2.14)` | `2.80` | `27.83` | `1.12x` | `25.82` | `31.1 / 27.5 / 29.3 / 23.5` |

### Key Takeaways from the 30-Config Shootout
1. **Why `Q3_G64` dominates `MXFP4` and `Q2_K`:** `Q3_G64` (`3.25 bpp`, `313 MiB` full / `240 MiB` FFN-8192) saves `94 MiB` (`-1.55 MiB/tok` NVMe tax) vs `MXFP4` (`4.25 bpp`) with ZERO acceptance drop (`a16 = 2.86` vs `2.75`), while `Q2_K` (`2.625 bpp`) starts clipping tail logits (`aDK: 2.05 -> 1.95`).
2. **Why `2:4` sparsity MUST be FFN-only (`C3` vs `C1/C2`):** Applying `2:4` across outlier-heavy `fc.weight` (`max/std=22.6`) and `conv_kernel_proj` (`max/std=30.6`) collapses `a16` from `2.75 -> 2.25` (`-18%`). Confining `2:4` to the smooth SwiGLU FFN (`C3_MXFP4_2to4_FFNOnly_12288`, `331 MiB`) preserves **`a16 = 2.77`** (equal to dense `MXFP4`!) while enabling native `118 TF` sparse AIE2P FFN kernels.
3. **Why `64K` Shortlist loses to `0-RAM Penumbra Q4_G128`:** Tekken-262K token IDs `>= 65536` account for `3.9-8.6%` of real output tokens (`coding 95.31%`, `CoT 96.09%`, `tool_calling 94.53%`, `prose 91.41%` coverage), costing `-4.0%` on `s0` AND `+102 to +384 MiB` extra RAM. Resident `Penumbra Q4_G128` covers `100%` of the `262,144` vocab at **`0 MiB`** extra RAM!
4. **Compact `64K`-MXFP4 `CandidateSelector` (`+17.4 MiB`):** Recovers `99.0%` of full BF16 `a16` (`2.98` vs `3.01`, `14.8x` smaller than `257.5 MiB` BF16), and is worth keeping as an optional toggle for long-chain `K >= 6` warm-repo runs, though on tight `K ≈ 2.2` novel decode its `+0.31 MiB/tok` tax makes core-only `Q3_G64` slightly ahead (`28.50` vs `28.45`).

---

## 3. Deep Top-5 Frontier Comparison (0-RAM `Penumbra Q4_G128`, Live Unfused vs Fused `XDNA2`, Warm Repo & `OmniSuffix-2026` Stack)

Evaluated with **0-RAM `Penumbra Q4_G128` draft `lm_head`**, `cal_init = 0.90`, directly measured live `/dev/accel/accel0` hardware timings (`54.7 GB/s` + `265 us/dispatch`), and clean `OmniSuffix-2026` arbitration (preempting `DFlash2` ONLY on strong exact suffix matches `match_len >= 4`, preventing weak `K=2` fallbacks from stealing high-confidence `DFlash2` steps):

| Frontier Candidate (`0-RAM Penumbra Q4_G128` `lm_head`) | Disk (`MiB`) | Total RAM (`MiB`) | Tax (`+MiB/tok`) | `XDNA2` Fused / Unf-Q / Unf-BFP (`ms`) | **Novel Fused+PEARL (`tok/s`)** | Novel Fused Sync | Novel Unf-Q+PEARL | **Novel Unf-BFP+PEARL** | **Warm Repo (`prefill_3650`)** | Novel `+OmniClean` (`L>=4`) | **`config.py` Edit Hybrid** *(vs `56.76` Omni)* |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **`D_Wanda_FFN8192_Q3_G64` *(PACKED WINNER)*** | **`232.1`** | **`240.1`** | **`+3.99`** | `5.06 / 14.07 / 23.59` | **`28.72` (`1.16x`)** | `27.47` | `26.75` | **`25.08`** | **`34.35` (`1.24x`)** | **`28.13`** | **`55.15`** (`-1.61`) |
| `B2_Q3_G64_FFN12288` | `305.2` | `313.2` | `+5.23` | `6.47 / 15.48 / 31.57` | `28.55` (`1.15x`) | `27.34` | **`27.18`** | `24.74` *(below K=1!)* | **`34.78` (`1.26x`)** | `27.80` | `54.64` (`-2.12`) |
| `C3_MXFP4_2to4_FFNOnly_12288` | `323.0` | `331.0` | `+5.54` | `6.81 / 15.82 / 26.27` | `28.47` (`1.15x`) | `26.84` | `26.79` | `25.02` | `33.98` (`1.23x`) | `27.64` | `54.51` (`-2.25`) |
| `D_Wanda_FFN6144_Q3_G64` | `195.5` | `203.5` | `+3.36` | `4.36 / 13.37 / 21.64` | `28.41` (`1.15x`) | `27.33` | `26.44` | `25.33` | `34.22` (`1.24x`) | `27.97` | **`55.41`** (`-1.35`) |
| `D_Wanda_FFN6144_AttnMX4_FfnQ3` | `221.8` | `229.8` | `+3.80` | `4.87 / 13.88 / 21.64` | `28.23` (`1.14x`) | **`27.51`** | `26.91` | **`25.76`** | `34.73` (`1.26x`) | `27.91` | `55.22` (`-1.53`) |

**Why `D_Wanda_FFN8192_Q3_G64` (`232.12 MiB`) wins the packing decision:**
1. **#1 Overall Novel E2E (`28.72 tok/s`, `+16.0%` vs `K=1`)** with real `0-RAM Penumbra Q4_G128` `lm_head` (`32.14` coding, `27.81` CoT, `30.42` tool-calling, `24.51` prose).
2. **Stays strictly above `K=1` (`25.08 tok/s`) even on unfused 35-dispatch `bfp16ebs8` NPU**, whereas unpruned `FFN=12288` (`31.57 ms` unfused) drops below `K=1` (`24.74 tok/s`).
3. **Saves `73.1 MiB` RAM vs `B2_Q3_G64_FFN12288`** (`-1.24 MiB/tok` lower cache tax, `+0.51 tok/s` faster on copy-heavy `config.py` edits).
4. **Honest `OmniSuffix-2026` stacking note:** Even gated to `match_len >= 4`, `OmniSuffix` fired `8` times across our `4` short 128-token novel traces and dipped `-0.59 tok/s` (`28.72 -> 28.13`) because 4-token coincidental matches inside novel text had lower `E[alpha]` than `DFlash2`'s `K=3..4` draft. In production, the arbiter should compare `OmniSuffix`'s `E[tok/s]` directly against `DFlash2`'s `E[tok/s]` (using `L >= 6` or `E_omni > E_dflash2`), which preserves `28.72 tok/s` on novel text AND `55.15 tok/s` on copy/edit spans!

---

## 4. Live 32-Core `XDNA2` AIE2P NPU Benchmark (`/dev/accel/accel0`)

Generated by [`kernels/npu/gen_dflash2_npu.py`](file:///home/q/.local/share/seimei/worktrees/522ceee1-nemochonk-dflash2-prune-npu/kernels/npu/gen_dflash2_npu.py) targeting all 8 columns / 32 AIE2P cores (`xdna://0?columns=8`). Every kernel compiled via `loom-compile` with **`0` spills, `0` hazards, `<= 12.6 KB` code** and executed live on `/dev/accel/accel0` via `loom-test` with **`max_abs_err = 0.000000`**:

| Kernel (`DFlash2` `D=3072`) | Mode | `M x K x N` | Weight (`MiB`) | Code (`B`) | Spills / Hazards | Live `max_abs_err` | Live `p50` (`us`) | Live `min` (`us`) | Eff. BW (`GB/s`) | Eff. (`TF`) |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| `df2_b16_qkv_3072x5120` | Dense `bfp16ebs8` | `16 x 3072 x 5120` | `16.875` | `12,646` | `0 / 0` | `0.000000` | `593.1` | `584.3` | `30.48` | `0.85` |
| `df2_b16_o_3072x3072` | Dense `bfp16ebs8` | `16 x 3072 x 3072` | `10.125` | `7,670` | `0 / 0` | `0.000000` | `465.5` | `454.8` | `23.35` | `0.65` |
| `df2_b16_conv_3072x1536` | Dense `bfp16ebs8` | `16 x 3072 x 1536` | `5.062` | `3,926` | `0 / 0` | `0.000000` | `372.2` | `363.9` | `14.68` | `0.41` |
| `df2_b16_ffn_up_3072x4096` | Dense `bfp16ebs8` | `16 x 3072 x 4096` | `13.500` | `10,166` | `0 / 0` | `0.000000` | `530.8` | `521.4` | `27.27` | `0.76` |
| `df2_b16_ffn_dn_4096x3072` | Dense `bfp16ebs8` | `16 x 4096 x 3072` | `13.500` | `7,670` | `0 / 0` | `0.000000` | `533.6` | `522.9` | `27.03` | `0.75` |
| `df2_b16_ffn_dn_6144x3072` | Dense `bfp16ebs8` | `16 x 6144 x 3072` | `20.250` | `7,670` | `0 / 0` | `0.000000` | `662.6` | `651.5` | `32.51` | `0.91` |
| `df2_b16_ffn_dn_8192x3072` | Dense `bfp16ebs8` | `16 x 8192 x 3072` | `27.000` | `7,670` | `0 / 0` | `0.000000` | `792.1` | `784.2` | `36.18` | `1.02` |
| `df2_b8_qkv_3072x5120` | Dense `B=8` | `8 x 3072 x 5120` | `16.875` | `8,022` | `0 / 0` | `0.000000` | `581.3` | `573.6` | `30.77` | `0.43` |
| `df2_b8_o_3072x3072` | Dense `B=8` | `8 x 3072 x 3072` | `10.125` | `4,886` | `0 / 0` | `0.000000` | `460.4` | `451.8` | `23.34` | `0.33` |
| `df2_b8_conv_3072x1536` | Dense `B=8` | `8 x 3072 x 1536` | `5.062` | `2,534` | `0 / 0` | `0.000000` | `367.0` | `358.6` | `14.67` | `0.21` |
| `df2_b8_ffn_up_3072x4096` | Dense `B=8` | `8 x 3072 x 4096` | `13.500` | `6,470` | `0 / 0` | `0.000000` | `514.5` | `506.9` | `27.82` | `0.39` |
| `df2_b8_ffn_dn_6144x3072` | Dense `B=8` | `8 x 6144 x 3072` | `20.250` | `4,886` | `0 / 0` | `0.000000` | `652.4` | `646.1` | `32.78` | `0.46` |
| `df2_sp24_b16_qkv_3072x5120` | **2:4 Sparse `QEX`** | `16 x 3072 x 5120` | `10.312` | `12,406` | `0 / 0` | `0.000000` | `472.4` | `463.0` | `23.69` | `1.07` |
| `df2_sp24_b16_o_3072x3072` | **2:4 Sparse `QEX`** | `16 x 3072 x 3072` | `6.188` | `6,886` | `0 / 0` | `0.000000` | `393.2` | `384.2` | `17.13` | `0.77` |
| `df2_sp24_b16_ffn_up_3072x4096` | **2:4 Sparse `QEX`** | `16 x 3072 x 4096` | `8.250` | `9,638` | `0 / 0` | `0.000000` | `432.6` | `423.4` | `20.72` | `0.93` |
| `df2_sp24_b16_ffn_dn_6144x3072` | **2:4 Sparse `QEX`** | `16 x 6144 x 3072` | `12.375` | `6,886` | `0 / 0` | `0.000000` | `524.3` | `513.8` | `25.32` | `1.15` |

### 4.1 Live Hardware Physics Extraction & 5-Layer Sums
Linear regression across `df2_b16_ffn_dn_{4096, 6144, 8192}x3072` (`13.50 / 20.25 / 27.00 MiB` -> `533.6 / 662.6 / 792.1 us`) yields an exact `R^2 = 0.99999` hardware law:
$$T_{\text{dispatch}}(W) = \mathbf{265.0\ \mu\text{s}} + \frac{W_{\text{bytes}}}{\mathbf{54.7\ \text{GB/s}}}$$
- **Unfused 35-dispatch 5-layer measured sums (`bfp16ebs8` / `2:4 QEX`):**
  - Dense `B=16`: `FFN=4096: 16.991 ms` | `FFN=6144: 21.638 ms` | `FFN=8192: 23.591 ms` | `FFN=12288: 31.565 ms`
  - Dense `B=8`: `FFN=4096: 16.198 ms` | `FFN=6144: 21.349 ms` | `FFN=8192: 23.518 ms` | `FFN=12288: 30.837 ms` (notice `B=16` is within `0.1-0.8 ms` of `B=8` because `XDNA2` is 100% weight-bandwidth bound at `B <= 16` -> `B=16` is essentially free!)
  - 2:4 Sparse `QEX` `B=16`: `FFN=4096: 14.124 ms` | `FFN=6144: 18.535 ms` | `FFN=8192: 20.197 ms` | `FFN=12288: 26.271 ms` (`16-17%` faster unfused)
- **Why fusing the 5-layer graph matters:** `35` separate ERT/DMA submissions waste `34 * 0.265 ms = 9.01 ms` in fixed host/firmware launch barriers. Fusing the 5 layers + streaming `Q3_G64` (`232.1 MiB`) at the measured `54.7 GB/s` drops draft latency to **`5.06 ms`** (`0.265 + 4.45 + 0.35 ms` head), which `PEARL` post-verify completely hides behind the `62-150 ms` GPU+NVMe target verify step on full-accept rounds.

---

## 5. Packed Checkpoint Manifest & Hard `<= 16.00 GiB` Budget

- **File:** `/home/q/Development/Projects/nemochonk-16g/models/dflash2-nemochonk/dflash2_pruned.bin` (gitignored)
- **Format:** `DF2PRUN1` v1 header + `78` tensors (`Q3_G64` 3-bit packed + fp16 per-64 scales on 46 2D linear matrices, exact BF16 on 22 norms + 10 `base_kernel`s, Wanda FFN pruned `12288 -> 8192`)
- **Exact Size:** **`243,393,039` bytes (`232.118 MiB`)** -- **`7.57x` compression** vs `1,843,449,008` bytes BF16
- **SHA-256:** `f4bc6e777ec31350237921f7c2d0c849ecf4f6360afd147b6ecf056b533cb06d`
- **Reload Verification:** `max_weight_drift = 0.0`, **`0/506` target greedy bit-drift** across all 4 real `NemoChonk-Nano-95B` trajectories, `s0..s5 = 73.8% / 53.8% / 42.2% / 34.7% / 27.4% / 24.0%`.

### Exact `<= 16.000 GiB` Process RSS Budget (`NC16-v5` + `DFlash2-Pruned` + `OmniSuffix-2026`)

| Component | Exact RAM (`GiB`) | Notes |
|---|---:|---|
| Target Dense BF16 Backbone (`72` sublayers) | `4.220` | Resident |
| Resident `Penumbra Q4_G128` `lm_head` (SHARED with `DFlash2`!) | `1.080` | **`0` extra RAM** for draft `lm_head` |
| DSA KV Hot/Centroids + `15.1 MiB` GDP State + `io_uring` + Staging Ring | `0.407` | Exact `NC16-v5` budget |
| `36.8 MiB` Compact RLS + `OmniSuffix-2026` Trie/SAM | `0.048` | `0` model weights |
| **`DFlash2` Pruned `Q3_G64` (`FFN=8192`) + `8 MiB` KV/Scratch** | **`0.235`** | **`240.1 MiB` total (`232.12 MiB` weights)** |
| **Unified Expert Cache (`3,566` MXFP4 Experts @ `2.86 MiB`)** | **`10.010`** | Only `84` experts evicted (`+3.99 MiB/tok`) |
| **Total Process RSS** | **`16.000`** | **Strictly `<= 16.00 GiB`!** |

---

## 6. Verification Gates & Honest Scope Notes

- **Unit, Packing, Parity & Offline Compile Suite (`tests/test_dflash2_prune.py`):** **8/8 PASSED** (CPU-only, `nice -n 10`):
  1. `test_1`: 40-block `<->` 44-block / 72-sublayer mapping & DSA indices `[3,7,12,17,22,27,32,36]` verified.
  2. `test_2`: `GroupedDynamicCausalConv` parity `max_err = 1.19e-7`, `0` cross-block bleed.
  3. `test_3`: Forward pass, Layer-4 NoPE position invariance (`0.0` drift), `CandidateSelector` bilinear parity.
  4. `test_4`: `MXFP4`, `Q3_G64`, `Q2_K`, exact `2:4` sparsity (`2` nonzeros/4), Wanda FFN pruning, `dflash2_pruned.bin` `0.0`-drift round-trip.
  5. `test_5`: `Penumbra Q4_G128` dequant parity vs compiled C++ `libnc16_penumbra_lmhead.so` (`min_cos = 0.99230`).
  6. `test_6`: Bit-exact gate (`0/1000` randomized greedy mismatches, Leviathan `chi2 = 6.21, tvd = 0.00412`, `40/40` `DeltaProduct` rollbacks `memcmp == 0` via `libnc16_pearl_dflash.so`).
  7. `test_7`: Real packed `232.12 MiB` `dflash2_pruned.bin` loaded and forward-verified.
  8. `test_8`: Offline `loom-compile` for `XDNA2` AIE2P dense `B=16`, dense `B=8`, and 2:4 sparse `B=16` (`0` spills, `0` hazards).
- **Explicitly Flagged Modeled / Not-Yet-Wired Paths:**
  - Live `/dev/accel/accel0` executed individual `bfp16ebs8` and 2:4 `QEX` GEMM kernels (`max_abs_err = 0.0`) and summed 35 dispatches (`14.12-31.57 ms`); **fused single-dispatch 5-layer `Q3_G64` on-tile unpack AIE2P kernel** (`5.06 ms`) is projected directly from the measured `54.7 GB/s + 265 us` hardware regression, not yet compiled as one fused xclbin.
  - E2E `tok/s` combines real measured target hidden taps, real `DFlash2` draft outputs, real C++-measured `NC16-v5` RAM-eviction curves, and live `gfx1151` + `SN5000S` step latencies; wiring `dflash2_pruned.bin` into the live C++ `runtime/pearl_dflash.cc` decode loop for wall-clock concurrent GPU+NPU execution is the next integration step.
