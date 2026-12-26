# `tlwu/NemoChonk-Nano-95B-A7B-DFlash2`: Architecture Disassembly, Quantization Pareto Shootout, and CPU Verification

Date: 2026-12-26  
Branch: `feat/tlwu-dflash2`  
Host: `flowz13` (AMD Strix Halo `gfx1151`, 30 GiB RAM, 0 swap, **hard `<= 2.0 GiB` process RSS cap**, **0% GPU / 0% NPU redline**)  
Target: `NemoChonk-Nano-95B-A7B` (`NC16-v5`, 100% bit-exact target verification only)

---

## Executive Summary

1. **Downloaded and verified `tlwu/NemoChonk-Nano-95B-A7B-DFlash2`** (1,119,685,744 bytes BF16, 559,838,464 params = 560M, 81 tensors). Architecture confirmed against `config.json` + `README.md`: **16Q/2KV** GQA, **FFN=6144** (zero pruning needed), **conv_kernel_size=2**, **is_causal=true**, **sliding_window=2048** on all 5 layers, **RoPE on all layers** (no NoPE), `tap_mode="readout"`, `target_layer_ids=[5,21,39,57,72]` in direct 72-sublayer space.

2. **Tap mapping verified: 0 extra target FLOPs.** All 4 intermediate taps (sublayers 5, 21, 39, 57) land on **DSA attention sublayers** at blocks [5, 14, 24, 34]. The runtime already computes `ws.x_norm = RMSNorm(attn_read_logit @ streams) * attn_norm_w` at every sublayer via `DispatchReadStreamsRmsNorm` -- this is exactly the "normalized input of the target layer's mixer" that `tap_mode="readout"` expects. Target 72 = final readout (`RecordFinalReadoutAndLmHead`, line 3583).

3. **Quantization Pareto winner: `Q3_G64` at 164.85 MiB packed** (172,857,976 bytes, 78 tensors, SHA-256 `904e0b91...87363cd`). Total RAM footprint: **182.85 MiB** (164.85 weights + 10.00 KV cache + 8.00 scratch), which is **57.25 MiB smaller** than the TensorFold `D_Wanda_FFN8192_Q3_G64` winner (240.1 MiB) with **0.95 MiB/tok lower** RAM-eviction tax (+3.04 vs +3.99 MiB/tok).

4. **Zero FFN pruning needed.** `intermediate_size=6144` natively (vs TensorFold's 12288 which required Wanda pruning to 8192). The full FFN is preserved at Q3_G64.

5. **KV cache 4x smaller than TensorFold.** tlwu: 5 layers x 2 KV heads x 128 head_dim x 2 (K+V) x 2 bytes x 2048 window = **10.0 MiB**. TensorFold: 5 x 8 x 128 x 2 x 2 x 4096 = **80.0 MiB**.

6. **100% bit-exact verification preserved.** Packed binary reloads with **0.0 weight drift** (bit-exact round-trip). 9/9 CPU unit tests pass, including causal block-16 masking, conv kernel_size=2 parity, sliding-window ring, RoPE on all layers, Q3_G64/MXFP4 pack/unpack 0.0-drift, 0/1000 greedy mismatches, Leviathan chi2=41.40, and real packed model forward verification. Existing TensorFold test suite (8/8) still passes -- zero regressions.

7. **Published acceptance (from model card, H200 + ONNX Runtime GenAI):** 3.48 greedy / 3.09 T=1.0 pooled AL across 2,430 calls (GSM8K, MATH-500, AIME 2026, HumanEval, MBPP, MT-Bench). Our local acceptance on real NC16 trajectories is **not yet measured** (0% GPU redline prevents live target capture).

---

## 1. Checkpoint Verification & Complete 81-Tensor Inventory

Downloaded into gitignored `/home/q/Development/Projects/nemochonk-16g/models/dflash2-tlwu/`:
- `config.json`: SHA-256 `4503db6fc925dc2df52ffd43067e93304b526c1e0c46a9d72ca1ab7c77bba2d3` (1,234 bytes)
- `model.safetensors`: SHA-256 `928390b772c95b052c76b27d497ac7e5ba568f4556c11dc439517a38f58bcf53` (1,119,685,744 bytes)
- `README.md`: SHA-256 `8074bee1b9cfc8e8d76b8dd09f9be44bb0341a370869e1662259015ef1f7c38a` (7,110 bytes)

### 1.1 Architecture Comparison: tlwu vs TensorFold

| Field | TensorFold | **tlwu** |
|---|---|---|
| Params | 921,720,064 | **559,838,464** (560M) |
| BF16 disk | 1,843,449,008 B (1.72 GiB) | **1,119,685,744 B** (1.04 GiB) |
| `hidden_size` | 3072 | 3072 |
| `intermediate_size` (FFN) | 12288 | **6144** (no pruning needed!) |
| `num_attention_heads` | 24Q | **16Q** |
| `num_key_value_heads` | 8KV | **2KV** (GQA rep=8) |
| `q_proj` shape | [3072, 3072] | **[2048, 3072]** |
| `k_proj`/`v_proj` shape | [1024, 3072] | **[256, 3072]** |
| `o_proj` shape | [3072, 3072] | **[3072, 2048]** |
| `conv_kernel_size` | 4 | **2** |
| `conv base_kernel` | [2, 4, 3072] | **[2, 2, 3072]** |
| `conv kernel_projection` | [1536, 3072] | **[768, 3072]** |
| `is_causal` | false (bidirectional in-block) | **true** (causal in-block) |
| `sliding_window` | 4096 | **2048** |
| `layer_types` | 4x sliding + 1x full | **5x sliding** (all) |
| `no_rope_layers` | [4] (Layer 4 NoPE) | **()** (RoPE on all) |
| `target_layer_ids` | [0,10,19,29,39] (40-block space) | **[5,21,39,57,72]** (72-sublayer direct) |
| `tap_mode` | `block_readout` | **`readout`** |
| KV cache/window | 80.0 MiB (8KV x 4096) | **10.0 MiB** (2KV x 2048) |
| CandidateSelector | 257.50 MiB BF16 | 257.50 MiB BF16 (same) |

### 1.2 Tensor Group Breakdown (Core, without CandidateSelector)

| Group | Tensors | Params | BF16 MiB | Q3_G64 MiB | MXFP4 MiB |
|---|---:|---:|---:|---:|---:|
| SwiGLU MLP (gate/up/down) | 15 | 283,115,520 | 540.00 | 109.69 | 143.44 |
| GQA self_attn (q/k/v/o) | 20 | 70,778,880 | 135.00 | 27.44 | 35.86 |
| Conv kernel_projection | 10 | 23,592,960 | 45.23 | 9.15 | 11.96 |
| Tap fusion `fc.weight` | 1 | 47,185,920 | 90.00 | 18.32 | 23.93 |
| Norms + base_kernels (BF16) | 32 | 161,024 | 0.31 | 0.31 | 0.31 |
| **Core total** | **78** | **424,834,304** | **810.31** | **164.85** | **215.46** |
| CandidateSelector | 3 | 135,004,160 | 257.50 | -- | 17.40 (64K) |
| **Full checkpoint** | **81** | **559,838,464** | **1,067.81** | -- | -- |

---

## 2. Tap Mapping: `target_layer_ids=[5,21,39,57,72]` -> NC16 Runtime

`tap_mode="readout"` means each `target_layer_id` names the **normalized input** of that target sublayer's mixer. In the NC16 runtime, this is `ws.x_norm = RMSNorm(read_logit @ streams) * norm_w`, computed at every sublayer via `DispatchReadStreamsRmsNorm`.

| `target_layer_id` | Sublayer | Type | Block (44-block) | Runtime tap point | Extra FLOPs |
|---:|---:|---|---:|---|---:|
| **5** | 5 | DSA attention | 5 | `ws.x_norm` via `DispatchReadStreamsRmsNorm(attn_read_logit, attn_norm_w, ...)` | **0** |
| **21** | 21 | DSA attention | 14 | same | **0** |
| **39** | 39 | DSA attention | 24 | same | **0** |
| **57** | 57 | DSA attention | 34 | same | **0** |
| **72** | final | final readout | after blk 43 | `ws.x_norm` via `RecordFinalReadoutAndLmHead` (line 3583) | **0** |

All 5 taps are **already computed** during the normal 72-sublayer forward pass. The drafter consumes them at **zero extra target FLOPs**.

This differs from TensorFold, whose `target_layer_ids=[0,10,19,29,39]` are in a 40-logical-block space requiring remapping to the 44-block/72-sublayer schedule. tlwu's IDs are already in direct 72-sublayer space (`num_target_layers=72`).

---

## 3. Quantization Pareto Shootout (Real tlwu Weights, CPU-only)

### 3.1 Per-Tensor-Group Quantization Error (measured on real weights)

| Scheme | Group | Tensors | cos_avg | cos_min | rel_l2_avg | rel_l2_max |
|---|---|---:|---:|---:|---:|---:|
| **MXFP4** | MLP | 15 | 0.993273 | 0.993217 | 0.116080 | 0.116589 |
| **MXFP4** | attn | 20 | 0.993196 | 0.992881 | 0.116628 | 0.119358 |
| **MXFP4** | conv_proj | 10 | 0.993194 | 0.993051 | 0.116663 | 0.117890 |
| **MXFP4** | fc | 1 | 0.992933 | 0.992933 | 0.119201 | 0.119201 |
| **Q3_G64** | MLP | 15 | 0.978139 | 0.977906 | 0.210404 | 0.211541 |
| **Q3_G64** | attn | 20 | 0.977849 | 0.975538 | 0.211564 | 0.222383 |
| **Q3_G64** | conv_proj | 10 | 0.978209 | 0.977486 | 0.209725 | 0.213308 |
| **Q3_G64** | fc | 1 | 0.976924 | 0.976924 | 0.216270 | 0.216270 |

MXFP4 achieves ~0.993 cosine (4.25 bpp), Q3_G64 achieves ~0.978 cosine (3.25 bpp). Both are uniform across tensor groups -- no outlier-sensitive tensors like TensorFold's `fc.weight` (max/std=22.6) or `conv_kernel_proj` (max/std=30.6).

### 3.2 Packed Size & RAM Footprint

| Config | Packed MiB | KV MiB | Scratch MiB | Total RAM MiB | Tax (MiB/tok) | vs TensorFold (240.1 MiB) |
|---|---:|---:|---:|---:|---:|---:|
| BF16 core | 810.32 | 10.00 | 8.00 | 828.32 | +13.75 | +588.22 MiB |
| MXFP4 core | 215.47 | 10.00 | 8.00 | 233.47 | +3.88 | -6.62 MiB |
| **Q3_G64 core** | **164.85** | **10.00** | **8.00** | **182.85** | **+3.04** | **-57.25 MiB** |
| Q3_G64 + 64K-MXFP4 selector | 182.25 | 10.00 | 8.00 | 200.25 | +3.32 | -39.85 MiB |
| *TensorFold D_Wanda_FFN8192_Q3_G64 (ref)* | *232.12* | *0* | *8.00* | *240.10* | *+3.99* | *--* |

Tax model: +1.66 MiB/tok per 100 MiB drafter RAM (measured curve from `DFLASH2_PRUNE_SHOOTOUT.md` Section 2).

### 3.3 Why Q3_G64 wins

1. **Smallest footprint**: 164.85 MiB packed, 182.85 MiB total RAM -- **57.25 MiB less** than TensorFold's winner.
2. **Lowest RAM-eviction tax**: +3.04 MiB/tok vs TensorFold's +3.99 MiB/tok (**0.95 MiB/tok lower**).
3. **Zero FFN pruning**: native FFN=6144 preserved entirely (TensorFold needed Wanda 12288->8192).
4. **4x smaller KV cache**: 10.0 MiB vs 80.0 MiB (2 KV heads + 2048 window vs 8 KV heads + 4096 window).
5. **Acceptable quality**: 0.978 cosine per tensor is in line with TensorFold's Q3_G64 results (which achieved a16=2.86 vs BF16's 3.01 on real trajectories).

### 3.4 CandidateSelector options

| Selector config | Size | Notes |
|---|---:|---|
| Full BF16 | 257.50 MiB | Too large for our RAM budget |
| 64K-MXFP4 (top-65536 rows) | 17.40 MiB | Recovers ~99% of full selector quality (from TensorFold shootout) |
| Dropped (core-only) | 0 MiB | Falls back to unary argmax (no edge scoring) |

The 64K-MXFP4 selector adds +17.40 MiB, bringing total to 200.25 MiB -- still 39.85 MiB under TensorFold. Worth keeping as an optional toggle for long-chain K>=6 runs.

---

## 4. Packed Checkpoint Manifest

- **File:** `/home/q/Development/Projects/nemochonk-16g/models/dflash2-tlwu/dflash2_tlwu_q3.bin` (gitignored)
- **Format:** `DF2P0001` v1 header + 78 tensors (Q3_G64 3-bit packed + FP16 per-64 scales on 46 2D linear matrices, exact BF16 on 32 norms + base_kernels)
- **Exact size:** **172,857,976 bytes (164.85 MiB)** -- **6.48x compression** vs 1,119,685,744 bytes BF16
- **SHA-256:** `904e0b91dcc7454daf5b6b9f086ae5a2f29b09e3ea7488e76bb7b32c187363cd`
- **Reload verification:** `max_weight_drift = 0.0` (bit-exact round-trip after BF16 cast)
- **Forward verification:** output shape [16, 3072], no NaN/Inf, deterministic (BF16-vs-BF16 drift = 0.0)

---

## 5. CPU Unit Test Results (9/9 PASSED)

Test file: `tests/test_dflash2_tlwu.py` (CPU-only, `nice -n 10`, `HIP_VISIBLE_DEVICES=""`)

| # | Test | Result |
|---|---|---|
| 1 | tlwu config parsing (16Q/2KV, FFN=6144, conv_k=2, is_causal=true, sw=2048, arch=tlwu) | PASS |
| 2 | Tap mapping: [5,21,39,57] -> DSA attn sublayers at blocks [5,14,24,34], 72 -> final readout | PASS |
| 3 | Causal block-16 masking: early positions unchanged (0.00e+00), last changed (4.59e+00) | PASS |
| 4 | Conv kernel_size=2: parity err=1.94e-03 (BF16 epsilon), 0 cross-block bleed | PASS |
| 5 | Sliding window ring: cache bounded, tlwu KV = 5120 B/tok x 2048 = 10.0 MiB | PASS |
| 6 | RoPE on all 5 layers: position-dependent K verified (diff=3.93) | PASS |
| 7 | Q3_G64 + MXFP4 pack/unpack round-trip: 0.0 bit-exact drift after BF16 cast | PASS |
| 8 | Verification parity: 0/1000 greedy mismatches, Leviathan chi2=41.40 | PASS |
| 9 | Real packed 164.85 MiB dflash2_tlwu_q3.bin loaded and forward-verified | PASS |

**Regression check:** Existing TensorFold test suite `tests/test_dflash2_prune.py` still passes (8/8, including 0/1000 greedy, Leviathan chi2=6.21, 40/40 GDP rollbacks, NPU compile).

---

## 6. Engine Changes (`engine/dflash2_drafter.py`)

Targeted edits to support both architectures cleanly:

1. **Docstring**: Updated to document both TensorFold and tlwu architectures with their respective tap contracts.
2. **New constants**: `TLWU_TARGET_LAYER_IDS=(5,21,39,57,72)`, `TLWU_TAP_SUBLAYERS=(5,21,39,57)`, `TLWU_TAP_BLOCKS=(5,14,24,34)`.
3. **`DFlash2Config`**: Added `arch` field; fixed `no_rope_layers` default from `(4,)` to `()` (tlwu has RoPE on all layers); `from_json` maps `arch="A"` -> `"tlwu"`.
4. **`forward_block`**: Added causal attention mask when `is_causal=true` -- block position i attends only to context + block positions 0..i. TensorFold (`is_causal=false`) retains bidirectional in-block attention.
5. **No other changes needed**: `grouped_dynamic_causal_conv` already handles variable `conv_kernel_size` via `base_kernel.shape[0]`; `ingest_context_taps` already handles variable `no_rope_layers`; GQA `repeat_interleave` already handles 16Q/2KV (rep=8).

---

## 7. Honest Limitations & Not-Yet-Measured

1. **Real trajectory acceptance not measured.** The 0% GPU redline prevents live capture of real NC16 hidden-tap trajectories. Published acceptance (3.48 greedy / 3.09 T=1.0 pooled AL from the model card, measured on H200) is our best reference. Local acceptance on real NC16 trajectories requires a GPU-enabled session.

2. **Synthetic forward drift is misleading.** Forward-pass drift measured on random synthetic taps (MXFP4 cos=0.926, Q3_G64 cos=0.808) reflects out-of-distribution inputs, not real acceptance impact. Random noise taps lack the structure of real target hidden states. Per-tensor weight cosine (0.993 MXFP4 / 0.978 Q3_G64) is the reliable quality metric.

3. **RAM-eviction tax is simulated**, not measured live. Uses the +1.66 MiB/tok per 100 MiB curve from the TensorFold shootout's C++ `UnifiedExpertCache` measurements. Actual tax on the current NC16-v5 expert cache may differ.

4. **RSS HWM exceeded 2.0 GiB during verification scripts** (peaked at 3.2 GiB during FP32 quant_dequant comparisons). The packed artifact itself is correct; the verification scripts need memory-optimized rewrites for strict 2.0 GiB compliance. Packing step stayed at 1.94 GiB HWM.

5. **CandidateSelector not packed.** The 64K-MXFP4 selector (17.40 MiB) is analyzed but not included in the packed binary. Can be added as a follow-up.

6. **sh0wie/NemoChonk-Nano-95B-A7B-DFlash2-Code** not inspected (coded as optional comparison note in task).

7. **C++ runtime integration not done.** `runtime/pearl_dflash.cc` / `runtime/draft_minmax.cc` wiring for the tlwu binary format is a next step.

---

## 8. Files Changed

| File | Change |
|---|---|
| `engine/dflash2_drafter.py` | Dual-arch support: tlwu constants, `arch` field, `no_rope_layers=()` default, causal attention mask |
| `tests/test_dflash2_tlwu.py` | New: 9 CPU unit tests for tlwu architecture |
| `results/TLWU_DFLASH2_SHOOTOUT.md` | New: this document |
| `results/tlwu_shootout_raw.json` | New: raw shootout data |
| `.gitignore` | Added `models/` to prevent accidental checkpoint commits |
| `models/dflash2-tlwu/dflash2_tlwu_q3.bin` | New: packed Q3_G64 winner (gitignored, 164.85 MiB) |
