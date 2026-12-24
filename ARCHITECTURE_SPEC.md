# NemoChonk-Nano-95B-A7B 16 GiB Bit-Exact Engine Architecture Spec

Target host: `flowz13` (ROG Flow Z13, AMD Strix Halo `gfx1151` Radeon 8060S at 212 GB/s LPDDR5X, 8-col `XDNA2` AIE2P NPU at 55 GB/s read / 80 GB/s R/W / 54.5 TFLOPS dense / 118 TFLOPS 2:4 sparse `bfp16`, `WD PC SN5000S` NVMe at 6.24 GB/s `O_DIRECT + io_uring`, 30 GiB RAM, 0 swap, Gentoo Linux + OpenRC).

Base stack: `hrx-loom 0.3.0` (`ROCm/hrx-system` `e2c41a72` + multi-device stage / WMMA / prefill codegen patches from read-only `yet-another-halo-engine-loom-serve` reference) + `loom-fun/NemoChonk-Nano-95B-A7B-Preview-loom` kernels (cloned into `upstream/loom-fun-nano/`).
Source checkpoint (already on disk, never re-downloaded): `/home/q/Downloads/NemoChonk-Nano-95B-A7B-MXFP4/NemoChonk.2026.Nano.95BA7B.MXFP4-MiSTRAL` (58.94 GiB, 72 sublayers = 44 logical blocks: 36 GDP mixers, 8 DSA sparse attention layers, 28 shortcut-MoE layers with 512 experts and top-10 routing, 3-stream wide residual).

## 1. Hard 16 GiB Process RAM Budget (Bit-Exact, Pure K=1, Zero MTP)

Total process resident set (RSS + GPU/NPU mapped pools) is strictly capped at **16.00 GiB**. Zero drafting/MTP (`mtp_layers.0` is never loaded; Part C proved batch-verify cold-expert union scales 1.999x to 6.016x linearly on NVMe and loses to `K=1` inside 16 GiB).

| Component | Original Size | Runtime RAM | Backing / Representation |
| --- | ---: | ---: | --- |
| Dense text backbone (`attn_gdp`, `dense_shared_ffn`, `output_head`, norms/router) | 7.84 GiB | **5.20 GiB** | Unified wave64 fused GPU `tANS` on BF16 exponents (`~1.50x` lossless) |
| Active DSA KV hot window + FP8 indexer + GDP states + scratch | 1.00-4.00 GiB | **0.40 GiB** | `256 MiB` FP8 indexer + `~128 MiB` hot KV window + `~15 MiB` GDP states |
| Online geometric-hazard RLS predictor (`H16, gamma=0.50-0.70, f=0.999`) | n/a | **0.036 GiB** | `36.8 MiB` (`W_fp16` 21.00 + `G_fp16_tri` 15.77 + `xbar` 0.04 MiB) |
| Unified 28-layer expert pool (`jnt_tansRAM`) | 44.63 GiB | **10.30 GiB** | `tANS`-compressed slabs in RAM, fused wave64 GPU decode on hit |
| Optional gated activation-abliteration hook (`3-stream` residual) | n/a | **0.0004 GiB** | `400 KB` (toggleable per request, 0 perturbation when `dot(h, r) <= tau`) |
| `tok_embeddings` (`262144 x 3072` BF16) | 1.50 GiB | **0.00 GiB** | `O_DIRECT` SSD row lookup (`6,144 B` / `8 KiB` read @ 2.71 GB/s) |
| Cold FP8 DSA KV (`256K` = 1.00 GiB, `1M` = 4.00 GiB) | 1.00-4.00 GiB | **0.00 GiB** | `16-32 KiB` paged blocks on SSD, fetched by top-2048 indexer hits |
| `vision_mm` (`Pixtral` 30L ViT + projector) | 3.08 GiB | **0.00 GiB** | `~2.10 GiB` `tANS` on SSD; hot-loaded only on image turns, then freed |
| `mtp_layers.0` | 1.75 GiB | **0.00 GiB** | Not loaded (`K=1` only) |
| Runtime / HTTP / `io_uring` rings / OS headroom | n/a | **0.064 GiB** | Fixed preallocated ring buffers and host metadata |
| **TOTAL PROCESS RAM CAP** | **58.94 GiB** | **16.00 GiB** | **100% bit-exact weights and routing** |

Note on `10.30 GiB` expert pool vs `9.20 GiB` probe baseline: moving cold DSA KV to SSD frees `~0.90 GiB` and unifying dense BF16 under wave64 `tANS` frees `~0.30 GiB`, expanding the unified 28-layer `jnt_tansRAM` pool from `9.20 GiB` (`140.81 MiB/tok`, `42.26 tok/s` SSD-bound) to `10.30 GiB` (projected `~126-130 MiB/tok`, `~45-48 tok/s` SSD-bound before overlap).

## 2. Repository Layout (`/home/q/Development/Projects/nemochonk-16g/`)

```text
nemochonk-16g/
  ARCHITECTURE_SPEC.md          # This locked design spec
  STATUS.md                     # Live Phase 0-3 status, toolchain, precision numbers
  CMakeLists.txt                # Builds packer, C++ streaming provider, tests
  upstream/
    loom-fun-nano/              # Cloned metadata + 51 .loom kernels (read-only ref)
  packer/
    pack_nc16.py                # Offline bit-exact safetensors -> .nc16 packer
    tans_codec.c / tans_codec.h # Static 8-way FSE/tANS encoder/decoder (table_log=11)
    verify_pack.py              # Bit-exact roundtrip verifier (all 28L + dense)
  runtime/
    nc16_format.h               # Binary header, TOC, 4K-aligned slab descriptors
    uring_provider.cc / .h      # Composable iree_io_parameter_provider_t (O_DIRECT io_uring)
    rls_cache.cc / .h           # Unified 28L pool + 36.8 MiB online geometric-hazard RLS
    kv_ssd_pager.cc / .h        # 16-32 KiB SSD-paged FP8 DSA KV + 128-256 tok GDP checkpoints
    abliteration_hook.cc / .h   # Optional 400 KB gated residual hook (dot(h,r) <= tau -> 0)
  kernels/
    gpu/
      nc16_tans_bf16.loom       # Unified wave64 fused tANS BF16 exponent decode + GEMV/WMMA
      nc16_tans_mxfp4.loom      # Fused wave64 tANS MXFP4 + 1-bit E8M0 decode + MoE GEMV
      nc16_abliteration.loom    # Gated 3-stream residual projection hook
      nc16_event_sched.loom     # Coalesced batched expert dispatch, zero busy-spin
    npu/
      nc16_npu_bfp16_w1.loom    # 32-core AIE2P dense bfp16ebs8 w1 + ReLU^2 -> 2:4 sparse pack
      nc16_npu_sparse_w2.loom   # 32-core AIE2P 2:4 sparse bfp16ebs8 w2 (target 118 TFLOPS peak)
      nc16_npu_dense_proj.loom  # 32-core AIE2P GDP/DSA/shared linear projections
  serve/
    model.json                  # Loom deployment card (rdna://0 + xdna://0?columns=8)
    devices.json                # completion_spin_ns=0 (event-driven GFXOFF), 8-col XDNA2
    nc16_serve.py               # Thin OpenAI /v1/chat/completions + abliteration toggle wrapper
  scripts/
    verify_bfp16ebs8_prefill.py # 72-sublayer bfp16ebs8 precision harness
    bench_uring_slab.c          # Live O_DIRECT io_uring slab throughput + RSS check
  results/
    bfp16ebs8_prefill_verify.json
```

## 3. Binary Packed Format (`.nc16`, Bit-Exact, 4K-Aligned)

One contiguous file (or 2-file split: `nc16_dense.bin` + `nc16_experts.bin` + `nc16_vision.bin` + `nc16_embed.bin`) with 4096-byte `O_DIRECT` alignment on every independently fetchable slab.

1. **Global Header (4096 B):** magic `"NC16\0\0\0\1"`, model SHA-256, `n_moe_layers=28`, `n_experts=512`, `table_log=11`, offsets to Dense TOC, Expert TOC, Embed table, Vision TOC, and shared 4 KiB L1-resident `tANS` decode tables.
2. **Routed MXFP4 Experts (`39.50 GiB` total across 28 layers, `14,336` experts):**
   - **Joint dead-neuron strip:** any `w2` column `j` that is identically zero removes both `w2[:, j]` and `w1[j, :]` (bit-exact; `2.085%` unweighted mean, `16.59%` on `M00`, `7.55-9.55%` on `M01..M03`). Live neuron count `K_live <= 4096` stored in the 64-byte expert descriptor.
   - **Uniform `whole-cold-w2` layout:** `w1` and `w2` are packed contiguously per expert into a single `4K`-aligned slab (`2.40 MiB` on `M00` up to `2.88 MiB` on `M20..M27`) so each cold miss is ONE `io_uring` `O_DIRECT` read at `6.24 GB/s` (Lever 3 proved `w2` hot/cold splitting gives 0 gain because cold-hit rate is 99.97-100.00%).
   - **Canonicalized MXFP4 + 1-bit E8M0 + 8-way `tANS`:** `-0.0` canonicalized to `+0.0`; per-32-weight `E8M0` scales encoded as 1-bit stream (`{120, 121}` covers ~99%, with escape table for outliers); 4-bit nibbles encoded with 8-way interleaved `tANS` (`table_log=11`, 4 KiB LUT) partitioned into wave64-aligned chunks so 64 lanes decode in parallel with zero inter-wave sync.
3. **Dense BF16 Backbone (`7.84 GiB -> ~5.20 GiB`):**
   - BF16 weights split into `(sign_mantissa_u8[N], exponent_tans_stream)` per tile (`256 x 64` or `128 x 64` wave64 tiles).
   - Exponents (`H(exp) = 2.55-2.92 bits`) compressed with the exact same static 8-way `tANS` (`table_log=11`) engine as routed experts; sign+mantissa bytes stay raw 8-bit contiguous for direct vector loads.
4. **Zero-RAM Tables:**
   - `nc16_embed.bin`: raw `262144 x 3072` BF16 rows padded to `8192 B` (or contiguous `6144 B` read via `8 KiB` aligned `O_DIRECT` bounce buffer) -> `0 GiB` RAM.
   - `nc16_vision.bin`: Pixtral 30L ViT + projector in the same `tANS` BF16 format (`3.08 -> ~2.10 GiB`), loaded into a transient elastic pool only on image turns and released immediately via `loom_runtime_residency_group_deactivate`.

## 4. Fused GPU Kernel Plan (Unified Wave64 `tANS` + `MXFP4/BF16`, Event-Driven)

Host toolchain note: `hipcc` is not installed on `flowz13`; `hrx-loom 0.3.0` (`loom-compile`) compiles `.loom` IR directly to `gfx1151` AMDGPU ISA with zero `hipcc` dependency (with full control over wave64/wave32, LDS, VGPR budget `<= 192`, `0` scratch spills, and `--sanitizer=all`).

1. **Unified Wave64 `tANS` Decode Core (`kernels/gpu/nc16_tans_bf16.loom` & `nc16_tans_mxfp4.loom`):**
   - Each workgroup stages the 4 KiB `tANS` decode table once into LDS (`4096 B`, 0 bank conflicts).
   - 64 lanes decode 64 independent bitstreams in lockstep (register-resident state `s`, 1 LDS lookup + shift/mask per symbol) and immediately fuse the unpacked values into FMA/dot products:
     - **Dense BF16 path:** reconstruct `(exp << 7) | sign_mant` into BF16 registers and run `v_dot2_f32_bf16` / WMMA directly without writing decompressed weights back to DRAM (`~1.3x` faster than raw BF16 decode).
     - **Routed MXFP4 path (`jnt_tansRAM`):** keep experts `tANS`-compressed in the `10.30 GiB` unified RAM pool; on cache hit (or right after `io_uring` DMA completion), decode `tANS` nibbles + 1-bit `E8M0` scales in registers/LDS and fuse into the `ReLU^2` MoE GEMV (eliminating CPU decompression latency and preserving the full `1.13x` RAM capacity multiplier).
2. **Coalesced Event-Driven Decode Scheduling:**
   - **Zero busy-spin:** configure `rdna://0?completion_spin_ns=0` (event-driven blocking sync equivalent to `hipEventBlockingSync`).
   - **Zero clock capping:** never force DPM (`power_dpm_force_performance_level` stays `auto`), allowing `amdgpu` GFXOFF to race to idle between NVMe waits and tokens.
   - **Batched expert launches:** coalesce all resident hit experts for layer `L` into one persistent GPU dispatch while `io_uring` fetches the cold miss experts for layer `L` (and prefetches `L+1..L+2`), then run a second coalesced dispatch for the newly arrived cold experts.
3. **Optional `400 KB` Gated Activation-Abliteration Hook (`kernels/gpu/nc16_abliteration.loom`):**
   - Per-request boolean flag + direction table `R` (`44` blocks x `3` streams x `3072` BF16 = `~400 KB`, or selected layers).
   - Fused into `write_streams` / `read_streams`: computes `p = dot(h, r_unit)`; if `p <= tau`, writes `0` perturbation (100% bit-exact pass-through); if `p > tau`, subtracts `(p - tau) * r_unit`.

## 5. Composable C++ `io_uring` + Online RLS Engine Plan

Integrates cleanly into `hrx-loom 0.3.0` via `iree_io_parameter_provider_t` (`runtime/src/iree/io/parameter_provider.h`) + `loom_runtime_parameter_sources_t` (`loom/src/loom/runtime/parameter/sources.h`) + C++ host module imports (`-DLOOM_IMPORT_CXX=ON`).

1. **Unified 28-Layer Pool (`10.30 GiB`):**
   - Single global slab allocator (`~3,700-4,000` variable-size 4K-aligned compressed expert slots across all 28 layers, `0%` static pin).
   - **Eviction policy:** `EMA-LFU` (`half_life=16`) linearly blended with **online geometric-hazard RLS** (`H=16, gamma=0.50-0.70, f=0.999, lam=10.0, update_every=128`) and per-byte value density (`score / sz^0.5`).
   - **Exact RLS RAM (`36.8 MiB`):** `W` (`28 x 768 x 512` fp16 = `21.00 MiB`) + packed symmetric `G` (`28 x 768*769/2` fp16 = `15.77 MiB`) + recursive geometric `xbar` (`0.04 MiB`). Updated asynchronously on 1-2 idle Zen 5 cores every 128 tokens (`<0.4 ms` amortized).
2. **Confidence-Gated Cross-Layer `io_uring` Prefetch:**
   - Dedicated `io_uring` ring (`QD=64`, `IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_COOP_TASKRUN`, `O_DIRECT` + registered fixed buffers in the `10.30 GiB` pinned pool).
   - Within-token ridge/RLS predicts `L_{k+1}, L_{k+2}` misses from `L_k` hidden state `h_t` and routing; prefetch is strictly **confidence-gated** (`p_miss >= theta`, capped at `<= 4` speculative reads per layer) so speculative traffic never crowds out true demand reads on the 6.24 GB/s SSD.
3. **SSD-Paged FP8 DSA KV + GDP Prefix Checkpoints:**
   - **DSA KV (`8` attention layers, `n_kv_heads=1, head_dim=256`, FP8):** `256 B/tok/layer` = `2 KiB/tok` across 8 layers (`1.00 GiB` @ 256K, `4.00 GiB` @ 1M).
   - Keep `256 MiB` FP8 indexer keys (`4` heads x `128` dim) + `~128 MiB` hot recent window (`~64K` tokens) + `~15 MiB` GDP states (`36` layers x `24` heads x `128 x 64` FP32/BF16) resident in RAM.
   - Page cold KV blocks (`16-32 KiB` = `64-128` tokens/page) to SSD via `io_uring`; when DSA `topk=2048` selects cold pages beyond the hot window, issue parallel `io_uring` gathers overlapped with the concurrent MoE layer.
   - **Prefix Checkpoints (`128-256` token stride):** serialize the compact `~15 MiB` GDP state + DSA page table + indexer tail to SSD under a rolling prefix hash, hooking into `loom/src/loom/serve/service/text/prefix_cache.h` and `checkpoint_registry.h` so repeat coding-agent turns skip prefill entirely.

## 6. XDNA2 NPU Prefill Plan (`bfp16ebs8`, `~10-15W`, `0W` GPU)

Reuses the verified `yet-another-halo-engine-loom-serve` `SA2 TK=512 tn=32` 32-core AIE2P multi-device pipeline (`xdna://0?columns=8`, `0001-loom-multi-device-stage-execution.patch`, zero CPU waits, zero `MC28` faults).

1. **Precision verification (Phase 0 gate):** see `results/bfp16ebs8_prefill_verify.json` and `STATUS.md` for exact 72-sublayer `bfp16ebs8` KL, cosine similarity, and top-1 greedy token agreement on `decode_cot_code` (`256` and `512` tokens). `MXFP4 -> bfp16ebs8` is verified `0.000e+00` max error.
2. **MoE `ReLU^2` 2:4 Sparse `w2` + Dense `w1`:**
   - `w1` (`768 -> 4096`) runs dense `bfp16ebs8` (`mmul.bfp16ebs8.m8n8k8` / `mma.bfp16ebs8.m8n8k8`, `54.5 TFLOPS` proven on `flowz13` at `10.4W`).
   - `a = clamped_relu2(z)` is `83-85%` zeros natively; pack active activations into 2:4 sparse `bfp16ebs8` on-core before `w2` (`4096 -> 768`, targeting AIE2P 2:4 sparse `bfp16` `118 TFLOPS` peak; note: upstream `hrx-system v0.3.0` does not yet expose the sparse `bfp16` MAC intrinsic in `loom/src/loom/target/arch/amd/xdna/aie2p`, so Day 2 ships dense `54.5 TFLOPS` NPU `w1+w2` first and Day 3 adds the AIE2P 2:4 sparse lowering op if needed).
   - During prefill (`B = 256..2048`), stream cold experts sequentially per layer from SSD (`~30 GiB` uncached / `6.24 GB/s` = `~4.8s` for 16K-32K prompts -> `~3,300-5,000 tok/s` target at `~10-15W` with `0W` GPU).

## 7. Parallel 3-Day Builder Tickets & Hard Verification Gates

Every ticket is independently testable and fail-closed (`RSS <= 16.00 GiB`, `DPM = auto`, `stray_procs = 0`, `dmesg` clean, `--sanitizer=all` on all `.loom` kernels).

### Day 1: Packer, `io_uring` + RLS Provider, and Fused `tANS` Kernels
- **T1.1 (Bit-Exact `.nc16` Packer):** Implement `packer/pack_nc16.py` + `tans_codec.c` (`joint dead_w2+w1 strip`, `4K`-aligned `whole-cold-w2`, 8-way `tANS` `table_log=11` for both MXFP4 experts and dense BF16 exponents).
  - *Gate:* `verify_pack.py` proves `0` bit mismatches across all 28 MoE layers (14,336 experts) and all dense tensors; total expert size `<= 39.6 GiB`, dense backbone `<= 5.3 GiB`.
- **T1.2 (`io_uring` + Online Geometric-Hazard RLS Provider):** Implement `runtime/uring_provider.cc` + `runtime/rls_cache.cc` (`10.30 GiB` unified pool, `36.8 MiB` RLS `H16, gamma=0.50-0.70, f=0.999, sz_beta=0.5`, confidence-gated prefetch).
  - *Gate:* `bench_uring_slab` sustains `>= 6.0 GB/s` `O_DIRECT` on `SN5000S`, RLS parity `diff == 0.0` vs `belady28_kernels.c` (`<= 141 MiB/tok` at `9.2 GiB`, `<= 130 MiB/tok` at `10.3 GiB`), RSS strictly `<= 10.5 GiB` standalone.
- **T1.3 (Fused Wave64 `tANS` GPU Kernels):** Implement `kernels/gpu/nc16_tans_bf16.loom` and `kernels/gpu/nc16_tans_mxfp4.loom` compiled with `loom-compile`.
  - *Gate:* `loom-test --sanitizer=all` passes with `0` spills, `<= 192` VGPRs, `0.0` bit error vs reference BF16/MXFP4 GEMV, and `>= 180 GB/s` effective DRAM-equivalent throughput on `gfx1151`.

### Day 2: End-to-End `16 GiB` Bit-Exact Decode Engine + SSD KV/GDP + Abliteration Hook
- **T2.1 (Wired `loom-serve` 16 GiB Decode Loop):** Connect `upstream/loom-fun-nano` `.loom` graphs (`nc_dsa_*`, `nc_gdp*`, `nc_moe_mxfp4_*`) to `uring_provider` + `nc16_tans_*` with `completion_spin_ns=0` and coalesced 2-phase (hit + cold) expert launches.
  - *Gate:* Full 72-sublayer greedy decode on `decode_cot_code` matches reference BF16+MXFP4 logits (`max_abs_err <= 1e-2`, `100%` top-1 token match over 256 tokens), peak process RSS `<= 16.00 GiB`, `DPM = auto`, `stray_procs = 0`.
- **T2.2 (SSD-Paged FP8 DSA KV + GDP Prefix Checkpoints + Hot-Load Vision):** Implement `runtime/kv_ssd_pager.cc`, `128-256`-tok prefix checkpointing, `O_DIRECT` `tok_embeddings`, and on-demand `nc16_vision.bin` load/release.
  - *Gate:* 256K-context synthetic KV paging test stays `<= 16.00 GiB` RSS; prefix checkpoint restore reproduces bit-exact next token; vision turn hot-loads and returns RSS to text baseline within 1s.
- **T2.3 (Gated `400 KB` Abliteration Hook + OpenAI HTTP Server):** Implement `nc16_abliteration.loom` + `serve/nc16_serve.py` (`/v1/chat/completions`, SSE streaming, per-request abliteration toggle).
  - *Gate:* Toggle OFF or `dot(h, r) <= tau` produces bit-exact identical logits (`max_diff == 0.0`); HTTP API smoke test passes.

### Day 3: XDNA2 NPU Prefill (`~10-15W`, `0W` GPU) & Flight-Ready Soak
- **T3.1 (Dense `bfp16ebs8` 32-Core AIE2P Prefill Pipeline):** Port `yet-another-halo-engine-loom-serve` `SA2 TK=512 tn=32` `bfp16ebs8` kernels to NemoChonk MoE `w1/w2`, GDP, and DSA projections on `xdna://0?columns=8`.
  - *Gate:* `loom-test` passes on `xdna://0?columns=8` with `0` `amdxdna` TDRs / `MC28` faults; `gfx` power `~0W`, socket delta `<= 15W`; logit parity matches Phase 0 `bfp16ebs8` simulation.
- **T3.2 (2:4 Sparse `ReLU^2` `w2` AIE2P Upgrade):** Add AIE2P 2:4 sparse `bfp16` MAC lowering to `hrx-system` (if time permits inside Day 3) and pack `a = clamped_relu2(z)` into 2:4 sparse `bfp16ebs8` for `w2`.
  - *Gate:* Microbenchmark exceeds dense `54.5 TFLOPS` (`>= 85 TFLOPS` target) with bit-exact match to dense `bfp16ebs8` `w2`.
- **T3.3 (Flight-Ready Thermal & Memory Soak):** 20-turn coding-agent soak (long context + prefix cache hits + 1 image turn + autosuspend recovery) on battery/AC with `DPM = auto`.
  - *Gate:* Peak RSS `<= 16.00 GiB` across all turns, `0` OOMs, `0` `dmesg` GPU/NPU errors, `stray_procs = 0`, live `tok/s` and `W` logged in `STATUS.md`.
