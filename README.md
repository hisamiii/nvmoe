# nemochonk-16g

**Work in Progress (active development).** Research inference engine, not production software. `main` is pinned at `d16a2b2` (`revert(gpu): drop regressing SHK2 early sm6 burst hunk`). Formats, kernels, and Python APIs change without notice. Model weights are not included.

Goal: run the 72-layer `NemoChonk-Nano-95B-A7B` checkpoint (44 logical blocks: 36 GDP mixers, 8 DSA sparse-attention layers, 28 shortcut-MoE layers with 512 experts and top-10 routing, 3-stream wide residual) on one AMD Strix Halo machine (ROG Flow Z13: `gfx1151` Radeon 8060S, 8-column XDNA2 AIE2P NPU, WD PC SN5000S NVMe) inside a hard `16.00 GiB` process RAM cap with `0` swap, bit-exact weights and routing on the GPU decode path, and no `llama.cpp`.

## Current architecture

### Packed format and lossless codecs

- `.nc16` is a 4K-aligned slab container. Routed MXFP4 experts use joint dead-neuron stripping (`w2` zero columns remove matching `w1` rows), canonicalized nibbles, 1-bit E8M0 scale streams, and 8-way `tANS` (`table_log=11`). Dense BF16 weights split sign/mantissa bytes from `tANS` exponent streams.
- `packer/pack_nc16.py`, `packer/pack_v6.py`, `packer/pack_v7_repack.py`, `packer/v7_wide_codec.py`, `packer/tans_codec.c`, and `packer/shannon_fast_codec.c` implement the packing and reference codecs. `runtime/nc16_v7_wide.cc` and `runtime/nc16_k1_fast.cc` implement the wide-bitstream and K=1 paths.
- `SHK2`, `DWZ48`, and `HUF_PAIR` are lossless bitstream codecs used by the V7/V8 kernel work (`kernels/gpu/nc16_v7_wide_bitstream.loom`, `kernels/npu/gen_v7_dwz48_dense_vliw.py`, `kernels/npu/gen_v7_huf_pair_w1_vliw.py`, `kernels/npu/gen_v7_huf_pair_w2_vliw.py`). The V8 `0.0 ULP` SIMD/VLIW codec suite exists on branch `feat/v8-codec-0ulp` (`98ca34c`) and is not merged into `main`.
- `runtime/nc16_verify_k.cc` and `kernels/gpu/nc16_verify_k_v6.loom` implement verify-K speculative checks; `runtime/penumbra_lmhead.cc` and `kernels/gpu/nc16_penumbra_lmhead.loom` implement the weighted Cauchy-Schwarz Penumbra `lm_head`.

### GPU decode (`gfx1151`, Loom IR)

- 32/32 live K=1 decode kernels run native `wave32` with 0 spills, 0 hazards, `--sanitizer=all` clean, and 0 `scf.while` matches (`kernels/gpu/nc16_decode_ops.loom`, `nc16_k1_moe_mix.loom`, `nc16_k1_dense.loom`, `nc16_penumbra_lmhead.loom`).
- A reusable pre-recorded 1-CB path, wave-fused shortcut-MoE schedule, and exact GPU top-10 router cut host `gpu_waits` from 29 to 1 per token (`runtime/loom_gpu_hal.cc`, `runtime/nc16_decode_core.cc`, `runtime/nc16_decode_step.h`).
- Weighted-CS Penumbra `lm_head` reduced survivors from 10,433 avg / 95,432 max to 482.5 / 1,691 with 0 fallbacks; final-CB `lmh` dropped from 7.804 ms to 4.467-4.766 ms.

### NVMe streaming, cache, and prefetch

- `runtime/uring_provider.cc` issues `O_DIRECT` `io_uring` reads with fixed buffers, `QD=64`, batch CQE harvesting, and alignment/overflow guards. `tests/test_uring_rls.cc` measures 6.35 GB/s `O_DIRECT` with `io_err=0` and 0.167 GiB peak RSS.
- `runtime/rls_cache.cc` holds a unified 28-layer expert pool (4096 slots, about 10.05 GiB inside the 16 GiB cap) with `V5DualEmaRls` eviction, pin/protect masks, and an online geometric-hazard RLS predictor (36.8 MiB).
- `engine/crystalball_head.py` and `docs/CRYSTALBALL_PREFETCH_SPEC.md` define CrystalBall v3 next-use prediction and cross-block prefetch admission. In this commit the guidance and admission path is verified offline (`results/HC05_NVME_MASK_REPORT.md`), not active in the live `e2e_nvme` benchmark.

### XDNA2 NPU prefill

- `kernels/npu/gen_4k_*.py` and `runtime/npu_zero_cpu_ring.cc` / `runtime/npu_prefill_stream.cc` implement the 8-column, 32-core AIE2P `bfp16ebs8` prefill path with `0 B` CPU weight touches in the live gate.
- Precision: MXFP4 to `bfp16ebs8` weight conversion is exact (`max_abs_err = 0.000e+00`). The 72-sublayer `bfp16ebs8` compute flow is not bit-exact against a pure BF16 reference; see the limitations section for KL and top-1 agreement.

### Host and serving

- C++20 runtime (`runtime/`), Python engine (`engine/model_engine.py`, `engine/runtime_bridge.py`), HTTP/OpenAI serving (`serve/server.py`), and CLI/benchmark harnesses (`tests/bench_k1_v5_72l.py`, `scripts/`).
- `runtime/ram_budget.h` enforces the 16.00 GiB atomic RAM budget. `DPM=auto`, `0` swap, and `0` GPU spin-waits are hard gates in the live benchmarks.

## Verified live silicon results (commit `d16a2b2`)

Host: `flowz13` (`gfx1151` Radeon 8060S, Ryzen AI MAX+ 395, 30 GiB unified RAM, WD PC SN5000S NVMe, Gentoo Linux + OpenRC, `DPM=auto`). Method: live A/B/B/A p50 on baseline `31d35e7` vs candidate `d16a2b2`; `0` swap; peak process RAM `15.98 GiB`; `stray_procs=0`; `gpu_busy=0%` after every gate.

### 72-layer decode

| Workload | Baseline `31d35e7` | Candidate `d16a2b2` | Delta | Parity and limits |
|---|---:|---:|---:|---|
| GPU K=1 AR (`e2e_gpu`, 12 tokens, 0 SSD misses) | 35.120 ms/tok (28.47 tok/s) | **34.569 ms/tok (28.93 tok/s)** | -0.552 ms (-1.57%) | 12/12 golden tokens exact both; `gpu_submits=1.0`, `gpu_waits=1.0`; peak 15.98 GiB; swap 0 KiB |
| 72L NVMe `O_DIRECT` decode (`e2e_nvme`, 32 novel tokens) | 59.524 ms/tok (16.80 tok/s) | **57.928 ms/tok (17.27 tok/s)** | -1.596 ms (-2.68%) | 16/16 head tokens identical; cache hit ~83.8%; `uring_wait` 24.89 -> 24.72 ms; about 45 misses/tok and 126.7 MiB/tok cold; peak 15.98 GiB; swap 0 KiB |

### XDNA2 NPU prefill (live gate)

| Prompt length | Baseline `31d35e7` | Candidate `d16a2b2` | Delta | Parity and limits |
|---:|---:|---:|---:|---|
| L=2048 | 875.71 ms (2338.7 tok/s) | 876.25 ms (2337.2 tok/s) | +0.06% | bit-exact 4/4 lengths; 0 B CPU compute; peak RSS 0.30 GiB; swap 0 KiB |
| L=4096 | 1746.57 ms (2345.2 tok/s) | 1747.09 ms (2344.5 tok/s) | +0.03% | bit-exact 4/4 lengths; 0 B CPU compute |
| L=8192 | 3487.03 ms (2349.3 tok/s) | 3489.07 ms (2347.9 tok/s) | +0.06% | bit-exact 4/4 lengths; 0 B CPU compute |
| L=32768 | 13948.91 ms (2349.1 tok/s) | 13946.71 ms (2349.5 tok/s) | -0.02% | bit-exact 4/4 lengths; 0 B CPU compute |

Separate pure-NPU microbench at B=32768 (`results/NPU_KERNEL_OPT_REPORT.md`, different harness/config from the live gate above): warm 2,962.2 tok/s (337.6 us/tok; dense 43.0 TF, sparse 64.7 TF), cold 2,524.0 tok/s (12.983 s TTFT, 5.35 GB/s NVMe).

### Throughput and physics sanity

- Gate 1: about 156.2 GB/s effective across about 5.4 GB/tok wire traffic. Gate 2: 5.44 GB/s NVMe over `uring_wait`. Gate 3: about 4.0 GB/s NVMe, 7/7 codecs, 0 B CPU compute.
- `loom_prof` per-dispatch deltas: `nc16_k1_e8m0_v5_batch` -20.1% aggregate (-21.5% / -20.2% per dispatch across two runs); `nc16_v7_huf_pair_w2_zskip_g16_b128` -14.3% / -14.8% per dispatch.
- `test_uring_rls`: `O_DIRECT` `QD=64` 6.35 GB/s, `io_err=0`, peak RSS 0.167 GiB.

### What is bit-exact, and what is not

- GPU K=1 decode: 12/12 golden tokens exact on both baseline and candidate; `0.0 ULP` golden parity; `0` SSD misses in `e2e_gpu`.
- NPU prefill: bit-exact 4/4 lengths in the live gate against the engine's own `bfp16ebs8` path, and 0 B CPU compute. Against a pure BF16 reference the 72-sublayer `bfp16ebs8` flow has `KL(ref||npu)` mean 0.00440 (256 tokens) / 0.00430 (512 tokens), logit cosine 0.99904 / 0.99894, top-1 greedy agreement 97.27% (249/256) / 96.09% (492/512), top-5 overlap 95.39% / 96.02%, final `h_norm` cosine 0.99783, and MoE routing top-10 overlap 97.26% (exact 10/10 set agreement 74.80%). Source: `STATUS.md`, `results/bfp16ebs8_prefill_verify.json`.

![nemochonk-16g live silicon summary](docs/perf_summary.png)

## Current bottlenecks and limitations

- **NVMe decode gap.** `e2e_nvme` is 57.928 ms/tok vs 34.569 ms/tok for GPU-only. The exposed `uring_wait` is 24.72 ms at about 83.8% cache hit and about 45 misses/tok. The offline trace simulation (`results/HC05_NVME_MASK_REPORT.md`, 50k tokens, 3,392 slots / 10.055 GiB) projects CrystalBall v3 guidance + depth-4 prefetch + cross-block admission at 87.905% hit and 4.326 ms simulated wait vs 7.921 ms baseline (-45.4%). That path is not active in live `e2e_nvme` because the suffix-spec/TLWU path is off and guidance is not loaded there, so live wait barely moved (24.89 -> 24.72 ms). Closing this gap needs live wiring plus per-layer miss/wait decomposition and A/B verification.
- **SHK2_4W is opt-in and slower on real weights.** `NC16_K1_SHK2=0` is the default. Live 32L `gdp_in_proj` measured 173.9 GB/s (13.876 ms) vs v5 201.1 GB/s (12.102 ms), +1.774 ms slower; 28L `shared_w1` measured 108.7 GB/s (4.282 ms) vs v5 2.838 ms. Cause: variable bit length `nb in [1..11]` causes intra-wave32 refill divergence, and 8 KiB LDS limits `sfc_bf16_shk2_gemv` to 50% occupancy.
- **HUF_PAIR is not wired live.** Standalone verification passed (75.3 us w1, 90.0 us w2_zskip), but live wiring requires an offline v6 repack of the 42.4 GB expert pool. The 49 GiB `v5.nc16` file was not repacked in place.
- **DFlash2 is not wired into live decode.** The 233 MB pruned checkpoint is on disk and `engine/dflash2_drafter.py` exists, but live `NemoChonkEngine` decode does not use it. The local test could not run because `torch` failed to load `libgomp.so.1` in the system Python.
- **No always-on NPU decode.** `results/1094/REPORT.md` found the SHK2 NPU decoder not bit-exact on real data (bit-31 escapes in all 396 tensors, unsupported `SHIFT_COL`, K=4096 `sm6` overflow) and about 2.4x slower than 28-thread CPU decode; HUF W1+W2 NPU decode is more than 2.5x slower than the overlapped NVMe MoE wall. Strike 6 megakernels cover fixed synthetic geometry only.
- **Reverted branches at `d16a2b2`.** `feat/v8-npu-converge` (`a55920a`) was reverted after live failures (33 full72 adapter ELFs, `scales_codec=1` repack rejection, 3-slot ring truncation of >2 MiB slabs, dynamic MoE output drift). Bit-exact VLIW codec cherry-picks regressed live NPU prefill from 875.7 ms to 898.3 ms (-2.5%) and were reverted. The SHK2 early-sm6-burst hunk regressed +1.54% / +2.37% in `loom_prof` and was reverted.
- **NPU 4k tok/s target is not met by proven strict-bit-exact levers.** `results/arch_v7/01_npu_4k_prefill.md` estimates 3,028-3,110 tok/s warm from proven levers and 3,527 conservative / 4,147 aggressive tok/s only if conditional levers pass bitwise gates. The 2,337-2,350 tok/s live gate above is a different configuration.
- **Coverage limits.** Benchmarks cover 12 tokens (`e2e_gpu`), 32 tokens (`e2e_nvme`), and NPU prompt lengths up to 32,768. No multi-hour soak, no second hardware target, and no CI. The repo has no weights, no prebuilt binaries, and no license file yet.
- **History hygiene.** No weights, checkpoints, or large binaries (>5 MB) are in `main` history. Old commits and docs contain local development paths; no tokens, keys, VM IDs, emails, or private IPs were found in the audit.

## Active roadmap

1. **Close the 24.72 ms live `uring_wait`.** Wire CrystalBall v3 eviction guidance, cross-block prefetch admission, ReadyFirst MoE, and per-miss early GPU dispatch into the live 72L decode path. Add per-layer miss/wait instrumentation and run A/B/B/A live gates against the offline -45.4% wait projection.
2. **Enable HUF_PAIR live decode.** Perform the offline v6 repack of the 42.4 GB expert pool, verify 0.0 ULP parity, then measure `e2e_nvme`. Evaluate 4 KiB LDS occupancy-preserving BF16 codecs toward 230+ GB/s GEMV. Revisit `SHK2_4W` only if variable-`nb` divergence is solved.
3. **Wire spec/decode paths.** Connect `DFlash2`/TLWU and `OmniSuffix-2026` into default decode. Live `OmniSuffix-2026` already measures 36.43 tok/s (27.45 ms/tok, 1.88x) on code-edit with 48/48 bit-exact and 23.91 tok/s (1.27x) on chat quote with 24/24 bit-exact; these are not yet the default `e2e_gpu` path.
4. **NPU prefill.** Land the proven strict-bit-exact levers (DMA port rebalance and repack, wired `w2+hcwr` fusion, corrected router) toward 3,527 conservative / 4,147 aggressive tok/s warm at B=32768. Keep the `bfp16ebs8` KL caveat visible in every result.
5. **Merge V8 codecs and add CI.** Merge `feat/v8-codec-0ulp` after live gates; add offline test and ASAN gates; document packing from the source checkpoint and exact model provenance.

## Repository layout

```text
ARCHITECTURE_SPEC.md      locked design spec and 16 GiB RAM budget
STATUS.md                 live status, toolchain, NPU precision numbers
docs/                     codec ABI, kernel guide, CrystalBall prefetch spec, verification docs
engine/                   Python engine, spec/decode controllers, CrystalBall head, serving glue
include/                  nc16 binary format header
kernels/gpu/              gfx1151 Loom kernels and generators
kernels/npu/              XDNA2 AIE2P Loom kernels and generators
packer/                   offline .nc16 packer and lossless codecs
patches/                  Loom compiler patches
results/                  primary benchmark reports, JSON telemetry, and architecture studies
runtime/                  C++20 decode runtime, io_uring provider, RLS cache, HAL bridges
scripts/                  benchmark, profiler, and verification scripts
serve/                    HTTP/OpenAI server
tests/                    offline and live verification harnesses
tools/                    Loom profiler and kernel-card utilities
```

## Sources

- `STATUS.md`, `ARCHITECTURE_SPEC.md`, `docs/CRYSTALBALL_PREFETCH_SPEC.md`
- `results/FLIGHT_22MS_REPORT.md`, `results/HC05_NVME_MASK_REPORT.md`, `results/NPU_KERNEL_OPT_REPORT.md`, `results/1094/REPORT.md`, `results/arch_v7/01_npu_4k_prefill.md`
- `results/bfp16ebs8_prefill_verify.json`
- Live-gate A/B/B/A telemetry at `d16a2b2` (baseline `31d35e7` vs candidate `d16a2b2`)
- `git log` on `main` through `d16a2b2`

## License

No license file has been added yet. Treat the code as all rights reserved until a license is chosen.
