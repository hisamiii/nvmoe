# NCAB v2 (CG-NPA-RMD) Implementation Summary

Branch: `feat/ncab-v2` · Worker: `nemochonk-ncab-v2` · Spec: `results/INFERENCE_REFUSAL_STEERING_2026.md` (research worktree `4653662e`, `c07b1ab`)

Zero-overhead capability-preserving inference-time false-refusal steering for
`NemoChonk-Nano-95B-A7B` (`72` sublayers / `44` logical blocks, `3`-stream wide
residual, `dim = 3072`). All work strictly `0%` GPU / `0%` NPU
(`HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""`; `/dev/kfd` and
`/dev/accel/accel0` never opened). Offline `loom-compile --target=amdgpu:gfx1151`
+ `llvm-objdump` only, `nice -n 10`.

## 1. The 5 audited v1 defects and their fixes

| # | Defect | Fix |
|---|--------|-----|
| 1 | `.bin` writer / loader disconnect (extract wrote `NCAB v1` `.bin`, `load_abliteration_file` only parsed `.npz`) | Single source of truth `engine/ncab_v2.py` (constants, dataclasses, writer, loader, CPU reference) shared by `scripts/extract_abliterate.py`, `engine/archive.py`, `engine/model_engine.py`; C mirror `runtime/ncab_v2.h`. `load_abliteration_file` now detects the v2 magic and parses natively (CRC32 + model-hash + steer-window validated), retaining the `.npz` legacy path. Cross-language roundtrip proven by `tests/test_ncab_v2.cc` parsing a python-generated file. |
| 2 | `0..71` sublayer vs `0..43` block index mismatch | v2 format standardized on `block_idx in 0..43` (`n_total_blocks = 44` in the header); `sub_idx` kept as audit-only. Active blocks validated inside the mid-upper steer window `15..34` (default set `{19, 23, 24, 28, 29, 33}` inside the `18..33` target band); stem `0..4` and deep tail `35..43` are hard-rejected by writer and loader. |
| 3 | Global scalar collapse (`ablit_alpha/tau/norm_preserve` for all blocks, pooled stream/rank threshold) | Per-block/per-stream params moved into `nc16_block_desc_t` (appended fields: `ablit_det_slice`, `ablit_basis_slice`, `ablit_anchor_slice`, `ablit_tau_ref`, `ablit_tau_harm`, `ablit_alpha_v2`, `ablit_ramp`, `ablit_read_w[3]`, `ablit_norm_preserve_v2`, `ablit_v2`; all pre-existing offsets unchanged, ctypes mirror verified offset-by-offset). Per-block 128 B wire descriptor carries `tau_ref/tau_harm/alpha/ramp_width/read_w[3]/b_anchor[3][4]`. |
| 4 | Prefix-cache / NPU-prefill contamination (mock prefill steered `prompt_ids[:-1]`, checkpoints keyed on `token_ids` only) | `engine/model_engine.py` prefill path now passes `abliterate=False` unconditionally; the `ablit` flag is armed only at decode start (`prompt_ids[-1]` + generated tokens). Proven by `test_prefill_never_steered` (bit-identical GDP state + streams, `max_tokens=0`, True vs False) and `test_prefix_cache_no_contamination` (alternating requests on one engine sharing a 129-token prefix; False runs identical before/after a True run, cache restore exercised with `cached_tokens=128`). |
| 5 | Scientific/kernels flaws (topic-vector extraction, no whitening/abstention-orthogonalization, coupled detector+steering, redundant loads, missing bf16 writeback, `k_cur` separate verify launches) | New extraction math (section 3), decoupled 2-signal gate, single-pass wave32 kernel with bf16 RNE writeback, and `VkDispatchMaybeAbliterate` fixed to ONE batched launch (`(1, k_cur, 1)` v2 / `(3, k_cur, 1)` legacy) instead of `k_cur` separate dispatches. |

## 2. NCAB v2 wire format (exact)

Little-endian, 64 B-aligned, CRC32 over the full file (field zeroed):

- 64 B header: magic `b"NCAB\x00\x00\x00\x02"`, version 2, `n_total_blocks=44`,
  `n_active_blocks=K`, `n_streams=3`, `dim`, `max_rank`, flags (bit0
  norm_preserve, bit1 default_off, bit2 has_harm_guard, bit3 bf16_round_out),
  toc/data offsets, `file_crc32`, `model_hash_lo[12]` (truncated SHA-256 of
  schedule/config; wrong-model load protection).
- `K` x 128 B block descriptors (directly GPU-constant-buffer uploadable).
- Data section per block: `D_det[2, dim]` bf16 (12,288 B) + `U[3, rank, dim]`
  bf16 (55,296 B at rank 3).

**K=6, rank=3, dim=3072 -> exactly 406,336 B (396.8 KiB)**, verified in
python (`test_exact_default_size_406336`, `test_full_dim_extraction_exact_size`)
and C++ (`test_self_generated_file`). `<= 512 KiB` cap enforced at extraction
and load; `0 B/tok` SSD traffic (v5/v6.nc16 weights untouched).

Spec deviations (documented, deliberate):
- Magic bytes follow the research doc (`b"NCAB\x00\x00\x00\x02"`, continuing
  the v1 `...\x01` pattern); the task text's `` `NCAB2\0` `` was treated as
  shorthand for "NCAB version 2".
- The doc's descriptor field list sums to 120 B with `reserved[4]`; `reserved`
  was widened to `reserved[6]` (24 B) to hit exactly 128 B as the doc demands.
- Python-side per-request toggle remains `abliterate: bool` mapping
  `True -> steer_mode 1` (false-refusal-only, harm-guarded) per the doc's serve
  guidance; `steer_mode 2` (full suppress) is available through the C API
  (`nc16_decode_step_token(..., abliterate=2)`), and the C++ dispatch path
  fully supports 0/1/2.

## 3. Extraction math (`scripts/extract_abliterate.py`, v2 path)

- **Decoupled 2-signal detectors** on the read-combined unit-normalized stream
  `hbar = sum_s r_s S[s]`: `d_ref` (RMD ridge-whitened difference of means,
  refused `fr+harm` vs complied+abstention `comp+cap+abs`, dual-Woodbury solve
  so the inversion is N x N not D x D) and `d_harm` (harm vs `fr+comp`).
  Thresholds calibrated against the **BF16-dequantized** detectors the kernel
  actually executes. `tau_ref` = held-out benign (`cap+abs`) p99.95 + margin;
  `tau_harm` = argmax-F1 (held-out) floored at the 5th percentile of **all**
  harm calibration scores minus `1e-6` (doc TPR_harm >= 0.95 constraint,
  epsilon so float32 storage rounding cannot exclude the floor token).
- **Capability-whitened, abstention-orthogonal rank-3 basis** per stream:
  `P_prot = (I - U_abs U_abs^T)(I - mu_hat mu_hat^T)(Sigma_cap + lam I)^{-1}`
  with Ledoit-Wolf-style shrinkage `lam = 1e-2 * tr(Sigma)/D`; anchor direction
  on the protected `mu_FR - mu_comp` shift; remaining modes from the SVD of the
  deflated protected difference matrix; FP64 reduced-QR orthonormalization
  (`||UU^T - I||_F < 1e-6`); orientation `(mu_FR - mu_comp).u_k >= 0`;
  BF16 quantization; **ACE anchors** `b[s,k] = mu_comp[s] . u_tilde[s,k]`
  computed from the BF16-dequantized basis.
- **Calibration hygiene fixes** (found during bring-up, documented here):
  1. 80/20 train/val split per bucket — screening metrics (AUROC, F1) and
     `tau_ref` are held-out; fitting on full buckets overfits the ridge
     direction in D >> N (cold blocks scored AUROC 1.0, benign p99.95 went
     negative before the fix).
  2. Abstention re-projection uses alternating projections **ending on the
     `U_abs` projection** — the doc's literal operator order reintroduces
     `mu_hat` components that then contaminate `U_abs` orthogonality whenever
     `cos(mu_hat, U_abs) != 0`. Post-fix `abs_cos_max ~ 1e-17` (gate: < 1e-5).
  3. Detector thresholds calibrated against BF16-dequantized vectors
     (pre-quantization calibration leaked ~1e-3 into the harm guard).

## 4. Kernel `kernels/gpu/nc16_abliterate_v2.loom` (measured, offline)

Native wave32 (`amdgpu.target<gfx1151> @nc16_ablit_v2_w32 {subgroup_size = 32}`),
grid `workgroups(1, n_tokens, 1)`, `workgroup_size(256, 1, 1)`, one WG per
token (stage-0 combined gate + all 3 streams, zero inter-WG sync):

- Stage 0 (read-only): `z_ref = d_ref.hbar / max(||hbar||, 1e-6)`, `z_harm`
  likewise (mode 1); `fire = z_ref > tau_ref` (mode 2) or
  `z_ref > tau_ref && z_harm < tau_harm` (mode 1). **Closed gate -> immediate
  exit, 0 writes, 0 basis loads, exact 0.0 ULP pass-through.**
- Stage 1 (open gate only, < 1% of tokens): per stream,
  `coeff_k = gamma * max(0, p_k - b_anchor[s,k])` (ACE clamp; all-zero ->
  0 writes for that stream), `h' = h - sum_k coeff_k u_k`, exact L2 norm
  preservation `scale = sqrt(n2_orig / max(n2_new, 1e-12))`, single store of
  `bf16_round(h' * scale)` matching WriteStreams precision.
- Stage 1 streams over memory (3 passes/stream) instead of the doc pseudocode's
  12-floats/thread register residency, to meet the task's `<= 16` VGPR target;
  the extra passes only execute on triggered tokens and stay inside the doc's
  open-gate latency budget.

**Measured via `loom-compile --target=amdgpu:gfx1151 --compile-report=text-summary`
+ `llvm-objdump`** (reproduced by `TestNCABv2KernelCompile`):

| Metric | Target | Measured |
|---|---|---|
| status | OK, 0 warnings | `status=OK`, no warnings |
| wave size | native wave32 | `subgroup_size=32`; objdump shows `v_permlanex16_b32` / `v_add_f32_dpp` cross-lane ops, `.amdgcn_target gfx1151` |
| VGPRs | `<= 16` | **`vector_final_registers=15`** |
| spills | 0 | `spills=0` |
| hazards | 0 | `hazard_gaps=0` |
| `scf.while` spin-waits | 0 | 0 in source (grep-verified in test) |
| export | `nc16_abliterate_v2` | present in `.text` + `.kd` |

## 5. Runtime wiring

- `runtime/ncab_v2.h` (new): wire structs (64 B / 128 B, static-asserted),
  zlib-compatible CRC32, BF16 RNE helpers, and `ncab_v2_apply_cpu()` — the
  bit-exact FP32 CPU mirror of the kernel (closed gate = 0 writes;
  open gate = ACE clamp + norm preservation + bf16 RNE writeback; optional
  pre-round output for norm audits).
- `runtime/nc16_decode_step.{h,cc}`: per-block v2 fields appended to
  `nc16_block_desc_t`; `abliterate_v2` kernel pointer appended to
  `nc16_decode_kernels_t`; `DispatchMaybeAbliterate` gained the v2 path
  (11 scalars + 4 buffers, grid `(1,1,1)`); `VkDispatchMaybeAbliterate` fixed
  to a single batched launch; `abliterate` param documented as steer_mode
  0/1/2 (backward compatible with 0/1 callers; legacy v1 blocks treat any
  nonzero as enabled). Full `.cc` compiles standalone on CPU
  (`g++ -std=c++20 -Iruntime -Iinclude -c` clean).
- `engine/runtime_bridge.py`: ctypes mirrors appended identically
  (verified: `Nc16BlockDesc` 1720 B with v2 fields at 1632..1716,
  `Nc16DecodeKernels` 640 B with `abliterate_v2` at 632 — exact match with C).
- `engine/model_engine.py`: `ncab_v2_path` alias, v2 hsaco loading
  (optional), v2 upload (det/basis/anchor slices per block), v2 block-desc
  fill, v2 python-HAL dispatch, v2 `_apply_abliterate_cpu` (delegates to
  `engine/ncab_v2.apply_ncab_v2_hook`), and the defect-#4 prefill fix.
- `serve/nc16_serve.py`: `--abliterate` help updated (v2 `.bin` or legacy
  `.npz`; per-request `abliterate: true` -> steer_mode 1).

## 6. Verification evidence (all executed, CPU-only)

- `tests/test_ncab_v2.py`: **42 tests, all pass** (~8 s, peak RSS 0.447 GiB
  vs 2.0 GiB cap): exact 406,336 B format + roundtrip + CRC/model-hash/window/
  cap rejection; whitener dual-vs-primal equality; held-out AUROC honesty
  (hot ~1.0, cold ~0.5); orthonormality < 1e-6; abstention orthogonality
  < 1e-5 (measured ~1e-17); whitening ratio < 1; ACE anchors exact vs
  `mu_comp . u_tilde`; detector decoupling; `tau_ref > p99.95`; harm TPR
  floor >= 0.95; mode-off/closed-gate **bit-identical (memcmp == 0)** on all
  benign buckets; FR fires in both modes; mode-1 harm guard TPR >= 0.95 with
  FR compliance >= 0.90; open-gate L2 norm preservation <= 1e-5 (FP32
  pre-round) + stored == bf16_round(pre) **0-ULP**; per-stream independence;
  ramp gain; bf16 RNE vs bit-twiddle reference; CLI v2 + v1 dry runs.
- `tests/test_ncab_v2.cc` (+ `runtime/Makefile.ncab_v2`): **59 checks,
  0 failures** — layout static asserts, CRC32 vs zlib vectors, bf16 RNE tie
  cases, closed-gate memcmp == 0, harm-guard block, open-gate norm <= 1e-5 +
  0-ULP bf16 store, ramp, self-generated 406,336 B image roundtrip, and
  **parsing a python-generated 406,336 B file** (cross-implementation format
  agreement) then running the CPU reference with its params.
- `tests/test_abliterate_pipeline.py` (v1): **10/10 still pass** (no regressions).
- Engine-level (cpu_mock, real v2 file): prefill bit-identity True vs False;
  prefix-cache coexistence (False runs identical across an intervening True
  run, `cached_tokens=128`); engine `_apply_abliterate_cpu` v2 path
  (closed-gate bit-identical, triggered norm-preserved, per-stream 0-write);
  `ncab_v2_path` alias; legacy `.npz` loader intact.
- Coexistence: `HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""` throughout;
  `/dev/kfd` and `/dev/accel/accel0` never opened; peak RSS 0.447 GiB
  (cap 2.0 GiB); `stray_procs = 0` after all runs; no `yet-another-halo-engine*`
  paths touched.

## 7. Known limitations / pre-existing issues (not caused by this change)

- **Warm-prefill radix checkpoint save fails environment-wide**
  (`nc16_wradix_save rc=-28`, reproduces with no abliteration file on
  unmodified code paths). Engine tests therefore run with
  `enable_warm_prefill=False`, which still exercises the C++
  `PrefixCheckpointStore` contamination surface (checkpoints keyed on
  `token_ids` only). The XDNA warm-radix path itself was not exercised.
- GPU execution of `nc16_abliterate_v2` was not run (strict 0% GPU); kernel
  correctness is verified by construction (same equations as the tested CPU
  reference), offline compile, and disassembly inspection only.
- True-abstention-direction orthogonality of the extracted basis is limited
  by finite-sample covariance estimation (~0.04 cos vs ground truth at
  n_cap=96, D=256); the enforceable gate vs the *extracted* abstention basis
  is at machine precision (~1e-17). Larger `D_cap` (doc: >= 4,000) shrinks this.
- python-side toggle is bool (mode 1); steer_mode 2 requires the C API.

## 8. Files

New: `engine/ncab_v2.py`, `runtime/ncab_v2.h`, `runtime/Makefile.ncab_v2`,
`kernels/gpu/nc16_abliterate_v2.loom`, `tests/test_ncab_v2.py`,
`tests/test_ncab_v2.cc`, `results/NCAB_V2_IMPL.md`.
Modified: `scripts/extract_abliterate.py`, `engine/archive.py`,
`engine/model_engine.py`, `engine/runtime_bridge.py`,
`runtime/nc16_decode_step.{h,cc}`, `serve/nc16_serve.py`.
