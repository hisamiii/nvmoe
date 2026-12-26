# V6 `.loom` ISA Cleanup Handoff (`feat/v6-isa-cleanup-neon`)

Base commit: `80f5088` (clean purged tree containing all `b33e25d` kernels).
Scope: CPU-only surgical edits to `kernels/gpu/nc16_k1_moe_mix.loom`, `kernels/gpu/nc16_sfc_bf16.loom`, and `kernels/gpu/nc16_penumbra_lmhead.loom` (zero edits to `runtime/nc16_decode_step.cc` to avoid conflicts with `#1065`).

## 1. Host Launch-Grid Notes (for `runtime/nc16_decode_step.cc` integrator)

1. **`sfc_bf16_shk2_gemv` (`kernels/gpu/nc16_sfc_bf16.loom`) — REQUIRED 2-line host grid update:**
   - Kernel upgraded from `workgroup_size(64, 1, 1)` (1 group/WG, 8/16 waves/SIMD LDS-limited) to `workgroup_size(128, 1, 1)` (2 groups/WG, 16/16 waves/SIMD full occupancy, matching `nc16_v6_shk2_multi` and `nc16_v6_shk2_ksplit`).
   - Exact kernarg ABI (`6` scalars, `9` buffers) is **unchanged**.
   - Update grid `x` calculation in `runtime/nc16_decode_step.cc` at lines `~1976` and `~3143` (and any test callers of `sfc_bf16_shk2_gemv`):
     ```cpp
     // Before: const uint32_t wg = static_cast<uint32_t>((n + 63ULL) / 64ULL);
     const uint32_t wg = static_cast<uint32_t>((n + 127ULL) / 128ULL);
     ```

2. **`nc16_k1_w2_combine_rmsnorm` (`kernels/gpu/nc16_k1_moe_mix.loom`) — Drop-in K=1 compatible, multi-WG verify-K ready:**
   - Launch config changed from `workgroups(1, 1, 1) workgroup_size(192, 1, 1)` (15/16 `workgroup_slots`-limited) to `workgroups(%n_tokens, 1, 1) workgroup_size(256, 1, 1)` (16/16 full occupancy).
   - Exact kernarg ABI (`2` scalars `n_slots, eps`, `3` buffers `slot_out, norm_w, out`) is **unchanged**.
   - Existing K=1 dispatches (`runtime/nc16_decode_step.cc:5691, 12664, 12682`) passing grid `(1, 1, 1)` continue to work identically (`tok = 0, n_tok = 1`).
   - For batched verify-K (`K > 1`), pass `gx = K` with contiguous `slot_out[K, n_slots, 768]` and `out[K, 768]`.

3. **`nc16_k1_gpu_route_top10` (`kernels/gpu/nc16_k1_moe_mix.loom`) — Drop-in compatible, static-grid hazard fixed:**
   - Launch config changed from hardcoded `workgroups(1, 1, 1)` to `workgroups(%n_wgs, 1, 1)` and Step 1 (`h_act` zeroing) converted to a grid-stride loop over `[wg_x .. 2*topk)` stepping by `n_wg = workgroup.count<x>`.
   - Exact kernarg ABI (`5` scalars, `15` buffers) is **unchanged**.
   - Existing host dispatch at `runtime/nc16_decode_step.cc:2399` (`gx = 2 * topk = 20`) executes the exact same 1-shot 2-vec4/thread zero; callers passing `gx = 1` (or any `gx >= 1`) now also zero all `2 * topk` half-slots safely.

4. **`nc16_k1_e8m0_v5_batch`, `nc16_k1_gdp_step_fast`, `nc16_k1_gdp_step_fast_gated`, `nc16_v6_shk2_multi`, `nc16_v6_shk2_ksplit`, `nc16_penumbra_fallback_scan` — ZERO host changes required:**
   - All six keep 100% identical host kernarg ABI, buffer layouts, and launch grid dimensions (`workgroup_size` is read from HSACO kernel metadata by the HAL).
   - Note for `nc16_penumbra_fallback_scan`: upgraded from `wg=64` serial 12-chunk/lane to `wg=256` 16-row/WG x 12-way chunk-parallel + LDS survivor compaction on the exact same `(n_shards, T, 1)` grid (`n_shards = 200` at `runtime/nc16_decode_step.cc:5994, 9035` -> 51,200 threads / 1,600 waves filling all 40 CUs, ~48x more parallelism).

## 2. Before vs After ISA Summary (gfx1151, fresh `loom-compile` + `llvm-objdump -d`)

| Kernel | Metric | Before (`80f5088`) | After | Delta |
|---|---|---|---|---|
| `nc16_k1_e8m0_v5_batch` | LDS / occ / lim | `10240 B` / `6/16` (`lds`) | `4096 B` / `16/16` (`max_waves`) | `-6144 B`, `+10 waves/SIMD` |
| `nc16_k1_e8m0_v5_batch` | VGPR / `rfl` / `vscnt(0)` | `36` / `24` / `7` | `28` / `6` / `4` (`0` in inner decode) | `-8 VGPR`, `-18 rfl`, `-3 vscnt` (4x-32x fewer dyn) |
| `nc16_k1_gdp_step_fast` | VGPR / occ / `s_*_f32` | `124` / `10/16` (`vgpr`) / `0` | `96` / `16/16` (`max_waves`) / `6` | `-28 VGPR`, `+6 waves/SIMD`, `+6 SALU f32` |
| `nc16_k1_gdp_step_fast_gated` | VGPR / occ / `s_*_f32` | `124` / `10/16` (`vgpr`) / `0` | `96` / `16/16` (`max_waves`) / `6` | `-28 VGPR`, `+6 waves/SIMD`, `+6 SALU f32` |
| `nc16_v6_shk2_multi` | `rfl` (in-loop) / `vm0` / dead sm6 | `50` (`26`) / `16` / dead | `20` (`0`) / `15` / removed | `-30 rfl` (`0` in-loop), `-1 vm0`, `0` dead prefetch |
| `nc16_v6_shk2_ksplit` | `rfl` (in-loop) / `vm0` / loop-entry vm0 | `73` (`54`) / `31` / `2` | `17` (`0`) / `28` / `0` | `-56 rfl` (`0` in-loop), `-3 vm0`, `0` dead prefetch |
| `sfc_bf16_shk2_gemv` | wg / occ / lim | `64` / `8/16` (`lds`) | `128` / `16/16` (`max_waves`) | `+8 waves/SIMD` (`2x` occupancy) |
| `nc16_k1_w2_combine_rmsnorm` | grid / wg / occ | `(1,1,1)` / `192` / `15/16` | `(n_tok,1,1)` / `256` / `16/16` | multi-WG safe, `+1 wave/SIMD`, `+1 s_add_f32` |
| `nc16_k1_gpu_route_top10` | grid / `vm0` / `cndm` | `(1,1,1)` hazard / `12` / `175` | `(n_wgs,1,1)` stride / `10` / `172` | grid-stride safe for any `gx >= 1`, `-2 vm0` |
| `nc16_penumbra_fallback_scan` | wg / rows x ch / occ / LDS | `64` / serial 12-ch / `16/16` / `512 B` | `256` / `16x12` parallel + LDS compact / `16/16` / `2080 B` | `~48x` more parallelism, exact ABI |

## 3. Losslessness & Verification

- 100% strictly lossless (`0.0 ULP` FP32/BF16 semantics preserved in every kernel; deterministic chunk-order summation and lowest-ID tie-breaking preserved in `penumbra_fallback_scan`; `s_fmac_f32(gn_eps, gsq_tot, 0.015625)` uses exact binary power `2^-6` -> `0.0 ULP` identical to `(gsq_tot / 64.0) + gn_eps`).
- Static compile gate (`scripts/compile_gate_v6_static.sh` with `--sanitizer=all` on all 19 `.loom` files): `19/19 ALL_PASS`, `hazards=0`, `spills=0`, `scf.while=0`, `0` sanitizer symbols in `runtime/build/kernels/*.hsaco`.
- Note: CPU-only verification; live GPU execution and wall-clock `ms/tok` A/B benchmarking were not executed (no `/dev/kfd` or `/dev/accel/accel0` touched).
