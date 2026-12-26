# `nc16_verify_k_v6.loom` C++ Drop-In ABI Specification

Target: `amdgpu:gfx1151` (`wave32`, `@vk6_w32`).
Source: `kernels/gpu/nc16_verify_k_v6.loom` (27 exports, 0 `scf.while`, 0 spills, 0 private bytes, 0 hazards, 0 LDS bank conflicts).

---

## 1. Family A: `SHK2_4W` Dense BF16 Projections (1x Weight Read Across K Tokens)

Exports:
- `nc16_v6_shk2_verify_k4` (`kt = 4`)
- `nc16_v6_shk2_verify_k8` (`kt = 8`)
- `nc16_v6_shk2_verify_k16` (`kt = 16`)

### Grid & Workgroup
- `workgroup_size = (128, 1, 1)` (4x wave32 = 2 SHK2 groups of 64 rows per WG; each wave32 stays inside 1 group so `grp` and `sm6` bases are wave-uniform).
- `grid = (ceil(n_dim / 128), ceil(n_tokens / kt), 1)`.
  - Config args (for Loom launch config): `(%n_dim, %n_tokens)`.
  - Recommended dispatch selection: `n_tokens <= 4` -> `k4`, `n_tokens <= 8` -> `k8`, `n_tokens > 8` -> `k16`.

### Launch Arguments (Exact Order)

| # | Name | Type | Description / Shape / Bounds |
|---|---|---|---|
| 0 | `n_arg` | `index` (`u64`) | Output rows `N` (`1..4194304`) |
| 1 | `k_arg` | `index` (`u64`) | Input cols `K` (`16..65536`, multiple of 16) |
| 2 | `n_tokens_arg` | `index` (`u64`) | Active token count `K_tok` (`1..256`) |
| 3 | `stream_len_arg` | `index` (`u64`) | Length of `stream` in `u32` words (`>= 129`) |
| 4 | `add_flag` | `i32` | `0`: store `acc`; `1`: `y += acc`; `2`: `clamped_relu2(acc)` (f32); `3`: `bf16_round(clamped_relu2(acc))` |
| 5 | `shift_mode` | `i32` | `0`: CONST (`base[0]`); `1`: ROW (`base[row]`); `2`: COL (`base[j*16..j*16+15]`) |
| 6 | `base_len_arg` | `index` (`u64`) | Byte length of `base` buffer (`>= 1`, `>= N` for ROW, `>= K` for COL) |
| 7 | `x_arg` | `buffer` | Input activations `[n_tokens, K]` `f32` (contiguous) |
| 8 | `lut_arg` | `buffer` | Shared `tlog=11` tANS LUT `[2048]` `u32` (8 KiB) |
| 9 | `ist_arg` | `buffer` | Initial tANS states `[N, 3]` `u16` (4x 11-bit packed per row) |
| 10 | `orow_arg` | `buffer` | Original output row scatter map `[N]` `u32` |
| 11 | `gb_arg` | `buffer` | Per-group stream word base `[ceil(N/64)]` `u32` |
| 12 | `base_arg` | `buffer` | Exponent shift base table `[base_len]` `u8` |
| 13 | `stream_arg` | `buffer` | tANS bitstream `[stream_len]` `u32` |
| 14 | `sm6_arg` | `buffer` | Packed 6-bit sign/mantissa tiles `[ceil(N/64), K/16, 192]` `u32` (768 B/tile; 64-bit SGPR base hoisted outside `%j` loop) |
| 15 | `y_arg` | `buffer` | Output `[n_tokens, N]` `f32` (scattered via `orow[row]`) |

### Semantics & Notes
- Matches `v6` K=1 `sfc_bf16_shk2_gemv` (`kernels/gpu/nc16_sfc_bf16.loom`) bit-for-bit: same 4-way tANS decode, same `shk2_dec_tile16_v3` (CONST/ROW) vs `shk2_dec_tile16_exact` (COL), same FP32 FMA accumulation, same `clamped_relu2` (`min(max(x, 0.0), 7.0)^2` with optional BF16 RNE round for `add_flag=3`).
- `k4` and `k8` use batched `s_load_b128` (`pure_sl0` = 4 and 2); `k16` uses hoisted-base vector `global_load_b128` (`pure_sl0` = 1 vs `v5` `k16`'s 67 immediate scalar-drain pairs) with a 93-op partial `vmcnt` ladder.
- **WMMA_GFX11 evaluation for `k16`**: evaluated `v_wmma_f32_16x16x16_bf16` (per `results/dissect_v6/11_upstream_wmma_patterns.md`) and kept FP32 register-tiled `vector.dotf` because: (1) WMMA requires BF16 A-fragments (`x`), which truncates FP32 activations and alters FMA reduction order (breaks 0.0 ULP bit-exactness to `v6` K=1); (2) staging `a_stage` in LDS (`+512..1024 B`) crosses `shk2`'s `8,192 -> 8,193 B` LDS cliff (16 -> 14 waves/SIMD); (3) FP32 register-tiled `k16` already achieves `12/16` waves/SIMD (75% occ, 1.5x over `v5`'s 8/16), 0 spills, 0 hazards, `pure_sl0 = 1`, and exact FP32 parity.

---

## 2. Family B: `DWZ-48` Dense / Shared `w2` (1x Weight Read Across Union-Active Columns)

Export:
- `nc16_v6_dwz48_w2_zskip_verify_k` (fixed `kt = 4` tokens per Y-block, `spw = 4` K-splits reduced in LDS per X-block, fixed `N = 3072` output rows).

### Grid & Workgroup
- `workgroup_size = (256, 1, 1)` (8x wave32 = 4 sub-splits of 64 lanes = 48 rows/lane -> 3072 rows).
- `n_part = ceil(k_split / 4)`.
- `grid = (n_part, ceil(n_tokens / 4), 1)`.
  - Config args: `(%k_split, %n_tokens)`.
  - Typical `k_split = 32` (`n_part = 8` WGs) or `k_split = 64` (`n_part = 16`) or `k_split = 128` (`n_part = 32`).
  - Partial buffer size: `[n_tokens, n_part, 3072]` `f32`. Fits inside `vk.zskip_partial` (`[K, 32, 3072]` `f32`) for all `k_split <= 128`.

### Launch Arguments (Exact Order)

| # | Name | Type | Description / Shape / Bounds |
|---|---|---|---|
| 0 | `k_arg` | `index` (`u64`) | Input cols `K` (`1..65536`, e.g. `12288` dense MLP or `3072` shared expert) |
| 1 | `n_tokens_arg` | `index` (`u64`) | Active token count `K_tok` (`1..256`) |
| 2 | `stream_len_arg` | `index` (`u64`) | Length of `stream` in `u32` words (`>= 129`) |
| 3 | `k_split_arg` | `index` (`u64`) | Logical K-split count (`4..512`, typically `32`, `64`, or `128`) |
| 4 | `x_arg` | `buffer` | Post-ReLU2 activations `[n_tokens, K]` `f32` |
| 5 | `lut_arg` | `buffer` | `tlog=10` tANS LUT `[1024]` `u32` (4 KiB) |
| 6 | `col_off_arg` | `buffer` | Per-column stream offsets `[K]` `u32` |
| 7 | `base_col_arg` | `buffer` | Per-column exponent base `[K]` `u8` |
| 8 | `stream_arg` | `buffer` | DWZ-48 tANS bitstream `[stream_len]` `u32` |
| 9 | `sm6_arg` | `buffer` | Packed 6-bit sign/mantissa `[K, 576]` `u32` (2304 B/col; 64-bit byte-offset addressing safe > 4 GiB) |
| 10 | `partial_arg` | `buffer` | Output partial sums `[n_tokens, n_part, 3072]` `f32` (`n_part = ceil(k_split / 4)`) |

### Semantics & Combine Pass
- **Exact union-active z-skip**: a column `k` is skipped if and only if ALL active tokens `t` in the 4-token block have `x[t, k] == 0.0f` (`scalar.cmpf one`). Inactive tail tokens (`t_base + r >= n_tokens`) force `xk = 0.0f` so they never falsely wake dead columns.
- **4-split LDS reduction**: mirrors `b33e25d`'s `nc16_dwz48_w2_zskip` (`kernels/gpu/nc16_dense_w2_zskip.loom`), reducing 4 adjacent `s` splits in 12 KiB LDS before writing `partial[t, wg_x, 0..3071]`.
- **Combine pass**: follow with existing multi-token combine kernel reducing `n_part = ceil(k_split / 4)` partials per token into `y[t, 0..3071]` (with residual add if needed).

---

## 3. Family C: `HUF_PAIR` Routed MoE Batched Unique-Expert Kernels

Both kernels consume the token-bucketed unique-expert tables produced by `nc16_moe_group_experts_k` (`u_tok_ids`, `u_slot_ids`, `u_weights` of shape `[max_u, 16]`) plus a 64-byte-aligned `batch_desc[n_items, 16]` `i32` descriptor array (matching `v5`'s `batch_desc` dispatch contract while reading `v6` `HUF_PAIR` 64-bit `slab_pool` offsets). All 64-bit slab bases are hoisted into SGPR pairs once per WG (zero 32-bit VGPR wrap on the 10 GiB slab pool; zero in-loop `v_readfirstlane_b32`).

### C1. `nc16_v6_huf_pair_w1_verify_k_batch` (Gate/Up `768 -> 4096` + Clamped ReLU2)

#### Grid & Workgroup
- `workgroup_size = (256, 1, 1)` (8x wave32 = 4 groups of 64 rows per WG; 16,384 B exact `b64` LDS LUT -> 16/16 waves/SIMD = 100% occ, 0 LDS bank conflicts).
- `grid = (16, n_items, 1)`.
  - Config arg: `(%n_items)`.

#### Launch Arguments (Exact Order)

| # | Name | Type | Description / Shape / Bounds |
|---|---|---|---|
| 0 | `n_tokens_arg` | `index` (`u64`) | Active token count `K_tok` (`1..16`) |
| 1 | `n_slots_arg` | `index` (`u64`) | Top-K router slots per token (e.g. `6`, range `1..16`) |
| 2 | `max_u_arg` | `index` (`u64`) | Capacity of unique-expert tables (`u_idx < max_u_arg`) |
| 3 | `total_sc_grps_arg` | `index` (`u64`) | Total scale groups in `w1_scales` (`n_unique_experts * 64`) |
| 4 | `lat_in_arg` | `buffer` | Shared latent input `[n_tokens, 768]` `f32` (viewed as `[n_tokens, 24, 8, 4]`) |
| 5 | `u_tok_ids_arg` | `buffer` | Bucketed token IDs `[max_u, 16]` `i32` |
| 6 | `u_slot_ids_arg` | `buffer` | Bucketed router slot IDs `[max_u, 16]` `i32` |
| 7 | `batch_desc_arg` | `buffer` | 64 B per-item descriptors `[n_items, 16]` `i32` (see table below) |
| 8 | `lut_arg` | `buffer` | Concatenated `HUF_PAIR` `u16` LUT pool (indexed via `lut_off` 64-bit byte offset) |
| 9 | `slab_pool_arg` | `buffer` | 10 GiB `v6` `HUF_PAIR` weight slab pool (64-bit byte offsets `oc_off`, `gb_off`, `st_off`) |
| 10 | `w1_scales_arg` | `buffer` | E8M0 scales `[total_sc_grps, 24, 64]` `u8` (64 groups/expert) |
| 11 | `h_out_arg` | `buffer` | Clamped ReLU2 activations `[n_tokens, n_slots, 4096]` `f32` |

#### `batch_desc[item, 0..15]` (`i32`, 64 B) for `w1`

| Word | Field | Meaning |
|---|---|---|
| `[0]` | `n_alive` | Alive rows for this expert (`0..4096`; `0` or `wg_x*256 >= n_alive` cleanly skips WG) |
| `[1]` | `n_grp` | Alive 64-row groups (`ceil(n_alive / 64)`, informational) |
| `[2]` | `u_idx` | Row index into `u_tok_ids` / `u_slot_ids` (`0..max_u-1`) |
| `[3]` | `base_e8m0` | Expert's base E8M0 exponent threshold (`sc > base_e8m0` selects bank 1 `+1024`) |
| `[4]` | `flags` | `bit 0`: `1` = scatter via `oc[row]`, `0` = identity `out_col = row` |
| `[5]` | `stream_u16_len` | Stream length in `u16` elements (`< 256` cleanly skips WG) |
| `[6..7]` | `oc_off_lo/hi` | 64-bit byte offset of `oc [n_alive] u16` in `slab_pool` |
| `[8..9]` | `gb_off_lo/hi` | 64-bit byte offset of `gb [n_grp] u32` in `slab_pool` |
| `[10..11]` | `st_off_lo/hi` | 64-bit byte offset of `stream [stream_u16_len] u16` in `slab_pool` |
| `[12]` | `sc_grp_base` | Group index offset in `w1_scales` (`expert_cache_slot * 64`) |
| `[13..14]` | `lut_off_lo/hi` | 64-bit byte offset of expert's `[2048] u16` LUT (4 KiB) in `lut_arg` |
| `[15]` | `m_cnt` | Number of tokens routed to this expert (`1..16`; specialized fast paths `m=1`, `<=4`, `<=8`, `<=16`) |

---

### C2. `nc16_v6_huf_pair_w2_zskip_verify_k_batch` (Down `4096 -> 768` Union-Active Z-Skip)

#### Grid & Workgroup
- `workgroup_size = (256, 1, 1)` (8x wave32 = 512 columns/WG, up to 2 active columns/thread; 18,432 B LDS = 16 KiB `b64` LUT + 2 KiB `lds_sum` -> 14/16 waves/SIMD = 87.5% occ, 0 LDS bank conflicts).
- `grid = (8, n_items, 1)`.
  - Config arg: `(%n_items)`.

#### Launch Arguments (Exact Order)

| # | Name | Type | Description / Shape / Bounds |
|---|---|---|---|
| 0 | `n_tokens_arg` | `index` (`u64`) | Active token count `K_tok` (`1..16`) |
| 1 | `n_slots_arg` | `index` (`u64`) | Top-K router slots per token (e.g. `6`, range `1..16`) |
| 2 | `max_u_arg` | `index` (`u64`) | Capacity of unique-expert tables (`u_idx < max_u_arg`) |
| 3 | `max_sc_slots_arg` | `index` (`u64`) | Leading dim of `w2_scales_t` (`1..64`) |
| 4 | `h_in_arg` | `buffer` | Post-ReLU2 hidden activations `[n_tokens, n_slots, 4096]` `f32` |
| 5 | `u_tok_ids_arg` | `buffer` | Bucketed token IDs `[max_u, 16]` `i32` |
| 6 | `u_slot_ids_arg` | `buffer` | Bucketed router slot IDs `[max_u, 16]` `i32` |
| 7 | `u_weights_arg` | `buffer` | Bucketed router weights `[max_u, 16]` `f32` |
| 8 | `batch_desc_arg` | `buffer` | 64 B per-item descriptors `[n_items, 16]` `i32` (see table below) |
| 9 | `lut_arg` | `buffer` | Concatenated `HUF_PAIR` `u16` LUT pool (indexed via `lut_off` 64-bit byte offset) |
| 10 | `w2_scales_t_arg` | `buffer` | Transposed packed E8M0 scales `[max_sc_slots, 128, 24, 32]` `u8` (viewed as `[max_sc_slots, 128, 24, 2, 4]` `i32`) |
| 11 | `slab_pool_arg` | `buffer` | 10 GiB `v6` `HUF_PAIR` weight slab pool (64-bit byte offsets `g64_off`, `cl_off`, `st_off`) |
| 12 | `slot_out_arg` | `buffer` | Per-WG partial outputs `[n_tokens, n_slots * 8, 768]` `f32` (indexed at `[t, slot * 8 + wg_x, 0..767]`) |

#### `batch_desc[item, 0..15]` (`i32`, 64 B) for `w2`

| Word | Field | Meaning |
|---|---|---|
| `[0]` | `u_idx` | Row index into `u_tok_ids` / `u_slot_ids` / `u_weights` (`0..max_u-1`) |
| `[1]` | `base_e8m0` | Expert's base E8M0 exponent threshold (`sc > base_e8m0` selects bank 1 `+1024`) |
| `[2]` | `stream_u16_len` | Stream length in `u16` elements (`< 4` triggers zero-fill of `slot_out[t, slot*8 + wg_x, 0..767]` for all `m_cnt` tokens!) |
| `[3]` | `sc_slot` | Cache slot index in `w2_scales_t` (`0..max_sc_slots-1`) |
| `[4..5]` | `g64_off_lo/hi` | 64-bit byte offset of `g64 [64] u32` in `slab_pool` |
| `[6..7]` | `cl_off_lo/hi` | 64-bit byte offset of `col_len [4096] u8` in `slab_pool` |
| `[8..9]` | `st_off_lo/hi` | 64-bit byte offset of `stream [stream_u16_len] u16` in `slab_pool` |
| `[10]` | `m_cnt` | Number of tokens routed to this expert (`1..16`; `m_cnt == 1` takes exact `b33e25d` `huf_v3` fast path; `m_cnt > 1` decodes each active column once per 4-token block) |
| `[11..12]` | `lut_off_lo/hi` | 64-bit byte offset of expert's `[2048] u16` LUT (4 KiB) in `lut_arg` |
| `[13..15]` | `reserved` | `0` |

#### `w2` Combine Pass
- Identical to `v5`/`v6` `w2_zskip`: reduce `slot_out[t, 0 .. n_slots*8 - 1, 0..767]` across `n_slots * 8` partials per token (e.g. `48` partials for `top_k = 6`).
- Inactive / empty-stream descriptors (`stream_u16_len < 4`) explicitly zero `slot_out[t, slot*8 + wg_x, 0..767]` so C++ does NOT need a separate memset pass on `slot_out`.

---

## 4. Static Verification Cards (`gfx1151`, `hrx-loom 0.3.0`, CPU-Only)

Compiled with:
1. Sanitizer gate: `loom-compile kernels/gpu/nc16_verify_k_v6.loom --target=amdgpu:gfx1151 --sanitizer=all --compile-report=text-summary` -> **rc=0, 0 errors, 0 hazards, 0 spills, 0 private bytes, 0 LDS bank conflicts, peak RSS 484.5 MiB**.
2. Production build: `loom-compile kernels/gpu/nc16_verify_k_v6.loom --target=amdgpu:gfx1151 --compile-report=details` + `loom_kernel_card.py` + `llvm-objdump -d` + `llvm-readelf --notes` -> **rc=0, 0 `scf.while`, 0 spills, 0 hazards, 0 LDS bank conflicts**.

| Export | WG | Instrs | Code | VGPR | SGPR | LDS B | Occ (waves/SIMD) | Spills / Priv B | Hazards | Bank Conflicts | Objdump Full Drains (`lgkm0`/`vm0`) | Pure `s_load->lgkm0` | Report Drains / Partial | `v_readfirstlane` (in-loop) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `nc16_v6_shk2_verify_k4` | 128 | 2,253 | 12.4 KiB | 77 | 84 | 8,192 | 16/16 (100%) | 0 / 0 B | 0 | 0 | 54 (31/23) | 4 | 71 / 20 | 4 (0) |
| `nc16_v6_shk2_verify_k8` | 128 | 2,918 | 15.6 KiB | 81 | 104 | 8,192 | 16/16 (100%) | 0 / 0 B | 0 | 0 | 84 (49/35) | 2 | 117 / 28 | 4 (0) |
| `nc16_v6_shk2_verify_k16` | 128 | 4,357 | 21.7 KiB | 112 | 82 | 8,192 | 12/16 (75%) | 0 / 0 B | 0 | 0 | 130 (69/61) | 1 | 195 / 93 | 4 (0) |
| `nc16_v6_dwz48_w2_zskip_verify_k` | 256 | 7,816 | 44.3 KiB | 238 | 48 | 12,288 | 6/16 (37%) | 0 / 0 B | 0 | 0 | 106 (55/51) | 0 | 108 / 395 | 1 (0) |
| `nc16_v6_huf_pair_w1_verify_k_batch` | 256 | 3,405 | 17.1 KiB | 57 | 100 | 16,384 | 16/16 (100%) | 0 / 0 B | 0 | 0 | 78 (63/15) | 34 | 137 / 18 | 8 (0) |
| `nc16_v6_huf_pair_w2_zskip_verify_k_batch` | 256 | 2,730 | 14.8 KiB | 87 | 90 | 18,432 | 14/16 (87%) | 0 / 0 B | 0 | 0 | 83 (55/32) | 2 | 92 / 26 | 10 (0) |

---

## 5. Live 1-CB Batched Verify-K Extensions (21 Additional Exports, 27 Total)

To read the dense `4.27 GiB` weights **once per `verify_k` call** inside a single command buffer (`1` submit / `1` wait on cache-hot steps), `kernels/gpu/nc16_verify_k_v6.loom` adds 21 exports covering multi-tensor SHK2, K-split SHK2, cooperative DWZ-48, weighted Penumbra screening, batched micro-ops, GPU Top-10 routing/bucketing, VGPR-resident multi-step GDP, and GPU-side transpose/snapshot helpers:

| Family | Export(s) | Grid / WG | Purpose & Static Card (`gfx1151`, `0` spills / `0` priv B / `0` hazards) |
|---|---|---|---|
| **A2. Multi-tensor SHK2** | `nc16_v6_shk2_multi_vk4`, `vk8`, `vk16` | `(ceil(tot_grps/2), gy, 1)` / `128` | Fused GDP/DSA in-proj (`146` WGs). `vk4` reads row-major `x`; `vk8`/`vk16` read K$-conflict-free `x_T[k16, 4, kt, 4]` (`1,394 / 1,497 / 1,829` insns, `45 / 49 / 61` VGPR, `100%` occ). |
| **A3. K-split SHK2** | `nc16_v6_shk2_ksplit_vk4`, `vk8`, `vk16` | `(ceil(tot_grps/2), ks, gz)` / `128` | K-split dense projections (`moe_gate`, `moe_down`, `gdp_wo`, `dsa_wo`, `shared_w1`, `moe_up`, `mlp_w1`). `vk4` reads row-major `x`; `vk8`/`vk16` read `x_T` (`2,646 / 2,831 / 3,490` insns, `51 / 55 / 69` VGPR, `100%` occ). |
| **B2. Cooperative DWZ-48** | `nc16_v6_dwz48_w2_zskip_vk4`, `vk8`, `vk_fast` | `(80, gy, 1)` / `128, 256, 512` | Union-active column compaction + LDS weight broadcast (`2 / 4 / 8` 64-lane groups x `2` tokens = `kt=4 / 8 / 16`; `13.4 / 21.6 / 38.0 KiB` LDS, `56%` occ, `0` global RMW). |
| **D. Weighted Penumbra** | `nc16_v6_pen_screen_w_k4`, `k8`, `k16` | `(200, gy, 1)` / `64` | Weighted Cauchy-Schwarz Phase A screen (`wrad` + `inv_d`). `k4` reads row-major `x` (`976` insns, `100%` occ); `k8`/`k16` read `x_T` (`1,408` insns `100%` occ / `2,683` insns `75%` occ). Runtime dispatches `k4` (`K<=4`) and 1-2 overlapped `k8` `[200x1]` halves (`K=5..16`). |
| **E. Batched micro-ops** | `nc16_v6_ksplit_combine_vk`, `nc16_v6_hc_read_norm_vk`, `nc16_v6_w2_combine_rmsnorm_vk`, `nc16_v6_vec_add_write_streams_vk`, `nc16_v6_write_streams_vk` | `(gx, K, 1)` / `64..256` | Multi-token combine (modes 0/1/2/4), HC read+RMSNorm, MoE W2 combine+RMSNorm, fused residual add+HC stream write (`93-100%` occ). |
| **F. GPU Top-10 router** | `nc16_v6_vk_gpu_route_bucket` | `(1, 1, 1)` / `256` | Wave-parallel 0-barrier Top-K selection (`8` wave32s in parallel, exact sequential `sum_s`, `ExactExpfClamped60`), LPT descending `m_cnt` sort, parallel residency check + `e8m0`/`w1`/`w2` descriptor emission (`7,328 B` LDS, `100%` occ). |
| **G. Multi-step GDP** | `nc16_v6_gdp_step_vk` | `(24, 1, 1)` / `256` | 1-dispatch VGPR-resident multi-step GDP update over packed `gdp_in_all[K, 18624]` (1x `S` R/W instead of `Kx`; `6,960 B` LDS, `165` VGPR, `56%` occ). |
| **H. GPU helpers** | `nc16_v6_copy_vec4_vk`, `nc16_v6_transpose_x_vk` | `(n_wg, 1, 1)` / `256` | GPU-side `0.26 ms` `30.19 MiB` GDP anchor snapshot/restore (`30` insns, `100%` occ) and `~1.6 us` `x[K, k4, 4] -> x_T[k4, kt_pad, 4]` transpose (`81` insns, `100%` occ). |

- `nc16_v6_huf_pair_w2_zskip_verify_k_batch` was upgraded to 4-branch 1x-weight-decode (`m==1`, `2<=m<=4`, `5<=m<=8`, `9<=m<=16`) with 4-wave LDS reduction (`20,480 B` LDS, `115` VGPR, `75%` occ, `0` spills / `0` priv B / `0` hazards).
- Sanitizer gate: `NC16_HAL_ASAN=1 tests/run_v6_sanitizer_1wg.py --all` -> **27/27 clean** (`0` sanitizer events across all 24 non-legacy exports; `llvm-nm runtime/build/kernels/*.hsaco` confirms **0** sanitizer symbols in deployed binaries).
