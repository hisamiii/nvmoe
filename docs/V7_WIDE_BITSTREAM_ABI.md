# `v7.nc16` Lossless `b128` Wide-Bitstream & `nc16_v7_wide_bitstream.loom` C++ Drop-In ABI Specification

Target: `amdgpu:gfx1151` (AMD Strix Halo, RDNA 3.5, native `wave32`, `@v7_w32`).
Generator: `kernels/gpu/gen_v7_wide_loom.py` -> `kernels/gpu/nc16_v7_wide_bitstream.loom` (7 exports, 0 `scf.while`, 0 spills, 0 hazards, 0 LDS bank conflicts, 0 `global_load_u16`/`u8`, `b128` dominant `70.0%..78.6%`, `MLP = 4/4` in every hot loop).
Codec & Repacker: `packer/v7_wide_codec.py`, `packer/pack_v7_repack.py`, verified by `tests/test_v7_wide_codec.py` (`0` bit flips / `0.0 ULP` exact BF16 & MXFP4 round-trip, strictly `<= v6` bytes).

---

## 1. Archive & Wire Format Deltas (`v6.nc16` -> `v7.nc16`)

`v7.nc16` is 100% strictly lossless (`0.0 ULP`, `0` bit flips) and strictly smaller than `v6.nc16` on every section while aligning every DRAM-bound weight stream to `512 B/insn` coalesced `wave32` `global_load_b128` (`16 B/lane * 32 lanes = 512 B`).

### Header, Extension, Slab & Tensor Flags

| Scope | Flag Name | Value | Meaning |
|---|---|---|---|
| Header (`hdr.flags` / `v6_ext.v6_flags`) | `NC16_HDR_FLAG_V7_WIDE_B128` | `0x01000000` | Archive contains `v7` wave32 `b128` wide bitstreams |
| Header | `NC16_HDR_FLAG_V7_SLAB_ALIGN512` | `0x02000000` | Expert slabs & `w1`/`w2` extents aligned to `512 B` (vs `v6` `4096 B`) |
| Header | `NC16_HDR_FLAG_V7_TBL_ALIGN64` | `0x04000000` | `NCV6` table records aligned to `64 B` (vs `v6` `4096 B`) |
| Header | `NC16_HDR_FLAG_V7_PER_LAYER_SHK2` | `0x08000000` | Per-layer custom `SHK2` tables built (`--per-layer-shk2`) |
| Header | `NC16_HDR_FLAG_V7_ZIPF_ORDER` | `0x10000000` | Verified non-identity Zipf `order_table` present |
| Slab (`slab.flags` `u16`) | `NC16_SLAB_FLAG_V7_W1_B128` | `0x0100` | `HUF_PAIR W1` uses wave32 `b128` records + 64 B odd plane |
| Slab (`slab.flags` `u16`) | `NC16_SLAB_FLAG_V7_W2Z_B128` | `0x0200` | `HUF_PAIR W2_ZSKIP` has `16 B` EOF zero sentinel for 4B-aligned `b128` |
| Slab (`slab.flags` `u16`) | `NC16_SLAB_FLAG_V7_ALIGN512` | `0x0400` | Slab / `w1` / `w2` aligned to `512 B`, `W2V6.stream_off` aligned to `64 B` |
| Tensor Desc (`td.flags` `u16`) | `NC16_TD_FLAG_V7_SHK2_B128` | `0x0100` | `SHK2_4W` `s1` bitstream uses wave32 `b128` records + `wave_off` |
| Tensor Desc (`td.flags` `u16`) | `NC16_TD_FLAG_V7_SM6_B128` | `0x0200` | `SHK2_4W` `sm6` uses wave32 `k64` bank-staggered `b128` blocks |

### Payload Layouts

1. **`SHK2_4W` `s0` Metadata (Dense BF16)**:
   - `init_st [N, 3] u16` (6 B/row, loaded on GPU via ONE `global_load_b64` with zero `u16` loads).
   - `orig_row [N] u32` (row scatter map).
   - `wave_off [ceil(N/32) + 1] u32` (replaces `v6`'s `group_base [ceil(N/64)] u32`; loaded as a single `(w_start, w_end)` `global_load_b64` pair).
   - `base_sorted [1 | N | K] u8` (exponent shift base for CONST/ROW/COL).
2. **`SHK2_4W` `s1_v7` Bitstream (`tlog=11`, MSB-first, 4-way tANS)**:
   - Splits each 64-row `v6` group into two 32-row `wave32` lockstep sub-groups (`n_waves = ceil(N / 32)`).
   - For wave `w`, `ml = (wave_off[w + 1] - wave_off[w]) >> 5` (`u32` words/lane):
     - `n_full = ml >> 2` coalesced `b128` records: `[rec][lane 0..31][4 u32]` (`512 B/rec`, stride `512 B`).
     - `rem = ml & 3` (`0..3`) coalesced `b32` tail planes: `[t][lane 0..31]` (`128 B/plane`).
   - Terminated by a `128 B` (`32 x u32`) zero sentinel at EOF (`V7_SHK2_SENTINEL_U32 = 32`, vs `v6` `512 B`).
   - Strictly `<= v6` bytes because `max_len(wave_lo) + max_len(wave_hi) <= 2 * max(max_len(wave_lo), max_len(wave_hi))`.
3. **`SHK2_4W` `sm6_v7` Bank-Staggered `k64` `b128` Blocks (Dense BF16)**:
   - Transposes `v6`'s `[n_grp64][k16][3][64] u32` into per-wave32 `k64` blocks `[n_waves][k16 // 4][3][32][4] u32` (`1,536 B/block` = `3 x 512 B` coalesced `b128` slabs; stride `384 B/tile` per wave).
   - Packed tile word order inside the 3 slabs (`s0[0..3]`, `s1[0..3]`, `s2[0..3]` per lane):
     - Slab 0 (`offset +0`): `[t0_p0, t0_p1, t0_p2, t1_p0]` (tile 0 is immediately decodable as soon as slab 0 returns).
     - Slab 1 (`offset +512`): `[t1_p1, t1_p2, t2_p0, t2_p1]`.
     - Slab 2 (`offset +1024`): `[t2_p2, t3_p0, t3_p1, t3_p2]`.
   - For arbitrary `K % 64 != 0` in `v7_wide_codec.py`, optional `rem_k16 = k16 % 4` trailing tiles follow as `[rem_k16][3][32] u32`. All GPU kernels assume `K % 64 == 0` (`K in {768, 3072, 4096, 12288}` on NemoChonk).
   - Exact same byte count as `v6` when `N % 64 == 0`, strictly smaller when `N % 64 in 1..32`.
4. **`SHK2_4W` K-Split Checkpoints (`chk [k_split, tot_rows, 2] i32`)**:
   - Produced by `build_shk2_v7_ksplit_checkpoints` on `k64` block boundaries (`b_per = ceil(n_k64 / k_split)`, `b_s = ks * b_per`).
   - `ck0 = st0 | (st1 << 11) | ((st2 & 1023) << 22)`.
   - `ck1 = ((st2 >> 10) & 1) | (st3 << 1) | (bit_rem << 12) | (word_idx << 17)`.
   - `word_idx` indexes the per-lane logical `u32` stream (`rec0 = word_idx >> 2`, `sub0 = word_idx & 3`, `bit_rem in 0..31`).
5. **`HUF_PAIR W1` `v7` Bitstream (MoE MXFP4, `768 -> 4096`)**:
   - Wave32 lockstep sub-groups (`n_waves = ceil(n_alive / 32)`), `wave_off [n_waves + 1] u32` in `u16` elements (`ml_u16 = (wave_off[w+1] - wave_off[w]) >> 5`).
   - `n_full = ml_u16 >> 3` coalesced `b128` records: `[rec][lane 0..31][8 u16 = 4 u32]` (`512 B/rec`).
   - `rem_u32 = (ml_u16 & 7) >> 1` coalesced `b32` tail planes (`128 B/plane`).
   - Optional `has_odd = ml_u16 & 1` packed `64 B` plane (`16 u32`, lane `l` occupies halfword `l & 1` of `u32[l >> 1]`, loaded via `global_load_b32` with zero `global_load_u16`).
   - Terminated by `64 B` (`32 x u16`) zero sentinel (`V7_HUF_W1_SENTINEL_U16 = 32`, vs `v6` `512 B`).
   - Scales: `w1_scales [max_slots, 4096, 6] i32` (`24 B/row`, `98,304 B/slot` matching `V7HufW1Payload.scales_sorted`, preloaded once per row via `1x b128 + 1x b64`).
6. **`HUF_PAIR W2_ZSKIP` `v7` Bitstream (MoE MXFP4, `4096 -> 768`)**:
   - Zero-copy column-contiguous `u16` bitstream with `16 B` (`8 x u16`) EOF zero sentinel (`V7_HUF_W2Z_SENTINEL_U16 = 8`).
   - GPU issues 4B-aligned `global_load_b128` at `al_bo = (off_u16 & ~1) * 2`, clamped to `safe_max_off = stream_u16_len * 2 - 16`.
   - When `off_u16 & 1 != 0`, a one-time prologue `v_alignbit_b32(..., 16)` aligns the 96-bit LSB-first reservoir (`ba = 80`, `cw0 = w3`, `crem = 1`), after which every refill is a pure 4B-aligned `global_load_b128`.
   - `W2V6` header `stream_off` aligned to `64 B` (`NC16_V7_W2_STREAM_ALIGN`), and `w2_pg` page-table entries padded with `0xFFFF` if the 16 B sentinel crosses a 4 KiB page boundary.

---

## 2. Exported Kernels & Launch ABIs (`kernels/gpu/nc16_v7_wide_bitstream.loom`)

All 7 kernels target `amdgpu:gfx1151` (`wave32`), hoist all 64-bit slab/dense base pointers into SGPR pairs outside hot loops (`0` in-loop `v_readfirstlane_b32` in every decode loop), emit `0` `global_load_u16`/`u8` anywhere, and sustain `MLP = 4` `global_load_b128` in every hot loop.

---

### Kernel 1: `nc16_v7_shk2_multi_b128` (Multi-Tensor Fused Dense BF16 GEMV)

- **Grid & WG**: `workgroup_size = (128, 1, 1)` (4x wave32/WG, `8,192 B` LDS -> `16/16` waves/SIMD), `grid = (ceil(tot_waves / 4), 1, 1)`. Config arg: `(%n_wg_x)`.
- **Hot loop**: At top of every `k64` block, `@v7_shk2_blk_fetch_sm6_s1` issues `3x sm6_v7 b128` (`offset 0, 512, 1024`) + `1x s1_v7 b128` prefetch (`pw`) in a single 4x `global_load_b128 ... slc` burst (`2,048 B`, `MLP = 4`).

#### Launch Arguments (Exact Order)

| # | Name | Type | Description / Shape / Bounds |
|---|---|---|---|
| 0 | `n_tensors_arg` | `index` (`u64`) | Number of fused tensors `nt` (`1..16`, sharing `K` and `lut`) |
| 1 | `k_arg` | `index` (`u64`) | Input cols `K` (`64..65536`, multiple of 64) |
| 2 | `tot_y_arg` | `index` (`u64`) | Total output elements across all fused tensors (`1..4194304`) |
| 3 | `tot_waves_arg` | `index` (`u64`) | Total wave32 count across all fused tensors |
| 4 | `dense_bytes_arg` | `index` (`u64`) | Byte size of `dense_arg` arena (informational / bounds) |
| 5 | `x_arg` | `buffer` | Input activation `[K]` `f32` (viewed as `[K/16, 16]` `f32`) |
| 6 | `tdesc_arg` | `buffer` | 64 B tensor descriptors `[nt, 16]` `i32` (read via `vector<4xi32>` `b128`; see table below) |
| 7 | `dense_arg` | `buffer` | Dense weight arena (64-bit offsets stored as `byte_off >> 6` in `tdesc`) |
| 8 | `y_arg` | `buffer` | Output `[tot_y]` `f32` (written at `y_off + orig_row[row]`) |

#### `tdesc[t, 0..15]` (`i32`, 64 B, 16-byte aligned)

| Word | Field | Meaning |
|---|---|---|
| `[0]` | `wave_start` | Inclusive starting global wave32 index for tensor `t` |
| `[1]` | `wave_end` | Exclusive ending global wave32 index (`tdesc[nt-1, 1] == tot_waves`) |
| `[2]` | `n_out` | Output rows `N` of tensor `t` |
| `[3]` | `y_off` | Starting element offset in `y` / `partial[ks]` |
| `[4]` | `shift_mode` | `0`: CONST (`base[0]`), `1`: ROW (`base[row]`), `2`: COL (`base[j*16..j*16+15]`) |
| `[5]` | `s1_words` | Informational `s1` length in `u32` words |
| `[6]` | `ist_off64` | `init_st` byte offset `>> 6` inside `dense_arg` (64 B aligned) |
| `[7]` | `orow_off64` | `orig_row` byte offset `>> 6` inside `dense_arg` |
| `[8]` | `wave_off_off64` | `wave_off [n_waves+1]` byte offset `>> 6` inside `dense_arg` |
| `[9]` | `base_off64` | `base_sorted` byte offset `>> 6` inside `dense_arg` |
| `[10]` | `s1_off64` | `s1_v7` bitstream byte offset `>> 6` inside `dense_arg` |
| `[11]` | `sm6_off64` | `sm6_v7` blocks byte offset `>> 6` inside `dense_arg` |
| `[12]` | `chk_row_off` | Row base offset in `chk[ks, tot_rows, 2]` (used by `ksplit_b128`) |
| `[13]` | `lut_off64` | 8 KiB `tlog=11` SHK2 LUT byte offset `>> 6` inside `dense_arg` (read from `tdesc[0, 13]`) |
| `[14..15]` | `reserved` | `0` |

---

### Kernel 2: `nc16_v7_shk2_ksplit_b128` (Unified Single/Multi-Tensor K-Split Dense BF16 GEMV)

- **Grid & WG**: `workgroup_size = (128, 1, 1)` (`8,192 B` LDS -> `16/16` waves/SIMD), `grid = (ceil(tot_waves / 4), k_split, 1)`. Config args: `(%n_wg_x, %k_split)`.
- **Split granularity**: Exact `k64` block boundaries (`b_per = ceil(n_k64 / k_split)`, `b_s = min(ks * b_per, n_k64)`, `b_e = min(b_s + b_per, n_k64)`). Reconstructs the exact 96-bit MSB-first reservoir + pipelined `b128` cache from `chk[ks, chk_row_off + row, 0..1]`.

#### Launch Arguments (Exact Order)

| # | Name | Type | Description / Shape / Bounds |
|---|---|---|---|
| 0 | `n_tensors_arg` | `index` (`u64`) | Number of fused tensors `nt` (`1..16`) |
| 1 | `k_arg` | `index` (`u64`) | Input cols `K` (`64..65536`, multiple of 64) |
| 2 | `tot_y_arg` | `index` (`u64`) | Total output elements per K-split (`1..4194304`) |
| 3 | `tot_rows_arg` | `index` (`u64`) | Total rows across `chk` (`1..4194304`) |
| 4 | `dense_bytes_arg` | `index` (`u64`) | Byte size of `dense_arg` arena |
| 5 | `x_arg` | `buffer` | Input activation `[K]` `f32` |
| 6 | `tdesc_arg` | `buffer` | 64 B tensor descriptors `[nt, 16]` `i32` (same layout as Kernel 1) |
| 7 | `chk_arg` | `buffer` | K-split checkpoints `[k_split, tot_rows, 2]` `i32` |
| 8 | `dense_arg` | `buffer` | Dense weight arena |
| 9 | `partial_arg` | `buffer` | Partial outputs `[k_split, tot_y]` `f32` (combine with standard K-split reduce) |

---

### Kernel 3: `nc16_v7_huf_pair_w1_b128` (Batched MoE MXFP4 W1 `768 -> 4096` + Clamped ReLU2)

- **Grid & WG**: `workgroup_size = (256, 1, 1)` (8x wave32 = 256 rows/WG, `16,384 B` exact `b64` LDS LUT -> `16/16` waves/SIMD, 0 LDS bank conflicts via `1x b128` + `ds_bpermute_b32` transpose + stride-1 `ds_store_b64`). `grid = (16, n_items, 1)`. Config arg: `(%n_items)`.
- **Hot loop**: Preloads all 24 E8M0 scales once in prologue (`1x b128 + 1x b64`). Issues 4-record `2,048 B` `global_load_b128 ... slc` bursts (`@v7_ld_4x_b128_sgpr_raw`, `MLP = 4/4`).

#### Launch Arguments (Exact Order)

| # | Name | Type | Description / Shape / Bounds |
|---|---|---|---|
| 0 | `max_slots_arg` | `index` (`u64`) | Capacity of `w1_scales` / `h_out` slots (`1..32`) |
| 1 | `slab_bytes_arg` | `index` (`u64`) | Byte size of `slab_arg` pool |
| 2 | `lat_in_arg` | `buffer` | Shared latent input `[768]` `f32` (viewed as `[24, 8, 4]` `f32`) |
| 3 | `w1_desc_arg` | `buffer` | 48 B per-item descriptors `[n_items, 12]` `i32` (see below) |
| 4 | `dense_arg` | `buffer` | LUT arena containing expert `HUF_PAIR` `[2048] u16` LUTs (4 KiB each, 64 B aligned) |
| 5 | `slab_arg` | `buffer` | `v7` expert slab pool (64-bit offsets stored as `byte_off >> 6`) |
| 6 | `w1_scales_arg` | `buffer` | Sorted E8M0 scales `[max_slots, 4096, 6]` `i32` (`98,304 B/slot`) |
| 7 | `h_out_arg` | `buffer` | Output clamped ReLU2 activations `[max_slots, 4096]` `f32` |

#### `w1_desc[item, 0..11]` (`i32`, 48 B)

| Word | Field | Meaning |
|---|---|---|
| `[0]` | `slot` | Active expert slot index (`0..max_slots-1`) |
| `[1]` | `n_alive` | Alive rows (`0..4096`; `wg_x*256 >= n_alive` skips cleanly) |
| `[2]` | `base_e8m0` | Base E8M0 threshold (`sc > base_e8m0` selects LUT bank 1 `+1024`) |
| `[3]` | `sc_flag` | `bit 0`: `1` = scatter via `oc[row]`, `0` = identity |
| `[4]` | `lut_off64` | Expert `[2048] u16` LUT byte offset `>> 6` inside `dense_arg` |
| `[5]` | `oc_off64` | `orig_col [n_alive] u16` byte offset `>> 6` inside `slab_arg` (read via `b32`, 0 `u16` loads) |
| `[6]` | `wo_off64` | `wave_off [n_waves+1] u32` byte offset `>> 6` inside `slab_arg` |
| `[7]` | `st_off64` | `stream_v7` byte offset `>> 6` inside `slab_arg` |
| `[8]` | `stream_u16_len` | Stream length in `u16` elements (`< 32` skips WG cleanly) |
| `[9..11]` | `reserved` | `0` |

---

### Kernel 4: `nc16_v7_huf_pair_w2_zskip_b128` (Batched MoE MXFP4 W2_ZSKIP `4096 -> 768`)

- **Grid & WG**: `workgroup_size = (256, 1, 1)` (8x wave32 = 512 cols/WG, up to 2 active cols/thread; `18,432 B` LDS = 16 KiB `b64` LUT + 2 KiB `lds_sum` -> `14/16` waves/SIMD, 0 LDS bank conflicts). `grid = (8, n_items, 1)`. Config arg: `(%n_items)`.
- **Native RDNA 3.5 SALU float**: Wave-uniform router weight `rw` skip check computes `rw_sq = scalar.mulf %rw, %rw` -> native **`s_mul_f32`** on `gfx1151`.
- **Hot loop**: Issues all 4 scale `global_load_b128`s (`scA_q0, scA_q1, scB_q0, scB_q1`) in a single basic block (`MLP = 4/4`) alongside 4B-aligned `global_load_b128 ... slc` stream refills. Zero-fills `slot_out[slot*8 + wg_x, 0..767]` cleanly when `stream_u16_len < 8` or `rw == 0.0f`.

#### Launch Arguments (Exact Order)

| # | Name | Type | Description / Shape / Bounds |
|---|---|---|---|
| 0 | `max_slots_arg` | `index` (`u64`) | Capacity of active expert slots (`1..32`) |
| 1 | `slab_bytes_arg` | `index` (`u64`) | Byte size of `slab_arg` pool |
| 2 | `h_in_arg` | `buffer` | Post-ReLU2 hidden activations `[max_slots, 4096]` `f32` |
| 3 | `top_w_arg` | `buffer` | Router weights `[max_slots]` `f32` |
| 4 | `w2_desc_arg` | `buffer` | 48 B per-item descriptors `[n_items, 12]` `i32` (see below) |
| 5 | `dense_arg` | `buffer` | LUT arena (`[2048] u16` LUTs, 64 B aligned) |
| 6 | `slab_arg` | `buffer` | `v7` expert slab pool (`g64`, `col_len`, `stream`) |
| 7 | `w2_scales_t_arg` | `buffer` | Transposed packed E8M0 scales `[max_slots, 128, 24, 2, 4]` `i32` |
| 8 | `slot_out_arg` | `buffer` | Per-WG partial outputs `[max_slots * 8, 768]` `f32` |

#### `w2_desc[item, 0..11]` (`i32`, 48 B)

| Word | Field | Meaning |
|---|---|---|
| `[0]` | `slot` | Active expert slot index (`0..max_slots-1`) |
| `[1]` | `base_e8m0` | Base E8M0 threshold (`sc > base_e8m0` selects LUT bank 1 `+1024`) |
| `[2]` | `lut_off64` | Expert `[2048] u16` LUT byte offset `>> 6` inside `dense_arg` |
| `[3]` | `g64_off64` | `g64 [64] u32` byte offset `>> 6` inside `slab_arg` |
| `[4]` | `cl_off64` | `col_len [4096] u8` byte offset `>> 6` inside `slab_arg` (read via `b32`, 0 `u8` loads) |
| `[5]` | `st_off64` | `stream` byte offset `>> 6` inside `slab_arg` (with `16 B` EOF zero sentinel) |
| `[6]` | `stream_u16_len` | Stream length in `u16` elements (including 8-u16 sentinel; `< 8` zero-fills `slot_out`) |
| `[7..11]` | `reserved` | `0` |

---

### Kernels 5-7: `nc16_v7_shk2_verify_k{4,8,16}_b128` (Verify-K Multi-Token Dense BF16 Projections)

Exports:
- `nc16_v7_shk2_verify_k4_b128` (`kt = 4`, `16/16` waves/SIMD, `vgpr = 74`, `pipe` 4x `b128` burst)
- `nc16_v7_shk2_verify_k8_b128` (`kt = 8`, `16/16` waves/SIMD, `vgpr = 78`, `pipe` 4x `b128` burst)
- `nc16_v7_shk2_verify_k16_b128` (`kt = 16`, `12/16` waves/SIMD, `vgpr = 120`, `slim` `s1` + hoisted VMEM `b128` `x` loads)

- **Grid & WG**: `workgroup_size = (128, 1, 1)` (`8,192 B` LDS), `grid = (ceil(N / 128), ceil(n_tokens / kt), 1)`. Config args: `(%n_out, %n_tokens)`.
- **Drop-in compatibility with `v6` `nc16_v6_shk2_verify_k{4,8,16}`**: Exact same 16 launch argument slots, replacing `gb_arg` (`[ceil(N/64)] u32`) with `wo_arg` (`wave_off [ceil(N/32)+1] u32`), `stream_arg` with `s1_v7`, and `sm6_arg` with `sm6_v7` (`K` multiple of 64). Supports all 3 shift modes (`0`=CONST, `1`=ROW, `2`=COL) and all 4 `add_flag` modes (`0`=store, `1`=add, `2`=clamped_relu2 f32, `3`=bf16_round(clamped_relu2)).
- **Quad-at-a-time decode**: Decodes 4 BF16 weights (`1 x vector<4xf32>`) at a time and runs FP32 FMAs across all `kt` tokens before advancing to the next quad, saving 12 VGPRs vs full-tile decode and keeping exact `0.0 ULP` FP32 parity with `v6` K=1.

#### Launch Arguments (Exact Order)

| # | Name | Type | Description / Shape / Bounds |
|---|---|---|---|
| 0 | `n_arg` | `index` (`u64`) | Output rows `N` (`1..4194304`) |
| 1 | `k_arg` | `index` (`u64`) | Input cols `K` (`64..65536`, multiple of 64) |
| 2 | `n_tokens_arg` | `index` (`u64`) | Active token count `K_tok` (`1..256`) |
| 3 | `stream_len_arg` | `index` (`u64`) | Length of `stream` in `u32` words |
| 4 | `add_flag` | `i32` | `0`: store `acc`; `1`: `y += acc`; `2`: `clamped_relu2(acc)`; `3`: `bf16_round(clamped_relu2(acc))` |
| 5 | `shift_mode` | `i32` | `0`: CONST; `1`: ROW; `2`: COL |
| 6 | `base_len_arg` | `index` (`u64`) | Byte length of `base` buffer |
| 7 | `x_arg` | `buffer` | Input activations `[n_tokens, K]` `f32` |
| 8 | `lut_arg` | `buffer` | `tlog=11` SHK2 LUT `[2048]` `u32` (8 KiB) |
| 9 | `ist_arg` | `buffer` | Initial tANS states `[N, 3]` `u16` (read via `b64`, 0 `u16` loads) |
| 10 | `orow_arg` | `buffer` | Original output row scatter map `[N]` `u32` |
| 11 | `wo_arg` | `buffer` | `v7` per-wave32 stream word offsets `[ceil(N/32) + 1]` `u32` |
| 12 | `base_arg` | `buffer` | Exponent shift base table `[base_len]` `u8` |
| 13 | `stream_arg` | `buffer` | `v7` wave32 `b128` SHK2 bitstream `[stream_len]` `u32` |
| 14 | `sm6_arg` | `buffer` | `v7` wave32 `k64` bank-staggered `sm6` `[ceil(N/32), K/64, 3, 32, 4]` `u32` |
| 15 | `y_arg` | `buffer` | Output `[n_tokens, N]` `f32` (scattered via `orow[row]`) |

---

## 3. Static Verification Cards (`gfx1151`, `hrx-loom 0.3.0`, CPU-Only)

Verified with `HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 nice -n 19`:
1. **Sanitizer gate**: `loom-compile kernels/gpu/nc16_v7_wide_bitstream.loom --target=amdgpu:gfx1151 --sanitizer=all --compile-report=text-summary --output=/tmp/san/v7_wide/nc16_v7_wide_bitstream_san.hsaco` -> **rc=0, status=OK, `hazards=0`, `spills=0`, `private_memory=0 B`**.
2. **Production compile + IR dump + report**: `loom-compile kernels/gpu/nc16_v7_wide_bitstream.loom --target=amdgpu:gfx1151 --compile-report=details --dump-ir-before=scf-to-cfg --output=/tmp/v7_build/nc16_v7_wide_bitstream.hsaco` -> **rc=0, `scf.while = 0` (source & pre-SCF IR), `35/35` proven LDS `bank_service` rows `conflict-free` (`extra_rounds = 0`), `0` spills, `0` hazards**.
3. **Disassembly + ELF metadata + kernel card**: `llvm-objdump -d --mcpu=gfx1151`, `llvm-readelf --notes`, and `python3 scripts/loom_kernel_card.py kernels/gpu/nc16_v7_wide_bitstream.loom` -> **all 7 kernels agree across report, readelf, and objdump; 0 `UNVECTORIZED LOADS` flags; 0 `global_load_u16`/`u8`**.

| Export | WG | Instrs | Code | VGPR | SGPR | LDS B | Occ (waves/SIMD) | Spills / Priv B | Hazards | Bank Conflicts | VMEM `b128` Share | `u16`/`u8` Loads | Hot-Loop `MLP` (`b128`) | In-Loop `v_readfirstlane` | Native SALU `f32` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `nc16_v7_shk2_multi_b128` | 128 | 1,054 | 5.7 KiB | 75 | 64 | 8,192 | 16/16 (100%) | 0 / 0 B | 0 | 0 | 24/32 (75.0%) | 0 / 0 | 4/4 | 0 | - |
| `nc16_v7_shk2_ksplit_b128` | 128 | 1,292 | 6.9 KiB | 76 | 66 | 8,192 | 16/16 (100%) | 0 / 0 B | 0 | 0 | 25/35 (71.4%) | 0 / 0 | 4/4 | 0 | - |
| `nc16_v7_huf_pair_w1_b128` | 256 | 815 | 4.3 KiB | 75 | 48 | 16,384 | 16/16 (100%) | 0 / 0 B | 0 | 0 | 12/17 (70.6%) | 0 / 0 | 4/4 | 0 | - |
| `nc16_v7_huf_pair_w2_zskip_b128` | 256 | 1,324 | 7.1 KiB | 81 | 56 | 18,432 | 14/16 (87.5%) | 0 / 0 B | 0 | 0 | 11/14 (78.6%) | 0 / 0 | 4/4 | 0 (decode)* | `s_mul_f32` |
| `nc16_v7_shk2_verify_k4_b128` | 128 | 1,124 | 5.9 KiB | 74 | 58 | 8,192 | 16/16 (100%) | 0 / 0 B | 0 | 0 | 21/30 (70.0%) | 0 / 0 | 4/4 | 0 | - |
| `nc16_v7_shk2_verify_k8_b128` | 128 | 1,186 | 6.3 KiB | 78 | 76 | 8,192 | 16/16 (100%) | 0 / 0 B | 0 | 0 | 21/30 (70.0%) | 0 / 0 | 4/4 | 0 | - |
| `nc16_v7_shk2_verify_k16_b128` | 128 | 1,119 | 5.9 KiB | 120 | 64 | 8,192 | 12/16 (75.0%) | 0 / 0 B | 0 | 0 | 27/35 (77.1%) | 0 / 0 | 4/4 | 0 | - |

*\*Note: `nc16_v7_huf_pair_w2_zskip_b128` emits 1 `v_readfirstlane_b32` inside the 2-iteration compaction prologue (`p_tot` broadcast) and 0 inside the `bg`/`gi`/`lp` decode hot loop.*

### Real `v6.nc16` -> `v7.nc16` Lossless Repack Verification (`tests/test_v7_wide_codec.py`)

All 6 unit/integration tests pass with `0` bit flips (`0.0 ULP`) on synthetic + real `v6.nc16` model slices:
- Tables section (`64 B` vs `4096 B` align): `868,352 B -> 490,944 B` (`-377,408 B`, `-43.5%`).
- Dense SHK2 slice (`10` real tensors, `s1_v7` + `sm6_v7` wave32 `b128`): `44,497,184 B -> 44,259,488 B` (`-237,696 B`).
- Expert MoE HUF_PAIR slice (`3` real slabs, `512 B` align + `64 B` `W2V6` stream align): `7,847,936 B -> 7,819,264 B` (`-28,672 B`).
- Per-layer SHK2 table re-encode + Zipf `order_table` + `k_split` checkpoint direct `b128` decode: `0` bit flips (`0.0 ULP`).
