# NC16 v6 Unified Checkpoint Packer & Zero-Copy Loader Spec

**Branch:** `feat/v6-packer`  
**Target:** `NemoChonk-Nano-95B-A7B-MXFP4` (72 layers, 28 MoE layers, 512 experts/layer, 14,336 routed experts)  
**Baseline:** NC16-v5 (`39.51 GiB` routed + `5.206 GiB` dense = `~49 GiB` total)  
**Codecs:** BF16-SHK2-4W (dense) + MXFP4-HUF-PAIR (routed) from `results/SHANNON_FAST_CODEC_SHOOTOUT.md`  
**Hardware constraints:** 0% GPU, 0% NPU, <= 2.0 GiB packer RSS, CPU-only encode/decode verify

---

## 1. Headline Results (Measured on `flowz13`, 2026-12-25)

| Metric | v5 Baseline | v6 (this work) | Delta |
|---|---:|---:|---:|
| Dense BF16 size (proj. 429 tensors, 7.805 GiB raw) | `5.206 GiB` | **`5.152 GiB`** (10.56 b/wt) | **`-54 MiB`** |
| Dense BF16 size (shootout-calibrated, 1,055 tensors) | `5.206 GiB` | **`5.150 GiB`** (10.5506 b/wt) | **`-56 MiB`** |
| Routed MXFP4 size (proj. 14,336 experts) | `39.51 GiB` | **`38.57 GiB`** (zskip) | **`-940 MiB`** |
| Total projected (dense + expert + embed) | `~49 GiB` | **`45.22 GiB`** | **`-3.8 GiB`** |
| Bit-exact roundtrip (synthetic + real + file) | — | **`0` bit error** (62/62 tests) | — |
| Packer encode throughput (page-cache warm) | — | **`389 MB/s`** dense / **`101 MB/s`** expert | — |
| Full 95B repack ETA (at 245 MB/s combined) | — | **`~4.1 min`** | — |
| Packer peak RSS (16-expert + 4-tensor slice) | — | **`1.69 GiB`** (<= 2.0 GiB cap) | — |
| GPU / NPU usage during pack + test | — | **`0%` / `0%`** (`HIP_VISIBLE_DEVICES=""`) | — |
| Stray `/dev/kfd` / `/dev/accel` processes | — | **`0`** | — |

---

## 2. V6 Wire Format

### 2.1 Global Header (4096 B, `version=6`)

Same layout as v3/v4/v5 with `version=6`. A `nc16_v6_extension_t` (256 B) is carved from the header pad at **byte offset 304**:

| Field | Offset (within ext) | Description |
|---|---:|---|
| `penumbra_offset` | 0 | Integrated Penumbra lm_head section (0 = sidecar) |
| `penumbra_bytes` | 8 | Size of Penumbra section |
| `order_table_offset` | 16 | CoAct/Zipf expert ordering table |
| `order_table_bytes` | 24 | Size of ordering table |
| `order_table_count` | 32 | Number of u16 order entries |
| `v6_flags` | 36 | `NC16_HDR_FLAG_V6_*` mirror |
| `w2_chunk_bytes` | 40 | 512 KiB default w2 column-chunk size |
| `w1_split_align` | 44 | 4096 default split w1 extent alignment |
| `header_crc32c` | 48 | CRC32C of 4096 B header (field zeroed) |

Header flags (upper 16 bits of `hdr.flags`):
- `NC16_HDR_FLAG_V6_CRC32C` (`0x00040000`): CRC32C (Castagnoli) integrity
- `NC16_HDR_FLAG_V6_SPLIT_W1W2` (`0x00080000`): all slabs use split w1/w2 extents
- `NC16_HDR_FLAG_V6_W2_CHUNKED` (`0x00100000`): all slabs use 512 KiB w2 column chunks
- `NC16_HDR_FLAG_V6_ORDER_TABLE` (`0x00020000`): CoAct/Zipf ordering table present
- `NC16_HDR_FLAG_V6_PENUMBRA_INTEGRATED` (`0x00010000`): lm_head Penumbra inside .nc16

### 2.2 V6 Codec Table Records

New table format replacing the v5 544 B + 4096 B LUT record. Each record is a 32 B header followed by codec-specific metadata and the decode LUT:

```
nc16_v6_table_hdr_t (32 B):
  magic      u32   "NCV6" (0x3656434E)
  codec      u16   1=SHK2, 2=HUF_PAIR
  table_id   u16   referenced by tensor_desc.table_id / slab hdr
  meta_bytes u32   encoder metadata size
  lut_bytes  u32   decode LUT size
  crc32c     u32   CRC32C of meta||lut
  reserved   u32[3]
```

**SHK2 table** (`codec=1`): meta = `freq[64]u16 + cum[64]u16 + sym_slots[2048]u16` = 4352 B, LUT = `2048 u32` = 8192 B. Total record = 32 + 4352 + 8192 = **12,576 B**.

**HUF_PAIR table** (`codec=2`): meta = `len[2][64]u8 + code_rev[2][64]u16` = 384 B, LUT = `2048 u16` = 4096 B. Total record = 32 + 384 + 4096 = **4,512 B**.

One shared SHK2 table is built from ~24 sampled dense tensors. One HUF_PAIR table per MoE layer is built from ~16 sampled experts (w1 + w2 counts combined).

### 2.3 Dense Tensor Payload (SHK2_4W, `codec=5`)

Uses the existing 128 B `nc16_tensor_desc_t`. Payload layout at `file_offset`:

```
stream0 (64B-aligned sub-sections):
  init_st      [n*3] u16   6 B/row: 4x11-bit packed tANS states
  orig_row     [n] u32     sorted-position -> original row
  grp_base     [ceil(n/64)] u32  u32-word offset per 64-row group
  base_sorted  [1|n|k] u8  shift base (const/row/col)
stream1 (at stream1_off, 64B-aligned):
  u32 stream words (wave64-interleaved, MSB-first, +128 u32 sentinel)
stream2 (64B-aligned):
  sm6 [ceil(n/64) * (k/16) * 3 * 64] u32  (sign+m5 bitplane, 6 bits/wt)
```

`td.flags` = `shift_mode | NC16_BFK2_FLAG_SORTED`. `td.crc32` = CRC32C of original raw BF16 bytes.

### 2.4 Expert Slab (HUF_PAIR, split w1/w2 extents)

Each routed expert occupies two independent 4 KiB-aligned extents:

**w1 extent** (GPU decode fetches this alone):
```
+0     640 B  nc16_expert_slab_hdr_t (magic "NCS2", layer/moe/expert idx,
              n_alive, table ids, base_e8m0, flags, section offsets,
              alive_bitmap[64]u64)
+640   w1_orig_col [n_alive] u16       (sorted row -> original column)
+...   w1_grp_base [ceil(n_alive/64)] u32  (u16-word offset per group)
+...   w1_stream   [u16 words]          (wave64-interleaved HUF_PAIR, +256 sentinel)
+...   w1_scales_sorted [n_alive*24] u8 (E8M0 scales in sorted row order)
+...   pad to 4 KiB
```

**w2 extent** (NPU prefill fetches column chunks, skips dead ReLU^2 columns):
```
+0     w2_meta:  zskip: grp64_off[64]u32 + col_u16len[4096]u8
                  rm:    orig_row[ksplit*768]u16 + grp_base[ksplit*12]u32
+...   w2_scales [768*128] u8  (raw E8M0, 96 KiB)
+...   w2_stream [u16 words]   (column-contiguous zskip or row-major ksplit)
+...   pad to 4 KiB
```

Slab flags (low 16 bits of `flags` field):
- `NC16_SLAB_FLAG_V6_HUF_PAIR_W1` (`0x0001`): w1 is HUF_PAIR wave64 u16
- `NC16_SLAB_FLAG_V6_HUF_PAIR_W2Z` (`0x0002`): w2 is HUF_PAIR column-zskip
- `NC16_SLAB_FLAG_V6_HUF_PAIR_W2RM` (`0x0004`): w2 is HUF_PAIR row-major ksplit
- `NC16_SLAB_FLAG_V6_SPLIT_W1W2` (`0x0008`): w1/w2 in separate 4 KiB extents
- `NC16_SLAB_FLAG_V6_W2_CHUNKED` (`0x0010`): w2 stream is 512 KiB column-chunked
- `NC16_SLAB_FLAG_V6_SCALES_RAW` (`0x0020`): E8M0 scales stored raw

The 64 B `nc16_expert_desc_t` TOC entry stores `file_offset` (w1 extent), `slab_bytes` (total span), `n_alive`, `flags`, stream byte counts, and CRC32C of the combined payload.

### 2.5 File Layout

```
offset 0:      4096 B global header (version=6, v6 ext at +304)
offset 4096:   v6 codec tables (4K-aligned, SHK2 + per-layer HUF_PAIR records)
offset X:      dense TOC (4K-aligned, count * 128 B)
offset Y:      dense data (4K-aligned, SHK2_4W payloads)
offset Z:      expert TOC (4K-aligned, count * 64 B)
offset W:      expert data (4K-aligned, split w1/w2 extents per slab)
offset V:      embed section (4K-aligned, raw BF16 rows for O_DIRECT lookup)
offset U:      vision TOC + data (4K-aligned)
offset T:      order table (4K-aligned, optional CoAct/Zipf u16 entries)
offset E:      EOF (4K-aligned)
```

The file is written with `posix_fallocate` for a contiguous single extent. All section offsets are 4 KiB-aligned for O_DIRECT / io_uring submission.

---

## 3. C++ Zero-Copy Loader (`runtime/nc16_v6_loader.{h,cc}`)

`nc16::Nc16V6Loader` parses the v6 header, codec table directory, dense TOC, and expert TOC with zero decompression and zero bounce buffers:

```cpp
nc16::Nc16V6Loader loader;
loader.open("/path/to/model.v6.nc16");

// dense tensor lookup -> O_DIRECT-ready (offset, length) pairs
const Nc16TensorDescriptor* td = loader.find_tensor("layers.5.attention.wk.weight");
// td->file_offset, td->stream1_off, td->stream1_bytes, td->stream2_bytes

// expert lookup -> split w1/w2 extent offsets
const nc16::V6ExpertInfo* ex = loader.find_expert(moe_idx, expert_idx);
// ex->w1_extent_off, ex->w1_extent_bytes  (GPU decode: fetch w1 alone)
// ex->w2_extent_off, ex->w2_extent_bytes  (NPU prefill: fetch w2 chunks)
// ex->w1_stream_off, ex->w1_stream_len     (offset within w1 extent)

// codec table lookup
const nc16::V6TableInfo* tbl = loader.find_table(table_id);
// tbl->lut_offset, tbl->lut_bytes  (direct LDS LUT upload source)

loader.verify_header_crc32c();  // CRC32C validation
```

All returned offsets are 4 KiB-aligned and lengths are exact, ready for `O_DIRECT` `pread` or `io_uring` submission without alignment fixup.

---

## 4. Verification Ledger (62/62 tests passed)

**Test file:** `tests/test_nc16_v6.py` (numpy-free, pure python + ctypes)  
**C++ loader test:** `tests/test_nc16_v6_loader.cc`

| # | Test | Result |
|---|---|---|
| 1 | Synthetic BF16: all 65,536 u16 patterns x 3 shift modes (const/row/col), SHK2 encode->decode->memcmp | **PASS** (0 bit error) |
| 2 | Synthetic BF16: non-multiple-of-64 (130x256) with edge cases (±0, ±inf, NaN) x 3 shift modes | **PASS** |
| 3 | Synthetic MXFP4: 4096-hidden expert, 2730 alive after dead-column strip, -0.0 canonicalization, HUF_PAIR w1 + w2_zskip + w2_rm roundtrip | **PASS** |
| 4 | Real dense BF16: 7 tensors (att wk/wq/wo, shared_w1/w2, dense_w1/w2, output.weight slice), SHK2 roundtrip | **PASS** (10.54-10.60 b/wt) |
| 5 | Real routed MXFP4: 8 experts across layers 5,21, HUF_PAIR w1 + w2_zskip + w2_rm roundtrip | **PASS** (na=3201-4082) |
| 6 | File-level: pack_v6 slice -> C++ loader parse -> header CRC32C + section alignment + table/TOC validation | **PASS** |
| 7 | File-level roundtrip: pack -> read back from disk -> reconstruct table + payload -> decode -> memcmp vs original safetensors | **PASS** (bit-exact) |
| 8 | Expert slab: split flags, n_alive match between TOC and slab header, 4K alignment | **PASS** |
| 9 | Size projections: dense <= 5.18 GiB, expert <= 40 GiB, total <= 47 GiB | **PASS** |
| 10 | RAM cap: peak RSS 1.69 GiB <= 2.0 GiB during 16-expert + 4-tensor pack | **PASS** |

**Run command:**
```bash
HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" nice -n 10 \
  python3 tests/test_nc16_v6.py --mode all
```

---

## 5. Packer Usage

```bash
# full 95B repack (not run during this pass per safety constraints)
HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" nice -n 10 \
  python3 packer/pack_v6.py --output models/nemochonk-nano-95b-mxfp4-v6.nc16 \
  --w2-mode zskip --split-w1w2

# partial pack for testing (layers 5-6, experts 0-1, 2 dense tensors)
python3 packer/pack_v6.py --output /tmp/test.nc16 \
  --layers 5:6 --experts 0:2 \
  --dense "layers.5.attention.wk.weight,layers.5.attention.wq.weight" \
  --no-embed --no-vision

# options:
#   --w2-mode {zskip,rm}     w2 encoding: column-zskip or row-major ksplit
#   --ksplit N               row-major split count (default 4)
#   --no-split-w1w2          disable split w1/w2 extents (combined slab)
#   --w2-chunked             enable 512 KiB w2 column chunking
#   --order-table zipf       emit CoAct/Zipf expert ordering table
#   --layers a:b             MoE layer subset (end-exclusive)
#   --experts a:b            expert subset (end-exclusive)
#   --dense all|none|name,... dense tensor selection
#   --tensor-max-rows json   per-tensor row cap for RAM-bounded testing
```

---

## 6. Files Changed / Added

| File | Change |
|---|---|
| `include/nc16_format.h` | Added `NC16_VERSION_V6`, v6 codec IDs (5-9), v6 slab flags, v6 header flags, `nc16_v6_table_hdr_t`, `nc16_v6_extension_t`, `nc16_v6_expert_extents_t`, `nc16_crc32c()` decl, C++ aliases |
| `packer/shannon_fast_codec.c` | Added `nc16_crc32c()` (Castagnoli, reflected poly 0x82F63B78) |
| `packer/shannon_fast_codec.h` | Added `nc16_crc32c()` declaration |
| `packer/pack_v6.py` | **New.** numpy-free streaming v6 packer (~1000 lines) |
| `runtime/nc16_v6_loader.h` | **New.** C++ zero-copy loader header |
| `runtime/nc16_v6_loader.cc` | **New.** C++ zero-copy loader implementation |
| `tests/test_nc16_v6.py` | **New.** 62-test bit-exact verification suite |
| `tests/test_nc16_v6_loader.cc` | **New.** C++ loader validation binary |
| `results/V6_PACKER_SPEC.md` | **New.** this document |

---

## 7. Not Exercised / Limitations

- **Full 45 GiB repack not run** (per task safety constraints). All verification done on real multi-layer slices + synthetic + real tensor roundtrips.
- **Penumbra lm_head integration** not wired into the v6 packer (extension fields reserved, sidecar `.penumbra` file still used).
- **512 KiB w2 column chunking** flag exists but chunk table emission not yet implemented (w2 stream is written contiguously within the w2 extent).
- **CoAct/Zipf ordering** emits a placeholder sequential order table; real CoAct frequency data not yet integrated.
- **Vision tensors** packed as RAW (not SHK2_4W) in this pass.
- **GPU decode / NPU prefill** from v6 files not tested (0% GPU/NPU constraint). The C++ loader provides O_DIRECT-ready offsets but no kernel consumes them yet.
- **Multi-threaded expert packing** not implemented (single-threaded streaming, one expert at a time).
- **`w2_mode=rm`** (row-major ksplit) tested at codec level but not at file level in this pass.

---

# Addendum A (feat/v6-pack-real): post-#954 format upgrades

Integrated from `9dc5e0c` (research/prefill-ssd-disasm) and `1bfdee4`
(perf/dense-w2-zskip). All upgrades are 100% bit-exact (memcmp == 0).

## A.1 Compressed E8M0 scales (was: 192 KiB raw per expert)

`9dc5e0c` specifies no bitstream; it delegates to the v5 wave64 E8M0 tANS
encoders, which exist in this tree (`tans_v5_pack_scales_w64`). Integration:

- w1 scales: order-1 2-context wave64 tANS, `n_blk_reset=24`,
  base = per-expert `w1_base_e8m0`. Input is the exact pack-time pad buffer:
  alive rows in HUF sort order, base-filled to `n_grp*64` rows, coalesced
  `[n_grp,64,24] -> transpose -> [n_grp*24,64]`. Payload = `init[64]u8 ||
  u16 stream`, stored at slab `w1_scales_off/len`; tables in
  `tbl_w1_scale` (ctx0) + `tbl_w1_scale_ctx1` (ctx1).
- w2 scales: order-0 wave64 tANS (`n_blk_reset=0`, base=255) over the raw
  98304 B `[1536,64]` buffer. Payload at W2V6 `scales_off/len`; table in
  `tbl_w2_scale`.
- Slab flag `NC16_SLAB_FLAG_V6_SCALES_TANS (0x0040)` replaces
  `NC16_SLAB_FLAG_V6_SCALES_RAW`; hdr flag `NC16_HDR_FLAG_V6_SCALES_TANS`.
- Scale tables are per-MoE-layer, built from counts gathered over the EXACT
  pack-time buffers of every selected expert (via `gather_w1_scale_pad`,
  which runs the layer HUF w1 pack to get the true sort order). This makes
  every (symbol, context) pair the packer emits counted, a hard guarantee
  against zero-frequency encode failures (pad base can be a value absent
  from raw data, e.g. bimodal scale distributions with a gap).
- Table record codec tag `NC16_V6_TBL_CODEC_E8M0_SC8 (3)`:
  meta = `norm_freq[256]i16 || sym_at[256]u8` (768 B), lut = 256 u32
  (1024 B). Full encode-side table is deterministically rebuildable from
  `norm_freq` via `tans_v5_build_table_from_norm` (verified byte-identical
  lut/sym_at in tests).
- Measured on real experts: 179-192 KiB raw -> 21-35 KiB per expert
  (10.9%-19.3%), bit-exact.

## A.2 4 KiB w2 page table ("4K C=11" chunk table)

`9dc5e0c`'s proposed `nc16_v6_w2_hdr_t` is internally inconsistent (fields
sum to 56 B, not 64 B; its "fits in 16 KiB" claim does not hold) and no real
cluC_allH co-activation trace exists in that commit. Clean implementation:

- Every w2 extent starts with a self-consistent 64 B `nc16_v6_w2_hdr_t`
  (magic "W2V6", static_assert'd): scales off/len, col_dir off/len
  (grp64_off[64]u32 + col_u16len[4096]u8 = 4352 B), pg_col off/len,
  4 KiB-aligned stream off/len, stream_u16, perm_mode, scales_codec,
  base_e8m0, crc32c over col_dir||pg_first_col.
- `pg_first_col[n_4k_pages]u16`: orig-col index of the first alive column
  (stream order) with >= 1 u16 word in 4 KiB page p; 0xFFFF when the page
  holds no column words. Columns intersecting page p are
  `pg_first_col[p]..pg_first_col[p+1]`. Built by `sfc_w2_page_table`;
  verified against an independent python recomputation in tests.
- Slab flag `NC16_SLAB_FLAG_V6_W2_PAGED4K (0x0080)`, hdr flag
  `NC16_HDR_FLAG_V6_W2_PAGED4K`; `v6_ext.w2_chunk_bytes = 4096`.
- perm_mode = 0 (natural column order). Measured ~11.3 columns per 4 KiB
  page on real experts, matching the doc's C=11 target without any
  permutation. `perm_mode=1` (cluC_allH) is reserved; NOT applied because
  no real co-activation trace exists in `9dc5e0c`.

## A.3 Expert ordering table (Zipf + CoAct-TSP fallback)

No real Zipf frequency trace or CoAct-TSP co-activation matrix exists in
`9dc5e0c` (verified by full audit of the commit's md/cc/json). Clean
documented fallback: `--order-table identity` writes
`order_table[moe_layer][physical_slot] -> logical expert_idx` (u16) in
physical slot order, i.e. the natural identity mapping (same physical order
the packer writes slabs in). The table is present on disk
(`NC16_HDR_FLAG_V6_ORDER_TABLE`, `v6_ext.order_table_*`) so a runtime can
consume a real measured ordering later without a format change.

## A.4 Single-extent XFS allocation

Two-pass exact preallocation: pass 1 (`sizing_only=True`, NullWriter) runs
the identical deterministic pack and records the exact `total_file_bytes`;
pass 2 creates the file with `posix_fallocate(fd, 0, exact)` BEFORE any byte
is written, then writes and `ftruncate`s to the exact size. Verified:
`prealloc_exact_bytes == total_file_bytes` in every pack. Extent count is
measured post-pack with `filefrag` (see report).

## A.5 NC16-DWZ-48 for dense/shared BF16 w2 (from `1bfdee4`)

- Codec id `NC16_CODEC_BF16_DWZ48 (10)` in `nc16_tensor_desc.codec`; all
  other dense BF16 tensors keep SHK2_4W (codec 5). Unambiguous per-tensor
  dispatch, no flag overloading.
- Eligibility: dense/shared `*.w2.weight` BF16 2-D with `N % 1024 == 0`
  (CPU codec requires N%64==0 and (N/64)%16==0). On this model: 4 ffn w2
  [3072,12288] + 29 shared_experts w2 [3072,4096] = 33 tensors (the commit
  said 32; the real index has 33). Vision-encoder w2 tensors stay RAW in
  the vision section.
- Payload: stream0 = `col_off[K]u32 | col_ml[K]u16 | base_col[K]u8`
  (7 B/col directory), stream1 = lane-fastest u32 column tiles + 64-word
  zero sentinel, stream2 = sm6 `[K*(N/64/16)*192]u32`. Table record codec
  tag `NC16_V6_TBL_CODEC_BFK2_V5 (4)`: meta = `norm_freq[64]i16 ||
  sym_at[1024]u8` (1152 B), lut = 1024 u32 (4096 B); per-tensor table built
  with `dwz_compute_base_col` + `tans_bf16_v5_count_syms(SHIFT_COL)` +
  `tans_bf16_v5_build_table(min_freq=2)`, exactly as validated bit-exact on
  all real w2 tensors in `1bfdee4`.
- Measured: 11.90 b/wt on real [3072,12288] ffn w2 (commit: 11.87),
  bit-exact memcmp == 0 from-file decode.

## A.6 Bugs fixed in `ec282b8` during integration

1. Table records were appended without 4 KiB padding between per-layer HUF
   records while the loader aligns every record to 4 KiB: any multi-layer
   pack produced a table section the loader misparsed. Fixed with
   `append_table_record` (pad after every record).
2. (introduced then fixed during this integration) scale histogram helpers
   must accumulate across experts, not memset per call.

## A.7 Verification ledger addendum

`tests/test_nc16_v6.py` now 113 checks, all passing:
- synthetic DWZ-48: all 65,536 BF16 patterns + random/edge geometries +
  table serialize/rebuild roundtrip
- synthetic scale tANS: clustered, degenerate flat (pad base absent from
  raw data), bimodal-with-gap (base inside the gap) — all bit-exact
- real DWZ-48: 3 real w2 tensors bit-exact, aggregate <= 12.1 b/wt
- real scale compression: 6 experts x 2 layers bit-exact, ratio < 0.25
- file roundtrip v6plus: from-file DWZ-48 decode, from-file scale
  decompression, page table vs independent recomputation, w1/w2 nibble
  decode with decompressed scales, exact prealloc size match
- C++ loader test (`-Wall -Wextra -Werror`, C++20, 0 warnings) validates
  W2V6 magic/alignment/page-table-length/stream-bounds and scale table ids

## A.8 Full 95B pack — measured results (2026-12-25, flowz13)

Output: `/home/q/Development/Projects/nemochonk-16g/models/nemochonk-nano-95b-mxfp4-v6.nc16`
(same models dir as v5; v5.nc16, .penumbra sidecars and raw safetensors untouched;
the .nc16 is gitignored and was never `git add`ed).

| metric | v6 (measured) | v5 (measured) | delta |
|---|---:|---:|---:|
| total file | 50.0702 GiB (53,762,457,600 B) | 48.3000 GiB | **+1.7702 GiB (+3.7%)** |
| dense_data | 5.7667 GiB | 5.2062 GiB | +0.56 |
| expert_data | 39.6918 GiB | 39.5113 GiB | +0.18 |
| embed | 1.5000 GiB | 1.5000 GiB | 0 |
| vision | 3.1099 GiB (RAW) | 2.0809 GiB (packed) | +1.03 |
| E8M0 scales (all experts) | 0.325 GiB packed | (compressed in v5 too) | 2.60 GiB raw -> 0.325 GiB (ratio 0.125, **-2.27 GiB vs ec282b8 raw-scale design**) |
| DWZ-48 dense/shared w2 | 32 tensors, 744,757,504 B | n/a | byte-identical total to 1bfdee4's audited 32-tensor figure |

Pack: two passes (exact sizing + write), 1418.7 s wall total,
`HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" nice -n 10 ionice -c 2 -n 7`,
peak observed VmHWM 700200 kB (~684 MiB, sampled every ~55 s; hard cap 2.0 GiB),
0 GPU/NPU fds at every sample, 0 stray processes after exit.

Layout/IO: **21 XFS extents** (v5: 14,956) via exact two-pass posix_fallocate;
O_DIRECT sequential read 5.7 GB/s (2 GiB in 0.376 s).

Verification (all on the real generated file):
- C++ loader (`-Wall -Wextra -Werror`): header CRC32C OK, 145 tables, 1055 dense,
  14336 experts, every W2V6 header valid, ALL CHECKS PASSED.
- 185 spot checks passed: 145 table-record CRC32Cs; 13 dense tensors decoded
  from file and memcmp'd vs raw safetensors (SHK2 CONST x3, SHK2 ROW x3,
  DWZ-48 x5 incl. early/mid/late, output.weight RAW via streamed crc + 4x64 MiB
  range memcmps, small RAW, embed via streamed crc both sides); 24 routed
  experts across layers 5/36/66 (early/mid/late) with w1 + w2 nibbles,
  compressed w1/w2 E8M0 scales, and 4 KiB page table all bit-exact vs
  in-memory reference re-packs, page tables verified against independent
  python recomputation.

Size regression drivers vs v5 (honest breakdown):
1. vision stored RAW (+1.03 GiB): pre-existing ec282b8 design; v5 packed vision
   to 2.08 GiB. SHK2-izing the vision section is an obvious ~1 GiB follow-up.
2. output.weight stored RAW (+0.50 GiB): forced by the 2.0 GiB peak-RSS hard
   cap — SHK2/DWZ whole-tensor paths need >= 2.2 GiB for this 1.5 GiB tensor
   (raw + sm6 alone exceed the cap). v5 packed it to 1.0 GiB.
3. DWZ-48 on dense/shared w2 (+~0.1 GiB vs SHK2 on disk): required integration;
   buys column-granular zero-skip reads (-15.7% w2 read traffic per 1bfdee4).
4. experts +0.18 GiB: HUF_PAIR layer tables are sampled from 16/512 experts;
   all-expert count gathering (v5 style) is a follow-up that may recover size.

Not exercised in the full file: SHK2 COL shift mode (no tensor uses it — all
w2 went DWZ-48; covered by unit tests only), cluC_allH permutation and
Zipf/CoAct-TSP ordering (no real trace in 9dc5e0c; perm_mode=0 + identity
order table), penumbra lm_head integration (sidecar still used), full-file
decode of every tensor (spot checks: 13/1055 dense, 24/14336 experts).

## A.9 v6-slim repack — measured results (2026-12-26, flowz13, feat/v6-pack-slim)

Output: `/home/q/Development/Projects/nemochonk-16g/models/nemochonk-nano-95b-mxfp4-v6.nc16`
(50,963,992,576 B, packed to `.new` then atomically `mv`; v5.nc16 and all
.penumbra sidecars verified untouched via size+mtime before/after; .nc16 files
are gitignored and were never `git add`ed).

### Changes vs A.8 file

1. **lm_head external (output.weight omitted, -1.5000 GiB).** The dense TOC
   keeps an `output.weight` descriptor with `codec=NC16_CODEC_PENUMBRA_LMHEAD`,
   `flags&NC16_TD_FLAG_V6_LMHEAD_EXTERNAL`, `file_offset=0`, all stream sizes 0,
   `raw_bytes` + `crc32` (CRC32C) of the original tensor. Global header carries
   `NC16_HDR_FLAG_V6_LMHEAD_EXTERNAL` (0x00800000); the v6 extension names the
   serving sidecar in the new `lmhead_sidecar[64]` field
   (`nemochonk-nano-95b-mxfp4.nc16.penumbra`). `runtime/nc16_v6_loader`
   validates the marking at open() (`parse_lmhead`) and exposes
   `lmhead_external()` / `lmhead_sidecar()` / `lmhead_desc()`.
   Sidecar bit-exactness verified independently before relying on it: both
   existing .penumbra files are byte-identical (crc32 0xd2a5a496), their
   NCPBCRC1 record (ieee crc32 0xdfde3cf8) matches a streamed ieee crc32 of the
   raw safetensors output.weight, and a full chunked reconstruct of all
   262,144 rows from the sidecar matched the raw bytes with **0 diffs**
   (peak VmHWM 1.25 GiB). Phase A 397.0 MiB + Phase B 685.1 MiB = 1082.1 MiB.
2. **Vision SHK2_4W (-1.0306 GiB).** 213/276 vision tensors (99.9% of vision
   bytes) are BF16-SHK2 eligible and now pack with a dedicated vision SHK2
   table (146 table records total, was 145). Vision 3.1099 -> 2.0793 GiB
   (v5 packed vision to 2.0809 GiB). Spot-checked b/wt: 10.66-10.70 (w1/w2/
   merger), 14.88 (attention CONST shift).
3. **HUF_PAIR w2 count layout fix (-0.0757 GiB experts).** `sfc_mx4_huf_pair_count`
   gained a `pair_mode` argument: mode 1 counts vertical (r, r+1) pairs per
   alive column with eh from the even row's block scale, exactly matching
   `sfc_mx4_huf_pair_pack_w2_zskip`; mode 0 keeps the historical horizontal
   layout that matches `pack_w2_rm`. Previously zskip streams were trained on
   the wrong (horizontal) pair distribution. Measured on 32 real experts x 4
   layers: -0.21..-0.28% stream bytes. Full-512-expert histogram gathering was
   measured and **not adopted**: 32-vs-16 expert sampling delta is 0.00% of
   stream bytes (layer histograms converge by 16 experts), so it would only
   add a sequential read pass.

### Measured size breakdown

| section | old v6 (A.8) | new v6 (A.9) | delta | v5 ref |
|---|---:|---:|---:|---:|
| dense_data | 5.7667 GiB | 4.2667 GiB | -1.5000 | 5.2062 |
| expert_data | 39.6918 GiB | 39.6161 GiB | -0.0757 | 39.5113 |
| embed | 1.5000 GiB | 1.5000 GiB | 0 | 1.5000 |
| vision | 3.1099 GiB | 2.0793 GiB | -1.0306 | 2.0809 |
| **total** | **50.0702 GiB** | **47.4639 GiB** | **-2.6063** | **48.3000** |

Mean expert slab 2.8297 MiB/expert (14,336 experts). E8M0 scales 0.325 GiB
packed (ratio 0.1251, unchanged). 146 table records. 90 XFS extents via exact
two-pass posix_fallocate (old v6: 21; v5: 14,956; the old 50 GiB file still
occupied space during allocation, which splits the new file's extents more).
Pack: 1543.3 s wall, `HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""`
`nice -n 10 ionice -c 2 -n 7`, peak observed VmHWM 671,440 kB (~656 MiB,
sampled every 30 s; hard cap 2.0 GiB), 0 GPU/NPU fds at every sample,
0 stray processes after exit.

### Expert size target: honest entropy-bound finding

The A.8-era projection "experts should be ~36.3 GiB after scale compression"
does not hold; **36.5 GiB is below the first-order entropy of the expert
nibble data and is unreachable at 100% bit-exact parity.** Evidence
(8 real experts across layers 5/21/41/66, C histogram probe):

- MXFP4 sign bits are perfectly random (H = 1.0000 bit/sign, p(nonzero)
  0.72-0.91) — incompressible.
- Magnitude-pair H0 is 5.76-5.80 of max 6 bits (w1) and 5.28-5.80 (w2);
  production streams measure 3.802 b/nibble vs a pooled per-expert H0 of
  ~3.7-3.79 — within ~1.5-2.5% of the bound already.
- Context modeling does not break the bound: scale-conditioned pair entropy
  gains 0.0000-0.0008 bits/pair at 4/16 scale buckets and at most 0.11
  bits/pair even with 256 exact-scale contexts; order-1 (previous pair
  class) gains <= 0.012 bits/pair; joint 256-symbol nibble-pair coding is
  strictly worse.
- Streams-only Shannon floor is therefore ~38.2-38.5 GiB at mean
  n_alive 4007; 36.5 GiB would require ~3.43 b/nibble, 7-10% below the
  measured first-order entropy. Reaching it needs lossy methods
  (re-quantization/pruning), which violate the bit-exact requirement.
- The old 38.57 GiB projection sampled only layers 5/21 (early layers are
  measurably sparser: w2 p(nonzero) 0.72-0.83 vs 0.90 in layers 41/66,
  mean n_alive 3355 vs 4095) with per-expert tables and raw scales, which
  biased it low; the same methodology on the current code projects 38.47 GiB
  including 2.60 GiB raw scales.

### Routing traces (found on disk, wiring deferred)

Real traces exist at `/home/q/Development/Scratch/mxfp4-entropy-probe/`:
`routing_28L_{decode,prefill}.npz` (IDX [28,4096,10] i16 top-10 expert ids,
W [28,4096,10] f32 weights, w2_active_frac_layer) and
`H_28L_{decode,prefill}.npy` ([28,4096,768] u2 hidden states). Wiring was
**deferred deliberately**:
- cluC_allH column permutation (perm_mode=1) changes the w2 stream column
  order, so GPU kernel decode must apply the inverse permutation; under the
  strict 0% GPU/NPU redline that kernel change cannot be built or verified,
  and shipping it unverified would silently corrupt GPU decode.
- Zipf/CoAct-TSP expert ordering has no size benefit and no v6 runtime
  consumer yet (engine/archive.py supports only nc16 v2/3/5; the v6 order
  table is currently identity). Kept clean natural order + identity table.

### Checks run on the real generated file (all from-file unless noted)

- Unit suite 148/148 pass (incl. new vision SHK2 roundtrip and lmhead
  external marking tests); C++ loader `-Wall -Wextra -Werror` C++20, 0 warnings.
- C++ loader on the real file: header CRC32C OK, 146 tables, 1055 dense,
  14336 experts, every W2V6 header valid, lmhead EXTERNAL reported,
  ALL CHECKS PASSED (re-run after the atomic mv on the final path).
- 78/78 from-file verification checks pass: header flags/sidecar/crc32c;
  all 146 table-record CRC32Cs; output.weight external desc (codec 9, zero
  payload, crc32 0xbe344272 == streamed CRC32C of raw safetensors);
  3 dense SHK2 + 1 DWZ-48 tensors decoded purely from file bytes and
  memcmp'd vs raw safetensors; 4 vision SHK2 tensors (incl. the 32 MiB
  patch_merger) decoded from file and bit-exact; 6 routed experts across
  layers 5/21/41/66 with w1+w2 E8M0 scales, 4 KiB page table (vs independent
  python recomputation), and w1+w2 nibble decode from file streams all
  bit-exact vs in-memory reference re-packs; filefrag 90 extents.
- Penumbra sidecar: full 262,144-row reconstruct vs raw output.weight,
  0 diffs (see change 1).

Not exercised in the full file: SHK2 COL shift mode on text dense (vision w2
uses COL and is covered), cluC_allH permutation and Zipf/CoAct-TSP ordering
(deferred, see above), engine-side v6 consumption (engine/archive.py rejects
v6; no engine change was in scope), full-file decode of every tensor (spot
checks: 4 dense + 4 vision + 6/14336 experts + all table records + header).
