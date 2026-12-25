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
