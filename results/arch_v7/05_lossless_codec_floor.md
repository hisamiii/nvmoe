# arch research track 05: bit-exact lossless compression floor on v6.nc16

## verdict up front

the v6.nc16 dense + moe codecs are already within 0.16-0.19 b/w of the zero-order shannon floor. the sm6 bitplanes (6.0 b/w raw) are measurably at the floor (h0=5.999/6.0 bits, all bitplanes p(1)=0.50). the mxfp4 nibbles are at h0=3.89/4.0 bits. there is no 1.0-2.0 b/w sitting on the table for dense or moe.

the one large structural win is the **embed table**: 1536 MiB stored as raw bf16 at 16.0 b/w while its zero-order entropy is 10.48 b/w. applying the existing shk2_4w codec (row-independent, same kernel as dense) saves **~525 MiB** bit-exact losslessly.

plus **~65 MiB** of padding waste (4k alignment on expert slabs, table section page-alignment) and **~95 MiB** of zero-order codec gap on dense+vision.

**total gpu-feasible lossless savings: ~685 MiB** = **+239 resident expert slots** (3595 -> 3834) and **-2.74 ms** off the 250 GB/s dram floor.

## 1. exact byte-level inventory of v6.nc16 (47.46 GiB total)

### file layout
| section | offset | size | notes |
|---|---|---|---|
| header | 0 | 4 KiB | v6 magic, crc32c, v6 extension at offset 304 |
| tables | 4096 | 848 KiB | 146 ncv6 tables, 385 KiB of which is padding |
| dense_toc | 872448 | 132 KiB | 1055 entries x 128 B |
| dense_data | 1007616 | 4369.1 MiB | 1055 tensors |
| expert_toc | 4582297600 | 896 KiB | 14336 entries x 64 B |
| expert_data | 4583215104 | 39.62 GiB | 14336 slabs |
| embed | 47120674816 | 1536.0 MiB | **raw bf16, uncompressed** |
| vision_toc | 48731287552 | 34.5 KiB | 276 entries x 128 B |
| vision_data | 48731324416 | 2129.2 MiB | shk2_4w compressed |
| order_table | 50963963904 | 28 KiB | zipf expert ordering, 14336 u16 entries |

### table section (146 tables, 848 KiB)
| codec | count | payload | padding | notes |
|---|---|---|---|---|
| shk2 (dense bf16) | 2 | 24.6 KiB | 7.4 KiB | tlog=11, 64 symbols, 8 KiB lut each |
| huf_pair (mxfp4 nibbles) | 28 | 123.4 KiB | 100.6 KiB | one per moe layer, 4 KiB lut each |
| e8m0_sc8 (scale tans) | 84 | 149.6 KiB | 186.4 KiB | 3 per moe layer (w1, w2, ctx1) |
| bfk2_v5 (dwz48) | 32 | 165.0 KiB | 91.0 KiB | one per dwz48 dense w2 tensor |
| **total** | **146** | **462.6 KiB** | **385.4 KiB** | **45% of table section is padding** |

all tables are 4096-byte page-aligned. switching to 64-byte alignment would recover 385 KiB.

### dense data (4369.1 MiB packed from 7997.2 MiB raw)
| codec | tensors | raw | packed | b/w | stream breakdown |
|---|---|---|---|---|---|
| bf16_shk2_4w | 396 | 5496.2 MiB | 3652.7 MiB | 10.63 | s0=10.3 MiB meta, s1=1573.5 MiB tans, s2=2068.9 MiB sm6 |
| bf16_dwz48 | 32 | 960.0 MiB | 710.3 MiB | 11.84 | s0=1.1 MiB, s1=349.2 MiB, s2=360.0 MiB sm6 |
| penumbra_lmhead | 1 | 1536.0 MiB | 0 MiB | 0.00 | fully deduplicated (zero-duplicate lm_head) |
| raw | 626 | 5.0 MiB | 5.0 MiB | 16.00 | norms, biases, small params |

inter-tensor padding: 2124 KiB across 775 gaps. end-of-section padding: 2 KiB.

### shk2_4w stream anatomy (per weight)
for a [12288, 3072] ffn.w1 tensor (37.7M weights, 72 MiB raw):
- **stream2 (sm6 bitplanes): 6.00 b/w raw** = 28311552 B. layout: [n_grp=192][k/16=192][3][64] u32. each u32 packs 4x 6-bit values (sign + low 5 mantissa bits). stored completely raw, no entropy coding.
- **stream1 (tans): 4.54 b/w** = 21413888 B. 4-way interleaved tans with tlog=11, 64 symbols. symbols encode (exponent_delta in [-12..+3], top-2 mantissa bits). esc symbol (63) costs 10 raw bits.
- **stream0 (meta): 0.03 b/w** = init_st (6 B/row) + orig_row (4 B/row) + grp_base (4 B/64 rows) + base_sorted (1 B/row).

### expert slabs (39.62 GiB, 14336 slabs)
all 14336 slabs have identical flags=0x00cb: huf_pair_w1 + huf_pair_w2z + split_w1w2 + scales_tans + w2_paged4k.

| metric | value |
|---|---|
| avg slab size | 2897.6 KiB (2.83 MiB) |
| min / max slab | 712 KiB / 2972 KiB |
| avg n_alive | 4007.2 / 4096 (97.8% alive) |
| w1_stream total | 19.55 GiB |
| w2_stream total | 19.47 GiB |
| slab padding (slab_bytes - payload_bytes) | 62.9 MiB (avg 4601 B/slab) |
| inter-slab gaps | 0 B (perfectly packed) |

per-slab layout (split_w1w2=true, two separate 4k-aligned extents):
- **w1 extent**: [640 B slab hdr][orig_col na*2 B][grp_base][w1_stream][w1_scales_tans] padded to 4k
- **w2 extent**: [w2_meta][w2_scales_tans][w2_stream] padded to 4k

## 2. entropy measurements (real data, cpu-only, <100 MiB read)

### dense bf16 ground truth (from safetensors source)
measured on 6 diverse dense tensors, 8 MiB sampled each:

| tensor | shape | h0(u16) | h0(exp) | h0(mant) | h0(sm6 low5) | h1(u16) |
|---|---|---|---|---|---|---|
| layers.0.attention.wk | [9216,3072] | 10.47 | 2.55 | 6.97 | 4.998 | 7.35 |
| layers.0.attention.w_beta | [72,3072] | 10.50 | 2.58 | 6.97 | 4.998 | 7.10 |
| layers.0.attention.w_decay | [24,3072] | 10.52 | 2.62 | 6.97 | 4.998 | 5.60 |
| layers.0.attention.k_conv1d | [9216,4] | 10.85 | 2.98 | 6.97 | 4.997 | 4.31 |
| layers.0.attention.q_conv1d | [3072,4] | 10.86 | 3.13 | 6.96 | 4.995 | 2.72 |
| layers.0.attention.v_conv1d | [4608,4] | 10.86 | 3.06 | 6.97 | 4.997 | 3.30 |

**zero-order floor: ~10.47 b/w. shk2_4w achieves 10.63 b/w. gap: 0.16 b/w.**

### sm6 bitplane entropy (the 6.0 b/w raw component)
measured on 3 shk2_4w tensors + 2 dwz48 tensors, 4 MiB sampled each:

| bitplane | p(1) | entropy |
|---|---|---|
| bit0 (mant lsb) | 0.492 | 0.9998 |
| bit1 | 0.497 | 1.0000 |
| bit2 | 0.492 | 0.9998 |
| bit3 | 0.497 | 1.0000 |
| bit4 | 0.493 | 0.9999 |
| bit5 (sign) | 0.496 | 1.0000 |
| **combined h0** | | **5.999 / 6.0** |
| **order-1 h1** | | **5.988 / 6.0** |

**the sm6 6 bits per weight are indistinguishable from random. zero savings available.**
this is expected: the low mantissa bits of trained bf16 weights are effectively uniform random. no entropy coder can compress them.

### tans stream entropy
the tans stream bytes measure h0=7.999 bits/byte (near 8.0 raw), confirming the tans coder is already optimal for its symbol distribution. the (de, m2) symbol zero-order entropy is ~4.48 bits and tans codes at ~4.54 b/w (1.3% overhead, typical for tlog=11 tans).

### embed table (1536 MiB raw bf16, uncompressed)
measured at 3 regions (start/middle/end), 8 MiB each:

| region | h0(u16) | h0(exp) | h0(mant) |
|---|---|---|---|
| start | 11.09 | 3.39 | 6.84 |
| middle | 10.48 | 2.56 | 6.97 |
| end | 10.50 | 2.58 | 6.97 |

cross-row delta h0: 9.40 bits. cross-col delta h0: 9.37 bits. order-1 h1: 7.35 bits.

**shk2_4w row-independent simulation on 64 real embed rows: 10.53 b/w vs 16.0 raw = 34.2% savings = 525 MiB.**

### vision (2129.2 MiB, already shk2_4w compressed)
raw vision bf16 from safetensors (3184.5 MiB source):

| tensor | shape | h0(u16) | h0(exp) |
|---|---|---|---|
| patch_merger.merging_layer | [2048,8192] | 10.52 | 2.59 |
| vision_encoder.patch_conv | [2048,3,14,14] | 11.01 | 3.07 |
| vision_encoder.transformer.0.attention.wk | [2048,2048] | 11.61 | 3.65 |
| vision_encoder.transformer.0.feed_forward.w1 | [6144,2048] | 10.60 | 2.66 |
| vision_encoder.transformer.0.feed_forward.w2 | [2048,6144] | 10.56 | 2.63 |

vision zero-order floor: ~10.5-10.6 b/w. v6 stores at ~10.69 b/w (2129.2/3184.5*16). gap: ~0.1-0.19 b/w = ~13-40 MiB.

### moe mxfp4 expert ground truth (from safetensors)
measured on 2 full experts (layer 36 expert 100, layer 66 expert 511):

| component | raw size | h0 | raw bits | savings vs raw |
|---|---|---|---|---|
| w1 nibbles (3.1M) | 1572864 B | 3.89-3.90 / 4.0 | 4.0 | 2.5% |
| w1 scales e8m0 (98K) | 98304 B | 0.68-0.82 / 8.0 | 8.0 | 90% |
| w2 nibbles (3.1M) | 1572864 B | 3.89-3.90 / 4.0 | 4.0 | 2.5% |
| w2 scales e8m0 (98K) | 98304 B | 0.73-0.81 / 8.0 | 8.0 | 90% |
| **total raw** | **3342336 B** | | | **ideal: 3006-3015 KiB (0.92 ratio)** |

nibble distribution is near-uniform (p ranges 0.016-0.089 across 16 values). zero-nibble fraction: 4.6-4.7%.

**v6 already beats the zero-order ideal**: average slab is 2897.6 KiB vs raw 3264 KiB (0.888 ratio) vs zero-order ideal 3006-3015 KiB (0.92 ratio). v6 wins because of dead-neuron stripping (n_alive averaging 4007/4096), huf_pair nibble coding, and tans-compressed e8m0 scales (84432 B raw -> 19392 B stored, 4.35x).

### expert slab internal entropy (from v6.nc16 directly)
- w1 stream (huf_pair coded): h0=7.995 bits/byte (optimal, as expected for compressed data)
- w1 scales (tans coded): 19392 B stored vs 84432 B raw (4.35x compression already applied)
- orig_col (row permutation): h0=11.78 bits = exactly log2(3518). **at maximum permutation entropy, zero savings.**

## 3. gpu-decodability assessment (gfx1151, wave32/wave64, >=220 GB/s target)

### embed shk2_4w: YES, fully gpu-decodable
the embed table is accessed one row (3072 bf16 = 6144 B) at a time via o_direct. each row is independent. applying shk2_4w with shift_row mode per row:
- each row becomes self-contained: [init_st 18B][orig_row 4B][base 1B][tans stream][sm6 2304B]
- decode uses the exact same wave32/wave64 shk2_4w kernel already proven at >220 GB/s on dense tensors
- row stride changes from 6144 B to ~4025 B (at 10.53 b/w), still o_direct compatible with 512B alignment
- zero serial dependency: each row decodes independently across wavefronts
- lds usage: 8 KiB lut (same as dense shk2_4w), well within 16 KiB budget

### padding recovery: YES, trivially gpu-decodable
- expert slab 4k padding (62.9 MiB): reduce alignment from 4096 to 512 or 256 bytes. the gpu kernel reads slabs via dma, alignment only affects o_direct reads. 512B alignment is sufficient for nvme o_direct.
- table section padding (385 KiB): reduce from 4096 to 64 byte alignment. tables are loaded once at init, not performance-critical.
- dense inter-tensor padding (2.1 MiB): pack tensors with 64B alignment instead of 4K for tensors < 1 MiB.

### dense zero-order gap (0.16 b/w, ~55 MiB): YES but marginal
- cause: single shared shk2 table across all 396 dense tensors. per-tensor or per-layer tables would capture an additional ~0.1-0.16 b/w.
- cost: 396 tables x 12.6 KiB = 4.9 MiB additional table storage (vs 55 MiB saved, net +50 MiB)
- gpu impact: none, table is loaded into lds once per tensor decode

### order-1 contextual coding: NO, not gpu-feasible at 220+ GB/s
order-1 entropy on dense bf16 is h1~7.0-7.3 bits vs h0~10.47 bits. the theoretical additional savings is ~3.3 b/w = ~1500 MiB on dense alone. however:
- order-1 creates serial dependency chains: symbol N depends on symbol N-1
- wave32/wave64 parallel decode requires each lane to decode independently
- block-reset variants (reset context every 256/1024 symbols) reduce but do not eliminate the serial bottleneck within each block
- the existing shk2_4w kernel achieves >220 GB/s precisely because it is fully parallel (4-way interleaved tans + raw sm6)
- any order-1 variant would need a fundamentally different kernel architecture and is unlikely to hit 220 GB/s

**verdict: order-1 is a cpu-side (prefill/repack) opportunity only, not a gpu decode path opportunity.**

## 4. honest verdict: exact MiB recoverable losslessly

### gpu-feasible savings (bit-exact, >=220 GB/s decode)
| source | MiB saved | mechanism | gpu kernel impact |
|---|---|---|---|
| **embed raw -> shk2_4w** | **525** | apply existing shk2_4w row-independent | same kernel, row-per-token parallel |
| **expert slab padding** | **62.9** | 4K -> 512B alignment | none, dma reads unchanged |
| **dense zero-order gap** | **~55** | per-tensor/per-layer shk2 tables | +4.9 MiB tables, same kernel |
| **vision zero-order gap** | **~40** | per-tensor shk2 tables | same as dense |
| **table section padding** | **0.4** | 4K -> 64B alignment | none, init-time only |
| **dense inter-tensor padding** | **2.1** | tighter packing for small tensors | none |
| **total** | **~685 MiB** | | |

### translation to resident slots and latency
- **+685 MiB / 100 MiB per 35 slots = +239 expert slots** (3595 -> 3834 resident)
- **-685 MiB / 100 MiB per 0.40 ms = -2.74 ms** off the 250 GB/s dram floor
- **-685 MiB SSD miss bytes** per full weights read from nvme

### not recoverable (already at shannon floor)
| component | size | h0 measured | raw bits | gap |
|---|---|---|---|---|
| dense sm6 bitplanes | 2069 MiB | 5.999 | 6.0 | 0.001 b/w (zero) |
| dense tans stream | 1574 MiB | 7.999/byte | 8.0 | ~0.01% (tans overhead) |
| moe mxfp4 nibbles | ~28 GiB | 3.89 | 4.0 | 0.11 b/w (2.5%, already captured by huf_pair) |
| moe orig_col | ~56 MiB | 11.78 | log2(na) | 0 (max permutation entropy) |
| moe e8m0 scales | already 4.35x compressed | n/a | n/a | already tans-coded |
| penumbra lm_head | 0 MiB | n/a | n/a | already deduplicated |

### not gpu-feasible (cpu-only opportunity)
| source | theoretical MiB | why not gpu |
|---|---|---|
| dense order-1 context | ~1500 MiB | serial dependency blocks wave32/wave64 parallel decode |
| embed order-1 context | ~830 MiB | same serial dependency issue |
| cross-row/col delta coding | ~200-400 MiB | requires 2D context, serial in one dimension |

## 5. recommendations for v7

1. **compress embed with shk2_4w** (save 525 MiB, highest priority, zero risk, existing kernel)
2. **reduce expert slab alignment from 4K to 512B** (save 62.9 MiB, trivial change)
3. **reduce table section alignment from 4K to 64B** (save 385 KiB, trivial)
4. **per-layer shk2 tables for dense** (save ~55 MiB net, moderate complexity)
5. **per-tensor shk2 tables for vision** (save ~40 MiB, moderate complexity)
6. **do NOT pursue order-1 context coding for gpu decode** (fundamentally incompatible with 220+ GB/s target)
7. **do NOT pursue sm6 bitplane compression** (measurably at shannon floor, zero savings)

## methodology notes

- all measurements cpu-only, nice -n 19, single-threaded, peak rss < 0.5 GiB
- total data read from v6.nc16: < 100 MiB (toc + sampled slices only)
- dense/moe/vision ground truth read from safetensors source (read-only)
- no gpu/npu access (hip_visible_devices="", rocr_visible_devices="")
- no repo files modified, no builds, no commits
- all entropy measurements are zero-order unless explicitly labeled order-1
- sm6 bitplane extraction: each u32 contains 4x 6-bit fields at bits [5:0], [11:6], [17:12], [23:18]
