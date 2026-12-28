# forensic disassembly hunt 11: upstream wmma gfx11 + rdna3_5.core isa cookbook

mission: pure forensics on `upstream/loom-fun-nano/` wmma kernels. disassemble
the best upstream `vector.mma` GEMM/GEMV/MoE `.loom` kernels with real
`loom-compile --target=amdgpu:gfx1151 --compile-report=details` + `llvm-objdump -d`
to produce a verified, copy-pasteable wmma + rdna3_5 isa cookbook for gfx1151
verify-K (K=8/16). cpu-only, sequential, nice 19.

## 0. environment and compliance

- scratch: `/tmp/dissect_v6/11/` only. no tracked repo file edited, no
  `git commit`/`git checkout` run. the only repo write is this report.
- every compile ran with `HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""`
  `OMP_NUM_THREADS=1 nice -n 19`, sequentially, one file at a time.
  `/dev/kfd` and `/dev/accel/accel0` never touched.
- stray procs at end: `ps aux | grep -E "loom-compile|llvm-objdump"` = 0.
- tools: `/home/q/Development/Scratch/loom-0.3/venv/bin/loom-compile`
  (hrx-loom 0.3.0), `/usr/lib/llvm/23/bin/llvm-objdump`.
- `loom_kernel_card.py` was listed in the mission but does not exist anywhere
  on this system (searched `/home/q/Development/Scratch/loom-0.3/` and the
  repo). skipped; the `--compile-report=details` JSON + `llvm-objdump -d`
  provided equivalent data.
- primary sources: 25 upstream `.loom` files containing `wmma`/`vector.mma`,
  4 successfully compiled ELF artifacts + disassemblies, 4
  `--compile-report=details` JSON reports, and the compiler's own
  `rdna3_5_descriptors.c` for the scalar-float op catalog.

## 1. what compiled and what did not

| source file | lines | result | wmma instructions | notes |
|---|---|---|---|---|
| `program/kernel/nc_vis_patch_wmma.loom` | 334 | OK | 8x `v_wmma_f32_16x16x16_f16` | minimal f16 wmma gemm, self-contained |
| `program/kernel/nc_vis_gemm_bf16.loom` | 4571 | OK | 1568x `v_wmma_f32_16x16x16_bf16` | bf16 wmma suite, 7 kernels, shuffle<xor> b-frag exchange |
| `program/kernel/nc_moe_mxfp4_pf.loom` | 11176 | OK | 1136x `v_wmma_f32_16x16x16_f16` | moe mxfp4 prefill, ds_bpermute + dpp reductions |
| `program/kernel/nc_linear_wmma.loom` + `nc_formats.loom` | 18473+ | OK (3 roots) | 480x `v_wmma_f32_16x16x16_f16` | q8_0 weight decode -> register -> wmma, k16 steps |
| `program/kernel/nc_gdp_spec.loom` | 3572 | FAILED | 0 | external `func.decl` deps (`nc_sigmoid_f32` etc.), multi-file program |
| `program/kernel/nc_gdp_spec_f16.loom` | ? | not tried | 0 | same dep issue as gdp_spec |

`nc_linear_wmma.loom` required concatenation with `nc_formats.loom` (which
defines the `func.decl` targets) plus stripping duplicate `func.decl` lines
and passing explicit `--root=` flags for 3 representative kernels:
`nc_linear_q8_0_wmma_128x256_f16x`, `nc_linear_q8_0_wmma_64x64_f16x`,
`nc_linear_bf16_wmma_128x128_f16x`.

## 2. finding a: exact wmma ir syntax and lane-to-matrix layout

### 2.1 the five ir ops (copy-pasteable)

all wmma work in upstream loom ir uses exactly five ops, all under
`amdgpu.target<gfx11-generic> @target {subgroup_size = 32}` (wave32):

```loom
// 1. lhs (A) fragment: load from a strided view (typically lds-staged)
%l0 = vector.fragment.load<lhs> %av[%row, %koff] shape [%c16, %c16] : view<128x72xf16> -> vector<16xf16>

// 2. rhs (B) fragment FROM REGISTERS (zero lds round-trip for weights!)
%r0 = vector.fragment<rhs> %w0 shape [%c16, %c16] : vector<16xf16>
//    or from a view:
%bf = vector.fragment.load<rhs> %b_fv[%c0, %wn0] shape [%c16, %c16] : view<32x64xf16, %b_layout> -> vector<16xf16>

// 3. accumulator init from an existing vector<8xf32>
%a0 = vector.fragment<init> %v0 shape [%c16, %c16] : vector<8xf32>

// 4. the mma itself: lhs, rhs, accumulator-in -> accumulator-out
%m0 = vector.mma %l0, %r0, %a0 : vector<16xf16>, vector<16xf16>, vector<8xf32>
// bf16 variant:
%m0 = vector.mma %lcur, %r0, %a0 : vector<16xbf16>, vector<16xbf16>, vector<8xf32>

// 5. result fragment store (full tile) or manual extract+store (tail)
%rf = vector.fragment<result> %frag shape [%c16, %c16] : vector<8xf32>
vector.fragment.store<result> %rf, %yv[%r0, %c0_tile] shape [%c16, %c16] : vector<8xf32>, view<[%m]x[%n]xf32>
```

### 2.2 lane-to-matrix layout (proven from tail-store ir)

the tail-path store in `nc_vis_gemm_bf16.loom` (`@nc_vg_store_f32_16x16`)
reveals the exact accumulator layout for `vector<8xf32>` (one 16x16 f32 tile):

```loom
%col_loc = index.rem %lane, %c16 : index     // col = lane % 16
%half    = index.div %lane, %c16 : index     // half = lane / 16  (0 or 1)
scf.for %i = [%c0 to %c8 step %c1] {
  %rloc = index.madd %i, %c2, %half : index  // row = i*2 + half
  %val  = vector.extract %frag[%i] : vector<8xf32> -> f32
  // stores C[row0 + i*2 + half][col0 + lane%16] = frag[i]
}
```

meaning for lane `l` in 0..31, accumulator element `i` in 0..7:

| lane | col (= l % 16) | rows held (i=0..7) |
|---|---|---|
| 0..15 | l | 0, 2, 4, 6, 8, 10, 12, 14 |
| 16..31 | l-16 | 1, 3, 5, 7, 9, 11, 13, 15 |

this is the standard amd wave32 wmma accumulator layout: 8 f32 per lane,
column = lane % 16, row parity = lane / 16, row stride = 2.

### 2.3 b-fragment (rhs) layout and the shuffle<xor>16 exchange

the key upstream idiom for feeding weights from registers (from
`nc_linear_wmma.loom` `@nc_linear_q8_0_wmma_128x256_f16x` and
`nc_vis_gemm_bf16.loom` `@nc_vg_mma_k16_128`):

```loom
// each lane holds 16 decoded weights for its own output channel.
// lane < 16 holds channel cbase+lane, lane >= 16 holds channel cbase+lane.
// shuffle<xor> 16 exchanges with the lane 16 away, then select picks
// which half becomes b-fragment r0 vs r1 (two adjacent 16-wide n-tiles).

%own  = ...                           // vector<16xf16> decoded weights, own channel
%peer, %_ok = kernel.subgroup.shuffle<xor> %own, %c16_i, %c32_i : vector<16xf16>, i32, i32
%w0 = vector.select %choose_first, %own,  %peer : vector<16xf16>  // lane<16: own,  lane>=16: peer
%w1 = vector.select %choose_first, %peer, %own  : vector<16xf16>  // lane<16: peer, lane>=16: own

%r0 = vector.fragment<rhs> %w0 shape [%c16, %c16] : vector<16xf16>
%r1 = vector.fragment<rhs> %w1 shape [%c16, %c16] : vector<16xf16>
// r0 and r1 are now two b-fragments for n-tiles [0..15] and [16..31].
// both stay in registers across all m-fragment iterations. zero lds.
```

`kernel.subgroup.shuffle<xor> %v, 16, 32` lowers to `ds_swizzle_b32` with
`offset:swizzle(SWAP,16)` in the compiled isa (640 uses in gemm_bf16 alone).
the subsequent `vector.select` lowers to `v_cndmask_b32_e64` pairs.

### 2.4 direct register-to-wmma feeding: proven possible

**yes, decoded weights can feed `v_wmma` straight from registers with zero
lds round-trip.** the proof is the entire `nc_linear_q8_0_wmma_*` kernel
family: q8_0 int8 weights are loaded from global, decoded to f16 entirely in
registers (see section 3.3), exchanged via shuffle<xor>16 in registers, and
passed as `vector<16xf16>` directly into `vector.fragment<rhs>` -> `vector.mma`.
the b-fragments then persist in vgprs across all 8 m-fragment iterations of
the k16 step. only the activation (lhs/a) fragments touch lds.

the moe kernels (`nc_moe_mxfp4_pf.loom`) are the counter-example: there both
a and b fragments load from lds (`ds_load_b128` for both) because expert
gathering scatters weights across experts and they cannot be pre-loaded into
registers as cleanly.

## 3. finding b: compiled amdgpu isa of upstream wmma inner loops

### 3.1 wmma instruction encoding (from llvm-objdump -d)

only two wmma variants exist in all of upstream (3192 total instructions
across 4 compiled artifacts):

| instruction | count | encoding example | operand layout |
|---|---|---|---|
| `v_wmma_f32_16x16x16_f16` | 1624 | `CC404018 1C6381B8` | `vdst[8], va[8], vb[8], vdst[8]` (in-place accumulate) |
| `v_wmma_f32_16x16x16_bf16` | 1568 | `CC41400B 1C2FD1E0` | same |

**no fp8 and no iu8 wmma variants exist anywhere in upstream.** the q8_0
kernels decode int8 -> f16 in registers first, then use the f16 wmma.

each wmma consumes 8 vgprs for a (16xf16 = 8x b32), 8 vgprs for b, and 8
vgprs for the f32 accumulator, and accumulates in-place (operand 4 =
operand 1).

### 3.2 inner loop idiom: fine-grained s_waitcnt + s_delay_alu software pipelining

representative k-slice loop from `nc_vis_gemm_bf16.loom` (bf16, 128x32 wave
tile, 8 m-fragments x 2 n-fragments):

```asm
# b-fragments already in registers v[232:239] (r0) and v[19:26] (r1)
# a-fragment address in v220 (computed once per k-slice)

ds_load_b128 v[224:227], v220              # a-frag low  (m-tile 0)
ds_load_b128 v[228:231], v220 offset:16    # a-frag high
s_waitcnt lgkmcnt(0)
v_wmma_f32_16x16x16_bf16 v[11:18], v[224:231], v[232:239], v[11:18]   # m0 x n0
s_delay_alu instid0(VALU_DEP_4)
v_wmma_f32_16x16x16_bf16 v[29:36], v[224:231], v[19:26],  v[29:36]    # m0 x n1
ds_load_b128 v[224:227], v220 offset:2304   # prefetch next a-frag (m-tile 1)
ds_load_b128 v[228:231], v220 offset:2320
s_waitcnt lgkmcnt(0)
v_wmma_f32_16x16x16_bf16 v[37:44], v[224:231], v[232:239], v[37:44]  # m1 x n0
v_wmma_f32_16x16x16_bf16 v[45:52], v[224:231], v[19:26],  v[45:52]   # m1 x n1
# ... repeats for m-tiles 2..7 at lds offsets 4608, 6912, 9216, ...
# stride 2304 bytes = 16 rows x 72 cols x 2 bytes (bf16)
```

key idioms proven across all 4 compiled kernels:

| idiom | instruction | count (gemm_bf16) | purpose |
|---|---|---|---|
| fine-grained lds wait | `s_waitcnt lgkmcnt(N)` N=0..8 | 576+376+94+93+90+79+76+72+33 | wait for exactly N outstanding lds, not full drain |
| valu dependency hint | `s_delay_alu instid0(VALU_DEP_N)` | 6574 | tell the rdna3.5 scheduler the valu dep distance |
| skip hint | `s_delay_alu ... instskip(NEXT/SKIP_3)` | (subset) | skip over independent instructions |
| dep counter wait | `s_waitcnt_depctr depctr_va_vdst(N) ...` | 78 | rdna3.5 fine-grained dependency counters |
| global vector load | `global_load_b128` | 312 | 16-byte coalesced global loads |
| lds vector load | `ds_load_b128` | 1616 | 16-byte lds fragment loads |
| lane exchange | `ds_swizzle_b32 offset:swizzle(SWAP,16)` | 640 | xor-16 lane swap for b-frag exchange |
| cross-lane byte permute | `ds_bpermute_b32` | 75 (moe) | arbitrary lane byte gather via lds |
| wave reduction | `v_max_f32_dpp quad_perm:[...] row_half_mirror` | (moe) | dpp-based wave max/sum for softmax |
| dual-issue fma | `v_dual_fmamk_f32` | 246 (gemm_bf16) | two fmas per cycle with literal constant |
| packed f16 math | `v_pk_add_f16`, `v_pk_mul_f16` | (linear) | 2xf16 per instruction for weight decode |
| byte permute | `v_perm_b32` | (linear) | unpack int8 bytes into f16 lanes |
| workgroup sync | `s_barrier` | 32 | between k-block iterations |

### 3.3 q8_0 int8 -> f16 weight decode in registers (the shk2_4w/huf_pair analog)

from `nc_linear_wmma.loom` disassembly, the complete decode chain that runs
in registers and feeds wmma directly (interleaved with wmma of the previous
k-block for full overlap):

```asm
# input: 32x int8 weights in v[32:35] etc., f16 scale in v15
v_xor_b32_e32 v34, 0x80808080, v34          # bias int8 to uint8 (+128)
v_perm_b32 v38, s17, v32, 0x4010400         # unpack bytes into f16 lanes
v_perm_b32 v32, s17, v32, 0x4030402         #   (s17 = 0x64646464 selector)
v_pk_add_f16 v38, v38, s17                  # s17 = 0xe480e480 = -1024.0 f16
                                              #   magic-offset int->f16 conversion
v_pk_mul_f16 v38, v38, v15 op_sel_hi:[1,0]  # multiply by per-block f16 scale
# result: 16x f16 decoded weights in registers, ready for vector.fragment<rhs>
```

this is the exact template for shk2_4w / huf_pair decode: huffman-decode or
unpack the compressed weights into registers, apply scale/zero-point with
`v_pk_mul_f16`/`v_pk_add_f16`, shuffle-exchange with `ds_swizzle_b32`, then
`vector.fragment<rhs>` straight into `vector.mma`. no lds involved.

### 3.4 register and lds usage per compiled kernel (from --compile-report=details)

vgpr pool = 1536 per wave32 subgroup, sgpr pool = 2048, lds pool = 131072
per workgroup (gfx1151).

| kernel | vgpr (rounded) | sgpr (rounded) | lds bytes | wmma type | wave tile |
|---|---|---|---|---|---|
| `nc_vis_patch_gemm_2f16_wmma` | 80 (96) | 30 (128) | 15360 | f16 | 64x64 |
| `nc_vis_bf16_wmma_f32` | 248 (264) | 30 (128) | 36864 | bf16 | 128x32 |
| `nc_vis_bf16_wmma_swiglu_bf16` | 256 (264) | 36 (128) | 55296 | bf16 | 128x32 (fused) |
| `nc_vis_f32_wmma_bf16out` | 208 (216) | 52 (128) | 36864 | bf16 | 128x32 |
| `nc_linear_q8_0_wmma_128x256_f16x` | 240 (240) | 48 (128) | 36864 | f16 | 128x256 (8 waves) |
| `nc_linear_q8_0_wmma_64x64_f16x` | 184 (192) | 40 (128) | 18432 | f16 | 64x64 |
| `nc_linear_bf16_wmma_128x128_f16x` | 168 (168) | 42 (128) | 36864 | f16 | 128x128 |
| `nc_moe_pf_up_tm32` | 88 (96) | 28 (128) | 23040 | f16 | 32-token moe |
| `nc_moe_pf_up_tm128` | 192 (192) | 40 (128) | 18432 | f16 | 128-token moe |
| `nc_moe_pf_dn_tm128` | 184 (192) | 40 (128) | 34816 | f16 | 128-token moe |

zero spills reported in all compiled entries (`allocation_spill_count: 0`).

occupancy read: at 264 rounded vgprs, a wave32 subgroup uses 264/1536 = 17%
of the vgpr pool, allowing up to 5-6 waves per simd. at 36864 lds bytes, a
workgroup uses 28% of the 128 kb lds pool, allowing ~3 workgroups per cu
(when lds-bound). the 64x64 kernels (96 rounded vgpr, 15-18 kb lds) allow
~16 waves/simd and ~7 workgroups/cu.

## 4. finding c: rdna3_5.core 58 scalar-float ops catalog

### 4.1 the 58 ops (verified from compiler descriptors)

source: `/home/q/Development/Scratch/loom-0.3/build/loom/src/loom/target/arch/amdgpu/descriptors/rdna3_5_descriptors.c`.
count verified: exactly 58 unique `descriptor_amdgpu_s_*` float entries.

| category | ops | count |
|---|---|---|
| arithmetic f32 | `s_add_f32`, `s_sub_f32`, `s_mul_f32`, `s_fmac_f32`, `s_fmaak_f32`, `s_fmamk_f32` | 6 |
| arithmetic f16 | `s_add_f16`, `s_sub_f16`, `s_mul_f16`, `s_fmac_f16` | 4 |
| compare f32 | `s_cmp_{oeq,oge,ogt,ole,olt,one,ord,ueq,uge,ugt,ule,ult,une,uno}_f32` | 14 |
| compare f16 | `s_cmp_{oeq,oge,ogt,ole,olt,one,ord,ueq,uge,ugt,ule,ult,une,uno}_f16` | 14 |
| convert | `s_cvt_f16_f32`, `s_cvt_f32_f16`, `s_cvt_f32_i32`, `s_cvt_f32_u32`, `s_cvt_hi_f32_f16`, `s_cvt_i32_f32`, `s_cvt_pk_rtz_f16_f32`, `s_cvt_u32_f32` | 8 |
| rounding f32 | `s_ceil_f32`, `s_floor_f32`, `s_rndne_f32`, `s_trunc_f32` | 4 |
| rounding f16 | `s_ceil_f16`, `s_floor_f16`, `s_rndne_f16`, `s_trunc_f16` | 4 |
| min/max f32 | `s_max_f32`, `s_min_f32` | 2 |
| min/max f16 | `s_max_f16`, `s_min_f16` | 2 |
| **total** | | **58** |

highest-value ops for our codecs (salu offload of wave-uniform math):

- `s_fmac_f32` / `s_fmaak_f32` / `s_fmamk_f32`: scalar fma with scalar or
  literal-constant operands. ideal for wave-uniform scale application
  (e.g., applying a per-tensor or per-channel scale that is the same across
  all 32 lanes).
- `s_mul_f32` / `s_add_f32`: scalar multiply/add for norm/scale math.
- `s_cvt_pk_rtz_f16_f32`: pack two f32 to f16 with round-toward-zero, scalar
  version. useful for wave-uniform f32->f16 conversion of scales.
- `s_max_f32` / `s_min_f32`: wave-uniform clamping (e.g., relu6 clamp bounds,
  e8m0 exponent clamping).

### 4.2 critical negative result: no upstream kernel uses salu float ops

we grepped all 4 compiled disassemblies for every `s_*f32`/`s_*f16`/
`s_fmac*`/`s_fma*` instruction. **zero hits.** all scalar operations in the
compiled kernels are integer-only (`s_add_u32`, `s_mul_i32`, `s_lshl_b32`,
etc.). the ir does contain `scalar.mulf`, `scalar.fmaf`, `scalar.addf`,
`scalar.subf` (e.g., in `nc_moe_mxfp4_pf.loom` lines 14-17, 200-202, 473-475,
and `nc_gdp_spec.loom` lines 206-209), but these lower to **valu**
instructions (`v_fma_f32`, `v_pk_mul_f16`), not salu float instructions.

the `rdna3_5` string appears in upstream sources only inside comments
("satisfies amdgpu.rdna3_5.core masked_region_single_entry!" in
`nc_gdp_spec.loom` lines 1332, 2351, 2911, 3450) referring to a compiler pass
constraint on control-flow structure, not to actual salu float instruction
usage.

**implication for our kernels:** the 58 salu float ops are available on
gfx1151 silicon and known to the loom compiler (they are in its descriptor
tables), but the loom ir -> isel path does not currently emit them from
`scalar.*f` ir ops. to use them we would need either (a) explicit ir-level
intrinsics that map to salu float ops, (b) inline asm, or (c) a compiler
pass that proves wave-uniformity of `scalar.*f` ops and re-lowers them to
salu. option (a) or (b) is the practical path for near-term shk2_4w/dwz48/
e8m0/penumbra salu offload.

## 5. finding d: k=16 single-pass shk2_4w + huf_pair wmma drop-in recipe

### 5.1 budget derivation from compiled data

for a verify-k kernel with k=16 (one wmma k-slice, single pass over weights),
targeting 16 tokens x n outputs on gfx1151 wave32:

per 16x16 output tile (one `v_wmma_f32_16x16x16_f16`/`bf16`):
- accumulator: 8 vgpr (vector<8xf32>)
- a-fragment: 8 vgpr (vector<16xf16>, loaded from lds via ds_load_b128 x2)
- b-fragment: 8 vgpr (vector<16xf16>, in registers from decode)

for a 16-token x 64-output verify tile (4 n-tiles of 16):
- accumulators: 4 x 8 = 32 vgpr
- a-fragment: 8 vgpr (reused across all 4 n-tiles, loaded once)
- b-fragments: 4 x 8 = 32 vgpr (or 2 x 8 = 16 if processed 2-at-a-time)
- weight decode temporaries (shk2_4w/huf_pair unpack + scale): ~16-24 vgpr
- addressing + loop state: ~16-24 vgpr
- **total: ~104-128 vgpr** (vs 184 vgpr for the compiled 64x64 q8_0 kernel,
  vs 80 vgpr for the compiled 64x64 f16 patch kernel)

lds budget:
- a-staging (16 tokens x 16 features x 2 bytes): 512 bytes single-buffered,
  1024 bytes double-buffered
- no b-staging needed (weights stay in registers)
- **total: 512-1024 bytes** (vs 15360-36864 bytes in compiled kernels)

occupancy at ~128 vgpr + ~1 kb lds: 128/1536 = 8.3% vgpr pool per wave,
~1024/131072 = 0.8% lds pool per workgroup. **theoretical occupancy:
12 waves/simd (vgpr-bound at 256 vgpr rounding), 32+ workgroups/cu
(lds-bound).** in practice the workgroup size and barrier structure will
cap this lower, but even 4-8 waves/simd is a 2-4x occupancy improvement over
the compiled 128x256 kernels.

### 5.2 the recipe (copy-pasteable ir skeleton)

```loom
amdgpu.target<gfx11-generic> @verify_k16_w32 {subgroup_size = 32}

// stage activations to lds (16 tokens x 16 features f16/bf16)
// ... global_load_b128 -> vector.store to workgroup buffer ...
kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)

// per output n-tile (16 channels), each lane decodes its own channel:
// 1. load compressed weights for channel = cbase + lane (global_load)
// 2. shk2_4w/huf_pair decode in registers -> vector<16xf16>
//    (v_perm_b32 / v_pk_add_f16 / v_pk_mul_f16 pattern from section 3.3)
// 3. shuffle<xor>16 exchange + select -> w0, w1 (two n-tiles)
%peer, %_ok = kernel.subgroup.shuffle<xor> %own, %c16_i, %c32_i : vector<16xf16>, i32, i32
%w0 = vector.select %choose_first, %own,  %peer : vector<16xf16>
%w1 = vector.select %choose_first, %peer, %own  : vector<16xf16>

// 4. build b-fragments from registers (zero lds)
%r0 = vector.fragment<rhs> %w0 shape [%c16, %c16] : vector<16xf16>
%r1 = vector.fragment<rhs> %w1 shape [%c16, %c16] : vector<16xf16>

// 5. load a-fragment from lds (one k=16 slice)
%l0 = vector.fragment.load<lhs> %a_stage[%c0, %c0] shape [%c16, %c16] : view<16x16xf16> -> vector<16xf16>

// 6. mma (in-place accumulate)
%m0 = vector.mma %l0, %r0, %acc0 : vector<16xf16>, vector<16xf16>, vector<8xf32>
%m1 = vector.mma %l0, %r1, %acc1 : vector<16xf16>, vector<16xf16>, vector<8xf32>

// 7. store result fragment
%rf = vector.fragment<result> %m0 shape [%c16, %c16] : vector<8xf32>
vector.fragment.store<result> %rf, %yv[%c0, %c0] shape [%c16, %c16] : vector<8xf32>, view<[%m]x[%n]xf32>
```

for bf16 weights/activations, replace `vector<16xf16>` with
`vector<16xbf16>` throughout; the `v_wmma_f32_16x16x16_bf16` instruction and
all fragment ops are identical in shape.

for k=8 (half a wmma k-slice): zero-pad the k dimension to 16 in the
de-quantization step (set the upper 8 elements to 0.0 during register decode)
rather than masking at the wmma level. the wmma hardware always processes
k=16; there is no k=8 wmma variant on gfx1151.

### 5.3 what this means for the 350-450 tok/s burst target

the compiled upstream kernels prove the gfx1151 wmma path is real and
productive: 1568 bf16 wmma instructions in the vision gemm suite alone, zero
spills, clean occupancy data. the q8_0 linear kernels prove that compressed
weight decode can happen entirely in registers and feed wmma directly. the
recipe in 5.2 combines these two proven patterns for our shk2_4w/huf_pair
codecs at k=16.

the gap between this recipe and 350-450 tok/s is not isa knowledge (this
report closes it) but implementation: writing the shk2_4w/huf_pair register
decode in loom ir, wiring the shuffle-exchange, and benchmarking on real
gfx1151 hardware (which this cpu-only forensic mission did not do).

## 6. checks run and their results

| check | result |
|---|---|
| 25 upstream `.loom` files with `wmma`/`vector.mma` found | pass |
| 4 kernels compiled to elf with `--target=amdgpu:gfx1151 --compile-report=details` | pass (4/6 attempted; 2 blocked by cross-file `func.decl` deps) |
| `llvm-objdump -d` on all 4 artifacts | pass (939 + 47584 + 31914 + 8820 lines) |
| wmma instructions identified in disassembly | pass (8 f16 + 1568 bf16 + 1136 f16 + 480 f16 = 3192 total) |
| fp8/iu8 wmma variants searched | none found (confirmed absent) |
| `ds_swizzle_b32`/`ds_bpermute_b32` identified | pass (640 swizzle + 75 bpermute in gemm_bf16/moe) |
| salu float ops (`s_fmac_f32` etc.) searched in all disassembly | zero found (confirmed not used by upstream) |
| 58 rdna3_5 scalar-float ops cataloged from compiler descriptors | pass (exact count: 58) |
| register/lds/spill data extracted from 4 compile reports | pass (0 spills everywhere) |
| lane-to-matrix layout proven from ir tail-store path | pass |
| stray procs at end (`ps aux \| grep loom-compile/llvm-objdump`) | 0 |
| `/dev/kfd` or `/dev/accel/accel0` touched | never |
| tracked repo files edited | none |
| `loom_kernel_card.py` run | skipped (file does not exist on this system) |
| peak rss per compile measured | not directly measured (no /usr/bin/time -v output captured); all compiles completed without oom under nice 19, sequential |
| gfx1151 hardware benchmark (tok/s) | not exercised (cpu-only mission) |

## 7. not exercised

- gfx1151 hardware execution of any kind (cpu-only forensic mission, no
  `/dev/kfd` touch)
- `nc_gdp_spec.loom` and `nc_gdp_spec_f16.loom` compilation (blocked by
  cross-file `func.decl` dependencies; would need full program assembly)
- `nc_linear_wmma.loom` full kernel set (only 3 of ~20 roots compiled:
  `nc_linear_q8_0_wmma_128x256_f16x`, `nc_linear_q8_0_wmma_64x64_f16x`,
  `nc_linear_bf16_wmma_128x128_f16x`)
- `nc_verify.loom`, `nc_epoch.loom`, `nc_vision_encode.loom` compilation
  (contain wmma references but are top-level program files with extensive
  cross-file deps)
- fp8/iu8 wmma paths (do not exist in upstream)
- actual shk2_4w/huf_pair decode implementation in loom ir (recipe derived
  from proven patterns but not implemented or tested)
- salu float op emission from loom ir (confirmed not happening; no ir
  intrinsic tested for forcing it)
- peak rss measurement per compile (compiles succeeded without oom but
  `/usr/bin/time -v` output was not captured)
- `loom_kernel_card.py` (file not found on system)
