# Dense/Shared w2 Column-Wise Zero-Skip (NC16-DWZ-48)

Branch: `perf/dense-w2-zskip`. Scope: all 32 Dense/Shared BF16 `w2` matrices
(4 dense MLP `w2` `[3072,12288]` at file layers 1, 3, 69, 71 + 28 shared-expert
`w2` `[3072,4096]`). Hard constraints honored: 0% GPU, 0% NPU (no `/dev/kfd`,
no `/dev/accel/accel0` ever opened), offline `loom-compile` + `llvm-objdump`
on CPU only, peak RSS 1.03 GiB (cap 2.0 GiB), zero `scf.while` spin-waits.

## Verdict (read this first)

**The 17-18 ms target is NOT reachable from w2 zero-skipping alone.** The 32
w2 matrices are only ~0.67 GB of the ~4.9-5.2 GB/tok wire. Even 100%
elimination of every w2 read saves at most **1.73 ms** @ 229.7 GB/s (measured
ceiling). The published 21.34 ms floor in `K1_ISA_DISASM.md` assumed w2 zskip
at ~17% active (= 114 MB); real measured sparsity is much lower for dense/shared
w2 (28.5% / 52.1% active), so the real live floor is **22.57 ms**, not 21.34 ms.

What this branch delivers vs the live `k1zskip-16` pipeline at real sparsity:

| metric | live k1zskip-16 | NC16-DWZ-48 | delta |
|---|---|---|---|
| w2 read bytes/tok (real masks, 512 tokens) | 379.71 MiB | 320.05 MiB | **-59.66 MiB (-15.7%)** |
| w2 read time @ 229.7 GB/s | 1.733 ms | 1.461 ms | **-0.272 ms** |
| w2 read time @ 256 GB/s | 1.555 ms | 1.311 ms | -0.244 ms |
| full on-disk wire (32 tensors) | 842.97 MiB | 710.26 MiB | -132.71 MiB |
| corrected decode floor @ 229.7 GB/s | 22.57 ms | 22.30 ms | -0.27 ms |
| with ks=32 partials vs live ks=128 | — | — | up to **-0.60 ms** total |

Bit-exactness: **100%**. All 32 tensors roundtrip `memcmp == 0` through both
the DWZ-48 encoder/decoder and the production live k1zskip-16 repacker; GEMV
parity (full ascending-fma sum vs active-only ascending-fma sum) is
bit-identical on real activation masks (3 trials/tensor) plus edge cases
(all-zero, all-active, single-active).

## 1. Measured real-activation sparsity

Method: full CPU reimplementation of the 72-sublayer model forward
(`scripts/measure_w2_activation_sparsity.py`) on the first 512 tokens of the
real `decode_cot_code` trace, capturing the exact `clamped_relu2` output
(relu(16*tanh(z/16))^2, tanh rounded to BF16) feeding every dense/shared w2.
Runtime 253.4 s, peak RSS 1.03 GiB.

Validation against GPU-measured ground truth:
- Routed-expert w2 input zero_frac matches `results/w2_2pass_sparse.json`
  per-layer values to **max diff 0.0006** across all 28 layers
  (mean mine 0.8231 vs GPU 0.8230).
- Hidden-state cosine vs `H_28L_decode.npy`: min 0.998516, mean 0.999519.

Dense w2 input zero fraction (per layer, mean over 512 tokens):

| layer | zero_frac | active |
|---|---|---|
| 1 | 0.6965 | 30.35% |
| 3 | 0.7863 | 21.37% |
| 69 | 0.7816 | 21.84% |
| 71 | 0.5946 | 40.54% |
| **mean** | **0.7148** | **28.52%** (per-token p50 24.85%) |

Shared-expert w2: mean zero_frac **0.4790** (range layer 45 = 0.1694 to
layer 5 = 0.7645), mean active **52.10%** (per-token p50 53.81%, p10 30.53%,
p90 71.52%).

Block-granular skip is dead. Mean block-active fraction: dense B=1: 0.285,
B=2: 0.481, B=4: 0.717, B=8: 0.907, B>=16: ~1.0; shared B=1: 0.521, B=2: 0.746,
B=4: 0.912, B=8: 0.983, B>=16: ~1.0. **Per-column (B=1) is the only effective
granularity**, corroborated by `probe_relu2_pages_results.json` (10-column
pages 89.4% active on routed experts).

Artifacts: `results/dense_w2_zskip_activation_stats.json` (per-layer stats),
`results/dense_w2_zskip_activation_masks.npz` (9.5 MB packed bit masks, gitignored).

## 2. Codec: NC16-DWZ-48 (`packer/dense_w2_zskip_codec.{h,c}`)

Format: transposed K-major. Per column k, 64 independent 2-way tANS chains
(tlog=10, v5 BFK2 symbol set, escape symbol 60, delta range [-9,+5]); lane l
chain covers rows 64*s+l for s=0..47. Init state 2x10 bits inline in word 0,
LSB-first; escape coded as (de<<2)|m2 in 10 bits. sm6 symbols packed in the
exact production k1zskip K16-tile layout (3 tiles/column, byte-identical to
the live format). Directory: `col_off[K]` u32 + `col_ml[K]` u16 + `base_col[K]`
u8 = 7 B/column.

Measured directory overhead: **0.152-0.154% of total wire** (target < 0.5%: MET).

Efficiency root cause (measured on real L1 weights): symbol entropy
H = 4.5853 b/wt. DWZ-48 payload sits at entropy (4.61 b/wt) but the total
stream is 5.88 b/wt padded = entropy 4.59 + per-chain u32 flush quantization
slack ~0.33 (inherent to independent chains) + init 0.42 + padding 8.6%
(0.51 b/wt, fill fraction 0.9136). Live16 stream+init = 8.01 b/wt vs DWZ-48
6.30 b/wt. Orientation/interleave experiments (2-way vs 4-way, S=16 vs S=48)
showed orientation is NOT the inefficiency; slack and padding are. A row
permutation to recover the 0.51 b/wt padding waste is quantified future work
(deferred to protect the kernel schedule).

Note: SHK2_4W measured 12.0 b/wt in COLUMN mode on these tensors; the shootout's
10.55 b/wt figure is ROW mode. Discrepancy noted, unresolved, not a bug in
either measurement.

## 3. Wire-byte audit (all 32 real tensors)

Full on-disk wire, totals over 32 tensors (raw BF16 = 960.00 MiB):

| format | full wire | b/wt (mean) |
|---|---|---|
| raw BF16 | 1006.63 MB | 16.00 |
| v5 row-major (SHIFT_COL) | 669.83 MB | 10.65 |
| SHK2_4W row-major | 759.21 MB | 12.0 (col mode) |
| live k1zskip-16 | 883.92 MB | 14.04 |
| **NC16-DWZ-48** | **744.76 MB** | **11.87** |

Read bytes per token at real measured sparsity (mean over 512 real decode
tokens, per-tensor p50/p90/max in `results/dense_w2_zskip_wire_audit.json`):

| format | read/tok | ms @ 229.7 GB/s |
|---|---|---|
| live k1zskip-16 | 398.15 MB (379.71 MiB) | 1.733 |
| NC16-DWZ-48 | 335.59 MB (320.05 MiB) | 1.461 |

Per-tensor detail: `results/dense_w2_zskip_wire_audit.json`; test log
`/tmp/dwzbuild/full_test.log`.

## 4. Kernel: `kernels/gpu/nc16_dense_w2_zskip.loom`

Exports `nc16_dwz48_w2_zskip` (grid `(ceil(k_split/2),1,1)`, wg=128, two
logical 64-lane waves, 12 quad calls via the production `@k1_zskip_quad_fma96`
helper, 12 `vector<4xf32>` accumulators, partial view
`<[%k_split]x12x4x64xf32>` row-ascending) plus a copy of the production
`nc16_k1_ksplit_combine`. Generated by assembling production helpers from
`nc16_k1_dense.loom` (generator preserved in session scratchpad `gen_kernel.py`).

Offline compile (CPU only, `nice -n 10`, `ulimit -v 2097152`):
`loom-compile kernels/gpu/nc16_dense_w2_zskip.loom --target=amdgpu:gfx1151`
-> status OK for both entries. Evidence:
`results/dense_w2_zskip_compile_report.txt`,
`results/dense_w2_zskip_disassembly_dwz48.txt`.

`nc16_dwz48_w2_zskip` verified properties:
- subgroup_size = **32 (wave32)**, residency_launchable = true
- vector_final_registers = 120, scalar_final_registers = 68
- **spills = 0, hazard_gaps = 0**, local_bytes = 4096, private_bytes = 0
- instructions = 4973, occupancy 75% (vgpr-limited)
- objdump: **0 `scf.while`** (source and binary), **0 atomics**,
  2 `global_load_b128` (LUT staging), 93 `global_load_b32` (lane-consecutive
  stream loads = 128 B/warp coalesced, same pattern as production),
  1 `s_barrier`, 150 `s_waitcnt`, 50 `ds_*`
- combine kernel: 15 VGPR, 100% occupancy, 0 spills

## 5. Bit-exact verification (`tests/test_dense_w2_zskip.py`)

Ran to completion on all 32 real tensors from
`/home/q/Downloads/NemoChonk-Nano-95B-A7B-MXFP4` (exit 0, ALL CHECKS PASS):

- DWZ-48 encode -> decode roundtrip: **memcmp == 0 on 32/32 tensors**
  (exact BF16 weight recovery).
- Production live k1zskip-16 repacker roundtrip: memcmp == 0 on 32/32
  (cross-check that the test harness drives the real production encoder).
- GEMV parity: full ascending-fma sum over all K vs active-only ascending-fma
  sum over active columns, compared bitwise: identical on real activation
  masks (3 trials/tensor) and on edge cases (all-zero, all-active,
  single-active column). Skipping zero columns cannot change the FP32 result
  because 0*x contributes exactly +0.0 in ascending fma order.
- Directory overhead 0.152-0.154% (< 0.5% target).
- DRAM-byte reduction per token: 379.71 -> 320.05 MiB (-15.7%).

## 6. Floor math (honest accounting)

Doc floor composition (from `K1_ISA_DISASM.md`): 4.90 GB/tok total =
4.786 GB rest + 114 MB assumed w2 read (17% active assumption).

At REAL measured sparsity:
- live k1zskip-16: 5.184 GB/tok -> **22.57 ms** @ 229.7 GB/s (20.25 ms @ 256)
- NC16-DWZ-48: 5.122 GB/tok -> **22.30 ms** @ 229.7 GB/s (20.01 ms @ 256)
- doc floor as published: 21.34 ms @ 229.7 (19.15 ms @ 256)

Partial-traffic (write+read of [ks][3072] f32 partials): ks=128: 100.7 MB/tok
(0.438 ms); ks=32: 25.2 MB/tok (0.110 ms). DWZ-48 + ks=32 vs live + ks=128:
up to **0.60 ms** total saving.

Upper bound: eliminating ALL 32 w2 reads entirely saves 1.73 ms (live) /
1.46 ms (DWZ) @ 229.7 GB/s. The 17-18 ms target needs ~3.84 ms saved; w2
reads are only ~398 MB of ~4.90 GB/tok. Reaching 17-18 ms requires the other
items on the `K1_ISA_DISASM.md` kill list (host routing roundtrips -4..-7 ms,
SHK2 fleet-wide -2.0..-2.4 ms, etc.), not w2 zskip.

Also note: live e2e p50 is 34.881 ms, far above any wire floor; the gap is
latency/launch/host overhead, not DRAM bytes.

## 7. Future work (quantified, not implemented)

1. Row permutation in the encoder + kernel perm-preload for partial stores:
   recovers the measured 0.51 b/wt (8.6%) padding waste.
2. Runtime integration: wire DWZ-48 into `DispatchK1W2ZskipAndCombine`
   (`runtime/nc16_decode_step.cc:1211-1236`, dense call :3073-3078, shared
   :3348-3353) and the CPU repacker (`runtime/k1_repack.cc`).
3. Live GPU benchmark of `nc16_dwz48_w2_zskip` (forbidden in this task;
   #949 owns the GPU).
4. Resolve SHK2_4W col-mode (12.0 b/wt measured) vs shootout row-mode
   (10.55 b/wt) discrepancy.

## Not exercised

- No live GPU/NPU run of the kernel or codec (hard constraint: 0% GPU/NPU).
- Kernel not wired into runtime dispatch; no end-to-end ms measurement.
- CPU-side decode throughput of DWZ-48 not benchmarked against the live
  repacker (correctness only).
- Row-permutation padding fix not implemented.
- SHK2 col/row-mode discrepancy unresolved.
- Microbench ms marks vs real-sparsity wire math discrepancy (possible
  MALL/L2 effects) unverified.
