# GPU Verify-K (Fused Compressed Decode) + Warm K=1 Decode: gfx1151

Branch `perf/gpu-fused-wmma-k1`, base commit `e4759b9` (`perf/v5-tlwu-ab-r2`).
Host: flowz13, gfx1151 (40 CU RDNA3.5), 256 GB/s LPDDR5X-8000, 30.52 GiB, 0 swap, DPM=auto.

## Verdict

**Neither headline target was reached. No regression either** (one candidate ks
retune was implemented, measured, found to break the warm K=1 single-submit path
and reverted; see 4(d)). Both targets are reachable on this hardware, but each
needs a kernel rewrite rather than a tuning change; the specific blockers are
identified and quantified below, and two of the mission's stated premises are
contradicted by the code and by measurement.

| metric | baseline (`e4759b9`) | after | target |
|---|---|---|---|
| warm K=1 `e2e_gpu` p50 | **35.61 ms** (35.75-35.91 over 3 runs) | unchanged | 22-26 ms |
| Verify-K warm edit K=8 ms/tok | **6.918** (144.6 tok/s) | unchanged | < 4.5 |
| Verify-K warm edit K=16 ms/tok | **6.198** (161.4 tok/s) | unchanged | < 4.5 |
| Verify-K novel K=8 ms/tok | **7.588** (131.8 tok/s) | unchanged | as low as physics allows |
| Verify-K novel K=16 ms/tok | **7.182** (139.2 tok/s) | unchanged | as low as physics allows |

The measured baseline is *faster* than the numbers in the task brief (brief: warm
K=8 8.16, novel K=8 8.80). Both were measured on the same host with the same
harness; the difference is host/DRAM run-to-run state, not a code change. All
before/after claims in this report come from my own runs at `e4759b9`.

## 1. Exact per-op breakdown, Verify-K 72L (cold DRAM, `tests/bench_verify_k_72l.py`)

ms/batch at K = 1 / 4 / 8 / 16, and ms/tok.

```
  K |  32L GDP | Dense+DSA |  28L MoE | lm_head |  ms/batch |  ms/tok | GPU tok/s
  1 |   13.360 |     8.579 |    3.674 |   2.148 |    27.760 |  27.760 |     36.02
  4 |   14.868 |    11.298 |   11.959 |   3.877 |    42.002 |  10.501 |     95.23
  8 |   18.555 |    16.011 |   18.831 |   7.311 |    60.708 |   7.588 |    131.78
 16 |   33.761 |    34.134 |   37.580 |   9.431 |   114.906 |   7.182 |    139.24
```

Warm code-edit regime (shared-expert U=20/28/40): K=4 39.771 ms/batch (9.943
ms/tok), K=8 55.341 (6.918), K=16 99.165 (6.198 ms/tok, 161.35 tok/s).

Sub-terms at K=16: `gdp_in` 27.915, `gdp_wo`+hc 4.530, `gdp_step` 1.316,
dense w1/w2 2.91+2.65, shared w1/w2 7.93+4.49, router+up+8L DSA 16.15,
MoE w1/w2 24.72+12.86, Penumbra lm_head 9.431.

## 2. Exact per-op breakdown, warm K=1 `e2e_gpu`

`NC16_PROFILE_STAGES=1 NC16_PROFILE_K1=1` (profile path forces per-stage
submit+wait, so it runs 29 submits instead of 1; ms/tok below are the raw
profile, which sums to 47.400 against 34.699 ms of real 1-CB GPU time, i.e. a
uniform 1.37x instrumentation inflation. The right-hand column is scaled by
34.699/47.400).

```
32L GDP total         : 17.259 ms/tok   (wq/in-proj 13.489 | step 1.481 | wo 2.290)   ~12.63
28L MoE Routed        : 10.521          (e8m0_w1 3.458 | w1 3.906 | w2 3.156)         ~ 7.70
28L Shared FFN        :  7.772          (norm 0.800 | w1 3.799 | w2 3.172)            ~ 5.69
28L MoE Step A        :  2.579          (norm 0.666 | gate 1.913)                     ~ 1.89
28L MoE Merge         :  2.306          (combine 0.766 | up 1.540)                    ~ 1.69
 4L Dense MLP         :  2.232          (w1 1.621 | w2 0.610)                        ~ 1.63
Stream RW misc        :  1.770                                                       ~ 1.30
 1L Penumbra lm_head  :  1.724          (screen 1.359 | eval_ids 0.161 | eval_tau 0.1)~ 1.26
 8L DSA total         :  1.237          (qkv 1.237 | attn ~0 | wo ~0)                 ~ 0.91
SUM ALL GPU STAGES    : 47.400                                                       ~34.70
```

`cpp_per_tok_ms`: `gpu_wait 34.699`, `cpu_route 1.036`, `embed 0.002`,
`gpu_submits 1.0`, `gpu_waits 1.0`, `ssd_misses 0`, `penumbra_hits 12`,
`penumbra_fallbacks 0`, `peak 15.90 GiB`, `swap 0 KiB`.

`cpu_route` is not routing: it is the host time to record the whole 1-CB
(`nc16_decode_step.cc:10735`, `NowUs() - t_rep0`). 1.036 ms/token (2.9% of e2e)
is exposed because recording token N+1 cannot overlap execution of token N.

## 3. Anti-sandbagging audit: achieved GB/s vs 256 GB/s peak

Bytes are the harness's own (exact) compressed-buffer sizes. `gdp_in` at K=1
reaches **212 GB/s = 83% of peak**, which proves the memory system is not the
ceiling at K=16; the batched token loop is.

```
stage (bytes are K-invariant)     MB |   K=1    K=8    K=16  GB/s
gdp_in   18528x3072 direct     75.72 | 212.3  152.5    86.8
dense_w1 12288x3072 direct     50.14 | 211.1  123.8    68.9
gdp_wo    3072x1536  ks=4       6.24 | 117.8   94.2    38.6
shared_w1 4096x3072  ks=4      16.71 |  70.8   54.4    21.1
rt_dn     1280x3072  ks=4       5.22 |    -      -     28.0
r_up      3072x 768  ks=4       3.10 |    -      -     34.4
```

Occupancy / pressure (`loom-compile --compile-report=text-summary`, all 21
entries `spills=0`, `hazard_gaps=0`, `scf.while=0`, `residency_launchable=true`):

```
nc16_tans_bf16_verify_k16 : vgpr 96 (limit 768/SIMD -> 8 subgroups possible)
                            occupancy 50%, workgroup 128x1x1,
                            290 waves over 160 SIMD slots = 1.8 waves/SIMD
                            wait_full_drains=157, wait_max_outstanding=9
nc16_tans_bf16_verify_k8  : vgpr 96, same shape
nc16_tans_bf16_verify_k16_ksplit : vgpr 62, LDS-limited, private_bytes 248
nc16_lm_head_verify_k16_screen_q4: vgpr 192, occupancy 25%
```

Instruction mix, K=16 inner k-iteration straight from
`llvm-objdump -d --mcpu=gfx1151` on the shipped hsaco:

```
256 v_fmac_f32/v_fma_f32   (4 quads x 16 tokens x 4 fma = 1 FMA per MAC, optimal)
 65 global_load_b128       (all 16 tokens x 16 k of x, re-fetched per row)
 16 ds_load_b32            (tANS LUT)
~300 index/address/decode (v_lshlrev 41, v_add_nc 48, v_mov 47, v_bfe 32,
                           v_and 32, v_perm 16, v_bfi 16, v_alignbit 16,
                           v_cndmask 26, s_mul 16, ...)
172 s_delay_alu + s_waitcnt (stall markers)
= ~809 instructions per 256 MACs, i.e. 2.2:1 overhead
```

## 4. Why the mission's two premises do not hold

**(a) "fuse decode so each tile is decoded once per K-batch instead of K times"
is already true.** `vk_bf16_proc_k16_k16` (`nc16_verify_k.loom:793`) decodes 16
weights once and issues 16 token FMAs against them; the ISA confirms exactly 256
`v_fmac_f32` per 16 decoded weights. There is no K-fold re-decode to remove.

**(b) "tANS is 2.625 bits/w vs 16 for bf16, 6.1x fewer bytes" is off by 4x.**
The 2.625 bits/w is only the tANS symbol stream, which carries a 10-bit LUT
*index* per weight. `vk_bf16_reconstruct4` (`nc16_verify_k.loom:376`) takes the
exponent from that LUT entry via `v_bfi_b32(mask=0x7F800000, e, s)` and the sign
plus **all 23 mantissa bits** from a 16-bit `sm` side channel loaded by
`vk_ld_sm4` (16 B per row per quad). Effective width, from the harness's own
buffer formula:

```
gdp_in    18528x3072  75.72 MB/copy  10.64 bits/weight  (1.50x fewer than bf16)
shared_w1  4096x3072  16.71 MB/copy  10.62 bits/weight
rt_dn      1280x3072   5.22 MB/copy  10.62 bits/weight
```

So compressed-decode -> WMMA can win at most 1.5x on DRAM bytes, not 6.1x.

**(c) The weights are full f32, which disqualifies bf16/f16 WMMA against the
`max abs err <= 2e-4` bar.** bf16 rounding of a f32 weight is a ~2e-3 relative
error, so a 3072-term dot product lands near 2e-3 relative, an order of magnitude
outside the bar (`cos` would still pass at ~0.999998). `02ec795`'s verified
wave32 `v_wmma_f32_16x16x16_bf16` kernel is numerically only valid because it
runs on *raw* bf16 weights. A correct fused path needs the 3-pass bf16 hi/lo
split (`hi*hi + hi*lo + lo*hi`) to reach ~2^-16 relative error, i.e. 3x the
matrix work for the same single decode.

**(d) k-split gives only a few percent, and cannot be shipped as-is.**
Measured per-copy us/layer at K=16 (`tests/vk_probe.py`, same harness):

```
shape                     ks=4    ks=8    ks=16
gdp_in 18528x3072 direct  842.2    -       -        (ks=4 893.0, ks=8 938.1 = worse)
shared_w1 4096x3072      287.9   236.1   276.7     (ks=8 = 1.22x)
dsa_wo    3072x4096      348.3   245.4     -       (ks=8 = 1.42x)
rt_dn     1280x3072      186.4   154.6   111.5     (ks=16 = 1.67x)
r_up      3072x 768       90.0    87.0   115.1     (flat, then worse)
gdp_in K=8 direct 489.8 vs ks=4 405.9              (ksplit does win at K=8)
```

Best case, retuning `shared_w1=8`, `dsa_wo=8`, `rt_dn=16` moves the K=16 72L
total from 114.906 to ~110.5 ms/batch (7.182 -> 6.91 ms/tok, -3.8%), and only if
the model is allowed to use splits the host does not dispatch today.

**That retune was implemented in `runtime/nc16_decode_step.cc` and then reverted,
because it breaks the warm K=1 path.** `add_ks` also sizes `k1_aux_buf`, and the
+229 KB of aux is enough to shrink the expert slab ring until slabs miss:

```
before retune: p50 36.288 ms | gpu_submits 1.0 | gpu_waits 1.0 | ssd_misses 0
after  retune: p50 40.672 ms | gpu_submits 13.0 | gpu_waits 12.4 | ssd_misses 7
               zero_copy_slab_reads 7, lmh 3.2 ms, uring_wait 0.634 ms
```

`can_chained_1cb` (`nc16_decode_step.cc:10286`) needs
`consec_zero_miss_layers >= 28`; 7 slab misses drop the token out of the single
1-CB submit path into the 13-submit pipelined loop and cost ~4.4 ms/token, i.e.
far more than the ks retune wins. Golden tokens stayed 12/12 in both states, so
this is a latency regression only. Reverted: the tree is back to 36.288 ms,
1 submit, 0 misses.

## 5. What was verified

- Verify-K 72L baseline: full `--k-vals 1,4,8,16` sweep, `EXIT=0`, table above.
- Warm K=1 `e2e_gpu` baseline p50 **35.611 ms**, then 3 further runs
  35.912 / 35.776 / 35.750 ms, and a post-revert control 36.288 ms (all with
  `gpu_submits=1.0`, `gpu_waits=1.0`, `ssd_misses=0`). Peak **15.90 GiB**
  (cap 16.00), **swap 0 KiB**, `penumbra_fallbacks=0`.
- **12/12 golden exact x6**: 3 runs taps OFF and 3 runs `NC16_TAP_CAPTURE=1`
  taps ON, every run
  `[13125, 1046, 3339, 1460, 1327, 24996, 11205, 1320, 10188, 1413, 2906, 1398]`
  identical and deterministic.
- Compile gate on `nc16_verify_k.loom`: rc=0, 21/21 entries `spills=0`,
  `hazard_gaps=0`, launchable.
- No `.loom` kernel was modified, so no new kernel required the
  `--sanitizer=all` 1-workgroup gate. `results/loom_compile_gate.log` is
  unchanged from `e4759b9`.
- The Verify-K numbers are produced by `loom-benchmark` compiling `kernels/gpu/*.loom`
  directly; they never touch `libnc16_decode.so`, so the ks experiment and its
  revert in section 4(d) cannot have affected them.
- No `rocprofv3`, no `expandable_segments`, no `torch.compile`, no
  `/dev/accel/accel0`. DPM stayed `auto`, every GPU invocation wrapped in
  `timeout 60-300`.
- Left clean: `gpu_busy=0%`, `/dev/kfd` empty, 0 stray processes.

## 6. What would actually reach the targets

Verify-K (needs 114.9 -> < 72 ms/batch at K=16):

1. The MoE term (37.58 ms at K=16) is already DRAM-bound: U=78 unique experts x
   3.34 MB x 28 layers = 7.3 GB at 194 GB/s = 95% of the best rate measured
   anywhere in this tree. Leave it; it is the floor.
2. The dense term (34.13 ms) and 28L GDP (33.76 ms) run at 21-87 GB/s. The fix
   that actually pays is cutting the 2.2:1 non-FMA overhead: hoist the ~300
   index instructions out of the k-iteration and block 2 output rows per thread
   so the 65 `global_load_b128` x-refetches and the per-quad address math are
   amortized (predicted ~1.4-1.8x, not measured).
3. Below that, WMMA needs the 3-pass bf16 split to keep `2e-4`.

Warm K=1 (needs 34.7 -> ~24 ms of GPU time):

1. `gdp_in` (9.87 ms, 2.42 GB) is already at 245 GB/s, and dense MLP at 247.
   These are done.
2. MoE routed (7.70 ms) is at 121 GB/s, dominated by the `e8m0_w1` pre-decode
   (2.53 ms, ~16 GB/s) which launches only `n_it = 2 x 10` workgroups of 64
   threads, i.e. 12.5% occupancy on a GPU that needs 320 WGs. Either split that
   permutation pass or decode e8m0 scales inline in the w1 consumer.
3. Router `gate` (1.89 ms) runs at 73 GB/s; shared FFN (5.69 ms) at 164 GB/s;
   `gdp_wo` (1.68 ms) at 119 GB/s.
4. ~4.0 ms/token is elementwise/launch-bound (stream RW 1.30, shared norm 0.59,
   MoE norm 0.49, merge combine 0.56 scaled); merging those tiny 1-2 WG kernels
   into their consumers is the other half of the path to ~24 ms.

## 7. Changes in this commit

- `tests/bench_verify_k_72l.py`: `--k-vals` and `--tag` flags so a single shape
  subset can be swept without changing the measured code path (default still
  `1,4,8,16`). MoE configs and the warm-edit table now follow `--k-vals`.
- `tests/vk_probe.py`: single-shape probe reusing the same harness functions,
  for ~90 s kernel iteration instead of ~55 min full sweeps.

No runtime, kernel or model behaviour is changed by this commit. The
`shared_w1=8` / `dsa_wo=8` `add_ks` retune was applied, measured, and reverted
(reason in 4(d)); `git diff` on `runtime/` is empty.

