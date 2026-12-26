# GPU kernel crush: Verify-K K=16 x-reuse kernel (gfx1151)

Worker: `nemochonk-gpu-kernel-crush`, branch `perf/gpu-kernel-crush`, based on `0a529d7`.

## headline

| item | result |
| --- | --- |
| new kernel `nc16_tans_bf16_verify_k16w` (K=16 dense/MoE verify GEMV) | **bit-exact vs the shipped kernel** (max abs diff `0.0` on the fixture) and `6.556e-07` max abs err vs an f64 numpy oracle |
| `gdp_in` K=16 (18528x3072, 227 MB) | `964.9 -> 744.6 us/layer` = **1.30x**, `235 -> 305 GB/s` |
| `dense_w1` K=16 (200 MB) | `1037.8 -> 817.4 us/layer` = **1.27x**, `193 -> 245 GB/s` (second A/B pair `1161.7 -> 1050.4` = 1.11x) |
| `shared_w1` (ksplit ks=4, untouched kernel) | unchanged, `282 -> 287 us/layer` (sanity: the suffix flag does nothing on the ksplit path) |
| engine integration | **not switched on**. The kernel is an extra export in `nc16_verify_k.hsaco`; `engine/model_engine.py` still dispatches `nc16_tans_bf16_verify_k16`. No end-to-end `ms/tok` was measured for it. |

Run-to-run variance on this box is large (the same binary measured `744.6 / 851.3 / 1426.1 us/layer` on three runs, and the shipped kernel `964.9 / 1305 / 2048`). Every number above is the **minimum of alternating A/B pairs** so noise only adds time; single runs are not trustworthy.

## what changed

`kernels/gpu/nc16_verify_k.loom` (+608 lines, additive):

1. `@vk_bf16_proc_k16_k16_w`: same tANS-quad decode discipline as `@vk_bf16_proc_k16_k16`
   (`adv_q96` -> LDS LUT -> `bf16_reconstruct4` -> `refill96_dual1` after quad 1 ->
   `refill96_dual2` after quad 3), but the 4 quads' 16 weights are concatenated into one
   `vector<16xf32>` and each of the 16 token accumulators does **one** `vector<16xf32>`
   load plus one `vector.dotf<reassoc|contract>` per k16 chunk, instead of four 16 B loads
   plus four `vector.dotf<4xf32>` per quad (64 x-loads and 64 dotf per chunk -> 16 and 16).
   A k16 chunk's x tile is therefore fetched as one 64 B `vector.load` per token instead of
   four 16 B loads interleaved with dependent FMAs.
2. `nc16_tans_bf16_verify_k16w`: byte-identical copy of the shipped
   `nc16_tans_bf16_verify_k16` (same launch config `ceil(n/128) x ceil(tokens/16)`, 128
   threads, same ABI/argument order, same act_mode 0/1/2 epilogue, LUT staged in LDS)
   that only renames the kernel symbol and calls the `_w` proc. Drop-in replacement.

Compile: `hazard_gaps=0 spills=0`, `vgpr=120 sgpr=69`, 6 resident subgroups/SIMD (37%,
vgpr-limited), 5186 instructions.

`tests/`:
* `tests/wmma_verify_parity.py` (new): launches the shipped kernel and the candidate on
  identical fixtures inside one `loom-test` check case and compares both against a numpy
  oracle (`x @ W.T` in f64), plus candidate-vs-shipped. Fixtures (tANS stream, `sm`, LUT,
  meta, x) come from `kernels/gpu/tans_ref.pack_tans_bf16_matrix` on a seeded random BF16
  matrix, so this is real ground truth, not self-consistency. `--only new|ref|none` are
  negative controls, `--dump` writes y/ye npy, `--sanitizer all` runs the 1-workgroup gate.
* `tests/vk_probe.py`: `--suffix`, `--act`. `tests/bench_verify_k_72l.py`: `kern_suffix`
  on `bench_bf16_direct`.

## verification actually run

| check | command | result |
| --- | --- | --- |
| loom compile gate | `loom-compile ... --target=amdgpu:gfx1151` | ok, `hazard_gaps=0 spills=0`, no `scf.while` |
| 1-workgroup sanitizer | `tests/wmma_verify_parity.py --n 64 --k 512 --tokens 16 --sanitizer all` | PASS, 0 sanitizer errors (grid is exactly 1 workgroup at n=64) |
| live parity vs oracle + vs shipped | `tests/wmma_verify_parity.py --n 64 --k 512 --tokens 16 --dump` | PASS: yref `6.556e-07`, ynew `6.556e-07`, ynew-yref `0.0` (bitwise), 0/1024 elements outside `atol 2e-4` |
| live parity, multi-workgroup + partial tile | `tests/wmma_verify_parity.py --n 300 --k 3072 --tokens 16 --dump` | PASS: yref and ynew both `3.457e-06` max abs err vs the f64 oracle, 0/4800 elements outside tolerance, ynew-yref `0.0` (bitwise) |
| negative control | `--only new` / `--only ref` / `--only none` | all FAIL as required (the harness can fail) |
| probe A/B | `tests/vk_probe.py --shape gdp_in|dense_w1 --k 16 --suffix ""|w` | see headline |

## dead ends (kept out of the tree)

* **wave32 WMMA (`v_wmma_f32_16x16x16_bf16`) fused with the tANS decode**: measured
  `995 us/layer` on `gdp_in` K=16 vs 1050 baseline (1.05x) and it was numerically wrong.
  Two root causes found: (a) the fragment path was assembled with the wrong basin
  (`adv_q96` quad 2 must consume the `refill96_dual1` output, not the pre-refill pair);
  (b) even when correct, x loads are only 1 KB per wave per chunk while the serial decode
  chain (~1 quad per ~20 dependent ALU ops) dominates, so WMMA cannot pay off here.
  Abandoned in favour of the scalar x-reuse kernel that keeps the verified decode.
* **Precision premise re-check**: weights are **exact BF16** (`sm` = 1 sign + 7 mantissa
  bits, tANS carries the 8 exponent bits; `tans_ref.pack_tans_bf16_matrix`,
  `vk_bf16_reconstruct4`), total `10.64 bits/weight` = 1.33 B/weight, i.e. 1.5x smaller
  than raw BF16. `#990`'s "23 f32 mantissa bits" was wrong; single-pass BF16 math has
  zero precision loss, which is why the parity above is bit-exact.
* **Where the time actually goes**: aliasing the 16 token pointers down to 4 (illegal, only
  a probe) moved `gdp_in` K=16 from `1050 -> 465.7 us/layer` (2.26x) with all 256 MACs and
  the full decode intact, i.e. the shipped kernel is bound by x re-fetching from L1
  (64 `global_load_b128` per thread per k16 chunk, 4 MAC per load), not by DRAM or decode.
  The x-reuse kernel above only merges those loads into wider `vector.load`s (same number
  of `b128` transactions, better scheduling / MLP), which is why it lands at ~1.2-1.3x and
  not at 2.26x. **Real row blocking (2-4 output rows per thread) is the remaining 2x** and
  was not attempted: it needs 32-64 f32 accumulators per thread plus a 4-row decode chain.

## not exercised

* engine dispatch of `nc16_tans_bf16_verify_k16w` (no `engine/model_engine.py` change, so no
  end-to-end `ms/tok`, no 12/12 golden-token run, no taps on/off run for it)
* `_k8`, `_ksplit` variants (untouched, still the old code)
* `k` other than 3072/1536 and token counts other than 16 in the parity fixtures
* multi-workgroup sanitizer run for the new kernel (the parity case is 1 workgroup by
  construction; the full-grid run is covered only by the parity/probe runs themselves)
