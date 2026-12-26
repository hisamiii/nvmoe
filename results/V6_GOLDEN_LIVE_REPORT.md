# v6 golden target: live status

branch `feat/v6-golden` (base `aa8f63d`). gfx1151, 40 CU, `/dev/kfd` exclusive,
`DPM=auto`, `NC16_HAL_SPIN_US=0`, python `/home/q/Downloads/bin/python3`.

**headline: bug 1 (`nc16_dwz48_w2_zskip` cross-tile desync) is fixed and proven.
bug 2 (`sfc_mx4_huf_pair_w1` in the `v6` MoE path) is NOT fixed. therefore the
live 72L `v6.nc16` golden target is NOT met: v6 still emits `[1032] x12`.**

## 1. bug 1 - `nc16_dwz48_w2_zskip`, fixed

root cause (`kernels/gpu/nc16_dense_w2_zskip.loom`): `k1_refill96_dir` guaranteed
only 32 bits of headroom per lift, but one `top96` *pair* can consume 38 bits.
a pair straddling the lift point underflowed the window (`min_ba=-7`), so one lane
(`idx % 64 == 15`) lost bit alignment for the rest of that k-split (`77/128`) and
every quad `5..11` after it desynced. quads `0..4` were exact because they never
straddled a lift.

fix: new `@k1_top96_pair` (two chained `refill96(44)` calls) plus a refill-free
`@k1_esc_lane96_pres`, quad-level top-up, and 12 external quad refills deleted
with the refill state threaded through the loop. instruction count 4973 -> 3951.

proof, in order:

| check | command | result |
| --- | --- | --- |
| compile | `scripts/compile_gate_v6_static.sh nc16_dense_w2_zskip` | `status=OK hazards=0 spills=0 scf.while=0` PASS |
| 1-WG sanitizer | `NC16_HAL_ASAN=1 tests/run_v6_sanitizer_1wg.py --all` | 2/2 clean, 0 asan / 0 tsan |
| dense parity | `tests/test_v6_gpu_dense.py --n-dwz 32` | **76 passed, 0 failed, ALL CHECKS PASS (`<= 2e-4`)** |

the last row was re-run against the freshly re-deployed production hsaco
(`runtime/build/kernels/nc16_dense_w2_zskip.hsaco`, md5 `f371ed0ac77a972ddd31676a4ebf36f5`,
compiled without sanitizer, `hazards=0 spills=0 instructions=3951`) so the claim
matches what is actually deployed.
the filtered gate transcript is committed as
`results/loom_compile_gate_v6_dwz48_fix.log`.

before the fix the same probe (`tests/probe_v6_dwz48_gpu_error_map.py`) failed 10 of
32 tensors, error up to `2.978e+18`. after the fix, 32/32 at `<= 2e-4`.

## 2. bug 2 - `sfc_mx4_huf_pair_w1`, not fixed

reproducer (in tree): `tests/test_v6_gpu_moe.py --n-experts 3` ->
23 passed, 4 failed:
`L0E0 w1 err=5.532e+00 rel=9.886e-01`, `L0E1 rel=9.574e-01`, `L0E2 rel=9.353e-01`,
combined w2 out `err=3.937e-01 rel=1.308e+00`.

the test now selects experts from one MoE layer (`pick_experts(..., layer=0)`, new
`--moe-layer`) because `DispatchMoeV6HufPairW1` rejects a mixed huf-table subset.
that is a test-harness fix, not a kernel fix.

established (cpu side, primary source):

- `tests/test_v6_file_parity.py` 225/225: the slab bytes and the cpu
  `sfc_mx4_huf_pair_decode_w1` are bit-exact against safetensors.
- the moe probe's cpu-stream decode vs file-canonical decode gives
  `max|h_orig-h_full| = 0.000e+00`, so the staged slab stream, tables, scales,
  `orig_col` and group bases are all self-consistent. the defect is gpu-side.
- freshly measured cpu truth for patched streams, expert 0 (`na=3518`,
  `stream_len=1281792`, `lut len[0]=6 len[1]=6`):

  | stream | cpu nibbles | cpu `max|w|` |
  | --- | --- | --- |
  | real | 15 distinct, nib0 6.6% | `1.464e+03` |
  | all zero | uniform nibble 1 | `1.220e+02` |
  | all ff | nibble 15 (dominant) | `1.464e+03` |
  | ramp `(i*37+11)` | 15 distinct | `1.464e+03` |

gpu side, same probe, same build (`runtime/build/kernels/nc16_sfc_mxfp4.hsaco`
md5 `a54e43770df6efc0f2693184fd27325e`, the HEAD build):

| patch | gpu nonzero rows | gpu `max` | cpu `max` |
| --- | --- | --- | --- |
| none (real) | 1720 / 3518 | `5.452e+00` | `5.595e+00` |
| all zero | 3518 / 3518 | `5.897e-01` | - |
| all ff | 0 / 3518 | `0.000e+00` | - |

so the gpu does read the patched region (output changes with the patch) but the
result is uncorrelated with the cpu decode on real data, and an all-`ff` stream,
which must decode to nibble 15 with `max|w| = 1464`, comes back as all zeros.

**retraction:** an earlier session noted "all-ff matches the cpu exactly (3518/3518)".
that does not reproduce under the current hsaco and the cpu nibble-level truth above
(`ff -> nibble 15`, not zero), so it was not evidence that "plumbing is correct".
the same session's "data-dependent desync" conclusion (ff/zero/ramp match counts
1392/1421/1200 out of 3518) is also weakened: those counts move only with the
reference, not with the gpu decode.

ruled out: rewriting the three `m32_refill96_*` helpers as straight-line per-lane
selects (removing the wave-uniform `scf.if` + `kernel.subgroup.vote.any`) changed the
hsaco md5 but produced bit-identical wrong output. that change is reverted
(`git checkout kernels/gpu/nc16_sfc_mxfp4.loom`) and the deployed hsaco restored.

next steps for whoever picks this up: dump per-element gpu nibbles for one expert
(one-hot `lat` column, invert `clamped_relu2`, divide out the e8m0 scale) and compare
against the cpu nibble matrix; the all-`ff` case (cpu nibble 15, gpu zeros) is the
smallest hard reproducer in hand.

## 3. live 72L `v6.nc16` - honest failure

`tests/bench_k1_v5_72l.py --mode e2e_gpu --nc16 ...-mxfp4-v6.nc16`:

- tokens `[1032] x12` - **not golden**. golden is
  `[13125, 1046, 3339, 1460, 1327, 24996, 11205, 1320, 10188, 1413, 2906, 1398]`.
- p50 **63.793 ms** (15.68 tok/s), mean 69.488 ms, min 60.565 ms.
- `gpu_submits=57.8`, `gpu_waits=29.0`, `ssd_misses=10`, `penumbra_hits=9`,
  `penumbra_fallbacks=3`, `zero_copy_slab_reads=10`, `slots=3587`.
- `cpu_route=2.207 ms`, `uring_wait=1.116 ms`, `lmh=12.247 ms`, `gpu_wait=62.395 ms`.
- peak RSS **15.852 GiB** (`<= 16.00`), `vm_swap_kb=0`, `DPM=auto`, load 3.21 s.

the 1-CB/submit question from the handoff is not answered: `gpu_submits=57.8` and
`penumbra_fallbacks=3` are still real. not touched this session (bug 2 blocks the
golden proof anyway, and no v6 kernel change was made that could affect submit
chaining).

## 4. live 72L `v5.nc16` - regression clean, x2

| run | golden tokens | p50 ms | mean ms | submits/waits | ssd misses | hits/fallbacks | slots | peak GiB | swap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 12/12 exact | 36.034 | 36.197 | 1.0 / 1.0 | 0 | 12 / 0 | 3590 | 15.905 | 0 |
| 2 | 12/12 exact | 36.238 | 36.337 | 1.0 / 1.0 | 0 | 12 / 0 | 3590 | 15.906 | 0 |

v5 is untouched by the bug-1 fix (different kernel, `nc16_k1_bf16_v5_w2_zskip`).

## 5. safety

- no full-grid launch of a modified kernel before a 1-WG `--sanitizer=all` pass.
- every gpu run wrapped in `timeout 60..280`.
- `DPM=auto`, `NC16_HAL_SPIN_US=0` default, `/dev/accel/accel0` never opened,
  no `#962` salvage, no `rocprofv3`, no `expandable_segments`, no `torch.compile`.

## 6. skipped or lossy

- bug 2 unfixed, so no v6 golden, no v6 p50-vs-v5 comparison, no `NC16_HAL_PROFILE=1`
  breakdown of the v6 path.
- `tests/test_shannon_fast_gpu.py --mode parity` bf16 parity passes, but
  `test_gpu_mxfp4_parity()` segfaults in this env before its first `_run_loom`
  (rc=139, empty log), so it could not be used as an independent huf_pair oracle.
