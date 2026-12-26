# flight unified LIVE report — feat/flight-unified

headline: **v5 72L K=1 is clean and unchanged (12/12 golden tokens exact, 4/4 runs,
`gpu_submits=1.0`, `ssd_misses=0`, peak 15.91 GiB, 0 swap). the v6 GPU runtime is
BROKEN: the in-file DWZ-48 dense codec decodes wrong weights on 10 of 32 tensors and
the HUF_PAIR MoE path fails compute parity, so the live 72L `v6.nc16` golden is
degenerate (`[1032] x 12`). the 51-kernel 1-WG `--sanitizer=all` gate is green, but it
had never actually been able to run before this session (two real bugs blocked it).**

worktree `380058f7-nemochonk-flight-live-soak`, branch `feat/flight-unified`,
base `2a79977` (`feat/flight-unified-pre`) + merge of `6510c26` (`#996`,
`perf/kill-build-ksplit`) at `3207494`. `gfx1151` 40 CU, `XDNA2` 8-col,
30.52 GiB RAM, `0` swap, `DPM=auto`, no `rocprofv3`, no `expandable_segments`,
no `torch.compile`, `/dev/accel/accel0` never opened from a GPU process,
`/dev/kfd` never opened from an NPU process.

## 1. metric table

| what | result | verdict |
|---|---|---|
| merge `#996` (`6510c26`) | clean auto-merge, 30 files, no conflicts | pass |
| `NC16_HAL_SPIN_US` default | `2000` → **`0`** (pure blocking wait) | enforced |
| `ninja -C runtime/build -j4` | 103/103 targets, rc=0 | pass |
| `scripts/compile_gate_v6_static.sh` | **18/18 PASS**, `hazards=0 spills=0 scf_while_ir=0` | pass |
| `tests/test_v6_file_parity.py` | **225 passed, 0 failed** | pass |
| 51-kernel 1-WG `--sanitizer=all` gate | **51/51 clean**, 0 asan, 0 tsan | pass (see §3) |
| v6 dense `SHK2_4W` GEMV | max\|err\| 3.0e-07 … 1.0e-05 (`<= 2e-4`) | pass |
| v6 dense `DWZ-48` GEMV | **10 of 32 tensors wrong**, max\|err\| 2.3e-03 … 2.978e+18 | **FAIL** |
| v6 MoE `HUF_PAIR` + `E8M0_SC8` + `W2V6` | w1 `rel=0.99`, w2 `rel=1.20` | **FAIL** |
| v6 72L `e2e_gpu` golden | **`[1032] x12`**, 0/12 | **FAIL** |
| v5 72L `e2e_gpu` golden | **12/12 exact, 4/4 runs** | pass |
| v5 p50 vs `6510c26` reference | 36.300 ms vs 35.972 ms mean | `+0.91%` (see §5) |
| NPU 4K-fuse suite | blocked: 3 of 7 `.xdna` stems have no generator in tree | blocked |
| NPU 72L `B=32768` bench | started, needs the `.xdna` cache; see §7 | partial |

## 2. baseline delta, the one number that matters

`tests/bench_k1_v5_72l.py --mode e2e_gpu`, warm K=1, 12 tokens, greedy.

| | `6510c26` reference log | this tree, 4 runs | delta |
|---|---|---|---|
| p50 ms mean | 35.972 (35.992/36.222/36.179/34.795/36.673) | 36.300 (36.330/35.843/36.558/36.467) | **+0.91%** |
| tok/s | 27.8 | 27.5 | −0.3 |
| peak RSS | 15.90 GiB | 15.91 GiB | flat |
| swap | 0 | 0 | flat |
| slab slots | 3590 | 3590 | flat |

the `+0.91%` is exactly the price of the mission's zero-spin invariant: `#996` measured
its own 2 ms poll budget at `-0.76%` on warm K=1 p50 (3/3 interleaved pairs,
`results/KILL_BUILD_KSPLIT_REPORT.md` §1). turning the budget off by default gives that
0.76% back to the GPU. if the 0-spin invariant is ever relaxed, upstream that number.

## 3. the 1-WG sanitizer gate could not run before this session

`bash tests/run_v6_sanitizer_gate.sh --exec --i-own-the-gpu` failed on the first kernel
with a real, two-part blocker. both fixes are in this commit.

1. **`--sanitizer=all` images cannot load at all on the native device.**
   every instrumented `.hsaco` declares the runtime service globals `iree_asan_config`
   and `iree_tsan_config`; the amd driver provisions them only when the device is created
   with `IREE_HAL_DEVICE_RUNTIME_FEATURE_FLAG_ASAN|TSAN`
   (`hrx-system/runtime/src/iree/hal/driver/amd/gpu/executable.c:272-305`,
   `.../device.c:1064`). without it: `UNIMPLEMENTED; GPU image requires runtime service
   global iree_asan_config, which the native device has not provisioned`.
   fix: opt-in `NC16_HAL_ASAN=1` in `nc16_hal_open()` sets
   `opts.runtime_features |= ASAN|TSAN` (`loom_run_hal_runtime_options_t.runtime_features`
   → `iree_hal_device_create_params_t` at `loom/.../hal/runtime.c:199`). the gate script
   exports it; the production path is untouched (`0` shadow reservation).
2. **the gate driver misread success as failure.** `tests/run_v6_sanitizer_1wg.py` did
   `rc = hal.load_hsaco(...); if rc != 0: fail`, but `load_hsaco` returns the executable
   *handle* (non-zero on success) and raises on failure. every kernel reported "failed".
   fix: try/except on `RuntimeError`.

verdict at the real device, 51 exports across 6 hsacos, 17.5 s wall, per-kernel
`timeout 30`:

```
=== 1-wg sanitizer gate: ALL 51 KERNELS CLEAN ===
```

event census over the whole run: **0 ASAN (out-of-bounds), 0 TSAN (data race)**,
76 UBSAN `check=assertion`. all 76 are compiler-emitted `kernel.assert` guards from
`index.assume` range assumptions (`%slot_r < %n_slots`, `%tok_r < %n_tokens`,
`wg_x <= 31`) firing because the gate dispatches `grid=(1,1,1)` with **all-zero** scalar
params, so `n_tokens = n_slots = 0` and `0 < 0` is false. they are input-degeneracy
artifacts, not memory bugs; the 0 ASAN / 0 TSAN is the real verdict. worth knowing:
the gate proves address safety at 1 WG, not value correctness.

also fixed a false positive in the compile gate: `nc16_verify_k` reported
`scf_while_src=1` because a **comment** in the new kernel mentioned `scf.while`
(the pre-cfg IR dump was already `scf_while_ir=0`). comment reworded, PASS.

## 4. v6 DWZ-48 is broken, and it is the GPU kernel, not the file

`tests/test_v6_gpu_dense.py --n-dwz 32` on `models/nemochonk-nano-95b-mxfp4-v6.nc16`:

```
66 passed, 10 failed
  layers.1.ffn.ffn.w2.weight      [3072x12288] err=2.978e+18
  layers.69.ffn.ffn.w2.weight     [3072x12288] err=1.911e-02
  layers.71.ffn.ffn.w2.weight     [3072x12288] err=5.052e-01
  layers.5/14/27/34/39/41/59.shared_experts.w2.weight [3072x4096] err=2.257e-03..6.040e-02
```

`SHK2_4W` (codec 5, `sfc_bf16_shk2_gemv`) is clean everywhere (3.0e-07 … 1.0e-05).

**the container is not at fault.** `tests/audit_v6_dwz48_file_bit_exact.py` reads the
streams straight out of the `.nc16` (`col_off`/`col_ml`/`base_col`/`stream`/`sm6` at the
exact offsets the runtime uses), rebuilds each tensor's `BFK2_V5` table deterministically
from the source safetensors, and runs the CPU `dwz_decode` over the **file** payload:

```
layers.1.ffn.ffn.w2.weight      [3072x12288] base_col_rebuild_match=True BIT_EXACT=YES
layers.3.ffn.ffn.w2.weight      [3072x12288] base_col_rebuild_match=True BIT_EXACT=YES
layers.14.shared_experts.w2.weight [3072x4096] base_col_rebuild_match=True BIT_EXACT=YES
layers.12.shared_experts.w2.weight [3072x4096] base_col_rebuild_match=True BIT_EXACT=YES
```

so encoder, table selection and file layout are all correct. the GPU kernel
`nc16_dwz48_w2_zskip` (`kernels/gpu/nc16_dense_w2_zskip.loom:1288`) is wrong.

**localized.** `tests/probe_v6_dwz48_gpu_error_map.py layers.14.shared_experts.w2.weight`:

```
all-columns: max|err|=6.498e-02 bad_outputs=27/3072
  bad output quad histogram (idx//256): [0,0,0,0,0,3,4,4,4,4,4,4]
  first 12 bad idx: [1359,1423,1487,1551,1615,1679,1743,1807,1871,1935,1999,2063]
k-split scan: bad_splits=1
  split  77 k[2464:2496] max|err|=6.498e-02
```

one lane (output `idx % 64 == 15`), one k-split (77 of 128), quads 0-4 correct and
quads 5-11 wrong. the per-lane bit reservoir desyncs mid-column and never recovers.
that is a data-dependent bit-alignment bug, the classic signature of a refill/_skip_
accounting edge case.

**not an out-of-bounds read.** re-ran the same test at the real 64-WG full grid with the
`--sanitizer=all` builds and `NC16_HAL_ASAN=1`: **0 asan, 0 tsan, 0 ubsan reports**, same
wrong values (`1.612e+18`, `1.370e-02`). the kernel reads in-bounds and decodes the wrong
bits.

structural note for whoever fixes it: the proven sibling `nc16_k1_bf16_v5_w2_zskip`
(`kernels/gpu/nc16_k1_dense.loom:2311`) restarts the reservoir per 4-quad strip from its
own `col_off[k][3]` pointer (`gy=3`, `view<[k]x3xi32>`) and is bit-exact. the DWZ kernel
chains all 3 tiles off a single `col_off[k]` (`view<[k]xi32>`) with 192-word `sm6` tiles
and `k1_refill96_dir(..., %c40_i)` continuing the reservoir across tile boundaries. the
shared helpers `k1_zskip_quad_fma96` / `k1_refill96_dir` are exercised bit-exactly by the
v5 path, so the defect is in the chaining, not the helpers.

## 5. live v6 72L `v6.nc16` golden — FAILS

```
=== [2] REAL 72L K=1 GPU-ONLY (k1=True, spec_prefetch=True) ===
GPU-ONLY K=1: p50=62.399 ms (16.03 tok/s) | mean=67.628 ms | min=60.759 ms
  ssd_misses=17 | slots=3587 | peak=15.85 GiB | swap=0 KiB
  cpp_per_tok_ms: {'total': 69.067, 'embed': 0.003, 'cpu_route': 2.037, 'uring_wait': 1.737,
                   'gpu_wait': 60.45, 'lmh': 12.145, 'gpu_submits': 58.3, 'gpu_waits': 29.0,
                   'penumbra_hits': 9, 'penumbra_fallbacks': 3, 'zero_copy_slab_reads': 17}
  greedy_tokens: [1032, 1032, 1032, 1032, 1032, 1032, 1032, 1032, 1032, 1032, 1032, 1032]
```

target was `12/12` exact `[13125, 1046, 3339, 1460, 1327, 24996, 11205, 1320, 10188,
1413, 2906, 1398]` x3. got `0/12`, and not run x3 because a deterministic degenerate
output does not become interesting on repeat. **not achieved.**

beyond the DWZ-48 decode bug the v6 path also shows three independent regressions
against the v5 numbers, all of them mission targets that are simply not met:

- `gpu_submits=58.3` vs `1.0`. the whole point of the zero-sync
  `nc16_v6_transpose_w2_scales` (`10fee5`) was to kill the mid-token flushes; on this
  tree the v6 MoE path still submits ~58 times per token and waits 29 times.
  **this is also why `NC16_HAL_PROFILE=1` prints nothing for v6**: the dump in
  `nc16_hal_close` summarizes only the *last submission with `>= 400` dispatches*
  ("1-CB decode token"), and v6 never builds one. with profiling on, v6 measured
  p50 `208.506 ms` (`4.80 tok/s`), `gpu_submits=60.2`, `gpu_waits=29.0`,
  `penumbra_hits=9`, `penumbra_fallbacks=3`, `ssd_misses=42` — log at
  `results/live_soak_logs/v6_72l_profile.log`. the per-kernel breakdown the mission asked
  for therefore does not exist for v6 on this tree; it is not a missing measurement, it is
  the missing fused submission.
- `penumbra_fallbacks=3` and `penumbra_hits=9` out of 12 tokens (v5: `12` hits, `0`
  fallbacks). `lmh=12.145 ms` of the 69 ms is lm_head.
- `ssd_misses=17` (v5: `0`), `zero_copy_slab_reads=17`.

raw speed `16.03 tok/s` vs v5 `27.5 tok/s` is a consequence of the above and should not
be quoted as a v6 result until decode is correct.

## 6. live v5 72L regression — PASSES, bit-identical to the reference

`tests/bench_k1_v5_72l.py --mode e2e_gpu`, four runs (three with taps off, one with
`NC16_TAP_CAPTURE=1`):

```
p50=36.330 / 35.843 / 36.558 / 36.467 ms      (27.53 / 27.90 / 27.35 / 27.42 tok/s)
greedy_tokens: [13125, 1046, 3339, 1460, 1327, 24996, 11205, 1320, 10188, 1413, 2906, 1398]
```

all four identical, so **12/12 exact x4 deterministic**, including the tap-capture run.
per-token C++ profile identical across runs: `gpu_submits=1.0`, `gpu_waits=1.0`,
`ssd_misses=0`, `penumbra_hits=12`, `penumbra_fallbacks=0`, `zero_copy_slab_reads=0`,
`slots=3590`, **peak RSS 15.91 GiB** (`<= 16.00`), **swap 0 KiB**.

note: `tests/tap_capture_smoke.py` is **not** a valid golden harness on this tree and its
`golden parity: FAIL` output is a config artifact, not a regression: it omits
`use_v5_rls_cache=True` and `enable_multiclass_slabs=True` that the bench passes, so it
walks a different (unverified) w2 path. use `bench_k1_v5_72l.py` for goldens.

## 7. pure-NPU 72L prefill — NPU runs clean, the 72L harness is missing its kernels

all NPU work ran in its own process with `HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""`,
`gpu_busy_percent=0` before and after, `0` `/dev/kfd` or render fds anywhere.

two missing build artifacts had to be produced first, neither part of `ninja -C runtime/build`:
`runtime/build/libnc16_zero_cpu_npu.so` (`make -f runtime/Makefile.zero_cpu_npu`, rc=0) and a
populated `.xdna` cache (`kernels/npu/` ships 18 `.loom` sources, `runtime/build/npu_kernels`
was empty). `scratch_build_npu_elfs.py` compiles them through
`engine.npu_prefill.XdnaKernelCache`: **18/18 OK**, 0.1-6.6 s each.

**live NPU numbers that did run** (`scripts/bench_npu_zero_cpu_prefill.py` sections 1-2):

```
[health-before] {'gpu_busy_percent': 0, 'dpm': 'auto'}
=== [1] io_uring O_DIRECT -> pinned 6 MiB ubuf -> AIE2P overlap (256 slabs)
  zc=3/3 (6.0 MiB) | wall=92.80ms (nvme=83.30ms, npu=81.30ms, overlap=0.898)
  nvme=4.61 GB/s | ms/slab=0.362 | cpu=3.15ms (3.40%) | cpu_wt_touched=0 B
=== [2] w1-first + active-only w2 4K-page NVMe fetch
  B= 16 natural  : active_w2_pg=88.2% bytes_saved= 5.7% speedup=0.87x cpu_wt=0 B
  B= 16 hyb37_reg: active_w2_pg=64.3% bytes_saved=17.7% speedup=1.09x cpu_wt=0 B
  B= 16 cold_sort: active_w2_pg=54.9% bytes_saved=22.4% speedup=1.05x cpu_wt=0 B
  B= 64 / 256 rows likewise, all cpu_wt=0 B
```

so: NPU live, 0% GPU, 0 B CPU weight touch, 4.61 GB/s NVMe with 0.898 overlap, 3/3
zero-copy ubuf slots. **but the 72L tok/s numbers are unreachable on this tree.**

- `tests/test_npu_4k_fuse.py`: of the 7 `.xdna` stems it loads, **3 have no generator
  anywhere in the repo** (`nc16_4k_dsa_512`, `nc16_4k_gdp_2048`, `nc16_gdp_fast_2048`; no
  `gen_*` script emits those names, no git history for them). **8/8 not achieved.**
- the 72L section needs 6 more stems that nothing in this tree generates:
  `gemm_m1024_n1024_k3072`, `mxfp4_unpack_p64`, `nc16_fast_dense_1a_m3840_n768_k3072`,
  `nc16_fd_1a_m7680_n768_k3072`, `nc16_mt_ey_w2_m8192`,
  `nc16_mt_ey_w2_sparse_m3840_n768` (`runtime/npu_zero_cpu_ring.cc:706,1183,...`).
  `kernels/npu/gen_zero_cpu_w1_w2_fast.py` emits neighbouring names
  (`nc16_mt_ey_w2_sparse_m4096_n768`, `nc16_zcpu_mxfp4_w2_noshuf_m4096_n768`), so the
  runtime and the kernel generators in this tree are simply out of sync.
  **~2850 warm / ~2440 cold tok/s at B=32768 not verified, not claimed.**

## 8. what changed in this commit

- `runtime/loom_gpu_hal.cc`: `NC16_HAL_SPIN_US` default `0`; opt-in `NC16_HAL_ASAN=1`
  provisions ASAN+TSAN device runtime features.
- `kernels/gpu/nc16_verify_k.loom`: reworded a comment that tripped the compile gate's
  source grep for `scf.while` (no code change; IR was already clean).
- `tests/run_v6_sanitizer_gate.sh`: exports `NC16_HAL_ASAN=1`, `HSACO_DIR` override,
  defaults to the stashed instrumented builds in `runtime/build/kernels_san`.
- `tests/run_v6_sanitizer_1wg.py`: handle-vs-error-code fix.
- `tests/test_v6_gpu_moe.py`: the w2-scale oracle indexed a 1-D byte buffer as 2-D
  (`w2s[:, aidx >> 5]`); shaped it to `(768, 128)`. this is why the suite could never
  get past its own reference build.
- `scripts/run_tree_rss_sampler.sh`, `scripts/compile_deploy.sh`: both hardcoded a
  foreign worktree path; now derive from `BASH_SOURCE` (deploy also honours `OUT`/`LOG`).
  `compile_deploy.sh` applied cleanly to this tree: 18/18 `ALL_PASS` uninstrumented.
- new reproducers `tests/audit_v6_dwz48_file_bit_exact.py`,
  `tests/probe_v6_dwz48_gpu_error_map.py`.

## 9. skipped / lossy / unverified

- **v6 72L golden is not 12/12 and was not run x3.** the DWZ-48 and MoE failures are the
  blocker; they are unit-level verified, model-level unverified.
- `NC16_HAL_PROFILE=1` per-kernel breakdown does not exist for v6 (§5): the dump only
  summarizes a `>= 400`-dispatch submission and v6 never builds one. attempted, not
  obtainable without first fixing the submit count. v5's per-stage C++ profile is in §6.
- the 1-WG sanitizer gate proves address safety, **not** value correctness; it passes
  while §4 fails. do not read `51/51 clean` as "v6 is correct".
- the 76 UBSAN `kernel.assert` events are explained above as zero-input artifacts but
  were not individually root-caused to a source line.
- DWZ-48 root cause is localized to lane/split/quad granularity but the exact bit-offset
  defect is **not** fixed. no attempt was made to rewrite the kernel.
- `test_npu_4k_fuse.py` 8/8 not run (§7): 3 of its 7 ELF stems have no generator here.
- NPU 72L `B=32768` warm/cold sweep not run (§7): 6 required ELF stems have no generator.
  NPU sections [1]-[2] did run live and are quoted above.
- `tests/test_nc16_v5.py --mode cpu` (5.4 GiB) not run; `tests/flight_soak.py` not run.
- the 7 merge commits of `2a79977` were not individually bisected: the v5 golden passing
  4/4 rules out a live v5 regression from them, and the v6 defects are kernel-local.

## 10. environment at exit

`gpu_busy_percent=0`, `/dev/kfd` and `/dev/accel/accel0` free (no `/proc/*/fd` holders),
`0` stray processes, `0` swap, `DPM=auto`. peak single-process RSS observed 15.91 GiB
(v5 72L), under the 16.00 GiB redline.

## 11. git log

```
<this commit>   test+perf: live soak fixes + honest v6/v5/npu report
3207494         merge: #996 perf/kill-build-ksplit (6510c26)
2a79977         test+docs: unified-tree abi constants, compile gate logs, flight unify report
```
