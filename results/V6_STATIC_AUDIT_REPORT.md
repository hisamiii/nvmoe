# v6 static audit report — `nemochonk-v6-audit-static`

branch `feat/v6-static-audit` (base `f3989a5`), worktree
`/home/q/.local/share/seimei/worktrees/21b6fa77-nemochonk-v6-audit-static`.
scope: cpu-only static forensics + safe prep of the `2ecace42` v6.nc16 gpu
runtime that wedged `amdgpu` at 04:05 cet. zero gpu/npu access during this
audit (`HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""` on every command; no
`/dev/kfd`, `/dev/dri/render*`, `/dev/accel/*` ever opened).

## 1. verdict

- root cause of the wedge: **statically proven** (write-range arithmetic
  against the real kernel source and the real buffer sizes), **not
  dynamically reproduced** — gpu access was forbidden for this worker.
- the bug is in the sibling's **test probe context**, not in the production
  decode path. production workspace slices are correctly sized
  (`engine/model_engine.py:1364` streams = 3*3072*4, `:1387` upd = 3072*4,
  `:1424` k1_ks_partial = 128*3072*4).
- all fixes are applied, compiled (`ninja` 61/61 rc=0) and cpu-verified.
- loom compile gate: **17/17 kernels ALL_PASS** (hazards=0, spills=0,
  scf.while=0, status=OK, per-entry hazard_gaps=0/spills=0).
- cpu-only parity on the real `v6.nc16`: **89/89 checks pass**, all 5 sampled
  tensors decode **bit-exact** vs safetensors ground truth.
- archive structure test on the real file: **103/103 checks pass**.

## 2. root cause of the `2ecace42` wedge (file:line proof)

sibling worktree: `/home/q/.local/share/seimei/worktrees/2ecace42-nemochonk-v6-gpu-runtime-ds`
(branch `feat/v6-gpu-runtime-ds`, uncommitted edits). line numbers below are
in that worktree's `runtime/nc16_decode_step.cc`.

### 2.1 the undersized streams slice (primary bug)

the probe context sized its workspace for **one** streams strip while the
k-split combine in mode >= 2 writes **three**:

- `runtime/nc16_decode_step.cc:11295` — `const uint64_t p_len = 128ULL * 3072ULL * 4ULL;` = 1,572,864
- `runtime/nc16_decode_step.cc:11296` — `const uint64_t streams_len = 3072ULL * 4ULL;` = **12,288 (one strip)**
- `runtime/nc16_decode_step.cc:11297` — `ws_bytes = nc16_align_up(p_len + streams_len, 4096ULL);` = **1,585,152**
- `runtime/nc16_decode_step.cc:11306` — `c->ws.k1_ks_partial = nc16_buf_slice_t{0ULL, p_len};`
- `runtime/nc16_decode_step.cc:11307` — `c->ws.streams = nc16_buf_slice_t{p_len, streams_len};` = {1,572,864, 12,288}

the dwz-48 branch then called the combine with a hardcoded mode 2
(`runtime/nc16_decode_step.cc:2574` — `return DispatchK1Combine(3072u, ks, /*mode=*/2, ...)`).

the combine kernel's mode semantics (kernels/gpu/nc16_dense_w2_zskip.loom,
export `nc16_k1_ksplit_combine`):

- `:1117` — `%is_hc = scalar.cmpi sge, %mode, %m2` (mode >= 2)
- `:1120` — `%do_hc = scalar.andi %is_hc, %not_m4` (mode >= 2 and mode != 4)
- `:1122` — `scf.if %do_hc {` enters the streams-update branch
- `:1138` — `%stv = buffer.view %st_b[%o0] : buffer -> view<3x[%n_dim]xf32>` (streams viewed as **3 x n_dim** f32)
- `:1156` — `view.store %nw_r, %stv[%st_ok, %i_ok]` inside `scf.for %st = [%c0 to %c3 ...]` — writes **3 floats per workitem**

write-range arithmetic for the probe's dwz-48 call (n_dim = 3072, mode = 2):

- combine writes `streams[3][3072]` f32 = 3 * 3072 * 4 = **36,864 bytes** at
  `streams.off` = 1,572,864 → write range **[1,572,864, 1,609,728)**
- probe `ws_buf` allocation ends at **1,585,152**
- **overflow = 1,609,728 - 1,585,152 = 24,576 bytes past the allocation** →
  gpu page fault → `reset compute queue (1:1:2)` → device wedged → reboot.

the binding length the host passed (12,288) only covered one strip; the
kernel writes three because mode >= 2 selects the 3-strip view. the hal does
not re-validate kernel-internal view sizes against the binding length
(`runtime/loom_gpu_hal.cc:877-878` only maps len 0 to "rest of buffer").

### 2.2 secondary probe bugs (same probe, would also have corrupted results)

1. **y never reached the caller's buffer.** the probe allocated a separate
   `yb` and passed it as `y_buf` (`nc16_decode_v6_dense_probe`, sibling
   `:11337+`), but the dwz-48 branch hardwired the combine's y binding to
   `ws.upd` (sibling `:2574-2576`) against the context workspace, and mode 2
   writes **zero** floats to y (all writes go to streams, loom `:1122-1156`;
   the y store only exists in the else branch, loom `:1158-1175`). the test
   would have read back zeros even without the crash.
2. **`ws.upd` never set** in the probe ctx → slice {0,0} → hal binds
   len 0 as "whole buffer from offset" (`runtime/loom_gpu_hal.cc:877-878`) →
   combine mode 2 reads `add_b[0..3071]` f32 out of the wrong region.
3. **`kvalues_mxfp4` never set** → {0,0} → the combine's wl/rl fallback
   (`safe_wl`/`safe_rl`, sibling `:1609-1610`) bound the whole 64 kib
   param_f32 buffer; mode >= 2 reads 3 floats from each (loom `:1139-1141`),
   so it read zeros (in-bounds, wrong values).
4. the probe ctx's own `ws_buf` allocation was sized from the same wrong
   `streams_len`, so even a correctly-wired probe would still have overflowed
   by 24,576 bytes (bug 2.1 applies to the ctx allocation itself).

the shk2 (codec 5) branch binds y against the caller's `y_buf` with
`{y_off, y_len}` (my tree `runtime/nc16_decode_step.cc:2321-2325`), so the
shk2 probe calls were safe; the wedge came from the first dwz-48 probe call.

## 3. fixes applied (this worktree, all compiled clean)

| # | file:line | change |
|---|-----------|--------|
| 1 | `runtime/nc16_decode_step.cc:2265-2271` | `DispatchDenseLinearEx` gains `int32_t combine_mode = 2` param after `rl` |
| 2 | `runtime/nc16_decode_step.cc:2552-2597` | dwz-48 branch rewritten: errors unless `n_out==3072`, `n_tokens==1`, `y_buf==ws_buf`; combine y binding uses the caller slice `{y_off, y_len}` (`:2594`); `combine_mode` forwarded instead of hardcoded 2 |
| 3 | `runtime/nc16_decode_step.cc:2605-2615` | `DispatchDenseLinear` passes `combine_mode` through (production default 2; production wrapper always passes `ws_buf` as y_buf and `n_tokens=1`, so the new checks do not change production behavior) |
| 4 | `runtime/nc16_decode_step.cc:11307-11315` | probe geometry constants: `kV6ProbePartialLen=128*3072*4`, `kV6ProbeStreamsLen=3*3072*4` (36,864), `kV6ProbeUpdLen=3072*4`, `kV6ProbeYCap=4*16384*4`, `kV6ProbeYOff=partial+streams+upd` |
| 5 | `runtime/nc16_decode_step.cc:11321-11368` | probe ctx: `ws_bytes=align_up(y_off+y_cap,4096)` = 1,884,160; sets `k1_ks_partial={0,partial}`, `streams={partial,36864}` (`:11347`), `upd={partial+36864,12288}`, `kvalues_mxfp4={0,64}` into the zeroed param_f32 buffer |
| 6 | `runtime/nc16_decode_step.cc:11386-11436` | probe fn: gains `combine_mode`; y staged **inside** the probe ws at `kV6ProbeYOff` (memset before dispatch, memcpy back after submit); rejects `y_bytes > kV6ProbeYCap`; separate `yb` alloc dropped |
| 7 | `runtime/nc16_decode_step.h` | probe declaration updated with `int32_t combine_mode` |
| 8 | `engine/runtime_bridge.py` | `nc16_decode_v6_dense_probe.argtypes` gains `ctypes.c_int32` |
| 9 | `tests/test_v6_gpu_dense.py` | both probe call sites pass `0` (combine_mode 0 = raw sum to y, for GEMV parity) |

build: `cmake -S runtime -B runtime/build -G Ninja -DCMAKE_BUILD_TYPE=Release`
then `ninja -j4` → 61/61 targets rc=0; after the fixes `ninja nc16_decode`
rc=0. packer codec libs built via `make libtans_codec.so
libshannon_fast_codec.so libdense_w2_zskip.so` (git-ignored).

## 4. what was verified clean (static, against primary sources)

- **kernel abis match the c++ call sites exactly** (parsed from the .loom
  `kernel.def ... launch(...)` blocks and cross-checked against the dispatch
  code): `sfc_bf16_shk2_gemv` 6 scalars + 9 buffers wg=64;
  `nc16_dwz48_w2_zskip` 3 + 7 wg=128 (grid gy=1 is correct for this kernel;
  gy=3 belongs to the different `nc16_k1_bf16_v5_w2_zskip`);
  `nc16_k1_ksplit_combine` 4 + 6 wg=256; `sfc_mx4_huf_pair_w1` 4 + 9;
  `sfc_mx4_huf_pair_w2_rm` 7 + 11; `sfc_mx4_huf_pair_w2_zskip` 5 + 10;
  `nc16_tans_e8m0_v5_decode` 3 + 5.
- **ctypes abi mirrors match the compiled c++ structs** (g++ offsetof program
  vs ctypes, diff empty): `nc16_dense_lin_desc_t` sizeof 72;
  `nc16_decode_kernels_t` sizeof 712 (89 pointers, field order identical;
  k1_ksplit_combine=568, sfc_bf16_shk2_gemv=672, huf_pair_w1=680,
  w2_zskip=688, w2_rm=696, dwz48_w2_zskip=704); `nc16_ws_layout_t` sizeof
  1104 (streams=0, upd=368, k1_ks_partial=896). re-asserted live in
  `tests/test_v6_file_parity.py` section 1.
- **real model file cross-check**
  (`models/nemochonk-nano-95b-mxfp4-v6.nc16`, 50,963,992,576 B, version 6,
  flags 0x00ee0000, table_log=11): dense toc 1055 tensors, codec census
  RAW 626 / SHK2_4W 396 / DWZ48 32 / PENUMBRA 1; 146 NCV6 table records;
  14,336 expert slabs flags 0xcb. codec-5 stream0 math matches the c++
  branch offsets for all 396 tensors (0 mismatches); codec-10 stream0 math
  matches for all 32 (0 mismatches); all LUT binds fit the exactly-sized pool
  (total_alloc 4,581,441,536 B; only tid=145 would overrun with an 8192-byte
  bind, which no code path uses); data-dependent kernel assumptions hold on
  the real bytes (orig_row < n_out 396/396, grp_base in stream, ist states in
  range, col_off in range 32/32).
- **no `scf.while` / `while` in any audited .loom file** (source grep and
  pre-`scf-to-cfg` IR dump, both 0 — see gate table).
- **hal dispatch validation**: scalar-count and binding-count mismatches
  error out cleanly (`runtime/loom_gpu_hal.cc:839-850`); scalar packing uses
  reflected offset/size; binding len 0 means "rest of buffer" (`:877-878`).

## 5. loom compile gate (cpu compiler, `--target=amdgpu:gfx1151 --sanitizer=all`)

script: `scripts/compile_gate_v6_static.sh` (worktree-local; the pre-existing
`scripts/compile_gate.sh` points at a different worktree, and the tracked
`results/loom_compile_gate.log` is a previous worker's historical log, so this
audit writes its own `*_v6_static` files). per kernel it requires rc=0,
summary `status=OK`, schedule `hazards=0`, allocation `spills=0`, worst
per-entry `hazard_gaps=0`/`spills=0`, and `scf.while=0` both in the `.loom`
source and in the IR dumped immediately before the `scf-to-cfg` pass
(`--dump-ir-before=scf-to-cfg`). full machine-readable table:
`results/loom_compile_gate_v6_static.tsv`; log:
`results/loom_compile_gate_v6_static.log`.

| kernel file | entries | status | hazards | spills | entry hazard_gaps max | entry spills max | scf.while (ir/src) | result |
|---|---|---|---|---|---|---|---|---|
| nc16_abliterate | 2 | OK | 0 | 0 | 0 | 0 | 0/0 | PASS |
| nc16_decode_ops | 20 | OK | 0 | 0 | 0 | 0 | 0/0 | PASS |
| nc16_dense_w2_zskip | 4 | OK | 0 | 0 | 0 | 0 | 0/0 | PASS |
| nc16_dsa_decode | 6 | OK | 0 | 0 | 0 | 0 | 0/0 | PASS |
| nc16_dsa_exact_prune | 8 | OK | 0 | 0 | 0 | 0 | 0/0 | PASS |
| nc16_gdp_decode | 4 | OK | 0 | 0 | 0 | 0 | 0/0 | PASS |
| nc16_k1_dense | 12 | OK | 0 | 0 | 0 | 0 | 0/0 | PASS |
| nc16_k1_moe_mix | 20 | OK | 0 | 0 | 0 | 0 | 0/0 | PASS |
| nc16_lm_head_cs | 14 | OK | 0 | 0 | 0 | 0 | 0/0 | PASS |
| nc16_penumbra_lmhead | 16 | OK | 0 | 0 | 0 | 0 | 0/0 | PASS |
| nc16_sfc_bf16 | 16 | OK | 0 | 0 | 0 | 0 | 0/0 | PASS |
| nc16_sfc_mxfp4 | 22 | OK | 0 | 0 | 0 | 0 | 0/0 | PASS |
| nc16_tans_bf16 | 24 | OK | 0 | 0 | 0 | 0 | 0/0 | PASS |
| nc16_tans_mxfp4 | 26 | OK | 0 | 0 | 0 | 0 | 0/0 | PASS |
| nc16_tans_v5 | 30 | OK | 0 | 0 | 0 | 0 | 0/0 | PASS |
| nc16_verify_k | 42 | OK | 0 | 0 | 0 | 0 | 0/0 | PASS |
| nc16_verify_k_v5 | 20 | OK | 0 | 0 | 0 | 0 | 0/0 | PASS |

**17/17 ALL_PASS.** the hsacos in `runtime/build/kernels/` are
`--sanitizer=all` builds (assertion-instrumented). note for the gpu worker:
recompile with `--sanitizer=none` into a separate directory if a clean
performance run is wanted afterwards.

loom supports `--sanitizer=all` at compile time (used here); there is no
separate "compile-only static check" mode beyond the compile report + IR
dumps used above — the runtime checking happens when the instrumented hsaco
is dispatched, which is what `tests/run_v6_sanitizer_gate.sh` is for.

## 6. cpu-only test results (real `v6.nc16`, no gpu)

### 6.1 `tests/test_v6_file_parity.py` (new) — 89/89 PASS, rc=0

run: `HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" nice -n 10
/home/q/Downloads/bin/python3 tests/test_v6_file_parity.py` (peak RSS
406.6 MiB, under the 2.0 GiB cap).

- section 1: ctypes abi sizes/offsets match the compiled c++ (12 checks).
- section 2: probe-geometry regression gate — parses the real
  `kV6Probe*` constants out of `runtime/nc16_decode_step.cc` and proves the
  combine mode>=2 write range [1,572,864, 1,609,728) fits the new
  ws_bytes=1,884,160, the old 12,288 streams value is gone, and the ctx
  wires the slices to those constants (13 checks). this is the cpu-assertable
  wedge regression check: reverting the fix fails this test.
- section 3: real-file SHK2_4W (codec 5) decode parity vs safetensors ground
  truth, table rebuilt from the on-disk NCV6 record (tid 0):
  - `layers.0.attention.wq.weight` [3072,3072] CONST (flags 0x4) — **bit-exact**, 345 MB/s
  - `layers.1.ffn.ffn.w1.weight` [12288,3072] ROW (flags 0x5) — **bit-exact**, 369 MB/s
  - `layers.12.routed_expert_down_proj.weight` [768,3072] COL (flags 0x6) — **bit-exact**, 485 MB/s
  - plus per-tensor: stream0 parsed end == toc stream1_off, const base ==
    reserved0, orig_row/grp_base/init_st bounds, sm6 size == n_grp*(k/16)*768,
    toc crc32c == crc32c(ground truth).
- section 4: real-file DWZ-48 (codec 10) decode parity, BFK2_V5 table lut
  rebuilt from the on-disk record:
  - `layers.1.ffn.ffn.w2.weight` [3072,12288] tid 114 — **bit-exact**, 345 MB/s
  - `layers.5.shared_experts.w2.weight` [3072,4096] tid 133 — **bit-exact**, 295 MB/s
  - plus: stream0 end == stream1_off, sm6 == K*n_tiles*768, col_off within
    stream, toc crc32c matches.

this proves archive parsing, table decoding, stream slicing, stream0 layout
and the cpu reference decoders agree 100% with the packer ground truth on the
real file — the host-side half of the runtime path is sound.

### 6.2 `tests/test_nc16_v6_archive.py` — 103/103 PASS, rc=0

run against the real 47.46 GiB file with the real io_uring O_DIRECT reader
(`runtime/build/libnc16_runtime_c.so`): header + v6 extension, sidecar
resolution (`.../nemochonk-nano-95b-mxfp4.nc16.penumbra`, exists,
1,134,699,032 B), 146 tables parsed, SHK2 LUTs 8192 B, codec census
626/396/32/1, DWZ-48 stream0 sizes, 5 real expert slabs end-to-end
(flags 0xcb, W2V6 magic, w2 extents within slab span), embedding geometry,
dense pool estimate 4.267 GiB <= 6 GiB.

### 6.3 `ninja` build — 61/61 targets rc=0 (log kept at build time)

## 7. known remaining gaps (honest list)

1. **HUF_PAIR expert path is entirely unwired.** zero dispatch sites for
   `sfc_mx4_huf_pair_*` in `runtime/nc16_decode_step.cc` and
   `engine/model_engine.py` (grep count 0 in both). the kernel abis are ready
   (section 4) but the v6 slab loading with split extents, 640 B headers and
   scales dispatch does not exist yet. this is a major missing subsystem, not
   a bug fix; it was out of scope for the static audit. the 1-wg sanitizer
   gate covers these kernels syntactically but no production code calls them.
2. **E8M0_SC8 LUT layout mismatch (latent).** `nc16_tans_e8m0_v5_decode`
   (kernels/gpu/nc16_tans_v5.loom:2669) expects one contiguous 512-i32 /
   2048-byte LUT ([0..255]=ctx0, [256..511]=ctx1), but v6 stores ctx0/ctx1 as
   separate 1024-byte records in separate 4096-byte slots; the legacy v5
   packer merged them (`packer/pack_nc16.py:1179-1189`). currently latent
   because `DispatchMoeV5E8m0Scales` is gated by `IsV5Slab`
   (`runtime/nc16_decode_step.cc:3031-3032`, flags & 0x100; v6 expert slabs
   have flags 0xcb → false). must be fixed when the HUF_PAIR wiring lands.
3. **`.penumbra` sidecar**: loading verified statically and at the python
   archive level (path resolves, file exists, size sane; C++ entry
   `nc16_penumbra_ensure_file_from_nc16` at
   `runtime/nc16_decode_step.cc:8078`); no live decode was run (gpu forbidden).
4. **root cause not dynamically reproduced** — by design (gpu redline). the
   write-range proof in section 2 is arithmetic against the real kernel
   source and real allocation sizes; the 1-wg sanitizer gate exists precisely
   to confirm it dynamically on the gpu.

## 8. ready-to-run commands for the exclusive-gpu worker

preconditions: gpu exclusively yours (no sibling holds /dev/kfd), worktree
`/home/q/.local/share/seimei/worktrees/21b6fa77-nemochonk-v6-audit-static`,
branch `feat/v6-static-audit` (this commit). hsacos in
`runtime/build/kernels/` are sanitizer=all builds from the gate in section 5.

```bash
cd /home/q/.local/share/seimei/worktrees/21b6fa77-nemochonk-v6-audit-static

# 0. confirm the build is current (cpu-only, safe anytime)
ninja -C runtime/build nc16_decode

# 1. dry-run the 1-wg sanitizer gate (prints all 50 per-kernel commands)
bash tests/run_v6_sanitizer_gate.sh

# 2. run the 1-wg sanitizer gate for real (refuses unless you pass both flags;
#    also refuses while any other process holds /dev/kfd, /dev/dri/render*,
#    /dev/accel/*). each kernel runs in its own process under timeout 30 at
#    grid 1x1x1 with zeroed guard buffers; any OOB trips the in-kernel
#    sanitizer assertion and fails the submit.
bash tests/run_v6_sanitizer_gate.sh --exec --i-own-the-gpu

# 3. full live dense test (real v6.nc16 vs safetensors ground truth,
#    max|err| <= 2e-4): 3 SHK2 + 2 DWZ-48 tensors through the fixed probe path
python3 tests/test_v6_gpu_dense.py            # add --n-shk2/--n-dwz to scale

# 4. gate + full tests in one shot
bash tests/run_v6_sanitizer_gate.sh --exec --i-own-the-gpu --full

# 5. the 12/12 golden live run: per the dispatcher runbook (no script for it
#    exists in this repo; command not invented here)
```

expected first-run outcome if the root-cause analysis is right: step 2 passes
clean for all 50 kernels (the probe-ctx OOB is gone; the gate uses its own
guard buffers, not the probe ctx), step 3 passes with max|err| <= 2e-4.
if step 2 fails on a specific kernel, the failing kernel name is printed and
the full tests are not run.

note: `tests/test_v6_gpu_moe.py` does not exist in this repo yet; the gate
script detects that and skips it with a note (HUF_PAIR wiring, section 7.1,
would add it).

## 9. audit verification checklist

- kfd fds opened by this worker: 0 (never opened /dev/kfd, /dev/dri/render*,
  /dev/accel/*; every command ran with `HIP_VISIBLE_DEVICES=""
  ROCR_VISIBLE_DEVICES=""`). system-wide scan of /proc/*/fd at report time:
  kfd/render/accel holders = 0.
- peak RSS measured (all <= 2.0 GiB cap): file-parity test 406.6 MiB; biggest
  loom compile (nc16_verify_k.loom, 700 KB source) 618.1 MiB; ninja recompile
  of the biggest TU (nc16_decode_step.cc) 544.3 MiB. the first full ninja
  build ran unmeasured; the forced recompile measurement covers the same TU.
- all cpu tests and compiles run under `nice -n 10`; python test runs also
  capped with `ulimit -v 2097152`
- background processes started by this worker: 3 (ninja build, two loom gate
  runs), all completed rc=0; stray processes at report time: 0
- git status: clean at the audit commit on `feat/v6-static-audit` (this commit)

## 10. not exercised

live gpu kernel execution of any kind; the 1-wg sanitizer gate (script
verified by syntax check + dry-run + refusal-path test only, never executed);
`tests/test_v6_gpu_dense.py` on gpu; the 12/12 golden live run; HUF_PAIR
expert dispatch (unwired, section 7.1); E8M0 scale decode on gpu; penumbra
sidecar live decode; multi-token dwz-48 probe calls (branch now rejects
n_tokens != 1 by design); dynamic reproduction of the 2ecace42 wedge.
