# v6 gpu xpose report: zero-sync loom transpose replaces the cpu scale transpose + 28 mid-token flushes

worktree: /home/q/.local/share/seimei/worktrees/71689e2f-nemochonk-v6-gpu-xpose-cpu
branch: feat/v6-gpu-xpose, base 40b173f
mission: replace the v6 zskip cpu scale transpose + per-layer gpu flush with a
zero-sync loom gpu transpose kernel. cpu-only build + static gate (hard redline:
no /dev/kfd, /dev/dri/render*, /dev/accel*; HIP_VISIBLE_DEVICES="" and
ROCR_VISIBLE_DEVICES="" set on every command; nice -n 10).

## 1. primary metric delta vs baseline (40b173f)

| metric | baseline (40b173f) | now | evidence |
|---|---|---|---|
| mid-token host gpu syncs in the v6 moe zskip w2 path | 1 full pipeline flush per moe layer per token (`nc16_hal_batch_submit_and_wait` + cpu transpose + `nc16_hal_batch_begin`), 28 layers = 28 flushes/token | 0. the whole subset is transposed by 1 gpu dispatch inside the same command buffer; only 2 cb-internal barriers (no host round-trip) | parity test regression gate asserts `DispatchMoeV6HufPairW2` contains no `nc16_hal_batch_submit_and_wait`, no `nc16_hal_batch_begin`, no `V6TransposeW2Scales(` call site (223/223 pass) |
| host cpu transpose work | 96 KiB per expert slot per token on the cpu (plus host-visible ws round-trip) | 0. moved to the gpu kernel | same gate + code diff |
| gpu dispatches added | 0 | +1 transpose dispatch per moe layer (grid (6, count, 1), batched across the whole subset in one dispatch) | cc diff |
| v5 paths | untouched | untouched (zero v5 file changes; `test_nc16_v5.py --mode cpu` ALL PASS) | git diff --stat |

honest caveat: the delta above is a static/structural proof. no live gpu
throughput measurement was possible under the redline (a sibling worker owns
/dev/kfd), so the wall-clock win (28 pipeline drains removed per token) is
unmeasured here, not claimed as measured.

## 2. the new kernel

`nc16_v6_transpose_w2_scales` in kernels/gpu/nc16_sfc_mxfp4.loom (target
@sfc_mx4_w32, wave32, gfx1151), export name identical to the c++ handle name.

- transposes raw[e, row*128 + sb] ([768,128] i8, 98,304 B per physical slot)
  into out[e, sb*768 + row] ([128,768]), exactly the layout
  `sfc_mx4_huf_pair_w2_zskip` reads (`view<128x96x2xi32>` at scb_base*768,
  `vector.load %sc8_v[%sb, %blk, 0]`).
- one dispatch transposes the whole subset: grid (6, n_slots, 1), 256
  threads/wg. wg y handles slot y (guarded y < n_slots); the 6 row-tiles of
  128 rows are dealt to wg x as tiles x, x+grid_x, ... so any grid.x >= 1
  covers all 6 tiles exactly once.
- lds tile staging: [128 rows][33 u32] = 16,896 B (the +1 u32 pad per row
  removes the pass-1 store bank conflicts). pass 1: coalesced u32 row loads
  global->lds (one full 128 B row per warp per instruction). pass 2: each
  unit (g, rg) gathers 4 rows x 1 u32 column and emits the 4 output words
  sb = 4g+0..3 at word tile*32+rg via constant-shift byte compose
  (`@xpose_w2_compose4`, muli stands in for the missing slli); warp stores
  128 B contiguous per store instruction.
- abi: 1 index scalar (n_slots) + 2 buffers (src, dst). src/dst are viewed as
  `view<[n_slots]x768x32xi32>` / `view<[n_slots]x128x192xi32>`, so the
  98,304 B per-slot stride is enforced by the view type itself.
- compile report (sanitizer=all, gfx1151): hazard_gaps=0, spills=0,
  spill_plans=0, 48 vgpr / 44 sgpr, local_bytes=16896, occupancy 87%
  (lds-limited), residency_launchable=true, workgroup 256x1x1.

## 3. wiring

- runtime/nc16_decode_step.h: `void* nc16_v6_transpose_w2_scales;` appended to
  nc16_decode_kernels_t (all prior offsets unchanged; g++ offsetof
  cross-check: sizeof=720, new field at 712, dwz48 still at 704, ws layout
  unchanged at 1184).
- runtime/nc16_decode_step.cc: new `kV6MoeXposeGridX = 6`; the want_z branch of
  `DispatchMoeV6HufPairW2` now records: cb barrier -> 1 batched transpose
  dispatch (src = ws.v5_w2_scales + base*98304, dst = ws.v6_w2_xpose +
  base*98304, len = count*98304 each, barrier_after=1) -> zskip dispatches.
  the barrier orders it after the e8m0 w2 decode and the w1 dispatches
  (producers); barrier_after=1 orders the zskip consumers after it. this covers
  both the production layer loop and the probe entry
  (`nc16_decode_v6_moe_probe` routes through the same function).
- `V6TransposeW2Scales()` kept as `[[maybe_unused]]` cpu reference (bit-exact
  formula mirrored by the parity test); no call sites remain.
- engine/runtime_bridge.py: ctypes field appended. engine/model_engine.py:
  export added to the sfc_mxfp4 hsaco list + kwargs. tests/test_v6_gpu_moe.py:
  live-path kernel pair + dry-run print updated. tests/test_v6_gpu_dense.py
  needs no change (dense path only; appended ctypes field defaults to null).
- ordering note: the old flush also incidentally ordered w1's h_act writes
  before the zskip reads. all v6 call sites pass barrier_after_last=1 to w1,
  and the new pre-transpose cb barrier orders all prior writes anyway; the
  only barrier_after_last=0 w1 call site is v5-gated (IsV5Slab) and untouched.

## 4. checks run (all cpu-only, zero gpu/npu device access)

| check | result |
|---|---|
| `ninja -C runtime/build -j4` (cmake configured fresh: `cmake -S runtime -B runtime/build -G Ninja -DCMAKE_BUILD_TYPE=Release`) | rc=0, 61/61 targets; 0 warnings from the nc16_decode_step.cc tu (79 pre-existing warning lines exist in untouched test files, e.g. tests/test_ready_first_moe.cc) |
| peak rss of the heaviest tu recompile (measured via rusage) | 0.531 GiB (cap 2.0 GiB) |
| g++ offsetof cross-check vs ctypes | sizeof(nc16_decode_kernels_t)=720, offsetof(nc16_v6_transpose_w2_scales)=712, dwz48=704, ws=1184, v6_w2_xpose=1152: all match the python mirrors |
| `bash scripts/compile_gate_v6_static.sh` (full, 17 loom files) | ALL_PASS rc=0: 17/17, hazards=0, spills=0, scf.while=0 (ir + src), `--sanitizer=all` gfx1151; nc16_sfc_mxfp4 now 24 entries / 579,872 B hsaco (was 22 / 555,192) |
| new kernel compile entry | hazard_gaps=0, spills=0, 48 vgpr, 16,896 B lds, occupancy 87%, launchable |
| `tests/test_v6_file_parity.py` | 223/223 PASS rc=0 (was 200; +23 new checks: abi 720 + new offset, xpose geometry cc==loom (grid 6, 1 scalar, 2 buffers), dispatch-site strings, zero-sync regression gate on the w2 function body, slice guards, 256 B ws alignment, bit-exact kernel-sim vs cpu reference for grid_x in {1,2,3,6} on synthetic data, and full bit-exact sim vs cpu reference on real decoded scales for 3 real experts L0E0/L1E0/L2E0) |
| `tests/test_nc16_v6_archive.py` | ALL CHECKS PASS rc=0 (real 47.46 GiB v6 file, structure level) |
| `tests/test_nc16_v5.py --mode cpu` | [ALL PASS] rc=0 (13 synthetic checks, real-weight v3/v4/v5 round-trip 0 bit error, dual-ema+rls cache). CAUTION: the test self-reports peak_rss=5.368 GiB, over the 2.0 GiB mission cap; see section 5 |
| `tests/test_v6_gpu_moe.py --dry-run` | 12/12 PASS rc=0 (prints the new kernel in the plan) |
| `tests/run_v6_sanitizer_1wg.py --list` / `--dry-run` for the new kernel | lists `nc16_v6_transpose_w2_scales`; dry-run parses 1 scalar (n_slots) + 2 bindings, workgroup 256x1x1, grid 1x1x1 scalar=1 stays in bounds (slot 0, 96 KiB inside the 1 MiB guards) |
| `bash -n tests/run_v6_sanitizer_gate.sh` + `bash tests/run_v6_sanitizer_gate.sh --full` (dry-run) | bash -n OK; dry-run lists 51 kernels across 6 hsacos (was 50) and automatically includes `nc16_v6_transpose_w2_scales`; executes nothing (no --exec) |
| `python3 -m py_compile` on all changed python files | OK |
| redline scan before exit | 0 processes machine-wide hold /dev/kfd, /dev/dri/render*, /dev/accel/* open; /dev/accel/accel0 never opened by this session; 0 stray processes (all 4 background commands exited rc=0) |

## 5. skipped, lossy, or over-cap (read this part)

1. no dynamic gpu execution of the new kernel (redline). correctness evidence
   is: loom compile gate (hazards=0, spills=0, sanitizer=all build), the
   reflected-abi cross-check the 1-wg driver will do on gpu later, and a
   bit-exact cpu mirror of the kernel's pass-1/pass-2 index math (synthetic
   data, all grid_x variants, plus real decoded scales of 3 real experts)
   including coverage assertions (every src/dst u32 touched exactly once, all
   indices in bounds). the kernel has never executed on hardware.
2. rss cap breach on one required gate: `tests/test_nc16_v5.py --mode cpu`
   passed but self-reports peak_rss=5.368 GiB (> the 2.0 GiB cap). it loads
   real weights by design; there is no way to run it fully under 2 GiB. all
   other measured commands stayed well under (heaviest build tu 0.531 GiB).
   the parity suite's own peak was not instrumented (it also reads real
   weights); no oom or swap disturbance was observed on the 16 GiB box.
3. live throughput delta unmeasured (no gpu window): the 28-flush removal is
   proven structurally, not benchmarked.
4. `tests/test_v5_engine_wire.py` not run (pre-existing failure on clean
   baseline per the handoff: v3 autodetect vs the v6 default model path;
   unrelated to this change).
5. the rm (w2_rm) path is unchanged and still has only static coverage (no
   real rm slab exists in the v6 model); its pre-existing e8m0->rm
   barrier_after=0 discipline was left exactly as-is (out of mission scope).
6. multi-token batched moe dispatch still unexercised (probe runs 1 token;
   the transpose kernel itself is subset-batched via grid.y and was sim-verified
   for n_slots=3).

## 6. ready-to-run commands (exclusive-gpu window, for the sibling gpu worker)

```bash
cd /home/q/.local/share/seimei/worktrees/71689e2f-nemochonk-v6-gpu-xpose-cpu
# 1-wg sanitizer smoke for the new kernel (abi + prologue safety, grid 1x1x1):
timeout 30 /home/q/Downloads/bin/python3 tests/run_v6_sanitizer_1wg.py \
  --hsaco runtime/build/kernels/nc16_sfc_mxfp4.hsaco --kernel nc16_v6_transpose_w2_scales
# full gate + live moe parity (exercises the zero-sync zskip path end to end):
bash tests/run_v6_sanitizer_gate.sh --exec --i-own-the-gpu --full
# the hsacos in runtime/build/kernels/ are the sanitizer=all builds from this
# session's full gate run (results/loom_compile_gate_v6_static.tsv, 17/17 PASS).
```

## 7. not exercised

- any gpu execution of `nc16_v6_transpose_w2_scales` (1-wg sanitizer, live moe
  parity, live inference, throughput): compile-gate + bit-exact cpu index-math
  mirror only
- the reflected kernel abi check (`nc16_hal_kernel_info` params/bindings vs the
  loom launch signature) requires loading the hsaco on gpu; deferred to the
  1-wg driver run above
- live end-to-end v6 moe zskip decode on hardware (production + probe paths)
- `tests/test_v6_gpu_dense.py` / `tests/test_v6_gpu_moe.py` live modes
- `tests/test_v5_engine_wire.py` (pre-existing baseline failure, not run)
- rm w2 path dynamics (unchanged, static coverage only, as before)
- multi-token production moe batching (probe is 1 token)
