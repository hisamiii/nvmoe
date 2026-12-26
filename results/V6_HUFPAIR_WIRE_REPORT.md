# v6 HUF_PAIR + E8M0_SC8 + W2V6 + .penumbra runtime wiring report

branch `feat/v6-hufpair-wire` (base `0c4b0a1` on `feat/v6-static-audit`), worktree
`/home/q/.local/share/seimei/worktrees/9bae8fff-nemochonk-v6-hufpair-wire`.
scope: cpu-only full wiring of the v6.nc16 `HUF_PAIR` MoE expert path +
`E8M0_SC8` scale decode + `W2V6` split slabs + `.penumbra` sidecar loading.
zero gpu/npu access during this task (`HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""`
on every command; no `/dev/kfd`, `/dev/dri/render*`, `/dev/accel/*` ever opened).

## 1. verdict

- **all cpu gates green.** the v6 MoE expert path is fully wired in the
  production C++ runtime (`runtime/nc16_decode_step.cc`), the python engine
  (`engine/model_engine.py`, `engine/runtime_bridge.py`), and the archive
  loader (`engine/archive.py`). nothing has been executed on the gpu.
- **E8M0_SC8 LUT layout mismatch resolved**: v6 table records store 256-u32
  (1024 B) per ctx, but `nc16_tans_e8m0_v5_decode` reads a contiguous 2048 B
  LUT ([0..255]=ctx0, [256..511]=ctx1). fixed by staging each e8m0 triple
  (ctx0, ctx1, w2) as one merged 4096 B slot `[ctx0@0 | ctx1@1024 | w2@2048 |
  zero@3072]` in `engine/archive.py::_lut_slot_plan()`. binding
  `lut_offs[ctx0]` with len 2048 is now exactly `[ctx0|ctx1]`; binding
  `lut_offs[w2]` with len 2048 reads `[w2 lut | zero pad]` (order-0 uses only
  the first 1024 B). zero OOB reads.
- **HUF_PAIR MoE dispatch wired**: `sfc_mx4_huf_pair_w1`,
  `sfc_mx4_huf_pair_w2_zskip`, `sfc_mx4_huf_pair_w2_rm` are now dispatched
  from `DispatchMoeExpertsW1`/`DispatchMoeExpertsW2` for
  `archive_version == NC16_VERSION_V6` (slab flags `0xcb`), with full
  CPU-side validation of every kernel arg struct, ABI offset, pointer
  alignment, workspace byte bound, and grid/block dimension.
- **`.penumbra` sidecar loading wired**: v6 stores `output.weight` as an
  external Penumbra lm_head (marker descriptor, `file_offset=0`). the engine
  now detects `archive.v6_lmhead_external`, excludes the marker from the
  dense pool, and validates+sizes the sidecar via
  `penumbra_ensure_file_from_nc16(..., expected_crc32=0)` (the v6 marker
  stores CRC32C while the penumbra `.crc32` sidecar stores IEEE CRC32;
  different algorithms, so the crc cross-check is deliberately skipped — the
  fast path still validates magic/version/exact file size).
- **v5 untouched**: all v6 branches are gated on
  `archive_version == NC16_VERSION_V6` before any flag checks (v6 flag bits
  overlap legacy bits). `test_nc16_v5.py` still passes (ALL PASS).

## 2. what changed (files)

### `engine/archive.py`
- `v6_e8m0_triples()`: groups v6 E8M0_SC8 table ids into (ctx0, ctx1, w2)
  triples (maximal runs of 3 consecutive integers; raises if any run != 3).
- `_lut_slot_plan()`: returns the staged LUT slot plan. e8m0 triples share
  one 4096 B slot `[ctx0@0 | ctx1@1024 | w2@2048 | zero@3072]`; every other
  table keeps its own page-aligned slot.
- `estimate_dense_pool_bytes()` / `load_dense_into_hal()`: use the slot plan;
  the merged triple slot zeroes its 1024 B tail pad so the w2 order-0 2048 B
  bind reads deterministically. dense pool shrinks by 229,376 B vs the old
  per-table staging (28 triples x 8192 B -> 28 x 4096 B).

### `runtime/nc16_decode_step.h` / `runtime/nc16_decode_step.cc`
- `nc16_ws_layout_t`: appended 5 slices (`v6_top_ids`, `v6_top_w`,
  `v6_huf_desc`, `v6_w2_xpose`, `v6_alive_idx`); all prior offsets unchanged
  (sizeof 1104 -> 1184, verified against g++ offsetof).
- `kV6Moe*` geometry constants (grid dims, scale bytes, strides, magic).
- `IsV6Slab()`, `V6SlotBase()` (per-layer physical slot allocator with
  item-id identity for W1/W2 base reuse), `V6W2ExtentBase()` (W2V6 header
  validation), `V6TransposeW2Scales()` (CPU transpose for zskip).
- `DispatchMoeV6E8m0Scales()`: decodes w1 (order-1 2-ctx wave64 tANS into
  `[n_grp,24,64]` i8) and w2 (order-0 into raw `[768,128]`) scales via
  `nc16_tans_e8m0_v5_decode`, with full payload bounds validation.
- `DispatchMoeV6HufPairW1()`: zeroes `h_act` (w1 stores only alive rows;
  zskip reads all 4096 columns), validates `orig_col`/`grp_base` index
  contracts on CPU, stages `exp_desc` per global expert id, dispatches
  `sfc_mx4_huf_pair_w1` (grid 16x1x1, 4 scalars, 9 buffers).
- `DispatchMoeV6HufPairW2()`: zskip path does a full
  `nc16_hal_batch_submit_and_wait`, CPU-transposes w2 scales into
  `[128][768]`, reopens the batch, dispatches `sfc_mx4_huf_pair_w2_zskip`
  (grid 4x1x1, 5 scalars, 10 buffers). rm path validates `orig_row` as a
  per-ksplit permutation of 0..767, extracts alive columns into a padded
  8224 B stride (covers the kernel's aligned u32 over-read), dispatches
  `sfc_mx4_huf_pair_w2_rm` (grid 3xksplitx1, 7 scalars, 11 buffers).
- v6-first gates in the three production entry points; v6 combine handling
  via `nc16_tans_mxfp4_w2_combine` (deterministic tree sum over
  `[0, n_slots)`, no atomics).
- Test-only MoE probe: `nc16_decode_v6_moe_probe_ctx()`,
  `nc16_decode_v6_moe_probe_ctx_destroy()`, `nc16_decode_v6_moe_probe()`.

### `engine/runtime_bridge.py`
- `Nc16WsLayout`: appended the 5 v6 slice fields (mirrors the C++ struct).
- `load_decode_lib()`: argtypes/restypes for the 3 MoE probe entry points.

### `engine/model_engine.py`
- v6 external-penumbra detection + sidecar loading (guarded legacy block).
- v5 hsaco group enabled for v6 (e8m0 scale decode reuse).
- New `sfc_mxfp4` hsaco group (`nc16_sfc_mxfp4.hsaco`: w1/w2_zskip/w2_rm) and
  optional `dwz48` group, gated on `archive.is_v6`.
- Kernel pointer population for the 4 new kernel fields.
- 5 new workspace slices sized from `kV6MoeMaxSubset = 10`.

### `tests/test_v6_file_parity.py`
- ABI updated: `sizeof(Nc16WsLayout)==1184`, 5 new ws field offsets.
- New section 5: v6 MoE geometry gate — parses `kV6Moe*` constants from the
  C++ source, cross-checks grid.x/scalar-count/buffer-count against the
  `.loom` kernel signatures, verifies workspace worst-case write extents vs
  production slice sizes, and validates the e8m0 merged-LUT bind bounds.
- New section 6: real-file v6 MoE expert parity — 3 real experts (L0E0,
  L1E0, L2E0) decode bit-exact vs safetensors ground truth: slab flags
  `0xcb`, W2V6 header, e8m0 triple convention, w1/w2 scale tANS decode, w1/w2
  nibble decode via the sfc codec, merged-LUT staging equivalence, zskip
  transpose formula.

### `tests/test_v6_gpu_moe.py` (new)
- Live GPU parity test for the v6 MoE path via the probe hook. `--dry-run`
  mode is CPU-only (validate archive + slabs + LUT plan, print the full
  dispatch plan). Default mode runs one token through N real experts and
  compares post-activation w1 outputs and the combined router-weighted w2
  output against a CPU reference dequantized from safetensors ground truth
  (same KVALUES_F32 / e8m0 helpers as `test_shannon_fast_gpu.py`, tolerance
  2e-4).

### `tests/run_v6_sanitizer_1wg.py` / `tests/run_v6_sanitizer_gate.sh`
- Already generic (parses any `.loom`); verified the gate's dry-run lists all
  5 huf_pair/e8m0 kernels: `sfc_mx4_huf_pair_w1`, `sfc_mx4_huf_pair_w2_rm`,
  `sfc_mx4_huf_pair_w2_zskip` (from `nc16_sfc_mxfp4.hsaco`) and
  `nc16_tans_e8m0_v5_decode`, `nc16_tans_e8m0_v5_decode_batch` (from
  `nc16_tans_v5.hsaco`). 50 kernels total across 6 hsacos. `bash -n` clean.
  The `--full` dry-run now includes `test_v6_gpu_moe.py`.

## 3. checks run (all cpu-only, zero gpu/npu)

| check | result |
|---|---|
| `ninja -C runtime/build -j4` (forced recompile of `nc16_decode_step.cc`) | rc=0, zero warnings from the TU |
| C++ vs ctypes ABI (g++ offsetof cross-check) | `nc16_ws_layout_t`=1184, kernels=712, all 5 new ws offsets + 4 kernel offsets match exactly |
| `tests/test_v6_file_parity.py` | **200/200 PASS** (abi 18, probe geometry 14, moe geometry 37, shk2 39, dwz48 24, moe parity 68) |
| `tests/test_nc16_v6_archive.py` | **103/103 PASS** (regression) |
| `tests/test_nc16_v5.py` | **ALL PASS** (v5 regression, peak_rss 5.4 GiB) |
| `tests/test_v5_engine_wire.py` | pre-existing FAIL on clean baseline too (`DEFAULT_NC16_PATH` now points to a v6 file, test expects v3; not caused by these changes) |
| `bash scripts/compile_gate_v6_static.sh` | **17/17 ALL_PASS** (hazards=0, spills=0, scf.while=0, `--sanitizer=all` gfx1151); huf_pair w1/w2_rm/w2_zskip confirmed in `nc16_sfc_mxfp4` report, `nc16_tans_e8m0_v5_decode` confirmed in `nc16_tans_v5` report |
| `tests/test_v6_gpu_moe.py --dry-run` | **12/12 PASS** (archive + slabs + LUT plan validated, no gpu) |
| `tests/test_v6_gpu_moe.py` syntax | `ast.parse` OK |
| `bash -n tests/run_v6_sanitizer_gate.sh` | OK |
| `tests/run_v6_sanitizer_1wg.py --dry-run` for all 5 huf_pair/e8m0 kernels | scalar/buffer counts match the C++ dispatch exactly (w1: 4s/9b, w2z: 5s/10b, w2rm: 7s/11b, e8m0: 3s/5b) |
| `bash tests/run_v6_sanitizer_gate.sh --full` (dry-run) | lists 50 kernels + both gpu tests; executes nothing |
| `engine/*.py` `py_compile` | OK |

real-file decode throughput (cpu, single-threaded python+
ctypes codec, for sanity only): SHK2_4W 450-524 MB/s, DWZ-48 225-297 MB/s.
these are CPU reference decode numbers, not GPU throughput.

## 4. known limitations / lossy parts

1. **zskip CPU transpose + full GPU sync per MoE layer.** the zskip kernel
   reads transposed w2 scales `T[sb*768+row] = raw[row*128+sb]`; no GPU
   transpose kernel exists. production currently does
   `nc16_hal_batch_submit_and_wait` -> CPU transpose from host-visible ws
   (96 KiB/expert) -> `nc16_hal_batch_begin` -> zskip dispatches. this is a
   full pipeline flush per MoE layer per token. a GPU transpose kernel (or
   fusing the transpose into the e8m0 w2 scale decode) would eliminate it.
2. **production RM path has only static coverage.** the real v6 file
   exercises tANS zskip (`flags=0xcb`); no real slab uses
   `HUF_PAIR_W2RM`+`SCALES_RAW`, so the RM dispatch path is validated
   statically (geometry gate + compile gate + 1-wg dry-run) but has no
   real-file dynamic parity yet.
3. **no dynamic GPU verification.** every runtime GPU path (huf_pair
   dispatch, e8m0 decode on GPU, combine, probe end-to-end, live inference,
   throughput) remains unverified. the CPU parity proves the data layout and
   scale decode are bit-exact; the GPU kernel correctness is proven only by
   the loom compile gate (hazards=0, spills=0) and the ABI/geometry
   cross-checks, not by execution.
4. **penumbra CRC cross-check skipped for v6.** the v6 marker stores CRC32C,
   the sidecar stores IEEE CRC32; `expected_crc32=0` skips the comparison.
   magic/version/exact-size are still validated.
5. **`test_v5_engine_wire.py` pre-existing failure** (see table above).

## 5. ready-to-run commands (exclusive-GPU window)

all commands assume the sanitizer=all hsaicos from
`scripts/compile_gate_v6_static.sh` are already built in
`runtime/build/kernels/` (they are, from this session's gate run).

```bash
cd /home/q/.local/share/seimei/worktrees/9bae8fff-nemochonk-v6-hufpair-wire

# step 0: confirm exclusive gpu (no other process holds kfd/render/accel)
for p in /proc/[0-9]*; do
  for fd in "$p"/fd/*; do
    t=$(readlink "$fd" 2>/dev/null)
    case "$t" in /dev/kfd|/dev/dri/render*|/dev/accel/*) echo "$p $fd -> $t";; esac
  done
done

# step 1: 1-workgroup sanitizer gate (50 kernels, each in its own process
# under timeout 30; refuses to start if the gpu is busy)
bash tests/run_v6_sanitizer_gate.sh --exec --i-own-the-gpu

# step 2: full live dense parity (SHK2_4W + DWZ-48 vs safetensors)
/home/q/Downloads/bin/python3 tests/test_v6_gpu_dense.py

# step 3: full live MoE parity (HUF_PAIR + E8M0_SC8 + W2V6 vs safetensors)
/home/q/Downloads/bin/python3 tests/test_v6_gpu_moe.py --n-experts 3

# steps 1-3 in one shot (gate first, then both live tests only if gate passes):
bash tests/run_v6_sanitizer_gate.sh --exec --i-own-the-gpu --full

# step 4: 12/12 golden live v6 run (full 72-layer inference)
# <insert the golden live run command used by the sibling gpu worker here>
```

## 6. not exercised

- all GPU kernel execution (huf_pair w1/w2_zskip/w2_rm, e8m0 decode, combine,
  probe end-to-end) — compile-gate + ABI/geometry static proof only
- production RM dispatch path on a real file (no real RM slab exists in the
  v6 model; static coverage only)
- production raw-scales path (`SCALES_RAW` flag; real file uses `SCALES_TANS`)
- live 72-layer inference / end-to-end throughput on GPU
- `.penumbra` sidecar GPU reconstruction (sidecar file validated on CPU:
  exists, 1,134,699,032 B, magic/version/size OK)
- multi-token MoE batched dispatch (probe runs 1 token; production batches
  by subset)
- `test_v5_engine_wire.py` v3 autodetect (pre-existing failure, model upgraded)
