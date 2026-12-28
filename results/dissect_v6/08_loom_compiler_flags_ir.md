# forensic compiler and ir hunt 08: unused hrx-loom 0.3.0 flags, passes, intrinsics and upstream idioms

mission: pure forensics on the `hrx-loom 0.3.0` compiler
(`/home/q/Development/Scratch/loom-0.3/venv/bin/loom-compile` and siblings),
the `upstream/loom-fun-nano/` reference kernels (51 files under
`program/kernel/`), and our `071000c` `kernels/gpu/*.loom` (18 files) +
`kernels/npu/*.loom` (18 files). no rewrites, no repo edits, cpu-only.

## 0. environment and compliance

- scratch: `/tmp/dissect_v6/08/` only. no tracked repo file edited, no
  `git commit`/`git checkout` run. the only repo write is this report.
- every compile ran with `HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""`
  `OMP_NUM_THREADS=1 nice -n 19`, sequentially, one file at a time.
  `/dev/kfd` and `/dev/accel/accel0` never touched.
- peak rss sampled from `/proc/<pid>/status` VmHWM every 0.2 s: max 136 mib
  (mxfp4 gate run), min 2 mib. all far under the 0.6 GiB cap.
- stray procs at end: `ps aux | grep -E "loom-compile|loom-opt|run_capped"`
  = 0. a delegated `explore` subagent (`opscan`) for the full-corpus op diff
  ran ~40 min without returning and was interrupted; the upstream comparison
  in this report was done directly with targeted greps instead.
- two compiler binaries exist and matter:
  - venv 0.3.0: `/home/q/Development/Scratch/loom-0.3/venv/bin/loom-compile`
    (flags.c:521). audited here.
  - loom-main build: `/home/q/Development/Scratch/loom-main/build/loom/src/loom/tools/loom-compile/loom-compile`
    (flags.c:581, `hrx-system` tree). this is what `engine/npu_prefill.py`
    (`LOOM_COMPILE_BIN`) and `tests/test_nc16_v5.py` (`LOOM_TOOLS`) actually
    invoke. npu compiles in production go through this binary, not the venv
    one. only the venv binary was flag-varied here (hard scope).
- primary sources read: `--help` (117 lines), `--help=all` (359 lines),
  `loom-opt --list-passes` (64 passes), sibling `--help` dumps, generated
  target tables under `/home/q/Development/Scratch/loom-0.3/build/loom/src/loom/target/`
  (`target_info_tables.c`, `descriptors/rdna3_5_descriptors.c`,
  `descriptors/rdna3_descriptors.c`, `descriptors/rdna4_descriptors.c`,
  `amd/xdna/aie2p/descriptors/core_descriptors.c`,
  `amd/xdna/aie2p/descriptors/array_descriptors.c`,
  `contracts/instruction_strings.json`, `contracts/dot_lower_rules.c`),
  the `hrx-system` source tree at
  `/home/q/Development/Scratch/loom-0.3/hrx-system/loom/src/loom/`
  (including `target/arch/amdgpu/test/source_low/cache_policy_gfx1151.loom-test`
  and `low_descriptor_immediates.loom-test`), our kernels extracted with
  `git show 071000c:` (36 `.loom` files, 9.4 MB, 146,737 lines), and the 51
  upstream reference kernels.

## 1. headline finding a: `--sanitizer=all` costs 6.9x-12.7x instructions, 13.5x-18x wait full drains, and occupancy

measured on scratch copies of `nc16_sfc_bf16.loom` and `nc16_sfc_mxfp4.loom`,
`--target=amdgpu:gfx1151`, gate invocation vs plain (sanitizer default none),
sequential compiles, reports parsed with a scratch parser
(`parse_report.py`, `diff_reports.py` in `/tmp/dissect_v6/08/`):

| kernel | metric | gate (`--sanitizer=all`) | plain (none) | ratio |
|---|---|---|---|---|
| sfc_bf16 (10 entries) | total instructions | 132,229 | 19,030 | 6.95x |
| sfc_bf16 | total wait_full_drains | 5,904 | 437 | 13.51x |
| sfc_bf16 | total wait_partial | 48 | 118 | plain does more partial, fewer full |
| sfc_bf16 | artifact bytes | 755,784 | 132,904 | 5.69x |
| sfc_mxfp4 (14 entries) | total instructions | 127,863 | 10,062 | 12.71x |
| sfc_mxfp4 | total wait_full_drains | 6,723 | 373 | 18.02x |
| sfc_mxfp4 | total wait_partial | 63 | 148 | plain does more partial, fewer full |

per-entry instruction ratios on bf16 range from 1.5x (`sfc_bf16_zld64_gemv`
5,198 -> 3,462) to 18.2x (`sfc_bf16_shk2_decode` 7,860 -> 433). vgpr counts
drop in plain mode (e.g. `sfc_bf16_bpl_k3_gemv` 91 -> 68, `rans11_decode`
62 -> 44). on mxfp4 the vgpr drop crosses occupancy tiers on 6 of 14
entries: `zld64_w2_rm` 75->100, `rans10_w1` 75->100, `rans10_w2_rm` 75->100,
`bpl_rans2_w1` 75->100, `bpl_rans2_w2_rm` 56->100, `bpl_rans2_w2_zskip`
62->87 (occupancy_percent, compile-report statics, not hardware
measurements). on bf16 occupancy is unchanged (entries are lds- or
max_waves-limited, not register-limited).

why it matters: `scripts/compile_gate_v6_static.sh` (at `071000c`) invokes
`loom-compile <src> --target=amdgpu:gfx1151 --sanitizer=all ...
--output=runtime/build/kernels/<name>.hsaco`, and
`engine/config.py` sets `DEFAULT_HSACO_DIR = REPO_ROOT/runtime/build/kernels`
(the production hsaco dir; `engine/model_engine.py` raises "missing compiled
HSACO ... run loom-compile first"). so the only in-repo builder of the
production hsaco dir builds them with `--sanitizer=all`. if the deployed
hsacos are gate-built, every production kernel carries the assertion
overhead measured above.

caveat, never buried: `runtime/build/kernels/` was EMPTY at audit time, so
which flags the currently deployed hsacos were built with is UNVERIFIED.
prior report `results/dissect_v6/01_shk2_bf16_isa.md` compiled the same bf16
kernel plain and recorded artifact 132,904 B, byte-identical to my plain run,
so at least one prior audit used plain compiles. action: confirm the deployed
hsaco provenance, rebuild production hsacos with `--sanitizer=none` (the
default), keep `--sanitizer=all` for the gate/test path only (tests already
use `loom-run --sanitizer=all` separately), then re-run parity.

## 2. headline finding b: zero matrix hardware usage on gpu; npu sparse mma is already in use

- all 36 of our kernels at `071000c`: zero `wmma`/`swmmac`/`mfma` strings,
  zero `vector.mma`, zero `vector.fragment.*` ops (grep over extracted
  sources). the upstream reference suite uses `vector.mma` 3,502 times and
  `vector.fragment.load/store` 2,576 times across 12 wmma kernels
  (`nc_linear_wmma.loom`, `nc_vision_attn_wmma.loom`, `nc_vis_patch_wmma.loom`,
  `nc_vis_gemm_bf16.loom`, `nc_dsa_attn.loom`, `nc_head_screen_q4.loom`,
  `nc_mtp_head_q1s.loom`, `nc_mtp_warm_fast.loom`, `nc_mtp_warm_kvik.loom`,
  `nc_mtp_warm_kvik_pa.loom`, `nc_vis_qkv_hm_rope.loom`,
  `nc_vis_swiglu_dw.loom`).
- compile-report mixes confirm the lowered reality: `nc16_sfc_bf16.loom`
  matrix=0 mfma=0 wmma=0 swmmac=0 dot=0; `nc16_sfc_mxfp4.loom` same;
  `nc16_k1_dense.loom` (12 entries) matrix=0 wmma=0 dot=0 with
  vector_alu=5,609 scalar_alu=1,001.
- the gfx1151 target table
  (`build/.../target/arch/amdgpu/target_info_tables.c`, gfx1151 block at
  line 1307) declares `.matrix = LOOM_AMDGPU_MATRIX_FEATURE_PROFILE_WMMA_GFX11`
  and wavefront sizes 32|64: the hardware path exists in 0.3.0 and is
  entirely unused by our gpu kernels.
- our gemm-class kernels instead use `vector.dotf` on f32 vectors (1,452
  uses: `vector<4xf32>` 1,009, `vector<16xf32>` 437, `vector<8xf32>` 6).
  f32 has no hardware dot on rdna, so dot=0 in the mixes is correct
  lowering, not a compiler bug. the unused hardware paths for our bf16/f16
  weight data are `v_dot2_f32_bf16` / `v_dot2_f32_f16` (present in the
  rdna3_5 mnemonic catalog; probe-compiled clean under
  `target<amdgpu.rdna3_5.core>`, see section 6) and the source-level
  `vector.mma` + `vector.fragment.load<lhs|rhs>` +
  `vector.fragment.store<result>` idiom (upstream
  `nc_linear_wmma.loom` lines 420-431).
- npu correction (mission hypothesis was wrong here): our npu kernels DO
  use aie2p matrix ops: `mma.bfp16ebs8.m8n8k8` (3,476 uses),
  `mma.bfp16ebs8.sparse.ey` (2,048), `mma.bf16bf16.m8n8k1`. the venv 0.3.0
  compiler compiles `nc16_npu_gemm_bfp16.loom` for
  `--target=amd.xdna.aie2p:amd.xdna.strix_halo.17f0_11` with rc=0,
  status=OK, artifact 325,712 B, mix matrix=32,768 local_memory=38,400.
  sparse bfp16 mma is therefore NOT unused on npu.
- what IS unused on aie2p (catalog vs usage cross-reference, 2,555 core
  mnemonics vs 133 distinct asm mnemonics we actually write): the
  `broadcast` family (5 mnemonics incl. `broadcast_bf16x8_to_bf16x32`),
  `cascade` (52), `stream` (52), `lock` (8), `shuffle` (2), `splat` (4),
  `stack` (494), the second sparse mma variant
  (`matrix_multiply_bfp16ebs8_sparse_ex_qey`; we use the `ey` form which
  maps to the `ey_qex` catalog entry), the integer mma shapes
  (`s8s8`/`s8u8`/`u8s8`/`u8u8` `m8n8k8`), and the fused
  `matrix_add_accumulate` / `matrix_add_subtract_product` /
  `matrix_negative_multiply` / `matrix_subtract_product` families (all
  `_configured`). array-level `sender`/`receiver`/`partition_*`/`worker*`
  ops (14 array mnemonics) are also unused; we use `pipeline.strand` (2,386),
  `channel.acquire/bind/reserve/release/publish/copy` and
  `kernel.async.copy` (2,920) / `kernel.async.group` (2,289) /
  `kernel.async.token` (5,840) / `kernel.async.wait` (763) plus
  `vlda/vldb.fill.512(.empty)` fifo fills and `.pop(.buffered64)` fifo pops,
  so async dma with tokens is already in use; no separate `dma` mnemonics
  exist in the aie2p core catalog. `emit/program_broadcast.c` is about
  broadcasting identical program code slices to workers at load time, not
  data broadcast during execution.

## 3. headline finding c: 58 rdna3.5-native scalar float mnemonics are gated behind descriptor set choice

- the rdna3_5 core descriptor set (gfx1151 native) exposes 884 mnemonics vs
  826 on rdna3; the 58 extra are all native scalar float ops: `s_add_f16/f32`,
  `s_sub_f16/f32`, `s_mul_f16/f32`, `s_fmac_f16/f32`, `s_fmaak_f32`,
  `s_fmamk_f32`, `s_min/s_max_f16/f32`, `s_ceil/s_floor/s_trunc/s_rndne_f16/f32`,
  `s_cvt_*` (f16/f32/i32/u32 forms), `s_cmp_*` (18 compare forms).
  descriptor set flags `NATIVE_SCALAR_FLOAT_ARITHMETIC`,
  `NATIVE_SCALAR_FLOAT_CONVERSION`, `NATIVE_SCALAR_FLOAT_COMPARE` are present
  on `amdgpu.rdna3_5.core` and absent on `amdgpu.gfx11.generic.core`
  (`target_info_tables.c` descriptor set blocks, rdna3_5 at line 185 vs
  gfx11 generic at line 80). the flag gates whether scalar float results may
  stay in sgprs (`lower/source_value_vgpr.c` around line 528:
  `... ? LOOM_AMDGPU_SCALAR_FLOAT_RESULT_FOLLOWS_OPERANDS : ..._REQUIRES_VGPR`).
- probe compiles (real, cpu-only, scratch copies of `nc16_abliterate.loom`):
  a `low.func.def` wrapper using `s_fmac_f32` with
  `target<amdgpu.rdna3_5.core>` tied to a `amdgpu.target<gfx1151>` bundle
  compiles clean (rc=0, no diagnostics). the identical wrapper with
  `target<amdgpu.gfx11.generic.core>` fails at parse:
  `error [PARSE/034]: invalid low asm syntax: unknown low asm mnemonic`.
  exact syntax confirmed against upstream test
  `test/source_low/low_descriptor_immediates.loom-test` lines 157-165.
- our kernels author 170 low wrappers against `amdgpu.gfx11.generic.core`
  and only 49 against `amdgpu.rdna3_5.core` (grep of `target<...>`
  annotations over all 36 kernels), and none of the 49 uses scalar float
  ops (they are all integer/bit ops: `v_bfi_b32`, `v_alignbit_b32`,
  `v_bfe_u32_offset_width_inline`, ...). the entire scalar float isa is
  therefore unreachable in our current sources.
- measured counterpoint (honest negative result): retargeting the bundle
  record `amdgpu.target<gfx11-generic>` -> `amdgpu.target<gfx1151>` on
  `nc16_abliterate.loom` produced a byte-identical compile report (same mix,
  same registers, same 9,184 B artifact). the bundle record alone changes
  nothing. and all source-level `scalar.fmaf` in that kernel still lower to
  vector forms (IR dump after `source-to-low`: 36 `v_add_f32`, 6 `v_fma_f32`,
  2 `v_fma_f32_neg_a`, 1 `v_fmas_f32`, 5 `v_mul_f32`, 0 `s_*_f32`) because
  the values are lane-varying. the scalar float ops are reachable today only
  via hand-authored rdna3_5.core wrappers on provably-uniform (sgpr) values.

## 4. flag inventory: what 0.3.0 supports vs what our scripts use

supported (from `--help` + `--help=all`; `--help-hidden` does NOT exist,
rc=1 `flag 'help-hidden' not recognized`):

- compile flags: `--format`, `--target`, `--root`, `--exclude-root`,
  `--pipeline` (`default` | `none` | `@symbol` | comma-separated pass list),
  `--sanitizer` (`none` | `all` | `|`-separated access/value/operation set),
  `--sanitizer-reporting` (`default` | `trap` | `report-only`), `--config`,
  `--config-file`, `--output`, `--compile-report` (`summary` | `details` |
  `text-summary` | `text-details`), `--compile-report-output`,
  `--artifact-manifest` (`summary` | `details` | `analysis`),
  `--emit-artifact-manifest`, `--source-prefix-map`, `--flagfile`,
  `--dump-ir-before/--dump-ir-after[=<pass>]`, `--dump-ir-before-all`,
  `--dump-ir-after-all`, `--dump-ir-format` (`text` | `jsonl`),
  `--dump-ir-output`, plus runtime flags (`--task_*`, `--vulkan_*`,
  `--device_profiling_*`, `--device`, `--parameters`, `--list_devices`).
- formats: `amdgpu-hsaco`, `spirv`, `vm`, `xdna`, `x86-elf`,
  `x86-elf-shared`, `x86-hal`. target families: `amdgpu`, `spirv`, `vm`,
  `amd.xdna.aie2p`, `x86`.
- valid amdgpu selectors (from `target_info_tables.c`): `gfx10-1-generic`,
  `gfx10-3-generic`, `gfx1010`..`gfx1036`, `gfx11-generic`, `gfx1100`..`gfx1103`,
  `gfx1150`, `gfx1151`, `gfx1152`, `gfx1153`, `gfx1170`..`gfx1172`,
  `gfx12-5-generic`, `gfx12-generic`, `gfx1200`, `gfx1201`, `gfx1250`,
  `gfx1250-strict`, `gfx1251`, `gfx1310`, `gfx9-4-generic`, `gfx9-generic`,
  `gfx900`..`gfx908` (truncated list; full table in the file). a bogus
  selector is rejected (`AMDGPU target 'bogus123' is not supported`) without
  printing the valid list.

used by our build scripts:

- `scripts/compile_gate_v6_static.sh` (at `071000c`): only `--target`,
  `--sanitizer=all`, `--compile-report=text-summary`,
  `--compile-report-output`, `--dump-ir-before=scf-to-cfg`,
  `--dump-ir-output`, `--output`.
- npu path (`engine/npu_prefill.py`, loom-main binary): only `--target`
  (`amd.xdna.aie2p:amd.xdna.strix_halo.17f0_11`), `--output`,
  `--compile-report=summary`, `--compile-report-output`.

unused flags, with probed behavior:

- `--pipeline=none`: fails on our kernels with
  `FAILED_PRECONDITION ... error [TARGET/011]: module contains no function
  with a target record compatible with target pipeline 'AMDGPU HAL-native'`.
  it skips target-record matching, so it is not a perf knob for us.
- `--compile-report=text-details`: 906 lines vs 78 for `text-summary` on the
  same kernel; adds `target_capability_rows count=21`, `pressure_rows`,
  `wait_counter_rows` and per-entry planning detail. unused by our scripts
  (they grep `text-summary`).
- `--artifact-manifest=analysis`: emits a json sidecar with
  `code_object_target` (`amdgcn-amd-amdhsa--gfx1151`),
  `default_pointer_bitwidth=64`, `index_bitwidth=32`, `offset_bitwidth=64`,
  `max_workgroup_size {x:1024,y:1024,z:1024}`, `max_flat_workgroup_size=1024`,
  `max_workgroup_storage_bytes=65536`, subgroup data. unused.
- `--sanitizer-reporting=trap`: accepted with `--sanitizer=all` (rc=0); a
  bogus `--sanitizer=bogus` token is rejected
  (`INVALID_ARGUMENT; --sanitizer has unknown token 'bogus'`). unused.
- `--dump-ir-after-all --dump-ir-format=jsonl --dump-ir-output=dir/`:
  writes `trace.jsonl` (one event per pass boundary: pass name, pipeline,
  stage, status, `ir_path`) plus `ir/*.loom` snapshots. this is how the real
  pipeline in section 5 was captured. cost warning: on `nc16_sfc_bf16.loom`
  it produced 829 events and 707 MB of ir snapshots (deleted after extracting
  the trace; `trace.jsonl` alone is small). our scripts use only
  `--dump-ir-before=scf-to-cfg`.
- `--config` / `--config-file` / `--root` / `--exclude-root` / `--format` /
  `--source-prefix-map` / `--flagfile`: help-text only, no compile exercises
  (current kernels reference no `config.decl` symbols and have one
  homogeneous entry category per file, so none are needed). not exercised.

## 5. pass inventory: 64 registered, 41 run in the default amdgpu pipeline, 23 never run

method: `loom-opt --list-passes` (64 passes) vs pass events captured from
successful `loom-compile` runs via `--dump-ir-after-all --dump-ir-format=jsonl`
on `nc16_abliterate.loom` (55 events) and `nc16_sfc_bf16.loom` (829 events,
plain compile). both kernels run the same 41 distinct passes and never run
the same 23. default pipeline name `__loomc_target_pipeline`, stage
`prepared-low`. a `loom-opt --pipeline=default --pass-report=json` run was
also captured but aborted early (AMDGPU/025 HAL ABI error, loom-opt does not
do full target specialization), so its never-run list was discarded as
contaminated.

never run on amdgpu compiles, with likely reason:

- `aie2p-lower-pipeline`, `aie2p-realize-configuration-kernel`,
  `aie2p-realize-kernel`: npu-only passes.
- `x86-materialize-hal-kernel`: x86-only.
- `sanitizer-insert-assertions`, `sanitizer-insert-race-observations`: only
  with `--sanitizer` non-none; our traces were plain compiles. inferred from
  pass names, not directly traced on a gate run (partially verified).
- `amdgpu-materialize-hal-buffer-descriptors`: runs only when buffer
  descriptor pseudos exist; every mix we produced shows `buffer_load=0`
  `buffer_store=0`, consistent with never triggered.
- `low-materialize-allocation`, `verify-low`, `kernel-synchronization-legality`,
  `ownership-lifetime`: conditional/verification passes not triggered by our
  kernels (allocation clearly happens inside other passes since reports show
  `assignments>0`).
- `branch-fusion`, `loop-fusion`, `dce`, `location-dce`,
  `decompose-cfg-layout-transports`, `decompose-view-boundaries`,
  `stage-loop-carried-fragments`, `strip-hints`, `vector-memory-footprint`,
  `vector-memory-to-scalar`, `vector-reduce-axes-to-scalar`, `vector-to-scalar`:
  registered but absent from the default pipeline. some are conditional on IR
  shapes our kernels may not produce, but `loop-fusion`, `branch-fusion` and
  `dce` are general optimizations simply not scheduled by default.

notable oddities: `x86-materialize-hal-query` DOES run inside the amdgpu
pipeline (module-level query materialization; harmless but surprising), and
`sanitizer-materialize-assertions` runs even in plain mode (no-op when
sanitizer is none).

extension mechanism: `--pipeline` accepts `@symbol` (module-local
`pass.pipeline`) or a comma-separated pass list, but it REPLACES the default
pipeline; no append mode exists in the help or in probes. a kernel author can
embed a `pass.pipeline` symbol in the `.loom` source. not exercised with a
real custom pipeline compile (a full lowering list would be required;
`--pipeline=none` already fails TARGET/011).

## 6. cache hints, memory ops, waits and scheduling on gfx1151

cache policies (primary source:
`test/source_low/cache_policy_gfx1151.loom-test`):

- source-level advisory cache policies exist:
  `vector.load %v[%i] {cache_scope = system, cache_temporal = bypass}` and
  `view.store ... {cache_scope = device, cache_temporal = non_temporal_writeback}`.
  on gfx1151 (encoding `gfx11_glc_slc_dlc`) they are DROPPED with remark
  `BACKEND/040 "dropped cache policy '...'" "decision 'memory_cache_policy.unsupported'"`.
  adding `cache_scope`/`cache_temporal` to our gpu kernels would do nothing
  on gfx1151.
- low-level attribute bits DO work:
  `global_load_dword_vaddr<atomic> %21 {offset = 4, glc = 1}` (from
  `low_memory_observations.loom-test`). our kernels already use `slc = 1` /
  `dlc = 1` (`nc16_dense_w2_zskip.loom` lines 107-109, `nc16_k1_dense.loom`
  line 90) but `glc = 1` appears nowhere (grep over all 36 kernels). glc is
  the unused cache bit.
- buffer resource cache swizzle is `NONE` on rdna3_5 and gfx11 generic;
  swizzle encodings exist only on cdna4 (stride14) and rdna4 (base57
  record). the mission's "swz" hypothesis is answered: not available on
  gfx1151.
- the `buffer_*` family (51 mnemonics in the rdna3_5 catalog:
  buffer_load/store/atomic with cache policy bits) has ZERO use in our
  sources AND `buffer_load=0 buffer_store=0` in every compile-report mix
  produced (sfc_bf16, sfc_mxfp4, k1_dense, abliterate). all our global
  traffic lowers to `global_load_*_saddr` / `global_store_*` forms. the
  `flat_*` family (46 mnemonics) is also zero hand-written use. whether
  buffer forms beat global saddr forms on gfx1151 is unmeasured (needs gpu).
- npu `cache_scope`/`cache_temporal`: our npu kernels use them heavily
  (113 to 1,026 per file). whether aie2p encodes or drops them was NOT
  verified (production npu compiles go through the loom-main binary; their
  reports were not diffed). not exercised.

waits and scheduling (the vmcnt(0) drain hunt):

- rdna3_5 catalog wait/scheduling mnemonics: `s_barrier`, `s_delay_alu`,
  `s_waitcnt`, `s_waitcnt_depctr`, `s_waitcnt_vscnt`. our gpu kernels
  hand-write `s_waitcnt` (3 uses), `s_waitcnt_vscnt` (2), and ZERO
  `s_waitcnt_depctr`, ZERO `s_delay_alu`, ZERO `s_barrier` (barriers come
  from `kernel.barrier` source ops).
- `s_waitcnt_depctr` is the rdna3.5 fine-grained dependency-counter wait.
  the gfx1151 target table scheduling flags include
  `VALU_TRANS_USE_DEPCTR`, `VALU_MASK_WRITE_DEPCTR`, `DELAY_ALU`,
  `VMEM_RESULT_WRITES_IN_ORDER`, `FLAT_COUNTERS_IN_ORDER`.
- the compiler plans waits itself (`planning/wait_plan.c`): full drains are
  forced for the SMEM counter (line 1466:
  `is_full_drain = counter_id == LOOM_AMDGPU_WAIT_COUNTER_SMEM`) and where
  facts are missing; partial waits show up as `wait_partial` in reports.
- measured `wait_full_drains` per entry (plain compiles): bf16 16-98 per
  entry (total 437), mxfp4 3-60 (total 373). these are compiler-planned
  full-drain waits. no compiler flag exposes wait planning (checked
  `--help=all` and `wait_plan.c` inputs). reducing them is an IR-level job:
  better facts (`index.assume` range facts and `buffer.assume.noalias`,
  which we already use heavily: 3,589 `index.assume` in gpu kernels;
  `buffer.assume.noalias` present in abliterate) or hand-authored
  `s_waitcnt_depctr` wrappers in latency-critical loops, plus avoiding
  scalar-memory loads inside those loops (smem waits are forced full drains).

other mission hypotheses answered from primary sources:

- `amdgpu.sched_barrier`: does NOT exist anywhere in the 0.3.0 source tree
  (grep over `loom/src`). not supported.
- `kernel.launch.config`: EXISTS and is used by us (e.g. 11 uses in
  `nc16_decode_ops.loom`, 10 in `nc16_k1_moe_mix.loom`) and by upstream.
  backed by `loom/analysis/kernel_launch_config.c`.
- `assume.aligned` / `assume.noalias`: `buffer.assume.noalias` is used by us
  (`nc16_abliterate.loom` line 31); `index.assume` with `ge/lt/range` facts
  is used 3,589 times in gpu kernels. no separate `assume.aligned` op found
  in sources or kernels.
- `ds_bpermute` / `dpp16` / `subgroup.shuffle`: we USE them more than
  upstream reference kernels do in raw asm form: `dpp16` (16), `dpp_ctrl`
  (16), `dpp_quad` (2), `ds_bpermute` (3), `ds_bpermute64` (1),
  `ds_bpermute_b32` (4), `ds_bpermute_raw` (2) in our gpu kernels; upstream
  program/kernel raw-asm grep for the same patterns is empty (upstream does
  shuffles via source-level ops). `v_perm_b32` (8) and
  `v_permlanex16_b32` (4) also used by us. `v_alignbit_b32` (13) used.
- `v_dot2_f32_bf16`: in the rdna3_5 catalog and probe-compiled clean as a
  hand wrapper under `target<amdgpu.rdna3_5.core>`; zero use in our sources.
  the compiler also has dot2f lowering rules
  (`contracts/dot_lower_rules.c`: `amdgpu.dot2f.bf16_descriptor`,
  `amdgpu.dot2f.f16_descriptor`, `amdgpu.bf16_dot2f_fallback`), but our
  `vector.dotf` uses are all f32-typed so they cannot trigger them.

## 7. compiler-induced pessimizations checked (mission item 4)

- sanitizer-induced inflation (section 1) is the dominant measured
  pessimization and it is flag-induced, not IR-pattern-induced.
- descriptor-set-induced pessimization (section 3): authoring low wrappers
  against `amdgpu.gfx11.generic.core` parse-rejects the 58 rdna3.5 scalar
  float mnemonics, and source-level uniform float math still lowers to v_
  forms in the sampled kernel (0 `s_*_f32` in the post-`source-to-low` IR
  dump). real, measured, but only exploitable for provably-uniform values.
- 64-bit vs 32-bit addressing: manifest shows
  `default_pointer_bitwidth=64 index_bitwidth=32 offset_bitwidth=64` for
  gfx1151; no `memory_read_unknown_width` or offset-wrap pathology appears
  in any report produced. sampled only, not exhaustively proven absent.
- `scf.if` predication vs branch: branch counts inflate under sanitizer
  (6,254 gate vs 709 plain on sfc_bf16) but no predication pathology was
  found in the samples checked. not exhaustively exercised.
- `vector<4xf32>` VGPR fragmentation: our dotf vectors are `vector<4xf32>`
  (1,009 uses); final vgpr counts 40-91 across entries with `spills=0`
  everywhere; no fragmentation failure observed, no direct padding
  measurement taken. partially exercised.
- `view.load` vs `buffer.load` extra waits: all our view traffic lowers to
  `global_load_*_saddr`; there is no buffer.load path in our kernels to
  compare against. the visible wait cost is the `wait_full_drains` totals in
  section 6.

## 8. ranked playbook (copy-pasteable, ordered by expected impact)

1. rebuild production hsacos with `--sanitizer=none` (drop `--sanitizer=all`
   from the production compile path; keep it for gate/test only). measured:
   6.95x fewer instructions (bf16), 12.71x (mxfp4), 13.51x-18.02x fewer
   wait_full_drains, occupancy gains on 6/14 mxfp4 entries (compile-report
   statics). verify with `loom-compile-report diff` and re-run parity tests.
   caveat: confirm deployed hsaco provenance first (dir was empty at audit
   time).
2. for gemm-class gpu kernels (`nc16_k1_dense`, `nc16_k1_moe_mix`,
   `nc16_lm_head_cs`, `nc16_penumbra_lmhead`, `nc16_tans_*`, moe), evaluate
   the upstream wmma idiom:
   `vector.fragment.load<lhs> %stage_v[%frow, %k0] shape [%c16, %c16] : view<64x72xf16> -> vector<16xf16>`
   then `%h0 = vector.mma %l0, %r00, %a0 : vector<16xf16>, vector<16xf16>, vector<8xf32>`
   then `vector.fragment.store<result> %frag, %out_v[%r, %c] shape [%c16, %c16]`
   (upstream `nc_linear_wmma.loom` lines 420-431; 3,502 `vector.mma` uses
   upstream vs 0 ours). gfx1151 declares `WMMA_GFX11`. success metric:
   `matrix>0` in the compile-report mix. unmeasured on hardware (cpu-only
   rule).
3. for bf16/f16 dot products currently written as `vector.dotf` on f32
   vectors (1,452 uses), evaluate `v_dot2_f32_bf16` / `v_dot2_f32_f16` via
   hand-authored low wrappers with `target<amdgpu.rdna3_5.core>` on a
   gfx1151 bundle (probe-compiled clean), or source-level dotf on
   `vector<2xbf16>` / `vector<2xf16>` if the dot2f lowering rules accept
   them. unmeasured on hardware.
4. author any new uniform-float helper as a low wrapper with
   `target<amdgpu.rdna3_5.core>` (not `gfx11.generic.core`) to unlock the 58
   native scalar float mnemonics (`s_fmac_f32` etc.). probe-verified
   acceptance/rejection. benefit applies only to provably-uniform (sgpr)
   values; lane-varying math correctly stays on v_ ops (measured).
5. add `glc = 1` low-level attribute bits where streaming loads should
   bypass l1 (we use `slc`/`dlc` already; `glc` is unused). do NOT use
   source-level `cache_scope`/`cache_temporal` on gfx1151: they are dropped
   with BACKEND/040.
6. evaluate `buffer_load`/`buffer_store` forms (51-mnemonic family, zero
   use) for weight streaming; they carry the gfx11 glc/slc/dlc encoding
   natively. unmeasured vs `global_*_saddr`.
7. in latency-critical decode loops, evaluate hand-authored
   `s_waitcnt_depctr` wrappers (rdna3_5 core) instead of full vmcnt(0)
   drains; avoid scalar-memory loads inside those loops (smem counter waits
   are forced full drains, `wait_plan.c:1466`). no flag-level knob exists.
8. adopt `--compile-report=text-details` (906 lines vs 78) and
   `--artifact-manifest=analysis` in the gate script for richer per-entry
   data (`target_capability_rows=21`, `pressure_rows`, `wait_counter_rows`)
   instead of grep-parsing `text-summary`.
9. optional: embed a module-local `pass.pipeline` (`@symbol`) to add
   `loop-fusion` / `branch-fusion` / `dce`, which are registered but absent
   from the default pipeline. not exercised; `--pipeline` replaces the
   default wholesale (`--pipeline=none` probe fails TARGET/011), so this
   needs a full lowering list and care.

## 9. verification list (everything below was actually run; cpu-only, nice 19, omp 1, sequential)

- `loom-compile --help` rc=0 (117 lines); `--help=all` rc=0 (359 lines);
  `--help-hidden` rc=1 (not supported); `--agents_md` rc=0.
- `loom-opt --list-passes` (64 passes); sibling `--help` dumps for
  `loom-opt`, `loom-compile-report`, `loom-check`, `loom-lint`, `loom-link`.
- compiles on scratch copies (rc=0 unless noted; peak rss in parentheses):
  - `nc16_sfc_bf16.loom`: gate (`--sanitizer=all`) rc=0 (121 mib); plain
    rc=0 (46 mib); `--pipeline=none` rc=1 TARGET/011; `--dump-ir-after-all
    --dump-ir-format=jsonl` rc=0 (43 mib, 829 events, 707 MB snapshots
    deleted after trace extraction).
  - `nc16_sfc_mxfp4.loom`: gate rc=0 (136 mib); plain rc=0 (34 mib).
  - `nc16_k1_dense.loom` plain rc=0 (25 mib; mix matrix=0 wmma=0 dot=0).
  - `nc16_abliterate.loom`: plain rc=0; gfx1151-record variant rc=0
    (byte-identical report); `text-details` + `artifact-manifest=analysis`
    rc=0; `--sanitizer=all --sanitizer-reporting=trap` rc=0;
    `s_fmac_f32` wrapper under rdna3_5.core rc=0; same wrapper under
    gfx11.generic.core rejected PARSE/034; `v_dot2_f32_bf16` wrapper under
    rdna3_5.core rc=0; bogus `--sanitizer=bogus` rejected INVALID_ARGUMENT;
    bogus `--target=amdgpu:bogus123` rejected INVALID_ARGUMENT.
  - `nc16_npu_gemm_bfp16.loom` with the venv compiler
    `--target=amd.xdna.aie2p:amd.xdna.strix_halo.17f0_11` rc=0 status=OK
    (artifact 325,712 B, mix matrix=32,768).
- source/table reads: `target_info_tables.c` (gfx1151 block, descriptor set
  blocks, selector list), rdna3_5/rdna3/rdna4 mnemonic catalogs
  (884/826/975), aie2p core catalog (2,555) and array catalog (14),
  `cache_policy_gfx1151.loom-test`, `low_descriptor_immediates.loom-test`,
  `low_memory_observations.loom-test`, `wait_plan.c`, `memory.h`,
  `kernel_launch_config.c`, `program_broadcast.c`, `source_value_vgpr.c`,
  `dot_lower_rules.c`.
- kernel corpus greps: ours (36 files at `071000c` via `git show`, 9.4 MB)
  vs upstream `program/kernel` (51 files): `target<...>` annotations,
  `vector.mma`/`vector.fragment`, `wmma`, `vector.dotf` types, buffer/flat
  families, dpp/bpermute/shuffle, cache attrs, `kernel.launch.config`,
  npu asm mnemonic inventory (133 distinct), aie2p catalog-vs-usage
  cross-reference.
- aggregate numbers recomputed from parsed tsvs with a script (not mental
  math): bf16 132,229 vs 19,030 instructions, 5,904 vs 437 wait_full_drains;
  mxfp4 127,863 vs 10,062 instructions, 6,723 vs 373 wait_full_drains.
- stray procs: `ps aux | grep -E "loom-compile|loom-opt|run_capped"` = 0 at
  end. explore subagent `opscan` interrupted after ~40 min without a result.

## 10. not exercised / unverified

- no gpu or npu hardware touched (hard rule): every occupancy/throughput
  consequence above is a compile-report static, not a measurement. no MB/s
  or tracks/s numbers exist in this audit.
- which flags the currently deployed production hsacos were built with
  (`runtime/build/kernels` empty at audit time).
- npu compiles through the loom-main binary (`engine/npu_prefill.py`) were
  not flag-varied; only the venv 0.3.0 binary was exercised, on one npu
  kernel.
- aie2p handling of our npu kernels' `cache_scope`/`cache_temporal`
  attributes (113-1,026 uses per file) not verified.
- `--config` / `--config-file` / `--root` / `--exclude-root` / `--format` /
  `--source-prefix-map` / `--flagfile`: help-text only.
- custom `--pipeline=@symbol` or comma-list compiles: not run.
- `sanitizer-insert-*` passes on a gate (`--sanitizer=all`) trace: inferred
  from pass names, not directly traced.
- `loop-fusion` / `branch-fusion` benefit: registered-but-not-run status
  verified; actual win unmeasured.
- full-corpus upstream-vs-ours per-op diff via the delegated subagent:
  subagent interrupted without result; comparison done via targeted greps
  only, not an exhaustive diff of all 82 upstream `.loom` files.
- `vector<4xf32>` vgpr fragmentation and `scf.if` predication pathologies:
  sampled only.
- gfx1150/gfx1152/gfx1153 and other valid selectors: listed from the target
  table, not compile-tested (our hardware is gfx1151).
