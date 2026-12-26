# minimal production core cutlist (v6) — phase-1 class-c dead-file purge

repo: `nemochonk-16g` @ `cae5edf` (base) → `feat/v6-dead-purge` (this commit), worktree `5ab1b3b5-nemochonk-v6-dead-purge`.

purpose: execute the safe, zero-conflict **class-c dead-file purge** defined in the original audit (`aaf4d53:docs/MINIMAL_CORE_CUTLIST.md`) on top of `cae5edf` (`feat/v6-unified-flight`). every candidate deletion was cross-checked with `git grep` across `runtime/`, `engine/`, `serve/`, `packer/`, `scripts/`, `tests/`, `tools/`, `include/`, `docs/` to ensure zero live `v6`/npu/`tlwu`/serve/profiler references are broken.

## before → after metrics (git-tracked files)

| dir | before files | after files | delta | before lines | after lines | delta | before MB | after MB | delta MB |
|-----|-------------|-------------|-------|--------------|-------------|-------|-----------|----------|----------|
| `kernels/` | 64 | 45 | -19 | 183,610 | 148,152 | -35,458 | 11.24 | 8.89 | -2.35 |
| `scripts/` | 34 | 12 | -22 | 23,516 | 8,063 | -15,453 | 1.00 | 0.33 | -0.67 |
| `tests/` | 94 | 45 | -49 | 53,929 | 27,907 | -26,022 | 2.31 | 1.18 | -1.13 |
| `results/` | 120 | 30 | -90 | 54,512 | 10,420 | -44,092 | 15.90 | 1.99 | -13.90 |
| **total** | **312** | **132** | **-180** | **315,567** | **194,542** | **-121,025** | **30.45** | **12.39** | **-18.06** |

## what was purged (180 files)

### `kernels/` (19 files, -35,458 lines)

- `kernels/gpu/bench_tans_kernels.py` — one-off tans benchmark, zero refs
- `kernels/npu/gen_4k_{aux_fused,dense_sparse,hcwr_pair,mxfp4_dense,mxfp4_sparse,w2_2pass_fast,w2_hcwr_fuse}.py` — 7 stage-2/4k exploratory generators, zero live callers
- `kernels/npu/gen_dflash2_npu.py` — pruned tensorfold generator (wrong drafter for tlwu)
- `kernels/npu/gen_dflash_npu.py` — old 136.45m stack generator
- `kernels/npu/gen_dsa_fast.py` — exploratory dsa generator
- `kernels/npu/gen_gdp_fast{24,32}.py` — exploratory gdp generators
- `kernels/npu/gen_tans_decode.py` — obsolete tans decode generator
- `kernels/npu/nc16_npu_dflash_draft.loom` — dflash draft kernel (superseded)
- `kernels/npu/nc16_npu_mxfp4_fused_w1_m{256,512,1024}.loom` — shootout artifacts
- `kernels/npu/nc16_npu_w2_2pass_compact_m1024_n768.loom` — unreferenced generated kernel

### `scripts/` (22 files, -15,453 lines)

- `scripts/audit_nemochonk_r3.py` — old r3 audit
- `scripts/bench_{gdp_micro,npu_100tf_mxfp4,npu_4k_fuse,npu_gemm_variants,radix_prefill_floor,spec_beyond_suffix}.py` — obsolete v1-v4 benchmarks
- `scripts/bf16_shift_k2_codec.c`, `scripts/cache_frontier_sim.c` — old codec/sim
- `scripts/compile_gate.sh` — superseded by `compile_gate_v6_static.sh` (hardcoded another worktree)
- `scripts/gen_verify_k_rb2.py` — one-off generator (generated code already checked in)
- `scripts/measure_w2_activation_sparsity.py` — one-off probe
- `scripts/nc16_v4_codec.c`, `scripts/nc16_v5_mxfp4_codec.c` — actual obsolete v4/v5 codec implementations
- `scripts/probe_{exact_dsa_prune,floor_v2,frontier_spec,frontier_synth}.py` — dead one-off probes
- `scripts/ready_first_router_probe.py` — dead probe
- `scripts/research_ssd_floor.py` — research script
- `scripts/topic_horizon_run.sh` — research runner
- `scripts/verify_npu_xl_kernels.py` — old npu verification

### `tests/` (49 files, -26,022 lines)

- `tests/audit_v6_dwz48_file_bit_exact.py` — one-off audit
- `tests/bench_{decode_72l,hopt_replay,k1_megakernels,live_minimal,nvme_specprefetch,spec2026}.py/.cc` — old benchmarks
- `tests/live_{verify_k_tokblk,vk_tokblk_bench}.py` — old live probes
- `tests/probe_{ram,v6_dwz48_gpu_error_map,vk_submits}.py` — dead probes
- `tests/tap_capture_smoke.py` — old tap capture
- `tests/test_{abliterate_pipeline,belady_hacks,dflash2_prune,dsa_live_wire,dsa_prune_dmabuf,e2e_engine,e2e_real_weights,flight_soak,gdp_tree_wy,hyper_decode_kernels,nc16_packer,nc16_v4,npu_100tf_mxfp4,npu_4k_fuse,npu_gdp_dsa,npu_gpu_handoff_live,npu_prefill_live,npu_prefill_stream,npu_sparse,pearl_dflash,shannon_fast_codec,shannon_fast_gpu,spec2026,swarm_batch_sched,tans_kernels,topic_horizon,v5_engine_wire,verify_k_kernels}.py/.cc` — dead v1-v4 legacy unit tests
- `tests/topic_horizon_{build_traces,capture,corpus,train}.py` — research scripts
- `tests/vk_probe.py`, `tests/wmma_verify_parity.py` — dead probes

note: `runtime/CMakeLists.txt` references many of these `.cc` test files via `if(EXISTS)` guards, so deletion is build-safe (the guard simply skips missing files). `runtime/CMakeLists.txt` itself was not modified (zero-conflict boundary with #1062).

### `results/` (90 files, -44,092 lines, -13.90 MB)

- all `V6_*_REPORT.md` bring-up/debug reports (`V6_1CB_GOLDEN_REPORT.md`, `V6_GOLDEN_LIVE_REPORT.md`, `V6_GPU_XPOSE_REPORT.md`, `V6_HUFPAIR_FIX_REPORT.md`, `V6_HUFPAIR_WIRE_REPORT.md`, `V6_NEON_22MS_REPORT.md`)
- all `GPU_*_REPORT.md`, `NPU_*_REPORT.md` exploratory reports
- `KILL_BUILD_KSPLIT_REPORT.md` + `kill_build_ksplit_logs/*` (9 files)
- `belady_hacks_logs/*` (6 files), `live_soak_logs/*` (6 files), `rowblock_k1_logs/*` (4 files)
- `loom_compile_{deploy_r2,gate_rowblock,gate_v6_dwz48_fix}.log` (regenerable)
- `dense_w2_zskip_{compile_report,disassembly_dwz48}.txt` (generated disassembly)
- `k1_60_r3_disassembly.md`, `verify_k_r2.log`, `decode_ssd_overlap_anchor_rerun.log`
- `e2e_gpu_*.json` (3), `npu_*_live.json` (7), `ready_first_moe_bench_run{1,2,3}.log`
- `router_probe_metrics.json`, `radix_prefill_floor_live.json`, `tlwu_eval_al_r2.log`
- `tap_smoke.npz`, `taps/*.npz` (4, v5 captures)
- `topic_horizon/*` (9 files), `ssd_floor_research.md`, `floor_v2_frontier.md`
- `algo_papers_playbook.md`, `DRAFT_MINMAX_REPORT.md`, `FLIGHT_UNIFIED_LIVE_REPORT.md`, `FLIGHT_UNIFY_CPU_REPORT.md`
- `HOPT_CACHE_N4_RESULTS.md`, `SERVE_UNIFY_PLAN.md`, `SHANNON_FAST_CODEC_SHOOTOUT.md`, `TOPIC_HORIZON_CACHE_REPORT.md`, `V5_TLWU_LIVE_AB_REPORT.md`

## what was kept (borderline files intentionally retained for review)

- **`kernels/gpu/nc16_dsa_decode.loom`** — task mentioned `#1053` proved 0 host refs, but `git grep` at `cae5edf` shows live refs in `engine/model_engine.py` (line 2810: `self.kernels["nc16_dsa_decode"]`). kept to avoid breaking the engine.
- **`kernels/gpu/nc16_abliterate.loom`** — referenced by `engine/model_engine.py`.
- **`kernels/gpu/nc16_dsa_exact_prune.loom`** — referenced by `runtime/dsa_exact_prune.h`.
- **`kernels/gpu/nc16_gdp_decode.loom`** — referenced by kept test `tests/bench_verify_k_72l.py`.
- **`kernels/gpu/tans_ref.py`** — referenced by `packer/tans_codec.c`, `packer/tans_codec.h`, `runtime/nc16_decode_step.cc`.
- **`kernels/npu/gen_npu_kernels.py`** — shared helpers imported by kept generators.
- **`kernels/npu/nc16_npu_dense_bfp16.loom`**, **`nc16_npu_sparse_w2.loom`**, **`nc16_npu_tans_decode.loom`** — referenced by `engine/npu_prefill.py`.
- **`scripts/compile_gate.sh`** — kept initially due to ref from `scripts/compile_deploy.sh` (comment-only), then deleted after verifying the ref is comment-only.
- **`scripts/gen_verify_k_rb2.py`** — referenced by `kernels/gpu/nc16_verify_k.loom` in "generated by" comments; deleted after confirming the generated code is already checked in.
- **`tests/test_shannon_fast_gpu.py`** — referenced by `runtime/nc16_decode_step.cc` in comments only (lines 3784, 4180); deleted after verifying comment-only.
- **`tests/bench_verify_k_72l.py`** — referenced by kept `tests/test_v6_tlwu_wiring.py`; kept.
- **`tests/test_dense_w2_zskip.py`** — referenced by kept `kernels/gpu/nc16_dense_w2_zskip.loom` (comment); kept.
- **`tests/test_nc16_v5.py`** — referenced by kept `kernels/gpu/nc16_tans_v5.loom` (comment); kept.
- **all 19 `kernels/gpu/*.loom`** — production v6 kernels, all pass compile gate 19/19.
- **`results/loom_compile_gate_v6_static.{log,tsv}`** — active compile gate outputs.
- **`results/V6_PACKER_SPEC.md`**, **`V6_STATIC_AUDIT_REPORT.md`**, **`NCAB_V2_IMPL.md`**, **`TLWU_DFLASH2_SHOOTOUT.md`**, **`DENSE_W2_ZSKIP_REPORT.md`**, **`bfp16ebs8_prefill_verify.json`** — class-a target design/acceptance docs.
- **`results/npu_dsa_frontier.md`** — read as data by `packer/anti_greedy_perm.py`.
- **`results/npu_zero_cpu_prefill_live.json`** — referenced by kept `scripts/bench_npu_zero_cpu_prefill.py`.

note: `results/arch_v7/` and `results/dissect_v6/` do not exist at `cae5edf` (they are v7-branch additions); nothing to keep there.

## verification (cpu-only, this purge)

all gates run with `HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 nice -n 19`; no gpu/npu device opened.

| gate | result |
|------|--------|
| `cmake -B build -S .` + `cmake --build build -j4` | rc=0, 0 errors; 0 new warnings (all warnings pre-existing in untouched legacy files) |
| `bash scripts/compile_gate_v6_static.sh` | `ALL_PASS`, 19/19 kernels, hazards=0, spills=0, scf.while=0 |
| `python3 tests/test_serve_v6.py` | 55/55 pass |
| `python3 tests/test_v6_file_parity.py` | 230 passed, 0 failed |
| `python3 tests/test_v6_npu_bridge.py` | all passed, 0 device fds |
| `python3 tests/test_v6_tlwu_wiring.py` | 22 passed, 0 failed, 4 skipped (torch/libgomp env issue, pre-existing) |
| `python3 tests/test_nc16_v6.py` | 148 passed, 0 failed |
| `python3 tests/test_nc16_v6_archive.py` | all checks pass |
| `python3 tests/test_loom_profiler.py` | 108 tests ok (4 skipped) |
| `python3 tests/test_ncab_v2.py` | 41/42 pass; 1 failure (`test_cpp_ctypes_layout_match`, struct size 768 vs 736) is **pre-existing** on clean `cae5edf` baseline |
| `python3 tests/test_npu_zero_cpu_prefill.py` | fails on `nc16_xdna_dispatch_sync` assert — **pre-existing** on clean `cae5edf` baseline (requires npu hardware) |
| `python3 tests/test_dflash2_tlwu.py` | torch import error (`libgomp.so.1` missing) — environment issue, pre-existing |
| `python3 tests/test_v6_gpu_dense.py` / `test_v6_gpu_moe.py` | require compiled `.hsaco` files (loom-compile output); not run in cpu-only mode |
| gpu/npu fds opened | 0 |
| stray processes | 0 |

## zero-conflict boundary (respected)

the following files were **not modified** (sibling #1062 is editing them):
`runtime/nc16_decode_step.cc`, `runtime/rls_cache.cc`, `runtime/rls_cache.h`, `engine/model_engine.py`, `serve/__main__.py`, `runtime/CMakeLists.txt`.

all of `runtime/`, `engine/`, `serve/`, `packer/`, `include/`, `tools/` were left untouched (outside purge scope).
