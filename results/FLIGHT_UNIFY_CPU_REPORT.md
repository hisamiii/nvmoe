# flight unify cpu report — feat/flight-unified-pre

cpu-only clean unification of all 7 verified flight branches onto
`feat/flight-unified-pre`. base: `e10fee5` (`feat/v6-gpu-xpose`). head after
this work: see "git log" section. no gpu/npu device was opened at any point
(hard redline respected; `HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""` on
every command, `nice -n 10` on every heavy command).

## 1. merge order and resolutions

| # | branch | commit | result | merge commit |
|---|--------|--------|--------|--------------|
| 1 | base `feat/v6-gpu-xpose` | `e10fee5` | reset --hard | — |
| 2 | `feat/topic-horizon-head` | `81192f7` | 4 conflicts, resolved | `2c1efa6` |
| 3 | `perf/npu-1800-vliw` | `fd51d52` | clean auto-merge | `c1c6487` |
| 4 | `feat/spec-2026-draft-verify` | `b04af49` | 8 conflicts, resolved | `aeeb085` |
| 5 | `feat/hopt-cache-n4` | `25651e6` | no-op: already an ancestor of `81192f7` (verified with `git merge-base --is-ancestor`); all hopt/b3/b4/b5 content present | — |
| 6 | `feat/ncab-v2` | `dc3e95c` | 3 conflicts, resolved | `dc5c179` |
| 7 | `feat/serve-unify` | `8a4e565` | clean auto-merge (new files only) | `685e86d` |

### merge 2 (`81192f7`) — 4 conflicts, append-union resolution

all four conflicts were the same pattern: both sides appended different
content at the tail of a shared structure/file. resolution kept the newer
e10fee5 content and appended the 81192f7 content after it, so no prior
offset changed:

- `runtime/nc16_decode_step.h`, `engine/runtime_bridge.py`,
  `engine/model_engine.py`: `nc16_decode_kernels_t` tail keeps the v6 block
  (`sfc_mx4_huf_pair_w1/w2_zskip/w2_rm`, `nc16_dwz48_w2_zskip`,
  `nc16_v6_transpose_w2_scales`) and appends `tap_copy` after it. c++ struct,
  python ctypes `_fields_` and model_engine kwargs kept in identical order.
- `runtime/nc16_decode_step.cc`: the conflict was two appends before the
  final `}  // extern "c"` with a shared `return 0; }` tail. resolution:
  e10fee5 v6 probe-ctx append (314 lines) closed with its `return 0; }`,
  then the 81192f7 tap-capture readback functions
  (`nc16_decode_tap_capture_bytes`, `nc16_decode_read_taps`,
  `nc16_decode_read_taps_h`) closed with the shared tail. verified against
  both original file tails before editing.

### merge 4 (`b04af49`) — 8 conflicts, semantic union resolution

b04af49 refactored the speculative-drafting wiring on the same ee6c758 base
that the e10fee5 line had already extended with direct `omni_suffix`
drafting. rule applied: keep the newer architecture, integrate the older
branch's feature hooks. resolution in `engine/model_engine.py`:

- imports: keep both (`omni_suffix` and `draft_minmax`).
- `__init__`: `draft_mode in ("omni_suffix","hybrid_dflash2")` builds the
  `draft_minmax` bridge (b04af49 hook, spec-2026 suite); otherwise
  `enable_suffix_spec` keeps the e10fee5-line behavior
  (`use_omni_suffix=True` default builds `omni_suffix`, else legacy
  `suffix_spec`). the three drafters are mutually exclusive by construction.
- `generate()` loop: `spec_on` accepts `spec_engine` (omni_suffix or
  suffix_spec) or `draft_minmax`; seeding/propose/observe/append route
  through `draft_minmax` when present, else `spec_engine`. the auto-merged
  tail uses `prop_dlen/prop_tokens/prop_match_len/prop_path_probs/dm_prop/
  post_job_id`, so the propose hunk defines all of them on every path (a
  pure head-side pick would have left undefined variables).
- `runtime/nc16_decode_step.h`: kept both declaration blocks (tap capture
  readback + omni-suffix/dflash-tap hooks).
- auto-merged and verified: `verify_k_ex`/`path_probs` plumbing,
  `dsa_kv_rollback`, omni `MidLayerTruncateSpecFit` preference,
  `runtime/draft_minmax.cc`, `runtime/spec2026.cc`, `engine/draft_minmax.py`,
  `engine/spec2026.py`. the full `.cc` passes `g++ -fsyntax-only -std=c++20`
  with zero errors after the merge.

### merge 6 (`dc3e95c`) — 3 conflicts, append-union resolution

- `nc16_decode_kernels_t` tail (`.h`, `runtime_bridge.py`,
  `model_engine.py`): keep the full e10fee5+81192f7 stack and append
  `abliterate_v2` last (offset 728, sizeof 736). all prior offsets unchanged.
- auto-merge took dc3e95c's dict-based `_ablit_offs` refactor
  (`kind 1` = legacy v1 tuple semantics preserved, `kind 2` = v2
  det/basis/anchor slices). verified all construction, block-desc building
  and `_maybe_dispatch_abliterate` sites use the dict form consistently; no
  tuple-form consumer remains. the kind-1 else branch still sets
  `bd.ablit_slice` from `off/bytes` (v1 behavior preserved).

### post-merge test constant updates (stale branch-local assumptions)

three test assertions hardcoded the standalone-branch struct layout and
could not hold in the unified tree (the unified `nc16_decode_kernels_t`
necessarily contains every branch's kernels). updated to the unified
append contract, verified against a g++ offsetof dump:

- `tests/test_v6_file_parity.py`: `sizeof(Nc16DecodeKernels)` 720 -> 736;
  added offset guards `tap_copy == 720`, `abliterate_v2 == 728`.
- `tests/test_ncab_v2.cc`: `offsetof(nc16_decode_kernels_t, abliterate_v2)`
  632 -> 728 (failing check root-caused: pristine dc3e95c worktree passes
  42/42 with 632; unified tree correctly has 728).
- `tests/test_ncab_v2.py`: `sizeof(Nc16DecodeKernels)` 640 -> 736,
  `abliterate_v2.offset` 632 -> 728.

## 2. merge invariant verification (all pass)

- no `#962` (`67576d3`) regression: `kernels/gpu/nc16_k1_dense.loom`,
  `nc16_k1_moe_mix.loom`, `nc16_penumbra_lmhead.loom`, `nc16_sfc_mxfp4.loom`
  are blob-identical to both `e10fee5` and the `7561447` revert
  (git rev-parse comparison).
- `3527f05` preserved: warm staging ring pre-charge + slab clamp with the
  `+ 0.075` (~76 MiB) safety margin present at
  `engine/model_engine.py:1215-1228` (16.00 GiB cap logic intact).
- `e10fee5` preserved: `DispatchMoeV6HufPairW2` at
  `runtime/nc16_decode_step.cc:3577` dispatches
  `nc16_v6_transpose_w2_scales` at line 3649 with grid `(6, count, 1)`;
  zero `nc16_hal_batch_submit_and_wait`/`batch_begin` inside the v6 moe w2
  path (lines 3560-4380); the only submit_and_wait sites are the v5 init
  path (line 2195) and the test-only probe functions. HUF_PAIR/E8M0_SC8
  codecs and `NC16_VERSION_V5` isolation present in `engine/archive.py`.
- `81192f7` preserved: `NC16_TAP_CAPTURE=1` env hook
  (`engine/model_engine.py:412-414`), `tap_copy` kernel field, H1c
  zero-pollution comment/logic (`runtime/rls_cache.h:442`), topic-horizon
  head default-off bit-exact (`topic_horizon_weight = 0.0`,
  `runtime/rls_cache.h:189`, "0 = exact current behavior").
- ABI 100% aligned: automated g++ offsetof cross-check over all 9 shared
  structs (`nc16_buf_slice_t`, `nc16_dense_lin_desc_t`,
  `nc16_gdp_state_offs_t`, `nc16_block_desc_t`, `nc16_decode_kernels_t`,
  `nc16_ws_layout_t`, `nc16_expert_toc_entry_t`, `nc16_decode_init_t`,
  `nc16_decode_perf_stats_t`) vs the ctypes mirrors in
  `engine/runtime_bridge.py`: 360 checks (sizes + every field offset +
  field order), 0 mismatches.

## 3. build and test gates (all pass, cpu-only)

| gate | result | peak rss |
|------|--------|----------|
| `cmake -S runtime -B runtime/build -G Ninja` | configure ok | — |
| `ninja -C runtime/build -j4` | rc=0, 103/103 targets, 0 errors, 0 warnings in runtime TUs (94 pre-existing unused-variable warnings in test/bench files only) | 1.389 GiB |
| `make -C packer` | rc=0 (libtans_codec, libshannon_fast_codec, libdense_w2_zskip, libk1repack, bench_tans) | small |
| `bash scripts/compile_gate_v6_static.sh` | 18/18 ALL_PASS (17 original + new `nc16_abliterate_v2`), every kernel rc=0 status=OK hazards=0 spills=0 entry gaps=0 scf.while=0 (ir + src), `--sanitizer=all` gfx1151 | 0.631 GiB |
| `tests/test_v6_file_parity.py` | 225 passed, 0 failed (223 original + 2 new offset guards), rc=0 | 0.393 GiB |
| `tests/test_nc16_v6_archive.py` | 103/103 `[PASS]`, `ALL CHECKS PASS`, rc=0 | small |
| `runtime/build/test_topic_horizon` | 25/25 `[ ok ]`, `ALL PASS (0 failure(s))`, rc=0 | 14 MiB |
| `runtime/build/test_belady_hacks` | `ALL PASS`, rc=0 | 14 MiB |
| `tests/test_v6_gpu_moe.py --dry-run` | 12 passed, 0 failed, `DRY-RUN OK ... no gpu touched`, rc=0 | small |
| `bash -n tests/run_v6_sanitizer_gate.sh` + dry-run | syntax ok; dry-run rc=0 enumerates 51 kernel commands across the 6 v6 hsacos | small |
| `py_compile` all `engine/*.py serve/*.py packer/*.py tests/*.py scripts/*.py` | rc=0, zero errors | small |
| extra cpu suites (all rc=0) | `test_spec2026` (11 gates), `test_draft_minmax` c++ (6 gates) + py (5 gates, 0.384 GiB), `test_gdp_tree_wy` (B4), `test_swarm_batch_sched` (B5), `test_omni_suffix`, `test_pearl_dflash`, `test_gdp_ring` (5), `test_suffix_radix`, `test_ncab_v2` c++ (42 checks) + py (42 tests), `test_serve_unify` (64 tests) | <= 0.4 GiB each |

rss measured with `scripts/run_tree_rss_sampler.sh` (samples the whole
descendant process tree every second; kept in the repo for the live soak).

## 4. environment safety (verified at exit)

- no process from this worktree ever held `/dev/kfd`, `/dev/dri/render*`
  or `/dev/accel/*` (scanned `/proc/*/fd`; final scan: zero holders
  machine-wide at that moment).
- peak rss across all heavy commands: 1.389 GiB (ninja tree) <= 2.5 GiB
  redline. the 5.4 GiB `test_nc16_v5.py --mode cpu` was NOT run (per
  mission).
- stray processes from this work: 0. all background processes started
  during this mission exited rc=0 before this report.
- `results/draft_minmax_bench.json` was refreshed as a side effect of
  running `test_draft_minmax.py`; the refresh was reverted to keep the
  merge clean (it was timing noise, not a merge change).

## 5. skipped / lossy / unverified

- no live gpu or npu execution anywhere (hard redline). all gpu/npu paths
  are verified statically (compile gate, syntax check, dry-runs, cpu
  mirrors) only.
- `tests/test_nc16_v5.py --mode cpu` not run (5.4 GiB > redline).
- tlwu/tap-capture live scripts (`tests/tlwu_capture_taps.py`,
  `tests/tap_capture_smoke.py`, `tests/tlwu_eval_al.py`) not run: they
  need the gpu.
- a delegated independent review subagent (read-only scan of the
  auto-merged `.cc` regions) was started but did not return within ~45
  minutes and was interrupted before ship; verification relied on the
  direct checks listed above (full build, 360-point offsetof cross-check,
  all suites green).
- `#996`: no local branch, no git remote and no in-repo reference to
  `#996` exists in this clone, so the exact ref to merge is UNVERIFIED.
  the command below is a template — confirm the pr ref first.

## 6. next commands

merge `#996` (template — verify the ref/remote first; this clone has no
remote configured):

```bash
cd /home/q/.local/share/seimei/worktrees/7d95b0dc-nemochonk-unify-cpu-pre
git fetch <remote> pull/996/head:pr-996   # or the ref seimei provides
git merge --no-ff pr-996
```

live gpu+npu flight soak (only after the gpu redline is lifted and you
exclusively own `/dev/kfd` + `/dev/accel/accel0`):

```bash
cd /home/q/.local/share/seimei/worktrees/7d95b0dc-nemochonk-unify-cpu-pre
# 1-workgroup sanitizer gate on the real device, then full live tests:
bash tests/run_v6_sanitizer_gate.sh --exec --i-own-the-gpu --full
# e2e serve soak against the real runtime:
/home/q/Downloads/bin/python3 tests/flight_soak.py --backend ctypes \
  --rss-cap-gib 16.0 \
  --json-out results/flight_soak_scorecard.json \
  --md-out results/flight_soak_scorecard.md
# or against a live server:
/home/q/Downloads/bin/python3 serve/nemochonk_serve.py --host 127.0.0.1 --port 8080
/home/q/Downloads/bin/python3 tests/flight_soak.py --server-url http://127.0.0.1:8080 --backend ctypes
```

## 7. git log (this branch)

```
685e86d merge: feat/serve-unify (8a4e565)
dc5c179 merge: feat/ncab-v2 (dc3e95c)
aeeb085 merge: feat/spec-2026-draft-verify (b04af49)
c1c6487 merge: perf/npu-1800-vliw (fd51d52)
2c1efa6 merge: feat/topic-horizon-head (81192f7)
e10fee5 feat(v6): zero-sync gpu w2 scale transpose kernel (base)
```

plus the post-merge test-constant updates and this report (see final
commit).
