# v6 host-staging race 3: fixed, deterministic 10/12, true 1-CB needs new kernels

branch `feat/v6-1cb-golden`, base `22f325d`, gfx1151 40 CU, 30.52 GiB, 0 swap,
`DPM=auto`, `NC16_HAL_SPIN_US=0`, no `/dev/accel/accel0`, no `#962` salvage.

## headline

- the third and last v6 per-layer host-staging race is **fixed**: `v6_top_ids` /
  `v6_top_w` were staged at the *subset-local* index while the sibling subset's
  dispatches were already in flight, so the miss subset overwrote the `top_ids`
  rows the hit `w1`/`w2` kernels were about to read. they are now staged at the
  compacted physical slot.
- **v6 is deterministic now**: `pass1 == pass2` in all 4 live v6 runs (the bench
  asserts this) and the same 12 tokens in every run. before the patch pass1 came
  out as `[13125, 1046, 13125, ...]`.
- **10/12 golden, not 12/12.** tokens 11-12 are still `1327, 9056` instead of
  `2906, 1398`. this is the same 2-token defect the handoff left open; the race
  fix removed the nondeterminism around it, not the divergence itself.
- **true 1-CB (`gpu_submits=1.0`) is not reachable for v6 with this kernel set**:
  the whole chained-1-CB body is v5-payload-only (`UseK1FastPath()` /
  `can_chained_1cb` are gated on `archive_version == NC16_VERSION_V5` and on the
  `W1_V5_QUAD8 | W2_V5_ZSKIP_1L` slab flags). v6 would need new loom kernels.
  it is also not the bottleneck: 57 submits cost ~1.9 ms of a 56.8 ms token.
- v6 warm K=1 p50 **56.68-56.89 ms** (17.6 tok/s), 57 submits / 29 waits,
  `ssd_misses=0`, `penumbra 12/0`, `slots=3587`, peak **15.85 GiB**, swap 0.
- v5 regression x2: **12/12 golden**, p50 **36.311 / 36.928 ms**,
  `gpu_submits=1.0`, `gpu_waits=1.0`, `ssd_misses=0`, peak 15.91 GiB.

## 1. the race (`runtime/nc16_decode_step.cc`)

`V6StageTopEntry` wrote `v6_top_ids[eid]` / `v6_top_w[w]` at `idx`, the index
inside the current hit-or-miss subset. one layer dispatches two subsets:

- the hit subset is staged and its `huf_pair w1` / `w2_zskip` dispatches are
  recorded first, then
- the miss subset is staged into the *same* `v6_top_ids` / `v6_top_w` banks at
  `idx = 0..n_miss-1`,
- and only then is the token command buffer submitted, so the host writes land
  before any dispatch runs. the hit kernels read `top_ids[0][slot]` with
  `slot = 0..n_hit-1` and saw miss-mapped eids, so the wrong expert descriptor
  row was gated into the activation.

fix: stage and bind at `phys = base + idx` (the compacted physical slot, the
same index `h_act` and `v6_w2_xpose` already use) and lengthen the two bounds
checks to `>= (base + count) * 4` bytes. `v6_top_ids` is a 10 x i32 slice, so
`phys <= 9` always fits: no ABI change, `sizeof(nc16_ws_layout_t)` stays 1200.
net diff: 1 file, +25 / -18.

## 2. the host `memset` of `ws.h_act` that i deliberately kept

the mission asked to replace the per-layer host `memset(ws.h_act)` with a GPU
fill. i implemented that (zero the whole `h_act` once per token before layer 0),
measured it, and **reverted it**: `sfc_mx4_huf_pair_w2_zskip` tests `hv != 0`
*and* `col_len != 0`, and the stream decode depends on the zero pattern of the
dead rows of the current subset, not just on "zeroed once". the once-per-token
variant produced identical tokens but changed the `zskip` skip pattern, i.e. it
was correct by luck on this prompt and would be a live hazard on others. the
per-subset `memset(ws_host + ws.h_act.off + base*16384, 0, count*16384)` is not
the clobbering write the mission suspected *in the current shape*: v6 does one
`SubmitAsync` + one `WaitSignal` per MoE layer (57 submits / 29 waits per token
for 28 MoE layers + lm head, `WaitSignal` is the only `perf.gpu_waits++` site at
`:973`), so layer L's dispatches are complete before layer L+1 is staged.

what *would* still race in 1-CB mode is the multi-layer case (28 MoE layers
host-staged into one bank). that is unfixable without the new kernels from
section 3, so i did not spend the 448 KiB of per-layer desc banks on a mode v6
cannot enter yet.

## 3. why v6 cannot enter the chained 1-CB (checked, not assumed)

- `UseK1FastPath()` (`runtime/nc16_decode_step.cc:1568`) requires
  `archive_version == NC16_VERSION_V5` and returns false for v6, so
  `can_chained_1cb` (`:11380`) is never true for a v6 archive.
- the 1-CB body is built from v5-payload-only kernels: `k1_bf16_multi`,
  `k1_bf16_ksplit`, `k1_combine`, `k1_hc_read_norm`, `k1_gdp_step_fast`,
  `k1_gpu_route_top10`. the router reads `gpu_item_to_slot` descriptors built by
  `SyncGpuSlotEntry`, which requires the v5 slab flags
  `NC16_SLAB_FLAG_W1_V5_QUAD8 | NC16_SLAB_FLAG_W2_V5_ZSKIP_1L`.
- a v6 1-CB needs, at minimum: a v6-desc-driven GPU router, a batched
  `huf_pair` w1/w2, and batched e8m0 scale handling for the 2-ctx tANS w1 and
  the order-0 w2. that is new `.loom` work, not a wiring change, and it would
  have to pass `scripts/compile_gate_v6_static.sh` plus the 1-WG
  `--sanitizer=all` gate first.
- cost check: v6 spends 57 submits and 29 waits per token but `gpu_wait` is
  50.2 ms of the 56.8 ms token and `cpu_route` is 1.9 ms, so submits are not
  the bottleneck. collapsing them would buy single-digit percent, not the
  36 ms -> 1-CB shape v5 has.
- slot count: v6 gets 3587 slabs vs v5's 3590. v6 has no multiclass pool
  (`engine/model_engine.py` gates it on `archive.is_v5`) and v6's largest slab
  (2,596,864 B) is *bigger* than v5's (2,588,672 B), so the mission premise
  "v6 slabs are 15-20% smaller, so it should fit ~4000" is false, and the count
  is not a miss source: `ssd_misses=0` with 3587 slots.

## 4. remaining defect: tokens 11-12 (measured, unfixed)

both models are golden through token 10. the divergence is a near tie at
step 10 and a consequently different step 11:

| step 10 shortlist | v5 (k1) | v5 (no-k1) | v6 |
| --- | --- | --- | --- |
| top-1 | `2906` 19.9982 | `2906` 20.0146 | `1327` 17.2993 |
| top-2 | `1460` 19.9046 | `1460` 19.8745 | `1460` 17.2147 |
| top-3 | `1327` 19.3656 | `1327` 19.3897 | `2906` 16.5997 |
| margin | 0.0936 | 0.1401 | 0.0846 |

v5's own margin there is 0.47% of the top logit, i.e. this prompt ends on a
near-tie that any numeric difference can flip.

the measured v6 logit vector is a **compressed** version of v5's, at every step,
not just at the tie:

| step | v5 top1-top2 | v6 top1-top2 | ratio | survivors v5 / v6 |
| --- | --- | --- | --- | --- |
| 0 | 1.8259 | 1.3362 | 0.73 | 654 / 1278 |
| 3 | 2.5864 | 1.9919 | 0.77 | 281 / 1304 |
| 6 | 3.1865 | 2.3769 | 0.75 | 76 / 513 |
| 7 | 2.5144 | 1.6984 | 0.68 | 74 / 334 |

so it is a systematic scale/spread difference in the v6 hidden state, ~0.75x,
not last-bit noise. two things checked to bound it:

- **it is not a k1 kernel.** v6 with `enable_k1_megakernels=False` produces
  *bit-identical* logits to v6 with it on (all 12 steps, 4 dp), so every k1
  kernel is inert for v6 and the divergence is in the shared v6 path
  (moe / shared expert / residual stream).
- **it is not the file.** v6 file parity is 226/226 against safetensors ground
  truth (`test_v6_file_parity.py`) and the v6 dense/MoE kernels are 76/76 and
  27/27 at `<=2e-4` (rel `2e-7..1.7e-6`), including
  `layers.ND.shared_experts.w2.weight` (DWZ-48) and 4-ks `huf_pair` w1/w2.

not verified: the exact tensor that loses the ~25% of spread. the shortlist
A/B i would need (`enable_penumbra_lm_head=False` on v6) returns no shortlist
at all for v6 (`surv=0`), so the penumbra lm head could not be isolated this
way, and `NC16_HAL_PROFILE=1|2` prints nothing for v6 (the profiler attributes
only steady 1-CB submissions, which v6 never has). logs:
`/tmp/probe_margin2.log` (v5+v6 shortslist logits), `/tmp/probe_nok1.log`
(v5 no-k1 + v6 no-k1), `/tmp/probe_v6_nopen.log`.

## 5. verification run list

all runs: `NC16_HAL_SPIN_US=0`, `timeout`, `DPM=auto`, gfx1151, no
`/dev/accel/accel0`, no `#962` salvage, `fuser /dev/kfd` empty and
`gpu_busy_percent=0` before and after, 0 stray procs, swap 0 throughout.

| check | result |
| --- | --- |
| `test_v6_file_parity.py` (cpu-only) | **226 passed, 0 failed** |
| `test_v6_gpu_dense.py --n-dwz 32` | **76 passed, 0 failed** |
| `test_v6_gpu_moe.py --n-experts 3` | **27 passed, 0 failed** (`ALL CHECKS PASS`) |
| v6 e2e run 1 | tokens `[...,1413,1327,9056]` (10/12), p50 **56.887 ms** 17.58 tok/s, subs 57.0, waits 29.0, ssd 0, slots 3587, peak 15.85 GiB |
| v6 e2e run 2 | same tokens, p50 **56.775 ms** 17.61 tok/s, ssd 0, peak 15.85 GiB |
| v6 e2e run 3 | same tokens, p50 **56.676 ms** 17.64 tok/s, ssd 0, peak 15.85 GiB |
| v6 e2e `NC16_HAL_PROFILE=1` | same tokens, p50 170.900 ms (profiler overhead), no table printed |
| v6 e2e `NC16_HAL_PROFILE=2` | same tokens, p50 165.508 ms, no table printed |
| v5 e2e run 1 | **12/12 golden**, p50 **36.311 ms** 27.54 tok/s, subs 1.0, waits 1.0, ssd 0, slots 3590, peak 15.91 GiB |
| v5 e2e run 2 | **12/12 golden**, p50 **36.928 ms** 27.08 tok/s, subs 1.0, ssd 0, peak 15.90 GiB |

`pass1 == pass2` is asserted by `tests/bench_k1_v5_72l.py:201`; every v6 and v5
run above returned rc 0, so all 6 runs are internally deterministic too.

raw logs: `/tmp/v6_suites.log` (dense), `/tmp/v6_suites2.log` (parity + moe),
`/tmp/v6_live_final.log` (3x v6 + profile + 2x v5), `/tmp/v6_prof2.log`.

note on this worktree: `packer/*.so` are build artifacts and are not in git, so
the parity and moe suites abort on `libshannon_fast_codec.so` /
`libtans_codec.so` until they are built or copied in. i copied them (and the 18
`runtime/build/kernels/*.hsaco`) from the sibling worktree
`8044873e-nemochonk-v6-hufpair-fix`; nothing under `packer/` is staged in the
commit.
