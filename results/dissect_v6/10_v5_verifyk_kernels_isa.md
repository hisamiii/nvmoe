# dissect v6 / item 10: nc16_verify_k_v5.loom + nc16_verify_k.loom complete isa autopsy

mission: forensic disassembly of all 34 verify-k exports (10 in v5, 24 in v2/v3) at git b33e25d, cpu-only, to expose every inherited vgpr spill/cliff, vmcnt(0) drain, bank conflict, and kt=4/8/16 occupancy collapse before #1048 builds nc16_verify_k_v6.loom on the v5 template.

method (all cpu-only, nice -n 19, omp_num_threads=1, sequential, hip/rocr/cuda visible devices emptied, /dev/kfd and /dev/accel never touched):
- sources: `git show b33e25d:kernels/gpu/nc16_verify_k_v5.loom` (8292 lines) and `... nc16_verify_k.loom` (13258 lines) into /tmp/dissect_v6/10/
- compile: loom-compile --target=amdgpu:gfx1151 --compile-report=details (v5: rc=0, peak rss 160 mib, 0.8 s; v2/v3: rc=0, peak rss 397 mib, 2.3 s; both under the 0.6 gib cap)
- disassembly: llvm-objdump -d --mcpu=gfx1151 on both hsacos (v5: 29764 lines / 10 kernels; v2/v3: 80452 lines / 24 kernels)
- metadata: llvm-readelf --notes (amdhsa kernel descriptors: final sgpr/vgpr/lds/scratch per kernel)
- cross-check: compile-report residency/wait_plan/spill fields vs readelf vs objdump counts; lds values agree report-vs-readelf for all 34 kernels (0 mismatches)
- suggestions: loom-compile-report suggest on both reports (v5: 7 investigations / 1733 matches; v2/v3: 10 investigations / 6444 matches)
- reference card script: git show 46adfee:scripts/loom_kernel_card.py (2456 lines) reviewed for invocation and occupancy model

conventions below: instr = emitted instructions from objdump (equals report instruction_count); vgpr/sgpr/lds/scratch = final hardware counts from readelf notes; waves/simd and occ and limiter = compile-report residency model for gfx1151 (4-simd domain, 16 waves/simd max, 32 kib lds per simd, 48 k vgprs per simd empirical); full drains = emitted s_waitcnt with any counter at (0) (vmcnt(0) or lgkmcnt(0)) counted from objdump; report wait_plan full_drain_count also listed where it differs (report counts planned schedule-graph waits, objdump counts emitted instructions; objdump is the emitted truth); scratch ops = scratch_load/scratch_store instructions from objdump (true spills); hazards = report schedule_hazard_gap_count.


## 1. complete 34-export resource and occupancy table

| kernel | instr | vgpr | sgpr | lds B | waves/simd | occ | limiter | scratch ops (bytes) | hazards | full drains | s_barrier | B to next tier | next-worse cliff |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **v5 file** | | | | | | | | | | | | | |
| `nc16_tans_bf16_v5_verify_k4` | 2061 | 65 | 84 | 4096 | 8/16 | 50% | lds | 0 (0B) | 0 | 53 | 0 | 1024 | 4097 |
| `nc16_tans_bf16_v5_verify_k8` | 2666 | 69 | 100 | 4096 | 8/16 | 50% | lds | 0 (0B) | 0 | 80 | 0 | 1024 | 4097 |
| `nc16_tans_bf16_v5_verify_k16` | 4056 | 77 | 78 | 4096 | 8/16 | 50% | lds | 0 (0B) | 0 | 175 | 0 | 1024 | 4097 |
| `nc16_tans_bf16_v5_verify_ksplit_k4` | 1761 | 67 | 84 | 4096 | 8/16 | 50% | lds | 0 (0B) | 0 | 45 | 0 | 1024 | 4097 |
| `nc16_tans_bf16_v5_verify_ksplit_k8` | 1960 | 71 | 104 | 4096 | 8/16 | 50% | lds | 0 (0B) | 0 | 56 | 0 | 1024 | 4097 |
| `nc16_tans_bf16_v5_verify_ksplit_k16` | 2533 | 79 | 76 | 4096 | 8/16 | 50% | lds | 0 (0B) | 0 | 119 | 0 | 1024 | 4097 |
| `nc16_mxfp4_v5_w1_verify_k` | 6613 | 120 | 70 | 4096 | 6/16 | 37% | vgpr | 0 (0B) | 0 | 90 | 1 | 12 | 121 |
| `nc16_mxfp4_v5_w2_zskip_verify_k` | 1709 | 96 | 74 | 5120 | 8/16 | 50% | vgpr | 0 (0B) | 0 | 50 | 15 | 12 | 97 |
| `nc16_mxfp4_v5_w1_verify_k_batch` | 4425 | 70 | 104 | 4096 | 10/16 | 62% | vgpr | 0 (0B) | 0 | 124 | 1 | 10 | 73 |
| `nc16_mxfp4_v5_w2_zskip_verify_k_batch` | 1946 | 96 | 82 | 5120 | 8/16 | 50% | vgpr | 0 (0B) | 0 | 51 | 15 | 12 | 97 |
| **v2/v3 file** | | | | | | | | | | | | | |
| `nc16_tans_bf16_verify_k4` | 2645 | 72 | 36 | 4096 | 10/16 | 62% | vgpr | 0 (0B) | 0 | 62 | 1 | 12 | 73 |
| `nc16_tans_bf16_verify_k8` | 3547 | 96 | 45 | 4096 | 8/16 | 50% | vgpr | 0 (0B) | 0 | 66 | 1 | 12 | 97 |
| `nc16_tans_bf16_verify_k16` | 5329 | 96 | 69 | 4096 | 8/16 | 50% | vgpr | 0 (0B) | 0 | 109 | 1 | 12 | 97 |
| `nc16_tans_bf16_verify_k` | 5329 | 96 | 69 | 4096 | 8/16 | 50% | vgpr | 0 (0B) | 0 | 109 | 1 | 12 | 97 |
| `nc16_tans_bf16_verify_k4_ksplit` | 2306 | 53 | 72 | 4096 | 8/16 | 50% | lds | 0 (0B) | 0 | 66 | 0 | 1024 | 4097 |
| `nc16_tans_bf16_verify_k8_ksplit` | 3000 | 53 | 104 | 4096 | 8/16 | 50% | lds | 16 (64B) | 0 | 100 | 0 | 1024 | 4097 |
| `nc16_tans_bf16_verify_k16_ksplit` | 5943 | 62 | 104 | 4096 | 8/16 | 50% | lds | 286 (1144B) | 0 | 336 | 0 | 1024 | 4097 |
| `nc16_tans_bf16_ksplit_combine_clamped_relu2` | 85 | 5 | 14 | 0 | 16/16 | 100% | max_waves | 0 (0B) | 0 | 3 | 0 | ? | ? |
| `nc16_tans_bf16_w2_zskip_verify_k4` | 796 | 78 | 42 | 4096 | 8/16 | 50% | lds | 0 (0B) | 0 | 14 | 0 | 1024 | 4097 |
| `nc16_tans_bf16_w2_zskip_verify_k8` | 1240 | 134 | 54 | 4096 | 5/16 | 31% | vgpr | 0 (0B) | 0 | 14 | 0 | 14 | 145 |
| `nc16_moe_group_experts_k` | 97 | 11 | 24 | 2048 | 16/16 | 100% | max_waves | 0 (0B) | 0 | 4 | 0 | ? | ? |
| `nc16_mxfp4_w1_verify_k` | 7812 | 60 | 104 | 4096 | 12/16 | 75% | vgpr | 197 (788B) | 0 | 351 | 5 | 12 | 61 |
| `nc16_mxfp4_w2_raw_verify_k` | 1719 | 116 | 82 | 64 | 6/16 | 37% | vgpr | 0 (0B) | 0 | 26 | 0 | 8 | 121 |
| `nc16_gdp_step_verify_k` | 1084 | 89 | 48 | 3088 | 16/16 | 100% | max_waves | 0 (0B) | 0 | 24 | 3 | ? | ? |
| `nc16_lm_head_verify_k4_screen_q4` | 1736 | 108 | 48 | 1048 | 7/16 | 43% | vgpr | 0 (0B) | 0 | 24 | 2 | 12 | 109 |
| `nc16_lm_head_verify_k8_screen_q4` | 3010 | 120 | 56 | 1576 | 6/16 | 37% | vgpr | 0 (0B) | 0 | 74 | 2 | 12 | 121 |
| `nc16_lm_head_verify_k16_screen_q4` | 5345 | 192 | 74 | 2632 | 4/16 | 25% | vgpr | 0 (0B) | 0 | 88 | 2 | 48 | 193 |
| `nc16_lm_head_verify_k` | 5345 | 192 | 74 | 2632 | 4/16 | 25% | vgpr | 0 (0B) | 0 | 88 | 2 | 48 | 193 |
| `nc16_lm_head_verify_k_eval_tau` | 479 | 58 | 30 | 4104 | 7/16 | 43% | lds | 0 (0B) | 0 | 13 | 2 | 8 | 5121 |
| `nc16_lm_head_verify_k_collect_union` | 86 | 7 | 24 | 64 | 16/16 | 100% | max_waves | 0 (0B) | 0 | 7 | 1 | ? | ? |
| `nc16_lm_head_verify_k_tans_eval_union` | 1195 | 116 | 61 | 4096 | 6/16 | 37% | vgpr | 0 (0B) | 0 | 13 | 0 | 8 | 121 |
| `nc16_tans_bf16_verify_k16w` | 5270 | 108 | 71 | 4096 | 7/16 | 43% | vgpr | 0 (0B) | 0 | 82 | 1 | 12 | 109 |
| `nc16_tans_bf16_verify_k16_rb2` | 10224 | 143 | 100 | 4096 | 5/16 | 31% | vgpr | 0 (0B) | 0 | 418 | 0 | 23 | 145 |
| `nc16_tans_bf16_verify_k8_rb2` | 6755 | 120 | 80 | 4096 | 6/16 | 37% | vgpr | 0 (0B) | 0 | 229 | 0 | 12 | 121 |

## 2. why kt=16 regressed in v5 (objdump-proven root cause)

claim under test: v5 `nc16_tans_bf16_v5_verify_k16` regressed 1.24-2.3x vs kt=8. candidates: vgpr occupancy collapse, scratch spills, s_waitcnt serialization, mall thrash.

verdict: s_waitcnt serialization, specifically scalar-path parameter reads with immediate full lgkm drains. not occupancy, not spills, not instruction count per token. mall thrash not provable statically (see unverified notes).

the numbers (emitted objdump, v5 file):

| metric | v5 k8 | v5 k16 | ratio k16/k8 |
|---|---|---|---|
| emitted instructions | 2666 | 4056 | 1.52x |
| hot loop body (largest back-edge) | 2096 instrs (@0xae00->0x825c) | 3278 instrs (@0xfd18->0xba5c) | 1.56x |
| instructions per token per loop iter | 262 | 205 | 0.78x (k16 better) |
| vgpr / waves per simd / occ | 69 / 8/16 / 50% | 77 / 8/16 / 50% | identical occupancy |
| limiting resource | lds 4096 B | lds 4096 B | identical |
| scratch spill ops | 0 | 0 | none |
| full drains (vmcnt(0)+lgkmcnt(0)) | 80 | 175 | 2.19x |
| lgkmcnt(0) full drains | 41 | 120 | 2.93x |
| vmcnt(0) full drains | 39 | 55 | 1.41x |
| s_load (scalar-path loads) | 39 | 71 | 1.82x |
| immediate s_load->lgkmcnt(0) pairs | 5 | 67 | 13.4x (per token: 0.6 -> 4.2, 7x) |
| vmcnt(3) shallow-prefetch waits | 71 | 135 | 1.90x |
| full drains inside hot loop body | 76 | 171 | 2.25x |
| drain density in hot loop body | 3.6% | 5.2% | 1.44x |

proof mechanics:
1. both kernels run the same runtime-trip candidate loop `scf.for %j = [%c0 to %k16 step %c1]` with `%k16 = index.div %k_dim, %c16` (v5 source: k4 kernel line 1001, loop at line 1161, bound def line 1079; k8 kernel line 1327, loop line 1507, bound line 1425; k16 kernel line 1789, loop line 2009, bound line 1927). trip count is identical (k_dim/16) for k8 and k16, so every static drain inside the body executes the same number of times dynamically; the 2.19x static drain growth is real dynamic growth per workgroup.
2. occupancy is identical (8/16 waves, 50%, lds-limited at 4096 B in both; vgpr 69 and 77 are both below the vgpr cliff, which would allow 11 and 9 waves). so vgpr occupancy collapse is excluded.
3. zero scratch_load/scratch_store in both. spills excluded.
4. per-token static instruction count actually improves at k16 (205 vs 262), so raw instruction volume is excluded as the cause.
5. what grows is drain count and drain kind: lgkmcnt(0) (full scalar+lds drain) grows 2.93x, and 67 of k16's 120 lgkmcnt(0) drains sit within 3 instructions after an s_load (scalar memory read), versus 5 of 41 in k8. example pcs in k16: 0xb234, 0xb4c8, 0xb6f8, then the long per-candidate series 0xd0a8, 0xd0e8, 0xd128, 0xd168, 0xd1a8, 0xd1e8, 0xd228, 0xd268, 0xd2a8 (67 total). k8's five: 0x7b34, 0x7ce8, 0x7ef8, 0x9934, 0x9d94. each pair exposes the full scalar-load latency with zero instructions of hiding in between; at 8 waves/simd the waves tend to reach these lockstep points together.
6. the lds staging pattern adds full-drain sandwiches: `s_waitcnt vmcnt(3)` -> `ds_store_b128` -> `s_waitcnt vmcnt(0)` -> 3 more `ds_store_b128` -> `s_waitcnt lgkmcnt(0)` at pcs 0xb474-0xb49c in k16: global load results are fully drained (vmcnt(0)) before staging to lds, then fully drained again (lgkmcnt(0)) before reuse. each sandwich serializes a global->lds->register round trip.
7. prefetch depth is shallow: vmcnt(3) dominates the wait histogram (wait until at most 3 vector-memory ops outstanding), so only ~4 global loads are ever in flight per wave.

cross-version control (same kt scaling in the v2/v3 file, objdump-proven): v2 `nc16_tans_bf16_verify_k8` -> `..._k16` keeps s_loads at 4, lgkmcnt(0) at 27->29, immediate pairs at 1->1, and instead scales vector global loads inside loops (193->361) with a partial-wait ladder (180->310 partial waits at vmcnt(1..8)/lgkmcnt(1..3)). at identical kt=16, v5 k16 emits 175 full drains vs v2 k16's 109 (1.6x), 120 vs 29 lgkmcnt(0) (4.1x), and 67 vs 1 immediate scalar-drain pairs. the v5 template's lowering of per-candidate parameter reads to the scalar path (s_load_b128) with immediate full drains is the inherited disease that explodes at kt=16; v6 must read candidate params through vector loads batched ahead of use, as v2 does.


## 3. isa autopsy of the two unwired kernels (before wiring them into v6)

### nc16_moe_group_experts_k (v2/v3 source line 4095, wave64) -- verdict: clean, safe to wire

- 97 emitted instructions, vgpr=11, sgpr=24, lds=2048 B, scratch=0
- occupancy 16/16 waves per simd, 100%, limited only by max_waves (vgpr and lds both far from cliffs)
- 0 spills, 0 s_barrier, 4 full drains (3 lgkmcnt(0) + 1 vmcnt(0)), 1 partial wait (vmcnt(1)), 3 s_waitcnt_vscnt
- what it does (read from objdump @0x33700-0x338fc): all 64 lanes initialize 2 kib of lds to -1 (8 ds_store_b32 at offsets 0..1792), then a 2d nested loop (bounds loaded via s_load_b64 s[2:3]) computes pair addresses, issues 2 global_load_b32, reads an lds slot indexed by the first loaded value, and conditionally writes results (global_store_b32 x2-4 + ds_store_b32) -- an expert grouping/routing scatter with lds as the per-workgroup accumulator array
- loops: 5 back-edges, largest body 59 instrs (@0x338bc->0x33788); 3 of 4 full drains inside loop bodies
- only nit: one immediate `s_waitcnt vmcnt(0)` directly after a `global_load_b32` at pc 0x33874 inside the inner loop (load-to-use with no hiding; covered by 16 resident waves in practice)
- no traps inherited: no spills, no occupancy cliff, no bank-conflict finding, no barrier waste

### nc16_gdp_step_verify_k (v2/v3 source line 6542, wave32, workgroup 512 = 16 waves, grid 24 heads) -- verdict: mostly clean, wire with one fix

- 1084 emitted instructions, vgpr=89, sgpr=48, lds=3088 B, scratch=0
- occupancy 16/16 waves per simd, 100%, limited only by max_waves (wave32: 89 vgprs x 32 lanes = 2848 regs/wave, would allow 17 waves)
- 0 spills, 3 s_barrier, 24 full drains (15 lgkmcnt(0) + 9 vmcnt(0)), 15 partial waits, 6 s_waitcnt_vscnt
- barriers are legitimate: workgroup is 512 threads = 16 wave32 subgroups, and each barrier is correctly preceded by lgkmcnt(0) (pcs 0x4147c, 0x41944, 0x41c20) for lds exchange across waves; barrier at 0x4147c shows the textbook pattern ds_store -> lgkmcnt(0) -> s_barrier -> ds_load
- 20 of 25 global loads sit in the prologue (batched ahead of the main loop, good); main loop back-edge @0x41c34->0x40b80 body 785 instrs holds 20 of the 24 full drains (one drain per ~39 instrs, moderate)
- fixable waste: 2 scalar rsqrtf expanded as v_sqrt_f32 + v_rcp_f32 pairs (recipe rsqrt-sqrt-div) because the afn fastmath flag is missing (suggest: math.use_native_fastmath, math_legalization.rows[148]); example pcs 0x40f40+0x40f64 and 0x41b74+0x41b98. adding afn (if numerics allow) saves 2 mufu ops
- heavy mufu math otherwise: 9 v_exp_f32, 10 v_rcp_f32, 2 v_sqrt_f32, 1 v_log_f32 (multi-cycle units; fine if the algorithm needs them, but each is a 4-cycle-throughput op)
- no spills, no occupancy cliff, no bank-conflict finding; safe to wire into v6 1-cb verify-k after the afn decision


## 4. top 10 anti-patterns not to copy into nc16_verify_k_v6.loom (pc-verified)

1. scalar-path parameter reads with immediate full drains. v5 k16: 67 s_load_b128 -> lgkmcnt(0) pairs (pcs 0xb6f8, 0xd0a8-0xd2a8 series, full list in /tmp/dissect_v6/10); v5 k8 has only 5 (0x7b34, 0x7ce8, 0x7ef8, 0x9934, 0x9d94); v2 equivalents have 1. read params via vector global loads batched ahead of use.
2. global->lds->register full-drain sandwiches. v5 k16 pcs 0xb474-0xb49c: vmcnt(3) -> ds_store_b128 -> vmcnt(0) -> 3x ds_store_b128 -> lgkmcnt(0). stage through lds with partial waits, or skip lds when the workgroup fits in fewer waves.
3. shallow prefetch depth. vmcnt(3) dominates v5 waits (135 in k16, 71 in k8): only ~4 global loads in flight per wave. v2's partial ladder (vmcnt(1..8), 310 partial waits in k16) keeps 8+ in flight. do not inherit the vmcnt(3) template.
4. scratch spills in ksplit kernels (v2/v3 file). nc16_tans_bf16_verify_k16_ksplit: 286 scratch ops (221 scratch_load pcs starting 0x27bd0, 65 scratch_store pcs starting 0x27a44), 1144 B spill traffic (260 store + 884 reload), 336 full drains, 5943 instrs. k8_ksplit: 16 ops, 64 B (pcs 0x23094-0x231a0 stores, 0x230a8+ loads). nc16_mxfp4_w1_verify_k: 197 ops (112 loads from 0x339c8, 85 stores from 0x33938), 788 B, plus 351 full drains (worst in the v2 file) and 7812 instrs. v5 has zero spills anywhere; keep it that way.
5. vgpr occupancy cliffs. lm_head_verify_k16_screen_q4 (and alias lm_head_verify_k): vgpr=192 -> 4/16 waves, 25% occ, needs -48 regs for the next tier, one more reg (193) drops a tier. w2_zskip_verify_k8: vgpr=134 -> 5/16, 31%. k16_rb2: vgpr=143 -> 5/16, 31%, plus 418 full drains and 10224 instrs (largest kernel in both files). mxfp4_v5_w1_verify_k: vgpr=120 -> 6/16, 37%, -12 regs to next tier. lm_head k8: 120 -> 6/16.
6. lds occupancy cliffs. every v5 tans kernel and several v2 kernels sit at lds=4096 B -> 8/16 waves, 50% occ; the next-worse cliff is 4097 B (one byte over drops to 7 waves) and -1024 B (to 3072) gains 10 waves. lm_head_verify_k_eval_tau sits at 4104 B -> 7/16 with cliff at 5121. v6 should budget lds <= 3072 B/wave or <= 2048 B for 16 waves.
7. lds bank conflicts plus barrier spam. nc16_mxfp4_v5_w2_zskip_verify_k (and _batch): suggest amdgpu.lds_bank_service proves 2 of 8 ds_write_b32 sites conflict, 19 service rounds vs 15 uncontended (1.27x, 4 extra rounds); same kernels emit 15 s_barriers each in ~1700-1946 instrs (pcs 0x21104, 0x211b8, 0x2125c, 0x212d0, 0x214cc, 0x21580, 0x21628, 0x21670, 0x217a4, 0x21884, 0x218e4, 0x21904, 0x21924, 0x21ff0, 0x22d14). pad/pitch the lds views and cut barriers.
8. redundant workgroup barriers when the workgroup fits in one subgroup. suggest single_subgroup_workgroup_communication: 5 matches, example lm_head_verify_k4_screen_q4 (workgroup 64 = one wave64 subgroup, yet 2 execution barriers + 29 lds ops, lds 1048 B). use subgroup ops instead of barriers when wg <= wave size.
9. runaway unroll / code bloat at low occupancy. k16_rb2: 10224 instrs at 5/16 waves; mxfp4_w1_verify_k: 7812 at 12/16 but with 351 drains; k16_ksplit: 5943 with 286 spill ops; v5 mxfp4_v5_w1_verify_k: 6613 instrs at 6/16 waves (37%). large static bodies multiply every drain and every cliff mistake; prefer runtime-trip loops over full unroll when kt grows.
10. missing fastmath flags and lowering expansion. gdp_step: rsqrt-sqrt-div (2 extra mufu ops, afn missing). both files: scalar.tanhf lowered via tanh-logistic-f32 at 6 ir ops per op (math_legalization); source_to_low reduce_expansion up to 35 (v5 mxfp4_v5_w1_verify_k_batch view.load) and 56 (v2 w2_zskip_verify_k4 view.store) low ops per source op (1512 matches in v5, 6077 in v2). audit these lowerings before copying them into v6.

## 5. loom-compile-report suggest summary

- v5 report: 7 investigations / 1733 matches: amdgpu.lds_ssa_use_serialization (3, example mxfp4_v5_w1_verify_k: 37 full drains on ds_read_b32 consumers), amdgpu.residency_cliff lds (6), amdgpu.residency_cliff vgpr (4), amdgpu.nondefault_wave_size (10, all wave64 vs target default 32), amdgpu.lds_bank_service (2), lowering.reduce_expansion source_to_low (1512) + math_legalization (196).
- v2/v3 report: 10 investigations / 6444 matches: vector.compare_componentwise_bank_state (36), math.use_native_fastmath afn (gdp_step rsqrt), amdgpu.lds_ssa_use_serialization (3), amdgpu.residency_cliff vgpr (15), amdgpu.nondefault_wave_size (23), amdgpu.residency_cliff lds (5), amdgpu.spill_traffic (3: k8_ksplit 16 B store / 48 B reload, k16_ksplit, mxfp4_w1), amdgpu.single_subgroup_workgroup_communication (5), lowering.reduce_expansion (6077 + 276).
- note: all 33 of 34 kernels are wave64 while the gfx1151 target default is wave32 (nondefault_wave_size flagged on every wave64 kernel); only gdp_step is wave32. benchmark wave32 specializations before inheriting wave64 in v6.

## 6. verification and limits

checks run (all passed):
- both files compile rc=0 at target amdgpu:gfx1151 with --compile-report=details; peak rss 160 mib (v5) and 397 mib (v2/v3), under the 0.6 gib cap; nice -n 19; omp_num_threads=1; sequential; hip/rocr/cuda visible devices emptied on every invocation
- objdump -d --mcpu=gfx1151 rc=0 on both hsacos; kernel counts match export counts (10 and 24); readelf --notes rc=0 on both
- emitted instruction counts match report instruction_count per kernel (e.g. v5 k4: 2061 objdump = 2061 report)
- lds bytes agree between compile report and readelf notes for all 34 kernels (0 mismatches) after fixing a parser shift bug (readelf fields before .name belong to the upcoming kernel)
- branch target math verified against objdump's own target comments (target = pc + 4 + signed_offset*4; offsets print as unsigned 16-bit)
- loom-compile-report suggest rc=0 on both reports
- no repo files modified; no git commit/checkout; all scratch in /tmp/dissect_v6/10/; findings backed up to the session scratchpad

unverified / not exercisable from static cpu-only forensics:
- the 1.24-2.3x kt=16 regression magnitude itself: no runtime benchmarks were run (cpu-only mandate); the drain/serialization mechanism above is objdump-proven, the exact slowdown factor needs the #1048 benchmark harness
- mall thrash: no runtime performance counters; static evidence (loads per token decreased k8->k16, 2.6 -> 1.8 in loop bodies) argues against it as the primary cause
- actual achieved gb/s, tracks/s: not measured (no gpu touches allowed)
- bank-conflict service-round numbers (19 vs 15) are the compiler's silicon-calibrated static model, not hardware performance counters
- dynamic trip counts: loop bodies and drain counts are static; dynamic totals scale with the runtime bound k_dim/16 which was not executed

not exercised: gpu execution of any kernel (cpu-only mandate, /dev/kfd and /dev/accel untouched); runtime occupancy and achieved bandwidth; mall/l2 counter readings; wave32 recompile benchmarks (suggested but not run); numerical validation of the afn fastmath change for gdp_step; the v6 kernel itself (does not exist yet at b33e25d).
