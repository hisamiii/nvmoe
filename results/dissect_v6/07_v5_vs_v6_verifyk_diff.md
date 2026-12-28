# forensic hunt 07: exact v5 -> v6 batched verify-k port diff + gdp tree-commit / conv-ring autopsy

- refs: v6 = `071000c` (`perf(v6): 1-CB megakernel fast path...`), audit ref = `6bf3226` (descendant of 071000c, carries `V6_VERIFY_K_AUDIT` in `engine/tlwu_spec.py:54`).
- method: pure source forensics. all files extracted read-only via `git show` into `/tmp/dissect_v6/07/`; no builds, no GPU (`/dev/kfd` untouched), no tracked file modified. line numbers below are exact for `071000c` unless marked `(6bf3226)`.
- safety: cpu-only, `nice -n 19` equivalent workload (grep/sed only), no compiles, scratch only in `/tmp/dissect_v6/07/` plus this report.

## 0. executive summary (read this first)

1. the `V6_VERIFY_K_AUDIT` (tlwu_spec.py:54-120) is directionally right but materially imprecise on 3 of 5 components. source-verified corrections:
   - shk2_4w dense: the k=1 kernel `sfc_bf16_shk2_gemv` ALREADY has an `n_tokens` launch param, `grid.y = n_tokens`, and per-token x/y indexing in its body (nc16_sfc_bf16.loom:3890-4029+). the audit's "per-token x indexing unverified" is resolved by source reading: indexing exists. what is missing is only a kt-blocked (1x weight read) variant for performance, plus gpu bit-exactness validation.
   - huf_pair routed w1/w2: the v6 kernels `sfc_mx4_huf_pair_w1` / `_w2_zskip` / `_w2_rm` ALREADY expose `n_tokens` as `grid.z` with per-token buffer views (nc16_sfc_mxfp4.loom:2407+, 3062+, 2585+; views verified in body). what is missing is the C++ `IsV6Slab` branch in `VkDispatchUniqueExpertsW1W2` and (for 1x weight read) v5-style token-bucketed batch kernels.
   - lm_head penumbra: structurally WIRED already. `VkRecordFinalReadoutAndLmHead` (nc16_decode_step.cc:8453-8632) dispatches every phase-b kernel with `grid.y = k_cur`, and all `nc16_penumbra_*` exports are token-batched (nc16_penumbra_lmhead.loom:637-1491). residual risk is only the v5 `vk_lmh_screen_k4/8/16` screen kernels reading v6 `pen_q4_nib` (unverified without gpu; native `pen_screen` fallback exists).
   - hard blockers that are real: dwz-48 dense w2 (hard reject `n_tokens != 1` at nc16_decode_step.cc:3051, kernel has no token axis) and the missing `IsV6Slab` branch in `VkDispatchUniqueExpertsW1W2` (v6 slabs fall into the v3 `W2_RAW_KM` fallback at :8223, which either errors at :8227 or misdispatches v3 kernels on v6 slab layouts).
2. gdp autopsy: the bug in `draft_minmax.cc:1766-1866` is real as a code defect (4 distinct bugs, detailed in section 4) but it is DEAD CODE at 071000c: `DraftMinmaxEngine::VerifyGreedy`/`VerifyStochastic` have zero callers tree-wide (git grep across runtime/, engine/, tests/). the live gpu path `nc16_decode_verify_commit` (nc16_decode_step.cc:12813-12900) is correctly wired. the "unwired fix" `GdpTreeWy::CommitPath` (gdp_tree_wy.cc:324-336) is confirmed unwired (referenced only by gdp_tree_wy.cc/h + tests/test_gdp_tree_wy.cc) and is itself S-only: it does not solve the conv-ring problem either.
3. 1-CB: neither v5 nor v6 verify-k runs in 1-CB. both use the same multi-submit pipelined `Vk*` path (~1 + 28 submits per verify, plus mid-layer submits on cold expert misses). the reusable 1-CB (`cached_1cb`) exists only in the k=1 path `nc16_decode_step_token` (:11767+, gated on zero cold misses). a true `gpu_submits=1.0` verify-k needs gpu-side routing + zero cold misses + one reusable CB, spec in section 5.

## 1. complete v5 verify-k inventory (source-verified)

### 1.1 dedicated v5 verify-k kernels (kernels/gpu/nc16_verify_k_v5.loom, 10 exports)

loaded only when `enable_suffix_spec and archive.is_v5` (engine/model_engine.py:1080-1091, hsaco `nc16_verify_k_v5.hsaco`).

| export | def line | grid | launch(...) abi (abridged, verbatim order) | token handling |
|---|---|---|---|---|
| nc16_tans_bf16_v5_verify_k4 | V5:1001 | (wg_x, wg_y, 1) wg=64 | (n, k, n_tokens, stream_len, add_flag, shift_mode, base_len, x, lut, meta2, grp_base, base_vec, stream, sm6, y) | kt=4 token blocks; y view [n_tokens, n_dim] f32 (V5:1231) |
| nc16_tans_bf16_v5_verify_k8 | V5:1327 | same | same | kt=8; y [n_tokens, n_dim] (V5:1609) |
| nc16_tans_bf16_v5_verify_k16 | V5:1789 | same | same | kt=16; y [n_tokens, n_dim] (V5:2175) |
| nc16_tans_bf16_v5_verify_ksplit_k4 | V5:2523 | (wg_x, k_split, wg_z) wg=64 | (n, k, n_tokens, stream_len, shift_mode, base_len, x, lut, meta2, ks_meta, grp_base, base_vec, stream, sm6, partial) | partial view [n_tokens, k_split, n_dim] f32 (V5:2805); ks_meta [k_split, n_dim, 2] i32 |
| nc16_tans_bf16_v5_verify_ksplit_k8 | V5:2826 | same | same | partial [n_tokens, k_split, n_dim] (V5:3160) |
| nc16_tans_bf16_v5_verify_ksplit_k16 | V5:3193 | same | same | partial [n_tokens, k_split, n_dim] (V5:3631) |
| nc16_mxfp4_v5_w1_verify_k | V5:4003 | (32, max_u, 1) wg=128 | (n_tokens, n_slots, n_experts, meta_rows, total_grps, stream_u16_len, lat_in, u_tok_cnt, u_tok_ids, u_slot_ids, exp_desc, lut, w1_meta, w1_orig_col, w1_gb, w1_stream, w1_scales, h_out) | m<=16 tokens per unique expert via u_tok_ids/u_slot_ids [max_u,16] i32; h_out view [n_tokens, n_slots, 4096] f32 (V5:4143); 1x weight decode |
| nc16_mxfp4_v5_w2_zskip_verify_k | V5:5274 | (8, 1, 1) fixed, loops m_cnt inside | (n_tokens, n_slots, m_cnt, total_sc_rows, total_grp64, total_col_len, stream_u16_len, base_e8m0, h_in, u_tok_ids, u_slot_ids, u_weights, lut, w2_scales, w2_grp64, w2_col_len, w2_stream, slot_out) | union-active across m<=16; slot_out [n_tokens, n_slots16, 768] (V5:5563); 5120 B LDS |
| nc16_mxfp4_v5_w1_verify_k_batch | V5:6611 | (32, n_items, 1) wg=128 | (n_tokens, n_slots, max_u, total_sc_grps, lat_in, u_tok_ids, u_slot_ids, batch_desc, lut, slab_pool, w1_scales, h_out) | 1-dispatch batched over n_items experts; batch_desc [n_items, 16] i32 (64 B descriptors, field [15]=m_cnt); h_out [n_tokens, n_slots, 4096] (V5:6758) |
| nc16_mxfp4_v5_w2_zskip_verify_k_batch | V5:7389 | (8, n_items, 1) wg=128 | (n_tokens, n_slots, max_u, total_sc_rows, h_in, u_tok_ids, u_slot_ids, u_weights, batch_desc, lut, w2_scales, slab_pool, slot_out) | batch_desc [n_items,16] i32, field [10]=m_cnt; slot_out [n_tokens, n_slots16, 768] (V5:7682) |

### 1.2 v5 k=1 kernels reused with token grid dims (kernels/gpu/nc16_tans_v5.loom)

- `nc16_tans_bf16_v5` (T5:1607) and `_w64` (T5:1823): `grid.y = n_tokens`, y view [n_tokens, n_dim] f32; add_flag 0=write, 1=y+=acc, 2/3=clamped_relu2 variants. used as the n_tokens>1 fallback in `DispatchDenseLinearEx` (nc16_decode_step.cc:2833-2849).
- `nc16_tans_bf16_v5_ksplit` (T5:2242, grid.z = n_tokens, partial [n_tokens, k_split, n_dim]) + `nc16_tans_bf16_v5_ksplit_combine` (T5:2488, grid.y = n_tokens) + `nc16_tans_bf16_v5_build_ksplit` (T5:2041, load-time checkpoint builder, ks_meta [k_split, n, 2] i32).
- `nc16_tans_mxfp4_v5_w1` (T5:3295, grid (32, n_slots, n_tokens), h_out [n_tokens, n_slots, 4096]), `_w2_zskip` (T5:3601, grid (8, n_slots, n_tokens), slot_out [n_tokens, n_slots16, 768]), `_w2_rm` (T5:4311, grid (12, n_slots, n_tokens)).
- `nc16_tans_mxfp4_v5_w2_combine` (T5:4637, grid.y = n_tokens, [T,S,768] -> [T,768]) and `_w2_combine_rmsnorm` (T5:4684, grid.y = n_tokens).
- `nc16_tans_e8m0_v5_decode` (T5:2669, grid over items, sc_desc [n_items,6] i32) and `_batch` (T5:5123, batch_desc [n_items,16] i32): token-independent scale decode.

### 1.3 v2/v3 verify-k suite (kernels/gpu/nc16_verify_k.loom, 24 exports) -- wired handles vs unwired

wired (handles in engine/runtime_bridge.py:1394-1500, assignments engine/model_engine.py:1925-1977): `nc16_tans_bf16_verify_k4/8/16` (VK:1007/1244/1565), `nc16_tans_bf16_w2_zskip_verify_k4/k8` (VK:3287/3611, partial [n_tokens, k_split, n_tiles, 12, 64] f32), `nc16_mxfp4_w1_verify_k` (VK:4994, grid (32, max_u, 1), u_tok_ids indirection, h_out [n_tokens, n_slots, 4096], plus u_cnt/u_col compaction scratch [max_u,32] and [max_u,32,128] i32), `nc16_mxfp4_w2_raw_verify_k` (VK:6075), `nc16_lm_head_verify_k4/8/16_screen_q4` (VK:6956/7331/7918), `nc16_lm_head_verify_k_eval_tau` (VK:9997), `_collect_union` (VK:10200), `_tans_eval_union` (VK:10281).

present in .loom but UNWIRED (no C++ handle): `nc16_moe_group_experts_k` (VK:4095, 1-wave64 deterministic gpu expert grouper producing u_count/u_eids/u_tok_cnt/u_tok_ids/u_slot_ids/u_weights), `nc16_gdp_step_verify_k` (VK:6542, sequential-causal k-token gdp step, n_steps 1..64, optional per-step conv/state snapshots [max_steps, 3, 16896] and [max_steps, 24, 64, 128], claims 0.0-drift rollback), `nc16_tans_bf16_verify_k` general (VK:2054), ksplit variants (VK:2543/2733/2955) + `nc16_tans_bf16_ksplit_combine_clamped_relu2` (VK:3243), `nc16_tans_bf16_verify_k16w` (VK:10812), rb2 variants (VK:11808/12695, comments claim "measured and not dispatched", 1.6-3.1x slower).

### 1.4 v5 verify-k C++ wiring and submit map (nc16_decode_step.cc, 071000c)

- dense: `DispatchDenseLinearEx` v5 SHIFT_K2 branch selects `vk_bf16_v5_k4/k8/k16` for n_tokens>1 (:2799-2831, grid (n_grp, ceil(K/kt), 1), sc[7] = {n_out, k_in, n_tokens, stream_words, add_flag, shift_mode, base_len}); v5 ksplit path via `DispatchV5KsplitStage1Ex/Stage2Ex` with scratch `vk.zskip_partial`, part_len = K * k_split * n_out * 4 (:2761-2779); w2_zskip batched via `vk_bf16_w2_zskip_k4/k8` writing per-token partials into `vk.zskip_partial` then a per-token combine loop (:2953-2991).
- moe: `VkDispatchUniqueExpertsW1W2` (:7640) `IsV5Slab` branch (:7654): chunks of <=10 unique experts, e8m0 scales via `tans_e8m0_v5_decode_batch` with 64 B per-expert descriptors sd[0..8] (:7670-7700), w1 via `vk_mxfp4_v5_w1_batch` grid (32, chunk, 1) sc[4] = {k_cur, topk, max_u, 640} with 64 B descriptors dp[0..15] = {n_alive, n_grp, u_idx, w1_base_e8m0, flags&SCATTER, stream_len/2, meta_off lo/hi, orig_col_off lo/hi, grp_base_off lo/hi, stream_off lo/hi, ci*64, m_cnt} (:7766-7800), w2 via `vk_mxfp4_v5_w2_zskip_batch` grid (8, chunk, 1). fused w1+w2 single call gated `archive_version == NC16_VERSION_V5` at :8926.
- gdp/dsa/stateful ops are NOT token-batched even on v5: `VkDispatchGdpStepSeq` (:7085-7132) loops t=0..n_steps-1, one `nc16_gdp_step` dispatch per token (grid (24,1,1)), updating conv state go.cv/ck/cq and S (go.s) in gdp_state_buf; `VkDispatchDsaMixer` (:7239+) loops per token for `dsa_kv_append_bf16` + `dsa_decode`; `VkDispatchReadStreamsRmsNorm`/`VkDispatchWriteStreams` (:6990-7036) loop per token.
- vk workspace layout (`ComputeVkWsLayout` :399-470): all slices K-major f32, e.g. streams K*3*3072*4, x_norm K*3072*4, h_lat K*768*4, h_act K*10*4096*4, slot_out K*10*32*768*4, zskip_partial K*32*3072*4, gdp_* per layer K-sized, u_tok_ids/u_slot_ids/u_weights/u_desc/u_w2_desc max_u*64 B, u_cnt max_u*32*4, u_col max_u*32*128*4, lmh_* K-sized. x passed to dense dispatches is contiguous f32 [K, dim] (x_len = k_cur*dim*4, e.g. :7138).
- submits: `nc16_decode_verify_k_ex` (:12607) = batch_begin, leading blocks, `SubmitAsync` (#1), then per-moe-block loop { `WaitSignal`; `VkRunMoeBodyAndChainTail` (:8634) which ends in `SubmitAsync` } over 28 moe blocks; on cold misses (n_miss>0) an extra mid-layer `SubmitAsync(device_only=true)` (:8975) overlaps NVMe io_uring. `SubmitAsync` increments `perf.gpu_submits` (:1060-1061). so v5 verify-k is multi-submit by design, NOT 1-CB.

## 2. exact v6 gap list (5 components + 1-CB), each verified against source

### 2.1 SHK2_4W dense linear (codec 5) -- dispatch nc16_decode_step.cc:2996-3028

- current code: requires `kernels.sfc_bf16_shk2_gemv`; sc[6] = {n, k, stream_words, add_flag, shift_mode, base_len}; bufs[9] = {x, lut, ist, orow, gb, base, s1, s2, y}; `Dispatch(kernels.sfc_bf16_shk2_gemv, wg, n_tokens, 1, ...)` -- grid.y = n_tokens already passed.
- kernel source (nc16_sfc_bf16.loom:3890): def takes (%n_out, %n_tokens); launch.config `workgroups(%wg, %n_tokens, %c1)`; body: `%tok = workgroup.id<y>`, `%tot_k16 = n_tokens * k16`, `%tok_k16 = tok * k16`, x view `view<[%tot_k16]x16xf32>` indexed `%x_v[%tok_k16 + j]` (:4027-4031+), y view `view<[%n_tokens]x[%n_dim]xf32>` with per-token load/store for add_flag (:4107-4129 region). per-token indexing EXISTS.
- what breaks if n_tokens > 1 today: nothing structural in this branch -- the audit's caveat is resolved by source reading. residual unknowns (unverified, no gpu): bit-exactness vs k=1 and the fact that grid.y=n_tokens re-reads the weight stream once per token (no 1x-weight-read kt blocking like the v5 verify_k kernels).
- needed for performance parity with v5: a kt-blocked SHK2_4W verify kernel (section 5, item A). functional port: $0 new kernels.

### 2.2 DWZ-48 dense/shared w2 (codec 10) -- dispatch nc16_decode_step.cc:3041-3093 -- HARD BLOCKER

- hard rejects: `n_out != 3072` (:3047), `n_tokens != 1` (:3051, "v6 DWZ-48 dense w2: n_tokens must be 1 (single-token x/combine)"), `y_buf != ws_buf` (:3055). the real v6 model stores dense/shared w2 as DWZ-48, so verify-k k>1 fails at runtime here.
- kernel `nc16_dwz48_w2_zskip` (nc16_dense_w2_zskip.loom:1567): launch(k, stream_len, k_split, x, lut, col_off, base_col, stream, sm6, partial); NO n_tokens param; partial view `view<[%k_split]x12x4x64xf32>` = [k_split][3072] f32 (:1744); body tests `x[k] != 0` per column for a single token. combine `nc16_k1_ksplit_combine` (nc16_dense_w2_zskip.loom:1127): part view [ks, n_dim], single-token, no token axis.
- exact batched kernel needed: `nc16_v6_dwz48_w2_zskip_verify_k` with x view [n_tokens, k], partial out [n_tokens, k_split, 3072] f32 (grid.z = token blocks or inner token loop; template = v3 `nc16_tans_bf16_w2_zskip_verify_k4` VK:3287 whose partial is [n_tokens, k_split, n_tiles, 12, 64]). scratch: vk.zskip_partial is already K*32*3072*4 bytes (ComputeVkWsLayout :425) = exactly K * k_split(32) * 3072 * 4, so it fits with k_split=32. combine: reuse the existing per-token combine loop pattern (nc16_decode_step.cc:2978-2991) over per-token partial slices, or add a grid.y=n_tokens variant of `nc16_k1_ksplit_combine`.

### 2.3 HUF_PAIR routed expert w1/w2 -- `VkDispatchUniqueExpertsW1W2` nc16_decode_step.cc:7640-8370 -- HARD BLOCKER (C++ side)

- branch structure: `IsV5Slab` branch at :7654 (batched v5 kernels, section 1.4); then v3 `W2_RAW_KM` fallback at :8223 requiring `kernels.vk_mxfp4_w1`/`vk_mxfp4_w2_raw`, else `SetDecodeError("missing nc16_mxfp4_w1_verify_k / w2_raw_verify_k kernels")` at :8227. THERE IS NO `IsV6Slab` BRANCH (`IsV6Slab` defined at :3608, used only in the k=1 moe paths :4303/:4537/:4799).
- consequence on v6: v6 slabs fall into the v3 path. if the v3 verify_k hsaco is loaded (gate is `enable_suffix_spec`, NOT archive-gated, engine/model_engine.py:1063-1078) the v3 kernels misdispatch on v6 HUF_PAIR slab layouts (wrong field semantics/offsets); if not loaded, clean error at :8227. also the fused w1+w2 caller gate at :8926 is `n_hit > 0 && archive_version == NC16_VERSION_V5`, so v6 always takes the 3-call split path.
- kernel side (source-verified): `sfc_mx4_huf_pair_w1` (nc16_sfc_mxfp4.loom:2407) def (%n_slots, %n_tokens), grid (16, n_slots, n_tokens); body views: top_ids [n_tokens, n_slots] i32, lat_in [n_tokens, 24, 8, 4] f32 (= [n_tokens, 768]), exp_desc [n_experts, 8] i32 indexed by GLOBAL expert id, h_out [n_tokens, n_slots, 4096] f32, all indexed by %tok = workgroup.id<z> (:2426-2579). `sfc_mx4_huf_pair_w2_zskip` (:3062) grid (4, n_slots, n_tokens); views top_ids/top_w [n_tokens, n_slots], h_in [n_tokens, n_slots, 4096], slot_out [n_tokens, n_slots4, 768] (:3081-3417). `sfc_mx4_huf_pair_w2_rm` (:2585) same pattern. so a FUNCTIONAL v6 verify-k moe port needs only the C++ branch: stage top_ids/top_w as [K, topk], lat_in = vk.h_lat (already [K, 768] contiguous), h_out into vk.h_act ([K, topk, 4096]), call with grid (16, topk, K). cost: weight stream re-read once per token (grid.z = token).
- for the mission's "unique experts decoded ONCE for all tokens in 0..K-1 routing to them" (1x weight read): new v5-style token-bucketed batch kernels required (section 5, item C): `nc16_v6_huf_pair_w1_verify_k_batch` / `nc16_v6_huf_pair_w2_zskip_verify_k_batch` with u_tok_ids/u_slot_ids/u_weights [max_u, 16] indirection + 64 B batch descriptors, template ABIs = `nc16_mxfp4_v5_w1_verify_k_batch` (V5:6611) / `_w2_zskip_verify_k_batch` (V5:7389), reading v6 HUF_PAIR slab arrays (w1_orig_col/w1_gb/w1_stream; w2_scales_t/w2_grp64/w2_col_len/w2_stream per the sfc_mx4_huf_pair_* launch ABIs at :2413-2417 and :3068-3073). the gpu grouper `nc16_moe_group_experts_k` (VK:4095) that builds u_* lists exists but is unwired; the v5 C++ path builds the same lists on CPU (VkRunMoeBodyAndChainTail step 4, :8860-8872).

### 2.4 E8M0 scales -- works unchanged, no new kernel needed

- scale decode is token-independent (per-expert weight metadata). v6 k=1 path already reuses v5 e8m0 kernels for E8M0_SC8 payloads: `DispatchMoeV6E8m0Scales` (nc16_decode_step.cc:3693) requires `kernels.tans_e8m0_v5_decode`; engine/model_engine.py:1040-1043 comment confirms "v6 MoE reuses the v5 wave64 e8m0 scale decode kernels ... for its E8M0_SC8 scale payloads"; `nc16_k1_e8m0_v5_batch` (nc16_k1_moe_mix.loom:594, grid (n_items,1,1), launch(out_total_bytes, slab_bytes, sc_desc, dense, slab, ws)) is item-batched over experts with no token axis.
- for verify-k unique-expert lists: call the same kernels once per unique expert (chunked), exactly like the v5 branch does at :7670-7700. the audit's "missing" status means only "no standalone v6 e8m0 verify kernel inside nc16_verify_k*.loom", which is irrelevant because scale decode rides inside the expert dispatch and never sees tokens.

### 2.5 lm_head penumbra -- structurally wired; audit "missing" not confirmed

- `VkRecordFinalReadoutAndLmHead` (nc16_decode_step.cc:8453-8632), pen_ready + GREEDY_CS branch: phase A screen via `vk_lmh_screen_k4/8/16` (handles = `nc16_lm_head_verify_k4/8/16_screen_q4`, VK:6956/7331/7918) grid (n_sh, ceil(K/kt), 1) reading pen_q4_nib once across all k_cur tokens (:8485-8516), else native `pen_screen` grid (n_sh, k_cur) (:8517-8533); phase B: `pen_eval_tau` grid (64, k_cur) (:8536-8553), `pen_collect` (64, k_cur) (:8554-8565), `pen_eval_ids` (wgs, k_cur) (:8566-8583), `pen_fallback_scan` (n_sh, k_cur) (:8584-8601), `pen_argmax` (k_cur, 1, 1) (:8602-8617). all `nc16_penumbra_*` exports are token-batched with per-token workspace views (nc16_penumbra_lmhead.loom:637-1491, e.g. ub [n_tokens, v_dim], surv_ids [n_tokens, max_s], out_id [n_tokens]).
- residual risk (unverified without gpu): whether the v5 Q4_G128 CS screen kernels (`vk_lmh_screen_k*`) read the v6 pen_q4_nib/pen_rad layout bit-exactly. the .penumbra sidecar does contain a Q4_G128 phase-A screen (engine/tlwu_spec.py `PenumbraScreenLmHead` loads q4 nibbles + fp16 scales), so the wiring is plausible; the native `pen_screen` fallback exists if they mismatch. non-pen fallback at :8620-8629 dispatches dense output.weight via `DispatchDenseLinearEx(..., k_cur, ...)` (codec-dependent).

### 2.6 1-CB reusable graph for verify-k -- currently multi-submit on BOTH v5 and v6

- submit/wait map for one `nc16_decode_verify_k_ex` call (k_init tokens, 28 moe blocks, no cold misses): submit #1 after leading non-moe blocks + first step A (:12700-12712); then per moe block: `WaitSignal(pending_sig)` (:12716) -> `VkRunMoeBodyAndChainTail` -> `SubmitAsync` at its tail (:9020) = 28 more submits. with cold misses: +1 `SubmitAsync(device_only=true)` per affected layer (:8975) to overlap io_uring, then a second batch_begin for the miss experts (:8993). total ~29 submits (no misses) to ~57 (all layers miss). `perf.gpu_submits` counts each (:1061).
- the reusable 1-CB mechanism (`nc16_hal_batch_begin_reusable` / `nc16_hal_batch_finalize_reusable` / `nc16_hal_reusable_submit_async`, `cached_1cb` keyed by mode/ablit/cs_margin) exists ONLY in `nc16_decode_step_token` (:11767+, use at :11900-11933, record at :12239-12260), gated on `can_chained_1cb` (:11880-11885: consec_zero_miss_layers >= 28, k1 kernels, dyn dsa kernels, kv bounds). verify-k never uses it.
- why verify-k cannot be 1-CB today: (a) per-layer CPU routing in `VkRunMoeBodyAndChainTail` step 1 (:8646-8700) memcpy's h_lat/router_logits from the host-mapped vk workspace after `WaitSignal` -- a CPU sync point per layer; (b) cold-miss NVMe fetches require CPU waits between GPU batches; (c) mid-layer truncation (OmniSuffix/SuffixTrie, :8702-8756) is CPU-side.
- path to true `gpu_submits = 1.0`: gate verify-k on zero cold misses (all unique experts resident, same spirit as `can_chained_1cb`), move top-10 routing to GPU (`nc16_moe_route_top10`, nc16_dsa_decode.loom:655, grid (n_tokens,1,1), or `nc16_k1_gpu_route_top10`, nc16_k1_moe_mix.loom:2639), disable/defer mid-layer truncation, and record the whole verify into one reusable CB keyed by (mode, abliterate, cs_margin, k_cur, token_pos_start). note `nc16_gdp_step_verify_k` (VK:6542, sequential-causal k-step gdp with optional snapshots) exists unwired and would remove the per-token gdp_step submit loop inside the CB.

## 3. line-by-line diff: draft_minmax.cc:1766-1866 vs gdp_tree_wy.cc:324 (the "unwired fix")

buggy code (identical block in `VerifyGreedy` :1776-1786 and `VerifyStochastic` :1826-1836):

```
1777  if (gdp_ring && live_gdp_state && gdp_state_bytes > 0 &&
1778      gdp_ring->AnchorValid()) {
1780    const uint32_t n_acc_inputs = res.accepted_draft_count + 1u;
1781    const uint32_t k_drafted = prop.num_nodes;
1782    if (n_acc_inputs < k_drafted || res.took_sibling_branch) {
1783      res.gdp_rolled_back = true;      // set BEFORE the commit, from counts
1784      stats_.gdp_rollbacks++;
1785    gdp_ring->CommitOrRollback(live_gdp_state, gdp_state_bytes, n_acc_inputs,
1786                               k_drafted);   // return value DISCARDED
```

the fix (gdp_tree_wy.cc:324-336, `GdpTreeWy::CommitPath`):

```
324  int GdpTreeWy::CommitPath(const int32_t* path, uint32_t n_path,
325                            float* live_state, uint64_t state_bytes) const {
330    std::memcpy(live_state, anchor_.data(), StateBytes());   // restore anchor
331    for (uint32_t i = 0; i < n_path; ++i) {
332      if (path[i] < 0 || path[i] >= n_nodes_) return -EINVAL;
333      SeqApplyNode(live_state, nodes_[path[i]]);              // replay ACCEPTED PATH
334    }                                                         // in exact sequential op order
```

semantic diff:

| aspect | draft_minmax.cc:1785 call | gdp_tree_wy.cc:324 CommitPath |
|---|---|---|
| accepted set | linear prefix: ring slots 0..n_acc_inputs-1 in RECORDING order (gdp_ring.cc:376-424 replays `ApplySlotToState(live, t)` for t < n_accepted) | root->leaf PATH via parent pointers (BuildPath :287-300), node order independent of recording order |
| k_drafted | prop.num_nodes = ALL tree nodes incl. siblings (draft_minmax.h:138) | n_path = accepted path length only |
| op order | ApplyRawToLayer (gdp_ring.cc:192-281) | SeqApplyNode (gdp_tree_wy.cc:180-215), documented to mirror ApplyRawToLayer fp order exactly |
| conv state | NOT replayed (see bug 2 below) | NOT replayed either (StateElems = layers*heads*k_dim*v_dim, S only, gdp_tree_wy.cc:36-38) |
| rc handling | discarded | returns -EINVAL on bad path (but caller must check) |
| wired? | called (but see reachability, bug 4) | NO references outside gdp_tree_wy.cc/h + tests/test_gdp_tree_wy.cc |

## 4. gdp tree-commit + conv-ring bug autopsy (4 distinct bugs)

bug 1 -- tree acceptance committed through a linear ring. `CommitOrRollback` (gdp_ring.cc:376-424) replays a linear prefix of ring slots; tree acceptance is a root->leaf path (`res.accepted_nodes[]`, produced by `VerifyTreeGreedyExact` draft_minmax.cc:329-374) in tree-index order. `k_drafted = prop.num_nodes` counts every tree node including rejected siblings. result: wrong (k,v,alpha,beta) sequence applied, or -EINVAL when num_nodes > max_k. the tree-correct commit exists (CommitPath) but is unwired.

bug 2 -- conv-ring: CPU replay never advances the conv window. gdp layer state = S matrix + conv window (`LayerConvElems` = cv+ck+cq per layer, gdp_ring.cc:108-116; `LayerStateElems` = S + conv, :119-121). production config default `conv_width = 3` ("full S + cv/ck/cq (NemoChonk-95B)", gdp_ring.h:55) and engine/model_engine.py:595-606 builds the production ring without overriding conv_width, so conv state is live. ring slots record ONLY (k_t, v_t, alpha_t, beta_t) (`RecordDraftDelta` gdp_ring.cc:162-190); `ApplyRawToLayer`/`ApplySlotToState` (gdp_ring.cc:192-313) write only the S region (`S = layer_state_ptr + h*K*V`) and never touch the conv region. so after a partial-accept CPU rollback: S = anchor + accepted steps, conv window = anchor (stale) -> live state != pure K=1 state. the K=1 ground truth advances conv: the gpu step kernel maintains cv/ck/cq in place (`VkDispatchGdpStepSeq` nc16_decode_step.cc:7085-7132 binds go.cv/go.ck/go.cq plus conv weights b.gdp_v_conv1d/k_conv1d/q_conv1d). test coverage gap: tests/test_draft_minmax.cc:236-243 sets `gcfg.conv_width = 0` (S-only) and its ground truth `ApplyStepDirect` shares the same S-only blindness, so the "0-ULP memcmp == 0" test structurally cannot catch this bug.

bug 3 -- unchecked return + wrong k_drafted + unrecorded slots on the gpu path. the rc of `CommitOrRollback` is discarded at draft_minmax.cc:1785 and :1835. `k_drafted = prop.num_nodes` is the proposal node count, not the executed step count (the correct gpu-path value is `c->vk_last_k_init`, nc16_decode_step.cc:12868-12874, which also CHECKS rc at :12875). on the gpu verify path the ring records NO slots at all: `nc16_decode_verify_k_ex` calls only `BeginSpecStep` (:12648) and there are no `StepAndRecord`/`RecordDraftDelta` callers in nc16_decode_step.cc -- so a CPU replay there would apply stale or zeroed slots silently (rc = 0, no error).

bug 4 -- reachability (honest correction of the mission premise). `DraftMinmaxEngine::VerifyGreedy` (draft_minmax.cc:1766) and `::VerifyStochastic` (:1817) have ZERO callers at 071000c: git grep across runtime/, engine/, tests/ finds only the definitions and the declarations (draft_minmax.h:518/528). the c api wrappers `nc16_draft_minmax_verify_tree_greedy/stochastic` (draft_minmax.cc:2093-2150) call only the free functions `VerifyTreeGreedyExact`/`VerifyTreeStochasticExact`. production gdp rollback on the gpu verify path goes through `nc16_decode_verify_commit` (nc16_decode_step.cc:12813-12900), which is correctly wired: `CommitOrRollback(gdp_state_host, gdp_state_bytes, n_accepted_inputs, c->vk_last_k_init, nullptr, gpu_replay, c)` with `gpu_replay -> VkDispatchGpuReplaySteps` (:12860-12875, re-runs the real step kernels so conv state is reproduced), rc checked, plus the `VkReplayGdpRollback` memcpy+gpu-replay fallback (:12876, :9023-9029). so the draft_minmax.cc defect is live code but dead path at this commit; it becomes live the moment any caller invokes VerifyGreedy/VerifyStochastic with a ring attached (e.g. a CPU-only draft engine).

patch spec (make linear and tree verify-k 100% bit-exact to K=1):

- linear, gpu path: already correct via `nc16_decode_verify_commit`; keep it the only commit path.
- linear, cpu ring (if VerifyGreedy must be used): (a) pass k_drafted = executed steps, not prop.num_nodes; (b) pass an ext_replay hook that re-runs the accepted steps through the SAME full step function as forward (gpu: `VkDispatchGpuReplaySteps`; cpu: a full layer step that includes the conv window), or extend `RecordDraftDelta` to also record raw pre-conv q/k/v inputs per slot and extend `ApplySlotToState` to advance the conv region with identical op order; (c) check the return code; (d) set `res.gdp_rolled_back` from what the commit actually did, not from counts; (e) add a conv_width=3 test whose ground truth is a full step (not `ApplyStepDirect`).
- tree: wire `GdpTreeWy` into the verify flow -- `BeginTree(live_state)` at anchor time, `AddNode(parent, k, v, alpha, beta)` per drafted node (extend nodes to also store raw pre-conv inputs), then at commit call `CommitPath(accepted_nodes, accepted_path_len, live_state, bytes)` which restores the anchor and replays the accepted path in exact sequential op order (bit-exact vs K=1 by construction for the S matrix); additionally replay the conv window along the accepted path (CommitPath today is S-only and does NOT fix bug 2). gpu alternative: replay the accepted path node-by-node through `VkDispatchGdpStepSeq` with per-node inputs.

## 5. minimal neon build plan (.loom exports vs C++ wiring)

new .loom exports (performance-critical, 1x weight read across K tokens):

| # | export (suggested name) | template ABI | est LOC |
|---|---|---|---|
| A | `nc16_v6_shk2_verify_k{4,8,16}` (or one kt-parametrized export) | `nc16_tans_bf16_v5_verify_k16` (V5:1789-2516, ~730 lines) with SHK2_4W stream layout of `sfc_bf16_shk2_gemv` (nc16_sfc_bf16.loom:3898-3902: ist/orow/gb/base/s1/s2 + sm6) | 600-900 each |
| B | `nc16_v6_dwz48_w2_zskip_verify_k` | `nc16_dwz48_w2_zskip` (nc16_dense_w2_zskip.loom:1567) + token axis of `nc16_tans_bf16_w2_zskip_verify_k4` (VK:3287); x [n_tokens, k], partial [n_tokens, k_split, 3072] f32 | 300-500 |
| B2 | optional `nc16_k1_ksplit_combine` grid.y=n_tokens variant | nc16_dense_w2_zskip.loom:1127 | ~100 (or reuse per-token combine loop, $0) |
| C | `nc16_v6_huf_pair_w1_verify_k_batch` + `nc16_v6_huf_pair_w2_zskip_verify_k_batch` | `nc16_mxfp4_v5_w1_verify_k_batch` (V5:6611) / `_w2_zskip_verify_k_batch` (V5:7389): u_tok_ids/u_slot_ids/u_weights [max_u,16], batch_desc [n_items,16] i32, h_out [n_tokens, n_slots, 4096] / slot_out [n_tokens, n_slots16, 768]; slab arrays per `sfc_mx4_huf_pair_w1` (:2413) / `_w2_zskip` (:3068) launch ABIs | 800-1200 each |
| D | e8m0: NONE | reuse `nc16_k1_e8m0_v5_batch` / `tans_e8m0_v5_decode_batch` (token-independent) | 0 |
| E | lm_head: NONE | pen_* already token-batched; validate `vk_lmh_screen_k*` on pen_q4_nib or use `pen_screen` | 0 |
| F | optional: wire existing unwired `nc16_gdp_step_verify_k` (VK:6542) and `nc16_moe_group_experts_k` (VK:4095) instead of writing new ones | already in nc16_verify_k.loom | 0 new LOC, wiring only |

functional ($0 new kernel) alternatives, source-verified: SHK2_4W via existing `sfc_bf16_shk2_gemv` grid.y=n_tokens (section 2.1); HUF_PAIR via existing `sfc_mx4_huf_pair_w1/w2_zskip` grid.z=n_tokens (section 2.3) at the cost of re-reading weight streams K times. DWZ-48 has NO functional alternative -- the kernel has no token axis (section 2.2), so item B is mandatory.

C++ wiring (for Mistral, once neon writes the kernels):

1. `VkDispatchUniqueExpertsW1W2` (nc16_decode_step.cc:7640): insert `if (archive_version == NC16_VERSION_V6 && IsV6Slab(subset[0].hdr))` branch BEFORE the v3 fallback at :8223, mirroring the k=1 pattern at :4303-4312 (validate all slabs same-version, `V6SlotBase`, stage per-token top_ids/top_w [K, topk] and u_tok_ids/u_slot_ids/u_weights lists, fill 64 B batch descriptors, dispatch w1/w2 chunked by 10 like the v5 branch :7657-7660). also extend the fused-call gate at :8926 to include v6.
2. `DispatchDenseLinearEx` DWZ-48 branch (:3041-3093): lift the :3051 reject once kernel B exists; write per-token partials into `vk.zskip_partial` (already K*32*3072*4 B, :425); per-token combine loop per :2978-2991; keep or relax the :3055 y_buf==ws_buf rule deliberately.
3. `DispatchDenseLinearEx` SHK2_4W branch (:2996-3028): no change for the functional port; optionally select kernel A for n_tokens>1 mirroring the v5 selector at :2799-2831.
4. kernel loading: add v6 verify hsaco entries + `Nc16DecodeKernels` handles (engine/runtime_bridge.py:1394-1500) + assignments (engine/model_engine.py:1937-1977); note the existing v5 verify gate `enable_suffix_spec and archive.is_v5` (model_engine.py:1090) and the v3 `verify_k` gate that is NOT archive-gated (:1077) -- the latter is what allows v3 kernels to misdispatch on v6 slabs today.
5. gdp: implement the section 4 patch spec (wire `GdpTreeWy::CommitPath` for trees + conv-aware replay + rc checks).
6. 1-CB: implement the section 2.6 path (zero-cold-miss gate + gpu routing via `nc16_moe_route_top10` + one reusable CB), reusing the `cached_1cb` pattern from `nc16_decode_step_token` (:11900-12260).

## 6. verification log (checks actually run, all cpu-only, read-only)

- `git rev-parse 071000c 6bf3226` -> both resolve; `git merge-base --is-ancestor` -> 071000c is ancestor of 6bf3226. result: pass.
- `git ls-tree`/`git show` extraction of all primary sources to /tmp/dissect_v6/07/ -> all present (nc16_decode_step.cc 13370 lines, draft_minmax.cc 2203, gdp_tree_wy.cc 340, gdp_ring.cc 996, 12 .loom files, tlwu_spec.py 599, runtime_bridge.py, model_engine.py, test_draft_minmax.cc). result: pass.
- export census `grep -c 'export("'` per .loom -> verify_k 24, verify_k_v5 10, tans_v5 15, sfc_bf16 10, sfc_mxfp4 14, k1_moe_mix 10, k1_dense 6, penumbra 8, decode_ops 11, dsa_decode 3, gdp_decode 2, dense_w2_zskip 2. result: pass (matches child inventories).
- per-token indexing proof in `sfc_bf16_shk2_gemv` body (grep for %tok_k16 / x_v / y_v views, nc16_sfc_bf16.loom:4026-4129). result: per-token x and y indexing confirmed in source.
- per-token indexing proof in `sfc_mx4_huf_pair_w1`/`_w2_zskip` bodies (workgroup.id<z>, [n_tokens, ...] views, nc16_sfc_mxfp4.loom:2426-2579, 3081-3417). result: confirmed in source.
- `git grep -n "VerifyGreedy(\|VerifyStochastic(" 071000c -- runtime/ engine/ tests/` -> only definitions at draft_minmax.cc:1766/1817. result: zero callers confirmed.
- `git grep -ln "GdpTreeWy" 071000c` -> gdp_tree_wy.cc, gdp_tree_wy.h, tests/test_gdp_tree_wy.cc only. result: unwired confirmed.
- `git grep -n "BeginSpecStep\|StepAndRecord\|RecordDraftDelta" 071000c` -> only nc16_decode_step.cc:12648 (BeginSpecStep) outside gdp_ring/tests. result: ring slots never recorded on gpu path confirmed.
- conv layout chain read end-to-end: gdp_ring.h:55 (conv_width=3 default) -> gdp_ring.cc:108-121 (LayerConvElems/LayerStateElems) -> :162-190 (RecordDraftDelta records k/v/a/b only) -> :192-313 (ApplyRawToLayer/ApplySlotToState touch S only) -> model_engine.py:595-606 (production ring built without conv_width override) -> test_draft_minmax.cc:243 (test uses conv_width=0). result: conv-ring bug mechanism confirmed at source level; runtime impact not measured (no gpu, no builds).
- submit map traced through nc16_decode_verify_k_ex :12607-12760 + VkRunMoeBodyAndChainTail :8634-9021 + SubmitAsync :1060-1069 + cached_1cb usage :11900-12260. result: multi-submit structure confirmed; 1-CB exists only in k=1 path.
- two read-only explore subagents catalogued all 115 .loom exports with verbatim ABIs (results folded into sections 1-2). result: pass.

## 7. not exercised / unverified

- no gpu was touched: bit-exactness of `sfc_bf16_shk2_gemv` / `sfc_mx4_huf_pair_*` at n_tokens>1, of `vk_lmh_screen_k*` on v6 pen_q4_nib, and all kernel numerics claims (0-ULP etc.) are source-reading only, not measured.
- no builds or compiles ran; no tests executed (test files were read, not run).
- the v5 "32.26 ms = 124 tok/s full-accept" figure from the mission was not re-measured; it is treated as an unverified claim.
- tree-shaped verify-k on the gpu path (how target_logits_flat [num_nodes, vocab] is produced for trees) was not traced end-to-end.
- draft_minmax.cc bug runtime impact: not reproducible here because the buggy functions have no callers at 071000c (section 4, bug 4); impact assessment is static only.
- line numbers in `V6_VERIFY_K_AUDIT` were written against 6bf3226; at 071000c they shift by up to 4 lines (e.g. DWZ-48 reject :3051 at 071000c vs :3054 at 6bf3226). this report cites 071000c numbers.
