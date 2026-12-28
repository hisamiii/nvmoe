# arch track 04 blueprint: tree-structured speculative verification and hybrid gdp+dsa state rollback for nemochnonk-nano-95b-a7b (flowz13, gfx1151, 16 gib cap)

track: arch research 04 (tree spec + gdp rollback). cpu-only read-only research. all sources inspected at commit 071000c (v6) and 6bf3226 unless noted. no gpu/npu device was opened (HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES=""), no builds, no tracked repo file was modified. scratch scripts live in /tmp/arch_v7/04/.

## 0. executive summary and quantified recommendation

primary metric (modeled, calibrated against measured prior art, see section 8 for method and honesty notes): on this nvme-offloaded hybrid, the dp-optimal verification topology collapses to depth 1-2 linear chains, not wide trees.

- t=0 greedy, drafter top-1 acceptance p1=0.72 (exp-6 real-trace params), decode_cot_code nc16-v4: best round is 1 draft node (p=2 target positions), modeled 25.62 tok/s (39.0 ms/tok) vs k=1 baseline 24.79 tok/s (40.34 ms/tok), +3.4%. at p1=0.85 the optimum moves to 2 drafts: 28.81 tok/s, +16.2%.
- t=0.7 sampling, per-token rejection acceptance a1=0.65: best round is 1 draft, 24.58 tok/s, -0.9% vs k=1 (break-even); with cache-friendly forks a 2-node micro-tree reaches 26.44 tok/s, +6.7%. at a1=0.85: 2 drafts, +16.2%.
- trees with generic cold forks never beat k=1 at any node budget w in 4..16 (best exactly-w tree is still -18% to -65% vs k=1). trees only beat the same-w linear chain, by +0% (w=4) to +15.6% (w=16) at t=0 p1=0.72, and only when forks are cache-friendly (shared experts, delta m_cold <= 20 mib) do exactly-w trees approach k=1 (w=4: 25.13 tok/s, +17.2% vs chain, still +1.4% vs k=1).
- wide trees are catastrophic, reproducing prior art exp 6: w=12 chain modeled 11.17 tok/s (-55% vs k=1); prior art measured opttree w12 at 15.98 tok/s (-36%).
- gdp rollback is not the binding constraint. the full 32-layer gdp state (s matrices + short-conv ring buffers cv/ck/cq) is exactly 30.19 mib fp32 (15.09 mib bf16). rollback buffers cost 33.6-57.4 mib ram depending on k and precision (section 2), and rollback time is 0.15 ms snapshot + 0.20 ms restore + about 1 ms per replayed accepted step (unverified param, sensitivity section 8), under 1% of a 40-400 ms verify step. the binding constraint is the nvme cold-expert union m_cold(w), measured near-linear in node count (1.00x, 2.01x, 3.02x, 4.04x, 6.10x, 8.15x, 12.14x, 16.05x for k=1..16).
- root cause found in existing code (section 3.3): DraftMinmaxEngine::VerifyGreedy/VerifyStochastic wire tree verification into the chain-style GdpSpecRing::CommitOrRollback, which replays ring slots 0..n-1 in recording order. for a tree with an accepted sibling branch that is not the accepted root-to-leaf path, so gdp state is corrupted on sibling accepts. the path-aware commit (GdpTreeWy::CommitPath or gpu replay over the accepted path) exists but is not wired for trees. additionally the cpu replay path never advances the short-conv rings; production avoids this only because it replays on gpu.
- v6 status: at 071000c all v6 multi-token verify-k kernels are missing (engine/tlwu_spec.py V6_VERIFY_K_AUDIT: dense SHK2_4W, DWZ-48 w2, HUF_PAIR experts, E8M0 scales, Penumbra lm_head), so v6 today verifies with the sequential k=1 path, which is bit-exact and rollback-free by construction (rejected drafts are never stepped). any k>1 or tree verify on v6 requires new kernels first; the k=4/8/16 verify_k kernels that do exist (kernels/gpu/nc16_verify_k.loom, nc16_verify_k_v5.loom) target v2/v3/v5 archives.

## 1. primary sources inspected

- git show 071000c:runtime/nc16_decode_step.cc (13,370 lines) and .h (720 lines): decode step, verify-k C API, gdp state offsets gdp_offs[32] with s/cv/ck/cq slices, dsa_hot_kv_buf [8][2][max_hot_kv_tokens][256] f32, ComputeVkWsLayout (nc16_decode_step.cc:399-472), verify_k snapshot comment "Snapshot FP32 GDP state (30.19 MiB -> 0.15 ms)" (about line 12646), VkReplayGdpRollback + VkDispatchGpuReplaySteps (about lines 9019-9046), perf counters verify_k_gdp_rollbacks / verify_k_dsa_rollbacks.
- git show 071000c:runtime/gdp_ring.h/.cc: GdpSpecRing (level-1 speculative rollback ring) and GdpEditRing (level-2 prompt-edit ring). exact size formulas at gdp_ring.cc:104-150, recurrence at :192-281, CommitOrRollback at :376-424, AlgebraicReverseStep at :426-549.
- git show 071000c:runtime/gdp_tree_wy.h/.cc: GdpTreeWy tree-WY with verified 0-ULP fallback and CommitPath. size formulas at gdp_tree_wy.cc:33-56.
- git show 071000c:runtime/draft_minmax.h/.cc (2,203 lines): DraftMinmaxEngine::VerifyGreedy/VerifyStochastic (lines 1766-1866), DeltaProductTreeVerifyExact (line 533, Twig-style tree-WY), DsaKvRollbackRing::CommitOrRollback/CommitOrRollbackTree (lines 779-847), BatchExpertUnionLayer (line 853+), DraftTreeProposal (1..16 nodes).
- git show 071000c:runtime/spec2026.h/.cc (1,885 lines): tree verifiers VerifyTreeStochasticFullDist/Block/Hier, builders DDTree/Arbora/Pando/SABA/ValuSpec/HSD, T-GaaD stub.
- git show 071000c:runtime/ssd_kv_pager.h/.cc: DSA KV pager, page format, checkpoint disk format.
- git show 071000c:runtime/dsa_exact_prune.h/.cc: exact DSA top-k with Canopy page pruning and Penumbra 4-bit token pruning.
- git show 071000c:kernels/gpu/: nc16_gdp_decode.loom (545 lines), nc16_dsa_decode.loom (863 lines), nc16_verify_k.loom (13,258 lines, batched k=4/8/16 suite incl. nc16_gdp_step_verify_k "sequential-causal k-token gdp step with 0.0-drift exact rollback, 1x state/conv_w/hist load, supports read-only replay rollback and full intermediate snapshots").
- git show 6bf3226:engine/tlwu_spec.py (599 lines): tlwu Q3_G64 drafter wire, V6_VERIFY_K_AUDIT, TlwuSpeculativeDriver (drafts k=4/8/16 chains, block-16, top_k=32, taps at sublayers [5,21,39,57]+72, tap_dim 3072).
- results/frontier_spec_2026.md, results/SPEC_BEYOND_SUFFIX_2026.md, results/DFLASH2_PRUNE_SHOOTOUT.md, results/frontier_synthesis_v5.md: measured hardware anchors (m_cold(k), T_step(k), live #884 verify-k gpu scaling, drafter latency, exp-6 tree showdown, nvme-sequoia admission rule, k=1 caching theorem).
- papers verified against primary arxiv abs pages: 2211.17192 (Leviathan et al, speculative decoding, ICML 2023), 2302.01318 (Chen et al, speculative sampling), 2406.16858 (EAGLE-2 dynamic draft trees), 2402.12374 (Sequoia DP tree optimization + hardware-aware), 2608.01651 (Twig, HPCA 2027, parallel tree verification for hybrid-attention LLMs, 82-99x transient state memory reduction), 2608.20961 (TreeWY, tree-structured WY transform of the gated delta rule; the paper itself states wider trees are "not yet a throughput win").

## 2. exact gdp recurrent state geometry and byte accounting

config (GdpSpecRingConfig defaults, gdp_ring.h:49-59; cross-confirmed by the production verify-k workspace layout ComputeVkWsLayout where gdp_k = k*9216 = 24 heads x 3 hh x 128 k_dim, gdp_v = k*4608 = 24 x 3 x 64, gdp_q = k*3072 = 24 x 128, gdp_beta = k*72 = 24 x 3, gdp_decay = k*24):

| quantity | value |
|---|---|
| gdp layers L | 32 (gdp_offs[32] in nc16_decode_step.h; frontier_spec_2026.md confirms 32 gated delta product layers, gdp_hh=3) |
| heads H | 24 |
| householders per token HH (gdp_hh) | 3 |
| k_dim K | 128 |
| v_dim V | 64 |
| conv_width | 3 (cv/ck/cq short-conv ring buffers) |
| hidden dim | 3072 (streams, x_norm, dsa_q=4096, dsa_k/v=256, router 512 experts top-10, h_lat 768, dense ffn 12288) |

per-layer elements: S = H*K*V = 196,608; conv = cv (H*HH*V*3 = 13,824) + ck (H*HH*K*3 = 27,648) + cq (H*K*3 = 9,216) = 50,688; layer total 247,296 elems.

exact byte sizes (formulas from gdp_ring.cc:104-150, independently recomputed by script and by scan subagent, all three agree):

| buffer | fp32 | bf16 |
|---|---:|---:|
| S only, 32 layers | 25,165,824 B = 24.00 mib | 12.00 mib |
| conv rings only, 32 layers | 6,488,064 B = 6.19 mib | 3.09 mib |
| full state (S+conv), 32 layers = StateBytes | 31,653,888 B = 30.1875 mib | 15.09 mib |
| one delta slot (k+v+alpha+beta) | 1,781,760 B = 1.699 mib | 897,024 B = 0.855 mib (bf16 k/v, fp32 alpha/beta) |
| GdpSpecRing total, max_k=4 | 36.98 mib | 18.52 mib (bf16/bf16) |
| GdpSpecRing total, max_k=6 | 40.38 mib | 20.23 mib |
| GdpSpecRing total, max_k=8 | 43.78 mib | 21.94 mib |
| GdpSpecRing total, max_k=12 | 50.58 mib | 25.36 mib |
| GdpSpecRing total, max_k=16 | 60,162,048 B = 57.38 mib | 28.78 mib |
| naive per-node full-state snapshots, w=8 | 241.5 mib | 120.8 mib |
| naive per-node full-state snapshots, w=16 | 483.0 mib | 241.5 mib |
| GdpTreeWy anchor (S only, no conv) | 25,165,824 B = 24.00 mib | n/a (fp32 only) |
| GdpTreeWy per node (k+v+alpha+beta+R+D) | 2,961,408 B = 2.824 mib | n/a |
| GdpTreeWy used at 16 nodes | 69.19 mib payload | n/a |
| GdpTreeWy allocated at max_nodes=64 | 204.75 mib reported, plus 96 mib of scratch buffers (work_a/work_b/scratch_a/scratch_b, 4 x StateElems) that the reported TotalRamBytes formula excludes, so real allocation is about 300 mib | n/a |
| DsaKvRollbackRing (8 layers, max_k=16, kv_dim=256) | about 1 mib + meta | n/a |
| verify-k workspace (ComputeVkWsLayout replicated, vocab 262144, page align 4096) | k=4: 21.28 mib, k=6: 31.91 mib, k=8: 42.54 mib, k=12: 63.81 mib, k=16: 85.07 mib | n/a |

answer to the track question "how many mib is k=8 snapshots of 32l gdp state": 8 x 30.19 = 241.5 mib fp32 (120.8 mib bf16) for full per-node snapshots; the delta-ring alternative is 30.19 + 8 x 1.70 = 43.78 mib fp32; the tree-WY alternative is 24.00 + 8 x 2.82 = 46.6 mib payload plus 96 mib scratch.

RAM tax context (measured, frontier_spec_2026.md 1.2): every 100 mib of extra drafter/rollback RAM costs +1.58 mib/tok of cold SSD traffic inside the 16 gib cap, so even the 57.38 mib fp32 ring costs about +0.9 mib/tok (about +0.7%) if it evicts experts; the bf16-state variant (28.78 mib at k=16) halves that. this is still small next to m_cold(1) = 122.9 mib/tok.

documented discrepancies found (flagged, not silently resolved):
- ARCHITECTURE_SPEC.md says 36 gdp mixers and ~15 mib gdp states; the code at 071000c has 32 gdp state layers and 30.19 mib fp32 full state (15.09 mib bf16). the spec document is stale relative to code; frontier_spec_2026.md agrees with code (32 layers).
- ssd_kv_pager default cfg gdp_state_bytes = 15,728,640 B (15.0 mib) matches neither the fp32 (30.19 mib) nor bf16 (15.09 mib) full-state formula; caller-supplied gdp_bytes controls the checkpoint format, so this default is inconsistent and should be fixed.
- ARCHITECTURE_SPEC.md says DSA KV is 256 B/tok/layer FP8; ssd_kv_pager.cc uses 512 B/tok/layer (K+V, head_dim 256, n_kv_heads 1, fp8), i.e. 4,096 B/tok across 8 layers, 32,768 B pages (64 tokens), 134,217,728 B (128 mib) hot pool = 4,096 pages, 4 gib SSD ring.
- the hot KV window in the decode step is f32 ([8][2][max_hot][256]), with max_hot_kv_tokens default 2048 in engine/model_engine.py and 4096 in nc16_decode_step.cc, i.e. 32-64 mib, not the ~128 mib / 64k tokens the spec describes.

## 3. the recurrence, why naive in-place update corrupts state, and exact rollback math

### 3.1 exact recurrence op order (gdp_ring.cc ApplyRawToLayer:192-281, fp32 state and deltas)

per layer l, per head h, state S[K][V]:
1. S[k][v] = S[k][v] * alpha[h] for all k,v (elementwise decay).
2. for u = 0..HH-1, sequential in place:
   - pred[v] = sum over k ascending of S[k][v] * k_u[k] (k outer, v inner).
   - delta[v] = (v_u[v] - pred[v]) * beta_u[h].
   - S[k][v] += k_u[k] * delta[v] (k outer, v inner).
bf16 state variant: upcast to fp32, multiply by alpha, run the HH loop, downcast with round-to-nearest-even after the loop.

kernel-side recurrence (nc16_gdp_decode.loom, confirmed by kernel scan): 4-tap depthwise short conv over history (h0,h1,h2) + current input with weights w0..w3, history shift to (h1,h2,x_t); q = SiLU(c_q), k_r = SiLU(c_k[r]) for r=0..2, v_r = SiLU(c_v[r]) (v is not L2-normalized); q and k are L2-normalized (q_n, k_n_r, eps 1e-6); decay delta = exp(ssm_a[h] * softplus(alpha_raw[t,h] + dt_bias[h])); beta_r = sigmoid(beta_raw[t,r]); S <- delta * S once, then the three sequential rank-1 updates as above; readout o = S^T q_n / sqrt(128), multiplicative gate g = o * SiLU(gate_z), output = RMSNorm(g) * o_norm. state dtype f32, kernel view [n_tokens][24][64][128] (V-major axis order in the kernel view vs the [K][V] accounting order in gdp_ring.cc; same element count, flagged as an axis-order note for anyone wiring the two). the decode kernel launches workgroups(24, n_tokens, 1), i.e. T independent token-state updates per dispatch (a batch of independent sequences), not T chained recurrent steps; only the verify kernel chains steps (next paragraph).

because step 2 updates S in place, after verifying a draft chain or tree of K nodes the live state equals the state after ALL K tokens. if verification rejects at depth j < K, the live state is wrong for the accepted prefix and cannot be truncated like a transformer KV cache. algebraic inversion (AlgebraicReverseStep, gdp_ring.cc:426-549) exists only as a diagnostic: it divides by alpha and by (1 - beta*||k||^2), which amplifies rounding error catastrophically for small alpha or beta near 1/||k||^2, so it is not a rollback mechanism. the exact method is forward replay from a pre-verify anchor.

### 3.2 chain rollback (existing, correct as wired for chains)

GdpSpecRing: BeginSpecStep memcpy-copies the full live state (30.19 mib fp32) into a preallocated anchor (zero malloc per step); each draft token records its (k_t, v_t, alpha_t, beta_t) delta into a ring slot (1.70 mib fp32 per slot). CommitOrRollback(n_accepted, k_drafted): all accepted -> O(1) no-op (0 copy, 0 replay); zero accepted -> restore anchor only (measured comment: 0.15-0.25 ms memcpy); partial -> restore anchor + replay slots 0..n_accepted-1 in order, either on cpu (ApplySlotToState) or via an external gpu replay hook. nc16_decode_step.cc verify_k step 0 snapshots the full 30.19 mib fp32 state ("30.19 MiB -> 0.15 ms" comment) and VkReplayGdpRollback restores it then re-dispatches VkDispatchGdpStepSeq per GDP block for the accepted count, i.e. gpu replay re-runs the exact production kernels.

conv ring subtlety (root cause class b): the cpu replay path (ApplyRawToLayer/ApplySlotToState) updates only the S region of each layer; the cv/ck/cq short-conv ring buffers are part of StateBytes and are restored by the anchor memcpy, but they are never re-advanced by cpu replay (confirmed absent by direct read and by independent scan). the production path is correct only because it replays on gpu, where the gdp step kernel updates conv. any cpu-side or tree-side replay must either record conv deltas per node or re-run the gpu step; otherwise future tokens read stale conv history and diverge.

gpu verify kernel protocol (nc16_gdp_step_verify_k, nc16_verify_k.loom:6542-6944, the single wave32 kernel of the 24-entry verify suite): one state is carried sequentially through n_steps (1..64) in VGPRs; initial state, conv_w and history are loaded ONCE per dispatch (not once per K position) and the final state/history is stored once after the loop; per-step extra traffic is only 80,256 B (in_proj 74,112 B + out 6,144 B). the rollback protocol is caller-driven via save_all_flag (nc16_verify_k.loom:6481-6486): save_all_flag == 0 keeps state_in/conv_hist_in read-only, full accept is an O(1) pointer swap, and partial accept at t_acc re-runs the kernel with n_steps = t_acc+1 (zero snapshot RAM, recompute cost); save_all_flag != 0 additionally writes every intermediate state_snaps[t] (786,432 B) and conv_snaps[t] (202,752 B), i.e. exactly 989,184 B per step per layer, capacity max_steps x 989,184 B per layer. across all 32 layers that is 32 x K x 989,184 B: K=8 -> 253.1 mib, K=16 -> 506,265,600 B = 482.8 mib, which matches the naive per-node full-state snapshot cost in section 2 (16 x 30.19 mib = 483.0 mib) and is why the re-run protocol (save_all_flag = 0) is the sane default. source comment anchor for replay cost: nc16_decode_step.cc:357 claims gdp rollback replay is "0 weight reads, < 0.5 ms, 0.0 ULP exact", and gdp_step_fast_gated is commented at ~0.28 ms (cc:12000); the model in section 8 uses t_rep = 1.0 ms base (conservative vs the < 0.5 ms comment) with 0.5/2.0 ms sensitivity.

### 3.3 tree rollback: root cause bug in the existing wiring

DraftMinmaxEngine::VerifyGreedy and VerifyStochastic (draft_minmax.cc:1766-1866) accept a DraftTreeProposal with prop.is_tree, compute the accepted root-to-leaf path (res.accepted_nodes, res.accepted_path_len, res.took_sibling_branch), but then call the chain-style commit:

    gdp_ring->CommitOrRollback(live_gdp_state, gdp_state_bytes,
                               n_acc_inputs = res.accepted_draft_count + 1,
                               k_drafted = prop.num_nodes);

CommitOrRollback replays ring slots 0..n_acc_inputs-1 in recording order. for a chain the accepted path is a prefix of the recording order, so this is correct. for a tree where a sibling branch was accepted (took_sibling_branch), the accepted path is not a prefix of the recording order, so the replay applies the wrong deltas (typically rejected main-chain tokens instead of the accepted sibling) and the committed gdp state is corrupted. the code even sets res.gdp_rolled_back = true in that case, masking the corruption. the correct mechanisms exist in the same repo but are not wired for trees: GdpTreeWy::CommitPath(path, n_path, live_state) (anchor restore + sequential replay of an explicit root-to-leaf path, gdp_tree_wy.cc:324-336) and the gpu replay over the accepted path. this is the single highest-priority fix before any tree verify ships.

### 3.4 tree-WY / Twig path and its bit-exactness caveat

DeltaProductTreeVerifyExact (draft_minmax.cc:533) and GdpTreeWy (gdp_tree_wy.cc) implement the tree-structured WY transform of the gated delta rule (papers 2608.20961 TreeWY and 2608.01651 Twig, both verified on arxiv): each tree node expands into HH=3 micro-nodes with gamma = alpha at micro-step 0 and 1.0 otherwise; against one immutable anchor S_pre, a per-head triangular solve (I+G)U = D_beta(V - D_P K S_pre) over the M = W*HH micro-tree emits every node output y_v and can materialize the accepted-path state in a single pass. mathematically equivalent to the sequential recurrence, but DeltaProductTreeVerifyExact accumulates in float64 and casts to float, and GdpTreeWy itself documents that the WY reassociation changes fp reduction order, so neither is 0-ULP bit-identical to the sequential fp32 recurrence. GdpTreeWy::ComputeNodeStateVerified gates on float a != b (not memcmp), so a +0.0/-0.0 bit difference does not trigger the fallback; a memcmp-based gate is required for a true bit-exactness claim. bit-exact commit therefore remains: anchor restore + sequential replay of the accepted path (CommitPath), with the WY path used only for draft scoring/outputs where ULP differences are acceptable, or behind a memcmp-verified fallback. also note the GdpTreeWy anchor covers S only (24.00 mib), not the conv rings (6.19 mib fp32); a tree-WY commit must handle conv separately (per-node conv deltas or gpu replay), otherwise it inherits the section 3.2 conv gap.

## 4. architecture comparison: exact VRAM/RAM cost and GPU copy/compute overhead

| architecture | RAM cost (fp32 unless noted) | copy/compute overhead per verify round | bit-exact commit | status at 071000c |
|---|---|---|---|---|
| (a) snapshot + replay, delta ring (GdpSpecRing + gpu replay) | 30.19 mib anchor + 1.70 mib/node (k=16: 57.38 mib total; bf16 state variant 28.78 mib) | snapshot 0.15 ms (measured comment) + restore 0.20 ms + about 1 ms per replayed accepted step on gpu (unverified param; cpu replay about 0.17 ms/step memory-bound at ~150 GB/s effective) | yes, 0-ULP, when replay re-runs exact kernels in exact op order | wired for chains in nc16_decode_step.cc verify_k/verify_commit; tree wiring broken (3.3) |
| (a') K full per-node snapshots | w x 30.19 mib (w=8: 241.5 mib; w=16: 483.0 mib; bf16 halves) | one 30.19 mib copy per node during verify; commit is O(1) select | yes | not implemented; rejected on RAM-tax grounds (+1.58 mib/tok cold traffic per 100 mib, measured) |
| (b) chunk-parallel WY / tree-WY (GdpTreeWy, DeltaProductTreeVerifyExact; papers Twig 2608.01651, TreeWY 2608.20961) | 24.00 mib anchor (S only) + 2.82 mib/node + 96 mib scratch (excluded from reported formulas); w=16: about 165 mib real | one triangular solve per head over M=W*HH micro-nodes; Twig paper claims 3.4-7.7x linear-attention tree verify speedup and 82-99x transient memory reduction on its configs; our gdp_hh=3, V=64 geometry gives smaller factors (prior art exp 6 measured 13.3-17.4x transient reduction) | no, not 0-ULP (float64 reassociation); needs memcmp-gated fallback or sequential replay for commit; conv rings not covered by the anchor | cpu reference implementations exist; no gpu tree-WY kernel; not wired into verify_k |
| (c) linear chain vs shallow top-2/binary tree | chain: ring cost above; tree: ring + per-fork delta slots (same 1.70 mib/node) | tree verify needs tree masks in DSA and branch handling in GDP (no existing kernel); modeled gpu mask overhead +15% flips small wins negative (section 8) | chain yes; tree only after 3.3 fix + tree kernels | verify_k kernels are sequential-causal chains only; spec2026/draft_minmax have cpu-side tree verifiers |

GPU copy/compute overhead summary: the gdp state traffic per replayed token is about 2 x 30.19 mib (read+write) plus the 1.70 mib delta slot, i.e. about 62 mib per replayed step, about 0.26 ms at 237 GB/s theoretical, about 0.4 ms at realistic effective bandwidth; the snapshot+restore pair moves 60.4 mib, about 0.15-0.35 ms. measured kernel-level traffic (kernel scan of nc16_gdp_decode.loom): 2,335,296 B per token per layer non-fresh (state load+store 1,572,864 B, conv_w 270,336 B, history load+store 405,504 B, in_proj 74,112 B, norms/out 12,480 B), i.e. about 71.3 mib of gdp traffic per token across 32 layers, which is exactly why the verify kernel amortizes the state load once across all K steps (per-step extra only 80,256 B). all rollback copy cost is under 1% of a 40-400 ms E2E verify step, which is why rollback cost does not drive the tree-shape decision; m_cold(w) does.

## 5. DSA tree attention mask and KV commit

layout (primary sources): hot window f32 [8 layers][2 (K then V)][max_hot_kv_tokens][256] in dsa_hot_kv_buf (nc16_decode_step.h), max_hot default 2048 (engine/model_engine.py) / 4096 (nc16_decode_step.cc:861-863), i.e. 32-64 mib; hot K+V per token is 2,048 B/layer and 16,384 B across 8 layers, ring slot = token_pos % max_hot_kv_tokens, and the long-context path stores BF16-rounded values inside the f32 containers (nc16_decode_step.cc:3505-3526). two distinct windows exist: 4096-token hot-ring capacity vs 2048-token attention context (dsa_topk, cc:3528-3544). max K=16 hot rollback data is 256 KiB (cc:905). cold KV is paged on SSD as fp8 E4M3FN (clamped at +/-448, PackFp8E4M3Kv at cc:146-175): exactly 512 B/tok/layer with bytes [0..255] = K and [256..511] = V, 4,096 B/tok across 8 layers, 32,768 B pages (64 tokens), 128 mib hot page pool (4,096 pages), 4 gib SSD ring (ssd_kv_pager.cc). kernel-side layout (nc16_dsa_decode.loom): GQA 16:1 (16 f32 Q heads share one KV head, D=256, NoPE), K and V as separate contiguous fp8 arrays [kv_cap,256] plus per-position f32 scales (520 B per cached token incl. scales), indexer key 128 B fp8 + 4 B f32 scale = 132 B per position; Q/output logical size 16,384 B per query.

tree mask status: the DSA attention kernel already consumes EXTERNAL topk[T,2048] index lists and performs arbitrary gathered sparse attention (invalid or out-of-range indices are skipped, nc16_dsa_decode.loom:295-404), so a tree mask can be expressed caller-side as per-node index lists (ancestor set + accepted prefix) without a new dense-mask kernel. what does not exist: (1) tree-aware topk SELECTION, because the indexer kernel scores every position with no causal comparison and no in-kernel topk (nc16_dsa_decode.loom:156-246), so the caller must build causal/tree-correct candidate sets before selection; (2) any tree-aware GDP step, because nc16_gdp_step_verify_k carries one state sequentially through a chain (section 3.2) and no chunk-parallel or tree GDP scan exists in any kernel; (3) tree masks anywhere in nc16_decode_step.cc (zero tree/parent/mask occurrences, confirmed by scan). dsa_exact_prune QueryExactTopK likewise takes flat contiguous [num_tokens,128] keys with no parent array (its seed_mask is an internal page-seeding bitmap).

KV commit with zero fragmentation: DsaKvRollbackRing::CommitOrRollbackTree (draft_minmax.cc:779-847) implements the correct pattern: stage the accepted nodes' K/V vectors, restore all pre-step slots in strict reverse write order (exact pre-step bits even across ring wrap), then rewrite only the accepted path compactly into contiguous slots [token_pos_start + p]. RAM about 1 mib (meta + 2 x 8 x max_k x 256 x 4 B). for the cold fp8 paged tier, rejected nodes must additionally decrement page refcounts (GdpEditRing does this via RadixPrefixCache; note ssd_kv_pager's own checkpoint format does not restore page tables or carry DSA handles or a CRC, despite its header comment claiming page-table verification, a gap to fix before relying on it for tree rollback).

## 6. lossless verification and sampling

- t=0 (greedy): tree acceptance compares each node's token against the target argmax at its parent position; the accepted set is one root-to-leaf path plus one bonus token from the deepest accepted position's logits. bit-parity at t=0 requires the target argmax to come from the exact production kernels (Penumbra/CS screen with exact fallback), which verify_k already does for chains.
- t>0 (sampling): Leviathan et al. 2211.17192 and Chen et al. 2302.01318 rejection sampling: accept draft token x with probability min(1, p_target(x)/q_draft(x)), else sample from the normalized residual max(0, p - q); this preserves the target distribution exactly (within hardware numerics). for trees, spec2026.cc implements single-child Leviathan rejection (spec2026.cc:115-127) and multi-child sequential residual-mass rejection: children processed in order, accept child x with probability min(p_x, q_x)/rem_mass, subtract the joint mass from the residual for subsequent siblings, sample the normalized residual if all children reject, and sample a bonus token from p at a leaf (spec2026.cc:185-219). EAGLE-2 (2406.16858) adds context-aware dynamic tree expansion; Sequoia (2402.12374) adds DP-optimal tree shape plus a hardware-aware size/depth optimizer and a sampling/verification scheme across temperatures.
- gaps found in the existing t>0 tree implementation (must be fixed before claiming distribution-exact tree sampling): (1) the multi-child code updates p_res only at proposed token ids and never computes the full-vocabulary q_mix residual that spec2026.cc:47-54 documents, so the implemented algorithm does not match its own header; (2) block mode (VerifyBlockExact) changes child processing order but not the acceptance formula, while the header claims a cumulative whole-block optimal-transport rule; (3) missing full distributions fall back to Dirac q_x = 1.0; (4) Spec2026TGaaD::Advance is a stub returning 0; (5) spec2026 has no GDP rollback wiring at all (TreeVerifyResult.gdp_rolled_back is never set there), and spec2026.h states a peak RSS <= 2.0 gib redline that conflicts with draft_minmax.h kHardRssCapBytes = 16 gib.
- bit-exactness gates required for any of this to ship: 0-ULP memcmp state commit (not float !=, which lets signed zero through), exact op order preserved (-ffp-contract=off noted in gdp_tree_wy.h), golden tests vs pure k=1 sequential decode, and the v6 verify-k kernel gap closed (section 0).

## 7. expert-cache-aware draft tree pruning (without biasing the target distribution)

available signals, all primary-source verified: nc16_decode_read_taps returns per-token [28][16] i32 router top-k expert ids per MoE layer plus [5][3072] f32 x_norm taps; nc16_decode_read_taps_h returns [28][768] f32 h_lat, the exact vector the router selected from and that OnlineGeometricRls::PredictLayer consumes (so the existing 36.8 mib RLS miss predictor can score candidate branches); BatchExpertUnionLayer (draft_minmax.cc:853+) counts raw requests, unique experts and cold misses against a resident_mask_512 bitmap; ValuSpec in spec2026.cc:930-1078 already implements a branch valve with PredictMarginalColdMiB; prior art measured a zero-neural <6 mib cold-expert cost predictor at corr(pred,true)=0.387 with 50% exact cold-miss precision on M00..M05 (frontier_spec_2026.md 7.2). the verify path itself already builds the exact union machinery this pruning would feed: router top-k is computed per draft token on the host (partial_sort over score + router_bias, nc16_decode_step.cc:8683-8697), requests are deduplicated by expert id across all K tokens with capacity K x 10 <= 160 unique experts per layer (cc:8775-8798), UnifiedExpertCache::Access is called once per unique item (cc:8801-8829), and all unique cold misses go out in one batched io_uring submit overlapped with hit-expert gpu work (cc:8873-8961), with telemetry verify_k_expert_requests += k_cur*topk, verify_k_unique_experts += n_unique, verify_k_unique_cold_misses += n_miss (cc:8864-8870).

rule (nvme-sequoia fractional knapsack, frontier_spec_2026.md 7.1, reproduced in this track's model): admit candidate node v into tree T iff U_NVMe(v|T) = P_path(v) / (deltaT_dense + (s_slab/B_SSD) * |cold(v) \ cold(T)|) exceeds the current achieved throughput E[alpha(T)] / (T_verify(T) + T_draft). at 24.8 tok/s this gives an admission threshold P_path(v) > 0.508 for a generic cold sibling (delta m_cold about 115 mib, about 19-20.5 ms) and P_path(v) > about 0.08-0.11 for a cache-friendly sibling (delta m_cold <= 20 mib, about 3.2 ms); my model reproduces 0.508 exactly and 0.079 for the 3.2 ms case (prior art quotes 0.11, a small unexplained difference, flagged). second-choice siblings with p_sib = 0.10-0.25 are therefore provably rejected unless they share experts with already-verified nodes.

distribution safety: these scores may only shape the draft tree (which nodes to propose and verify) and the verify-tree size K; acceptance must always compare against the target model's own distribution (greedy argmax at t=0, rejection sampling at t>0). used this way the target output distribution is untouched, exactly like the existing candidate lm head which is draft-only (tlwu_spec.py documents this contract). prioritizing K by predicted SSD miss count is the same lever: admit forks only when predicted delta m_cold <= about 20 mib, and shrink K when predicted misses are high.

## 8. quantified recommendation: DP-optimal tree shapes, E[acc], RAM cost, ms/tok

method and honesty notes. model script /tmp/arch_v7/04/model.py (numpy, cpu-only, peak RSS 16.2 mib). hardware anchors are measured values from prior art docs (section 1): E2E T_step(k) and m_cold(k) tables for decode_cot_code/warm_repo nc16-v4 and nc16-v5 3403 slots, live #884 gfx1151 gpu-only verify-k scaling (k=1: 29.03 ms, k=4: 32.26 ms, k=8: 53.69 ms, k=16: 107.38 ms), drafter round 5.06 ms measured. convention (calibrated so that prior art's "k=2 = 1-token draft, p1 > 0.55 break-even" and their oracle column reproduce): a round with W draft nodes runs P = W+1 target positions (W drafts + 1 pipelined bonus position) and emits E[acc]+1 tokens; table k in the prior art tables equals P. chain acceptance: iid per-token match prob p1, E[acc] = sum_{i=1..W} p1^i. tree acceptance: E[acc] = sum over nodes of P_path(v), first-child edge prob p1, second-child edge prob p2, enumerating all (main-chain depth d, fork subset) topologies with node count <= W and picking the throughput max. tree step time: gpu part interpolated from the measured #884 curve at P positions plus the nvme part scaled by cold bytes relative to the measured chain point at the same P (documented assumption: nvme time scales linearly with cold mib at the same effective overlapped bandwidth). tree cold bytes: chain cold at depth d+1 plus one fork marginal per fork (generic 122.9 mib, cache-friendly 20 mib). rollback: snapshot 0.15 ms every round, restore 0.20 ms + t_rep per replayed accepted step on any non-full-accept outcome (t_rep = 1.0 ms base, UNVERIFIED, sensitivity 0.5/2.0 ms; the base is deliberately conservative vs the nc16_decode_step.cc:357 source comment claiming gpu replay costs < 0.5 ms with 0 weight reads and 0.0 ulp exact, see section 3.2). calibration: modeled chain 5 drafts (P=6) at p1=0.72 gives 19.58 tok/s vs prior art measured 20.78 tok/s for LinearChain_K6 (6% low, iid vs real-trace acceptance), and the admission threshold 0.508 reproduces exactly. UNVERIFIED params: t_rep, tree gpu mask overhead (0% base, +15% sensitivity), p1/p2/a1/a2 acceptance values (p1=0.72/p2=0.22 are exp-6 real-trace params; a1/a2 for t=0.7 are assumptions), flat 5.06 ms drafter cost for a whole tree, and the nvme scaling assumption. no live gpu run was possible in this track (cpu-only constraint), so all tok/s numbers below are model outputs anchored to measured tables, not new measurements.

baseline k=1 (measured): decode_cot_code v4 24.79 tok/s (40.34 ms/tok); warm_repo v4 27.62 tok/s (36.21 ms/tok); nc16-v5 3403 slots 23.55 tok/s (42.46 ms/tok).

### 8.1 t=0 greedy, p1=0.72, p2=0.22, decode_cot_code v4, generic cold forks (122.9 mib per fork)

| node budget W | chain E[acc] | chain tok/s (ms/tok) | best exactly-W tree (shape) | tree E[acc] | tree tok/s | win vs chain | optimal K* (any W' <= W) | K* tok/s | vs k=1 |
|---|---:|---:|---|---:|---:|---:|---|---:|---:|
| 4 | 1.880 | 21.43 (46.7) | d=4 no forks (chain wins) | 1.880 | 21.43 | +0.0% | d=1 (1 draft) | 25.62 (39.0) | +3.4% |
| 6 | 2.213 | 17.87 (56.0) | d=5 + fork@1 | 2.294 | 18.32 | +2.5% | d=1 | 25.62 | +3.4% |
| 8 | 2.386 | 15.05 (66.4) | d=6 + forks@1,2 | 2.592 | 15.97 | +6.1% | d=1 | 25.62 | +3.4% |
| 12 | 2.522 | 11.17 (89.5) | d=8 + forks@1..4 | 2.960 | 12.53 | +12.2% | d=1 | 25.62 | +3.4% |
| 16 | 2.558 | 8.78 (113.9) | d=10 + forks@1..6 | 3.151 | 10.15 | +15.6% | d=1 | 25.62 | +3.4% |

### 8.2 t=0 greedy, p1=0.72, p2=0.22, cache-friendly forks (20 mib per fork)

| W | chain tok/s | best exactly-W tree | tree E[acc] | tree tok/s | win vs chain | optimal K* | K* tok/s | vs k=1 |
|---|---:|---|---:|---:|---:|---|---:|---:|
| 4 | 21.43 | d=2 + forks@1,2 | 1.617 | 25.13 | +17.2% | d=1 + fork@1 (2 nodes) | 25.86 (38.7 ms/tok) | +4.3% |
| 6 | 17.87 | d=3 + forks@1..3 | 2.104 | 23.04 | +28.9% | same 2-node micro-tree | 25.86 | +4.3% |
| 8 | 15.05 | d=4 + forks@1..4 | 2.455 | 20.78 | +38.1% | same | 25.86 | +4.3% |
| 12 | 11.17 | d=6 + forks@1..6 | 2.889 | 16.83 | +50.7% | same | 25.86 | +4.3% |
| 16 | 8.78 | d=8 + forks@1..8 | 3.115 | 13.86 | +57.8% | same | 25.86 | +4.3% |

### 8.3 t=0.7 sampling, a1=0.65, a2=0.33 (rejection sampling acceptance), decode_cot_code v4

generic cold forks: chain W=4..16 gives 18.79, 15.12, 12.45, 9.05, 7.06 tok/s; best exactly-W trees win vs chain by +6.2% (W=4, shape d=3+fork@1, E[acc]=1.677, 19.96 tok/s) up to +28.9% (W=16, d=9+forks@1..7, E[acc]=2.715, 9.10 tok/s), but all lose vs k=1; optimal K* = 1 draft, E[acc]=0.650, 24.58 tok/s (40.7 ms/tok), -0.9% vs k=1 (break-even, consistent with prior art's p1 > 0.55 rule for k=2 rounds).

cache-friendly forks: best exactly-W trees win vs chain by +34.0% (W=4, d=2+forks@1,2, E[acc]=1.617, 25.18 tok/s) up to +77.4% (W=16, d=8+forks@1..8, E[acc]=2.711, 12.52 tok/s); optimal K* = 2-node micro-tree (d=1+fork@1), E[acc]=0.980, 26.44 tok/s (37.8 ms/tok), +6.7% vs k=1.

### 8.4 sensitivity scenarios (summary)

- t=0 p1=0.85 p2=0.15 generic: optimal K* = 2 drafts, E[acc]=1.572, 28.81 tok/s (34.7 ms/tok), +16.2% vs k=1; exactly-W trees win vs chain only +0.0% to +1.0% (forks not worth it at high p1 with cold siblings).
- t=0.7 a1=0.85 a2=0.43 generic: same optimum, 2 drafts, +16.2%; exactly-W trees +0.0% to +16.2% vs chain.
- warm_repo v4 t=0 p1=0.72 generic: optimal K* = 2 drafts, 30.11 tok/s (33.2 ms/tok), +9.0% vs 27.62 baseline.
- nc16-v5 3403 slots t=0 p1=0.72 generic: optimal K* = 1 draft, 24.24 tok/s, +2.9% vs 23.55 baseline.
- tree gpu mask overhead +15% (UNVERIFIED param): the K*=1-draft win flips to -3.2% vs k=1 and exactly-W tree wins vs chain drop by 4-5 pp, i.e. tree masks must be nearly free or chains win outright.
- t_rep sensitivity 0.5/1.0/2.0 ms per replayed step: changes exactly-W tree wins vs chain by under 1 pp and never changes the optimal K*; rollback time is not the binding cost.

### 8.5 RAM cost of gdp rollback buffers per K (from section 2, fp32 state + fp32 deltas unless noted)

| K (max draft nodes) | GdpSpecRing total | bf16-state variant | tree-WY payload (S-only anchor) | verify-k workspace |
|---|---:|---:|---:|---:|
| 4 | 36.98 mib | 18.52 mib (bf16/bf16) | 24.00 + 4 x 2.82 = 35.3 mib (+96 mib scratch) | 21.28 mib |
| 6 | 40.38 mib | 20.23 mib | 40.9 mib (+96 mib scratch) | 31.91 mib |
| 8 | 43.78 mib | 21.94 mib | 46.6 mib (+96 mib scratch) | 42.54 mib |
| 12 | 50.58 mib | 25.36 mib | 57.9 mib (+96 mib scratch) | 63.81 mib |
| 16 | 57.38 mib | 28.78 mib | 69.2 mib (+96 mib scratch) | 85.07 mib |

recommendation: use the fp32 anchor + bf16-kv delta variant if RAM tax matters (43.88 mib at K=16, section 2 table), keep K <= 2 draft nodes per round at realistic acceptance, admit at most one cache-friendly fork (predicted delta m_cold <= 20 mib via the RLS/router signals of section 7), and do not build wide trees: at W >= 8 every modeled configuration loses to k=1 by 30-65%.

## 9. required work items, ordered

1. fix the tree commit wiring (section 3.3): call a path-aware commit (GdpTreeWy::CommitPath or gpu replay over res.accepted_nodes) in VerifyGreedy/VerifyStochastic when prop.is_tree; never replay ring slots by recording order for trees. add a golden test: tree with accepted sibling branch must produce memcmp-identical gdp state vs pure k=1 sequential decode of the same emitted tokens.
2. close the conv-ring gap (section 3.2): either record per-node conv deltas (cv/ck/cq updates) in the delta slot, or mandate gpu replay for any rollback; extend the tree-WY anchor to the full S+conv state or handle conv separately on commit.
3. build the missing v6 verify-k kernels (all five components per V6_VERIFY_K_AUDIT) before any k>1 verify on v6 archives; until then v6 stays on the sequential k=1 path, which is correct but gets no spec speedup.
4. tree mask support: the dsa attention kernel already consumes arbitrary EXTERNAL topk index lists (nc16_dsa_decode.loom: attention gathers per-position indices from caller-provided lists and skips invalid indices), so a tree mask is caller-constructed per-node index lists and needs no new attention math; the missing pieces are tree-aware topk SELECTION (the indexer scores all positions with no causal check and no in-kernel topk) and a tree-aware gdp step kernel (nc16_gdp_step_verify_k carries one state sequentially through n_steps in VGPRs, chain-only; Twig micro-node expansion exists on cpu only). keep the modeled mask overhead near zero or chains win (section 8.4). minor kernel findings: nc16_gdp_decode.loom advertises 3 kernels but defines only 2 (nc16_hc_write_read_norm has no definition); the nc16_dsa_decode.loom:339 LDS comment claims 5,248 B but the actual allocations sum to 5,312 B.
5. fix the spec2026 t>0 sampling gaps (section 6) before claiming distribution-exact tree sampling: full-vocabulary residual, block-mode acceptance formula, Dirac fallback, T-GaaD stub.
6. harden bit-exactness gates: memcmp-based 0-ULP gate (not float !=), -ffp-contract=off, golden k=1 parity tests for every verify path.
7. fix ssd_kv_pager checkpoint format gaps (no CRC, no page-table restore, no DSA handles, inconsistent default gdp_state_bytes) before using it for tree rollback checkpoints.
8. resolve the doc/code discrepancies listed in section 2 (32 vs 36 gdp layers, 256 vs 512 B/tok/layer DSA KV, hot window size, pager gdp_state_bytes default).

## 10. verification performed in this track (checks and results)

- primary sources extracted read-only via git show at 071000c and 6bf3226 into /tmp/arch_v7/04/src/ (18 files); no tracked repo file modified, no commit, no checkout, no build.
- three read-only explore subagent scans completed (spec-scan over engine/tlwu_spec.py, spec2026.cc/.h, draft_minmax.cc/.h, ssd_kv_pager.cc/.h, dsa_exact_prune.cc/.h; decode-scan over nc16_decode_step.cc/.h, gdp_ring.cc/.h, gdp_tree_wy.cc/.h; kernel-scan over nc16_gdp_decode.loom, nc16_dsa_decode.loom, nc16_verify_k.loom); their confirmations are folded into sections 2-7, including the tree commit root cause (draft_minmax.cc:1766-1866), the save_all_flag protocol (nc16_verify_k.loom:6481-6486), dsa external index lists, and the moe verify union (nc16_decode_step.cc:8683-8961). none of the scanners executed any binary.
- exact byte accounting computed three independent ways (hand derivation from gdp_ring.cc formulas, numpy replication in model.py, independent scan subagent report): all agree (StateBytes 31,653,888 B; delta slot 1,781,760 B; ring total 60,162,048 B at max_k=16; tree-WY anchor 25,165,824 B, per node 2,961,408 B).
- model dims cross-confirmed against the production verify-k workspace layout (ComputeVkWsLayout: gdp_k = 9216 = 24x3x128, gdp_v = 4608 = 24x3x64, dsa_k/v = 256, router 512 top-10, h_lat 768).
- quantitative model executed: /home/q/Downloads/bin/python3 model.py, rc=0, peak RSS 16.2 mib (limit 0.8 gib), OMP/MKL/OPENBLAS threads = 1, nice 19, HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="". outputs in /tmp/arch_v7/04/model_out.txt and model_out.json.
- calibration checks: modeled chain throughput 19.58 tok/s vs prior art measured 20.78 tok/s (LinearChain_K6); nvme-sequoia admission threshold 0.508 reproduced exactly; k=1 baselines match measured tables exactly (24.79/27.62/23.55 tok/s).
- papers verified against primary arxiv abs pages (6 papers listed in section 1); claims taken from abstracts only, full-text claims not re-verified in this track.
- gpu/npu untouched: no /dev/kfd or /dev/accel/accel0 access, no HIP/ROCR visible devices, no compiles.
- board integration: mcp_shikigami board start attempted with 14 id formats (04, 4, #4, arch04, arch-04, track04, track-04, r04, tree04, tree-spec, spec04, 04-tree-spec, arch_research_04, tree_spec); all returned "no task <id>", so no board item could be started or shipped; the board item id for this track was not discoverable from inside the worker.

not exercised: live gpu verify-k runs (cpu-only track, no device access); the v6 verify-k path end to end (kernels missing at 071000c per audit, not run); tree-mask DSA/gdp kernels (do not exist yet); t>0 tree sampling on live data (acceptance params a1/a2 are assumptions); t_rep gpu replay latency (parametrized 0.5/1.0/2.0 ms, not measured); drafter tree proposal latency (flat 5.06 ms chain-round measurement assumed for trees); nvme scaling of tree cold unions (linear-in-cold-mib assumption, not measured on trees); full-text verification of the 6 papers (abstract-level only); spec2026/draft_minmax cpu verifiers executed (read only, not run); ssd_kv_pager checkpoint round trip (read only).
