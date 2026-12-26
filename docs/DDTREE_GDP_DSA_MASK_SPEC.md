# Cache-Aware `DDTree` Hybrid GDP + DSA Tree-Verification Specification

**Branch:** `feat/v7-crystalball-ddtree` (base `96ebe09`)  
**Target:** `NemoChonk-Nano-95B-A7B` (`72` sublayers / `44` blocks: `32` GDP + `8` DSA + `28` Shortcut-MoE + `4` dense MLP) on `flowz13` (`gfx1151`, 40 CUs, `32 MiB` MALL / Infinity Cache, `16.00 GiB` hard RAM cap, `0` swap).  
**Invariant:** **100% Strictly Lossless (`0.0 ULP`)** parity with `K = 1` autoregressive decode (both greedy and stochastic SpecInfer/Leviathan tree rejection sampling).

---

## 1. Executive Feasibility Verdict

| Subsystem | Tree Geometry (`N <= 16`) | Extra RAM vs Linear `K=16` | Extra Kernel Time (72L) | `0.0 ULP` Exact? | Verdict |
|---|---|---:|---:|---|---|
| **DSA Attention (8L)** | Arbitrary `N <= 16` (`16 x u16` mask = `32 B`) | **`+0.25 MiB`** (`tree_kv` scratch) | **`~0.00 ms`** (0 rollback!) | **YES** | **TRIVIALLY FEASIBLE** |
| **GDP Recurrent (32L), `W_max = 2`** (`B_fork = 1`) | 2 leaves, 1 fork point | **`+0.00 MiB`** (fork state in VGPRs!) | **`~0.00 ms`** | **YES** | **FREE OVERHEAD** |
| **GDP Recurrent (32L), `W_max = 4`** (`B_fork <= 3`) | **<= 4 leaves, <= 3 fork points (RECOMMENDED)** | **`+3.77 MiB`** (layer-local MALL stack) | **`+0.10 - 0.15 ms`** | **YES** | **CLEANLY FEASIBLE** |
| **GDP Recurrent (32L), `W_max = 16`** (bushy) | Up to 16 leaves | `+15.09 MiB` (layer-local) / `+483 MiB` (naive 32L!) | `+0.40 - 0.60 ms` + MoE union blowup | YES (DFS) | **NOT RECOMMENDED** (hurts MoE cache) |
| **Existing `GdpTreeWy` (`runtime/gdp_tree_wy.cc`)** | CPU WY transform (`HH=3`) | `+45.3 MiB` (`16 x 2.83 MiB` R/D nodes) | CPU-bound + fallback | **NO** (FP reorder!) | **REJECTED FOR 0-ULP GPU** |

**Exact Max Branching Width Recommendation:** **`N <= 16` nodes, `W_max = 4` leaves (`B_fork <= 3` internal branch points)**, enforced directly by `build_ddtree(..., max_nodes=16, max_leaves=4)` in `engine/ddtree.py`. Total extra RAM over linear `K = 16` is **`4.02 MiB`** (`3.77 MiB` layer-local GDP fork stack + `0.25 MiB` DSA tree KV scratch = `1.46` expert slabs out of `3,850` resident slots).

---

## 2. Exact NemoChonk-95B-A7B Hybrid Topology (Primary-Source Audit)

From `engine/config.py:30-88`, `runtime/nc16_verify_k.cc:3565`, and `kernels/gpu/nc16_decode_ops.loom`:

- **72-Sublayer Pattern:** `M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-`
  - `32` GDP layers (`M`), `8` DSA sparse-attention layers (`*`), `28` Shortcut-MoE layers (`E`), `4` dense MLP layers (`-`).
  - Wide residual stream: `n_streams = 3`, `dim = 3072` (`36 KiB/tok` FP32 -> `576 KiB` for `N = 16` tree nodes).
- **Dense & MoE Projections (`kernels/gpu/nc16_verify_k_v6.loom`):**
  - All 6 exports (`nc16_v6_shk2_verify_k{4,8,16}`, `nc16_v6_dwz48_w2_zskip_verify_k`, `nc16_v6_huf_pair_w{1,2}_verify_k_batch`) are **strictly token-independent** across the `n_tokens <= 16` axis!
  - Therefore, **ZERO changes are required to any dense or MoE kernel** in `nc16_verify_k_v6.loom` to verify a 16-node `DDTree` instead of a 16-token linear chain!

---

## 3. DSA Sparse Attention Tree-Verify Mechanics (8 Layers)

### 3.1 Geometry & Current Linear `verify_k` Behavior
From `engine/config.py:72-81` and `runtime/nc16_verify_k.cc:406-642`:
- `16` Q heads, `1` KV head (GQA `16:1`), `head_dim = 256` (NoPE), `dsa_topk = 2048`.
- Hot KV ring (`dsa_hot_kv_buf`): `[8, 2, max_hot_kv_tokens, 256]` FP32 (BF16-rounded values, `24 MiB` cap).
- Cold KV pager (`SsdKvPager`): `512 B/tok/layer` (256 FP8 E4M3 K + 256 FP8 E4M3 V), `32 KiB/page` (`64` tok/page).
- Current linear `VkDispatchDsaMixer` appends all `K` draft tokens directly into `dsa_hot_kv_buf`, saves overwritten slots into `dsa_kv_rollback`, and restores rejected slots on `nc16_decode_verify_commit`.

### 3.2 Ancestor-Only Tree Attention Mask (`32 Bytes` Total)
For a `DDTree` of `N <= 16` nodes in topological order (`parents[i] < i`, node `0` = root):
- `engine/ddtree.py` precomputes a 16-bit bitmask per node:
  ```
  ancestor_mask[0] = 0x0001
  ancestor_mask[i] = ancestor_mask[parents[i]] | (1 << i)
  ```
- The entire tree mask is `16 x uint16_t = 32 bytes` (fits in 8 SGPRs!).
- **Split-Prefix + Tree-Scratch Execution:**
  1. Write all `N <= 16` tree nodes' BF16-rounded K and V into a dedicated scratch buffer `tree_kv[8, 2, 16, 256]` FP32:
     - Total size across ALL 8 DSA layers: `8 * 2 * 16 * 256 * 4 B = 262,144 B` = **`0.25 MiB`**.
  2. Each query node `i in [0..N-1]` attends to:
     - **Committed prefix `[0 .. prefix_len - 1]`** (or top-2048 sparse indices from `dsa_hot_kv_buf` + `kv_pager`), completely unmasked.
     - **Tree nodes `j in [0..N-1]`** where `((ancestor_mask[i] >> j) & 1) == 1`. Unmasked (`0`) bits receive `-inf` before online softmax (`m_new = max(m, score)`).
  3. **Kernel Mapping (`nc16_k1_dsa_decode_coop` extension):**
     - `nc16_k1_dsa_decode_coop` (`kernels/gpu/nc16_k1_moe_mix.loom:3181`) already uses `8,336 B` LDS (`4 KiB` K tile + `4 KiB` V tile + `144 B` scratch).
     - Tree K/V (`N <= 16` tokens = `16 * 256 * 4 B = 16 KiB` K + `16 KiB` V) is streamed in 4-token tiles using the exact same `8,336 B` LDS loop with a single bit-test `if ((mask_i >> j) & 1)` (0 extra LDS, 0 occupancy drop).
     - FP32 accumulation order for node `i` visits committed prefix `0..prefix_len-1` followed by ancestors in strictly ascending topological order (`parents[j] < j`), which is **100% bit-identical (`0.0 ULP`)** to `K = 1` autoregressive decode along node `i`'s path!

### 3.3 Zero-Rollback KV Compaction on Accepted Path
Upon `verify_tree_greedy` / `verify_tree_rejection` returning `RollbackPlan.kv_compact_src = accepted_nodes = [0, n_1, ..., n_{L-1}]` (`1 <= L <= 16`):
- Copy ONLY `tree_kv[dsa_idx, {K,V}, accepted_nodes[r], 0..255]` for `r = 0..L-1` into `dsa_hot_kv_buf` at `(prefix_len + r) % max_hot_kv_tokens`, and append FP8-packed K/V to `kv_pager`.
- Rejected tree nodes never touch `dsa_hot_kv_buf` or `kv_pager` -> **0 rollback overhead**, and compaction copies at most `256 KiB` (`< 2 us`).

---

## 4. GDP Recurrent State Tree-Verify Mechanics (32 Layers)

### 4.1 Exact Per-Layer & 32-Layer State Footprint
From `engine/config.py:61-69, 85-87`, `runtime/nc16_verify_k.cc:3565`, and `kernels/gpu/nc16_decode_ops.loom:476`:
- Geometry: `24` heads, `kdim = 128`, `vdim = 64`, `hh = 3` (3-Householder Gated DeltaProduct), `conv_k = 4` (history width `3` across `4608 + 9216 + 3072 = 16,896` channels).
- **Per-layer FP32 state:**
  - Recurrent matrix `S`: `24 * 128 * 64 * 4 B = 786,432 B` = **`768 KiB`** (`32 KiB/head`).
  - Short `conv1d` history (`cv, ck, cq`): `16,896 * 3 * 4 B = 202,752 B` = **`198 KiB`**.
  - **Total per layer:** **`966 KiB`** FP32 (`483 KiB` BF16).
- **Full 32-layer FP32 state:** `32 * 966 KiB = 30,912 KiB` = **`30.1875 MiB`** (`24.00 MiB` S + `6.1875 MiB` conv).

### 4.2 Why Naive Materialization & `GdpTreeWy` Both Fail Our Redlines
1. **Naive 32-layer per-node state storage (`S[32, 16]`):** `16 * 30.1875 MiB = 483.0 MiB` FP32 (`241.5 MiB` BF16). Under our `16.00 GiB` cap, `483 MiB` evicts **`175` MoE expert slabs** from `UnifiedExpertCache` (catastrophic `-1.0+ pp` hit-rate loss).
2. **Existing `GdpTreeWy` (`runtime/gdp_tree_wy.{h,cc}`):**
   - Stores `(k, v, alpha, beta, R, D)` across all 32 layers for every node: `PerNodeBytes() = 2.83 MiB/node` -> **`45.3 MiB`** for 16 nodes + `30.19 MiB` anchor = `75.5 MiB`.
   - More critically, as `runtime/gdp_tree_wy.h:22-27` documents, **TreeWY reassociation changes FP32 reduction order and is NOT `0.0 ULP` bit-exact**, forcing fallback to `SeqApplyNode` on the `0-ULP` gate!

### 4.3 Exact `0.0 ULP` Solution: Layer-Local DFS Fork-Stack (`S[node] = gdp_step(S[parent(node)], x[node])`)
Because `verify_k` processes the 72 sublayers **one layer at a time** (`l = 0..31`), we NEVER need simultaneous 32-layer tree states!

1. **Persistent Cross-Layer Anchor (`0` extra RAM):**
   - Keep the existing `30.1875 MiB` FP32 `S_pre[0..31]` snapshot (`gdp_state_backup` / `GdpSpecRing`, already allocated in `nc16_verify_k.cc:3565`).
   - Keep the existing `vk.gdp_{gate,v,k,q,beta,decay}[0..31]` batched projection buffers (`18,528 * 16 * 4 B = 1.13 MiB/layer`, `36.2 MiB` total, already allocated for linear `K = 16`).
2. **Layer-Local Tree Execution (Single Shared Scratch Across All 32 Layers):**
   - Before layer `l` starts, `S_cur = S_pre[l]` and `conv_cur = conv_pre[l]`.
   - Traverse the `DDTree` in **depth-first order (DFS)** inside a single fused GPU kernel `nc16_gdp_step_ddtree` (`grid = (24, 1, 1)`, `wg = 512`, extending `kernels/gpu/nc16_verify_k.loom::nc16_gdp_step_verify_k` where each thread holds `16` VGPRs for `S[64, 128]`):
     - At any node `u` with `deg(u) > 1` children (a **fork point**): push `(S_cur, conv_cur)` onto a **layer-local fork stack** of depth `<= B_fork`.
     - Advance in-place along the first child branch: `(S_cur, conv_cur) <- gdp_step((S_cur, conv_cur), x[child])` using the **exact `nc16_gdp_step` sequential 3-Householder FP32 op order** (`0.0 ULP` guaranteed!).
     - When a leaf is reached, pop the top fork state `(S_cur, conv_cur)` from the fork stack and descend the next sibling branch.
   - Note on `conv1d` (`conv_k = 4`, history `= 3`): saving `conv_cur` (`198 KiB/layer`) alongside `S_cur` (`768 KiB/layer`) at each fork point guarantees exact causal `conv1d` history along every tree branch with `0.0 ULP` drift!
3. **Exact Memory Footprint & Kernel Cost vs Linear `K = 16`:**

| Tree Width (`W_max` leaves) | Max Fork Stack Depth (`B_fork`) | Layer-Local Stack RAM (`B_fork * 966 KiB`) | Where Fork Stack Lives | Extra Traffic / 32L | Extra Kernel Time (32L) |
|---:|---:|---:|---|---:|---:|
| `W_max = 1` (Linear `K=16`) | `0` | `0.00 MiB` | VGPRs only (`16` VGPRs/th) | `0.0 MiB` | `0.00 ms` (baseline `~1.0 ms` fused) |
| **`W_max = 2`** (1 fork) | **`1`** | **`0.00 MiB`** (or `0.94 MiB` MALL) | **+16 VGPRs/th** (`32` total <= 256!) | **`0.0 MiB`** | **`~0.00 ms`** |
| **`W_max = 4` (RECOMMENDED)** | **`<= 3`** (alloc `4`) | **`3.77 MiB`** (`4 * 966 KiB`) | **100% inside 32 MiB MALL** (`8.5x` headroom) | `~92 MiB` MALL | **`+0.10 - 0.15 ms`** (`@ >600 GB/s` MALL) |
| `W_max = 8` | `<= 7` | `6.60 MiB` | Inside 32 MiB MALL | `~215 MiB` MALL | `+0.25 - 0.35 ms` |
| `W_max = 16` (all nodes) | `15` | `15.09 MiB` | Inside 32 MiB MALL | `~460 MiB` MALL | `+0.45 - 0.60 ms` |

4. **Exact `0.0 ULP` Commit / Rollback on Accepted Path:**
   - Identical to linear `nc16_decode_verify_commit` (`nc16_verify_k.cc:3894-3915`):
     - Restore `S_pre[0..31]` into live `gdp_state_buf`.
     - Invoke `VkDispatchGpuReplaySteps` along `RollbackPlan.gdp_commit_path = accepted_nodes[0..L-1]` (`L <= depth + 1 <= 16` steps, reading pre-computed `vk.gdp_*[l][accepted_nodes[r]]`, **0 weight reads**, exact sequential `nc16_gdp_step` op order -> `0.0 ULP` bit-identical to `K = 1`).
     - Fast-path optimization: if the accepted path was the **last** DFS branch executed (so `S_cur` already equals `S[rollback_node]`), commit is an `O(1)` no-op (`0` copy, `0` replay)!

---

## 5. Cache-Aware Branch Scoring & MoE Union Synergy

In `engine/ddtree.py`, candidate tree nodes are expanded in best-first order using:
```
score(node) = P(path) / (1.0 + alpha * cold_miss_cost(token_id))
```
- **Why this matters for hybrid MoE + NVMe:** A naive probability-only `DDTree` (`alpha = 0`) can expand low-probability side branches whose tokens route to cold MoE experts, inflating the 28-layer unique expert union and stalling NVMe.
- **Cache-aware scoring (`alpha > 0`, `max_leaves = 4`):** Prefers branches whose tokens either reuse experts already resident in `UnifiedExpertCache` (or prefetched by Crystal-Ball `#1018`) while staying within the `W_max = 4` GDP fork-stack budget.
- **H1c Zero-Admit Integration:** `RollbackPlan.rejected_nodes` directly feeds `UnifiedExpertCache::Access(..., polluted=true)` (`BELADY_CACHE_HACKS_REPORT.md`), preventing rejected tree branches from polluting the expert cache (`+1.68` to `+1.98 pp` real-token hit rate recovery).
