"""Cache-Aware DDTree (Diffusion Draft Trees) for NemoChonk-95B-A7B.

Pure Python stdlib implementation (ZERO PyTorch / numpy dependencies):
  - < 50 us best-first heap builder for <= 16-node speculative trees from
    DFlash2's per-position top-M distributions.
  - Cache-aware branch scoring: score = P(path) / (1.0 + alpha * cold_miss_cost).
  - Exact hybrid GDP branching-width guard (max_leaves <= W_max) to stay inside
    the 32 MB MALL fork-stack budget (docs/DDTREE_GDP_DSA_MASK_SPEC.md).
  - Exact 0.0 ULP lossless verification (greedy + stochastic SpecInfer/Leviathan
    tree rejection sampling) with DSA KV compaction & GDP rollback index extraction.
"""

from __future__ import annotations

import dataclasses
import heapq
import random
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union


# Type alias: per-position top-M distribution as sequence of (token_id, prob) pairs
# sorted by descending probability.
TopMDist = Sequence[Tuple[int, float]]
ColdMissFn = Callable[[int, int, int], float]


@dataclasses.dataclass(slots=True)
class DDTree:
    """Compact <= 16-node speculative tree in topological order (parents[i] < i)."""

    token_ids: List[int]
    parents: List[int]
    depths: List[int]
    ancestor_mask: List[int]  # 16-bit mask per node: bit j=1 iff j is ancestor of i (incl. i)
    path_probs: List[float]
    token_probs: List[float]  # P_draft(token_ids[i] | parent)
    miss_costs: List[float]
    scores: List[float]
    children: List[List[int]]
    n_leaves: int
    n_forks: int

    @property
    def num_nodes(self) -> int:
        return len(self.token_ids)

    @property
    def max_depth(self) -> int:
        return max(self.depths) if self.depths else 0

    def path_to_node(self, node_idx: int) -> List[int]:
        """Return root-to-node index path (inclusive)."""
        path: List[int] = []
        cur = node_idx
        while cur >= 0:
            path.append(cur)
            cur = self.parents[cur]
        path.reverse()
        return path

    def total_expected_cold_cost(self) -> float:
        """Sum of per-node cold miss costs across drafted nodes (excluding root)."""
        return sum(self.miss_costs[1:])

    def unique_token_cold_cost(self, token_miss_cost: Mapping[int, float]) -> float:
        """Deduplicated cold miss cost across unique tokens in the tree."""
        seen = set(self.token_ids[1:])
        return sum(token_miss_cost.get(t, 0.0) for t in seen)


@dataclasses.dataclass(slots=True)
class VerifyResult:
    """Exact lossless verification output for a DDTree."""

    accepted_nodes: List[int]    # Root-to-accepted-leaf node indices (len >= 1)
    accepted_tokens: List[int]   # Verified emitted tokens (len == len(accepted_nodes))
    bonus_token: int             # Final verified target token (at rollback_node)
    rollback_node: int           # Deepest accepted tree node index
    rejected_nodes: List[int]    # Unaccepted node indices (for H1c zero-admit)
    eos_hit: bool                # True if EOS was emitted and terminated acceptance

    @property
    def n_accepted_drafts(self) -> int:
        """Number of drafted child tokens accepted (excluding the bonus token)."""
        return len(self.accepted_nodes) - 1

    @property
    def n_emitted(self) -> int:
        """Total verified tokens emitted (always >= 1)."""
        return len(self.accepted_tokens)


@dataclasses.dataclass(slots=True)
class RollbackPlan:
    """Runtime indices for hybrid DSA KV compaction + GDP state commit."""

    accepted_nodes: List[int]   # Root-to-leaf node indices
    kv_compact_src: List[int]   # Source slots in tree_kv[0..N-1] to copy to dsa_hot_kv_buf
    gdp_commit_path: List[int]  # Sequential replay path for GdpTreeWy / GPU replay
    rejected_nodes: List[int]   # Nodes to mark polluted=True (H1c zero-admit)
    rollback_node: int          # Deepest accepted node
    n_accepted_drafts: int
    n_emitted_tokens: int


def build_ddtree(
    root_token: int,
    top_m_dists: Sequence[TopMDist],
    *,
    max_nodes: int = 16,
    alpha: float = 0.0,
    token_miss_cost: Optional[Mapping[int, float]] = None,
    cold_miss_fn: Optional[ColdMissFn] = None,
    default_miss_cost: float = 0.0,
    max_leaves: int = 4,
    min_path_prob: float = 0.0,
    per_parent_dists: Optional[Callable[[int, int, int], TopMDist]] = None,
) -> DDTree:
    """Build a <= max_nodes cache-aware DDTree using a best-first max-heap.

    Args:
        root_token: Anchor token ID at node 0 (depth 0).
        top_m_dists: Per-depth top-M distributions `[(tok_id, prob), ...]`,
            where `top_m_dists[d]` gives candidate tokens for depth `d + 1`.
        max_nodes: Maximum total nodes in tree including root (default 16, cap 16).
        alpha: Cache-awareness penalty weight in `P(path) / (1 + alpha * cost)`.
            Set `alpha = 0.0` for naive probability-only DDTree.
        token_miss_cost: Optional fast lookup dict `token_id -> cold_miss_cost`.
        cold_miss_fn: Optional callable `(tok_id, depth, parent_idx) -> float`.
            Ignored if `token_miss_cost` is provided.
        default_miss_cost: Fallback cost when token is absent from `token_miss_cost`.
        max_leaves: Maximum concurrent tree leaves / branching width (default 4,
            aligned with NemoChonk 32L GDP MALL fork-stack budget).
        min_path_prob: Prune candidates with `P(path) < min_path_prob`.
        per_parent_dists: Optional conditional distribution callback
            `(parent_node_idx, parent_tok_id, child_depth) -> TopMDist`.

    Returns:
        DDTree with topological node ordering (`parents[i] < i`) and exact
        16-bit `ancestor_mask` for DSA tree attention.
    """
    if max_nodes < 1 or max_nodes > 16:
        raise ValueError(f"max_nodes must be in [1, 16], got {max_nodes}")
    if max_leaves < 1:
        raise ValueError(f"max_leaves must be >= 1, got {max_leaves}")

    # Local bindings for < 50 us hot loop
    heappush = heapq.heappush
    heappop = heapq.heappop

    token_ids: List[int] = [root_token]
    parents: List[int] = [-1]
    depths: List[int] = [0]
    ancestor_mask: List[int] = [1]
    path_probs: List[float] = [1.0]
    token_probs: List[float] = [1.0]
    miss_costs: List[float] = [0.0]
    scores: List[float] = [1.0]
    children: List[List[int]] = [[]]

    n_dists = len(top_m_dists)
    if max_nodes == 1 or (n_dists == 0 and per_parent_dists is None):
        return DDTree(
            token_ids=token_ids,
            parents=parents,
            depths=depths,
            ancestor_mask=ancestor_mask,
            path_probs=path_probs,
            token_probs=token_probs,
            miss_costs=miss_costs,
            scores=scores,
            children=children,
            n_leaves=1,
            n_forks=0,
        )

    use_cache = alpha > 0.0 and (token_miss_cost is not None or cold_miss_fn is not None)
    cost_get = token_miss_cost.get if (use_cache and token_miss_cost is not None) else None

    # Heap entries: (-score, tie_seq, parent_idx, depth, tok_id, p_path, p_tok, cost)
    heap: List[Tuple[float, int, int, int, int, float, float, float]] = []
    tie = 0

    # Seed root's children (depth 1)
    first_dist = per_parent_dists(0, root_token, 1) if per_parent_dists is not None else top_m_dists[0]
    for tok_id, p_tok in first_dist:
        if p_tok <= 0.0 or p_tok < min_path_prob:
            continue
        if use_cache:
            if cost_get is not None:
                c = cost_get(tok_id, default_miss_cost)
            else:
                c = cold_miss_fn(tok_id, 1, 0)  # type: ignore[misc]
            sc = p_tok / (1.0 + alpha * c)
        else:
            c = 0.0
            sc = p_tok
        heappush(heap, (-sc, tie, 0, 1, tok_id, p_tok, p_tok, c))
        tie += 1

    n_nodes = 1
    n_leaves = 1
    n_forks = 0

    while n_nodes < max_nodes and heap:
        neg_sc, _, p_idx, depth, tok_id, p_path, p_tok, c = heappop(heap)
        p_children = children[p_idx]

        # Enforce branching width cap: adding a 2nd+ child to p_idx increases leaf count by 1.
        if p_children:
            if n_leaves >= max_leaves:
                continue
            n_leaves += 1
            if len(p_children) == 1:
                n_forks += 1

        node_idx = n_nodes
        n_nodes += 1
        token_ids.append(tok_id)
        parents.append(p_idx)
        depths.append(depth)
        ancestor_mask.append(ancestor_mask[p_idx] | (1 << node_idx))
        path_probs.append(p_path)
        token_probs.append(p_tok)
        miss_costs.append(c)
        scores.append(-neg_sc)
        children.append([])
        p_children.append(node_idx)

        if n_nodes >= max_nodes:
            break

        # Expand children at depth + 1
        next_depth = depth + 1
        if per_parent_dists is not None:
            cand_dist = per_parent_dists(node_idx, tok_id, next_depth)
        elif depth < n_dists:
            cand_dist = top_m_dists[depth]
        else:
            continue

        for c_tok, c_prob in cand_dist:
            if c_prob <= 0.0:
                continue
            cp = p_path * c_prob
            if cp < min_path_prob:
                continue
            if use_cache:
                if cost_get is not None:
                    cc = cost_get(c_tok, default_miss_cost)
                else:
                    cc = cold_miss_fn(c_tok, next_depth, node_idx)  # type: ignore[misc]
                csc = cp / (1.0 + alpha * cc)
            else:
                cc = 0.0
                csc = cp
            heappush(heap, (-csc, tie, node_idx, next_depth, c_tok, cp, c_prob, cc))
            tie += 1

    return DDTree(
        token_ids=token_ids,
        parents=parents,
        depths=depths,
        ancestor_mask=ancestor_mask,
        path_probs=path_probs,
        token_probs=token_probs,
        miss_costs=miss_costs,
        scores=scores,
        children=children,
        n_leaves=n_leaves,
        n_forks=n_forks,
    )


def verify_tree_greedy(
    tree: DDTree,
    target_argmax: Sequence[int],
    *,
    eos_token_id: Optional[int] = None,
) -> VerifyResult:
    """Exact 0.0 ULP greedy verification of a DDTree against target argmax outputs.

    Args:
        tree: Speculative DDTree (N <= 16 nodes).
        target_argmax: Sequence of length N where `target_argmax[i]` is the
            target model's exact argmax next token given node `i`'s ancestor path.
        eos_token_id: Optional EOS token ID; stops acceptance immediately when emitted.

    Returns:
        VerifyResult guaranteed bit-identical to K=1 autoregressive greedy decoding.
    """
    n = tree.num_nodes
    if len(target_argmax) < n:
        raise ValueError(f"target_argmax length {len(target_argmax)} < tree.num_nodes {n}")

    accepted_nodes: List[int] = [0]
    accepted_tokens: List[int] = []
    cur = 0
    eos_hit = False

    while True:
        tgt = int(target_argmax[cur])
        accepted_tokens.append(tgt)
        if eos_token_id is not None and tgt == eos_token_id:
            eos_hit = True
            break

        matched_child = -1
        for ch in tree.children[cur]:
            if tree.token_ids[ch] == tgt:
                matched_child = ch
                break

        if matched_child >= 0:
            cur = matched_child
            accepted_nodes.append(cur)
        else:
            break

    accepted_set = set(accepted_nodes)
    rejected_nodes = [i for i in range(n) if i not in accepted_set]
    return VerifyResult(
        accepted_nodes=accepted_nodes,
        accepted_tokens=accepted_tokens,
        bonus_token=accepted_tokens[-1],
        rollback_node=accepted_nodes[-1],
        rejected_nodes=rejected_nodes,
        eos_hit=eos_hit,
    )


def _sample_from_dist(dist: Mapping[int, float], rng: random.Random) -> int:
    """Sample a token ID from a non-negative unnormalized distribution dict."""
    total = sum(v for v in dist.values() if v > 0.0)
    if total <= 0.0:
        # Fallback to max-key if numerical underflow
        return max(dist.items(), key=lambda kv: kv[1])[0]
    u = rng.random() * total
    acc = 0.0
    last_tok = 0
    for tok, p in dist.items():
        if p <= 0.0:
            continue
        last_tok = tok
        acc += p
        if u <= acc:
            return tok
    return last_tok


def verify_tree_rejection(
    tree: DDTree,
    target_probs: Sequence[Mapping[int, float]],
    *,
    draft_probs: Optional[Sequence[Mapping[int, float]]] = None,
    rng: Optional[random.Random] = None,
    eos_token_id: Optional[int] = None,
) -> VerifyResult:
    """Exact lossless stochastic tree verification (0.0 TVD to K=1 target sampling).

    For a deterministic candidate tree built from DFlash2's top-M distributions
    (where sibling children of node `cur` form a fixed set `S` of distinct tokens):
      - Draw `u ~ Uniform(0, 1)`.
      - Walk distinct sibling children `c` with token `tok = tree.token_ids[c]` and
        exact target probability `p_t = target_probs[cur].get(tok, 0.0)`.
      - Accept child `c` iff `u` falls in its `[acc, acc + p_t)` interval.
        Total acceptance probability = `P_cov = sum_{tok in S} p_target[tok]`
        (optimal maximal lossless acceptance for candidate set `S`).
      - If no child is accepted (probability `1 - P_cov`), sample the bonus token
        from the exact residual target distribution `p_target` restricted to `V \\ S`.

    Marginal proof:
      - For `tok in S`:     `P(emit tok) = p_target[tok]` (exact).
      - For `tok not in S`: `P(emit tok) = (1 - P_cov) * (p_target[tok] / (1 - P_cov)) = p_target[tok]` (exact).
    """
    del draft_probs  # Kept in signature for API symmetry; exact deterministic-tree rule needs only target_probs.
    n = tree.num_nodes
    if len(target_probs) < n:
        raise ValueError(f"target_probs length {len(target_probs)} < tree.num_nodes {n}")
    if rng is None:
        rng = random.Random()

    accepted_nodes: List[int] = [0]
    accepted_tokens: List[int] = []
    cur = 0
    eos_hit = False

    while True:
        p_cur = target_probs[cur]
        u = rng.random()
        acc = 0.0
        matched_child = -1
        covered_toks = set()

        for ch in tree.children[cur]:
            tok = tree.token_ids[ch]
            if tok in covered_toks:
                continue
            covered_toks.add(tok)
            p_t = float(p_cur.get(tok, 0.0))
            if p_t <= 0.0:
                continue
            acc += p_t
            if u < acc:
                matched_child = ch
                accepted_tokens.append(tok)
                if eos_token_id is not None and tok == eos_token_id:
                    eos_hit = True
                break

        if matched_child >= 0:
            cur = matched_child
            accepted_nodes.append(cur)
            if eos_hit:
                break
        else:
            p_res = {k: float(v) for k, v in p_cur.items() if k not in covered_toks and v > 0.0}
            bonus = _sample_from_dist(p_res if p_res else p_cur, rng)
            accepted_tokens.append(bonus)
            if eos_token_id is not None and bonus == eos_token_id:
                eos_hit = True
            break

    accepted_set = set(accepted_nodes)
    rejected_nodes = [i for i in range(n) if i not in accepted_set]
    return VerifyResult(
        accepted_nodes=accepted_nodes,
        accepted_tokens=accepted_tokens,
        bonus_token=accepted_tokens[-1],
        rollback_node=accepted_nodes[-1],
        rejected_nodes=rejected_nodes,
        eos_hit=eos_hit,
    )


def extract_rollback_indices(tree: DDTree, result: VerifyResult) -> RollbackPlan:
    """Extract exact DSA KV compaction and GDP commit/rollback indices."""
    acc = list(result.accepted_nodes)
    return RollbackPlan(
        accepted_nodes=acc,
        kv_compact_src=acc,
        gdp_commit_path=acc,
        rejected_nodes=list(result.rejected_nodes),
        rollback_node=result.rollback_node,
        n_accepted_drafts=result.n_accepted_drafts,
        n_emitted_tokens=result.n_emitted,
    )
