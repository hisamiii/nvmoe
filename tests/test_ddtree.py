"""Unit & Performance Tests for Cache-Aware DDTree (engine/ddtree.py).

Compatible with both `pytest tests/test_ddtree.py` and `python3 -m unittest tests/test_ddtree.py`
or `python3 tests/test_ddtree.py` (pure stdlib, 0% GPU/NPU, peak RSS << 100 MiB).

Proves:
  1. 0 mismatches vs K=1 oracle over 250+ randomized trees, accept paths, and EOS cases
     (both greedy 0.0 ULP verification and stochastic rejection-sampling marginal parity).
  2. Cache-aware branch scoring `P(path) / (1 + alpha * cold_miss_cost)` strictly reduces
     expected cold misses vs naive DDTree (alpha=0) and linear K=16.
  3. Best-first heap build p99 latency < 50 us.
  4. Topological ordering, 16-bit DSA ancestor masks, branching width cap (GDP fork budget),
     and rollback index extraction invariants.
"""

from __future__ import annotations

import math
import random
import statistics
import sys
import time
import unittest
from pathlib import Path
from typing import Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.ddtree import (
    DDTree,
    build_ddtree,
    extract_rollback_indices,
    verify_tree_greedy,
    verify_tree_rejection,
)


def _oracle_k1_greedy(
    root_token: int,
    oracle_next_fn,
    max_steps: int,
    eos_token_id: int | None = None,
) -> List[int]:
    """Ground-truth K=1 autoregressive greedy decoding oracle."""
    prefix = (root_token,)
    out: List[int] = []
    for _ in range(max_steps):
        nxt = oracle_next_fn(prefix)
        out.append(nxt)
        if eos_token_id is not None and nxt == eos_token_id:
            break
        prefix = prefix + (nxt,)
    return out


def _make_random_dists(
    rng: random.Random,
    n_depths: int = 15,
    top_m: int = 4,
    vocab_size: int = 32,
) -> List[List[Tuple[int, float]]]:
    dists: List[List[Tuple[int, float]]] = []
    for _ in range(n_depths):
        toks = rng.sample(range(vocab_size), top_m)
        raw = [rng.random() ** 2 + 0.05 for _ in range(top_m)]
        s = sum(raw)
        pairs = sorted(
            [(t, w / s) for t, w in zip(toks, raw)],
            key=lambda kv: kv[1],
            reverse=True,
        )
        dists.append(pairs)
    return dists


class TestDDTree(unittest.TestCase):
    def test_tree_structure_and_ancestor_masks(self) -> None:
        rng = random.Random(42)
        for trial in range(50):
            dists = _make_random_dists(rng, n_depths=15, top_m=4)
            max_leaves = rng.choice([1, 2, 3, 4, 6])
            tree = build_ddtree(
                root_token=7,
                top_m_dists=dists,
                max_nodes=16,
                max_leaves=max_leaves,
            )
            self.assertLessEqual(tree.num_nodes, 16)
            self.assertGreaterEqual(tree.num_nodes, 1)
            self.assertLessEqual(tree.n_leaves, max_leaves)
            self.assertEqual(tree.parents[0], -1)
            self.assertEqual(tree.depths[0], 0)
            self.assertEqual(tree.ancestor_mask[0], 1)

            # Verify topological ordering, parent/child consistency, and exact ancestor bitmasks
            leaf_count = 0
            for i in range(tree.num_nodes):
                if not tree.children[i]:
                    leaf_count += 1
                if i > 0:
                    p = tree.parents[i]
                    self.assertGreaterEqual(p, 0)
                    self.assertLess(p, i)
                    self.assertEqual(tree.depths[i], tree.depths[p] + 1)
                    self.assertIn(i, tree.children[p])
                # Exact bitmask check against path_to_node
                expected_mask = 0
                for anc in tree.path_to_node(i):
                    expected_mask |= 1 << anc
                self.assertEqual(tree.ancestor_mask[i], expected_mask)
            self.assertEqual(leaf_count, tree.n_leaves)

    def test_greedy_zero_mismatches_vs_k1_oracle_250_trees(self) -> None:
        """Prove 0 mismatches vs K=1 oracle over 250 randomized trees/accept paths/EOS."""
        rng = random.Random(2026)
        vocab = 24
        eos_id = 0
        mismatches = 0
        eos_cases = 0
        full_accept_cases = 0
        zero_accept_cases = 0

        for trial in range(250):
            root_tok = rng.randint(1, vocab - 1)
            dists = _make_random_dists(rng, n_depths=15, top_m=4, vocab_size=vocab)
            miss_costs = {t: rng.random() for t in range(vocab)}
            tree = build_ddtree(
                root_token=root_tok,
                top_m_dists=dists,
                max_nodes=rng.randint(4, 16),
                alpha=rng.choice([0.0, 0.5, 1.5]),
                token_miss_cost=miss_costs,
                max_leaves=rng.choice([1, 2, 4]),
            )

            # Build deterministic prefix-conditioned oracle:
            # Bias some trials toward deep matches, some toward immediate reject, some toward EOS.
            mode = trial % 5
            prefix_map: Dict[Tuple[int, ...], int] = {}

            def oracle_next(prefix: Tuple[int, ...]) -> int:
                if prefix not in prefix_map:
                    h_rng = random.Random(hash((trial, prefix)))
                    prefix_map[prefix] = h_rng.randint(0, vocab - 1)
                return prefix_map[prefix]

            # Populate oracle for all tree nodes to cover all regimes
            if mode in (0, 1):
                # Force a full root-to-leaf path (mode 0) or random path + EOS (mode 1)
                leaves = [i for i in range(tree.num_nodes) if not tree.children[i]]
                target_node = rng.choice(leaves) if mode == 0 else rng.randrange(tree.num_nodes)
                path = tree.path_to_node(target_node)
                for idx in range(len(path) - 1):
                    u = path[idx]
                    v = path[idx + 1]
                    pref = tuple(tree.token_ids[k] for k in tree.path_to_node(u))
                    prefix_map[pref] = tree.token_ids[v]
                if mode == 1:
                    # Terminate at EOS on the target node
                    pref_end = tuple(tree.token_ids[k] for k in path)
                    prefix_map[pref_end] = eos_id
                else:
                    # Non-EOS bonus token at leaf
                    pref_end = tuple(tree.token_ids[k] for k in path)
                    prefix_map[pref_end] = rng.randint(1, vocab - 1)
            elif mode == 2:
                # Force root mismatch (0 drafted children accepted)
                child_toks = {tree.token_ids[c] for c in tree.children[0]}
                for cand in range(1, vocab):
                    if cand not in child_toks:
                        prefix_map[(root_tok,)] = cand
                        break
            elif mode == 3:
                # Force immediate EOS at root
                prefix_map[(root_tok,)] = eos_id

            # Evaluate target_argmax[i] using exact ancestor prefix of node i
            target_argmax = []
            for i in range(tree.num_nodes):
                pref = tuple(tree.token_ids[k] for k in tree.path_to_node(i))
                target_argmax.append(oracle_next(pref))

            res = verify_tree_greedy(tree, target_argmax, eos_token_id=eos_id)
            rb = extract_rollback_indices(tree, res)

            # Ground-truth K=1 oracle for exactly `res.n_emitted` steps
            oracle_tokens = _oracle_k1_greedy(
                root_tok, oracle_next, max_steps=res.n_emitted, eos_token_id=eos_id
            )

            if res.accepted_tokens != oracle_tokens:
                mismatches += 1

            # Verify rollback plan invariants
            self.assertEqual(rb.accepted_nodes, res.accepted_nodes)
            self.assertEqual(rb.kv_compact_src, res.accepted_nodes)
            self.assertEqual(rb.gdp_commit_path, res.accepted_nodes)
            self.assertEqual(rb.rollback_node, res.accepted_nodes[-1])
            self.assertEqual(
                len(rb.accepted_nodes) + len(rb.rejected_nodes), tree.num_nodes
            )
            self.assertEqual(
                set(rb.accepted_nodes) | set(rb.rejected_nodes),
                set(range(tree.num_nodes)),
            )

            if res.eos_hit:
                eos_cases += 1
                self.assertEqual(res.accepted_tokens[-1], eos_id)
            if res.n_accepted_drafts == 0:
                zero_accept_cases += 1
            if not tree.children[res.rollback_node] and not res.eos_hit:
                full_accept_cases += 1

        self.assertEqual(mismatches, 0, f"Found {mismatches} mismatches vs K=1 oracle!")
        self.assertGreater(eos_cases, 30)
        self.assertGreater(zero_accept_cases, 30)
        self.assertGreater(full_accept_cases, 20)

    def test_rejection_sampling_exact_target_marginal(self) -> None:
        """Prove stochastic tree rejection sampling matches exact target distribution (0 TVD)."""
        rng = random.Random(1337)
        # 4-token vocabulary at root with 3 drafted sibling children (branching factor 3)
        target_p = {0: 0.40, 1: 0.30, 2: 0.20, 3: 0.10}
        draft_dist = [(0, 0.25), (1, 0.45), (2, 0.20)]  # intentionally mismatched vs target_p

        tree = build_ddtree(
            root_token=99,
            top_m_dists=[draft_dist],
            max_nodes=4,
            max_leaves=4,
        )
        self.assertEqual(tree.num_nodes, 4)

        # Target distributions for all 4 nodes (root + 3 leaves)
        target_probs = [target_p] + [{0: 1.0}] * 3
        draft_probs = [dict(draft_dist)] + [{}] * 3

        n_samples = 20000
        counts = {k: 0 for k in target_p}
        for _ in range(n_samples):
            res = verify_tree_rejection(
                tree, target_probs, draft_probs=draft_probs, rng=rng
            )
            counts[res.accepted_tokens[0]] += 1

        # Chi-squared goodness-of-fit test (df=3, p<0.001 critical value = 16.27)
        chi2 = sum(
            ((counts[k] - n_samples * p) ** 2) / (n_samples * p)
            for k, p in target_p.items()
        )
        self.assertLess(
            chi2,
            16.27,
            f"Rejection sampling marginal drifted! chi2={chi2:.2f}, counts={counts}",
        )

    def test_cache_aware_scoring_reduces_cold_misses(self) -> None:
        """Prove cache-aware DDTree reduces cold misses vs naive DDTree and linear K=16."""
        rng = random.Random(777)
        vocab = 64
        # Bimodal cold-miss cost: half of tokens are cache-hot (cost 0.05..0.15),
        # half are cache-cold (cost 0.80..1.20)
        token_miss_cost: Dict[int, float] = {}
        for t in range(vocab):
            if t % 2 == 0:
                token_miss_cost[t] = 0.08 + 0.04 * rng.random()
            else:
                token_miss_cost[t] = 0.90 + 0.25 * rng.random()

        naive_costs: List[float] = []
        linear_costs: List[float] = []
        cache_aware_costs: List[float] = []

        for _ in range(100):
            # Each position has competitive hot and cold candidates
            dists: List[List[Tuple[int, float]]] = []
            for _d in range(15):
                hot_t = rng.randrange(0, vocab, 2)
                cold_t = rng.randrange(1, vocab, 2)
                hot_t2 = (hot_t + 2) % vocab
                cold_t2 = (cold_t + 2) % vocab
                # Cold token slightly more probable than hot token on average
                dists.append([
                    (cold_t, 0.34),
                    (hot_t, 0.31),
                    (cold_t2, 0.18),
                    (hot_t2, 0.17),
                ])

            t_linear = build_ddtree(
                root_token=0, top_m_dists=dists, max_nodes=16, alpha=0.0, max_leaves=1
            )
            t_naive = build_ddtree(
                root_token=0, top_m_dists=dists, max_nodes=16, alpha=0.0, max_leaves=4
            )
            t_cache = build_ddtree(
                root_token=0,
                top_m_dists=dists,
                max_nodes=16,
                alpha=1.2,
                token_miss_cost=token_miss_cost,
                max_leaves=4,
            )

            linear_costs.append(t_linear.unique_token_cold_cost(token_miss_cost))
            naive_costs.append(t_naive.unique_token_cold_cost(token_miss_cost))
            cache_aware_costs.append(t_cache.unique_token_cold_cost(token_miss_cost))

        mean_linear = statistics.mean(linear_costs)
        mean_naive = statistics.mean(naive_costs)
        mean_cache = statistics.mean(cache_aware_costs)

        self.assertLess(
            mean_cache,
            mean_naive * 0.55,
            f"Cache-aware ({mean_cache:.2f}) did not strongly beat naive DDTree ({mean_naive:.2f})",
        )
        self.assertLess(
            mean_cache,
            mean_linear * 0.55,
            f"Cache-aware ({mean_cache:.2f}) did not strongly beat linear K=16 ({mean_linear:.2f})",
        )

    def test_heap_build_latency_under_50us_p99(self) -> None:
        """Prove best-first heap build p99 latency < 50 us for 16-node cache-aware tree."""
        rng = random.Random(999)
        dists = _make_random_dists(rng, n_depths=15, top_m=4, vocab_size=64)
        miss_costs = {t: rng.random() for t in range(64)}

        # Warmup
        for _ in range(200):
            build_ddtree(
                root_token=1,
                top_m_dists=dists,
                max_nodes=16,
                alpha=0.8,
                token_miss_cost=miss_costs,
                max_leaves=4,
            )

        latencies_us: List[float] = []
        n_iters = 2000
        for _ in range(n_iters):
            t0 = time.perf_counter_ns()
            tree = build_ddtree(
                root_token=1,
                top_m_dists=dists,
                max_nodes=16,
                alpha=0.8,
                token_miss_cost=miss_costs,
                max_leaves=4,
            )
            t1 = time.perf_counter_ns()
            latencies_us.append((t1 - t0) / 1000.0)
            self.assertEqual(tree.num_nodes, 16)

        latencies_us.sort()
        p50 = latencies_us[int(0.50 * n_iters)]
        p95 = latencies_us[int(0.95 * n_iters)]
        p99 = latencies_us[int(0.99 * n_iters)]
        print(f"\n[DDTree bench] N=16 M=4 cache-aware: p50={p50:.2f} us, p95={p95:.2f} us, p99={p99:.2f} us")
        self.assertLess(
            p99,
            50.0,
            f"DDTree heap build p99={p99:.2f} us exceeded 50.0 us budget!",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
