#!/usr/bin/env python3
"""CPU-only unit & property tests for the v6 speculative-decode glue:
engine/omnisuffix.py (OmniSuffix-2026), engine/dynk_controller.py
(DynK + CausalCut + H1c) and engine/pearl_spec.py (PEARL async overlap loop).

Stdlib only (zero torch, zero numpy), 100% CPU-only: never opens /dev/kfd,
/dev/dri/* or /dev/accel/*; a final /proc/self/fd scan proves it. Run with:

  nice -n 19 OMP_NUM_THREADS=1 HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" \\
      python3 tests/test_spec_glue.py            # direct runner
  python3 -m pytest tests/test_spec_glue.py -q   # or pytest, same test_* fns

Coverage:
  - OmniSuffix hit/miss/confidence gating, bounded memory (<= 16 MiB at 100K+
    tokens, fixed-capacity table), lookup latency < 50 us/step at 100K+ context.
  - DynK transitions (hot expand to 8/16, cold backoff to 4/2/1, miss-cost
    signal), CausalCut truncation semantics, H1c zero-admit/deferred admission.
  - Exact greedy token equivalence vs a K=1 AR oracle across 120+ randomized
    scenarios (0% / 100% / partial accept, EOS mid-block, OmniSuffix hits,
    PEARL overlap hit/miss/cancel races, DynK transitions, CausalCut
    truncation, H1c deferred admission) with telemetry invariants.
  - PEARL thread-mode race tests (event-gated, deterministic) and verify
    contract enforcement.
  - TlwuDaemonDraftBackend adapter mapping against a fake client (no real
    daemon, no NPU fd), HybridDraftBackend bypass/fallback.
"""

from __future__ import annotations

import os

os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "1")

import random
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.dynk_controller import CausalCut, DynKController, H1cCoordinator
from engine.omnisuffix import OmniSuffixDrafter
from engine.pearl_spec import (
    AsyncDraftDispatcher,
    DraftProposal,
    FunctionVerifyBackend,
    HybridDraftBackend,
    OmniSuffixDraftBackend,
    PearlSpecLoop,
    TlwuDaemonDraftBackend,
    VerifyOutcome,
    _DraftFuture,
)
from engine.tlwu_daemon_client import MAX_CTX_TOKENS, STATUS_OK, TlwuDraft

MASK64 = (1 << 64) - 1


def _mix64(x: int) -> int:
    x &= MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK64
    return (x ^ (x >> 31)) & MASK64


# ---------------------------------------------------------------------------
# toy target model: pure deterministic next-token function
# ---------------------------------------------------------------------------

VOCAB = 48
EOS_ID = VOCAB - 1


def make_toy_target(seed: int, eos_rate: int = 6, copy_rate: int = 34):
    """Pure function of context: mix of random tokens, copy-from-4-back
    repetition (feed OmniSuffix hits) and EOS. Deterministic per (seed, ctx)."""

    def next_token(ctx) -> int:
        n = len(ctx)
        a = ctx[-1] if n >= 1 else -1
        b = ctx[-2] if n >= 2 else -1
        c = ctx[-3] if n >= 3 else -1
        h = _mix64((seed * 0x9E3779B1 + a * 0x85EBCA6B + b * 0xC2B2AE35 + c * 0x27D4EB2F + (n // 5) * 0x165667B1) & MASK64)
        r = h % 100
        if r < eos_rate:
            return EOS_ID
        if r < eos_rate + copy_rate and n >= 4:
            return int(ctx[-4])
        return h % (VOCAB - 1)

    return next_token


def ar_oracle(next_token, prompt, max_tokens, eos_id=EOS_ID):
    """Pure K=1 greedy AR decode: the bit-exact reference."""
    ctx = [int(t) for t in prompt]
    out = []
    while len(out) < max_tokens:
        t = int(next_token(ctx))
        ctx.append(t)
        out.append(t)
        if eos_id is not None and t == eos_id:
            break
    return out[:max_tokens]


def make_prompt(seed: int, lo: int = 8, hi: int = 40):
    rng = random.Random(seed)
    n = rng.randint(lo, hi)
    return [rng.randrange(VOCAB - 1) for _ in range(n)]


# ---------------------------------------------------------------------------
# test draft backends
# ---------------------------------------------------------------------------


class OracleDraftBackend:
    """Proposes the true greedy continuation (100% accept)."""

    def __init__(self, next_token, source: str = "oracle"):
        self.next_token = next_token
        self.source = source
        self.calls = 0

    def propose(self, context, k: int) -> DraftProposal:
        self.calls += 1
        ctx = list(context)
        toks = []
        for _ in range(k):
            t = int(self.next_token(ctx))
            ctx.append(t)
            toks.append(t)
        return DraftProposal(tuple(toks), tuple(1.0 for _ in toks), self.source, 0.0)


class RandomDraftBackend:
    """Seeded per-call RNG drafts (~1/VOCAB accept). Deterministic given
    (seed, context tail, k) so runs are reproducible."""

    def __init__(self, seed: int, source: str = "random"):
        self.seed = seed
        self.source = source
        self.calls = 0

    def propose(self, context, k: int) -> DraftProposal:
        self.calls += 1
        h = _mix64(self.seed + hash(tuple(context[-8:])) * 0x9E3779B1 + k)
        rng = random.Random(h)
        toks = tuple(rng.randrange(VOCAB - 1) for _ in range(k))
        confs = tuple(rng.random() for _ in range(k))
        return DraftProposal(toks, confs, self.source, 0.0)


class PartialDraftBackend:
    """First `j` tokens correct (queried from the target), rest random."""

    def __init__(self, next_token, j: int, seed: int = 0):
        self.next_token = next_token
        self.j = j
        self.rng = random.Random(seed)
        self.calls = 0

    def propose(self, context, k: int) -> DraftProposal:
        self.calls += 1
        ctx = list(context)
        toks = []
        for i in range(k):
            if i < self.j:
                t = int(self.next_token(ctx))
            else:
                t = self.rng.randrange(VOCAB - 1)
            ctx.append(t)
            toks.append(t)
        return DraftProposal(tuple(toks), tuple(0.9 if i < self.j else 0.1 for i in range(k)), "partial", 0.0)


class CountingDraftBackend:
    """Wraps a backend; records call contexts."""

    def __init__(self, inner):
        self.inner = inner
        self.calls = 0
        self.contexts = []

    def propose(self, context, k: int) -> DraftProposal:
        self.calls += 1
        self.contexts.append(tuple(context))
        return self.inner.propose(context, k)


# ---------------------------------------------------------------------------
# 1. OmniSuffix
# ---------------------------------------------------------------------------


def test_omnisuffix_hit_miss_and_confidence():
    d = OmniSuffixDrafter(order=8, capacity=1 << 16, max_k=16, min_count=2, min_conf=0.5)
    block = [10, 11, 12, 13, 14, 15, 16, 17]
    prompt = block * 50 + [1, 2, 3] + block * 50
    d.observe_many(prompt)
    draft = d.propose(16, tail=prompt[-8:])
    assert draft.hit
    assert draft.tokens[:8] == tuple(block), draft.tokens
    assert all(0.0 < c <= 1.0 for c in draft.confs)
    assert draft.lookup_us >= 0.0

    # unseen tail -> clean miss
    miss = d.propose(8, tail=[90, 91, 92, 93])
    assert not miss.hit and miss.tokens == ()

    # min_count gating: an n-gram seen once fails min_count=2
    d2 = OmniSuffixDrafter(order=4, capacity=1 << 16, min_count=2, min_conf=0.0)
    d2.observe_many([5, 6, 7, 8, 5, 6, 7, 8])
    assert not d2.propose(4, tail=[5, 6, 7, 8]).hit
    d2.observe_many([5, 6, 7, 8])
    assert d2.propose(4, tail=[5, 6, 7, 8]).hit

    # min_conf gating: majority successor below threshold -> miss
    d3 = OmniSuffixDrafter(order=2, capacity=1 << 16, min_count=1, min_conf=0.9)
    # n-gram (1,2) followed by 3 three times and by 4 once -> conf 0.75 < 0.9
    d3.observe_many([1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 4])
    assert not d3.propose(2, tail=[1, 2]).hit
    d3b = OmniSuffixDrafter(order=2, capacity=1 << 16, min_count=1, min_conf=0.5)
    d3b.observe_many([1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 4])
    hit = d3b.propose(2, tail=[1, 2])
    assert hit.hit and hit.tokens[0] == 3

    # internal-ring propose (tail=None) uses observed context
    d4 = OmniSuffixDrafter(order=4, capacity=1 << 16)
    d4.observe_many([5, 6, 7, 8] * 30)
    dr = d4.propose(8)
    assert dr.tokens[:4] == (5, 6, 7, 8), dr.tokens

    # reset clears everything
    d4.reset()
    assert d4.stats()["observations"] == 0
    assert not d4.propose(4).hit
    print("  omnisuffix hit/miss/confidence: ok")


def _reference_draft(observed, tail, order, k, min_count, min_conf):
    """Naive O(n) reference: replays the same per-n-gram Boyer-Moore majority
    vote the drafter's table keeps (independent implementation), then drafts
    longest-match-first with the same gating. Validates the rolling hashes,
    key mixing, probing and chaining against a dict-based ground truth."""
    state = {}  # (m, gram) -> [succ, cnt, tot]
    n = len(observed)
    for p in range(n):
        tok = observed[p]
        for m in range(1, order + 1):
            if p < m:
                continue
            gram = tuple(observed[p - m : p])
            e = state.get((m, gram))
            if e is None:
                state[(m, gram)] = [tok, 1, 1]
            else:
                e[2] += 1
                if e[0] == tok:
                    e[1] += 1
                else:
                    e[1] -= 1
                    if e[1] <= 0:
                        e[0] = tok
                        e[1] = 1
    ctx = list(tail)
    out = []
    for _ in range(k):
        picked = None
        for m in range(min(order, len(ctx)), 0, -1):
            e = state.get((m, tuple(ctx[-m:])))
            if e is None:
                continue
            succ, cnt, tot = e
            if cnt >= min_count and tot > 0 and cnt / tot >= min_conf:
                picked = succ
                break
        if picked is None:
            break
        out.append(picked)
        ctx.append(picked)
    return tuple(out)


def test_omnisuffix_matches_reference():
    # fuzz the rolling-hash + boyer-moore table against the naive reference
    # (min_conf > 0.5 so the majority vote is unambiguous; capacity huge so
    # no eviction interferes)
    for seed in range(30):
        rng = random.Random(seed)
        order = rng.choice([2, 3, 4, 8])
        min_count = rng.choice([1, 2, 3])
        min_conf = rng.choice([0.6, 0.75, 0.9])
        vocab = rng.choice([4, 7, 16])
        n = rng.randint(50, 400)
        # repetitive-biased random sequence so n-grams recur
        observed = []
        while len(observed) < n:
            if observed and rng.random() < 0.6:
                start = rng.randrange(0, max(1, len(observed) - order))
                observed.extend(observed[start : start + rng.randint(1, order + 2)])
            else:
                observed.append(rng.randrange(vocab))
        observed = observed[:n]
        d = OmniSuffixDrafter(
            order=order, capacity=1 << 16, max_k=16, min_count=min_count, min_conf=min_conf
        )
        d.observe_many(observed)
        for _ in range(20):
            tlen = rng.randint(1, order + 2)
            tail = [rng.randrange(vocab) for _ in range(tlen)]
            if rng.random() < 0.5 and len(observed) >= tlen:
                start = rng.randrange(0, len(observed) - tlen)
                tail = observed[start : start + tlen]
            k = rng.randint(1, 8)
            got = d.propose(k, tail=tail).tokens
            want = _reference_draft(observed, tail, order, k, min_count, min_conf)
            assert got == want, (seed, order, min_count, min_conf, tail, got, want)
    print("  omnisuffix matches naive reference: ok (30 seeds x 20 tails)")


def test_omnisuffix_bounded_memory():
    d = OmniSuffixDrafter()  # defaults: capacity 1<<19 -> 10 MiB payload
    assert d.memory_bytes() <= 16 * 1024 * 1024, d.memory_bytes()
    before = _vmrss_bytes()
    rng = random.Random(11)
    block = list(range(200, 208))
    chunk = block * 3 + [rng.randrange(1000) for _ in range(7)]
    big = chunk * (120000 // len(chunk) + 1)
    big = big[:120000]
    d.observe_many(big)
    after = _vmrss_bytes()
    stats = d.stats()
    assert stats["observations"] == len(big)
    assert stats["filled"] <= d.capacity
    assert d.memory_bytes() <= 16 * 1024 * 1024
    delta = after - before
    assert delta <= 16 * 1024 * 1024, f"rss delta {delta / 2**20:.1f} MiB > 16 MiB"
    # memory is independent of context length: fixed arrays, bounded fill
    assert d.memory_bytes() == OmniSuffixDrafter().memory_bytes()
    print(
        f"  omnisuffix bounded memory: ok (payload {d.memory_bytes() / 2**20:.1f} MiB, "
        f"rss delta {delta / 2**20:.1f} MiB at {len(big)} tokens, filled {stats['filled']})"
    )


def test_omnisuffix_latency_under_50us():
    d = OmniSuffixDrafter()
    rng = random.Random(7)
    block = list(range(300, 308))
    chunk = block * 3 + [rng.randrange(1000) for _ in range(7)]
    big = (chunk * (100000 // len(chunk) + 1))[:100000]
    d.observe_many(big)
    tail = big[-8:]
    for _ in range(200):  # warm
        d.propose(16, tail=tail)
    n = 2000
    steps = 0
    t0 = time.perf_counter_ns()
    for _ in range(n):
        r = d.propose(16, tail=tail)
        steps += max(1, len(r.tokens))
    t1 = time.perf_counter_ns()
    per_call_us = (t1 - t0) / n / 1e3
    per_step_us = (t1 - t0) / steps / 1e3
    assert per_step_us < 50.0, f"{per_step_us:.1f} us/step >= 50 us"
    print(
        f"  omnisuffix latency: ok ({per_call_us:.1f} us/call, {per_step_us:.2f} us/step "
        f"at {len(big)} observed tokens, {steps} chain steps over {n} calls)"
    )


def _vmrss_bytes() -> int:
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    raise RuntimeError("VmRSS not found")


# ---------------------------------------------------------------------------
# 2. DynK / CausalCut / H1c
# ---------------------------------------------------------------------------


def test_dynk_transitions():
    d = DynKController(initial_k=4, cold_backoff=2, hot_expand=3)
    assert d.choose_k() == 4

    # hot high-accept run expands toward 8..16
    for _ in range(12):
        d.observe(4, 4)
    k_hot = d.choose_k()
    assert k_hot >= 8, (k_hot, d.state())
    for _ in range(20):
        d.observe(16, 16)
    k_hotter = d.choose_k()
    assert k_hotter == 16, (k_hotter, d.state())

    # cold misses back off to <= 4, then 2, then 1
    for _ in range(2):
        d.observe(0, 16, cold_miss=True)
    k_cold = d.choose_k()
    assert k_cold <= 4, (k_cold, d.state())
    for _ in range(2):
        d.observe(0, 16, cold_miss=True)
    assert d.choose_k() <= 2, d.state()
    for _ in range(2):
        d.observe(0, 16, cold_miss=True)
    assert d.choose_k() == 1, d.state()

    # miss-cost signal without the explicit flag also counts as cold
    d2 = DynKController(cold_backoff=2)
    for _ in range(3):
        d2.observe(2, 4, miss_cost_us=900.0, verify_cost_us=100.0)
    assert d2.cold_streak == 3
    assert d2.choose_k() <= 4

    # recovery: hot again after cold
    for _ in range(12):
        d.observe(4, 4)
    assert d.choose_k() >= 4, d.state()

    # reset restores initial state
    d.reset()
    assert d.choose_k() == 4 and d.steps == 0
    print("  dynk transitions: ok")


def test_causal_cut():
    cc = CausalCut(tau=0.5)
    r = cc.cut([1, 2, 3, 4], [0.9, 0.8, 0.3, 0.9])
    assert r.tokens == (1, 2) and r.cut_at == 2 and r.truncated
    assert r.confs == (0.9, 0.8)

    r = cc.cut([1, 2], [0.9, 0.8])
    assert r.tokens == (1, 2) and not r.truncated

    # collapse at the first token -> empty draft (caller takes a K=1 step)
    r = cc.cut([1, 2], [0.1, 0.9])
    assert r.tokens == () and r.truncated and r.cut_at == 0

    # min_keep forces at least one token
    cc1 = CausalCut(tau=0.5, min_keep=1)
    r = cc1.cut([1, 2], [0.1, 0.9])
    assert r.tokens == (1,)

    # missing confs pad to 0.0 -> cut; None confs mean full confidence
    r = cc.cut([1, 2, 3], [0.9])
    assert r.tokens == (1,) and r.truncated
    r = cc.cut([1, 2, 3], None)
    assert r.tokens == (1, 2, 3) and not r.truncated
    r = cc.cut([], [])
    assert r.tokens == () and not r.truncated
    assert cc.cuts >= 3
    print("  causalcut truncation: ok")


def test_h1c_zero_admit():
    admitted_by_cache = []
    h = H1cCoordinator(admit_fn=admitted_by_cache.append)

    # outside a window: immediate admission
    assert h.should_admit(5)
    assert h.request_admission(5) is True
    assert admitted_by_cache == [5]

    # inside a window: zero admit, requests queue
    h.begin_verify_window()
    assert h.zero_admit and h.window_open
    assert not h.should_admit(6)
    assert h.request_admission(6) is False
    assert h.request_admission(7) is False
    assert admitted_by_cache == [5]  # nothing admitted mid-window
    h.note_rejected([8, 9])

    # close: exactly the accepted tokens are admitted, in order; the queued
    # non-accepted token is dropped
    out = h.end_verify_window([6, 10])
    assert out == (6, 10)
    assert not h.zero_admit and not h.window_open
    assert admitted_by_cache == [5, 6, 10]
    assert h.admitted == [5, 6, 10]
    assert h.dropped == [7]
    assert h.rejected_count == 2
    assert 8 not in h.admitted and 9 not in h.admitted

    # abort drops the queue and admits nothing
    h.begin_verify_window()
    h.request_admission(11)
    h.abort_window()
    assert not h.zero_admit
    assert 11 in h.dropped and 11 not in h.admitted

    # misuse raises
    try:
        h.begin_verify_window()
        h.begin_verify_window()
        raise AssertionError("double begin must raise")
    except RuntimeError:
        h.abort_window()
    try:
        h.end_verify_window([1])
        raise AssertionError("end without begin must raise")
    except RuntimeError:
        pass
    print("  h1c zero-admit: ok")


# ---------------------------------------------------------------------------
# 3. exact greedy equivalence vs K=1 oracle (randomized property test)
# ---------------------------------------------------------------------------


def _run_scenario(seed: int) -> dict:
    rng = random.Random(seed * 7919 + 13)
    strategy = rng.choice(["oracle", "random", "partial", "hybrid"])
    if strategy == "hybrid":
        # periodic prompt + copy-heavy target so OmniSuffix actually hits
        block = [rng.randrange(VOCAB - 1) for _ in range(4)]
        prompt = (block * 20)[: rng.randint(8, 40)]
        next_token = make_toy_target(seed, eos_rate=rng.choice([0, 4]), copy_rate=70)
    else:
        next_token = make_toy_target(
            seed, eos_rate=rng.choice([0, 4, 6, 10]), copy_rate=rng.choice([0, 20, 34, 50])
        )
        prompt = make_prompt(seed)
    max_tokens = rng.choice([32, 64, 96])

    # draft backend strategy
    omnisuffix = None
    hybrid = None
    if strategy == "oracle":
        draft = OracleDraftBackend(next_token)
    elif strategy == "random":
        draft = RandomDraftBackend(seed)
    elif strategy == "partial":
        draft = PartialDraftBackend(next_token, j=rng.choice([0, 1, 2, 3]), seed=seed)
    else:
        omnisuffix = OmniSuffixDrafter(order=8, capacity=1 << 15, max_k=16)
        hybrid = HybridDraftBackend(
            OmniSuffixDraftBackend(omnisuffix), RandomDraftBackend(seed + 1)
        )
        draft = hybrid

    dynk = DynKController(initial_k=rng.choice([1, 2, 4])) if rng.random() < 0.5 else None
    causal_cut = CausalCut(tau=rng.choice([0.3, 0.5, 0.7])) if rng.random() < 0.5 else None
    h1c = H1cCoordinator() if rng.random() < 0.5 else None
    overlap = rng.random() < 0.7

    verify = FunctionVerifyBackend(next_token, eos_id=EOS_ID)
    loop = PearlSpecLoop(
        draft,
        verify,
        dynk=dynk,
        causal_cut=causal_cut,
        h1c=h1c,
        eos_id=EOS_ID,
        default_k=rng.choice([1, 2, 4, 8]),
        max_k=16,
        overlap=overlap,
        overlap_mode="deferred",
    )
    result = loop.run(prompt, max_tokens)
    oracle = ar_oracle(next_token, prompt, max_tokens)

    assert list(result.tokens) == oracle, (
        f"seed={seed} strategy={strategy}: spec {list(result.tokens)[:24]} != oracle {oracle[:24]}"
    )
    t = result.telemetry
    assert 0.0 <= t.accept_rate <= 1.0
    assert t.verify_steps >= 1
    assert t.tokens_committed >= len(result.tokens)
    assert t.rollbacks >= 0
    if h1c is not None:
        # every committed token admitted exactly once, in order; rejected
        # draft tokens never admitted
        committed = list(result.context[len(prompt):])
        assert h1c.admitted == committed, (seed, h1c.admitted[:16], committed[:16])
        assert not (set(h1c.dropped) & set(h1c.admitted))
    if omnisuffix is not None:
        # only prompt + committed tokens were ever indexed (reset observes the
        # prompt once; rejected draft tokens are never observed)
        assert omnisuffix.observations == len(prompt) + t.tokens_committed
    if hybrid is not None:
        assert t.omnisuffix_hits == hybrid.hits
    return {
        "seed": seed,
        "strategy": strategy,
        "steps": t.verify_steps,
        "accept_rate": t.accept_rate,
        "overlap_hits": t.pearl_overlap_hits,
        "overlap_misses": t.pearl_overlap_misses,
        "omnisuffix_hits": t.omnisuffix_hits,
        "rollbacks": t.rollbacks,
    }


def test_greedy_equivalence_randomized():
    stats = {"oracle": 0, "random": 0, "partial": 0, "hybrid": 0}
    total_overlap_hits = 0
    total_omni_hits = 0
    n = 120
    for seed in range(n):
        info = _run_scenario(seed)
        stats[info["strategy"]] += 1
        total_overlap_hits += info["overlap_hits"]
        total_omni_hits += info["omnisuffix_hits"]
    assert sum(stats.values()) == n
    assert stats["hybrid"] > 0 and stats["oracle"] > 0 and stats["random"] > 0
    assert total_omni_hits > 0, "omnisuffix hit path never exercised in property test"
    print(
        f"  greedy equivalence vs K=1 oracle: ok ({n} scenarios {stats}, "
        f"overlap hits {total_overlap_hits}, omnisuffix hits {total_omni_hits})"
    )


def test_eos_mid_block():
    # target that always emits EOS at absolute position len(prompt)+5
    prompt = [1, 2, 3, 4]

    def next_token(ctx):
        if len(ctx) >= len(prompt) + 5:
            return EOS_ID
        return (len(ctx) * 7 + 3) % (VOCAB - 1)

    # draft backend that blindly proposes past EOS
    class PastEOS:
        def propose(self, context, k):
            return DraftProposal(tuple((i * 13 + 1) % (VOCAB - 1) for i in range(k)), tuple(0.9 for _ in range(k)), "past_eos", 0.0)

    verify = FunctionVerifyBackend(next_token, eos_id=EOS_ID)
    loop = PearlSpecLoop(PastEOS(), verify, eos_id=EOS_ID, default_k=8, overlap=True)
    result = loop.run(prompt, 64)
    oracle = ar_oracle(next_token, prompt, 64)
    assert list(result.tokens) == oracle
    assert result.tokens[-1] == EOS_ID
    assert len(result.tokens) == 6  # 5 generated + EOS at position len(prompt)+5
    assert result.telemetry.eos_steps == 1
    # pending pre-draft cancelled at EOS; no thread leaks (deferred mode)
    print("  eos mid-block: ok")


def test_causal_cut_zero_falls_back_to_k1():
    next_token = make_toy_target(99)
    prompt = make_prompt(99)
    draft = OracleDraftBackend(next_token)
    verify = FunctionVerifyBackend(next_token, eos_id=EOS_ID)
    cc = CausalCut(tau=1.1)  # everything below tau -> always cut to empty
    loop = PearlSpecLoop(draft, verify, causal_cut=cc, eos_id=EOS_ID, default_k=8, overlap=False)
    result = loop.run(prompt, 48)
    oracle = ar_oracle(next_token, prompt, 48)
    assert list(result.tokens) == oracle
    assert result.telemetry.causal_cut_truncations > 0
    assert result.telemetry.draft_tokens_proposed == 0
    assert result.telemetry.verify_steps == len(result.tokens)  # pure K=1 steps
    print("  causalcut-to-zero K=1 fallback: ok")


# ---------------------------------------------------------------------------
# 4. PEARL overlap: deferred plumbing + thread races
# ---------------------------------------------------------------------------


def test_pearl_overlap_deferred_hit_and_fallback():
    next_token = make_toy_target(5, eos_rate=0, copy_rate=0)
    prompt = make_prompt(5)

    # full accept -> pre-draft prediction matches -> overlap hit
    draft = CountingDraftBackend(OracleDraftBackend(next_token))
    verify = FunctionVerifyBackend(next_token, eos_id=None)
    loop = PearlSpecLoop(draft, verify, default_k=4, overlap=True, overlap_mode="deferred")
    result = loop.run(prompt, 24)
    assert list(result.tokens) == ar_oracle(next_token, prompt, 24)
    assert result.telemetry.pearl_overlap_hits >= 1, result.telemetry.as_dict()
    assert result.telemetry.pearl_overlap_misses == 0
    # the pre-draft was dispatched with the full-accept predicted context
    # (context + draft tokens at submit time)
    assert any(len(c) > len(prompt) for c in draft.contexts)

    # partial accept -> prediction mismatch -> cancel + fresh draft (fallback)
    draft2 = CountingDraftBackend(PartialDraftBackend(next_token, j=1, seed=3))
    loop2 = PearlSpecLoop(draft2, verify, default_k=8, overlap=True, overlap_mode="deferred")
    result2 = loop2.run(prompt, 24)
    assert list(result2.tokens) == ar_oracle(next_token, prompt, 24)
    assert result2.telemetry.pearl_overlap_misses >= 1, result2.telemetry.as_dict()
    print(
        f"  pearl overlap deferred: ok (hits {result.telemetry.pearl_overlap_hits}, "
        f"fallback misses {result2.telemetry.pearl_overlap_misses})"
    )


def test_pearl_overlap_thread_race():
    next_token = make_toy_target(21, eos_rate=0, copy_rate=0)
    prompt = make_prompt(21)
    verify = FunctionVerifyBackend(next_token, eos_id=None)

    # (a) full-accept overlap hit in thread mode
    counting = CountingDraftBackend(OracleDraftBackend(next_token))
    loop = PearlSpecLoop(counting, verify, default_k=4, overlap=True, overlap_mode="thread")
    result = loop.run(prompt, 20)
    assert list(result.tokens) == ar_oracle(next_token, prompt, 20)
    assert result.telemetry.pearl_overlap_hits >= 1
    assert loop._dispatcher.join(timeout=5.0) == 0, "live dispatcher threads after run()"

    # (b) cancel-before-start: a cancelled future never executes its callable
    ran = []
    fut = _DraftFuture(lambda: ran.append(1) or DraftProposal((1,), (1.0,), "x", 0.0), auto_exec=False)
    fut.cancel()
    assert fut.result(timeout=1.0) is None
    assert ran == []

    # (c) partial accept with in-flight pre-drafts: under any thread
    # interleaving the discarded pre-draft must not affect output, telemetry
    # must account for it, and no thread may leak
    counting2 = CountingDraftBackend(PartialDraftBackend(next_token, j=1, seed=4))
    loop2 = PearlSpecLoop(counting2, verify, default_k=8, overlap=True, overlap_mode="thread")
    result2 = loop2.run(prompt, 20)
    assert list(result2.tokens) == ar_oracle(next_token, prompt, 20)
    t2 = result2.telemetry
    assert t2.pearl_overlap_misses + t2.pearl_overlap_hits >= 1
    assert loop2._dispatcher.join(timeout=5.0) == 0
    print(
        f"  pearl overlap thread race: ok (hits {result.telemetry.pearl_overlap_hits}, "
        f"race misses {t2.pearl_overlap_misses}, stray threads 0)"
    )


def test_verify_contract_enforcement():
    next_token = make_toy_target(33)
    prompt = make_prompt(33)

    class RogueVerify:
        def verify(self, context, draft):
            return VerifyOutcome(accepted_len=1, committed=(999, 888), eos=False)

    h1c = H1cCoordinator()
    loop = PearlSpecLoop(OracleDraftBackend(next_token), RogueVerify(), h1c=h1c, overlap=False)
    loop.reset(prompt)
    try:
        loop.step()
        raise AssertionError("rogue verify must raise")
    except RuntimeError:
        pass
    assert not h1c.zero_admit and not h1c.window_open  # window aborted cleanly

    class OverAccept:
        def verify(self, context, draft):
            return VerifyOutcome(accepted_len=len(draft) + 1, committed=tuple(draft) + (1,), eos=False)

    loop2 = PearlSpecLoop(OracleDraftBackend(next_token), OverAccept(), overlap=False)
    loop2.reset(prompt)
    try:
        loop2.step()
        raise AssertionError("over-accept must raise")
    except RuntimeError:
        pass
    print("  verify contract enforcement: ok")


# ---------------------------------------------------------------------------
# 5. backend adapters
# ---------------------------------------------------------------------------


class _FakeTlwuClient:
    """Mimics TlwuDaemonClient.propose without spawning any daemon."""

    def __init__(self, status=STATUS_OK):
        self.status = status
        self.calls = []

    def propose(self, tap_hidden, context_tokens, max_draft_k, **kw):
        self.calls.append((list(context_tokens), max_draft_k, kw))
        n = min(max_draft_k, 3)
        return TlwuDraft(
            tokens=tuple(100 + i for i in range(n)),
            confs=tuple(0.9 for _ in range(n)),
            latency_us=12,
            status=self.status,
            ipc_us=5.0,
            total_us=7.0,
            n_draft=n,
        )


def test_tlwu_daemon_backend_adapter():
    client = _FakeTlwuClient()
    taps_seen = []

    def tap_fn(ctx):
        taps_seen.append(list(ctx))
        return [bytes(6144)]

    be = TlwuDaemonDraftBackend(client, tap_fn, tap_dtype="bf16")
    ctx = list(range(5000))  # longer than MAX_CTX_TOKENS
    prop = be.propose(ctx, 8)
    assert prop.source == "tlwu"
    assert prop.tokens == (100, 101, 102)
    assert prop.confs == (0.9, 0.9, 0.9)
    assert prop.latency_us == 7.0
    sent_ctx, sent_k, kw = client.calls[0]
    assert sent_ctx == ctx[-MAX_CTX_TOKENS:]  # context capped
    assert sent_k == 8
    assert kw["tap_dtype"] == "bf16"
    assert taps_seen[0] == ctx[-MAX_CTX_TOKENS:]

    # non-OK status: strict raises, non-strict falls back cleanly
    bad = _FakeTlwuClient(status=2)
    be_strict = TlwuDaemonDraftBackend(bad, tap_fn)
    try:
        be_strict.propose([1, 2, 3], 4)
        raise AssertionError("strict must raise")
    except RuntimeError:
        pass
    be_lenient = TlwuDaemonDraftBackend(bad, tap_fn, strict=False)
    prop = be_lenient.propose([1, 2, 3], 4)
    assert prop.tokens == () and prop.source == "tlwu"
    print("  tlwu daemon backend adapter: ok")


def test_hybrid_backend_bypass_and_fallback():
    d = OmniSuffixDrafter(order=4, capacity=1 << 14)
    d.observe_many([5, 6, 7, 8] * 40)
    omni_be = OmniSuffixDraftBackend(d)

    class CountingFallback:
        def __init__(self):
            self.calls = 0

        def propose(self, context, k):
            self.calls += 1
            return DraftProposal((42,), (0.5,), "fallback", 0.0)

        def observe(self, tokens):
            self.observed = getattr(self, "observed", 0) + len(tokens)

    fb = CountingFallback()
    hy = HybridDraftBackend(omni_be, fb)
    hit = hy.propose([5, 6, 7, 8], 4)
    assert hit.source == "omnisuffix" and hit.tokens[:4] == (5, 6, 7, 8)
    assert fb.calls == 0  # NPU latency fully bypassed on a confident hit
    miss = hy.propose([90, 91, 92, 93], 4)
    assert miss.source == "fallback" and fb.calls == 1
    assert hy.hits == 1 and hy.misses == 1
    hy.observe([1, 2, 3])
    assert d.observations == 40 * 4 + 3
    assert fb.observed == 3
    print("  hybrid bypass/fallback: ok")


# ---------------------------------------------------------------------------
# 6. full stack + safety
# ---------------------------------------------------------------------------


def test_full_stack_integration():
    rng = random.Random(77)
    block = [rng.randrange(VOCAB - 1) for _ in range(4)]
    prompt = (block * 20)[:48]

    def next_token(ctx):
        # copy-heavy periodic target: OmniSuffix hits constantly; EOS only
        # far out so the run exercises many verify steps
        n = len(ctx)
        if n >= len(prompt) + 80:
            return EOS_ID
        h = _mix64(77 * 0x9E3779B1 + n * 0x85EBCA6B + (int(ctx[-1]) if ctx else 0))
        r = h % 100
        if r < 88 and n >= 4:
            return int(ctx[-4])
        return h % (VOCAB - 1)

    omnisuffix = OmniSuffixDrafter(order=8, capacity=1 << 15)
    hybrid = HybridDraftBackend(OmniSuffixDraftBackend(omnisuffix), OracleDraftBackend(next_token))
    dynk = DynKController(initial_k=4)
    cc = CausalCut(tau=0.4)
    h1c = H1cCoordinator()
    verify = FunctionVerifyBackend(next_token, eos_id=EOS_ID)
    loop = PearlSpecLoop(
        hybrid, verify, dynk=dynk, causal_cut=cc, h1c=h1c, eos_id=EOS_ID,
        default_k=4, max_k=16, overlap=True, overlap_mode="deferred",
    )
    result = loop.run(prompt, 96)
    oracle = ar_oracle(next_token, prompt, 96)
    assert list(result.tokens) == oracle
    t = result.telemetry
    assert t.verify_steps >= 5, t.as_dict()
    assert t.omnisuffix_hits > 0, t.as_dict()
    assert t.verify_steps >= 1
    assert h1c.admitted == list(result.context[len(prompt):])
    assert dynk.steps == t.verify_steps
    assert sum(t.k_histogram.values()) == t.verify_steps
    d = t.as_dict()
    assert 0.0 <= d["accept_rate"] <= 1.0 and d["tok_per_verify_step"] >= 1.0
    print(
        f"  full stack: ok (steps {t.verify_steps}, accept_rate {t.accept_rate:.2f}, "
        f"omnisuffix hits {t.omnisuffix_hits}, overlap hits {t.pearl_overlap_hits}, "
        f"rollbacks {t.rollbacks}, tok/step {t.tok_per_verify_step:.2f})"
    )


def test_cpu_only_safety():
    # no gpu/npu device fds open in this process
    bad = []
    for fd in os.listdir("/proc/self/fd"):
        try:
            target = os.readlink(f"/proc/self/fd/{fd}")
        except OSError:
            continue
        if target.startswith(("/dev/kfd", "/dev/accel", "/dev/dri")):
            bad.append((fd, target))
    assert not bad, f"forbidden device fds open: {bad}"
    # stdlib-only hot path: no numpy/torch imported by the glue modules
    imported = {m.split(".")[0] for m in sys.modules}
    assert "numpy" not in imported and "torch" not in imported, sorted(
        m for m in imported if m in ("numpy", "torch")
    )
    print("  cpu-only safety (fd scan + stdlib-only imports): ok")


# ---------------------------------------------------------------------------
# runner
# ---------------------------------------------------------------------------


ALL_TESTS = [
    test_omnisuffix_hit_miss_and_confidence,
    test_omnisuffix_matches_reference,
    test_omnisuffix_bounded_memory,
    test_omnisuffix_latency_under_50us,
    test_dynk_transitions,
    test_causal_cut,
    test_h1c_zero_admit,
    test_greedy_equivalence_randomized,
    test_eos_mid_block,
    test_causal_cut_zero_falls_back_to_k1,
    test_pearl_overlap_deferred_hit_and_fallback,
    test_pearl_overlap_thread_race,
    test_verify_contract_enforcement,
    test_tlwu_daemon_backend_adapter,
    test_hybrid_backend_bypass_and_fallback,
    test_full_stack_integration,
    test_cpu_only_safety,
]


def main() -> int:
    print("spec glue test suite (cpu-only, stdlib-only)")
    failures = []
    t0 = time.time()
    for fn in ALL_TESTS:
        try:
            fn()
            print(f"[PASS] {fn.__name__}")
        except Exception as e:  # noqa: BLE001
            failures.append((fn.__name__, e))
            print(f"[FAIL] {fn.__name__}: {type(e).__name__}: {e}")
    dt = time.time() - t0
    if failures:
        print(f"SPEC GLUE SUITE FAILED: {len(failures)} failing: {[n for n, _ in failures]}")
        return 1
    print(f"ALL SPEC GLUE TESTS PASSED ({len(ALL_TESTS)} tests) in {dt:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
