"""PEARL async-overlap speculative decoding loop + backend protocols.

Pure stdlib (threading / time / dataclasses / typing), zero torch, zero
numpy, CPU-only. This is the modular orchestration layer that lets #1064
(NPU tlwu block-16 drafter, via engine/tlwu_daemon_client.py IPC) and #1068
(GPU batched verify-K) plug into one end-to-end speculative loop with no
extra plumbing:

  - DraftBackend protocol: propose(context, k) -> DraftProposal. Implementations
    here: OmniSuffixDraftBackend (zero-cost n-gram hits), TlwuDaemonDraftBackend
    (NC16_TAP_CAPTURE taps -> TlwuDaemonClient.propose over the FD-isolated
    shm+futex IPC boundary; the parent never opens /dev/accel/accel0), and
    HybridDraftBackend (OmniSuffix first, clean fallback to tlwu).
  - VerifyBackend protocol: verify(context, draft) -> VerifyOutcome. The
    contract is exact greedy: accepted_len leading draft tokens matched the
    target's own argmax, and `committed` is exactly what pure K=1 AR decode
    would have emitted (accepted prefix + one target bonus token, truncated
    at EOS). FunctionVerifyBackend is the reference implementation over a
    pure next-token function; the #1068 GPU verify-K backend implements the
    same contract with batched kernels.
  - PearlSpecLoop: per step, chooses K (DynK), drafts (hybrid), truncates
    (CausalCut), opens an H1c zero-admit window, verifies, admits only
    accepted tokens, commits, and -- PEARL overlap -- dispatches the next
    block's draft BEFORE verify under a full-accept prediction, collecting it
    at the next step on prefix match (overlap hit, with a bonus-aware trim:
    when the pre-draft's first token equals the actual target bonus token it
    is the ideal next-block draft shifted left by one, so the committed first
    token is dropped) or cancelling it on partial accept (prefix fallback). All draft-backend calls are serialized
    through one lock because the tlwu daemon shm ring allows only a single
    outstanding request.

Bit-exactness: the loop commits only VerifyOutcome.committed, whose prefix
invariant (committed[:accepted_len] == draft[:accepted_len]) is asserted
every step. Rejected draft tokens are never committed, never observed by
OmniSuffix, and never admitted to the cache (H1c), so every
accept/reject/rollback path reproduces pure K=1 greedy decode with 0.0 ULP
difference, including the exact rollback position (accepted_len).
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Optional, Protocol, Sequence, Tuple, runtime_checkable

from .omnisuffix import OmniSuffixDrafter
from .tlwu_daemon_client import MAX_CTX_TOKENS, STATUS_OK, TlwuDaemonClient


# ---------------------------------------------------------------------------
# protocols and wire types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DraftProposal:
    tokens: Tuple[int, ...]
    confs: Tuple[float, ...]
    source: str = "unknown"
    latency_us: float = 0.0


@runtime_checkable
class DraftBackend(Protocol):
    def propose(self, context: Sequence[int], k: int) -> DraftProposal:
        """Propose up to k draft tokens after `context`. Pure w.r.t. the
        target state; may be called concurrently only through the loop's
        serialized dispatcher lock."""
        ...


@dataclass(frozen=True)
class VerifyOutcome:
    accepted_len: int  # leading draft tokens accepted by the target (0..len(draft))
    committed: Tuple[int, ...]  # exactly what K=1 AR decode would emit here
    eos: bool = False  # stop generation after committing these tokens
    cold_miss: bool = False  # NVMe miss estimate (DynK backoff signal)
    miss_cost_us: float = 0.0
    verify_cost_us: float = 0.0


@runtime_checkable
class VerifyBackend(Protocol):
    def verify(self, context: Sequence[int], draft: Sequence[int]) -> VerifyOutcome:
        """Exact greedy verify of `draft` after `context`. Must satisfy:
        committed[:accepted_len] == draft[:accepted_len], and `committed`
        equals the pure K=1 AR continuation (accepted prefix + bonus token,
        truncated at EOS)."""
        ...


class FunctionVerifyBackend:
    """Reference exact-greedy verify backend over a pure next-token function.

    next_token(context) must be a deterministic pure function of the context
    (no hidden state), so the K=1 oracle and every speculative path agree
    bit-exact. cold_miss_fn(context) optionally estimates NVMe miss cost for
    DynK. This is also the semantic template for the #1068 GPU verify-K
    backend.
    """

    def __init__(
        self,
        next_token: Callable[[Sequence[int]], int],
        eos_id: Optional[int] = None,
        cold_miss_fn: Optional[Callable[[Sequence[int]], bool]] = None,
        miss_cost_fn: Optional[Callable[[Sequence[int]], float]] = None,
        verify_cost_us: float = 0.0,
    ) -> None:
        self.next_token = next_token
        self.eos_id = eos_id
        self.cold_miss_fn = cold_miss_fn
        self.miss_cost_fn = miss_cost_fn
        self.verify_cost_us = float(verify_cost_us)
        self.calls = 0

    def verify(self, context: Sequence[int], draft: Sequence[int]) -> VerifyOutcome:
        ctx = list(context)
        accepted = 0
        eos = False
        for d in draft:
            d = int(d)
            t = int(self.next_token(ctx))
            self.calls += 1
            if t != d:
                break
            accepted += 1
            ctx.append(d)
            if self.eos_id is not None and d == self.eos_id:
                eos = True
                break
        committed = [int(d) for d in draft[:accepted]]
        if not eos:
            bonus = int(self.next_token(ctx))
            self.calls += 1
            committed.append(bonus)
            if self.eos_id is not None and bonus == self.eos_id:
                eos = True
        cold = bool(self.cold_miss_fn(context)) if self.cold_miss_fn else False
        miss_cost = float(self.miss_cost_fn(context)) if self.miss_cost_fn else 0.0
        return VerifyOutcome(
            accepted_len=accepted,
            committed=tuple(committed),
            eos=eos,
            cold_miss=cold,
            miss_cost_us=miss_cost,
            verify_cost_us=self.verify_cost_us,
        )


# ---------------------------------------------------------------------------
# draft backends
# ---------------------------------------------------------------------------


class OmniSuffixDraftBackend:
    """DraftBackend over OmniSuffixDrafter. propose() is pure (read-only
    table access); observe() indexes committed tokens only."""

    def __init__(self, drafter: OmniSuffixDrafter) -> None:
        self.drafter = drafter

    def propose(self, context: Sequence[int], k: int) -> DraftProposal:
        d = self.drafter.propose(k, tail=context)
        return DraftProposal(d.tokens, d.confs, "omnisuffix", d.lookup_us)

    def observe(self, tokens: Sequence[int]) -> None:
        self.drafter.observe_many(tokens)


class TlwuDaemonDraftBackend:
    """DraftBackend over TlwuDaemonClient (FD-isolated NPU daemon IPC, #1060/
    #1064). tap_hidden_fn(context) must return the NC16_TAP_CAPTURE tap rows
    (<= 8 taps of 6,144 B bf16 or 3,072 f32 each) for the current context;
    the real engine wires read_taps() output here. The parent process never
    opens /dev/accel/accel0: all NPU work happens inside the daemon child.
    """

    def __init__(
        self,
        client: TlwuDaemonClient,
        tap_hidden_fn: Callable[[Sequence[int]], Sequence[bytes]],
        *,
        tap_dtype: str = "bf16",
        ctx_cap: int = MAX_CTX_TOKENS,
        timeout_s: float = 5.0,
        strict: bool = True,
    ) -> None:
        self.client = client
        self.tap_hidden_fn = tap_hidden_fn
        self.tap_dtype = tap_dtype
        self.ctx_cap = int(ctx_cap)
        self.timeout_s = float(timeout_s)
        self.strict = bool(strict)
        self.calls = 0
        self.errors = 0

    def propose(self, context: Sequence[int], k: int) -> DraftProposal:
        ctx = [int(t) for t in context][-self.ctx_cap :]
        taps = self.tap_hidden_fn(ctx)
        d = self.client.propose(
            taps, ctx, int(k), tap_dtype=self.tap_dtype, timeout_s=self.timeout_s
        )
        self.calls += 1
        if d.status != STATUS_OK:
            self.errors += 1
            if self.strict:
                raise RuntimeError(f"tlwu daemon propose failed: status={d.status}")
            return DraftProposal((), (), "tlwu", d.total_us)
        return DraftProposal(
            tuple(int(t) for t in d.tokens),
            tuple(float(c) for c in d.confs),
            "tlwu",
            d.total_us,
        )


class HybridDraftBackend:
    """OmniSuffix first (a confident hit bypasses NPU draft latency entirely),
    clean fallback to the tlwu/NPU backend on miss or low confidence."""

    def __init__(
        self,
        omnisuffix: DraftBackend,
        fallback: DraftBackend,
        *,
        min_conf: float = 0.0,
        min_tokens: int = 1,
    ) -> None:
        self.omnisuffix = omnisuffix
        self.fallback = fallback
        self.min_conf = float(min_conf)
        self.min_tokens = int(min_tokens)
        self.hits = 0
        self.misses = 0

    def propose(self, context: Sequence[int], k: int) -> DraftProposal:
        prop = self.omnisuffix.propose(context, k)
        if len(prop.tokens) >= self.min_tokens and (
            not prop.confs or min(prop.confs) >= self.min_conf
        ):
            self.hits += 1
            return prop
        self.misses += 1
        return self.fallback.propose(context, k)

    def observe(self, tokens: Sequence[int]) -> None:
        for b in (self.omnisuffix, self.fallback):
            obs = getattr(b, "observe", None)
            if callable(obs):
                obs(tokens)

    def stats(self) -> dict:
        return {"hits": self.hits, "misses": self.misses}


# ---------------------------------------------------------------------------
# PEARL async overlap dispatcher
# ---------------------------------------------------------------------------


class _DraftFuture:
    """One speculative pre-draft. cancel() is safe at any point; result()
    returns None when cancelled. In deferred mode the draft call executes
    inline at first collect; in thread mode a daemon thread executes it at
    submit time."""

    def __init__(self, run: Callable[[], DraftProposal], auto_exec: bool) -> None:
        self._run = run
        self._auto_exec = auto_exec
        self._lock = threading.Lock()
        self._ev = threading.Event()
        self._result: Optional[DraftProposal] = None
        self._error: Optional[BaseException] = None
        self._cancelled = False
        self._started = False

    def cancel(self) -> None:
        with self._lock:
            self._cancelled = True
        self._ev.set()

    @property
    def cancelled(self) -> bool:
        with self._lock:
            return self._cancelled

    def _execute(self) -> None:
        with self._lock:
            if self._started:
                return
            self._started = True
            if self._cancelled:
                self._ev.set()
                return
        try:
            r = self._run()
        except BaseException as e:  # re-raised at collect time
            with self._lock:
                self._error = e
        else:
            with self._lock:
                if not self._cancelled:
                    self._result = r
        self._ev.set()

    def result(self, timeout: Optional[float] = None) -> Optional[DraftProposal]:
        if self._auto_exec:
            self._execute()
        self._ev.wait(timeout)
        with self._lock:
            if self._cancelled:
                return None
            if self._error is not None:
                raise self._error
            return self._result


class AsyncDraftDispatcher:
    """Serializes all draft-backend calls through one lock (the tlwu daemon
    shm ring allows a single outstanding request) and runs pre-drafts either
    on a daemon thread (mode="thread", real latency hiding) or inline at
    collect time (mode="deferred", deterministic, no threads)."""

    def __init__(
        self,
        backend: DraftBackend,
        mode: str = "deferred",
        lock: Optional[threading.Lock] = None,
    ) -> None:
        if mode not in ("thread", "deferred"):
            raise ValueError(f"bad overlap mode {mode!r}")
        self.backend = backend
        self.mode = mode
        self.lock = lock or threading.Lock()
        self._threads: list[threading.Thread] = []
        self.submitted = 0
        self.cancelled = 0

    def submit(self, context: Sequence[int], k: int) -> _DraftFuture:
        ctx = tuple(int(t) for t in context)
        kk = int(k)
        backend = self.backend
        lock = self.lock

        def run() -> DraftProposal:
            with lock:
                return backend.propose(list(ctx), kk)

        fut = _DraftFuture(run, auto_exec=(self.mode == "deferred"))
        self.submitted += 1
        if self.mode == "thread":
            self._threads = [t for t in self._threads if t.is_alive()]
            th = threading.Thread(target=fut._execute, daemon=True)
            self._threads.append(th)
            th.start()
        return fut

    def cancel(self, fut: _DraftFuture) -> None:
        if not fut.cancelled:
            self.cancelled += 1
        fut.cancel()

    def join(self, timeout: float = 2.0) -> int:
        """Join live worker threads. Returns the number still alive."""
        for t in self._threads:
            t.join(timeout)
        alive = sum(1 for t in self._threads if t.is_alive())
        self._threads = [t for t in self._threads if t.is_alive()]
        return alive


# ---------------------------------------------------------------------------
# telemetry
# ---------------------------------------------------------------------------


@dataclass
class SpecTelemetry:
    verify_steps: int = 0
    tokens_committed: int = 0
    draft_tokens_proposed: int = 0
    draft_tokens_accepted: int = 0
    omnisuffix_hits: int = 0
    pearl_overlap_hits: int = 0
    pearl_overlap_misses: int = 0
    rollbacks: int = 0
    causal_cut_truncations: int = 0
    eos_steps: int = 0
    k_histogram: dict = field(default_factory=dict)

    @property
    def accept_rate(self) -> float:
        if self.draft_tokens_proposed == 0:
            return 0.0
        return self.draft_tokens_accepted / self.draft_tokens_proposed

    @property
    def mean_accepted_len(self) -> float:
        if self.verify_steps == 0:
            return 0.0
        return self.draft_tokens_accepted / self.verify_steps

    @property
    def tok_per_verify_step(self) -> float:
        if self.verify_steps == 0:
            return 0.0
        return self.tokens_committed / self.verify_steps

    def as_dict(self) -> dict:
        return {
            "verify_steps": self.verify_steps,
            "tokens_committed": self.tokens_committed,
            "draft_tokens_proposed": self.draft_tokens_proposed,
            "draft_tokens_accepted": self.draft_tokens_accepted,
            "accept_rate": self.accept_rate,
            "mean_accepted_len": self.mean_accepted_len,
            "tok_per_verify_step": self.tok_per_verify_step,
            "omnisuffix_hits": self.omnisuffix_hits,
            "pearl_overlap_hits": self.pearl_overlap_hits,
            "pearl_overlap_misses": self.pearl_overlap_misses,
            "rollbacks": self.rollbacks,
            "causal_cut_truncations": self.causal_cut_truncations,
            "eos_steps": self.eos_steps,
            "k_histogram": dict(self.k_histogram),
        }


@dataclass(frozen=True)
class StepResult:
    k: int
    source: str
    draft_tokens: Tuple[int, ...]
    accepted_len: int
    committed: Tuple[int, ...]
    eos: bool
    overlap_used: bool


@dataclass(frozen=True)
class RunResult:
    tokens: Tuple[int, ...]
    telemetry: SpecTelemetry
    context: Tuple[int, ...]


@dataclass
class _PendingDraft:
    predicted: Tuple[int, ...]
    future: _DraftFuture


# ---------------------------------------------------------------------------
# the loop
# ---------------------------------------------------------------------------


class PearlSpecLoop:
    """PEARL pre-verify / post-verify speculative loop.

    Parameters:
      draft:        DraftBackend (TlwuDaemonDraftBackend, OmniSuffixDraftBackend,
                    HybridDraftBackend, or any test double).
      verify:       VerifyBackend implementing the exact-greedy contract.
      dynk:         optional DynKController (K adaptation).
      causal_cut:   optional CausalCut (pre-verify truncation on p_top1 < tau).
      h1c:          optional H1cCoordinator (zero-admit verify windows).
      eos_id:       optional EOS token id (defense in depth; the verify
                    backend's own eos flag is authoritative).
      overlap:      enable PEARL async next-block pre-drafting.
      overlap_mode: "deferred" (deterministic, no threads) or "thread".
    """

    def __init__(
        self,
        draft: DraftBackend,
        verify: VerifyBackend,
        *,
        dynk=None,
        causal_cut=None,
        h1c=None,
        eos_id: Optional[int] = None,
        default_k: int = 4,
        max_k: int = 16,
        overlap: bool = True,
        overlap_mode: str = "deferred",
    ) -> None:
        self.draft = draft
        self.verify = verify
        self.dynk = dynk
        self.causal_cut = causal_cut
        self.h1c = h1c
        self.eos_id = eos_id
        self.default_k = int(default_k)
        self.max_k = int(max_k)
        self._draft_lock = threading.Lock()
        self._dispatcher = (
            AsyncDraftDispatcher(draft, mode=overlap_mode, lock=self._draft_lock)
            if overlap
            else None
        )
        self.context: list[int] = []
        self.generated: list[int] = []
        self.telemetry = SpecTelemetry()
        self._pending: Optional[_PendingDraft] = None
        self._eos = False
        self.steps_taken = 0

    # -- lifecycle -----------------------------------------------------------

    def reset(self, prompt: Sequence[int] = ()) -> None:
        if self._pending is not None:
            self._dispatcher.cancel(self._pending.future)  # type: ignore[union-attr]
            self._pending = None
        self.context = [int(t) for t in prompt]
        self.generated = []
        self.telemetry = SpecTelemetry()
        self._eos = False
        self.steps_taken = 0
        if self.dynk is not None:
            self.dynk.reset()
        self._observe(self.context)

    def close(self) -> None:
        if self._pending is not None:
            self._dispatcher.cancel(self._pending.future)  # type: ignore[union-attr]
            self._pending = None
        if self._dispatcher is not None:
            self._dispatcher.join(timeout=2.0)

    def _observe(self, tokens: Sequence[int]) -> None:
        obs = getattr(self.draft, "observe", None)
        if callable(obs) and tokens:
            with self._draft_lock:
                obs([int(t) for t in tokens])

    # -- drafting ------------------------------------------------------------

    def _choose_k(self) -> int:
        k = self.dynk.choose_k() if self.dynk is not None else self.default_k
        return max(1, min(int(k), self.max_k))

    def _collect_pending(self) -> Optional[DraftProposal]:
        """Collect the PEARL pre-draft if its full-accept prediction still
        prefix-matches the actual context; otherwise cancel it (prefix
        fallback) and return None."""
        pend = self._pending
        self._pending = None
        if pend is None:
            return None
        assert self._dispatcher is not None
        actual = tuple(self.context)
        if (
            not pend.future.cancelled
            and len(actual) >= len(pend.predicted)
            and actual[: len(pend.predicted)] == pend.predicted
        ):
            prop = pend.future.result()
            if prop is not None:
                if prop.source == "omnisuffix" and prop.tokens:
                    self.telemetry.omnisuffix_hits += 1
                # Bonus-aware trim: a prefix match with a longer actual
                # context means full accept, and the actual context carries
                # exactly one extra token beyond the prediction (the target
                # bonus). A pre-draft whose first token equals that bonus is
                # the ideal next-block draft shifted left by one, so drop the
                # already-committed first token.
                tokens, confs = prop.tokens, prop.confs
                if (
                    tokens
                    and len(actual) > len(pend.predicted)
                    and tokens[0] == actual[len(pend.predicted)]
                ):
                    tokens = tokens[1:]
                    confs = confs[1:] if confs else confs
                    prop = DraftProposal(tokens, confs, prop.source, prop.latency_us)
                self.telemetry.pearl_overlap_hits += 1
                return prop
        self._dispatcher.cancel(pend.future)
        self.telemetry.pearl_overlap_misses += 1
        return None

    def _propose_fresh(self, k: int) -> DraftProposal:
        with self._draft_lock:
            prop = self.draft.propose(list(self.context), k)
        if prop.source == "omnisuffix" and prop.tokens:
            self.telemetry.omnisuffix_hits += 1
        return prop

    # -- one verify step ------------------------------------------------------

    def step(self) -> StepResult:
        if self._eos:
            raise RuntimeError("loop finished (eos); call reset() to reuse")
        k = self._choose_k()
        self.telemetry.k_histogram[k] = self.telemetry.k_histogram.get(k, 0) + 1

        # 1. draft: collect PEARL pre-draft on prediction match, else fresh.
        prop = self._collect_pending()
        overlap_used = prop is not None
        if prop is None:
            prop = self._propose_fresh(k)
        tokens = tuple(int(t) for t in prop.tokens[:k])
        confs = tuple(float(c) for c in prop.confs[:k])

        # 2. CausalCut: truncate on confidence collapse before verify.
        if self.causal_cut is not None and tokens:
            cut = self.causal_cut.cut(tokens, confs)
            if cut.truncated:
                self.telemetry.causal_cut_truncations += 1
            tokens, confs = cut.tokens, cut.confs
        draft_tokens = tokens
        self.telemetry.draft_tokens_proposed += len(draft_tokens)

        # 3. PEARL pre-verify dispatch: speculate the next block under a
        #    full-accept prediction while the GPU verifies this one.
        if self._dispatcher is not None and draft_tokens:
            predicted = tuple(self.context) + draft_tokens
            self._pending = _PendingDraft(
                predicted, self._dispatcher.submit(predicted, k)
            )

        # 4. H1c zero-admit window opens for the verify.
        if self.h1c is not None:
            self.h1c.begin_verify_window()

        # 5. exact greedy verify.
        outcome = self.verify.verify(list(self.context), draft_tokens)
        if outcome.committed[: outcome.accepted_len] != draft_tokens[: outcome.accepted_len]:
            if self.h1c is not None:
                self.h1c.abort_window()
            raise RuntimeError(
                "verify backend violated the greedy contract: "
                "committed prefix != accepted draft prefix"
            )
        if outcome.accepted_len > len(draft_tokens):
            if self.h1c is not None:
                self.h1c.abort_window()
            raise RuntimeError("verify backend accepted more tokens than drafted")

        # 6. H1c close: admit strictly the committed (accepted) tokens.
        if self.h1c is not None:
            self.h1c.note_rejected(draft_tokens[outcome.accepted_len :])
            self.h1c.end_verify_window(outcome.committed)

        # 7. commit + observe + adapt.
        committed = tuple(int(t) for t in outcome.committed)
        self.context.extend(committed)
        self.generated.extend(committed)
        self._observe(committed)
        self.telemetry.verify_steps += 1
        self.telemetry.tokens_committed += len(committed)
        self.telemetry.draft_tokens_accepted += outcome.accepted_len
        if draft_tokens and outcome.accepted_len < len(draft_tokens):
            self.telemetry.rollbacks += 1
        if self.dynk is not None:
            self.dynk.observe(
                outcome.accepted_len,
                max(1, len(draft_tokens)),
                cold_miss=outcome.cold_miss,
                miss_cost_us=outcome.miss_cost_us,
                verify_cost_us=outcome.verify_cost_us,
            )

        # 8. EOS / finish: cancel any in-flight pre-draft.
        eos = bool(outcome.eos) or (
            self.eos_id is not None and self.eos_id in committed
        )
        if eos:
            self._eos = True
            self.telemetry.eos_steps += 1
            if self._pending is not None:
                self._dispatcher.cancel(self._pending.future)  # type: ignore[union-attr]
                self._pending = None
        self.steps_taken += 1
        return StepResult(
            k=k,
            source=prop.source,
            draft_tokens=draft_tokens,
            accepted_len=outcome.accepted_len,
            committed=committed,
            eos=eos,
            overlap_used=overlap_used,
        )

    # -- full generation -------------------------------------------------------

    def run(
        self,
        prompt: Sequence[int],
        max_tokens: int,
    ) -> RunResult:
        """Generate up to max_tokens tokens after `prompt`. The returned
        token sequence is bit-exact identical to pure K=1 AR decode with the
        same target, prompt, max_tokens and EOS id."""
        self.reset(prompt)
        try:
            while len(self.generated) < max_tokens and not self._eos:
                self.step()
        finally:
            self.close()
        return RunResult(
            tokens=tuple(self.generated[:max_tokens]),
            telemetry=self.telemetry,
            context=tuple(self.context),
        )
