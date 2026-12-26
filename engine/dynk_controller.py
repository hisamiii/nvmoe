"""DynK + CausalCut + H1c controller for the CPU speculative-decode glue.

Pure stdlib (dataclasses / math / typing only), zero torch, zero numpy,
CPU-only. Three cooperating pieces:

  - DynK: adapts the draft length K in {1, 2, 4, 8, 16} from an EWMA of the
    observed accepted-draft length plus the estimated NVMe miss cost. Cold
    misses (miss cost above the verify cost, or an explicit cold_miss flag
    from the verify backend) back K off toward 1..4; hot-cache, high-accept
    runs expand it toward 8..16. Hysteresis via cold/hot streaks so K does
    not oscillate step to step.
  - CausalCut: early-truncates a draft block BEFORE verify when draft
    confidence collapses (p_top1 < tau), so a low-confidence suffix never
    reaches the GPU verify window.
  - H1c: zero-admit coordinator. Signals zero_admit=True during speculative
    verify windows and defers cache admission strictly to accepted tokens,
    so rejected draft tokens never thrash the expert cache.

None of these change output tokens: DynK/CausalCut only choose how many
draft tokens to propose, and acceptance stays target-exact in the verify
backend (see engine/pearl_spec.py), preserving 0.0 ULP greedy equivalence
with pure K=1 AR decode.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence, Tuple

K_CHOICES: Tuple[int, ...] = (1, 2, 4, 8, 16)


# ---------------------------------------------------------------------------
# DynK
# ---------------------------------------------------------------------------


class DynKController:
    """Adaptive draft-length controller.

    State:
      ewma_accepted: EWMA of accepted draft tokens per verify step.
      ewma_ratio:    EWMA of accepted / drafted ratio in [0, 1].
      cold_streak:   consecutive steps with estimated miss cost > verify cost.
      hot_streak:    consecutive steps with ratio >= hot_ratio and no cold miss.

    choose_k() maps ewma_accepted + 1 (expect one terminal rejection) to the
    smallest choice >= that value, then applies hot expansion and cold
    backoff (cold wins on conflict).
    """

    def __init__(
        self,
        choices: Sequence[int] = K_CHOICES,
        initial_k: int = 4,
        ewma_alpha: float = 0.25,
        cold_backoff: int = 2,
        cold_cap: int = 4,
        hot_expand: int = 3,
        hot_ratio: float = 0.75,
    ) -> None:
        choices = tuple(sorted(int(c) for c in choices))
        if not choices or choices[0] < 1:
            raise ValueError(f"bad choices {choices}")
        self.choices = choices
        self.initial_k = int(initial_k)
        self.ewma_alpha = float(ewma_alpha)
        self.cold_backoff = int(cold_backoff)
        self.cold_cap = int(cold_cap)
        self.hot_expand = int(hot_expand)
        self.hot_ratio = float(hot_ratio)
        self.ewma_accepted = 0.0
        self.ewma_ratio = 0.0
        self.cold_streak = 0
        self.hot_streak = 0
        self.steps = 0
        self.k_history: deque = deque(maxlen=512)

    def reset(self) -> None:
        self.ewma_accepted = 0.0
        self.ewma_ratio = 0.0
        self.cold_streak = 0
        self.hot_streak = 0
        self.steps = 0
        self.k_history.clear()

    def observe(
        self,
        accepted_len: int,
        draft_k: int,
        *,
        cold_miss: bool = False,
        miss_cost_us: float = 0.0,
        verify_cost_us: float = 0.0,
    ) -> None:
        """Feed one verify result. cold_miss or miss_cost_us > verify_cost_us
        (both > 0) counts as a cold NVMe miss for backoff purposes."""
        draft_k = max(1, int(draft_k))
        accepted = max(0, min(int(accepted_len), draft_k))
        ratio = accepted / draft_k
        a = self.ewma_alpha
        self.ewma_accepted = a * accepted + (1.0 - a) * self.ewma_accepted
        self.ewma_ratio = a * ratio + (1.0 - a) * self.ewma_ratio
        cold = bool(cold_miss) or (
            miss_cost_us > 0.0 and verify_cost_us > 0.0 and miss_cost_us > verify_cost_us
        )
        if cold:
            self.cold_streak += 1
            self.hot_streak = 0
        else:
            self.cold_streak = 0
            if ratio >= self.hot_ratio:
                self.hot_streak += 1
            else:
                self.hot_streak = 0
        self.steps += 1

    def _base_k(self) -> int:
        desired = self.ewma_accepted + 1.0
        for c in self.choices:
            if c >= desired:
                return c
        return self.choices[-1]

    def choose_k(self) -> int:
        """Current K. Pure function of state; safe to call before observe()."""
        if self.steps == 0:
            k = self.initial_k
        else:
            k = self._base_k()
            # hot-cache / high-accept expansion toward 8..16
            if self.hot_streak >= self.hot_expand and self.ewma_ratio >= self.hot_ratio:
                if self.ewma_accepted >= 12.0:
                    k = max(k, 16)
                elif self.ewma_accepted >= 6.0:
                    k = max(k, 8)
            # cold-miss backoff toward 1..4 (takes precedence over hot)
            if self.cold_streak >= self.cold_backoff:
                k = min(k, self.cold_cap)
                if self.cold_streak >= 2 * self.cold_backoff:
                    k = min(k, 2)
                if self.cold_streak >= 3 * self.cold_backoff:
                    k = 1
        k = min(max(k, self.choices[0]), self.choices[-1])
        # snap to an actual choice
        for c in self.choices:
            if c >= k:
                k = c
                break
        self.k_history.append(k)
        return k

    def state(self) -> dict:
        return {
            "ewma_accepted": self.ewma_accepted,
            "ewma_ratio": self.ewma_ratio,
            "cold_streak": self.cold_streak,
            "hot_streak": self.hot_streak,
            "steps": self.steps,
            "last_k": self.k_history[-1] if self.k_history else None,
        }


# ---------------------------------------------------------------------------
# CausalCut
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CutResult:
    tokens: Tuple[int, ...]
    confs: Tuple[float, ...]
    cut_at: int  # index of the first dropped token (== len(tokens) if uncut)
    truncated: bool


class CausalCut:
    """Pre-verify draft truncation on confidence collapse (p_top1 < tau).

    cut() keeps the longest prefix whose confidences all clear tau. An empty
    result means "do not speculate this step" (the loop then takes a plain
    K=1 AR step, which is always safe and never changes output tokens).
    """

    def __init__(self, tau: float = 0.5, min_keep: int = 0) -> None:
        self.tau = float(tau)
        self.min_keep = int(min_keep)
        self.cuts = 0
        self.kept_total = 0
        self.dropped_total = 0

    def cut(
        self,
        tokens: Sequence[int],
        confs: Optional[Sequence[float]],
        tau: Optional[float] = None,
    ) -> CutResult:
        tau = self.tau if tau is None else float(tau)
        toks = tuple(int(t) for t in tokens)
        if not toks:
            return CutResult((), (), 0, False)
        if confs is None:
            cf = tuple(1.0 for _ in toks)
        else:
            cf = tuple(float(c) for c in confs)
            if len(cf) < len(toks):
                cf = cf + tuple(0.0 for _ in range(len(toks) - len(cf)))
        cut_at = len(toks)
        for i, c in enumerate(cf[: len(toks)]):
            if c < tau:
                cut_at = i
                break
        if cut_at < self.min_keep:
            cut_at = min(self.min_keep, len(toks))
        kept = toks[:cut_at]
        kept_confs = cf[:cut_at]
        truncated = cut_at < len(toks)
        if truncated:
            self.cuts += 1
            self.dropped_total += len(toks) - cut_at
        self.kept_total += cut_at
        return CutResult(kept, kept_confs, cut_at, truncated)


# ---------------------------------------------------------------------------
# H1c zero-admit coordinator
# ---------------------------------------------------------------------------


class H1cCoordinator:
    """Zero-admit during speculative verify windows; deferred admission of
    accepted tokens only.

    Usage per verify step:
      h1c.begin_verify_window()          # zero_admit -> True
      ... cache layers may call h1c.request_admission(tok); these are queued
      h1c.end_verify_window(accepted)    # admits exactly `accepted` (in order),
                                         # drops queued tokens not in accepted,
                                         # zero_admit -> False

    Rejected draft tokens are reported via note_rejected() and are never
    admitted, so they cannot thrash the expert cache.
    """

    def __init__(self, admit_fn: Optional[Callable[[int], None]] = None) -> None:
        self._admit_fn = admit_fn
        self.zero_admit = False
        self._window_open = False
        self._queued: list[int] = []
        # telemetry / audit log
        self.admitted: list[int] = []
        self.dropped: list[int] = []
        self.rejected_count = 0
        self.windows = 0
        self.deferred_count = 0

    @property
    def window_open(self) -> bool:
        return self._window_open

    def begin_verify_window(self) -> None:
        if self._window_open:
            raise RuntimeError("h1c: verify window already open")
        self._window_open = True
        self.zero_admit = True
        self._queued = []
        self.windows += 1

    def should_admit(self, token: int) -> bool:
        """Direct-admission gate for cache layers: False inside a window."""
        return not self.zero_admit

    def request_admission(self, token: int) -> bool:
        """Cache-layer admission request. Outside a window: admitted
        immediately (returns True). Inside: queued for filtering at window
        close (returns False)."""
        if not self._window_open:
            self._admit(int(token))
            return True
        self._queued.append(int(token))
        self.deferred_count += 1
        return False

    def note_rejected(self, tokens: Sequence[int]) -> None:
        """Record rejected draft tokens (never admitted, by construction)."""
        self.rejected_count += len(tokens)

    def end_verify_window(self, accepted: Sequence[int]) -> Tuple[int, ...]:
        """Close the window: admit exactly the accepted tokens (in order),
        drop queued requests that were not accepted. Returns admitted tokens."""
        if not self._window_open:
            raise RuntimeError("h1c: no verify window open")
        accepted_t = tuple(int(t) for t in accepted)
        accepted_set = set(accepted_t)
        for t in self._queued:
            if t not in accepted_set:
                self.dropped.append(t)
        self._queued = []
        for t in accepted_t:
            self._admit(t)
        self._window_open = False
        self.zero_admit = False
        return accepted_t

    def _admit(self, token: int) -> None:
        if self._admit_fn is not None:
            self._admit_fn(token)
        self.admitted.append(token)

    def abort_window(self) -> None:
        """Cancel an open window without admitting anything (e.g. EOS mid-
        block or an exception path). Queued requests are dropped."""
        if not self._window_open:
            return
        self.dropped.extend(self._queued)
        self._queued = []
        self._window_open = False
        self.zero_admit = False

    def stats(self) -> dict:
        return {
            "windows": self.windows,
            "admitted_count": len(self.admitted),
            "dropped_count": len(self.dropped),
            "rejected_count": self.rejected_count,
            "deferred_count": self.deferred_count,
            "zero_admit": self.zero_admit,
        }
