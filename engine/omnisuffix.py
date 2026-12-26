"""OmniSuffix-2026: zero-weight rolling n-gram / suffix drafter (pure stdlib).

CPU-only, zero torch, zero numpy: only `array`, `time`, `dataclasses` from the
standard library. This is the python orchestration-layer twin of the C++20
runtime/omni_suffix.{h,cc} engine: it lets the PEARL loop (`engine/pearl_spec.py`)
bypass the NPU drafter entirely on instant copy/edit/code-repeat hits.

Design (bounded, O(1)-amortized per observed token for fixed `order`):

  - Every observed token (prompt or committed generation) indexes, for each
    n-gram order m in 1..`order`, the key hash(last m tokens) -> successor
    token, in one shared fixed-capacity open-addressing table (linear probing,
    splitmix64-mixed 64-bit polynomial rolling hashes, per-order salts).
  - Each slot keeps a Boyer-Moore majority vote (successor, count) plus a
    total-observation counter. The stored successor is the majority
    successor of that n-gram when one exists; confidence = count / total is
    the Boyer-Moore majority STRENGTH, a conservative lower bound of the
    true majority fraction (count never exceeds the candidate's true
    count), so the min_conf gate can only reject borderline n-grams, never
    admit a non-majority successor.
  - Drafting walks the chain greedily: longest matching order first (backoff
    to shorter orders), stopping when confidence < `min_conf` or count <
    `min_count`, up to `max_k` tokens. Each chain step is O(`order`).
  - Memory is independent of context length: the table is a fixed array
    (20 bytes/entry: key i64 + successor i32 + count i32 + total i32) with
    clock eviction at 90% load, plus an `order`-token ring for the rolling
    hashes. Default capacity 1<<19 entries == 10 MiB, far under the 16 MiB
    redline even at 1M+ context.

Correctness contract (same argument as engine/tlwu_spec.py): OmniSuffix only
PROPOSES draft tokens. Acceptance is always decided by the target model's own
greedy argmax inside the verify backend, so hash collisions or stale entries
can change draft quality but never the output token sequence. The PEARL loop
commits exactly what the target verifies, keeping 0.0 ULP greedy equivalence
with pure K=1 AR decode on every accept/reject/rollback path.
"""

from __future__ import annotations

import array
import time
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

MASK64 = (1 << 64) - 1
_SIGN63 = 1 << 63

# splitmix64 finalizer: decorrelates polynomial rolling hashes before they hit
# the open-addressing table (avoids linear-probing clusters on patterned data).
_MIX_MUL1 = 0xBF58476D1CE4E5B9
_MIX_MUL2 = 0x94D049BB133111EB

# polynomial rolling-hash base (odd, large).
_HASH_BASE = 0x9E3779B97F4A7C15

# per-order salts so order-1..order n-grams share one table without aliasing.
_ORDER_SALTS = tuple(
    _MIX_MUL1 * (i + 1) & MASK64 for i in range(64)
)

_PROBE_LIMIT = 64  # bound on linear-probe steps per insert/lookup


def _mix64(x: int) -> int:
    x &= MASK64
    x = ((x ^ (x >> 30)) * _MIX_MUL1) & MASK64
    x = ((x ^ (x >> 27)) * _MIX_MUL2) & MASK64
    return (x ^ (x >> 31)) & MASK64


def _to_signed(u: int) -> int:
    return u - (1 << 64) if u >= _SIGN63 else u


@dataclass(frozen=True)
class OmniDraft:
    """One OmniSuffix proposal. Empty `tokens` == clean miss (caller falls
    back to the NPU/tlwu drafter)."""

    tokens: Tuple[int, ...]
    confs: Tuple[float, ...]
    lookup_us: float = 0.0
    source: str = "omnisuffix"

    @property
    def hit(self) -> bool:
        return len(self.tokens) > 0


class _RollingState:
    """Incremental per-order rolling hashes over a ring of the last `order`
    tokens. push() is O(order); key(m) is O(1)."""

    __slots__ = ("order", "ring", "ring_pos", "ring_len", "hashes", "pow_base", "pos")

    def __init__(self, order: int) -> None:
        self.order = order
        self.ring = [0] * order
        self.ring_pos = 0
        self.ring_len = 0
        # hashes[m-1] = polynomial hash of the last min(m, pos) tokens.
        self.hashes = [0] * order
        # pow_base[m-1] = BASE ** (m - 1) (window slide subtraction term).
        self.pow_base = [1] * order
        b = 1
        for m in range(1, order + 1):
            self.pow_base[m - 1] = b
            b = (b * _HASH_BASE) & MASK64
        self.pos = 0

    def push(self, token: int) -> None:
        order = self.order
        pos = self.pos
        t = token & 0xFFFFFFFF
        for m in range(1, order + 1):
            h = self.hashes[m - 1]
            if pos >= m:
                # window full: slide out the token leaving the window.
                old = self.ring[(self.ring_pos - m) % order]
                h = ((h - old * self.pow_base[m - 1]) * _HASH_BASE + t) & MASK64
            else:
                # window still growing.
                h = (h * _HASH_BASE + t) & MASK64
            self.hashes[m - 1] = h
        self.ring[self.ring_pos] = t
        self.ring_pos = (self.ring_pos + 1) % order
        if self.ring_len < order:
            self.ring_len += 1
        self.pos = pos + 1

    def key(self, m: int) -> int:
        """Mixed table key for the n-gram of the last m tokens (m >= 1)."""
        return _mix64(self.hashes[m - 1] ^ _ORDER_SALTS[m - 1])

    def load_tail(self, tail: Sequence[int]) -> None:
        """Rebuild state from an explicit tail (O(order * len(tail)) worst
        case, but only the last `order` tokens matter)."""
        n = len(tail)
        start = max(0, n - self.order)
        for i in range(start, n):
            self.push(int(tail[i]))


class OmniSuffixDrafter:
    """Bounded rolling n-gram drafter. See module docstring for the contract.

    Parameters:
      order:       max n-gram order (context length used for lookup).
      capacity:    hash-table slots (power of two). Memory == 20 B * capacity.
      max_k:       max draft chain length (<= 16 for the tlwu wire).
      min_count:   min majority-vote count for a lookup to count as a hit.
      min_conf:    min count/total confidence for a lookup to count as a hit.
    """

    BYTES_PER_ENTRY = 20  # i64 key + i32 succ + i32 count + i32 total

    def __init__(
        self,
        order: int = 8,
        capacity: int = 1 << 19,
        max_k: int = 16,
        min_count: int = 2,
        min_conf: float = 0.5,
    ) -> None:
        if order < 1 or order > 64:
            raise ValueError(f"order {order} outside 1..64")
        if capacity < 16 or capacity & (capacity - 1):
            raise ValueError(f"capacity {capacity} must be a power of two >= 16")
        if not (1 <= max_k <= 16):
            raise ValueError(f"max_k {max_k} outside 1..16")
        self.order = order
        self.capacity = capacity
        self.max_k = max_k
        self.min_count = int(min_count)
        self.min_conf = float(min_conf)
        self._mask = capacity - 1
        self._max_fill = (capacity * 9) // 10
        self._keys = array.array("q", bytes(8 * capacity))
        self._succ = array.array("i", bytes(4 * capacity))
        self._cnt = array.array("i", bytes(4 * capacity))
        self._tot = array.array("i", bytes(4 * capacity))
        self._filled = 0
        self._evict_cursor = 0
        self._state = _RollingState(order)
        # telemetry
        self.observations = 0
        self.lookups = 0
        self.hits = 0
        self.misses = 0
        self.chain_steps = 0

    # -- memory ------------------------------------------------------------

    def memory_bytes(self) -> int:
        """Exact payload bytes of the bounded structures (excl. interpreter)."""
        return (
            self._keys.buffer_info()[1] * 8
            + self._succ.buffer_info()[1] * 4
            + self._cnt.buffer_info()[1] * 4
            + self._tot.buffer_info()[1] * 4
            + self.order * 4
        )

    # -- observation (prompt + committed generation) ------------------------

    def observe(self, token: int) -> None:
        """Index one committed token: for each order m, record
        hash(last m tokens) -> token. O(order)."""
        st = self._state
        pos = st.pos
        for m in range(1, self.order + 1):
            if pos >= m:
                self._insert(st.key(m), int(token))
        st.push(int(token))
        self.observations += 1

    def observe_many(self, tokens: Sequence[int]) -> None:
        for t in tokens:
            self.observe(int(t))

    def reset(self) -> None:
        self._keys = array.array("q", bytes(8 * self.capacity))
        self._succ = array.array("i", bytes(4 * self.capacity))
        self._cnt = array.array("i", bytes(4 * self.capacity))
        self._tot = array.array("i", bytes(4 * self.capacity))
        self._filled = 0
        self._evict_cursor = 0
        self._state = _RollingState(self.order)
        self.observations = 0
        self.lookups = 0
        self.hits = 0
        self.misses = 0
        self.chain_steps = 0

    # -- table --------------------------------------------------------------

    def _evict_one(self) -> None:
        cap = self.capacity
        cur = self._evict_cursor
        for _ in range(cap):
            if self._tot[cur] != 0:
                self._tot[cur] = 0
                self._cnt[cur] = 0
                self._filled -= 1
                self._evict_cursor = (cur + 1) & self._mask
                return
            cur = (cur + 1) & self._mask
        self._evict_cursor = 0

    def _insert(self, key_u: int, token: int) -> None:
        if self._filled >= self._max_fill:
            self._evict_one()
        key = _to_signed(key_u)
        keys = self._keys
        tot = self._tot
        mask = self._mask
        i = key_u & mask
        for _ in range(_PROBE_LIMIT):
            if tot[i] == 0:
                keys[i] = key
                self._succ[i] = token
                self._cnt[i] = 1
                tot[i] = 1
                self._filled += 1
                return
            if keys[i] == key:
                # Boyer-Moore majority vote update.
                tot[i] = tot[i] + 1
                if self._succ[i] == token:
                    self._cnt[i] = self._cnt[i] + 1
                else:
                    c = self._cnt[i] - 1
                    if c <= 0:
                        self._succ[i] = token
                        self._cnt[i] = 1
                    else:
                        self._cnt[i] = c
                return
            i = (i + 1) & mask
        # probe limit hit on a near-full table: replace this slot outright.
        if tot[i] == 0:
            self._filled += 1
        keys[i] = key
        self._succ[i] = token
        self._cnt[i] = 1
        tot[i] = 1

    def _lookup(self, key_u: int) -> Optional[Tuple[int, int, int]]:
        """Returns (successor, count, total) or None."""
        key = _to_signed(key_u)
        keys = self._keys
        tot = self._tot
        mask = self._mask
        i = key_u & mask
        for _ in range(_PROBE_LIMIT):
            t = tot[i]
            if t == 0:
                return None
            if keys[i] == key:
                return (self._succ[i], self._cnt[i], t)
            i = (i + 1) & mask
        return None

    # -- drafting -----------------------------------------------------------

    def _best_successor(self, st: _RollingState) -> Optional[Tuple[int, float]]:
        """Longest-order-first lookup with backoff. Returns (token, conf)."""
        max_m = min(self.order, st.pos)
        for m in range(max_m, 0, -1):
            self.lookups += 1
            entry = self._lookup(st.key(m))
            if entry is None:
                continue
            succ, cnt, tot = entry
            if cnt >= self.min_count and tot > 0 and cnt / tot >= self.min_conf:
                return (succ, cnt / tot)
        return None

    def propose(
        self,
        k: Optional[int] = None,
        tail: Optional[Sequence[int]] = None,
    ) -> OmniDraft:
        """Draft up to `k` tokens (default max_k) after `tail` (default: the
        internal ring of observed tokens). Pure: does not mutate table state.
        Empty result == miss; caller falls back to the NPU drafter."""
        k = self.max_k if k is None else int(k)
        if k < 1:
            raise ValueError(f"k {k} outside 1..{self.max_k}")
        k = min(k, self.max_k)
        t0 = time.perf_counter_ns()
        st = _RollingState(self.order)
        if tail is not None:
            st.load_tail(tail)
        else:
            # rebuild from the internal ring (last `order` observed tokens)
            src = self._state
            n = src.ring_len
            for i in range(n):
                st.push(src.ring[(src.ring_pos - n + i) % self.order])
        tokens: list[int] = []
        confs: list[float] = []
        for _ in range(k):
            best = self._best_successor(st)
            if best is None:
                break
            tok, conf = best
            tokens.append(tok)
            confs.append(conf)
            st.push(tok)
            self.chain_steps += 1
        t1 = time.perf_counter_ns()
        if tokens:
            self.hits += 1
        else:
            self.misses += 1
        return OmniDraft(
            tokens=tuple(tokens),
            confs=tuple(confs),
            lookup_us=(t1 - t0) / 1e3,
        )

    # -- telemetry ------------------------------------------------------------

    def stats(self) -> dict:
        return {
            "observations": self.observations,
            "lookups": self.lookups,
            "hits": self.hits,
            "misses": self.misses,
            "chain_steps": self.chain_steps,
            "filled": self._filled,
            "capacity": self.capacity,
            "memory_bytes": self.memory_bytes(),
        }
