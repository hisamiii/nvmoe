"""ctypes wrapper for the C++20 Cache-Aware Zero-Weight SuffixDecoding engine.

Wraps runtime/build/libnc16_suffix_radix.so (runtime/suffix_trie.{h,cc}):
  - 0 MiB model weight overhead (pure path-compressed reverse suffix radix trie,
    strictly bounded <= 32 MiB CPU RAM).
  - Adaptive draft length K in [1, 1 + max_draft_len] driven by empirical
    suffix match confidence and the calibrated M_cold(K) / alpha*_E2E(K)
    break-even curve from results/frontier_synthesis_v5.md.
  - Auto-falls back to K=1 (draft_len=0) on unseen prompts -> 0% overhead.
  - Toggleable opt-in (`enable_speculation=False` keeps pure K=1 untouched).
  - 100% bit-exact greedy argmax and Leviathan et al. (arXiv:2211.17192)
    stochastic rejection sampling with exact Xoshiro256++ RNG state rollback.
"""

from __future__ import annotations

import ctypes
import dataclasses
import subprocess
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .config import REPO_ROOT

SUFFIX_RADIX_SO = REPO_ROOT / "runtime" / "build" / "libnc16_suffix_radix.so"
_LIB: Optional[ctypes.CDLL] = None

MAX_SUFFIX_DRAFT_LEN = 32


def build_suffix_radix_lib(repo_root: Path = REPO_ROOT) -> Path:
    """Compiles runtime/build/libnc16_suffix_radix.so via Makefile.suffix_radix."""
    so_path = repo_root / "runtime" / "build" / "libnc16_suffix_radix.so"
    subprocess.run(
        ["make", "-f", "runtime/Makefile.suffix_radix", str(so_path.relative_to(repo_root))],
        cwd=str(repo_root),
        check=True,
    )
    return so_path


def load_suffix_radix_lib(so_path: Path = SUFFIX_RADIX_SO, auto_build: bool = True) -> ctypes.CDLL:
    global _LIB
    if _LIB is not None and so_path == SUFFIX_RADIX_SO:
        return _LIB
    if not so_path.exists() and auto_build and so_path == SUFFIX_RADIX_SO:
        build_suffix_radix_lib(REPO_ROOT)

    lib = ctypes.CDLL(str(so_path))

    # SuffixTrie C ABI
    lib.nc16_suffix_create.argtypes = [
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_uint64,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.nc16_suffix_create.restype = ctypes.c_void_p

    lib.nc16_suffix_destroy.argtypes = [ctypes.c_void_p]
    lib.nc16_suffix_destroy.restype = None

    lib.nc16_suffix_reset.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.nc16_suffix_reset.restype = None

    lib.nc16_suffix_set_enabled.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.nc16_suffix_set_enabled.restype = None

    lib.nc16_suffix_set_breakeven_curve.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_uint32,
    ]
    lib.nc16_suffix_set_breakeven_curve.restype = None

    lib.nc16_suffix_alpha_star_e2e.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.nc16_suffix_alpha_star_e2e.restype = ctypes.c_double

    lib.nc16_suffix_m_cold_mib.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.nc16_suffix_m_cold_mib.restype = ctypes.c_double

    lib.nc16_suffix_add_corpus.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_uint32,
    ]
    lib.nc16_suffix_add_corpus.restype = ctypes.c_uint64

    lib.nc16_suffix_append_session.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_uint32,
    ]
    lib.nc16_suffix_append_session.restype = None

    lib.nc16_suffix_propose.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.nc16_suffix_propose.restype = ctypes.c_uint32

    lib.nc16_suffix_mid_layer_truncate.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.nc16_suffix_mid_layer_truncate.restype = ctypes.c_uint32

    lib.nc16_suffix_observe.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
    ]
    lib.nc16_suffix_observe.restype = None

    lib.nc16_suffix_stats.argtypes = [ctypes.c_void_p] + [
        ctypes.POINTER(ctypes.c_uint64)
    ] * 13
    lib.nc16_suffix_stats.restype = None

    # ExactRng + Verifiers C ABI
    lib.nc16_rng_create.argtypes = [ctypes.c_uint64]
    lib.nc16_rng_create.restype = ctypes.c_void_p

    lib.nc16_rng_destroy.argtypes = [ctypes.c_void_p]
    lib.nc16_rng_destroy.restype = None

    lib.nc16_rng_seed.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
    lib.nc16_rng_seed.restype = None

    lib.nc16_rng_save_state.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.nc16_rng_save_state.restype = None

    lib.nc16_rng_restore_state.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.nc16_rng_restore_state.restype = None

    lib.nc16_rng_uniform01.argtypes = [ctypes.c_void_p]
    lib.nc16_rng_uniform01.restype = ctypes.c_double

    lib.nc16_rng_sample_categorical.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
    ]
    lib.nc16_rng_sample_categorical.restype = ctypes.c_int32

    lib.nc16_compute_target_probs.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
        ctypes.c_float,
        ctypes.c_uint32,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.nc16_compute_target_probs.restype = None

    lib.nc16_verify_greedy.argtypes = [
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.nc16_verify_greedy.restype = ctypes.c_uint32

    lib.nc16_verify_stochastic.argtypes = [
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.nc16_verify_stochastic.restype = ctypes.c_uint32

    if so_path == SUFFIX_RADIX_SO:
        _LIB = lib
    return lib


@dataclasses.dataclass
class SuffixSpecConfig:
    max_depth: int = 32
    max_draft_len: int = 16
    min_match_len: int = 4
    adaptive_mult: float = 1.5
    breakeven_margin: float = 1.02
    min_confidence: float = 0.25
    max_memory_bytes: int = 32 * 1024 * 1024
    mid_layer_cold_budget_low: int = 1
    mid_layer_cold_budget_high: int = 2
    enable_speculation: bool = True
    use_repo_curve: bool = False


@dataclasses.dataclass
class DraftProposal:
    tokens: List[int]
    token_probs: List[float]
    match_len: int
    match_count: int
    confidence: float
    expected_alpha: float
    alpha_star_e2e: float

    @property
    def draft_len(self) -> int:
        return len(self.tokens)

    @property
    def k_total(self) -> int:
        return 1 + len(self.tokens)


@dataclasses.dataclass
class VerifyOutcome:
    emitted_tokens: List[int]
    accepted_draft_count: int
    all_accepted: bool

    @property
    def emitted_count(self) -> int:
        return len(self.emitted_tokens)


@dataclasses.dataclass
class SuffixSpecStats:
    total_propose_calls: int
    spec_active_steps: int
    k1_fallback_steps: int
    total_drafted_tokens: int
    total_accepted_draft_tokens: int
    total_emitted_tokens: int
    total_verify_steps: int
    mid_layer_truncations: int
    memory_bytes: int
    indexed_tokens: int
    corpus_tokens: int
    trie_nodes: int
    evictions: int

    @property
    def memory_mib(self) -> float:
        return self.memory_bytes / (1024.0 * 1024.0)

    @property
    def mean_alpha(self) -> float:
        return (
            self.total_emitted_tokens / self.total_verify_steps
            if self.total_verify_steps > 0
            else 1.0
        )

    @property
    def draft_accept_rate(self) -> float:
        return (
            self.total_accepted_draft_tokens / self.total_drafted_tokens
            if self.total_drafted_tokens > 0
            else 0.0
        )


class ExactRng:
    """Deterministic Xoshiro256++ PRNG with exact 256-bit state checkpoint/rollback."""

    def __init__(self, seed: int = 0x5EED123456789ABC, so_path: Path = SUFFIX_RADIX_SO):
        self._lib = load_suffix_radix_lib(so_path)
        self._handle = self._lib.nc16_rng_create(ctypes.c_uint64(seed & 0xFFFFFFFFFFFFFFFF))
        if not self._handle:
            raise RuntimeError("nc16_rng_create failed")

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.nc16_rng_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def seed(self, seed: int) -> None:
        self._lib.nc16_rng_seed(self._handle, ctypes.c_uint64(seed & 0xFFFFFFFFFFFFFFFF))

    def save_state(self) -> Tuple[int, int, int, int]:
        arr = (ctypes.c_uint64 * 4)()
        self._lib.nc16_rng_save_state(self._handle, arr)
        return (int(arr[0]), int(arr[1]), int(arr[2]), int(arr[3]))

    def restore_state(self, state: Tuple[int, int, int, int]) -> None:
        arr = (ctypes.c_uint64 * 4)(*[int(x) & 0xFFFFFFFFFFFFFFFF for x in state])
        self._lib.nc16_rng_restore_state(self._handle, arr)

    def uniform01(self) -> float:
        return float(self._lib.nc16_rng_uniform01(self._handle))

    def sample_categorical(self, probs: np.ndarray) -> int:
        p = np.ascontiguousarray(probs, dtype=np.float32).ravel()
        return int(
            self._lib.nc16_rng_sample_categorical(
                self._handle,
                p.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.c_uint32(p.size),
            )
        )


def compute_target_probs(
    logits: np.ndarray,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    min_p: float = 0.0,
    so_path: Path = SUFFIX_RADIX_SO,
) -> np.ndarray:
    """Computes exact target probabilities using the C++ reference implementation."""
    lib = load_suffix_radix_lib(so_path)
    l_arr = np.ascontiguousarray(logits, dtype=np.float32).ravel()
    out = np.empty_like(l_arr)
    lib.nc16_compute_target_probs(
        l_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.c_uint32(l_arr.size),
        ctypes.c_float(temperature),
        ctypes.c_uint32(top_k),
        ctypes.c_float(top_p),
        ctypes.c_float(min_p),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    return out


def verify_greedy_exact(
    draft_tokens: Sequence[int],
    target_logits: np.ndarray,
    so_path: Path = SUFFIX_RADIX_SO,
) -> VerifyOutcome:
    """100% bit-exact greedy argmax verifier.

    Args:
      draft_tokens: sequence of d draft token IDs (0 <= d <= 32).
      target_logits: float32 array of shape [d + 1, vocab_size].
    """
    lib = load_suffix_radix_lib(so_path)
    d = len(draft_tokens)
    logits = np.ascontiguousarray(target_logits, dtype=np.float32)
    if logits.ndim == 1:
        logits = logits[None, :]
    if logits.shape[0] < d + 1:
        raise ValueError(f"expected at least {d + 1} logit rows, got {logits.shape[0]}")
    vocab = int(logits.shape[1])

    d_arr = np.ascontiguousarray(draft_tokens, dtype=np.int32)
    d_ptr = (
        d_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        if d > 0
        else ctypes.POINTER(ctypes.c_int32)()
    )
    out_emitted = np.empty(d + 1, dtype=np.int32)
    acc_draft = ctypes.c_uint32(0)

    emitted_n = int(
        lib.nc16_verify_greedy(
            d_ptr,
            ctypes.c_uint32(d),
            logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_uint32(vocab),
            out_emitted.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.byref(acc_draft),
        )
    )
    acc = int(acc_draft.value)
    return VerifyOutcome(
        emitted_tokens=out_emitted[:emitted_n].tolist(),
        accepted_draft_count=acc,
        all_accepted=(acc == d),
    )


def verify_stochastic_leviathan(
    draft_tokens: Sequence[int],
    target_probs: np.ndarray,
    rng: ExactRng,
    draft_probs: Optional[Sequence[float]] = None,
    draft_dist: Optional[np.ndarray] = None,
    so_path: Path = SUFFIX_RADIX_SO,
) -> VerifyOutcome:
    """100% mathematically identical Leviathan et al. rejection sampler with exact RNG rollback.

    Args:
      draft_tokens: sequence of d draft token IDs.
      target_probs: float32 array of shape [d + 1, vocab_size], rows sum to 1.
      rng: ExactRng instance (advances strictly for accepted/rejected positions).
      draft_probs: optional per-position scalar q_i(x_i); None => Dirac q_i(x_i) = 1.0.
      draft_dist: optional full [d, vocab_size] draft probability table.
    """
    lib = load_suffix_radix_lib(so_path)
    d = len(draft_tokens)
    probs = np.ascontiguousarray(target_probs, dtype=np.float32)
    if probs.ndim == 1:
        probs = probs[None, :]
    if probs.shape[0] < d + 1:
        raise ValueError(f"expected at least {d + 1} prob rows, got {probs.shape[0]}")
    vocab = int(probs.shape[1])

    d_arr = np.ascontiguousarray(draft_tokens, dtype=np.int32)
    d_ptr = (
        d_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        if d > 0
        else ctypes.POINTER(ctypes.c_int32)()
    )

    if draft_probs is not None and d > 0:
        dp_arr = np.ascontiguousarray(draft_probs, dtype=np.float32)
        dp_ptr = dp_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    else:
        dp_arr = None
        dp_ptr = ctypes.POINTER(ctypes.c_float)()

    if draft_dist is not None and d > 0:
        dd_arr = np.ascontiguousarray(draft_dist, dtype=np.float32)
        dd_ptr = dd_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    else:
        dd_arr = None
        dd_ptr = ctypes.POINTER(ctypes.c_float)()

    out_emitted = np.empty(d + 1, dtype=np.int32)
    acc_draft = ctypes.c_uint32(0)

    emitted_n = int(
        lib.nc16_verify_stochastic(
            d_ptr,
            dp_ptr,
            ctypes.c_uint32(d),
            probs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_uint32(vocab),
            rng._handle,
            dd_ptr,
            out_emitted.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.byref(acc_draft),
        )
    )
    acc = int(acc_draft.value)
    return VerifyOutcome(
        emitted_tokens=out_emitted[:emitted_n].tolist(),
        accepted_draft_count=acc,
        all_accepted=(acc == d),
    )


class SuffixSpecEngine:
    """High-level Python interface to C++20 Cache-Aware Zero-Weight SuffixDecoding."""

    def __init__(
        self,
        config: Optional[SuffixSpecConfig] = None,
        so_path: Path = SUFFIX_RADIX_SO,
    ):
        self.cfg = config or SuffixSpecConfig()
        self._so_path = so_path
        self._lib = load_suffix_radix_lib(so_path)
        self._handle = self._lib.nc16_suffix_create(
            ctypes.c_uint32(self.cfg.max_depth),
            ctypes.c_uint32(self.cfg.max_draft_len),
            ctypes.c_uint32(self.cfg.min_match_len),
            ctypes.c_double(self.cfg.adaptive_mult),
            ctypes.c_double(self.cfg.breakeven_margin),
            ctypes.c_double(self.cfg.min_confidence),
            ctypes.c_uint64(self.cfg.max_memory_bytes),
            ctypes.c_uint32(self.cfg.mid_layer_cold_budget_low),
            ctypes.c_uint32(self.cfg.mid_layer_cold_budget_high),
            ctypes.c_int(1 if self.cfg.enable_speculation else 0),
            ctypes.c_int(1 if self.cfg.use_repo_curve else 0),
        )
        if not self._handle:
            raise RuntimeError("nc16_suffix_create failed")

        self._tok_buf = np.empty(MAX_SUFFIX_DRAFT_LEN, dtype=np.int32)
        self._prob_buf = np.empty(MAX_SUFFIX_DRAFT_LEN, dtype=np.float32)

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.nc16_suffix_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def __enter__(self) -> "SuffixSpecEngine":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def reset(self, clear_corpus: bool = False) -> None:
        self._lib.nc16_suffix_reset(self._handle, ctypes.c_int(1 if clear_corpus else 0))

    def set_enabled(self, enabled: bool) -> None:
        self.cfg.enable_speculation = bool(enabled)
        self._lib.nc16_suffix_set_enabled(self._handle, ctypes.c_int(1 if enabled else 0))

    def set_breakeven_curve(
        self,
        k_vals: Sequence[int],
        m_cold_mib: Sequence[float],
        alpha_star_e2e: Sequence[float],
    ) -> None:
        n = len(k_vals)
        if not (n == len(m_cold_mib) == len(alpha_star_e2e)) or n == 0:
            raise ValueError("curve arrays must be non-empty and equal length")
        k_arr = np.ascontiguousarray(k_vals, dtype=np.uint32)
        m_arr = np.ascontiguousarray(m_cold_mib, dtype=np.float64)
        a_arr = np.ascontiguousarray(alpha_star_e2e, dtype=np.float64)
        self._lib.nc16_suffix_set_breakeven_curve(
            self._handle,
            k_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            m_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            a_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_uint32(n),
        )

    def alpha_star_e2e(self, k_total: int) -> float:
        return float(self._lib.nc16_suffix_alpha_star_e2e(self._handle, ctypes.c_uint32(k_total)))

    def m_cold_mib(self, k_total: int) -> float:
        return float(self._lib.nc16_suffix_m_cold_mib(self._handle, ctypes.c_uint32(k_total)))

    def add_corpus(self, tokens: Sequence[int] | np.ndarray) -> int:
        arr = np.ascontiguousarray(tokens, dtype=np.int32).ravel()
        if arr.size < 2:
            return 0
        return int(
            self._lib.nc16_suffix_add_corpus(
                self._handle,
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ctypes.c_uint32(arr.size),
            )
        )

    def append_session(self, tokens: Sequence[int] | np.ndarray) -> None:
        arr = np.ascontiguousarray(tokens, dtype=np.int32).ravel()
        if arr.size == 0:
            return
        self._lib.nc16_suffix_append_session(
            self._handle,
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.c_uint32(arr.size),
        )

    def propose(
        self, context: Optional[Sequence[int] | np.ndarray] = None
    ) -> DraftProposal:
        if context is not None:
            ctx = np.ascontiguousarray(context, dtype=np.int32).ravel()
            ctx_ptr = (
                ctx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
                if ctx.size > 0
                else ctypes.POINTER(ctypes.c_int32)()
            )
            ctx_len = int(ctx.size)
        else:
            ctx = None
            ctx_ptr = ctypes.POINTER(ctypes.c_int32)()
            ctx_len = 0

        m_len = ctypes.c_uint32(0)
        m_cnt = ctypes.c_uint32(0)
        conf = ctypes.c_double(0.0)
        exp_a = ctypes.c_double(1.0)
        astar = ctypes.c_double(1.0)

        d = int(
            self._lib.nc16_suffix_propose(
                self._handle,
                ctx_ptr,
                ctypes.c_uint32(ctx_len),
                self._tok_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                self._prob_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.byref(m_len),
                ctypes.byref(m_cnt),
                ctypes.byref(conf),
                ctypes.byref(exp_a),
                ctypes.byref(astar),
            )
        )
        return DraftProposal(
            tokens=self._tok_buf[:d].tolist() if d > 0 else [],
            token_probs=self._prob_buf[:d].tolist() if d > 0 else [],
            match_len=int(m_len.value),
            match_count=int(m_cnt.value),
            confidence=float(conf.value),
            expected_alpha=float(exp_a.value),
            alpha_star_e2e=float(astar.value),
        )

    def mid_layer_truncate(
        self, k_cur: int, match_len: int, marginal_cold_misses: Sequence[int] | np.ndarray
    ) -> int:
        arr = np.ascontiguousarray(marginal_cold_misses, dtype=np.uint32).ravel()
        return int(
            self._lib.nc16_suffix_mid_layer_truncate(
                self._handle,
                ctypes.c_uint32(k_cur),
                ctypes.c_uint32(match_len),
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            )
        )

    def observe(
        self,
        match_len: int,
        drafted_len: int,
        accepted_draft_len: int,
        emitted_len: int,
    ) -> None:
        self._lib.nc16_suffix_observe(
            self._handle,
            ctypes.c_uint32(match_len),
            ctypes.c_uint32(drafted_len),
            ctypes.c_uint32(accepted_draft_len),
            ctypes.c_uint32(emitted_len),
        )

    def verify_greedy(
        self,
        proposal: DraftProposal,
        target_logits: np.ndarray,
        auto_append: bool = True,
    ) -> VerifyOutcome:
        outcome = verify_greedy_exact(proposal.tokens, target_logits, self._so_path)
        self.observe(
            proposal.match_len,
            proposal.draft_len,
            outcome.accepted_draft_count,
            outcome.emitted_count,
        )
        if auto_append and outcome.emitted_tokens:
            self.append_session(outcome.emitted_tokens)
        return outcome

    def verify_stochastic(
        self,
        proposal: DraftProposal,
        target_probs: np.ndarray,
        rng: ExactRng,
        use_dirac_draft: bool = True,
        draft_dist: Optional[np.ndarray] = None,
        auto_append: bool = True,
    ) -> VerifyOutcome:
        # For deterministic suffix draft, Dirac q_i(x_i) = 1.0 is 100% exact.
        d_probs = None if (use_dirac_draft and draft_dist is None) else proposal.token_probs
        outcome = verify_stochastic_leviathan(
            proposal.tokens,
            target_probs,
            rng=rng,
            draft_probs=d_probs,
            draft_dist=draft_dist,
            so_path=self._so_path,
        )
        self.observe(
            proposal.match_len,
            proposal.draft_len,
            outcome.accepted_draft_count,
            outcome.emitted_count,
        )
        if auto_append and outcome.emitted_tokens:
            self.append_session(outcome.emitted_tokens)
        return outcome

    def stats(self) -> SuffixSpecStats:
        vals = [ctypes.c_uint64(0) for _ in range(13)]
        self._lib.nc16_suffix_stats(self._handle, *[ctypes.byref(v) for v in vals])
        return SuffixSpecStats(
            total_propose_calls=int(vals[0].value),
            spec_active_steps=int(vals[1].value),
            k1_fallback_steps=int(vals[2].value),
            total_drafted_tokens=int(vals[3].value),
            total_accepted_draft_tokens=int(vals[4].value),
            total_emitted_tokens=int(vals[5].value),
            total_verify_steps=int(vals[6].value),
            mid_layer_truncations=int(vals[7].value),
            memory_bytes=int(vals[8].value),
            indexed_tokens=int(vals[9].value),
            corpus_tokens=int(vals[10].value),
            trie_nodes=int(vals[11].value),
            evictions=int(vals[12].value),
        )
