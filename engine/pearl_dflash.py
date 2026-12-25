"""Python ctypes wrapper & high-level orchestrator for the C++20 PEARL Async
NPU-Draft / GPU-Verify Orchestrator & Hybrid SuffixDecoding + NVMe-DFlash-80M-NPU
Router (runtime/pearl_dflash.{h,cc}, arXiv:2602.06036 + arXiv:2408.11850).

Key guarantees (strictly <= 16.00 GiB cap, 100% BIT-EXACT ONLY):
  - Tier 1: Zero-weight SuffixTrie (#878, ~4 us) fires first when match
    confidence clears hardware E2E break-even alpha*(K).
  - Tier 2: Async DFlash-80M parallel block drafting (linear chain K=1..12,
    NO wide trees!) on idle XDNA2 AIE2P NPU (`80 MiB` INT4 / `150 MiB` bfp16ebs8)
    with confidence-adaptive Dinkelbach path-probability cutoff.
  - Auto K=1 fallback: immediately drops to K=1 whenever draft entropy exceeds
    threshold, projected throughput falls below break-even, or Cascade online
    utility guard triggers exponential backoff -> 0% slowdown on adversarial streams.
  - Exact PEARL pre-verify + post-verify asynchronous pipelining with strict
    100% bit-exact greedy & Leviathan stochastic rejection sampling + exact
    GDP recurrent-state rollback (`memcmp == 0` vs pure K=1).
"""

from __future__ import annotations

import ctypes
import dataclasses
import enum
import subprocess
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from .config import REPO_ROOT

PEARL_DFLASH_SO = REPO_ROOT / "runtime" / "build" / "libnc16_pearl_dflash.so"
_PEARL_LIB: Optional[ctypes.CDLL] = None

MAX_SUFFIX_DRAFT_LEN = 32
MAX_DFLASH_BLOCK_LEN = 16


class PearlPipelineMode(enum.IntEnum):
    SYNC_NO_OVERLAP = 0
    POST_VERIFY_ONLY = 1
    PRE_AND_POST_VERIFY = 2


class DraftTier(enum.IntEnum):
    FALLBACK_K1 = 0
    SUFFIX_TRIE = 1
    DFLASH_NPU = 2
    PEARL_PRE_DRAFTED = 3


_DRAFT_CB_TYPE = ctypes.CFUNCTYPE(
    ctypes.c_uint32,
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_int32),
    ctypes.c_uint32,
    ctypes.c_uint32,
    ctypes.POINTER(ctypes.c_int32),
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
)


def build_pearl_dflash_lib(repo_root: Path = REPO_ROOT) -> Path:
    """Compiles runtime/build/libnc16_pearl_dflash.so via Makefile.pearl_dflash."""
    so_path = repo_root / "runtime" / "build" / "libnc16_pearl_dflash.so"
    subprocess.run(
        [
            "make",
            "-f",
            "runtime/Makefile.pearl_dflash",
            str(so_path.relative_to(repo_root)),
        ],
        cwd=str(repo_root),
        check=True,
    )
    return so_path


def load_pearl_dflash_lib(
    so_path: Path = PEARL_DFLASH_SO, auto_build: bool = True
) -> ctypes.CDLL:
    global _PEARL_LIB
    if _PEARL_LIB is not None and so_path == PEARL_DFLASH_SO:
        return _PEARL_LIB
    if not so_path.exists() and auto_build and so_path == PEARL_DFLASH_SO:
        build_pearl_dflash_lib(REPO_ROOT)

    lib = ctypes.CDLL(str(so_path))

    # HybridPearlRouter C ABI
    lib.nc16_pearl_create.argtypes = [
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.nc16_pearl_create.restype = ctypes.c_void_p

    lib.nc16_pearl_destroy.argtypes = [ctypes.c_void_p]
    lib.nc16_pearl_destroy.restype = None

    lib.nc16_pearl_reset.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.nc16_pearl_reset.restype = None

    lib.nc16_pearl_set_enabled.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.nc16_pearl_set_enabled.restype = None

    lib.nc16_pearl_set_dflash_enabled.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.nc16_pearl_set_dflash_enabled.restype = None

    lib.nc16_pearl_set_mode.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.nc16_pearl_set_mode.restype = None

    lib.nc16_pearl_set_draft_callback.argtypes = [
        ctypes.c_void_p,
        _DRAFT_CB_TYPE,
        ctypes.c_void_p,
    ]
    lib.nc16_pearl_set_draft_callback.restype = None

    lib.nc16_pearl_alpha_star_e2e.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.nc16_pearl_alpha_star_e2e.restype = ctypes.c_double

    lib.nc16_pearl_m_cold_mib.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.nc16_pearl_m_cold_mib.restype = ctypes.c_double

    lib.nc16_pearl_step_time_ms.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.nc16_pearl_step_time_ms.restype = ctypes.c_double

    lib.nc16_pearl_add_corpus.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_uint32,
    ]
    lib.nc16_pearl_add_corpus.restype = ctypes.c_uint64

    lib.nc16_pearl_append_session.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_uint32,
    ]
    lib.nc16_pearl_append_session.restype = None

    lib.nc16_pearl_select_adaptive_len.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.nc16_pearl_select_adaptive_len.restype = ctypes.c_uint32

    lib.nc16_pearl_propose.argtypes = [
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
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.nc16_pearl_propose.restype = ctypes.c_uint32

    lib.nc16_pearl_launch_post_verify.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint64,
    ]
    lib.nc16_pearl_launch_post_verify.restype = ctypes.c_uint64

    lib.nc16_pearl_verify_greedy.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.nc16_pearl_verify_greedy.restype = ctypes.c_uint32

    lib.nc16_pearl_verify_stochastic.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.nc16_pearl_verify_stochastic.restype = ctypes.c_uint32

    lib.nc16_pearl_mid_layer_truncate.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.nc16_pearl_mid_layer_truncate.restype = ctypes.c_uint32

    lib.nc16_pearl_stats.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.nc16_pearl_stats.restype = None

    # GDP recurrent-state rollback C ABI
    lib.nc16_gdp_rollback_create.argtypes = [ctypes.c_uint64, ctypes.c_uint32]
    lib.nc16_gdp_rollback_create.restype = ctypes.c_void_p

    lib.nc16_gdp_rollback_destroy.argtypes = [ctypes.c_void_p]
    lib.nc16_gdp_rollback_destroy.restype = None

    lib.nc16_gdp_rollback_set_committed.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_uint64,
        ctypes.c_uint64,
    ]
    lib.nc16_gdp_rollback_set_committed.restype = None

    lib.nc16_gdp_rollback_begin_step.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.nc16_gdp_rollback_begin_step.restype = None

    lib.nc16_gdp_rollback_record_step.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_uint64,
    ]
    lib.nc16_gdp_rollback_record_step.restype = None

    lib.nc16_gdp_rollback_commit.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.nc16_gdp_rollback_commit.restype = ctypes.c_int

    lib.nc16_gdp_rollback_get_committed.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_uint64,
    ]
    lib.nc16_gdp_rollback_get_committed.restype = None

    lib.nc16_gdp_rollback_count.argtypes = [ctypes.c_void_p]
    lib.nc16_gdp_rollback_count.restype = ctypes.c_uint64

    lib.nc16_delta_product_step_exact.argtypes = [
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.nc16_delta_product_step_exact.restype = None

    # ExactRng + ComputeTargetProbs exported directly from linked suffix_trie.cc
    lib.nc16_rng_create.argtypes = [ctypes.c_uint64]
    lib.nc16_rng_create.restype = ctypes.c_void_p
    lib.nc16_rng_destroy.argtypes = [ctypes.c_void_p]
    lib.nc16_rng_destroy.restype = None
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

    if so_path == PEARL_DFLASH_SO:
        _PEARL_LIB = lib
    return lib


@dataclasses.dataclass
class PearlDFlashConfig:
    dflash_block_len: int = 12
    max_dflash_draft_len: int = 11
    dinkelbach_tau_d: float = 0.48
    min_first_token_prob: float = 0.50
    max_draft_entropy: float = 0.65
    breakeven_margin: float = 1.01
    dflash_draft_ms: float = 1.95
    dflash_ram_mib: int = 80
    pearl_mode: PearlPipelineMode = PearlPipelineMode.PRE_AND_POST_VERIFY
    enable_async_worker: bool = True
    enable_dflash: bool = True
    enable_speculation: bool = True
    use_repo_curve: bool = False
    enable_cascade_guard: bool = True


@dataclasses.dataclass
class HybridProposal:
    tier: DraftTier
    tokens: List[int]
    token_probs: List[float]
    suffix_match_len: int
    confidence: float
    step0_entropy: float
    expected_alpha: float
    alpha_star_e2e: float
    exposed_draft_us: float
    prefix_hash: int

    @property
    def draft_len(self) -> int:
        return len(self.tokens)

    @property
    def k_total(self) -> int:
        return 1 + len(self.tokens)


@dataclasses.dataclass
class PearlOutcome:
    tier: DraftTier
    drafted_len: int
    emitted_tokens: List[int]
    accepted_draft_count: int
    all_accepted: bool
    pearl_post_verify_hit: bool
    gdp_rolled_back: bool

    @property
    def emitted_count(self) -> int:
        return len(self.emitted_tokens)


@dataclasses.dataclass
class PearlStats:
    total_steps: int
    suffix_steps: int
    dflash_steps: int
    pearl_pre_drafted_steps: int
    k1_fallback_steps: int
    entropy_drops: int
    breakeven_drops: int
    cascade_cooldown_drops: int
    total_drafted_tokens: int
    total_accepted_draft_tokens: int
    total_emitted_tokens: int
    pre_verify_accepts: int
    pre_verify_rejects: int
    post_verify_launches: int
    post_verify_hits: int
    post_verify_bonus_misses: int
    post_verify_discards: int
    mid_layer_truncations: int
    gdp_rollbacks: int
    async_jobs_completed: int
    orchestrator_memory_bytes: int
    trie_nodes: int
    rolling_dflash_utility: float

    @property
    def orchestrator_memory_mib(self) -> float:
        return self.orchestrator_memory_bytes / (1024.0 * 1024.0)

    @property
    def mean_alpha(self) -> float:
        return (
            self.total_emitted_tokens / self.total_steps
            if self.total_steps > 0
            else 1.0
        )


class PearlExactRng:
    """Xoshiro256++ PRNG backed directly by libnc16_pearl_dflash.so."""

    def __init__(self, seed: int = 0x5EED123456789ABC, so_path: Path = PEARL_DFLASH_SO):
        self._lib = load_pearl_dflash_lib(so_path)
        self._handle = self._lib.nc16_rng_create(ctypes.c_uint64(seed & 0xFFFFFFFFFFFFFFFF))
        if not self._handle:
            raise RuntimeError("nc16_rng_create failed")

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.nc16_rng_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def save_state(self) -> Tuple[int, int, int, int]:
        arr = (ctypes.c_uint64 * 4)()
        self._lib.nc16_rng_save_state(self._handle, arr)
        return (int(arr[0]), int(arr[1]), int(arr[2]), int(arr[3]))

    def restore_state(self, state: Tuple[int, int, int, int]) -> None:
        arr = (ctypes.c_uint64 * 4)(*[int(x) & 0xFFFFFFFFFFFFFFFF for x in state])
        self._lib.nc16_rng_restore_state(self._handle, arr)

    def sample_categorical(self, probs: np.ndarray) -> int:
        p = np.ascontiguousarray(probs, dtype=np.float32).ravel()
        return int(
            self._lib.nc16_rng_sample_categorical(
                self._handle,
                p.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.c_uint32(p.size),
            )
        )


class GdpRollbackBuffer:
    """Bit-exact GDP recurrent-state rollback buffer (memcmp == 0 vs pure K=1)."""

    def __init__(
        self,
        state_bytes: int,
        max_spec_steps: int = MAX_DFLASH_BLOCK_LEN + 1,
        so_path: Path = PEARL_DFLASH_SO,
    ):
        self._lib = load_pearl_dflash_lib(so_path)
        self.state_bytes = int(state_bytes)
        self._handle = self._lib.nc16_gdp_rollback_create(
            ctypes.c_uint64(self.state_bytes), ctypes.c_uint32(max_spec_steps)
        )
        if not self._handle:
            raise RuntimeError("nc16_gdp_rollback_create failed")

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.nc16_gdp_rollback_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def set_committed(self, state_arr: np.ndarray, token_pos: int = 0) -> None:
        raw = np.ascontiguousarray(state_arr).view(np.uint8).ravel()
        self.state_bytes = int(raw.size)
        self._lib.nc16_gdp_rollback_set_committed(
            self._handle,
            raw.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_uint64(raw.size),
            ctypes.c_uint64(token_pos),
        )

    def begin_step(self, rng_state: Tuple[int, int, int, int] = (0, 0, 0, 0)) -> None:
        arr = (ctypes.c_uint64 * 4)(*[int(x) & 0xFFFFFFFFFFFFFFFF for x in rng_state])
        self._lib.nc16_gdp_rollback_begin_step(self._handle, arr)

    def record_step(self, step_idx: int, state_arr: np.ndarray) -> None:
        raw = np.ascontiguousarray(state_arr).view(np.uint8).ravel()
        self._lib.nc16_gdp_rollback_record_step(
            self._handle,
            ctypes.c_uint32(step_idx),
            raw.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_uint64(raw.size),
        )

    def commit_and_rollback(
        self, accepted_draft_count: int, drafted_len: int, out_live: Optional[np.ndarray] = None
    ) -> bool:
        if out_live is not None:
            raw = out_live.view(np.uint8).ravel()
            out_ptr = raw.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        else:
            out_ptr = ctypes.POINTER(ctypes.c_uint8)()
        return bool(
            self._lib.nc16_gdp_rollback_commit(
                self._handle,
                ctypes.c_uint32(accepted_draft_count),
                ctypes.c_uint32(drafted_len),
                out_ptr,
            )
        )

    def get_committed_bytes(self) -> np.ndarray:
        out = np.empty(self.state_bytes, dtype=np.uint8)
        self._lib.nc16_gdp_rollback_get_committed(
            self._handle,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_uint64(self.state_bytes),
        )
        return out

    @property
    def rollback_count(self) -> int:
        return int(self._lib.nc16_gdp_rollback_count(self._handle))


def delta_product_step_exact(
    state: np.ndarray,
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    beta: np.ndarray,
    alpha: np.ndarray,
    so_path: Path = PEARL_DFLASH_SO,
) -> np.ndarray:
    """Exact single-token DeltaProduct (gdp_hh=3) recurrence step in FP32 (mutates `state` in place)."""
    lib = load_pearl_dflash_lib(so_path)
    heads, kdim, vdim = state.shape
    hh = k.shape[1]
    assert state.dtype == np.float32 and state.flags["C_CONTIGUOUS"]
    q_c = np.ascontiguousarray(q, dtype=np.float32)
    k_c = np.ascontiguousarray(k, dtype=np.float32)
    v_c = np.ascontiguousarray(v, dtype=np.float32)
    b_c = np.ascontiguousarray(beta, dtype=np.float32)
    a_c = np.ascontiguousarray(alpha, dtype=np.float32)
    out_y = np.empty((heads, vdim), dtype=np.float32)
    lib.nc16_delta_product_step_exact(
        ctypes.c_uint32(heads),
        ctypes.c_uint32(kdim),
        ctypes.c_uint32(vdim),
        ctypes.c_uint32(hh),
        state.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        q_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        k_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        v_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        b_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        a_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out_y.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    return out_y


def compute_target_probs_pearl(
    logits: np.ndarray,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    min_p: float = 0.0,
    so_path: Path = PEARL_DFLASH_SO,
) -> np.ndarray:
    lib = load_pearl_dflash_lib(so_path)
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


class PearlDFlashEngine:
    """High-level Python orchestrator for Hybrid SuffixDecoding + NVMe-DFlash-80M-NPU + PEARL."""

    def __init__(
        self,
        config: Optional[PearlDFlashConfig] = None,
        so_path: Path = PEARL_DFLASH_SO,
    ):
        self.cfg = config or PearlDFlashConfig()
        self._so_path = so_path
        self._lib = load_pearl_dflash_lib(so_path)
        self._cb_ref: Optional[ctypes._CFuncPtr] = None
        self._handle = self._lib.nc16_pearl_create(
            ctypes.c_uint32(self.cfg.dflash_block_len),
            ctypes.c_uint32(self.cfg.max_dflash_draft_len),
            ctypes.c_double(self.cfg.dinkelbach_tau_d),
            ctypes.c_double(self.cfg.min_first_token_prob),
            ctypes.c_double(self.cfg.max_draft_entropy),
            ctypes.c_double(self.cfg.breakeven_margin),
            ctypes.c_double(self.cfg.dflash_draft_ms),
            ctypes.c_uint32(self.cfg.dflash_ram_mib),
            ctypes.c_uint32(int(self.cfg.pearl_mode)),
            ctypes.c_int(1 if self.cfg.enable_async_worker else 0),
            ctypes.c_int(1 if self.cfg.enable_dflash else 0),
            ctypes.c_int(1 if self.cfg.enable_speculation else 0),
            ctypes.c_int(1 if self.cfg.use_repo_curve else 0),
            ctypes.c_int(1 if self.cfg.enable_cascade_guard else 0),
        )
        if not self._handle:
            raise RuntimeError("nc16_pearl_create failed")

        self._tok_buf = np.empty(MAX_SUFFIX_DRAFT_LEN, dtype=np.int32)
        self._prob_buf = np.empty(MAX_SUFFIX_DRAFT_LEN, dtype=np.float32)

    def close(self) -> None:
        if getattr(self, "_handle", None):
            # Stop C++ async worker BEFORE clearing Python callback reference!
            self._lib.nc16_pearl_destroy(self._handle)
            self._handle = None
            self._cb_ref = None

    def __del__(self) -> None:
        self.close()

    def __enter__(self) -> "PearlDFlashEngine":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def reset(self, clear_corpus: bool = False) -> None:
        self._lib.nc16_pearl_reset(self._handle, ctypes.c_int(1 if clear_corpus else 0))

    def set_enabled(self, enabled: bool) -> None:
        self.cfg.enable_speculation = bool(enabled)
        self._lib.nc16_pearl_set_enabled(self._handle, ctypes.c_int(1 if enabled else 0))

    def set_dflash_enabled(self, enabled: bool) -> None:
        self.cfg.enable_dflash = bool(enabled)
        self._lib.nc16_pearl_set_dflash_enabled(self._handle, ctypes.c_int(1 if enabled else 0))

    def set_mode(self, mode: PearlPipelineMode) -> None:
        self.cfg.pearl_mode = mode
        self._lib.nc16_pearl_set_mode(self._handle, ctypes.c_uint32(int(mode)))

    def set_dflash_drafter(
        self,
        fn: Optional[
            Callable[
                [np.ndarray, int],
                Tuple[Sequence[int], Sequence[float], Optional[Sequence[float]]],
            ]
        ],
    ) -> None:
        """Register a Python DFlash block-draft callback `(ctx_i32, max_block) -> (tokens, probs, entropies|None)`."""
        if fn is None:
            null_cb = _DRAFT_CB_TYPE()
            self._lib.nc16_pearl_set_draft_callback(self._handle, null_cb, None)
            self._cb_ref = None
            return

        def _trampoline(
            _user_data, ctx_ptr, ctx_len, max_block, out_toks, out_probs, out_ents
        ) -> int:
            if ctx_ptr and ctx_len > 0:
                ctx_arr = np.ctypeslib.as_array(ctx_ptr, shape=(ctx_len,)).copy()
            else:
                ctx_arr = np.empty(0, dtype=np.int32)
            toks, probs, ents = fn(ctx_arr, int(max_block))
            n = min(len(toks), len(probs), int(max_block), MAX_DFLASH_BLOCK_LEN)
            for i in range(n):
                out_toks[i] = int(toks[i])
                out_probs[i] = float(probs[i])
                out_ents[i] = float(ents[i]) if (ents is not None and i < len(ents)) else -1.0
            return n

        cb_obj = _DRAFT_CB_TYPE(_trampoline)
        self._lib.nc16_pearl_set_draft_callback(self._handle, cb_obj, None)
        self._cb_ref = cb_obj

    def alpha_star_e2e(self, k_total: int) -> float:
        return float(self._lib.nc16_pearl_alpha_star_e2e(self._handle, ctypes.c_uint32(k_total)))

    def m_cold_mib(self, k_total: int) -> float:
        return float(self._lib.nc16_pearl_m_cold_mib(self._handle, ctypes.c_uint32(k_total)))

    def step_time_ms(self, k_total: int) -> float:
        return float(self._lib.nc16_pearl_step_time_ms(self._handle, ctypes.c_uint32(k_total)))

    def add_corpus(self, tokens: Sequence[int] | np.ndarray) -> int:
        arr = np.ascontiguousarray(tokens, dtype=np.int32).ravel()
        if arr.size < 2:
            return 0
        return int(
            self._lib.nc16_pearl_add_corpus(
                self._handle,
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ctypes.c_uint32(arr.size),
            )
        )

    def append_session(self, tokens: Sequence[int] | np.ndarray) -> None:
        arr = np.ascontiguousarray(tokens, dtype=np.int32).ravel()
        if arr.size == 0:
            return
        self._lib.nc16_pearl_append_session(
            self._handle,
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.c_uint32(arr.size),
        )

    def select_adaptive_len(
        self,
        tokens: Sequence[int],
        probs: Sequence[float],
        entropies: Optional[Sequence[float]] = None,
        exposed_draft_cost: bool = True,
    ) -> Tuple[int, float, float, bool, bool]:
        t_arr = np.ascontiguousarray(tokens, dtype=np.int32).ravel()
        p_arr = np.ascontiguousarray(probs, dtype=np.float32).ravel()
        n = min(t_arr.size, p_arr.size, MAX_DFLASH_BLOCK_LEN)
        if entropies is not None:
            e_arr = np.ascontiguousarray(entropies, dtype=np.float32).ravel()
            e_ptr = e_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        else:
            e_arr = None
            e_ptr = ctypes.POINTER(ctypes.c_float)()
        exp_a = ctypes.c_double(1.0)
        h0 = ctypes.c_double(0.0)
        ent_d = ctypes.c_int(0)
        be_d = ctypes.c_int(0)
        d = int(
            self._lib.nc16_pearl_select_adaptive_len(
                self._handle,
                t_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                p_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                e_ptr,
                ctypes.c_uint32(n),
                ctypes.c_int(1 if exposed_draft_cost else 0),
                ctypes.byref(exp_a),
                ctypes.byref(h0),
                ctypes.byref(ent_d),
                ctypes.byref(be_d),
            )
        )
        return d, float(exp_a.value), float(h0.value), bool(ent_d.value), bool(be_d.value)

    def propose(self, context: Optional[Sequence[int] | np.ndarray] = None) -> HybridProposal:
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

        tier_v = ctypes.c_uint32(0)
        sfx_ml = ctypes.c_uint32(0)
        conf = ctypes.c_double(0.0)
        h0 = ctypes.c_double(0.0)
        exp_a = ctypes.c_double(1.0)
        astar = ctypes.c_double(1.0)
        exp_us = ctypes.c_double(0.0)
        phash = ctypes.c_uint64(0)

        d = int(
            self._lib.nc16_pearl_propose(
                self._handle,
                ctx_ptr,
                ctypes.c_uint32(ctx_len),
                self._tok_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                self._prob_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.byref(tier_v),
                ctypes.byref(sfx_ml),
                ctypes.byref(conf),
                ctypes.byref(h0),
                ctypes.byref(exp_a),
                ctypes.byref(astar),
                ctypes.byref(exp_us),
                ctypes.byref(phash),
            )
        )
        return HybridProposal(
            tier=DraftTier(int(tier_v.value)),
            tokens=self._tok_buf[:d].tolist() if d > 0 else [],
            token_probs=self._prob_buf[:d].tolist() if d > 0 else [],
            suffix_match_len=int(sfx_ml.value),
            confidence=float(conf.value),
            step0_entropy=float(h0.value),
            expected_alpha=float(exp_a.value),
            alpha_star_e2e=float(astar.value),
            exposed_draft_us=float(exp_us.value),
            prefix_hash=int(phash.value),
        )

    def launch_post_verify(self, prop: HybridProposal) -> int:
        if prop.draft_len == 0:
            return 0
        d_arr = np.ascontiguousarray(prop.tokens, dtype=np.int32)
        return int(
            self._lib.nc16_pearl_launch_post_verify(
                self._handle,
                d_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ctypes.c_uint32(prop.draft_len),
                ctypes.c_uint32(int(prop.tier)),
                ctypes.c_uint64(prop.prefix_hash),
            )
        )

    def verify_greedy(
        self,
        prop: HybridProposal,
        target_logits: np.ndarray,
        post_verify_job_id: int = 0,
        gdp: Optional[GdpRollbackBuffer] = None,
        live_gdp_out: Optional[np.ndarray] = None,
        auto_append: bool = True,
    ) -> PearlOutcome:
        logits = np.ascontiguousarray(target_logits, dtype=np.float32)
        if logits.ndim == 1:
            logits = logits[None, :]
        d = prop.draft_len
        if logits.shape[0] < d + 1:
            raise ValueError(f"expected >= {d + 1} logit rows, got {logits.shape[0]}")
        vocab = int(logits.shape[1])

        d_arr = np.ascontiguousarray(prop.tokens, dtype=np.int32)
        p_arr = np.ascontiguousarray(prop.token_probs, dtype=np.float32)
        d_ptr = (
            d_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
            if d > 0
            else ctypes.POINTER(ctypes.c_int32)()
        )
        p_ptr = (
            p_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            if d > 0
            else ctypes.POINTER(ctypes.c_float)()
        )
        gdp_h = gdp._handle if gdp is not None else None
        live_ptr = (
            live_gdp_out.view(np.uint8).ravel().ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
            if live_gdp_out is not None
            else ctypes.POINTER(ctypes.c_uint8)()
        )

        out_emitted = np.empty(d + 1, dtype=np.int32)
        acc_v = ctypes.c_uint32(0)
        post_hit = ctypes.c_int(0)
        rolled = ctypes.c_int(0)

        n_emit = int(
            self._lib.nc16_pearl_verify_greedy(
                self._handle,
                d_ptr,
                p_ptr,
                ctypes.c_uint32(d),
                ctypes.c_uint32(int(prop.tier)),
                ctypes.c_uint32(prop.suffix_match_len),
                ctypes.c_uint64(prop.prefix_hash),
                logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.c_uint32(vocab),
                ctypes.c_uint64(post_verify_job_id),
                gdp_h,
                live_ptr,
                ctypes.c_int(1 if auto_append else 0),
                out_emitted.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ctypes.byref(acc_v),
                ctypes.byref(post_hit),
                ctypes.byref(rolled),
            )
        )
        acc = int(acc_v.value)
        return PearlOutcome(
            tier=prop.tier,
            drafted_len=d,
            emitted_tokens=out_emitted[:n_emit].tolist(),
            accepted_draft_count=acc,
            all_accepted=(acc == d),
            pearl_post_verify_hit=bool(post_hit.value),
            gdp_rolled_back=bool(rolled.value),
        )

    def verify_stochastic(
        self,
        prop: HybridProposal,
        target_probs: np.ndarray,
        rng: PearlExactRng,
        draft_dist: Optional[np.ndarray] = None,
        post_verify_job_id: int = 0,
        gdp: Optional[GdpRollbackBuffer] = None,
        live_gdp_out: Optional[np.ndarray] = None,
        auto_append: bool = True,
    ) -> PearlOutcome:
        probs = np.ascontiguousarray(target_probs, dtype=np.float32)
        if probs.ndim == 1:
            probs = probs[None, :]
        d = prop.draft_len
        if probs.shape[0] < d + 1:
            raise ValueError(f"expected >= {d + 1} prob rows, got {probs.shape[0]}")
        vocab = int(probs.shape[1])

        d_arr = np.ascontiguousarray(prop.tokens, dtype=np.int32)
        p_arr = np.ascontiguousarray(prop.token_probs, dtype=np.float32)
        d_ptr = (
            d_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
            if d > 0
            else ctypes.POINTER(ctypes.c_int32)()
        )
        p_ptr = (
            p_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            if d > 0
            else ctypes.POINTER(ctypes.c_float)()
        )
        if draft_dist is not None and d > 0:
            dd_arr = np.ascontiguousarray(draft_dist, dtype=np.float32)
            dd_ptr = dd_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        else:
            dd_arr = None
            dd_ptr = ctypes.POINTER(ctypes.c_float)()

        gdp_h = gdp._handle if gdp is not None else None
        live_ptr = (
            live_gdp_out.view(np.uint8).ravel().ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
            if live_gdp_out is not None
            else ctypes.POINTER(ctypes.c_uint8)()
        )

        out_emitted = np.empty(d + 1, dtype=np.int32)
        acc_v = ctypes.c_uint32(0)
        post_hit = ctypes.c_int(0)
        rolled = ctypes.c_int(0)

        n_emit = int(
            self._lib.nc16_pearl_verify_stochastic(
                self._handle,
                d_ptr,
                p_ptr,
                dd_ptr,
                ctypes.c_uint32(d),
                ctypes.c_uint32(int(prop.tier)),
                ctypes.c_uint32(prop.suffix_match_len),
                ctypes.c_uint64(prop.prefix_hash),
                probs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.c_uint32(vocab),
                rng._handle,
                ctypes.c_uint64(post_verify_job_id),
                gdp_h,
                live_ptr,
                ctypes.c_int(1 if auto_append else 0),
                out_emitted.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ctypes.byref(acc_v),
                ctypes.byref(post_hit),
                ctypes.byref(rolled),
            )
        )
        acc = int(acc_v.value)
        return PearlOutcome(
            tier=prop.tier,
            drafted_len=d,
            emitted_tokens=out_emitted[:n_emit].tolist(),
            accepted_draft_count=acc,
            all_accepted=(acc == d),
            pearl_post_verify_hit=bool(post_hit.value),
            gdp_rolled_back=bool(rolled.value),
        )

    def mid_layer_truncate(
        self,
        prop: HybridProposal,
        k_cur: int,
        marginal_cold_misses: Sequence[int] | np.ndarray,
    ) -> int:
        arr = np.ascontiguousarray(marginal_cold_misses, dtype=np.uint32).ravel()
        return int(
            self._lib.nc16_pearl_mid_layer_truncate(
                self._handle,
                ctypes.c_uint32(int(prop.tier)),
                ctypes.c_uint32(prop.suffix_match_len),
                ctypes.c_uint32(k_cur),
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            )
        )

    def stats(self) -> PearlStats:
        u64 = (ctypes.c_uint64 * 22)()
        util = ctypes.c_double(1.0)
        self._lib.nc16_pearl_stats(self._handle, u64, ctypes.byref(util))
        return PearlStats(
            total_steps=int(u64[0]),
            suffix_steps=int(u64[1]),
            dflash_steps=int(u64[2]),
            pearl_pre_drafted_steps=int(u64[3]),
            k1_fallback_steps=int(u64[4]),
            entropy_drops=int(u64[5]),
            breakeven_drops=int(u64[6]),
            cascade_cooldown_drops=int(u64[7]),
            total_drafted_tokens=int(u64[8]),
            total_accepted_draft_tokens=int(u64[9]),
            total_emitted_tokens=int(u64[10]),
            pre_verify_accepts=int(u64[11]),
            pre_verify_rejects=int(u64[12]),
            post_verify_launches=int(u64[13]),
            post_verify_hits=int(u64[14]),
            post_verify_bonus_misses=int(u64[15]),
            post_verify_discards=int(u64[16]),
            mid_layer_truncations=int(u64[17]),
            gdp_rollbacks=int(u64[18]),
            async_jobs_completed=int(u64[19]),
            orchestrator_memory_bytes=int(u64[20]),
            trie_nodes=int(u64[21]),
            rolling_dflash_utility=float(util.value),
        )
