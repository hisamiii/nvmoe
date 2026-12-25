"""Python ctypes wrapper for C++20 OmniSuffix-2026 (runtime/omni_suffix.{h,cc}).

Zero-weight (< 32 MiB bounded CPU RAM, < 30 us/step) 100% bit-exact successor to
#878 SuffixDecoding for NVMe-MoE (NemoChonk-Nano-95B on flowz13).
"""

from __future__ import annotations

import ctypes
import subprocess
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

from engine.suffix_spec import (
    ExactRng,
    VerifyOutcome,
    compute_target_probs,
    verify_greedy_exact,
    verify_stochastic_leviathan,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OMNI_SO = REPO_ROOT / "runtime" / "build" / "libnc16_omni_suffix.so"
MAX_OMNI_DRAFT_LEN = 32
MAX_OMNI_HORIZON_LEN = 8

_LIB_CACHE: Optional[ctypes.CDLL] = None


class OmniDraftSource(IntEnum):
    NONE = 0
    EXACT_SESSION_SAM = 1
    EXACT_CORPUS_SAM = 2
    RENAME_CANONICAL_SAM = 3
    PPM_RECAP = 4


def ensure_omni_lib(so_path: Path = DEFAULT_OMNI_SO) -> ctypes.CDLL:
    global _LIB_CACHE
    if _LIB_CACHE is not None and so_path == DEFAULT_OMNI_SO:
        return _LIB_CACHE
    if not so_path.is_file():
        subprocess.check_call(
            ["make", "-f", "runtime/Makefile.omni_suffix", "all"],
            cwd=str(REPO_ROOT),
        )
    lib = ctypes.CDLL(str(so_path))
    _bind_omni_abi(lib)
    if so_path == DEFAULT_OMNI_SO:
        _LIB_CACHE = lib
    return lib


def _bind_omni_abi(lib: ctypes.CDLL) -> None:
    u32 = ctypes.c_uint32
    u64 = ctypes.c_uint64
    u8 = ctypes.c_uint8
    i32 = ctypes.c_int32
    f32 = ctypes.c_float
    f64 = ctypes.c_double
    vp = ctypes.c_void_p

    lib.nc16_omni_create.argtypes = [
        u32, u32, u32, f64, f64, f64, u64,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, u32,
    ]
    lib.nc16_omni_create.restype = vp
    lib.nc16_omni_destroy.argtypes = [vp]
    lib.nc16_omni_destroy.restype = None
    lib.nc16_omni_reset.argtypes = [vp, ctypes.c_int, ctypes.c_int]
    lib.nc16_omni_reset.restype = None
    lib.nc16_omni_set_enabled.argtypes = [vp, ctypes.c_int]
    lib.nc16_omni_set_enabled.restype = None
    lib.nc16_omni_set_breakeven_curve.argtypes = [
        vp, ctypes.POINTER(u32), ctypes.POINTER(f64), ctypes.POINTER(f64),
        ctypes.POINTER(f64), u32,
    ]
    lib.nc16_omni_set_breakeven_curve.restype = None
    lib.nc16_omni_alpha_star_e2e.argtypes = [vp, u32]
    lib.nc16_omni_alpha_star_e2e.restype = f64
    lib.nc16_omni_m_cold_mib.argtypes = [vp, u32]
    lib.nc16_omni_m_cold_mib.restype = f64
    lib.nc16_omni_step_time_ms.argtypes = [vp, u32]
    lib.nc16_omni_step_time_ms.restype = f64

    lib.nc16_omni_add_corpus.argtypes = [vp, ctypes.POINTER(i32), u32]
    lib.nc16_omni_add_corpus.restype = u64
    lib.nc16_omni_append_session.argtypes = [vp, ctypes.POINTER(i32), u32, ctypes.c_int]
    lib.nc16_omni_append_session.restype = None
    lib.nc16_omni_observe_topk.argtypes = [
        vp, ctypes.POINTER(i32), u32, ctypes.POINTER(i32), ctypes.POINTER(f32), u32,
    ]
    lib.nc16_omni_observe_topk.restype = None

    lib.nc16_omni_propose.argtypes = [
        vp, ctypes.POINTER(i32), ctypes.POINTER(f32), ctypes.POINTER(f32),
        ctypes.POINTER(i32), ctypes.POINTER(u32), ctypes.POINTER(u32),
        ctypes.POINTER(u8), ctypes.POINTER(f64), ctypes.POINTER(f64),
    ]
    lib.nc16_omni_propose.restype = u32

    lib.nc16_omni_mid_layer_truncate.argtypes = [
        vp, u32, u32, u32, ctypes.POINTER(f32), ctypes.POINTER(u32), ctypes.POINTER(f64),
    ]
    lib.nc16_omni_mid_layer_truncate.restype = u32

    lib.nc16_omni_observe.argtypes = [vp, u8, u32, u32, u32, u32]
    lib.nc16_omni_observe.restype = None

    lib.nc16_omni_observe_routing.argtypes = [vp, i32, u32, ctypes.POINTER(i32), u32]
    lib.nc16_omni_observe_routing.restype = None
    lib.nc16_omni_predict_horizon_cold.argtypes = [
        vp, ctypes.POINTER(i32), u32, u32, ctypes.POINTER(u8), ctypes.POINTER(i32), u32,
    ]
    lib.nc16_omni_predict_horizon_cold.restype = u32

    lib.nc16_omni_stats.argtypes = [vp] + [ctypes.POINTER(u64)] * 16
    lib.nc16_omni_stats.restype = None


@dataclass
class OmniSpecConfig:
    max_draft_len: int = 16
    min_sam_match_len: int = 4
    max_ppm_rollout: int = 4
    adaptive_mult: float = 2.0
    breakeven_margin: float = 1.025
    ppm_min_prob: float = 0.62
    max_memory_bytes: int = 32 * 1024 * 1024
    enable_speculation: bool = True
    enable_ppm_recap: bool = True
    enable_rename_bijection: bool = True
    enable_hopt_prefetch: bool = True
    use_repo_curve: bool = False
    cache_slots: int = 3650


@dataclass
class OmniProposal:
    draft_len: int
    match_len: int
    source: OmniDraftSource
    expected_alpha: float
    alpha_star_e2e: float
    tokens: List[int]
    step_probs: List[float]
    path_probs: List[float]
    horizon_tokens: List[int]


@dataclass
class OmniEngineStats:
    total_propose_calls: int
    spec_active_steps: int
    k1_fallback_steps: int
    source_counts: Tuple[int, int, int, int, int]
    total_drafted_tokens: int
    total_accepted_draft_tokens: int
    total_emitted_tokens: int
    total_verify_steps: int
    confirmed_renames: int
    cascade_cooldowns: int
    mid_layer_truncations: int
    memory_bytes: int
    session_tokens: int
    corpus_tokens: int
    sam_states: int
    compactions: int

    @property
    def memory_mib(self) -> float:
        return self.memory_bytes / (1024.0 * 1024.0)

    @property
    def draft_accept_rate(self) -> float:
        return (
            self.total_accepted_draft_tokens / float(self.total_drafted_tokens)
            if self.total_drafted_tokens > 0
            else 0.0
        )


class OmniSuffixSpecEngine:
    def __init__(self, cfg: Optional[OmniSpecConfig] = None):
        self.cfg = cfg or OmniSpecConfig()
        self._lib = ensure_omni_lib()
        self._handle = self._lib.nc16_omni_create(
            self.cfg.max_draft_len,
            self.cfg.min_sam_match_len,
            self.cfg.max_ppm_rollout,
            self.cfg.adaptive_mult,
            self.cfg.breakeven_margin,
            self.cfg.ppm_min_prob,
            self.cfg.max_memory_bytes,
            int(self.cfg.enable_speculation),
            int(self.cfg.enable_ppm_recap),
            int(self.cfg.enable_rename_bijection),
            int(self.cfg.enable_hopt_prefetch),
            int(self.cfg.use_repo_curve),
            self.cfg.cache_slots,
        )
        if not self._handle:
            raise RuntimeError("nc16_omni_create returned nullptr")
        self._out_toks = (ctypes.c_int32 * MAX_OMNI_DRAFT_LEN)()
        self._out_sp = (ctypes.c_float * MAX_OMNI_DRAFT_LEN)()
        self._out_pp = (ctypes.c_float * MAX_OMNI_DRAFT_LEN)()
        self._out_ht = (ctypes.c_int32 * MAX_OMNI_HORIZON_LEN)()

    def __enter__(self) -> "OmniSuffixSpecEngine":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.nc16_omni_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def reset(self, clear_corpus: bool = False, clear_persistent_recap: bool = False) -> None:
        self._lib.nc16_omni_reset(
            self._handle, int(clear_corpus), int(clear_persistent_recap)
        )

    def set_enabled(self, enabled: bool) -> None:
        self._lib.nc16_omni_set_enabled(self._handle, int(enabled))

    def alpha_star_e2e(self, k_total: int) -> float:
        return float(self._lib.nc16_omni_alpha_star_e2e(self._handle, int(k_total)))

    def m_cold_mib(self, k_total: int) -> float:
        return float(self._lib.nc16_omni_m_cold_mib(self._handle, int(k_total)))

    def step_time_ms(self, k_total: int) -> float:
        return float(self._lib.nc16_omni_step_time_ms(self._handle, int(k_total)))

    def add_corpus(self, tokens: Sequence[int]) -> int:
        arr = np.ascontiguousarray(tokens, dtype=np.int32)
        if arr.size == 0:
            return 0
        return int(
            self._lib.nc16_omni_add_corpus(
                self._handle, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), arr.size
            )
        )

    def append_session(self, tokens: Sequence[int], is_prompt: bool = False) -> None:
        arr = np.ascontiguousarray(tokens, dtype=np.int32)
        if arr.size == 0:
            return
        self._lib.nc16_omni_append_session(
            self._handle,
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            arr.size,
            int(is_prompt),
        )

    def observe_topk(
        self, context: Sequence[int], topk_tokens: Sequence[int], topk_probs: Sequence[float]
    ) -> None:
        c_arr = np.ascontiguousarray(context, dtype=np.int32)
        t_arr = np.ascontiguousarray(topk_tokens, dtype=np.int32)
        p_arr = np.ascontiguousarray(topk_probs, dtype=np.float32)
        if c_arr.size == 0 or t_arr.size == 0:
            return
        self._lib.nc16_omni_observe_topk(
            self._handle,
            c_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            c_arr.size,
            t_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            p_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            min(t_arr.size, p_arr.size),
        )

    def propose(self) -> OmniProposal:
        hlen = ctypes.c_uint32(0)
        mlen = ctypes.c_uint32(0)
        src = ctypes.c_uint8(0)
        exp_a = ctypes.c_double(1.0)
        astar = ctypes.c_double(1.0)
        dlen = int(
            self._lib.nc16_omni_propose(
                self._handle,
                self._out_toks,
                self._out_sp,
                self._out_pp,
                self._out_ht,
                ctypes.byref(hlen),
                ctypes.byref(mlen),
                ctypes.byref(src),
                ctypes.byref(exp_a),
                ctypes.byref(astar),
            )
        )
        return OmniProposal(
            draft_len=dlen,
            match_len=int(mlen.value),
            source=OmniDraftSource(int(src.value)),
            expected_alpha=float(exp_a.value),
            alpha_star_e2e=float(astar.value),
            tokens=[int(self._out_toks[i]) for i in range(dlen)],
            step_probs=[float(self._out_sp[i]) for i in range(dlen)],
            path_probs=[float(self._out_pp[i]) for i in range(dlen)],
            horizon_tokens=[int(self._out_ht[i]) for i in range(int(hlen.value))],
        )

    def mid_layer_truncate(
        self,
        layer_idx: int,
        n_layers: int,
        k_cur: int,
        path_probs: np.ndarray,
        marginal_cold_misses: np.ndarray,
        cum_cold_slabs: np.ndarray,
    ) -> int:
        pp = np.ascontiguousarray(path_probs, dtype=np.float32)
        dm = np.ascontiguousarray(marginal_cold_misses, dtype=np.uint32)
        return int(
            self._lib.nc16_omni_mid_layer_truncate(
                self._handle,
                int(layer_idx),
                int(n_layers),
                int(k_cur),
                pp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                dm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                cum_cold_slabs.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
        )

    def observe(
        self,
        source: OmniDraftSource,
        match_len: int,
        drafted_len: int,
        accepted_draft_len: int,
        emitted_len: int,
    ) -> None:
        self._lib.nc16_omni_observe(
            self._handle,
            int(source),
            int(match_len),
            int(drafted_len),
            int(accepted_draft_len),
            int(emitted_len),
        )

    def observe_routing(self, tok_id: int, layer_idx: int, active_experts: Sequence[int]) -> None:
        arr = np.ascontiguousarray(active_experts, dtype=np.int32)
        self._lib.nc16_omni_observe_routing(
            self._handle,
            int(tok_id),
            int(layer_idx),
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            arr.size,
        )

    def predict_horizon_cold(
        self,
        horizon_tokens: Sequence[int],
        layer_idx: int,
        resident_mask: Optional[np.ndarray] = None,
        max_out: int = 8,
    ) -> List[int]:
        ht = np.ascontiguousarray(horizon_tokens, dtype=np.int32)
        if ht.size == 0:
            return []
        out_buf = (ctypes.c_int32 * max_out)()
        rm_ptr = None
        if resident_mask is not None:
            rm = np.ascontiguousarray(resident_mask, dtype=np.uint8)
            rm_ptr = rm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        n = int(
            self._lib.nc16_omni_predict_horizon_cold(
                self._handle,
                ht.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ht.size,
                int(layer_idx),
                rm_ptr,
                out_buf,
                int(max_out),
            )
        )
        return [int(out_buf[i]) for i in range(n)]

    def stats(self) -> OmniEngineStats:
        u64 = ctypes.c_uint64
        v = [u64(0) for _ in range(15)]
        src5 = (u64 * 5)()
        self._lib.nc16_omni_stats(
            self._handle,
            ctypes.byref(v[0]),
            ctypes.byref(v[1]),
            ctypes.byref(v[2]),
            src5,
            ctypes.byref(v[3]),
            ctypes.byref(v[4]),
            ctypes.byref(v[5]),
            ctypes.byref(v[6]),
            ctypes.byref(v[7]),
            ctypes.byref(v[8]),
            ctypes.byref(v[9]),
            ctypes.byref(v[10]),
            ctypes.byref(v[11]),
            ctypes.byref(v[12]),
            ctypes.byref(v[13]),
            ctypes.byref(v[14]),
        )
        return OmniEngineStats(
            total_propose_calls=int(v[0].value),
            spec_active_steps=int(v[1].value),
            k1_fallback_steps=int(v[2].value),
            source_counts=tuple(int(src5[i]) for i in range(5)),
            total_drafted_tokens=int(v[3].value),
            total_accepted_draft_tokens=int(v[4].value),
            total_emitted_tokens=int(v[5].value),
            total_verify_steps=int(v[6].value),
            confirmed_renames=int(v[7].value),
            cascade_cooldowns=int(v[8].value),
            mid_layer_truncations=int(v[9].value),
            memory_bytes=int(v[10].value),
            session_tokens=int(v[11].value),
            corpus_tokens=int(v[12].value),
            sam_states=int(v[13].value),
            compactions=int(v[14].value),
        )


__all__ = [
    "ExactRng",
    "OmniDraftSource",
    "OmniEngineStats",
    "OmniProposal",
    "OmniSpecConfig",
    "OmniSuffixSpecEngine",
    "VerifyOutcome",
    "compute_target_probs",
    "ensure_omni_lib",
    "verify_greedy_exact",
    "verify_stochastic_leviathan",
]
