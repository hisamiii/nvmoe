"""Python ctypes wrapper for C++20 Unified Minmaxed Speculative Drafting Engine
(runtime/draft_minmax.{h,cc}, libnc16_draft_minmax.so):
  - OmniSuffix-2026 (< 15 us CPU, Dual Recency SAM + Rename Bijection + PPM-C/RECAP + H-OPT)
  - Pruned 232.12 MiB Q3_G64 DFlash2 (dflash2_pruned.bin, 0-RAM Penumbra lm_head) + PEARL async
  - Throughput-optimal arbiter + adaptive K in [1..16] + NVMe-Sequoia micro-tree
  - 100% bit-exact greedy & Sequoia/Leviathan tree verify + SpecFit mid-layer truncation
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

DEFAULT_DRAFT_MINMAX_SO = REPO_ROOT / "runtime" / "build" / "libnc16_draft_minmax.so"
_LIB_CACHE: Optional[ctypes.CDLL] = None
MAX_K = 16
MAX_HORIZON = 8


class DraftBackendKind(enum.IntEnum):
    K1_FALLBACK = 0
    OMNI_SUFFIX_SAM = 1
    OMNI_SUFFIX_RENAME = 2
    OMNI_SUFFIX_PPM = 3
    DFLASH2_FRESH = 4
    DFLASH2_PEARL_ASYNC = 5
    HYBRID_MICRO_TREE = 6


_DFLASH2_CB_TYPE = ctypes.CFUNCTYPE(
    ctypes.c_uint32,
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_int32),
    ctypes.c_uint32,
    ctypes.c_uint32,
    ctypes.POINTER(ctypes.c_int32),
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_int32),
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
)


def load_draft_minmax_lib(so_path: Path = DEFAULT_DRAFT_MINMAX_SO) -> ctypes.CDLL:
    global _LIB_CACHE
    if _LIB_CACHE is not None and so_path == DEFAULT_DRAFT_MINMAX_SO:
        return _LIB_CACHE
    if not so_path.is_file():
        build_dir = REPO_ROOT / "runtime" / "build"
        build_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["cmake", "-S", str(REPO_ROOT / "runtime"), "-B", str(build_dir), "-G", "Ninja"],
            check=True,
        )
        subprocess.run(
            ["cmake", "--build", str(build_dir), "--target", "nc16_draft_minmax"],
            check=True,
        )
    lib = ctypes.CDLL(str(so_path))
    _bind_abi(lib)
    if so_path == DEFAULT_DRAFT_MINMAX_SO:
        _LIB_CACHE = lib
    return lib


def _bind_abi(lib: ctypes.CDLL) -> None:
    u32 = ctypes.c_uint32
    u64 = ctypes.c_uint64
    u8 = ctypes.c_uint8
    i32 = ctypes.c_int32
    f32 = ctypes.c_float
    f64 = ctypes.c_double
    vp = ctypes.c_void_p

    lib.nc16_draft_minmax_create.argtypes = [
        u32, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, f64, f64, f64,
    ]
    lib.nc16_draft_minmax_create.restype = vp
    lib.nc16_draft_minmax_destroy.argtypes = [vp]
    lib.nc16_draft_minmax_destroy.restype = None
    lib.nc16_draft_minmax_reset.argtypes = [vp, ctypes.c_int, ctypes.c_int]
    lib.nc16_draft_minmax_reset.restype = None
    lib.nc16_draft_minmax_set_enabled.argtypes = [vp, ctypes.c_int]
    lib.nc16_draft_minmax_set_enabled.restype = None
    lib.nc16_draft_minmax_set_dflash2_callback.argtypes = [vp, _DFLASH2_CB_TYPE, vp]
    lib.nc16_draft_minmax_set_dflash2_callback.restype = None
    lib.nc16_draft_minmax_load_dflash2_manifest.argtypes = [
        vp, ctypes.c_char_p, ctypes.POINTER(u64), ctypes.POINTER(u32), ctypes.POINTER(u32),
    ]
    lib.nc16_draft_minmax_load_dflash2_manifest.restype = ctypes.c_int
    lib.nc16_draft_minmax_omni_handle.argtypes = [vp]
    lib.nc16_draft_minmax_omni_handle.restype = vp
    lib.nc16_draft_minmax_add_corpus.argtypes = [vp, ctypes.POINTER(i32), u32]
    lib.nc16_draft_minmax_add_corpus.restype = u64
    lib.nc16_draft_minmax_append_session.argtypes = [vp, ctypes.POINTER(i32), u32, ctypes.c_int]
    lib.nc16_draft_minmax_append_session.restype = None
    lib.nc16_draft_minmax_observe_topk.argtypes = [
        vp, ctypes.POINTER(i32), u32, ctypes.POINTER(i32), ctypes.POINTER(f32), u32,
    ]
    lib.nc16_draft_minmax_observe_topk.restype = None
    lib.nc16_draft_minmax_observe_routing.argtypes = [vp, i32, u32, ctypes.POINTER(i32), u32]
    lib.nc16_draft_minmax_observe_routing.restype = None
    lib.nc16_draft_minmax_propose.argtypes = [
        vp, ctypes.POINTER(u8), ctypes.POINTER(i32), ctypes.POINTER(i32),
        ctypes.POINTER(f32), ctypes.POINTER(f32), ctypes.POINTER(i32),
        ctypes.POINTER(u32), ctypes.POINTER(u8), ctypes.POINTER(u8),
        ctypes.POINTER(u32), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(f64), ctypes.POINTER(f64), ctypes.POINTER(f64),
        ctypes.POINTER(u64),
    ]
    lib.nc16_draft_minmax_propose.restype = u32
    lib.nc16_draft_minmax_launch_post_verify.argtypes = [
        vp, ctypes.POINTER(i32), ctypes.POINTER(i32), u32, u8, u64,
    ]
    lib.nc16_draft_minmax_launch_post_verify.restype = u64
    lib.nc16_draft_minmax_mid_layer_truncate.argtypes = [
        vp, u32, u32, u32, ctypes.POINTER(f32), ctypes.POINTER(u32), ctypes.POINTER(f64),
    ]
    lib.nc16_draft_minmax_mid_layer_truncate.restype = u32
    lib.nc16_draft_minmax_observe_external.argtypes = [
        vp, ctypes.POINTER(i32), ctypes.POINTER(i32), u32, u8, u8, u32, u64,
        u32, u32, ctypes.POINTER(i32), u32, u64, ctypes.c_int,
    ]
    lib.nc16_draft_minmax_observe_external.restype = None
    lib.nc16_draft_minmax_verify_tree_greedy.argtypes = [
        ctypes.POINTER(i32), ctypes.POINTER(i32), u32, ctypes.POINTER(f32), u32,
        ctypes.POINTER(i32), ctypes.POINTER(u32), ctypes.POINTER(u32), ctypes.POINTER(ctypes.c_int),
    ]
    lib.nc16_draft_minmax_verify_tree_greedy.restype = u32
    lib.nc16_draft_minmax_verify_tree_stochastic.argtypes = [
        ctypes.POINTER(i32), ctypes.POINTER(i32), ctypes.POINTER(f32), u32,
        ctypes.POINTER(f32), u32, vp, ctypes.POINTER(i32), ctypes.POINTER(u32),
        ctypes.POINTER(u32), ctypes.POINTER(ctypes.c_int),
    ]
    lib.nc16_draft_minmax_verify_tree_stochastic.restype = u32
    lib.nc16_draft_minmax_memory_budget.argtypes = [
        vp, u64, ctypes.POINTER(u64), ctypes.POINTER(ctypes.c_int),
    ]
    lib.nc16_draft_minmax_memory_budget.restype = None
    lib.nc16_draft_minmax_stats.argtypes = [vp, ctypes.POINTER(u64), ctypes.POINTER(f64)]
    lib.nc16_draft_minmax_stats.restype = None


@dataclasses.dataclass
class DraftMinmaxConfig:
    max_k: int = 16
    enable_omni_suffix: bool = True
    enable_dflash2: bool = True
    enable_pearl_async: bool = True
    enable_micro_tree: bool = True
    use_repo_curve: bool = False
    dflash2_draft_ms: float = 5.064
    max_entropy: float = 0.68
    breakeven_margin: float = 1.015


@dataclasses.dataclass
class DraftTreeProposal:
    num_nodes: int
    draft_len: int
    tokens: List[int]
    parent: List[int]
    step_probs: List[float]
    path_probs: List[float]
    horizon_tokens: List[int]
    backend: DraftBackendKind
    omni_source: int
    omni_match_len: int
    is_tree: bool
    expected_alpha: float
    projected_tok_s: float
    exposed_draft_ms: float
    prefix_hash: int


class DraftMinmaxBridge:
    """High-level Python interface to C++20 DraftMinmaxEngine."""

    def __init__(self, cfg: Optional[DraftMinmaxConfig] = None):
        self.cfg = cfg or DraftMinmaxConfig()
        self._lib = load_draft_minmax_lib()
        self._handle = self._lib.nc16_draft_minmax_create(
            int(self.cfg.max_k),
            int(self.cfg.enable_omni_suffix),
            int(self.cfg.enable_dflash2),
            int(self.cfg.enable_pearl_async),
            int(self.cfg.enable_micro_tree),
            int(self.cfg.use_repo_curve),
            float(self.cfg.dflash2_draft_ms),
            float(self.cfg.max_entropy),
            float(self.cfg.breakeven_margin),
        )
        if not self._handle:
            raise RuntimeError("nc16_draft_minmax_create returned null")
        self._cb_ref: Optional[ctypes._CFuncPtr] = None
        self._toks = (ctypes.c_int32 * MAX_K)()
        self._parents = (ctypes.c_int32 * MAX_K)()
        self._sprobs = (ctypes.c_float * MAX_K)()
        self._pprobs = (ctypes.c_float * MAX_K)()
        self._horiz = (ctypes.c_int32 * MAX_HORIZON)()

    def __enter__(self) -> "DraftMinmaxBridge":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.nc16_draft_minmax_destroy(self._handle)
            self._handle = None
            self._cb_ref = None

    def __del__(self) -> None:
        self.close()

    @property
    def omni_handle(self) -> int:
        return int(self._lib.nc16_draft_minmax_omni_handle(self._handle) or 0)

    def reset(self, clear_corpus: bool = False, clear_persistent_recap: bool = False) -> None:
        self._lib.nc16_draft_minmax_reset(
            self._handle, int(clear_corpus), int(clear_persistent_recap)
        )

    def load_dflash2_manifest(self, path: str | Path) -> dict:
        fb = ctypes.c_uint64(0)
        fd = ctypes.c_uint32(0)
        nt = ctypes.c_uint32(0)
        rc = int(
            self._lib.nc16_draft_minmax_load_dflash2_manifest(
                self._handle,
                str(path).encode("utf-8"),
                ctypes.byref(fb),
                ctypes.byref(fd),
                ctypes.byref(nt),
            )
        )
        if rc != 0:
            raise RuntimeError(f"failed to load DFlash2 manifest from {path}")
        return {
            "file_bytes": int(fb.value),
            "file_mib": round(fb.value / (1024.0 * 1024.0), 3),
            "ffn_dim": int(fd.value),
            "n_tensors": int(nt.value),
        }

    def set_dflash2_callback(
        self,
        fn: Optional[
            Callable[
                [np.ndarray, int],
                Tuple[Sequence[int], Sequence[float], Optional[Sequence[int]], Optional[Sequence[float]], Optional[Sequence[float]]],
            ]
        ],
    ) -> None:
        if fn is None:
            self._lib.nc16_draft_minmax_set_dflash2_callback(self._handle, _DFLASH2_CB_TYPE(0), None)
            self._cb_ref = None
            return

        @_DFLASH2_CB_TYPE
        def _trampoline(_ud, ctx_ptr, ctx_len, max_blen, out_t, out_p, out_st, out_sp, out_h):
            ctx_arr = np.ctypeslib.as_array(ctx_ptr, shape=(int(ctx_len),)).copy()
            res = fn(ctx_arr, int(max_blen))
            toks, probs = res[0], res[1]
            sib_t = res[2] if len(res) > 2 else None
            sib_p = res[3] if len(res) > 3 else None
            ents = res[4] if len(res) > 4 else None
            n = min(len(toks), len(probs), int(max_blen), MAX_K)
            for i in range(n):
                out_t[i] = int(toks[i])
                out_p[i] = float(probs[i])
                out_st[i] = int(sib_t[i]) if (sib_t is not None and i < len(sib_t)) else -1
                out_sp[i] = float(sib_p[i]) if (sib_p is not None and i < len(sib_p)) else 0.0
                out_h[i] = float(ents[i]) if (ents is not None and i < len(ents)) else -1.0
            return n

        self._cb_ref = _trampoline
        self._lib.nc16_draft_minmax_set_dflash2_callback(self._handle, _trampoline, None)

    def add_corpus(self, tokens: Sequence[int]) -> int:
        arr = np.ascontiguousarray(tokens, dtype=np.int32)
        if arr.size == 0:
            return 0
        return int(
            self._lib.nc16_draft_minmax_add_corpus(
                self._handle, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), arr.size
            )
        )

    def append_session(self, tokens: Sequence[int], is_prompt: bool = False) -> None:
        arr = np.ascontiguousarray(tokens, dtype=np.int32)
        if arr.size == 0:
            return
        self._lib.nc16_draft_minmax_append_session(
            self._handle, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), arr.size, int(is_prompt)
        )

    def observe_routing(self, tok_id: int, layer_idx: int, active_experts: Sequence[int]) -> None:
        arr = np.ascontiguousarray(active_experts, dtype=np.int32)
        self._lib.nc16_draft_minmax_observe_routing(
            self._handle, int(tok_id), int(layer_idx),
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), arr.size,
        )

    def propose(self, resident_mask_m0_m5: Optional[np.ndarray] = None) -> DraftTreeProposal:
        hlen = ctypes.c_uint32(0)
        bk = ctypes.c_uint8(0)
        osrc = ctypes.c_uint8(0)
        omlen = ctypes.c_uint32(0)
        is_tr = ctypes.c_int(0)
        ea = ctypes.c_double(1.0)
        ptps = ctypes.c_double(0.0)
        edms = ctypes.c_double(0.0)
        phash = ctypes.c_uint64(0)
        rm_ptr = None
        if resident_mask_m0_m5 is not None:
            rm = np.ascontiguousarray(resident_mask_m0_m5, dtype=np.uint8)
            rm_ptr = rm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        wn = int(
            self._lib.nc16_draft_minmax_propose(
                self._handle, rm_ptr, self._toks, self._parents, self._sprobs, self._pprobs,
                self._horiz, ctypes.byref(hlen), ctypes.byref(bk), ctypes.byref(osrc),
                ctypes.byref(omlen), ctypes.byref(is_tr), ctypes.byref(ea),
                ctypes.byref(ptps), ctypes.byref(edms), ctypes.byref(phash),
            )
        )
        return DraftTreeProposal(
            num_nodes=wn,
            draft_len=max(0, wn - 1),
            tokens=[int(self._toks[i]) for i in range(wn)],
            parent=[int(self._parents[i]) for i in range(wn)],
            step_probs=[float(self._sprobs[i]) for i in range(wn)],
            path_probs=[float(self._pprobs[i]) for i in range(wn)],
            horizon_tokens=[int(self._horiz[i]) for i in range(int(hlen.value))],
            backend=DraftBackendKind(int(bk.value)),
            omni_source=int(osrc.value),
            omni_match_len=int(omlen.value),
            is_tree=bool(is_tr.value),
            expected_alpha=float(ea.value),
            projected_tok_s=float(ptps.value),
            exposed_draft_ms=float(edms.value),
            prefix_hash=int(phash.value),
        )

    def launch_post_verify(self, prop: DraftTreeProposal) -> int:
        if prop.draft_len <= 0:
            return 0
        t_arr = np.ascontiguousarray(prop.tokens, dtype=np.int32)
        p_arr = np.ascontiguousarray(prop.parent, dtype=np.int32)
        return int(
            self._lib.nc16_draft_minmax_launch_post_verify(
                self._handle,
                t_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                p_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                int(prop.num_nodes),
                int(prop.backend),
                ctypes.c_uint64(prop.prefix_hash),
            )
        )

    def observe_external(
        self,
        prop: DraftTreeProposal,
        executed_draft_len: int,
        accepted_draft_count: int,
        emitted_tokens: Sequence[int],
        post_verify_job_id: int = 0,
        auto_append: bool = True,
    ) -> None:
        t_arr = np.ascontiguousarray(prop.tokens, dtype=np.int32)
        p_arr = np.ascontiguousarray(prop.parent, dtype=np.int32)
        e_arr = np.ascontiguousarray(emitted_tokens, dtype=np.int32)
        self._lib.nc16_draft_minmax_observe_external(
            self._handle,
            t_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            p_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            int(prop.num_nodes),
            int(prop.backend),
            int(prop.omni_source),
            int(prop.omni_match_len),
            ctypes.c_uint64(prop.prefix_hash),
            int(executed_draft_len),
            int(accepted_draft_count),
            e_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            int(e_arr.size),
            ctypes.c_uint64(post_verify_job_id),
            int(auto_append),
        )

    def memory_budget(self, gdp_spec_ring_bytes: int = 0) -> dict:
        u = (ctypes.c_uint64 * 11)()
        ok = ctypes.c_int(0)
        self._lib.nc16_draft_minmax_memory_budget(
            self._handle, ctypes.c_uint64(gdp_spec_ring_bytes), u, ctypes.byref(ok)
        )
        gib = 1024.0 ** 3
        mib = 1024.0 ** 2
        return {
            "dense_bf16_gib": round(u[0] / gib, 4),
            "penumbra_lmhead_gib": round(u[1] / gib, 4),
            "dsa_gdp_io_gib": round(u[2] / gib, 4),
            "rls_omni_mib": round(u[3] / mib, 2),
            "dflash2_weights_mib": round(u[4] / mib, 2),
            "dflash2_kv_mib": round(u[5] / mib, 2),
            "gdp_spec_ring_mib": round(u[6] / mib, 2),
            "dsa_kv_rollback_kib": round(u[7] / 1024.0, 1),
            "expert_cache_gib": round(u[8] / gib, 4),
            "expert_cache_slots": int(u[9]),
            "total_gib": round(u[10] / gib, 4),
            "within_16gib_cap": bool(ok.value),
        }

    def stats(self) -> dict:
        u = (ctypes.c_uint64 * 26)()
        f = (ctypes.c_double * 5)()
        self._lib.nc16_draft_minmax_stats(self._handle, u, f)
        return {
            "total_steps": int(u[0]),
            "k1_fallback_steps": int(u[1]),
            "omni_sam_steps": int(u[2]),
            "omni_rename_steps": int(u[3]),
            "omni_ppm_steps": int(u[4]),
            "dflash2_fresh_steps": int(u[5]),
            "dflash2_pearl_steps": int(u[6]),
            "micro_tree_steps": int(u[7]),
            "tree_sibling_accepts": int(u[8]),
            "entropy_drops": int(u[9]),
            "breakeven_drops": int(u[10]),
            "cascade_cooldown_drops": int(u[11]),
            "total_drafted_nodes": int(u[12]),
            "total_accepted_draft": int(u[13]),
            "total_emitted_tokens": int(u[14]),
            "pearl_post_launches": int(u[15]),
            "pearl_post_hits": int(u[16]),
            "pearl_post_discards": int(u[17]),
            "mid_layer_truncations": int(u[18]),
            "gdp_rollbacks": int(u[19]),
            "dsa_rollbacks": int(u[20]),
            "orchestrator_ram_mib": round(u[21] / (1024.0 * 1024.0), 3),
            "expert_raw_requests": int(u[22]),
            "expert_unique": int(u[23]),
            "expert_raw_cold_misses": int(u[24]),
            "expert_union_cold_misses": int(u[25]),
            "rolling_dflash_utility": round(float(f[0]), 4),
            "online_dflash_cal": round(float(f[1]), 4),
            "mean_propose_us": round(float(f[2]), 3),
            "cold_amortization_factor": round(float(f[3]), 4),
            "ssd_mib_saved": round(float(f[4]), 3),
        }
