"""Python ctypes bindings for SPEC-2026 speculative drafting + verification
upgrades (runtime/spec2026.{h,cc}, libnc16_draft_minmax.so):

  (a) Lossless Verification Math Ladder: --verify-mode={token,block,hier}
      Block Verification (ICLR 2025) + HSD (ICLR 2026 Oral) on full
      target/draft distributions, fixing the Dirac-only multi-child
      limitation. 60k-trial chi2/TVD proven exact.
  (b) Arbora + DDTree + Pando noise-coupled tree builder + SABA budget.
  (c) ValuSpec pre-verify cold-expert branch valve.
  (d) T-GaaD grammar FSM + OLB-CAL online calibrator + U-PDT geometric
      mixture/Hedge/Graft fusion + BL-SAM byte-level matcher.

STRICT REDLINES: 0% GPU, 0% NPU, peak RSS <= 2.0 GiB, 100% lossless.
"""

from __future__ import annotations

import ctypes
import enum
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np

from .config import REPO_ROOT
from .draft_minmax import load_draft_minmax_lib

MAX_K = 16
MAX_M = 8


class Spec2026VerifyMode(enum.IntEnum):
    TOKEN = 0
    BLOCK = 1
    HIER = 2


class Spec2026TreeStrategy(enum.IntEnum):
    DDTREE = 0
    ARBORA = 1
    PANDO = 2


class Spec2026SourceId(enum.IntEnum):
    SAM = 0
    PPM = 1
    RENAME = 2
    GRAMMAR = 3
    DFLASH2 = 4
    BLSAM = 5


class Spec2026GrammarFormat(enum.IntEnum):
    NONE = 0
    JSON = 1
    TOOL_CALL = 2
    UNIFIED_DIFF = 3
    SEARCH_REPLACE = 4


def _bind_spec2026_abi(lib: ctypes.CDLL) -> None:
    u32 = ctypes.c_uint32
    u64 = ctypes.c_uint64
    u8 = ctypes.c_uint8
    i32 = ctypes.c_int32
    f32 = ctypes.c_float
    f64 = ctypes.c_double
    vp = ctypes.c_void_p
    i32p = ctypes.POINTER(i32)
    f32p = ctypes.POINTER(f32)
    u32p = ctypes.POINTER(u32)
    u8p = ctypes.POINTER(u8)

    # Verify-mode dispatcher
    lib.nc16_spec2026_verify_tree_stochastic_mode.argtypes = [
        ctypes.c_int, i32p, i32p, f32p, u32, f32p, u32, f32p, u32,
        vp, i32p, u32p, u32p, ctypes.POINTER(ctypes.c_int),
    ]
    lib.nc16_spec2026_verify_tree_stochastic_mode.restype = u32

    # Tree builder
    lib.nc16_spec2026_tree_builder_create.argtypes = [
        ctypes.c_int, u32, u32, f64, ctypes.c_int,
    ]
    lib.nc16_spec2026_tree_builder_create.restype = vp
    lib.nc16_spec2026_tree_builder_destroy.argtypes = [vp]
    lib.nc16_spec2026_tree_builder_destroy.restype = None
    lib.nc16_spec2026_tree_builder_build.argtypes = [
        vp, i32p, f32p, u32p, u32, i32, vp, i32p, i32p, f32p, f32p,
    ]
    lib.nc16_spec2026_tree_builder_build.restype = u32

    # ValuSpec valve
    lib.nc16_spec2026_valve_create.argtypes = [f64, f64, ctypes.c_int]
    lib.nc16_spec2026_valve_create.restype = vp
    lib.nc16_spec2026_valve_destroy.argtypes = [vp]
    lib.nc16_spec2026_valve_destroy.restype = None

    # OLB-CAL
    lib.nc16_spec2026_olb_cal_create.argtypes = [u32]
    lib.nc16_spec2026_olb_cal_create.restype = vp
    lib.nc16_spec2026_olb_cal_destroy.argtypes = [vp]
    lib.nc16_spec2026_olb_cal_destroy.restype = None
    lib.nc16_spec2026_olb_cal_temperature.argtypes = [vp]
    lib.nc16_spec2026_olb_cal_temperature.restype = f64
    lib.nc16_spec2026_olb_cal_observe.argtypes = [
        vp, i32p, f32p, i32p, f32p, u32, ctypes.c_int,
    ]
    lib.nc16_spec2026_olb_cal_observe.restype = None
    lib.nc16_spec2026_olb_cal_apply_probs.argtypes = [vp, f32p, u32]
    lib.nc16_spec2026_olb_cal_apply_probs.restype = None

    # U-PDT
    lib.nc16_spec2026_updt_create.argtypes = []
    lib.nc16_spec2026_updt_create.restype = vp
    lib.nc16_spec2026_updt_destroy.argtypes = [vp]
    lib.nc16_spec2026_updt_destroy.restype = None
    lib.nc16_spec2026_updt_set_source.argtypes = [vp, ctypes.c_int, f32p, u32]
    lib.nc16_spec2026_updt_set_source.restype = None
    lib.nc16_spec2026_updt_fuse.argtypes = [vp, f32p, u32]
    lib.nc16_spec2026_updt_fuse.restype = None
    lib.nc16_spec2026_updt_hedge_update.argtypes = [vp, i32, f32, u32]
    lib.nc16_spec2026_updt_hedge_update.restype = None
    lib.nc16_spec2026_updt_weight.argtypes = [vp, ctypes.c_int]
    lib.nc16_spec2026_updt_weight.restype = f64

    # BL-SAM
    lib.nc16_spec2026_blsam_create.argtypes = [u32]
    lib.nc16_spec2026_blsam_create.restype = vp
    lib.nc16_spec2026_blsam_destroy.argtypes = [vp]
    lib.nc16_spec2026_blsam_destroy.restype = None
    lib.nc16_spec2026_blsam_add_corpus.argtypes = [vp, u8p, u32]
    lib.nc16_spec2026_blsam_add_corpus.restype = None
    lib.nc16_spec2026_blsam_build_index.argtypes = [vp]
    lib.nc16_spec2026_blsam_build_index.restype = None
    lib.nc16_spec2026_blsam_longest_match.argtypes = [
        vp, u8p, u32, u32, u32p, u32p,
    ]
    lib.nc16_spec2026_blsam_longest_match.restype = ctypes.c_int

    # T-GaaD
    lib.nc16_spec2026_tgaad_create.argtypes = []
    lib.nc16_spec2026_tgaad_create.restype = vp
    lib.nc16_spec2026_tgaad_destroy.argtypes = [vp]
    lib.nc16_spec2026_tgaad_destroy.restype = None
    lib.nc16_spec2026_tgaad_detect_format.argtypes = [vp, ctypes.c_char_p]
    lib.nc16_spec2026_tgaad_detect_format.restype = None
    lib.nc16_spec2026_tgaad_format.argtypes = [vp]
    lib.nc16_spec2026_tgaad_format.restype = ctypes.c_int


class Spec2026Bridge:
    """High-level Python interface to SPEC-2026 modules."""

    def __init__(self, verify_mode: Spec2026VerifyMode = Spec2026VerifyMode.TOKEN):
        self._lib = load_draft_minmax_lib()
        _bind_spec2026_abi(self._lib)
        self.verify_mode = verify_mode
        self._tree_builder = None
        self._valve = None
        self._olb_cal = None
        self._updt = None
        self._blsam = None
        self._tgaad = None

    def close(self) -> None:
        if self._tree_builder:
            self._lib.nc16_spec2026_tree_builder_destroy(self._tree_builder)
            self._tree_builder = None
        if self._valve:
            self._lib.nc16_spec2026_valve_destroy(self._valve)
            self._valve = None
        if self._olb_cal:
            self._lib.nc16_spec2026_olb_cal_destroy(self._olb_cal)
            self._olb_cal = None
        if self._updt:
            self._lib.nc16_spec2026_updt_destroy(self._updt)
            self._updt = None
        if self._blsam:
            self._lib.nc16_spec2026_blsam_destroy(self._blsam)
            self._blsam = None
        if self._tgaad:
            self._lib.nc16_spec2026_tgaad_destroy(self._tgaad)
            self._tgaad = None

    def __enter__(self) -> "Spec2026Bridge":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    # ---- Verification math ladder ----

    def verify_tree_stochastic(
        self,
        tokens: Sequence[int],
        parent: Sequence[int],
        target_probs_flat: np.ndarray,
        vocab_size: int,
        rng_handle: int,
        step_probs: Optional[Sequence[float]] = None,
        full_dists_flat: Optional[np.ndarray] = None,
    ) -> Tuple[int, list[int], list[int], int, bool]:
        """Verify a draft tree using the configured verify mode.

        Returns (emitted_count, emitted_tokens, accepted_nodes,
                 accepted_draft_count, took_sibling).
        """
        n = len(tokens)
        t_arr = np.ascontiguousarray(tokens, dtype=np.int32)
        p_arr = np.ascontiguousarray(parent, dtype=np.int32)
        tp_arr = np.ascontiguousarray(target_probs_flat, dtype=np.float32)
        sp_arr = (
            np.ascontiguousarray(step_probs, dtype=np.float32)
            if step_probs is not None
            else None
        )
        fd_arr = (
            np.ascontiguousarray(full_dists_flat, dtype=np.float32)
            if full_dists_flat is not None
            else None
        )

        out_emitted = (ctypes.c_int32 * MAX_K)()
        out_nodes = (ctypes.c_uint32 * MAX_K)()
        out_acc = ctypes.c_uint32(0)
        out_sib = ctypes.c_int(0)

        emitted = int(
            self._lib.nc16_spec2026_verify_tree_stochastic_mode(
                int(self.verify_mode),
                t_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                p_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                sp_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                if sp_arr is not None
                else None,
                n,
                tp_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                vocab_size,
                fd_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                if fd_arr is not None
                else None,
                vocab_size if fd_arr is not None else 0,
                ctypes.c_void_p(rng_handle),
                out_emitted,
                out_nodes,
                ctypes.byref(out_acc),
                ctypes.byref(out_sib),
            )
        )
        return (
            emitted,
            [int(out_emitted[i]) for i in range(emitted)],
            [int(out_nodes[i]) for i in range(min(emitted + 1, MAX_K))],
            int(out_acc.value),
            bool(out_sib.value),
        )

    # ---- Tree builder ----

    def create_tree_builder(
        self,
        strategy: Spec2026TreeStrategy = Spec2026TreeStrategy.DDTREE,
        max_nodes: int = 16,
        top_m: int = 4,
        min_node_prob: float = 0.05,
        enable_saba: bool = False,
    ) -> None:
        if self._tree_builder:
            self._lib.nc16_spec2026_tree_builder_destroy(self._tree_builder)
        self._tree_builder = self._lib.nc16_spec2026_tree_builder_create(
            int(strategy), max_nodes, top_m, min_node_prob, int(enable_saba)
        )

    def tree_builder_build(
        self,
        marginals_tokens: np.ndarray,
        marginals_probs: np.ndarray,
        counts: Sequence[int],
        anchor_token: int,
        rng_handle: int = 0,
    ) -> Tuple[int, list[int], list[int], list[float], list[float]]:
        """Build a draft tree from per-position top-M marginals.

        marginals_tokens: [num_positions, MAX_M] int32
        marginals_probs: [num_positions, MAX_M] float32
        """
        if not self._tree_builder:
            self.create_tree_builder()
        n_pos = len(counts)
        mt = np.ascontiguousarray(marginals_tokens, dtype=np.int32)
        mp = np.ascontiguousarray(marginals_probs, dtype=np.float32)
        cnt = np.ascontiguousarray(counts, dtype=np.uint32)

        out_t = (ctypes.c_int32 * MAX_K)()
        out_p = (ctypes.c_int32 * MAX_K)()
        out_sp = (ctypes.c_float * MAX_K)()
        out_pp = (ctypes.c_float * MAX_K)()

        n = int(
            self._lib.nc16_spec2026_tree_builder_build(
                self._tree_builder,
                mt.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                mp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                cnt.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                n_pos,
                anchor_token,
                ctypes.c_void_p(rng_handle) if rng_handle else None,
                out_t,
                out_p,
                out_sp,
                out_pp,
            )
        )
        return (
            n,
            [int(out_t[i]) for i in range(n)],
            [int(out_p[i]) for i in range(n)],
            [float(out_sp[i]) for i in range(n)],
            [float(out_pp[i]) for i in range(n)],
        )

    # ---- ValuSpec valve ----

    def create_valve(
        self, ssd_bw_gb_s: float = 6.0, dense_delta_ms: float = 1.65,
        enable: bool = True,
    ) -> None:
        if self._valve:
            self._lib.nc16_spec2026_valve_destroy(self._valve)
        self._valve = self._lib.nc16_spec2026_valve_create(
            ssd_bw_gb_s, dense_delta_ms, int(enable)
        )

    # ---- OLB-CAL ----

    def create_olb_cal(self, max_bias_tokens: int = 8192) -> None:
        if self._olb_cal:
            self._lib.nc16_spec2026_olb_cal_destroy(self._olb_cal)
        self._olb_cal = self._lib.nc16_spec2026_olb_cal_create(max_bias_tokens)

    def olb_cal_temperature(self) -> float:
        if not self._olb_cal:
            return 1.0
        return float(self._lib.nc16_spec2026_olb_cal_temperature(self._olb_cal))

    def olb_cal_observe(
        self,
        target_topk_tokens: Sequence[int],
        target_topk_probs: Sequence[float],
        draft_topk_tokens: Sequence[int],
        draft_topk_probs: Sequence[float],
        accepted: bool,
    ) -> None:
        if not self._olb_cal:
            self.create_olb_cal()
        k = len(target_topk_tokens)
        tt = np.ascontiguousarray(target_topk_tokens, dtype=np.int32)
        tp = np.ascontiguousarray(target_topk_probs, dtype=np.float32)
        dt = np.ascontiguousarray(draft_topk_tokens, dtype=np.int32)
        dp = np.ascontiguousarray(draft_topk_probs, dtype=np.float32)
        self._lib.nc16_spec2026_olb_cal_observe(
            self._olb_cal,
            tt.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            tp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            dt.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            dp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            k,
            int(accepted),
        )

    def olb_cal_apply_probs(self, probs: np.ndarray) -> None:
        if not self._olb_cal:
            return
        arr = np.ascontiguousarray(probs, dtype=np.float32)
        self._lib.nc16_spec2026_olb_cal_apply_probs(
            self._olb_cal,
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            arr.size,
        )

    # ---- U-PDT ----

    def create_updt(self) -> None:
        if self._updt:
            self._lib.nc16_spec2026_updt_destroy(self._updt)
        self._updt = self._lib.nc16_spec2026_updt_create()

    def updt_set_source(self, source_id: Spec2026SourceId, probs: np.ndarray) -> None:
        if not self._updt:
            self.create_updt()
        arr = np.ascontiguousarray(probs, dtype=np.float32)
        self._lib.nc16_spec2026_updt_set_source(
            self._updt,
            int(source_id),
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            arr.size,
        )

    def updt_fuse(self, vocab_size: int) -> np.ndarray:
        if not self._updt:
            self.create_updt()
        out = np.zeros(vocab_size, dtype=np.float32)
        self._lib.nc16_spec2026_updt_fuse(
            self._updt,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            vocab_size,
        )
        return out

    def updt_hedge_update(self, accepted_token: int, target_prob: float, vocab_size: int) -> None:
        if not self._updt:
            return
        self._lib.nc16_spec2026_updt_hedge_update(
            self._updt, accepted_token, target_prob, vocab_size
        )

    def updt_weight(self, source_id: Spec2026SourceId) -> float:
        if not self._updt:
            return 0.0
        return float(self._lib.nc16_spec2026_updt_weight(self._updt, int(source_id)))

    # ---- BL-SAM ----

    def create_blsam(self, window_bytes: int = 256 * 1024) -> None:
        if self._blsam:
            self._lib.nc16_spec2026_blsam_destroy(self._blsam)
        self._blsam = self._lib.nc16_spec2026_blsam_create(window_bytes)

    def blsam_add_corpus(self, data: bytes) -> None:
        if not self._blsam:
            self.create_blsam()
        arr = np.frombuffer(data, dtype=np.uint8)
        self._lib.nc16_spec2026_blsam_add_corpus(
            self._blsam,
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            arr.size,
        )

    def blsam_build_index(self) -> None:
        if not self._blsam:
            return
        self._lib.nc16_spec2026_blsam_build_index(self._blsam)

    def blsam_longest_match(
        self, query: bytes, min_match: int = 4
    ) -> Optional[Tuple[int, int]]:
        if not self._blsam:
            return None
        arr = np.frombuffer(query, dtype=np.uint8)
        offset = ctypes.c_uint32(0)
        match_len = ctypes.c_uint32(0)
        found = int(
            self._lib.nc16_spec2026_blsam_longest_match(
                self._blsam,
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                arr.size,
                min_match,
                ctypes.byref(offset),
                ctypes.byref(match_len),
            )
        )
        if found:
            return (int(offset.value), int(match_len.value))
        return None

    # ---- T-GaaD ----

    def create_tgaad(self) -> None:
        if self._tgaad:
            self._lib.nc16_spec2026_tgaad_destroy(self._tgaad)
        self._tgaad = self._lib.nc16_spec2026_tgaad_create()

    def tgaad_detect_format(self, system_prompt: str) -> Spec2026GrammarFormat:
        if not self._tgaad:
            self.create_tgaad()
        self._lib.nc16_spec2026_tgaad_detect_format(
            self._tgaad, system_prompt.encode("utf-8")
        )
        fmt = int(self._lib.nc16_spec2026_tgaad_format(self._tgaad))
        return Spec2026GrammarFormat(fmt)
