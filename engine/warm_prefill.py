"""Unified Bit-Exact Warm-Prefill Orchestrator (`engine/warm_prefill.py`).

Wraps `runtime/warm_prefill_engine.{h,cc}` (`runtime/build/libnc16_warm_prefill.so`)
combining:
  1. Exact Radix Prefix Skip (#878 + #882 F08 fix):
     - Full FP32-exact 32-layer GDP recurrent + conv state (31,653,888 B =
       30.1875 MiB, memcmp == 0 — fixes #882 F08 BF16 truncation bug).
     - Full 8-layer DSA KV page table handles + hot tail KV + O_DIRECT KV page
       rehydration (memcmp == 0 — fixes #882 F08 empty DSA KV restore bug).
     - Chained 128-bit content hash + exact token-ID comparison + SSE4.2 CRC32C.
  2. Dual-Horizon Prefill+Decode Hot Expert Pinning (#860 dual-ema+rls):
     - Fast (HL=4) + Mid (HL=24) + Slow session (HL=256) EMA + Online RLS +
       3-band layer Lagrange (1.15, 1.0, 1.0) + byte-size weighting (sz_beta=1.0).
     - Truthful <= 16.00 GiB flowz13 RAM accounting (#882 F01) with 0 decode
       evictions during prefill.
  3. Zero-Bubble Cross-Layer io_uring (QD=16) Lookahead Pipeline:
     - Strictly event-driven io_uring (SINGLE_ISSUER + DEFER_TASKRUN/COOP,
       io_uring_submit_and_wait, 0 SQPOLL/IOPOLL/busy-spin).
     - Dedicated <= 128 MiB 4K-aligned staging ring with confidence-gated
       causal L+1 hot-union lookahead AND zero-bubble continuous multi-layer
       streaming + 0-ULP fp-contract=off deterministic scatter/gather.
"""

from __future__ import annotations

import ctypes
import dataclasses
import math
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import HARD_RSS_CAP_GIB, REPO_ROOT
from .prefill_stream import DEFAULT_QUEUE_DEPTH, MAX_STAGING_RING_BYTES
from .radix_prefix import DsaPageHandle, DsaPageHandleStruct

WARM_PREFILL_SO = REPO_ROOT / "runtime" / "build" / "libnc16_warm_prefill.so"

# Canonical NemoChonk-Nano-95B-A7B 32-layer GDP state constants:
GDP_STATE_ELEMENTS = 32 * (24 * 128 * 64 + (4608 + 9216 + 3072) * 3)  # 7,913,472
GDP_STATE_FP32_BYTES = GDP_STATE_ELEMENTS * 4  # 31,653,888 B = 30.1875 MiB
GDP_STATE_BF16_BYTES = GDP_STATE_ELEMENTS * 2  # 15,826,944 B = 15.09375 MiB

GDP_PRECISION_FP32_EXACT = 1
GDP_PRECISION_BF16_NATIVE = 2

# Verified #860 / #882 exact slab compression ratios relative to live v3 (43.4957 GiB):
NC16_V3_EXPERTS_GIB = 43.4957
NC16_V4_ZSKIP_EXPERTS_GIB = 39.73
NC16_V5_ZSKIP_EXPERTS_GIB = 39.41
NC16_V5_ROWMAJOR_EXPERTS_GIB = 39.30

_LIB: Optional[ctypes.CDLL] = None


class Nc16WarmPrefillStatsC(ctypes.Structure):
    _fields_ = [
        ("full_prompt_tokens", ctypes.c_uint64),
        ("radix_matched_tokens", ctypes.c_uint64),
        ("delta_tokens", ctypes.c_uint64),
        ("active_experts", ctypes.c_uint64),
        ("resident_experts", ctypes.c_uint64),
        ("cold_experts", ctypes.c_uint64),
        ("skipped_experts", ctypes.c_uint64),
        ("token_expert_touches", ctypes.c_uint64),
        ("resident_token_touches", ctypes.c_uint64),
        ("cold_bytes_read", ctypes.c_uint64),
        ("skipped_bytes", ctypes.c_uint64),
        ("staging_ring_bytes", ctypes.c_uint64),
        ("lookahead_submitted", ctypes.c_uint64),
        ("lookahead_hits", ctypes.c_uint64),
        ("lookahead_misses", ctypes.c_uint64),
        ("lookahead_hit_bytes", ctypes.c_uint64),
        ("lookahead_wasted_bytes", ctypes.c_uint64),
        ("inter_layer_drains", ctypes.c_uint64),
        ("submit_and_wait_calls", ctypes.c_uint64),
        ("wait_cqe_calls", ctypes.c_uint64),
        ("io_errors", ctypes.c_uint64),
        ("slab_magic_verified", ctypes.c_uint64),
        ("decode_cache_evictions_delta", ctypes.c_uint64),
        ("resident_first_ok", ctypes.c_uint32),
        ("ascending_offset_ok", ctypes.c_uint32),
        ("radix_restore_sec", ctypes.c_double),
        ("plan_sec", ctypes.c_double),
        ("wall_sec", ctypes.c_double),
        ("io_wait_sec", ctypes.c_double),
        ("compute_sec", ctypes.c_double),
        ("scatter_sec", ctypes.c_double),
        ("cold_gbps", ctypes.c_double),
        ("effective_gbps", ctypes.c_double),
    ]


@dataclasses.dataclass
class TruthfulBudgetReport:
    """Honest flowz13 <= 16.00 GiB budget breakdown per #882 F01."""

    label: str
    dense_ram_gib: float
    live_gdp_fp32_mib: float = 30.1875
    radix_cache_mib: float = 128.0
    dsa_hot_kv_mib: float = 128.0
    rls_ema_real_mib: float = 98.0  # Real RLS incl. batches & scratch (#882 F01)
    staging_ring_mib: float = 116.4
    prefill_act_mib: float = 72.0   # 4K elastic [4096, 3, 3072] BF16 (288 MiB at 16K)
    os_hal_overhead_mib: float = 244.0
    mean_expert_mib: float = 2.807
    cap_gib: float = HARD_RSS_CAP_GIB

    @property
    def non_pool_gib(self) -> float:
        non_pool_mib = (
            self.live_gdp_fp32_mib
            + self.radix_cache_mib
            + self.dsa_hot_kv_mib
            + self.rls_ema_real_mib
            + self.staging_ring_mib
            + self.prefill_act_mib
            + self.os_hal_overhead_mib
        )
        return self.dense_ram_gib + non_pool_mib / 1024.0

    @property
    def max_pool_gib(self) -> float:
        return max(0.0, self.cap_gib - self.non_pool_gib)

    @property
    def max_resident_slots(self) -> int:
        return int(math.floor((self.max_pool_gib * 1024.0) / self.mean_expert_mib))

    @property
    def pool_gib(self) -> float:
        return (self.max_resident_slots * self.mean_expert_mib) / 1024.0

    @property
    def total_gib(self) -> float:
        return self.non_pool_gib + self.pool_gib

    @property
    def within_cap(self) -> bool:
        return (
            self.staging_ring_mib <= 128.0 + 1e-9
            and self.radix_cache_mib <= 128.0 + 1e-9
            and self.total_gib <= self.cap_gib + 1e-9
        )


def preset_truthful_budgets(batch_tokens: int = 4096) -> Dict[str, TruthfulBudgetReport]:
    """Returns truthful <= 16.00 GiB budget profiles for live v3, NC16-v4, and NC16-v5."""
    act_mib = (batch_tokens * 3 * 3072 * 2) / (1024.0 * 1024.0)
    return {
        "v3_live": TruthfulBudgetReport(
            label="live .nc16 v3 (5.881G dense, 3.107 MiB/exp)",
            dense_ram_gib=5.881,
            staging_ring_mib=116.4,
            prefill_act_mib=act_mib,
            os_hal_overhead_mib=244.0,
            mean_expert_mib=3.107,
        ),
        "v4_zskip": TruthfulBudgetReport(
            label="NC16-v4 ZSKIP-1L (5.250G dense, 2.838 MiB/exp)",
            dense_ram_gib=5.250,
            staging_ring_mib=106.5,
            prefill_act_mib=act_mib,
            os_hal_overhead_mib=244.0,
            mean_expert_mib=2.838,
        ),
        "v5_shift_k2_py": TruthfulBudgetReport(
            label="NC16-v5 ROWMAJOR + Shift+K2 (5.190G dense, 2.807 MiB/exp, Python host)",
            dense_ram_gib=5.190,
            staging_ring_mib=106.5,
            prefill_act_mib=act_mib,
            os_hal_overhead_mib=244.0,
            mean_expert_mib=2.807,
        ),
        "v5_shift_k2_cpp": TruthfulBudgetReport(
            label="NC16-v5 ROWMAJOR + Shift+K2 (5.190G dense, 2.807 MiB/exp, C++ serve)",
            dense_ram_gib=5.190,
            radix_cache_mib=64.0,   # 2x 30.19 MiB FP32-exact slots in RAM + disk spill
            staging_ring_mib=96.0,  # 32x 2.96 MiB <= 128 MiB
            prefill_act_mib=act_mib,
            os_hal_overhead_mib=160.0,
            mean_expert_mib=2.807,
        ),
    }


@dataclasses.dataclass(frozen=True)
class ExactRadixMatch:
    found: bool
    node_id: int = 0
    matched_tokens: int = 0
    delta_tokens: int = 0
    gdp_precision: int = GDP_PRECISION_FP32_EXACT
    gdp_bytes: int = 0
    dsa_handle_count: int = 0
    dsa_hot_tail_bytes: int = 0
    indexer_tail_bytes: int = 0


@dataclasses.dataclass
class ExactRadixRestored:
    gdp_precision: int
    gdp_state: np.ndarray            # uint8 (or float32 view when FP32_EXACT)
    dsa_handles: List[DsaPageHandle]
    dsa_hot_tail_kv: np.ndarray      # uint8
    indexer_tail: np.ndarray         # uint8
    restore_sec: float


@dataclasses.dataclass
class WarmPrefillStats:
    full_prompt_tokens: int
    radix_matched_tokens: int
    delta_tokens: int
    active_experts: int
    resident_experts: int
    cold_experts: int
    skipped_experts: int
    token_expert_touches: int
    resident_token_touches: int
    cold_bytes_read: int
    skipped_bytes: int
    staging_ring_bytes: int
    lookahead_submitted: int
    lookahead_hits: int
    lookahead_misses: int
    lookahead_hit_bytes: int
    lookahead_wasted_bytes: int
    inter_layer_drains: int
    submit_and_wait_calls: int
    wait_cqe_calls: int
    io_errors: int
    slab_magic_verified: int
    decode_cache_evictions_delta: int
    resident_first_ok: bool
    ascending_offset_ok: bool
    radix_restore_sec: float
    plan_sec: float
    wall_sec: float
    io_wait_sec: float
    compute_sec: float
    scatter_sec: float
    cold_gbps: float
    effective_gbps: float

    @property
    def union_hit_rate(self) -> float:
        return (self.resident_experts / self.active_experts) if self.active_experts > 0 else 0.0

    @property
    def token_touch_hit_rate(self) -> float:
        return (
            self.resident_token_touches / self.token_expert_touches
            if self.token_expert_touches > 0
            else 0.0
        )

    @property
    def lookahead_precision(self) -> float:
        tot = self.lookahead_hits + self.lookahead_misses
        return (self.lookahead_hits / tot) if tot > 0 else 0.0

    @property
    def total_ttft_ssd_sec(self) -> float:
        return self.radix_restore_sec + self.wall_sec

    def project_scaled_ttft(self, slab_ratio: float) -> float:
        """Exact slab-size-scaled TTFT projection at live measured GB/s."""
        return self.radix_restore_sec + self.wall_sec * slab_ratio

    @classmethod
    def from_c(cls, c: Nc16WarmPrefillStatsC) -> "WarmPrefillStats":
        return cls(
            full_prompt_tokens=int(c.full_prompt_tokens),
            radix_matched_tokens=int(c.radix_matched_tokens),
            delta_tokens=int(c.delta_tokens),
            active_experts=int(c.active_experts),
            resident_experts=int(c.resident_experts),
            cold_experts=int(c.cold_experts),
            skipped_experts=int(c.skipped_experts),
            token_expert_touches=int(c.token_expert_touches),
            resident_token_touches=int(c.resident_token_touches),
            cold_bytes_read=int(c.cold_bytes_read),
            skipped_bytes=int(c.skipped_bytes),
            staging_ring_bytes=int(c.staging_ring_bytes),
            lookahead_submitted=int(c.lookahead_submitted),
            lookahead_hits=int(c.lookahead_hits),
            lookahead_misses=int(c.lookahead_misses),
            lookahead_hit_bytes=int(c.lookahead_hit_bytes),
            lookahead_wasted_bytes=int(c.lookahead_wasted_bytes),
            inter_layer_drains=int(c.inter_layer_drains),
            submit_and_wait_calls=int(c.submit_and_wait_calls),
            wait_cqe_calls=int(c.wait_cqe_calls),
            io_errors=int(c.io_errors),
            slab_magic_verified=int(c.slab_magic_verified),
            decode_cache_evictions_delta=int(c.decode_cache_evictions_delta),
            resident_first_ok=bool(c.resident_first_ok),
            ascending_offset_ok=bool(c.ascending_offset_ok),
            radix_restore_sec=float(c.radix_restore_sec),
            plan_sec=float(c.plan_sec),
            wall_sec=float(c.wall_sec),
            io_wait_sec=float(c.io_wait_sec),
            compute_sec=float(c.compute_sec),
            scatter_sec=float(c.scatter_sec),
            cold_gbps=float(c.cold_gbps),
            effective_gbps=float(c.effective_gbps),
        )


def build_warm_prefill_lib(
    so_path: Path = WARM_PREFILL_SO,
    force: bool = False,
) -> Path:
    """Compiles standalone `libnc16_warm_prefill.so` without touching sibling CMake files."""
    srcs = [
        REPO_ROOT / "runtime" / "warm_prefill_engine.cc",
        REPO_ROOT / "runtime" / "radix_prefix.cc",
        REPO_ROOT / "runtime" / "npu_prefill_stream.cc",
        REPO_ROOT / "runtime" / "rls_cache.cc",
        # #1047: rls_cache.cc (via rls_cache.h -> hopt_cache.h) calls
        # nc16::HoptDistanceLut's ctor, defined only in hopt_cache.cc.
        # without it the .so links with an undefined HoptDistanceLut symbol.
        REPO_ROOT / "runtime" / "hopt_cache.cc",
    ]
    hdrs = [
        REPO_ROOT / "runtime" / "warm_prefill_engine.h",
        REPO_ROOT / "runtime" / "radix_prefix.h",
        REPO_ROOT / "runtime" / "npu_prefill_stream.h",
        REPO_ROOT / "runtime" / "hopt_cache.h",
        REPO_ROOT / "include" / "nc16_format.h",
    ]
    if not force and so_path.is_file():
        so_mtime = so_path.stat().st_mtime
        if so_mtime >= max(p.stat().st_mtime for p in srcs + hdrs):
            return so_path

    so_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "g++",
        "-std=c++20",
        "-O3",
        "-march=native",
        "-ffp-contract=off",
        "-shared",
        "-fPIC",
        "-Wall",
        "-Wextra",
        "-include",
        "cstring",
        f"-I{REPO_ROOT / 'include'}",
        f"-I{REPO_ROOT / 'runtime'}",
        *[str(s) for s in srcs],
        "-luring",
        "-llz4",
        "-lzstd",
        "-lpthread",
        "-o",
        str(so_path),
    ]
    subprocess.run(cmd, check=True)
    return so_path


def load_warm_prefill_lib(so_path: Path = WARM_PREFILL_SO) -> ctypes.CDLL:
    global _LIB
    if _LIB is not None and so_path == WARM_PREFILL_SO:
        return _LIB
    built = build_warm_prefill_lib(so_path)
    lib = ctypes.CDLL(str(built))

    u8_p = ctypes.POINTER(ctypes.c_uint8)
    u32_p = ctypes.POINTER(ctypes.c_uint32)
    u64_p = ctypes.POINTER(ctypes.c_uint64)
    i32_p = ctypes.POINTER(ctypes.c_int32)
    f32_p = ctypes.POINTER(ctypes.c_float)
    f64_p = ctypes.POINTER(ctypes.c_double)
    stats_p = ctypes.POINTER(Nc16WarmPrefillStatsC)

    # ExactRadixStateCache
    lib.nc16_wradix_create.argtypes = [
        ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_int32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
    ]
    lib.nc16_wradix_create.restype = ctypes.c_void_p
    lib.nc16_wradix_destroy.argtypes = [ctypes.c_void_p]
    lib.nc16_wradix_destroy.restype = None
    lib.nc16_wradix_clear.argtypes = [ctypes.c_void_p]
    lib.nc16_wradix_clear.restype = None

    lib.nc16_wradix_open_kv_backing.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32, ctypes.c_int32,
    ]
    lib.nc16_wradix_open_kv_backing.restype = ctypes.c_int32

    lib.nc16_wradix_write_kv_page.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        u8_p, ctypes.c_uint32, ctypes.c_void_p,
    ]
    lib.nc16_wradix_write_kv_page.restype = ctypes.c_int32

    lib.nc16_wradix_rehydrate_kv_pages.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32,
        u8_p, ctypes.c_uint64, u64_p,
    ]
    lib.nc16_wradix_rehydrate_kv_pages.restype = ctypes.c_int32

    lib.nc16_wradix_save.argtypes = [
        ctypes.c_void_p, i32_p, ctypes.c_uint32, u8_p, ctypes.c_uint64,
        ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32, u8_p, ctypes.c_uint64,
        u8_p, ctypes.c_uint64, u64_p,
    ]
    lib.nc16_wradix_save.restype = ctypes.c_int32

    lib.nc16_wradix_match.argtypes = [
        ctypes.c_void_p, i32_p, ctypes.c_uint32, u64_p, u32_p, u32_p, u32_p,
        u64_p, u32_p, u64_p, u64_p,
    ]
    lib.nc16_wradix_match.restype = ctypes.c_int32

    lib.nc16_wradix_restore.argtypes = [
        ctypes.c_void_p, ctypes.c_uint64, u8_p, ctypes.c_uint64,
        ctypes.c_void_p, ctypes.c_uint32, u8_p, ctypes.c_uint64, u8_p,
        ctypes.c_uint64, u32_p, u64_p, u32_p, u64_p, u64_p, f64_p,
    ]
    lib.nc16_wradix_restore.restype = ctypes.c_int32

    lib.nc16_wradix_stats.argtypes = [
        ctypes.c_void_p, u64_p, u64_p, u32_p, u64_p, u64_p, u64_p, u64_p,
    ]
    lib.nc16_wradix_stats.restype = None

    # DualHorizonExpertPinner
    lib.nc16_pinner_create.argtypes = [
        ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ]
    lib.nc16_pinner_create.restype = ctypes.c_void_p
    lib.nc16_pinner_destroy.argtypes = [ctypes.c_void_p]
    lib.nc16_pinner_destroy.restype = None
    lib.nc16_pinner_reset.argtypes = [ctypes.c_void_p]
    lib.nc16_pinner_reset.restype = None
    lib.nc16_pinner_set_slab_sizes.argtypes = [ctypes.c_void_p, u32_p, ctypes.c_uint32]
    lib.nc16_pinner_set_slab_sizes.restype = None
    lib.nc16_pinner_set_rls_pred.argtypes = [ctypes.c_void_p, f32_p, ctypes.c_uint32]
    lib.nc16_pinner_set_rls_pred.restype = None
    lib.nc16_pinner_observe_batch.argtypes = [
        ctypes.c_void_p, i32_p, ctypes.c_uint32, ctypes.c_uint32,
    ]
    lib.nc16_pinner_observe_batch.restype = None
    lib.nc16_pinner_build_resident_mask.argtypes = [
        ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, u8_p, u64_p,
    ]
    lib.nc16_pinner_build_resident_mask.restype = ctypes.c_uint32

    # WarmPrefillEngine
    lib.nc16_warm_engine_open_nc16.argtypes = [
        ctypes.c_char_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint64,
        ctypes.c_uint32, ctypes.c_double, ctypes.c_int32, ctypes.c_int32,
    ]
    lib.nc16_warm_engine_open_nc16.restype = ctypes.c_void_p

    lib.nc16_warm_engine_create_synthetic.argtypes = [
        ctypes.c_uint32, ctypes.c_uint32, u64_p, u32_p, ctypes.c_char_p,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint32,
        ctypes.c_double, ctypes.c_int32,
    ]
    lib.nc16_warm_engine_create_synthetic.restype = ctypes.c_void_p

    lib.nc16_warm_engine_close.argtypes = [ctypes.c_void_p]
    lib.nc16_warm_engine_close.restype = None

    lib.nc16_warm_engine_info.argtypes = [
        ctypes.c_void_p, u32_p, u32_p, u32_p, u64_p, u32_p, i32_p, i32_p,
    ]
    lib.nc16_warm_engine_info.restype = ctypes.c_int32

    lib.nc16_warm_engine_get_all_slab_bytes.argtypes = [
        ctypes.c_void_p, u32_p, ctypes.c_uint32,
    ]
    lib.nc16_warm_engine_get_all_slab_bytes.restype = ctypes.c_int32

    lib.nc16_warm_engine_stream_zero_bubble.argtypes = [
        ctypes.c_void_p, i32_p, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, u8_p, stats_p,
    ]
    lib.nc16_warm_engine_stream_zero_bubble.restype = ctypes.c_int32

    lib.nc16_warm_engine_stream_causal_lookahead.argtypes = [
        ctypes.c_void_p, i32_p, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, u8_p, ctypes.c_void_p, stats_p,
    ]
    lib.nc16_warm_engine_stream_causal_lookahead.restype = ctypes.c_int32

    lib.nc16_warm_engine_verify_multilayer_parity.argtypes = [
        ctypes.c_void_p, i32_p, f32_p, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, u8_p, ctypes.c_void_p, f32_p, ctypes.c_uint32,
        u64_p, f64_p, stats_p,
    ]
    lib.nc16_warm_engine_verify_multilayer_parity.restype = ctypes.c_int32

    # Extended Tiered Radix / Coalescing / Hybrid Predictor C ABI
    lib.nc16_wradix_configure_tiering.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_char_p,
        ctypes.c_uint64, ctypes.c_int32,
    ]
    lib.nc16_wradix_configure_tiering.restype = ctypes.c_int32
    lib.nc16_wradix_pin.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int32]
    lib.nc16_wradix_pin.restype = ctypes.c_int32

    lib.nc16_hybrid_create.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_double]
    lib.nc16_hybrid_create.restype = ctypes.c_void_p
    lib.nc16_hybrid_destroy.argtypes = [ctypes.c_void_p]
    lib.nc16_hybrid_destroy.restype = None
    lib.nc16_hybrid_set_slab_sizes.argtypes = [ctypes.c_void_p, u32_p, ctypes.c_uint32]
    lib.nc16_hybrid_set_slab_sizes.restype = None
    lib.nc16_hybrid_observe_prompt.argtypes = [
        ctypes.c_void_p, i32_p, i32_p, ctypes.c_uint32, ctypes.c_uint32,
    ]
    lib.nc16_hybrid_observe_prompt.restype = None
    lib.nc16_hybrid_build_resident_mask.argtypes = [
        ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, u8_p, u64_p,
    ]
    lib.nc16_hybrid_build_resident_mask.restype = ctypes.c_uint32

    lib.nc16_warm_engine_open_nc16_v2.argtypes = [
        ctypes.c_char_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint64,
        ctypes.c_uint32, ctypes.c_double, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.nc16_warm_engine_open_nc16_v2.restype = ctypes.c_void_p

    lib.nc16_warm_engine_stream_zero_bubble_ext.argtypes = [
        ctypes.c_void_p, i32_p, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, u8_p, stats_p, u64_p, u64_p, u64_p,
    ]
    lib.nc16_warm_engine_stream_zero_bubble_ext.restype = ctypes.c_int32

    lib.nc16_warm_engine_stream_hybrid_lookahead.argtypes = [
        ctypes.c_void_p, i32_p, i32_p, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, u8_p, ctypes.c_void_p, stats_p, u64_p, u64_p, u64_p,
        u64_p,
    ]
    lib.nc16_warm_engine_stream_hybrid_lookahead.restype = ctypes.c_int32

    if so_path == WARM_PREFILL_SO:
        _LIB = lib
    return lib


class ExactRadixStateCache:
    """FP32-exact GDP + full 8-layer DSA KV page table & O_DIRECT page rehydrator."""

    def __init__(
        self,
        chunk_tokens: int = 128,
        max_ram_bytes: int = 128 * 1024 * 1024,
        max_slots: int = 0,
        verify_crc: bool = True,
        dsa_n_layers: int = 8,
        dsa_bytes_per_tok: int = 512,
        dsa_tokens_per_page: int = 64,
    ):
        self._lib = load_warm_prefill_lib()
        self.dsa_page_bytes = dsa_bytes_per_tok * dsa_tokens_per_page
        self._handle = self._lib.nc16_wradix_create(
            int(chunk_tokens),
            int(max_ram_bytes),
            int(max_slots),
            1 if verify_crc else 0,
            int(dsa_n_layers),
            int(dsa_bytes_per_tok),
            int(dsa_tokens_per_page),
        )
        if not self._handle:
            raise RuntimeError("nc16_wradix_create failed")

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.nc16_wradix_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def __enter__(self) -> "ExactRadixStateCache":
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def clear(self) -> None:
        self._lib.nc16_wradix_clear(self._handle)

    def open_kv_backing(
        self, path: str | Path, use_o_direct: bool = True, truncate: bool = True
    ) -> None:
        rc = int(
            self._lib.nc16_wradix_open_kv_backing(
                self._handle,
                str(path).encode("utf-8"),
                1 if use_o_direct else 0,
                1 if truncate else 0,
            )
        )
        if rc != 0:
            raise OSError(-rc, f"nc16_wradix_open_kv_backing failed: rc={rc}")

    def configure_tiering(
        self,
        compression_mode: int = 3,
        eviction_policy: int = 0,
        spill_path: str | Path = "",
        max_spill_bytes: int = 512 * 1024 * 1024,
        spill_use_o_direct: bool = True,
    ) -> None:
        sp = str(spill_path).encode("utf-8") if spill_path else None
        rc = int(
            self._lib.nc16_wradix_configure_tiering(
                self._handle,
                int(compression_mode),
                int(eviction_policy),
                sp,
                int(max_spill_bytes),
                1 if spill_use_o_direct else 0,
            )
        )
        if rc != 0:
            raise OSError(-rc, f"nc16_wradix_configure_tiering failed: rc={rc}")

    def write_kv_page(
        self, layer_id: int, page_index: int, valid_tokens: int, page_data: np.ndarray
    ) -> DsaPageHandle:
        u8 = np.ascontiguousarray(page_data.view(np.uint8)).ravel()
        h_c = DsaPageHandleStruct()
        rc = int(
            self._lib.nc16_wradix_write_kv_page(
                self._handle,
                int(layer_id),
                int(page_index),
                int(valid_tokens),
                u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                int(u8.nbytes),
                ctypes.byref(h_c),
            )
        )
        if rc != 0:
            raise OSError(-rc, f"nc16_wradix_write_kv_page failed: rc={rc}")
        return DsaPageHandle(
            layer_id=int(h_c.layer_id),
            page_index=int(h_c.page_index),
            ssd_offset=int(h_c.ssd_offset),
            valid_tokens=int(h_c.valid_tokens),
            flags=int(h_c.flags),
        )

    def rehydrate_kv_pages(self, handles: Sequence[DsaPageHandle]) -> np.ndarray:
        n_h = len(handles)
        if n_h == 0:
            return np.empty((0, self.dsa_page_bytes), dtype=np.uint8)
        h_arr = (DsaPageHandleStruct * n_h)(
            *[
                DsaPageHandleStruct(
                    layer_id=h.layer_id,
                    page_index=h.page_index,
                    ssd_offset=h.ssd_offset,
                    valid_tokens=h.valid_tokens,
                    flags=h.flags,
                )
                for h in handles
            ]
        )
        out = np.empty(n_h * self.dsa_page_bytes, dtype=np.uint8)
        out_b = ctypes.c_uint64(0)
        rc = int(
            self._lib.nc16_wradix_rehydrate_kv_pages(
                self._handle,
                ctypes.cast(h_arr, ctypes.c_void_p),
                int(n_h),
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                int(out.nbytes),
                ctypes.byref(out_b),
            )
        )
        if rc != 0:
            raise OSError(-rc, f"nc16_wradix_rehydrate_kv_pages failed: rc={rc}")
        return out[: int(out_b.value)].reshape(n_h, self.dsa_page_bytes)

    def save_checkpoint(
        self,
        token_ids: Sequence[int] | np.ndarray,
        gdp_state: np.ndarray | bytes | bytearray,
        dsa_handles: Sequence[DsaPageHandle],
        gdp_precision: int = GDP_PRECISION_FP32_EXACT,
        dsa_hot_tail_kv: Optional[np.ndarray | bytes] = None,
        indexer_tail: Optional[np.ndarray | bytes] = None,
    ) -> int:
        toks = np.ascontiguousarray(token_ids, dtype=np.int32).ravel()
        gdp_u8 = np.ascontiguousarray(np.frombuffer(gdp_state, dtype=np.uint8))
        n_h = len(dsa_handles)
        if n_h > 0:
            h_arr = (DsaPageHandleStruct * n_h)(
                *[
                    DsaPageHandleStruct(
                        layer_id=h.layer_id,
                        page_index=h.page_index,
                        ssd_offset=h.ssd_offset,
                        valid_tokens=h.valid_tokens,
                        flags=h.flags,
                    )
                    for h in dsa_handles
                ]
            )
            h_ptr = ctypes.cast(h_arr, ctypes.c_void_p)
        else:
            h_arr = None
            h_ptr = ctypes.c_void_p(0)

        hot_u8 = (
            np.ascontiguousarray(np.frombuffer(dsa_hot_tail_kv, dtype=np.uint8))
            if dsa_hot_tail_kv is not None
            else np.empty(0, dtype=np.uint8)
        )
        idx_u8 = (
            np.ascontiguousarray(np.frombuffer(indexer_tail, dtype=np.uint8))
            if indexer_tail is not None
            else np.empty(0, dtype=np.uint8)
        )

        u8_p = ctypes.POINTER(ctypes.c_uint8)
        nid = ctypes.c_uint64(0)
        rc = int(
            self._lib.nc16_wradix_save(
                self._handle,
                toks.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                int(toks.size),
                gdp_u8.ctypes.data_as(u8_p) if gdp_u8.size else u8_p(),
                int(gdp_u8.size),
                int(gdp_precision),
                h_ptr,
                int(n_h),
                hot_u8.ctypes.data_as(u8_p) if hot_u8.size else u8_p(),
                int(hot_u8.size),
                idx_u8.ctypes.data_as(u8_p) if idx_u8.size else u8_p(),
                int(idx_u8.size),
                ctypes.byref(nid),
            )
        )
        if rc != 0:
            raise OSError(-rc, f"nc16_wradix_save failed: rc={rc}")
        return int(nid.value)

    def match_prefix(self, prompt_ids: Sequence[int] | np.ndarray) -> ExactRadixMatch:
        toks = np.ascontiguousarray(prompt_ids, dtype=np.int32).ravel()
        if toks.size == 0:
            return ExactRadixMatch(found=False)
        nid = ctypes.c_uint64(0)
        mt = ctypes.c_uint32(0)
        dt = ctypes.c_uint32(0)
        prec = ctypes.c_uint32(0)
        gb = ctypes.c_uint64(0)
        dh = ctypes.c_uint32(0)
        ht = ctypes.c_uint64(0)
        it = ctypes.c_uint64(0)
        found = int(
            self._lib.nc16_wradix_match(
                self._handle,
                toks.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                int(toks.size),
                ctypes.byref(nid),
                ctypes.byref(mt),
                ctypes.byref(dt),
                ctypes.byref(prec),
                ctypes.byref(gb),
                ctypes.byref(dh),
                ctypes.byref(ht),
                ctypes.byref(it),
            )
        )
        if not found:
            return ExactRadixMatch(found=False, delta_tokens=int(toks.size))
        return ExactRadixMatch(
            found=True,
            node_id=int(nid.value),
            matched_tokens=int(mt.value),
            delta_tokens=int(dt.value),
            gdp_precision=int(prec.value),
            gdp_bytes=int(gb.value),
            dsa_handle_count=int(dh.value),
            dsa_hot_tail_bytes=int(ht.value),
            indexer_tail_bytes=int(it.value),
        )

    def restore(
        self, match: ExactRadixMatch, out_gdp: Optional[np.ndarray] = None
    ) -> ExactRadixRestored:
        if not match.found:
            raise ValueError("cannot restore an unmatched ExactRadixMatch")
        if out_gdp is not None and out_gdp.dtype == np.uint8 and out_gdp.size >= match.gdp_bytes:
            gdp = out_gdp
        else:
            gdp = np.empty(match.gdp_bytes, dtype=np.uint8)
        n_h = match.dsa_handle_count
        h_arr = (DsaPageHandleStruct * n_h)() if n_h > 0 else None
        hot = np.empty(match.dsa_hot_tail_bytes, dtype=np.uint8)
        idx = np.empty(match.indexer_tail_bytes, dtype=np.uint8)

        u8_p = ctypes.POINTER(ctypes.c_uint8)
        prec = ctypes.c_uint32(0)
        gb = ctypes.c_uint64(0)
        dc = ctypes.c_uint32(0)
        hb = ctypes.c_uint64(0)
        ib = ctypes.c_uint64(0)
        rsec = ctypes.c_double(0.0)

        rc = int(
            self._lib.nc16_wradix_restore(
                self._handle,
                ctypes.c_uint64(match.node_id),
                gdp.ctypes.data_as(u8_p) if gdp.size else u8_p(),
                int(gdp.size),
                ctypes.cast(h_arr, ctypes.c_void_p) if h_arr is not None else ctypes.c_void_p(0),
                int(n_h),
                hot.ctypes.data_as(u8_p) if hot.size else u8_p(),
                int(hot.size),
                idx.ctypes.data_as(u8_p) if idx.size else u8_p(),
                int(idx.size),
                ctypes.byref(prec),
                ctypes.byref(gb),
                ctypes.byref(dc),
                ctypes.byref(hb),
                ctypes.byref(ib),
                ctypes.byref(rsec),
            )
        )
        if rc != 0:
            raise OSError(-rc, f"nc16_wradix_restore failed: rc={rc}")

        handles = []
        if h_arr is not None:
            for i in range(int(dc.value)):
                s = h_arr[i]
                handles.append(
                    DsaPageHandle(
                        layer_id=int(s.layer_id),
                        page_index=int(s.page_index),
                        ssd_offset=int(s.ssd_offset),
                        valid_tokens=int(s.valid_tokens),
                        flags=int(s.flags),
                    )
                )
        return ExactRadixRestored(
            gdp_precision=int(prec.value),
            gdp_state=gdp[: int(gb.value)],
            dsa_handles=handles,
            dsa_hot_tail_kv=hot[: int(hb.value)],
            indexer_tail=idx[: int(ib.value)],
            restore_sec=float(rsec.value),
        )

    def stats(self) -> dict:
        rb = ctypes.c_uint64(0)
        pb = ctypes.c_uint64(0)
        ck = ctypes.c_uint32(0)
        hi = ctypes.c_uint64(0)
        mi = ctypes.c_uint64(0)
        ce = ctypes.c_uint64(0)
        ts = ctypes.c_uint64(0)
        self._lib.nc16_wradix_stats(
            self._handle,
            ctypes.byref(rb),
            ctypes.byref(pb),
            ctypes.byref(ck),
            ctypes.byref(hi),
            ctypes.byref(mi),
            ctypes.byref(ce),
            ctypes.byref(ts),
        )
        return {
            "resident_bytes": int(rb.value),
            "resident_mib": round(int(rb.value) / 1048576.0, 3),
            "peak_bytes": int(pb.value),
            "peak_mib": round(int(pb.value) / 1048576.0, 3),
            "cached_checkpoints": int(ck.value),
            "prefix_hits": int(hi.value),
            "prefix_misses": int(mi.value),
            "crc_errors": int(ce.value),
            "tokens_skipped_total": int(ts.value),
        }


class DualHorizonExpertPinner:
    """#860 Dual-EMA (HL=4,24) + Session EMA (HL=256) + Online RLS hot-expert pinner."""

    def __init__(
        self,
        n_layers: int = 28,
        n_experts: int = 512,
        hl_fast: float = 4.0,
        w_fast: float = 1.0,
        hl_mid: float = 24.0,
        w_mid: float = 1.0,
        hl_slow: float = 256.0,
        w_slow: float = 0.5,
        rls_alpha: float = 32.0,
        sz_beta: float = 1.0,
        band0_mult: float = 1.15,
        band1_mult: float = 1.00,
        band2_mult: float = 1.00,
        lookahead_conf_thresh: float = 0.80,
    ):
        self._lib = load_warm_prefill_lib()
        self.n_layers = int(n_layers)
        self.n_experts = int(n_experts)
        self._handle = self._lib.nc16_pinner_create(
            self.n_layers,
            self.n_experts,
            float(hl_fast),
            float(w_fast),
            float(hl_mid),
            float(w_mid),
            float(hl_slow),
            float(w_slow),
            float(rls_alpha),
            float(sz_beta),
            float(band0_mult),
            float(band1_mult),
            float(band2_mult),
            float(lookahead_conf_thresh),
        )
        if not self._handle:
            raise RuntimeError("nc16_pinner_create failed")

    @property
    def handle(self) -> int:
        return self._handle

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.nc16_pinner_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def __enter__(self) -> "DualHorizonExpertPinner":
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def reset(self) -> None:
        self._lib.nc16_pinner_reset(self._handle)

    def set_slab_sizes(self, slab_bytes: np.ndarray) -> None:
        arr = np.ascontiguousarray(slab_bytes, dtype=np.uint32).ravel()
        self._lib.nc16_pinner_set_slab_sizes(
            self._handle,
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            int(arr.size),
        )

    def set_rls_predictions(self, rls_pred: Optional[np.ndarray]) -> None:
        if rls_pred is None:
            self._lib.nc16_pinner_set_rls_pred(
                self._handle, ctypes.POINTER(ctypes.c_float)(), 0
            )
            return
        arr = np.ascontiguousarray(rls_pred, dtype=np.float32).ravel()
        self._lib.nc16_pinner_set_rls_pred(
            self._handle,
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(arr.size),
        )

    def observe_batch(self, topk_ids_all_layers: np.ndarray) -> None:
        ids = np.ascontiguousarray(topk_ids_all_layers, dtype=np.int32)
        if ids.ndim != 3 or ids.shape[0] != self.n_layers:
            raise ValueError(f"expected [n_layers={self.n_layers}, T, K], got {ids.shape}")
        _, T, K = ids.shape
        self._lib.nc16_pinner_observe_batch(
            self._handle,
            ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            int(T),
            int(K),
        )

    def build_resident_mask(
        self, pool_budget_bytes: int = 0, max_slots: int = 0
    ) -> Tuple[np.ndarray, int, int]:
        mask = np.zeros(self.n_layers * self.n_experts, dtype=np.uint8)
        pinned_b = ctypes.c_uint64(0)
        n = int(
            self._lib.nc16_pinner_build_resident_mask(
                self._handle,
                int(pool_budget_bytes),
                int(max_slots),
                mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.byref(pinned_b),
            )
        )
        return mask.reshape(self.n_layers, self.n_experts), n, int(pinned_b.value)


class WarmPrefillEngine:
    """Unified Warm-Prefill Orchestrator: Exact Radix Skip + Dual-Horizon Pinning
    + Zero-Bubble Cross-Layer io_uring (QD=16) Lookahead."""

    def __init__(self, handle: int, lib: ctypes.CDLL):
        if not handle:
            raise RuntimeError("failed to initialize WarmPrefillEngine")
        self._handle = handle
        self._lib = lib
        (
            self._n_layers,
            self._n_experts,
            self._max_slab_bytes,
            self._staging_bytes,
            self._staging_slots,
            self._fixed_bufs,
            self._defer_taskrun,
        ) = self._query_info()

    @classmethod
    def open_nc16(
        cls,
        nc16_path: str | Path,
        queue_depth: int = DEFAULT_QUEUE_DEPTH,
        staging_slots: int = 36,
        max_staging_bytes: int = MAX_STAGING_RING_BYTES,
        max_lookahead: int = 16,
        lookahead_conf_thresh: float = 0.80,
        use_o_direct: bool = True,
        verify_slab_magic: bool = True,
    ) -> "WarmPrefillEngine":
        lib = load_warm_prefill_lib()
        h = lib.nc16_warm_engine_open_nc16(
            str(nc16_path).encode("utf-8"),
            int(queue_depth),
            int(staging_slots),
            int(min(max_staging_bytes, MAX_STAGING_RING_BYTES)),
            int(max_lookahead),
            float(lookahead_conf_thresh),
            1 if use_o_direct else 0,
            1 if verify_slab_magic else 0,
        )
        if not h:
            raise RuntimeError(f"nc16_warm_engine_open_nc16 failed for {nc16_path}")
        return cls(h, lib)

    @classmethod
    def create_synthetic(
        cls,
        n_layers: int = 28,
        n_experts: int = 512,
        file_offsets: Optional[np.ndarray] = None,
        slab_bytes: Optional[np.ndarray] = None,
        backing_path: Optional[str | Path] = None,
        queue_depth: int = DEFAULT_QUEUE_DEPTH,
        staging_slots: int = 36,
        max_staging_bytes: int = MAX_STAGING_RING_BYTES,
        max_lookahead: int = 16,
        lookahead_conf_thresh: float = 0.80,
        use_o_direct: bool = True,
    ) -> "WarmPrefillEngine":
        lib = load_warm_prefill_lib()
        fo_ptr = None
        sb_ptr = None
        if file_offsets is not None:
            fo_arr = np.ascontiguousarray(file_offsets, dtype=np.uint64)
            fo_ptr = fo_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))
        if slab_bytes is not None:
            sb_arr = np.ascontiguousarray(slab_bytes, dtype=np.uint32)
            sb_ptr = sb_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))
        bpath = str(backing_path).encode("utf-8") if backing_path else None
        h = lib.nc16_warm_engine_create_synthetic(
            int(n_layers),
            int(n_experts),
            fo_ptr,
            sb_ptr,
            bpath,
            int(queue_depth),
            int(staging_slots),
            int(min(max_staging_bytes, MAX_STAGING_RING_BYTES)),
            int(max_lookahead),
            float(lookahead_conf_thresh),
            1 if use_o_direct else 0,
        )
        if not h:
            raise RuntimeError("nc16_warm_engine_create_synthetic failed")
        return cls(h, lib)

    def _query_info(self) -> Tuple[int, int, int, int, int, bool, bool]:
        nl = ctypes.c_uint32(0)
        ne = ctypes.c_uint32(0)
        msb = ctypes.c_uint32(0)
        sb = ctypes.c_uint64(0)
        ss = ctypes.c_uint32(0)
        fb = ctypes.c_int32(0)
        dt = ctypes.c_int32(0)
        rc = int(
            self._lib.nc16_warm_engine_info(
                self._handle,
                ctypes.byref(nl),
                ctypes.byref(ne),
                ctypes.byref(msb),
                ctypes.byref(sb),
                ctypes.byref(ss),
                ctypes.byref(fb),
                ctypes.byref(dt),
            )
        )
        if rc != 0:
            raise RuntimeError(f"nc16_warm_engine_info failed: rc={rc}")
        return (
            int(nl.value),
            int(ne.value),
            int(msb.value),
            int(sb.value),
            int(ss.value),
            bool(fb.value),
            bool(dt.value),
        )

    @property
    def n_layers(self) -> int:
        return self._n_layers

    @property
    def n_experts(self) -> int:
        return self._n_experts

    @property
    def max_slab_bytes(self) -> int:
        return self._max_slab_bytes

    @property
    def staging_ring_bytes(self) -> int:
        return self._staging_bytes

    @property
    def staging_slots(self) -> int:
        return self._staging_slots

    @property
    def fixed_buffers_registered(self) -> bool:
        return self._fixed_bufs

    @property
    def defer_taskrun_enabled(self) -> bool:
        return self._defer_taskrun

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.nc16_warm_engine_close(self._handle)
            self._handle = None

    def __enter__(self) -> "WarmPrefillEngine":
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def all_slab_bytes(self) -> np.ndarray:
        out = np.empty(self._n_layers * self._n_experts, dtype=np.uint32)
        rc = int(
            self._lib.nc16_warm_engine_get_all_slab_bytes(
                self._handle,
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                int(out.size),
            )
        )
        if rc != 0:
            raise RuntimeError(f"nc16_warm_engine_get_all_slab_bytes failed: rc={rc}")
        return out.reshape(self._n_layers, self._n_experts)

    def stream_zero_bubble(
        self,
        topk_ids_all_layers: np.ndarray,
        resident_mask_all_layers: Optional[np.ndarray] = None,
    ) -> WarmPrefillStats:
        ids = np.ascontiguousarray(topk_ids_all_layers, dtype=np.int32)
        if ids.ndim != 3:
            raise ValueError(f"expected [L, B, K], got {ids.shape}")
        L, B, K = ids.shape
        rm_ptr = None
        if resident_mask_all_layers is not None:
            rm = np.ascontiguousarray(resident_mask_all_layers, dtype=np.uint8)
            if rm.shape != (L, self._n_experts):
                raise ValueError(f"resident_mask shape {rm.shape} != {(L, self._n_experts)}")
            rm_ptr = rm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        stats_c = Nc16WarmPrefillStatsC()
        rc = int(
            self._lib.nc16_warm_engine_stream_zero_bubble(
                self._handle,
                ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                int(L),
                int(B),
                int(K),
                rm_ptr,
                ctypes.byref(stats_c),
            )
        )
        if rc != 0:
            raise RuntimeError(f"nc16_warm_engine_stream_zero_bubble failed: rc={rc}")
        return WarmPrefillStats.from_c(stats_c)

    def stream_causal_lookahead(
        self,
        topk_ids_all_layers: np.ndarray,
        resident_mask_all_layers: Optional[np.ndarray] = None,
        pinner: Optional[DualHorizonExpertPinner] = None,
    ) -> WarmPrefillStats:
        ids = np.ascontiguousarray(topk_ids_all_layers, dtype=np.int32)
        if ids.ndim != 3:
            raise ValueError(f"expected [L, B, K], got {ids.shape}")
        L, B, K = ids.shape
        rm_ptr = None
        if resident_mask_all_layers is not None:
            rm = np.ascontiguousarray(resident_mask_all_layers, dtype=np.uint8)
            if rm.shape != (L, self._n_experts):
                raise ValueError(f"resident_mask shape {rm.shape} != {(L, self._n_experts)}")
            rm_ptr = rm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        p_handle = pinner.handle if pinner is not None else ctypes.c_void_p(0)
        stats_c = Nc16WarmPrefillStatsC()
        rc = int(
            self._lib.nc16_warm_engine_stream_causal_lookahead(
                self._handle,
                ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                int(L),
                int(B),
                int(K),
                rm_ptr,
                p_handle,
                ctypes.byref(stats_c),
            )
        )
        if rc != 0:
            raise RuntimeError(f"nc16_warm_engine_stream_causal_lookahead failed: rc={rc}")
        return WarmPrefillStats.from_c(stats_c)

    def run_warm_turn(
        self,
        prompt_ids: np.ndarray,
        full_topk_ids_all_layers: np.ndarray,
        radix_cache: ExactRadixStateCache,
        resident_mask_all_layers: np.ndarray,
        pinner: Optional[DualHorizonExpertPinner] = None,
        mode: str = "zero_bubble",
    ) -> Tuple[Optional[ExactRadixRestored], WarmPrefillStats]:
        """Full warm-prefill turn:
          1. Instant exact Radix prefix match + FP32 GDP & DSA KV restore
             (shrinking B_full -> B_delta with 0.0 drift!).
          2. Zero-bubble or causal-lookahead QD=16 O_DIRECT cold streaming on
             only the B_delta suffix tokens with 0 decode-cache evictions!
        """
        t0 = time.monotonic()
        match = radix_cache.match_prefix(prompt_ids)
        restored: Optional[ExactRadixRestored] = None
        matched_tokens = 0
        if match.found:
            restored = radix_cache.restore(match)
            matched_tokens = match.matched_tokens
        radix_sec = time.monotonic() - t0

        B_full = int(len(prompt_ids))
        delta_ids = full_topk_ids_all_layers[:, matched_tokens:B_full, :]
        B_delta = int(delta_ids.shape[1])

        if B_delta == 0:
            stats = WarmPrefillStats(
                full_prompt_tokens=B_full,
                radix_matched_tokens=matched_tokens,
                delta_tokens=0,
                active_experts=0,
                resident_experts=0,
                cold_experts=0,
                skipped_experts=self._n_layers * self._n_experts,
                token_expert_touches=0,
                resident_token_touches=0,
                cold_bytes_read=0,
                skipped_bytes=0,
                staging_ring_bytes=self._staging_bytes,
                lookahead_submitted=0,
                lookahead_hits=0,
                lookahead_misses=0,
                lookahead_hit_bytes=0,
                lookahead_wasted_bytes=0,
                inter_layer_drains=0,
                submit_and_wait_calls=0,
                wait_cqe_calls=0,
                io_errors=0,
                slab_magic_verified=0,
                decode_cache_evictions_delta=0,
                resident_first_ok=True,
                ascending_offset_ok=True,
                radix_restore_sec=radix_sec,
                plan_sec=0.0,
                wall_sec=0.0,
                io_wait_sec=0.0,
                compute_sec=0.0,
                scatter_sec=0.0,
                cold_gbps=0.0,
                effective_gbps=0.0,
            )
            return restored, stats

        if mode == "causal_lookahead":
            stats = self.stream_causal_lookahead(
                delta_ids, resident_mask_all_layers, pinner=pinner
            )
        else:
            stats = self.stream_zero_bubble(delta_ids, resident_mask_all_layers)

        stats.full_prompt_tokens = B_full
        stats.radix_matched_tokens = matched_tokens
        stats.delta_tokens = B_delta
        stats.radix_restore_sec = radix_sec
        return restored, stats

    def verify_multilayer_parity(
        self,
        topk_ids_all_layers: np.ndarray,
        topk_weights_all_layers: np.ndarray,
        x_in_all_layers: np.ndarray,
        resident_mask_all_layers: Optional[np.ndarray] = None,
        pinner: Optional[DualHorizonExpertPinner] = None,
    ) -> Tuple[int, float, WarmPrefillStats]:
        ids = np.ascontiguousarray(topk_ids_all_layers, dtype=np.int32)
        w = np.ascontiguousarray(topk_weights_all_layers, dtype=np.float32)
        x = np.ascontiguousarray(x_in_all_layers, dtype=np.float32)
        L, B, K = ids.shape
        D = x.shape[2]
        rm_ptr = None
        if resident_mask_all_layers is not None:
            rm = np.ascontiguousarray(resident_mask_all_layers, dtype=np.uint8)
            rm_ptr = rm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        p_handle = pinner.handle if pinner is not None else ctypes.c_void_p(0)
        bit_mm = ctypes.c_uint64(0)
        max_abs = ctypes.c_double(0.0)
        stats_c = Nc16WarmPrefillStatsC()
        rc = int(
            self._lib.nc16_warm_engine_verify_multilayer_parity(
                self._handle,
                ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                w.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                int(L),
                int(B),
                int(K),
                rm_ptr,
                p_handle,
                x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                int(D),
                ctypes.byref(bit_mm),
                ctypes.byref(max_abs),
                ctypes.byref(stats_c),
            )
        )
        if rc != 0:
            raise RuntimeError(f"nc16_warm_engine_verify_multilayer_parity failed: rc={rc}")
        return int(bit_mm.value), float(max_abs.value), WarmPrefillStats.from_c(stats_c)
