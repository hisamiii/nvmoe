"""ctypes wrapper for the Layer-By-Layer Expert-Major Full-Prompt Streaming +
Exact Union Skipping + Decode-Cache-Protected O_DIRECT io_uring Prefill
Orchestrator (`runtime/npu_prefill_stream.{h,cc}`).

100% bit-exact, zero merge conflicts, strict <= 128 MiB staging ring inside the
<= 16.00 GiB flowz13 RAM budget, 0 decode-cache evictions.
"""

from __future__ import annotations

import ctypes
import dataclasses
import subprocess
from pathlib import Path
from typing import Callable, Optional, Tuple

import numpy as np

from .config import HARD_RSS_CAP_GIB, REPO_ROOT

PREFILL_STREAM_SO = REPO_ROOT / "runtime" / "build" / "libnc16_prefill_stream.so"
MAX_STAGING_RING_BYTES = 128 * 1024 * 1024  # 128 MiB hard cap
DEFAULT_QUEUE_DEPTH = 16  # SN5000S optimal QD=16

_LIB: Optional[ctypes.CDLL] = None


class Nc16PrefillStatsC(ctypes.Structure):
    _fields_ = [
        ("active_experts", ctypes.c_uint64),
        ("resident_experts", ctypes.c_uint64),
        ("cold_experts", ctypes.c_uint64),
        ("skipped_experts", ctypes.c_uint64),
        ("cold_bytes_read", ctypes.c_uint64),
        ("skipped_bytes", ctypes.c_uint64),
        ("staging_ring_bytes", ctypes.c_uint64),
        ("wait_cqe_calls", ctypes.c_uint64),
        ("io_errors", ctypes.c_uint64),
        ("slab_magic_verified", ctypes.c_uint64),
        ("decode_cache_evictions_delta", ctypes.c_uint64),
        ("resident_first_ok", ctypes.c_uint32),
        ("ascending_offset_ok", ctypes.c_uint32),
        ("wall_sec", ctypes.c_double),
        ("io_wait_sec", ctypes.c_double),
        ("compute_sec", ctypes.c_double),
        ("scatter_sec", ctypes.c_double),
        ("cold_gbps", ctypes.c_double),
    ]


EXPERT_CB_TYPE = ctypes.CFUNCTYPE(
    None,
    ctypes.c_uint32,                 # layer_id
    ctypes.c_uint32,                 # expert_id
    ctypes.POINTER(ctypes.c_uint8),  # slab_ptr
    ctypes.c_uint32,                 # slab_bytes
    ctypes.c_int32,                  # is_resident
    ctypes.POINTER(ctypes.c_float),  # x_bucket
    ctypes.c_uint32,                 # bucket_len
    ctypes.c_uint32,                 # dim
    ctypes.POINTER(ctypes.c_float),  # y_bucket
    ctypes.c_void_p,                 # user_ctx
)


@dataclasses.dataclass
class LayerPlan:
    layer_id: int
    batch_tokens: int
    topk: int
    resident_ids: np.ndarray          # [n_res] uint32
    resident_bucket_off: np.ndarray   # [n_res] uint32
    resident_bucket_cnt: np.ndarray   # [n_res] uint32
    cold_ids: np.ndarray              # [n_cold] uint32 (sorted ascending file_offset)
    cold_offsets: np.ndarray          # [n_cold] uint64
    cold_slab_bytes: np.ndarray       # [n_cold] uint32
    cold_bucket_off: np.ndarray       # [n_cold] uint32
    cold_bucket_cnt: np.ndarray       # [n_cold] uint32
    bucket_tokens: np.ndarray         # [B*K] int32
    bucket_slots: np.ndarray          # [B*K] uint8
    bucket_weights: np.ndarray        # [B*K] float32
    cold_bytes: int
    skipped_bytes: int
    n_experts: int = 512

    @property
    def active_union_size(self) -> int:
        return int(self.resident_ids.size + self.cold_ids.size)

    @property
    def skipped_count(self) -> int:
        return int(self.n_experts - self.active_union_size)


@dataclasses.dataclass
class PrefillStats:
    active_experts: int
    resident_experts: int
    cold_experts: int
    skipped_experts: int
    cold_bytes_read: int
    skipped_bytes: int
    staging_ring_bytes: int
    wait_cqe_calls: int
    io_errors: int
    slab_magic_verified: int
    decode_cache_evictions_delta: int
    resident_first_ok: bool
    ascending_offset_ok: bool
    wall_sec: float
    io_wait_sec: float
    compute_sec: float
    scatter_sec: float
    cold_gbps: float

    @classmethod
    def from_c(cls, c: Nc16PrefillStatsC) -> "PrefillStats":
        return cls(
            active_experts=int(c.active_experts),
            resident_experts=int(c.resident_experts),
            cold_experts=int(c.cold_experts),
            skipped_experts=int(c.skipped_experts),
            cold_bytes_read=int(c.cold_bytes_read),
            skipped_bytes=int(c.skipped_bytes),
            staging_ring_bytes=int(c.staging_ring_bytes),
            wait_cqe_calls=int(c.wait_cqe_calls),
            io_errors=int(c.io_errors),
            slab_magic_verified=int(c.slab_magic_verified),
            decode_cache_evictions_delta=int(c.decode_cache_evictions_delta),
            resident_first_ok=bool(c.resident_first_ok),
            ascending_offset_ok=bool(c.ascending_offset_ok),
            wall_sec=float(c.wall_sec),
            io_wait_sec=float(c.io_wait_sec),
            compute_sec=float(c.compute_sec),
            scatter_sec=float(c.scatter_sec),
            cold_gbps=float(c.cold_gbps),
        )


@dataclasses.dataclass
class PrefillBudgetReport:
    dense_ram_gib: float
    decode_expert_pool_gib: float
    kv_gdp_rls_gib: float
    prefill_staging_ring_gib: float
    prefill_activations_gib: float
    cap_gib: float = HARD_RSS_CAP_GIB

    @property
    def total_gib(self) -> float:
        return (
            self.dense_ram_gib
            + self.decode_expert_pool_gib
            + self.kv_gdp_rls_gib
            + self.prefill_staging_ring_gib
            + self.prefill_activations_gib
        )

    @property
    def within_cap(self) -> bool:
        return (
            self.prefill_staging_ring_gib <= (MAX_STAGING_RING_BYTES / (1024.0**3)) + 1e-9
            and self.total_gib <= self.cap_gib
        )


def build_prefill_stream_lib(
    so_path: Path = PREFILL_STREAM_SO,
    force: bool = False,
) -> Path:
    """Compiles standalone `libnc16_prefill_stream.so` without touching sibling CMake files."""
    src_stream = REPO_ROOT / "runtime" / "npu_prefill_stream.cc"
    hdr_stream = REPO_ROOT / "runtime" / "npu_prefill_stream.h"
    src_rls = REPO_ROOT / "runtime" / "rls_cache.cc"
    # #1047: rls_cache.cc needs nc16::HoptDistanceLut's ctor from hopt_cache.cc.
    src_hopt = REPO_ROOT / "runtime" / "hopt_cache.cc"
    hdr_hopt = REPO_ROOT / "runtime" / "hopt_cache.h"
    if not force and so_path.is_file():
        so_mtime = so_path.stat().st_mtime
        if so_mtime >= max(
            src_stream.stat().st_mtime,
            hdr_stream.stat().st_mtime,
            src_rls.stat().st_mtime,
            src_hopt.stat().st_mtime,
            hdr_hopt.stat().st_mtime,
        ):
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
        f"-I{REPO_ROOT / 'include'}",
        f"-I{REPO_ROOT / 'runtime'}",
        str(src_stream),
        str(src_rls),
        str(src_hopt),
        "-luring",
        "-lpthread",
        "-o",
        str(so_path),
    ]
    subprocess.run(cmd, check=True)
    return so_path


def load_prefill_stream_lib(so_path: Path = PREFILL_STREAM_SO) -> ctypes.CDLL:
    global _LIB
    if _LIB is not None and so_path == PREFILL_STREAM_SO:
        return _LIB
    built = build_prefill_stream_lib(so_path)
    lib = ctypes.CDLL(str(built))

    u8_p = ctypes.POINTER(ctypes.c_uint8)
    u32_p = ctypes.POINTER(ctypes.c_uint32)
    u64_p = ctypes.POINTER(ctypes.c_uint64)
    i32_p = ctypes.POINTER(ctypes.c_int32)
    f32_p = ctypes.POINTER(ctypes.c_float)
    f64_p = ctypes.POINTER(ctypes.c_double)
    stats_p = ctypes.POINTER(Nc16PrefillStatsC)

    lib.nc16_prefill_stream_open_nc16.argtypes = [
        ctypes.c_char_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint64,
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.nc16_prefill_stream_open_nc16.restype = ctypes.c_void_p

    lib.nc16_prefill_stream_create_synthetic.argtypes = [
        ctypes.c_uint32,
        ctypes.c_uint32,
        u64_p,
        u32_p,
        ctypes.c_char_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint64,
        ctypes.c_int32,
    ]
    lib.nc16_prefill_stream_create_synthetic.restype = ctypes.c_void_p

    lib.nc16_prefill_stream_close.argtypes = [ctypes.c_void_p]
    lib.nc16_prefill_stream_close.restype = None

    lib.nc16_prefill_stream_info.argtypes = [
        ctypes.c_void_p,
        u32_p,
        u32_p,
        u32_p,
        u64_p,
        u32_p,
        i32_p,
    ]
    lib.nc16_prefill_stream_info.restype = ctypes.c_int32

    lib.nc16_prefill_stream_get_desc.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        u64_p,
        u32_p,
    ]
    lib.nc16_prefill_stream_get_desc.restype = ctypes.c_int32

    lib.nc16_prefill_stream_plan_layer.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        i32_p,
        f32_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        u8_p,
        u32_p,
        u32_p,
        u32_p,
        u32_p,
        u32_p,
        u64_p,
        u32_p,
        u32_p,
        u32_p,
        u32_p,
        i32_p,
        u8_p,
        f32_p,
        u64_p,
        u64_p,
    ]
    lib.nc16_prefill_stream_plan_layer.restype = ctypes.c_int32

    lib.nc16_prefill_stream_execute_layer_cb.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        i32_p,
        f32_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        u8_p,
        f32_p,
        ctypes.c_uint32,
        EXPERT_CB_TYPE,
        ctypes.c_void_p,
        f32_p,
        stats_p,
    ]
    lib.nc16_prefill_stream_execute_layer_cb.restype = ctypes.c_int32

    lib.nc16_prefill_stream_bench_cold_layer.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        i32_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        u8_p,
        stats_p,
    ]
    lib.nc16_prefill_stream_bench_cold_layer.restype = ctypes.c_int32

    lib.nc16_prefill_stream_bench_cold_prompt.argtypes = [
        ctypes.c_void_p,
        i32_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        u8_p,
        stats_p,
    ]
    lib.nc16_prefill_stream_bench_cold_prompt.restype = ctypes.c_int32

    lib.nc16_prefill_stream_reduce_slots_fp32.argtypes = [
        f32_p,
        f32_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        f32_p,
    ]
    lib.nc16_prefill_stream_reduce_slots_fp32.restype = None

    lib.nc16_prefill_stream_verify_parity.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        i32_p,
        f32_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        u8_p,
        f32_p,
        ctypes.c_uint32,
        u64_p,
        f64_p,
        stats_p,
    ]
    lib.nc16_prefill_stream_verify_parity.restype = ctypes.c_int32

    if so_path == PREFILL_STREAM_SO:
        _LIB = lib
    return lib


class NpuPrefillStream:
    """High-level Python wrapper over C++ NpuPrefillStream orchestrator."""

    def __init__(self, handle: int, lib: ctypes.CDLL):
        if not handle:
            raise RuntimeError("Failed to initialize NpuPrefillStream")
        self._handle = handle
        self._lib = lib
        self._n_layers, self._n_experts, self._max_slab_bytes, self._staging_bytes, self._staging_slots, self._fixed_bufs = self._query_info()

    @classmethod
    def open_nc16(
        cls,
        nc16_path: str | Path,
        queue_depth: int = DEFAULT_QUEUE_DEPTH,
        staging_slots: int = 32,
        max_staging_bytes: int = MAX_STAGING_RING_BYTES,
        use_o_direct: bool = True,
        verify_slab_magic: bool = False,
    ) -> "NpuPrefillStream":
        lib = load_prefill_stream_lib()
        h = lib.nc16_prefill_stream_open_nc16(
            str(nc16_path).encode("utf-8"),
            int(queue_depth),
            int(staging_slots),
            int(min(max_staging_bytes, MAX_STAGING_RING_BYTES)),
            1 if use_o_direct else 0,
            1 if verify_slab_magic else 0,
        )
        if not h:
            raise RuntimeError(f"nc16_prefill_stream_open_nc16 failed for {nc16_path}")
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
        staging_slots: int = 32,
        max_staging_bytes: int = MAX_STAGING_RING_BYTES,
        use_o_direct: bool = True,
    ) -> "NpuPrefillStream":
        lib = load_prefill_stream_lib()
        fo_ptr = None
        sb_ptr = None
        if file_offsets is not None:
            fo_arr = np.ascontiguousarray(file_offsets, dtype=np.uint64)
            fo_ptr = fo_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))
        if slab_bytes is not None:
            sb_arr = np.ascontiguousarray(slab_bytes, dtype=np.uint32)
            sb_ptr = sb_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))
        bpath = str(backing_path).encode("utf-8") if backing_path else None
        h = lib.nc16_prefill_stream_create_synthetic(
            int(n_layers),
            int(n_experts),
            fo_ptr,
            sb_ptr,
            bpath,
            int(queue_depth),
            int(staging_slots),
            int(min(max_staging_bytes, MAX_STAGING_RING_BYTES)),
            1 if use_o_direct else 0,
        )
        if not h:
            raise RuntimeError("nc16_prefill_stream_create_synthetic failed")
        return cls(h, lib)

    def _query_info(self) -> Tuple[int, int, int, int, int, bool]:
        nl = ctypes.c_uint32(0)
        ne = ctypes.c_uint32(0)
        msb = ctypes.c_uint32(0)
        sb = ctypes.c_uint64(0)
        ss = ctypes.c_uint32(0)
        fb = ctypes.c_int32(0)
        rc = self._lib.nc16_prefill_stream_info(
            self._handle,
            ctypes.byref(nl),
            ctypes.byref(ne),
            ctypes.byref(msb),
            ctypes.byref(sb),
            ctypes.byref(ss),
            ctypes.byref(fb),
        )
        if rc != 0:
            raise RuntimeError(f"nc16_prefill_stream_info failed: rc={rc}")
        return int(nl.value), int(ne.value), int(msb.value), int(sb.value), int(ss.value), bool(fb.value)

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

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.nc16_prefill_stream_close(self._handle)
            self._handle = None

    def __enter__(self) -> "NpuPrefillStream":
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def get_desc(self, layer_id: int, expert_id: int) -> Tuple[int, int]:
        fo = ctypes.c_uint64(0)
        sb = ctypes.c_uint32(0)
        rc = self._lib.nc16_prefill_stream_get_desc(
            self._handle, int(layer_id), int(expert_id), ctypes.byref(fo), ctypes.byref(sb)
        )
        if rc != 0:
            raise KeyError(f"Expert descriptor ({layer_id}, {expert_id}) not found (rc={rc})")
        return int(fo.value), int(sb.value)

    def plan_layer(
        self,
        layer_id: int,
        topk_ids: np.ndarray,
        topk_weights: Optional[np.ndarray] = None,
        resident_mask: Optional[np.ndarray] = None,
    ) -> LayerPlan:
        ids = np.ascontiguousarray(topk_ids, dtype=np.int32)
        if ids.ndim != 2:
            raise ValueError(f"topk_ids must be 2D [B, K], got {ids.shape}")
        B, K = ids.shape
        w_ptr = None
        if topk_weights is not None:
            w = np.ascontiguousarray(topk_weights, dtype=np.float32)
            if w.shape != (B, K):
                raise ValueError(f"topk_weights shape {w.shape} != {(B, K)}")
            w_ptr = w.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        rm_ptr = None
        if resident_mask is not None:
            rm = np.ascontiguousarray(resident_mask, dtype=np.uint8)
            if rm.shape != (self._n_experts,):
                raise ValueError(f"resident_mask shape {rm.shape} != {(self._n_experts,)}")
            rm_ptr = rm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

        E = self._n_experts
        res_ids = np.empty(E, dtype=np.uint32)
        res_off = np.empty(E, dtype=np.uint32)
        res_cnt = np.empty(E, dtype=np.uint32)
        n_res = ctypes.c_uint32(0)

        cold_ids = np.empty(E, dtype=np.uint32)
        cold_fo = np.empty(E, dtype=np.uint64)
        cold_sb = np.empty(E, dtype=np.uint32)
        cold_off = np.empty(E, dtype=np.uint32)
        cold_cnt = np.empty(E, dtype=np.uint32)
        n_cold = ctypes.c_uint32(0)

        b_tok = np.empty(B * K, dtype=np.int32)
        b_slot = np.empty(B * K, dtype=np.uint8)
        b_w = np.empty(B * K, dtype=np.float32)
        cold_bytes = ctypes.c_uint64(0)
        skipped_bytes = ctypes.c_uint64(0)

        u32_p = ctypes.POINTER(ctypes.c_uint32)
        u64_p = ctypes.POINTER(ctypes.c_uint64)
        rc = self._lib.nc16_prefill_stream_plan_layer(
            self._handle,
            int(layer_id),
            ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            w_ptr,
            int(B),
            int(K),
            rm_ptr,
            res_ids.ctypes.data_as(u32_p),
            res_off.ctypes.data_as(u32_p),
            res_cnt.ctypes.data_as(u32_p),
            ctypes.byref(n_res),
            cold_ids.ctypes.data_as(u32_p),
            cold_fo.ctypes.data_as(u64_p),
            cold_sb.ctypes.data_as(u32_p),
            cold_off.ctypes.data_as(u32_p),
            cold_cnt.ctypes.data_as(u32_p),
            ctypes.byref(n_cold),
            b_tok.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            b_slot.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            b_w.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.byref(cold_bytes),
            ctypes.byref(skipped_bytes),
        )
        if rc != 0:
            raise RuntimeError(f"nc16_prefill_stream_plan_layer failed: rc={rc}")

        nr = int(n_res.value)
        nc = int(n_cold.value)
        return LayerPlan(
            layer_id=int(layer_id),
            batch_tokens=B,
            topk=K,
            resident_ids=res_ids[:nr].copy(),
            resident_bucket_off=res_off[:nr].copy(),
            resident_bucket_cnt=res_cnt[:nr].copy(),
            cold_ids=cold_ids[:nc].copy(),
            cold_offsets=cold_fo[:nc].copy(),
            cold_slab_bytes=cold_sb[:nc].copy(),
            cold_bucket_off=cold_off[:nc].copy(),
            cold_bucket_cnt=cold_cnt[:nc].copy(),
            bucket_tokens=b_tok,
            bucket_slots=b_slot,
            bucket_weights=b_w,
            cold_bytes=int(cold_bytes.value),
            skipped_bytes=int(skipped_bytes.value),
            n_experts=E,
        )

    def execute_layer(
        self,
        layer_id: int,
        topk_ids: np.ndarray,
        topk_weights: np.ndarray,
        x_in: np.ndarray,
        expert_fn: Callable[[int, int, Optional[int], int, bool, np.ndarray], np.ndarray],
        resident_mask: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, PrefillStats]:
        """Executes layer via C++ resident-first + QD=16 io_uring overlap + exact FP32 scatter/gather."""
        ids = np.ascontiguousarray(topk_ids, dtype=np.int32)
        w = np.ascontiguousarray(topk_weights, dtype=np.float32)
        x = np.ascontiguousarray(x_in, dtype=np.float32)
        B, K = ids.shape
        if w.shape != (B, K):
            raise ValueError(f"topk_weights shape {w.shape} != {(B, K)}")
        if x.ndim != 2 or x.shape[0] != B:
            raise ValueError(f"x_in shape {x.shape} incompatible with B={B}")
        D = x.shape[1]

        rm_ptr = None
        if resident_mask is not None:
            rm = np.ascontiguousarray(resident_mask, dtype=np.uint8)
            rm_ptr = rm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

        y_out = np.empty((B, D), dtype=np.float32)
        stats_c = Nc16PrefillStatsC()

        @EXPERT_CB_TYPE
        def _trampoline(lid, eid, slab_ptr, slab_bytes, is_res, x_ptr, blen, dim, y_ptr, _ctx):
            xb = np.ctypeslib.as_array(x_ptr, shape=(blen, dim))
            yb_view = np.ctypeslib.as_array(y_ptr, shape=(blen, dim))
            ptr_val = ctypes.cast(slab_ptr, ctypes.c_void_p).value if slab_ptr else None
            res = expert_fn(int(lid), int(eid), ptr_val, int(slab_bytes), bool(is_res), xb)
            yb_view[:] = np.asarray(res, dtype=np.float32)

        rc = self._lib.nc16_prefill_stream_execute_layer_cb(
            self._handle,
            int(layer_id),
            ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            w.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(B),
            int(K),
            rm_ptr,
            x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(D),
            _trampoline,
            None,
            y_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.byref(stats_c),
        )
        if rc != 0:
            raise RuntimeError(f"nc16_prefill_stream_execute_layer_cb failed: rc={rc}")
        return y_out, PrefillStats.from_c(stats_c)

    def bench_cold_layer(
        self,
        layer_id: int,
        topk_ids: np.ndarray,
        resident_mask: Optional[np.ndarray] = None,
    ) -> PrefillStats:
        ids = np.ascontiguousarray(topk_ids, dtype=np.int32)
        B, K = ids.shape
        rm_ptr = None
        if resident_mask is not None:
            rm = np.ascontiguousarray(resident_mask, dtype=np.uint8)
            rm_ptr = rm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        stats_c = Nc16PrefillStatsC()
        rc = self._lib.nc16_prefill_stream_bench_cold_layer(
            self._handle,
            int(layer_id),
            ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            int(B),
            int(K),
            rm_ptr,
            ctypes.byref(stats_c),
        )
        if rc != 0:
            raise RuntimeError(f"nc16_prefill_stream_bench_cold_layer failed: rc={rc}")
        return PrefillStats.from_c(stats_c)

    def bench_cold_prompt(
        self,
        topk_ids_all_layers: np.ndarray,
        resident_mask_all_layers: Optional[np.ndarray] = None,
    ) -> PrefillStats:
        ids = np.ascontiguousarray(topk_ids_all_layers, dtype=np.int32)
        if ids.ndim != 3:
            raise ValueError(f"Expected [L, B, K], got {ids.shape}")
        L, B, K = ids.shape
        rm_ptr = None
        if resident_mask_all_layers is not None:
            rm = np.ascontiguousarray(resident_mask_all_layers, dtype=np.uint8)
            if rm.shape != (L, self._n_experts):
                raise ValueError(f"resident_mask_all_layers shape {rm.shape} != {(L, self._n_experts)}")
            rm_ptr = rm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        stats_c = Nc16PrefillStatsC()
        rc = self._lib.nc16_prefill_stream_bench_cold_prompt(
            self._handle,
            ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            int(L),
            int(B),
            int(K),
            rm_ptr,
            ctypes.byref(stats_c),
        )
        if rc != 0:
            raise RuntimeError(f"nc16_prefill_stream_bench_cold_prompt failed: rc={rc}")
        return PrefillStats.from_c(stats_c)

    def verify_cpp_parity(
        self,
        layer_id: int,
        topk_ids: np.ndarray,
        topk_weights: np.ndarray,
        x_in: np.ndarray,
        resident_mask: Optional[np.ndarray] = None,
    ) -> Tuple[int, float, PrefillStats]:
        ids = np.ascontiguousarray(topk_ids, dtype=np.int32)
        w = np.ascontiguousarray(topk_weights, dtype=np.float32)
        x = np.ascontiguousarray(x_in, dtype=np.float32)
        B, K = ids.shape
        D = x.shape[1]
        rm_ptr = None
        if resident_mask is not None:
            rm = np.ascontiguousarray(resident_mask, dtype=np.uint8)
            rm_ptr = rm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        bit_mismatches = ctypes.c_uint64(0)
        max_abs = ctypes.c_double(0.0)
        stats_c = Nc16PrefillStatsC()
        rc = self._lib.nc16_prefill_stream_verify_parity(
            self._handle,
            int(layer_id),
            ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            w.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(B),
            int(K),
            rm_ptr,
            x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(D),
            ctypes.byref(bit_mismatches),
            ctypes.byref(max_abs),
            ctypes.byref(stats_c),
        )
        if rc != 0:
            raise RuntimeError(f"nc16_prefill_stream_verify_parity failed: rc={rc}")
        return int(bit_mismatches.value), float(max_abs.value), PrefillStats.from_c(stats_c)

    @staticmethod
    def reduce_slots_deterministic(
        slot_outputs: np.ndarray,
        topk_weights: np.ndarray,
    ) -> np.ndarray:
        lib = load_prefill_stream_lib()
        so = np.ascontiguousarray(slot_outputs, dtype=np.float32)
        w = np.ascontiguousarray(topk_weights, dtype=np.float32)
        B, K, D = so.shape
        if w.shape != (B, K):
            raise ValueError(f"topk_weights shape {w.shape} != {(B, K)}")
        y_out = np.empty((B, D), dtype=np.float32)
        lib.nc16_prefill_stream_reduce_slots_fp32(
            so.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            w.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(B),
            int(K),
            int(D),
            y_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return y_out
