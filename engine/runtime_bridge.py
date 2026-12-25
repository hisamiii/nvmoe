"""ctypes bindings for libnc16_runtime_c.so (io_uring, RLS, KV pager, prefix ckpt)
and libnc16_loom_hal.so (pure hrx-loom 0.3.0 event-driven gfx1151 GPU HAL)."""

from __future__ import annotations

import ctypes
import struct
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .config import REPO_ROOT

RUNTIME_C_SO = REPO_ROOT / "runtime" / "build" / "libnc16_runtime_c.so"
LOOM_HAL_SO = REPO_ROOT / "runtime" / "build" / "libnc16_loom_hal.so"

_RUNTIME_LIB: Optional[ctypes.CDLL] = None
_HAL_LIB: Optional[ctypes.CDLL] = None


def f32_to_u64(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def i32_to_u64(v: int) -> int:
    return int(v) & 0xFFFFFFFF


def load_runtime_lib(so_path: Path = RUNTIME_C_SO) -> ctypes.CDLL:
    global _RUNTIME_LIB
    if _RUNTIME_LIB is not None and so_path == RUNTIME_C_SO:
        return _RUNTIME_LIB
    lib = ctypes.CDLL(str(so_path))

    # UringWeightProvider
    lib.nc16_uring_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_uint32]
    lib.nc16_uring_open.restype = ctypes.c_void_p
    lib.nc16_uring_close.argtypes = [ctypes.c_void_p]
    lib.nc16_uring_close.restype = None
    lib.nc16_uring_read_aligned.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_void_p,
    ]
    lib.nc16_uring_read_aligned.restype = ctypes.c_int
    lib.nc16_uring_read_direct.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_void_p,
    ]
    lib.nc16_uring_read_direct.restype = ctypes.c_int
    lib.nc16_uring_read_batch_direct.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_uint32,
    ]
    lib.nc16_uring_read_batch_direct.restype = ctypes.c_int
    lib.nc16_uring_read_embed_row.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_void_p,
    ]
    lib.nc16_uring_read_embed_row.restype = ctypes.c_int
    lib.nc16_uring_get_stats.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.nc16_uring_get_stats.restype = None

    # UnifiedExpertCache
    lib.nc16_cache_create.argtypes = [
        ctypes.c_uint64,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_uint32,
        ctypes.c_int,
    ]
    lib.nc16_cache_create.restype = ctypes.c_void_p
    lib.nc16_cache_destroy.argtypes = [ctypes.c_void_p]
    lib.nc16_cache_destroy.restype = None
    lib.nc16_cache_begin_token.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.nc16_cache_begin_token.restype = None
    lib.nc16_cache_access.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.nc16_cache_access.restype = ctypes.c_int
    lib.nc16_cache_is_resident.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    lib.nc16_cache_is_resident.restype = ctypes.c_int
    lib.nc16_cache_stats.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.nc16_cache_stats.restype = None

    # OnlineGeometricRls
    lib.nc16_rls_create.argtypes = [
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_int,
    ]
    lib.nc16_rls_create.restype = ctypes.c_void_p
    lib.nc16_rls_destroy.argtypes = [ctypes.c_void_p]
    lib.nc16_rls_destroy.restype = None
    lib.nc16_rls_ram_bytes.argtypes = [ctypes.c_void_p]
    lib.nc16_rls_ram_bytes.restype = ctypes.c_uint64
    lib.nc16_rls_predict_layer.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.nc16_rls_predict_layer.restype = None
    lib.nc16_rls_observe_layer.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_uint32,
    ]
    lib.nc16_rls_observe_layer.restype = None
    lib.nc16_rls_wait_bg.argtypes = [ctypes.c_void_p]
    lib.nc16_rls_wait_bg.restype = None

    # SsdKvPager
    lib.nc16_kv_open.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_int,
    ]
    lib.nc16_kv_open.restype = ctypes.c_void_p
    lib.nc16_kv_close.argtypes = [ctypes.c_void_p]
    lib.nc16_kv_close.restype = None
    lib.nc16_kv_append.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
    ]
    lib.nc16_kv_append.restype = ctypes.c_int
    lib.nc16_kv_flush.argtypes = [ctypes.c_void_p]
    lib.nc16_kv_flush.restype = ctypes.c_int
    lib.nc16_kv_gather.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_uint32,
    ]
    lib.nc16_kv_gather.restype = ctypes.c_int
    lib.nc16_kv_stats.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.nc16_kv_stats.restype = None

    # PrefixCheckpointStore
    lib.nc16_ckpt_open.argtypes = [
        ctypes.c_char_p,
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.nc16_ckpt_open.restype = ctypes.c_void_p
    lib.nc16_ckpt_close.argtypes = [ctypes.c_void_p]
    lib.nc16_ckpt_close.restype = None
    lib.nc16_ckpt_save.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_uint64,
    ]
    lib.nc16_ckpt_save.restype = ctypes.c_int
    lib.nc16_ckpt_match.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.nc16_ckpt_match.restype = ctypes.c_int
    lib.nc16_ckpt_restore.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_uint64,
    ]
    lib.nc16_ckpt_restore.restype = ctypes.c_int
    lib.nc16_ckpt_stats.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.nc16_ckpt_stats.restype = None

    if so_path == RUNTIME_C_SO:
        _RUNTIME_LIB = lib
    return lib


def load_hal_lib(so_path: Path = LOOM_HAL_SO) -> ctypes.CDLL:
    global _HAL_LIB
    if _HAL_LIB is not None and so_path == LOOM_HAL_SO:
        return _HAL_LIB
    lib = ctypes.CDLL(str(so_path))

    lib.nc16_hal_open.argtypes = [ctypes.c_char_p]
    lib.nc16_hal_open.restype = ctypes.c_void_p
    lib.nc16_hal_close.argtypes = [ctypes.c_void_p]
    lib.nc16_hal_close.restype = None
    lib.nc16_hal_last_error.argtypes = []
    lib.nc16_hal_last_error.restype = ctypes.c_char_p

    lib.nc16_hal_alloc_buffer.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.nc16_hal_alloc_buffer.restype = ctypes.c_void_p
    lib.nc16_hal_free_buffer.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.nc16_hal_free_buffer.restype = None
    lib.nc16_hal_buffer_size.argtypes = [ctypes.c_void_p]
    lib.nc16_hal_buffer_size.restype = ctypes.c_uint64
    lib.nc16_hal_total_allocated_bytes.argtypes = [ctypes.c_void_p]
    lib.nc16_hal_total_allocated_bytes.restype = ctypes.c_uint64

    lib.nc16_hal_load_hsaco.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.nc16_hal_load_hsaco.restype = ctypes.c_void_p
    lib.nc16_hal_unload_hsaco.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.nc16_hal_unload_hsaco.restype = None
    lib.nc16_hal_lookup_kernel.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_char_p,
    ]
    lib.nc16_hal_lookup_kernel.restype = ctypes.c_void_p
    lib.nc16_hal_kernel_info.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.nc16_hal_kernel_info.restype = ctypes.c_int

    lib.nc16_hal_batch_begin.argtypes = [ctypes.c_void_p]
    lib.nc16_hal_batch_begin.restype = ctypes.c_int
    lib.nc16_hal_batch_barrier.argtypes = [ctypes.c_void_p]
    lib.nc16_hal_batch_barrier.restype = ctypes.c_int
    lib.nc16_hal_batch_dispatch.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_uint32,
        ctypes.c_int,
    ]
    lib.nc16_hal_batch_dispatch.restype = ctypes.c_int
    lib.nc16_hal_batch_submit_async.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.nc16_hal_batch_submit_async.restype = ctypes.c_int
    lib.nc16_hal_wait.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
    lib.nc16_hal_wait.restype = ctypes.c_int
    lib.nc16_hal_batch_submit_and_wait.argtypes = [ctypes.c_void_p]
    lib.nc16_hal_batch_submit_and_wait.restype = ctypes.c_int

    if so_path == LOOM_HAL_SO:
        _HAL_LIB = lib
    return lib


class UringReader:
    """Thin RAII wrapper around C++ UringWeightProvider (event-driven O_DIRECT io_uring)."""

    def __init__(self, path: str | Path, use_o_direct: bool = True, queue_depth: int = 64):
        self._lib = load_runtime_lib()
        self._path = str(path)
        self._handle = self._lib.nc16_uring_open(
            self._path.encode("utf-8"), 1 if use_o_direct else 0, int(queue_depth)
        )
        if not self._handle:
            # Fallback to buffered io_uring if filesystem (e.g. tmpfs) rejects O_DIRECT
            if use_o_direct:
                self._handle = self._lib.nc16_uring_open(
                    self._path.encode("utf-8"), 0, int(queue_depth)
                )
        if not self._handle:
            raise OSError(f"nc16_uring_open failed for {self._path}")

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.nc16_uring_close(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def read_bytes(self, file_offset: int, length: int) -> bytes:
        buf = np.empty(length, dtype=np.uint8)
        rc = int(
            self._lib.nc16_uring_read_aligned(
                self._handle, int(file_offset), int(length), buf.ctypes.data
            )
        )
        if rc != 0:
            raise OSError(f"nc16_uring_read_aligned(off={file_offset}, len={length}) rc={rc}")
        return buf.tobytes()

    def read_into_ptr(self, file_offset: int, length: int, dst_ptr: int, direct: bool = False) -> None:
        if direct and (file_offset & 4095) == 0 and (length & 4095) == 0 and (dst_ptr & 4095) == 0:
            rc = int(self._lib.nc16_uring_read_direct(self._handle, int(file_offset), int(length), ctypes.c_void_p(dst_ptr)))
        else:
            rc = int(self._lib.nc16_uring_read_aligned(self._handle, int(file_offset), int(length), ctypes.c_void_p(dst_ptr)))
        if rc != 0:
            raise OSError(f"uring read(off={file_offset}, len={length}) rc={rc}")

    def read_batch_direct(self, ops: Sequence[Tuple[int, int, int]]) -> None:
        """ops: list of (file_offset, length, dst_aligned_ptr)."""
        n = len(ops)
        if n == 0:
            return
        offs = (ctypes.c_uint64 * n)(*(o[0] for o in ops))
        lens = (ctypes.c_uint64 * n)(*(o[1] for o in ops))
        ptrs = (ctypes.c_void_p * n)(*(ctypes.c_void_p(o[2]) for o in ops))
        rc = int(self._lib.nc16_uring_read_batch_direct(self._handle, offs, lens, ptrs, n))
        if rc != 0:
            raise OSError(f"nc16_uring_read_batch_direct(n={n}) rc={rc}")

    def read_embed_row(
        self, table_base: int, row_index: int, row_stride: int, row_bytes: int
    ) -> np.ndarray:
        buf = np.empty(row_bytes, dtype=np.uint8)
        rc = int(
            self._lib.nc16_uring_read_embed_row(
                self._handle,
                int(table_base),
                int(row_index),
                int(row_stride),
                int(row_bytes),
                buf.ctypes.data,
            )
        )
        if rc != 0:
            raise OSError(f"nc16_uring_read_embed_row(row={row_index}) rc={rc}")
        return buf

    def stats(self) -> dict:
        dr, db, wc, err = (
            ctypes.c_uint64(0),
            ctypes.c_uint64(0),
            ctypes.c_uint64(0),
            ctypes.c_uint64(0),
        )
        self._lib.nc16_uring_get_stats(
            self._handle, ctypes.byref(dr), ctypes.byref(db), ctypes.byref(wc), ctypes.byref(err)
        )
        return {
            "demand_reads": int(dr.value),
            "demand_bytes": int(db.value),
            "wait_cqe_calls": int(wc.value),
            "io_errors": int(err.value),
        }


class ExpertCacheBridge:
    """Wrapper around C++ UnifiedExpertCache (EMA + Online Geometric-Hazard RLS)."""

    def __init__(
        self,
        capacity_bytes: int,
        n_layers: int,
        n_experts: int,
        item_sizes: np.ndarray,
        item_exp: np.ndarray,
        item_layer: np.ndarray,
        policy_ema_rls: bool = True,
    ):
        self._lib = load_runtime_lib()
        sz = np.ascontiguousarray(item_sizes, dtype=np.float64)
        ex = np.ascontiguousarray(item_exp, dtype=np.int32)
        ly = np.ascontiguousarray(item_layer, dtype=np.int32)
        self._handle = self._lib.nc16_cache_create(
            int(capacity_bytes),
            int(n_layers),
            int(n_experts),
            sz.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ex.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ly.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            len(sz),
            1 if policy_ema_rls else 0,
        )
        if not self._handle:
            raise RuntimeError("nc16_cache_create failed")
        self._ev_buf = np.empty(64, dtype=np.int32)
        self._ev_cnt = ctypes.c_uint32(0)

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.nc16_cache_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def begin_token(self, tok: int, pred_scores: Optional[np.ndarray] = None) -> None:
        ptr = None
        if pred_scores is not None:
            self._pred_ref = np.ascontiguousarray(pred_scores, dtype=np.float32)
            ptr = self._pred_ref.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self._lib.nc16_cache_begin_token(self._handle, int(tok), ptr)

    def access(self, item_id: int) -> Tuple[bool, List[int]]:
        hit = int(
            self._lib.nc16_cache_access(
                self._handle,
                int(item_id),
                self._ev_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                len(self._ev_buf),
                ctypes.byref(self._ev_cnt),
            )
        )
        n_ev = min(int(self._ev_cnt.value), len(self._ev_buf))
        evicted = self._ev_buf[:n_ev].tolist() if n_ev > 0 else []
        return bool(hit == 1), evicted

    def is_resident(self, item_id: int) -> bool:
        return bool(self._lib.nc16_cache_is_resident(self._handle, int(item_id)) == 1)

    def stats(self) -> dict:
        h, m, mb, ev, rb = (ctypes.c_uint64(0) for _ in range(5))
        ri = ctypes.c_uint32(0)
        self._lib.nc16_cache_stats(
            self._handle,
            ctypes.byref(h),
            ctypes.byref(m),
            ctypes.byref(mb),
            ctypes.byref(ev),
            ctypes.byref(rb),
            ctypes.byref(ri),
        )
        tot = int(h.value) + int(m.value)
        return {
            "hits": int(h.value),
            "misses": int(m.value),
            "hit_rate": (float(h.value) / tot) if tot > 0 else 0.0,
            "miss_bytes": int(mb.value),
            "evictions": int(ev.value),
            "resident_bytes": int(rb.value),
            "resident_items": int(ri.value),
        }


class RlsBridge:
    """Wrapper around C++ OnlineGeometricRls (36.8 MiB compact fp16 + async Cholesky)."""

    def __init__(self, n_layers: int = 28, n_experts: int = 512, latent_dim: int = 768, async_bg: bool = True):
        self._lib = load_runtime_lib()
        self._n_experts = n_experts
        self._handle = self._lib.nc16_rls_create(
            int(n_layers), int(n_experts), int(latent_dim), 1 if async_bg else 0
        )
        if not self._handle:
            raise RuntimeError("nc16_rls_create failed")

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.nc16_rls_wait_bg(self._handle)
            self._lib.nc16_rls_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    @property
    def ram_bytes(self) -> int:
        return int(self._lib.nc16_rls_ram_bytes(self._handle))

    def predict_layer(self, layer: int, h_t: np.ndarray, out_scores: Optional[np.ndarray] = None) -> np.ndarray:
        hf = np.ascontiguousarray(h_t, dtype=np.float32)
        out = out_scores if out_scores is not None else np.empty(self._n_experts, dtype=np.float32)
        self._lib.nc16_rls_predict_layer(
            self._handle,
            int(layer),
            hf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return out

    def observe_layer(self, layer: int, h_t: np.ndarray, active_experts: np.ndarray) -> None:
        hf = np.ascontiguousarray(h_t, dtype=np.float32)
        ae = np.ascontiguousarray(active_experts, dtype=np.int32)
        self._lib.nc16_rls_observe_layer(
            self._handle,
            int(layer),
            hf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ae.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            len(ae),
        )


class SsdKvBridge:
    """Wrapper around C++ SsdKvPager (SSD-paged FP8 DSA KV ring)."""

    def __init__(
        self,
        kv_path: str | Path,
        ckpt_path: str | Path = "",
        n_dsa_layers: int = 8,
        bytes_per_tok_per_layer: int = 512,
        tokens_per_page: int = 64,
        hot_ram_cap_bytes: int = 128 * 1024 * 1024,
        ssd_ring_cap_bytes: int = 1 * 1024 * 1024 * 1024,
        use_o_direct: bool = True,
    ):
        self._lib = load_runtime_lib()
        self.page_bytes = bytes_per_tok_per_layer * tokens_per_page
        self.tokens_per_page = tokens_per_page
        self._handle = self._lib.nc16_kv_open(
            str(kv_path).encode("utf-8"),
            str(ckpt_path).encode("utf-8") if ckpt_path else b"",
            int(n_dsa_layers),
            int(bytes_per_tok_per_layer),
            int(tokens_per_page),
            int(hot_ram_cap_bytes),
            int(ssd_ring_cap_bytes),
            1 if use_o_direct else 0,
        )
        if not self._handle and use_o_direct:
            self._handle = self._lib.nc16_kv_open(
                str(kv_path).encode("utf-8"),
                str(ckpt_path).encode("utf-8") if ckpt_path else b"",
                int(n_dsa_layers),
                int(bytes_per_tok_per_layer),
                int(tokens_per_page),
                int(hot_ram_cap_bytes),
                int(ssd_ring_cap_bytes),
                0,
            )
        if not self._handle:
            raise OSError(f"nc16_kv_open failed for {kv_path}")

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.nc16_kv_close(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def append_token(self, layer_id: int, token_pos: int, kv_bytes: np.ndarray) -> None:
        arr = np.ascontiguousarray(kv_bytes, dtype=np.uint8)
        rc = int(self._lib.nc16_kv_append(self._handle, int(layer_id), int(token_pos), arr.ctypes.data))
        if rc != 0:
            raise OSError(f"nc16_kv_append(layer={layer_id}, pos={token_pos}) rc={rc}")

    def flush(self) -> None:
        rc = int(self._lib.nc16_kv_flush(self._handle))
        if rc != 0:
            raise OSError(f"nc16_kv_flush rc={rc}")

    def gather_pages(self, layer_ids: Sequence[int], page_indices: Sequence[int], out_ptrs: Sequence[int]) -> None:
        n = len(layer_ids)
        if n == 0:
            return
        ls = (ctypes.c_uint32 * n)(*layer_ids)
        ps = (ctypes.c_uint32 * n)(*page_indices)
        op = (ctypes.c_void_p * n)(*(ctypes.c_void_p(p) for p in out_ptrs))
        rc = int(self._lib.nc16_kv_gather(self._handle, ls, ps, op, n))
        if rc != 0:
            raise OSError(f"nc16_kv_gather(n={n}) rc={rc}")

    def stats(self) -> dict:
        hh, cf, pf, hb = (ctypes.c_uint64(0) for _ in range(4))
        self._lib.nc16_kv_stats(
            self._handle, ctypes.byref(hh), ctypes.byref(cf), ctypes.byref(pf), ctypes.byref(hb)
        )
        return {
            "hot_hits": int(hh.value),
            "cold_fetches": int(cf.value),
            "pages_flushed": int(pf.value),
            "hot_resident_bytes": int(hb.value),
        }


class PrefixCkptBridge:
    """Wrapper around C++ PrefixCheckpointStore (15.1 MiB GDP prefix checkpoints)."""

    def __init__(
        self,
        path: str | Path,
        stride_tokens: int = 128,
        use_o_direct: bool = True,
        truncate: bool = False,
    ):
        self._lib = load_runtime_lib()
        self._handle = self._lib.nc16_ckpt_open(
            str(path).encode("utf-8"),
            int(stride_tokens),
            1 if use_o_direct else 0,
            1 if truncate else 0,
        )
        if not self._handle and use_o_direct:
            self._handle = self._lib.nc16_ckpt_open(
                str(path).encode("utf-8"), int(stride_tokens), 0, 1 if truncate else 0
            )
        if not self._handle:
            raise OSError(f"nc16_ckpt_open failed for {path}")

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.nc16_ckpt_close(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def save(
        self,
        token_ids: Sequence[int],
        gdp_state_bytes: bytes | np.ndarray,
        idx_tail_bytes: Optional[bytes | np.ndarray] = None,
    ) -> None:
        toks = np.ascontiguousarray(token_ids, dtype=np.int32)
        gdp = np.frombuffer(gdp_state_bytes, dtype=np.uint8) if isinstance(gdp_state_bytes, (bytes, bytearray)) else np.ascontiguousarray(gdp_state_bytes, dtype=np.uint8)
        idx_ptr = None
        idx_len = 0
        if idx_tail_bytes is not None and len(idx_tail_bytes) > 0:
            idx = np.frombuffer(idx_tail_bytes, dtype=np.uint8) if isinstance(idx_tail_bytes, (bytes, bytearray)) else np.ascontiguousarray(idx_tail_bytes, dtype=np.uint8)
            idx_ptr = idx.ctypes.data
            idx_len = int(idx.nbytes)
        rc = int(
            self._lib.nc16_ckpt_save(
                self._handle,
                toks.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                len(toks),
                gdp.ctypes.data,
                int(gdp.nbytes),
                idx_ptr,
                idx_len,
            )
        )
        if rc != 0:
            raise OSError(f"nc16_ckpt_save(tokens={len(toks)}) rc={rc}")

    def match(self, token_ids: Sequence[int]) -> Optional[dict]:
        toks = np.ascontiguousarray(token_ids, dtype=np.int32)
        tc = ctypes.c_uint32(0)
        gb = ctypes.c_uint64(0)
        ib = ctypes.c_uint64(0)
        ph = ctypes.c_uint64(0)
        ok = int(
            self._lib.nc16_ckpt_match(
                self._handle,
                toks.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                len(toks),
                ctypes.byref(tc),
                ctypes.byref(gb),
                ctypes.byref(ib),
                ctypes.byref(ph),
            )
        )
        if ok != 1:
            return None
        return {
            "token_count": int(tc.value),
            "gdp_bytes": int(gb.value),
            "idx_bytes": int(ib.value),
            "prefix_hash": int(ph.value),
        }

    def restore(
        self, token_ids: Sequence[int], gdp_bytes: int, idx_bytes: int = 0
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        toks = np.ascontiguousarray(token_ids, dtype=np.int32)
        gdp_out = np.empty(gdp_bytes, dtype=np.uint8)
        idx_out = np.empty(idx_bytes, dtype=np.uint8) if idx_bytes > 0 else None
        rc = int(
            self._lib.nc16_ckpt_restore(
                self._handle,
                toks.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                len(toks),
                gdp_out.ctypes.data,
                gdp_bytes,
                idx_out.ctypes.data if idx_out is not None else None,
                idx_bytes,
            )
        )
        if rc != 0:
            raise OSError(f"nc16_ckpt_restore rc={rc}")
        return gdp_out, idx_out

    def stats(self) -> dict:
        nc, sv, rs = ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint64(0)
        self._lib.nc16_ckpt_stats(
            self._handle, ctypes.byref(nc), ctypes.byref(sv), ctypes.byref(rs)
        )
        return {
            "num_checkpoints": int(nc.value),
            "saved": int(sv.value),
            "restored": int(rs.value),
        }


class HalBuffer:
    """Persistently host-mapped unified GPU/CPU HAL buffer."""

    def __init__(self, hal: "LoomGpuHal", handle: int, host_ptr: int, nbytes: int):
        self._hal = hal
        self.handle = handle
        self.host_ptr = host_ptr
        self.nbytes = nbytes
        self._arr_u8 = np.ctypeslib.as_array(
            ctypes.cast(host_ptr, ctypes.POINTER(ctypes.c_uint8)), shape=(nbytes,)
        )

    def u8(self, offset: int = 0, nbytes: Optional[int] = None) -> np.ndarray:
        end = self.nbytes if nbytes is None else offset + nbytes
        return self._arr_u8[offset:end]

    def f32(self, offset: int = 0, count: Optional[int] = None) -> np.ndarray:
        end = self.nbytes if count is None else offset + count * 4
        return self._arr_u8[offset:end].view(np.float32)

    def i32(self, offset: int = 0, count: Optional[int] = None) -> np.ndarray:
        end = self.nbytes if count is None else offset + count * 4
        return self._arr_u8[offset:end].view(np.int32)

    def u16(self, offset: int = 0, count: Optional[int] = None) -> np.ndarray:
        end = self.nbytes if count is None else offset + count * 2
        return self._arr_u8[offset:end].view(np.uint16)

    def free(self) -> None:
        if self.handle and self._hal._handle:
            self._hal._lib.nc16_hal_free_buffer(self._hal._handle, self.handle)
            self.handle = 0


class LoomGpuHal:
    """Pure hrx-loom 0.3.0 event-driven gfx1151 GPU HAL context (rdna://0?completion_spin_ns=0)."""

    def __init__(self, device_uri: str = "rdna://0?completion_spin_ns=0"):
        self._lib = load_hal_lib()
        self.device_uri = device_uri
        self._handle = self._lib.nc16_hal_open(device_uri.encode("utf-8"))
        if not self._handle:
            err = self._lib.nc16_hal_last_error().decode("utf-8", errors="replace")
            raise RuntimeError(f"nc16_hal_open({device_uri!r}) failed: {err}")
        self._execs: dict[str, int] = {}
        self._kernels: dict[str, int] = {}

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.nc16_hal_close(self._handle)
            self._handle = None
            self._execs.clear()
            self._kernels.clear()

    def __del__(self) -> None:
        self.close()

    def last_error(self) -> str:
        return self._lib.nc16_hal_last_error().decode("utf-8", errors="replace")

    def alloc_buffer(self, byte_length: int, min_alignment: int = 4096) -> HalBuffer:
        host_ptr = ctypes.c_void_p(0)
        h = self._lib.nc16_hal_alloc_buffer(
            self._handle, int(byte_length), int(min_alignment), ctypes.byref(host_ptr)
        )
        if not h:
            raise MemoryError(f"nc16_hal_alloc_buffer({byte_length}) failed: {self.last_error()}")
        return HalBuffer(self, int(h), int(host_ptr.value), int(byte_length))

    @property
    def total_allocated_bytes(self) -> int:
        if not self._handle:
            return 0
        return int(self._lib.nc16_hal_total_allocated_bytes(self._handle))

    def load_hsaco(self, name: str, path: str | Path) -> int:
        h = self._lib.nc16_hal_load_hsaco(self._handle, str(path).encode("utf-8"))
        if not h:
            raise RuntimeError(f"nc16_hal_load_hsaco({path}) failed: {self.last_error()}")
        self._execs[name] = int(h)
        return int(h)

    def lookup_kernel(self, exec_name: str, export_name: str) -> int:
        key = f"{exec_name}:{export_name}"
        if key in self._kernels:
            return self._kernels[key]
        ex = self._execs[exec_name]
        kh = self._lib.nc16_hal_lookup_kernel(
            self._handle, ex, export_name.encode("utf-8")
        )
        if not kh:
            raise RuntimeError(f"nc16_hal_lookup_kernel({export_name}) failed: {self.last_error()}")
        self._kernels[key] = int(kh)
        return int(kh)

    def batch_begin(self) -> None:
        if self._lib.nc16_hal_batch_begin(self._handle) != 0:
            raise RuntimeError(f"nc16_hal_batch_begin failed: {self.last_error()}")

    def batch_barrier(self) -> None:
        if self._lib.nc16_hal_batch_barrier(self._handle) != 0:
            raise RuntimeError(f"nc16_hal_batch_barrier failed: {self.last_error()}")

    def batch_dispatch(
        self,
        kernel_handle: int,
        grid: Tuple[int, int, int],
        scalars: Sequence[int],
        bindings: Sequence[Tuple[HalBuffer, int, int]],
        barrier_after: bool = True,
    ) -> None:
        ns = len(scalars)
        nb = len(bindings)
        s_arr = (ctypes.c_uint64 * ns)(*(int(x) & 0xFFFFFFFFFFFFFFFF for x in scalars)) if ns else None
        b_arr = (ctypes.c_void_p * nb)(*(ctypes.c_void_p(b[0].handle) for b in bindings))
        o_arr = (ctypes.c_uint64 * nb)(*(int(b[1]) for b in bindings))
        l_arr = (ctypes.c_uint64 * nb)(*(int(b[2]) for b in bindings))
        rc = self._lib.nc16_hal_batch_dispatch(
            self._handle,
            kernel_handle,
            int(grid[0]),
            int(grid[1]),
            int(grid[2]),
            s_arr,
            ns,
            b_arr,
            o_arr,
            l_arr,
            nb,
            1 if barrier_after else 0,
        )
        if rc != 0:
            raise RuntimeError(f"nc16_hal_batch_dispatch failed: {self.last_error()}")

    def batch_submit_async(self) -> int:
        sig = ctypes.c_uint64(0)
        if self._lib.nc16_hal_batch_submit_async(self._handle, ctypes.byref(sig)) != 0:
            raise RuntimeError(f"nc16_hal_batch_submit_async failed: {self.last_error()}")
        return int(sig.value)

    def wait(self, signal_val: int) -> None:
        if self._lib.nc16_hal_wait(self._handle, int(signal_val)) != 0:
            raise RuntimeError(f"nc16_hal_wait({signal_val}) failed: {self.last_error()}")

    def batch_submit_and_wait(self) -> None:
        if self._lib.nc16_hal_batch_submit_and_wait(self._handle) != 0:
            raise RuntimeError(f"nc16_hal_batch_submit_and_wait failed: {self.last_error()}")
