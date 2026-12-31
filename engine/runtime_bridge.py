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
DECODE_SO = REPO_ROOT / "runtime" / "build" / "libnc16_decode.so"

_RUNTIME_LIB: Optional[ctypes.CDLL] = None
_HAL_LIB: Optional[ctypes.CDLL] = None
_DECODE_LIB: Optional[ctypes.CDLL] = None


def f32_to_u64(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def i32_to_u64(v: int) -> int:
    return int(v) & 0xFFFFFFFF


def alloc_aligned_u8(nbytes: int, alignment: int = 4096) -> Tuple[np.ndarray, np.ndarray]:
    """Allocates a contiguous uint8 numpy view strictly aligned to `alignment` bytes (e.g. 4096B O_DIRECT).
    Caller must keep `base` alive for as long as `view` is used."""
    if nbytes <= 0:
        empty = np.empty(0, dtype=np.uint8)
        return empty, empty
    base = np.empty(nbytes + alignment, dtype=np.uint8)
    addr = int(base.ctypes.data)
    rem = addr % alignment
    off = 0 if rem == 0 else (alignment - rem)
    view = base[off : off + nbytes]
    assert (int(view.ctypes.data) % alignment) == 0
    return base, view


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
    lib.nc16_cache_create_v5.argtypes = [
        ctypes.c_uint64,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_uint32,
        ctypes.c_int64,
    ]
    lib.nc16_cache_create_v5.restype = ctypes.c_void_p
    lib.nc16_cache_destroy.argtypes = [ctypes.c_void_p]
    lib.nc16_cache_destroy.restype = None
    if hasattr(lib, "nc16_cache_set_eviction_guidance"):
        lib.nc16_cache_set_eviction_guidance.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32,
        ]
        lib.nc16_cache_set_eviction_guidance.restype = None
    if hasattr(lib, "nc16_cache_set_eviction_guidance_weight"):
        lib.nc16_cache_set_eviction_guidance_weight.argtypes = [
            ctypes.c_void_p,
            ctypes.c_double,
        ]
        lib.nc16_cache_set_eviction_guidance_weight.restype = None
    lib.nc16_cache_begin_token.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.nc16_cache_begin_token.restype = None
    lib.nc16_cache_update_layer_preds.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.nc16_cache_update_layer_preds.restype = None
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
    lib.nc16_rls_create_v5.argtypes = [
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_int,
    ]
    lib.nc16_rls_create_v5.restype = ctypes.c_void_p
    lib.nc16_rls_destroy.argtypes = [ctypes.c_void_p]
    lib.nc16_rls_destroy.restype = None
    lib.nc16_rls_ram_bytes.argtypes = [ctypes.c_void_p]
    lib.nc16_rls_ram_bytes.restype = ctypes.c_uint64
    lib.nc16_rls_working_set_bytes.argtypes = [ctypes.c_void_p]
    lib.nc16_rls_working_set_bytes.restype = ctypes.c_uint64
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
    lib.nc16_rls_end_token.argtypes = [ctypes.c_void_p]
    lib.nc16_rls_end_token.restype = None

    lib.nc16_rls_solve_count.argtypes = [ctypes.c_void_p]
    lib.nc16_rls_solve_count.restype = ctypes.c_uint64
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
    lib.nc16_kv_append_with_idx.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.nc16_kv_append_with_idx.restype = ctypes.c_int
    lib.nc16_kv_get_page_canopy.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.nc16_kv_get_page_canopy.restype = ctypes.c_int
    lib.nc16_kv_select_topk.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.nc16_kv_select_topk.restype = ctypes.c_int
    lib.nc16_kv_gather_tokens.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint32,
        ctypes.c_void_p,
    ]
    lib.nc16_kv_gather_tokens.restype = ctypes.c_int
    lib.nc16_kv_reset_indexer.argtypes = [ctypes.c_void_p]
    lib.nc16_kv_reset_indexer.restype = None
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
    lib.nc16_kv_stats_ext.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.nc16_kv_stats_ext.restype = None

    # Direct DsaExactPruner & F11/F12 exact conversion checks
    lib.nc16_fp8_e4m3_to_f32_c.argtypes = [ctypes.c_uint8]
    lib.nc16_fp8_e4m3_to_f32_c.restype = ctypes.c_float
    lib.nc16_f64_to_f16_round_up_c.argtypes = [ctypes.c_double]
    lib.nc16_f64_to_f16_round_up_c.restype = ctypes.c_uint16
    lib.nc16_f16_to_f32_c.argtypes = [ctypes.c_uint16]
    lib.nc16_f16_to_f32_c.restype = ctypes.c_float
    lib.nc16_dsa_canopy_build_page_c.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.nc16_dsa_canopy_build_page_c.restype = ctypes.c_int
    lib.nc16_dsa_prune_topk_c.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.nc16_dsa_prune_topk_c.restype = ctypes.c_int
    lib.nc16_dsa_bruteforce_topk_c.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.nc16_dsa_bruteforce_topk_c.restype = ctypes.c_int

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
    lib.nc16_hal_alloc_direct_io_buffer.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.nc16_hal_alloc_direct_io_buffer.restype = ctypes.c_void_p
    lib.nc16_hal_free_buffer.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.nc16_hal_free_buffer.restype = None
    lib.nc16_hal_buffer_size.argtypes = [ctypes.c_void_p]
    lib.nc16_hal_buffer_size.restype = ctypes.c_uint64
    lib.nc16_hal_buffer_host_ptr.argtypes = [ctypes.c_void_p]
    lib.nc16_hal_buffer_host_ptr.restype = ctypes.c_void_p
    lib.nc16_hal_total_allocated_bytes.argtypes = [ctypes.c_void_p]
    lib.nc16_hal_total_allocated_bytes.restype = ctypes.c_uint64
    lib.nc16_hal_total_imported_bytes.argtypes = [ctypes.c_void_p]
    lib.nc16_hal_total_imported_bytes.restype = ctypes.c_uint64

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
    """Wrapper around C++ UnifiedExpertCache (EMA / v5 Dual-EMA + Online Geometric-Hazard RLS)."""

    def __init__(
        self,
        capacity_bytes: int,
        n_layers: int,
        n_experts: int,
        item_sizes: np.ndarray,
        item_exp: np.ndarray,
        item_layer: np.ndarray,
        policy_ema_rls: bool = True,
        use_v5_dual_ema: bool = False,
        burst_guard_reqs: int = 2240,
    ):
        self._lib = load_runtime_lib()
        self.use_v5_dual_ema = bool(use_v5_dual_ema)
        self.burst_guard_reqs = int(burst_guard_reqs)
        sz = np.ascontiguousarray(item_sizes, dtype=np.float64)
        ex = np.ascontiguousarray(item_exp, dtype=np.int32)
        ly = np.ascontiguousarray(item_layer, dtype=np.int32)
        if use_v5_dual_ema:
            self._handle = self._lib.nc16_cache_create_v5(
                int(capacity_bytes),
                int(n_layers),
                int(n_experts),
                sz.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ex.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ly.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                len(sz),
                int(burst_guard_reqs),
            )
        else:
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

    def update_layer_preds(self, layer: int, pred_scores: Optional[np.ndarray]) -> None:
        ptr = None
        if pred_scores is not None:
            self._pred_ref = np.ascontiguousarray(pred_scores, dtype=np.float32)
            ptr = self._pred_ref.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self._lib.nc16_cache_update_layer_preds(self._handle, int(layer), ptr)

    def set_eviction_guidance(self, scores: Optional[np.ndarray]) -> None:
        if not hasattr(self._lib, "nc16_cache_set_eviction_guidance"):
            return
        if scores is None:
            self._lib.nc16_cache_set_eviction_guidance(self._handle, None, 0)
            return
        arr = np.ascontiguousarray(scores, dtype=np.float32).ravel()
        self._guidance_ref = arr
        self._lib.nc16_cache_set_eviction_guidance(
            self._handle,
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(arr.size),
        )

    def set_eviction_guidance_weight(self, weight: float) -> None:
        if not hasattr(self._lib, "nc16_cache_set_eviction_guidance_weight"):
            return
        self._lib.nc16_cache_set_eviction_guidance_weight(self._handle, float(weight))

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

    def __init__(
        self,
        n_layers: int = 28,
        n_experts: int = 512,
        latent_dim: int = 768,
        async_bg: bool = True,
        use_v5_default: bool = False,
    ):
        self._lib = load_runtime_lib()
        self._n_experts = n_experts
        self.use_v5_default = bool(use_v5_default)
        fn = self._lib.nc16_rls_create_v5 if use_v5_default else self._lib.nc16_rls_create
        self._handle = fn(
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

    @property
    def working_set_bytes(self) -> int:
        return int(self._lib.nc16_rls_working_set_bytes(self._handle))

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

    def end_token(self) -> None:
        if self._handle:
            self._lib.nc16_rls_end_token(self._handle)

    def solve_count(self) -> int:
        if not self._handle:
            return 0
        return int(self._lib.nc16_rls_solve_count(self._handle))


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
        self.bytes_per_tok_per_layer = bytes_per_tok_per_layer
        self.page_bytes = bytes_per_tok_per_layer * tokens_per_page
        self.tokens_per_page = tokens_per_page
        self.use_o_direct = bool(use_o_direct)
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

    def append_token_with_idx(
        self,
        layer_id: int,
        token_pos: int,
        kv_bytes: np.ndarray,
        ik_128: Optional[np.ndarray],
    ) -> None:
        arr = np.ascontiguousarray(kv_bytes, dtype=np.uint8)
        ik_ptr = None
        if ik_128 is not None:
            ik_arr = np.ascontiguousarray(ik_128, dtype=np.float32).ravel()
            assert ik_arr.size == 128, f"expected 128-dim ik, got {ik_arr.size}"
            ik_ptr = ik_arr.ctypes.data
        rc = int(
            self._lib.nc16_kv_append_with_idx(
                self._handle, int(layer_id), int(token_pos), arr.ctypes.data, ik_ptr
            )
        )
        if rc != 0:
            raise OSError(f"nc16_kv_append_with_idx(layer={layer_id}, pos={token_pos}) rc={rc}")

    def get_page_canopy(self, layer_id: int, page_index: int) -> Optional[dict]:
        mu = np.empty(128, dtype=np.float32)
        rad = ctypes.c_float(0.0)
        kn = ctypes.c_float(0.0)
        vt = ctypes.c_uint32(0)
        ok = int(
            self._lib.nc16_kv_get_page_canopy(
                self._handle,
                int(layer_id),
                int(page_index),
                mu.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.byref(rad),
                ctypes.byref(kn),
                ctypes.byref(vt),
            )
        )
        if ok != 1:
            return None
        return {
            "mu_f32": mu,
            "radius": float(rad.value),
            "max_knorm": float(kn.value),
            "valid_tokens": int(vt.value),
        }

    def select_topk(
        self,
        layer_id: int,
        iq: np.ndarray,
        iw: np.ndarray,
        num_tokens: int,
        topk: int = 2048,
    ) -> Tuple[np.ndarray, np.ndarray, dict]:
        iq_arr = np.ascontiguousarray(iq, dtype=np.float32).ravel()
        iw_arr = np.ascontiguousarray(iw, dtype=np.float32).ravel()
        assert iq_arr.size == 4 * 128, f"expected 4x128 iq, got {iq_arr.size}"
        assert iw_arr.size == 4, f"expected 4 iw, got {iw_arr.size}"
        cap = min(int(topk), int(num_tokens))
        out_idx = np.empty(cap, dtype=np.uint32)
        out_sc = np.empty(cap, dtype=np.float32)
        out_cnt = ctypes.c_uint32(0)
        out_pruned = ctypes.c_uint32(0)
        out_tp = ctypes.c_uint32(0)
        out_exact = ctypes.c_uint32(0)
        rc = int(
            self._lib.nc16_kv_select_topk(
                self._handle,
                int(layer_id),
                iq_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                iw_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                int(num_tokens),
                int(topk),
                out_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                out_sc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.byref(out_cnt),
                ctypes.byref(out_pruned),
                ctypes.byref(out_tp),
                ctypes.byref(out_exact),
            )
        )
        if rc != 0:
            raise OSError(f"nc16_kv_select_topk(layer={layer_id}, n={num_tokens}) rc={rc}")
        k = int(out_cnt.value)
        return (
            out_idx[:k],
            out_sc[:k],
            {
                "total_tokens": int(num_tokens),
                "total_pages": int(out_tp.value),
                "canopy_pruned_pages": int(out_pruned.value),
                "exact_scored_tokens": int(out_exact.value),
            },
        )

    def gather_tokens(self, layer_id: int, token_indices: Sequence[int] | np.ndarray) -> np.ndarray:
        """Deduplicated, strictly 4096B-aligned batched O_DIRECT gather -> [count, bytes_per_tok] uint8."""
        idx = np.ascontiguousarray(token_indices, dtype=np.uint32).ravel()
        n = int(idx.size)
        bpt = self.bytes_per_tok_per_layer
        out = np.empty((n, bpt), dtype=np.uint8)
        if n == 0:
            return out
        rc = int(
            self._lib.nc16_kv_gather_tokens(
                self._handle,
                int(layer_id),
                idx.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                n,
                out.ctypes.data,
            )
        )
        if rc != 0:
            raise OSError(f"nc16_kv_gather_tokens(layer={layer_id}, n={n}) rc={rc}")
        return out

    def gather_pages_aligned(
        self, layer_ids: Sequence[int], page_indices: Sequence[int]
    ) -> np.ndarray:
        """Batched O_DIRECT GatherPages using a strictly 4096B-aligned buffer (0 -EINVAL, 0 bounce)."""
        n = len(layer_ids)
        if n == 0:
            return np.empty((0, self.page_bytes), dtype=np.uint8)
        _base, aligned = alloc_aligned_u8(n * self.page_bytes, alignment=4096)
        base_addr = int(aligned.ctypes.data)
        ptrs = [base_addr + i * self.page_bytes for i in range(n)]
        self.gather_pages(layer_ids, page_indices, ptrs)
        return aligned.reshape(n, self.page_bytes).copy()

    def reset_indexer(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.nc16_kv_reset_indexer(self._handle)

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
        hh, cf, pf, hb, pc, ub = (ctypes.c_uint64(0) for _ in range(6))
        self._lib.nc16_kv_stats_ext(
            self._handle,
            ctypes.byref(hh),
            ctypes.byref(cf),
            ctypes.byref(pf),
            ctypes.byref(hb),
            ctypes.byref(pc),
            ctypes.byref(ub),
        )
        return {
            "hot_hits": int(hh.value),
            "cold_fetches": int(cf.value),
            "pages_flushed": int(pf.value),
            "hot_resident_bytes": int(hb.value),
            "pages_canopy_closed": int(pc.value),
            "unaligned_gather_bounces": int(ub.value),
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

    def __init__(
        self,
        hal: "LoomGpuHal",
        handle: int,
        host_ptr: int,
        nbytes: int,
        is_direct_io_safe: bool = False,
    ):
        self._hal = hal
        self.handle = handle
        self.host_ptr = host_ptr
        self.nbytes = nbytes
        self.is_direct_io_safe = bool(is_direct_io_safe)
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
        return HalBuffer(self, int(h), int(host_ptr.value), int(byte_length), is_direct_io_safe=False)

    def alloc_direct_io_buffer(self, byte_length: int, min_alignment: int = 4096) -> HalBuffer:
        host_ptr = ctypes.c_void_p(0)
        is_direct = ctypes.c_int(0)
        h = self._lib.nc16_hal_alloc_direct_io_buffer(
            self._handle,
            int(byte_length),
            int(min_alignment),
            ctypes.byref(host_ptr),
            ctypes.byref(is_direct),
        )
        if not h:
            raise MemoryError(
                f"nc16_hal_alloc_direct_io_buffer({byte_length}) failed: {self.last_error()}"
            )
        return HalBuffer(
            self, int(h), int(host_ptr.value), int(byte_length), is_direct_io_safe=bool(is_direct.value)
        )

    @property
    def total_allocated_bytes(self) -> int:
        if not self._handle:
            return 0
        return int(self._lib.nc16_hal_total_allocated_bytes(self._handle))

    @property
    def total_imported_bytes(self) -> int:
        if not self._handle:
            return 0
        return int(self._lib.nc16_hal_total_imported_bytes(self._handle))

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


# ---------------------------------------------------------------------------
# Full C++ 72-sublayer decode token step (libnc16_decode.so)
# ---------------------------------------------------------------------------

NC16_BLOCK_MLP = 0
NC16_BLOCK_LINEAR_ATTN = 1
NC16_BLOCK_SHORTCUT_MOE_GDP = 2
NC16_BLOCK_SHORTCUT_MOE_ATTN = 3

NC16_DECODE_NO_LOGITS = 0
NC16_DECODE_GREEDY_CS = 1
NC16_DECODE_SHORTLIST_CS = 2
NC16_DECODE_FULL_LOGITS = 3


NC16_DECODE_MAX_TABLES = 192
NC16_VERIFY_MAX_K = 16


class Nc16BufSlice(ctypes.Structure):
    _fields_ = [("off", ctypes.c_uint64), ("len", ctypes.c_uint64)]


class Nc16DenseLinDesc(ctypes.Structure):
    _fields_ = [
        ("n_out", ctypes.c_uint32),
        ("k_in", ctypes.c_uint32),
        ("codec", ctypes.c_uint32),
        ("table_id", ctypes.c_uint32),
        ("flags", ctypes.c_uint16),
        ("reserved0", ctypes.c_uint16),
        ("pad0", ctypes.c_uint32),
        ("s0_off", ctypes.c_uint64),
        ("s0_len", ctypes.c_uint64),
        ("s1_off", ctypes.c_uint64),
        ("s1_len", ctypes.c_uint64),
        ("s2_off", ctypes.c_uint64),
        ("s2_len", ctypes.c_uint64),
    ]


class Nc16GdpStateOffs(ctypes.Structure):
    _fields_ = [
        ("s", Nc16BufSlice),
        ("cv", Nc16BufSlice),
        ("ck", Nc16BufSlice),
        ("cq", Nc16BufSlice),
    ]


class Nc16BlockDesc(ctypes.Structure):
    _fields_ = [
        ("block_idx", ctypes.c_int32),
        ("sub_idx", ctypes.c_int32),
        ("ltype", ctypes.c_int32),
        ("gdp_idx", ctypes.c_int32),
        ("dsa_idx", ctypes.c_int32),
        ("moe_idx", ctypes.c_int32),
        ("mlp_idx", ctypes.c_int32),
        ("ablit_rank", ctypes.c_int32),
        ("ablit_slice", Nc16BufSlice),
        ("ffn_read_logit", Nc16BufSlice),
        ("ffn_norm_w", Nc16BufSlice),
        ("ffn_write_logit", Nc16BufSlice),
        ("ffn_ret_logit", Nc16BufSlice),
        ("mlp_w1", Nc16DenseLinDesc),
        ("mlp_w2", Nc16DenseLinDesc),
        ("attn_read_logit", Nc16BufSlice),
        ("attn_norm_w", Nc16BufSlice),
        ("attn_write_logit", Nc16BufSlice),
        ("attn_ret_logit", Nc16BufSlice),
        ("gdp_wo_gate", Nc16DenseLinDesc),
        ("gdp_wv", Nc16DenseLinDesc),
        ("gdp_wk", Nc16DenseLinDesc),
        ("gdp_wq", Nc16DenseLinDesc),
        ("gdp_w_beta", Nc16DenseLinDesc),
        ("gdp_w_decay", Nc16DenseLinDesc),
        ("gdp_wo", Nc16DenseLinDesc),
        ("gdp_v_conv1d", Nc16BufSlice),
        ("gdp_k_conv1d", Nc16BufSlice),
        ("gdp_q_conv1d", Nc16BufSlice),
        ("gdp_a_log", Nc16BufSlice),
        ("gdp_dt_bias", Nc16BufSlice),
        ("gdp_o_norm", Nc16BufSlice),
        ("dsa_wq", Nc16DenseLinDesc),
        ("dsa_wk", Nc16DenseLinDesc),
        ("dsa_wv", Nc16DenseLinDesc),
        ("dsa_wo", Nc16DenseLinDesc),
        ("moe_read_logit", Nc16BufSlice),
        ("moe_pre_norm_w", Nc16BufSlice),
        ("moe_router_biases", Nc16BufSlice),
        ("moe_latent_norm_w", Nc16BufSlice),
        ("moe_gate", Nc16DenseLinDesc),
        ("moe_down_proj", Nc16DenseLinDesc),
        ("moe_up_proj", Nc16DenseLinDesc),
        ("shared_w1", Nc16DenseLinDesc),
        ("shared_w2", Nc16DenseLinDesc),
        # NCAB v2 (CG-NPA-RMD) per-block steering params (appended; mirrors
        # runtime/nc16_decode_step.h nc16_block_desc_t exactly).
        ("ablit_det_slice", Nc16BufSlice),
        ("ablit_basis_slice", Nc16BufSlice),
        ("ablit_anchor_slice", Nc16BufSlice),
        ("ablit_tau_ref", ctypes.c_float),
        ("ablit_tau_harm", ctypes.c_float),
        ("ablit_alpha_v2", ctypes.c_float),
        ("ablit_ramp", ctypes.c_float),
        ("ablit_read_w", ctypes.c_float * 3),
        ("ablit_norm_preserve_v2", ctypes.c_int32),
        ("ablit_v2", ctypes.c_int32),
    ]


class Nc16DecodeKernels(ctypes.Structure):
    _fields_ = [
        ("tans_bf16_gemv", ctypes.c_void_p),
        ("tans_bf16_w2_zskip", ctypes.c_void_p),
        ("tans_bf16_w2_zskip_combine", ctypes.c_void_p),
        ("tans_mxfp4_w1_act", ctypes.c_void_p),
        ("tans_mxfp4_w1_act_compact", ctypes.c_void_p),
        ("tans_mxfp4_w2_zskip", ctypes.c_void_p),
        ("tans_mxfp4_w2_raw_zskip", ctypes.c_void_p),
        ("tans_mxfp4_w2_raw_compact", ctypes.c_void_p),
        ("tans_mxfp4_w2_combine", ctypes.c_void_p),
        ("read_streams_rmsnorm", ctypes.c_void_p),
        ("write_streams", ctypes.c_void_p),
        ("rmsnorm_f32", ctypes.c_void_p),
        ("clamped_relu2", ctypes.c_void_p),
        ("vec_add_f32", ctypes.c_void_p),
        ("vec_add_write_streams", ctypes.c_void_p),
        ("gdp_step", ctypes.c_void_p),
        ("dsa_decode", ctypes.c_void_p),
        ("dsa_kv_append_bf16", ctypes.c_void_p),
        ("abliterate", ctypes.c_void_p),
        ("lmh_cs_screen", ctypes.c_void_p),
        ("lmh_cs_eval_tau", ctypes.c_void_p),
        ("lmh_cs_collect", ctypes.c_void_p),
        ("lmh_cs_tans_eval_ids", ctypes.c_void_p),
        ("tans_bf16_v5", ctypes.c_void_p),
        ("tans_bf16_v5_w64", ctypes.c_void_p),
        ("tans_bf16_v5_build_ksplit", ctypes.c_void_p),
        ("tans_bf16_v5_ksplit", ctypes.c_void_p),
        ("tans_bf16_v5_ksplit_combine", ctypes.c_void_p),
        ("tans_e8m0_v5_decode", ctypes.c_void_p),
        ("tans_e8m0_v5_decode_batch", ctypes.c_void_p),
        ("tans_mxfp4_v5_w1", ctypes.c_void_p),
        ("tans_mxfp4_v5_w1_batch", ctypes.c_void_p),
        ("tans_mxfp4_v5_w2_zskip", ctypes.c_void_p),
        ("tans_mxfp4_v5_w2_zskip_batch", ctypes.c_void_p),
        ("tans_mxfp4_v5_w2_rm", ctypes.c_void_p),
        ("tans_mxfp4_v5_w2_combine", ctypes.c_void_p),
        ("tans_mxfp4_v5_w2_combine_rmsnorm", ctypes.c_void_p),
        ("pen_screen", ctypes.c_void_p),
        ("pen_screen_w", ctypes.c_void_p),
        ("pen_eval_tau", ctypes.c_void_p),
        ("pen_collect", ctypes.c_void_p),
        ("pen_eval_ids", ctypes.c_void_p),
        ("pen_fallback_scan", ctypes.c_void_p),
        ("pen_argmax", ctypes.c_void_p),
        ("vk_bf16_k4", ctypes.c_void_p),
        ("vk_bf16_k8", ctypes.c_void_p),
        ("vk_bf16_k16", ctypes.c_void_p),
        ("vk_bf16_w2_zskip_k4", ctypes.c_void_p),
        ("vk_bf16_w2_zskip_k8", ctypes.c_void_p),
        ("vk_mxfp4_w1", ctypes.c_void_p),
        ("vk_mxfp4_w2_raw", ctypes.c_void_p),
        ("vk_lmh_screen_k4", ctypes.c_void_p),
        ("vk_lmh_screen_k8", ctypes.c_void_p),
        ("vk_lmh_screen_k16", ctypes.c_void_p),
        ("vk_lmh_eval_tau", ctypes.c_void_p),
        ("vk_lmh_collect_union", ctypes.c_void_p),
        ("vk_lmh_tans_eval_union", ctypes.c_void_p),
        ("vk_bf16_v5_k4", ctypes.c_void_p),
        ("vk_bf16_v5_k8", ctypes.c_void_p),
        ("vk_bf16_v5_k16", ctypes.c_void_p),
        ("vk_bf16_v5_ksplit_k4", ctypes.c_void_p),
        ("vk_bf16_v5_ksplit_k8", ctypes.c_void_p),
        ("vk_bf16_v5_ksplit_k16", ctypes.c_void_p),
        ("vk_mxfp4_v5_w1", ctypes.c_void_p),
        ("vk_mxfp4_v5_w1_batch", ctypes.c_void_p),
        ("vk_mxfp4_v5_w2_zskip", ctypes.c_void_p),
        ("vk_mxfp4_v5_w2_zskip_batch", ctypes.c_void_p),
        ("k1_bf16_cr", ctypes.c_void_p),
        ("k1_bf16_multi", ctypes.c_void_p),
        ("k1_bf16_multi_ks", ctypes.c_void_p),
        ("k1_bf16_ksplit", ctypes.c_void_p),
        ("k1_ksplit_combine", ctypes.c_void_p),
        ("k1_bf16_w2_zskip", ctypes.c_void_p),
        ("k1_e8m0_batch", ctypes.c_void_p),
        ("k1_mxfp4_w1_batch", ctypes.c_void_p),
        ("k1_mxfp4_w2_zskip_batch", ctypes.c_void_p),
        ("k1_w2_combine_rmsnorm", ctypes.c_void_p),
        ("k1_hc_read_norm", ctypes.c_void_p),
        ("k1_gdp_step_fast", ctypes.c_void_p),
        ("k1_gdp_step_fast_gated", ctypes.c_void_p),
        ("k1_gpu_route_top10", ctypes.c_void_p),
        ("k1_dsa_decode_coop", ctypes.c_void_p),
        ("dsa_kv_append_bf16_dyn", ctypes.c_void_p),
        ("k1_dsa_decode_coop_dyn", ctypes.c_void_p),
        ("sfc_bf16_shk2_gemv", ctypes.c_void_p),
        ("sfc_mx4_huf_pair_w1", ctypes.c_void_p),
        ("sfc_mx4_huf_pair_w2_zskip", ctypes.c_void_p),
        ("sfc_mx4_huf_pair_w2_rm", ctypes.c_void_p),
        ("nc16_dwz48_w2_zskip", ctypes.c_void_p),
        ("nc16_v6_transpose_w2_scales", ctypes.c_void_p),
        ("tap_copy", ctypes.c_void_p),
        ("abliterate_v2", ctypes.c_void_p),
        ("v6_shk2_multi", ctypes.c_void_p),
        ("v6_shk2_ksplit", ctypes.c_void_p),
        ("k1_huf_pair_w1_batch", ctypes.c_void_p),
        ("k1_huf_pair_w2_zskip_batch", ctypes.c_void_p),
        # v7 wave32 b128 wide-bitstream kernels (nc16_v7_wide_bitstream.hsaco;
        # appended so all prior kernel offsets are unchanged).
        ("v7_shk2_multi_b128", ctypes.c_void_p),
        ("v7_shk2_ksplit_b128", ctypes.c_void_p),
        ("v7_huf_pair_w1_b128", ctypes.c_void_p),
        ("v7_huf_pair_w2_zskip_b128", ctypes.c_void_p),
        ("v7_shk2_verify_k4_b128", ctypes.c_void_p),
        ("v7_shk2_verify_k8_b128", ctypes.c_void_p),
        ("v7_shk2_verify_k16_b128", ctypes.c_void_p),
        ("vk_v6_shk2_k4", ctypes.c_void_p),
        ("vk_v6_shk2_k8", ctypes.c_void_p),
        ("vk_v6_shk2_k16", ctypes.c_void_p),
        ("vk_v6_dwz48_w2_zskip", ctypes.c_void_p),
        ("vk_v6_huf_pair_w1_batch", ctypes.c_void_p),
        ("vk_v6_huf_pair_w2_zskip_batch", ctypes.c_void_p),
        ("vk_v6_shk2_multi_k4", ctypes.c_void_p),
        ("vk_v6_shk2_multi_k8", ctypes.c_void_p),
        ("vk_v6_shk2_multi_k16", ctypes.c_void_p),
        ("vk_v6_shk2_ksplit_k4", ctypes.c_void_p),
        ("vk_v6_shk2_ksplit_k8", ctypes.c_void_p),
        ("vk_v6_shk2_ksplit_k16", ctypes.c_void_p),
        ("vk_v6_pen_screen_w_k4", ctypes.c_void_p),
        ("vk_v6_pen_screen_w_k8", ctypes.c_void_p),
        ("vk_v6_pen_screen_w_k16", ctypes.c_void_p),
        ("vk_v6_ksplit_combine", ctypes.c_void_p),
        ("vk_v6_hc_read_norm", ctypes.c_void_p),
        ("vk_v6_w2_combine_rmsnorm", ctypes.c_void_p),
        ("vk_v6_vec_add_write_streams", ctypes.c_void_p),
        ("vk_v6_write_streams", ctypes.c_void_p),
        ("vk_v6_gpu_route_bucket", ctypes.c_void_p),
        ("vk_v6_dwz48_vk_fast", ctypes.c_void_p),
        ("vk_v6_dwz48_vk8", ctypes.c_void_p),
        ("vk_v6_dwz48_vk4", ctypes.c_void_p),
        ("vk_v6_gdp_step", ctypes.c_void_p),
        ("vk_v6_copy_vec4", ctypes.c_void_p),
        ("vk_v6_transpose_x", ctypes.c_void_p),
        ("v7_shk2_ksplit_fused_b128", ctypes.c_void_p),
        ("v7_shk2_multi_vk4_b128", ctypes.c_void_p),
        ("v7_shk2_multi_vk8_b128", ctypes.c_void_p),
        ("v7_shk2_multi_vk16_b128", ctypes.c_void_p),
        ("v7_shk2_ksplit_vk4_b128", ctypes.c_void_p),
        ("v7_shk2_ksplit_vk8_b128", ctypes.c_void_p),
        ("v7_shk2_ksplit_vk16_b128", ctypes.c_void_p),
        ("v7_huf_pair_w1_vk_b128", ctypes.c_void_p),
        ("v7_huf_pair_w2_zskip_g16_b128", ctypes.c_void_p),
        ("v7_shk2_ksplit_fused_vk4_b128", ctypes.c_void_p),
        ("v7_shk2_ksplit_fused_vk8_b128", ctypes.c_void_p),
        ("v7_shk2_ksplit_fused_vk16_b128", ctypes.c_void_p),
        ("vk_hc_read_norm_dual", ctypes.c_void_p),
        ("vk_hc_read_norm_xt", ctypes.c_void_p),
        ("vk_w2_combine_rmsnorm_xt", ctypes.c_void_p),
        ("vk_gdp_step_xt", ctypes.c_void_p),
        ("vk_dsa_kv_append", ctypes.c_void_p),
        ("vk_dsa_decode_causal", ctypes.c_void_p),
        ("k1_hc_read_norm_dual", ctypes.c_void_p),
    ]


class Nc16WsLayout(ctypes.Structure):
    _fields_ = [
        ("streams", Nc16BufSlice),
        ("x_norm", Nc16BufSlice),
        ("routed_in", Nc16BufSlice),
        ("router_logits", Nc16BufSlice),
        ("h_lat", Nc16BufSlice),
        ("h_act", Nc16BufSlice),
        ("chunk_cnt", Nc16BufSlice),
        ("chunk_col", Nc16BufSlice),
        ("chunk_val", Nc16BufSlice),
        ("top_w", Nc16BufSlice),
        ("w1_desc", Nc16BufSlice),
        ("w2_desc", Nc16BufSlice),
        ("slot_out", Nc16BufSlice),
        ("routed_sum", Nc16BufSlice),
        ("routed_norm", Nc16BufSlice),
        ("routed_out", Nc16BufSlice),
        ("shared_in", Nc16BufSlice),
        ("shared_z", Nc16BufSlice),
        ("shared_a", Nc16BufSlice),
        ("shared_out", Nc16BufSlice),
        ("mlp_z", Nc16BufSlice),
        ("mlp_a", Nc16BufSlice),
        ("zskip_partial", Nc16BufSlice),
        ("upd", Nc16BufSlice),
        ("gdp_gate", Nc16BufSlice),
        ("gdp_v", Nc16BufSlice),
        ("gdp_k", Nc16BufSlice),
        ("gdp_q", Nc16BufSlice),
        ("gdp_beta", Nc16BufSlice),
        ("gdp_decay", Nc16BufSlice),
        ("gdp_y", Nc16BufSlice),
        ("dsa_q", Nc16BufSlice),
        ("dsa_k", Nc16BufSlice),
        ("dsa_v", Nc16BufSlice),
        ("dsa_o", Nc16BufSlice),
        ("dsa_k_ctx", Nc16BufSlice),
        ("dsa_v_ctx", Nc16BufSlice),
        ("logits", Nc16BufSlice),
        ("cs_shard_ids", Nc16BufSlice),
        ("cs_shard_q", Nc16BufSlice),
        ("cs_shard_logits", Nc16BufSlice),
        ("cs_tau", Nc16BufSlice),
        ("cs_surv_cnt", Nc16BufSlice),
        ("cs_overflow", Nc16BufSlice),
        ("cs_surv_ids", Nc16BufSlice),
        ("cs_surv_logits", Nc16BufSlice),
        ("v5_sc_desc", Nc16BufSlice),
        ("v5_w1_scales", Nc16BufSlice),
        ("v5_w2_scales", Nc16BufSlice),
        ("v5_alive_idx", Nc16BufSlice),
        ("pen_fb_ids", Nc16BufSlice),
        ("pen_fb_logits", Nc16BufSlice),
        ("pen_out_id", Nc16BufSlice),
        ("pen_out_logit", Nc16BufSlice),
        ("pen_full_ids", Nc16BufSlice),
        ("pen_full_cnt", Nc16BufSlice),
        ("k1_ks_partial", Nc16BufSlice),
        ("k1_ks_partial2", Nc16BufSlice),
        ("k1_ks_partial3", Nc16BufSlice),
        ("k1_spec_routed_in", Nc16BufSlice),
        ("k1_spec_router_logits", Nc16BufSlice),
        ("k1_gdp_multi_y", Nc16BufSlice),
        ("k1_dsa_multi_y", Nc16BufSlice),
        ("k1_dsa_po", Nc16BufSlice),
        ("k1_dsa_ml", Nc16BufSlice),
        ("k1_dsa_done", Nc16BufSlice),
        ("k1_e8_desc", Nc16BufSlice),
        ("k1_w1_desc", Nc16BufSlice),
        ("k1_w2_desc", Nc16BufSlice),
        # v6 HUF_PAIR MoE staging (appended: all prior offsets unchanged;
        # mirrors runtime/nc16_decode_step.h nc16_ws_layout_t)
        ("v6_top_ids", Nc16BufSlice),
        ("v6_top_w", Nc16BufSlice),
        ("v6_huf_desc", Nc16BufSlice),
        ("v6_w2_xpose", Nc16BufSlice),
        ("v6_alive_idx", Nc16BufSlice),
        # second exp_desc bank for the w2 dispatches (the w1 bank must survive
        # host staging of the whole token command buffer)
        ("v6_huf_desc_w2", Nc16BufSlice),
    ]


class Nc16ExpertTocEntry(ctypes.Structure):
    _fields_ = [
        ("file_offset", ctypes.c_uint64),
        ("slab_bytes", ctypes.c_uint32),
        ("moe_idx", ctypes.c_uint16),
        ("expert_idx", ctypes.c_uint16),
    ]


class Nc16DecodeInit(ctypes.Structure):
    _fields_ = [
        ("hal", ctypes.c_void_p),
        ("uring", ctypes.c_void_p),
        ("cache", ctypes.c_void_p),
        ("rls", ctypes.c_void_p),
        ("kv_pager", ctypes.c_void_p),
        ("suffix_trie", ctypes.c_void_p),
        ("dense_buf", ctypes.c_void_p),
        ("dense_host_ptr", ctypes.c_void_p),
        ("param_f32_buf", ctypes.c_void_p),
        ("param_f32_host_ptr", ctypes.c_void_p),
        ("slab_pool_buf", ctypes.c_void_p),
        ("slab_pool_host_ptr", ctypes.c_void_p),
        ("ws_buf", ctypes.c_void_p),
        ("ws_host_ptr", ctypes.c_void_p),
        ("gdp_state_buf", ctypes.c_void_p),
        ("gdp_state_host_ptr", ctypes.c_void_p),
        ("gdp_state_bytes", ctypes.c_uint64),
        ("dsa_hot_kv_buf", ctypes.c_void_p),
        ("dsa_hot_kv_host_ptr", ctypes.c_void_p),
        ("ablit_buf", ctypes.c_void_p),
        ("vk_ws_buf", ctypes.c_void_p),
        ("vk_ws_host_ptr", ctypes.c_void_p),
        ("vk_ws_bytes", ctypes.c_uint64),
        ("vk_max_k", ctypes.c_uint32),
        ("archive_version", ctypes.c_uint32),
        ("slab_slot_bytes", ctypes.c_uint64),
        ("slab_num_slots", ctypes.c_uint32),
        ("slab_direct_io_safe", ctypes.c_int32),
        ("embed_offset", ctypes.c_uint64),
        ("embed_rows", ctypes.c_uint32),
        ("embed_cols", ctypes.c_uint32),
        ("embed_row_stride", ctypes.c_uint32),
        ("dim", ctypes.c_uint32),
        ("vocab_size", ctypes.c_uint32),
        ("n_moe_layers", ctypes.c_uint32),
        ("n_experts", ctypes.c_uint32),
        ("topk", ctypes.c_uint32),
        ("expert_latent_dim", ctypes.c_uint32),
        ("shared_hidden_dim", ctypes.c_uint32),
        ("dense_ffn_dim", ctypes.c_uint32),
        ("n_dsa_layers", ctypes.c_uint32),
        ("dsa_topk", ctypes.c_uint32),
        ("max_hot_kv_tokens", ctypes.c_uint32),
        ("cs_max_surv", ctypes.c_uint32),
        ("cs_n_shards", ctypes.c_uint32),
        ("rms_eps", ctypes.c_float),
        ("clamp_relu2", ctypes.c_float),
        ("route_scale", ctypes.c_float),
        ("kvalues_mxfp4", Nc16BufSlice),
        ("slot_id_zero", Nc16BufSlice),
        ("ablit_alpha", ctypes.c_float),
        ("ablit_tau", ctypes.c_float),
        ("ablit_norm_preserve", ctypes.c_int32),
        ("lut_offs", ctypes.c_uint64 * NC16_DECODE_MAX_TABLES),
        ("lut_valid", ctypes.c_uint8 * NC16_DECODE_MAX_TABLES),
        ("gdp_offs", Nc16GdpStateOffs * 32),
        ("kernels", Nc16DecodeKernels),
        ("ws", Nc16WsLayout),
        ("blocks", ctypes.POINTER(Nc16BlockDesc)),
        ("n_blocks", ctypes.c_uint32),
        ("expert_toc", ctypes.POINTER(Nc16ExpertTocEntry)),
        ("n_expert_items", ctypes.c_uint32),
        ("final_read_logit", Nc16BufSlice),
        ("final_norm_w", Nc16BufSlice),
        ("output_weight", Nc16DenseLinDesc),
        ("output_weight_crc32", ctypes.c_uint32),
        ("dense_buf_bytes", ctypes.c_uint64),
        ("slab_pool_bytes", ctypes.c_uint64),
        ("enable_k1_megakernels", ctypes.c_int32),
        ("enable_spec_prefetch", ctypes.c_int32),
        ("spec_prefetch_max_per_layer", ctypes.c_uint32),
        ("spec_prefetch_min_score", ctypes.c_float),
        ("slab_class_counts", ctypes.c_uint32 * 3),
        ("slab_class_cache_caps", ctypes.c_uint32 * 3),
        ("slab_class_slot_bytes", ctypes.c_uint64 * 3),
        ("tap_capture_enabled", ctypes.c_int32),
        # #1035 packed slab arena (appended; all prior offsets unchanged).
        ("slab_packed_arena", ctypes.c_int32),
        ("slab_arena_granularity", ctypes.c_uint32),
    ]


class Nc16DecodePerfStats(ctypes.Structure):
    _fields_ = [
        ("tokens_stepped", ctypes.c_uint64),
        ("total_us", ctypes.c_uint64),
        ("embed_us", ctypes.c_uint64),
        ("cpu_route_us", ctypes.c_uint64),
        ("uring_wait_us", ctypes.c_uint64),
        ("gpu_wait_us", ctypes.c_uint64),
        ("lmh_us", ctypes.c_uint64),
        ("gpu_submits", ctypes.c_uint64),
        ("gpu_waits", ctypes.c_uint64),
        ("zero_copy_slab_reads", ctypes.c_uint64),
        ("bounce_slab_reads", ctypes.c_uint64),
        ("cs_lmh_hits", ctypes.c_uint64),
        ("cs_lmh_fallbacks", ctypes.c_uint64),
        ("cs_total_survivors", ctypes.c_uint64),
        ("penumbra_lmh_hits", ctypes.c_uint64),
        ("penumbra_lmh_fallbacks", ctypes.c_uint64),
        ("verify_k_calls", ctypes.c_uint64),
        ("verify_k_tokens_eval", ctypes.c_uint64),
        ("verify_k_tokens_accepted", ctypes.c_uint64),
        ("verify_k_mid_truncations", ctypes.c_uint64),
        ("verify_k_gdp_rollbacks", ctypes.c_uint64),
        ("verify_k_dsa_rollbacks", ctypes.c_uint64),
        ("verify_k_expert_requests", ctypes.c_uint64),
        ("verify_k_unique_experts", ctypes.c_uint64),
        ("verify_k_unique_cold_misses", ctypes.c_uint64),
        ("verify_k_unbatched_cold_misses", ctypes.c_uint64),
        ("verify_k_hopt_prefetches", ctypes.c_uint64),
        ("spec_prefetch_issued", ctypes.c_uint64),
        ("spec_prefetch_hits_ready", ctypes.c_uint64),
        ("spec_prefetch_hits_inflight", ctypes.c_uint64),
        ("spec_prefetch_wasted", ctypes.c_uint64),
        ("gpu_dispatches", ctypes.c_uint64),
        ("gpu_barriers", ctypes.c_uint64),
        ("vk_megakernel_blocks", ctypes.c_uint64),
    ]


def load_decode_lib(so_path: Path = DECODE_SO) -> ctypes.CDLL:
    global _DECODE_LIB
    if _DECODE_LIB is not None and so_path == DECODE_SO:
        return _DECODE_LIB
    # Ensure dependent shared libs are already loaded with RTLD_GLOBAL-safe order
    load_runtime_lib()
    load_hal_lib()
    lib = ctypes.CDLL(str(so_path))

    lib.nc16_decode_last_error.argtypes = []
    lib.nc16_decode_last_error.restype = ctypes.c_char_p
    lib.nc16_penumbra_ensure_file_from_nc16.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.nc16_penumbra_ensure_file_from_nc16.restype = ctypes.c_int
    lib.nc16_decode_verify_k_ws_bytes.argtypes = [
        ctypes.c_uint32,
        ctypes.c_uint32,
    ]
    lib.nc16_decode_verify_k_ws_bytes.restype = ctypes.c_uint64
    if hasattr(lib, "nc16_decode_verify_k_ws_bytes_for_version"):
        lib.nc16_decode_verify_k_ws_bytes_for_version.argtypes = [
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
        ]
        lib.nc16_decode_verify_k_ws_bytes_for_version.restype = ctypes.c_uint64
    lib.nc16_decode_ctx_create.argtypes = [ctypes.POINTER(Nc16DecodeInit)]
    lib.nc16_decode_ctx_create.restype = ctypes.c_void_p
    lib.nc16_decode_ctx_destroy.argtypes = [ctypes.c_void_p]
    lib.nc16_decode_ctx_destroy.restype = None
    lib.nc16_decode_init_lm_head_cs.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_char_p,
    ]
    lib.nc16_decode_init_lm_head_cs.restype = ctypes.c_int
    lib.nc16_decode_init_penumbra_lm_head.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_char_p,
    ]
    lib.nc16_decode_init_penumbra_lm_head.restype = ctypes.c_int
    lib.nc16_k1_ensure_zskip_file_from_nc16.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.nc16_k1_ensure_zskip_file_from_nc16.restype = ctypes.c_int
    lib.nc16_k1_ensure_shk2_file_from_nc16.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.nc16_k1_ensure_shk2_file_from_nc16.restype = ctypes.c_int
    lib.nc16_decode_init_k1_shk2.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_char_p,
    ]
    lib.nc16_decode_init_k1_shk2.restype = ctypes.c_int
    lib.nc16_decode_estimate_k1_bytes.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.nc16_decode_estimate_k1_bytes.restype = ctypes.c_int
    lib.nc16_decode_init_k1_fast_path.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_char_p,
    ]
    lib.nc16_decode_init_k1_fast_path.restype = ctypes.c_int
    lib.nc16_decode_reset_state.argtypes = [ctypes.c_void_p]
    lib.nc16_decode_reset_state.restype = None
    lib.nc16_decode_run_block.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.nc16_decode_run_block.restype = ctypes.c_int
    lib.nc16_decode_debug_load_embed.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    lib.nc16_decode_debug_load_embed.restype = ctypes.c_int
    lib.nc16_decode_debug_dump_ws.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.nc16_decode_debug_dump_ws.restype = ctypes.c_int
    lib.nc16_decode_debug_final_readout.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_float,
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.nc16_decode_debug_final_readout.restype = ctypes.c_int
    lib.nc16_decode_step_token.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_float,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int32,
    ]
    lib.nc16_decode_step_token.restype = ctypes.c_int
    lib.nc16_decode_verify_k.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_uint32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_float,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.nc16_decode_verify_k.restype = ctypes.c_int
    lib.nc16_decode_verify_k_ex.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_uint32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_float,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.nc16_decode_verify_k_ex.restype = ctypes.c_int
    lib.nc16_decode_verify_commit.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_int32,
    ]
    lib.nc16_decode_verify_commit.restype = ctypes.c_int
    lib.nc16_decode_verify_abort.argtypes = [ctypes.c_void_p]
    lib.nc16_decode_verify_abort.restype = ctypes.c_int
    lib.nc16_decode_project_lm_head_bf16.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.c_uint32,
        ctypes.c_float,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.nc16_decode_project_lm_head_bf16.restype = ctypes.c_int
    if hasattr(lib, "nc16_decode_project_lm_head_screen_topk_bf16"):
        lib.nc16_decode_project_lm_head_screen_topk_bf16.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.nc16_decode_project_lm_head_screen_topk_bf16.restype = ctypes.c_int
    if hasattr(lib, "nc16_decode_read_vk_taps"):
        lib.nc16_decode_read_vk_taps.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.nc16_decode_read_vk_taps.restype = ctypes.c_int
    lib.nc16_decode_preload_experts.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.nc16_decode_preload_experts.restype = ctypes.c_int
    lib.nc16_decode_read_router_hist.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_int,
    ]
    lib.nc16_decode_read_router_hist.restype = ctypes.c_int
    lib.nc16_decode_attach_gdp_spec_ring.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.nc16_decode_attach_gdp_spec_ring.restype = ctypes.c_int
    lib.nc16_decode_attach_omni_suffix.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.nc16_decode_attach_omni_suffix.restype = ctypes.c_int
    if hasattr(lib, "nc16_decode_stage_crystalball_prefetch"):
        lib.nc16_decode_stage_crystalball_prefetch.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_uint32,
            ctypes.c_uint32,
        ]
        lib.nc16_decode_stage_crystalball_prefetch.restype = ctypes.c_int
    if hasattr(lib, "nc16_decode_pump_crystalball_prefetch"):
        lib.nc16_decode_pump_crystalball_prefetch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
        ]
        lib.nc16_decode_pump_crystalball_prefetch.restype = ctypes.c_int
    if hasattr(lib, "nc16_decode_get_resident_bitmap"):
        lib.nc16_decode_get_resident_bitmap.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_uint32,
        ]
        lib.nc16_decode_get_resident_bitmap.restype = ctypes.c_int
    if hasattr(lib, "nc16_decode_cancel_crystalball_epoch"):
        lib.nc16_decode_cancel_crystalball_epoch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
        ]
        lib.nc16_decode_cancel_crystalball_epoch.restype = ctypes.c_int
    if hasattr(lib, "nc16_decode_commit_crystalball_epoch"):
        lib.nc16_decode_commit_crystalball_epoch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
        ]
        lib.nc16_decode_commit_crystalball_epoch.restype = ctypes.c_int
    if hasattr(lib, "nc16_decode_set_eviction_guidance"):
        lib.nc16_decode_set_eviction_guidance.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32,
        ]
        lib.nc16_decode_set_eviction_guidance.restype = ctypes.c_int
    if hasattr(lib, "nc16_decode_read_final_h_f32"):
        lib.nc16_decode_read_final_h_f32.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32,
        ]
        lib.nc16_decode_read_final_h_f32.restype = ctypes.c_int
    if hasattr(lib, "nc16_decode_set_horizon_tokens"):
        lib.nc16_decode_set_horizon_tokens.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_uint32,
        ]
        lib.nc16_decode_set_horizon_tokens.restype = ctypes.c_int
    lib.nc16_decode_enable_dflash_taps.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.nc16_decode_enable_dflash_taps.restype = ctypes.c_int
    lib.nc16_decode_read_dflash_taps.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
    ]
    lib.nc16_decode_read_dflash_taps.restype = ctypes.c_uint32
    if hasattr(lib, "nc16_decode_read_taps"):
        lib.nc16_decode_read_taps.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
        ]
        lib.nc16_decode_read_taps.restype = ctypes.c_int
    if hasattr(lib, "nc16_decode_read_taps_h"):
        lib.nc16_decode_read_taps_h.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.nc16_decode_read_taps_h.restype = ctypes.c_int
    if hasattr(lib, "nc16_decode_tap_capture_bytes"):
        lib.nc16_decode_tap_capture_bytes.argtypes = []
        lib.nc16_decode_tap_capture_bytes.restype = ctypes.c_uint64
    lib.nc16_decode_get_perf_stats.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(Nc16DecodePerfStats),
    ]
    lib.nc16_decode_get_perf_stats.restype = None
    lib.nc16_decode_reset_perf_stats.argtypes = [ctypes.c_void_p]
    lib.nc16_decode_reset_perf_stats.restype = None
    lib.nc16_decode_v6_probe_ctx.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_uint32,
        ctypes.POINTER(Nc16DecodeKernels),
    ]
    lib.nc16_decode_v6_probe_ctx.restype = ctypes.c_void_p
    lib.nc16_decode_v6_probe_ctx_destroy.argtypes = [ctypes.c_void_p]
    lib.nc16_decode_v6_probe_ctx_destroy.restype = None
    lib.nc16_decode_v6_dense_probe.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(Nc16DenseLinDesc),
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_int32,
    ]
    lib.nc16_decode_v6_dense_probe.restype = ctypes.c_int
    lib.nc16_decode_v6_moe_probe_ctx.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_uint32,
        ctypes.POINTER(Nc16DecodeKernels),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_uint32,
        ctypes.c_uint32,
    ]
    lib.nc16_decode_v6_moe_probe_ctx.restype = ctypes.c_void_p
    lib.nc16_decode_v6_moe_probe_ctx_destroy.argtypes = [ctypes.c_void_p]
    lib.nc16_decode_v6_moe_probe_ctx_destroy.restype = None
    lib.nc16_decode_v6_moe_probe.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.nc16_decode_v6_moe_probe.restype = ctypes.c_int
    if hasattr(lib, "nc16_decode_v6_moe_probe_dump"):
        lib.nc16_decode_v6_moe_probe_dump.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_void_p,
        ]
        lib.nc16_decode_v6_moe_probe_dump.restype = ctypes.c_int

    if so_path == DECODE_SO:
        _DECODE_LIB = lib
    return lib


def penumbra_ensure_file_from_nc16(
    nc16_path: str | Path,
    penumbra_path: str | Path,
    expected_crc32: int = 0,
) -> int:
    """Ensures zero-duplicate .penumbra file exists for .nc16 (v3 or v5).
    Returns exact required unified HAL buffer bytes."""
    lib = load_decode_lib()
    out_bytes = ctypes.c_uint64(0)
    rc = int(
        lib.nc16_penumbra_ensure_file_from_nc16(
            str(nc16_path).encode("utf-8"),
            str(penumbra_path).encode("utf-8"),
            ctypes.c_uint32(int(expected_crc32) & 0xFFFFFFFF),
            ctypes.byref(out_bytes),
        )
    )
    if rc != 0:
        err = lib.nc16_decode_last_error().decode("utf-8", errors="replace")
        raise RuntimeError(f"nc16_penumbra_ensure_file_from_nc16 failed: {err}")
    return int(out_bytes.value)


def decode_verify_k_ws_bytes(
    max_k: int, vocab_size: int = 262144, archive_version: int = 0
) -> int:
    lib = load_decode_lib()
    if archive_version and hasattr(lib, "nc16_decode_verify_k_ws_bytes_for_version"):
        return int(
            lib.nc16_decode_verify_k_ws_bytes_for_version(
                int(archive_version), int(max_k), int(vocab_size)
            )
        )
    return int(lib.nc16_decode_verify_k_ws_bytes(int(max_k), int(vocab_size)))


def k1_ensure_zskip_file_from_nc16(
    nc16_path: str | Path,
    zskip_cache_path: str | Path,
) -> int:
    """Ensures a 3-strip K-major ZSKIP cache file (.k1zskip) exists for all 32
    SHIFT_COL w2 tensors in nc16_path, returning exact required HAL bytes."""
    lib = load_decode_lib()
    out_bytes = ctypes.c_uint64(0)
    rc = int(
        lib.nc16_k1_ensure_zskip_file_from_nc16(
            str(nc16_path).encode("utf-8"),
            str(zskip_cache_path).encode("utf-8"),
            ctypes.byref(out_bytes),
        )
    )
    if rc != 0:
        err = lib.nc16_decode_last_error().decode("utf-8", errors="replace")
        raise RuntimeError(f"nc16_k1_ensure_zskip_file_from_nc16 failed: {err}")
    return int(out_bytes.value)


def k1_ensure_shk2_file_from_nc16(
    nc16_path: str | Path,
    shk2_cache_path: str | Path,
) -> int:
    """Ensures a SHK2_4W sidecar (.k1shk2) exists for 32 stacked GDP in_proj +
    4 dense_w1 + 28 shared_w1 tensors, returning exact required HAL bytes."""
    lib = load_decode_lib()
    out_bytes = ctypes.c_uint64(0)
    rc = int(
        lib.nc16_k1_ensure_shk2_file_from_nc16(
            str(nc16_path).encode("utf-8"),
            str(shk2_cache_path).encode("utf-8"),
            ctypes.byref(out_bytes),
        )
    )
    if rc != 0:
        err = lib.nc16_decode_last_error().decode("utf-8", errors="replace")
        raise RuntimeError(f"nc16_k1_ensure_shk2_file_from_nc16 failed: {err}")
    return int(out_bytes.value)


class DecodeStepBridge:
    """Single-call C++ 72-sublayer decode token step (zero Python per-layer overhead)."""

    def __init__(self, init: Nc16DecodeInit, max_surv: int = 16384):
        self._lib = load_decode_lib()
        self._handle = self._lib.nc16_decode_ctx_create(ctypes.byref(init))
        if not self._handle:
            err = self._lib.nc16_decode_last_error().decode("utf-8", errors="replace")
            raise RuntimeError(f"nc16_decode_ctx_create failed: {err}")
        self._max_surv = int(max_surv)
        self._surv_ids_buf = np.empty(self._max_surv, dtype=np.int32)
        self._surv_logits_buf = np.empty(self._max_surv, dtype=np.float32)
        self._final_h_buf: Optional[np.ndarray] = None
        self.crystalball_hook = None

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.nc16_decode_ctx_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def last_error(self) -> str:
        return self._lib.nc16_decode_last_error().decode("utf-8", errors="replace")

    def init_lm_head_cs(self, cs_buf: HalBuffer, cache_path: Optional[Path] = None) -> None:
        cp = str(cache_path).encode("utf-8") if cache_path is not None else b""
        rc = int(
            self._lib.nc16_decode_init_lm_head_cs(
                self._handle,
                ctypes.c_void_p(cs_buf.handle),
                ctypes.c_void_p(cs_buf.host_ptr),
                int(cs_buf.nbytes),
                cp,
            )
        )
        if rc != 0:
            raise RuntimeError(f"nc16_decode_init_lm_head_cs failed: {self.last_error()}")

    def init_penumbra_lm_head(self, pen_buf: HalBuffer, penumbra_path: str | Path) -> None:
        rc = int(
            self._lib.nc16_decode_init_penumbra_lm_head(
                self._handle,
                ctypes.c_void_p(pen_buf.handle),
                ctypes.c_void_p(pen_buf.host_ptr),
                int(pen_buf.nbytes),
                str(penumbra_path).encode("utf-8"),
            )
        )
        if rc != 0:
            raise RuntimeError(
                f"nc16_decode_init_penumbra_lm_head failed: {self.last_error()}"
            )

    def estimate_k1_bytes(self, zskip_cache_path: Optional[str | Path] = None) -> Tuple[int, int]:
        aux_b = ctypes.c_uint64(0)
        zs_b = ctypes.c_uint64(0)
        zp = str(zskip_cache_path).encode("utf-8") if zskip_cache_path else b""
        rc = int(
            self._lib.nc16_decode_estimate_k1_bytes(
                self._handle, zp, ctypes.byref(aux_b), ctypes.byref(zs_b)
            )
        )
        if rc != 0:
            raise RuntimeError(f"nc16_decode_estimate_k1_bytes failed: {self.last_error()}")
        return int(aux_b.value), int(zs_b.value)

    def init_k1_fast_path(
        self,
        k1_aux_buf: HalBuffer,
        k1_zskip_buf: Optional[HalBuffer] = None,
        zskip_cache_path: Optional[str | Path] = None,
    ) -> None:
        zp = str(zskip_cache_path).encode("utf-8") if zskip_cache_path else b""
        rc = int(
            self._lib.nc16_decode_init_k1_fast_path(
                self._handle,
                ctypes.c_void_p(k1_aux_buf.handle),
                ctypes.c_void_p(k1_aux_buf.host_ptr),
                int(k1_aux_buf.nbytes),
                ctypes.c_void_p(k1_zskip_buf.handle) if k1_zskip_buf is not None else ctypes.c_void_p(0),
                ctypes.c_void_p(k1_zskip_buf.host_ptr) if k1_zskip_buf is not None else ctypes.c_void_p(0),
                int(k1_zskip_buf.nbytes) if k1_zskip_buf is not None else 0,
                zp,
            )
        )
        if rc != 0:
            raise RuntimeError(f"nc16_decode_init_k1_fast_path failed: {self.last_error()}")

    def init_k1_shk2(
        self,
        k1_shk2_buf: HalBuffer,
        shk2_cache_path: str | Path,
    ) -> None:
        rc = int(
            self._lib.nc16_decode_init_k1_shk2(
                self._handle,
                ctypes.c_void_p(k1_shk2_buf.handle),
                ctypes.c_void_p(k1_shk2_buf.host_ptr),
                int(k1_shk2_buf.nbytes),
                str(shk2_cache_path).encode("utf-8"),
            )
        )
        if rc != 0:
            raise RuntimeError(f"nc16_decode_init_k1_shk2 failed: {self.last_error()}")

    def reset_state(self) -> None:
        if self._handle:
            self._lib.nc16_decode_reset_state(self._handle)

    def run_block(self, block_idx: int, token_pos: int, abliterate: bool = False) -> None:
        rc = int(
            self._lib.nc16_decode_run_block(
                self._handle, int(block_idx), int(token_pos), int(abliterate)
            )
        )
        if rc != 0:
            raise RuntimeError(f"nc16_decode_run_block({block_idx}) failed: {self.last_error()}")

    def debug_load_embed(self, token_id: int) -> None:
        rc = int(self._lib.nc16_decode_debug_load_embed(self._handle, int(token_id)))
        if rc != 0:
            raise RuntimeError(f"nc16_decode_debug_load_embed failed: {self.last_error()}")

    def debug_dump_ws(self, tag: str) -> None:
        rc = int(
            self._lib.nc16_decode_debug_dump_ws(self._handle, tag.encode("utf-8"))
        )
        if rc != 0:
            raise RuntimeError(f"nc16_decode_debug_dump_ws failed: {self.last_error()}")

    def debug_final_readout(self, mode: int, cs_margin: float = 0.0) -> int:
        out_tok = ctypes.c_int32(-1)
        rc = int(
            self._lib.nc16_decode_debug_final_readout(
                self._handle, int(mode), ctypes.c_float(cs_margin), ctypes.byref(out_tok)
            )
        )
        if rc != 0:
            raise RuntimeError(f"nc16_decode_debug_final_readout failed: {self.last_error()}")
        return int(out_tok.value)

    def step_token(
        self,
        token_id: int,
        token_pos: int,
        abliterate: bool = False,
        mode: int = NC16_DECODE_GREEDY_CS,
        cs_margin: float = -1e-4,
    ) -> Tuple[int, bool, Optional[np.ndarray], Optional[np.ndarray]]:
        out_tok = ctypes.c_int32(-1)
        used_full = ctypes.c_int32(0)
        surv_cnt = ctypes.c_int32(0)
        want_shortlist = mode == NC16_DECODE_SHORTLIST_CS
        rc = int(
            self._lib.nc16_decode_step_token(
                self._handle,
                int(token_id),
                int(token_pos),
                int(abliterate),
                int(mode),
                ctypes.c_float(cs_margin),
                ctypes.byref(out_tok),
                ctypes.byref(used_full),
                ctypes.byref(surv_cnt),
                self._surv_ids_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
                if want_shortlist
                else None,
                self._surv_logits_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                if want_shortlist
                else None,
                self._max_surv if want_shortlist else 0,
            )
        )
        if rc != 0:
            raise RuntimeError(f"nc16_decode_step_token failed: {self.last_error()}")
        hook = self.crystalball_hook
        if hook is not None and int(mode) != NC16_DECODE_NO_LOGITS:
            hook(int(token_id), int(token_pos), int(mode))
        if want_shortlist and not bool(used_full.value):
            n = int(surv_cnt.value)
            return int(out_tok.value), False, self._surv_ids_buf[:n], self._surv_logits_buf[:n]
        return int(out_tok.value), bool(used_full.value), None, None

    def verify_k(
        self,
        token_ids: Sequence[int],
        token_pos_start: int,
        abliterate: bool = False,
        mode: int = NC16_DECODE_GREEDY_CS,
        cs_margin: float = -1e-4,
        match_len: int = 0,
        path_probs: Optional[Sequence[float]] = None,
    ) -> Tuple[int, np.ndarray, np.ndarray, bool]:
        toks = np.ascontiguousarray(token_ids, dtype=np.int32)
        k = int(len(toks))
        out_k = ctypes.c_uint32(0)
        out_ids = np.empty(k, dtype=np.int32)
        out_lgs = np.empty(k, dtype=np.float32)
        used_full = ctypes.c_int32(0)
        pp_ptr = None
        if path_probs is not None:
            pp = np.ascontiguousarray(path_probs, dtype=np.float32)
            if len(pp) >= k:
                pp_ptr = pp.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        rc = int(
            self._lib.nc16_decode_verify_k_ex(
                self._handle,
                toks.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                k,
                int(token_pos_start),
                int(abliterate),
                int(mode),
                ctypes.c_float(cs_margin),
                int(match_len),
                pp_ptr,
                ctypes.byref(out_k),
                out_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                out_lgs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.byref(used_full),
            )
        )
        if rc != 0:
            raise RuntimeError(f"nc16_decode_verify_k_ex failed: {self.last_error()}")
        ke = int(out_k.value)
        return ke, out_ids[:ke], out_lgs[:ke], bool(used_full.value)

    def attach_gdp_spec_ring(self, gdp_spec_ring_handle: int) -> None:
        rc = int(
            self._lib.nc16_decode_attach_gdp_spec_ring(
                self._handle, ctypes.c_void_p(gdp_spec_ring_handle)
            )
        )
        if rc != 0:
            raise RuntimeError(f"nc16_decode_attach_gdp_spec_ring failed: {self.last_error()}")

    def attach_omni_suffix(self, omni_suffix_handle: int) -> None:
        rc = int(
            self._lib.nc16_decode_attach_omni_suffix(
                self._handle, ctypes.c_void_p(omni_suffix_handle)
            )
        )
        if rc != 0:
            raise RuntimeError(f"nc16_decode_attach_omni_suffix failed: {self.last_error()}")

    def stage_crystalball_prefetch(self, items, epoch: int = 1) -> int:
        """Stages #1018 Crystal-Ball cold-union candidates in the C++
        decode-step userspace priority queue (kPrefetchDraft, epoch-tagged)."""
        n = len(items)
        if n == 0:
            return 0
        layers = np.empty(n, dtype=np.int32)
        experts = np.empty(n, dtype=np.int32)
        probs = np.empty(n, dtype=np.float32)
        modes = np.empty(n, dtype=np.int32)
        for i, it in enumerate(items):
            layers[i] = int(it[0])
            experts[i] = int(it[1])
            probs[i] = float(it[2])
            modes[i] = int(it[3]) if len(it) > 3 else 0
        rc = int(
            self._lib.nc16_decode_stage_crystalball_prefetch(
                self._handle,
                layers.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                experts.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                probs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                modes.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                int(n),
                int(epoch),
            )
        )
        if rc < 0:
            raise RuntimeError(
                f"nc16_decode_stage_crystalball_prefetch failed: {self.last_error()}"
            )
        return int(rc)

    def pump_crystalball_prefetch(self, max_layer: int = 3, max_submit: int = 4) -> int:
        if not hasattr(self._lib, "nc16_decode_pump_crystalball_prefetch"):
            return 0
        rc = int(
            self._lib.nc16_decode_pump_crystalball_prefetch(
                self._handle, int(max_layer), int(max_submit)
            )
        )
        if rc < 0:
            raise RuntimeError(
                f"nc16_decode_pump_crystalball_prefetch failed: {self.last_error()}"
            )
        return int(rc)

    def get_resident_bitmap(
        self, n_moe_layers: int = 28, n_experts: int = 512
    ) -> Optional[np.ndarray]:
        if not hasattr(self._lib, "nc16_decode_get_resident_bitmap"):
            return None
        n_words = (int(n_moe_layers) * int(n_experts) + 63) // 64
        out = np.empty(n_words, dtype=np.uint64)
        rc = int(
            self._lib.nc16_decode_get_resident_bitmap(
                self._handle,
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                int(n_words),
            )
        )
        if rc < 0:
            return None
        return out

    def read_final_h_f32(self) -> Optional[np.ndarray]:
        """Exact post-RMSNorm final readout h_t[dim] for Crystal-Ball.

        Copies the ws.x_norm row the GPU materialized during the last step
        (the #1018 trace-tap training space). Returns None when the path is
        fully cache-warm (no SSD pressure) or the C API is unavailable.
        """
        fn = getattr(self._lib, "nc16_decode_read_final_h_f32", None)
        if fn is None:
            return None
        if self._final_h_buf is None:
            self._final_h_buf = np.empty(3072, dtype=np.float32)
        rc = int(
            fn(
                self._handle,
                self._final_h_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.c_uint32(self._final_h_buf.size),
            )
        )
        if rc != 0:
            return None
        return self._final_h_buf.copy()

    def cancel_crystalball_epoch(self, min_epoch: int) -> int:
        rc = int(self._lib.nc16_decode_cancel_crystalball_epoch(self._handle, int(min_epoch)))
        if rc < 0:
            raise RuntimeError(
                f"nc16_decode_cancel_crystalball_epoch failed: {self.last_error()}"
            )
        return int(rc)

    def commit_crystalball_epoch(self, valid_epoch: int) -> int:
        rc = int(self._lib.nc16_decode_commit_crystalball_epoch(self._handle, int(valid_epoch)))
        if rc < 0:
            raise RuntimeError(
                f"nc16_decode_commit_crystalball_epoch failed: {self.last_error()}"
            )
        return int(rc)

    def set_eviction_guidance(self, scores) -> int:
        if not hasattr(self._lib, "nc16_decode_set_eviction_guidance"):
            return 0
        if scores is None:
            rc = int(self._lib.nc16_decode_set_eviction_guidance(self._handle, None, 0))
        else:
            arr = np.ascontiguousarray(scores, dtype=np.float32).ravel()
            self._guidance_ref = arr
            rc = int(
                self._lib.nc16_decode_set_eviction_guidance(
                    self._handle,
                    arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    int(arr.size),
                )
            )
        if rc < 0:
            raise RuntimeError(
                f"nc16_decode_set_eviction_guidance failed: {self.last_error()}"
            )
        return int(rc)

    def set_horizon_tokens(self, tokens) -> None:
        toks = np.ascontiguousarray(tokens, dtype=np.int32)
        ptr = (
            toks.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
            if toks.size > 0
            else None
        )
        rc = int(
            self._lib.nc16_decode_set_horizon_tokens(
                self._handle, ptr, int(toks.size)
            )
        )
        if rc != 0:
            raise RuntimeError(f"nc16_decode_set_horizon_tokens failed: {self.last_error()}")

    def enable_dflash_taps(self, enabled: bool) -> None:
        rc = int(self._lib.nc16_decode_enable_dflash_taps(self._handle, 1 if enabled else 0))
        if rc != 0:
            raise RuntimeError(f"nc16_decode_enable_dflash_taps failed: {self.last_error()}")

    def read_dflash_taps(self, max_tokens: int = 16, dim: int = 3072) -> np.ndarray:
        buf = np.empty((int(max_tokens), 5, int(dim)), dtype=np.float32)
        n = int(
            self._lib.nc16_decode_read_dflash_taps(
                self._handle,
                buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                int(max_tokens),
            )
        )
        return buf[:n]

    def verify_commit(self, n_accepted_inputs: int, token_pos_start: int) -> None:
        rc = int(
            self._lib.nc16_decode_verify_commit(
                self._handle, int(n_accepted_inputs), int(token_pos_start)
            )
        )
        if rc != 0:
            raise RuntimeError(f"nc16_decode_verify_commit failed: {self.last_error()}")

    def verify_abort(self) -> None:
        """Abandons a stale H1c verify window (exception paths between
        verify_k and verify_commit). No-op when no window is active."""
        rc = int(self._lib.nc16_decode_verify_abort(self._handle))
        if rc != 0:
            raise RuntimeError(f"nc16_decode_verify_abort failed: {self.last_error()}")

    def project_lm_head_bf16(
        self,
        hidden_bf16: bytes | bytearray | memoryview | np.ndarray,
        k_tokens: int,
        cs_margin: float = -1e-4,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Projects [k_tokens, 3072] BF16 hidden states through the GPU Penumbra /
        LM-head into exact argmax draft token IDs + logits."""
        k = int(k_tokens)
        if isinstance(hidden_bf16, np.ndarray):
            h_u16 = np.ascontiguousarray(hidden_bf16.view(np.uint16)).ravel()
        else:
            h_u16 = np.ascontiguousarray(np.frombuffer(hidden_bf16, dtype=np.uint16))
        if h_u16.size < k * 3072:
            raise ValueError(
                f"project_lm_head_bf16: expected >= {k * 3072} uint16s, got {h_u16.size}"
            )
        out_ids = np.empty(k, dtype=np.int32)
        out_lgs = np.empty(k, dtype=np.float32)
        rc = int(
            self._lib.nc16_decode_project_lm_head_bf16(
                self._handle,
                h_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                k,
                ctypes.c_float(cs_margin),
                out_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                out_lgs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
        )
        if rc != 0:
            raise RuntimeError(
                f"nc16_decode_project_lm_head_bf16 failed: {self.last_error()}"
            )
        return out_ids, out_lgs

    def project_lm_head_screen_topk_bf16(
        self,
        hidden_bf16: bytes | bytearray | memoryview | np.ndarray,
        k_tokens: int,
        top_k: int = 32,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Fast draft-only Penumbra Phase A Q4 screen projection (~2-3 ms vs
        ~58 ms for full Phase B exact fallback). Returns (ids [k, top_k] i32,
        logits [k, top_k] f32)."""
        k = int(k_tokens)
        tk = int(top_k)
        if isinstance(hidden_bf16, np.ndarray):
            h_u16 = np.ascontiguousarray(hidden_bf16.view(np.uint16)).ravel()
        else:
            h_u16 = np.ascontiguousarray(np.frombuffer(hidden_bf16, dtype=np.uint16))
        if h_u16.size < k * 3072:
            raise ValueError(
                f"project_lm_head_screen_topk_bf16: expected >= {k * 3072} uint16s, got {h_u16.size}"
            )
        out_ids = np.empty((k, tk), dtype=np.int32)
        out_lgs = np.empty((k, tk), dtype=np.float32)
        rc = int(
            self._lib.nc16_decode_project_lm_head_screen_topk_bf16(
                self._handle,
                h_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                k,
                tk,
                out_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                out_lgs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
        )
        if rc != 0:
            raise RuntimeError(
                f"nc16_decode_project_lm_head_screen_topk_bf16 failed: {self.last_error()}"
            )
        return out_ids, out_lgs

    def read_vk_taps(self, n_tokens: int) -> np.ndarray:
        """Copies [n_tokens, 5, 3072] f32 taps captured during verify_k."""
        n = int(n_tokens)
        out = np.empty((n, 5, 3072), dtype=np.float32)
        rc = int(
            self._lib.nc16_decode_read_vk_taps(
                self._handle,
                n,
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
        )
        if rc != 0:
            raise RuntimeError(f"nc16_decode_read_vk_taps failed: {self.last_error()}")
        return out

    def preload_experts(self, item_ids) -> int:
        """Sequentially preloads expert item ids into free slab-pool slots
        (boot order_table preloader + prefill-histogram warm seeding). Fills
        existing pool slots only (zero extra RAM). Returns items now resident."""
        ids = np.ascontiguousarray(item_ids, dtype=np.int32)
        if ids.size == 0:
            return 0
        out_loaded = ctypes.c_uint32(0)
        rc = int(
            self._lib.nc16_decode_preload_experts(
                self._handle,
                ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                int(ids.size),
                ctypes.byref(out_loaded),
            )
        )
        if rc != 0:
            raise RuntimeError(f"nc16_decode_preload_experts failed: {self.last_error()}")
        return int(out_loaded.value)

    def read_router_hist(self, n_counts: int, reset: bool = True):
        """Reads (and optionally resets) the NC16_WARM_SEED router activation
        histogram. Returns (counts u32[n_counts], tokens_accumulated) or None
        when the histogram is disabled."""
        counts = np.zeros(int(n_counts), dtype=np.uint32)
        tokens = ctypes.c_uint64(0)
        rc = int(
            self._lib.nc16_decode_read_router_hist(
                self._handle,
                counts.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                int(n_counts),
                ctypes.byref(tokens),
                1 if reset else 0,
            )
        )
        if rc < 0:
            return None
        return counts[:rc], int(tokens.value)

    def perf_stats(self) -> dict:
        st = Nc16DecodePerfStats()
        self._lib.nc16_decode_get_perf_stats(self._handle, ctypes.byref(st))
        toks = max(1, int(st.tokens_stepped))
        return {
            "tokens_stepped": int(st.tokens_stepped),
            "avg_total_ms": round(st.total_us / 1000.0 / toks, 3),
            "avg_embed_ms": round(st.embed_us / 1000.0 / toks, 3),
            "avg_cpu_route_ms": round(st.cpu_route_us / 1000.0 / toks, 3),
            "avg_uring_wait_ms": round(st.uring_wait_us / 1000.0 / toks, 3),
            "avg_gpu_wait_ms": round(st.gpu_wait_us / 1000.0 / toks, 3),
            "avg_lmh_ms": round(st.lmh_us / 1000.0 / toks, 3),
            "gpu_submits": int(st.gpu_submits),
            "gpu_waits": int(st.gpu_waits),
            "zero_copy_slab_reads": int(st.zero_copy_slab_reads),
            "bounce_slab_reads": int(st.bounce_slab_reads),
            "cs_lmh_hits": int(st.cs_lmh_hits),
            "cs_lmh_fallbacks": int(st.cs_lmh_fallbacks),
            "cs_avg_survivors": round(
                st.cs_total_survivors / max(1, int(st.cs_lmh_hits)), 1
            ),
            "penumbra_lmh_hits": int(st.penumbra_lmh_hits),
            "penumbra_lmh_fallbacks": int(st.penumbra_lmh_fallbacks),
            "verify_k_calls": int(st.verify_k_calls),
            "verify_k_tokens_eval": int(st.verify_k_tokens_eval),
            "verify_k_tokens_accepted": int(st.verify_k_tokens_accepted),
            "verify_k_mid_truncations": int(st.verify_k_mid_truncations),
            "verify_k_gdp_rollbacks": int(st.verify_k_gdp_rollbacks),
            "verify_k_dsa_rollbacks": int(st.verify_k_dsa_rollbacks),
            "verify_k_expert_requests": int(st.verify_k_expert_requests),
            "verify_k_unique_experts": int(st.verify_k_unique_experts),
            "verify_k_unique_cold_misses": int(st.verify_k_unique_cold_misses),
            "verify_k_unbatched_cold_misses": int(st.verify_k_unbatched_cold_misses),
            "verify_k_cold_amortization": round(
                st.verify_k_unbatched_cold_misses / max(1, int(st.verify_k_unique_cold_misses)), 4
            ),
            "verify_k_hopt_prefetches": int(st.verify_k_hopt_prefetches),
            "spec_prefetch_issued": int(st.spec_prefetch_issued),
            "spec_prefetch_hits_ready": int(st.spec_prefetch_hits_ready),
            "spec_prefetch_hits_inflight": int(st.spec_prefetch_hits_inflight),
            "spec_prefetch_wasted": int(st.spec_prefetch_wasted),
            "gpu_dispatches": int(st.gpu_dispatches),
            "gpu_barriers": int(st.gpu_barriers),
            "vk_megakernel_blocks": int(st.vk_megakernel_blocks),
        }

    def reset_perf_stats(self) -> None:
        if self._handle:
            self._lib.nc16_decode_reset_perf_stats(self._handle)

    def tap_capture_bytes(self) -> int:
        """Extra k1_aux_buf bytes required when tap capture is enabled."""
        fn = self._lib.nc16_decode_tap_capture_bytes
        fn.restype = ctypes.c_uint64
        fn.argtypes = []
        return int(fn())

    def read_taps(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """0-FLOP tap capture readback (NC16_TAP_CAPTURE=1 only).

        Returns (xnorm, router, meta):
          xnorm  : [5, 3072] float32 (sublayers 5, 21, 39, 57 + final readout 72)
          router : [28, 16] int32 (top-k expert IDs per MoE layer)
          meta   : [8] int32 (token_id, token_pos, valid, topk, path, ...)
        Call only after the token step has completed (host-visible RAM).
        """
        xnorm = np.zeros((5, 3072), dtype=np.float32)
        router = np.zeros((28, 16), dtype=np.int32)
        meta = np.zeros(8, dtype=np.int32)
        rc = int(
            self._lib.nc16_decode_read_taps(
                self._handle,
                xnorm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                router.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                meta.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            )
        )
        if rc != 0:
            raise RuntimeError(f"nc16_decode_read_taps failed: {self.last_error()}")
        return xnorm, router, meta

    def read_taps_h(self) -> np.ndarray:
        """0-FLOP latent readback (NC16_TAP_CAPTURE=1 only).

        Returns [28, 768] float32: the per-MoE-layer bf16-rounded h_lat that
        the router selected from and the RLS predictor consumed this token.
        Only valid when read_taps()[2][4] == 0 (normal pipelined path).
        """
        h = np.zeros((28, 768), dtype=np.float32)
        rc = int(
            self._lib.nc16_decode_read_taps_h(
                self._handle, h.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            )
        )
        if rc != 0:
            raise RuntimeError(f"nc16_decode_read_taps_h failed: {self.last_error()}")
        return h
