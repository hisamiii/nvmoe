"""ctypes wrapper for the C++20 15.1 MiB Exact Radix Prefix Checkpoint Cache.

Wraps runtime/build/libnc16_suffix_radix.so (runtime/radix_prefix.{h,cc}):
  - Stores exact content-hashed checkpoints of the 32 GDP recurrent states
    (~15.1 MiB = 15,826,944 B) + DSA SsdKvPager page handles at chunk boundaries
    (default 512 or 1024 tokens).
  - 100% bit-exact prefix match (chained 128-bit content hash + exact token-ID
    comparison) and CRC32-verified restore (0 drift vs full cold prefill).
  - Strictly bounded LRU RAM cap (default <= 128 MiB, or configurable slots).
"""

from __future__ import annotations

import ctypes
import dataclasses
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .config import ModelConfig
from .suffix_spec import SUFFIX_RADIX_SO, load_suffix_radix_lib

DEFAULT_GDP_STATE_BYTES = ModelConfig().gdp_ckpt_state_bytes  # 15,826,944 B (~15.1 MiB)
DEFAULT_RADIX_MAX_RAM_BYTES = 128 * 1024 * 1024  # 128 MiB

_RADIX_CONFIGURED_LIBS: set[int] = set()


class DsaPageHandleStruct(ctypes.Structure):
    """Exact ABI match for nc16::DsaPageHandle (24 bytes, 0 padding)."""

    _fields_ = [
        ("layer_id", ctypes.c_uint32),
        ("page_index", ctypes.c_uint32),
        ("ssd_offset", ctypes.c_uint64),
        ("valid_tokens", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
    ]


@dataclasses.dataclass(frozen=True)
class DsaPageHandle:
    layer_id: int
    page_index: int
    ssd_offset: int
    valid_tokens: int
    flags: int = 0


RADIX_COMPRESS_NONE = 0
RADIX_COMPRESS_FP32_PLANE = 1
RADIX_COMPRESS_BF16_PLANE = 2
RADIX_COMPRESS_AUTO = 3

RADIX_EVICT_COST_AWARE = 0
RADIX_EVICT_LRU = 1


@dataclasses.dataclass
class RadixPrefixConfig:
    chunk_tokens: int = 512
    max_ram_bytes: int = DEFAULT_RADIX_MAX_RAM_BYTES
    max_slots: int = 0
    verify_crc_on_restore: bool = True
    compression_mode: int = RADIX_COMPRESS_NONE
    eviction_policy: int = RADIX_EVICT_LRU
    spill_path: str = ""
    max_spill_bytes: int = 512 * 1024 * 1024
    spill_use_o_direct: bool = True
    promote_on_spill_restore: bool = False


@dataclasses.dataclass(frozen=True)
class RadixMatch:
    found: bool
    node_id: int = 0
    matched_tokens: int = 0
    content_hash_lo: int = 0
    content_hash_hi: int = 0
    gdp_bytes: int = 0
    dsa_handle_count: int = 0


@dataclasses.dataclass(frozen=True)
class RadixPrefixStats:
    inserts: int
    dedup_hits: int
    lookup_calls: int
    prefix_hits: int
    prefix_misses: int
    restores: int
    evictions: int
    crc_errors: int
    tokens_skipped_total: int
    resident_bytes: int
    peak_resident_bytes: int
    cached_checkpoints: int
    total_nodes: int

    @property
    def resident_mib(self) -> float:
        return self.resident_bytes / (1024.0 * 1024.0)

    @property
    def peak_resident_mib(self) -> float:
        return self.peak_resident_bytes / (1024.0 * 1024.0)


def _bind_radix_abi(lib: ctypes.CDLL) -> ctypes.CDLL:
    if id(lib) in _RADIX_CONFIGURED_LIBS:
        return lib

    lib.nc16_radix_create.argtypes = [
        ctypes.c_uint32,
        ctypes.c_uint64,
        ctypes.c_uint32,
        ctypes.c_int,
    ]
    lib.nc16_radix_create.restype = ctypes.c_void_p

    lib.nc16_radix_create_v2.argtypes = [
        ctypes.c_uint32,
        ctypes.c_uint64,
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_char_p,
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.nc16_radix_create_v2.restype = ctypes.c_void_p

    lib.nc16_radix_pin.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int]
    lib.nc16_radix_pin.restype = ctypes.c_int

    lib.nc16_radix_delete.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
    lib.nc16_radix_delete.restype = ctypes.c_int

    lib.nc16_radix_get_kv_refcount.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint64,
    ]
    lib.nc16_radix_get_kv_refcount.restype = ctypes.c_uint32

    lib.nc16_radix_live_kv_pages.argtypes = [ctypes.c_void_p]
    lib.nc16_radix_live_kv_pages.restype = ctypes.c_uint64

    lib.nc16_radix_stats_ext.argtypes = (
        [ctypes.c_void_p]
        + [ctypes.POINTER(ctypes.c_uint64)] * 6
        + [ctypes.POINTER(ctypes.c_uint32)]
        + [ctypes.POINTER(ctypes.c_uint64)] * 6
        + [ctypes.POINTER(ctypes.c_double)] * 4
    )
    lib.nc16_radix_stats_ext.restype = None

    lib.nc16_radix_destroy.argtypes = [ctypes.c_void_p]
    lib.nc16_radix_destroy.restype = None

    lib.nc16_radix_clear.argtypes = [ctypes.c_void_p]
    lib.nc16_radix_clear.restype = None

    lib.nc16_radix_insert.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.nc16_radix_insert.restype = ctypes.c_int

    lib.nc16_radix_match.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.nc16_radix_match.restype = ctypes.c_int

    lib.nc16_radix_restore.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.nc16_radix_restore.restype = ctypes.c_int

    lib.nc16_radix_evict_to_budget.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
    lib.nc16_radix_evict_to_budget.restype = ctypes.c_uint32

    lib.nc16_radix_stats.argtypes = (
        [ctypes.c_void_p]
        + [ctypes.POINTER(ctypes.c_uint64)] * 11
        + [ctypes.POINTER(ctypes.c_uint32)] * 2
    )
    lib.nc16_radix_stats.restype = None

    _RADIX_CONFIGURED_LIBS.add(id(lib))
    return lib


class RadixPrefixCache:
    """Exact 15.1 MiB GDP + DSA SsdKvPager radix prefix checkpoint cache."""

    def __init__(
        self,
        config: Optional[RadixPrefixConfig] = None,
        so_path: Path = SUFFIX_RADIX_SO,
    ):
        self.cfg = config or RadixPrefixConfig()
        self._lib = _bind_radix_abi(load_suffix_radix_lib(so_path))
        if (
            self.cfg.compression_mode != RADIX_COMPRESS_NONE
            or self.cfg.eviction_policy != RADIX_EVICT_LRU
            or self.cfg.spill_path
        ):
            self._handle = self._lib.nc16_radix_create_v2(
                ctypes.c_uint32(self.cfg.chunk_tokens),
                ctypes.c_uint64(self.cfg.max_ram_bytes),
                ctypes.c_uint32(self.cfg.max_slots),
                ctypes.c_int(1 if self.cfg.verify_crc_on_restore else 0),
                ctypes.c_uint32(self.cfg.compression_mode),
                ctypes.c_uint32(self.cfg.eviction_policy),
                self.cfg.spill_path.encode("utf-8") if self.cfg.spill_path else None,
                ctypes.c_uint64(self.cfg.max_spill_bytes),
                ctypes.c_int(1 if self.cfg.spill_use_o_direct else 0),
                ctypes.c_int(1 if self.cfg.promote_on_spill_restore else 0),
            )
        else:
            self._handle = self._lib.nc16_radix_create(
                ctypes.c_uint32(self.cfg.chunk_tokens),
                ctypes.c_uint64(self.cfg.max_ram_bytes),
                ctypes.c_uint32(self.cfg.max_slots),
                ctypes.c_int(1 if self.cfg.verify_crc_on_restore else 0),
            )
        if not self._handle:
            raise RuntimeError("nc16_radix_create failed")

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.nc16_radix_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def __enter__(self) -> "RadixPrefixCache":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def clear(self) -> None:
        self._lib.nc16_radix_clear(self._handle)

    def insert_checkpoint(
        self,
        token_ids: Sequence[int] | np.ndarray,
        gdp_state: bytes | bytearray | memoryview | np.ndarray,
        dsa_handles: Sequence[DsaPageHandle] = (),
    ) -> int:
        """Inserts a bit-exact checkpoint at a chunk boundary; returns node_id."""
        toks = np.ascontiguousarray(token_ids, dtype=np.int32).ravel()
        gdp_u8 = np.frombuffer(gdp_state, dtype=np.uint8)
        if not gdp_u8.flags.c_contiguous:
            gdp_u8 = np.ascontiguousarray(gdp_u8)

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

        node_id = ctypes.c_uint64(0)
        gdp_ptr = (
            gdp_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
            if gdp_u8.size > 0
            else ctypes.POINTER(ctypes.c_uint8)()
        )
        rc = int(
            self._lib.nc16_radix_insert(
                self._handle,
                toks.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ctypes.c_uint32(toks.size),
                gdp_ptr,
                ctypes.c_uint64(gdp_u8.size),
                h_ptr,
                ctypes.c_uint32(n_h),
                ctypes.byref(node_id),
            )
        )
        if rc != 0:
            raise OSError(-rc, f"nc16_radix_insert failed (rc={rc})")
        return int(node_id.value)

    def match_longest_prefix(
        self, token_ids: Sequence[int] | np.ndarray
    ) -> RadixMatch:
        """Matches the longest bit-exact cached prefix checkpoint."""
        toks = np.ascontiguousarray(token_ids, dtype=np.int32).ravel()
        if toks.size == 0:
            return RadixMatch(found=False)

        node_id = ctypes.c_uint64(0)
        matched_toks = ctypes.c_uint32(0)
        h_lo = ctypes.c_uint64(0)
        h_hi = ctypes.c_uint64(0)
        gdp_b = ctypes.c_uint64(0)
        dsa_n = ctypes.c_uint32(0)

        found = int(
            self._lib.nc16_radix_match(
                self._handle,
                toks.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ctypes.c_uint32(toks.size),
                ctypes.byref(node_id),
                ctypes.byref(matched_toks),
                ctypes.byref(h_lo),
                ctypes.byref(h_hi),
                ctypes.byref(gdp_b),
                ctypes.byref(dsa_n),
            )
        )
        if not found:
            return RadixMatch(found=False)
        return RadixMatch(
            found=True,
            node_id=int(node_id.value),
            matched_tokens=int(matched_toks.value),
            content_hash_lo=int(h_lo.value),
            content_hash_hi=int(h_hi.value),
            gdp_bytes=int(gdp_b.value),
            dsa_handle_count=int(dsa_n.value),
        )

    def restore_checkpoint(
        self, match: RadixMatch
    ) -> Tuple[np.ndarray, List[DsaPageHandle]]:
        """Restores exact GDP state uint8 array and DSA SsdKvPager handles."""
        if not match.found:
            raise ValueError("cannot restore an unmatched RadixMatch")
        out_gdp = np.empty(match.gdp_bytes, dtype=np.uint8)
        n_h = match.dsa_handle_count
        h_arr = (DsaPageHandleStruct * n_h)() if n_h > 0 else None
        h_ptr = ctypes.cast(h_arr, ctypes.c_void_p) if h_arr is not None else ctypes.c_void_p(0)
        out_gdp_b = ctypes.c_uint64(0)
        out_dsa_n = ctypes.c_uint32(0)

        gdp_ptr = (
            out_gdp.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
            if out_gdp.size > 0
            else ctypes.POINTER(ctypes.c_uint8)()
        )
        rc = int(
            self._lib.nc16_radix_restore(
                self._handle,
                ctypes.c_uint64(match.node_id),
                gdp_ptr,
                ctypes.c_uint64(out_gdp.size),
                h_ptr,
                ctypes.c_uint32(n_h),
                ctypes.byref(out_gdp_b),
                ctypes.byref(out_dsa_n),
            )
        )
        if rc != 0:
            raise OSError(-rc, f"nc16_radix_restore failed (rc={rc})")

        handles: List[DsaPageHandle] = []
        if h_arr is not None:
            for i in range(int(out_dsa_n.value)):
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
        return out_gdp[: int(out_gdp_b.value)], handles

    def evict_to_budget(self, target_bytes: int) -> int:
        return int(
            self._lib.nc16_radix_evict_to_budget(
                self._handle, ctypes.c_uint64(target_bytes)
            )
        )

    def stats(self) -> RadixPrefixStats:
        u64s = [ctypes.c_uint64(0) for _ in range(11)]
        u32s = [ctypes.c_uint32(0) for _ in range(2)]
        self._lib.nc16_radix_stats(
            self._handle,
            *[ctypes.byref(v) for v in u64s],
            *[ctypes.byref(v) for v in u32s],
        )
        return RadixPrefixStats(
            inserts=int(u64s[0].value),
            dedup_hits=int(u64s[1].value),
            lookup_calls=int(u64s[2].value),
            prefix_hits=int(u64s[3].value),
            prefix_misses=int(u64s[4].value),
            restores=int(u64s[5].value),
            evictions=int(u64s[6].value),
            crc_errors=int(u64s[7].value),
            tokens_skipped_total=int(u64s[8].value),
            resident_bytes=int(u64s[9].value),
            peak_resident_bytes=int(u64s[10].value),
            cached_checkpoints=int(u32s[0].value),
            total_nodes=int(u32s[1].value),
        )

    def pin_checkpoint(self, node_id: int, pinned: bool = True) -> None:
        rc = int(self._lib.nc16_radix_pin(self._handle, ctypes.c_uint64(node_id), 1 if pinned else 0))
        if rc != 0:
            raise OSError(-rc, f"nc16_radix_pin failed (rc={rc})")

    def delete_checkpoint(self, node_id: int) -> None:
        rc = int(self._lib.nc16_radix_delete(self._handle, ctypes.c_uint64(node_id)))
        if rc != 0:
            raise OSError(-rc, f"nc16_radix_delete failed (rc={rc})")

    def get_kv_refcount(self, layer_id: int, ssd_offset: int) -> int:
        return int(
            self._lib.nc16_radix_get_kv_refcount(
                self._handle, ctypes.c_uint32(layer_id), ctypes.c_uint64(ssd_offset)
            )
        )

    def live_kv_pages(self) -> int:
        return int(self._lib.nc16_radix_live_kv_pages(self._handle))

    def stats_ext(self) -> dict:
        u64_a = [ctypes.c_uint64(0) for _ in range(6)]
        u32_sp = ctypes.c_uint32(0)
        u64_b = [ctypes.c_uint64(0) for _ in range(6)]
        f64_c = [ctypes.c_double(0.0) for _ in range(4)]
        self._lib.nc16_radix_stats_ext(
            self._handle,
            *[ctypes.byref(v) for v in u64_a],
            ctypes.byref(u32_sp),
            *[ctypes.byref(v) for v in u64_b],
            *[ctypes.byref(v) for v in f64_c],
        )
        return {
            "ram_hits": int(u64_a[0].value),
            "ssd_spill_hits": int(u64_a[1].value),
            "spills_to_ssd": int(u64_a[2].value),
            "ssd_restores": int(u64_a[3].value),
            "ssd_evictions": int(u64_a[4].value),
            "ssd_bytes_used": int(u64_a[5].value),
            "spilled_checkpoints": int(u32_sp.value),
            "raw_gdp_bytes_resident": int(u64_b[0].value),
            "stored_gdp_bytes_resident": int(u64_b[1].value),
            "edge_splits": int(u64_b[2].value),
            "zero_copy_forks": int(u64_b[3].value),
            "kv_cow_copies": int(u64_b[4].value),
            "kv_pages_freed": int(u64_b[5].value),
            "compress_ms_total": float(f64_c[0].value),
            "decompress_ms_total": float(f64_c[1].value),
            "spill_write_ms_total": float(f64_c[2].value),
            "spill_read_ms_total": float(f64_c[3].value),
        }
