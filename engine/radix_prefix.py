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


# ---------------------------------------------------------------------------
# 2-Level 100% Bit-Exact GDP Ring Buffer (GdpSpecRing + GdpEditRing)
# ---------------------------------------------------------------------------

GDP_PREC_FP32 = 1
GDP_PREC_BF16 = 2

_GDP_RING_CONFIGURED_LIBS: set[int] = set()


@dataclasses.dataclass
class GdpSpecRingConfig:
    n_layers: int = 32
    n_heads: int = 24
    n_hh: int = 3
    k_dim: int = 128
    v_dim: int = 64
    conv_width: int = 3
    max_k: int = 16
    state_precision: int = GDP_PREC_FP32
    delta_precision: int = GDP_PREC_FP32
    replay_threads: int = 8


@dataclasses.dataclass(frozen=True)
class GdpSpecRingStats:
    spec_steps_begun: int
    draft_tokens_recorded: int
    fast_path_commits: int
    rollbacks: int
    rollback_zero_accept: int
    replay_steps_total: int
    anchor_bytes: int
    delta_ring_bytes: int
    total_ram_bytes: int
    last_rollback_ms: float
    total_rollback_ms: float

    @property
    def total_ram_mib(self) -> float:
        return self.total_ram_bytes / (1024.0 * 1024.0)


@dataclasses.dataclass
class GdpEditRingConfig:
    stride_tokens: int = 64
    ring_slots: int = 16
    max_ram_bytes: int = 32 * 1024 * 1024
    max_spill_bytes: int = 512 * 1024 * 1024
    spill_path: str = ""
    spill_use_o_direct: bool = True
    compression_mode: int = RADIX_COMPRESS_AUTO
    eviction_policy: int = RADIX_EVICT_LRU
    verify_crc_on_restore: bool = True
    codec_threads: int = 8


@dataclasses.dataclass(frozen=True)
class GdpEditSnap:
    found: bool
    node_id: int = 0
    snapped_tokens: int = 0
    replay_tokens: int = 0
    from_ssd_spill: bool = False
    restore_ms: float = 0.0
    gdp_bytes: int = 0
    dsa_handle_count: int = 0


@dataclasses.dataclass(frozen=True)
class GdpEditRingStats:
    ring_capacity: int
    live_slots: int
    total_writes: int
    ring_wraps: int
    slot_evictions: int
    edit_snaps: int
    edit_misses: int
    ram_snap_hits: int
    ssd_snap_hits: int
    tokens_saved_total: int
    replay_tokens_total: int
    resident_ram_bytes: int
    peak_ram_bytes: int
    ssd_bytes_used: int
    peak_ssd_bytes: int
    live_kv_pages: int
    crc_errors: int
    last_restore_ms: float

    @property
    def resident_ram_mib(self) -> float:
        return self.resident_ram_bytes / (1024.0 * 1024.0)

    @property
    def peak_ram_mib(self) -> float:
        return self.peak_ram_bytes / (1024.0 * 1024.0)

    @property
    def ssd_used_mib(self) -> float:
        return self.ssd_bytes_used / (1024.0 * 1024.0)


def _bind_gdp_ring_abi(lib: ctypes.CDLL) -> ctypes.CDLL:
    if id(lib) in _GDP_RING_CONFIGURED_LIBS:
        return lib

    lib.nc16_gdp_spec_ring_create.argtypes = [ctypes.c_uint32] * 10
    lib.nc16_gdp_spec_ring_create.restype = ctypes.c_void_p

    lib.nc16_gdp_spec_ring_destroy.argtypes = [ctypes.c_void_p]
    lib.nc16_gdp_spec_ring_destroy.restype = None

    lib.nc16_gdp_spec_ring_state_bytes.argtypes = [ctypes.c_void_p]
    lib.nc16_gdp_spec_ring_state_bytes.restype = ctypes.c_uint64

    lib.nc16_gdp_spec_ring_delta_bytes.argtypes = [ctypes.c_void_p]
    lib.nc16_gdp_spec_ring_delta_bytes.restype = ctypes.c_uint64

    lib.nc16_gdp_spec_ring_ram_bytes.argtypes = [ctypes.c_void_p]
    lib.nc16_gdp_spec_ring_ram_bytes.restype = ctypes.c_uint64

    lib.nc16_gdp_spec_ring_begin.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_uint64,
    ]
    lib.nc16_gdp_spec_ring_begin.restype = ctypes.c_int

    lib.nc16_gdp_spec_ring_record_delta.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.nc16_gdp_spec_ring_record_delta.restype = ctypes.c_int

    lib.nc16_gdp_spec_ring_step_and_record.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.nc16_gdp_spec_ring_step_and_record.restype = ctypes.c_int

    lib.nc16_gdp_spec_ring_apply_direct.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.nc16_gdp_spec_ring_apply_direct.restype = ctypes.c_int

    lib.nc16_gdp_spec_ring_commit_or_rollback.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_uint64,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.nc16_gdp_spec_ring_commit_or_rollback.restype = ctypes.c_int

    lib.nc16_gdp_spec_ring_algebraic_reverse.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_uint64,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.nc16_gdp_spec_ring_algebraic_reverse.restype = ctypes.c_int

    lib.nc16_gdp_spec_ring_stats.argtypes = (
        [ctypes.c_void_p]
        + [ctypes.POINTER(ctypes.c_uint64)] * 9
        + [ctypes.POINTER(ctypes.c_double)] * 2
    )
    lib.nc16_gdp_spec_ring_stats.restype = None

    lib.nc16_gdp_edit_ring_create.argtypes = [
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.c_uint32,
    ]
    lib.nc16_gdp_edit_ring_create.restype = ctypes.c_void_p

    lib.nc16_gdp_edit_ring_destroy.argtypes = [ctypes.c_void_p]
    lib.nc16_gdp_edit_ring_destroy.restype = None

    lib.nc16_gdp_edit_ring_clear.argtypes = [ctypes.c_void_p]
    lib.nc16_gdp_edit_ring_clear.restype = None

    lib.nc16_gdp_edit_ring_record.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_uint64,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.nc16_gdp_edit_ring_record.restype = ctypes.c_int

    lib.nc16_gdp_edit_ring_match.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.nc16_gdp_edit_ring_match.restype = ctypes.c_int

    lib.nc16_gdp_edit_ring_restore.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.nc16_gdp_edit_ring_restore.restype = ctypes.c_int

    lib.nc16_gdp_edit_ring_force_spill.argtypes = [ctypes.c_void_p]
    lib.nc16_gdp_edit_ring_force_spill.restype = ctypes.c_uint32

    lib.nc16_gdp_edit_ring_stats.argtypes = (
        [ctypes.c_void_p]
        + [ctypes.POINTER(ctypes.c_uint32)] * 2
        + [ctypes.POINTER(ctypes.c_uint64)] * 15
        + [ctypes.POINTER(ctypes.c_double)]
    )
    lib.nc16_gdp_edit_ring_stats.restype = None

    _GDP_RING_CONFIGURED_LIBS.add(id(lib))
    return lib


class GdpSpecRing:
    """Level-1 in-RAM speculative-decode GDP rollback ring (0-ULP exact)."""

    def __init__(
        self,
        config: Optional[GdpSpecRingConfig] = None,
        so_path: Path = SUFFIX_RADIX_SO,
    ):
        self.cfg = config or GdpSpecRingConfig()
        self._lib = _bind_gdp_ring_abi(load_suffix_radix_lib(so_path))
        self._handle = self._lib.nc16_gdp_spec_ring_create(
            ctypes.c_uint32(self.cfg.n_layers),
            ctypes.c_uint32(self.cfg.n_heads),
            ctypes.c_uint32(self.cfg.n_hh),
            ctypes.c_uint32(self.cfg.k_dim),
            ctypes.c_uint32(self.cfg.v_dim),
            ctypes.c_uint32(self.cfg.conv_width),
            ctypes.c_uint32(self.cfg.max_k),
            ctypes.c_uint32(self.cfg.state_precision),
            ctypes.c_uint32(self.cfg.delta_precision),
            ctypes.c_uint32(self.cfg.replay_threads),
        )
        if not self._handle:
            raise RuntimeError("nc16_gdp_spec_ring_create failed")

    @property
    def handle(self) -> int:
        return int(self._handle or 0)

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.nc16_gdp_spec_ring_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def __enter__(self) -> "GdpSpecRing":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    @property
    def state_bytes(self) -> int:
        return int(self._lib.nc16_gdp_spec_ring_state_bytes(self._handle))

    @property
    def delta_slot_bytes(self) -> int:
        return int(self._lib.nc16_gdp_spec_ring_delta_bytes(self._handle))

    @property
    def total_ram_bytes(self) -> int:
        return int(self._lib.nc16_gdp_spec_ring_ram_bytes(self._handle))

    @staticmethod
    def _as_u8_rw(buf: np.ndarray) -> np.ndarray:
        if not isinstance(buf, np.ndarray) or not buf.flags.c_contiguous:
            raise ValueError("live_state must be a C-contiguous writable numpy array")
        return buf.view(np.uint8).ravel()

    @staticmethod
    def _as_f32(arr: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(arr, dtype=np.float32).ravel()

    def begin_spec_step(self, live_state: np.ndarray) -> None:
        u8 = self._as_u8_rw(live_state)
        rc = int(
            self._lib.nc16_gdp_spec_ring_begin(
                self._handle,
                u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.c_uint64(u8.nbytes),
            )
        )
        if rc != 0:
            raise OSError(-rc, f"nc16_gdp_spec_ring_begin failed (rc={rc})")

    def record_draft_delta(
        self,
        slot_idx: int,
        k_t: np.ndarray,
        v_t: np.ndarray,
        alpha_t: np.ndarray,
        beta_t: np.ndarray,
    ) -> None:
        kf = self._as_f32(k_t)
        vf = self._as_f32(v_t)
        af = self._as_f32(alpha_t)
        bf = self._as_f32(beta_t)
        rc = int(
            self._lib.nc16_gdp_spec_ring_record_delta(
                self._handle,
                ctypes.c_uint32(slot_idx),
                kf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                vf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                af.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                bf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
        )
        if rc != 0:
            raise OSError(-rc, f"nc16_gdp_spec_ring_record_delta failed (rc={rc})")

    def step_and_record(
        self,
        live_state: np.ndarray,
        k_t: np.ndarray,
        v_t: np.ndarray,
        alpha_t: np.ndarray,
        beta_t: np.ndarray,
    ) -> None:
        u8 = self._as_u8_rw(live_state)
        kf = self._as_f32(k_t)
        vf = self._as_f32(v_t)
        af = self._as_f32(alpha_t)
        bf = self._as_f32(beta_t)
        rc = int(
            self._lib.nc16_gdp_spec_ring_step_and_record(
                self._handle,
                u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.c_uint64(u8.nbytes),
                kf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                vf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                af.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                bf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
        )
        if rc != 0:
            raise OSError(-rc, f"nc16_gdp_spec_ring_step_and_record failed (rc={rc})")

    def apply_direct(
        self,
        state_buf: np.ndarray,
        k_t: np.ndarray,
        v_t: np.ndarray,
        alpha_t: np.ndarray,
        beta_t: np.ndarray,
    ) -> None:
        u8 = self._as_u8_rw(state_buf)
        kf = self._as_f32(k_t)
        vf = self._as_f32(v_t)
        af = self._as_f32(alpha_t)
        bf = self._as_f32(beta_t)
        rc = int(
            self._lib.nc16_gdp_spec_ring_apply_direct(
                self._handle,
                u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.c_uint64(u8.nbytes),
                kf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                vf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                af.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                bf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
        )
        if rc != 0:
            raise OSError(-rc, f"nc16_gdp_spec_ring_apply_direct failed (rc={rc})")

    def commit_or_rollback(
        self, live_state: np.ndarray, n_accepted: int, k_drafted: int
    ) -> float:
        u8 = self._as_u8_rw(live_state)
        out_ms = ctypes.c_double(0.0)
        rc = int(
            self._lib.nc16_gdp_spec_ring_commit_or_rollback(
                self._handle,
                u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.c_uint64(u8.nbytes),
                ctypes.c_uint32(n_accepted),
                ctypes.c_uint32(k_drafted),
                ctypes.byref(out_ms),
            )
        )
        if rc != 0:
            raise OSError(-rc, f"nc16_gdp_spec_ring_commit_or_rollback failed (rc={rc})")
        return float(out_ms.value)

    def algebraic_reverse_step(
        self, state_buf: np.ndarray, slot_idx: int
    ) -> float:
        u8 = self._as_u8_rw(state_buf)
        max_amp = ctypes.c_double(0.0)
        rc = int(
            self._lib.nc16_gdp_spec_ring_algebraic_reverse(
                self._handle,
                u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.c_uint64(u8.nbytes),
                ctypes.c_uint32(slot_idx),
                ctypes.byref(max_amp),
            )
        )
        if rc != 0:
            raise OSError(-rc, f"nc16_gdp_spec_ring_algebraic_reverse failed (rc={rc})")
        return float(max_amp.value)

    def stats(self) -> GdpSpecRingStats:
        u64s = [ctypes.c_uint64(0) for _ in range(9)]
        f64s = [ctypes.c_double(0.0) for _ in range(2)]
        self._lib.nc16_gdp_spec_ring_stats(
            self._handle,
            *[ctypes.byref(v) for v in u64s],
            *[ctypes.byref(v) for v in f64s],
        )
        return GdpSpecRingStats(
            spec_steps_begun=int(u64s[0].value),
            draft_tokens_recorded=int(u64s[1].value),
            fast_path_commits=int(u64s[2].value),
            rollbacks=int(u64s[3].value),
            rollback_zero_accept=int(u64s[4].value),
            replay_steps_total=int(u64s[5].value),
            anchor_bytes=int(u64s[6].value),
            delta_ring_bytes=int(u64s[7].value),
            total_ram_bytes=int(u64s[8].value),
            last_rollback_ms=float(f64s[0].value),
            total_rollback_ms=float(f64s[1].value),
        )


class GdpEditRing:
    """Level-2 short-invalidation prompt-edit strided ring on #922 RadixPrefixCache."""

    def __init__(
        self,
        config: Optional[GdpEditRingConfig] = None,
        so_path: Path = SUFFIX_RADIX_SO,
    ):
        self.cfg = config or GdpEditRingConfig()
        self._lib = _bind_gdp_ring_abi(load_suffix_radix_lib(so_path))
        self._handle = self._lib.nc16_gdp_edit_ring_create(
            ctypes.c_uint32(self.cfg.stride_tokens),
            ctypes.c_uint32(self.cfg.ring_slots),
            ctypes.c_uint64(self.cfg.max_ram_bytes),
            ctypes.c_uint64(self.cfg.max_spill_bytes),
            self.cfg.spill_path.encode("utf-8") if self.cfg.spill_path else None,
            ctypes.c_int(1 if self.cfg.spill_use_o_direct else 0),
            ctypes.c_uint32(self.cfg.compression_mode),
            ctypes.c_uint32(self.cfg.eviction_policy),
            ctypes.c_int(1 if self.cfg.verify_crc_on_restore else 0),
            ctypes.c_uint32(self.cfg.codec_threads),
        )
        if not self._handle:
            raise RuntimeError("nc16_gdp_edit_ring_create failed")

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.nc16_gdp_edit_ring_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def __enter__(self) -> "GdpEditRing":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def clear(self) -> None:
        self._lib.nc16_gdp_edit_ring_clear(self._handle)

    def record_checkpoint(
        self,
        token_ids: Sequence[int] | np.ndarray,
        gdp_state: bytes | bytearray | memoryview | np.ndarray,
        dsa_handles: Sequence[DsaPageHandle] = (),
        gdp_precision: int = GDP_PREC_FP32,
        prefill_ms_saved: float = 0.0,
    ) -> int:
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
            self._lib.nc16_gdp_edit_ring_record(
                self._handle,
                toks.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ctypes.c_uint32(toks.size),
                gdp_ptr,
                ctypes.c_uint64(gdp_u8.size),
                ctypes.c_uint32(gdp_precision),
                h_ptr,
                ctypes.c_uint32(n_h),
                ctypes.c_double(prefill_ms_saved),
                ctypes.byref(node_id),
            )
        )
        if rc != 0:
            raise OSError(-rc, f"nc16_gdp_edit_ring_record failed (rc={rc})")
        return int(node_id.value)

    def match_edited_prompt(
        self, new_tokens: Sequence[int] | np.ndarray
    ) -> GdpEditSnap:
        toks = np.ascontiguousarray(new_tokens, dtype=np.int32).ravel()
        if toks.size == 0:
            return GdpEditSnap(found=False)
        nid = ctypes.c_uint64(0)
        snapped = ctypes.c_uint32(0)
        replay = ctypes.c_uint32(0)
        on_ssd = ctypes.c_int(0)
        gdp_b = ctypes.c_uint64(0)
        dsa_n = ctypes.c_uint32(0)
        found = int(
            self._lib.nc16_gdp_edit_ring_match(
                self._handle,
                toks.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ctypes.c_uint32(toks.size),
                ctypes.byref(nid),
                ctypes.byref(snapped),
                ctypes.byref(replay),
                ctypes.byref(on_ssd),
                ctypes.byref(gdp_b),
                ctypes.byref(dsa_n),
            )
        )
        if not found:
            return GdpEditSnap(found=False, replay_tokens=int(toks.size))
        return GdpEditSnap(
            found=True,
            node_id=int(nid.value),
            snapped_tokens=int(snapped.value),
            replay_tokens=int(replay.value),
            from_ssd_spill=(on_ssd.value != 0),
            gdp_bytes=int(gdp_b.value),
            dsa_handle_count=int(dsa_n.value),
        )

    def restore_for_edited_prompt(
        self, new_tokens: Sequence[int] | np.ndarray
    ) -> Tuple[GdpEditSnap, np.ndarray, List[DsaPageHandle]]:
        match = self.match_edited_prompt(new_tokens)
        if not match.found:
            return match, np.empty(0, dtype=np.uint8), []

        toks = np.ascontiguousarray(new_tokens, dtype=np.int32).ravel()
        out_gdp = np.empty(match.gdp_bytes, dtype=np.uint8)
        n_h = match.dsa_handle_count
        h_arr = (DsaPageHandleStruct * n_h)() if n_h > 0 else None
        h_ptr = (
            ctypes.cast(h_arr, ctypes.c_void_p)
            if h_arr is not None
            else ctypes.c_void_p(0)
        )
        snapped = ctypes.c_uint32(0)
        replay = ctypes.c_uint32(0)
        from_ssd = ctypes.c_int(0)
        restore_ms = ctypes.c_double(0.0)
        out_gdp_b = ctypes.c_uint64(0)
        out_dsa_n = ctypes.c_uint32(0)

        gdp_ptr = (
            out_gdp.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
            if out_gdp.size > 0
            else ctypes.POINTER(ctypes.c_uint8)()
        )
        rc = int(
            self._lib.nc16_gdp_edit_ring_restore(
                self._handle,
                toks.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ctypes.c_uint32(toks.size),
                gdp_ptr,
                ctypes.c_uint64(out_gdp.size),
                h_ptr,
                ctypes.c_uint32(n_h),
                ctypes.byref(snapped),
                ctypes.byref(replay),
                ctypes.byref(from_ssd),
                ctypes.byref(restore_ms),
                ctypes.byref(out_gdp_b),
                ctypes.byref(out_dsa_n),
            )
        )
        if rc != 0:
            raise OSError(-rc, f"nc16_gdp_edit_ring_restore failed (rc={rc})")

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
        snap = GdpEditSnap(
            found=True,
            node_id=match.node_id,
            snapped_tokens=int(snapped.value),
            replay_tokens=int(replay.value),
            from_ssd_spill=(from_ssd.value != 0),
            restore_ms=float(restore_ms.value),
            gdp_bytes=int(out_gdp_b.value),
            dsa_handle_count=int(out_dsa_n.value),
        )
        return snap, out_gdp[: int(out_gdp_b.value)], handles

    def force_spill_all(self) -> int:
        return int(self._lib.nc16_gdp_edit_ring_force_spill(self._handle))

    def stats(self) -> GdpEditRingStats:
        u32s = [ctypes.c_uint32(0) for _ in range(2)]
        u64s = [ctypes.c_uint64(0) for _ in range(15)]
        f64 = ctypes.c_double(0.0)
        self._lib.nc16_gdp_edit_ring_stats(
            self._handle,
            *[ctypes.byref(v) for v in u32s],
            *[ctypes.byref(v) for v in u64s],
            ctypes.byref(f64),
        )
        return GdpEditRingStats(
            ring_capacity=int(u32s[0].value),
            live_slots=int(u32s[1].value),
            total_writes=int(u64s[0].value),
            ring_wraps=int(u64s[1].value),
            slot_evictions=int(u64s[2].value),
            edit_snaps=int(u64s[3].value),
            edit_misses=int(u64s[4].value),
            ram_snap_hits=int(u64s[5].value),
            ssd_snap_hits=int(u64s[6].value),
            tokens_saved_total=int(u64s[7].value),
            replay_tokens_total=int(u64s[8].value),
            resident_ram_bytes=int(u64s[9].value),
            peak_ram_bytes=int(u64s[10].value),
            ssd_bytes_used=int(u64s[11].value),
            peak_ssd_bytes=int(u64s[12].value),
            live_kv_pages=int(u64s[13].value),
            crc_errors=int(u64s[14].value),
            last_restore_ms=float(f64.value),
        )
