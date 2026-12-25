"""Stdlib-only ctypes bindings for libnc16_suffix_radix.so.

Wraps the pure-CPU C++20 runtime (no GPU, no NPU, no /dev/kfd, no /dev/accel):
  - RadixPrefixCache: bit-exact content-hashed GDP prefix checkpoints with
    CRC32-verified restore, LRU RAM cap, optional O_DIRECT SSD spill.
  - GdpSpecRing: 0-ULP speculative-decode rollback ring for 32L Gated DeltaNet
    state (anchor snapshot + circular delta ring, forward replay).
  - GdpEditRing: short-invalidation prompt-edit strided ring on top of radix.
  - SuffixTrie: deterministic zero-weight suffix drafting.

All buffers are plain ctypes arrays (no numpy dependency).
"""

from __future__ import annotations

import ctypes
from ctypes import (
    c_double,
    c_int,
    c_int32,
    c_uint32,
    c_uint64,
    c_uint8,
    c_void_p,
    POINTER,
    byref,
)
from pathlib import Path
from typing import Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SO_PATH = REPO_ROOT / "runtime" / "build" / "libnc16_suffix_radix.so"

# GDP state geometry (matches engine/config.py ModelConfig)
GDP_LAYERS = 32
GDP_HEADS = 24
GDP_HH = 3
GDP_KDIM = 128
GDP_VDIM = 64
GDP_CONV_WIDTH = 3
GDP_STATE_BYTES_FP32 = GDP_LAYERS * (
    GDP_HEADS * GDP_HH * GDP_KDIM * GDP_VDIM * 4  # S matrix FP32
    + (4608 + 9216 + 3072) * GDP_CONV_WIDTH * 4   # conv state FP32
)  # ~30.19 MiB FP32
GDP_STATE_BYTES_BF16 = GDP_STATE_BYTES_FP32 // 2  # ~15.09 MiB BF16

PRECISION_FP32 = 1
PRECISION_BF16 = 2

COMPRESS_NONE = 0
COMPRESS_FP32_PLANE = 1
COMPRESS_BF16_PLANE = 2
COMPRESS_AUTO = 3

EVICT_COST_AWARE = 0
EVICT_LRU = 1


class DsaPageHandle(ctypes.Structure):
    """Exact ABI match for nc16::DsaPageHandle (24 bytes, 0 padding)."""

    _fields_ = [
        ("layer_id", c_uint32),
        ("page_index", c_uint32),
        ("ssd_offset", c_uint64),
        ("valid_tokens", c_uint32),
        ("flags", c_uint32),
    ]


_LIB: Optional[ctypes.CDLL] = None


def load_runtime_lib(so_path: Path = DEFAULT_SO_PATH) -> ctypes.CDLL:
    """Load libnc16_suffix_radix.so and bind all C ABI signatures."""
    global _LIB
    if _LIB is not None:
        return _LIB
    if not so_path.exists():
        raise FileNotFoundError(
            f"{so_path} not found; build with: "
            f"cmake -B runtime/build -DNC16_BUILD_LOOM_HAL=OFF -DNC16_BUILD_XDNA_HAL=OFF "
            f"&& ninja -C runtime/build nc16_suffix_radix"
        )
    lib = ctypes.CDLL(str(so_path))
    _bind_abi(lib)
    _LIB = lib
    return lib


def _bind_abi(lib: ctypes.CDLL) -> None:
    """Bind all extern "C" function signatures."""
    u32p = POINTER(c_uint32)
    u64p = POINTER(c_uint64)
    f64p = POINTER(c_double)
    i32p = POINTER(c_int32)
    u8p = POINTER(c_uint8)
    f32p = POINTER(ctypes.c_float)
    voidp = c_void_p

    # --- RadixPrefixCache ---
    lib.nc16_radix_create.restype = voidp
    lib.nc16_radix_create.argtypes = [c_uint32, c_uint64, c_uint32, c_int]
    lib.nc16_radix_create_v2.restype = voidp
    lib.nc16_radix_create_v2.argtypes = [
        c_uint32, c_uint64, c_uint32, c_int, c_uint32, c_uint32,
        ctypes.c_char_p, c_uint64, c_int, c_int,
    ]
    lib.nc16_radix_destroy.restype = None
    lib.nc16_radix_destroy.argtypes = [voidp]
    lib.nc16_radix_clear.restype = None
    lib.nc16_radix_clear.argtypes = [voidp]
    lib.nc16_radix_insert.restype = c_int
    lib.nc16_radix_insert.argtypes = [
        voidp, i32p, c_uint32, u8p, c_uint64, voidp, c_uint32, u64p,
    ]
    lib.nc16_radix_match.restype = c_int
    lib.nc16_radix_match.argtypes = [
        voidp, i32p, c_uint32, u64p, u32p, u64p, u64p, u64p, u32p,
    ]
    lib.nc16_radix_restore.restype = c_int
    lib.nc16_radix_restore.argtypes = [
        voidp, c_uint64, u8p, c_uint64, voidp, c_uint32, u64p, u32p,
    ]
    lib.nc16_radix_pin.restype = c_int
    lib.nc16_radix_pin.argtypes = [voidp, c_uint64, c_int]
    lib.nc16_radix_delete.restype = c_int
    lib.nc16_radix_delete.argtypes = [voidp, c_uint64]
    lib.nc16_radix_live_kv_pages.restype = c_uint64
    lib.nc16_radix_live_kv_pages.argtypes = [voidp]
    lib.nc16_radix_evict_to_budget.restype = c_uint32
    lib.nc16_radix_evict_to_budget.argtypes = [voidp, c_uint64]
    lib.nc16_radix_stats.restype = None
    lib.nc16_radix_stats.argtypes = [
        voidp, u64p, u64p, u64p, u64p, u64p, u64p, u64p, u64p, u64p,
        u64p, u64p, u32p, u32p,
    ]
    lib.nc16_radix_stats_ext.restype = None
    lib.nc16_radix_stats_ext.argtypes = [
        voidp, u64p, u64p, u64p, u64p, u64p, u64p, u32p, u64p, u64p,
        u64p, u64p, u64p, u64p, f64p, f64p, f64p, f64p,
    ]

    # --- GdpSpecRing ---
    lib.nc16_gdp_spec_ring_create.restype = voidp
    lib.nc16_gdp_spec_ring_create.argtypes = [
        c_uint32, c_uint32, c_uint32, c_uint32, c_uint32, c_uint32,
        c_uint32, c_uint32, c_uint32, c_uint32,
    ]
    lib.nc16_gdp_spec_ring_destroy.restype = None
    lib.nc16_gdp_spec_ring_destroy.argtypes = [voidp]
    lib.nc16_gdp_spec_ring_state_bytes.restype = c_uint64
    lib.nc16_gdp_spec_ring_state_bytes.argtypes = [voidp]
    lib.nc16_gdp_spec_ring_delta_bytes.restype = c_uint64
    lib.nc16_gdp_spec_ring_delta_bytes.argtypes = [voidp]
    lib.nc16_gdp_spec_ring_ram_bytes.restype = c_uint64
    lib.nc16_gdp_spec_ring_ram_bytes.argtypes = [voidp]
    lib.nc16_gdp_spec_ring_begin.restype = c_int
    lib.nc16_gdp_spec_ring_begin.argtypes = [voidp, u8p, c_uint64]
    lib.nc16_gdp_spec_ring_record_delta.restype = c_int
    lib.nc16_gdp_spec_ring_record_delta.argtypes = [
        voidp, c_uint32, f32p, f32p, f32p, f32p,
    ]
    lib.nc16_gdp_spec_ring_step_and_record.restype = c_int
    lib.nc16_gdp_spec_ring_step_and_record.argtypes = [
        voidp, u8p, c_uint64, f32p, f32p, f32p, f32p,
    ]
    lib.nc16_gdp_spec_ring_apply_direct.restype = c_int
    lib.nc16_gdp_spec_ring_apply_direct.argtypes = [
        voidp, u8p, c_uint64, f32p, f32p, f32p, f32p,
    ]
    lib.nc16_gdp_spec_ring_commit_or_rollback.restype = c_int
    lib.nc16_gdp_spec_ring_commit_or_rollback.argtypes = [
        voidp, u8p, c_uint64, c_uint32, c_uint32, f64p,
    ]
    lib.nc16_gdp_spec_ring_stats.restype = None
    lib.nc16_gdp_spec_ring_stats.argtypes = [
        voidp, u64p, u64p, u64p, u64p, u64p, u64p, u64p, u64p, u64p,
        f64p, f64p,
    ]

    # --- GdpEditRing ---
    lib.nc16_gdp_edit_ring_create.restype = voidp
    lib.nc16_gdp_edit_ring_create.argtypes = [
        c_uint32, c_uint32, c_uint64, c_uint64, ctypes.c_char_p, c_int,
        c_uint32, c_uint32, c_int, c_uint32,
    ]
    lib.nc16_gdp_edit_ring_destroy.restype = None
    lib.nc16_gdp_edit_ring_destroy.argtypes = [voidp]
    lib.nc16_gdp_edit_ring_clear.restype = None
    lib.nc16_gdp_edit_ring_clear.argtypes = [voidp]
    lib.nc16_gdp_edit_ring_record.restype = c_int
    lib.nc16_gdp_edit_ring_record.argtypes = [
        voidp, i32p, c_uint32, u8p, c_uint64, c_uint32, voidp, c_uint32,
        c_double, u64p,
    ]
    lib.nc16_gdp_edit_ring_match.restype = c_int
    lib.nc16_gdp_edit_ring_match.argtypes = [
        voidp, i32p, c_uint32, u64p, u32p, u32p, POINTER(c_int), u64p, u32p,
    ]
    lib.nc16_gdp_edit_ring_restore.restype = c_int
    lib.nc16_gdp_edit_ring_restore.argtypes = [
        voidp, i32p, c_uint32, u8p, c_uint64, voidp, c_uint32,
        u32p, u32p, POINTER(c_int), f64p, u64p, u32p,
    ]
    lib.nc16_gdp_edit_ring_force_spill.restype = c_uint32
    lib.nc16_gdp_edit_ring_force_spill.argtypes = [voidp]
    lib.nc16_gdp_edit_ring_stats.restype = None
    lib.nc16_gdp_edit_ring_stats.argtypes = [
        voidp, u32p, u32p, u64p, u64p, u64p, u64p, u64p, u64p, u64p,
        u64p, u64p, u64p, u64p, u64p, u64p, u64p, f64p,
    ]


# ---------------------------------------------------------------------------
# RadixPrefixCache wrapper
# ---------------------------------------------------------------------------


class RadixPrefixCache:
    """Bit-exact GDP prefix checkpoint cache (ctypes wrapper)."""

    def __init__(
        self,
        chunk_tokens: int = 512,
        max_ram_bytes: int = 64 * 1024 * 1024,
        max_slots: int = 0,
        verify_crc: bool = True,
        compression_mode: int = COMPRESS_NONE,
        eviction_policy: int = EVICT_LRU,
        spill_path: str = "",
        max_spill_bytes: int = 256 * 1024 * 1024,
        spill_use_o_direct: bool = True,
        so_path: Path = DEFAULT_SO_PATH,
    ) -> None:
        self._lib = load_runtime_lib(so_path)
        spill_bytes = spill_path.encode("utf-8") if spill_path else None
        self._handle = self._lib.nc16_radix_create_v2(
            chunk_tokens,
            max_ram_bytes,
            max_slots,
            1 if verify_crc else 0,
            compression_mode,
            eviction_policy,
            spill_bytes,
            max_spill_bytes,
            1 if spill_use_o_direct else 0,
            0,
        )
        if not self._handle:
            raise RuntimeError("nc16_radix_create_v2 returned NULL")

    def close(self) -> None:
        if self._handle:
            self._lib.nc16_radix_destroy(self._handle)
            self._handle = None

    def __enter__(self) -> "RadixPrefixCache":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def insert(
        self,
        token_ids: Sequence[int],
        gdp_state: bytes,
        dsa_handles: Optional[Sequence[DsaPageHandle]] = None,
    ) -> int:
        """Insert a prefix checkpoint. Returns node_id (0 on failure)."""
        n = len(token_ids)
        ids_arr = (c_int32 * n)(*token_ids)
        state_arr = (c_uint8 * len(gdp_state)).from_buffer_copy(gdp_state)
        out_node = c_uint64(0)
        if dsa_handles:
            dsa_arr = (DsaPageHandle * len(dsa_handles))(*dsa_handles)
            dsa_ptr = ctypes.cast(dsa_arr, c_void_p)
            dsa_count = len(dsa_handles)
        else:
            dsa_ptr = None
            dsa_count = 0
        rc = self._lib.nc16_radix_insert(
            self._handle, ids_arr, n, state_arr, len(gdp_state),
            dsa_ptr, dsa_count, byref(out_node),
        )
        return out_node.value if rc == 0 else 0

    def match(self, token_ids: Sequence[int]) -> dict:
        """Match longest prefix. Returns dict with found/matched_tokens/node_id."""
        n = len(token_ids)
        ids_arr = (c_int32 * n)(*token_ids)
        out_node = c_uint64(0)
        out_matched = c_uint32(0)
        out_hash_lo = c_uint64(0)
        out_hash_hi = c_uint64(0)
        out_gdp_bytes = c_uint64(0)
        out_dsa_count = c_uint32(0)
        rc = self._lib.nc16_radix_match(
            self._handle, ids_arr, n,
            byref(out_node), byref(out_matched),
            byref(out_hash_lo), byref(out_hash_hi),
            byref(out_gdp_bytes), byref(out_dsa_count),
        )
        return {
            "found": rc == 1 and out_matched.value > 0,
            "node_id": out_node.value,
            "matched_tokens": out_matched.value,
            "hash_lo": out_hash_lo.value,
            "hash_hi": out_hash_hi.value,
            "gdp_bytes": out_gdp_bytes.value,
            "dsa_handle_count": out_dsa_count.value,
        }

    def restore(
        self,
        node_id: int,
        gdp_capacity: int,
        max_dsa_handles: int = 0,
    ) -> Tuple[bytes, list[DsaPageHandle]]:
        """Restore checkpoint state. Returns (gdp_state_bytes, dsa_handles)."""
        state_buf = (c_uint8 * gdp_capacity)()
        out_gdp_bytes = c_uint64(0)
        out_dsa_count = c_uint32(0)
        if max_dsa_handles > 0:
            dsa_arr = (DsaPageHandle * max_dsa_handles)()
            dsa_ptr = ctypes.cast(dsa_arr, c_void_p)
        else:
            dsa_arr = None
            dsa_ptr = None
        rc = self._lib.nc16_radix_restore(
            self._handle, node_id, state_buf, gdp_capacity,
            dsa_ptr, max_dsa_handles,
            byref(out_gdp_bytes), byref(out_dsa_count),
        )
        if rc != 0:
            raise RuntimeError(f"nc16_radix_restore failed rc={rc}")
        state = bytes(state_buf[: out_gdp_bytes.value])
        handles: list[DsaPageHandle] = []
        if dsa_arr is not None:
            for i in range(out_dsa_count.value):
                handles.append(dsa_arr[i])
        return state, handles

    def clear(self) -> None:
        self._lib.nc16_radix_clear(self._handle)

    def live_kv_pages(self) -> int:
        return self._lib.nc16_radix_live_kv_pages(self._handle)

    def evict_to_budget(self, target_bytes: int) -> int:
        return self._lib.nc16_radix_evict_to_budget(self._handle, target_bytes)

    def stats(self) -> dict:
        vals = [c_uint64(0) for _ in range(11)]
        cached = c_uint32(0)
        total = c_uint32(0)
        self._lib.nc16_radix_stats(
            self._handle,
            *[byref(v) for v in vals],
            byref(cached), byref(total),
        )
        return {
            "inserts": vals[0].value,
            "dedup_hits": vals[1].value,
            "lookup_calls": vals[2].value,
            "prefix_hits": vals[3].value,
            "prefix_misses": vals[4].value,
            "restores": vals[5].value,
            "evictions": vals[6].value,
            "crc_errors": vals[7].value,
            "tokens_skipped": vals[8].value,
            "resident_bytes": vals[9].value,
            "peak_resident_bytes": vals[10].value,
            "cached_checkpoints": cached.value,
            "total_nodes": total.value,
        }

    def stats_ext(self) -> dict:
        u64_vals = [c_uint64(0) for _ in range(12)]
        spill_ckpts = c_uint32(0)
        f64_vals = [c_double(0.0) for _ in range(4)]
        self._lib.nc16_radix_stats_ext(
            self._handle,
            *[byref(v) for v in u64_vals[:6]],
            byref(spill_ckpts),
            *[byref(v) for v in u64_vals[6:]],
            *[byref(v) for v in f64_vals],
        )
        return {
            "ram_hits": u64_vals[0].value,
            "ssd_spill_hits": u64_vals[1].value,
            "spills_to_ssd": u64_vals[2].value,
            "ssd_restores": u64_vals[3].value,
            "ssd_evictions": u64_vals[4].value,
            "ssd_bytes_used": u64_vals[5].value,
            "spilled_checkpoints": spill_ckpts.value,
            "raw_gdp_resident": u64_vals[6].value,
            "stored_gdp_resident": u64_vals[7].value,
            "edge_splits": u64_vals[8].value,
            "zero_copy_forks": u64_vals[9].value,
            "kv_cow_copies": u64_vals[10].value,
            "kv_pages_freed": u64_vals[11].value,
            "compress_ms": f64_vals[0].value,
            "decompress_ms": f64_vals[1].value,
            "spill_write_ms": f64_vals[2].value,
            "spill_read_ms": f64_vals[3].value,
        }


# ---------------------------------------------------------------------------
# GdpSpecRing wrapper
# ---------------------------------------------------------------------------


class GdpSpecRing:
    """0-ULP speculative-decode rollback ring for 32L GDP state."""

    def __init__(
        self,
        n_layers: int = GDP_LAYERS,
        n_heads: int = GDP_HEADS,
        n_hh: int = GDP_HH,
        k_dim: int = GDP_KDIM,
        v_dim: int = GDP_VDIM,
        conv_width: int = GDP_CONV_WIDTH,
        max_k: int = 16,
        state_precision: int = PRECISION_FP32,
        delta_precision: int = PRECISION_FP32,
        replay_threads: int = 4,
        so_path: Path = DEFAULT_SO_PATH,
    ) -> None:
        self._lib = load_runtime_lib(so_path)
        self._handle = self._lib.nc16_gdp_spec_ring_create(
            n_layers, n_heads, n_hh, k_dim, v_dim, conv_width,
            max_k, state_precision, delta_precision, replay_threads,
        )
        if not self._handle:
            raise RuntimeError("nc16_gdp_spec_ring_create returned NULL")
        self._state_bytes = self._lib.nc16_gdp_spec_ring_state_bytes(self._handle)
        self._delta_bytes = self._lib.nc16_gdp_spec_ring_delta_bytes(self._handle)
        self._ram_bytes = self._lib.nc16_gdp_spec_ring_ram_bytes(self._handle)
        self._n_layers = n_layers
        self._n_heads = n_heads
        self._n_hh = n_hh
        self._k_dim = k_dim
        self._v_dim = v_dim
        self._max_k = max_k

    @property
    def state_bytes(self) -> int:
        return self._state_bytes

    @property
    def delta_slot_bytes(self) -> int:
        return self._delta_bytes

    @property
    def total_ram_bytes(self) -> int:
        return self._ram_bytes

    def close(self) -> None:
        if self._handle:
            self._lib.nc16_gdp_spec_ring_destroy(self._handle)
            self._handle = None

    def __enter__(self) -> "GdpSpecRing":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _make_delta_buffers(self) -> Tuple[ctypes.Array, ctypes.Array, ctypes.Array, ctypes.Array]:
        """Allocate one slot's worth of (k, v, alpha, beta) FP32 buffers."""
        k_elems = self._n_layers * self._n_heads * self._n_hh * self._k_dim
        v_elems = self._n_layers * self._n_heads * self._n_hh * self._v_dim
        a_elems = self._n_layers * self._n_heads
        b_elems = self._n_layers * self._n_heads * self._n_hh
        k_buf = (ctypes.c_float * k_elems)()
        v_buf = (ctypes.c_float * v_elems)()
        a_buf = (ctypes.c_float * a_elems)()
        b_buf = (ctypes.c_float * b_elems)()
        return k_buf, v_buf, a_buf, b_buf

    def begin_spec_step(self, live_state: bytes) -> int:
        """Snapshot live GDP state into the anchor. Returns 0 on success."""
        state_arr = (c_uint8 * len(live_state)).from_buffer_copy(live_state)
        return self._lib.nc16_gdp_spec_ring_begin(
            self._handle, state_arr, len(live_state)
        )

    def record_draft_delta(
        self,
        slot_idx: int,
        k_t: Sequence[float],
        v_t: Sequence[float],
        alpha_t: Sequence[float],
        beta_t: Sequence[float],
    ) -> int:
        """Record one draft token's deltas into ring slot. Returns 0 on success."""
        k_arr = (ctypes.c_float * len(k_t))(*k_t)
        v_arr = (ctypes.c_float * len(v_t))(*v_t)
        a_arr = (ctypes.c_float * len(alpha_t))(*alpha_t)
        b_arr = (ctypes.c_float * len(beta_t))(*beta_t)
        return self._lib.nc16_gdp_spec_ring_record_delta(
            self._handle, slot_idx, k_arr, v_arr, a_arr, b_arr
        )

    def step_and_record(
        self,
        live_state: bytearray,
        k_t: Sequence[float],
        v_t: Sequence[float],
        alpha_t: Sequence[float],
        beta_t: Sequence[float],
    ) -> int:
        """Advance live state by one exact GDP step AND record delta."""
        state_arr = (c_uint8 * len(live_state)).from_buffer(live_state)
        k_arr = (ctypes.c_float * len(k_t))(*k_t)
        v_arr = (ctypes.c_float * len(v_t))(*v_t)
        a_arr = (ctypes.c_float * len(alpha_t))(*alpha_t)
        b_arr = (ctypes.c_float * len(beta_t))(*beta_t)
        return self._lib.nc16_gdp_spec_ring_step_and_record(
            self._handle, state_arr, len(live_state), k_arr, v_arr, a_arr, b_arr
        )

    def apply_step_direct(
        self,
        state_buf: bytearray,
        k_t: Sequence[float],
        v_t: Sequence[float],
        alpha_t: Sequence[float],
        beta_t: Sequence[float],
    ) -> int:
        """Apply one exact GDP step without touching ring state (K=1 reference)."""
        state_arr = (c_uint8 * len(state_buf)).from_buffer(state_buf)
        k_arr = (ctypes.c_float * len(k_t))(*k_t)
        v_arr = (ctypes.c_float * len(v_t))(*v_t)
        a_arr = (ctypes.c_float * len(alpha_t))(*alpha_t)
        b_arr = (ctypes.c_float * len(beta_t))(*beta_t)
        return self._lib.nc16_gdp_spec_ring_apply_direct(
            self._handle, state_arr, len(state_buf), k_arr, v_arr, a_arr, b_arr
        )

    def commit_or_rollback(
        self,
        live_state: bytearray,
        n_accepted: int,
        k_drafted: int,
    ) -> Tuple[int, float]:
        """Commit or roll back after verification. Returns (rc, rollback_ms)."""
        state_arr = (c_uint8 * len(live_state)).from_buffer(live_state)
        out_ms = c_double(0.0)
        rc = self._lib.nc16_gdp_spec_ring_commit_or_rollback(
            self._handle, state_arr, len(live_state),
            n_accepted, k_drafted, byref(out_ms),
        )
        return rc, out_ms.value

    def stats(self) -> dict:
        u64_vals = [c_uint64(0) for _ in range(9)]
        f64_vals = [c_double(0.0) for _ in range(2)]
        self._lib.nc16_gdp_spec_ring_stats(
            self._handle,
            *[byref(v) for v in u64_vals],
            *[byref(v) for v in f64_vals],
        )
        return {
            "spec_steps_begun": u64_vals[0].value,
            "draft_tokens_recorded": u64_vals[1].value,
            "fast_path_commits": u64_vals[2].value,
            "rollbacks": u64_vals[3].value,
            "rollback_zero_accept": u64_vals[4].value,
            "replay_steps_total": u64_vals[5].value,
            "anchor_bytes": u64_vals[6].value,
            "delta_ring_bytes": u64_vals[7].value,
            "total_ram_bytes": u64_vals[8].value,
            "last_rollback_ms": f64_vals[0].value,
            "total_rollback_ms": f64_vals[1].value,
        }


# ---------------------------------------------------------------------------
# GdpEditRing wrapper
# ---------------------------------------------------------------------------


class GdpEditRing:
    """Short-invalidation prompt-edit strided ring (L2 on RadixPrefixCache)."""

    def __init__(
        self,
        stride_tokens: int = 64,
        ring_slots: int = 16,
        max_ram_bytes: int = 32 * 1024 * 1024,
        max_spill_bytes: int = 256 * 1024 * 1024,
        spill_path: str = "",
        spill_use_o_direct: bool = True,
        compression_mode: int = COMPRESS_AUTO,
        eviction_policy: int = EVICT_LRU,
        verify_crc: bool = True,
        codec_threads: int = 4,
        so_path: Path = DEFAULT_SO_PATH,
    ) -> None:
        self._lib = load_runtime_lib(so_path)
        spill_bytes = spill_path.encode("utf-8") if spill_path else None
        self._handle = self._lib.nc16_gdp_edit_ring_create(
            stride_tokens, ring_slots, max_ram_bytes, max_spill_bytes,
            spill_bytes, 1 if spill_use_o_direct else 0,
            compression_mode, eviction_policy,
            1 if verify_crc else 0, codec_threads,
        )
        if not self._handle:
            raise RuntimeError("nc16_gdp_edit_ring_create returned NULL")

    def close(self) -> None:
        if self._handle:
            self._lib.nc16_gdp_edit_ring_destroy(self._handle)
            self._handle = None

    def __enter__(self) -> "GdpEditRing":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def clear(self) -> None:
        self._lib.nc16_gdp_edit_ring_clear(self._handle)

    def record_checkpoint(
        self,
        token_ids: Sequence[int],
        gdp_state: bytes,
        gdp_precision: int = PRECISION_FP32,
        prefill_ms_saved: float = 0.0,
    ) -> int:
        """Record a strided checkpoint. Returns node_id (0 on failure)."""
        n = len(token_ids)
        ids_arr = (c_int32 * n)(*token_ids)
        state_arr = (c_uint8 * len(gdp_state)).from_buffer_copy(gdp_state)
        out_node = c_uint64(0)
        rc = self._lib.nc16_gdp_edit_ring_record(
            self._handle, ids_arr, n, state_arr, len(gdp_state),
            gdp_precision, None, 0, prefill_ms_saved, byref(out_node),
        )
        return out_node.value if rc == 0 else 0

    def match_edited_prompt(self, token_ids: Sequence[int]) -> dict:
        """Match deepest strided checkpoint before edit. Returns match info."""
        n = len(token_ids)
        ids_arr = (c_int32 * n)(*token_ids)
        out_node = c_uint64(0)
        out_snapped = c_uint32(0)
        out_replay = c_uint32(0)
        out_on_ssd = c_int(0)
        out_gdp_bytes = c_uint64(0)
        out_dsa_count = c_uint32(0)
        rc = self._lib.nc16_gdp_edit_ring_match(
            self._handle, ids_arr, n,
            byref(out_node), byref(out_snapped), byref(out_replay),
            byref(out_on_ssd), byref(out_gdp_bytes), byref(out_dsa_count),
        )
        return {
            "found": rc == 1 and out_snapped.value > 0,
            "node_id": out_node.value,
            "snapped_tokens": out_snapped.value,
            "replay_tokens": out_replay.value,
            "from_ssd_spill": bool(out_on_ssd.value),
            "gdp_bytes": out_gdp_bytes.value,
            "dsa_handle_count": out_dsa_count.value,
        }

    def force_spill_all(self) -> int:
        return self._lib.nc16_gdp_edit_ring_force_spill(self._handle)

    def stats(self) -> dict:
        u32_vals = [c_uint32(0) for _ in range(2)]
        u64_vals = [c_uint64(0) for _ in range(15)]
        last_ms = c_double(0.0)
        self._lib.nc16_gdp_edit_ring_stats(
            self._handle,
            byref(u32_vals[0]), byref(u32_vals[1]),
            *[byref(v) for v in u64_vals],
            byref(last_ms),
        )
        return {
            "ring_capacity": u32_vals[0].value,
            "live_slots": u32_vals[1].value,
            "total_writes": u64_vals[0].value,
            "ring_wraps": u64_vals[1].value,
            "slot_evictions": u64_vals[2].value,
            "edit_snaps": u64_vals[3].value,
            "edit_misses": u64_vals[4].value,
            "ram_snap_hits": u64_vals[5].value,
            "ssd_snap_hits": u64_vals[6].value,
            "tokens_saved_total": u64_vals[7].value,
            "replay_tokens_total": u64_vals[8].value,
            "resident_ram_bytes": u64_vals[9].value,
            "peak_ram_bytes": u64_vals[10].value,
            "ssd_bytes_used": u64_vals[11].value,
            "peak_ssd_bytes": u64_vals[12].value,
            "live_kv_pages": u64_vals[13].value,
            "crc_errors": u64_vals[14].value,
            "last_restore_ms": last_ms.value,
        }
