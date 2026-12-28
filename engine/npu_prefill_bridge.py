"""FD-isolated pure-NPU prefill -> GPU v6 decode bridge for NemoChonkEngine.

Architectural redline (strict): NEVER open /dev/kfd and /dev/accel/accel0 in the
SAME OS process. The NPU prefill -> GPU decode handoff therefore runs the pure
solo NPU prefill in an ISOLATED child process:

  parent (GPU v6 decode engine)
    -> creates a zero-copy shared buffer (memfd)
    -> spawns the pure-NPU prefill child (subprocess, pass_fds=(memfd,))
  child (pure NPU prefill)
    -> opens /dev/accel/accel0, runs 100% solo NPU prefill (0% GPU)
    -> writes exact 8-layer DSA FP8 KV pages + 32-layer GDP FP32 recurrent
       state + final 3-stream hidden + prompt position + last-token logits
       into the shared memfd
    -> closes /dev/accel/accel0 and exits (releasing the NPU)
  parent
    -> wait()s for the child (NPU fd definitively released)
    -> reads + CRC-validates the shared buffer (bit-exact)
    -> imports KV + GDP state into the GPU decode buffers
    -> only NOW opens /dev/kfd and starts K=1 / tlwu decode at token prompt_len

This module is a transport + isolation layer only. It is deliberately CPU-only
and device-free at import time: the caller (NemoChonkEngine / the NPU child)
packs the engine state; this module computes the layout, serializes /
deserializes the handoff buffer bit-exactly, enforces the FD-isolation guard,
and orchestrates the isolated subprocess. No /dev/kfd, /dev/dri/render* or
/dev/accel/accel0 is ever opened by this module itself.
"""

from __future__ import annotations

import ctypes
import mmap
import os
import struct
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Handoff buffer wire layout (bit-exact, little-endian, 256 B header).
# ---------------------------------------------------------------------------
HANDOFF_MAGIC = b"NCHAND01"
HANDOFF_VERSION = 1
HANDOFF_HEADER_BYTES = 256

# Device nodes whose coexistence in one process is forbidden.
DEVICE_KFD = "/dev/kfd"
DEVICE_ACCEL = "/dev/accel/accel0"
DEVICE_DRI_PREFIX = "/dev/dri/"


class HandoffHeader(ctypes.Structure):
    """256-byte handoff header. All offsets are relative to the buffer start."""

    _fields_ = [
        ("magic", ctypes.c_char * 8),          # HANDOFF_MAGIC
        ("version", ctypes.c_uint32),          # HANDOFF_VERSION
        ("header_bytes", ctypes.c_uint32),     # HANDOFF_HEADER_BYTES
        ("n_gdp_layers", ctypes.c_uint32),
        ("n_dsa_layers", ctypes.c_uint32),
        ("dim", ctypes.c_uint32),              # hidden dim (3072)
        ("prompt_len", ctypes.c_uint32),       # seq position decode starts at
        ("n_kv_tokens", ctypes.c_uint32),      # populated DSA KV tokens
        ("vocab_size", ctypes.c_uint32),       # logits width (0 = no logits)
        ("flags", ctypes.c_uint32),            # bit0 = has_logits
        ("streams_off", ctypes.c_uint64),
        ("streams_bytes", ctypes.c_uint64),
        ("gdp_off", ctypes.c_uint64),
        ("gdp_bytes", ctypes.c_uint64),
        ("dsa_kv_off", ctypes.c_uint64),
        ("dsa_kv_bytes", ctypes.c_uint64),
        ("logits_off", ctypes.c_uint64),
        ("logits_bytes", ctypes.c_uint64),
        ("total_bytes", ctypes.c_uint64),
        ("payload_crc32", ctypes.c_uint32),    # zlib.crc32 of payload region
        ("ckpt_pos", ctypes.c_uint32),         # exact 128-tok boundary checkpoint pos (0 = none)
        ("ckpt_gdp_off", ctypes.c_uint64),     # offset of optional ckpt 32L FP32 GDP state
        ("ckpt_gdp_bytes", ctypes.c_uint64),   # bytes of optional ckpt 32L FP32 GDP state
        ("npu_dispatches", ctypes.c_uint64),   # live NPU dispatch count reported by child
        ("tlwu_taps_off", ctypes.c_uint64),    # offset of optional [N, 5, dim] BF16 TLWU prompt tail taps
        ("tlwu_taps_bytes", ctypes.c_uint64),  # byte size of optional TLWU prompt tail taps
        ("tlwu_taps_tokens", ctypes.c_uint32), # number of tail prompt tokens captured (<= 64)
        ("reserved", ctypes.c_uint32 * 21),    # pad to 256 B
    ]


assert ctypes.sizeof(HandoffHeader) == HANDOFF_HEADER_BYTES, (
    f"HandoffHeader must be 256 B, got {ctypes.sizeof(HandoffHeader)}"
)

HANDOFF_FLAG_HAS_LOGITS = 0x1
HANDOFF_FLAG_HAS_CKPT_GDP = 0x2
HANDOFF_FLAG_HAS_TLWU_TAPS = 0x4

# GDP per-layer FP32 element counts (must match engine/warm_prefill.py +
# NemoChonkEngine.serialize_gdp_state_fp32_bytes exactly).
GDP_S_ELEMS = 24 * 128 * 64        # 196,608
GDP_CV_ELEMS = 24 * 3 * 64 * 3     # 13,824
GDP_CK_ELEMS = 24 * 3 * 128 * 3    # 27,648
GDP_CQ_ELEMS = 24 * 128 * 3        # 9,216
GDP_LAYER_ELEMS = GDP_S_ELEMS + GDP_CV_ELEMS + GDP_CK_ELEMS + GDP_CQ_ELEMS  # 247,296

# DSA KV: 512 B per token per layer (256 FP8 K + 256 FP8 V), matching
# ModelConfig.dsa_kv_bytes_per_tok_per_layer and _fp8_e4m3_pack_kv.
DSA_KV_BYTES_PER_TOK_PER_LAYER = 512


def _align_up(x: int, a: int) -> int:
    return (x + a - 1) & ~(a - 1)


@dataclass(frozen=True)
class HandoffLayout:
    """Computed byte layout of one handoff buffer."""

    n_gdp_layers: int
    n_dsa_layers: int
    dim: int
    n_kv_tokens: int
    vocab_size: int
    has_logits: bool
    streams_off: int
    streams_bytes: int
    gdp_off: int
    gdp_bytes: int
    dsa_kv_off: int
    dsa_kv_bytes: int
    logits_off: int
    logits_bytes: int
    total_bytes: int
    ckpt_gdp_off: int = 0
    ckpt_gdp_bytes: int = 0
    has_ckpt_gdp: bool = False
    tlwu_taps_off: int = 0
    tlwu_taps_bytes: int = 0
    tlwu_taps_tokens: int = 0
    has_tlwu_taps: bool = False


def compute_handoff_layout(
    n_gdp_layers: int = 32,
    n_dsa_layers: int = 8,
    dim: int = 3072,
    n_kv_tokens: int = 0,
    vocab_size: int = 0,
    has_logits: bool = False,
    has_ckpt_gdp: bool = False,
    tlwu_taps_tokens: int = 0,
) -> HandoffLayout:
    """Computes the exact byte layout. All sections 256 B aligned; total 4 KiB aligned."""
    streams_bytes = 3 * dim * 4  # [3, dim] FP32
    gdp_bytes = n_gdp_layers * GDP_LAYER_ELEMS * 4  # FP32
    dsa_kv_bytes = n_dsa_layers * n_kv_tokens * DSA_KV_BYTES_PER_TOK_PER_LAYER
    logits_bytes = (vocab_size * 4) if (has_logits and vocab_size > 0) else 0
    ckpt_gdp_bytes = gdp_bytes if has_ckpt_gdp else 0
    n_taps = max(0, int(tlwu_taps_tokens))
    tlwu_taps_bytes = (n_taps * 5 * dim * 2) if n_taps > 0 else 0

    off = HANDOFF_HEADER_BYTES
    streams_off = off
    off = _align_up(streams_off + streams_bytes, 256)
    gdp_off = off
    off = _align_up(gdp_off + gdp_bytes, 256)
    dsa_kv_off = off
    off = _align_up(dsa_kv_off + dsa_kv_bytes, 256)
    logits_off = off
    off = _align_up(logits_off + logits_bytes, 256)
    ckpt_gdp_off = off if has_ckpt_gdp else 0
    if has_ckpt_gdp:
        off = _align_up(ckpt_gdp_off + ckpt_gdp_bytes, 256)
    tlwu_taps_off = off if tlwu_taps_bytes > 0 else 0
    if tlwu_taps_bytes > 0:
        off = _align_up(tlwu_taps_off + tlwu_taps_bytes, 256)
    total_bytes = max(HANDOFF_HEADER_BYTES, _align_up(off, 4096))

    return HandoffLayout(
        n_gdp_layers=n_gdp_layers,
        n_dsa_layers=n_dsa_layers,
        dim=dim,
        n_kv_tokens=n_kv_tokens,
        vocab_size=vocab_size,
        has_logits=bool(has_logits and logits_bytes > 0),
        streams_off=streams_off,
        streams_bytes=streams_bytes,
        gdp_off=gdp_off,
        gdp_bytes=gdp_bytes,
        dsa_kv_off=dsa_kv_off,
        dsa_kv_bytes=dsa_kv_bytes,
        logits_off=logits_off,
        logits_bytes=logits_bytes,
        total_bytes=total_bytes,
        ckpt_gdp_off=ckpt_gdp_off,
        ckpt_gdp_bytes=ckpt_gdp_bytes,
        has_ckpt_gdp=bool(has_ckpt_gdp and ckpt_gdp_bytes > 0),
        tlwu_taps_off=tlwu_taps_off,
        tlwu_taps_bytes=tlwu_taps_bytes,
        tlwu_taps_tokens=n_taps,
        has_tlwu_taps=bool(tlwu_taps_bytes > 0),
    )


@dataclass
class HandoffState:
    """Deserialized handoff state (bit-exact mirror of what the NPU child wrote)."""

    prompt_len: int
    n_kv_tokens: int
    streams: np.ndarray          # [3, dim] FP32
    gdp_state_f32: np.ndarray    # [n_gdp_layers * GDP_LAYER_ELEMS] FP32 (flat, exact)
    dsa_kv_fp8: np.ndarray       # [n_dsa_layers, n_kv_tokens, 512] uint8
    logits: Optional[np.ndarray]  # [vocab_size] FP32 or None
    layout: HandoffLayout
    payload_crc32: int
    ckpt_pos: int = 0
    ckpt_gdp_f32: Optional[np.ndarray] = None
    npu_dispatches: int = 0
    tlwu_taps_bf16: Optional[np.ndarray] = None  # [n_tap_toks, 5, dim] uint16


def _crc32(data: bytes) -> int:
    return zlib_crc32(data)


def zlib_crc32(data: bytes) -> int:
    import zlib

    return zlib.crc32(data) & 0xFFFFFFFF


def serialize_handoff(
    streams_f32: np.ndarray,
    gdp_state_f32: np.ndarray,
    dsa_kv_fp8: np.ndarray,
    prompt_len: int,
    logits_f32: Optional[np.ndarray] = None,
    n_gdp_layers: int = 32,
    n_dsa_layers: int = 8,
    dim: int = 3072,
    ckpt_pos: int = 0,
    ckpt_gdp_f32: Optional[np.ndarray] = None,
    npu_dispatches: int = 0,
    tlwu_taps_bf16: Optional[np.ndarray] = None,
) -> bytes:
    """Serializes one handoff buffer bit-exactly.

    streams_f32: [3, dim] FP32 final hidden streams.
    gdp_state_f32: flat FP32 array of n_gdp_layers * GDP_LAYER_ELEMS elements
        (per-layer S, cv, ck, cq concatenated, matching serialize_gdp_state_fp32_bytes).
    dsa_kv_fp8: [n_dsa_layers, n_kv_tokens, 512] uint8 FP8-packed KV pages.
    prompt_len: sequence position the GPU decode starts at.
    logits_f32: optional [vocab_size] FP32 last-token logits.
    ckpt_pos / ckpt_gdp_f32: optional exact 128-token boundary GDP snapshot.
    """
    streams = np.ascontiguousarray(streams_f32, dtype=np.float32)
    assert streams.shape == (3, dim), f"streams shape {streams.shape} != (3, {dim})"
    gdp = np.ascontiguousarray(gdp_state_f32, dtype=np.float32).ravel()
    expected_gdp = n_gdp_layers * GDP_LAYER_ELEMS
    assert gdp.size == expected_gdp, f"gdp elems {gdp.size} != {expected_gdp}"
    kv = np.ascontiguousarray(dsa_kv_fp8, dtype=np.uint8)
    assert kv.ndim == 3 and kv.shape[0] == n_dsa_layers and kv.shape[2] == DSA_KV_BYTES_PER_TOK_PER_LAYER, (
        f"dsa_kv shape {kv.shape} invalid"
    )
    n_kv_tokens = int(kv.shape[1])
    has_logits = logits_f32 is not None
    vocab_size = int(logits_f32.shape[0]) if has_logits else 0
    has_ckpt = ckpt_gdp_f32 is not None and int(ckpt_pos) > 0
    taps_arr = None
    n_tap_tokens = 0
    if tlwu_taps_bf16 is not None:
        taps_arr = np.ascontiguousarray(tlwu_taps_bf16, dtype=np.uint16)
        assert taps_arr.ndim == 3 and taps_arr.shape[1] == 5 and taps_arr.shape[2] == dim, (
            f"tlwu_taps_bf16 shape {taps_arr.shape} != (N, 5, {dim})"
        )
        n_tap_tokens = int(taps_arr.shape[0])

    layout = compute_handoff_layout(
        n_gdp_layers=n_gdp_layers,
        n_dsa_layers=n_dsa_layers,
        dim=dim,
        n_kv_tokens=n_kv_tokens,
        vocab_size=vocab_size,
        has_logits=has_logits,
        has_ckpt_gdp=has_ckpt,
        tlwu_taps_tokens=n_tap_tokens,
    )

    buf = bytearray(layout.total_bytes)

    # Payload sections.
    buf[layout.streams_off : layout.streams_off + layout.streams_bytes] = streams.tobytes()
    buf[layout.gdp_off : layout.gdp_off + layout.gdp_bytes] = gdp.tobytes()
    if layout.dsa_kv_bytes > 0:
        buf[layout.dsa_kv_off : layout.dsa_kv_off + layout.dsa_kv_bytes] = kv.tobytes()
    if layout.has_logits:
        logits = np.ascontiguousarray(logits_f32, dtype=np.float32)
        buf[layout.logits_off : layout.logits_off + layout.logits_bytes] = logits.tobytes()
    if layout.has_ckpt_gdp:
        cg = np.ascontiguousarray(ckpt_gdp_f32, dtype=np.float32).ravel()
        assert cg.size == expected_gdp, f"ckpt_gdp elems {cg.size} != {expected_gdp}"
        buf[layout.ckpt_gdp_off : layout.ckpt_gdp_off + layout.ckpt_gdp_bytes] = cg.tobytes()
    if layout.has_tlwu_taps and taps_arr is not None:
        buf[layout.tlwu_taps_off : layout.tlwu_taps_off + layout.tlwu_taps_bytes] = taps_arr.tobytes()

    # CRC over the whole payload region (everything after the header).
    payload = memoryview(buf)[HANDOFF_HEADER_BYTES : layout.total_bytes]
    crc = zlib_crc32(payload)

    # Header.
    hdr = HandoffHeader()
    hdr.magic = HANDOFF_MAGIC
    hdr.version = HANDOFF_VERSION
    hdr.header_bytes = HANDOFF_HEADER_BYTES
    hdr.n_gdp_layers = n_gdp_layers
    hdr.n_dsa_layers = n_dsa_layers
    hdr.dim = dim
    hdr.prompt_len = int(prompt_len)
    hdr.n_kv_tokens = n_kv_tokens
    hdr.vocab_size = vocab_size
    flags = HANDOFF_FLAG_HAS_LOGITS if layout.has_logits else 0
    if layout.has_ckpt_gdp:
        flags |= HANDOFF_FLAG_HAS_CKPT_GDP
    if layout.has_tlwu_taps:
        flags |= HANDOFF_FLAG_HAS_TLWU_TAPS
    hdr.flags = flags
    hdr.streams_off = layout.streams_off
    hdr.streams_bytes = layout.streams_bytes
    hdr.gdp_off = layout.gdp_off
    hdr.gdp_bytes = layout.gdp_bytes
    hdr.dsa_kv_off = layout.dsa_kv_off
    hdr.dsa_kv_bytes = layout.dsa_kv_bytes
    hdr.logits_off = layout.logits_off
    hdr.logits_bytes = layout.logits_bytes
    hdr.total_bytes = layout.total_bytes
    hdr.payload_crc32 = crc
    hdr.ckpt_pos = int(ckpt_pos) if layout.has_ckpt_gdp else 0
    hdr.ckpt_gdp_off = layout.ckpt_gdp_off
    hdr.ckpt_gdp_bytes = layout.ckpt_gdp_bytes
    hdr.npu_dispatches = int(npu_dispatches)
    hdr.tlwu_taps_off = layout.tlwu_taps_off
    hdr.tlwu_taps_bytes = layout.tlwu_taps_bytes
    hdr.tlwu_taps_tokens = layout.tlwu_taps_tokens
    buf[0:HANDOFF_HEADER_BYTES] = bytes(hdr)
    return bytes(buf)


def deserialize_handoff(buf) -> HandoffState:
    """Deserializes a handoff buffer, validating magic + CRC. Bit-exact inverse
    of serialize_handoff.

    Zero-copy: accepts bytes / bytearray / memoryview / mmap and returns NumPy
    views into the same buffer (no payload copy, no per-section .copy()).
    Callers that need ownership must copy explicitly."""
    if isinstance(buf, memoryview):
        mv = buf
    else:
        mv = memoryview(buf)
    if mv.ndim != 1 or mv.format != "B":
        mv = mv.cast("B")
    if len(mv) < HANDOFF_HEADER_BYTES:
        raise ValueError(f"handoff buffer too small: {len(mv)}")
    hdr = HandoffHeader.from_buffer_copy(mv[0:HANDOFF_HEADER_BYTES])
    if bytes(hdr.magic) != HANDOFF_MAGIC:
        raise ValueError(f"bad handoff magic: {bytes(hdr.magic)!r}")
    if hdr.version != HANDOFF_VERSION:
        raise ValueError(f"unsupported handoff version: {hdr.version}")
    if hdr.header_bytes != HANDOFF_HEADER_BYTES:
        raise ValueError(f"bad header_bytes: {hdr.header_bytes}")
    total = int(hdr.total_bytes)
    if total > len(mv):
        raise ValueError(f"handoff total_bytes {total} > buffer {len(mv)}")

    payload = mv[HANDOFF_HEADER_BYTES:total]
    crc = zlib_crc32(payload)
    if crc != int(hdr.payload_crc32):
        raise ValueError(f"handoff CRC mismatch: {crc:#x} != {hdr.payload_crc32:#x}")

    layout = compute_handoff_layout(
        n_gdp_layers=int(hdr.n_gdp_layers),
        n_dsa_layers=int(hdr.n_dsa_layers),
        dim=int(hdr.dim),
        n_kv_tokens=int(hdr.n_kv_tokens),
        vocab_size=int(hdr.vocab_size),
        has_logits=bool(hdr.flags & HANDOFF_FLAG_HAS_LOGITS),
        has_ckpt_gdp=bool(hdr.flags & HANDOFF_FLAG_HAS_CKPT_GDP),
        tlwu_taps_tokens=(
            int(hdr.tlwu_taps_tokens)
            if (hdr.flags & HANDOFF_FLAG_HAS_TLWU_TAPS)
            else 0
        ),
    )
    if layout.total_bytes != total:
        raise ValueError(f"layout total {layout.total_bytes} != header {total}")

    streams = np.frombuffer(mv, dtype=np.float32, count=3 * int(hdr.dim),
                            offset=layout.streams_off).reshape(3, int(hdr.dim))
    gdp = np.frombuffer(mv, dtype=np.float32,
                        count=int(hdr.n_gdp_layers) * GDP_LAYER_ELEMS,
                        offset=layout.gdp_off)
    n_kv = int(hdr.n_kv_tokens)
    if layout.dsa_kv_bytes > 0:
        kv = np.frombuffer(mv, dtype=np.uint8, count=layout.dsa_kv_bytes,
                           offset=layout.dsa_kv_off).reshape(
                               int(hdr.n_dsa_layers), n_kv, DSA_KV_BYTES_PER_TOK_PER_LAYER
                           )
    else:
        kv = np.zeros((int(hdr.n_dsa_layers), 0, DSA_KV_BYTES_PER_TOK_PER_LAYER), dtype=np.uint8)
    logits = None
    if layout.has_logits:
        logits = np.frombuffer(mv, dtype=np.float32, count=int(hdr.vocab_size),
                               offset=layout.logits_off)
    ckpt_gdp = None
    if layout.has_ckpt_gdp:
        ckpt_gdp = np.frombuffer(mv, dtype=np.float32,
                                 count=int(hdr.n_gdp_layers) * GDP_LAYER_ELEMS,
                                 offset=layout.ckpt_gdp_off)
    tlwu_taps = None
    if layout.has_tlwu_taps and layout.tlwu_taps_tokens > 0:
        tlwu_taps = np.frombuffer(
            mv,
            dtype=np.uint16,
            count=layout.tlwu_taps_tokens * 5 * int(hdr.dim),
            offset=layout.tlwu_taps_off,
        ).reshape(layout.tlwu_taps_tokens, 5, int(hdr.dim))

    return HandoffState(
        prompt_len=int(hdr.prompt_len),
        n_kv_tokens=n_kv,
        streams=streams,
        gdp_state_f32=gdp,
        dsa_kv_fp8=kv,
        logits=logits,
        layout=layout,
        payload_crc32=crc,
        ckpt_pos=int(hdr.ckpt_pos) if layout.has_ckpt_gdp else 0,
        ckpt_gdp_f32=ckpt_gdp,
        npu_dispatches=int(hdr.npu_dispatches),
        tlwu_taps_bf16=tlwu_taps,
    )


# ---------------------------------------------------------------------------
# FD-isolation guard: prove /dev/kfd and /dev/accel/accel0 never coexist in
# one OS process. CPU-only; reads /proc/<pid>/fd symlinks.
# ---------------------------------------------------------------------------

def scan_device_fds(pid: Optional[int] = None) -> Dict[str, List[str]]:
    """Returns {"kfd": [...], "accel": [...], "dri": [...]} device fds for pid
    (default: self). Purely observational; opens nothing."""
    pid = os.getpid() if pid is None else int(pid)
    out: Dict[str, List[str]] = {"kfd": [], "accel": [], "dri": []}
    fd_dir = f"/proc/{pid}/fd"
    try:
        fds = os.listdir(fd_dir)
    except OSError:
        return out
    for fd in fds:
        try:
            tgt = os.readlink(os.path.join(fd_dir, fd))
        except OSError:
            continue
        if tgt == DEVICE_KFD or tgt.startswith(DEVICE_KFD):
            out["kfd"].append(tgt)
        elif tgt == DEVICE_ACCEL or tgt.startswith("/dev/accel/"):
            out["accel"].append(tgt)
        elif tgt.startswith(DEVICE_DRI_PREFIX):
            out["dri"].append(tgt)
    return out


def fd_isolation_violation(pid: Optional[int] = None) -> Optional[str]:
    """Returns a description of the redline violation, or None when clean.

    Redline: /dev/kfd (GPU) and /dev/accel/accel0 (NPU) must NEVER be open in
    the same OS process at the same time."""
    fds = scan_device_fds(pid)
    if fds["kfd"] and fds["accel"]:
        return (
            f"FD-ISOLATION REDLINE VIOLATED in pid {pid or os.getpid()}: "
            f"kfd={fds['kfd']} accel={fds['accel']} coexist in one process"
        )
    return None


def assert_fd_isolated(pid: Optional[int] = None) -> None:
    """Raises RuntimeError when the FD-isolation redline is violated."""
    v = fd_isolation_violation(pid)
    if v is not None:
        raise RuntimeError(v)


# ---------------------------------------------------------------------------
# prefill_backend resolution: auto | npu | gpu.
# ---------------------------------------------------------------------------
PREFILL_BACKENDS = ("auto", "npu", "gpu")


def resolve_prefill_backend(
    backend: str,
    npu_available: bool,
    gpu_available: bool = True,
) -> str:
    """Resolves auto|npu|gpu to a concrete "npu" or "gpu".

    auto -> "npu" when an NPU is available (pure solo NPU prefill preferred,
    user-vetoed GPU+NPU split), else "gpu". Explicit npu/gpu is honored when
    the device is available, else raises."""
    if backend not in PREFILL_BACKENDS:
        raise ValueError(f"invalid prefill_backend {backend!r} (want auto|npu|gpu)")
    if backend == "npu":
        if not npu_available:
            raise RuntimeError("prefill_backend=npu but no NPU (/dev/accel/accel0) available")
        return "npu"
    if backend == "gpu":
        if not gpu_available:
            raise RuntimeError("prefill_backend=gpu but no GPU available")
        return "gpu"
    # auto
    return "npu" if npu_available else "gpu"


# ---------------------------------------------------------------------------
# FD-isolated subprocess orchestration (memfd zero-copy shared buffer).
# ---------------------------------------------------------------------------

@dataclass
class IsolatedPrefillResult:
    """Outcome of one FD-isolated NPU prefill handoff."""

    state: HandoffState
    child_pid: int
    child_exit_code: int
    wall_sec: float
    parent_accel_fds_during: List[str] = field(default_factory=list)
    parent_kfd_fds_after: List[str] = field(default_factory=list)
    isolation_clean: bool = True


class FdIsolatedNpuPrefill:
    """Orchestrates the pure-NPU prefill child -> GPU decode parent handoff
    over a zero-copy memfd, with the FD-isolation redline enforced.

    The parent NEVER opens /dev/accel/accel0. The child NEVER opens /dev/kfd.
    The parent only considers opening /dev/kfd after wait() confirms the child
    (and thus its /dev/accel/accel0 fd) has exited.
    """

    def __init__(self, timeout_sec: float = 600.0):
        self.timeout_sec = float(timeout_sec)

    def _create_shared_buffer(self, total_bytes: int) -> int:
        """Creates an inheritable memfd sized to total_bytes. Returns the fd."""
        fd = os.memfd_create("nc16_prefill_handoff", flags=0)  # no CLOEXEC: child inherits
        os.ftruncate(fd, total_bytes)
        return fd

    def run_isolated(
        self,
        total_bytes: int,
        child_argv: Sequence[str],
        env_extra: Optional[Dict[str, str]] = None,
        on_parent_before_wait: Optional[Callable[[], None]] = None,
        req_bytes: Optional[bytes] = None,
    ) -> IsolatedPrefillResult:
        """Spawns the NPU child, passing the memfd; waits for exit; reads back.

        child_argv: the child command. The memfd number is appended as the last
        argument and also exported as NC16_HANDOFF_FD. The child must write a
        valid serialized handoff (serialize_handoff) into the memfd, then exit.
        req_bytes: optional input payload passed to the child via a second
        memfd exported as NC16_PREFILL_REQ_FD (avoids argv length limits on
        multi-thousand-token prompts and warm-prefix init states).
        on_parent_before_wait: optional hook run in the parent after spawn
        (used by tests to assert the parent holds no accel fd while child runs).
        """
        assert_fd_isolated()  # parent must be clean before spawning
        fd = self._create_shared_buffer(total_bytes)
        req_fd: Optional[int] = None
        pass_fds_list = [fd]
        env = dict(os.environ)
        env["NC16_HANDOFF_FD"] = str(fd)
        env["HIP_VISIBLE_DEVICES"] = ""
        env["ROCR_VISIBLE_DEVICES"] = ""
        if req_bytes is not None:
            req_fd = os.memfd_create("nc16_prefill_req", flags=0)
            os.ftruncate(req_fd, len(req_bytes))
            os.pwrite(req_fd, req_bytes, 0)
            os.lseek(req_fd, 0, os.SEEK_SET)
            env["NC16_PREFILL_REQ_FD"] = str(req_fd)
            pass_fds_list.append(req_fd)
        if env_extra:
            env.update(env_extra)

        t0 = time.monotonic()
        # pass_fds keeps the memfds open across exec in the child (close_fds=True
        # closes any parent /dev/kfd fd so the child is strictly FD-isolated).
        proc = subprocess.Popen(
            list(child_argv) + [str(fd)],
            pass_fds=tuple(pass_fds_list),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        parent_accel_during: List[str] = []
        stderr_tail = ""
        try:
            if on_parent_before_wait is not None:
                on_parent_before_wait()
            parent_accel_during = scan_device_fds()["accel"]
            _, err_b = proc.communicate(timeout=self.timeout_sec)
            rc = proc.returncode
            if err_b:
                stderr_tail = err_b.decode("utf-8", errors="replace")[-2000:]
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            os.close(fd)
            if req_fd is not None:
                os.close(req_fd)
            raise RuntimeError(f"NPU prefill child pid {proc.pid} timed out")
        wall = time.monotonic() - t0
        if req_fd is not None:
            os.close(req_fd)

        # Child has exited -> its /dev/accel/accel0 fd is released. Now safe to read.
        assert_fd_isolated()  # parent still clean (no accel, no kfd yet)
        if rc != 0:
            os.close(fd)
            raise RuntimeError(
                f"FD-isolated NPU prefill child pid {proc.pid} exited rc={rc}"
                + (f": {stderr_tail.strip()}" if stderr_tail.strip() else "")
            )
        # The memfd open file description (and thus its offset) is shared with the
        # child via pass_fds; the child's write left the offset at end-of-buffer.
        # Seek back to 0 before reading the full handoff.
        os.lseek(fd, 0, os.SEEK_SET)
        try:
            mm = mmap.mmap(fd, total_bytes, access=mmap.ACCESS_READ)
            os.close(fd)
            fd = -1
            try:
                state = deserialize_handoff(memoryview(mm))
            except Exception:
                mm.close()
                raise
        except Exception:
            if fd >= 0:
                os.close(fd)
            raise
        parent_kfd_after = scan_device_fds()["kfd"]
        isolation_clean = (
            len(parent_accel_during) == 0 and fd_isolation_violation() is None
        )
        return IsolatedPrefillResult(
            state=state,
            child_pid=proc.pid,
            child_exit_code=rc,
            wall_sec=wall,
            parent_accel_fds_during=parent_accel_during,
            parent_kfd_fds_after=parent_kfd_after,
            isolation_clean=isolation_clean,
        )


# ---------------------------------------------------------------------------
# NPU child entry point (runs INSIDE the isolated child process).
# ---------------------------------------------------------------------------

def npu_prefill_child_main(argv: Sequence[str]) -> int:
    """Child entry: argv[-1] is the handoff memfd number.

    Real deployment: this opens /dev/accel/accel0, runs the pure solo NPU
    prefill (via XdnaNpuPrefillDriver / the C++ zero-CPU ring), packs the DSA
    KV + GDP state + streams + position + logits with serialize_handoff, writes
    them into the memfd, closes /dev/accel/accel0, and exits 0.

    This function never opens /dev/kfd. The parent never opens
    /dev/accel/accel0. The two device nodes never coexist in one process.
    """
    if not argv:
        return 2
    fd_str = argv[-1]
    try:
        fd = int(fd_str)
    except ValueError:
        return 2
    # The real NPU prefill + pack is injected by the caller via
    # NC16_NPU_CHILD_PACK_FN (a "module:function" path) so this module stays a
    # pure transport. If unset, this is a no-op stub that writes nothing.
    pack_spec = os.environ.get("NC16_NPU_CHILD_PACK_FN", "")
    if not pack_spec:
        return 0
    module_name, _, fn_name = pack_spec.partition(":")
    import importlib

    mod = importlib.import_module(module_name)
    pack_fn: Callable[[int], None] = getattr(mod, fn_name)
    pack_fn(fd)  # writes a serialized handoff into fd, then returns
    return 0


if __name__ == "__main__":
    sys.exit(npu_prefill_child_main(sys.argv[1:]))
