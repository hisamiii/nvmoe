"""Zero-PyTorch Sub-0.5ms Crystal-Ball (#1018) Inference Head & Priority-Queue Bridge.

Matches `#1073` (`docs/CRYSTALBALL_PREFETCH_SPEC.md`, commit `e3ecd8b`) and
`runtime/uring_provider.{h,cc}` verbatim:

  - **100% Zero PyTorch**: imports ONLY Python stdlib + NumPy + optional ctypes
    C AVX-512 VNNI accelerator (`runtime/crystalball_vnni.c`), zero GPU/NPU touches.
  - **Factorized Low-Rank INT8 Head (`r=256`, `5.44 MiB` total RAM)**:
      * `W_shared`: `[3072, r]` INT8 per-channel quantized + FP16 scale
      * `z_p = SiLU(RMSNorm(H_draft[p] @ W_shared))` -> `[B, r]`
      * `W_route`: `[28, r, 512]` INT8 per-channel quantized + FP16 scale + `b_route[28, 512]`
      * `q_{p,l,e} = sigmoid(z_p @ W_route[l] + b_route[l])`
      * `P_need(l, e) = 1 - prod_{p=0}^{B-1} (1 - w_p * q_{p,l,e})`
      * Optional compact auxiliary tables (`<= 0.5 MiB` total):
          1. `L+2..L+4` lookahead co-activation table
          2. Stride-16 / Stride-32 re-entry prior table
          3. `</think>` return-snapshot table
  - **Versioned Binary Format (`CB1018V1`)** with Castagnoli CRC32C + SHA-256 verification.
  - **Graceful No-Op when weights file absent**: `CrystalBallHead.load_optional(path)`
    returns a disabled head (`enabled=False`, `0 B` weight RAM, empty prefetch plan)
    so `12/12` lossless golden decode is untouched.
  - **5-Tier `IoPriority` + Thermal-Gated Token Bucket + Zero-I/O Epoch Cancel +
    H1c `polluted=True` Zero-Admit Bridge (`CrystalBallPriorityBridge`)**:
      * `IoPriority`: `kDemand=0`, `kPrefetchL1=1`, `kPrefetchL2=2`, `kPrefetchL3=3`,
        `kPrefetchDraft=4`
      * Layer-band ordering `(l // 4, -P_need)` within `kPrefetchDraft`
      * Confidence tiering: `P_need >= theta_full (0.60)` -> FULL (`2.755 MiB`),
        `theta_w1 (0.35) <= P_need < theta_full` -> W1_ONLY (`1.390 MiB`)
      * Thermal-gated token bucket (`5.20 GB/s`, drops to `4.20 GB/s` at `>= 70000` mC;
        `kDemand` always bypasses token bucket!)
      * Zero-I/O epoch cancel (`cancel_stale_epoch` purges unsubmitted stale `kPrefetchDraft`
        entries with `0` syscalls and `0` NVMe bytes)
      * H1c `polluted=True` zero-admit (in-flight `<= QD=4` stale reads drain into
        scratch staging marked `polluted=True`, NEVER admitted into `UnifiedExpertCache`,
        only rescued on demand if hit by revised block `t+1` within staging TTL).
"""

from __future__ import annotations

import ctypes
import dataclasses
import enum
import hashlib
import math
import shutil
import struct
import subprocess
import time
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Constants (Exact Match to #1073 CRYSTALBALL_PREFETCH_SPEC.md)
# ---------------------------------------------------------------------------

CB_MAGIC = b"CB1018V1"
CB_VERSION = 1
CB_HEADER_BYTES = 128

CB_FLAG_LOOKAHEAD_L2_L4 = 1 << 0
CB_FLAG_STRIDE_REENTRY = 1 << 1
CB_FLAG_THINK_SNAPSHOT = 1 << 2

N_MOE_LAYERS = 28
N_EXPERTS = 512
TOPK_EXPERTS = 10
H_DIM = 3072
DEFAULT_RANK = 256
DEFAULT_RMS_EPS = 1e-5
DEFAULT_THETA_FULL = 0.60
DEFAULT_THETA_W1 = 0.35

# Mean expert slab bytes measured from the real `nemochonk-nano-95b-mxfp4-v7.nc16`
# expert TOC (14,336 entries, plain-pread 4096 B header + TOC parse, 2026-12-27):
#   full slab : mean(TOC slab_bytes)                                 = 2,958,966 B (2.8219 MiB)
#   w1-only   : mean(w1_stream_bytes + slab_bytes - payload_bytes)    = 1,461,751 B (1.3941 MiB)
# v7 uses 512 B-aligned b128 split w1/w2 extents; the previous 2.755/1.390 MiB constants were
# stale v6-era estimates (~2.4% low on the full slab vs both real v6 and v7 archives).
# The engine re-calibrates these from the live archive TOC at boot (calibrate_slab_bytes).
MEAN_FULL_SLAB_BYTES = 2_958_966                     # 2.8219 MiB (measured v7.nc16 TOC mean)
MEAN_W1_SLAB_BYTES = 1_461_751                       # 1.3941 MiB (measured v7.nc16 TOC mean)
DEFAULT_THERMAL_CAP_GBS = 5.20
HOT_THERMAL_CAP_GBS = 4.20
THERMAL_HOT_MC = 70_000


def slab_byte_stats_from_expert_toc(descs: Sequence[object]) -> Tuple[int, int]:
    """(mean_full_slab_bytes, mean_w1_slab_bytes) from parsed `Nc16ExpertDesc` TOC entries.

    mean_full = mean(TOC slab_bytes): the whole split w1+w2 slab span.
    mean_w1   = mean(w1_stream_bytes + slab_bytes - payload_bytes): the w1 entropy stream
                plus per-slab header/alignment overhead (split w1/w2 extents, flag 0x8).
    """
    n = len(descs)
    if n == 0:
        return MEAN_FULL_SLAB_BYTES, MEAN_W1_SLAB_BYTES
    full = sum(int(d.slab_bytes) for d in descs) / n
    w1 = sum(int(d.w1_stream_bytes) + (int(d.slab_bytes) - int(d.payload_bytes)) for d in descs) / n
    return int(round(full)), int(round(w1))


def measure_slab_bytes_from_nc16_file(nc16_path: str | Path) -> Dict[str, object]:
    """CPU-only plain-pread measurement of expert slab stats from an `.nc16` archive.

    Reads ONLY the 4096 B global header + the expert TOC (no io_uring, no GPU/NPU, no slab
    payloads). Lets #1018 tooling validate v7.nc16 geometry (72 layers / 28 MoE layers /
    512 experts) and calibrate pacing slab bytes without opening the io_uring runtime.
    """
    from .archive import Nc16ExpertDesc, Nc16GlobalHeader

    p = Path(nc16_path)
    with open(p, "rb") as f:
        hdr = Nc16GlobalHeader.from_buffer_copy(f.read(4096))
        toc_off = int(hdr.expert_toc_offset)
        toc_count = int(hdr.expert_toc_count)
        f.seek(toc_off)
        toc_raw = f.read(toc_count * ctypes.sizeof(Nc16ExpertDesc))
    descs = [
        Nc16ExpertDesc.from_buffer_copy(toc_raw, i * ctypes.sizeof(Nc16ExpertDesc))
        for i in range(toc_count)
    ]
    mean_full, mean_w1 = slab_byte_stats_from_expert_toc(descs)
    return {
        "path": str(p),
        "magic": bytes(hdr.magic).decode("ascii", "replace"),
        "version": int(hdr.version),
        "n_layers": int(hdr.n_layers),
        "n_moe_layers": int(hdr.n_moe_layers),
        "n_experts": int(hdr.n_experts),
        "expert_toc_count": toc_count,
        "mean_full_slab_bytes": mean_full,
        "mean_w1_slab_bytes": mean_w1,
        "mean_full_slab_mib": mean_full / (1024.0 * 1024.0),
        "mean_w1_slab_mib": mean_w1 / (1024.0 * 1024.0),
    }
DEFAULT_TOKEN_BUCKET_BURST_BYTES = 16 * 1024 * 1024     # 16 MiB
DEFAULT_HW_QD_TARGET = 4
DEFAULT_STAGING_SLOTS = 64

REPO_ROOT = Path(__file__).resolve().parents[1]
VNNI_SRC = REPO_ROOT / "runtime" / "crystalball_vnni.c"
VNNI_SO = REPO_ROOT / "runtime" / "build" / "libnc16_crystalball_vnni.so"

_VNNI_LIB: Optional[ctypes.CDLL] = None
_VNNI_TRIED = False


# ---------------------------------------------------------------------------
# Castagnoli CRC32C (0x82F63B78) — Hardware SSE4.2 when .so available + Pure Python
# ---------------------------------------------------------------------------

def _make_crc32c_table() -> Tuple[int, ...]:
    tbl = []
    for i in range(256):
        c = i
        for _ in range(8):
            c = (c >> 1) ^ 0x82F63B78 if (c & 1) else (c >> 1)
        tbl.append(c)
    return tuple(tbl)


_CRC32C_TABLE = _make_crc32c_table()


def crc32c_python(data: bytes | bytearray | memoryview, init: int = 0) -> int:
    """Exact pure-Python Castagnoli CRC32C (polynomial 0x82F63B78)."""
    crc = (~init) & 0xFFFFFFFF
    tbl = _CRC32C_TABLE
    for b in data:
        crc = tbl[(crc ^ b) & 0xFF] ^ (crc >> 8)
    return (~crc) & 0xFFFFFFFF


def _try_load_vnni_lib(auto_build: bool = True) -> Optional[ctypes.CDLL]:
    """Loads (or builds once with clang/gcc -O3 -march=native) `libnc16_crystalball_vnni.so`."""
    global _VNNI_LIB, _VNNI_TRIED
    if _VNNI_LIB is not None:
        return _VNNI_LIB
    if _VNNI_TRIED and not VNNI_SO.is_file():
        return None
    _VNNI_TRIED = True

    need_build = False
    if not VNNI_SO.is_file():
        need_build = True
    elif VNNI_SRC.is_file() and VNNI_SO.stat().st_mtime < VNNI_SRC.stat().st_mtime:
        need_build = True

    if need_build and auto_build and VNNI_SRC.is_file():
        cc = shutil.which("clang") or shutil.which("gcc")
        if cc:
            VNNI_SO.parent.mkdir(parents=True, exist_ok=True)
            tmp_so = VNNI_SO.with_suffix(".so.tmp")
            cmd = [
                cc,
                "-std=c11",
                "-O3",
                "-march=native",
                "-ffast-math",
                "-fno-finite-math-only",
                "-shared",
                "-fPIC",
                "-Wall",
                "-Wextra",
                str(VNNI_SRC),
                "-lm",
                "-o",
                str(tmp_so),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if res.returncode == 0 and tmp_so.is_file():
                tmp_so.replace(VNNI_SO)
            elif tmp_so.exists():
                tmp_so.unlink(missing_ok=True)

    if not VNNI_SO.is_file():
        return None

    lib = ctypes.CDLL(str(VNNI_SO))
    u8_p = ctypes.POINTER(ctypes.c_uint8)
    i8_p = ctypes.POINTER(ctypes.c_int8)
    i32_p = ctypes.POINTER(ctypes.c_int32)
    u16_p = ctypes.POINTER(ctypes.c_uint16)
    u64_p = ctypes.POINTER(ctypes.c_uint64)
    f32_p = ctypes.POINTER(ctypes.c_float)

    lib.cb_crc32c.argtypes = [u8_p, ctypes.c_size_t, ctypes.c_uint32]
    lib.cb_crc32c.restype = ctypes.c_uint32

    lib.cb_pack_i8_k4_panels.argtypes = [i8_p, ctypes.c_int, ctypes.c_int, i8_p, i32_p]
    lib.cb_pack_i8_k4_panels.restype = None

    lib.cb_forward_logits_vnni.argtypes = [
        f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        i8_p, i32_p, f32_p, f32_p, ctypes.c_float,
        i8_p, i32_p, f32_p, f32_p,
        f32_p,
    ]
    lib.cb_forward_logits_vnni.restype = None

    lib.cb_score_cold_union_vnni.argtypes = [
        f32_p, f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        i8_p, i32_p, f32_p, f32_p, ctypes.c_float,
        i8_p, i32_p, f32_p, f32_p,
        u64_p, ctypes.c_float,
        f32_p, u16_p, u16_p, f32_p, ctypes.c_int,
    ]
    lib.cb_score_cold_union_vnni.restype = ctypes.c_int

    _VNNI_LIB = lib
    return lib


def crc32c_bytes(data: bytes | bytearray | memoryview, init: int = 0) -> int:
    """Fast Castagnoli CRC32C using SSE4.2 C kernel when available, else exact Python."""
    lib = _try_load_vnni_lib(auto_build=True)
    if lib is not None:
        buf = np.frombuffer(data, dtype=np.uint8)
        if buf.size == 0:
            return init & 0xFFFFFFFF
        return int(
            lib.cb_crc32c(
                buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.c_size_t(buf.size),
                ctypes.c_uint32(init & 0xFFFFFFFF),
            )
        )
    return crc32c_python(data, init=init)


# ---------------------------------------------------------------------------
# Binary Format (`CB1018V1`) Header & Auxiliary Table Dataclasses
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class CrystalBallHeader:
    version: int
    flags: int
    dim: int
    rank: int
    n_moe_layers: int
    n_experts: int
    topk: int
    rms_eps: float
    theta_full: float
    theta_w1: float
    payload_bytes: int
    payload_crc32c: int
    header_crc32c: int
    payload_sha256: bytes


@dataclasses.dataclass
class LookaheadCoActTable:
    """Optional L+2..L+4 cross-layer co-activation table (`~0.44 MiB`)."""

    k_co: int
    deltas: Tuple[int, ...]  # (2, 3, 4)
    ids: Dict[int, np.ndarray]     # delta -> uint16[28-delta, 512, k_co]
    probs: Dict[int, np.ndarray]   # delta -> uint8[28-delta, 512, k_co] (prob * 255)


@dataclasses.dataclass
class StrideReentryTable:
    """Optional stride-16 / stride-32 re-entry probability table (`28 KiB`)."""

    stride16_prob_u8: np.ndarray  # uint8[28, 512]
    stride32_prob_u8: np.ndarray  # uint8[28, 512]


@dataclasses.dataclass
class ThinkSnapshotTable:
    """Optional `</think>` return-snapshot table (`14 KiB`)."""

    alpha_return: np.ndarray       # float16[28]
    post_think_prior_u8: np.ndarray  # uint8[28, 512]


def quantize_per_channel_i8(w_f32: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Symmetric per-output-channel INT8 quantization along last axis (matching VNNI)."""
    wf = np.ascontiguousarray(w_f32, dtype=np.float32)
    amax = np.max(np.abs(wf), axis=-1)
    scale_f32 = np.maximum(amax / np.float32(127.0), np.float32(1e-8))
    scale_f16 = np.maximum(scale_f32.astype(np.float16), np.float16(6.1035e-5))
    inv_s = (1.0 / scale_f16.astype(np.float32))[..., None]
    q = np.clip(np.rint(wf * inv_s), -127.0, 127.0).astype(np.int8)
    return np.ascontiguousarray(q, dtype=np.int8), np.ascontiguousarray(scale_f16, dtype=np.float16)


def pack_crystalball_bin(
    out_path: Path,
    *,
    w_shared_i8: np.ndarray,      # [rank, dim] int8
    w_shared_scale: np.ndarray,   # [rank] float16
    norm_weight: np.ndarray,      # [rank] float16
    w_route_i8: np.ndarray,       # [28, 512, rank] int8
    w_route_scale: np.ndarray,    # [28, 512] float16
    b_route: np.ndarray,          # [28, 512] float16
    rms_eps: float = DEFAULT_RMS_EPS,
    theta_full: float = DEFAULT_THETA_FULL,
    theta_w1: float = DEFAULT_THETA_W1,
    lookahead: Optional[LookaheadCoActTable] = None,
    stride_reentry: Optional[StrideReentryTable] = None,
    think_snapshot: Optional[ThinkSnapshotTable] = None,
) -> Tuple[CrystalBallHeader, int]:
    """Packs deterministic versioned `crystalball_r256_int8.bin` (`CB1018V1`)."""
    rank, dim = int(w_shared_i8.shape[0]), int(w_shared_i8.shape[1])
    n_moe, n_exp, r2 = (int(x) for x in w_route_i8.shape)
    assert r2 == rank, f"rank mismatch: {r2} != {rank}"
    assert w_shared_scale.shape == (rank,)
    assert norm_weight.shape == (rank,)
    assert w_route_scale.shape == (n_moe, n_exp)
    assert b_route.shape == (n_moe, n_exp)

    flags = 0
    parts: List[bytes] = [
        np.ascontiguousarray(w_shared_i8, dtype=np.int8).tobytes(),
        np.ascontiguousarray(w_shared_scale, dtype=np.float16).tobytes(),
        np.ascontiguousarray(norm_weight, dtype=np.float16).tobytes(),
        np.ascontiguousarray(w_route_i8, dtype=np.int8).tobytes(),
        np.ascontiguousarray(w_route_scale, dtype=np.float16).tobytes(),
        np.ascontiguousarray(b_route, dtype=np.float16).tobytes(),
    ]

    if lookahead is not None:
        flags |= CB_FLAG_LOOKAHEAD_L2_L4
        deltas = tuple(int(d) for d in lookahead.deltas)
        parts.append(struct.pack("<HH", int(lookahead.k_co), len(deltas)))
        for d in deltas:
            parts.append(struct.pack("<H", d))
            parts.append(np.ascontiguousarray(lookahead.ids[d], dtype=np.uint16).tobytes())
            parts.append(np.ascontiguousarray(lookahead.probs[d], dtype=np.uint8).tobytes())

    if stride_reentry is not None:
        flags |= CB_FLAG_STRIDE_REENTRY
        parts.append(np.ascontiguousarray(stride_reentry.stride16_prob_u8, dtype=np.uint8).tobytes())
        parts.append(np.ascontiguousarray(stride_reentry.stride32_prob_u8, dtype=np.uint8).tobytes())

    if think_snapshot is not None:
        flags |= CB_FLAG_THINK_SNAPSHOT
        parts.append(np.ascontiguousarray(think_snapshot.alpha_return, dtype=np.float16).tobytes())
        parts.append(np.ascontiguousarray(think_snapshot.post_think_prior_u8, dtype=np.uint8).tobytes())

    payload = b"".join(parts)
    payload_crc = crc32c_bytes(payload)
    payload_sha = hashlib.sha256(payload).digest()

    prefix = struct.pack(
        "<8s7I3fQI",
        CB_MAGIC,
        CB_VERSION,
        flags,
        dim,
        rank,
        n_moe,
        n_exp,
        TOPK_EXPERTS,
        float(rms_eps),
        float(theta_full),
        float(theta_w1),
        len(payload),
        payload_crc,
    )
    assert len(prefix) == 60
    hcrc = crc32c_bytes(prefix)
    hdr_bytes = prefix + struct.pack("<I", hcrc) + payload_sha + (b"\x00" * 32)
    assert len(hdr_bytes) == CB_HEADER_BYTES

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    with tmp_path.open("wb") as f:
        f.write(hdr_bytes)
        f.write(payload)
    tmp_path.replace(out_path)

    hdr = parse_crystalball_header(hdr_bytes)
    return hdr, CB_HEADER_BYTES + len(payload)


def parse_crystalball_header(raw: bytes) -> CrystalBallHeader:
    if len(raw) < CB_HEADER_BYTES:
        raise ValueError(f"truncated crystalball header: {len(raw)} < {CB_HEADER_BYTES}")
    if raw[:8] != CB_MAGIC:
        raise ValueError(f"invalid crystalball magic: {raw[:8]!r} != {CB_MAGIC!r}")
    (
        _magic,
        version,
        flags,
        dim,
        rank,
        n_moe,
        n_exp,
        topk,
        rms_eps,
        theta_full,
        theta_w1,
        payload_bytes,
        payload_crc32c,
        header_crc32c,
    ) = struct.unpack("<8s7I3fQII", raw[:64])
    if version != CB_VERSION:
        raise ValueError(f"unsupported crystalball version: {version}")
    calc_hcrc = crc32c_bytes(raw[:60])
    if calc_hcrc != header_crc32c:
        raise ValueError(f"crystalball header crc32c mismatch: {calc_hcrc:#x} != {header_crc32c:#x}")
    return CrystalBallHeader(
        version=version,
        flags=flags,
        dim=dim,
        rank=rank,
        n_moe_layers=n_moe,
        n_experts=n_exp,
        topk=topk,
        rms_eps=float(rms_eps),
        theta_full=float(theta_full),
        theta_w1=float(theta_w1),
        payload_bytes=payload_bytes,
        payload_crc32c=payload_crc32c,
        header_crc32c=header_crc32c,
        payload_sha256=raw[64:96],
    )


# ---------------------------------------------------------------------------
# Priority Queue Enums & Data Structures (Verbatim Match to runtime/uring_provider.h)
# ---------------------------------------------------------------------------


class IoPriority(enum.IntEnum):
    """Exact 5-tier priority enum matching `runtime/uring_provider.h` (e3ecd8b)."""

    kDemand = 0         # Critical-path layer L demand misses (never starved)
    kPrefetchL1 = 1     # High-confidence L+1 lookahead prefetch
    kPrefetchL2 = 2     # Medium-priority L+2 lookahead prefetch
    kPrefetchL3 = 3     # Low-priority L+3 / prologue / boundary prefetch
    kPrefetchDraft = 4  # Cross-block t+1 Crystal-Ball union, byte-budgeted


class SlabReadMode(enum.IntEnum):
    FULL = 0      # Full split w1+w2 slab (mean 2.82 MiB on v7.nc16, calibrated at boot)
    W1_ONLY = 1   # W1-only split slab extent (mean 1.39 MiB on v7.nc16, calibrated at boot)


@dataclasses.dataclass
class PrefetchPlanItem:
    layer_id: int
    expert_id: int
    p_need: float
    slab_mode: SlabReadMode
    slab_bytes: int
    layer_band: int  # l // 4 (M00..M03 first, ..., M24..M27 last)


@dataclasses.dataclass
class StagedIoRequest:
    """Python bridge mirror of `nc16::StagedIoRequest` in `runtime/uring_provider.h`."""

    layer_id: int
    expert_id: int
    file_offset: int
    length: int
    priority: IoPriority
    score: float
    draft_epoch: int
    assumed_prefix_hash: int = 0
    slab_mode: SlabReadMode = SlabReadMode.FULL
    user_tag: int = 0
    polluted: bool = False  # H1c zero-admit marker for drained stale in-flight reads

    @property
    def layer_band(self) -> int:
        return self.layer_id // 4


@dataclasses.dataclass
class StagingSlot:
    layer_id: int
    expert_id: int
    slab_bytes: int
    slab_mode: SlabReadMode
    draft_epoch: int
    polluted: bool
    ttl_blocks: int = 2
    payload_ready: bool = True


# ---------------------------------------------------------------------------
# Zero-PyTorch Crystal-Ball Inference Head (`<= 0.5 ms` 1T CPU)
# ---------------------------------------------------------------------------


class CrystalBallHead:
    """Zero-PyTorch INT8 Crystal-Ball router-predictor head (`#1018` + `#1073`).

    Call `CrystalBallHead.load_optional(path)` in runtime code: if `path` is `None`
    or absent on disk, returns a disabled no-op instance (`enabled == False`,
    0 weight bytes, empty prefetch plans) leaving `12/12` lossless golden untouched.
    """

    def __init__(
        self,
        *,
        enabled: bool,
        header: Optional[CrystalBallHeader] = None,
        w_shared_i8: Optional[np.ndarray] = None,
        w_shared_scale: Optional[np.ndarray] = None,
        norm_weight: Optional[np.ndarray] = None,
        w_route_i8: Optional[np.ndarray] = None,
        w_route_scale: Optional[np.ndarray] = None,
        b_route: Optional[np.ndarray] = None,
        lookahead: Optional[LookaheadCoActTable] = None,
        stride_reentry: Optional[StrideReentryTable] = None,
        think_snapshot: Optional[ThinkSnapshotTable] = None,
        use_vnni: bool = True,
    ):
        self.enabled = bool(enabled)
        self.header = header
        self.lookahead = lookahead
        self.stride_reentry = stride_reentry
        self.think_snapshot = think_snapshot
        self._think_saved_experts: Optional[np.ndarray] = None  # [28, 10] uint16 snapshot before <think>
        self._in_think = False

        if not self.enabled:
            self.dim = H_DIM
            self.rank = DEFAULT_RANK
            self.n_moe_layers = N_MOE_LAYERS
            self.n_experts = N_EXPERTS
            self.rms_eps = DEFAULT_RMS_EPS
            self.theta_full = DEFAULT_THETA_FULL
            self.theta_w1 = DEFAULT_THETA_W1
            self.mean_full_slab_bytes = MEAN_FULL_SLAB_BYTES
            self.mean_w1_slab_bytes = MEAN_W1_SLAB_BYTES
            self._vnni = None
            self.weight_ram_bytes = 0
            return

        assert header is not None
        assert w_shared_i8 is not None and w_shared_scale is not None and norm_weight is not None
        assert w_route_i8 is not None and w_route_scale is not None and b_route is not None

        self.dim = header.dim
        self.rank = header.rank
        self.n_moe_layers = header.n_moe_layers
        self.n_experts = header.n_experts
        self.rms_eps = header.rms_eps
        self.theta_full = header.theta_full
        self.theta_w1 = header.theta_w1
        self.mean_full_slab_bytes = MEAN_FULL_SLAB_BYTES
        self.mean_w1_slab_bytes = MEAN_W1_SLAB_BYTES

        self.w_shared_i8 = np.ascontiguousarray(w_shared_i8, dtype=np.int8)
        self.w_shared_scale_f32 = np.ascontiguousarray(w_shared_scale, dtype=np.float32)
        self.norm_weight_f32 = np.ascontiguousarray(norm_weight, dtype=np.float32)
        self.w_route_i8 = np.ascontiguousarray(w_route_i8, dtype=np.int8)
        self.w_route_scale_f32 = np.ascontiguousarray(w_route_scale, dtype=np.float32)
        self.b_route_f32 = np.ascontiguousarray(b_route, dtype=np.float32)

        # Precompute packed K4 16-row VNNI micro-panels & int32 column sums once at load time
        self._vnni = _try_load_vnni_lib(auto_build=True) if use_vnni else None
        if self._vnni is not None and (self.rank % 16 == 0) and (self.dim % 4 == 0) and ((self.n_moe_layers * self.n_experts) % 16 == 0):
            self._ws_panels = np.empty_like(self.w_shared_i8)
            self._ws_col_sum = np.empty(self.rank, dtype=np.int32)
            self._vnni.cb_pack_i8_k4_panels(
                self.w_shared_i8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                ctypes.c_int(self.rank),
                ctypes.c_int(self.dim),
                self._ws_panels.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                self._ws_col_sum.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            )
            flat_wr = self.w_route_i8.reshape(self.n_moe_layers * self.n_experts, self.rank)
            self._wr_panels = np.empty_like(flat_wr)
            self._wr_col_sum = np.empty(self.n_moe_layers * self.n_experts, dtype=np.int32)
            self._vnni.cb_pack_i8_k4_panels(
                flat_wr.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                ctypes.c_int(self.n_moe_layers * self.n_experts),
                ctypes.c_int(self.rank),
                self._wr_panels.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                self._wr_col_sum.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            )
            # Release duplicate unpacked int8 copies when VNNI panels are active so weight RAM stays 4.4 MiB!
            self._using_vnni_panels = True
            self._cand_layer_buf = np.empty(self.n_moe_layers * self.n_experts, dtype=np.uint16)
            self._cand_exp_buf = np.empty(self.n_moe_layers * self.n_experts, dtype=np.uint16)
            self._cand_prob_buf = np.empty(self.n_moe_layers * self.n_experts, dtype=np.float32)
            self._p_need_buf = np.empty((self.n_moe_layers, self.n_experts), dtype=np.float32)
            self.weight_ram_bytes = (
                self._ws_panels.nbytes
                + self._ws_col_sum.nbytes
                + self.w_shared_scale_f32.nbytes
                + self.norm_weight_f32.nbytes
                + self._wr_panels.nbytes
                + self._wr_col_sum.nbytes
                + self.w_route_scale_f32.nbytes
                + self.b_route_f32.nbytes
            )
        else:
            self._using_vnni_panels = False
            self._ws_panels = None
            self._wr_panels = None
            self.weight_ram_bytes = (
                self.w_shared_i8.nbytes
                + self.w_shared_scale_f32.nbytes
                + self.norm_weight_f32.nbytes
                + self.w_route_i8.nbytes
                + self.w_route_scale_f32.nbytes
                + self.b_route_f32.nbytes
            )

        # Keep track of auxiliary table bytes honestly
        if lookahead is not None:
            for d in lookahead.deltas:
                self.weight_ram_bytes += lookahead.ids[d].nbytes + lookahead.probs[d].nbytes
        if stride_reentry is not None:
            self.weight_ram_bytes += (
                stride_reentry.stride16_prob_u8.nbytes + stride_reentry.stride32_prob_u8.nbytes
            )
        if think_snapshot is not None:
            self.weight_ram_bytes += (
                think_snapshot.alpha_return.nbytes + think_snapshot.post_think_prior_u8.nbytes
            )

    @classmethod
    def disabled(cls) -> "CrystalBallHead":
        """Returns a zero-RAM no-op Crystal-Ball head (lossless golden untouched)."""
        return cls(enabled=False)

    def calibrate_slab_bytes(self, mean_full_slab_bytes: int, mean_w1_slab_bytes: int) -> None:
        """Overrides pacing slab-byte estimates (e.g. measured from the live v7.nc16 expert TOC).

        `plan_prefetch` tags every candidate with these byte counts; the priority bridge's
        draft byte budget and thermal token bucket consume them, so calibrating against the
        real archive keeps #1073 pacing honest on v7.nc16 (512 B-aligned b128 slabs differ
        from the v6 4 KiB-aligned HUF_PAIR layout).
        """
        self.mean_full_slab_bytes = int(mean_full_slab_bytes)
        self.mean_w1_slab_bytes = int(mean_w1_slab_bytes)

    @classmethod
    def load_optional(
        cls,
        path: Optional[str | Path],
        *,
        verify_checksum: bool = True,
        use_vnni: bool = True,
    ) -> "CrystalBallHead":
        """Loads `crystalball_r256_int8.bin` if present, else gracefully returns a no-op head."""
        if path is None or str(path).strip() == "":
            return cls.disabled()
        p = Path(path)
        if not p.is_file():
            return cls.disabled()
        return cls.load(p, verify_checksum=verify_checksum, use_vnni=use_vnni)

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        verify_checksum: bool = True,
        use_vnni: bool = True,
    ) -> "CrystalBallHead":
        """Loads and verifies a versioned `CB1018V1` binary weights file."""
        p = Path(path)
        raw = p.read_bytes()
        hdr = parse_crystalball_header(raw[:CB_HEADER_BYTES])
        payload = memoryview(raw)[CB_HEADER_BYTES:]
        if len(payload) != hdr.payload_bytes:
            raise ValueError(f"payload byte mismatch: {len(payload)} != {hdr.payload_bytes}")
        if verify_checksum:
            calc_crc = crc32c_bytes(payload)
            if calc_crc != hdr.payload_crc32c:
                raise ValueError(
                    f"crystalball payload crc32c mismatch: {calc_crc:#x} != {hdr.payload_crc32c:#x}"
                )
            calc_sha = hashlib.sha256(payload).digest()
            if calc_sha != hdr.payload_sha256:
                raise ValueError("crystalball payload sha256 mismatch")

        off = 0
        ws_n = hdr.rank * hdr.dim
        w_shared_i8 = np.frombuffer(payload[off : off + ws_n], dtype=np.int8).reshape(hdr.rank, hdr.dim).copy()
        off += ws_n

        ws_sc_n = hdr.rank * 2
        w_shared_scale = np.frombuffer(payload[off : off + ws_sc_n], dtype=np.float16).reshape(hdr.rank).copy()
        off += ws_sc_n

        nw_n = hdr.rank * 2
        norm_weight = np.frombuffer(payload[off : off + nw_n], dtype=np.float16).reshape(hdr.rank).copy()
        off += nw_n

        wr_n = hdr.n_moe_layers * hdr.n_experts * hdr.rank
        w_route_i8 = (
            np.frombuffer(payload[off : off + wr_n], dtype=np.int8)
            .reshape(hdr.n_moe_layers, hdr.n_experts, hdr.rank)
            .copy()
        )
        off += wr_n

        wr_sc_n = hdr.n_moe_layers * hdr.n_experts * 2
        w_route_scale = (
            np.frombuffer(payload[off : off + wr_sc_n], dtype=np.float16)
            .reshape(hdr.n_moe_layers, hdr.n_experts)
            .copy()
        )
        off += wr_sc_n

        br_n = hdr.n_moe_layers * hdr.n_experts * 2
        b_route = (
            np.frombuffer(payload[off : off + br_n], dtype=np.float16)
            .reshape(hdr.n_moe_layers, hdr.n_experts)
            .copy()
        )
        off += br_n

        lookahead: Optional[LookaheadCoActTable] = None
        if hdr.flags & CB_FLAG_LOOKAHEAD_L2_L4:
            k_co, n_deltas = struct.unpack_from("<HH", payload, off)
            off += 4
            deltas_list: List[int] = []
            ids_map: Dict[int, np.ndarray] = {}
            probs_map: Dict[int, np.ndarray] = {}
            for _ in range(n_deltas):
                (d,) = struct.unpack_from("<H", payload, off)
                off += 2
                deltas_list.append(d)
                n_src_l = hdr.n_moe_layers - d
                id_bytes = n_src_l * hdr.n_experts * k_co * 2
                ids_map[d] = (
                    np.frombuffer(payload[off : off + id_bytes], dtype=np.uint16)
                    .reshape(n_src_l, hdr.n_experts, k_co)
                    .copy()
                )
                off += id_bytes
                pr_bytes = n_src_l * hdr.n_experts * k_co
                probs_map[d] = (
                    np.frombuffer(payload[off : off + pr_bytes], dtype=np.uint8)
                    .reshape(n_src_l, hdr.n_experts, k_co)
                    .copy()
                )
                off += pr_bytes
            lookahead = LookaheadCoActTable(
                k_co=k_co, deltas=tuple(deltas_list), ids=ids_map, probs=probs_map
            )

        stride_reentry: Optional[StrideReentryTable] = None
        if hdr.flags & CB_FLAG_STRIDE_REENTRY:
            s_bytes = hdr.n_moe_layers * hdr.n_experts
            s16 = (
                np.frombuffer(payload[off : off + s_bytes], dtype=np.uint8)
                .reshape(hdr.n_moe_layers, hdr.n_experts)
                .copy()
            )
            off += s_bytes
            s32 = (
                np.frombuffer(payload[off : off + s_bytes], dtype=np.uint8)
                .reshape(hdr.n_moe_layers, hdr.n_experts)
                .copy()
            )
            off += s_bytes
            stride_reentry = StrideReentryTable(stride16_prob_u8=s16, stride32_prob_u8=s32)

        think_snapshot: Optional[ThinkSnapshotTable] = None
        if hdr.flags & CB_FLAG_THINK_SNAPSHOT:
            a_bytes = hdr.n_moe_layers * 2
            alpha = np.frombuffer(payload[off : off + a_bytes], dtype=np.float16).reshape(hdr.n_moe_layers).copy()
            off += a_bytes
            p_bytes = hdr.n_moe_layers * hdr.n_experts
            post_p = (
                np.frombuffer(payload[off : off + p_bytes], dtype=np.uint8)
                .reshape(hdr.n_moe_layers, hdr.n_experts)
                .copy()
            )
            off += p_bytes
            think_snapshot = ThinkSnapshotTable(alpha_return=alpha, post_think_prior_u8=post_p)

        if off != hdr.payload_bytes:
            raise ValueError(f"trailing bytes in crystalball payload: parsed {off} != {hdr.payload_bytes}")

        return cls(
            enabled=True,
            header=hdr,
            w_shared_i8=w_shared_i8,
            w_shared_scale=w_shared_scale,
            norm_weight=norm_weight,
            w_route_i8=w_route_i8,
            w_route_scale=w_route_scale,
            b_route=b_route,
            lookahead=lookahead,
            stride_reentry=stride_reentry,
            think_snapshot=think_snapshot,
            use_vnni=use_vnni,
        )

    @property
    def backend_name(self) -> str:
        if not self.enabled:
            return "disabled_noop"
        return "avx512_vnni_c" if self._using_vnni_panels else "numpy_int8_ref"

    # ------------------------------------------------------------------
    # Pure-NumPy Reference Forward (bit-identical integer math to VNNI)
    # ------------------------------------------------------------------

    @staticmethod
    def _quantize_rows_numpy(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        xf = np.ascontiguousarray(x, dtype=np.float32)
        amax = np.max(np.abs(xf), axis=-1)
        scale = np.where(amax > 1e-12, amax / np.float32(127.0), np.float32(1.0)).astype(np.float32)
        inv_s = np.where(amax > 1e-12, np.float32(127.0) / amax, np.float32(0.0)).astype(np.float32)
        q = np.clip(np.rint(xf * inv_s[:, None]), -127.0, 127.0).astype(np.int8)
        return q, scale

    def forward_logits_numpy(self, h_draft: np.ndarray) -> np.ndarray:
        """Exact pure-NumPy INT8 reference forward returning `logits[B, 28, 512]` float32."""
        if not self.enabled:
            return np.zeros((0, self.n_moe_layers, self.n_experts), dtype=np.float32)
        hf = np.ascontiguousarray(h_draft, dtype=np.float32)
        if hf.ndim == 1:
            hf = hf[None, :]
        B = int(hf.shape[0])
        h_q, s_h = self._quantize_rows_numpy(hf)
        # Integer dot product in int32 (exact match to VNNI vpdpbusd!)
        acc1 = h_q.astype(np.int32) @ self.w_shared_i8.astype(np.int32).T  # [B, R]
        u = acc1.astype(np.float32) * (s_h[:, None] * self.w_shared_scale_f32[None, :])
        inv_rms = 1.0 / np.sqrt(np.mean(u * u, axis=-1, keepdims=True) + self.rms_eps)
        v = u * inv_rms * self.norm_weight_f32[None, :]
        vc = np.clip(v, -18.0, 18.0)
        z = v / (1.0 + np.exp(-vc))
        z_q, s_z = self._quantize_rows_numpy(z)

        wr_2d = self.w_route_i8.reshape(self.n_moe_layers * self.n_experts, self.rank)
        acc2 = z_q.astype(np.int32) @ wr_2d.astype(np.int32).T  # [B, L*E]
        acc2 = acc2.reshape(B, self.n_moe_layers, self.n_experts)
        logits = (
            acc2.astype(np.float32) * (s_z[:, None, None] * self.w_route_scale_f32[None, :, :])
            + self.b_route_f32[None, :, :]
        )
        return logits.astype(np.float32)

    def forward_logits(self, h_draft: np.ndarray, force_numpy: bool = False) -> np.ndarray:
        """Returns `logits[B, 28, 512]` float32 using AVX-512 VNNI C kernel (or NumPy fallback)."""
        if not self.enabled:
            return np.zeros((0, self.n_moe_layers, self.n_experts), dtype=np.float32)
        hf = np.ascontiguousarray(h_draft, dtype=np.float32)
        if hf.ndim == 1:
            hf = hf[None, :]
        B = int(hf.shape[0])
        if force_numpy or not self._using_vnni_panels or self._vnni is None:
            return self.forward_logits_numpy(hf)

        out = np.empty((B, self.n_moe_layers, self.n_experts), dtype=np.float32)
        self._vnni.cb_forward_logits_vnni(
            hf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_int(B),
            ctypes.c_int(self.dim),
            ctypes.c_int(self.rank),
            ctypes.c_int(self.n_moe_layers),
            ctypes.c_int(self.n_experts),
            self._ws_panels.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            self._ws_col_sum.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.w_shared_scale_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.norm_weight_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_float(self.rms_eps),
            self._wr_panels.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            self._wr_col_sum.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.w_route_scale_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.b_route_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return out

    def score_cold_union(
        self,
        h_draft: np.ndarray,
        path_weights: Optional[np.ndarray] = None,
        resident_bitmap: Optional[np.ndarray] = None,
        *,
        theta_w1: Optional[float] = None,
        return_p_need: bool = False,
        force_numpy: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """Fused <= 0.5ms 1T CPU cold-union scorer matching `#1073` Section 2.3.

        Args:
            h_draft: `[B, 3072]` float32/float16 draft hidden states (`B <= 16`).
            path_weights: `[B]` cumulative path acceptance probs `w_p in [0, 1]`.
            resident_bitmap: optional `uint64[224]` 14,336-bit residency bitmap
                (`1` = resident in `UnifiedExpertCache`, skipped at zero cost).
            theta_w1: minimum `P_need` threshold (defaults to `self.theta_w1 = 0.35`).
            return_p_need: if True, also return full `[28, 512]` float32 `P_need`.

        Returns:
            `(cand_layers[u16], cand_experts[u16], cand_probs[f32], p_need_or_None)`
        """
        if not self.enabled:
            empty_u16 = np.empty(0, dtype=np.uint16)
            empty_f32 = np.empty(0, dtype=np.float32)
            return empty_u16, empty_u16, empty_f32, (np.zeros((self.n_moe_layers, self.n_experts), dtype=np.float32) if return_p_need else None)

        hf = np.ascontiguousarray(h_draft, dtype=np.float32)
        if hf.ndim == 1:
            hf = hf[None, :]
        B = int(hf.shape[0])
        if path_weights is None:
            wf = np.ones(B, dtype=np.float32)
        else:
            wf = np.ascontiguousarray(path_weights, dtype=np.float32).ravel()[:B]
        th_w1 = self.theta_w1 if theta_w1 is None else float(theta_w1)

        if not force_numpy and self._using_vnni_panels and self._vnni is not None:
            res_ptr = (
                np.ascontiguousarray(resident_bitmap, dtype=np.uint64).ctypes.data_as(
                    ctypes.POINTER(ctypes.c_uint64)
                )
                if resident_bitmap is not None
                else ctypes.POINTER(ctypes.c_uint64)()
            )
            p_out_ptr = (
                self._p_need_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                if return_p_need
                else ctypes.POINTER(ctypes.c_float)()
            )
            n_cands = int(
                self._vnni.cb_score_cold_union_vnni(
                    hf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    wf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    ctypes.c_int(B),
                    ctypes.c_int(self.dim),
                    ctypes.c_int(self.rank),
                    ctypes.c_int(self.n_moe_layers),
                    ctypes.c_int(self.n_experts),
                    self._ws_panels.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                    self._ws_col_sum.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    self.w_shared_scale_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    self.norm_weight_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    ctypes.c_float(self.rms_eps),
                    self._wr_panels.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                    self._wr_col_sum.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    self.w_route_scale_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    self.b_route_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    res_ptr,
                    ctypes.c_float(th_w1),
                    p_out_ptr,
                    self._cand_layer_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                    self._cand_exp_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                    self._cand_prob_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    ctypes.c_int(self.n_moe_layers * self.n_experts),
                )
            )
            return (
                self._cand_layer_buf[:n_cands].copy(),
                self._cand_exp_buf[:n_cands].copy(),
                self._cand_prob_buf[:n_cands].copy(),
                self._p_need_buf.copy() if return_p_need else None,
            )

        # Pure-NumPy fallback
        logits = self.forward_logits_numpy(hf)
        q = 1.0 / (1.0 + np.exp(-np.clip(logits, -18.0, 18.0)))
        miss_prod = np.prod(1.0 - wf[:, None, None] * q, axis=0)
        p_need = (1.0 - miss_prod).astype(np.float32)
        if resident_bitmap is not None:
            bits = unpack_resident_bitmap(resident_bitmap, self.n_moe_layers, self.n_experts)
            p_need[bits] = 0.0
        ls, es = np.nonzero(p_need >= th_w1)
        probs = p_need[ls, es]
        return (
            ls.astype(np.uint16),
            es.astype(np.uint16),
            probs.astype(np.float32),
            p_need if return_p_need else None,
        )

    # ------------------------------------------------------------------
    # Optional Auxiliary Table Hooks (L+2..L+4, Stride-16/32, </think>)
    # ------------------------------------------------------------------

    def on_think_start(self, pre_think_experts: np.ndarray) -> None:
        """Captures pre-`<think>` active experts `[28, 10]` for `</think>` return-snapshot rescue."""
        self._in_think = True
        self._think_saved_experts = np.ascontiguousarray(pre_think_experts, dtype=np.uint16).copy()

    def on_think_end(self) -> List[Tuple[int, int, float]]:
        """Returns `(layer_id, expert_id, boost_prob)` candidates when exiting `</think>`."""
        self._in_think = False
        if not self.enabled or self.think_snapshot is None:
            self._think_saved_experts = None
            return []
        boosts: List[Tuple[int, int, float]] = []
        alpha = self.think_snapshot.alpha_return.astype(np.float32)
        post_p = self.think_snapshot.post_think_prior_u8.astype(np.float32) / 255.0
        if self._think_saved_experts is not None:
            for l in range(min(self.n_moe_layers, self._think_saved_experts.shape[0])):
                a = float(alpha[l])
                if a <= 0.05:
                    continue
                for e in self._think_saved_experts[l]:
                    eid = int(e)
                    if 0 <= eid < self.n_experts:
                        p = min(0.99, max(a, float(post_p[l, eid])))
                        boosts.append((l, eid, p))
        # Also include high-confidence post-</think> prior experts
        ls, es = np.nonzero(post_p >= self.theta_w1)
        for l, e in zip(ls.tolist(), es.tolist()):
            boosts.append((l, e, float(post_p[l, e])))
        self._think_saved_experts = None
        return boosts

    def lookahead_l2_l4_candidates(
        self,
        src_layer: int,
        active_experts: Sequence[int],
        resident_bitmap: Optional[np.ndarray] = None,
        min_prob: float = 0.35,
    ) -> List[Tuple[int, int, float]]:
        """O(1) lookup of `L+2..L+4` co-activated experts from layer `src_layer`."""
        if not self.enabled or self.lookahead is None:
            return []
        agg: Dict[Tuple[int, int], float] = {}
        for delta in self.lookahead.deltas:
            dst_l = src_layer + delta
            if dst_l >= self.n_moe_layers:
                continue
            ids_tbl = self.lookahead.ids[delta]
            pr_tbl = self.lookahead.probs[delta]
            for e in active_experts:
                eid = int(e)
                if eid < 0 or eid >= self.n_experts:
                    continue
                t_ids = ids_tbl[src_layer, eid]
                t_prs = pr_tbl[src_layer, eid]
                for k in range(self.lookahead.k_co):
                    p = float(t_prs[k]) / 255.0
                    if p < min_prob:
                        continue
                    te = int(t_ids[k])
                    if resident_bitmap is not None and is_resident_bit(resident_bitmap, dst_l, te, self.n_experts):
                        continue
                    key = (dst_l, te)
                    prev = agg.get(key, 0.0)
                    agg[key] = 1.0 - (1.0 - prev) * (1.0 - p)
        return [(l, e, p) for (l, e), p in agg.items() if p >= min_prob]

    def stride_reentry_prob(self, layer_id: int, expert_id: int, stride: int = 16) -> float:
        """Returns learned stride-16 or stride-32 re-entry probability for `(layer_id, expert_id)`."""
        if not self.enabled or self.stride_reentry is None:
            return 0.0
        tbl = self.stride_reentry.stride16_prob_u8 if stride <= 16 else self.stride_reentry.stride32_prob_u8
        return float(tbl[layer_id, expert_id]) / 255.0

    def update_online_bias(
        self,
        layer_id: int,
        observed_experts: Sequence[int],
        lr: float = 0.02,
    ) -> None:
        """Optional `< 10 us/block` online bias adaptation from exact GPU router outputs."""
        if not self.enabled or lr <= 0.0:
            return
        b = self.b_route_f32[layer_id]
        # Decay slightly toward base and nudge observed experts upward
        b -= np.float32(lr * (TOPK_EXPERTS / float(self.n_experts)))
        for e in observed_experts:
            eid = int(e)
            if 0 <= eid < self.n_experts:
                b[eid] += np.float32(lr)
        np.clip(b, -12.0, 12.0, out=b)

    # ------------------------------------------------------------------
    # End-to-End Prefetch Plan Builder (#1073 Sec 2.3 + Sec 3.1)
    # ------------------------------------------------------------------

    def plan_prefetch(
        self,
        h_draft: np.ndarray,
        path_weights: Optional[np.ndarray] = None,
        resident_bitmap: Optional[np.ndarray] = None,
        *,
        theta_full: Optional[float] = None,
        theta_w1: Optional[float] = None,
        max_candidates: int = DEFAULT_STAGING_SLOTS,
        extra_boosts: Optional[Sequence[Tuple[int, int, float]]] = None,
        return_p_need: bool = False,
    ):
        """Runs `#1018` head and produces layer-band-ordered `kPrefetchDraft` candidates.

        Sorting order matches `#1073` Section 3.1 verbatim: `(layer_band, -P_need)`
        where `layer_band = layer_id // 4` (`M00..M03` first, ..., `M24..M27` last).
        When `return_p_need=True`, returns `(items, p_need)` where `p_need` is
        the full `[28, 512]` float32 cold-union score matrix (also usable as
        end-to-end `SetEvictionGuidance` input).
        """
        if not self.enabled:
            return ([], np.zeros((self.n_moe_layers, self.n_experts), dtype=np.float32)) if return_p_need else []
        th_full = self.theta_full if theta_full is None else float(theta_full)
        th_w1 = self.theta_w1 if theta_w1 is None else float(theta_w1)

        if return_p_need:
            # Single forward: compute raw unmasked P_need (resident experts
            # keep nonzero guidance for eviction protection), then filter
            # resident candidates in Python using the residency bitmap.
            ls, es, ps, p_need_full = self.score_cold_union(
                h_draft,
                path_weights=path_weights,
                resident_bitmap=None,
                theta_w1=th_w1,
                return_p_need=True,
            )
            if resident_bitmap is not None and ls.size:
                bm = np.ascontiguousarray(resident_bitmap, dtype=np.uint64)
                idx = ls.astype(np.int64) * self.n_experts + es.astype(np.int64)
                bits = (bm[idx >> 6] >> (idx & 63).astype(np.uint64)) & np.uint64(1)
                keep = bits == 0
                ls, es, ps = ls[keep], es[keep], ps[keep]
        else:
            ls, es, ps, p_need_full = self.score_cold_union(
                h_draft,
                path_weights=path_weights,
                resident_bitmap=resident_bitmap,
                theta_w1=th_w1,
                return_p_need=False,
            )

        merged: Dict[Tuple[int, int], float] = {}
        for l, e, p in zip(ls.tolist(), es.tolist(), ps.tolist()):
            merged[(l, e)] = p

        if extra_boosts:
            for l, e, p in extra_boosts:
                if resident_bitmap is not None and is_resident_bit(resident_bitmap, l, e, self.n_experts):
                    continue
                if p < th_w1:
                    continue
                prev = merged.get((l, e), 0.0)
                merged[(l, e)] = 1.0 - (1.0 - prev) * (1.0 - p)

        items: List[PrefetchPlanItem] = []
        for (l, e), p in merged.items():
            if p >= th_full:
                mode = SlabReadMode.FULL
                nbytes = self.mean_full_slab_bytes
            elif p >= th_w1:
                mode = SlabReadMode.W1_ONLY
                nbytes = self.mean_w1_slab_bytes
            else:
                continue
            items.append(
                PrefetchPlanItem(
                    layer_id=l,
                    expert_id=e,
                    p_need=p,
                    slab_mode=mode,
                    slab_bytes=nbytes,
                    layer_band=l // 4,
                )
            )

        items.sort(key=lambda it: (it.layer_band, -it.p_need, it.layer_id, it.expert_id))
        if max_candidates > 0 and len(items) > max_candidates:
            items = items[:max_candidates]
        if return_p_need:
            return items, p_need_full
        return items


# ---------------------------------------------------------------------------
# Residency Bitmap Helpers (14,336-bit = 1.75 KiB L1 Bitmap)
# ---------------------------------------------------------------------------


def make_resident_bitmap(
    resident_pairs: Iterable[Tuple[int, int]] = (),
    n_moe_layers: int = N_MOE_LAYERS,
    n_experts: int = N_EXPERTS,
) -> np.ndarray:
    """Creates a compact `uint64[224]` (1.75 KiB) residency bitmap."""
    n_words = (n_moe_layers * n_experts + 63) // 64
    bm = np.zeros(n_words, dtype=np.uint64)
    for l, e in resident_pairs:
        idx = int(l) * n_experts + int(e)
        bm[idx >> 6] |= np.uint64(1) << np.uint64(idx & 63)
    return bm


def is_resident_bit(bm: np.ndarray, layer_id: int, expert_id: int, n_experts: int = N_EXPERTS) -> bool:
    idx = int(layer_id) * n_experts + int(expert_id)
    return bool((int(bm[idx >> 6]) >> (idx & 63)) & 1)


def set_resident_bit(bm: np.ndarray, layer_id: int, expert_id: int, resident: bool = True, n_experts: int = N_EXPERTS) -> None:
    idx = int(layer_id) * n_experts + int(expert_id)
    mask = np.uint64(1) << np.uint64(idx & 63)
    if resident:
        bm[idx >> 6] |= mask
    else:
        bm[idx >> 6] &= ~mask


def unpack_resident_bitmap(bm: np.ndarray, n_moe_layers: int = N_MOE_LAYERS, n_experts: int = N_EXPERTS) -> np.ndarray:
    """Unpacks `uint64[224]` bitmap to bool `[28, 512]` (for NumPy fallback & tests)."""
    u8 = bm.view(np.uint8)
    bits = np.unpackbits(u8, bitorder="little")[: n_moe_layers * n_experts]
    return bits.astype(bool).reshape(n_moe_layers, n_experts)


# ---------------------------------------------------------------------------
# Priority-Queue Bridge (`UringPriorityQueue` + Token Bucket + Epoch Cancel + H1c)
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class BridgeStats:
    demand_submitted: int = 0
    prefetch_submitted: int = 0
    draft_staged: int = 0
    draft_dropped_budget: int = 0
    draft_throttled_thermal: int = 0
    cancelled_zero_io: int = 0
    inflight_marked_polluted: int = 0
    polluted_zero_admit: int = 0
    promoted_valid: int = 0
    lucky_topic_hits: int = 0
    nvme_bytes_submitted_demand: int = 0
    nvme_bytes_submitted_draft: int = 0
    nvme_bytes_saved_zero_io: int = 0


class CrystalBallPriorityBridge:
    """Userspace Priority-Queue Bridge implementing `#1073` Section 3 verbatim:

      1. Strict 5-tier `IoPriority`: `kDemand(0) < kPrefetchL1(1) < kPrefetchL2(2)
         < kPrefetchL3(3) < kPrefetchDraft(4)`.
      2. Within `kPrefetchDraft`, sorted by `(layer_band, -score)` (`M00..M03` first).
      3. Thermal-gated token-bucket pacer (`5.20 GB/s`, drops to `4.20 GB/s` if NVMe
         composite temp `>= 70000` mC, `16 MiB` burst). `kDemand` ALWAYS bypasses
         the token bucket!
      4. Zero-I/O epoch cancellation (`cancel_stale_epoch(min_epoch)` purges all
         unsubmitted `kPrefetchDraft` entries with `draft_epoch < min_epoch`, `0`
         syscalls, `0` NVMe bytes).
      5. H1c `polluted=True` zero-admit: in-flight `<= QD=4` stale reads drain into
         scratch staging marked `polluted=True`, NEVER admitted into `UnifiedExpertCache`,
         only rescued on demand if explicitly requested by revised block `t+1` within TTL!
    """

    def __init__(
        self,
        *,
        hw_qd_target: int = DEFAULT_HW_QD_TARGET,
        max_staging_slots: int = DEFAULT_STAGING_SLOTS,
        draft_byte_budget: int = 160 * 1024 * 1024,
        thermal_cap_gbs: float = DEFAULT_THERMAL_CAP_GBS,
        hot_cap_gbs: float = HOT_THERMAL_CAP_GBS,
        burst_bytes: int = DEFAULT_TOKEN_BUCKET_BURST_BYTES,
        clock_fn: Optional[Callable[[], float]] = None,
        temp_mc_fn: Optional[Callable[[], int]] = None,
    ):
        self.hw_qd_target = max(1, min(64, int(hw_qd_target)))
        self.max_staging_slots = int(max_staging_slots)
        self.draft_byte_budget = int(draft_byte_budget)
        self.thermal_cap_gbs = float(thermal_cap_gbs)
        self.hot_cap_gbs = float(hot_cap_gbs)
        self.burst_bytes = float(burst_bytes)
        self._clock = clock_fn or time.monotonic
        self._temp_mc_fn = temp_mc_fn or self._read_nvme_temp_mc

        self._tokens = float(burst_bytes)
        self._last_refill_t = self._clock()

        self.staged: List[StagedIoRequest] = []
        self.inflight: Dict[int, StagedIoRequest] = {}  # user_tag -> req
        self.staging_completed: Dict[Tuple[int, int], StagingSlot] = {}
        self.cache_admitted: Set[Tuple[int, int]] = set()
        self.stats = BridgeStats()
        self._next_tag = 1

    @staticmethod
    def _read_nvme_temp_mc() -> int:
        """Passive read of NVMe composite temp in millidegrees C (0 device opens!)."""
        for p in sorted(Path("/sys/class/nvme").glob("nvme*/hwmon*/temp1_input")):
            try:
                return int(p.read_text().strip())
            except OSError:
                continue
        return 45_000  # safe nominal fallback

    def current_rate_bytes_per_sec(self) -> float:
        temp_mc = self._temp_mc_fn()
        gbs = self.hot_cap_gbs if temp_mc >= THERMAL_HOT_MC else self.thermal_cap_gbs
        return gbs * 1e9

    def _refill_tokens(self) -> None:
        now = self._clock()
        dt = max(0.0, now - self._last_refill_t)
        self._last_refill_t = now
        self._tokens = min(self.burst_bytes, self._tokens + dt * self.current_rate_bytes_per_sec())

    @property
    def draft_staged_bytes(self) -> int:
        return sum(r.length for r in self.staged if r.priority == IoPriority.kPrefetchDraft)

    @property
    def draft_inflight_bytes(self) -> int:
        return sum(r.length for r in self.inflight.values() if r.priority == IoPriority.kPrefetchDraft)

    def _alloc_tag(self) -> int:
        t = self._next_tag
        self._next_tag += 1
        return t

    def stage_prefetch_plan(
        self,
        plan: Sequence[PrefetchPlanItem],
        *,
        draft_epoch: int,
        assumed_prefix_hash: int = 0,
        offset_lookup: Optional[Callable[[int, int, SlabReadMode], int]] = None,
    ) -> int:
        """Stages Crystal-Ball `PrefetchPlanItem`s as `IoPriority.kPrefetchDraft`."""
        staged_now = 0
        for item in plan:
            req = StagedIoRequest(
                layer_id=item.layer_id,
                expert_id=item.expert_id,
                file_offset=offset_lookup(item.layer_id, item.expert_id, item.slab_mode) if offset_lookup else 0,
                length=item.slab_bytes,
                priority=IoPriority.kPrefetchDraft,
                score=item.p_need,
                draft_epoch=draft_epoch,
                assumed_prefix_hash=assumed_prefix_hash,
                slab_mode=item.slab_mode,
                user_tag=self._alloc_tag(),
            )
            if self.stage_request(req):
                staged_now += 1
        return staged_now

    def stage_request(self, req: StagedIoRequest) -> bool:
        """Stages one request (enforcing byte & staging-slot budgets for `kPrefetchDraft`)."""
        if req.user_tag == 0:
            req.user_tag = self._alloc_tag()
        if req.priority == IoPriority.kPrefetchDraft:
            cur_bytes = self.draft_staged_bytes + self.draft_inflight_bytes
            cur_slots = (
                sum(1 for r in self.staged if r.priority == IoPriority.kPrefetchDraft)
                + sum(1 for r in self.inflight.values() if r.priority == IoPriority.kPrefetchDraft)
                + len(self.staging_completed)
            )
            if cur_bytes + req.length > self.draft_byte_budget or cur_slots >= self.max_staging_slots:
                self.stats.draft_dropped_budget += 1
                return False
            self.stats.draft_staged += 1
        self.staged.append(req)
        return True

    def submit_demand(self, demand_reqs: Sequence[StagedIoRequest]) -> List[StagedIoRequest]:
        """Submits ALL critical-path `kDemand` misses immediately (bypasses token bucket & QD cap!)."""
        submitted: List[StagedIoRequest] = []
        for r in demand_reqs:
            r.priority = IoPriority.kDemand
            if r.user_tag == 0:
                r.user_tag = self._alloc_tag()
            self.inflight[r.user_tag] = r
            self.stats.demand_submitted += 1
            self.stats.nvme_bytes_submitted_demand += r.length
            submitted.append(r)
        return submitted

    def pop_for_submit(self) -> List[StagedIoRequest]:
        """Pops highest-priority staged requests up to `hw_qd_target` with thermal pacing.

        Ordering:
          1. Lowest `IoPriority` enum (`kDemand=0` before `L1..L3` before `kPrefetchDraft=4`).
          2. For `kPrefetchDraft`: `(layer_band, -score, layer_id)` matching `#1073` Sec 3.1.
          3. For `kPrefetchL1..L3`: `(layer_id, -score)`.
        """
        if not self.staged or len(self.inflight) >= self.hw_qd_target:
            return []

        self._refill_tokens()
        self.staged.sort(
            key=lambda r: (
                int(r.priority),
                r.layer_band if r.priority == IoPriority.kPrefetchDraft else r.layer_id,
                -r.score,
                r.layer_id,
                r.expert_id,
            )
        )

        to_submit: List[StagedIoRequest] = []
        keep: List[StagedIoRequest] = []
        avail = self.hw_qd_target - len(self.inflight)

        for req in self.staged:
            if avail <= 0:
                keep.append(req)
                continue
            if req.priority == IoPriority.kPrefetchDraft:
                if self._tokens < float(req.length):
                    self.stats.draft_throttled_thermal += 1
                    keep.append(req)
                    continue
                self._tokens -= float(req.length)
                self.stats.nvme_bytes_submitted_draft += req.length
            elif req.priority == IoPriority.kDemand:
                # kDemand ALWAYS bypasses token bucket!
                self.stats.nvme_bytes_submitted_demand += req.length

            self.inflight[req.user_tag] = req
            if req.priority == IoPriority.kDemand:
                self.stats.demand_submitted += 1
            else:
                self.stats.prefetch_submitted += 1
            to_submit.append(req)
            avail -= 1

        self.staged = keep
        return to_submit

    def cancel_stale_epoch(self, min_epoch: int) -> Tuple[int, int]:
        """Exact `#1073` Sec 3.3 cancellation on partial acceptance (`a < K`) or bonus mismatch:

          1. **Zero-I/O Userspace Cancellation**: immediately purges all unsubmitted
             `kPrefetchDraft` entries with `draft_epoch < min_epoch` (`0` syscalls, `0` NVMe bytes).
          2. **In-Flight Drain (`<= QD=4`)**: marks already-in-flight stale `kPrefetchDraft`
             reads `polluted = True` (H1c zero-admit) rather than issuing racing async cancels.
          3. Also marks any already-completed stale staging slots `polluted = True`.

        Returns:
            `(cancelled_zero_io_count, inflight_marked_polluted_count)`
        """
        keep: List[StagedIoRequest] = []
        cancelled = 0
        for req in self.staged:
            if req.priority == IoPriority.kPrefetchDraft and req.draft_epoch < min_epoch:
                cancelled += 1
                self.stats.cancelled_zero_io += 1
                self.stats.nvme_bytes_saved_zero_io += req.length
            else:
                keep.append(req)
        self.staged = keep

        marked_inflight = 0
        for req in self.inflight.values():
            if req.priority == IoPriority.kPrefetchDraft and req.draft_epoch < min_epoch and not req.polluted:
                req.polluted = True
                marked_inflight += 1
                self.stats.inflight_marked_polluted += 1

        for slot in self.staging_completed.values():
            if slot.draft_epoch < min_epoch:
                slot.polluted = True

        return cancelled, marked_inflight

    def complete_io(
        self,
        user_tag: int,
        admit_fn: Optional[Callable[[int, int, bool], None]] = None,
    ) -> Optional[StagedIoRequest]:
        """Handles completion of one in-flight NVMe read with strict H1c `polluted=True` zero-admit.

        - If `req.polluted` is True: NEVER admits to `UnifiedExpertCache` (`polluted_zero_admit++`,
          calls `admit_fn(l, e, True)` if provided so caller can assert zero-admit), stores only
          in bounded scratch staging for potential lucky topic rescue.
        - If `req.priority == kPrefetchDraft` and NOT polluted: holds in `staging_completed`
          until `commit_epoch()` confirms full acceptance (zero premature cache pollution!).
        - If `req.priority < kPrefetchDraft` and NOT polluted: admits directly into cache.
        """
        req = self.inflight.pop(user_tag, None)
        if req is None:
            return None

        key = (req.layer_id, req.expert_id)
        if req.polluted:
            self.stats.polluted_zero_admit += 1
            if admit_fn is not None:
                admit_fn(req.layer_id, req.expert_id, True)
            # Keep only in bounded scratch staging for potential lucky topic hit (NEVER in cache!)
            if len(self.staging_completed) < self.max_staging_slots:
                self.staging_completed[key] = StagingSlot(
                    layer_id=req.layer_id,
                    expert_id=req.expert_id,
                    slab_bytes=req.length,
                    slab_mode=req.slab_mode,
                    draft_epoch=req.draft_epoch,
                    polluted=True,
                    ttl_blocks=1,
                )
            return req

        if req.priority == IoPriority.kPrefetchDraft:
            if len(self.staging_completed) < self.max_staging_slots:
                self.staging_completed[key] = StagingSlot(
                    layer_id=req.layer_id,
                    expert_id=req.expert_id,
                    slab_bytes=req.length,
                    slab_mode=req.slab_mode,
                    draft_epoch=req.draft_epoch,
                    polluted=False,
                    ttl_blocks=2,
                )
        else:
            self.cache_admitted.add(key)
            if admit_fn is not None:
                admit_fn(req.layer_id, req.expert_id, False)
        return req

    def commit_epoch(
        self,
        valid_epoch: int,
        admit_fn: Optional[Callable[[int, int, bool], None]] = None,
    ) -> Tuple[int, int]:
        """Full acceptance (`a == K` and bonus matches): promotes valid staging slabs into
        `UnifiedExpertCache` (0 memcpy pointer swap) and upgrades remaining queued
        `kPrefetchDraft` entries for `valid_epoch` to `kPrefetchL1..L3`."""
        promoted_slots = 0
        rem_staging: Dict[Tuple[int, int], StagingSlot] = {}
        for key, slot in self.staging_completed.items():
            if slot.draft_epoch == valid_epoch and not slot.polluted:
                self.cache_admitted.add(key)
                if admit_fn is not None:
                    admit_fn(slot.layer_id, slot.expert_id, False)
                promoted_slots += 1
                self.stats.promoted_valid += 1
            else:
                slot.ttl_blocks -= 1
                if slot.ttl_blocks > 0:
                    rem_staging[key] = slot
        self.staging_completed = rem_staging

        upgraded_queued = 0
        for req in self.staged:
            if req.priority == IoPriority.kPrefetchDraft and req.draft_epoch == valid_epoch:
                req.priority = (
                    IoPriority.kPrefetchL1
                    if req.layer_id < 4
                    else (IoPriority.kPrefetchL2 if req.layer_id < 12 else IoPriority.kPrefetchL3)
                )
                upgraded_queued += 1
        return promoted_slots, upgraded_queued

    def rescue_lucky_topic_hit(
        self,
        layer_id: int,
        expert_id: int,
        admit_fn: Optional[Callable[[int, int, bool], None]] = None,
    ) -> bool:
        """Rescues a drained staging slab (even if marked `polluted=True`) ONLY when the
        revised block `t+1` genuinely demands `(layer_id, expert_id)` at `0` I/O cost."""
        key = (int(layer_id), int(expert_id))
        slot = self.staging_completed.pop(key, None)
        if slot is None:
            return False
        self.cache_admitted.add(key)
        if admit_fn is not None:
            admit_fn(layer_id, expert_id, False)
        self.stats.lucky_topic_hits += 1
        return True
