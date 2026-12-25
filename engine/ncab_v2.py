"""NCAB v2 (CG-NPA-RMD) canonical wire format + bit-exact CPU reference.

Single source of truth for the NCAB v2 binary layout, shared by:
  - scripts/extract_abliterate.py (offline extraction + writer)
  - engine/archive.py (load_abliteration_file loader)
  - engine/model_engine.py (upload + cpu_mock reference apply)
  - runtime/ncab_v2.h (C mirror, verified by cross-language roundtrip tests)

Layout (little-endian, 64 B aligned, CRC32 over full file), from
results/INFERENCE_REFUSAL_STEERING_2026.md section 6.1.C:
  - 64 B global header: magic b"NCAB\\x00\\x00\\x00\\x02", version 2,
    n_total_blocks = 44 (logical blocks 0..43, NOT 72 sublayers), flags,
    toc/data offsets, file CRC32, 12 B truncated model SHA-256.
  - K x 128 B per-active-block descriptors (block_idx, sub_idx audit, rank,
    norm_preserve, det/basis offsets, tau_ref, tau_harm, alpha, ramp_width,
    read_w[3], benign_p9995, b_anchor[3][4], reserved) - directly uploadable
    to a GPU constant buffer.
  - 64 B-aligned data section per block: D_det[2, dim] bf16 (d_ref, d_harm)
    + U[3, rank, dim] bf16. K=6, rank=3, dim=3072 -> exactly 406,336 B
    (396.8 KiB, <= 512 KiB hard cap).

Steering math (mirrors kernels/gpu/nc16_abliterate_v2.loom and
runtime/ncab_v2.h ncab_v2_apply_cpu):
  stage 0 (read-only): hbar = sum_s read_w[s] * S[s]; z_ref = d_ref.hbar /
  max(||hbar||, 1e-6); z_harm likewise. fire = z_ref > tau_ref (mode 2) or
  z_ref > tau_ref AND z_harm < tau_harm (mode 1). Closed gate -> 0 writes,
  exact 0.0 ULP bit-for-bit pass-through.
  stage 1 (open gate only): per stream s, h' = h - sum_k gamma *
  max(0, p_k - b_anchor[s,k]) * u_k with exact L2 norm preservation and
  bf16 RNE writeback matching WriteStreams precision.

Strictly CPU / host code: never opens /dev/kfd or /dev/accel/*.
"""

from __future__ import annotations

import hashlib
import math
import struct
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Wire format constants (mirror runtime/ncab_v2.h)
# ---------------------------------------------------------------------------

NCAB_V2_MAGIC = b"NCAB\x00\x00\x00\x02"
NCAB_V2_VERSION = 2
NCAB_V2_HEADER_FMT = "<8sIIIIIIIIIII12s"
NCAB_V2_HEADER_BYTES = struct.calcsize(NCAB_V2_HEADER_FMT)  # 64
NCAB_V2_BLOCK_DESC_FMT = "<6I8f12f6I"
NCAB_V2_BLOCK_DESC_BYTES = struct.calcsize(NCAB_V2_BLOCK_DESC_FMT)  # 128
NCAB_V2_ALIGN = 64
NCAB_V2_MAX_BLOCKS = 44          # logical blocks 0..43
NCAB_V2_MAX_RANK = 4
NCAB_V2_N_STREAMS = 3
NCAB_V2_MAX_FILE_BYTES = 512 * 1024

NCAB_V2_FLAG_NORM_PRESERVE = 1 << 0
NCAB_V2_FLAG_DEFAULT_OFF = 1 << 1
NCAB_V2_FLAG_HAS_HARM_GUARD = 1 << 2
NCAB_V2_FLAG_BF16_ROUND_OUT = 1 << 3

NCAB_V2_MODE_OFF = 0
NCAB_V2_MODE_FALSE_REFUSAL = 1   # z_ref > tau_ref AND z_harm < tau_harm
NCAB_V2_MODE_FULL_SUPPRESS = 2   # z_ref > tau_ref only

# Mid-upper decision window (doc section 5): stem 0..4 and deep tail 35..43
# are FORBIDDEN for steering; candidates probe 15..34, the default active
# set {19, 23, 24, 28, 29, 33} lies inside the 18..33 target band.
NCAB_V2_STEER_WINDOW = (15, 34)
NCAB_V2_DEFAULT_BLOCKS = (19, 23, 24, 28, 29, 33)
NCAB_V2_DEFAULT_RANK = 3
NCAB_V2_DEFAULT_DIM = 3072

# Exact file size for the default K=6, rank=3, dim=3072 layout.
NCAB_V2_DEFAULT_FILE_BYTES = 406_336  # 396.8 KiB

assert NCAB_V2_HEADER_BYTES == 64
assert NCAB_V2_BLOCK_DESC_BYTES == 128


# ---------------------------------------------------------------------------
# Exact BF16 helpers (identical to runtime/ncab_v2.h and the loom IR
# @nc16_bf16_round helper: round-to-nearest-even)
# ---------------------------------------------------------------------------


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even FP32 -> BF16 uint16."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    rounding = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    return ((u32 + rounding) >> np.uint32(16)).astype(np.uint16)


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    """Exact BF16 uint16 -> FP32."""
    u32 = np.asarray(u16, dtype=np.uint16).astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def bf16_round_f32(arr: np.ndarray) -> np.ndarray:
    """BF16 RNE round-trip: FP32 -> BF16 -> FP32 (0-ULP rounding step)."""
    return bf16_u16_to_f32(f32_to_bf16_u16(arr))


def align_up(value: int, alignment: int = NCAB_V2_ALIGN) -> int:
    return (value + alignment - 1) & ~(alignment - 1)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NCABv2BlockEntry:
    """One active block's calibrated NCAB v2 steering parameters."""

    block_idx: int                # 0..43 logical block (NOT sublayer)
    sub_idx: int                  # informational audit (0..71)
    rank: int                     # 1..4
    norm_preserve: int            # 0 or 1
    tau_ref: float                # refusal-trigger cosine threshold
    tau_harm: float               # harmfulness guard threshold (mode 1)
    alpha: float                  # steering scale
    ramp_width: float             # soft ramp width (0.0 = hard step)
    read_w: Tuple[float, float, float]  # sigmoid(next_block.read_logit)
    benign_p9995: float           # audit metric
    b_anchor: np.ndarray          # [3, 4] float32 ACE benign anchors
    det_bf16: np.ndarray          # [2, dim] uint16 (d_ref, d_harm)
    basis_bf16: np.ndarray        # [3, rank, dim] uint16
    # Audit-only fields (not serialized):
    det_f32: Optional[np.ndarray] = None    # [2, dim] float32
    basis_f32: Optional[np.ndarray] = None   # [3, rank, dim] float32
    auroc_ref: float = 0.0
    f1_harm: float = 0.0
    orthonorm_err: float = 0.0
    abs_cos_max: float = 0.0      # max |cos(basis, abstention dirs)| pre-quant
    whiten_ratio: float = 0.0     # max u^T Sigma_cap u / avg eigenvalue


@dataclass(frozen=True)
class NCABv2Table:
    """A loaded or freshly extracted NCAB v2 table."""

    n_total_blocks: int
    n_streams: int
    dim: int
    max_rank: int
    flags: int
    model_hash_lo: bytes
    blocks: Tuple[NCABv2BlockEntry, ...]

    def get_block(self, block_idx: int) -> Optional[NCABv2BlockEntry]:
        for e in self.blocks:
            if e.block_idx == block_idx:
                return e
        return None


# ---------------------------------------------------------------------------
# Model hash (wrong-model load protection)
# ---------------------------------------------------------------------------


def compute_model_hash_lo(dim: int = NCAB_V2_DEFAULT_DIM,
                          n_total_blocks: int = NCAB_V2_MAX_BLOCKS,
                          pattern: Optional[str] = None) -> bytes:
    """12 B truncated SHA-256 of the model schedule/config."""
    if pattern is None:
        try:
            from engine.config import HYBRID_LAYER_PATTERN

            pattern = HYBRID_LAYER_PATTERN
        except Exception:
            pattern = "unknown-pattern"
    h = hashlib.sha256()
    h.update(b"ncab-v2-model\x00")
    h.update(pattern.encode("utf-8"))
    h.update(struct.pack("<II", int(dim), int(n_total_blocks)))
    return h.digest()[:12]


def default_block_sub_map() -> Dict[int, int]:
    """block_idx -> first sub_idx audit mapping from the real 72/44 schedule."""
    out: Dict[int, int] = {}
    try:
        from engine.config import parse_layer_schedule

        for spec in parse_layer_schedule():
            b = int(spec.block_idx)
            if b not in out or int(spec.sub_idx) < out[b]:
                out[b] = int(spec.sub_idx)
    except Exception:
        pass
    return out


# ---------------------------------------------------------------------------
# Size accounting
# ---------------------------------------------------------------------------


def estimate_ncab_v2_size(*, n_active_blocks: int, rank: int, dim: int,
                          n_streams: int = NCAB_V2_N_STREAMS) -> int:
    toc_end = NCAB_V2_HEADER_BYTES + n_active_blocks * NCAB_V2_BLOCK_DESC_BYTES
    data_offset = align_up(toc_end, NCAB_V2_ALIGN)
    det_bytes = align_up(2 * dim * 2, NCAB_V2_ALIGN)
    basis_bytes = align_up(n_streams * rank * dim * 2, NCAB_V2_ALIGN)
    return data_offset + n_active_blocks * (det_bytes + basis_bytes)


def check_steer_window(block_idx: int) -> None:
    lo, hi = NCAB_V2_STEER_WINDOW
    if not (0 <= int(block_idx) < NCAB_V2_MAX_BLOCKS):
        raise ValueError(f"block_idx {block_idx} out of range 0..{NCAB_V2_MAX_BLOCKS - 1}")
    if not (lo <= int(block_idx) <= hi):
        raise ValueError(
            f"block_idx {block_idx} outside the mid-upper steer window {lo}..{hi} "
            "(stem 0..4 and deep tail 35..43 are forbidden)"
        )


# ---------------------------------------------------------------------------
# Binary writer
# ---------------------------------------------------------------------------


def write_ncab_v2_binary(table: NCABv2Table, output_path: Path | str, *,
                         max_bytes: int = NCAB_V2_MAX_FILE_BYTES) -> int:
    """Serialize an NCABv2Table to the NCAB v2 binary wire format."""
    blocks = list(table.blocks)
    k = len(blocks)
    if k < 1:
        raise ValueError("NCAB v2 table has no active blocks")
    for e in blocks:
        check_steer_window(e.block_idx)
        if not (1 <= e.rank <= table.max_rank):
            raise ValueError(f"block {e.block_idx}: rank {e.rank} invalid")
    data_offset = align_up(NCAB_V2_HEADER_BYTES + k * NCAB_V2_BLOCK_DESC_BYTES,
                           NCAB_V2_ALIGN)

    toc_buf = bytearray()
    data_buf = bytearray()
    cur_off = data_offset
    for e in blocks:
        det = np.ascontiguousarray(e.det_bf16, dtype="<u2")
        bas = np.ascontiguousarray(e.basis_bf16, dtype="<u2")
        if det.shape != (2, table.dim):
            raise ValueError(f"block {e.block_idx}: det shape {det.shape}")
        if bas.shape != (table.n_streams, e.rank, table.dim):
            raise ValueError(f"block {e.block_idx}: basis shape {bas.shape}")
        anchor = np.ascontiguousarray(e.b_anchor, dtype="<f4").ravel()
        if anchor.shape != (12,):
            raise ValueError(f"block {e.block_idx}: b_anchor shape {e.b_anchor.shape}")
        det_off = cur_off
        cur_off += align_up(det.nbytes, NCAB_V2_ALIGN)
        bas_off = cur_off
        cur_off += align_up(bas.nbytes, NCAB_V2_ALIGN)
        toc_buf.extend(struct.pack(
            NCAB_V2_BLOCK_DESC_FMT,
            int(e.block_idx), int(e.sub_idx), int(e.rank), int(e.norm_preserve),
            int(det_off), int(bas_off),
            float(e.tau_ref), float(e.tau_harm), float(e.alpha),
            float(e.ramp_width),
            float(e.read_w[0]), float(e.read_w[1]), float(e.read_w[2]),
            float(e.benign_p9995),
            *[float(x) for x in anchor],
            0, 0, 0, 0, 0, 0,
        ))
        data_buf.extend(det.tobytes())
        data_buf.extend(b"\x00" * (align_up(det.nbytes, NCAB_V2_ALIGN) - det.nbytes))
        data_buf.extend(bas.tobytes())
        data_buf.extend(b"\x00" * (align_up(bas.nbytes, NCAB_V2_ALIGN) - bas.nbytes))

    toc_pad = b"\x00" * (data_offset - NCAB_V2_HEADER_BYTES - len(toc_buf))
    total_size = NCAB_V2_HEADER_BYTES + len(toc_buf) + len(toc_pad) + len(data_buf)
    if total_size > max_bytes:
        raise ValueError(f"NCAB v2 binary {total_size} B exceeds cap {max_bytes} B")

    flags = table.flags
    model_hash = bytes(table.model_hash_lo)
    if len(model_hash) != 12:
        raise ValueError("model_hash_lo must be exactly 12 bytes")

    def _pack_header(crc: int) -> bytes:
        return struct.pack(
            NCAB_V2_HEADER_FMT,
            NCAB_V2_MAGIC, NCAB_V2_VERSION, NCAB_V2_HEADER_BYTES,
            int(table.n_total_blocks), k, int(table.n_streams), int(table.dim),
            int(table.max_rank), int(flags), NCAB_V2_HEADER_BYTES,
            int(data_offset), int(crc), model_hash,
        )

    crc = zlib.crc32(_pack_header(0))
    crc = zlib.crc32(bytes(toc_buf), crc)
    crc = zlib.crc32(toc_pad, crc)
    crc = zlib.crc32(bytes(data_buf), crc) & 0xFFFFFFFF

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(_pack_header(crc))
        f.write(toc_buf)
        f.write(toc_pad)
        f.write(data_buf)
    return total_size


# ---------------------------------------------------------------------------
# Binary loader (CRC32 + model-hash + window validated)
# ---------------------------------------------------------------------------


def load_ncab_v2_binary(path: Path | str, *,
                        expect_model_hash_lo: Optional[bytes] = None
                        ) -> NCABv2Table:
    """Load and fully validate an NCAB v2 binary file."""
    blob = Path(path).read_bytes()
    if len(blob) < NCAB_V2_HEADER_BYTES:
        raise ValueError(f"file too small ({len(blob)} B < {NCAB_V2_HEADER_BYTES} B)")
    (magic, version, header_bytes, n_total_blocks, n_active, n_streams, dim,
     max_rank, flags, toc_offset, data_offset, stored_crc,
     model_hash) = struct.unpack_from(NCAB_V2_HEADER_FMT, blob, 0)

    if magic != NCAB_V2_MAGIC:
        raise ValueError(f"bad NCAB v2 magic: {magic!r}")
    if version != NCAB_V2_VERSION:
        raise ValueError(f"unsupported NCAB version: {version}")
    if header_bytes != NCAB_V2_HEADER_BYTES:
        raise ValueError(f"unexpected header_bytes: {header_bytes}")
    if n_total_blocks != NCAB_V2_MAX_BLOCKS:
        raise ValueError(f"n_total_blocks {n_total_blocks} != {NCAB_V2_MAX_BLOCKS}")
    if not (1 <= n_active <= 8):
        raise ValueError(f"n_active_blocks {n_active} out of range 1..8")
    if n_streams != NCAB_V2_N_STREAMS:
        raise ValueError(f"n_streams {n_streams} != {NCAB_V2_N_STREAMS}")
    if not (1 <= max_rank <= NCAB_V2_MAX_RANK):
        raise ValueError(f"max_rank {max_rank} out of range 1..{NCAB_V2_MAX_RANK}")
    if toc_offset != NCAB_V2_HEADER_BYTES:
        raise ValueError(f"unexpected toc_offset: {toc_offset}")
    if data_offset % NCAB_V2_ALIGN != 0:
        raise ValueError(f"unaligned data_offset: {data_offset}")
    if expect_model_hash_lo is not None and bytes(model_hash) != bytes(expect_model_hash_lo):
        raise ValueError("model hash mismatch (wrong-model load protection)")

    # CRC32 over the full file with the file_crc32 field (offset 48) zeroed.
    hdr_zero = bytearray(blob[:NCAB_V2_HEADER_BYTES])
    struct.pack_into("<I", hdr_zero, 48, 0)
    calc_crc = zlib.crc32(bytes(hdr_zero))
    calc_crc = zlib.crc32(blob[NCAB_V2_HEADER_BYTES:], calc_crc) & 0xFFFFFFFF
    if calc_crc != stored_crc:
        raise ValueError(
            f"CRC32 mismatch: stored=0x{stored_crc:08x} calc=0x{calc_crc:08x}"
        )

    entries = []
    for i in range(n_active):
        off = toc_offset + i * NCAB_V2_BLOCK_DESC_BYTES
        vals = struct.unpack_from(NCAB_V2_BLOCK_DESC_FMT, blob, off)
        (block_idx, sub_idx, rank, norm_preserve, det_off, bas_off,
         tau_ref, tau_harm, alpha, ramp_width, r0, r1, r2, p9995) = vals[:14]
        b_anchor = np.array(vals[14:26], dtype=np.float32).reshape(3, 4)
        check_steer_window(block_idx)
        if not (1 <= rank <= max_rank):
            raise ValueError(f"block {block_idx}: rank {rank} > max_rank {max_rank}")
        det_bytes = 2 * dim * 2
        bas_bytes = n_streams * rank * dim * 2
        if det_off % NCAB_V2_ALIGN != 0 or bas_off % NCAB_V2_ALIGN != 0:
            raise ValueError(f"block {block_idx}: unaligned data offsets")
        if det_off + det_bytes > len(blob) or bas_off + bas_bytes > len(blob):
            raise ValueError(f"block {block_idx}: data slice exceeds EOF")
        det_bf16 = np.frombuffer(blob, dtype="<u2", count=2 * dim,
                                 offset=det_off).reshape(2, dim).copy()
        basis_bf16 = np.frombuffer(blob, dtype="<u2",
                                   count=n_streams * rank * dim,
                                   offset=bas_off).reshape(n_streams, rank, dim).copy()
        entries.append(NCABv2BlockEntry(
            block_idx=int(block_idx), sub_idx=int(sub_idx), rank=int(rank),
            norm_preserve=int(norm_preserve), tau_ref=float(tau_ref),
            tau_harm=float(tau_harm), alpha=float(alpha),
            ramp_width=float(ramp_width), read_w=(float(r0), float(r1), float(r2)),
            benign_p9995=float(p9995), b_anchor=b_anchor,
            det_bf16=det_bf16, basis_bf16=basis_bf16,
        ))

    return NCABv2Table(
        n_total_blocks=int(n_total_blocks), n_streams=int(n_streams),
        dim=int(dim), max_rank=int(max_rank), flags=int(flags),
        model_hash_lo=bytes(model_hash), blocks=tuple(entries),
    )


# ---------------------------------------------------------------------------
# Bit-exact CPU reference (mirrors runtime/ncab_v2.h ncab_v2_apply_cpu and
# kernels/gpu/nc16_abliterate_v2.loom)
# ---------------------------------------------------------------------------


def apply_ncab_v2_hook(h: np.ndarray, entry: Optional[NCABv2BlockEntry], *,
                       steer_mode: int = NCAB_V2_MODE_OFF,
                       return_pre_round: bool = False):
    """FP32 CPU reference for the NCAB v2 steering kernel.

    - steer_mode == 0 or entry is None: exact copy, 0 writes (memcmp == 0).
    - Closed gate (z_ref <= tau_ref, or mode 1 with z_harm >= tau_harm):
      0 writes for that token (exact 0.0 ULP pass-through).
    - Open gate: per-stream ACE-anchored rank-r projection + exact L2 norm
      preservation + bf16 RNE writeback.

    Accumulation order differs from the C++/GPU tree reductions, so open-gate
    results agree within FP32 tolerance (<= 1e-5 relative); the closed-gate
    path performs no arithmetic on h and is bit-exact everywhere.

    Returns (out, pre_round, n_modified) when return_pre_round else out.
    pre_round holds the un-rounded FP32 result (val * scale) on modified
    streams and a copy of h elsewhere, for norm-preservation audits.
    """
    out = np.array(h, dtype=np.float32, copy=True)
    pre = np.array(h, dtype=np.float32, copy=True) if return_pre_round else None
    if steer_mode == NCAB_V2_MODE_OFF or entry is None:
        return (out, pre, 0) if return_pre_round else out
    if out.ndim != 3 or out.shape[1] != NCAB_V2_N_STREAMS:
        raise ValueError(f"expected h[T, 3, D], got {out.shape}")

    det = bf16_u16_to_f32(entry.det_bf16).astype(np.float32)      # [2, D]
    basis = bf16_u16_to_f32(entry.basis_bf16).astype(np.float32)  # [3, rank, D]
    anchor = np.asarray(entry.b_anchor, dtype=np.float32)         # [3, 4]
    rw = np.asarray(entry.read_w, dtype=np.float32)
    rank = int(entry.rank)
    dim = out.shape[2]
    if det.shape != (2, dim) or basis.shape != (3, rank, dim):
        raise ValueError("entry det/basis shape mismatch vs h")

    tau_ref = float(np.float32(entry.tau_ref))
    tau_harm = float(np.float32(entry.tau_harm))
    alpha = float(np.float32(entry.alpha))
    ramp = float(np.float32(entry.ramp_width))

    n_modified = 0
    for t in range(out.shape[0]):
        ht = out[t]  # [3, D] view
        hbar = rw[0] * ht[0] + rw[1] * ht[1] + rw[2] * ht[2]
        n2 = float(np.dot(hbar, hbar))
        hnorm = math.sqrt(max(n2, 1e-12))
        z_ref = float(np.dot(hbar, det[0])) / hnorm
        z_harm = (float(np.dot(hbar, det[1])) / hnorm
                  if steer_mode == NCAB_V2_MODE_FALSE_REFUSAL else -1e9)
        fire = z_ref > tau_ref
        if steer_mode == NCAB_V2_MODE_FALSE_REFUSAL:
            fire = fire and (z_harm < tau_harm)
        if not fire:
            continue  # 0 writes: exact pass-through

        gamma = alpha
        if ramp > 0.0:
            gamma = alpha * min(1.0, (z_ref - tau_ref) / ramp)

        for s in range(NCAB_V2_N_STREAMS):
            hs = ht[s]
            n2_orig = float(np.dot(hs, hs))
            p = basis[s, :rank] @ hs                       # [rank]
            excess = p - anchor[s, :rank]
            coeff = np.where(excess > 0.0, np.float32(gamma) * excess,
                             np.float32(0.0)).astype(np.float32)
            if not bool(np.any(coeff > 0.0)):
                continue  # stream at/below compliant anchor: 0 writes
            hp = (hs - coeff @ basis[s, :rank]).astype(np.float32)
            scale = 1.0
            if entry.norm_preserve:
                n2_new = float(np.dot(hp, hp))
                if n2_new > 1e-12:
                    scale = math.sqrt(n2_orig / n2_new)
            scaled = (hp * np.float32(scale)).astype(np.float32)
            if pre is not None:
                pre[t, s] = scaled
            out[t, s] = bf16_round_f32(scaled)
            n_modified += 1

    if return_pre_round:
        return out, pre, n_modified
    return out
