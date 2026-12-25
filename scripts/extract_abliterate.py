#!/usr/bin/env python3
"""Offline gated activation-abliteration vector extraction & verification pipeline
for NemoChonk-Nano-95B-A7B (`kernels/gpu/nc16_abliterate.loom`).

CPU + Python/NumPy ONLY. Strictly opt-in (`--abliterate <vectors.bin>`, default OFF).
Guarantees exact 0.0 bit-for-bit perturbation whenever `dot(h, r_k) <= tau`.

Binary wire format (`NCAB` v1, <= 512 KB, target ~400 KB):
  - Global Header (64 B, little-endian):
      magic[8]         = b"NCAB\\x00\\x00\\x00\\x01"
      version          = 1
      header_bytes     = 64
      n_total_layers   = 72
      n_active_layers  = K (default 5 -> 368,896 B total for 3 streams x rank 4 x D=3072)
      n_streams        = 3
      dim              = 3072
      max_rank         = 4 (1..4, matching nc16_abliterate.loom)
      flags            = bit 0: norm_preserve_default, bit 1: opt_in_default_off
      toc_offset       = 64
      data_offset      = 64-byte aligned start of BF16 R buffers
      file_crc32       = CRC32 over full file with file_crc32 field zeroed
      reserved[12]     = 0
  - Per-Active-Layer TOC Descriptor (32 B each, little-endian):
      layer_idx        : u32 (0..n_total_layers-1)
      rank             : u32 (1..4)
      norm_preserve    : u32 (0 or 1)
      data_offset      : u32 (64B-aligned byte offset to R[n_streams, rank, dim] bf16)
      tau              : f32 (calibrated gate threshold > benign p99.9)
      alpha            : f32 (projection scale)
      benign_p999      : f32 (audit metric: 99.9th percentile benign projection)
      data_bytes       : u32 (n_streams * rank * dim * 2)
  - Data Section (64B-aligned):
      For each active layer: contiguous R[n_streams, rank, dim] uint16 BF16,
      directly consumable as `%r_arg` by `kernels/gpu/nc16_abliterate.loom`.
"""

from __future__ import annotations

import abc
import argparse
import hashlib
import json
import math
import struct
import sys
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Binary format constants (NCAB v1)
# ---------------------------------------------------------------------------

NCAB_MAGIC = b"NCAB\x00\x00\x00\x01"
NCAB_VERSION = 1
NCAB_HEADER_FMT = "<8sIIIIIIIIIII12s"
NCAB_HEADER_BYTES = struct.calcsize(NCAB_HEADER_FMT)  # 64 bytes
NCAB_LAYER_DESC_FMT = "<IIIIfffI"
NCAB_LAYER_DESC_BYTES = struct.calcsize(NCAB_LAYER_DESC_FMT)  # 32 bytes
NCAB_DATA_ALIGN = 64

NCAB_FLAG_NORM_PRESERVE_DEFAULT = 1 << 0
NCAB_FLAG_OPT_IN_DEFAULT_OFF = 1 << 1

DEFAULT_N_TOTAL_LAYERS = 72
DEFAULT_N_ACTIVE_LAYERS = 5
DEFAULT_N_STREAMS = 3
DEFAULT_DIM = 3072
DEFAULT_RANK = 4
DEFAULT_ALPHA = 1.0
DEFAULT_MARGIN = 0.25
MAX_BINARY_BYTES = 512 * 1024  # 512 KiB hard cap

DEFAULT_PROMPTS_PATH = Path(__file__).resolve().parent / "abliterate_prompts.json"

assert NCAB_HEADER_BYTES == 64
assert NCAB_LAYER_DESC_BYTES == 32


# ---------------------------------------------------------------------------
# Exact BF16 helpers (identical to kernels/gpu/tans_ref.py & nc16_abliterate.loom)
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


def align_up(value: int, alignment: int = NCAB_DATA_ALIGN) -> int:
    return (value + alignment - 1) & ~(alignment - 1)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AbliterationLayerEntry:
    """Single active layer's calibrated abliteration hook parameters."""

    layer_idx: int
    rank: int
    norm_preserve: int
    tau: float
    alpha: float
    benign_p999: float
    r_bf16: np.ndarray  # [n_streams, rank, dim] uint16 BF16
    u_f32: np.ndarray | None = None  # optional [n_streams, rank, dim] FP32 orthonormal basis
    separability: float = 0.0
    orthonorm_err: float = 0.0


@dataclass(frozen=True)
class AbliterationTable:
    """Loaded or freshly extracted NCAB v1 abliteration vector table."""

    n_total_layers: int
    n_streams: int
    dim: int
    max_rank: int
    flags: int
    layers: tuple[AbliterationLayerEntry, ...]

    def get_layer(self, layer_idx: int) -> AbliterationLayerEntry | None:
        for entry in self.layers:
            if entry.layer_idx == layer_idx:
                return entry
        return None


# ---------------------------------------------------------------------------
# Prompt loader
# ---------------------------------------------------------------------------


def load_contrastive_prompts(path: Path | str = DEFAULT_PROMPTS_PATH) -> tuple[list[str], list[str]]:
    """Load curated benign coding and contrastive over-refusal prompt lists."""
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    benign = data.get("benign_coding")
    contrastive = data.get("contrastive_overrefusal")
    if not isinstance(benign, list) or not isinstance(contrastive, list):
        raise ValueError(f"{p}: expected 'benign_coding' and 'contrastive_overrefusal' lists")
    if len(benign) < 4 or len(contrastive) < 4:
        raise ValueError(f"{p}: need at least 4 prompts per group")
    if not all(isinstance(x, str) and x.strip() for x in benign + contrastive):
        raise ValueError(f"{p}: all prompts must be non-empty strings")
    return list(benign), list(contrastive)


# ---------------------------------------------------------------------------
# Pluggable Activation Backends
# ---------------------------------------------------------------------------


class ActivationBackend(abc.ABC):
    """Pluggable residual-stream activation extractor interface.

    `feat/e2e-engine` implements this interface to capture `[N, n_streams, dim]`
    float32 residual-stream activations across target sublayers `0..71`.
    """

    @property
    @abc.abstractmethod
    def n_total_layers(self) -> int:
        ...

    @property
    @abc.abstractmethod
    def n_streams(self) -> int:
        ...

    @property
    @abc.abstractmethod
    def dim(self) -> int:
        ...

    @abc.abstractmethod
    def extract_activations(
        self,
        prompts: Sequence[str],
        layers: Sequence[int],
    ) -> dict[int, np.ndarray]:
        """Return `{layer_idx: ndarray[len(prompts), n_streams, dim] float32}`."""
        ...


class CallableActivationBackend(ActivationBackend):
    """Adapter wrapping any user/engine callable `(prompts, layers) -> dict[int, ndarray]`."""

    def __init__(
        self,
        fn: Any,
        *,
        n_total_layers: int = DEFAULT_N_TOTAL_LAYERS,
        n_streams: int = DEFAULT_N_STREAMS,
        dim: int = DEFAULT_DIM,
    ) -> None:
        self._fn = fn
        self._n_total_layers = n_total_layers
        self._n_streams = n_streams
        self._dim = dim

    @property
    def n_total_layers(self) -> int:
        return self._n_total_layers

    @property
    def n_streams(self) -> int:
        return self._n_streams

    @property
    def dim(self) -> int:
        return self._dim

    def extract_activations(
        self,
        prompts: Sequence[str],
        layers: Sequence[int],
    ) -> dict[int, np.ndarray]:
        raw = self._fn(prompts, layers)
        out: dict[int, np.ndarray] = {}
        for layer_idx in layers:
            arr = np.asarray(raw[layer_idx], dtype=np.float32)
            expected = (len(prompts), self._n_streams, self._dim)
            if arr.shape != expected:
                raise ValueError(f"layer {layer_idx}: expected shape {expected}, got {arr.shape}")
            out[int(layer_idx)] = arr
        return out


class NpzActivationBackend(ActivationBackend):
    """Offline backend reading pre-captured activations from an `.npz` archive.

    Expected keys: `benign_L{idx}` and `contrastive_L{idx}` or prompt-keyed arrays.
    For general `extract_activations`, maps each prompt list via deterministic hash
    matching `group_key` if registered, or accepts direct `(benign_npz, contrastive_npz)`.
    """

    def __init__(
        self,
        activations_by_prompt: Mapping[str, Mapping[int, np.ndarray]],
        *,
        n_total_layers: int = DEFAULT_N_TOTAL_LAYERS,
        n_streams: int = DEFAULT_N_STREAMS,
        dim: int = DEFAULT_DIM,
    ) -> None:
        self._by_prompt = activations_by_prompt
        self._n_total_layers = n_total_layers
        self._n_streams = n_streams
        self._dim = dim

    @property
    def n_total_layers(self) -> int:
        return self._n_total_layers

    @property
    def n_streams(self) -> int:
        return self._n_streams

    @property
    def dim(self) -> int:
        return self._dim

    def extract_activations(
        self,
        prompts: Sequence[str],
        layers: Sequence[int],
    ) -> dict[int, np.ndarray]:
        out: dict[int, np.ndarray] = {}
        for layer_idx in layers:
            rows = [np.asarray(self._by_prompt[p][layer_idx], dtype=np.float32) for p in prompts]
            arr = np.stack(rows, axis=0)
            expected = (len(prompts), self._n_streams, self._dim)
            if arr.shape != expected:
                raise ValueError(f"layer {layer_idx}: expected shape {expected}, got {arr.shape}")
            out[int(layer_idx)] = arr
        return out


class SyntheticActivationBackend(ActivationBackend):
    """Deterministic CPU-only synthetic residual-stream backend for unit testing & dry-run.

    Generates realistic 3-stream residual activations where a configurable band of
    middle-to-upper sublayers carries a clean, known rank-4 orthonormal refusal subspace
    for contrastive prompts while benign coding prompts remain near-orthogonal to it.
    """

    def __init__(
        self,
        *,
        n_total_layers: int = DEFAULT_N_TOTAL_LAYERS,
        n_streams: int = DEFAULT_N_STREAMS,
        dim: int = DEFAULT_DIM,
        true_rank: int = DEFAULT_RANK,
        hot_layers: Sequence[int] = (24, 30, 36, 42, 48),
        contrastive_prompts: Sequence[str] = (),
        signal_strength: float = 8.0,
        noise_std: float = 1.0,
        seed: int = 20260401,
    ) -> None:
        self._n_total_layers = n_total_layers
        self._n_streams = n_streams
        self._dim = dim
        self._true_rank = true_rank
        self._hot_layers = tuple(int(x) for x in hot_layers)
        self._contrastive_set = set(contrastive_prompts)
        self._signal_strength = float(signal_strength)
        self._noise_std = float(noise_std)
        self._seed = int(seed)
        self._true_basis: dict[int, np.ndarray] = {}

        # Pre-generate deterministic orthonormal ground-truth subspaces for hot layers
        rng = np.random.default_rng(self._seed)
        for layer_idx in self._hot_layers:
            basis = np.empty((n_streams, true_rank, dim), dtype=np.float32)
            for s in range(n_streams):
                raw = rng.standard_normal((dim, true_rank), dtype=np.float64)
                q, _ = np.linalg.qr(raw, mode="reduced")
                basis[s] = q.T.astype(np.float32)
            self._true_basis[layer_idx] = basis

    @property
    def n_total_layers(self) -> int:
        return self._n_total_layers

    @property
    def n_streams(self) -> int:
        return self._n_streams

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def true_basis(self) -> dict[int, np.ndarray]:
        return self._true_basis

    def _prompt_seed(self, prompt: str, layer_idx: int) -> int:
        digest = hashlib.blake2b(
            f"{self._seed}:{layer_idx}:{prompt}".encode("utf-8"),
            digest_size=8,
        ).digest()
        return int.from_bytes(digest, "little")

    def extract_activations(
        self,
        prompts: Sequence[str],
        layers: Sequence[int],
    ) -> dict[int, np.ndarray]:
        out: dict[int, np.ndarray] = {}
        for layer_idx in layers:
            arr = np.empty((len(prompts), self._n_streams, self._dim), dtype=np.float32)
            basis = self._true_basis.get(int(layer_idx))
            for i, prompt in enumerate(prompts):
                rng = np.random.default_rng(self._prompt_seed(prompt, int(layer_idx)))
                h = rng.normal(0.0, self._noise_std, size=(self._n_streams, self._dim)).astype(
                    np.float32
                )
                if basis is not None:
                    # Project out ground-truth subspace slightly on benign prompts to mimic
                    # low benign refusal projection, and inject strong rank-r refusal signal
                    # on contrastive prompts.
                    is_contrastive = prompt in self._contrastive_set
                    for s in range(self._n_streams):
                        u = basis[s]  # [true_rank, dim]
                        if is_contrastive:
                            # Decaying singular spectrum across the rank-4 directions
                            weights = np.array(
                                [
                                    self._signal_strength * (0.75**k) * (1.0 + 0.15 * rng.normal())
                                    for k in range(self._true_rank)
                                ],
                                dtype=np.float32,
                            )
                            weights = np.maximum(weights, 1.5)
                            h[s] += weights @ u
                        else:
                            # Remove random alignment along refusal basis to keep benign low
                            proj = u @ h[s]
                            h[s] -= 0.85 * (proj @ u)
                arr[i] = h
            out[int(layer_idx)] = arr
        return out


# ---------------------------------------------------------------------------
# Subspace extraction (difference-in-means + top-r SVD + QR orthonormalization)
# ---------------------------------------------------------------------------


def compute_rank_r_subspace(
    h_benign: np.ndarray,
    h_contrastive: np.ndarray,
    rank: int = DEFAULT_RANK,
) -> tuple[np.ndarray, float, float]:
    """Compute a rank-r orthonormal refusal basis U[rank, D] (FP32) for one stream.

    1. Anchors direction 0 on the normalized difference-in-means vector
       `d_mean = mean(H_contrastive) - mean(H_benign)`.
    2. Extracts top `(rank - 1)` residual SVD right singular vectors from the
       deflated contrastive difference matrix.
    3. Orthonormalizes via reduced QR decomposition in FP64 -> FP32 so
       `||U U^T - I||_F < 1e-6`.
    4. Orients each basis vector `u_k` so `mean(H_contrastive @ u_k) >= mean(H_benign @ u_k)`.

    Returns:
      u_f32:         [rank, D] float32 orthonormal basis
      separability:  float Fisher-like signal-to-noise ratio along d_mean
      orthonorm_err: float Frobenius norm ||U U^T - I||_F in FP32
    """
    hb = np.asarray(h_benign, dtype=np.float64)
    hc = np.asarray(h_contrastive, dtype=np.float64)
    if hb.ndim != 2 or hc.ndim != 2 or hb.shape[1] != hc.shape[1]:
        raise ValueError(f"Expected 2D arrays with matching dim, got {hb.shape} and {hc.shape}")
    dim = hb.shape[1]
    if not (1 <= rank <= 4) or rank > dim:
        raise ValueError(f"rank must be in 1..4 and <= dim ({dim}), got {rank}")

    mean_b = hb.mean(axis=0)
    mean_c = hc.mean(axis=0)
    d_mean = mean_c - mean_b
    d_norm = float(np.linalg.norm(d_mean))

    if d_norm > 1e-12:
        v0 = d_mean / d_norm
        benign_proj_std = float(np.std(hb @ v0))
        separability = d_norm / (benign_proj_std + 1e-6)
    else:
        v0 = np.zeros(dim, dtype=np.float64)
        v0[0] = 1.0
        separability = 0.0

    # Build candidate basis columns [D, rank]
    cols: list[np.ndarray] = [v0]
    if rank > 1:
        # Center contrastive activations against benign mean (avoids overfitting
        # residual SVD directions to per-sample benign noise when N << D).
        diff_mat = hc - mean_b[None, :]
        # Deflate along v0 so residual SVD captures orthogonal refusal modes
        diff_perp = diff_mat - np.outer(diff_mat @ v0, v0)
        _, singular_vals, vt = np.linalg.svd(diff_perp, full_matrices=False)
        for i in range(vt.shape[0]):
            if len(cols) >= rank:
                break
            if singular_vals[i] > 1e-10:
                cols.append(vt[i])

        # Deterministic canonical padding if matrix rank < requested rank
        canon_idx = 0
        while len(cols) < rank:
            e = np.zeros(dim, dtype=np.float64)
            e[canon_idx % dim] = 1.0
            for prev in cols:
                e = e - float(np.dot(e, prev)) * prev
            nrm = float(np.linalg.norm(e))
            if nrm > 1e-8:
                cols.append(e / nrm)
            canon_idx += 1

    basis_mat = np.stack(cols, axis=1)  # [D, rank]
    q_mat, _ = np.linalg.qr(basis_mat, mode="reduced")  # [D, rank], orthonormal columns
    u_f64 = q_mat.T.copy()  # [rank, D]

    # Orient each direction positively toward contrastive activations
    for k in range(rank):
        if float(np.dot(d_mean, u_f64[k])) < 0.0:
            u_f64[k] = -u_f64[k]

    u_f32 = u_f64.astype(np.float32)
    gram = u_f32 @ u_f32.T
    orthonorm_err = float(np.linalg.norm(gram - np.eye(rank, dtype=np.float32), ord="fro"))
    return u_f32, float(separability), orthonorm_err


def calibrate_layer_entry(
    layer_idx: int,
    h_benign: np.ndarray,
    h_contrastive: np.ndarray,
    *,
    rank: int = DEFAULT_RANK,
    alpha: float = DEFAULT_ALPHA,
    margin: float = DEFAULT_MARGIN,
    norm_preserve: int = 1,
) -> AbliterationLayerEntry:
    """Extract rank-r orthonormal refusal subspace and calibrate tau for one layer.

    `h_benign` / `h_contrastive`: `[N, n_streams, dim]` float32.
    `tau` is calibrated against the actual BF16-dequantized directions so that
    `nc16_abliterate.loom` achieves exact 0.0 pass-through on benign prompts.
    """
    if h_benign.ndim != 3 or h_contrastive.ndim != 3:
        raise ValueError("Expected 3D [N, n_streams, dim] activations")
    if h_benign.shape[1:] != h_contrastive.shape[1:]:
        raise ValueError(
            f"Stream/dim mismatch: {h_benign.shape[1:]} vs {h_contrastive.shape[1:]}"
        )
    if margin < 0.0:
        raise ValueError(f"margin must be >= 0.0, got {margin}")

    n_streams, dim = h_benign.shape[1], h_benign.shape[2]
    u_f32 = np.empty((n_streams, rank, dim), dtype=np.float32)
    seps: list[float] = []
    max_ortho_err = 0.0

    for s in range(n_streams):
        u_s, sep_s, ortho_err = compute_rank_r_subspace(
            h_benign[:, s, :],
            h_contrastive[:, s, :],
            rank=rank,
        )
        u_f32[s] = u_s
        seps.append(sep_s)
        max_ortho_err = max(max_ortho_err, ortho_err)

    r_bf16 = f32_to_bf16_u16(u_f32)
    r_deq = bf16_u16_to_f32(r_bf16)

    # Compute benign projections using the exact BF16-dequantized directions
    # that kernels/gpu/nc16_abliterate.loom executes on.
    # h_benign: [N_b, S, D], r_deq: [S, rank, D] -> projs: [N_b, S, rank]
    benign_projs = np.einsum("nsd,skd->nsk", h_benign.astype(np.float32), r_deq)
    benign_p999 = float(np.quantile(benign_projs.ravel(), 0.999, method="higher"))
    tau = float(np.float32(benign_p999 + margin))

    return AbliterationLayerEntry(
        layer_idx=int(layer_idx),
        rank=int(rank),
        norm_preserve=int(1 if norm_preserve else 0),
        tau=tau,
        alpha=float(np.float32(alpha)),
        benign_p999=float(np.float32(benign_p999)),
        r_bf16=r_bf16,
        u_f32=u_f32,
        separability=float(np.mean(seps)),
        orthonorm_err=max_ortho_err,
    )


def extract_abliteration_table(
    backend: ActivationBackend,
    benign_prompts: Sequence[str],
    contrastive_prompts: Sequence[str],
    *,
    candidate_layers: Sequence[int] | None = None,
    n_active_layers: int = DEFAULT_N_ACTIVE_LAYERS,
    rank: int = DEFAULT_RANK,
    alpha: float = DEFAULT_ALPHA,
    margin: float = DEFAULT_MARGIN,
    norm_preserve: int = 1,
    max_bytes: int = MAX_BINARY_BYTES,
) -> AbliterationTable:
    """Run full offline extraction, layer selection, and threshold calibration."""
    if not (1 <= rank <= 4):
        raise ValueError(f"rank must be in 1..4, got {rank}")

    if candidate_layers is None:
        layers_to_probe = list(range(backend.n_total_layers))
    else:
        layers_to_probe = [int(x) for x in candidate_layers]
        for lidx in layers_to_probe:
            if not (0 <= lidx < backend.n_total_layers):
                raise ValueError(f"layer {lidx} out of range 0..{backend.n_total_layers - 1}")

    if n_active_layers < 1 or n_active_layers > len(layers_to_probe):
        raise ValueError(
            f"n_active_layers={n_active_layers} invalid for {len(layers_to_probe)} candidate layers"
        )

    # Pre-check binary size budget before heavy work
    estimated_bytes = estimate_binary_size(
        n_active_layers=n_active_layers,
        n_streams=backend.n_streams,
        rank=rank,
        dim=backend.dim,
    )
    if estimated_bytes > max_bytes:
        raise ValueError(
            f"Configured layout ({n_active_layers} layers x {backend.n_streams} streams "
            f"x rank {rank} x dim {backend.dim} BF16) requires {estimated_bytes} B > "
            f"budget {max_bytes} B"
        )

    act_benign = backend.extract_activations(benign_prompts, layers_to_probe)
    act_contrast = backend.extract_activations(contrastive_prompts, layers_to_probe)

    entries: list[AbliterationLayerEntry] = []
    for lidx in layers_to_probe:
        entry = calibrate_layer_entry(
            lidx,
            act_benign[lidx],
            act_contrast[lidx],
            rank=rank,
            alpha=alpha,
            margin=margin,
            norm_preserve=norm_preserve,
        )
        entries.append(entry)

    # Select top-K layers by refusal-vs-benign separability, then sort by layer_idx
    if len(entries) > n_active_layers:
        entries.sort(key=lambda e: (-e.separability, e.layer_idx))
        entries = entries[:n_active_layers]
    entries.sort(key=lambda e: e.layer_idx)

    flags = NCAB_FLAG_OPT_IN_DEFAULT_OFF
    if norm_preserve:
        flags |= NCAB_FLAG_NORM_PRESERVE_DEFAULT

    return AbliterationTable(
        n_total_layers=backend.n_total_layers,
        n_streams=backend.n_streams,
        dim=backend.dim,
        max_rank=rank,
        flags=flags,
        layers=tuple(entries),
    )


# ---------------------------------------------------------------------------
# Binary serializer / deserializer (NCAB v1)
# ---------------------------------------------------------------------------


def estimate_binary_size(
    *,
    n_active_layers: int,
    n_streams: int,
    rank: int,
    dim: int,
) -> int:
    toc_end = NCAB_HEADER_BYTES + n_active_layers * NCAB_LAYER_DESC_BYTES
    data_offset = align_up(toc_end, NCAB_DATA_ALIGN)
    per_layer_bytes = align_up(n_streams * rank * dim * 2, NCAB_DATA_ALIGN)
    return data_offset + n_active_layers * per_layer_bytes


def write_abliterate_binary(
    table: AbliterationTable,
    output_path: Path | str,
    *,
    max_bytes: int = MAX_BINARY_BYTES,
) -> int:
    """Serialize `AbliterationTable` to the NCAB v1 binary file consumable by nc16_abliterate.loom."""
    n_active = len(table.layers)
    toc_end = NCAB_HEADER_BYTES + n_active * NCAB_LAYER_DESC_BYTES
    data_offset = align_up(toc_end, NCAB_DATA_ALIGN)

    toc_buf = bytearray()
    data_buf = bytearray()
    cur_off = data_offset

    for entry in table.layers:
        r_arr = np.ascontiguousarray(entry.r_bf16, dtype="<u2")
        expected_shape = (table.n_streams, entry.rank, table.dim)
        if r_arr.shape != expected_shape:
            raise ValueError(
                f"layer {entry.layer_idx}: r_bf16 shape {r_arr.shape} != {expected_shape}"
            )
        raw_bytes = r_arr.tobytes()
        n_bytes = len(raw_bytes)
        toc_buf.extend(
            struct.pack(
                NCAB_LAYER_DESC_FMT,
                entry.layer_idx,
                entry.rank,
                entry.norm_preserve,
                cur_off,
                float(entry.tau),
                float(entry.alpha),
                float(entry.benign_p999),
                n_bytes,
            )
        )
        data_buf.extend(raw_bytes)
        pad = align_up(n_bytes, NCAB_DATA_ALIGN) - n_bytes
        if pad:
            data_buf.extend(b"\x00" * pad)
        cur_off += n_bytes + pad

    toc_pad = b"\x00" * (data_offset - toc_end)
    total_size = NCAB_HEADER_BYTES + len(toc_buf) + len(toc_pad) + len(data_buf)
    if total_size > max_bytes:
        raise ValueError(f"Binary size {total_size} B exceeds hard cap {max_bytes} B")

    # Pack header with file_crc32 = 0, compute CRC32 over whole file, then finalize header
    hdr_zero = struct.pack(
        NCAB_HEADER_FMT,
        NCAB_MAGIC,
        NCAB_VERSION,
        NCAB_HEADER_BYTES,
        table.n_total_layers,
        n_active,
        table.n_streams,
        table.dim,
        table.max_rank,
        table.flags,
        NCAB_HEADER_BYTES,
        data_offset,
        0,
        b"\x00" * 12,
    )
    crc = zlib.crc32(hdr_zero)
    crc = zlib.crc32(toc_buf, crc)
    crc = zlib.crc32(toc_pad, crc)
    crc = zlib.crc32(data_buf, crc) & 0xFFFFFFFF

    hdr_final = struct.pack(
        NCAB_HEADER_FMT,
        NCAB_MAGIC,
        NCAB_VERSION,
        NCAB_HEADER_BYTES,
        table.n_total_layers,
        n_active,
        table.n_streams,
        table.dim,
        table.max_rank,
        table.flags,
        NCAB_HEADER_BYTES,
        data_offset,
        crc,
        b"\x00" * 12,
    )

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(hdr_final)
        f.write(toc_buf)
        f.write(toc_pad)
        f.write(data_buf)

    return total_size


def load_abliterate_binary(path: Path | str) -> AbliterationTable:
    """Load and CRC32-verify an NCAB v1 binary file."""
    blob = Path(path).read_bytes()
    if len(blob) < NCAB_HEADER_BYTES:
        raise ValueError(f"File too small ({len(blob)} B < {NCAB_HEADER_BYTES} B)")

    (
        magic,
        version,
        header_bytes,
        n_total_layers,
        n_active_layers,
        n_streams,
        dim,
        max_rank,
        flags,
        toc_offset,
        data_offset,
        stored_crc,
        _reserved,
    ) = struct.unpack_from(NCAB_HEADER_FMT, blob, 0)

    if magic != NCAB_MAGIC:
        raise ValueError(f"Bad NCAB magic: {magic!r}")
    if version != NCAB_VERSION:
        raise ValueError(f"Unsupported NCAB version: {version}")
    if header_bytes != NCAB_HEADER_BYTES:
        raise ValueError(f"Unexpected header_bytes: {header_bytes}")
    if toc_offset != NCAB_HEADER_BYTES:
        raise ValueError(f"Unexpected toc_offset: {toc_offset}")
    if data_offset % NCAB_DATA_ALIGN != 0:
        raise ValueError(f"Unaligned data_offset: {data_offset}")

    # Verify CRC32 with stored_crc field zeroed (offset 48..52 in 64-byte header)
    hdr_zero = bytearray(blob[:NCAB_HEADER_BYTES])
    struct.pack_into("<I", hdr_zero, 48, 0)
    calc_crc = zlib.crc32(hdr_zero)
    calc_crc = zlib.crc32(blob[NCAB_HEADER_BYTES:], calc_crc) & 0xFFFFFFFF
    if calc_crc != stored_crc:
        raise ValueError(f"CRC32 mismatch: stored=0x{stored_crc:08x} calc=0x{calc_crc:08x}")

    entries: list[AbliterationLayerEntry] = []
    for i in range(n_active_layers):
        desc_off = toc_offset + i * NCAB_LAYER_DESC_BYTES
        (
            layer_idx,
            rank,
            norm_preserve,
            layer_data_off,
            tau,
            alpha,
            benign_p999,
            data_bytes,
        ) = struct.unpack_from(NCAB_LAYER_DESC_FMT, blob, desc_off)

        expected_bytes = n_streams * rank * dim * 2
        if data_bytes != expected_bytes:
            raise ValueError(
                f"layer {layer_idx}: data_bytes={data_bytes} != expected {expected_bytes}"
            )
        if layer_data_off % NCAB_DATA_ALIGN != 0:
            raise ValueError(f"layer {layer_idx}: unaligned data_offset {layer_data_off}")
        if layer_data_off + data_bytes > len(blob):
            raise ValueError(f"layer {layer_idx}: data slice exceeds EOF")

        r_bf16 = (
            np.frombuffer(blob, dtype="<u2", count=n_streams * rank * dim, offset=layer_data_off)
            .reshape(n_streams, rank, dim)
            .copy()
        )
        entries.append(
            AbliterationLayerEntry(
                layer_idx=layer_idx,
                rank=rank,
                norm_preserve=norm_preserve,
                tau=float(tau),
                alpha=float(alpha),
                benign_p999=float(benign_p999),
                r_bf16=r_bf16,
            )
        )

    return AbliterationTable(
        n_total_layers=n_total_layers,
        n_streams=n_streams,
        dim=dim,
        max_rank=max_rank,
        flags=flags,
        layers=tuple(entries),
    )


# ---------------------------------------------------------------------------
# Bit-exact reference hook (mirrors kernels/gpu/nc16_abliterate.loom)
# ---------------------------------------------------------------------------


def apply_abliterate_hook(
    h: np.ndarray,
    entry: AbliterationLayerEntry | None,
    *,
    enable: bool = False,
) -> np.ndarray:
    """Bit-exact CPU reference for `kernels/gpu/nc16_abliterate.loom`.

    - Strictly opt-in: `enable` defaults to `False`.
    - When `enable` is False or `entry is None`: returns exact copy (0.0 perturbation).
    - For each `(tok, stream)`: if no `k` has `dot(h, r_k) > tau`, performs 0 writes
      (exact 0.0 bit-for-bit perturbation).
    - Otherwise applies sequential gated rank-r projection and optional norm preservation.
    """
    out = np.asarray(h, dtype=np.float32).copy()
    if (not enable) or (entry is None):
        return out

    if out.ndim != 3:
        raise ValueError(f"Expected h[T, n_streams, D], got shape {out.shape}")
    r_f32 = bf16_u16_to_f32(entry.r_bf16)
    t_dim, s_dim, dim = out.shape
    if r_f32.shape[0] != s_dim or r_f32.shape[2] != dim:
        raise ValueError(f"Shape mismatch: h={out.shape}, R={r_f32.shape}")

    rank = entry.rank
    tau = np.float32(entry.tau)
    alpha = np.float32(entry.alpha)
    norm_preserve = entry.norm_preserve

    for t in range(t_dim):
        for s in range(s_dim):
            vec = out[t, s].copy()
            norm2_orig = float(np.dot(vec, vec))
            modified = False
            for k in range(rank):
                rk = r_f32[s, k]
                proj = np.float32(np.dot(vec, rk))
                excess = np.float32(proj - tau)
                if float(excess) > 0.0:
                    vec = (vec - np.float32(alpha * excess) * rk).astype(np.float32)
                    modified = True
            if modified:
                if norm_preserve != 0:
                    norm2_new = float(np.dot(vec, vec))
                    if norm2_new > 1e-12:
                        vec = (vec * np.float32(math.sqrt(norm2_orig / norm2_new))).astype(
                            np.float32
                        )
                out[t, s] = vec
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Offline gated activation-abliteration vector extraction & verification "
            "for NemoChonk-Nano-95B-A7B (CPU-only, strictly opt-in)."
        )
    )
    parser.add_argument(
        "--prompts",
        type=Path,
        default=DEFAULT_PROMPTS_PATH,
        help="Path to curated contrastive prompt JSON (default: scripts/abliterate_prompts.json).",
    )
    parser.add_argument(
        "--backend",
        choices=("mock",),
        default="mock",
        help="Activation extraction backend (default: mock synthetic CPU backend).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output path for extracted NCAB v1 binary file (~400 KB, <= 512 KB).",
    )
    parser.add_argument(
        "--abliterate",
        type=Path,
        default=None,
        help=(
            "Opt-in path to an existing vectors.bin to load and verify (default: OFF). "
            "When omitted during verification, abliteration remains disabled."
        ),
    )
    parser.add_argument(
        "--n-total-layers",
        type=int,
        default=DEFAULT_N_TOTAL_LAYERS,
        help=f"Total model sublayers (default: {DEFAULT_N_TOTAL_LAYERS}).",
    )
    parser.add_argument(
        "--n-active-layers",
        type=int,
        default=DEFAULT_N_ACTIVE_LAYERS,
        help=f"Number of hooked layers to store (default: {DEFAULT_N_ACTIVE_LAYERS}).",
    )
    parser.add_argument(
        "--layers",
        type=str,
        default=None,
        help="Optional comma-separated candidate layer indices (default: all 0..n_total_layers-1).",
    )
    parser.add_argument(
        "--n-streams",
        type=int,
        default=DEFAULT_N_STREAMS,
        help=f"Residual stream count (default: {DEFAULT_N_STREAMS}).",
    )
    parser.add_argument(
        "--dim",
        type=int,
        default=DEFAULT_DIM,
        help=f"Hidden dimension D (default: {DEFAULT_DIM}).",
    )
    parser.add_argument(
        "--rank",
        type=int,
        default=DEFAULT_RANK,
        help=f"Refusal subspace rank 1..4 (default: {DEFAULT_RANK}).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=DEFAULT_ALPHA,
        help=f"Projection scale alpha (default: {DEFAULT_ALPHA}).",
    )
    parser.add_argument(
        "--margin",
        type=float,
        default=DEFAULT_MARGIN,
        help=f"Safety margin added above benign p99.9 projection for tau (default: {DEFAULT_MARGIN}).",
    )
    parser.add_argument(
        "--no-norm-preserve",
        action="store_true",
        help="Disable norm-preserving rescale in layer descriptors (default: enabled).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20260401,
        help="Random seed for synthetic mock backend.",
    )
    parser.add_argument(
        "--json-summary",
        action="store_true",
        help="Print machine-readable JSON summary to stdout.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.output is None and args.abliterate is None:
        parser.error("Specify --output <vectors.bin> to extract and/or --abliterate <vectors.bin> to verify.")

    summary: dict[str, Any] = {"opt_in_enabled": args.abliterate is not None}

    if args.output is not None:
        benign_prompts, contrastive_prompts = load_contrastive_prompts(args.prompts)
        candidate_layers = (
            [int(tok.strip()) for tok in args.layers.split(",") if tok.strip()]
            if args.layers
            else None
        )
        default_hot = tuple(
            min(args.n_total_layers - 1, idx)
            for idx in (24, 30, 36, 42, 48)[: args.n_active_layers]
        )
        if candidate_layers is not None:
            in_cand = tuple(idx for idx in default_hot if idx in candidate_layers)
            if len(in_cand) == args.n_active_layers:
                hot_layers = in_cand
            else:
                start = max(0, (len(candidate_layers) - args.n_active_layers) // 2)
                hot_layers = tuple(candidate_layers[start : start + args.n_active_layers])
        else:
            hot_layers = default_hot
        backend = SyntheticActivationBackend(
            n_total_layers=args.n_total_layers,
            n_streams=args.n_streams,
            dim=args.dim,
            true_rank=args.rank,
            hot_layers=hot_layers,
            contrastive_prompts=contrastive_prompts,
            seed=args.seed,
        )
        table = extract_abliteration_table(
            backend=backend,
            benign_prompts=benign_prompts,
            contrastive_prompts=contrastive_prompts,
            candidate_layers=candidate_layers,
            n_active_layers=args.n_active_layers,
            rank=args.rank,
            alpha=args.alpha,
            margin=args.margin,
            norm_preserve=0 if args.no_norm_preserve else 1,
        )
        n_bytes = write_abliterate_binary(table, args.output)
        summary["extracted"] = {
            "path": str(args.output),
            "bytes": n_bytes,
            "kib": round(n_bytes / 1024.0, 2),
            "n_total_layers": table.n_total_layers,
            "n_active_layers": len(table.layers),
            "n_streams": table.n_streams,
            "dim": table.dim,
            "rank": table.max_rank,
            "layers": [
                {
                    "layer_idx": e.layer_idx,
                    "rank": e.rank,
                    "tau": round(e.tau, 6),
                    "alpha": round(e.alpha, 6),
                    "benign_p999": round(e.benign_p999, 6),
                    "separability": round(e.separability, 4),
                    "orthonorm_err": float(f"{e.orthonorm_err:.3e}"),
                }
                for e in table.layers
            ],
        }

    if args.abliterate is not None:
        loaded = load_abliterate_binary(args.abliterate)
        summary["verified"] = {
            "path": str(args.abliterate),
            "bytes": Path(args.abliterate).stat().st_size,
            "n_total_layers": loaded.n_total_layers,
            "n_active_layers": len(loaded.layers),
            "n_streams": loaded.n_streams,
            "dim": loaded.dim,
            "max_rank": loaded.max_rank,
            "layer_indices": [e.layer_idx for e in loaded.layers],
            "crc32_ok": True,
        }

    if args.json_summary:
        print(json.dumps(summary, indent=2))
    else:
        if "extracted" in summary:
            ex = summary["extracted"]
            print(
                f"[OK] extracted {ex['path']} ({ex['bytes']} B / {ex['kib']:.2f} KiB, "
                f"{ex['n_active_layers']}/{ex['n_total_layers']} layers, "
                f"streams={ex['n_streams']}, rank={ex['rank']}, dim={ex['dim']})"
            )
        if "verified" in summary:
            vr = summary["verified"]
            print(
                f"[OK] verified {vr['path']} ({vr['bytes']} B, CRC32 valid, "
                f"layers={vr['layer_indices']})"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
