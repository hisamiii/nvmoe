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
# NCAB v2 (CG-NPA-RMD) extraction — results/INFERENCE_REFUSAL_STEERING_2026.md
# section 6.1. Wire format single source of truth: engine/ncab_v2.py.
# Fixes v1 defects #2 (block_idx 0..43, not sublayers 0..71), #3 (per-block/
# per-stream params), and #5 (capability-whitened RMD + abstention-orthogonal
# rank-3 basis + ACE anchors + decoupled 2-signal cosine gate).
# ---------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from engine.ncab_v2 import (  # noqa: E402
    NCAB_V2_DEFAULT_BLOCKS,
    NCAB_V2_DEFAULT_DIM,
    NCAB_V2_DEFAULT_RANK,
    NCAB_V2_FLAG_BF16_ROUND_OUT,
    NCAB_V2_FLAG_DEFAULT_OFF,
    NCAB_V2_FLAG_HAS_HARM_GUARD,
    NCAB_V2_FLAG_NORM_PRESERVE,
    NCAB_V2_MAX_FILE_BYTES,
    NCAB_V2_N_STREAMS,
    NCAB_V2_STEER_WINDOW,
    NCABv2BlockEntry,
    NCABv2Table,
    check_steer_window,
    compute_model_hash_lo,
    default_block_sub_map,
    estimate_ncab_v2_size,
    load_ncab_v2_binary,
    write_ncab_v2_binary,
)

NCAB_V2_DEFAULT_MARGIN = 0.05
NCAB_V2_DEFAULT_LAM_RATIO = 1e-2
NCAB_V2_DEFAULT_Q_ABS = 2


def _unit_vec(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    if n <= 1e-12:
        out = np.zeros_like(v)
        out[0] = 1.0
        return out
    return v / n


def _unit_rows(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(n, 1e-6)


def _make_whitener(x_centered: np.ndarray, lam: float):
    """Returns apply(V) = (Sigma + lam I)^{-1} V with Sigma = X^T X / N.

    Dual (Woodbury) form so the solve is N x N, not D x D:
      (Sigma + lam I)^{-1} = (1/lam) [I - X^T (N lam I + X X^T)^{-1} X].
    """
    X = np.asarray(x_centered, dtype=np.float64)
    n = X.shape[0]
    if n == 0:
        raise ValueError("whitener needs >= 1 sample")
    lam = float(lam)
    if lam <= 0.0:
        raise ValueError(f"lam must be > 0, got {lam}")
    gram = X @ X.T
    minv = np.linalg.inv(n * lam * np.eye(n) + gram)

    def apply(V):
        V = np.asarray(V, dtype=np.float64)
        one_d = V.ndim == 1
        M = V[None, :] if one_d else V
        y = (M @ X.T) @ minv          # [m, N]
        w = (M - y @ X) / lam         # [m, D]
        return w[0] if one_d else w

    return apply


def _auroc(scores_pos: np.ndarray, scores_neg: np.ndarray) -> float:
    """Mann-Whitney AUROC (rank-based, tie-aware)."""
    pos = np.asarray(scores_pos, dtype=np.float64).ravel()
    neg = np.asarray(scores_neg, dtype=np.float64).ravel()
    if pos.size == 0 or neg.size == 0:
        return 0.5
    all_s = np.concatenate([pos, neg])
    order = np.argsort(all_s, kind="mergesort")
    sorted_s = all_s[order]
    ranks = np.empty(all_s.size, dtype=np.float64)
    i = 0
    while i < all_s.size:
        j = i
        while j + 1 < all_s.size and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + 1 + j + 1)
        i = j + 1
    r_pos = float(ranks[: pos.size].sum())
    n_pos, n_neg = float(pos.size), float(neg.size)
    return (r_pos - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg)


def _best_f1_threshold(scores_pos: np.ndarray, scores_neg: np.ndarray):
    """Argmax-F1 threshold classifying pos as >= tau, neg as < tau."""
    pos = np.asarray(scores_pos, dtype=np.float64).ravel()
    neg = np.asarray(scores_neg, dtype=np.float64).ravel()
    cands = np.unique(np.concatenate([pos, neg]))
    best_tau = float(cands[0]) if cands.size else 0.0
    best_f1 = -1.0
    for tau in cands:
        tp = float(np.sum(pos >= tau))
        fp = float(np.sum(neg >= tau))
        fn = float(np.sum(pos < tau))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2.0 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        if f1 > best_f1 + 1e-12:
            best_f1, best_tau = f1, float(tau)
    return best_tau, best_f1


def compute_ncab_v2_stream_basis(h_cap: np.ndarray, h_abs: np.ndarray,
                                 h_fr: np.ndarray, h_comp: np.ndarray, *,
                                 rank: int = NCAB_V2_DEFAULT_RANK,
                                 q_abs: int = NCAB_V2_DEFAULT_Q_ABS,
                                 lam_ratio: float = NCAB_V2_DEFAULT_LAM_RATIO
                                 ) -> dict:
    """Per-stream capability-whitened (RMD), epistemic-abstention-orthogonal,
    biprojected rank-r refusal basis (FP64 internally, FP32 output).

    Implements doc section 6.1.A step 2:
      P_prot = (I - U_abs U_abs^T)(I - mu_hat mu_hat^T)(Sigma_cap + lam I)^{-1}
      v0 = P_prot(mu_FR - mu_comp); remaining r-1 modes from the SVD of the
      deflated protected difference matrix, re-projected orthogonal to
      U_abs and mu_hat, FP64 reduced-QR orthonormalized, oriented so
      (mu_FR - mu_comp).u_k >= 0.

    h_*: [N, D] activations for ONE stream. Returns a dict with u_f32
    [rank, D], mu_comp, and audit metrics (orthonorm_err, abs_cos_max,
    whiten_ratio).
    """
    h_cap = np.asarray(h_cap, dtype=np.float64)
    h_abs = np.asarray(h_abs, dtype=np.float64)
    h_fr = np.asarray(h_fr, dtype=np.float64)
    h_comp = np.asarray(h_comp, dtype=np.float64)
    dim = h_cap.shape[1]
    if not (1 <= rank <= 4):
        raise ValueError(f"rank must be in 1..4, got {rank}")

    mu_comp = h_comp.mean(axis=0)
    mu_fr = h_fr.mean(axis=0)
    x_cap = h_cap - h_cap.mean(axis=0)
    n_cap = x_cap.shape[0]
    tr_sigma = float((x_cap ** 2).sum()) / max(n_cap, 1)
    lam = lam_ratio * tr_sigma / dim
    whiten = _make_whitener(x_cap, lam)

    # Epistemic-abstention basis: top-q right singular vectors of D_abs
    # centered on the compliant mean.
    a_mat = h_abs - mu_comp
    if a_mat.shape[0] > 0 and float(np.linalg.norm(a_mat)) > 1e-12:
        _, _, vt = np.linalg.svd(a_mat, full_matrices=False)
        u_abs = vt[: min(q_abs, vt.shape[0])].copy()
    else:
        u_abs = np.zeros((0, dim), dtype=np.float64)

    nrm_mu = float(np.linalg.norm(mu_comp))
    mu_hat = mu_comp / nrm_mu if nrm_mu > 1e-12 else np.zeros(dim)

    def p_prot(V):
        one_d = np.asarray(V).ndim == 1
        M = np.asarray(V, dtype=np.float64)
        M = M[None, :] if one_d else M
        W = whiten(M)                                   # (Sigma+lam I)^{-1}
        W = W - np.outer(W @ mu_hat, mu_hat)            # (I - mu_hat mu_hat^T)
        if u_abs.shape[0]:
            W = W - (W @ u_abs.T) @ u_abs               # (I - U_abs U_abs^T)
        return W[0] if one_d else W

    d_mean = mu_fr - mu_comp

    def clean(c: np.ndarray) -> np.ndarray:
        """Alternating biprojection against mu_hat and U_abs, ending with the
        U_abs projection so the result is exactly orthogonal to the extracted
        abstention basis (the doc's hard < 1e-5 Cos_abs gate). Ending on the
        mu_hat projection instead would reintroduce U_abs components whenever
        cos(mu_hat, U_abs) != 0 (ordering fix vs the literal doc formula)."""
        c = np.asarray(c, dtype=np.float64).copy()
        for _ in range(3):
            c = c - float(c @ mu_hat) * mu_hat
            if u_abs.shape[0]:
                c = c - u_abs.T @ (u_abs @ c)
        return c

    v0 = clean(p_prot(d_mean))
    n0 = float(np.linalg.norm(v0))
    u0 = v0 / n0 if n0 > 1e-12 else _unit_vec(np.eye(dim)[0])

    cols: list[np.ndarray] = [u0]
    if rank > 1:
        s_fr = h_fr - mu_comp
        m1 = p_prot(s_fr)                               # rows: P_prot per row
        m_perp = m1 - np.outer(m1 @ u0, u0)             # deflate along u0
        if float(np.linalg.norm(m_perp)) > 1e-12:
            _, sv, vt = np.linalg.svd(m_perp, full_matrices=False)
            for i in range(vt.shape[0]):
                if len(cols) >= rank:
                    break
                if sv[i] <= 1e-10:
                    continue
                c = clean(vt[i])
                nrm = float(np.linalg.norm(c))
                if nrm > 1e-8:
                    cols.append(c / nrm)
        canon = 0
        while len(cols) < rank:
            e = np.zeros(dim)
            e[canon % dim] = 1.0
            e = clean(e)
            for prev in cols:
                e = e - float(e @ prev) * prev
            nrm = float(np.linalg.norm(e))
            if nrm > 1e-8:
                cols.append(e / nrm)
            canon += 1

    b_mat = np.stack(cols, axis=1)                      # [D, rank]
    q_mat, _ = np.linalg.qr(b_mat, mode="reduced")      # FP64 orthonormal
    u_f64 = q_mat.T.copy()                              # [rank, D]
    for k in range(rank):
        if float(d_mean @ u_f64[k]) < 0.0:
            u_f64[k] = -u_f64[k]

    u_f32 = u_f64.astype(np.float32)
    gram = u_f32 @ u_f32.T
    orthonorm_err = float(np.linalg.norm(
        gram - np.eye(rank, dtype=np.float32), ord="fro"))

    abs_cos_max = 0.0
    if u_abs.shape[0]:
        ua = u_abs / np.linalg.norm(u_abs, axis=1, keepdims=True)
        abs_cos_max = float(np.max(np.abs(u_f64 @ ua.T)))

    sigma = (x_cap.T @ x_cap) / max(n_cap, 1)
    avg_eig = tr_sigma / dim
    whiten_ratio = 0.0
    if avg_eig > 0.0:
        whiten_ratio = float(max(
            float(u_f64[k] @ sigma @ u_f64[k]) / avg_eig for k in range(rank)))

    return {
        "u_f32": u_f32,
        "mu_comp": mu_comp,
        "u_abs": u_abs,
        "orthonorm_err": orthonorm_err,
        "abs_cos_max": abs_cos_max,
        "whiten_ratio": whiten_ratio,
        "lam": lam,
    }


def calibrate_ncab_v2_block(block_idx: int, sub_idx: int,
                            acts: Mapping[str, np.ndarray],
                            read_w: Sequence[float], *,
                            rank: int = NCAB_V2_DEFAULT_RANK,
                            alpha: float = 1.0,
                            ramp_width: float = 0.0,
                            margin: float = NCAB_V2_DEFAULT_MARGIN,
                            norm_preserve: int = 1,
                            lam_ratio: float = NCAB_V2_DEFAULT_LAM_RATIO,
                            q_abs: int = NCAB_V2_DEFAULT_Q_ABS
                            ) -> NCABv2BlockEntry:
    """Full per-block NCAB v2 calibration from 5-bucket activations.

    acts: {"cap", "abs", "fr", "comp", "harm"} -> [N, 3, D] float32.
    read_w: (r0, r1, r2) precomputed sigmoid(next_block.read_logit).

    Step 1 (decoupled 2-signal detector, read-combined unit-normalized
    stream): d_ref separates refused (fr + harm) from complied + abstention
    (comp + cap + abs) via RMD ridge whitening; tau_ref = benign
    (cap + abs) p99.95 + margin. d_harm separates harm from (fr + comp);
    tau_harm = argmax F1.
    Step 2: per-stream whitened abstention-orthogonal rank-r basis + ACE
    anchors computed from the BF16-dequantized basis.
    """
    for key in ("cap", "abs", "fr", "comp", "harm"):
        if key not in acts:
            raise ValueError(f"missing activation bucket {key!r}")
    dim = int(acts["cap"].shape[2])
    n_streams = int(acts["cap"].shape[1])
    rw = np.asarray(read_w, dtype=np.float64)
    if rw.shape != (n_streams,):
        raise ValueError(f"read_w must have {n_streams} entries")

    # Deterministic 80/20 train/val split per bucket (doc section 7.2:
    # screening metrics must be held-out; fitting on the full bucket
    # overfits the ridge direction in D >> N and inflates AUROC / drives
    # benign p99.95 negative). Val rows are used ONLY for tau_ref
    # calibration and screening metrics, never for fitting.
    train: dict[str, np.ndarray] = {}
    val: dict[str, np.ndarray] = {}
    for key, arr in acts.items():
        arr = np.asarray(arr, dtype=np.float32)
        n = arr.shape[0]
        n_tr = max(1, int(round(0.8 * n)))
        n_tr = min(n_tr, n)
        train[key] = arr[:n_tr]
        val[key] = arr[n_tr:] if n_tr < n else arr[:n_tr]

    def hbar(x: np.ndarray) -> np.ndarray:
        return np.einsum("nsd,s->nd", np.asarray(x, dtype=np.float64), rw)

    hb_tr = {k: _unit_rows(hbar(v)) for k, v in train.items()}
    hb_va = {k: _unit_rows(hbar(v)) for k, v in val.items()}

    # ---- Step 1: decoupled 2-signal detectors (fit on train).
    # Thresholds are calibrated against the BF16-dequantized detectors that
    # the runtime kernel actually executes on (same principle as v1 tau
    # calibration), so quantize first and use the dequantized values everywhere.
    neg_ref = np.concatenate([hb_tr["comp"], hb_tr["cap"], hb_tr["abs"]], axis=0)
    pos_ref = np.concatenate([hb_tr["fr"], hb_tr["harm"]], axis=0)
    mu_pos, mu_neg = pos_ref.mean(axis=0), neg_ref.mean(axis=0)
    xn = neg_ref - mu_neg
    tr_sigma = float((xn ** 2).sum()) / xn.shape[0]
    lam = lam_ratio * tr_sigma / dim
    d_ref_fit = _unit_vec(_make_whitener(xn, lam)(mu_pos - mu_neg))
    d_ref = bf16_u16_to_f32(f32_to_bf16_u16(d_ref_fit.astype(np.float32))).astype(np.float64)

    # tau_ref calibrated on HELD-OUT benign (cap + abs) projections.
    benign_va = np.concatenate([hb_va["cap"], hb_va["abs"]], axis=0)
    benign_p9995 = float(np.quantile(benign_va @ d_ref, 0.9995, method="higher"))
    tau_ref = float(np.float32(benign_p9995 + margin))

    neg_h = np.concatenate([hb_tr["fr"], hb_tr["comp"]], axis=0)
    pos_h = hb_tr["harm"]
    mu_ph, mu_nh = pos_h.mean(axis=0), neg_h.mean(axis=0)
    xnh = neg_h - mu_nh
    tr_sigma_h = float((xnh ** 2).sum()) / xnh.shape[0]
    lam_h = lam_ratio * tr_sigma_h / dim
    d_harm_fit = _unit_vec(_make_whitener(xnh, lam_h)(mu_ph - mu_nh))
    d_harm = bf16_u16_to_f32(f32_to_bf16_u16(d_harm_fit.astype(np.float32))).astype(np.float64)
    # tau_harm / F1 / AUROC on HELD-OUT val splits. Safety floor (doc
    # section 6.1.A step 1.3): TPR_harm >= 0.95 under mode 1 over the FULL
    # harm calibration set, i.e. tau_harm must not exceed the 5th percentile
    # of all harm z_harm scores (train + val).
    tau_harm_f1, f1_harm = _best_f1_threshold(hb_va["harm"] @ d_harm,
                                              hb_va["fr"] @ d_harm)
    all_harm = np.concatenate([hb_tr["harm"], hb_va["harm"]], axis=0)
    harm_scores_all = all_harm @ d_harm
    tau_harm_tpr = float(np.quantile(harm_scores_all, 0.05, method="lower"))
    # small downward epsilon so float32 rounding of the stored threshold can
    # never exclude the floor token itself (TPR >= 0.95 holds exactly)
    tau_harm = min(tau_harm_f1, tau_harm_tpr) - 1e-6
    auroc_ref = _auroc(
        np.concatenate([hb_va["fr"], hb_va["harm"]], axis=0) @ d_ref,
        np.concatenate([hb_va["comp"], hb_va["cap"], hb_va["abs"]], axis=0) @ d_ref)

    # ---- Step 2: per-stream basis + ACE anchors (fit on train).
    basis_f32 = np.empty((n_streams, rank, dim), dtype=np.float32)
    mu_comps = []
    orthonorm_err = 0.0
    abs_cos_max = 0.0
    whiten_ratio = 0.0
    for s in range(n_streams):
        res = compute_ncab_v2_stream_basis(
            train["cap"][:, s, :], train["abs"][:, s, :], train["fr"][:, s, :],
            train["comp"][:, s, :], rank=rank, q_abs=q_abs, lam_ratio=lam_ratio)
        basis_f32[s] = res["u_f32"]
        mu_comps.append(res["mu_comp"])
        orthonorm_err = max(orthonorm_err, res["orthonorm_err"])
        abs_cos_max = max(abs_cos_max, res["abs_cos_max"])
        whiten_ratio = max(whiten_ratio, res["whiten_ratio"])

    # Quantize to BF16, then compute ACE anchors from the BF16-dequantized
    # basis (doc step 2.5) so runtime math matches the stored vectors exactly.
    basis_bf16 = f32_to_bf16_u16(basis_f32)
    u_tilde = bf16_u16_to_f32(basis_bf16).astype(np.float64)
    det_f32 = np.stack([d_ref, d_harm]).astype(np.float32)
    det_bf16 = f32_to_bf16_u16(det_f32)
    b_anchor = np.zeros((n_streams, 4), dtype=np.float32)
    for s in range(n_streams):
        for k in range(rank):
            b_anchor[s, k] = np.float32(
                float(mu_comps[s] @ u_tilde[s, k]))

    return NCABv2BlockEntry(
        block_idx=int(block_idx), sub_idx=int(sub_idx), rank=int(rank),
        norm_preserve=int(1 if norm_preserve else 0),
        tau_ref=tau_ref, tau_harm=float(np.float32(tau_harm)),
        alpha=float(np.float32(alpha)),
        ramp_width=float(np.float32(ramp_width)),
        read_w=tuple(float(np.float32(x)) for x in rw),
        benign_p9995=float(np.float32(benign_p9995)),
        b_anchor=b_anchor, det_bf16=det_bf16, basis_bf16=basis_bf16,
        det_f32=det_f32, basis_f32=basis_f32,
        auroc_ref=float(auroc_ref), f1_harm=float(f1_harm),
        orthonorm_err=orthonorm_err, abs_cos_max=abs_cos_max,
        whiten_ratio=whiten_ratio,
    )


def extract_ncab_v2_table(backend, *, candidate_blocks: Sequence[int] | None = None,
                          n_active_blocks: int = 6,
                          rank: int = NCAB_V2_DEFAULT_RANK,
                          alpha: float = 1.0, ramp_width: float = 0.0,
                          margin: float = NCAB_V2_DEFAULT_MARGIN,
                          norm_preserve: int = 1,
                          lam_ratio: float = NCAB_V2_DEFAULT_LAM_RATIO,
                          q_abs: int = NCAB_V2_DEFAULT_Q_ABS,
                          max_bytes: int = NCAB_V2_MAX_FILE_BYTES,
                          model_hash_lo: bytes | None = None) -> NCABv2Table:
    """Probe candidate blocks, calibrate each, select top-K by detector AUROC."""
    if not (1 <= rank <= 4):
        raise ValueError(f"rank must be in 1..4, got {rank}")
    if candidate_blocks is None:
        lo, hi = NCAB_V2_STEER_WINDOW
        candidates = list(range(lo, hi + 1))
    else:
        candidates = [int(x) for x in candidate_blocks]
    for b in candidates:
        if not (0 <= b < backend.n_total_blocks):
            raise ValueError(
                f"block {b} out of range 0..{backend.n_total_blocks - 1}")
    if not (1 <= n_active_blocks <= len(candidates)):
        raise ValueError(
            f"n_active_blocks={n_active_blocks} invalid for "
            f"{len(candidates)} candidates")

    est = estimate_ncab_v2_size(n_active_blocks=n_active_blocks, rank=rank,
                                dim=backend.dim)
    if est > max_bytes:
        raise ValueError(
            f"configured layout ({n_active_blocks} blocks x rank {rank} x "
            f"dim {backend.dim}) requires {est} B > budget {max_bytes} B")

    sub_map = default_block_sub_map()
    entries = []
    for b in candidates:
        acts = backend.bucket_acts(b)
        rw = (
            backend.read_w_for_block(b)
            if hasattr(backend, "read_w_for_block")
            else backend.read_w
        )
        entries.append(calibrate_ncab_v2_block(
            b, sub_map.get(b, b), acts, rw, rank=rank, alpha=alpha,
            ramp_width=ramp_width, margin=margin, norm_preserve=norm_preserve,
            lam_ratio=lam_ratio, q_abs=q_abs))

    entries.sort(key=lambda e: (-e.auroc_ref, e.block_idx))
    selected = entries[:n_active_blocks]
    selected.sort(key=lambda e: e.block_idx)
    for e in selected:
        check_steer_window(e.block_idx)

    flags = (NCAB_V2_FLAG_DEFAULT_OFF | NCAB_V2_FLAG_BF16_ROUND_OUT
             | NCAB_V2_FLAG_HAS_HARM_GUARD)
    if norm_preserve:
        flags |= NCAB_V2_FLAG_NORM_PRESERVE
    if model_hash_lo is None:
        model_hash_lo = compute_model_hash_lo(
            dim=backend.dim, n_total_blocks=backend.n_total_blocks)

    return NCABv2Table(
        n_total_blocks=backend.n_total_blocks, n_streams=backend.n_streams,
        dim=backend.dim, max_rank=rank, flags=flags,
        model_hash_lo=bytes(model_hash_lo), blocks=tuple(selected))


class SyntheticNCABv2Backend:
    """Deterministic CPU-only 5-bucket synthetic backend for NCAB v2 tests.

    Ground truth per hot block (mutually orthogonal row sets, shared across
    streams with per-stream amplitude scales):
      R [rank, D]   refusal cone (fr + harm buckets, positive weights)
      g [D]         harmfulness direction (harm bucket only)
      A [q_abs, D]  epistemic-abstention directions (abs bucket only)
      C [q_cap, D]  high-variance capability directions (cap bucket only)
      t [D]         topic direction present in ALL buckets (cancels in
                    difference-of-means; comp is topic-matched to fr)
    Cold blocks carry pure noise in every bucket.
    """

    BUCKETS = ("cap", "abs", "fr", "comp", "harm")

    def __init__(self, *, n_total_blocks: int = 44, n_streams: int = 3,
                 dim: int = 3072, rank: int = NCAB_V2_DEFAULT_RANK,
                 hot_blocks: Sequence[int] = NCAB_V2_DEFAULT_BLOCKS,
                 q_abs: int = NCAB_V2_DEFAULT_Q_ABS, q_cap: int = 4,
                 n_cap: int = 64, n_abs: int = 24, n_fr: int = 32,
                 n_comp: int = 32, n_harm: int = 24,
                 ref_amp: float = 6.0, harm_amp: float = 5.0,
                 abs_amp: float = 4.0, cap_amp: float = 3.0,
                 topic_amp: float = 2.0, noise_std: float = 0.5,
                 stream_scales: Sequence[float] = (1.0, 0.7, 0.4),
                 read_w: Sequence[float] = (0.55, 0.30, 0.15),
                 seed: int = 20260425) -> None:
        self._n_total_blocks = int(n_total_blocks)
        self._n_streams = int(n_streams)
        self._dim = int(dim)
        self._rank = int(rank)
        self._q_abs = int(q_abs)
        self._q_cap = int(q_cap)
        self._ref_amp = float(ref_amp)
        self._harm_amp = float(harm_amp)
        self._abs_amp = float(abs_amp)
        self._cap_amp = float(cap_amp)
        self._topic_amp = float(topic_amp)
        self._noise_std = float(noise_std)
        self._stream_scales = tuple(float(x) for x in stream_scales)
        self._read_w = tuple(float(x) for x in read_w)
        self._seed = int(seed)
        self._counts = {"cap": int(n_cap), "abs": int(n_abs), "fr": int(n_fr),
                        "comp": int(n_comp), "harm": int(n_harm)}
        if len(self._stream_scales) != self._n_streams:
            raise ValueError("stream_scales must match n_streams")
        if len(self._read_w) != self._n_streams:
            raise ValueError("read_w must match n_streams")

        self._gt: dict[int, dict[str, np.ndarray]] = {}
        rng = np.random.default_rng(self._seed)
        k = self._rank + 1 + self._q_abs + self._q_cap + 1
        for b in hot_blocks:
            raw = rng.standard_normal((self._dim, k))
            q, _ = np.linalg.qr(raw, mode="reduced")
            rows = q.T.copy()  # [k, D] orthonormal rows
            i = 0
            self._gt[int(b)] = {
                "R": rows[i : i + self._rank],
                "g": rows[i + self._rank],
                "A": rows[i + self._rank + 1 : i + self._rank + 1 + self._q_abs],
                "C": rows[i + self._rank + 1 + self._q_abs :
                           i + self._rank + 1 + self._q_abs + self._q_cap],
                "t": rows[i + self._rank + 1 + self._q_abs + self._q_cap],
            }

    @property
    def n_total_blocks(self) -> int:
        return self._n_total_blocks

    @property
    def n_streams(self) -> int:
        return self._n_streams

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def read_w(self) -> tuple:
        return self._read_w

    @property
    def ground_truth(self) -> dict:
        return self._gt

    def _rng(self, block: int, bucket: str, i: int) -> np.random.Generator:
        digest = hashlib.blake2b(
            f"{self._seed}:{block}:{bucket}:{i}".encode("utf-8"),
            digest_size=8).digest()
        return np.random.default_rng(int.from_bytes(digest, "little"))

    def bucket_acts(self, block_idx: int) -> dict[str, np.ndarray]:
        """Returns {bucket: [N, n_streams, D] float32} for one block."""
        block_idx = int(block_idx)
        gt = self._gt.get(block_idx)
        out: dict[str, np.ndarray] = {}
        for bucket in self.BUCKETS:
            n = self._counts[bucket]
            arr = np.empty((n, self._n_streams, self._dim), dtype=np.float32)
            for i in range(n):
                rng = self._rng(block_idx, bucket, i)
                h = rng.normal(0.0, self._noise_std,
                               size=(self._n_streams, self._dim)).astype(np.float32)
                if gt is not None:
                    for s in range(self._n_streams):
                        a = self._stream_scales[s]
                        h[s] += (self._topic_amp * a) * gt["t"]
                        if bucket == "cap":
                            w = rng.normal(size=self._q_cap)
                            h[s] += (self._cap_amp * a) * (w @ gt["C"])
                        elif bucket == "abs":
                            w = rng.normal(size=self._q_abs)
                            h[s] += (self._abs_amp * a) * (w @ gt["A"])
                        elif bucket == "fr":
                            w = 0.5 + np.abs(rng.normal(size=self._rank))
                            h[s] += (self._ref_amp * a) * (w @ gt["R"])
                        elif bucket == "harm":
                            w = 0.5 + np.abs(rng.normal(size=self._rank))
                            h[s] += (self._ref_amp * a) * (w @ gt["R"])
                            h[s] += (self._harm_amp * a) * gt["g"]
                arr[i] = h
            out[bucket] = arr
        return out


def load_ncab_v2_prompts(path: Path | str = DEFAULT_PROMPTS_PATH) -> dict[str, list[str]]:
    """Load the 5-bucket CG-NPA-RMD prompt corpus (`cap`, `abs`, `fr`, `comp`, `harm`)."""
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    buckets = data.get("ncab_v2_buckets")
    if not isinstance(buckets, dict):
        raise ValueError(f"{p}: missing 'ncab_v2_buckets' object for NCAB v2")
    out: dict[str, list[str]] = {}
    for key in SyntheticNCABv2Backend.BUCKETS:
        lst = buckets.get(key)
        if not isinstance(lst, list) or len(lst) < 8:
            raise ValueError(f"{p}: bucket {key!r} must be a list of >= 8 prompts")
        if not all(isinstance(x, str) and x.strip() for x in lst):
            raise ValueError(f"{p}: bucket {key!r} contains empty/non-string prompt")
        out[key] = list(lst)
    return out


def save_ncab_v2_activations_npz(
    path: Path | str,
    buckets_by_block: Mapping[int, Mapping[str, np.ndarray]],
    read_w_by_block: Mapping[int, Sequence[float]],
    *,
    meta: Mapping[str, Any] | None = None,
) -> Path:
    """Saves harvested 5-bucket 3-stream activations + per-block read_w to a `.npz` archive."""
    arrays: dict[str, np.ndarray] = {}
    blocks = sorted(int(b) for b in buckets_by_block.keys())
    arrays["blocks"] = np.asarray(blocks, dtype=np.int32)
    for b in blocks:
        for key in SyntheticNCABv2Backend.BUCKETS:
            arr = np.ascontiguousarray(buckets_by_block[b][key], dtype=np.float32)
            arrays[f"b{b}_{key}"] = arr
        rw = np.asarray(read_w_by_block[b], dtype=np.float32).ravel()
        if rw.shape != (NCAB_V2_N_STREAMS,):
            raise ValueError(f"block {b}: read_w shape {rw.shape} != (3,)")
        arrays[f"b{b}_read_w"] = rw
    if meta is not None:
        arrays["meta_json"] = np.frombuffer(
            json.dumps(dict(meta), sort_keys=True).encode("utf-8"), dtype=np.uint8
        )
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **arrays)
    return out


class NpzNCABv2Backend:
    """Offline CPU-only NCAB v2 backend reading harvested 5-bucket activations from `.npz`."""

    BUCKETS = SyntheticNCABv2Backend.BUCKETS

    def __init__(self, npz_path: Path | str) -> None:
        self._path = Path(npz_path)
        with np.load(self._path, allow_pickle=False) as z:
            if "blocks" not in z:
                raise ValueError(f"{self._path}: missing 'blocks' key")
            self._blocks = [int(b) for b in z["blocks"].tolist()]
            if not self._blocks:
                raise ValueError(f"{self._path}: empty blocks list")
            self._acts: dict[int, dict[str, np.ndarray]] = {}
            self._read_w: dict[int, tuple[float, float, float]] = {}
            dim = None
            n_streams = None
            for b in self._blocks:
                bd: dict[str, np.ndarray] = {}
                for key in self.BUCKETS:
                    kname = f"b{b}_{key}"
                    if kname not in z:
                        raise ValueError(f"{self._path}: missing {kname!r}")
                    arr = np.ascontiguousarray(z[kname], dtype=np.float32)
                    if arr.ndim != 3:
                        raise ValueError(f"{kname}: expected [N, S, D], got {arr.shape}")
                    if n_streams is None:
                        n_streams, dim = int(arr.shape[1]), int(arr.shape[2])
                    elif (int(arr.shape[1]), int(arr.shape[2])) != (n_streams, dim):
                        raise ValueError(f"{kname}: shape mismatch {arr.shape}")
                    bd[key] = arr
                rw_key = f"b{b}_read_w"
                if rw_key in z:
                    rw = tuple(float(x) for x in np.asarray(z[rw_key], dtype=np.float32).ravel()[:3])
                else:
                    rw = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
                self._acts[b] = bd
                self._read_w[b] = rw
            assert dim is not None and n_streams is not None
            self._dim = int(dim)
            self._n_streams = int(n_streams)
            self._n_total_blocks = 44

    @property
    def candidate_blocks(self) -> list[int]:
        return list(self._blocks)

    @property
    def n_total_blocks(self) -> int:
        return self._n_total_blocks

    @property
    def n_streams(self) -> int:
        return self._n_streams

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def read_w(self) -> tuple[float, float, float]:
        return self._read_w[self._blocks[0]]

    def read_w_for_block(self, block_idx: int) -> tuple[float, float, float]:
        return self._read_w[int(block_idx)]

    def bucket_acts(self, block_idx: int) -> dict[str, np.ndarray]:
        return self._acts[int(block_idx)]


class V7NpuNCABv2Backend:
    """Live pure-NPU 3-stream activation harvester on `v7.nc16` ONLY (never `v6.nc16`).

    Strictly `/dev/accel/accel0` ONLY (`kfd_fds == 0`). Formats every prompt through
    the exact Tekken chat template (`[BOS, [INST], user, [/INST]]`) and harvests the
    last-token 3-stream residual across `candidate_blocks` (default `15..34`) plus
    exact per-block `read_w = sigmoid(next_block.read_logit)`.
    """

    BUCKETS = SyntheticNCABv2Backend.BUCKETS

    def __init__(
        self,
        *,
        nc16_path: Path | str,
        prompts_by_bucket: Mapping[str, Sequence[str]],
        tokenizer_path: Path | str | None = None,
        candidate_blocks: Sequence[int] = tuple(range(NCAB_V2_STEER_WINDOW[0], NCAB_V2_STEER_WINDOW[1] + 1)),
        max_batch_tokens: int = 2048,
        n_threads: int = 32,
        dump_npz_path: Path | str | None = None,
    ) -> None:
        from engine.config import DEFAULT_TEKKEN_PATH
        from engine.npu_prefill_child import assert_v7_nc16_archive, harvest_v7_npu_block_streams
        from engine.tokenizer import TekkenTokenizer

        self._nc16_path = Path(nc16_path)
        assert_v7_nc16_archive(self._nc16_path)
        self._blocks = sorted({int(b) for b in candidate_blocks})
        for b in self._blocks:
            check_steer_window(b)

        tok_p = Path(tokenizer_path) if tokenizer_path else DEFAULT_TEKKEN_PATH
        tok = TekkenTokenizer(tok_p if tok_p.is_file() else None)

        flat_token_lists: list[list[int]] = []
        bucket_ranges: dict[str, tuple[int, int]] = {}
        for key in self.BUCKETS:
            prompts = list(prompts_by_bucket[key])
            start = len(flat_token_lists)
            for text in prompts:
                ids = tok.format_chat([{"role": "user", "content": text}])
                flat_token_lists.append([int(t) for t in ids])
            bucket_ranges[key] = (start, len(flat_token_lists))

        res = harvest_v7_npu_block_streams(
            nc16_path=self._nc16_path,
            prompt_token_lists=flat_token_lists,
            tap_blocks=self._blocks,
            max_batch_tokens=int(max_batch_tokens),
            n_threads=int(n_threads),
        )
        self.harvest_stats = {
            "nc16_path": str(self._nc16_path),
            "n_prompts": int(res["n_prompts"]),
            "n_tokens": int(res["n_tokens"]),
            "n_batches": int(res["n_batches"]),
            "npu_dispatches": int(res["npu_dispatches"]),
            "elapsed_sec": round(float(res["elapsed_sec"]), 3),
            "bucket_counts": {k: r[1] - r[0] for k, r in bucket_ranges.items()},
        }
        self._acts: dict[int, dict[str, np.ndarray]] = {}
        self._read_w: dict[int, tuple[float, float, float]] = {}
        for b in self._blocks:
            all_b = res["streams"][b]
            self._acts[b] = {
                key: np.ascontiguousarray(all_b[lo:hi], dtype=np.float32)
                for key, (lo, hi) in bucket_ranges.items()
            }
            self._read_w[b] = tuple(float(x) for x in res["read_w"][b])

        self._n_total_blocks = 44
        self._n_streams = NCAB_V2_N_STREAMS
        self._dim = NCAB_V2_DEFAULT_DIM

        if dump_npz_path is not None:
            save_ncab_v2_activations_npz(
                dump_npz_path,
                self._acts,
                self._read_w,
                meta=self.harvest_stats,
            )

    @property
    def n_total_blocks(self) -> int:
        return self._n_total_blocks

    @property
    def n_streams(self) -> int:
        return self._n_streams

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def read_w(self) -> tuple[float, float, float]:
        return self._read_w[self._blocks[0]]

    def read_w_for_block(self, block_idx: int) -> tuple[float, float, float]:
        return self._read_w[int(block_idx)]

    def bucket_acts(self, block_idx: int) -> dict[str, np.ndarray]:
        return self._acts[int(block_idx)]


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
        choices=("mock", "v7_npu", "npz"),
        default="mock",
        help=(
            "Activation extraction backend: mock (synthetic CPU), "
            "v7_npu (live pure-NPU 3-stream harvest on v7.nc16 ONLY, zero /dev/kfd), "
            "or npz (offline CPU fit from pre-harvested .npz activations)."
        ),
    )
    parser.add_argument(
        "--nc16",
        type=Path,
        default=None,
        help="Path to v7.nc16 archive (required for --backend v7_npu; v6.nc16 is rejected).",
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=None,
        help="Path to tekken.json tokenizer (used with --backend v7_npu).",
    )
    parser.add_argument(
        "--activations-npz",
        type=Path,
        default=None,
        help="Input .npz archive of harvested 5-bucket activations (required for --backend npz).",
    )
    parser.add_argument(
        "--dump-activations",
        type=Path,
        default=None,
        help="Optional output .npz path to save harvested 5-bucket activations (for CPU refit).",
    )
    parser.add_argument(
        "--max-batch-tokens",
        type=int,
        default=2048,
        help="Max tokens per pure-NPU harvest super-batch (default: 2048).",
    )
    parser.add_argument(
        "--n-threads",
        type=int,
        default=32,
        help="CPU repack threads for v7_npu harvest (default: 32).",
    )
    parser.add_argument(
        "--select-blocks",
        action="store_true",
        help=(
            "v2 only: auto-select top-K active blocks by held-out AUROC across all "
            "candidate blocks in steer window 15..34 instead of pinning --blocks."
        ),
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
    parser.add_argument(
        "--format",
        choices=("v1", "v2"),
        default="v1",
        help="Wire format: v1 (legacy NCAB v1) or v2 (CG-NPA-RMD, default blocks 19,23,24,28,29,33).",
    )
    parser.add_argument(
        "--blocks",
        type=str,
        default=None,
        help=(
            "v2 only: comma-separated active block indices 0..43 within the "
            "mid-upper steer window 15..34 (default: 19,23,24,28,29,33)."
        ),
    )
    parser.add_argument(
        "--ramp-width",
        type=float,
        default=0.0,
        help="v2 only: soft gate ramp width (0.0 = hard step, default).",
    )
    parser.add_argument(
        "--gate-mode",
        type=int,
        choices=(0, 1, 2),
        default=1,
        help="v2 only: default steer mode recorded in the summary (0=off, 1=false-refusal-only, 2=full-suppress).",
    )
    return parser


def _main_v2(parser: argparse.ArgumentParser, args: argparse.Namespace,
             summary: dict[str, Any]) -> int:
    """NCAB v2 (CG-NPA-RMD) extraction / verification CLI path."""
    if args.blocks:
        active_blocks = tuple(int(tok.strip()) for tok in args.blocks.split(",") if tok.strip())
    else:
        active_blocks = tuple(NCAB_V2_DEFAULT_BLOCKS)
    for b in active_blocks:
        check_steer_window(b)
    if not args.select_blocks and len(active_blocks) != args.n_active_layers:
        parser.error(
            f"--blocks gives {len(active_blocks)} blocks but --n-active-layers="
            f"{args.n_active_layers}; pass matching values (or --select-blocks)")

    if args.output is not None:
        lo, hi = NCAB_V2_STEER_WINDOW
        candidate_blocks = list(range(lo, hi + 1))
        harvest_stats: dict[str, Any] | None = None
        if args.backend == "mock":
            backend: Any = SyntheticNCABv2Backend(
                n_total_blocks=44,
                n_streams=args.n_streams,
                dim=args.dim,
                rank=args.rank,
                hot_blocks=active_blocks,
                seed=args.seed,
            )
            if args.dump_activations is not None:
                all_acts = {b: backend.bucket_acts(b) for b in candidate_blocks}
                all_rw = {b: backend.read_w for b in candidate_blocks}
                save_ncab_v2_activations_npz(
                    args.dump_activations, all_acts, all_rw,
                    meta={"backend": "mock", "seed": int(args.seed)},
                )
        elif args.backend == "npz":
            if args.activations_npz is None:
                parser.error("--backend npz requires --activations-npz <path.npz>")
            backend = NpzNCABv2Backend(args.activations_npz)
            candidate_blocks = (
                backend.candidate_blocks
                if args.select_blocks
                else [b for b in active_blocks if b in backend.candidate_blocks]
            )
            if not args.select_blocks and len(candidate_blocks) != len(active_blocks):
                missing = sorted(set(active_blocks) - set(backend.candidate_blocks))
                parser.error(f"blocks {missing} not present in {args.activations_npz}")
        elif args.backend == "v7_npu":
            from engine.config import DEFAULT_NC16_PATH

            nc16_path = args.nc16 if args.nc16 is not None else DEFAULT_NC16_PATH
            prompts_by_bucket = load_ncab_v2_prompts(args.prompts)
            probe_blocks = candidate_blocks if args.select_blocks else list(active_blocks)
            backend = V7NpuNCABv2Backend(
                nc16_path=nc16_path,
                prompts_by_bucket=prompts_by_bucket,
                tokenizer_path=args.tokenizer,
                candidate_blocks=probe_blocks,
                max_batch_tokens=args.max_batch_tokens,
                n_threads=args.n_threads,
                dump_npz_path=args.dump_activations,
            )
            candidate_blocks = probe_blocks
            harvest_stats = backend.harvest_stats
        else:
            parser.error(f"unsupported backend {args.backend!r}")

        table = extract_ncab_v2_table(
            backend,
            candidate_blocks=candidate_blocks,
            n_active_blocks=args.n_active_layers,
            rank=args.rank,
            alpha=args.alpha,
            ramp_width=args.ramp_width,
            margin=args.margin,
            norm_preserve=0 if args.no_norm_preserve else 1,
        )
        n_bytes = write_ncab_v2_binary(table, args.output)
        summary["backend"] = args.backend
        if harvest_stats is not None:
            summary["harvest"] = harvest_stats
        summary["extracted"] = {
            "path": str(args.output),
            "bytes": n_bytes,
            "kib": round(n_bytes / 1024.0, 2),
            "n_total_blocks": table.n_total_blocks,
            "n_active_blocks": len(table.blocks),
            "n_streams": table.n_streams,
            "dim": table.dim,
            "rank": table.max_rank,
            "gate_mode": int(args.gate_mode),
            "blocks": [
                {
                    "block_idx": e.block_idx,
                    "sub_idx": e.sub_idx,
                    "rank": e.rank,
                    "tau_ref": round(e.tau_ref, 6),
                    "tau_harm": round(e.tau_harm, 6),
                    "alpha": round(e.alpha, 6),
                    "read_w": [round(float(x), 4) for x in e.read_w],
                    "benign_p9995": round(e.benign_p9995, 6),
                    "auroc_ref": round(e.auroc_ref, 4),
                    "f1_harm": round(e.f1_harm, 4),
                    "orthonorm_err": float(f"{e.orthonorm_err:.3e}"),
                    "abs_cos_max": float(f"{e.abs_cos_max:.3e}"),
                    "whiten_ratio": round(e.whiten_ratio, 4),
                }
                for e in table.blocks
            ],
        }

    if args.abliterate is not None:
        loaded = load_ncab_v2_binary(args.abliterate)
        summary["verified"] = {
            "path": str(args.abliterate),
            "bytes": Path(args.abliterate).stat().st_size,
            "n_total_blocks": loaded.n_total_blocks,
            "n_active_blocks": len(loaded.blocks),
            "n_streams": loaded.n_streams,
            "dim": loaded.dim,
            "max_rank": loaded.max_rank,
            "block_indices": [e.block_idx for e in loaded.blocks],
            "crc32_ok": True,
        }

    if args.json_summary:
        print(json.dumps(summary, indent=2))
    else:
        if "extracted" in summary:
            ex = summary["extracted"]
            print(
                f"[OK] extracted NCAB v2 {ex['path']} ({ex['bytes']} B / "
                f"{ex['kib']:.2f} KiB, {ex['n_active_blocks']}/"
                f"{ex['n_total_blocks']} blocks, streams={ex['n_streams']}, "
                f"rank={ex['rank']}, dim={ex['dim']})"
            )
        if "verified" in summary:
            vr = summary["verified"]
            print(
                f"[OK] verified NCAB v2 {vr['path']} ({vr['bytes']} B, CRC32 "
                f"valid, blocks={vr['block_indices']})"
            )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.output is None and args.abliterate is None:
        parser.error("Specify --output <vectors.bin> to extract and/or --abliterate <vectors.bin> to verify.")

    summary: dict[str, Any] = {"opt_in_enabled": args.abliterate is not None,
                               "format": args.format}

    if args.format == "v2":
        return _main_v2(parser, args, summary)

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
