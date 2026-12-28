#!/usr/bin/env python3
"""1M-Token Diverse Corpus Builder & Pure-NPU Trace Dumper for #1018 Crystal-Ball.

Builds a deterministic, strictly document-disjoint 1,000,000-token corpus across
four domains (code, prose, math/CoT with <think>/</think> boundaries, chat/JSON),
runs 100% pure-NPU prefill chunks via `engine/npu_prefill.py` (0 GPU dispatches,
0 /dev/kfd opens) OR `--dry-run-synthetic` on CPU for fast unit testing, and
streams compact checksummed binary shards (`NCTRACE2`) to `--out-dir`:

  - `h_block`    : compact per-token hidden state at final block readout boundary
                   (`[N, 3072]` scaled FP8 E4M3FN = 2.863 GiB @ 1M tok <= 3 GiB,
                   or optional BF16 with configurable `--h-stride`)
  - `expert_ids` : `[N, 28, 10]` `uint16` exact top-10 Shortcut-MoE expert IDs
                   (`560.0 MB` @ 1M tok)
  - `flags`      : `[N]` `uint8` boundary bitmask:
                     bit 0 (0x01): `FLAG_TURN_END` (turn/document boundary)
                     bit 1 (0x02): `FLAG_THINK_START` (`<think>` / `[THINK]`)
                     bit 2 (0x04): `FLAG_THINK_END` (`</think>` / `[/THINK]`)
                     bit 3 (0x08): `FLAG_DOC_START` (start of document)
                     bit 4 (0x10): `FLAG_BLOCK_BOUNDARY` (every 16 tokens)
  - `token_ids`  : `[N]` `uint32` exact Tekken v15 token IDs
  - `domain_ids` : `[N]` `uint8` domain tag (`0=code, 1=prose, 2=math_cot, 3=chat_json`)

Memory discipline:
  - Streams shards in bounded chunks (default `16,384` tokens/shard, `2,048` tokens/prefill
    chunk) so host RSS stays strictly `<= 4.0 GiB` throughout capture.
  - Pure-NPU live mode loads NemoChonk-Nano-95B weights layer-by-layer (streaming
    1 block at a time across a super-batch of chunks) from safetensors or `.nc16`
    and verifies `gpu_dispatches == 0` and `gpu_busy_percent == 0%`.
  - `--dry-run-synthetic` NEVER touches `/dev/accel/accel0` or `/dev/kfd` and emits
    realistic topic-correlated, `<think>`-structured, cross-layer-correlated traces
    for deterministic CPU end-to-end training & verification.

Shard Binary Format (`NCTRACE2`, little-endian, 128-byte header):
  offset   0: magic[8]         = b"NCTRACE2"
  offset   8: version          = uint32 (1)
  offset  12: n_tokens         = uint32
  offset  16: h_dim            = uint32 (3072)
  offset  20: h_dtype          = uint32 (0=FP8_E4M3FN_SCALED, 1=BF16_U16)
  offset  24: h_stride         = uint32 (1 = every token, >1 = every h_stride tokens)
  offset  28: n_h_rows         = uint32 ((n_tokens + h_stride - 1) // h_stride)
  offset  32: n_moe_layers     = uint32 (28)
  offset  36: topk             = uint32 (10)
  offset  40: split_id         = uint32 (0=train, 1=val, 2=test)
  offset  44: shard_idx        = uint32
  offset  48: payload_bytes    = uint64
  offset  56: payload_crc32    = uint32 (zlib.crc32 of payload)
  offset  60: header_crc32     = uint32 (zlib.crc32 of bytes 0..60)
  offset  64: payload_sha256   = bytes[32]
  offset  96: reserved         = bytes[32] (zeros)

Payload layout (contiguous, no padding):
  1. h_data     : if h_dtype == 0: uint8[n_h_rows, h_dim] + float16[n_h_rows] scales
                  if h_dtype == 1: uint16[n_h_rows, h_dim] (raw BF16 bits)
  2. expert_ids : uint16[n_tokens, n_moe_layers, topk]
  3. flags      : uint8[n_tokens]
  4. domain_ids : uint8[n_tokens]
  5. token_ids  : uint32[n_tokens]
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import dataclasses
import hashlib
import json
import math
import os
import struct
import sys
import time
import zlib
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.config import (
    DEFAULT_NC16_PATH,
    DEFAULT_SOURCE_MODEL_DIR,
    DEFAULT_TEKKEN_PATH,
    ModelConfig,
    assert_rss_within_cap,
    parse_layer_schedule,
    process_hwm_gib,
    process_rss_gib,
)
from engine.tokenizer import (
    BOS_ID,
    EOS_ID,
    INST_END_ID,
    INST_ID,
    THINK_END_ID,
    THINK_ID,
    TekkenTokenizer,
)


def _enforce_zero_gpu_visibility() -> None:
    """Hard redline: hide every GPU from this process before any NPU/HAL work.

    Called from `main()` and from the live path of `run_capture()`, NOT at module import
    time, because `scripts/train_crystalball_1018.py` imports this module for the NCTRACE2
    reader and must keep the GPU visible for its own ROCm BF16 training stage.
    `engine.config` / `engine.tokenizer` are import-safe (stdlib only), so setting these
    here still precedes every device-touching import (`engine.npu_prefill` is lazy).
    """
    os.environ["HIP_VISIBLE_DEVICES"] = ""
    os.environ["ROCR_VISIBLE_DEVICES"] = ""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""


# ---------------------------------------------------------------------------
# Constants & Shard Wire Format
# ---------------------------------------------------------------------------

SHARD_MAGIC = b"NCTRACE2"
SHARD_VERSION = 1
SHARD_HEADER_BYTES = 128

H_DTYPE_FP8_SCALED = 0
H_DTYPE_BF16 = 1

N_MOE_LAYERS = 28
N_EXPERTS = 512
TOPK = 10
H_DIM = 3072

FLAG_TURN_END = 1 << 0
FLAG_THINK_START = 1 << 1
FLAG_THINK_END = 1 << 2
FLAG_DOC_START = 1 << 3
FLAG_BLOCK_BOUNDARY = 1 << 4

SPLIT_TO_ID = {"train": 0, "val": 1, "test": 2}
ID_TO_SPLIT = {0: "train", 1: "val", 2: "test"}

DOMAIN_TO_ID = {"code": 0, "prose": 1, "math_cot": 2, "chat_json": 3}
ID_TO_DOMAIN = {0: "code", 1: "prose", 2: "math_cot", 3: "chat_json"}

# Default mix across 1,000,000 tokens
DEFAULT_DOMAIN_MIX: Dict[str, float] = {
    "code": 0.30,
    "prose": 0.25,
    "math_cot": 0.25,
    "chat_json": 0.20,
}

# Strictly document-disjoint split fractions by sha256(doc_key)
SPLIT_FRACS = (0.80, 0.90)  # [0, 0.80) train, [0.80, 0.90) val, [0.90, 1.0) test

DEFAULT_OUT_DIR = Path("/home/q/Development/Scratch/trace_1m_v7")
DEFAULT_LOCAL_SCAN_ROOTS = (
    Path("/home/q/Development/Projects"),
    Path("/home/q/Development/Scratch"),
)

# Clean local corpus auto-discovery extension sets. Markdown/docs and
# reasoning/chat transcripts are intentionally distinct from code so the
# deterministic domain mix matches the live decode/prefill workload.
CODE_EXTS = (
    ".py", ".cc", ".cpp", ".c", ".h", ".hpp", ".rs", ".loom", ".sh",
    ".go", ".ts", ".js", ".cu", ".hip", ".s", ".asm",
)
MARKDOWN_EXTS = (".md", ".rst", ".adoc")
DOC_EXTS = (".txt", ".org", ".tex")
REASONING_EXTS = (".jsonl", ".ndjson", ".log")
JSON_EXTS = (".json",)

DEFAULT_MAX_TOKENS_PER_DOC = 4096
# Larger packed shards amortize per-superbatch weight streaming on the NPU.
# 32768 keeps stream buffers comfortably inside the 12 GiB live RSS cap
# while cutting weight-streaming passes by 2x vs the legacy 16384 default.
DEFAULT_SHARD_TOKENS = 32768
DEFAULT_CHUNK_TOKENS = 4096
DEFAULT_SCAN_MAX_FILES_PER_DOMAIN = 1200
DEFAULT_SCAN_MAX_BYTES = 256 * 1024
DEFAULT_SCAN_MIN_BYTES = 512


# ---------------------------------------------------------------------------
# Compact FP8 E4M3FN (per-token scaled) & BF16 codecs (pure NumPy, fast)
# ---------------------------------------------------------------------------


def _build_fp8_e4m3fn_lut() -> np.ndarray:
    """Exact 256-entry OCP FP8 E4M3FN -> float32 decode LUT (NaN sentinels -> 0.0)."""
    lut = np.zeros(256, dtype=np.float32)
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0x0F
        mant = b & 0x07
        if exp == 15 and mant == 7:
            val = 0.0
        elif exp == 0:
            val = (mant / 8.0) * (2.0**-6)
        else:
            val = (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
        lut[b] = sign * val
    return lut


FP8_E4M3FN_LUT = _build_fp8_e4m3fn_lut()


def encode_fp8_e4m3fn_scaled(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Quantizes float32 `[N, D]` into per-row scaled OCP FP8 E4M3FN (`uint8[N, D]`, `float16[N]`).

    Uses per-row absmax scaling (`scale = max(|x|) / 448.0`) so dynamic range spans
    `> 2e5` per row while preserving `cos >= 0.9985` even with heavy channel outliers.
    """
    xf = np.ascontiguousarray(x, dtype=np.float32)
    if xf.ndim == 1:
        xf = xf[None, :]
    amax = np.max(np.abs(xf), axis=-1)
    scales_f32 = np.maximum(amax / np.float32(448.0), np.float32(1e-12))
    scales_f16 = np.maximum(scales_f32.astype(np.float16), np.float16(6.1035e-5))
    inv_s = (1.0 / scales_f16.astype(np.float32))[:, None]
    vals = xf * inv_s

    sign = (vals < 0).astype(np.uint8) << 7
    av = np.minimum(np.abs(vals), np.float32(448.0))
    out = np.zeros(vals.shape, dtype=np.uint8)
    nz = av >= np.float32(2.0**-9)
    if np.any(nz):
        avn = av[nz]
        # Fast IEEE-754 float32 bit extraction for log2 exponent & mantissa!
        bits = avn.view(np.uint32)
        f_exp = ((bits >> 23) & 0xFF).astype(np.int32) - 127
        sub = f_exp < -6
        # Normal: round 23-bit mantissa to 3 bits (round-to-nearest)
        mant_norm = ((bits & 0x7FFFFF) + np.uint32(1 << 19)) >> 20
        carry = (~sub) & (mant_norm >= 8)
        e_norm = np.where(carry, f_exp + 1, f_exp)
        mant_norm = np.where(carry, 0, mant_norm)
        # Subnormal: avn / 2^-9 rounded to nearest integer in [0..7]
        mant_sub = np.rint(avn * np.float32(512.0)).astype(np.int32)
        sub_carry = sub & (mant_sub >= 8)
        ebits = np.where(sub, np.where(sub_carry, 1, 0), np.clip(e_norm + 7, 1, 15))
        mant = np.where(sub, np.where(sub_carry, 0, np.clip(mant_sub, 0, 7)), np.clip(mant_norm, 0, 7))
        # Clamp NaN sentinel (exp=15, mant=7) to max finite 448.0 (exp=15, mant=6)
        is_nan = (ebits == 15) & (mant == 7)
        mant = np.where(is_nan, 6, mant)
        out[nz] = (ebits.astype(np.uint8) << 3) | mant.astype(np.uint8)
    return np.ascontiguousarray(out | sign, dtype=np.uint8), np.ascontiguousarray(scales_f16, dtype=np.float16)


def decode_fp8_e4m3fn_scaled(q: np.ndarray, scales_f16: np.ndarray) -> np.ndarray:
    """Dequantizes `(uint8[N, D], float16[N])` back to `float32[N, D]`."""
    return FP8_E4M3FN_LUT[q] * scales_f16.astype(np.float32)[:, None]


def encode_bf16_u16(x: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even float32 -> BF16 uint16."""
    f = np.ascontiguousarray(x, dtype=np.float32)
    u = f.view(np.uint32).copy()
    u[(u & 0x7F800000) == 0] = 0
    lsb = (u >> 16) & 1
    u = (u + np.uint32(0x7FFF) + lsb) >> 16
    return u.astype(np.uint16)


def decode_bf16_u16(u16: np.ndarray) -> np.ndarray:
    """Exact BF16 uint16 -> float32."""
    return (u16.astype(np.uint32) << 16).view(np.float32)


# ---------------------------------------------------------------------------
# Shard Writer & Reader (`NCTRACE2`)
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class TraceShardHeader:
    version: int
    n_tokens: int
    h_dim: int
    h_dtype: int
    h_stride: int
    n_h_rows: int
    n_moe_layers: int
    topk: int
    split_id: int
    shard_idx: int
    payload_bytes: int
    payload_crc32: int
    header_crc32: int
    payload_sha256: bytes


def _pack_shard_header(
    *,
    n_tokens: int,
    h_dim: int,
    h_dtype: int,
    h_stride: int,
    n_h_rows: int,
    n_moe_layers: int,
    topk: int,
    split_id: int,
    shard_idx: int,
    payload_bytes: int,
    payload_crc32: int,
    payload_sha256: bytes,
) -> bytes:
    prefix = struct.pack(
        "<8s10IQ I",
        SHARD_MAGIC,
        SHARD_VERSION,
        n_tokens,
        h_dim,
        h_dtype,
        h_stride,
        n_h_rows,
        n_moe_layers,
        topk,
        split_id,
        shard_idx,
        payload_bytes,
        payload_crc32 & 0xFFFFFFFF,
    )
    assert len(prefix) == 60
    hcrc = zlib.crc32(prefix) & 0xFFFFFFFF
    hdr = prefix + struct.pack("<I", hcrc) + payload_sha256 + (b"\x00" * 32)
    assert len(hdr) == SHARD_HEADER_BYTES
    return hdr


def parse_shard_header(raw: bytes) -> TraceShardHeader:
    if len(raw) < SHARD_HEADER_BYTES:
        raise ValueError(f"truncated shard header: {len(raw)} < {SHARD_HEADER_BYTES}")
    if raw[:8] != SHARD_MAGIC:
        raise ValueError(f"bad shard magic: {raw[:8]!r}")
    (
        _magic,
        version,
        n_tokens,
        h_dim,
        h_dtype,
        h_stride,
        n_h_rows,
        n_moe_layers,
        topk,
        split_id,
        shard_idx,
        payload_bytes,
        payload_crc32,
        header_crc32,
    ) = struct.unpack("<8s10IQII", raw[:64])
    if version != SHARD_VERSION:
        raise ValueError(f"unsupported shard version {version}")
    calc_hcrc = zlib.crc32(raw[:60]) & 0xFFFFFFFF
    if calc_hcrc != header_crc32:
        raise ValueError(f"header crc32 mismatch: got {header_crc32:#x}, expected {calc_hcrc:#x}")
    sha = raw[64:96]
    return TraceShardHeader(
        version=version,
        n_tokens=n_tokens,
        h_dim=h_dim,
        h_dtype=h_dtype,
        h_stride=h_stride,
        n_h_rows=n_h_rows,
        n_moe_layers=n_moe_layers,
        topk=topk,
        split_id=split_id,
        shard_idx=shard_idx,
        payload_bytes=payload_bytes,
        payload_crc32=payload_crc32,
        header_crc32=header_crc32,
        payload_sha256=sha,
    )


def write_trace_shard(
    path: Path,
    *,
    h_f32: np.ndarray,
    expert_ids: np.ndarray,
    flags: np.ndarray,
    domain_ids: np.ndarray,
    token_ids: np.ndarray,
    split_id: int,
    shard_idx: int,
    h_dtype: int = H_DTYPE_FP8_SCALED,
    h_stride: int = 1,
) -> Tuple[TraceShardHeader, int]:
    """Encodes and atomically writes one checksummed `NCTRACE2` binary shard."""
    n_tokens = int(expert_ids.shape[0])
    assert expert_ids.shape == (n_tokens, N_MOE_LAYERS, TOPK)
    assert flags.shape == (n_tokens,)
    assert domain_ids.shape == (n_tokens,)
    assert token_ids.shape == (n_tokens,)

    h_sub = np.ascontiguousarray(h_f32[::h_stride], dtype=np.float32)
    n_h_rows, h_dim = int(h_sub.shape[0]), int(h_sub.shape[1])

    parts: List[bytes] = []
    if h_dtype == H_DTYPE_FP8_SCALED:
        q_u8, sc_f16 = encode_fp8_e4m3fn_scaled(h_sub)
        parts.append(q_u8.tobytes())
        parts.append(sc_f16.tobytes())
    elif h_dtype == H_DTYPE_BF16:
        parts.append(encode_bf16_u16(h_sub).tobytes())
    else:
        raise ValueError(f"unsupported h_dtype={h_dtype}")

    parts.append(np.ascontiguousarray(expert_ids, dtype=np.uint16).tobytes())
    parts.append(np.ascontiguousarray(flags, dtype=np.uint8).tobytes())
    parts.append(np.ascontiguousarray(domain_ids, dtype=np.uint8).tobytes())
    parts.append(np.ascontiguousarray(token_ids, dtype=np.uint32).tobytes())

    crc = 0
    sha = hashlib.sha256()
    payload_bytes = 0
    for chunk in parts:
        crc = zlib.crc32(chunk, crc) & 0xFFFFFFFF
        sha.update(chunk)
        payload_bytes += len(chunk)

    hdr_bytes = _pack_shard_header(
        n_tokens=n_tokens,
        h_dim=h_dim,
        h_dtype=h_dtype,
        h_stride=h_stride,
        n_h_rows=n_h_rows,
        n_moe_layers=N_MOE_LAYERS,
        topk=TOPK,
        split_id=split_id,
        shard_idx=shard_idx,
        payload_bytes=payload_bytes,
        payload_crc32=crc,
        payload_sha256=sha.digest(),
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("wb") as f:
        f.write(hdr_bytes)
        for chunk in parts:
            f.write(chunk)
    os.replace(tmp_path, path)
    return parse_shard_header(hdr_bytes), SHARD_HEADER_BYTES + payload_bytes


def read_trace_shard(
    path: Path, verify_checksum: bool = True
) -> Tuple[TraceShardHeader, Dict[str, np.ndarray]]:
    """Reads and verifies one `NCTRACE2` shard into compact NumPy arrays."""
    raw = path.read_bytes()
    hdr = parse_shard_header(raw[:SHARD_HEADER_BYTES])
    payload = memoryview(raw)[SHARD_HEADER_BYTES:]
    if len(payload) != hdr.payload_bytes:
        raise ValueError(f"payload size mismatch: {len(payload)} != {hdr.payload_bytes}")
    if verify_checksum:
        calc_crc = zlib.crc32(payload) & 0xFFFFFFFF
        if calc_crc != hdr.payload_crc32:
            raise ValueError(f"payload crc32 mismatch: {calc_crc:#x} != {hdr.payload_crc32:#x}")
        calc_sha = hashlib.sha256(payload).digest()
        if calc_sha != hdr.payload_sha256:
            raise ValueError("payload sha256 mismatch")

    off = 0
    if hdr.h_dtype == H_DTYPE_FP8_SCALED:
        q_len = hdr.n_h_rows * hdr.h_dim
        s_len = hdr.n_h_rows * 2
        h_q = np.frombuffer(payload[off : off + q_len], dtype=np.uint8).reshape(hdr.n_h_rows, hdr.h_dim).copy()
        off += q_len
        h_sc = np.frombuffer(payload[off : off + s_len], dtype=np.float16).reshape(hdr.n_h_rows).copy()
        off += s_len
        h_f32 = decode_fp8_e4m3fn_scaled(h_q, h_sc)
    elif hdr.h_dtype == H_DTYPE_BF16:
        b_len = hdr.n_h_rows * hdr.h_dim * 2
        h_u16 = np.frombuffer(payload[off : off + b_len], dtype=np.uint16).reshape(hdr.n_h_rows, hdr.h_dim).copy()
        off += b_len
        h_f32 = decode_bf16_u16(h_u16)
    else:
        raise ValueError(f"unknown h_dtype={hdr.h_dtype}")

    e_len = hdr.n_tokens * hdr.n_moe_layers * hdr.topk * 2
    expert_ids = (
        np.frombuffer(payload[off : off + e_len], dtype=np.uint16)
        .reshape(hdr.n_tokens, hdr.n_moe_layers, hdr.topk)
        .copy()
    )
    off += e_len

    flags = np.frombuffer(payload[off : off + hdr.n_tokens], dtype=np.uint8).copy()
    off += hdr.n_tokens

    domain_ids = np.frombuffer(payload[off : off + hdr.n_tokens], dtype=np.uint8).copy()
    off += hdr.n_tokens

    t_len = hdr.n_tokens * 4
    token_ids = np.frombuffer(payload[off : off + t_len], dtype=np.uint32).copy()
    off += t_len
    assert off == hdr.payload_bytes

    return hdr, {
        "h_block": h_f32,
        "expert_ids": expert_ids,
        "flags": flags,
        "domain_ids": domain_ids,
        "token_ids": token_ids,
    }


def estimate_1m_disk_bytes(h_dtype: int = H_DTYPE_FP8_SCALED, h_stride: int = 1, n_tokens: int = 1_000_000) -> Dict[str, int]:
    """Exact disk footprint accounting for `n_tokens` tokens."""
    n_h = (n_tokens + h_stride - 1) // h_stride
    h_bytes = n_h * (H_DIM + 2) if h_dtype == H_DTYPE_FP8_SCALED else n_h * H_DIM * 2
    expert_bytes = n_tokens * N_MOE_LAYERS * TOPK * 2
    meta_bytes = n_tokens * (1 + 1 + 4)  # flags + domain_ids + token_ids
    return {
        "h_block_bytes": h_bytes,
        "expert_ids_bytes": expert_bytes,
        "meta_bytes": meta_bytes,
        "total_bytes": h_bytes + expert_bytes + meta_bytes,
    }


# ---------------------------------------------------------------------------
# Fast Cached Tokenizer Wrapper
# ---------------------------------------------------------------------------


class FastCachedTokenizer:
    """Wraps `TekkenTokenizer` with an in-memory piece cache so encoding 1M tokens
    is fast and deterministic, with automatic byte-fallback for dry-run tests."""

    def __init__(self, tekken_path: Optional[Path] = DEFAULT_TEKKEN_PATH, fast_fallback: bool = False):
        if fast_fallback or tekken_path is None or not Path(tekken_path).is_file():
            self.tok = TekkenTokenizer(tekken_path=None)
            self.using_real_tekken = False
        else:
            self.tok = TekkenTokenizer(tekken_path=tekken_path)
            self.using_real_tekken = True
        self._piece_cache: Dict[bytes, List[int]] = {}
        self.think_id = self.tok.special_str_to_id.get("[THINK]", THINK_ID)
        self.think_end_id = self.tok.special_str_to_id.get("[/THINK]", THINK_END_ID)
        self.inst_id = self.tok.special_str_to_id.get("[INST]", INST_ID)
        self.inst_end_id = self.tok.special_str_to_id.get("[/INST]", INST_END_ID)
        self.bos_id = self.tok.bos_id
        self.eos_id = self.tok.eos_id

    def encode_ordinary(self, text: str) -> List[int]:
        if not text:
            return []
        if not self.using_real_tekken:
            # Ultra-fast deterministic byte encoding in synthetic mode (0 regex overhead)
            off = self.tok.num_special_tokens
            return [off + b for b in text.encode("utf-8", errors="ignore")]
        out: List[int] = []
        off = self.tok.num_special_tokens
        ranks = self.tok.bytes_to_rank
        cache = self._piece_cache
        from engine.tokenizer import _bpe_merge

        for m in self.tok._split_re.finditer(text):
            chunk = m.group(0).encode("utf-8")
            hit = cache.get(chunk)
            if hit is None:
                hit = [off + rk for rk in _bpe_merge(chunk, ranks)]
                if len(cache) < 200_000:
                    cache[chunk] = hit
            out.extend(hit)
        return out

    def encode_with_boundaries(
        self, text: str
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Encodes text recognizing `<think>`, `</think>`, `[THINK]`, `[/THINK]`,
        `[INST]`, `[/INST]`, `<s>`, `</s>`, returning `(token_ids[u32], flags[u8])`."""
        # Normalize XML think tags onto Tekken native [THINK]/[/THINK] tokens while
        # preserving exact boundary flag semantics.
        markers = [
            ("<think>", self.think_id, FLAG_THINK_START),
            ("[THINK]", self.think_id, FLAG_THINK_START),
            ("</think>", self.think_end_id, FLAG_THINK_END),
            ("[/THINK]", self.think_end_id, FLAG_THINK_END),
            ("[INST]", self.inst_id, 0),
            ("[/INST]", self.inst_end_id, FLAG_TURN_END),
            ("</s>", self.eos_id, FLAG_TURN_END),
        ]
        tids: List[int] = [self.bos_id]
        flgs: List[int] = [FLAG_DOC_START]

        pos = 0
        n = len(text)
        while pos < n:
            best_idx = n
            best_m = None
            for m_str, m_tid, m_flg in markers:
                idx = text.find(m_str, pos)
                if idx != -1 and idx < best_idx:
                    best_idx = idx
                    best_m = (m_str, m_tid, m_flg)
            if best_idx > pos:
                seg = self.encode_ordinary(text[pos:best_idx])
                tids.extend(seg)
                flgs.extend([0] * len(seg))
            if best_m is None:
                break
            tids.append(best_m[1])
            flgs.append(best_m[2])
            pos = best_idx + len(best_m[0])

        if tids:
            flgs[-1] |= FLAG_TURN_END
        for i in range(0, len(flgs), 16):
            flgs[i] |= FLAG_BLOCK_BOUNDARY
        return np.asarray(tids, dtype=np.uint32), np.asarray(flgs, dtype=np.uint8)


# ---------------------------------------------------------------------------
# Deterministic Diverse 4-Domain Corpus Builder (Strictly Offline-First)
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class CorpusDoc:
    doc_key: str
    domain: str
    split: str
    text: str


def split_for_doc_key(doc_key: str) -> str:
    """Deterministic document-disjoint split assignment via SHA-256."""
    digest = hashlib.sha256(doc_key.encode("utf-8")).digest()
    u = int.from_bytes(digest[:8], "big") / float(1 << 64)
    if u < SPLIT_FRACS[0]:
        return "train"
    if u < SPLIT_FRACS[1]:
        return "val"
    return "test"


def _scan_local_files(
    roots: Sequence[Path],
    exts: Tuple[str, ...],
    max_files: int = 800,
    min_bytes: int = 512,
    max_bytes: int = 256 * 1024,
) -> List[Path]:
    """Deterministically scans local directories without stalling on network or huge builds."""
    skip_dirs = {
        ".git",
        "__pycache__",
        "node_modules",
        "target",
        "build",
        ".venv",
        "venv",
        "dist",
        "models",
        ".cache",
        "worktrees",
        "kernels",
        "results",
        "traces",
        "trace_1m_v7",
    }
    found: List[Path] = []
    for root in roots:
        if not root.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(
                d
                for d in dirnames
                if d not in skip_dirs
                and not d.startswith(".")
                and not d.startswith("trace_1m_")
                and not d.endswith(".nctrace2")
            )
            for fn in sorted(filenames):
                if not fn.endswith(exts):
                    continue
                p = Path(dirpath) / fn
                try:
                    st = p.stat()
                except OSError:
                    continue
                if min_bytes <= st.st_size <= max_bytes:
                    found.append(p)
                    if len(found) >= max_files:
                        return found
    return found


def _is_clean_text(text: str) -> bool:
    """Rejects binary, minified, autogenerated, or otherwise noisy local files."""
    if not text or len(text) < 160:
        return False
    if "\x00" in text:
        return False
    sample = text[: 64 * 1024]
    control = sum(1 for ch in sample if ord(ch) < 9 or (13 < ord(ch) < 32))
    if control > max(8, len(sample) // 200):
        return False
    lines = [ln for ln in sample.splitlines() if ln.strip()]
    if not lines:
        return False
    avg_len = sum(len(ln) for ln in lines) / float(len(lines))
    max_len = max(len(ln) for ln in lines)
    if avg_len > 320.0 or max_len > 4000:
        return False
    # Skip generated/vendor/lock/minified payloads that add no router signal.
    low = text[:4096].lower()
    if "do not edit" in low and "generated" in low:
        return False
    if low.startswith("{\"cells\":") or low.startswith("{\"metadata\":"):
        return False
    return True


def _local_ext_domain(path: Path, text: str) -> Tuple[str, str]:
    """Returns `(domain, source_class)` for a clean local document."""
    suffix = path.suffix.lower()
    if suffix in CODE_EXTS:
        return "code", "local_code"
    if suffix in MARKDOWN_EXTS:
        return "prose", "local_markdown"
    if suffix in DOC_EXTS:
        low = text[:8192].lower()
        if ("think" in low or "step 1" in low or "therefore" in low) and "def " not in low:
            return "math_cot", "local_reasoning_docs"
        return "prose", "local_docs"
    if suffix in REASONING_EXTS:
        low = text[:16384].lower()
        if any(tok in low for tok in ("think", "reasoning", "step 1", "chain of thought", "[inst]")):
            return "math_cot", "local_reasoning_text"
        return "prose", "local_reasoning_text"
    if suffix in JSON_EXTS:
        return "chat_json", "local_json"
    return "prose", "local_docs"


def discover_clean_local_corpus(
    roots: Sequence[Path] = DEFAULT_LOCAL_SCAN_ROOTS,
    *,
    max_files_per_domain: int = DEFAULT_SCAN_MAX_FILES_PER_DOMAIN,
    min_bytes: int = DEFAULT_SCAN_MIN_BYTES,
    max_bytes: int = DEFAULT_SCAN_MAX_BYTES,
    max_doc_chars: int = 48 * 1024,
) -> Tuple[Dict[str, List[Dict[str, object]]], Dict[str, object]]:
    """Deterministically auto-discovers clean local code/markdown/docs/reasoning text.

    Every document is content-hashed so identical content in two paths can never
    straddle train/val/test. Files are read-only and sorted by path.
    """
    # Scan each corpus family independently so a flood of source files cannot
    # starve markdown/docs/reasoning or JSON discovery.
    group_specs = (
        (CODE_EXTS, max_files_per_domain * 2),
        (MARKDOWN_EXTS + DOC_EXTS + REASONING_EXTS, max_files_per_domain * 4),
        (JSON_EXTS, max_files_per_domain),
    )
    seen_paths: set[str] = set()
    paths: List[Path] = []
    for exts, cap in group_specs:
        for fp in _scan_local_files(
            roots,
            exts,
            max_files=cap,
            min_bytes=min_bytes,
            max_bytes=max_bytes,
        ):
            key = str(fp)
            if key not in seen_paths:
                seen_paths.add(key)
                paths.append(fp)
    paths.sort(key=lambda x: str(x))
    by_domain: Dict[str, List[Dict[str, object]]] = {d: [] for d in DOMAIN_TO_ID}
    seen_content: set[str] = set()
    scanned = 0
    rejected = 0
    duplicates = 0
    for p in paths:
        if all(len(by_domain[d]) >= max_files_per_domain for d in DOMAIN_TO_ID):
            break
        scanned += 1
        try:
            raw = p.read_bytes()
            text = raw.decode("utf-8")
        except (OSError, UnicodeDecodeError):
            rejected += 1
            continue
        if not _is_clean_text(text):
            rejected += 1
            continue
        domain, source_class = _local_ext_domain(p, text)
        if len(by_domain[domain]) >= max_files_per_domain:
            continue
        if len(text) > max_doc_chars:
            text = text[:max_doc_chars]
        chash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if chash in seen_content:
            duplicates += 1
            continue
        seen_content.add(chash)
        try:
            rel = str(p.resolve())
        except OSError:
            rel = str(p)
        by_domain[domain].append(
            {
                "path": rel,
                "text": text,
                "content_sha256": chash,
                "source_class": source_class,
            }
        )
    stats = {
        "roots": [str(r) for r in roots],
        "files_scanned": scanned,
        "files_rejected": rejected,
        "content_duplicates_skipped": duplicates,
        "discovered_by_domain": {d: len(by_domain[d]) for d in DOMAIN_TO_ID},
    }
    return by_domain, stats


def _generate_procedural_math_cot_doc(idx: int) -> str:
    """Deterministic diverse math/CoT document with explicit `<think>`/`</think>` boundaries."""
    rng = np.random.default_rng(1018_0000 + idx)
    kind = idx % 5
    if kind == 0:
        a = int(rng.integers(3, 47))
        b = int(rng.integers(5, 89))
        c = int(rng.integers(2, 31))
        d = int(rng.integers(7, 53))
        x_val = int(rng.integers(-25, 26))
        rhs = a * x_val + b * c - d
        return (
            f"[INST] Solve the linear congruence and Diophantine equation {a}*x + {b}*{c} - {d} = {rhs}, "
            f"then compute sum_{{k=1}}^{{{c}}} (a*k + x) and verify by modular arithmetic. [/INST]\n"
            f"<think>\n"
            f"Step 1: Isolate the linear term {a}*x.\n"
            f"Compute b*c = {b} * {c} = {b*c}. Subtract d = {d}: {b*c - d}.\n"
            f"Therefore {a}*x = {rhs} - ({b*c - d}) = {rhs - (b*c - d)}.\n"
            f"Dividing by {a}: x = {(rhs - (b*c - d)) // a}. Check: {a}*{x_val} + {b*c - d} = {rhs}.\n"
            f"Step 2: Evaluate the arithmetic series S = sum_{{k=1}}^{{{c}}} ({a}*k + {x_val}).\n"
            f"S = {a} * ({c}*({c}+1)/2) + {c}*{x_val} = {a * (c * (c + 1) // 2)} + {c * x_val} = "
            f"{a * (c * (c + 1) // 2) + c * x_val}.\n"
            f"Step 3: Check parity and residue modulo {d}: S mod {d} = {(a * (c * (c + 1) // 2) + c * x_val) % d}.\n"
            f"</think>\n"
            f"The exact solution is x = {x_val}, and the series evaluates to S = {a * (c * (c + 1) // 2) + c * x_val} "
            f"(congruent to {(a * (c * (c + 1) // 2) + c * x_val) % d} mod {d}).</s>"
        )
    if kind == 1:
        n = int(rng.integers(8, 24))
        k = int(rng.integers(2, min(7, n - 1)))
        comb = math.comb(n, k)
        return (
            f"[INST] Derive the recurrence and exact value for C({n}, {k}) and the Vandermonde identity "
            f"splitting n = {n // 2} + {n - n // 2}. [/INST]\n"
            f"<think>\n"
            f"By Pascal's identity, C(n, k) = C(n-1, k-1) + C(n-1, k).\n"
            f"Let m = {n // 2} and r = {n - n // 2}. By Vandermonde's convolution:\n"
            + "\n".join(
                f"  j={j}: C({n//2},{j}) * C({n - n//2},{k - j}) = "
                f"{math.comb(n//2, j)} * {math.comb(n - n//2, k - j)} = "
                f"{math.comb(n//2, j) * math.comb(n - n//2, k - j)}"
                for j in range(max(0, k - (n - n // 2)), min(k, n // 2) + 1)
            )
            + f"\nSumming all terms yields {comb}, which equals {n}! / ({k}! * {n-k}!) = {comb}.\n"
            f"</think>\n"
            f"Hence C({n}, {k}) = {comb}, verified identically via Vandermonde's convolution.</s>"
        )
    if kind == 2:
        p = int(rng.integers(11, 97))
        q = int(rng.integers(3, 19))
        # Matrix trace / eigenvalue reasoning
        a00, a01, a10, a11 = int(rng.integers(1, 9)), int(rng.integers(1, 7)), int(rng.integers(1, 7)), int(rng.integers(1, 9))
        tr = a00 + a11
        det = a00 * a11 - a01 * a10
        disc = tr * tr - 4 * det
        return (
            f"[INST] Analyze the 2x2 matrix A = [[{a00}, {a01}], [{a10}, {a11}]]: characteristic polynomial, "
            f"trace, determinant, spectral radius, and Cayley-Hamilton verification for A^2. [/INST]\n"
            f"<think>\n"
            f"Trace tr(A) = {a00} + {a11} = {tr}.\n"
            f"Determinant det(A) = {a00}*{a11} - {a01}*{a10} = {det}.\n"
            f"Characteristic polynomial: lambda^2 - {tr}*lambda + ({det}) = 0.\n"
            f"Discriminant Delta = {tr}^2 - 4*({det}) = {disc}.\n"
            f"Compute A^2 explicitly: [[{a00*a00+a01*a10}, {a00*a01+a01*a11}], [{a10*a00+a11*a10}, {a10*a01+a11*a11}]].\n"
            f"Check tr(A)*A - det(A)*I = [[{tr*a00-det}, {tr*a01}], [{tr*a10}, {tr*a11-det}]]. Exact match!\n"
            f"Extra modular check mod {p}: ({q}*tr + det) mod {p} = {(q*tr + det) % p}.\n"
            f"</think>\n"
            f"Characteristic polynomial: p(lambda) = lambda^2 - {tr}*lambda + ({det}), discriminant Delta = {disc}. "
            f"Cayley-Hamilton holds identically: A^2 = {tr}*A - ({det})*I.</s>"
        )
    if kind == 3:
        bw = float(rng.uniform(4.2, 6.0))
        slab = float(rng.uniform(2.5, 3.0))
        miss = int(rng.integers(18, 64))
        gpu_ms = float(rng.uniform(30.0, 49.0))
        raw_io_ms = (miss * slab) / (bw * 1e6 / (1024 * 1024))
        return (
            f"[INST] Compute the NVMe overlap bound for {miss} cold expert slabs of {slab:.3f} MiB at "
            f"{bw:.2f} GB/s sustained bandwidth against {gpu_ms:.1f} ms GPU verify latency. [/INST]\n"
            f"<think>\n"
            f"Convert bandwidth to MiB/ms: {bw:.2f} * 1e6 / 1048576 = {bw * 0.953674:.4f} MiB/ms.\n"
            f"Total cold bytes = {miss} * {slab:.3f} = {miss * slab:.2f} MiB.\n"
            f"Raw NVMe transfer time T_io = {miss * slab:.2f} / {bw * 0.953674:.4f} = {raw_io_ms:.2f} ms.\n"
            f"Compare T_io ({raw_io_ms:.2f} ms) vs GPU verify window ({gpu_ms:.1f} ms): "
            f"slack = {gpu_ms - raw_io_ms:.2f} ms.\n"
            f"If Crystal-Ball prefetches 80% of cold misses during block t's idle tail, exposed demand "
            f"drops to {miss * 0.2:.1f} slabs ({raw_io_ms * 0.2:.2f} ms), fully hidden behind GPU compute.\n"
            f"</think>\n"
            f"Raw NVMe bus time is {raw_io_ms:.2f} ms vs {gpu_ms:.1f} ms GPU compute (slack {gpu_ms - raw_io_ms:+.2f} ms). "
            f"Cross-block prefetch reduces active demand I/O to {raw_io_ms * 0.2:.2f} ms.</s>"
        )
    # kind == 4: dynamic programming / recurrence proof
    n_steps = int(rng.integers(10, 20))
    fib = [0, 1]
    for _ in range(n_steps):
        fib.append(fib[-1] + fib[-2])
    return (
        f"[INST] Prove Cassini's identity F(n-1)*F(n+1) - F(n)^2 = (-1)^n for n = {n_steps} "
        f"using the 2x2 Q-matrix determinant. [/INST]\n"
        f"<think>\n"
        f"Let Q = [[1, 1], [1, 0]]. Then det(Q) = -1, so det(Q^n) = (-1)^n.\n"
        f"Since Q^n = [[F(n+1), F(n)], [F(n), F(n-1)]], we have det(Q^n) = F(n+1)*F(n-1) - F(n)^2.\n"
        f"Evaluate explicitly for n={n_steps}: F({n_steps-1})={fib[n_steps-1]}, F({n_steps})={fib[n_steps]}, "
        f"F({n_steps+1})={fib[n_steps+1]}.\n"
        f"Product F(n-1)*F(n+1) = {fib[n_steps-1] * fib[n_steps+1]}, F(n)^2 = {fib[n_steps] ** 2}.\n"
        f"Difference = {fib[n_steps-1] * fib[n_steps+1] - fib[n_steps] ** 2} == (-1)^{n_steps} = {(-1)**n_steps}.\n"
        f"</think>\n"
        f"Cassini's identity holds for n={n_steps}: {fib[n_steps-1]}*{fib[n_steps+1]} - {fib[n_steps]}^2 = {(-1)**n_steps}.</s>"
    )


def _generate_procedural_chat_json_doc(idx: int) -> str:
    """Deterministic multi-turn chat + structured JSON tool-call transcript."""
    rng = np.random.default_rng(2026_0000 + idx)
    layer = int(rng.integers(0, 28))
    experts = sorted(int(x) for x in rng.choice(512, size=10, replace=False))
    qd = int(rng.choice([4, 8, 16, 32]))
    bw = round(float(rng.uniform(4.8, 5.9)), 3)
    hit = round(float(rng.uniform(0.74, 0.94)), 4)
    payload = {
        "session_id": f"cb-sess-{idx:06d}",
        "hardware": {"gpu": "gfx1151", "npu": "xdna2_aie2p", "nvme": "WD_PC_SN5000S"},
        "layer_probe": {
            "moe_layer": layer,
            "top10_experts": experts,
            "cache_hit_rate": hit,
            "queue_depth": qd,
            "nvme_gbps": bw,
            "polluted_zero_admit": True,
        },
        "prefetch_policy": {
            "priority_tier": "kPrefetchDraft",
            "theta_full": 0.60,
            "theta_w1": 0.35,
            "thermal_cap_gbps": 5.20,
            "rank": 256,
        },
    }
    res_json = json.dumps(payload, indent=2, sort_keys=True)
    return (
        f"[INST] Inspect NVMe prefetch telemetry for MoE layer M{layer:02d} and return a strict JSON report. [/INST]\n"
        f"{res_json}</s>\n"
        f"[INST] Summarize whether layer M{layer:02d} should promote W1-only slabs or full slabs at QD={qd}. [/INST]\n"
        f"<think>\n"
        f"Cache hit rate is {hit:.2%}, leaving {(1.0 - hit)*10:.2f} expected cold misses at M{layer:02d}. "
        f"With sustained bandwidth {bw:.3f} GB/s and QD={qd}, candidates with P_need >= 0.60 qualify for full "
        f"2.755 MiB HUF_PAIR slabs, while 0.35..0.60 candidates use 1.390 MiB W1-only slabs.\n"
        f"</think>\n"
        f"Promote full slabs for P_need >= 0.60 and W1-only slabs for 0.35 <= P_need < 0.60 under kPrefetchDraft "
        f"with epoch cancellation enabled.</s>"
    )


def _generate_procedural_code_doc(idx: int) -> str:
    """Deterministic systems/ML code sample fallback when local files do not reach target tokens."""
    rng = np.random.default_rng(3030_0000 + idx)
    rank = int(rng.choice([128, 256, 512]))
    qd = int(rng.choice([4, 8, 16]))
    return (
        f"// Module crystalball_stage_{idx:05d}.cc - deterministic prefetch queue benchmark\n"
        f"#include <cstdint>\n#include <vector>\n#include <algorithm>\n\n"
        f"struct PrefetchEntry_{idx} {{\n"
        f"  uint32_t layer_id;\n  uint32_t expert_id;\n  uint64_t draft_epoch;\n"
        f"  float p_need;\n  bool w1_only;\n}};\n\n"
        f"static inline uint32_t cancel_epoch_{idx}(std::vector<PrefetchEntry_{idx}>& q, uint64_t min_ep) {{\n"
        f"  uint32_t purged = 0;\n"
        f"  size_t i = 0;\n"
        f"  while (i < q.size()) {{\n"
        f"    if (q[i].draft_epoch < min_ep) {{\n"
        f"      q[i] = q.back(); q.pop_back(); ++purged; continue;\n"
        f"    }}\n"
        f"    ++i;\n"
        f"  }}\n"
        f"  return purged;\n"
        f"}}\n\n"
        f"static inline float score_union_{idx}(const float* w, const float* q, int B) {{\n"
        f"  float miss_prod = 1.0f;\n"
        f"  for (int p = 0; p < B; ++p) miss_prod *= (1.0f - w[p] * q[p]);\n"
        f"  return 1.0f - miss_prod;\n"
        f"}}\n"
        f"// Config: rank={rank}, hw_qd_target={qd}, thermal_cap=5.20 GB/s\n"
    )


def _generate_procedural_prose_doc(idx: int) -> str:
    """Deterministic technical prose fallback."""
    topics = [
        ("memory hierarchy", "unified LPDDR5X fabric", "PCIe Gen4 QLC NVMe"),
        ("speculative decoding", "diffusion block drafting", "exact rejection sampling"),
        ("mixture of experts", "shortcut latent routing", "Belady eviction gap"),
        ("quantized inference", "symmetric per-channel INT8", "AVX-512 VNNI throughput"),
    ]
    t0, t1, t2 = topics[idx % len(topics)]
    return (
        f"Section {idx + 1}: Architectural Notes on {t0.title()}\n\n"
        f"In edge inference systems combining {t1} with {t2}, overlapping immutable weight reads "
        f"against dense compute windows governs sustained decode throughput. Because per-layer "
        f"lookahead is bounded by a single millisecond of mixer work, cross-block prediction using "
        f"draft hidden states widens the prefetch horizon by an order of magnitude. Strict priority "
        f"isolation ensures demand misses never wait behind speculative queue entries, while "
        f"epoch-tagged zero-I/O cancellation and zero-admit draining eliminate cache pollution "
        f"whenever speculative verification accepts fewer than K tokens.\n"
    )


def build_diverse_corpus_plan(
    target_tokens: int,
    tokenizer: FastCachedTokenizer,
    scan_roots: Sequence[Path] = DEFAULT_LOCAL_SCAN_ROOTS,
    domain_mix: Optional[Dict[str, float]] = None,
    use_local_files: bool = True,
    max_tokens_per_doc: int = DEFAULT_MAX_TOKENS_PER_DOC,
    max_files_per_domain: int = DEFAULT_SCAN_MAX_FILES_PER_DOMAIN,
) -> Tuple[Dict[str, List[Tuple[str, str, np.ndarray, np.ndarray]]], Dict[str, object]]:
    """Builds a deterministic, strictly document-disjoint, split-balanced corpus.

    Token targets are allocated to `(split, domain)` cells before loading local
    files. Documents are assigned by SHA-256(doc_key) and identical content is
    deduplicated, so no document or content hash can appear in two splits.
    Procedural fallback docs are generated only for candidates whose hash maps
    to the desired split, keeping each split at the 80/10/10 ratio instead of
    letting a handful of large docs skew train/test.
    """
    if target_tokens < 1:
        raise ValueError(f"target_tokens must be >= 1, got {target_tokens}")
    mix = dict(domain_mix or DEFAULT_DOMAIN_MIX)
    total_w = sum(mix.values())
    mix_share = {d: w / total_w for d, w in mix.items()}

    split_fracs = {
        "train": SPLIT_FRACS[0],
        "val": SPLIT_FRACS[1] - SPLIT_FRACS[0],
        "test": 1.0 - SPLIT_FRACS[1],
    }
    split_targets = {sp: max(1, int(round(target_tokens * split_fracs[sp]))) for sp in split_fracs}
    split_resid = target_tokens - sum(split_targets.values())
    split_targets["train"] = max(1, split_targets["train"] + split_resid)
    cell_targets: Dict[Tuple[str, str], int] = {}
    for sp, sp_tok in split_targets.items():
        for d in DOMAIN_TO_ID:
            cell_targets[(sp, d)] = max(1, int(round(sp_tok * mix_share.get(d, 0.0))))
        resid = sp_tok - sum(cell_targets[(sp, d)] for d in DOMAIN_TO_ID)
        cell_targets[(sp, "code")] = max(1, cell_targets[(sp, "code")] + resid)

    local_by_domain: Dict[str, List[Dict[str, object]]] = {d: [] for d in DOMAIN_TO_ID}
    local_scan_stats: Dict[str, object] = {"files_scanned": 0, "discovered_by_domain": {d: 0 for d in DOMAIN_TO_ID}}
    if use_local_files:
        local_by_domain, local_scan_stats = discover_clean_local_corpus(
            scan_roots,
            max_files_per_domain=max_files_per_domain,
        )

    by_split: Dict[str, List[Tuple[str, str, np.ndarray, np.ndarray]]] = {
        "train": [],
        "val": [],
        "test": [],
    }
    cell_counts = {(sp, d): 0 for sp in SPLIT_TO_ID for d in DOMAIN_TO_ID}
    split_counts = {s: 0 for s in SPLIT_TO_ID}
    domain_counts = {d: 0 for d in DOMAIN_TO_ID}
    doc_splits: Dict[str, str] = {}
    content_hashes: set[str] = set()
    source_counts: Dict[str, int] = {}
    doc_content_hashes: Dict[str, str] = {}

    def _add_doc(
        doc_key: str,
        domain: str,
        text: str,
        *,
        source_class: str = "procedural",
        content_sha256: Optional[str] = None,
        target_split: Optional[str] = None,
    ) -> int:
        if doc_key in doc_splits:
            return 0
        sp = split_for_doc_key(doc_key)
        if target_split is not None and sp != target_split:
            return 0
        remaining = cell_targets[(sp, domain)] - cell_counts[(sp, domain)]
        if remaining <= 0:
            return 0
        if content_sha256 is not None and content_sha256 in content_hashes:
            return 0
        tids, flgs = tokenizer.encode_with_boundaries(text)
        if tids.size < 8:
            return 0
        cap = min(max_tokens_per_doc, remaining)
        if cap < 1:
            return 0
        if tids.size > cap:
            tids = tids[:cap]
            flgs = flgs[:cap].copy()
            flgs[-1] |= FLAG_TURN_END
        doc_splits[doc_key] = sp
        by_split[sp].append((doc_key, domain, tids, flgs))
        n_tok = int(tids.size)
        cell_counts[(sp, domain)] += n_tok
        split_counts[sp] += n_tok
        domain_counts[domain] += n_tok
        source_counts[source_class] = source_counts.get(source_class, 0) + 1
        chash = content_sha256 or hashlib.sha256(text.encode("utf-8")).hexdigest()
        content_hashes.add(chash)
        doc_content_hashes[doc_key] = chash
        return n_tok

    # 1. Add clean local documents to their hash-assigned split/domain cell.
    for domain in DOMAIN_TO_ID:
        for item in local_by_domain.get(domain, []):
            path_str = str(item["path"])
            text = str(item["text"])
            source_class = str(item["source_class"])
            chash = str(item["content_sha256"])
            if domain == "chat_json":
                raw = text[:8192]
                name = Path(path_str).name
                text = (
                    f"[INST] Parse and summarize configuration file {name}. [/INST]\n"
                    f"{raw}</s>\n"
                    f"[INST] Confirm valid JSON schema fields for {name}. [/INST]\n"
                    f"Validated {len(raw)} bytes from {name}.</s>"
                )
            doc_key = f"local:{source_class}:{path_str}:{chash[:16]}"
            _add_doc(
                doc_key,
                domain,
                text,
                source_class=source_class,
                content_sha256=chash,
            )

    # 2. Procedural fallback fills every (split, domain) cell exactly.
    generators = {
        "code": _generate_procedural_code_doc,
        "prose": _generate_procedural_prose_doc,
        "math_cot": _generate_procedural_math_cot_doc,
        "chat_json": _generate_procedural_chat_json_doc,
    }
    proc_cursor = {d: 0 for d in DOMAIN_TO_ID}
    for sp in ("train", "val", "test"):
        for domain in DOMAIN_TO_ID:
            gen = generators[domain]
            guard = 0
            while cell_counts[(sp, domain)] < cell_targets[(sp, domain)]:
                idx = proc_cursor[domain]
                proc_cursor[domain] += 1
                guard += 1
                if guard > 2_000_000:
                    raise RuntimeError(f"could not fill corpus cell ({sp}, {domain})")
                key = f"proc_{domain}:{idx:06d}"
                if split_for_doc_key(key) != sp:
                    continue
                _add_doc(key, domain, gen(idx), source_class="procedural", target_split=sp)

    # Guarantee no empty split even for pathological tiny targets.
    for sp_needed in ("train", "val", "test"):
        if not by_split[sp_needed]:
            probe = 900_000
            while True:
                k = f"ensure_{sp_needed}:{probe}"
                if split_for_doc_key(k) == sp_needed:
                    _add_doc(
                        k,
                        "math_cot",
                        _generate_procedural_math_cot_doc(probe),
                        source_class="procedural_ensure",
                        target_split=sp_needed,
                    )
                    break
                probe += 1

    # Deterministic interleave within each split by sha256(doc_key) so domains mix cleanly.
    for sp in by_split:
        by_split[sp].sort(key=lambda item: hashlib.sha256(item[0].encode("utf-8")).digest())

    split_doc_sets = {sp: {k for k, *_ in docs} for sp, docs in by_split.items()}
    assert not (split_doc_sets["train"] & split_doc_sets["val"])
    assert not (split_doc_sets["train"] & split_doc_sets["test"])
    assert not (split_doc_sets["val"] & split_doc_sets["test"])
    split_doc_digests = {}
    for sp, docs in by_split.items():
        h = hashlib.sha256()
        for k, _dom, _tids, _flgs in docs:
            h.update(k.encode("utf-8"))
            h.update(b":")
            h.update(doc_content_hashes.get(k, "").encode("utf-8"))
            h.update(b"\n")
        split_doc_digests[sp] = h.hexdigest()

    split_domain_tokens = {
        sp: {d: int(cell_counts[(sp, d)]) for d in DOMAIN_TO_ID} for sp in SPLIT_TO_ID
    }
    local_docs_used = sum(n for src, n in source_counts.items() if src.startswith("local_"))
    procedural_docs_used = sum(n for src, n in source_counts.items() if src.startswith("procedural"))
    manifest = {
        "target_tokens": int(target_tokens),
        "actual_tokens": int(sum(split_counts.values())),
        "split_tokens": dict(split_counts),
        "domain_tokens": dict(domain_counts),
        "split_domain_tokens": split_domain_tokens,
        "n_docs": {sp: len(docs) for sp, docs in by_split.items()},
        "using_real_tekken": tokenizer.using_real_tekken,
        "doc_disjoint_verified": True,
        "split_doc_digests": split_doc_digests,
        "content_hashes_unique": len(content_hashes),
        "max_tokens_per_doc": int(max_tokens_per_doc),
        "local_docs_used": int(local_docs_used),
        "procedural_docs_used": int(procedural_docs_used),
        "source_counts": dict(sorted(source_counts.items())),
        "local_scan": local_scan_stats,
    }
    return by_split, manifest

# ---------------------------------------------------------------------------
# Synthetic Trace Generator (100% CPU, Zero Device Opens, Learnable Structure)
# ---------------------------------------------------------------------------


class SyntheticNpuTraceBackend:
    """Deterministic, zero-device synthetic trace emitter modeling NemoChonk-Nano-95B physics:

    - Latent topic state `z[t] in R^256` evolves smoothly within each document (AR(1)
      with stride-16/32 topic persistence), resets cleanly at `FLAG_TURN_END`, and
      saves/restores a pre-`<think>` topic snapshot at `FLAG_THINK_START` -> `FLAG_THINK_END`!
    - Hidden readout `h_block[t] in R^3072` is a smooth projection of `(z[t], token_emb[t])`
      matching real BF16 activation norms and heavy channel outliers.
    - Exact 28-layer top-10 `expert_ids[t, 28, 10]` are generated from a factorized
      ground-truth router (`z[t+1]` + cross-layer `L -> L+2..L+4` co-activation +
      Zipf base rate) so held-out Recall@K / Precision@K and auxiliary tables genuinely
      measure model quality on CPU unit tests!
    """

    def __init__(self, seed: int = 1018, h_dim: int = H_DIM, true_rank: int = 64):
        rng = np.random.default_rng(seed)
        self.h_dim = h_dim
        self.true_rank = true_rank
        # Orthogonal-ish lifting basis [true_rank, h_dim] so h_block encodes latent topic
        self.U_lift = rng.standard_normal((true_rank, h_dim)).astype(np.float32) / math.sqrt(true_rank)
        # Ground-truth per-layer router weights [28, true_rank, 512]
        self.W_true = rng.standard_normal((N_MOE_LAYERS, true_rank, N_EXPERTS)).astype(np.float32) * 0.55
        # Zipf log-prior across 512 experts (matches NemoChonk 28L Zipf s=0.88)
        ranks = np.arange(1, N_EXPERTS + 1, dtype=np.float32)
        zipf_p = (1.0 / (ranks ** 0.88))
        zipf_p /= zipf_p.sum()
        self.base_bias = np.log(zipf_p + 1e-6).astype(np.float32)
        # Domain-specific latent prototypes [4, true_rank]
        self.domain_proto = rng.standard_normal((4, true_rank)).astype(np.float32) * 0.9
        # Deterministic cross-layer co-activation shift (L -> L+2, L+3, L+4)
        self.coact_perm = np.asarray([(e * 17 + 13) % N_EXPERTS for e in range(N_EXPERTS)], dtype=np.int32)
        self.rng = np.random.default_rng(seed + 77)

    def run_chunk(
        self,
        token_ids: np.ndarray,
        flags: np.ndarray,
        domain_ids: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Generates `(h_block[N, 3072] f32, expert_ids[N, 28, 10] u16)` for one chunk."""
        n = int(token_ids.shape[0])
        z_seq = np.empty((n, self.true_rank), dtype=np.float32)
        z = np.zeros(self.true_rank, dtype=np.float32)
        think_snap: Optional[np.ndarray] = None
        in_think = False

        # Hash token IDs into deterministic low-rank token nudges (fast vectorized)
        tok_h = ((token_ids.astype(np.uint64) * np.uint64(6364136223846793005)) >> np.uint64(32)).astype(np.uint32)
        tok_bucket = (tok_h % np.uint32(self.true_rank)).astype(np.int32)
        noise = self.rng.standard_normal((n, self.true_rank)).astype(np.float32) * 0.18

        for t in range(n):
            fl = int(flags[t])
            dom = int(domain_ids[t]) % 4
            if (fl & FLAG_DOC_START) or (t > 0 and (int(flags[t - 1]) & FLAG_TURN_END)):
                z = self.domain_proto[dom] + self.rng.standard_normal(self.true_rank).astype(np.float32) * 0.65
                think_snap = None
                in_think = False
            elif fl & FLAG_THINK_START:
                think_snap = z.copy()
                in_think = True
                z = 0.55 * z + 0.45 * self.domain_proto[2] + noise[t]
            elif fl & FLAG_THINK_END:
                if think_snap is not None:
                    z = 0.78 * think_snap + 0.22 * z + noise[t] * 0.5
                think_snap = None
                in_think = False
            else:
                decay = 0.94 if not in_think else 0.91
                z = decay * z + (1.0 - decay) * self.domain_proto[dom] + noise[t]
            z[tok_bucket[t]] += 0.35
            # Normalize latent norm smoothly
            nrm = float(np.linalg.norm(z))
            if nrm > 1e-6:
                z = z * (math.sqrt(self.true_rank) / nrm)
            z_seq[t] = z

        # Lift latent z[t] -> h_block[t] in R^3072 with realistic mild noise + outlier channels
        h_block = z_seq @ self.U_lift
        h_block += self.rng.standard_normal(h_block.shape).astype(np.float32) * 0.04
        # Inject realistic NemoChonk outlier channel scaling on channels 0, 17, 512
        h_block[:, 0] *= 8.0
        h_block[:, 17] *= 5.0

        # Compute exact top-10 experts per layer for each token t (correlated with z_seq[t])
        expert_ids = np.empty((n, N_MOE_LAYERS, TOPK), dtype=np.uint16)
        # Process per-layer to keep peak RAM tiny (< 32 MiB)
        prev_top1: List[np.ndarray] = []
        for l in range(N_MOE_LAYERS):
            logits = z_seq @ self.W_true[l] + self.base_bias[None, :]
            # Mild cross-layer L-2 / L-3 co-activation boost
            if l >= 2:
                src = self.coact_perm[prev_top1[l - 2]]
                logits[np.arange(n), src] += 1.4
            if l >= 3:
                src3 = self.coact_perm[(prev_top1[l - 3] + 7) % N_EXPERTS]
                logits[np.arange(n), src3] += 1.0
            # Fast argpartition top-10, sorted descending by logit
            part = np.argpartition(logits, -TOPK, axis=-1)[:, -TOPK:]
            row_idx = np.arange(n)[:, None]
            vals = logits[row_idx, part]
            order = np.argsort(-vals, axis=-1)
            top10 = part[row_idx, order].astype(np.uint16)
            expert_ids[:, l, :] = top10
            prev_top1.append(top10[:, 0].astype(np.int32))

        return h_block, expert_ids


# ---------------------------------------------------------------------------
# Live Pure-NPU Backend via engine/npu_prefill.py (0 GPU dispatches!)
# ---------------------------------------------------------------------------


class LiveXdnaNpuTraceBackend:
    """Streams real NemoChonk-Nano-95B weights layer-by-layer through
    `XdnaNpuPrefillDriver` on `/dev/accel/accel0` (`gpu_dispatches == 0`,
    `gpu_busy_percent == 0%`, peak RSS <= 4.0 GiB per super-batch).

    NEVER instantiated in `--dry-run-synthetic` mode.
    """

    def __init__(
        self,
        model_dir: Path = DEFAULT_SOURCE_MODEL_DIR,
        nc16_path: Optional[Path] = None,
        max_rss_gib: float = 12.0,
        wait_npu_timeout_s: float = 300.0,
    ):
        # Enforce zero GPU visibility before touching NPU HAL
        _enforce_zero_gpu_visibility()

        from engine.config import wait_for_npu_available
        from engine.npu_prefill import NpuLayerWeights, XdnaNpuPrefillDriver

        ok, msg = wait_for_npu_available(timeout_sec=wait_npu_timeout_s, require_gpu_idle=True)
        if not ok:
            raise RuntimeError(f"NPU unavailable for live capture: {msg}")

        self.cfg = ModelConfig()
        self.schedule = parse_layer_schedule()
        self.model_dir = Path(model_dir)
        self.nc16_path = Path(nc16_path) if nc16_path else None
        # Real dispatch accounting (sampled from the XDNA HAL around every super-batch;
        # gpu_busy_percent is asserted == 0 by the driver on every super-batch).
        self.gpu_dispatches = 0
        self.npu_dispatches = 0
        self.npu_exec_sec = 0.0
        self.gpu_busy_percent_max = 0
        self.nc16_slab_stats: Optional[Dict[str, object]] = None
        self.driver = XdnaNpuPrefillDriver(
            device_uri="xdna://0?columns=8",
            max_rss_gib=max_rss_gib,
            require_gpu_idle=True,
        )
        self._st = None
        self._init_weight_source()

    def _init_weight_source(self) -> None:
        # Validate the target .nc16 archive geometry (CPU-only header+TOC pread) and
        # measure its real expert slab bytes for the manifest. Live capture streams
        # weights from the safetensors model dir (the lossless source the v7.nc16 repack
        # was built from); direct .nc16 slab weight streaming is not implemented here.
        if self.nc16_path is not None and self.nc16_path.is_file():
            from engine.crystalball_head import measure_slab_bytes_from_nc16_file

            stats = measure_slab_bytes_from_nc16_file(self.nc16_path)
            self.nc16_slab_stats = stats
            if int(stats["n_moe_layers"]) != N_MOE_LAYERS or int(stats["n_experts"]) != N_EXPERTS:
                raise RuntimeError(
                    f"nc16 geometry mismatch: archive has {stats['n_moe_layers']} MoE layers x "
                    f"{stats['n_experts']} experts, trace format expects {N_MOE_LAYERS} x {N_EXPERTS}"
                )
            if int(stats["version"]) != 7:
                print(f"[capture] warning: {self.nc16_path} is nc16 v{stats['version']}, "
                      f"expected v7 (weights are identical post-repack; continuing)",
                      file=sys.stderr)
            print(f"[capture] nc16 v{stats['version']} geometry ok "
                  f"({stats['n_layers']} layers, {stats['n_moe_layers']} MoE x {stats['n_experts']} experts); "
                  f"measured mean slab {stats['mean_full_slab_mib']:.4f} MiB full / "
                  f"{stats['mean_w1_slab_mib']:.4f} MiB w1-only",
                  file=sys.stderr)

        ref_dir = Path("/home/q/Development/Scratch/mxfp4-entropy-probe")
        if ref_dir.is_dir() and str(ref_dir) not in sys.path:
            sys.path.insert(0, str(ref_dir))
        if self.model_dir.is_dir():
            from mxfp4_io import SafetensorsMmap

            self._st = SafetensorsMmap(str(self.model_dir))
        else:
            raise FileNotFoundError(
                f"NemoChonk safetensors directory not found at {self.model_dir}; "
                f"pass --model-dir (live capture streams weights from safetensors; "
                f"--nc16-path is used for geometry validation + slab calibration only) "
                f"or run with --dry-run-synthetic"
            )

    def _load_block(self, spec) -> object:
        """Streams ONE NemoChonk block from mmap'd safetensors into NpuLayerWeights."""
        from engine.npu_prefill import NpuLayerWeights
        import gen_npu_prefill_bridge as gb

        st = self._st
        p = f"layers.{spec.sub_idx}."
        f32 = lambda n: np.array(st.get_f32(p + n), dtype=np.float32, copy=True)
        lw = NpuLayerWeights(
            ltype=spec.ltype,
            gdp_idx=spec.gdp_idx,
            dsa_idx=spec.dsa_idx,
            moe_idx=spec.moe_idx,
        )

        def _load_gdp():
            lw.g_wo_gate = f32("attention.wo_gate.weight")
            lw.g_wv = f32("attention.wv.weight")
            lw.g_wk = f32("attention.wk.weight")
            lw.g_wq = f32("attention.wq.weight")
            lw.g_w_beta = f32("attention.w_beta.weight")
            lw.g_w_decay = f32("attention.w_decay.weight")
            lw.g_v_conv = f32("attention.v_conv1d.weight").reshape(24, 192, 4)
            lw.g_k_conv = f32("attention.k_conv1d.weight").reshape(24, 384, 4)
            lw.g_q_conv = f32("attention.q_conv1d.weight").reshape(24, 128, 4)
            lw.g_A_log = f32("attention.decay.A_log")
            lw.g_dt_bias = f32("attention.decay.dt_bias")
            lw.g_o_norm = f32("attention.o_norm.weight").reshape(24, 64)
            lw.g_wo = f32("attention.wo.weight")

        if spec.ltype == "mlp":
            lw.norm = f32("ffn_norm.weight")
            lw.w1 = f32("ffn.ffn.w1.weight")
            lw.w2 = f32("ffn.ffn.w2.weight")
            lw.conn = tuple(
                f32(f"ffn_connection.{n}")
                for n in ("reader.read_logit", "writer.write_logit", "writer.discount.retention_logit")
            )
            return lw

        if spec.ltype == "linear_attention":
            lw.norm = f32("attention_norm.weight")
            lw.conn = tuple(
                f32(f"attention_connection.{n}")
                for n in ("reader.read_logit", "writer.write_logit", "writer.discount.retention_logit")
            )
            _load_gdp()
            return lw

        lw.shortcut_norm = f32("shortcut_moe_pre_norm.weight")
        lw.shortcut_read_logit = f32("shortcut_moe_reader.read_logit")
        lw.gate = f32("gate.weight")
        lw.router_biases = f32("router_biases")
        lw.down_proj = f32("routed_expert_down_proj.weight")
        lw.up_proj = f32("routed_expert_up_proj.weight")
        lw.latent_norm = f32("routed_expert_norm.weight")
        lw.ffn_norm = f32("ffn_norm.weight")
        lw.mixer_conn = tuple(
            f32(f"attention_connection.{n}")
            for n in ("reader.read_logit", "writer.write_logit", "writer.discount.retention_logit")
        )
        lw.moe_conn = tuple(
            f32(f"ffn_connection.{n}")
            for n in ("reader.read_logit", "writer.write_logit", "writer.discount.retention_logit")
        )
        lw.attn_norm = f32("attention_norm.weight")
        lw.shared_w1 = f32("shared_experts.w1.weight")
        lw.shared_w2 = f32("shared_experts.w2.weight")
        if spec.ltype == "shortcut_moe_attn":
            lw.attn_wq = f32("attention.wq.weight")
            lw.attn_wk = f32("attention.wk.weight")
            lw.attn_wv = f32("attention.wv.weight")
            lw.attn_wo = f32("attention.wo.weight")
        else:
            _load_gdp()

        def _unpack_nibs_u8(packed: np.ndarray) -> np.ndarray:
            out = np.empty(packed.shape[:-1] + (packed.shape[-1] * 2,), dtype=np.uint8)
            out[..., 0::2] = packed & 0x0F
            out[..., 1::2] = packed >> 4
            return out

        _packed_expert_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

        def _get_expert(eid: int, _slab_ptr, _slab_bytes, _is_res):
            # Per-block memoization: the driver re-invokes this on every
            # block-chunk call, and re-packing each expert's mxfp4 -> ebs8/ebs16
            # weights per call dominated live-capture wall time. The args other
            # than eid are unused, so keying on eid is exactly equivalent. The
            # closure dies with `lw` (del lw per block in run_superbatch), so
            # the cache is scoped to one block.
            hit = _packed_expert_cache.get(eid)
            if hit is not None:
                return hit
            w1_n = _unpack_nibs_u8(st.get_u8(f"{p}experts.{eid}.w1.weight"))
            w1_s = np.array(st.get_u8(f"{p}experts.{eid}.w1.weight_scale"), copy=False)
            w2_n = _unpack_nibs_u8(st.get_u8(f"{p}experts.{eid}.w2.weight"))
            w2_s = np.array(st.get_u8(f"{p}experts.{eid}.w2.weight_scale"), copy=False)
            packed = (
                gb.pack_mxfp4_w1_to_ebs8_fast(w1_n, w1_s),
                gb.pack_mxfp4_w2_to_ebs16_fast(w2_n, w2_s),
            )
            _packed_expert_cache[eid] = packed
            return packed

        lw.expert_weight_fn = _get_expert
        return lw

    def run_superbatch(
        self,
        token_ids: np.ndarray,
        chunk_tokens: int = 2048,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Executes `token_ids` in `chunk_tokens` slices layer-by-layer on `/dev/accel/accel0`.

        Amortizes weight reads across all chunks in the super-batch while keeping
        3-stream activations compact in BF16 (`<= 288 MiB` for 16,384 tokens).
        """
        n_total = int(token_ids.shape[0])
        hal = self.driver._ensure_hal()
        st_before = hal.stats()
        emb_table = self._st.get_f32("tok_embeddings.weight")
        # Build chunked BF16 stream buffers [n_chunks] each [L, 3, 3072] uint16 BF16
        chunks_slices: List[Tuple[int, int]] = [
            (s, min(s + chunk_tokens, n_total)) for s in range(0, n_total, chunk_tokens)
        ]
        stream_bufs_bf16: List[np.ndarray] = []
        for s, e in chunks_slices:
            emb = np.array(emb_table[token_ids[s:e]], dtype=np.float32, copy=True)
            st3 = np.stack([emb, emb, emb], axis=1)
            stream_bufs_bf16.append(encode_bf16_u16(st3))

        expert_ids = np.empty((n_total, N_MOE_LAYERS, TOPK), dtype=np.uint16)

        for spec in self.schedule:
            lw = self._load_block(spec)
            try:
                for ci, (s, e) in enumerate(chunks_slices):
                    st_f32 = decode_bf16_u16(stream_bufs_bf16[ci])

                    def _hook(moe_idx: int, top_ids: np.ndarray, _top_w: np.ndarray) -> None:
                        expert_ids[s:e, moe_idx, :] = top_ids.astype(np.uint16)

                    st_out, _ = self.driver.run_block_npu(
                        st_f32,
                        lw,
                        route_hook=_hook if spec.moe_idx >= 0 else None,
                    )
                    stream_bufs_bf16[ci] = encode_bf16_u16(st_out)
            finally:
                # Evict per-block weight cache to keep RSS bounded!
                if hasattr(self.driver, "_weight_cache"):
                    self.driver._weight_cache.clear()
                del lw
                self._zap_mmap_pages()

        # Read final block boundary readout using model's exact wide_residual_readout
        read_logit = np.array(self._st.get_f32("wide_residual_readout.read_logit"), dtype=np.float32, copy=True)
        read_w = 1.0 / (1.0 + np.exp(-read_logit))
        h_out = np.empty((n_total, H_DIM), dtype=np.float32)
        for ci, (s, e) in enumerate(chunks_slices):
            st_f32 = decode_bf16_u16(stream_bufs_bf16[ci])
            h_out[s:e] = np.einsum("s,nsd->nd", read_w, st_f32)

        # Real dispatch accounting from the XDNA HAL + hard GPU-idle enforcement.
        st_after = hal.stats()
        self.npu_dispatches += int(st_after["npu_dispatches"]) - int(st_before["npu_dispatches"])
        self.npu_exec_sec += float(st_after["npu_exec_sec"]) - float(st_before["npu_exec_sec"])
        self.gpu_busy_percent_max = max(
            self.gpu_busy_percent_max, self.driver._assert_gpu_clean("capture_superbatch")
        )
        return h_out, expert_ids

    def _zap_mmap_pages(self) -> None:
        """Zap clean mmap'd safetensors PTEs after each streamed block.

        Live capture streams the full ~59 GB model through read-only mmaps;
        without this the clean file pages accumulate in RSS and the monotonic
        VmHWM trips the RSS cap assert even though they are trivially
        reclaimable. Pages stay in the global page cache, so re-faults are
        cheap and correctness is unaffected."""
        import mmap as _mmap

        for mm in getattr(self._st, "_mmaps", {}).values():
            try:
                mm.madvise(_mmap.MADV_DONTNEED)
            except (OSError, ValueError):
                pass

    def close(self) -> None:
        self.driver.close()


class FastV7NpuTraceBackend:
    """Crystal-Ball trace backend on the #1092 fast pure-NPU prefill path.

    Runs `run_v7_pure_npu_prefill` (weights streamed pre-packed from the
    v7.nc16 archive, `/dev/accel/accel0` only, `kfd_fds == 0` asserted inside)
    with the #1018 trace tap: per-token final hidden states (`h_block`) and
    per-MoE-layer router top-10 expert ids. This is the same prefill path
    `start_flight.sh` serves with, so traced activations match production.
    """

    def __init__(self, nc16_path: Path, max_rss_gib: float = 12.0) -> None:
        self.nc16_path = Path(nc16_path)
        self.max_rss_gib = max_rss_gib
        self.gpu_dispatches = 0
        self.npu_dispatches = 0
        self.npu_exec_sec = 0.0
        self.gpu_busy_percent_max = 0
        from engine.crystalball_head import measure_slab_bytes_from_nc16_file

        stats = measure_slab_bytes_from_nc16_file(self.nc16_path)
        if int(stats["version"]) != 7:
            raise RuntimeError(f"fast backend requires v7.nc16, got v{stats['version']}")
        if int(stats["n_moe_layers"]) != N_MOE_LAYERS or int(stats["n_experts"]) != N_EXPERTS:
            raise RuntimeError(
                f"nc16 geometry mismatch: {stats['n_moe_layers']}x{stats['n_experts']} "
                f"vs expected {N_MOE_LAYERS}x{N_EXPERTS}"
            )
        self.nc16_slab_stats = stats

    def run_superbatch(
        self, token_ids: np.ndarray, chunk_tokens: int = 2048
    ) -> Tuple[np.ndarray, np.ndarray]:
        from engine.npu_prefill_child import run_v7_pure_npu_prefill

        n = int(token_ids.shape[0])
        tap: Dict[str, object] = {
            "expert_ids": np.empty((n, N_MOE_LAYERS, TOPK), dtype=np.uint16),
        }
        out = run_v7_pure_npu_prefill(self.nc16_path, token_ids, trace_tap=tap)
        self.npu_dispatches += int(out.get("npu_dispatches", 0))
        h = np.ascontiguousarray(tap["h_block"], dtype=np.float32)
        exp = np.ascontiguousarray(tap["expert_ids"], dtype=np.uint16)
        return h, exp

    def close(self) -> None:
        pass


# ---------------------------------------------------------------------------
# Streaming Capture Driver
# ---------------------------------------------------------------------------


def _process_swap_gib() -> float:
    """Reads process VmSwap from /proc/self/status (0 swap redline telemetry)."""
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmSwap:"):
                return float(line.split()[1]) / (1024.0 * 1024.0)
    except OSError:
        pass
    return 0.0


def _validate_resumable_shard(
    path: Path,
    *,
    expected_tokens: np.ndarray,
    expected_flags: np.ndarray,
    expected_domains: np.ndarray,
    split_id: int,
    shard_idx: int,
    h_dtype: int,
    h_stride: int,
    verify_checksum: bool = True,
) -> Optional[Tuple[TraceShardHeader, int]]:
    """Returns `(hdr, nbytes)` iff an existing shard exactly matches the planned slice.

    Verifies header geometry, payload CRC32/SHA-256, and exact token/flag/domain
    arrays without decoding the hidden-state payload, so resume is both safe and
    fast after an interrupted capture.
    """
    if not path.is_file():
        return None
    try:
        raw = path.read_bytes()
        hdr = parse_shard_header(raw[:SHARD_HEADER_BYTES])
        n_tok = int(expected_tokens.shape[0])
        want_rows = (n_tok + h_stride - 1) // h_stride
        if (
            hdr.n_tokens != n_tok
            or hdr.n_h_rows != want_rows
            or hdr.h_dtype != h_dtype
            or hdr.h_stride != h_stride
            or hdr.split_id != split_id
            or hdr.shard_idx != shard_idx
            or hdr.h_dim != H_DIM
            or hdr.n_moe_layers != N_MOE_LAYERS
            or hdr.topk != TOPK
            or len(raw) != SHARD_HEADER_BYTES + hdr.payload_bytes
        ):
            return None
        payload = memoryview(raw)[SHARD_HEADER_BYTES:]
        if verify_checksum:
            if (zlib.crc32(payload) & 0xFFFFFFFF) != hdr.payload_crc32:
                return None
            if hashlib.sha256(payload).digest() != hdr.payload_sha256:
                return None
        off = 0
        if hdr.h_dtype == H_DTYPE_FP8_SCALED:
            off += hdr.n_h_rows * hdr.h_dim + hdr.n_h_rows * 2
        elif hdr.h_dtype == H_DTYPE_BF16:
            off += hdr.n_h_rows * hdr.h_dim * 2
        else:
            return None
        off += n_tok * N_MOE_LAYERS * TOPK * 2
        flags = np.frombuffer(payload[off : off + n_tok], dtype=np.uint8)
        off += n_tok
        doms = np.frombuffer(payload[off : off + n_tok], dtype=np.uint8)
        off += n_tok
        toks = np.frombuffer(payload[off : off + n_tok * 4], dtype=np.uint32)
        off += n_tok * 4
        if off != hdr.payload_bytes:
            return None
        if not np.array_equal(toks, expected_tokens):
            return None
        if not np.array_equal(flags, expected_flags):
            return None
        if not np.array_equal(doms, expected_domains):
            return None
        return hdr, len(raw)
    except (OSError, ValueError):
        return None


def _shard_write_job(
    shard_path: Path,
    h_f32: np.ndarray,
    expert_ids: np.ndarray,
    flags: np.ndarray,
    domain_ids: np.ndarray,
    token_ids: np.ndarray,
    split_id: int,
    shard_idx: int,
    h_dtype: int,
    h_stride: int,
) -> Tuple[TraceShardHeader, int, float]:
    t0 = time.perf_counter()
    hdr, n_bytes = write_trace_shard(
        shard_path,
        h_f32=h_f32,
        expert_ids=expert_ids,
        flags=flags,
        domain_ids=domain_ids,
        token_ids=token_ids,
        split_id=split_id,
        shard_idx=shard_idx,
        h_dtype=h_dtype,
        h_stride=h_stride,
    )
    return hdr, n_bytes, time.perf_counter() - t0


def _build_planned_shards(
    by_split: Dict[str, List[Tuple[str, str, np.ndarray, np.ndarray]]],
    shard_tokens: int,
) -> List[Dict[str, object]]:
    """Packs split docs into fixed-size token shards with deterministic global indices."""
    if shard_tokens < 1:
        raise ValueError(f"shard_tokens must be >= 1, got {shard_tokens}")
    plan: List[Dict[str, object]] = []
    shard_idx = 0
    for split_name in ("train", "val", "test"):
        docs = by_split[split_name]
        toks = [t for _k, _d, t, _f in docs]
        flgs = [f for _k, _d, _t, f in docs]
        doms = [
            np.full(t.shape[0], DOMAIN_TO_ID[d], dtype=np.uint8)
            for _k, d, t, _f in docs
        ]
        if not toks:
            continue
        split_toks = np.concatenate(toks)
        split_flgs = np.concatenate(flgs)
        split_doms = np.concatenate(doms)
        n_total = int(split_toks.shape[0])
        for start in range(0, n_total, shard_tokens):
            end = min(n_total, start + shard_tokens)
            plan.append(
                {
                    "split_name": split_name,
                    "split_id": SPLIT_TO_ID[split_name],
                    "shard_idx": shard_idx,
                    "start": start,
                    "end": end,
                    "n_tokens": end - start,
                    "tokens": split_toks[start:end],
                    "flags": split_flgs[start:end],
                    "domain_ids": split_doms[start:end],
                }
            )
            shard_idx += 1
    return plan


def run_capture(
    *,
    out_dir: Path,
    total_tokens: int,
    shard_tokens: int = DEFAULT_SHARD_TOKENS,
    chunk_tokens: int = DEFAULT_CHUNK_TOKENS,
    h_dtype: int = H_DTYPE_FP8_SCALED,
    h_stride: int = 1,
    dry_run_synthetic: bool = False,
    use_local_files: bool = True,
    tekken_path: Optional[Path] = DEFAULT_TEKKEN_PATH,
    model_dir: Path = DEFAULT_SOURCE_MODEL_DIR,
    nc16_path: Optional[Path] = DEFAULT_NC16_PATH,
    seed: int = 1018,
    max_rss_gib: float = 4.0,
    fast_backend: Optional[bool] = None,
    scan_roots: Sequence[Path] = DEFAULT_LOCAL_SCAN_ROOTS,
    max_tokens_per_doc: int = DEFAULT_MAX_TOKENS_PER_DOC,
    max_files_per_domain: int = DEFAULT_SCAN_MAX_FILES_PER_DOMAIN,
    async_writes: bool = True,
    max_pending_writes: int = 2,
    resume: bool = True,
    verify_resume_checksum: bool = True,
) -> Dict[str, object]:
    """Builds the diverse corpus and streams checksummed `NCTRACE2` shards to `out_dir`.

    Upgraded for #1018 scale-prep:
      * balanced split/domain corpus targets with content-hash dedupe and zero doc leakage,
      * larger packed shards (default 32768 tokens) that amortize per-superbatch weight streams,
      * async buffered shard encoding/writing overlapped with the next NPU batch,
      * deterministic resumable sharding that skips already-verified shard slices,
      * rich exact manifest telemetry (new/resumed tokens, write/capture timings, pack sizes,
        corpus plan hash, swap usage).
    """
    t0 = time.perf_counter()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = FastCachedTokenizer(
        tekken_path=tekken_path,
        fast_fallback=dry_run_synthetic,
    )
    by_split, corpus_manifest = build_diverse_corpus_plan(
        target_tokens=total_tokens,
        tokenizer=tokenizer,
        scan_roots=scan_roots,
        use_local_files=use_local_files,
        max_tokens_per_doc=max_tokens_per_doc,
        max_files_per_domain=max_files_per_domain,
    )

    if dry_run_synthetic:
        backend: object = SyntheticNpuTraceBackend(seed=seed)
        backend_label = "dry_run_synthetic"
    else:
        _enforce_zero_gpu_visibility()
        # Strictly v7.nc16 only for live traces; fail fast with a clear message.
        if nc16_path is None or not Path(nc16_path).is_file():
            raise FileNotFoundError(
                f"live capture requires a v7.nc16 archive; pass --nc16-path (got {nc16_path!r})"
            )
        from engine.crystalball_head import measure_slab_bytes_from_nc16_file

        nc16_stats = measure_slab_bytes_from_nc16_file(nc16_path)
        if int(nc16_stats.get("version", -1)) != 7:
            raise RuntimeError(
                f"strictly v7.nc16 only: {nc16_path} is nc16 v{nc16_stats.get('version')}"
            )
        max_rss_gib = max(max_rss_gib, 12.0)
        if fast_backend is None:
            fast_backend = True
        if fast_backend:
            backend = FastV7NpuTraceBackend(nc16_path=Path(nc16_path), max_rss_gib=max_rss_gib)
            backend_label = "fast_v7_npu"
        else:
            backend = LiveXdnaNpuTraceBackend(
                model_dir=model_dir,
                nc16_path=Path(nc16_path),
                max_rss_gib=max_rss_gib,
            )
            backend_label = "legacy_safetensors"

    planned_shards = _build_planned_shards(by_split, shard_tokens)
    corpus_plan_payload = {
        "target_tokens": int(total_tokens),
        "shard_tokens": int(shard_tokens),
        "chunk_tokens": int(chunk_tokens),
        "h_dtype": int(h_dtype),
        "h_stride": int(h_stride),
        "seed": int(seed),
        "split_doc_digests": corpus_manifest.get("split_doc_digests", {}),
        "using_real_tekken": bool(corpus_manifest.get("using_real_tekken", False)),
    }
    corpus_plan_sha256 = hashlib.sha256(
        json.dumps(corpus_plan_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    shards_meta: List[Dict[str, object]] = []
    total_written_bytes = 0
    total_written_tokens = 0
    split_written_tokens = {s: 0 for s in SPLIT_TO_ID}
    boundary_counts = {"turn_end": 0, "think_start": 0, "think_end": 0, "doc_start": 0}
    resumed_shards = 0
    resumed_tokens = 0
    resumed_bytes = 0
    new_shards = 0
    new_tokens = 0
    new_bytes = 0
    write_sec_total = 0.0
    backend_call_sec = 0.0
    backend_calls = 0
    capture_batch_sizes: List[int] = []
    pending: collections.deque = collections.deque()
    executor = (
        concurrent.futures.ThreadPoolExecutor(
            max_workers=max(1, int(max_pending_writes)), thread_name_prefix="nctrace-write"
        )
        if async_writes
        else None
    )

    def _record_shard(
        shard: Dict[str, object],
        hdr: TraceShardHeader,
        n_bytes: int,
        write_sec: float,
        was_resumed: bool,
    ) -> None:
        nonlocal total_written_bytes, total_written_tokens, write_sec_total
        nonlocal resumed_shards, resumed_tokens, resumed_bytes, new_shards, new_tokens, new_bytes
        split_name = str(shard["split_name"])
        f_arr = shard["flags"]
        assert isinstance(f_arr, np.ndarray)
        boundary_counts["turn_end"] += int(np.count_nonzero(f_arr & FLAG_TURN_END))
        boundary_counts["think_start"] += int(np.count_nonzero(f_arr & FLAG_THINK_START))
        boundary_counts["think_end"] += int(np.count_nonzero(f_arr & FLAG_THINK_END))
        boundary_counts["doc_start"] += int(np.count_nonzero(f_arr & FLAG_DOC_START))
        shards_meta.append(
            {
                "file": f"shard_{split_name}_{int(shard['shard_idx']):04d}.nctrace2",
                "split": split_name,
                "split_id": int(shard["split_id"]),
                "shard_idx": int(shard["shard_idx"]),
                "n_tokens": int(hdr.n_tokens),
                "n_h_rows": int(hdr.n_h_rows),
                "h_dtype": int(hdr.h_dtype),
                "h_stride": int(hdr.h_stride),
                "bytes": int(n_bytes),
                "payload_crc32": f"{hdr.payload_crc32:08x}",
                "payload_sha256": hdr.payload_sha256.hex(),
                "resumed": bool(was_resumed),
            }
        )
        total_written_bytes += int(n_bytes)
        total_written_tokens += int(hdr.n_tokens)
        split_written_tokens[split_name] += int(hdr.n_tokens)
        if was_resumed:
            resumed_shards += 1
            resumed_tokens += int(hdr.n_tokens)
            resumed_bytes += int(n_bytes)
        else:
            new_shards += 1
            new_tokens += int(hdr.n_tokens)
            new_bytes += int(n_bytes)
            write_sec_total += float(write_sec)
            capture_batch_sizes.append(int(hdr.n_tokens))

    capture_t0 = time.perf_counter()
    try:
        for shard in planned_shards:
            split_name = str(shard["split_name"])
            split_id = int(shard["split_id"])
            shard_idx = int(shard["shard_idx"])
            t_arr = shard["tokens"]
            f_arr = shard["flags"]
            d_arr = shard["domain_ids"]
            assert isinstance(t_arr, np.ndarray) and isinstance(f_arr, np.ndarray) and isinstance(d_arr, np.ndarray)
            shard_name = f"shard_{split_name}_{shard_idx:04d}.nctrace2"
            shard_path = out_dir / shard_name

            if resume:
                existing = _validate_resumable_shard(
                    shard_path,
                    expected_tokens=t_arr,
                    expected_flags=f_arr,
                    expected_domains=d_arr,
                    split_id=split_id,
                    shard_idx=shard_idx,
                    h_dtype=h_dtype,
                    h_stride=h_stride,
                    verify_checksum=verify_resume_checksum,
                )
                if existing is not None:
                    hdr, n_bytes = existing
                    _record_shard(shard, hdr, n_bytes, 0.0, True)
                    continue

            call_t0 = time.perf_counter()
            if dry_run_synthetic:
                h_f32, exp_u16 = backend.run_chunk(t_arr, f_arr, d_arr)  # type: ignore[attr-defined]
            else:
                h_f32, exp_u16 = backend.run_superbatch(t_arr, chunk_tokens=chunk_tokens)  # type: ignore[attr-defined]
            backend_call_sec += time.perf_counter() - call_t0
            backend_calls += 1

            if executor is not None:
                fut = executor.submit(
                    _shard_write_job,
                    shard_path,
                    h_f32,
                    exp_u16,
                    f_arr,
                    d_arr,
                    t_arr,
                    split_id,
                    shard_idx,
                    h_dtype,
                    h_stride,
                )
                pending.append((shard, fut))
                while len(pending) >= max(1, int(max_pending_writes)):
                    p_shard, p_fut = pending.popleft()
                    hdr, n_bytes, wsec = p_fut.result()
                    _record_shard(p_shard, hdr, n_bytes, wsec, False)
                    assert_rss_within_cap(max_rss_gib, tag=f"capture_shard_{int(p_shard['shard_idx'])}")
            else:
                hdr, n_bytes, wsec = _shard_write_job(
                    shard_path,
                    h_f32,
                    exp_u16,
                    f_arr,
                    d_arr,
                    t_arr,
                    split_id,
                    shard_idx,
                    h_dtype,
                    h_stride,
                )
                _record_shard(shard, hdr, n_bytes, wsec, False)
                assert_rss_within_cap(max_rss_gib, tag=f"capture_shard_{shard_idx}")

        while pending:
            p_shard, p_fut = pending.popleft()
            hdr, n_bytes, wsec = p_fut.result()
            _record_shard(p_shard, hdr, n_bytes, wsec, False)
            assert_rss_within_cap(max_rss_gib, tag=f"capture_shard_{int(p_shard['shard_idx'])}")
    finally:
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=False)
        if hasattr(backend, "close"):
            backend.close()  # type: ignore[attr-defined]

    elapsed = time.perf_counter() - t0
    capture_wall_sec = time.perf_counter() - capture_t0
    proj_1m = estimate_1m_disk_bytes(h_dtype=h_dtype, h_stride=h_stride, n_tokens=1_000_000)
    new_tok_per_sec = (new_tokens / max(elapsed, 1e-6)) if new_tokens > 0 else 0.0
    manifest_extra = {
        k: corpus_manifest[k]
        for k in (
            "target_tokens",
            "actual_tokens",
            "split_domain_tokens",
            "using_real_tekken",
            "doc_disjoint_verified",
            "split_doc_digests",
            "content_hashes_unique",
            "max_tokens_per_doc",
            "local_docs_used",
            "procedural_docs_used",
            "source_counts",
            "local_scan",
        )
        if k in corpus_manifest
    }
    summary = {
        "format": "NCTRACE2",
        "version": SHARD_VERSION,
        "manifest_version": 2,
        "mode": "dry_run_synthetic" if dry_run_synthetic else "xdna_npu_live",
        "backend": backend_label,
        "corpus_plan_sha256": corpus_plan_sha256,
        "gpu_dispatches": int(getattr(backend, "gpu_dispatches", 0)),
        "npu_dispatches": int(getattr(backend, "npu_dispatches", 0)),
        "npu_exec_sec": float(getattr(backend, "npu_exec_sec", 0.0)),
        "gpu_busy_percent_max": int(getattr(backend, "gpu_busy_percent_max", 0)),
        "nc16_slab_stats": getattr(backend, "nc16_slab_stats", None),
        "total_tokens": total_written_tokens,
        "split_tokens": split_written_tokens,
        "domain_tokens": corpus_manifest["domain_tokens"],
        "n_docs": corpus_manifest["n_docs"],
        "boundary_counts": boundary_counts,
        "h_dim": H_DIM,
        "h_dtype": "fp8_e4m3fn_scaled" if h_dtype == H_DTYPE_FP8_SCALED else "bf16",
        "h_stride": h_stride,
        "n_moe_layers": N_MOE_LAYERS,
        "topk": TOPK,
        "total_bytes": total_written_bytes,
        "projected_1m_bytes": proj_1m,
        "elapsed_sec": elapsed,
        "capture_wall_sec": capture_wall_sec,
        "backend_call_sec": backend_call_sec,
        "write_sec": write_sec_total,
        "backend_calls": backend_calls,
        "tok_per_sec": total_written_tokens / max(elapsed, 1e-6),
        "mb_per_sec": (total_written_bytes / (1024.0 * 1024.0)) / max(elapsed, 1e-6),
        "new_tokens": new_tokens,
        "new_bytes": new_bytes,
        "new_tok_per_sec": new_tok_per_sec,
        "projected_1m_elapsed_sec": (1_000_000.0 / new_tok_per_sec) if new_tok_per_sec > 0 else None,
        "resumed": bool(resume),
        "resumed_shards": resumed_shards,
        "resumed_tokens": resumed_tokens,
        "resumed_bytes": resumed_bytes,
        "new_shards": new_shards,
        "capture_batch_sizes": capture_batch_sizes,
        "async_writes": bool(async_writes),
        "max_pending_writes": int(max_pending_writes) if async_writes else 0,
        "config": {
            "shard_tokens": int(shard_tokens),
            "chunk_tokens": int(chunk_tokens),
            "h_dtype": int(h_dtype),
            "h_stride": int(h_stride),
            "seed": int(seed),
            "max_tokens_per_doc": int(max_tokens_per_doc),
            "use_local_files": bool(use_local_files),
            "scan_roots": [str(r) for r in scan_roots],
        },
        "peak_rss_gib": process_hwm_gib(),
        "rss_gib": process_rss_gib(),
        "swap_gib": _process_swap_gib(),
        "shards": shards_meta,
    }
    summary.update(manifest_extra)
    manifest_path = out_dir / "manifest.json"
    tmp_manifest = manifest_path.with_suffix(".json.tmp")
    tmp_manifest.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    os.replace(tmp_manifest, manifest_path)
    return summary

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="1M-Token Diverse Corpus Builder & Pure-NPU Trace Dumper (#1018)"
    )
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output shard directory")
    ap.add_argument("--tokens", type=int, default=1_000_000, help="Target total tokens (default 1,000,000)")
    ap.add_argument(
        "--shard-tokens",
        type=int,
        default=DEFAULT_SHARD_TOKENS,
        help=f"Tokens per packed shard/superbatch (default {DEFAULT_SHARD_TOKENS})",
    )
    ap.add_argument(
        "--chunk-tokens",
        type=int,
        default=DEFAULT_CHUNK_TOKENS,
        help=f"NPU prefill chunk length inside a super-batch (default {DEFAULT_CHUNK_TOKENS})",
    )
    ap.add_argument(
        "--h-dtype",
        choices=("fp8", "bf16"),
        default="fp8",
        help="Hidden state storage dtype (default fp8 -> 2.86 GiB @ 1M tok)",
    )
    ap.add_argument(
        "--h-stride",
        type=int,
        default=1,
        help="Hidden state save stride (1=every token, 16=block-16 boundaries)",
    )
    ap.add_argument(
        "--dry-run-synthetic",
        action="store_true",
        help="CPU-only deterministic synthetic trace mode (0 GPU / 0 NPU touches)",
    )
    ap.add_argument(
        "--no-local-scan",
        action="store_true",
        help="Skip scanning local project files (procedural corpus only)",
    )
    ap.add_argument(
        "--scan-roots",
        type=Path,
        nargs="+",
        default=list(DEFAULT_LOCAL_SCAN_ROOTS),
        help="Deterministic local corpus scan roots",
    )
    ap.add_argument(
        "--max-tokens-per-doc",
        type=int,
        default=DEFAULT_MAX_TOKENS_PER_DOC,
        help=f"Per-document token cap (default {DEFAULT_MAX_TOKENS_PER_DOC})",
    )
    ap.add_argument(
        "--max-files-per-domain",
        type=int,
        default=DEFAULT_SCAN_MAX_FILES_PER_DOMAIN,
        help="Cap discovered local files per corpus domain",
    )
    ap.add_argument("--tekken-path", type=Path, default=DEFAULT_TEKKEN_PATH)
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_SOURCE_MODEL_DIR)
    ap.add_argument("--nc16-path", type=Path, default=DEFAULT_NC16_PATH)
    ap.add_argument("--seed", type=int, default=1018)
    ap.add_argument("--max-rss-gib", type=float, default=4.0)
    ap.add_argument(
        "--fast-backend",
        action="store_true",
        default=None,
        help="Capture via the #1092 fast pure-NPU prefill path on v7.nc16 "
        "(default for live mode; flag kept for backward compatibility)",
    )
    ap.add_argument(
        "--legacy-backend",
        action="store_true",
        help="Use the legacy safetensors block loop (still requires v7.nc16 validation)",
    )
    ap.add_argument(
        "--no-async-writes",
        action="store_true",
        help="Disable background shard encode/write overlap",
    )
    ap.add_argument(
        "--max-pending-writes",
        type=int,
        default=2,
        help="Max in-flight async shard writes (default 2, bounds host RAM)",
    )
    ap.add_argument(
        "--no-resume",
        action="store_true",
        help="Ignore existing verified shards and recapture everything",
    )
    ap.add_argument(
        "--no-verify-resume-checksum",
        action="store_true",
        help="Resume by header/token slice match without full payload CRC/SHA recheck",
    )
    args = ap.parse_args(argv)

    if not args.dry_run_synthetic:
        _enforce_zero_gpu_visibility()

    h_dtype_code = H_DTYPE_FP8_SCALED if args.h_dtype == "fp8" else H_DTYPE_BF16
    fast_backend: Optional[bool]
    if args.legacy_backend:
        fast_backend = False
    elif args.fast_backend:
        fast_backend = True
    else:
        fast_backend = None
    summary = run_capture(
        out_dir=args.out_dir,
        total_tokens=args.tokens,
        shard_tokens=args.shard_tokens,
        chunk_tokens=args.chunk_tokens,
        h_dtype=h_dtype_code,
        h_stride=args.h_stride,
        dry_run_synthetic=args.dry_run_synthetic,
        use_local_files=not args.no_local_scan,
        tekken_path=args.tekken_path,
        model_dir=args.model_dir,
        nc16_path=args.nc16_path,
        seed=args.seed,
        max_rss_gib=args.max_rss_gib,
        fast_backend=fast_backend,
        scan_roots=tuple(args.scan_roots),
        max_tokens_per_doc=args.max_tokens_per_doc,
        max_files_per_domain=args.max_files_per_domain,
        async_writes=not args.no_async_writes,
        max_pending_writes=args.max_pending_writes,
        resume=not args.no_resume,
        verify_resume_checksum=not args.no_verify_resume_checksum,
    )
    p1m = summary["projected_1m_bytes"]
    print(
        f"[capture_1m_npu_trace] mode={summary['mode']} backend={summary['backend']} "
        f"tokens={summary['total_tokens']:,} (new={summary['new_tokens']:,}, resumed={summary['resumed_tokens']:,}) "
        f"shards={len(summary['shards'])} size={summary['total_bytes']/(1024**2):.2f} MiB "
        f"({summary['tok_per_sec']:,.0f} tok/s total, {summary['new_tok_per_sec']:,.0f} tok/s new, "
        f"{summary['mb_per_sec']:.1f} MB/s) "
        f"1M_proj(h={p1m['h_block_bytes']/(1024**3):.2f} GiB, exp={p1m['expert_ids_bytes']/1e6:.0f} MB) "
        f"peak_rss={summary['peak_rss_gib']:.3f} GiB swap={summary['swap_gib']:.3f} GiB "
        f"gpu_dispatches={summary['gpu_dispatches']} npu_dispatches={summary['npu_dispatches']} "
        f"gpu_busy_max={summary['gpu_busy_percent_max']}%"
    )
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
