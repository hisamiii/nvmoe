#!/usr/bin/env python3
"""Zero-Duplicate-RAM Progressive Bitplane Penumbra lm_head Packer (100% Bit-Exact).

Splits BF16 output.weight [V, K] (262,144 x 3,072 = 1,536 MiB raw, 1,051.5 MiB v3 tANS)
ONCE into:
  - Phase A (397.0 MiB): Coalesced wave64 Q4_G128 screen + per-row rounding-safe L2
    radius rad[r] (+1 FP32 ULP safety margin & scale-cancellation guard).
  - Phase B (~676.2 MiB): Conditional exact BF16 residual bitstream (LSB-first
    Truncated Binary for interior bins + capped Rice-7/Rice-4 for zero/tail bins +
    universal 16-bit raw escape -> 0 bit errors across ALL 65,536 uint16 values!).

Total RAM for real 262,144 x 3,072 output.weight: ~1,073 MiB (1.048 GiB), freeing
~+375 MiB vs v3 output.weight + duplicate Q4_G128 shadow (~1,448.5 MiB).

Provides both:
  1. Fast multi-threaded C++20 ctypes backend (`runtime/penumbra_lmhead.cc`) for packing
     and verifying all 262,144 rows in seconds.
  2. Pure-Python reference decoder (`reconstruct_row_py`) for independent cross-check of
     bitstream wire compatibility between Python, C++, and gfx1151 .loom kernels.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import struct
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNTIME_DIR = REPO_ROOT / "runtime"
PENUMBRA_MAGIC = 0x4250434E  # "NCPB"
PENUMBRA_VERSION = 2
PENUMBRA_BLOCK_SIZE = 128
PENUMBRA_BLOCKS_PER_CHUNK = 2
PENUMBRA_WAVE_SIZE = 64
PENUMBRA_ESC_UNARY = 15
PENUMBRA_SENTINEL_WORDS = 2

_LIB_CACHE: dict[str, ctypes.CDLL] = {}


def load_penumbra_lib(so_path: Path | None = None) -> ctypes.CDLL:
    """Build (if needed) and load the standalone libpenumbra_lmhead.so."""
    if so_path is None:
        cache_dir = Path(tempfile.gettempdir()) / "nc16_penumbra_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        so_path = cache_dir / "libpenumbra_lmhead.so"

    key = str(so_path.resolve())
    src_cc = RUNTIME_DIR / "penumbra_lmhead.cc"
    src_h = RUNTIME_DIR / "penumbra_lmhead.h"
    src_mtime = max(src_cc.stat().st_mtime, src_h.stat().st_mtime)

    need_build = (not so_path.is_file()) or (so_path.stat().st_mtime < src_mtime)
    if need_build:
        tmp_so = so_path.with_suffix(f".tmp.{os.getpid()}.so")
        cmd = [
            "nice",
            "-n",
            "10",
            "g++",
            "-std=c++20",
            "-O3",
            "-march=native",
            "-fPIC",
            "-shared",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-pthread",
            f"-I{RUNTIME_DIR}",
            str(src_cc),
            "-o",
            str(tmp_so),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Failed to compile libpenumbra_lmhead.so:\n{proc.stderr}\n{proc.stdout}"
            )
        os.replace(tmp_so, so_path)
        _LIB_CACHE.pop(key, None)

    if key in _LIB_CACHE:
        return _LIB_CACHE[key]

    lib = ctypes.CDLL(str(so_path))
    lib.nc16_penumbra_create.restype = ctypes.c_void_p
    lib.nc16_penumbra_destroy.argtypes = [ctypes.c_void_p]
    lib.nc16_penumbra_pack_bf16.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
    ]
    lib.nc16_penumbra_pack_bf16.restype = ctypes.c_int
    lib.nc16_penumbra_save.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.nc16_penumbra_save.restype = ctypes.c_int
    lib.nc16_penumbra_load.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.nc16_penumbra_load.restype = ctypes.c_int
    lib.nc16_penumbra_vocab_size.argtypes = [ctypes.c_void_p]
    lib.nc16_penumbra_vocab_size.restype = ctypes.c_uint32
    lib.nc16_penumbra_hidden_dim.argtypes = [ctypes.c_void_p]
    lib.nc16_penumbra_hidden_dim.restype = ctypes.c_uint32
    lib.nc16_penumbra_num_chunks.argtypes = [ctypes.c_void_p]
    lib.nc16_penumbra_num_chunks.restype = ctypes.c_uint32
    lib.nc16_penumbra_phase_a_bytes.argtypes = [ctypes.c_void_p]
    lib.nc16_penumbra_phase_a_bytes.restype = ctypes.c_uint64
    lib.nc16_penumbra_phase_b_bytes.argtypes = [ctypes.c_void_p]
    lib.nc16_penumbra_phase_b_bytes.restype = ctypes.c_uint64
    lib.nc16_penumbra_total_bytes.argtypes = [ctypes.c_void_p]
    lib.nc16_penumbra_total_bytes.restype = ctypes.c_uint64
    lib.nc16_penumbra_q4_nib_ptr.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64)]
    lib.nc16_penumbra_q4_nib_ptr.restype = ctypes.POINTER(ctypes.c_int32)
    lib.nc16_penumbra_q4_scale_ptr.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64)]
    lib.nc16_penumbra_q4_scale_ptr.restype = ctypes.POINTER(ctypes.c_uint16)
    lib.nc16_penumbra_rad_ptr.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64)]
    lib.nc16_penumbra_rad_ptr.restype = ctypes.POINTER(ctypes.c_float)
    lib.nc16_penumbra_row_off_ptr.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64)]
    lib.nc16_penumbra_row_off_ptr.restype = ctypes.POINTER(ctypes.c_uint32)
    lib.nc16_penumbra_chunk_len_ptr.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64)]
    lib.nc16_penumbra_chunk_len_ptr.restype = ctypes.POINTER(ctypes.c_uint8)
    lib.nc16_penumbra_res_words_ptr.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64)]
    lib.nc16_penumbra_res_words_ptr.restype = ctypes.POINTER(ctypes.c_uint32)
    lib.nc16_penumbra_reconstruct_rows.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint16),
    ]
    lib.nc16_penumbra_reconstruct_rows.restype = ctypes.c_int
    lib.nc16_penumbra_verify_all_rows.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.c_uint32,
    ]
    lib.nc16_penumbra_verify_all_rows.restype = ctypes.c_int64
    lib.nc16_penumbra_query_top1.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_float,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.nc16_penumbra_query_top1.restype = ctypes.c_int

    _LIB_CACHE[key] = lib
    return lib


@dataclass
class PenumbraArrays:
    """Zero-duplicate Phase A + Phase B NumPy buffers ready for GPU or CPU."""

    vocab_size: int
    hidden_dim: int
    n_chunks: int
    q4_nib: np.ndarray     # [n_grp, n_blk, 4, 64, 4] int32
    q4_scale: np.ndarray   # [n_grp, n_blk, 64] float16
    rad: np.ndarray        # [V] float32
    row_off: np.ndarray    # [V + 1] uint32
    chunk_len: np.ndarray  # [V, n_chunks] uint8
    res_words: np.ndarray  # [row_off[V] + 2] uint32

    @property
    def phase_a_bytes(self) -> int:
        return int(self.q4_nib.nbytes + self.q4_scale.nbytes + self.rad.nbytes)

    @property
    def phase_b_bytes(self) -> int:
        return int(self.row_off.nbytes + self.chunk_len.nbytes + self.res_words.nbytes)

    @property
    def total_bytes(self) -> int:
        return self.phase_a_bytes + self.phase_b_bytes


class PenumbraPacker:
    """Managed wrapper around the C++20 PenumbraLmHead handle."""

    def __init__(self, lib: ctypes.CDLL | None = None) -> None:
        self._lib = lib if lib is not None else load_penumbra_lib()
        self._handle = self._lib.nc16_penumbra_create()
        if not self._handle:
            raise MemoryError("nc16_penumbra_create returned NULL")

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.nc16_penumbra_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def __enter__(self) -> "PenumbraPacker":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def pack_bf16(self, w_bf16_u16: np.ndarray, num_threads: int = 0) -> None:
        arr = np.ascontiguousarray(w_bf16_u16, dtype=np.uint16)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D [V, K] uint16 array, got shape={arr.shape}")
        v, k = int(arr.shape[0]), int(arr.shape[1])
        ptr = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
        rc = self._lib.nc16_penumbra_pack_bf16(self._handle, ptr, v, k, int(num_threads))
        if rc != 0:
            raise RuntimeError(f"nc16_penumbra_pack_bf16 failed (rc={rc})")

    def save(self, path: str | Path) -> None:
        rc = self._lib.nc16_penumbra_save(self._handle, str(path).encode("utf-8"))
        if rc != 0:
            raise RuntimeError(f"nc16_penumbra_save failed (rc={rc}) for {path}")

    def load(self, path: str | Path) -> None:
        rc = self._lib.nc16_penumbra_load(self._handle, str(path).encode("utf-8"))
        if rc != 0:
            raise RuntimeError(f"nc16_penumbra_load failed (rc={rc}) for {path}")

    @property
    def vocab_size(self) -> int:
        return int(self._lib.nc16_penumbra_vocab_size(self._handle))

    @property
    def hidden_dim(self) -> int:
        return int(self._lib.nc16_penumbra_hidden_dim(self._handle))

    @property
    def num_chunks(self) -> int:
        return int(self._lib.nc16_penumbra_num_chunks(self._handle))

    @property
    def phase_a_bytes(self) -> int:
        return int(self._lib.nc16_penumbra_phase_a_bytes(self._handle))

    @property
    def phase_b_bytes(self) -> int:
        return int(self._lib.nc16_penumbra_phase_b_bytes(self._handle))

    @property
    def total_bytes(self) -> int:
        return int(self._lib.nc16_penumbra_total_bytes(self._handle))

    def to_numpy(self, copy: bool = True) -> PenumbraArrays:
        v = self.vocab_size
        k = self.hidden_dim
        nc = self.num_chunks
        n_grp = (v + PENUMBRA_WAVE_SIZE - 1) // PENUMBRA_WAVE_SIZE
        n_blk = k // PENUMBRA_BLOCK_SIZE

        def _view(fn, dtype):
            cnt = ctypes.c_uint64(0)
            ptr = fn(self._handle, ctypes.byref(cnt))
            arr = np.ctypeslib.as_array(ptr, shape=(int(cnt.value),)).view(dtype)
            return arr.copy() if copy else arr

        q4_nib = _view(self._lib.nc16_penumbra_q4_nib_ptr, np.int32).reshape(
            n_grp, n_blk, 4, PENUMBRA_WAVE_SIZE, 4
        )
        q4_scale = _view(self._lib.nc16_penumbra_q4_scale_ptr, np.float16).reshape(
            n_grp, n_blk, PENUMBRA_WAVE_SIZE
        )
        rad = _view(self._lib.nc16_penumbra_rad_ptr, np.float32)
        row_off = _view(self._lib.nc16_penumbra_row_off_ptr, np.uint32)
        chunk_len = _view(self._lib.nc16_penumbra_chunk_len_ptr, np.uint8).reshape(v, nc)
        res_words = _view(self._lib.nc16_penumbra_res_words_ptr, np.uint32)
        return PenumbraArrays(
            vocab_size=v,
            hidden_dim=k,
            n_chunks=nc,
            q4_nib=q4_nib,
            q4_scale=q4_scale,
            rad=rad,
            row_off=row_off,
            chunk_len=chunk_len,
            res_words=res_words,
        )

    def reconstruct_rows(self, row_start: int, row_count: int) -> np.ndarray:
        out = np.empty((row_count, self.hidden_dim), dtype=np.uint16)
        ptr = out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
        rc = self._lib.nc16_penumbra_reconstruct_rows(
            self._handle, int(row_start), int(row_count), ptr
        )
        if rc != 0:
            raise RuntimeError(f"nc16_penumbra_reconstruct_rows failed (rc={rc})")
        return out

    def verify_all_rows(self, w_bf16_u16: np.ndarray, num_threads: int = 0) -> int:
        arr = np.ascontiguousarray(w_bf16_u16, dtype=np.uint16)
        ptr = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
        diffs = int(
            self._lib.nc16_penumbra_verify_all_rows(self._handle, ptr, int(num_threads))
        )
        if diffs < 0:
            raise RuntimeError(f"nc16_penumbra_verify_all_rows failed (rc={diffs})")
        return diffs

    def query_top1(
        self,
        x: np.ndarray,
        max_surv: int = 1024,
        n_shards: int = 64,
        margin: float = -1.0e-4,
    ) -> dict:
        xf = np.ascontiguousarray(x, dtype=np.float32)
        best_id = ctypes.c_uint32(0)
        best_lg = ctypes.c_float(0.0)
        surv_cnt = ctypes.c_uint32(0)
        ovf = ctypes.c_uint32(0)
        fb_eval = ctypes.c_uint32(0)
        rc = self._lib.nc16_penumbra_query_top1(
            self._handle,
            xf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(max_surv),
            int(n_shards),
            ctypes.c_float(margin),
            ctypes.byref(best_id),
            ctypes.byref(best_lg),
            ctypes.byref(surv_cnt),
            ctypes.byref(ovf),
            ctypes.byref(fb_eval),
        )
        if rc != 0:
            raise RuntimeError(f"nc16_penumbra_query_top1 failed (rc={rc})")
        return {
            "best_id": int(best_id.value),
            "best_logit": float(best_lg.value),
            "surv_count": int(surv_cnt.value),
            "overflow": bool(ovf.value),
            "fallback_evaluated": int(fb_eval.value),
        }


def _f32_nonneg_floor_bf16(v: float) -> int:
    u = struct.unpack("<I", struct.pack("<f", v))[0]
    return (u >> 16) & 0x7FFF


def _f32_nonneg_ceil_bf16(v: float) -> int:
    u = struct.unpack("<I", struct.pack("<f", v))[0]
    return ((u + 0xFFFF) >> 16) & 0x7FFF


def reconstruct_row_py(arrays: PenumbraArrays, row: int) -> np.ndarray:
    """Independent pure-Python bit-exact decoder verifying C++ / GPU wire spec."""
    g = row // PENUMBRA_WAVE_SIZE
    lane = row % PENUMBRA_WAVE_SIZE
    n_blk = arrays.hidden_dim // PENUMBRA_BLOCK_SIZE
    n_chunks = arrays.n_chunks

    words = arrays.res_words
    ch_pos = int(arrays.row_off[row])
    clens = arrays.chunk_len[row]

    out = np.empty(arrays.hidden_dim, dtype=np.uint16)
    col = 0
    for ch in range(n_chunks):
        pos = ch_pos
        bb = 0
        ba = 0

        def refill32() -> None:
            nonlocal pos, bb, ba
            if ba < 32:
                bb |= int(words[pos]) << ba
                ba += 32
                pos += 1

        def read_bits(nb: int) -> int:
            nonlocal bb, ba
            v = bb & ((1 << nb) - 1)
            bb >>= nb
            ba -= nb
            return v

        def decode_trunc_bin(A: int) -> int:
            nonlocal bb, ba
            k = A.bit_length() - 1
            u = (2 << k) - A
            v = bb & ((1 << k) - 1)
            if v < u:
                bb >>= k
                ba -= k
                return v
            b = (bb >> k) & 1
            nb = k + 1
            bb >>= nb
            ba -= nb
            return ((v << 1) | b) - u

        b0 = ch * PENUMBRA_BLOCKS_PER_CHUNK
        b1 = min(n_blk, b0 + PENUMBRA_BLOCKS_PER_CHUNK)
        for b in range(b0, b1):
            sf = float(np.float32(arrays.q4_scale[g, b, lane]))
            sf_u32 = struct.unpack("<I", struct.pack("<f", sf))[0]
            sf_sign_bit = (sf_u32 >> 31) & 1
            sa = abs(sf)

            for c in range(4):
                pk = arrays.q4_nib[g, b, c, lane, :].view(np.uint8)
                for half in range(2):
                    for j in range(16):
                        nib = (int(pk[j]) & 0xF) if half == 0 else ((int(pk[j]) >> 4) & 0xF)
                        qi = nib - 8
                        refill32()
                        if qi == 0:
                            hi_u = _f32_nonneg_ceil_bf16(0.5 * sa)
                            lo = (bb & 0xFFFFFFFF) | (1 << PENUMBRA_ESC_UNARY)
                            q0 = (lo & -lo).bit_length() - 1
                            if q0 < PENUMBRA_ESC_UNARY:
                                bb >>= q0 + 1
                                ba -= q0 + 1
                                rs = read_bits(8)
                                rem7 = rs & 127
                                sgn = (rs >> 7) & 1
                                w_mag = (hi_u - ((q0 << 7) | rem7)) & 0x7FFF
                                w_u16 = (sgn << 15) | w_mag
                            else:
                                bb >>= PENUMBRA_ESC_UNARY
                                ba -= PENUMBRA_ESC_UNARY
                                w_u16 = read_bits(16)
                        else:
                            q_sgn = (1 if qi < 0 else 0) ^ sf_sign_bit
                            aq = -qi if qi < 0 else qi
                            if qi == 7 or qi == -8:
                                lo_u = _f32_nonneg_floor_bf16((aq - 0.5) * sa)
                                lo = (bb & 0xFFFFFFFF) | (1 << PENUMBRA_ESC_UNARY)
                                qt = (lo & -lo).bit_length() - 1
                                if qt < PENUMBRA_ESC_UNARY:
                                    bb >>= qt + 1
                                    ba -= qt + 1
                                    rem4 = read_bits(4)
                                    w_mag = (lo_u + ((qt << 4) | rem4)) & 0x7FFF
                                    w_u16 = (q_sgn << 15) | w_mag
                                else:
                                    bb >>= PENUMBRA_ESC_UNARY
                                    ba -= PENUMBRA_ESC_UNARY
                                    w_u16 = read_bits(16)
                            else:
                                lo_u = _f32_nonneg_floor_bf16((aq - 0.5) * sa)
                                hi_u = _f32_nonneg_ceil_bf16((aq + 0.5) * sa)
                                M = (hi_u - lo_u) + 1
                                sym = decode_trunc_bin(M + 1)
                                if sym < M:
                                    w_mag = (lo_u + sym) & 0x7FFF
                                    w_u16 = (q_sgn << 15) | w_mag
                                else:
                                    w_u16 = read_bits(16)
                        out[col] = w_u16
                        col += 1
        ch_pos += int(clens[ch])
    return out


def pack_safetensors_output_weight(
    model_dir: Path,
    out_path: Path | None = None,
    verify: bool = True,
    num_threads: int = 0,
    max_rows: int = 0,
) -> dict:
    """Pack output.weight directly from safetensors mmap with optional 0-bit-error verify."""
    idx_path = model_dir / "consolidated.safetensors.index.json"
    idx = json.loads(idx_path.read_text())["weight_map"]
    shard_path = model_dir / idx["output.weight"]
    with open(shard_path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
    meta = hdr["output.weight"]
    off0, _ = meta["data_offsets"]
    v_full, k_dim = int(meta["shape"][0]), int(meta["shape"][1])
    v_use = min(v_full, max_rows) if max_rows > 0 else v_full
    data_off = 8 + hlen + off0

    mm = np.memmap(shard_path, dtype=np.uint16, mode="r", offset=data_off, shape=(v_use, k_dim))
    try:
        t0 = time.monotonic()
        with PenumbraPacker() as pk:
            pk.pack_bf16(mm, num_threads=num_threads)
            t_pack = time.monotonic() - t0
            bit_errors = -1
            t_ver = 0.0
            if verify:
                tv0 = time.monotonic()
                bit_errors = pk.verify_all_rows(mm, num_threads=num_threads)
                t_ver = time.monotonic() - tv0
                if bit_errors != 0:
                    raise AssertionError(f"Penumbra bit-exact verify failed: {bit_errors} diffs!")
            if out_path is not None:
                pk.save(out_path)
            raw_bytes = v_use * k_dim * 2
            pa = pk.phase_a_bytes
            pb = pk.phase_b_bytes
            tot = pk.total_bytes
            return {
                "vocab_size": v_use,
                "hidden_dim": k_dim,
                "raw_bytes": raw_bytes,
                "phase_a_bytes": pa,
                "phase_b_bytes": pb,
                "total_bytes": tot,
                "phase_a_mib": pa / 1048576.0,
                "phase_b_mib": pb / 1048576.0,
                "total_mib": tot / 1048576.0,
                "total_gib": tot / 1073741824.0,
                "bits_per_weight": tot * 8.0 / (v_use * k_dim),
                "bit_errors": bit_errors,
                "pack_sec": t_pack,
                "pack_mb_s": (raw_bytes / 1e6) / max(t_pack, 1e-9),
                "verify_sec": t_ver,
                "verify_mb_s": (raw_bytes / 1e6) / max(t_ver, 1e-9) if verify else 0.0,
            }
    finally:
        del mm


def main() -> int:
    ap = argparse.ArgumentParser(description="Pack BF16 output.weight into bit-exact Penumbra format")
    ap.add_argument(
        "--model-dir",
        type=Path,
        default=Path(
            "/home/q/Downloads/NemoChonk-Nano-95B-A7B-MXFP4/NemoChonk.2026.Nano.95BA7B.MXFP4-MiSTRAL"
        ),
    )
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args()

    res = pack_safetensors_output_weight(
        args.model_dir,
        out_path=args.out,
        verify=not args.no_verify,
        num_threads=args.threads,
        max_rows=args.max_rows,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
