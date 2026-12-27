"""FD-isolated pure-NPU 72-sublayer prefill child for v7.nc16 (#1085).

Runs inside the isolated child process spawned by FdIsolatedNpuPrefill:
  - Strictly `/dev/accel/accel0` ONLY (`HIP_VISIBLE_DEVICES=""`,
    `ROCR_VISIBLE_DEVICES=""`, `kfd_fds == 0` verified before & after).
  - Streams all 44 NemoChonk blocks (72 sublayers) 1 block at a time from
    `v7.nc16` via `runtime/build/libnc16_v7_npu_repack.so` (16-thread C++
    SHK2_4W b128 / DWZ-48 / HUF_PAIR b128 / E8M0_SC8 decoder + bounded 6-slot
    overlapped MoE NPU runner -> peak child RSS < 1.2 GiB).
  - Supports arbitrary prompt lengths (non-power-of-2) via fixed pre-compiled
    AIE2P kernel buckets + exact C++ FP32 GDP/DSA tails (0 runtime JIT stalls!).
  - Supports warm prefix continuation (`start_pos > 0` with restored 32L FP32
    GDP + 8L DSA KV) AND captures an exact 128-token boundary `ckpt_pos` GDP
    snapshot when `total_len % 128 != 0` so turn 2+ hits the 0-ULP radix cache!
  - Writes bit-exact CRC-checked HandoffState into the inherited memfd, closes
    `/dev/accel/accel0`, and exits 0.
"""

from __future__ import annotations

import ctypes
import json
import os
import struct
import sys
import time
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

# Enforce strict FD isolation before any library import.
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

from .config import ModelConfig, REPO_ROOT, parse_layer_schedule
from .npu_prefill import (
    XDNA_ACCESS_READ,
    XDNA_ACCESS_WRITE,
    XDNA_HAL_SO,
    XdnaNpuPrefillDriver,
    _bf16_round_f32,
    _fp8_e4m3_pack_kv,
)
from .npu_prefill_bridge import (
    DSA_KV_BYTES_PER_TOK_PER_LAYER,
    GDP_CK_ELEMS,
    GDP_CQ_ELEMS,
    GDP_CV_ELEMS,
    GDP_LAYER_ELEMS,
    GDP_S_ELEMS,
    scan_device_fds,
    serialize_handoff,
)

V7_REPACK_SO = REPO_ROOT / "runtime" / "build" / "libnc16_v7_npu_repack.so"

# Request memfd binary framing:
#   magic[8]="NCPREQ01" | json_len(u32) | flags(u32) | json_meta | pad8 |
#   prompt_ids(i32[n_tokens]) | optional init_gdp_f32 | optional init_dsa_kv_fp8
REQ_MAGIC = b"NCPREQ01"
REQ_FLAG_HAS_INIT_STATE = 0x1


def pack_prefill_request(
    nc16_path: str | Path,
    prompt_ids: Sequence[int],
    start_pos: int = 0,
    ckpt_pos: int = 0,
    init_gdp_f32: Optional[np.ndarray] = None,
    init_dsa_kv_fp8: Optional[np.ndarray] = None,
) -> bytes:
    """Packs an FD-isolated NPU prefill request for NC16_PREFILL_REQ_FD."""
    ids_arr = np.ascontiguousarray(prompt_ids, dtype=np.int32)
    has_init = (
        int(start_pos) > 0
        and init_gdp_f32 is not None
        and init_dsa_kv_fp8 is not None
    )
    meta = {
        "nc16_path": str(nc16_path),
        "n_tokens": int(ids_arr.size),
        "start_pos": int(start_pos),
        "ckpt_pos": int(ckpt_pos),
        "init_kv_tokens": int(init_dsa_kv_fp8.shape[1]) if has_init else 0,
    }
    meta_b = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(meta_b) & 7)) & 7
    flags = REQ_FLAG_HAS_INIT_STATE if has_init else 0
    parts = [
        struct.pack("<8sII", REQ_MAGIC, len(meta_b), flags),
        meta_b,
        b"\x00" * pad,
        ids_arr.tobytes(),
    ]
    if has_init:
        parts.append(np.ascontiguousarray(init_gdp_f32, dtype=np.float32).tobytes())
        parts.append(np.ascontiguousarray(init_dsa_kv_fp8, dtype=np.uint8).tobytes())
    return b"".join(parts)


def unpack_prefill_request(raw: bytes) -> dict:
    """Unpacks a request buffer produced by pack_prefill_request."""
    magic, meta_len, flags = struct.unpack_from("<8sII", raw, 0)
    if magic != REQ_MAGIC:
        raise ValueError(f"bad prefill request magic: {magic!r}")
    meta = json.loads(raw[16 : 16 + meta_len].decode("utf-8"))
    off = 16 + ((meta_len + 7) & ~7)
    n_tok = int(meta["n_tokens"])
    ids = np.frombuffer(raw, dtype=np.int32, count=n_tok, offset=off).copy()
    off += n_tok * 4
    init_gdp = None
    init_kv = None
    if flags & REQ_FLAG_HAS_INIT_STATE:
        gdp_elems = 32 * GDP_LAYER_ELEMS
        init_gdp = np.frombuffer(raw, dtype=np.float32, count=gdp_elems, offset=off).copy()
        off += gdp_elems * 4
        n_ikv = int(meta.get("init_kv_tokens", 0))
        kv_bytes = 8 * n_ikv * DSA_KV_BYTES_PER_TOK_PER_LAYER
        init_kv = np.frombuffer(raw, dtype=np.uint8, count=kv_bytes, offset=off).reshape(
            8, n_ikv, DSA_KV_BYTES_PER_TOK_PER_LAYER
        ).copy()
    return {
        "nc16_path": meta["nc16_path"],
        "prompt_ids": ids,
        "start_pos": int(meta["start_pos"]),
        "ckpt_pos": int(meta.get("ckpt_pos", 0)),
        "init_gdp_f32": init_gdp,
        "init_dsa_kv_fp8": init_kv,
    }


class _MoeLayerStatsC(ctypes.Structure):
    _fields_ = [
        ("active_experts", ctypes.c_uint32),
        ("total_batches", ctypes.c_uint32),
        ("pass2_dispatches", ctypes.c_uint32),
        ("bytes_read", ctypes.c_uint64),
        ("io_repack_sec", ctypes.c_double),
        ("npu_exec_sec", ctypes.c_double),
        ("wall_sec", ctypes.c_double),
    ]


class V7NpuRepackLib:
    """Thin ctypes wrapper for runtime/build/libnc16_v7_npu_repack.so."""

    def __init__(self, nc16_path: str | Path, n_threads: int = 16) -> None:
        if not V7_REPACK_SO.is_file():
            raise FileNotFoundError(
                f"missing {V7_REPACK_SO}; build target nc16_v7_npu_repack first"
            )
        lib = ctypes.CDLL(str(V7_REPACK_SO))
        vp = ctypes.c_void_p
        f32_p = ctypes.POINTER(ctypes.c_float)
        i32_p = ctypes.POINTER(ctypes.c_int32)
        u32_p = ctypes.POINTER(ctypes.c_uint32)

        lib.nc16_v7_repack_open.argtypes = [ctypes.c_char_p, ctypes.c_int]
        lib.nc16_v7_repack_open.restype = vp
        lib.nc16_v7_repack_close.argtypes = [vp]
        lib.nc16_v7_repack_close.restype = None
        lib.nc16_v7_repack_last_error.argtypes = []
        lib.nc16_v7_repack_last_error.restype = ctypes.c_char_p
        lib.nc16_v7_read_embeddings_f32.argtypes = [vp, i32_p, ctypes.c_uint32, f32_p]
        lib.nc16_v7_read_embeddings_f32.restype = ctypes.c_int
        lib.nc16_v7_decode_dense_f32.argtypes = [
            vp, ctypes.c_char_p, f32_p, ctypes.c_size_t, u32_p, u32_p
        ]
        lib.nc16_v7_decode_dense_f32.restype = ctypes.c_int
        lib.nc16_v7_run_moe_layer_npu.argtypes = [
            vp, ctypes.c_uint32, i32_p, f32_p, ctypes.c_uint32, ctypes.c_uint32,
            f32_p, f32_p, ctypes.c_char_p, vp, vp, vp, ctypes.POINTER(_MoeLayerStatsC),
        ]
        lib.nc16_v7_run_moe_layer_npu.restype = ctypes.c_int
        lib.nc16_v7_gdp_recurrence_f32.argtypes = [
            vp, ctypes.c_uint32, i32_p, ctypes.c_uint32,
            f32_p, f32_p, f32_p, f32_p, f32_p, f32_p,
            f32_p, f32_p, f32_p, f32_p, f32_p, f32_p,
            f32_p, f32_p, f32_p, f32_p,
            ctypes.c_uint32, f32_p, f32_p, f32_p, f32_p, f32_p,
        ]
        lib.nc16_v7_gdp_recurrence_f32.restype = ctypes.c_int
        lib.nc16_v7_dsa_causal_f32.argtypes = [
            vp, f32_p, f32_p, f32_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, f32_p,
        ]
        lib.nc16_v7_dsa_causal_f32.restype = ctypes.c_int

        self.lib = lib
        self.ctx = lib.nc16_v7_repack_open(str(nc16_path).encode(), int(n_threads))
        if not self.ctx:
            raise RuntimeError(
                f"nc16_v7_repack_open failed: {lib.nc16_v7_repack_last_error().decode()}"
            )

    def close(self) -> None:
        if getattr(self, "ctx", None):
            self.lib.nc16_v7_repack_close(self.ctx)
            self.ctx = None

    def read_embeddings_f32(self, token_ids: np.ndarray) -> np.ndarray:
        ids = np.ascontiguousarray(token_ids, dtype=np.int32)
        out = np.empty((ids.size, 3072), dtype=np.float32)
        rc = self.lib.nc16_v7_read_embeddings_f32(
            self.ctx,
            ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ids.size,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if rc != 0:
            raise RuntimeError(f"read_embeddings_f32 rc={rc}")
        return out

    def dense_f32(self, name: str, max_elems: int = 12288 * 3072) -> np.ndarray:
        buf = np.empty(max_elems, dtype=np.float32)
        on, ok = ctypes.c_uint32(0), ctypes.c_uint32(0)
        rc = self.lib.nc16_v7_decode_dense_f32(
            self.ctx,
            name.encode(),
            buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            max_elems,
            ctypes.byref(on),
            ctypes.byref(ok),
        )
        if rc != 0:
            err = self.lib.nc16_v7_repack_last_error().decode()
            raise RuntimeError(f"decode_dense_f32({name}) rc={rc}: {err}")
        n, k = int(on.value), int(ok.value)
        if k == 1:
            return buf[:n].copy()
        return buf[: n * k].reshape(n, k).copy()

    def run_moe_layer_npu(
        self,
        moe_idx: int,
        top_ids: np.ndarray,
        top_w: np.ndarray,
        h_lat: np.ndarray,
        xdna_ctx: int,
        kh_w1: int,
        kh_w2: int,
    ) -> Tuple[np.ndarray, _MoeLayerStatsC]:
        ids_i32 = np.ascontiguousarray(top_ids, dtype=np.int32)
        w_f32 = np.ascontiguousarray(top_w, dtype=np.float32)
        h_f32 = np.ascontiguousarray(h_lat, dtype=np.float32)
        n_tok, topk = ids_i32.shape
        out = np.empty((n_tok, 768), dtype=np.float32)
        st = _MoeLayerStatsC()
        rc = self.lib.nc16_v7_run_moe_layer_npu(
            self.ctx,
            int(moe_idx),
            ids_i32.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            w_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(n_tok),
            int(topk),
            h_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            str(XDNA_HAL_SO).encode(),
            ctypes.c_void_p(xdna_ctx),
            ctypes.c_void_p(kh_w1),
            ctypes.c_void_p(kh_w2),
            ctypes.byref(st),
        )
        if rc != 0:
            err = self.lib.nc16_v7_repack_last_error().decode()
            raise RuntimeError(f"run_moe_layer_npu(moe={moe_idx}) rc={rc}: {err}")
        return out, st

    def gdp_recurrence_f32(
        self,
        head_ids: np.ndarray,
        v_raw: np.ndarray,
        k_raw: np.ndarray,
        q_raw: np.ndarray,
        gate: np.ndarray,
        beta_in: np.ndarray,
        decay_in: np.ndarray,
        cw_v: np.ndarray,
        cw_k: np.ndarray,
        cw_q: np.ndarray,
        a_log: np.ndarray,
        dt_bias: np.ndarray,
        o_norm: np.ndarray,
        S: np.ndarray,
        cv: np.ndarray,
        ck: np.ndarray,
        cq: np.ndarray,
        ckpt_after_step: int = 0,
    ) -> Tuple[np.ndarray, Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]]:
        n_tok = int(v_raw.shape[0])
        hids = np.ascontiguousarray(head_ids, dtype=np.int32)
        nh = int(hids.size)
        f32p = ctypes.POINTER(ctypes.c_float)
        a_vr = np.ascontiguousarray(v_raw, dtype=np.float32)
        a_kr = np.ascontiguousarray(k_raw, dtype=np.float32)
        a_qr = np.ascontiguousarray(q_raw, dtype=np.float32)
        a_gt = np.ascontiguousarray(gate, dtype=np.float32)
        a_bt = np.ascontiguousarray(beta_in, dtype=np.float32)
        a_dc = np.ascontiguousarray(decay_in, dtype=np.float32)
        a_cwv = np.ascontiguousarray(cw_v, dtype=np.float32)
        a_cwk = np.ascontiguousarray(cw_k, dtype=np.float32)
        a_cwq = np.ascontiguousarray(cw_q, dtype=np.float32)
        a_al = np.ascontiguousarray(a_log, dtype=np.float32)
        a_dt = np.ascontiguousarray(dt_bias, dtype=np.float32)
        a_on = np.ascontiguousarray(o_norm, dtype=np.float32)
        y_out = np.empty((n_tok, nh, 64), dtype=np.float32)

        do_ckpt = 0 < int(ckpt_after_step) <= n_tok
        cS = np.empty_like(S) if do_ckpt else None
        ccv = np.empty_like(cv) if do_ckpt else None
        cck = np.empty_like(ck) if do_ckpt else None
        ccq = np.empty_like(cq) if do_ckpt else None

        rc = self.lib.nc16_v7_gdp_recurrence_f32(
            self.ctx,
            n_tok,
            hids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            nh,
            a_vr.ctypes.data_as(f32p),
            a_kr.ctypes.data_as(f32p),
            a_qr.ctypes.data_as(f32p),
            a_gt.ctypes.data_as(f32p),
            a_bt.ctypes.data_as(f32p),
            a_dc.ctypes.data_as(f32p),
            a_cwv.ctypes.data_as(f32p),
            a_cwk.ctypes.data_as(f32p),
            a_cwq.ctypes.data_as(f32p),
            a_al.ctypes.data_as(f32p),
            a_dt.ctypes.data_as(f32p),
            a_on.ctypes.data_as(f32p),
            S.ctypes.data_as(f32p),
            cv.ctypes.data_as(f32p),
            ck.ctypes.data_as(f32p),
            cq.ctypes.data_as(f32p),
            int(ckpt_after_step) if do_ckpt else 0,
            cS.ctypes.data_as(f32p) if do_ckpt else ctypes.cast(0, f32p),
            ccv.ctypes.data_as(f32p) if do_ckpt else ctypes.cast(0, f32p),
            cck.ctypes.data_as(f32p) if do_ckpt else ctypes.cast(0, f32p),
            ccq.ctypes.data_as(f32p) if do_ckpt else ctypes.cast(0, f32p),
            y_out.ctypes.data_as(f32p),
        )
        if rc != 0:
            raise RuntimeError(f"gdp_recurrence_f32 rc={rc}")
        return y_out, ((cS, ccv, cck, ccq) if do_ckpt else None)

    def dsa_causal_f32(
        self, Q: np.ndarray, K_all: np.ndarray, V_all: np.ndarray, n_past: int, max_window: int = 2048
    ) -> np.ndarray:
        f32p = ctypes.POINTER(ctypes.c_float)
        q_a = np.ascontiguousarray(Q, dtype=np.float32)
        k_a = np.ascontiguousarray(K_all, dtype=np.float32)
        v_a = np.ascontiguousarray(V_all, dtype=np.float32)
        n_q = int(q_a.shape[0])
        out = np.empty((n_q, 16, 256), dtype=np.float32)
        rc = self.lib.nc16_v7_dsa_causal_f32(
            self.ctx,
            q_a.ctypes.data_as(f32p),
            k_a.ctypes.data_as(f32p),
            v_a.ctypes.data_as(f32p),
            n_q,
            int(n_past),
            int(max_window),
            out.ctypes.data_as(f32p),
        )
        if rc != 0:
            raise RuntimeError(f"dsa_causal_f32 rc={rc}")
        return out


def _e4m3_lut_f32() -> np.ndarray:
    b = np.arange(256, dtype=np.uint32)
    sign = np.where((b & 0x80) != 0, -1.0, 1.0)
    exp = ((b >> 3) & 0xF).astype(np.int32)
    mant = (b & 0x7).astype(np.float64)
    val = np.where(
        exp == 0,
        sign * (mant / 512.0),
        sign * (1.0 + mant / 8.0) * np.ldexp(1.0, exp - 7),
    )
    val[0x7F] = 0.0
    val[0xFF] = 0.0
    return val.astype(np.float32)


def _unpack_gdp_flat(flat: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_g = 32
    S = np.empty((n_g, 24, 128, 64), dtype=np.float32)
    cv = np.empty((n_g, 24, 3, 64, 3), dtype=np.float32)
    ck = np.empty((n_g, 24, 3, 128, 3), dtype=np.float32)
    cq = np.empty((n_g, 24, 128, 3), dtype=np.float32)
    pos = 0
    for g in range(n_g):
        S[g] = flat[pos : pos + GDP_S_ELEMS].reshape(24, 128, 64)
        pos += GDP_S_ELEMS
        cv[g] = flat[pos : pos + GDP_CV_ELEMS].reshape(24, 3, 64, 3)
        pos += GDP_CV_ELEMS
        ck[g] = flat[pos : pos + GDP_CK_ELEMS].reshape(24, 3, 128, 3)
        pos += GDP_CK_ELEMS
        cq[g] = flat[pos : pos + GDP_CQ_ELEMS].reshape(24, 128, 3)
        pos += GDP_CQ_ELEMS
    return S, cv, ck, cq


def _pack_gdp_flat(S: np.ndarray, cv: np.ndarray, ck: np.ndarray, cq: np.ndarray) -> np.ndarray:
    chunks = []
    for g in range(32):
        chunks.append(np.ascontiguousarray(S[g], dtype=np.float32).ravel())
        chunks.append(np.ascontiguousarray(cv[g], dtype=np.float32).ravel())
        chunks.append(np.ascontiguousarray(ck[g], dtype=np.float32).ravel())
        chunks.append(np.ascontiguousarray(cq[g], dtype=np.float32).ravel())
    return np.concatenate(chunks)


def _run_aux_chunked_hc_read_rmsnorm(
    drv: XdnaNpuPrefillDriver, streams: np.ndarray, read_l: np.ndarray, norm_w: np.ndarray
) -> np.ndarray:
    """Runs NPU HC-Read + RMSNorm in fixed 512-token chunks (zero runtime JIT!)."""
    L = streams.shape[0]
    if L <= 512:
        return drv.npu_aux_hc_read_rmsnorm(streams, read_l, norm_w)
    out = np.empty((L, streams.shape[2]), dtype=np.float32)
    for s0 in range(0, L, 512):
        s1 = min(L, s0 + 512)
        out[s0:s1] = drv.npu_aux_hc_read_rmsnorm(streams[s0:s1], read_l, norm_w)
    return out


def _run_aux_chunked_hc_write(
    drv: XdnaNpuPrefillDriver, streams: np.ndarray, upd: np.ndarray, write_l: np.ndarray, ret_l: np.ndarray
) -> np.ndarray:
    L = streams.shape[0]
    if L <= 512:
        return drv.npu_aux_hc_write(streams, upd, write_l, ret_l)
    out = np.empty_like(streams)
    for s0 in range(0, L, 512):
        s1 = min(L, s0 + 512)
        out[s0:s1] = drv.npu_aux_hc_write(streams[s0:s1], upd[s0:s1], write_l, ret_l)
    return out


def _run_aux_chunked_hc_write_read_rmsnorm(
    drv: XdnaNpuPrefillDriver,
    streams: np.ndarray,
    upd: np.ndarray,
    write_l: np.ndarray,
    ret_l: np.ndarray,
    read_l: np.ndarray,
    norm_w: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    L = streams.shape[0]
    if L <= 512:
        return drv.npu_aux_hc_write_read_rmsnorm(streams, upd, write_l, ret_l, read_l, norm_w)
    st_out = np.empty_like(streams)
    xn_out = np.empty((L, streams.shape[2]), dtype=np.float32)
    for s0 in range(0, L, 512):
        s1 = min(L, s0 + 512)
        st_out[s0:s1], xn_out[s0:s1] = drv.npu_aux_hc_write_read_rmsnorm(
            streams[s0:s1], upd[s0:s1], write_l, ret_l, read_l, norm_w
        )
    return st_out, xn_out


def _run_aux_chunked_router_top10(
    drv: XdnaNpuPrefillDriver, r_logits: np.ndarray, biases: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    L = r_logits.shape[0]
    if L <= 512:
        return drv.npu_aux_router_top10(r_logits, biases)
    ids = np.empty((L, 10), dtype=np.int32)
    wts = np.empty((L, 10), dtype=np.float32)
    for s0 in range(0, L, 512):
        s1 = min(L, s0 + 512)
        ids[s0:s1], wts[s0:s1] = drv.npu_aux_router_top10(r_logits[s0:s1], biases)
    return ids, wts


def run_v7_pure_npu_prefill(
    nc16_path: str | Path,
    prompt_ids: np.ndarray,
    start_pos: int = 0,
    ckpt_pos: int = 0,
    init_gdp_f32: Optional[np.ndarray] = None,
    init_dsa_kv_fp8: Optional[np.ndarray] = None,
    n_threads: int = 16,
) -> dict:
    """Runs real 72-sublayer pure-NPU prefill on v7.nc16 (/dev/accel/accel0 only)."""
    assert len(scan_device_fds()["kfd"]) == 0, "FORBIDDEN /dev/kfd open in NPU child!"

    import gen_dsa_prefill as gd
    import gen_gdp_prefill as gg
    import gen_moe_prefill as gm

    cfg = ModelConfig()
    schedule = parse_layer_schedule()
    total_len = int(prompt_ids.size)
    computed = total_len - int(start_pos)
    assert computed > 0, f"computed={computed} must be > 0"

    # Relative checkpoint step inside [start_pos, total_len)
    want_ckpt = int(ckpt_pos) > int(start_pos) and int(ckpt_pos) < total_len
    ckpt_rel = (int(ckpt_pos) - int(start_pos)) if want_ckpt else 0

    repack = V7NpuRepackLib(nc16_path, n_threads=n_threads)
    drv = XdnaNpuPrefillDriver(
        device_uri="xdna://0?columns=8",
        max_rss_gib=12.0,
        require_gpu_idle=False,
    )

    try:
        hal = drv._ensure_hal()
        st_before = hal.stats()
        elf_w1 = drv.kernel_cache.get_static_elf("nc16_npu_moe_2pass")
        elf_w2 = drv.kernel_cache.get_static_elf("nc16_npu_moe_prefill")
        kh_w1 = hal.load_kernel(elf_w1, "nc16_moe_w1_act_pack_2pass_32core")
        kh_w2 = hal.load_kernel(elf_w2, "nc16_moe_w2_sparse_32core")
        xdna_ctx_ptr = hal._handle if isinstance(hal._handle, int) else int(hal._handle.value)

        # Prepare GDP state buffers (warm init or zero)
        if init_gdp_f32 is not None and start_pos > 0:
            gdp_S, gdp_cv, gdp_ck, gdp_cq = _unpack_gdp_flat(init_gdp_f32)
        else:
            gdp_S = np.zeros((32, 24, 128, 64), dtype=np.float32)
            gdp_cv = np.zeros((32, 24, 3, 64, 3), dtype=np.float32)
            gdp_ck = np.zeros((32, 24, 3, 128, 3), dtype=np.float32)
            gdp_cq = np.zeros((32, 24, 128, 3), dtype=np.float32)

        if want_ckpt:
            ckpt_S = np.zeros_like(gdp_S)
            ckpt_cv = np.zeros_like(gdp_cv)
            ckpt_ck = np.zeros_like(gdp_ck)
            ckpt_cq = np.zeros_like(gdp_cq)
        else:
            ckpt_S = ckpt_cv = ckpt_ck = ckpt_cq = None

        # Prepare past DSA KV (for warm continuation) and output FP8 DSA KV for [start_pos : total_len]
        past_dsa_k: Optional[np.ndarray] = None
        past_dsa_v: Optional[np.ndarray] = None
        if init_dsa_kv_fp8 is not None and start_pos > 0:
            lut = _e4m3_lut_f32()
            n_past_kv = int(init_dsa_kv_fp8.shape[1])
            past_dsa_k = lut[init_dsa_kv_fp8[:, :, :256]]
            past_dsa_v = lut[init_dsa_kv_fp8[:, :, 256:]]
        new_dsa_kv_fp8 = np.empty((8, computed, DSA_KV_BYTES_PER_TOK_PER_LAYER), dtype=np.uint8)

        # Read embeddings for prompt_ids[start_pos:]
        emb = _bf16_round_f32(repack.read_embeddings_f32(prompt_ids[start_pos:]))
        streams = np.stack([emb, emb, emb], axis=1)  # [computed, 3, 3072]

        all_heads_i32 = np.arange(24, dtype=np.int32)
        moe_dispatches_cpp = 0

        def _run_gdp_layer(x_norm: np.ndarray, sub_idx: int, gdp_idx: int) -> np.ndarray:
            p = f"layers.{sub_idx}.attention."
            w_in = np.concatenate(
                [
                    repack.dense_f32(p + "wo_gate.weight"),
                    repack.dense_f32(p + "wv.weight"),
                    repack.dense_f32(p + "wk.weight"),
                    repack.dense_f32(p + "wq.weight"),
                    repack.dense_f32(p + "w_beta.weight"),
                    repack.dense_f32(p + "w_decay.weight"),
                ],
                axis=0,
            )
            proj = drv.npu_dense_linear(x_norm, w_in)
            del w_in

            L = x_norm.shape[0]
            gate = proj[:, :1536].reshape(L, 24, 64)
            v_raw = proj[:, 1536 : 1536 + 4608].reshape(L, 24, 192)
            k_raw = proj[:, 1536 + 4608 : 1536 + 4608 + 9216].reshape(L, 24, 384)
            q_raw = proj[:, 1536 + 4608 + 9216 : 1536 + 16896].reshape(L, 24, 128)
            beta_in = proj[:, 1536 + 16896 : 1536 + 16896 + 72].reshape(L, 24, 3)
            decay_in = proj[:, 1536 + 16896 + 72 : 1536 + 16896 + 96].reshape(L, 24)

            cw_v = repack.dense_f32(p + "v_conv1d.weight").reshape(24, 3, 64, 4)
            cw_k = repack.dense_f32(p + "k_conv1d.weight").reshape(24, 3, 128, 4)
            cw_q = repack.dense_f32(p + "q_conv1d.weight").reshape(24, 128, 4)
            a_log = repack.dense_f32(p + "decay.A_log")
            dt_bias = repack.dense_f32(p + "decay.dt_bias")
            o_norm = repack.dense_f32(p + "o_norm.weight").reshape(24, 64)

            # Cold NPU path uses pre-compiled fixed buckets (512 or 2048) to avoid
            # any runtime loom-compile JIT; C++ AVX-512 exact FP32 handles bad_heads,
            # warm continuations, odd tails, and exact ckpt_rel snapshots!
            L_npu = 0
            if start_pos == 0:
                if L >= 2048 and (not want_ckpt or ckpt_rel >= 2048):
                    L_npu = 2048
                elif L >= 512 and (not want_ckpt or ckpt_rel >= 512):
                    L_npu = 512

            if L_npu > 0:
                elf = drv.kernel_cache.get_gdp_elf(L_npu)
                kh = hal.load_kernel(elf, "nc16_gdp_fused_24core")
                dec_sub = decay_in[:L_npu].astype(np.float64)
                sp_arg = dec_sub + dt_bias.astype(np.float64)[None, :]
                sp_val = np.where(
                    sp_arg > 20.0, sp_arg, np.log1p(np.exp(np.clip(sp_arg, -60.0, 20.0)))
                )
                y_dec_exact = np.exp(a_log.astype(np.float64))[None, :] * sp_val
                max_chunk_g = (
                    y_dec_exact.reshape(L_npu // gg.GDP_CHUNK, gg.GDP_CHUNK, 24)
                    .sum(axis=1)
                    .max(axis=0)
                )
                bad_heads = np.flatnonzero(max_chunk_g > 6.0).astype(np.int32)

                dec_for_npu = decay_in[:L_npu].astype(np.float32).copy()
                a_log_for_npu = a_log.astype(np.float32).copy()
                dt_bias_for_npu = dt_bias.astype(np.float32).copy()
                if bad_heads.size > 0:
                    dec_for_npu[:, bad_heads] = 0.0
                    a_log_for_npu[bad_heads] = -10.0
                    dt_bias_for_npu[bad_heads] = 0.0

                raw_u8 = gg.pack_gdp_fused_inputs(
                    v_raw[:L_npu], k_raw[:L_npu], q_raw[:L_npu],
                    gate[:L_npu], beta_in[:L_npu], dec_for_npu,
                    cw_v.reshape(24, 192, 4), cw_k.reshape(24, 384, 4), cw_q.reshape(24, 128, 4),
                    a_log_for_npu, dt_bias_for_npu, o_norm,
                )
                out_pkts_per_head = (
                    L_npu // (gg.GDP_CHUNK * gg.OUT_CHUNKS_PER_PKT)
                ) + gg.S_OUT_PKTS
                ys_bytes = gg.GDP_HEADS * out_pkts_per_head * gg.OUT_PKT_BYTES
                raw_buf = hal.get_scratch_buffer("gdp_raw", len(raw_u8))
                ys_buf = hal.get_scratch_buffer("gdp_ys", ys_bytes)
                raw_buf.write_bytes(raw_u8)
                hal.dispatch_sync(
                    kh, [raw_buf, ys_buf],
                    access_flags=[XDNA_ACCESS_READ, XDNA_ACCESS_WRITE],
                    lengths=[len(raw_u8), ys_bytes],
                )
                y_npu, S_cur = gg.unpack_gdp_fused_outputs(ys_buf.u8(0, ys_bytes), L_npu)
                cv_cur = np.zeros((24, 3, 64, 3), dtype=np.float32)
                ck_cur = np.zeros((24, 3, 128, 3), dtype=np.float32)
                cq_cur = np.zeros((24, 128, 3), dtype=np.float32)
                for k_i in range(3):
                    src_t = L_npu - 3 + k_i
                    cv_cur[:, :, :, k_i] = _bf16_round_f32(v_raw[src_t].reshape(24, 3, 64))
                    ck_cur[:, :, :, k_i] = _bf16_round_f32(k_raw[src_t].reshape(24, 3, 128))
                    cq_cur[:, :, k_i] = _bf16_round_f32(q_raw[src_t])

                if bad_heads.size > 0:
                    nb = int(bad_heads.size)
                    Sb = np.zeros((nb, 128, 64), dtype=np.float32)
                    cvb = np.zeros((nb, 3, 64, 3), dtype=np.float32)
                    ckb = np.zeros((nb, 3, 128, 3), dtype=np.float32)
                    cqb = np.zeros((nb, 128, 3), dtype=np.float32)
                    yb, _ = repack.gdp_recurrence_f32(
                        bad_heads, v_raw[:L_npu], k_raw[:L_npu], q_raw[:L_npu],
                        gate[:L_npu], beta_in[:L_npu], decay_in[:L_npu],
                        cw_v, cw_k, cw_q, a_log, dt_bias, o_norm,
                        Sb, cvb, ckb, cqb, ckpt_after_step=0,
                    )
                    y_npu[:, bad_heads, :] = yb
                    S_cur[bad_heads] = Sb
                    cv_cur[bad_heads] = cvb
                    ck_cur[bad_heads] = ckb
                    cq_cur[bad_heads] = cqb

                if want_ckpt and ckpt_rel == L_npu:
                    ckpt_S[gdp_idx] = S_cur
                    ckpt_cv[gdp_idx] = cv_cur
                    ckpt_ck[gdp_idx] = ck_cur
                    ckpt_cq[gdp_idx] = cq_cur

                if L_npu < L:
                    tail_ckpt = (ckpt_rel - L_npu) if (want_ckpt and ckpt_rel > L_npu) else 0
                    y_tail, c_res = repack.gdp_recurrence_f32(
                        all_heads_i32, v_raw[L_npu:], k_raw[L_npu:], q_raw[L_npu:],
                        gate[L_npu:], beta_in[L_npu:], decay_in[L_npu:],
                        cw_v, cw_k, cw_q, a_log, dt_bias, o_norm,
                        S_cur, cv_cur, ck_cur, cq_cur, ckpt_after_step=tail_ckpt,
                    )
                    if c_res is not None:
                        ckpt_S[gdp_idx], ckpt_cv[gdp_idx], ckpt_ck[gdp_idx], ckpt_cq[gdp_idx] = c_res
                    y_gdp = np.concatenate([y_npu, y_tail], axis=0)
                else:
                    y_gdp = y_npu
                gdp_S[gdp_idx] = S_cur
                gdp_cv[gdp_idx] = cv_cur
                gdp_ck[gdp_idx] = ck_cur
                gdp_cq[gdp_idx] = cq_cur
            else:
                S_cur = np.ascontiguousarray(gdp_S[gdp_idx], dtype=np.float32)
                cv_cur = np.ascontiguousarray(gdp_cv[gdp_idx], dtype=np.float32)
                ck_cur = np.ascontiguousarray(gdp_ck[gdp_idx], dtype=np.float32)
                cq_cur = np.ascontiguousarray(gdp_cq[gdp_idx], dtype=np.float32)
                y_gdp, c_res = repack.gdp_recurrence_f32(
                    all_heads_i32, v_raw, k_raw, q_raw, gate, beta_in, decay_in,
                    cw_v, cw_k, cw_q, a_log, dt_bias, o_norm,
                    S_cur, cv_cur, ck_cur, cq_cur,
                    ckpt_after_step=(ckpt_rel if want_ckpt else 0),
                )
                gdp_S[gdp_idx] = S_cur
                gdp_cv[gdp_idx] = cv_cur
                gdp_ck[gdp_idx] = ck_cur
                gdp_cq[gdp_idx] = cq_cur
                if c_res is not None:
                    ckpt_S[gdp_idx], ckpt_cv[gdp_idx], ckpt_ck[gdp_idx], ckpt_cq[gdp_idx] = c_res

            del proj
            w_wo = repack.dense_f32(p + "wo.weight")
            upd = drv.npu_dense_linear(y_gdp.reshape(L, 1536), w_wo)
            del w_wo
            return upd

        def _run_dsa_layer(x_norm: np.ndarray, sub_idx: int, dsa_idx: int) -> np.ndarray:
            p = f"layers.{sub_idx}.attention."
            w_qkv = np.concatenate(
                [
                    repack.dense_f32(p + "wq.weight"),
                    repack.dense_f32(p + "wk.weight"),
                    repack.dense_f32(p + "wv.weight"),
                ],
                axis=0,
            )
            qkv = drv.npu_dense_linear(x_norm, w_qkv)
            del w_qkv

            L = x_norm.shape[0]
            Q = qkv[:, :4096].reshape(L, 16, 256)
            K_new = _bf16_round_f32(qkv[:, 4096 : 4096 + 256])
            V_new = _bf16_round_f32(qkv[:, 4096 + 256 : 4096 + 512])
            del qkv

            # Pack K_new, V_new into OCP FP8 E4M3FN for handoff (vectorized)
            for tp in range(L):
                new_dsa_kv_fp8[dsa_idx, tp] = _fp8_e4m3_pack_kv(K_new[tp], V_new[tp])

            if start_pos == 0:
                # Cold causal DSA: run up to 2048 on NPU using fixed pre-compiled
                # causal buckets (512 or 2048), and exact C++ causal sliding-2048
                # for any tail > 2048 (matching GPU DecodeContext::DispatchDsaMixer!).
                n_npu_tok = min(L, 2048)
                L_pad = 512 if n_npu_tok <= 512 else 2048
                elf = drv.kernel_cache.get_dsa_elf(attn_seq_len=L_pad, causal=True)
                kh = hal.load_kernel(elf, "nc16_dsa_attn_32core")
                q_u8 = gd.pack_dsa_q(drv._pad_seq(Q[:n_npu_tok], L_pad))
                kv_u8 = gd.pack_dsa_kv_stream(
                    drv._pad_seq(K_new[:n_npu_tok], L_pad),
                    drv._pad_seq(V_new[:n_npu_tok], L_pad),
                    n_q_batches=L_pad // gd.DSA_Q_BATCH,
                    causal=True,
                )
                o_bytes = L_pad * gd.O_TILE_BYTES
                q_buf = hal.get_scratch_buffer("dsa_q", len(q_u8))
                kv_buf = hal.get_scratch_buffer("dsa_kv", len(kv_u8))
                o_buf = hal.get_scratch_buffer("dsa_o", o_bytes)
                q_buf.write_bytes(q_u8)
                kv_buf.write_bytes(kv_u8)
                hal.dispatch_sync(
                    kh, [q_buf, kv_buf, o_buf],
                    access_flags=[XDNA_ACCESS_READ, XDNA_ACCESS_READ, XDNA_ACCESS_WRITE],
                    lengths=[len(q_u8), len(kv_u8), o_bytes],
                )
                O_npu = gd.unpack_dsa_o(o_buf.u8(0, o_bytes), L_pad)[:n_npu_tok]
                if L > n_npu_tok:
                    O_tail = repack.dsa_causal_f32(
                        Q[n_npu_tok:], K_new, V_new, n_past=n_npu_tok, max_window=2048
                    )
                    O_attn = np.concatenate([O_npu, O_tail], axis=0)
                else:
                    O_attn = O_npu
            else:
                pk = past_dsa_k[dsa_idx]
                pv = past_dsa_v[dsa_idx]
                K_all = np.concatenate([pk, K_new], axis=0)
                V_all = np.concatenate([pv, V_new], axis=0)
                O_attn = repack.dsa_causal_f32(
                    Q, K_all, V_all, n_past=int(pk.shape[0]), max_window=2048
                )

            w_wo = repack.dense_f32(p + "wo.weight")
            upd = drv.npu_dense_linear(O_attn.reshape(L, 4096), w_wo)
            del w_wo
            return upd

        # Stream all 44 blocks (72 sublayers) 1 block at a time!
        for spec in schedule:
            p = f"layers.{spec.sub_idx}."
            if spec.ltype == "mlp":
                read_l = repack.dense_f32(p + "ffn_connection.reader.read_logit")
                write_l = repack.dense_f32(p + "ffn_connection.writer.write_logit")
                ret_l = repack.dense_f32(p + "ffn_connection.writer.discount.retention_logit")
                norm_w = repack.dense_f32(p + "ffn_norm.weight")
                x_norm = _run_aux_chunked_hc_read_rmsnorm(drv, streams, read_l, norm_w)
                w1 = repack.dense_f32(p + "ffn.ffn.w1.weight")
                z = drv.npu_dense_linear(x_norm, w1)
                del w1
                a = gm.clamped_relu2_np(z, clamp=cfg.clamp_relu2)
                del z
                w2 = repack.dense_f32(p + "ffn.ffn.w2.weight")
                upd = drv.npu_dense_linear(a, w2)
                del w2, a
                streams = _run_aux_chunked_hc_write(drv, streams, upd, write_l, ret_l)

            elif spec.ltype == "linear_attention":
                read_l = repack.dense_f32(p + "attention_connection.reader.read_logit")
                write_l = repack.dense_f32(p + "attention_connection.writer.write_logit")
                ret_l = repack.dense_f32(p + "attention_connection.writer.discount.retention_logit")
                norm_w = repack.dense_f32(p + "attention_norm.weight")
                x_norm = _run_aux_chunked_hc_read_rmsnorm(drv, streams, read_l, norm_w)
                upd = _run_gdp_layer(x_norm, spec.sub_idx, spec.gdp_idx)
                streams = _run_aux_chunked_hc_write(drv, streams, upd, write_l, ret_l)

            else:
                assert spec.ltype in ("shortcut_moe_gdp", "shortcut_moe_attn")
                sc_read = repack.dense_f32(p + "shortcut_moe_reader.read_logit")
                sc_norm = repack.dense_f32(p + "shortcut_moe_pre_norm.weight")
                routed_in = _run_aux_chunked_hc_read_rmsnorm(drv, streams, sc_read, sc_norm)

                gate_w = repack.dense_f32(p + "gate.weight")
                r_biases = repack.dense_f32(p + "router_biases")
                r_logits = routed_in.astype(np.float32) @ gate_w.astype(np.float32).T
                del gate_w

                down_w = repack.dense_f32(p + "routed_expert_down_proj.weight")
                h_lat = _bf16_round_f32(drv.npu_dense_linear(routed_in, down_w))
                del down_w, routed_in

                top_ids, top_w = _run_aux_chunked_router_top10(drv, r_logits, r_biases)
                del r_logits, r_biases

                # Overlapped C++ v7 decode/repack + /dev/accel/accel0 2-pass zero-drop MoE!
                routed_sum, moe_st = repack.run_moe_layer_npu(
                    spec.moe_idx, top_ids, top_w, h_lat, xdna_ctx_ptr, kh_w1, kh_w2
                )
                moe_dispatches_cpp += int(moe_st.total_batches * 2 + moe_st.pass2_dispatches)
                del h_lat, top_ids, top_w

                lat_norm = repack.dense_f32(p + "routed_expert_norm.weight")
                r_normed = _bf16_round_f32(
                    routed_sum
                    * (1.0 / np.sqrt(np.mean(routed_sum * routed_sum, axis=-1, keepdims=True) + cfg.rms_eps))
                    * lat_norm
                )
                del routed_sum, lat_norm
                up_w = repack.dense_f32(p + "routed_expert_up_proj.weight")
                routed_out = drv.npu_dense_linear(r_normed, up_w)
                del up_w, r_normed

                # Mixer (GDP or DSA) on pre-MoE streams
                m_read = repack.dense_f32(p + "attention_connection.reader.read_logit")
                m_write = repack.dense_f32(p + "attention_connection.writer.write_logit")
                m_ret = repack.dense_f32(p + "attention_connection.writer.discount.retention_logit")
                attn_norm = repack.dense_f32(p + "attention_norm.weight")
                mixer_in = _run_aux_chunked_hc_read_rmsnorm(drv, streams, m_read, attn_norm)
                if spec.ltype == "shortcut_moe_gdp":
                    m_upd = _run_gdp_layer(mixer_in, spec.sub_idx, spec.gdp_idx)
                else:
                    m_upd = _run_dsa_layer(mixer_in, spec.sub_idx, spec.dsa_idx)
                del mixer_in

                # Fused mixer write + shared expert read + RMSNorm
                f_read = repack.dense_f32(p + "ffn_connection.reader.read_logit")
                f_write = repack.dense_f32(p + "ffn_connection.writer.write_logit")
                f_ret = repack.dense_f32(p + "ffn_connection.writer.discount.retention_logit")
                ffn_norm = repack.dense_f32(p + "ffn_norm.weight")
                streams, shared_in = _run_aux_chunked_hc_write_read_rmsnorm(
                    drv, streams, m_upd, m_write, m_ret, f_read, ffn_norm
                )
                del m_upd

                sh_w1 = repack.dense_f32(p + "shared_experts.w1.weight")
                zsh = drv.npu_dense_linear(shared_in, sh_w1)
                del sh_w1, shared_in
                ash = gm.clamped_relu2_np(zsh, clamp=cfg.clamp_relu2)
                del zsh
                sh_w2 = repack.dense_f32(p + "shared_experts.w2.weight")
                shared_out = drv.npu_dense_linear(ash, sh_w2)
                del sh_w2, ash

                total_upd = _bf16_round_f32(routed_out) + _bf16_round_f32(shared_out)
                del routed_out, shared_out
                streams = _run_aux_chunked_hc_write(drv, streams, total_upd, f_write, f_ret)
                del total_upd

            # Keep RSS tightly bounded: evict per-block weight cache every block!
            drv._packed_w_cache.clear()

        st_after = hal.stats()
        npu_dispatches = int(st_after["npu_dispatches"] - st_before["npu_dispatches"]) + moe_dispatches_cpp
        gdp_flat = _pack_gdp_flat(gdp_S, gdp_cv, gdp_ck, gdp_cq)
        ckpt_flat = (
            _pack_gdp_flat(ckpt_S, ckpt_cv, ckpt_ck, ckpt_cq) if want_ckpt else None
        )
        return {
            "final_streams": streams[-1].copy(),
            "gdp_state_f32": gdp_flat,
            "dsa_kv_fp8": new_dsa_kv_fp8,
            "prompt_len": total_len,
            "ckpt_pos": int(ckpt_pos) if want_ckpt else 0,
            "ckpt_gdp_f32": ckpt_flat,
            "npu_dispatches": npu_dispatches,
        }
    finally:
        drv.close()
        repack.close()
        fds = scan_device_fds()
        assert len(fds["kfd"]) == 0, f"FORBIDDEN /dev/kfd leaked in NPU child: {fds}"
        assert len(fds["accel"]) == 0, f"/dev/accel leaked in NPU child after close: {fds}"


def pack_v7_npu_prefill(handoff_fd: int) -> None:
    """Production NC16_NPU_CHILD_PACK_FN entry point.

    Reads the request from NC16_PREFILL_REQ_FD, runs real 72-sublayer pure-NPU
    prefill on v7.nc16 (/dev/accel/accel0 only, kfd_fds=0), and writes the
    CRC-checked HandoffState into handoff_fd.
    """
    req_fd_str = os.environ.get("NC16_PREFILL_REQ_FD", "")
    if not req_fd_str:
        raise RuntimeError("NC16_PREFILL_REQ_FD not set for pack_v7_npu_prefill")
    req_fd = int(req_fd_str)
    os.lseek(req_fd, 0, os.SEEK_SET)
    with os.fdopen(os.dup(req_fd), "rb") as f:
        req = unpack_prefill_request(f.read())

    res = run_v7_pure_npu_prefill(
        nc16_path=req["nc16_path"],
        prompt_ids=req["prompt_ids"],
        start_pos=req["start_pos"],
        ckpt_pos=req["ckpt_pos"],
        init_gdp_f32=req["init_gdp_f32"],
        init_dsa_kv_fp8=req["init_dsa_kv_fp8"],
    )

    blob = serialize_handoff(
        streams_f32=res["final_streams"],
        gdp_state_f32=res["gdp_state_f32"],
        dsa_kv_fp8=res["dsa_kv_fp8"],
        prompt_len=res["prompt_len"],
        logits_f32=None,
        ckpt_pos=res["ckpt_pos"],
        ckpt_gdp_f32=res["ckpt_gdp_f32"],
        npu_dispatches=res["npu_dispatches"],
    )
    os.ftruncate(handoff_fd, len(blob))
    os.lseek(handoff_fd, 0, os.SEEK_SET)
    written = 0
    mv = memoryview(blob)
    while written < len(blob):
        n = os.write(handoff_fd, mv[written:])
        if n <= 0:
            raise OSError("short write to handoff memfd")
        written += n
