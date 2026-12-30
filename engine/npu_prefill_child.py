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
from typing import Dict, List, Optional, Sequence, Tuple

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
ZERO_CPU_FWD_SO = REPO_ROOT / "runtime" / "build" / "libnc16_zero_cpu_fwd.so"

# #1094 always-on 32-core AIE2P v7.nc16 decode & Strike 6 megakernel inventory (ZERO opt-in flags, ZERO fallbacks)
V7_NPU_DECODE_KERNELS: Tuple[str, ...] = (
    "nc16_v7_huf_pair_w1_fast",
    "nc16_v7_huf_pair_w2_fast",
    "nc16_v7_shk2_dense_fast",
)
STRIKE6_MEGA_KERNELS: Tuple[str, ...] = (
    "nc16_4k_dense_hcwr_mega_m5760_n1024_k1536",
    "nc16_4k_dense_hcwr_mega_m11520_n512_k3072",
    "nc16_4k_w2_hcwr_mega_m7680_n768_k3584_p256",
    "nc16_4k_w2_hcw2r_mega_m7680_n768_k3584_p256",
    "nc16_4k_w1_relu2_mega_m49152_n1024_k3072",
)
ZERO_CPU_VLIW_CODEC_KERNELS: Tuple[str, ...] = (
    "nc16_v7_huf_pair_w1_vliw",
    "nc16_v7_huf_pair_w2_vliw",
    "nc16_v7_shk2_dense_vliw_k768",
    "nc16_v7_shk2_dense_vliw_k1536",
    "nc16_v7_shk2_dense_vliw_k3072",
    "nc16_v7_shk2_dense_vliw_k4096",
    "nc16_v7_dwz48_dense_vliw",
)
ZERO_CPU_FWD_KERNELS: Tuple[str, ...] = (
    "nc16_zcpu_hcwr_bfp8_512",
    "nc16_zcpu_hcwr_bfp8_2048",
    "nc16_zcpu_dense_c_untile_512",
    "nc16_zcpu_dense_c_untile_2048",
    "nc16_zcpu_relu2_dense_a_512",
    "nc16_zcpu_relu2_dense_a_2048",
    "nc16_zcpu_gdp_in_adapt_512",
    "nc16_zcpu_gdp_in_adapt_2048",
    "nc16_zcpu_gdp_out_to_a_512",
    "nc16_zcpu_gdp_out_to_a_2048",
    "nc16_zcpu_dsa_q_adapt_512",
    "nc16_zcpu_dsa_q_adapt_2048",
    "nc16_zcpu_dsa_kv_adapt_512",
    "nc16_zcpu_dsa_kv_adapt_2048",
    "nc16_zcpu_dsa_o_to_a_512",
    "nc16_zcpu_dsa_o_to_a_2048",
    "nc16_zcpu_rmsnorm_768_a_512",
    "nc16_zcpu_rmsnorm_768_a_2048",
    "nc16_zcpu_router_bf16_adapt_512",
    "nc16_zcpu_router_bf16_adapt_2048",
    "nc16_zcpu_moe_w1_relu2_w2a_64",
    "nc16_zcpu_moe_w1_relu2_w2a_256",
    "nc16_zcpu_moe_gather_w1a_64",
    "nc16_zcpu_moe_gather_w1a_256",
    "nc16_zcpu_moe_scatter_w2c_64",
    "nc16_zcpu_moe_scatter_w2c_256",
    "nc16_4k_dense_m512_n1024_k3072",
    "nc16_4k_dense_m512_n512_k3072",
    "nc16_4k_dense_m512_n1024_k1536",
)
STRIKE5_ZCPU_KERNELS: Tuple[str, ...] = (
    "nc16_4k_dense_m512_n768_k3072_l1_48k",
    "nc16_4k_dense_m2048_n768_k3072_l1_48k",
    "nc16_4k_dense_m1920_n768_k3072_l1_48k",
    "nc16_4k_dense_m3840_n768_k3072_l1_48k",
    "nc16_4k_dense_m15360_n768_k3072_l1_48k",
    "nc16_4k_dense_m30720_n768_k3072_l1_48k",
    "nc16_4k_dense_m49152_n768_k3072_l1_48k",
    "nc16_4k_w2_2pass_m1920_n768_k3584_p256_l1_48k",
    "nc16_4k_w2_2pass_m3840_n768_k3584_p256_l1_48k",
    "nc16_4k_w2_2pass_m15360_n768_k3584_p256_l1_48k",
    "nc16_4k_w2_2pass_m30720_n768_k3584_p256_l1_48k",
    "nc16_4k_w2_2pass_m61440_n768_k3584_p256_l1_48k",
    "nc16_4k_w2_2pass_sub6_m3840_n768_k3584_p256_l1_48k",
    "nc16_4k_w2_2pass_sub6_m15360_n768_k3584_p256_l1_48k",
    "nc16_4k_w2_2pass_sub6_m30720_n768_k3584_p256_l1_48k",
    "nc16_4k_w2_2pass_sub6_m61440_n768_k3584_p256_l1_48k",
)


ZERO_CPU_FULL72_ADAPTER_KERNELS: Tuple[str, ...] = (
    "nc16_zcpu_wrepack_bshare_k3072_n512",
    "nc16_zcpu_wrepack_bshare_k3072_n384",
    "nc16_zcpu_wrepack_bshare_k3072_n256",
    "nc16_zcpu_wrepack_bshare_k1536_n512",
    "nc16_zcpu_wrepack_bshare_k4096_n384",
    "nc16_zcpu_wrepack_bshare_k768_n512",
    "nc16_zcpu_huf_pkt_repack_w1",
    "nc16_zcpu_huf_pkt_repack_w2",
    "nc16_zcpu_huf_slab_repack_w1",
    "nc16_zcpu_huf_slab_repack_w2",
    "nc16_zcpu_dense_c_untile_ashare_m512_n1024",
    "nc16_zcpu_dense_c_untile_ashare_m512_n512",
    "nc16_zcpu_dense_c_untile_ashare_m512_n768",
    "nc16_zcpu_dense_c_untile_ashare_m2048_n1024",
    "nc16_zcpu_dense_c_untile_ashare_m2048_n512",
    "nc16_zcpu_dense_c_untile_ashare_m2048_n768",
    "nc16_zcpu_hcwr_to_dense_a_m512_mb2",
    "nc16_zcpu_hcwr_to_dense_a_m512_mb1",
    "nc16_zcpu_hcwr_to_dense_a_m2048_mb2",
    "nc16_zcpu_linear_to_ashare_m512_k4096_mb2",
    "nc16_zcpu_linear_to_ashare_m512_k1536_mb2",
    "nc16_zcpu_linear_to_ashare_m512_k768_mb2",
    "nc16_zcpu_linear_to_ashare_m2048_k4096_mb2",
    "nc16_zcpu_linear_to_ashare_m2048_k1536_mb2",
    "nc16_zcpu_linear_to_ashare_m2048_k768_mb2",
    "nc16_zcpu_gdp_in_adapt_bfp8_512",
    "nc16_zcpu_gdp_in_adapt_bfp8_2048",
    "nc16_zcpu_gdp_proj_gather_512",
    "nc16_zcpu_gdp_proj_gather_2048",
    "nc16_zcpu_dsa_qkv_split_512",
    "nc16_zcpu_dsa_qkv_split_2048",
    "nc16_zcpu_router_split_512",
    "nc16_zcpu_router_split_2048",
    "nc16_4k_dense_m512_n512_k3072_mb2",
)


def resolve_zero_cpu_full72_adapter_kernels(
    kdir: Path | None = None,
) -> Dict[str, Path]:
    """Resolves all 34 full-72-sublayer parity adapter .xdna binaries."""
    base = kdir if kdir is not None else (REPO_ROOT / "runtime" / "build" / "npu_kernels")
    out: Dict[str, Path] = {}
    missing: List[str] = []
    for name in ZERO_CPU_FULL72_ADAPTER_KERNELS:
        p = base / f"{name}.xdna"
        if not p.is_file():
            missing.append(str(p))
        else:
            out[name] = p
    if missing:
        raise RuntimeError(f"missing required full-72 adapter .xdna kernel(s): {missing}")
    return out


def resolve_zero_cpu_vliw_codec_kernels(
    kdir: Path | None = None,
) -> Dict[str, Path]:
    """Resolves all 7 #1127 VLIW zero-CPU codec .xdna binaries (hard-fails if any missing)."""
    base = kdir if kdir is not None else (REPO_ROOT / "runtime" / "build" / "npu_kernels")
    out: Dict[str, Path] = {}
    missing: List[str] = []
    for name in ZERO_CPU_VLIW_CODEC_KERNELS:
        p = base / f"{name}.xdna"
        if not p.is_file():
            missing.append(str(p))
        else:
            out[name] = p
    if missing:
        raise RuntimeError(f"missing required VLIW zero-CPU codec .xdna kernel(s): {missing}")
    return out


def resolve_zero_cpu_fwd_kernels(
    kdir: Path | None = None,
) -> Dict[str, Path]:
    """Resolves all required zero-CPU forward BO-to-BO .xdna binaries (hard-fails if any missing)."""
    base = kdir if kdir is not None else (REPO_ROOT / "runtime" / "build" / "npu_kernels")
    out: Dict[str, Path] = {}
    missing: List[str] = []
    for name in ZERO_CPU_FWD_KERNELS:
        p = base / f"{name}.xdna"
        if not p.is_file():
            missing.append(str(p))
        else:
            out[name] = p
    if missing:
        raise RuntimeError(f"missing required zero-CPU forward .xdna kernel(s): {missing}")
    return out


def resolve_strike5_zcpu_kernels(
    kdir: Path | None = None,
) -> Dict[str, Path]:
    """Resolves the Strike 5 <=48 KiB L1 zero-CPU GEMM .xdna binaries."""
    base = kdir if kdir is not None else (REPO_ROOT / "runtime" / "build" / "npu_kernels")
    out: Dict[str, Path] = {}
    missing: List[str] = []
    for name in STRIKE5_ZCPU_KERNELS:
        p = base / f"{name}.xdna"
        if not p.is_file():
            missing.append(str(p))
        else:
            out[name] = p
    if missing:
        raise RuntimeError(f"missing required Strike 5 zero-CPU .xdna kernel(s): {missing}")
    return out


def resolve_v7_npu_decode_kernels(
    kdir: Path | None = None,
) -> Dict[str, Path]:
    """Resolves all required #1094 v7.nc16 NPU decode .xdna binaries (hard-fails if any missing)."""
    base = kdir if kdir is not None else (REPO_ROOT / "runtime" / "build" / "npu_kernels")
    out: Dict[str, Path] = {}
    missing: List[str] = []
    for name in V7_NPU_DECODE_KERNELS:
        p = base / f"{name}.xdna"
        if not p.is_file():
            missing.append(str(p))
        else:
            out[name] = p
    if missing:
        raise RuntimeError(f"missing required #1094 v7 NPU decode .xdna kernel(s): {missing}")
    return out


def resolve_strike6_mega_kernels(
    kdir: Path | None = None,
) -> Dict[str, Path]:
    """Resolves all always-on Strike 6 megakernel .xdna binaries (hard-fails if any missing)."""
    base = kdir if kdir is not None else (REPO_ROOT / "runtime" / "build" / "npu_kernels")
    out: Dict[str, Path] = {}
    missing: List[str] = []
    for name in STRIKE6_MEGA_KERNELS:
        p = base / f"{name}.xdna"
        if not p.is_file():
            missing.append(str(p))
        else:
            out[name] = p
    if missing:
        raise RuntimeError(f"missing required Strike 6 megakernel .xdna binary(s): {missing}")
    return out

def _select_gdp_npu_chunk(
    rem: int,
    pos: int,
    is_warm: bool,
    want_ckpt: bool,
    ckpt_rel: int,
    kdir: Optional[Path] = None,
) -> Tuple[int, Optional[Path]]:
    """Selects NPU GDP chunk size and .xdna ELF path for remaining length `rem`.

    - Cold candidates: (2048, 512); warm candidates: (4096, 2048, 512).
    - Returns `(0, None)` ONLY when `rem < 512` or a checkpoint boundary falls
      strictly inside every fitting chunk (`0 < ckpt_rel - pos < 512`).
    - If `rem >= 512` (and not blocked by a <512 checkpoint split) and no
      matching `.xdna` ELF exists, HARD-FAILS with `RuntimeError` so we NEVER
      silently fall back to CPU `gdp_recurrence_proj_f32`.
    """
    base = kdir if kdir is not None else (REPO_ROOT / "runtime" / "build" / "npu_kernels")
    cands = (4096, 2048, 512) if is_warm else (2048, 512)
    suf = "_warm" if is_warm else ""
    eligible = [
        cand_L
        for cand_L in cands
        if rem >= cand_L
        and (not want_ckpt or ckpt_rel <= pos or ckpt_rel >= pos + cand_L)
    ]
    if not eligible:
        return 0, None
    missing: List[Path] = []
    for cand_L in eligible:
        elf = base / f"nc16_4k_gdp_{cand_L}{suf}.xdna"
        if elf.is_file():
            return cand_L, elf
        missing.append(elf)
    raise RuntimeError(
        f"missing required 4k GDP NPU kernel(s) for rem={rem} (warm={is_warm}): "
        + ", ".join(str(p) for p in missing)
    )


def _dense4k_tile_params(N_tot: int, K: int) -> Tuple[int, int, int]:
    """Returns `(n_tile, k_chunk, k_blk)` matching prebuilt #1078 0-ERT VShare dense ELFs."""
    if K == 3072:
        # N=1280 (gate + routed_expert_down_proj): 2x1024 tiles waste 60% of N
        # rows; 3x512 tiles cut padding to 20% with existing n512_k3072 ELFs.
        n_tile = 512 if (N_tot <= 512 or N_tot == 1280) else 1024
        return n_tile, 3072, 512
    if K == 1536:
        return 1024, 1536, 512
    if K % 4096 == 0:
        return 768, 4096, 512
    if K == 768:
        return 1024, 768, 256
    raise RuntimeError(f"no 4k dense kernel shape rule for N_tot={N_tot}, K={K}")


def _block_dense_groups(sp) -> List[Tuple[str, ...]]:
    """Returns ordered 4k dense weight groups executed by block `sp` for M >= 1024."""
    bp = f"layers.{sp.sub_idx}."
    if sp.ltype == "mlp":
        return [
            (bp + "ffn.ffn.w1.weight",),
            (bp + "ffn.ffn.w2.weight",),
        ]
    if sp.ltype == "linear_attention":
        ap = bp + "attention."
        return [
            (
                ap + "wo_gate.weight",
                ap + "wv.weight",
                ap + "wk.weight",
                ap + "wq.weight",
                ap + "w_beta.weight",
                ap + "w_decay.weight",
            ),
            (ap + "wo.weight",),
        ]
    ap = bp + "attention."
    groups: List[Tuple[str, ...]] = [
        (bp + "gate.weight", bp + "routed_expert_down_proj.weight"),
    ]
    if sp.ltype == "shortcut_moe_gdp":
        groups.append(
            (
                ap + "wo_gate.weight",
                ap + "wv.weight",
                ap + "wk.weight",
                ap + "wq.weight",
                ap + "w_beta.weight",
                ap + "w_decay.weight",
            )
        )
    else:
        groups.append((ap + "wq.weight", ap + "wk.weight", ap + "wv.weight"))
    groups.extend(
        [
            (ap + "wo.weight",),
            (bp + "shared_experts.w1.weight",),
            (bp + "shared_experts.w2.weight",),
            (bp + "routed_expert_up_proj.weight",),
        ]
    )
    return groups


# Canonical on-disk .nc16 magic: the full 8 bytes at offset 0, shared by every
# archive version (v5/v6/v7 differ only in the u32 version field at offset 8).
# Verified against models/nemochonk-nano-95b-mxfp4-{v6,v7}.nc16 headers:
#   4e43 3136 0000 0001  -> b"NC16\x00\x00\x00\x01"
NC16_FILE_MAGIC = b"NC16\x00\x00\x00\x01"
NC16_VERSION_V7 = 7


def assert_v7_nc16_archive(nc16_path: str | Path) -> int:
    """Strictly validates that `nc16_path` is a v7.nc16 archive (version == 7).

    Hard-rejects v6.nc16 and any non-v7 archive before touching any device.
    """
    p = Path(nc16_path)
    if not p.is_file():
        raise FileNotFoundError(f"v7.nc16 archive not found: {p}")
    with p.open("rb") as f:
        hdr = f.read(16)
    if len(hdr) < 16:
        raise ValueError(f"{p}: truncated nc16 header ({len(hdr)} B)")
    magic, version = struct.unpack_from("<8sI", hdr, 0)
    if magic != NC16_FILE_MAGIC:
        raise ValueError(f"{p}: bad nc16 magic {magic!r} (expected {NC16_FILE_MAGIC!r})")
    if int(version) != NC16_VERSION_V7:
        raise ValueError(
            f"{p}: unsupported nc16 version v{version} (NCAB v2 #1086 requires v7.nc16 ONLY; "
            f"v6.nc16 is strictly rejected)"
        )
    return int(version)


def _compute_read_w_from_logit(read_logit: np.ndarray) -> Tuple[float, float, float]:
    """Exact sigmoid(clamp(read_logit, -60, 60)) matching nc16_v7_hc_read_rmsnorm_f32."""
    arr = np.asarray(read_logit, dtype=np.float64).ravel()
    if arr.size != 3:
        raise ValueError(f"expected 3-element read_logit, got shape {arr.shape}")
    clipped = np.clip(arr, -60.0, 60.0)
    rw = 1.0 / (1.0 + np.exp(-clipped))
    return (float(np.float32(rw[0])), float(np.float32(rw[1])), float(np.float32(rw[2])))


def _next_block_read_logit_name(schedule: Sequence, block_idx: int) -> str:
    """Returns the next block's residual reader logit tensor name for block `block_idx`."""
    nxt_idx = int(block_idx) + 1
    if not (0 <= nxt_idx < len(schedule)):
        return "wide_residual_readout.read_logit"
    nxt = schedule[nxt_idx]
    p = f"layers.{nxt.sub_idx}."
    if nxt.ltype == "mlp":
        return p + "ffn_connection.reader.read_logit"
    return p + "attention_connection.reader.read_logit"


def _pack_prompt_batches(
    prompt_token_lists: Sequence[Sequence[int]],
    max_batch_tokens: int = 2048,
) -> List[Tuple[np.ndarray, List[Tuple[int, int, int]]]]:
    """Packs variable-length prompt token sequences into super-batches of <= max_batch_tokens.

    Returns a list of `(flat_token_ids_i32, [(prompt_idx, start_tok, end_tok), ...])`.
    Each prompt stays intact inside a single super-batch; per-prompt GDP/DSA
    sequence boundaries are preserved via `(start_tok, end_tok)`.
    """
    if max_batch_tokens < 1:
        raise ValueError(f"max_batch_tokens must be >= 1, got {max_batch_tokens}")
    batches: List[Tuple[np.ndarray, List[Tuple[int, int, int]]]] = []
    cur_ids: List[int] = []
    cur_slices: List[Tuple[int, int, int]] = []
    for p_idx, toks in enumerate(prompt_token_lists):
        tlist = [int(t) for t in toks]
        if not tlist:
            raise ValueError(f"prompt {p_idx} is empty")
        if cur_ids and len(cur_ids) + len(tlist) > max_batch_tokens:
            batches.append((np.asarray(cur_ids, dtype=np.int32), cur_slices))
            cur_ids = []
            cur_slices = []
        s0 = len(cur_ids)
        cur_ids.extend(tlist)
        s1 = len(cur_ids)
        cur_slices.append((p_idx, s0, s1))
    if cur_ids:
        batches.append((np.asarray(cur_ids, dtype=np.int32), cur_slices))
    return batches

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

    def __init__(self, nc16_path: str | Path, n_threads: int = 16, *, require_v7: bool = False) -> None:
        if require_v7:
            assert_v7_nc16_archive(nc16_path)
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
        lib.nc16_v7_repack_version.argtypes = [vp]
        lib.nc16_v7_repack_version.restype = ctypes.c_uint32
        lib.nc16_v7_repack_release_xdna.argtypes = [vp]
        lib.nc16_v7_repack_release_xdna.restype = None
        lib.nc16_v7_repack_last_error.argtypes = []
        lib.nc16_v7_repack_last_error.restype = ctypes.c_char_p
        lib.nc16_v7_dense_shape.argtypes = [vp, ctypes.c_char_p, u32_p, u32_p]
        lib.nc16_v7_dense_shape.restype = ctypes.c_int
        lib.nc16_v7_read_embeddings_f32.argtypes = [vp, i32_p, ctypes.c_uint32, f32_p]
        lib.nc16_v7_read_embeddings_f32.restype = ctypes.c_int
        lib.nc16_v7_decode_dense_f32.argtypes = [
            vp, ctypes.c_char_p, f32_p, ctypes.c_size_t, u32_p, u32_p
        ]
        lib.nc16_v7_decode_dense_f32.restype = ctypes.c_int
        lib.nc16_v7_prefetch_dense.argtypes = [
            vp, ctypes.POINTER(ctypes.c_char_p), ctypes.c_uint32
        ]
        lib.nc16_v7_prefetch_dense.restype = None
        lib.nc16_v7_dense_prefetch_start.argtypes = [
            vp, ctypes.POINTER(ctypes.c_char_p), ctypes.c_uint32,
            u32_p, u32_p, u32_p, u32_p, u32_p, ctypes.c_uint32,
        ]
        lib.nc16_v7_dense_prefetch_start.restype = ctypes.c_int
        lib.nc16_v7_dense_prefetch_activate.argtypes = [vp]
        lib.nc16_v7_dense_prefetch_activate.restype = ctypes.c_int
        lib.nc16_v7_dense_prefetch_reset.argtypes = [vp]
        lib.nc16_v7_dense_prefetch_reset.restype = ctypes.c_int
        lib.nc16_v7_dense_prefetch_group_count.argtypes = [vp]
        lib.nc16_v7_dense_prefetch_group_count.restype = ctypes.c_uint32
        lib.nc16_v7_dense_prefetch_group_info.argtypes = [
            vp, ctypes.c_uint32, u32_p, u32_p, u32_p, u32_p, u32_p, u32_p, u32_p,
        ]
        lib.nc16_v7_dense_prefetch_group_info.restype = ctypes.c_int
        lib.nc16_v7_dense_prefetch_copy_b.argtypes = [
            vp, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8),
        ]
        lib.nc16_v7_dense_prefetch_copy_b.restype = ctypes.c_int
        lib.nc16_v7_run_dense_linear_npu_4k_prepacked.argtypes = [
            vp, ctypes.c_uint32, f32_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            vp, ctypes.c_char_p, vp, f32_p, ctypes.POINTER(ctypes.c_uint64),
        ]
        lib.nc16_v7_run_dense_linear_npu_4k_prepacked.restype = ctypes.c_int
        lib.nc16_v7_run_dense_linear_npu_4k.argtypes = [
            vp, ctypes.POINTER(ctypes.c_char_p), ctypes.c_uint32,
            f32_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            vp, ctypes.c_char_p, vp, f32_p, ctypes.POINTER(ctypes.c_uint64),
        ]
        lib.nc16_v7_run_dense_linear_npu_4k.restype = ctypes.c_int
        lib.nc16_v7_run_dense_linear_npu.argtypes = [
            vp, ctypes.POINTER(ctypes.c_char_p), ctypes.c_uint32,
            f32_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, u32_p, u32_p, ctypes.POINTER(vp),
            ctypes.c_char_p, vp, f32_p, ctypes.POINTER(ctypes.c_uint64),
        ]
        lib.nc16_v7_run_dense_linear_npu.restype = ctypes.c_int
        lib.nc16_v7_pack_dsa_kv_fp8.argtypes = [
            f32_p, f32_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint8)
        ]
        lib.nc16_v7_pack_dsa_kv_fp8.restype = ctypes.c_int
        lib.nc16_v7_run_moe_layer_npu.argtypes = [
            vp, ctypes.c_uint32, i32_p, f32_p, ctypes.c_uint32, ctypes.c_uint32,
            f32_p, f32_p, ctypes.c_char_p, vp, vp, vp, ctypes.POINTER(_MoeLayerStatsC),
        ]
        lib.nc16_v7_run_moe_layer_npu.restype = ctypes.c_int
        lib.nc16_v7_run_moe_layer_npu_fast.argtypes = [
            vp, ctypes.c_uint32, i32_p, f32_p, ctypes.c_uint32, ctypes.c_uint32,
            f32_p, f32_p, ctypes.c_float, ctypes.c_char_p, vp, vp, vp,
            ctypes.POINTER(_MoeLayerStatsC),
        ]
        lib.nc16_v7_run_moe_layer_npu_fast.restype = ctypes.c_int
        lib.nc16_v7_moe_prefetch_start.argtypes = [
            vp, ctypes.c_uint32, i32_p, f32_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_char_p, vp,
        ]
        lib.nc16_v7_moe_prefetch_start.restype = ctypes.c_int
        lib.nc16_v7_moe_run_prefetched.argtypes = [
            vp, f32_p, f32_p, ctypes.c_float, vp, vp, vp, vp, vp,
            ctypes.POINTER(_MoeLayerStatsC),
        ]
        lib.nc16_v7_moe_run_prefetched.restype = ctypes.c_int
        lib.nc16_v7_moe_prefetch_cancel.argtypes = [vp]
        lib.nc16_v7_moe_prefetch_cancel.restype = None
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
        lib.nc16_v7_hc_read_rmsnorm_f32.argtypes = [
            vp, f32_p, f32_p, f32_p, ctypes.c_uint32, ctypes.c_float, f32_p
        ]
        lib.nc16_v7_hc_read_rmsnorm_f32.restype = ctypes.c_int
        lib.nc16_v7_hc_write_f32.argtypes = [
            vp, f32_p, f32_p, f32_p, f32_p, ctypes.c_uint32, ctypes.c_float
        ]
        lib.nc16_v7_hc_write_f32.restype = ctypes.c_int
        lib.nc16_v7_hc_write_read_rmsnorm_f32.argtypes = [
            vp, f32_p, f32_p, f32_p, f32_p, f32_p, f32_p,
            ctypes.c_uint32, ctypes.c_float, ctypes.c_float, f32_p,
        ]
        lib.nc16_v7_hc_write_read_rmsnorm_f32.restype = ctypes.c_int
        lib.nc16_v7_router_top10_f32.argtypes = [
            vp, f32_p, f32_p, ctypes.c_uint32, ctypes.c_float, i32_p, f32_p
        ]
        lib.nc16_v7_router_top10_f32.restype = ctypes.c_int
        lib.nc16_v7_clamped_relu2_f32.argtypes = [
            vp, f32_p, ctypes.c_size_t, ctypes.c_float
        ]
        lib.nc16_v7_clamped_relu2_f32.restype = ctypes.c_int
        lib.nc16_v7_pack_gdp_inputs_proj.argtypes = [
            vp, ctypes.c_uint32, f32_p,
            f32_p, f32_p, f32_p, f32_p, f32_p, f32_p,
            ctypes.POINTER(ctypes.c_uint8), u32_p,
        ]
        lib.nc16_v7_pack_gdp_inputs_proj.restype = ctypes.c_int
        lib.nc16_v7_pack_gdp_inputs_proj_warm.argtypes = [
            vp, ctypes.c_uint32, f32_p,
            f32_p, f32_p, f32_p, f32_p, f32_p, f32_p,
            f32_p, f32_p, f32_p, f32_p,
            ctypes.POINTER(ctypes.c_uint8), u32_p,
        ]
        lib.nc16_v7_pack_gdp_inputs_proj_warm.restype = ctypes.c_int
        lib.nc16_v7_gdp_recurrence_proj_f32.argtypes = [
            vp, ctypes.c_uint32, i32_p, ctypes.c_uint32, f32_p,
            f32_p, f32_p, f32_p, f32_p, f32_p, f32_p,
            f32_p, f32_p, f32_p, f32_p,
            ctypes.c_uint32, f32_p, f32_p, f32_p, f32_p, f32_p,
        ]
        lib.nc16_v7_gdp_recurrence_proj_f32.restype = ctypes.c_int
        lib.nc16_v7_pack_gdp_inputs.argtypes = [
            vp, ctypes.c_uint32,
            f32_p, f32_p, f32_p, f32_p, f32_p, f32_p,
            f32_p, f32_p, f32_p, f32_p, f32_p, f32_p,
            ctypes.POINTER(ctypes.c_uint8),
        ]
        lib.nc16_v7_pack_gdp_inputs.restype = ctypes.c_int
        lib.nc16_v7_unpack_gdp_outputs.argtypes = [
            vp, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint8), f32_p, f32_p
        ]
        lib.nc16_v7_unpack_gdp_outputs.restype = ctypes.c_int
        lib.nc16_v7_rmsnorm_bf16_f32.argtypes = [
            vp, f32_p, f32_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_float, f32_p
        ]
        lib.nc16_v7_rmsnorm_bf16_f32.restype = ctypes.c_int
        lib.nc16_v7_bf16_add_hc_write_f32.argtypes = [
            vp, f32_p, f32_p, f32_p, f32_p, f32_p, ctypes.c_uint32, ctypes.c_float
        ]
        lib.nc16_v7_bf16_add_hc_write_f32.restype = ctypes.c_int
        lib.nc16_v7_pack_dsa_q.argtypes = [
            vp, f32_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_float,
            ctypes.POINTER(ctypes.c_uint8),
        ]
        lib.nc16_v7_pack_dsa_q.restype = ctypes.c_int
        lib.nc16_v7_pack_dsa_kv_causal.argtypes = [
            vp, f32_p, f32_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint8),
        ]
        lib.nc16_v7_pack_dsa_kv_causal.restype = ctypes.c_int
        lib.nc16_v7_pack_dsa_kv_window.argtypes = [
            vp, f32_p, f32_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint8),
        ]
        lib.nc16_v7_pack_dsa_kv_window.restype = ctypes.c_int
        lib.nc16_v7_unpack_fast_dsa_o.argtypes = [
            vp, ctypes.POINTER(ctypes.c_uint8), ctypes.c_uint32, ctypes.c_uint32, f32_p
        ]
        lib.nc16_v7_unpack_fast_dsa_o.restype = ctypes.c_int
        lib.nc16_v7_bf16_round_f32.argtypes = [vp, f32_p, f32_p, ctypes.c_size_t]
        lib.nc16_v7_bf16_round_f32.restype = ctypes.c_int

        self.lib = lib
        self._dense_plan_cache: Dict[Tuple[int, int, int], tuple] = {}
        self._dense4k_plan_cache: Dict[Tuple[int, int, int], Optional[tuple]] = {}
        self._dense_out_pool: Dict[int, np.ndarray] = {}
        self._dense_pf_pending_map: Optional[Dict[Tuple[str, ...], int]] = None
        self._dense_pf_active_map: Dict[Tuple[str, ...], int] = {}
        self.ctx = lib.nc16_v7_repack_open(str(nc16_path).encode(), int(n_threads))
        if not self.ctx:
            raise RuntimeError(
                f"nc16_v7_repack_open failed: {lib.nc16_v7_repack_last_error().decode()}"
            )
        if require_v7 and int(lib.nc16_v7_repack_version(self.ctx)) != NC16_VERSION_V7:
            ver = int(lib.nc16_v7_repack_version(self.ctx))
            lib.nc16_v7_repack_close(self.ctx)
            self.ctx = None
            raise ValueError(
                f"{nc16_path}: repack opened v{ver} (expected v7.nc16 ONLY)"
            )

    def version(self) -> int:
        if not getattr(self, "ctx", None):
            return 0
        return int(self.lib.nc16_v7_repack_version(self.ctx))

    def release_xdna(self) -> None:
        if getattr(self, "ctx", None):
            self.lib.nc16_v7_repack_release_xdna(self.ctx)

    def close(self) -> None:
        if getattr(self, "ctx", None):
            self.lib.nc16_v7_repack_close(self.ctx)
            self.ctx = None

    def dense_shape(self, name: str) -> Tuple[int, int]:
        on, ok = ctypes.c_uint32(0), ctypes.c_uint32(0)
        rc = self.lib.nc16_v7_dense_shape(
            self.ctx, name.encode(), ctypes.byref(on), ctypes.byref(ok)
        )
        if rc != 0:
            err = self.lib.nc16_v7_repack_last_error().decode()
            raise RuntimeError(f"dense_shape({name}) rc={rc}: {err}")
        return int(on.value), int(ok.value)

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

    def dense_f32(self, name: str) -> np.ndarray:
        n, k = self.dense_shape(name)
        elems = n * k
        buf = np.empty(elems, dtype=np.float32)
        on, ok = ctypes.c_uint32(0), ctypes.c_uint32(0)
        rc = self.lib.nc16_v7_decode_dense_f32(
            self.ctx,
            name.encode(),
            buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            elems,
            ctypes.byref(on),
            ctypes.byref(ok),
        )
        if rc != 0:
            err = self.lib.nc16_v7_repack_last_error().decode()
            raise RuntimeError(f"decode_dense_f32({name}) rc={rc}: {err}")
        if k == 1:
            return buf
        return buf.reshape(n, k)

    def prefetch_dense(self, weight_names: Sequence[str]) -> None:
        if not weight_names:
            return
        n_w = len(weight_names)
        w_arr = (ctypes.c_char_p * n_w)(*[w.encode() for w in weight_names])
        self.lib.nc16_v7_prefetch_dense(self.ctx, w_arr, n_w)

    def dense_prefetch_start(self, groups: Sequence[Sequence[str]]) -> None:
        """Starts async double-buffered decode + AIE2P 4k B-pack for a block's dense groups."""
        if not groups:
            raise ValueError("dense_prefetch_start: groups must be non-empty")
        flat_names: List[bytes] = []
        g_begin: List[int] = []
        g_end: List[int] = []
        g_ntile: List[int] = []
        g_kchunk: List[int] = []
        g_kblk: List[int] = []
        pending_map: Dict[Tuple[str, ...], int] = {}
        for g_idx, grp in enumerate(groups):
            key = tuple(grp)
            if not key:
                raise ValueError(f"dense_prefetch_start: empty group at index {g_idx}")
            b0 = len(flat_names)
            N_tot = 0
            K_ref = -1
            for wn in key:
                sn, sk = self.dense_shape(wn)
                if K_ref < 0:
                    K_ref = sk
                elif sk != K_ref:
                    raise RuntimeError(
                        f"dense_prefetch_start: K mismatch for {wn}: {sk} != {K_ref}"
                    )
                N_tot += sn
                flat_names.append(wn.encode())
            n_tile, k_chunk, k_blk = _dense4k_tile_params(N_tot, K_ref)
            g_begin.append(b0)
            g_end.append(len(flat_names))
            g_ntile.append(n_tile)
            g_kchunk.append(k_chunk)
            g_kblk.append(k_blk)
            pending_map[key] = g_idx
        n_w = len(flat_names)
        n_g = len(groups)
        w_arr = (ctypes.c_char_p * n_w)(*flat_names)
        u32_g = ctypes.c_uint32 * n_g
        rc = self.lib.nc16_v7_dense_prefetch_start(
            self.ctx,
            w_arr,
            n_w,
            u32_g(*g_begin),
            u32_g(*g_end),
            u32_g(*g_ntile),
            u32_g(*g_kchunk),
            u32_g(*g_kblk),
            n_g,
        )
        if rc != 0:
            err = self.lib.nc16_v7_repack_last_error().decode()
            raise RuntimeError(f"dense_prefetch_start rc={rc}: {err}")
        self._dense_pf_pending_map = pending_map

    def dense_prefetch_activate(self) -> None:
        """Waits for the pending async dense prefetch and promotes it to the active slot."""
        rc = self.lib.nc16_v7_dense_prefetch_activate(self.ctx)
        if rc != 0:
            self._dense_pf_pending_map = None
            err = self.lib.nc16_v7_repack_last_error().decode()
            raise RuntimeError(f"dense_prefetch_activate rc={rc}: {err}")
        self._dense_pf_active_map = self._dense_pf_pending_map or {}
        self._dense_pf_pending_map = None

    def dense_prefetch_reset(self) -> None:
        """Joins any in-flight dense prefetch worker and frees both host B slots."""
        self._dense_pf_pending_map = None
        self._dense_pf_active_map = {}
        if getattr(self, "ctx", None):
            rc = self.lib.nc16_v7_dense_prefetch_reset(self.ctx)
            if rc != 0:
                err = self.lib.nc16_v7_repack_last_error().decode()
                raise RuntimeError(f"dense_prefetch_reset rc={rc}: {err}")

    def dense_prefetch_group_count(self) -> int:
        if not getattr(self, "ctx", None):
            return 0
        return int(self.lib.nc16_v7_dense_prefetch_group_count(self.ctx))

    def dense_prefetch_group_info(self, group_idx: int) -> Dict[str, int]:
        n_tot = ctypes.c_uint32(0)
        k_val = ctypes.c_uint32(0)
        n_tile = ctypes.c_uint32(0)
        k_chunk = ctypes.c_uint32(0)
        k_blk = ctypes.c_uint32(0)
        n_nt = ctypes.c_uint32(0)
        n_kt = ctypes.c_uint32(0)
        rc = self.lib.nc16_v7_dense_prefetch_group_info(
            self.ctx,
            int(group_idx),
            ctypes.byref(n_tot),
            ctypes.byref(k_val),
            ctypes.byref(n_tile),
            ctypes.byref(k_chunk),
            ctypes.byref(k_blk),
            ctypes.byref(n_nt),
            ctypes.byref(n_kt),
        )
        if rc != 0:
            raise RuntimeError(f"dense_prefetch_group_info({group_idx}) rc={rc}")
        return {
            "N_tot": int(n_tot.value),
            "K": int(k_val.value),
            "n_tile": int(n_tile.value),
            "k_chunk": int(k_chunk.value),
            "k_blk": int(k_blk.value),
            "n_nt": int(n_nt.value),
            "n_kt": int(n_kt.value),
        }

    def dense_prefetch_copy_b(
        self, group_idx: int, ki: int, ni: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        info = self.dense_prefetch_group_info(group_idx)
        b_half = (info["n_tile"] // 2) * (info["k_chunk"] // 8) * 9
        b_ev = np.empty(b_half, dtype=np.uint8)
        b_od = np.empty(b_half, dtype=np.uint8)
        u8p = ctypes.POINTER(ctypes.c_uint8)
        rc = self.lib.nc16_v7_dense_prefetch_copy_b(
            self.ctx,
            int(group_idx),
            int(ki),
            int(ni),
            b_ev.ctypes.data_as(u8p),
            b_od.ctypes.data_as(u8p),
        )
        if rc != 0:
            raise RuntimeError(
                f"dense_prefetch_copy_b(group={group_idx}, ki={ki}, ni={ni}) rc={rc}"
            )
        return b_ev, b_od

    def _get_dense4k_plan(
        self, drv: XdnaNpuPrefillDriver, M: int, N_tot: int, K: int
    ) -> Optional[tuple]:
        """Resolves a prebuilt #1078 0-ERT VShare BF16-C dense kernel for (M, N_tot, K).
        Hard-fails for M >= 1024 if required .xdna kernel is missing (zero silent fallback!)."""
        if M < 1024:
            return None
        key = (M, N_tot, K)
        if key in self._dense4k_plan_cache:
            return self._dense4k_plan_cache[key]
        kdir = REPO_ROOT / "runtime" / "build" / "npu_kernels"
        n_tile, k_chunk, k_blk = _dense4k_tile_params(N_tot, K)

        # Choose tightest prebuilt m_chunk >= M (or largest <= M for multi-chunk)
        cand_ms = [2048, 4096, 16384, 32768, 49152]
        avail = [
            mc for mc in cand_ms
            if (kdir / f"nc16_4k_dense_m{mc}_n{n_tile}_k{k_chunk}.xdna").is_file()
        ]
        if not avail:
            raise RuntimeError(
                f"missing required 4k dense .xdna kernel for n{n_tile}_k{k_chunk} in {kdir}"
            )
        chosen = None
        for mc in avail:
            if mc >= M:
                chosen = mc
                break
        if chosen is None:
            chosen = avail[-1]
        # Avoid >1.5x M padding waste when an exact smaller chunk divides better
        if chosen > M and len(avail) >= 2:
            for mc in reversed(avail):
                if mc <= M and M % mc == 0:
                    chosen = mc
                    break
        name = f"nc16_4k_dense_m{chosen}_n{n_tile}_k{k_chunk}"
        hal = drv._ensure_hal()
        kh = hal.load_kernel(kdir / f"{name}.xdna", name)
        plan = (chosen, n_tile, k_chunk, k_blk, kh)
        self._dense4k_plan_cache[key] = plan
        return plan

    def _get_dense_out(self, M: int, N_tot: int, out_slot: Optional[int]) -> np.ndarray:
        if out_slot is None:
            return np.empty((M, N_tot), dtype=np.float32)
        need = int(M) * int(N_tot)
        buf = self._dense_out_pool.get(out_slot)
        if buf is None or buf.size < need:
            buf = np.empty(need, dtype=np.float32)
            self._dense_out_pool[out_slot] = buf
        return buf[:need].reshape(M, N_tot)

    def bf16_round_f32(self, x: np.ndarray, inplace: bool = False) -> np.ndarray:
        a = x if (x.dtype == np.float32 and x.flags.c_contiguous) else np.ascontiguousarray(x, dtype=np.float32)
        dst = a if inplace else np.empty_like(a)
        f32p = ctypes.POINTER(ctypes.c_float)
        rc = self.lib.nc16_v7_bf16_round_f32(
            self.ctx, a.ctypes.data_as(f32p), dst.ctypes.data_as(f32p), int(a.size)
        )
        if rc != 0:
            raise RuntimeError(f"bf16_round_f32 rc={rc}")
        return dst

    def run_dense_linear_npu(
        self,
        drv: XdnaNpuPrefillDriver,
        xdna_ctx: int,
        x_f32: np.ndarray,
        weight_names: Sequence[str],
        out_slot: Optional[int] = None,
    ) -> np.ndarray:
        """Zero-Python-overhead C++ dense decode + direct BF16->BFP16EBS8 pack +
        async-pipelined AIE2P GEMM (automatically upgrades to #1078 0-ERT VShare
        BF16-C nc16_4k_dense_* for M>=1024!)."""
        x_a = x_f32 if (x_f32.dtype == np.float32 and x_f32.flags.c_contiguous) else np.ascontiguousarray(x_f32, dtype=np.float32)
        M, K = int(x_a.shape[0]), int(x_a.shape[1])
        N_tot = 0
        for wn in weight_names:
            sn, sk = self.dense_shape(wn)
            assert sk == K, f"dense K mismatch for {wn}: {sk} != {K}"
            N_tot += sn

        plan4k = self._get_dense4k_plan(drv, M, N_tot, K)
        if plan4k is not None:
            m_chunk, n_tile, k_chunk, k_blk, kh_4k = plan4k
            y_out = self._get_dense_out(M, N_tot, out_slot)
            disp = ctypes.c_uint64(0)
            if self._dense_pf_active_map:
                w_key = tuple(weight_names)
                if w_key not in self._dense_pf_active_map:
                    raise RuntimeError(
                        f"dense_prefetch active but missing group {w_key}; refusing silent fallback"
                    )
                g_idx = self._dense_pf_active_map[w_key]
                rc = self.lib.nc16_v7_run_dense_linear_npu_4k_prepacked(
                    self.ctx,
                    int(g_idx),
                    x_a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    M,
                    K,
                    m_chunk,
                    n_tile,
                    k_chunk,
                    k_blk,
                    ctypes.c_void_p(kh_4k),
                    str(XDNA_HAL_SO).encode(),
                    ctypes.c_void_p(xdna_ctx),
                    y_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    ctypes.byref(disp),
                )
                if rc != 0:
                    err = self.lib.nc16_v7_repack_last_error().decode()
                    raise RuntimeError(
                        f"run_dense_linear_npu_4k_prepacked({weight_names}, group={g_idx}) rc={rc}: {err}"
                    )
                return y_out
            n_w = len(weight_names)
            w_arr = (ctypes.c_char_p * n_w)(*[w.encode() for w in weight_names])
            rc = self.lib.nc16_v7_run_dense_linear_npu_4k(
                self.ctx,
                w_arr,
                n_w,
                x_a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                M,
                K,
                m_chunk,
                n_tile,
                k_chunk,
                k_blk,
                ctypes.c_void_p(kh_4k),
                str(XDNA_HAL_SO).encode(),
                ctypes.c_void_p(xdna_ctx),
                y_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.byref(disp),
            )
            if rc != 0:
                err = self.lib.nc16_v7_repack_last_error().decode()
                raise RuntimeError(f"run_dense_linear_npu_4k({weight_names}) rc={rc}: {err}")
            return y_out

        plan_key = (M, N_tot, K)
        plan = self._dense_plan_cache.get(plan_key)
        if plan is None:
            k_blk = 256
            n_tile = 1024 if N_tot >= 1024 else 512
            N_pad = ((N_tot + n_tile - 1) // n_tile) * n_tile
            K_pad = ((K + k_blk - 1) // k_blk) * k_blk
            k_chunk = K_pad if K_pad <= 4096 else 4096
            if K_pad % k_chunk != 0:
                K_pad = ((K_pad + k_chunk - 1) // k_chunk) * k_chunk
            n_nt = N_pad // n_tile

            if M <= 64:
                m_chunk = 64
            elif M <= 128:
                m_chunk = 128
            elif M <= 256:
                m_chunk = 256
            elif M <= 512 and n_nt >= 3:
                m_chunk = 256
            elif M <= 512:
                m_chunk = 512
            else:
                m_chunk = 2048 if M >= 1024 else 512
            max_nb = 4 if m_chunk <= 256 else 1

            hal = drv._ensure_hal()
            g_n0 = []
            g_nb = []
            g_khs = []
            ni = 0
            while ni < n_nt:
                nb = min(max_nb, n_nt - ni)
                elf, k_sym = drv.kernel_cache.get_large_m_gemm_elf(
                    M=m_chunk, N_tile=n_tile, K=k_chunk, n_nb=nb, k_blk=k_blk
                )
                kh = hal.load_kernel(elf, k_sym)
                g_n0.append(ni)
                g_nb.append(nb)
                g_khs.append(kh)
                ni += nb

            n_g = len(g_n0)
            n0_arr = (ctypes.c_uint32 * n_g)(*g_n0)
            nb_arr = (ctypes.c_uint32 * n_g)(*g_nb)
            kh_arr = (ctypes.c_void_p * n_g)(*[ctypes.c_void_p(k) for k in g_khs])
            plan = (m_chunk, n_tile, k_chunk, k_blk, n_g, n0_arr, nb_arr, kh_arr)
            self._dense_plan_cache[plan_key] = plan
        else:
            m_chunk, n_tile, k_chunk, k_blk, n_g, n0_arr, nb_arr, kh_arr = plan

        n_w = len(weight_names)
        w_arr = (ctypes.c_char_p * n_w)(*[w.encode() for w in weight_names])
        y_out = self._get_dense_out(M, N_tot, out_slot)
        disp = ctypes.c_uint64(0)
        rc = self.lib.nc16_v7_run_dense_linear_npu(
            self.ctx,
            w_arr,
            n_w,
            x_a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            M,
            K,
            m_chunk,
            n_tile,
            k_chunk,
            k_blk,
            n_g,
            n0_arr,
            nb_arr,
            kh_arr,
            str(XDNA_HAL_SO).encode(),
            ctypes.c_void_p(xdna_ctx),
            y_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.byref(disp),
        )
        if rc != 0:
            err = self.lib.nc16_v7_repack_last_error().decode()
            raise RuntimeError(f"run_dense_linear_npu({weight_names}) rc={rc}: {err}")
        return y_out

    def pack_dsa_kv_fp8(self, k_f32: np.ndarray, v_f32: np.ndarray) -> np.ndarray:
        ka = np.ascontiguousarray(k_f32, dtype=np.float32)
        va = np.ascontiguousarray(v_f32, dtype=np.float32)
        n_tok = int(ka.shape[0])
        out = np.empty((n_tok, 512), dtype=np.uint8)
        rc = self.lib.nc16_v7_pack_dsa_kv_fp8(
            ka.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            va.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            n_tok,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        if rc != 0:
            raise RuntimeError(f"pack_dsa_kv_fp8 rc={rc}")
        return out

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

    def moe_prefetch_start(
        self,
        moe_idx: int,
        top_ids: np.ndarray,
        top_w: np.ndarray,
        xdna_ctx: int,
    ) -> None:
        ids_i32 = np.ascontiguousarray(top_ids, dtype=np.int32)
        w_f32 = np.ascontiguousarray(top_w, dtype=np.float32)
        n_tok, topk = ids_i32.shape
        rc = self.lib.nc16_v7_moe_prefetch_start(
            self.ctx,
            int(moe_idx),
            ids_i32.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            w_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(n_tok),
            int(topk),
            str(XDNA_HAL_SO).encode(),
            ctypes.c_void_p(xdna_ctx),
        )
        if rc != 0:
            err = self.lib.nc16_v7_repack_last_error().decode()
            raise RuntimeError(f"moe_prefetch_start(moe={moe_idx}) rc={rc}: {err}")

    def moe_run_prefetched(
        self,
        h_lat: np.ndarray,
        clamp_relu2: float,
        xdna_ctx: int,
        kh_w1_m64: int,
        kh_w2_m64: int,
        kh_w1_m256: int = 0,
        kh_w2_m256: int = 0,
    ) -> Tuple[np.ndarray, _MoeLayerStatsC]:
        h_f32 = np.ascontiguousarray(h_lat, dtype=np.float32)
        n_tok = int(h_f32.shape[0])
        out = np.empty((n_tok, 768), dtype=np.float32)
        st = _MoeLayerStatsC()
        rc = self.lib.nc16_v7_moe_run_prefetched(
            self.ctx,
            h_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_float(float(clamp_relu2)),
            ctypes.c_void_p(xdna_ctx),
            ctypes.c_void_p(kh_w1_m64),
            ctypes.c_void_p(kh_w2_m64),
            ctypes.c_void_p(kh_w1_m256) if kh_w1_m256 else ctypes.c_void_p(0),
            ctypes.c_void_p(kh_w2_m256) if kh_w2_m256 else ctypes.c_void_p(0),
            ctypes.byref(st),
        )
        if rc != 0:
            err = self.lib.nc16_v7_repack_last_error().decode()
            raise RuntimeError(f"moe_run_prefetched rc={rc}: {err}")
        return out, st

    def moe_prefetch_cancel(self) -> None:
        if getattr(self, "ctx", None):
            self.lib.nc16_v7_moe_prefetch_cancel(self.ctx)

    def run_moe_layer_npu_fast(
        self,
        moe_idx: int,
        top_ids: np.ndarray,
        top_w: np.ndarray,
        h_lat: np.ndarray,
        clamp_relu2: float,
        xdna_ctx: int,
        kh_w1_gemm: int,
        kh_w2_gemm: int,
    ) -> Tuple[np.ndarray, _MoeLayerStatsC]:
        ids_i32 = np.ascontiguousarray(top_ids, dtype=np.int32)
        w_f32 = np.ascontiguousarray(top_w, dtype=np.float32)
        h_f32 = np.ascontiguousarray(h_lat, dtype=np.float32)
        n_tok, topk = ids_i32.shape
        out = np.empty((n_tok, 768), dtype=np.float32)
        st = _MoeLayerStatsC()
        rc = self.lib.nc16_v7_run_moe_layer_npu_fast(
            self.ctx,
            int(moe_idx),
            ids_i32.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            w_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(n_tok),
            int(topk),
            h_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_float(float(clamp_relu2)),
            str(XDNA_HAL_SO).encode(),
            ctypes.c_void_p(xdna_ctx),
            ctypes.c_void_p(kh_w1_gemm),
            ctypes.c_void_p(kh_w2_gemm),
            ctypes.byref(st),
        )
        if rc != 0:
            err = self.lib.nc16_v7_repack_last_error().decode()
            raise RuntimeError(f"run_moe_layer_npu_fast(moe={moe_idx}) rc={rc}: {err}")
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

    def hc_read_rmsnorm(
        self, streams: np.ndarray, read_logit: np.ndarray, norm_w: np.ndarray, rms_eps: float = 1e-5
    ) -> np.ndarray:
        f32p = ctypes.POINTER(ctypes.c_float)
        st = np.ascontiguousarray(streams, dtype=np.float32)
        rl = np.ascontiguousarray(read_logit, dtype=np.float32)
        nw = np.ascontiguousarray(norm_w, dtype=np.float32)
        L = int(st.shape[0])
        out = np.empty((L, 3072), dtype=np.float32)
        rc = self.lib.nc16_v7_hc_read_rmsnorm_f32(
            self.ctx, st.ctypes.data_as(f32p), rl.ctypes.data_as(f32p),
            nw.ctypes.data_as(f32p), L, ctypes.c_float(float(rms_eps)),
            out.ctypes.data_as(f32p),
        )
        if rc != 0:
            raise RuntimeError(f"hc_read_rmsnorm rc={rc}")
        return out

    def hc_write_inplace(
        self, streams: np.ndarray, upd: np.ndarray, write_logit: np.ndarray,
        ret_logit: np.ndarray, max_forget: float = 0.1
    ) -> np.ndarray:
        f32p = ctypes.POINTER(ctypes.c_float)
        st = streams if (streams.dtype == np.float32 and streams.flags.c_contiguous) else np.ascontiguousarray(streams, dtype=np.float32)
        u = np.ascontiguousarray(upd, dtype=np.float32)
        wl = np.ascontiguousarray(write_logit, dtype=np.float32)
        rt = np.ascontiguousarray(ret_logit, dtype=np.float32)
        L = int(st.shape[0])
        rc = self.lib.nc16_v7_hc_write_f32(
            self.ctx, st.ctypes.data_as(f32p), u.ctypes.data_as(f32p),
            wl.ctypes.data_as(f32p), rt.ctypes.data_as(f32p), L,
            ctypes.c_float(float(max_forget)),
        )
        if rc != 0:
            raise RuntimeError(f"hc_write rc={rc}")
        return st

    def hc_write_read_rmsnorm_inplace(
        self, streams: np.ndarray, upd: np.ndarray, write_logit: np.ndarray,
        ret_logit: np.ndarray, read_logit: np.ndarray, norm_w: np.ndarray,
        max_forget: float = 0.1, rms_eps: float = 1e-5
    ) -> Tuple[np.ndarray, np.ndarray]:
        f32p = ctypes.POINTER(ctypes.c_float)
        st = streams if (streams.dtype == np.float32 and streams.flags.c_contiguous) else np.ascontiguousarray(streams, dtype=np.float32)
        u = np.ascontiguousarray(upd, dtype=np.float32)
        wl = np.ascontiguousarray(write_logit, dtype=np.float32)
        rt = np.ascontiguousarray(ret_logit, dtype=np.float32)
        rl = np.ascontiguousarray(read_logit, dtype=np.float32)
        nw = np.ascontiguousarray(norm_w, dtype=np.float32)
        L = int(st.shape[0])
        xn = np.empty((L, 3072), dtype=np.float32)
        rc = self.lib.nc16_v7_hc_write_read_rmsnorm_f32(
            self.ctx, st.ctypes.data_as(f32p), u.ctypes.data_as(f32p),
            wl.ctypes.data_as(f32p), rt.ctypes.data_as(f32p),
            rl.ctypes.data_as(f32p), nw.ctypes.data_as(f32p),
            L, ctypes.c_float(float(max_forget)), ctypes.c_float(float(rms_eps)),
            xn.ctypes.data_as(f32p),
        )
        if rc != 0:
            raise RuntimeError(f"hc_write_read_rmsnorm rc={rc}")
        return st, xn

    def router_top10(
        self, logits: np.ndarray, biases: np.ndarray, route_scale: float = 3.16
    ) -> Tuple[np.ndarray, np.ndarray]:
        f32p = ctypes.POINTER(ctypes.c_float)
        lg = np.ascontiguousarray(logits, dtype=np.float32)
        bi = np.ascontiguousarray(biases, dtype=np.float32)
        L = int(lg.shape[0])
        ids = np.empty((L, 10), dtype=np.int32)
        wts = np.empty((L, 10), dtype=np.float32)
        rc = self.lib.nc16_v7_router_top10_f32(
            self.ctx, lg.ctypes.data_as(f32p), bi.ctypes.data_as(f32p),
            L, ctypes.c_float(float(route_scale)),
            ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            wts.ctypes.data_as(f32p),
        )
        if rc != 0:
            raise RuntimeError(f"router_top10 rc={rc}")
        return ids, wts

    def clamped_relu2_inplace(self, x: np.ndarray, clamp_val: float = 16.0) -> np.ndarray:
        a = x if (x.dtype == np.float32 and x.flags.c_contiguous) else np.ascontiguousarray(x, dtype=np.float32)
        rc = self.lib.nc16_v7_clamped_relu2_f32(
            self.ctx, a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(a.size), ctypes.c_float(float(clamp_val)),
        )
        if rc != 0:
            raise RuntimeError(f"clamped_relu2 rc={rc}")
        return a

    def pack_gdp_inputs_proj_into_ptr(
        self, L: int, proj: np.ndarray,
        cw_v: np.ndarray, cw_k: np.ndarray, cw_q: np.ndarray,
        a_log: np.ndarray, dt_bias: np.ndarray, o_norm: np.ndarray,
        dst_host_ptr: int,
    ) -> int:
        f32p = ctypes.POINTER(ctypes.c_float)
        u8p = ctypes.POINTER(ctypes.c_uint8)
        bad_mask = ctypes.c_uint32(0)
        rc = self.lib.nc16_v7_pack_gdp_inputs_proj(
            self.ctx, int(L),
            proj.ctypes.data_as(f32p),
            cw_v.ctypes.data_as(f32p),
            cw_k.ctypes.data_as(f32p),
            cw_q.ctypes.data_as(f32p),
            a_log.ctypes.data_as(f32p),
            dt_bias.ctypes.data_as(f32p),
            o_norm.ctypes.data_as(f32p),
            ctypes.cast(ctypes.c_void_p(int(dst_host_ptr)), u8p),
            ctypes.byref(bad_mask),
        )
        if rc != 0:
            raise RuntimeError(f"pack_gdp_inputs_proj rc={rc}")
        return int(bad_mask.value)

    def pack_gdp_inputs_proj_warm_into_ptr(
        self, L: int, proj: np.ndarray,
        cw_v: np.ndarray, cw_k: np.ndarray, cw_q: np.ndarray,
        a_log: np.ndarray, dt_bias: np.ndarray, o_norm: np.ndarray,
        S_init: np.ndarray, cv_init: np.ndarray, ck_init: np.ndarray, cq_init: np.ndarray,
        dst_host_ptr: int,
    ) -> int:
        f32p = ctypes.POINTER(ctypes.c_float)
        u8p = ctypes.POINTER(ctypes.c_uint8)
        bad_mask = ctypes.c_uint32(0)
        rc = self.lib.nc16_v7_pack_gdp_inputs_proj_warm(
            self.ctx, int(L),
            proj.ctypes.data_as(f32p),
            cw_v.ctypes.data_as(f32p),
            cw_k.ctypes.data_as(f32p),
            cw_q.ctypes.data_as(f32p),
            a_log.ctypes.data_as(f32p),
            dt_bias.ctypes.data_as(f32p),
            o_norm.ctypes.data_as(f32p),
            S_init.ctypes.data_as(f32p),
            cv_init.ctypes.data_as(f32p),
            ck_init.ctypes.data_as(f32p),
            cq_init.ctypes.data_as(f32p),
            ctypes.cast(ctypes.c_void_p(int(dst_host_ptr)), u8p),
            ctypes.byref(bad_mask),
        )
        if rc != 0:
            raise RuntimeError(f"pack_gdp_inputs_proj_warm rc={rc}")
        return int(bad_mask.value)

    def gdp_recurrence_proj_f32(
        self,
        head_ids: np.ndarray,
        proj: np.ndarray,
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
        n_tok = int(proj.shape[0])
        hids = np.ascontiguousarray(head_ids, dtype=np.int32)
        nh = int(hids.size)
        f32p = ctypes.POINTER(ctypes.c_float)
        y_out = np.empty((n_tok, nh, 64), dtype=np.float32)
        do_ckpt = 0 < int(ckpt_after_step) <= n_tok
        cS = np.empty_like(S) if do_ckpt else None
        ccv = np.empty_like(cv) if do_ckpt else None
        cck = np.empty_like(ck) if do_ckpt else None
        ccq = np.empty_like(cq) if do_ckpt else None
        rc = self.lib.nc16_v7_gdp_recurrence_proj_f32(
            self.ctx, n_tok, hids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), nh,
            proj.ctypes.data_as(f32p),
            cw_v.ctypes.data_as(f32p), cw_k.ctypes.data_as(f32p), cw_q.ctypes.data_as(f32p),
            a_log.ctypes.data_as(f32p), dt_bias.ctypes.data_as(f32p), o_norm.ctypes.data_as(f32p),
            S.ctypes.data_as(f32p), cv.ctypes.data_as(f32p), ck.ctypes.data_as(f32p), cq.ctypes.data_as(f32p),
            int(ckpt_after_step) if do_ckpt else 0,
            cS.ctypes.data_as(f32p) if do_ckpt else ctypes.cast(0, f32p),
            ccv.ctypes.data_as(f32p) if do_ckpt else ctypes.cast(0, f32p),
            cck.ctypes.data_as(f32p) if do_ckpt else ctypes.cast(0, f32p),
            ccq.ctypes.data_as(f32p) if do_ckpt else ctypes.cast(0, f32p),
            y_out.ctypes.data_as(f32p),
        )
        if rc != 0:
            raise RuntimeError(f"gdp_recurrence_proj_f32 rc={rc}")
        return y_out, ((cS, ccv, cck, ccq) if do_ckpt else None)

    def pack_gdp_inputs_into_ptr(
        self, L: int, v_raw: np.ndarray, k_raw: np.ndarray, q_raw: np.ndarray,
        gate: np.ndarray, beta_in: np.ndarray, decay_in: np.ndarray,
        cw_v: np.ndarray, cw_k: np.ndarray, cw_q: np.ndarray,
        a_log: np.ndarray, dt_bias: np.ndarray, o_norm: np.ndarray,
        dst_host_ptr: int,
    ) -> None:
        f32p = ctypes.POINTER(ctypes.c_float)
        u8p = ctypes.POINTER(ctypes.c_uint8)
        rc = self.lib.nc16_v7_pack_gdp_inputs(
            self.ctx, int(L),
            np.ascontiguousarray(v_raw, dtype=np.float32).ctypes.data_as(f32p),
            np.ascontiguousarray(k_raw, dtype=np.float32).ctypes.data_as(f32p),
            np.ascontiguousarray(q_raw, dtype=np.float32).ctypes.data_as(f32p),
            np.ascontiguousarray(gate, dtype=np.float32).ctypes.data_as(f32p),
            np.ascontiguousarray(beta_in, dtype=np.float32).ctypes.data_as(f32p),
            np.ascontiguousarray(decay_in, dtype=np.float32).ctypes.data_as(f32p),
            np.ascontiguousarray(cw_v, dtype=np.float32).ctypes.data_as(f32p),
            np.ascontiguousarray(cw_k, dtype=np.float32).ctypes.data_as(f32p),
            np.ascontiguousarray(cw_q, dtype=np.float32).ctypes.data_as(f32p),
            np.ascontiguousarray(a_log, dtype=np.float32).ctypes.data_as(f32p),
            np.ascontiguousarray(dt_bias, dtype=np.float32).ctypes.data_as(f32p),
            np.ascontiguousarray(o_norm, dtype=np.float32).ctypes.data_as(f32p),
            ctypes.cast(ctypes.c_void_p(int(dst_host_ptr)), u8p),
        )
        if rc != 0:
            raise RuntimeError(f"pack_gdp_inputs rc={rc}")

    def unpack_gdp_outputs_from_ptr(
        self, L: int, src_host_ptr: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        f32p = ctypes.POINTER(ctypes.c_float)
        u8p = ctypes.POINTER(ctypes.c_uint8)
        y_out = np.empty((L, 24, 64), dtype=np.float32)
        S_out = np.empty((24, 128, 64), dtype=np.float32)
        rc = self.lib.nc16_v7_unpack_gdp_outputs(
            self.ctx, int(L),
            ctypes.cast(ctypes.c_void_p(int(src_host_ptr)), u8p),
            y_out.ctypes.data_as(f32p),
            S_out.ctypes.data_as(f32p),
        )
        if rc != 0:
            raise RuntimeError(f"unpack_gdp_outputs rc={rc}")
        return y_out, S_out

    def rmsnorm_bf16(self, x: np.ndarray, norm_w: np.ndarray, rms_eps: float = 1e-5) -> np.ndarray:
        f32p = ctypes.POINTER(ctypes.c_float)
        xa = np.ascontiguousarray(x, dtype=np.float32)
        nw = np.ascontiguousarray(norm_w, dtype=np.float32)
        L, D = int(xa.shape[0]), int(xa.shape[1])
        out = np.empty((L, D), dtype=np.float32)
        rc = self.lib.nc16_v7_rmsnorm_bf16_f32(
            self.ctx, xa.ctypes.data_as(f32p), nw.ctypes.data_as(f32p),
            L, D, ctypes.c_float(float(rms_eps)), out.ctypes.data_as(f32p),
        )
        if rc != 0:
            raise RuntimeError(f"rmsnorm_bf16 rc={rc}")
        return out

    def bf16_add_hc_write_inplace(
        self, streams: np.ndarray, a: np.ndarray, b: np.ndarray,
        write_logit: np.ndarray, ret_logit: np.ndarray, max_forget: float = 0.1
    ) -> np.ndarray:
        f32p = ctypes.POINTER(ctypes.c_float)
        st = streams if (streams.dtype == np.float32 and streams.flags.c_contiguous) else np.ascontiguousarray(streams, dtype=np.float32)
        aa = np.ascontiguousarray(a, dtype=np.float32)
        bb = np.ascontiguousarray(b, dtype=np.float32)
        wl = np.ascontiguousarray(write_logit, dtype=np.float32)
        rt = np.ascontiguousarray(ret_logit, dtype=np.float32)
        L = int(st.shape[0])
        rc = self.lib.nc16_v7_bf16_add_hc_write_f32(
            self.ctx, st.ctypes.data_as(f32p), aa.ctypes.data_as(f32p),
            bb.ctypes.data_as(f32p), wl.ctypes.data_as(f32p), rt.ctypes.data_as(f32p),
            L, ctypes.c_float(float(max_forget)),
        )
        if rc != 0:
            raise RuntimeError(f"bf16_add_hc_write rc={rc}")
        return st

    def pack_dsa_q_into_ptr(
        self, Q: np.ndarray, L_real: int, L_pad: int, q_scale: float, dst_host_ptr: int
    ) -> None:
        qa = np.ascontiguousarray(Q, dtype=np.float32)
        rc = self.lib.nc16_v7_pack_dsa_q(
            self.ctx,
            qa.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(L_real),
            int(L_pad),
            ctypes.c_float(float(q_scale)),
            ctypes.cast(ctypes.c_void_p(int(dst_host_ptr)), ctypes.POINTER(ctypes.c_uint8)),
        )
        if rc != 0:
            raise RuntimeError(f"pack_dsa_q rc={rc}")

    def pack_dsa_kv_causal_into_ptr(
        self, K: np.ndarray, V: np.ndarray, L_real: int, L_pad: int, dst_host_ptr: int
    ) -> None:
        ka = np.ascontiguousarray(K, dtype=np.float32)
        va = np.ascontiguousarray(V, dtype=np.float32)
        rc = self.lib.nc16_v7_pack_dsa_kv_causal(
            self.ctx,
            ka.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            va.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(L_real),
            int(L_pad),
            ctypes.cast(ctypes.c_void_p(int(dst_host_ptr)), ctypes.POINTER(ctypes.c_uint8)),
        )
        if rc != 0:
            raise RuntimeError(f"pack_dsa_kv_causal rc={rc}")

    def pack_dsa_kv_window_into_ptr(
        self, K: np.ndarray, V: np.ndarray, total_kv_len: int, q_start: int, L_pad: int, dst_host_ptr: int
    ) -> None:
        ka = np.ascontiguousarray(K, dtype=np.float32)
        va = np.ascontiguousarray(V, dtype=np.float32)
        rc = self.lib.nc16_v7_pack_dsa_kv_window(
            self.ctx,
            ka.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            va.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(total_kv_len),
            int(q_start),
            int(L_pad),
            ctypes.cast(ctypes.c_void_p(int(dst_host_ptr)), ctypes.POINTER(ctypes.c_uint8)),
        )
        if rc != 0:
            raise RuntimeError(f"pack_dsa_kv_window rc={rc}")

    def unpack_fast_dsa_o_from_ptr(
        self, src_host_ptr: int, L_pad: int, L_real: int
    ) -> np.ndarray:
        out = np.empty((L_real, 16, 256), dtype=np.float32)
        rc = self.lib.nc16_v7_unpack_fast_dsa_o(
            self.ctx,
            ctypes.cast(ctypes.c_void_p(int(src_host_ptr)), ctypes.POINTER(ctypes.c_uint8)),
            int(L_pad),
            int(L_real),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if rc != 0:
            raise RuntimeError(f"unpack_fast_dsa_o rc={rc}")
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
    n_threads: int = 28,
    trace_tap: Optional[Dict[str, object]] = None,
) -> dict:
    """Runs real 72-sublayer pure-NPU prefill on v7.nc16 (/dev/accel/accel0 only).

    With `trace_tap` (dict) the #1018 Crystal-Ball tap records, per call:
    `trace_tap["expert_ids"][:, moe_idx, :] = router top-10 ids` (pre-allocated
    by the caller, shape [L, 28, 10] uint16) and sets `trace_tap["h_block"]` to
    the final per-token hidden states [L, 3072] float32 via the model's exact
    wide_residual_readout."""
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
        elf_w1, sym_w1 = drv.kernel_cache.get_large_m_gemm_elf(
            M=64, N_tile=1024, K=768, n_nb=4, k_blk=256
        )
        elf_w2, sym_w2 = drv.kernel_cache.get_large_m_gemm_elf(
            M=64, N_tile=1024, K=4096, n_nb=1, k_blk=256
        )
        kh_w1 = hal.load_kernel(elf_w1, sym_w1)
        kh_w2 = hal.load_kernel(elf_w2, sym_w2)
        elf_w1_256, sym_w1_256 = drv.kernel_cache.get_large_m_gemm_elf(
            M=256, N_tile=1024, K=768, n_nb=4, k_blk=256
        )
        elf_w2_256, sym_w2_256 = drv.kernel_cache.get_large_m_gemm_elf(
            M=256, N_tile=1024, K=4096, n_nb=1, k_blk=256
        )
        kh_w1_256 = hal.load_kernel(elf_w1_256, sym_w1_256)
        kh_w2_256 = hal.load_kernel(elf_w2_256, sym_w2_256)
        if not kh_w1_256 or not kh_w2_256:
            raise RuntimeError(
                f"failed to load required M=256 MoE GEMM kernels: {elf_w1_256}, {elf_w2_256}"
            )
        xdna_ctx_ptr = hal._handle if isinstance(hal._handle, int) else int(hal._handle.value)
        # Bind async dispatch/wait on hal._lib for overlapping CPU GDP bad_heads with NPU GDP!
        _hlib = hal._lib
        _vp = ctypes.c_void_p
        _u64p = ctypes.POINTER(ctypes.c_uint64)
        _u32p = ctypes.POINTER(ctypes.c_uint32)
        _hlib.nc16_xdna_dispatch_async.argtypes = [
            _vp, _vp, ctypes.POINTER(_vp), _u64p, _u64p, _u32p,
            ctypes.c_uint32, ctypes.c_int, _u64p,
        ]
        _hlib.nc16_xdna_dispatch_async.restype = ctypes.c_int
        _hlib.nc16_xdna_wait_signal.argtypes = [_vp, ctypes.c_uint64]
        _hlib.nc16_xdna_wait_signal.restype = ctypes.c_int
        _hlib.nc16_xdna_invalidate_buffer.argtypes = [_vp, ctypes.c_uint64, ctypes.c_uint64]
        _hlib.nc16_xdna_invalidate_buffer.restype = ctypes.c_int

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
        emb = repack.bf16_round_f32(repack.read_embeddings_f32(prompt_ids[start_pos:]), inplace=True)
        streams = np.stack([emb, emb, emb], axis=1)  # [computed, 3, 3072]

        all_heads_i32 = np.arange(24, dtype=np.int32)
        moe_dispatches_cpp = 0

        def _run_gdp_layer(x_norm: np.ndarray, sub_idx: int, gdp_idx: int) -> np.ndarray:
            p = f"layers.{sub_idx}.attention."
            proj = repack.run_dense_linear_npu(
                drv,
                xdna_ctx_ptr,
                x_norm,
                [
                    p + "wo_gate.weight",
                    p + "wv.weight",
                    p + "wk.weight",
                    p + "wq.weight",
                    p + "w_beta.weight",
                    p + "w_decay.weight",
                ],
                out_slot=0,
            )

            L = x_norm.shape[0]
            cw_v = repack.dense_f32(p + "v_conv1d.weight").reshape(24, 3, 64, 4)
            cw_k = repack.dense_f32(p + "k_conv1d.weight").reshape(24, 3, 128, 4)
            cw_q = repack.dense_f32(p + "q_conv1d.weight").reshape(24, 128, 4)
            a_log = repack.dense_f32(p + "decay.A_log")
            dt_bias = repack.dense_f32(p + "decay.dt_bias")
            o_norm = repack.dense_f32(p + "o_norm.weight").reshape(24, 64)

            # Chunked NPU GDP across 4096/2048/512 buckets (cold first chunk + warm
            # state-carrying subsequent chunks -> ZERO CPU GDP tail for any L >= 512!).
            # Only bad_heads (overlapped with NPU!) and tiny <512 remainders use C++ AVX2.
            S_cur = np.ascontiguousarray(gdp_S[gdp_idx], dtype=np.float32)
            cv_cur = np.ascontiguousarray(gdp_cv[gdp_idx], dtype=np.float32)
            ck_cur = np.ascontiguousarray(gdp_ck[gdp_idx], dtype=np.float32)
            cq_cur = np.ascontiguousarray(gdp_cq[gdp_idx], dtype=np.float32)
            y_parts: List[np.ndarray] = []
            pos = 0
            while pos < L:
                rem = L - pos
                is_warm = (start_pos > 0) or (pos > 0)
                L_chunk, elf_4k_gdp = _select_gdp_npu_chunk(
                    rem=rem,
                    pos=pos,
                    is_warm=is_warm,
                    want_ckpt=want_ckpt,
                    ckpt_rel=ckpt_rel,
                )
                if L_chunk == 0:
                    # Only <512 remainder or a <512 checkpoint-split prefix uses CPU tail.
                    if want_ckpt and pos < ckpt_rel < L and (L - ckpt_rel) >= 512:
                        seg_end = ckpt_rel
                        tail_ckpt = seg_end - pos
                    else:
                        seg_end = L
                        tail_ckpt = (ckpt_rel - pos) if (want_ckpt and ckpt_rel > pos) else 0
                    y_tail, c_res = repack.gdp_recurrence_proj_f32(
                        all_heads_i32, proj[pos:seg_end],
                        cw_v, cw_k, cw_q, a_log, dt_bias, o_norm,
                        S_cur, cv_cur, ck_cur, cq_cur, ckpt_after_step=tail_ckpt,
                    )
                    if c_res is not None:
                        ckpt_S[gdp_idx], ckpt_cv[gdp_idx], ckpt_ck[gdp_idx], ckpt_cq[gdp_idx] = c_res
                    y_parts.append(y_tail)
                    pos = seg_end
                    continue

                assert elf_4k_gdp is not None
                kh = hal.load_kernel(elf_4k_gdp, "nc16_gdp_fused_24core")

                hdr_pkts = 4 if is_warm else 1
                raw_bytes = 8 * 3 * (hdr_pkts + (L_chunk // gg.IN_TOKS_PER_PKT)) * gg.IN_PKT_BYTES
                out_pkts_per_head = (
                    L_chunk // (gg.GDP_CHUNK * gg.OUT_CHUNKS_PER_PKT)
                ) + gg.S_OUT_PKTS
                ys_bytes = gg.GDP_HEADS * out_pkts_per_head * gg.OUT_PKT_BYTES
                raw_buf = hal.get_scratch_buffer("gdp_raw", raw_bytes)
                ys_buf = hal.get_scratch_buffer("gdp_ys", ys_bytes)
                proj_seg = np.ascontiguousarray(proj[pos : pos + L_chunk])
                if is_warm:
                    bad_mask = repack.pack_gdp_inputs_proj_warm_into_ptr(
                        L_chunk, proj_seg, cw_v, cw_k, cw_q, a_log, dt_bias, o_norm,
                        S_cur, cv_cur, ck_cur, cq_cur, raw_buf.host_ptr,
                    )
                else:
                    bad_mask = repack.pack_gdp_inputs_proj_into_ptr(
                        L_chunk, proj_seg, cw_v, cw_k, cw_q, a_log, dt_bias, o_norm,
                        raw_buf.host_ptr,
                    )
                bad_heads = np.array(
                    [h for h in range(24) if (bad_mask & (1 << h))], dtype=np.int32
                )
                _rb_h = raw_buf.handle if isinstance(raw_buf.handle, int) else int(raw_buf.handle.value)
                _ys_h = ys_buf.handle if isinstance(ys_buf.handle, int) else int(ys_buf.handle.value)
                _b_arr = (_vp * 2)(_vp(_rb_h), _vp(_ys_h))
                _o_arr = (ctypes.c_uint64 * 2)(0, 0)
                _l_arr = (ctypes.c_uint64 * 2)(raw_bytes, ys_bytes)
                _a_arr = (ctypes.c_uint32 * 2)(XDNA_ACCESS_READ, XDNA_ACCESS_WRITE)
                _sig = ctypes.c_uint64(0)
                _rc = _hlib.nc16_xdna_dispatch_async(
                    _vp(xdna_ctx_ptr), _vp(kh), _b_arr, _o_arr, _l_arr, _a_arr,
                    2, 1, ctypes.byref(_sig),
                )
                if _rc != 0:
                    raise RuntimeError(f"GDP dispatch_async failed rc={_rc}")

                yb_bad = Sb = cvb = ckb = cqb = None
                if bad_heads.size > 0:
                    Sb = np.ascontiguousarray(S_cur[bad_heads], dtype=np.float32)
                    cvb = np.ascontiguousarray(cv_cur[bad_heads], dtype=np.float32)
                    ckb = np.ascontiguousarray(ck_cur[bad_heads], dtype=np.float32)
                    cqb = np.ascontiguousarray(cq_cur[bad_heads], dtype=np.float32)
                    yb_bad, _ = repack.gdp_recurrence_proj_f32(
                        bad_heads, proj_seg,
                        cw_v, cw_k, cw_q, a_log, dt_bias, o_norm,
                        Sb, cvb, ckb, cqb, ckpt_after_step=0,
                    )

                _wrc = _hlib.nc16_xdna_wait_signal(_vp(xdna_ctx_ptr), _sig.value)
                if _wrc != 0:
                    raise RuntimeError(f"GDP wait_signal failed rc={_wrc}")
                _hlib.nc16_xdna_invalidate_buffer(_vp(_ys_h), 0, ys_bytes)

                y_npu, S_next = repack.unpack_gdp_outputs_from_ptr(L_chunk, ys_buf.host_ptr)
                cv_next = np.zeros((24, 3, 64, 3), dtype=np.float32)
                ck_next = np.zeros((24, 3, 128, 3), dtype=np.float32)
                cq_next = np.zeros((24, 128, 3), dtype=np.float32)
                for k_i in range(3):
                    src_t = pos + L_chunk - 3 + k_i
                    cv_next[:, :, :, k_i] = _bf16_round_f32(
                        proj[src_t, 1536 : 1536 + 4608].reshape(24, 3, 64)
                    )
                    ck_next[:, :, :, k_i] = _bf16_round_f32(
                        proj[src_t, 6144 : 6144 + 9216].reshape(24, 3, 128)
                    )
                    cq_next[:, :, k_i] = _bf16_round_f32(
                        proj[src_t, 15360 : 15360 + 3072].reshape(24, 128)
                    )

                if bad_heads.size > 0:
                    y_npu[:, bad_heads, :] = yb_bad
                    S_next[bad_heads] = Sb
                    cv_next[bad_heads] = cvb
                    ck_next[bad_heads] = ckb
                    cq_next[bad_heads] = cqb

                S_cur, cv_cur, ck_cur, cq_cur = S_next, cv_next, ck_next, cq_next
                y_parts.append(y_npu)
                pos += L_chunk
                if want_ckpt and ckpt_rel == pos:
                    ckpt_S[gdp_idx] = S_cur
                    ckpt_cv[gdp_idx] = cv_cur
                    ckpt_ck[gdp_idx] = ck_cur
                    ckpt_cq[gdp_idx] = cq_cur

            y_gdp = y_parts[0] if len(y_parts) == 1 else np.concatenate(y_parts, axis=0)
            gdp_S[gdp_idx] = S_cur
            gdp_cv[gdp_idx] = cv_cur
            gdp_ck[gdp_idx] = ck_cur
            gdp_cq[gdp_idx] = cq_cur

            del proj
            upd = repack.run_dense_linear_npu(
                drv, xdna_ctx_ptr, y_gdp.reshape(L, 1536), [p + "wo.weight"], out_slot=1
            )
            return upd

        def _run_dsa_layer(x_norm: np.ndarray, sub_idx: int, dsa_idx: int) -> np.ndarray:
            p = f"layers.{sub_idx}.attention."
            qkv = repack.run_dense_linear_npu(
                drv,
                xdna_ctx_ptr,
                x_norm,
                [p + "wq.weight", p + "wk.weight", p + "wv.weight"],
                out_slot=0,
            )

            L = x_norm.shape[0]
            Q = qkv[:, :4096].reshape(L, 16, 256)
            K_new = repack.bf16_round_f32(qkv[:, 4096 : 4096 + 256])
            V_new = repack.bf16_round_f32(qkv[:, 4096 + 256 : 4096 + 512])
            del qkv

            # Pack K_new, V_new into OCP FP8 E4M3FN for handoff in C++ (<0.2 ms)
            new_dsa_kv_fp8[dsa_idx] = repack.pack_dsa_kv_fp8(K_new, V_new)

            if start_pos == 0:
                # Cold causal DSA: run up to 2048 on NPU using pre-compiled 4K-fast
                # 0-ERT causal kernels (nc16_4k_dsa_{512,2048}.xdna) + C++ zero-copy
                # pack/unpack directly into XDNA BOs, and exact C++ causal sliding-2048
                # for any tail > 2048 (matching GPU DecodeContext::DispatchDsaMixer!).
                n_npu_tok = min(L, 2048)
                L_pad = 512 if n_npu_tok <= 512 else 2048
                elf_4k_dsa = REPO_ROOT / "runtime" / "build" / "npu_kernels" / f"nc16_4k_dsa_{L_pad}.xdna"
                q_bytes = (L_pad // 64) * 32 * 9216
                n_qb = L_pad // 64
                kv_bytes = n_qb * (n_qb + 1) * 18432
                o_bytes = L_pad * gd.O_TILE_BYTES
                q_buf = hal.get_scratch_buffer("dsa_q", q_bytes)
                kv_buf = hal.get_scratch_buffer("dsa_kv", kv_bytes)
                o_buf = hal.get_scratch_buffer("dsa_o", o_bytes)
                if not elf_4k_dsa.is_file():
                    raise RuntimeError(f"missing required 4k DSA kernel: {elf_4k_dsa}")
                kh = hal.load_kernel(elf_4k_dsa, "nc16_dsa_attn_fast_32core")
                repack.pack_dsa_q_into_ptr(
                    Q[:n_npu_tok], n_npu_tok, L_pad, 0.0625 * 1.4426950408889634, q_buf.host_ptr
                )
                repack.pack_dsa_kv_causal_into_ptr(
                    K_new[:n_npu_tok], V_new[:n_npu_tok], n_npu_tok, L_pad, kv_buf.host_ptr
                )
                hal.dispatch_sync(
                    kh, [q_buf, kv_buf, o_buf],
                    access_flags=[XDNA_ACCESS_READ, XDNA_ACCESS_READ, XDNA_ACCESS_WRITE],
                    lengths=[q_bytes, kv_bytes, o_bytes],
                )
                O_npu = repack.unpack_fast_dsa_o_from_ptr(o_buf.host_ptr, L_pad, n_npu_tok)
                if L > n_npu_tok:
                    # Run ALL tokens >= 2048 on NPU using sliding-2048 causal kernels
                    # (nc16_4k_dsa_{2048,512}_win.xdna) -> ZERO CPU DSA fallback!
                    o_parts = [O_npu]
                    q_pos = n_npu_tok
                    while q_pos < L:
                        rem = L - q_pos
                        w_pad = 512 if rem <= 512 else 2048
                        n_chunk = min(rem, w_pad)
                        elf_win = REPO_ROOT / "runtime" / "build" / "npu_kernels" / f"nc16_4k_dsa_{w_pad}_win.xdna"
                        if not elf_win.is_file():
                            raise RuntimeError(f"missing required sliding-window DSA kernel: {elf_win}")
                        kh_w = hal.load_kernel(elf_win, "nc16_dsa_attn_fast_32core")
                        wq_bytes = (w_pad // 64) * 32 * 9216
                        wkv_bytes = (w_pad // 64) * 66 * 18432
                        wo_bytes = w_pad * gd.O_TILE_BYTES
                        wq_buf = hal.get_scratch_buffer("dsa_q", wq_bytes)
                        wkv_buf = hal.get_scratch_buffer("dsa_kv", wkv_bytes)
                        wo_buf = hal.get_scratch_buffer("dsa_o", wo_bytes)
                        repack.pack_dsa_q_into_ptr(
                            Q[q_pos : q_pos + n_chunk], n_chunk, w_pad,
                            0.0625 * 1.4426950408889634, wq_buf.host_ptr,
                        )
                        repack.pack_dsa_kv_window_into_ptr(
                            K_new, V_new, L, q_pos, w_pad, wkv_buf.host_ptr
                        )
                        hal.dispatch_sync(
                            kh_w, [wq_buf, wkv_buf, wo_buf],
                            access_flags=[XDNA_ACCESS_READ, XDNA_ACCESS_READ, XDNA_ACCESS_WRITE],
                            lengths=[wq_bytes, wkv_bytes, wo_bytes],
                        )
                        o_parts.append(repack.unpack_fast_dsa_o_from_ptr(wo_buf.host_ptr, w_pad, n_chunk))
                        q_pos += n_chunk
                    O_attn = np.concatenate(o_parts, axis=0)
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

            upd = repack.run_dense_linear_npu(
                drv, xdna_ctx_ptr, O_attn.reshape(L, 4096), [p + "wo.weight"], out_slot=1
            )
            return upd

        # Helper to prefetch all dense weights for a block via POSIX_FADV_WILLNEED
        def _block_dense_names(sp) -> List[str]:
            bp = f"layers.{sp.sub_idx}."
            if sp.ltype == "mlp":
                return [
                    bp + "ffn_connection.reader.read_logit",
                    bp + "ffn_connection.writer.write_logit",
                    bp + "ffn_connection.writer.discount.retention_logit",
                    bp + "ffn_norm.weight",
                    bp + "ffn.ffn.w1.weight",
                    bp + "ffn.ffn.w2.weight",
                ]
            elif sp.ltype == "linear_attention":
                ap = bp + "attention."
                return [
                    bp + "attention_connection.reader.read_logit",
                    bp + "attention_connection.writer.write_logit",
                    bp + "attention_connection.writer.discount.retention_logit",
                    bp + "attention_norm.weight",
                    ap + "wo_gate.weight", ap + "wv.weight", ap + "wk.weight",
                    ap + "wq.weight", ap + "w_beta.weight", ap + "w_decay.weight",
                    ap + "v_conv1d.weight", ap + "k_conv1d.weight", ap + "q_conv1d.weight",
                    ap + "decay.A_log", ap + "decay.dt_bias", ap + "o_norm.weight",
                    ap + "wo.weight",
                ]
            else:
                ap = bp + "attention."
                out = [
                    bp + "shortcut_moe_reader.read_logit",
                    bp + "shortcut_moe_pre_norm.weight",
                    bp + "router_biases",
                    bp + "gate.weight",
                    bp + "routed_expert_down_proj.weight",
                    bp + "attention_connection.reader.read_logit",
                    bp + "attention_connection.writer.write_logit",
                    bp + "attention_connection.writer.discount.retention_logit",
                    bp + "attention_norm.weight",
                    bp + "ffn_connection.reader.read_logit",
                    bp + "ffn_connection.writer.write_logit",
                    bp + "ffn_connection.writer.discount.retention_logit",
                    bp + "ffn_norm.weight",
                    bp + "shared_experts.w1.weight",
                    bp + "shared_experts.w2.weight",
                    bp + "routed_expert_norm.weight",
                    bp + "routed_expert_up_proj.weight",
                ]
                if sp.ltype == "shortcut_moe_gdp":
                    out.extend([
                        ap + "wo_gate.weight", ap + "wv.weight", ap + "wk.weight",
                        ap + "wq.weight", ap + "w_beta.weight", ap + "w_decay.weight",
                        ap + "v_conv1d.weight", ap + "k_conv1d.weight", ap + "q_conv1d.weight",
                        ap + "decay.A_log", ap + "decay.dt_bias", ap + "o_norm.weight",
                        ap + "wo.weight",
                    ])
                else:
                    out.extend([
                        ap + "wq.weight", ap + "wk.weight", ap + "wv.weight",
                        ap + "wo.weight",
                    ])
                return out

        for _pf_i in range(min(3, len(schedule))):
            repack.prefetch_dense(_block_dense_names(schedule[_pf_i]))

        # #1117 Step 1: always-on async double-buffered dense B-pack overlap for
        # M >= 1024 (4k VShare path). Zero opt-in flags, hard-fail on any error.
        use_dense_prefetch = computed >= 1024 and len(schedule) > 0
        if use_dense_prefetch:
            repack.dense_prefetch_start(_block_dense_groups(schedule[0]))

        # Capture last <=64 prompt tokens' 5-layer TLWU taps (sublayers 5, 21, 39, 57 + final 72)
        _tap_slot_map = {5: 0, 21: 1, 39: 2, 57: 3}
        n_tap_tail = min(computed, 64)
        tlwu_taps_bf16 = np.zeros((n_tap_tail, 5, cfg.dim), dtype=np.uint16)

        # Stream all 44 blocks (72 sublayers) 1 block at a time!
        for _sched_i, spec in enumerate(schedule):
            if _sched_i + 3 < len(schedule):
                repack.prefetch_dense(_block_dense_names(schedule[_sched_i + 3]))
            if use_dense_prefetch:
                repack.dense_prefetch_activate()
                if _sched_i + 1 < len(schedule):
                    repack.dense_prefetch_start(_block_dense_groups(schedule[_sched_i + 1]))
            p = f"layers.{spec.sub_idx}."
            _tslot = _tap_slot_map.get(spec.sub_idx, -1)
            if spec.ltype == "mlp":
                read_l = repack.dense_f32(p + "ffn_connection.reader.read_logit")
                write_l = repack.dense_f32(p + "ffn_connection.writer.write_logit")
                ret_l = repack.dense_f32(p + "ffn_connection.writer.discount.retention_logit")
                norm_w = repack.dense_f32(p + "ffn_norm.weight")
                x_norm = repack.hc_read_rmsnorm(streams, read_l, norm_w, cfg.rms_eps)
                if _tslot >= 0 and n_tap_tail > 0:
                    tlwu_taps_bf16[:, _tslot, :] = (
                        np.ascontiguousarray(x_norm[-n_tap_tail:], dtype=np.float32).view(np.uint32) >> 16
                    ).astype(np.uint16)
                z = repack.run_dense_linear_npu(drv, xdna_ctx_ptr, x_norm, [p + "ffn.ffn.w1.weight"], out_slot=0)
                a = repack.clamped_relu2_inplace(z, cfg.clamp_relu2)
                upd = repack.run_dense_linear_npu(drv, xdna_ctx_ptr, a, [p + "ffn.ffn.w2.weight"], out_slot=1)
                del a
                streams = repack.hc_write_inplace(streams, upd, write_l, ret_l, cfg.max_forget)

            elif spec.ltype == "linear_attention":
                read_l = repack.dense_f32(p + "attention_connection.reader.read_logit")
                write_l = repack.dense_f32(p + "attention_connection.writer.write_logit")
                ret_l = repack.dense_f32(p + "attention_connection.writer.discount.retention_logit")
                norm_w = repack.dense_f32(p + "attention_norm.weight")
                x_norm = repack.hc_read_rmsnorm(streams, read_l, norm_w, cfg.rms_eps)
                if _tslot >= 0 and n_tap_tail > 0:
                    tlwu_taps_bf16[:, _tslot, :] = (
                        np.ascontiguousarray(x_norm[-n_tap_tail:], dtype=np.float32).view(np.uint32) >> 16
                    ).astype(np.uint16)
                upd = _run_gdp_layer(x_norm, spec.sub_idx, spec.gdp_idx)
                streams = repack.hc_write_inplace(streams, upd, write_l, ret_l, cfg.max_forget)

            else:
                assert spec.ltype in ("shortcut_moe_gdp", "shortcut_moe_attn")
                sc_read = repack.dense_f32(p + "shortcut_moe_reader.read_logit")
                sc_norm = repack.dense_f32(p + "shortcut_moe_pre_norm.weight")
                routed_in = repack.hc_read_rmsnorm(streams, sc_read, sc_norm, cfg.rms_eps)

                # Run gate + routed_expert_down_proj together on NPU (always-on for M>=1024)
                r_biases = repack.dense_f32(p + "router_biases")
                if computed >= 1024:
                    gd_out = repack.run_dense_linear_npu(
                        drv, xdna_ctx_ptr, routed_in,
                        [p + "gate.weight", p + "routed_expert_down_proj.weight"],
                        out_slot=0,
                    )
                    r_logits = gd_out[:, :512]
                    h_lat = repack.bf16_round_f32(gd_out[:, 512:])
                    top_ids, top_w = repack.router_top10(r_logits, r_biases, cfg.route_scale)
                    del gd_out, r_logits, r_biases
                else:
                    gate_w = repack.dense_f32(p + "gate.weight")
                    r_logits = routed_in.astype(np.float32) @ gate_w.astype(np.float32).T
                    del gate_w
                    h_lat = repack.bf16_round_f32(
                        repack.run_dense_linear_npu(
                            drv, xdna_ctx_ptr, routed_in, [p + "routed_expert_down_proj.weight"],
                            out_slot=0,
                        )
                    )
                    top_ids, top_w = repack.router_top10(r_logits, r_biases, cfg.route_scale)
                    del r_logits, r_biases
                del routed_in

                # ASYNC CROSS-SUBLAYER OVERLAP: kick off io_uring O_DIRECT (QD=24) +
                # 14-thr L1D-resident 12-bit branchless HUF_PAIR decode of this block's routed experts
                # IMMEDIATELY, then run Mixer (GDP/DSA) + Shared Experts on NPU while
                # io_uring streams up to 96 experts (~280 MB) in the background!
                repack.moe_prefetch_start(spec.moe_idx, top_ids, top_w, xdna_ctx_ptr)
                if trace_tap is not None:
                    # #1018 Crystal-Ball trace tap: this MoE layer's router
                    # top-10 expert ids for every token in the call.
                    tap_exp = trace_tap.get("expert_ids")
                    if tap_exp is not None:
                        tap_exp[:, spec.moe_idx, :] = top_ids
                del top_ids, top_w

                # Mixer (GDP or DSA) on pre-MoE streams (overlapped with MoE NVMe!)
                m_read = repack.dense_f32(p + "attention_connection.reader.read_logit")
                m_write = repack.dense_f32(p + "attention_connection.writer.write_logit")
                m_ret = repack.dense_f32(p + "attention_connection.writer.discount.retention_logit")
                attn_norm = repack.dense_f32(p + "attention_norm.weight")
                mixer_in = repack.hc_read_rmsnorm(streams, m_read, attn_norm, cfg.rms_eps)
                if _tslot >= 0 and n_tap_tail > 0:
                    tlwu_taps_bf16[:, _tslot, :] = (
                        np.ascontiguousarray(mixer_in[-n_tap_tail:], dtype=np.float32).view(np.uint32) >> 16
                    ).astype(np.uint16)
                if spec.ltype == "shortcut_moe_gdp":
                    m_upd = _run_gdp_layer(mixer_in, spec.sub_idx, spec.gdp_idx)
                else:
                    m_upd = _run_dsa_layer(mixer_in, spec.sub_idx, spec.dsa_idx)
                del mixer_in

                # Fused mixer write + shared expert read + RMSNorm (in-place!)
                f_read = repack.dense_f32(p + "ffn_connection.reader.read_logit")
                f_write = repack.dense_f32(p + "ffn_connection.writer.write_logit")
                f_ret = repack.dense_f32(p + "ffn_connection.writer.discount.retention_logit")
                ffn_norm = repack.dense_f32(p + "ffn_norm.weight")
                streams, shared_in = repack.hc_write_read_rmsnorm_inplace(
                    streams, m_upd, m_write, m_ret, f_read, ffn_norm, cfg.max_forget, cfg.rms_eps
                )
                del m_upd

                zsh = repack.run_dense_linear_npu(
                    drv, xdna_ctx_ptr, shared_in, [p + "shared_experts.w1.weight"], out_slot=0
                )
                del shared_in
                ash = repack.clamped_relu2_inplace(zsh, cfg.clamp_relu2)
                shared_out = repack.run_dense_linear_npu(
                    drv, xdna_ctx_ptr, ash, [p + "shared_experts.w2.weight"], out_slot=1
                )
                del ash

                # Consume prefetched MoE BO ring with adaptive M=64/256 AIE2P W1+W2!
                routed_sum, moe_st = repack.moe_run_prefetched(
                    h_lat, cfg.clamp_relu2, xdna_ctx_ptr, kh_w1, kh_w2, kh_w1_256, kh_w2_256
                )
                del h_lat

                lat_norm = repack.dense_f32(p + "routed_expert_norm.weight")
                r_normed = repack.rmsnorm_bf16(routed_sum, lat_norm, cfg.rms_eps)
                del routed_sum, lat_norm
                routed_out = repack.run_dense_linear_npu(
                    drv, xdna_ctx_ptr, r_normed, [p + "routed_expert_up_proj.weight"], out_slot=0
                )
                del r_normed

                streams = repack.bf16_add_hc_write_inplace(
                    streams, routed_out, shared_out, f_write, f_ret, cfg.max_forget
                )
                del routed_out, shared_out

            # Keep RSS tightly bounded: evict per-block weight cache every block!
            drv._packed_w_cache.clear()

        if use_dense_prefetch:
            repack.dense_prefetch_reset()

        # Capture final readout slot 4 for TLWU prompt tail seeding
        if n_tap_tail > 0:
            fin_read = repack.dense_f32("wide_residual_readout.read_logit")
            fin_norm = repack.dense_f32("norm.weight")
            fin_x = repack.hc_read_rmsnorm(streams[-n_tap_tail:], fin_read, fin_norm, cfg.rms_eps)
            tlwu_taps_bf16[:, 4, :] = (
                np.ascontiguousarray(fin_x, dtype=np.float32).view(np.uint32) >> 16
            ).astype(np.uint16)

        if trace_tap is not None:
            # #1018 Crystal-Ball trace tap: final per-token hidden states via the
            # model's exact wide_residual_readout (same readout the legacy
            # safetensors capture used: h = einsum(read_w, final 3-streams)).
            read_logit = repack.dense_f32("wide_residual_readout.read_logit")
            read_w = (1.0 / (1.0 + np.exp(-read_logit))).astype(np.float32)
            trace_tap["h_block"] = np.einsum("s,nsd->nd", read_w, streams)

        st_after = hal.stats()
        npu_dispatches = int(st_after["npu_dispatches"] - st_before["npu_dispatches"])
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
            "tlwu_taps_bf16": tlwu_taps_bf16 if n_tap_tail > 0 else None,
        }
    finally:
        repack.dense_prefetch_reset()
        repack.moe_prefetch_cancel()
        repack.release_xdna()
        drv.close()
        repack.close()
        fds = scan_device_fds()
        assert len(fds["kfd"]) == 0, f"FORBIDDEN /dev/kfd leaked in NPU child: {fds}"
        assert len(fds["accel"]) == 0, f"/dev/accel leaked in NPU child after close: {fds}"


def harvest_v7_npu_block_streams(
    nc16_path: str | Path,
    prompt_token_lists: Sequence[Sequence[int]],
    tap_blocks: Sequence[int] = tuple(range(15, 35)),
    max_batch_tokens: int = 2048,
    n_threads: int = 32,
) -> dict:
    """Harvests last-token 3-stream FP32 residuals `[N, 3, 3072]` across blocks `tap_blocks`
    on live `v7.nc16` using pure XDNA2 NPU prefill (`/dev/accel/accel0` ONLY, `kfd_fds == 0`).

    - Strictly enforces `v7.nc16` ONLY (hard-rejects `v6.nc16`).
    - Packs multiple prompts into super-batches of `<= max_batch_tokens` tokens so each
      block's dense/MoE weights are streamed from SSD once per super-batch (~20-40s total
      for ~192 short prompts across blocks 0..34, breaking immediately after `max(tap_blocks)`).
    - Preserves exact per-prompt sequence isolation in GDP recurrence and DSA causal
      attention (zero cross-prompt contamination).
    - Also extracts exact per-block `read_w[b] = sigmoid(next_block.read_logit)` from `v7.nc16`.
    """
    assert_v7_nc16_archive(nc16_path)
    assert len(scan_device_fds()["kfd"]) == 0, "FORBIDDEN /dev/kfd open in NPU harvest!"

    if not prompt_token_lists:
        raise ValueError("prompt_token_lists must be non-empty")
    tap_set = sorted({int(b) for b in tap_blocks})
    if not tap_set or min(tap_set) < 0 or max(tap_set) >= 44:
        raise ValueError(f"invalid tap_blocks: {tap_blocks}")
    max_block = tap_set[-1]

    cfg = ModelConfig()
    schedule = parse_layer_schedule()
    n_prompts = len(prompt_token_lists)
    batches = _pack_prompt_batches(prompt_token_lists, max_batch_tokens=max_batch_tokens)
    total_tokens = sum(int(ids.size) for ids, _ in batches)

    out_streams: Dict[int, np.ndarray] = {
        b: np.empty((n_prompts, cfg.n_streams, cfg.dim), dtype=np.float32)
        for b in tap_set
    }
    read_w_map: Dict[int, Tuple[float, float, float]] = {}

    t0 = time.monotonic()
    repack = V7NpuRepackLib(nc16_path, n_threads=n_threads, require_v7=True)
    drv = XdnaNpuPrefillDriver(
        device_uri="xdna://0?columns=8",
        max_rss_gib=12.0,
        require_gpu_idle=False,
    )

    try:
        # Read exact per-block next_block.read_logit from v7.nc16
        for b in tap_set:
            logit_name = _next_block_read_logit_name(schedule, b)
            read_w_map[b] = _compute_read_w_from_logit(repack.dense_f32(logit_name))

        hal = drv._ensure_hal()
        st_before = hal.stats()
        elf_w1, sym_w1 = drv.kernel_cache.get_large_m_gemm_elf(
            M=64, N_tile=1024, K=768, n_nb=4, k_blk=256
        )
        elf_w2, sym_w2 = drv.kernel_cache.get_large_m_gemm_elf(
            M=64, N_tile=1024, K=4096, n_nb=1, k_blk=256
        )
        kh_w1 = hal.load_kernel(elf_w1, sym_w1)
        kh_w2 = hal.load_kernel(elf_w2, sym_w2)
        xdna_ctx_ptr = hal._handle if isinstance(hal._handle, int) else int(hal._handle.value)
        all_heads_i32 = np.arange(24, dtype=np.int32)

        for flat_ids, slices in batches:
            L = int(flat_ids.size)
            emb = _bf16_round_f32(repack.read_embeddings_f32(flat_ids))
            streams = np.stack([emb, emb, emb], axis=1)  # [L, 3, 3072]
            del emb

            def _run_gdp_batched(x_norm: np.ndarray, sub_idx: int) -> np.ndarray:
                p = f"layers.{sub_idx}.attention."
                proj = repack.run_dense_linear_npu(
                    drv,
                    xdna_ctx_ptr,
                    x_norm,
                    [
                        p + "wo_gate.weight",
                        p + "wv.weight",
                        p + "wk.weight",
                        p + "wq.weight",
                        p + "w_beta.weight",
                        p + "w_decay.weight",
                    ],
                )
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

                y_gdp = np.empty((L, 24, 64), dtype=np.float32)
                # Strict per-prompt sequence isolation: fresh zero GDP state per prompt!
                S_buf = np.empty((24, 128, 64), dtype=np.float32)
                cv_buf = np.empty((24, 3, 64, 3), dtype=np.float32)
                ck_buf = np.empty((24, 3, 128, 3), dtype=np.float32)
                cq_buf = np.empty((24, 128, 3), dtype=np.float32)
                for _pidx, s0, s1 in slices:
                    S_buf.fill(0.0)
                    cv_buf.fill(0.0)
                    ck_buf.fill(0.0)
                    cq_buf.fill(0.0)
                    y_seg, _ = repack.gdp_recurrence_f32(
                        all_heads_i32,
                        v_raw[s0:s1], k_raw[s0:s1], q_raw[s0:s1],
                        gate[s0:s1], beta_in[s0:s1], decay_in[s0:s1],
                        cw_v, cw_k, cw_q, a_log, dt_bias, o_norm,
                        S_buf, cv_buf, ck_buf, cq_buf,
                        ckpt_after_step=0,
                    )
                    y_gdp[s0:s1] = y_seg
                del proj
                return repack.run_dense_linear_npu(
                    drv, xdna_ctx_ptr, y_gdp.reshape(L, 1536), [p + "wo.weight"]
                )

            def _run_dsa_batched(x_norm: np.ndarray, sub_idx: int) -> np.ndarray:
                p = f"layers.{sub_idx}.attention."
                qkv = repack.run_dense_linear_npu(
                    drv,
                    xdna_ctx_ptr,
                    x_norm,
                    [p + "wq.weight", p + "wk.weight", p + "wv.weight"],
                )
                Q = qkv[:, :4096].reshape(L, 16, 256)
                K_new = _bf16_round_f32(qkv[:, 4096 : 4096 + 256])
                V_new = _bf16_round_f32(qkv[:, 4096 + 256 : 4096 + 512])
                del qkv

                O_attn = np.empty((L, 16, 256), dtype=np.float32)
                # Strict per-prompt causal self-attention (zero cross-prompt leakage)
                for _pidx, s0, s1 in slices:
                    O_attn[s0:s1] = repack.dsa_causal_f32(
                        Q[s0:s1], K_new[s0:s1], V_new[s0:s1],
                        n_past=0, max_window=2048,
                    )
                return repack.run_dense_linear_npu(
                    drv, xdna_ctx_ptr, O_attn.reshape(L, 4096), [p + "wo.weight"]
                )

            for spec in schedule:
                if spec.block_idx > max_block:
                    break
                p = f"layers.{spec.sub_idx}."
                if spec.ltype == "mlp":
                    read_l = repack.dense_f32(p + "ffn_connection.reader.read_logit")
                    write_l = repack.dense_f32(p + "ffn_connection.writer.write_logit")
                    ret_l = repack.dense_f32(p + "ffn_connection.writer.discount.retention_logit")
                    norm_w = repack.dense_f32(p + "ffn_norm.weight")
                    x_norm = repack.hc_read_rmsnorm(streams, read_l, norm_w, cfg.rms_eps)
                    z = repack.run_dense_linear_npu(drv, xdna_ctx_ptr, x_norm, [p + "ffn.ffn.w1.weight"])
                    a = repack.clamped_relu2_inplace(z, cfg.clamp_relu2)
                    upd = repack.run_dense_linear_npu(drv, xdna_ctx_ptr, a, [p + "ffn.ffn.w2.weight"])
                    del a
                    streams = repack.hc_write_inplace(streams, upd, write_l, ret_l, cfg.max_forget)

                elif spec.ltype == "linear_attention":
                    read_l = repack.dense_f32(p + "attention_connection.reader.read_logit")
                    write_l = repack.dense_f32(p + "attention_connection.writer.write_logit")
                    ret_l = repack.dense_f32(p + "attention_connection.writer.discount.retention_logit")
                    norm_w = repack.dense_f32(p + "attention_norm.weight")
                    x_norm = repack.hc_read_rmsnorm(streams, read_l, norm_w, cfg.rms_eps)
                    upd = _run_gdp_batched(x_norm, spec.sub_idx)
                    streams = repack.hc_write_inplace(streams, upd, write_l, ret_l, cfg.max_forget)

                else:
                    assert spec.ltype in ("shortcut_moe_gdp", "shortcut_moe_attn")
                    sc_read = repack.dense_f32(p + "shortcut_moe_reader.read_logit")
                    sc_norm = repack.dense_f32(p + "shortcut_moe_pre_norm.weight")
                    routed_in = repack.hc_read_rmsnorm(streams, sc_read, sc_norm, cfg.rms_eps)

                    gate_w = repack.dense_f32(p + "gate.weight")
                    r_biases = repack.dense_f32(p + "router_biases")
                    r_logits = routed_in.astype(np.float32) @ gate_w.astype(np.float32).T
                    del gate_w

                    h_lat = _bf16_round_f32(
                        repack.run_dense_linear_npu(
                            drv, xdna_ctx_ptr, routed_in, [p + "routed_expert_down_proj.weight"]
                        )
                    )
                    del routed_in

                    top_ids, top_w = repack.router_top10(r_logits, r_biases, cfg.route_scale)
                    del r_logits, r_biases

                    routed_sum, _ = repack.run_moe_layer_npu_fast(
                        spec.moe_idx, top_ids, top_w, h_lat, cfg.clamp_relu2,
                        xdna_ctx_ptr, kh_w1, kh_w2
                    )
                    del h_lat, top_ids, top_w

                    lat_norm = repack.dense_f32(p + "routed_expert_norm.weight")
                    r_normed = _bf16_round_f32(
                        routed_sum
                        * (1.0 / np.sqrt(np.mean(routed_sum * routed_sum, axis=-1, keepdims=True) + cfg.rms_eps))
                        * lat_norm
                    )
                    del routed_sum, lat_norm
                    routed_out = repack.run_dense_linear_npu(
                        drv, xdna_ctx_ptr, r_normed, [p + "routed_expert_up_proj.weight"]
                    )
                    del r_normed

                    m_read = repack.dense_f32(p + "attention_connection.reader.read_logit")
                    m_write = repack.dense_f32(p + "attention_connection.writer.write_logit")
                    m_ret = repack.dense_f32(p + "attention_connection.writer.discount.retention_logit")
                    attn_norm = repack.dense_f32(p + "attention_norm.weight")
                    mixer_in = repack.hc_read_rmsnorm(streams, m_read, attn_norm, cfg.rms_eps)
                    if spec.ltype == "shortcut_moe_gdp":
                        m_upd = _run_gdp_batched(mixer_in, spec.sub_idx)
                    else:
                        m_upd = _run_dsa_batched(mixer_in, spec.sub_idx)
                    del mixer_in

                    f_read = repack.dense_f32(p + "ffn_connection.reader.read_logit")
                    f_write = repack.dense_f32(p + "ffn_connection.writer.write_logit")
                    f_ret = repack.dense_f32(p + "ffn_connection.writer.discount.retention_logit")
                    ffn_norm = repack.dense_f32(p + "ffn_norm.weight")
                    streams, shared_in = repack.hc_write_read_rmsnorm_inplace(
                        streams, m_upd, m_write, m_ret, f_read, ffn_norm, cfg.max_forget, cfg.rms_eps
                    )
                    del m_upd

                    zsh = repack.run_dense_linear_npu(
                        drv, xdna_ctx_ptr, shared_in, [p + "shared_experts.w1.weight"]
                    )
                    del shared_in
                    ash = repack.clamped_relu2_inplace(zsh, cfg.clamp_relu2)
                    shared_out = repack.run_dense_linear_npu(
                        drv, xdna_ctx_ptr, ash, [p + "shared_experts.w2.weight"]
                    )
                    del ash

                    total_upd = _bf16_round_f32(routed_out) + _bf16_round_f32(shared_out)
                    del routed_out, shared_out
                    streams = repack.hc_write_inplace(streams, total_upd, f_write, f_ret, cfg.max_forget)
                    del total_upd

                if spec.block_idx in out_streams:
                    dst = out_streams[spec.block_idx]
                    for pidx, _s0, s1 in slices:
                        dst[pidx] = streams[s1 - 1]

                drv._packed_w_cache.clear()
            del streams

        st_after = hal.stats()
        return {
            "streams": out_streams,
            "read_w": read_w_map,
            "n_prompts": n_prompts,
            "n_tokens": total_tokens,
            "n_batches": len(batches),
            "npu_dispatches": int(st_after["npu_dispatches"] - st_before["npu_dispatches"]),
            "elapsed_sec": time.monotonic() - t0,
        }
    finally:
        repack.release_xdna()
        drv.close()
        repack.close()
        fds = scan_device_fds()
        assert len(fds["kfd"]) == 0, f"FORBIDDEN /dev/kfd leaked in NPU harvest: {fds}"
        assert len(fds["accel"]) == 0, f"/dev/accel leaked in NPU harvest after close: {fds}"


# ---------------------------------------------------------------------------
# Zero-CPU Forward Graph Executor Binding (`libnc16_zero_cpu_fwd.so`)
# Plug-in point for sibling `nemochonk-npu-codec-vliw` weight-decode ELFs.
# ---------------------------------------------------------------------------

class ZeroCpuBoDesc(ctypes.Structure):
    _fields_ = [
        ("bo_id", ctypes.c_uint32),
        ("alignment", ctypes.c_uint32),
        ("arena_offset", ctypes.c_uint64),
        ("byte_size", ctypes.c_uint64),
        ("is_pinned_nvme", ctypes.c_uint32),
        ("first_use_node", ctypes.c_uint32),
        ("last_use_node", ctypes.c_uint32),
        ("name", ctypes.c_char * 48),
    ]


class ZeroCpuDispatchNode(ctypes.Structure):
    _fields_ = [
        ("node_id", ctypes.c_uint32),
        ("block_idx", ctypes.c_uint32),
        ("op_kind", ctypes.c_uint32),
        ("n_bindings", ctypes.c_uint32),
        ("bo_ids", ctypes.c_uint32 * 8),
        ("bo_offs", ctypes.c_uint64 * 8),
        ("bo_lens", ctypes.c_uint64 * 8),
        ("bo_access", ctypes.c_uint32 * 8),
        ("kernel_name", ctypes.c_char * 64),
    ]


class ZeroCpuFwdLedger(ctypes.Structure):
    _fields_ = [
        ("n_tokens_real", ctypes.c_uint32),
        ("n_tokens_pad", ctypes.c_uint32),
        ("chunk_size", ctypes.c_uint32),
        ("n_chunks", ctypes.c_uint32),
        ("start_pos", ctypes.c_uint32),
        ("baseline_cpu_aux_bytes", ctypes.c_uint64),
        ("baseline_cpu_dense_pack_unpack_bytes", ctypes.c_uint64),
        ("baseline_cpu_gdp_bounce_bytes", ctypes.c_uint64),
        ("baseline_cpu_dsa_bounce_bytes", ctypes.c_uint64),
        ("baseline_cpu_moe_act_bytes", ctypes.c_uint64),
        ("baseline_cpu_total_compute_bytes", ctypes.c_uint64),
        ("cpu_aux_bytes", ctypes.c_uint64),
        ("cpu_dense_pack_unpack_bytes", ctypes.c_uint64),
        ("cpu_gdp_bounce_bytes", ctypes.c_uint64),
        ("cpu_dsa_bounce_bytes", ctypes.c_uint64),
        ("cpu_moe_act_bytes", ctypes.c_uint64),
        ("cpu_compute_bytes", ctypes.c_uint64),
        ("npu_dispatches_planned", ctypes.c_uint64),
        ("npu_dispatches_executed", ctypes.c_uint64),
        ("bo_to_bo_edges", ctypes.c_uint64),
        ("total_bo_arena_bytes", ctypes.c_uint64),
        ("nvme_ring_pinned_bytes", ctypes.c_uint64),
        ("alias_violations", ctypes.c_uint32),
        ("alignment_violations", ctypes.c_uint32),
        ("lifetime_violations", ctypes.c_uint32),
        ("silent_cpu_fallbacks", ctypes.c_uint32),
    ]

    def to_dict(self) -> Dict[str, int]:
        return {name: int(getattr(self, name)) for name, _ in self._fields_}


class ZeroCpuWeightCodecHooks(ctypes.Structure):
    """Exact C ABI merge point for sibling `nemochonk-npu-codec-vliw` ELFs."""

    _fields_ = [
        ("user_ctx", ctypes.c_void_p),
        ("shk2_elf_path", ctypes.c_char_p),
        ("dwz48_elf_path", ctypes.c_char_p),
        ("huf_w1_elf_path", ctypes.c_char_p),
        ("huf_w2_elf_path", ctypes.c_char_p),
        ("decode_dense_shk2", ctypes.c_void_p),
        ("decode_dense_dwz48", ctypes.c_void_p),
        ("decode_moe_huf_pair", ctypes.c_void_p),
    ]


class ZeroCpuLiveTiming(ctypes.Structure):
    """Exact C ABI mirror of nc16_zcpu_live_timing_t."""

    _fields_ = [
        ("total_wall_ns", ctypes.c_uint64),
        ("nvme_iouring_ns", ctypes.c_uint64),
        ("nvme_bytes_read", ctypes.c_uint64),
        ("nvme_reads", ctypes.c_uint64),
        ("codec_shk2_ns", ctypes.c_uint64),
        ("codec_dwz48_ns", ctypes.c_uint64),
        ("codec_huf_w1_ns", ctypes.c_uint64),
        ("codec_huf_w2_ns", ctypes.c_uint64),
        ("codec_dispatches", ctypes.c_uint64),
        ("dense_gemm_ns", ctypes.c_uint64),
        ("moe_gemm_ns", ctypes.c_uint64),
        ("gdp_ns", ctypes.c_uint64),
        ("dsa_ns", ctypes.c_uint64),
        ("aux_ns", ctypes.c_uint64),
        ("sync_overhead_ns", ctypes.c_uint64),
        ("peak_rss_kib", ctypes.c_uint64),
        ("swap_kib", ctypes.c_uint64),
        ("cpu_compute_bytes", ctypes.c_uint64),
        ("vliw_codecs_loaded", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
    ]

    def to_dict(self) -> Dict[str, int]:
        return {name: int(getattr(self, name)) for name, _ in self._fields_}


class ZeroCpuFwdExecutor:
    """Thin ctypes binding to `runtime/build/libnc16_zero_cpu_fwd.so`.

    Strictly device-free for plan/verify/kernel-dir checks; live execution only
    runs inside an already-isolated NPU child process holding xdna_ctx.
    """

    def __init__(self, so_path: Path | None = None):
        p = so_path if so_path is not None else ZERO_CPU_FWD_SO
        if not p.is_file():
            raise RuntimeError(f"missing zero-CPU forward library: {p}")
        lib = ctypes.CDLL(str(p))
        lib.nc16_zcpu_fwd_last_error.argtypes = []
        lib.nc16_zcpu_fwd_last_error.restype = ctypes.c_char_p
        lib.nc16_zcpu_fwd_plan_create.argtypes = [
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32
        ]
        lib.nc16_zcpu_fwd_plan_create.restype = ctypes.c_void_p
        lib.nc16_zcpu_fwd_plan_destroy.argtypes = [ctypes.c_void_p]
        lib.nc16_zcpu_fwd_plan_destroy.restype = None
        lib.nc16_zcpu_fwd_plan_verify.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ZeroCpuFwdLedger)
        ]
        lib.nc16_zcpu_fwd_plan_verify.restype = ctypes.c_int
        lib.nc16_zcpu_fwd_plan_bo_count.argtypes = [ctypes.c_void_p]
        lib.nc16_zcpu_fwd_plan_bo_count.restype = ctypes.c_uint32
        lib.nc16_zcpu_fwd_plan_get_bo.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ZeroCpuBoDesc)
        ]
        lib.nc16_zcpu_fwd_plan_get_bo.restype = ctypes.c_int
        lib.nc16_zcpu_fwd_plan_node_count.argtypes = [ctypes.c_void_p]
        lib.nc16_zcpu_fwd_plan_node_count.restype = ctypes.c_uint32
        lib.nc16_zcpu_fwd_plan_get_node.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ZeroCpuDispatchNode)
        ]
        lib.nc16_zcpu_fwd_plan_get_node.restype = ctypes.c_int
        lib.nc16_zcpu_fwd_verify_kernel_dir.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.nc16_zcpu_fwd_verify_kernel_dir.restype = ctypes.c_int
        lib.nc16_zcpu_fwd_execute_live.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_void_p,
            ctypes.POINTER(ZeroCpuWeightCodecHooks),
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.POINTER(ZeroCpuFwdLedger),
        ]
        lib.nc16_zcpu_fwd_execute_live.restype = ctypes.c_int
        lib.nc16_zcpu_fwd_execute_live_profiled.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_void_p,
            ctypes.POINTER(ZeroCpuWeightCodecHooks),
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.POINTER(ZeroCpuFwdLedger),
            ctypes.c_int, ctypes.POINTER(ZeroCpuLiveTiming),
        ]
        lib.nc16_zcpu_fwd_execute_live_profiled.restype = ctypes.c_int
        lib.nc16_zcpu_vliw_codec_open.argtypes = [
            ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_void_p
        ]
        lib.nc16_zcpu_vliw_codec_open.restype = ctypes.c_void_p
        lib.nc16_zcpu_vliw_codec_close.argtypes = [ctypes.c_void_p]
        lib.nc16_zcpu_vliw_codec_close.restype = None
        lib.nc16_zcpu_vliw_codec_fill_hooks.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ZeroCpuWeightCodecHooks)
        ]
        lib.nc16_zcpu_vliw_codec_fill_hooks.restype = ctypes.c_int
        lib.nc16_zcpu_vliw_codec_get_timing.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ZeroCpuLiveTiming)
        ]
        lib.nc16_zcpu_vliw_codec_get_timing.restype = ctypes.c_int
        lib.nc16_zcpu_vliw_codec_get_coalesce_stats.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
        ]
        lib.nc16_zcpu_vliw_codec_get_coalesce_stats.restype = ctypes.c_int
        self.lib = lib

    def last_error(self) -> str:
        raw = self.lib.nc16_zcpu_fwd_last_error()
        return raw.decode("utf-8", errors="replace") if raw else ""

    def plan_and_verify(
        self,
        n_tokens_real: int,
        start_pos: int = 0,
        preferred_chunk_size: int = 0,
        kernel_dir: Path | None = None,
    ) -> Dict[str, object]:
        plan = self.lib.nc16_zcpu_fwd_plan_create(
            int(n_tokens_real), int(start_pos), int(preferred_chunk_size)
        )
        if not plan:
            raise RuntimeError(f"plan_create failed: {self.last_error()}")
        try:
            led = ZeroCpuFwdLedger()
            rc = self.lib.nc16_zcpu_fwd_plan_verify(plan, ctypes.byref(led))
            if rc != 0:
                raise RuntimeError(f"plan_verify failed (rc={rc}): {self.last_error()}")
            n_bos = int(self.lib.nc16_zcpu_fwd_plan_bo_count(plan))
            bos = []
            for i in range(n_bos):
                b = ZeroCpuBoDesc()
                assert self.lib.nc16_zcpu_fwd_plan_get_bo(plan, i, ctypes.byref(b)) == 0
                bos.append({
                    "bo_id": int(b.bo_id),
                    "name": b.name.decode("utf-8"),
                    "alignment": int(b.alignment),
                    "arena_offset": int(b.arena_offset),
                    "byte_size": int(b.byte_size),
                    "is_pinned_nvme": bool(b.is_pinned_nvme),
                    "first_use_node": int(b.first_use_node),
                    "last_use_node": int(b.last_use_node),
                })
            n_nodes = int(self.lib.nc16_zcpu_fwd_plan_node_count(plan))
            nodes = []
            for i in range(n_nodes):
                nd = ZeroCpuDispatchNode()
                assert self.lib.nc16_zcpu_fwd_plan_get_node(plan, i, ctypes.byref(nd)) == 0
                nodes.append({
                    "node_id": int(nd.node_id),
                    "block_idx": int(nd.block_idx),
                    "op_kind": int(nd.op_kind),
                    "kernel_name": nd.kernel_name.decode("utf-8"),
                    "n_bindings": int(nd.n_bindings),
                    "bo_ids": [int(nd.bo_ids[j]) for j in range(nd.n_bindings)],
                    "bo_access": [int(nd.bo_access[j]) for j in range(nd.n_bindings)],
                })
            kdir_check = None
            if kernel_dir is not None:
                uniq = ctypes.c_uint32(0)
                miss = ctypes.c_uint32(0)
                krc = self.lib.nc16_zcpu_fwd_verify_kernel_dir(
                    plan, str(kernel_dir).encode("utf-8"),
                    ctypes.byref(uniq), ctypes.byref(miss),
                )
                kdir_check = {
                    "rc": int(krc),
                    "unique_kernels": int(uniq.value),
                    "missing_kernels": int(miss.value),
                    "error": "" if krc == 0 else self.last_error(),
                }
            return {
                "ledger": led.to_dict(),
                "bos": bos,
                "nodes": nodes,
                "kernel_dir_check": kdir_check,
            }
        finally:
            self.lib.nc16_zcpu_fwd_plan_destroy(plan)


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
        tlwu_taps_bf16=res.get("tlwu_taps_bf16"),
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
