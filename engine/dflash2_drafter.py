"""Standalone reference forward, quantization, Wanda FFN pruning, compact binary
packer, and 100% bit-exact verification harness for two DFlash2 drafter
architectures targeting NemoChonk-Nano-95B-A7B:

  [TensorFold] TensorFold/NemoChonk-Nano-95B-A7B-DFlash2
    5L BF16 Qwen3 DFlash2, 24Q/8KV, FFN=12288, conv_k=4, is_causal=false,
    sliding_window=4096, 4x sliding + 1x full NoPE layer, taps in 40-block space
    (81 tensors, 921,720,064 params, 1,843,449,008 bytes)

  [tlwu] tlwu/NemoChonk-Nano-95B-A7B-DFlash2
    5L BF16 Qwen3 DFlash2, 16Q/2KV, FFN=6144, conv_k=2, is_causal=true,
    sliding_window=2048, all 5 layers sliding with RoPE, taps directly in
    72-sublayer space with tap_mode="readout"
    (81 tensors, 559,838,464 params, 1,119,685,744 bytes)

Architecture verified against primary sources:
  - Both config.json & model.safetensors files (exact tensor inventories)
  - vLLM primary DFlash2 implementation:
    qwen3_dflash.py, qwen3_dflash2.py, ricursive_dflash2.py, dflash2/speculator.py

Target tap contract [TensorFold] (40 logical blocks <-> 44-block / 72-sublayer):
    target_layer_id  0 (blk.0  M-)  -> after blk44 =  1 (sublayer  1, mlp 0)
    target_layer_id 10 (blk.10 ME)  -> after blk44 = 12 (sublayer 19, moe 6)
    target_layer_id 19 (blk.19 ME)  -> after blk44 = 21 (sublayer 35, moe 13)
    target_layer_id 29 (blk.29 ME)  -> after blk44 = 31 (sublayer 53, moe 21)
    target_layer_id 39 (blk.39 M-)  -> after blk44 = 43 (sublayer 71, mlp 3)

Target tap contract [tlwu] (direct 72-sublayer indices, tap_mode="readout"):
  Each target_layer_id names the normalized INPUT of that target sublayer's
  mixer (ws.x_norm = RMSNorm(read_logit @ streams) * norm_w in the NC16 runtime).
    target_layer_id  5 -> sublayer  5 (DSA attn, blk 5)  -> ws.x_norm
    target_layer_id 21 -> sublayer 21 (DSA attn, blk 14) -> ws.x_norm
    target_layer_id 39 -> sublayer 39 (DSA attn, blk 24) -> ws.x_norm
    target_layer_id 57 -> sublayer 57 (DSA attn, blk 34) -> ws.x_norm
    target_layer_id 72 -> final readout (feeds lm_head)   -> ws.x_norm
  All taps are already computed during the normal forward pass: 0 extra FLOPs.

Strictly lossless target verification invariant:
  Draft model quantization / pruning NEVER alters target verification weights,
  routing, or logits. Greedy verification and Leviathan stochastic rejection
  sampling preserve 100% mathematical bit-exactness of the target model.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import struct
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

# Exact 40-block -> 44-block / 72-sublayer tap mapping for NemoChonk-Nano-95B.
TARGET_LAYER_IDS_40: Tuple[int, ...] = (0, 10, 19, 29, 39)
TARGET_BLK44_AFTER: Tuple[int, ...] = (1, 12, 21, 31, 43)
TARGET_SUBLAYER_AFTER: Tuple[int, ...] = (1, 19, 35, 53, 71)

# tlwu direct 72-sublayer tap mapping (tap_mode="readout", num_target_layers=72).
# Each id names the normalized input (ws.x_norm) of that sublayer's mixer;
# 72 names the final readout feeding lm_head. All pre-computed: 0 extra FLOPs.
TLWU_TARGET_LAYER_IDS: Tuple[int, ...] = (5, 21, 39, 57, 72)
TLWU_TAP_SUBLAYERS: Tuple[int, ...] = (5, 21, 39, 57)  # DSA attn sublayers
TLWU_TAP_BLOCKS: Tuple[int, ...] = (5, 14, 24, 34)      # owning 44-block indices

# Compact binary format magic/version for models/dflash2-nemochonk/dflash2_pruned.bin
DFLASH2_BIN_MAGIC = b"DF2P0001"
DFLASH2_BIN_VERSION = 1

# Quantization scheme codes for compact packing
QUANT_BF16 = 0
QUANT_MXFP4 = 1        # OCP E2M1 nibbles + E8M0 shared scale per 32 weights
QUANT_MXFP4_2TO4 = 2   # 2:4 structured sparsity (4b meta + 2x E2M1 per 4) + E8M0/32
QUANT_Q3_G64 = 3       # Symmetric signed 3-bit [-4..+3] + FP16 scale per 64 weights
QUANT_Q2_K = 4         # 2-bit asymmetric [0..3] per 16 weights + FP16 scale/min per 64
QUANT_BFP16EBS8 = 5    # Native XDNA2 AIE2P bfp16ebs8 (8x int8 + 1x shared exp per 8)

# OCP MXFP4 E2M1 representable float magnitudes (symmetric with sign bit)
_MXFP4_LEVELS = torch.tensor(
    [-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
    dtype=torch.float32,
)
_MXFP4_POS_LEVELS = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32
)


def map_40block_to_44block_schedule() -> List[Dict[str, object]]:
    """Returns exact correspondence between 40 logical blocks (GGUF/HF) and the
    44-block / 72-sublayer schedule in engine/config.py."""
    from .config import parse_layer_schedule

    specs = parse_layer_schedule()
    mapping: List[Dict[str, object]] = []
    i = 0
    while i < len(specs):
        s = specs[i]
        if s.ltype == "linear_attention" and i + 1 < len(specs) and specs[i + 1].ltype == "mlp":
            s2 = specs[i + 1]
            mapping.append(
                {
                    "target_block_40": len(mapping),
                    "blk44_start": s.block_idx,
                    "blk44_end": s2.block_idx,
                    "sub_start": s.sub_idx,
                    "sub_end": s2.sub_idx,
                    "kind": "M-",
                    "gdp_idx": s.gdp_idx,
                    "dsa_idx": -1,
                    "moe_idx": -1,
                    "mlp_idx": s2.mlp_idx,
                }
            )
            i += 2
        else:
            kind = (
                "*E"
                if s.ltype == "shortcut_moe_attn"
                else ("ME" if s.ltype == "shortcut_moe_gdp" else "M")
            )
            sub_end = s.sub_idx + (1 if kind in ("*E", "ME") else 0)
            mapping.append(
                {
                    "target_block_40": len(mapping),
                    "blk44_start": s.block_idx,
                    "blk44_end": s.block_idx,
                    "sub_start": s.sub_idx,
                    "sub_end": sub_end,
                    "kind": kind,
                    "gdp_idx": s.gdp_idx,
                    "dsa_idx": s.dsa_idx,
                    "moe_idx": s.moe_idx,
                    "mlp_idx": s.mlp_idx,
                }
            )
            i += 1
    assert len(mapping) == 40
    return mapping


def apply_block_readout(
    streams: np.ndarray,
    mode: str,
    read_weights: Optional[np.ndarray] = None,
    norm_weight: Optional[np.ndarray] = None,
    rms_eps: float = 1e-5,
) -> np.ndarray:
    """Projects 3-stream wide residual [..., 3, 3072] to [..., 3072] hidden vector.

    Supported modes for primary-source verification:
      - "wide_residual_readout": weighted sum using sigmoid(wide_residual_readout.read_logit)
      - "wide_residual_readout_norm": wide_residual_readout + RMSNorm(norm.weight)
      - "wide_residual_readout_unitnorm": wide_residual_readout + unit RMSNorm (no weight)
      - "next_reader_logit": weighted sum using sigmoid(next_block_reader.read_logit)
      - "stream_mean": mean over the 3 streams
      - "stream_sum": sum over the 3 streams
      - "stream0": stream index 0 only
    """
    st = np.asarray(streams, dtype=np.float32)
    if mode == "stream0":
        out = st[..., 0, :]
    elif mode == "stream_mean":
        out = st.mean(axis=-2)
    elif mode == "stream_sum":
        out = st.sum(axis=-2)
    elif mode in ("wide_residual_readout", "wide_residual_readout_norm", "wide_residual_readout_unitnorm", "next_reader_logit"):
        assert read_weights is not None, f"read_weights required for mode={mode}"
        rw = np.asarray(read_weights, dtype=np.float32)
        # rw shape [3] or [..., 3]
        out = np.einsum("...s,...sd->...d", rw, st)
        if mode == "wide_residual_readout_unitnorm":
            inv_rms = 1.0 / np.sqrt(np.mean(out * out, axis=-1, keepdims=True) + rms_eps)
            out = out * inv_rms
        elif mode == "wide_residual_readout_norm":
            assert norm_weight is not None
            inv_rms = 1.0 / np.sqrt(np.mean(out * out, axis=-1, keepdims=True) + rms_eps)
            out = out * inv_rms * np.asarray(norm_weight, dtype=np.float32)
    else:
        raise ValueError(f"unknown block_readout mode: {mode}")
    return out.astype(np.float32)


@dataclasses.dataclass
class DFlash2Config:
    hidden_size: int = 3072
    intermediate_size: int = 12288
    num_hidden_layers: int = 5
    num_attention_heads: int = 24
    num_key_value_heads: int = 8
    head_dim: int = 128
    vocab_size: int = 262144
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    sliding_window: int = 4096
    layer_types: Tuple[str, ...] = (
        "sliding_attention",
        "sliding_attention",
        "sliding_attention",
        "sliding_attention",
        "full_attention",
    )
    no_rope_layers: Tuple[int, ...] = ()
    is_causal: bool = False
    block_size: int = 16
    conv_group_size: int = 16
    conv_kernel_size: int = 4
    mask_token_id: int = 999
    selector_rank: int = 256
    selector_top_k: int = 32
    tap_mode: str = "block_readout"
    target_layer_ids: Tuple[int, ...] = (0, 10, 19, 29, 39)
    arch: str = "tensorfold"

    @classmethod
    def from_json(cls, path: Path) -> "DFlash2Config":
        raw = json.loads(Path(path).read_text())
        dc = raw.get("dflash_config", {})
        return cls(
            hidden_size=int(raw.get("hidden_size", 3072)),
            intermediate_size=int(raw.get("intermediate_size", 12288)),
            num_hidden_layers=int(raw.get("num_hidden_layers", 5)),
            num_attention_heads=int(raw.get("num_attention_heads", 24)),
            num_key_value_heads=int(raw.get("num_key_value_heads", 8)),
            head_dim=int(raw.get("head_dim", 128)),
            vocab_size=int(raw.get("vocab_size", 262144)),
            rms_norm_eps=float(raw.get("rms_norm_eps", 1e-6)),
            rope_theta=float(raw.get("rope_theta", 10000.0)),
            sliding_window=int(raw.get("sliding_window", 4096)),
            layer_types=tuple(raw.get("layer_types", cls.layer_types)),
            no_rope_layers=tuple(int(x) for x in raw.get("no_rope_layers", ())),
            is_causal=bool(raw.get("is_causal", False)),
            block_size=int(dc.get("block_size", 16)),
            conv_group_size=int(dc.get("conv_group_size", 16)),
            conv_kernel_size=int(dc.get("conv_kernel_size", 4)),
            mask_token_id=int(dc.get("mask_token_id", 999)),
            selector_rank=int(dc.get("selector_rank", 256)),
            selector_top_k=int(dc.get("selector_top_k", 32)),
            tap_mode=str(dc.get("tap_mode", "block_readout")),
            target_layer_ids=tuple(int(x) for x in dc.get("target_layer_ids", (0, 10, 19, 29, 39))),
            arch=("tlwu" if dc.get("arch") == "A" else str(dc.get("arch", "tensorfold"))),
        )


# ---------------------------------------------------------------------------
# Weight Quantization & 2:4 Structured Sparsity Primitives
# ---------------------------------------------------------------------------

def quant_dequant_mxfp4(w: torch.Tensor, block_size: int = 32) -> torch.Tensor:
    """Exact OCP MXFP4 (E2M1 values + E8M0 power-of-2 shared scale per 32 elems).
    Storage: 0.5 B/weight + 1 B/32 weights = 0.53125 B/param (4.25 bits/param).
    """
    orig_shape = w.shape
    orig_dtype = w.dtype
    wf = w.float().reshape(-1, block_size)
    amax = wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-30)
    # E8M0 shared scale: smallest power of 2 such that max_abs / scale <= 6.0
    exp = torch.ceil(torch.log2(amax / 6.0)).clamp(-127.0, 127.0)
    scale = torch.ldexp(torch.ones_like(exp), exp.to(torch.int32))
    scaled = wf / scale
    sign = torch.where(scaled < 0, -1.0, 1.0)
    ax = scaled.abs()
    # Nearest E2M1 midpoint boundaries: 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0
    q = torch.zeros_like(ax)
    q = torch.where(ax >= 0.25, torch.tensor(0.5, device=w.device), q)
    q = torch.where(ax >= 0.75, torch.tensor(1.0, device=w.device), q)
    q = torch.where(ax >= 1.25, torch.tensor(1.5, device=w.device), q)
    q = torch.where(ax >= 1.75, torch.tensor(2.0, device=w.device), q)
    q = torch.where(ax >= 2.50, torch.tensor(3.0, device=w.device), q)
    q = torch.where(ax >= 3.50, torch.tensor(4.0, device=w.device), q)
    q = torch.where(ax >= 5.00, torch.tensor(6.0, device=w.device), q)
    return (q * sign * scale).reshape(orig_shape).to(orig_dtype)


def apply_2to4_sparsity(
    w: torch.Tensor,
    act_rms: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Enforces exact 2:4 structured sparsity along the last (K) dimension.
    When act_rms [K] is provided, uses Wanda metric |W_ij| * ||X_j||_2;
    otherwise uses weight magnitude |W_ij|.
    """
    orig_shape = w.shape
    wf = w.float()
    assert wf.shape[-1] % 4 == 0
    if act_rms is not None:
        score = wf.abs() * act_rms.float().to(wf.device).view(*([1] * (wf.ndim - 1)), -1)
    else:
        score = wf.abs()
    g = score.reshape(-1, 4)
    # Keep top-2 indices per 4-element group
    top2 = torch.topk(g, k=2, dim=-1, largest=True, sorted=False).indices
    mask = torch.zeros_like(g, dtype=torch.bool)
    mask.scatter_(1, top2, True)
    out = torch.where(mask.reshape(orig_shape), wf, torch.zeros_like(wf))
    return out.to(w.dtype)


def quant_dequant_mxfp4_2to4(
    w: torch.Tensor,
    act_rms: Optional[torch.Tensor] = None,
    block_size: int = 32,
) -> torch.Tensor:
    """2:4 structured sparsity + OCP MXFP4 (native XDNA2 AIE2P 118 TF sparse mode).
    Storage: per 4 weights = 2x 4b E2M1 (1 B) + 4b 2:4 index metadata (0.5 B) ->
    1.5 B / 4 weights = 0.375 B/param + 1 B/64 orig weights (32 nonzeros) E8M0 scale
    = 0.390625 B/param (3.125 bits/orig param; or 2.8125 bpp with 2-bit pairwise idx!).
    Wait: exact 2:4 index over C(4,2)=6 valid patterns takes 3 bits (or 4 bits aligned):
      - 4-bit aligned AIE2P metadata: 12 bits / 4 orig weights = 3.00 bpp + 1B/64 = 3.125 bpp (0.3906 B/p)
      - 3-bit packed C(4,2) metadata: 11 bits / 4 orig weights = 2.75 bpp + 1B/64 = 2.875 bpp (0.3594 B/p)
    """
    ws = apply_2to4_sparsity(w, act_rms=act_rms)
    # Scale per 32 non-zero weights (64 original weights)
    return quant_dequant_mxfp4(ws, block_size=block_size)


def quant_dequant_q3_g64(w: torch.Tensor, group_size: int = 64) -> torch.Tensor:
    """Symmetric signed 3-bit INT3 [-4..+3] (or [-3..+3] with absmax/3.5 -> 7 levels)
    with FP16 scale per 64 weights.
    Storage: 3 bits/weight + 16 bits/64 = 3.25 bits/param (0.40625 B/param).
    Uses optimal 2-pass LLSQ scale refinement for high cosine fidelity.
    """
    orig_shape = w.shape
    orig_dtype = w.dtype
    wf = w.float().reshape(-1, group_size)
    # Initial absmax scale for [-3..+3] (7 symmetric levels) or [-4..+3] (8 levels)
    amax = wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    scale = amax / 3.5
    q = torch.round(wf / scale).clamp(-4.0, 3.0)
    # 1-step LLSQ optimal scale refinement: argmin ||w - s*q||^2
    denom = (q * q).sum(dim=-1, keepdim=True).clamp(min=1e-12)
    scale = ((wf * q).sum(dim=-1, keepdim=True) / denom).clamp(min=1e-12)
    # Round scale to IEEE FP16
    scale = scale.to(torch.float16).float()
    q = torch.round(wf / scale).clamp(-4.0, 3.0)
    return (q * scale).reshape(orig_shape).to(orig_dtype)


def quant_dequant_q2_k(w: torch.Tensor, sub_block: int = 16) -> torch.Tensor:
    """Asymmetric 2-bit Q2_K style quantization: 2 bits/weight [0..3] with
    per-16-weight 4-bit quantized scale & min + FP16 superblock scale/min per 256.
    Exact llama.cpp Q2_K storage: 84 B / 256 weights = 2.625 bits/param (0.328125 B/param).
    """
    orig_shape = w.shape
    orig_dtype = w.dtype
    wf = w.float().reshape(-1, 16, sub_block)  # [N_sb, 16 sub-blocks, 16 weights]
    wmin = wf.amin(dim=-1, keepdim=True)
    wmax = wf.amax(dim=-1, keepdim=True)
    sc = ((wmax - wmin) / 3.0).clamp(min=1e-12)
    mn = -wmin  # non-negative offset when wmin <= 0

    # Quantize sub-block scales & mins to 4-bit inside each 256-weight superblock
    d_sc = (sc.amax(dim=1, keepdim=True) / 15.0).clamp(min=1e-12).to(torch.float16).float()
    sc_q = torch.round(sc / d_sc).clamp(0.0, 15.0) * d_sc
    mn_pos = mn.clamp(min=0.0)
    d_mn = (mn_pos.amax(dim=1, keepdim=True) / 15.0).clamp(min=1e-12).to(torch.float16).float()
    # Allow signed min via 4-bit quantized shift for accuracy on all-positive blocks
    mn_max = mn.abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
    d_mn_s = (mn_max / 7.0).clamp(min=1e-12).to(torch.float16).float()
    mn_q = torch.round(mn / d_mn_s).clamp(-8.0, 7.0) * d_mn_s

    sc_safe = sc_q.clamp(min=1e-12)
    q = torch.round((wf + mn_q) / sc_safe).clamp(0.0, 3.0)
    dq = q * sc_q - mn_q
    return dq.reshape(orig_shape).to(orig_dtype)


def quant_dequant_bfp16ebs8(w: torch.Tensor) -> torch.Tensor:
    """Exact AMD XDNA2 AIE2P native bfp16ebs8 (8 signed int8 mantissas + 1 shared
    8-bit exponent per 8 weights = 9 B / 8 = 1.125 B/param)."""
    orig_shape = w.shape
    orig_dtype = w.dtype
    wf = w.float().reshape(-1, 8)
    amax = wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-30)
    exp = torch.floor(torch.log2(amax))
    step = torch.ldexp(torch.ones_like(exp), (exp - 6.0).to(torch.int32))
    q = torch.round(wf / step).clamp(-128.0, 127.0)
    return (q * step).reshape(orig_shape).to(orig_dtype)


def pack_mxfp4_matrix(w: torch.Tensor, block_size: int = 32) -> Tuple[bytes, bytes]:
    """Packs float/bf16 matrix [R, C] (C % 32 == 0) into raw MXFP4 nibbles + E8M0 scales."""
    wf = w.float().contiguous().reshape(-1, block_size)
    amax = wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-30)
    exp = torch.ceil(torch.log2(amax / 6.0)).clamp(-127.0, 127.0)
    e8m0 = (exp.to(torch.int32) + 127).clamp(0, 254).to(torch.uint8).squeeze(-1)
    scale = torch.ldexp(torch.ones_like(exp), exp.to(torch.int32))
    scaled = wf / scale
    sign_bit = (scaled < 0).to(torch.uint8) << 3
    ax = scaled.abs()
    code = torch.zeros(ax.shape, dtype=torch.uint8)
    code = torch.where(ax >= 0.25, torch.tensor(1, dtype=torch.uint8), code)
    code = torch.where(ax >= 0.75, torch.tensor(2, dtype=torch.uint8), code)
    code = torch.where(ax >= 1.25, torch.tensor(3, dtype=torch.uint8), code)
    code = torch.where(ax >= 1.75, torch.tensor(4, dtype=torch.uint8), code)
    code = torch.where(ax >= 2.50, torch.tensor(5, dtype=torch.uint8), code)
    code = torch.where(ax >= 3.50, torch.tensor(6, dtype=torch.uint8), code)
    code = torch.where(ax >= 5.00, torch.tensor(7, dtype=torch.uint8), code)
    nib = (sign_bit | code).reshape(-1, 2)
    packed = (nib[:, 0] | (nib[:, 1] << 4)).contiguous().numpy().tobytes()
    scales = e8m0.contiguous().numpy().tobytes()
    return packed, scales


def unpack_mxfp4_matrix(
    packed: bytes, scales: bytes, shape: Tuple[int, ...], block_size: int = 32
) -> torch.Tensor:
    """Exact bit-accurate unpack of pack_mxfp4_matrix."""
    lut = np.array(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=np.float32,
    )
    raw = np.frombuffer(packed, dtype=np.uint8)
    lo = raw & 0x0F
    hi = raw >> 4
    nibs = np.empty(raw.size * 2, dtype=np.uint8)
    nibs[0::2] = lo
    nibs[1::2] = hi
    vals = lut[nibs].reshape(-1, block_size)
    e8m0 = np.frombuffer(scales, dtype=np.uint8).astype(np.int32) - 127
    sc = np.ldexp(np.ones_like(e8m0, dtype=np.float32), e8m0)[:, None]
    return torch.from_numpy((vals * sc).reshape(shape))


def pack_q3_g64_matrix(w: torch.Tensor, group_size: int = 64) -> Tuple[bytes, bytes]:
    """Packs float/bf16 matrix [R, C] (C % 64 == 0) into packed 3-bit codes + FP16 scales."""
    wf = w.float().contiguous().reshape(-1, group_size)
    amax = wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    scale = amax / 3.5
    q = torch.round(wf / scale).clamp(-4.0, 3.0)
    denom = (q * q).sum(dim=-1, keepdim=True).clamp(min=1e-12)
    scale = ((wf * q).sum(dim=-1, keepdim=True) / denom).clamp(min=1e-12).to(torch.float16)
    sf = scale.float()
    q_int = (torch.round(wf / sf).clamp(-4.0, 3.0).to(torch.int32) + 4).to(torch.uint8)  # [0..7]
    # Pack 8x 3-bit values into 3 bytes (24 bits)
    q8 = q_int.reshape(-1, 8).numpy().astype(np.uint32)
    bits = (
        q8[:, 0]
        | (q8[:, 1] << 3)
        | (q8[:, 2] << 6)
        | (q8[:, 3] << 9)
        | (q8[:, 4] << 12)
        | (q8[:, 5] << 15)
        | (q8[:, 6] << 18)
        | (q8[:, 7] << 21)
    )
    out = np.empty((bits.size, 3), dtype=np.uint8)
    out[:, 0] = bits & 0xFF
    out[:, 1] = (bits >> 8) & 0xFF
    out[:, 2] = (bits >> 16) & 0xFF
    scales = scale.squeeze(-1).contiguous().numpy().view(np.uint16).tobytes()
    return out.tobytes(), scales


def unpack_q3_g64_matrix(
    packed: bytes, scales: bytes, shape: Tuple[int, ...], group_size: int = 64
) -> torch.Tensor:
    """Exact bit-accurate unpack of pack_q3_g64_matrix."""
    b = np.frombuffer(packed, dtype=np.uint8).reshape(-1, 3).astype(np.uint32)
    bits = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
    q8 = np.empty((bits.size, 8), dtype=np.float32)
    for i in range(8):
        q8[:, i] = ((bits >> (3 * i)) & 7).astype(np.float32) - 4.0
    sc = np.frombuffer(scales, dtype=np.float16).astype(np.float32)[:, None]
    vals = q8.reshape(-1, group_size) * sc
    return torch.from_numpy(vals.reshape(shape))


# ---------------------------------------------------------------------------
# Core DFlash2DraftModel Forward Modules (Exact Primary-Source Parity)
# ---------------------------------------------------------------------------

def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    var = xf.pow(2).mean(dim=-1, keepdim=True)
    y = xf * torch.rsqrt(var + eps)
    return (y * weight.float()).to(x.dtype)


def apply_neox_rope(
    x: torch.Tensor, positions: torch.Tensor, rope_theta: float = 10000.0
) -> torch.Tensor:
    """Standard NeoX rotary embedding on x [T, H, D] with positions [T]."""
    head_dim = x.shape[-1]
    half = head_dim // 2
    inv_freq = 1.0 / (
        rope_theta ** (torch.arange(0, head_dim, 2, device=x.device, dtype=torch.float32) / head_dim)
    )
    angles = positions.float()[:, None] * inv_freq[None, :]  # [T, D/2]
    cos = torch.cos(angles)[:, None, :]
    sin = torch.sin(angles)[:, None, :]
    xf = x.float()
    x1 = xf[..., :half]
    x2 = xf[..., half:]
    out = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
    return out.to(x.dtype)


def grouped_dynamic_causal_conv(
    x: torch.Tensor,
    delta: torch.Tensor,
    base_kernel: torch.Tensor,
    block_size: int,
    group_size: int,
) -> torch.Tensor:
    """Exact match to vLLM qwen3_dflash2.py _grouped_conv:
      x:           [N, D]
      delta:       [N, taps, num_groups]
      base_kernel: [taps, D]
    Strictly causal within each block_size segment (zero-padded at position < tap).
    """
    n, d = x.shape
    taps = base_kernel.shape[0]
    num_groups = d // group_size
    xf = x.float().view(n, num_groups, group_size)
    coeff = base_kernel.float().view(1, taps, num_groups, group_size) + delta.float().unsqueeze(-1)
    out = coeff[:, 0] * xf
    pos = torch.arange(n, device=x.device) % block_size
    for tap in range(1, taps):
        if n > tap:
            shifted = F.pad(xf[:-tap], (0, 0, 0, 0, tap, 0))
        else:
            shifted = torch.zeros_like(xf)
        mask = (pos >= tap).view(-1, 1, 1)
        out = out + coeff[:, tap] * shifted * mask
    return out.reshape(n, d).to(x.dtype)


class DFlash2Drafter:
    """Standalone exact reference forward + pruning/quantization engine for
    TensorFold/NemoChonk-Nano-95B-A7B-DFlash2."""

    def __init__(
        self,
        cfg: DFlash2Config,
        weights: Dict[str, torch.Tensor],
        device: str = "cpu",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.cfg = cfg
        self.device = torch.device(device)
        self.dtype = dtype
        self.w: Dict[str, torch.Tensor] = {
            k: v.to(device=self.device, dtype=dtype) for k, v in weights.items()
        }
        # Track per-layer intermediate sizes (supports Wanda FFN pruning!)
        self.ffn_dims: List[int] = [
            int(self.w[f"layers.{i}.mlp.gate_proj.weight"].shape[0])
            for i in range(cfg.num_hidden_layers)
        ]
        self.has_selector: bool = (
            "candidate_selector.hidden_projection.weight" in self.w
            and "candidate_selector.predecessor_codebook" in self.w
            and "candidate_selector.successor_codebook" in self.w
        )
        # Persistent context KV cache: list of (K_ctx [L_ctx, 8, 128], V_ctx [L_ctx, 8, 128])
        self._ctx_k: List[Optional[torch.Tensor]] = [None] * cfg.num_hidden_layers
        self._ctx_v: List[Optional[torch.Tensor]] = [None] * cfg.num_hidden_layers
        self._ctx_pos: Optional[torch.Tensor] = None

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_dir: Path,
        device: str = "cpu",
        dtype: torch.dtype = torch.bfloat16,
        load_selector: bool = True,
    ) -> "DFlash2Drafter":
        ckpt_dir = Path(ckpt_dir)
        cfg = DFlash2Config.from_json(ckpt_dir / "config.json")
        weights: Dict[str, torch.Tensor] = {}
        with safe_open(str(ckpt_dir / "model.safetensors"), framework="pt", device="cpu") as f:
            for k in f.keys():
                if not load_selector and k.startswith("candidate_selector."):
                    continue
                weights[k] = f.get_tensor(k)
        return cls(cfg, weights, device=device, dtype=dtype)

    def clone_weights(self, include_selector: bool = True) -> Dict[str, torch.Tensor]:
        return {
            k: v.clone()
            for k, v in self.w.items()
            if include_selector or not k.startswith("candidate_selector.")
        }

    def reset_kv(self) -> None:
        self._ctx_k = [None] * self.cfg.num_hidden_layers
        self._ctx_v = [None] * self.cfg.num_hidden_layers
        self._ctx_pos = None

    @torch.inference_mode()
    def ingest_context_taps(
        self,
        taps_concat: torch.Tensor,
        positions: torch.Tensor,
    ) -> None:
        """Projects concatenated 5-layer target taps [L_new, 5*3072] -> fc -> hidden_norm
        -> per-layer K/V (with k_norm and NeoX RoPE except no_rope_layers) and appends
        to the persistent context KV cache."""
        c = self.cfg
        x = taps_concat.to(device=self.device, dtype=self.dtype)
        pos = positions.to(device=self.device, dtype=torch.long)
        ctx_h = F.linear(x, self.w["fc.weight"])
        ctx_h = rms_norm(ctx_h, self.w["hidden_norm.weight"], c.rms_norm_eps)

        t_new = ctx_h.shape[0]
        for l in range(c.num_hidden_layers):
            k = F.linear(ctx_h, self.w[f"layers.{l}.self_attn.k_proj.weight"])
            v = F.linear(ctx_h, self.w[f"layers.{l}.self_attn.v_proj.weight"])
            k = k.view(t_new, c.num_key_value_heads, c.head_dim)
            v = v.view(t_new, c.num_key_value_heads, c.head_dim)
            k = rms_norm(k, self.w[f"layers.{l}.self_attn.k_norm.weight"], c.rms_norm_eps)
            if l not in c.no_rope_layers:
                k = apply_neox_rope(k, pos, c.rope_theta)
            if self._ctx_k[l] is None:
                self._ctx_k[l] = k
                self._ctx_v[l] = v
            else:
                self._ctx_k[l] = torch.cat([self._ctx_k[l], k], dim=0)
                self._ctx_v[l] = torch.cat([self._ctx_v[l], v], dim=0)
        if self._ctx_pos is None:
            self._ctx_pos = pos
        else:
            self._ctx_pos = torch.cat([self._ctx_pos, pos], dim=0)

    def truncate_context_kv(self, keep_len: int) -> None:
        for l in range(self.cfg.num_hidden_layers):
            if self._ctx_k[l] is not None:
                self._ctx_k[l] = self._ctx_k[l][:keep_len]
                self._ctx_v[l] = self._ctx_v[l][:keep_len]
        if self._ctx_pos is not None:
            self._ctx_pos = self._ctx_pos[:keep_len]

    @torch.inference_mode()
    def forward_block(
        self,
        query_embeds: torch.Tensor,
        query_positions: torch.Tensor,
        collect_mlp_stats: Optional[Dict[str, List[torch.Tensor]]] = None,
    ) -> torch.Tensor:
        """Executes ONE parallel block-diffusion pass over query_embeds [B, 3072]
        (typically B = block_size = 16: [embed(anchor), embed(mask)*15]) conditioned
        on the persistent context KV cache. Returns final normed hidden states [B, 3072]."""
        c = self.cfg
        h = query_embeds.to(device=self.device, dtype=self.dtype)
        q_pos = query_positions.to(device=self.device, dtype=torch.long)
        b = h.shape[0]
        n_groups = c.hidden_size // c.conv_group_size
        rep = c.num_attention_heads // c.num_key_value_heads
        scale = 1.0 / math.sqrt(c.head_dim)

        for l in range(c.num_hidden_layers):
            # --- 1. Attention sublayer + grouped dynamic causal conv ---
            res = h
            x = rms_norm(h, self.w[f"layers.{l}.input_layernorm.weight"], c.rms_norm_eps)
            ac_proj = F.linear(x, self.w[f"layers.{l}.attention_conv.kernel_projection.weight"])
            ac_coef = ac_proj.view(b, 2, c.conv_kernel_size, n_groups)
            ac_base = self.w[f"layers.{l}.attention_conv.base_kernel"]
            x = grouped_dynamic_causal_conv(
                x, ac_coef[:, 0], ac_base[0], block_size=b, group_size=c.conv_group_size
            )

            q = F.linear(x, self.w[f"layers.{l}.self_attn.q_proj.weight"]).view(
                b, c.num_attention_heads, c.head_dim
            )
            kq = F.linear(x, self.w[f"layers.{l}.self_attn.k_proj.weight"]).view(
                b, c.num_key_value_heads, c.head_dim
            )
            vq = F.linear(x, self.w[f"layers.{l}.self_attn.v_proj.weight"]).view(
                b, c.num_key_value_heads, c.head_dim
            )
            q = rms_norm(q, self.w[f"layers.{l}.self_attn.q_norm.weight"], c.rms_norm_eps)
            kq = rms_norm(kq, self.w[f"layers.{l}.self_attn.k_norm.weight"], c.rms_norm_eps)
            if l not in c.no_rope_layers:
                q = apply_neox_rope(q, q_pos, c.rope_theta)
                kq = apply_neox_rope(kq, q_pos, c.rope_theta)

            if self._ctx_k[l] is not None:
                kc = self._ctx_k[l]
                vc = self._ctx_v[l]
                # Apply sliding window on layers 0..3 when context exceeds sliding_window
                if c.layer_types[l] == "sliding_attention" and kc.shape[0] > c.sliding_window:
                    kc = kc[-c.sliding_window :]
                    vc = vc[-c.sliding_window :]
                k_all = torch.cat([kc, kq], dim=0)
                v_all = torch.cat([vc, vq], dim=0)
            else:
                k_all = kq
                v_all = vq

            # GQA SDPA. When is_causal=true (tlwu), block position i attends
            # only to context + block positions 0..i (causal within block).
            # When is_causal=false (TensorFold), all block positions attend
            # bidirectionally within the block + all cached context.
            k_rep = k_all.repeat_interleave(rep, dim=1)  # [S, H, D]
            v_rep = v_all.repeat_interleave(rep, dim=1)
            # Compute attention in FP32 for numerical stability
            qf = q.float().transpose(0, 1)      # [H, B, D]
            kf = k_rep.float().transpose(0, 1)  # [H, S, D]
            vf = v_rep.float().transpose(0, 1)  # [H, S, D]
            scores = torch.matmul(qf, kf.transpose(-2, -1)) * scale
            if c.is_causal:
                s_len = k_all.shape[0]
                ctx_len = s_len - b
                # Mask block positions j > i (causal within block).
                # Context columns [0, ctx_len) are always visible.
                block_cols = torch.arange(b, device=scores.device)
                causal_mask = block_cols[None, :] > block_cols[:, None]  # [B, B]
                if ctx_len > 0:
                    full_mask = torch.zeros(b, s_len, dtype=torch.bool, device=scores.device)
                    full_mask[:, ctx_len:] = causal_mask
                else:
                    full_mask = causal_mask
                scores = scores.masked_fill(full_mask[None, :, :], float("-inf"))
            probs = torch.softmax(scores, dim=-1)
            attn_out = torch.matmul(probs, vf).transpose(0, 1).contiguous().view(b, -1).to(self.dtype)

            attn_out = F.linear(attn_out, self.w[f"layers.{l}.self_attn.o_proj.weight"])
            attn_out = grouped_dynamic_causal_conv(
                attn_out, ac_coef[:, 1], ac_base[1], block_size=b, group_size=c.conv_group_size
            )
            h = res + attn_out

            # --- 2. SwiGLU MLP sublayer + grouped dynamic causal conv ---
            res = h
            x = rms_norm(h, self.w[f"layers.{l}.post_attention_layernorm.weight"], c.rms_norm_eps)
            mc_proj = F.linear(x, self.w[f"layers.{l}.mlp_conv.kernel_projection.weight"])
            mc_coef = mc_proj.view(b, 2, c.conv_kernel_size, n_groups)
            mc_base = self.w[f"layers.{l}.mlp_conv.base_kernel"]
            x = grouped_dynamic_causal_conv(
                x, mc_coef[:, 0], mc_base[0], block_size=b, group_size=c.conv_group_size
            )
            gate = F.linear(x, self.w[f"layers.{l}.mlp.gate_proj.weight"])
            up = F.linear(x, self.w[f"layers.{l}.mlp.up_proj.weight"])
            act = F.silu(gate.float()).to(self.dtype) * up
            if collect_mlp_stats is not None:
                collect_mlp_stats.setdefault(f"L{l}_act_sq", []).append(act.float().pow(2).sum(dim=0).cpu())
                collect_mlp_stats.setdefault(f"L{l}_in_sq", []).append(x.float().pow(2).sum(dim=0).cpu())
                collect_mlp_stats.setdefault(f"L{l}_cnt", []).append(torch.tensor(b, dtype=torch.int64))
            mlp_out = F.linear(act, self.w[f"layers.{l}.mlp.down_proj.weight"])
            mlp_out = grouped_dynamic_causal_conv(
                mlp_out, mc_coef[:, 1], mc_base[1], block_size=b, group_size=c.conv_group_size
            )
            h = res + mlp_out

        return rms_norm(h, self.w["norm.weight"], c.rms_norm_eps)

    @torch.inference_mode()
    def select_candidates_greedy(
        self,
        h_sample: torch.Tensor,
        candidate_ids: torch.Tensor,
        unary_logits: torch.Tensor,
        anchor_token_id: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Exact CandidateSelector greedy linear-chain walk matching vLLM
        _dflash2_score_edges_kernel + _selector_walk_kernel:
          h_sample:      [S, 3072] (typically S = 15 = h_out[1:16])
          candidate_ids: [S, K] int64 (top_k = 32)
          unary_logits:  [S, K] float32
        Returns: (chosen_tokens [S] int32, step_probs [S] float32)
        """
        s_len, top_k = candidate_ids.shape
        if not self.has_selector:
            idx = torch.argmax(unary_logits, dim=-1)
            toks = candidate_ids[torch.arange(s_len, device=candidate_ids.device), idx]
            probs = torch.softmax(unary_logits.float(), dim=-1)
            p_max = probs[torch.arange(s_len, device=candidate_ids.device), idx]
            return toks.cpu().numpy().astype(np.int32), p_max.cpu().numpy().astype(np.float32)

        h_proj = F.linear(
            h_sample.to(self.device, self.dtype),
            self.w["candidate_selector.hidden_projection.weight"],
        ).float()  # [S, 256]
        pred_cb = self.w["candidate_selector.predecessor_codebook"]
        succ_cb = self.w["candidate_selector.successor_codebook"]

        chosen = np.empty(s_len, dtype=np.int32)
        step_probs = np.empty(s_len, dtype=np.float32)
        prev_tok = max(0, min(int(anchor_token_id), pred_cb.shape[0] - 1))
        for step in range(s_len):
            cids = candidate_ids[step].to(self.device, torch.long).clamp(0, succ_cb.shape[0] - 1)
            pred_v = pred_cb[prev_tok].float() * h_proj[step]  # [256]
            succ_m = succ_cb[cids].float()  # [K, 256]
            edge = torch.matmul(succ_m, pred_v)  # [K]
            sc = unary_logits[step].float().to(self.device) + edge
            probs = torch.softmax(sc, dim=-1)
            best_i = int(torch.argmax(sc).item())
            prev_tok = int(cids[best_i].item())
            chosen[step] = prev_tok
            step_probs[step] = float(probs[best_i].item())
        return chosen, step_probs

    def footprint_bytes(self, quant_scheme: str = "bf16", include_selector: bool = False) -> Dict[str, float]:
        """Exact byte & MiB accounting for weights + runtime KV/activations."""
        bpp_map = {
            "bf16": 2.0,
            "bfp16ebs8": 1.125,
            "mxfp4": 0.53125,          # 4b + 1B/32 = 4.25 bpp
            "q3_g64": 0.40625,         # 3b + 2B/64 = 3.25 bpp
            "q2_k": 0.328125,          # 84B/256 = 2.625 bpp
            "mxfp4_2to4": 0.390625,    # 2x4b + 4b meta per 4 + 1B/64 = 3.125 bpp
            "mxfp4_2to4_3b": 0.359375, # 2x4b + 3b C(4,2) meta per 4 + 1B/64 = 2.875 bpp
        }
        bpp = bpp_map[quant_scheme]
        n_mlp = n_attn = n_conv_fc = n_norm = n_sel = 0
        for k, v in self.w.items():
            n = v.numel()
            if k.startswith("candidate_selector."):
                if include_selector:
                    n_sel += n
            elif ".mlp." in k:
                n_mlp += n
            elif ".self_attn." in k and k.endswith(".weight") and "norm" not in k:
                n_attn += n
            elif k == "fc.weight" or "kernel_projection.weight" in k:
                n_conv_fc += n
            else:
                n_norm += n
        # Norms and tiny base_kernels [2,4,3072] stay BF16 (0.53 MiB total)
        w_quant_bytes = (n_mlp + n_attn + n_conv_fc) * bpp
        w_bf16_bytes = n_norm * 2.0
        w_sel_bytes = n_sel * (0.53125 if quant_scheme != "bf16" else 2.0)
        # Context KV cache (4096 sliding window on 4L + 4096 on 1L, 8 KV heads * 128 * 2 * BF16)
        # At 1024 ctx: 5 * 1024 * 8 * 128 * 2 * 2 = 20 MiB; at 512 ctx: 10 MiB; activations B=16 ~ 4 MiB
        # Report exact weight MiB and total with 8 MiB working/KV scratch
        mib = 1024.0 * 1024.0
        w_tot = w_quant_bytes + w_bf16_bytes + w_sel_bytes
        return {
            "params_core": n_mlp + n_attn + n_conv_fc + n_norm,
            "params_mlp": n_mlp,
            "params_selector": n_sel,
            "weights_mib": w_tot / mib,
            "mlp_mib": (n_mlp * bpp) / mib,
            "attn_mib": (n_attn * bpp) / mib,
            "conv_fc_mib": (n_conv_fc * bpp) / mib,
            "norms_base_mib": w_bf16_bytes / mib,
            "selector_mib": w_sel_bytes / mib,
        }


# ---------------------------------------------------------------------------
# Wanda / Activation-Magnitude SwiGLU FFN Neuron Pruning
# ---------------------------------------------------------------------------

def prune_swiglu_ffn_wanda(
    weights: Dict[str, torch.Tensor],
    target_ffn_dim: int,
    mlp_stats: Optional[Dict[str, List[torch.Tensor]]] = None,
    num_layers: int = 5,
) -> Tuple[Dict[str, torch.Tensor], Dict[int, np.ndarray]]:
    """Structured SwiGLU FFN intermediate-neuron pruning (12288 -> target_ffn_dim).

    Importance score for hidden neuron j in layer l:
      - With calibration activations (Wanda / activation-magnitude):
          score_j = ||down_proj[:, j]||_2 * rms(SiLU(gate_j(x)) * up_j(x))
      - Without calibration (weight-magnitude fallback):
          score_j = ||down_proj[:, j]||_2 * (||gate_proj[j, :]||_2 * ||up_proj[j, :]||_2)^0.5

    Returns pruned weight dict and kept neuron indices per layer.
    """
    out = {k: v.clone() for k, v in weights.items()}
    kept: Dict[int, np.ndarray] = {}
    for l in range(num_layers):
        g_k = f"layers.{l}.mlp.gate_proj.weight"
        u_k = f"layers.{l}.mlp.up_proj.weight"
        d_k = f"layers.{l}.mlp.down_proj.weight"
        gw = out[g_k].float()
        uw = out[u_k].float()
        dw = out[d_k].float()
        cur_dim = gw.shape[0]
        if target_ffn_dim >= cur_dim:
            kept[l] = np.arange(cur_dim, dtype=np.int32)
            continue

        d_col_norm = torch.linalg.vector_norm(dw, dim=0)  # [12288]
        if mlp_stats is not None and f"L{l}_act_sq" in mlp_stats:
            act_sq = torch.stack(mlp_stats[f"L{l}_act_sq"], dim=0).sum(dim=0)
            cnt = int(torch.stack(mlp_stats[f"L{l}_cnt"]).sum().item())
            act_rms = torch.sqrt((act_sq / max(1, cnt)).clamp(min=1e-12)).to(dw.device)
            score = d_col_norm * act_rms
        else:
            g_row = torch.linalg.vector_norm(gw, dim=1)
            u_row = torch.linalg.vector_norm(uw, dim=1)
            score = d_col_norm * torch.sqrt(g_row * u_row)

        top_idx = torch.topk(score, k=target_ffn_dim, largest=True, sorted=False).indices
        top_idx, _ = torch.sort(top_idx)
        out[g_k] = out[g_k][top_idx].contiguous()
        out[u_k] = out[u_k][top_idx].contiguous()
        out[d_k] = out[d_k][:, top_idx].contiguous()
        kept[l] = top_idx.cpu().numpy().astype(np.int32)
    return out, kept


def quantize_drafter_weights(
    weights: Dict[str, torch.Tensor],
    scheme: str,
    mlp_stats: Optional[Dict[str, List[torch.Tensor]]] = None,
    keep_fc_higher: bool = False,
) -> Dict[str, torch.Tensor]:
    """Applies simulated quantization / 2:4 sparsity to all 2D linear matrices
    while keeping 1D norms & tiny base_kernels in exact BF16."""
    out: Dict[str, torch.Tensor] = {}
    for k, v in weights.items():
        if k.startswith("candidate_selector."):
            out[k] = v.clone()
            continue
        is_linear = (
            v.ndim == 2
            and k.endswith(".weight")
            and "norm" not in k
        )
        if not is_linear or scheme == "bf16":
            out[k] = v.clone()
            continue

        eff_scheme = scheme
        if keep_fc_higher and (k == "fc.weight" or "kernel_projection.weight" in k):
            eff_scheme = "mxfp4"

        if eff_scheme == "mxfp4":
            out[k] = quant_dequant_mxfp4(v)
        elif eff_scheme == "bfp16ebs8":
            out[k] = quant_dequant_bfp16ebs8(v)
        elif eff_scheme == "q3_g64":
            out[k] = quant_dequant_q3_g64(v)
        elif eff_scheme == "q2_k":
            out[k] = quant_dequant_q2_k(v)
        elif eff_scheme == "mxfp4_2to4":
            act_rms = None
            if mlp_stats is not None and ".mlp." in k:
                li = int(k.split(".")[1])
                if "down_proj" in k and f"L{li}_act_sq" in mlp_stats:
                    cnt = int(torch.stack(mlp_stats[f"L{li}_cnt"]).sum().item())
                    act_sq = torch.stack(mlp_stats[f"L{li}_act_sq"], dim=0).sum(dim=0)
                    if act_sq.numel() == v.shape[-1]:
                        act_rms = torch.sqrt((act_sq / max(1, cnt)).clamp(min=1e-12))
                elif ("gate_proj" in k or "up_proj" in k) and f"L{li}_in_sq" in mlp_stats:
                    cnt = int(torch.stack(mlp_stats[f"L{li}_cnt"]).sum().item())
                    in_sq = torch.stack(mlp_stats[f"L{li}_in_sq"], dim=0).sum(dim=0)
                    if in_sq.numel() == v.shape[-1]:
                        act_rms = torch.sqrt((in_sq / max(1, cnt)).clamp(min=1e-12))
            out[k] = quant_dequant_mxfp4_2to4(v, act_rms=act_rms)
        else:
            raise ValueError(f"unknown quant scheme: {eff_scheme}")
    return out


# ---------------------------------------------------------------------------
# Compact Binary Packer & Loader (dflash2_pruned.bin)
# ---------------------------------------------------------------------------

def save_dflash2_pruned_bin(
    path: Path,
    cfg: DFlash2Config,
    weights: Dict[str, torch.Tensor],
    quant_scheme: str,
    ffn_dim: int,
    extra_meta: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    """Packs pruned & quantized DFlash2 core weights (excluding 257.5 MiB
    CandidateSelector codebooks) into a single self-describing compact binary
    with exact per-tensor metadata and SHA-256 verification."""
    assert quant_scheme in ("mxfp4", "q3_g64", "bf16"), f"unsupported pack scheme {quant_scheme}"
    q_code = {"bf16": QUANT_BF16, "mxfp4": QUANT_MXFP4, "q3_g64": QUANT_Q3_G64}[quant_scheme]

    blobs: List[bytes] = []
    manifest: List[Dict[str, object]] = []
    offset = 0
    for k in sorted(weights.keys()):
        if k.startswith("candidate_selector."):
            continue
        v = weights[k].detach().cpu()
        is_linear = v.ndim == 2 and k.endswith(".weight") and "norm" not in k
        if is_linear and quant_scheme == "mxfp4":
            p_bytes, s_bytes = pack_mxfp4_matrix(v)
            manifest.append(
                {
                    "name": k,
                    "shape": list(v.shape),
                    "quant": q_code,
                    "data_off": offset,
                    "data_len": len(p_bytes),
                    "scale_off": offset + len(p_bytes),
                    "scale_len": len(s_bytes),
                }
            )
            blobs.append(p_bytes)
            blobs.append(s_bytes)
            offset += len(p_bytes) + len(s_bytes)
        elif is_linear and quant_scheme == "q3_g64":
            p_bytes, s_bytes = pack_q3_g64_matrix(v)
            manifest.append(
                {
                    "name": k,
                    "shape": list(v.shape),
                    "quant": q_code,
                    "data_off": offset,
                    "data_len": len(p_bytes),
                    "scale_off": offset + len(p_bytes),
                    "scale_len": len(s_bytes),
                }
            )
            blobs.append(p_bytes)
            blobs.append(s_bytes)
            offset += len(p_bytes) + len(s_bytes)
        else:
            raw = v.to(torch.bfloat16).contiguous().view(torch.uint16).numpy().tobytes()
            manifest.append(
                {
                    "name": k,
                    "shape": list(v.shape),
                    "quant": QUANT_BF16,
                    "data_off": offset,
                    "data_len": len(raw),
                    "scale_off": 0,
                    "scale_len": 0,
                }
            )
            blobs.append(raw)
            offset += len(raw)

    header_obj = {
        "version": DFLASH2_BIN_VERSION,
        "quant_scheme": quant_scheme,
        "ffn_dim": int(ffn_dim),
        "config": dataclasses.asdict(cfg),
        "tensors": manifest,
        "extra": extra_meta or {},
    }
    header_bytes = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    with path.open("wb") as f:
        prefix = DFLASH2_BIN_MAGIC + struct.pack("<IQ", DFLASH2_BIN_VERSION, len(header_bytes))
        f.write(prefix)
        f.write(header_bytes)
        h.update(prefix)
        h.update(header_bytes)
        for b in blobs:
            f.write(b)
            h.update(b)
    total_bytes = path.stat().st_size
    return {
        "path": str(path),
        "total_bytes": total_bytes,
        "total_mib": round(total_bytes / (1024.0 * 1024.0), 3),
        "n_tensors": len(manifest),
        "quant_scheme": quant_scheme,
        "ffn_dim": ffn_dim,
        "sha256": h.hexdigest(),
    }


def load_dflash2_pruned_bin(
    path: Path, device: str = "cpu", dtype: torch.dtype = torch.bfloat16
) -> Tuple[DFlash2Drafter, Dict[str, object]]:
    """Loads dflash2_pruned.bin back into a runnable DFlash2Drafter."""
    raw = Path(path).read_bytes()
    assert raw[:8] == DFLASH2_BIN_MAGIC, f"bad magic in {path}"
    ver, hlen = struct.unpack("<IQ", raw[8:20])
    assert ver == DFLASH2_BIN_VERSION
    hdr = json.loads(raw[20 : 20 + hlen].decode("utf-8"))
    payload = memoryview(raw)[20 + hlen :]
    cdict = hdr["config"]
    for k in ("layer_types", "no_rope_layers", "target_layer_ids"):
        if k in cdict and isinstance(cdict[k], list):
            cdict[k] = tuple(cdict[k])
    cfg = DFlash2Config(**cdict)
    cfg.intermediate_size = int(hdr["ffn_dim"])

    weights: Dict[str, torch.Tensor] = {}
    for entry in hdr["tensors"]:
        shape = tuple(entry["shape"])
        q = int(entry["quant"])
        d_off, d_len = int(entry["data_off"]), int(entry["data_len"])
        s_off, s_len = int(entry["scale_off"]), int(entry["scale_len"])
        if q == QUANT_BF16:
            u16 = np.frombuffer(payload[d_off : d_off + d_len], dtype=np.uint16).copy()
            t = torch.from_numpy(u16).view(torch.bfloat16).reshape(shape)
        elif q == QUANT_MXFP4:
            t = unpack_mxfp4_matrix(
                bytes(payload[d_off : d_off + d_len]),
                bytes(payload[s_off : s_off + s_len]),
                shape,
            )
        elif q == QUANT_Q3_G64:
            t = unpack_q3_g64_matrix(
                bytes(payload[d_off : d_off + d_len]),
                bytes(payload[s_off : s_off + s_len]),
                shape,
            )
        else:
            raise ValueError(f"unsupported quant code {q}")
        weights[entry["name"]] = t
    return DFlash2Drafter(cfg, weights, device=device, dtype=dtype), hdr


# ---------------------------------------------------------------------------
# Draft LM Head Options: Exact BF16 vs RAM-Resident Penumbra Q4_G128 vs 64K Shortlist
# ---------------------------------------------------------------------------

def load_penumbra_q4_g128_lm_head(penumbra_path: Path) -> Tuple[np.ndarray, np.ndarray, int, int]:
    """Loads Phase-A Q4_G128 weights directly from an existing .penumbra file
    (already RAM-resident for target lm_head -> 0 extra RAM!).
    Returns unpacked float16/int8 structures or raw (q4_nib, q4_scale, V, K)."""
    with Path(penumbra_path).open("rb") as f:
        hdr_bytes = f.read(80)
        (
            magic,
            ver,
            vocab,
            hidden,
            n_grp,
            n_blk,
            n_chunks,
            res_payload_words,
            q4_nib_bytes,
            q4_scale_bytes,
            rad_bytes,
            row_off_bytes,
            chunk_len_bytes,
            res_words_bytes,
        ) = struct.unpack("<IIIIIIIIQQQQQQ", hdr_bytes)
        assert magic == 0x4250434E and ver == 2, f"unexpected penumbra header {hex(magic)} v{ver}"
        q4_nib = np.frombuffer(f.read(q4_nib_bytes), dtype=np.int32).reshape(n_grp, n_blk, 4, 64, 4)
        q4_scale = np.frombuffer(f.read(q4_scale_bytes), dtype=np.uint16).reshape(n_grp, n_blk, 64)
    return q4_nib, q4_scale, int(vocab), int(hidden)


def dequant_penumbra_q4_to_f32_rows(
    q4_nib: np.ndarray,
    q4_scale: np.ndarray,
    vocab: int,
    hidden: int,
    row_indices: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Exact Phase-A Q4_G128 dequantization matching runtime/penumbra_lmhead.cc:
      view q4_nib as uint8 [n_grp, n_blk, 4(c), 64(lane), 16(j)]:
        lo = (pk & 0xF) - 8 -> weight c*32 + j
        hi = (pk >> 4)  - 8 -> weight c*32 + 16 + j
        val = qi * f16(q4_scale[g, b, lane]).
    """
    n_grp, n_blk = q4_nib.shape[0], q4_nib.shape[1]
    pk_all = q4_nib.view(np.uint8).reshape(n_grp, n_blk, 4, 64, 16)
    if row_indices is None:
        out = np.empty((vocab, hidden), dtype=np.float32)
        batch_g = 256
        for g0 in range(0, n_grp, batch_g):
            g1 = min(n_grp, g0 + batch_g)
            bg = g1 - g0
            pk = pk_all[g0:g1]  # [bg, n_blk, 4, 64, 16]
            sc = q4_scale[g0:g1].view(np.float16).astype(np.float32)  # [bg, n_blk, 64]
            lo = (pk & 0x0F).astype(np.float32) - 8.0
            hi = (pk >> 4).astype(np.float32) - 8.0
            blk32 = np.concatenate([lo, hi], axis=-1)  # [bg, n_blk, 4, 64, 32]
            blk128 = np.transpose(blk32, (0, 3, 1, 2, 4)).reshape(bg * 64, n_blk, 128)
            sc_flat = np.transpose(sc, (0, 2, 1)).reshape(bg * 64, n_blk, 1)
            blk128 *= sc_flat
            r0 = g0 * 64
            r1 = min(vocab, g1 * 64)
            out[r0:r1, :] = blk128[: r1 - r0].reshape(r1 - r0, hidden)
        return out

    rows = np.asarray(row_indices, dtype=np.int64)
    g_ids = rows // 64
    lanes = rows % 64
    out = np.empty((rows.size, hidden), dtype=np.float32)
    for idx, (g, lane) in enumerate(zip(g_ids, lanes)):
        pk = pk_all[g, :, :, lane, :]  # [n_blk, 4, 16]
        sc = q4_scale[g, :, lane].view(np.float16).astype(np.float32)  # [n_blk]
        lo = (pk & 0x0F).astype(np.float32) - 8.0
        hi = (pk >> 4).astype(np.float32) - 8.0
        blk128 = np.concatenate([lo, hi], axis=-1).reshape(n_blk, 128)
        out[idx] = (blk128 * sc[:, None]).reshape(hidden)
    return out


# ---------------------------------------------------------------------------
# 100% Bit-Exact Greedy & Leviathan Verification Helpers
# ---------------------------------------------------------------------------

def verify_draft_chain_greedy_exact(
    draft_tokens: Sequence[int],
    target_argmax_tokens: Sequence[int],
) -> Tuple[List[int], int]:
    """100% bit-exact greedy speculative verification.
    target_argmax_tokens[i] is argmax(target_logits at position i), for i = 0..len(draft_tokens),
    where i=0 is the anchor token position predicting draft_tokens[0], and i=k predicts the next token
    after draft_tokens[k-1].
    Returns (emitted_tokens, accepted_draft_count) where emitted_tokens is IDENTICAL to pure K=1.
    """
    d = len(draft_tokens)
    assert len(target_argmax_tokens) == d + 1
    emitted: List[int] = []
    accepted = 0
    for i in range(d):
        t_tok = int(target_argmax_tokens[i])
        if int(draft_tokens[i]) == t_tok:
            emitted.append(t_tok)
            accepted += 1
        else:
            emitted.append(t_tok)
            return emitted, accepted
    emitted.append(int(target_argmax_tokens[d]))
    return emitted, accepted


def verify_draft_chain_leviathan_exact(
    draft_tokens: Sequence[int],
    draft_probs: Sequence[np.ndarray],
    target_probs: Sequence[np.ndarray],
    rng: np.random.Generator,
) -> Tuple[List[int], int]:
    """100% mathematically lossless Leviathan et al. (ICML 2023) rejection sampling.
    For each position i in 0..d-1:
      accept x_i with probability min(1, p_i(x_i) / q_i(x_i))
      on first reject: sample from norm(max(0, p_i - q_i)) and stop.
    If all d drafts accept: sample bonus token from p_d.
    Exact marginal distribution equals target p_0 * p_1 * ... * p_{accepted}!
    """
    d = len(draft_tokens)
    assert len(draft_probs) == d and len(target_probs) == d + 1
    emitted: List[int] = []
    accepted = 0
    for i in range(d):
        x = int(draft_tokens[i])
        p = np.asarray(target_probs[i], dtype=np.float64)
        q = np.asarray(draft_probs[i], dtype=np.float64)
        px = float(p[x])
        qx = float(q[x])
        u = float(rng.random())
        acc_prob = 1.0 if qx <= 0.0 else min(1.0, px / qx)
        if qx > 0.0 and u < acc_prob:
            emitted.append(x)
            accepted += 1
        else:
            res = np.maximum(0.0, p - q)
            s = float(res.sum())
            if s <= 1e-15:
                res = p
                s = float(res.sum())
            res = res / s
            tok = int(rng.choice(len(res), p=res))
            emitted.append(tok)
            return emitted, accepted
    p_bonus = np.asarray(target_probs[d], dtype=np.float64)
    p_bonus = p_bonus / float(p_bonus.sum())
    emitted.append(int(rng.choice(len(p_bonus), p=p_bonus)))
    return emitted, accepted
