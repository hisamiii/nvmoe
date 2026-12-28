#!/usr/bin/env python3
"""72-sublayer precision ablation extending scripts/verify_bfp16ebs8_prefill.py.

Runs all modes in lockstep (one layer load + one MXFP4 dequant chunk per layer)
on decode_cot_code (512 tokens, pure eager ROCm ONLY) and compares every mode
against BOTH exact BF16 reference (bf16_ref) AND native MXFP4+FP8 E4M3
activation baseline (fp8_act_ref):

  1. bf16_ref:
       exact BF16 weights and activations on all linear/MoE matmuls.
  2. all_bfp16_1pass (sanity check vs verify_bfp16ebs8_prefill.py):
       1-pass bfp16ebs8 on all linear/MoE matmuls.
  3. fp8_act_ref:
       native MXFP4 MoE weights + exact BF16 dense weights + dynamic per-row
       FP8 E4M3FN activations on all linear/MoE matmuls.
  4. moe_only_1pass:
       exact BF16 dense layers (GDP/DSA/shared_ffn/mlp/down_proj/up_proj) +
       1-pass bfp16ebs8 on MXFP4 MoE w1/w2.
  5. dense_ozaki3_moe_1pass:
       3-pass residual bfp16ebs8 on dense BF16 layers
       (A_hi@W_hi + A_hi@W_lo + A_lo@W_hi) + 1-pass bfp16ebs8 on MXFP4 MoE w1/w2.
  6. dense_ozaki3_moe_2pass_w1_sparse_w2_drop:
       dense 3-pass Ozaki + MoE w1 2-pass (A_hi + A_lo) @ W +
       MoE w2 single-pass 2:4 sparse bfp16ebs8 on ReLU^2 (top-2 kept, no overflow pass).
  7. dense_ozaki3_moe_2pass_w1_sparse_w2_ovf:
       dense 3-pass Ozaki + MoE w1 2-pass (A_hi + A_lo) @ W +
       MoE w2 2:4 sparse bfp16ebs8 + sparse bfp16ebs8 overflow pass on ReLU^2.

Also measures:
  - Exact % of 4-element ReLU^2 groups on w2 with >2 nonzeros (raw & post-bfp16ebs8),
    group nnz histogram {0,1,2,3,4}, element overflow rate, and dropped L1/L2 energy.
  - Exact sparsity (% zeros and 2:4-compatible group rate) of W_lo and A_lo
    across all dense BF16 layers (weighted by total elements / FLOPs), plus
    effective AIE2P TFLOPS estimate assuming 54.5 TFLOPS dense / 118 TFLOPS 2:4 sparse.

Strict ROCm safety rules:
  - Pure eager ROCm ONLY (NO torch.compile, NO expandable_segments, NO rocprofv3).
  - ROCFFT_RTC_PROCESS=0, TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1.
  - Peak VRAM <= 18 GiB, peak RSS <= 14 GiB.
"""
import argparse
import json
import os
import sys
import time

os.environ["ROCFFT_RTC_PROCESS"] = "0"
os.environ["TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"] = "1"
if "expandable_segments" in os.environ.get("PYTORCH_HIP_ALLOC_CONF", ""):
    del os.environ["PYTORCH_HIP_ALLOC_CONF"]

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
import verify_bfp16ebs8_prefill as V

PROBE_DIR = "/home/q/Development/Scratch/mxfp4-entropy-probe"
sys.path.insert(0, PROBE_DIR)
import nemochonk_ref as R
import probe_decode_28layers as P
from mxfp4_io import SafetensorsMmap

DEFAULT_SEQ_LEN = 512
GDP_CHUNK_TOK = 32
FP8_MAX = 448.0

# AIE2P peak throughput reference from STATUS.md / prompt
AIE2P_DENSE_TFLOPS = 54.5
AIE2P_SPARSE_TFLOPS = 118.0

MODES = [
    "bf16_ref",
    "all_bfp16_1pass",
    "fp8_act_ref",
    "moe_only_1pass",
    "dense_ozaki3_moe_1pass",
    "dense_ozaki3_moe_2pass_w1_sparse_w2_drop",
    "dense_ozaki3_moe_2pass_w1_sparse_w2_ovf",
]

MODE_DROP = "dense_ozaki3_moe_2pass_w1_sparse_w2_drop"
MODE_OVF = "dense_ozaki3_moe_2pass_w1_sparse_w2_ovf"
MODE_OZAKI3_1P = "dense_ozaki3_moe_1pass"
MODE_FP8 = "fp8_act_ref"


def quant_fp8_e4m3_rowwise(x: torch.Tensor) -> torch.Tensor:
    """Dynamic symmetric per-row (per-token) FP8 E4M3FN quantize+dequantize."""
    xf = x.float()
    amax = xf.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(amax > 0.0, amax / FP8_MAX, torch.ones_like(amax))
    xq = (xf / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).to(torch.float32) * scale
    return xq


def ozaki_split_bfp16ebs8(x: torch.Tensor):
    """Split tensor into (x_hi, x_lo), both exact bfp16ebs8 FP32 tensors."""
    xf = x.float()
    x_hi = V.quant_bfp16ebs8(xf)
    x_lo = V.quant_bfp16ebs8(xf - x_hi)
    return x_hi, x_lo


def apply_2to4_split(aw_q: torch.Tensor):
    """Split aw_q along last dim (K % 4 == 0) into 2:4 top-2 kept and overflow residual."""
    orig_shape = aw_q.shape
    K = orig_shape[-1]
    assert K % 4 == 0, f"2:4 requires K % 4 == 0, got {K}"
    g = aw_q.reshape(-1, K // 4, 4)
    nz_mask = g != 0.0
    nnz = nz_mask.sum(dim=-1)  # (N, K//4)
    _, top2_idx = g.abs().topk(2, dim=-1)
    keep_mask = torch.zeros_like(nz_mask)
    keep_mask.scatter_(-1, top2_idx, True)
    keep_mask = keep_mask & nz_mask
    top2 = torch.where(keep_mask, g, torch.zeros_like(g)).reshape(orig_shape)
    ovf = torch.where(nz_mask & (~keep_mask), g, torch.zeros_like(g)).reshape(orig_shape)
    return top2, ovf, nnz


def group_sparsity_stats(x: torch.Tensor):
    """Return exact scalar counts: (n_elems, n_zeros, hist5_int64, n_nz_elems, l1, l2_sq)."""
    xf = x.reshape(-1)
    n_elems = int(xf.numel())
    nz = xf != 0.0
    n_nz = int(nz.sum().item())
    n_zeros = n_elems - n_nz
    g_nnz = nz.reshape(-1, 4).sum(dim=-1)
    hist = torch.bincount(g_nnz, minlength=5).cpu().numpy().astype(np.int64)
    return n_elems, n_zeros, hist, n_nz


class SparsityTracker:
    """Exact element- and group-weighted sparsity accumulator."""

    def __init__(self):
        self.by_family = {}

    def _entry(self, fam):
        if fam not in self.by_family:
            self.by_family[fam] = {
                "n_elems": 0,
                "n_zeros": 0,
                "hist": np.zeros(5, dtype=np.int64),
                "n_calls": 0,
            }
        return self.by_family[fam]

    def record(self, fam: str, x: torch.Tensor):
        ne, nz, hist, _ = group_sparsity_stats(x)
        e = self._entry(fam)
        e["n_elems"] += ne
        e["n_zeros"] += nz
        e["hist"] += hist
        e["n_calls"] += 1

    def summarize(self):
        tot_elems = 0
        tot_zeros = 0
        tot_hist = np.zeros(5, dtype=np.int64)
        families = {}
        for fam, e in sorted(self.by_family.items()):
            ne = e["n_elems"]
            nz = e["n_zeros"]
            h = e["hist"]
            ng = int(h.sum())
            tot_elems += ne
            tot_zeros += nz
            tot_hist += h
            families[fam] = {
                "n_calls": int(e["n_calls"]),
                "n_elems": int(ne),
                "zero_frac": float(nz / ne) if ne else 0.0,
                "group_le2_frac": float(h[:3].sum() / ng) if ng else 0.0,
                "group_gt2_frac": float(h[3:].sum() / ng) if ng else 0.0,
                "group_nnz_hist": [int(v) for v in h.tolist()],
            }
        tot_ng = int(tot_hist.sum())
        return {
            "total_elems": int(tot_elems),
            "zero_frac": float(tot_zeros / tot_elems) if tot_elems else 0.0,
            "total_groups_4": int(tot_ng),
            "group_le2_frac": float(tot_hist[:3].sum() / tot_ng) if tot_ng else 0.0,
            "group_gt2_frac": float(tot_hist[3:].sum() / tot_ng) if tot_ng else 0.0,
            "group_nnz_hist": [int(v) for v in tot_hist.tolist()],
            "group_nnz_frac": [float(v / tot_ng) if tot_ng else 0.0 for v in tot_hist.tolist()],
            "by_family": families,
        }


class W2OverflowTracker:
    """Exact MoE w2 ReLU^2 2:4 overflow statistics across all 28 MoE layers."""

    def __init__(self):
        self.raw_hist = np.zeros(5, dtype=np.int64)
        self.raw_elems = 0
        self.raw_zeros = 0
        self.q_hist = np.zeros(5, dtype=np.int64)
        self.q_elems = 0
        self.q_zeros = 0
        self.q_nz_elems = 0
        self.q_ovf_elems = 0
        self.l1_total = 0.0
        self.l1_ovf = 0.0
        self.l2_sq_total = 0.0
        self.l2_sq_ovf = 0.0
        self.per_layer = {}

    def record(self, layer_idx: int, aw_raw: torch.Tensor, aw_q: torch.Tensor, aw_ovf: torch.Tensor, q_nnz: torch.Tensor):
        ne = int(aw_raw.numel())
        raw_nz = aw_raw != 0.0
        rn_nz = int(raw_nz.sum().item())
        rh = torch.bincount(raw_nz.reshape(-1, 4).sum(dim=-1), minlength=5).cpu().numpy().astype(np.int64)
        self.raw_hist += rh
        self.raw_elems += ne
        self.raw_zeros += ne - rn_nz

        qh = torch.bincount(q_nnz.reshape(-1), minlength=5).cpu().numpy().astype(np.int64)
        q_nz_cnt = int((aw_q != 0.0).sum().item())
        q_ovf_cnt = int((aw_ovf != 0.0).sum().item())
        self.q_hist += qh
        self.q_elems += ne
        self.q_zeros += ne - q_nz_cnt
        self.q_nz_elems += q_nz_cnt
        self.q_ovf_elems += q_ovf_cnt

        l1_t = float(aw_q.abs().sum().item())
        l1_o = float(aw_ovf.abs().sum().item())
        l2_t = float(aw_q.square().sum().item())
        l2_o = float(aw_ovf.square().sum().item())
        self.l1_total += l1_t
        self.l1_ovf += l1_o
        self.l2_sq_total += l2_t
        self.l2_sq_ovf += l2_o

        pl = self.per_layer.setdefault(layer_idx, {
            "q_hist": np.zeros(5, dtype=np.int64),
            "raw_hist": np.zeros(5, dtype=np.int64),
            "q_nz": 0,
            "q_ovf": 0,
            "l2_sq_t": 0.0,
            "l2_sq_o": 0.0,
        })
        pl["q_hist"] += qh
        pl["raw_hist"] += rh
        pl["q_nz"] += q_nz_cnt
        pl["q_ovf"] += q_ovf_cnt
        pl["l2_sq_t"] += l2_t
        pl["l2_sq_o"] += l2_o

    def summarize(self):
        rng = int(self.raw_hist.sum())
        qng = int(self.q_hist.sum())
        layer_ovf_rates = []
        per_layer_out = []
        for li in sorted(self.per_layer):
            pl = self.per_layer[li]
            q_g = int(pl["q_hist"].sum())
            r_g = int(pl["raw_hist"].sum())
            q_rate = float(pl["q_hist"][3:].sum() / q_g) if q_g else 0.0
            r_rate = float(pl["raw_hist"][3:].sum() / r_g) if r_g else 0.0
            l2_rel = float((pl["l2_sq_o"] / pl["l2_sq_t"]) ** 0.5) if pl["l2_sq_t"] > 0 else 0.0
            layer_ovf_rates.append(q_rate)
            per_layer_out.append({
                "moe_idx": int(li),
                "raw_group_gt2_frac": r_rate,
                "bfp16_group_gt2_frac": q_rate,
                "bfp16_elem_ovf_frac": float(pl["q_ovf"] / pl["q_nz"]) if pl["q_nz"] else 0.0,
                "dropped_l2_rel": l2_rel,
            })
        return {
            "total_elems": int(self.raw_elems),
            "total_groups_4": int(rng),
            "raw_relu2": {
                "zero_frac": float(self.raw_zeros / self.raw_elems) if self.raw_elems else 0.0,
                "group_gt2_overflow_frac": float(self.raw_hist[3:].sum() / rng) if rng else 0.0,
                "group_nnz_hist": [int(v) for v in self.raw_hist.tolist()],
                "group_nnz_frac": [float(v / rng) if rng else 0.0 for v in self.raw_hist.tolist()],
            },
            "post_bfp16ebs8": {
                "zero_frac": float(self.q_zeros / self.q_elems) if self.q_elems else 0.0,
                "group_gt2_overflow_frac": float(self.q_hist[3:].sum() / qng) if qng else 0.0,
                "group_nnz_hist": [int(v) for v in self.q_hist.tolist()],
                "group_nnz_frac": [float(v / qng) if qng else 0.0 for v in self.q_hist.tolist()],
                "nz_elem_overflow_frac": float(self.q_ovf_elems / self.q_nz_elems) if self.q_nz_elems else 0.0,
                "dropped_l1_frac": float(self.l1_ovf / self.l1_total) if self.l1_total > 0 else 0.0,
                "dropped_l2_energy_frac": float(self.l2_sq_ovf / self.l2_sq_total) if self.l2_sq_total > 0 else 0.0,
                "dropped_l2_rel_norm": float((self.l2_sq_ovf / self.l2_sq_total) ** 0.5) if self.l2_sq_total > 0 else 0.0,
                "per_layer_group_gt2_min": float(min(layer_ovf_rates)) if layer_ovf_rates else 0.0,
                "per_layer_group_gt2_max": float(max(layer_ovf_rates)) if layer_ovf_rates else 0.0,
                "per_layer_group_gt2_mean": float(np.mean(layer_ovf_rates)) if layer_ovf_rates else 0.0,
            },
            "per_layer": per_layer_out,
        }


def dense_matmul(a: torch.Tensor, w: torch.Tensor, mode: str, ozaki_cache: dict = None,
                 cache_key: str = None, w_lo_tracker: SparsityTracker = None,
                 a_lo_tracker: SparsityTracker = None, family: str = None,
                 track_w_hi_a_hi: SparsityTracker = None) -> torch.Tensor:
    """Dense BF16 linear layer matmul dispatcher for all modes."""
    if mode in ("bf16_ref", "moe_only_1pass"):
        return a @ w.T
    if mode == "all_bfp16_1pass":
        return V.bfp16_matmul(a, w, True)
    if mode == MODE_FP8:
        aq = quant_fp8_e4m3_rowwise(a)
        return (aq @ w.float().T).to(torch.bfloat16)
    # 3-pass residual Ozaki bfp16ebs8: A_hi@W_hi + A_hi@W_lo + A_lo@W_hi
    if ozaki_cache is not None and cache_key in ozaki_cache:
        w_hi, w_lo = ozaki_cache[cache_key]
    else:
        w_hi, w_lo = ozaki_split_bfp16ebs8(w)
        if ozaki_cache is not None and cache_key is not None:
            ozaki_cache[cache_key] = (w_hi, w_lo)
        if w_lo_tracker is not None and family is not None:
            w_lo_tracker.record(family, w_lo)
        if track_w_hi_a_hi is not None and family is not None:
            track_w_hi_a_hi.record(family + "_w_hi", w_hi)
    a_hi, a_lo = ozaki_split_bfp16ebs8(a)
    if a_lo_tracker is not None and family is not None:
        a_lo_tracker.record(family, a_lo)
    if track_w_hi_a_hi is not None and family is not None:
        track_w_hi_a_hi.record(family + "_a_hi", a_hi)
    out = (a_hi @ w_hi.T) + (a_hi @ w_lo.T) + (a_lo @ w_hi.T)
    return out.to(torch.bfloat16)


def gdp_mixer_mode(x, w, mode: str, ozaki_cache: dict, w_lo_tracker: SparsityTracker,
                   a_lo_tracker: SparsityTracker, track_whi: SparsityTracker, chunk_tok=GDP_CHUNK_TOK):
    """Exact chunkwise WY GDP mixer with mode-specific linear matmuls on W_in and g_wo."""
    b, s, _ = x.shape
    assert s % chunk_tok == 0, f"s={s} must be divisible by chunk_tok={chunk_tok}"
    t = w.tensors
    if "gdp_W_in" not in ozaki_cache:
        ozaki_cache["gdp_W_in"] = torch.cat(
            [t["g_wo_gate"], t["g_wv"], t["g_wk"], t["g_wq"], t["g_w_beta"], t["g_w_decay"]], dim=0
        )
    W_in = ozaki_cache["gdp_W_in"]
    record_sp = mode == MODE_OZAKI3_1P
    proj = dense_matmul(
        x, W_in, mode, ozaki_cache=ozaki_cache, cache_key="gdp_W_in_oz",
        w_lo_tracker=w_lo_tracker if record_sp else None,
        a_lo_tracker=a_lo_tracker if record_sp else None,
        family="gdp_in_proj",
        track_w_hi_a_hi=track_whi if record_sp else None,
    )
    gate = proj[..., :1536]
    mixed = proj[..., 1536 : 1536 + 16896]
    beta = proj[..., 1536 + 16896 : 1536 + 16896 + 72]
    decay_in = proj[..., 1536 + 16896 + 72 :]

    conv_w = torch.cat([t["g_v_conv"], t["g_k_conv"], t["g_q_conv"]], dim=0).unsqueeze(1)
    conv = F.conv1d(mixed.transpose(1, 2), conv_w, padding=R.GDP_CONV - 1, groups=conv_w.shape[0])[..., :s].transpose(1, 2)
    conv = F.silu(conv)

    value = conv[..., :4608].reshape(b, s * R.GDP_HH, R.GDP_HEADS, R.GDP_VDIM)
    key = conv[..., 4608 : 4608 + 9216].reshape(b, s * R.GDP_HH, R.GDP_GROUPS, R.GDP_KDIM)
    query = conv[..., 4608 + 9216 :].reshape(b, s, R.GDP_GROUPS, R.GDP_KDIM)

    beta = torch.sigmoid(beta.float()).reshape(b, s, R.GDP_HH, R.GDP_HEADS).flatten(1, 2)
    log_decay = -t["g_A_log"].float().exp() * F.softplus(decay_in.float() + t["g_dt_bias"].float())

    H, K, Vdim, HH = R.GDP_HEADS, R.GDP_KDIM, R.GDP_VDIM, R.GDP_HH
    q = R.l2_normalize(query.transpose(1, 2).float()) / (K ** 0.5)
    k = R.l2_normalize(key.transpose(1, 2).float())
    v = value.transpose(1, 2).float()
    bt = beta.transpose(1, 2).float()
    g_tok = log_decay.transpose(1, 2).float()

    nc = s // chunk_tok
    T = chunk_tok * HH
    dev = x.device

    qc = q.reshape(b, H, nc, chunk_tok, K)
    kc = k.reshape(b, H, nc, T, K)
    vc = v.reshape(b, H, nc, T, Vdim)
    bc = bt.reshape(b, H, nc, T)
    gc_tok = g_tok.reshape(b, H, nc, chunk_tok)

    Gc_tok = torch.cumsum(gc_tok, dim=-1)
    Gc = Gc_tok.repeat_interleave(HH, dim=-1)
    Gc_end = Gc_tok[..., -1]

    diff = Gc.unsqueeze(-1) - Gc.unsqueeze(-2)
    tril_strict = torch.tril(torch.ones(T, T, dtype=torch.bool, device=dev), diagonal=-1)
    tril_incl = torch.tril(torch.ones(T, T, dtype=torch.bool, device=dev), diagonal=0)
    decay_mat = torch.exp(diff.masked_fill(~tril_incl, 0.0))
    kk = torch.matmul(kc, kc.transpose(-1, -2))
    A = (kk * decay_mat * bc.unsqueeze(-1)).masked_fill(~tril_strict, 0.0)
    I_plus_A = A + torch.eye(T, dtype=torch.float32, device=dev)

    exp_G = torch.exp(Gc)
    Bk = kc * (bc * exp_G).unsqueeze(-1)
    Bv = vc * bc.unsqueeze(-1)
    WY = torch.linalg.solve_triangular(I_plus_A, torch.cat([Bk, Bv], dim=-1), upper=False, unitriangular=True)
    W_mat = WY[..., :K]
    Y_mat = WY[..., K:]

    q_pos = torch.arange(chunk_tok, device=dev) * HH + (HH - 1)
    i_pos = torch.arange(T, device=dev)
    qk_mask = i_pos.unsqueeze(0) <= q_pos.unsqueeze(1)
    q_diff = Gc_tok.unsqueeze(-1) - Gc.unsqueeze(-2)
    q_decay_mat = torch.exp(q_diff.masked_fill(~qk_mask, 0.0)).masked_fill(~qk_mask, 0.0)
    QK = torch.matmul(qc, kc.transpose(-1, -2)) * q_decay_mat

    K_dec = kc * torch.exp(Gc_end.unsqueeze(-1) - Gc).unsqueeze(-1)
    exp_G_end = torch.exp(Gc_end)
    exp_G_q = torch.exp(Gc_tok)

    S = torch.zeros(b, H, K, Vdim, dtype=torch.float32, device=dev)
    outs = []
    for c in range(nc):
        Uc = Y_mat[:, :, c] - torch.matmul(W_mat[:, :, c], S)
        Oc = torch.matmul(qc[:, :, c] * exp_G_q[:, :, c].unsqueeze(-1), S) + torch.matmul(QK[:, :, c], Uc)
        outs.append(Oc)
        S = S * exp_G_end[:, :, c, None, None] + torch.matmul(K_dec[:, :, c].transpose(-1, -2), Uc)

    out = torch.cat(outs, dim=2).transpose(1, 2).to(x.dtype).reshape(b, s, 1536)
    gated = out.float() * F.silu(gate.float())
    grouped = gated.reshape(b, s, H, Vdim)
    grouped = grouped * torch.rsqrt(grouped.square().mean(dim=-1, keepdim=True) + R.GDP_NORM_EPS)
    normed = (grouped.reshape(b, s, 1536) * t["g_o_norm"].float()).to(x.dtype)
    return dense_matmul(
        normed, t["g_wo"], mode, ozaki_cache=ozaki_cache, cache_key="gdp_wo_oz",
        w_lo_tracker=w_lo_tracker if record_sp else None,
        a_lo_tracker=a_lo_tracker if record_sp else None,
        family="gdp_wo",
        track_w_hi_a_hi=track_whi if record_sp else None,
    )


def dsa_attention_mode(x, w, mode: str, ozaki_cache: dict, w_lo_tracker: SparsityTracker,
                       a_lo_tracker: SparsityTracker, track_whi: SparsityTracker):
    """Exact DSA causal attention (S <= 2048) with mode-specific linear matmuls."""
    b, s, _ = x.shape
    assert s <= 2048, "ablation uses pure causal path for s <= 2048"
    t = w.tensors
    record_sp = mode == MODE_OZAKI3_1P
    q = dense_matmul(
        x, t["attn_wq"], mode, ozaki_cache=ozaki_cache, cache_key="dsa_wq_oz",
        w_lo_tracker=w_lo_tracker if record_sp else None,
        a_lo_tracker=a_lo_tracker if record_sp else None,
        family="dsa_qkv",
        track_w_hi_a_hi=track_whi if record_sp else None,
    ).view(b, s, 16, 256).transpose(1, 2)
    k = dense_matmul(
        x, t["attn_wk"], mode, ozaki_cache=ozaki_cache, cache_key="dsa_wk_oz",
        w_lo_tracker=w_lo_tracker if record_sp else None,
        a_lo_tracker=a_lo_tracker if record_sp else None,
        family="dsa_qkv",
        track_w_hi_a_hi=track_whi if record_sp else None,
    ).view(b, s, 1, 256).transpose(1, 2).expand(b, 16, s, 256)
    v = dense_matmul(
        x, t["attn_wv"], mode, ozaki_cache=ozaki_cache, cache_key="dsa_wv_oz",
        w_lo_tracker=w_lo_tracker if record_sp else None,
        a_lo_tracker=a_lo_tracker if record_sp else None,
        family="dsa_qkv",
        track_w_hi_a_hi=track_whi if record_sp else None,
    ).view(b, s, 1, 256).transpose(1, 2).expand(b, 16, s, 256)
    with torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.MATH]):
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    o = o.transpose(1, 2).reshape(b, s, 4096)
    return dense_matmul(
        o, t["attn_wo"], mode, ozaki_cache=ozaki_cache, cache_key="dsa_wo_oz",
        w_lo_tracker=w_lo_tracker if record_sp else None,
        a_lo_tracker=a_lo_tracker if record_sp else None,
        family="dsa_wo",
        track_w_hi_a_hi=track_whi if record_sp else None,
    )


def moe_experts_lockstep(h_by_mode, weights_by_mode, idx_by_mode, packed, device,
                         moe_idx: int, w2_tracker: W2OverflowTracker, exp_chunk=64):
    """Run all modes through one MXFP4 dequantized chunk at a time."""
    pw1, ps1, pw2, ps2 = packed
    N = next(iter(h_by_mode.values())).shape[0]
    outs = {m: torch.zeros(N, R.LATENT, dtype=torch.float32, device=device) for m in MODES}
    plans = {}
    all_counts_cpu = np.zeros(R.N_EXP, dtype=np.int64)

    for m in MODES:
        flat_e = idx_by_mode[m].reshape(-1)
        flat_w = weights_by_mode[m].reshape(-1)
        flat_t = torch.arange(N, device=device).repeat_interleave(R.TOPK)
        order = torch.argsort(flat_e, stable=True)
        flat_e, flat_w, flat_t = flat_e[order], flat_w[order], flat_t[order]
        counts = torch.bincount(flat_e, minlength=R.N_EXP)
        ends = torch.cumsum(counts, 0)
        starts = ends - counts
        counts_cpu = counts.cpu().tolist()
        all_counts_cpu += np.asarray(counts_cpu, dtype=np.int64)
        plans[m] = (flat_w, flat_t, starts, ends, counts_cpu)

    mxfp4_max_err = 0.0
    for e0 in range(0, R.N_EXP, exp_chunk):
        e1 = min(e0 + exp_chunk, R.N_EXP)
        if all_counts_cpu[e0:e1].sum() == 0 and not (moe_idx == 0 and e0 == 0):
            continue
        w1_chunk = R.dequant_mxfp4_gpu(pw1[e0:e1], ps1[e0:e1], device).to(torch.bfloat16)
        w2_chunk = R.dequant_mxfp4_gpu(pw2[e0:e1], ps2[e0:e1], device).to(torch.bfloat16)
        if moe_idx == 0 and e0 == 0:
            w1_f32 = R.dequant_mxfp4_gpu(pw1[0:4], ps1[0:4], device)
            w2_f32 = R.dequant_mxfp4_gpu(pw2[0:4], ps2[0:4], device)
            e1_err = float((V.quant_bfp16ebs8(w1_f32) - w1_f32).abs().max().item())
            e2_err = float((V.quant_bfp16ebs8(w2_f32) - w2_f32).abs().max().item())
            mxfp4_max_err = max(e1_err, e2_err)
            del w1_f32, w2_f32

        for e in range(e0, e1):
            if all_counts_cpu[e] == 0:
                continue
            w1_bf = w1_chunk[e - e0]
            w2_bf = w2_chunk[e - e0]
            w1_f = w1_bf.float()
            w2_f = w2_bf.float()
            for m in MODES:
                flat_w, flat_t, starts, ends, counts_cpu = plans[m]
                if counts_cpu[e] == 0:
                    continue
                s0, s1 = int(starts[e]), int(ends[e])
                rows = flat_t[s0:s1]
                ws = flat_w[s0:s1]
                hm = h_by_mode[m][rows]
                out_m = outs[m]

                if m == "bf16_ref":
                    z = hm @ w1_bf.T
                    aw = (R.clamped_relu2(z).float() * ws.unsqueeze(1)).to(torch.bfloat16)
                    out_m[rows] += (aw @ w2_bf.T).float()
                elif m == MODE_FP8:
                    hq = quant_fp8_e4m3_rowwise(hm)
                    z = (hq @ w1_f.T).to(torch.bfloat16)
                    aw = (R.clamped_relu2(z).float() * ws.unsqueeze(1)).to(torch.bfloat16)
                    awq = quant_fp8_e4m3_rowwise(aw)
                    out_m[rows] += awq @ w2_f.T
                elif m in ("all_bfp16_1pass", "moe_only_1pass", MODE_OZAKI3_1P):
                    # MXFP4 weights are already exact bfp16ebs8 (verified max_err == 0.0)
                    hq = V.quant_bfp16ebs8(hm)
                    z = (hq @ w1_f.T).to(torch.bfloat16)
                    aw = (R.clamped_relu2(z).float() * ws.unsqueeze(1)).to(torch.bfloat16)
                    awq = V.quant_bfp16ebs8(aw)
                    out_m[rows] += awq @ w2_f.T
                elif m == MODE_DROP:
                    # w1: 2-pass (A_hi + A_lo) @ W; w2: single-pass 2:4 sparse top-2 drop
                    h_hi, h_lo = ozaki_split_bfp16ebs8(hm)
                    z = ((h_hi @ w1_f.T) + (h_lo @ w1_f.T)).to(torch.bfloat16)
                    aw = (R.clamped_relu2(z).float() * ws.unsqueeze(1)).to(torch.bfloat16)
                    aw_q = V.quant_bfp16ebs8(aw)
                    aw_top2, aw_ovf, q_nnz = apply_2to4_split(aw_q)
                    w2_tracker.record(moe_idx, aw, aw_q, aw_ovf, q_nnz)
                    out_m[rows] += aw_top2 @ w2_f.T
                elif m == MODE_OVF:
                    # w1: 2-pass (A_hi + A_lo) @ W; w2: 2:4 sparse + sparse bfp16ebs8 overflow pass
                    h_hi, h_lo = ozaki_split_bfp16ebs8(hm)
                    z = ((h_hi @ w1_f.T) + (h_lo @ w1_f.T)).to(torch.bfloat16)
                    aw = (R.clamped_relu2(z).float() * ws.unsqueeze(1)).to(torch.bfloat16)
                    aw_q = V.quant_bfp16ebs8(aw)
                    aw_top2, aw_ovf, _ = apply_2to4_split(aw_q)
                    out_m[rows] += (aw_top2 @ w2_f.T) + (aw_ovf @ w2_f.T)
                else:
                    raise ValueError(m)
            del w1_f, w2_f
        del w1_chunk, w2_chunk
    return outs, mxfp4_max_err


def run_all_modes_lockstep(st, ids_np, emb_cpu, device):
    t0 = time.time()
    S = len(ids_np)
    ids = torch.from_numpy(ids_np[None, :]).to(device)
    emb_dev = emb_cpu.to(device=device, dtype=torch.bfloat16)
    base_streams = emb_dev[ids].repeat(1, 1, R.N_STREAMS)
    streams = {m: base_streams.clone() for m in MODES}
    del emb_dev, ids, base_streams
    torch.cuda.empty_cache()

    route_idx = {m: np.empty((28, S, R.TOPK), dtype=np.int16) for m in MODES}
    w_lo_tracker = SparsityTracker()
    a_lo_tracker = SparsityTracker()
    hi_tracker = SparsityTracker()
    w2_tracker = W2OverflowTracker()
    mxfp4_err = 0.0
    m_idx = 0

    with torch.no_grad():
        for li in range(len(R.LAYER_TYPES)):
            sub = R.SUBLAYERS[li]
            ltype = R.LAYER_TYPES[li]
            w = P.load_layer_weights_copy(st, sub, ltype, device)
            ozaki_cache = {}
            if ltype.startswith("shortcut_moe"):
                packed = P.load_packed_experts_copy(st, sub, device)
                t = w.tensors

                h_by_mode = {}
                weights_by_mode = {}
                idx_by_mode = {}
                for m in MODES:
                    b, s, _ = streams[m].shape
                    routed_input = R.shortcut_routed_input(streams[m], w)
                    flat = routed_input.reshape(-1, R.HIDDEN)
                    ws, idx = R.route(flat, w)  # router stays FP32
                    route_idx[m][m_idx] = idx.cpu().numpy().astype(np.int16)
                    weights_by_mode[m] = ws
                    idx_by_mode[m] = idx
                    rec = m == MODE_OZAKI3_1P
                    h_by_mode[m] = dense_matmul(
                        flat, t["down_proj"], m, ozaki_cache=ozaki_cache, cache_key="down_proj_oz",
                        w_lo_tracker=w_lo_tracker if rec else None,
                        a_lo_tracker=a_lo_tracker if rec else None,
                        family="moe_down_proj",
                        track_w_hi_a_hi=hi_tracker if rec else None,
                    )
                    del routed_input, flat

                routed_sums, me = moe_experts_lockstep(
                    h_by_mode, weights_by_mode, idx_by_mode, packed, device,
                    moe_idx=m_idx, w2_tracker=w2_tracker, exp_chunk=64,
                )
                if m_idx == 0:
                    mxfp4_err = me
                del h_by_mode, weights_by_mode, idx_by_mode, packed

                for m in MODES:
                    b, s, _ = streams[m].shape
                    rec = m == MODE_OZAKI3_1P
                    normed = R.rms_norm(routed_sums[m], t["latent_norm"])
                    routed = dense_matmul(
                        normed, t["up_proj"], m, ozaki_cache=ozaki_cache, cache_key="up_proj_oz",
                        w_lo_tracker=w_lo_tracker if rec else None,
                        a_lo_tracker=a_lo_tracker if rec else None,
                        family="moe_up_proj",
                        track_w_hi_a_hi=hi_tracker if rec else None,
                    ).reshape(b, s, R.HIDDEN)

                    read, write, retention = R.conn_factors(*t["mixer_conn"])
                    mixer_input = R.rms_norm(R.read_streams(streams[m], read), t["attn_norm"])
                    if ltype == "shortcut_moe_attn":
                        update = dsa_attention_mode(mixer_input, w, m, ozaki_cache, w_lo_tracker, a_lo_tracker, hi_tracker)
                    else:
                        update = gdp_mixer_mode(mixer_input, w, m, ozaki_cache, w_lo_tracker, a_lo_tracker, hi_tracker)
                    streams[m] = R.write_streams(streams[m], update, write, retention)

                    read, write, retention = R.conn_factors(*t["moe_conn"])
                    shared_input = R.rms_norm(R.read_streams(streams[m], read), t["ffn_norm"])
                    zsh = dense_matmul(
                        shared_input, t["shared_w1"], m, ozaki_cache=ozaki_cache, cache_key="shared_w1_oz",
                        w_lo_tracker=w_lo_tracker if rec else None,
                        a_lo_tracker=a_lo_tracker if rec else None,
                        family="shared_w1",
                        track_w_hi_a_hi=hi_tracker if rec else None,
                    )
                    shared = dense_matmul(
                        R.clamped_relu2(zsh), t["shared_w2"], m, ozaki_cache=ozaki_cache, cache_key="shared_w2_oz",
                        w_lo_tracker=w_lo_tracker if rec else None,
                        a_lo_tracker=a_lo_tracker if rec else None,
                        family="shared_w2",
                        track_w_hi_a_hi=hi_tracker if rec else None,
                    )
                    streams[m] = R.write_streams(streams[m], routed + shared, write, retention)
                    del normed, routed, mixer_input, update, shared_input, zsh, shared

                del routed_sums
                m_idx += 1
            else:
                t_d = w.tensors
                for m in MODES:
                    rec = m == MODE_OZAKI3_1P
                    read, write, retention = R.conn_factors(*t_d["conn"])
                    bi = R.rms_norm(R.read_streams(streams[m], read), t_d["norm"])
                    if ltype == "mlp":
                        z = dense_matmul(
                            bi, t_d["w1"], m, ozaki_cache=ozaki_cache, cache_key="mlp_w1_oz",
                            w_lo_tracker=w_lo_tracker if rec else None,
                            a_lo_tracker=a_lo_tracker if rec else None,
                            family="dense_mlp_w1",
                            track_w_hi_a_hi=hi_tracker if rec else None,
                        )
                        upd = dense_matmul(
                            R.clamped_relu2(z), t_d["w2"], m, ozaki_cache=ozaki_cache, cache_key="mlp_w2_oz",
                            w_lo_tracker=w_lo_tracker if rec else None,
                            a_lo_tracker=a_lo_tracker if rec else None,
                            family="dense_mlp_w2",
                            track_w_hi_a_hi=hi_tracker if rec else None,
                        )
                        del z
                    else:
                        upd = gdp_mixer_mode(bi, w, m, ozaki_cache, w_lo_tracker, a_lo_tracker, hi_tracker)
                    streams[m] = R.write_streams(streams[m], upd, write, retention)
                    del bi, upd

            ozaki_cache.clear()
            w.free()
            del w, ozaki_cache
            if li % 7 == 0 or li == len(R.LAYER_TYPES) - 1:
                P._madvise_drop(st)
                torch.cuda.empty_cache()
                print(
                    f"  L{li:02d}/43 sub={sub:02d} ({ltype:17s}) {time.time()-t0:5.1f}s "
                    f"rss={V.rss_gib():.2f}G vram={torch.cuda.max_memory_allocated()/2**30:.2f}G",
                    flush=True,
                )

        read_logit = V.load_tensor_f32(st, "wide_residual_readout.read_logit", device)
        final_norm_w = V.load_tensor_bf16(st, "norm.weight", device)
        rw = torch.sigmoid(read_logit)
        h_norms = {}
        for m in MODES:
            h_pre = R.read_streams(streams[m], rw).squeeze(0)
            h_norms[m] = R.rms_norm(h_pre, final_norm_w).cpu()
            del h_pre
        del streams, read_logit, final_norm_w, rw
        torch.cuda.empty_cache()

    elapsed = time.time() - t0
    print(f"  all {len(MODES)} modes forward done in {elapsed:.1f}s | mxfp4_max_err={mxfp4_err:.3e}", flush=True)
    return h_norms, route_idx, mxfp4_err, w_lo_tracker, a_lo_tracker, hi_tracker, w2_tracker, elapsed


def routing_overlap_stats(idx_a, idx_b):
    exact_set = 0
    elem_ov = 0.0
    n_m, n_t, _ = idx_a.shape
    total = n_m * n_t
    for m in range(n_m):
        for t in range(n_t):
            inter = len(set(idx_a[m, t].tolist()) & set(idx_b[m, t].tolist()))
            elem_ov += inter / 10.0
            if inter == 10:
                exact_set += 1
    return {
        "elem_overlap": float(elem_ov / total),
        "exact_top10_set_agree": float(exact_set / total),
    }


def compare_logits_all(h_norms, st, device):
    """Stream output.weight once, cache ref and fp8 logits per chunk, compare all modes."""
    t0 = time.time()
    out_w = V.load_bf16_raw(st, "output.weight", device)
    S = h_norms["bf16_ref"].shape[0]
    chunk = 64

    cmp_modes = [m for m in MODES if m != "bf16_ref"]
    pair_fp8_modes = [m for m in cmp_modes if m != MODE_FP8]

    def new_acc():
        return {"kl_ab": [], "kl_ba": [], "cos": [], "ma": [], "t1": [], "t5": []}

    vs_ref = {m: new_acc() for m in cmp_modes}
    vs_fp8 = {m: new_acc() for m in pair_fp8_modes}

    def push(acc, lg_a, lp_a, p_a, top5_a, lg_b, lp_b, p_b, top5_b):
        acc["kl_ab"].append((p_a * (lp_a - lp_b)).sum(dim=-1).cpu().numpy())
        acc["kl_ba"].append((p_b * (lp_b - lp_a)).sum(dim=-1).cpu().numpy())
        acc["cos"].append(F.cosine_similarity(lg_a, lg_b, dim=-1).cpu().numpy())
        acc["ma"].append((lg_a - lg_b).abs().amax(dim=-1).cpu().numpy())
        acc["t1"].append((top5_a[:, 0] == top5_b[:, 0]).float().cpu().numpy())
        acc["t5"].append((top5_a.unsqueeze(2) == top5_b.unsqueeze(1)).any(dim=2).float().mean(dim=-1).cpu().numpy())

    h_dev = {m: h_norms[m].to(device) for m in MODES}
    with torch.no_grad():
        for i0 in range(0, S, chunk):
            i1 = min(i0 + chunk, S)
            lg_ref = (h_dev["bf16_ref"][i0:i1] @ out_w.T).float()
            lp_ref = F.log_softmax(lg_ref, dim=-1)
            p_ref = lp_ref.exp()
            top5_ref = lg_ref.topk(5, dim=-1).indices

            lg_fp8 = (h_dev[MODE_FP8][i0:i1] @ out_w.T).float()
            lp_fp8 = F.log_softmax(lg_fp8, dim=-1)
            p_fp8 = lp_fp8.exp()
            top5_fp8 = lg_fp8.topk(5, dim=-1).indices

            push(vs_ref[MODE_FP8], lg_ref, lp_ref, p_ref, top5_ref, lg_fp8, lp_fp8, p_fp8, top5_fp8)

            for m in pair_fp8_modes:
                lg_m = (h_dev[m][i0:i1] @ out_w.T).float()
                lp_m = F.log_softmax(lg_m, dim=-1)
                p_m = lp_m.exp()
                top5_m = lg_m.topk(5, dim=-1).indices
                push(vs_ref[m], lg_ref, lp_ref, p_ref, top5_ref, lg_m, lp_m, p_m, top5_m)
                push(vs_fp8[m], lg_fp8, lp_fp8, p_fp8, top5_fp8, lg_m, lp_m, p_m, top5_m)
                del lg_m, lp_m, p_m, top5_m

            del lg_ref, lp_ref, p_ref, top5_ref, lg_fp8, lp_fp8, p_fp8, top5_fp8

    del out_w, h_dev
    torch.cuda.empty_cache()

    def summarize(acc, sl, name, kl_key_ab, kl_key_ba):
        ab = np.concatenate(acc["kl_ab"])[sl]
        ba = np.concatenate(acc["kl_ba"])[sl]
        cs = np.concatenate(acc["cos"])[sl]
        ma = np.concatenate(acc["ma"])[sl]
        t1 = np.concatenate(acc["t1"])[sl]
        t5 = np.concatenate(acc["t5"])[sl]
        return {
            "window": name,
            "n_tokens": int(len(ab)),
            f"{kl_key_ab}_mean": float(np.mean(ab)),
            f"{kl_key_ab}_p95": float(np.percentile(ab, 95)),
            f"{kl_key_ab}_max": float(np.max(ab)),
            f"{kl_key_ba}_mean": float(np.mean(ba)),
            "logit_cosine_mean": float(np.mean(cs)),
            "logit_cosine_min": float(np.min(cs)),
            "logit_max_abs_mean": float(np.mean(ma)),
            "logit_max_abs_max": float(np.max(ma)),
            "top1_agree": float(np.mean(t1)),
            "top1_agree_count": int(np.sum(t1)),
            "top5_overlap_mean": float(np.mean(t5)),
        }

    out_ref = {}
    for m, acc in vs_ref.items():
        out_ref[m] = {
            "tok_256": summarize(acc, slice(0, min(256, S)), "0..255", "kl_ref_m", "kl_m_ref"),
            "tok_512": summarize(acc, slice(0, S), f"0..{S-1}", "kl_ref_m", "kl_m_ref"),
        }
    out_fp8 = {}
    for m, acc in vs_fp8.items():
        out_fp8[m] = {
            "tok_256": summarize(acc, slice(0, min(256, S)), "0..255", "kl_fp8_m", "kl_m_fp8"),
            "tok_512": summarize(acc, slice(0, S), f"0..{S-1}", "kl_fp8_m", "kl_m_fp8"),
        }
    print(f"  logit comparison done in {time.time()-t0:.1f}s", flush=True)
    return out_ref, out_fp8


def h_norm_stats(h_a, h_b):
    ha = h_a.float()
    hb = h_b.float()
    cos = float(F.cosine_similarity(ha, hb, dim=-1).mean().item())
    rel_l2 = float(((ha - hb).norm(dim=-1) / (ha.norm(dim=-1) + 1e-12)).mean().item())
    return {"cosine_mean": cos, "rel_l2_mean": rel_l2}


def estimate_aie2p_tflops(w_lo_sum, a_lo_sum):
    """Analytical effective TFLOPS for 3-pass dense Ozaki on AIE2P (54.5 dense / 118 2:4 sparse)."""
    # Pass 0: A_hi @ W_hi (dense)
    # Pass 1: A_hi @ W_lo (sparse if W_lo fits 2:4, else dense or 2:4 + overflow)
    # Pass 2: A_lo @ W_hi (sparse if A_lo fits 2:4, else dense or 2:4 + overflow)
    t_dense = 1.0 / AIE2P_DENSE_TFLOPS
    t_sparse = 1.0 / AIE2P_SPARSE_TFLOPS
    w_ovf = w_lo_sum["group_gt2_frac"]
    a_ovf = a_lo_sum["group_gt2_frac"]
    # Idealized: all 3 passes dense
    eff_3pass_dense = AIE2P_DENSE_TFLOPS / 3.0
    # If pass 1 & 2 run 2:4 sparse with NO overflow penalty (upper bound)
    eff_1d_2s_ideal = 1.0 / (t_dense + 2.0 * t_sparse)
    # Conservative: overflow fraction adds proportional sparse pass time (1 + ovf_frac)
    eff_1d_2s_ovf = 1.0 / (t_dense + (1.0 + w_ovf) * t_sparse + (1.0 + a_ovf) * t_sparse)
    # If a 2:4 sparse pass falls back to dense whenever >0% groups overflow:
    w_pass_t = t_sparse if w_ovf == 0.0 else t_dense
    a_pass_t = t_sparse if a_ovf == 0.0 else t_dense
    eff_strict = 1.0 / (t_dense + w_pass_t + a_pass_t)
    return {
        "aie2p_dense_tflops_ref": AIE2P_DENSE_TFLOPS,
        "aie2p_sparse_tflops_ref": AIE2P_SPARSE_TFLOPS,
        "ozaki3_all_dense_eff_tflops": float(eff_3pass_dense),
        "ozaki3_1d_2s_ideal_eff_tflops": float(eff_1d_2s_ideal),
        "ozaki3_1d_2s_ovf_scaled_eff_tflops": float(eff_1d_2s_ovf),
        "ozaki3_strict_no_ovf_eff_tflops": float(eff_strict),
        "w_lo_zero_frac": w_lo_sum["zero_frac"],
        "w_lo_group_le2_frac": w_lo_sum["group_le2_frac"],
        "a_lo_zero_frac": a_lo_sum["zero_frac"],
        "a_lo_group_le2_frac": a_lo_sum["group_le2_frac"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq-len", type=int, default=DEFAULT_SEQ_LEN)
    parser.add_argument("--no-compile", action="store_true", default=True)
    args = parser.parse_args()
    assert args.no_compile, "torch.compile is forbidden"
    seq_len = args.seq_len

    t_start = time.time()
    device = torch.device("cuda")
    torch.cuda.init()
    print(f"device: {torch.cuda.get_device_name(0)} | torch={torch.__version__} | hip={getattr(torch.version, 'hip', None)}", flush=True)
    print(f"seq_len={seq_len} | ROCFFT_RTC_PROCESS={os.environ.get('ROCFFT_RTC_PROCESS')} AOTRITON={os.environ.get('TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL')}", flush=True)

    traces = np.load(os.path.join(PROBE_DIR, "traces_28l.npz"))
    ids_np = traces["decode_ids"][:seq_len].copy()

    st = SafetensorsMmap()
    P._madvise_drop(st)
    emb_cpu = P.load_embedding_bf16(st)

    h_norms, route_idx, mxfp4_err, w_lo_tr, a_lo_tr, hi_tr, w2_tr, t_fwd = run_all_modes_lockstep(
        st, ids_np, emb_cpu, device
    )
    logits_vs_ref, logits_vs_fp8 = compare_logits_all(h_norms, st, device)
    st.close()

    h_vs_ref = {m: h_norm_stats(h_norms["bf16_ref"], h_norms[m]) for m in MODES if m != "bf16_ref"}
    h_vs_fp8 = {m: h_norm_stats(h_norms[MODE_FP8], h_norms[m]) for m in MODES if m not in ("bf16_ref", MODE_FP8)}
    rt_vs_ref = {m: routing_overlap_stats(route_idx["bf16_ref"], route_idx[m]) for m in MODES if m != "bf16_ref"}
    rt_vs_fp8 = {m: routing_overlap_stats(route_idx[MODE_FP8], route_idx[m]) for m in MODES if m not in ("bf16_ref", MODE_FP8)}

    w_lo_sum = w_lo_tr.summarize()
    a_lo_sum = a_lo_tr.summarize()
    hi_sum = hi_tr.summarize()
    w2_sum = w2_tr.summarize()
    tflops_est = estimate_aie2p_tflops(w_lo_sum, a_lo_sum)

    res = {
        "trace": "decode_cot_code",
        "seq_len": seq_len,
        "fp8_act_ref_spec": {
            "dtype": "torch.float8_e4m3fn",
            "granularity": "dynamic per-row (per-token) symmetric",
            "max_repr": FP8_MAX,
            "dense_weights": "exact BF16",
            "moe_weights": "exact native MXFP4",
            "accum": "FP32 -> BF16 (FP32 for MoE routed sum)",
        },
        "mxfp4_to_bfp16ebs8_max_abs_err": mxfp4_err,
        "modes_vs_bf16_ref": {
            m: {
                "h_norm": h_vs_ref[m],
                "routing_28L": rt_vs_ref[m],
                "logits": logits_vs_ref[m],
            }
            for m in MODES if m != "bf16_ref"
        },
        "modes_vs_fp8_act_ref": {
            m: {
                "h_norm": h_vs_fp8[m],
                "routing_28L": rt_vs_fp8[m],
                "logits": logits_vs_fp8[m],
            }
            for m in MODES if m not in ("bf16_ref", MODE_FP8)
        },
        "moe_w2_2to4_overflow": w2_sum,
        "dense_ozaki_sparsity": {
            "W_lo": w_lo_sum,
            "A_lo": a_lo_sum,
            "hi_sanity": hi_sum,
            "aie2p_tflops_estimate": tflops_est,
        },
        "timing_sec": {
            "forward_all_modes": t_fwd,
            "total": time.time() - t_start,
        },
        "peak_rss_gib": float(V.rss_gib()),
        "peak_vram_gib": float(torch.cuda.max_memory_allocated() / 2**30),
    }

    out_path = "/home/q/Development/Projects/nemochonk-16g/results/bfp16ebs8_ablation.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)

    print("\n=== SUMMARY (vs bf16_ref, 512 tok) ===", flush=True)
    for m in MODES:
        if m == "bf16_ref":
            continue
        lg = logits_vs_ref[m]["tok_512"]
        hn = h_vs_ref[m]
        rt = rt_vs_ref[m]
        print(
            f"{m:42s} | KL={lg['kl_ref_m_mean']:.6f} | max_abs={lg['logit_max_abs_mean']:.4f} "
            f"| h_rel_l2={hn['rel_l2_mean']:.5f} | top1={lg['top1_agree']*100:.2f}% "
            f"| rt={rt['elem_overlap']*100:.2f}% (exact={rt['exact_top10_set_agree']*100:.2f}%)",
            flush=True,
        )
    print("\n=== SUMMARY (vs fp8_act_ref, 512 tok) ===", flush=True)
    for m in MODES:
        if m in ("bf16_ref", MODE_FP8):
            continue
        lg = logits_vs_fp8[m]["tok_512"]
        hn = h_vs_fp8[m]
        rt = rt_vs_fp8[m]
        print(
            f"{m:42s} | KL={lg['kl_fp8_m_mean']:.6f} | max_abs={lg['logit_max_abs_mean']:.4f} "
            f"| h_rel_l2={hn['rel_l2_mean']:.5f} | top1={lg['top1_agree']*100:.2f}% "
            f"| rt={rt['elem_overlap']*100:.2f}% (exact={rt['exact_top10_set_agree']*100:.2f}%)",
            flush=True,
        )
    print("\n=== W2 2:4 OVERFLOW ===", flush=True)
    print(json.dumps({
        "raw_relu2": w2_sum["raw_relu2"],
        "post_bfp16ebs8": w2_sum["post_bfp16ebs8"],
    }, indent=2), flush=True)
    print("\n=== DENSE OZAKI SPARSITY ===", flush=True)
    print(json.dumps({
        "W_lo_zero_frac": w_lo_sum["zero_frac"],
        "W_lo_group_le2_frac": w_lo_sum["group_le2_frac"],
        "W_lo_group_gt2_frac": w_lo_sum["group_gt2_frac"],
        "A_lo_zero_frac": a_lo_sum["zero_frac"],
        "A_lo_group_le2_frac": a_lo_sum["group_le2_frac"],
        "A_lo_group_gt2_frac": a_lo_sum["group_gt2_frac"],
        "tflops": tflops_est,
    }, indent=2), flush=True)
    print(f"\nwrote {out_path} | peak_rss={res['peak_rss_gib']:.2f}G | peak_vram={res['peak_vram_gib']:.2f}G | total={res['timing_sec']['total']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
