#!/usr/bin/env python3
"""72-sublayer lockstep verification of w2 ReLU^2 2-pass sparse Ozaki fix.

Extends scripts/ablate_bfp16ebs8.py (without modifying it) on decode_cot_code
(512 tokens, pure eager ROCm ONLY) with 5 modes compared against BOTH:
  - bf16_ref        (exact BF16 matmuls, matching ablate_bfp16ebs8.py)
  - bf16_f32acc_ref (exact BF16 operands with FP32 matmul accumulation and
                     no per-expert BF16 output rounding)

Modes:
  1. bf16_ref
  2. bf16_f32acc_ref
  3. all_1pass_except_w2_2pass_sparse
       1-pass bfp16ebs8 on dense + w1; 2-pass 2:4 sparse
       (aw_hi_top2 + aw_lo_top2) @ w2 (no overflow pass).
  4. dense_ozaki3_w1_2pass_w2_2pass_sparse_drop
       3-pass Ozaki dense + 2-pass w1 + 2-pass 2:4 sparse
       (aw_hi_top2 + aw_lo_top2) @ w2 (no overflow pass).
  5. dense_ozaki3_w1_2pass_w2_2pass_exact
       3-pass Ozaki dense + 2-pass w1 + 2-pass full (aw_hi + aw_lo) @ w2.

Also records exact aw_hi, aw_lo, and raw aw sparsity (% zeros, % 4-groups <= 2
nonzeros, nnz histograms, overflow rates, and dropped L1/L2 energy) across all
28 MoE layers, plus aw_hi + aw_lo reconstruction error vs exact BF16 aw.

Writes results/w2_2pass_sparse.json only. Does NOT touch STATUS.md or
ablate_bfp16ebs8.py.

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
OUT_PATH = "/home/q/Development/Projects/nemochonk-16g/results/w2_2pass_sparse.json"

AIE2P_DENSE_TFLOPS = 54.5
AIE2P_SPARSE_TFLOPS = 118.0

MODE_BF16 = "bf16_ref"
MODE_F32ACC = "bf16_f32acc_ref"
MODE_1P_W2_2PS = "all_1pass_except_w2_2pass_sparse"
MODE_OZ3_W2_2PS_DROP = "dense_ozaki3_w1_2pass_w2_2pass_sparse_drop"
MODE_OZ3_W2_2P_EXACT = "dense_ozaki3_w1_2pass_w2_2pass_exact"

MODES = [
    MODE_BF16,
    MODE_F32ACC,
    MODE_1P_W2_2PS,
    MODE_OZ3_W2_2PS_DROP,
    MODE_OZ3_W2_2P_EXACT,
]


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


class TensorSparsityTracker:
    """GPU-accumulated exact 2:4 sparsity & overflow tracker across 28 MoE layers."""

    def __init__(self, name: str, device: torch.device):
        self.name = name
        self.device = device
        self.layer_bufs = {}

    def _get(self, layer_idx: int):
        buf = self.layer_bufs.get(layer_idx)
        if buf is None:
            buf = {
                "hist": torch.zeros(5, dtype=torch.int64, device=self.device),
                "elems": 0,
                "nz_cnt": torch.zeros((), dtype=torch.int64, device=self.device),
                "ovf_cnt": torch.zeros((), dtype=torch.int64, device=self.device),
                "l1_tot": torch.zeros((), dtype=torch.float64, device=self.device),
                "l1_ovf": torch.zeros((), dtype=torch.float64, device=self.device),
                "l2_tot": torch.zeros((), dtype=torch.float64, device=self.device),
                "l2_ovf": torch.zeros((), dtype=torch.float64, device=self.device),
            }
            self.layer_bufs[layer_idx] = buf
        return buf

    def record(self, layer_idx: int, x: torch.Tensor, x_ovf: torch.Tensor = None, nnz: torch.Tensor = None):
        buf = self._get(layer_idx)
        buf["elems"] += int(x.numel())
        if nnz is None:
            nnz = (x != 0.0).reshape(-1, 4).sum(dim=-1)
        buf["hist"] += torch.bincount(nnz.reshape(-1), minlength=5)
        buf["nz_cnt"] += (x != 0.0).sum()
        buf["l1_tot"] += x.abs().double().sum()
        buf["l2_tot"] += x.double().square().sum()
        if x_ovf is not None:
            buf["ovf_cnt"] += (x_ovf != 0.0).sum()
            buf["l1_ovf"] += x_ovf.abs().double().sum()
            buf["l2_ovf"] += x_ovf.double().square().sum()

    def summarize(self):
        tot_hist = np.zeros(5, dtype=np.int64)
        tot_elems = 0
        tot_nz = 0
        tot_ovf = 0
        tot_l1 = 0.0
        tot_l1_ovf = 0.0
        tot_l2 = 0.0
        tot_l2_ovf = 0.0
        per_layer = []
        le2_rates = []
        gt2_rates = []
        zero_rates = []

        for li in sorted(self.layer_bufs):
            b = self.layer_bufs[li]
            h = b["hist"].cpu().numpy().astype(np.int64)
            ne = int(b["elems"])
            nz = int(b["nz_cnt"].item())
            ovf = int(b["ovf_cnt"].item())
            l1t = float(b["l1_tot"].item())
            l1o = float(b["l1_ovf"].item())
            l2t = float(b["l2_tot"].item())
            l2o = float(b["l2_ovf"].item())
            ng = int(h.sum())
            z_frac = float((ne - nz) / ne) if ne else 0.0
            le2_frac = float(h[:3].sum() / ng) if ng else 0.0
            gt2_frac = float(h[3:].sum() / ng) if ng else 0.0
            zero_rates.append(z_frac)
            le2_rates.append(le2_frac)
            gt2_rates.append(gt2_frac)

            tot_hist += h
            tot_elems += ne
            tot_nz += nz
            tot_ovf += ovf
            tot_l1 += l1t
            tot_l1_ovf += l1o
            tot_l2 += l2t
            tot_l2_ovf += l2o

            per_layer.append({
                "moe_idx": int(li),
                "elems": ne,
                "zero_frac": z_frac,
                "group_le2_frac": le2_frac,
                "group_gt2_frac": gt2_frac,
                "group_nnz_hist": [int(v) for v in h.tolist()],
                "nz_elem_ovf_frac": float(ovf / nz) if nz else 0.0,
                "dropped_l1_frac": float(l1o / l1t) if l1t > 0 else 0.0,
                "dropped_l2_energy_frac": float(l2o / l2t) if l2t > 0 else 0.0,
                "dropped_l2_rel_norm": float((l2o / l2t) ** 0.5) if l2t > 0 else 0.0,
            })

        tot_ng = int(tot_hist.sum())
        return {
            "name": self.name,
            "total_elems": int(tot_elems),
            "total_groups_4": int(tot_ng),
            "zero_frac": float((tot_elems - tot_nz) / tot_elems) if tot_elems else 0.0,
            "nz_frac": float(tot_nz / tot_elems) if tot_elems else 0.0,
            "group_le2_frac": float(tot_hist[:3].sum() / tot_ng) if tot_ng else 0.0,
            "group_gt2_frac": float(tot_hist[3:].sum() / tot_ng) if tot_ng else 0.0,
            "group_nnz_hist": [int(v) for v in tot_hist.tolist()],
            "group_nnz_frac": [float(v / tot_ng) if tot_ng else 0.0 for v in tot_hist.tolist()],
            "nz_elem_overflow_frac": float(tot_ovf / tot_nz) if tot_nz else 0.0,
            "dropped_l1_frac": float(tot_l1_ovf / tot_l1) if tot_l1 > 0 else 0.0,
            "dropped_l2_energy_frac": float(tot_l2_ovf / tot_l2) if tot_l2 > 0 else 0.0,
            "dropped_l2_rel_norm": float((tot_l2_ovf / tot_l2) ** 0.5) if tot_l2 > 0 else 0.0,
            "per_layer_zero_min": float(min(zero_rates)) if zero_rates else 0.0,
            "per_layer_zero_max": float(max(zero_rates)) if zero_rates else 0.0,
            "per_layer_group_le2_min": float(min(le2_rates)) if le2_rates else 0.0,
            "per_layer_group_le2_max": float(max(le2_rates)) if le2_rates else 0.0,
            "per_layer_group_gt2_min": float(min(gt2_rates)) if gt2_rates else 0.0,
            "per_layer_group_gt2_max": float(max(gt2_rates)) if gt2_rates else 0.0,
            "per_layer": per_layer,
        }


class W2ReconTracker:
    """Tracks aw_hi + aw_lo reconstruction error and combined 2:4 drop error vs exact BF16 aw."""

    def __init__(self, device: torch.device):
        self.device = device
        self.aw_l1 = torch.zeros((), dtype=torch.float64, device=device)
        self.aw_l2 = torch.zeros((), dtype=torch.float64, device=device)
        self.oz_err_l1 = torch.zeros((), dtype=torch.float64, device=device)
        self.oz_err_l2 = torch.zeros((), dtype=torch.float64, device=device)
        self.oz_max_abs = torch.zeros((), dtype=torch.float32, device=device)
        self.oz_hi_err_l2 = torch.zeros((), dtype=torch.float64, device=device)
        self.drop_err_l1 = torch.zeros((), dtype=torch.float64, device=device)
        self.drop_err_l2 = torch.zeros((), dtype=torch.float64, device=device)

    def record(self, aw: torch.Tensor, aw_hi: torch.Tensor, aw_lo: torch.Tensor,
               aw_hi_ovf: torch.Tensor, aw_lo_ovf: torch.Tensor):
        aw_f = aw.float()
        self.aw_l1 += aw_f.abs().double().sum()
        self.aw_l2 += aw_f.double().square().sum()
        hi_err = aw_f - aw_hi
        self.oz_hi_err_l2 += hi_err.double().square().sum()
        oz_err = aw_f - (aw_hi + aw_lo)
        self.oz_err_l1 += oz_err.abs().double().sum()
        self.oz_err_l2 += oz_err.double().square().sum()
        cur_max = oz_err.abs().amax()
        self.oz_max_abs = torch.maximum(self.oz_max_abs, cur_max)
        comb_ovf = aw_hi_ovf + aw_lo_ovf
        self.drop_err_l1 += comb_ovf.abs().double().sum()
        self.drop_err_l2 += comb_ovf.double().square().sum()

    def summarize(self):
        l1 = float(self.aw_l1.item())
        l2 = float(self.aw_l2.item())
        oz_l1 = float(self.oz_err_l1.item())
        oz_l2 = float(self.oz_err_l2.item())
        hi_l2 = float(self.oz_hi_err_l2.item())
        dr_l1 = float(self.drop_err_l1.item())
        dr_l2 = float(self.drop_err_l2.item())
        return {
            "aw_hi_1pass_rel_l2_vs_aw": float((hi_l2 / l2) ** 0.5) if l2 > 0 else 0.0,
            "aw_hi_plus_lo_rel_l2_vs_aw": float((oz_l2 / l2) ** 0.5) if l2 > 0 else 0.0,
            "aw_hi_plus_lo_l1_frac_vs_aw": float(oz_l1 / l1) if l1 > 0 else 0.0,
            "aw_hi_plus_lo_max_abs": float(self.oz_max_abs.item()),
            "combined_2to4_drop_l1_frac_vs_aw": float(dr_l1 / l1) if l1 > 0 else 0.0,
            "combined_2to4_drop_l2_energy_frac_vs_aw": float(dr_l2 / l2) if l2 > 0 else 0.0,
            "combined_2to4_drop_rel_l2_vs_aw": float((dr_l2 / l2) ** 0.5) if l2 > 0 else 0.0,
        }


def dense_matmul(a: torch.Tensor, w: torch.Tensor, mode: str,
                 ozaki_cache: dict = None, cache_key: str = None) -> torch.Tensor:
    """Dense BF16 linear layer matmul dispatcher for all 5 modes."""
    if mode == MODE_BF16:
        return a @ w.T
    if mode == MODE_F32ACC:
        return (a.float() @ w.float().T).to(torch.bfloat16)
    if mode == MODE_1P_W2_2PS:
        return V.bfp16_matmul(a, w, True)
    # 3-pass residual Ozaki bfp16ebs8: A_hi@W_hi + A_hi@W_lo + A_lo@W_hi
    if ozaki_cache is not None and cache_key in ozaki_cache:
        w_hi, w_lo = ozaki_cache[cache_key]
    else:
        w_hi, w_lo = ozaki_split_bfp16ebs8(w)
        if ozaki_cache is not None and cache_key is not None:
            ozaki_cache[cache_key] = (w_hi, w_lo)
    a_hi, a_lo = ozaki_split_bfp16ebs8(a)
    out = (a_hi @ w_hi.T) + (a_hi @ w_lo.T) + (a_lo @ w_hi.T)
    return out.to(torch.bfloat16)


def gdp_mixer_mode(x, w, mode: str, ozaki_cache: dict, chunk_tok=GDP_CHUNK_TOK):
    """Exact chunkwise WY GDP mixer with mode-specific linear matmuls on W_in and g_wo."""
    b, s, _ = x.shape
    assert s % chunk_tok == 0, f"s={s} must be divisible by chunk_tok={chunk_tok}"
    t = w.tensors
    if "gdp_W_in" not in ozaki_cache:
        ozaki_cache["gdp_W_in"] = torch.cat(
            [t["g_wo_gate"], t["g_wv"], t["g_wk"], t["g_wq"], t["g_w_beta"], t["g_w_decay"]], dim=0
        )
    W_in = ozaki_cache["gdp_W_in"]
    proj = dense_matmul(x, W_in, mode, ozaki_cache=ozaki_cache, cache_key="gdp_W_in_oz")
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
    return dense_matmul(normed, t["g_wo"], mode, ozaki_cache=ozaki_cache, cache_key="gdp_wo_oz")


def dsa_attention_mode(x, w, mode: str, ozaki_cache: dict):
    """Exact DSA causal attention (S <= 2048) with mode-specific linear matmuls."""
    b, s, _ = x.shape
    assert s <= 2048, "ablation uses pure causal path for s <= 2048"
    t = w.tensors
    q = dense_matmul(x, t["attn_wq"], mode, ozaki_cache=ozaki_cache, cache_key="dsa_wq_oz").view(b, s, 16, 256).transpose(1, 2)
    k = dense_matmul(x, t["attn_wk"], mode, ozaki_cache=ozaki_cache, cache_key="dsa_wk_oz").view(b, s, 1, 256).transpose(1, 2).expand(b, 16, s, 256)
    v = dense_matmul(x, t["attn_wv"], mode, ozaki_cache=ozaki_cache, cache_key="dsa_wv_oz").view(b, s, 1, 256).transpose(1, 2).expand(b, 16, s, 256)
    with torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.MATH]):
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    o = o.transpose(1, 2).reshape(b, s, 4096)
    return dense_matmul(o, t["attn_wo"], mode, ozaki_cache=ozaki_cache, cache_key="dsa_wo_oz")


def moe_experts_lockstep(h_by_mode, weights_by_mode, idx_by_mode, packed, device,
                         moe_idx: int, raw_tr: TensorSparsityTracker,
                         hi_tr: TensorSparsityTracker, lo_tr: TensorSparsityTracker,
                         recon_tr: W2ReconTracker, exp_chunk=64):
    """Run all 5 modes through one MXFP4 dequantized chunk at a time."""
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

                if m == MODE_BF16:
                    z = hm @ w1_bf.T
                    aw = (R.clamped_relu2(z).float() * ws.unsqueeze(1)).to(torch.bfloat16)
                    out_m[rows] += (aw @ w2_bf.T).float()
                elif m == MODE_F32ACC:
                    z = (hm.float() @ w1_f.T).to(torch.bfloat16)
                    aw = (R.clamped_relu2(z).float() * ws.unsqueeze(1)).to(torch.bfloat16)
                    out_m[rows] += aw.float() @ w2_f.T
                elif m == MODE_1P_W2_2PS:
                    # 1-pass w1; 2-pass 2:4 sparse (aw_hi_top2 + aw_lo_top2) @ w2
                    hq = V.quant_bfp16ebs8(hm)
                    z = (hq @ w1_f.T).to(torch.bfloat16)
                    aw = (R.clamped_relu2(z).float() * ws.unsqueeze(1)).to(torch.bfloat16)
                    aw_hi, aw_lo = ozaki_split_bfp16ebs8(aw)
                    aw_hi_top2, _, _ = apply_2to4_split(aw_hi)
                    aw_lo_top2, _, _ = apply_2to4_split(aw_lo)
                    out_m[rows] += (aw_hi_top2 @ w2_f.T) + (aw_lo_top2 @ w2_f.T)
                elif m == MODE_OZ3_W2_2PS_DROP:
                    # 2-pass w1; 2-pass 2:4 sparse (aw_hi_top2 + aw_lo_top2) @ w2
                    h_hi, h_lo = ozaki_split_bfp16ebs8(hm)
                    z = ((h_hi @ w1_f.T) + (h_lo @ w1_f.T)).to(torch.bfloat16)
                    aw = (R.clamped_relu2(z).float() * ws.unsqueeze(1)).to(torch.bfloat16)
                    aw_hi, aw_lo = ozaki_split_bfp16ebs8(aw)
                    aw_hi_top2, aw_hi_ovf, aw_hi_nnz = apply_2to4_split(aw_hi)
                    aw_lo_top2, aw_lo_ovf, aw_lo_nnz = apply_2to4_split(aw_lo)
                    raw_tr.record(moe_idx, aw)
                    hi_tr.record(moe_idx, aw_hi, aw_hi_ovf, aw_hi_nnz)
                    lo_tr.record(moe_idx, aw_lo, aw_lo_ovf, aw_lo_nnz)
                    recon_tr.record(aw, aw_hi, aw_lo, aw_hi_ovf, aw_lo_ovf)
                    out_m[rows] += (aw_hi_top2 @ w2_f.T) + (aw_lo_top2 @ w2_f.T)
                elif m == MODE_OZ3_W2_2P_EXACT:
                    # 2-pass w1; 2-pass full (aw_hi + aw_lo) @ w2
                    h_hi, h_lo = ozaki_split_bfp16ebs8(hm)
                    z = ((h_hi @ w1_f.T) + (h_lo @ w1_f.T)).to(torch.bfloat16)
                    aw = (R.clamped_relu2(z).float() * ws.unsqueeze(1)).to(torch.bfloat16)
                    aw_hi, aw_lo = ozaki_split_bfp16ebs8(aw)
                    out_m[rows] += (aw_hi @ w2_f.T) + (aw_lo @ w2_f.T)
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
    raw_tr = TensorSparsityTracker("aw_raw", device)
    hi_tr = TensorSparsityTracker("aw_hi", device)
    lo_tr = TensorSparsityTracker("aw_lo", device)
    recon_tr = W2ReconTracker(device)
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
                    routed_input = R.shortcut_routed_input(streams[m], w)
                    flat = routed_input.reshape(-1, R.HIDDEN)
                    ws, idx = R.route(flat, w)  # router stays FP32
                    route_idx[m][m_idx] = idx.cpu().numpy().astype(np.int16)
                    weights_by_mode[m] = ws
                    idx_by_mode[m] = idx
                    h_by_mode[m] = dense_matmul(
                        flat, t["down_proj"], m, ozaki_cache=ozaki_cache, cache_key="down_proj_oz"
                    )
                    del routed_input, flat

                routed_sums, me = moe_experts_lockstep(
                    h_by_mode, weights_by_mode, idx_by_mode, packed, device,
                    moe_idx=m_idx, raw_tr=raw_tr, hi_tr=hi_tr, lo_tr=lo_tr,
                    recon_tr=recon_tr, exp_chunk=64,
                )
                if m_idx == 0:
                    mxfp4_err = me
                del h_by_mode, weights_by_mode, idx_by_mode, packed

                for m in MODES:
                    b, s, _ = streams[m].shape
                    normed = R.rms_norm(routed_sums[m], t["latent_norm"])
                    routed = dense_matmul(
                        normed, t["up_proj"], m, ozaki_cache=ozaki_cache, cache_key="up_proj_oz"
                    ).reshape(b, s, R.HIDDEN)

                    read, write, retention = R.conn_factors(*t["mixer_conn"])
                    mixer_input = R.rms_norm(R.read_streams(streams[m], read), t["attn_norm"])
                    if ltype == "shortcut_moe_attn":
                        update = dsa_attention_mode(mixer_input, w, m, ozaki_cache)
                    else:
                        update = gdp_mixer_mode(mixer_input, w, m, ozaki_cache)
                    streams[m] = R.write_streams(streams[m], update, write, retention)

                    read, write, retention = R.conn_factors(*t["moe_conn"])
                    shared_input = R.rms_norm(R.read_streams(streams[m], read), t["ffn_norm"])
                    zsh = dense_matmul(
                        shared_input, t["shared_w1"], m, ozaki_cache=ozaki_cache, cache_key="shared_w1_oz"
                    )
                    shared = dense_matmul(
                        R.clamped_relu2(zsh), t["shared_w2"], m, ozaki_cache=ozaki_cache, cache_key="shared_w2_oz"
                    )
                    streams[m] = R.write_streams(streams[m], routed + shared, write, retention)
                    del normed, routed, mixer_input, update, shared_input, zsh, shared

                del routed_sums
                m_idx += 1
            else:
                t_d = w.tensors
                for m in MODES:
                    read, write, retention = R.conn_factors(*t_d["conn"])
                    bi = R.rms_norm(R.read_streams(streams[m], read), t_d["norm"])
                    if ltype == "mlp":
                        z = dense_matmul(bi, t_d["w1"], m, ozaki_cache=ozaki_cache, cache_key="mlp_w1_oz")
                        upd = dense_matmul(
                            R.clamped_relu2(z), t_d["w2"], m, ozaki_cache=ozaki_cache, cache_key="mlp_w2_oz"
                        )
                        del z
                    else:
                        upd = gdp_mixer_mode(bi, w, m, ozaki_cache)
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
    return h_norms, route_idx, mxfp4_err, raw_tr, hi_tr, lo_tr, recon_tr, elapsed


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
    """Stream output.weight once and compare every mode vs bf16_ref and bf16_f32acc_ref."""
    t0 = time.time()
    out_w = V.load_bf16_raw(st, "output.weight", device)
    S = h_norms[MODE_BF16].shape[0]
    chunk = 64

    cmp_ref_modes = [m for m in MODES if m != MODE_BF16]
    cmp_f32_modes = [m for m in MODES if m not in (MODE_BF16, MODE_F32ACC)]

    def new_acc():
        return {"kl_ab": [], "kl_ba": [], "cos": [], "ma": [], "t1": [], "t5": []}

    vs_ref = {m: new_acc() for m in cmp_ref_modes}
    vs_f32 = {m: new_acc() for m in cmp_f32_modes}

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
            lg_ref = (h_dev[MODE_BF16][i0:i1] @ out_w.T).float()
            lp_ref = F.log_softmax(lg_ref, dim=-1)
            p_ref = lp_ref.exp()
            top5_ref = lg_ref.topk(5, dim=-1).indices

            lg_f32 = (h_dev[MODE_F32ACC][i0:i1] @ out_w.T).float()
            lp_f32 = F.log_softmax(lg_f32, dim=-1)
            p_f32 = lp_f32.exp()
            top5_f32 = lg_f32.topk(5, dim=-1).indices

            push(vs_ref[MODE_F32ACC], lg_ref, lp_ref, p_ref, top5_ref, lg_f32, lp_f32, p_f32, top5_f32)

            for m in cmp_f32_modes:
                lg_m = (h_dev[m][i0:i1] @ out_w.T).float()
                lp_m = F.log_softmax(lg_m, dim=-1)
                p_m = lp_m.exp()
                top5_m = lg_m.topk(5, dim=-1).indices
                push(vs_ref[m], lg_ref, lp_ref, p_ref, top5_ref, lg_m, lp_m, p_m, top5_m)
                push(vs_f32[m], lg_f32, lp_f32, p_f32, top5_f32, lg_m, lp_m, p_m, top5_m)
                del lg_m, lp_m, p_m, top5_m

            del lg_ref, lp_ref, p_ref, top5_ref, lg_f32, lp_f32, p_f32, top5_f32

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
    out_f32 = {}
    for m, acc in vs_f32.items():
        out_f32[m] = {
            "tok_256": summarize(acc, slice(0, min(256, S)), "0..255", "kl_f32_m", "kl_m_f32"),
            "tok_512": summarize(acc, slice(0, S), f"0..{S-1}", "kl_f32_m", "kl_m_f32"),
        }
    print(f"  logit comparison done in {time.time()-t0:.1f}s", flush=True)
    return out_ref, out_f32


def h_norm_stats(h_a, h_b):
    ha = h_a.float()
    hb = h_b.float()
    cos = float(F.cosine_similarity(ha, hb, dim=-1).mean().item())
    rel_l2 = float(((ha - hb).norm(dim=-1) / (ha.norm(dim=-1) + 1e-12)).mean().item())
    return {"cosine_mean": cos, "rel_l2_mean": rel_l2}


def estimate_w2_2pass_tflops(hi_sum, lo_sum):
    """Analytical AIE2P effective TFLOPS for 2-pass w2 (aw_hi @ w2 + aw_lo @ w2)."""
    t_dense = 1.0 / AIE2P_DENSE_TFLOPS
    t_sparse = 1.0 / AIE2P_SPARSE_TFLOPS
    hi_ovf = hi_sum["group_gt2_frac"]
    lo_ovf = lo_sum["group_gt2_frac"]
    return {
        "aie2p_dense_tflops_ref": AIE2P_DENSE_TFLOPS,
        "aie2p_sparse_tflops_ref": AIE2P_SPARSE_TFLOPS,
        "w2_1pass_sparse_ideal_tflops": float(AIE2P_SPARSE_TFLOPS),
        "w2_2pass_both_sparse_drop_tflops": float(AIE2P_SPARSE_TFLOPS / 2.0),
        "w2_2pass_sparse_hi_dense_lo_tflops": float(1.0 / (t_sparse + t_dense)),
        "w2_2pass_both_sparse_ovf_scaled_tflops": float(1.0 / ((1.0 + hi_ovf) * t_sparse + (1.0 + lo_ovf) * t_sparse)),
        "w2_2pass_both_dense_tflops": float(AIE2P_DENSE_TFLOPS / 2.0),
        "aw_hi_zero_frac": hi_sum["zero_frac"],
        "aw_hi_group_le2_frac": hi_sum["group_le2_frac"],
        "aw_hi_group_gt2_frac": hi_ovf,
        "aw_lo_zero_frac": lo_sum["zero_frac"],
        "aw_lo_group_le2_frac": lo_sum["group_le2_frac"],
        "aw_lo_group_gt2_frac": lo_ovf,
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

    h_norms, route_idx, mxfp4_err, raw_tr, hi_tr, lo_tr, recon_tr, t_fwd = run_all_modes_lockstep(
        st, ids_np, emb_cpu, device
    )
    logits_vs_ref, logits_vs_f32 = compare_logits_all(h_norms, st, device)
    st.close()

    h_vs_ref = {m: h_norm_stats(h_norms[MODE_BF16], h_norms[m]) for m in MODES if m != MODE_BF16}
    h_vs_f32 = {m: h_norm_stats(h_norms[MODE_F32ACC], h_norms[m]) for m in MODES if m not in (MODE_BF16, MODE_F32ACC)}
    rt_vs_ref = {m: routing_overlap_stats(route_idx[MODE_BF16], route_idx[m]) for m in MODES if m != MODE_BF16}
    rt_vs_f32 = {m: routing_overlap_stats(route_idx[MODE_F32ACC], route_idx[m]) for m in MODES if m not in (MODE_BF16, MODE_F32ACC)}

    raw_sum = raw_tr.summarize()
    hi_sum = hi_tr.summarize()
    lo_sum = lo_tr.summarize()
    recon_sum = recon_tr.summarize()
    tflops_est = estimate_w2_2pass_tflops(hi_sum, lo_sum)

    res = {
        "trace": "decode_cot_code",
        "seq_len": seq_len,
        "modes": MODES,
        "bf16_f32acc_ref_spec": {
            "dense": "(a.float() @ w.float().T).to(torch.bfloat16)",
            "moe_w1": "z = (hm.float() @ w1_f.T).to(torch.bfloat16)",
            "moe_w2": "out_m[rows] += aw.float() @ w2_f.T (FP32 accum across experts, no per-expert BF16 output rounding)",
        },
        "mxfp4_to_bfp16ebs8_max_abs_err": mxfp4_err,
        "modes_vs_bf16_ref": {
            m: {
                "h_norm": h_vs_ref[m],
                "routing_28L": rt_vs_ref[m],
                "logits": logits_vs_ref[m],
            }
            for m in MODES if m != MODE_BF16
        },
        "modes_vs_bf16_f32acc_ref": {
            m: {
                "h_norm": h_vs_f32[m],
                "routing_28L": rt_vs_f32[m],
                "logits": logits_vs_f32[m],
            }
            for m in MODES if m not in (MODE_BF16, MODE_F32ACC)
        },
        "w2_2pass_sparsity_28L": {
            "source_mode": MODE_OZ3_W2_2PS_DROP,
            "aw_raw": raw_sum,
            "aw_hi": hi_sum,
            "aw_lo": lo_sum,
            "reconstruction_vs_aw": recon_sum,
            "aie2p_tflops_estimate": tflops_est,
        },
        "timing_sec": {
            "forward_all_modes": t_fwd,
            "total": time.time() - t_start,
        },
        "peak_rss_gib": float(V.rss_gib()),
        "peak_vram_gib": float(torch.cuda.max_memory_allocated() / 2**30),
    }

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(res, f, indent=2)

    print("\n=== SUMMARY (vs bf16_ref, 512 tok) ===", flush=True)
    for m in MODES:
        if m == MODE_BF16:
            continue
        lg = logits_vs_ref[m]["tok_512"]
        hn = h_vs_ref[m]
        rt = rt_vs_ref[m]
        print(
            f"{m:42s} | KL={lg['kl_ref_m_mean']:.6f} | max_abs={lg['logit_max_abs_mean']:.4f} "
            f"| h_rel_l2={hn['rel_l2_mean']:.5f} | top1={lg['top1_agree']*100:.2f}% ({lg['top1_agree_count']}/512) "
            f"| rt={rt['elem_overlap']*100:.2f}% (exact={rt['exact_top10_set_agree']*100:.2f}%)",
            flush=True,
        )

    print("\n=== SUMMARY (vs bf16_f32acc_ref, 512 tok) ===", flush=True)
    for m in MODES:
        if m in (MODE_BF16, MODE_F32ACC):
            continue
        lg = logits_vs_f32[m]["tok_512"]
        hn = h_vs_f32[m]
        rt = rt_vs_f32[m]
        print(
            f"{m:42s} | KL={lg['kl_f32_m_mean']:.6f} | max_abs={lg['logit_max_abs_mean']:.4f} "
            f"| h_rel_l2={hn['rel_l2_mean']:.5f} | top1={lg['top1_agree']*100:.2f}% ({lg['top1_agree_count']}/512) "
            f"| rt={rt['elem_overlap']*100:.2f}% (exact={rt['exact_top10_set_agree']*100:.2f}%)",
            flush=True,
        )

    print("\n=== W2 2-PASS SPARSITY (28 MoE layers) ===", flush=True)
    for label, s in [("aw_raw", raw_sum), ("aw_hi", hi_sum), ("aw_lo", lo_sum)]:
        print(
            f"{label:8s} | zeros={s['zero_frac']*100:.3f}% | g<=2={s['group_le2_frac']*100:.3f}% "
            f"| g>2={s['group_gt2_frac']*100:.3f}% | nz_ovf={s['nz_elem_overflow_frac']*100:.3f}% "
            f"| drop_l1={s['dropped_l1_frac']*100:.3f}% | drop_l2_rel={s['dropped_l2_rel_norm']*100:.3f}%",
            flush=True,
        )
    print("\n=== RECONSTRUCTION & TFLOPS ===", flush=True)
    print(json.dumps({"recon": recon_sum, "tflops": tflops_est}, indent=2), flush=True)
    print(f"\nwrote {OUT_PATH} | peak_rss={res['peak_rss_gib']:.2f}G | peak_vram={res['peak_vram_gib']:.2f}G | total={res['timing_sec']['total']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
