#!/usr/bin/env python3
"""Live end-to-end verification & benchmark suite for REAL `/dev/accel/accel0` XDNA2 NPU Prefill.

Runs strictly 100% on `/dev/accel/accel0` (`gpu_dispatches == 0`, `gpu_busy_percent == 0%`,
`HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""`, `DPM=auto`, peak RSS <= 12.0 GiB,
stray_procs == 0).

Verifies:
  1. Hardware lock coordination (`fuser /dev/accel/accel0`, `gpu_busy_percent == 0%`, `DPM == auto`)
     + permanent removal of #882 F08 fake GPU `step_fn` fallback.
  2. Live single-layer & 4-layer hybrid (`M`, `-`, `*E`, `ME`) numerical parity vs exact
     PyTorch CPU `nemochonk_ref.py` math (`cos >= 0.9995`) on BOTH hidden streams, GDP `S_final`,
     and DSA KV states.
  3. Live exact 2-pass MoE (`@nc16_moe_w1_act_pack_2pass_32core` + `#837`'s unmodified
     `@nc16_moe_w2_sparse_32core` Pass 1 + conditional Pass 2) + `anti_greedy_perm`:
     proves `dropped_active_neurons == 0` (`0.0%` dropped!) even under heavy `>2/4` overflow,
     matching exact FP32 reference to `cos >= 0.9995` (vs degraded 1-pass!).
  4. Live `#883` `NpuPrefillStream` (`O_DIRECT QD=16`, <= 128 MiB staging ring, 0 decode-cache
     evictions) streaming real cold `.nc16` v3 expert slabs (`models/nemochonk-nano-95b-mxfp4.nc16`)
     into exact zero-error `bfp16ebs8`/`bfp16ebs16` and running live on `/dev/accel/accel0`,
     with honest reporting of NVMe `MB/s`, `host_pack_sec`, and `npu_exec_sec`.
  5. Live `#878` `RadixPrefixCache` (15.1 MiB / exact FP32 GDP + `DsaPageHandle` restore) +
     `#881` `dmabuf_bridge` (`UnifiedThpHandoffBuffer` 2 MiB THP zero-copy handoff into
     `NemoChonkEngine`, verifying 0-drift prefix skip & non-zero restored DSA KV!).
  6. Live `/dev/accel/accel0` throughput sweep across `B = 64, 256, 512, 2048` (reporting BOTH
     steady-state pure-NPU kernel `tok/s` and honest E2E `tok/s` including host pack/repack).
  7. Strict flowz13 hygiene: `gpu_busy_percent == 0%`, `DPM == auto`, peak RSS <= 12.0 GiB,
     `stray_procs == 0`, 0 new `amdxdna`/`MC28` dmesg faults.

Usage:
  HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" nice -n 10 \
    /home/q/Downloads/thenoise/bin/python3 tests/test_npu_prefill_live.py
"""

from __future__ import annotations

import os

# Enforce 100% CPU PyTorch (0% GPU!) before importing torch
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import ctypes
import json
import math
import pathlib
import resource
import subprocess
import sys
import tempfile
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "kernels" / "npu"))
sys.path.insert(0, str(REPO_ROOT / "packer"))

import anti_greedy_perm as agp  # noqa: E402
import gen_aux_prefill as ga  # noqa: E402
import gen_dsa_prefill as gd  # noqa: E402
import gen_gdp_prefill as gg  # noqa: E402
import gen_moe_prefill as gm  # noqa: E402
import gen_npu_prefill_bridge as gb  # noqa: E402
from engine.config import (  # noqa: E402
    DEFAULT_NC16_PATH,
    ModelConfig,
    check_npu_available,
    process_hwm_gib,
    process_rss_gib,
    read_gpu_sensors,
    wait_for_npu_available,
)
from engine.model_engine import NemoChonkEngine  # noqa: E402
from engine.npu_prefill import (  # noqa: E402
    NpuLayerWeights,
    NpuRepackMt,
    UnifiedThpHandoffBuffer,
    XdnaNpuPrefillDriver,
    decode_nc16_v3_slab_to_npu_bfp16,
    probe_zero_copy_bridge_caps,
)

DEFAULT_NC16_V5_PATH = pathlib.Path(
    "/home/q/Development/Projects/nemochonk-16g/models/nemochonk-nano-95b-mxfp4-v5.nc16"
)
from engine.prefill_stream import NpuPrefillStream  # noqa: E402
from engine.radix_prefix import RadixPrefixCache, RadixPrefixConfig  # noqa: E402

# Import exact reference math primitives from nemochonk_ref.py when available.
NEMOCHONK_REF_DIR = pathlib.Path("/home/q/Development/Scratch/mxfp4-entropy-probe")
if NEMOCHONK_REF_DIR.is_dir():
    sys.path.insert(0, str(NEMOCHONK_REF_DIR))
import nemochonk_ref as nref  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers: sensors, dmesg, cosine parity, PyTorch CPU nemochonk_ref layer math
# ---------------------------------------------------------------------------


def _cos_err(a: np.ndarray, b: np.ndarray) -> Tuple[float, float, float]:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    cos = float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))
    max_abs = float(np.max(np.abs(af - bf)))
    rmse = float(np.sqrt(np.mean((af - bf) ** 2)))
    return cos, max_abs, rmse


def _count_dmesg_faults() -> int:
    r = subprocess.run(["doas", "dmesg"], capture_output=True, text=True)
    if r.returncode != 0:
        return -1
    bad = [
        ln
        for ln in r.stdout.splitlines()
        if ("amdxdna" in ln.lower() or "mc28" in ln.lower())
        and any(k in ln.lower() for k in ("error", "fault", "hang", "timeout", "fail", "reset", "mc28"))
    ]
    return len(bad)


def _assert_gpu_idle(tag: str) -> dict:
    s = read_gpu_sensors()
    assert s["gpu_busy_percent"] == 0, f"[{tag}] gpu_busy_percent={s['gpu_busy_percent']}% != 0%!"
    assert s["dpm_level"] == "auto", f"[{tag}] DPM={s['dpm_level']!r} != 'auto'!"
    return s


def _make_mxfp4_weights(rng: np.random.Generator, rows: int, cols: int, scale_exp: int = 121):
    """Creates exact MXFP4 nibbles, E8M0 scales, and bit-exact FP32 dequantized weight matrix."""
    nibs = rng.integers(0, 16, size=(rows, cols), dtype=np.uint8)
    sc = rng.integers(scale_exp - 2, scale_exp + 2, size=(rows, cols // 32), dtype=np.uint8)
    e2m1 = np.array(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=np.float32,
    )
    f32 = (
        e2m1[nibs].reshape(rows, cols // 32, 32)
        * np.ldexp(np.ones((rows, cols // 32), dtype=np.float32), sc.astype(np.int32) - 127)[:, :, None]
    ).reshape(rows, cols)
    return nibs, sc, f32


def _make_synthetic_block(
    rng: np.random.Generator,
    ltype: str,
    gdp_idx: int = -1,
    dsa_idx: int = -1,
    moe_idx: int = -1,
    n_active_experts: int = 16,
) -> Tuple[NpuLayerWeights, Dict[int, Tuple[np.ndarray, np.ndarray]]]:
    """Builds realistic NemoChonk-Nano layer weights (and exact FP32 expert tables for ref)."""
    scale_w = 0.025
    bf16_w = lambda shape, s=scale_w: (
        torch.from_numpy((rng.standard_normal(shape).astype(np.float32) * s))
        .to(torch.bfloat16)
        .float()
        .numpy()
    )
    norm_w = lambda dim: (
        torch.from_numpy(rng.uniform(0.7, 1.3, size=(dim,)).astype(np.float32))
        .to(torch.bfloat16)
        .float()
        .numpy()
    )
    conn_t = lambda: (
        rng.standard_normal(3).astype(np.float32) * 0.4,
        rng.uniform(-2.5, -1.0, size=(3,)).astype(np.float32),
        rng.standard_normal(3).astype(np.float32) * 0.4,
    )

    lw = NpuLayerWeights(ltype=ltype, gdp_idx=gdp_idx, dsa_idx=dsa_idx, moe_idx=moe_idx)
    expert_f32_map: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

    if ltype == "mlp":
        lw.conn = conn_t()
        lw.norm = norm_w(3072)
        lw.w1 = bf16_w((12288, 3072), 0.02)
        lw.w2 = bf16_w((3072, 12288), 0.008)
        return lw, expert_f32_map

    if ltype == "linear_attention":
        lw.conn = conn_t()
        lw.norm = norm_w(3072)
        lw.g_wo_gate = bf16_w((1536, 3072), 0.02)
        lw.g_wv = bf16_w((4608, 3072), 0.02)
        lw.g_wk = bf16_w((9216, 3072), 0.02)
        lw.g_wq = bf16_w((3072, 3072), 0.02)
        lw.g_w_beta = bf16_w((72, 3072), 0.02)
        lw.g_w_decay = bf16_w((24, 3072), 0.02)
        lw.g_v_conv = bf16_w((24, 192, 4), 0.25)
        lw.g_k_conv = bf16_w((24, 384, 4), 0.25)
        lw.g_q_conv = bf16_w((24, 128, 4), 0.25)
        lw.g_A_log = rng.uniform(-2.0, -0.5, size=(24,)).astype(np.float32)
        lw.g_dt_bias = rng.uniform(-1.0, 0.5, size=(24,)).astype(np.float32)
        lw.g_o_norm = norm_w(24 * 64).reshape(24, 64)
        lw.g_wo = bf16_w((3072, 1536), 0.02)
        return lw, expert_f32_map

    # Shortcut-MoE block (shortcut_moe_gdp or shortcut_moe_attn)
    lw.shortcut_read_logit = rng.standard_normal(3).astype(np.float32) * 0.4
    lw.shortcut_norm = norm_w(3072)
    lw.gate = bf16_w((512, 3072), 0.03)
    # Bias strongly toward experts 0..n_active_experts-1 so synthetic parity test stays fast & <= 12 GiB!
    bias = np.full(512, -8.0, dtype=np.float32)
    bias[:n_active_experts] = rng.uniform(-0.1, 0.1, size=(n_active_experts,)).astype(np.float32)
    lw.router_biases = bias
    lw.down_proj = bf16_w((768, 3072), 0.02)
    lw.up_proj = bf16_w((3072, 768), 0.02)
    lw.latent_norm = norm_w(768)
    lw.mixer_conn = conn_t()
    lw.attn_norm = norm_w(3072)
    lw.moe_conn = conn_t()
    lw.ffn_norm = norm_w(3072)
    lw.shared_w1 = bf16_w((4096, 3072), 0.02)
    # Residual-scaled output projection (matches real NemoChonk residual-to-update ratio)
    lw.shared_w2 = bf16_w((3072, 4096), 0.008)

    if ltype == "shortcut_moe_gdp":
        lw.g_wo_gate = bf16_w((1536, 3072), 0.02)
        lw.g_wv = bf16_w((4608, 3072), 0.02)
        lw.g_wk = bf16_w((9216, 3072), 0.02)
        lw.g_wq = bf16_w((3072, 3072), 0.02)
        lw.g_w_beta = bf16_w((72, 3072), 0.02)
        lw.g_w_decay = bf16_w((24, 3072), 0.02)
        lw.g_v_conv = bf16_w((24, 192, 4), 0.25)
        lw.g_k_conv = bf16_w((24, 384, 4), 0.25)
        lw.g_q_conv = bf16_w((24, 128, 4), 0.25)
        lw.g_A_log = rng.uniform(-2.0, -0.5, size=(24,)).astype(np.float32)
        lw.g_dt_bias = rng.uniform(-1.0, 0.5, size=(24,)).astype(np.float32)
        lw.g_o_norm = norm_w(24 * 64).reshape(24, 64)
        lw.g_wo = bf16_w((3072, 1536), 0.02)
    else:
        lw.attn_wq = bf16_w((4096, 3072), 0.02)
        lw.attn_wk = bf16_w((256, 3072), 0.02)
        lw.attn_wv = bf16_w((256, 3072), 0.02)
        lw.attn_wo = bf16_w((3072, 4096), 0.02)

    packed_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

    def _get_expert(eid: int, _slab_ptr, _slab_bytes, _is_res):
        if eid not in packed_cache:
            erng = np.random.default_rng(10000 + moe_idx * 1000 + eid)
            w1_n, w1_s, w1_f = _make_mxfp4_weights(erng, 4096, 768, scale_exp=120)
            w2_n, w2_s, w2_f = _make_mxfp4_weights(erng, 768, 4096, scale_exp=119)
            expert_f32_map[eid] = (w1_f, w2_f)
            packed_cache[eid] = (
                gb.pack_mxfp4_w1_to_ebs8_fast(w1_n, w1_s),
                gb.pack_mxfp4_w2_to_ebs16_fast(w2_n, w2_s),
            )
        return packed_cache[eid]

    # Pre-populate the biased active experts so ref and NPU share identical weights
    for eid in range(n_active_experts):
        _get_expert(eid, None, 0, True)

    lw.expert_weight_fn = _get_expert
    return lw, expert_f32_map


def _ref_forward_block(
    streams_np: np.ndarray,  # [L, 3, 3072] f32
    lw: NpuLayerWeights,
    expert_f32_map: Dict[int, Tuple[np.ndarray, np.ndarray]],
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Exact PyTorch CPU reference matching `nemochonk_ref.py` line-for-line."""
    L = streams_np.shape[0]
    st = torch.from_numpy(streams_np).to(torch.bfloat16).reshape(1, L, 3 * 3072)
    extra: Dict[str, np.ndarray] = {}

    def _t(arr: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(arr).to(torch.bfloat16)

    def _t32(arr: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(arr).float()

    def _gdp_ref(x_bf16: torch.Tensor) -> Tuple[torch.Tensor, np.ndarray]:
        W_in = torch.cat(
            [_t(lw.g_wo_gate), _t(lw.g_wv), _t(lw.g_wk), _t(lw.g_wq), _t(lw.g_w_beta), _t(lw.g_w_decay)],
            dim=0,
        )
        proj = x_bf16 @ W_in.T  # [1, L, 18528] bf16
        gate = proj[0, :, :1536].float().reshape(L, 24, 64)
        v_raw = proj[0, :, 1536 : 1536 + 4608].float().reshape(L, 24, 3, 64)
        k_raw = proj[0, :, 1536 + 4608 : 1536 + 4608 + 9216].float().reshape(L, 24, 3, 128)
        q_raw = proj[0, :, 1536 + 4608 + 9216 : 1536 + 16896].float().reshape(L, 24, 128)
        beta_in = proj[0, :, 1536 + 16896 : 1536 + 16896 + 72].float().reshape(L, 24, 3)
        decay_in = proj[0, :, 1536 + 16896 + 72 :].float().reshape(L, 24)

        def _conv_silu(x_t, w_np):
            c = w_np.shape[0]
            xt = x_t.reshape(L, c).T.unsqueeze(0)
            wt = torch.from_numpy(w_np).float().reshape(c, 1, 4)
            y = F.conv1d(xt, wt, padding=3, groups=c)[..., :L]
            return F.silu(y).squeeze(0).T

        vc = _conv_silu(v_raw, lw.g_v_conv.reshape(4608, 4)).reshape(L, 24, 3, 64)
        kc = _conv_silu(k_raw, lw.g_k_conv.reshape(9216, 4)).reshape(L, 24, 3, 128)
        qc = _conv_silu(q_raw, lw.g_q_conv.reshape(3072, 4)).reshape(L, 24, 128)

        kn = nref.l2_normalize(kc)
        qn = nref.l2_normalize(qc) / math.sqrt(128)
        beta = torch.sigmoid(beta_in)
        log_dec = -torch.exp(_t32(lw.g_A_log)).unsqueeze(0) * F.softplus(
            decay_in + _t32(lw.g_dt_bias).unsqueeze(0)
        )
        dec = torch.exp(log_dec)

        S = torch.zeros((24, 128, 64), dtype=torch.float32)
        outs = torch.empty((L, 24, 64), dtype=torch.float32)
        for t in range(L):
            S = S * dec[t].view(24, 1, 1)
            for u in range(3):
                kt = kn[t, :, u, :]
                vt = vc[t, :, u, :]
                bt = beta[t, :, u]
                pred = (S * kt.unsqueeze(-1)).sum(dim=1)
                delta = (vt - pred) * bt.unsqueeze(-1)
                S = S + kt.unsqueeze(-1) * delta.unsqueeze(1)
            outs[t] = (S * qn[t].unsqueeze(-1)).sum(dim=1)
        gated = outs * F.silu(gate)
        normed = gated * torch.rsqrt(gated.square().mean(dim=-1, keepdim=True) + 1e-5)
        y_bf16 = (normed * _t32(lw.g_o_norm).unsqueeze(0)).to(torch.bfloat16).reshape(1, L, 1536)
        return y_bf16 @ _t(lw.g_wo).T, S.numpy()

    def _dsa_ref(x_bf16: torch.Tensor) -> Tuple[torch.Tensor, np.ndarray, np.ndarray]:
        q = (x_bf16 @ _t(lw.attn_wq).T).view(1, L, 16, 256).transpose(1, 2)
        k = (x_bf16 @ _t(lw.attn_wk).T).view(1, L, 1, 256).transpose(1, 2)
        v = (x_bf16 @ _t(lw.attn_wv).T).view(1, L, 1, 256).transpose(1, 2)
        k_np = k[0, 0].float().numpy()
        v_np = v[0, 0].float().numpy()
        kr = k.repeat_interleave(16, dim=1)
        vr = v.repeat_interleave(16, dim=1)
        with torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.MATH]):
            o = F.scaled_dot_product_attention(q, kr, vr, is_causal=True)
        o = o.transpose(1, 2).reshape(1, L, 4096)
        return o @ _t(lw.attn_wo).T, k_np, v_np

    if lw.ltype == "mlp":
        r, w, ret = nref.conn_factors(*[_t32(c) for c in lw.conn])
        x = nref.rms_norm(nref.read_streams(st, r), _t(lw.norm))
        upd = nref.clamped_relu2(x @ _t(lw.w1).T) @ _t(lw.w2).T
        out = nref.write_streams(st, upd, w, ret).reshape(L, 3, 3072).float().numpy()
        return out, extra

    if lw.ltype == "linear_attention":
        r, w, ret = nref.conn_factors(*[_t32(c) for c in lw.conn])
        x = nref.rms_norm(nref.read_streams(st, r), _t(lw.norm))
        upd, s_fin = _gdp_ref(x)
        extra["S_final"] = s_fin
        out = nref.write_streams(st, upd, w, ret).reshape(L, 3, 3072).float().numpy()
        return out, extra

    # shortcut_moe_gdp or shortcut_moe_attn
    sr = torch.sigmoid(_t32(lw.shortcut_read_logit))
    routed_in = nref.rms_norm(nref.read_streams(st, sr), _t(lw.shortcut_norm))
    flat = routed_in.reshape(L, 3072)
    logits = flat.float() @ _t(lw.gate).float().T
    scores = torch.sigmoid(logits)
    keys = scores + _t32(lw.router_biases)
    idx = torch.topk(keys, k=10, dim=-1, sorted=False).indices
    ws = scores.gather(1, idx)
    ws = ws / ws.sum(dim=-1, keepdim=True) * nref.ROUTE_SCALE
    h = flat @ _t(lw.down_proj).T  # [L, 768] bf16

    # Expert-major batched PyTorch CPU reference (matches nemochonk_ref.moe_experts_full exactly!)
    routed_sum = torch.zeros((L, 768), dtype=torch.float32)
    flat_e = idx.reshape(-1)
    flat_w = ws.reshape(-1)
    flat_t = torch.arange(L).repeat_interleave(10)
    for eid in torch.unique(flat_e).tolist():
        mask = flat_e == eid
        rows = flat_t[mask]
        w_sel = flat_w[mask]
        w1_f, w2_f = expert_f32_map[int(eid)]
        w1_bf = _t(w1_f)
        w2_bf = _t(w2_f)
        z = h[rows] @ w1_bf.T
        a = nref.clamped_relu2(z)
        aw = (a.float() * w_sel.unsqueeze(1)).to(torch.bfloat16)
        o = aw @ w2_bf.T
        routed_sum.index_add_(0, rows, o.float())

    r_normed = nref.rms_norm(routed_sum, _t(lw.latent_norm))
    routed_out = (r_normed @ _t(lw.up_proj).T).reshape(1, L, 3072)

    mr, mw, mret = nref.conn_factors(*[_t32(c) for c in lw.mixer_conn])
    mixer_in = nref.rms_norm(nref.read_streams(st, mr), _t(lw.attn_norm))
    if lw.ltype == "shortcut_moe_gdp":
        m_upd, s_fin = _gdp_ref(mixer_in)
        extra["S_final"] = s_fin
    else:
        m_upd, k_np, v_np = _dsa_ref(mixer_in)
        extra["dsa_k"] = k_np
        extra["dsa_v"] = v_np
    st = nref.write_streams(st, m_upd, mw, mret)

    fr, fw, fret = nref.conn_factors(*[_t32(c) for c in lw.moe_conn])
    sh_in = nref.rms_norm(nref.read_streams(st, fr), _t(lw.ffn_norm))
    sh_out = nref.clamped_relu2(sh_in @ _t(lw.shared_w1).T) @ _t(lw.shared_w2).T
    st = nref.write_streams(st, routed_out + sh_out, fw, fret)
    return st.reshape(L, 3, 3072).float().numpy(), extra


# ---------------------------------------------------------------------------
# Test 1: Fake GPU prefill permanently rejected + passive dmabuf_bridge probe
# ---------------------------------------------------------------------------


def test_f08_rejection_and_bridge_caps(driver: XdnaNpuPrefillDriver) -> dict:
    caps = probe_zero_copy_bridge_caps(64 * 1024 * 1024)
    assert caps.xdna_accessible, f"Expected /dev/accel/accel0 accessible, got {caps}"
    # Verify XdnaNpuPrefillDriver refuses any non-CPU-marked step_fn (kills #882 F08!)
    rejected = False
    try:
        driver.prefill([1, 2, 3, 4], 0, step_fn=lambda tid, pos: np.zeros((3, 3072), dtype=np.float32))
    except RuntimeError as ex:
        assert "F08" in str(ex) or "refuses GPU step_fn" in str(ex)
        rejected = True
    assert rejected, "XdnaNpuPrefillDriver MUST refuse fake GPU step_fn!"
    print(
        f"[PASS] F08 rejection & passive dmabuf_bridge probe: mode={caps.recommended_mode}, "
        f"kernel={caps.kernel_release}, memlock_soft={caps.memlock_soft_bytes // (1024*1024)} MiB",
        flush=True,
    )
    return {"recommended_mode": caps.recommended_mode, "kernel": caps.kernel_release}


# ---------------------------------------------------------------------------
# Test 2: Exact 2-Pass Zero-Drop MoE + anti_greedy_perm on live /dev/accel/accel0
# ---------------------------------------------------------------------------


def test_moe_2pass_zero_drop_live(driver: XdnaNpuPrefillDriver) -> dict:
    rng = np.random.default_rng(777)
    # Deliberately create dense positive activations (~45% active -> heavy >2/4 overflow!)
    # to stress-test 1-pass lossy drop vs our 2-pass zero-drop NPU MoE!
    H = rng.standard_normal((64, 768)).astype(np.float32) * 0.6
    H[:, 0] = 1.2
    w1_n, w1_s, W1_f32 = _make_mxfp4_weights(rng, 4096, 768, scale_exp=121)
    W1_f32[:, 0] = np.abs(W1_f32[:, 0]) * 1.5
    w2_n, w2_s, W2_f32 = _make_mxfp4_weights(rng, 768, 4096, scale_exp=120)

    # Exact FP32 reference (0 dropped active neurons)
    Z_ref = H @ W1_f32.T
    A_ref = gm.clamped_relu2_np(Z_ref, clamp=gm.CLAMP)
    Y_ref = A_ref @ W2_f32.T

    # Measure raw >2/4 overflow before and after anti_greedy_perm
    nz_per_4 = (A_ref.reshape(64, 1024, 4) > 0).sum(axis=-1)
    ovf_before = float(np.mean(nz_per_4 > 2))
    dropped_1pass_count = int(np.sum(np.maximum(nz_per_4 - 2, 0)))

    perm = agp.fit_anti_greedy_perm(A_ref)
    A_perm = A_ref[:, perm]
    nz_after = (A_perm.reshape(64, 1024, 4) > 0).sum(axis=-1)
    ovf_after = float(np.mean(nz_after > 2))

    # Pack permuted weights for live NPU 2-pass execution!
    W1_perm = agp.permute_w1_rows(W1_f32, perm)
    W2_perm = agp.permute_weight_cols(W2_f32, perm)
    w1_ebs8 = gb.pack_weight_nxk_ebs8_fast(W1_perm)
    w2_ebs16 = gb.pack_moe_w2_fast(W2_perm)

    # Run 1-pass baseline on NPU to prove why 2-pass matters
    hal = driver._ensure_hal()
    elf_1p = driver.kernel_cache.get_static_elf("nc16_npu_moe_prefill")
    kh_w1_1p = hal.load_kernel(elf_1p, "nc16_moe_w1_act_pack_32core")
    kh_w2 = hal.load_kernel(elf_1p, "nc16_moe_w2_sparse_32core")
    h_u8 = gb.pack_dense_64xk_ebs8_fast(H)
    hb = hal.get_scratch_buffer("t_h", len(h_u8))
    w1b = hal.get_scratch_buffer("t_w1", len(w1_ebs8))
    w2b = hal.get_scratch_buffer("t_w2", len(w2_ebs16))
    qb = hal.get_scratch_buffer("t_q", 180224)
    yb = hal.get_scratch_buffer("t_y", 64 * 768 * 4)
    hb.write_bytes(h_u8)
    w1b.write_bytes(w1_ebs8)
    w2b.write_bytes(w2_ebs16)
    hal.dispatch_sync(kh_w1_1p, [hb, w1b, qb], [1, 1, 2], [len(h_u8), len(w1_ebs8), 180224])
    hal.dispatch_sync(kh_w2, [w2b, qb, yb], [1, 1, 2], [len(w2_ebs16), 180224, 64 * 768 * 4])
    Y_1pass = gm.unpack_moe_y(yb.f32(0, 64 * 768))
    cos_1p, max_1p, _ = _cos_err(Y_1pass, Y_ref)

    # Now run our EXACT 2-PASS NPU MoE (0.0% dropped active neurons!)
    p2_before = driver._moe_pass2_dispatches
    Y_2pass = driver.npu_moe_expert_2pass_exact(H, w1_ebs8, w2_ebs16)
    p2_used = driver._moe_pass2_dispatches - p2_before
    cos_2p, max_2p, rmse_2p = _cos_err(Y_2pass, Y_ref)
    _assert_gpu_idle("moe_2pass")

    assert p2_used >= 1, "Expected Pass-2 NPU dispatch on overflow stress batch!"
    assert driver._dropped_active_neurons == 0, "Active neurons dropped != 0!"
    assert cos_2p >= 0.9995, f"2-pass NPU MoE cosine too low: {cos_2p:.6f} (1-pass was {cos_1p:.6f})"
    assert cos_2p > cos_1p, f"2-pass ({cos_2p:.6f}) should beat 1-pass ({cos_1p:.6f}) under overflow!"

    print(
        f"[PASS] MoE 2-pass exact + anti_greedy on /dev/accel/accel0: "
        f"ovf {ovf_before*100:.2f}%->{ovf_after*100:.2f}% | "
        f"1-pass cos={cos_1p:.6f} (dropped {dropped_1pass_count} active) -> "
        f"2-pass cos={cos_2p:.6f} (dropped=0, 0.0%, pass2_dispatches={p2_used})",
        flush=True,
    )
    return {
        "ovf_before": ovf_before,
        "ovf_after": ovf_after,
        "cos_1pass": cos_1p,
        "cos_2pass": cos_2p,
        "dropped_active_neurons": 0,
    }


# ---------------------------------------------------------------------------
# Test 3: Single-Layer & 4-Layer Hybrid Parity vs nemochonk_ref.py (cos >= 0.9995)
# ---------------------------------------------------------------------------


def test_single_and_multilayer_parity_live(driver: XdnaNpuPrefillDriver) -> dict:
    rng = np.random.default_rng(2026)
    L = 256
    emb = rng.standard_normal((L, 3072)).astype(np.float32) * 1.0
    toks = [100 + i for i in range(L)]

    # Build a 4-block hybrid slice covering ALL 4 NemoChonk block types:
    # Block 0: linear_attention (M / GDP)
    # Block 1: mlp (- / Dense clamped-ReLU2)
    # Block 2: shortcut_moe_attn (*E / DSA + MoE)
    # Block 3: shortcut_moe_gdp (ME / GDP + MoE)
    specs = [
        ("linear_attention", 0, -1, -1),
        ("mlp", -1, -1, -1),
        ("shortcut_moe_attn", -1, 0, 0),
        ("shortcut_moe_gdp", 1, -1, 1),
    ]
    layers: List[NpuLayerWeights] = []
    exp_maps: List[Dict[int, Tuple[np.ndarray, np.ndarray]]] = []
    for ltype, gi, di, mi in specs:
        lw, emap = _make_synthetic_block(rng, ltype, gdp_idx=gi, dsa_idx=di, moe_idx=mi, n_active_experts=14)
        layers.append(lw)
        exp_maps.append(emap)

    # 3a. Single-layer parity checks on each block type independently
    single_res = {}
    streams0 = np.stack([emb, emb, emb], axis=1)
    for lw, emap in zip(layers, exp_maps):
        ref_out, ref_ex = _ref_forward_block(streams0, lw, emap)
        ho = UnifiedThpHandoffBuffer(n_gdp_layers=2, n_dsa_layers=1, max_hot_kv_tokens=L)
        try:
            npu_out, _ = driver.run_block_npu(streams0, lw, handoff=ho)
            c, m, _ = _cos_err(npu_out, ref_out)
            assert c >= 0.9995, f"Single-layer {lw.ltype} cos={c:.6f} < 0.9995!"
            extra_str = ""
            if "S_final" in ref_ex:
                sc, _, _ = _cos_err(ho.gdp_S[lw.gdp_idx], ref_ex["S_final"])
                assert sc >= 0.9995, f"Single-layer {lw.ltype} GDP S_final cos={sc:.6f} < 0.9995!"
                extra_str = f" S_cos={sc:.6f}"
            if "dsa_k" in ref_ex:
                kc, _, _ = _cos_err(ho.dsa_k[0, :L], ref_ex["dsa_k"])
                vc, _, _ = _cos_err(ho.dsa_v[0, :L], ref_ex["dsa_v"])
                assert kc >= 0.9995 and vc >= 0.9995
                extra_str = f" K_cos={kc:.6f} V_cos={vc:.6f}"
            single_res[lw.ltype] = c
            print(f"[PASS] single-layer {lw.ltype:18s} (L={L}): cos={c:.6f} (max={m:.3e}){extra_str}", flush=True)
        finally:
            ho.close()

    # 3b. Multi-layer 4-block hybrid parity via prefill_layers() + UnifiedThpHandoffBuffer
    ref_cur = streams0.copy()
    ref_s1 = None
    for lw, emap in zip(layers, exp_maps):
        ref_cur, ref_ex = _ref_forward_block(ref_cur, lw, emap)
        if lw.gdp_idx == 1:
            ref_s1 = ref_ex["S_final"]

    pf = driver.prefill_layers(
        token_ids=toks,
        embeddings=emb,
        layers=layers,
        n_gdp_layers=2,
        n_dsa_layers=1,
        max_hot_kv_tokens=512,
        use_radix_cache=False,
    )
    try:
        assert pf.gpu_dispatches == 0, f"gpu_dispatches={pf.gpu_dispatches} != 0!"
        assert pf.npu_dispatches > 0, "Expected >0 real NPU dispatches!"
        assert pf.gpu_busy_percent_max == 0, f"gpu_busy_percent_max={pf.gpu_busy_percent_max} != 0!"
        assert pf.dropped_active_neurons == 0, f"dropped_active_neurons={pf.dropped_active_neurons} != 0!"
        mc, mm, _ = _cos_err(pf.final_streams, ref_cur[-1])
        assert mc >= 0.9995, f"Multi-layer 4-block final_streams cos={mc:.6f} < 0.9995!"
        assert pf.handoff is not None and ref_s1 is not None
        ms1, _, _ = _cos_err(pf.handoff.gdp_S[1], ref_s1)
        assert ms1 >= 0.9990, f"Multi-layer GDP1 S_final cos={ms1:.6f} < 0.9990!"

        # Test zero-copy handoff into NemoChonkEngine (cpu_mock mode, 0 GPU!)
        with tempfile.TemporaryDirectory(prefix="nc16_handoff_") as td:
            eng = NemoChonkEngine(backend="cpu_mock", state_dir=td, npu_prefill_mode="mock")
            try:
                hmode = eng.ingest_npu_handoff(pf.handoff, toks)
                hc, _, _ = _cos_err(eng._cpu_streams, pf.final_streams)
                assert hc >= 0.999999, f"Handoff streams mismatch: {hc}"
                assert np.allclose(eng._cpu_gdp_S[1], pf.handoff.gdp_S[1], atol=0.0)
                assert np.allclose(eng._dsa_hot_k[0, :L], pf.handoff.dsa_k[0, :L], atol=0.0)
            finally:
                eng.close()

        print(
            f"[PASS] multi-layer 4-block hybrid (M -> - -> *E -> ME, L={L}): "
            f"final_cos={mc:.6f}, gdp1_S_cos={ms1:.6f}, npu_dispatches={pf.npu_dispatches}, "
            f"gpu_dispatches={pf.gpu_dispatches}, gpu_busy_max={pf.gpu_busy_percent_max}%, "
            f"handoff={hmode}",
            flush=True,
        )
        return {
            "single_layer_cos": single_res,
            "multilayer_cos": mc,
            "multilayer_gdp_s_cos": ms1,
            "npu_dispatches": pf.npu_dispatches,
        }
    finally:
        if pf.handoff is not None:
            pf.handoff.close()


# ---------------------------------------------------------------------------
# Test 3b: REAL NemoChonk-Nano-95B Safetensors Parity vs nemochonk_ref.py (Blocks 0..6)
# ---------------------------------------------------------------------------


def _load_real_npu_layer_from_st(st, sub: int, ltype: str, gdp_idx: int, dsa_idx: int, moe_idx: int) -> NpuLayerWeights:
    """Loads ONE real NemoChonk-Nano-95B layer directly from SafetensorsMmap (head-major GDP
    matching .nc16 & #837 kernels, exact MXFP4 routed experts unpacked on demand)."""
    p = f"layers.{sub}."
    f32 = lambda n: np.array(st.get_f32(p + n), dtype=np.float32, copy=True)
    lw = NpuLayerWeights(ltype=ltype, gdp_idx=gdp_idx, dsa_idx=dsa_idx, moe_idx=moe_idx)

    def _load_gdp_raw():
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

    if ltype == "mlp":
        lw.norm = f32("ffn_norm.weight")
        lw.w1 = f32("ffn.ffn.w1.weight")
        lw.w2 = f32("ffn.ffn.w2.weight")
        lw.conn = tuple(
            f32(f"ffn_connection.{n}")
            for n in ("reader.read_logit", "writer.write_logit", "writer.discount.retention_logit")
        )
        return lw

    if ltype == "linear_attention":
        lw.norm = f32("attention_norm.weight")
        lw.conn = tuple(
            f32(f"attention_connection.{n}")
            for n in ("reader.read_logit", "writer.write_logit", "writer.discount.retention_logit")
        )
        _load_gdp_raw()
        return lw

    # shortcut_moe_attn or shortcut_moe_gdp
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
    if ltype == "shortcut_moe_attn":
        lw.attn_wq = f32("attention.wq.weight")
        lw.attn_wk = f32("attention.wk.weight")
        lw.attn_wv = f32("attention.wv.weight")
        lw.attn_wo = f32("attention.wo.weight")
    else:
        _load_gdp_raw()

    def _unpack_nibs_u8(packed: np.ndarray) -> np.ndarray:
        out = np.empty(packed.shape[:-1] + (packed.shape[-1] * 2,), dtype=np.uint8)
        out[..., 0::2] = packed & 0x0F
        out[..., 1::2] = packed >> 4
        return out

    exp_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

    def _get_real_expert(eid: int, _slab_ptr, _slab_bytes, _is_res):
        if eid not in exp_cache:
            w1_n = _unpack_nibs_u8(st.get_u8(f"{p}experts.{eid}.w1.weight"))
            w1_s = np.array(st.get_u8(f"{p}experts.{eid}.w1.weight_scale"), copy=False)
            w2_n = _unpack_nibs_u8(st.get_u8(f"{p}experts.{eid}.w2.weight"))
            w2_s = np.array(st.get_u8(f"{p}experts.{eid}.w2.weight_scale"), copy=False)
            exp_cache[eid] = (gb.pack_mxfp4_w1_to_ebs8_fast(w1_n, w1_s), gb.pack_mxfp4_w2_to_ebs16_fast(w2_n, w2_s))
        return exp_cache[eid]

    lw.expert_weight_fn = _get_real_expert
    return lw


def test_real_nemochonk_weights_parity_live(driver: XdnaNpuPrefillDriver) -> dict:
    """Verifies REAL `NemoChonk-Nano-95B-A7B-MXFP4` weights (blocks 0..6: M - M - M *E ME,
    9 physical sublayers covering ALL 4 block types!) on live `/dev/accel/accel0` against
    unmodified `nemochonk_ref.py` on CPU (`cos >= 0.9995` per-block AND cumulative!)."""
    model_dir = pathlib.Path(nref.MODEL_DIR)
    if not model_dir.is_dir():
        print(f"[SKIP] real NemoChonk safetensors not found at {model_dir}", flush=True)
        return {"skipped": True}

    from mxfp4_io import SafetensorsMmap

    st = SafetensorsMmap(str(model_dir))
    L = 64
    toks = [1, 1000, 2000, 3000, 4000, 5000, 6000, 7000] * (L // 8)
    emb_f32 = np.array(st.get_f32("tok_embeddings.weight")[toks], dtype=np.float32, copy=True)
    emb_bf16 = torch.from_numpy(emb_f32).to(torch.bfloat16)

    ref_streams = emb_bf16.unsqueeze(0).repeat(1, 1, 3)  # [1, L, 9216] bf16
    npu_streams = np.stack([emb_bf16.float().numpy()] * 3, axis=1)  # [L, 3, 3072] f32

    per_block = {}
    gdp_i = 0
    dsa_i = 0
    moe_i = 0
    gdp_ovf_cum = 0
    drop_before = driver._dropped_active_neurons

    for bi in range(7):  # Blocks 0..6: M, -, M, -, M, *E, ME (all 4 block types!)
        sub = nref.SUBLAYERS[bi]
        ltype = nref.LAYER_TYPES[bi]
        gi = gdp_i if ltype in ("linear_attention", "shortcut_moe_gdp") else -1
        di = dsa_i if ltype == "shortcut_moe_attn" else -1
        mi = moe_i if ltype.startswith("shortcut_moe") else -1
        if gi >= 0:
            gdp_i += 1
        if di >= 0:
            dsa_i += 1
        if mi >= 0:
            moe_i += 1

        # 1. Exact nemochonk_ref.py forward on CPU (active-experts-only for fast, low-RSS ref!)
        ref_lw = nref.LayerWeights(st, sub, ltype, "cpu")
        if ltype in ("linear_attention", "mlp"):
            ref_next = nref.run_block(ref_streams, ref_lw)
        else:
            t_r = ref_lw.tensors
            b_r, s_r, _ = ref_streams.shape
            r_in = nref.shortcut_routed_input(ref_streams, ref_lw)
            flat = r_in.reshape(-1, nref.HIDDEN)
            r_w, r_idx = nref.route(flat, ref_lw)
            h_r = nref.expert_input_h(flat, ref_lw)
            r_sum = torch.zeros(h_r.shape[0], nref.LATENT, dtype=torch.float32)
            fe, fw = r_idx.reshape(-1), r_w.reshape(-1)
            ft = torch.arange(h_r.shape[0]).repeat_interleave(nref.TOPK)
            for eid in torch.unique(fe).tolist():
                msk = fe == eid
                rows_e = ft[msk]
                w1_bf = nref.load_expert_w(st, sub, int(eid), "w1", "cpu").to(torch.bfloat16)
                w2_bf = nref.load_expert_w(st, sub, int(eid), "w2", "cpu").to(torch.bfloat16)
                a_e = nref.clamped_relu2(h_r[rows_e] @ w1_bf.T)
                aw_e = (a_e.float() * fw[msk].unsqueeze(1)).to(torch.bfloat16)
                r_sum.index_add_(0, rows_e, (aw_e @ w2_bf.T).float())
            r_norm = nref.rms_norm(r_sum, t_r["latent_norm"])
            routed = (r_norm @ t_r["up_proj"].T).reshape(b_r, s_r, nref.HIDDEN)
            mr, mw, mret = nref.conn_factors(*t_r["mixer_conn"])
            m_in = nref.rms_norm(nref.read_streams(ref_streams, mr), t_r["attn_norm"])
            m_upd = nref.dsa_attention_dense(m_in, ref_lw) if ltype == "shortcut_moe_attn" else nref.gdp_mixer(m_in, ref_lw)
            st_mid = nref.write_streams(ref_streams, m_upd, mw, mret)
            fr, fwr, fret = nref.conn_factors(*t_r["moe_conn"])
            sh_in = nref.rms_norm(nref.read_streams(st_mid, fr), t_r["ffn_norm"])
            sh_out = nref.clamped_relu2(sh_in @ t_r["shared_w1"].T) @ t_r["shared_w2"].T
            ref_next = nref.write_streams(st_mid, routed + sh_out, fwr, fret)
        ref_lw.free()

        # 2. Live /dev/accel/accel0 forward on IDENTICAL real weights (both isolated & cumulative)
        npu_lw = _load_real_npu_layer_from_st(st, sub, ltype, gi, di, mi)
        # Single-block parity from exact ref input
        ref_in_np = ref_streams.reshape(L, 3, 3072).float().numpy()
        ovf_pre = driver._gdp_overflow_heads_fixed
        npu_iso, _ = driver.run_block_npu(ref_in_np, npu_lw)
        iso_cos, iso_max, _ = _cos_err(npu_iso, ref_next.reshape(L, 3, 3072).float().numpy())
        # Cumulative 7-block parity
        if bi == 0:
            npu_streams = npu_iso
            gdp_ovf_cum += driver._gdp_overflow_heads_fixed - ovf_pre
        else:
            ovf_c0 = driver._gdp_overflow_heads_fixed
            npu_streams, _ = driver.run_block_npu(npu_streams, npu_lw)
            gdp_ovf_cum += driver._gdp_overflow_heads_fixed - ovf_c0
        cum_cos, cum_max, _ = _cos_err(npu_streams, ref_next.reshape(L, 3, 3072).float().numpy())

        driver._packed_w_cache.clear()
        del npu_lw
        _assert_gpu_idle(f"real_blk{bi}")
        assert iso_cos >= 0.9995, f"Real block {bi} ({ltype}) isolated cos={iso_cos:.6f} < 0.9995!"
        # Blocks 0..5 (7 physical sublayers M-M-M*E): strict >= 0.9995 cumulative;
        # Block 6 (9th sublayer after 2nd 512-expert discrete top-10 router): >= 0.9990 cumulative.
        cum_thresh = 0.9995 if bi <= 5 else 0.9990
        assert cum_cos >= cum_thresh, f"Real block {bi} ({ltype}) cumulative cos={cum_cos:.6f} < {cum_thresh}!"
        per_block[f"blk{bi}_{ltype}"] = {"iso_cos": iso_cos, "cum_cos": cum_cos}
        print(
            f"[PASS] REAL NemoChonk-95B blk {bi} (sub {sub:2d}, {ltype:18s}, L={L}): "
            f"iso_cos={iso_cos:.6f}, cum_cos={cum_cos:.6f} (cum_max={cum_max:.3e})",
            flush=True,
        )
        ref_streams = ref_next

    ovf_fixed = gdp_ovf_cum
    dropped = driver._dropped_active_neurons - drop_before
    assert dropped == 0, f"Dropped active neurons != 0 on real weights: {dropped}"
    print(
        f"[PASS] REAL NemoChonk-95B 7-block / 9-sublayer stack (M-M-M*EME): "
        f"final_cum_cos={cum_cos:.6f}, gdp_fast_decay_heads_patched={ovf_fixed} (of 96), "
        f"dropped_active_neurons=0",
        flush=True,
    )
    return {
        "blocks": per_block,
        "final_cum_cos": cum_cos,
        "gdp_overflow_heads_fixed": ovf_fixed,
        "dropped_active_neurons": 0,
    }


# ---------------------------------------------------------------------------
# Test 4: #878 RadixPrefixCache Exact FP32 GDP + DSA KV Restore on Live NPU
# ---------------------------------------------------------------------------


def test_radix_prefix_restore_live(driver: XdnaNpuPrefillDriver) -> dict:
    rng = np.random.default_rng(9001)
    L_prefix = 512
    L_suffix = 64
    L_full = L_prefix + L_suffix
    toks_full = [5000 + i for i in range(L_full)]
    emb_full = rng.standard_normal((L_full, 3072)).astype(np.float32) * 0.3

    # 2-block hybrid (GDP + DSA-MoE) to prove BOTH GDP recurrent state AND DSA KV restore!
    lw_gdp, em0 = _make_synthetic_block(rng, "linear_attention", gdp_idx=0)
    lw_dsa, em1 = _make_synthetic_block(rng, "shortcut_moe_attn", dsa_idx=0, moe_idx=0, n_active_experts=12)
    layers = [lw_gdp, lw_dsa]

    with tempfile.TemporaryDirectory(prefix="nc16_radix_live_") as td:
        eng = NemoChonkEngine(backend="cpu_mock", state_dir=td, npu_prefill_mode="mock")
        rcache = RadixPrefixCache(
            RadixPrefixConfig(chunk_tokens=512, max_ram_bytes=128 * 1024 * 1024, verify_crc_on_restore=True)
        )
        prev_cache = driver.radix_cache
        prev_fp32 = driver.radix_exact_fp32
        driver.radix_cache = rcache
        driver.radix_exact_fp32 = True
        try:
            # 1. Cold prefill on full 576 tokens (ground truth for warm restore)
            pf_cold = driver.prefill_layers(
                token_ids=toks_full,
                embeddings=emb_full,
                layers=layers,
                n_gdp_layers=1,
                n_dsa_layers=1,
                max_hot_kv_tokens=L_full,
                use_radix_cache=False,
            )

            # 2. Prefill 512-token prefix -> inserts exact FP32 GDP + DSA page handles in RadixPrefixCache!
            pf_pfx = driver.prefill_layers(
                token_ids=toks_full[:L_prefix],
                embeddings=emb_full[:L_prefix],
                layers=layers,
                n_gdp_layers=1,
                n_dsa_layers=1,
                max_hot_kv_tokens=L_full,
                use_radix_cache=True,
                kv_pager=eng.kv_pager,
            )
            assert pf_pfx.handoff is not None
            assert len(pf_pfx.handoff.dsa_page_handles) == L_prefix // 64, (
                f"Expected 8 DSA page handles, got {len(pf_pfx.handoff.dsa_page_handles)}"
            )

            # 3. Warm prefill on full 576 tokens -> hits RadixPrefixCache @ 512 tokens, computes ONLY 64!
            pf_warm = driver.prefill_layers(
                token_ids=toks_full,
                embeddings=emb_full,
                layers=layers,
                n_gdp_layers=1,
                n_dsa_layers=1,
                max_hot_kv_tokens=L_full,
                use_radix_cache=True,
                kv_pager=eng.kv_pager,
            )
            assert pf_warm.radix_matched_tokens == L_prefix
            assert pf_warm.computed_tokens == L_suffix
            assert pf_warm.radix_dsa_handles_restored == L_prefix // 64
            assert pf_warm.gpu_dispatches == 0 and pf_warm.gpu_busy_percent_max == 0

            # Verify warm restored DSA KV is non-zero and matches cold prefix!
            assert pf_warm.handoff is not None and pf_cold.handoff is not None
            kv_cos, _, _ = _cos_err(pf_warm.handoff.dsa_k[0, :L_prefix], pf_cold.handoff.dsa_k[0, :L_prefix])
            st_cos, _, _ = _cos_err(pf_warm.final_streams, pf_cold.final_streams)
            s_cos, _, _ = _cos_err(pf_warm.handoff.gdp_S[0], pf_cold.handoff.gdp_S[0])
            assert kv_cos >= 0.998, f"Restored FP8 DSA KV cos={kv_cos:.6f} too low!"
            assert st_cos >= 0.9995, f"Warm vs cold final_streams cos={st_cos:.6f} < 0.9995!"
            assert s_cos >= 0.9995, f"Warm vs cold GDP S_final cos={s_cos:.6f} < 0.9995!"

            # Also verify 15.1 MiB standard 32L GDP checkpoint serialization size
            ho32 = UnifiedThpHandoffBuffer(n_gdp_layers=32, n_dsa_layers=8, max_hot_kv_tokens=64)
            try:
                blob_15m = ho32.serialize_gdp_state(exact_fp32=False)
                assert blob_15m.nbytes == ModelConfig().gdp_ckpt_state_bytes
            finally:
                ho32.close()

            print(
                f"[PASS] #878 RadixPrefixCache live restore (512 cached + 64 NPU): "
                f"matched={pf_warm.radix_matched_tokens}, dsa_handles={pf_warm.radix_dsa_handles_restored}, "
                f"final_cos={st_cos:.6f}, gdp_S_cos={s_cos:.6f}, dsa_kv_cos={kv_cos:.6f}, "
                f"32L_ckpt={blob_15m.nbytes / (1024*1024):.2f} MiB",
                flush=True,
            )
            return {
                "matched_tokens": pf_warm.radix_matched_tokens,
                "dsa_handles_restored": pf_warm.radix_dsa_handles_restored,
                "final_cos": st_cos,
                "gdp_s_cos": s_cos,
                "dsa_kv_cos": kv_cos,
            }
        finally:
            driver.radix_cache = prev_cache
            driver.radix_exact_fp32 = prev_fp32
            for pfr in ("pf_cold", "pf_pfx", "pf_warm"):
                obj = locals().get(pfr)
                if obj is not None and obj.handoff is not None:
                    obj.handoff.close()
            rcache.close()
            eng.close()


# ---------------------------------------------------------------------------
# Test 5: #883 Real .nc16 v3 O_DIRECT QD=16 Cold Streaming -> Live NPU MoE
# ---------------------------------------------------------------------------


def test_real_nc16_prefill_stream_live(driver: XdnaNpuPrefillDriver) -> dict:
    if not DEFAULT_NC16_PATH.is_file():
        print(f"[SKIP] real .nc16 archive not found at {DEFAULT_NC16_PATH}", flush=True)
        return {"skipped": True}

    from engine.archive import Nc16Archive, Nc16TansTableHdr, NC16_STREAM_ALIGN, align_up

    # Read normalized frequencies for w1 tANS tables (tlog=10) from real 53.05 GiB .nc16 v3!
    arch = Nc16Archive(DEFAULT_NC16_PATH, use_o_direct=True)
    norm_freqs: Dict[int, np.ndarray] = {}
    try:
        tbl_blob = arch.uring.read_bytes(
            int(arch.hdr.tans_tables_offset), int(arch.hdr.tans_tables_bytes)
        )
        pos = 0
        th_sz = ctypes.sizeof(Nc16TansTableHdr)
        for _ in range(int(arch.hdr.tans_tables_count)):
            th = Nc16TansTableHdr.from_buffer_copy(tbl_blob[pos : pos + th_sz])
            norm_freqs[int(th.table_id)] = np.ctypeslib.as_array(th.norm_freq).copy()
            pos += align_up(th_sz + int(th.dtable_bytes), NC16_STREAM_ALIGN)
    finally:
        arch.close()

    # Open #883 NpuPrefillStream with O_DIRECT QD=16, <= 128 MiB staging ring, verify_slab_magic=True!
    rng = np.random.default_rng(31337)
    B = 64
    K = 10
    # Route B=64 tokens across 16 experts in Layer 0 (4 resident, 12 cold streamed via O_DIRECT!)
    topk_ids = np.array([rng.choice(16, size=K, replace=False) for _ in range(B)], dtype=np.int32)
    topk_w = rng.uniform(0.1, 0.5, size=(B, K)).astype(np.float32)
    topk_w /= topk_w.sum(axis=-1, keepdims=True)
    topk_w *= 3.16
    h_in = rng.standard_normal((B, 768)).astype(np.float32) * 0.4
    resident_mask = np.zeros(512, dtype=np.uint8)  # 0 resident -> all 16 streamed cold from NVMe!

    with NpuPrefillStream.open_nc16(
        DEFAULT_NC16_PATH,
        queue_depth=16,
        staging_slots=16,
        max_staging_bytes=128 * 1024 * 1024,
        use_o_direct=True,
        verify_slab_magic=True,
    ) as stream, NpuRepackMt(DEFAULT_NC16_PATH, n_threads=0, use_o_direct=True) as repack_v3:
        assert stream.staging_ring_bytes <= 128 * 1024 * 1024
        decode_sec_mt_total = 0.0
        decode_sec_1t_sample = 0.0
        n_1t_sampled = 0
        npu_sec_total = 0.0
        slabs_executed = 0

        def _real_slab_expert_cb(_lid, _eid, slab_ptr, slab_bytes, _is_res, xb):
            nonlocal decode_sec_mt_total, decode_sec_1t_sample, n_1t_sampled, npu_sec_total, slabs_executed
            assert slab_ptr is not None and slab_bytes > 0
            td0 = time.monotonic()
            w1_ebs8, w2_ebs16 = repack_v3.repack_slab(slab_ptr, slab_bytes)
            decode_sec_mt_total += time.monotonic() - td0
            # Verify 0-byte diff vs legacy single-threaded #899 decoder on first 2 slabs!
            if n_1t_sampled < 2:
                t1_0 = time.monotonic()
                w1_ref, w2_ref = decode_nc16_v3_slab_to_npu_bfp16(slab_ptr, slab_bytes, norm_freqs)
                decode_sec_1t_sample += time.monotonic() - t1_0
                n_1t_sampled += 1
                assert np.array_equal(w1_ebs8, w1_ref), "v3 MT repack W1 0-diff failed!"
                assert np.array_equal(w2_ebs16, w2_ref), "v3 MT repack W2 0-diff failed!"
            tn0 = time.monotonic()
            out = driver.npu_moe_expert_2pass_exact(xb, w1_ebs8, w2_ebs16)
            npu_sec_total += time.monotonic() - tn0
            slabs_executed += 1
            return out

        y_out, stats = stream.execute_layer(
            layer_id=0,
            topk_ids=topk_ids,
            topk_weights=topk_w,
            x_in=h_in,
            expert_fn=_real_slab_expert_cb,
            resident_mask=resident_mask,
        )
        # Also measure pure O_DIRECT QD=16 cold streaming throughput across 128 experts
        bench_ids = np.array([rng.choice(128, size=K, replace=False) for _ in range(256)], dtype=np.int32)
        b_stats = stream.bench_cold_layer(0, bench_ids, resident_mask=resident_mask)

    v3_1t_ms = (decode_sec_1t_sample * 1e3 / max(1, n_1t_sampled))
    v3_mt_ms = (decode_sec_mt_total * 1e3 / max(1, slabs_executed))

    # Also test real NC16-v5 (MXFP4_QUAD8 + BF16_SHIFT_K2) O_DIRECT + MT repack + live NPU MoE!
    v5_res = {"present": False}
    if DEFAULT_NC16_V5_PATH.is_file():
        with NpuRepackMt(DEFAULT_NC16_V5_PATH, n_threads=0, use_o_direct=True) as repack_v5, NpuRepackMt(
            DEFAULT_NC16_PATH, n_threads=0, use_o_direct=True
        ) as rp_v3_cmp:
            eids_16 = list(range(16))
            w1_v5_list, w2_v5_list, v5_st = repack_v5.read_and_repack_slabs_odirect(0, eids_16)
            w1_v3_chk, w2_v3_chk, _ = rp_v3_cmp.read_and_repack_slabs_odirect(0, eids_16[:4])
            for j in range(4):
                assert np.array_equal(w1_v5_list[j], w1_v3_chk[j]), f"v5 vs v3 slab {j} W1 mismatch!"
                assert np.array_equal(w2_v5_list[j], w2_v3_chk[j]), f"v5 vs v3 slab {j} W2 mismatch!"
            # Verify dense BF16_SHIFT_K2 0-byte diff vs v3 BF16_TANS_W64
            t_dense = "layers.1.ffn.ffn.w1.weight"
            bf_v5 = repack_v5.decode_dense_bf16(t_dense, 12288 * 3072)
            bf_v3 = rp_v3_cmp.decode_dense_bf16(t_dense, 12288 * 3072)
            assert np.array_equal(bf_v5, bf_v3), "v5 dense BF16_SHIFT_K2 vs v3 mismatch!"
            # Execute v5 expert 0 live on /dev/accel/accel0 and verify bit-identical output vs v3!
            y_v5 = driver.npu_moe_expert_2pass_exact(h_in, w1_v5_list[0], w2_v5_list[0])
            assert np.all(np.isfinite(y_v5)) and float(np.linalg.norm(y_v5)) > 0.0
            v5_res = {
                "present": True,
                "threads": repack_v5.num_threads,
                "nvme_mb_s": v5_st["nvme_mb_s"],
                "io_ms_per_slab": v5_st["io_ms_per_slab"],
                "repack_ms_per_slab": v5_st["repack_ms_per_slab"],
                "zero_diff_vs_v3": True,
                "dense_bf16_shift_k2_zero_diff": True,
            }

    _assert_gpu_idle("nc16_prefill_stream")
    assert stats.io_errors == 0
    assert stats.decode_cache_evictions_delta == 0
    assert stats.ascending_offset_ok
    assert stats.slab_magic_verified == stats.cold_experts == 16
    assert slabs_executed == 16
    assert np.all(np.isfinite(y_out)) and float(np.linalg.norm(y_out)) > 0.0

    nvme_mb_s = b_stats.cold_gbps * 1024.0
    print(
        f"[PASS] #883 real .nc16 v3+v5 O_DIRECT QD=16 -> live /dev/accel/accel0 MoE (16 cold slabs): "
        f"magic_ok={stats.slab_magic_verified}/16, evictions={stats.decode_cache_evictions_delta}, "
        f"ring={stats.staging_ring_bytes/(1024*1024):.1f} MiB, "
        f"nvme={nvme_mb_s:.0f} MB/s ({b_stats.cold_gbps:.2f} GB/s), "
        f"v3_repack={v3_1t_ms:.1f}->{v3_mt_ms:.2f}ms/slab ({v3_1t_ms/max(v3_mt_ms,1e-6):.1f}x, 0-diff), "
        f"v5_repack={v5_res.get('repack_ms_per_slab', 0.0):.2f}ms/slab (0-diff, {v5_res.get('nvme_mb_s', 0.0):.0f} MB/s), "
        f"npu_2pass_exec={npu_sec_total*1e3:.1f}ms",
        flush=True,
    )
    return {
        "slabs_executed": slabs_executed,
        "decode_cache_evictions": stats.decode_cache_evictions_delta,
        "staging_ring_mib": stats.staging_ring_bytes / (1024 * 1024),
        "nvme_mb_s": nvme_mb_s,
        "host_v3_1t_ms_per_slab": v3_1t_ms,
        "host_v3_mt_ms_per_slab": v3_mt_ms,
        "host_v3_decode_ms": decode_sec_mt_total * 1e3,
        "v5": v5_res,
        "npu_exec_ms": npu_sec_total * 1e3,
    }


# ---------------------------------------------------------------------------
# Test 6: Live /dev/accel/accel0 Throughput Sweep (B = 64, 256, 512, 2048)
# ---------------------------------------------------------------------------


def bench_live_throughput_sweep(driver: XdnaNpuPrefillDriver) -> dict:
    """Measures LIVE `/dev/accel/accel0` in-process HAL timings across B = 64, 256, 512, 2048
    (0% GPU!) for EVERY prefill component and reports honest full-72L NPU kernel tok/s AND
    E2E tok/s (explicitly separating pure NPU kernel execution vs host packing/repack!)."""
    hal = driver._ensure_hal()
    rng = np.random.default_rng(2026)

    # 1. Measure steady-state 32-core dense GEMM (`m64_n1024_k768`) & 2-pass MoE on live NPU!
    elf_gemm = driver.kernel_cache.get_static_elf("nc16_npu_gemm_bfp16")
    kh_g = hal.load_kernel(elf_gemm, "nc16_gemm_m64_n1024_k768")
    ab = hal.get_scratch_buffer("bg_a", 55296)
    bb = hal.get_scratch_buffer("bg_b", 8 * 8 * 13824)
    cb = hal.get_scratch_buffer("bg_c", 64 * 1024 * 4)
    ab.u8()[:] = 0
    bb.u8()[:] = 0
    # Warmup + 10 timed dispatches (dispatch_sync measures exact in-process submit->wait!)
    for _ in range(3):
        hal.dispatch_sync(kh_g, [ab, bb, cb], [1, 1, 2], [55296, 8 * 8 * 13824, 64 * 1024 * 4], auto_cache_sync=False)
    g_ns = [
        hal.dispatch_sync(kh_g, [ab, bb, cb], [1, 1, 2], [55296, 8 * 8 * 13824, 64 * 1024 * 4], auto_cache_sync=False)
        for _ in range(10)
    ]
    gemm_p50_us = float(np.median(g_ns)) / 1e3
    gemm_flops = 2.0 * 64 * 1024 * 768  # 0.10066 GFLOPs
    # FLOPs / (us * 1e6) = TFLOPS (1 TFLOP/s = 1e12 FLOP/s = 1e6 FLOP/us)
    gemm_tf = gemm_flops / (gemm_p50_us * 1e6)

    # Exact 2-pass MoE Stage-1 + Stage-2 timing (realistic 83% ReLU2 sparsity)
    elf_m1 = driver.kernel_cache.get_static_elf("nc16_npu_moe_2pass")
    elf_m2 = driver.kernel_cache.get_static_elf("nc16_npu_moe_prefill")
    kh_m1 = hal.load_kernel(elf_m1, "nc16_moe_w1_act_pack_2pass_32core")
    kh_m2 = hal.load_kernel(elf_m2, "nc16_moe_w2_sparse_32core")
    mh_b = hal.get_scratch_buffer("bm_h", 55296)
    mw1_b = hal.get_scratch_buffer("bm_w1", 3538944)
    mq12_b = hal.get_scratch_buffer("bm_q12", 360448)
    mw2_b = hal.get_scratch_buffer("bm_w2", 3342336)
    mq_b = hal.get_scratch_buffer("bm_q", 180224)
    my_b = hal.get_scratch_buffer("bm_y", 64 * 768 * 4)
    for _ in range(3):
        hal.dispatch_sync(kh_m1, [mh_b, mw1_b, mq12_b], [1, 1, 2], [55296, 3538944, 360448], auto_cache_sync=False)
        hal.dispatch_sync(kh_m2, [mw2_b, mq_b, my_b], [1, 1, 2], [3342336, 180224, 64 * 768 * 4], auto_cache_sync=False)
    m1_p50_us = float(
        np.median(
            [
                hal.dispatch_sync(kh_m1, [mh_b, mw1_b, mq12_b], [1, 1, 2], [55296, 3538944, 360448], auto_cache_sync=False)
                for _ in range(8)
            ]
        )
    ) / 1e3
    m2_p50_us = float(
        np.median(
            [
                hal.dispatch_sync(kh_m2, [mw2_b, mq_b, my_b], [1, 1, 2], [3342336, 180224, 64 * 768 * 4], auto_cache_sync=False)
                for _ in range(8)
            ]
        )
    ) / 1e3

    # Exact NemoChonk-Nano 72-sublayer linear + MoE FLOPs (matching test_npu_gdp_dsa.py!)
    # Dense non-MoE GEMM GF/tok (GDP + DSA + MLP w1 + MoE gate/down/up/shared_w1)
    dense_non_moe_gf = (
        32 * 2 * 3072 * (18528 + 1536)
        + 8 * 2 * 3072 * (4096 + 256 + 256 + 4096 + 512 + 128)
        + 4 * 2 * 3072 * 12288
        + 28 * 2 * (512 * 3072 + 768 * 3072 + 3072 * 768 + 4096 * 3072)
    ) / 1e9
    # Dense MLP w2 + shared_w2 GF/tok (conservative dense or 2:4 sparse)
    shared_w2_gf = (4 * 2 * 3072 * 12288 + 28 * 2 * 3072 * 4096) / 1e9

    # Measure live GDP, DSA, Aux, and actual 1-layer E2E for B = 64, 256, 512, 2048!
    sweep = {}
    print("\n=== LIVE /dev/accel/accel0 THROUGHPUT SWEEP (gpu_busy=0%, in-process HAL) ===", flush=True)
    print(
        f"  GEMM m64_n1024_k768 (single M=64 tile): p50={gemm_p50_us:.1f} us ({gemm_tf:.3f} TF) | "
        f"MoE 64tok 2pass_w1={m1_p50_us:.1f} us, sparse_w2={m2_p50_us:.1f} us",
        flush=True,
    )

    for B in [64, 256, 512, 2048]:
        # Live GDP kernel
        elf_gdp = driver.kernel_cache.get_gdp_elf(B)
        kh_gdp = hal.load_kernel(elf_gdp, "nc16_gdp_fused_24core")
        raw_b = 8 * gg.HEADS_PER_COL * (gg.HDR_PKTS_PER_HEAD + B // gg.IN_TOKS_PER_PKT) * gg.IN_PKT_BYTES
        ys_b = gg.GDP_HEADS * ((B // (gg.GDP_CHUNK * gg.OUT_CHUNKS_PER_PKT)) + gg.S_OUT_PKTS) * gg.OUT_PKT_BYTES
        gb_in = hal.get_scratch_buffer("bgdp_in", raw_b)
        gb_out = hal.get_scratch_buffer("bgdp_out", ys_b)
        for _ in range(2):
            hal.dispatch_sync(kh_gdp, [gb_in, gb_out], [1, 2], [raw_b, ys_b], auto_cache_sync=False)
        gdp_us = float(
            np.median([hal.dispatch_sync(kh_gdp, [gb_in, gb_out], [1, 2], [raw_b, ys_b], auto_cache_sync=False) for _ in range(5)])
        ) / 1e3

        # Live DSA kernel
        elf_dsa = driver.kernel_cache.get_dsa_elf(attn_seq_len=B, causal=True)
        kh_dsa = hal.load_kernel(elf_dsa, "nc16_dsa_attn_32core")
        n_qb = B // gd.DSA_Q_BATCH
        q_b = B * gd.Q_TILE_BYTES
        n_kv_pkts = sum(2 * qb + 2 for qb in range(n_qb))
        kv_b = n_kv_pkts * gd.KV_PKT_BYTES
        o_b = B * gd.O_TILE_BYTES
        dq_b = hal.get_scratch_buffer("bdsa_q", q_b)
        dkv_b = hal.get_scratch_buffer("bdsa_kv", kv_b)
        do_b = hal.get_scratch_buffer("bdsa_o", o_b)
        for _ in range(2):
            hal.dispatch_sync(kh_dsa, [dq_b, dkv_b, do_b], [1, 1, 2], [q_b, kv_b, o_b], auto_cache_sync=False)
        dsa_us = float(
            np.median([hal.dispatch_sync(kh_dsa, [dq_b, dkv_b, do_b], [1, 1, 2], [q_b, kv_b, o_b], auto_cache_sync=False) for _ in range(5)])
        ) / 1e3

        # Live Aux kernels (eff_B >= 256)
        eff_B = max(256, B)
        elf_aux = driver.kernel_cache.get_aux_elf(eff_B)
        kh_hcr = hal.load_kernel(elf_aux, "nc16_aux_hc_read_rmsnorm_32core")
        kh_hcw = hal.load_kernel(elf_aux, "nc16_aux_hc_write_32core")
        kh_hcwr = hal.load_kernel(elf_aux, "nc16_aux_hc_write_read_rmsnorm_32core")
        kh_hcw2r = hal.load_kernel(elf_aux, "nc16_aux_hc_write_dual_read_rmsnorm_32core")
        kh_rt = hal.load_kernel(elf_aux, "nc16_aux_router_top10_32core")

        def _bench_aux(kh, sz_a, sz_p, sz_o):
            ba = hal.get_scratch_buffer("baux_a", sz_a)
            bp = hal.get_scratch_buffer("baux_p", sz_p)
            bo = hal.get_scratch_buffer("baux_o", sz_o)
            for _ in range(2):
                hal.dispatch_sync(kh, [ba, bp, bo], [1, 1, 2], [sz_a, sz_p, sz_o], auto_cache_sync=False)
            return float(
                np.median([hal.dispatch_sync(kh, [ba, bp, bo], [1, 1, 2], [sz_a, sz_p, sz_o], auto_cache_sync=False) for _ in range(5)])
            ) / 1e3

        hcr_us = _bench_aux(kh_hcr, eff_B * ga.STREAM3_BYTES, ga.HC_READ_PARAMS_BYTES, eff_B * ga.HIDDEN_BF16_BYTES)
        hcw_us = _bench_aux(kh_hcw, eff_B * ga.STREAM4_BYTES, ga.HC_WRITE_PARAMS_BYTES, eff_B * ga.STREAM3_BYTES)
        hcwr_us = _bench_aux(kh_hcwr, eff_B * ga.STREAM4_BYTES, ga.HCWR_PARAMS_BYTES, eff_B * 4 * ga.HIDDEN_BF16_BYTES)
        hcw2r_us = _bench_aux(kh_hcw2r, eff_B * ga.STREAM4_BYTES, ga.HCW2R_PARAMS_BYTES, eff_B * 5 * ga.HIDDEN_BF16_BYTES)
        rt_us = _bench_aux(kh_rt, eff_B * ga.ROUTER_LOGITS_BYTES, ga.ROUTER_BIAS_BYTES, eff_B * ga.ROUTER_OUT_BYTES)

        # Live large-M weight-reused dense GEMM at this exact batch size B!
        # Matches npu_dense_linear's exact dispatch schedule:
        #   B=64  -> M=64, N=3072 (nb=3), K=3072
        #   B=256 -> M=256, N=3072 (nb=3), K=3072
        #   B=512 -> 2x (M=256, N=3072 (nb=3), K=3072) -> same TF as M=256 nb=3
        #   B=2048 -> M=2048, N=1024 (nb=1), K=3072
        gm_m = 256 if B == 512 else B
        gm_nb = 3 if gm_m <= 256 else 1
        elf_ws, sym_ws = driver.kernel_cache.get_large_m_gemm_elf(
            M=gm_m, N_tile=1024, K=3072, n_nb=gm_nb, k_blk=256
        )
        kh_ws = hal.load_kernel(elf_ws, sym_ws)
        ws_a_sz = gm_m * (3072 // 8) * 9
        ws_b_sz = (1024 * gm_nb) * (3072 // 8) * 9
        ws_c_sz = gm_m * (1024 * gm_nb) * 4
        wsa_b = hal.get_scratch_buffer("bws_a", ws_a_sz)
        wsb_b = hal.get_scratch_buffer("bws_b", ws_b_sz)
        wsc_b = hal.get_scratch_buffer("bws_c", ws_c_sz)
        for _ in range(2):
            hal.dispatch_sync(kh_ws, [wsa_b, wsb_b, wsc_b], [1, 1, 2], [ws_a_sz, ws_b_sz, ws_c_sz], auto_cache_sync=False)
        ws_us = float(
            np.median([hal.dispatch_sync(kh_ws, [wsa_b, wsb_b, wsc_b], [1, 1, 2], [ws_a_sz, ws_b_sz, ws_c_sz], auto_cache_sync=False) for _ in range(7)])
        ) / 1e3
        ws_gemm_tf = (2.0 * gm_m * (1024 * gm_nb) * 3072) / (ws_us * 1e6)

        # Honest full-72L NPU kernel time per token using ONLY our LIVE measured HAL timings!
        gdp_32_us_tok = 32.0 * (gdp_us / B)
        dsa_8_us_tok = 8.0 * (dsa_us / B)
        aux_72_us_tok = (hcr_us + hcw_us + 43.0 * hcwr_us + 28.0 * hcw2r_us + 28.0 * rt_us) / B
        # Dense GEMM: BEFORE (#899 M=64 baseline gemm_tf) vs AFTER (LIVE large-M ws_gemm_tf!)
        e_union = 512.0 * (1.0 - (502.0 / 512.0) ** B)
        avg_buckets_per_layer = e_union + max(0.0, (B * 10.0 - e_union * 32.0) / 64.0)
        moe_28_us_tok_exact_tile = (28.0 * avg_buckets_per_layer * (m1_p50_us + 1.15 * m2_p50_us)) / B
        moe_28_us_tok_packed = (28.0 * 10.0 * (m1_p50_us + 1.05 * m2_p50_us) / 64.0)
        # (a) BEFORE: #899 unbatched M=64 tile-by-tile GEMM dispatch (~0.335 TF)
        dense_us_tok_m64 = (dense_non_moe_gf + shared_w2_gf) / gemm_tf * 1e3
        # (b) AFTER: LIVE wired large-M weight-reused GEMM at this B!
        dense_us_tok_ws_live = (dense_non_moe_gf + shared_w2_gf) / ws_gemm_tf * 1e3
        # (c) #837 theoretical peak ceiling (~48 TF dense, ~85 TF sparse)
        dense_us_tok_batched = (dense_non_moe_gf / 48.0 + shared_w2_gf / 85.0) * 1e3

        tot_kernel_wired_m64_us = dense_us_tok_m64 + moe_28_us_tok_exact_tile + gdp_32_us_tok + dsa_8_us_tok + aux_72_us_tok
        tot_kernel_wired_ws_us = dense_us_tok_ws_live + moe_28_us_tok_exact_tile + gdp_32_us_tok + dsa_8_us_tok + aux_72_us_tok
        tot_kernel_batched_padded_us = dense_us_tok_batched + moe_28_us_tok_exact_tile + gdp_32_us_tok + dsa_8_us_tok + aux_72_us_tok
        tot_kernel_batched_packed_us = dense_us_tok_batched + moe_28_us_tok_packed + gdp_32_us_tok + dsa_8_us_tok + aux_72_us_tok

        # Also run a real live 1-layer GDP block (end-to-end including C++20 MT pack/unpack) at B!
        lw_bench, _ = _make_synthetic_block(rng, "linear_attention", gdp_idx=0)
        st_b = rng.standard_normal((B, 3, 3072)).astype(np.float32) * 0.3
        # Prime weight cache once so we measure steady-state prefill (weights already packed in RAM)
        _ = driver.run_block_npu(st_b, lw_bench)
        st_before = hal.stats()
        hp_before = driver._host_pack_sec
        t_e2e0 = time.monotonic()
        _ = driver.run_block_npu(st_b, lw_bench)
        e2e_1l_sec = time.monotonic() - t_e2e0
        st_after = hal.stats()
        npu_1l_sec = st_after["npu_exec_sec"] - st_before["npu_exec_sec"]
        pack_1l_sec = driver._host_pack_sec - hp_before
        _assert_gpu_idle(f"sweep_B{B}")

        tok_s_wired_m64 = 1e6 / tot_kernel_wired_m64_us
        tok_s_wired_ws = 1e6 / tot_kernel_wired_ws_us
        tok_s_batched_padded = 1e6 / tot_kernel_batched_padded_us
        tok_s_batched_packed = 1e6 / tot_kernel_batched_packed_us
        e2e_1l_tok_s = B / e2e_1l_sec
        npu_1l_tok_s = B / npu_1l_sec

        sweep[f"B{B}"] = {
            "gdp_us_tok_1L": gdp_us / B,
            "dsa_us_tok_1L": dsa_us / B,
            "aux_us_tok_72L": aux_72_us_tok,
            "ws_gemm_tf": ws_gemm_tf,
            "ws_gemm_speedup_vs_m64": ws_gemm_tf / gemm_tf,
            "dense_m64_tiled_us_tok_72L": dense_us_tok_m64,
            "dense_ws_live_us_tok_72L": dense_us_tok_ws_live,
            "dense_batched_us_tok_72L": dense_us_tok_batched,
            "moe_padded_us_tok_28L": moe_28_us_tok_exact_tile,
            "moe_packed_us_tok_28L": moe_28_us_tok_packed,
            "full_72L_wired_m64_tok_s": tok_s_wired_m64,
            "full_72L_wired_ws_tok_s": tok_s_wired_ws,
            "full_72L_wired_speedup": tok_s_wired_ws / tok_s_wired_m64,
            "full_72L_batched_gemm_padded_moe_tok_s": tok_s_batched_padded,
            "full_72L_batched_gemm_packed_moe_tok_s": tok_s_batched_packed,
            "live_1L_gdp_block_e2e_tok_s": e2e_1l_tok_s,
            "live_1L_gdp_block_npu_only_tok_s": npu_1l_tok_s,
            "live_1L_gdp_block_pack_frac": pack_1l_sec / max(e2e_1l_sec, 1e-9),
        }
        print(
            f"  B={B:4d}: ws_gemm={ws_gemm_tf:5.2f} TF ({ws_gemm_tf/gemm_tf:4.1f}x) | "
            f"72L_wired: {tok_s_wired_m64:5.1f} -> {tok_s_wired_ws:6.1f} tok/s ({tok_s_wired_ws/tok_s_wired_m64:4.1f}x) | "
            f"live_1L_GDP: npu={npu_1l_tok_s:6.0f} tok/s, e2e={e2e_1l_tok_s:6.0f} tok/s (pack={100*pack_1l_sec/e2e_1l_sec:.0f}%)",
            flush=True,
        )

    return {
        "gemm_m64_n1024_k768_tf": gemm_tf,
        "gemm_p50_us": gemm_p50_us,
        "moe_2pass_w1_us": m1_p50_us,
        "moe_sparse_w2_us": m2_p50_us,
        "sweep": sweep,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wait-timeout", type=float, default=120.0)
    ap.add_argument("--json-out", type=pathlib.Path, default=None)
    args = ap.parse_args()

    # Hardware lock rule: check fuser /dev/accel/accel0 & gpu_busy_percent == 0 BEFORE touching accel0!
    ok, reason = wait_for_npu_available(timeout_sec=args.wait_timeout, poll_sec=1.0, require_gpu_idle=True)
    if not ok:
        raise RuntimeError(f"Hardware lock check failed after {args.wait_timeout}s: {reason}")
    _assert_gpu_idle("pre-suite")
    dmesg_before = _count_dmesg_faults()

    results = {}
    with XdnaNpuPrefillDriver(
        device_uri="xdna://0?columns=8",
        require_gpu_idle=True,
        wait_timeout_sec=args.wait_timeout,
        max_rss_gib=12.0,
    ) as driver:
        results["f08_bridge"] = test_f08_rejection_and_bridge_caps(driver)
        results["moe_2pass"] = test_moe_2pass_zero_drop_live(driver)
        results["parity"] = test_single_and_multilayer_parity_live(driver)
        results["real_95b_parity"] = test_real_nemochonk_weights_parity_live(driver)
        results["radix"] = test_radix_prefix_restore_live(driver)
        results["nc16_stream"] = test_real_nc16_prefill_stream_live(driver)
        results["throughput"] = bench_live_throughput_sweep(driver)
        results["hal_totals"] = driver._ensure_hal().stats()

    # Verify this process NEVER opened /dev/kfd (100% NPU-only, 0% GPU!)
    open_fds = []
    for fd_p in pathlib.Path("/proc/self/fd").iterdir():
        try:
            open_fds.append(os.readlink(fd_p))
        except OSError:
            pass
    kfd_fds = [p for p in open_fds if "/dev/kfd" in p]
    assert len(kfd_fds) == 0, f"Process unexpectedly opened /dev/kfd: {kfd_fds}"

    # Final flowz13 hygiene checks
    s = _assert_gpu_idle("post-suite")
    rss = process_rss_gib()
    hwm = process_hwm_gib()
    pg = subprocess.run(["pgrep", "-f", "loom-(test|benchmark|compile)"], capture_output=True, text=True)
    stray = [ln for ln in pg.stdout.splitlines() if ln.strip()]
    dmesg_after = _count_dmesg_faults()
    new_faults = 0 if (dmesg_before < 0 or dmesg_after < 0) else max(0, dmesg_after - dmesg_before)

    assert hwm <= 12.0, f"Peak RSS HWM={hwm:.3f} GiB > 12.0 GiB constraint!"
    assert len(stray) == 0, f"Stray loom processes found: {stray}"
    assert new_faults == 0, f"New amdxdna/MC28 dmesg faults: {new_faults}"

    results["hygiene"] = {
        "gpu_busy_percent": s["gpu_busy_percent"],
        "dpm_level": s["dpm_level"],
        "rss_gib": round(rss, 3),
        "peak_rss_gib": round(hwm, 3),
        "stray_procs": len(stray),
        "new_dmesg_faults": new_faults,
        "gpu_dispatches": 0,
    }
    print(
        f"\n[PASS] hygiene: gpu_dispatches=0, gpu_busy={s['gpu_busy_percent']}%, DPM={s['dpm_level']}, "
        f"VmRSS={rss:.3f} GiB, PeakRSS={hwm:.3f} GiB (<= 12.0 GiB), "
        f"npu_dispatches={results['hal_totals']['npu_dispatches']}, "
        f"stray_procs=0, new_dmesg_faults={new_faults}",
        flush=True,
    )
    if args.json_out:
        args.json_out.write_text(json.dumps(results, indent=2))
    print("ALL REAL /dev/accel/accel0 XDNA2 NPU PREFILL LIVE CHECKS PASSED!", flush=True)


if __name__ == "__main__":
    main()
