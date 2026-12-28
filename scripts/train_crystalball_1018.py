#!/usr/bin/env python3
"""Fast Eager-ROCm Crystal-Ball r=256 + Lookahead Trainer & INT8 Exporter (#1018).

Matches `#1073` (`docs/CRYSTALBALL_PREFETCH_SPEC.md`, commit `e3ecd8b`):
  - Factorized low-rank bottleneck architecture (`r=256` default -> `4.47M` params,
    `4.31 MiB` INT8 weights / `5.44 MiB` total RAM; optional `r=512` high-accuracy):
      1. `W_shared`: `[3072, r]` -> `z_p = SiLU(RMSNorm(H_draft[p] @ W_shared))`
      2. `W_route`: `[28, r, 512]` + `b_route[28, 512]` -> `sigmoid(logits)`
  - Optional compact auxiliary tables fit strictly on the `train` split (`<= 0.48 MiB`):
      * `L+2..L+4` cross-layer lookahead co-activation table (`0.44 MiB`)
      * Stride-16 / Stride-32 re-entry probability table (`28 KiB`)
      * `</think>` return-snapshot table (`14 KiB`)
  - **Eager ROCm BF16** (`ROCFFT_RTC_PROCESS=0`, `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`,
    ZERO `torch.compile`, ZERO `expandable_segments:True`, peak `<= 10 GiB` RAM on `gfx1151`),
    with **strictly zero-torch pure-NumPy CPU mode** when `--device cpu` or
    `HIP_VISIBLE_DEVICES=""` / `ROCR_VISIBLE_DEVICES=""` (guaranteeing 0 `/dev/kfd`
    and 0 `/dev/accel/accel0` opens even against ROCm HSA init hooks, and `< 0.5 GiB` RSS!).
  - Exports deterministic versioned `crystalball_r256_int8.bin` (`CB1018V1` with Castagnoli
    CRC32C + SHA-256 + exact per-channel FP16 quantization scales).
  - Evaluates strictly out-of-sample held-out `test` Recall@10/20/32, Precision@10/20,
    Cold-Union Recall, FP32 vs INT8 parity, and simulated NVMe stall reduction using
    `#1073` (`scripts/sim_crystalball_prefetch.py`) physics verbatim.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Enforce ROCm safety env (never allow expandable_segments:True on gfx1151!).
# Hard assignment (not setdefault): a pre-existing hostile value must not survive.
os.environ["ROCFFT_RTC_PROCESS"] = "0"
os.environ["TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"] = "1"
for _alloc_var in ("PYTORCH_HIP_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF"):
    if "expandable_segments:true" in os.environ.get(_alloc_var, "").replace(" ", "").lower():
        raise RuntimeError(
            f"Refusing {_alloc_var} with expandable_segments:True (banned on flowz13 gfx1151)"
        )

from engine.config import assert_rss_within_cap, process_hwm_gib, process_rss_gib
from engine.crystalball_head import (
    DEFAULT_RANK,
    DEFAULT_RMS_EPS,
    DEFAULT_THETA_FULL,
    DEFAULT_THETA_W1,
    H_DIM,
    MEAN_FULL_SLAB_BYTES,
    N_EXPERTS,
    N_MOE_LAYERS,
    TOPK_EXPERTS,
    CrystalBallHead,
    LookaheadCoActTable,
    StrideReentryTable,
    ThinkSnapshotTable,
    pack_crystalball_bin,
    quantize_per_channel_i8,
)
from scripts.capture_1m_npu_trace import (
    FLAG_THINK_END,
    FLAG_THINK_START,
    FLAG_TURN_END,
    read_trace_shard,
)

# ---------------------------------------------------------------------------
# Backend / Device Selection (Zero torch import & Zero /dev/kfd in CPU Mode!)
# ---------------------------------------------------------------------------


def resolve_training_backend(requested: str) -> str:
    """Returns `'cpu_numpy'` or `'rocm_bf16'` without EVER touching `/dev/kfd` on CPU."""
    req = requested.lower().strip()
    hip_vis = os.environ.get("HIP_VISIBLE_DEVICES")
    rocr_vis = os.environ.get("ROCR_VISIBLE_DEVICES")
    gpu_masked = (hip_vis == "") or (rocr_vis == "")

    if req == "cpu" or (req == "auto" and gpu_masked):
        return "cpu_numpy"
    if req in ("auto", "rocm", "cuda"):
        if gpu_masked:
            raise RuntimeError(
                "Requested GPU training while HIP_VISIBLE_DEVICES or ROCR_VISIBLE_DEVICES is empty"
            )
        return "rocm_bf16"
    raise ValueError(f"unsupported --device={requested!r}")


# ---------------------------------------------------------------------------
# Pure-NumPy Eager Factorized Model + Exact Analytic Gradients + AdamW (CPU)
# ---------------------------------------------------------------------------


class NumpyCrystalBallTrainer:
    """Exact pure-NumPy implementation of the `#1073` factorized router-predictor
    with analytic gradients, global L2 grad-clipping, AdamW, and cosine LR.

    Imports ZERO PyTorch -> strictly 0 `/dev/kfd` and 0 `/dev/accel` opens and
    `< 0.5 GiB` peak RSS during CPU prep & tests.
    """

    def __init__(
        self,
        *,
        dim: int = H_DIM,
        rank: int = DEFAULT_RANK,
        n_moe_layers: int = N_MOE_LAYERS,
        n_experts: int = N_EXPERTS,
        rms_eps: float = DEFAULT_RMS_EPS,
        emp_rates: Optional[np.ndarray] = None,
        seed: int = 1018,
    ):
        rng = np.random.default_rng(seed)
        self.dim = dim
        self.rank = rank
        self.n_moe_layers = n_moe_layers
        self.n_experts = n_experts
        self.rms_eps = rms_eps
        self.out_dim = n_moe_layers * n_experts

        # Kaiming-uniform for W_shared, N(0, 1/sqrt(r)) for W_route
        bound = math.sqrt(1.0 / dim)
        self.w_shared = rng.uniform(-bound, bound, size=(rank, dim)).astype(np.float32)
        self.norm_weight = np.ones(rank, dtype=np.float32)
        self.w_route = (rng.standard_normal((self.out_dim, rank)) / math.sqrt(rank)).astype(np.float32)
        if emp_rates is not None:
            p = np.clip(emp_rates.astype(np.float64), 1e-4, 1.0 - 1e-4)
            self.b_route = np.log(p / (1.0 - p)).astype(np.float32).reshape(self.out_dim)
        else:
            self.b_route = np.full(self.out_dim, -3.9, dtype=np.float32)

        # AdamW state (m, v)
        self._m = [np.zeros_like(p) for p in self._params()]
        self._v = [np.zeros_like(p) for p in self._params()]
        self._step = 0

    def _params(self) -> List[np.ndarray]:
        return [self.w_shared, self.norm_weight, self.w_route, self.b_route]

    def clone_weights(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return (
            self.w_shared.copy(),
            self.norm_weight.copy(),
            self.w_route.copy(),
            self.b_route.copy(),
        )

    def load_weights(self, state: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]) -> None:
        self.w_shared[:] = state[0]
        self.norm_weight[:] = state[1]
        self.w_route[:] = state[2]
        self.b_route[:] = state[3]

    def forward_and_cache(self, x: np.ndarray) -> Tuple[np.ndarray, Tuple[np.ndarray, ...]]:
        """Forward pass `[B, D] -> logits[B, L*E]` returning intermediate cache for backward."""
        u = x @ self.w_shared.T  # [B, R]
        rms = np.sqrt(np.mean(u * u, axis=-1, keepdims=True) + self.rms_eps).astype(np.float32)
        u_hat = u / rms
        v = u_hat * self.norm_weight[None, :]
        sig_v = 1.0 / (1.0 + np.exp(-np.clip(v, -20.0, 20.0)))
        z = (v * sig_v).astype(np.float32)
        logits = z @ self.w_route.T + self.b_route[None, :]  # [B, L*E]
        return logits, (x, u_hat, rms, v, sig_v, z)

    def predict_batched(self, x: np.ndarray, batch_size: int = 256) -> np.ndarray:
        n = int(x.shape[0])
        out = np.empty((n, self.n_moe_layers, self.n_experts), dtype=np.float32)
        for s in range(0, n, batch_size):
            e = min(n, s + batch_size)
            lg, _ = self.forward_and_cache(x[s:e])
            out[s:e] = lg.reshape(e - s, self.n_moe_layers, self.n_experts)
        return out

    def loss_and_grads(
        self,
        x: np.ndarray,
        y_ids: np.ndarray,
        layer_w_flat: np.ndarray,
    ) -> Tuple[float, List[np.ndarray]]:
        """Exact weighted BCE loss and analytic gradients `[dW_shared, dnorm_w, dW_route, db_route]`."""
        B = int(x.shape[0])
        logits, (x_in, u_hat, rms, v, sig_v, z) = self.forward_and_cache(x)

        # Build sparse target matrix [B, L*E]
        y = np.zeros((B, self.n_moe_layers, self.n_experts), dtype=np.float32)
        bi = np.arange(B)[:, None, None]
        li = np.arange(self.n_moe_layers)[None, :, None]
        y[bi, li, y_ids.astype(np.int64)] = 1.0
        y_flat = y.reshape(B, self.out_dim)

        # Stable BCE loss
        bce = np.maximum(logits, 0.0) - logits * y_flat + np.log1p(np.exp(-np.abs(logits)))
        loss = float(np.mean(bce * layer_w_flat[None, :]))

        # Exact backward
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))
        inv_n = np.float32(1.0 / (B * self.out_dim))
        dlogits = ((probs - y_flat) * layer_w_flat[None, :] * inv_n).astype(np.float32)

        db_route = dlogits.sum(axis=0)
        dW_route = dlogits.T @ z  # [L*E, R]
        dz = dlogits @ self.w_route  # [B, R]

        # SiLU backward: d/dv (v * sig(v)) = sig(v) * (1 + v * (1 - sig(v)))
        dsilu = sig_v * (1.0 + v * (1.0 - sig_v))
        dv = (dz * dsilu).astype(np.float32)
        dnorm_w = np.sum(dv * u_hat, axis=0)
        du_hat = dv * self.norm_weight[None, :]

        # RMSNorm backward: du = (du_hat - u_hat * mean(du_hat * u_hat)) / rms
        dot_mean = np.mean(du_hat * u_hat, axis=-1, keepdims=True)
        du = ((du_hat - u_hat * dot_mean) / rms).astype(np.float32)
        dW_shared = du.T @ x_in  # [R, D]

        return loss, [dW_shared, dnorm_w, dW_route, db_route]

    def step_adamw(
        self,
        grads: Sequence[np.ndarray],
        lr: float,
        weight_decay: float = 1e-4,
        max_grad_norm: float = 2.0,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        # Global L2 gradient clipping
        norm_sq = sum(float(np.sum(g * g)) for g in grads)
        gnorm = math.sqrt(norm_sq)
        scale = (max_grad_norm / (gnorm + 1e-6)) if gnorm > max_grad_norm else 1.0

        self._step += 1
        bc1 = 1.0 - beta1 ** self._step
        bc2 = 1.0 - beta2 ** self._step
        step_size = lr / bc1

        params = self._params()
        # Apply weight decay only on 2D projection matrices (w_shared, w_route)
        decays = (weight_decay, 0.0, weight_decay, 0.0)
        for i, (p, g, wd) in enumerate(zip(params, grads, decays)):
            if scale != 1.0:
                g = g * np.float32(scale)
            if wd > 0.0:
                p *= np.float32(1.0 - lr * wd)
            m = self._m[i]
            v = self._v[i]
            m *= np.float32(beta1)
            m += np.float32(1.0 - beta1) * g
            v *= np.float32(beta2)
            v += np.float32(1.0 - beta2) * (g * g)
            denom = np.sqrt(v / np.float32(bc2)) + np.float32(eps)
            p -= np.float32(step_size) * (m / denom)


# ---------------------------------------------------------------------------
# Eager ROCm BF16 Trainer (Lazily Imports torch ONLY when GPU Requested!)
# ---------------------------------------------------------------------------


def _train_rocm_eager_bf16(
    *,
    train_shards: Sequence[Path],
    x_val: np.ndarray,
    y_val: np.ndarray,
    emp_rates: np.ndarray,
    rank: int,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    target_offset: int,
    early_layer_weight: float,
    seed: int,
    max_rss_gib: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[Dict[str, float]], str]:
    """Trains `#1018` factorized head in eager ROCm BF16 (`gfx1151`, peak <= 10 GiB RAM)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def _banned_torch_compile(*a: object, **k: object) -> None:
        raise RuntimeError(
            "torch.compile is banned for #1018 ROCm BF16 training on gfx1151 (eager mode mandatory)"
        )

    torch.compile = _banned_torch_compile  # runtime enforcement: eager only, zero torch.compile

    if not torch.cuda.is_available():
        raise RuntimeError("ROCm GPU requested but torch.cuda.is_available() is False")
    device = torch.device("cuda")
    torch.manual_seed(seed)

    class _TorchCrystalBall(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w_shared = nn.Parameter(torch.empty(rank, H_DIM))
            self.norm_weight = nn.Parameter(torch.ones(rank))
            self.w_route = nn.Parameter(torch.empty(N_MOE_LAYERS, N_EXPERTS, rank))
            self.b_route = nn.Parameter(torch.full((N_MOE_LAYERS, N_EXPERTS), -3.9))
            nn.init.kaiming_uniform_(self.w_shared, a=math.sqrt(5.0))
            nn.init.normal_(self.w_route, mean=0.0, std=1.0 / math.sqrt(rank))
            p = np.clip(emp_rates.astype(np.float64), 1e-4, 1.0 - 1e-4)
            with torch.no_grad():
                self.b_route.copy_(torch.from_numpy(np.log(p / (1.0 - p)).astype(np.float32)))

        def forward(self, h: torch.Tensor) -> torch.Tensor:
            u = F.linear(h, self.w_shared)
            inv_rms = torch.rsqrt(u.float().pow(2).mean(dim=-1, keepdim=True) + DEFAULT_RMS_EPS).to(u.dtype)
            z = F.silu(u * inv_rms * self.norm_weight)
            w_flat = self.w_route.reshape(N_MOE_LAYERS * N_EXPERTS, rank)
            return F.linear(z, w_flat).reshape(-1, N_MOE_LAYERS, N_EXPERTS) + self.b_route

    model = _TorchCrystalBall().to(device)
    layer_w = torch.ones((1, N_MOE_LAYERS, 1), device=device, dtype=torch.float32)
    layer_w[:, :6, :] = float(early_layer_weight)
    layer_w = layer_w / layer_w.mean()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    total_train = 0
    for sp in train_shards:
        hdr, _ = read_trace_shard(sp, verify_checksum=False)
        total_train += max(1, hdr.n_h_rows - target_offset)
    est_steps = max(1, epochs * max(1, (total_train + batch_size - 1) // batch_size))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=est_steps, eta_min=lr * 0.05)

    @torch.no_grad()
    def _eval_val_streaming(x_np: np.ndarray, y_np: np.ndarray) -> Dict[str, float]:
        acc = StreamingEvalAccum(ks=(10, 20, 32))
        n = int(x_np.shape[0])
        for s in range(0, n, batch_size):
            e = min(n, s + batch_size)
            bx = torch.from_numpy(x_np[s:e]).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg = model(bx)
            acc.update(lg.float().cpu().numpy(), y_np[s:e])
        return acc.finalize()

    rng = np.random.default_rng(seed + 1)
    history: List[Dict[str, float]] = []
    best_val_bce = float("inf")
    best_state = None

    for ep in range(epochs):
        model.train()
        shard_order = list(train_shards)
        rng.shuffle(shard_order)
        ep_loss = 0.0
        ep_steps = 0
        for sp in shard_order:
            hdr, d = read_trace_shard(sp, verify_checksum=True)
            x_sh, y_sh, _ = build_aligned_xy_from_shard(d, hdr.h_stride, target_offset=target_offset)
            n_sh = int(x_sh.shape[0])
            if n_sh == 0:
                continue
            perm = rng.permutation(n_sh)
            for s in range(0, n_sh, batch_size):
                idx = perm[s : s + batch_size]
                bx = torch.from_numpy(x_sh[idx]).to(device)
                by_ids = torch.from_numpy(y_sh[idx].astype(np.int64)).to(device)
                by = torch.zeros((bx.shape[0], N_MOE_LAYERS, N_EXPERTS), device=device, dtype=torch.float32)
                by.scatter_(2, by_ids, 1.0)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(bx)
                loss = (F.binary_cross_entropy_with_logits(logits.float(), by, reduction="none") * layer_w).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
                scheduler.step()
                ep_loss += float(loss.item())
                ep_steps += 1
            assert_rss_within_cap(max_rss_gib, tag=f"rocm_train_ep{ep}")

        model.eval()
        val_m = {"bce": 0.0, "recall@10": 0.0}
        if x_val.shape[0] > 0:
            val_m = _eval_val_streaming(x_val, y_val)
            if val_m["bce"] < best_val_bce:
                best_val_bce = val_m["bce"]
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        history.append(
            {
                "epoch": float(ep + 1),
                "train_loss": ep_loss / max(1, ep_steps),
                "val_bce": float(val_m["bce"]),
                "val_recall@10": float(val_m["recall@10"]),
            }
        )

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    ws = model.w_shared.detach().cpu().float().numpy()
    nw = model.norm_weight.detach().cpu().float().numpy()
    wr = model.w_route.detach().cpu().float().numpy()
    br = model.b_route.detach().cpu().float().numpy()
    dev_name = torch.cuda.get_device_name(0)
    return ws, nw, wr, br, history, f"rocm_bf16({dev_name})"


# ---------------------------------------------------------------------------
# Shard Discovery & Strictly Out-of-Sample Dataset Loader
# ---------------------------------------------------------------------------


def discover_split_shards(trace_dir: Path) -> Dict[str, List[Path]]:
    """Discovers `NCTRACE2` shards grouped strictly by `split` (`train`, `val`, `test`)."""
    trace_dir = Path(trace_dir)
    manifest_p = trace_dir / "manifest.json"
    by_split: Dict[str, List[Path]] = {"train": [], "val": [], "test": []}
    if manifest_p.is_file():
        man = json.loads(manifest_p.read_text(encoding="utf-8"))
        for entry in man.get("shards", []):
            sp = entry["split"]
            p = trace_dir / entry["file"]
            if p.is_file():
                by_split[sp].append(p)
    else:
        for p in sorted(trace_dir.glob("*.nctrace2")):
            hdr, _ = read_trace_shard(p, verify_checksum=False)
            sp = {0: "train", 1: "val", 2: "test"}[hdr.split_id]
            by_split[sp].append(p)

    s_tr, s_va, s_te = set(by_split["train"]), set(by_split["val"]), set(by_split["test"])
    assert not (s_tr & s_va) and not (s_tr & s_te) and not (s_va & s_te), "shard split leakage detected!"
    return by_split


def build_aligned_xy_from_shard(
    data: Dict[str, np.ndarray],
    h_stride: int,
    target_offset: int = 1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extracts strictly causal `(X_h[M, 3072], Y_exp[M, 28, 10], flags[M])` respecting `FLAG_TURN_END`."""
    h = data["h_block"]
    exp = data["expert_ids"]
    flags = data["flags"]
    n_tok = int(exp.shape[0])
    if target_offset == 0:
        idx = np.arange(0, n_tok, h_stride, dtype=np.int64)[: h.shape[0]]
        return h[: idx.size], exp[idx], flags[idx]

    valid_h_rows: List[int] = []
    valid_y_rows: List[int] = []
    for hi in range(h.shape[0]):
        t = hi * h_stride
        ty = t + target_offset
        if ty >= n_tok:
            break
        if np.any(flags[t:ty] & FLAG_TURN_END):
            continue
        valid_h_rows.append(hi)
        valid_y_rows.append(ty)
    if not valid_h_rows:
        return (
            np.empty((0, h.shape[1]), dtype=np.float32),
            np.empty((0, N_MOE_LAYERS, TOPK_EXPERTS), dtype=np.uint16),
            np.empty((0,), dtype=np.uint8),
        )
    return h[np.asarray(valid_h_rows, dtype=np.int64)], exp[np.asarray(valid_y_rows, dtype=np.int64)], flags[np.asarray(valid_y_rows, dtype=np.int64)]


# ---------------------------------------------------------------------------
# Auxiliary Tables Fitted Strictly on Train Split
# ---------------------------------------------------------------------------


def fit_auxiliary_tables(
    train_shards: Sequence[Path],
    k_co: int = 4,
    deltas: Tuple[int, ...] = (2, 3, 4),
) -> Tuple[LookaheadCoActTable, StrideReentryTable, ThinkSnapshotTable, np.ndarray]:
    """Computes empirical base rates + all 3 optional auxiliary tables strictly on `train` shards."""
    emp_counts = np.zeros((N_MOE_LAYERS, N_EXPERTS), dtype=np.int64)
    total_tokens = 0

    co_counts: Dict[int, np.ndarray] = {
        d: np.zeros((N_MOE_LAYERS - d, N_EXPERTS, N_EXPERTS), dtype=np.uint32) for d in deltas
    }
    src_totals = np.zeros((N_MOE_LAYERS, N_EXPERTS), dtype=np.uint32)

    s16_hits = np.zeros((N_MOE_LAYERS, N_EXPERTS), dtype=np.uint64)
    s16_opp = np.zeros((N_MOE_LAYERS, N_EXPERTS), dtype=np.uint64)
    s32_hits = np.zeros((N_MOE_LAYERS, N_EXPERTS), dtype=np.uint64)
    s32_opp = np.zeros((N_MOE_LAYERS, N_EXPERTS), dtype=np.uint64)

    think_ret_hits = np.zeros(N_MOE_LAYERS, dtype=np.float64)
    think_ret_opp = np.zeros(N_MOE_LAYERS, dtype=np.float64)
    post_think_counts = np.zeros((N_MOE_LAYERS, N_EXPERTS), dtype=np.uint64)
    post_think_blocks = 0

    for sp in train_shards:
        _hdr, data = read_trace_shard(sp, verify_checksum=True)
        exp = data["expert_ids"].astype(np.int32)
        flags = data["flags"]
        n = int(exp.shape[0])
        total_tokens += n

        for l in range(N_MOE_LAYERS):
            bc = np.bincount(exp[:, l, :].ravel(), minlength=N_EXPERTS)
            emp_counts[l] += bc
            src_totals[l] += bc.astype(np.uint32)

        for d in deltas:
            tbl = co_counts[d]
            for l in range(N_MOE_LAYERS - d):
                s_ids = exp[:, l, :4]
                t_ids = exp[:, l + d, :4]
                np.add.at(tbl[l], (s_ids[:, :, None], t_ids[:, None, :]), 1)

        step = 4 if n > 2048 else 2
        for l in range(N_MOE_LAYERS):
            e_l = exp[:, l, :]
            for t in range(0, max(0, n - 32), step):
                if np.any(flags[t : t + 32] & FLAG_TURN_END):
                    continue
                cur = e_l[t]
                w16 = set(e_l[t + 16 : t + 32].ravel().tolist())
                for e in cur:
                    s16_opp[l, e] += 1
                    if int(e) in w16:
                        s16_hits[l, e] += 1
                if t + 64 <= n and not np.any(flags[t : t + 64] & FLAG_TURN_END):
                    w32 = set(e_l[t + 32 : t + 64].ravel().tolist())
                    for e in cur:
                        s32_opp[l, e] += 1
                        if int(e) in w32:
                            s32_hits[l, e] += 1

        saved_pre: Optional[np.ndarray] = None
        for t in range(n):
            fl = int(flags[t])
            if fl & FLAG_TURN_END:
                saved_pre = None
            if fl & FLAG_THINK_START and t > 0:
                saved_pre = exp[t - 1]
            if fl & FLAG_THINK_END and t + 1 < n:
                end_win = min(n, t + 17)
                te_in = np.nonzero(flags[t + 1 : end_win] & FLAG_TURN_END)[0]
                if te_in.size > 0:
                    end_win = t + 1 + int(te_in[0]) + 1
                if end_win > t + 1:
                    post_think_blocks += 1
                    for l in range(N_MOE_LAYERS):
                        uniq_post = np.unique(exp[t + 1 : end_win, l, :])
                        post_think_counts[l, uniq_post] += 1
                        if saved_pre is not None:
                            pre_set = set(saved_pre[l].tolist())
                            hits = sum(1 for e in uniq_post.tolist() if e in pre_set)
                            think_ret_hits[l] += hits
                            think_ret_opp[l] += len(pre_set)
                saved_pre = None

    emp_rates = emp_counts.astype(np.float64) / max(1, total_tokens)

    la_ids: Dict[int, np.ndarray] = {}
    la_probs: Dict[int, np.ndarray] = {}
    for d in deltas:
        n_l = N_MOE_LAYERS - d
        ids_arr = np.zeros((n_l, N_EXPERTS, k_co), dtype=np.uint16)
        pr_arr = np.zeros((n_l, N_EXPERTS, k_co), dtype=np.uint8)
        tbl = co_counts[d]
        for l in range(n_l):
            denom = np.maximum(src_totals[l].astype(np.float32), 1.0) * 0.4 + 4.0
            probs = np.clip(tbl[l].astype(np.float32) / denom[:, None], 0.0, 1.0)
            top_idx = np.argpartition(probs, -k_co, axis=-1)[:, -k_co:]
            row_i = np.arange(N_EXPERTS)[:, None]
            top_v = probs[row_i, top_idx]
            order = np.argsort(-top_v, axis=-1)
            ids_arr[l] = top_idx[row_i, order].astype(np.uint16)
            pr_arr[l] = np.clip(np.rint(top_v[row_i, order] * 255.0), 0, 255).astype(np.uint8)
        la_ids[d] = ids_arr
        la_probs[d] = pr_arr
    lookahead = LookaheadCoActTable(k_co=k_co, deltas=deltas, ids=la_ids, probs=la_probs)

    p16 = (s16_hits.astype(np.float64) + 2.0 * emp_rates) / (s16_opp.astype(np.float64) + 2.0)
    p32 = (s32_hits.astype(np.float64) + 2.0 * emp_rates) / (s32_opp.astype(np.float64) + 2.0)
    stride_tbl = StrideReentryTable(
        stride16_prob_u8=np.clip(np.rint(p16 * 255.0), 0, 255).astype(np.uint8),
        stride32_prob_u8=np.clip(np.rint(p32 * 255.0), 0, 255).astype(np.uint8),
    )

    alpha_ret = np.where(
        think_ret_opp > 0,
        np.clip(think_ret_hits / np.maximum(think_ret_opp, 1.0), 0.05, 0.95),
        0.35,
    ).astype(np.float16)
    post_p = (
        (post_think_counts.astype(np.float64) + emp_rates) / (post_think_blocks + 1.0)
        if post_think_blocks > 0
        else emp_rates
    )
    think_tbl = ThinkSnapshotTable(
        alpha_return=alpha_ret,
        post_think_prior_u8=np.clip(np.rint(post_p * 255.0), 0, 255).astype(np.uint8),
    )
    return lookahead, stride_tbl, think_tbl, emp_rates


# ---------------------------------------------------------------------------
# Held-Out Evaluation (Recall@K, Precision@K, Cold-Union Recall, FP32 vs INT8)
# ---------------------------------------------------------------------------


class StreamingEvalAccum:
    """Memory-constant streaming accumulator for Recall@K, Precision@K, and BCE."""

    def __init__(self, ks: Tuple[int, ...] = (10, 20, 32)):
        self.ks = ks
        self.max_k = max(ks)
        self.recall_sums = {k: 0.0 for k in ks}
        self.prec_sums = {k: 0.0 for k in ks}
        self.bce_sum = 0.0
        self.total_rows = 0

    def update(self, lg: np.ndarray, ex: np.ndarray) -> None:
        c = int(lg.shape[0])
        if c == 0:
            return
        ex_i = ex.astype(np.int64)
        y = np.zeros((c, N_MOE_LAYERS, N_EXPERTS), dtype=np.float32)
        ci = np.arange(c)[:, None, None]
        li = np.arange(N_MOE_LAYERS)[None, :, None]
        y[ci, li, ex_i] = 1.0

        bce = np.maximum(lg, 0.0) - lg * y + np.log1p(np.exp(-np.abs(lg)))
        self.bce_sum += float(bce.mean() * (c * N_MOE_LAYERS))

        part = np.argpartition(lg, -self.max_k, axis=-1)[:, :, -self.max_k :]
        vals = lg[ci, li, part]
        order = np.argsort(-vals, axis=-1)
        top_sorted = part[ci, li, order]
        hits_sorted = y[ci, li, top_sorted]
        cum_hits = np.cumsum(hits_sorted, axis=-1)

        for k in self.ks:
            h_k = cum_hits[:, :, k - 1]
            self.recall_sums[k] += float(np.sum(h_k / float(TOPK_EXPERTS)))
            self.prec_sums[k] += float(np.sum(h_k / float(k)))
        self.total_rows += c * N_MOE_LAYERS

    def finalize(self) -> Dict[str, float]:
        denom = max(1, self.total_rows)
        out: Dict[str, float] = {"bce": self.bce_sum / denom}
        for k in self.ks:
            out[f"recall@{k}"] = self.recall_sums[k] / denom
            out[f"precision@{k}"] = self.prec_sums[k] / denom
        return out


def evaluate_predictions(
    logits_np: np.ndarray,
    expert_ids: np.ndarray,
    ks: Tuple[int, ...] = (10, 20, 32),
) -> Dict[str, float]:
    """Computes exact Recall@K, Precision@K, and BCE loss over `[N, 28, 512]`."""
    acc = StreamingEvalAccum(ks=ks)
    n = int(logits_np.shape[0])
    for s in range(0, n, 256):
        e = min(n, s + 256)
        acc.update(logits_np[s:e], expert_ids[s:e])
    return acc.finalize()


def evaluate_block_union_recall(
    head: CrystalBallHead,
    x_h: np.ndarray,
    y_exp: np.ndarray,
    block_k: int = 16,
    theta_w1: float = DEFAULT_THETA_W1,
) -> Dict[str, float]:
    """Evaluates block-16 union Recall & Precision using the exported INT8 `CrystalBallHead`."""
    n = int(x_h.shape[0])
    n_blocks = n // block_k
    if n_blocks == 0:
        return {"union_recall": 0.0, "union_precision": 0.0, "n_blocks": 0}
    rec_list: List[float] = []
    prec_list: List[float] = []
    w_ones = np.ones(block_k, dtype=np.float32)
    for bi in range(n_blocks):
        s = bi * block_k
        e = s + block_k
        ls, es, _, _ = head.score_cold_union(x_h[s:e], path_weights=w_ones, theta_w1=theta_w1)
        pred_set = set(zip(ls.tolist(), es.tolist()))
        true_set = set()
        block_exp = y_exp[s:e]
        for l in range(N_MOE_LAYERS):
            for ex in np.unique(block_exp[:, l, :]).tolist():
                true_set.add((l, ex))
        hits = len(pred_set & true_set)
        rec_list.append(hits / max(1, len(true_set)))
        prec_list.append(hits / max(1, len(pred_set)))
    return {
        "union_recall": float(statistics.mean(rec_list)),
        "union_precision": float(statistics.mean(prec_list)),
        "n_blocks": n_blocks,
    }


# ---------------------------------------------------------------------------
# #1073 NVMe Stall Reduction Simulator (Verbatim from e3ecd8b sim_crystalball_prefetch.py)
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class SimResult:
    cache_hit_rate: float
    pred_recall: float
    expected_accepted: float
    block_k: int
    gpu_ms: float
    nvme_bw_gbs: float
    base_stall_ms: float
    cb_stall_ms: float
    stall_reduction_ms: float
    stall_reduction_pct: float
    base_tok_s: float
    cb_tok_s: float
    tok_s_lift: float
    tok_s_lift_pct: float


def simulate_crystalball_nvme_stall(
    *,
    cache_hit_rate: float,
    pred_recall: float,
    expected_accepted: float = 8.0,
    block_k: int = 16,
    nvme_bw_gbs: float = 5.20,
    slab_full_mib: float = MEAN_FULL_SLAB_BYTES / (1024.0 * 1024.0),
    n_blocks_mc: int = 120,
    seed: int = 1018,
) -> SimResult:
    """Verbatim calibrated physics simulator from `e3ecd8b:scripts/sim_crystalball_prefetch.py`."""
    rng = random.Random(
        seed
        + int(cache_hit_rate * 1000) * 31
        + int(pred_recall * 1000) * 17
        + int(expected_accepted * 100) * 7
    )
    gpu_ms = 31.6 if block_k <= 4 else (48.4 if block_k >= 16 else 31.6 + 16.8 * ((block_k - 4.0) / 12.0))
    nvme_mib_per_ms = nvme_bw_gbs * (1e6 / (1024.0 * 1024.0))
    slab_mib = float(slab_full_mib)
    npu_draft_ms = 4.00
    pred_head_ms = 0.35
    dense_prologue_ms = 4.0
    lookahead_recall = 0.72
    overlap_eff = 0.78
    partial_reject_topic_reuse = 0.30

    def _sample_misses() -> List[int]:
        eff_unique = min(float(N_EXPERTS), TOPK_EXPERTS * (block_k ** 0.742))
        miss_p = max(0.0, min(1.0, 1.0 - cache_hit_rate))
        out: List[int] = []
        for l in range(N_MOE_LAYERS):
            mult = 1.25 if l < 6 else (0.93 if l >= 18 else 1.0)
            lam = eff_unique * miss_p * mult
            if lam <= 1e-6:
                out.append(0)
                continue
            rate = rng.gammavariate(3.0, lam / 3.0)
            if rate < 30.0:
                L_exp = math.exp(-rate)
                cnt = 0
                p = 1.0
                while p > L_exp:
                    cnt += 1
                    p *= rng.random()
                out.append(min(N_EXPERTS, cnt - 1))
            else:
                out.append(max(0, min(N_EXPERTS, int(round(rng.gauss(rate, math.sqrt(rate)))))))
        return out

    def _sim_barrier(layer_misses: Sequence[int]) -> Tuple[float, float]:
        per_layer_gpu = max(1.0, gpu_ms - dense_prologue_ms) / N_MOE_LAYERS
        per_layer_budget = per_layer_gpu * nvme_mib_per_ms * overlap_eff
        exposed = 0.0
        busy = 0.0
        carry = dense_prologue_ms * nvme_mib_per_ms * 0.25
        for m in layer_misses:
            need = m * slab_mib
            busy += need / nvme_mib_per_ms
            hidden = min(need * lookahead_recall, carry)
            rem = max(0.0, need - hidden)
            in_layer = per_layer_gpu * nvme_mib_per_ms * 0.45
            stall = max(0.0, rem - in_layer)
            exposed += stall / nvme_mib_per_ms
            carry = max(0.0, per_layer_budget - min(rem, in_layer) * 0.5)
        return exposed, busy

    p_match = min(1.0, (expected_accepted / float(block_k)) ** 0.65)
    eff_cb_recall = pred_recall * (p_match + (1.0 - p_match) * partial_reject_topic_reuse)
    precision = min(0.95, max(0.55, pred_recall + 0.05))
    cost_per_useful = slab_mib * (0.85 / precision)

    base_stalls: List[float] = []
    cb_stalls: List[float] = []
    prev_idle = max(0.0, gpu_ms - npu_draft_ms - pred_head_ms)

    for _ in range(n_blocks_mc):
        lm = _sample_misses()
        bw, _ = _sim_barrier(lm)
        base_stalls.append(bw)

        budget_left = (prev_idle * nvme_mib_per_ms) / cost_per_useful
        rem_m: List[int] = []
        for m in lm:
            if m == 0:
                rem_m.append(0)
                continue
            cov = min(m * eff_cb_recall, budget_left)
            budget_left = max(0.0, budget_left - cov)
            rf = max(0.0, m - cov)
            rem_m.append(int(rf) + (1 if rng.random() < (rf - int(rf)) else 0))
        cw, cb_busy = _sim_barrier(rem_m)
        cb_stalls.append(cw)

        wall = gpu_ms + cw
        win_after = max(0.0, wall - (npu_draft_ms + pred_head_ms))
        dem_after = max(0.0, cb_busy - (npu_draft_ms + pred_head_ms) * 0.5)
        prev_idle = max(0.0, win_after - dem_after)

    mb = statistics.mean(base_stalls)
    mc = statistics.mean(cb_stalls)
    red_ms = mb - mc
    red_pct = (100.0 * red_ms / mb) if mb > 1e-9 else 0.0
    exp_draft = (1.0 - p_match) * npu_draft_ms * 0.5
    base_tps = (expected_accepted / (gpu_ms + mb + exp_draft)) * 1000.0
    cb_tps = (expected_accepted / (gpu_ms + mc + exp_draft)) * 1000.0
    lift = cb_tps - base_tps
    lift_pct = (100.0 * lift / base_tps) if base_tps > 1e-9 else 0.0
    return SimResult(
        cache_hit_rate=cache_hit_rate,
        pred_recall=pred_recall,
        expected_accepted=expected_accepted,
        block_k=block_k,
        gpu_ms=gpu_ms,
        nvme_bw_gbs=nvme_bw_gbs,
        base_stall_ms=mb,
        cb_stall_ms=mc,
        stall_reduction_ms=red_ms,
        stall_reduction_pct=red_pct,
        base_tok_s=base_tps,
        cb_tok_s=cb_tps,
        tok_s_lift=lift,
        tok_s_lift_pct=lift_pct,
    )


# ---------------------------------------------------------------------------
# Eager Training & Export Pipeline
# ---------------------------------------------------------------------------


def train_and_export(
    *,
    trace_dir: Path,
    out_bin: Path,
    rank: int = DEFAULT_RANK,
    epochs: int = 4,
    batch_size: int = 256,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    target_offset: int = 1,
    early_layer_weight: float = 1.35,
    with_aux_tables: bool = True,
    device_req: str = "auto",
    seed: int = 1018,
    max_rss_gib: float = 10.0,
    slab_full_mib: float = MEAN_FULL_SLAB_BYTES / (1024.0 * 1024.0),
    report_json: Optional[Path] = None,
) -> Dict[str, object]:
    """Trains `#1018` Crystal-Ball head, exports `CB1018V1` INT8 binary, and evaluates OOS."""
    t0 = time.perf_counter()
    np.random.seed(seed)

    backend_mode = resolve_training_backend(device_req)
    shards_by_split = discover_split_shards(trace_dir)
    if not shards_by_split["train"] or not shards_by_split["test"]:
        raise RuntimeError(f"Missing train/test shards in {trace_dir}: {shards_by_split}")

    # 1. Fit empirical base rates & optional aux tables strictly on train shards
    if with_aux_tables:
        lookahead, stride_tbl, think_tbl, emp_rates = fit_auxiliary_tables(shards_by_split["train"])
    else:
        emp_counts = np.zeros((N_MOE_LAYERS, N_EXPERTS), dtype=np.int64)
        n_tok = 0
        for sp in shards_by_split["train"]:
            _, d = read_trace_shard(sp, verify_checksum=True)
            ex = d["expert_ids"].astype(np.int32)
            n_tok += int(ex.shape[0])
            for l in range(N_MOE_LAYERS):
                emp_counts[l] += np.bincount(ex[:, l, :].ravel(), minlength=N_EXPERTS)
        emp_rates = emp_counts.astype(np.float64) / max(1, n_tok)
        lookahead, stride_tbl, think_tbl = None, None, None

    def _load_split_xy(paths: Sequence[Path], max_rows: int = 16384) -> Tuple[np.ndarray, np.ndarray]:
        xs, ys = [], []
        tot = 0
        for p in paths:
            hdr, d = read_trace_shard(p, verify_checksum=True)
            x, y, _ = build_aligned_xy_from_shard(d, hdr.h_stride, target_offset=target_offset)
            if x.shape[0] == 0:
                continue
            rem = max_rows - tot
            if rem <= 0:
                break
            xs.append(x[:rem])
            ys.append(y[:rem])
            tot += min(rem, int(x.shape[0]))
        if not xs:
            return np.empty((0, H_DIM), dtype=np.float32), np.empty((0, N_MOE_LAYERS, TOPK_EXPERTS), dtype=np.uint16)
        return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)

    x_val, y_val = _load_split_xy(shards_by_split["val"], max_rows=16384)
    x_test, y_test = _load_split_xy(shards_by_split["test"], max_rows=16384)

    # 2. Train on selected backend (zero-torch CPU NumPy vs eager ROCm BF16)
    if backend_mode == "cpu_numpy":
        trainer = NumpyCrystalBallTrainer(dim=H_DIM, rank=rank, emp_rates=emp_rates, seed=seed)
        lw = np.ones((N_MOE_LAYERS, N_EXPERTS), dtype=np.float32)
        lw[:6, :] = float(early_layer_weight)
        lw /= float(lw.mean())
        lw_flat = lw.reshape(N_MOE_LAYERS * N_EXPERTS)

        total_train_samples = 0
        for sp in shards_by_split["train"]:
            hdr, _ = read_trace_shard(sp, verify_checksum=False)
            total_train_samples += max(1, hdr.n_h_rows - target_offset)
        est_steps = max(1, epochs * max(1, (total_train_samples + batch_size - 1) // batch_size))

        rng = np.random.default_rng(seed + 1)
        train_history: List[Dict[str, float]] = []
        best_val_bce = float("inf")
        best_state = None
        step_idx = 0

        for ep in range(epochs):
            shard_order = list(shards_by_split["train"])
            rng.shuffle(shard_order)
            ep_loss = 0.0
            ep_batches = 0
            for sp in shard_order:
                hdr, d = read_trace_shard(sp, verify_checksum=True)
                x_sh, y_sh, _ = build_aligned_xy_from_shard(d, hdr.h_stride, target_offset=target_offset)
                n_sh = int(x_sh.shape[0])
                if n_sh == 0:
                    continue
                perm = rng.permutation(n_sh)
                for s in range(0, n_sh, batch_size):
                    idx = perm[s : s + batch_size]
                    prog = min(1.0, step_idx / float(max(1, est_steps)))
                    cur_lr = lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
                    loss, grads = trainer.loss_and_grads(x_sh[idx], y_sh[idx], lw_flat)
                    trainer.step_adamw(grads, lr=cur_lr, weight_decay=weight_decay)
                    ep_loss += loss
                    ep_batches += 1
                    step_idx += 1
                assert_rss_within_cap(max_rss_gib, tag=f"cpu_train_ep{ep}")

            val_m = {"bce": 0.0, "recall@10": 0.0}
            if x_val.shape[0] > 0:
                val_acc = StreamingEvalAccum(ks=(10, 20, 32))
                for vs in range(0, x_val.shape[0], batch_size):
                    ve = min(x_val.shape[0], vs + batch_size)
                    vlg, _ = trainer.forward_and_cache(x_val[vs:ve])
                    val_acc.update(vlg.reshape(ve - vs, N_MOE_LAYERS, N_EXPERTS), y_val[vs:ve])
                val_m = val_acc.finalize()
                if val_m["bce"] < best_val_bce:
                    best_val_bce = val_m["bce"]
                    best_state = trainer.clone_weights()
            train_history.append(
                {
                    "epoch": float(ep + 1),
                    "train_loss": ep_loss / max(1, ep_batches),
                    "val_bce": float(val_m["bce"]),
                    "val_recall@10": float(val_m["recall@10"]),
                }
            )

        if best_state is not None:
            trainer.load_weights(best_state)
        ws_f32 = trainer.w_shared.copy()
        nw_f32 = trainer.norm_weight.copy()
        wr_f32 = trainer.w_route.reshape(N_MOE_LAYERS, N_EXPERTS, rank).copy()
        br_f32 = trainer.b_route.reshape(N_MOE_LAYERS, N_EXPERTS).copy()
        dev_label = "cpu"
        use_bf16 = False
    else:
        ws_f32, nw_f32, wr_f32, br_f32, train_history, dev_label = _train_rocm_eager_bf16(
            train_shards=shards_by_split["train"],
            x_val=x_val,
            y_val=y_val,
            emp_rates=emp_rates,
            rank=rank,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            target_offset=target_offset,
            early_layer_weight=early_layer_weight,
            seed=seed,
            max_rss_gib=max_rss_gib,
        )
        trainer = NumpyCrystalBallTrainer(dim=H_DIM, rank=rank, seed=seed)
        trainer.load_weights(
            (ws_f32, nw_f32, wr_f32.reshape(N_MOE_LAYERS * N_EXPERTS, rank), br_f32.reshape(N_MOE_LAYERS * N_EXPERTS))
        )
        use_bf16 = True

    # 3. Quantize to symmetric per-channel INT8 + export deterministic `crystalball_r256_int8.bin`
    nw_f16 = nw_f32.astype(np.float16)
    br_f16 = br_f32.astype(np.float16)
    ws_i8, ws_sc = quantize_per_channel_i8(ws_f32)
    wr_i8, wr_sc = quantize_per_channel_i8(wr_f32)

    hdr, file_bytes = pack_crystalball_bin(
        out_bin,
        w_shared_i8=ws_i8,
        w_shared_scale=ws_sc,
        norm_weight=nw_f16,
        w_route_i8=wr_i8,
        w_route_scale=wr_sc,
        b_route=br_f16,
        rms_eps=DEFAULT_RMS_EPS,
        theta_full=DEFAULT_THETA_FULL,
        theta_w1=DEFAULT_THETA_W1,
        lookahead=lookahead,
        stride_reentry=stride_tbl,
        think_snapshot=think_tbl,
    )

    # 4. Reload via zero-PyTorch CrystalBallHead & stream held-out OOS evaluation (tiny RAM!)
    head = CrystalBallHead.load(out_bin, verify_checksum=True, use_vnni=True)
    fp32_acc = StreamingEvalAccum(ks=(10, 20, 32))
    int8_acc = StreamingEvalAccum(ks=(10, 20, 32))
    base_acc = StreamingEvalAccum(ks=(10, 20, 32))
    base_log_odds = np.log(
        np.clip(emp_rates, 1e-4, 1.0 - 1e-4) / (1.0 - np.clip(emp_rates, 1e-4, 1.0 - 1e-4))
    ).astype(np.float32)

    dot_ab = 0.0
    norm_a2 = 0.0
    norm_b2 = 0.0
    abs_diff_sum = 0.0
    abs_diff_cnt = 0
    abs_diff_max = 0.0
    eval_bs = 256
    for s in range(0, x_test.shape[0], eval_bs):
        e = min(x_test.shape[0], s + eval_bs)
        bx = x_test[s:e]
        by = y_test[s:e]
        lg_fp32_flat, _ = trainer.forward_and_cache(bx)
        lg_fp32 = lg_fp32_flat.reshape(e - s, N_MOE_LAYERS, N_EXPERTS)
        lg_int8 = head.forward_logits(bx)
        lg_base = np.broadcast_to(base_log_odds[None, :, :], lg_fp32.shape)

        fp32_acc.update(lg_fp32, by)
        int8_acc.update(lg_int8, by)
        base_acc.update(lg_base, by)

        af = lg_fp32.astype(np.float64).ravel()
        bf = lg_int8.astype(np.float64).ravel()
        dot_ab += float(np.dot(af, bf))
        norm_a2 += float(np.dot(af, af))
        norm_b2 += float(np.dot(bf, bf))
        d_arr = np.abs(lg_fp32 - lg_int8)
        abs_diff_sum += float(d_arr.sum())
        abs_diff_cnt += int(d_arr.size)
        abs_diff_max = max(abs_diff_max, float(d_arr.max()))

    fp32_metrics = fp32_acc.finalize()
    int8_metrics = int8_acc.finalize()
    base_metrics = base_acc.finalize()
    union_metrics = evaluate_block_union_recall(head, x_test, y_test, block_k=16, theta_w1=DEFAULT_THETA_W1)
    parity_cos = float(dot_ab / (math.sqrt(norm_a2) * math.sqrt(norm_b2) + 1e-12))
    diff_mean = abs_diff_sum / max(1, abs_diff_cnt)
    diff_max = abs_diff_max

    sim_recall = float(max(int8_metrics["recall@20"], union_metrics["union_recall"]))
    sim_rows = [
        dataclasses.asdict(
            simulate_crystalball_nvme_stall(
                cache_hit_rate=hit,
                pred_recall=min(0.95, max(0.10, sim_recall)),
                expected_accepted=8.0,
                block_k=16,
                nvme_bw_gbs=5.20,
                slab_full_mib=slab_full_mib,
            )
        )
        for hit in (0.75, 0.85, 0.90)
    ]

    elapsed = time.perf_counter() - t0
    report: Dict[str, object] = {
        "device": dev_label,
        "bf16_autocast": use_bf16,
        "rank": rank,
        "out_bin": str(out_bin),
        "bin_bytes": file_bytes,
        "bin_mib": file_bytes / (1024.0 * 1024.0),
        "head_weight_ram_mib": head.weight_ram_bytes / (1024.0 * 1024.0),
        "head_backend": head.backend_name,
        "header_crc32c": f"{hdr.header_crc32c:08x}",
        "payload_crc32c": f"{hdr.payload_crc32c:08x}",
        "payload_sha256": hdr.payload_sha256.hex(),
        "with_aux_tables": with_aux_tables,
        "n_val_rows": int(x_val.shape[0]),
        "n_test_rows": int(x_test.shape[0]),
        "train_history": train_history,
        "baseline_empirical_test": base_metrics,
        "fp32_test": fp32_metrics,
        "int8_test": int8_metrics,
        "int8_block16_union_test": union_metrics,
        "fp32_vs_int8_parity": {
            "cosine": parity_cos,
            "mean_abs_diff": float(diff_mean),
            "max_abs_diff": float(diff_max),
        },
        "sim_nvme_stall_reduction": sim_rows,
        "slab_full_mib": float(slab_full_mib),
        "elapsed_sec": elapsed,
        "peak_rss_gib": process_hwm_gib(),
        "rss_gib": process_rss_gib(),
    }
    if report_json is not None:
        report_json.parent.mkdir(parents=True, exist_ok=True)
        report_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Eager-ROCm Crystal-Ball r=256 + Lookahead Trainer & INT8 Exporter (#1018)"
    )
    ap.add_argument(
        "--trace-dir",
        type=Path,
        default=Path("/home/q/Development/Scratch/trace_1m_v7"),
        help="Input NCTRACE2 shard directory",
    )
    ap.add_argument(
        "--out-bin",
        type=Path,
        default=Path("/home/q/Development/Scratch/trace_1m_v7/crystalball_r256_int8.bin"),
        help="Output deterministic CB1018V1 INT8 binary path",
    )
    ap.add_argument("--report-json", type=Path, default=None, help="Optional JSON metrics output")
    ap.add_argument("--rank", type=int, default=DEFAULT_RANK, choices=(128, 256, 512))
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--target-offset", type=int, default=1, help="Causal token offset (default 1)")
    ap.add_argument("--early-layer-weight", type=float, default=1.35)
    ap.add_argument("--no-aux-tables", action="store_true", help="Omit optional L+2..L+4/stride/think tables")
    ap.add_argument("--device", choices=("auto", "cpu", "rocm"), default="auto")
    ap.add_argument("--no-compile", action="store_true", default=True,
                    help="eager mode is mandatory for #1018 (torch.compile is banned at runtime); "
                         "flag accepted for turnkey CLI compatibility")
    ap.add_argument("--slab-full-mib", type=float, default=None,
                    help="mean full expert slab MiB for the #1073 NVMe simulator "
                         "(default: measured v7.nc16 TOC mean)")
    ap.add_argument("--seed", type=int, default=1018)
    ap.add_argument("--max-rss-gib", type=float, default=10.0)
    args = ap.parse_args(argv)

    rep = train_and_export(
        trace_dir=args.trace_dir,
        out_bin=args.out_bin,
        rank=args.rank,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        target_offset=args.target_offset,
        early_layer_weight=args.early_layer_weight,
        with_aux_tables=not args.no_aux_tables,
        device_req=args.device,
        seed=args.seed,
        max_rss_gib=args.max_rss_gib,
        slab_full_mib=(args.slab_full_mib if args.slab_full_mib is not None
                       else MEAN_FULL_SLAB_BYTES / (1024.0 * 1024.0)),
        report_json=args.report_json,
    )
    i8 = rep["int8_test"]
    bs = rep["baseline_empirical_test"]
    par = rep["fp32_vs_int8_parity"]
    print(
        f"[train_crystalball_1018] device={rep['device']} r={rep['rank']} "
        f"bin={rep['bin_mib']:.3f} MiB ram={rep['head_weight_ram_mib']:.3f} MiB ({rep['head_backend']}) "
        f"sha256={rep['payload_sha256'][:12]} "
        f"test_R@10={i8['recall@10']*100:.2f}% (base {bs['recall@10']*100:.2f}%) "
        f"R@20={i8['recall@20']*100:.2f}% P@10={i8['precision@10']*100:.2f}% "
        f"parity_cos={par['cosine']:.6f} wall={rep['elapsed_sec']:.2f}s rss={rep['peak_rss_gib']:.3f} GiB"
    )
    print("  #1073 NVMe stall simulation (5.20 GB/s thermal cap, E[acc]=8.0, K=16):")
    for row in rep["sim_nvme_stall_reduction"]:
        print(
            f"    hit={row['cache_hit_rate']*100:4.0f}% recall={row['pred_recall']*100:5.1f}%: "
            f"stall {row['base_stall_ms']:5.2f} -> {row['cb_stall_ms']:5.2f} ms (-{row['stall_reduction_pct']:4.1f}%), "
            f"{row['base_tok_s']:5.1f} -> {row['cb_tok_s']:5.1f} tok/s (+{row['tok_s_lift_pct']:4.1f}%)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
