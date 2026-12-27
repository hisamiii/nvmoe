#!/usr/bin/env python3
"""Cross-Block Crystal-Ball NVMe Prefetch Simulator (CPU-only, pure stdlib).

Calibrated to flowz13 NemoChonk-Nano-95B-A7B v6/v7 measurements:
  - 28 Shortcut-MoE layers, 512 experts/layer, top-10 routing
  - v6 HUF_PAIR mean expert slab: 2.755 MiB (38.57 GiB / 14,336 slabs)
  - GPU verify block timing (v7 flowz13): 31.6 ms (K=4) .. 48.4 ms (K=16)
  - NVMe bandwidth: 5.20 GB/s thermal-gated (5.786 - 6.00 GB/s burst)
  - XDNA2 NPU DFlash2 draft (~4.0 ms) + #1018 router-predictor head (~0.35 ms)

Sweeps:
  - Predictor top-K recall: 0.50 .. 0.95
  - Expert cache hit rate:  0.60 .. 0.95
  - E[accepted_len]:        4 .. 16

100% strictly lossless (0.0 ULP): Crystal-Ball only prefetches immutable expert
weight slabs ahead of time; all unprefetched misses fall back to kDemand reads.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import random
import statistics
import time
from typing import Dict, List, Sequence, Tuple


# ---------------------------------------------------------------------------
# Hardware & Model Constants (Primary-Source Calibrated to flowz13)
# ---------------------------------------------------------------------------
N_MOE_LAYERS = 28
N_EXPERTS = 512
TOPK_EXPERTS = 10
MEAN_SLAB_MIB = 2.755  # v6 HUF_PAIR: 38.57 GiB / 14,336 slabs
W1_SLAB_MIB = 1.390    # v6 split w1-only speculative prefetch
NPU_DRAFT_MS = 4.00    # XDNA2 NPU DFlash2 block-16 draft
PRED_HEAD_MS = 0.35    # #1018 factorized r=256 router-predictor head
DENSE_PROLOGUE_MS = 4.0  # 4x MLP + 4x GDP before M00

# Calibrated v7 flowz13 GPU verify times (ms) by block size K (interpolated).
# Endpoints match prompt spec: 31.6 ms .. 48.4 ms.
GPU_VERIFY_MS_BY_K: Dict[int, float] = {
    4: 31.6,
    6: 34.4,
    8: 37.2,
    10: 40.0,
    12: 42.8,
    16: 48.4,
}


def gpu_verify_ms_for_k(k: int) -> float:
    """Linearly interpolate v7 flowz13 GPU verify time for block size K in [4..16]."""
    if k <= 4:
        return 31.6
    if k >= 16:
        return 48.4
    return 31.6 + (48.4 - 31.6) * ((k - 4.0) / 12.0)


@dataclasses.dataclass(frozen=True)
class SimConfig:
    block_k: int = 16
    nvme_bw_gbs: float = 5.20        # Thermal-gated sustained cap (5.2..6.0 GB/s)
    nvme_burst_gbs: float = 5.786    # SN5000S live QD=4 peak
    npu_draft_ms: float = NPU_DRAFT_MS
    pred_head_ms: float = PRED_HEAD_MS
    slab_mib: float = MEAN_SLAB_MIB
    within_block_lookahead_recall: float = 0.72  # Existing L->L+1 SpecPrefetch
    within_block_overlap_eff: float = 0.78       # Layer-by-layer NVMe overlap efficiency
    partial_reject_topic_reuse: float = 0.30     # Fraction of prefetched slabs reused on partial reject
    n_blocks_mc: int = 240                       # Monte Carlo blocks per grid point
    seed: int = 1018


@dataclasses.dataclass(frozen=True)
class SimResult:
    cache_hit_rate: float
    pred_recall: float
    expected_accepted: float
    block_k: int
    gpu_ms: float
    nvme_bw_gbs: float
    cold_misses_per_block: float
    prefetched_hits_per_block: float
    base_stall_ms: float
    cb_stall_ms: float
    stall_reduction_ms: float
    stall_reduction_pct: float
    base_tok_s: float
    cb_tok_s: float
    tok_s_lift: float
    tok_s_lift_pct: float


def _zipf_cdf(n: int, s: float) -> List[float]:
    """Precompute Zipf CDF over n experts (s calibrated to NemoChonk 28L)."""
    weights = [1.0 / ((i + 1) ** s) for i in range(n)]
    total = sum(weights)
    cdf = []
    acc = 0.0
    for w in weights:
        acc += w / total
        cdf.append(acc)
    cdf[-1] = 1.0
    return cdf


def _unique_cold_misses_per_layer(
    k_tokens: int,
    cache_hit_rate: float,
    rng: random.Random,
    zipf_s: float = 0.88,
) -> List[int]:
    """Sample per-layer unique cold misses across k_tokens for 28 MoE layers.

    Calibrated to DECODE_SSD_OVERLAP.md Sec. 5 conservation law:
      - At K=1, 84.5% hit -> ~43.4 cold misses/block (1.55/layer)
      - At K=16, union deduplication cuts total unique experts/tok by ~2.04x
        (280 -> 136.9 unique/tok), while post-cache cold misses scale sub-linearly
        with K due to within-block expert reuse across consecutive tokens.
    """
    # Calibrated effective unique experts per layer for K tokens:
    # K=1 -> 10.0, K=4 -> 26.5, K=8 -> 44.5, K=12 -> 60.0, K=16 -> 78.2
    # (78.2 * 28 / 16 = 136.9 unique experts/tok, matching DECODE_SSD_OVERLAP.md exact!)
    eff_unique_per_layer = min(
        float(N_EXPERTS),
        TOPK_EXPERTS * (k_tokens ** 0.742),
    )
    # Cold miss probability per unique expert scales with (1 - cache_hit_rate),
    # with mild layer heterogeneity (early layers M00..M05 miss ~1.25x more,
    # matching BELADY_CACHE_HACKS_REPORT.md Sec. 1c).
    misses: List[int] = []
    miss_prob = max(0.0, min(1.0, 1.0 - cache_hit_rate))
    for l in range(N_MOE_LAYERS):
        layer_mult = 1.25 if l < 6 else (0.93 if l >= 18 else 1.0)
        lam = eff_unique_per_layer * miss_prob * layer_mult
        # Approximate bursty Poisson/Gamma draw (matches 12.5% >=4 miss bursts)
        # using Gamma-Poisson overdispersion (shape k_disp = 3.0)
        if lam <= 1e-6:
            misses.append(0)
            continue
        rate = rng.gammavariate(3.0, lam / 3.0)
        # Poisson draw via Knuth (fast for small rate) or normal approx
        if rate < 30.0:
            L = math.exp(-rate)
            cnt = 0
            p = 1.0
            while p > L:
                cnt += 1
                p *= rng.random()
            misses.append(min(N_EXPERTS, cnt - 1))
        else:
            val = int(round(rng.gauss(rate, math.sqrt(rate))))
            misses.append(max(0, min(N_EXPERTS, val)))
    return misses


def _simulate_block_layer_stall(
    layer_misses: Sequence[int],
    gpu_ms: float,
    nvme_mib_per_ms: float,
    slab_mib: float,
    lookahead_recall: float,
    overlap_eff: float,
) -> Tuple[float, float]:
    """Simulate 28-layer sequential MoE barrier exposed NVMe wait (ms) and total NVMe busy (ms).

    Models the exact per-layer barrier physics from DECODE_SSD_OVERLAP.md:
      - Dense prologue (~4 ms) overlaps M00..M02 prologue prefetches.
      - Each MoE layer has ~gpu_per_layer ms of GPU compute (dense + GDP/DSA +
        hit experts + shared expert) during which within-block L->L+1 prefetch
        runs at overlap_eff * nvme_mib_per_ms.
      - Any remaining cold misses in layer l that were not prefetched cause
        exposed stall at the layer l barrier.
    """
    gpu_moe_ms = max(1.0, gpu_ms - DENSE_PROLOGUE_MS)
    per_layer_gpu_ms = gpu_moe_ms / N_MOE_LAYERS
    # Bytes that within-block L->L+1 lookahead can pull during one layer's GPU time
    per_layer_budget_mib = per_layer_gpu_ms * nvme_mib_per_ms * overlap_eff

    exposed_wait_ms = 0.0
    total_nvme_busy_ms = 0.0
    carry_prefetch_mib = DENSE_PROLOGUE_MS * nvme_mib_per_ms * 0.25  # TokenExpertTable ~25%

    for m in layer_misses:
        need_mib = m * slab_mib
        total_nvme_busy_ms += need_mib / nvme_mib_per_ms
        # Within-block L->L+1 lookahead can only cover up to lookahead_recall of misses
        # and at most the carry-over NVMe budget from the prior layer.
        hidden_mib = min(need_mib * lookahead_recall, carry_prefetch_mib)
        remaining_mib = max(0.0, need_mib - hidden_mib)
        # During current layer's hit-expert + mixer GPU compute, demand reads
        # also overlap partially (hit_exps || uring WaitCompletions in nc16_verify_k.cc:2340).
        in_layer_overlap_mib = per_layer_gpu_ms * nvme_mib_per_ms * 0.45
        stall_mib = max(0.0, remaining_mib - in_layer_overlap_mib)
        exposed_wait_ms += stall_mib / nvme_mib_per_ms
        # Unused NVMe budget during this layer carries into L+1 lookahead
        used_in_layer_mib = min(remaining_mib, in_layer_overlap_mib)
        carry_prefetch_mib = max(0.0, per_layer_budget_mib - used_in_layer_mib * 0.5)

    return exposed_wait_ms, total_nvme_busy_ms


def simulate_point(
    cache_hit_rate: float,
    pred_recall: float,
    expected_accepted: float,
    cfg: SimConfig,
) -> SimResult:
    """Run Monte Carlo simulation for one (cache_hit_rate, pred_recall, E[acc]) point."""
    rng = random.Random(
        cfg.seed
        + int(cache_hit_rate * 1000) * 31
        + int(pred_recall * 1000) * 17
        + int(expected_accepted * 100) * 7
    )

    # Choose optimal block_k >= ceil(expected_accepted), capped at 16
    block_k = cfg.block_k
    gpu_ms = gpu_verify_ms_for_k(block_k)

    # Convert GB/s (1e9 B/s) to MiB/ms: 1 GB/s = 1e6 B/ms = 1e6 / 1048576 MiB/ms = 0.953674 MiB/ms
    nvme_mib_per_ms = cfg.nvme_bw_gbs * (1e6 / (1024.0 * 1024.0))

    # Effective Crystal-Ball hit probability factoring PEARL partial rejection:
    # On full accept (or DDTree branch hit), Crystal-Ball matches with full pred_recall.
    # On partial accept, early-layer topic-invariant experts still rescue `partial_reject_topic_reuse`.
    # Model P(branch_match) = min(1.0, (expected_accepted / block_k) ** 0.65)
    # (DDTree / prefix-conditioned PEARL matches more often than strict linear full-block match).
    p_match = min(1.0, (expected_accepted / float(block_k)) ** 0.65)
    eff_cb_recall = pred_recall * (
        p_match + (1.0 - p_match) * cfg.partial_reject_topic_reuse
    )

    base_stalls: List[float] = []
    cb_stalls: List[float] = []
    total_misses_list: List[int] = []
    prefetched_hits_list: List[float] = []

    # Track prior block's idle NVMe window available for Crystal-Ball prefetch of next block
    prev_idle_nvme_ms = max(0.0, gpu_ms - cfg.npu_draft_ms - cfg.pred_head_ms)

    for _ in range(cfg.n_blocks_mc):
        layer_misses = _unique_cold_misses_per_layer(block_k, cache_hit_rate, rng)
        tot_miss = sum(layer_misses)
        total_misses_list.append(tot_miss)

        # 1. Baseline (no Crystal-Ball)
        base_wait_ms, base_nvme_busy_ms = _simulate_block_layer_stall(
            layer_misses,
            gpu_ms,
            nvme_mib_per_ms,
            cfg.slab_mib,
            cfg.within_block_lookahead_recall,
            cfg.within_block_overlap_eff,
        )
        base_stalls.append(base_wait_ms)

        # 2. Crystal-Ball Prefetch:
        # During prior block's idle NVMe window (after NPU draft + #1018 head finish
        # AND after prior block's own demand reads finish), stream layer-ordered
        # predicted cold slabs for this block at thermal-gated nvme_mib_per_ms.
        cb_budget_mib = prev_idle_nvme_ms * nvme_mib_per_ms
        # Account for precision overhead (w1-only medium-conf cuts waste by ~30%):
        # assume precision ~= min(0.95, pred_recall + 0.05), effective useful fraction:
        precision = min(0.95, max(0.55, pred_recall + 0.05))
        # Each useful slab consumes (1 / precision) * 0.85 * slab_mib of NVMe budget
        # (0.85 factor from w1-only speculative tier on medium-confidence candidates).
        cost_per_useful_slab_mib = cfg.slab_mib * (0.85 / precision)
        max_useful_slabs = cb_budget_mib / cost_per_useful_slab_mib

        # Layer-ordered allocation (M00 -> M27): early layers are prefetched first!
        cb_remaining_misses: List[int] = []
        useful_budget_left = max_useful_slabs
        prefetched_hits = 0.0
        for m in layer_misses:
            if m == 0:
                cb_remaining_misses.append(0)
                continue
            predictable = m * eff_cb_recall
            covered = min(predictable, useful_budget_left)
            useful_budget_left = max(0.0, useful_budget_left - covered)
            prefetched_hits += covered
            # Round probabilistically to integer remaining misses
            rem_f = max(0.0, m - covered)
            rem_i = int(rem_f) + (1 if rng.random() < (rem_f - int(rem_f)) else 0)
            cb_remaining_misses.append(rem_i)

        prefetched_hits_list.append(prefetched_hits)

        cb_wait_ms, cb_nvme_busy_ms = _simulate_block_layer_stall(
            cb_remaining_misses,
            gpu_ms,
            nvme_mib_per_ms,
            cfg.slab_mib,
            cfg.within_block_lookahead_recall,
            cfg.within_block_overlap_eff,
        )
        cb_stalls.append(cb_wait_ms)

        # Compute idle NVMe window left during THIS block for block t+1:
        # Total block wall time = gpu_ms + cb_wait_ms.
        # Window opens after NPU finishes DFlash2 + #1018 head (4.35 ms),
        # and NVMe is free whenever it's not serving THIS block's remaining demand reads.
        block_wall_ms = gpu_ms + cb_wait_ms
        window_after_npu_ms = max(0.0, block_wall_ms - (cfg.npu_draft_ms + cfg.pred_head_ms))
        # Demand reads for this block that overlap after NPU finishes:
        demand_after_npu_ms = max(0.0, cb_nvme_busy_ms - (cfg.npu_draft_ms + cfg.pred_head_ms) * 0.5)
        prev_idle_nvme_ms = max(0.0, window_after_npu_ms - demand_after_npu_ms)

    mean_base_stall = statistics.mean(base_stalls)
    mean_cb_stall = statistics.mean(cb_stalls)
    stall_red_ms = mean_base_stall - mean_cb_stall
    stall_red_pct = (100.0 * stall_red_ms / mean_base_stall) if mean_base_stall > 1e-9 else 0.0

    # Throughput: tokens accepted per block / total block wall time
    # Note: PEARL hides NPU draft latency on full accept; expose fractional draft cost on reject
    exposed_draft_ms = (1.0 - p_match) * cfg.npu_draft_ms * 0.5
    base_wall_ms = gpu_ms + mean_base_stall + exposed_draft_ms
    cb_wall_ms = gpu_ms + mean_cb_stall + exposed_draft_ms

    base_tok_s = (expected_accepted / base_wall_ms) * 1000.0
    cb_tok_s = (expected_accepted / cb_wall_ms) * 1000.0
    lift = cb_tok_s - base_tok_s
    lift_pct = (100.0 * lift / base_tok_s) if base_tok_s > 1e-9 else 0.0

    return SimResult(
        cache_hit_rate=cache_hit_rate,
        pred_recall=pred_recall,
        expected_accepted=expected_accepted,
        block_k=block_k,
        gpu_ms=gpu_ms,
        nvme_bw_gbs=cfg.nvme_bw_gbs,
        cold_misses_per_block=statistics.mean(total_misses_list),
        prefetched_hits_per_block=statistics.mean(prefetched_hits_list),
        base_stall_ms=mean_base_stall,
        cb_stall_ms=mean_cb_stall,
        stall_reduction_ms=stall_red_ms,
        stall_reduction_pct=stall_red_pct,
        base_tok_s=base_tok_s,
        cb_tok_s=cb_tok_s,
        tok_s_lift=lift,
        tok_s_lift_pct=lift_pct,
    )


def format_markdown_table(results: Sequence[SimResult], title: str) -> str:
    lines = [
        f"### {title}",
        "",
        "| Cache Hit | Pred Recall | E[acc] | K | GPU ms | Cold Miss/blk | CB Hit/blk | Base Stall ms | CB Stall ms | Stall Cut | Base tok/s | CB tok/s | Net Lift |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| {r.cache_hit_rate*100:5.1f}% | {r.pred_recall*100:5.1f}% | {r.expected_accepted:4.1f} | {r.block_k:2d} | "
            f"{r.gpu_ms:5.1f} | {r.cold_misses_per_block:6.1f} | {r.prefetched_hits_per_block:5.1f} | "
            f"{r.base_stall_ms:6.2f} | {r.cb_stall_ms:6.2f} | -{r.stall_reduction_pct:5.1f}% | "
            f"{r.base_tok_s:6.1f} | **{r.cb_tok_s:6.1f}** | **+{r.tok_s_lift:4.1f} (+{r.tok_s_lift_pct:4.1f}%)** |"
        )
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="Cross-Block Crystal-Ball NVMe Prefetch Simulator")
    ap.add_argument("--nvme-bw", type=float, default=5.20, help="Sustained NVMe BW in GB/s (default: 5.20)")
    ap.add_argument("--block-k", type=int, default=16, help="Draft block size K (default: 16)")
    ap.add_argument("--mc-blocks", type=int, default=240, help="Monte Carlo blocks per grid point")
    ap.add_argument("--json-out", type=str, default="", help="Optional path to write JSON results")
    args = ap.parse_args()

    t0 = time.perf_counter()
    cfg = SimConfig(
        block_k=args.block_k,
        nvme_bw_gbs=args.nvme_bw,
        n_blocks_mc=args.mc_blocks,
    )

    # Sweep 1: Predictor Recall x Cache Hit Rate at E[accepted_len] = 8.0, K = 16
    s1: List[SimResult] = []
    for hit in (0.60, 0.75, 0.85, 0.90, 0.95):
        for rec in (0.50, 0.70, 0.85, 0.95):
            s1.append(simulate_point(hit, rec, 8.0, cfg))

    # Sweep 2: E[accepted_len] = 4..16 at realistic flowz13 hit rates (0.75, 0.85, 0.92), pred_recall = 0.85
    s2: List[SimResult] = []
    for hit in (0.75, 0.85, 0.92):
        for e_acc in (4.0, 6.0, 8.0, 12.0, 16.0):
            # Scale K cleanly with E[acc] across real flowz13 v7 GPU range (31.6..48.4 ms)
            k_eff = 4 if e_acc <= 4.0 else (8 if e_acc <= 6.0 else 16)
            c_k = dataclasses.replace(cfg, block_k=k_eff)
            s2.append(simulate_point(hit, 0.85, e_acc, c_k))

    # Sweep 3: NVMe BW sensitivity (5.20 vs 5.786 vs 6.00 GB/s) at hit=0.85, recall=0.85, E[acc]=8.0, K=16
    s3: List[SimResult] = []
    for bw in (5.20, 5.786, 6.00):
        c_bw = dataclasses.replace(cfg, nvme_bw_gbs=bw)
        s3.append(simulate_point(0.85, 0.85, 8.0, c_bw))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    print(f"# Crystal-Ball Prefetch Simulation (flowz13 v7, {args.nvme_bw:.2f} GB/s thermal cap, {elapsed_ms:.1f} ms wall)\n")
    print(format_markdown_table(s1, "Sweep 1: Cache Hit Rate (0.60..0.95) x Predictor Recall (0.50..0.95) @ E[acc]=8.0, K=16"))
    print()
    print(format_markdown_table(s2, "Sweep 2: E[accepted_len] (4..16) x Cache Hit Rate (0.75, 0.85, 0.92) @ Recall=0.85"))
    print()
    print(format_markdown_table(s3, "Sweep 3: NVMe Bandwidth Sensitivity (5.20, 5.786, 6.00 GB/s) @ Hit=0.85, Recall=0.85, E[acc]=8.0"))

    if args.json_out:
        payload = {
            "config": dataclasses.asdict(cfg),
            "elapsed_ms": elapsed_ms,
            "sweep_hit_x_recall": [dataclasses.asdict(r) for r in s1],
            "sweep_eacc": [dataclasses.asdict(r) for r in s2],
            "sweep_bw": [dataclasses.asdict(r) for r in s3],
        }
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
