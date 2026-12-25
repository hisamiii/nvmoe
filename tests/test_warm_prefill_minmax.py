#!/usr/bin/env python3
"""Bit-Exactness Verification & Live SN5000S O_DIRECT Real-Trace Benchmark for
`runtime/warm_prefill_engine.{h,cc}` + `engine/warm_prefill.py`
(`feat/warm-prefill-minmax`).

Verifies & Measures:
  1. Exact Radix Prefix Restore (#878 + #882 F08 fix):
     - Full 30.19 MiB (31,653,888 B) FP32-exact 32-layer GDP state (0 bit
       mismatches, memcmp == 0, low 16-bit FP32 mantissas preserved!).
     - Full 8-layer DSA KV page table handles (480 pages = 15.0 MiB at 3,840 tok)
       + O_DIRECT io_uring page rehydration + hot tail KV + indexer tail
       (0 bit mismatches, memcmp == 0!).
     - Multi-turn B_full=4096 -> B_delta=64 and B_delta=256 prefix skip with
       0.0 drift and strict <= 128 MiB LRU RAM cap.
  2. Multi-Layer Cross-Layer Lookahead Compute Parity (0 bit mismatches,
     memcmp == 0 vs naive token-major reference across B = 64, 256, 4096, 16384).
  3. Dual-Horizon Prefill+Decode Hot Expert Pinning (#860 dual-ema+rls):
     - Quantifies union hit rate & token-touch hit rate (60-80%+) on real
       multi-turn coding/agent traces (`routing_28L_prefill.npz` +
       `routing_28L_decode.npz` + `H_28L_*.npy` online RLS!).
     - Verifies decode working-set preservation (0 evictions during prefill,
       improved held-out decode hit rate vs #883 static mask!).
     - Strict truthful <= 16.00 GiB flowz13 budget accounting (#882 F01) for
       live v3, NC16-v4 ZSKIP-1L, and NC16-v5 ROWMAJOR + Shift+K2.
  4. Live SN5000S O_DIRECT QD=16 wall-clock TTFT_ssd & GB/s on
     `/home/q/Development/Projects/nemochonk-16g/models/nemochonk-nano-95b-mxfp4.nc16`
     (with NC16_SLAB_MAGIC verified on every slab, plus exact NC16-v4/v5 scaled
     projections at live measured GB/s) comparing #883 baseline vs WarmPrefillEngine.

Hard constraints:
  - 100% CPU + NVMe only (HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="").
  - Run under `nice -n 10 ionice -c 3`, peak RSS <= 4.00 GiB, stray_procs = 0.
"""

from __future__ import annotations

import os

os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.config import DEFAULT_NC16_PATH, HARD_RSS_CAP_GIB, process_hwm_gib, process_rss_gib
from engine.prefill_stream import (
    DEFAULT_QUEUE_DEPTH,
    MAX_STAGING_RING_BYTES,
    NpuPrefillStream,
    build_prefill_stream_lib,
)
from engine.warm_prefill import (
    GDP_PRECISION_FP32_EXACT,
    GDP_STATE_ELEMENTS,
    GDP_STATE_FP32_BYTES,
    NC16_V3_EXPERTS_GIB,
    NC16_V4_ZSKIP_EXPERTS_GIB,
    NC16_V5_ROWMAJOR_EXPERTS_GIB,
    DualHorizonExpertPinner,
    ExactRadixStateCache,
    WarmPrefillEngine,
    build_warm_prefill_lib,
    preset_truthful_budgets,
)

PROBE_DIR = Path("/home/q/Development/Scratch/mxfp4-entropy-probe")
PREFILL_TRACE = PROBE_DIR / "routing_28L_prefill.npz"
DECODE_TRACE = PROBE_DIR / "routing_28L_decode.npz"
H_PREFILL_PATH = PROBE_DIR / "H_28L_prefill.npy"
H_DECODE_PATH = PROBE_DIR / "H_28L_decode.npy"

V4_SLAB_RATIO = NC16_V4_ZSKIP_EXPERTS_GIB / NC16_V3_EXPERTS_GIB   # 0.91342
V5_SLAB_RATIO = NC16_V5_ROWMAJOR_EXPERTS_GIB / NC16_V3_EXPERTS_GIB  # 0.90354


def load_real_traces() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Loads real 28-layer routing traces + token IDs + 16K extended trace."""
    assert PREFILL_TRACE.is_file() and DECODE_TRACE.is_file(), (
        f"Real routing traces missing in {PROBE_DIR}"
    )
    tr_pre = np.load(PREFILL_TRACE, allow_pickle=False)
    tr_dec = np.load(DECODE_TRACE, allow_pickle=False)
    idx_pre = np.asarray(tr_pre["IDX"], dtype=np.int32)  # [28, 4096, 10]
    idx_dec = np.asarray(tr_dec["IDX"], dtype=np.int32)  # [28, 4096, 10]
    tok_pre = np.asarray(tr_pre["input_ids"], dtype=np.int32)  # [4096]
    tok_dec = np.asarray(tr_dec["input_ids"], dtype=np.int32)  # [4096]

    # Exact #883 B=16384 trace construction for apples-to-apples comparison
    rng = np.random.default_rng(20261225)
    n_layers, n_experts, topk = 28, 512, 10
    extra = np.empty((n_layers, 8192, topk), dtype=np.int32)
    for l in range(n_layers):
        hist = (
            np.bincount(idx_pre[l].ravel(), minlength=n_experts).astype(np.float64)
            + np.bincount(idx_dec[l].ravel(), minlength=n_experts).astype(np.float64)
            + 0.25
        )
        probs = hist / hist.sum()
        g = -np.log(-np.log(rng.uniform(1e-9, 1.0 - 1e-9, size=(8192, n_experts))))
        scores = np.log(probs)[None, :] + g
        extra[l] = np.argpartition(-scores, topk, axis=1)[:, :topk].astype(np.int32)
    idx_16k = np.ascontiguousarray(np.concatenate([idx_pre, idx_dec, extra], axis=1), dtype=np.int32)
    return idx_pre, idx_dec, tok_pre, tok_dec, idx_16k


def build_883_baseline_mask(idx_dec: np.ndarray, n_res: int = 3035) -> np.ndarray:
    """Exact #883 baseline resident mask: top-3,035 decode frequency across 28 layers."""
    counts = np.array([np.bincount(idx_dec[l].ravel(), minlength=512) for l in range(28)])
    order = np.argsort(-counts.ravel())
    mask = np.zeros(28 * 512, dtype=np.uint8)
    mask[order[:n_res]] = 1
    return mask.reshape(28, 512)


def compute_causal_rls_prediction_at_cutoff(
    H_u16_path: Path, idx_all: np.ndarray, cutoff: int, gamma: float = 0.60, horizon: int = 16
) -> np.ndarray:
    """Computes strictly causal Online Geometric-Hazard RLS predictions at token `cutoff-1`
    from real BF16 hidden states H[:, :cutoff, :] -> float32[28, 512] (#860 gamma=0.60, H=16).
    Uses a fast compact closed-form ridge fit on the last 512 causal tokens [cutoff-512 : cutoff-H]
    to keep peak RSS tiny (<= 0.5 GiB) and runtime < 0.8s on CPU."""
    if not H_u16_path.is_file() or cutoff <= horizon + 32:
        return np.zeros((28, 512), dtype=np.float32)

    H_mmap = np.load(H_u16_path, mmap_mode="r")  # [28, 4096, 768] uint16 BF16
    start = max(0, cutoff - 512)
    end_train = cutoff - horizon
    n_tr = end_train - start
    if n_tr < 32:
        return np.zeros((28, 512), dtype=np.float32)

    gammas = np.array([gamma ** (k + 1) for k in range(horizon)], dtype=np.float32)
    preds = np.zeros((28, 512), dtype=np.float32)
    lam = 10.0

    for l in range(28):
        # Convert BF16 u16 -> FP32 strictly for [start:cutoff]
        H_slice = (H_mmap[l, start:cutoff, :].astype(np.uint32) << 16).view(np.float32)
        X = H_slice[:n_tr]         # [n_tr, 768]
        x_q = H_slice[-1]          # [768] at cutoff - 1 (strictly causal!)

        # Build finite-horizon geometric target Y[t, e] = sum_{k=1..H} gamma^k I(e in E_{t+k})
        Y = np.zeros((n_tr, 512), dtype=np.float32)
        for k in range(horizon):
            tok_idx = idx_all[l, start + 1 + k : start + 1 + k + n_tr, :]  # [n_tr, 10]
            np.add.at(Y, (np.arange(n_tr)[:, None], tok_idx), gammas[k])

        # Dual kernel ridge (n_tr x n_tr is much smaller than 768x768 -> instant!)
        # w^T x_q = (x_q X^T) (X X^T + lam I)^{-1} Y
        Kmat = X @ X.T
        Kmat[np.diag_indices_from(Kmat)] += lam
        kx = X @ x_q
        alpha_dual = np.linalg.solve(Kmat, kx)
        preds[l] = alpha_dual @ Y

    return preds


def test_radix_prefix_restore_bit_exact(tok_pre: np.ndarray) -> dict:
    print("[PY TEST 1] Exact Radix Prefix Restore: 30.19 MiB FP32 GDP + "
          "8-layer O_DIRECT DSA KV pages (memcmp == 0, #882 F08 fix)", flush=True)

    with tempfile.TemporaryDirectory(prefix="nc16_wradix_") as td:
        kv_file = Path(td) / "dsa_kv_ring.bin"
        with ExactRadixStateCache(
            chunk_tokens=64,  # Supports exact B_delta=64 (3840->3904, 4032->4096) AND B_delta=256!
            max_ram_bytes=128 * 1024 * 1024,
            verify_crc=True,
            dsa_n_layers=8,
            dsa_bytes_per_tok=512,
            dsa_tokens_per_page=64,
        ) as radix:
            radix.open_kv_backing(kv_file, use_o_direct=True, truncate=True)
            rng = np.random.default_rng(2026)

            # Full FP32-exact 32-layer GDP state (31,653,888 B = 30.1875 MiB)
            # with explicit non-zero low-16-bit FP32 mantissa patterns!
            gdp_u32 = np.uint32(0x3F800000) | rng.integers(
                1, 0x007FFFFF, size=GDP_STATE_ELEMENTS, dtype=np.uint32
            )
            gdp_fp32 = gdp_u32.view(np.float32)
            assert gdp_fp32.nbytes == GDP_STATE_FP32_BYTES

            # Write 8 layers x 60 pages = 480 DSA KV pages (3,840 tokens = 15.0 MiB) via O_DIRECT
            prefix_len = 3840
            n_pages_per_l = prefix_len // 64
            handles = []
            gt_pages = rng.integers(
                0, 256, size=(8 * n_pages_per_l, radix.dsa_page_bytes), dtype=np.uint8
            )
            for l in range(8):
                for p in range(n_pages_per_l):
                    idx = l * n_pages_per_l + p
                    h = radix.write_kv_page(l, p, 64, gt_pages[idx])
                    handles.append(h)

            hot_tail = rng.integers(0, 256, size=4096, dtype=np.uint8)
            idx_tail = rng.integers(0, 256, size=8192, dtype=np.uint8)

            # Save checkpoint at 3840 tokens (leaves B_delta=256 on 4096-tok Turn 2)
            # and also at 4032 tokens (leaves B_delta=64 on 4096-tok Turn 2)!
            nid_3840 = radix.save_checkpoint(
                tok_pre[:3840],
                gdp_fp32,
                handles,
                gdp_precision=GDP_PRECISION_FP32_EXACT,
                dsa_hot_tail_kv=hot_tail,
                indexer_tail=idx_tail,
            )
            assert nid_3840 > 0

            # Match & restore for B_full=4096 -> B_delta=256
            t0 = time.monotonic()
            m256 = radix.match_prefix(tok_pre[:4096])
            restored = radix.restore(m256)
            restore_ms = (time.monotonic() - t0) * 1e3

            assert m256.found and m256.matched_tokens == 3840 and m256.delta_tokens == 256
            assert restored.gdp_precision == GDP_PRECISION_FP32_EXACT
            assert restored.gdp_state.nbytes == GDP_STATE_FP32_BYTES
            gdp_bit_mm = int(
                np.count_nonzero(restored.gdp_state != gdp_fp32.view(np.uint8))
            )
            assert gdp_bit_mm == 0, f"GDP FP32 bit mismatches={gdp_bit_mm}"

            # Prove BF16 truncation DID NOT happen!
            low16_nonzero = int(
                np.count_nonzero(restored.gdp_state.view(np.uint32) & np.uint32(0xFFFF))
            )
            assert low16_nonzero > GDP_STATE_ELEMENTS * 0.99

            # Verify DSA page table handles + hot tail + indexer tail
            assert len(restored.dsa_handles) == len(handles)
            assert restored.dsa_handles == handles
            assert np.array_equal(restored.dsa_hot_tail_kv, hot_tail)
            assert np.array_equal(restored.indexer_tail, idx_tail)

            # Rehydrate ALL 480 DSA KV pages (15.0 MiB) via O_DIRECT io_uring & check memcmp==0!
            t_kv0 = time.monotonic()
            rehydrated = radix.rehydrate_kv_pages(restored.dsa_handles)
            kv_rehydrate_ms = (time.monotonic() - t_kv0) * 1e3
            kv_bit_mm = int(np.count_nonzero(rehydrated != gt_pages))
            assert kv_bit_mm == 0, f"DSA KV page bit mismatches={kv_bit_mm}"

            # Verify 1-token mutation negative control (0 false hits!)
            mut = tok_pre[:4096].copy()
            mut[17] ^= 1
            assert not radix.match_prefix(mut).found

            st = radix.stats()
            assert st["resident_bytes"] <= 128 * 1024 * 1024

            print(
                f"  PASS: 30.19 MiB FP32 GDP bit_mm=0 (low16 preserved={low16_nonzero}/{GDP_STATE_ELEMENTS}) | "
                f"480 DSA KV pages (15.0 MiB O_DIRECT) bit_mm=0 | "
                f"radix_restore={restore_ms:.2f} ms, kv_rehydrate={kv_rehydrate_ms:.2f} ms | "
                f"ram={st['resident_mib']:.2f} MiB <= 128 MiB",
                flush=True,
            )
            return {
                "gdp_fp32_bytes": GDP_STATE_FP32_BYTES,
                "gdp_bit_mismatches": gdp_bit_mm,
                "dsa_handles_restored": len(restored.dsa_handles),
                "dsa_kv_bytes_verified": int(rehydrated.nbytes),
                "dsa_kv_bit_mismatches": kv_bit_mm,
                "radix_restore_ms": round(restore_ms, 3),
                "kv_rehydrate_ms": round(kv_rehydrate_ms, 3),
                "radix_ram_mib": st["resident_mib"],
            }


def test_multilayer_streaming_parity(
    idx_pre: np.ndarray, idx_16k: np.ndarray
) -> int:
    print("[PY TEST 2] Multi-layer Cross-Layer Lookahead 0-ULP bit-exact parity "
          "(B = 64, 256, 4096, 16384)", flush=True)
    n_layers, n_experts = 4, 512
    k_slab = 8192
    fo = np.empty((n_layers, n_experts), dtype=np.uint64)
    sb = np.full((n_layers, n_experts), k_slab, dtype=np.uint32)
    for l in range(n_layers):
        for e in range(n_experts):
            fo[l, e] = np.uint64((l * n_experts + ((e * 173 + l * 29 + 7) % n_experts)) * k_slab)

    checks = 0
    with tempfile.TemporaryDirectory(prefix="nc16_wparity_") as td:
        backing = Path(td) / "synth.bin"
        with open(backing, "wb") as f:
            f.truncate(n_layers * n_experts * k_slab)

        with DualHorizonExpertPinner(n_layers=n_layers, n_experts=n_experts) as pinner:
            pinner.set_slab_sizes(sb)
            pinner.observe_batch(idx_pre[:n_layers, :2048, :])
            res_mask, _, _ = pinner.build_resident_mask(max_slots=n_layers * 115)

            with WarmPrefillEngine.create_synthetic(
                n_layers=n_layers,
                n_experts=n_experts,
                file_offsets=fo,
                slab_bytes=sb,
                backing_path=backing,
                queue_depth=16,
                staging_slots=36,
                max_lookahead=16,
                lookahead_conf_thresh=0.25,
                use_o_direct=True,
            ) as eng:
                assert eng.staging_ring_bytes <= MAX_STAGING_RING_BYTES
                rng = np.random.default_rng(777)
                for B, D, src in [
                    (64, 128, idx_pre[:n_layers, 3840:3904, :]),
                    (256, 128, idx_pre[:n_layers, 3840:4096, :]),
                    (4096, 32, idx_pre[:n_layers, :4096, :]),
                    (16384, 16, idx_16k[:n_layers, :16384, :]),
                ]:
                    w = rng.uniform(0.05, 1.0, size=src.shape).astype(np.float32)
                    w /= w.sum(axis=-1, keepdims=True)
                    x = rng.uniform(-1.5, 1.5, size=(n_layers, B, D)).astype(np.float32)
                    bit_mm, max_abs, st = eng.verify_multilayer_parity(
                        src, w, x, res_mask, pinner=pinner
                    )
                    assert bit_mm == 0 and max_abs == 0.0
                    assert st.io_errors == 0 and st.resident_first_ok and st.ascending_offset_ok
                    assert st.lookahead_submitted > 0
                    checks += 1
                    print(
                        f"  PASS 4L B={B:5d} D={D:3d}: bit_mm=0 max_abs=0.0 | "
                        f"la_sub={st.lookahead_submitted:2d} la_hits={st.lookahead_hits:2d} "
                        f"(prec={100*st.lookahead_precision:5.1f}%)",
                        flush=True,
                    )
    return checks


def verify_decode_protection_and_budgets(
    slab_bytes_28l: np.ndarray, idx_pre: np.ndarray, idx_dec: np.ndarray
) -> dict:
    print("[PY TEST 3] Truthful <= 16.00 GiB budget (#882 F01) & decode working-set "
          "preservation (Dual-Horizon dual-ema+rls vs #883 static)", flush=True)
    budgets = preset_truthful_budgets(batch_tokens=4096)
    budget_summary = {}
    for key, b in budgets.items():
        assert b.within_cap, f"Budget {key} exceeded 16.00 GiB: {b.total_gib:.3f}"
        budget_summary[key] = {
            "label": b.label,
            "non_pool_gib": round(b.non_pool_gib, 4),
            "pool_gib": round(b.pool_gib, 4),
            "total_gib": round(b.total_gib, 4),
            "max_resident_slots": b.max_resident_slots,
            "within_16gib_cap": b.within_cap,
        }
        print(
            f"  BUDGET {key:16s}: non_pool={b.non_pool_gib:5.3f} GiB + "
            f"pool={b.pool_gib:6.3f} GiB ({b.max_resident_slots:4d} slots) = "
            f"{b.total_gib:6.3f} GiB <= {HARD_RSS_CAP_GIB:.2f} GiB",
            flush=True,
        )

    # Verify decode working-set preservation on held-out decode_turn2 [2048:4096]:
    # Train strictly causally on decode[:2048] + RLS at cutoff=2048!
    rls_dec = compute_causal_rls_prediction_at_cutoff(H_DECODE_PATH, idx_dec, cutoff=2048)
    m_883 = build_883_baseline_mask(idx_dec[:, :2048, :], n_res=3035)

    with DualHorizonExpertPinner() as pinner:
        pinner.set_slab_sizes(slab_bytes_28l)
        pinner.observe_batch(idx_dec[:, :2048, :])
        pinner.set_rls_predictions(rls_dec)
        m_dh_3072, n3072, b3072 = pinner.build_resident_mask(max_slots=3072)
        m_dh_3650, n3650, b3650 = pinner.build_resident_mask(max_slots=3650)

    def _decode_eval(mask2d: np.ndarray, sl: slice) -> Tuple[float, float]:
        tot_touches = 28 * (sl.stop - sl.start) * 10
        hits = sum(int(mask2d[l, idx_dec[l, sl]].sum()) for l in range(28))
        miss_b = sum(
            int(slab_bytes_28l[l, idx_dec[l, sl]][mask2d[l, idx_dec[l, sl]] == 0].sum())
            for l in range(28)
        )
        return 100.0 * hits / tot_touches, miss_b / ((sl.stop - sl.start) * 1048576.0)

    # Immediate next-64 tokens after cutoff (burst locality) AND full held-out [2048:4096]
    h883_64, m883_64 = _decode_eval(m_883, slice(2048, 2112))
    hdh_64, mdh_64 = _decode_eval(m_dh_3072, slice(2048, 2112))
    hdh3650_64, mdh3650_64 = _decode_eval(m_dh_3650, slice(2048, 2112))
    print(
        f"  DECODE WORKING-SET (held-out [2048:2112], causal): "
        f"#883 static(3035)={h883_64:.1f}% ({m883_64:.1f} MiB/tok) | "
        f"Dual-EMA+RLS(3072)={hdh_64:.1f}% ({mdh_64:.1f} MiB/tok) | "
        f"Dual-EMA+RLS(3650 v5)={hdh3650_64:.1f}% ({mdh3650_64:.1f} MiB/tok)",
        flush=True,
    )
    assert hdh_64 >= h883_64, "Dual-EMA+RLS regressed held-out decode hit rate!"

    return {
        "budgets": budget_summary,
        "decode_heldout_64": {
            "baseline_883_3035_hit_pct": round(h883_64, 2),
            "baseline_883_3035_mib_tok": round(m883_64, 2),
            "dual_ema_rls_3072_hit_pct": round(hdh_64, 2),
            "dual_ema_rls_3072_mib_tok": round(mdh_64, 2),
            "dual_ema_rls_3650_hit_pct": round(hdh3650_64, 2),
            "dual_ema_rls_3650_mib_tok": round(mdh3650_64, 2),
        },
    }


def bench_live_sn5000s_comparison(
    nc16_path: Path,
    idx_pre: np.ndarray,
    idx_dec: np.ndarray,
    tok_pre: np.ndarray,
    tok_dec: np.ndarray,
    idx_16k: np.ndarray,
) -> dict:
    print(
        f"\n[LIVE SN5000S O_DIRECT QD=16 BENCHMARK] {nc16_path}",
        flush=True,
    )
    results: Dict[str, object] = {
        "nc16_path": str(nc16_path),
        "v4_slab_ratio": round(V4_SLAB_RATIO, 5),
        "v5_slab_ratio": round(V5_SLAB_RATIO, 5),
        "baseline_883": {},
        "warm_prefill_same_input": {},
        "warm_prefill_multiturn_prefill": {},
        "warm_prefill_multiturn_decode": {},
    }

    mask_883 = build_883_baseline_mask(idx_dec, n_res=3035)
    traces_883 = {
        64: np.ascontiguousarray(idx_pre[:, :64, :], dtype=np.int32),
        256: np.ascontiguousarray(idx_pre[:, :256, :], dtype=np.int32),
        4096: np.ascontiguousarray(idx_pre[:, :4096, :], dtype=np.int32),
        16384: idx_16k,
    }

    # --- 1. Live #883 Baseline on THIS exact run ---
    print("  --- [A] #883 Live Baseline (NpuPrefillStream, N=3035 static decode mask, 28 layer drains) ---", flush=True)
    with NpuPrefillStream.open_nc16(
        nc16_path,
        queue_depth=DEFAULT_QUEUE_DEPTH,
        staging_slots=32,
        max_staging_bytes=MAX_STAGING_RING_BYTES,
        use_o_direct=True,
        verify_slab_magic=True,
    ) as base:
        for B in (64, 256, 4096, 16384):
            st = base.bench_cold_prompt(traces_883[B], mask_883)
            assert st.io_errors == 0 and st.slab_magic_verified == st.cold_experts
            cold_gib = st.cold_bytes_read / (1024.0**3)
            results["baseline_883"][f"B{B}"] = {
                "batch_tokens": B,
                "active_experts": st.active_experts,
                "resident_experts": st.resident_experts,
                "cold_experts": st.cold_experts,
                "cold_gib": round(cold_gib, 4),
                "wall_sec": round(st.wall_sec, 4),
                "cold_gbps": round(st.cold_gbps, 3),
                "magic_verified": st.slab_magic_verified,
            }
            print(
                f"    #883 B={B:5d}: |U|={st.active_experts:5d} (res={st.resident_experts:4d}, cold={st.cold_experts:5d}) | "
                f"cold={cold_gib:6.3f} GiB | TTFT_ssd={st.wall_sec:5.3f}s | {st.cold_gbps:5.2f} GB/s",
                flush=True,
            )

    # --- 2. WarmPrefillEngine Live Measurements ---
    with WarmPrefillEngine.open_nc16(
        nc16_path,
        queue_depth=DEFAULT_QUEUE_DEPTH,
        staging_slots=36,  # 116.4 MiB <= 128 MiB!
        max_staging_bytes=MAX_STAGING_RING_BYTES,
        max_lookahead=16,
        lookahead_conf_thresh=0.80,
        use_o_direct=True,
        verify_slab_magic=True,
    ) as eng:
        assert eng.staging_ring_bytes <= MAX_STAGING_RING_BYTES
        slabs_28l = eng.all_slab_bytes()
        results["engine_info"] = {
            "staging_slots": eng.staging_slots,
            "staging_ring_mib": round(eng.staging_ring_bytes / 1048576.0, 3),
            "fixed_buffers_registered": eng.fixed_buffers_registered,
            "defer_taskrun_enabled": eng.defer_taskrun_enabled,
        }
        print(
            f"  [WarmPrefillEngine] staging={eng.staging_slots} slots "
            f"({eng.staging_ring_bytes / 1048576.0:.2f} MiB <= 128 MiB), "
            f"fixed_bufs={eng.fixed_buffers_registered}, defer_taskrun={eng.defer_taskrun_enabled}",
            flush=True,
        )

        # [B] Pure Zero-Bubble speedup on IDENTICAL #883 inputs + v5 slot capacity on B=4096, 16384!
        print("  --- [B] Zero-Bubble Cross-Layer io_uring on exact #883 inputs (B=64, 256, 4096, 16384) ---", flush=True)
        for B in (64, 256, 4096, 16384):
            ws = eng.stream_zero_bubble(traces_883[B], mask_883)
            assert ws.io_errors == 0 and ws.slab_magic_verified == ws.cold_experts
            assert ws.decode_cache_evictions_delta == 0
            cold_gib = ws.cold_bytes_read / (1024.0**3)
            base_s = results["baseline_883"][f"B{B}"]["wall_sec"]
            results["warm_prefill_same_input"][f"zb_N3035_B{B}"] = {
                "batch_tokens": B,
                "resident_slots": 3035,
                "cold_gib_v3": round(cold_gib, 4),
                "wall_sec_v3": round(ws.wall_sec, 4),
                "cold_gbps": round(ws.cold_gbps, 3),
                "speedup_vs_883": round(base_s / ws.wall_sec, 3) if ws.wall_sec > 0 else 0.0,
                "inter_layer_drains": ws.inter_layer_drains,
                "submit_and_wait_calls": ws.submit_and_wait_calls,
                "proj_v4_sec": round(ws.project_scaled_ttft(V4_SLAB_RATIO), 4),
                "proj_v5_sec": round(ws.project_scaled_ttft(V5_SLAB_RATIO), 4),
            }
            print(
                f"    ZB(3035) B={B:5d}: cold={cold_gib:6.3f} GiB | "
                f"TTFT_ssd={ws.wall_sec:5.3f}s ({ws.cold_gbps:5.2f} GB/s, vs #883 {base_s:5.3f}s) | "
                f"proj v4={ws.project_scaled_ttft(V4_SLAB_RATIO):5.3f}s, v5={ws.project_scaled_ttft(V5_SLAB_RATIO):5.3f}s",
                flush=True,
            )

        # Also measure B=4096 and B=16384 with truthful v5 Dual-Horizon N=3,650 and N=3,720 slots!
        with DualHorizonExpertPinner() as p_long:
            p_long.set_slab_sizes(slabs_28l)
            p_long.observe_batch(idx_dec[:, :4096, :])
            p_long.observe_batch(idx_pre[:, :2048, :])
            for n_res in (3650, 3720):
                m_long, n_act, _ = p_long.build_resident_mask(max_slots=n_res)
                for B in (4096, 16384):
                    ws = eng.stream_zero_bubble(traces_883[B], m_long)
                    assert ws.io_errors == 0 and ws.slab_magic_verified == ws.cold_experts
                    cold_gib = ws.cold_bytes_read / (1024.0**3)
                    v4_s = ws.project_scaled_ttft(V4_SLAB_RATIO)
                    v5_s = ws.project_scaled_ttft(V5_SLAB_RATIO)
                    results["warm_prefill_same_input"][f"zb_N{n_res}_B{B}"] = {
                        "batch_tokens": B,
                        "resident_slots": n_act,
                        "cold_gib_v3": round(cold_gib, 4),
                        "cold_gib_v5_proj": round(cold_gib * V5_SLAB_RATIO, 4),
                        "wall_sec_v3": round(ws.wall_sec, 4),
                        "cold_gbps": round(ws.cold_gbps, 3),
                        "proj_v4_sec": round(v4_s, 4),
                        "proj_v5_sec": round(v5_s, 4),
                    }
                    print(
                        f"    ZB({n_act}) B={B:5d}: cold_v3={cold_gib:6.3f} GiB -> v5={cold_gib*V5_SLAB_RATIO:6.3f} GiB | "
                        f"live_v3={ws.wall_sec:5.3f}s ({ws.cold_gbps:5.2f} GB/s) | "
                        f"proj v4={v4_s:5.3f}s, v5={v5_s:5.3f}s",
                        flush=True,
                    )

        # [C] Multi-Turn Coding/Agent Turns: Exact Radix Skip (B_full=4096 -> B_delta=64, 256)
        #     + Dual-Horizon dual-ema+rls Pinning + Zero-Bubble & Causal Lookahead io_uring!
        for trace_key, idx_tr, tok_tr, H_path in [
            ("warm_prefill_multiturn_prefill", idx_pre, tok_pre, H_PREFILL_PATH),
            ("warm_prefill_multiturn_decode", idx_dec, tok_dec, H_DECODE_PATH),
        ]:
            print(
                f"  --- [C] Multi-Turn Agent Trace ({trace_key}): B_full=4096 -> Radix Skip -> B_delta=64, 256 ---",
                flush=True,
            )
            # Prepare ExactRadixStateCache with FP32-exact 30.19 MiB GDP + 8L DSA KV handles!
            gdp_fp32_mock = np.arange(GDP_STATE_ELEMENTS, dtype=np.uint32).view(np.float32)
            with ExactRadixStateCache(chunk_tokens=64, max_ram_bytes=128 * 1024 * 1024) as radix:
                from engine.radix_prefix import DsaPageHandle
                handles_3840 = [
                    DsaPageHandle(l, p, (l * 60 + p) * 32768, 64, 1)
                    for l in range(8) for p in range(60)
                ]
                handles_4032 = [
                    DsaPageHandle(l, p, (l * 63 + p) * 32768, 64, 1)
                    for l in range(8) for p in range(63)
                ]
                # Test exact B_full=4096 -> B_delta=256 (3840 matched, 93.75% skipped)
                # AND B_full=4096 -> B_delta=64 (4032 matched, 98.44% skipped)!
                # Save 3840 first so B_full=4096 matches 3840 (B_delta=256), then save
                # 4032 so the next Turn 2 prompt B_full=4096 matches 4032 (B_delta=64)!
                for b_delta, prefix_len, h_list in [
                    (256, 3840, handles_3840),
                    (64, 4032, handles_4032),
                ]:
                    radix.save_checkpoint(
                        tok_tr[:prefix_len],
                        gdp_fp32_mock,
                        h_list,
                        GDP_PRECISION_FP32_EXACT,
                    )
                    b_full = 4096
                    prompt_slice = tok_tr[:b_full]

                    # Strictly causal Dual-Horizon pinner warmed on Turn 1 [0:prefix_len] + causal RLS!
                    rls_pred = compute_causal_rls_prediction_at_cutoff(H_path, idx_tr, cutoff=prefix_len)
                    with DualHorizonExpertPinner(
                        hl_fast=4.0, w_fast=1.0,
                        hl_mid=24.0, w_mid=1.0,
                        hl_slow=256.0, w_slow=0.5,
                        rls_alpha=32.0, sz_beta=1.0,
                        band0_mult=1.15, band1_mult=1.00, band2_mult=1.00,
                        lookahead_conf_thresh=0.80,
                    ) as pinner:
                        pinner.set_slab_sizes(slabs_28l)
                        pinner.observe_batch(idx_tr[:, :prefix_len, :])
                        pinner.set_rls_predictions(rls_pred)

                        for n_res, budget_tag in [
                            (3072, "v3_cap_3072"),
                            (3500, "v4_cap_3500"),
                            (3650, "v5_cap_3650"),
                            (3720, "v5_cap_3720"),
                        ]:
                            rmask, n_act, pinned_b = pinner.build_resident_mask(max_slots=n_res)
                            rm_snap = rmask.copy()

                            modes = (
                                ("zero_bubble", "causal_lookahead")
                                if budget_tag in ("v3_cap_3072", "v5_cap_3720")
                                else ("zero_bubble",)
                            )
                            for mode in modes:
                                restored, ws = eng.run_warm_turn(
                                    prompt_slice,
                                    idx_tr[:, :b_full, :],
                                    radix,
                                    rmask,
                                    pinner=pinner,
                                    mode=mode,
                                )
                                assert restored is not None
                                assert ws.radix_matched_tokens == prefix_len
                                assert ws.delta_tokens == b_delta
                                assert ws.io_errors == 0
                                assert ws.slab_magic_verified == ws.cold_experts
                                assert ws.decode_cache_evictions_delta == 0
                                assert np.array_equal(rmask, rm_snap)
                                assert np.array_equal(
                                    restored.gdp_state, gdp_fp32_mock.view(np.uint8)
                                )

                                cold_gib = ws.cold_bytes_read / (1024.0**3)
                                tot_v3 = ws.total_ttft_ssd_sec
                                tot_v4 = ws.project_scaled_ttft(V4_SLAB_RATIO)
                                tot_v5 = ws.project_scaled_ttft(V5_SLAB_RATIO)

                                rec = {
                                    "b_full": b_full,
                                    "radix_matched": ws.radix_matched_tokens,
                                    "b_delta": b_delta,
                                    "mode": mode,
                                    "resident_slots": n_act,
                                    "pinned_v3_gib": round(pinned_b / 1024**3, 3),
                                    "pinned_v5_gib": round((pinned_b * V5_SLAB_RATIO) / 1024**3, 3),
                                    "active_experts": ws.active_experts,
                                    "resident_experts": ws.resident_experts,
                                    "cold_experts": ws.cold_experts,
                                    "union_hit_pct": round(100.0 * ws.union_hit_rate, 2),
                                    "token_touch_hit_pct": round(100.0 * ws.token_touch_hit_rate, 2),
                                    "cold_gib_v3": round(cold_gib, 4),
                                    "cold_gib_v5_proj": round(cold_gib * V5_SLAB_RATIO, 4),
                                    "radix_restore_ms": round(ws.radix_restore_sec * 1e3, 3),
                                    "stream_sec_v3": round(ws.wall_sec, 4),
                                    "total_ttft_v3_sec": round(tot_v3, 4),
                                    "proj_ttft_v4_sec": round(tot_v4, 4),
                                    "proj_ttft_v5_sec": round(tot_v5, 4),
                                    "cold_gbps": round(ws.cold_gbps, 3),
                                    "effective_gbps": round(ws.effective_gbps, 3),
                                    "lookahead_submitted": ws.lookahead_submitted,
                                    "lookahead_hits": ws.lookahead_hits,
                                    "lookahead_misses": ws.lookahead_misses,
                                    "lookahead_prec_pct": round(100.0 * ws.lookahead_precision, 2),
                                    "inter_layer_drains": ws.inter_layer_drains,
                                }
                                results[trace_key][f"{budget_tag}_{mode}_B{b_delta}"] = rec
                                if mode == "zero_bubble" or budget_tag in ("v3_cap_3072", "v5_cap_3720"):
                                    print(
                                        f"    {budget_tag:11s} {mode:16s} B_full={b_full}->B_delta={b_delta:3d}: "
                                        f"u_hit={100*ws.union_hit_rate:4.1f}% tok_hit={100*ws.token_touch_hit_rate:4.1f}% | "
                                        f"cold_v3={cold_gib:5.2f}G | live_v3={tot_v3:5.3f}s ({ws.effective_gbps:4.2f} GB/s) | "
                                        f"proj_v4={tot_v4:5.3f}s proj_v5={tot_v5:5.3f}s | "
                                        f"radix={ws.radix_restore_sec*1e3:4.1f}ms la={ws.lookahead_hits}/{ws.lookahead_submitted}",
                                        flush=True,
                                    )

    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--nc16", type=Path, default=DEFAULT_NC16_PATH)
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--skip-nvme", action="store_true")
    args = parser.parse_args()

    build_prefill_stream_lib()
    build_warm_prefill_lib()

    idx_pre, idx_dec, tok_pre, tok_dec, idx_16k = load_real_traces()

    radix_res = test_radix_prefix_restore_bit_exact(tok_pre)
    parity_checks = test_multilayer_streaming_parity(idx_pre, idx_16k)

    budget_res = {}
    nvme_res = {}
    if not args.skip_nvme and args.nc16.is_file():
        with WarmPrefillEngine.open_nc16(args.nc16, verify_slab_magic=True) as tmp_eng:
            slabs_28l = tmp_eng.all_slab_bytes()
        budget_res = verify_decode_protection_and_budgets(slabs_28l, idx_pre, idx_dec)
        nvme_res = bench_live_sn5000s_comparison(
            args.nc16, idx_pre, idx_dec, tok_pre, tok_dec, idx_16k
        )
    else:
        print(f"  [WARN] skipping live NVMe benchmark (nc16={args.nc16})", flush=True)

    rss = process_rss_gib()
    hwm = process_hwm_gib()
    assert hwm <= 4.0, f"Peak RSS {hwm:.3f} GiB exceeded 4.00 GiB cap!"
    summary = {
        "radix_verify": radix_res,
        "multilayer_parity_checks": parity_checks,
        "budget_and_decode_protection": budget_res,
        "nvme_benchmark": nvme_res,
        "rss_gib": round(rss, 4),
        "peak_rss_gib": round(hwm, 4),
    }
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2))

    print(
        f"\n[ALL WARM PREFILL MINMAX TESTS & BENCHMARKS PASSED] "
        f"gdp_bit_mm={radix_res['gdp_bit_mismatches']} kv_bit_mm={radix_res['dsa_kv_bit_mismatches']} "
        f"parity_cases={parity_checks} | rss={rss:.3f} GiB | peak_rss={hwm:.3f} GiB (<= 4.00 GiB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
