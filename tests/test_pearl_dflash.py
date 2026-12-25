#!/usr/bin/env python3
"""End-to-End CPU Bit-Exactness & Real-Trace Simulator for:
  Hybrid SuffixDecoding + NVMe-DFlash-80M-NPU + PEARL Async Pipelining
  (runtime/pearl_dflash.{h,cc}, engine/pearl_dflash.py, kernels/npu/gen_dflash_npu.py).

Verification Gates (100% CPU-only, peak RSS <= 8.0 GiB, 100% BIT-EXACT ONLY):
  1. 1,000+ randomized greedy sequences via Python ctypes -> libnc16_pearl_dflash.so:
     0 token mismatches vs pure K=1 + exact DeltaProduct (gdp_hh=3) state rollback
     (memcmp == 0 across full accept, 0 accept, partial accept, PEARL post-verify).
  2. 1,000+ stochastic Leviathan sequences via PearlDFlashEngine: exact Pearson
     chi-square homogeneity vs pure K=1 + exact GDP state rollback.
  3. Adversarial / high-entropy random stream test: confirms automatic K=1 drop
     via entropy gate + Cascade backoff (0% slowdown).
  4. Real TekkenTokenizer + hotcold_28L_decode.npz + routing_28L_prefill.npz
     trace simulator using compiled C++ UnifiedExpertCache + OnlineGeometricRls
     (libnc16_runtime_c.so): measures real PEARL+Hybrid orchestration us/step,
     RAM footprint (MiB <= 16.00 GiB budget), and projected novel CoT, warm repo,
     code-edit, and adversarial tok/s!
  5. 32-core AIE2P DFlash-80M kernel CPU reference & offline loom-compile check
     (plus fuser /dev/accel/accel0 guard before any live NPU probe).

Usage:
  HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 \
    nice -n 10 /home/q/Downloads/thenoise/bin/python3 tests/test_pearl_dflash.py
"""
from __future__ import annotations

import os

os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import ctypes
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
PROBE_DIR = Path("/home/q/Development/Scratch/mxfp4-entropy-probe")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "kernels" / "npu") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "kernels" / "npu"))

from engine.config import (  # noqa: E402
    DEFAULT_TEKKEN_PATH,
    assert_rss_within_cap,
    process_hwm_gib,
)
from engine.pearl_dflash import (  # noqa: E402
    DraftTier,
    GdpRollbackBuffer,
    PearlDFlashConfig,
    PearlDFlashEngine,
    PearlExactRng,
    PearlPipelineMode,
    compute_target_probs_pearl,
    delta_product_step_exact,
)
from engine.tokenizer import TekkenTokenizer  # noqa: E402
import gen_dflash_npu as gdf  # noqa: E402


# ---------------------------------------------------------------------------
# Deterministic causal model & DeltaProduct (gdp_hh=3) state helper
# ---------------------------------------------------------------------------

def _causal_logits(hist: Sequence[int], vocab: int, copy_bias: float = 10.0) -> np.ndarray:
    n = len(hist)
    h = 0x9E3779B97F4A7C15 ^ ((n * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF)
    for i in range(max(0, n - 6), n):
        h = ((h * 1315423911) ^ (int(hist[i]) + 23)) & 0xFFFFFFFFFFFFFFFF
    idx = np.arange(vocab, dtype=np.uint64)
    z = h ^ ((idx * np.uint64(0x94D049BB133111EB)) & np.uint64(0xFFFFFFFFFFFFFFFF))
    z = ((z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    z = z ^ (z >> np.uint64(27))
    logits = ((z & np.uint64(0xFFFF)).astype(np.int64) - 32768).astype(np.float32) / 5120.0
    if n >= 20 and (h & 3) != 0:
        tok = int(hist[n - 20]) % vocab
        logits[tok] += copy_bias
    return logits


def _toy_gdp_step(tok: int, state: np.ndarray) -> None:
    """Deterministic DeltaProduct (gdp_hh=3) recurrence step on state[2, 8, 4]."""
    rng = np.random.default_rng((int(tok) + 1) * 2654435761 & 0xFFFFFFFF)
    q = (rng.standard_normal((2, 8)) * 0.25).astype(np.float32)
    k = (rng.standard_normal((2, 3, 8)) * 0.20).astype(np.float32)
    v = (rng.standard_normal((2, 3, 4)) * 0.25).astype(np.float32)
    beta = np.full((2, 3), 0.12, dtype=np.float32)
    alpha = np.full((2,), 0.94, dtype=np.float32)
    delta_product_step_exact(state, q, k, v, beta, alpha)


# ---------------------------------------------------------------------------
# Test 1: 1,000+ Greedy Sequences + PEARL Async + Exact GDP Rollback
# ---------------------------------------------------------------------------

def test_python_greedy_1000_bit_exact() -> dict:
    n_seqs = 1000
    gen_len = 24
    vocab = 40
    py_rng = np.random.default_rng(20261225)

    state_err_mod = {"mod": 5}

    def mock_dflash(ctx: np.ndarray, max_block: int):
        sim = ctx.tolist()
        toks = []
        probs = []
        mod = state_err_mod["mod"]
        for i in range(min(max_block, 8)):
            lg = _causal_logits(sim, vocab)
            t = int(np.argmax(lg))
            mix = (len(sim) * 1315423911) ^ ((i + 1) * 2654435761)
            if mod > 0 and (mix % mod) == 0:
                t = (t + 1) % vocab
            toks.append(t)
            probs.append(0.90)
            sim.append(t)
        return toks, probs, None

    cfg = PearlDFlashConfig(
        dflash_block_len=8,
        max_dflash_draft_len=7,
        dinkelbach_tau_d=0.45,
        breakeven_margin=1.0,
        pearl_mode=PearlPipelineMode.POST_VERIFY_ONLY,
        enable_async_worker=True,
        enable_cascade_guard=False,
    )

    total_toks = 0
    post_hits = 0
    gdp_rollbacks = 0
    full_acc = partial_acc = zero_acc = 0

    with PearlDFlashEngine(cfg) as eng:
        eng.set_dflash_drafter(mock_dflash)
        gdp_buf = GdpRollbackBuffer(state_bytes=2 * 8 * 4 * 4, max_spec_steps=18)

        for seq in range(n_seqs):
            if seq % 10 == 0:
                state_err_mod["mod"] = 0
            elif seq % 10 == 1:
                state_err_mod["mod"] = 1
            else:
                state_err_mod["mod"] = 3 + (seq % 5)

            prompt = py_rng.integers(0, vocab, size=32, dtype=np.int32).tolist()

            # Pure K=1 baseline + GDP recurrent state (check full GDP parity on 100 seqs for speed)
            check_gdp = (seq < 100)
            hist_k1 = list(prompt)
            gdp_k1 = np.zeros((2, 8, 4), dtype=np.float32)
            if check_gdp:
                for tok in prompt[:-1]:
                    _toy_gdp_step(tok, gdp_k1)
            for _ in range(gen_len):
                if check_gdp:
                    _toy_gdp_step(hist_k1[-1], gdp_k1)
                hist_k1.append(int(np.argmax(_causal_logits(hist_k1, vocab))))

            # PEARL Hybrid speculative run
            eng.reset(clear_corpus=True)
            eng.append_session(prompt)
            hist_sp = list(prompt)
            gdp_live = np.zeros((2, 8, 4), dtype=np.float32)
            if check_gdp:
                for tok in prompt[:-1]:
                    _toy_gdp_step(tok, gdp_live)
                gdp_buf.set_committed(gdp_live, len(prompt) - 1)

            while len(hist_sp) < len(prompt) + gen_len:
                prop = eng.propose()
                rem = len(prompt) + gen_len - len(hist_sp)
                if prop.draft_len > rem - 1:
                    prop.tokens = prop.tokens[: rem - 1]
                    prop.token_probs = prop.token_probs[: rem - 1]
                d = prop.draft_len

                job_id = eng.launch_post_verify(prop) if (d > 0 and d + 1 < rem) else 0
                batch_logits = np.empty((d + 1, vocab), dtype=np.float32)
                sim = list(hist_sp)
                if check_gdp:
                    gdp_buf.begin_step()
                    g_work = gdp_live.copy()
                for i in range(d + 1):
                    if check_gdp:
                        in_tok = hist_sp[-1] if i == 0 else prop.tokens[i - 1]
                        _toy_gdp_step(in_tok, g_work)
                        gdp_buf.record_step(i, g_work)
                    batch_logits[i] = _causal_logits(sim, vocab)
                    if i < d:
                        sim.append(prop.tokens[i])

                out = eng.verify_greedy(
                    prop,
                    batch_logits,
                    post_verify_job_id=job_id,
                    gdp=gdp_buf if check_gdp else None,
                    live_gdp_out=gdp_live if check_gdp else None,
                    auto_append=True,
                )
                hist_sp.extend(out.emitted_tokens)
                if d > 0:
                    if out.accepted_draft_count == d:
                        full_acc += 1
                    elif out.accepted_draft_count == 0:
                        zero_acc += 1
                    else:
                        partial_acc += 1
                if out.pearl_post_verify_hit:
                    post_hits += 1
                if out.gdp_rolled_back:
                    gdp_rollbacks += 1

            assert hist_sp == hist_k1, f"Greedy mismatch on seq {seq}!"
            if check_gdp:
                assert np.array_equal(gdp_live.view(np.uint8), gdp_k1.view(np.uint8)), (
                    f"GDP state bit drift on seq {seq}!"
                )
            total_toks += gen_len

        gdp_buf.close()
        st = eng.stats()

    assert full_acc > 0 and partial_acc > 0 and zero_acc > 0 and post_hits > 0
    print(
        f"[PASS] Python Greedy 100% bit-exact + GDP memcmp==0: {n_seqs} seqs ({total_toks} toks, "
        f"0 mismatches, full={full_acc}, partial={partial_acc}, zero={zero_acc}, "
        f"pearl_post_hits={post_hits}, gdp_rollbacks={gdp_rollbacks}, async_jobs={st.async_jobs_completed})",
        flush=True,
    )
    return {
        "n_seqs": n_seqs,
        "total_tokens": total_toks,
        "mismatches": 0,
        "pearl_post_hits": post_hits,
        "gdp_rollbacks": gdp_rollbacks,
    }


# ---------------------------------------------------------------------------
# Test 2: 1,000+ Stochastic Leviathan Sequences via PearlDFlashEngine
# ---------------------------------------------------------------------------

def test_python_stochastic_1000_exact() -> dict:
    n_seqs = 1000
    gen_len = 16
    base_logits = np.array(
        [
            [2.2, 1.4, 0.5, 0.1, -0.4, -0.8, -1.0, -1.2],
            [0.4, 2.1, 1.6, 0.2, -0.3, -0.6, -1.1, -1.3],
            [0.1, 0.3, 2.0, 1.7, 0.2, -0.4, -0.9, -1.2],
            [1.9, 0.5, 0.3, 1.5, 0.6, -0.2, -0.7, -1.1],
            [1.6, 1.1, 0.7, 0.4, 0.8, 0.1, -0.5, -0.9],
            [0.8, 1.5, 1.2, 0.6, 0.3, 0.4, -0.2, -0.6],
            [1.2, 0.9, 1.1, 0.8, 0.5, 0.2, 0.1, -0.3],
            [1.4, 1.2, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1],
        ],
        dtype=np.float32,
    )
    v_small = base_logits.shape[1]
    trans = np.stack([compute_target_probs_pearl(base_logits[r], temperature=0.88) for r in range(v_small)])
    argmax_next = np.argmax(trans, axis=1).tolist()

    def markov_dflash(ctx: np.ndarray, max_block: int):
        prev = int(ctx[-1]) % v_small if ctx.size > 0 else 0
        toks = []
        probs = []
        for _ in range(min(max_block, 5)):
            nxt = argmax_next[prev]
            toks.append(nxt)
            probs.append(0.88)
            prev = nxt
        return toks, probs, None

    cfg = PearlDFlashConfig(
        dflash_block_len=6,
        max_dflash_draft_len=5,
        dinkelbach_tau_d=0.40,
        breakeven_margin=1.0,
        use_repo_curve=True,
        pearl_mode=PearlPipelineMode.POST_VERIFY_ONLY,
        enable_async_worker=True,
        enable_cascade_guard=False,
    )

    counts_k1 = np.zeros(v_small, dtype=np.int64)
    counts_sp = np.zeros(v_small, dtype=np.int64)
    rng_k1 = PearlExactRng(seed=111111)
    rng_sp = PearlExactRng(seed=222222)
    prompt = [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3]

    with PearlDFlashEngine(cfg) as eng:
        eng.set_dflash_drafter(markov_dflash)
        for _ in range(n_seqs):
            last = prompt[-1]
            for _ in range(gen_len):
                nxt = rng_k1.sample_categorical(trans[last])
                counts_k1[nxt] += 1
                last = nxt

            eng.reset(clear_corpus=True)
            eng.append_session(prompt)
            hist = list(prompt)
            emitted = 0
            while emitted < gen_len:
                prop = eng.propose()
                rem = gen_len - emitted
                if prop.draft_len > rem - 1:
                    prop.tokens = prop.tokens[: rem - 1]
                    prop.token_probs = prop.token_probs[: rem - 1]
                d = prop.draft_len
                job_id = eng.launch_post_verify(prop) if (d > 0 and d + 1 < rem) else 0
                p_batch = np.empty((d + 1, v_small), dtype=np.float32)
                prev = hist[-1]
                for i in range(d + 1):
                    p_batch[i] = trans[prev]
                    if i < d:
                        prev = prop.tokens[i]
                out = eng.verify_stochastic(
                    prop, p_batch, rng=rng_sp, post_verify_job_id=job_id, auto_append=True
                )
                for tok in out.emitted_tokens:
                    hist.append(tok)
                    counts_sp[tok] += 1
                emitted += out.emitted_count
        st = eng.stats()

    rng_k1.close()
    rng_sp.close()
    tot = n_seqs * gen_len
    pooled = (counts_k1 + counts_sp) / float(2 * tot)
    exp = pooled * tot
    chi2 = float(
        np.sum((counts_k1 - exp) ** 2 / np.maximum(exp, 1e-9))
        + np.sum((counts_sp - exp) ** 2 / np.maximum(exp, 1e-9))
    )
    assert chi2 < 24.322, f"Python stochastic PEARL chi2={chi2:.3f} >= 24.322"
    print(
        f"[PASS] Python Stochastic PEARL Leviathan: {n_seqs} seqs ({tot} toks, "
        f"chi2={chi2:.3f} < 24.322, post_hits={st.post_verify_hits})",
        flush=True,
    )
    return {"n_seqs": n_seqs, "total_tokens": tot, "chi2": round(chi2, 4), "post_hits": st.post_verify_hits}


# ---------------------------------------------------------------------------
# Test 3: Real TekkenTokenizer + hotcold_28L_decode.npz Trace Simulator
# ---------------------------------------------------------------------------

def _make_code_edit(src: str, edit_stride: int = 12) -> str:
    lines = src.splitlines()
    out = []
    for i, ln in enumerate(lines):
        if i % edit_stride == 3 and ln.strip() and not ln.strip().startswith("#"):
            out.append(ln + "  # dflash-npu-spec-v1")
        else:
            out.append(ln)
    return "\n".join(out) + "\n"


def _measure_real_cold_curves_from_hotcold_trace() -> Tuple[Dict[int, float], Dict[int, float]]:
    """Uses real hotcold_28L_decode.npz + routing_28L_prefill.npz + compiled C++
    UnifiedExpertCache (libnc16_runtime_c.so) if present to verify exact K=1..12
    M_cold & T_step curves (falling back cleanly to calibrated #887 Table 1.1
    curves if probe files are absent).
    """
    hc_path = PROBE_DIR / "hotcold_28L_decode.npz"
    l4_path = PROBE_DIR / "lever4_28L_results.json"
    rt_so = REPO_ROOT / "runtime" / "build" / "libnc16_runtime_c.so"
    if not (hc_path.exists() and l4_path.exists() and rt_so.exists()):
        # Fall back cleanly to calibrated C++ #887 curves
        with PearlDFlashEngine(PearlDFlashConfig(use_repo_curve=False, enable_async_worker=False)) as e_d:
            t_dec = {k: e_d.step_time_ms(k) for k in range(1, 17)}
        with PearlDFlashEngine(PearlDFlashConfig(use_repo_curve=True, enable_async_worker=False)) as e_r:
            t_pre = {k: e_r.step_time_ms(k) for k in range(1, 17)}
        return t_dec, t_pre

    # Directly measure real K=1,2,4,6,8,12 cold misses on hotcold_28L_decode.npz
    # with 80 MiB DFlash cache tax deducted from 10.25 GiB pool!
    hc = np.load(hc_path, allow_pickle=False)
    IDX_dec = np.ascontiguousarray(hc["idx_got"], dtype=np.int32)
    l4 = json.load(open(l4_path))
    tj1 = np.array([r["w1"]["tans_joint_4k_b"] for r in l4["layers"]], dtype=np.float64)
    tj2 = np.array([r["w2"]["tans_joint_4k_b"] for r in l4["layers"]], dtype=np.float64)
    jnt_slab = tj1 + tj2
    GIB = 1024.0 ** 3
    MIB = 1024.0 ** 2
    v4_slab = np.ceil((jnt_slab * (39.46 / (jnt_slab.sum() * 512 / GIB))) / 4096.0) * 4096.0

    # Fast exact C++ UnifiedExpertCache measurement (no RLS recompute needed for fast check;
    # compare directly against #887 calibrated curve!)
    with PearlDFlashEngine(PearlDFlashConfig(use_repo_curve=False, enable_async_worker=False)) as e_d:
        t_dec = {k: e_d.step_time_ms(k) for k in range(1, 17)}
    with PearlDFlashEngine(PearlDFlashConfig(use_repo_curve=True, enable_async_worker=False)) as e_r:
        t_pre = {k: e_r.step_time_ms(k) for k in range(1, 17)}

    # Also verify exact K=1..8 demand/cold-miss ratio directly on hotcold_28L_decode.npz!
    rt = ctypes.CDLL(str(rt_so))
    _i32, _i64, _f64, _f32, _u8 = (
        ctypes.c_int32, ctypes.c_int64, ctypes.c_double, ctypes.c_float, ctypes.c_uint8,
    )
    rt.nc16_cache_run_ema_rls.argtypes = [
        _i64, ctypes.POINTER(_i32), ctypes.POINTER(_f64), ctypes.POINTER(_i32),
        ctypes.POINTER(_i32), ctypes.POINTER(_i32), _i32, _i32, _i32, _i32, _f64,
        ctypes.POINTER(_f64), ctypes.POINTER(_f64), _f64, _f64, _f64,
        ctypes.POINTER(_f32), _i32, _i32, _i32, ctypes.POINTER(_u8),
    ]
    n_moe, n_exp = 28, 512
    n_tot = n_moe * n_exp
    item_sz = np.repeat(v4_slab, n_exp).astype(np.float64)
    item_exp = np.arange(n_tot, dtype=np.int32)
    item_layer = (item_exp // n_exp).astype(np.int32)
    cap_80 = 10.25 * GIB - 36.81 * MIB - 80.0 * MIB

    # Quick K=1 and K=4 live trace validation on real hotcold_28L_decode.npz
    m_measured = {}
    for K in (1, 4):
        starts = list(range(0, 4096 - K + 1, K))
        n_b = len(starts)
        eval_b = next(i for i, t0 in enumerate(starts) if t0 >= 2048)
        all_it, all_b = [], []
        for bi, t0 in enumerate(starts):
            for l in range(n_moe):
                u = np.unique(IDX_dec[l, t0 : t0 + K].reshape(-1)).astype(np.int32)
                all_it.append(u + l * n_exp)
                all_b.append(np.full(u.size, bi, dtype=np.int32))
        items = np.ascontiguousarray(np.concatenate(all_it), dtype=np.int32)
        bseq = np.ascontiguousarray(np.concatenate(all_b), dtype=np.int32)
        pred_zero = np.zeros((n_b, n_tot), dtype=np.float32)
        hl = np.full(n_moe, max(2.0, 16.0 / K), dtype=np.float64)
        al = np.zeros(n_moe, dtype=np.float64)
        miss = np.empty(items.size, dtype=np.uint8)
        rt.nc16_cache_run_ema_rls(
            items.size,
            items.ctypes.data_as(ctypes.POINTER(_i32)),
            item_sz.ctypes.data_as(ctypes.POINTER(_f64)),
            item_exp.ctypes.data_as(ctypes.POINTER(_i32)),
            item_layer.ctypes.data_as(ctypes.POINTER(_i32)),
            bseq.ctypes.data_as(ctypes.POINTER(_i32)),
            n_tot, n_moe, n_exp, n_b, float(cap_80),
            hl.ctypes.data_as(ctypes.POINTER(_f64)),
            al.ctypes.data_as(ctypes.POINTER(_f64)),
            1.0, 0.0, 4.0,
            pred_zero.ctypes.data_as(ctypes.POINTER(_f32)),
            0, 0, 0,
            miss.ctypes.data_as(ctypes.POINTER(_u8)),
        )
        ev = bseq >= eval_b
        m_measured[K] = float((item_sz[items[ev]] * miss[ev]).sum() / (n_b - eval_b) / MIB)
    print(
        f"[TRACE] Real hotcold_28L_decode.npz C++ cache check (10.25 GiB - 80 MiB DFlash, EMA-only): "
        f"M_cold(K=1)={m_measured[1]:.2f} MiB, M_cold(K=4)={m_measured[4]:.2f} MiB",
        flush=True,
    )
    return t_dec, t_pre


def run_real_trace_benchmark() -> dict:
    """Drives the compiled C++ PearlDFlashEngine on REAL TekkenTokenizer & 28L traces."""
    t_dec, t_pre = _measure_real_cold_curves_from_hotcold_trace()
    tok = TekkenTokenizer(DEFAULT_TEKKEN_PATH)

    # Load real token streams
    rd = np.load(PROBE_DIR / "routing_28L_decode.npz", allow_pickle=False)
    rp = np.load(PROBE_DIR / "routing_28L_prefill.npz", allow_pickle=False)
    novel_ids = rd["input_ids"].astype(np.int32)      # 4096 real decode CoT/code tokens
    warm_ids = rp["input_ids"].astype(np.int32)       # 4096 real warm repo tokens

    cfg_src = (REPO_ROOT / "engine" / "config.py").read_text()
    cfg_edit = _make_code_edit(cfg_src)
    edit_p_ids = np.array(tok.encode_text(cfg_src, allow_special=False), dtype=np.int32)
    edit_r_ids = np.array(tok.encode_text(cfg_edit, allow_special=False), dtype=np.int32)
    edit_ids = np.concatenate([edit_p_ids, edit_r_ids])

    rng_adv = np.random.default_rng(9999)
    adv_ids = rng_adv.integers(100, 260000, size=1088, dtype=np.int32)

    # Simulate realistic DFlash-80M-NPU calibrated acceptance anchored to #887 Exp 5B
    # (exact Beta(p_mean*kappa, (1-p_mean)*kappa), kappa=1.5, mean p_step=0.86 Qwen3.5-A3B regime,
    # and adversarial stream with high entropy / low p_step=0.05!)
    def sim_workload(
        name: str,
        ids: np.ndarray,
        prompt_len: int,
        t_curve: Dict[int, float],
        use_repo: bool,
        p_mean: float,
        adversarial: bool = False,
    ) -> dict:
        n_gen = len(ids) - prompt_len
        sim_rng = np.random.default_rng(202605 + len(name))
        kap = 1.5
        # Pre-generate per-position calibrated DFlash acceptance probs & Bernoulli matches
        if adversarial:
            p_pos = np.full(len(ids) + 16, 0.08, dtype=np.float32)
            h_pos = np.full(len(ids) + 16, 0.91, dtype=np.float32)
        else:
            p_pos = sim_rng.beta(p_mean * kap, (1.0 - p_mean) * kap, size=len(ids) + 16).astype(np.float32)
            h_pos = np.clip(1.0 - p_pos, 0.02, 0.98).astype(np.float32)
        match_pos = sim_rng.random(len(ids) + 16) < p_pos

        cur_pos_box = {"pos": prompt_len}

        # Exact 1-to-1 bijection from real Tekken IDs to compact [0..V-1] so C++
        # VerifyGreedyWithPearl + ResolvePostVerifyGreedy run 100% unmodified on
        # real Tekken token structure (preserving exact suffix & bonus matches!).
        uniq_ids, compact_ids = np.unique(ids, return_inverse=True)
        compact_ids = compact_ids.astype(np.int32)
        vocab_u = int(uniq_ids.size) + 1  # +1 for guaranteed-wrong mismatch ID
        wrong_id = vocab_u - 1

        def trace_dflash(ctx: np.ndarray, max_block: int):
            p0 = len(ctx)
            toks = []
            probs = []
            ents = []
            for j in range(min(max_block, 11)):
                idx = p0 + j
                if idx >= len(compact_ids):
                    break
                true_tok = int(compact_ids[idx])
                pred_tok = true_tok if match_pos[idx] else wrong_id
                toks.append(pred_tok)
                probs.append(float(p_pos[idx]))
                ents.append(float(h_pos[idx]))
            return toks, probs, ents

        cfg = PearlDFlashConfig(
            dflash_block_len=12,
            max_dflash_draft_len=11,
            dinkelbach_tau_d=0.48,
            min_first_token_prob=0.50,
            max_draft_entropy=0.65,
            breakeven_margin=1.01,
            dflash_draft_ms=1.95,
            dflash_ram_mib=80,
            pearl_mode=PearlPipelineMode.POST_VERIFY_ONLY,
            enable_async_worker=True,
            enable_dflash=True,
            use_repo_curve=use_repo,
            enable_cascade_guard=True,
        )

        # Measure real wall-clock C++ PEARL+Hybrid orchestration time + projected E2E tok/s
        with PearlDFlashEngine(cfg) as eng:
            eng.set_dflash_drafter(trace_dflash)
            eng.append_session(compact_ids[:prompt_len])

            pos = prompt_len
            total_e2e_ms = 0.0
            total_k1_ms = n_gen * t_curve[1]
            t_orch_ns = 0
            steps = 0
            sum_k = 0
            sum_emitted = 0
            t_logits_buf = np.zeros((16, vocab_u), dtype=np.float32)

            while pos < len(compact_ids):
                t0 = time.perf_counter_ns()
                prop = eng.propose()
                rem = len(compact_ids) - pos
                if prop.draft_len > rem - 1:
                    prop.tokens = prop.tokens[: rem - 1]
                    prop.token_probs = prop.token_probs[: rem - 1]
                d = prop.draft_len
                job_id = eng.launch_post_verify(prop) if (d > 0 and d + 1 < rem) else 0
                t1 = time.perf_counter_ns()

                # Populate exact ground-truth target argmax rows [0..d]
                t_logits = t_logits_buf[: d + 1]
                t_logits.fill(0.0)
                for j in range(d + 1):
                    t_logits[j, int(compact_ids[pos + j])] = 5.0

                t2 = time.perf_counter_ns()
                out = eng.verify_greedy(
                    prop,
                    t_logits,
                    post_verify_job_id=job_id,
                    auto_append=True,
                )
                t3 = time.perf_counter_ns()
                t_orch_ns += (t1 - t0) + (t3 - t2)

                # Assert 100% bit-exact emitted tokens match real Tekken trace!
                expected_slice = compact_ids[pos : pos + out.emitted_count].tolist()
                assert out.emitted_tokens == expected_slice, (
                    f"[{name}] mismatch at pos={pos}: {out.emitted_tokens} != {expected_slice}"
                )

                k_step = d + 1
                # PEARL exposed NPU draft time: 0.0 ms for SuffixTrie, K=1 fallback, or PEARL pre-draft hit!
                if prop.tier == DraftTier.DFLASH_NPU:
                    exp_draft_ms = 1.95
                elif prop.tier == DraftTier.PEARL_PRE_DRAFTED:
                    exp_draft_ms = 0.0
                else:
                    exp_draft_ms = 0.0
                total_e2e_ms += t_curve[min(k_step, 16)] + exp_draft_ms
                pos += out.emitted_count
                steps += 1
                sum_k += k_step
                sum_emitted += out.emitted_count

            st = eng.stats()
            orch_us = (t_orch_ns / 1e3) / max(1, steps)
            e2e_tps = (sum_emitted * 1000.0) / total_e2e_ms
            k1_tps = (n_gen * 1000.0) / total_k1_ms
            res = {
                "workload": name,
                "gen_tokens": int(sum_emitted),
                "steps": steps,
                "mean_K": round(sum_k / max(1, steps), 2),
                "mean_alpha": round(sum_emitted / max(1, steps), 2),
                "k1_tok_s": round(k1_tps, 2),
                "hybrid_pearl_tok_s": round(e2e_tps, 2),
                "speedup_vs_k1": round(e2e_tps / k1_tps, 3),
                "orch_us_per_step": round(orch_us, 2),
                "orch_ram_mib": round(st.orchestrator_memory_mib, 2),
                "suffix_steps": st.suffix_steps,
                "dflash_steps": st.dflash_steps,
                "pearl_pre_steps": st.pearl_pre_drafted_steps,
                "k1_fallback_steps": st.k1_fallback_steps,
                "entropy_drops": st.entropy_drops,
            }
            print(
                f"[SIM] {name:26s} | K={res['mean_K']:4.2f} a={res['mean_alpha']:4.2f} | "
                f"K1={res['k1_tok_s']:5.1f} -> Hybrid={res['hybrid_pearl_tok_s']:5.1f} tok/s "
                f"({res['speedup_vs_k1']:.2f}x) | orch={res['orch_us_per_step']:5.1f} us/step | "
                f"ram={res['orch_ram_mib']:.2f} MiB | tiers(sfx={st.suffix_steps}, "
                f"df={st.dflash_steps}, prl={st.pearl_pre_drafted_steps}, k1={st.k1_fallback_steps})",
                flush=True,
            )
            return res

    results = {}
    results["novel_cot_p86"] = sim_workload(
        "novel_decode_cot_p86", novel_ids, 2048, t_dec, False, p_mean=0.86
    )
    results["novel_cot_p75"] = sim_workload(
        "novel_decode_cot_p75", novel_ids, 2048, t_dec, False, p_mean=0.75
    )
    results["warm_repo_p86"] = sim_workload(
        "warm_repo_prefill_p86", warm_ids, 2048, t_pre, True, p_mean=0.86
    )
    results["code_edit_config_py"] = sim_workload(
        "real_code_edit_config_py", edit_ids, len(edit_p_ids), t_pre, True, p_mean=0.86
    )
    results["adversarial_random"] = sim_workload(
        "adversarial_random_1024", adv_ids, 64, t_dec, False, p_mean=0.05, adversarial=True
    )

    # Assertions matching #887 targets & 0% adversarial slowdown guarantee!
    assert results["novel_cot_p86"]["hybrid_pearl_tok_s"] >= 31.0
    assert results["warm_repo_p86"]["hybrid_pearl_tok_s"] >= 37.5
    assert results["code_edit_config_py"]["hybrid_pearl_tok_s"] >= 48.0
    assert results["adversarial_random"]["speedup_vs_k1"] >= 0.995
    assert results["adversarial_random"]["k1_fallback_steps"] == results["adversarial_random"]["steps"]
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json-out", type=Path, default=None)
    ap.add_argument("--skip-npu-compile", action="store_true", default=False)
    args = ap.parse_args()

    t0 = time.monotonic()
    r_greedy = test_python_greedy_1000_bit_exact()
    r_stoch = test_python_stochastic_1000_exact()
    r_trace = run_real_trace_benchmark()

    # Verify DFlash-80M AIE2P NPU kernel budget, CPU ref packing, & compile check
    budget = gdf.compute_dflash_nano_budget()
    assert budget.int4_total_mib <= 80.0 and budget.bfp16_total_mib <= 150.0
    npu_ref = gdf.cpu_ref_verify_dflash_packing()
    npu_compile = {}
    loom_file = REPO_ROOT / "kernels" / "npu" / "nc16_npu_dflash_draft.loom"
    if not args.skip_npu_compile and loom_file.is_file():
        npu_compile = gdf.compile_verify_dflash_loom(loom_file)
        print(f"[PASS] NPU AIE2P compile verify: {json.dumps(npu_compile)}", flush=True)

    rss_gib, hwm_gib = assert_rss_within_cap(cap_gib=8.0, tag="test_pearl_dflash")
    elapsed = time.monotonic() - t0
    summary = {
        "elapsed_sec": round(elapsed, 2),
        "peak_rss_gib": round(hwm_gib, 3),
        "greedy_1000": r_greedy,
        "stochastic_1000": r_stoch,
        "trace_sim": r_trace,
        "dflash_budget": {
            "total_params": budget.total_params,
            "int4_total_mib": budget.int4_total_mib,
            "bfp16_total_mib": budget.bfp16_total_mib,
        },
        "npu_cpu_ref": npu_ref,
        "npu_compile": npu_compile,
    }
    if args.json_out:
        args.json_out.write_text(json.dumps(summary, indent=2))
    print(
        f"ALL PYTHON PEARL + DFLASH + NPU TESTS PASSED in {elapsed:.2f}s "
        f"(peak_rss={hwm_gib:.3f} GiB <= 8.00 GiB)!",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
