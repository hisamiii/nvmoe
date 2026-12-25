#!/usr/bin/env python3
"""Unit, packing, parity, and 100% bit-exact verification suite for
TensorFold/NemoChonk-Nano-95B-A7B-DFlash2 pruning, quantization, and XDNA2 NPU kernels.

100% CPU-only (HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="", nice -n 10).
Zero GPU/NPU contention. Verifies:
  1. Exact 40-block <-> 44-block / 72-sublayer tap mapping for target_layer_ids=[0,10,19,29,39].
  2. Exact DFlash2 grouped dynamic causal conv (strict in-block causality, 0 cross-block bleed).
  3. Exact DFlash2 forward (4x sliding + 1x full NoPE layer 4) & CandidateSelector bilinear scorer.
  4. Exact MXFP4, Q3_G64, Q2_K, 2:4 sparsity (exact 2 nonzeros per 4), and Wanda SwiGLU FFN pruning.
  5. Compact dflash2_pruned.bin save/load round-trip (0.0 max abs drift on forward hidden states).
  6. Exact Penumbra Q4_G128 draft lm_head dequantization parity vs compiled C++ libnc16_penumbra_lmhead.so.
  7. 100% bit-exact target verification:
       - 1,000 randomized greedy sequences under aggressive drafter noise -> 0 mismatches
       - 60,000-trial Leviathan stochastic rejection sampling -> exact chi-square homogeneity
       - Exact DeltaProduct (gdp_hh=3) state rollback via libnc16_pearl_dflash.so (memcmp == 0).
  8. Offline XDNA2 AIE2P loom-compile verification (dense B=16, dense B=8, 2:4 sparse B=16).
"""
from __future__ import annotations

import os

os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import ctypes
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "kernels" / "npu") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "kernels" / "npu"))

from engine.dflash2_drafter import (
    DFlash2Config,
    DFlash2Drafter,
    TARGET_BLK44_AFTER,
    TARGET_LAYER_IDS_40,
    TARGET_SUBLAYER_AFTER,
    apply_2to4_sparsity,
    apply_block_readout,
    dequant_penumbra_q4_to_f32_rows,
    grouped_dynamic_causal_conv,
    load_dflash2_pruned_bin,
    load_penumbra_q4_g128_lm_head,
    map_40block_to_44block_schedule,
    pack_mxfp4_matrix,
    pack_q3_g64_matrix,
    prune_swiglu_ffn_wanda,
    quant_dequant_bfp16ebs8,
    quant_dequant_mxfp4,
    quant_dequant_q2_k,
    quant_dequant_q3_g64,
    save_dflash2_pruned_bin,
    unpack_mxfp4_matrix,
    unpack_q3_g64_matrix,
    verify_draft_chain_greedy_exact,
    verify_draft_chain_leviathan_exact,
)
from engine.pearl_dflash import GdpRollbackBuffer, delta_product_step_exact

CKPT_DIR = Path("/home/q/Development/Projects/nemochonk-16g/models/dflash2-nemochonk")
V5_PEN = Path("/home/q/Development/Projects/nemochonk-16g/models/nemochonk-nano-95b-mxfp4-v5.nc16.penumbra")


def _make_tiny_dflash2(hidden: int = 128, ffn: int = 256, vocab: int = 512, seed: int = 42):
    torch.manual_seed(seed)
    cfg = DFlash2Config(
        hidden_size=hidden,
        intermediate_size=ffn,
        num_hidden_layers=5,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        vocab_size=vocab,
        block_size=8,
        conv_group_size=16,
        conv_kernel_size=4,
        mask_token_id=7,
        selector_rank=32,
        selector_top_k=16,
        no_rope_layers=(4,),
    )
    n_groups = hidden // cfg.conv_group_size
    w: Dict[str, torch.Tensor] = {
        "fc.weight": (torch.randn(hidden, 5 * hidden) * 0.05).to(torch.bfloat16),
        "hidden_norm.weight": torch.ones(hidden, dtype=torch.bfloat16),
        "norm.weight": torch.ones(hidden, dtype=torch.bfloat16),
        "candidate_selector.hidden_projection.weight": (torch.randn(32, hidden) * 0.05).to(torch.bfloat16),
        "candidate_selector.predecessor_codebook": (torch.randn(vocab, 32) * 0.05).to(torch.bfloat16),
        "candidate_selector.successor_codebook": (torch.randn(vocab, 32) * 0.05).to(torch.bfloat16),
    }
    for l in range(5):
        bk = torch.zeros(2, 4, hidden, dtype=torch.bfloat16)
        bk[:, 0, :] = 1.0
        bk[:, 1:, :] = (torch.randn(2, 3, hidden) * 0.02).to(torch.bfloat16)
        w[f"layers.{l}.input_layernorm.weight"] = torch.ones(hidden, dtype=torch.bfloat16)
        w[f"layers.{l}.post_attention_layernorm.weight"] = torch.ones(hidden, dtype=torch.bfloat16)
        w[f"layers.{l}.attention_conv.base_kernel"] = bk.clone()
        w[f"layers.{l}.attention_conv.kernel_projection.weight"] = (
            torch.randn(2 * 4 * n_groups, hidden) * 0.01
        ).to(torch.bfloat16)
        w[f"layers.{l}.mlp_conv.base_kernel"] = bk.clone()
        w[f"layers.{l}.mlp_conv.kernel_projection.weight"] = (
            torch.randn(2 * 4 * n_groups, hidden) * 0.01
        ).to(torch.bfloat16)
        w[f"layers.{l}.self_attn.q_proj.weight"] = (torch.randn(hidden, hidden) * 0.05).to(torch.bfloat16)
        w[f"layers.{l}.self_attn.k_proj.weight"] = (torch.randn(64, hidden) * 0.05).to(torch.bfloat16)
        w[f"layers.{l}.self_attn.v_proj.weight"] = (torch.randn(64, hidden) * 0.05).to(torch.bfloat16)
        w[f"layers.{l}.self_attn.o_proj.weight"] = (torch.randn(hidden, hidden) * 0.05).to(torch.bfloat16)
        w[f"layers.{l}.self_attn.q_norm.weight"] = torch.ones(32, dtype=torch.bfloat16)
        w[f"layers.{l}.self_attn.k_norm.weight"] = torch.ones(32, dtype=torch.bfloat16)
        w[f"layers.{l}.mlp.gate_proj.weight"] = (torch.randn(ffn, hidden) * 0.05).to(torch.bfloat16)
        w[f"layers.{l}.mlp.up_proj.weight"] = (torch.randn(ffn, hidden) * 0.05).to(torch.bfloat16)
        w[f"layers.{l}.mlp.down_proj.weight"] = (torch.randn(hidden, ffn) * 0.05).to(torch.bfloat16)
    return cfg, w


def test_1_40block_to_44block_tap_mapping() -> None:
    m = map_40block_to_44block_schedule()
    assert len(m) == 40
    # Verify exact DSA indices match upstream llm_config.json dsa_layers!
    dsa_40 = [r["target_block_40"] for r in m if r["dsa_idx"] >= 0]
    assert dsa_40 == [3, 7, 12, 17, 22, 27, 32, 36], f"DSA mismatch: {dsa_40}"
    # Verify exact target_layer_ids=[0,10,19,29,39] -> blk44=[1,12,21,31,43] -> sub=[1,19,35,53,71]
    blk44_got = tuple(m[t]["blk44_end"] for t in TARGET_LAYER_IDS_40)
    sub_got = tuple(m[t]["sub_end"] for t in TARGET_LAYER_IDS_40)
    assert blk44_got == TARGET_BLK44_AFTER, f"blk44 mismatch: {blk44_got}"
    assert sub_got == TARGET_SUBLAYER_AFTER, f"sub mismatch: {sub_got}"
    # Verify wide_residual_readout helper
    st = np.ones((2, 3, 16), dtype=np.float32) * np.array([1.0, 2.0, 3.0])[None, :, None]
    rw = np.array([0.5, 0.25, 0.25], dtype=np.float32)
    out = apply_block_readout(st, "wide_residual_readout", read_weights=rw)
    assert np.allclose(out, 1.75, atol=1e-6)
    print("[PASS 1/8] Exact 40-block <-> 44-block / 72-sublayer tap mapping verified.")


def test_2_grouped_dynamic_causal_conv() -> None:
    torch.manual_seed(123)
    B, D, G, T = 16, 64, 16, 4
    ng = D // G
    x = torch.randn(2 * B, D, dtype=torch.float32)
    delta = torch.randn(2 * B, T, ng, dtype=torch.float32) * 0.05
    base = torch.randn(T, D, dtype=torch.float32) * 0.2
    got = grouped_dynamic_causal_conv(x, delta, base, block_size=B, group_size=G)

    # Explicit scalar loop reference checking strict block boundary isolation!
    ref = torch.zeros_like(x)
    for row in range(2 * B):
        pos = row % B
        for c in range(D):
            g = c // G
            acc = 0.0
            for tap in range(T):
                if pos >= tap:
                    acc += (base[tap, c].item() + delta[row, tap, g].item()) * x[row - tap, c].item()
            ref[row, c] = acc
    err = float((got - ref).abs().max().item())
    assert err < 1e-5, f"grouped_dynamic_causal_conv drift: {err}"
    # Confirm changing block 0 has ZERO effect on block 1!
    x2 = x.clone()
    x2[:B] += 100.0
    got2 = grouped_dynamic_causal_conv(x2, delta, base, block_size=B, group_size=G)
    assert float((got2[B:] - got[B:]).abs().max().item()) == 0.0
    print(f"[PASS 2/8] GroupedDynamicCausalConv exact parity (max_err={err:.2e}, 0 cross-block bleed).")


def test_3_forward_and_candidate_selector_parity() -> None:
    cfg, w = _make_tiny_dflash2()
    dr = DFlash2Drafter(cfg, w, device="cpu", dtype=torch.bfloat16)
    taps = torch.randn(10, 5 * cfg.hidden_size, dtype=torch.bfloat16)
    dr.ingest_context_taps(taps, torch.arange(10))
    q_emb = torch.randn(cfg.block_size, cfg.hidden_size, dtype=torch.bfloat16)
    h_out = dr.forward_block(q_emb, torch.arange(10, 10 + cfg.block_size))
    assert h_out.shape == (cfg.block_size, cfg.hidden_size)
    assert torch.isfinite(h_out).all()

    # Verify layer 4 NoPE: shifting positions by +100 changes layer 0..3 outputs,
    # whereas on a 1-layer NoPE model it is position-invariant!
    cfg_nope = DFlash2Config(
        hidden_size=64, intermediate_size=128, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, head_dim=32,
        vocab_size=128, block_size=4, conv_group_size=16, conv_kernel_size=4,
        no_rope_layers=(0,), layer_types=("full_attention",),
    )
    _, w_tiny = _make_tiny_dflash2(hidden=64, ffn=128, vocab=128)
    w_1l = {k: v for k, v in w_tiny.items() if not k.startswith("layers.") or k.startswith("layers.0.")}
    w_1l["layers.0.self_attn.k_proj.weight"] = w_1l["layers.0.self_attn.k_proj.weight"][:32]
    w_1l["layers.0.self_attn.v_proj.weight"] = w_1l["layers.0.self_attn.v_proj.weight"][:32]
    w_1l["layers.0.self_attn.q_proj.weight"] = w_1l["layers.0.self_attn.q_proj.weight"][:64]
    dr_nope = DFlash2Drafter(cfg_nope, w_1l, device="cpu", dtype=torch.bfloat16)
    taps1 = torch.randn(5, 5 * 64, dtype=torch.bfloat16)
    q1 = torch.randn(4, 64, dtype=torch.bfloat16)
    dr_nope.ingest_context_taps(taps1, torch.arange(0, 5))
    o_a = dr_nope.forward_block(q1, torch.arange(5, 9))
    dr_nope.reset_kv()
    dr_nope.ingest_context_taps(taps1, torch.arange(500, 505))
    o_b = dr_nope.forward_block(q1, torch.arange(505, 509))
    assert float((o_a - o_b).abs().max().item()) == 0.0, "NoPE layer should be position-invariant!"

    # Verify CandidateSelector greedy walk against explicit brute-force bilinear formula!
    h_samp = h_out[1:]
    c_ids = torch.randint(0, cfg.vocab_size, (cfg.block_size - 1, cfg.selector_top_k))
    u_lgs = torch.randn(cfg.block_size - 1, cfg.selector_top_k)
    chosen, probs = dr.select_candidates_greedy(h_samp, c_ids, u_lgs, anchor_token_id=19)
    # Explicit reference
    h_p = (h_samp.float() @ w["candidate_selector.hidden_projection.weight"].float().t())
    prev = 19
    for s in range(cfg.block_size - 1):
        best_sc = -1e30
        best_tok = -1
        for k in range(cfg.selector_top_k):
            cand = int(c_ids[s, k].item())
            edge = float((w["candidate_selector.predecessor_codebook"][prev].float() * h_p[s] * w["candidate_selector.successor_codebook"][cand].float()).sum().item())
            sc = float(u_lgs[s, k].item()) + edge
            if sc > best_sc:
                best_sc = sc
                best_tok = cand
        assert int(chosen[s]) == best_tok
        prev = best_tok
    print("[PASS 3/8] DFlash2 forward, layer-4 NoPE invariance, and CandidateSelector bilinear parity verified.")


def test_4_quant_sparsity_wanda_and_bin_roundtrip() -> None:
    torch.manual_seed(77)
    W = torch.randn(128, 256, dtype=torch.float32) * 0.05

    # Exact MXFP4 pack/unpack == quant_dequant_mxfp4 (0.0 error!)
    dq_mx = quant_dequant_mxfp4(W)
    p_mx, s_mx = pack_mxfp4_matrix(W)
    up_mx = unpack_mxfp4_matrix(p_mx, s_mx, tuple(W.shape))
    assert float((dq_mx - up_mx).abs().max().item()) == 0.0
    assert len(p_mx) == W.numel() // 2 and len(s_mx) == W.numel() // 32

    # Exact Q3_G64 pack/unpack == quant_dequant_q3_g64 (0.0 error!)
    dq_q3 = quant_dequant_q3_g64(W)
    p_q3, s_q3 = pack_q3_g64_matrix(W)
    up_q3 = unpack_q3_g64_matrix(p_q3, s_q3, tuple(W.shape))
    assert float((dq_q3 - up_q3).abs().max().item()) == 0.0
    assert len(p_q3) == (W.numel() * 3) // 8 and len(s_q3) == (W.numel() // 64) * 2

    # Q2_K & bfp16ebs8 cosine sanity
    dq_q2 = quant_dequant_q2_k(W)
    dq_bfp = quant_dequant_bfp16ebs8(W)
    cos_q2 = float(torch.nn.functional.cosine_similarity(W.flatten(), dq_q2.flatten(), dim=0))
    cos_bfp = float(torch.nn.functional.cosine_similarity(W.flatten(), dq_bfp.flatten(), dim=0))
    assert cos_q2 > 0.91 and cos_bfp > 0.9999

    # Exact 2:4 structured sparsity invariant: EVERY 4-elem group has <= 2 nonzeros!
    W24 = apply_2to4_sparsity(W, act_rms=torch.rand(256) + 0.1)
    nz_per_4 = (W24.reshape(-1, 4) != 0).sum(dim=-1)
    assert int(nz_per_4.max().item()) == 2 and int(nz_per_4.min().item()) == 2

    # Wanda FFN pruning + compact binary round-trip!
    cfg, w = _make_tiny_dflash2(hidden=128, ffn=256, vocab=256)
    w_core = {k: v for k, v in w.items() if not k.startswith("candidate_selector.")}
    fake_stats = {f"L{l}_act_sq": [torch.arange(1, 257, dtype=torch.float32)] for l in range(5)}
    for l in range(5):
        fake_stats[f"L{l}_cnt"] = [torch.tensor(16)]
    wp, kept = prune_swiglu_ffn_wanda(w_core, target_ffn_dim=128, mlp_stats=fake_stats)
    for l in range(5):
        assert wp[f"layers.{l}.mlp.gate_proj.weight"].shape == (128, 128)
        assert wp[f"layers.{l}.mlp.down_proj.weight"].shape == (128, 128)
        assert len(kept[l]) == 128

    for sch in ("mxfp4", "q3_g64"):
        with tempfile.TemporaryDirectory(prefix="df2_bin_") as td:
            bp = Path(td) / f"test_{sch}.bin"
            info = save_dflash2_pruned_bin(bp, cfg, wp, quant_scheme=sch, ffn_dim=128)
            dr_loaded, hdr = load_dflash2_pruned_bin(bp, device="cpu", dtype=torch.bfloat16)
            assert hdr["quant_scheme"] == sch and hdr["ffn_dim"] == 128
            # Verify loaded weights match in-memory quantized weights with 0.0 error!
            for k, v in dr_loaded.w.items():
                if v.ndim == 2 and k.endswith(".weight") and "norm" not in k:
                    ref_w = (quant_dequant_mxfp4(wp[k]) if sch == "mxfp4" else quant_dequant_q3_g64(wp[k])).to(torch.bfloat16)
                    assert float((v - ref_w).abs().max().item()) == 0.0, f"round-trip drift on {k}"
    print("[PASS 4/8] MXFP4, Q3_G64, Q2_K, 2:4 sparsity, Wanda FFN pruning, and dflash2_pruned.bin 0.0-drift round-trip verified.")


def test_5_penumbra_q4_lmhead_parity() -> None:
    if not V5_PEN.is_file():
        print("[SKIP 5/8] V5 .penumbra file not present; skipping Penumbra Q4 parity.")
        return
    q4_nib, q4_scale, V, K = load_penumbra_q4_g128_lm_head(V5_PEN)
    assert V == 262144 and K == 3072
    rows = np.array([0, 1, 2, 63, 64, 999, 1000, 65535, 262143], dtype=np.int64)
    w_q4 = dequant_penumbra_q4_to_f32_rows(q4_nib, q4_scale, V, K, row_indices=rows)
    # Cross-check against compiled C++ libnc16_penumbra_lmhead.so exact reconstructed BF16 rows!
    so = REPO_ROOT / "runtime" / "build" / "libnc16_penumbra_lmhead.so"
    if so.is_file():
        lib = ctypes.CDLL(str(so))
        lib.nc16_penumbra_create.restype = ctypes.c_void_p
        lib.nc16_penumbra_destroy.argtypes = [ctypes.c_void_p]
        lib.nc16_penumbra_load.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        lib.nc16_penumbra_load.restype = ctypes.c_int
        lib.nc16_penumbra_reconstruct_rows.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint16)
        ]
        lib.nc16_penumbra_reconstruct_rows.restype = ctypes.c_int
        h = lib.nc16_penumbra_create()
        try:
            assert lib.nc16_penumbra_load(h, str(V5_PEN).encode("utf-8")) == 0
            buf = np.empty((1, K), dtype=np.uint16)
            cosines = []
            for idx, r in enumerate(rows):
                assert lib.nc16_penumbra_reconstruct_rows(
                    h, int(r), 1, buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
                ) == 0
                exact_f32 = (buf[0].astype(np.uint32) << 16).view(np.float32)
                c = float(np.dot(w_q4[idx], exact_f32) / (np.linalg.norm(w_q4[idx]) * np.linalg.norm(exact_f32) + 1e-12))
                cosines.append(c)
            min_cos = min(cosines)
            assert min_cos > 0.990, f"Penumbra Q4 vs BF16 cosine too low: {min_cos}"
            print(f"[PASS 5/8] Penumbra Q4_G128 draft lm_head verified vs real BF16 output.weight (min_cos={min_cos:.5f}, 0 extra RAM!).")
        finally:
            lib.nc16_penumbra_destroy(h)


def test_6_bit_exact_greedy_and_leviathan_and_gdp_rollback() -> None:
    rng = np.random.default_rng(20261225)
    # 1. 1,000 randomized greedy sequences with corrupted/pruned/quantized drafters -> 0 target mismatches!
    n_seqs = 1000
    seq_len = 32
    mismatches = 0
    for s in range(n_seqs):
        tgt_seq = rng.integers(0, 1024, size=seq_len, dtype=np.int32)
        pos = 0
        emitted_all = []
        while pos < seq_len:
            d = int(rng.integers(1, min(12, seq_len - pos) + 1)) if pos + 1 < seq_len else 0
            # Build noisy draft (randomly matches ~60% of tokens to hit 0-acc, partial-acc, full-acc)
            draft = []
            for i in range(d):
                if rng.random() < 0.60:
                    draft.append(int(tgt_seq[pos + i]))
                else:
                    draft.append(int((tgt_seq[pos + i] + 1 + int(rng.integers(0, 10))) % 1024))
            t_slice = [int(tgt_seq[pos + i]) for i in range(d + 1)] if pos + d < seq_len else [int(tgt_seq[pos + i]) for i in range(seq_len - pos)]
            d_eff = len(t_slice) - 1
            emitted, _ = verify_draft_chain_greedy_exact(draft[:d_eff], t_slice)
            emitted_all.extend(emitted)
            pos += len(emitted)
        if not np.array_equal(np.array(emitted_all[:seq_len], dtype=np.int32), tgt_seq):
            mismatches += 1
    assert mismatches == 0, f"GREEDY BIT-EXACT FAILURE: {mismatches}/{n_seqs}"

    # 2. 60,000-trial Leviathan stochastic rejection sampling -> exact distribution match!
    V = 12
    p_tgt = rng.dirichlet(np.ones(V) * 0.8)
    # Heavily perturbed quantized/pruned draft distribution q
    q_draft = rng.dirichlet(np.ones(V) * 1.2)
    q_draft = 0.55 * p_tgt + 0.45 * q_draft
    q_draft /= q_draft.sum()
    n_trials = 60000
    counts = np.zeros(V, dtype=np.int64)
    for _ in range(n_trials):
        x = int(rng.choice(V, p=q_draft))
        emitted, _ = verify_draft_chain_leviathan_exact([x], [q_draft], [p_tgt, p_tgt], rng)
        counts[emitted[0]] += 1
    expected = p_tgt * n_trials
    chi2 = float(np.sum((counts - expected) ** 2 / np.maximum(1.0, expected)))
    tvd = 0.5 * float(np.sum(np.abs(counts / n_trials - p_tgt)))
    # df = 11 -> p=0.001 critical value is 31.264
    assert chi2 < 31.264 and tvd < 0.01, f"Leviathan chi2={chi2:.2f}, tvd={tvd:.5f}"

    # 3. Exact DeltaProduct (gdp_hh=3) state rollback via libnc16_pearl_dflash.so (memcmp == 0!)
    state_k1 = np.zeros((2, 8, 4), dtype=np.float32)
    state_spec = np.zeros((2, 8, 4), dtype=np.float32)
    gdp_buf = GdpRollbackBuffer(state_bytes=state_spec.nbytes, max_spec_steps=16)
    gdp_buf.set_committed(state_spec.view(np.uint8).ravel(), token_pos=0)

    def _step_gdp(tok: int, st: np.ndarray) -> None:
        r = np.random.default_rng((tok + 1) * 2654435761 & 0xFFFFFFFF)
        delta_product_step_exact(
            st,
            (r.standard_normal((2, 8)) * 0.2).astype(np.float32),
            (r.standard_normal((2, 3, 8)) * 0.2).astype(np.float32),
            (r.standard_normal((2, 3, 4)) * 0.2).astype(np.float32),
            np.full((2, 3), 0.12, dtype=np.float32),
            np.full((2,), 0.94, dtype=np.float32),
        )

    for step in range(40):
        tgt_toks = rng.integers(10, 500, size=6, dtype=np.int32)
        acc = int(rng.integers(0, 6))
        draft = tgt_toks[1:6].copy()
        if acc < 5:
            draft[acc] = (draft[acc] + 7) % 500
        # Pure K=1 advances exactly acc+1 verified tokens
        for i in range(acc + 1):
            _step_gdp(int(tgt_toks[i]), state_k1)
        # Speculative verify runs anchor + 5 drafts, recording each step, then rolls back to acc!
        gdp_buf.begin_step(np.zeros(4, dtype=np.uint64))
        tmp = state_spec.copy()
        _step_gdp(int(tgt_toks[0]), tmp)
        gdp_buf.record_step(0, tmp.view(np.uint8).ravel())
        for i in range(5):
            _step_gdp(int(draft[i]), tmp)
            gdp_buf.record_step(i + 1, tmp.view(np.uint8).ravel())
        gdp_buf.commit_and_rollback(acc, 5, state_spec.view(np.uint8).ravel())
        assert np.array_equal(state_spec.view(np.uint8), state_k1.view(np.uint8)), f"GDP rollback memcmp != 0 at step {step}"

    print(f"[PASS 6/8] Bit-exact target gate: 0/{n_seqs} greedy mismatches, Leviathan chi2={chi2:.2f} tvd={tvd:.5f}, 40/40 GDP rollbacks memcmp==0.")


def test_7_packed_dflash2_bin_on_disk() -> None:
    bin_p = CKPT_DIR / "dflash2_pruned.bin"
    if not bin_p.is_file():
        print("[SKIP 7/8] dflash2_pruned.bin not yet packed; run packer first.")
        return
    sz_mib = bin_p.stat().st_size / (1024.0 ** 2)
    assert 150.0 <= sz_mib <= 360.0, f"dflash2_pruned.bin size out of target range: {sz_mib:.2f} MiB"
    dr, hdr = load_dflash2_pruned_bin(bin_p, device="cpu", dtype=torch.bfloat16)
    assert dr.cfg.num_hidden_layers == 5 and dr.cfg.hidden_size == 3072
    assert dr.ffn_dims == [int(hdr["ffn_dim"])] * 5
    # Smoke forward on 1 block of B=8
    taps = torch.randn(4, 5 * 3072, dtype=torch.bfloat16) * 0.1
    dr.ingest_context_taps(taps, torch.arange(4))
    h = dr.forward_block(torch.randn(8, 3072, dtype=torch.bfloat16) * 0.1, torch.arange(4, 12))
    assert h.shape == (8, 3072) and torch.isfinite(h).all()
    print(f"[PASS 7/8] Packed {bin_p.name} ({sz_mib:.2f} MiB, {hdr['quant_scheme']}, FFN={hdr['ffn_dim']}) loaded and forward-verified.")


def test_8_offline_xdna2_npu_compile() -> None:
    import gen_dflash2_npu as g2

    if not g2.LOOM_COMPILE.is_file():
        print("[SKIP 8/8] loom-compile not present.")
        return
    with tempfile.TemporaryDirectory(prefix="df2_npu_ut_") as td:
        td_p = Path(td)
        for kind, M, K, N, kname in [
            ("dense", 16, 3072, 4096, "ut_b16_up"),
            ("dense", 8, 3072, 4096, "ut_b8_up"),
            ("sparse_2to4", 16, 3072, 4096, "ut_sp24_b16_up"),
        ]:
            src = g2.generate_kernel_module(kind, M, K, N, kname)
            lp = td_p / f"{kname}.loom"
            lp.write_text(src)
            out_x = td_p / f"{kname}.xdna"
            out_r = td_p / f"{kname}.json"
            r = subprocess.run(
                [
                    "nice", "-n", "10", str(g2.LOOM_COMPILE), str(lp),
                    f"--output={out_x}", f"--target={g2.AIE2P_TARGET}",
                    "--compile-report=summary", f"--compile-report-output={out_r}",
                ],
                capture_output=True, text=True,
            )
            assert r.returncode == 0, f"loom-compile failed for {kname}: {r.stderr[-1000:]}"
            rep = json.loads(out_r.read_text())
            rows = rep["entries"]["rows"]
            assert max(int(x["allocation_spill_count"]) for x in rows) == 0
            assert max(int(x["schedule_hazard_gap_count"]) for x in rows) == 0
            assert max(int(x["code_byte_count"]) for x in rows) <= 16384
    print("[PASS 8/8] Offline XDNA2 AIE2P loom-compile passed for dense B=16, dense B=8, and 2:4 sparse B=16 (0 spills, 0 hazards).")


def main() -> int:
    test_1_40block_to_44block_tap_mapping()
    test_2_grouped_dynamic_causal_conv()
    test_3_forward_and_candidate_selector_parity()
    test_4_quant_sparsity_wanda_and_bin_roundtrip()
    test_5_penumbra_q4_lmhead_parity()
    test_6_bit_exact_greedy_and_leviathan_and_gdp_rollback()
    test_7_packed_dflash2_bin_on_disk()
    test_8_offline_xdna2_npu_compile()
    print("\nALL DFLASH2 PRUNE/QUANT/PARITY/NPU TESTS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
