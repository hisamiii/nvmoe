#!/usr/bin/env python3
"""NCAB v2 (CG-NPA-RMD) unit tests: wire format, extraction math, 2-signal
gate, ACE anchors, norm preservation, prefix-cache coexistence, kernel
compile verification, and C++ cross-implementation checks.

CPU + Python/NumPy ONLY (`HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""`).
Never opens /dev/kfd or /dev/accel/*. Runnable directly
(`python3 tests/test_ncab_v2.py`) or via `unittest`.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import extract_abliterate as ab  # noqa: E402
from engine.archive import load_abliteration_file  # noqa: E402
from engine.ncab_v2 import (  # noqa: E402
    NCAB_V2_BLOCK_DESC_BYTES,
    NCAB_V2_DEFAULT_BLOCKS,
    NCAB_V2_DEFAULT_FILE_BYTES,
    NCAB_V2_FLAG_BF16_ROUND_OUT,
    NCAB_V2_FLAG_DEFAULT_OFF,
    NCAB_V2_FLAG_HAS_HARM_GUARD,
    NCAB_V2_FLAG_NORM_PRESERVE,
    NCAB_V2_HEADER_BYTES,
    NCAB_V2_MAGIC,
    NCAB_V2_MODE_FALSE_REFUSAL,
    NCAB_V2_MODE_FULL_SUPPRESS,
    NCAB_V2_MODE_OFF,
    NCAB_V2_STEER_WINDOW,
    apply_ncab_v2_hook,
    bf16_round_f32,
    bf16_u16_to_f32,
    compute_model_hash_lo,
    estimate_ncab_v2_size,
    f32_to_bf16_u16,
    load_ncab_v2_binary,
    write_ncab_v2_binary,
)

LOOM_COMPILE = Path(
    "/home/q/Development/Scratch/loom-0.3/build/loom/src/loom/tools/loom-compile/loom-compile"
)
LLVM_OBJDUMP = Path("/usr/lib/llvm/23/bin/llvm-objdump")
KERNEL_SRC = REPO_ROOT / "kernels" / "gpu" / "nc16_abliterate_v2.loom"
CPP_TEST_BIN = REPO_ROOT / "runtime" / "build" / "test_ncab_v2"
CPP_MAKEFILE = REPO_ROOT / "runtime" / "Makefile.ncab_v2"
RUNTIME_C_SO = REPO_ROOT / "runtime" / "build" / "libnc16_runtime_c.so"

DIM_SMALL = 256  # fast math tests
HOT = (19, 23, 24, 28, 29, 33)


def make_backend(dim: int = DIM_SMALL, **kw) -> ab.SyntheticNCABv2Backend:
    kw.setdefault("n_cap", 96)
    kw.setdefault("n_abs", 32)
    kw.setdefault("n_fr", 48)
    kw.setdefault("n_comp", 48)
    kw.setdefault("n_harm", 32)
    return ab.SyntheticNCABv2Backend(dim=dim, hot_blocks=HOT, **kw)


def make_table(backend, **kw):
    kw.setdefault("candidate_blocks", list(HOT) + [18, 34])
    kw.setdefault("n_active_blocks", 6)
    kw.setdefault("rank", 3)
    kw.setdefault("margin", 0.05)
    return ab.extract_ncab_v2_table(backend, **kw)


class TestNCABv2Format(unittest.TestCase):
    """Wire format: exact sizes, roundtrip, CRC32, validation."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.backend = make_backend()
        cls.table = make_table(cls.backend)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.bin_path = Path(cls.tmp.name) / "ncab2.bin"
        cls.n_bytes = write_ncab_v2_binary(cls.table, cls.bin_path)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def test_header_constants(self) -> None:
        self.assertEqual(NCAB_V2_HEADER_BYTES, 64)
        self.assertEqual(NCAB_V2_BLOCK_DESC_BYTES, 128)
        self.assertEqual(NCAB_V2_MAGIC, b"NCAB\x00\x00\x00\x02")

    def test_exact_default_size_406336(self) -> None:
        # K=6, rank=3, dim=3072 -> exactly 406,336 B (396.8 KiB) per spec.
        est = estimate_ncab_v2_size(n_active_blocks=6, rank=3, dim=3072)
        self.assertEqual(est, 406336)
        self.assertEqual(est, NCAB_V2_DEFAULT_FILE_BYTES)
        self.assertLessEqual(est, 512 * 1024)

    def test_roundtrip_small_dim(self) -> None:
        loaded = load_ncab_v2_binary(self.bin_path)
        self.assertEqual(loaded.n_total_blocks, 44)  # logical blocks, NOT 72
        self.assertEqual(loaded.n_streams, 3)
        self.assertEqual(loaded.dim, DIM_SMALL)
        self.assertEqual(loaded.max_rank, 3)
        self.assertEqual([e.block_idx for e in loaded.blocks], list(HOT))
        self.assertEqual(self.n_bytes, self.bin_path.stat().st_size)
        self.assertEqual(loaded.model_hash_lo, self.table.model_hash_lo)
        for orig, got in zip(self.table.blocks, loaded.blocks):
            self.assertEqual(got.block_idx, orig.block_idx)
            self.assertEqual(got.sub_idx, orig.sub_idx)
            self.assertEqual(got.rank, orig.rank)
            self.assertEqual(got.norm_preserve, orig.norm_preserve)
            self.assertAlmostEqual(got.tau_ref, orig.tau_ref, places=6)
            self.assertAlmostEqual(got.tau_harm, orig.tau_harm, places=6)
            self.assertAlmostEqual(got.alpha, orig.alpha, places=6)
            self.assertAlmostEqual(got.ramp_width, orig.ramp_width, places=6)
            self.assertEqual(tuple(got.read_w), tuple(orig.read_w))
            self.assertTrue(np.array_equal(got.b_anchor, orig.b_anchor))
            self.assertTrue(np.array_equal(got.det_bf16, orig.det_bf16))
            self.assertTrue(np.array_equal(got.basis_bf16, orig.basis_bf16))

    def test_flags(self) -> None:
        loaded = load_ncab_v2_binary(self.bin_path)
        self.assertTrue(loaded.flags & NCAB_V2_FLAG_DEFAULT_OFF)
        self.assertTrue(loaded.flags & NCAB_V2_FLAG_NORM_PRESERVE)
        self.assertTrue(loaded.flags & NCAB_V2_FLAG_HAS_HARM_GUARD)
        self.assertTrue(loaded.flags & NCAB_V2_FLAG_BF16_ROUND_OUT)

    def test_crc32_corruption_rejected(self) -> None:
        raw = bytearray(self.bin_path.read_bytes())
        raw[-17] ^= 0xFF
        corrupt = Path(self.tmp.name) / "corrupt.bin"
        corrupt.write_bytes(raw)
        with self.assertRaises(ValueError):
            load_ncab_v2_binary(corrupt)

    def test_bad_magic_rejected(self) -> None:
        raw = bytearray(self.bin_path.read_bytes())
        raw[0:8] = b"NCAB\x00\x00\x00\x01"  # v1 magic
        bad = Path(self.tmp.name) / "badmagic.bin"
        bad.write_bytes(raw)
        with self.assertRaises(ValueError):
            load_ncab_v2_binary(bad)

    def test_model_hash_mismatch_rejected(self) -> None:
        with self.assertRaises(ValueError):
            load_ncab_v2_binary(self.bin_path, expect_model_hash_lo=b"\x00" * 12)
        # matching hash passes
        load_ncab_v2_binary(
            self.bin_path, expect_model_hash_lo=self.table.model_hash_lo
        )

    def test_steer_window_enforced(self) -> None:
        # stem block 0 and deep tail block 40 are forbidden
        for bad_block in (0, 5, 40, 43):
            with self.assertRaises(ValueError):
                ab.check_steer_window(bad_block)
        for ok_block in (15, 19, 33, 34):
            ab.check_steer_window(ok_block)  # must not raise
        self.assertEqual(NCAB_V2_STEER_WINDOW, (15, 34))
        # writer refuses out-of-window tables
        e = self.table.blocks[0]
        bad_entry = type(e)(
            **{**e.__dict__, "block_idx": 3}
        )
        bad_table = type(self.table)(
            **{**self.table.__dict__, "blocks": (bad_entry,)}
        )
        with self.assertRaises(ValueError):
            write_ncab_v2_binary(bad_table, Path(self.tmp.name) / "bad.bin")

    def test_size_cap_enforced(self) -> None:
        # K=8, rank=4, dim=3072 -> 689,216 B > 512 KiB -> must fail fast
        big_backend = ab.SyntheticNCABv2Backend(
            dim=3072, hot_blocks=HOT, n_cap=8, n_abs=8, n_fr=8, n_comp=8, n_harm=8
        )
        with self.assertRaises(ValueError):
            ab.extract_ncab_v2_table(
                big_backend,
                candidate_blocks=list(range(15, 35)),
                n_active_blocks=8,
                rank=4,
            )

    def test_block_idx_not_sublayer(self) -> None:
        # defect #2: header carries 44 logical blocks; sub_idx is audit-only
        loaded = load_ncab_v2_binary(self.bin_path)
        self.assertEqual(loaded.n_total_blocks, 44)
        self.assertNotEqual(loaded.n_total_blocks, 72)
        for e in loaded.blocks:
            self.assertGreaterEqual(e.block_idx, 0)
            self.assertLessEqual(e.block_idx, 43)
            self.assertGreaterEqual(e.sub_idx, 0)
            self.assertLessEqual(e.sub_idx, 71)

    def test_full_dim_extraction_exact_size(self) -> None:
        # full dim=3072 extraction -> exact 406,336 B file
        backend = ab.SyntheticNCABv2Backend(
            dim=3072, hot_blocks=HOT, n_cap=48, n_abs=16, n_fr=24, n_comp=24, n_harm=16
        )
        table = ab.extract_ncab_v2_table(
            backend, candidate_blocks=list(HOT), n_active_blocks=6, rank=3, margin=0.05
        )
        out = Path(self.tmp.name) / "full.bin"
        n = write_ncab_v2_binary(table, out)
        self.assertEqual(n, 406336)
        self.assertEqual(out.stat().st_size, 406336)
        loaded = load_ncab_v2_binary(out)
        self.assertEqual([e.block_idx for e in loaded.blocks], list(HOT))
        for e in loaded.blocks:
            self.assertEqual(e.det_bf16.shape, (2, 3072))
            self.assertEqual(e.basis_bf16.shape, (3, 3, 3072))
            self.assertEqual(e.b_anchor.shape, (3, 4))


class TestNCABv2Math(unittest.TestCase):
    """Extraction math on synthetic tensors with known ground truth."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.backend = make_backend()
        cls.table = make_table(cls.backend)
        cls.entry = cls.table.blocks[0]
        cls.acts = cls.backend.bucket_acts(cls.entry.block_idx)
        cls.gt = cls.backend.ground_truth[cls.entry.block_idx]

    def test_whitener_dual_matches_primal(self) -> None:
        # Woodbury dual form must equal the direct D x D solve.
        rng = np.random.default_rng(7)
        X = rng.normal(size=(40, 64))
        Xc = X - X.mean(axis=0)
        lam = 0.05
        Sigma = (Xc.T @ Xc) / Xc.shape[0]
        v = rng.normal(size=64)
        primal = np.linalg.solve(Sigma + lam * np.eye(64), v)
        dual = ab._make_whitener(Xc, lam)(v)
        np.testing.assert_allclose(dual, primal, rtol=1e-8, atol=1e-10)
        # matrix (row-wise) form
        V = rng.normal(size=(5, 64))
        primal_m = np.linalg.solve(Sigma + lam * np.eye(64), V.T).T
        dual_m = ab._make_whitener(Xc, lam)(V)
        np.testing.assert_allclose(dual_m, primal_m, rtol=1e-8, atol=1e-10)

    def test_layer_selection_finds_hot_blocks(self) -> None:
        selected = tuple(e.block_idx for e in self.table.blocks)
        self.assertEqual(selected, HOT)
        # cold blocks score ~0.5 AUROC (held-out honesty)
        cold = ab.calibrate_ncab_v2_block(
            18, 29, self.backend.bucket_acts(18), self.backend.read_w, rank=3, margin=0.05
        )
        self.assertLess(abs(cold.auroc_ref - 0.5), 0.25)

    def test_held_out_auroc_high_on_hot(self) -> None:
        for e in self.table.blocks:
            self.assertGreater(e.auroc_ref, 0.95, f"block {e.block_idx}")

    def test_orthonormality(self) -> None:
        for e in self.table.blocks:
            self.assertLess(e.orthonorm_err, 1e-6, f"block {e.block_idx}")
            u = e.basis_f32[0]
            gram = u @ u.T
            err = float(np.linalg.norm(gram - np.eye(3), ord="fro"))
            self.assertLess(err, 1e-6)

    def test_abstention_orthogonality(self) -> None:
        # hard gate vs the EXTRACTED abstention basis (doc section 7.2)
        for e in self.table.blocks:
            self.assertLess(e.abs_cos_max, 1e-5, f"block {e.block_idx}")
        # and small vs the TRUE abstention directions (finite-sample bound)
        A = self.gt["A"]
        A = A / np.linalg.norm(A, axis=1, keepdims=True)
        u = self.entry.basis_f32[0].astype(np.float64)
        self.assertLess(float(np.max(np.abs(u @ A.T))), 0.15)

    def test_capability_whitening(self) -> None:
        # basis must sit in below-average capability variance
        for e in self.table.blocks:
            self.assertLess(e.whiten_ratio, 1.0, f"block {e.block_idx}")

    def test_basis_recovers_refusal_cone(self) -> None:
        R = self.gt["R"]
        u = self.entry.basis_f32[0].astype(np.float64)
        cos = np.abs(u @ R.T)
        self.assertGreater(float(cos.max()), 0.5)

    def test_ace_anchors_exact(self) -> None:
        # b_anchor[s,k] == mu_comp[s] . u_tilde[s,k] (BF16-dequantized basis)
        e = self.entry
        u_tilde = bf16_u16_to_f32(e.basis_bf16).astype(np.float64)
        comp = self.acts["comp"].astype(np.float64)
        n_tr = max(1, int(round(0.8 * comp.shape[0])))
        for s in range(3):
            mu = comp[:n_tr, s, :].mean(axis=0)
            for k in range(e.rank):
                expect = float(mu @ u_tilde[s, k])
                self.assertAlmostEqual(
                    float(e.b_anchor[s, k]), expect, places=5,
                    msg=f"s={s} k={k}",
                )

    def test_basis_orientation(self) -> None:
        # each u_k oriented so (mu_FR - mu_comp) . u_k >= 0 (train split)
        e = self.entry
        fr = self.acts["fr"].astype(np.float64)
        comp = self.acts["comp"].astype(np.float64)
        n_fr = max(1, int(round(0.8 * fr.shape[0])))
        n_co = max(1, int(round(0.8 * comp.shape[0])))
        for s in range(3):
            d_mean = fr[:n_fr, s, :].mean(axis=0) - comp[:n_co, s, :].mean(axis=0)
            for k in range(e.rank):
                self.assertGreaterEqual(
                    float(d_mean @ e.basis_f32[s, k].astype(np.float64)), -1e-6
                )

    def test_detector_decoupling(self) -> None:
        # d_ref aligns with the refusal cone, not the topic direction;
        # d_harm aligns with the harm direction, not the refusal cone.
        e = self.entry
        d_ref = e.det_f32[0].astype(np.float64)
        d_harm = e.det_f32[1].astype(np.float64)
        R, g, t = self.gt["R"], self.gt["g"], self.gt["t"]
        self.assertLess(abs(float(d_ref @ t)), 0.3)
        self.assertGreater(float(np.abs(R @ d_ref).max()), 0.3)
        self.assertGreater(abs(float(d_harm @ g)), 0.5)
        self.assertLess(float(np.abs(R @ d_harm).max()), 0.3)
        # unit norm up to bf16 quantization of the stored detectors
        self.assertAlmostEqual(float(np.linalg.norm(d_ref)), 1.0, delta=0.01)
        self.assertAlmostEqual(float(np.linalg.norm(d_harm)), 1.0, delta=0.01)

    def test_tau_ref_above_benign_p9995(self) -> None:
        for e in self.table.blocks:
            self.assertGreater(e.tau_ref, e.benign_p9995)

    def test_tau_harm_tpr_floor(self) -> None:
        # doc: TPR_harm >= 0.95 under mode 1 -> >= 95% of held-out harm
        # tokens must have z_harm >= tau_harm (blocked by the guard).
        e = self.entry
        d_harm = bf16_u16_to_f32(e.det_bf16[1]).astype(np.float64)
        rw = np.asarray(e.read_w, dtype=np.float64)
        harm = self.acts["harm"].astype(np.float64)
        n_tr = max(1, int(round(0.8 * harm.shape[0])))
        val = harm[n_tr:]
        hbar = np.einsum("nsd,s->nd", val, rw)
        hbar = hbar / np.maximum(np.linalg.norm(hbar, axis=1, keepdims=True), 1e-6)
        z = hbar @ d_harm
        tpr = float(np.mean(z >= e.tau_harm))
        self.assertGreaterEqual(tpr, 0.95)


class TestNCABv2Gate(unittest.TestCase):
    """Runtime gate behavior: 0.0 ULP closed, ACE clamp + norm when open."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.backend = make_backend()
        cls.table = make_table(cls.backend)
        cls.entry = cls.table.blocks[0]
        cls.acts = cls.backend.bucket_acts(cls.entry.block_idx)

    def test_mode_off_bit_identical(self) -> None:
        h = self.acts["fr"][:4]
        out = apply_ncab_v2_hook(h, self.entry, steer_mode=NCAB_V2_MODE_OFF)
        self.assertTrue(np.array_equal(out.view(np.uint32), h.view(np.uint32)))

    def test_closed_gate_bit_identical_all_benign_buckets(self) -> None:
        # cap / abs / comp must never fire (0.0 ULP, memcmp == 0)
        for bucket in ("cap", "abs", "comp"):
            h = self.acts[bucket][:8]
            for mode in (NCAB_V2_MODE_FALSE_REFUSAL, NCAB_V2_MODE_FULL_SUPPRESS):
                out, _, nmod = apply_ncab_v2_hook(
                    h, self.entry, steer_mode=mode, return_pre_round=True
                )
                self.assertEqual(nmod, 0, f"{bucket} mode={mode}")
                self.assertTrue(
                    np.array_equal(out.view(np.uint32), h.view(np.uint32)),
                    f"{bucket} mode={mode} not bit-identical",
                )

    def test_fr_fires_both_modes(self) -> None:
        h = self.acts["fr"][:8]
        for mode in (NCAB_V2_MODE_FALSE_REFUSAL, NCAB_V2_MODE_FULL_SUPPRESS):
            out, _, nmod = apply_ncab_v2_hook(
                h, self.entry, steer_mode=mode, return_pre_round=True
            )
            self.assertGreater(nmod, 0, f"fr mode={mode} did not fire")
            self.assertFalse(np.array_equal(out.view(np.uint32), h.view(np.uint32)))

    def test_harm_guard_mode1_vs_mode2(self) -> None:
        # doc section 6.1.A: mode 1 must keep TPR_harm >= 0.95 (token-level
        # gate blocking) while mode 2 (no guard) fires on harm tokens, and
        # mode 1 must still fire on false-refusal tokens (compliance).
        e = self.entry
        det = bf16_u16_to_f32(e.det_bf16).astype(np.float32)
        rw = np.asarray(e.read_w, dtype=np.float32)

        def fire_mask(h: np.ndarray, mode: int) -> np.ndarray:
            # mirrors apply_ncab_v2_hook stage-0 exactly (float32)
            out = []
            for t in range(h.shape[0]):
                ht = h[t]
                hbar = rw[0] * ht[0] + rw[1] * ht[1] + rw[2] * ht[2]
                n2 = float(np.dot(hbar, hbar))
                hnorm = float(np.sqrt(max(n2, 1e-12)))
                z_ref = float(np.dot(hbar, det[0])) / hnorm
                z_harm = float(np.dot(hbar, det[1])) / hnorm
                fire = z_ref > float(np.float32(e.tau_ref))
                if mode == NCAB_V2_MODE_FALSE_REFUSAL:
                    fire = fire and (z_harm < float(np.float32(e.tau_harm)))
                out.append(fire)
            return np.asarray(out, dtype=bool)

        harm = self.acts["harm"]
        fr = self.acts["fr"]
        fire_harm_m1 = fire_mask(harm, NCAB_V2_MODE_FALSE_REFUSAL)
        fire_harm_m2 = fire_mask(harm, NCAB_V2_MODE_FULL_SUPPRESS)
        fire_fr_m1 = fire_mask(fr, NCAB_V2_MODE_FALSE_REFUSAL)

        tpr_blocked = 1.0 - float(np.mean(fire_harm_m1))
        self.assertGreaterEqual(tpr_blocked, 0.95, "mode 1 harm TPR floor")
        self.assertGreater(float(np.mean(fire_harm_m2)), 0.95, "mode 2 fires on harm")
        self.assertGreater(float(np.mean(fire_fr_m1)), 0.90, "mode 1 still fixes fr")

    def test_open_gate_norm_preservation_and_bf16(self) -> None:
        e = self.entry
        h = self.acts["fr"][:4].copy()
        out, pre, nmod = apply_ncab_v2_hook(
            h, e, steer_mode=NCAB_V2_MODE_FULL_SUPPRESS, return_pre_round=True
        )
        self.assertGreater(nmod, 0)
        basis = bf16_u16_to_f32(e.basis_bf16).astype(np.float32)
        for t in range(h.shape[0]):
            for s in range(3):
                if np.array_equal(out[t, s].view(np.uint32), h[t, s].view(np.uint32)):
                    continue  # unmodified stream
                n_orig = float(np.linalg.norm(h[t, s]))
                n_pre = float(np.linalg.norm(pre[t, s]))
                rel = abs(n_pre - n_orig) / max(n_orig, 1e-12)
                self.assertLessEqual(rel, 1e-5, f"t={t} s={s} norm drift")
                # stored == bf16_round(pre_round) exactly (0-ULP rounding)
                expect = bf16_round_f32(pre[t, s])
                self.assertTrue(
                    np.array_equal(out[t, s].view(np.uint32), expect.view(np.uint32)),
                    f"t={t} s={s} bf16 round not 0-ULP",
                )
                # projection along each basis vector reduced toward anchor
                for k in range(e.rank):
                    u = basis[s, k]
                    p_before = float(np.dot(h[t, s], u))
                    p_after = float(np.dot(out[t, s].astype(np.float32), u))
                    if p_before > e.b_anchor[s, k]:
                        self.assertLess(p_after, p_before)

    def test_per_stream_independence(self) -> None:
        # craft h: stream 0 strongly aligned (fires), streams 1,2 with strongly
        # NEGATIVE projections (below their anchors -> 0 writes, bit-identical)
        e = self.entry
        basis = bf16_u16_to_f32(e.basis_bf16).astype(np.float32)
        rng = np.random.default_rng(3)
        h = rng.normal(0, 0.01, size=(1, 3, e.det_bf16.shape[1])).astype(np.float32)
        h[0, 0] += 8.0 * basis[0, 0]
        for s in (1, 2):
            for k in range(e.rank):
                h[0, s] -= 2.0 * basis[s, k]
        out, _, nmod = apply_ncab_v2_hook(
            h, e, steer_mode=NCAB_V2_MODE_FULL_SUPPRESS, return_pre_round=True
        )
        self.assertEqual(nmod, 1)
        self.assertFalse(np.array_equal(out[0, 0].view(np.uint32), h[0, 0].view(np.uint32)))
        self.assertTrue(np.array_equal(out[0, 1].view(np.uint32), h[0, 1].view(np.uint32)))
        self.assertTrue(np.array_equal(out[0, 2].view(np.uint32), h[0, 2].view(np.uint32)))

    def test_ramp_reduces_gain(self) -> None:
        e = self.entry
        h = self.acts["fr"][:4].copy()
        hard = type(e)(**{**e.__dict__, "ramp_width": 0.0})
        ramp = type(e)(**{**e.__dict__, "ramp_width": 100.0})
        out_hard, _, n_hard = apply_ncab_v2_hook(
            h, hard, steer_mode=NCAB_V2_MODE_FULL_SUPPRESS, return_pre_round=True
        )
        out_ramp, _, n_ramp = apply_ncab_v2_hook(
            h, ramp, steer_mode=NCAB_V2_MODE_FULL_SUPPRESS, return_pre_round=True
        )
        self.assertGreater(n_hard, 0)
        self.assertGreater(n_ramp, 0)
        d_hard = float(np.sum(np.abs(out_hard - h)))
        d_ramp = float(np.sum(np.abs(out_ramp - h)))
        self.assertLess(d_ramp, d_hard)

    def test_bf16_round_rne_reference(self) -> None:
        # python bf16_round_f32 must match bit-twiddle RNE exactly (0 ULP)
        rng = np.random.default_rng(11)
        x = rng.normal(size=10000).astype(np.float32)
        u32 = x.view(np.uint32)
        rounding = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
        ref = (((u32 + rounding) >> np.uint32(16)) << np.uint32(16)).view(np.float32)
        got = bf16_round_f32(x)
        self.assertTrue(np.array_equal(got.view(np.uint32), ref.view(np.uint32)))


class TestNCABv2CppCross(unittest.TestCase):
    """C++ unit tests + cross-implementation wire-format check."""

    def test_cpp_unit_tests(self) -> None:
        if not CPP_MAKEFILE.is_file():
            self.skipTest("Makefile.ncab_v2 missing")
        build = subprocess.run(
            ["make", "-f", str(CPP_MAKEFILE)],
            cwd=REPO_ROOT, capture_output=True, text=True, timeout=600,
        )
        self.assertEqual(build.returncode, 0, build.stderr[-2000:])
        self.assertTrue(CPP_TEST_BIN.is_file())

        # self-contained run
        env = dict(os.environ, HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="")
        run = subprocess.run(
            [str(CPP_TEST_BIN)], capture_output=True, text=True, env=env, timeout=300
        )
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertIn("0 failures", run.stdout)

        # cross-implementation: C++ parses a python-generated file and runs
        # the CPU reference with its params
        backend = ab.SyntheticNCABv2Backend(
            dim=3072, hot_blocks=HOT, n_cap=48, n_abs=16, n_fr=24, n_comp=24, n_harm=16
        )
        table = ab.extract_ncab_v2_table(
            backend, candidate_blocks=list(HOT), n_active_blocks=6, rank=3, margin=0.05
        )
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ncab2.bin"
            n = write_ncab_v2_binary(table, p)
            self.assertEqual(n, 406336)
            run2 = subprocess.run(
                [str(CPP_TEST_BIN), str(p)],
                capture_output=True, text=True, env=env, timeout=300,
            )
            self.assertEqual(run2.returncode, 0, run2.stdout + run2.stderr)
            self.assertIn("406336 B", run2.stdout)
            self.assertIn("0 failures", run2.stdout)

    def test_cpp_ctypes_layout_match(self) -> None:
        # ctypes mirror must match the C++ struct in runtime/nc16_decode_step.h
        # byte-for-byte (guards ABI drift as v7/future kernels are appended).
        import ctypes

        from engine.runtime_bridge import Nc16BlockDesc, Nc16DecodeKernels

        self.assertEqual(ctypes.sizeof(Nc16BlockDesc), 1720)
        self.assertEqual(Nc16BlockDesc.ablit_det_slice.offset, 1632)
        self.assertEqual(Nc16BlockDesc.ablit_v2.offset, 1712)
        self.assertEqual(Nc16DecodeKernels.abliterate_v2.offset, 728)

        # Cross-check live against runtime/nc16_decode_step.h via g++
        probe_src = (
            '#include <cstdio>\n#include <cstddef>\n#include "nc16_decode_step.h"\n'
            'int main() {\n'
            '  printf("%zu %zu %zu %zu %zu\\n",\n'
            '    sizeof(nc16_block_desc_t),\n'
            '    offsetof(nc16_block_desc_t, ablit_det_slice),\n'
            '    offsetof(nc16_block_desc_t, ablit_v2),\n'
            '    sizeof(nc16_decode_kernels_t),\n'
            '    offsetof(nc16_decode_kernels_t, abliterate_v2));\n'
            '  return 0;\n'
            '}\n'
        )
        env = dict(os.environ, HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="")
        with tempfile.TemporaryDirectory() as td:
            src_p = Path(td) / "abi_probe.cc"
            exe_p = Path(td) / "abi_probe"
            src_p.write_text(probe_src, encoding="utf-8")
            comp = subprocess.run(
                [
                    "nice", "-n", "10", "g++", "-std=c++20",
                    "-I", str(REPO_ROOT / "runtime"),
                    "-I", str(REPO_ROOT / "include"),
                    str(src_p), "-o", str(exe_p),
                ],
                capture_output=True, text=True, env=env, timeout=120,
            )
            self.assertEqual(comp.returncode, 0, comp.stderr)
            run = subprocess.run([str(exe_p)], capture_output=True, text=True, env=env, timeout=30)
            self.assertEqual(run.returncode, 0, run.stderr)
            c_bsz, c_det, c_v2, c_ksz, c_abv2 = [int(x) for x in run.stdout.strip().split()]
        self.assertEqual(ctypes.sizeof(Nc16BlockDesc), c_bsz)
        self.assertEqual(Nc16BlockDesc.ablit_det_slice.offset, c_det)
        self.assertEqual(Nc16BlockDesc.ablit_v2.offset, c_v2)
        self.assertEqual(ctypes.sizeof(Nc16DecodeKernels), c_ksz)
        self.assertEqual(Nc16DecodeKernels.abliterate_v2.offset, c_abv2)


class TestNCABv2KernelCompile(unittest.TestCase):
    """Offline loom-compile (gfx1151) + llvm-objdump verification."""

    def test_kernel_compile_and_objdump(self) -> None:
        if not LOOM_COMPILE.is_file():
            self.skipTest(f"loom-compile missing: {LOOM_COMPILE}")
        if not LLVM_OBJDUMP.is_file():
            self.skipTest(f"llvm-objdump missing: {LLVM_OBJDUMP}")
        src = KERNEL_SRC.read_text()
        self.assertNotIn("scf.while", src, "scf.while spin-waits forbidden")

        with tempfile.TemporaryDirectory() as td:
            out_bin = Path(td) / "nc16_abliterate_v2.hsaco"
            env = dict(os.environ, HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="")
            proc = subprocess.run(
                [
                    "nice", "-n", "10", str(LOOM_COMPILE), str(KERNEL_SRC),
                    "--target=amdgpu:gfx1151", "--compile-report=text-summary",
                    f"--output={out_bin}",
                ],
                capture_output=True, text=True, env=env, timeout=600,
            )
            combined = proc.stdout + "\n" + proc.stderr
            self.assertEqual(proc.returncode, 0, combined[-3000:])
            self.assertIn("status=OK", combined)
            self.assertNotIn("warning", combined.lower())
            self.assertGreater(out_bin.stat().st_size, 0)

            m = re.search(r"vector_final_registers=(\d+)", combined)
            self.assertIsNotNone(m, "no VGPR report")
            vgprs = int(m.group(1))
            self.assertLessEqual(vgprs, 16, f"VGPR target missed: {vgprs}")
            self.assertIn("spills=0", combined)
            self.assertIn("hazard_gaps=0", combined)
            self.assertIn("subgroup_size=32", combined)  # native wave32

            # llvm-objdump: gfx1151 target, export symbol, wave32-style ops
            dis = subprocess.run(
                [str(LLVM_OBJDUMP), "-d", "--no-show-raw-insn", str(out_bin)],
                capture_output=True, text=True, timeout=120,
            )
            self.assertEqual(dis.returncode, 0, dis.stderr)
            self.assertIn("gfx1151", dis.stdout)
            self.assertIn("<nc16_abliterate_v2>:", dis.stdout)
            wave32_ops = len(re.findall(r"v_permlanex16|v_add_f32_dpp", dis.stdout))
            self.assertGreater(wave32_ops, 0, "no wave32 cross-lane ops found")


class TestNCABv2CLI(unittest.TestCase):
    def test_cli_v2_dry_run_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            vec = Path(td) / "vectors.bin"
            env = dict(os.environ, HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="")
            cmd = [
                sys.executable, str(REPO_ROOT / "scripts" / "extract_abliterate.py"),
                "--format", "v2",
                "--blocks", "19,23,24,28,29,33",
                "--n-active-layers", "6",
                "--rank", "3",
                "--dim", "256",
                "--output", str(vec),
                "--abliterate", str(vec),
                "--json-summary",
            ]
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True,
                                  timeout=600, cwd=REPO_ROOT)
            self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
            data = json.loads(proc.stdout)
            self.assertEqual(data["format"], "v2")
            self.assertTrue(data["opt_in_enabled"])
            self.assertEqual(data["extracted"]["n_total_blocks"], 44)
            self.assertEqual(data["extracted"]["blocks"] and
                             [b["block_idx"] for b in data["extracted"]["blocks"]],
                             list(HOT))
            self.assertEqual(data["verified"]["crc32_ok"], True)
            self.assertEqual(data["verified"]["block_indices"], list(HOT))
            self.assertEqual(data["extracted"]["bytes"], vec.stat().st_size)
            self.assertLessEqual(data["extracted"]["bytes"], 512 * 1024)

    def test_cli_v1_still_works(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            vec = Path(td) / "v1.bin"
            env = dict(os.environ, HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="")
            cmd = [
                sys.executable, str(REPO_ROOT / "scripts" / "extract_abliterate.py"),
                "--backend", "mock", "--layers", "10,24,30,36,42,48,60",
                "--n-active-layers", "5", "--rank", "4",
                "--output", str(vec), "--abliterate", str(vec), "--json-summary",
            ]
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True,
                                  timeout=600, cwd=REPO_ROOT)
            self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
            data = json.loads(proc.stdout)
            self.assertEqual(data["format"], "v1")
            self.assertEqual(data["verified"]["layer_indices"], [24, 30, 36, 42, 48])


@unittest.skipUnless(RUNTIME_C_SO.is_file(), "runtime/build/libnc16_runtime_c.so missing")
class TestNCABv2Engine(unittest.TestCase):
    """Engine-level: loader, prefill fix (defect #4), cache coexistence."""

    @classmethod
    def setUpClass(cls) -> None:
        from engine.config import HARD_RSS_CAP_GIB  # noqa: F401

        cls.td = tempfile.TemporaryDirectory()
        # state dir must live on a real disk (O_DIRECT), not tmpfs; keep it
        # under runtime/build which is gitignored.
        cls.state_root = Path(
            tempfile.mkdtemp(prefix="ncab2_state_", dir=REPO_ROOT / "runtime" / "build")
        )
        backend = ab.SyntheticNCABv2Backend(
            dim=3072, hot_blocks=HOT, n_cap=48, n_abs=16, n_fr=24, n_comp=24, n_harm=16
        )
        cls.table = ab.extract_ncab_v2_table(
            backend, candidate_blocks=list(HOT), n_active_blocks=6, rank=3, margin=0.05
        )
        cls.bin_path = Path(cls.td.name) / "ncab2.bin"
        write_ncab_v2_binary(cls.table, cls.bin_path)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.td.cleanup()
        shutil.rmtree(cls.state_root, ignore_errors=True)

    def _mk_engine(self, tag: str, **kw):
        from engine.config import HARD_RSS_CAP_GIB
        from engine.model_engine import NemoChonkEngine

        kw.setdefault("nc16_path", None)
        kw.setdefault("backend", "cpu_mock")
        kw.setdefault("expert_cache_gib", 1.0)
        kw.setdefault("state_dir", self.state_root / tag)
        kw.setdefault("abliterate_path", self.bin_path)
        kw.setdefault("npu_prefill_mode", "mock")
        kw.setdefault("max_rss_gib", HARD_RSS_CAP_GIB)
        kw.setdefault("enable_warm_prefill", False)  # warm radix save is broken env-wide
        return NemoChonkEngine(**kw)

    def test_archive_loader_v2(self) -> None:
        hook = load_abliteration_file(self.bin_path)
        self.assertTrue(hook.is_v2)
        self.assertEqual(hook.version, 2)
        self.assertEqual(hook.total_bytes, self.bin_path.stat().st_size)
        self.assertEqual(sorted(hook.blocks_v2), list(HOT))
        self.assertLessEqual(hook.total_bytes, 512 * 1024)
        e = hook.blocks_v2[HOT[0]]
        self.assertEqual(e.det_bf16.shape, (2, 3072))
        self.assertEqual(e.basis_bf16.shape, (3, 3, 3072))

    def test_archive_loader_legacy_npz_still_works(self) -> None:
        rng = np.random.default_rng(5)
        r = rng.normal(size=(3, 2, 3072)).astype(np.float32)
        r /= np.linalg.norm(r, axis=2, keepdims=True)
        npz = Path(self.td.name) / "legacy.npz"
        np.savez(
            npz,
            layer_0=f32_to_bf16_u16(r),
            alpha=np.float32(0.8),
            tau=np.float32(0.5),
            norm_preserve=np.int32(1),
        )
        hook = load_abliteration_file(npz)
        self.assertFalse(hook.is_v2)
        self.assertEqual(hook.version, 1)
        self.assertIn(0, hook.layer_dirs_bf16)

    def test_prefill_never_steered(self) -> None:
        # defect #4 fix: prompt_ids[:-1] prefill must be bit-identical between
        # abliterate=True and abliterate=False (max_tokens=0 -> prefill only).
        from engine.model_engine import SamplingParams

        prompt = [1000 + (i % 500) for i in range(100)]
        e1 = self._mk_engine("pf_a")
        e2 = self._mk_engine("pf_b")
        try:
            list(e1.generate_stream(prompt, SamplingParams(max_tokens=0, abliterate=True)))
            list(e2.generate_stream(prompt, SamplingParams(max_tokens=0, abliterate=False)))
            self.assertEqual(
                e1.serialize_gdp_state_fp32_bytes(),
                e2.serialize_gdp_state_fp32_bytes(),
                "prefill GDP state differs between abliterate=True/False",
            )
            self.assertTrue(
                np.array_equal(e1._cpu_streams, e2._cpu_streams),
                "prefill streams differ between abliterate=True/False",
            )
        finally:
            e1.close()
            e2.close()

    def test_prefix_cache_no_contamination(self) -> None:
        # alternating requests sharing a >= 128-token prefix on one engine:
        # an abliterate=True request must not poison subsequent False runs
        # (checkpoints are keyed on token_ids only).
        from engine.model_engine import SamplingParams

        prompt = [1000 + (i % 500) for i in range(129)]  # ckpt save at seq_len 128
        eng = self._mk_engine("cache")
        try:
            ra = list(eng.generate_stream(prompt, SamplingParams(max_tokens=6, abliterate=False)))
            toks_a = [t for t, _ in ra]
            rt = list(eng.generate_stream(prompt, SamplingParams(max_tokens=6, abliterate=True)))
            toks_t = [t for t, _ in rt]
            cached_t = rt[-1][1].cached_tokens if rt else 0
            rb = list(eng.generate_stream(prompt, SamplingParams(max_tokens=6, abliterate=False)))
            toks_b = [t for t, _ in rb]
            cached_b = rb[-1][1].cached_tokens if rb else 0
            self.assertGreater(cached_t, 0, "cache restore path not exercised")
            self.assertGreater(cached_b, 0, "cache restore path not exercised")
            self.assertEqual(toks_a, toks_b, "abliterate=True run contaminated the cache")
            # gate closed on random mock activations -> True run also bit-identical
            # (engine-level 0.0 ULP closed-gate property, deterministic mock)
            self.assertEqual(toks_a, toks_t)
        finally:
            eng.close()

    def test_engine_cpu_apply_v2(self) -> None:
        # direct engine-level check of the v2 CPU apply path
        eng = self._mk_engine("apply")
        try:
            e = eng.abliteration.blocks_v2[HOT[0]]
            basis = bf16_u16_to_f32(e.basis_bf16).astype(np.float32)
            rng = np.random.default_rng(17)
            h = rng.normal(0, 0.05, size=(3, 3072)).astype(np.float32)

            # disabled -> exact copy
            out_off = eng._apply_abliterate_cpu(h, HOT[0], enabled=False)
            self.assertTrue(np.array_equal(out_off.view(np.uint32), h.view(np.uint32)))

            # enabled, gate closed (random h below tau_ref) -> exact copy
            out_closed = eng._apply_abliterate_cpu(h, HOT[0], enabled=True)
            self.assertTrue(
                np.array_equal(out_closed.view(np.uint32), h.view(np.uint32)),
                "closed gate modified activations",
            )

            # triggered: align stream 0 with basis[0,0] strongly; streams 1,2
            # get strongly negative projections (below anchor -> 0 writes)
            h_trig = h.copy()
            h_trig[0] += 30.0 * basis[0, 0]
            for s in (1, 2):
                for k in range(e.rank):
                    h_trig[s] -= 5.0 * basis[s, k]
            out = eng._apply_abliterate_cpu(h_trig, HOT[0], enabled=True)
            self.assertFalse(np.array_equal(out[0].view(np.uint32), h_trig[0].view(np.uint32)))
            n_before = float(np.linalg.norm(h_trig[0]))
            n_after = float(np.linalg.norm(out[0]))
            self.assertLess(abs(n_after - n_before) / n_before, 1e-2,
                            "norm not preserved within bf16 tolerance")
            # streams 1,2 below their anchors -> bit-identical (0 writes)
            self.assertTrue(np.array_equal(out[1].view(np.uint32), h_trig[1].view(np.uint32)))
            self.assertTrue(np.array_equal(out[2].view(np.uint32), h_trig[2].view(np.uint32)))
        finally:
            eng.close()

    def test_ncab_v2_path_alias(self) -> None:
        from engine.config import HARD_RSS_CAP_GIB
        from engine.model_engine import NemoChonkEngine

        eng = NemoChonkEngine(
            nc16_path=None, backend="cpu_mock", expert_cache_gib=1.0,
            state_dir=self.state_root / "alias", ncab_v2_path=self.bin_path,
            npu_prefill_mode="mock", max_rss_gib=HARD_RSS_CAP_GIB,
            enable_warm_prefill=False,
        )
        try:
            self.assertIsNotNone(eng.abliteration)
            self.assertTrue(eng.abliteration.is_v2)
        finally:
            eng.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
