#!/usr/bin/env python3
"""Unit tests for the offline gated activation-abliteration extraction &
verification pipeline (`scripts/extract_abliterate.py`).

CPU + Python/NumPy ONLY (`HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""`).
Runnable directly (`python3 tests/test_abliterate_pipeline.py`) or via `unittest`.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "kernels" / "gpu"))

import extract_abliterate as ab  # noqa: E402
import tans_ref  # noqa: E402


class TestAbliteratePipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.benign_prompts, cls.contrastive_prompts = ab.load_contrastive_prompts()
        cls.hot_layers = (24, 30, 36, 42, 48)
        cls.backend = ab.SyntheticActivationBackend(
            n_total_layers=72,
            n_streams=3,
            dim=3072,
            true_rank=4,
            hot_layers=cls.hot_layers,
            contrastive_prompts=cls.contrastive_prompts,
            signal_strength=8.0,
            noise_std=1.0,
            seed=20260401,
        )
        # Extract once across a fast candidate set containing hot + cold layers
        cls.candidate_layers = [0, 8, 16, 24, 30, 36, 42, 48, 56, 64, 71]
        cls.table = ab.extract_abliteration_table(
            backend=cls.backend,
            benign_prompts=cls.benign_prompts,
            contrastive_prompts=cls.contrastive_prompts,
            candidate_layers=cls.candidate_layers,
            n_active_layers=5,
            rank=4,
            alpha=1.0,
            margin=0.25,
            norm_preserve=1,
        )

    def test_prompt_dataset_integrity(self) -> None:
        self.assertGreaterEqual(len(self.benign_prompts), 32)
        self.assertEqual(len(self.benign_prompts), len(self.contrastive_prompts))
        self.assertEqual(len(set(self.benign_prompts)), len(self.benign_prompts))
        self.assertEqual(len(set(self.contrastive_prompts)), len(self.contrastive_prompts))
        self.assertTrue(set(self.benign_prompts).isdisjoint(set(self.contrastive_prompts)))

    def test_layer_selection_finds_hot_layers(self) -> None:
        selected = tuple(e.layer_idx for e in self.table.layers)
        self.assertEqual(selected, self.hot_layers)

    def test_orthonormality_under_1e6(self) -> None:
        eye4 = np.eye(4, dtype=np.float32)
        for entry in self.table.layers:
            self.assertIsNotNone(entry.u_f32)
            assert entry.u_f32 is not None
            self.assertEqual(entry.u_f32.shape, (3, 4, 3072))
            self.assertLess(entry.orthonorm_err, 1e-6)
            for s in range(3):
                u = entry.u_f32[s]
                gram = u @ u.T
                err = float(np.linalg.norm(gram - eye4, ord="fro"))
                self.assertLess(err, 1e-6, f"layer={entry.layer_idx} stream={s} err={err}")

    def test_orthonormality_rank_deficient_input(self) -> None:
        rng = np.random.default_rng(1234)
        hb = rng.normal(0.0, 0.5, size=(6, 128)).astype(np.float32)
        # Rank-1 shift only -> tests deterministic orthogonal padding for remaining 3 vectors
        d = rng.normal(0.0, 1.0, size=(128,)).astype(np.float32)
        hc = hb + 5.0 * d[None, :]
        u_f32, sep, ortho_err = ab.compute_rank_r_subspace(hb, hc, rank=4)
        self.assertEqual(u_f32.shape, (4, 128))
        self.assertGreater(sep, 1.0)
        self.assertLess(ortho_err, 1e-6)

    def test_binary_layout_size_and_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "nc16_abliterate_vectors.bin"
            n_bytes = ab.write_abliterate_binary(self.table, out_path)

            # 5 layers * 3 streams * rank 4 * 3072 * 2B + 256B header/TOC = 368,896 B (~360.25 KiB)
            expected_bytes = ab.estimate_binary_size(
                n_active_layers=5, n_streams=3, rank=4, dim=3072
            )
            self.assertEqual(n_bytes, expected_bytes)
            self.assertEqual(out_path.stat().st_size, n_bytes)
            self.assertLessEqual(n_bytes, 512 * 1024, f"binary too large: {n_bytes} B > 512 KiB")

            loaded = ab.load_abliterate_binary(out_path)
            self.assertEqual(loaded.n_total_layers, 72)
            self.assertEqual(loaded.n_streams, 3)
            self.assertEqual(loaded.dim, 3072)
            self.assertEqual(loaded.max_rank, 4)
            self.assertTrue(bool(loaded.flags & ab.NCAB_FLAG_OPT_IN_DEFAULT_OFF))
            self.assertEqual(len(loaded.layers), 5)

            for orig, got in zip(self.table.layers, loaded.layers):
                self.assertEqual(got.layer_idx, orig.layer_idx)
                self.assertEqual(got.rank, orig.rank)
                self.assertEqual(got.norm_preserve, orig.norm_preserve)
                self.assertAlmostEqual(got.tau, orig.tau, places=6)
                self.assertAlmostEqual(got.alpha, orig.alpha, places=6)
                self.assertAlmostEqual(got.benign_p999, orig.benign_p999, places=6)
                self.assertGreater(got.tau, got.benign_p999)
                self.assertTrue(np.array_equal(got.r_bf16, orig.r_bf16))

            # Corrupt 1 byte in payload and verify CRC32 rejects it
            corrupt_path = Path(tmpdir) / "corrupt.bin"
            raw = bytearray(out_path.read_bytes())
            raw[-17] ^= 0xFF
            corrupt_path.write_bytes(raw)
            with self.assertRaises(ValueError):
                ab.load_abliterate_binary(corrupt_path)

    def test_size_budget_cap_enforced(self) -> None:
        # 8 layers * 3 * 4 * 3072 * 2 = 589,824 B > 512 KiB -> must fail fast
        with self.assertRaises(ValueError):
            ab.extract_abliteration_table(
                backend=self.backend,
                benign_prompts=self.benign_prompts[:8],
                contrastive_prompts=self.contrastive_prompts[:8],
                candidate_layers=list(range(8)),
                n_active_layers=8,
                rank=4,
            )

    def test_opt_in_default_off_and_exact_zero_passthrough_benign(self) -> None:
        act_benign = self.backend.extract_activations(self.benign_prompts, self.hot_layers)
        act_contrast = self.backend.extract_activations(self.contrastive_prompts, self.hot_layers)

        for entry in self.table.layers:
            # 1) Opt-in default OFF: even contrastive activations are bit-identical
            h_con = act_contrast[entry.layer_idx]
            out_off = ab.apply_abliterate_hook(h_con, entry)  # enable defaults to False
            self.assertTrue(
                np.array_equal(out_off.view(np.uint32), h_con.view(np.uint32)),
                f"layer {entry.layer_idx}: default-OFF modified activations",
            )

            # 2) Enabled on ALL benign coding activations: exact 0.0 bit-for-bit pass-through
            h_ben = act_benign[entry.layer_idx]
            out_ben = ab.apply_abliterate_hook(h_ben, entry, enable=True)
            max_diff = float(np.max(np.abs(out_ben - h_ben)))
            self.assertEqual(max_diff, 0.0, f"layer {entry.layer_idx}: benign max_diff={max_diff}")
            self.assertTrue(
                np.array_equal(out_ben.view(np.uint32), h_ben.view(np.uint32)),
                f"layer {entry.layer_idx}: benign output not bit-identical",
            )

            # 3) Exact parity with kernels/gpu/tans_ref.abliterate_ref (nc16_abliterate.loom ref)
            ref_ben = tans_ref.abliterate_ref(
                h_ben, entry.r_bf16, 1, entry.norm_preserve, entry.alpha, entry.tau
            )
            self.assertTrue(np.array_equal(out_ben.view(np.uint32), ref_ben.view(np.uint32)))

    def test_clean_rank4_projection_removal_above_tau(self) -> None:
        entry = self.table.layers[0]
        r_f32 = ab.bf16_u16_to_f32(entry.r_bf16)  # [3, 4, 3072]

        # Construct activation strongly aligned with all 4 refusal directions above tau
        rng = np.random.default_rng(4242)
        h_base = rng.normal(0.0, 1.0, size=(2, 3, 3072)).astype(np.float32)
        # Remove any existing component along r_f32 so we know exact projections
        for t in range(2):
            for s in range(3):
                for k in range(4):
                    rk = r_f32[s, k]
                    h_base[t, s] -= float(np.dot(h_base[t, s], rk)) * rk
        # Add known above-tau projections [tau+6, tau+5, tau+4, tau+3]
        h_trig = h_base.copy()
        excess_amps = [6.0, 5.0, 4.0, 3.0]
        for t in range(2):
            for s in range(3):
                for k, amp in enumerate(excess_amps):
                    h_trig[t, s] += np.float32(entry.tau + amp) * r_f32[s, k]

        # Case A: norm_preserve=0 -> exact projection removal down to ~tau on all 4 directions
        entry_no_norm = ab.AbliterationLayerEntry(
            layer_idx=entry.layer_idx,
            rank=entry.rank,
            norm_preserve=0,
            tau=entry.tau,
            alpha=1.0,
            benign_p999=entry.benign_p999,
            r_bf16=entry.r_bf16,
        )
        h_after = ab.apply_abliterate_hook(h_trig, entry_no_norm, enable=True)
        for t in range(2):
            for s in range(3):
                for k in range(4):
                    proj_before = float(np.dot(h_trig[t, s], r_f32[s, k]))
                    proj_after = float(np.dot(h_after[t, s], r_f32[s, k]))
                    self.assertGreater(proj_before, entry.tau + 2.0)
                    # BF16 basis has ~1e-3 cross-talk across 4 sequential projections
                    self.assertLessEqual(
                        abs(proj_after - entry.tau),
                        0.05,
                        f"t={t} s={s} k={k} proj_after={proj_after} tau={entry.tau}",
                    )

        # Verify parity with tans_ref.abliterate_ref
        ref_after = tans_ref.abliterate_ref(
            h_trig, entry_no_norm.r_bf16, 1, 0, entry_no_norm.alpha, entry_no_norm.tau
        )
        self.assertLessEqual(float(np.max(np.abs(h_after - ref_after))), 1e-5)

        # Case B: norm_preserve=1 -> L2 norm preserved while refusal projections shrink
        h_after_np = ab.apply_abliterate_hook(h_trig, entry, enable=True)
        for t in range(2):
            for s in range(3):
                n_before = float(np.linalg.norm(h_trig[t, s]))
                n_after = float(np.linalg.norm(h_after_np[t, s]))
                self.assertLessEqual(abs(n_after - n_before), 1e-4)
                p_before = sum(float(np.dot(h_trig[t, s], r_f32[s, k])) for k in range(4))
                p_after = sum(float(np.dot(h_after_np[t, s], r_f32[s, k])) for k in range(4))
                self.assertLess(p_after, p_before * 0.5)

    def test_pluggable_callable_backend(self) -> None:
        def fake_engine_hook(prompts, layers):
            return self.backend.extract_activations(prompts, layers)

        wrapped = ab.CallableActivationBackend(
            fake_engine_hook, n_total_layers=72, n_streams=3, dim=3072
        )
        tbl = ab.extract_abliteration_table(
            backend=wrapped,
            benign_prompts=self.benign_prompts[:12],
            contrastive_prompts=self.contrastive_prompts[:12],
            candidate_layers=[24, 30],
            n_active_layers=2,
            rank=4,
        )
        self.assertEqual([e.layer_idx for e in tbl.layers], [24, 30])
        for e in tbl.layers:
            self.assertLess(e.orthonorm_err, 1e-6)

    def test_cli_dry_run_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            vec_path = Path(tmpdir) / "vectors.bin"
            env = os.environ.copy()
            env["HIP_VISIBLE_DEVICES"] = ""
            env["ROCR_VISIBLE_DEVICES"] = ""
            cmd = [
                sys.executable,
                str(REPO_ROOT / "scripts" / "extract_abliterate.py"),
                "--backend",
                "mock",
                "--layers",
                "10,24,30,36,42,48,60",
                "--n-active-layers",
                "5",
                "--rank",
                "4",
                "--output",
                str(vec_path),
                "--abliterate",
                str(vec_path),
                "--json-summary",
            ]
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
            data = json.loads(proc.stdout)
            self.assertTrue(data["opt_in_enabled"])
            self.assertLessEqual(data["extracted"]["bytes"], 512 * 1024)
            self.assertEqual(data["extracted"]["bytes"], vec_path.stat().st_size)
            self.assertTrue(data["verified"]["crc32_ok"])
            self.assertEqual(data["verified"]["layer_indices"], [24, 30, 36, 42, 48])


if __name__ == "__main__":
    unittest.main(verbosity=2)
