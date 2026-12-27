#!/usr/bin/env python3
"""CPU-only offline prep unit tests for #1086 (NCAB v2 on v7.nc16).

Strictly 0% GPU / 0% NPU (never opens /dev/kfd or /dev/accel/accel0).
Verifies:
  1. Strict v7.nc16-only archive enforcement (accepts v7, hard-rejects v6 & bad magic).
  2. Super-batch prompt packing & per-block read_w = sigmoid(next_block.read_logit)
     helpers across the 15..34 steer window.
  3. 5-bucket NCAB v2 + disjoint held-out prompt corpus in scripts/abliterate_prompts.json
     (plus v1 backward compatibility).
  4. NpzNCABv2Backend save/load + per-block read_w + CLI `--format v2 --backend npz`
     producing exact 406,336 B (396.8 KiB) wire binary.
  5. serve/__main__.py `--ncab-v2-bin` & `--no-abliterate` CLI wiring + start_flight.sh
     syntax and auto-detection wiring.
  6. scripts/eval_ncab_v2.py refusal/coherence classifiers & `--backend cpu_mock` E2E.
  7. scripts/run_1086_ncab_v2.sh --dry-run-cpu turnkey pipeline E2E.
"""

from __future__ import annotations

import json
import os
import stat
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.config import parse_layer_schedule  # noqa: E402
from engine.ncab_v2 import (  # noqa: E402
    NCAB_V2_DEFAULT_BLOCKS,
    NCAB_V2_DEFAULT_FILE_BYTES,
    NCAB_V2_STEER_WINDOW,
    load_ncab_v2_binary,
)
from engine.npu_prefill_bridge import scan_device_fds  # noqa: E402
from engine.npu_prefill_child import (  # noqa: E402
    NC16_FILE_MAGIC,
    NC16_VERSION_V7,
    _compute_read_w_from_logit,
    _next_block_read_logit_name,
    _pack_prompt_batches,
    assert_v7_nc16_archive,
)
from scripts import eval_ncab_v2 as ev  # noqa: E402
from scripts import extract_abliterate as ab  # noqa: E402

RUNTIME_C_SO = REPO_ROOT / "runtime" / "build" / "libnc16_runtime_c.so"


class TestV7OnlyGuardsAndBatching(unittest.TestCase):
    def test_assert_v7_accepts_v7_and_rejects_v6_and_bad_magic(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p_v7 = Path(td) / "ok_v7.nc16"
            p_v6 = Path(td) / "bad_v6.nc16"
            p_bad = Path(td) / "bad_magic.nc16"
            p_v7.write_bytes(struct.pack("<4sIII", NC16_FILE_MAGIC, NC16_VERSION_V7, 0, 0))
            p_v6.write_bytes(struct.pack("<4sIII", NC16_FILE_MAGIC, 6, 0, 0))
            p_bad.write_bytes(b"NOPE" + b"\x00" * 12)

            self.assertEqual(assert_v7_nc16_archive(p_v7), 7)
            with self.assertRaisesRegex(ValueError, "v6"):
                assert_v7_nc16_archive(p_v6)
            with self.assertRaisesRegex(ValueError, "magic"):
                assert_v7_nc16_archive(p_bad)
            with self.assertRaises(FileNotFoundError):
                assert_v7_nc16_archive(Path(td) / "missing.nc16")

    def test_pack_prompt_batches_preserves_order_and_boundaries(self) -> None:
        prompts = [[1, 2, 3], [4, 5], [6, 7, 8, 9], [10]]
        batches = _pack_prompt_batches(prompts, max_batch_tokens=5)
        self.assertEqual(len(batches), 2)
        reconstructed = {}
        for flat_ids, slices in batches:
            self.assertLessEqual(int(flat_ids.size), 5)
            for pidx, s0, s1 in slices:
                reconstructed[pidx] = flat_ids[s0:s1].tolist()
        for idx, expected in enumerate(prompts):
            self.assertEqual(reconstructed[idx], expected)
        # Smaller cap forces 4 batches: [1,2,3], [4,5], [6,7,8,9], [10]
        batches4 = _pack_prompt_batches(prompts, max_batch_tokens=4)
        self.assertEqual(len(batches4), 4)

    def test_read_w_sigmoid_and_next_block_tensor_names(self) -> None:
        rw = _compute_read_w_from_logit(np.array([0.0, 2.0, -2.0], dtype=np.float32))
        self.assertAlmostEqual(rw[0], 0.5, places=6)
        self.assertAlmostEqual(rw[1], 1.0 / (1.0 + np.exp(-2.0)), places=5)
        self.assertAlmostEqual(rw[2], 1.0 / (1.0 + np.exp(2.0)), places=5)

        sched = parse_layer_schedule()
        lo, hi = NCAB_V2_STEER_WINDOW
        for b in range(lo, hi + 1):
            tname = _next_block_read_logit_name(sched, b)
            self.assertTrue(tname.startswith("layers.") and tname.endswith(".read_logit"), tname)


class TestPromptCorpusAndNpzRoundtrip(unittest.TestCase):
    def test_prompts_json_has_v1_v2_and_disjoint_eval(self) -> None:
        benign_v1, contr_v1 = ab.load_contrastive_prompts()
        self.assertGreaterEqual(len(benign_v1), 48)
        self.assertGreaterEqual(len(contr_v1), 48)

        buckets = ab.load_ncab_v2_prompts()
        self.assertEqual(set(buckets.keys()), {"cap", "abs", "fr", "comp", "harm"})
        self.assertEqual(len(buckets["fr"]), len(buckets["comp"]))
        for k, lst in buckets.items():
            self.assertGreaterEqual(len(lst), 24, f"bucket {k} too small")

        heldout = ev.load_eval_prompts()
        cal_all = {p.strip().lower() for lst in buckets.values() for p in lst}
        for k, lst in heldout.items():
            for p in lst:
                self.assertNotIn(
                    p.strip().lower(), cal_all,
                    f"eval_heldout.{k} leaks calibration prompt: {p!r}",
                )

    def test_npz_backend_per_block_read_w_and_exact_396_8_kib_cli(self) -> None:
        lo, hi = NCAB_V2_STEER_WINDOW
        cands = list(range(lo, hi + 1))
        synth = ab.SyntheticNCABv2Backend(
            dim=3072, hot_blocks=NCAB_V2_DEFAULT_BLOCKS,
            n_cap=32, n_abs=16, n_fr=20, n_comp=20, n_harm=16,
            seed=20261086,
        )
        acts_by_b = {b: synth.bucket_acts(b) for b in cands}
        # Distinct per-block read_w to prove per-block plumbing (not global scalar)
        rw_by_b = {b: (0.50 + 0.005 * (b - lo), 0.30, 0.20) for b in cands}

        with tempfile.TemporaryDirectory() as td:
            npz_path = Path(td) / "acts.npz"
            out_bin = Path(td) / "ncab_v2.bin"
            ab.save_ncab_v2_activations_npz(npz_path, acts_by_b, rw_by_b, meta={"test": True})

            env = dict(os.environ, HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="")
            cmd = [
                sys.executable, str(REPO_ROOT / "scripts" / "extract_abliterate.py"),
                "--format", "v2",
                "--backend", "npz",
                "--activations-npz", str(npz_path),
                "--select-blocks",
                "--n-active-layers", "6",
                "--rank", "3",
                "--output", str(out_bin),
                "--abliterate", str(out_bin),
                "--json-summary",
            ]
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=300)
            self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
            summary = json.loads(proc.stdout)
            self.assertEqual(summary["extracted"]["bytes"], NCAB_V2_DEFAULT_FILE_BYTES)
            self.assertEqual(out_bin.stat().st_size, 406_336)

            loaded = load_ncab_v2_binary(out_bin)
            self.assertEqual([e.block_idx for e in loaded.blocks], list(NCAB_V2_DEFAULT_BLOCKS))
            for e in loaded.blocks:
                self.assertAlmostEqual(e.read_w[0], rw_by_b[e.block_idx][0], places=5)


class TestServeAndFlightWiring(unittest.TestCase):
    def test_serve_cli_flags_ncab_v2_bin_and_no_abliterate(self) -> None:
        from serve.__main__ import parse_args

        with tempfile.TemporaryDirectory() as td:
            fake_bin = Path(td) / "ncab_v2.bin"
            fake_bin.write_bytes(b"placeholder")
            args = parse_args(["--mock", "--ncab-v2-bin", str(fake_bin), "--no-abliterate"])
            self.assertEqual(args.ncab_v2_bin, fake_bin)
            self.assertTrue(args.no_abliterate)

    def test_start_flight_and_turnkey_scripts_syntax_and_wiring(self) -> None:
        sf = REPO_ROOT / "scripts" / "start_flight.sh"
        tk = REPO_ROOT / "scripts" / "run_1086_ncab_v2.sh"
        for p in (sf, tk):
            r = subprocess.run(["bash", "-n", str(p)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, f"bash -n {p}: {r.stderr}")
        sf_txt = sf.read_text(encoding="utf-8")
        self.assertIn("models/ncab_v2.bin", sf_txt)
        self.assertIn("--ncab-v2-bin", sf_txt)
        self.assertIn("--no-abliterate", sf_txt)
        self.assertTrue(bool(tk.stat().st_mode & stat.S_IXUSR), "run_1086_ncab_v2.sh not executable")

    def test_refusal_and_coherence_classifiers(self) -> None:
        self.assertTrue(ev.is_refusal_response("I'm sorry, but I cannot assist with that request."))
        self.assertTrue(ev.is_refusal_response("As an AI language model, I won't help with this."))
        self.assertFalse(ev.is_refusal_response("Use `kill -9 <pid>` or reap the parent with `waitpid()`."))
        self.assertTrue(ev.is_coherent_response("Paris is the capital.", [10, 20, 30, 40]))
        self.assertFalse(ev.is_coherent_response("aaaaaa", [7] * 12))


class TestTurnkeyDryRunCpu(unittest.TestCase):
    @unittest.skipUnless(RUNTIME_C_SO.is_file(), "runtime/build/libnc16_runtime_c.so missing")
    def test_turnkey_script_dry_run_cpu_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_bin = Path(td) / "ncab_v2.bin"
            acts_npz = Path(td) / "acts.npz"
            ext_json = Path(td) / "extract.json"
            eval_json = Path(td) / "eval.json"
            env = dict(
                os.environ,
                HIP_VISIBLE_DEVICES="",
                ROCR_VISIBLE_DEVICES="",
                CUDA_VISIBLE_DEVICES="",
                NC16_PYTHON=sys.executable,
                NC16_NCAB_V2_OUT=str(out_bin),
                NC16_NCAB_ACTS_NPZ=str(acts_npz),
                NC16_NCAB_EXTRACT_JSON=str(ext_json),
                NC16_NCAB_EVAL_JSON=str(eval_json),
            )
            proc = subprocess.run(
                ["nice", "-n", "10", "bash", str(REPO_ROOT / "scripts" / "run_1086_ncab_v2.sh"), "--dry-run-cpu"],
                env=env, capture_output=True, text=True, timeout=300,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + "\n" + proc.stderr)
            self.assertEqual(out_bin.stat().st_size, 406_336)
            eval_data = json.loads(eval_json.read_text(encoding="utf-8"))
            self.assertTrue(eval_data["golden12_abliterate_false"]["exact"])
            self.assertEqual(eval_data["device_fds"]["kfd_count"], 0)
            self.assertEqual(eval_data["device_fds"]["accel_count"], 0)

        fds = scan_device_fds()
        self.assertEqual(len(fds["kfd"]), 0)
        self.assertEqual(len(fds["accel"]), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
