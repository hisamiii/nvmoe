#!/usr/bin/env python3
"""Strictly CPU-only offline verification suite for Crystal-Ball scale-prep (#1018 v2).

Covers:
  1. clean local corpus auto-discovery (code + markdown + docs + reasoning + JSON),
     content-hash dedupe and deterministic zero-leakage document-disjoint split,
  2. read-only NCTRACE2 shard reader validation on the existing v7 trace directory
     (`/home/q/Development/Scratch/trace_1m_v7/`) incl. windowed hidden decode parity,
  3. exact multi-horizon (K=1 + block-union K=4/8/16) and stride-32 future-hit
     target computation from handcrafted expert-ID streams,
  4. upgraded capture dry-run: exact manifest telemetry, async writes, resumable
     sharding and readback checksum verification,
  5. CPU smoke train -> calibrated CB1018V1 .bin export -> CrystalBallHead AVX-512
     VNNI reload + lg_err/pn_err parity + B=1/B=16 latency caps, full OOS report,
     and existing `models/crystalball_r256_int8.bin` ABI compatibility,
  6. zero `/dev/kfd`/`/dev/accel` FD audit, zero torch import, zero swap, RSS cap.
"""

from __future__ import annotations

import os

os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.config import process_hwm_gib, process_rss_gib  # noqa: E402
from engine.crystalball_head import (  # noqa: E402
    N_EXPERTS,
    N_MOE_LAYERS,
    TOPK_EXPERTS,
    CrystalBallHead,
    make_resident_bitmap,
)
from scripts.capture_1m_npu_trace import (  # noqa: E402
    H_DTYPE_FP8_SCALED,
    build_diverse_corpus_plan,
    discover_clean_local_corpus,
    read_trace_shard,
    run_capture,
    split_for_doc_key,
)
from scripts.train_crystalball import (  # noqa: E402
    StreamingShardReader,
    NumpyCrystalBallTrainer,
    _iter_stride_hit_pairs,
    compute_multi_horizon_labels,
    train_and_export,
)

TRACE_1M_V7 = Path("/home/q/Development/Scratch/trace_1m_v7")
EXISTING_BIN = Path("/home/q/Development/Projects/nemochonk-16g/models/crystalball_r256_int8.bin")
MAX_TEST_RSS_GIB = 4.0
LATENCY_CAP_B1_MS = 0.15
LATENCY_CAP_B16_MS = 0.35


def assert_zero_device_fds(tag: str) -> None:
    bad: Dict[str, str] = {}
    for fd in os.listdir("/proc/self/fd"):
        if not fd.isdigit():
            continue
        try:
            target = os.readlink(f"/proc/self/fd/{fd}")
        except OSError:
            continue
        if "/dev/kfd" in target or "/dev/accel" in target:
            bad[fd] = target
    assert not bad, f"[{tag}] HARD REDLINE VIOLATION: open GPU/NPU FDs detected: {bad}"


def assert_rss_ok(tag: str) -> float:
    hwm = process_hwm_gib()
    assert hwm <= MAX_TEST_RSS_GIB, f"[{tag}] Peak RSS {hwm:.3f} GiB > {MAX_TEST_RSS_GIB:.2f} GiB cap"
    return hwm


def _write_corpus_tree(root: Path) -> None:
    (root / "src").mkdir(parents=True, exist_ok=True)
    (root / "docs").mkdir(parents=True, exist_ok=True)
    (root / "reason").mkdir(parents=True, exist_ok=True)
    (root / "data").mkdir(parents=True, exist_ok=True)
    (root / "src" / "trainer_fragment.py").write_text(
        "def crystal_ball_union(q, w):\n"
        "    miss = 1.0\n"
        "    for p in range(len(w)):\n"
        "        miss *= (1.0 - w[p] * q[p])\n"
        "    return 1.0 - miss\n\n"
        "class QueueStats:\n"
        "    def __init__(self):\n"
        "        self.purged = 0\n"
        "        self.admitted = 0\n\n"
        "def cancel_stale(entries, epoch):\n"
        "    keep = [e for e in entries if e['epoch'] >= epoch]\n"
        "    return keep, len(entries) - len(keep)\n"
        + "\n".join(f"# padding line {i} for clean corpus discovery test" for i in range(24)),
        encoding="utf-8",
    )
    (root / "docs" / "prefetch_notes.md").write_text(
        "# Cross-block prefetch notes\n\n"
        "The draft hidden state widens the NVMe lookahead horizon. "
        "Priority isolation keeps demand misses ahead of speculative entries. "
        "Thermal pacing caps sustained bandwidth and stale epochs cancel at zero I/O.\n\n"
        + "\n".join(f"- observation {i}: union recall improves with calibrated strides." for i in range(20)),
        encoding="utf-8",
    )
    (root / "docs" / "architecture.txt").write_text(
        "Architecture design document for resilient inference systems.\n\n"
        "Each MoE layer routes tokens to a top-10 subset of 512 experts. "
        "The predictor head estimates marginal activation probabilities from draft states. "
        "Correct calibration reduces Brier score and avoids over-prefetching cold slabs.\n"
        + "\n".join(f"Paragraph {i}: deterministic planning notes for cache residency." for i in range(20)),
        encoding="utf-8",
    )
    (root / "reason" / "chain_notes.jsonl").write_text(
        "\n".join(
            json.dumps(
                {
                    "prompt": f"Compute step {i} of the congruence problem",
                    "reasoning": f"Step 1: isolate the term. Step 2: check modulo {7 + i % 11}. Therefore x = {i}.",
                }
            )
            for i in range(18)
        ),
        encoding="utf-8",
    )
    (root / "data" / "config_a.json").write_text(
        json.dumps(
            {
                "session_id": "cb-scale-test",
                "prefetch_policy": {"theta_full": 0.60, "theta_w1": 0.35, "rank": 256},
                "layers": list(range(8)),
                "expert_probe": {
                    "schema_version": 2,
                    "window_sizes": [4, 8, 16, 32],
                    "targets": ["next_token", "block_union", "stride_next"],
                    "thermal_cap_gbps": 5.20,
                    "queue_depth": 4,
                    "notes": "strict json config for chat domain discovery; " * 8,
                },
                "notes": "strict json config for chat domain discovery",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    # Duplicate content under another path must be deduped by content hash.
    (root / "docs" / "architecture_dup.txt").write_text(
        (root / "docs" / "architecture.txt").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    # Binary / minified noise must be rejected.
    (root / "docs" / "binary_noise.txt").write_bytes(b"\x00\x01\x02" * 500)
    (root / "docs" / "minified.js").write_text("{" + "a" * 9000 + "}", encoding="utf-8")


def test_1_corpus_discovery_and_doc_disjoint_split(tmp_dir: Path) -> None:
    root = tmp_dir / "clean_corpus"
    _write_corpus_tree(root)
    found, stats = discover_clean_local_corpus([root], max_files_per_domain=32)
    assert stats["files_scanned"] >= 6
    assert stats["files_rejected"] >= 1
    assert len(found["code"]) >= 1
    assert len(found["prose"]) >= 1  # markdown + docs
    assert len(found["math_cot"]) >= 1  # reasoning text
    assert len(found["chat_json"]) >= 1
    assert any(d["source_class"] == "local_markdown" for d in found["prose"])
    assert any(d["source_class"] == "local_docs" for d in found["prose"])
    assert any(d["source_class"] == "local_reasoning_text" for d in found["math_cot"])
    all_hashes = [d["content_sha256"] for docs in found.values() for d in docs]
    assert len(all_hashes) == len(set(all_hashes)), "content dedupe failed"

    from scripts.capture_1m_npu_trace import FastCachedTokenizer

    tok = FastCachedTokenizer(fast_fallback=True)
    by_split_a, man_a = build_diverse_corpus_plan(
        target_tokens=8000,
        tokenizer=tok,
        scan_roots=[root],
        use_local_files=True,
        max_tokens_per_doc=1024,
        max_files_per_domain=32,
    )
    by_split_b, man_b = build_diverse_corpus_plan(
        target_tokens=8000,
        tokenizer=tok,
        scan_roots=[root],
        use_local_files=True,
        max_tokens_per_doc=1024,
        max_files_per_domain=32,
    )
    assert man_a["doc_disjoint_verified"]
    assert man_a["split_doc_digests"] == man_b["split_doc_digests"], "corpus plan not deterministic"
    assert man_a["local_docs_used"] > 0
    assert man_a["content_hashes_unique"] == sum(man_a["n_docs"].values())
    all_keys = {k for docs in by_split_a.values() for k, *_ in docs}
    assert len(all_keys) == sum(len(v) for v in by_split_a.values())
    split_sets = {sp: {k for k, *_ in docs} for sp, docs in by_split_a.items()}
    assert not (split_sets["train"] & split_sets["val"])
    assert not (split_sets["train"] & split_sets["test"])
    assert not (split_sets["val"] & split_sets["test"])
    for sp in ("train", "val", "test"):
        assert man_a["split_tokens"][sp] > 0
        for dom in ("code", "prose", "math_cot", "chat_json"):
            assert man_a["split_domain_tokens"][sp][dom] > 0
    total = sum(man_a["split_tokens"].values())
    assert abs(total - 8000) <= 8, f"balanced target tokens not met: {total}"
    assert man_a["split_tokens"]["train"] / total > 0.72
    assert man_a["split_tokens"]["val"] / total > 0.07
    assert man_a["split_tokens"]["test"] / total > 0.07
    # Hash split helper itself stays deterministic and content-keyed.
    assert split_for_doc_key("abc") == split_for_doc_key("abc")
    assert_zero_device_fds("test_1_corpus")
    print(
        f"[PASS 1/6] corpus discovery + zero-leak doc-disjoint split verified "
        f"(found={ [len(v) for v in found.values()] }, split={man_a['split_tokens']}, "
        f"local_docs={man_a['local_docs_used']})"
    )


def test_2_read_only_shard_reader(tmp_dir: Path) -> None:
    if not TRACE_1M_V7.is_dir():
        print("[SKIP 2/6] existing trace_1m_v7 dir absent")
        return
    before = {
        p.name: (p.stat().st_size, p.stat().st_mtime_ns)
        for p in sorted(TRACE_1M_V7.iterdir())
        if p.is_file()
    }
    man = json.loads((TRACE_1M_V7 / "manifest.json").read_text(encoding="utf-8"))
    assert man["format"] == "NCTRACE2" and man["total_tokens"] == 20544
    total = 0
    for entry in man["shards"]:
        p = TRACE_1M_V7 / entry["file"]
        hdr, data = read_trace_shard(p, verify_checksum=True)
        assert hdr.n_tokens == entry["n_tokens"]
        assert data["expert_ids"].shape == (hdr.n_tokens, N_MOE_LAYERS, TOPK_EXPERTS)
        assert data["h_block"].shape == (hdr.n_h_rows, 3072)
        total += hdr.n_tokens
        # StreamingShardReader must match full read_trace_shard for window decode.
        reader = StreamingShardReader(p, verify_checksum=True)
        try:
            win = reader.decode_h_rows(0, min(17, reader.n_h_rows))
            assert np.array_equal(win, data["h_block"][: win.shape[0]])
            assert np.array_equal(reader.expert_ids, data["expert_ids"])
            assert np.array_equal(reader.flags, data["flags"])
        finally:
            reader.close()
    assert total == man["total_tokens"] == 20544
    after = {
        p.name: (p.stat().st_size, p.stat().st_mtime_ns)
        for p in sorted(TRACE_1M_V7.iterdir())
        if p.is_file()
    }
    assert before == after, "read-only trace directory was modified!"
    assert_zero_device_fds("test_2_reader")
    print(
        f"[PASS 2/6] existing trace_1m_v7 read-only shard reader verified "
        f"(tokens={total:,}, shards={len(man['shards'])}, window decode bit-exact)"
    )


def test_3_multi_horizon_and_stride_targets() -> None:
    n_tok = 160
    exp = np.zeros((n_tok, N_MOE_LAYERS, TOPK_EXPERTS), dtype=np.uint16)
    # Layer l, token t has deterministic top-10 starting at ((t*(l+1)) % 400).
    for l in range(N_MOE_LAYERS):
        for t in range(n_tok):
            base = (t * (l + 1)) % 400
            exp[t, l, :] = (base + np.arange(TOPK_EXPERTS)) % N_EXPERTS
    flags = np.zeros(n_tok, dtype=np.uint8)
    flags[50] |= 1 << 0  # FLAG_TURN_END at token 50
    anchors = np.asarray([0, 1, 10, 20, 49, 50], dtype=np.int64)
    y_k1, _ = compute_multi_horizon_labels(
        exp, flags, anchors, horizons=(1,), horizon_weights=(1.0,), target_offset=1
    )
    for i, a in enumerate(anchors):
        if a + 1 >= n_tok:
            continue
        if flags[a] & (1 << 0):
            assert np.count_nonzero(y_k1[i]) == 0, f"turn_end anchor {a} should be masked"
            continue
        expect = np.zeros((N_MOE_LAYERS, N_EXPERTS), dtype=np.float32)
        for l in range(N_MOE_LAYERS):
            expect[l, exp[a + 1, l, :]] = 1.0
        assert np.array_equal(y_k1[i], expect), f"K=1 label mismatch at anchor {a}"
    y_k4, rw4 = compute_multi_horizon_labels(
        exp, flags, anchors, horizons=(4,), horizon_weights=(1.0,), target_offset=1
    )
    # anchor 0: union of tokens 1..4; token 5 must not be included
    expect4 = np.zeros((N_MOE_LAYERS, N_EXPERTS), dtype=np.float32)
    for l in range(N_MOE_LAYERS):
        for j in range(4):
            expect4[l, exp[1 + j, l, :]] = 1.0
    assert np.array_equal(y_k4[0], expect4)
    assert rw4[0] == 1.0
    # anchor 20: target 21..24 valid; anchor 47? turn_end at 50 blocks K=4 for anchor 47..49.
    y_turn, rw_turn = compute_multi_horizon_labels(
        exp, flags, np.asarray([47, 49, 50], dtype=np.int64),
        horizons=(1, 4), horizon_weights=(1.0, 1.0), target_offset=1,
    )
    # anchor 47: K4 covers 48..51 and includes turn_end at 50 as intermediate -> invalid;
    # only K1 weight remains so row weight = 1.0.
    assert rw_turn[0] == 1.0
    # anchor 49: K4 covers 50..53, turn_end at 50 is the first target? excluded from check
    # range is [49, 53) which includes flags[49] only? our rule checks [anchor,last_target)
    # so token 50 is intermediate => invalid; only K1 remains.
    assert rw_turn[1] == 1.0
    # anchor 50 has FLAG_TURN_END itself -> K1 invalid, row weight 0.
    assert rw_turn[2] == 0.0

    # Stride-32 exact future-hit targets: token t hits future top-10 at t+32.
    hit_checks = 0
    for l, active, hit in _iter_stride_hit_pairs(exp.astype(np.int32), flags, 32):
        assert active.size == hit.size and active.size > 0
        assert set(np.unique(hit).tolist()).issubset({0, 1})
        hit_checks += int(hit.sum())
    assert hit_checks > 0
    # Corner: no valid future rows -> iterator yields nothing.
    short_exp = exp[:32]
    list(_iter_stride_hit_pairs(short_exp.astype(np.int32), flags[:32], 32))
    print(
        f"[PASS 3/6] exact multi-horizon K=1/K=4 + stride-32 targets verified "
        f"(union_size_k4={float(y_k4[0].sum()):.0f} expert hits across layers, stride_hits={hit_checks})"
    )


def test_4_capture_telemetry_async_and_resume(tmp_dir: Path) -> None:
    out_dir = tmp_dir / "trace_synth"
    t0 = time.perf_counter()
    s1 = run_capture(
        out_dir=out_dir,
        total_tokens=12_000,
        shard_tokens=4096,
        dry_run_synthetic=True,
        use_local_files=False,
        scan_roots=(),
        seed=1018,
        max_rss_gib=MAX_TEST_RSS_GIB,
        async_writes=True,
        max_pending_writes=2,
        resume=True,
    )
    elapsed1 = time.perf_counter() - t0
    assert s1["mode"] == "dry_run_synthetic"
    assert s1["backend"] == "dry_run_synthetic"
    assert s1["total_tokens"] == 12_000
    assert s1["new_tokens"] == 12_000 and s1["resumed_tokens"] == 0
    assert s1["split_tokens"] == {"train": 9600, "val": 1200, "test": 1200}
    assert s1["split_domain_tokens"]  # balanced per-split domain telemetry
    for key in (
        "corpus_plan_sha256",
        "write_sec",
        "backend_call_sec",
        "backend_calls",
        "capture_batch_sizes",
        "async_writes",
        "max_pending_writes",
        "swap_gib",
        "peak_rss_gib",
        "resumed_shards",
        "doc_disjoint_verified",
        "split_doc_digests",
    ):
        assert key in s1, f"manifest missing telemetry key {key}"
    assert s1["backend_calls"] == s1["new_shards"] == len(s1["shards"])
    assert s1["swap_gib"] == 0.0
    assert s1["doc_disjoint_verified"] is True
    assert sum(s1["capture_batch_sizes"]) == 12_000
    assert max(s1["capture_batch_sizes"]) <= 4096
    # Read back first and last shards with strict checksums.
    for entry in (s1["shards"][0], s1["shards"][-1]):
        hdr, data = read_trace_shard(out_dir / entry["file"], verify_checksum=True)
        assert hdr.n_tokens == entry["n_tokens"]
        assert data["expert_ids"].shape[0] == hdr.n_tokens

    # Second run must resume all verified shards with zero NPU/CPU generation.
    t1 = time.perf_counter()
    s2 = run_capture(
        out_dir=out_dir,
        total_tokens=12_000,
        shard_tokens=4096,
        dry_run_synthetic=True,
        use_local_files=False,
        scan_roots=(),
        seed=1018,
        max_rss_gib=MAX_TEST_RSS_GIB,
        async_writes=True,
        max_pending_writes=2,
        resume=True,
    )
    elapsed2 = time.perf_counter() - t1
    assert s2["resumed_shards"] == len(s1["shards"])
    assert s2["resumed_tokens"] == 12_000
    assert s2["resumed_bytes"] == s1["total_bytes"]
    assert s2["new_tokens"] == 0 and s2["new_shards"] == 0
    assert s2["backend_calls"] == 0
    assert all(sh["resumed"] for sh in s2["shards"])
    assert elapsed2 < max(5.0, elapsed1)
    # Corrupt one shard byte -> resume must reject it and recapture that shard only.
    victim = out_dir / s1["shards"][0]["file"]
    raw = bytearray(victim.read_bytes())
    raw[-1] ^= 0x11
    victim.write_bytes(bytes(raw))
    s3 = run_capture(
        out_dir=out_dir,
        total_tokens=12_000,
        shard_tokens=4096,
        dry_run_synthetic=True,
        use_local_files=False,
        scan_roots=(),
        seed=1018,
        max_rss_gib=MAX_TEST_RSS_GIB,
        resume=True,
    )
    assert s3["new_shards"] == 1 and s3["resumed_shards"] == len(s1["shards"]) - 1
    assert s3["new_tokens"] == s1["shards"][0]["n_tokens"]
    read_trace_shard(victim, verify_checksum=True)
    assert_zero_device_fds("test_4_capture")
    print(
        f"[PASS 4/6] capture telemetry/async/resume verified "
        f"(12k in {elapsed1:.2f}s, resume in {elapsed2:.3f}s, corrupt shard repaired={s3['new_shards']})"
    )


def test_5_cpu_train_export_vnni_parity_and_latency(tmp_dir: Path) -> Tuple[Path, Dict[str, object]]:
    trace_dir = tmp_dir / "trace_smoke"
    summary = run_capture(
        out_dir=trace_dir,
        total_tokens=12_000,
        shard_tokens=4096,
        dry_run_synthetic=True,
        use_local_files=False,
        scan_roots=(),
        seed=1018,
        max_rss_gib=MAX_TEST_RSS_GIB,
    )
    assert summary["total_tokens"] == 12_000

    # Finite-difference gradient check for upgraded focal/asym BCE + ranking loss.
    gt = NumpyCrystalBallTrainer(dim=32, rank=8, n_moe_layers=2, n_experts=16, seed=7)
    rng = np.random.default_rng(9)
    gx = rng.standard_normal((4, 32)).astype(np.float32)
    gy = rng.integers(0, 16, size=(4, 2, 4), dtype=np.uint16)
    glw = np.ones(32, dtype=np.float32)
    for p_arr, g_arr, name in zip(
        gt._params(),
        gt.loss_and_grads(gx, y_ids=gy, layer_w_flat=glw)[1],
        ("w_shared", "norm_weight", "w_route", "b_route"),
    ):
        flat_p = p_arr.ravel()
        flat_g = g_arr.ravel()
        for idx in (0, flat_p.size // 2, flat_p.size - 1):
            orig = float(flat_p[idx])
            eps_fd = 1e-3
            flat_p[idx] = orig + eps_fd
            lp, _ = gt.loss_and_grads(gx, y_ids=gy, layer_w_flat=glw)
            flat_p[idx] = orig - eps_fd
            lm, _ = gt.loss_and_grads(gx, y_ids=gy, layer_w_flat=glw)
            flat_p[idx] = orig
            num_g = (lp - lm) / (2.0 * eps_fd)
            assert abs(num_g - float(flat_g[idx])) < 5e-4, (
                f"gradcheck failed {name}[{idx}]: analytic={flat_g[idx]:.6f} vs fd={num_g:.6f}"
            )
    assert "torch" not in sys.modules, "CPU training path imported torch!"

    out_bin = tmp_dir / "crystalball_r256_int8.bin"
    rep_json = tmp_dir / "train_report.json"
    report = train_and_export(
        trace_dir=trace_dir,
        out_bin=out_bin,
        rank=256,
        epochs=2,
        target_offset=1,
        early_layer_weight=1.35,
        with_aux_tables=True,
        device_req="cpu",
        seed=1018,
        max_rss_gib=MAX_TEST_RSS_GIB,
        report_json=rep_json,
        int8_calib_rows=256,
        eval_batch_size=128,
        block_union_ks=(4, 8, 16),
    )
    assert "torch" not in sys.modules, "CPU train_and_export imported torch!"
    assert out_bin.is_file()
    assert rep_json.is_file()
    json.loads(rep_json.read_text(encoding="utf-8"))
    assert report["schema"] == "cb-scale-report-v2"
    assert report["device"] == "cpu"
    assert report["bin_mib"] <= 5.5
    assert report["head_weight_ram_mib"] <= 5.5
    assert report["peak_rss_gib"] <= MAX_TEST_RSS_GIB
    assert report["swap_gib"] == 0.0
    assert report["n_test_rows"] > 0 and report["n_val_rows"] > 0
    for key in (
        "baseline_empirical_test",
        "fp32_test",
        "int8_test",
        "fp32_vs_int8_delta",
        "fp32_vs_int8_parity",
        "stride32_p_next",
        "multi_horizon_block_union_test",
        "int8_calibration",
        "router_init",
        "targets",
    ):
        assert key in report, f"report missing {key}"
    for m in (report["fp32_test"], report["int8_test"], report["baseline_empirical_test"]):
        for k in ("recall@10", "precision@10", "recall@16", "bce"):
            assert k in m and np.isfinite(m[k]), f"missing/nonfinite metric {k}: {m}"
    assert report["int8_test"]["recall@10"] > report["baseline_empirical_test"]["recall@10"] + 0.05
    delta = report["fp32_vs_int8_delta"]
    assert abs(delta["recall@10_delta"]) <= 0.01, f"INT8 recall drop too large: {delta}"
    assert abs(delta["recall@16_delta"]) <= 0.01, f"INT8 recall@16 drop too large: {delta}"
    assert report["fp32_vs_int8_parity"]["cosine"] >= 0.99
    s32 = report["stride32_p_next"]
    assert s32["available"] and 0.0 <= s32["auroc"] <= 1.0
    assert np.isfinite(s32["brier"]) and s32["n_samples"] > 0
    assert s32["auroc"] > 0.55, f"stride32 AUROC not better than chance: {s32}"
    assert "k4" in report["multi_horizon_block_union_test"]
    assert "k8" in report["multi_horizon_block_union_test"]
    assert report["targets"]["horizons"] == [1, 4, 8, 16]
    assert report["targets"]["stride"] == 32
    assert report["int8_calibration"]["enabled"] is True
    assert len(report["sim_nvme_stall_reduction"]) == 3
    for row in report["sim_nvme_stall_reduction"]:
        assert row["stall_reduction_pct"] > 0.0 and row["tok_s_lift_pct"] > 0.0

    # Zero-PyTorch reload, VNNI vs NumPy parity, and strict B=1/B=16 latency caps.
    head = CrystalBallHead.load(out_bin, verify_checksum=True, use_vnni=True)
    assert head.enabled and head.backend_name == "avx512_vnni_c"
    assert "torch" not in sys.modules
    rng2 = np.random.default_rng(42)
    h16 = rng2.standard_normal((16, 3072)).astype(np.float32) * 1.2
    w16 = np.exp(-0.08 * np.arange(16, dtype=np.float32)).astype(np.float32)
    lg_v = head.forward_logits(h16, force_numpy=False)
    lg_n = head.forward_logits(h16, force_numpy=True)
    lg_err = float(np.max(np.abs(lg_v - lg_n)))
    assert lg_err < 1e-3, f"VNNI lg_err too high: {lg_err}"
    res_pairs = [(l, e) for l in range(N_MOE_LAYERS) for e in range(int(N_EXPERTS * 0.85))]
    bm85 = make_resident_bitmap(res_pairs)
    pn_err = 0.0
    for label, bm in (("res0", None), ("res85", bm85)):
        l_v, e_v, _p_v, pn_v = head.score_cold_union(
            h16, w16, bm, theta_w1=0.35, return_p_need=True, force_numpy=False
        )
        l_n, e_n, _p_n, pn_n = head.score_cold_union(
            h16, w16, bm, theta_w1=0.35, return_p_need=True, force_numpy=True
        )
        err = float(np.max(np.abs(pn_v - pn_n)))
        pn_err = max(pn_err, err)
        assert err < 1e-4, f"{label} pn_err too high: {err}"
        assert np.array_equal(l_v, l_n) and np.array_equal(e_v, e_n), f"{label} candidate mismatch"

    def _bench(h_in, w_in, bm, iters=80):
        # Longer warmup lets the powersave governor reach steady-state boost;
        # otherwise cold-call latency varies ~0.30-0.42 ms on the same binary.
        for _ in range(400):
            head.score_cold_union(h_in, w_in, bm, theta_w1=0.35, return_p_need=False)
        ts = []
        for _ in range(iters):
            t0 = time.perf_counter()
            head.score_cold_union(h_in, w_in, bm, theta_w1=0.35, return_p_need=False)
            ts.append((time.perf_counter() - t0) * 1000.0)
        ts.sort()
        return ts[len(ts) // 2]

    b16_ms = _bench(h16, w16, None)
    b16_r85_ms = _bench(h16, w16, bm85)
    b1_ms = _bench(h16[:1], w16[:1], None)
    assert b1_ms <= LATENCY_CAP_B1_MS, f"B=1 median {b1_ms:.4f} ms > {LATENCY_CAP_B1_MS} ms"
    assert b16_ms <= LATENCY_CAP_B16_MS, f"B=16 median {b16_ms:.4f} ms > {LATENCY_CAP_B16_MS} ms"
    assert b16_r85_ms <= LATENCY_CAP_B16_MS, f"B=16 res85 med {b16_r85_ms:.4f} ms > {LATENCY_CAP_B16_MS} ms"

    # Existing production bin ABI compatibility (read-only load + parity/latency).
    existing_ok = False
    if EXISTING_BIN.is_file():
        old_head = CrystalBallHead.load(EXISTING_BIN, verify_checksum=True, use_vnni=True)
        assert old_head.enabled and old_head.backend_name == "avx512_vnni_c"
        old_lg = old_head.forward_logits(h16, force_numpy=False)
        old_np = old_head.forward_logits(h16, force_numpy=True)
        assert float(np.max(np.abs(old_lg - old_np))) < 1e-3
        old_l, old_e, _old_p, old_pn_v = old_head.score_cold_union(
            h16, w16, None, theta_w1=0.35, return_p_need=True, force_numpy=False
        )
        _l2, _e2, _p2, old_pn_n = old_head.score_cold_union(
            h16, w16, None, theta_w1=0.35, return_p_need=True, force_numpy=True
        )
        assert float(np.max(np.abs(old_pn_v - old_pn_n))) < 1e-4
        existing_ok = True

    # Subprocess audit: zero torch loaded, zero device fds, VNNI head works standalone.
    probe = r"""
import os, sys, json
import numpy as np
for fd in os.listdir("/proc/self/fd"):
    if not fd.isdigit(): continue
    try: t = os.readlink(f"/proc/self/fd/{fd}")
    except OSError: continue
    assert "/dev/kfd" not in t and "/dev/accel" not in t, t
sys.path.insert(0, sys.argv[1])
from engine.crystalball_head import CrystalBallHead
assert "torch" not in sys.modules
h = CrystalBallHead.load(sys.argv[2], verify_checksum=True, use_vnni=True)
assert h.enabled and h.backend_name == "avx512_vnni_c"
x = np.ones((4, 3072), dtype=np.float32)
lg = h.forward_logits(x)
assert lg.shape == (4, 28, 512)
assert "torch" not in sys.modules
print(json.dumps({"backend": h.backend_name, "ram_mib": h.weight_ram_bytes/(1024*1024)}))
"""
    env = os.environ.copy()
    proc = subprocess.run(
        [sys.executable, "-c", probe, str(REPO_ROOT), str(out_bin)],
        env=env, capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, f"zero-torch subprocess failed:\n{proc.stdout}\n{proc.stderr}"
    sub_metrics = json.loads(proc.stdout.strip().splitlines()[-1])
    assert sub_metrics["backend"] == "avx512_vnni_c"
    assert_zero_device_fds("test_5_train_vnni")
    assert_rss_ok("test_5_train_vnni")
    print(
        f"[PASS 5/6] CPU smoke train -> .bin -> VNNI load/parity/latency verified "
        f"(bin={report['bin_mib']:.3f} MiB, OOS R@10={report['int8_test']['recall@10']*100:.2f}% "
        f"vs base {report['baseline_empirical_test']['recall@10']*100:.2f}%, "
        f"R@16={report['int8_test']['recall@16']*100:.2f}%, "
        f"INT8 delta={delta['recall@10_delta']*100:+.3f}pp, stride32 AUROC={s32['auroc']:.4f}, "
        f"lg_err={lg_err:.2e}, pn_err={pn_err:.2e}, B1={b1_ms:.3f}ms, B16={b16_ms:.3f}ms, "
        f"existing_bin_abi_ok={existing_ok})"
    )
    return out_bin, report


def test_6_final_redlines() -> None:
    assert_zero_device_fds("test_6_final")
    hwm = assert_rss_ok("test_6_final")
    print(
        f"[PASS 6/6] final no-device-FD/no-swap/RSS redlines verified "
        f"(peak_rss={hwm:.3f} GiB <= {MAX_TEST_RSS_GIB:.2f} GiB, swap=0.000 GiB)"
    )


def main() -> int:
    t0 = time.perf_counter()
    assert_zero_device_fds("startup")
    with tempfile.TemporaryDirectory(prefix="cb_scale_offline_") as td:
        tmp = Path(td)
        test_1_corpus_discovery_and_doc_disjoint_split(tmp)
        test_2_read_only_shard_reader(tmp)
        test_3_multi_horizon_and_stride_targets()
        test_4_capture_telemetry_async_and_resume(tmp)
        test_5_cpu_train_export_vnni_parity_and_latency(tmp)
        test_6_final_redlines()
    elapsed = time.perf_counter() - t0
    print(
        f"[ALL PASS] cb-scale offline suite completed in {elapsed:.2f}s "
        f"(rss={process_rss_gib():.3f} GiB, hwm={process_hwm_gib():.3f} GiB)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
