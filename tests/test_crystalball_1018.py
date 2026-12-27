#!/usr/bin/env python3
"""End-to-end strictly CPU-only verification suite for #1018 Crystal-Ball pipeline.

Redlines enforced throughout:
  - ZERO `/dev/kfd` or `/dev/accel/accel0` opens (verified via `/proc/self/fd` audit!).
  - `HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" CUDA_VISIBLE_DEVICES=""`
  - `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`
  - Peak RSS `<= 4.0 GiB`, zero `torch.compile`, zero `expandable_segments:True`.

Coverage:
  1. Diverse 4-domain synthetic dry-run capture (`capture_1m_npu_trace.py`) ->
     FP8/BF16 codec fidelity, `NCTRACE2` checksums & corruption check, doc-disjoint
     split, `<think>`/`</think>` + `turn_end` boundary flags, 1M-tok disk projections
     (`h_block <= 3.0 GiB`, `expert_ids == 560 MB`).
  2. Eager CPU training (`train_crystalball_1018.py`) + aux tables (`L+2..L+4`,
     stride-16/32 re-entry, `</think>` return-snapshot) -> deterministic export
     `crystalball_r256_int8.bin` (`<= 5.5 MiB`), Castagnoli CRC32C C-vs-Python parity,
     strictly out-of-sample Recall@K/Precision@K lift over empirical Zipf baseline,
     FP32 vs INT8 parity, and `#1073` NVMe stall simulator output.
  3. Zero-PyTorch reload in an isolated subprocess (`"torch" not in sys.modules`!) ->
     AVX-512 VNNI vs NumPy parity, **1-Thread CPU latency `<= 0.50 ms/call`** at full
     `B=16`, graceful absent-file no-op, aux table hooks, and online bias update.
  4. `CrystalBallPriorityBridge` invariants -> 5-tier `IoPriority`, layer-band sort,
     FULL/W1_ONLY confidence tiering, residency bitmap filter, thermal-gated token
     bucket (`5.20` vs `4.20 GB/s`, `kDemand` bypass), zero-I/O epoch cancel, and
     H1c `polluted=True` zero-admit + lucky topic hit rescue.
  5. `/proc/self/fd` audit proving `0` `/dev/kfd` and `0` `/dev/accel` FDs + RSS `<= 4.0 GiB`.
"""

from __future__ import annotations

import os

# Enforce strict CPU-only, 1-thread BLAS before importing numpy/torch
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
from typing import Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.config import process_hwm_gib, process_rss_gib
from engine.crystalball_head import (
    CB_HEADER_BYTES,
    DEFAULT_THETA_FULL,
    DEFAULT_THETA_W1,
    MEAN_FULL_SLAB_BYTES,
    MEAN_W1_SLAB_BYTES,
    N_EXPERTS,
    N_MOE_LAYERS,
    CrystalBallHead,
    CrystalBallPriorityBridge,
    IoPriority,
    PrefetchPlanItem,
    SlabReadMode,
    StagedIoRequest,
    crc32c_bytes,
    crc32c_python,
    make_resident_bitmap,
    pack_crystalball_bin,
)
from scripts.capture_1m_npu_trace import (
    FLAG_THINK_END,
    FLAG_THINK_START,
    FLAG_TURN_END,
    H_DTYPE_BF16,
    H_DTYPE_FP8_SCALED,
    decode_bf16_u16,
    decode_fp8_e4m3fn_scaled,
    encode_bf16_u16,
    encode_fp8_e4m3fn_scaled,
    estimate_1m_disk_bytes,
    read_trace_shard,
    run_capture,
    write_trace_shard,
)

MAX_TEST_RSS_GIB = 4.0


def assert_zero_device_fds(tag: str) -> None:
    """Inspects `/proc/self/fd` and asserts 0 `/dev/kfd` and 0 `/dev/accel` FDs."""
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
    assert hwm <= MAX_TEST_RSS_GIB, f"[{tag}] Peak RSS {hwm:.3f} GiB > {MAX_TEST_RSS_GIB:.2f} GiB cap!"
    return hwm


# ---------------------------------------------------------------------------
# Test 1: Codecs, Shard Format & Dry-Run Synthetic Capture
# ---------------------------------------------------------------------------


def test_1_codecs_and_capture(tmp_dir: Path) -> Path:
    rng = np.random.default_rng(1018)
    # Test FP8 E4M3FN with 100x outlier channels (realistic NemoChonk activation profile)
    x = rng.standard_normal((64, 3072)).astype(np.float32) * 1.5
    x[:, 0] *= 100.0
    x[:, 17] *= -50.0
    q_u8, sc_f16 = encode_fp8_e4m3fn_scaled(x)
    x_rec = decode_fp8_e4m3fn_scaled(q_u8, sc_f16)
    cos_fp8 = float(np.dot(x.ravel(), x_rec.ravel()) / (np.linalg.norm(x) * np.linalg.norm(x_rec) + 1e-12))
    assert cos_fp8 >= 0.9980, f"FP8 scaled cosine too low: {cos_fp8:.6f}"

    # Test BF16 codec
    b_u16 = encode_bf16_u16(x)
    x_bf16 = decode_bf16_u16(b_u16)
    cos_bf16 = float(np.dot(x.ravel(), x_bf16.ravel()) / (np.linalg.norm(x) * np.linalg.norm(x_bf16) + 1e-12))
    assert cos_bf16 >= 0.9999, f"BF16 cosine too low: {cos_bf16:.6f}"

    # Verify 1M-token disk projections match prompt redlines
    p1m = estimate_1m_disk_bytes(h_dtype=H_DTYPE_FP8_SCALED, h_stride=1, n_tokens=1_000_000)
    assert p1m["h_block_bytes"] <= 3.0 * (1024**3), f"1M h_block too large: {p1m['h_block_bytes']}"
    assert p1m["expert_ids_bytes"] == 560_000_000, f"1M expert_ids != 560 MB: {p1m['expert_ids_bytes']}"

    # Run dry-run synthetic capture (diverse 4-domain corpus, fast procedural + local)
    trace_dir = tmp_dir / "trace_synth"
    summary = run_capture(
        out_dir=trace_dir,
        total_tokens=12_000,
        shard_tokens=4096,
        h_dtype=H_DTYPE_FP8_SCALED,
        h_stride=1,
        dry_run_synthetic=True,
        use_local_files=False,  # fast deterministic offline procedural mix
        seed=1018,
        max_rss_gib=MAX_TEST_RSS_GIB,
    )
    assert summary["gpu_dispatches"] == 0
    assert summary["mode"] == "dry_run_synthetic"
    assert summary["total_tokens"] >= 10_000
    for dom in ("code", "prose", "math_cot", "chat_json"):
        assert summary["domain_tokens"][dom] > 0, f"missing domain {dom}"
    for sp in ("train", "val", "test"):
        assert summary["split_tokens"][sp] > 0, f"missing split {sp}"
    assert summary["boundary_counts"]["turn_end"] > 0
    assert summary["boundary_counts"]["think_start"] > 0
    assert summary["boundary_counts"]["think_end"] > 0

    # Verify shard readback + checksum corruption rejection + BF16 shard round-trip
    first_shard = trace_dir / summary["shards"][0]["file"]
    hdr, data = read_trace_shard(first_shard, verify_checksum=True)
    assert data["expert_ids"].shape == (hdr.n_tokens, N_MOE_LAYERS, 10)
    assert data["expert_ids"].dtype == np.uint16
    assert data["h_block"].shape == (hdr.n_h_rows, 3072)

    bad_shard = tmp_dir / "corrupt.nctrace2"
    raw = bytearray(first_shard.read_bytes())
    raw[-1] ^= 0x01
    bad_shard.write_bytes(bytes(raw))
    try:
        read_trace_shard(bad_shard, verify_checksum=True)
        raise AssertionError("corrupt shard should have raised ValueError!")
    except ValueError:
        pass

    bf16_shard = tmp_dir / "test_bf16.nctrace2"
    write_trace_shard(
        bf16_shard,
        h_f32=data["h_block"][:64],
        expert_ids=data["expert_ids"][:64],
        flags=data["flags"][:64],
        domain_ids=data["domain_ids"][:64],
        token_ids=data["token_ids"][:64],
        split_id=0,
        shard_idx=99,
        h_dtype=H_DTYPE_BF16,
        h_stride=2,
    )
    bhdr, bdata = read_trace_shard(bf16_shard, verify_checksum=True)
    assert bhdr.h_dtype == H_DTYPE_BF16 and bhdr.h_stride == 2 and bdata["h_block"].shape == (32, 3072)

    assert_zero_device_fds("test_1_codecs_and_capture")
    print(
        f"[PASS 1/5] Capture & NCTRACE2 shards verified "
        f"(tokens={summary['total_tokens']:,}, fp8_cos={cos_fp8:.5f}, "
        f"1M_h={p1m['h_block_bytes']/(1024**3):.2f} GiB, 1M_exp=560 MB, "
        f"think_ends={summary['boundary_counts']['think_end']})"
    )
    return trace_dir


# ---------------------------------------------------------------------------
# Test 2: Eager CPU Training + Export crystalball_r256_int8.bin (<= 5.5 MiB)
# ---------------------------------------------------------------------------


def test_2_train_and_export(trace_dir: Path, tmp_dir: Path) -> Tuple[Path, Dict[str, object]]:
    # Import trainer only inside test 2 (CPU mode is strictly zero-PyTorch!)
    from scripts.train_crystalball_1018 import NumpyCrystalBallTrainer, train_and_export

    # Finite-difference gradient check on small synthetic dimensions
    gt = NumpyCrystalBallTrainer(dim=16, rank=8, n_moe_layers=2, n_experts=16, seed=7)
    rng_g = np.random.default_rng(9)
    gx = rng_g.standard_normal((4, 16)).astype(np.float32)
    gy = rng_g.integers(0, 16, size=(4, 2, 4), dtype=np.uint16)
    glw = np.ones(32, dtype=np.float32)
    _, grads = gt.loss_and_grads(gx, gy, glw)
    eps_fd = 1e-3
    for p_arr, g_arr, name in zip(gt._params(), grads, ("w_shared", "norm_weight", "w_route", "b_route")):
        flat_p = p_arr.ravel()
        flat_g = g_arr.ravel()
        for idx in (0, flat_p.size // 2, flat_p.size - 1):
            orig = float(flat_p[idx])
            flat_p[idx] = orig + eps_fd
            lp, _ = gt.loss_and_grads(gx, gy, glw)
            flat_p[idx] = orig - eps_fd
            lm, _ = gt.loss_and_grads(gx, gy, glw)
            flat_p[idx] = orig
            num_g = (lp - lm) / (2.0 * eps_fd)
            assert abs(num_g - float(flat_g[idx])) < 5e-4, (
                f"gradcheck failed for {name}[{idx}]: analytic={flat_g[idx]:.6f} vs fd={num_g:.6f}"
            )
    assert "torch" not in sys.modules, "CPU training path must not import torch!"

    # Verify Castagnoli CRC32C exact C-vs-Python parity against RFC 3720 check value!
    rfc_vec = b"123456789"
    c_crc = crc32c_bytes(rfc_vec)
    py_crc = crc32c_python(rfc_vec)
    assert c_crc == 0xE3069283, f"C CRC32C RFC3720 failed: {c_crc:#x}"
    assert py_crc == 0xE3069283, f"Py CRC32C RFC3720 failed: {py_crc:#x}"

    out_bin = tmp_dir / "crystalball_r256_int8.bin"
    rep_json = tmp_dir / "train_report.json"
    report = train_and_export(
        trace_dir=trace_dir,
        out_bin=out_bin,
        rank=256,
        epochs=5,
        batch_size=128,
        lr=4e-3,
        target_offset=1,
        with_aux_tables=True,
        device_req="cpu",
        seed=1018,
        max_rss_gib=MAX_TEST_RSS_GIB,
        report_json=rep_json,
    )

    assert out_bin.is_file()
    bin_mib = out_bin.stat().st_size / (1024.0 * 1024.0)
    assert bin_mib <= 5.5, f"crystalball_r256_int8.bin too large: {bin_mib:.3f} MiB > 5.5 MiB!"
    assert report["device"] == "cpu"
    assert report["head_weight_ram_mib"] <= 5.5, f"head RAM {report['head_weight_ram_mib']:.3f} MiB > 5.5 MiB"

    # Also verify no-aux-tables binary matches spec ~4.31 MiB
    out_base = tmp_dir / "crystalball_r256_base.bin"
    rep_base = train_and_export(
        trace_dir=trace_dir,
        out_bin=out_base,
        rank=256,
        epochs=1,
        batch_size=256,
        lr=4e-3,
        with_aux_tables=False,
        device_req="cpu",
        seed=1018,
        max_rss_gib=MAX_TEST_RSS_GIB,
    )
    base_mib = out_base.stat().st_size / (1024.0 * 1024.0)
    assert 4.20 <= base_mib <= 4.40, f"base r=256 bin size unexpected: {base_mib:.3f} MiB"

    # Verify strict out-of-sample learning over empirical Zipf baseline!
    base_r10 = report["baseline_empirical_test"]["recall@10"]
    int8_r10 = report["int8_test"]["recall@10"]
    int8_r20 = report["int8_test"]["recall@20"]
    int8_p10 = report["int8_test"]["precision@10"]
    assert int8_r10 > base_r10 + 0.05, (
        f"INT8 held-out Recall@10 ({int8_r10:.4f}) did not beat empirical baseline ({base_r10:.4f})!"
    )
    assert int8_p10 > base_r10 + 0.05
    assert report["fp32_vs_int8_parity"]["cosine"] >= 0.990, (
        f"FP32 vs INT8 parity cosine too low: {report['fp32_vs_int8_parity']}"
    )

    # Verify #1073 NVMe stall simulator output
    sim_rows = report["sim_nvme_stall_reduction"]
    assert len(sim_rows) == 3
    for row in sim_rows:
        assert row["stall_reduction_pct"] > 0.0 and row["tok_s_lift_pct"] > 0.0

    # Verify corruption detection on crystalball_r256_int8.bin
    corrupt_bin = tmp_dir / "corrupt_cb.bin"
    raw = bytearray(out_bin.read_bytes())
    raw[CB_HEADER_BYTES + 123] ^= 0x80
    corrupt_bin.write_bytes(bytes(raw))
    try:
        CrystalBallHead.load(corrupt_bin, verify_checksum=True)
        raise AssertionError("corrupt crystalball bin should have failed CRC32C/SHA256!")
    except ValueError:
        pass

    assert_zero_device_fds("test_2_train_and_export")
    print(
        f"[PASS 2/5] Train & INT8 export verified "
        f"(bin={bin_mib:.3f} MiB <= 5.5, base={base_mib:.3f} MiB, "
        f"OOS R@10={int8_r10*100:.2f}% vs base {base_r10*100:.2f}%, "
        f"R@20={int8_r20*100:.2f}%, parity_cos={report['fp32_vs_int8_parity']['cosine']:.5f})"
    )
    return out_bin, report


# ---------------------------------------------------------------------------
# Test 3: Zero-PyTorch Isolated Subprocess Reload, Parity & <= 0.5 ms 1T Latency
# ---------------------------------------------------------------------------


def test_3_zero_torch_reload_parity_and_latency(bin_path: Path) -> Dict[str, float]:
    """Runs inside a clean Python subprocess that NEVER imports torch!"""
    probe_code = r"""
import json, os, sys, time
import numpy as np

# Must NOT have torch loaded!
assert "torch" not in sys.modules, "torch leaked into zero-PyTorch head test!"
sys.path.insert(0, sys.argv[1])
from engine.crystalball_head import (
    CrystalBallHead, make_resident_bitmap, N_MOE_LAYERS, N_EXPERTS,
)
assert "torch" not in sys.modules, "engine.crystalball_head imported torch!"

# Check /proc/self/fd has 0 /dev/kfd or /dev/accel
for fd in os.listdir("/proc/self/fd"):
    if not fd.isdigit(): continue
    try: t = os.readlink(f"/proc/self/fd/{fd}")
    except OSError: continue
    assert "/dev/kfd" not in t and "/dev/accel" not in t, f"open device fd: {t}"

# 1. Absent file -> graceful no-op (lossless golden untouched)
noop = CrystalBallHead.load_optional("/nonexistent/path/crystalball_r256_int8.bin")
assert not noop.enabled and noop.weight_ram_bytes == 0
h_dummy = np.zeros((16, 3072), dtype=np.float32)
assert noop.plan_prefetch(h_dummy) == []

# 2. Reload exported binary
head = CrystalBallHead.load(sys.argv[2], verify_checksum=True, use_vnni=True)
assert head.enabled
assert head.weight_ram_bytes <= 5.5 * 1024 * 1024, f"RAM {head.weight_ram_bytes}"
assert "torch" not in sys.modules

# 3. Exact VNNI vs pure-NumPy parity (forward_logits & score_cold_union)
rng = np.random.default_rng(42)
h16 = rng.standard_normal((16, 3072)).astype(np.float32) * 1.2
w16 = np.exp(-0.08 * np.arange(16, dtype=np.float32)).astype(np.float32)

lg_vnni = head.forward_logits(h16, force_numpy=False)
lg_np = head.forward_logits(h16, force_numpy=True)
lg_max_err = float(np.max(np.abs(lg_vnni - lg_np)))
assert lg_max_err < 1e-3, f"VNNI vs NumPy logit diff too high: {lg_max_err}"

# Test both 0% resident and 85% resident cold-union parity
res_pairs = [(l, e) for l in range(N_MOE_LAYERS) for e in range(int(N_EXPERTS * 0.85))]
bm85 = make_resident_bitmap(res_pairs)

for label, bm in (("res0", None), ("res85", bm85)):
    l_v, e_v, p_v, pn_v = head.score_cold_union(h16, w16, bm, theta_w1=0.35, return_p_need=True, force_numpy=False)
    l_n, e_n, p_n, pn_n = head.score_cold_union(h16, w16, bm, theta_w1=0.35, return_p_need=True, force_numpy=True)
    pn_err = float(np.max(np.abs(pn_v - pn_n)))
    assert pn_err < 1e-4, f"{label} P_need VNNI vs NumPy diff: {pn_err}"
    assert np.array_equal(l_v, l_n) and np.array_equal(e_v, e_n), f"{label} candidate set mismatch!"
    if bm is not None:
        # Zero resident experts should ever appear
        res_set = set(res_pairs)
        for li, ei in zip(l_v.tolist(), e_v.tolist()):
            assert (li, ei) not in res_set, f"resident expert {(li, ei)} leaked!"

# 4. Auxiliary table hooks & online bias adaptation (< 50 us)
la_cands = head.lookahead_l2_l4_candidates(0, [0, 1, 2, 3, 4], min_prob=0.05)
assert len(la_cands) > 0, "expected non-empty L+2..L+4 lookahead candidates"
sr16 = head.stride_reentry_prob(0, 0, stride=16)
sr32 = head.stride_reentry_prob(0, 0, stride=32)
assert 0.0 <= sr16 <= 1.0 and 0.0 <= sr32 <= 1.0

pre_think = np.tile(np.arange(10, dtype=np.uint16)[None, :], (N_MOE_LAYERS, 1))
head.on_think_start(pre_think)
think_boosts = head.on_think_end()
assert len(think_boosts) > 0, "expected non-empty </think> return-snapshot boosts"

b_before = float(head.b_route_f32[0, 7])
t_b0 = time.perf_counter()
head.update_online_bias(0, [7, 11, 13], lr=0.02)
bias_us = (time.perf_counter() - t_b0) * 1e6
assert float(head.b_route_f32[0, 7]) > b_before

# 5. 1-Thread CPU Latency Benchmark (<= 0.50 ms/call!)
def bench(h_in, w_in, bm, iters=60):
    for _ in range(10):
        head.score_cold_union(h_in, w_in, bm, theta_w1=0.35, return_p_need=False)
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        head.score_cold_union(h_in, w_in, bm, theta_w1=0.35, return_p_need=False)
        ts.append((time.perf_counter() - t0) * 1000.0)
    ts.sort()
    return ts[0], ts[len(ts)//2], ts[int(len(ts)*0.95)]

b16_r0_min, b16_r0_med, b16_r0_p95 = bench(h16, w16, None)
b16_r85_min, b16_r85_med, b16_r85_p95 = bench(h16, w16, bm85)
b1_r0_min, b1_r0_med, b1_r0_p95 = bench(h16[:1], w16[:1], None)

assert b16_r0_med <= 0.50, f"1T CPU latency B=16 (0% res) median {b16_r0_med:.3f} ms > 0.50 ms!"
assert b16_r85_med <= 0.50, f"1T CPU latency B=16 (85% res) median {b16_r85_med:.3f} ms > 0.50 ms!"
assert b1_r0_med <= 0.50, f"1T CPU latency B=1 median {b1_r0_med:.3f} ms > 0.50 ms!"
assert "torch" not in sys.modules

print(json.dumps({
    "backend": head.backend_name,
    "weight_ram_mib": head.weight_ram_bytes / (1024.0 * 1024.0),
    "lg_max_err": lg_max_err,
    "b16_res0_med_ms": b16_r0_med,
    "b16_res0_p95_ms": b16_r0_p95,
    "b16_res85_med_ms": b16_r85_med,
    "b1_res0_med_ms": b1_r0_med,
    "bias_update_us": bias_us,
}))
"""
    env = os.environ.copy()
    env["HIP_VISIBLE_DEVICES"] = ""
    env["ROCR_VISIBLE_DEVICES"] = ""
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", probe_code, str(REPO_ROOT), str(bin_path)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Zero-PyTorch subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    metrics = json.loads(proc.stdout.strip().splitlines()[-1])
    assert_zero_device_fds("test_3_zero_torch")
    print(
        f"[PASS 3/5] Zero-PyTorch reload, parity & 1T CPU latency verified "
        f"(backend={metrics['backend']}, ram={metrics['weight_ram_mib']:.3f} MiB, "
        f"B16_res0={metrics['b16_res0_med_ms']:.3f}ms, B16_res85={metrics['b16_res85_med_ms']:.3f}ms, "
        f"B1={metrics['b1_res0_med_ms']:.3f}ms <= 0.50ms, max_err={metrics['lg_max_err']:.2e})"
    )
    return metrics


# ---------------------------------------------------------------------------
# Test 4: Priority-Queue Bridge, Thermal Pacing, Epoch Cancel & H1c Zero-Admit
# ---------------------------------------------------------------------------


def test_4_priority_bridge_epoch_cancel_and_h1c() -> None:
    fake_t = [100.0]
    fake_temp = [55_000]  # 55 C (below 70 C throttle threshold)

    bridge = CrystalBallPriorityBridge(
        hw_qd_target=4,
        max_staging_slots=64,
        draft_byte_budget=160 * 1024 * 1024,
        thermal_cap_gbs=5.20,
        hot_cap_gbs=4.20,
        burst_bytes=16 * 1024 * 1024,
        clock_fn=lambda: fake_t[0],
        temp_mc_fn=lambda: fake_temp[0],
    )

    # 4a. Thermal rate switching (5.20 GB/s nominal vs 4.20 GB/s at >= 70,000 mC)
    assert abs(bridge.current_rate_bytes_per_sec() - 5.20e9) < 1.0
    fake_temp[0] = 72_000
    assert abs(bridge.current_rate_bytes_per_sec() - 4.20e9) < 1.0
    fake_temp[0] = 55_000

    # 4b. Layer-band ordering (M00..M03 before M04..M07 before M24..M27) + FULL/W1_ONLY tiering
    plan = [
        PrefetchPlanItem(layer_id=24, expert_id=10, p_need=0.95, slab_mode=SlabReadMode.FULL, slab_bytes=MEAN_FULL_SLAB_BYTES, layer_band=6),
        PrefetchPlanItem(layer_id=5, expert_id=20, p_need=0.80, slab_mode=SlabReadMode.FULL, slab_bytes=MEAN_FULL_SLAB_BYTES, layer_band=1),
        PrefetchPlanItem(layer_id=2, expert_id=30, p_need=0.45, slab_mode=SlabReadMode.W1_ONLY, slab_bytes=MEAN_W1_SLAB_BYTES, layer_band=0),
        PrefetchPlanItem(layer_id=1, expert_id=31, p_need=0.72, slab_mode=SlabReadMode.FULL, slab_bytes=MEAN_FULL_SLAB_BYTES, layer_band=0),
        PrefetchPlanItem(layer_id=0, expert_id=32, p_need=0.68, slab_mode=SlabReadMode.FULL, slab_bytes=MEAN_FULL_SLAB_BYTES, layer_band=0),
    ]
    # Add 15 more staged entries for epoch=5 to verify zero-I/O cancellation
    for i in range(15):
        plan.append(
            PrefetchPlanItem(
                layer_id=8 + (i % 16),
                expert_id=100 + i,
                p_need=0.50 + 0.02 * i,
                slab_mode=SlabReadMode.W1_ONLY if i % 2 == 0 else SlabReadMode.FULL,
                slab_bytes=MEAN_W1_SLAB_BYTES if i % 2 == 0 else MEAN_FULL_SLAB_BYTES,
                layer_band=(8 + (i % 16)) // 4,
            )
        )
    staged_n = bridge.stage_prefetch_plan(plan, draft_epoch=5, assumed_prefix_hash=0xABCD)
    assert staged_n == 20

    # Also stage one higher-priority L1 prefetch -> must ALWAYS pop ahead of kPrefetchDraft!
    l1_req = StagedIoRequest(
        layer_id=12,
        expert_id=7,
        file_offset=4096,
        length=MEAN_FULL_SLAB_BYTES,
        priority=IoPriority.kPrefetchL1,
        score=0.90,
        draft_epoch=4,
    )
    assert bridge.stage_request(l1_req)

    popped = bridge.pop_for_submit()
    assert len(popped) == 4, f"expected QD=4 pop, got {len(popped)}"
    # Item 0 MUST be kPrefetchL1; items 1..3 MUST be band-0 (M00..M03) sorted by -p_need!
    assert popped[0].priority == IoPriority.kPrefetchL1 and popped[0].expert_id == 7
    assert [r.layer_id for r in popped[1:]] == [1, 0, 2], f"band-0 sort wrong: {[(r.layer_id, r.score) for r in popped[1:]]}"
    assert popped[3].slab_mode == SlabReadMode.W1_ONLY

    # 4c. Partial acceptance (a < K) -> Zero-I/O Epoch Cancel + H1c polluted=True Zero-Admit!
    # Right now: 3 kPrefetchDraft in-flight (epoch=5), 17 kPrefetchDraft still staged (epoch=5), 1 L1 in-flight!
    cancelled_zero_io, marked_polluted = bridge.cancel_stale_epoch(min_epoch=6)
    assert cancelled_zero_io == 17, f"expected 17 zero-I/O cancels, got {cancelled_zero_io}"
    assert marked_polluted == 3, f"expected 3 in-flight marked polluted, got {marked_polluted}"
    assert bridge.stats.cancelled_zero_io == 17
    assert bridge.stats.nvme_bytes_saved_zero_io > 30 * 1024 * 1024
    assert len(bridge.staged) == 0

    # Complete all 4 in-flight reads and verify strict H1c polluted=True zero-admit!
    admit_log: List[Tuple[int, int, bool]] = []
    for r in popped:
        bridge.complete_io(r.user_tag, admit_fn=lambda l, e, pol: admit_log.append((l, e, pol)))

    # Only the non-draft L1 read (12, 7) may be admitted to UnifiedExpertCache!
    assert bridge.cache_admitted == {(12, 7)}, f"POLLUTION LEAK! cache_admitted={bridge.cache_admitted}"
    assert bridge.stats.polluted_zero_admit == 3
    polluted_calls = [(l, e) for (l, e, pol) in admit_log if pol]
    clean_calls = [(l, e) for (l, e, pol) in admit_log if not pol]
    assert len(polluted_calls) == 3 and clean_calls == [(12, 7)]

    # Verify lucky topic hit rescue ONLY on explicit demand from revised block t+1
    assert bridge.rescue_lucky_topic_hit(1, 31) is True
    assert (1, 31) in bridge.cache_admitted
    assert bridge.stats.lucky_topic_hits == 1
    assert (0, 32) not in bridge.cache_admitted  # untouched stale slab stays unadmitted!

    # 4d. Token-bucket depletion: kPrefetchDraft throttles, kDemand ALWAYS bypasses!
    bridge._tokens = 0.0
    d_req = StagedIoRequest(
        layer_id=0, expert_id=1, file_offset=0, length=MEAN_FULL_SLAB_BYTES,
        priority=IoPriority.kPrefetchDraft, score=0.99, draft_epoch=6,
    )
    bridge.stage_request(d_req)
    assert bridge.pop_for_submit() == [], "kPrefetchDraft should throttle at 0 tokens!"
    assert bridge.stats.draft_throttled_thermal >= 1

    demand = StagedIoRequest(
        layer_id=0, expert_id=2, file_offset=0, length=MEAN_FULL_SLAB_BYTES,
        priority=IoPriority.kDemand, score=1.0, draft_epoch=6,
    )
    sub_dem = bridge.submit_demand([demand])
    assert len(sub_dem) == 1 and demand.user_tag in bridge.inflight
    bridge.complete_io(demand.user_tag)
    assert (0, 2) in bridge.cache_admitted

    # 4e. Full acceptance commit_epoch promotes valid staging slabs & upgrades remaining queued!
    fake_t[0] += 0.010  # +10 ms -> refills 52 MB (clamped to 16 MiB burst)
    bridge.stage_request(
        StagedIoRequest(
            layer_id=3, expert_id=55, file_offset=0, length=MEAN_FULL_SLAB_BYTES,
            priority=IoPriority.kPrefetchDraft, score=0.88, draft_epoch=6,
        )
    )
    p6 = bridge.pop_for_submit()
    assert len(p6) == 2
    bridge.complete_io(p6[0].user_tag)  # (0, 1) completes into valid staging
    bridge.complete_io(p6[1].user_tag)  # (3, 55) completes into valid staging
    # Stage one more epoch=6 item still queued
    q6 = StagedIoRequest(
        layer_id=2, expert_id=99, file_offset=0, length=MEAN_W1_SLAB_BYTES,
        priority=IoPriority.kPrefetchDraft, score=0.55, draft_epoch=6,
    )
    bridge.stage_request(q6)
    prom_slots, upg_queued = bridge.commit_epoch(valid_epoch=6)
    assert prom_slots == 2 and upg_queued == 1
    assert (0, 1) in bridge.cache_admitted and (3, 55) in bridge.cache_admitted
    assert q6.priority == IoPriority.kPrefetchL1

    assert_zero_device_fds("test_4_priority_bridge")
    print(
        f"[PASS 4/5] Priority bridge invariants verified "
        f"(zero_io_cancel={bridge.stats.cancelled_zero_io}, polluted_zero_admit={bridge.stats.polluted_zero_admit}, "
        f"lucky_hits={bridge.stats.lucky_topic_hits}, promoted={bridge.stats.promoted_valid})"
    )


# ---------------------------------------------------------------------------
# Test 5: Final Hardware Redline & Peak RSS Gate
# ---------------------------------------------------------------------------


def test_5_final_redlines() -> None:
    assert_zero_device_fds("test_5_final")
    hwm = assert_rss_ok("test_5_final")
    print(
        f"[PASS 5/5] Hardware & RSS redlines verified "
        f"(0 /dev/kfd FDs, 0 /dev/accel FDs, peak_rss={hwm:.3f} GiB <= {MAX_TEST_RSS_GIB:.2f} GiB)"
    )


def main() -> int:
    t0 = time.perf_counter()
    assert_zero_device_fds("startup")
    with tempfile.TemporaryDirectory(prefix="cb1018_test_") as td:
        tmp = Path(td)
        trace_dir = test_1_codecs_and_capture(tmp)
        bin_path, _rep = test_2_train_and_export(trace_dir, tmp)
        test_3_zero_torch_reload_parity_and_latency(bin_path)
        test_4_priority_bridge_epoch_cancel_and_h1c()
        test_5_final_redlines()
    elapsed = time.perf_counter() - t0
    print(f"[ALL PASS] #1018 Crystal-Ball CPU-only E2E suite completed in {elapsed:.2f}s (RSS={process_rss_gib():.3f} GiB, HWM={process_hwm_gib():.3f} GiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
