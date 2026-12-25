#!/usr/bin/env python3
"""Live end-to-end verification & benchmark suite for NemoChonk-16G XDNA2 NPU kernels.

Runs live on flowz13 /dev/accel/accel0 (xdna://0?columns=8 -> 8 cols x 4 rows = 32 AIE2P tiles,
0W/0% GPU, zero conflict with gfx1151).

Checks:
  1. Reproducibility & applicability of patches/loom-0.3/0001-aie2p-sparse-bfp16.patch
  2. 32-core dense vs 2:4 sparse BFP16 numerical parity (max_abs_err <= 1e-3) & sustained TFLOPS
  3. 32-core on-tile <=4 KB tANS -> E2M1 -> bfp16ebs8 decode bit-exactness (0 mismatches) & GB/s
  4. 32-core end-to-end 1-pass BFP16 MoE expert prefill (M=64, 768 -> 4096 -> 768) parity & latency
  5. System hygiene (gpu_busy_percent == 0, DPM == auto, RSS <= 16 GiB, stray loom procs == 0)

Usage:
  /home/q/Development/Scratch/loom-0.3/venv/bin/python3 tests/test_npu_sparse.py
"""
from __future__ import annotations

import json
import pathlib
import resource
import subprocess
import sys
import tempfile
import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
NPU_DIR = REPO_ROOT / "kernels" / "npu"
LOOM_MAIN = pathlib.Path("/home/q/Development/Scratch/loom-main")
LOOM_ROOT = LOOM_MAIN if (LOOM_MAIN / "build/loom/src/loom/tools/loom-test/loom-test").is_file() else pathlib.Path("/home/q/Development/Scratch/loom-0.3")
PATCH_PATH = (
    LOOM_MAIN / "0001-aie2p-sparse-bfp16-main.patch"
    if LOOM_ROOT == LOOM_MAIN and (LOOM_MAIN / "0001-aie2p-sparse-bfp16-main.patch").is_file()
    else REPO_ROOT / "patches" / "loom-0.3" / "0001-aie2p-sparse-bfp16.patch"
)
LOOM_TEST = LOOM_ROOT / "build/loom/src/loom/tools/loom-test/loom-test"
LOOM_BENCH = LOOM_ROOT / "build/loom/src/loom/tools/loom-benchmark/loom-benchmark"
DEVICE = "xdna://0?columns=8"

sys.path.insert(0, str(NPU_DIR))
import gen_npu_kernels as gk
import gen_tans_decode as gt
import gen_moe_prefill as gm


def _read_sensors() -> tuple[int, float, str]:
    gpu_busy = int(pathlib.Path("/sys/class/drm/card1/device/gpu_busy_percent").read_text().strip())
    ppt_w = int(pathlib.Path("/sys/class/hwmon/hwmon12/power1_input").read_text().strip()) / 1e6
    dpm = pathlib.Path("/sys/class/drm/card1/device/power_dpm_force_performance_level").read_text().strip()
    return gpu_busy, ppt_w, dpm


def _run_bench(loom_file: pathlib.Path, bench_sym: str, out_json: pathlib.Path) -> dict:
    subprocess.run(
        [
            str(LOOM_BENCH),
            f"--device={DEVICE}",
            "--batch-size=1",
            "--measure=dispatch_complete",
            "--warmup-iterations=3",
            f"--benchmark={bench_sym}",
            f"--output={out_json}",
            str(loom_file),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(out_json.read_text())["work_items"][0]["measurement"]["operation_timing_ns"]


def test_loom_patch() -> None:
    assert PATCH_PATH.is_file() and PATCH_PATH.stat().st_size > 0, f"Missing patch {PATCH_PATH}"
    subprocess.run(
        ["git", "-C", str(LOOM_ROOT / "hrx-system"), "apply", "--check", "--reverse", str(PATCH_PATH)],
        check=True,
    )
    print(f"[PASS] {LOOM_ROOT.name} patch verified cleanly applied ({PATCH_PATH.stat().st_size} B)")


def test_dense_vs_sparse_32core(tmp: pathlib.Path) -> None:
    rng = np.random.default_rng(7)

    # 1) Parity test (n_iters=1) for dense (k_tile=512) and 2:4 sparse EY_QEX (k_tile=768)
    for mode, k_tile in [("dense", 512), ("sparse", 768)]:
        A = rng.standard_normal((16, k_tile)).astype(np.float32) * 0.5
        B = rng.standard_normal((16, k_tile)).astype(np.float32) * 0.5
        if mode == "dense":
            a_bytes, A_dq = gk.pack_dense_16xk_ebs8(A)
            b_bytes, B_dq = gk.pack_dense_16xk_ebs8(B)
        else:
            a_bytes, A_dq = gk.pack_dense_16xk_ebs16(A)
            b_bytes, B_dq = gk.pack_sparse_16xk_qex(B)
        C_ref = A_dq @ B_dq.T

        a_npy, b_npy = tmp / f"{mode}_a.npy", tmp / f"{mode}_b.npy"
        np.save(a_npy, a_bytes.view(np.int32))
        np.save(b_npy, b_bytes.view(np.int32))

        src = gk.generate_32core_bench_module(mode, k_tile, n_iters=1, kernel_name=f"k_{mode}_p", n_inner=1)
        ai, bi, ci = len(a_bytes) // 4, len(b_bytes) // 4, 32 * 256
        p_loom = tmp / f"{mode}_parity.loom"
        p_loom.write_text(
            src
            + f"""
check.case public @p {{
  %a = check.file.read.npy path("{a_npy}") : tensor<{ai}xi32>
  %b = check.file.read.npy path("{b_npy}") : tensor<{bi}xi32>
  %c = check.generate.fill value(0) : tensor<{ci}xi32>
  kernel.launch @k_{mode}_p(%a, %b, %c) : (tensor<{ai}xi32>, tensor<{bi}xi32>, tensor<{ci}xi32>)
  check.file.write.npy value(%c) path("{mode}_c.npy") mode(always) : tensor<{ci}xi32>
  check.return
}}
"""
        )
        subprocess.run(
            [str(LOOM_TEST), f"--device={DEVICE}", f"--file-output-root={tmp}", str(p_loom), "--case=@p"],
            check=True,
            capture_output=True,
            text=True,
        )
        c_raw = np.load(tmp / f"{mode}_c.npy").view(np.float32).reshape(32, 4, 8, 8)
        max_err = 0.0
        for tid in range(32):
            tile = np.zeros((16, 16), dtype=np.float32)
            tile[0:8, 0:8] = c_raw[tid, 0]
            tile[0:8, 8:16] = c_raw[tid, 1]
            tile[8:16, 0:8] = c_raw[tid, 2]
            tile[8:16, 8:16] = c_raw[tid, 3]
            max_err = max(max_err, float(np.max(np.abs(tile - C_ref))))
        assert max_err <= 1e-3, f"{mode} parity failed: max_abs_err={max_err}"
        print(f"[PASS] 32-core {mode:6s} BFP16 parity (k={k_tile}): max_abs_err={max_err:.3e} (all 32 tiles)")

    # 2) Live sustained TFLOPS benchmark using checked-in .loom kernels!
    results = {}
    for mode, fname, ksym, k_tile, n_iters in [
        ("dense", "nc16_npu_dense_bfp16.loom", "nc16_dense_bfp16_32core", 512, 48000),
        ("sparse", "nc16_npu_sparse_w2.loom", "nc16_sparse_w2_32core", 768, 48000),
    ]:
        base = (NPU_DIR / fname).read_text()
        a_npy, b_npy = tmp / f"{mode}_a.npy", tmp / f"{mode}_b.npy"
        ai, bi, ci = len(np.load(a_npy)), len(np.load(b_npy)), 32 * 256
        b_loom = tmp / f"{mode}_bench.loom"
        b_loom.write_text(
            base
            + f"""
check.case public @c {{
  %a = check.file.read.npy path("{a_npy}") : tensor<{ai}xi32>
  %b = check.file.read.npy path("{b_npy}") : tensor<{bi}xi32>
  %c = check.generate.fill value(0) : tensor<{ci}xi32>
  kernel.launch @{ksym}(%a, %b, %c) : (tensor<{ai}xi32>, tensor<{bi}xi32>, tensor<{ci}xi32>)
  check.return
}}
check.benchmark<@c> @b
"""
        )
        t = _run_bench(b_loom, "@b", tmp / f"{mode}_bench.json")
        flops = 32 * n_iters * 2 * 16 * 16 * k_tile
        tf_p50 = flops / (t["p50"] * 1e3)
        tf_min = flops / (t["min"] * 1e3)
        gpu_busy, ppt_w, _ = _read_sensors()
        assert gpu_busy == 0, f"GPU busy={gpu_busy}% during NPU {mode} bench!"
        results[mode] = (tf_p50, tf_min, t["p50"] / 1e6, ppt_w)
        print(f"[PASS] 32-core {mode:6s} BFP16 bench: p50={tf_p50:.2f} TF ({t['p50']/1e6:.2f}ms), min={tf_min:.2f} TF, gpu={gpu_busy}%, ppt={ppt_w:.1f}W")

    assert results["dense"][0] >= 48.0, f"Dense TFLOPS too low: {results['dense']}"
    assert results["sparse"][1] >= 90.0 and results["sparse"][0] >= 80.0, f"Sparse TFLOPS below target: {results['sparse']}"
    speedup_p50 = results["sparse"][0] / results["dense"][0]
    speedup_min = results["sparse"][1] / results["dense"][1]
    assert speedup_min >= 1.65, f"Sparse speedup too low: min={speedup_min:.2f}x"
    print(f"[PASS] 2:4 sparse BFP16 speedup vs dense: p50={speedup_p50:.2f}x ({results['sparse'][0]:.2f} vs {results['dense'][0]:.2f} TF), min={speedup_min:.2f}x ({results['sparse'][1]:.2f} vs {results['dense'][1]:.2f} TF)")


def test_tans_decode_32core(tmp: pathlib.Path) -> None:
    rng = np.random.default_rng(1337)
    n_blocks_total = 512
    n_per_stream = n_blocks_total // 2
    n_syms = n_per_stream * 32
    nibs_a = rng.choice(16, size=n_syms, p=gt.DEFAULT_E2M1_WEIGHTS).astype(np.uint8)
    nibs_b = rng.choice(16, size=n_syms, p=gt.DEFAULT_E2M1_WEIGHTS).astype(np.uint8)
    sc_a = rng.integers(120, 134, size=n_per_stream, dtype=np.uint8)
    sc_b = rng.integers(120, 134, size=n_per_stream, dtype=np.uint8)

    tbl = gt.tans_build_table_from_bytes(np.concatenate([nibs_a, nibs_b]), alpha_size=16, table_log=8)
    st_a, bl_a, bytes_a = gt.tans_encode_4way(tbl, nibs_a)
    st_b, bl_b, bytes_b = gt.tans_encode_4way(tbl, nibs_b)
    fused_lut = gt.build_fused_lut_4kb(tbl["dtable32"], table_log=8)
    in_bytes = gt.pack_dual4_tile_input(fused_lut, sc_a, sc_b, st_a, bl_a, bytes_a, st_b, bl_b, bytes_b)
    ref_tile = np.concatenate([gt.mxfp4_to_bfp16ebs8_ref(nibs_a, sc_a), gt.mxfp4_to_bfp16ebs8_ref(nibs_b, sc_b)])
    ref_all = np.tile(ref_tile, 32)

    in_npy = tmp / "tans_in.npy"
    np.save(in_npy, in_bytes.view(np.int32))
    in_i32, out_i32 = len(in_bytes) // 4, len(ref_all) // 4
    base = (NPU_DIR / "nc16_npu_tans_decode.loom").read_text()
    t_loom = tmp / "tans_test.loom"
    t_loom.write_text(
        base
        + f"""
check.case public @p {{
  %in = check.file.read.npy path("{in_npy}") : tensor<{in_i32}xi32>
  %o = check.generate.fill value(0) : tensor<{out_i32}xi32>
  kernel.launch @nc16_tans_decode_32core(%in, %o) : (tensor<{in_i32}xi32>, tensor<{out_i32}xi32>)
  check.file.write.npy value(%o) path("tans_out.npy") mode(always) : tensor<{out_i32}xi32>
  check.return
}}
check.case public @c {{
  %in = check.file.read.npy path("{in_npy}") : tensor<{in_i32}xi32>
  %o = check.generate.fill value(0) : tensor<{out_i32}xi32>
  kernel.launch @nc16_tans_decode_32core(%in, %o) : (tensor<{in_i32}xi32>, tensor<{out_i32}xi32>)
  check.return
}}
check.benchmark<@c> @b
"""
    )
    subprocess.run(
        [str(LOOM_TEST), f"--device={DEVICE}", f"--file-output-root={tmp}", str(t_loom), "--case=@p"],
        check=True,
        capture_output=True,
        text=True,
    )
    got = np.load(tmp / "tans_out.npy").view(np.uint8)
    mis = int(np.sum(got != ref_all))
    assert mis == 0, f"tANS decode mismatches: {mis}/{len(ref_all)}"

    t = _run_bench(t_loom, "@b", tmp / "tans_bench.json")
    tot_bfp16 = 32 * 64 * len(ref_tile)
    gbps_p50 = tot_bfp16 / t["p50"]
    gbps_min = tot_bfp16 / t["min"]
    gpu_busy, ppt_w, _ = _read_sensors()
    assert gpu_busy == 0, f"GPU busy={gpu_busy}% during tANS bench!"
    assert gbps_min >= 6.0 and gbps_p50 >= 5.5, f"tANS decode regression: p50={gbps_p50:.2f} min={gbps_min:.2f}"
    print(f"[PASS] 32-core <=4KB tANS->bfp16ebs8 decode: mis=0/{len(ref_all)}, p50={gbps_p50:.2f} GB/s ({t['p50']/1e6:.3f}ms), min={gbps_min:.2f} GB/s, gpu={gpu_busy}%, ppt={ppt_w:.1f}W")


def _dequant_qex_64x4096(qbytes: np.ndarray) -> np.ndarray:
    A = np.zeros((64, 4096), dtype=np.float32)
    pos = 0
    for mg in range(4):
        for s in range(256):
            for half in range(2):
                for n in range(8):
                    tok = mg * 16 + half * 8 + n
                    mask = int(qbytes[pos]) | (int(qbytes[pos + 1]) << 8)
                    E = int(qbytes[pos + 2])
                    m = qbytes[pos + 3 : pos + 11].view(np.int8)
                    vals = gk.dequant_bfp16_block(E, m)
                    ks = [k for k in range(16) if (mask >> k) & 1]
                    assert len(ks) == 8
                    for j, k in enumerate(ks):
                        A[tok, s * 16 + k] = vals[j]
                    pos += 11
    return A


def test_moe_prefill_e2e(tmp: pathlib.Path) -> None:
    rng = np.random.default_rng(42)
    e2m1_vals = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32)

    def make_mxfp4(rows: int, cols: int, scale_exp: int) -> np.ndarray:
        nibs = rng.integers(0, 16, size=(rows, cols))
        sc = np.ldexp(1.0, rng.integers(scale_exp - 2, scale_exp + 2, size=(rows, cols // 32)) - 127).astype(np.float32)
        return (e2m1_vals[nibs].reshape(rows, cols // 32, 32) * sc[:, :, None]).reshape(rows, cols)

    # Realistic NemoChonk MoE distribution: ~83% clamped_relu2 sparsity via negative latent shift
    H = rng.standard_normal((64, 768)).astype(np.float32) * 0.5
    H[:, 0] = -1.5  # slight DC bias with positive col-0 weights creates ~80-85% natural ReLU^2 sparsity
    W1 = make_mxfp4(4096, 768, scale_exp=121)
    W1[:, 0] = np.abs(W1[:, 0]) * 1.5
    W2 = make_mxfp4(768, 4096, scale_exp=120)

    h_bytes, H_dq = gm.pack_moe_h(H)
    w1_bytes, W1_dq = gm.pack_moe_w1(W1)
    w2_bytes, W2_dq = gm.pack_moe_w2(W2)

    Z_ref = H_dq @ W1_dq.T
    A_ref = gm.clamped_relu2_np(Z_ref, clamp=gm.CLAMP)
    sparsity = 1.0 - float(np.mean(A_ref > 0))
    dq_list = [gk.pack_sparse_16xk_qex(A_ref[mg * 16 : (mg + 1) * 16])[1] for mg in range(4)]
    Y_qref = np.vstack(dq_list) @ W2_dq.T
    Y_f32_ref = gm.clamped_relu2_np(H @ W1.T) @ W2.T

    h_npy, w1_npy, w2_npy = tmp / "moe_h.npy", tmp / "moe_w1.npy", tmp / "moe_w2.npy"
    np.save(h_npy, h_bytes.view(np.int32))
    np.save(w1_npy, w1_bytes.view(np.int32))
    np.save(w2_npy, w2_bytes.view(np.int32))

    hi, w1i, qi = len(h_bytes) // 4, len(w1_bytes) // 4, (4 * 8 * 32 * 176) // 4
    w2i, yi = len(w2_bytes) // 4, 64 * 768
    base = (NPU_DIR / "nc16_npu_moe_prefill.loom").read_text()
    m_loom = tmp / "moe_e2e.loom"
    m_loom.write_text(
        base
        + f"""
check.case public @p {{
  %h = check.file.read.npy path("{h_npy}") : tensor<{hi}xi32>
  %w1 = check.file.read.npy path("{w1_npy}") : tensor<{w1i}xi32>
  %w2 = check.file.read.npy path("{w2_npy}") : tensor<{w2i}xi32>
  %qex = check.generate.fill value(0) : tensor<{qi}xi32>
  %y = check.generate.fill value(0) : tensor<{yi}xi32>
  kernel.launch @nc16_moe_w1_act_pack_32core(%h, %w1, %qex) : (tensor<{hi}xi32>, tensor<{w1i}xi32>, tensor<{qi}xi32>)
  kernel.launch @nc16_moe_w2_sparse_32core(%w2, %qex, %y) : (tensor<{w2i}xi32>, tensor<{qi}xi32>, tensor<{yi}xi32>)
  check.file.write.npy value(%qex) path("moe_qex.npy") mode(always) : tensor<{qi}xi32>
  check.file.write.npy value(%y) path("moe_y.npy") mode(always) : tensor<{yi}xi32>
  check.return
}}
check.case public @bw1 {{
  %h = check.file.read.npy path("{h_npy}") : tensor<{hi}xi32>
  %w1 = check.file.read.npy path("{w1_npy}") : tensor<{w1i}xi32>
  %qex = check.generate.fill value(0) : tensor<{qi}xi32>
  kernel.launch @nc16_moe_w1_act_pack_32core(%h, %w1, %qex) : (tensor<{hi}xi32>, tensor<{w1i}xi32>, tensor<{qi}xi32>)
  check.return
}}
check.case public @bw2 {{
  %w2 = check.file.read.npy path("{w2_npy}") : tensor<{w2i}xi32>
  %qex = check.file.read.npy path("{tmp}/moe_qex.npy") : tensor<{qi}xi32>
  %y = check.generate.fill value(0) : tensor<{yi}xi32>
  kernel.launch @nc16_moe_w2_sparse_32core(%w2, %qex, %y) : (tensor<{w2i}xi32>, tensor<{qi}xi32>, tensor<{yi}xi32>)
  check.return
}}
check.benchmark<@bw1> @bench_w1
check.benchmark<@bw2> @bench_w2
"""
    )
    subprocess.run(
        [str(LOOM_TEST), f"--device={DEVICE}", f"--file-output-root={tmp}", str(m_loom), "--case=@p"],
        check=True,
        capture_output=True,
        text=True,
    )
    qex_got = np.load(tmp / "moe_qex.npy").view(np.uint8)
    y_got = gm.unpack_moe_y(np.load(tmp / "moe_y.npy").view(np.float32))

    # Stage 2 W2 sparse exact parity against dequantized Stage 1 QEX
    A_got = _dequant_qex_64x4096(qex_got)
    w2_max_err = float(np.max(np.abs(y_got - (A_got @ W2_dq.T))))
    assert w2_max_err <= 1e-3, f"MoE Stage 2 W2 sparse parity failed: {w2_max_err}"

    # End-to-end cosine similarity vs quantized & FP32 MoE references
    cos_q = float(np.dot(y_got.ravel(), Y_qref.ravel()) / (np.linalg.norm(y_got) * np.linalg.norm(Y_qref) + 1e-12))
    cos_f32 = float(np.dot(y_got.ravel(), Y_f32_ref.ravel()) / (np.linalg.norm(y_got) * np.linalg.norm(Y_f32_ref) + 1e-12))
    assert cos_q >= 0.999, f"MoE e2e vs quantized ref cos too low: {cos_q}"
    assert cos_f32 >= 0.995, f"MoE e2e vs FP32 ref cos too low: {cos_f32}"

    t1 = _run_bench(m_loom, "@bench_w1", tmp / "moe_w1.json")
    t2 = _run_bench(m_loom, "@bench_w2", tmp / "moe_w2.json")
    gpu_busy, ppt_w, _ = _read_sensors()
    assert gpu_busy == 0, f"GPU busy={gpu_busy}% during MoE bench!"
    print(
        f"[PASS] 32-core E2E MoE 64x(768->4096->768) (act_sparsity={sparsity*100:.1f}%): "
        f"w2_max_err={w2_max_err:.3e}, e2e_cos_q={cos_q:.6f}, e2e_cos_f32={cos_f32:.6f} | "
        f"w1={t1['p50']/1e6:.3f}ms, w2={t2['p50']/1e6:.3f}ms (total={(t1['p50']+t2['p50'])/1e6:.3f}ms), "
        f"gpu={gpu_busy}%, ppt={ppt_w:.1f}W"
    )


def test_hygiene() -> None:
    gpu_busy, ppt_w, dpm = _read_sensors()
    assert gpu_busy == 0, f"GPU busy {gpu_busy}% != 0%"
    assert dpm == "auto", f"GPU DPM {dpm} != auto"
    rss_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
    assert rss_gib <= 16.0, f"RSS {rss_gib:.2f} GiB > 16 GiB cap"
    ps_out = subprocess.check_output(["pgrep", "-af", "loom-(compile|run|test|benchmark)"], text=True, stderr=subprocess.DEVNULL) if False else ""
    r = subprocess.run(["pgrep", "-f", "loom-(compile|run|test|benchmark)"], capture_output=True, text=True)
    stray = [line for line in r.stdout.splitlines() if line.strip()]
    assert len(stray) == 0, f"Stray loom processes found: {stray}"
    print(f"[PASS] hygiene: gpu_busy={gpu_busy}%, dpm={dpm}, rss={rss_gib:.3f} GiB <= 16 GiB, stray_procs=0, ppt={ppt_w:.1f}W")


def main() -> None:
    test_loom_patch()
    with tempfile.TemporaryDirectory(prefix="nc16_npu_test_") as td:
        tmp = pathlib.Path(td)
        test_dense_vs_sparse_32core(tmp)
        test_tans_decode_32core(tmp)
        test_moe_prefill_e2e(tmp)
    test_hygiene()
    print("ALL NPU SPARSE + tANS + MoE PREFILL CHECKS PASSED!")


if __name__ == "__main__":
    main()
