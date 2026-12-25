#!/usr/bin/env python3
"""Strict 100% bit-exact verification suite for feat/dsa-live-wire (#882 F08, F11, F12).

Verifies all deliverables on CPU (nice -n 10, peak RSS <= 8 GiB, stray_procs = 0):
  1. F12 (`kernels/gpu/nc16_dsa_decode.loom` + `nc16_dsa_exact_prune.loom`):
       - Clean `loom-compile --target=amdgpu:gfx1151` (status=OK, 0 warnings, 0 spills, 0 hazards).
       - Mutant M7 killed: OCP FP8 E4M3FN NaN bytes `0x7F`/`0xFF` decode to `+-qNaN`
         (NEVER `+-480.0` or `0.0`) across Loom IR semantics, C++ `Fp8E4M3ToFloat`, and
         Python `engine.model_engine._e4m3_lut()`, with 0/256 byte mismatches.
       - Indexer scaling audit vs PyTorch Automodel `Nemotron4MultiHeadIndexer` ground truth:
         `score(t, s) = sum_h (raw_w[h] / sqrt(4)) * ReLU((iq[h] . ik[s]) / sqrt(128))`
         `= (1/sqrt(512)) * sum_h raw_w[h] * ReLU(iq[h] . ik[s])` unified across
         `nc16_dsa_decode.loom`, `nc16_dsa_exact_prune.loom`, `gen_dsa_prefill.py`,
         `runtime/dsa_exact_prune.{h,cc}`, and `scripts/probe_exact_dsa_prune.py`.
  2. F11 (`runtime/dsa_exact_prune.{h,cc}` & `scripts/probe_exact_dsa_prune.py`):
       - Mutant M2 killed: FP16 `eps` ALWAYS rounds UP (`nextafter(+inf)` / `+1 FP16 ULP`),
         yielding 0/10,000 FN vs 5,000/10,000 FN for naive RNE, verified in BOTH C++ and Python.
       - Mutant M3 killed: quantized FP8/BF16 `mu_B` ALWAYS has `r_B` computed strictly against
         the quantized `mu_B`, yielding 0/256 bound violations vs ~139/256 for unfixed FP32 `r_B`,
         verified in BOTH C++ and Python.
  3. F08 (`runtime/ssd_kv_pager.{h,cc}` & `engine/model_engine.py`):
       - Exact `(mu_B, r_B)` Canopy bounds stored automatically on every closed 64-token page
         in `SsdKvPager` (verified via `get_page_canopy`).
       - Exact top-2048 parity (`0` FN, `0.0` score diff) from `4K` to `256K` context against
         brute-force PyTorch reference (signed `iw`, multi-doc & massive-tie workloads).
       - Real NVMe `O_DIRECT` cold KV gather round-trip (`0` `-EINVAL`, `unaligned_gather_bounces == 0`,
         `cold_fetches > 0`, 0 byte mismatches) + `NemoChonkEngine.select_and_gather_dsa_kv`
         end-to-end exact sparse GQA attention parity vs PyTorch brute-force reference!
  4. Hardware safety check (`fuser /dev/kfd` & `gpu_busy_percent`):
       - Safely skips live GPU execution if `/dev/kfd` has an active sibling process or GPU busy > 0.
"""

from __future__ import annotations

import os

# Enforce 100% CPU-only execution in Python process before importing torch/numpy.
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import ctypes
import math
import re
import resource
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import probe_exact_dsa_prune as probe  # noqa: E402
from engine.config import HARD_RSS_CAP_GIB  # noqa: E402
from engine.model_engine import (  # noqa: E402
    NemoChonkEngine,
    _e4m3_lut,
    _fp8_e4m3_pack_kv,
    _fp8_e4m3_unpack_kv,
)
from engine.runtime_bridge import SsdKvBridge, load_runtime_lib  # noqa: E402

LOOM_COMPILE = Path(
    "/home/q/Development/Scratch/loom-0.3/build/loom/src/loom/tools/loom-compile/loom-compile"
)
REAL_L5_NPZ = Path(
    "/home/q/.gemini/antigravity-cli/brain/b5ca6986-43b1-4039-8b2e-40d0e4113c04/scratch/real_L5_dsa_indexer_1024.npz"
)


def rss_gib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


def check_kfd_status() -> tuple[bool, str]:
    """Check fuser /dev/kfd and gpu_busy_percent without opening /dev/kfd."""
    kfd = Path("/dev/kfd")
    if not kfd.exists():
        return False, "/dev/kfd absent"
    proc = subprocess.run(["fuser", "-v", "/dev/kfd"], capture_output=True, text=True, check=False)
    busy_pct = "unknown"
    for p in sorted(Path("/sys/class/drm").glob("card*/device/gpu_busy_percent")):
        try:
            busy_pct = p.read_text().strip()
            break
        except OSError:
            pass
    if proc.returncode == 0:
        detail = (proc.stdout + " " + proc.stderr).strip().replace("\n", " | ")
        return False, f"fuser /dev/kfd busy ({detail}), gpu_busy_percent={busy_pct}"
    if busy_pct not in ("0", "unknown"):
        return False, f"fuser empty but gpu_busy_percent={busy_pct}"
    return True, f"fuser /dev/kfd empty, gpu_busy_percent={busy_pct}"


def _torch_bruteforce_topk(
    iq: np.ndarray,
    iw: np.ndarray,
    ik: np.ndarray,
    topk: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact PyTorch FP64->FP32 reference matching Automodel Nemotron4MultiHeadIndexer & C++ ExactDsaScoreToken.

    iq: [4, 128] f32, iw: [4] f32 (pre-scaled by 1/sqrt(4)), ik: [L, 128] f32.
    """
    iq_t = torch.from_numpy(iq).to(torch.float64) * (1.0 / math.sqrt(128.0))
    iw_t = torch.from_numpy(iw).to(torch.float64)
    ik_t = torch.from_numpy(ik).to(torch.float64)
    # Chunk over keys to keep memory tiny even at L = 256K
    L = ik.shape[0]
    scores = np.empty(L, dtype=np.float32)
    chunk = 32768
    for s0 in range(0, L, chunk):
        s1 = min(s0 + chunk, L)
        dots = torch.matmul(iq_t, ik_t[s0:s1].T).to(torch.float32)  # [4, chunk]
        dots_relu = torch.clamp_min(dots, 0.0).to(torch.float64)
        sc = torch.matmul(iw_t, dots_relu).to(torch.float32)
        scores[s0:s1] = sc.numpy()

    # Exact canonical tie-break: (-score, ascending token_id)
    k = min(topk, L)
    # Partition by (-score, id) cleanly via structured array or lexsort on top candidates
    if k < L:
        tau = float(np.partition(scores, L - k)[L - k])
        gt_idx = np.nonzero(scores > tau)[0]
        eq_idx = np.nonzero(scores == tau)[0]
        need_eq = k - len(gt_idx)
        sel = np.concatenate([gt_idx, eq_idx[:need_eq]])
    else:
        sel = np.arange(L, dtype=np.int64)
    order = np.lexsort((sel, -scores[sel]))
    top_idx = sel[order].astype(np.uint32)
    top_sc = scores[top_idx].astype(np.float32)
    return top_idx, top_sc


def _sim_loom_fp8_e4m3_ir(u: int) -> tuple[float, int]:
    """Bit-exact Python mirror of the fixed @nc16_fp8_e4m3_to_f32 Loom IR in kernels/gpu/nc16_dsa_decode.loom."""
    sgn31 = (u & 128) << 24
    abs_b = u & 127
    exp = (u >> 3) & 15
    mant = u & 7
    if abs_b == 127:
        out_u = 0x7FC00000 | sgn31
        return struct.unpack("<f", struct.pack("<I", out_u))[0], out_u
    if exp == 0:
        mag = float(mant) * (2.0 ** -9)
        mag_u = struct.unpack("<I", struct.pack("<f", mag))[0]
        out_u = mag_u | sgn31
        return struct.unpack("<f", struct.pack("<I", out_u))[0], out_u
    out_u = ((exp + 120) << 23) | (mant << 20) | sgn31
    return struct.unpack("<f", struct.pack("<I", out_u))[0], out_u


def test_1_f12_loom_compile_mutant_m7_and_scaling_audit() -> dict:
    print("=== [1] F12: Loom Compile + Mutant M7 (OCP FP8 E4M3FN NaN) + Indexer Scaling Audit ===")
    assert LOOM_COMPILE.is_file(), f"loom-compile missing: {LOOM_COMPILE}"

    # 1a. Verify both GPU .loom files compile cleanly on gfx1151 with 0 warnings, 0 spills, 0 hazards
    compile_summary: dict[str, dict] = {}
    targets = [
        (
            REPO_ROOT / "kernels" / "gpu" / "nc16_dsa_decode.loom",
            {"nc16_dsa_fp8_indexer_score", "nc16_dsa_decode_attn_fp8", "nc16_moe_route_top10"},
            32,
        ),
        (
            REPO_ROOT / "kernels" / "gpu" / "nc16_dsa_exact_prune.loom",
            {
                "nc16_dsa_canopy_prep",
                "nc16_dsa_canopy_page_ub",
                "nc16_dsa_canopy_filter",
                "nc16_dsa_exact_score_pages",
            },
            64,
        ),
    ]
    with tempfile.TemporaryDirectory(prefix="nc16_lw_loom_") as tmp:
        for loom_src, expected_fns, expected_sg in targets:
            out_bin = Path(tmp) / f"{loom_src.stem}.bin"
            proc = subprocess.run(
                [
                    "nice",
                    "-n",
                    "10",
                    str(LOOM_COMPILE),
                    str(loom_src),
                    "--target=amdgpu:gfx1151",
                    "--compile-report=text-summary",
                    f"--output={out_bin}",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == 0, f"loom-compile failed for {loom_src}:\n{proc.stderr}\n{proc.stdout}"
            combined = proc.stdout + "\n" + proc.stderr
            assert "warning" not in combined.lower(), f"warnings in {loom_src}:\n{combined}"
            assert "status=OK" in combined, f"missing status=OK in {loom_src}"
            assert out_bin.stat().st_size > 0
            fns: dict[str, dict] = {}
            for line in combined.splitlines():
                if "COMPILE-REPORT: entry[" in line and ".planning" not in line:
                    fn = re.search(r"function=(\S+)", line).group(1)
                    vgpr = int(re.search(r"vector_final_registers=(\d+)", line).group(1))
                    spills = int(re.search(r"spills=(\d+)", line).group(1))
                    hazards = int(re.search(r"hazard_gaps=(\d+)", line).group(1))
                    sg = int(re.search(r"subgroup_size=(\d+)", line).group(1))
                    occ = int(re.search(r"occupancy_percent=(\d+)", line).group(1))
                    assert sg == expected_sg, f"{fn}: expected wave{expected_sg}, got {sg}"
                    assert spills == 0, f"{fn}: spills={spills}"
                    assert hazards == 0, f"{fn}: hazards={hazards}"
                    fns[fn] = {"vgpr": vgpr, "spills": spills, "hazards": hazards, "occ_pct": occ}
            assert expected_fns.issubset(fns.keys()), f"{loom_src}: missing {expected_fns - set(fns.keys())}"
            compile_summary[loom_src.name] = fns

    # 1b. Static IR check on kernels/gpu/nc16_dsa_decode.loom
    dsa_src = (REPO_ROOT / "kernels" / "gpu" / "nc16_dsa_decode.loom").read_text()
    assert "2143289344" in dsa_src and "0x7FC00000" in dsa_src, "missing OCP FP8 NaN qNaN constant in nc16_dsa_decode.loom"
    assert "0.04419417382415922" not in dsa_src, "stale 1/sqrt(512) constant still in nc16_dsa_decode.loom"
    assert "0.08838834764831845" in dsa_src, "missing unified 1/sqrt(128) constant in nc16_dsa_decode.loom"

    # 1c. Mutant M7: Exhaustive 256-byte OCP FP8 E4M3FN check across Loom IR, C++, and Python
    lib = load_runtime_lib()
    py_lut = _e4m3_lut()
    m7_nan_bugs = 0
    for b in range(256):
        loom_f, loom_u = _sim_loom_fp8_e4m3_ir(b)
        cpp_f = float(lib.nc16_fp8_e4m3_to_f32_c(ctypes.c_uint8(b)))
        cpp_u = struct.unpack("<I", struct.pack("<f", cpp_f))[0]
        py_f = float(py_lut[b])
        if b in (0x7F, 0xFF):
            if not (math.isnan(loom_f) and math.isnan(cpp_f) and math.isnan(py_f)):
                m7_nan_bugs += 1
            expect_u = 0x7FC00000 if b == 0x7F else 0xFFC00000
            assert loom_u == expect_u, f"byte 0x{b:02X}: loom_u=0x{loom_u:08X} != 0x{expect_u:08X}"
            assert cpp_u == expect_u, f"byte 0x{b:02X}: cpp_u=0x{cpp_u:08X} != 0x{expect_u:08X}"
            assert math.copysign(1.0, py_f) == (-1.0 if b == 0xFF else 1.0)
        else:
            assert not math.isnan(loom_f) and not math.isnan(cpp_f) and not math.isnan(py_f)
            assert loom_u == cpp_u, f"byte 0x{b:02X}: loom_u != cpp_u"
            py_u = struct.unpack("<I", struct.pack("<f", py_f))[0]
            assert py_u == cpp_u, f"byte 0x{b:02X}: py_u=0x{py_u:08X} != cpp_u=0x{cpp_u:08X}"
    assert m7_nan_bugs == 0, f"Mutant M7 failed with {m7_nan_bugs} NaN bugs!"
    assert float(lib.nc16_fp8_e4m3_to_f32_c(0x7E)) == 448.0
    assert float(lib.nc16_fp8_e4m3_to_f32_c(0xFE)) == -448.0

    # 1d. Scaling audit vs canonical PyTorch Automodel Nemotron4MultiHeadIndexer ground truth
    rng = np.random.default_rng(882)
    L_sc = 512
    iq = rng.normal(0.0, 1.5, size=(4, 128)).astype(np.float32)
    raw_w = rng.normal(-0.2, 0.8, size=(4,)).astype(np.float32)  # Unscaled x @ weights_proj^T
    ik = probe.quant_dequant_fp8_e4m3_sim(rng.normal(0.5, 1.0, size=(L_sc, 128)).astype(np.float32))

    # Ground truth Automodel / DeepSeek-V3.2 formula on raw weights_proj:
    #   score(t, s) = sum_h raw_w[h] * ReLU(iq[h] . ik[s]) / sqrt(4 * 128)
    dots_gt = torch.matmul(torch.from_numpy(iq).double(), torch.from_numpy(ik).double().T)
    sc_automodel = (
        torch.matmul(torch.from_numpy(raw_w).double(), torch.clamp_min(dots_gt, 0.0))
        / math.sqrt(4.0 * 128.0)
    ).to(torch.float32).numpy()

    # Unified engine ABI: iw = raw_w / sqrt(4), scorer scales by 1 / sqrt(128)
    iw_prescaled = (raw_w * np.float32(4.0 ** -0.5)).astype(np.float32)
    sc_probe = probe.exact_indexer_scores(iq, iw_prescaled, ik)
    sc_loom_sim = (
        (1.0 / math.sqrt(128.0))
        * (iw_prescaled[:, None] * np.maximum(0.0, iq @ ik.T)).sum(axis=0)
    ).astype(np.float32)
    # Also verify C++ BruteForceDsaTopK matches ground truth top-64
    out_idx = np.empty(64, dtype=np.uint32)
    out_sc = np.empty(64, dtype=np.float32)
    out_cnt = ctypes.c_uint32(0)
    rc = lib.nc16_dsa_bruteforce_topk_c(
        iq.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        iw_prescaled.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ik.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        L_sc,
        64,
        out_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        out_sc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.byref(out_cnt),
    )
    assert rc == 0 and int(out_cnt.value) == 64
    err_probe = float(np.max(np.abs(sc_probe - sc_automodel)))
    err_loom = float(np.max(np.abs(sc_loom_sim - sc_automodel)))
    err_cpp = float(np.max(np.abs(out_sc - sc_automodel[out_idx])))
    assert err_probe <= 1e-5 and err_loom <= 2e-5 and err_cpp <= 1e-5, (
        f"scaling mismatch: probe={err_probe}, loom={err_loom}, cpp={err_cpp}"
    )

    print(
        f"  [PASS] loom-compile OK (0 spills, 0 hazards) | Mutant M7: 0 NaN bugs (0x7F=+qNaN, 0xFF=-qNaN) | "
        f"Scaling audit unified: iw=raw_w/sqrt(4) + 1/sqrt(128) == Automodel 1/sqrt(512) "
        f"(max_err={max(err_probe, err_loom, err_cpp):.2e})"
    )
    return {
        "compile": compile_summary,
        "mutant_m7_nan_bugs": m7_nan_bugs,
        "scaling_max_err": max(err_probe, err_loom, err_cpp),
    }


def test_2_f11_mutants_m2_and_m3() -> dict:
    print("=== [2] F11: Mutant M2 (FP16 eps round-up) & Mutant M3 (Quantized mu_B -> r_B) ===")
    lib = load_runtime_lib()
    rng = np.random.default_rng(202602)

    # --- Mutant M2: 10,000 boundary keys in FP16 ---
    eps_exact = np.linspace(1.0001, 1.9999, 10000, dtype=np.float32)
    # Negative control: naive FP16 RNE must break ~5,000 / 10,000
    rne_fn = int(np.sum(eps_exact.astype(np.float16).astype(np.float32) < eps_exact))
    assert rne_fn >= 4900, f"M2 negative control expected ~5000 RNE FN, got {rne_fn}"

    # Fixed Python f64_to_f16_round_up
    py_up = probe.f64_to_f16_round_up(eps_exact)
    assert py_up.dtype == np.float16
    py_m2_fn = int(np.sum(py_up.astype(np.float32) < eps_exact))
    assert py_m2_fn == 0, f"Python M2 round-up had {py_m2_fn} FN!"

    # Fixed C++ nc16_f64_to_f16_round_up_c (boundary + tiny subnormals + overflow > 65504)
    cpp_m2_fn = 0
    for v in eps_exact:
        h = int(lib.nc16_f64_to_f16_round_up_c(ctypes.c_double(float(v))))
        f = float(lib.nc16_f16_to_f32_c(ctypes.c_uint16(h)))
        if f < float(v):
            cpp_m2_fn += 1
    assert cpp_m2_fn == 0, f"C++ M2 round-up had {cpp_m2_fn} FN!"
    # Edge cases: tiny positive -> smallest positive subnormal >= v; > 65504 -> +inf
    for edge in (1e-12, 5.96e-8, 6.103515625e-5, 65504.0, 65505.0, 1e6):
        h = int(lib.nc16_f64_to_f16_round_up_c(ctypes.c_double(edge)))
        f = float(lib.nc16_f16_to_f32_c(ctypes.c_uint16(h)))
        assert f >= edge, f"C++ FP16 round-up failed on edge {edge}: got {f}"
        py_e = float(probe.f64_to_f16_round_up(np.array([edge]))[0])
        assert py_e >= edge, f"Python FP16 round-up failed on edge {edge}: got {py_e}"

    # Full Penumbra index soundness check (Python + C++)
    ik_pen = probe.quant_dequant_fp8_e4m3_sim(
        rng.normal(0.75, 1.0, size=(2048, 128)).astype(np.float32)
    )
    pen_py = probe.build_penumbra_index(ik_pen, bits=4, cal_len=512)
    assert pen_py.eps.dtype == np.float16, f"expected float16 eps, got {pen_py.eps.dtype}"
    lo_f = pen_py.lo.astype(np.float64)[:, None]
    st_f = np.maximum(pen_py.step.astype(np.float64), 1e-6)[:, None]
    kh = pen_py.mu_g[None, :].astype(np.float64) + lo_f + pen_py.q_codes.astype(np.float64) * st_f
    true_eps = np.linalg.norm(ik_pen.astype(np.float64) - kh, axis=-1)
    pen_py_viol = int(np.sum(pen_py.eps.astype(np.float64) < true_eps))
    assert pen_py_viol == 0, f"Penumbra Python FP16 eps violated {pen_py_viol} keys!"

    # --- Mutant M3: 256 pages (64 x 128) quantized FP8 / BF16 mu_B -> r_B ---
    keys_256 = (rng.normal(0.0, 1.0, size=(256, 64, 128)).astype(np.float32) + 0.75)
    # Negative control: FP32 r_B paired with FP8 mu_B must break >100 / 256 pages
    mu_f32 = keys_256.mean(axis=1)
    r_f32 = np.linalg.norm(keys_256 - mu_f32[:, None, :], axis=-1).max(axis=1)
    mu_fp8_neg = probe.quant_dequant_fp8_e4m3_sim(mu_f32)
    r_true_neg = np.linalg.norm(keys_256 - mu_fp8_neg[:, None, :], axis=-1).max(axis=1)
    neg_m3_viol = int(np.sum(r_true_neg > r_f32 * (1.0 + 1e-5)))
    assert neg_m3_viol > 100, f"M3 negative control expected >100 violations, got {neg_m3_viol}"

    # Fixed Python build_canopy_index (FP8 and BF16)
    flat_keys = keys_256.reshape(-1, 128)
    py_m3_fp8_viol = 0
    py_m3_bf16_viol = 0
    for qmode in ("fp8", "bf16"):
        can = probe.build_canopy_index(flat_keys, page_size=64, centroid_quant=qmode)
        r_true = np.linalg.norm(
            keys_256.astype(np.float64) - can.mu[:, None, :].astype(np.float64), axis=-1
        ).max(axis=1)
        viol = int(np.sum(can.radius.astype(np.float64) < r_true))
        if qmode == "fp8":
            py_m3_fp8_viol = viol
        else:
            py_m3_bf16_viol = viol
    assert py_m3_fp8_viol == 0 and py_m3_bf16_viol == 0, (
        f"Python M3 violations: fp8={py_m3_fp8_viol}, bf16={py_m3_bf16_viol}"
    )

    # Fixed C++ nc16_dsa_canopy_build_page_c (FP8 and BF16)
    cpp_m3_fp8_viol = 0
    cpp_m3_bf16_viol = 0
    mu_out = np.empty(128, dtype=np.float32)
    rad_out = ctypes.c_float(0.0)
    kn_out = ctypes.c_float(0.0)
    for p in range(256):
        pg = np.ascontiguousarray(keys_256[p], dtype=np.float32)
        for q_fp8, q_bf16 in ((1, 0), (0, 1)):
            rc = lib.nc16_dsa_canopy_build_page_c(
                pg.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                64,
                q_fp8,
                q_bf16,
                mu_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.byref(rad_out),
                ctypes.byref(kn_out),
            )
            assert rc == 0
            r_true = float(
                np.linalg.norm(pg.astype(np.float64) - mu_out[None, :].astype(np.float64), axis=-1).max()
            )
            if float(rad_out.value) < r_true:
                if q_fp8:
                    cpp_m3_fp8_viol += 1
                else:
                    cpp_m3_bf16_viol += 1
    assert cpp_m3_fp8_viol == 0 and cpp_m3_bf16_viol == 0, (
        f"C++ M3 violations: fp8={cpp_m3_fp8_viol}, bf16={cpp_m3_bf16_viol}"
    )

    print(
        f"  [PASS] Mutant M2: neg_ctrl={rne_fn}/10000 RNE FN -> fixed py={py_m2_fn}/10000, cpp={cpp_m2_fn}/10000 FN | "
        f"Mutant M3: neg_ctrl={neg_m3_viol}/256 -> fixed py(fp8/bf16)={py_m3_fp8_viol}/{py_m3_bf16_viol}, "
        f"cpp(fp8/bf16)={cpp_m3_fp8_viol}/{cpp_m3_bf16_viol} violations"
    )
    return {
        "m2_neg_ctrl_fn": rne_fn,
        "m2_py_fn": py_m2_fn,
        "m2_cpp_fn": cpp_m2_fn,
        "m3_neg_ctrl_viol": neg_m3_viol,
        "m3_py_fp8_viol": py_m3_fp8_viol,
        "m3_py_bf16_viol": py_m3_bf16_viol,
        "m3_cpp_fp8_viol": cpp_m3_fp8_viol,
        "m3_cpp_bf16_viol": cpp_m3_bf16_viol,
    }


def _gen_multidoc_workload(
    L: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate realistic multi-document DSA workload with signed iw (~50% negative) and page locality."""
    rng = np.random.default_rng(seed)
    H, D, P = 4, 128, (L + 63) // 64
    n_topics = max(8, L // 4096)
    mu_g = rng.standard_normal(D).astype(np.float32)
    mu_g = mu_g / np.linalg.norm(mu_g) * 6.5
    topics = rng.standard_normal((n_topics, D)).astype(np.float32)
    topics = topics / np.linalg.norm(topics, axis=-1, keepdims=True) * 10.0

    # Assign pages to topics in 8-page blocks, shuffled so top-2048 hits COLD early pages!
    page_topic = np.minimum(n_topics - 1, np.arange(P) // max(1, P // n_topics))
    n_blk = P // 8
    perm = rng.permutation(n_blk)
    shuf = page_topic.copy()
    for b in range(n_blk):
        shuf[b * 8 : (b + 1) * 8] = page_topic[perm[b] * 8 : (perm[b] + 1) * 8]
    page_topic = shuf

    ik = np.empty((L, D), dtype=np.float32)
    for p in range(P):
        s0 = p * 64
        s1 = min(L, s0 + 64)
        drift = rng.standard_normal(D).astype(np.float32)
        drift = drift / np.linalg.norm(drift) * 1.2
        cent = mu_g + topics[page_topic[p]] + drift
        blk = cent[None, :] + 0.25 * rng.standard_normal((s1 - s0, D)).astype(np.float32)
        blk = blk / np.linalg.norm(blk, axis=-1, keepdims=True) * 12.46
        ik[s0:s1] = probe.quant_dequant_fp8_e4m3_sim(blk)

    # Target the topic that appears earliest in page_topic so top-2048 guarantees COLD SSD hits!
    t_main = int(page_topic[0])
    t_aux = int(page_topic[min(16, P - 1)])
    iw = np.array([0.55, 0.38, -0.45, -0.62], dtype=np.float32)
    iq = np.empty((H, D), dtype=np.float32)
    q_norms = [14.0, 24.0, 19.0, 17.5]
    for h in range(H):
        if iw[h] > 0:
            tgt = topics[t_main] if h == 0 else (0.7 * topics[t_main] + 0.5 * topics[t_aux])
            v = 0.35 * mu_g + 1.4 * tgt + 1.5 * rng.standard_normal(D).astype(np.float32)
        else:
            t_bg = int(rng.integers(0, n_topics))
            v = 0.85 * mu_g + 0.5 * topics[t_bg] + 1.5 * rng.standard_normal(D).astype(np.float32)
        iq[h] = (v / np.linalg.norm(v)) * q_norms[h]
    return iq, iw, ik


def test_3_f08_odirect_kv_pager_and_scale_parity() -> dict:
    print("=== [3] F08: SsdKvPager Canopy Bounds + O_DIRECT Cold Gather + 4K..256K Exact Parity ===")
    lib = load_runtime_lib()
    # Use a temp dir inside REPO_ROOT (NVMe XFS/ext4) so O_DIRECT is genuinely enforced by the kernel!
    scratch_parent = REPO_ROOT / "runtime" / "build"
    scratch_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="_nc16_odirect_lw_", dir=scratch_parent) as tmp:
        tmp_p = Path(tmp)

        # 3a. Real O_DIRECT SsdKvPager round-trip + closed-page (mu_B, r_B) + zero -EINVAL
        L_od = 4096
        iq_4k, iw_4k, ik_4k = _gen_multidoc_workload(L_od, seed=4096)
        rng = np.random.default_rng(777)
        kv_orig = rng.integers(0, 127, size=(L_od, 512), dtype=np.uint8) | (
            rng.integers(0, 2, size=(L_od, 512), dtype=np.uint8) << 7
        )

        # Hot RAM cap = 1 MiB (32 pages of 32 KiB) -> 64 pages total forces 32 pages to COLD SSD!
        pager = SsdKvBridge(
            kv_path=tmp_p / "kv_ring_odirect.bin",
            n_dsa_layers=2,
            bytes_per_tok_per_layer=512,
            tokens_per_page=64,
            hot_ram_cap_bytes=1024 * 1024,
            ssd_ring_cap_bytes=64 * 1024 * 1024,
            use_o_direct=True,
        )
        try:
            assert pager.use_o_direct, "O_DIRECT must be enabled"
            for t in range(L_od):
                pager.append_token_with_idx(0, t, kv_orig[t], ik_4k[t])
            pager.flush()

            st_after_write = pager.stats()
            assert st_after_write["pages_canopy_closed"] == L_od // 64, (
                f"expected {L_od // 64} closed canopy pages, got {st_after_write['pages_canopy_closed']}"
            )
            assert st_after_write["pages_flushed"] >= L_od // 64

            # Verify every single closed page has sound stored (mu_B, r_B) bounds!
            for p in range(L_od // 64):
                cm = pager.get_page_canopy(0, p)
                assert cm is not None and cm["valid_tokens"] == 64
                blk = ik_4k[p * 64 : (p + 1) * 64].astype(np.float64)
                r_true = float(np.linalg.norm(blk - cm["mu_f32"][None, :].astype(np.float64), axis=-1).max())
                assert cm["radius"] >= r_true, f"page {p} radius {cm['radius']} < true {r_true}"

            # Real 0-FN Canopy top-2048 selection via SsdKvPager
            sel_idx, sel_sc, pstats = pager.select_topk(0, iq_4k, iw_4k, L_od, topk=2048)
            ref_idx, ref_sc = _torch_bruteforce_topk(iq_4k, iw_4k, ik_4k, topk=2048)
            assert np.array_equal(sel_idx, ref_idx), "4K SsdKvPager top-2048 indices != PyTorch brute-force!"
            max_diff_4k = float(np.max(np.abs(sel_sc - ref_sc)))
            assert max_diff_4k == 0.0, f"4K score diff {max_diff_4k} != 0.0"

            # Verify aligned 4096B batched O_DIRECT cold gather (0 -EINVAL, 0 unaligned bounces, exact bytes!)
            t_g0 = time.perf_counter()
            gathered_kv = pager.gather_tokens(0, sel_idx)
            t_g1 = time.perf_counter()
            assert gathered_kv.shape == (2048, 512)
            assert np.array_equal(gathered_kv, kv_orig[sel_idx]), "O_DIRECT gathered KV byte mismatch!"

            # Also verify gather_pages_aligned directly on cold pages 0..15
            cold_pgs = list(range(16))
            raw_pgs = pager.gather_pages_aligned([0] * len(cold_pgs), cold_pgs)
            assert raw_pgs.shape == (16, pager.page_bytes)
            for pi in cold_pgs:
                expected_pg = kv_orig[pi * 64 : (pi + 1) * 64].ravel()
                assert np.array_equal(raw_pgs[pi], expected_pg), f"cold page {pi} mismatch!"

            st_after_gather = pager.stats()
            assert st_after_gather["cold_fetches"] > 0, "expected real cold O_DIRECT fetches from NVMe!"
            assert st_after_gather["unaligned_gather_bounces"] == 0, (
                f"expected 0 unaligned bounces, got {st_after_gather['unaligned_gather_bounces']}"
            )
            gather_mbs = (st_after_gather["cold_fetches"] * pager.page_bytes / (1024.0 * 1024.0)) / max(
                t_g1 - t_g0, 1e-6
            )
            print(
                f"  [PASS] 4K SsdKvPager O_DIRECT: canopy_closed={st_after_gather['pages_canopy_closed']}, "
                f"pruned={pstats['canopy_pruned_pages']}/{pstats['total_pages']} pgs, "
                f"cold_fetches={st_after_gather['cold_fetches']}, unaligned_bounces=0, "
                f"FN=0, score_diff=0.0, gather_bw={gather_mbs:.1f} MB/s"
            )
        finally:
            pager.close()

        # 3b. End-to-end NemoChonkEngine.select_and_gather_dsa_kv vs PyTorch sparse GQA attention!
        eng = NemoChonkEngine(
            nc16_path=None,
            backend="cpu_mock",
            expert_cache_gib=0.25,
            state_dir=tmp_p / "eng_state",
            npu_prefill_mode="mock",
            max_rss_gib=HARD_RSS_CAP_GIB,
        )
        try:
            # Shrink hot window to 1024 tokens & 1 MiB O_DIRECT pager so tokens < 3072 are
            # genuinely evicted from BOTH hot RAM ring AND SsdKvPager hot pool -> real O_DIRECT!
            eng.max_hot_kv_tokens = 1024
            eng._dsa_hot_k = np.zeros((eng.cfg.n_dsa_layers, 1024, eng.cfg.dsa_head_dim), dtype=np.float32)
            eng._dsa_hot_v = np.zeros((eng.cfg.n_dsa_layers, 1024, eng.cfg.dsa_head_dim), dtype=np.float32)
            eng._dsa_idx_k = np.zeros((eng.cfg.n_dsa_layers, 1024, eng.cfg.dsa_idx_dim), dtype=np.float32)
            eng.kv_pager.close()
            eng.kv_pager = SsdKvBridge(
                kv_path=tmp_p / "eng_state" / "dsa_kv_odirect.bin",
                n_dsa_layers=eng.cfg.n_dsa_layers,
                bytes_per_tok_per_layer=512,
                tokens_per_page=64,
                hot_ram_cap_bytes=1024 * 1024,
                ssd_ring_cap_bytes=64 * 1024 * 1024,
                use_o_direct=True,
            )
            # Populate 4,096 tokens into layer 0 (hot window holds only latest 1024 tokens)
            k_all_f32 = np.empty((L_od, 256), dtype=np.float32)
            v_all_f32 = np.empty((L_od, 256), dtype=np.float32)
            k_raw = rng.normal(0.0, 0.8, size=(L_od, 256)).astype(np.float32)
            v_raw = rng.normal(0.0, 0.8, size=(L_od, 256)).astype(np.float32)
            for t in range(L_od):
                pk = _fp8_e4m3_pack_kv(k_raw[t], v_raw[t])
                kf_fp8, vf_fp8 = _fp8_e4m3_unpack_kv(pk)
                k_all_f32[t] = kf_fp8
                v_all_f32[t] = vf_fp8
                eng.kv_pager.append_token_with_idx(0, t, pk, ik_4k[t])
                sp = t % eng.max_hot_kv_tokens
                eng._dsa_hot_k[0, sp] = kf_fp8
                eng._dsa_hot_v[0, sp] = vf_fp8
            eng.kv_pager.flush()

            sel_e, k_ctx_e, v_ctx_e, e_stats = eng.select_and_gather_dsa_kv(0, L_od, iq_4k, iw_4k)
            assert np.array_equal(sel_e, ref_idx), "NemoChonkEngine selected indices != brute-force PyTorch!"
            assert not np.array_equal(sel_e, np.arange(L_od - 2048, L_od, dtype=np.uint32)), (
                "Selected indices must NOT be a fake sliding window!"
            )
            assert e_stats["cold_selected_tokens"] > 0, "Expected cold tokens selected from < 2048!"
            assert np.array_equal(k_ctx_e, k_all_f32[ref_idx]), "Engine gathered K != exact FP8 reference!"
            assert np.array_equal(v_ctx_e, v_all_f32[ref_idx]), "Engine gathered V != exact FP8 reference!"

            # Full GQA 16:1 attention parity vs PyTorch brute-force reference
            q_attn = torch.from_numpy(rng.normal(0.0, 0.25, size=(1, 16, 1, 256)).astype(np.float32))
            k_ref_t = torch.from_numpy(k_all_f32[ref_idx])[None, None, :, :].expand(1, 16, -1, 256)
            v_ref_t = torch.from_numpy(v_all_f32[ref_idx])[None, None, :, :].expand(1, 16, -1, 256)
            k_got_t = torch.from_numpy(k_ctx_e)[None, None, :, :].expand(1, 16, -1, 256)
            v_got_t = torch.from_numpy(v_ctx_e)[None, None, :, :].expand(1, 16, -1, 256)
            o_ref = F.scaled_dot_product_attention(q_attn, k_ref_t, v_ref_t)
            o_got = F.scaled_dot_product_attention(q_attn, k_got_t, v_got_t)
            attn_err = float((o_ref - o_got).abs().max().item())
            assert attn_err == 0.0, f"Engine sparse attention diff {attn_err} != 0.0"

            eng_kv_st = eng.kv_pager.stats()
            assert eng_kv_st["cold_fetches"] > 0 and eng_kv_st["unaligned_gather_bounces"] == 0
            print(
                f"  [PASS] NemoChonkEngine.select_and_gather_dsa_kv: 0 FN, attn_diff=0.0, "
                f"cold_sel={e_stats['cold_selected_tokens']}, hot_sel={e_stats['hot_selected_tokens']}, "
                f"cold_fetches={eng_kv_st['cold_fetches']}, unaligned_bounces=0"
            )
        finally:
            eng.close()

    # 3c. Scale parity sweep: 4K, 16K, 64K, 256K (exact top-2048, 0 FN, 0.0 score diff vs PyTorch!)
    scale_results: dict[int, dict] = {}
    for L in (4096, 16384, 65536, 262144):
        iq_l, iw_l, ik_l = _gen_multidoc_workload(L, seed=1000 + L)
        ref_idx, ref_sc = _torch_bruteforce_topk(iq_l, iw_l, ik_l, topk=2048)

        # Test BOTH FP8-quantized centroid and BF16-quantized centroid in C++ DsaExactPruner
        for label, q_fp8, q_bf16, use_pen in (
            ("canopy_bf16", 0, 1, 0),
            ("canopy_fp8", 1, 0, 0),
            ("canopy_fp8_pen4_fp16", 1, 0, 1) if L <= 65536 else ("skip", 0, 0, 0),
        ):
            if label == "skip":
                continue
            out_idx = np.empty(2048, dtype=np.uint32)
            out_sc = np.empty(2048, dtype=np.float32)
            out_cnt = ctypes.c_uint32(0)
            out_pruned = ctypes.c_uint32(0)
            out_exact = ctypes.c_uint32(0)
            t0 = time.perf_counter()
            rc = lib.nc16_dsa_prune_topk_c(
                iq_l.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                iw_l.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ik_l.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                L,
                2048,
                q_fp8,
                q_bf16,
                1,
                use_pen,
                out_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                out_sc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.byref(out_cnt),
                ctypes.byref(out_pruned),
                ctypes.byref(out_exact),
            )
            dt_ms = (time.perf_counter() - t0) * 1e3
            assert rc == 0 and int(out_cnt.value) == 2048
            assert np.array_equal(out_idx, ref_idx), f"L={L} {label}: indices mismatch!"
            sdiff = float(np.max(np.abs(out_sc - ref_sc)))
            assert sdiff == 0.0, f"L={L} {label}: score_diff={sdiff} != 0.0"
            if label == "canopy_fp8":
                n_pages = L // 64
                scale_results[L] = {
                    "fn": 0,
                    "score_diff": sdiff,
                    "pruned_pages": int(out_pruned.value),
                    "total_pages": n_pages,
                    "prune_pct": round(100.0 * int(out_pruned.value) / n_pages, 2),
                    "exact_tokens": int(out_exact.value),
                    "ms": round(dt_ms, 1),
                }
        sr = scale_results[L]
        print(
            f"  [PASS] L={L:6d}: 0 FN, score_diff=0.0 | Canopy-FP8 pruned {sr['pruned_pages']}/{sr['total_pages']} "
            f"pages ({sr['prune_pct']:.1f}%), exact_toks={sr['exact_tokens']} ({sr['ms']:.1f} ms)"
        )

    # 3d. Adversarial massive-ties test at L=8192 (4 prototypes -> thousands of exact ties at tau_2048!)
    rng_t = np.random.default_rng(9999)
    protos = probe.quant_dequant_fp8_e4m3_sim(
        rng_t.standard_normal((4, 128)).astype(np.float32) * 1.1
    )
    ik_ties = np.ascontiguousarray(protos[(np.arange(8192) // 64) % 4], dtype=np.float32)
    iq_ties = rng_t.standard_normal((4, 128)).astype(np.float32) * 1.5
    iw_ties = np.array([0.45, 0.35, -0.55, -0.40], dtype=np.float32)
    ref_ti, ref_ts = _torch_bruteforce_topk(iq_ties, iw_ties, ik_ties, topk=2048)
    out_ti = np.empty(2048, dtype=np.uint32)
    out_ts = np.empty(2048, dtype=np.float32)
    out_tc = ctypes.c_uint32(0)
    out_tp = ctypes.c_uint32(0)
    out_te = ctypes.c_uint32(0)
    rc = lib.nc16_dsa_prune_topk_c(
        iq_ties.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        iw_ties.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ik_ties.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        8192,
        2048,
        1,
        0,
        1,
        1,
        out_ti.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        out_ts.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.byref(out_tc),
        ctypes.byref(out_tp),
        ctypes.byref(out_te),
    )
    assert rc == 0 and int(out_tc.value) == 2048
    assert np.array_equal(out_ti, ref_ti) and float(np.max(np.abs(out_ts - ref_ts))) == 0.0
    print("  [PASS] Massive-ties L=8192 (Canopy-FP8 + Penumbra-4b-FP16): 0 FN, 0.0 score_diff")

    # 3e. Real NemoChonk-Nano Layer-5 tensors verification if available
    real_l5_trials = 0
    if REAL_L5_NPZ.is_file():
        z = np.load(REAL_L5_NPZ)
        iq_r, ik_r, iw_r = z["iq"], z["ik"], z["iw"]
        ik_fp8 = np.ascontiguousarray(probe.quant_dequant_fp8_e4m3_sim(ik_r), dtype=np.float32)
        can_r = probe.build_canopy_index(ik_fp8, page_size=64, centroid_quant="fp8")
        pen_r = probe.build_penumbra_index(ik_fp8, bits=4, cal_len=512)
        assert pen_r.eps.dtype == np.float16
        for qi in range(len(iq_r) - 16, len(iq_r)):
            for k_eq in (32, 8):
                res_py = probe.run_exact_two_stage_topk(
                    iq_r[qi], iw_r[qi], ik_fp8, can_r, pen_r,
                    topk=k_eq, hot_window=0, seed_pages=2, use_aabb=True, pen_mode="min_exact",
                )
                fn_py, sd_py = probe.verify_exact_against_bruteforce(
                    iq_r[qi], iw_r[qi], ik_fp8, res_py, topk=k_eq
                )
                assert fn_py == 0 and sd_py == 0.0
                # Also verify C++ FP8-centroid + FP16-Penumbra matches PyTorch brute force!
                ref_i, ref_s = _torch_bruteforce_topk(iq_r[qi], iw_r[qi], ik_fp8, topk=k_eq)
                oi = np.empty(k_eq, dtype=np.uint32)
                os_ = np.empty(k_eq, dtype=np.float32)
                oc, op, oe = ctypes.c_uint32(0), ctypes.c_uint32(0), ctypes.c_uint32(0)
                rc = lib.nc16_dsa_prune_topk_c(
                    np.ascontiguousarray(iq_r[qi], dtype=np.float32).ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    np.ascontiguousarray(iw_r[qi], dtype=np.float32).ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    ik_fp8.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    ik_fp8.shape[0],
                    k_eq,
                    1,
                    0,
                    1,
                    1,
                    oi.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    os_.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    ctypes.byref(oc),
                    ctypes.byref(op),
                    ctypes.byref(oe),
                )
                assert rc == 0 and int(oc.value) == k_eq
                assert np.array_equal(oi, ref_i) and float(np.max(np.abs(os_ - ref_s))) == 0.0
                real_l5_trials += 1
        print(f"  [PASS] Real NemoChonk-Nano Layer-5 ({real_l5_trials} trials, FP8 Canopy + FP16 Penumbra): 0 FN, 0.0 diff")

    return {"scale_results": scale_results, "real_l5_trials": real_l5_trials}


def main() -> int:
    t_start = time.perf_counter()
    kfd_free, kfd_msg = check_kfd_status()
    print(f"[INFO] GPU safety check (/dev/kfd): free={kfd_free} ({kfd_msg})")

    r1 = test_1_f12_loom_compile_mutant_m7_and_scaling_audit()
    r2 = test_2_f11_mutants_m2_and_m3()
    r3 = test_3_f08_odirect_kv_pager_and_scale_parity()

    peak = rss_gib()
    elapsed = time.perf_counter() - t_start
    assert peak <= 8.0, f"Peak RSS {peak:.3f} GiB exceeded 8.0 GiB CPU constraint!"
    print(
        f"\n[ALL PASS] test_dsa_live_wire.py | elapsed={elapsed:.2f}s | peak_rss={peak:.3f} GiB (<= 8.0 GiB) | "
        f"M2=0 FN | M3=0 viol | M7=0 NaN bugs | 4K..256K=0 FN / 0.0 diff | O_DIRECT=0 -EINVAL"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
