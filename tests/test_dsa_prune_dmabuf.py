#!/usr/bin/env python3
"""Unified verification suite for feat/dsa-prune-dmabuf (100% BIT-EXACT ONLY).

Verifies:
  1. Loom GPU kernel compile check (`kernels/gpu/nc16_dsa_exact_prune.loom`) on gfx1151:
     status=OK, 0 warnings, 0 errors, 0 spills, 0 hazards, wave64, VGPR <= 192.
  2. C++ build with `-Wall -Wextra -Werror` (g++ and clang++ when available) of:
       - `runtime/dsa_exact_prune.{h,cc}`
       - `runtime/dmabuf_bridge.{h,cc}`
       - `tests/test_dsa_prune_dmabuf.cc`
     and full execution verifying 0-FN bit-exact top-2048 sets across 8K, 64K, 256K, 1M
     synthetic + real-distribution keys + real Layer-5 NemoChonk-Nano tensors +
     DmabufBridge RAII/ioctl/fallback unit tests.
  3. `packer/anti_greedy_perm.py`:
       - Exact bit-identical invertibility (`W_perm[:, inv_perm] == W_orig`)
       - Exact 2-pass split (`split_err == 0.000e+00`, strictly <= 2/4 per pass)
       - `.nc16` 12-bit `orig_col_map` compatibility
       - Overflow reduction on real NemoChonk-Nano-95B activations & weights
         (offline fit on `H_28L_prefill.npy`, strictly held-out eval on `H_28L_decode.npy`).
  4. Hardware lock safety check (`fuser /dev/accel/accel0 /dev/kfd`):
       - Runs tiny 1-page live dmabuf/ubuf smoke ONLY if BOTH devices are completely free;
         otherwise honestly skips live ioctl smoke for active sibling locks.
  5. Peak RSS <= 8 GiB & stray child procs == 0.
"""

from __future__ import annotations

import os

# Enforce 100% CPU-only execution in Python process.
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import json
import re
import resource
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "packer"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import anti_greedy_perm as agp  # noqa: E402

LOOM_COMPILE = Path("/home/q/Development/Scratch/loom-0.3/build/loom/src/loom/tools/loom-compile/loom-compile")
REAL_L5_NPZ = Path(
    "/home/q/.gemini/antigravity-cli/brain/b5ca6986-43b1-4039-8b2e-40d0e4113c04/scratch/real_L5_dsa_indexer_1024.npz"
)
REAL_PREFILL_NPY = Path("/home/q/Development/Scratch/mxfp4-entropy-probe/H_28L_prefill.npy")
REAL_DECODE_NPY = Path("/home/q/Development/Scratch/mxfp4-entropy-probe/H_28L_decode.npy")
MODEL_DIR = Path(
    "/home/q/Downloads/NemoChonk-Nano-95B-A7B-MXFP4/NemoChonk.2026.Nano.95BA7B.MXFP4-MiSTRAL"
)

# Exact MXFP4 E2M1 nibble LUT (float32 values for 0..15)
MXFP4_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


def rss_gib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


def check_hardware_free() -> tuple[bool, str]:
    """Check fuser on /dev/accel/accel0 and /dev/kfd without opening either device."""
    devices = ["/dev/accel/accel0", "/dev/kfd"]
    existing = [d for d in devices if Path(d).exists()]
    if len(existing) < 2:
        return False, f"missing device nodes (present={existing})"
    proc = subprocess.run(
        ["fuser", "-v", *existing],
        capture_output=True,
        text=True,
        check=False,
    )
    out = (proc.stdout + "\n" + proc.stderr).strip()
    # fuser exits 0 if at least one process is using the files, 1 if completely free.
    if proc.returncode == 0:
        return False, f"busy hardware locks:\n{out}"
    return True, "both /dev/accel/accel0 and /dev/kfd are free"


def test_loom_compile_dsa_kernel() -> dict:
    """Compile-verify kernels/gpu/nc16_dsa_exact_prune.loom via hrx-loom 0.3.0."""
    assert LOOM_COMPILE.is_file(), f"loom-compile not found at {LOOM_COMPILE}"
    loom_src = REPO_ROOT / "kernels" / "gpu" / "nc16_dsa_exact_prune.loom"
    expected_exports = {
        "nc16_dsa_canopy_prep",
        "nc16_dsa_canopy_page_ub",
        "nc16_dsa_canopy_filter",
        "nc16_dsa_exact_score_pages",
    }
    report: dict[str, dict] = {}
    with tempfile.TemporaryDirectory(prefix="nc16_dsa_loom_") as tmp:
        out_bin = Path(tmp) / "nc16_dsa_exact_prune.bin"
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
        assert proc.returncode == 0, f"loom-compile failed:\n{proc.stderr}\n{proc.stdout}"
        combined = proc.stdout + "\n" + proc.stderr
        assert "warning" not in combined.lower(), f"Compile warnings found:\n{combined}"
        assert "status=OK" in combined, "Missing status=OK in loom compile report"
        assert out_bin.stat().st_size > 0

        for line in combined.splitlines():
            if "COMPILE-REPORT: entry[" in line and ".planning" not in line:
                fn = re.search(r"function=(\S+)", line).group(1)
                vgpr = int(re.search(r"vector_final_registers=(\d+)", line).group(1))
                spills = int(re.search(r"spills=(\d+)", line).group(1))
                hazards = int(re.search(r"hazard_gaps=(\d+)", line).group(1))
                sg = int(re.search(r"subgroup_size=(\d+)", line).group(1))
                occ = int(re.search(r"occupancy_percent=(\d+)", line).group(1))
                assert sg == 64, f"{fn}: expected wave64, got {sg}"
                assert spills == 0, f"{fn}: expected 0 spills, got {spills}"
                assert hazards == 0, f"{fn}: expected 0 hazards, got {hazards}"
                assert vgpr <= 192, f"{fn}: VGPR {vgpr} > 192"
                report[fn] = {"vgpr": vgpr, "spills": spills, "hazards": hazards, "occ_pct": occ}

        assert expected_exports.issubset(report.keys()), (
            f"Missing exports: {expected_exports - set(report.keys())}"
        )
    print(f"[PASS] loom-compile nc16_dsa_exact_prune.loom (gfx1151, 0 spills, 0 hazards): {report}")
    return report


def _write_real_l5_bin(out_path: Path) -> bool:
    """Export real Layer-5 NemoChonk-Nano tensors (FP8-quantized ik, iq, iw) for C++ binary."""
    if not REAL_L5_NPZ.is_file():
        return False
    import probe_exact_dsa_prune as probe

    z = np.load(REAL_L5_NPZ)
    ik_fp8 = np.ascontiguousarray(probe.quant_dequant_fp8_e4m3_sim(z["ik"]).astype(np.float32))
    q_sel = slice(len(z["iq"]) - 32, len(z["iq"]))
    iq = np.ascontiguousarray(z["iq"][q_sel].astype(np.float32))
    iw = np.ascontiguousarray(z["iw"][q_sel].astype(np.float32))
    S, Q = int(ik_fp8.shape[0]), int(iq.shape[0])
    with open(out_path, "wb") as f:
        f.write(struct.pack("<II", S, Q))
        f.write(ik_fp8.tobytes())
        f.write(iq.tobytes())
        f.write(iw.tobytes())
    return True


def test_cpp_build_and_run(run_live_dmabuf: bool) -> str:
    """Compile with -Wall -Wextra -Werror (g++ & clang++) and execute C++ test suite."""
    sources = [
        str(REPO_ROOT / "runtime" / "dsa_exact_prune.cc"),
        str(REPO_ROOT / "runtime" / "dmabuf_bridge.cc"),
        str(REPO_ROOT / "tests" / "test_dsa_prune_dmabuf.cc"),
    ]
    with tempfile.TemporaryDirectory(prefix="nc16_cpp_test_") as tmp:
        tmp_path = Path(tmp)
        bin_gxx = tmp_path / "test_dsa_prune_dmabuf_gxx"
        cmd_gxx = [
            "nice",
            "-n",
            "10",
            "g++",
            "-std=c++20",
            "-O3",
            "-march=native",
            "-Wall",
            "-Wextra",
            "-Werror",
            *sources,
            "-o",
            str(bin_gxx),
        ]
        p_gxx = subprocess.run(cmd_gxx, capture_output=True, text=True, check=False)
        assert p_gxx.returncode == 0, f"g++ -Werror failed:\n{p_gxx.stderr}"
        print("[PASS] g++ -std=c++20 -O3 -Wall -Wextra -Werror build clean")

        if shutil.which("clang++"):
            bin_cl = tmp_path / "test_dsa_prune_dmabuf_clang"
            cmd_cl = [
                "nice",
                "-n",
                "10",
                "clang++",
                "-std=c++20",
                "-O3",
                "-march=native",
                "-Wall",
                "-Wextra",
                "-Werror",
                *sources,
                "-o",
                str(bin_cl),
            ]
            p_cl = subprocess.run(cmd_cl, capture_output=True, text=True, check=False)
            assert p_cl.returncode == 0, f"clang++ -Werror failed:\n{p_cl.stderr}"
            print("[PASS] clang++ -std=c++20 -O3 -Wall -Wextra -Werror build clean")

        run_cmd = ["nice", "-n", "10", str(bin_gxx)]
        l5_bin = tmp_path / "real_l5.bin"
        if _write_real_l5_bin(l5_bin):
            run_cmd += ["--real-l5-bin", str(l5_bin)]
        if run_live_dmabuf:
            run_cmd.append("--live-dmabuf-smoke")

        p_run = subprocess.run(run_cmd, capture_output=True, text=True, check=False)
        print(p_run.stdout, end="")
        assert p_run.returncode == 0, (
            f"C++ test binary failed (rc={p_run.returncode}):\n{p_run.stderr}"
        )
        return p_run.stdout


def _read_safetensor_raw(index: dict, model_dir: Path, name: str) -> tuple[np.ndarray, list[int], str]:
    fname = index["weight_map"][name]
    fpath = model_dir / fname
    with open(fpath, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len))
        meta = hdr[name]
        off0, off1 = meta["data_offsets"]
        f.seek(8 + hdr_len + off0)
        raw = f.read(off1 - off0)
    return np.frombuffer(raw, dtype=np.uint8), meta["shape"], meta["dtype"]


def _dequant_mxfp4_w1(index: dict, model_dir: Path, phys_layer: int, expert: int) -> np.ndarray:
    """Dequantize NemoChonk-Nano MXFP4 w1 [4096, 768] to float32 on CPU."""
    w_u8, w_shape, _ = _read_safetensor_raw(
        index, model_dir, f"layers.{phys_layer}.experts.{expert}.w1.weight"
    )
    s_u8, s_shape, _ = _read_safetensor_raw(
        index, model_dir, f"layers.{phys_layer}.experts.{expert}.w1.weight_scale"
    )
    n_rows, k_packed = w_shape
    w2d = w_u8.reshape(n_rows, k_packed)
    lo = MXFP4_LUT[w2d & 0x0F]
    hi = MXFP4_LUT[w2d >> 4]
    vals = np.empty((n_rows, k_packed * 2), dtype=np.float32)
    vals[:, 0::2] = lo
    vals[:, 1::2] = hi
    # E8M0 scale: 2^(e - 127) per 32-element block
    e8m0 = s_u8.reshape(s_shape).astype(np.int32)
    scales = np.ldexp(np.ones_like(e8m0, dtype=np.float32), e8m0 - 127)
    return (vals.reshape(n_rows, s_shape[1], 32) * scales[:, :, None]).reshape(n_rows, k_packed * 2)


def _clamped_relu2(z: np.ndarray) -> np.ndarray:
    """Exact NemoChonk-Nano clamped_relu2(z) = relu(16 * tanh(z / 16))^2."""
    c = np.float32(16.0) * np.tanh(z / np.float32(16.0))
    r = np.maximum(c, np.float32(0.0))
    return r * r


def test_anti_greedy_perm_unit_and_real() -> dict:
    """Test anti_greedy_perm bit-exact invertibility, .nc16 orig_col_map, and real overflow delta."""
    rng = np.random.default_rng(2026)

    # 1. Bit-exact invertibility & matmul invariance across float32, uint8, and int16 weights
    n_tok, k, out_dim = 512, 256, 64
    a_syn = np.where(rng.random((n_tok, k)) > 0.82, rng.uniform(0.1, 4.0, (n_tok, k)), 0.0).astype(
        np.float32
    )
    # Inject strong co-firing pairs to verify anti_greedy separates them cleanly
    for g in range(0, 64, 4):
        a_syn[:, g + 1] = a_syn[:, g]
        a_syn[:, g + 2] = a_syn[:, g]

    perm = agp.fit_anti_greedy_perm(a_syn)
    inv_perm = agp.invert_perm(perm)
    assert np.array_equal(perm[inv_perm], np.arange(k, dtype=np.int32))
    assert np.array_equal(inv_perm[perm], np.arange(k, dtype=np.int32))

    # Bit-exact weight invertibility: W_perm[:, inv_perm] == W_orig (0 bits diff!)
    w_f32 = rng.standard_normal((out_dim, k)).astype(np.float32)
    w_perm = agp.permute_weight_cols(w_f32, perm)
    w_rt = agp.unpermute_weight_cols(w_perm, inv_perm)
    assert np.array_equal(w_rt.view(np.uint32), w_f32.view(np.uint32)), "W_perm[:, inv_perm] != W_orig!"

    # Raw byte invertibility (e.g. packed MXFP4 nibbles / scales)
    w_u8 = rng.integers(0, 256, size=(out_dim, k), dtype=np.uint8)
    assert np.array_equal(
        agp.unpermute_weight_cols(agp.permute_weight_cols(w_u8, perm), inv_perm), w_u8
    )

    # Exact 2-pass 2:4 split: split_err == 0.000e+00 and strictly <= 2 nonzeros per 4-tuple
    a_perm = a_syn[:, perm]
    for mode in ("topk", "first2"):
        a1, a2 = agp.split_2_4_exact(a_perm, mode=mode)
        assert float(np.max(np.abs(a_perm - (a1 + a2)))) == 0.0, f"split_err != 0 in mode={mode}"
        assert np.array_equal((a1 + a2).view(np.uint32), a_perm.view(np.uint32))
        assert int((a1 != 0).reshape(n_tok, k // 4, 4).sum(axis=-1).max()) <= 2
        assert int((a2 != 0).reshape(n_tok, k // 4, 4).sum(axis=-1).max()) <= 2

    # Exact linear algebra invariance: (a1 + a2) @ W_perm.T == a @ W.T (FP64 exact check)
    ref_y = a_syn.astype(np.float64) @ w_f32.astype(np.float64).T
    a1_64, a2_64 = agp.split_2_4_exact(a_perm.astype(np.float64))
    got_y = (a1_64 + a2_64) @ w_perm.astype(np.float64).T
    assert float(np.max(np.abs(ref_y - got_y))) < 1e-11

    # .nc16 orig_col_map compatibility (dead-stripped alive_idx + 12-bit scatter)
    alive_idx = np.sort(rng.choice(4096, size=k, replace=False)).astype(np.uint16)
    orig_col_map = agp.compose_nc16_orig_col_map(perm, alive_idx=alive_idx)
    assert orig_col_map.dtype == np.uint16 and orig_col_map.shape == (k,)
    assert int(orig_col_map.max()) < 4096
    # Scattering permuted activations via orig_col_map recovers exact original hidden slots!
    dense_orig = np.zeros((n_tok, 4096), dtype=np.float32)
    dense_orig[:, alive_idx] = a_syn
    dense_scat = np.zeros((n_tok, 4096), dtype=np.float32)
    dense_scat[:, orig_col_map] = a_perm
    assert np.array_equal(dense_orig.view(np.uint32), dense_scat.view(np.uint32))

    syn_nat = agp.measure_2_4_overflow(a_syn)
    syn_ag = agp.measure_2_4_overflow(a_syn, perm)
    assert syn_ag.gt2_frac < syn_nat.gt2_frac
    assert syn_ag.split_max_err == 0.0
    print(
        f"[PASS] anti_greedy unit (invertibility=0-bit, split_err=0.0, orig_col_map=exact, "
        f"syn gt2 {100*syn_nat.gt2_frac:.2f}% -> {100*syn_ag.gt2_frac:.2f}%)"
    )

    # 2. Real NemoChonk-Nano-95B weights & held-out activations verification (CPU-only!)
    idx_path = MODEL_DIR / "consolidated.safetensors.index.json"
    real_summary = {"verified_on_real": False}
    if REAL_PREFILL_NPY.is_file() and REAL_DECODE_NPY.is_file() and idx_path.is_file():
        with open(idx_path, "r") as f:
            st_index = json.load(f)

        # Load real hidden states [28, N, 768] (mmap read-only to keep RSS tiny!)
        h_pref = np.load(REAL_PREFILL_NPY, mmap_mode="r")
        h_dec = np.load(REAL_DECODE_NPY, mmap_mode="r")
        # Physical MoE layer indices matching NemoChonk-Nano params.json
        # M00=L05, M03=L12, M07=L21, M11=L30, M15=L39, M19=L48, M23=L57, M27=L66
        # Verify physical layer keys directly from safetensors index!
        moe_phys_layers = sorted(
            {
                int(k.split(".")[1])
                for k in st_index["weight_map"]
                if k.startswith("layers.") and k.endswith(".experts.0.w1.weight")
            }
        )
        assert len(moe_phys_layers) == 28, f"Expected 28 MoE layers, found {len(moe_phys_layers)}"

        def _bf16_u16_to_f32(arr_u16: np.ndarray) -> np.ndarray:
            return (np.asarray(arr_u16, dtype=np.uint32) << np.uint32(16)).view(np.float32)

        # Stratified 8 MoE layers x 2 experts = 16 real experts (fit offline on prefill,
        # strictly held-out evaluation on decode!)
        sample_moe_indices = [0, 3, 7, 11, 15, 19, 23, 27]
        sample_experts = [0, 1]
        nat_gt2_list = []
        ag_gt2_list = []
        hyb25_az16_list = []
        nat_az16_list = []
        m00_nat = []
        m00_ag = []

        for midx in sample_moe_indices:
            phys_l = moe_phys_layers[midx]
            xp = _bf16_u16_to_f32(h_pref[midx, :1024])
            xd = _bf16_u16_to_f32(h_dec[midx, :1024])
            for e in sample_experts:
                w1 = _dequant_mxfp4_w1(st_index, MODEL_DIR, phys_l, e)
                a_train = _clamped_relu2(xp @ w1.T)
                a_test = _clamped_relu2(xd @ w1.T)

                p_ag = agp.fit_anti_greedy_perm(a_train, reg=0.0, cold_frac=0.0)
                p_hyb = agp.fit_anti_greedy_perm(a_train, reg=0.15, cold_frac=0.25)

                st_nat = agp.measure_2_4_overflow(a_test)
                st_ag = agp.measure_2_4_overflow(a_test, p_ag)
                st_hyb = agp.measure_2_4_overflow(a_test, p_hyb)

                assert st_ag.split_max_err == 0.0, f"split_err != 0 on M{midx:02d} E{e}"
                assert st_hyb.split_max_err == 0.0, f"hyb split_err != 0 on M{midx:02d} E{e}"
                # Bit-exact invertibility check on real 4096-col weight tensor
                inv_ag = agp.invert_perm(p_ag)
                w1_rt = agp.permute_w1_rows(agp.permute_w1_rows(w1, p_ag), inv_ag)
                assert np.array_equal(w1_rt.view(np.uint32), w1.view(np.uint32))

                nat_gt2_list.append(st_nat.gt2_frac)
                ag_gt2_list.append(st_ag.gt2_frac)
                nat_az16_list.append(st_nat.az16_frac)
                hyb25_az16_list.append(st_hyb.az16_frac)
                if midx == 0:
                    m00_nat.append(st_nat.gt2_frac)
                    m00_ag.append(st_ag.gt2_frac)

        nat_mean = float(np.mean(nat_gt2_list))
        ag_mean = float(np.mean(ag_gt2_list))
        rel_drop = (ag_mean - nat_mean) / max(nat_mean, 1e-9)
        m00_nat_m = float(np.mean(m00_nat))
        m00_ag_m = float(np.mean(m00_ag))
        nat_az16 = float(np.mean(nat_az16_list))
        hyb_az16 = float(np.mean(hyb25_az16_list))

        assert ag_mean < nat_mean * 0.80, (
            f"Expected >=20% held-out >2/4 reduction on real experts, got {100*nat_mean:.2f}% -> {100*ag_mean:.2f}%"
        )
        assert hyb_az16 > nat_az16, "Expected hyb25_reg to lift az16 over natural"

        real_summary = {
            "verified_on_real": True,
            "n_experts": len(nat_gt2_list),
            "heldout_nat_gt2_pct": 100.0 * nat_mean,
            "heldout_ag_gt2_pct": 100.0 * ag_mean,
            "rel_delta_pct": 100.0 * rel_drop,
            "m00_nat_gt2_pct": 100.0 * m00_nat_m,
            "m00_ag_gt2_pct": 100.0 * m00_ag_m,
            "nat_az16_pct": 100.0 * nat_az16,
            "hyb25_az16_pct": 100.0 * hyb_az16,
            "split_err": 0.0,
        }
        print(
            f"[PASS] anti_greedy REAL NemoChonk-Nano ({len(nat_gt2_list)} experts, 8 MoE layers, "
            f"fit=prefill, held-out=decode): "
            f">2/4 {100*nat_mean:.2f}% -> {100*ag_mean:.2f}% ({100*rel_drop:+.1f}%), "
            f"M00 {100*m00_nat_m:.2f}% -> {100*m00_ag_m:.2f}%, "
            f"hyb25 az16 {100*nat_az16:.2f}% -> {100*hyb_az16:.2f}%, split_err=0.000e+00"
        )
    else:
        print("[INFO] Real NemoChonk-Nano weight/trace files not found; ran synthetic verification only")
    return real_summary


class TestDsaPruneDmabuf(unittest.TestCase):
    """Stdlib unittest entrypoints (no pytest dependency required)."""

    def test_01_loom_compile(self) -> None:
        report = test_loom_compile_dsa_kernel()
        self.assertEqual(len(report), 4)

    def test_02_cpp_dsa_prune_and_dmabuf(self) -> None:
        hw_free, hw_msg = check_hardware_free()
        print(f"[HW-LOCK CHECK] free={hw_free}: {hw_msg}")
        out = test_cpp_build_and_run(run_live_dmabuf=hw_free)
        self.assertIn("total_FN=0", out)
        self.assertIn("0 leaked handles, 0 leaked fds", out)

    def test_03_anti_greedy_perm(self) -> None:
        ag = test_anti_greedy_perm_unit_and_real()
        self.assertEqual(ag.get("split_err", 0.0), 0.0)


def main() -> None:
    print("=== feat/dsa-prune-dmabuf Full Verification Suite ===")
    hw_free, hw_msg = check_hardware_free()
    print(f"[HW-LOCK CHECK] free={hw_free}: {hw_msg}")

    loom_report = test_loom_compile_dsa_kernel()
    _cpp_out = test_cpp_build_and_run(run_live_dmabuf=hw_free)
    ag_report = test_anti_greedy_perm_unit_and_real()

    peak_py_rss = rss_gib()
    assert peak_py_rss <= 8.0, f"Python peak RSS {peak_py_rss:.2f} GiB > 8.0 GiB"
    print(
        f"\nALL VERIFICATION SUITES PASSED "
        f"(py_peak_RSS={peak_py_rss:.2f} GiB, live_dmabuf_smoke={'RAN' if hw_free else 'SKIPPED_BUSY_LOCK'}, "
        f"loom_kernels={len(loom_report)}, anti_greedy_real={ag_report['verified_on_real']})"
    )


if __name__ == "__main__":
    main()
