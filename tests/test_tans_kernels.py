"""End-to-end verification suite for Day 1 T1.3 Wave64 Fused tANS GPU kernels.

Verifies on live gfx1151 (rdna://):
  1. Clean loom-compile to gfx1151 (0 warnings/errors, 0 spills, VGPR <= 192, wave64, 4 KB LDS).
  2. nc16_tans_bf16_decode: exact 0.0 bit-exact round-trip (--sanitizer=all).
  3. nc16_tans_bf16_gemv: max_abs_err <= 1e-3 for add_flag=0 and add_flag=1 (--sanitizer=all).
  4. nc16_tans_mxfp4_decode: exact 0.0 bit-exact round-trip incl. {base, base+1} and outlier E8M0 (--sanitizer=all).
  5. nc16_tans_mxfp4_w1_act + w2_slot + w2_combine: 10-expert coalesced batched MoE with
     variable dead-neuron-stripped N_alive <= 4096 (max_abs_err <= 1e-3, --sanitizer=all).
  6. nc16_abliterate: exact 0.0 when enable=0 or dot(h, r) <= tau; exact gated projection +
     norm-preserving rank 1..4 when dot(h, r) > tau (--sanitizer=all).
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
KERNELS_DIR = REPO_ROOT / "kernels" / "gpu"
sys.path.insert(0, str(KERNELS_DIR))

import tans_ref as ref  # noqa: E402

LOOM_TOOLS = Path("/home/q/Development/Scratch/loom-0.3/build/loom/src/loom/tools")
LOOM_COMPILE = LOOM_TOOLS / "loom-compile" / "loom-compile"
LOOM_RUN = LOOM_TOOLS / "loom-run" / "loom-run"


def _parse_binding_f32(stdout: str, binding_idx: int, count: int) -> np.ndarray:
    """Parse binding[binding_idx] float values from loom-run stdout."""
    marker = f"binding[{binding_idx}]: hal.buffer_view"
    idx = stdout.find(marker)
    assert idx != -1, f"Missing {marker} in loom-run output:\n{stdout[:500]}"
    rest = stdout[idx + len(marker) :].lstrip()
    # Next line has shape=values (may span lines until next binding[ or EOF)
    end_idx = rest.find("binding[")
    chunk = rest if end_idx == -1 else rest[:end_idx]
    eq_pos = chunk.find("=")
    assert eq_pos != -1, f"Missing '=' in binding chunk: {chunk[:200]}"
    vals_str = chunk[eq_pos + 1 :].replace("...", " ").replace("[", " ").replace("]", " ")
    vals = np.fromstring(vals_str, sep=" ", dtype=np.float32)
    assert len(vals) == count, f"Expected {count} floats, got {len(vals)} (chunk={chunk[:200]})"
    return vals


def _run_loom(
    loom_file: Path,
    root: str,
    wg_count: tuple[int, int, int],
    input_values: list[str],
    input_buffers: list[tuple[str, np.ndarray]],
    output_binding: int,
    output_count: int,
    sanitizer: str = "all",
) -> np.ndarray:
    with tempfile.TemporaryDirectory(prefix="nc16_test_") as tmp:
        tmp_path = Path(tmp)
        cmd = [
            str(LOOM_RUN),
            str(loom_file),
            "--device=rdna",
            f"--root={root}",
            f"--sanitizer={sanitizer}",
            f"--workgroup-count={wg_count[0]},{wg_count[1]},{wg_count[2]}",
            f"--output-max-element-count={max(output_count + 16, 1024)}",
        ]
        for iv in input_values:
            cmd.append(f"--kernel-input-value={iv}")
        for bi, (spec, arr) in enumerate(input_buffers):
            bin_path = tmp_path / f"b{bi}.bin"
            np.ascontiguousarray(arr).tofile(bin_path)
            cmd.append(f"--kernel-input-buffer={spec}=@{bin_path}")

        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise AssertionError(
                f"loom-run failed (rc={proc.returncode}) for {root}:\n"
                f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
            )
        return _parse_binding_f32(proc.stdout, output_binding, output_count)


def _run_loom_expect_exact(
    loom_file: Path,
    root: str,
    wg_count: tuple[int, int, int],
    input_values: list[str],
    input_buffers: list[tuple[str, np.ndarray]],
    expected_buffers: list[tuple[str, np.ndarray]],
    sanitizer: str = "all",
) -> None:
    """Run kernel on rdna:// and verify exact binary equality via --expected-kernel-buffer."""
    with tempfile.TemporaryDirectory(prefix="nc16_exact_") as tmp:
        tmp_path = Path(tmp)
        cmd = [
            str(LOOM_RUN),
            str(loom_file),
            "--device=rdna",
            f"--root={root}",
            f"--sanitizer={sanitizer}",
            f"--workgroup-count={wg_count[0]},{wg_count[1]},{wg_count[2]}",
            "--output-max-element-count=4",
        ]
        for iv in input_values:
            cmd.append(f"--kernel-input-value={iv}")
        for bi, (spec, arr) in enumerate(input_buffers):
            bin_path = tmp_path / f"in_{bi}.bin"
            np.ascontiguousarray(arr).tofile(bin_path)
            cmd.append(f"--kernel-input-buffer={spec}=@{bin_path}")
        for bi, (spec, arr) in enumerate(expected_buffers):
            bin_path = tmp_path / f"exp_{bi}.bin"
            np.ascontiguousarray(arr).tofile(bin_path)
            cmd.append(f"--expected-kernel-buffer={spec}=@{bin_path}")

        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise AssertionError(
                f"loom-run exact check failed (rc={proc.returncode}) for {root}:\n"
                f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
            )


def test_compile_all_kernels_gfx1151() -> None:
    """Verify all 3 .loom files compile cleanly to gfx1151 with 0 spills, <=192 VGPR, wave64."""
    expected_kernels = {
        "nc16_tans_bf16.loom": (
            "nc16_tans_bf16_decode",
            "nc16_tans_bf16_gemv",
            "nc16_tans_bf16_w2_zskip",
            "nc16_tans_bf16_w2_zskip_combine",
        ),
        "nc16_tans_mxfp4.loom": (
            "nc16_tans_mxfp4_decode",
            "nc16_tans_mxfp4_w1_act",
            "nc16_tans_mxfp4_w2_slot",
            "nc16_tans_mxfp4_w2_combine",
            "nc16_tans_mxfp4_w2_zskip",
            "nc16_tans_mxfp4_w2_raw_zskip",
        ),
        "nc16_abliterate.loom": ("nc16_abliterate",),
        "nc16_lm_head_cs.loom": (
            "nc16_lm_head_cs_prep",
            "nc16_lm_head_cs_screen",
            "nc16_lm_head_cs_tans_eval_ids",
            "nc16_lm_head_cs_collect",
            "nc16_lm_head_cs_shard_tau",
        ),
    }
    with tempfile.TemporaryDirectory(prefix="nc16_cmp_") as tmp:
        for fname, exports in expected_kernels.items():
            out_bin = Path(tmp) / f"{fname}.bin"
            proc = subprocess.run(
                [
                    str(LOOM_COMPILE),
                    str(KERNELS_DIR / fname),
                    "--target=amdgpu:gfx1151",
                    "--compile-report=text-summary",
                    f"--output={out_bin}",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == 0, f"Compile failed for {fname}:\n{proc.stderr}"
            combined = proc.stdout + "\n" + proc.stderr
            assert "warning" not in combined.lower(), f"Warnings in {fname}:\n{combined}"
            assert "status=OK" in combined, f"Missing status=OK in {fname}"

            found = set()
            for line in combined.splitlines():
                if "COMPILE-REPORT: entry[" in line and ".planning" not in line:
                    fn = re.search(r"function=(\S+)", line).group(1)
                    vgpr = int(re.search(r"vector_final_registers=(\d+)", line).group(1))
                    spills = int(re.search(r"spills=(\d+)", line).group(1))
                    lds = int(re.search(r"local_bytes=(\d+)", line).group(1))
                    sg = int(re.search(r"subgroup_size=(\d+)", line).group(1))
                    assert sg == 64, f"{fn}: expected wave64, got {sg}"
                    assert spills == 0, f"{fn}: expected 0 spills, got {spills}"
                    assert vgpr <= 192, f"{fn}: VGPR {vgpr} > 192"
                    if "tans_bf16" in fn and "combine" not in fn:
                        assert lds == 4096, f"{fn}: expected 4096B LDS LUT, got {lds}"
                    elif "tans_mxfp4" in fn and "combine" not in fn and "raw" not in fn:
                        assert lds == 4096, f"{fn}: expected 4096B LDS LUT (kval embedded), got {lds}"
                    elif "tans_mxfp4" in fn and "raw" in fn:
                        # v3 raw K-major w2 kernel: no tANS LUT, kval comes from a
                        # 16-entry buffer, so it needs no LDS at all.
                        assert lds == 0, f"{fn}: expected 0B LDS (raw w2), got {lds}"
                    found.add(fn)
            assert set(exports).issubset(found), f"{fname}: missing exports {set(exports) - found}"
    print("[PASS] test_compile_all_kernels_gfx1151")


def test_tans_bf16_decode_bit_exact() -> None:
    """Verify exact 0.0 bit-exact round-trip of wave64 tANS BF16 decode on rdna://."""
    rng = np.random.default_rng(42)
    n, k = 130, 64  # non-multiple-of-64 N to test tail handling
    w_f32 = rng.normal(0.0, 0.25, size=(n, k)).astype(np.float32)
    # Inject edge values: exact 0.0, -0.0, tiny, large
    w_f32[0, 0] = 0.0
    w_f32[0, 1] = -0.0
    w_f32[0, 2] = 1e-6
    w_f32[0, 3] = -12.5
    w_bf16 = ref.f32_to_bf16_u16(w_f32)
    w_exact = ref.bf16_u16_to_f32(w_bf16)

    lut_i32, row_meta, stream_i32, sm_i8, _ = ref.pack_tans_bf16_matrix(w_bf16)
    out_init = np.zeros((n, k), dtype=np.float32)
    wg_x = (n + 127) // 128

    in_bufs = [
        ("1024xi32", lut_i32),
        (f"{n}x3xi32", row_meta),
        (f"{len(stream_i32)}xi32", stream_i32),
        (f"{sm_i8.size}xi8", sm_i8),
        (f"{n * k}xf32", out_init),
    ]
    exp_bufs = in_bufs[:-1] + [(f"{n * k}xf32", w_exact)]
    _run_loom_expect_exact(
        KERNELS_DIR / "nc16_tans_bf16.loom",
        root="nc16_tans_bf16_decode",
        wg_count=(wg_x, 1, 1),
        input_values=[f"i32={n}", f"i32={k}", f"i32={len(stream_i32)}"],
        input_buffers=in_bufs,
        expected_buffers=exp_bufs,
    )
    print("[PASS] test_tans_bf16_decode_bit_exact (exact 0.0 binary match via --expected-kernel-buffer)")


def test_tans_bf16_gemv_parity() -> None:
    """Verify fused wave64 tANS BF16 GEMV parity for add_flag=0 and add_flag=1."""
    rng = np.random.default_rng(123)
    n, k, n_tokens = 260, 256, 2
    w_bf16 = ref.f32_to_bf16_u16(rng.normal(0.0, 0.1, size=(n, k)).astype(np.float32))
    w_exact = ref.bf16_u16_to_f32(w_bf16)
    x = rng.normal(0.0, 0.5, size=(n_tokens, k)).astype(np.float32)

    lut_i32, row_meta, stream_i32, sm_i8, _ = ref.pack_tans_bf16_matrix(w_bf16)
    wg_x = (n + 63) // 64

    for add_flag in (0, 1):
        y_init = rng.normal(0.0, 1.0, size=(n_tokens, n)).astype(np.float32)
        expected = (y_init if add_flag else 0.0) + (x @ w_exact.T)
        got = _run_loom(
            KERNELS_DIR / "nc16_tans_bf16.loom",
            root="nc16_tans_bf16_gemv",
            wg_count=(wg_x, n_tokens, 1),
            input_values=[f"i32={n}", f"i32={k}", f"i32={len(stream_i32)}", f"i32={add_flag}"],
            input_buffers=[
                (f"{x.size}xf32", x),
                ("1024xi32", lut_i32),
                (f"{n}x3xi32", row_meta),
                (f"{len(stream_i32)}xi32", stream_i32),
                (f"{sm_i8.size}xi8", sm_i8),
                (f"{y_init.size}xf32", y_init),
            ],
            output_binding=5,
            output_count=n_tokens * n,
        ).reshape(n_tokens, n)

        max_err = float(np.max(np.abs(got - expected)))
        assert max_err <= 1e-3, f"BF16 GEMV add={add_flag} max_err={max_err} > 1e-3"
        print(f"[PASS] test_tans_bf16_gemv_parity (add={add_flag}, max_err={max_err:.3e})")


def test_tans_mxfp4_decode_bit_exact() -> None:
    """Verify exact 0.0 bit-exact round-trip of wave64 tANS MXFP4 + 1-bit+escape E8M0."""
    rng = np.random.default_rng(77)
    n, n_blocks = 70, 8
    base_e8m0 = 120
    nibbles = rng.integers(0, 16, size=(n, n_blocks, 32), dtype=np.uint8)
    # 90% in {120, 121}, 10% outliers including subnormals (0, 1) and high exponents
    scales = rng.choice([120, 121, 118, 125, 0, 1], size=(n, n_blocks), p=[0.5, 0.4, 0.03, 0.03, 0.02, 0.02]).astype(np.uint8)
    expected = ref.dequant_mxfp4_ref(nibbles, scales)

    lut_i32, row_meta, stream_i32, _ = ref.pack_tans_mxfp4_rows(nibbles, scales, base_e8m0=base_e8m0)
    out_init = np.zeros_like(expected)
    wg_x = (n + 127) // 128

    in_bufs = [
        ("1024xi32", lut_i32),
        (f"{n}x3xi32", row_meta),
        (f"{len(stream_i32)}xi32", stream_i32),
        (f"{out_init.size}xf32", out_init),
    ]
    exp_bufs = in_bufs[:-1] + [(f"{expected.size}xf32", expected)]
    _run_loom_expect_exact(
        KERNELS_DIR / "nc16_tans_mxfp4.loom",
        root="nc16_tans_mxfp4_decode",
        wg_count=(wg_x, 1, 1),
        input_values=[f"i32={n}", f"i32={n_blocks}", f"i32={len(stream_i32)}", f"i32={base_e8m0}"],
        input_buffers=in_bufs,
        expected_buffers=exp_bufs,
    )
    print("[PASS] test_tans_mxfp4_decode_bit_exact (exact 0.0 binary match via --expected-kernel-buffer)")


def test_tans_mxfp4_moe_10expert_variable_nalive() -> None:
    """Verify coalesced 10-expert batched w1_act + w2_slot + w2_combine with variable N_alive <= 4096."""
    rng = np.random.default_rng(2026)
    n_experts = 12
    n_slots = 10
    n_tokens = 1
    base_e8m0 = 120
    # Variable dead-neuron-stripped N_alive values (including non-multiples of 32 and 256!)
    n_alives = [295, 512, 320, 417, 256, 600, 192, 384, 289, 512, 128, 448]

    # Shared nibble tANS table across experts (realistic distribution)
    sample_nibs = rng.integers(0, 16, size=8192, dtype=np.uint8)
    shared_table = ref.TansTable.from_symbols(sample_nibs, alphabet_size=16)
    lut_i32 = shared_table.lut.view(np.int32)

    exp_desc = np.zeros((n_experts, 8), dtype=np.int32)
    w1_meta_list, w1_stream_list = [], []
    w2_meta_list, w2_stream_list = [], []
    w1_ref_mats, w2_ref_mats = [], []

    w1_meta_off, w1_stream_off = 0, 0
    w2_meta_off, w2_stream_off = 0, 0

    for e in range(n_experts):
        na = n_alives[e]
        nb2 = (na + 31) // 32

        # w1: [na, 24, 32] (K = 768)
        nibs1 = rng.integers(0, 16, size=(na, 24, 32), dtype=np.uint8)
        sc1 = rng.choice([120, 121, 119], size=(na, 24), p=[0.55, 0.40, 0.05]).astype(np.uint8)
        _, m1, s1, _ = ref.pack_tans_mxfp4_rows(nibs1, sc1, base_e8m0=base_e8m0, table=shared_table)
        w1_ref_mats.append(ref.dequant_mxfp4_ref(nibs1, sc1).reshape(na, 768))

        # w2: [768, nb2, 32] packed with 4-way K-split checkpoints
        nibs2 = rng.integers(0, 16, size=(768, nb2, 32), dtype=np.uint8)
        sc2 = rng.choice([120, 121, 122], size=(768, nb2), p=[0.55, 0.40, 0.05]).astype(np.uint8)
        _, m2, s2, _ = ref.pack_tans_mxfp4_w2_ksplit(nibs2, sc2, base_e8m0=base_e8m0, table=shared_table, k_split=4)
        w2_ref_mats.append(ref.dequant_mxfp4_ref(nibs2, sc2).reshape(768, nb2 * 32)[:, :na])

        exp_desc[e] = [na, w1_meta_off, w1_stream_off, base_e8m0, w2_meta_off, w2_stream_off, base_e8m0, 0]
        w1_meta_list.append(m1)
        w1_stream_list.append(s1)
        w1_meta_off += len(m1)
        w1_stream_off += len(s1)

        w2_meta_list.append(m2)
        w2_stream_list.append(s2)
        w2_meta_off += len(m2)
        w2_stream_off += len(s2)

    w1_meta = np.concatenate(w1_meta_list, axis=0)
    w1_stream = np.concatenate(w1_stream_list, axis=0)
    w2_meta = np.concatenate(w2_meta_list, axis=0)
    w2_stream = np.concatenate(w2_stream_list, axis=0)

    lat_in = rng.normal(0.0, 0.5, size=(n_tokens, 768)).astype(np.float32)
    top_ids = np.array([[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]], dtype=np.int32)
    top_w = rng.uniform(0.05, 0.2, size=(n_tokens, n_slots)).astype(np.float32)
    top_w /= top_w.sum(axis=-1, keepdims=True)

    # 1) Run w1_act on rdna:// (coalesced 10-expert launch: 32 x 10 x 1 WGs)
    h_init = np.zeros((n_tokens, n_slots, 4096), dtype=np.float32)
    h_got = _run_loom(
        KERNELS_DIR / "nc16_tans_mxfp4.loom",
        root="nc16_tans_mxfp4_w1_act",
        wg_count=(32, n_slots, n_tokens),
        input_values=[f"i32={n_experts}", f"i32={len(w1_meta)}", f"i32={len(w1_stream)}"],
        input_buffers=[
            (f"{lat_in.size}xf32", lat_in),
            (f"{top_ids.size}xi32", top_ids),
            (f"{exp_desc.size}xi32", exp_desc),
            ("1024xi32", lut_i32),
            (f"{w1_meta.size}xi32", w1_meta),
            (f"{w1_stream.size}xi32", w1_stream),
            (f"{h_init.size}xf32", h_init),
        ],
        output_binding=6,
        output_count=h_init.size,
    ).reshape(n_tokens, n_slots, 4096)

    # Verify w1_act against FP32 reference
    h_ref = np.zeros_like(h_got)
    for s in range(n_slots):
        eid = int(top_ids[0, s])
        na = n_alives[eid]
        h_ref[0, s, :na] = ref.clamped_relu2_ref(w1_ref_mats[eid] @ lat_in[0])
    w1_err = float(np.max(np.abs(h_got - h_ref)))
    assert w1_err <= 1e-3, f"MoE w1_act max_err={w1_err} > 1e-3"

    # 2) Run w2_slot on rdna:// (coalesced 10-expert x 4-way K-split launch: 12 x 40 x 1 WGs)
    k_split = 4
    slot_out_init = np.zeros((n_tokens, n_slots * k_split, 768), dtype=np.float32)
    slot_out_got = _run_loom(
        KERNELS_DIR / "nc16_tans_mxfp4.loom",
        root="nc16_tans_mxfp4_w2_slot",
        wg_count=(12, n_slots * k_split, n_tokens),
        input_values=[f"i32={n_experts}", f"i32={len(w2_meta)}", f"i32={len(w2_stream)}"],
        input_buffers=[
            (f"{h_got.size}xf32", h_got),
            (f"{top_ids.size}xi32", top_ids),
            (f"{top_w.size}xf32", top_w),
            (f"{exp_desc.size}xi32", exp_desc),
            ("1024xi32", lut_i32),
            (f"{w2_meta.size}xi32", w2_meta),
            (f"{w2_stream.size}xi32", w2_stream),
            (f"{slot_out_init.size}xf32", slot_out_init),
        ],
        output_binding=7,
        output_count=slot_out_init.size,
    ).reshape(n_tokens, n_slots * k_split, 768)

    # 3) Run w2_combine on rdna:// (reduces n_slots * k_split partials deterministically)
    lat_out_init = np.zeros((n_tokens, 768), dtype=np.float32)
    lat_out_got = _run_loom(
        KERNELS_DIR / "nc16_tans_mxfp4.loom",
        root="nc16_tans_mxfp4_w2_combine",
        wg_count=(3, n_tokens, 1),
        input_values=[f"i32={n_slots * k_split}"],
        input_buffers=[
            (f"{slot_out_got.size}xf32", slot_out_got),
            (f"{lat_out_init.size}xf32", lat_out_init),
        ],
        output_binding=1,
        output_count=lat_out_init.size,
    ).reshape(n_tokens, 768)

    lat_out_ref = np.zeros((n_tokens, 768), dtype=np.float32)
    for s in range(n_slots):
        eid = int(top_ids[0, s])
        na = n_alives[eid]
        lat_out_ref[0] += top_w[0, s] * (w2_ref_mats[eid] @ h_ref[0, s, :na])

    w2_err = float(np.max(np.abs(lat_out_got - lat_out_ref)))
    assert w2_err <= 1e-3, f"MoE w2_combine max_err={w2_err} > 1e-3"
    print(f"[PASS] test_tans_mxfp4_moe_10expert_variable_nalive (w1_err={w1_err:.3e}, w2_err={w2_err:.3e})")


def test_abliterate_gated_and_norm_preserving() -> None:
    """Verify nc16_abliterate: exact 0.0 when disabled or dot(h, r) <= tau, exact norm-preserving rank 1..4."""
    rng = np.random.default_rng(999)
    n_tokens, n_streams, dim = 1, 3, 3072

    for rank in (1, 4):
        h_orig = rng.normal(0.0, 1.0, size=(n_tokens, n_streams, dim)).astype(np.float32)
        r_raw = rng.normal(0.0, 1.0, size=(n_streams, rank, dim)).astype(np.float32)
        r_raw /= np.linalg.norm(r_raw, axis=-1, keepdims=True)
        r_bf16 = ref.f32_to_bf16_u16(r_raw)

        # Case A: enable = 0 -> exact 0.0 binary perturbation
        _run_loom_expect_exact(
            KERNELS_DIR / "nc16_abliterate.loom",
            root="nc16_abliterate",
            wg_count=(n_streams, n_tokens, 1),
            input_values=[f"i32={dim}", f"i32={rank}", "i32=0", "i32=1", "f32=1.0", "f32=-100.0"],
            input_buffers=[(f"{h_orig.size}xf32", h_orig), (f"{r_bf16.size}xbf16", r_bf16)],
            expected_buffers=[(f"{h_orig.size}xf32", h_orig), (f"{r_bf16.size}xbf16", r_bf16)],
        )

        # Case B: enable = 1, tau very high -> dot(h, r) <= tau -> exact 0.0 binary perturbation
        _run_loom_expect_exact(
            KERNELS_DIR / "nc16_abliterate.loom",
            root="nc16_abliterate",
            wg_count=(n_streams, n_tokens, 1),
            input_values=[f"i32={dim}", f"i32={rank}", "i32=1", "i32=1", "f32=1.0", "f32=1000.0"],
            input_buffers=[(f"{h_orig.size}xf32", h_orig), (f"{r_bf16.size}xbf16", r_bf16)],
            expected_buffers=[(f"{h_orig.size}xf32", h_orig), (f"{r_bf16.size}xbf16", r_bf16)],
        )

        # Case C: enable = 1, dot(h, r) > tau (make stream 0 strongly aligned with r[0, 0])
        h_trig = h_orig.copy()
        h_trig[0, 0] += 10.0 * ref.bf16_u16_to_f32(r_bf16[0, 0])
        for norm_preserve in (0, 1):
            alpha, tau = 0.8, 0.5
            expected = ref.abliterate_ref(h_trig, r_bf16, 1, norm_preserve, alpha, tau)
            got = _run_loom(
                KERNELS_DIR / "nc16_abliterate.loom",
                root="nc16_abliterate",
                wg_count=(n_streams, n_tokens, 1),
                input_values=[
                    f"i32={dim}",
                    f"i32={rank}",
                    "i32=1",
                    f"i32={norm_preserve}",
                    f"f32={alpha}",
                    f"f32={tau}",
                ],
                input_buffers=[(f"{h_trig.size}xf32", h_trig), (f"{r_bf16.size}xbf16", r_bf16)],
                output_binding=0,
                output_count=h_trig.size,
            ).reshape(h_trig.shape)
            err = float(np.max(np.abs(got - expected)))
            assert err <= 1e-4, f"abliterate rank={rank} norm={norm_preserve} err={err}"
            if norm_preserve == 1:
                n_orig = float(np.linalg.norm(h_trig[0, 0]))
                n_got = float(np.linalg.norm(got[0, 0]))
                assert abs(n_got - n_orig) <= 1e-4, f"norm drift: {n_orig} vs {n_got}"
        print(f"[PASS] test_abliterate_gated_and_norm_preserving (rank={rank}, exact 0.0 below tau, err<=1e-4)")


def test_tans_mxfp4_w2_zskip_exact() -> None:
    """Verify K-major exact ReLU^2 zero-skip MXFP4 w2 at 84% zero sparsity matches dense w2."""
    rng = np.random.default_rng(777)
    n_experts = 10
    n_slots = 10
    n_tokens = 1
    k_split = 32
    n_alives = [256, 320, 192, 288, 256, 384, 224, 320, 256, 352]

    sample_nibs = rng.integers(0, 16, size=8192, dtype=np.uint8)
    shared_table = ref.TansTable.from_symbols(sample_nibs, alphabet_size=16)
    lut_i32 = shared_table.lut.view(np.int32)

    exp_desc = np.zeros((n_experts, 8), dtype=np.int32)
    scales_list, coff_list, stream_list, w2_refs = [], [], [], []
    col_off_base, stream_base, scales_base = 0, 0, 0

    for e in range(n_experts):
        na = n_alives[e]
        nb2 = (na + 31) // 32
        nibs2 = rng.integers(0, 16, size=(768, nb2, 32), dtype=np.uint8)
        sc2 = rng.choice([120, 121, 118, 125], size=(768, nb2), p=[0.5, 0.4, 0.05, 0.05]).astype(np.uint8)
        _, sc_km, coff, st_i32, _ = ref.pack_tans_mxfp4_w2_zskip(nibs2, sc2, table=shared_table)
        w2_refs.append(ref.dequant_mxfp4_ref(nibs2, sc2).reshape(768, nb2 * 32))
        exp_desc[e] = [na, 0, 0, 0, col_off_base, stream_base, scales_base, 0]
        scales_list.append(sc_km)
        coff_list.append(coff)
        stream_list.append(st_i32)
        col_off_base += len(coff)
        stream_base += len(st_i32)
        scales_base += nb2

    w2_scales = np.concatenate(scales_list, axis=0)
    w2_col_off = np.concatenate(coff_list, axis=0)
    w2_stream = np.concatenate(stream_list, axis=0)

    # 84% exact zeros (ReLU^2 distribution)
    h_in = np.zeros((n_tokens, n_slots, 4096), dtype=np.float32)
    top_ids = np.arange(n_slots, dtype=np.int32).reshape(1, n_slots)
    top_w = rng.uniform(0.05, 0.2, size=(n_tokens, n_slots)).astype(np.float32)
    top_w /= top_w.sum(axis=-1, keepdims=True)
    for s in range(n_slots):
        na = n_alives[s]
        mask = rng.random(na) >= 0.84
        vals = rng.uniform(0.1, 4.0, size=na).astype(np.float32)
        h_in[0, s, :na] = np.where(mask, vals, 0.0)

    slot_out_init = np.zeros((n_tokens, n_slots * k_split, 768), dtype=np.float32)
    slot_out = _run_loom(
        KERNELS_DIR / "nc16_tans_mxfp4.loom",
        root="nc16_tans_mxfp4_w2_zskip",
        wg_count=(k_split, n_slots, n_tokens),
        input_values=[f"i32={n_experts}", f"i32={scales_base}", f"i32={col_off_base}", f"i32={len(w2_stream)}"],
        input_buffers=[
            (f"{h_in.size}xf32", h_in),
            (f"{top_ids.size}xi32", top_ids),
            (f"{top_w.size}xf32", top_w),
            (f"{exp_desc.size}xi32", exp_desc),
            ("1024xi32", lut_i32),
            (f"{w2_scales.size}xi8", w2_scales),
            (f"{w2_col_off.size}xi32", w2_col_off),
            (f"{w2_stream.size}xi32", w2_stream),
            (f"{slot_out_init.size}xf32", slot_out_init),
        ],
        output_binding=8,
        output_count=slot_out_init.size,
    ).reshape(n_tokens, n_slots * k_split, 768)

    lat_out_init = np.zeros((n_tokens, 768), dtype=np.float32)
    got = _run_loom(
        KERNELS_DIR / "nc16_tans_mxfp4.loom",
        root="nc16_tans_mxfp4_w2_combine",
        wg_count=(3, n_tokens, 1),
        input_values=[f"i32={n_slots * k_split}"],
        input_buffers=[(f"{slot_out.size}xf32", slot_out), (f"{lat_out_init.size}xf32", lat_out_init)],
        output_binding=1,
        output_count=lat_out_init.size,
    ).reshape(n_tokens, 768)

    expected = np.zeros((n_tokens, 768), dtype=np.float32)
    for s in range(n_slots):
        na = n_alives[s]
        nb2 = (na + 31) // 32
        expected[0] += top_w[0, s] * (w2_refs[s] @ h_in[0, s, : nb2 * 32])

    err = float(np.max(np.abs(got - expected)))
    assert err <= 1e-3, f"MXFP4 w2_zskip max_err={err} > 1e-3"
    print(f"[PASS] test_tans_mxfp4_w2_zskip_exact (84% zero sparsity, max_err={err:.3e})")


def test_tans_mxfp4_w2_raw_zskip_exact() -> None:
    """Verify raw K-major column-contiguous MXFP4 w2 zero-skip (v3 W2_RAW_KM).

    Original-column space with real dead-column structure: h is [T, S, 4096]
    in original order (dead columns exactly 0.0), the u16 alive-rank table maps
    each original column to its 384 B raw nibble run, and the result must match
    the dense fp32 w2 reference (kernel scale convention: doubled kvalues x
    ggml-half E8M0 == true MXFP4 value).
    """
    rng = np.random.default_rng(778)
    n_experts = 10
    n_slots = 10
    n_tokens = 1
    k_split = 32
    n_alives = [256, 320, 192, 288, 256, 384, 224, 320, 256, 352]

    def e8m0_half_vec(sc: np.ndarray) -> np.ndarray:
        sc = sc.astype(np.uint32)
        bits = np.where(sc < 2, np.uint32(0x00200000) << sc, (sc - 1) << 23)
        return bits.view(np.float32)

    exp_desc = np.zeros((n_experts, 8), dtype=np.int32)
    scales_list, rank_list, raw_list, w2_refs, alive_list = [], [], [], [], []
    rank_base = raw_base = scales_base = 0

    for e in range(n_experts):
        na = n_alives[e]
        alive_idx = np.sort(rng.choice(4096, size=na, replace=False))
        alive_mask = np.zeros(4096, dtype=bool)
        alive_mask[alive_idx] = True
        bm = np.packbits(alive_mask.astype(np.uint8), bitorder="little").view(np.uint64)
        nibs_c = rng.integers(0, 16, size=(768, na), dtype=np.uint8)
        nibs_c[nibs_c == 8] = 0  # -0.0 canonicalized away at pack time
        sc2 = rng.choice([120, 121, 118, 125], size=(768, 128), p=[0.5, 0.4, 0.05, 0.05]).astype(np.uint8)
        sc_km, col_rank, raw = ref.pack_mxfp4_w2_raw_km(nibs_c, sc2, alive_bitmap=bm)
        # dense fp32 ref in original column order
        w2_full = np.zeros((768, 4096), dtype=np.float32)
        d = e8m0_half_vec(sc2[:, alive_idx // 32])  # [768, na]
        w2_full[:, alive_idx] = ref.KVALUES_MXFP4[nibs_c] * d
        exp_desc[e] = [4096, 0, 0, 0, rank_base, raw_base, scales_base, 0]
        scales_list.append(sc_km)
        rank_list.append(col_rank)
        raw_list.append(raw)
        w2_refs.append(w2_full)
        alive_list.append(alive_idx)
        rank_base += 4096
        raw_base += len(raw)
        scales_base += 128

    w2_scales = np.concatenate(scales_list, axis=0)
    w2_rank = np.concatenate(rank_list, axis=0)
    w2_raw = np.concatenate(raw_list, axis=0)

    # 84% exact zeros among alive columns (ReLU^2 distribution), original order
    h_in = np.zeros((n_tokens, n_slots, 4096), dtype=np.float32)
    top_ids = np.arange(n_slots, dtype=np.int32).reshape(1, n_slots)
    top_w = rng.uniform(0.05, 0.2, size=(n_tokens, n_slots)).astype(np.float32)
    top_w /= top_w.sum(axis=-1, keepdims=True)
    for s in range(n_slots):
        na = n_alives[s]
        mask = rng.random(na) >= 0.84
        vals = rng.uniform(0.1, 4.0, size=na).astype(np.float32)
        h_in[0, s, alive_list[s]] = np.where(mask, vals, 0.0)

    slot_out_init = np.zeros((n_tokens, n_slots * k_split, 768), dtype=np.float32)
    slot_out = _run_loom(
        KERNELS_DIR / "nc16_tans_mxfp4.loom",
        root="nc16_tans_mxfp4_w2_raw_zskip",
        wg_count=(k_split, n_slots, n_tokens),
        input_values=[
            f"i32={n_experts}",
            f"i32={scales_base}",
            f"i32={rank_base}",
            f"i32={len(w2_raw)}",
        ],
        input_buffers=[
            (f"{h_in.size}xf32", h_in),
            (f"{top_ids.size}xi32", top_ids),
            (f"{top_w.size}xf32", top_w),
            (f"{exp_desc.size}xi32", exp_desc),
            ("16xi32", ref.KVALUES_MXFP4_I32),
            (f"{w2_scales.size}xi8", w2_scales),
            (f"{w2_rank.size}xi16", w2_rank),
            (f"{w2_raw.size}xi8", w2_raw),
            (f"{slot_out_init.size}xf32", slot_out_init),
        ],
        output_binding=8,
        output_count=slot_out_init.size,
    ).reshape(n_tokens, n_slots * k_split, 768)

    lat_out_init = np.zeros((n_tokens, 768), dtype=np.float32)
    got = _run_loom(
        KERNELS_DIR / "nc16_tans_mxfp4.loom",
        root="nc16_tans_mxfp4_w2_combine",
        wg_count=(3, n_tokens, 1),
        input_values=[f"i32={n_slots * k_split}"],
        input_buffers=[(f"{slot_out.size}xf32", slot_out), (f"{lat_out_init.size}xf32", lat_out_init)],
        output_binding=1,
        output_count=lat_out_init.size,
    ).reshape(n_tokens, 768)

    expected = np.zeros((n_tokens, 768), dtype=np.float32)
    for s in range(n_slots):
        expected[0] += top_w[0, s] * (w2_refs[s] @ h_in[0, s])

    err = float(np.max(np.abs(got - expected)))
    assert err <= 1e-3, f"MXFP4 raw w2_zskip max_err={err} > 1e-3"
    print(f"[PASS] test_tans_mxfp4_w2_raw_zskip_exact (84% zero sparsity, max_err={err:.3e})")


def test_tans_bf16_w2_zskip_exact() -> None:
    """Verify K-major exact ReLU^2 zero-skip BF16 w2 at 80% zero sparsity matches dense w2."""
    rng = np.random.default_rng(888)
    n, k, n_tokens = 1536, 256, 1  # n_tiles = 2
    n_tiles = n // 768
    k_split = 8
    w_bf16 = ref.f32_to_bf16_u16(rng.normal(0.0, 0.1, size=(n, k)).astype(np.float32))
    w_exact = ref.bf16_u16_to_f32(w_bf16)

    lut_i32, col_off, stream_i32, sm_i32, _ = ref.pack_tans_bf16_w2_zskip(w_bf16)
    mask = rng.random((n_tokens, k)) >= 0.80
    x = np.where(mask, rng.uniform(0.1, 3.0, size=(n_tokens, k)).astype(np.float32), 0.0).astype(np.float32)

    partial_init = np.zeros((n_tokens, k_split, n), dtype=np.float32)
    partial = _run_loom(
        KERNELS_DIR / "nc16_tans_bf16.loom",
        root="nc16_tans_bf16_w2_zskip",
        wg_count=(n_tiles, k_split, n_tokens),
        input_values=[f"i32={k}", f"i32={len(stream_i32)}"],
        input_buffers=[
            (f"{x.size}xf32", x),
            ("1024xi32", lut_i32),
            (f"{col_off.size}xi32", col_off),
            (f"{len(stream_i32)}xi32", stream_i32),
            (f"{sm_i32.size}xi32", sm_i32),
            (f"{partial_init.size}xf32", partial_init),
        ],
        output_binding=5,
        output_count=partial_init.size,
    ).reshape(n_tokens, k_split, n)

    y_init = np.zeros((n_tokens, n), dtype=np.float32)
    got = _run_loom(
        KERNELS_DIR / "nc16_tans_bf16.loom",
        root="nc16_tans_bf16_w2_zskip_combine",
        wg_count=((n + 255) // 256, n_tokens, 1),
        input_values=[f"i32={n}", f"i32={k_split}", "i32=0"],
        input_buffers=[(f"{partial.size}xf32", partial), (f"{y_init.size}xf32", y_init)],
        output_binding=1,
        output_count=y_init.size,
    ).reshape(n_tokens, n)

    expected = x @ w_exact.T
    err = float(np.max(np.abs(got - expected)))
    assert err <= 1e-3, f"BF16 w2_zskip max_err={err} > 1e-3"
    print(f"[PASS] test_tans_bf16_w2_zskip_exact (80% zero sparsity, max_err={err:.3e})")


def _parse_binding_i32(stdout: str, binding_idx: int, count: int) -> np.ndarray:
    """Parse binding[binding_idx] int32 values from loom-run stdout."""
    marker = f"binding[{binding_idx}]: hal.buffer_view"
    idx = stdout.find(marker)
    assert idx != -1, f"Missing {marker} in loom-run output:\n{stdout[:500]}"
    rest = stdout[idx + len(marker) :].lstrip()
    end_idx = rest.find("binding[")
    chunk = rest if end_idx == -1 else rest[:end_idx]
    eq_pos = chunk.find("=")
    assert eq_pos != -1, f"Missing '=' in binding chunk: {chunk[:200]}"
    vals_str = chunk[eq_pos + 1 :].replace("...", " ").replace("[", " ").replace("]", " ")
    vals = np.fromstring(vals_str, sep=" ", dtype=np.int32)
    assert len(vals) == count, f"Expected {count} ints, got {len(vals)} (chunk={chunk[:200]})"
    return vals


def _run_loom_multi(
    loom_file: Path,
    root: str,
    wg_count: tuple[int, int, int],
    input_values: list[str],
    input_buffers: list[tuple[str, np.ndarray]],
    output_specs: list[tuple[int, int, str]],
    sanitizer: str = "all",
) -> list[np.ndarray]:
    max_el = max(c for _, c, _ in output_specs)
    with tempfile.TemporaryDirectory(prefix="nc16_multi_") as tmp:
        tmp_path = Path(tmp)
        cmd = [
            str(LOOM_RUN),
            str(loom_file),
            "--device=rdna",
            f"--root={root}",
            f"--sanitizer={sanitizer}",
            f"--workgroup-count={wg_count[0]},{wg_count[1]},{wg_count[2]}",
            f"--output-max-element-count={max(max_el + 16, 1024)}",
        ]
        for iv in input_values:
            cmd.append(f"--kernel-input-value={iv}")
        for bi, (spec, arr) in enumerate(input_buffers):
            bin_path = tmp_path / f"b{bi}.bin"
            np.ascontiguousarray(arr).tofile(bin_path)
            cmd.append(f"--kernel-input-buffer={spec}=@{bin_path}")
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise AssertionError(
                f"loom-run failed (rc={proc.returncode}) for {root}:\n"
                f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
            )
        outs = []
        for bi, cnt, kind in output_specs:
            if kind == "i32":
                outs.append(_parse_binding_i32(proc.stdout, bi, cnt))
            else:
                outs.append(_parse_binding_f32(proc.stdout, bi, cnt))
        return outs


def test_lm_head_cs_real_weights_exact_topk() -> None:
    """Verify exact 0.0 top-1 & top-5 parity of nc16_lm_head_cs.loom on real
    NemoChonk-Nano output.weight rows on live gfx1151 (--sanitizer=all).
    """
    import json, struct

    model_dir = Path(
        "/home/q/Downloads/NemoChonk-Nano-95B-A7B-MXFP4/"
        "NemoChonk.2026.Nano.95BA7B.MXFP4-MiSTRAL"
    )
    v_sub, k = 4096, 3072
    w_bf16 = None
    for fn in sorted(os.listdir(model_dir)):
        if not fn.endswith(".safetensors"):
            continue
        p = model_dir / fn
        with open(p, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen))
        if "output.weight" in hdr:
            o0, _ = hdr["output.weight"]["data_offsets"]
            with open(p, "rb") as f:
                f.seek(8 + hlen + o0)
                raw = f.read(v_sub * k * 2)
            w_bf16 = np.frombuffer(raw, dtype=np.uint16).reshape(v_sub, k).copy()
            break
    assert w_bf16 is not None, "output.weight not found"
    w_f32 = ref.bf16_u16_to_f32(w_bf16)

    # Pack BOTH Q4_G128 screen buffers AND exact tANS-BF16 output.weight buffers
    q4_nib, q4_scale, rad_f32 = ref.pack_lm_head_cs_q4(w_bf16)
    lut_i32, row_meta, stream_i32, sm_i8, _ = ref.pack_tans_bf16_matrix(w_bf16)

    # Construct a realistic hidden state aligned with 5 distinct rows (top-5 margin)
    rng = np.random.default_rng(2026)
    x = rng.normal(0.0, 1.0, size=(1, k)).astype(np.float32)
    x /= np.linalg.norm(x)
    # Plant clear top-5 winners so realistic pruning (>95%) and exact top-5 are verified
    planted = [137, 1029, 2411, 3100, 3997]
    for rank_i, r_idx in enumerate(planted):
        w_unit = w_f32[r_idx] / np.linalg.norm(w_f32[r_idx])
        x[0] += (0.55 - 0.04 * rank_i) * w_unit
    x = (x / np.linalg.norm(x) * 45.0).astype(np.float32)

    exact_logits = (x @ w_f32.T)[0]
    exact_top5_ids = np.argsort(-exact_logits)[:5]
    exact_top5_vals = exact_logits[exact_top5_ids]

    n_shards = 32  # 4096 / 64 = 64 wave64 groups -> 2 groups/WG
    max_surv = 2048
    cs_loom = KERNELS_DIR / "nc16_lm_head_cs.loom"

    # Stage 1: Fused prep + Q4_G128 Cauchy-Schwarz screen (inline ||x||_2 & zero surv_cnt)
    ub_out, shard_ids, shard_q, sc_init, ov_init = _run_loom_multi(
        cs_loom,
        root="nc16_lm_head_cs_screen",
        wg_count=(n_shards, 1, 1),
        input_values=[f"i32={v_sub}", f"i32={k}"],
        input_buffers=[
            (f"{x.size}xf32", x),
            (f"{q4_nib.size}xi32", q4_nib),
            (f"{q4_scale.size}xf16", q4_scale),
            (f"{rad_f32.size}xf32", rad_f32),
            (f"{v_sub}xf32", np.zeros(v_sub, dtype=np.float32)),
            (f"{n_shards}xi32", np.zeros(n_shards, dtype=np.int32)),
            (f"{n_shards}xf32", np.zeros(n_shards, dtype=np.float32)),
            ("1xi32", np.ones(1, dtype=np.int32)),
            ("1xi32", np.ones(1, dtype=np.int32)),
        ],
        output_specs=[
            (4, v_sub, "f32"),
            (5, n_shards, "i32"),
            (6, n_shards, "f32"),
            (7, 1, "i32"),
            (8, 1, "i32"),
        ],
    )
    assert int(sc_init[0]) == 0 and int(ov_init[0]) == 0
    # Mathematical Cauchy-Schwarz soundness check on EVERY row: ub[r] >= exact_logits[r]!
    assert np.all(ub_out >= exact_logits - 1e-4), (
        f"Cauchy-Schwarz upper bound violated! min(ub-exact)={float(np.min(ub_out - exact_logits)):.3e}"
    )

    # Stage 2: Fused 1-WG exact tANS-BF16 eval of best <=64 shard winners + top-1 tau
    shard_logits64, tau_top1 = _run_loom_multi(
        cs_loom,
        root="nc16_lm_head_cs_eval_tau",
        wg_count=(1, 1, 1),
        input_values=[f"i32={v_sub}", f"i32={k}", f"i32={len(stream_i32)}", f"i32={n_shards}", "f32=-1e-4"],
        input_buffers=[
            (f"{x.size}xf32", x),
            ("1024xi32", lut_i32),
            (f"{v_sub}x3xi32", row_meta),
            (f"{len(stream_i32)}xi32", stream_i32),
            (f"{sm_i8.size}xi8", sm_i8),
            (f"{n_shards}xi32", shard_ids),
            (f"{n_shards}xf32", shard_q),
            ("64xf32", np.zeros(64, dtype=np.float32)),
            ("1xf32", np.zeros(1, dtype=np.float32)),
        ],
        output_specs=[(7, 64, "f32"), (8, 1, "f32")],
    )

    # Verify BOTH top-1 (fused tau_top1) AND top-5 (5th largest shard logit - 1e-4)
    tau_top5 = np.array([float(np.sort(shard_logits64[: min(64, n_shards)])[-5]) - 1e-4], dtype=np.float32)

    for mode_name, tau_arr, check_k in [("top-1", tau_top1, 1), ("top-5", tau_top5, 5)]:
        surv_cnt, surv_ids, ov_flag = _run_loom_multi(
            cs_loom,
            root="nc16_lm_head_cs_collect",
            wg_count=(64, 1, 1),
            input_values=[f"i32={v_sub}", f"i32={max_surv}"],
            input_buffers=[
                (f"{v_sub}xf32", ub_out),
                ("1xf32", tau_arr),
                ("1xi32", np.zeros(1, dtype=np.int32)),
                (f"{max_surv}xi32", np.zeros(max_surv, dtype=np.int32)),
                ("1xi32", np.zeros(1, dtype=np.int32)),
            ],
            output_specs=[(2, 1, "i32"), (3, max_surv, "i32"), (4, 1, "i32")],
        )
        assert int(ov_flag[0]) == 0
        ns = int(surv_cnt[0])
        prune_pct = (1.0 - ns / v_sub) * 100.0
        assert ns >= check_k and prune_pct >= 95.0, f"{mode_name}: ns={ns}, prune={prune_pct:.2f}%"

        # Stage 4: Exact tANS-BF16 evaluation on surviving shortlist ONLY!
        short_logits = _run_loom(
            cs_loom,
            root="nc16_lm_head_cs_tans_eval_ids",
            wg_count=((max_surv + 63) // 64, 1, 1),
            input_values=[f"i32={v_sub}", f"i32={k}", f"i32={len(stream_i32)}", f"i32={max_surv}"],
            input_buffers=[
                (f"{x.size}xf32", x),
                ("1024xi32", lut_i32),
                (f"{v_sub}x3xi32", row_meta),
                (f"{len(stream_i32)}xi32", stream_i32),
                (f"{sm_i8.size}xi8", sm_i8),
                (f"{max_surv}xi32", surv_ids),
                ("1xi32", surv_cnt),
                (f"{max_surv}xf32", np.zeros(max_surv, dtype=np.float32)),
            ],
            output_binding=7,
            output_count=max_surv,
        )[:ns]
        active_ids = surv_ids[:ns]
        order = np.argsort(-short_logits)[:check_k]
        got_ids = active_ids[order]
        got_vals = short_logits[order]
        assert np.array_equal(got_ids, exact_top5_ids[:check_k]), (
            f"{mode_name} ID mismatch: got {got_ids} vs exact {exact_top5_ids[:check_k]}"
        )
        max_val_err = float(np.max(np.abs(got_vals - exact_top5_vals[:check_k])))
        assert max_val_err <= 1e-4, f"{mode_name} logit err={max_val_err}"
        print(
            f"[PASS] test_lm_head_cs_real_weights ({mode_name}): "
            f"survivors={ns}/{v_sub} (pruned {prune_pct:.2f}%), "
            f"exact ID match=100%, logit_err={max_val_err:.3e}"
        )


def main() -> int:
    tests = [
        test_compile_all_kernels_gfx1151,
        test_tans_bf16_decode_bit_exact,
        test_tans_bf16_gemv_parity,
        test_tans_mxfp4_decode_bit_exact,
        test_tans_mxfp4_moe_10expert_variable_nalive,
        test_abliterate_gated_and_norm_preserving,
        test_tans_mxfp4_w2_zskip_exact,
        test_tans_mxfp4_w2_raw_zskip_exact,
        test_tans_bf16_w2_zskip_exact,
        test_lm_head_cs_real_weights_exact_topk,
    ]
    for fn in tests:
        fn()
    print(f"ALL {len(tests)}/{len(tests)} TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
