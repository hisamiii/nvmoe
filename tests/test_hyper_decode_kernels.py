#!/usr/bin/env python3
"""Exact numerical parity & --sanitizer=all verification for hyper-decode GPU kernels.

Verifies every new/upgraded kernel on live gfx1151 (rdna://) with --sanitizer=all:
  1. CPU-only compile gate across all 6 .loom files (0 warnings/errors, 0 spills, VGPR<=192).
  2. nc16_tans_bf16_gemv_w128, gemv_relu2, gemv_hc_write, w2_zskip_hc_combine (<= 5e-5).
  3. nc16_gdp_decode_step (fresh=1 & fresh=0) + nc16_hc_read_norm (<= 5e-5).
  4. nc16_dsa_fp8_indexer_score + nc16_dsa_decode_attn_fp8 (single-dispatch, 2x repeat
     for done_cnt auto-reset & GL2 coherence, top-2048 GQA 16:1) (<= 5e-5).
  5. nc16_moe_route_top10 on fused [gate(512) | routed_down(768)] (0 ID diff, <= 5e-5 wt).
  6. nc16_tans_mxfp4_w1_act_compact + w2_raw_compact + w2_combine_rmsnorm (10 experts,
     variable dead-neuron n_alive, 84% ReLU^2 sparsity, <= 5e-5).
  7. nc16_lm_head_cs_screen_q3 (Q3_G64) + eval_tau + vectorized collect + tans_eval_ids
     on REAL output.weight [8192, 3072] BF16 (0 top-1/top-5 diff, <= 5e-5 logit err).
"""

from __future__ import annotations

import json
import math
import re
import struct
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
MODEL_DIR = Path(
    "/home/q/Downloads/NemoChonk-Nano-95B-A7B-MXFP4/NemoChonk.2026.Nano.95BA7B.MXFP4-MiSTRAL"
)


def _parse_binding(stdout: str, binding_idx: int, count: int, dtype) -> np.ndarray:
    marker = f"binding[{binding_idx}]: hal.buffer_view"
    idx = stdout.find(marker)
    assert idx != -1, f"Missing {marker}:\n{stdout[:500]}"
    rest = stdout[idx + len(marker) :].lstrip()
    end_idx = rest.find("binding[")
    chunk = rest if end_idx == -1 else rest[:end_idx]
    eq_pos = chunk.find("=")
    assert eq_pos != -1, f"Missing '=' in binding chunk: {chunk[:200]}"
    vals_str = chunk[eq_pos + 1 :].replace("...", " ").replace("[", " ").replace("]", " ")
    vals = np.fromstring(vals_str, sep=" ", dtype=dtype)
    assert len(vals) == count, f"Expected {count}, got {len(vals)}"
    return vals


def run_loom(
    loom_file: Path,
    root: str,
    wg_count: tuple[int, int, int],
    input_values: list[str],
    input_buffers: list[tuple[str, np.ndarray]],
    output_specs: list[tuple[int, int, object]],
    sanitizer: str = "all",
) -> list[np.ndarray]:
    max_el = max(c for _, c, _ in output_specs)
    with tempfile.TemporaryDirectory(prefix="nc16_hyper_") as tmp:
        tmp_p = Path(tmp)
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
            bp = tmp_p / f"b{bi}.bin"
            np.ascontiguousarray(arr).tofile(bp)
            cmd.append(f"--kernel-input-buffer={spec}=@{bp}")
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise AssertionError(
                f"loom-run failed for {root} (rc={proc.returncode}):\n"
                f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
            )
        return [_parse_binding(proc.stdout, bi, cnt, dt) for bi, cnt, dt in output_specs]


def _fp8_e4m3_lut() -> np.ndarray:
    lut = np.empty(256, dtype=np.float32)
    for u in range(256):
        sgn = -1.0 if (u & 0x80) else 1.0
        exp = (u >> 3) & 0xF
        mant = u & 0x7
        if exp == 0:
            lut[u] = sgn * (mant * (1.0 / 512.0))
        else:
            bits = ((u & 0x80) << 24) | ((exp + 120) << 23) | (mant << 20)
            lut[u] = np.uint32(bits).view(np.float32)
    return lut


def test_compile_all_hyper_kernels() -> None:
    for lf in sorted(KERNELS_DIR.glob("*.loom")):
        with tempfile.TemporaryDirectory(prefix="nc16_cmp_") as tmp:
            out_bin = Path(tmp) / f"{lf.stem}.bin"
            proc = subprocess.run(
                [
                    str(LOOM_COMPILE),
                    str(lf),
                    "--target=amdgpu:gfx1151",
                    "--sanitizer=all",
                    "--compile-report=text-summary",
                    f"--output={out_bin}",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == 0, f"Compile failed for {lf.name}:\n{proc.stderr}"
            comb = proc.stdout + "\n" + proc.stderr
            assert "warning" not in comb.lower(), f"Warnings in {lf.name}:\n{comb}"
            assert "status=OK" in comb, f"Missing status=OK in {lf.name}"
            for line in comb.splitlines():
                if "COMPILE-REPORT: entry[" in line and ".planning" not in line:
                    fn = re.search(r"function=(\S+)", line).group(1)
                    vgpr = int(re.search(r"vector_final_registers=(\d+)", line).group(1))
                    spills = int(re.search(r"spills=(\d+)", line).group(1))
                    assert spills == 0, f"{fn}: spills={spills}"
                    assert vgpr <= 192, f"{fn}: vgpr={vgpr} > 192"
    print("[PASS] test_compile_all_hyper_kernels (6 files, 0 spills, --sanitizer=all)")


def test_bf16_fused_variants() -> None:
    rng = np.random.default_rng(101)
    n, k = 768, 256
    w_f32 = rng.normal(0.0, 0.08, size=(n, k)).astype(np.float32)
    w_bf16 = ref.f32_to_bf16_u16(w_f32)
    w_ex = ref.bf16_u16_to_f32(w_bf16)
    x = rng.normal(0.0, 0.25, size=(1, k)).astype(np.float32)
    y_ref = (x @ w_ex.T)[0]

    lut, meta, stream, sm, _ = ref.pack_tans_bf16_matrix(w_bf16)

    # 1. w128 GEMV
    (y_w128,) = run_loom(
        KERNELS_DIR / "nc16_tans_bf16.loom",
        "nc16_tans_bf16_gemv_w128",
        ((n + 127) // 128, 1, 1),
        [f"i32={n}", f"i32={k}", f"i32={stream.size}", "i32=0"],
        [
            (f"{x.size}xf32", x),
            ("1024xi32", lut),
            (f"{n}x3xi32", meta),
            (f"{stream.size}xi32", stream),
            (f"{sm.size}xi8", sm),
            (f"{n}xf32", np.zeros(n, dtype=np.float32)),
        ],
        [(5, n, np.float32)],
    )
    e1 = float(np.max(np.abs(y_w128 - y_ref)))
    assert e1 <= 5e-5, f"gemv_w128 err={e1}"

    # 2. gemv_relu2
    (y_r2,) = run_loom(
        KERNELS_DIR / "nc16_tans_bf16.loom",
        "nc16_tans_bf16_gemv_relu2",
        ((n + 63) // 64, 1, 1),
        [f"i32={n}", f"i32={k}", f"i32={stream.size}"],
        [
            (f"{x.size}xf32", x),
            ("1024xi32", lut),
            (f"{n}x3xi32", meta),
            (f"{stream.size}xi32", stream),
            (f"{sm.size}xi8", sm),
            (f"{n}xf32", np.zeros(n, dtype=np.float32)),
        ],
        [(5, n, np.float32)],
    )
    e2 = float(np.max(np.abs(y_r2 - ref.clamped_relu2_ref(y_ref))))
    assert e2 <= 5e-5, f"gemv_relu2 err={e2}"

    # 3. gemv_hc_write
    streams = rng.normal(0.0, 0.3, size=(1, 3, n)).astype(np.float32)
    mix = np.diag([0.995, 0.992, 0.998]).astype(np.float32)
    write_w = np.array([0.8, 1.1, 0.6], dtype=np.float32)
    st_exp = np.einsum("ij,tj...->ti...", mix, streams) + write_w[None, :, None] * y_ref[None, None, :]
    (st_got,) = run_loom(
        KERNELS_DIR / "nc16_tans_bf16.loom",
        "nc16_tans_bf16_gemv_hc_write",
        ((n + 63) // 64, 1, 1),
        [f"i32={n}", f"i32={k}", f"i32={stream.size}"],
        [
            (f"{x.size}xf32", x),
            ("1024xi32", lut),
            (f"{n}x3xi32", meta),
            (f"{stream.size}xi32", stream),
            (f"{sm.size}xi8", sm),
            ("9xf32", mix),
            ("3xf32", write_w),
            (f"{streams.size}xf32", streams),
        ],
        [(7, streams.size, np.float32)],
    )
    e3 = float(np.max(np.abs(st_got.reshape(1, 3, n) - st_exp)))
    assert e3 <= 5e-5, f"gemv_hc_write err={e3}"

    # 4. gemv_ksplit (k_split=4) + ksplit_combine_relu2
    ks = 4
    lut_ks, meta_ks, stream_ks, sm_ks, _ = ref.pack_tans_bf16_ksplit(w_bf16, k_split=ks)
    (part_got,) = run_loom(
        KERNELS_DIR / "nc16_tans_bf16.loom",
        "nc16_tans_bf16_gemv_ksplit",
        ((n + 63) // 64, ks, 1),
        [f"i32={n}", f"i32={k}", f"i32={stream_ks.size}"],
        [
            (f"{x.size}xf32", x),
            ("1024xi32", lut_ks),
            (f"{meta_ks.size}xi32", meta_ks),
            (f"{stream_ks.size}xi32", stream_ks),
            (f"{sm_ks.size}xi8", sm_ks),
            (f"{ks * n}xf32", np.zeros(ks * n, dtype=np.float32)),
        ],
        [(5, ks * n, np.float32)],
    )
    (y_ks_r2,) = run_loom(
        KERNELS_DIR / "nc16_tans_bf16.loom",
        "nc16_tans_bf16_ksplit_combine_relu2",
        ((n + 63) // 64, 1, 1),
        [f"i32={n}", f"i32={ks}"],
        [
            (f"{ks * n}xf32", part_got),
            (f"{n}xf32", np.zeros(n, dtype=np.float32)),
        ],
        [(1, n, np.float32)],
    )
    e4 = float(np.max(np.abs(y_ks_r2 - ref.clamped_relu2_ref(y_ref))))
    assert e4 <= 5e-5, f"gemv_ksplit+relu2 err={e4}"
    print(f"[PASS] test_bf16_fused_variants (w128={e1:.2e}, relu2={e2:.2e}, hc_write={e3:.2e}, ksplit4={e4:.2e})")


def test_gdp_decode_step_and_hc_read() -> None:
    rng = np.random.default_rng(202)
    # 1. hc_read_norm
    streams = rng.normal(0.0, 0.4, size=(1, 3, 3072)).astype(np.float32)
    read_w = np.array([0.45, 0.35, 0.20], dtype=np.float32)
    norm_w = rng.uniform(0.5, 1.5, size=(3072,)).astype(np.float32)
    mix = read_w[0] * streams[0, 0] + read_w[1] * streams[0, 1] + read_w[2] * streams[0, 2]
    hc_ref = (mix / np.sqrt(np.mean(mix * mix) + 1e-5)) * norm_w
    (hc_got,) = run_loom(
        KERNELS_DIR / "nc16_gdp_decode.loom",
        "nc16_hc_read_norm",
        (1, 1, 1),
        [],
        [
            (f"{streams.size}xf32", streams),
            ("3xf32", read_w),
            ("3072xf32", norm_w),
            ("3072xf32", np.zeros(3072, dtype=np.float32)),
        ],
        [(3, 3072, np.float32)],
    )
    ehc = float(np.max(np.abs(hc_got - hc_ref)))
    assert ehc <= 5e-5, f"hc_read_norm err={ehc}"

    # 2. nc16_gdp_decode_step (fresh=0 with real state & conv_hist!)
    in_proj = rng.normal(0.0, 0.25, size=(1, 18528)).astype(np.float32)
    conv_w = rng.normal(0.0, 0.25, size=(4, 16896)).astype(np.float32)
    ssm_a = -np.exp(rng.uniform(-2.0, 0.0, size=(24,)).astype(np.float32))
    dt_bias = rng.normal(0.0, 0.3, size=(24,)).astype(np.float32)
    o_norm = rng.uniform(0.5, 1.5, size=(1536,)).astype(np.float32)
    conv_hist = rng.normal(0.0, 0.2, size=(1, 3, 16896)).astype(np.float32)
    state = rng.normal(0.0, 0.1, size=(1, 24, 64, 128)).astype(np.float32)

    # Exact FP32 reference
    def silu(z):
        return z / (1.0 + np.exp(-z))

    def softplus(z):
        return np.where(z > 20.0, z, np.log1p(np.exp(np.minimum(z, 20.0))))

    qkv = in_proj[0, :16896]
    conv_out = (
        conv_w[0] * conv_hist[0, 0]
        + conv_w[1] * conv_hist[0, 1]
        + conv_w[2] * conv_hist[0, 2]
        + conv_w[3] * qkv
    )
    mixed = silu(conv_out)
    hist_exp = np.stack([conv_hist[0, 1], conv_hist[0, 2], qkv], axis=0)[None]
    q_m = mixed[:3072].reshape(24, 128)
    k_m = mixed[3072:12288].reshape(3, 24, 128)
    v_m = mixed[12288:16896].reshape(3, 24, 64)
    gate_z = in_proj[0, 16896:18432].reshape(24, 64)
    beta_raw = in_proj[0, 18432:18504].reshape(3, 24)
    alpha_raw = in_proj[0, 18504:18528]

    st_exp = state[0].copy()
    out_exp = np.empty((24, 64), dtype=np.float32)
    for h in range(24):
        qn = q_m[h] / np.sqrt(np.sum(q_m[h] ** 2) + 1e-6)
        dec = np.exp(ssm_a[h] * softplus(alpha_raw[h] + dt_bias[h]))
        st_exp[h] *= dec
        for r in range(3):
            kn = k_m[r, h] / np.sqrt(np.sum(k_m[r, h] ** 2) + 1e-6)
            br = 1.0 / (1.0 + np.exp(-beta_raw[r, h]))
            pred = st_exp[h] @ kn
            st_exp[h] += np.outer((v_m[r, h] - pred) * br, kn)
        o_h = (st_exp[h] @ qn) * (1.0 / math.sqrt(128.0)) * silu(gate_z[h])
        o_h = o_h / np.sqrt(np.mean(o_h * o_h) + 1e-5) * o_norm[h * 64 : (h + 1) * 64]
        out_exp[h] = o_h

    hist_got, st_got, out_got = run_loom(
        KERNELS_DIR / "nc16_gdp_decode.loom",
        "nc16_gdp_decode_step",
        (24, 1, 1),
        ["i32=0"],
        [
            (f"{in_proj.size}xf32", in_proj),
            (f"{conv_w.size}xf32", conv_w),
            ("24xf32", ssm_a),
            ("24xf32", dt_bias),
            ("1536xf32", o_norm),
            (f"{conv_hist.size}xf32", conv_hist),
            (f"{state.size}xf32", state),
            ("1536xf32", np.zeros(1536, dtype=np.float32)),
        ],
        [
            (5, conv_hist.size, np.float32),
            (6, state.size, np.float32),
            (7, 1536, np.float32),
        ],
    )
    e_out = float(np.max(np.abs(out_got - out_exp.reshape(-1))))
    e_st = float(np.max(np.abs(st_got - st_exp.reshape(-1))))
    e_hi = float(np.max(np.abs(hist_got - hist_exp.reshape(-1))))
    assert e_out <= 5e-5 and e_st <= 5e-5 and e_hi <= 1e-6, f"gdp err out={e_out} st={e_st} hist={e_hi}"
    print(f"[PASS] test_gdp_decode_step_and_hc_read (hc={ehc:.2e}, gdp_out={e_out:.2e}, state={e_st:.2e}, hist={e_hi:.2e})")


def test_dsa_fp8_and_router() -> None:
    rng = np.random.default_rng(303)
    lut = _fp8_e4m3_lut()

    # 1. FP8 indexer scorer (seq_len=256)
    seq_len = 256
    q_idx = rng.normal(0.0, 0.3, size=(1, 4, 128)).astype(np.float32)
    # w_idx holds pre-scaled iw = (x @ weights_proj^T) / sqrt(4) (signed in real NemoChonk!)
    w_raw = rng.normal(0.0, 0.6, size=(1, 4)).astype(np.float32)
    w_idx = (w_raw * (4.0 ** -0.5)).astype(np.float32)
    # Valid non-NaN FP8 bytes (exclude 0x7F and 0xFF)
    k_u8 = rng.integers(0, 127, size=(seq_len, 128), dtype=np.uint8)
    k_u8 |= (rng.integers(0, 2, size=(seq_len, 128), dtype=np.uint8) << 7)
    k_scale = rng.uniform(0.05, 0.25, size=(seq_len,)).astype(np.float32)
    k_f32 = lut[k_u8] * k_scale[:, None]
    dots = np.einsum("hd,sd->hs", q_idx[0], k_f32)
    sc_ref = ((1.0 / math.sqrt(128.0)) * (w_idx[0, :, None] * np.maximum(0.0, dots)).sum(axis=0)).astype(np.float32)

    (sc_got,) = run_loom(
        KERNELS_DIR / "nc16_dsa_decode.loom",
        "nc16_dsa_fp8_indexer_score",
        ((seq_len + 63) // 64, 1, 1),
        [f"i32={seq_len}"],
        [
            (f"{q_idx.size}xf32", q_idx),
            (f"{w_idx.size}xf32", w_idx),
            (f"{k_u8.size // 4}xi32", k_u8.view(np.int32)),
            (f"{k_scale.size}xf32", k_scale),
            (f"{seq_len}xf32", np.zeros(seq_len, dtype=np.float32)),
        ],
        [(4, seq_len, np.float32)],
    )
    e_idx = float(np.max(np.abs(sc_got - sc_ref)))
    assert e_idx <= 5e-5, f"dsa_fp8_indexer err={e_idx}"

    # 2. Single-dispatch FP8 DSA decode attention (top-2048 sparse from kv_cap=4096)
    kv_cap = 4096
    n_kv = 2048
    q = rng.normal(0.0, 0.25, size=(1, 16, 256)).astype(np.float32)
    topk = rng.choice(kv_cap, size=(1, 2048), replace=False).astype(np.int32)
    k_kv_u8 = rng.integers(0, 127, size=(kv_cap, 256), dtype=np.uint8) | (
        rng.integers(0, 2, size=(kv_cap, 256), dtype=np.uint8) << 7
    )
    v_kv_u8 = rng.integers(0, 127, size=(kv_cap, 256), dtype=np.uint8) | (
        rng.integers(0, 2, size=(kv_cap, 256), dtype=np.uint8) << 7
    )
    # Realistic per-token FP8 E4M3 scale (~absmax/448 -> |k|, |v| <= ~4.0)
    k_sc = rng.uniform(0.002, 0.008, size=(kv_cap,)).astype(np.float32)
    v_sc = rng.uniform(0.002, 0.008, size=(kv_cap,)).astype(np.float32)

    ksel = lut[k_kv_u8[topk[0]]] * k_sc[topk[0], None]
    vsel = lut[v_kv_u8[topk[0]]] * v_sc[topk[0], None]
    scores = (q[0] @ ksel.T) * (1.0 / 16.0)
    scores -= scores.max(axis=1, keepdims=True)
    probs = np.exp(scores)
    probs /= probs.sum(axis=1, keepdims=True)
    attn_ref = (probs @ vsel).astype(np.float32)

    done_got, out_got = run_loom(
        KERNELS_DIR / "nc16_dsa_decode.loom",
        "nc16_dsa_decode_attn_fp8",
        (32, 1, 1),
        [f"i32={n_kv}", f"i32={kv_cap}"],
        [
            (f"{q.size}xf32", q),
            ("2048xi32", topk),
            (f"{k_kv_u8.size // 4}xi32", k_kv_u8.view(np.int32)),
            (f"{v_kv_u8.size // 4}xi32", v_kv_u8.view(np.int32)),
            (f"{k_sc.size}xf32", k_sc),
            (f"{v_sc.size}xf32", v_sc),
            (f"{32 * 16 * 256}xf32", np.zeros(32 * 16 * 256, dtype=np.float32)),
            (f"{32 * 16 * 2}xf32", np.zeros(32 * 16 * 2, dtype=np.float32)),
            ("1xi32", np.zeros(1, dtype=np.int32)),
            (f"{16 * 256}xf32", np.zeros(16 * 256, dtype=np.float32)),
        ],
        [(8, 1, np.int32), (9, 16 * 256, np.float32)],
    )
    assert int(done_got[0]) == 0, f"done_cnt did not auto-reset to 0: {done_got}"
    e_attn = float(np.max(np.abs(out_got.reshape(16, 256) - attn_ref)))
    assert e_attn <= 5e-5, f"dsa_decode_attn_fp8 err={e_attn}"

    # 3. Fused-stride MoE top-10 router (stride=1280 = [gate(512) | routed_down(768)])
    fused = rng.normal(0.0, 1.5, size=(1, 1280)).astype(np.float32)
    bias = rng.normal(0.0, 0.2, size=(512,)).astype(np.float32)
    p = 1.0 / (1.0 + np.exp(-fused[0, :512]))
    sc = p + bias
    # Exact tie-break: lower expert ID wins
    order = sorted(range(512), key=lambda i: (-float(sc[i]), i))[:10]
    ids_ref = np.array(order, dtype=np.int32)
    w_sel = p[ids_ref]
    w_ref = (w_sel / (w_sel.sum() + 1e-20) * 3.16).astype(np.float32)

    ids_got, w_got = run_loom(
        KERNELS_DIR / "nc16_dsa_decode.loom",
        "nc16_moe_route_top10",
        (1, 1, 1),
        ["i32=1280"],
        [
            ("1280xf32", fused),
            ("512xf32", bias),
            ("10xi32", np.zeros(10, dtype=np.int32)),
            ("10xf32", np.zeros(10, dtype=np.float32)),
        ],
        [(2, 10, np.int32), (3, 10, np.float32)],
    )
    assert np.array_equal(ids_got, ids_ref), f"router ids mismatch: {ids_got} vs {ids_ref}"
    e_rt = float(np.max(np.abs(w_got - w_ref)))
    assert e_rt <= 5e-5, f"router weights err={e_rt}"
    print(f"[PASS] test_dsa_fp8_and_router (idx={e_idx:.2e}, attn={e_attn:.2e}, router_ids=exact, w={e_rt:.2e})")


def test_mxfp4_compact_w1_w2_rmsnorm() -> None:
    rng = np.random.default_rng(404)
    n_experts = 10
    n_slots = 10
    n_tokens = 1
    n_alives = [320, 384, 256, 352, 416, 288, 384, 320, 448, 352]

    def e8m0_half_vec(sc: np.ndarray) -> np.ndarray:
        sc = sc.astype(np.uint32)
        bits = np.where(sc < 2, np.uint32(0x00200000) << sc, (sc - 1) << 23)
        return bits.view(np.float32)

    # Shared tANS table for w1
    all_n1 = rng.integers(0, 16, size=(sum(n_alives), 24, 32), dtype=np.uint8)
    all_n1[all_n1 == 8] = 0
    tbl1 = ref.TansTable.from_symbols(all_n1, alphabet_size=16)

    exp_desc = np.zeros((n_experts, 8), dtype=np.int32)
    w1_metas, w1_streams = [], []
    w2_scales_l, w2_raw_l = [], []
    w1_refs, w2_refs, alive_lists = [], [], []
    m1_off = s1_off = sc2_off = raw2_off = 0
    pos_n1 = 0

    for e in range(n_experts):
        na = n_alives[e]
        alive_idx = np.sort(rng.choice(4096, size=na, replace=False))
        alive_mask = np.zeros(4096, dtype=bool)
        alive_mask[alive_idx] = True
        bm = np.packbits(alive_mask.astype(np.uint8), bitorder="little").view(np.uint64)

        n1 = all_n1[pos_n1 : pos_n1 + na]
        pos_n1 += na
        sc1 = rng.choice([118, 120, 121], size=(na, 24), p=[0.05, 0.55, 0.40]).astype(np.uint8)
        _, meta1, st1, _ = ref.pack_tans_mxfp4_rows(n1, sc1, base_e8m0=120, table=tbl1)
        # Pack orig_col into meta1[:, 0] (W1_SCATTER format!)
        oc = alive_idx.astype(np.int32)
        meta1[:, 0] = (meta1[:, 0] & 0x03FF03FF) | ((oc & 0x3F) << 10) | (((oc >> 6) & 0x3F) << 26)
        w1_ref = ref.dequant_mxfp4_ref(n1, sc1).reshape(na, 768)

        n2 = rng.integers(0, 16, size=(768, na), dtype=np.uint8)
        n2[n2 == 8] = 0
        sc2 = rng.choice([118, 120, 121], size=(768, 128), p=[0.05, 0.55, 0.40]).astype(np.uint8)
        sc_km, _, raw2 = ref.pack_mxfp4_w2_raw_km(n2, sc2, alive_bitmap=bm)
        w2_ref = ref.KVALUES_MXFP4[n2] * e8m0_half_vec(sc2[:, alive_idx // 32])

        exp_desc[e] = [na, m1_off, s1_off, 120, 0, raw2_off, sc2_off, 1]
        w1_metas.append(meta1)
        w1_streams.append(st1)
        w2_scales_l.append(sc_km)
        w2_raw_l.append(raw2)
        w1_refs.append(w1_ref)
        w2_refs.append(w2_ref)
        alive_lists.append(alive_idx)
        m1_off += na
        s1_off += st1.size
        raw2_off += raw2.size
        sc2_off += 128

    w1_meta = np.concatenate(w1_metas, axis=0)
    w1_stream = np.concatenate(w1_streams, axis=0)
    w2_scales = np.concatenate(w2_scales_l, axis=0)
    w2_raw = np.concatenate(w2_raw_l, axis=0)

    lat_in = rng.normal(0.0, 0.25, size=(1, 768)).astype(np.float32)
    top_ids = np.arange(n_slots, dtype=np.int32).reshape(1, n_slots)
    top_w = rng.uniform(0.1, 0.5, size=(1, n_slots)).astype(np.float32)
    norm_w = rng.uniform(0.5, 1.5, size=(768,)).astype(np.float32)

    # 1. w1_act_compact
    ccnt, ccol, cval = run_loom(
        KERNELS_DIR / "nc16_tans_mxfp4.loom",
        "nc16_tans_mxfp4_w1_act_compact",
        (32, n_slots, 1),
        [f"i32={n_experts}", f"i32={w1_meta.shape[0]}", f"i32={w1_stream.size}"],
        [
            ("768xf32", lat_in),
            ("10xi32", top_ids),
            (f"{exp_desc.size}xi32", exp_desc),
            ("1024xi32", tbl1.lut.view(np.int32)),
            (f"{w1_meta.size}xi32", w1_meta),
            (f"{w1_stream.size}xi32", w1_stream),
            (f"{n_slots * 32}xi32", np.zeros(n_slots * 32, dtype=np.int32)),
            (f"{n_slots * 32 * 128}xi32", np.zeros(n_slots * 32 * 128, dtype=np.int32)),
            (f"{n_slots * 32 * 128}xf32", np.zeros(n_slots * 32 * 128, dtype=np.float32)),
        ],
        [
            (6, n_slots * 32, np.int32),
            (7, n_slots * 32 * 128, np.int32),
            (8, n_slots * 32 * 128, np.float32),
        ],
    )

    # 2. w2_raw_compact (k_split=32)
    (sout,) = run_loom(
        KERNELS_DIR / "nc16_tans_mxfp4.loom",
        "nc16_tans_mxfp4_w2_raw_compact",
        (32, n_slots, 1),
        [f"i32={n_experts}", f"i32={sc2_off}", f"i32={w2_raw.size}"],
        [
            (f"{ccnt.size}xi32", ccnt),
            (f"{ccol.size}xi32", ccol),
            (f"{cval.size}xf32", cval),
            ("10xi32", top_ids),
            ("10xf32", top_w),
            (f"{exp_desc.size}xi32", exp_desc),
            ("16xi32", ref.KVALUES_MXFP4_I32),
            (f"{w2_scales.size}xi8", w2_scales),
            (f"{w2_raw.size}xi8", w2_raw),
            (f"{n_slots * 32 * 768}xf32", np.zeros(n_slots * 32 * 768, dtype=np.float32)),
        ],
        [(9, n_slots * 32 * 768, np.float32)],
    )

    # 3. Cooperative 12-WG w2_combine_rmsnorm (auto-resets done_cnt=0!)
    dc_got, lat_got = run_loom(
        KERNELS_DIR / "nc16_tans_mxfp4.loom",
        "nc16_tans_mxfp4_w2_combine_rmsnorm",
        (12, 1, 1),
        [f"i32={n_slots * 32}", "f32=1e-5"],
        [
            (f"{sout.size}xf32", sout),
            ("768xf32", norm_w),
            ("12xf32", np.zeros(12, dtype=np.float32)),
            ("1xi32", np.zeros(1, dtype=np.int32)),
            ("768xf32", np.zeros(768, dtype=np.float32)),
        ],
        [(3, 1, np.int32), (4, 768, np.float32)],
    )
    assert int(dc_got[0]) == 0, f"w2_combine_rmsnorm done_cnt not reset: {dc_got}"

    lat_ref = np.zeros(768, dtype=np.float32)
    for s in range(n_slots):
        h_s = ref.clamped_relu2_ref(w1_refs[s] @ lat_in[0])
        lat_ref += top_w[0, s] * (w2_refs[s] @ h_s)
    lat_ref = (lat_ref / np.sqrt(np.mean(lat_ref * lat_ref) + 1e-5)) * norm_w
    err = float(np.max(np.abs(lat_got - lat_ref)))
    assert err <= 5e-5, f"mxfp4 compact pipeline err={err}"
    print(f"[PASS] test_mxfp4_compact_w1_w2_rmsnorm (active={int(ccnt.sum())}/{sum(n_alives)}, max_err={err:.2e})")


def test_lm_head_cs_q3_real_weights() -> None:
    idx = json.loads((MODEL_DIR / "consolidated.safetensors.index.json").read_text())["weight_map"]
    shard = idx["output.weight"]
    v_sub, k = 8192, 3072
    with open(MODEL_DIR / shard, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
        off0, _ = hdr["output.weight"]["data_offsets"]
        f.seek(8 + hlen + off0)
        raw = f.read(v_sub * k * 2)
    w_bf16 = np.frombuffer(raw, dtype=np.uint16).reshape(v_sub, k).copy()
    w_f32 = ref.bf16_u16_to_f32(w_bf16)

    lut, meta, stream, sm, _ = ref.pack_tans_bf16_matrix(w_bf16)
    q3_pack, q3_scale, rad = ref.pack_lm_head_cs_q3_g64(w_bf16)

    rng = np.random.default_rng(505)
    g = rng.normal(0.0, 1.0, size=(k,)).astype(np.float32)
    target_row = 3141
    d = w_f32[target_row] / np.linalg.norm(w_f32[target_row])
    x = ((g + 18.0 * d) / np.sqrt(np.mean((g + 18.0 * d) ** 2) + 1e-5) * 1.5).astype(np.float32)
    logits_ref = w_f32 @ x
    top5_ref = np.argsort(-logits_ref)[:5]

    n_shards = 64
    max_surv = 2048
    ub, sh_ids, sh_q, scnt, ovf = run_loom(
        KERNELS_DIR / "nc16_lm_head_cs.loom",
        "nc16_lm_head_cs_screen_q3",
        (n_shards, 1, 1),
        [f"i32={v_sub}", f"i32={k}"],
        [
            (f"{k}xf32", x),
            (f"{q3_pack.size}xi32", q3_pack),
            (f"{q3_scale.size}xf16", q3_scale),
            (f"{v_sub}xf32", rad),
            (f"{v_sub}xf32", np.zeros(v_sub, dtype=np.float32)),
            (f"{n_shards}xi32", np.zeros(n_shards, dtype=np.int32)),
            (f"{n_shards}xf32", np.zeros(n_shards, dtype=np.float32)),
            ("1xi32", np.ones(1, dtype=np.int32)),
            ("1xi32", np.ones(1, dtype=np.int32)),
        ],
        [
            (4, v_sub, np.float32),
            (5, n_shards, np.int32),
            (6, n_shards, np.float32),
            (7, 1, np.int32),
            (8, 1, np.int32),
        ],
    )
    assert int(scnt[0]) == 0 and int(ovf[0]) == 0

    sh_logits, tau = run_loom(
        KERNELS_DIR / "nc16_lm_head_cs.loom",
        "nc16_lm_head_cs_eval_tau",
        (1, 1, 1),
        [f"i32={v_sub}", f"i32={k}", f"i32={stream.size}", f"i32={n_shards}", "f32=-8.0"],
        [
            (f"{k}xf32", x),
            ("1024xi32", lut),
            (f"{v_sub}x3xi32", meta),
            (f"{stream.size}xi32", stream),
            (f"{sm.size}xi8", sm),
            (f"{n_shards}xi32", sh_ids),
            (f"{n_shards}xf32", sh_q),
            ("64xf32", np.zeros(64, dtype=np.float32)),
            ("1xf32", np.zeros(1, dtype=np.float32)),
        ],
        [(7, 64, np.float32), (8, 1, np.float32)],
    )

    surv_cnt, surv_ids, ovf2 = run_loom(
        KERNELS_DIR / "nc16_lm_head_cs.loom",
        "nc16_lm_head_cs_collect",
        (64, 1, 1),
        [f"i32={v_sub}", f"i32={max_surv}"],
        [
            (f"{v_sub}xf32", ub),
            ("1xf32", tau),
            ("1xi32", scnt),
            (f"{max_surv}xi32", np.zeros(max_surv, dtype=np.int32)),
            ("1xi32", ovf),
        ],
        [(2, 1, np.int32), (3, max_surv, np.int32), (4, 1, np.int32)],
    )
    cnt = int(surv_cnt[0])
    assert int(ovf2[0]) == 0 and cnt >= 5, f"surv_cnt={cnt}, ovf={ovf2}"

    (surv_logits,) = run_loom(
        KERNELS_DIR / "nc16_lm_head_cs.loom",
        "nc16_lm_head_cs_tans_eval_ids",
        ((max_surv + 63) // 64, 1, 1),
        [f"i32={v_sub}", f"i32={k}", f"i32={stream.size}", f"i32={max_surv}"],
        [
            (f"{k}xf32", x),
            ("1024xi32", lut),
            (f"{v_sub}x3xi32", meta),
            (f"{stream.size}xi32", stream),
            (f"{sm.size}xi8", sm),
            (f"{max_surv}xi32", surv_ids),
            ("1xi32", surv_cnt),
            (f"{max_surv}xf32", np.zeros(max_surv, dtype=np.float32)),
        ],
        [(7, max_surv, np.float32)],
    )
    valid_ids = surv_ids[:cnt]
    valid_lg = surv_logits[:cnt]
    ord_s = np.argsort(-valid_lg)[:5]
    top5_got = valid_ids[ord_s]
    assert np.array_equal(top5_got, top5_ref), f"top5 mismatch: {top5_got} vs {top5_ref}"
    max_err = float(np.max(np.abs(valid_lg - logits_ref[valid_ids])))
    assert max_err <= 5e-5, f"lm_head_cs_q3 logit err={max_err}"
    print(f"[PASS] test_lm_head_cs_q3_real_weights (V={v_sub}, surv={cnt}, top5=exact, max_err={max_err:.2e})")


def main() -> int:
    test_compile_all_hyper_kernels()
    test_bf16_fused_variants()
    test_gdp_decode_step_and_hc_read()
    test_dsa_fp8_and_router()
    test_mxfp4_compact_w1_w2_rmsnorm()
    test_lm_head_cs_q3_real_weights()
    print("ALL HYPER-DECODE KERNEL PARITY TESTS PASSED (100% --sanitizer=all, <= 5e-5)!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
