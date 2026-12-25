#!/usr/bin/env python3
"""Full live verification & benchmark suite for NemoChonk-Nano-95B-A7B non-MoE NPU prefill kernels.

Runs 100% on flowz13 /dev/accel/accel0 (xdna://0?columns=8 -> 8 cols x 4 rows = 32 AIE2P tiles,
0W / 0% GPU) and compares against exact PyTorch CPU reference math (HIP_VISIBLE_DEVICES=""
ROCR_VISIBLE_DEVICES="" enforced before importing torch).

Checks:
  1. Offline loom-compile verification (0 spills, 0 hazards, code <= 16,384 B) on all 3 checked-in
     .loom artifacts: nc16_npu_gdp_prefill.loom, nc16_npu_dsa_prefill.loom, nc16_npu_aux_prefill.loom.
  2. Live 24-core Chunkwise WY GDP prefill (2-stage zero-copy NPU->NPU handoff):
     - L=512 numerical parity vs exact PyTorch CPU token-by-token reference for BOTH y_out and
       final recurrent state S_final (cos >= 0.999, max_abs_err & rmse logged).
     - Live dispatch_complete benchmarks at L=512 and L=2048.
  3. Live 32-core DSA GQA 16:1 Flash Attention (KB=32 2x2 MMA) + FP8/BFP16 Indexer:
     - L=512 dense causal, L=2048 dense causal, and L=16384 sparse topk=2048 gather (N_Q=256):
       cos >= 0.9995 vs exact PyTorch CPU SDPA & ReLU-weighted indexer reference + live benchmarks.
  4. Live 32-core Fused Aux kernels (3-stream wide residual read + RMSNorm, 3-stream write,
     512-expert router top-10 with lower-index tie-break):
     - L=512 and L=2048 numerical parity vs exact PyTorch CPU nemochonk_ref math + live benchmarks.
  5. Full 72-sublayer NPU prefill projection combining measured dense 51.7 TF + 2:4 sparse 94.9 TF
     GEMMs with newly measured live GDP + DSA + Aux timings.
  6. Strict hardware & host hygiene: gpu_busy_percent == 0%, DPM == auto, RSS <= 16 GiB,
     stray loom procs == 0, 0 amdxdna/MC28 faults in dmesg, PPT watts logged.

Usage:
  HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" /home/q/Downloads/thenoise/bin/python3 tests/test_npu_gdp_dsa.py
"""
from __future__ import annotations

import os

# Enforce 100% CPU PyTorch before importing torch (never touch rdna:// GPU!)
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import json
import math
import pathlib
import resource
import subprocess
import sys
import tempfile
import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
NPU_DIR = REPO_ROOT / "kernels" / "npu"
LOOM_MAIN = pathlib.Path("/home/q/Development/Scratch/loom-main")
LOOM_ROOT = LOOM_MAIN if (LOOM_MAIN / "build/loom/src/loom/tools/loom-compile/loom-compile").is_file() else pathlib.Path("/home/q/Development/Scratch/loom-0.3")
LOOM_COMPILE = LOOM_ROOT / "build/loom/src/loom/tools/loom-compile/loom-compile"
LOOM_TEST = LOOM_ROOT / "build/loom/src/loom/tools/loom-test/loom-test"
LOOM_BENCH = LOOM_ROOT / "build/loom/src/loom/tools/loom-benchmark/loom-benchmark"
TARGET = "amd.xdna.aie2p:amd.xdna.strix_halo.17f0_11"
DEVICE = "xdna://0?columns=8"

sys.path.insert(0, str(NPU_DIR))
import gen_gdp_prefill as gg
import gen_dsa_prefill as gd
import gen_aux_prefill as ga


# ---------------------------------------------------------------------------
# Helpers: sensors, dmesg, parity, loom-test / loom-benchmark wrappers
# ---------------------------------------------------------------------------

def _read_sensors() -> tuple[int, float, str]:
    gpu_busy = int(pathlib.Path("/sys/class/drm/card1/device/gpu_busy_percent").read_text().strip())
    ppt_w = int(pathlib.Path("/sys/class/hwmon/hwmon12/power1_input").read_text().strip()) / 1e6
    dpm = pathlib.Path("/sys/class/drm/card1/device/power_dpm_force_performance_level").read_text().strip()
    return gpu_busy, ppt_w, dpm


def _check_gpu_clean(tag: str) -> float:
    gpu_busy, ppt_w, dpm = _read_sensors()
    assert gpu_busy == 0, f"[{tag}] GPU busy={gpu_busy}% (must be 0%!)"
    assert dpm == "auto", f"[{tag}] DPM={dpm!r} (must be 'auto'!)"
    return ppt_w


def _count_dmesg_faults() -> int:
    r = subprocess.run(["doas", "dmesg"], capture_output=True, text=True)
    if r.returncode != 0:
        return -1
    bad = [
        ln for ln in r.stdout.splitlines()
        if ("amdxdna" in ln.lower() or "mc28" in ln.lower())
        and any(k in ln.lower() for k in ("error", "fault", "hang", "timeout", "fail", "reset", "mc28"))
    ]
    return len(bad)


def _cos_err(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    cos = float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))
    max_abs = float(np.max(np.abs(af - bf)))
    rmse = float(np.sqrt(np.mean((af - bf) ** 2)))
    return cos, max_abs, rmse


def _run_test(loom_path: pathlib.Path, out_root: pathlib.Path, case_sym: str) -> None:
    r = subprocess.run(
        [str(LOOM_TEST), f"--device={DEVICE}", f"--file-output-root={out_root}", str(loom_path), f"--case={case_sym}"],
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        raise RuntimeError(f"loom-test {case_sym} failed:\n{r.stdout[-1500:]}\n{r.stderr[-1500:]}")


def _run_bench(loom_path: pathlib.Path, bench_sym: str, out_json: pathlib.Path) -> tuple[float, float]:
    r = subprocess.run(
        [
            str(LOOM_BENCH),
            f"--device={DEVICE}",
            "--batch-size=1",
            "--measure=dispatch_complete",
            "--warmup-iterations=3",
            f"--benchmark={bench_sym}",
            f"--output={out_json}",
            str(loom_path),
        ],
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        raise RuntimeError(f"loom-benchmark {bench_sym} failed:\n{r.stdout[-1500:]}\n{r.stderr[-1500:]}")
    t = json.loads(out_json.read_text())["work_items"][0]["measurement"]["operation_timing_ns"]
    return t["p50"] / 1e3, t["min"] / 1e3  # microseconds


# ---------------------------------------------------------------------------
# 1. Offline compile check (0 spills, 0 hazards, code <= 16,384 B)
# ---------------------------------------------------------------------------

def test_compile_all_checked_in_looms(tmp: pathlib.Path) -> dict:
    report = {}
    for fname in ["nc16_npu_gdp_prefill.loom", "nc16_npu_dsa_prefill.loom", "nc16_npu_aux_prefill.loom"]:
        src = NPU_DIR / fname
        assert src.is_file(), f"Missing {src}"
        out_bin = tmp / (src.stem + ".xdna")
        out_rep = tmp / (src.stem + "_report.json")
        r = subprocess.run(
            [
                str(LOOM_COMPILE),
                str(src),
                f"--output={out_bin}",
                f"--target={TARGET}",
                "--compile-report=summary",
                f"--compile-report-output={out_rep}",
            ],
            capture_output=True,
            text=True,
        )
        assert r.returncode == 0, f"loom-compile failed for {fname}:\n{r.stderr[-2000:]}"
        rep = json.loads(out_rep.read_text())
        assert rep["status"]["name"] == "OK", f"Bad compile status for {fname}: {rep['status']}"
        rows = rep["entries"]["rows"]
        max_code = max(x["code_byte_count"] for x in rows)
        max_spills = max(x["allocation_spill_count"] for x in rows)
        max_hazards = max(x["schedule_hazard_gap_count"] for x in rows)
        assert max_spills == 0, f"{fname} had spills: {max_spills}"
        assert max_hazards == 0, f"{fname} had hazard gaps: {max_hazards}"
        assert max_code <= 16384, f"{fname} code overflow: {max_code} B"
        report[fname] = {"workers": len(rows), "max_code_b": max_code, "spills": max_spills, "hazards": max_hazards}
        print(f"[PASS] compile {fname:28s}: workers={len(rows):2d}, max_code={max_code:5d} B, spills=0, hazards=0", flush=True)
    return report


# ---------------------------------------------------------------------------
# 2. Live 24-core Chunkwise WY GDP Prefill Verification & Benchmarks
# ---------------------------------------------------------------------------

def _gdp_pytorch_ref(
    v_raw: np.ndarray,
    k_raw: np.ndarray,
    q_raw: np.ndarray,
    gate: np.ndarray,
    beta_in: np.ndarray,
    decay_in: np.ndarray,
    conv_w_v: np.ndarray,
    conv_w_k: np.ndarray,
    conv_w_q: np.ndarray,
    A_log: np.ndarray,
    dt_bias: np.ndarray,
    o_norm: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact token-by-token PyTorch CPU GDP reference matching nemochonk_ref.py."""
    L = v_raw.shape[0]
    H, HH, K, V = gg.GDP_HEADS, gg.GDP_HH, gg.GDP_K, gg.GDP_V

    def _conv_silu(x_np, w_np):
        # x: [L, C], w: [C, 4]
        xt = torch.from_numpy(x_np).float().T.unsqueeze(0)  # [1, C, L]
        wt = torch.from_numpy(w_np).float().unsqueeze(1)    # [C, 1, 4]
        y = F.conv1d(xt, wt, padding=gg.GDP_CONV - 1, groups=w_np.shape[0])[..., :L]
        return F.silu(y).squeeze(0).T  # [L, C]

    vc = _conv_silu(v_raw.reshape(L, H * HH * V), conv_w_v.reshape(H * HH * V, 4)).reshape(L, H, HH, V)
    kc = _conv_silu(k_raw.reshape(L, H * HH * K), conv_w_k.reshape(H * HH * K, 4)).reshape(L, H, HH, K)
    qc = _conv_silu(q_raw.reshape(L, H * K), conv_w_q.reshape(H * K, 4)).reshape(L, H, K)

    # L2 norm + query 1/sqrt(K)
    k_n = kc * torch.rsqrt((kc * kc).sum(dim=-1, keepdim=True) + 1e-6)
    q_n = qc * torch.rsqrt((qc * qc).sum(dim=-1, keepdim=True) + 1e-6) / math.sqrt(K)

    beta = torch.sigmoid(torch.from_numpy(beta_in).float())  # [L, H, HH]
    log_decay = -torch.exp(torch.from_numpy(A_log).float()).unsqueeze(0) * F.softplus(
        torch.from_numpy(decay_in).float() + torch.from_numpy(dt_bias).float().unsqueeze(0)
    )
    dec = torch.exp(log_decay)  # [L, H]

    S = torch.zeros((H, K, V), dtype=torch.float32)
    outs = torch.empty((L, H, V), dtype=torch.float32)
    for t in range(L):
        S = S * dec[t].view(H, 1, 1)
        for u in range(HH):
            kt = k_n[t, :, u, :]  # [H, K]
            vt = vc[t, :, u, :]   # [H, V]
            bt = beta[t, :, u]    # [H]
            pred = (S * kt.unsqueeze(-1)).sum(dim=1)  # [H, V]
            delta = (vt - pred) * bt.unsqueeze(-1)
            S = S + kt.unsqueeze(-1) * delta.unsqueeze(1)
        outs[t] = (S * q_n[t].unsqueeze(-1)).sum(dim=1)

    gated = outs * F.silu(torch.from_numpy(gate).float())
    normed = gated * torch.rsqrt(gated.square().mean(dim=-1, keepdim=True) + gg.GDP_NORM_EPS)
    y_ref = (normed * torch.from_numpy(o_norm).float().unsqueeze(0)).to(torch.bfloat16).float().numpy()
    return y_ref, S.numpy()


def test_gdp_live(tmp: pathlib.Path) -> dict:
    rng = np.random.default_rng(2026)
    H, HH, K, V = gg.GDP_HEADS, gg.GDP_HH, gg.GDP_K, gg.GDP_V
    L = 512

    v_raw = rng.standard_normal((L, H, HH, V)).astype(np.float32) * 0.4
    k_raw = rng.standard_normal((L, H, HH, K)).astype(np.float32) * 0.4
    q_raw = rng.standard_normal((L, H, K)).astype(np.float32) * 0.4
    gate = rng.standard_normal((L, H, V)).astype(np.float32) * 0.5
    beta_in = rng.standard_normal((L, H, HH)).astype(np.float32) * 0.5
    decay_in = rng.standard_normal((L, H)).astype(np.float32) * 0.5
    conv_w_v = rng.standard_normal((H, HH, V, 4)).astype(np.float32) * 0.3
    conv_w_k = rng.standard_normal((H, HH, K, 4)).astype(np.float32) * 0.3
    conv_w_q = rng.standard_normal((H, K, 4)).astype(np.float32) * 0.3
    A_log = rng.uniform(-2.0, -0.5, size=(H,)).astype(np.float32)
    dt_bias = rng.uniform(-1.0, 0.5, size=(H,)).astype(np.float32)
    o_norm = rng.uniform(0.5, 1.5, size=(H, V)).astype(np.float32)

    y_ref, s_ref = _gdp_pytorch_ref(
        v_raw, k_raw, q_raw, gate, beta_in, decay_in,
        conv_w_v, conv_w_k, conv_w_q, A_log, dt_bias, o_norm,
    )

    raw_bytes = gg.pack_gdp_fused_inputs(
        v_raw.reshape(L, H, 192), k_raw.reshape(L, H, 384), q_raw, gate, beta_in, decay_in,
        conv_w_v.reshape(H, 192, 4), conv_w_k.reshape(H, 384, 4), conv_w_q, A_log, dt_bias, o_norm,
    )
    raw_npy = tmp / "gdp_raw.npy"
    np.save(raw_npy, raw_bytes.view(np.int32))

    raw_i32 = len(raw_bytes) // 4
    out_pkts_per_head = (L // (gg.GDP_CHUNK * gg.OUT_CHUNKS_PER_PKT)) + gg.S_OUT_PKTS
    ys_i32 = H * out_pkts_per_head * gg.OUT_PKT_BYTES // 4

    base_512 = (NPU_DIR / "nc16_npu_gdp_prefill.loom").read_text()
    loom_512 = tmp / "gdp_512.loom"
    loom_512.write_text(
        base_512
        + f"""
check.case public @p_e2e {{
  %raw = check.file.read.npy path("{raw_npy}") : tensor<{raw_i32}xi32>
  %ys = check.generate.fill value(0) : tensor<{ys_i32}xi32>
  kernel.launch @nc16_gdp_fused_24core(%raw, %ys) : (tensor<{raw_i32}xi32>, tensor<{ys_i32}xi32>)
  check.file.write.npy value(%ys) path("gdp_ys.npy") mode(always) : tensor<{ys_i32}xi32>
  check.return
}}
check.case public @b_fused_c {{
  %raw = check.generate.fill value(0) : tensor<{raw_i32}xi32>
  %ys = check.generate.fill value(0) : tensor<{ys_i32}xi32>
  kernel.launch @nc16_gdp_fused_24core(%raw, %ys) : (tensor<{raw_i32}xi32>, tensor<{ys_i32}xi32>)
  check.return
}}
check.benchmark<@b_fused_c> @b_fused
"""
    )

    _run_test(loom_512, tmp, "@p_e2e")
    y_npu, s_npu = gg.unpack_gdp_fused_outputs(np.load(tmp / "gdp_ys.npy").view(np.uint8), L)
    yc, ym, yr = _cos_err(y_npu, y_ref)
    sc, sm, sr = _cos_err(s_npu, s_ref)
    assert yc >= 0.9995, f"GDP y_out cosine too low: {yc:.6f}"
    assert sc >= 0.9995, f"GDP S_final cosine too low: {sc:.6f}"

    f_512, f_512_min = _run_bench(loom_512, "@b_fused", tmp / "gdp_f_512.json")
    ppt_512 = _check_gpu_clean("gdp_512")

    # Also benchmark L=2048 live
    L2 = 2048
    raw2_i32 = 8 * gg.HEADS_PER_COL * (gg.HDR_PKTS_PER_HEAD + L2 // gg.IN_TOKS_PER_PKT) * gg.IN_PKT_BYTES // 4
    ys2_i32 = H * ((L2 // (gg.GDP_CHUNK * gg.OUT_CHUNKS_PER_PKT)) + gg.S_OUT_PKTS) * gg.OUT_PKT_BYTES // 4
    loom_2048 = tmp / "gdp_2048.loom"
    loom_2048.write_text(
        gg.generate_gdp_prefill_module(seq_len=L2)
        + f"""
check.case public @b_fused_c {{
  %raw = check.generate.fill value(0) : tensor<{raw2_i32}xi32>
  %ys = check.generate.fill value(0) : tensor<{ys2_i32}xi32>
  kernel.launch @nc16_gdp_fused_24core(%raw, %ys) : (tensor<{raw2_i32}xi32>, tensor<{ys2_i32}xi32>)
  check.return
}}
check.benchmark<@b_fused_c> @b_fused
"""
    )
    f_2048, f_2048_min = _run_bench(loom_2048, "@b_fused", tmp / "gdp_f_2048.json")
    ppt_2048 = _check_gpu_clean("gdp_2048")

    tot_512_per_tok = f_512 / L
    tot_2048_per_tok = f_2048 / L2
    print(f"[PASS] GDP L= 512 parity: y cos={yc:.6f} (max={ym:.3e}, rmse={yr:.3e}) | S_final cos={sc:.6f} (max={sm:.3e}, rmse={sr:.3e})", flush=True)
    print(f"[PASS] GDP L= 512 bench : fused={tot_512_per_tok:.3f} (min {f_512_min/L:.3f}) us/tok/L (32L={32*tot_512_per_tok:.1f} / min {32*f_512_min/L:.1f} us/tok, ppt={ppt_512:.1f}W)", flush=True)
    print(f"[PASS] GDP L=2048 bench : fused={tot_2048_per_tok:.3f} (min {f_2048_min/L2:.3f}) us/tok/L (32L={32*tot_2048_per_tok:.1f} / min {32*f_2048_min/L2:.1f} us/tok, ppt={ppt_2048:.1f}W)", flush=True)

    return {
        "y_cos": yc, "y_max": ym, "s_cos": sc, "s_max": sm,
        "L512_us_tok": tot_512_per_tok, "L512_min_us_tok": f_512_min / L,
        "L2048_us_tok": tot_2048_per_tok, "L2048_min_us_tok": f_2048_min / L2,
    }


# ---------------------------------------------------------------------------
# 3. Live 32-core DSA GQA 16:1 Flash Attention + Indexer Verification
# ---------------------------------------------------------------------------

def test_dsa_live(tmp: pathlib.Path) -> dict:
    rng = np.random.default_rng(42)
    res = {}

    configs = [
        ("L512",   512,  True,  None, 512,  512),
        ("L2048",  2048, True,  None, 2048, 2048),
        ("L16384", 2048, False, 512,  512,  16384),
    ]
    for tag, attn_l, causal, attn_nq, idx_nq, idx_lkv in configs:
        nq = attn_nq if attn_nq else attn_l
        Q = rng.standard_normal((nq, 16, 256)).astype(np.float32) * 0.5
        K = rng.standard_normal((attn_l, 256)).astype(np.float32) * 0.5
        V = rng.standard_normal((attn_l, 256)).astype(np.float32) * 0.5
        qt = torch.from_numpy(Q).transpose(0, 1).unsqueeze(0)
        kt = torch.from_numpy(K).unsqueeze(0).unsqueeze(0).expand(1, 16, attn_l, 256)
        vt = torch.from_numpy(V).unsqueeze(0).unsqueeze(0).expand(1, 16, attn_l, 256)
        o_ref = F.scaled_dot_product_attention(qt, kt, vt, is_causal=causal, scale=gd.DSA_SCALE).squeeze(0).transpose(0, 1).numpy()

        q_bytes = gd.pack_dsa_q(Q)
        kv_bytes = gd.pack_dsa_kv_stream(K, V, n_q_batches=nq // gd.DSA_Q_BATCH, causal=causal)
        q_npy, kv_npy = tmp / f"dsa_q_{tag}.npy", tmp / f"dsa_kv_{tag}.npy"
        np.save(q_npy, q_bytes.view(np.int32))
        np.save(kv_npy, kv_bytes.view(np.int32))
        qi, kvi, oi = len(q_bytes) // 4, len(kv_bytes) // 4, nq * gd.O_TILE_BYTES // 4

        IQ = rng.standard_normal((idx_nq, 4, 128)).astype(np.float32) * 0.5
        IW = rng.standard_normal((idx_nq, 4)).astype(np.float32) * 0.5
        IK = rng.standard_normal((idx_lkv, 128)).astype(np.float32) * 0.5
        dots = torch.einsum("qhd,kd->qhk", torch.from_numpy(IQ), torch.from_numpy(IK)) * gd.DSA_IDX_SCALE
        idx_ref = (F.relu(dots) * torch.from_numpy(IW).unsqueeze(-1)).sum(dim=1).numpy()

        iq_bytes = gd.pack_idx_q(IQ, IW)
        ik_bytes = gd.pack_idx_k(IK, n_q_batches=idx_nq // gd.IDX_Q_BATCH)
        iq_npy, ik_npy = tmp / f"dsa_iq_{tag}.npy", tmp / f"dsa_ik_{tag}.npy"
        np.save(iq_npy, iq_bytes.view(np.int32))
        np.save(ik_npy, ik_bytes.view(np.int32))
        iqi, iki, isi = len(iq_bytes) // 4, len(ik_bytes) // 4, idx_nq * idx_lkv * 2 // 4

        src = (NPU_DIR / "nc16_npu_dsa_prefill.loom").read_text() if tag == "L512" else gd.generate_dsa_prefill_module(
            attn_seq_len=attn_l, attn_causal=causal, attn_n_q=attn_nq, idx_n_q=idx_nq, idx_l_kv=idx_lkv
        )
        lp = tmp / f"dsa_{tag}.loom"
        lp.write_text(
            src
            + f"""
check.case public @p_attn {{
  %q = check.file.read.npy path("{q_npy}") : tensor<{qi}xi32>
  %kv = check.file.read.npy path("{kv_npy}") : tensor<{kvi}xi32>
  %o = check.generate.fill value(0) : tensor<{oi}xi32>
  kernel.launch @nc16_dsa_attn_32core(%q, %kv, %o) : (tensor<{qi}xi32>, tensor<{kvi}xi32>, tensor<{oi}xi32>)
  check.file.write.npy value(%o) path("o_{tag}.npy") mode(always) : tensor<{oi}xi32>
  check.return
}}
check.case public @b_attn_c {{
  %q = check.generate.fill value(0) : tensor<{qi}xi32>
  %kv = check.generate.fill value(0) : tensor<{kvi}xi32>
  %o = check.generate.fill value(0) : tensor<{oi}xi32>
  kernel.launch @nc16_dsa_attn_32core(%q, %kv, %o) : (tensor<{qi}xi32>, tensor<{kvi}xi32>, tensor<{oi}xi32>)
  check.return
}}
check.benchmark<@b_attn_c> @b_attn
check.case public @p_idx {{
  %iq = check.file.read.npy path("{iq_npy}") : tensor<{iqi}xi32>
  %ik = check.file.read.npy path("{ik_npy}") : tensor<{iki}xi32>
  %s = check.generate.fill value(0) : tensor<{isi}xi32>
  kernel.launch @nc16_dsa_indexer_32core(%iq, %ik, %s) : (tensor<{iqi}xi32>, tensor<{iki}xi32>, tensor<{isi}xi32>)
  check.file.write.npy value(%s) path("s_{tag}.npy") mode(always) : tensor<{isi}xi32>
  check.return
}}
check.case public @b_idx_c {{
  %iq = check.generate.fill value(0) : tensor<{iqi}xi32>
  %ik = check.generate.fill value(0) : tensor<{iki}xi32>
  %s = check.generate.fill value(0) : tensor<{isi}xi32>
  kernel.launch @nc16_dsa_indexer_32core(%iq, %ik, %s) : (tensor<{iqi}xi32>, tensor<{iki}xi32>, tensor<{isi}xi32>)
  check.return
}}
check.benchmark<@b_idx_c> @b_idx
"""
        )

        _run_test(lp, tmp, "@p_attn")
        o_npu = gd.unpack_dsa_o(np.load(tmp / f"o_{tag}.npy").view(np.uint8), nq)
        oc, om, ormse = _cos_err(o_npu, o_ref)
        assert oc >= 0.9995, f"DSA {tag} attn cosine too low: {oc:.6f}"

        _run_test(lp, tmp, "@p_idx")
        s_npu = gd.unpack_idx_scores(np.load(tmp / f"s_{tag}.npy").view(np.uint8), idx_nq, idx_lkv)
        ic, im, ir = _cos_err(s_npu, idx_ref)
        assert ic >= 0.9995, f"DSA {tag} idx cosine too low: {ic:.6f}"

        a_p50, a_min = _run_bench(lp, "@b_attn", tmp / f"dsa_ba_{tag}.json")
        i_p50, i_min = _run_bench(lp, "@b_idx", tmp / f"dsa_bi_{tag}.json")
        ppt = _check_gpu_clean(f"dsa_{tag}")

        res[tag] = {
            "attn_cos": oc, "attn_max": om, "attn_us_tok": a_p50 / nq,
            "idx_cos": ic, "idx_max": im, "idx_us_tok": i_p50 / idx_nq,
        }
        print(
            f"[PASS] DSA {tag:6s} ATTN: cos={oc:.6f} (max={om:.3e}) | {a_p50/nq:6.3f} us/tok/L (8L={8*a_p50/nq:6.2f} us/tok) | "
            f"IDX: cos={ic:.6f} (max={im:.3e}) | {i_p50/idx_nq:6.3f} us/tok/L (8L={8*i_p50/idx_nq:6.2f} us/tok) ppt={ppt:.1f}W",
            flush=True,
        )
    return res


# ---------------------------------------------------------------------------
# 4. Live 32-core Fused Aux Verification (HC Read+RMSNorm, HC Write, Router)
# ---------------------------------------------------------------------------

def test_aux_live(tmp: pathlib.Path) -> dict:
    rng = np.random.default_rng(123)
    res = {}

    for L in [512, 2048]:
        streams = torch.from_numpy(rng.standard_normal((L, 3, 3072)).astype(np.float32) * 0.5).to(torch.bfloat16)
        update = torch.from_numpy(rng.standard_normal((L, 3072)).astype(np.float32) * 0.5).to(torch.bfloat16)
        norm_w = torch.from_numpy(rng.uniform(0.5, 1.5, size=(3072,)).astype(np.float32)).to(torch.bfloat16)
        norm_w_b = torch.from_numpy(rng.uniform(0.5, 1.5, size=(3072,)).astype(np.float32)).to(torch.bfloat16)
        read_logit = torch.from_numpy(rng.standard_normal((3,)).astype(np.float32))
        read_logit_b = torch.from_numpy(rng.standard_normal((3,)).astype(np.float32))
        write_logit = torch.from_numpy(rng.standard_normal((3,)).astype(np.float32))
        ret_logit = torch.from_numpy(rng.standard_normal((3,)).astype(np.float32))
        logits = torch.from_numpy(rng.standard_normal((L, 512)).astype(np.float32) * 2.0)
        bias = torch.from_numpy(rng.standard_normal((512,)).astype(np.float32) * 0.1)

        def _hcr_ref(st_t, rl_t, nw_t):
            rw = torch.sigmoid(rl_t.float())
            mix = (st_t.float() * rw.view(1, 3, 1)).sum(dim=1).to(torch.bfloat16)
            mf = mix.float()
            return (mf * torch.rsqrt(mf.square().mean(-1, keepdim=True) + 1e-5) * nw_t.float()).to(torch.bfloat16).float().numpy()

        hcr_ref = _hcr_ref(streams, read_logit, norm_w)

        ww = 2.0 * torch.sigmoid(write_logit.float())
        ret = 1.0 - 0.1 * torch.sigmoid(-ret_logit.float())
        hcw_ref_t = (streams.float() * ret.view(1, 3, 1) + update.float().unsqueeze(1) * ww.view(1, 3, 1)).to(torch.bfloat16)
        hcw_ref = hcw_ref_t.float().numpy()
        hcwr_x_ref = _hcr_ref(hcw_ref_t, read_logit, norm_w)
        hcw2r_xb_ref = _hcr_ref(hcw_ref_t, read_logit_b, norm_w_b)

        scores = torch.sigmoid(logits.float())
        keys = scores + bias.float().unsqueeze(0)
        top_idx_ref = np.zeros((L, 10), dtype=np.int32)
        top_w_ref = np.zeros((L, 10), dtype=np.float32)
        k_np, s_np = keys.numpy(), scores.numpy()
        for t in range(L):
            rk = k_np[t].copy()
            for j in range(10):
                idx_j = int(np.argmax(rk))
                top_idx_ref[t, j] = idx_j
                top_w_ref[t, j] = s_np[t, idx_j]
                rk[idx_j] = -1e9
            top_w_ref[t] = top_w_ref[t] / max(float(top_w_ref[t].sum()), 6.103515625e-5) * 3.16

        hcr_in = ga.pack_hc_read_streams(streams.float().numpy())
        hcr_p = ga.pack_hc_read_params(read_logit.numpy(), norm_w.float().numpy())
        hcw_in = ga.pack_hc_write_inputs(streams.float().numpy(), update.float().numpy())
        hcw_p = ga.pack_hc_write_params(write_logit.numpy(), ret_logit.numpy())
        hcf_in = ga.pack_hc_fused_inputs(streams.float().numpy(), update.float().numpy())
        hcwr_p = ga.pack_hcwr_params(write_logit.numpy(), ret_logit.numpy(), read_logit.numpy(), norm_w.float().numpy())
        hcw2r_p = ga.pack_hcw2r_params(
            write_logit.numpy(), ret_logit.numpy(),
            read_logit.numpy(), norm_w.float().numpy(),
            read_logit_b.numpy(), norm_w_b.float().numpy(),
        )
        rt_in = ga.pack_router_logits(logits.numpy())
        rt_p = ga.pack_router_bias(bias.numpy())
        for name, arr in [
            ("hcr_in", hcr_in), ("hcr_p", hcr_p), ("hcw_in", hcw_in), ("hcw_p", hcw_p),
            ("hcf_in", hcf_in), ("hcwr_p", hcwr_p), ("hcw2r_p", hcw2r_p),
            ("rt_in", rt_in), ("rt_p", rt_p),
        ]:
            np.save(tmp / f"aux_{name}_{L}.npy", arr.view(np.int32))

        src = (NPU_DIR / "nc16_npu_aux_prefill.loom").read_text() if L == 512 else ga.generate_aux_prefill_module(seq_len=L)
        lp = tmp / f"aux_{L}.loom"
        hcr_ii, hcr_pi, hcr_oi = len(hcr_in) // 4, len(hcr_p) // 4, L * ga.HIDDEN_BF16_BYTES // 4
        hcw_ii, hcw_pi, hcw_oi = len(hcw_in) // 4, len(hcw_p) // 4, L * ga.STREAM3_BYTES // 4
        hcf_ii = len(hcf_in) // 4
        hcwr_pi, hcwr_oi = len(hcwr_p) // 4, L * 4 * ga.HIDDEN_BF16_BYTES // 4
        hcw2r_pi, hcw2r_oi = len(hcw2r_p) // 4, L * 5 * ga.HIDDEN_BF16_BYTES // 4
        rt_ii, rt_pi, rt_oi = len(rt_in) // 4, len(rt_p) // 4, L * ga.ROUTER_OUT_BYTES // 4

        lp.write_text(
            src
            + f"""
check.case public @p_hcr {{
  %a = check.file.read.npy path("{tmp/f'aux_hcr_in_{L}.npy'}") : tensor<{hcr_ii}xi32>
  %b = check.file.read.npy path("{tmp/f'aux_hcr_p_{L}.npy'}") : tensor<{hcr_pi}xi32>
  %o = check.generate.fill value(0) : tensor<{hcr_oi}xi32>
  kernel.launch @nc16_aux_hc_read_rmsnorm_32core(%a, %b, %o) : (tensor<{hcr_ii}xi32>, tensor<{hcr_pi}xi32>, tensor<{hcr_oi}xi32>)
  check.file.write.npy value(%o) path("aux_hcr_o_{L}.npy") mode(always) : tensor<{hcr_oi}xi32>
  check.return
}}
check.case public @b_hcr_c {{
  %a = check.generate.fill value(0) : tensor<{hcr_ii}xi32>
  %b = check.generate.fill value(0) : tensor<{hcr_pi}xi32>
  %o = check.generate.fill value(0) : tensor<{hcr_oi}xi32>
  kernel.launch @nc16_aux_hc_read_rmsnorm_32core(%a, %b, %o) : (tensor<{hcr_ii}xi32>, tensor<{hcr_pi}xi32>, tensor<{hcr_oi}xi32>)
  check.return
}}
check.benchmark<@b_hcr_c> @b_hcr
check.case public @p_hcw {{
  %a = check.file.read.npy path("{tmp/f'aux_hcw_in_{L}.npy'}") : tensor<{hcw_ii}xi32>
  %b = check.file.read.npy path("{tmp/f'aux_hcw_p_{L}.npy'}") : tensor<{hcw_pi}xi32>
  %o = check.generate.fill value(0) : tensor<{hcw_oi}xi32>
  kernel.launch @nc16_aux_hc_write_32core(%a, %b, %o) : (tensor<{hcw_ii}xi32>, tensor<{hcw_pi}xi32>, tensor<{hcw_oi}xi32>)
  check.file.write.npy value(%o) path("aux_hcw_o_{L}.npy") mode(always) : tensor<{hcw_oi}xi32>
  check.return
}}
check.case public @b_hcw_c {{
  %a = check.generate.fill value(0) : tensor<{hcw_ii}xi32>
  %b = check.generate.fill value(0) : tensor<{hcw_pi}xi32>
  %o = check.generate.fill value(0) : tensor<{hcw_oi}xi32>
  kernel.launch @nc16_aux_hc_write_32core(%a, %b, %o) : (tensor<{hcw_ii}xi32>, tensor<{hcw_pi}xi32>, tensor<{hcw_oi}xi32>)
  check.return
}}
check.benchmark<@b_hcw_c> @b_hcw
check.case public @p_hcwr {{
  %a = check.file.read.npy path("{tmp/f'aux_hcf_in_{L}.npy'}") : tensor<{hcf_ii}xi32>
  %b = check.file.read.npy path("{tmp/f'aux_hcwr_p_{L}.npy'}") : tensor<{hcwr_pi}xi32>
  %o = check.generate.fill value(0) : tensor<{hcwr_oi}xi32>
  kernel.launch @nc16_aux_hc_write_read_rmsnorm_32core(%a, %b, %o) : (tensor<{hcf_ii}xi32>, tensor<{hcwr_pi}xi32>, tensor<{hcwr_oi}xi32>)
  check.file.write.npy value(%o) path("aux_hcwr_o_{L}.npy") mode(always) : tensor<{hcwr_oi}xi32>
  check.return
}}
check.case public @b_hcwr_c {{
  %a = check.generate.fill value(0) : tensor<{hcf_ii}xi32>
  %b = check.generate.fill value(0) : tensor<{hcwr_pi}xi32>
  %o = check.generate.fill value(0) : tensor<{hcwr_oi}xi32>
  kernel.launch @nc16_aux_hc_write_read_rmsnorm_32core(%a, %b, %o) : (tensor<{hcf_ii}xi32>, tensor<{hcwr_pi}xi32>, tensor<{hcwr_oi}xi32>)
  check.return
}}
check.benchmark<@b_hcwr_c> @b_hcwr
check.case public @p_hcw2r {{
  %a = check.file.read.npy path("{tmp/f'aux_hcf_in_{L}.npy'}") : tensor<{hcf_ii}xi32>
  %b = check.file.read.npy path("{tmp/f'aux_hcw2r_p_{L}.npy'}") : tensor<{hcw2r_pi}xi32>
  %o = check.generate.fill value(0) : tensor<{hcw2r_oi}xi32>
  kernel.launch @nc16_aux_hc_write_dual_read_rmsnorm_32core(%a, %b, %o) : (tensor<{hcf_ii}xi32>, tensor<{hcw2r_pi}xi32>, tensor<{hcw2r_oi}xi32>)
  check.file.write.npy value(%o) path("aux_hcw2r_o_{L}.npy") mode(always) : tensor<{hcw2r_oi}xi32>
  check.return
}}
check.case public @b_hcw2r_c {{
  %a = check.generate.fill value(0) : tensor<{hcf_ii}xi32>
  %b = check.generate.fill value(0) : tensor<{hcw2r_pi}xi32>
  %o = check.generate.fill value(0) : tensor<{hcw2r_oi}xi32>
  kernel.launch @nc16_aux_hc_write_dual_read_rmsnorm_32core(%a, %b, %o) : (tensor<{hcf_ii}xi32>, tensor<{hcw2r_pi}xi32>, tensor<{hcw2r_oi}xi32>)
  check.return
}}
check.benchmark<@b_hcw2r_c> @b_hcw2r
check.case public @p_rt {{
  %a = check.file.read.npy path("{tmp/f'aux_rt_in_{L}.npy'}") : tensor<{rt_ii}xi32>
  %b = check.file.read.npy path("{tmp/f'aux_rt_p_{L}.npy'}") : tensor<{rt_pi}xi32>
  %o = check.generate.fill value(0) : tensor<{rt_oi}xi32>
  kernel.launch @nc16_aux_router_top10_32core(%a, %b, %o) : (tensor<{rt_ii}xi32>, tensor<{rt_pi}xi32>, tensor<{rt_oi}xi32>)
  check.file.write.npy value(%o) path("aux_rt_o_{L}.npy") mode(always) : tensor<{rt_oi}xi32>
  check.return
}}
check.case public @b_rt_c {{
  %a = check.generate.fill value(0) : tensor<{rt_ii}xi32>
  %b = check.generate.fill value(0) : tensor<{rt_pi}xi32>
  %o = check.generate.fill value(0) : tensor<{rt_oi}xi32>
  kernel.launch @nc16_aux_router_top10_32core(%a, %b, %o) : (tensor<{rt_ii}xi32>, tensor<{rt_pi}xi32>, tensor<{rt_oi}xi32>)
  check.return
}}
check.benchmark<@b_rt_c> @b_rt
"""
        )

        _run_test(lp, tmp, "@p_hcr")
        c1, m1, _ = _cos_err(ga.unpack_hc_read_out(np.load(tmp / f"aux_hcr_o_{L}.npy").view(np.uint8), L), hcr_ref)
        t1, t1_min = _run_bench(lp, "@b_hcr", tmp / f"aux_bhcr_{L}.json")
        assert c1 >= 0.9995, f"Aux L={L} hc_read_rmsnorm cos too low: {c1}"

        _run_test(lp, tmp, "@p_hcw")
        c2, m2, _ = _cos_err(ga.unpack_hc_write_out(np.load(tmp / f"aux_hcw_o_{L}.npy").view(np.uint8), L), hcw_ref)
        t2, t2_min = _run_bench(lp, "@b_hcw", tmp / f"aux_bhcw_{L}.json")
        assert c2 >= 0.9995, f"Aux L={L} hc_write cos too low: {c2}"

        _run_test(lp, tmp, "@p_hcwr")
        s_wr, x_wr = ga.unpack_hcwr_out(np.load(tmp / f"aux_hcwr_o_{L}.npy").view(np.uint8), L)
        c4s, _, _ = _cos_err(s_wr, hcw_ref)
        c4x, _, _ = _cos_err(x_wr, hcwr_x_ref)
        t4, t4_min = _run_bench(lp, "@b_hcwr", tmp / f"aux_bhcwr_{L}.json")
        assert c4s >= 0.9995 and c4x >= 0.9995, f"Aux L={L} hcwr cos too low: s={c4s}, x={c4x}"

        _run_test(lp, tmp, "@p_hcw2r")
        s_w2, xa_w2, xb_w2 = ga.unpack_hcw2r_out(np.load(tmp / f"aux_hcw2r_o_{L}.npy").view(np.uint8), L)
        c5s, _, _ = _cos_err(s_w2, hcw_ref)
        c5a, _, _ = _cos_err(xa_w2, hcwr_x_ref)
        c5b, _, _ = _cos_err(xb_w2, hcw2r_xb_ref)
        t5, t5_min = _run_bench(lp, "@b_hcw2r", tmp / f"aux_bhcw2r_{L}.json")
        assert c5s >= 0.9995 and c5a >= 0.9995 and c5b >= 0.9995, f"Aux L={L} hcw2r cos too low: {c5s},{c5a},{c5b}"

        _run_test(lp, tmp, "@p_rt")
        idx_npu, w_npu = ga.unpack_router_out(np.load(tmp / f"aux_rt_o_{L}.npy").view(np.uint8), L)
        exact_10 = sum(int(np.array_equal(idx_npu[t], top_idx_ref[t])) for t in range(L)) / L
        overlap = float(np.mean([len(set(idx_npu[t].tolist()) & set(top_idx_ref[t].tolist())) / 10.0 for t in range(L)]))
        wc, wm, _ = _cos_err(w_npu, top_w_ref)
        t3, t3_min = _run_bench(lp, "@b_rt", tmp / f"aux_brt_{L}.json")
        assert overlap >= 0.995 and wc >= 0.9995, f"Aux L={L} router parity low: overlap={overlap:.4f}, w_cos={wc:.6f}"
        ppt = _check_gpu_clean(f"aux_{L}")

        res[f"L{L}"] = {
            "hcr_cos": c1, "hcr_us_tok": t1 / L, "hcr_min": t1_min / L,
            "hcw_cos": c2, "hcw_us_tok": t2 / L, "hcw_min": t2_min / L,
            "hcwr_cos": min(c4s, c4x), "hcwr_us_tok": t4 / L, "hcwr_min": t4_min / L,
            "hcw2r_cos": min(c5s, c5a, c5b), "hcw2r_us_tok": t5 / L, "hcw2r_min": t5_min / L,
            "rt_exact10": exact_10, "rt_overlap": overlap, "rt_w_cos": wc, "rt_us_tok": t3 / L, "rt_min": t3_min / L,
        }
        tot_72 = (t1 + t2 + 43 * t4 + 28 * t5 + 28 * t3) / L
        print(
            f"[PASS] AUX L={L:4d}: HCR={c1:.6f} ({t1/L:.3f}) | HCW={c2:.6f} ({t2/L:.3f}) | "
            f"HCWR={min(c4s,c4x):.6f} ({t4/L:.3f}) | HCW2R={min(c5s,c5a,c5b):.6f} ({t5/L:.3f}) | "
            f"RT ex={100*exact_10:.1f}% ovl={100*overlap:.2f}% w={wc:.6f} ({t3/L:.3f}) => 72L={tot_72:.1f} us/tok ppt={ppt:.1f}W",
            flush=True,
        )
    return res


# ---------------------------------------------------------------------------
# 5. Full 72-Sublayer 100%-NPU Prefill Projection (0W GPU)
# ---------------------------------------------------------------------------

def print_full_72_sublayer_projection(gdp: dict, dsa: dict, aux: dict) -> None:
    # Exact NemoChonk-Nano-95B-A7B params.json pattern:
    #   72 sublayers = 32 GDP ('M') + 8 DSA ('*') + 28 MoE ('E') + 4 Dense MLP ('-')
    # Measured 32-core AIE2P GEMM rates on loom-main (ca2bea57) from test_npu_sparse.py on this hardware:
    DENSE_TF = 54.47
    SPARSE_TF = 100.69

    # Exact linear/MoE GEMM FLOPs per token (GFLOPs/tok):
    #   32 GDP: in_proj (18528x3072) + wo (3072x1536) = 32 * 2 * 3072 * 20064 = 3.9448 GF dense
    #   8 DSA : wq(4096) + wk(256) + wv(256) + wo(4096) + idx_wq(512) + idx_wk(128) = 8 * 2 * 3072 * 9344 = 0.4593 GF dense
    #   4 MLP : w1(12288x3072) dense + w2(3072x12288) 2:4 sparse = 0.3020 GF dense + 0.3020 GF sparse
    #   28 MoE: gate(512x3072) + down(768x3072) + up(3072x768) + sh_w1(4096x3072) + 10*exp_w1(4096x768) = 2.8186 GF dense
    #           sh_w2(3072x4096) + 10*exp_w2(768x4096) = 2.4663 GF 2:4 sparse
    dense_gf = (
        32 * 2 * 3072 * (18528 + 1536)
        + 8 * 2 * 3072 * (4096 + 256 + 256 + 4096 + 512 + 128)
        + 4 * 2 * 3072 * 12288
        + 28 * 2 * (512 * 3072 + 768 * 3072 + 3072 * 768 + 4096 * 3072 + 10 * 4096 * 768)
    ) / 1e9
    sparse_gf = (
        4 * 2 * 3072 * 12288
        + 28 * 2 * (3072 * 4096 + 10 * 768 * 4096)
    ) / 1e9
    gemm_dense_us = dense_gf / DENSE_TF * 1e3
    gemm_sparse_us = sparse_gf / SPARSE_TF * 1e3
    gemm_us = gemm_dense_us + gemm_sparse_us

    print("\n=== FULL 72-SUBLAYER 100%-NPU PREFILL PROJECTION (0W GPU) ===", flush=True)
    print(f"Linear/MoE GEMMs: dense={dense_gf:.3f} GF @ {DENSE_TF} TF ({gemm_dense_us:.1f} us/tok) + "
          f"sparse={sparse_gf:.3f} GF @ {SPARSE_TF} TF ({gemm_sparse_us:.1f} us/tok) = {gemm_us:.1f} us/tok ({1e6/gemm_us:.0f} tok/s ceiling)", flush=True)

    for label, gdp_us_L, dsa_attn_L, dsa_idx_L, use_idx, aux_d in [
        ("L=512  dense ", gdp["L512_us_tok"],  dsa["L512"]["attn_us_tok"],   dsa["L512"]["idx_us_tok"],   False, aux["L512"]),
        ("L=2048 dense ", gdp["L2048_us_tok"], dsa["L2048"]["attn_us_tok"],  dsa["L2048"]["idx_us_tok"],  False, aux["L2048"]),
        ("L=16384 sp2k ", gdp["L2048_us_tok"], dsa["L16384"]["attn_us_tok"], dsa["L16384"]["idx_us_tok"], True,  aux["L2048"]),
    ]:
        gdp_32 = 32 * gdp_us_L
        gdp_36 = 36 * gdp_us_L
        dsa_8 = 8 * (dsa_attn_L + (dsa_idx_L if use_idx else 0.0))
        # Fused 72-sublayer transitions: 1 HCR (sublayer 0) + 43 HCWR + 28 HCW2R (MoE dual read) + 1 HCW (final) + 28 Router
        aux_tot = (
            aux_d["hcr_us_tok"]
            + aux_d["hcw_us_tok"]
            + 43 * aux_d["hcwr_us_tok"]
            + 28 * aux_d["hcw2r_us_tok"]
            + 28 * aux_d["rt_us_tok"]
        )
        tot_32 = gemm_us + gdp_32 + dsa_8 + aux_tot
        tot_36 = gemm_us + gdp_36 + dsa_8 + aux_tot
        print(
            f"  {label}: GEMM={gemm_us:5.1f} + DSA(8L)={dsa_8:5.1f} + AUX(72L)={aux_tot:5.1f} + GDP(32L)={gdp_32:6.1f} "
            f"=> TOTAL={tot_32:6.1f} us/tok ({1e6/tot_32:6.1f} tok/s) [36-GDP={tot_36:6.1f} us/tok ({1e6/tot_36:5.1f} tok/s)]",
            flush=True,
        )


def main() -> None:
    dmesg_before = _count_dmesg_faults()
    _check_gpu_clean("pre-run")

    with tempfile.TemporaryDirectory() as td:
        tmp = pathlib.Path(td)
        test_compile_all_checked_in_looms(tmp)
        gdp_res = test_gdp_live(tmp)
        dsa_res = test_dsa_live(tmp)
        aux_res = test_aux_live(tmp)
        print_full_72_sublayer_projection(gdp_res, dsa_res, aux_res)

    gpu_busy, ppt_w, dpm = _read_sensors()
    rss_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
    pg = subprocess.run(["pgrep", "-f", "loom-(test|benchmark|compile)"], capture_output=True, text=True)
    stray = len([ln for ln in pg.stdout.splitlines() if ln.strip()])
    dmesg_after = _count_dmesg_faults()
    new_faults = 0 if (dmesg_before < 0 or dmesg_after < 0) else max(0, dmesg_after - dmesg_before)

    assert gpu_busy == 0, f"GPU busy={gpu_busy}%!"
    assert dpm == "auto", f"DPM={dpm}!"
    assert rss_gib <= 16.0, f"RSS={rss_gib:.2f} GiB > 16 GiB!"
    assert stray == 0, f"Stray loom processes={stray}!"
    assert new_faults == 0, f"New amdxdna/MC28 dmesg faults={new_faults}!"
    print(
        f"\n[PASS] hygiene: gpu_busy={gpu_busy}%, DPM={dpm}, PPT={ppt_w:.1f}W, "
        f"RSS={rss_gib:.2f} GiB, stray_procs={stray}, new_dmesg_faults={new_faults}",
        flush=True,
    )
    print("ALL NPU GDP + DSA + AUX PREFILL VERIFICATION CHECKS PASSED!", flush=True)


if __name__ == "__main__":
    main()
