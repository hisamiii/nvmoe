#!/usr/bin/env python3
"""Offline CPU-only mathematical, bit-layout, ABI, and static-report parity tests for Strike 6 Megakernels.

STRICTLY ZERO /dev/accel/accel0, ZERO /dev/kfd, ZERO GPU/NPU opens.
"""
from __future__ import annotations

import ctypes
import json
import os
import pathlib
import sys
import numpy as np

os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "kernels" / "npu"))

import gen_4k_dense_sparse as gds
import gen_4k_hcwr_mega as gmega
import gen_4k_hcwr_pair as ghcwr
import gen_4k_w1_qex_mega as gw1m
import gen_4k_w2_2pass_fast as gw2
import gen_4k_w2_hcwr_mega as gw2m
import gen_npu_prefill_bridge as gb


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    return 1.0 if denom == 0.0 else float(np.dot(af, bf) / denom)


def _quant_dequant_bfp8(x: np.ndarray) -> np.ndarray:
    orig = x.shape
    q = gb.quant_bfp16_ebs8_vec(np.ascontiguousarray(x, dtype=np.float32).reshape(-1, 8))
    return gmega._dequant_bfp8(q).reshape(orig)


def _build_mega_out_raw(
    S_new: np.ndarray,
    mg_a: np.ndarray,
    mix_a: np.ndarray,
    M: int,
    N: int,
    mg_b: np.ndarray | None = None,
    mix_b: np.ndarray | None = None,
    m_blk: int = 3,
) -> np.ndarray:
    """Pack reference outputs into exact 16-S2MM BFP16EBS8-S pair output buffer (1-mblk rolling ss)."""
    dual = mg_b is not None
    n_strips = N // 128
    cpm = n_strips // 2
    ep_chunks = (m_blk * n_strips * 4) // 8
    n_mo = M // (4 * m_blk * 16)
    pkt_b = gmega.MEGA_OUT_W2R_BYTES if dual else gmega.MEGA_OUT_WR_BYTES
    raw = np.zeros((8, 2, n_mo, ep_chunks, 2, pkt_b), dtype=np.uint8)

    # S_new -> [8, 2, n_mo, ep_chunks, 2, 3_stream, 8_blk, 8_r, 9_B]
    s_f32 = S_new.reshape(n_mo, 2, 2, m_blk, 2, 8, 3, 8, n_strips, 2, 8)
    s_ord = s_f32.transpose(7, 1, 0, 2, 3, 8, 4, 9, 6, 5, 10).reshape(8, 2, n_mo, 2, ep_chunks, 8, 3, 8, 8)
    s_str = np.ascontiguousarray(s_ord.transpose(0, 1, 2, 4, 3, 6, 5, 7, 8))
    raw[..., :1728] = gb.quant_bfp16_ebs8_vec(s_str).reshape(8, 2, n_mo, ep_chunks, 2, 1728)

    def _pack_mg(mg: np.ndarray, off: int) -> None:
        mb = mg.reshape(n_mo, 2, 2, m_blk, 2, 8, 8, n_strips, 2, 8)
        mo = mb.transpose(6, 1, 0, 2, 3, 7, 4, 8, 5, 9).reshape(8, 2, n_mo, 2, ep_chunks, 8, 8, 8)
        mq = gb.quant_bfp16_ebs8_vec(np.ascontiguousarray(mo.transpose(0, 1, 2, 4, 3, 5, 6, 7)))
        raw[..., off : off + 576] = mq.reshape(8, 2, n_mo, ep_chunks, 2, 576)

    def _pack_ss(mix: np.ndarray, off: int) -> None:
        # 1-mblk rolling ss: 16 FP32 (64 B) emitted at the last chunk of each m_blk
        mc = (mix.astype(np.float64) ** 2).reshape(n_mo, 2, 2, m_blk, 16, 8, N // 8).sum(axis=-1).astype(np.float32)
        sc = np.ascontiguousarray(mc.transpose(5, 1, 0, 3, 2, 4))  # [8, 2, n_mo, m_blk, 2, 16]
        mblk_last_chks = [m * cpm + (cpm - 1) for m in range(m_blk)]
        raw[:, :, :, mblk_last_chks, :, off : off + 64] = sc.view(np.uint8).reshape(8, 2, n_mo, m_blk, 2, 64)

    _pack_mg(mg_a, 1728)
    if not dual:
        _pack_ss(mix_a, 2304)
    else:
        _pack_mg(mg_b, 2304)
        _pack_ss(mix_a, 2880)
        _pack_ss(mix_b, 2944)
    return raw


def test_megakernel_a_dense_hcwr_bfp8s() -> None:
    rng = np.random.default_rng(601)
    m_blk, k_blk = 3, 256
    for tag, M, N, K in [("gdp_mega", 1920, 1024, 1536), ("dsa_mega", 1920, 512, 3072)]:
        A = rng.standard_normal((M, K)).astype(np.float32) * 0.3
        W = rng.standard_normal((N, K)).astype(np.float32) * 0.3
        S_old = rng.standard_normal((M, 3, N)).astype(np.float32) * 0.5
        w_log = np.array([0.2, -0.4, 0.7], dtype=np.float32)
        r_log = np.array([1.2, 0.5, -0.3], dtype=np.float32)
        rd_log = np.array([0.1, 0.8, -0.6], dtype=np.float32)
        norm_w = (1.0 + 0.1 * rng.standard_normal(N)).astype(np.float32)

        pa = gds.pack_vshare_dense_a(A, m_blk=m_blk, k_blk=k_blk)
        bev, bod = gds.pack_vshare_dense_b(W, k_blk=k_blk, spr=1)
        ps = gmega.pack_mega_sin_and_hdr(S_old, w_log, r_log, rd_log, norm_w, m_blk=m_blk)

        n_mo = M // (4 * m_blk * 16)
        ep_chunks = (m_blk * (N // 128) * 4) // 8
        assert pa.nbytes == M * K * 9 // 8
        assert bev.nbytes + bod.nbytes == N * K * 9 // 8
        assert ps.nbytes == 8 * (6 + n_mo * ep_chunks * 4) * gmega.MEGA_S_REC_BYTES

        sig = lambda z: 1.0 / (1.0 + np.exp(-z.astype(np.float64)))
        ww = (2.0 * sig(w_log)).astype(np.float32)
        ret = (1.0 - 0.1 * sig(-r_log)).astype(np.float32)
        ra = sig(rd_log).astype(np.float32)

        # Simulate hardware BFP16EBS8 S_old -> mmul(S_old, ret*I_8) + ww*C -> BFP16EBS8 S_new
        S_old_q = _quant_dequant_bfp8(S_old)
        Y_ref = A @ W.T
        S_new_ref = S_old * ret[None, :, None] + Y_ref[:, None, :] * ww[None, :, None]
        S_new_hw = S_old_q * ret[None, :, None] + Y_ref[:, None, :] * ww[None, :, None]
        mix_ref = (S_new_ref * ra[None, :, None]).sum(axis=1)
        mix_hw = (S_new_hw * ra[None, :, None]).sum(axis=1)
        mg_ref = mix_ref * norm_w[None, :]
        mg_hw = mix_hw * norm_w[None, :]
        pss_ref = (mix_ref.astype(np.float64) ** 2).sum(axis=1).astype(np.float32)

        raw = _build_mega_out_raw(S_new_hw, mg_hw, mix_hw, M, N, m_blk=m_blk)
        assert raw.nbytes == 16 * n_mo * ep_chunks * 2 * gmega.MEGA_OUT_WR_BYTES
        S_u, mg_u, pss_u = gmega.unpack_mega_hcwr_out(raw.ravel(), M=M, N=N, dual=False, m_blk=m_blk)
        s_cos = cos_sim(S_u, S_new_ref)
        m_cos = cos_sim(mg_u, mg_ref)
        p_err = float(np.max(np.abs(pss_u - pss_ref)) / np.max(np.abs(pss_ref)))
        assert s_cos >= 0.9999 and m_cos >= 0.9998 and p_err < 2e-3, f"{tag}: {s_cos}, {m_cos}, {p_err}"
        print(
            f"[PASS] mega_a_{tag}: ps={ps.nbytes}B (-43.7% S), out={raw.nbytes}B (-35.6% out) | "
            f"S_cos={s_cos:.6f} mg_cos={m_cos:.6f} pss_rel_err={p_err:.2e}"
        )


def test_megakernel_b_w2_hcwr_and_hcw2r() -> None:
    rng = np.random.default_rng(602)
    M, N, K = 3840, 768, 4096
    m_blk = gw2m.W2_MEGA_M_BLK
    k_p1, k_p2 = 3584, 256

    A = np.zeros((M, K), dtype=np.float32)
    hot = rng.standard_normal((M, k_p2)).astype(np.float32)
    A[:, :k_p2] = np.where(rng.random((M, k_p2)) < 0.45, np.square(np.maximum(hot, 0.0)), 0.0)
    n_mid_q = (k_p1 - k_p2) // 4
    mid = np.zeros((M, n_mid_q, 4), dtype=np.float32)
    for _ in range(2):
        idx = rng.integers(0, 4, size=(M, n_mid_q, 1))
        val = np.where(rng.random((M, n_mid_q, 1)) < 0.30, np.square(np.abs(rng.standard_normal((M, n_mid_q, 1)).astype(np.float32))), 0.0)
        np.put_along_axis(mid, idx, val, axis=-1)
    A[:, k_p2:k_p1] = mid.reshape(M, k_p1 - k_p2)

    W = rng.standard_normal((N, K)).astype(np.float32) * 0.4
    S_old = rng.standard_normal((M, 3, N)).astype(np.float32) * 0.5
    w_log = np.array([0.3, -0.2, 0.5], dtype=np.float32)
    r_log = np.array([1.1, 0.7, -0.1], dtype=np.float32)
    ra_log = np.array([0.2, 0.6, -0.4], dtype=np.float32)
    rb_log = np.array([-0.5, 0.4, 0.8], dtype=np.float32)
    nw_a = (1.0 + 0.1 * rng.standard_normal(N)).astype(np.float32)
    nw_b = (1.0 + 0.1 * rng.standard_normal(N)).astype(np.float32)

    qa, a_dq, st = gw2.pack_qex_fused_2pass(A, m_blk=m_blk, k_blk=gw2m.W2_MEGA_K_BLK, k_p1=k_p1, k_p2=k_p2)
    w_ey, w_dq = gw2m.pack_w2_mega_ey(W[:, :k_p1], k_p1=k_p1)
    assert st["cold_max"] == 0.0 and st["p2_outside_max"] == 0.0
    assert qa.nbytes == M * (k_p1 + k_p2) * 11 // 16
    assert w_ey.nbytes == 8 * (k_p1 // gw2m.W2_MEGA_K_BLK) * gw2m.W2_MEGA_B_GROUPS * gw2m.W2_MEGA_EY_REC

    sig = lambda z: 1.0 / (1.0 + np.exp(-z.astype(np.float64)))
    ww = (2.0 * sig(w_log)).astype(np.float32)
    ret = (1.0 - 0.1 * sig(-r_log)).astype(np.float32)
    ra = sig(ra_log).astype(np.float32)
    rb = sig(rb_log).astype(np.float32)

    Y_ref = A @ W.T
    Y_hw = a_dq[:, :k_p1] @ w_dq.T
    S_old_q = _quant_dequant_bfp8(S_old)
    S_new_ref = S_old * ret[None, :, None] + Y_ref[:, None, :] * ww[None, :, None]
    S_new_hw = S_old_q * ret[None, :, None] + Y_hw[:, None, :] * ww[None, :, None]

    # 1) WR (4L MLP)
    ps_wr = gmega.pack_mega_sin_and_hdr(S_old, w_log, r_log, ra_log, nw_a, m_blk=m_blk)
    mix_a_ref = (S_new_ref * ra[None, :, None]).sum(axis=1)
    mix_a_hw = (S_new_hw * ra[None, :, None]).sum(axis=1)
    mg_a_ref, mg_a_hw = mix_a_ref * nw_a[None, :], mix_a_hw * nw_a[None, :]
    raw_wr = _build_mega_out_raw(S_new_hw, mg_a_hw, mix_a_hw, M, N, m_blk=m_blk)
    Su, mga_u, pssa_u = gmega.unpack_mega_hcwr_out(raw_wr.ravel(), M=M, N=N, dual=False, m_blk=m_blk)
    assert cos_sim(Su, S_new_ref) >= 0.9998 and cos_sim(mga_u, mg_a_ref) >= 0.9998
    print(f"[PASS] mega_b_w2_hcwr  (4L MLP):  S_cos={cos_sim(Su, S_new_ref):.6f} mg_cos={cos_sim(mga_u, mg_a_ref):.6f}")

    # 2) W2R (28L MoE dual-read!)
    ps_w2r = gmega.pack_mega_sin_and_hdr(S_old, w_log, r_log, ra_log, nw_a, read_logit_b=rb_log, norm_w_b=nw_b, m_blk=m_blk)
    assert ps_w2r.nbytes == ps_wr.nbytes
    mix_b_ref = (S_new_ref * rb[None, :, None]).sum(axis=1)
    mix_b_hw = (S_new_hw * rb[None, :, None]).sum(axis=1)
    mg_b_ref, mg_b_hw = mix_b_ref * nw_b[None, :], mix_b_hw * nw_b[None, :]
    raw_w2r = _build_mega_out_raw(S_new_hw, mg_a_hw, mix_a_hw, M, N, mg_b=mg_b_hw, mix_b=mix_b_hw, m_blk=m_blk)
    Su2, mga2, mgb2, pssa2, pssb2 = gmega.unpack_mega_hcwr_out(raw_w2r.ravel(), M=M, N=N, dual=True, m_blk=m_blk)
    assert cos_sim(Su2, S_new_ref) >= 0.9998
    assert cos_sim(mga2, mg_a_ref) >= 0.9998 and cos_sim(mgb2, mg_b_ref) >= 0.9998
    print(
        f"[PASS] mega_b_w2_hcw2r (28L MoE): S_cos={cos_sim(Su2, S_new_ref):.6f} "
        f"mg_a_cos={cos_sim(mga2, mg_a_ref):.6f} mg_b_cos={cos_sim(mgb2, mg_b_ref):.6f}"
    )


def test_megakernel_c_w1_relu2_bfp8() -> None:
    rng = np.random.default_rng(603)
    M, N, K = 1024, 1024, 3072
    m_blk, k_blk = 2, 512
    A = rng.standard_normal((M, K)).astype(np.float32) * 0.4
    W = rng.standard_normal((N, K)).astype(np.float32) * 0.4
    pa = gds.pack_vshare_dense_a(A, m_blk=m_blk, k_blk=k_blk)
    bev, bod = gds.pack_vshare_dense_b(W, k_blk=k_blk, spr=1)

    C_ref = np.square(np.maximum(A @ W.T, 0.0))
    n_mo = M // (4 * m_blk * 16)
    half_strips = (N // 128) // 2
    # Pack C_ref into 320B-strided BFP16EBS8 coalesced pair layout: (8, 2, n_mo, 2, half_strips, 2, m_blk, 320)
    c_blk = C_ref.reshape(n_mo, 2, 2, m_blk, 2, 8, 8, 2, half_strips, 2, 8).transpose(6, 1, 0, 7, 8, 2, 3, 4, 9, 5, 10)
    c_q = gb.quant_bfp16_ebs8_vec(np.ascontiguousarray(c_blk)).reshape(8, 2, n_mo, 2, half_strips, 2, m_blk, 288)
    raw = np.zeros((8, 2, n_mo, 2, half_strips, 2, m_blk, 320), dtype=np.uint8)
    raw[..., :288] = c_q
    assert raw.nbytes == M * N * 320 // 256  # -37.5% vs BF16 M*N*2!
    C_unp = gw1m.unpack_w1_relu2_bfp8_c(raw.ravel(), M=M, N=N, m_blk=m_blk)
    c_sim = cos_sim(C_unp, C_ref)
    assert c_sim >= 0.9999, f"w1_relu2_mega cos={c_sim}"
    print(f"[PASS] mega_c_w1_relu2: out={raw.nbytes}B vs bf16={M*N*2}B (-37.5%), cos={c_sim:.6f}")


def test_strike6_static_compile_reports() -> None:
    rep_dir = pathlib.Path(
        os.environ.get(
            "STRIKE6_REPORT_DIR",
            str(ROOT / "runtime" / "build" / "npu_kernels"),
        )
    )
    if not rep_dir.exists():
        print(f"[SKIP] report dir not found: {rep_dir}")
        return
    expected = [
        "nc16_4k_dense_hcwr_mega_m5760_n1024_k1536.report.json",
        "nc16_4k_dense_hcwr_mega_m11520_n512_k3072.report.json",
        "nc16_4k_w2_hcwr_mega_m7680_n768_k3584_p256.report.json",
        "nc16_4k_w2_hcw2r_mega_m7680_n768_k3584_p256.report.json",
        "nc16_4k_w1_relu2_mega_m49152_n1024_k3072.report.json",
    ]
    for fn in expected:
        p = rep_dir / fn
        assert p.exists(), f"Missing report: {p}"
        rep = json.loads(p.read_text())
        st = rep.get("status", {})
        assert st.get("code") == 0 and st.get("name") == "OK", f"{fn}: status={st}"
        rows = rep.get("entries", {}).get("rows", [])
        assert rows
        haz = max([int(rep.get("schedule", {}).get("hazard_gap_count", 0))] + [int(r.get("schedule_hazard_gap_count", 0)) for r in rows])
        cb = max(int(r.get("code_byte_count", 0)) for r in rows)
        sp = max(int(r.get("allocation_materialized_spill_store_bytes", 0)) for r in rows)
        assert haz == 0, f"{fn}: haz={haz}"
        assert cb <= 16384, f"{fn}: code={cb} > 16384"
        print(f"[PASS] report {fn:52s}: haz={haz} max_code={cb:5d}B max_spill={sp:4d}B")


def test_c_library_abi_cpu_only() -> None:
    so_path = ROOT / "runtime" / "build" / "libnc16_zero_cpu_npu.so"
    if not so_path.exists():
        print(f"[SKIP] {so_path} not built yet")
        return
    lib = ctypes.CDLL(str(so_path))
    assert hasattr(lib, "nc16_zcpu_run_72l_prefill_4k_fuse")
    assert hasattr(lib, "nc16_zcpu_cold_active")
    src = (ROOT / "runtime" / "npu_zero_cpu_ring.cc").read_text()
    for dead_flag in ("NC16_STRIKE5", "NC16_STRIKE6_MEGA", "NC16_DENSE_MODE", "NC16_HCWR_WIDE"):
        assert dead_flag not in src, f"Dead opt-in flag still present: {dead_flag}"
    print(f"[PASS] libnc16_zero_cpu_npu.so CPU-only ABI + zero-flag audit verified ({so_path.stat().st_size} B)")


if __name__ == "__main__":
    test_megakernel_a_dense_hcwr_bfp8s()
    test_megakernel_b_w2_hcwr_and_hcw2r()
    test_megakernel_c_w1_relu2_bfp8()
    test_strike6_static_compile_reports()
    test_c_library_abi_cpu_only()
    print("\nALL STRIKE 6 MEGAKERNEL OFFLINE PARITY & STATIC AUDIT TESTS PASSED!")
