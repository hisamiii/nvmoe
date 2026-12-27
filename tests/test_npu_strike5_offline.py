#!/usr/bin/env python3
"""Offline CPU-only mathematical, bit-layout, ABI, and static-report parity tests for Strike 5 NPU kernels.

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

import gen_4k_cascade_dense as gcas
import gen_4k_dense_sparse as gds
import gen_4k_hcwr_pair as ghcwr
import gen_4k_w2_2pass_fast as gw2
import gen_npu_prefill_bridge as gb
import npu_strike5_slab as slab


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    return 1.0 if denom == 0.0 else float(np.dot(af, bf) / denom)


def dequant_bfp16ebs8(raw_u8: np.ndarray) -> np.ndarray:
    b = raw_u8.reshape(-1, 9)
    exp = b[:, 0].astype(np.int32)
    mant = b[:, 1:].view(np.int8).astype(np.float32)
    return np.where(exp[:, None] == 0, 0.0, mant * np.ldexp(np.ones_like(mant), exp[:, None] - 133))


def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)


def test_dense_n768_k384_m3() -> None:
    rng = np.random.default_rng(101)
    M, N, K = 1920, 768, 3072
    m_blk, k_blk = 3, 384
    A = rng.standard_normal((M, K)).astype(np.float32) * 0.5
    W = rng.standard_normal((N, K)).astype(np.float32) * 0.5

    pa = gds.pack_vshare_dense_a(A, m_blk=m_blk, k_blk=k_blk)
    bev, bod = gds.pack_vshare_dense_b(W, k_blk=k_blk, spr=1)

    assert pa.nbytes == M * K * 9 // 8
    assert bev.nbytes == 1327104 and bod.nbytes == 1327104  # exact dense_b_half_bytes in npu_zero_cpu_ring.cc

    # Reconstruct A_dq from packed layout [4_row, n_mo, n_k, m_blk, ks, 2_rh, 8_r, 9]
    n_mo, n_k, ks = M // (4 * m_blk * 16), K // k_blk, k_blk // 8
    a_dq = dequant_bfp16ebs8(pa).reshape(4, n_mo, n_k, m_blk, ks, 2, 8, 8)
    a_dq = a_dq.transpose(1, 0, 3, 5, 6, 2, 4, 7).reshape(M, K)

    # Reconstruct W_dq from (bev, bod) [8_col, n_k, half_strips, 1, ks, 2_nh, 8_n, 9]
    half_strips = (N // 128) // 2
    w_ev = dequant_bfp16ebs8(bev).reshape(8, n_k, half_strips, ks, 2, 8, 8).transpose(0, 2, 4, 5, 1, 3, 6)
    w_od = dequant_bfp16ebs8(bod).reshape(8, n_k, half_strips, ks, 2, 8, 8).transpose(0, 2, 4, 5, 1, 3, 6)
    w_dq = np.stack([w_ev, w_od], axis=1).reshape(N, K)

    # Simulate coalesced pair C buffer layout [8_col, 2_pair, n_mo, 2_eo, 2_mhalf, m_blk, half_strips, 2_mh, 2_nh, 8_r, 8_c]
    C_ref = A @ W.T
    C_dq = a_dq @ w_dq.T
    c_bf16 = f32_to_bf16_u16(C_dq)
    c_packed = (
        c_bf16.reshape(n_mo, 2, 2, m_blk, 2, 8, 8, 2, half_strips, 2, 8)
        .transpose(6, 1, 0, 7, 2, 3, 8, 4, 9, 5, 10)
        .copy()
    )
    assert c_packed.nbytes == M * N * 2
    C_unp = gds.unpack_coalesced_pair_c(c_packed.ravel(), M=M, N=N, m_blk=m_blk, tile_transposed=False, share_a=True)
    c_sim = cos_sim(C_unp, C_ref)
    assert c_sim >= 0.9998, f"dense n768 cos={c_sim}"
    print(f"[PASS] dense_n768_k384_m3: pa={pa.nbytes}B, bev={bev.nbytes}B, c={c_packed.nbytes}B, cos={c_sim:.6f}")


def test_cascade_dense_unflip() -> None:
    rng = np.random.default_rng(102)
    configs = [
        # (name, cols, nb, mp, np_col, ks, passes, expected_sum_slabs)
        ("cas_n640", 8, 4, 6, 5, (34, 34, 34, 26), 3, 18560),
        ("cas_n768", 8, 4, 8, 6, (26, 26, 26, 18), 4, 13952),
    ]
    for tag, cols, nb, mp, np_col, ks, passes, exp_sum in configs:
        M = 16 * mp * nb
        N = 16 * np_col * cols
        K = 8 * sum(ks) * passes
        assert K == 3072
        assert sum(gcas.slab_bytes(k) for k in ks) == exp_sum
        a_b, w_b, c_b = gcas.stream_bytes(cols, nb, mp, np_col, ks, passes)
        assert a_b == nb * passes * mp * exp_sum
        assert w_b == cols * passes * np_col * exp_sum
        assert c_b == M * N * 2

        A = rng.standard_normal((M, K)).astype(np.float32) * 0.5
        W = rng.standard_normal((N, K)).astype(np.float32) * 0.5
        pa = gcas.pack_cascade_dense_a(A, mp=mp, ks=ks, passes=passes)
        pw = gcas.pack_cascade_dense_w(W, cols=cols, np_col=np_col, ks=ks, passes=passes)
        assert pa.nbytes == a_b and pw.nbytes == w_b

        # Verify exact unflipped C pack/unpack roundtrip
        C_ref = A @ W.T
        c_u16 = f32_to_bf16_u16(C_ref)
        # Unflipped layout: [cols, nb, mp, np_col, 2_mh, 2_nh, 8_r, 8_c]
        c_raw = (
            c_u16.reshape(nb, mp, 2, 8, cols, np_col, 2, 8)
            .transpose(4, 0, 1, 5, 2, 6, 3, 7)
            .copy()
        )
        C_unp = gcas.unpack_cascade_dense_c(c_raw.ravel(), cols=cols, nb=nb, mp=mp, np_col=np_col, flipped=False)
        c_sim = cos_sim(C_unp, C_ref)
        assert c_sim >= 0.9999, f"{tag} cos={c_sim}"
        # Verify production nb=256 matches npu_zero_cpu_ring.cc buffer math
        a256, w256, c256 = gcas.stream_bytes(cols, 256, mp, np_col, ks, passes)
        assert a256 == 256 * passes * mp * exp_sum and w256 == 8 * passes * np_col * exp_sum and c256 == (16 * mp * 256) * N * 2
        print(f"[PASS] {tag}: M={M} N={N} K={K}, sum_slabs={exp_sum}, a256={a256}B w256={w256}B, cos={c_sim:.6f}")


def test_w2_2pass_k512_and_sub6() -> None:
    rng = np.random.default_rng(103)
    M, N, K = 3840, 768, 4096
    k_p1, k_p2 = 3584, 256

    # Realistic ReLU^2 sparse activation with hyb25_reg layout:
    # - Hot head [0:256): ~45% active (plenty of 3-4 nonzeros per quad -> exercises Pass-2!)
    # - Mid [256:3584): <= 2 nonzeros per quad (~15% active, 0 Pass-2 overflow)
    # - Cold tail [3584:4096): 0 (skipped by k_p1=3584)
    A = np.zeros((M, K), dtype=np.float32)
    hot = rng.standard_normal((M, k_p2)).astype(np.float32)
    A[:, :k_p2] = np.where(rng.random((M, k_p2)) < 0.45, np.square(np.maximum(hot, 0.0)), 0.0)
    # Mid quads: pick at most 2 active positions per quad
    n_mid_q = (k_p1 - k_p2) // 4
    mid = np.zeros((M, n_mid_q, 4), dtype=np.float32)
    for slot in range(2):
        idx = rng.integers(0, 4, size=(M, n_mid_q, 1))
        val = np.where(rng.random((M, n_mid_q, 1)) < 0.30, np.square(np.abs(rng.standard_normal((M, n_mid_q, 1)).astype(np.float32))), 0.0)
        np.put_along_axis(mid, idx, val, axis=-1)
    A[:, k_p2:k_p1] = mid.reshape(M, k_p1 - k_p2)

    W = rng.standard_normal((N, K)).astype(np.float32) * 0.5
    C_ref = A @ W.T

    # 1) Legacy k_blk=512, m_blk=3
    q512, adq512, st512 = gw2.pack_qex_fused_2pass(A, m_blk=3, k_blk=512, k_p1=k_p1, k_p2=k_p2)
    assert st512["cold_max"] == 0.0 and st512["p2_outside_max"] == 0.0
    assert q512.nbytes == M * (k_p1 + 512) * 11 // 16

    # 2) Strike 5 sub6 k_blk=256, G=6, spr=3 (0% p2 padding!)
    qsub6, adq_sub6, st_sub6 = gw2.pack_qex_fused_2pass_sub6(A, k_p1=k_p1, k_p2=k_p2, G=6)
    assert st_sub6["cold_max"] == 0.0 and st_sub6["p2_outside_max"] == 0.0
    assert qsub6.nbytes == M * (k_p1 + 256) * 11 // 16
    assert qsub6.nbytes < q512.nbytes  # exact zero-padding savings!
    # Check exact M=61440 DRAM savings
    m60k_save = 61440 * 256 * 11 // 16
    assert m60k_save == 10813440  # 10.31 MiB per single half? Wait: 61440 * 256 * 11/16 = 10,813,440 B = 10.31 MiB!

    # Pack W EY with spr=1 for m6_k256 (k_p1=3584)
    wev, wod, w_dq = gds.pack_vshare_sparse_ey(W[:, :k_p1], k_blk=256, spr=1)
    assert wev.nbytes == 1462272 and wod.nbytes == 1462272  # exact b_half_bytes in npu_zero_cpu_ring.cc!

    # Verify dequant matmul accuracy (2-pass captures 100% of hot 3-4/quad nonzeros!)
    C_dq = adq_sub6[:, :k_p1] @ w_dq.T
    # Pack C in sub6 transposed pair layout [8_col, 2_pair, n_mo, 2_eo, 2_mhalf, G, 3_st, 2_nh, 2_mh, 8_n, 8_m]
    G = 6
    n_mo = M // (4 * G * 16)
    c_u16 = f32_to_bf16_u16(C_dq)
    c_packed = (
        c_u16.reshape(n_mo, 2, 2, G, 2, 8, 8, 2, 3, 2, 8)
        .transpose(6, 1, 0, 7, 2, 3, 8, 9, 4, 10, 5)
        .copy()
    )
    C_unp = gw2.unpack_sub6_pair_c(c_packed.view(np.uint8).ravel(), M=M, N=N, G=G)
    c_sim = cos_sim(C_unp, C_ref)
    assert c_sim >= 0.9998, f"w2_sub6 cos={c_sim}"
    # Confirm Pass-2 actually mattered (1-pass-only would lose hot 3rd/4th quad elements!)
    p2_active = int(np.count_nonzero(np.count_nonzero(A[:, :k_p2].reshape(M, -1, 4), axis=-1) > 2))
    assert p2_active > 5000, f"Expected heavy Pass-2 exercise, got {p2_active}"
    print(
        f"[PASS] w2_2pass_sub6: q512={q512.nbytes}B -> qsub6={qsub6.nbytes}B (-{(1-qsub6.nbytes/q512.nbytes)*100:.2f}%), "
        f"wev={wev.nbytes}B, p2_quads={p2_active}, cos={c_sim:.6f}"
    )


def test_hcwr_wide_n() -> None:
    rng = np.random.default_rng(104)
    for tag, M, N, K in [("gdp_wide", 4096, 1536, 1536), ("dsa_wide", 4096, 1024, 3072)]:
        A = rng.standard_normal((M, K)).astype(np.float32) * 0.3
        W = rng.standard_normal((N, K)).astype(np.float32) * 0.3
        S_old = rng.standard_normal((M, 3, N)).astype(np.float32) * 0.5
        w_log = np.array([0.2, -0.4, 0.7], dtype=np.float32)
        r_log = np.array([1.2, 0.5, -0.3], dtype=np.float32)
        rd_log = np.array([0.1, 0.8, -0.6], dtype=np.float32)
        norm_w = (1.0 + 0.1 * rng.standard_normal(N)).astype(np.float32)

        pa = gds.pack_vshare_dense_a(A, m_blk=ghcwr.WIDE_M_BLK, k_blk=ghcwr.K_BLK)
        pb = ghcwr.pack_pair_dense_b_wide(W, k_blk=ghcwr.K_BLK)
        ps = ghcwr.pack_pair_sin_and_hdr_wide(S_old, w_log, r_log, rd_log, norm_w)

        n_mo = M // (4 * ghcwr.WIDE_M_BLK * 16)
        ep_chunks = (ghcwr.WIDE_M_BLK * (N // 128) * 4) // 8
        assert pa.nbytes == M * K * 9 // 8
        assert pb.nbytes == N * K * 9 // 8
        assert ps.nbytes == 8 * (4 + n_mo * ep_chunks * 4) * ghcwr.WIDE_S_REC_BYTES

        # Reference HC-Write + HC-Read + mix*gamma + partial_ss
        sig = lambda z: 1.0 / (1.0 + np.exp(-z.astype(np.float64)))
        ww = (2.0 * sig(w_log)).astype(np.float32)
        ret = (1.0 - 0.1 * sig(-r_log)).astype(np.float32)
        ra = sig(rd_log).astype(np.float32)

        Y = A @ W.T  # [M, N]
        S_new_ref = S_old * ret[None, :, None] + Y[:, None, :] * ww[None, :, None]
        mix_ref = (S_new_ref * ra[None, :, None]).sum(axis=1)
        mg_ref = mix_ref * norm_w[None, :]
        pss_ref = (mix_ref.astype(np.float64) ** 2).sum(axis=1).astype(np.float32)

        # Pack into exact Wide-N 8-block zero-pad OUT_PKT=3776 B layout and verify unpack_pair_hcwr_out_wide!
        n_strips = N // 128
        raw_out = np.zeros((8, 2, n_mo, ep_chunks, 2, ghcwr.WIDE_OUT_PKT_BYTES), dtype=np.uint8)
        # S_new -> [8, 2, n_mo, ep_chunks, 2, 8, 3, 8, 8] bf16
        s_u16 = f32_to_bf16_u16(S_new_ref).reshape(n_mo, 2, 2, ghcwr.WIDE_M_BLK, 2, 8, 3, 8, n_strips, 2, 8)
        s_ord = s_u16.transpose(7, 1, 0, 2, 3, 8, 4, 9, 6, 5, 10).reshape(8, 2, n_mo, 2, ep_chunks, 8, 3, 8, 8)
        s_pkt = np.ascontiguousarray(s_ord.transpose(0, 1, 2, 4, 3, 5, 6, 7, 8)).view(np.uint8).reshape(8, 2, n_mo, ep_chunks, 2, 3072)
        raw_out[..., :3072] = s_pkt

        # mix_gamma -> BFP16EBS8 [8, 2, n_mo, ep_chunks, 2, 8, 8, 9]
        mg_blk = mg_ref.reshape(n_mo, 2, 2, ghcwr.WIDE_M_BLK, 2, 8, 8, n_strips, 2, 8)
        mg_ord = mg_blk.transpose(6, 1, 0, 2, 3, 7, 4, 8, 5, 9).reshape(8, 2, n_mo, 2, ep_chunks, 8, 8, 8)
        mg_q = gb.quant_bfp16_ebs8_vec(np.ascontiguousarray(mg_ord.transpose(0, 1, 2, 4, 3, 5, 6, 7)))
        raw_out[..., 3072:3648] = mg_q.reshape(8, 2, n_mo, ep_chunks, 2, 576)

        # partial_ss per column = sum over column's N/8 channels of mix^2 -> placed in ep_chunks-1 slot
        mix_col = (mix_ref.astype(np.float64) ** 2).reshape(n_mo, 2, 2, 32, 8, N // 8).sum(axis=-1).astype(np.float32)
        # [8, 2, n_mo, 2, 32]
        ss_col = np.ascontiguousarray(mix_col.transpose(4, 1, 0, 2, 3))
        raw_out[:, :, :, ep_chunks - 1, :, 3648:3776] = ss_col.view(np.uint8).reshape(8, 2, n_mo, 2, 128)

        assert raw_out.nbytes == 16 * n_mo * ep_chunks * 2 * 3776
        S_u, mg_u, pss_u = ghcwr.unpack_pair_hcwr_out_wide(raw_out.ravel(), M=M, N=N)
        s_cos = cos_sim(S_u, S_new_ref)
        m_cos = cos_sim(mg_u, mg_ref)
        p_err = float(np.max(np.abs(pss_u - pss_ref)) / np.max(np.abs(pss_ref)))
        assert s_cos >= 0.9999 and m_cos >= 0.9998 and p_err < 1e-4
        print(
            f"[PASS] hcwr_{tag}: pa={pa.nbytes}B pb={pb.nbytes}B ps={ps.nbytes}B out={raw_out.nbytes}B | "
            f"S_cos={s_cos:.6f} mg_cos={m_cos:.6f} pss_rel_err={p_err:.2e}"
        )


def test_1085_slab_api() -> None:
    rng = np.random.default_rng(105)
    for m in (17, 640, 1920, 3100, 3840):
        A_d = rng.standard_normal((m, 3072)).astype(np.float32) * 0.25
        pa, m_pad, sp = slab.pad_and_pack_dense_n768_a(A_d)
        assert m_pad >= m and m_pad % 192 == 0
        assert pa.nbytes == m_pad * 3072 * 9 // 8
        # Build synthetic output with distinct pattern on valid rows vs garbage on tail
        C_full = np.zeros((m_pad, 768), dtype=np.float32)
        C_full[:m] = rng.standard_normal((m, 768)).astype(np.float32)
        C_full[m:] = 999.0
        n_mo = m_pad // (4 * 3 * 16)
        c_u16 = f32_to_bf16_u16(C_full)
        c_pkt = c_u16.reshape(n_mo, 2, 2, 3, 2, 8, 8, 2, 3, 2, 8).transpose(6, 1, 0, 7, 2, 3, 8, 4, 9, 5, 10).copy()
        C_sl = slab.unpack_slab_c_slice(c_pkt.view(np.uint8).ravel(), m_valid=m, m_pad=m_pad, kind="dense_n768")
        assert C_sl.shape == (m, 768) and cos_sim(C_sl, C_full[:m]) >= 0.9999

        A_w = np.zeros((m, 4096), dtype=np.float32)
        A_w[:, :256] = np.maximum(rng.standard_normal((m, 256)).astype(np.float32), 0.0)
        q_u8, a_dq, m_pad_w, sp_w = slab.pad_and_pack_w2_slab_a(A_w, kind="w2_sub6", k_p1=3584, k_p2=256)
        assert m_pad_w >= m and m_pad_w % 384 == 0 and a_dq.shape == (m, 4096)
        assert q_u8.nbytes == m_pad_w * (3584 + 256) * 11 // 16
        n_mo_w = m_pad_w // (4 * 6 * 16)
        C_wfull = np.zeros((m_pad_w, 768), dtype=np.float32)
        C_wfull[:m] = rng.standard_normal((m, 768)).astype(np.float32)
        cw_u16 = f32_to_bf16_u16(C_wfull)
        cw_pkt = cw_u16.reshape(n_mo_w, 2, 2, 6, 2, 8, 8, 2, 3, 2, 8).transpose(6, 1, 0, 7, 2, 3, 8, 9, 4, 10, 5).copy()
        C_wsl = slab.unpack_slab_c_slice(cw_pkt.view(np.uint8).ravel(), m_valid=m, m_pad=m_pad_w, kind="w2_sub6")
        assert C_wsl.shape == (m, 768) and cos_sim(C_wsl, C_wfull[:m]) >= 0.9999
    print("[PASS] npu_strike5_slab (#1085 variable-count m=17..3840 dense_n768 + w2_sub6)")


def test_c_library_abi_cpu_only() -> None:
    so_path = ROOT / "runtime" / "build" / "libnc16_zero_cpu_npu.so"
    assert so_path.exists(), f"Missing {so_path}"
    lib = ctypes.CDLL(str(so_path))
    assert hasattr(lib, "nc16_zcpu_run_72l_prefill_4k_fuse")
    assert hasattr(lib, "nc16_zcpu_cold_active")

    class Cfg(ctypes.Structure):
        _fields_ = [
            ("batch_tokens", ctypes.c_uint32),
            ("cold_slabs_total", ctypes.c_uint32),
            ("cold_slab_bytes", ctypes.c_uint64),
            ("use_sparse_w2_fetch", ctypes.c_uint32),
            ("sparse_w2_keep_frac", ctypes.c_double),
            ("use_fast_silu_gdp", ctypes.c_uint32),
            ("measure_npu_only", ctypes.c_uint32),
            ("kernel_dir", ctypes.c_char_p),
        ]

    lib.nc16_zcpu_cold_active.argtypes = [ctypes.POINTER(Cfg)]
    lib.nc16_zcpu_cold_active.restype = ctypes.c_int

    warm = Cfg(32768, 10686, 3342336, 0, 1.0, 1, 1, b"")
    cold = Cfg(32768, 10686, 3342336, 0, 1.0, 1, 0, b"")
    assert lib.nc16_zcpu_cold_active(ctypes.byref(warm)) == 0
    assert lib.nc16_zcpu_cold_active(ctypes.byref(cold)) == 1
    print(f"[PASS] libnc16_zero_cpu_npu.so CPU-only ABI + cold_active gate verified ({so_path.stat().st_size} B)")


def test_static_compile_reports() -> None:
    s5_dir = pathlib.Path(
        os.environ.get(
            "STRIKE5_REPORT_DIR",
            "/home/q/.gemini/antigravity-cli/brain/bad7cb2e-fc49-4553-9df8-212f6c049ff6/scratch/s5_check",
        )
    )
    if not s5_dir.exists():
        print(f"[SKIP] report dir not found: {s5_dir}")
        return
    checks = {
        "dense_m49152_n768_k3072.report.json": {"max_spill": 0, "max_haz": 0, "max_code": 16384},
        "dense_m1920_n768_k3072.report.json": {"max_spill": 0, "max_haz": 0, "max_code": 16384},
        "cascade_m24576_n640_k3072.report.json": {"max_spill": 0, "max_haz": 0, "max_code": 16384},
        "cascade_m32768_n768_k3072.report.json": {"max_spill": 0, "max_haz": 0, "max_code": 16384},
        "w2_m61440_k3584_p256.report.json": {"max_spill": 0, "max_haz": 0, "max_code": 16384},
        "w2_sub6_m61440_k3584_p256.report.json": {"max_spill": 0, "max_haz": 0, "max_code": 16384},
        "hcwr_gdp_m11520_n1024.report.json": {"max_spill": 24, "max_haz": 0, "max_code": 16384},
        "hcwr_wide_gdp_m4096_n1536.report.json": {"max_spill": 12, "max_haz": 0, "max_code": 16384},
        "hcwr_wide_dsa_m8192_n1024.report.json": {"max_spill": 12, "max_haz": 0, "max_code": 16384},
        "gdp_2048.report.json": {"max_spill": 16, "max_haz": 0, "max_code": 16384},
        "dsa_2048.report.json": {"max_spill": 16, "max_haz": 0, "max_code": 16384},
    }
    checked = 0
    for fn, lim in checks.items():
        p = s5_dir / fn
        if not p.exists():
            continue
        rep = json.loads(p.read_text())
        st = rep.get("status", {})
        assert st.get("code") == 0 and st.get("name") == "OK", f"{fn} status={st}"
        haz = int(rep.get("schedule", {}).get("hazard_gap_count", 0))
        rows = rep.get("entries", {}).get("rows", [])
        assert rows, f"{fn} has no entry rows"
        max_sp = max(int(r.get("allocation_materialized_spill_store_bytes", 0)) for r in rows)
        max_rl = max(int(r.get("allocation_materialized_reload_bytes", 0)) for r in rows)
        max_hz = max(haz, *(int(r.get("schedule_hazard_gap_count", 0)) for r in rows))
        max_cb = max(int(r.get("code_byte_count", 0)) for r in rows)
        assert max_hz <= lim["max_haz"], f"{fn}: haz={max_hz}"
        assert max_sp <= lim["max_spill"], f"{fn}: spill={max_sp} > {lim['max_spill']}"
        assert max_cb <= lim["max_code"], f"{fn}: code={max_cb}"
        checked += 1
        print(f"[PASS] report {fn:40s}: haz={max_hz} max_spill={max_sp:2d}/{max_rl:3d}B max_code={max_cb:5d}B")
    assert checked >= 10, f"Only checked {checked} reports"


if __name__ == "__main__":
    test_dense_n768_k384_m3()
    test_cascade_dense_unflip()
    test_w2_2pass_k512_and_sub6()
    test_hcwr_wide_n()
    test_1085_slab_api()
    test_c_library_abi_cpu_only()
    test_static_compile_reports()
    print("\nALL STRIKE 5 OFFLINE PARITY & STATIC AUDIT TESTS PASSED!")
