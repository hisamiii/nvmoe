#!/usr/bin/env python3
"""Live silicon parity & redline test suite for perf/npu-100tf-mxfp4 kernels on /dev/accel/accel0.

Verifies live on xdna://0?columns=8 (0% GPU, kfd_fds=0, render_fds=0, 0 B CPU weight touch, RSS <= 2 GiB):
  1. MXFP4 + 2:4 Sparse W-Stat N=1536 (gen_4k_mxfp4_sparse): cos_dq >= 0.9999, cos_fp32 >= 0.9999.
  2. MXFP4 + 2:4 Sparse A-Stat Full-N=3072 (gen_4k_mxfp4_sparse): cos_dq >= 0.9999, cos_fp32 >= 0.9999.
  3. MXFP4 Dense W-Stat N=2048, K=3072 (gen_4k_mxfp4_dense): cos_fp32 >= 0.9999.
  4. Single-Kernel Fused Exact 2-Pass Sparse W2 (gen_4k_w2_2pass_fast, k_p1=4096, k_p2=256):
     0.0% drop (p2_outside_max == 0.0), cos_dq >= 0.9999, cos_fp32 >= 0.9999.
  5. Single-Kernel Fused Exact 2-Pass Sparse W2 + ReLU^2 Cold-K Zero-Skip (k_p1=3584, k_p2=256):
     0.0% drop, cos_dq >= 0.9999, cos_fp32 >= 0.9999.
  6. Fused 2-Pass Sparse W2 + HC-WR (4L MLP) & HC-W2R (28L MoE) (gen_4k_w2_hcwr_fuse):
     S_cos >= 0.9999, mixA_cos >= 0.9999, ssA_cos >= 0.99999 (+ mixB_cos >= 0.9999, ssB_cos >= 0.99999).
  7. Hard redlines: kfd_fds == 0, render_fds == 0, no HIP/ROCm libs mapped, peak_rss <= 2.0 GiB.
"""
from __future__ import annotations

import ctypes
import os
import pathlib
import resource
import subprocess
import sys
import tempfile
import numpy as np

os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""

ROOT = pathlib.Path(__file__).resolve().parents[1]
KDIR = ROOT / "runtime" / "build" / "npu_kernels"
LOOM = "/home/q/Development/Scratch/loom-main/build/loom/src/loom/tools/loom-compile/loom-compile"
TGT = "amd.xdna.aie2p:amd.xdna.strix_halo.17f0_11"

sys.path.insert(0, str(ROOT / "kernels" / "npu"))
import gen_4k_dense_sparse as gds
import gen_4k_mxfp4_dense as gmd
import gen_4k_mxfp4_sparse as gms
import gen_4k_w2_2pass_fast as g2p
import gen_4k_w2_hcwr_fuse as gwh


def cos(a: np.ndarray, b: np.ndarray) -> float:
    af = a.ravel().astype(np.float64)
    bf = b.ravel().astype(np.float64)
    return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))


def check_zero_gpu() -> float:
    for p in pathlib.Path("/proc/self/fd").iterdir():
        try:
            tgt = os.readlink(p)
            assert "/dev/kfd" not in tgt, f"Redline violated: /dev/kfd open ({tgt})"
            assert "/dev/dri/renderD" not in tgt, f"Redline violated: render node open ({tgt})"
        except OSError:
            pass
    maps = pathlib.Path("/proc/self/maps").read_text()
    for bad in ("libamdhip", "libhsa-runtime", "librocblas", "libhipblas"):
        assert bad not in maps, f"Redline violated: {bad} mapped!"
    rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    assert rss_mib <= 2048.0, f"Redline violated: RSS {rss_mib:.1f} MiB > 2048 MiB!"
    return rss_mib


def compile_temp(tmp: pathlib.Path, name: str, src: str) -> pathlib.Path:
    lp, xp = tmp / f"{name}.loom", tmp / f"{name}.xdna"
    lp.write_text(src)
    r = subprocess.run([LOOM, f"--target={TGT}", f"--output={xp}", str(lp)], capture_output=True, text=True)
    assert r.returncode == 0, f"loom-compile failed for {name}: {r.stderr[:400]}"
    return xp


def load_hal():
    hal = ctypes.CDLL(str(ROOT / "runtime" / "build" / "libnc16_xdna_hal.so"))
    hal.nc16_xdna_open.restype = ctypes.c_void_p
    hal.nc16_xdna_open.argtypes = [ctypes.c_char_p]
    hal.nc16_xdna_close.argtypes = [ctypes.c_void_p]
    hal.nc16_xdna_load_elf.restype = ctypes.c_void_p
    hal.nc16_xdna_load_elf.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    hal.nc16_xdna_unload_elf.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    hal.nc16_xdna_lookup_kernel.restype = ctypes.c_void_p
    hal.nc16_xdna_lookup_kernel.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p]
    hal.nc16_xdna_alloc_buffer.restype = ctypes.c_void_p
    hal.nc16_xdna_alloc_buffer.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.POINTER(ctypes.c_void_p)]
    hal.nc16_xdna_free_buffer.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    hal.nc16_xdna_dispatch_sync.restype = ctypes.c_int
    hal.nc16_xdna_dispatch_sync.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32, ctypes.c_int, ctypes.POINTER(ctypes.c_uint64),
    ]
    return hal


def dispatch_n(hal, dev, xp: pathlib.Path, sym: str, ins: list[np.ndarray], out_bytes: int) -> np.ndarray:
    nb = len(ins) + 1
    bufs, hs_list, lens_list, flgs_list = [], [], [], []
    for arr in ins:
        hp = ctypes.c_void_p()
        b = hal.nc16_xdna_alloc_buffer(dev, arr.nbytes, 64, ctypes.byref(hp))
        assert b
        ctypes.memmove(hp.value, arr.ctypes.data, arr.nbytes)
        bufs.append(b); hs_list.append(b); lens_list.append(arr.nbytes); flgs_list.append(1)
    ho = ctypes.c_void_p()
    bo = hal.nc16_xdna_alloc_buffer(dev, out_bytes, 64, ctypes.byref(ho))
    assert bo
    bufs.append(bo); hs_list.append(bo); lens_list.append(out_bytes); flgs_list.append(2)
    ex = hal.nc16_xdna_load_elf(dev, str(xp).encode())
    assert ex, f"load_elf failed: {xp}"
    kn = hal.nc16_xdna_lookup_kernel(dev, ex, sym.encode())
    assert kn, f"lookup failed: {sym}"
    hs = (ctypes.c_void_p * nb)(*hs_list)
    offs = (ctypes.c_uint64 * nb)(*([0] * nb))
    lens = (ctypes.c_uint64 * nb)(*lens_list)
    flgs = (ctypes.c_uint32 * nb)(*flgs_list)
    ns = ctypes.c_uint64(0)
    rc = hal.nc16_xdna_dispatch_sync(dev, kn, hs, offs, lens, flgs, nb, 1, ctypes.byref(ns))
    assert rc == 0, f"dispatch_sync failed for {sym}: rc={rc}"
    raw = np.ctypeslib.as_array((ctypes.c_uint8 * out_bytes).from_address(ho.value)).copy()
    hal.nc16_xdna_unload_elf(dev, ex)
    for b in bufs:
        hal.nc16_xdna_free_buffer(dev, b)
    return raw


def make_relu2_test_a(rng: np.random.Generator, M: int, K: int, kp1: int, kp2: int) -> np.ndarray:
    A = np.zeros((M, K), dtype=np.float32)
    A[:, :kp2] = np.where(rng.random((M, kp2)) < 0.35, np.square(rng.standard_normal((M, kp2)).astype(np.float32)), 0.0)
    mid = np.where(rng.random((M, kp1 - kp2)) < 0.12, np.square(rng.standard_normal((M, kp1 - kp2)).astype(np.float32)), 0.0)
    mg = mid.reshape(M, -1, 4)
    om = np.argsort(-np.abs(mg), axis=-1)
    km = np.zeros_like(mg)
    for j in range(2):
        idx = om[..., j:j + 1]
        np.put_along_axis(km, idx, np.take_along_axis(mg, idx, axis=-1), axis=-1)
    A[:, kp2:kp1] = km.reshape(M, kp1 - kp2)
    return A


def main() -> None:
    check_zero_gpu()
    hal = load_hal()
    dev = hal.nc16_xdna_open(b"xdna://0?columns=8")
    assert dev
    rng = np.random.default_rng(100)

    with tempfile.TemporaryDirectory(prefix="nc16_100tf_test_") as td:
        tmp = pathlib.Path(td)

        # 1) MXFP4 + 2:4 Sparse W-Stat N=1536
        M1, N1, K1 = 3840, 1536, 4096
        xp1 = compile_temp(tmp, "t_wstat_n1536", gms.generate_mxfp4_wstat_sparse_w2(M=M1, N=N1, K=K1, m_blk=3, k_blk=512, kernel_name="t_wstat_n1536"))
        A1 = make_relu2_test_a(rng, M1, K1, K1, 0)
        qex1, a1_dq, _ = g2p.pack_qex_fused_2pass(A1, m_blk=3, k_blk=512, k_p1=K1, k_p2=0)
        nibs1 = rng.integers(0, 16, size=(N1, K1), dtype=np.uint8)
        sc1 = rng.integers(120, 132, size=(N1, K1 // 32), dtype=np.uint8)
        bev1, bod1, w1_dq = gms.pack_mxfp4_vshare_sparse_w(nibs1, sc1, k_blk=512)
        raw1 = dispatch_n(hal, dev, xp1, "t_wstat_n1536", [qex1, bev1, bod1], M1 * N1 * 2)
        got1 = gds.unpack_coalesced_pair_c(raw1.view(np.uint16), M1, N1, m_blk=3, tile_transposed=True, share_a=True)
        c1_dq, c1_fp = cos(got1, a1_dq @ w1_dq.T), cos(got1, A1 @ w1_dq.T)
        print(f"[1/6] MXFP4 Sparse W-Stat N=1536: cos_dq={c1_dq:.7f} cos_fp32={c1_fp:.7f}")
        assert c1_dq >= 0.9999 and c1_fp >= 0.9999

        # 2) MXFP4 + 2:4 Sparse A-Stat Full-N=3072
        M2, N2, K2 = 4096, 3072, 4096
        xp2 = compile_temp(tmp, "t_astat_n3072", gms.generate_mxfp4_astat_fulln_sparse_w2(M=M2, N=N2, K=K2, M_super=512, m_blk=2, k_blk=512, kernel_name="t_astat_n3072"))
        A2 = make_relu2_test_a(rng, M2, K2, K2, 0)
        qex2, _, a2_dq, _ = gms.pack_qex_astat(A2, M_super=512, m_blk=2, k_blk=512)
        nibs2 = rng.integers(0, 16, size=(N2, K2), dtype=np.uint8)
        sc2 = rng.integers(120, 132, size=(N2, K2 // 32), dtype=np.uint8)
        b2_u8, w2_dq = gms.pack_mxfp4_astat_sparse_w(nibs2, sc2, k_blk=512)
        raw2 = dispatch_n(hal, dev, xp2, "t_astat_n3072", [qex2, b2_u8], M2 * N2 * 2)
        got2 = gms.unpack_astat_pair_c(raw2.view(np.uint16), M2, N2, M_super=512, m_blk=2)
        c2_dq, c2_fp = cos(got2, a2_dq @ w2_dq.T), cos(got2, A2 @ w2_dq.T)
        print(f"[2/6] MXFP4 Sparse A-Stat N=3072: cos_dq={c2_dq:.7f} cos_fp32={c2_fp:.7f}")
        assert c2_dq >= 0.9999 and c2_fp >= 0.9999

        # 3) MXFP4 Dense W-Stat N=2048, K=3072
        M3, N3, K3 = 2048, 2048, 3072
        xp3 = compile_temp(tmp, "t_dn2048", gmd.generate_4k_mxfp4_dense_n2048(M=M3, kernel_name="t_dn2048"))
        A3 = rng.standard_normal((M3, K3)).astype(np.float32) * 0.25
        nibs3 = rng.integers(0, 16, size=(N3, K3), dtype=np.uint8)
        sc3 = rng.integers(120, 132, size=(N3, K3 // 32), dtype=np.uint8)
        a3_u8 = gds.pack_vshare_dense_a(A3, m_blk=2, k_blk=256)
        bev3, bod3, w3_dq = gmd.pack_mxfp4_dense_b_split(nibs3, sc3)
        raw3 = dispatch_n(hal, dev, xp3, "t_dn2048", [a3_u8, bev3, bod3], M3 * N3 * 2)
        got3 = gds.unpack_coalesced_pair_c(raw3.view(np.uint16), M3, N3, m_blk=2, tile_transposed=False, share_a=True)
        c3_fp = cos(got3, A3 @ w3_dq.T)
        print(f"[3/6] MXFP4 Dense W-Stat N=2048 : cos_fp32={c3_fp:.7f}")
        assert c3_fp >= 0.9999

        # 4) & 5) Production Fused Exact 2-Pass Sparse W2 (k_p1=4096 & k_p1=3584, k_p2=256)
        W4 = rng.standard_normal((768, 4096)).astype(np.float32) * 0.2
        for idx, kp1 in [(4, 4096), (5, 3584)]:
            sym = f"nc16_4k_w2_2pass_m3840_n768_k{kp1}_p256"
            xp = KDIR / f"{sym}.xdna"
            A4 = make_relu2_test_a(rng, 3840, 4096, kp1, 256)
            a4_u8, a4_dq, st4 = g2p.pack_qex_fused_2pass(A4, m_blk=3, k_blk=512, k_p1=kp1, k_p2=256)
            bev4, bod4, w4_dq = gds.pack_vshare_sparse_ey(W4[:, :kp1], k_blk=512, spr=1)
            raw4 = dispatch_n(hal, dev, xp, sym, [a4_u8, bev4, bod4], 3840 * 768 * 2)
            got4 = gds.unpack_coalesced_pair_c(raw4.view(np.uint16), 3840, 768, m_blk=3, tile_transposed=True, share_a=True)
            c4_dq, c4_fp = cos(got4, a4_dq[:, :kp1] @ w4_dq.T), cos(got4, A4 @ W4.T)
            print(f"[{idx}/6] Fused 2-Pass W2 k{kp1}+p256 : cos_dq={c4_dq:.7f} cos_fp32={c4_fp:.7f} p2_out={st4['p2_outside_max']:.1f}")
            assert st4["p2_outside_max"] == 0.0 and c4_dq >= 0.9999 and c4_fp >= 0.9999

        # 6) Fused 2-Pass Sparse W2 + HC-WR & HC-W2R
        for dual, tag in [(False, "hcwr"), (True, "hcw2r")]:
            M6 = 1024
            sym = f"t_w2_{tag}_m1024"
            xp6 = compile_temp(tmp, sym, gwh.generate_4k_w2_hcwr_fuse(M=M6, k_p1=4096, k_p2=256, dual=dual, kernel_name=sym))
            A6 = make_relu2_test_a(rng, M6, 4096, 4096, 256)
            W6 = rng.standard_normal((768, 4096)).astype(np.float32) * 0.15
            S_old = rng.standard_normal((M6, 3, 768)).astype(np.float32) * 0.5
            Yr = rng.standard_normal((M6, 768)).astype(np.float32) * 0.3 if dual else None
            wl, rtl, ral = rng.standard_normal(3).astype(np.float32), rng.standard_normal(3).astype(np.float32), rng.standard_normal(3).astype(np.float32)
            rbl = rng.standard_normal(3).astype(np.float32) if dual else None
            nwa = (1.0 + 0.1 * rng.standard_normal(768)).astype(np.float32)
            nwb = (1.0 + 0.1 * rng.standard_normal(768)).astype(np.float32) if dual else None
            a6, _, _ = gwh.pack_w2_hcwr_qex(A6, 4096, 256)
            b6, _ = gwh.pack_w2_hcwr_b(W6, 4096)
            s6 = gwh.pack_w2_hcwr_sin_and_hdr(S_old, wl, rtl, ral, nwa, dual=dual, Y_routed=Yr, read_b_logit=rbl, norm_w_b=nwb)
            o_b = 16 * (M6 // 128) * gwh.EP_CHUNKS * 2 * gwh.out_pkt_bytes(dual)
            raw6 = dispatch_n(hal, dev, xp6, sym, [a6, b6, s6], o_b)
            got6 = gwh.unpack_w2_hcwr_out(raw6, M6, dual=dual)
            sig = lambda z: 1.0 / (1.0 + np.exp(-z.astype(np.float64)))
            ww, ret, ra = (2.0 * sig(wl)).astype(np.float32), (1.0 - 0.1 * sig(-rtl)).astype(np.float32), sig(ral).astype(np.float32)
            u_ref = (A6 @ W6.T + Yr) if dual else (A6 @ W6.T)
            S_ref = ret[None, :, None] * S_old + ww[None, :, None] * u_ref[:, None, :]
            mixa = np.sum(ra[None, :, None] * S_ref, axis=1)
            sc_v, ma_v, sa_v = cos(got6["S_new"], S_ref), cos(got6["mix_a_gam"], mixa * nwa[None, :]), cos(got6["ss_a"], np.sum(mixa**2, axis=1))
            assert sc_v >= 0.9999 and ma_v >= 0.9999 and sa_v >= 0.99999
            if dual:
                rb = sig(rbl).astype(np.float32)
                mixb = np.sum(rb[None, :, None] * S_ref, axis=1)
                mb_v, sb_v = cos(got6["mix_b_gam"], mixb * nwb[None, :]), cos(got6["ss_b"], np.sum(mixb**2, axis=1))
                assert mb_v >= 0.9999 and sb_v >= 0.99999
                print(f"[6/6] Fused Sparse W2+{tag.upper():5s}     : S={sc_v:.6f} mixA={ma_v:.6f} ssA={sa_v:.7f} mixB={mb_v:.6f} ssB={sb_v:.7f}")
            else:
                print(f"[6/6] Fused Sparse W2+{tag.upper():5s}     : S={sc_v:.6f} mixA={ma_v:.6f} ssA={sa_v:.7f}")

    hal.nc16_xdna_close(dev)
    rss_mib = check_zero_gpu()
    print(f"ALL 6/6 LIVE SILICON PARITY TESTS PASSED! kfd_fds=0 render_fds=0 peak_rss={rss_mib:.1f} MiB <= 2048 MiB")


if __name__ == "__main__":
    main()
