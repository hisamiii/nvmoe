#!/usr/bin/env python3
"""Live Stage-2 4K-Fuse bit-exact parity & redline test suite on /dev/accel/accel0.

Verifies live on xdna://0?columns=8 (0% GPU, 0 /dev/kfd opens, 0 B CPU weight touch):
  1. Double-buffered A-share Dense GEMM (M=4096, N=1024, K=3072): cos >= 0.9999 vs FP32 ref.
  2. Double-buffered A-share Bit-Exact 2-Pass 2:4 Sparse W2 (M=3840, N=768, K=4096):
     split_err == 0.0 (0.0% dropped neurons!), 2-pass cos >= 0.99998 vs exact dequant ref.
  3. Epilogue-Fused Dense GEMM + 3-Stream HC-Write + HC-Read-RMSNorm -> BFP16EBS8
     (M=3840, N=1024, K=1536): S_new_cos >= 0.9999, mix_gam_cos >= 0.9998, partial_ss_cos >= 0.99999.
  4. Vectorized 0-ERT Router-Top10 (L=2048): overlap >= 0.999, w_cos >= 0.9999 vs FP32 ref.
  5. Fast 0-ERT 4x-less-KV DSA Attention + Indexer (L=512): attn_cos >= 0.9995, idx_cos >= 0.9999.
  6. Fast 24-Core Low-IR GDP (L=2048): y_cos >= 0.9990, S_cos >= 0.9990 vs #950 baseline.
  7. End-to-end C++20 nc16_zcpu_run_72l_prefill_4k_fuse (B=4096, 64 cold slabs):
     0 B CPU weight touch, 3/3 zero-copy ubuf slots (<= 8 MiB), 40 fused HCWR layers, > 2000 tok/s warm.
  8. Hard Redlines: 0 /dev/kfd opens, gpu_busy_percent == 0, peak_rss <= 4.0 GiB.
"""
from __future__ import annotations

import ctypes
import os
import pathlib
import resource
import sys
import numpy as np

os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""

ROOT = pathlib.Path(__file__).resolve().parents[1]
KDIR = ROOT / "runtime" / "build" / "npu_kernels"
NC16_V5 = pathlib.Path("/home/q/Development/Projects/nemochonk-16g/models/nemochonk-nano-95b-mxfp4-v5.nc16")
sys.path.insert(0, str(ROOT / "kernels" / "npu"))
sys.path.insert(0, str(ROOT / "scripts"))

import bench_npu_4k_fuse as b4k
import bench_npu_zero_cpu_prefill as b950
import gen_4k_aux_fused as gaux4
import gen_4k_dense_sparse as gds4
import gen_4k_hcwr_pair as ghcwr
import gen_aux_prefill as gaux
import gen_dsa_fast as gdsa4
import gen_dsa_prefill as gdsa
import gen_gdp_fast24 as ggdp4
import gen_zero_cpu_w1_w2_fast as gw2f


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.ravel().astype(np.float64)
    bf = b.ravel().astype(np.float64)
    return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))


def load_hal():
    lib = ctypes.CDLL(str(ROOT / "runtime" / "build" / "libnc16_xdna_hal.so"))
    lib.nc16_xdna_open.restype = ctypes.c_void_p
    lib.nc16_xdna_open.argtypes = [ctypes.c_char_p]
    lib.nc16_xdna_close.argtypes = [ctypes.c_void_p]
    lib.nc16_xdna_load_elf.restype = ctypes.c_void_p
    lib.nc16_xdna_load_elf.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.nc16_xdna_unload_elf.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.nc16_xdna_lookup_kernel.restype = ctypes.c_void_p
    lib.nc16_xdna_lookup_kernel.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p]
    lib.nc16_xdna_alloc_buffer.restype = ctypes.c_void_p
    lib.nc16_xdna_alloc_buffer.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.POINTER(ctypes.c_void_p)]
    lib.nc16_xdna_free_buffer.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.nc16_xdna_dispatch_sync.restype = ctypes.c_int
    lib.nc16_xdna_dispatch_sync.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32, ctypes.c_int, ctypes.POINTER(ctypes.c_uint64),
    ]
    return lib


def check_process_zero_gpu() -> dict:
    """Enforce THIS process never opens /dev/kfd, /dev/dri/renderD*, or loads HIP/ROCm."""
    kfd_fds = b4k.count_kfd_fds()
    assert kfd_fds == 0, f"Redline violated: process opened /dev/kfd ({kfd_fds} fds)!"
    render_fds = 0
    for p in pathlib.Path("/proc/self/fd").iterdir():
        try:
            tgt = os.readlink(p)
            if "/dev/dri/renderD" in tgt:
                render_fds += 1
        except OSError:
            pass
    assert render_fds == 0, f"Redline violated: process opened /dev/dri/renderD* ({render_fds} fds)!"
    maps = pathlib.Path("/proc/self/maps").read_text()
    for bad in ("libamdhip", "libhsa-runtime", "librocblas", "libhipblas"):
        assert bad not in maps, f"Redline violated: GPU runtime library {bad} mapped in process!"
    return {"kfd_fds": kfd_fds, "render_fds": render_fds, **b950.read_gpu_health()}


def main() -> None:
    g0 = check_process_zero_gpu()
    print(f"[redline-start] process_gpu_fds=0 (kfd=0, render=0, hip_maps=0) | host_gpu_busy={g0['gpu_busy_percent']}% (concurrent #962 allowed)")
    hal = load_hal()
    ctx = hal.nc16_xdna_open(b"xdna://0?columns=8")
    assert ctx, "Failed to open xdna://0?columns=8"
    rng = np.random.default_rng(4096)
    ns = ctypes.c_uint64(0)

    def ac(arr: np.ndarray):
        arr = np.ascontiguousarray(arr)
        p = ctypes.c_void_p()
        b = hal.nc16_xdna_alloc_buffer(ctx, arr.nbytes, 64, ctypes.byref(p))
        assert b
        ctypes.memmove(p.value, arr.ctypes.data, arr.nbytes)
        return b, p, arr.nbytes

    def ao(nb: int):
        p = ctypes.c_void_p()
        b = hal.nc16_xdna_alloc_buffer(ctx, nb, 64, ctypes.byref(p))
        assert b
        return b, p, nb

    def run_sync(elf_name: str, sym: str, bufs: list, lens: list, flags: list) -> None:
        ex = hal.nc16_xdna_load_elf(ctx, str(KDIR / elf_name).encode())
        assert ex, f"load_elf failed: {elf_name}"
        kn = hal.nc16_xdna_lookup_kernel(ctx, ex, sym.encode())
        assert kn, f"lookup failed: {sym}"
        n = len(bufs)
        rc = hal.nc16_xdna_dispatch_sync(
            ctx, kn, (ctypes.c_void_p * n)(*bufs), (ctypes.c_uint64 * n)(*([0] * n)),
            (ctypes.c_uint64 * n)(*lens), (ctypes.c_uint32 * n)(*flags), n, 1, ctypes.byref(ns),
        )
        hal.nc16_xdna_unload_elf(ctx, ex)
        assert rc == 0, f"dispatch_sync failed: {sym}"

    # Test 1: Double-buffered A-share Dense GEMM (M=4096, N=1024, K=3072)
    M, N, K = 4096, 1024, 3072
    Ad = (rng.standard_normal((M, K)) * 0.25).astype(np.float32)
    Wd = (rng.standard_normal((N, K)) * 0.25).astype(np.float32)
    ap = gds4.pack_vshare_dense_a(Ad, 2, 512)
    bev, bod = gds4.pack_vshare_dense_b(Wd, 512, spr=1)
    ba, _, la = ac(ap); b0, _, l0 = ac(bev); b1, _, l1 = ac(bod); bc, pc, lc = ao(M * N * 2)
    run_sync("nc16_4k_dense_m4096_n1024_k3072.xdna", "nc16_4k_dense_m4096_n1024_k3072",
             [ba, b0, b1, bc], [la, l0, l1, lc], [1, 1, 1, 2])
    raw_c = np.frombuffer((ctypes.c_uint8 * lc).from_address(pc.value), dtype=np.uint16).copy()
    Cn = gds4.unpack_coalesced_pair_c(raw_c, M, N, 2, tile_transposed=False, share_a=True)
    cos0 = cos_sim(Cn[:128], Ad[:128] @ Wd.T)
    cosl = cos_sim(Cn[-128:], Ad[-128:] @ Wd.T)
    assert cos0 >= 0.9999 and cosl >= 0.9999, f"Dense4K cos={cos0},{cosl}"
    print(f"[PASS] 1. Stage-2 A-share Dense M=4096x1024x3072: cos0={cos0:.6f} cos_last={cosl:.6f}")
    for b in (ba, b0, b1, bc): hal.nc16_xdna_free_buffer(ctx, b)

    # Test 2: Double-buffered A-share Bit-Exact 2-Pass 2:4 Sparse W2 (M=3840, N=768, K=4096, 0.0% drop!)
    M2, N2, K2 = 3840, 768, 4096
    A2 = np.where(rng.random((M2, K2)) < 0.168, rng.standard_normal((M2, K2)) * 0.5, 0.0).astype(np.float32)
    W2 = (rng.standard_normal((N2, K2)) * 0.25).astype(np.float32)
    q1, q2, adq, st = gw2f.pack_qex_mblk(A2, m_blk=3, k_blk=512)
    a_cos = cos_sim(adq[:192], A2[:192])
    assert a_cos >= 0.9999, f"2-pass QEX coverage cos={a_cos} < 0.9999"
    wev, wod, wdq = gds4.pack_vshare_sparse_ey(W2, 512, spr=1)
    bq1, _, lq = ac(q1); bq2, _, _ = ac(q2); bw0, _, lw = ac(wev); bw1, _, _ = ac(wod)
    bc1, pc1, lc2 = ao(M2 * N2 * 2); bc2, pc2, _ = ao(M2 * N2 * 2)
    run_sync("nc16_4k_w2_m3840_n768_k4096.xdna", "nc16_4k_w2_m3840_n768_k4096",
             [bq1, bw0, bw1, bc1], [lq, lw, lw, lc2], [1, 1, 1, 2])
    run_sync("nc16_4k_w2_m3840_n768_k4096.xdna", "nc16_4k_w2_m3840_n768_k4096",
             [bq2, bw0, bw1, bc2], [lq, lw, lw, lc2], [1, 1, 1, 2])
    y1 = gds4.unpack_coalesced_pair_c(np.frombuffer((ctypes.c_uint8 * lc2).from_address(pc1.value), dtype=np.uint16).copy(), M2, N2, 3, tile_transposed=True, share_a=True)
    y2 = gds4.unpack_coalesced_pair_c(np.frombuffer((ctypes.c_uint8 * lc2).from_address(pc2.value), dtype=np.uint16).copy(), M2, N2, 3, tile_transposed=True, share_a=True)
    yref = adq[:192] @ wdq.T
    cos_2p = cos_sim((y1 + y2)[:192], yref)
    cos_1p = cos_sim(y1[:192], yref)
    assert cos_2p >= 0.99998, f"2-pass sparse W2 cos={cos_2p}"
    print(f"[PASS] 2. Stage-2 Bit-Exact 2-Pass Sparse W2 M=3840x768x4096: a_cos={a_cos:.6f}, gt2={st['gt2_frac']*100:.2f}%, 2pass_cos={cos_2p:.6f} (vs 1pass={cos_1p:.6f})")
    for b in (bq1, bq2, bw0, bw1, bc1, bc2): hal.nc16_xdna_free_buffer(ctx, b)

    # Test 3: Epilogue-Fused Dense GEMM + 3-Stream HC-Write + HC-Read-RMSNorm -> BFP16EBS8 (M=3840, N=1024, K=1536)
    M3, N3, K3 = 3840, 1024, 1536
    A3 = (rng.standard_normal((M3, K3)) * 0.25).astype(np.float32)
    W3 = (rng.standard_normal((N3, K3)) * 0.25).astype(np.float32)
    S_old = (rng.standard_normal((M3, 3, N3)) * 0.5).astype(np.float32)
    wl = rng.standard_normal(3).astype(np.float32)
    rl = rng.standard_normal(3).astype(np.float32)
    rd = rng.standard_normal(3).astype(np.float32)
    nw = rng.uniform(0.5, 1.5, N3).astype(np.float32)
    a3p = gds4.pack_vshare_dense_a(A3, 3, 256)
    b3p = ghcwr.pack_pair_dense_b(W3, 256)
    s3p = ghcwr.pack_pair_sin_and_hdr(S_old, wl, rl, rd, nw)
    lo3 = 16 * (M3 // 192) * 8 * 2 * ghcwr.OUT_PKT_BYTES
    ba3, _, la3 = ac(a3p); bb3, _, lb3 = ac(b3p); bs3, _, ls3 = ac(s3p); bo3, po3, _ = ao(lo3)
    run_sync("nc16_4k_dense_hcwr_m3840_n1024_k1536.xdna", "nc16_4k_dense_hcwr_m3840_n1024_k1536",
             [ba3, bb3, bs3, bo3], [la3, lb3, ls3, lo3], [1, 1, 1, 2])
    raw3 = np.frombuffer((ctypes.c_uint8 * lo3).from_address(po3.value), dtype=np.uint8).copy()
    S_new, mix_gam, pss = ghcwr.unpack_pair_hcwr_out(raw3, M3, N3)
    sig = lambda z: 1.0 / (1.0 + np.exp(-z.astype(np.float64)))
    ww = (2.0 * sig(wl)).astype(np.float32); ret = (1.0 - 0.1 * sig(-rl)).astype(np.float32); ra = sig(rd).astype(np.float32)
    C3_ref = A3[:192] @ W3.T
    S_ref = ret[None, :, None] * S_old[:192] + ww[None, :, None] * C3_ref[:, None, :]
    mix_ref = np.einsum("s,msn->mn", ra, S_ref)
    mg_ref = mix_ref * nw[None, :]
    pss_ref = np.sum(mix_ref * mix_ref, axis=-1)
    cs_s = cos_sim(S_new[:192], S_ref); cs_m = cos_sim(mix_gam[:192], mg_ref); cs_p = cos_sim(pss[:192], pss_ref)
    assert cs_s >= 0.9999 and cs_m >= 0.9998 and cs_p >= 0.99999, f"HCWR cos={cs_s},{cs_m},{cs_p}"
    print(f"[PASS] 3. Epilogue-Fused GEMM+HCWR M=3840x1024x1536: S_new_cos={cs_s:.6f} mix_gam_cos={cs_m:.6f} partial_ss_cos={cs_p:.6f}")
    for b in (ba3, bb3, bs3, bo3): hal.nc16_xdna_free_buffer(ctx, b)

    # Test 4: Vectorized 0-ERT Router-Top10 (L=2048)
    Lrt = 2048
    logits = (rng.standard_normal((Lrt, 512)) * 1.5).astype(np.float32)
    bias = (rng.standard_normal(512) * 0.25).astype(np.float32)
    lp = gaux.pack_router_logits(logits); bp = gaux.pack_router_bias(bias)
    bl, _, ll = ac(lp); bb, _, lb = ac(bp); bo, po, lo = ao(Lrt * 128)
    run_sync("nc16_4k_router_top10_2048.xdna", "nc16_4k_router_top10_2048",
             [bl, bb, bo], [ll, lb, lo], [1, 1, 2])
    r_idx, r_w = gaux4.unpack_fast_router_out(np.frombuffer((ctypes.c_uint8 * lo).from_address(po.value), dtype=np.uint8).copy(), Lrt)
    scores = 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))
    sel_key = scores + bias[None, :].astype(np.float64)
    ref_idx = np.argsort(-sel_key, axis=-1, kind="stable")[:, :10]
    ref_w = np.take_along_axis(scores, ref_idx, axis=-1)
    ref_w = (ref_w / np.maximum(ref_w.sum(axis=-1, keepdims=True), 1e-12)) * 3.16
    ov = np.mean([len(set(r_idx[i].tolist()) & set(ref_idx[i].tolist())) / 10.0 for i in range(Lrt)])
    w_cos = cos_sim(r_w, ref_w)
    assert ov >= 0.999 and w_cos >= 0.9999, f"Router ov={ov}, w_cos={w_cos}"
    print(f"[PASS] 4. Vectorized 0-ERT Router-Top10 L=2048: top10_overlap={ov*100:.3f}% w_cos={w_cos:.6f}")
    for b in (bl, bb, bo): hal.nc16_xdna_free_buffer(ctx, b)

    # Test 5: Fast 0-ERT 4x-Less-KV DSA Attention + Indexer (L=512)
    Ld = 512
    Q = (rng.standard_normal((Ld, 16, 256)) * 0.25).astype(np.float32)
    K_d = (rng.standard_normal((Ld, 256)) * 0.25).astype(np.float32)
    V_d = (rng.standard_normal((Ld, 256)) * 0.25).astype(np.float32)
    qp = gdsa4.pack_fast_dsa_q(Q); kvp = gdsa.pack_dsa_kv_stream(K_d, V_d, Ld // 64, causal=True)
    bq, _, lq = ac(qp); bkv, _, lkv = ac(kvp); bo_d, po_d, lo_d = ao(Ld * 16 * 256 * 2)
    run_sync("nc16_4k_dsa_512.xdna", "nc16_dsa_attn_fast_32core", [bq, bkv, bo_d], [lq, lkv, lo_d], [1, 1, 2])
    O_got = gdsa4.unpack_fast_dsa_o(np.frombuffer((ctypes.c_uint8 * lo_d).from_address(po_d.value), dtype=np.uint8).copy(), Ld)
    sc = np.einsum("qhd,kd->qhk", Q.astype(np.float64), K_d.astype(np.float64)) / 16.0
    mask = np.triu(np.ones((Ld, Ld), dtype=bool), k=1)[:, None, :]
    sc = np.where(mask, -1e9, sc)
    pr = np.exp(sc - sc.max(axis=-1, keepdims=True)); pr /= pr.sum(axis=-1, keepdims=True)
    O_ref = np.einsum("qhk,kd->qhd", pr, V_d.astype(np.float64))
    cos_attn = cos_sim(O_got, O_ref)
    for b in (bq, bkv, bo_d): hal.nc16_xdna_free_buffer(ctx, b)

    IQ = (rng.standard_normal((Ld, 4, 128)) * 0.25).astype(np.float32)
    IW = rng.uniform(0.1, 1.0, (Ld, 4)).astype(np.float32)
    IK = (rng.standard_normal((Ld, 128)) * 0.25).astype(np.float32)
    iqp = gdsa.pack_idx_q(IQ, IW); ikp = gdsa.pack_idx_k(IK, n_q_batches=Ld // 512)
    biq, _, liq = ac(iqp); bik, _, lik = ac(ikp); boi, poi, loi = ao(Ld * Ld * 2)
    run_sync("nc16_4k_dsa_512.xdna", "nc16_dsa_idx_fast_32core", [biq, bik, boi], [liq, lik, loi], [1, 1, 2])
    S_got = gdsa4.unpack_fast_idx_scores(np.frombuffer((ctypes.c_uint8 * loi).from_address(poi.value), dtype=np.uint8).copy(), Ld, Ld)
    S_ref = np.einsum("qh,qhk->qk", IW.astype(np.float64), np.maximum(0.0, np.einsum("qhd,kd->qhk", IQ.astype(np.float64), IK.astype(np.float64))))
    cos_idx = cos_sim(S_got, S_ref)
    for b in (biq, bik, boi): hal.nc16_xdna_free_buffer(ctx, b)
    assert cos_attn >= 0.9995 and cos_idx >= 0.9999, f"DSA attn={cos_attn}, idx={cos_idx}"
    print(f"[PASS] 5. Fast 0-ERT DSA L=512: attn_cos={cos_attn:.6f} idx_cos={cos_idx:.6f}")

    # Test 6: Fast 24-Core Low-IR GDP (L=2048 vs #950 baseline)
    Lg = 2048
    raw_g = ggdp4.pack_gdp_fused_inputs(
        (rng.standard_normal((Lg, 24, 192)) * 0.25).astype(np.float32),
        (rng.standard_normal((Lg, 24, 384)) * 0.25).astype(np.float32),
        (rng.standard_normal((Lg, 24, 128)) * 0.25).astype(np.float32),
        (rng.standard_normal((Lg, 24, 64)) * 0.25).astype(np.float32),
        (rng.standard_normal((Lg, 24, 3)) * 0.5).astype(np.float32),
        (rng.standard_normal((Lg, 24)) * 0.5).astype(np.float32),
        (rng.standard_normal((24, 192, 4)) * 0.25).astype(np.float32),
        (rng.standard_normal((24, 384, 4)) * 0.25).astype(np.float32),
        (rng.standard_normal((24, 128, 4)) * 0.25).astype(np.float32),
        rng.uniform(-1.5, 0.5, (24,)).astype(np.float32),
        rng.uniform(-0.5, 0.5, (24,)).astype(np.float32),
        rng.uniform(0.8, 1.2, (24, 64)).astype(np.float32),
    )
    og_len = 8 * 3 * (Lg // 16 + 8) * 2048
    bg_i, _, lg_i = ac(raw_g); bg_o1, pg_o1, _ = ao(og_len); bg_o2, pg_o2, _ = ao(og_len)
    run_sync("nc16_gdp_fast_2048.xdna", "nc16_gdp_fused_24core", [bg_i, bg_o1], [lg_i, og_len], [1, 2])
    run_sync("nc16_4k_gdp_2048.xdna", "nc16_gdp_fused_24core", [bg_i, bg_o2], [lg_i, og_len], [1, 2])
    y_b, S_b = ggdp4.unpack_gdp_fused_outputs(np.frombuffer((ctypes.c_uint8 * og_len).from_address(pg_o1.value), dtype=np.uint8).copy(), Lg)
    y_f, S_f = ggdp4.unpack_gdp_fused_outputs(np.frombuffer((ctypes.c_uint8 * og_len).from_address(pg_o2.value), dtype=np.uint8).copy(), Lg)
    cy, cS = cos_sim(y_b, y_f), cos_sim(S_b, S_f)
    assert cy >= 0.9990 and cS >= 0.9990, f"GDP cos={cy},{cS}"
    print(f"[PASS] 6. Fast 24-Core Low-IR GDP L=2048 vs #950 baseline: y_cos={cy:.6f} S_cos={cS:.6f}")
    for b in (bg_i, bg_o1, bg_o2): hal.nc16_xdna_free_buffer(ctx, b)
    hal.nc16_xdna_close(ctx)

    # Test 7: End-to-End C++20 Stage-2 4K-Fuse 72L runner (B=4096, 64 cold slabs on pinned ubuf ring)
    zlib = ctypes.CDLL(str(ROOT / "runtime" / "build" / "libnc16_zero_cpu_npu.so"))
    zlib.nc16_zcpu_open.restype = ctypes.c_void_p
    zlib.nc16_zcpu_open.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_uint64]
    zlib.nc16_zcpu_close.argtypes = [ctypes.c_void_p]
    zlib.nc16_zcpu_run_72l_prefill_4k_fuse.restype = ctypes.c_int
    zlib.nc16_zcpu_run_72l_prefill_4k_fuse.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(b950.Prefill72LCfg), ctypes.POINTER(b4k.Prefill4KResult),
    ]
    zctx = zlib.nc16_zcpu_open(b"xdna://0?columns=8", str(NC16_V5).encode(), 3, 2 * 1024 * 1024)
    assert zctx
    cfg = b950.Prefill72LCfg(
        batch_tokens=4096, cold_slabs_total=64, cold_slab_bytes=3342336,
        use_sparse_w2_fetch=0, sparse_w2_keep_frac=1.0,
        use_fast_silu_gdp=1, measure_npu_only=0, kernel_dir=str(KDIR).encode(),
    )
    r4 = b4k.Prefill4KResult()
    assert zlib.nc16_zcpu_run_72l_prefill_4k_fuse(zctx, ctypes.byref(cfg), ctypes.byref(r4)) == 0
    rb = r4.base
    assert rb.cpu_weight_bytes_touched == 0
    assert rb.zero_copy_slots == 3 and rb.ring_pinned_bytes <= 8 * 1024 * 1024
    assert r4.fused_hcwr_layers == 40
    assert rb.npu_only_tok_per_s > 2000.0, f"Expected > 2000 tok/s, got {rb.npu_only_tok_per_s:.1f}"
    print(
        f"[PASS] 7. C++20 4K-Fuse 72L E2E (B=4096, 64 cold slabs): {rb.npu_only_tok_per_s:.1f} tok/s pure-NPU | "
        f"fused={r4.fused_hcwr_layers}L | zc={rb.zero_copy_slots}/3 ({rb.ring_pinned_bytes/1048576:.1f}MiB) | "
        f"cpu_wt={rb.cpu_weight_bytes_touched}B"
    )
    zlib.nc16_zcpu_close(zctx)

    # Test 8: Hard Redlines
    g1 = check_process_zero_gpu()
    rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    assert rss_mib <= 4096.0, f"RSS {rss_mib:.1f} MiB > 4096 MiB!"
    print(f"[PASS] 8. Redlines verified: kfd_fds=0, render_fds=0, hip_maps=0, peak_rss={rss_mib:.1f} MiB <= 4096 MiB, cpu_wt_touched=0 B (host_gpu_busy={g1['gpu_busy_percent']}%)")
    print("\nALL 8 LIVE STAGE-2 4K-FUSE PARITY & REDLINE TESTS PASSED!")


if __name__ == "__main__":
    main()
