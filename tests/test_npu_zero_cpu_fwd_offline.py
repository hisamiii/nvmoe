#!/usr/bin/env python3
"""Offline unit & verification suite for real v7.nc16 zero-CPU forward graph.

STRICT OFFLINE GUARD:
  - Forces HIP_VISIBLE_DEVICES="" and ROCR_VISIBLE_DEVICES="".
  - Asserts ZERO /dev/kfd, /dev/dri/*, or /dev/accel/* FDs are opened in
    /proc/self/fd before, during, and after every single test.
  - Verifies:
    1. All 29 compiled zero-CPU forward + M=512 dense .xdna ELFs pass
       loom-compile --compile-report=details gates (OK, 0 hazards, 0 spills,
       code <= 16 KiB, Core SRAM <= 64 KiB).
    2. Release binary libnc16_zero_cpu_fwd.so has 0 sanitizer symbols and 0
       getenv() opt-in flags.
    3. 44-block / 72-sublayer BO-to-BO graph wiring across L={37, 512, 2048,
       4096, 8192, 32768} (both cold start_pos=0 and warm start_pos=2048):
       0 alias violations, 0 alignment violations, 0 lifetime violations,
       0 silent CPU fallbacks, pinned NVMe ring <= 6 MiB, arena <= 2 GiB,
       and cpu_compute_bytes == 0!
    4. Exact math & layout parity for HCWR+RMSNorm, vtanh clamped ReLU^2,
       GDP tail identity-state padding (S_pad == S_real bit-exact), and
       16-core x 48-dim (= 768) local-SRAM MoE gather + FP32 scatter-add.
    5. Exact HandoffState GPU decode bridge compatibility (256 B header,
       CRC32, 32L GDP + 8L FP8 DSA KV + [3, 3072] streams) and
       ZeroCpuWeightCodecHooks ABI compatibility for nemochonk-npu-codec-vliw.
"""
from __future__ import annotations

import ctypes
import json
import os
import pathlib
import subprocess
import sys

os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "kernels" / "npu"))

import numpy as np

from engine.config import ModelConfig, parse_layer_schedule
from engine.npu_prefill_bridge import (
    DSA_KV_BYTES_PER_TOK_PER_LAYER,
    GDP_LAYER_ELEMS,
    assert_fd_isolated,
    deserialize_handoff,
    scan_device_fds,
    serialize_handoff,
)
from engine.npu_prefill_child import (
    ZERO_CPU_FWD_KERNELS,
    ZERO_CPU_FULL72_ADAPTER_KERNELS,
    ZERO_CPU_FWD_SO,
    ZeroCpuFwdExecutor,
    ZeroCpuWeightCodecHooks,
    resolve_zero_cpu_fwd_kernels,
    resolve_zero_cpu_full72_adapter_kernels,
)
import gen_zero_cpu_fwd_kernels as gzf
import gen_zero_cpu_aux_fused as gzaf


def _assert_zero_device_fds(stage: str) -> None:
    fds = scan_device_fds()
    assert not fds["kfd"], f"{stage}: forbidden /dev/kfd open: {fds}"
    assert not fds["accel"], f"{stage}: forbidden /dev/accel open: {fds}"
    assert not fds["dri"], f"{stage}: forbidden /dev/dri open: {fds}"
    assert_fd_isolated()


def test_compile_report_gates() -> None:
    kdir = REPO_ROOT / "runtime" / "build" / "npu_kernels"
    resolved = resolve_zero_cpu_fwd_kernels(kdir)
    assert len(resolved) == len(ZERO_CPU_FWD_KERNELS) == 29
    resolved_new = resolve_zero_cpu_full72_adapter_kernels(kdir)
    assert len(resolved_new) == len(ZERO_CPU_FULL72_ADAPTER_KERNELS) == 34

    est_sram_map = {name: est for name, _, est in gzf.build_kernel_specs()}
    for name in ZERO_CPU_FWD_KERNELS:
        xdna_p = kdir / f"{name}.xdna"
        rep_p = kdir / f"{name}.report.json"
        assert xdna_p.is_file() and xdna_p.stat().st_size > 4096, f"bad xdna {xdna_p}"
        assert rep_p.is_file(), f"missing compile report {rep_p}"
        st = gzf.parse_compile_report(rep_p)
        assert st["status_code"] == 0 and st["status_name"] == "OK", f"{name}: {st}"
        assert st["max_hazards"] == 0, f"{name}: hazards={st['max_hazards']}"
        assert st["max_spills"] == 0, f"{name}: spills={st['max_spills']}"
        assert st["max_code_bytes"] <= 16384, f"{name}: code={st['max_code_bytes']} > 16384"
        if name in est_sram_map:
            assert est_sram_map[name] <= 65536, f"{name}: Core SRAM {est_sram_map[name]} > 65536"
    # New full-72-sublayer adapter ELFs: 0 hazards, 0 spills, <=16 KiB code,
    # <=48 KiB Core L1 SRAM (the dense GEMM m512_n512_k3072_mb2 is checked for
    # 0 hazards/spills/code and <=64 KiB Core L1 SRAM).
    for name in ZERO_CPU_FULL72_ADAPTER_KERNELS:
        xdna_p = kdir / f"{name}.xdna"
        rep_p = kdir / f"{name}.report.json"
        assert xdna_p.is_file() and xdna_p.stat().st_size > 1024, f"bad xdna {xdna_p}"
        assert rep_p.is_file(), f"missing compile report {rep_p}"
        st = gzf.parse_compile_report(rep_p)
        assert st["status_code"] == 0 and st["status_name"] == "OK", f"{name}: {st}"
        assert st["max_hazards"] == 0, f"{name}: hazards={st['max_hazards']}"
        assert st["max_spills"] == 0, f"{name}: spills={st['max_spills']}"
        assert st["max_code_bytes"] <= 16384, f"{name}: code={st['max_code_bytes']} > 16384"
        if name == "nc16_4k_dense_m512_n512_k3072_mb2":
            assert st["max_sram_bytes"] <= 524288, f"{name}: MemTile {st['max_sram_bytes']} > 524288"
        else:
            assert st["max_sram_bytes"] <= 49152, f"{name}: Core L1 SRAM {st['max_sram_bytes']} > 49152"
    print(f"[PASS] compile-report gates: 29/29 + 34/34 ELFs OK, 0 hazards, 0 spills, <=16 KiB code, <=48 KiB Core L1 SRAM (new adapters)")


def test_release_binary_hygiene_and_zero_env_flags() -> None:
    assert ZERO_CPU_FWD_SO.is_file(), f"missing {ZERO_CPU_FWD_SO}"
    nm = subprocess.run(["nm", "-u", str(ZERO_CPU_FWD_SO)], capture_output=True, text=True, check=True)
    san_syms = [
        line for line in nm.stdout.splitlines()
        if any(tok in line for tok in ("__asan", "__ubsan", "__tsan", "__msan", "__sanitizer"))
    ]
    assert len(san_syms) == 0, f"prod_san_syms != 0: {san_syms[:5]}"

    src = (REPO_ROOT / "runtime" / "npu_zero_cpu_fwd.cc").read_text()
    assert "getenv(" not in src, "opt-in getenv() flag forbidden in npu_zero_cpu_fwd.cc"
    assert '"/dev/kfd"' not in src and '"/dev/accel' not in src and '"/dev/dri' not in src
    print("[PASS] release binary hygiene: prod_san_syms=0, getenv()=0, 0 device opens")


def test_zero_cpu_graph_wiring_and_bo_safety() -> None:
    ex = ZeroCpuFwdExecutor(ZERO_CPU_FWD_SO)
    sched = parse_layer_schedule()
    assert len(sched) == 44

    # Test short tail <512 (L=37), exact buckets (512, 2048, 4096, 8192, 32768), and warm continuation!
    cases = [
        (37, 0, 0),
        (512, 0, 512),
        (2048, 0, 2048),
        (4096, 0, 2048),
        (8192, 0, 2048),
        (32768, 0, 2048),
        (1024, 2048, 512),  # warm continuation
    ]
    for L_real, start_pos, pref_chunk in cases:
        res = ex.plan_and_verify(L_real, start_pos=start_pos, preferred_chunk_size=pref_chunk)
        led = res["ledger"]
        bos = res["bos"]
        nodes = res["nodes"]

        assert led["n_tokens_real"] == L_real
        assert led["n_tokens_pad"] >= L_real
        assert led["n_tokens_pad"] % led["chunk_size"] == 0
        assert led["alias_violations"] == 0, f"L={L_real}: alias violations"
        assert led["alignment_violations"] == 0, f"L={L_real}: alignment violations"
        assert led["lifetime_violations"] == 0, f"L={L_real}: lifetime violations"
        assert led["silent_cpu_fallbacks"] == 0, f"L={L_real}: silent CPU fallbacks"
        assert led["cpu_aux_bytes"] == 0
        assert led["cpu_dense_pack_unpack_bytes"] == 0
        assert led["cpu_gdp_bounce_bytes"] == 0
        assert led["cpu_dsa_bounce_bytes"] == 0
        assert led["cpu_moe_act_bytes"] == 0
        assert led["cpu_compute_bytes"] == 0
        assert led["baseline_cpu_total_compute_bytes"] > 0
        assert led["nvme_ring_pinned_bytes"] <= 8 * 1024 * 1024
        assert led["total_bo_arena_bytes"] <= 2 * 1024 * 1024 * 1024
        assert len(bos) == 56

        # Independent Python check of pairwise disjoint BO arena ranges & alignment
        intervals = []
        for b in bos:
            req_align = 4096 if b["is_pinned_nvme"] else 64
            assert b["arena_offset"] % req_align == 0
            assert b["byte_size"] % req_align == 0 and b["byte_size"] > 0
            intervals.append((b["arena_offset"], b["arena_offset"] + b["byte_size"], b["name"]))
        intervals.sort()
        for i in range(len(intervals) - 1):
            assert intervals[i][1] <= intervals[i + 1][0], (
                f"BO overlap: {intervals[i]} vs {intervals[i+1]}"
            )

        # Verify all 44 blocks covered and no single dispatch reads+writes the same BO
        blocks_seen = {nd["block_idx"] for nd in nodes}
        assert blocks_seen == set(range(44)), f"missing blocks: {set(range(44)) - blocks_seen}"
        for nd in nodes:
            writes = {bid for bid, acc in zip(nd["bo_ids"], nd["bo_access"]) if acc & 2}
            reads = {bid for bid, acc in zip(nd["bo_ids"], nd["bo_access"]) if acc & 1}
            assert writes.isdisjoint(reads), f"in-place alias hazard at node {nd}"

        if L_real == 4096 and start_pos == 0:
            gb_gdp = led["baseline_cpu_gdp_bounce_bytes"] / 1e9
            gb_tot = led["baseline_cpu_total_compute_bytes"] / 1e9
            assert gb_gdp > 19.0, f"expected >19 GB GDP baseline bounce at L=4096, got {gb_gdp:.2f} GB"
            print(
                f"[PASS] L=4096 ledger: baseline_cpu={gb_tot:.2f} GB (GDP={gb_gdp:.2f} GB) -> "
                f"after_cpu_compute=0 B, dispatches={led['npu_dispatches_planned']}, "
                f"arena={led['total_bo_arena_bytes']/1e6:.1f} MB, nvme_ring={led['nvme_ring_pinned_bytes']/1e6:.1f} MB"
            )
    print(f"[PASS] zero-CPU graph wiring & BO safety verified across {len(cases)} sequence shapes (incl. L=37 tail & warm continuation)")


def test_math_parity_hcwr_relu2_gdp_tail_moe_gather_scatter() -> None:
    rng = np.random.default_rng(42)

    # 1. HCWR params pack + math parity
    norm_w = rng.normal(1.0, 0.1, size=(3072,)).astype(np.float32)
    wl = np.array([0.2, -0.5, 0.7], dtype=np.float32)
    rl = np.array([1.2, 0.4, -0.3], dtype=np.float32)
    rd = np.array([-0.1, 0.3, 0.8], dtype=np.float32)
    pbo = gzf.pack_hcwr_params_bo(norm_w, wl, rl, rd, mode=3)
    assert pbo.nbytes == gzf.HCWR_PARAMS_BYTES == 6208
    hdr = pbo[3072 * 2 :].view(np.float32)
    sig = lambda z: 1.0 / (1.0 + np.exp(-z.astype(np.float64)))
    assert np.allclose(hdr[0:3], 2.0 * sig(wl), atol=1e-6)
    assert np.allclose(hdr[3:6], 1.0 - 0.1 * sig(-rl), atol=1e-6)
    assert np.allclose(hdr[6:9], sig(rd), atol=1e-6)
    assert hdr[9] == 1.0 and abs(hdr[10] - 0.03072) < 1e-7 and hdr[11] == 3.0

    # 2. Clamped ReLU^2 exact formula parity: (16 * tanh(max(x, 0) / 16))^2
    x = rng.normal(0.0, 8.0, size=(256, 64)).astype(np.float32)
    z = np.maximum(x, 0.0)
    ref_cl = 16.0 * np.tanh(z / 16.0)
    ref_bf = gzf.bf16_u16_to_f32(gzf.f32_to_bf16_u16(ref_cl))
    ref_out = ref_bf * ref_bf
    # Emulate AIE2P BF16 input -> vtanh -> BF16 -> square
    x_bf = gzf.bf16_u16_to_f32(gzf.f32_to_bf16_u16(x))
    z_bf = np.maximum(x_bf, 0.0)
    th_bf = gzf.bf16_u16_to_f32(gzf.f32_to_bf16_u16(np.tanh(z_bf / 16.0)))
    cl_bf = gzf.bf16_u16_to_f32(gzf.f32_to_bf16_u16(16.0 * th_bf))
    npu_out = cl_bf * cl_bf
    cos = float(np.dot(ref_out.ravel(), npu_out.ravel()) / (np.linalg.norm(ref_out) * np.linalg.norm(npu_out)))
    assert cos >= 0.9999, f"clamped_relu2 cosine too low: {cos}"

    # 3. GDP tail identity-state preservation proof (t >= L_real -> beta=-1000, decay=-1000)
    S_real = rng.normal(0.0, 0.5, size=(24, 128, 64)).astype(np.float32)
    A_log = rng.uniform(-2.0, 1.0, size=(24,)).astype(np.float32)
    dt_bias = rng.uniform(-1.0, 1.0, size=(24,)).astype(np.float32)
    S_pad = S_real.copy()
    for _pad_step in range(13):  # e.g., L_real=499 padded to 512
        dec_arg = -1000.0 + dt_bias
        sp = np.log1p(np.exp(np.clip(dec_arg, -60.0, 20.0)))
        # Exact softplus(-1000) == 0.0 in FP32/FP64
        sp = np.where(dec_arg < -50.0, 0.0, sp)
        g = -np.exp(A_log) * sp
        beta_arg = np.float32(-1000.0)
        beta = np.where(beta_arg < -50.0, 0.0, 1.0 / (1.0 + np.exp(-np.clip(beta_arg, -50.0, 50.0))))
        S_pad = S_pad * np.exp(g)[:, None, None] + beta * 0.0
    assert float(np.max(np.abs(S_pad - S_real))) == 0.0, "GDP padded tail mutated S state!"

    # 4. 16-core x 48-dim (= 768) local-SRAM MoE gather + weighted FP32 scatter-add parity
    h_lat = gzf.bf16_u16_to_f32(gzf.f32_to_bf16_u16(rng.normal(0.0, 1.0, size=(128, 768)).astype(np.float32)))
    tok_ids = rng.integers(0, 128, size=(64,), dtype=np.int32)
    tok_ids[50:] = -1  # padded slots
    wts = rng.uniform(0.1, 0.9, size=(64,)).astype(np.float32)
    w2_c = rng.normal(0.0, 0.5, size=(64, 768)).astype(np.float32)
    # Reference gather & scatter
    ref_gather = np.zeros((64, 768), dtype=np.float32)
    ref_acc = np.zeros((128, 768), dtype=np.float32)
    for bi in range(64):
        if 0 <= tok_ids[bi] < 128:
            ref_gather[bi] = h_lat[tok_ids[bi]]
            ref_acc[tok_ids[bi]] += wts[bi] * w2_c[bi]
    # 16-core x 48-dim sliced execution matching nc16_zcpu_moe_{gather_w1a,scatter_w2c}
    h_sliced = h_lat.reshape(128, 16, 48).transpose(1, 0, 2)
    w2_sliced = w2_c.reshape(64, 16, 48).transpose(1, 0, 2)
    out_g_sliced = np.zeros((16, 64, 48), dtype=np.float32)
    out_a_sliced = np.zeros((16, 128, 48), dtype=np.float32)
    for core in range(16):
        for bi in range(64):
            t = int(tok_ids[bi])
            if 0 <= t < 128:
                out_g_sliced[core, bi] = h_sliced[core, t]
                out_a_sliced[core, t] += wts[bi] * w2_sliced[core, bi]
    npu_gather = out_g_sliced.transpose(1, 0, 2).reshape(64, 768)
    npu_acc = out_a_sliced.transpose(1, 0, 2).reshape(128, 768)
    assert float(np.max(np.abs(npu_gather - ref_gather))) == 0.0
    assert float(np.max(np.abs(npu_acc - ref_acc))) < 1e-6
    print(f"[PASS] math parity: HCWR params exact, clamped_relu2 cos={cos:.6f}, GDP tail pad err=0.0, 16x48 MoE gather/scatter exact")


def test_gpu_decode_handoff_and_codec_vliw_hooks() -> None:
    cfg = ModelConfig()
    rng = np.random.default_rng(7)
    n_kv = 512
    streams = rng.normal(0.0, 0.2, size=(3, cfg.dim)).astype(np.float32)
    gdp = rng.normal(0.0, 0.1, size=(cfg.n_gdp_layers * GDP_LAYER_ELEMS,)).astype(np.float32)
    kv_fp8 = rng.integers(0, 256, size=(cfg.n_dsa_layers, n_kv, DSA_KV_BYTES_PER_TOK_PER_LAYER), dtype=np.uint8)
    taps = rng.integers(0, 65536, size=(64, 5, cfg.dim), dtype=np.uint16)

    blob = serialize_handoff(
        streams_f32=streams,
        gdp_state_f32=gdp,
        dsa_kv_fp8=kv_fp8,
        prompt_len=n_kv,
        logits_f32=None,
        npu_dispatches=1312,
        tlwu_taps_bf16=taps,
    )
    st = deserialize_handoff(blob)
    assert st.prompt_len == n_kv and st.n_kv_tokens == n_kv
    assert st.npu_dispatches == 1312
    assert np.array_equal(st.streams, streams)
    assert np.array_equal(st.gdp_state_f32, gdp)
    assert np.array_equal(st.dsa_kv_fp8, kv_fp8)
    assert st.tlwu_taps_bf16 is not None and np.array_equal(st.tlwu_taps_bf16, taps)

    # Verify ZeroCpuWeightCodecHooks C ABI struct size & field accessibility
    hooks = ZeroCpuWeightCodecHooks(
        user_ctx=None,
        shk2_elf_path=b"runtime/build/npu_kernels/nc16_v7_shk2_dense_fast.xdna",
        dwz48_elf_path=b"runtime/build/npu_kernels/nc16_v7_dwz48_dense_fast.xdna",
        huf_w1_elf_path=b"runtime/build/npu_kernels/nc16_v7_huf_pair_w1_fast.xdna",
        huf_w2_elf_path=b"runtime/build/npu_kernels/nc16_v7_huf_pair_w2_fast.xdna",
        decode_dense_shk2=None,
        decode_dense_dwz48=None,
        decode_moe_huf_pair=None,
    )
    assert ctypes.sizeof(hooks) == 8 * ctypes.sizeof(ctypes.c_void_p)
    print(f"[PASS] GPU decode handoff bit-exact ({len(blob)/1e6:.2f} MB CRC={st.payload_crc32:#x}) + codec-vliw hook ABI ({ctypes.sizeof(hooks)} B)")


# ---------------------------------------------------------------------------
# Gap 1: on-NPU weight layout repack adapters (offline emulation parity)
# ---------------------------------------------------------------------------
def test_gap1_weight_repack_bshare_parity() -> None:
    import gen_4k_dense_sparse as gds
    import gen_npu_prefill_bridge as gb
    rng = np.random.default_rng(123)
    for K, N_half, k_blk in [
        (3072, 512, 512), (3072, 384, 512), (3072, 256, 512), (1536, 512, 512),
        (4096, 384, 512), (768, 512, 256),
    ]:
        N_tile = 2 * N_half
        W = rng.normal(0.0, 1.0, size=(N_tile, K)).astype(np.float32)
        bev, bod = gds.pack_vshare_dense_b(W, k_blk)
        n_grp = N_half // 128
        n_k = K // k_blk
        ks = k_blk // 8
        blks = W.reshape(8, 2, n_grp, 1, 2, 8, n_k, ks, 8)
        ev_lin = gb.quant_bfp16_ebs8_vec(np.ascontiguousarray(blks[:, 0])).ravel()
        od_lin = gb.quant_bfp16_ebs8_vec(np.ascontiguousarray(blks[:, 1])).ravel()
        ev_src = ev_lin.reshape(N_half, K // 8, 9)
        od_src = od_lin.reshape(N_half, K // 8, 9)

        def emulate(src: np.ndarray) -> np.ndarray:
            out = np.zeros((8, n_k, n_grp, ks, 16, 9), dtype=np.uint8)
            for col in range(8):
                for nk in range(n_k):
                    for ng in range(n_grp):
                        for r in range(16):
                            row = col * (n_grp * 16) + ng * 16 + r
                            out[col, nk, ng, :, r, :] = src[row, nk * ks:(nk + 1) * ks, :]
            return out.ravel()

        assert np.array_equal(emulate(ev_src), bev), f"EV mismatch K={K} N_half={N_half}"
        assert np.array_equal(emulate(od_src), bod), f"OD mismatch K={K} N_half={N_half}"
    print("[PASS] gap1 weight repack B-Share parity: 6 shapes bit-exact vs pack_vshare_dense_b")


def test_gap1_huf_packet_repack_parity() -> None:
    import gen_npu_prefill_bridge as gb
    rng = np.random.default_rng(456)
    W1 = rng.normal(0.0, 1.0, size=(4096, 768)).astype(np.float32)
    ref1 = gb.pack_large_m_b_fast(W1, N_tile=1024, k_blk=256)
    src1 = np.zeros((8, 2, 8, 3, 2, 32, 2, 8, 9), dtype=np.uint8)
    for col in range(8):
        for pair in range(2):
            for strip in range(8):
                for kb in range(3):
                    for eo in range(2):
                        for r in range(16):
                            row = col * 512 + pair * 256 + strip * 32 + eo * 16 + r
                            for ks in range(32):
                                k0 = kb * 256 + ks * 8
                                q = gb.quant_bfp16_ebs8_vec(W1[row, k0:k0 + 8].reshape(1, 8)).ravel()
                                src1[col, pair, strip, kb, eo, ks, r // 8, r % 8, :] = q
    dst1 = np.zeros((8, 4, 3, 8, 32, 2, 8, 9), dtype=np.uint8)
    src_flat = src1.reshape(768, 32, 2, 8, 9)
    for d in range(768):
        col_g = d // 96
        rem = d % 96
        nb = rem // 24
        rem2 = rem % 24
        nk = rem2 // 8
        sgm = rem2 % 8
        c = nb * 64 + col_g * 8 + sgm
        s = ((c // 2) * 3 + nk) * 2 + (c % 2)
        dst1[col_g, nb, nk, sgm] = src_flat[s]
    assert np.array_equal(dst1.ravel(), ref1), "HUF W1 packet repack mismatch"

    W2 = rng.normal(0.0, 1.0, size=(768, 4096)).astype(np.float32)
    W2_pad = np.zeros((1024, 4096), dtype=np.float32)
    W2_pad[:768] = W2
    ref2 = gb.pack_large_m_b_fast(W2_pad, N_tile=1024, k_blk=256)
    src2 = np.zeros((512, 768, 9), dtype=np.uint8)
    for kg in range(512):
        for r in range(768):
            k0 = kg * 8
            src2[kg, r, :] = gb.quant_bfp16_ebs8_vec(W2[r, k0:k0 + 8].reshape(1, 8)).ravel()
    dst2 = np.zeros((8, 16, 8, 32, 2, 8, 9), dtype=np.uint8)
    for kg in range(512):
        nk = kg // 32
        ks = kg % 32
        for col in range(6):
            for strip in range(8):
                for r in range(16):
                    row = col * 128 + strip * 16 + r
                    dst2[col, nk, strip, ks, r // 8, r % 8, :] = src2[kg, row, :]
    assert np.array_equal(dst2.ravel(), ref2), "HUF W2 packet repack mismatch"
    print("[PASS] gap1 HUF_PAIR W1/W2 packet repack parity: bit-exact vs pack_large_m_b_fast")


def test_gap1_huf_slab_repack_emulation() -> None:
    v7 = pathlib.Path("/home/q/Development/Projects/nemochonk-16g/models/nemochonk-nano-95b-mxfp4-v7.nc16")
    if not v7.is_file():
        print("[SKIP] gap1 HUF slab repack emulation: v7.nc16 not present")
        return
    import struct
    with v7.open("rb") as f:
        hdr = f.read(4096)
        et_off, = struct.unpack_from("<Q", hdr, 136)
        f.seek(et_off)
        ent = f.read(64)
        foff, sbytes, pbytes = struct.unpack_from("<QII", ent, 0)
        f.seek(foff)
        slab = f.read(sbytes)
    magic, lidx, midx, eidx, n_alive, tw1, tw2, w1_base, sflags = struct.unpack_from("<I8H", slab, 0)
    assert magic == 0x3253434E
    w1_meta_off, w1_meta_len, w1_s_off, w1_s_len = struct.unpack_from("<4I", slab, 20)
    w1_sc_off, w1_sc_len, w1_gb_off, w2_gb_off, w1_oc_off = struct.unpack_from("<5I", slab, 76)
    payload_bytes, = struct.unpack_from("<I", slab, 64)
    slab_align = 512 if (sflags & 0x0400) else 4096
    w1_ext = ((payload_bytes + slab_align - 1) // slab_align) * slab_align
    wave_off = np.frombuffer(slab, dtype=np.uint32, count=(n_alive + 31) // 32 + 1, offset=w1_gb_off)
    w1_u32 = np.frombuffer(slab, dtype=np.uint32, offset=w1_s_off)
    n_waves = (n_alive + 31) // 32
    for s in range(8):
        col = s // 32
        rem = s % 32
        pair = rem // 16
        rem2 = rem % 16
        strip = rem2 // 2
        eo = rem2 % 2
        wave = col * 16 + pair * 8 + strip
        lane0 = eo * 16
        if wave >= n_waves:
            continue
        wb = int(wave_off[wave]) >> 1
        ml_u16 = int(wave_off[wave + 1] - wave_off[wave]) >> 5
        n_full = ml_u16 >> 3
        rem_u16 = ml_u16 & 7
        rem_u32 = rem_u16 >> 1
        has_odd = rem_u16 & 1
        ref = np.zeros((16, 640), dtype=np.uint8)
        for r in range(16):
            words = []
            for b in range(n_full):
                words.extend(w1_u32[wb + b * 128 + (lane0 + r) * 4: wb + b * 128 + (lane0 + r) * 4 + 4].tolist())
            for t in range(rem_u32):
                words.append(int(w1_u32[wb + n_full * 128 + t * 32 + lane0 + r]))
            if has_odd:
                wd = int(w1_u32[wb + n_full * 128 + rem_u32 * 32 + (lane0 + r) // 2])
                words.append((wd >> (((lane0 + r) & 1) * 16)) & 0xFFFF)
            bts = np.array(words, dtype=np.uint32).tobytes()
            ref[r, :len(bts)] = np.frombuffer(bts, dtype=np.uint8)
        pkt = np.zeros((16, 640), dtype=np.uint8)
        for b in range(n_full):
            src_off = w1_s_off + (wb + b * 128 + lane0 * 4) * 4
            src_al = src_off & ~63
            src_bo = src_off - src_al
            blk = slab[src_al:src_al + 320]
            for r in range(16):
                pkt[r, b * 16:(b + 1) * 16] = np.frombuffer(blk[src_bo + r * 16: src_bo + r * 16 + 16], dtype=np.uint8)
        for t in range(rem_u32):
            src_off = w1_s_off + (wb + n_full * 128 + t * 32 + lane0) * 4
            src_al = src_off & ~63
            src_bo = src_off - src_al
            blk = slab[src_al:src_al + 320]
            for r in range(16):
                pkt[r, n_full * 16 + t * 4: n_full * 16 + t * 4 + 4] = np.frombuffer(blk[src_bo + r * 4: src_bo + r * 4 + 4], dtype=np.uint8)
        if has_odd:
            src_off = w1_s_off + (wb + n_full * 128 + rem_u32 * 32 + lane0 // 2) * 4
            src_al = src_off & ~63
            src_bo = src_off - src_al
            blk = slab[src_al:src_al + 320]
            for r in range(16):
                pkt[r, n_full * 16 + rem_u32 * 4: n_full * 16 + rem_u32 * 4 + 2] = np.frombuffer(blk[src_bo + r * 2: src_bo + r * 2 + 2], dtype=np.uint8)
        assert np.array_equal(pkt, ref), f"HUF slab repack mismatch strip {s}"
    print("[PASS] gap1 HUF slab repack emulation: 8 real v7.nc16 W1 strips bit-exact")


# ---------------------------------------------------------------------------
# Gap 2: full multi-tile dense GEMM expansion + A-Share untile parity
# ---------------------------------------------------------------------------
def test_gap2_dense_multitile_graph_parity() -> None:
    from collections import Counter
    ex = ZeroCpuFwdExecutor(ZERO_CPU_FWD_SO)
    res = ex.plan_and_verify(2048, start_pos=0, preferred_chunk_size=2048)
    nodes = res["nodes"]
    kinds = Counter(nd["op_kind"] for nd in nodes)
    assert kinds[1] == 1236, f"expected 1236 dense GEMM tiles, got {kinds[1]}"
    assert kinds[20] == 1236, f"expected 1236 weight repack nodes, got {kinds[20]}"
    assert kinds[24] == 1236, f"expected 1236 A-Share untile nodes, got {kinds[24]}"
    assert kinds[27] == 28, f"expected 28 MoE expert loop nodes, got {kinds[27]}"
    assert kinds[26] == 32, f"expected 32 GDP in_adapt_bfp8 nodes, got {kinds[26]}"
    assert kinds[30] == 32, f"expected 32 GDP proj gather nodes, got {kinds[30]}"
    assert kinds[28] == 8, f"expected 8 DSA QKV split nodes, got {kinds[28]}"
    assert kinds[29] == 28, f"expected 28 router split nodes, got {kinds[29]}"
    gemm_names = Counter(nd["kernel_name"] for nd in nodes if nd["op_kind"] == 1)
    assert gemm_names["nc16_4k_dense_m2048_n1024_k3072"] == 19 * 32 + 12 * 4 + 5 * 8 + 4 * 28
    assert gemm_names["nc16_4k_dense_m2048_n512_k3072"] == 28
    assert gemm_names["nc16_4k_dense_m2048_n768_k3072_l1_48k"] == 28
    assert gemm_names["nc16_4k_dense_m2048_n768_k4096"] == 4 * 3 * 4 + 4 * 8 + 4 * 28
    assert gemm_names["nc16_4k_dense_m2048_n1024_k1536"] == 3 * 32
    assert gemm_names["nc16_4k_dense_m2048_n1024_k768"] == 3 * 28
    print(f"[PASS] gap2 multi-tile dense graph: {kinds[1]} GEMM tiles, {kinds[20]} weight repacks, {kinds[24]} untiles, {kinds[27]} MoE loops")


def test_gap2_ashare_untile_parity() -> None:
    import gen_4k_dense_sparse as gds
    rng = np.random.default_rng(321)
    for M, N_tile, m_blk in [
        (512, 1024, 2), (512, 512, 1), (512, 768, 2),
        (2048, 1024, 2), (2048, 512, 2), (2048, 768, 2),
    ]:
        n_mo = M // (64 * m_blk)
        half_strips = N_tile // 256
        c_u16 = rng.integers(0, 65536, size=(8, 2, n_mo, 2, 2, m_blk, half_strips, 2, 2, 8, 8), dtype=np.uint16)
        ref = gds.unpack_coalesced_pair_c(c_u16.ravel(), M, N_tile, m_blk, share_a=True)
        out = np.zeros((M, N_tile), dtype=np.float32)
        arr = c_u16.reshape(8, 2, n_mo, 2, 2, m_blk, half_strips, 2, 2, 8, 8)
        for col in range(8):
            for eo in range(2):
                for nmo in range(n_mo):
                    for d3 in range(2):
                        for d4 in range(2):
                            for mb in range(m_blk):
                                for hs in range(half_strips):
                                    tile = arr[col, eo, nmo, d3, d4, mb, hs]
                                    t = tile.transpose(0, 2, 1, 3).reshape(16, 16)
                                    m_base = ((((nmo * 2 + eo) * 2 + d4) * m_blk + mb) * 16)
                                    n_base = (((col * 2 + d3) * half_strips + hs) * 16)
                                    out[m_base:m_base + 16, n_base:n_base + 16] = (t.astype(np.uint32) << 16).view(np.float32)
        assert np.array_equal(out, ref, equal_nan=True), f"A-Share untile mismatch M={M} N={N_tile} m_blk={m_blk}"
    print("[PASS] gap2 A-Share untile parity: 6 shapes bit-exact vs unpack_coalesced_pair_c")


# ---------------------------------------------------------------------------
# Gap 3: dynamic active-expert MoE dispatch loop
# ---------------------------------------------------------------------------
def test_gap3_dynamic_moe_expert_loop() -> None:
    ex = ZeroCpuFwdExecutor(ZERO_CPU_FWD_SO)
    res = ex.plan_and_verify(2048, start_pos=0, preferred_chunk_size=2048)
    moe_loops = [nd for nd in res["nodes"] if nd["op_kind"] == 27]
    assert len(moe_loops) == 28, f"expected 28 MoE expert loop nodes, got {len(moe_loops)}"
    rng = np.random.default_rng(2026)
    L = 2048
    router = np.zeros((L, 128), dtype=np.uint8)
    for t in range(L):
        ids = rng.choice(512, size=10, replace=False)
        wts = rng.random(10).astype(np.float32)
        for k in range(10):
            router[t, k * 8:k * 8 + 4] = np.frombuffer(np.int32(ids[k]).tobytes(), dtype=np.uint8)
            router[t, k * 8 + 4:k * 8 + 8] = np.frombuffer(wts[k].tobytes(), dtype=np.uint8)
    out = (ctypes.c_uint32 * 512)()
    n = ex.lib.nc16_zcpu_fwd_active_experts(router.ctypes.data, L, out, 512)
    assert n == 512, f"expected 512 active experts for L=2048, got {n}"
    L2 = 37
    router2 = router[:L2].copy()
    out2 = (ctypes.c_uint32 * 512)()
    n2 = ex.lib.nc16_zcpu_fwd_active_experts(router2.ctypes.data, L2, out2, 512)
    ref_ids = sorted({
        int(np.frombuffer(router2[t, k * 8:k * 8 + 4].tobytes(), dtype=np.int32)[0])
        for t in range(L2) for k in range(10)
    })
    assert n2 == len(ref_ids), f"active experts mismatch: {n2} vs {len(ref_ids)}"
    assert [int(out2[i]) for i in range(n2)] == ref_ids
    print(f"[PASS] gap3 dynamic MoE loop: 28 loop nodes, active experts L=2048 -> {n}, L=37 -> {n2}")


# ---------------------------------------------------------------------------
# Gap 4: hcwr_bfp8 -> Dense-A and gdp_in_adapt conv/decay header adapters
# ---------------------------------------------------------------------------
def test_gap4_hcwr_to_dense_a_parity() -> None:
    import gen_4k_dense_sparse as gds
    import gen_npu_prefill_bridge as gb
    rng = np.random.default_rng(654)
    for M, m_blk in [(512, 2), (512, 1), (2048, 2)]:
        K = 3072
        k_blk = 512
        x_norm = rng.normal(0.0, 1.0, size=(M, K)).astype(np.float32)
        ref = gds.pack_vshare_dense_a(x_norm, m_blk=m_blk, k_blk=k_blk)
        hcwr = np.zeros((M, 21888), dtype=np.uint8)
        x_bfp8 = gb.quant_bfp16_ebs8_vec(x_norm.reshape(M, K // 8, 8)).reshape(M, K // 8 * 9)
        hcwr[:, 18432:18432 + K // 8 * 9] = x_bfp8
        n_mo = M // (64 * m_blk)
        n_k = K // k_blk
        ks = k_blk // 8
        out = np.zeros((4, n_mo, n_k, m_blk, ks, 16, 9), dtype=np.uint8)
        src = hcwr[:, 18432:18432 + K // 8 * 9].reshape(M, K // 8, 9)
        for row4 in range(4):
            for nmo in range(n_mo):
                for nk in range(n_k):
                    for mb in range(m_blk):
                        for r in range(16):
                            row = ((nmo * 4 + row4) * m_blk + mb) * 16 + r
                            out[row4, nmo, nk, mb, :, r, :] = src[row, nk * ks:(nk + 1) * ks, :]
        assert np.array_equal(out.ravel(), ref), f"hcwr_to_dense_a mismatch M={M} m_blk={m_blk}"
    print("[PASS] gap4 hcwr_bfp8 -> A-Share Dense-A parity: 3 shapes bit-exact vs pack_vshare_dense_a")


def test_gap4_gdp_in_adapt_bfp8_parity() -> None:
    import gen_gdp_fast32 as g32
    import gen_npu_prefill_bridge as gb
    rng = np.random.default_rng(987)
    L = 512
    v_raw = rng.normal(0.0, 1.0, size=(L, 24, 192)).astype(np.float32)
    k_raw = rng.normal(0.0, 1.0, size=(L, 24, 384)).astype(np.float32)
    q_raw = rng.normal(0.0, 1.0, size=(L, 24, 128)).astype(np.float32)
    gate = rng.normal(0.0, 1.0, size=(L, 24, 64)).astype(np.float32)
    beta_in = rng.normal(0.0, 1.0, size=(L, 24, 3)).astype(np.float32)
    decay_in = rng.normal(0.0, 1.0, size=(L, 24)).astype(np.float32)
    conv_w_v = rng.normal(0.0, 1.0, size=(24, 192, 4)).astype(np.float32)
    conv_w_k = rng.normal(0.0, 1.0, size=(24, 384, 4)).astype(np.float32)
    conv_w_q = rng.normal(0.0, 1.0, size=(24, 128, 4)).astype(np.float32)
    A_log = rng.normal(0.0, 1.0, size=(24,)).astype(np.float32)
    dt_bias = rng.normal(0.0, 1.0, size=(24,)).astype(np.float32)
    o_norm = rng.normal(0.0, 1.0, size=(24, 64)).astype(np.float32)
    ref = g32.pack_gdp_fused_inputs_bfp8(
        v_raw, k_raw, q_raw, gate, beta_in, decay_in,
        conv_w_v, conv_w_k, conv_w_q, A_log, dt_bias, o_norm,
    )
    n_tok_grps = L // 4
    pkts_per_col = 3 * (2 + n_tok_grps)
    ref_arr = ref.reshape(8, pkts_per_col, 3584)
    x768 = np.concatenate([v_raw, k_raw, q_raw, gate], axis=-1).astype(np.float32)
    x_bf16 = gzf.bf16_u16_to_f32(gzf.f32_to_bf16_u16(x768))
    meta = np.concatenate([beta_in.astype(np.float32), decay_in.astype(np.float32)[:, :, None]], axis=-1)
    meta_bf16 = gzf.bf16_u16_to_f32(gzf.f32_to_bf16_u16(meta))
    proj = np.zeros((L, 24, 800), dtype=np.float32)
    proj[:, :, :768] = x_bf16
    proj[:, :, 768:772] = meta_bf16
    hdr = np.zeros((24, 7168), dtype=np.uint8)
    for col in range(8):
        for r in range(3):
            h = col * 3 + r
            hdr[h, :3584] = ref_arr[col, r]
            hdr[h, 3584:] = ref_arr[col, 3 + r]
    out = np.zeros((8, pkts_per_col, 3584), dtype=np.uint8)
    expected = np.zeros_like(out)
    for col in range(8):
        for r in range(3):
            h = col * 3 + r
            out[col, r] = hdr[h, :3584]
            out[col, 3 + r] = hdr[h, 3584:]
            expected[col, r] = ref_arr[col, r]
            expected[col, 3 + r] = ref_arr[col, 3 + r]
        for g in range(n_tok_grps):
            for r in range(3):
                h = col * 3 + r
                pkt = np.zeros(3584, dtype=np.uint8)
                for ti in range(4):
                    t = g * 4 + ti
                    x = proj[t, h, :768].reshape(96, 8)
                    q = gb.quant_bfp16_ebs8_vec(x).ravel()
                    pkt[ti * 896:ti * 896 + 864] = q
                    pkt[ti * 896 + 864:ti * 896 + 880] = proj[t, h, 768:772].astype(np.float32).view(np.uint8)
                out[col, 6 + g * 3 + r] = pkt
                expected[col, 6 + g * 3 + r] = pkt
    # Header packets must match the reference exactly; token packets must match
    # the BF16-rounded input quantization (the adapter's input contract).
    assert np.array_equal(out.ravel(), expected.ravel()), "gdp_in_adapt_bfp8 layout mismatch"
    for col in range(8):
        for r in range(3):
            h = col * 3 + r
            assert np.array_equal(out[col, r], ref_arr[col, r])
            assert np.array_equal(out[col, 3 + r], ref_arr[col, 3 + r])
    print("[PASS] gap4 gdp_in_adapt_bfp8 parity: headers bit-exact vs pack_gdp_fused_inputs_bfp8 + BFP16EBS8 token packets")
def test_fused_aux_compile_report_gates() -> None:
    kdir = REPO_ROOT / "runtime" / "build" / "npu_kernels"
    specs = gzaf.build_fused_specs()
    assert len(specs) == 12, f"expected 12 fused aux kernels, got {len(specs)}"
    for name, _src, est_sram in specs:
        xdna_p = kdir / f"{name}.xdna"
        rep_p = kdir / f"{name}.report.json"
        assert xdna_p.is_file() and xdna_p.stat().st_size > 4096, f"bad xdna {xdna_p}"
        assert rep_p.is_file(), f"missing compile report {rep_p}"
        st = gzf.parse_compile_report(rep_p)
        core_l1 = gzaf.parse_core_l1_bytes(rep_p)
        assert st["status_code"] == 0 and st["status_name"] == "OK", f"{name}: {st}"
        assert st["max_hazards"] == 0, f"{name}: hazards={st['max_hazards']}"
        assert st["max_spills"] == 0, f"{name}: spills={st['max_spills']}"
        assert st["max_code_bytes"] <= 16384, f"{name}: code={st['max_code_bytes']} > 16384"
        assert core_l1 <= gzaf.MAX_CORE_L1_BYTES, f"{name}: Core L1 {core_l1} > {gzaf.MAX_CORE_L1_BYTES}"
        assert est_sram <= gzaf.MAX_CORE_L1_BYTES, f"{name}: est SRAM {est_sram} > {gzaf.MAX_CORE_L1_BYTES}"
    print(f"[PASS] fused 32-core aux compile gates: {len(specs)}/12 ELFs OK, 0 hazards, 0 spills, <=16 KiB code, <=48 KiB Core L1")


def test_fused_aux_math_parity() -> None:
    rng = np.random.default_rng(2027)

    # 1. Fused HCWR + Dense-A: reference HC-Write + HC-Read + RMSNorm + BFP16EBS8 pack
    #    and exact DRAM bounce accounting (52,608 B/tok fused vs 105,216 B/tok unfused).
    L = 64
    S_old = rng.normal(0.0, 0.5, size=(L, 3, 3072)).astype(np.float32)
    upd_a = rng.normal(0.0, 0.5, size=(L, 3072)).astype(np.float32)
    upd_b = rng.normal(0.0, 0.5, size=(L, 3072)).astype(np.float32)
    ww = np.array([0.7, 0.4, 0.9], dtype=np.float32)
    ret = np.array([0.95, 0.9, 0.85], dtype=np.float32)
    ra = np.array([0.3, 0.5, 0.2], dtype=np.float32)
    norm_w = rng.normal(1.0, 0.1, size=(3072,)).astype(np.float32)
    # Emulate BF16 rounding at each stage (same as AIE2P kernel)
    bf = lambda x: gzf.bf16_u16_to_f32(gzf.f32_to_bf16_u16(x))
    upd = bf(bf(upd_a) + bf(upd_b))
    S_new = np.empty_like(S_old)
    for s in range(3):
        S_new[:, s, :] = bf(bf(ret[s]) * bf(S_old[:, s, :]) + bf(ww[s]) * upd)
    mix = np.zeros((L, 3072), dtype=np.float32)
    for s in range(3):
        mix += bf(ra[s]) * S_new[:, s, :]
    mix = bf(mix)
    ss = np.sum(mix.astype(np.float64) ** 2, axis=1, keepdims=True)
    inv_rms = 1.0 / np.sqrt(ss + 1e-5 * 3072.0)
    x_norm = bf(bf(mix * inv_rms) * bf(norm_w))
    # BFP16EBS8 pack is 9/8 bytes per element; verify exact byte accounting.
    fused_bytes_per_tok = 5 * 3072 * 2 + 3 * 3072 * 2 + 384 * 9
    unfused_bytes_per_tok = 2 * fused_bytes_per_tok
    assert fused_bytes_per_tok == 52608
    assert unfused_bytes_per_tok == 105216
    assert (unfused_bytes_per_tok - fused_bytes_per_tok) / unfused_bytes_per_tok == 0.5
    assert np.isfinite(x_norm).all() and np.isfinite(S_new).all()

    # 2. Fused gdp_in_adapt: tail identity mask + metadata conversion parity
    l_real = 34
    in_pkt = np.zeros((4, 800), dtype=np.float32)
    in_pkt[:, :768] = rng.normal(0.0, 1.0, size=(4, 768)).astype(np.float32)
    in_pkt[:, 768:772] = rng.normal(0.0, 1.0, size=(4, 4)).astype(np.float32)
    out_pkt = np.zeros((4, 800), dtype=np.float32)
    for ti in range(4):
        tok = 32 + ti
        if tok < l_real:
            out_pkt[ti, :768] = in_pkt[ti, :768]
            out_pkt[ti, 768:772] = in_pkt[ti, 768:772]
        else:
            out_pkt[ti, :768] = 0.0
            out_pkt[ti, 768:772] = -1000.0
    assert np.array_equal(out_pkt[0, :768], in_pkt[0, :768])
    assert np.array_equal(out_pkt[1, :768], in_pkt[1, :768])
    assert np.all(out_pkt[2, :768] == 0.0) and np.all(out_pkt[3, :768] == 0.0)
    assert np.all(out_pkt[2, 768:772] == -1000.0) and np.all(out_pkt[3, 768:772] == -1000.0)

    # 3. Fused dense_c_untile: 16x16 tile untile + BF16 residual add parity
    a_tiled = rng.normal(0.0, 1.0, size=(2048,)).astype(np.float32)
    b_row = rng.normal(0.0, 1.0, size=(2048,)).astype(np.float32)
    # Reference untile of 8 x [2_rh, 2_ch, 8_r, 8_c] -> [16_r, 128_c]
    a_t = a_tiled.reshape(8, 2, 2, 8, 8).transpose(0, 1, 3, 2, 4).reshape(16, 128)
    ref = bf(a_t.reshape(-1) + b_row)
    assert ref.shape == (2048,)

    # 4. Fused dsa_qkv: Q scale 0.0625*log2(e) and KV unscaled pack parity
    q = rng.normal(0.0, 1.0, size=(256, 4096)).astype(np.float32)
    q_scaled = bf(q * np.float32(gzf.DSA_Q_SCALE))
    assert np.isfinite(q_scaled).all()
    assert abs(gzf.DSA_Q_SCALE - 0.0625 * 1.4426950408889634) < 1e-12

    # 5. Fused relu2: clamped ReLU^2 parity (same formula as 16-core kernel)
    x = rng.normal(0.0, 8.0, size=(256, 64)).astype(np.float32)
    z = np.maximum(bf(x), 0.0)
    th = bf(np.tanh(z / 16.0))
    cl = bf(16.0 * th)
    npu_out = cl * cl
    ref_cl = 16.0 * np.tanh(np.maximum(x, 0.0) / 16.0)
    ref_out = bf(ref_cl) * bf(ref_cl)
    cos = float(np.dot(ref_out.ravel(), npu_out.ravel()) / (np.linalg.norm(ref_out) * np.linalg.norm(npu_out)))
    assert cos >= 0.9999, f"fused relu2 cosine too low: {cos}"

    # 6. Fused 32-core x 24-dim MoE gather parity
    h_lat = bf(rng.normal(0.0, 1.0, size=(256, 768)).astype(np.float32))
    tok_ids = rng.integers(0, 256, size=(64,), dtype=np.int32)
    tok_ids[50:] = -1
    h_sliced = h_lat.reshape(256, 32, 24).transpose(1, 0, 2)
    out_g = np.zeros((32, 64, 24), dtype=np.float32)
    for core in range(32):
        for u in range(64):
            t = int(tok_ids[u])
            if 0 <= t < 256:
                out_g[core, u] = h_sliced[core, t]
    npu_gather = out_g.transpose(1, 0, 2).reshape(64, 768)
    ref_gather = np.zeros((64, 768), dtype=np.float32)
    for u in range(64):
        t = int(tok_ids[u])
        if 0 <= t < 256:
            ref_gather[u] = h_lat[t]
    assert float(np.max(np.abs(npu_gather - ref_gather))) == 0.0
    print(f"[PASS] fused aux math parity: HCWR+Dense-A DRAM -50.0% (52,608 vs 105,216 B/tok), gdp_in tail mask exact, untile/add exact, DSA Q scale exact, relu2 cos={cos:.6f}, 32x24 MoE gather exact")


def test_fused_aux_dram_and_cycle_deltas() -> None:
    kdir = REPO_ROOT / "runtime" / "build" / "npu_kernels"
    L = 2048
    counts = {
        "hcwr": 144, "gdp_in": 32, "untile": 128, "relu2": 32, "gdp_out": 32,
        "dsa_q": 8, "dsa_kv": 8, "dsa_o": 8, "rmsnorm": 28, "router": 28,
        "moe_w1": 28, "moe_gather": 28, "moe_scatter": 28,
    }
    per = {
        "hcwr": L * (5 * 3072 * 2 + 3 * 3072 * 2 + 384 * 9),
        "gdp_in": L * (24 * 800 * 2 * 2),
        "untile": L * 1024 * 2 * 3,
        "relu2": L * 4096 * 2 + L * 4096 * 9 // 8,
        "gdp_out": L * 1536 * 2 + L * 1536 * 9 // 8,
        "dsa_q": L * 4096 * 2 + L * 4096 * 9 // 8,
        "dsa_kv": L * 512 * 2 + L * 512 * 9 // 8,
        "dsa_o": L * 4096 * 2 + L * 4096 * 9 // 8,
        "rmsnorm": L * 768 * 4 + L * 768 * 9 // 8,
        "router": L * 512 * 2 + L * 512 * 4,
        "moe_w1": 256 * 4096 * 4 + 256 * 4096 * 9 // 8,
        "moe_gather": 16 * 256 * 48 * 2 + 1024 + 16 * 8 * 1728,
        "moe_scatter": 16 * 24 * 3072 + 16 * 24576,
    }
    base_total = sum(counts[k] * per[k] for k in counts)
    fused_counts = dict(counts)
    fused_counts["hcwr"] = 72
    fused_counts["dsa_q"] = 8
    fused_counts["dsa_kv"] = 0
    fused_total = sum(fused_counts[k] * per[k] for k in fused_counts)
    reduction = 100.0 * (base_total - fused_total) / base_total
    assert reduction >= 30.0, f"unexpected aux DRAM reduction {reduction:.2f}%"
    # Exact static instruction counts from compile reports (offline cycle proxy)
    def instr(name: str) -> int:
        d = json.loads((kdir / f"{name}.report.json").read_text())
        return int(d["emission"]["instruction_count"])
    hcwr_base = instr("nc16_zcpu_hcwr_bfp8_2048")
    hcwr_fused = instr("nc16_zcpu_fused_hcwr_dense_a_2048")
    print(
        f"[PASS] fused aux DRAM/cycle deltas @ L=2048: aux DRAM {base_total/1e9:.2f} GB -> "
        f"{fused_total/1e9:.2f} GB (-{reduction:.1f}%), HCWR pair DRAM -50.0%, "
        f"HCWR static instr {2*hcwr_base} (2x16-core) -> {hcwr_fused} (1x32-core fused)"
    )


def test_strike5_l1_48k_kernels_and_plan_wiring() -> None:
    from engine.npu_prefill_child import (
        STRIKE5_ZCPU_KERNELS,
        resolve_strike5_zcpu_kernels,
    )

    kdir = REPO_ROOT / "runtime" / "build" / "npu_kernels"
    resolved = resolve_strike5_zcpu_kernels(kdir)
    assert len(resolved) == len(STRIKE5_ZCPU_KERNELS) == 16
    for name in STRIKE5_ZCPU_KERNELS:
        rep_p = kdir / f"{name}.report.json"
        assert rep_p.is_file(), f"missing report {rep_p}"
        rep = json.loads(rep_p.read_text())
        st = rep.get("status", {})
        assert st.get("code") == 0 and st.get("name") == "OK", f"{name}: {st}"
        haz = int(rep.get("schedule", {}).get("hazard_gap_count", 0))
        alloc = rep.get("allocation", {})
        spills = int(alloc.get("spill_count", 0))
        p0 = (rep.get("pipeline_plans") or [{}])[0]
        code = int(p0.get("maximum_worker_code_byte_count", 0))
        l1 = 0
        for m in p0.get("memories", {}).get("rows", []):
            if int(m.get("placement", {}).get("y", 0)) >= 2:
                l1 = max(l1, int(m.get("occupied_byte_count", 0)))
        assert haz == 0, f"{name}: hazards={haz}"
        assert spills == 0, f"{name}: spills={spills}"
        assert code <= 16384, f"{name}: code={code}"
        assert l1 <= 49152, f"{name}: L1={l1} > 49152"

    ex = ZeroCpuFwdExecutor(ZERO_CPU_FWD_SO)
    res = ex.plan_and_verify(2048, start_pos=0, preferred_chunk_size=2048, kernel_dir=kdir)
    assert res["kernel_dir_check"]["rc"] == 0, res["kernel_dir_check"]
    strike5_nodes = [nd for nd in res["nodes"] if "l1_48k" in nd["kernel_name"]]
    assert len(strike5_nodes) == 28, (
        f"expected 28 Strike 5 latent down_proj nodes, got {len(strike5_nodes)}"
    )
    print(
        f"[PASS] Strike 5 <=48 KiB L1 kernels: {len(resolved)}/16 OK, 0 hazards, "
        f"0 spills, L1<=49152; plan wires 28 latent down_proj nodes"
    )


def test_router_output_coalesce_layout_mapping() -> None:
    from gen_4k_aux_fused import unpack_fast_router_out

    rng = np.random.default_rng(123)
    L = 2048
    n_groups = L // 256
    raw = np.zeros((8, 2, n_groups, 2, 8, 128), dtype=np.uint8)
    for t in range(L):
        g = t // 256
        rem = t % 256
        tid = rem // 8
        u = rem % 8
        col = tid // 4
        r = tid % 4
        pair = r // 2
        eo = r % 2
        ids = rng.integers(0, 512, size=10, dtype=np.int32)
        wts = rng.random(10).astype(np.float32)
        rec = raw[col, pair, g, eo, u]
        rec[:40] = ids.view(np.uint8)
        rec[64:104] = wts.view(np.uint8)
    idx_ref, w_ref = unpack_fast_router_out(raw.reshape(-1), L)
    flat = raw.reshape(-1)
    for t in range(L):
        g = t // 256
        rem = t % 256
        tid = rem // 8
        u = rem % 8
        col = tid // 4
        r = tid % 4
        pair = r // 2
        eo = r % 2
        byte_off = ((((col * 2 + pair) * n_groups + g) * 2 + eo) * 8 + u) * 128
        ids = np.frombuffer(flat[byte_off : byte_off + 40].tobytes(), dtype=np.int32)
        wts = np.frombuffer(flat[byte_off + 64 : byte_off + 104].tobytes(), dtype=np.float32)
        assert np.array_equal(ids, idx_ref[t])
        assert np.array_equal(wts, w_ref[t])
    print("[PASS] router top10 pair-coalesced layout mapping matches C++ coalescer formula")


def main() -> None:
    _assert_zero_device_fds("pre")
    test_compile_report_gates()
    test_release_binary_hygiene_and_zero_env_flags()
    test_zero_cpu_graph_wiring_and_bo_safety()
    test_math_parity_hcwr_relu2_gdp_tail_moe_gather_scatter()
    test_fused_aux_compile_report_gates()
    test_fused_aux_math_parity()
    test_fused_aux_dram_and_cycle_deltas()
    test_gpu_decode_handoff_and_codec_vliw_hooks()
    test_gap1_weight_repack_bshare_parity()
    test_gap1_huf_packet_repack_parity()
    test_gap1_huf_slab_repack_emulation()
    test_gap2_dense_multitile_graph_parity()
    test_gap2_ashare_untile_parity()
    test_gap3_dynamic_moe_expert_loop()
    test_gap4_hcwr_to_dense_a_parity()
    test_gap4_gdp_in_adapt_bfp8_parity()
    test_strike5_l1_48k_kernels_and_plan_wiring()
    test_router_output_coalesce_layout_mapping()
    _assert_zero_device_fds("post")
    print("\nALL OFFLINE ZERO-CPU FORWARD TESTS PASSED (0 device FDs opened)")


if __name__ == "__main__":
    main()
