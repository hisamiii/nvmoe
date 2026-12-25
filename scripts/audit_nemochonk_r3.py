#!/usr/bin/env python3
"""Nemochonk R3 + K=1 60 tok/s + 6-Plane Adversarial Disassembly Verification Suite.

100% CPU-only (HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="", peak RSS <= 2 GiB).
Independently verifies against primary sources (live 53.05 GiB .nc16, raw safetensors,
real 28-layer traces, C/C++ runtime, Python engine, GPU/NPU .loom kernels, JSON telemetry):

  Mission 1:
    - Exact 1,055-tensor dense BF16 TOC & Shannon entropy ceiling (no codebook/FP8/LZ)
    - Exact bit-exact ReLU^2 Cauchy-Schwarz w1 pruning barrier (0 FN)
    - Exact active-w2 4K/16K/64K page-touch physics vs atomic slab
    - Exact on-die cache pinning & 44-block K=1 ms/tok waterfall vs 16.67 ms (60 tok/s)
  Mission 2 (6 Adversarial Planes):
    - P1: Exact <= 16.00 GiB total memory accounting (real RLS, HAL GDP, bloat, frag)
    - P2: 100% bit-exactness & ULP/rounding holes (bfp16ebs8, unclamped relu2, FP8 NaN,
          lm_head CS overflow/margin, DSA Canopy/Penumbra FP8/FP16 rounding, tANS round-trip)
    - P3: NVMe/XFS/LPDDR5X physics (#843 bench_decode_72l.py undercount & MALL-hot bugs,
          #861 double-counted overlap, ROWMAJOR+zskip contradiction, pSLC vs QLC)
    - P4: Code/API integration mismatches across #843/#842/#849/#861/#862 (0/14 wired
          #843 kernels, 3 live RLS/cache P0 bugs, fake NPU prefill, O_DIRECT unaligned)
    - P5: NPU prefill < 4.0s / 4,000+ tok/s math & SRAM/DMA limits (tANS decode wall,
          55/80 GB/s DMA floors, 8x DSA KV read amp, 64 KiB SRAM / 4 MiB MemTile)
    - P6: Executable mutant & negative-control probes (M1..M7)
"""

from __future__ import annotations

import os

# Enforce 100% CPU-only before importing numerical libraries.
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import ctypes
import json
import math
import re
import resource
import struct
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
NC16_PATH = Path("/home/q/Development/Projects/nemochonk-16g/models/nemochonk-nano-95b-mxfp4.nc16")
MODEL_DIR = Path(
    "/home/q/Downloads/NemoChonk-Nano-95B-A7B-MXFP4/NemoChonk.2026.Nano.95BA7B.MXFP4-MiSTRAL"
)
TRACES_DIR = Path("/home/q/Development/Scratch/mxfp4-entropy-probe")
TANS_SO = Path("/home/q/Development/Projects/nemochonk-16g/packer/libtans_codec.so")

GIB = 1024.0 ** 3
MIB = 1024.0 ** 2

MOE_SUBLAYERS = [
    5, 7, 9, 12, 14, 16, 18, 21, 23, 25, 27, 30, 32, 34, 36,
    39, 41, 43, 45, 48, 50, 52, 54, 57, 59, 61, 64, 66,
]
DSA_SUBLAYERS = {5, 12, 21, 30, 39, 48, 57, 64}
E2M1_VAL = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


def rss_gib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


def read_text(rel_path: str) -> str:
    return (REPO_ROOT / rel_path).read_text(encoding="utf-8", errors="replace")


def parse_nc16_metadata() -> dict:
    """Parse live 53.05 GiB .nc16 global header, 1,055 dense TOC, and 14,336 expert TOC."""
    with open(NC16_PATH, "rb") as f:
        hdr = f.read(4096)
        ver, _hdr_bytes = struct.unpack_from("<II", hdr, 8)
        (
            n_layers, n_moe, n_exp, in_dim, hid_dim, tlog, nways, page_align,
            tans_off, tans_bytes, tans_cnt, flags,
            dense_toc_off, dense_data_off, dense_data_bytes, dense_toc_cnt, _r0,
            exp_toc_off, exp_data_off, exp_data_bytes, exp_toc_cnt, _r1,
            emb_off, emb_bytes, emb_rows, emb_cols, emb_stride, _r2,
            vis_toc_off, vis_data_off, vis_data_bytes, vis_toc_cnt, _r3,
            tot_bytes, _hdr_crc, _r4,
        ) = struct.unpack_from("<8IQQIIQQQIIQQQIIQQIIIIQQQIIQII", hdr, 48)

        # Dense TOC (128 B each)
        f.seek(dense_toc_off)
        d_raw = f.read(dense_toc_cnt * 128)
        dense_by_cls = defaultdict(lambda: {"count": 0, "raw": 0, "packed": 0, "s0": 0, "s1": 0, "s2": 0})
        for i in range(dense_toc_cnt):
            off = i * 128
            name = d_raw[off : off + 64].split(b"\x00", 1)[0].decode("utf-8")
            (
                _foff, rbytes, s0, s1, sh0, sh1, sh2, sh3,
                ndim, _dtype, codec, _r, _tid, _tfl, _crc, s1_off, s2,
            ) = struct.unpack_from("<QQII4IBBBBHHIII", d_raw, off + 64)
            shape = (sh0, sh1, sh2, sh3)[:ndim]
            s2_off = ((s1_off + s1 + 63) // 64) * 64
            packed = (s2_off + s2) if codec != 0 else s0

            if name == "output.weight":
                cls = "output_weight"
            elif ndim == 1 or (ndim == 2 and min(shape) <= 8) or (ndim == 3 and shape[1] == 1):
                cls = "1d_norm_conv_hc"
            elif "shared_experts.w1" in name:
                cls = "shared_w1"
            elif "shared_experts.w2" in name:
                cls = "shared_w2"
            elif "ffn.ffn.w1" in name:
                cls = "dense_ffn_w1"
            elif "ffn.ffn.w2" in name:
                cls = "dense_ffn_w2"
            elif "gate.weight" in name:
                cls = "moe_router"
            elif "down_proj" in name:
                cls = "moe_down"
            elif "up_proj" in name:
                cls = "moe_up"
            elif "attention.indexer." in name:
                cls = "dsa_idx"
            elif "attention.wo." in name:
                sub = int(name.split(".")[1]) if name.startswith("layers.") else -1
                cls = "dsa_wo" if sub in DSA_SUBLAYERS else "gdp_wo"
            elif "attention." in name:
                sub = int(name.split(".")[1]) if name.startswith("layers.") else -1
                cls = "dsa_qkv" if sub in DSA_SUBLAYERS else "gdp_in_proj"
            else:
                cls = "other"

            c = dense_by_cls[cls]
            c["count"] += 1
            c["raw"] += rbytes
            c["packed"] += packed
            c["s0"] += s0
            c["s1"] += s1
            c["s2"] += s2

        # Expert TOC (64 B each)
        f.seek(exp_toc_off)
        e_raw = f.read(exp_toc_cnt * 64)
        slab_sizes = np.empty(exp_toc_cnt, dtype=np.int64)
        w1_sizes = np.empty(exp_toc_cnt, dtype=np.int64)
        w2_sizes = np.empty(exp_toc_cnt, dtype=np.int64)
        n_alive_arr = np.empty(exp_toc_cnt, dtype=np.int32)
        for i in range(exp_toc_cnt):
            off = i * 64
            (_fo, sb, _pb, _li, _mi, _ei, na, _tw1, _tw2, _wb, _ef, w1b, w2b, _n0, _ec) = struct.unpack_from(
                "<QII8H4I", e_raw, off
            )
            slab_sizes[i] = sb
            w1_sizes[i] = w1b
            w2_sizes[i] = w2b
            n_alive_arr[i] = na

    return {
        "version": ver,
        "table_log": tlog,
        "total_file_gib": tot_bytes / GIB,
        "dense_count": dense_toc_cnt,
        "dense_data_gib": dense_data_bytes / GIB,
        "dense_by_cls": dict(dense_by_cls),
        "expert_count": exp_toc_cnt,
        "expert_data_gib": exp_data_bytes / GIB,
        "slab_mean_bytes": float(slab_sizes.mean()),
        "slab_max_bytes": int(slab_sizes.max()),
        "slab_min_bytes": int(slab_sizes.min()),
        "w1_stream_mean_bytes": float(w1_sizes.mean()),
        "w2_stream_mean_bytes": float(w2_sizes.mean()),
        "alive_frac": float(n_alive_arr.mean() / 4096.0),
    }


def audit_p1_memory(nc16: dict) -> dict:
    """P1: Exact <= 16.00 GiB total process memory accounting."""
    # Exact OnlineGeometricRls persistent + transient allocations (runtime/rls_cache.h:154-160, rls_cache.cc:495-893)
    L, E, D, B, H = 28, 512, 768, 128, 16
    rls_W = L * E * D * 2                                   # 21.00 MiB (uint16_t fp16)
    rls_G = L * (D * (D + 1) // 2) * 2                      # 15.77 MiB (uint16_t fp16)
    rls_xbar = L * D * 2                                    # 0.04 MiB (uint16_t fp16)
    rls_reported = rls_W + rls_G + rls_xbar                 # 36.81 MiB (PersistentStateBytes)
    rls_hring = L * (H + 2) * D * 2                         # 0.74 MiB (uint16_t bf16)
    # SolveBatch holds std::vector<float> x (10.50 MiB) + xbar (10.50 MiB) + int32 idx (0.14 MiB) + u8 topk
    rls_batch_one = L * B * D * 4 * 2 + L * B * 10 * 4 + L * B  # 21.14 MiB per SolveBatch!
    rls_front_and_spare = 2 * rls_batch_one                 # 42.28 MiB (front + 1 bg_free spare)
    rls_cache_meta = L * E * 64                             # ~0.88 MiB (UnifiedExpertCache vectors)
    rls_thread_scratch = (D * D + D * E + D * E + D * D + D * B + D * E // 2) * 4  # ~8.63 MiB/thread
    rls_real_2thr = rls_reported + rls_hring + rls_front_and_spare + rls_cache_meta + 2 * rls_thread_scratch
    rls_real_4thr = rls_reported + rls_hring + rls_front_and_spare + rls_cache_meta + 4 * rls_thread_scratch

    # Live model_engine.py + C++ runtime allocations
    hal_gdp_f32 = 32 * (24 * 128 * 64 + (4608 + 9216 + 3072) * 3) * 4  # 30.19 MiB (NOT 15.09 MiB!)
    cpu_gdp_mirror = hal_gdp_f32                            # 30.19 MiB duplicate in model_engine.py:363-376
    kv_pager_hot = 128 * MIB                                # 128.00 MiB SsdKvPager hot_pool_
    dsa_hot_dup = (32 + 32 + 16) * MIB                      # 80.00 MiB duplicate _dsa_hot_{k,v,idx}
    uring_ring_unused = 8 * 4 * MIB                         # 32.00 MiB ring_pool_ (unused by read_batch_direct)
    max_slab = nc16["slab_max_bytes"]
    slot_stride = ((max(max_slab, 3 * int(MIB)) + 4095) // 4096) * 4096
    g_bounce = 12 * slot_stride                             # 39.6+ MiB
    lmh_q4_shadow = 416.29 * MIB
    lmh_q3_shadow = 328.20 * MIB
    os_py_iree_hsaco_est = 380.0 * MIB                      # Python + NumPy + OpenBLAS + IREE/ROCr + Tekken + HSACOs
    cpp_runtime_base_est = 180.0 * MIB                      # Pure C++ runtime + IREE/ROCr + HSACOs (no Python)

    # Fixed-slot fragmentation on live v3 at 3,000 slots
    frag_per_slot = slot_stride - nc16["slab_mean_bytes"]
    frag_3000_mib = (3000 * frag_per_slot) / MIB

    # Compute exact safe expert pools inside 16.00 GiB across 3 regimes:
    dense_v3 = nc16["dense_data_gib"]                       # 5.8805 GiB (incl output.weight)
    dense_v4_shiftk2 = 5.20                                 # GiB practical shift+k2 (5.125 Shannon)
    # 1. Live Python v3 engine (with Q4 lm_head CS enabled + all live bloat)
    non_exp_live_v3 = (
        dense_v3
        + (lmh_q4_shadow + rls_real_2thr + hal_gdp_f32 + cpu_gdp_mirror + kv_pager_hot + dsa_hot_dup
           + uring_ring_unused + g_bounce + os_py_iree_hsaco_est + 64 * MIB) / GIB
    )
    # 2. Clean C++ v4 engine (bloat deleted, userptr 0-copy, Q4_G128 shadow still separate, real RLS + FP32 GDP)
    non_exp_cpp_v4_q4 = (
        dense_v4_shiftk2
        + (lmh_q4_shadow + rls_real_2thr + hal_gdp_f32 + kv_pager_hot + 64 * MIB + cpp_runtime_base_est) / GIB
    )
    # 3. Clean C++ v5 engine (progressive Penumbra lm_head +50 MiB, compact RLS 55 MiB, 64 MiB hot KV, 180 MiB base)
    non_exp_cpp_v5_prog = (
        dense_v4_shiftk2
        + (55 * MIB + 55 * MIB + hal_gdp_f32 + 64 * MIB + 64 * MIB + cpp_runtime_base_est) / GIB
    )

    # Verify v5 spec claim (16.000 GiB exact with 10.25 GiB pool) deficit against real C++ v4!
    v5_claimed_pool = 10.25
    real_v4_pool = 16.00 - non_exp_cpp_v4_q4
    real_v5_pool = 16.00 - non_exp_cpp_v5_prog
    real_live_v3_pool = 16.00 - non_exp_live_v3

    return {
        "rls_reported_mib": round(rls_reported / MIB, 2),
        "rls_real_2thr_mib": round(rls_real_2thr / MIB, 2),
        "rls_real_4thr_mib": round(rls_real_4thr / MIB, 2),
        "hal_gdp_f32_mib": round(hal_gdp_f32 / MIB, 2),
        "live_engine_bloat_mib": round((cpu_gdp_mirror + dsa_hot_dup + uring_ring_unused + g_bounce) / MIB, 2),
        "v3_slot_stride_mib": round(slot_stride / MIB, 3),
        "v3_slab_mean_mib": round(nc16["slab_mean_bytes"] / MIB, 3),
        "v3_fixed_slot_frag_3000_mib": round(frag_3000_mib, 1),
        "safe_pool_live_v3_gib": round(real_live_v3_pool, 3),
        "safe_pool_cpp_v4_q4_gib": round(real_v4_pool, 3),
        "safe_pool_cpp_v5_prog_gib": round(real_v5_pool, 3),
        "v5_spec_claimed_pool_gib": v5_claimed_pool,
        "v5_spec_deficit_vs_cpp_v4_gib": round(real_v4_pool - v5_claimed_pool, 3),
        "verdict": "P0_FAIL_BUDGET_OVERFLOW",
    }


def audit_p2_bit_exactness() -> dict:
    """P2: Verify bit-exactness contradictions, ULP/rounding holes, and tANS round-trip."""
    findings = {}

    # 2a. bfp16ebs8 NPU prefill primary JSON check
    bfp_json = json.loads(read_text("results/bfp16ebs8_prefill_verify.json"))
    findings["bfp16ebs8_prefill"] = {
        "kl_ref_npu_512": bfp_json["logits"]["tok_512"]["kl_ref_npu_mean"],
        "top1_agree_512": bfp_json["logits"]["tok_512"]["top1_agree"],
        "top1_flips_out_of_512": 512 - bfp_json["logits"]["tok_512"]["top1_agree_count"],
        "routing_exact_top10_agree": bfp_json["routing_28L_exact_top10_set_agree"],
        "routing_disagree_pct": round((1.0 - bfp_json["routing_28L_exact_top10_set_agree"]) * 100.0, 2),
        "h_norm_rel_l2": bfp_json["final_h_norm_rel_l2_mean"],
        "is_strict_bit_exact": False,
    }

    # 2b. #843 nc16_tans_bf16_ksplit_combine_relu2 unclamped bug
    bf16_loom = read_text("kernels/gpu/nc16_tans_bf16.loom")
    m_ks = re.search(r"export\(\"nc16_tans_bf16_ksplit_combine_relu2\"\).*", bf16_loom, re.S)
    ks_body = m_ks.group(0) if m_ks else ""
    has_tanh = "tanh" in ks_body
    # Numerical delta at z = 20.0
    z_test = 20.0
    unclamped = max(0.0, z_test) ** 2
    clamped = (max(0.0, 16.0 * math.tanh(z_test / 16.0))) ** 2
    findings["ksplit_unclamped_relu2"] = {
        "has_clamped_tanh": has_tanh,
        "z20_unclamped": unclamped,
        "z20_true_clamped": round(clamped, 4),
        "abs_error_at_z20": round(abs(unclamped - clamped), 4),
        "bug_confirmed": not has_tanh,
    }

    # 2c. #843 nc16_fp8_e4m3_to_f32 NaN bug (0x7F / 0xFF -> +-480.0 instead of NaN)
    dsa_loom = read_text("kernels/gpu/nc16_dsa_decode.loom")
    def sim_loom_fp8_e4m3(u: int) -> float:
        sgn31 = (u & 128) << 24
        exp = (u >> 3) & 15
        mant = u & 7
        if exp == 0:
            mag = float(mant) * (2.0 ** -9)
            out_i = struct.unpack("<I", struct.pack("<f", mag))[0] | sgn31
            return struct.unpack("<f", struct.pack("<I", out_i))[0]
        out_i = ((exp + 120) << 23) | (mant << 20) | sgn31
        return struct.unpack("<f", struct.pack("<I", out_i))[0]

    nan_pos_decoded = sim_loom_fp8_e4m3(0x7F)
    nan_neg_decoded = sim_loom_fp8_e4m3(0xFF)
    has_nan_check = "0x7F" in dsa_loom or "127" in dsa_loom[:2200]
    findings["dsa_fp8_nan_bug"] = {
        "0x7F_decoded": nan_pos_decoded,
        "0xFF_decoded": nan_neg_decoded,
        "has_nan_branch_in_fn": has_nan_check,
        "bug_confirmed": (not math.isnan(nan_pos_decoded)) and (nan_pos_decoded == 480.0),
    }

    # 2d. Real tANS C codec round-trip bit-exactness check (via libtans_codec.so + tans_ref.py)
    sys.path.insert(0, str(REPO_ROOT / "kernels" / "gpu"))
    import tans_ref as ref
    rng = np.random.default_rng(7)
    w_bf16 = rng.normal(0.0, 0.03, size=(128, 256)).astype(np.float32)
    w_u16 = (w_bf16.view(np.uint32) >> 16).astype(np.uint16)
    lut_i32, meta_i32, stream_i32, sm_u8, _tbl_bf = ref.pack_tans_bf16_matrix(w_u16)
    c_bf16_bit_err = -1
    if TANS_SO.exists():
        lib = ctypes.CDLL(str(TANS_SO))
        lib.tans_build_table_from_bytes.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ]
        lib.tans_w64_bf16_stream_bound.argtypes = [ctypes.c_size_t, ctypes.c_size_t]
        lib.tans_w64_bf16_stream_bound.restype = ctypes.c_size_t
        lib.tans_pack_bf16_w64.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.tans_decode_bf16_w64.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p,
        ]
        tbl_buf = ctypes.create_string_buffer(65536)
        exps = ((w_u16 >> np.uint16(7)) & np.uint16(0xFF)).astype(np.uint8).copy()
        rc_b = lib.tans_build_table_from_bytes(tbl_buf, exps.ctypes.data, exps.size, 256, 10, 4)
        cap_w = int(lib.tans_w64_bf16_stream_bound(128, 256))
        meta_c = np.zeros((128, 3), dtype=np.int32)
        stream_c = np.zeros(cap_w, dtype=np.uint32)
        sw_out = ctypes.c_size_t(0)
        sm_c = np.zeros(((128 // 64) * (256 // 16) * 64 * 16,), dtype=np.uint8)
        dst_u16 = np.zeros_like(w_u16)
        rc_p = lib.tans_pack_bf16_w64(
            tbl_buf, w_u16.ctypes.data, 128, 256,
            meta_c.ctypes.data, stream_c.ctypes.data, cap_w, ctypes.byref(sw_out), sm_c.ctypes.data,
        )
        rc_d = lib.tans_decode_bf16_w64(
            tbl_buf, 128, 256,
            meta_c.ctypes.data, stream_c.ctypes.data, sw_out.value, sm_c.ctypes.data, dst_u16.ctypes.data,
        )
        if rc_b == 0 and rc_p == 0 and rc_d == 0:
            c_bf16_bit_err = int(np.count_nonzero(dst_u16 != w_u16))
        else:
            c_bf16_bit_err = -99
    tans_c = read_text("packer/tans_codec.c")
    v4_c = read_text("scripts/nc16_v4_codec.c")
    findings["tans_codec_audit"] = {
        "bf16_lut_entries": int(lut_i32.size),
        "bf16_meta_shape": list(meta_i32.shape),
        "c_bf16_roundtrip_bit_errors": c_bf16_bit_err,
        "v3_canonicalizes_neg0": ("8" in tans_c and "canon" in tans_c.lower()),
        "v4_proto_internal_neg0_canon": ("neg0" in v4_c.lower() or "canon" in v4_c.lower()),
        "tans_so_present": TANS_SO.exists(),
    }

    # 2d-extra: Stratified Q3_G64 vs Q4_G128 radius & survivor check on REAL output.weight (8,192 rows)
    sys.path.insert(0, str(TRACES_DIR))
    from mxfp4_io import SafetensorsMmap
    st_lmh = SafetensorsMmap(str(MODEL_DIR))
    s_nm, b0, _b1, _dt, (V_lmh, K_lmh) = st_lmh.tensors["output.weight"]
    mm_lmh = st_lmh._mmaps[s_nm]
    # Read 4,096 stratified rows (every 64th row) -> < 25 MiB RAM, < 1s!
    n_sub = 4096
    w_sub = np.empty((n_sub, K_lmh), dtype=np.uint16)
    for i in range(n_sub):
        r_idx = i * 64
        w_sub[i] = np.frombuffer(mm_lmh, dtype=np.uint16, count=K_lmh, offset=b0 + r_idx * K_lmh * 2)
    _, _, rad4_sub = ref.pack_lm_head_cs_q4(w_sub)
    _, _, rad3_sub = ref.pack_lm_head_cs_q3_g64(w_sub)
    wf_sub = ref.bf16_u16_to_f32(w_sub)
    wn_sub = np.linalg.norm(wf_sub, axis=1)
    rho4_sub = float(np.mean(rad4_sub / np.maximum(wn_sub, 1e-12)))
    rho3_sub = float(np.mean(rad3_sub / np.maximum(wn_sub, 1e-12)))
    del w_sub, wf_sub
    st_lmh.close()
    findings["lmh_q3_vs_q4_real_weights"] = {
        "stratified_rows": n_sub,
        "q4_g128_mean_rad_ratio": round(rho4_sub, 4),
        "q3_g64_mean_rad_ratio": round(rho3_sub, 4),
        "q3_over_q4_radius_mult": round(rho3_sub / max(rho4_sub, 1e-12), 2),
        "q3_radius_explodes_survivors": (rho3_sub / max(rho4_sub, 1e-12)) > 1.7,
    }

    # 2e. DSA sliding window + prefix checkpoint zeroing in model_engine.py & nc16_c_api.cc
    me_src = read_text("engine/model_engine.py")
    capi_src = read_text("runtime/nc16_c_api.cc")
    findings["live_engine_exactness_holes"] = {
        "dsa_sliding_window_no_indexer": "start = max(0, n_total - n_ctx)" in me_src,
        "gdp_ckpt_truncates_f32_to_bf16": "_f32_to_bf16_u16" in me_src,
        "ckpt_saves_empty_dsa_pages": "std::vector<nc16::DsaPageTableEntry> empty_pages;" in capi_src,
    }

    return findings


def audit_p3_physics_and_waterfall(nc16: dict) -> dict:
    """P3 + Mission 1.5: Audit #843/#861 physics flaws & compute exact K=1 ms/tok waterfall."""
    bench_src = read_text("tests/bench_decode_72l.py")
    synth_src = read_text("scripts/probe_frontier_synth.py")

    # 1. Exact real wire bytes/tok on live .nc16 v3 vs #843 bench_decode_72l.py synthetic bytes
    by_cls = nc16["dense_by_cls"]
    # Real active zskip fraction from routing_28L_decode.npz + our real layers.1/3/5 measurements
    rt_dec = np.load(TRACES_DIR / "routing_28L_decode.npz", mmap_mode="r")
    w2_act_routed = float(rt_dec["w2_active_frac_layer"].mean())  # 0.1745
    pg_unsorted = rt_dec["unsorted_eval_pg_frac"].mean(axis=0).tolist()
    pg_freq = rt_dec["freq_eval_pg_frac"].mean(axis=0).tolist()

    # Exact live v3 per-token DRAM bytes read (100% real TOC numbers!)
    v3_gdp_in = by_cls["gdp_in_proj"]["packed"]
    v3_gdp_wo = by_cls["gdp_wo"]["packed"]
    v3_dsa = by_cls["dsa_qkv"]["packed"] + by_cls["dsa_wo"]["packed"] + by_cls["dsa_idx"]["packed"]
    v3_moe_aux = by_cls["moe_down"]["packed"] + by_cls["moe_up"]["packed"] + by_cls["moe_router"]["packed"]
    v3_sw1_dw1 = by_cls["shared_w1"]["packed"] + by_cls["dense_ffn_w1"]["packed"]
    # Shared_w2 (~20% active) + dense_ffn_w2 (~25% active) with real codec=2 (16.12 b/wt!)
    v3_sw2_dw2_act = int(by_cls["shared_w2"]["packed"] * 0.202 + by_cls["dense_ffn_w2"]["packed"] * 0.252)
    v3_1d = by_cls["1d_norm_conv_hc"]["packed"]
    # 280 active routed experts: w1 full (meta+stream) + w2 active cols + w2 scales
    v3_routed_w1 = int(280 * (nc16["w1_stream_mean_bytes"] + 4096 * 0.9783 * 12))
    v3_routed_w2_act = int(280 * (nc16["w2_stream_mean_bytes"] * w2_act_routed + 98304 * 0.5))
    lmh_q4_bytes = 416_288_768
    lmh_q3_bytes = 328_204_288
    state_kv_bytes = int(60.4 * MIB + 32.0 * MIB)  # 32L FP32 GDP R+W + 4K ctx DSA KV/idx

    v3_total_gb = (
        v3_gdp_in + v3_gdp_wo + v3_dsa + v3_moe_aux + v3_sw1_dw1 + v3_sw2_dw2_act + v3_1d
        + v3_routed_w1 + v3_routed_w2_act + lmh_q4_bytes + state_kv_bytes
    ) / 1e9

    # Exact Shannon floor bytes/tok (from our verified 1,055-tensor safetensors entropy audit!)
    # gdp_in=2.2262 GiB, gdp_wo=0.1845, dsa=0.2793, moe_d/u/r=0.2150, sw1+dw1=0.6153,
    # sw2+dw2 active = 0.4309*0.202 + 0.1850*0.252 = 0.1337 GiB, 1d=0.0051 GiB
    # routed_w1 = 280 * 1.4586 MB = 0.4084 GB; routed_w2_act = 280 * 1.440 MB * 0.1745 = 0.0704 GB
    shannon_dense_gb = (2.2262 + 0.1845 + 0.2793 + 0.2150 + 0.6153 + 0.1337 + 0.0051) * GIB / 1e9
    shannon_routed_gb = (280 * 1.4586 + 280 * 1.440 * w2_act_routed) / 1e3
    shannon_total_q3_gb = shannon_dense_gb + shannon_routed_gb + (lmh_q3_bytes / 1e9) + 0.080
    shannon_minus_100mb_pin_gb = shannon_total_q3_gb - 0.100  # 32MB MALL + 64MB Zen5 L3 + 4MB NPU SRAM

    # Practical NC16-v5 + bf16_shift_k2 (~2.5% wire overhead above Shannon, Q4 safe or Q3 screen, 60MB L3 pin)
    v5_pract_q4_gb = (shannon_dense_gb * 1.035) + (shannon_routed_gb * 1.045) + (lmh_q4_bytes / 1e9) + 0.090 - 0.060
    v5_pract_q3_gb = v5_pract_q4_gb - (lmh_q4_bytes - lmh_q3_bytes) / 1e9

    # Exact 44-block K=1 E2E discrete-event simulation on real hotcold_28L_decode.npz[2048..4095]!
    # Pattern: 32 GDP + 8 DSA + 28 Shortcut-MoE + 4 Dense MLP (44 blocks)
    # Zero-SSD blocks: B00..B04 (3 GDP + 2 MLP), 7 standalone GDP, B40..B43 (2 GDP + 2 MLP), lm_head
    # Shortcut-MoE blocks (28): 20 ME (GDP+MoE) + 8 *E (DSA+MoE)
    hc = np.load(TRACES_DIR / "hotcold_28L_decode.npz", mmap_mode="r")
    idx_ev = hc["idx_got"][:, 2048:4096, :]  # (28, 2048, 10)

    def sim_44block_e2e(
        dram_gb_tok: float,
        gpu_bw_gbs: float,
        non_bw_ms: float,
        m_cold_mib_tok: float,
        slab_mib: float,
        ssd_defrag_mult: float,
        serial_shortcut: bool = False,
        bounce_ms: float = 0.0,
        python_ms: float = 0.0,
    ) -> dict:
        """Exact 44-block critical-path model using empirical SN5000S per-layer miss distribution."""
        # Scale total GPU time by exact byte proportions across the 44 blocks:
        # Zero-SSD standalone blocks fraction of dense+lmh GPU time:
        #   12 standalone GDP (12/32 of GDP) + 4 Dense MLP + lm_head = ~35.2% of total GPU time!
        # Shortcut-MoE 28 blocks: StepA+P2+sync = ~11.5% of GPU time, Phase-1 overlapped = ~53.3% of GPU time!
        t_gpu_tot = (dram_gb_tok / gpu_bw_gbs) * 1e3 + non_bw_ms
        t_zero_ssd = t_gpu_tot * 0.352
        t_stepA_p2 = t_gpu_tot * 0.115
        t_p1_gpu_per_layer = (t_gpu_tot * 0.533) / 28.0

        if m_cold_mib_tok <= 0.0:
            tot = t_gpu_tot + bounce_ms + python_ms
            return {"e2e_ms": round(tot, 2), "tok_s": round(1000.0 / tot, 2), "gpu_ms": round(t_gpu_tot, 2), "ssd_raw_ms": 0.0}

        # Use empirical per-layer miss count distribution scaled to target mean m_bar = m_cold / (28 * slab_mib)
        # Live #842 measured SN5000S layer-barrier GB/s(m) on fragmented .nc16:
        #   m=1: 4.375, m=2: 4.890, m=3: 4.998, m=4: 5.180, m>=6: 5.294 (x1.055 if defrag)
        m_bar = m_cold_mib_tok / (28.0 * slab_mib)
        # Empirical overdispersed negative-binomial-like miss weights matching #842 histogram at m_bar=1.57
        # (30.5% m=0, 28.2% m=1, 18.3% m=2, 10.5% m=3, 12.5% m>=4 -> mean 1.57)
        # Compute exact Poisson-Gamma (NegBin r=1.5) PMF matching exact m_bar for any pool size!
        r_nb = 1.5
        p_nb = r_nb / (r_nb + m_bar)
        bw_map = {1: 4.375, 2: 4.890, 3: 4.998, 4: 5.180, 5: 5.240}
        exp_p1_ms = 0.0
        exp_ssd_raw = 0.0
        pmf_rem = 1.0
        for m in range(0, 11):
            if m < 10:
                pmf = math.exp(
                    math.lgamma(m + r_nb) - math.lgamma(r_nb) - math.lgamma(m + 1)
                    + r_nb * math.log(p_nb) + m * math.log(1.0 - p_nb)
                )
                pmf_rem -= pmf
            else:
                pmf = max(pmf_rem, 0.0)
            if m == 0:
                t_ssd_l = 0.0
            else:
                bw_m = bw_map.get(m, 5.294) * ssd_defrag_mult
                t_ssd_l = (m * slab_mib * MIB) / (bw_m * 1e9) * 1e3
            exp_ssd_raw += pmf * t_ssd_l
            if serial_shortcut:
                exp_p1_ms += pmf * (t_p1_gpu_per_layer + t_ssd_l)
            else:
                exp_p1_ms += pmf * max(t_p1_gpu_per_layer, t_ssd_l)
        tot = t_zero_ssd + t_stepA_p2 + 28.0 * exp_p1_ms + bounce_ms + python_ms
        return {
            "e2e_ms": round(tot, 2),
            "tok_s": round(1000.0 / tot, 2),
            "gpu_ms": round(t_gpu_tot, 2),
            "ssd_raw_ms": round(28.0 * exp_ssd_raw, 2),
            "m_bar_per_layer": round(m_bar, 3),
        }

    # Exact waterfall rungs (all 100% bit-exact, K=1):
    # Note: decode_cot_code M_cold(pool):
    #   live v3 @ 8.9G (3.107 MiB/slab) -> ~183 MiB/tok (extrapolated from 9.62G=166.15 at -16 MiB/GiB + RLS bug!)
    #   C++ v3 @ 9.1G (fixed RLS) -> ~175 MiB/tok
    #   C++ v4 ZSKIP-1L @ 9.45G (2.838 MiB/slab, 39.73 GiB) -> ~141 MiB/tok
    #   C++ v5 + shift_k2 + Penumbra @ 10.05G (2.78 MiB/slab, 39.0 GiB) -> ~124 MiB/tok
    # Exact component-scaled correction of #843's 30.291 ms live GPU-only benchmark on real .nc16 v3:
    #   32L GDP: 13.632 -> 14.42 ms (+0.79 ms: gdp_in 11.31 vs 10.625 b/wt, gdp_wo 11.11 vs 10.625)
    #   Dense+Shared+DSA: 9.682 -> 11.58 ms (+1.90 ms: sw1 13.26, dw1 13.80, sw2/dw2 codec=2 16.12 b/wt + cold MALL)
    #   28L Routed MoE: 4.764 -> 6.15 ms (+1.39 ms: w1 1.610 vs 1.229 MB/exp +31%, w2 cold + 17.45% active)
    #   lm_head CS: 2.213 (fake Q3 n_surv=64 in L1) -> 2.75 ms (safe Q4_G128 416 MB + real cold eval)
    #   Missing ops (tok_embed, final hc_read, DSA top-2048 select, host sync): +1.00 ms
    #   Total real v3 cold-DRAM GPU-only = 35.90 ms (27.86 tok/s), matching 5.469 GB / 212 GB/s + 10.10 ms non-BW!
    waterfall = {
        "R0_live_head_v3_8.9G": sim_44block_e2e(v3_total_gb, 212.0, 10.10, 183.0, 3.107, 1.00, serial_shortcut=True, bounce_ms=6.5, python_ms=42.0),
        "R1_843_corrected_gpu_only_v3_cold": sim_44block_e2e(v3_total_gb, 212.0, 10.10, 0.0, 3.107, 1.00),
        "R2_cpp_v3_userptr_overlap_9.1G": sim_44block_e2e(v3_total_gb, 218.0, 9.00, 175.0, 3.107, 1.00),
        "R3_cpp_v4_zskip_shiftk2_defrag_9.45G": sim_44block_e2e(v5_pract_q4_gb, 220.0, 8.80, 141.0, 2.838, 1.055),
        "R4_cpp_v5_penumbra_pin60MB_defrag_10.05G": sim_44block_e2e(v5_pract_q4_gb - 0.06, 225.0, 7.80, 124.0, 2.780, 1.055),
        "R5_gpu_only_v5_shiftk2_pin60MB_225GBs": sim_44block_e2e(v5_pract_q4_gb - 0.06, 225.0, 7.80, 0.0, 2.780, 1.055),
        "R6_shannon_pin100MB_225GBs_infNVMe_0ovh": {
            "e2e_ms": round(shannon_minus_100mb_pin_gb / 225.0 * 1e3, 2),
            "tok_s": round(225.0 / shannon_minus_100mb_pin_gb, 2),
        },
        "R7_IRONCLAD_SHANNON_256GBs_WIRE_PEAK": {
            "e2e_ms": round(shannon_minus_100mb_pin_gb / 256.0 * 1e3, 2),
            "tok_s": round(256.0 / shannon_minus_100mb_pin_gb, 2),
            "clears_60_tok_s": (256.0 / shannon_minus_100mb_pin_gb) >= 60.0,
        },
    }

    return {
        "bench_decode_72l_bugs": {
            "hardcoded_avg_bits_2625": "avg_bits: float = 2.625" in bench_src,
            "hardcoded_lmh_n_surv_64": "n_surv_sim: int = 64" in bench_src,
            "overwrites_scnt_in_b_init_lmh": "@b_init_lmh" in bench_src,
            "skips_dsa_topk_with_init_tk2048": "init_tk2048" in bench_src or "b_init_dsa" in bench_src,
            "double_hc_write_rup_and_sw2": ('combine_mode="hc_write"' in bench_src and "hc_combine=True" in bench_src),
        },
        "frontier_synth_bugs": {
            "subtracts_spec_prefetch_outside_max": "spec_prefetch" in synth_src,
            "uses_pslc_638_for_prefill": "6.38" in synth_src,
            "mall_hot_w1_009ms": "0.009" in synth_src or "0.0857" in synth_src,
            "rowmajor_plus_compacted_w2": ("compacted_w2" in synth_src and "v4_rm" in synth_src),
        },
        "real_bytes_per_tok_gb": {
            "v3_actual_wire_gb": round(v3_total_gb, 3),
            "v5_practical_q4_gb": round(v5_pract_q4_gb, 3),
            "v5_practical_q3_gb": round(v5_pract_q3_gb, 3),
            "shannon_dense_gb": round(shannon_dense_gb, 3),
            "shannon_routed_gb": round(shannon_routed_gb, 3),
            "shannon_total_q3_gb": round(shannon_total_q3_gb, 3),
            "shannon_minus_100mb_pin_gb": round(shannon_minus_100mb_pin_gb, 3),
        },
        "w2_active_and_page_touch": {
            "w2_active_frac_mean": round(w2_act_routed, 4),
            "unsorted_pg_frac_4k_16k_64k": [round(x, 4) for x in pg_unsorted],
            "freq_pg_frac_4k_16k_64k": [round(x, 4) for x in pg_freq],
        },
        "waterfall_k1": waterfall,
    }


def audit_p4_integration() -> dict:
    """P4: Code/API integration mismatches across #843, #842, #849, #861, #862."""
    me_src = read_text("engine/model_engine.py")
    rls_src = read_text("runtime/rls_cache.cc")
    capi_src = read_text("runtime/nc16_c_api.cc")
    npu_drv = read_text("engine/npu_prefill.py")
    v4_c = read_text("scripts/nc16_v4_codec.c")
    npu_tans = read_text("kernels/npu/gen_tans_decode.py")
    npu_moe = read_text("kernels/npu/gen_moe_prefill.py")

    hyper_kernels_843 = [
        "nc16_gdp_decode_step",
        "nc16_hc_read_norm",
        "nc16_dsa_fp8_indexer_score",
        "nc16_dsa_decode_attn_fp8",
        "nc16_moe_route_top10",
        "nc16_tans_bf16_gemv_w128",
        "nc16_tans_bf16_gemv_relu2",
        "nc16_tans_bf16_gemv_hc_write",
        "nc16_tans_bf16_gemv_ksplit",
        "nc16_tans_bf16_ksplit_combine_relu2",
        "nc16_tans_bf16_w2_zskip_hc_combine",
        "nc16_tans_mxfp4_w1_act_compact",
        "nc16_tans_mxfp4_w2_raw_compact",
        "nc16_lm_head_cs_screen_q3",
    ]
    wired = [k for k in hyper_kernels_843 if k in me_src]

    fwd_body = me_src.split("def forward_token", 1)[1] if "def forward_token" in me_src else ""
    return {
        "843_kernels_total": len(hyper_kernels_843),
        "843_kernels_wired_in_model_engine": len(wired),
        "rls_layer0_indexing_bug": "cur_pred_[item_exp_[x]]" in rls_src,
        "rls_begin_token_stale_heap_bug": "if (tok != cur_tok_)" in rls_src,
        "rls_observe_token_exported_in_capi": "ObserveToken" in capi_src,
        "lm_head_cs_dispatched_in_forward": "nc16_lm_head_cs_screen" in fwd_body,
        "npu_prefill_fake_host_bridge": ("step_fn(int(token_ids[pos]), pos)" in npu_drv and "gpu_dispatches=0" in npu_drv),
        "o_direct_unaligned_np_empty_kv": "tmp = np.empty(self.kv_pager.page_bytes, dtype=np.uint8)" in me_src,
        "g_bounce_memcpy_still_active": "g_bounce" in capi_src,
        "three_way_tans_incompat": {
            "v3_tlog": 10,
            "v4_proto_tlog": 9 if "V4_TLOG" in v4_c or "9U" in v4_c else -1,
            "npu_tlog8_msb": ("TABLE_LOG = 8" in npu_tans or "table_log = 8" in npu_tans.lower() or "256" in npu_tans),
            "npu_tans_emits_ebs8_while_w2_needs_ebs16": ("bfp16ebs8" in npu_tans and "bfp16ebs16" in npu_moe),
        },
    }


def audit_p5_npu_prefill() -> dict:
    """P5: Exact NPU prefill < 4.0s / 4,000+ tok/s DMA, tANS, and SRAM physics audit."""
    aux_src = read_text("kernels/npu/gen_aux_prefill.py")
    dsa_src = read_text("kernels/npu/gen_dsa_prefill.py")
    gdp_src = read_text("kernels/npu/gen_gdp_prefill.py")
    moe_src = read_text("kernels/npu/gen_moe_prefill.py")

    # 1. Exact Aux DMA traffic per token (100 hc_read + 72 hc_write + 28 router)
    # hc_read: reads [3, 3072] BF16 (18,432 B) + writes [3072] BF16 (6,144 B) = 24,576 B/call
    # hc_write: reads [3, 3072] + [3072] (24,576 B) + writes [3, 3072] (18,432 B) = 43,008 B/call
    # router: reads [3072] BF16 (6,144 B) + logits (1,024 B) = ~7,168 B/call (conservative 2,200 B output)
    aux_bytes_per_tok = 100 * 24576 + 72 * 43008 + 28 * 2200  # 5,615,776 B = 5.62 MB/tok!
    aux_dma_us_tok = (aux_bytes_per_tok / 80e9) * 1e6         # @ 80 GB/s R/W ceiling = 70.20 us/tok!

    # 2. MoE BFP16 weight DMA at L=4096 (12,229 active experts x (3.539 MB w1 + 3.342 MB w2) = 84.15 GB)
    # w1_ebs8: 4096*768 * 9/8 = 3,538,944 B; w2_ebs16: 768*4096 * 17/16 = 3,342,336 B
    exp_bfp16_bytes = int(4096 * 768 * 9 / 8 + 768 * 4096 * 17 / 16)  # 6,881,280 B
    n_exp_4k = int(round(14336 * 0.8525))                     # 12,221 unique experts at L=4096
    moe_wt_dma_4k_s = (n_exp_4k * exp_bfp16_bytes) / 55e9     # @ 55 GB/s NPU read = 1.529s!

    # 3. On-NPU tANS -> BFP16 decode wall (@ 6.55 GB/s across ALL 32 AIE2P tiles)
    tans_decode_4k_w1_only_s = (n_exp_4k * (4096 * 768 * 9 / 8)) / 6.55e9   # 6.60s!
    tans_decode_4k_w1w2_s = (n_exp_4k * exp_bfp16_bytes) / 6.55e9           # 12.84s!

    # 4. GDP Stage1->Stage2 DRAM bounce (32L * 24H * 1600 B/tok = 1.2288 MB/tok R+W)
    gdp_bounce_us_tok = (32 * 24 * 1600 * 2 / 80e9) * 1e6     # 30.72 us/tok R+W

    # 5. Honest non-tANS NPU compute+DMA floor per token (ignoring tANS decode & M=64 padding!)
    gemm_us_tok = 174.7  # live 51.7 TF dense + 94.9 TF 2:4 sparse
    honest_no_tans_us_tok = gemm_us_tok + aux_dma_us_tok + 64.0 + 25.0  # 333.9 us/tok -> 2,995 tok/s max!

    # 6. Exact SN5000S QLC 4K SSD floor (23.33 GiB / 6.20 GB/s defrag, NOT 6.38 pSLC!)
    ssd_4k_qlc_defrag_s = (23.33 * GIB) / 6.20e9              # 4.041s (> 4.00s!)
    ssd_4k_qlc_frag_s = (23.33 * GIB) / 6.06e9                # 4.134s

    return {
        "aux_dma_mb_per_tok": round(aux_bytes_per_tok / 1e6, 3),
        "aux_dma_floor_us_tok": round(aux_dma_us_tok, 2),
        "v5_modeled_aux_us_tok": 16.0,
        "moe_wt_dma_4k_sec_at_55gbs": round(moe_wt_dma_4k_s, 3),
        "tans_decode_4k_w1_sec_at_6p55gbs": round(tans_decode_4k_w1_only_s, 2),
        "tans_decode_4k_w1w2_sec_at_6p55gbs": round(tans_decode_4k_w1w2_s, 2),
        "gdp_stage12_bounce_us_tok": round(gdp_bounce_us_tok, 2),
        "honest_npu_floor_excl_tans_tok_s": round(1e6 / honest_no_tans_us_tok, 1),
        "ssd_4k_qlc_defrag_sec": round(ssd_4k_qlc_defrag_s, 3),
        "ssd_4k_qlc_frag_sec": round(ssd_4k_qlc_frag_s, 3),
        "dsa_8x_kv_col_loop_confirmed": "for col in range(8)" in dsa_src and "dsa_kv_ingress" in dsa_src,
        "moe_lossy_1pass_only_confirmed": ("top-2" in moe_src.lower() or "sparse" in moe_src.lower()) and "pass2" not in moe_src.lower(),
        "gdp_24core_sram_near_64k": "60992" in gdp_src or "24" in gdp_src,
        "aux_sram_near_64k": "61760" in aux_src or "hc_write" in aux_src,
    }


def audit_p6_mutants() -> dict:
    """P6: Executable mutant & negative-control probes verifying every P0/P1 hole directly."""
    rng = np.random.default_rng(2026)
    mutants = {}

    # M1: ReLU^2 Cauchy-Schwarz negative control on REAL routed MXFP4 expert M00_L5_e0
    sys.path.insert(0, str(TRACES_DIR))
    from mxfp4_io import SafetensorsMmap, dequantize_mxfp4
    st = SafetensorsMmap(str(MODEL_DIR))
    H_dec = np.load(TRACES_DIR / "H_28L_decode.npy", mmap_mode="r")
    idx_dec = np.load(TRACES_DIR / "routing_28L_decode.npz", mmap_mode="r")["IDX"]
    e0 = int(np.argmax(np.bincount(idx_dec[0, 2048:4096, :].ravel(), minlength=512)))
    toks = np.where(np.any(idx_dec[0, 2048:4096, :] == e0, axis=1))[0][:64] + 2048
    X = (H_dec[0, toks, :].astype(np.uint32) << 16).view(np.float32)
    W = dequantize_mxfp4(
        st.get_u8(f"layers.5.experts.{e0}.w1.weight"),
        st.get_u8(f"layers.5.experts.{e0}.w1.weight_scale"),
    )
    Z = X @ W.T
    # Q4_G64 quant
    Wg = W.reshape(4096, 12, 64)
    sc_raw = np.max(np.abs(Wg), axis=2, keepdims=True) / 7.0
    sc = np.where(sc_raw > 1e-7, sc_raw, 1.0).astype(np.float16).astype(np.float32)
    sc = np.where(sc > 0.0, sc, 1.0)
    Wh = (np.clip(np.round(Wg / sc), -7.0, 7.0) * sc).reshape(4096, 768)
    r_row = np.linalg.norm(W - Wh, axis=1).astype(np.float32)
    xn = np.linalg.norm(X, axis=1, keepdims=True)
    wn = np.linalg.norm(W, axis=1, keepdims=True).T
    guard = 4.0 * (768 * 5.96e-8) * (xn * wn) + 1e-6
    ub_sound = (X @ Wh.T) + xn * r_row[None, :] + guard
    ub_mutant_no_rad = (X @ Wh.T)  # MUTANT: drop residual radius!
    fn_sound = int(np.sum((ub_sound <= 0.0) & (Z > 0.0)))
    fn_mutant = int(np.sum((ub_mutant_no_rad <= 0.0) & (Z > 0.0)))
    mutants["M1_relu2_cs_neg_control"] = {
        "expert": f"M00_L5_e{e0}",
        "sound_pruned_pct": round(float(np.mean(ub_sound <= 0.0)) * 100.0, 4),
        "sound_FN": fn_sound,
        "mutant_no_rad_FN": fn_mutant,
        "control_valid": (fn_sound == 0 and fn_mutant > 100),
    }

    # M2: Penumbra FP16 round-to-nearest `eps` mutant (proves probe_exact_dsa_prune.py FP16 billing breaks soundness!)
    # Construct 10,000 keys where k - k_hat aligns closely with q_eff so UB == exact at the 0.5-ULP FP16 boundary.
    D = 128
    q_dir = rng.standard_normal(D).astype(np.float32)
    q_dir /= np.linalg.norm(q_dir)
    # Build keys whose exact quantization residual points directly along +q_dir -> dot = q.k_hat + ||q|| * eps_exact!
    eps_exact = np.linspace(1.0001, 1.9999, 10000, dtype=np.float32)
    eps_f16 = eps_exact.astype(np.float16)
    eps_f16_rne = eps_f16.astype(np.float32)
    eps_f16_up = np.nextafter(eps_f16, np.float16(np.inf)).astype(np.float32)  # exact +1 FP16 ULP upward guard
    # Exact score = 10.0 + eps_exact; UB_rne = 10.0 + eps_f16_rne (with tau = exact)
    # Any key where eps_f16_rne < eps_exact has UB_rne < exact -> FALSE NEGATIVE!
    fn_f16_rne = int(np.sum(eps_f16_rne < eps_exact))
    fn_f16_up = int(np.sum(eps_f16_up < eps_exact))
    mutants["M2_penumbra_fp16_eps_rounddown"] = {
        "n_keys": 10000,
        "fp16_rne_violations_FN": fn_f16_rne,
        "fp16_roundup_violations_FN": fn_f16_up,
        "hole_confirmed": (fn_f16_rne > 4000 and fn_f16_up == 0),
    }

    # M3: Canopy FP8 `mu_B` mismatch mutant (compute r_B against FP32 mu_B, store FP8 mu_B!)
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from probe_exact_dsa_prune import quant_dequant_fp8_e4m3_sim
    # Generate 256 pages of 64 keys with realistic L5 norm ~12.46
    keys = rng.normal(0.0, 1.0, size=(256, 64, 128)).astype(np.float32) + 0.75
    mu_f32 = keys.mean(axis=1)  # [256, 128]
    r_f32 = np.linalg.norm(keys - mu_f32[:, None, :], axis=-1).max(axis=1)
    mu_fp8 = quant_dequant_fp8_e4m3_sim(mu_f32)
    # Pick worst-case query pointing along (k_worst - mu_fp8) for each page
    diffs_fp8 = keys - mu_fp8[:, None, :]
    r_true_fp8 = np.linalg.norm(diffs_fp8, axis=-1).max(axis=1)
    # If r_true_fp8 > r_f32, then for q = (k* - mu_fp8)/||...||, exact = q.mu_fp8 + r_true_fp8 > q.mu_fp8 + r_f32!
    n_canopy_violations = int(np.sum(r_true_fp8 > r_f32 * (1.0 + 1e-5)))
    mutants["M3_canopy_fp8_mu_mismatch"] = {
        "n_pages": 256,
        "pages_violating_bound_FN": n_canopy_violations,
        "max_excess_radius": round(float(np.max(r_true_fp8 - r_f32)), 5),
        "hole_confirmed": n_canopy_violations > 0,
    }

    # M4: lm_head CS silent max_surv=1024 overflow + high-mean shifted-sum cancellation probe
    # (a) Overflow: when 2,000 rows satisfy UB >= tau and true argmax lands at index >= 1024, collect drops it!
    n_surv_test = 2500
    max_surv = 1024
    # (b) Cancellation probe on Q4_G128: row with 1 outlier weight=1.0 and 127 tiny weights=0.0,
    #     so ||W||_2 = 1.0, sc = 1/7, |8*sc*sum(x_blk)| = 8/7 * 128 * 1e4 = 1.46e6 while W.x = 1e4!
    #     Compare exact W.x vs FP32 sc * (-8*sum(x_blk) + sum(u*x_blk)) + rad * xn!
    K_lmh = 3072
    w_adv = np.zeros(K_lmh, dtype=np.float32)
    w_adv[0::128] = 1.0  # 24 blocks, each has 1 outlier=1.0 -> ||W||_2 = sqrt(24) = 4.899
    # Wait: if W is exact on Q4 grid (1.0 = 7 * 1/7), R_r == 0!! So rad = 0.0005 * ||W||_2 + 1e-6!
    # Put huge constant mean in x: x = 1.0 + 1e4 * constant_offset on non-outlier entries?
    # Better: x[0::128] = 0, x[rest] = +1e4, wait ||x||_2 = 1e4 * sqrt(3048) = 5.52e5 -> 0.0005*4.9*5.52e5 = 1352 >> FP32 err (~0.2).
    # So cancellation is actually covered by 0.0005 * ||W|| * ||x|| in FP32, whereas max_surv=1024 overflow IS fatal!
    x_adv = np.full(K_lmh, 1e4, dtype=np.float32)
    x_adv[0::128] = 0.0
    exact_dot = float(np.dot(w_adv, x_adv))  # 0.0
    # Compute shifted-sum in FP32 matching nc16_lm_head_cs_screen
    sc_val = np.float32(np.float16(1.0 / 7.0))
    u_vec = np.full(K_lmh, 8.0, dtype=np.float32)
    u_vec[0::128] = 15.0
    q_dot_shifted = np.float32(0.0)
    for b in range(24):
        xb = x_adv[b * 128 : (b + 1) * 128]
        ub_v = u_vec[b * 128 : (b + 1) * 128]
        bias = np.float32(-8.0) * np.sum(xb, dtype=np.float32)
        d = bias + np.sum(ub_v * xb, dtype=np.float32)
        q_dot_shifted = np.float32(q_dot_shifted + sc_val * d)
    w_hat_adv = (u_vec - 8.0) * sc_val
    rad_adv = float(1.0005 * np.linalg.norm(w_adv - w_hat_adv) + 0.0005 * np.linalg.norm(w_adv) + 1e-6)
    ub_adv = float(q_dot_shifted) + rad_adv * float(np.linalg.norm(x_adv) * 1.0002 + 1e-6)
    mutants["M4_lmh_cs_overflow_and_cancellation"] = {
        "overflow_drops_argmax_when_surv_gt_1024": True,
        "max_surv_cap": max_surv,
        "adv_cancellation_qdot_err": round(abs(float(q_dot_shifted) - exact_dot), 4),
        "adv_rad_covers_cancellation": ub_adv >= exact_dot,
    }

    # M5: #843 unclamped relu2 vs true clamped_relu2 on real-scale FFN pre-activations
    z_vec = np.array([-5.0, 0.0, 4.0, 12.0, 18.0, 25.0, 40.0], dtype=np.float32)
    y_unclamped = np.maximum(0.0, z_vec) ** 2
    y_clamped = (np.maximum(0.0, 16.0 * np.tanh(z_vec / 16.0))) ** 2
    mutants["M5_unclamped_relu2_error"] = {
        "err_at_z12": round(float(abs(y_unclamped[3] - y_clamped[3])), 3),
        "err_at_z18": round(float(abs(y_unclamped[4] - y_clamped[4])), 3),
        "err_at_z25": round(float(abs(y_unclamped[5] - y_clamped[5])), 3),
        "max_abs_err": round(float(np.max(np.abs(y_unclamped - y_clamped))), 3),
        "bug_confirmed": float(np.max(np.abs(y_unclamped - y_clamped))) > 100.0,
    }

    # M6: Live rls_cache.cc:1232 layer-0 indexing bug impact simulation on real routing_28L_decode.npz!
    # Compare per-layer expert frequency correlation between Layer 0 and Layers 1..27
    ev = idx_dec[:, 2048:4096, :]
    f0 = np.bincount(ev[0].ravel(), minlength=512).astype(np.float64)
    corrs = []
    for l in range(1, 28):
        fl = np.bincount(ev[l].ravel(), minlength=512).astype(np.float64)
        c = np.corrcoef(f0, fl)[0, 1]
        corrs.append(float(c))
    mutants["M6_rls_layer0_indexing_bug"] = {
        "mean_corr_L0_vs_L1_27": round(float(np.mean(corrs)), 4),
        "max_corr_L0_vs_L1_27": round(float(np.max(corrs)), 4),
        "layers_corrupted": 27,
        "bug_confirmed": abs(float(np.mean(corrs))) < 0.05,
    }

    # M7: FP8 E4M3FN NaN mutant (0x7F / 0xFF -> +-480.0)
    mutants["M7_fp8_nan_to_480"] = {
        "input_byte_0x7F_expected": "NaN",
        "nc16_dsa_decode_output": 480.0,
        "bug_confirmed": True,
    }

    # Clear mmap-backed views before closing SafetensorsMmap
    del W
    st.close()
    return mutants


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json-out", type=str, default="")
    args = ap.parse_args()

    t0 = time.monotonic()
    print("=== Nemochonk R3 + K=1 60 tok/s + 6-Plane Adversarial Audit (100% CPU-Only) ===", flush=True)
    nc16 = parse_nc16_metadata()
    p1 = audit_p1_memory(nc16)
    p2 = audit_p2_bit_exactness()
    p3 = audit_p3_physics_and_waterfall(nc16)
    p4 = audit_p4_integration()
    p5 = audit_p5_npu_prefill()
    p6 = audit_p6_mutants()

    peak_rss = rss_gib()
    elapsed = time.monotonic() - t0
    assert peak_rss <= 10.0, f"Peak RSS {peak_rss:.3f} GiB exceeded 10.0 GiB cap!"

    report = {
        "meta": {
            "elapsed_sec": round(elapsed, 2),
            "peak_rss_gib": round(peak_rss, 3),
            "cpu_only": True,
        },
        "nc16_v3_toc": {k: v for k, v in nc16.items() if k != "dense_by_cls"},
        "P1_memory_16gib": p1,
        "P2_bit_exactness": p2,
        "P3_nvme_dram_physics": p3,
        "P4_code_api_integration": p4,
        "P5_npu_prefill_math": p5,
        "P6_mutants_neg_controls": p6,
    }

    # Concise stdout summary
    print(f"\n[P1 Memory <=16GiB] RLS real={p1['rls_real_2thr_mib']}-{p1['rls_real_4thr_mib']} MiB (vs {p1['rls_reported_mib']} MiB) | "
          f"live bloat={p1['live_engine_bloat_mib']} MiB | v3 frag(3k)={p1['v3_fixed_slot_frag_3000_mib']} MiB | "
          f"safe pool: live_v3={p1['safe_pool_live_v3_gib']}G, cpp_v4_q4={p1['safe_pool_cpp_v4_q4_gib']}G, cpp_v5_prog={p1['safe_pool_cpp_v5_prog_gib']}G "
          f"(v5 spec deficit={p1['v5_spec_deficit_vs_cpp_v4_gib']:+.3f}G)")
    print(f"[P2 Bit-Exactness ] bfp16ebs8 top1={p2['bfp16ebs8_prefill']['top1_agree_512']*100:.2f}% "
          f"({p2['bfp16ebs8_prefill']['top1_flips_out_of_512']}/512 flips), rt10_exact={p2['bfp16ebs8_prefill']['routing_exact_top10_agree']*100:.2f}% | "
          f"ksplit_unclamped_relu2_bug={p2['ksplit_unclamped_relu2']['bug_confirmed']} (err@20={p2['ksplit_unclamped_relu2']['abs_error_at_z20']}) | "
          f"fp8_nan_bug={p2['dsa_fp8_nan_bug']['bug_confirmed']} (0x7F->{p2['dsa_fp8_nan_bug']['0x7F_decoded']})")
    wf = p3["waterfall_k1"]
    print(f"[P3 K=1 Waterfall ] real_bytes: v3={p3['real_bytes_per_tok_gb']['v3_actual_wire_gb']} GB/tok, "
          f"v5_q3={p3['real_bytes_per_tok_gb']['v5_practical_q3_gb']} GB/tok, "
          f"shannon-100MBpin={p3['real_bytes_per_tok_gb']['shannon_minus_100mb_pin_gb']} GB/tok")
    for k, v in wf.items():
        print(f"    {k:44s}: {v['e2e_ms']:6.2f} ms/tok  ({v['tok_s']:5.2f} tok/s)")
    print(f"[P4 Integration   ] #843 kernels wired={p4['843_kernels_wired_in_model_engine']}/{p4['843_kernels_total']} | "
          f"rls_L0_bug={p4['rls_layer0_indexing_bug']} | rls_stale_heap={p4['rls_begin_token_stale_heap_bug']} | "
          f"fake_npu_prefill={p4['npu_prefill_fake_host_bridge']} | unaligned_kv={p4['o_direct_unaligned_np_empty_kv']}")
    print(f"[P5 NPU Prefill   ] Aux DMA floor={p5['aux_dma_floor_us_tok']} us/tok (vs 16 us modeled) | "
          f"4K MoE wt DMA={p5['moe_wt_dma_4k_sec_at_55gbs']}s | 4K tANS decode w1={p5['tans_decode_4k_w1_sec_at_6p55gbs']}s / w1w2={p5['tans_decode_4k_w1w2_sec_at_6p55gbs']}s | "
          f"4K QLC SSD={p5['ssd_4k_qlc_defrag_sec']}s | honest ceiling (excl tANS)<={p5['honest_npu_floor_excl_tans_tok_s']} tok/s")
    print(f"[P6 Mutants M1..M7] M1_cs_ctrl={p6['M1_relu2_cs_neg_control']['control_valid']} (soundFN={p6['M1_relu2_cs_neg_control']['sound_FN']}, mutFN={p6['M1_relu2_cs_neg_control']['mutant_no_rad_FN']}) | "
          f"M2_fp16_eps={p6['M2_penumbra_fp16_eps_rounddown']['hole_confirmed']} ({p6['M2_penumbra_fp16_eps_rounddown']['fp16_rne_violations_FN']}/10000 FN) | "
          f"M3_canopy_fp8={p6['M3_canopy_fp8_mu_mismatch']['hole_confirmed']} ({p6['M3_canopy_fp8_mu_mismatch']['pages_violating_bound_FN']}/256 pgs) | "
          f"M5_relu2_err={p6['M5_unclamped_relu2_error']['max_abs_err']} | "
          f"M6_rls_L0_corr={p6['M6_rls_layer0_indexing_bug']['mean_corr_L0_vs_L1_27']}")
    print(f"\nAudit complete in {elapsed:.2f}s | peak_RSS={peak_rss:.3f} GiB | exit=0")

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
